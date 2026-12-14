/** @file FluidPressureVelocity.tcc
 * @brief Momentum prediction, pressure coupling and volume-continuity refinements.
 */
#include "equations/EquationValidation.hh"
#include "geometry/MeshConcepts.hh"
#include "solvers/CoupledNonlinearProblem.hh"
#include "solvers/FluidSolver.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <concepts>
#include <memory>
#include <stdexcept>
#include <typeinfo>
#include <utility>

namespace SimpleFluid
{
namespace
{
namespace fluid_solver_detail
{

/** @brief Compute a communicator-wide volume-weighted velocity-update norm. */
template<SimpleFluid::MeshType MeshType, class VelocityField, class GlobalSum>
auto volume_weighted_velocity_update_norm(const MeshType& mesh, const VelocityField& before, const VelocityField& after,
    GlobalSum global_sum) -> typename MeshType::scalar_type
{
    using scalar_type = typename MeshType::scalar_type;
    using local_ordinal_type = typename MeshType::local_ordinal_type;

    EquationValidation::require_mesh_match(mesh, before, "FluidSolver");
    EquationValidation::require_mesh_match(mesh, after, "FluidSolver");

    scalar_type norm_squared{};
    const auto before_values = before.owned_read_view();
    const auto after_values = after.owned_read_view();
    for (size_t owned = 0; owned < mesh.num_owned_cells(); ++owned)
    {
        const auto cell_lid = static_cast<local_ordinal_type>(owned);
        const auto delta_x = after_values(cell_lid, 0) - before_values(cell_lid, 0);
        const auto delta_y = after_values(cell_lid, 1) - before_values(cell_lid, 1);
        const auto delta_z = after_values(cell_lid, 2) - before_values(cell_lid, 2);
        norm_squared += (delta_x * delta_x + delta_y * delta_y + delta_z * delta_z) *
                        static_cast<scalar_type>(mesh.cell_volume(cell_lid));
    }

    using std::sqrt;
    return sqrt(global_sum(norm_squared));
}

/** @brief Publish one accepted coupled solve into residual/statistics state. */
template<class Result, class Scalar, class Residual, class Statistics>
void record_coupled_result(const Result& result, Scalar momentum_norm, Residual& residuals, Statistics& statistics)
{
    residuals.momentum = momentum_norm;
    residuals.pressure = result.achieved_tolerance;
    residuals.achieved_tolerance = result.achieved_tolerance;
    residuals.linear_iterations = result.iterations;
    statistics.nonlinear_iterations = 1;
    statistics.add(LinearSolveStatistics{result.converged, result.iterations, result.achieved_tolerance});
}

} // namespace fluid_solver_detail
} // namespace

/**
 * @brief Compute the global volume-weighted norm of a velocity update.
 *
 * @tparam Pack Tpetra type pack.
 * @param before Velocity field before the update.
 * @param after Velocity field after the update.
 * @return Global L2-like update norm.
 */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::velocity_update_norm(const velocity_field_type& before, const velocity_field_type& after) const
    -> scalar_type
{
    return fluid_solver_detail::volume_weighted_velocity_update_norm(
        *d_mesh, before, after, [this](scalar_type local_value) { return global_sum(local_value); });
}

/**
 * @brief Sum a scalar contribution across the mesh communicator.
 *
 * @tparam Pack Tpetra type pack.
 * @param local_value Local rank contribution.
 * @return Global sum across ranks.
 */
template<TpetraTypePack Pack> auto FluidSolver<Pack>::global_sum(scalar_type local_value) const -> scalar_type
{
    scalar_type global_value{};
    Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_value, &global_value);
    return global_value;
}

/**
 * @brief Advance the base momentum equation using the old pressure gradient.
 *
 * @tparam Pack Tpetra type pack.
 * @return Aggregated momentum linear-solve summary.
 */
template<TpetraTypePack Pack> auto FluidSolver<Pack>::advance_momentum() -> LinearSolveSummary
{
    const auto inverse_reference_density = scalar_type{1} / pressure_reference_density();

    FVM::cell_gradient(pressure(), d_problem.boundary_conditions().pressure, predictor_pressure_gradient(),
        native_pressure_face_flux_workspace().gradient_cache(), d_problem.time_options().pressure_gradient_scheme);
    const auto pressure_gradient_values = predictor_pressure_gradient().owned_read_view();
    auto pressure_source = [&](local_ordinal_type cell_lid) -> vec_type
    {
        return {pressure_gradient_values(cell_lid, 0) * (-inverse_reference_density),
            pressure_gradient_values(cell_lid, 1) * (-inverse_reference_density),
            pressure_gradient_values(cell_lid, 2) * (-inverse_reference_density)};
    };

    return d_momentum_driver.advance(native_momentum_equation(),
        typename momentum_equation_type::NormalizedInputs{
            velocity(), old_face_fluxes(), native_velocity_boundary_cache(), d_problem.time_options(), pressure_source},
        velocity(), momentum_linear_solver_options());
}

/**
 * @brief Run one momentum predictor and record its velocity residual.
 *
 * @tparam Pack Tpetra type pack.
 * @return Aggregated predictor linear-solve summary.
 */
template<TpetraTypePack Pack> auto FluidSolver<Pack>::run_momentum_predictor() -> LinearSolveSummary
{
    const auto phase_timing = this->d_solver_timings.scope(SolverPhase::Momentum);
    invalidate_pressure_predictor();
    {
        const auto velocity_values = velocity().owned_read_view();
        auto predictor_values = predictor_velocity().owned_write_view();
        for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
        {
            const auto cell_lid = static_cast<local_ordinal_type>(owned);
            predictor_values(cell_lid, 0) = velocity_values(cell_lid, 0);
            predictor_values(cell_lid, 1) = velocity_values(cell_lid, 1);
            predictor_values(cell_lid, 2) = velocity_values(cell_lid, 2);
        }
    }
    d_mesh->sync_periodic_boundaries(predictor_velocity());

    auto& projection = native_pressure_projection();
    projection.validate_fixed_boundary_flux_provider();
    const auto predictor_boundary_cache = projection.pressure_flux_boundary_cache(native_velocity_boundary_cache());
    FVM::pressure_weighted_face_fluxes(velocity(), pressure(),
        d_problem.time_options().time_step / pressure_reference_density(), predictor_boundary_cache,
        d_problem.boundary_conditions().pressure, native_pressure_face_flux_workspace(), old_face_fluxes(),
        d_problem.time_options().pressure_gradient_scheme);
    projection.apply_fixed_boundary_fluxes(old_face_fluxes());
    const auto linear_summary = advance_momentum();
    // A derived native hook may update only authoritative owned storage.
    // Pressure projection immediately consumes overlap values, so normalize
    // the public-field contract here instead of requiring every override to
    // remember an implementation-specific ghost exchange.
    d_mesh->sync_periodic_boundaries(velocity());
    pressure_velocity_residuals().momentum = velocity_update_norm(predictor_velocity(), velocity());
    return linear_summary;
}

/**
 * @brief Project velocity, update pressure, and return correction statistics.
 *
 * @tparam Pack Tpetra type pack.
 * @return Pressure projection result for the current corrector.
 */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::run_pressure_correction(bool reuse_cached_predictor_flux) ->
    typename pressure_projection_driver_type::ProjectionResult
{
    const auto phase_timing = this->d_solver_timings.scope(SolverPhase::PressureProjection);

    const auto& equation = native_pressure_projection();
    auto& projection = d_pressure_driver;
    const auto* target = volume_continuity_target();
    const auto native_result =
        target != nullptr
            ? (reuse_cached_predictor_flux
                      ? projection.project_reusing_cached_predictor(equation, pressure(), pressure_correction(),
                            d_problem.time_options().time_step, pressure_reference_density(),
                            native_velocity_boundary_cache(), velocity(), *target)
                      : projection.project(equation, pressure(), pressure_correction(),
                            d_problem.time_options().time_step, pressure_reference_density(),
                            native_velocity_boundary_cache(), velocity(), *target))
            : (reuse_cached_predictor_flux
                      ? projection.project_reusing_cached_predictor(equation, pressure(), pressure_correction(),
                            d_problem.time_options().time_step, pressure_reference_density(),
                            native_velocity_boundary_cache(), velocity())
                      : projection.project(equation, pressure(), pressure_correction(),
                            d_problem.time_options().time_step, pressure_reference_density(),
                            native_velocity_boundary_cache(), velocity()));
    projected_face_fluxes().data().update(scalar_type{1}, projection.corrected_face_fluxes().data(), scalar_type{0});
    projected_face_fluxes().sync_ghosts();
    d_last_volume_continuity_residuals = native_result.continuity_residuals;
    record_diagnostic_pressure_correction();
    return {native_result.pressure_correction, native_result.continuity, native_result.linear_solve,
        native_result.continuity_residuals};
}

/**
 * @brief Assemble the base monolithic velocity-pressure system.
 *
 * @tparam Pack Tpetra type pack.
 * @return Coupled system assembled from current fields and options.
 */
template<TpetraTypePack Pack> auto FluidSolver<Pack>::assemble_coupled_system() -> coupled_system_type
{
    {
        if (const auto* target = volume_continuity_target())
        {
            return native_coupled_pressure_velocity_solver().assemble(native_momentum_equation(), velocity(),
                pressure(), old_face_fluxes(), native_velocity_boundary_cache(), d_problem.boundary_conditions(),
                d_problem.time_options(), *target, pressure_reference_density());
        }
        const continuity_target_type zero_target(d_mesh);
        return native_coupled_pressure_velocity_solver().assemble(native_momentum_equation(), velocity(), pressure(),
            old_face_fluxes(), native_velocity_boundary_cache(), d_problem.boundary_conditions(),
            d_problem.time_options(), zero_target, pressure_reference_density());
    }
}

/**
 * @brief Solve one monolithic velocity-pressure Krylov system.
 *
 * @tparam Pack Tpetra type pack.
 * @throws std::runtime_error if the coupled linear solve does not converge.
 */
template<TpetraTypePack Pack> void FluidSolver<Pack>::solve_coupled_krylov()
{
    {
        predictor_velocity().owned_data().update(scalar_type{1}, velocity().owned_data(), scalar_type{0});
        predictor_velocity().sync_ghosts();

        auto& coupled_solver = native_coupled_pressure_velocity_solver();
        const auto predictor_boundary_cache =
            coupled_solver.pressure_flux_boundary_cache(native_velocity_boundary_cache());
        FVM::pressure_weighted_face_fluxes(velocity(), pressure(),
            d_problem.time_options().time_step / pressure_reference_density(), predictor_boundary_cache,
            d_problem.boundary_conditions().pressure, native_pressure_face_flux_workspace(), old_face_fluxes(),
            d_problem.time_options().pressure_gradient_scheme);
        coupled_solver.apply_fixed_boundary_fluxes(old_face_fluxes());
        const auto system = assemble_coupled_system();
        const auto result = coupled_solver.solve(system, velocity(), pressure(), d_problem.linear_options());
        if (!result.converged)
        {
            throw std::runtime_error("FluidSolver coupled Krylov solve did not converge.");
        }

        const auto momentum_norm = velocity_update_norm(predictor_velocity(), velocity());
        fluid_solver_detail::record_coupled_result(
            result, momentum_norm, pressure_velocity_residuals(), d_last_step_statistics);

        const auto final_boundary_cache = coupled_solver.pressure_flux_boundary_cache(native_velocity_boundary_cache());
        FVM::pressure_weighted_face_fluxes(velocity(), pressure(),
            d_problem.time_options().time_step / pressure_reference_density(), final_boundary_cache,
            d_problem.boundary_conditions().pressure, native_pressure_face_flux_workspace(), projected_face_fluxes(),
            d_problem.time_options().pressure_gradient_scheme);
        coupled_solver.apply_fixed_boundary_fluxes(projected_face_fluxes());

        // The coupled block-row residual is useful linear algebra evidence,
        // but the physical contract is defined from the reconstructed final
        // absolute face flux: R_c = sum_f(phi_abs,f) - Q_V,c.
        scalar_type local_norm_squared{};
        scalar_type local_scale_squared{};
        scalar_type local_maximum{};
        const auto flux_values = projected_face_fluxes().owned_read_view();
        const auto* target = volume_continuity_target();
        for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
        {
            const auto cell = static_cast<local_ordinal_type>(owned);
            const auto balance = FVM::cell_flux_balance<Pack>(*d_mesh, projected_face_fluxes(), flux_values, cell);
            const auto target_rate = target == nullptr ? scalar_type{} : target->integrated_rate(cell);
            const auto residual = balance - target_rate;
            local_norm_squared += residual * residual;
            local_scale_squared += std::max(balance * balance, target_rate * target_rate);
            local_maximum = std::max(local_maximum, std::abs(residual));
        }
        const std::array<scalar_type, 2> local_sums{local_norm_squared, local_scale_squared};
        std::array<scalar_type, 2> global_sums{};
        Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM,
            static_cast<int>(local_sums.size()), local_sums.data(), global_sums.data());
        scalar_type global_maximum{};
        Teuchos::reduceAll(
            *d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_maximum, &global_maximum);
        using std::sqrt;
        const auto l2 = sqrt(global_sums[0]);
        const auto normalization = sqrt(global_sums[1]);
        d_last_volume_continuity_residuals = {
            l2, global_maximum, normalization > scalar_type{} ? l2 / normalization : scalar_type{}, normalization};
        pressure_velocity_residuals().continuity = l2;
        return;
    }
}

/** Validate mode selection before rank-dependent control flow or mutation. */
template<TpetraTypePack Pack> void FluidSolver<Pack>::validate_pressure_velocity_selection() const
{
    const int local_mode = static_cast<int>(d_problem.time_options().pressure_velocity_coupling);
    int minimum = 0, maximum = 0;
    const auto comm = d_mesh->owned_cell_map()->getComm();
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, 1, &local_mode, &minimum);
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &local_mode, &maximum);
    if (minimum != maximum || minimum < static_cast<int>(PressureVelocityCoupling::SIMPLE) ||
        maximum > static_cast<int>(PressureVelocityCoupling::CoupledNonlinear))
    {
        throw std::invalid_argument("Invalid or rank-divergent pressure-velocity coupling mode.");
    }
    if (local_mode != static_cast<int>(PressureVelocityCoupling::CoupledNonlinear))
        return;
#ifndef SIMPLEFLUID_ENABLE_NOX
    throw std::invalid_argument("coupledNonlinear requires SIMPLEFLUID_ENABLE_NOX=ON.");
#else
    const int local_unsupported = !supports_coupled_nonlinear() ||
                                  mesh_geometry_epoch(*d_mesh) != d_nonlinear_geometry_epoch ||
                                  !std::same_as<Pack, DefaultTpetraTypes>;
    int unsupported = 0;
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &local_unsupported, &unsupported);
    if (unsupported)
    {
        throw std::invalid_argument("coupledNonlinear requires an explicitly supported native driver on "
                                    "unchanged geometry; custom momentum, free-surface, boiling, and scalar "
                                    "source-decay paths are not supported.");
    }
#endif
}

template<TpetraTypePack Pack> bool FluidSolver<Pack>::supports_coupled_nonlinear() const noexcept
{
    return d_has_base_momentum_equation && typeid(*this) == typeid(FluidSolver<Pack>);
}

template<TpetraTypePack Pack> CoupledNonlinearWorkspace* FluidSolver<Pack>::coupled_nonlinear_workspace()
{
    constexpr auto name = "coupled_nonlinear_workspace";
    if (!d_problem.contains(name))
        return &d_problem.template emplace_object<CoupledNonlinearWorkspace>(name);
    return &d_problem.template object<CoupledNonlinearWorkspace>(name);
}

template<TpetraTypePack Pack>
std::unique_ptr<CoupledNonlinearProblem> FluidSolver<Pack>::make_coupled_nonlinear_problem()
{
    if constexpr (std::same_as<Pack, DefaultTpetraTypes>)
        return std::make_unique<CoupledNonlinearProblem>(d_mesh, velocity(), pressure(),
            d_problem.boundary_conditions(), d_problem.time_options(), d_problem.time_options().nonlinear,
            pressure_reference_density(), volume_continuity_target(), nullptr, coupled_nonlinear_workspace());
    throw std::invalid_argument("coupledNonlinear requires the default Tpetra pack.");
}

/** Solve a private nonlinear timestep and publish only a qualified candidate. */
template<TpetraTypePack Pack> void FluidSolver<Pack>::solve_coupled_nonlinear()
{
    if (d_diagnostic_history_enabled)
    {
        d_pending_correction_norms.clear();
        d_accepted_pressure_baseline.resize(d_mesh->num_owned_cells());
        for (size_t i = 0; i < d_accepted_pressure_baseline.size(); ++i)
            d_accepted_pressure_baseline[i] = pressure().value(static_cast<local_ordinal_type>(i));
        if (d_step_index == 0)
            d_accumulated_pressure_update = d_accepted_pressure_baseline;
    }
#ifdef SIMPLEFLUID_ENABLE_NOX
    if constexpr (std::same_as<Pack, DefaultTpetraTypes>)
    {
        const auto& time_options = d_problem.time_options();
        const auto native_setup_start = std::chrono::steady_clock::now();
        auto owned_problem = make_coupled_nonlinear_problem();
        auto& problem = *owned_problem;
        auto callbacks = problem.callbacks();
        auto state = problem.pack_initial();
        const double local_native_setup =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - native_setup_start).count();
        if (!d_nonlinear_solver)
            d_nonlinear_solver = std::make_unique<NOXNonlinearSolver>(callbacks);
        else
            d_nonlinear_solver->set_callbacks(callbacks);
        auto result = d_nonlinear_solver->solve(*state, time_options.nonlinear, d_problem.linear_options());
        Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_native_setup,
            &result.native_setup_seconds);
        if (!result.converged)
            throw std::runtime_error("FluidSolver coupled nonlinear solve failed: " + result.reason);
        typename Pack::vector_type final_residual(callbacks.map, true);
        if (!callbacks.residual(*state, final_residual))
            throw std::runtime_error("FluidSolver nonlinear final residual evaluation failed.");
        ++result.residual_evaluations;
        const auto continuity = problem.continuity();
        if (!std::isfinite(continuity.maximum) || continuity.maximum > time_options.nonlinear.continuity_tolerance)
            throw std::runtime_error("FluidSolver nonlinear candidate failed the physical continuity gate.");

        // The supported pressure-Neumann problem fixes the minimum cell GID.
        // Enforce that row absolutely; a large initial pressure must not loosen
        // its gauge through the relative component residual criterion.
        const auto gauge_gid = d_mesh->owned_cell_map()->getMinAllGlobalIndex();
        scalar_type local_gauge_error{};
        {
            const auto solved = state->getLocalViewHost(Tpetra::Access::ReadOnly);
            for (size_t cell = 0; cell < d_mesh->num_owned_cells(); ++cell)
                if (d_mesh->owned_cell_map()->getGlobalElement(static_cast<local_ordinal_type>(cell)) == gauge_gid)
                    local_gauge_error = std::abs(solved(4 * cell + 3, 0)) / time_options.nonlinear.pressure_scale;
        }
        if (global_sum(local_gauge_error) > time_options.nonlinear.absolute_tolerance)
            throw std::runtime_error("FluidSolver nonlinear candidate failed the pressure gauge gate.");

        // Keep historical momentum diagnostics as a physical velocity update
        // norm; equation residuals have separate nonlinear diagnostics.
        scalar_type local_update_squared{};
        {
            const auto solved = state->getLocalViewHost(Tpetra::Access::ReadOnly);
            const auto before = velocity().owned_read_view();
            for (size_t cell = 0; cell < d_mesh->num_owned_cells(); ++cell)
            {
                const auto lid = static_cast<local_ordinal_type>(cell);
                for (int component = 0; component < 3; ++component)
                {
                    const auto difference = solved(4 * cell + component, 0) - before(lid, component);
                    local_update_squared += difference * difference * d_mesh->cell_volume(lid);
                }
            }
        }
        const auto momentum_update = std::sqrt(global_sum(local_update_squared));
        step_statistics_type statistics;
        statistics.converged = true;
        statistics.nonlinear_iterations = result.nonlinear_iterations;
        statistics.linear_solves = result.linear_solves;
        statistics.krylov_iterations = result.krylov_iterations;
        statistics.achieved_tolerance = result.achieved_linear_tolerance;
        statistics.momentum = momentum_update;
        statistics.pressure = result.achieved_linear_tolerance;
        statistics.continuity = continuity.l2;
        residual_type residuals;
        residuals.momentum = momentum_update;
        residuals.pressure = result.achieved_linear_tolerance;
        residuals.continuity = continuity.l2;
        residuals.achieved_tolerance = result.achieved_linear_tolerance;
        residuals.linear_iterations = result.krylov_iterations;

        problem.commit(*state, velocity(), pressure(), projected_face_fluxes());
        const auto native = problem.statistics();
        const std::array<unsigned long long, 8> local_native{native.workspace_builds, native.workspace_reuses,
            native.geometry_builds, native.operator_builds, native.graph_reuses, native.schur_builds,
            native.preconditioner_builds, native.preconditioner_refreshes};
        std::array<unsigned long long, 8> global_native{};
        Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX,
            static_cast<int>(local_native.size()), local_native.data(), global_native.data());
        result.native_workspace_builds = global_native[0];
        result.native_workspace_reuses = global_native[1];
        result.native_geometry_builds = global_native[2];
        result.native_operator_builds = global_native[3];
        result.native_graph_reuses = global_native[4];
        result.native_schur_builds = global_native[5];
        result.native_preconditioner_builds = global_native[6];
        result.native_preconditioner_refreshes = global_native[7];
        d_last_step_statistics = statistics;
        pressure_velocity_residuals() = residuals;
        d_last_volume_continuity_residuals = continuity;
        d_last_nonlinear_result = std::move(result);
        return;
    }
#endif
    throw std::invalid_argument("coupledNonlinear requires the NOX-enabled default Tpetra pack.");
}

/**
 * @brief Execute the configured SIMPLE, PISO, PIMPLE, or coupled loop.
 *
 * @tparam Pack Tpetra type pack.
 * @throws std::invalid_argument if a segregated loop has no required correctors.
 */
template<TpetraTypePack Pack> void FluidSolver<Pack>::solve_pressure_velocity_coupling()
{
    const auto phase_timing = this->d_solver_timings.scope(SolverPhase::PressureVelocity);
    if (d_problem.time_options().pressure_velocity_coupling == PressureVelocityCoupling::CoupledNonlinear)
    {
        validate_pressure_velocity_selection();
        solve_coupled_nonlinear();
        return;
    }
    if (const auto* target = volume_continuity_target())
    {
        target->validate(*d_mesh, "FluidSolver volume-continuity target");
    }
    pressure_velocity_residuals() = {};
    if (d_problem.time_options().pressure_velocity_coupling == PressureVelocityCoupling::CoupledKrylov)
    {
        solve_coupled_krylov();
        return;
    }

    if (d_problem.time_options().n_pressure_correctors < 1)
    {
        throw std::invalid_argument("FluidSolver requires at least one pressure corrector.");
    }
    if (d_problem.time_options().n_outer_correctors < 1)
    {
        throw std::invalid_argument("FluidSolver requires at least one outer corrector.");
    }

    const auto pressure_corrections =
        d_problem.time_options().pressure_velocity_coupling == PressureVelocityCoupling::SIMPLE
            ? 1
            : d_problem.time_options().n_pressure_correctors;
    const auto outer_corrections =
        d_problem.time_options().pressure_velocity_coupling == PressureVelocityCoupling::PIMPLE
            ? d_problem.time_options().n_outer_correctors
            : 1;

    for (int outer = 0; outer < outer_corrections; ++outer)
    {
        ++d_last_step_statistics.nonlinear_iterations;
        d_last_step_statistics.add(run_momentum_predictor());

        typename pressure_projection_driver_type::ProjectionResult result;
        for (int corrector = 0; corrector < pressure_corrections; ++corrector)
        {
            result = run_pressure_correction(corrector != 0);
            d_last_step_statistics.add(result.linear_solve);
        }

        pressure_velocity_residuals().pressure = result.pressure_correction;
        pressure_velocity_residuals().continuity = result.continuity;
    }
    pressure_velocity_residuals().linear_iterations = d_last_step_statistics.krylov_iterations;
    pressure_velocity_residuals().achieved_tolerance = d_last_step_statistics.achieved_tolerance;
}

/** @brief Tighten an already predicted native state against the active target. */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::refine_volume_continuity(int maximum_corrections, scalar_type maximum_residual)
    -> continuity_residual_type
{
    if (volume_continuity_target() == nullptr)
    {
        throw std::logic_error("Strict volume-continuity refinement requires a native active target.");
    }
    if (maximum_corrections < 0 || !std::isfinite(maximum_residual) || maximum_residual < scalar_type{})
    {
        throw std::invalid_argument("Volume-continuity refinement controls must be finite and non-negative.");
    }
    auto residuals = d_last_volume_continuity_residuals;
    bool reuse_predictor =
        d_problem.time_options().pressure_velocity_coupling != PressureVelocityCoupling::CoupledKrylov;
    for (int correction = 0; correction < maximum_corrections && residuals.maximum > maximum_residual; ++correction)
    {
        const auto result = run_pressure_correction(reuse_predictor);
        reuse_predictor = true;
        d_last_step_statistics.add(result.linear_solve);
        pressure_velocity_residuals().pressure = result.pressure_correction;
        pressure_velocity_residuals().continuity = result.continuity;
        residuals = result.continuity_residuals;
    }
    d_last_volume_continuity_residuals = residuals;
    return residuals;
}

} // namespace SimpleFluid
