/**
 * @file FluidSolver.tcc
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Native solver setup, field access, geometry refresh and timestep lifecycle.
 * @version 0.1
 * @date 2026-06-21
 *
 * @copyright Copyright (c) 2026
 *
 */

#include "equations/EquationValidation.hh"
#include "geometry/MeshConcepts.hh"
#include "solvers/FluidSolver.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <stdexcept>
#include <utility>

namespace SimpleFluid
{
// Keep the caller API out of line: explicit instantiation supplies new DSO
// symbols, preventing new timing headers from silently using an old layout.
template<TpetraTypePack Pack>
SolverTimings::snapshot_type FluidSolver<Pack>::solver_phase_timings() const noexcept
{
    return d_solver_timings.snapshot();
}

template<TpetraTypePack Pack>
SolverPhaseTiming FluidSolver<Pack>::solver_phase_timing(SolverPhase phase) const
{
    return d_solver_timings.query(phase);
}

template<TpetraTypePack Pack>
void FluidSolver<Pack>::reset_solver_phase_timings()
{
    d_solver_timings.reset();
}

/**
 * @brief Validate and return a runtime mesh handle.
 *
 * @tparam Pack Tpetra type pack.
 * @param mesh Candidate mesh handle.
 * @return Validated non-null handle.
 * @throws std::invalid_argument if the handle is null.
 */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::require_mesh_handle(
    SP<const mesh_type> mesh) -> SP<const mesh_type>
{
    return EquationValidation::require_non_null_mesh(
        std::move(mesh), "FluidSolver");
}

/** Construct on a retained mutable native runtime handle. */
template<TpetraTypePack Pack>
FluidSolver<Pack>::FluidSolver(
    SP<mesh_type> mesh,
    BoundaryConditionSet boundary_conditions,
    TimeStepperOptions time_options,
    LinearSolverOptions linear_options)
    : FluidSolver(
          SP<const mesh_type>(mesh),
          std::move(boundary_conditions),
          time_options,
          linear_options,
          true,
          mesh)
{
}

/**
 * @brief Construct a fluid solver from a type-erased mesh handle.
 *
 * @tparam Pack Tpetra type pack.
 * @param mesh Computational mesh handle.
 * @param boundary_conditions Velocity and pressure boundary conditions.
 * @param time_options Time-stepping and coupling options.
 * @param linear_options Linear solver options.
 * @throws std::invalid_argument if the mesh or time-step options are invalid.
 */
template<TpetraTypePack Pack>
FluidSolver<Pack>::FluidSolver(
    SP<const mesh_type> mesh,
    BoundaryConditionSet boundary_conditions,
    TimeStepperOptions time_options,
    LinearSolverOptions linear_options)
    : FluidSolver(
          std::move(mesh),
          std::move(boundary_conditions),
          time_options,
          linear_options,
          true)
{
}

/** Construct a derived solver while retaining controlled mutable ownership. */
template<TpetraTypePack Pack>
FluidSolver<Pack>::FluidSolver(
    SP<mesh_type> mesh,
    BoundaryConditionSet boundary_conditions,
    TimeStepperOptions time_options,
    LinearSolverOptions linear_options,
    DeferredMomentumEquationTag)
    : FluidSolver(
          SP<const mesh_type>(mesh),
          std::move(boundary_conditions),
          time_options,
          linear_options,
          false,
          mesh)
{
}

/**
 * @brief Construct a derived solver while deferring momentum-equation registration.
 *
 * @tparam Pack Tpetra type pack.
 * @param mesh Computational mesh handle.
 * @param boundary_conditions Velocity and pressure boundary conditions.
 * @param time_options Time-stepping and coupling options.
 * @param linear_options Linear solver options.
 * @param tag Deferred-registration dispatch tag.
 * @throws std::invalid_argument if the mesh or time-step options are invalid.
 */
template<TpetraTypePack Pack>
FluidSolver<Pack>::FluidSolver(
    SP<const mesh_type> mesh,
    BoundaryConditionSet boundary_conditions,
    TimeStepperOptions time_options,
    LinearSolverOptions linear_options,
    DeferredMomentumEquationTag)
    : FluidSolver(
          std::move(mesh),
          std::move(boundary_conditions),
          time_options,
          linear_options,
          false)
{
}

/**
 * @brief Initialize common fields, equations, and pressure-coupling workspaces.
 *
 * @tparam Pack Tpetra type pack.
 * @param mesh Computational mesh handle.
 * @param boundary_conditions Velocity and pressure boundary conditions.
 * @param time_options Time-stepping and coupling options.
 * @param linear_options Linear solver options.
 * @param register_momentum_equation Whether to register the base momentum equation.
 * @throws std::invalid_argument if the time step is non-positive.
 */
template<TpetraTypePack Pack>
FluidSolver<Pack>::FluidSolver(
    SP<const mesh_type> mesh,
    BoundaryConditionSet boundary_conditions,
    TimeStepperOptions time_options,
    LinearSolverOptions linear_options,
    bool register_momentum_equation,
    SP<mesh_type> mutable_mesh)
    : d_mesh(require_mesh_handle(std::move(mesh))),
      d_momentum_driver(d_mesh),
      d_pressure_driver(d_mesh),
      d_problem(d_mesh,
                std::move(boundary_conditions),
                time_options,
                linear_options)
{
    retain_mutable_mesh_handle(std::move(mutable_mesh));
    d_has_base_momentum_equation = register_momentum_equation;
    d_nonlinear_geometry_epoch = mesh_geometry_epoch(*d_mesh);

    if (d_problem.time_options().time_step <= 0.0)
    {
        throw std::invalid_argument(
            "FluidSolver requires a positive time step.");
    }

    auto pressure_linear_options = d_problem.linear_options();
    pressure_linear_options.preconditioner =
        LinearPreconditioner::MueLu;
    // Reuse the pressure preconditioner while the compact operator is unchanged.
    pressure_linear_options.reuse_preconditioner = true;
    d_pressure_driver.set_linear_solver_options(pressure_linear_options);
    d_problem.add_field(ScalarCellFieldDescriptor<Pack>("pressure"));
    d_problem.add_field(
        ScalarCellFieldDescriptor<Pack>("pressure_correction"));
    d_problem.add_field(VectorCellFieldDescriptor<Pack>("velocity"));
    d_problem.add_field(
        VectorCellFieldDescriptor<Pack>("predictor_pressure_gradient"));
    d_problem.add_field(
        VectorCellFieldDescriptor<Pack>("pressure_velocity_predictor"));
    d_problem.add_field(ScalarFaceFieldDescriptor<Pack>("old_face_flux"));
    d_problem.add_field(
        ScalarFaceFieldDescriptor<Pack>("projected_face_flux"));

    {
        d_problem.template emplace_object<velocity_boundary_cache_type>(
            "velocity_boundary_cache",
            FVM::cache_velocity_boundary_conditions<Pack>(
                d_mesh, d_problem.boundary_conditions()));
        d_problem.template emplace_object<native_face_flux_workspace_type>(
            "pressure_face_flux_workspace", d_mesh);
        if (register_momentum_equation)
        {
            d_problem.template emplace_object<momentum_equation_type>("momentum_equation", d_mesh);
        }
        d_problem.template emplace_object<pressure_projection_type>("pressure_projection", d_mesh,
            d_problem.boundary_conditions().pressure,
            d_problem.time_options().pressure_gradient_scheme);
        d_problem.template emplace_object<native_coupled_solver_type>(
            "coupled_pressure_velocity_solver", d_mesh, d_momentum_driver.assembly_workspace());
    }
    d_problem.template emplace_object<residual_type>("pressure_velocity_residuals");
}

/** Retain a controlled mutable view of the exact native runtime handle. */
template<TpetraTypePack Pack>
void FluidSolver<Pack>::retain_mutable_mesh_handle(SP<mesh_type> mesh)
{
    d_mutable_mesh.reset();
    if (!mesh)
    {
        return;
    }

    const SP<const mesh_type> mutable_view = mesh;
    const bool same_owner =
        !mutable_view.owner_before(d_mesh)
        && !d_mesh.owner_before(mutable_view);
    if (mesh.get() != d_mesh.get() || !same_owner)
    {
        throw std::invalid_argument(
            "FluidSolver mutable and const mesh views must share the same "
            "runtime handle.");
    }

    // A mutable shared_ptr to the handle object alone is not a geometry-
    // mutation capability. Preserve const observer behavior unless
    // the handle retains an actual mutable native concrete mesh.
    if (mesh->has_mutable_geometry())
    {
        d_mutable_mesh = std::move(mesh);
    }
}

/** Refresh momentum plus the common pressure/flux/output geometry state. */
template<TpetraTypePack Pack>
void FluidSolver<Pack>::refresh_geometry_dependent_state()
{
    {
        native_momentum_equation().refresh_geometry();
    }
    refresh_pressure_velocity_geometry_state();
}

/** Refresh base pressure coupling while retaining compatible storage and geometry. */
template<TpetraTypePack Pack>
void FluidSolver<Pack>::refresh_pressure_velocity_geometry_state()
{
    {
        native_velocity_boundary_cache() = FVM::cache_velocity_boundary_conditions<Pack>(
            d_mesh, d_problem.boundary_conditions());
        native_pressure_face_flux_workspace().refresh_geometry();
        // Both owners use the same immutable metrics and keep separate scratch.
        native_pressure_projection().d_face_flux_workspace.refresh_geometry(
            native_pressure_face_flux_workspace().shared_geometry());
        d_pressure_driver.refresh_geometry(native_pressure_projection());
        native_coupled_pressure_velocity_solver().clear_cache();
    }
    d_vtu_topology.reset();
    d_vtu_geometry_epoch = d_mesh->geometry_epoch();
}

/**
 * @brief Return the immutable physical gauge-pressure field.
 *
 * @tparam Pack Tpetra type pack.
 * @return Problem-owned pressure field in Pa.
 */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::pressure() const noexcept -> const field_type&
{
    return d_problem.template object<field_type>("pressure");
}

/**
 * @brief Return the immutable cell-centered velocity field.
 *
 * @tparam Pack Tpetra type pack.
 * @return Problem-owned velocity field.
 */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::velocity() const noexcept
    -> const velocity_field_type&
{
    return d_problem.template object<velocity_field_type>("velocity");
}

/**
 * @brief Return the mutable physical gauge-pressure field.
 *
 * @tparam Pack Tpetra type pack.
 * @return Problem-owned pressure field in Pa.
 */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::pressure() noexcept -> field_type&
{
    return d_problem.template object<field_type>("pressure");
}

/**
 * @brief Return the mutable cell-centered velocity field.
 *
 * @tparam Pack Tpetra type pack.
 * @return Problem-owned velocity field.
 */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::velocity() noexcept -> velocity_field_type&
{
    return d_problem.template object<velocity_field_type>("velocity");
}

/**
 * @brief Return the latest pressure-velocity residual summary.
 *
 * @tparam Pack Tpetra type pack.
 * @return Residuals recorded by the most recent coupling solve.
 */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::last_pressure_velocity_residuals() const noexcept
    -> const residual_type&
{
    return pressure_velocity_residuals();
}

/**
 * @brief Return the independently configurable pressure solver policy.
 */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::pressure_linear_solver_options() const noexcept
    -> const LinearSolverOptions&
{

    return d_pressure_driver.linear_solver_options();
}

/** Validate the entire policy collectively before publishing an override. */
template<TpetraTypePack Pack>
void FluidSolver<Pack>::set_momentum_linear_solver_options(LinearSolverOptions options)
{
    std::exception_ptr failure;
    try { BelosLinearSolver<Pack>::validate_options(options); }
    catch (...) { failure = std::current_exception(); }
    const auto comm = d_mesh->owned_cell_map()->getComm();
    const int local_invalid = failure ? 1 : 0;
    int invalid = 0;
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &local_invalid, &invalid);
    if (invalid)
    {
        if (failure) std::rethrow_exception(failure);
        throw std::invalid_argument("Invalid momentum linear policy on another rank.");
    }
    const std::array<double, 6> local{static_cast<double>(options.max_iterations), options.tolerance,
        static_cast<double>(options.verbosity), static_cast<double>(options.backend),
        static_cast<double>(options.preconditioner), options.reuse_preconditioner ? 1.0 : 0.0};
    std::array<double, 6> minimum{}, maximum{};
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, 6, local.data(), minimum.data());
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 6, local.data(), maximum.data());
    if (minimum != maximum)
        throw std::invalid_argument("Momentum linear policy must agree on every mesh rank.");
    d_momentum_linear_options = std::move(options);
}

/**
 * @brief Replace the pressure solver policy without changing transport
 *        equation choices.
 */
template<TpetraTypePack Pack>
void FluidSolver<Pack>::set_pressure_linear_solver_options(
    LinearSolverOptions options)
{
    d_pressure_driver.set_linear_solver_options(std::move(options));
}

/** @brief Return the corrected pressure-projection algorithm. */
template<TpetraTypePack Pack>
PressureProjectionMethod FluidSolver<Pack>::pressure_projection_method() const noexcept
{

    return d_pressure_driver.projection_method();
}

/** @brief Select the corrected pressure-projection algorithm. */
template<TpetraTypePack Pack>
void FluidSolver<Pack>::set_pressure_projection_method(PressureProjectionMethod method)
{
    d_pressure_driver.set_projection_method(native_pressure_projection(), method);
}

/** @brief Return the mapped-mesh momentum equation. */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::native_momentum_equation()
    -> momentum_equation_type&
{
    return d_problem.template object<momentum_equation_type>(
        "momentum_equation");
}

/** @brief Return the mapped-mesh pressure projection equation. */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::native_pressure_projection()
    -> pressure_projection_type&
{
    return d_problem.template object<pressure_projection_type>(
        "pressure_projection");
}

/** @brief Return the mapped-mesh monolithic pressure-velocity solver. */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::native_coupled_pressure_velocity_solver() -> native_coupled_solver_type&
{
    return d_problem.template object<native_coupled_solver_type>("coupled_pressure_velocity_solver");
}

/** @brief Return cached boundary data for stored velocity fields. */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::native_velocity_boundary_cache()
    -> velocity_boundary_cache_type&
{
    return d_problem.template object<velocity_boundary_cache_type>(
        "velocity_boundary_cache");
}

/** @brief Return the mapped-mesh Rhie-Chow workspace. */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::native_pressure_face_flux_workspace()
    -> native_face_flux_workspace_type&
{
    return d_problem.template object<native_face_flux_workspace_type>(
        "pressure_face_flux_workspace");
}

/**
 * @brief Return the mutable pressure-correction field.
 *
 * @tparam Pack Tpetra type pack.
 * @return Problem-owned pressure-correction field.
 */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::pressure_correction() -> field_type&
{
    return d_problem.template object<field_type>("pressure_correction");
}

/**
 * @brief Return the cached pressure gradient used by the momentum predictor.
 *
 * @tparam Pack Tpetra type pack.
 * @return Problem-owned pressure-gradient field.
 */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::predictor_pressure_gradient()
    -> velocity_field_type&
{
    return d_problem.template object<velocity_field_type>(
        "predictor_pressure_gradient");
}

/**
 * @brief Return the velocity snapshot used to measure predictor updates.
 *
 * @tparam Pack Tpetra type pack.
 * @return Problem-owned predictor velocity field.
 */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::predictor_velocity() -> velocity_field_type&
{
    return d_problem.template object<velocity_field_type>(
        "pressure_velocity_predictor");
}

/**
 * @brief Return face fluxes evaluated before the current correction.
 *
 * @tparam Pack Tpetra type pack.
 * @return Problem-owned old face-flux field.
 */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::old_face_fluxes() -> face_flux_field_type&
{
    return d_problem.template object<face_flux_field_type>("old_face_flux");
}

/**
 * @brief Return pressure-corrected face fluxes.
 *
 * @tparam Pack Tpetra type pack.
 * @return Problem-owned projected face-flux field.
 */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::pressure_corrected_face_fluxes() const -> const face_flux_field_type&
{
    // Compare stored-field RTTI where the registry was populated. Hidden type
    // names in a client image need not share libc++'s type-info identity.
    return d_problem.template object<face_flux_field_type>(
        "projected_face_flux");
}

template<TpetraTypePack Pack>
auto FluidSolver<Pack>::projected_face_fluxes() -> face_flux_field_type&
{
    return d_problem.template object<face_flux_field_type>(
        "projected_face_flux");
}

/**
 * @brief Return mutable pressure-velocity residual storage.
 *
 * @tparam Pack Tpetra type pack.
 * @return Problem-owned residual summary.
 */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::pressure_velocity_residuals() -> residual_type&
{
    return d_problem.template object<residual_type>(
        "pressure_velocity_residuals");
}

/**
 * @brief Return immutable pressure-velocity residual storage.
 *
 * @tparam Pack Tpetra type pack.
 * @return Problem-owned residual summary.
 */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::pressure_velocity_residuals() const
    -> const residual_type&
{
    return d_problem.template object<residual_type>(
        "pressure_velocity_residuals");
}

/**
 * @brief Reset per-step statistics and synchronize initial velocity ghosts.
 *
 * @tparam Pack Tpetra type pack.
 */
template<TpetraTypePack Pack>
void FluidSolver<Pack>::begin_step()
{
    if(d_diagnostic_history_enabled) {
    d_pending_correction_norms.clear();
    d_accepted_pressure_baseline.resize(d_mesh->num_owned_cells());
    for(size_t i=0;i<d_accepted_pressure_baseline.size();++i)
        d_accepted_pressure_baseline[i]=pressure().value(static_cast<local_ordinal_type>(i));
    if(d_step_index==0) d_accumulated_pressure_update=d_accepted_pressure_baseline;
    }
    d_last_step_statistics = {};
    d_last_volume_continuity_residuals = {};
    if (d_step_index == 0)
    {
        d_mesh->sync_periodic_boundaries(velocity());
    }
}

/** @brief Retain one validated target for every corrector in a coupling solve. */
template<TpetraTypePack Pack>
void FluidSolver<Pack>::set_volume_continuity_target(const continuity_target_type& target)
{

    target.validate(*d_mesh, "FluidSolver volume-continuity target");
    d_volume_continuity_target = target;
}

/** @brief Clear the opt-in target without changing fixed-grid state. */
template<TpetraTypePack Pack> void FluidSolver<Pack>::clear_volume_continuity_target() noexcept
{
    d_volume_continuity_target.reset();
    invalidate_pressure_predictor();
}

/**
 * @brief Finalize residual statistics, synchronization, time, and step index.
 *
 * @tparam Pack Tpetra type pack.
 */
template<TpetraTypePack Pack>
void FluidSolver<Pack>::finish_step()
{
    d_last_step_statistics.momentum =
        pressure_velocity_residuals().momentum;
    d_last_step_statistics.pressure =
        pressure_velocity_residuals().pressure;
    d_last_step_statistics.continuity =
        pressure_velocity_residuals().continuity;
    {
        d_mesh->sync_periodic_boundaries(velocity());
    }
    if(d_diagnostic_history_enabled && d_accepted_pressure_baseline.size()==d_mesh->num_owned_cells()) {
        scalar_type local{};
        for(size_t i=0;i<d_accepted_pressure_baseline.size();++i) {
            const auto update=pressure().value(static_cast<local_ordinal_type>(i))-d_accepted_pressure_baseline[i];
            local+=update*update;
        }
        d_pressure_update_history.resize(static_cast<size_t>(d_step_index)+1);
        d_pressure_update_history[static_cast<size_t>(d_step_index)]=std::sqrt(global_sum(local));
    }
    if(d_diagnostic_history_enabled) {
        d_correction_norms_by_step.resize(static_cast<size_t>(d_step_index)+1);
        d_correction_norms_by_step[static_cast<size_t>(d_step_index)]=d_pending_correction_norms;
    }
    d_time += d_problem.time_options().time_step;
    ++d_step_index;
}

/**
 * @brief Replace the time step used by subsequent solver steps.
 *
 * @tparam Pack Tpetra type pack.
 * @param time_step Finite positive physical or pseudo-time step.
 */
template<TpetraTypePack Pack>
void FluidSolver<Pack>::set_time_step(
    scalar_type time_step)
{
    if (!std::isfinite(time_step)
        || time_step <= scalar_type{})
    {
        throw std::invalid_argument(
            "FluidSolver requires a finite positive time step.");
    }
    d_problem.time_options().time_step =
        static_cast<real_t>(time_step);
}

/**
 * @brief Compute the communicator-wide maximum accepted cell Courant number.
 *
 * @tparam Pack Tpetra type pack.
 * @return Maximum cell Courant number for the current time step and selected
 *         transport face flux.
 */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::maximum_courant_number() const
    -> scalar_type
{
    const auto& flux = courant_transport_face_fluxes();
    scalar_type local_maximum{};
    const auto current_time_step = time_step();
    for (size_t owned = 0;
         owned < d_mesh->num_owned_cells();
         ++owned)
    {
        const auto cell_lid =
            static_cast<local_ordinal_type>(owned);
        scalar_type absolute_flux_sum{};
        for (const auto face_lid : d_mesh->faces(cell_lid))
        {
            absolute_flux_sum +=
                std::abs(flux.local_value(face_lid));
        }
        local_maximum = std::max(
            local_maximum,
            scalar_type{0.5} * current_time_step
                * absolute_flux_sum
                / static_cast<scalar_type>(d_mesh->cell_volume(
                    cell_lid)));
    }

    scalar_type global_maximum{};
    Teuchos::reduceAll(
        *d_mesh->owned_cell_map()->getComm(),
        Teuchos::REDUCE_MAX,
        1,
        &local_maximum,
        &global_maximum);
    return global_maximum;
}

/** @brief Select absolute projected flux for the fixed-grid Courant diagnostic. */
template<TpetraTypePack Pack>
auto FluidSolver<Pack>::courant_transport_face_fluxes() const -> const face_flux_field_type&
{
    return pressure_corrected_face_fluxes();
}

/**
 * @brief Advance the base fluid solver by one physical time step.
 *
 * @tparam Pack Tpetra type pack.
 */
template<TpetraTypePack Pack>
void FluidSolver<Pack>::step()
{
    const auto phase_timing = this->d_solver_timings.scope(SolverPhase::Step);
    validate_pressure_velocity_selection();
    if (d_problem.time_options().pressure_velocity_coupling == PressureVelocityCoupling::CoupledNonlinear)
    {
        // The nonlinear problem owns all trial fields. Do not reset accepted
        // statistics or publish trial ghosts through begin_step().
        {
            const auto coupling_timing = this->d_solver_timings.scope(SolverPhase::PressureVelocity);
            solve_coupled_nonlinear();
        }
        finish_step();
        return;
    }
    begin_step();
    solve_pressure_velocity_coupling();
    finish_step();
}

/**
 * @brief Advance one step and emit rank-zero progress.
 *
 * @tparam Pack Tpetra type pack.
 * @param progress_output Progress stream receiving the summary.
 */
template<TpetraTypePack Pack>
void FluidSolver<Pack>::step(ProgressStream& progress_output)
{
    step();
    write_step_progress(
        progress_output, d_problem.time_options().steps);
}

/**
 * @brief Advance a requested number of physical steps.
 *
 * @tparam Pack Tpetra type pack.
 * @param steps Number of steps to execute.
 * @throws std::invalid_argument if @p steps is negative.
 */
template<TpetraTypePack Pack>
void FluidSolver<Pack>::run(int steps)
{
    if (steps < 0)
    {
        throw std::invalid_argument(
            "FluidSolver::run steps cannot be negative.");
    }

    for (int step_id = 0; step_id < steps; ++step_id)
    {
        step();
    }
}

/**
 * @brief Advance several steps and emit one rank-zero progress line per step.
 *
 * @tparam Pack Tpetra type pack.
 * @param steps Number of steps to execute.
 * @param progress_output Progress stream receiving summaries.
 * @throws std::invalid_argument if @p steps is negative.
 */
template<TpetraTypePack Pack>
void FluidSolver<Pack>::run(
    int steps,
    ProgressStream& progress_output)
{
    if (steps < 0)
    {
        throw std::invalid_argument(
            "FluidSolver::run steps cannot be negative.");
    }

    const int final_step = d_step_index + steps;
    for (int step_id = 0; step_id < steps; ++step_id)
    {
        step();
        write_step_progress(progress_output, final_step);
    }
}

/**
 * @brief Write the latest step statistics on communicator rank zero.
 *
 * @tparam Pack Tpetra type pack.
 * @param progress_output Progress stream receiving the summary.
 * @param total_steps Final absolute step index for the current run.
 */
template<TpetraTypePack Pack>
void FluidSolver<Pack>::write_step_progress(
    ProgressStream& progress_output,
    int total_steps) const
{
    if (d_mesh->owned_cell_map()->getComm()->getRank() == 0)
    {
        progress_output.write(
            step_index(), total_steps, time(), d_last_step_statistics);
    }
}


} // namespace SimpleFluid
