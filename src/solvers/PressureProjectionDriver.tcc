/**
 * @file PressureProjectionDriver.tcc
 * @brief Pressure projection solve, workspace reuse and atomic publication.
 */
#pragma once

#include "FVM/MatrixOperators.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/EquationValidation.hh"
#include "solvers/PressureProjectionDriver.hh"
#include "solvers/ScaledLinearOperator.hh"
#include "solvers/details/AssembledPressureOperator.hh"
#include "solvers/details/PressureProjectionOperator.hh"

#include <Kokkos_Core.hpp>
#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <iomanip>
#include <limits>
#include <sstream>
#include <utility>

namespace SimpleFluid
{

namespace
{

/** Apply symmetric elimination to a compact matrix whose gauge row is already identity. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
Teuchos::RCP<typename Pack::matrix_type> eliminate_pressure_gauge_column(const MeshType& mesh,
    const Teuchos::RCP<typename Pack::matrix_type>& compact, typename Pack::global_ordinal_type gauge_gid,
    bool copy_values)
{
    const auto row_map = compact->getRowMap();
    const auto column_map = compact->getColMap();
    const auto graph = compact->getCrsGraph();
    auto matrix = compact;
    collective_detail::collective_local_validation(mesh, "Pressure gauge elimination",
        [&]
        {
            if (copy_values)
            {
                matrix = Teuchos::rcp(new typename Pack::matrix_type(graph));
                Kokkos::deep_copy(matrix->getLocalValuesHost(Tpetra::Access::OverwriteAll),
                    compact->getLocalValuesHost(Tpetra::Access::ReadOnly));
            }
            // The column map includes remote gauge neighbors. Zero only their
            // couplings to the gauge, preserving the positive neighbor diagonals.
            if (column_map->isNodeGlobalElement(gauge_gid))
            {
                const auto gauge_column = column_map->getLocalElement(gauge_gid);
                const auto gauge_row = row_map->getLocalElement(gauge_gid);
                const auto local_graph = graph->getLocalGraphHost();
                const auto values = matrix->getLocalValuesHost(Tpetra::Access::ReadWrite);
                for (size_t row = 0; row < row_map->getLocalNumElements(); ++row)
                {
                    if (static_cast<typename Pack::local_ordinal_type>(row) == gauge_row)
                        continue;
                    for (size_t entry = local_graph.row_map(row); entry < local_graph.row_map(row + 1); ++entry)
                    {
                        if (local_graph.entries(entry) == gauge_column)
                            values(entry) = typename Pack::scalar_type{};
                    }
                }
            }
        });
    if (copy_values)
        matrix->fillComplete(compact->getDomainMap(), compact->getRangeMap());
    return matrix;
}

} // namespace

namespace
{

template<class Entry> bool storage_aliases(const Entry& left, const Entry& right)
{
    return left.extent(0) != 0 && right.extent(0) != 0 && left.data() == right.data();
}

template<class Field> bool pressure_fields_alias(const Field& left, const Field& right)
{
    if (&left == &right)
        return true;
    const auto left_owned = left.owned_read_view();
    const auto left_overlap = left.local_read_view();
    const auto right_owned = right.owned_read_view();
    const auto right_overlap = right.local_read_view();
    return storage_aliases(left_owned, right_owned) || storage_aliases(left_overlap, right_overlap) ||
           storage_aliases(left_owned, right_overlap) || storage_aliases(left_overlap, right_owned);
}

template<class Field> void require_compatible_storage(const Field& field, const Field& candidate)
{
    const auto matches = [](const auto& storage, const auto& expected)
    {
        return storage.getGlobalLength() == expected.getGlobalLength() &&
               storage.getNumVectors() == expected.getNumVectors() &&
               storage.getMap()->locallySameAs(*expected.getMap());
    };
    if (!matches(field.owned_data(), candidate.owned_data()) ||
        !matches(field.overlap_data(), candidate.overlap_data()))
        throw std::invalid_argument("Pressure projection requires fields with the projector's storage layout.");
}

template<class Field> void copy_field(const Field& source, Field& destination)
{
    destination.owned_data().assign(source.owned_data());
    destination.overlap_data().assign(source.overlap_data());
}

template<class View> bool equal_field_values(const View& left, const View& right)
{
    if (left.extent(0) != right.extent(0) || left.extent(1) != right.extent(1))
        return false;
    for (std::size_t component = 0; component < left.extent(1); ++component)
        for (std::size_t row = 0; row < left.extent(0); ++row)
            if (left(row, component) != right(row, component))
                return false;
    return true;
}

template<class Field> bool matches_candidate(const Field& field, const Field& previous)
{
    return equal_field_values(field.owned_read_view(), previous.owned_read_view()) &&
           equal_field_values(field.local_read_view(), previous.local_read_view());
}

template<class Cache> bool equal_velocity_boundary_caches(const Cache& left, const Cache& right)
{
    if (left.type != right.type || left.type_by_name != right.type_by_name || left.value.size() != right.value.size())
        return false;
    for (const auto& [batch, values] : left.value)
    {
        const auto right_batch = right.value.find(batch);
        if (right_batch == right.value.end() || values.size() != right_batch->second.size())
            return false;
        if (!std::equal(values.begin(), values.end(), right_batch->second.begin(),
                [](const auto& a, const auto& b) { return a.x == b.x && a.y == b.y && a.z == b.z; }))
            return false;
    }
    return true;
}

bool equal_boundary_conditions(const BoundaryConditionMap& left, const BoundaryConditionMap& right)
{
    if (left.size() != right.size())
        return false;
    for (const auto& [name, condition] : left)
    {
        const auto other = right.find(name);
        if (other == right.end() || condition.type != other->second.type || condition.value != other->second.value ||
            condition.robin_coefficient != other->second.robin_coefficient)
            return false;
    }
    return true;
}

} // namespace

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
PressureProjectionDriver<Pack, MeshType>::PressureProjectionDriver(
    SP<const mesh_type> mesh, LinearSolverOptions linear_options)
    : d_mesh(EquationValidation::require_non_null_mesh(std::move(mesh), "PressureProjectionDriver")),
      d_linear_options(linear_options), d_cached_face_fluxes(d_mesh, "pressure_projection_face_flux"),
      d_flux_candidate(d_mesh, "pressure_flux_candidate"),
      d_correction_candidate(d_mesh, "pressure_correction_candidate"),
      d_pressure_candidate(d_mesh, "pressure_candidate"), d_velocity_candidate(d_mesh, "pressure_velocity_candidate")
{
    const auto owned_map = d_mesh->owned_cell_map();
    if (owned_map.is_null() || owned_map->getGlobalNumElements() == 0)
        throw std::runtime_error("PressureProjectionDriver requires an assembled mesh with at least one global cell.");
}

/** @brief Replace the pressure linear-solver policy. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void PressureProjectionDriver<Pack, MeshType>::set_linear_solver_options(LinearSolverOptions options)
{
    if (d_projection_method != PressureProjectionMethod::Anderson && options.backend == LinearSolverBackend::Cg)
        throw std::invalid_argument("FullOperator pressure projection requires a nonsymmetric Krylov backend.");
    if ((options.backend == LinearSolverBackend::Cg) != (d_linear_options.backend == LinearSolverBackend::Cg))
    {
        // CG eliminates the zero-pressure gauge column as well as its row.
        // Switching policies must rebuild that numerical operator before use.
        d_matrix_values_stale = true;
    }
    d_linear_options = std::move(options);
}

/** @brief Return the pressure linear-solver policy. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
const LinearSolverOptions& PressureProjectionDriver<Pack, MeshType>::linear_solver_options() const noexcept
{
    return d_linear_options;
}

/** @brief Validate the selected pressure algorithm and linear policy collectively. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void PressureProjectionDriver<Pack, MeshType>::validate_projection_policy(
    const equation_type& equation, PressureProjectionMethod method, const LinearSolverOptions& options) const
{
    std::exception_ptr failure;
    try
    {
        if (equation.d_mesh.get() != d_mesh.get())
            throw std::invalid_argument("Pressure projection driver and equation must use the same mesh.");
        BelosLinearSolver<Pack>::validate_options(options);
        if (method != PressureProjectionMethod::Anderson && method != PressureProjectionMethod::FullOperator &&
            method != PressureProjectionMethod::AssembledFullOperator)
            throw std::invalid_argument("Unknown PressureProjectionMethod value.");
        if (method == PressureProjectionMethod::AssembledFullOperator &&
            equation.d_gradient_scheme != FVM::CellGradientScheme::LeastSquares)
            throw std::invalid_argument("AssembledFullOperator requires the least-squares pressure gradient.");
        if (method != PressureProjectionMethod::Anderson && options.backend == LinearSolverBackend::Cg)
            throw std::invalid_argument("FullOperator pressure projection requires a nonsymmetric Krylov backend.");
    }
    catch (...)
    {
        failure = std::current_exception();
    }
    const auto comm = d_mesh->owned_cell_map()->getComm();
    const int local_invalid = failure ? 1 : 0;
    int invalid = 0;
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &local_invalid, &invalid);
    if (invalid)
    {
        if (failure)
            std::rethrow_exception(failure);
        throw std::invalid_argument("Invalid pressure-projection policy on another rank.");
    }
    const std::array<double, 9> local{static_cast<double>(options.max_iterations), options.tolerance,
        static_cast<double>(options.verbosity), static_cast<double>(options.backend),
        static_cast<double>(options.preconditioner), options.reuse_preconditioner ? 1.0 : 0.0,
        static_cast<double>(method), options.absolute_tolerance, static_cast<double>(equation.d_gradient_scheme)};
    std::array<double, 9> minimum{}, maximum{};
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, static_cast<int>(local.size()), local.data(), minimum.data());
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, static_cast<int>(local.size()), local.data(), maximum.data());
    if (minimum != maximum)
        throw std::invalid_argument("Pressure-projection policy must agree on every mesh rank.");
}

/** @brief Select the corrected pressure-projection algorithm. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void PressureProjectionDriver<Pack, MeshType>::set_projection_method(
    const equation_type& equation, PressureProjectionMethod method)
{
    validate_projection_policy(equation, method, d_linear_options);
    d_projection_method = method;
    if (method != PressureProjectionMethod::AssembledFullOperator)
    {
        d_symmetric_preconditioning_matrix = Teuchos::null;
        d_assembled_matrix = Teuchos::null;
        d_pressure_channel_map = Teuchos::null;
        d_pressure_face_import = Teuchos::null;
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void PressureProjectionDriver<Pack, MeshType>::refresh_geometry(const equation_type& equation)
{
    invalidate_predictor();
    d_rhs_norm_reference = {};
    d_matrix_values_stale = true;
    collective_detail::collective_local_validation(*d_mesh, "Pressure projection geometry refresh",
        [&]
        {
            if (equation.d_mesh.get() != d_mesh.get())
                throw std::invalid_argument("Pressure projection driver and equation must use the same mesh.");
            equation.refresh_geometry();
        });
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void PressureProjectionDriver<Pack, MeshType>::rebuild_matrix(const equation_type& equation) const
{
    invalidate_predictor();
    collective_detail::collective_local_validation(*d_mesh, "Pressure projection matrix rebuild",
        [&]
        {
            if (equation.d_mesh.get() != d_mesh.get())
                throw std::invalid_argument("Pressure projection driver and equation must use the same mesh.");
        });
    equation.validate_fixed_boundary_flux_provider();
    update_matrix(equation, false);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void PressureProjectionDriver<Pack, MeshType>::update_matrix(
    const equation_type& equation, bool allow_graph_reuse) const
{
    d_assembled_values_stale = true;
    d_matrix_values_stale = true;
    const auto& conditions = equation.d_pressure_correction_boundary_conditions;
    const auto& comm = *d_mesh->owned_cell_map()->getComm();
    const int local_graph_change =
        !allow_graph_reuse || !equal_boundary_conditions(d_matrix_boundary_conditions, conditions);
    int graph_change = 0;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &local_graph_change, &graph_change);
    if (graph_change)
        d_assembled_graph_stale = true;

    const auto gauge = equation.pressure_gauge();
    auto boundary_condition = [&](int batch_id, size_t)
    {
        const auto found = conditions.find(d_mesh->boundary_batch_name(batch_id));
        return found != conditions.end() ? found->second : BoundaryCondition{};
    };
    const bool symmetric = d_linear_options.backend == LinearSolverBackend::Cg;
    bool refreshed = false;
    bool values_changed = false;
    if (allow_graph_reuse && !d_cached_pressure_matrix.is_null())
    {
        try
        {
            refreshed = FVM::detail::refresh_pressure_poisson_matrix_values<Pack>(
                *d_mesh, gauge, boundary_condition, symmetric, *d_cached_pressure_matrix, values_changed);
        }
        catch (...)
        {
            d_cached_pressure_matrix = Teuchos::null;
            d_symmetric_preconditioning_matrix = Teuchos::null;
            d_linear_solver.notify_operator_values_changed();
            throw;
        }
    }
    if (!refreshed)
    {
        auto matrix = FVM::pressure_poisson_matrix<Pack>(*d_mesh, gauge, boundary_condition);
        if (symmetric && gauge)
            matrix = eliminate_pressure_gauge_column<Pack>(*d_mesh, matrix, *gauge, /*copy_values=*/false);
        d_cached_pressure_matrix = std::move(matrix);
    }
    if (!refreshed || values_changed)
    {
        d_symmetric_preconditioning_matrix = Teuchos::null;
        d_linear_solver.notify_operator_values_changed();
    }
    d_pressure_gauge_gid = gauge;
    d_matrix_boundary_conditions = conditions;
    d_matrix_geometry_epoch = mesh_geometry_epoch(*d_mesh);
    d_matrix_values_stale = false;
}

/**
 * @brief Solve for the pressure field (initialise with zero and sync
 *        periodic boundaries).
 *
 * @tparam Pack Tpetra type pack.
 * @param[out] pressure Pressure field to initialise.
 * @throws std::invalid_argument if the pressure field mesh does not match.
 */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void PressureProjectionDriver<Pack, MeshType>::solve(field_type& pressure)
{
    invalidate_predictor();
    collective_detail::collective_local_validation(*d_mesh, "Pressure reset",
        [&]
        {
            EquationValidation::require_mesh_match(*d_mesh, pressure, "PressureProjectionDriver");
            require_compatible_storage(pressure, d_correction_candidate);
        });

    pressure.owned_data().putScalar(0.0);
    d_mesh->sync_periodic_boundaries(pressure);
}

/**
 * @brief Perform the pressure projection step with a zero source term.
 *
 * @tparam Pack Tpetra type pack.
 * @param[in,out] pressure Pressure field (updated on output).
 * @param time_step Time-step size.
 * @param reference_density Density used to normalize pressure internally.
 * @param velocity_boundary_cache Cached velocity boundary conditions.
 * @param[in,out] velocity Velocity field corrected by the pressure
 *        gradient on output.
 */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto PressureProjectionDriver<Pack, MeshType>::project(const equation_type& equation, field_type& pressure,
    scalar_type time_step, scalar_type reference_density, const velocity_boundary_cache_type& velocity_boundary_cache,
    velocity_field_type& velocity) -> ProjectionResult
{
    const continuity_target_type zero_target(d_mesh);
    return project_impl(equation, pressure, time_step, reference_density, velocity_boundary_cache, velocity,
        zero_target, nullptr, false, false);
}

/** @brief Project against an integrated per-cell volume target. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto PressureProjectionDriver<Pack, MeshType>::project(const equation_type& equation, field_type& pressure,
    scalar_type time_step, scalar_type reference_density, const velocity_boundary_cache_type& velocity_boundary_cache,
    velocity_field_type& velocity, const continuity_target_type& continuity_target) -> ProjectionResult
{
    return project_impl(equation, pressure, time_step, reference_density, velocity_boundary_cache, velocity,
        continuity_target, nullptr, false, true);
}

/**
 * @brief Perform a pressure projection against accumulated physical pressure.
 *
 * @tparam Pack Tpetra type pack.
 * @param[in,out] pressure Accumulated physical gauge pressure in Pa.
 * @param[out] pressure_correction Physical pressure correction in Pa.
 * @param time_step Time-step size.
 * @param reference_density Density used to normalize pressure internally.
 * @param velocity_boundary_cache Cached velocity boundary conditions.
 * @param[in,out] velocity Velocity field corrected by the pressure update.
 * @return Projection statistics and the norm of the physical correction.
 */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto PressureProjectionDriver<Pack, MeshType>::project(const equation_type& equation, field_type& pressure,
    field_type& pressure_correction, scalar_type time_step, scalar_type reference_density,
    const velocity_boundary_cache_type& velocity_boundary_cache, velocity_field_type& velocity) -> ProjectionResult
{
    const continuity_target_type zero_target(d_mesh);
    return project_impl(equation, pressure_correction, time_step, reference_density, velocity_boundary_cache, velocity,
        zero_target, &pressure, false, false);
}

/** @brief Accumulated-pressure projection to an integrated volume target. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto PressureProjectionDriver<Pack, MeshType>::project(const equation_type& equation, field_type& pressure,
    field_type& pressure_correction, scalar_type time_step, scalar_type reference_density,
    const velocity_boundary_cache_type& velocity_boundary_cache, velocity_field_type& velocity,
    const continuity_target_type& continuity_target) -> ProjectionResult
{
    return project_impl(equation, pressure_correction, time_step, reference_density, velocity_boundary_cache, velocity,
        continuity_target, &pressure, false, true);
}

/**
 * @brief Reuse the preceding correction's final flux as the next PISO
 *        predictor.
 *
 * Consecutive pressure correctors do not change pressure or velocity between
 * calls. The preceding final Rhie--Chow reconstruction is therefore exactly
 * the next predictor flux, including its cached pressure gradient.
 */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto PressureProjectionDriver<Pack, MeshType>::project_reusing_cached_predictor(const equation_type& equation,
    field_type& pressure, field_type& pressure_correction, scalar_type time_step, scalar_type reference_density,
    const velocity_boundary_cache_type& velocity_boundary_cache, velocity_field_type& velocity) -> ProjectionResult
{
    const continuity_target_type zero_target(d_mesh);
    return project_impl(equation, pressure_correction, time_step, reference_density, velocity_boundary_cache, velocity,
        zero_target, &pressure, true, false);
}

/** @brief Reuse a predictor for the same target generation and geometry. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto PressureProjectionDriver<Pack, MeshType>::project_reusing_cached_predictor(const equation_type& equation,
    field_type& pressure, field_type& pressure_correction, scalar_type time_step, scalar_type reference_density,
    const velocity_boundary_cache_type& velocity_boundary_cache, velocity_field_type& velocity,
    const continuity_target_type& continuity_target) -> ProjectionResult
{
    return project_impl(equation, pressure_correction, time_step, reference_density, velocity_boundary_cache, velocity,
        continuity_target, &pressure, true, true);
}

/**
 * @brief Perform the pressure projection step: compute face velocities,
 *        assemble the pressure-Poisson RHS, solve for pressure, and
 *        correct the velocity field.
 *
 * @tparam Pack Tpetra type pack.
 * @param[in,out] pressure Pressure field (solved on output).
 * @param time_step Time-step size (must be positive).
 * @param reference_density Positive density used to convert the internally
 *        normalized correction to Pa.
 * @param velocity_boundary_cache Cached velocity boundary conditions.
 * @param[in,out] velocity Velocity field corrected by the pressure
 *        gradient on output.
 * @param right_hand_source Legacy per-cell Poisson source provider.
 * @throws std::invalid_argument on mesh mismatch or non-positive time
 *         step.
 */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto PressureProjectionDriver<Pack, MeshType>::project(const equation_type& equation, field_type& pressure,
    scalar_type time_step, scalar_type reference_density, const velocity_boundary_cache_type& velocity_boundary_cache,
    velocity_field_type& velocity, const source_type& right_hand_source) -> ProjectionResult
{
    invalidate_predictor();
    collective_detail::collective_local_validation(*d_mesh, "Legacy pressure projection time step",
        [&]
        {
            if (!std::isfinite(time_step) || time_step <= scalar_type{})
                throw std::invalid_argument("PressureProjectionDriver requires a finite positive time step.");
        });
    // Legacy source semantics assembled V*S beside -div(phi)/dt. Preserve
    // that algebra exactly by converting to Q_V = dt*V*S [m^3/s].
    auto continuity_target = continuity_target_type::from_integrated_rate_provider(
        d_mesh, [&](local_ordinal_type cell_lid)
        { return time_step * static_cast<scalar_type>(d_mesh->cell_volume(cell_lid)) * right_hand_source(cell_lid); },
        0, "Pressure projection compatibility source");
    return project_impl(equation, pressure, time_step, reference_density, velocity_boundary_cache, velocity,
        continuity_target, nullptr, false, false);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto PressureProjectionDriver<Pack, MeshType>::project_impl(const equation_type& equation,
    field_type& pressure_correction, scalar_type time_step, scalar_type reference_density,
    const velocity_boundary_cache_type& velocity_boundary_cache, velocity_field_type& velocity,
    const continuity_target_type& continuity_target, field_type* accumulated_pressure, bool reuse_cached_predictor_flux,
    bool enforce_global_compatibility) -> ProjectionResult
{
    // Even a rejected call consumes the preceding adjacent-corrector proof.
    const bool previous_predictor_valid = std::exchange(d_cached_predictor_flux_valid, false);
    validate_projection_policy(equation, d_projection_method, d_linear_options);
    collective_detail::collective_local_validation(*d_mesh, "Pressure projection input",
        [&]
        {
            EquationValidation::require_mesh_match(*d_mesh, pressure_correction, "PressureProjectionDriver");
            EquationValidation::require_mesh_match(*d_mesh, velocity, "PressureProjectionDriver");
            require_compatible_storage(pressure_correction, d_correction_candidate);
            require_compatible_storage(velocity, d_velocity_candidate);
            if (velocity_boundary_cache.mesh.get() != d_mesh.get())
                throw std::invalid_argument(
                    "Pressure projection requires a velocity boundary cache for the same mesh.");
            if (accumulated_pressure != nullptr)
            {
                EquationValidation::require_mesh_match(*d_mesh, *accumulated_pressure, "PressureProjectionDriver");
                require_compatible_storage(*accumulated_pressure, d_pressure_candidate);
                if (pressure_fields_alias(*accumulated_pressure, pressure_correction))
                    throw std::invalid_argument(
                        "PressureProjectionDriver requires distinct accumulated and correction pressure storage.");
            }
            if (!std::isfinite(time_step) || time_step <= scalar_type{})
                throw std::invalid_argument("PressureProjectionDriver requires a finite positive time step.");
            if (!std::isfinite(reference_density) || reference_density <= scalar_type{})
                throw std::invalid_argument("PressureProjectionDriver requires a finite positive reference density.");
        });
    const auto owned_map = d_mesh->owned_cell_map();
    const auto& comm = *owned_map->getComm();
    const std::array<scalar_type, 5> local_controls{time_step, reference_density,
        accumulated_pressure ? scalar_type{1} : scalar_type{}, static_cast<scalar_type>(reuse_cached_predictor_flux),
        static_cast<scalar_type>(enforce_global_compatibility)};
    std::array<scalar_type, 5> minimum_controls{}, maximum_controls{};
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, static_cast<int>(local_controls.size()), local_controls.data(),
        minimum_controls.data());
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, static_cast<int>(local_controls.size()), local_controls.data(),
        maximum_controls.data());
    if (minimum_controls != maximum_controls)
        throw std::invalid_argument("Pressure projection controls must agree on every mesh rank.");

    const auto geometry_epoch = mesh_geometry_epoch(*d_mesh);
    auto step = equation.prepare_projection(time_step, reference_density, velocity_boundary_cache, continuity_target,
        accumulated_pressure != nullptr, enforce_global_compatibility, d_pressure_gauge_gid);

    const int local_matrix_stale =
        d_cached_pressure_matrix.is_null() || d_matrix_values_stale || d_matrix_geometry_epoch != geometry_epoch ||
        !equal_boundary_conditions(d_matrix_boundary_conditions, equation.d_pressure_correction_boundary_conditions);
    int matrix_stale = 0;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &local_matrix_stale, &matrix_stale);
    if (matrix_stale)
        update_matrix(equation, true);
    step.gauge = d_pressure_gauge_gid;
    if (reuse_cached_predictor_flux)
    {
        const int local_invalid =
            !previous_predictor_valid || accumulated_pressure == nullptr || d_cached_predictor_equation != &equation ||
            d_cached_predictor_pressure != accumulated_pressure || d_cached_predictor_velocity != &velocity ||
            d_cached_target_generation != continuity_target.generation() ||
            d_cached_target_geometry_epoch != geometry_epoch || d_cached_predictor_time_step != time_step ||
            d_cached_predictor_reference_density != reference_density ||
            d_cached_predictor_gradient_scheme != equation.d_gradient_scheme ||
            d_cached_fixed_boundary_flux_generation != equation.d_fixed_boundary_flux_generation ||
            d_cached_fixed_boundary_flux_revision != equation.d_fixed_boundary_flux_revision ||
            d_cached_explicit_target != enforce_global_compatibility || !d_cached_predictor_boundary_cache;
        int invalid = 0;
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &local_invalid, &invalid);
        if (invalid)
            throw std::logic_error("PressureProjectionDriver requires unchanged inputs from the adjacent "
                                   "accumulated-pressure projection to reuse the predictor flux.");
        collective_detail::collective_local_validation(*d_mesh, "Pressure predictor input verification",
            [&]
            {
                if (!equal_velocity_boundary_caches(*d_cached_predictor_boundary_cache, step.flux_boundary) ||
                    !matches_candidate(*accumulated_pressure, d_pressure_candidate) ||
                    !matches_candidate(velocity, d_velocity_candidate))
                    throw std::logic_error(
                        "Pressure projection fields and boundary data changed after the preceding correction.");
            });
    }

    collective_detail::collective_local_validation(*d_mesh, "Pressure candidate preparation",
        [&]
        {
            copy_field(velocity, d_velocity_candidate);
            if (accumulated_pressure)
                copy_field(*accumulated_pressure, d_pressure_candidate);
            d_correction_candidate.owned_data().putScalar(scalar_type{});
            if (d_cached_rhs.is_null())
            {
                auto rhs = Teuchos::rcp(new typename Pack::vector_type(owned_map, false));
                auto base_rhs = Teuchos::rcp(new typename Pack::vector_type(owned_map, false));
                auto residual = Teuchos::rcp(new typename Pack::vector_type(owned_map, false));
                d_non_orthogonal_base_rhs = std::move(base_rhs);
                d_non_orthogonal_residual = std::move(residual);
                d_cached_rhs = std::move(rhs);
            }
        });
    d_mesh->sync_periodic_boundaries(d_correction_candidate);
    const auto cold_start_rhs_floor = equation.prepare_rhs(step, d_correction_candidate, d_velocity_candidate,
        accumulated_pressure ? &d_pressure_candidate : nullptr,
        reuse_cached_predictor_flux ? &d_cached_face_fluxes : nullptr, d_flux_candidate, *d_cached_rhs);
    auto& base_rhs = *d_non_orthogonal_base_rhs;
    auto& rhs_change = *d_non_orthogonal_residual;
    base_rhs.update(scalar_type{1}, *d_cached_rhs, scalar_type{});

    Teuchos::RCP<const typename Pack::matrix_type> const_matrix = d_cached_pressure_matrix;
    const LinearResidualScaling residual_scaling{reuse_cached_predictor_flux ? d_rhs_norm_reference : real_t{}};
    LinearSolveStatistics linear_statistics;
    int total_iterations = 0;
    bool correction_converged = false;
    scalar_type defect_norm{};
    const auto base_norm = base_rhs.norm2();
    const auto correction_scale = std::max(base_norm, residual_scaling.rhs_norm_floor);
    const auto accepts_full_equation = [&](scalar_type norm)
    {
        return std::isfinite(norm) && std::isfinite(correction_scale) &&
               (norm <= d_linear_options.tolerance * correction_scale || norm <= cold_start_rhs_floor);
    };
    if (d_projection_method != PressureProjectionMethod::Anderson)
    {
        // For zero correction the full-equation defect is exactly the integral RHS.
        // Skip Krylov only if that candidate passes the independent pressure check below.
        if (accepts_full_equation(base_norm))
            linear_statistics.converged = true;
        else if (d_projection_method == PressureProjectionMethod::AssembledFullOperator)
        {
            const bool use_corrected_ilut = d_linear_options.preconditioner == LinearPreconditioner::ILUT;
            const bool physical_gradient =
                accumulated_pressure != nullptr && !equation.d_fixed_boundary_flux_names.empty();
            const int local_graph_stale = d_assembled_matrix.is_null() || d_assembled_graph_stale;
            const int local_values_stale =
                d_assembled_matrix.is_null() || d_assembled_values_stale ||
                physical_gradient != d_assembled_physical_gradient ||
                !equal_boundary_conditions(step.gradient_boundary, d_assembled_gradient_boundary_conditions);
            const std::array<int, 2> local_stale{local_graph_stale, local_values_stale};
            std::array<int, 2> stale{};
            Teuchos::reduceAll(
                comm, Teuchos::REDUCE_MAX, static_cast<int>(local_stale.size()), local_stale.data(), stale.data());
            if (stale[1])
            {
                const bool new_graph = stale[0];
                auto result = new_graph ? Teuchos::RCP<typename Pack::matrix_type>{} : d_assembled_matrix;
                d_assembled_values_stale = true;
                d_assembled_graph_stale = true;
                if (use_corrected_ilut)
                    d_linear_solver.notify_operator_values_changed();
                detail::assemble_full_pressure_operator<Pack>(*d_mesh, *equation.d_non_orthogonal_topology,
                    equation.d_non_orthogonal_metrics, equation.d_pressure_correction_boundary_conditions,
                    step.gradient_boundary, equation.d_face_flux_workspace.gradient_cache(), d_pressure_gauge_gid,
                    *const_matrix, d_pressure_channel_map, d_pressure_face_import, result);
                d_assembled_matrix = std::move(result);
                d_assembled_graph_builds += new_graph;
                ++d_assembled_value_builds;
                d_assembled_graph_stale = false;
                d_assembled_values_stale = false;
                d_assembled_physical_gradient = physical_gradient;
                d_assembled_gradient_boundary_conditions = step.gradient_boundary;
            }
            auto preconditioning_matrix = use_corrected_ilut ? d_assembled_matrix.getConst() : const_matrix;
            if (d_linear_options.preconditioner == LinearPreconditioner::MueLuSymmetric && d_pressure_gauge_gid)
            {
                if (d_symmetric_preconditioning_matrix.is_null())
                {
                    d_symmetric_preconditioning_matrix = eliminate_pressure_gauge_column<Pack>(
                        *d_mesh, d_cached_pressure_matrix, *d_pressure_gauge_gid, /*copy_values=*/true);
                }
                preconditioning_matrix = d_symmetric_preconditioning_matrix.getConst();
            }
            const auto scaled_operator =
                Teuchos::rcp(new detail::ScaledLinearOperator<Pack>(d_assembled_matrix, time_step));
            linear_statistics = d_linear_solver.solve_from_zero_with_statistics(scaled_operator, base_rhs,
                d_correction_candidate.owned_data(), d_linear_options, residual_scaling, preconditioning_matrix);
        }
        else
        {
            field_type operator_pressure(d_mesh, "pressure_operator_input");
            using full_operator_type = detail::PressureProjectionOperator<Pack>;
            const auto full_operator = Teuchos::rcp(new full_operator_type(
                const_matrix,
                [&](const typename Pack::vector_type& input, typename Pack::vector_type& correction)
                {
                    operator_pressure.owned_data().update(scalar_type{1}, input, scalar_type{});
                    equation.apply_non_orthogonal_correction(step, operator_pressure, correction);
                },
                time_step));
            struct CallbackLifetime
            {
                Teuchos::RCP<full_operator_type> full_operator;
                ~CallbackLifetime() { full_operator->deactivate(); }
            } callback_lifetime{full_operator};
            linear_statistics = d_linear_solver.solve_from_zero_with_statistics(full_operator, base_rhs,
                d_correction_candidate.owned_data(), d_linear_options, residual_scaling, const_matrix);
        }
        total_iterations = linear_statistics.iterations;
        if (!linear_statistics.converged)
            throw std::runtime_error("PressureProjectionDriver full-operator solve did not converge.");
        // Recompute the accepted pressure gradient and independently check the
        // identical full-equation residual used to accept an Anderson iterate.
        defect_norm = equation.evaluate_full_defect(
            step, *const_matrix, base_rhs, d_correction_candidate, *d_cached_rhs, rhs_change);
        correction_converged = accepts_full_equation(defect_norm);
    }
    else
    {
        auto correction_linear_options = d_linear_options;
        // Combined absolute stopping for the inner Krylov solves: the
        // cold-start floor bounds accumulated geometric closure noise.
        correction_linear_options.absolute_tolerance = cold_start_rhs_floor;
        typename Pack::vector_type fixed_point_residual(owned_map, false);
        typename Pack::vector_type previous_fixed_point_rhs(owned_map, false);
        typename Pack::vector_type previous_fixed_point_residual(owned_map, false);
        scalar_type previous_fixed_point_norm_squared{};
        bool have_fixed_point_history = false;
        // The time step stays on the system's left side: solve
        // (dt*A) x = b with the integral RHS, preconditioning from the
        // unchanged geometric matrix so its factorization survives dt reuse.
        const auto scaled_operator = Teuchos::rcp(new detail::ScaledLinearOperator<Pack>(const_matrix, time_step));
        if (std::isfinite(base_norm) && base_norm <= cold_start_rhs_floor)
        {
            // Cold-start short-circuit at the absolute noise floor: the
            // integral RHS is pure machine noise. Accept the zero correction;
            // the gradient evaluation still refreshes the stored pressure
            // gradient of the zero field, and the accumulated pressure is
            // preserved. The reported residual is the true full defect
            // ||-b||, never a fabricated exact zero. The relative criterion
            // deliberately stays OUT of this initial exit: an adjacent
            // corrector's reused-predictor RHS sits at the previous step's
            // tolerance by construction, and shortcutting it would break the
            // bit-exact reused-predictor/reconstruction contract; the
            // corrector loop's first full-defect check handles the relative
            // criterion instead.
            equation.apply_non_orthogonal_correction(step, d_correction_candidate, rhs_change);
            rhs_change.update(-scalar_type{1}, base_rhs, scalar_type{});
            correction_converged = true;
            linear_statistics.converged = true;
            linear_statistics.rhs_norm = base_norm;
        }
        else
            for (int corrector = 0; corrector < 100; ++corrector)
            {
                fixed_point_residual.update(scalar_type{1}, *d_cached_rhs, scalar_type{});
                linear_statistics = d_linear_solver.solve_with_statistics(scaled_operator, *d_cached_rhs,
                    d_correction_candidate.owned_data(), correction_linear_options, residual_scaling, const_matrix);
                total_iterations += linear_statistics.iterations;
                if (!linear_statistics.converged)
                    throw std::runtime_error("PressureProjectionDriver projection solve did not converge.");
                defect_norm = equation.evaluate_full_defect(
                    step, *const_matrix, base_rhs, d_correction_candidate, *d_cached_rhs, rhs_change);
                if (accepts_full_equation(defect_norm))
                {
                    correction_converged = true;
                    break;
                }
                // Anderson(1) accelerates only the next RHS. The accepted pressure and
                // gradient above must satisfy the full corrected equation before mixing.
                fixed_point_residual.update(scalar_type{1}, *d_cached_rhs, -scalar_type{1});
                const auto fixed_point_norm_squared = fixed_point_residual.dot(fixed_point_residual);
                scalar_type mixing{};
                if (have_fixed_point_history)
                {
                    rhs_change.update(scalar_type{1}, fixed_point_residual, -scalar_type{1},
                        previous_fixed_point_residual, scalar_type{});
                    const auto difference_norm_squared = rhs_change.dot(rhs_change);
                    const auto residual_product = rhs_change.dot(fixed_point_residual);
                    const auto history_scale = std::max(fixed_point_norm_squared, previous_fixed_point_norm_squared);
                    if (std::isfinite(fixed_point_norm_squared) && std::isfinite(previous_fixed_point_norm_squared) &&
                        std::isfinite(difference_norm_squared) && std::isfinite(residual_product) &&
                        difference_norm_squared >
                            scalar_type{64} * std::numeric_limits<scalar_type>::epsilon() * history_scale &&
                        fixed_point_norm_squared <= scalar_type{4} * previous_fixed_point_norm_squared)
                    {
                        const auto candidate = residual_product / difference_norm_squared;
                        // Bound the mixture when the one-step history is nearly singular.
                        if (std::isfinite(candidate))
                            mixing = std::clamp(candidate, -scalar_type{1}, scalar_type{1});
                    }
                    rhs_change.update(
                        scalar_type{1}, *d_cached_rhs, -scalar_type{1}, previous_fixed_point_rhs, scalar_type{});
                }
                previous_fixed_point_rhs.update(scalar_type{1}, *d_cached_rhs, scalar_type{});
                previous_fixed_point_residual.update(scalar_type{1}, fixed_point_residual, scalar_type{});
                previous_fixed_point_norm_squared = fixed_point_norm_squared;
                have_fixed_point_history = true;
                if (mixing != scalar_type{})
                    d_cached_rhs->update(-mixing, rhs_change, scalar_type{1});
                correction_linear_options.tolerance = d_linear_options.tolerance * real_t{0.1};
            }
    }
    if (!correction_converged)
    {
        std::ostringstream message;
        message << std::setprecision(std::numeric_limits<scalar_type>::max_digits10)
                << "PressureProjectionDriver corrected pressure residual did not converge: norm=" << defect_norm
                << ", limit=" << d_linear_options.tolerance * correction_scale << ", rhs_norm=" << base_norm
                << ", scale=" << correction_scale << ", roundoff_floor=" << cold_start_rhs_floor
                << ", Krylov iterations=" << total_iterations
                << ", linear scaled residual=" << linear_statistics.achieved_tolerance;
        throw std::runtime_error(message.str());
    }
    linear_statistics.iterations = total_iterations;
    linear_statistics.rhs_norm = base_norm;
    linear_statistics.achieved_tolerance =
        correction_scale > scalar_type{} ? rhs_change.norm2() / correction_scale : scalar_type{};

    const auto residuals = equation.recover_candidate(step, d_correction_candidate, d_velocity_candidate,
        accumulated_pressure ? &d_pressure_candidate : nullptr, d_flux_candidate);

    // Physical callbacks and global checks have completed. Copy both views
    // into the caller-owned fields so their storage identity stays stable.
    copy_field(d_correction_candidate, pressure_correction);
    copy_field(d_velocity_candidate, velocity);
    copy_field(d_flux_candidate, d_cached_face_fluxes);
    if (accumulated_pressure)
    {
        copy_field(d_pressure_candidate, *accumulated_pressure);
        d_cached_predictor_equation = &equation;
        d_cached_predictor_pressure = accumulated_pressure;
        d_cached_predictor_velocity = &velocity;
        d_cached_predictor_boundary_cache = std::move(step.flux_boundary);
        d_cached_target_generation = continuity_target.generation();
        d_cached_target_geometry_epoch = geometry_epoch;
        d_cached_predictor_time_step = time_step;
        d_cached_predictor_reference_density = reference_density;
        d_cached_predictor_gradient_scheme = equation.d_gradient_scheme;
        d_cached_fixed_boundary_flux_generation = equation.d_fixed_boundary_flux_generation;
        d_cached_fixed_boundary_flux_revision = equation.d_fixed_boundary_flux_revision;
        d_cached_explicit_target = enforce_global_compatibility;
        d_cached_predictor_flux_valid = true;
    }
    if (reuse_cached_predictor_flux)
        ++d_cached_predictor_flux_reuse_count;
    else
        d_rhs_norm_reference = base_norm;
    return {residuals.pressure_correction, residuals.continuity.l2, linear_statistics, residuals.continuity};
}

} // namespace SimpleFluid
