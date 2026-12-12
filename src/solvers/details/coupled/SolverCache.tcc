/**
 * @file SolverCache.tcc
 * @brief Coupled solver lifetime, storage observers, and generation checks.
 */

#include "solvers/CoupledPressureVelocitySolver.hh"

#include "FVM/TransportSystem.hh"
#include "equations/EquationValidation.hh"
#include "equations/TimeStepperOptions.hh"
#include "geometry/GeometryEpoch.hh"
#include "solvers/MomentumSolveDriver.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
bool CoupledPressureVelocitySolver<Pack, MeshType>::StaticGeometryCache::empty() const noexcept
{
    // The complete set of operators is installed together, even on ranks
    // whose owned-cell stencil vector has zero entries.
    return gradient_operators.front().is_null();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
CoupledPressureVelocitySolver<Pack, MeshType>::CoupledPressureVelocitySolver(SP<const mesh_type> mesh)
    : CoupledPressureVelocitySolver(std::move(mesh), nullptr)
{
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
CoupledPressureVelocitySolver<Pack, MeshType>::CoupledPressureVelocitySolver(
    SP<const mesh_type> mesh, MomentumAssemblyWorkspace<Pack, mesh_type>& momentum)
    : CoupledPressureVelocitySolver(std::move(mesh), &momentum)
{
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
CoupledPressureVelocitySolver<Pack, MeshType>::CoupledPressureVelocitySolver(
    SP<const mesh_type> mesh, MomentumAssemblyWorkspace<Pack, mesh_type>* momentum)
    : d_mesh(EquationValidation::require_non_null_mesh(std::move(mesh), "CoupledPressureVelocitySolver")),
      d_owned_momentum_workspace(
          momentum == nullptr ? std::make_unique<MomentumAssemblyWorkspace<Pack, mesh_type>>(d_mesh) : nullptr),
      d_momentum_workspace(momentum == nullptr ? *d_owned_momentum_workspace : *momentum),
      d_coupled_map(detail::make_coupled_map<Pack>(*d_mesh)),
      d_boundary_locations(FVM::detail::boundary_face_locations(*d_mesh)),
      d_geometry_epoch(mesh_geometry_epoch(*d_mesh))
{
    d_cache_statistics.coupled_map_builds = 1;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
CoupledPressureVelocitySolver<Pack, MeshType>::~CoupledPressureVelocitySolver() = default;

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void CoupledPressureVelocitySolver<Pack, MeshType>::set_rebuild_policy(CoupledRebuildPolicy policy)
{
    if (d_rebuild_policy == policy)
    {
        return;
    }
    d_rebuild_policy = policy;
    clear_cache();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
CoupledRebuildPolicy CoupledPressureVelocitySolver<Pack, MeshType>::rebuild_policy() const noexcept
{
    return d_rebuild_policy;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
const CoupledPressureVelocityCacheStatistics&
CoupledPressureVelocitySolver<Pack, MeshType>::cache_statistics() const noexcept
{
    return d_cache_statistics;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void CoupledPressureVelocitySolver<Pack, MeshType>::observe_storage() const
{
    std::erase_if(d_observed_matrices, [](const auto& weak) { return !weak.is_valid_ptr(); });
    std::erase_if(d_observed_operators, [](const auto& weak) { return !weak.is_valid_ptr(); });
    auto observe = [](auto& observers, const auto& object)
    {
        if (object.is_null())
            return;
        for (const auto& weak : observers)
            if (weak.getRawPtr() == object.getRawPtr())
                return;
        observers.push_back(object.create_weak());
    };
    const auto& system = d_cached_system;
    for (const auto& m : {system.matrix, system.momentum, system.pressure_stabilization, system.schur})
        observe(d_observed_matrices, m);
    for (size_t c = 0; c < 3; ++c)
        for (const auto& m : {system.gradient[c], system.divergence[c], d_static_geometry.gradient_operators[c],
                 d_gradient_stabilization_products[c], d_projected_gradient_interpolation[c], d_schur_workspace.scaled_gradient[c],
                 d_schur_workspace.product[c]})
            observe(d_observed_matrices, m);
    observe(d_observed_operators, system.linear_operator);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
CoupledStorageStatistics CoupledPressureVelocitySolver<Pack, MeshType>::storage_statistics() const
{
    observe_storage();
    CoupledStorageStatistics result;
    std::unordered_set<const void*> allocations;
    auto bytes = [&](const auto& view)
    {
        return view.data() != nullptr && allocations.insert(view.data()).second
                   ? view.span() * sizeof(typename std::decay_t<decltype(view)>::non_const_value_type)
                   : size_t{0};
    };
    for (const auto& weak : d_observed_matrices)
    {
        const auto matrix = weak.create_strong();
        const auto local = matrix->getLocalMatrixDevice();
        ++result.live_matrices;
        result.value_bytes += bytes(local.values);
        result.graph_bytes += bytes(local.graph.entries) + bytes(local.graph.row_map);
    }
    for (const auto& weak : d_observed_operators)
        if (const auto* block = dynamic_cast<const CoupledBlockOperator<Pack>*>(weak.getRawPtr()))
        {
            result.composite_scratch_bytes += block->scratch_payload_bytes();
            result.composite_scratch_allocations += block->scratch_allocations();
        }
    return result;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void CoupledPressureVelocitySolver<Pack, MeshType>::clear_cache()
{
    invalidate_cache();
    d_boundary_locations = FVM::detail::boundary_face_locations(*d_mesh);
    d_geometry_epoch = mesh_geometry_epoch(*d_mesh);
}

/** @brief Discard every operator-dependent cached object. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void CoupledPressureVelocitySolver<Pack, MeshType>::invalidate_cache() const
{
    d_cached_system = {};
    d_static_geometry = {};
    d_projected_gradient_interpolation = {};
    d_geometry_block_time_step = {};
    d_geometry_block_fixed_fluxes.clear();
    d_schur_workspace.clear();
    d_gradient_stabilization_products = {};
    d_cached_momentum_graph = nullptr;
    d_cached_pressure_graph_signature.clear();
    d_preconditioner = Teuchos::null;
    d_belos_solver = Teuchos::null;
    d_solution = Teuchos::null;
}

/** @brief Cache owned-cell incidences without materializing mesh connectivity. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void CoupledPressureVelocitySolver<Pack, MeshType>::refresh_cell_face_adjacency() const
{
    const auto epoch = mesh_geometry_epoch(*d_mesh);
    const auto cells = d_mesh->num_owned_cells();
    if (d_cell_face_offsets.size() == cells + 1 && d_cell_face_epoch == epoch)
        return;
    std::vector<size_t> offsets{0}, coefficient_offsets{0}, neighbor_slots;
    std::vector<local_ordinal_type> faces, columns;
    offsets.reserve(cells + 1);
    coefficient_offsets.reserve(cells + 1);
    for (size_t cell = 0; cell < cells; ++cell)
    {
        const auto cell_lid = static_cast<local_ordinal_type>(cell);
        const auto row_begin = columns.size();
        columns.push_back(cell_lid);
        FVM::detail::visit_cell_faces(*d_mesh, cell_lid,
            [&](local_ordinal_type face)
            {
                faces.push_back(face);
                size_t slot = 0;
                if (d_mesh->is_interior_face(face))
                {
                    const auto other = d_mesh->opposite_or_periodic_neighbor_cell(face, cell_lid);
                    const auto begin = columns.begin() + row_begin;
                    const auto found = std::find(begin, columns.end(), other);
                    slot = static_cast<size_t>(found - begin);
                    if (found == columns.end())
                        columns.push_back(other);
                }
                neighbor_slots.push_back(slot);
            });
        offsets.push_back(faces.size());
        coefficient_offsets.push_back(columns.size());
    }
    d_cell_face_offsets = std::move(offsets);
    d_cell_faces = std::move(faces);
    d_coefficient_offsets = std::move(coefficient_offsets);
    d_coefficient_columns = std::move(columns);
    d_face_neighbor_slots = std::move(neighbor_slots);
    d_cell_face_epoch = epoch;
    ++d_cache_statistics.cell_face_cache_builds;
}

/** @brief Detect geometry motion even when the owning solver missed refresh. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void CoupledPressureVelocitySolver<Pack, MeshType>::refresh_geometry_if_needed() const
{
    const auto current_epoch = mesh_geometry_epoch(*d_mesh);
    if (current_epoch == d_geometry_epoch)
    {
        return;
    }
    invalidate_cache();
    d_boundary_locations = FVM::detail::boundary_face_locations(*d_mesh);
    d_geometry_epoch = current_epoch;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
bool CoupledPressureVelocitySolver<Pack, MeshType>::same_pressure_boundaries(
    const BoundaryConditionMap& lhs, const BoundaryConditionMap& rhs)
{
    if (lhs.size() != rhs.size())
    {
        return false;
    }
    for (const auto& [name, condition] : lhs)
    {
        const auto iter = rhs.find(name);
        if (iter == rhs.end() || iter->second.type != condition.type || iter->second.value != condition.value ||
            iter->second.robin_coefficient != condition.robin_coefficient)
        {
            return false;
        }
    }
    return true;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
typename CoupledPressureVelocitySolver<Pack, MeshType>::pressure_graph_signature_type
CoupledPressureVelocitySolver<Pack, MeshType>::pressure_graph_signature(const BoundaryConditionMap& boundaries)
{
    pressure_graph_signature_type signature;
    signature.reserve(boundaries.size());
    for (const auto& [name, condition] : boundaries)
    {
        signature.emplace_back(name, condition.type);
    }
    std::sort(
        signature.begin(), signature.end(), [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
    return signature;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
bool CoupledPressureVelocitySolver<Pack, MeshType>::has_external_generation() const
{
    if (d_cached_system.linear_operator.is_null())
        return false;
    // The assembled matrix and linear_operator are aliases. solve() releases
    // the operator from its Belos problem before returning.
    const int aliases = d_cached_system.matrix.is_null() ? 1 : 2;
    return d_cached_system.linear_operator.strong_count() > aliases;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void CoupledPressureVelocitySolver<Pack, MeshType>::prepare_numeric_generation(
    const TimeStepperOptions& options, CoupledAssemblyPurpose purpose) const
{
    // Validate before any momentum mutation, including ranks with no boundary.
    const int requested[] = {static_cast<int>(options.coupled_operator_backend), static_cast<int>(purpose)};
    int requested_minimum[2]{}, requested_maximum[2]{};
    Teuchos::reduceAll(*d_coupled_map->getComm(), Teuchos::REDUCE_MIN, 2, requested, requested_minimum);
    Teuchos::reduceAll(*d_coupled_map->getComm(), Teuchos::REDUCE_MAX, 2, requested, requested_maximum);
    if (requested_minimum[1] != requested_maximum[1] ||
        (purpose != CoupledAssemblyPurpose::LinearSolve && purpose != CoupledAssemblyPurpose::ResidualOnly))
        throw std::invalid_argument("Invalid or rank-divergent coupled assembly purpose.");
    int minimum = 0, maximum = 0;
    if (requested_minimum[0] != requested_maximum[0])
        throw std::invalid_argument("Rank-divergent coupled operator backend.");
    static_cast<void>(to_string(options.coupled_operator_backend));
    const int workspace = static_cast<int>(options.coupled_workspace_policy);
    Teuchos::reduceAll(*d_coupled_map->getComm(), Teuchos::REDUCE_MIN, 1, &workspace, &minimum);
    Teuchos::reduceAll(*d_coupled_map->getComm(), Teuchos::REDUCE_MAX, 1, &workspace, &maximum);
    if (minimum != maximum)
        throw std::invalid_argument("Rank-divergent coupled workspace policy.");
    static_cast<void>(to_string(options.coupled_workspace_policy));
    const int gradient_scheme = static_cast<int>(options.pressure_gradient_scheme);
    Teuchos::reduceAll(*d_coupled_map->getComm(), Teuchos::REDUCE_MIN, 1, &gradient_scheme, &minimum);
    Teuchos::reduceAll(*d_coupled_map->getComm(), Teuchos::REDUCE_MAX, 1, &gradient_scheme, &maximum);
    if (minimum != maximum || (options.pressure_gradient_scheme != FVM::CellGradientScheme::LeastSquares &&
                                  options.pressure_gradient_scheme != FVM::CellGradientScheme::GaussLinear))
        throw std::invalid_argument("Invalid or rank-divergent coupled pressure gradient scheme.");
    const auto selection = std::pair{options.coupled_operator_backend, options.coupled_workspace_policy};
    if (d_logged_backends != selection)
    {
        if (d_coupled_map->getComm()->getRank() == 0)
            std::clog << "Coupled operator requested=" << to_string(selection.first)
                      << " effective=" << to_string(selection.first) << " workspace=" << to_string(selection.second)
                      << '\n';
        d_logged_backends = selection;
    }
    if (options.coupled_workspace_policy != d_cached_system.workspace_policy)
    {
        d_schur_workspace.clear();
        d_gradient_stabilization_products = {};
    }
    const int local_retained = has_external_generation();
    int retained = 0;
    Teuchos::reduceAll(*d_coupled_map->getComm(), Teuchos::REDUCE_MAX, 1, &local_retained, &retained);
    if (!retained && d_cached_system.numeric_lease)
        d_cached_system.numeric_lease->protected_generation = false;
    if (!d_cached_system.linear_operator.is_null() &&
        (options.coupled_operator_backend != d_cached_system.operator_backend ||
            options.pressure_gradient_scheme != d_static_geometry.gradient_scheme))
        invalidate_cache();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
bool CoupledPressureVelocitySolver<Pack, MeshType>::can_reuse_assembly_graph(
    const momentum_system_type& momentum, const pressure_graph_signature_type& pressure_signature) const
{
    const int local_reuse = d_rebuild_policy == CoupledRebuildPolicy::OnOperatorGraphChange &&
                            !d_cached_system.linear_operator.is_null() && !has_external_generation() &&
                            momentum.matrix.getRawPtr() == d_cached_system.momentum.getRawPtr() &&
                            momentum.matrix->getCrsGraph().getRawPtr() == d_cached_momentum_graph &&
                            pressure_signature == d_cached_pressure_graph_signature;
    int global_reuse = 0;
    Teuchos::reduceAll(*d_coupled_map->getComm(), Teuchos::REDUCE_MIN, 1, &local_reuse, &global_reuse);
    return global_reuse != 0;
}

} // namespace SimpleFluid
