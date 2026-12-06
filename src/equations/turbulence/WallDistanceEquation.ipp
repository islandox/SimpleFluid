/** @file WallDistanceEquation.ipp
 * @brief Local boundary closure for Poisson wall distance.
 */
#pragma once

#include <algorithm>
#include <utility>

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
inline PoissonWallDistanceEquation<Pack, MeshType>::ClosedProblem::ClosedProblem(
    SP<const mesh_type> mesh, ArrString sorted_wall_names) noexcept
    : d_mesh(std::move(mesh)), d_sorted_wall_names(std::move(sorted_wall_names))
{
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
inline BoundaryCondition PoissonWallDistanceEquation<Pack, MeshType>::ClosedProblem::boundary_condition(
    int batch_id, size_t) const
{
    const auto selected = std::binary_search(
        d_sorted_wall_names.begin(), d_sorted_wall_names.end(), d_mesh->boundary_batch_name(batch_id));
    return {selected ? BoundaryConditionType::Dirichlet : BoundaryConditionType::Neumann, scalar_type{}};
}

} // namespace SimpleFluid
