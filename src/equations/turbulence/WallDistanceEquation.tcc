/**
 * @file WallDistanceEquation.tcc
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Template implementation of Poisson wall-distance closure and recovery.
 * @version 0.1
 * @date 2026-07-24
 *
 * @copyright Copyright (c) 2026
 *
 */

#pragma once

#include "equations/turbulence/WallDistanceEquation.hh"

#include "equations/EquationValidation.hh"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace SimpleFluid
{

/**
 * @brief Construct a Poisson wall-distance equation.
 * @tparam Pack Tpetra type pack used by the equation.
 * @param mesh Computational mesh.
 */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
PoissonWallDistanceEquation<Pack, MeshType>::PoissonWallDistanceEquation(SP<const mesh_type> mesh)
    : d_mesh(EquationValidation::require_non_null_mesh(std::move(mesh), "PoissonWallDistanceEquation"))
{
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto PoissonWallDistanceEquation<Pack, MeshType>::close(ArrString sorted_wall_names) const noexcept -> ClosedProblem
{
    return ClosedProblem{d_mesh, std::move(sorted_wall_names)};
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void PoissonWallDistanceEquation<Pack, MeshType>::validate_potential(const field_type& potential) const
{
    for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid = static_cast<typename Pack::local_ordinal_type>(owned);
        const auto value = potential.value(cell_lid);
        if (!std::isfinite(value) || value <= scalar_type{})
        {
            throw std::runtime_error("Poisson wall-distance solve produced a non-finite "
                                     "or non-positive potential.");
        }
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void PoissonWallDistanceEquation<Pack, MeshType>::recover_distance(
    const field_type& potential, const gradient_field_type& potential_gradient, field_type& candidate) const
{
    for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid = static_cast<typename Pack::local_ordinal_type>(owned);
        const auto psi = potential.value(cell_lid);
        const auto gradient_magnitude = potential_gradient.value(cell_lid).norm();
        const auto radicand = gradient_magnitude * gradient_magnitude + scalar_type{2} * psi;
        const auto denominator = std::sqrt(radicand) + gradient_magnitude;
        const auto distance = scalar_type{2} * psi / denominator;
        if (!std::isfinite(gradient_magnitude) || !std::isfinite(radicand) || radicand <= scalar_type{} ||
            !std::isfinite(distance) || distance <= scalar_type{})
        {
            throw std::runtime_error("Poisson wall-distance reconstruction produced a "
                                     "non-finite or non-positive distance.");
        }
        candidate.set_owned_value(cell_lid, distance);
    }
}

} // namespace SimpleFluid
