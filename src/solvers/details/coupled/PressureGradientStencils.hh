/**
 * @file PressureGradientStencils.hh
 * @brief Private Gauss-linear stencil declaration for coupled block assembly.
 */

#pragma once

#include "solvers/CoupledPressureVelocitySolver.hh"

#include <vector>

namespace SimpleFluid::detail
{

/** @brief Linear and affine coefficients of the boundary-aware Gauss gradient. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_SOLVERS_LOCAL auto gauss_pressure_gradient_stencils(
    const MeshType& mesh, const BoundaryConditionMap& boundaries, typename Pack::scalar_type reference_density)
    -> std::vector<AffinePressureGradientStencil<Pack, MeshType>>;

} // namespace SimpleFluid::detail
