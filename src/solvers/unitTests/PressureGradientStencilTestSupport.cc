/** @file PressureGradientStencilTestSupport.cc
 * @brief Instantiates pressure-gradient stencil helpers for test coverage.
 */
#include "geometry/MeshHandle.hh"

#include "solvers/details/coupled/PressureGradientStencils.tcc"

namespace SimpleFluid
{

template auto detail::pressure_gradient_stencils<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>(
    const MeshHandle<DefaultTpetraTypes>&, const BoundaryConditionMap&, DefaultTpetraTypes::scalar_type)
    -> std::vector<detail::AffinePressureGradientStencil<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>>;

} // namespace SimpleFluid
