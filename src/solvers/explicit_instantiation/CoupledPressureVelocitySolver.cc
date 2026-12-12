/**
 * @file CoupledPressureVelocitySolver.cc
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Explicit instantiation for the coupled pressure-velocity solver.
 * @version 0.1
 * @date 2026-07-29
 *
 * @copyright Copyright (c) 2026
 *
 */
#include "geometry/MeshHandle.hh"

#include "solvers/CoupledPressureVelocitySolver.tcc"
#include "solvers/details/coupled/BlockAssembly.tcc"
#include "solvers/details/coupled/FixedBoundaryFlux.tcc"
#include "solvers/details/coupled/MomentumAssembly.tcc"
#include "solvers/details/coupled/PressureGradientStencils.tcc"
#include "solvers/details/coupled/SchurAssembly.tcc"
#include "solvers/details/coupled/SchurPreconditioner.tcc"
#include "solvers/details/coupled/SolverCache.tcc"

namespace SimpleFluid
{

template class detail::CoupledSchurPreconditioner<DefaultTpetraTypes>;
template auto detail::pressure_gradient_stencils<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>(
    const MeshHandle<DefaultTpetraTypes>&, const BoundaryConditionMap&, DefaultTpetraTypes::scalar_type)
    -> std::vector<detail::AffinePressureGradientStencil<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>>;
template class CoupledPressureVelocitySolver<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;

} // namespace SimpleFluid
