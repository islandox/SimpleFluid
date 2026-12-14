/**
 * @file MultiphysicsSolverCoupler.cc
 * @brief Compile the supported multiphysics coupler specialization.
 */
#include "solvers/MultiphysicsSolverCoupler.tcc"
#include "solvers/details/coupling/Advancement.tcc"
#include "solvers/details/coupling/Checkpoint.tcc"
#include "solvers/details/coupling/FreeSurfaceBudget.tcc"
#include "solvers/details/coupling/FreeSurfaceConfiguration.tcc"
#include "solvers/details/coupling/Output.tcc"
#include "solvers/details/coupling/PlanarALE.tcc"
#include "solvers/details/coupling/PlanarALEBalance.tcc"
#include "solvers/details/coupling/PlanarALETransport.tcc"
#include "solvers/details/coupling/PlanarGeometry.tcc"
#include "solvers/details/coupling/Validation.tcc"
#include "solvers/details/coupling/WallHeat.tcc"

namespace SimpleFluid
{
template class MultiphysicsSolverCoupler<DefaultTpetraTypes>;
}
