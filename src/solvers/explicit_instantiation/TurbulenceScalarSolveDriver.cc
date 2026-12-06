/** @file TurbulenceScalarSolveDriver.cc
 * @brief Native turbulence scalar solve workspace provider.
 */
#include "solvers/TurbulenceScalarSolveDriver.tcc"

namespace SimpleFluid
{
template class TurbulenceScalarSolveDriver<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;
} // namespace SimpleFluid
