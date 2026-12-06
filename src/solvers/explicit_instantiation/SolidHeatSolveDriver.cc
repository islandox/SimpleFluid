/** @file SolidHeatSolveDriver.cc
 * @brief Native solid conduction solve workspace provider.
 */
#include "solvers/TemperatureSolveDriver.tcc"
#include "solvers/SolidHeatSolveDriver.tcc"

namespace SimpleFluid
{
template class TemperatureSolveDriver<DefaultTpetraTypes, SolidSubdomain<DefaultTpetraTypes>>;
template class SolidHeatSolveDriver<DefaultTpetraTypes, SolidSubdomain<DefaultTpetraTypes>>;
} // namespace SimpleFluid
