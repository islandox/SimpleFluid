/** @file TemperatureSolveDriver.cc
 * @brief Native temperature solve workspace provider.
 */
#include "solvers/TemperatureSolveDriver.tcc"

namespace SimpleFluid
{
template class TemperatureSolveDriver<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;
} // namespace SimpleFluid
