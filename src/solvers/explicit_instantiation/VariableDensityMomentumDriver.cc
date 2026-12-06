/** @file VariableDensityMomentumDriver.cc
 * @brief Supported conservative momentum driver explicit instantiation.
 */
#include "solvers/VariableDensityMomentumDriver.tcc"

namespace SimpleFluid
{
template class VariableDensityMomentumDriver<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;
} // namespace SimpleFluid
