/** @file ScalarVoidFractionDriver.cc
 * @brief Native scalar void-fraction driver provider.
 */
#include "solvers/ScalarVoidFractionDriver.tcc"

namespace SimpleFluid
{
template class ScalarVoidFractionDriver<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;
} // namespace SimpleFluid
