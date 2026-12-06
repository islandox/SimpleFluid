/** @file ScalarSourceDecayDriver.cc
 * @brief Native scalar source-decay driver provider.
 */
#include "solvers/ScalarSourceDecayDriver.tcc"

namespace SimpleFluid
{
template class ScalarSourceDecayDriver<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;
} // namespace SimpleFluid
