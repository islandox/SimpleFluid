#include "solvers/MomentumSolveDriver.tcc"

namespace SimpleFluid
{

RetryableMomentumNonconvergence::RetryableMomentumNonconvergence(const char* message) : std::runtime_error(message) {}

RetryableMomentumNonconvergence::~RetryableMomentumNonconvergence() noexcept = default;

template class MomentumAssemblyWorkspace<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;
template class MomentumSolveDriver<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;

} // namespace SimpleFluid
