/**
 * @file VolumeContinuityModel.cc
 * @brief  Explicit template instantiations.
 */
#include "equations/VolumeContinuityModel.tcc"

namespace SimpleFluid
{
template class VolumeContinuityModel<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;
} // namespace SimpleFluid
