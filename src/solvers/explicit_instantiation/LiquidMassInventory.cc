/**
 * @file LiquidMassInventory.cc
 * @brief  Explicit template instantiations.
 */
#include "utils/export_helper.hh"

#include "equations/LiquidMassBalance.tcc"
#include "solvers/LiquidMassInventory.tcc"

namespace SimpleFluid
{
template struct liquid_mass_detail::LiquidMassBalance<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;
template class LiquidMassInventory<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;
} // namespace SimpleFluid
