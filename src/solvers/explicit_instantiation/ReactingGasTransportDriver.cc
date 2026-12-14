/** @file ReactingGasTransportDriver.cc
 * @brief Instantiate the native carrier transport driver and its model dispatch.
 */
#include "solvers/ReactingGasTransportDriver.hh"

#include "equations/ReactingSpeciesAdvance.tcc"
#include "solvers/ReactingGasTransportBatched.tcc"
#include "solvers/ReactingGasTransportDriver.tcc"
#include "solvers/ReactingGasTransportScalar.tcc"

namespace SimpleFluid
{
namespace
{
using NativeDriver = ReactingGasTransportDriver<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;
using NativeModel = NativeDriver::model_type;
} // namespace

template void NativeModel::advance_species_fields<NativeDriver>(NativeDriver&, NativeDriver::scalar_type,
    NativeDriver::scalar_type, const NativeDriver::field_type&, const NativeDriver::field_type&,
    const NativeDriver::velocity_field_type&, const NativeDriver::face_flux_field_type&,
    const NativeDriver::material_type&, const FVM::ALEControlVolumeState*, Dimension,
    const std::vector<Reacting::BoussWallHeatBudget>*);

template class ReactingGasTransportDriver<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;
} // namespace SimpleFluid
