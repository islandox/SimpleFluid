/** @file ReactingGasModel.cc
 * @brief Instantiates reacting gas models for supported mesh types.
 */
#include "utils/export_helper.hh"

#include "equations/ReactingGasModel.tcc"
#include "equations/ReactingEqmomSource.tcc"
#include "equations/ReactingPopulationExplicit.tcc"
#include "equations/ReactingPopulationSource.tcc"
#include "equations/ReactingSpeciesFields.tcc"
#include "equations/ReactingSpeciesHistory.tcc"
#include "equations/ReactingSpeciesPressure.tcc"
#include "equations/ReactingSpeciesPublication.tcc"
#include "equations/ReactingSpeciesSource.tcc"
#include "equations/ReactingSpeciesTransport.tcc"
#include "equations/ReactingTransportAcceptance.tcc"

namespace SimpleFluid
{
template class ReactingGasModel<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;
}
