/** @file ReferenceMomentum.cc
 * @brief Momentum factory provider for the generic reference mesh.
 */
#include "FVM/TransportSystemFactory.tcc"
#include "FVM/details/TransportSystemFactory.tcc"
#include "FVM/details/transport/AssemblyPreparation.tcc"
#include "FVM/details/transport/NonOrthogonalAssembly.tcc"
#include "FVM/details/transport/MomentumStress.tcc"
#include "FVM/details/transport/MomentumAssembly.tcc"
#include "TestMeshes.hh"
#include "fields/FieldStored.tcc"

namespace SimpleFluid::FVM
{
using Pack = DefaultTpetraTypes;
using Mesh = test::transport_providers::ReferenceHandle;
using Factory = TransportSystemFactory<Pack, Mesh>;
template VectorTransportSystem<Pack> Factory::assemble(
    Factory::MomentumTerms, Factory::MomentumBoundary, Factory::MomentumOptions, Factory::MomentumContext);

namespace detail
{
template VectorTransportSystem<Pack> assemble_stored_momentum<Pack, Mesh>(
    Factory::MomentumTerms, Factory::MomentumBoundary, Factory::MomentumOptions, Factory::MomentumContext);
} // namespace detail
} // namespace SimpleFluid::FVM
