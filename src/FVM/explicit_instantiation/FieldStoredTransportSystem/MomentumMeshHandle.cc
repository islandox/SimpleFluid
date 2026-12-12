/** @file MomentumMeshHandle.cc
 * @brief Individual compiled transport factory overloads.
 */
#include "FVM/TransportSystemFactory.tcc"
#include "FVM/details/TransportSystemFactory.tcc"
#include "FVM/details/transport/AssemblyPreparation.tcc"
#include "FVM/details/transport/NonOrthogonalAssembly.tcc"
#include "FVM/details/transport/MomentumStress.tcc"
#include "FVM/details/transport/MomentumAssembly.tcc"
#include "geometry/MeshHandle.hh"

namespace SimpleFluid::FVM
{
namespace
{
using Pack = DefaultTpetraTypes;
using Mesh = MeshHandle<Pack>;
using Factory = TransportSystemFactory<Pack, Mesh>;
} // namespace

template VectorTransportSystem<Pack> Factory::assemble(
    Factory::MomentumTerms, Factory::MomentumBoundary, Factory::MomentumOptions, Factory::MomentumContext);

namespace detail
{
template VectorTransportSystem<Pack> assemble_stored_momentum<Pack, Mesh>(
    Factory::MomentumTerms, Factory::MomentumBoundary, Factory::MomentumOptions, Factory::MomentumContext);
} // namespace detail
} // namespace SimpleFluid::FVM
