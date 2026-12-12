/** @file VectorMeshHandle.cc
 * @brief Individual compiled transport factory overloads.
 */
#include "FVM/TransportSystemFactory.tcc"
#include "FVM/details/TransportSystemFactory.tcc"
#include "FVM/details/transport/AssemblyPreparation.tcc"
#include "FVM/details/transport/NonOrthogonalAssembly.tcc"
#include "FVM/details/transport/VectorAssembly.tcc"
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
    Factory::VectorTerms, Factory::VelocityBoundary, Factory::VectorOptions, Factory::VectorContext);

namespace detail
{
template VectorTransportSystem<Pack> assemble_stored_vector<Pack, Mesh>(
    Factory::VectorTerms, Factory::VelocityBoundary, Factory::VectorOptions, Factory::VectorContext);
} // namespace detail
} // namespace SimpleFluid::FVM
