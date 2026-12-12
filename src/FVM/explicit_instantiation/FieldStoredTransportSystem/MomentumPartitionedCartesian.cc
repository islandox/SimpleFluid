/** @file MomentumPartitionedCartesian.cc
 * @brief Exported static-Cartesian transport factory specializations.
 */
#include "FVM/details/TransportSystemFactory.tcc"
#include "FVM/details/transport/AssemblyPreparation.tcc"
#include "FVM/details/transport/NonOrthogonalAssembly.tcc"
#include "FVM/details/transport/MomentumStress.tcc"
#include "FVM/details/transport/MomentumAssembly.tcc"
#include "geometry/mesh/OrthogonalCartesian3D.hh"
#include "geometry/mesh/PartitionedMeshBase.hh"

namespace SimpleFluid::FVM
{
namespace
{
using Pack = DefaultTpetraTypes;
using Mesh = Meshes::PartitionedMesh<Meshes::OrthogonalCartesian3D, Pack>;
using Factory = TransportSystemFactory<Pack, Mesh>;
} // namespace

template<>
VectorTransportSystem<Pack> Factory::assemble(
    MomentumTerms terms, MomentumBoundary boundary, MomentumOptions options, MomentumContext context)
{
    return detail::assemble_factory_momentum<Pack, Mesh>(
        std::move(terms), std::move(boundary), options, std::move(context));
}

namespace detail
{
template VectorTransportSystem<Pack> assemble_stored_momentum<Pack, Mesh>(
    Factory::MomentumTerms, Factory::MomentumBoundary, Factory::MomentumOptions, Factory::MomentumContext);
} // namespace detail
} // namespace SimpleFluid::FVM
