/** @file WeightedTemperaturePartitionedCartesian.cc
 * @brief Exported static-Cartesian transport factory specializations.
 */
#include "FVM/details/TransportSystemFactory.tcc"
#include "FVM/details/transport/AssemblyPreparation.tcc"
#include "FVM/details/transport/NonOrthogonalAssembly.tcc"
#include "FVM/details/transport/ScalarAssembly.tcc"
#include "FVM/details/transport/WeightedAndTemperature.tcc"
#include "FVM/details/TransportRhs.tcc"
#include "FVM/details/transport/MultiColumnPreparation.tcc"
#include "FVM/details/transport/BoundarySnapshots.tcc"
#include "FVM/details/transport/MultiColumnReconstruction.tcc"
#include "FVM/details/transport/MultiColumnRows.tcc"
#include "FVM/details/transport/MultiColumnRhs.tcc"
#include "FVM/details/transport/MultiColumnAssembly.tcc"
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
TransportSystem<Pack> Factory::assemble(WeightedScalarTerms terms,
    WeightedScalarBoundary boundary, WeightedScalarOptions options, WeightedScalarContext context)
{
    return detail::assemble_factory_weighted<Pack, Mesh>(
        std::move(terms), std::move(boundary), options, std::move(context));
}

template<>
MultiColumnTransportSystem<Pack> Factory::assemble_multi_column(MultiColumnWeightedTerms terms,
    MultiColumnWeightedBoundary boundary, WeightedScalarOptions options, MultiColumnWeightedContext context)
{
    return detail::assemble_factory_multi_column_weighted<Pack, Mesh>(
        std::move(terms), std::move(boundary), options, std::move(context), false);
}

template<>
MultiColumnTransportSystem<Pack> Factory::refresh_multi_column_rhs(MultiColumnWeightedTerms terms,
    MultiColumnWeightedBoundary boundary, WeightedScalarOptions options, MultiColumnWeightedContext context)
{
    return detail::assemble_factory_multi_column_weighted<Pack, Mesh>(
        std::move(terms), std::move(boundary), options, std::move(context), true);
}

template<>
TransportSystem<Pack> Factory::assemble(
    TemperatureTerms terms, TemperatureBoundary boundary, TemperatureOptions options, TemperatureContext context)
{
    return detail::assemble_factory_temperature<Pack, Mesh>(
        std::move(terms), std::move(boundary), options, std::move(context), false);
}

template<>
TransportSystem<Pack> Factory::refresh_temperature_rhs(
    TemperatureTerms terms, TemperatureBoundary boundary, TemperatureOptions options, TemperatureContext context)
{
    return detail::assemble_factory_temperature<Pack, Mesh>(
        std::move(terms), std::move(boundary), options, std::move(context), true);
}

namespace detail
{
template TransportSystem<Pack> assemble_stored_weighted<Pack, Mesh>(
    Factory::WeightedScalarTerms, Factory::WeightedScalarBoundary, Factory::WeightedScalarOptions,
    Factory::WeightedScalarContext);

template MultiColumnTransportSystem<Pack> assemble_stored_multi_column_weighted<Pack, Mesh>(
    Factory::MultiColumnWeightedTerms, Factory::MultiColumnWeightedBoundary, Factory::WeightedScalarOptions,
    Factory::MultiColumnWeightedContext, bool);

template TransportSystem<Pack> assemble_stored_temperature<Pack, Mesh>(
    Factory::TemperatureTerms, Factory::TemperatureBoundary, Factory::TemperatureOptions,
    Factory::TemperatureContext, bool);
} // namespace detail
} // namespace SimpleFluid::FVM
