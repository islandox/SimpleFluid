/** @file FVM/TransportSystemFactory.hh
 * @brief Typed transport assembly for native mesh fields.
 */
#pragma once
#include "utils/export_helper.hh"

#include "geometry/MeshConcepts.hh"
#include "FVM/TransportAssemblyPacks.hh"
#include "FVM/TransportSystem.hh"

namespace SimpleFluid::FVM
{
/** Stateless assembly. Packs are consumed synchronously and never retained.
 * Custom instantiation units include the factory and matching builder
 * definitions directly. See docs/architecture/transport_system_factory.md.
 */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType = MeshHandle<Pack>> class TransportSystemFactory
{
public:
    using ScalarTerms = FVM::ScalarTerms<Pack, MeshType>;
    using VectorTerms = FVM::VectorTerms<Pack, MeshType>;
    using WeightedScalarTerms = FVM::WeightedScalarTerms<Pack, MeshType>;
    using TemperatureTerms = FVM::TemperatureTerms<Pack, MeshType>;
    using MomentumTerms = FVM::MomentumTerms<Pack, MeshType>;
    using ScalarBoundary = ScalarTransportBoundary<Pack>;
    using BasicVectorBoundary = BasicVectorTransportBoundary<Pack>;
    using VelocityBoundary = VelocityTransportBoundary<Pack>;
    using WeightedScalarBoundary = CoefficientTransportBoundary<Pack, MeshType>;
    using TemperatureBoundary = CoefficientTransportBoundary<Pack, MeshType>;
    using MomentumBoundary = MomentumTransportBoundary<Pack, MeshType>;
    using ScalarOptions = ScalarAssemblyOptions<Pack, MeshType>;
    using BasicVectorOptions = BasicVectorAssemblyOptions;
    using VectorOptions = VectorAssemblyOptions<Pack, MeshType>;
    using WeightedScalarOptions = WeightedScalarAssemblyOptions<Pack, MeshType>;
    using TemperatureOptions = TemperatureAssemblyOptions<Pack, MeshType>;
    using MomentumOptions = MomentumAssemblyOptions<Pack, MeshType>;
    using ScalarContext = ScalarAssemblyContext<Pack, MeshType>;
    using BasicVectorContext = BasicVectorAssemblyContext<Pack>;
    using VectorContext = VectorAssemblyContext<Pack, MeshType>;
    using WeightedScalarContext = WeightedScalarAssemblyContext<Pack, MeshType>;
    using TemperatureContext = TemperatureAssemblyContext<Pack, MeshType>;
    using MomentumContext = MomentumAssemblyContext<Pack, MeshType>;
    using MultiColumnWeightedTerms = FVM::MultiColumnWeightedScalarTerms<Pack, MeshType>;
    using MultiColumnWeightedBoundary = FVM::MultiColumnWeightedScalarBoundary<Pack, MeshType>;
    using MultiColumnWeightedContext = FVM::MultiColumnWeightedScalarContext<Pack, MeshType>;

    SIMPLEFLUID_FVM_EXPORT static TransportSystem<Pack> assemble(
        ScalarTerms terms, ScalarBoundary boundary, ScalarOptions options, ScalarContext context = {});
    SIMPLEFLUID_FVM_EXPORT static VectorTransportSystem<Pack> assemble(
        VectorTerms terms, BasicVectorBoundary boundary, BasicVectorOptions options, BasicVectorContext context = {});
    SIMPLEFLUID_FVM_EXPORT static VectorTransportSystem<Pack> assemble(
        VectorTerms terms, VelocityBoundary boundary, VectorOptions options, VectorContext context = {});
    SIMPLEFLUID_FVM_EXPORT static TransportSystem<Pack> assemble(WeightedScalarTerms terms,
        WeightedScalarBoundary boundary, WeightedScalarOptions options, WeightedScalarContext context = {});
    SIMPLEFLUID_FVM_EXPORT static MultiColumnTransportSystem<Pack> assemble_multi_column(
        MultiColumnWeightedTerms terms, MultiColumnWeightedBoundary boundary, WeightedScalarOptions options,
        MultiColumnWeightedContext context = {});
    SIMPLEFLUID_FVM_EXPORT static MultiColumnTransportSystem<Pack> refresh_multi_column_rhs(
        MultiColumnWeightedTerms terms, MultiColumnWeightedBoundary boundary, WeightedScalarOptions options,
        MultiColumnWeightedContext context);
    SIMPLEFLUID_FVM_EXPORT static TransportSystem<Pack> assemble(TemperatureTerms terms, TemperatureBoundary boundary,
        TemperatureOptions options, TemperatureContext context = {});
    SIMPLEFLUID_FVM_EXPORT static TransportSystem<Pack> refresh_temperature_rhs(
        TemperatureTerms terms, TemperatureBoundary boundary, TemperatureOptions options, TemperatureContext context);
    SIMPLEFLUID_FVM_EXPORT static VectorTransportSystem<Pack> assemble(
        MomentumTerms terms, MomentumBoundary boundary, MomentumOptions options, MomentumContext context = {});
};

// Export supported static-mesh entry points explicitly: Clang otherwise propagates
// the hidden mesh argument visibility to implicit/explicit instantiations.
template<>
SIMPLEFLUID_FVM_EXPORT TransportSystem<DefaultTpetraTypes>
TransportSystemFactory<DefaultTpetraTypes,
    Meshes::PartitionedMesh<Meshes::OrthogonalCartesian3D, DefaultTpetraTypes>>::assemble(
    ScalarTerms, ScalarBoundary, ScalarOptions, ScalarContext);

template<>
SIMPLEFLUID_FVM_EXPORT VectorTransportSystem<DefaultTpetraTypes>
TransportSystemFactory<DefaultTpetraTypes,
    Meshes::PartitionedMesh<Meshes::OrthogonalCartesian3D, DefaultTpetraTypes>>::assemble(
    VectorTerms, VelocityBoundary, VectorOptions, VectorContext);

template<>
SIMPLEFLUID_FVM_EXPORT TransportSystem<DefaultTpetraTypes>
TransportSystemFactory<DefaultTpetraTypes,
    Meshes::PartitionedMesh<Meshes::OrthogonalCartesian3D, DefaultTpetraTypes>>::assemble(
    WeightedScalarTerms, WeightedScalarBoundary, WeightedScalarOptions, WeightedScalarContext);

template<>
SIMPLEFLUID_FVM_EXPORT MultiColumnTransportSystem<DefaultTpetraTypes>
TransportSystemFactory<DefaultTpetraTypes,
    Meshes::PartitionedMesh<Meshes::OrthogonalCartesian3D, DefaultTpetraTypes>>::assemble_multi_column(
    MultiColumnWeightedTerms, MultiColumnWeightedBoundary, WeightedScalarOptions, MultiColumnWeightedContext);

template<>
SIMPLEFLUID_FVM_EXPORT MultiColumnTransportSystem<DefaultTpetraTypes>
TransportSystemFactory<DefaultTpetraTypes,
    Meshes::PartitionedMesh<Meshes::OrthogonalCartesian3D, DefaultTpetraTypes>>::refresh_multi_column_rhs(
    MultiColumnWeightedTerms, MultiColumnWeightedBoundary, WeightedScalarOptions, MultiColumnWeightedContext);

template<>
SIMPLEFLUID_FVM_EXPORT TransportSystem<DefaultTpetraTypes>
TransportSystemFactory<DefaultTpetraTypes,
    Meshes::PartitionedMesh<Meshes::OrthogonalCartesian3D, DefaultTpetraTypes>>::assemble(
    TemperatureTerms, TemperatureBoundary, TemperatureOptions, TemperatureContext);

template<>
SIMPLEFLUID_FVM_EXPORT TransportSystem<DefaultTpetraTypes>
TransportSystemFactory<DefaultTpetraTypes,
    Meshes::PartitionedMesh<Meshes::OrthogonalCartesian3D, DefaultTpetraTypes>>::refresh_temperature_rhs(
    TemperatureTerms, TemperatureBoundary, TemperatureOptions, TemperatureContext);

template<>
SIMPLEFLUID_FVM_EXPORT VectorTransportSystem<DefaultTpetraTypes>
TransportSystemFactory<DefaultTpetraTypes,
    Meshes::PartitionedMesh<Meshes::OrthogonalCartesian3D, DefaultTpetraTypes>>::assemble(
    MomentumTerms, MomentumBoundary, MomentumOptions, MomentumContext);

} // namespace SimpleFluid::FVM
