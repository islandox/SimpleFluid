/**
 * @file IncompressibleMomentumEquation.hh
 * @brief Physical terms for normalized and dynamic-stress velocity transport.
 */
#pragma once

#include "FVM/BoundaryCache.hh"
#include "FVM/FaceFlux.hh"
#include "FVM/TransportAssemblyPacks.hh"
#include "FVM/TransportSystem.hh"
#include "equations/EquationForward.hh"
#include "equations/TimeStepperOptions.hh"
#include "fields/MeshFieldTraits.hh"
#include "utils/export_helper.hh"

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
class SIMPLEFLUID_EQUATIONS_EXPORT IncompressibleMomentumEquation
{
public:
    using mesh_type = MeshType;
    using field_traits = MeshFieldTraits<Pack, mesh_type>;
    using field_type = typename field_traits::scalar_cell_type;
    using velocity_field_type = typename field_traits::vector_cell_type;
    using face_flux_field_type = typename field_traits::scalar_face_type;
    using velocity_boundary_cache_type = FVM::FieldStoredVelocityBoundaryCache<Pack, mesh_type>;
    using boundary_cache_type = FVM::MeshBoundaryCache<Pack, mesh_type>;
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using source_type = FVM::VectorCellValueProvider<Pack>;
    using system_type = FVM::VectorTransportSystem<Pack>;
    using geometry_cache_type = FVM::TransportGeometryCache<mesh_type>;

    struct NormalizedInputs
    {
        const velocity_field_type& old_velocity;
        const face_flux_field_type& face_fluxes;
        const velocity_boundary_cache_type& boundary;
        const TimeStepperOptions& options;
        source_type acceleration = {};
        const FVM::ALEControlVolumeState* ale = nullptr;
    };

    struct PhysicalInputs
    {
        NormalizedInputs transport;
        const field_type& dynamic_viscosity;
        scalar_type reference_density;
        const boundary_cache_type* boundary_dynamic_viscosity = nullptr;
        FVM::AssemblyMode mode = FVM::AssemblyMode::Transient;
    };

    /** Closed terms borrow caller fields and the geometry cache for synchronous assembly. */
    struct ClosedNormalizedStep
    {
        FVM::VectorTerms<Pack, mesh_type> terms;
        FVM::VelocityTransportBoundary<Pack> boundary;
        FVM::VectorAssemblyOptions<Pack, mesh_type> assembly_options;
        const geometry_cache_type& geometry;
        const FVM::ALEControlVolumeState* ale;
        int non_orthogonal_correctors;
    };

    struct ClosedPhysicalStep
    {
        FVM::MomentumTerms<Pack, mesh_type> terms;
        FVM::MomentumTransportBoundary<Pack, mesh_type> boundary;
        FVM::MomentumAssemblyOptions<Pack, mesh_type> assembly_options;
        const geometry_cache_type& geometry;
        const FVM::ALEControlVolumeState* ale;
        int non_orthogonal_correctors;
    };

    explicit IncompressibleMomentumEquation(SP<const mesh_type> mesh);
    virtual ~IncompressibleMomentumEquation() = default;

    const mesh_type& mesh() const noexcept { return *d_mesh; }
    SP<const mesh_type> mesh_ptr() const noexcept { return d_mesh; }

    void refresh_geometry();
    void refresh_geometry(typename geometry_cache_type::shared_geometry_type geometry);

    ClosedNormalizedStep close_normalized(const NormalizedInputs& inputs) const;
    ClosedPhysicalStep close_physical(const PhysicalInputs& inputs) const;
    void validate_candidate(const velocity_field_type& candidate) const;

private:
    SIMPLEFLUID_EQUATIONS_LOCAL void validate_transport_inputs(const NormalizedInputs& inputs) const;
    SIMPLEFLUID_EQUATIONS_LOCAL FVM::VelocityTransportBoundary<Pack> close_boundary(
        const NormalizedInputs& inputs) const;

    SP<const mesh_type> d_mesh;
    geometry_cache_type d_transport_geometry_cache;
};

extern template class IncompressibleMomentumEquation<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;

} // namespace SimpleFluid
