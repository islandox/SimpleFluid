/**
 * @file BoussinesqMomentumEquation.hh
 * @brief Boussinesq buoyancy specialization of incompressible momentum.
 */
#pragma once

#include "equations/BoussinesqModel.hh"
#include "equations/IncompressibleMomentumEquation.hh"

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
class SIMPLEFLUID_EQUATIONS_EXPORT BoussinesqMomentumEquation : public IncompressibleMomentumEquation<Pack, MeshType>
{
public:
    using base_type = IncompressibleMomentumEquation<Pack, MeshType>;
    using mesh_type = typename base_type::mesh_type;
    using field_type = typename base_type::field_type;
    using boundary_cache_type = typename base_type::boundary_cache_type;
    using material_type = MaterialPropertyFields<Pack, mesh_type>;
    using scalar_type = typename base_type::scalar_type;
    using local_ordinal_type = typename base_type::local_ordinal_type;
    using source_type = typename base_type::source_type;
    using velocity_field_type = typename base_type::velocity_field_type;
    using typename base_type::ClosedNormalizedStep;
    using typename base_type::ClosedPhysicalStep;

    struct NormalizedInputs
    {
        typename base_type::NormalizedInputs transport;
        const field_type& temperature;
    };

    struct PhysicalInputs
    {
        typename base_type::NormalizedInputs transport;
        const field_type& temperature;
        const material_type& material;
        scalar_type reference_density;
        bool density_feedback_enabled;
        const field_type* dynamic_viscosity_override = nullptr;
        const boundary_cache_type* boundary_dynamic_viscosity = nullptr;
    };

    explicit BoussinesqMomentumEquation(SP<const mesh_type> mesh);

    ClosedNormalizedStep close_normalized(const NormalizedInputs& inputs) const;
    ClosedPhysicalStep close_physical(const PhysicalInputs& inputs) const;

private:
    SIMPLEFLUID_EQUATIONS_LOCAL const field_type& select_dynamic_viscosity(
        const material_type& material, const field_type* dynamic_viscosity_override) const;
    SIMPLEFLUID_EQUATIONS_LOCAL source_type buoyancy_source(const NormalizedInputs& inputs,
        const field_type* density = nullptr, scalar_type reference_density = scalar_type{1}) const;
};

extern template class BoussinesqMomentumEquation<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;

} // namespace SimpleFluid
