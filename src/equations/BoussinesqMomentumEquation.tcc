#include "equations/BoussinesqMomentumEquation.hh"

#include "equations/EquationValidation.hh"

#include <cmath>
#include <utility>

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
BoussinesqMomentumEquation<Pack, MeshType>::BoussinesqMomentumEquation(SP<const mesh_type> mesh)
    : base_type(std::move(mesh))
{
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto BoussinesqMomentumEquation<Pack, MeshType>::select_dynamic_viscosity(
    const material_type& material, const field_type* dynamic_viscosity_override) const -> const field_type&
{
    if (dynamic_viscosity_override == nullptr)
    {
        return material.dynamic_viscosity;
    }

    EquationValidation::require_mesh_match(this->mesh(), *dynamic_viscosity_override, "BoussinesqMomentumEquation");
    const auto values = dynamic_viscosity_override->owned_read_view();
    int local_invalid = 0;
    for (size_t owned = 0; owned < this->mesh().num_owned_cells(); ++owned)
    {
        const auto value = values(static_cast<local_ordinal_type>(owned), 0);
        local_invalid |= !std::isfinite(value) || value < scalar_type{};
    }
    int invalid = 0;
    Teuchos::reduceAll(*this->mesh().owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_invalid, &invalid);
    if (invalid)
    {
        throw std::invalid_argument(
            "BoussinesqMomentumEquation dynamic-viscosity override must contain finite non-negative values.");
    }
    return *dynamic_viscosity_override;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto BoussinesqMomentumEquation<Pack, MeshType>::buoyancy_source(
    const NormalizedInputs& inputs, const field_type* density, scalar_type reference_density) const -> source_type
{
    EquationValidation::require_mesh_match(this->mesh(), inputs.temperature, "BoussinesqMomentumEquation");
    const auto& options = inputs.transport.options;
    const auto gravity = options.gravity_vector();
    auto acceleration = [source = inputs.transport.acceleration](local_ordinal_type cell)
    { return source ? source(cell) : typename velocity_field_type::vec_type{}; };
    if (density != nullptr)
    {
        return [gravity, values = density->owned_read_view(), reference_density, acceleration](local_ordinal_type cell)
        {
            const auto scale = (values(cell, 0) - reference_density) / reference_density;
            return gravity * scale + acceleration(cell);
        };
    }
    return [gravity, values = inputs.temperature.owned_read_view(), expansion = options.thermal_expansion,
               reference_temperature = options.reference_temperature, acceleration](local_ordinal_type cell)
    {
        const auto scale = expansion * (values(cell, 0) - reference_temperature);
        return gravity * (-scale) + acceleration(cell);
    };
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto BoussinesqMomentumEquation<Pack, MeshType>::close_normalized(const NormalizedInputs& inputs) const
    -> ClosedNormalizedStep
{
    auto transport = inputs.transport;
    transport.acceleration = buoyancy_source(inputs);
    return base_type::close_normalized(transport);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto BoussinesqMomentumEquation<Pack, MeshType>::close_physical(const PhysicalInputs& inputs) const
    -> ClosedPhysicalStep
{
    EquationValidation::require_mesh_match(this->mesh(), inputs.material.density, "BoussinesqMomentumEquation");
    const auto& viscosity = select_dynamic_viscosity(inputs.material, inputs.dynamic_viscosity_override);
    auto transport = inputs.transport;
    transport.acceleration = buoyancy_source({inputs.transport, inputs.temperature},
        inputs.density_feedback_enabled ? &inputs.material.density : nullptr, inputs.reference_density);
    return base_type::close_physical(
        {std::move(transport), viscosity, inputs.reference_density, inputs.boundary_dynamic_viscosity});
}

} // namespace SimpleFluid
