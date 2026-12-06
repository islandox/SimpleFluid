/** @file MaterialFieldUpdater.hh
 * @brief Stage isobaric material properties from owned temperatures and publish them locally.
 */
#pragma once

#include "equations/BoussinesqModel.hh"
#include "materials/MaterialProvider.hh"

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace SimpleFluid
{
namespace material_updater_detail
{

template<class Value>
concept ArithmeticProperty = std::is_arithmetic_v<std::remove_cvref_t<Value>>;

} // namespace material_updater_detail

/** Batch properties carry four scalar coefficients. The provider validates its input domain. */
template<class Provider>
concept MaterialBatchProvider = requires(const Provider& provider, std::span<const sf_material_input> inputs,
    typename Provider::properties_type properties, std::span<typename Provider::properties_type> scratch) {
    { provider.composition_count() } -> std::convertible_to<std::size_t>;
    { properties.density } -> material_updater_detail::ArithmeticProperty;
    { properties.specific_heat_capacity } -> material_updater_detail::ArithmeticProperty;
    { properties.dynamic_viscosity } -> material_updater_detail::ArithmeticProperty;
    { properties.thermal_conductivity } -> material_updater_detail::ArithmeticProperty;
    { provider.evaluate_staged(inputs, scratch) } -> std::same_as<void>;
};

/** Prescribed absolute pressure in Pa and constant composition in provider order and units. */
struct IsobaricMaterialState
{
    double absolute_pressure = 0;
    std::vector<double> composition;
};

namespace material_updater_detail
{

inline void validate_composition(std::span<const double> composition, std::size_t count)
{
    if (composition.size() != count)
        throw std::invalid_argument("Material composition count does not match the provider schema.");
    for (const auto component : composition)
        if (!std::isfinite(component))
            throw std::invalid_argument("Material composition must contain finite values.");
}

inline sf_material_input state_input(double temperature, double pressure, std::span<const double> composition)
{
    return {temperature, pressure, composition.empty() ? nullptr : composition.data(), composition.size()};
}

template<class Scalar, ArithmeticProperty Value>
Scalar checked_coefficient(Value value, bool strictly_positive, const char* name)
{
    const auto wide = static_cast<long double>(value);
    if (!std::isfinite(wide) || wide < 0 || (strictly_positive && wide == 0) ||
        wide > static_cast<long double>(std::numeric_limits<Scalar>::max()))
        throw std::invalid_argument(std::string("Invalid material ") + name + " for the destination scalar type.");
    const auto coefficient = static_cast<Scalar>(value);
    if (wide > 0 && coefficient == Scalar{})
        throw std::invalid_argument(std::string("Material ") + name + " underflows the destination scalar type.");
    return coefficient;
}

template<class Scalar, class Properties> std::array<Scalar, 4> checked_coefficients(const Properties& value)
{
    return {checked_coefficient<Scalar>(value.density, true, "density"),
        checked_coefficient<Scalar>(value.specific_heat_capacity, true, "specific heat capacity"),
        checked_coefficient<Scalar>(value.dynamic_viscosity, false, "dynamic viscosity"),
        checked_coefficient<Scalar>(value.thermal_conductivity, false, "thermal conductivity")};
}

template<class Provider>
concept StoredMaterialProvider = MaterialBatchProvider<Provider> && !std::derived_from<Provider, MaterialProvider>;

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, StoredMaterialProvider Provider> class BatchUpdater
{
    struct Configuration
    {
        SP<const MeshType> mesh;
        Provider provider;
        IsobaricMaterialState state;
    };

public:
    BatchUpdater(SP<const MeshType> mesh, Provider provider, IsobaricMaterialState state)
        : d_config(std::make_shared<const Configuration>(
              Configuration{std::move(mesh), std::move(provider), std::move(state)}))
    {
        const auto& mapping = d_config->state;
        if (!std::isfinite(mapping.absolute_pressure) || mapping.absolute_pressure <= 0)
            throw std::invalid_argument("Material absolute pressure must be finite and positive [Pa].");
        validate_composition(mapping.composition, d_config->provider.composition_count());
    }

    // Each function copy gets its own scratch and shares the immutable binding.
    BatchUpdater(const BatchUpdater& other) noexcept : d_config(other.d_config) {}
    BatchUpdater(BatchUpdater&&) noexcept = default;

    void operator()(
        const BoussinesqUpdateContext<Pack, MeshType>& context, MaterialPropertyFields<Pack, MeshType>& material)
    {
        const auto& mesh = d_config->mesh ? *d_config->mesh : context.mesh;
        if (&context.mesh != &mesh || &context.temperature.mesh() != &mesh || &material.density.mesh() != &mesh ||
            &material.specific_heat_capacity.mesh() != &mesh || &material.dynamic_viscosity.mesh() != &mesh ||
            &material.thermal_conductivity.mesh() != &mesh)
            throw std::invalid_argument("Material updater received fields on different meshes.");

        const auto count = mesh.num_owned_cells();
        d_inputs.resize(count);
        d_staged.resize(count);
        if (count == 0)
            return;
        {
            const auto temperatures = context.temperature.owned_read_view();
            const auto& state = d_config->state;
            for (std::size_t row = 0; row < count; ++row)
                d_inputs[row] = state_input(temperatures(row, 0), state.absolute_pressure, state.composition);
        }
        d_config->provider.evaluate_staged(d_inputs, d_staged);

        using Scalar = typename Pack::scalar_type;
        for (const auto& row : d_staged)
            static_cast<void>(checked_coefficients<Scalar>(row));

        // Acquire every owned view before assigning any values. All conversions
        // below are scalar casts already checked on this batch.
        auto density = material.density.owned_write_view();
        auto cp = material.specific_heat_capacity.owned_write_view();
        auto viscosity = material.dynamic_viscosity.owned_write_view();
        auto conductivity = material.thermal_conductivity.owned_write_view();
        for (std::size_t row = 0; row < count; ++row)
        {
            const auto& value = d_staged[row];
            density(row, 0) = static_cast<Scalar>(value.density);
            cp(row, 0) = static_cast<Scalar>(value.specific_heat_capacity);
            viscosity(row, 0) = static_cast<Scalar>(value.dynamic_viscosity);
            conductivity(row, 0) = static_cast<Scalar>(value.thermal_conductivity);
        }
    }

private:
    std::shared_ptr<const Configuration> d_config;
    std::vector<sf_material_input> d_inputs;
    std::vector<typename Provider::properties_type> d_staged;
};

/** Resolve the mesh from each context for adapters whose public API does not take a mesh. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, StoredMaterialProvider Provider>
auto make_context_material_field_updater(Provider provider, IsobaricMaterialState state) ->
    typename MaterialPropertyFields<Pack, MeshType>::updater_type
{
    return BatchUpdater<Pack, MeshType, Provider>({}, std::move(provider), std::move(state));
}

} // namespace material_updater_detail

/** Evaluate one reference state without enabling density feedback or evaluating a separate expansion law. */
template<MaterialBatchProvider Provider>
BoussinesqModelOptions material_model_options(const Provider& provider, double temperature_K,
    double absolute_pressure_Pa, std::span<const double> composition = {})
{
    material_updater_detail::validate_composition(composition, provider.composition_count());
    const auto input = material_updater_detail::state_input(temperature_K, absolute_pressure_Pa, composition);
    typename Provider::properties_type staged{};
    provider.evaluate_staged(std::span(&input, 1), std::span(&staged, 1));
    const auto [density, cp, viscosity, conductivity] = material_updater_detail::checked_coefficients<real_t>(staged);
    BoussinesqModelOptions options;
    options.reference_density = options.density = density;
    options.specific_heat_capacity = cp;
    options.dynamic_viscosity = viscosity;
    options.thermal_conductivity = conductivity;
    return options;
}

/** Bind an owned provider and reusable staging to the exact mesh. Invoke one callback instance serially. */
template<TpetraTypePack Pack = DefaultTpetraTypes, SimpleFluid::MeshType MeshType = MeshHandle<Pack>,
    material_updater_detail::StoredMaterialProvider Provider>
auto make_material_field_updater(std::type_identity_t<SP<const MeshType>> mesh, Provider provider,
    IsobaricMaterialState state) -> typename MaterialPropertyFields<Pack, MeshType>::updater_type
{
    if (!mesh)
        throw std::invalid_argument("Material field updater requires a non-null mesh.");
    return material_updater_detail::BatchUpdater<Pack, MeshType, Provider>(
        std::move(mesh), std::move(provider), std::move(state));
}

} // namespace SimpleFluid
