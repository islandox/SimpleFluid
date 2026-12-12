/** @file WeightedAndTemperature.tcc
 * @brief Adapt weighted scalar and temperature terms to the common scalar assembly.
 */
#include "FVM/TransportSystem.hh"
#include "FVM/details/FieldStoredTransportSystem.hh"

#include <array>
#include <stdexcept>
#include <utility>

namespace SimpleFluid::FVM::detail
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL TransportSystem<Pack> assemble_stored_weighted(WeightedScalarTerms<Pack, MeshType> terms,
    CoefficientTransportBoundary<Pack, MeshType> boundary, WeightedScalarAssemblyOptions<Pack, MeshType> options,
    WeightedScalarAssemblyContext<Pack, MeshType> resources)
{
    const auto& old_values = terms.history.old_values;
    const auto& face_fluxes = terms.face_fluxes;
    const auto time_step = terms.history.time_step;
    auto cached_matrix = std::move(resources.cached_matrix);
    const auto* geometry_cache = resources.geometry_cache;
    auto boundary_value = std::move(boundary.value);
    auto boundary_condition = std::move(boundary.condition);
    const auto* ale = resources.ale;
    const auto* older_values = terms.history.older_values;
    auto source = std::move(terms.sources.source);
    auto implicit_sink = std::move(terms.sources.implicit_sink);
    auto fixed_cell_value = std::move(terms.constraints.fixed_cell_value);
    const auto* boundary_diffusivity = boundary.coefficients;
    auto* symbolic_plan = resources.symbolic_plan;
    auto cached_rhs = std::move(resources.cached_rhs);
    const auto& storage_weight = terms.coefficients.storage_weight;
    const auto& advection_weight = terms.coefficients.advection_weight;
    const auto& diffusivity = terms.coefficients.diffusivity;
    const auto* old_storage_weight = terms.coefficients.old_storage_weight;

    const auto incompatible_fields =
        old_values.mesh_ptr().get() != face_fluxes.mesh_ptr().get() ||
                old_values.mesh_ptr().get() != storage_weight.mesh_ptr().get() ||
                old_values.mesh_ptr().get() != advection_weight.mesh_ptr().get() ||
                old_values.mesh_ptr().get() != diffusivity.mesh_ptr().get() ||
                (old_storage_weight != nullptr && old_values.mesh_ptr().get() != old_storage_weight->mesh_ptr().get())
            ? 1
            : 0;
    const auto storage_data = storage_weight.local_read_view();
    const auto old_storage_data = old_storage_weight == nullptr ? storage_data : old_storage_weight->local_read_view();
    const auto advection_data = advection_weight.local_read_view();
    const auto diffusion_data = diffusivity.local_read_view();
    const ScalarTransportCoefficientAccess<Pack> coefficients{
        WeightedScalarTransportWeights<Pack>{TransportCoefficientView<Pack>{storage_data},
            TransportCoefficientView<Pack>{old_storage_data}, TransportCoefficientView<Pack>{advection_data}},
        TransportCoefficientView<Pack>{diffusion_data}};
    return assemble_stored_scalar_coefficients<Pack, MeshType>(
        {.history = {old_values, time_step, older_values},
            .face_fluxes = face_fluxes,
            .coefficients = coefficients,
            .sources = {std::move(source), std::move(implicit_sink)},
            .constraints = {std::move(fixed_cell_value)}},
        {std::move(boundary_condition), std::move(boundary_value), boundary_diffusivity}, options,
        {.cached_matrix = std::move(cached_matrix),
            .geometry_cache = geometry_cache,
            .ale = ale,
            .symbolic_plan = symbolic_plan,
            .cached_rhs = std::move(cached_rhs)},
        {.has_distinct_old_storage = old_storage_weight != nullptr,
            .incompatible_fields = incompatible_fields,
            .diagnostic = "weighted_scalar_transport_system"});
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL TransportSystem<Pack> assemble_stored_temperature(TemperatureTerms<Pack, MeshType> terms,
    CoefficientTransportBoundary<Pack, MeshType> boundary, TemperatureAssemblyOptions<Pack, MeshType> options,
    TemperatureAssemblyContext<Pack, MeshType> resources, bool rhs_only)
{
    const auto& old_values = terms.history.old_values;
    const auto& face_fluxes = terms.face_fluxes;
    const auto time_step = terms.history.time_step;
    auto cached_matrix = std::move(resources.cached_matrix);
    const auto* geometry_cache = resources.geometry_cache;
    auto boundary_value = std::move(boundary.value);
    auto boundary_condition = std::move(boundary.condition);
    const auto coefficient_interpolation = options.coefficient_interpolation;
    const auto* ale = resources.ale;
    const auto discretization = options.discretization;
    const auto* older_values = terms.history.older_values;
    const auto& old_temperature = old_values;
    const auto* older_temperature = older_values;
    const auto& density = terms.material.density;
    const auto& specific_heat_capacity = terms.material.specific_heat_capacity;
    const auto& thermal_conductivity = terms.material.thermal_conductivity;
    const auto* old_density = terms.material.old_density;
    const auto* old_specific_heat_capacity = terms.material.old_specific_heat_capacity;
    auto power_density = std::move(terms.power_density);
    const auto* boundary_thermal_conductivity = boundary.coefficients;

    const std::array<int, 4> local_old_property_state{old_density == nullptr ? 0 : 1, old_density == nullptr ? 0 : -1,
        old_specific_heat_capacity == nullptr ? 0 : 1, old_specific_heat_capacity == nullptr ? 0 : -1};
    const auto old_property_state = reduce_transport_validation_state(old_temperature.mesh(), local_old_property_state);
    if (old_property_state[0] != -old_property_state[1] || old_property_state[2] != -old_property_state[3])
    {
        throw std::invalid_argument("physical_temperature_transport_system requires every rank to select the same "
                                    "accepted-old property fields.");
    }
    const auto incompatible_fields =
        old_temperature.mesh_ptr().get() != face_fluxes.mesh_ptr().get() ||
                old_temperature.mesh_ptr().get() != density.mesh_ptr().get() ||
                old_temperature.mesh_ptr().get() != specific_heat_capacity.mesh_ptr().get() ||
                old_temperature.mesh_ptr().get() != thermal_conductivity.mesh_ptr().get() ||
                (old_density != nullptr && old_temperature.mesh_ptr().get() != old_density->mesh_ptr().get()) ||
                (old_specific_heat_capacity != nullptr &&
                    old_temperature.mesh_ptr().get() != old_specific_heat_capacity->mesh_ptr().get())
            ? 1
            : 0;
    const auto density_data = density.local_read_view();
    const auto specific_heat_capacity_data = specific_heat_capacity.local_read_view();
    const auto conductivity_data = thermal_conductivity.local_read_view();
    const auto* accepted_density = old_density == nullptr ? &density : old_density;
    const auto* accepted_specific_heat_capacity =
        old_specific_heat_capacity == nullptr ? &specific_heat_capacity : old_specific_heat_capacity;
    const auto accepted_density_data = accepted_density->local_read_view();
    const auto accepted_specific_heat_capacity_data = accepted_specific_heat_capacity->local_read_view();
    const ScalarTransportCoefficientAccess<Pack> coefficients{
        PhysicalTemperatureTransportWeights<Pack>{
            TransportProductCoefficientView<Pack>{density_data, specific_heat_capacity_data},
            TransportProductCoefficientView<Pack>{accepted_density_data, accepted_specific_heat_capacity_data}},
        TransportCoefficientView<Pack>{conductivity_data}};
    return assemble_stored_scalar_coefficients<Pack, MeshType>(
        {.history = {old_temperature, time_step, older_temperature},
            .face_fluxes = face_fluxes,
            .coefficients = coefficients,
            .sources = {.source = std::move(power_density)}},
        {std::move(boundary_condition), std::move(boundary_value), boundary_thermal_conductivity},
        {.discretization = discretization,
            .correction = options.correction,
            .coefficient_interpolation = coefficient_interpolation},
        {.cached_matrix = std::move(cached_matrix), .geometry_cache = geometry_cache, .ale = ale},
        {.has_distinct_old_storage = old_density != nullptr || old_specific_heat_capacity != nullptr,
            .incompatible_fields = incompatible_fields,
            .diagnostic = "physical_temperature_transport_system",
            .allow_robin = true,
            .rhs_only = rhs_only});
}

} // namespace SimpleFluid::FVM::detail
