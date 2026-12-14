/**
 * @file Configuration.cc
 * @brief Deterministic model and solver option encodings for MPI parity and checkpoint replay.
 */

#include "solvers/details/coupling/Configuration.hh"

#include "dataclass/BoundaryConditions.hh"
#include "dataclass/LinearSolverOptions.hh"
#include "equations/BoussFiniteVapor.hh"
#include "equations/BoussinesqModel.hh"
#include "equations/ConvectionBoundary.hh"
#include "equations/PlanarFreeSurfaceClosure.hh"
#include "equations/ReactingGasProperties.hh"
#include "equations/TimeStepperOptions.hh"
#include "materials/BoussinesqProperties.hh"

#include <algorithm>
#include <iomanip>
#include <optional>
#include <sstream>

namespace SimpleFluid::coupling_detail
{
namespace
{
struct Signature
{
    std::ostringstream encoded;
    Signature() { encoded << std::hexfloat; }

    void scalar(const auto value) { encoded << value << ';'; }
    void string(const std::string& value) { encoded << value.size() << ':' << value << ';'; }

    void real_array(const auto& values)
    {
        scalar(values.size());
        for (const auto value : values)
        {
            scalar(value);
        }
    }
    void string_array(const auto& values)
    {
        scalar(values.size());
        for (const auto& value : values)
        {
            string(value);
        }
    }
    void optional_real(const std::optional<real_t>& value)
    {
        scalar(value.has_value());
        if (value)
        {
            scalar(*value);
        }
    }
    void linear_options(const LinearSolverOptions& value)
    {
        scalar(value.max_iterations);
        scalar(value.tolerance);
        scalar(value.verbosity);
        scalar(static_cast<int>(value.backend));
        scalar(static_cast<int>(value.preconditioner));
        scalar(value.reuse_preconditioner);
    }
    void scalar_boundaries(const BoundaryConditionMap& values)
    {
        std::vector<std::string> names;
        names.reserve(values.size());
        for (const auto& [name, condition] : values)
        {
            (void) condition;
            names.push_back(name);
        }
        std::ranges::sort(names);
        scalar(names.size());
        for (const auto& name : names)
        {
            const auto& condition = values.at(name);
            string(name);
            scalar(static_cast<int>(condition.type));
            scalar(condition.value);
            scalar(condition.robin_coefficient);
        }
    }
    void vector_boundaries(const VectorBoundaryConditionMap& values)
    {
        std::vector<std::string> names;
        names.reserve(values.size());
        for (const auto& [name, condition] : values)
        {
            (void) condition;
            names.push_back(name);
        }
        std::ranges::sort(names);
        scalar(names.size());
        for (const auto& name : names)
        {
            const auto& condition = values.at(name);
            string(name);
            scalar(static_cast<int>(condition.type));
            scalar(condition.value.x);
            scalar(condition.value.y);
            scalar(condition.value.z);
            scalar(condition.robin_coefficient);
        }
    }

    void reacting_gas(const ReactingGasOptions* gas)
    {
        scalar(gas != nullptr);
        if (gas)
        {
            scalar(static_cast<int>(gas->mode));
            scalar(static_cast<int>(gas->source_schedule));
            scalar(static_cast<int>(gas->pressure_mode));
            scalar(static_cast<int>(gas->solution_transport));
            scalar(static_cast<int>(gas->bubble_transport));
            scalar(static_cast<int>(gas->rise_velocity_mode));
            scalar(static_cast<int>(gas->surface_tension_mode));
            scalar(static_cast<int>(gas->mass_transfer_mode));
            scalar(static_cast<int>(gas->bulk_diffusion));
            scalar(gas->reference_pressure);
            scalar(gas->minimum_absolute_pressure);
            scalar(gas->alpha_min);
            scalar(gas->alpha_max);
            scalar(gas->surface_tension);
            scalar(gas->constant_slip_velocity);
            scalar(gas->bubble_gravity);
            scalar(gas->rise_velocity_tolerance);
            scalar(gas->max_rise_velocity_iterations);
            scalar(gas->min_radius);
            scalar(gas->max_radius);
            scalar(gas->transport_solver_tolerance);
            scalar(gas->max_subcycles);
            scalar(gas->micro_dissolution_frequency);
            scalar(gas->large_dissolution_frequency);
            scalar(gas->micro_conversion_frequency);
            scalar(static_cast<bool>(gas->species_source));
            scalar(static_cast<bool>(gas->population_process));
            scalar(gas->population_substep_relative_tolerance);
            scalar(static_cast<bool>(gas->initial_species_state));
            scalar(static_cast<bool>(gas->initial_population_numbers));
            scalar(static_cast<bool>(gas->surface_tension_correlation));
            scalar(gas->reaction_advance.maximumSubstep);
            scalar(gas->reaction_advance.maximumSubsteps);
            scalar(gas->reaction_advance.maximumRetries);
            scalar(static_cast<bool>(gas->reaction_mechanism));
            if (gas->reaction_mechanism)
            {
                scalar(gas->reaction_mechanism->catalog().fingerprint());
                scalar(static_cast<int>(gas->reaction_mechanism->energy_convention()));
                for (const auto& reaction : gas->reaction_mechanism->reactions())
                {
                    scalar(reaction.id);
                    string(reaction.name);
                    scalar(reaction.heatPerExtent);
                    scalar(reaction.changes.size());
                    for (const auto& term : reaction.changes)
                    {
                        scalar(term.species);
                        scalar(static_cast<int>(term.phase));
                        scalar(term.coefficient);
                        string(term.population);
                    }
                }
            }
            scalar(gas->species_properties.size());
            for (const auto& property : gas->species_properties)
            {
                scalar(property.species);
                scalar(property.diffusivity);
                scalar(property.henry_coefficient);
                scalar(static_cast<bool>(property.diffusivity_provider));
                scalar(static_cast<bool>(property.equilibrium_concentration));
                scalar(static_cast<bool>(property.carried_molar_enthalpy));
            }
            for (const auto& eos : {gas->liquid_thermodynamics, gas->gas_thermodynamics})
            {
                scalar(static_cast<bool>(eos));
                if (!eos)
                    continue;
                scalar(eos->catalog().fingerprint());
                scalar(static_cast<int>(eos->kind()));
                scalar(static_cast<int>(eos->energy_convention()));
                scalar(eos->bounds().minimum_temperature);
                scalar(eos->bounds().maximum_temperature);
                scalar(eos->bounds().minimum_pressure);
                scalar(eos->bounds().maximum_pressure);
            }
            scalar(static_cast<bool>(gas->bouss_reference));
            if (gas->bouss_reference)
                scalar(Reacting::bouss_configuration_signature(*gas->bouss_reference, *gas->bouss_sources));
            real_array(gas->pressure_history_times);
            real_array(gas->pressure_history_values);
            string_array(gas->population_ids);
            string_array(gas->free_surface_patches);
        }
    }
};
} // namespace

[[nodiscard]] std::string encode_headspace_metadata(const HeadspaceMetadata& metadata)
{
    std::ostringstream encoded;
    encoded << std::hexfloat << metadata.catalog_fingerprint << ':' << metadata.provider_identity.size() << ':'
            << metadata.provider_identity << ':' << metadata.provider_revision << ':'
            << metadata.prescribed_temperature_only;
    for (const auto bound : metadata.validity_bounds)
        encoded << ':' << bound;
    return encoded.str();
}

/** @brief Deterministically encode every free-surface option for MPI parity. */
[[nodiscard]] std::string encode_free_surface_options(const FreeSurfaceOptions& options)
{
    Signature signature;
    signature.scalar(options.enabled);
    signature.scalar(static_cast<int>(options.mode));
    signature.scalar(static_cast<int>(options.gravity_axis));
    signature.scalar(options.validity_warning_relative_level_change);
    signature.scalar(static_cast<int>(options.range_policy));
    signature.optional_real(options.initial_liquid_volume);
    signature.optional_real(options.initial_clear_level);

    signature.scalar(static_cast<int>(options.vessel.mode));
    signature.scalar(options.vessel.bottom_elevation);
    signature.scalar(options.vessel.top_elevation);
    signature.scalar(options.vessel.cross_section_area);
    signature.scalar(options.vessel.total_internal_volume);
    signature.real_array(options.vessel.height_table);
    signature.real_array(options.vessel.volume_table);

    signature.scalar(static_cast<int>(options.liquid_mass.mode));
    signature.optional_real(options.liquid_mass.initial_liquid_mass);
    signature.scalar(static_cast<int>(options.liquid_mass.depletion_policy));

    signature.scalar(static_cast<int>(options.headspace.mode));
    signature.scalar(static_cast<int>(options.headspace.temperature_mode));
    signature.scalar(options.headspace.ambient_pressure);
    signature.scalar(options.headspace.initial_pressure);
    signature.scalar(options.headspace.initial_temperature);
    signature.scalar(options.headspace.gas_constant);
    signature.scalar(options.headspace.compressibility_factor);
    signature.scalar(options.headspace.total_internal_volume);
    signature.scalar(options.headspace.initial_moles.size());
    for (const auto& [species, moles] : options.headspace.initial_moles)
    {
        signature.string(species);
        signature.scalar(moles);
    }
    signature.scalar(options.headspace.infer_initial_moles);
    signature.real_array(options.headspace.prescribed_temperature_times);
    signature.real_array(options.headspace.prescribed_temperature_values);

    signature.scalar(options.coupling.maximum_correctors);
    signature.scalar(options.coupling.absolute_tolerance);
    signature.scalar(options.coupling.relative_tolerance);
    signature.scalar(options.coupling.relaxation);
    signature.scalar(options.coupling.minimum_absolute_pressure);
    signature.scalar(options.coupling.maximum_absolute_pressure);
    signature.scalar(options.coupling.volume_absolute_tolerance);
    signature.scalar(options.coupling.volume_relative_tolerance);
    signature.scalar(options.coupling.gas_absolute_tolerance);
    signature.scalar(options.coupling.gas_relative_tolerance);

    signature.string(options.ale.top_boundary);
    signature.optional_real(options.ale.deformation_start_elevation);
    signature.optional_real(options.ale.maximum_level_change);
    signature.scalar(options.ale.gcl_absolute_tolerance);
    signature.scalar(options.ale.gcl_relative_tolerance);
    signature.scalar(options.ale.maximum_correctors);
    signature.scalar(options.ale.level_tolerance_from_volume);
    signature.scalar(options.ale.level_absolute_tolerance);
    signature.scalar(options.ale.level_relative_tolerance);
    signature.scalar(options.ale.relaxation);
    signature.scalar(options.ale.aitken);
    signature.scalar(options.ale.initial_relaxation);
    signature.scalar(options.ale.minimum_relaxation);
    signature.scalar(options.ale.maximum_relaxation);
    signature.optional_real(options.ale.quality_limits.maximum_growth_ratio);
    signature.optional_real(options.ale.quality_limits.maximum_non_orthogonality_degrees);
    signature.optional_real(options.ale.quality_limits.maximum_skewness);
    signature.optional_real(options.ale.quality_limits.maximum_aspect_ratio);
    return signature.encoded.str();
}

/** Deterministically encode every rank-global choice used by planar ALE. */
[[nodiscard]] std::string encode_planar_ale_runtime_options(const TimeStepperOptions& time,
    const LinearSolverOptions& linear, const LinearSolverOptions& pressure_linear,
    const LinearSolverOptions& momentum_linear, const BoussinesqModelOptions& model,
    const MaterialFeedbackOptions* feedback, const ReactingGasOptions* gas, const BoundaryConditionSet& boundaries,
    const std::vector<std::pair<std::string, bool>>& temperature_sources, bool mutable_mesh, bool physical_transport,
    bool turbulence_enabled, bool boiling_enabled, bool scalar_void_explicit, bool material_updater,
    bool dynamic_temperature_sources)
{
    Signature signature;
    signature.scalar(time.time_step);
    signature.scalar(time.steps);
    signature.scalar(time.thermal_diffusivity);
    signature.scalar(time.kinematic_viscosity);
    signature.scalar(time.thermal_expansion);
    signature.scalar(time.gravity_x);
    signature.scalar(time.gravity_y);
    signature.scalar(time.gravity_z);
    signature.scalar(time.reference_temperature);
    signature.scalar(static_cast<int>(time.non_orthogonal_treatment));
    signature.scalar(static_cast<int>(time.pressure_gradient_scheme));
    signature.scalar(static_cast<int>(time.coefficient_interpolation));
    signature.scalar(time.n_non_orthogonal_correctors);
    signature.scalar(static_cast<int>(time.pressure_velocity_coupling));
    signature.scalar(time.n_pressure_correctors);
    signature.scalar(time.n_outer_correctors);
    signature.linear_options(linear);
    signature.linear_options(pressure_linear);
    signature.linear_options(momentum_linear);

    signature.scalar(model.reference_density);
    signature.scalar(model.density);
    signature.scalar(model.specific_heat_capacity);
    signature.optional_real(model.dynamic_viscosity);
    signature.optional_real(model.thermal_conductivity);
    signature.scalar(model.density_feedback_enabled);
    signature.string_array(model.temperature_source_names);
    signature.real_array(model.temperature_source_power_densities);

    signature.scalar(feedback != nullptr);
    if (feedback != nullptr)
    {
        signature.scalar(static_cast<int>(feedback->density_mode));
        signature.scalar(static_cast<int>(feedback->viscosity_mode));
        signature.scalar(feedback->reference_density);
        signature.scalar(feedback->liquid_density);
        signature.scalar(feedback->gas_density);
        signature.scalar(feedback->reference_temperature);
        signature.scalar(feedback->thermal_expansion);
        signature.scalar(feedback->reference_dynamic_viscosity);
        signature.scalar(feedback->min_density);
        signature.scalar(feedback->min_viscosity);
    }

    signature.reacting_gas(gas);

    signature.scalar_boundaries(boundaries.temperature);
    signature.string(convection_detail::configuration_signature(boundaries.convection));
    signature.vector_boundaries(boundaries.velocity);
    signature.scalar_boundaries(boundaries.pressure);
    signature.scalar_boundaries(boundaries.turbulence.turbulent_kinetic_energy);
    signature.scalar_boundaries(boundaries.turbulence.dissipation_rate);
    signature.scalar_boundaries(boundaries.turbulence.specific_dissipation_rate);
    signature.scalar(temperature_sources.size());
    for (const auto& [name, enabled] : temperature_sources)
    {
        signature.string(name);
        signature.scalar(enabled);
    }
    signature.scalar(mutable_mesh);
    signature.scalar(false); // Fixed native backend slot in the transaction configuration encoding.
    signature.scalar(physical_transport);
    signature.scalar(turbulence_enabled);
    signature.scalar(boiling_enabled);
    signature.scalar(scalar_void_explicit);
    signature.scalar(material_updater);
    signature.scalar(dynamic_temperature_sources);
    return signature.encoded.str();
}

} // namespace SimpleFluid::coupling_detail
