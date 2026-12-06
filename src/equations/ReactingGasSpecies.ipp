/** @file ReactingGasSpecies.ipp
 * @brief Schema-indexed conservative field and population execution.
 */
#pragma once
#include "equations/BoussinesqEqmomOptions.hh"
#include "equations/details/BoussinesqEqmomGeometry.hh"
#include "equations/details/BoussinesqEqmomReduction.hh"
#include "MoM/details/EqmomPopulationStepper.hh"
#include "MoM/details/EqmomNodePreview.hh"
#include "equations/details/EqmomPreviewTask.hh"
#include "geometry/MeshConcepts.hh"
#include "materials/GasLiquidProperties.hh"
#include "utils/details/Binary64Arithmetic.hh"
#include <atomic>
#include <bit>
#include <utility>

namespace SimpleFluid
{
namespace reacting_species_detail
{
namespace B64 = detail::binary64;

inline double narrow(double value)
{
    if (!std::isfinite(value))
        throw std::invalid_argument("Species field conversion overflows its physical amount.");
    return value;
}

inline double shifted_pressure(double pressure, double offset, double prior)
{
    B64::Sum sum;
    sum += offset;
    sum += -prior;
    sum += pressure;
    return narrow(sum.value());
}
inline void require(bool condition, const char* message)
{
    if (!condition)
        throw std::invalid_argument(message);
}
inline std::vector<double> composition(std::span<const double> amounts)
{
    detail::CompensatedSum<double> total;
    for (const auto amount : amounts)
        total += amount;
    std::vector<double> result(amounts.size());
    if (total.value() > 0.0)
        for (std::size_t i = 0; i < amounts.size(); ++i)
            result[i] = B64::product({amounts[i]}, total.value());
    return result;
}
inline double total(std::span<const double> amounts)
{
    detail::CompensatedSum<double> sum;
    for (const auto value : amounts)
        sum += value;
    return narrow(sum.value());
}
inline double mass(const Reacting::SpeciesCatalog& catalog, std::span<const double> amounts)
{
    detail::CompensatedSum<double> sum;
    for (std::size_t i = 0; i < amounts.size(); ++i)
        sum.append(B64::product_terms({amounts[i], catalog.species()[i].molarMass}));
    return narrow(sum.value());
}
inline double reference_gas_volume(const Reacting::BoussReferenceVolume& reference, std::span<const double> moles)
{
    detail::CompensatedSum<double> sum;
    for (std::size_t s = 0; s < moles.size(); ++s)
        sum.append(B64::product_terms({moles[s], reference.gasMolarVolumes.at(s)}));
    return narrow(sum.value());
}
inline double liquid_density(
    const ReactingGasOptions& options, double temperature, double pressure, std::span<const double> moles)
{
    return options.bouss_reference
               ? options.bouss_reference->liquidDensity
               : options.liquid_thermodynamics->evaluate(temperature, pressure, composition(moles)).density;
}
inline double gas_volume(const ReactingGasOptions& options, const Reacting::SpeciesCatalog& catalog, double temperature,
    double pressure, std::span<const double> moles)
{
    return options.bouss_reference
               ? reference_gas_volume(*options.bouss_reference, moles)
               : mass(catalog, moles) /
                     options.gas_thermodynamics->evaluate(temperature, pressure, composition(moles)).density;
}
inline bool population_stage_accurate(const Reacting::SpeciesCatalog& catalog,
    const Reacting::CellSpeciesState& initial, std::span<const BubbleGasPhysics::PopulationNumberState> initialNumbers,
    const BubbleGasPhysics::MultispeciesPopulationResult& coarse,
    const BubbleGasPhysics::MultispeciesPopulationResult& fine, double tolerance, double stepFraction)
{
    using P = Reacting::SpeciesPhase;
    for (const auto& species : catalog.species())
    {
        if (!catalog.allows(species.id, P::Dispersed))
            continue;
        const auto dissolved = [&](const auto& cell) { return cell.amount(catalog, species.id, P::Dissolved); };
        const auto index = catalog.index(species.id);
        B64::Sum inventory;
        inventory += dissolved(initial);
        double error = std::abs(dissolved(coarse.state) - dissolved(fine.state));
        for (std::size_t p = 0; p < initial.dispersedPopulations.size(); ++p)
        {
            inventory += initial.dispersedPopulations[p].amounts[index];
            error = std::max(error, std::abs(coarse.state.dispersedPopulations[p].amounts[index] -
                fine.state.dispersedPopulations[p].amounts[index]));
        }
        if (error != 0 && (inventory.value() <= 0 || error / inventory.value() > tolerance))
            return false;
    }
    // A birth event can turn on at the half-stage. Scale this comparison by
    // the available count or by the source increment extrapolated over the
    // physical step. This resolves a switch to a finite time bracket even
    // when the count at the start of the stage is zero.
    for (std::size_t p = 0; p < initialNumbers.size(); ++p)
    {
        const auto initialNumber = initialNumbers[p].number;
        const auto error = std::abs(coarse.numbers[p].number - fine.numbers[p].number);
        const auto scale = std::max({initialNumber, coarse.numbers[p].number, fine.numbers[p].number});
        const auto increment = std::max(std::abs(coarse.numbers[p].number - initialNumber),
            std::abs(fine.numbers[p].number - initialNumber));
        if (error > tolerance * scale && error * stepFraction > tolerance * increment)
            return false;
    }
    return true;
}

inline std::uint64_t configuration_signature(const ReactingGasOptions& options)
{
    std::uint64_t signature = 14695981039346656037ULL;
    const auto integer = [&signature](std::uint64_t value)
    {
        for (unsigned int byte = 0; byte < 8; ++byte)
        {
            signature ^= (value >> (8 * byte)) & 0xff;
            signature *= 1099511628211ULL;
        }
    };
    const auto number = [&integer](double value) { integer(std::bit_cast<std::uint64_t>(value)); };
    const auto string = [&integer](std::string_view value)
    {
        integer(value.size());
        for (const unsigned char c : value)
            integer(c);
    };
    integer(static_cast<bool>(options.reaction_mechanism));
    if (options.reaction_mechanism)
    {
        integer(options.reaction_mechanism->catalog().fingerprint());
        integer(static_cast<std::uint64_t>(options.reaction_mechanism->energy_convention()));
        for (const auto& reaction : options.reaction_mechanism->reactions())
        {
            integer(reaction.id);
            string(reaction.name);
            number(reaction.heatPerExtent);
            integer(reaction.changes.size());
            for (const auto& term : reaction.changes)
            {
                integer(term.species);
                integer(static_cast<std::uint64_t>(term.phase));
                number(term.coefficient);
                string(term.population);
            }
        }
    }
    integer(static_cast<std::uint64_t>(options.mode));
    integer(static_cast<std::uint64_t>(options.source_schedule));
    integer(static_cast<std::uint64_t>(options.pressure_mode));
    integer(static_cast<std::uint64_t>(options.solution_transport));
    integer(static_cast<std::uint64_t>(options.bulk_diffusion));
    integer(static_cast<std::uint64_t>(options.bubble_transport));
    integer(static_cast<std::uint64_t>(options.rise_velocity_mode));
    integer(static_cast<std::uint64_t>(options.mass_transfer_mode));
    integer(static_cast<std::uint64_t>(options.surface_tension_mode));
    integer(static_cast<bool>(options.species_source));
    integer(static_cast<bool>(options.population_process));
    if (options.eqmom)
        integer(options.eqmom->schema->fingerprint());
    number(options.population_substep_relative_tolerance);
    integer(static_cast<bool>(options.initial_species_state));
    integer(static_cast<bool>(options.initial_population_numbers));
    integer(static_cast<bool>(options.surface_tension_correlation));
    for (const double value :
        {options.reference_pressure, options.minimum_absolute_pressure, options.alpha_min, options.alpha_max,
            options.min_radius, options.max_radius, options.surface_tension, options.constant_slip_velocity,
            options.bubble_gravity, options.rise_velocity_tolerance, options.transport_solver_tolerance,
            options.micro_dissolution_frequency, options.large_dissolution_frequency,
            options.micro_conversion_frequency, options.reaction_advance.maximumSubstep})
        number(value);
    integer(options.max_subcycles);
    integer(options.max_rise_velocity_iterations);
    integer(options.reaction_advance.maximumSubsteps);
    integer(options.reaction_advance.maximumRetries);
    integer(options.population_ids.size());
    for (const auto& id : options.population_ids)
        string(id);
    integer(options.free_surface_patches.size());
    for (const auto& id : options.free_surface_patches)
        string(id);
    integer(options.pressure_history_times.size());
    for (const auto value : options.pressure_history_times)
        number(value);
    integer(options.pressure_history_values.size());
    for (const auto value : options.pressure_history_values)
        number(value);
    integer(options.species_properties.size());
    for (const auto& property : options.species_properties)
    {
        integer(property.species);
        number(property.diffusivity);
        number(property.henry_coefficient);
        integer(static_cast<bool>(property.diffusivity_provider));
        integer(static_cast<bool>(property.equilibrium_concentration));
        integer(static_cast<bool>(property.carried_molar_enthalpy));
    }
    integer(static_cast<bool>(options.bouss_reference));
    if (options.bouss_reference)
        integer(Reacting::bouss_configuration_signature(*options.bouss_reference, *options.bouss_sources));
    for (const auto& eos : {options.liquid_thermodynamics, options.gas_thermodynamics})
    {
        if (!eos)
            continue;
        integer(eos->catalog().fingerprint());
        integer(static_cast<std::uint64_t>(eos->kind()));
        integer(static_cast<std::uint64_t>(eos->energy_convention()));
        const auto& bounds = eos->bounds();
        number(bounds.minimum_temperature);
        number(bounds.maximum_temperature);
        number(bounds.minimum_pressure);
        number(bounds.maximum_pressure);
    }
    integer(options.batched_species_transport ? 1ULL : 0ULL);
    integer(static_cast<std::uint64_t>(options.population_advection_scheme));
    return signature;
}
inline Reacting::CellSpeciesState zero_like(const Reacting::CellSpeciesState& state)
{
    auto result = state;
    std::fill(result.amounts.begin(), result.amounts.end(), 0.0);
    for (auto& population : result.dispersedPopulations)
        std::fill(population.amounts.begin(), population.amounts.end(), 0.0);
    return result;
}
} // namespace reacting_species_detail

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::allocate_species_generation(bool configuration_change)
{
    collective_detail::require_uniform_value(*d_mesh, d_species_generation, "Reacting active initialization authority");
    collective_detail::require_uniform_value(
        *d_mesh, d_species_generation_allocator, "Reacting initialization authority allocator");
    collective_detail::require_uniform_value(
        *d_mesh, d_source_configuration_generation, "Reacting source/configuration authority");
    collective_detail::require_uniform_value(*d_mesh, int(configuration_change), "Reacting authority allocation kind");
    collective_detail::collective_local_validation(*d_mesh, "Reacting authority allocation",
        [&]
        {
            reacting_species_detail::require(d_species_generation <= d_species_generation_allocator &&
                    d_species_generation_allocator != std::numeric_limits<std::uint64_t>::max() &&
                    (!configuration_change ||
                        d_source_configuration_generation != std::numeric_limits<std::uint64_t>::max()),
                "Reacting initialization/configuration authority is invalid or exhausted.");
        });
    if (configuration_change)
        ++d_source_configuration_generation;
    d_species_generation = ++d_species_generation_allocator;
}
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::configure_species_fields()
{
    collective_detail::require_uniform_value(
        *d_mesh, static_cast<int>(species_enabled()), "Reacting typed schema presence");
    collective_detail::require_uniform_value(*d_mesh, static_cast<int>(d_options.mode), "Reacting model selection");
    if (species_enabled())
        collective_detail::require_uniform_value(*d_mesh,
            static_cast<unsigned long long>(reacting_species_detail::configuration_signature(d_options)),
            "Reacting species mechanism/property/source control-flow metadata");
    allocate_species_generation(true);
    d_eqmom_shapes.clear();
    // Full configuration discards the prior physical event chain. The private
    // publication nonce allocator intentionally survives this reset.
    d_species_event_receipt = {false, 0, d_species_generation,
        species_enabled() ? d_options.reaction_mechanism->catalog().fingerprint() : 0, 0, 0};
    d_liquid_transport_volume_receipt = {d_species_event_receipt, 0, false};
    register_output_fields(); // Disabling/reconfiguring must not retain old schema field pointers.
    d_species_fields.clear();
    d_additional_population_numbers.clear();
    d_bouss_diagnostics.clear();
    d_population_volume_fractions.clear();
    d_population_slip_fields.clear();
    d_species_source_ledgers.clear();
    d_species_population_ledgers.clear();
    d_species_escape_ledgers.clear();
    d_species_history = {};
    d_bouss_receipts.clear();
    d_active_bouss_wall_heat = nullptr;
    d_population_escape_receipt = {d_species_event_receipt, {}};
    d_species_thermal_source.put_scalar(0.0);
    d_species_material_source.put_scalar(0.0);
    d_species_liquid_mass.put_scalar(0.0);
    d_species_liquid_density.put_scalar(0.0);
    d_state_sync_owned = Teuchos::null;
    d_state_sync_overlap = Teuchos::null;
    d_state_sync_import = Teuchos::null;
    if (!species_enabled())
        return;
    const auto& catalog = d_options.reaction_mechanism->catalog();
    collective_detail::require_uniform_value(
        *d_mesh, static_cast<unsigned long long>(catalog.fingerprint()), "Reacting ordered species schema");
    std::uint64_t populations = 14695981039346656037ULL;
    for (const auto& name : d_options.population_ids)
    {
        for (const unsigned char c : name)
        {
            populations ^= c;
            populations *= 1099511628211ULL;
        }
        populations ^= 0xff;
        populations *= 1099511628211ULL;
    }
    collective_detail::require_uniform_value(
        *d_mesh, static_cast<unsigned long long>(populations), "Reacting ordered population schema");
    for (const auto& species : catalog.species())
    {
        auto& bundle = d_species_fields.emplace_back();
        bundle.id = species.id;
        for (std::size_t phase = 0; phase < 4; ++phase)
        {
            const auto name = "species_" + std::to_string(species.id) + "_phase_" + std::to_string(phase);
            bundle.phases[phase] = std::make_unique<field_type>(d_mesh, 0.0, name);
            d_output_fields.emplace(name, bundle.phases[phase].get());
        }
        for (const auto& population : d_options.population_ids)
        {
            const auto name = "species_" + std::to_string(species.id) + "_population_" + population;
            bundle.populations.push_back(std::make_unique<field_type>(d_mesh, 0.0, name));
            d_output_fields.emplace(name, bundle.populations.back().get());
        }
        bundle.escape = std::make_unique<field_type>(d_mesh, 0.0, "species_escape_" + std::to_string(species.id));
    }
    for (const auto& population : d_options.population_ids)
        if (population != "micro" && population != "large")
            d_additional_population_numbers.push_back(
                std::make_unique<field_type>(d_mesh, 0.0, "population_number_" + population));
    for (const auto& population : d_options.population_ids)
    {
        d_population_volume_fractions.push_back(
            std::make_unique<field_type>(d_mesh, 0.0, "population_alpha_" + population));
        d_population_slip_fields.push_back(std::make_unique<field_type>(d_mesh, 0.0, "population_slip_" + population));
    }
    if (d_options.bouss_reference)
        for (const auto* name : {"bouss_evaporation_moles_rate", "bouss_condensation_moles_rate", "bouss_latent_power",
                 "bouss_sensible_power", "bouss_vapor_volume_source"})
        {
            auto field = std::make_unique<field_type>(d_mesh, 0.0, name);
            d_output_fields.emplace(name, field.get());
            d_bouss_diagnostics.push_back(std::move(field));
        }
    d_output_fields.emplace("species_thermal_source", &d_species_thermal_source);
    d_output_fields.emplace("species_material_volume_source", &d_species_material_source);
    d_initial_state_initialized = false;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto ReactingGasModel<Pack, MeshType>::mutable_species_field(
    Reacting::SpeciesId id, Reacting::SpeciesPhase phase, std::string_view population) -> field_type&
{
    using reacting_species_detail::require;
    require(species_enabled(), "Species fields require an explicit reaction mechanism.");
    const auto index = d_options.reaction_mechanism->catalog().index(id);
    require(static_cast<std::size_t>(phase) < 4, "Invalid species phase.");
    if (population.empty())
        return *d_species_fields.at(index).phases.at(static_cast<std::size_t>(phase));
    require(phase == Reacting::SpeciesPhase::Dispersed, "Named populations require Dispersed phase.");
    const auto found = std::ranges::find(d_options.population_ids, population);
    require(found != d_options.population_ids.end(), "Unknown species population.");
    return *d_species_fields.at(index).populations.at(
        static_cast<std::size_t>(found - d_options.population_ids.begin()));
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto ReactingGasModel<Pack, MeshType>::species_field(
    Reacting::SpeciesId id, Reacting::SpeciesPhase phase, std::string_view population) const -> const field_type&
{
    return const_cast<ReactingGasModel*>(this)->mutable_species_field(id, phase, population);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto ReactingGasModel<Pack, MeshType>::mutable_population_number(std::string_view population) -> field_type&
{
    if (population == "micro")
        return d_micro_number;
    if (population == "large")
        return d_large_number;
    std::size_t extra = 0;
    for (const auto& id : d_options.population_ids)
        if (id != "micro" && id != "large")
        {
            if (id == population)
                return *d_additional_population_numbers.at(extra);
            ++extra;
        }
    throw std::invalid_argument("Unknown population number field.");
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto ReactingGasModel<Pack, MeshType>::population_number_field(std::string_view population) const -> const field_type&
{
    reacting_species_detail::require(
        std::ranges::find(d_options.population_ids, population) != d_options.population_ids.end(),
        "Unknown population number field.");
    return const_cast<ReactingGasModel*>(this)->mutable_population_number(population);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
Reacting::CellSpeciesState ReactingGasModel<Pack, MeshType>::cell_species_state(
    local_ordinal_type cell, double volume) const
{
    using reacting_species_detail::require;
    require(species_enabled() && cell >= 0 && static_cast<std::size_t>(cell) < d_mesh->num_owned_cells() &&
                std::isfinite(volume) && volume > 0.0,
        "Species state conversion requires an owned cell and positive bulk volume.");
    const auto& catalog = d_options.reaction_mechanism->catalog();
    return reacting_species_detail::read_species_state(catalog, d_options.population_ids, volume,
        [&](std::size_t s, std::size_t p)
        { return species_field(catalog.species()[s].id, static_cast<Reacting::SpeciesPhase>(p)).value(cell); },
        [&](std::size_t s, std::size_t p)
        {
            return species_field(catalog.species()[s].id, Reacting::SpeciesPhase::Dispersed,
                d_options.population_ids[p]).value(cell);
        });
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
Reacting::CellSpeciesState ReactingGasModel<Pack, MeshType>::cell_species_state(local_ordinal_type cell) const
{
    return cell_species_state(cell, d_mesh->cell_volume(cell));
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::publish_species_states(
    std::span<const Reacting::CellSpeciesState> states, std::span<const double> volumes)
{
    using detail::binary64::product;
    const auto& catalog = d_options.reaction_mechanism->catalog();
    for (std::size_t owned = 0; owned < states.size(); ++owned)
        for (const auto& species : catalog.species())
        {
            for (std::size_t phase = 0; phase < 4; ++phase)
                mutable_species_field(species.id, static_cast<Reacting::SpeciesPhase>(phase))
                    .owned_write_view()(owned, 0) =
                    product({states[owned].amount(catalog, species.id, static_cast<Reacting::SpeciesPhase>(phase))},
                        volumes[owned]);
            for (const auto& id : d_options.population_ids)
                mutable_species_field(species.id, Reacting::SpeciesPhase::Dispersed, id).owned_write_view()(owned, 0) =
                    product({states[owned].amount(catalog, species.id, Reacting::SpeciesPhase::Dispersed, id)},
                        volumes[owned]);
        }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::initialize_species(
    std::span<const Reacting::CellSpeciesState> states, std::span<const std::vector<double>> numbers)
{
    using reacting_species_detail::require;
    StateSnapshot prior;
    collective_detail::collective_local_validation(*d_mesh, "Reacting species initialization snapshot", [&]
    {
        prior = snapshot();
    });
    try
    {
        std::vector<double> volumes(d_mesh->num_owned_cells());
        collective_detail::collective_local_validation(*d_mesh, "Reacting species initialization",
            [&]
            {
                require(species_enabled() && states.size() == d_mesh->num_owned_cells() &&
                            (numbers.empty() || numbers.size() == states.size()),
                    "Species initialization must match owned cells.");
                const auto& catalog = d_options.reaction_mechanism->catalog();
                d_eqmom_shapes.clear();
                if (d_options.eqmom)
                    d_eqmom_shapes.resize(states.size());
                for (std::size_t owned = 0; owned < states.size(); ++owned)
                {
                    states[owned].validate(catalog);
                    if (d_options.source_schedule == ReactingSourceSchedule::PrescribedCarrierAfterTemperature)
                        for (const auto& species : catalog.species())
                            require(
                                states[owned].amount(catalog, species.id, Reacting::SpeciesPhase::Liquid) == 0.0 &&
                                    states[owned].amount(catalog, species.id, Reacting::SpeciesPhase::Dissolved) == 0.0,
                                "Prescribed-carrier gas references cannot initialize finite solution inventory.");
                    volumes[owned] = d_mesh->cell_volume(static_cast<local_ordinal_type>(owned));
                    require(std::isfinite(volumes[owned]) && volumes[owned] > 0.0 &&
                                states[owned].dispersedPopulations.size() == d_options.population_ids.size(),
                        "Species initialization has invalid volume or population topology.");
                    require(numbers.empty() || numbers[owned].size() == d_options.population_ids.size(),
                        "Population number initialization must match the population schema.");
                    for (std::size_t p = 0; p < d_options.population_ids.size(); ++p)
                    {
                        const auto& population = states[owned].dispersedPopulations[p];
                        const double count = numbers.empty() ? 0.0 : numbers[owned][p];
                        const auto amount = reacting_species_detail::total(population.amounts);
                        require(population.id == d_options.population_ids[p] && std::isfinite(count) && count >= 0.0 &&
                                    ((amount == 0.0 && count == 0.0) || (amount > 0.0 && count > 0.0)),
                            "Initialized bubble number and species inventory must be paired.");
                        if (d_options.eqmom)
                            d_eqmom_shapes[owned] = Reacting::eqmom_initialize_monodisperse(
                                *d_options.eqmom->schema, count, population.amounts);
                    }
                }
            });
        collective_detail::collective_local_validation(
            *d_mesh, "Reacting species field publication", [&] { publish_species_states(states, volumes); });
        for (std::size_t owned = 0; owned < states.size(); ++owned)
            for (std::size_t p = 0; p < d_options.population_ids.size(); ++p)
                mutable_population_number(d_options.population_ids[p]).owned_write_view()(owned, 0) =
                    numbers.empty() ? 0.0 : numbers[owned][p] / volumes[owned];
        d_species_source_ledgers.clear();
        d_species_population_ledgers.clear();
        d_species_escape_ledgers.clear();
        d_initial_state_initialized = true;
        d_history_initialized = false;
        publish_species_history(states, {}, true);
        sync_all_fields();
        allocate_species_generation(false);
        d_species_event_receipt = {
            false, 0, d_species_generation, d_options.reaction_mechanism->catalog().fingerprint(), 0, 0};
        d_population_escape_receipt = {d_species_event_receipt, {}};
        d_liquid_transport_volume_receipt = {d_species_event_receipt, 0, false};
    }
    catch (...)
    {
        restore_for_initialization_rollback(prior);
        throw;
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::append_species_fields(std::vector<field_type*>& fields)
{
    for (const auto& field : d_bouss_diagnostics)
        fields.push_back(field.get());
    fields.push_back(&d_species_thermal_source);
    fields.push_back(&d_species_material_source);
    fields.push_back(&d_species_liquid_mass);
    fields.push_back(&d_species_liquid_density);
    for (auto& species : d_species_fields)
    {
        for (auto& phase : species.phases)
            fields.push_back(phase.get());
        for (auto& population : species.populations)
            fields.push_back(population.get());
        fields.push_back(species.escape.get());
    }
    for (auto& number : d_additional_population_numbers)
        fields.push_back(number.get());
    for (auto& alpha : d_population_volume_fractions)
        fields.push_back(alpha.get());
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::append_species_fields(std::vector<const field_type*>& fields) const
{
    for (const auto& field : d_bouss_diagnostics)
        fields.push_back(field.get());
    fields.push_back(&d_species_thermal_source);
    fields.push_back(&d_species_material_source);
    fields.push_back(&d_species_liquid_mass);
    fields.push_back(&d_species_liquid_density);
    for (const auto& species : d_species_fields)
    {
        for (const auto& phase : species.phases)
            fields.push_back(phase.get());
        for (const auto& population : species.populations)
            fields.push_back(population.get());
        fields.push_back(species.escape.get());
    }
    for (const auto& number : d_additional_population_numbers)
        fields.push_back(number.get());
    for (const auto& alpha : d_population_volume_fractions)
        fields.push_back(alpha.get());
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
std::vector<BubbleGasPhysics::PopulationNumberState> ReactingGasModel<Pack, MeshType>::cell_population_numbers(
    local_ordinal_type cell, double volume) const
{
    std::vector<BubbleGasPhysics::PopulationNumberState> result;
    for (const auto& population : d_options.population_ids)
        result.push_back(
            {population, detail::binary64::product({population_number_field(population).value(cell), volume})});
    return result;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
Reacting::ReactionEnvironment ReactingGasModel<Pack, MeshType>::species_environment(
    local_ordinal_type cell, double time, double temperature, double volume) const
{
    // This field adapter reports physical EOS solution volume on a prescribed carrier mesh.
    // Local material occupancy is closed only by the separate native low-Mach flow owner.
    using reacting_species_detail::require;
    require(cell >= 0 && static_cast<std::size_t>(cell) < d_mesh->num_owned_cells(),
        "A source location requires an actual owned cell.");
    Reacting::ReactionEnvironment result{
        time, temperature, d_absolute_pressure.value(cell), d_alpha_l.value(cell) * volume, volume,
        Reacting::ReactionVolumeClosure::ReferenceControlVolume};
    const auto geometryCell = [&]
    {
        if constexpr (requires { d_mesh->cell_geometry_global_id(cell); })
            return d_mesh->cell_geometry_global_id(cell);
        else
            return d_mesh->cell_global_id(cell); // Legacy Mesh retains its original physical global identities.
    }();
    require(std::in_range<std::uint64_t>(geometryCell), "Canonical source cell identity is not representable.");
    Reacting::ReactionLocation location;
    location.geometryCellId = static_cast<std::uint64_t>(geometryCell);
    if constexpr (requires { d_mesh->geometry_epoch(); })
        location.geometryEpoch = d_mesh->geometry_epoch();
    const auto center = d_mesh->cell_centroid(cell);
    location.centroid = {center.x, center.y, center.z};
    location.ownedCell = static_cast<std::size_t>(cell);
    result.location = location;
    return result;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
std::vector<BubbleGasPhysics::PopulationCondition> ReactingGasModel<Pack, MeshType>::population_conditions(
    const Reacting::CellSpeciesState& state, const std::vector<BubbleGasPhysics::PopulationNumberState>& numbers,
    const Reacting::ReactionEnvironment& environment, std::span<const Reacting::EqmomCompactShapeState> eqmom_shapes) const
{
    using reacting_species_detail::require;
    std::vector<BubbleGasPhysics::PopulationCondition> result;
    const auto& catalog = d_options.reaction_mechanism->catalog();
    const double sigma = gas_liquid_properties::supplied_surface_tension(d_options.surface_tension_mode,
        d_options.surface_tension, d_options.surface_tension_correlation, environment.temperature);
    require(std::isfinite(sigma) && sigma >= 0.0, "Supplied surface tension must be finite and nonnegative.");
    for (std::size_t p = 0; p < numbers.size(); ++p)
    {
        const auto& amounts = state.dispersedPopulations.at(p).amounts;
        BubbleGasPhysics::PopulationCondition condition{numbers[p].population, numbers[p].number};
        if (reacting_species_detail::total(amounts) > 0.0)
        {
            if (d_options.eqmom)
            {
                const auto fractions = reacting_species_detail::composition(amounts);
                const double mass = reacting_species_detail::mass(catalog, amounts);
                double volume = 0.0;
                if (sigma > 0.0)
                {
                    require(eqmom_shapes.size() == numbers.size(), "EQMOM geometry requires its current family shape.");
                    const auto& schema = *d_options.eqmom->schema;
                    const auto expanded = Reacting::eqmom_unpack_moments(schema, condition.number, amounts,
                        eqmom_shapes[p]);
                    const auto rule = Reacting::build_eqmom_quadrature(
                        schema, expanded, Reacting::invert_eqmom_moments(schema, expanded));
                    detail::CompensatedSum<double> volumes;
                    Reacting::bouss_eqmom_detail::visit_capillary_samples(rule, *d_options.gas_thermodynamics,
                        fractions, environment.temperature, environment.absolutePressure, sigma,
                        [&](const auto& sample, const auto& bubble)
                        { detail::binary64::append_product(volumes, sample.weight, bubble.volume_m3); });
                    volume = volumes.value();
                    condition.properties.density = mass / volume;
                }
                else
                {
                    condition.properties = d_options.gas_thermodynamics->evaluate(
                        environment.temperature, environment.absolutePressure, fractions);
                    volume = mass / condition.properties.density;
                }
                condition.radius = std::cbrt(3 * volume / (4 * std::numbers::pi * condition.number));
                require(std::isfinite(condition.radius) && condition.radius > 0., "EQMOM mean bubble radius is invalid.");
            }
            else if (d_options.bouss_reference)
            {
                const double volume =
                    reacting_species_detail::reference_gas_volume(*d_options.bouss_reference, amounts);
                condition.properties.density = reacting_species_detail::mass(catalog, amounts) / volume;
                if (condition.number > 0)
                {
                    condition.radius = std::cbrt(3 * volume / (4 * std::numbers::pi * condition.number));
                    require(std::isfinite(condition.radius) && condition.radius >= d_options.min_radius &&
                                condition.radius <= d_options.max_radius,
                        "Bouss representative radius is outside supplied bounds.");
                }
            }
            else if (condition.number > 0.0)
            {
                const auto bubble = Reacting::solve_bubble_radius(*d_options.gas_thermodynamics, amounts,
                    environment.temperature, environment.absolutePressure, sigma, condition.number,
                    d_options.min_radius, d_options.max_radius);
                condition.radius = bubble.radius;
                condition.properties = bubble.properties;
            }
            else
                condition.properties = d_options.gas_thermodynamics->evaluate(environment.temperature,
                    environment.absolutePressure, reacting_species_detail::composition(amounts));
        }
        result.push_back(std::move(condition));
    }
    return result;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::reconstruct_species_derived(
    const field_type& temperature, std::span<const real_t> volumes)
{
    using reacting_species_detail::require;
    collective_detail::collective_local_validation(*d_mesh, "Reacting full mixture reconstruction",
        [&]
        {
            const auto& catalog = d_options.reaction_mechanism->catalog();
            const auto owned_cells = d_mesh->num_owned_cells();
            // Only species and counts are immutable here. Temperature can alias
            // d_previous_temperature, and species_environment also reads d_alpha_l.
            const reacting_species_detail::OwnedSpeciesReadView species_view(*this, owned_cells);
            const reacting_species_detail::OwnedPopulationNumberReadView number_view(*this, owned_cells);
            for (std::size_t owned = 0; owned < owned_cells; ++owned)
            {
                const auto cell = static_cast<local_ordinal_type>(owned);
                const double volume = volumes.empty() ? d_mesh->cell_volume(cell) : volumes[owned];
                const auto state = species_view.state(owned, volume);
                const auto numbers = number_view.numbers(owned, volume);
                const auto environment = species_environment(cell, 0.0, temperature.value(cell), volume);
                const auto shapes = d_options.eqmom ? std::span(&d_eqmom_shapes.at(owned), 1)
                                                     : std::span<const Reacting::EqmomCompactShapeState>{};
                const auto populations = population_conditions(state, numbers, environment, shapes);
                std::vector<double> liquid(catalog.species().size()), dissolved(catalog.species().size()),
                    resolved(catalog.species().size());
                for (std::size_t i = 0; i < catalog.species().size(); ++i)
                {
                    const auto id = catalog.species()[i].id;
                    dissolved[i] = state.amount(catalog, id, Reacting::SpeciesPhase::Dissolved);
                    liquid[i] = state.amount(catalog, id, Reacting::SpeciesPhase::Liquid) + dissolved[i];
                    resolved[i] = state.amount(catalog, id, Reacting::SpeciesPhase::Resolved);
                    if (d_options.source_schedule == ReactingSourceSchedule::PrescribedCarrierAfterTemperature)
                        require(liquid[i] == 0.0,
                            "Prescribed-carrier gas references cannot own finite Liquid or Dissolved inventory.");
                    require(state.amount(catalog, id, Reacting::SpeciesPhase::Dispersed) == 0.0,
                        "Bubble fields require named population ownership for every dispersed species.");
                }
                double liquidVolume = 0.0, resolvedVolume = 0.0, gasVolume = 0.0, microMoles = 0.0, largeMoles = 0.0;
                if (reacting_species_detail::total(liquid) > 0.0)
                    liquidVolume = reacting_species_detail::mass(catalog, liquid) /
                                   reacting_species_detail::liquid_density(
                                       d_options, environment.temperature, environment.absolutePressure, liquid);
                if (reacting_species_detail::total(resolved) > 0.0)
                    resolvedVolume = reacting_species_detail::gas_volume(
                        d_options, catalog, environment.temperature, environment.absolutePressure, resolved);
                d_alpha_g_micro.owned_write_view()(owned, 0) = 0.0;
                d_alpha_g_large.owned_write_view()(owned, 0) = 0.0;
                for (std::size_t p = 0; p < populations.size(); ++p)
                {
                    const auto amount = reacting_species_detail::total(state.dispersedPopulations[p].amounts);
                    require((amount == 0.0 && populations[p].number == 0.0) ||
                                (amount > 0.0 && populations[p].number > 0.0),
                        "Bubble species amounts and number are inconsistent.");
                    const auto occupiedVolume =
                        amount > 0.0 ? reacting_species_detail::mass(catalog, state.dispersedPopulations[p].amounts) /
                                           populations[p].properties.density
                                     : 0.0;
                    d_population_volume_fractions[p]->owned_write_view()(owned, 0) = occupiedVolume / volume;
                    gasVolume += occupiedVolume;
                    if (populations[p].id == "micro")
                    {
                        microMoles = amount;
                        d_micro_radius.owned_write_view()(owned, 0) = populations[p].radius;
                        d_alpha_g_micro.owned_write_view()(owned, 0) = occupiedVolume / volume;
                    }
                    if (populations[p].id == "large")
                    {
                        largeMoles = amount;
                        d_large_radius.owned_write_view()(owned, 0) = populations[p].radius;
                        d_alpha_g_large.owned_write_view()(owned, 0) = occupiedVolume / volume;
                    }
                }
                const double gasFraction = (gasVolume + resolvedVolume) / volume;
                require(std::isfinite(gasFraction) && gasFraction >= 0.0 && gasFraction <= d_options.alpha_max,
                    "Mixture gas occupancy exceeds the declared phase capacity; reduce/recompute the physical trial.");
                require(std::isfinite(liquidVolume) && liquidVolume >= 0.0, "Mixture liquid volume is invalid.");
                const double liquidMass = reacting_species_detail::mass(catalog, liquid);
                d_species_liquid_mass.owned_write_view()(owned, 0) = liquidMass / volume;
                d_species_liquid_density.owned_write_view()(owned, 0) =
                    liquidVolume > 0.0 ? liquidMass / liquidVolume : 0.0;
                d_alpha_l.owned_write_view()(owned, 0) = liquidVolume / volume;
                d_alpha_g.owned_write_view()(owned, 0) = gasFraction;
                d_alpha_g_raw.owned_write_view()(owned, 0) = gasVolume / volume;
                d_alpha_g_excess.owned_write_view()(owned, 0) = 0.0;
                d_micro_moles.owned_write_view()(owned, 0) = microMoles / volume;
                d_large_moles.owned_write_view()(owned, 0) = largeMoles / volume;
                d_previous_temperature.owned_write_view()(owned, 0) = environment.temperature;
                d_previous_alpha_g.owned_write_view()(owned, 0) = gasFraction;
            }
        });
    d_alpha_l.sync_ghosts();
    d_alpha_g.sync_ghosts();
    d_micro_radius.sync_ghosts();
    d_large_radius.sync_ghosts();
    for (auto& alpha : d_population_volume_fractions)
        alpha->sync_ghosts();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto ReactingGasModel<Pack, MeshType>::global_species_moles(Reacting::SpeciesId id) const -> scalar_type
{
    scalar_type total = 0;
    for (std::size_t p = 0; p < 4; ++p)
        total += global_integral(species_field(id, static_cast<Reacting::SpeciesPhase>(p)));
    for (const auto& population : d_options.population_ids)
        total += global_integral(species_field(id, Reacting::SpeciesPhase::Dispersed, population));
    return total;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
double ReactingGasModel<Pack, MeshType>::population_slip_speed(const BubbleGasPhysics::PopulationCondition& condition,
    const Reacting::ReactionEnvironment& environment, double liquid_density, double liquid_viscosity) const
{
    if (condition.number == 0.0)
        return 0.0;
    if (d_options.rise_velocity_mode == BubbleRiseVelocityMode::ConstantSlip)
        return d_options.constant_slip_velocity;
    if (d_options.rise_velocity_mode == BubbleRiseVelocityMode::Celata2007)
    {
        const double sigma = gas_liquid_properties::supplied_surface_tension(d_options.surface_tension_mode,
            d_options.surface_tension, d_options.surface_tension_correlation, environment.temperature);
        const auto result = BubbleGasPhysics::celata2007_bubble_rise_velocity(condition.radius, liquid_density,
            condition.properties.density, liquid_viscosity, sigma, d_options.bubble_gravity,
            d_options.max_rise_velocity_iterations, d_options.rise_velocity_tolerance);
        reacting_species_detail::require(result.converged, "Mixture bubble terminal velocity did not converge.");
        return result.velocity;
    }
    return 0.0;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
BubbleGasPhysics::MultispeciesPopulationPacket ReactingGasModel<Pack, MeshType>::population_packet(
    const Reacting::ReactionContext& chemistry, const std::vector<BubbleGasPhysics::PopulationCondition>& populations,
    double duration, double liquid_density, double liquid_viscosity) const
{
    using P = Reacting::SpeciesPhase;
    using reacting_species_detail::require;
    if (d_options.bouss_reference && d_options.bouss_sources->populationProcess)
    {
        std::vector<Reacting::BoussPopulationCondition> reference;
        for (std::size_t p = 0; p < populations.size(); ++p)
        {
            const auto volume = reacting_species_detail::reference_gas_volume(
                *d_options.bouss_reference, chemistry.state.dispersedPopulations[p].amounts);
            reference.push_back({populations[p].id, populations[p].number, populations[p].radius, volume,
                populations[p].properties.density});
        }
        return d_options.bouss_sources->populationProcess({chemistry, reference}, duration);
    }
    if (d_options.population_process)
        return d_options.population_process({chemistry, populations}, duration);
    BubbleGasPhysics::MultispeciesPopulationPacket packet;
    for (std::size_t p = 0; p < populations.size(); ++p)
    {
        const auto& population = populations[p];
        const auto& amounts = chemistry.state.dispersedPopulations[p].amounts;
        const bool occupied = std::ranges::any_of(amounts, [](double moles) { return moles > 0; });
        require((occupied && population.number > 0) || (!occupied && population.number == 0),
            "The default population process needs paired predecessor gas/count; upstream chemistry requires an "
            "explicit number owner.");
        if (!occupied)
            continue;
        const double frequency = population.id == "micro"   ? d_options.micro_dissolution_frequency
                                 : population.id == "large" ? d_options.large_dissolution_frequency
                                                            : 0.0;
        const double fraction = -std::expm1(-frequency * duration);
        const double conversion =
            population.id == "micro"
                ? std::exp(-frequency * duration) * -std::expm1(-d_options.micro_conversion_frequency * duration)
                : 0.0;
        if (fraction > 0.0 || conversion > 0.0)
        {
            double convertedNumber = population.number * conversion;
            if (population.number * fraction > 0)
                packet.numberEvents.push_back({population.id, 0.0, population.number * fraction});
            if (convertedNumber > 0)
                packet.numberEvents.push_back({population.id, 0.0, convertedNumber});
            if (conversion > 0.0)
                packet.numberEvents.push_back({"large", convertedNumber, 0.0});
            for (std::size_t s = 0; s < amounts.size(); ++s)
            {
                if (amounts[s] * fraction > 0.0)
                    packet.transfers.push_back({chemistry.catalog.species()[s].id, P::Dispersed, P::Dissolved,
                        population.id, {}, amounts[s] * fraction});
                if (amounts[s] * conversion > 0.0)
                    packet.transfers.push_back({chemistry.catalog.species()[s].id, P::Dispersed, P::Dispersed,
                        population.id, "large", amounts[s] * conversion});
            }
        }
        if (d_options.bouss_reference || population.number == 0.0 || population.radius == 0.0 ||
            chemistry.environment.liquidVolume == 0.0)
            continue;
        std::vector<double> liquid(chemistry.catalog.species().size());
        for (std::size_t s = 0; s < liquid.size(); ++s)
            liquid[s] = chemistry.state.amount(chemistry.catalog, chemistry.catalog.species()[s].id, P::Liquid) +
                        chemistry.state.amount(chemistry.catalog, chemistry.catalog.species()[s].id, P::Dissolved);
        require(reacting_species_detail::total(liquid) > 0.0,
            "Interfacial transfer requires a populated physical liquid phase.");
        const auto liquidPoint = d_options.liquid_thermodynamics->evaluate(chemistry.environment.temperature,
            chemistry.environment.absolutePressure, reacting_species_detail::composition(liquid));
        for (const auto& property : d_options.species_properties)
        {
            if (property.henry_coefficient == 0.0 && !property.equilibrium_concentration)
                continue;
            const double diffusivity =
                property.diffusivity_provider ? property.diffusivity_provider(chemistry) : property.diffusivity;
            require(std::isfinite(diffusivity) && diffusivity >= 0.0, "Species transfer diffusivity is invalid.");
            if (diffusivity == 0.0)
                continue;
            const auto s = chemistry.catalog.index(property.species);
            require(property.equilibrium_concentration || population.properties.fugacities.size() == liquid.size(),
                "Henry-law transfer requires full mixture fugacities or a supplied equilibrium closure.");
            const double equilibrium = property.equilibrium_concentration
                                           ? property.equilibrium_concentration(chemistry, population.properties)
                                           : gas_liquid_properties::henry_equilibrium_concentration(
                                                 property.henry_coefficient, population.properties.fugacities[s]);
            require(std::isfinite(equilibrium) && equilibrium >= 0.0, "Supplied equilibrium concentration is invalid.");
            const auto law = BubbleGasPhysics::bubble_mass_transfer(d_options.mass_transfer_mode, diffusivity,
                population.radius, liquidPoint.density, liquidPoint.dynamic_viscosity,
                population_slip_speed(population, chemistry.environment, liquid_density, liquid_viscosity));
            const double concentration = chemistry.state.amount(chemistry.catalog, property.species, P::Dissolved) /
                                         chemistry.environment.liquidVolume;
            const double amount = duration * law.coefficient * 4 * std::numbers::pi * population.radius *
                                  population.radius * population.number * (concentration - equilibrium);
            require(std::isfinite(amount), "Species interface transfer amount overflowed.");
            if (amount > 0.0)
                packet.transfers.push_back({property.species, P::Dissolved, P::Dispersed, {}, population.id, amount});
            else if (amount < 0.0)
                packet.transfers.push_back({property.species, P::Dispersed, P::Dissolved, population.id, {}, -amount});
        }
    }
    // Only this declared built-in operator may own a complete dissolution
    // death. User callbacks returned above; chemistry-empty bins never qualify.
    // Replay each original transfer/count event, not a rounded net ledger.
    for (std::size_t p = 0; p < populations.size(); ++p)
    {
        const auto& population = populations[p];
        const auto& original = chemistry.state.dispersedPopulations[p].amounts;
        const bool initiallyOccupied = std::ranges::any_of(original, [](double moles) { return moles > 0; });
        if (!initiallyOccupied)
            continue;
        std::vector<detail::CompensatedSum<double>> endpoint(original.size());
        for (std::size_t species = 0; species < original.size(); ++species)
            endpoint[species] += original[species];
        for (const auto& event : packet.transfers)
        {
            const auto species = chemistry.catalog.index(event.species);
            if (event.donor == P::Dispersed && event.donorPopulation == population.id)
                endpoint[species] += -event.moles;
            if (event.receiver == P::Dispersed && event.receiverPopulation == population.id)
                endpoint[species] += event.moles;
        }
        const bool completelyDissolved =
            std::ranges::all_of(endpoint, [](const auto& moles) { return moles.value() == 0; });
        if (!completelyDissolved)
            continue;
        detail::CompensatedSum<double> remaining;
        remaining += population.number;
        for (const auto& event : packet.numberEvents)
            if (event.population == population.id)
            {
                remaining += event.births;
                remaining += -event.deaths;
            }
        const auto death = remaining.value();
        remaining += -death;
        require(std::isfinite(death) && death >= 0 && remaining.value() == 0,
            "Declared complete dissolution needs a representable explicit remaining-count death.");
        if (death > 0)
            packet.numberEvents.push_back({population.id, 0, death});
    }
    return packet;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::advance_species_fields(scalar_type time, scalar_type dt,
    const field_type& temperature, const field_type& gauge_pressure, const velocity_field_type& velocity,
    const face_flux_field_type& liquid_flux, const material_type& material, const FVM::ALEControlVolumeState* ale,
    Dimension axis, const std::vector<Reacting::BoussWallHeatBudget>* wall_heat)
{
    collective_detail::collective_local_validation(*d_mesh, "Bouss fixed carrier support",
        [&]
        {
            reacting_species_detail::require(!d_options.bouss_reference || ale == nullptr,
                "Coordinated Bouss reference-volume source does not qualify ALE transport.");
            if (d_options.bouss_reference && d_options.bouss_sources->vapor &&
                !d_options.bouss_sources->vapor->walls.empty())
            {
                reacting_species_detail::require(wall_heat && wall_heat->size() == d_mesh->num_owned_cells(),
                    "Wall-enabled finite vapor requires certified heat packets, including empty owners.");
                for (const auto& packet : *wall_heat)
                    reacting_species_detail::require(
                        packet.producer && packet.geometryEpoch == mesh_geometry_epoch(*d_mesh) &&
                            packet.configurationSignature ==
                                Reacting::bouss_configuration_signature(
                                    *d_options.bouss_reference, *d_options.bouss_sources) &&
                            packet.intervalEnd == time && packet.duration == dt,
                        "Stale or foreign finite wall-heat owner/geometry/interval packet.");
            }
        });

    using reacting_species_detail::narrow;
    using reacting_species_detail::require;
    using P = Reacting::SpeciesPhase;
    const auto backup = snapshot();
    try
    {
        using Execution = decltype(acquire_mesh_execution(*d_mesh));
        std::unique_ptr<Execution> execution;
        collective_detail::collective_local_validation(*d_mesh, "Reacting species geometry execution",
            [&] { execution.reset(new Execution(acquire_mesh_execution(*d_mesh))); });
        collective_detail::collective_local_validation(*d_mesh, "Reacting species advance inputs",
            [&]
            {
                require(d_initial_state_initialized && std::isfinite(time) && std::isfinite(dt) && dt > 0.0,
                    "General reacting fields need initialized species and a finite positive interval.");
                require(&temperature.mesh() == d_mesh.get() && &gauge_pressure.mesh() == d_mesh.get() &&
                            &velocity.mesh() == d_mesh.get() && &liquid_flux.mesh() == d_mesh.get(),
                    "Reacting input field mesh mismatch.");
                if (d_options.bouss_reference)
                    for (const auto face : liquid_flux.owned_face_ids())
                        require(!d_mesh->is_boundary_face(face) || liquid_flux.value(face) == 0,
                            "Coordinated Bouss finite material sources require closed zero-carrier-flux boundaries.");

                require(d_options.bubble_transport == BubbleTransportMode::General,
                    "General multispecies transport requires the owner-oriented general carrier/slip flux.");
                require(d_options.source_schedule != ReactingSourceSchedule::PrescribedCarrierAfterTemperature || !ale,
                    "Prescribed-carrier gas references reject ALE storage.");
                if (ale)
                    ale->validate(*d_mesh, dt);
                require(!d_options.eqmom || (ale && d_eqmom_transport),
                    "Boussinesq EQMOM requires a coupled planar ALE trial.");
            });
        d_last_statistics = {};
        d_species_thermal_source.put_scalar(0.0);
        d_species_material_source.put_scalar(0.0);
        d_species_liquid_mass.put_scalar(0.0);
        d_species_liquid_density.put_scalar(0.0);
        reconstruct_absolute_pressure(time, gauge_pressure);
        collective_detail::collective_local_validation(*d_mesh, "Reacting absolute mixture pressure",
            [&]
            {
                require(d_last_statistics.pressure_floor_cells == 0,
                    "General mixture pressure cannot be clipped to a floor; recompute the physical trial.");
                for (std::size_t i = 0; i < d_mesh->num_owned_cells(); ++i)
                    require(std::isfinite(d_absolute_pressure.value(static_cast<local_ordinal_type>(i))) &&
                                d_absolute_pressure.value(static_cast<local_ordinal_type>(i)) >=
                                    d_options.minimum_absolute_pressure,
                        "General mixture absolute pressure is invalid.");
            });
        const auto oldVolumes = ale ? ale->old_cell_volumes() : std::span<const real_t>{};
        reconstruct_species_derived(temperature, oldVolumes);
        const auto& catalog = d_options.reaction_mechanism->catalog();
        std::vector<double> volumes;
        std::vector<Reacting::CellSpeciesState> before;
        std::vector<std::vector<BubbleGasPhysics::PopulationNumberState>> beforeNumbers;
        collective_detail::collective_local_validation(*d_mesh, "Reacting accepted transport predecessor",
            [&]
            {
                volumes.resize(d_mesh->num_owned_cells());
                before.reserve(volumes.size());
                beforeNumbers.reserve(volumes.size());
                const reacting_species_detail::OwnedSpeciesReadView species_view(*this, volumes.size());
                const reacting_species_detail::OwnedPopulationNumberReadView number_view(*this, volumes.size());
                for (std::size_t owned = 0; owned < volumes.size(); ++owned)
                {
                    const auto cell = static_cast<local_ordinal_type>(owned);
                    volumes[owned] = ale ? ale->new_cell_volumes()[owned] : d_mesh->cell_volume(cell);
                    const double oldVolume = ale ? oldVolumes[owned] : volumes[owned];
                    before.push_back(species_view.state(owned, oldVolume));
                    beforeNumbers.push_back(number_view.numbers(owned, oldVolume));
                }
            });
        if (!d_transport_workspace)
            d_transport_workspace = std::make_unique<TransportWorkspace>(d_mesh);
        auto& workspace = *d_transport_workspace;
        workspace.operator_ready.fill(false);
        d_species_escape_ledgers.resize(volumes.size());
        for (std::size_t owned = 0; owned < volumes.size(); ++owned)
        {
            d_species_escape_ledgers[owned] = {};
            d_species_escape_ledgers[owned].externalChange = reacting_species_detail::zero_like(before[owned]);
            d_species_escape_ledgers[owned].chemicalChange = reacting_species_detail::zero_like(before[owned]);
        }
        std::vector<detail::CompensatedSum<double>> escapedEnergy(volumes.size()), escapedMass(volumes.size());
        const auto property_for = [&](Reacting::SpeciesId id) -> const ReactingSpeciesProperties*
        {
            for (const auto& property : d_options.species_properties)
                if (property.species == id)
                    return &property;
            return nullptr;
        };
        const auto record_escape =
            [&](Reacting::SpeciesId id, P phase, std::string_view population, const field_type& rates)
        {
            collective_detail::collective_local_validation(*d_mesh, "Reacting species boundary budgets",
                [&]
                {
                    const auto* property = property_for(id);
                    const auto rates_view = rates.owned_read_view();
                    const auto velocity_view = velocity.owned_read_view();
                    for (std::size_t owned = 0; owned < volumes.size(); ++owned)
                    {
                        const double amount = detail::binary64::product({rates_view(owned, 0), volumes[owned], dt});
                        if (amount == 0.0)
                            continue;
                        require(property && property->carried_molar_enthalpy,
                            "An escaping chemical species requires its supplied carried molar enthalpy closure.");
                        require(std::isfinite(amount) && amount > 0.0, "Escaping species amount is invalid.");
                        auto& ledger = d_species_escape_ledgers[owned];
                        const double mass =
                            detail::binary64::product({amount, catalog.species()[catalog.index(id)].molarMass});
                        Reacting::ExternalSpeciesTransfer event{"physical boundary", id, phase, -amount, -mass, 0.0,
                            {-mass * velocity_view(owned, 0), -mass * velocity_view(owned, 1),
                                -mass * velocity_view(owned, 2)},
                            std::string(population)};
                        ledger.externalTransfers.push_back(event);
                        escapedMass[owned] += event.mass;
                        // A given species/compartment is transported once, so no endpoint subtraction is needed.
                        if (population.empty())
                            ledger.externalChange.amounts[static_cast<std::size_t>(phase) * catalog.species().size() +
                                                          catalog.index(id)] = -amount;
                        else
                        {
                            const auto found = std::ranges::find(d_options.population_ids, population);
                            ledger.externalChange.dispersedPopulations[found - d_options.population_ids.begin()]
                                .amounts[catalog.index(id)] = -amount;
                        }
                    }
                });
        };
        std::vector<std::vector<detail::CompensatedSum<double>>> liquid_molar_packets;
        std::unique_ptr<face_flux_field_type> liquid_packet_scratch;
        collective_detail::collective_local_validation(*d_mesh, "Liquid canonical packet workspace",
            [&]
            {
                liquid_molar_packets.resize(catalog.species().size());
                for (auto& species : liquid_molar_packets)
                    species.resize(liquid_flux.owned_face_ids().size());
                liquid_packet_scratch = std::make_unique<face_flux_field_type>(d_mesh, "liquid_species_molar_packet");
            });
        face_flux_field_type* active_liquid_packet = nullptr;
        Reacting::PopulationNumberEscapeReceipt number_escape;
        std::vector<double> local_number_escape, global_number_escape;
        if (d_options.batched_species_transport)
        {
            for (auto& species : d_species_fields)
            {
                const auto* property = property_for(species.id);
                collective_detail::collective_local_validation(*d_mesh, "Reacting species diffusivity",
                    [&]
                    {
                        for (std::size_t owned = 0; owned < volumes.size(); ++owned)
                        {
                            const auto cell = static_cast<local_ordinal_type>(owned);
                            const auto state = before[owned];
                            const auto environment = species_environment(
                                cell, time - dt, temperature.value(cell), ale ? oldVolumes[owned] : volumes[owned]);
                            const Reacting::ReactionContext context{catalog, state, environment};
                            const double value =
                                property ? (property->diffusivity_provider ? property->diffusivity_provider(context)
                                                                           : property->diffusivity)
                                         : 0.0;
                            require(std::isfinite(value) && value >= 0.0, "Supplied species diffusivity is invalid.");
                            d_species_diffusivity.owned_write_view()(owned, 0) = value;
                        }
                    });
            }
        }
        collective_detail::collective_local_validation(*d_mesh, "Population number escape allocation",
            [&]
            {
                require(d_options.population_ids.size() <= std::size_t(std::numeric_limits<int>::max()),
                    "Population escape schema exceeds MPI count range.");
                local_number_escape.resize(d_options.population_ids.size());
                global_number_escape.resize(d_options.population_ids.size());
                number_escape.events.resize(d_options.population_ids.size());
            });
        // Build every population's drift from the same frozen transport predecessor.
        // Reconstructing all conditions inside a per-population loop repeats EOS/radius work quadratically.
        const bool eqmom = static_cast<bool>(d_options.eqmom);
        if (!eqmom)
            collective_detail::collective_local_validation(*d_mesh, "Reacting mixture population slip",
            [&]
            {
                for (std::size_t owned = 0; owned < volumes.size(); ++owned)
                {
                    const auto cell = static_cast<local_ordinal_type>(owned);
                    const auto environment = species_environment(
                        cell, time - dt, temperature.value(cell), ale ? oldVolumes[owned] : volumes[owned]);
                    const auto conditions = population_conditions(before[owned], beforeNumbers[owned], environment);
                    for (std::size_t p = 0; p < conditions.size(); ++p)
                        d_population_slip_fields[p]->owned_write_view()(owned, 0) = population_slip_speed(conditions[p],
                            environment, material.density.value(cell), material.dynamic_viscosity.value(cell));
                }
            });

        const bool explicit_populations =
            (d_options.population_advection_scheme == PopulationAdvectionScheme::ExplicitSspRk2Mc);
        const auto record_number_escape = [&](std::size_t p, const field_type& escape_field)
        {
            collective_detail::collective_local_validation(*d_mesh, "Population number boundary packet",
                [&]
                {
                    detail::CompensatedSum<double> escaped;
                    const auto rates = escape_field.owned_read_view();
                    for (std::size_t owned = 0; owned < volumes.size(); ++owned)
                    {
                        const double rate = rates(owned, 0);
                        require(
                            std::isfinite(rate) && rate >= 0, "Population escape rate must be finite/nonnegative.");
                        escaped.append(detail::binary64::product_terms({rate, volumes[owned], dt}));
                    }
                    local_number_escape[p] = narrow(escaped.value());
                    require(local_number_escape[p] >= 0, "Population escaped number must be nonnegative.");
                });
        };
        if (!eqmom && (d_options.batched_species_transport || explicit_populations))
        {
            if (workspace.population_fluxes.size() < d_options.population_ids.size())
            {
                const std::size_t prev = workspace.population_fluxes.size();
                workspace.population_fluxes.resize(d_options.population_ids.size());
                for (std::size_t p = prev; p < d_options.population_ids.size(); ++p)
                {
                    workspace.population_fluxes[p] = std::make_unique<face_flux_field_type>(
                        d_mesh, 0.0, "reacting_population_flux_" + d_options.population_ids[p]);
                }
            }
            for (std::size_t p = 0; p < d_options.population_ids.size(); ++p)
            {
                d_population_slip_fields[p]->sync_ghosts();
                prepare_transport_flux(
                    *workspace.population_fluxes[p], liquid_flux, d_population_slip_fields[p].get(), axis);
            }
        }

        if (d_options.batched_species_transport)
        {
            prepare_transport_flux(workspace.liquid_clamped_flux, liquid_flux, nullptr, axis);

            ++workspace.stage_epoch;
            const std::uint64_t stage_epoch = workspace.stage_epoch;
            const auto mesh_epoch = static_cast<std::uint64_t>(mesh_geometry_epoch(*d_mesh));

            FVM::TransportOperatorKey base_key;
            base_key.mesh_identity = d_mesh.get();
            base_key.geometry_epoch = mesh_epoch;
            base_key.has_ale = (ale != nullptr);
            base_key.ale_old_geometry_epoch = ale ? ale->old_geometry_epoch() : 0;
            base_key.ale_new_geometry_epoch = ale ? ale->new_geometry_epoch() : 0;
            base_key.time_step = dt;
            base_key.discretization = {.time = FVM::ScalarTimeScheme::BackwardEuler,
                .convection = FVM::ScalarConvectionScheme::Upwind};
            base_key.non_orthogonal_treatment = FVM::NonOrthogonalTreatment::Hybrid;
            base_key.coefficient_interpolation = FVM::FaceCoefficientInterpolation::Harmonic;
            base_key.diffusivity = {&workspace.diffusion, 1};

            FVM::TransportAcceptancePolicy policy;
            policy.relative_tolerance = d_transport_linear_options.tolerance;
            policy.absolute_tolerance = d_transport_linear_options.absolute_tolerance;
            policy.rhs_norm_floor = 0.0;
            policy.allow_negative = false;

            const std::size_t num_species = d_species_fields.size();
            const std::size_t num_pops = d_options.population_ids.size();
            std::vector<FVM::PlannedColumnEntry> entries;
            std::vector<BatchedColumnTarget> targets;
            std::vector<const face_flux_field_type*> entry_fluxes;
            entries.reserve(3 * num_species + num_pops * (1 + num_species));
            targets.reserve(entries.capacity());
            entry_fluxes.reserve(entries.capacity());

            const auto add_entry = [&](FVM::TransportColumn column, const FVM::TransportOperatorKey& key,
                                       BatchedColumnTarget target, const face_flux_field_type* flux_ptr)
            {
                column.source_index = targets.size();
                entries.push_back(FVM::PlannedColumnEntry{std::move(column), key});
                targets.push_back(std::move(target));
                entry_fluxes.push_back(flux_ptr);
            };

            const FVM::CarrierId liquid_carrier{FVM::CarrierKind::Liquid, "liquid"};
            FVM::TransportOperatorKey liquid_key = base_key;
            liquid_key.storage_weight = {&d_alpha_l, stage_epoch};
            liquid_key.advection_weight = {&d_alpha_l, stage_epoch};
            liquid_key.advection_flux = {&workspace.liquid_clamped_flux, stage_epoch};

            FVM::TransportOperatorKey dissolved_key = liquid_key;
            const auto& dissolved_flux =
                d_options.solution_transport == ReactingTransportMode::Advective
                    ? workspace.liquid_clamped_flux
                    : workspace.zero_flux;
            dissolved_key.advection_flux =
                d_options.solution_transport == ReactingTransportMode::Advective
                    ? FVM::FieldVersionKey{&workspace.liquid_clamped_flux, stage_epoch}
                    : FVM::FieldVersionKey{&workspace.zero_flux, 1};

            for (auto& species : d_species_fields)
            {
                const auto species_idx = catalog.index(species.id);
                add_entry(
                    FVM::TransportColumn{liquid_carrier, FVM::QuantityKind::SpeciesMoles, species.id,
                        std::string("liquid"), policy, 0},
                    liquid_key,
                    BatchedColumnTarget{.field = species.phases[0].get(),
                        .escape_target = species.escape.get(),
                        .work_lane = 0,
                        .species_index = species_idx,
                        .liquid_weighted = true,
                        .is_population_number = false,
                        .record_escape = true,
                        .escape_phase = P::Liquid,
                        .escape_population = {},
                        .accumulate_liquid_packet = true,
                        .allow_negative = false},
                    &workspace.liquid_clamped_flux);
                add_entry(
                    FVM::TransportColumn{liquid_carrier, FVM::QuantityKind::SpeciesMoles, species.id,
                        std::string("dissolved"), policy, 0},
                    dissolved_key,
                    BatchedColumnTarget{.field = species.phases[1].get(),
                        .escape_target = species.escape.get(),
                        .work_lane = 0,
                        .species_index = species_idx,
                        .liquid_weighted = true,
                        .is_population_number = false,
                        .record_escape = true,
                        .escape_phase = P::Dissolved,
                        .escape_population = {},
                        .accumulate_liquid_packet = true,
                        .allow_negative = false},
                    &dissolved_flux);
            }

            const FVM::CarrierId resolved_carrier{FVM::CarrierKind::BulkGas, "resolved"};
            FVM::TransportOperatorKey resolved_key = base_key;
            resolved_key.storage_weight = {&workspace.unit_weight, 1};
            resolved_key.advection_weight = {&workspace.unit_weight, 1};
            resolved_key.advection_flux = {&workspace.zero_flux, 1};
            for (auto& species : d_species_fields)
            {
                const auto species_idx = catalog.index(species.id);
                add_entry(
                    FVM::TransportColumn{resolved_carrier, FVM::QuantityKind::SpeciesMoles, species.id,
                        std::string("resolved"), policy, 0},
                    resolved_key,
                    BatchedColumnTarget{.field = species.phases[3].get(),
                        .escape_target = species.escape.get(),
                        .work_lane = 4,
                        .species_index = species_idx,
                        .liquid_weighted = false,
                        .is_population_number = false,
                        .record_escape = false,
                        .escape_phase = P::Resolved,
                        .escape_population = {},
                        .accumulate_liquid_packet = false,
                        .allow_negative = false},
                    &workspace.zero_flux);
            }

            if (!eqmom && !explicit_populations)
            {
                for (std::size_t p = 0; p < num_pops; ++p)
                {
                    const auto& id = d_options.population_ids[p];
                    const FVM::CarrierId pop_carrier{FVM::CarrierKind::Population, id};
                    FVM::TransportOperatorKey pop_key = base_key;
                    pop_key.storage_weight = {&workspace.unit_weight, 1};
                    pop_key.advection_weight = {&workspace.unit_weight, 1};
                    pop_key.advection_flux = {workspace.population_fluxes[p].get(), stage_epoch};

                    add_entry(
                        FVM::TransportColumn{pop_carrier, FVM::QuantityKind::PopulationNumber, std::nullopt,
                            std::string("number"), policy, 0},
                        pop_key,
                        BatchedColumnTarget{.field = &mutable_population_number(id),
                            .escape_target = &d_escape_number_rate,
                            .work_lane = 1,
                            .species_index = p,
                            .liquid_weighted = false,
                            .is_population_number = true,
                            .record_escape = true,
                            .escape_phase = P::Dispersed,
                            .escape_population = id,
                            .accumulate_liquid_packet = false,
                            .allow_negative = false},
                        workspace.population_fluxes[p].get());
                    for (auto& species : d_species_fields)
                    {
                        const auto species_idx = catalog.index(species.id);
                        add_entry(
                            FVM::TransportColumn{pop_carrier, FVM::QuantityKind::SpeciesMoles, species.id, id, policy, 0},
                            pop_key,
                            BatchedColumnTarget{.field = species.populations[p].get(),
                                .escape_target = species.escape.get(),
                                .work_lane = 2,
                                .species_index = species_idx,
                                .liquid_weighted = false,
                                .is_population_number = false,
                                .record_escape = true,
                                .escape_phase = P::Dispersed,
                                .escape_population = id,
                                .accumulate_liquid_packet = false,
                                .allow_negative = false},
                            workspace.population_fluxes[p].get());
                    }
                }
            }

            const auto plan = FVM::build_carrier_transport_plan(
                entries, FVM::CarrierTransportPlanOptions{.allow_cross_carrier_sharing = false});
            d_last_statistics.transport_multi_rhs.operator_groups += plan.operator_groups.size();

            const auto escape_recorder = [&](const BatchedColumnTarget& target, const field_type& escape_field)
            {
                if (target.is_population_number)
                {
                    record_number_escape(target.species_index, escape_field);
                    return;
                }
                if (target.record_escape)
                {
                    record_escape(catalog.species()[target.species_index].id, target.escape_phase,
                        target.escape_population, escape_field);
                }
            };

            for (std::size_t g = 0; g < plan.operator_groups.size(); ++g)
            {
                const auto& group = plan.operator_groups[g];
                const auto* group_flux =
                    entry_fluxes[plan.columns[group.plan_column_indices.front()].source_index];
                transport_operator_group(g, group, plan.columns, targets, dt, *group_flux, ale, &liquid_molar_packets,
                    escape_recorder);
            }
        }
        else
        {
            const auto transport_one = [&](field_type& field, field_type& escape, const face_flux_field_type& flux,
                                           field_type* slip, bool liquidWeighted, bool diffuse, std::size_t slot,
                                           bool reuse)
            {
                escape.put_scalar(0.0);
                if (active_liquid_packet)
                    active_liquid_packet->put_scalar(0.0);
                if (global_integral(field, oldVolumes) == scalar_type{})
                {
                    field.put_scalar(0.0);
                    return;
                }
                if (!reuse)
                {
                    workspace.systems.at(slot) = {};
                    workspace.symbolic_plans.at(slot) = {};
                    workspace.operator_ready.at(slot) = false;
                }
                transport_scalar(field, dt, flux, slip, 0.0, diffuse, liquidWeighted, escape, ale, axis, slot, reuse,
                    diffuse ? &d_species_diffusivity : nullptr, active_liquid_packet);
            };
            for (auto& species : d_species_fields)
            {
                const auto* property = property_for(species.id);
                collective_detail::collective_local_validation(*d_mesh, "Reacting species diffusivity",
                    [&]
                    {
                        for (std::size_t owned = 0; owned < volumes.size(); ++owned)
                        {
                            const auto cell = static_cast<local_ordinal_type>(owned);
                            const auto state = before[owned];
                            const auto environment = species_environment(
                                cell, time - dt, temperature.value(cell), ale ? oldVolumes[owned] : volumes[owned]);
                            const Reacting::ReactionContext context{catalog, state, environment};
                            const double value =
                                property ? (property->diffusivity_provider ? property->diffusivity_provider(context)
                                                                           : property->diffusivity)
                                         : 0.0;
                            require(std::isfinite(value) && value >= 0.0, "Supplied species diffusivity is invalid.");
                            d_species_diffusivity.owned_write_view()(owned, 0) = value;
                        }
                    });
                active_liquid_packet = liquid_packet_scratch.get();
                transport_one(*species.phases[0], *species.escape, liquid_flux, nullptr, true, false, 0, false);
                record_escape(species.id, P::Liquid, {}, *species.escape);
                const auto species_index = catalog.index(species.id);
                for (const auto face : liquid_packet_scratch->owned_face_ids())
                    liquid_molar_packets[species_index][liquid_packet_scratch->owned_row(face)] +=
                        liquid_packet_scratch->value(face);
                const auto& dissolvedFlux =
                    d_options.solution_transport == ReactingTransportMode::Advective ? liquid_flux : workspace.zero_flux;
                transport_one(*species.phases[1], *species.escape, dissolvedFlux, nullptr, true, false, 0,
                    false); // Film D never silently enables an unclosed bulk mass/energy diffusion model.
                record_escape(species.id, P::Dissolved, {}, *species.escape);
                for (const auto face : liquid_packet_scratch->owned_face_ids())
                    liquid_molar_packets[species_index][liquid_packet_scratch->owned_row(face)] +=
                        liquid_packet_scratch->value(face);
                active_liquid_packet = nullptr;
                // This dispersed-bubble backend declares a stationary resolved compartment.
                // Its zero carrier still needs conservative accepted-old/trial-new ALE storage.
                // Advecting resolved interfaces are owned by the VoF phase-flux backend.
                transport_one(*species.phases[3], *species.escape, workspace.zero_flux, nullptr, false, false, 3, false);
            }
            if (!eqmom && !explicit_populations)
            {
                for (std::size_t p = 0; p < d_options.population_ids.size(); ++p)
                {
                    const auto& id = d_options.population_ids[p];
                    auto& slip = *d_population_slip_fields[p];
                    slip.sync_ghosts();
                    workspace.operator_ready[1] = false;
                    transport_one(
                        mutable_population_number(id), d_escape_number_rate, liquid_flux, &slip, false, false, 1, false);
                    record_number_escape(p, d_escape_number_rate);
                    for (auto& species : d_species_fields)
                    {
                        transport_one(*species.populations[p], *species.escape, liquid_flux, &slip, false, false, 1, true);
                        record_escape(species.id, P::Dispersed, id, *species.escape);
                    }
                }
            }
        }
        if (eqmom)
        {
            d_eqmom_transport(before, volumes, oldVolumes, d_escape_number_rate);
            record_number_escape(0, d_escape_number_rate);
            for (const auto& species : d_species_fields)
                record_escape(species.id, P::Dispersed, d_options.population_ids.front(), *species.escape);
        }
        else if (explicit_populations)
        {
            for (std::size_t p = 0; p < d_options.population_ids.size(); ++p)
            {
                const auto& id = d_options.population_ids[p];
                std::vector<ExplicitPopulationTarget> pop_targets;
                pop_targets.reserve(1 + d_species_fields.size());
                pop_targets.push_back({&mutable_population_number(id), &d_escape_number_rate, true});
                for (auto& species : d_species_fields)
                {
                    pop_targets.push_back({species.populations[p].get(), species.escape.get(), false});
                }
                transport_population_explicit(p, pop_targets, dt, *workspace.population_fluxes[p], ale);
                record_number_escape(p, d_escape_number_rate);
                for (auto& species : d_species_fields)
                {
                    record_escape(species.id, P::Dispersed, id, *species.escape);
                }
            }
        }
        if (!local_number_escape.empty()) // Population schema size is already rank-uniform.
            Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM,
                static_cast<int>(local_number_escape.size()), local_number_escape.data(), global_number_escape.data());
        collective_detail::collective_local_validation(*d_mesh, "Population number escape report",
            [&]
            {
                for (std::size_t p = 0; p < number_escape.events.size(); ++p)
                {
                    require(std::isfinite(global_number_escape[p]) && global_number_escape[p] >= 0,
                        "Global population number escape is invalid.");
                    number_escape.events[p] = {d_options.population_ids[p], global_number_escape[p]};
                }
            });
        reconstruct_species_derived(temperature);
        collective_detail::collective_local_validation(*d_mesh, "Reacting transported mixture boundary energy",
            [&]
            {
                const reacting_species_detail::OwnedSpeciesReadView species_view(*this, volumes.size());
                for (std::size_t owned = 0; owned < volumes.size(); ++owned)
                {
                    const auto cell = static_cast<local_ordinal_type>(owned);
                    const auto state = species_view.state(owned, volumes[owned]);
                    const auto environment =
                        species_environment(cell, time - dt, temperature.value(cell), volumes[owned]);
                    const Reacting::ReactionContext context{catalog, state, environment};
                    std::array<detail::CompensatedSum<double>, 3> momentum;
                    for (auto& event : d_species_escape_ledgers[owned].externalTransfers)
                    {
                        const auto* property = property_for(event.species);
                        const double enthalpy =
                            property->carried_molar_enthalpy(context, event.phase, event.population);
                        require(std::isfinite(enthalpy), "Supplied boundary species enthalpy is invalid.");
                        event.energy = detail::binary64::product({event.moles, enthalpy});
                        escapedEnergy[owned] += event.energy;
                        for (std::size_t component = 0; component < 3; ++component)
                            momentum[component] += event.momentum[component];
                    }
                    for (std::size_t component = 0; component < 3; ++component)
                        d_species_escape_ledgers[owned].externalMomentum[component] =
                            narrow(momentum[component].value());
                }
            });
        for (std::size_t owned = 0; owned < volumes.size(); ++owned)
            d_transport_alpha_g_raw.owned_write_view()(owned, 0) =
                d_alpha_g_raw.value(static_cast<local_ordinal_type>(owned));
        // Own the thermal trace used by canonical face EOS work. Do not require
        // writable/synchronized ghost storage from a borrowed temperature input.
        d_previous_temperature.sync_ghosts();
        d_transport_liquid_material_volume_flux.put_scalar(0.0);
        int local_incomplete_carrier = 0, incomplete_carrier = 0;
        collective_detail::collective_local_validation(*d_mesh, "Reacting canonical liquid material-volume flux",
            [&]
            {
                for (const auto face : d_transport_liquid_material_volume_flux.owned_face_ids())
                {
                    const auto owner = d_mesh->owner_cell(face);
                    const bool boundary = d_mesh->is_boundary_face(face);
                    const auto neighbor = boundary ? owner : d_mesh->opposite_or_periodic_neighbor_cell(face, owner);
                    const bool open = boundary && std::ranges::find(d_options.free_surface_patches,
                                                      d_mesh->boundary_batch_name(d_mesh->boundary_id(face))) !=
                                                      d_options.free_surface_patches.end();
                    double carrier = liquid_flux.value(face);
                    if (boundary)
                        carrier = open ? std::max(carrier, 0.0) : 0.0;
                    require(std::isfinite(carrier), "Liquid material carrier is nonfinite.");
                    if (carrier == 0)
                        continue;
                    const auto donor = carrier >= 0 ? owner : neighbor;
                    std::vector<double> concentration(catalog.species().size());
                    detail::CompensatedSum<double> amount, dissolved, mass_rate;
                    const auto face_row = d_transport_liquid_material_volume_flux.owned_row(face);
                    for (std::size_t i = 0; i < concentration.size(); ++i)
                    {
                        const auto id = catalog.species()[i].id;
                        const auto signed_rate = liquid_molar_packets[i][face_row].value();
                        require(std::isfinite(signed_rate) && (signed_rate == 0 || (signed_rate > 0) == (carrier > 0)),
                            "Canonical liquid species packet has an inconsistent donor/orientation.");
                        concentration[i] = narrow(std::abs(signed_rate));
                        amount += std::abs(signed_rate);
                        for (const double term : liquid_molar_packets[i][face_row].components())
                            mass_rate.append(detail::binary64::product_terms({term, catalog.species()[i].molarMass}));
                        dissolved += species_field(id, P::Dissolved).local_value(donor);
                    }
                    if (d_options.solution_transport != ReactingTransportMode::Advective && dissolved.value() > 0)
                    {
                        // Selectively moving part of a nonideal solution requires
                        // supplied partial molar volumes. Existing ALE gates require
                        // Advective, so the full liquid carrier always closes there.
                        local_incomplete_carrier = 1;
                        continue;
                    }
                    if (amount.value() == 0)
                        continue;
                    const auto density =
                        reacting_species_detail::liquid_density(d_options, d_previous_temperature.local_value(donor),
                            d_absolute_pressure.local_value(donor), concentration);
                    const double packet = detail::binary64::product({mass_rate.value()}, density);
                    require((carrier > 0 && packet >= 0) || (carrier < 0 && packet <= 0),
                        "Liquid material-volume packet changed canonical orientation.");
                    d_transport_liquid_material_volume_flux.owned_write_view()(
                        d_transport_liquid_material_volume_flux.owned_row(face), 0) = packet;
                }
            });
        Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_incomplete_carrier,
            &incomplete_carrier);
        d_liquid_transport_volume_receipt = {{}, mesh_geometry_epoch(*d_mesh), incomplete_carrier == 0};
        if constexpr (requires { d_transport_liquid_material_volume_flux.sync_ghosts(); })
            d_transport_liquid_material_volume_flux.sync_ghosts();

        // Exact owner-oriented carrier/slip volume ledger uses each population's
        // post-transport occupancy and the same combined-flux upwind selector.
        if (!eqmom)
        {
            d_transport_bubble_slip_volume_flux.put_scalar(0.0);
            d_transport_bubble_carrier_volume_flux.put_scalar(0.0);
            const int component = static_cast<int>(axis);
            collective_detail::collective_local_validation(*d_mesh, "Reacting canonical mixture volume flux",
            [&]
            {
                for (const auto face : d_transport_bubble_slip_volume_flux.owned_face_ids())
                {
                    const auto owner = d_mesh->owner_cell(face);
                    const bool boundary = d_mesh->is_boundary_face(face);
                    const auto neighbor = boundary ? owner : d_mesh->opposite_or_periodic_neighbor_cell(face, owner);
                    const bool open = boundary && std::ranges::find(d_options.free_surface_patches,
                                                      d_mesh->boundary_batch_name(d_mesh->boundary_id(face))) !=
                                                      d_options.free_surface_patches.end();
                    if (boundary && !open)
                        continue;
                    double carrierSum = 0.0, slipSum = 0.0;
                    for (std::size_t p = 0; p < d_population_slip_fields.size(); ++p)
                    {
                        const double carrier = liquid_flux.value(face);
                        const double slipSpeed = boundary
                                                     ? d_population_slip_fields[p]->local_value(owner)
                                                     : 0.5 * (d_population_slip_fields[p]->local_value(owner) +
                                                                 d_population_slip_fields[p]->local_value(neighbor));
                        const double slipFlux =
                            slipSpeed * d_mesh->face_area_vector(face).component(static_cast<std::size_t>(component));
                        const double combined = carrier + slipFlux;
                        if (boundary && combined <= 0.0)
                            continue;
                        const auto upwind = combined >= 0.0 ? owner : neighbor;
                        const double alpha = d_population_volume_fractions[p]->local_value(upwind);
                        carrierSum += carrier * alpha;
                        slipSum += slipFlux * alpha;
                    }
                    d_transport_bubble_slip_volume_flux.owned_write_view()(
                        d_transport_bubble_slip_volume_flux.owned_row(face), 0) = slipSum;
                    d_transport_bubble_carrier_volume_flux.owned_write_view()(
                        d_transport_bubble_carrier_volume_flux.owned_row(face), 0) = carrierSum;
                }
            });
        }
        species_step_sums interphase_step;
        std::vector<Reacting::CellSpeciesState> candidates;
        std::vector<Reacting::ReactionLocalReceipt> chemical_receipts;
        std::vector<std::vector<BubbleGasPhysics::PopulationNumberState>> candidateNumbers;
        std::vector<double> transportedGas, transportedMaterial;
        collective_detail::collective_local_validation(*d_mesh, "Reacting history scratch",
            [&]
            {
                interphase_step.resize(catalog.species().size() * (4 + d_options.population_ids.size()));
                chemical_receipts.resize(volumes.size());
                transportedGas.resize(volumes.size());
                transportedMaterial.resize(volumes.size());
                d_species_source_ledgers.resize(volumes.size());
                d_species_population_ledgers.resize(volumes.size());
                if (d_options.bouss_reference)
                    d_bouss_receipts.resize(volumes.size());
            });
        namespace Eqmom = Reacting::eqmom_source_detail;
        const auto* event_capability = eqmom ? d_options.eqmom->events.template target<Eqmom::PreparedEqmomEventsV1>()
                                             : nullptr;
        Eqmom::EqmomNodePreview* node = nullptr;
        if constexpr (std::same_as<Pack, DefaultTpetraTypes> && std::same_as<MeshType, MeshHandle<Pack>>)
            node = Eqmom::EqmomNodePreview::current(this);
        const bool prepared = node && node->permits(Eqmom::admits_prepared_eqmom(d_options, event_capability));

        struct SourceJob
        {
            std::size_t owned;
            Eqmom::EqmomPreviewTask task;
            std::vector<BubbleGasPhysics::PopulationNumberState> numbers;
            Reacting::SpeciesSourceLedger ledger;
            std::vector<detail::CompensatedSum<double>> changes;
            Eqmom::EqmomPreviewResult result;
            std::exception_ptr failure;
        };
        std::vector<SourceJob> jobs;
        std::vector<std::uint64_t> weights;
        std::size_t visiting = volumes.size();
        const auto recordInterphase = [&](const auto& packet)
        {
            // Only accepted packets enter gross interphase histories. Rejected retries
            // cannot debit donors or increment diagnostic events.
            for (const auto& transfer : packet.transfers)
            {
                const auto donor = species_compartment_index(
                    transfer.species, transfer.donor, transfer.donorPopulation);
                const auto receiver = species_compartment_index(
                    transfer.species, transfer.receiver, transfer.receiverPopulation);
                interphase_step[donor].source_change += -transfer.moles;
                interphase_step[receiver].source_change += transfer.moles;
                const auto s = catalog.index(transfer.species);
                const bool donor_gas = transfer.donor != P::Liquid;
                const bool receiver_gas = transfer.receiver != P::Liquid;
                const bool donor_solution =
                    transfer.donor == P::Liquid || transfer.donor == P::Dissolved;
                const bool receiver_solution =
                    transfer.receiver == P::Liquid || transfer.receiver == P::Dissolved;
                if (donor_gas != receiver_gas)
                    interphase_step[s].gas_subset_source += receiver_gas ? transfer.moles : -transfer.moles;
                if (donor_solution != receiver_solution)
                    interphase_step[s].solution_subset_source +=
                        receiver_solution ? transfer.moles : -transfer.moles;
                interphase_step[donor].amount[Reacting::history_detail::InterphaseOutflow] +=
                    transfer.moles;
                interphase_step[receiver].amount[Reacting::history_detail::InterphaseInflow] +=
                    transfer.moles;
            }
        };
        const auto apply_eqmom = [&](std::size_t owned, auto& state, auto& numbers,
                                     auto& populationLedger, auto& changes, std::size_t& substeps,
                                     const auto& receipts, auto& result)
        {
            BubbleGasPhysics::MultispeciesPopulationPacket packet;
            const std::string& population = d_options.population_ids.front();
            const auto book_exchange = [&](std::size_t s, double amount)
            {
                if (amount == 0.)
                    return;
                const auto id = catalog.species()[s].id;
                changes[species_compartment_index(id, P::Dissolved, {})] += -amount;
                changes[species_compartment_index(id, P::Dispersed, population)] += amount;
                packet.transfers.push_back(amount > 0.
                        ? BubbleGasPhysics::SpeciesPhaseTransfer{
                              id, P::Dissolved, P::Dispersed, {}, population, amount}
                        : BubbleGasPhysics::SpeciesPhaseTransfer{
                              id, P::Dispersed, P::Dissolved, population, {}, -amount});
            };
            require(receipts.dissolved_counterparts,
                "Boussinesq EQMOM source transfers require a dissolved counterpart.");
            for (const auto& exchange : receipts.exchanges)
                book_exchange(exchange.species, exchange.family_moles);
            populationLedger.eqmom_reduced_substeps += receipts.reduced_substeps;
            populationLedger.eqmom_lower_exit_count = receipts.lower_exit_count;
            recordInterphase(packet);
            state = std::move(result.endpoint->species);
            numbers.front().number = result.endpoint->population.number;
            d_eqmom_shapes[owned] = std::move(result.endpoint->population.shape);
            substeps = receipts.substeps;
            populationLedger.retries = result.refinements;
        };
        const auto finalize_cell = [&](std::size_t owned, auto& state, auto& numbers,
                                       auto& populationLedger, const auto& changes, std::size_t substeps,
                                       const auto& bouss, bool detached)
        {
            std::size_t i = 0;
            for (auto& value : populationLedger.chemicalChange.amounts)
                value = narrow(changes[i++].value());
            for (auto& population : populationLedger.chemicalChange.dispersedPopulations)
                for (auto& value : population.amounts)
                    value = narrow(changes[i++].value());
            if (bouss)
                for (const auto& transfer : bouss->transfers)
                {
                    const auto add = [&](P phase, std::string_view population, double change)
                    {
                        const auto species = catalog.index(transfer.species);
                        double* target = nullptr;
                        if (population.empty())
                            target = &populationLedger.chemicalChange
                                          .amounts[static_cast<std::size_t>(phase) * catalog.species().size() +
                                                   species];
                        else
                        {
                            const auto p =
                                std::ranges::find(populationLedger.chemicalChange.dispersedPopulations,
                                    population, &Reacting::SpeciesPopulationState::id);
                            require(p != populationLedger.chemicalChange.dispersedPopulations.end(),
                                "Vapor phase receipt names an absent population.");
                            target = &p->amounts[species];
                        }
                        detail::CompensatedSum<double> amount;
                        amount += *target;
                        amount += change;
                        *target = narrow(amount.value());
                    };
                    add(transfer.donor, transfer.donorPopulation, -transfer.moles);
                    add(transfer.receiver, transfer.receiverPopulation, transfer.moles);
                }
            populationLedger.substeps = substeps;
            d_species_population_ledgers[owned] = std::move(populationLedger);
            if (detached)
            {
                candidates[owned] = std::move(state);
                candidateNumbers[owned] = std::move(numbers);
            }
            else
            {
                candidates.push_back(std::move(state));
                candidateNumbers.push_back(std::move(numbers));
            }
            d_species_escape_ledgers[owned].externalMass = narrow(escapedMass[owned].value());
            d_species_escape_ledgers[owned].transferEnergy = narrow(escapedEnergy[owned].value());
        };
        const auto visit =
            [&](bool detached)
            {
                if (detached)
                {
                    candidates.resize(volumes.size());
                    candidateNumbers.resize(volumes.size());
                }
                const reacting_species_detail::OwnedSpeciesReadView species_view(*this, volumes.size());
                const reacting_species_detail::OwnedPopulationNumberReadView number_view(*this, volumes.size());
                for (std::size_t owned = 0; owned < volumes.size(); ++owned)
                {
                    visiting = owned;
                    const auto cell = static_cast<local_ordinal_type>(owned);
                    auto state = species_view.state(owned, volumes[owned]);
                    auto numbers = number_view.numbers(owned, volumes[owned]);
                    const auto transportedNumbers = numbers;
                    auto environment = species_environment(cell, time - dt, temperature.value(cell), volumes[owned]);
                    transportedGas[owned] = d_alpha_g.value(cell);
                    transportedMaterial[owned] = d_alpha_l.value(cell) + d_alpha_g.value(cell);
                    Reacting::ReactionContext context{catalog, state, environment};
                    const auto source = d_options.species_source ? d_options.species_source(context, dt)
                                                                 : Reacting::ReactionSourceInput{};
                    std::optional<Reacting::BoussSourceAdvance> bouss;
                    Reacting::ReactionAdvance chemistry;
                    if (d_options.bouss_reference)
                    {
                        bouss =
                            Reacting::advance_bouss_sources(*d_options.reaction_mechanism, *d_options.bouss_reference,
                                *d_options.bouss_sources, state, numbers, environment, dt, d_options.alpha_max, source,
                                d_options.reaction_advance, wall_heat ? &(*wall_heat)[owned] : nullptr);
                        chemistry = bouss->chemistry;
                        state = bouss->state;
                        numbers = bouss->numbers;
                        d_bouss_receipts[owned] = {bouss->admissions, bouss->vapor, bouss->numberEvents,
                            Reacting::bouss_configuration_signature(
                                *d_options.bouss_reference, *d_options.bouss_sources),
                            bouss->thermalContributions};
                    }
                    else
                    {
                        chemistry = Reacting::advance_reactions(
                            *d_options.reaction_mechanism, state, environment, dt, source, d_options.reaction_advance);
                        state = chemistry.state;
                    }
                    if (d_options.source_schedule == ReactingSourceSchedule::PrescribedCarrierAfterTemperature)
                        for (const auto& species : catalog.species())
                            require(state.amount(catalog, species.id, P::Liquid) == 0.0 &&
                                        state.amount(catalog, species.id, P::Dissolved) == 0.0,
                                "Post-temperature chemistry cannot create finite Liquid or Dissolved stock.");
                    d_species_source_ledgers[owned] = chemistry.ledger;
                    // Reporting ledgers may round away a channel before a later physical cancellation.
                    // Accumulate the accepted local receipt and each original reservoir packet before one division.
                    const auto& raw = chemistry.localReceipt;
                    chemical_receipts[owned] = raw; // Transient exact keyed chemistry input to accepted history.
                    require(raw.schemaFingerprint == catalog.fingerprint() &&
                                raw.reactionHeatContributions.size() ==
                                    d_options.reaction_mechanism->reactions().size(),
                        "Field thermal receipt does not match its mechanism/schema.");
                    if (d_options.source_schedule == ReactingSourceSchedule::PrescribedCarrierAfterTemperature)
                    {
                        require(detail::binary64::storage_sum(raw.externalHeat).value() == 0 &&
                                    std::ranges::all_of(raw.reactionHeatContributions, [](const auto& heat)
                                        { return detail::binary64::storage_sum(heat).value() == 0; }) &&
                                    std::ranges::all_of(chemistry.ledger.externalTransfers,
                                        [](const auto& transfer) { return transfer.energy == 0.0; }),
                            "Post-temperature gas references require exactly zero applied source heat "
                            "in every channel.");
                    }
                    detail::CompensatedSum<double> thermalEnergy;
                    if (bouss)
                    {
                        for (const auto contribution : bouss->thermalContributions)
                            for (const double term : detail::binary64::split_storage(contribution))
                                thermalEnergy += term;
                    }
                    else
                    {
                        thermalEnergy.append(detail::binary64::storage_sum(raw.externalHeat));
                        for (const auto& heat : raw.reactionHeatContributions)
                            thermalEnergy.append(detail::binary64::storage_sum(heat));
                        for (const auto& transfer : chemistry.ledger.externalTransfers)
                            thermalEnergy += transfer.energy;
                    }
                    const double volume = volumes[owned];
                    require(std::isfinite(dt) && dt > 0 && std::isfinite(volume) && volume > 0,
                        "Field thermal source needs finite positive time and volume.");
                    const auto rate = [&](double amount, double factor = 1)
                    {
                        return detail::binary64::product(
                            {amount, factor}, dt, detail::binary64::default_tolerance, volume);
                    };
                    d_species_thermal_source.owned_write_view()(owned, 0) = rate(thermalEnergy.value());
                    if (bouss)
                    {
                        const auto& vapor = bouss->vapor;
                        const double molarVolume =
                            d_options.bouss_sources->vapor
                                ? d_options.bouss_reference
                                      ->gasMolarVolumes[catalog.index(d_options.bouss_sources->vapor->solvent)]
                                : 0;
                        const std::array values{rate(vapor.evaporation), rate(vapor.condensation),
                            rate(vapor.latentEnergy), rate(vapor.sensibleEnergy),
                            rate(vapor.evaporation - vapor.condensation, molarVolume)};
                        for (std::size_t field = 0; field < values.size(); ++field)
                            d_bouss_diagnostics[field]->owned_write_view()(owned, 0) = narrow(values[field]);
                    }
                    if (bouss)
                        for (const auto& transfer : bouss->transfers)
                        {
                            const auto donor =
                                species_compartment_index(transfer.species, transfer.donor, transfer.donorPopulation);
                            const auto receiver = species_compartment_index(
                                transfer.species, transfer.receiver, transfer.receiverPopulation);
                            interphase_step[donor].source_change += -transfer.moles;
                            interphase_step[receiver].source_change += transfer.moles;
                            const auto species = catalog.index(transfer.species);
                            const double intoGas = transfer.receiver == P::Liquid ? -transfer.moles : transfer.moles;
                            interphase_step[species].gas_subset_source += intoGas;
                            interphase_step[species].solution_subset_source += -intoGas;
                            interphase_step[donor].amount[Reacting::history_detail::InterphaseOutflow] +=
                                transfer.moles;
                            interphase_step[receiver].amount[Reacting::history_detail::InterphaseInflow] +=
                                transfer.moles;
                        }
                    auto populationLedger = Reacting::SpeciesSourceLedger{};
                    populationLedger.chemicalChange = reacting_species_detail::zero_like(state);
                    populationLedger.externalChange = reacting_species_detail::zero_like(state);
                    const auto populationInitial = state;
                    const auto initialNumbers = numbers;
                    std::vector<detail::CompensatedSum<double>> countEndpoints(numbers.size());
                    require(
                        transportedNumbers.size() == numbers.size(), "Bouss source changed population count shape.");
                    for (std::size_t p = 0; p < numbers.size(); ++p)
                    {
                        require(transportedNumbers[p].population == numbers[p].population,
                            "Bouss source changed population count identity.");
                        countEndpoints[p] += transportedNumbers[p].number;
                    }
                    if (bouss)
                        for (const auto& event : bouss->numberEvents)
                        {
                            const auto found = std::ranges::find(
                                numbers, event.population, &BubbleGasPhysics::PopulationNumberState::population);
                            require(found != numbers.end(), "Bouss count source names an unknown population.");
                            auto& endpoint = countEndpoints[static_cast<std::size_t>(found - numbers.begin())];
                            endpoint += -event.deaths;
                            endpoint += event.births;
                        }
                    for (std::size_t p = 0; p < numbers.size(); ++p)
                        require(
                            countEndpoints[p].value() >= 0 && narrow(countEndpoints[p].value()) == numbers[p].number,
                            "Bouss raw source count does not project to its actual count state.");
                    std::vector<detail::CompensatedSum<double>> changes(
                        state.amounts.size() + state.dispersedPopulations.size() * catalog.species().size());
                    auto materialEndpoints = changes;
                    require(raw.postSourceAmounts.size() == materialEndpoints.size(),
                        "Raw source endpoint has the wrong compartment schema.");
                    for (std::size_t slot = 0; slot < materialEndpoints.size(); ++slot)
                    {
                        const auto& parts = raw.postSourceAmounts[slot];
                        require(std::isfinite(parts[0]) && std::isfinite(parts[1]),
                            "Raw source endpoint contains a nonfinite part.");
                        materialEndpoints[slot] = detail::binary64::storage_sum(parts);
                    }
                    // Chemistry receipt excludes paired vapor. Append each
                    // actual source transfer once, before population donors.
                    if (bouss)
                        for (const auto& transfer : bouss->transfers)
                        {
                            materialEndpoints[species_compartment_index(
                                transfer.species, transfer.donor, transfer.donorPopulation)] += -transfer.moles;
                            materialEndpoints[species_compartment_index(
                                transfer.species, transfer.receiver, transfer.receiverPopulation)] += transfer.moles;
                        }
                    std::size_t initialSlot = 0;
                    const auto validateMaterial = [&](double represented)
                    {
                        const auto amount = materialEndpoints[initialSlot++].value();
                        require(std::isfinite(amount) && amount >= 0 && narrow(amount) == represented,
                            "Raw source/vapor endpoint does not project to its actual state.");
                    };
                    for (const auto value : state.amounts)
                        validateMaterial(value);
                    for (const auto& population : state.dispersedPopulations)
                        for (const auto value : population.amounts)
                            validateMaterial(value);
                    const auto makeStage = [&](const auto& stageState, const auto& stageNumbers,
                                               double elapsed, double step, bool provisional)
                    {
                        try
                        {
                            auto stageEnvironment = environment;
                            stageEnvironment.time = environment.time + elapsed;
                            require(stageEnvironment.time + step > stageEnvironment.time,
                                "Population callback interval cannot advance representable absolute time.");
                            std::vector<double> stageLiquid(catalog.species().size());
                            for (std::size_t s = 0; s < stageLiquid.size(); ++s)
                                stageLiquid[s] = stageState.amount(catalog, catalog.species()[s].id, P::Liquid) +
                                                 stageState.amount(catalog, catalog.species()[s].id, P::Dissolved);
                            stageEnvironment.liquidVolume =
                                reacting_species_detail::total(stageLiquid) > 0.0
                                    ? reacting_species_detail::mass(catalog, stageLiquid) /
                                          reacting_species_detail::liquid_density(d_options,
                                              stageEnvironment.temperature, stageEnvironment.absolutePressure,
                                              stageLiquid)
                                    : 0.0;
                            const auto conditions = population_conditions(stageState, stageNumbers, stageEnvironment);
                            const Reacting::ReactionContext stageContext{catalog, stageState, stageEnvironment};
                            // Recompute drift from this source stage's bubble state, using the same
                            // configured carrier properties as transport rather than a frozen old slip.
                            auto packet = population_packet(stageContext, conditions, step,
                                material.density.value(cell), material.dynamic_viscosity.value(cell));
                            if (d_options.bouss_reference && d_options.bouss_sources->vapor)
                                for (const auto& transfer : packet.transfers)
                                {
                                    const auto solution = [](P phase)
                                    { return phase == P::Liquid || phase == P::Dissolved; };
                                    require(transfer.species != d_options.bouss_sources->vapor->solvent ||
                                                solution(transfer.donor) == solution(transfer.receiver),
                                        "Bound solvent phase change must use its coordinated latent owner, "
                                        "not a population packet with no thermal channel.");
                                }
                            return std::pair{std::move(stageEnvironment), std::move(packet)};
                        }
                        catch (const std::domain_error& error)
                        {
                            if (!provisional)
                                throw;
                            // The input state must satisfy the constitutive domain. A state
                            // produced on a provisional grid can be retried on a finer grid.
                            throw std::runtime_error(std::string("Provisional population stage: ") + error.what());
                        }
                    };
                    const auto solveStage = [&](const auto& stageState, const auto& stageNumbers,
                                                const auto& stageEnvironment, const auto& packet)
                    {
                        return d_options.bouss_reference
                            ? Reacting::advance_bouss_population_exchange(catalog, *d_options.bouss_reference,
                                  stageState, stageNumbers, stageEnvironment, d_options.alpha_max, packet)
                            : BubbleGasPhysics::advance_multispecies_population_exchange(
                                  catalog, stageState, stageNumbers, stageEnvironment, packet);
                    };
                    const auto accuracy = d_options.population_substep_relative_tolerance;
                    std::size_t substeps = 0;
                    const auto hasEvents = [](const auto& packet)
                    { return !packet.transfers.empty() || !packet.numberEvents.empty(); };
                    const auto advanceStage = [&](double elapsed, double step)
                    {
                        require(step > 0.0 && elapsed + step > elapsed,
                            "Population step cannot advance representable time.");
                        auto [stageEnvironment, packet] = makeStage(state, numbers, elapsed, step, accuracy > 0 && elapsed > 0.0);
                        // Reserve this packet's gross deaths from
                        // current raw stock before any incoming birth.
                        auto countDonors = countEndpoints;
                        for (const auto& event : packet.numberEvents)
                        {
                            const auto found = std::ranges::find(numbers, event.population,
                                &BubbleGasPhysics::PopulationNumberState::population);
                            require(found != numbers.end() && std::isfinite(event.deaths) && event.deaths >= 0,
                                "Population count donor event is invalid.");
                            countDonors[static_cast<std::size_t>(found - numbers.begin())] += -event.deaths;
                        }
                        for (const auto& donor : countDonors)
                            if (!std::isfinite(donor.value()) || donor.value() < 0)
                                throw std::runtime_error(
                                    "Population deaths overdraw raw pre-packet count stock.");

                        const auto result = solveStage(state, numbers, stageEnvironment, packet);
                        if (accuracy > 0)
                        {
                            const auto half = step * 0.5;
                            const auto [firstEnvironment, firstPacket] = makeStage(state, numbers, elapsed, half, true);
                            std::optional<BubbleGasPhysics::MultispeciesPopulationResult> midpoint;
                            if (hasEvents(firstPacket))
                                midpoint = solveStage(state, numbers, firstEnvironment, firstPacket);
                            const auto& midState = midpoint ? midpoint->state : state;
                            const auto& midNumbers = midpoint ? midpoint->numbers : numbers;
                            const auto [secondEnvironment, secondPacket] =
                                makeStage(midState, midNumbers, elapsed + half, half, true);
                            if (hasEvents(packet) || midpoint || hasEvents(secondPacket))
                            {
                                const auto fine = solveStage(midState, midNumbers, secondEnvironment, secondPacket);
                                if (!reacting_species_detail::population_stage_accurate(
                                        catalog, state, numbers, result, fine, accuracy, step / dt))
                                    throw std::runtime_error(
                                        "Population source stage exceeds its local error tolerance.");
                            }
                        }
                        auto acceptedChanges = changes;
                        auto acceptedMaterial = materialEndpoints;
                        auto donorMargins = materialEndpoints;
                        auto acceptedCounts = countEndpoints;
                        // The pure kernel creates one reaction per original transfer slot,
                        // with no admission/scaling. Reporting net chemicalChange is NOT a receipt.
                        require(result.ledger.reactionExtents.size() == packet.transfers.size(),
                            "Population material receipt changed its original transfer dimensions.");
                        for (std::size_t event = 0; event < packet.transfers.size(); ++event)
                        {
                            const auto& transfer = packet.transfers[event];
                            require(std::isfinite(transfer.moles) && transfer.moles >= 0 &&
                                        result.ledger.reactionExtents[event] == transfer.moles,
                                "Population material receipt changed an accepted original transfer.");
                            const auto donor = species_compartment_index(
                                transfer.species, transfer.donor, transfer.donorPopulation);
                            const auto receiver = species_compartment_index(
                                transfer.species, transfer.receiver, transfer.receiverPopulation);
                            const auto amount = transfer.moles;
                            donorMargins[donor] += -amount; // Never credit incoming material to a gross donor.
                            acceptedMaterial[donor] += -amount;
                            acceptedMaterial[receiver] += amount;
                            acceptedChanges[donor] += -amount;
                            acceptedChanges[receiver] += amount;
                        }
                        for (const auto& margin : donorMargins)
                            if (!std::isfinite(margin.value()) || margin.value() < 0)
                                throw std::runtime_error(
                                    "Raw population transfers overdraw an original material donor.");
                        auto acceptedState = populationInitial;
                        require(result.state.amounts.size() == acceptedState.amounts.size() &&
                                    result.state.dispersedPopulations.size() ==
                                        acceptedState.dispersedPopulations.size(),
                            "Population sequential material state changed its compartment schema.");
                        std::size_t i = 0;
                        const auto endpoint = [&](std::size_t index, double sequential)
                        {
                            const auto wide = acceptedMaterial[index].value();
                            if (!std::isfinite(wide) || wide < 0)
                                throw std::runtime_error(
                                    "Raw population material endpoint is negative or nonfinite.");
                            const auto value = narrow(wide);
                            const auto density = static_cast<double>(wide / volumes[owned]);
                            if (value < 0 ||
                                (wide > 0 && (value == 0 || density == 0 || !std::isfinite(density))))
                                throw std::runtime_error("Raw population material endpoint cannot be "
                                                         "represented by its stored field.");
                            require(std::isfinite(sequential) && sequential >= 0 &&
                                        ((value == 0) == (sequential == 0)),
                                "Raw population material replay changed an empty/nonempty sequential state.");
                            require(detail::binary64::close(wide, sequential, 64 * detail::binary64::epsilon),
                                "Raw population material replay differs from its actual sequential state.");
                            return value;
                        };
                        for (auto& value : acceptedState.amounts)
                        {
                            value = endpoint(i, result.state.amounts[i]);
                            ++i;
                        }
                        for (std::size_t population = 0; population < acceptedState.dispersedPopulations.size();
                            ++population)
                        {
                            auto& output = acceptedState.dispersedPopulations[population];
                            const auto& sequential = result.state.dispersedPopulations[population];
                            require(output.id == sequential.id &&
                                        output.amounts.size() == sequential.amounts.size(),
                                "Population sequential material state changed a configured bin.");
                            for (std::size_t species = 0; species < output.amounts.size(); ++species)
                                output.amounts[species] = endpoint(i++, sequential.amounts[species]);
                        }
                        auto acceptedNumbers = initialNumbers;
                        require(result.localNumberChanges.size() == acceptedNumbers.size() &&
                                    result.numbers.size() == acceptedNumbers.size(),
                            "Population raw number receipt has the wrong dimensions.");
                        for (std::size_t p = 0; p < acceptedNumbers.size(); ++p)
                        {
                            const auto& raw = result.localNumberChanges[p];
                            require(std::isfinite(raw.high) && std::isfinite(raw.correction),
                                "Population raw number receipt is nonfinite.");
                            acceptedCounts[p].append(
                                detail::binary64::storage_sum(std::array{raw.high, raw.correction}));
                            const auto wide = acceptedCounts[p].value();
                            acceptedNumbers[p].number = narrow(wide);
                            if (acceptedNumbers[p].number < 0 || (wide > 0 && acceptedNumbers[p].number == 0))
                                throw std::runtime_error(
                                    "Accumulated population count endpoint is invalid or unrepresentable.");
                            const double sequential = result.numbers[p].number;
                            require(result.numbers[p].population == acceptedNumbers[p].population,
                                "Population raw number receipt changed its configured identity.");
                            require(std::isfinite(sequential) && sequential >= 0 &&
                                        ((acceptedNumbers[p].number == 0) == (sequential == 0)),
                                "Population raw count replay changed an empty/nonempty sequential state.");
                            require(detail::binary64::close(wide, sequential, 64 * detail::binary64::epsilon),
                                "Population raw count replay differs from its actual sequential state.");
                        }
                        changes = std::move(acceptedChanges);
                        materialEndpoints = std::move(acceptedMaterial);
                        countEndpoints = std::move(acceptedCounts);
                        state = std::move(acceptedState);
                        numbers = std::move(acceptedNumbers);
                        return packet;
                    };
                    if (eqmom)
                    {
                        const auto& model = *d_options.eqmom;
                        const auto stage_events = [&](const Reacting::CellSpeciesState& stocks, double start, double step)
                        {
                            auto stage_environment = environment;
                            stage_environment.time = start;
                            std::vector<double> liquid(catalog.species().size());
                            for (std::size_t s = 0; s < liquid.size(); ++s)
                            {
                                const auto id = catalog.species()[s].id;
                                liquid[s] = stocks.amount(catalog, id, P::Liquid) +
                                            stocks.amount(catalog, id, P::Dissolved);
                            }
                            const double liquid_mass = reacting_species_detail::mass(catalog, liquid);
                            const double liquid_density = liquid_mass > 0
                                ? reacting_species_detail::liquid_density(
                                      d_options, environment.temperature, environment.absolutePressure, liquid)
                                : 0.;
                            stage_environment.liquidVolume = liquid_mass > 0 ? liquid_mass / liquid_density : 0.;
                            return model.events({catalog, stocks, stage_environment}, step, liquid_density,
                                material.dynamic_viscosity.value(cell));
                        };
                        Eqmom::StageEvents stages;
                        if (detached)
                            stages = Eqmom::prepare_eqmom_stages(event_capability->liquid, environment,
                                material.dynamic_viscosity.value(cell),
                                event_capability->prepare({catalog, state, environment}));
                        auto batch = detached ? stages(state, environment.time, dt)
                                              : stage_events(state, environment.time, dt);
                        batch.family_fingerprint = model.schema->fingerprint();
                        batch.step_id = d_species_event_receipt.revision;
                        batch.start_time_s = environment.time;
                        batch.duration_s = dt;
                        batch.bulk_volume_m3 = volume;
                        if (Eqmom::active_eqmom_source(numbers.front().number, batch))
                        {
                            const Reacting::EqmomPopulationState start{numbers.front().number, d_eqmom_shapes[owned]};
                            auto* schedule = d_eqmom_source_schedule.empty() ? nullptr : &d_eqmom_source_schedule[owned];
                            if (detached)
                            {
                                const auto count = schedule ? schedule->leaves.size() : 0;
                                weights.push_back(std::max<std::size_t>(1, count));
                                try
                                {
                                    jobs.push_back({owned,
                                        {model.schema, std::move(state), start, std::move(batch), std::move(stages),
                                            schedule ? std::optional{*schedule} : std::nullopt,
                                            model.beta_reduction, accuracy},
                                        std::move(numbers), std::move(populationLedger), std::move(changes), {}, {}});
                                }
                                catch (...)
                                {
                                    weights.pop_back();
                                    throw;
                                }
                                continue;
                            }
                            const auto* beta_reduction = model.beta_reduction ? &*model.beta_reduction : nullptr;
                            Reacting::eqmom_source_detail::BoussinesqSourceReceipts receipts;
                            auto result = accuracy > 0
                                ? Reacting::eqmom_source_detail::advance_substepped(*model.schema, state, start, batch,
                                      {.relative_tolerance = accuracy, .absolute_moment_tolerance = 0.}, stage_events,
                                      schedule, beta_reduction, false, &receipts)
                                : Reacting::eqmom_source_detail::advance_once(
                                      *model.schema, state, start, batch, {}, beta_reduction, false, &receipts);
                            if (!result.accepted())
                                throw std::runtime_error("Boussinesq EQMOM population source rejected: " + result.diagnostic);
                            apply_eqmom(owned, state, numbers, populationLedger, changes, substeps, receipts, result);
                        }
                    }
                    else if (accuracy > 0)
                    {
                        // Refine the whole local grid so all packets in this cell use one schedule.
                        // Only a completed grid can publish events to the shared step ledger.
                        const auto initialMaterial = materialEndpoints;
                        const auto initialCounts = countEndpoints;
                        const auto initialChanges = changes;
                        auto stages = d_population_substep_schedule.empty() ? std::size_t{1}
                                                                           : d_population_substep_schedule[owned];
                        for (;;)
                        {
                            std::vector<BubbleGasPhysics::MultispeciesPopulationPacket> packets;
                            try
                            {
                                double elapsed = 0.0;
                                for (std::size_t stage = 1; stage <= stages; ++stage)
                                {
                                    const auto end = dt * (static_cast<double>(stage) / static_cast<double>(stages));
                                    auto packet = advanceStage(elapsed, end - elapsed);
                                    if (!packet.transfers.empty())
                                        packets.push_back(std::move(packet));
                                    elapsed = end;
                                }
                            }
                            catch (const std::runtime_error&)
                            {
                                if (populationLedger.retries >= d_options.reaction_advance.maximumRetries ||
                                    stages > static_cast<std::size_t>(d_options.max_subcycles) / 2)
                                    throw;
                                ++populationLedger.retries;
                                stages *= 2;
                                changes = initialChanges;
                                materialEndpoints = initialMaterial;
                                countEndpoints = initialCounts;
                                state = populationInitial;
                                numbers = initialNumbers;
                                continue;
                            }
                            for (const auto& packet : packets)
                                recordInterphase(packet);
                            substeps = stages;
                            if (!d_population_substep_schedule.empty())
                                d_population_substep_schedule[owned] = stages;
                            break;
                        }
                    }
                    else
                    {
                        double elapsed = 0.0, next = dt;
                        while (elapsed < dt)
                        {
                            require(substeps < static_cast<std::size_t>(d_options.max_subcycles),
                                "Population local subcycle limit exceeded.");
                            double step = std::min(next, dt - elapsed);
                            std::size_t retries = 0;
                            for (;;)
                            {
                                try
                                {
                                    recordInterphase(advanceStage(elapsed, step));
                                    ++substeps;
                                    elapsed = step == dt - elapsed ? dt : elapsed + step;
                                    next = std::min(dt, 2 * step);
                                    break;
                                }
                                catch (const std::runtime_error&)
                                {
                                    if (retries++ >= d_options.reaction_advance.maximumRetries)
                                        throw;
                                    ++populationLedger.retries;
                                    step *= 0.5;
                                }
                            }
                        }
                    }
                    finalize_cell(owned, state, numbers, populationLedger, changes, substeps, bouss, detached);
                }
            };
        const auto report_failure = [&]() noexcept
        {
            if (event_capability && event_capability->report_failure && visiting < volumes.size())
                try { event_capability->report_failure(visiting); }
                catch (...) {}
        };
        if (prepared)
        {
            std::exception_ptr failure;
            try { visit(true); }
            catch (...) { failure = std::current_exception(); }

            std::atomic<std::size_t> cutoff{jobs.size()};
            node->run(weights, [&](std::size_t index) noexcept
            {
                if (index >= cutoff.load(std::memory_order_relaxed))
                    return;
                auto& job = jobs[index];
                try { job.result = Eqmom::evaluate_eqmom_preview(job.task); }
                catch (...)
                {
                    job.failure = std::current_exception();
                    auto limit = cutoff.load(std::memory_order_relaxed);
                    while (index < limit && !cutoff.compare_exchange_weak(limit, index, std::memory_order_relaxed))
                    {
                    }
                }
            });

            // Preparation can fail after a lower ordinal was admitted. Fold
            // those jobs first, including owner-side post-source validation.
            const auto prepared_ordinal = visiting;
            bool job_failed = false;
            for (auto& job : jobs)
            {
                visiting = job.owned;
                try
                {
                    if (job.failure)
                        std::rethrow_exception(job.failure);
                    std::size_t substeps = 0;
                    apply_eqmom(job.owned, job.task.stocks, job.numbers, job.ledger, job.changes,
                        substeps, job.result.receipts, job.result.advance);
                    finalize_cell(job.owned, job.task.stocks, job.numbers, job.ledger, job.changes,
                        substeps, std::optional<Reacting::BoussSourceAdvance>{}, true);
                }
                catch (...)
                {
                    failure = std::current_exception();
                    job_failed = true;
                    break;
                }
            }
            if (!job_failed)
                visiting = prepared_ordinal;
            if (failure)
                report_failure();
            node->finish(failure);
        }
        else
            collective_detail::collective_local_validation(*d_mesh, "Reacting joint species and population preview",
                [&]
                {
                    try { visit(false); }
                    catch (...)
                    {
                        report_failure();
                        throw;
                    }
                });
        collective_detail::collective_local_validation(*d_mesh, "Reacting species field publication", [&]
        {
            publish_species_states(candidates, volumes);
            for (std::size_t owned = 0; owned < volumes.size(); ++owned)
            {
                for (std::size_t p = 0; p < d_options.population_ids.size(); ++p)
                    mutable_population_number(d_options.population_ids[p]).owned_write_view()(owned, 0) =
                        candidateNumbers[owned][p].number / volumes[owned];
                if (eqmom && d_options.eqmom->beta_reduction && candidateNumbers[owned].front().number > 0)
                {
                    const auto cell = static_cast<local_ordinal_type>(owned);
                    const auto stored = cell_species_state(cell, volumes[owned]);
                    const double number = cell_population_numbers(cell, volumes[owned]).front().number;
                    Reacting::boussinesq_eqmom_detail::apply_beta_reduction(*d_options.eqmom, number,
                        stored.dispersedPopulations.front().amounts, d_eqmom_shapes[owned]);
                }
            }
        });
        reconstruct_species_derived(temperature);
        d_last_statistics.void_volume = global_integral(d_alpha_g);
        for (std::size_t owned = 0; owned < volumes.size(); ++owned)
        {
            const auto cell = static_cast<local_ordinal_type>(owned);
            d_source_alpha_reaction.owned_write_view()(owned, 0) = (d_alpha_g.value(cell) - transportedGas[owned]) / dt;
            d_species_material_source.owned_write_view()(owned, 0) =
                (d_alpha_l.value(cell) + d_alpha_g.value(cell) - transportedMaterial[owned]) / dt;
        }
        // Independent species closure includes internal stoichiometry and physical boundary withdrawals.
        for (const auto& species : catalog.species())
        {
            std::array<double, 3> local{}, global{};
            collective_detail::collective_local_validation(*d_mesh, "Reacting species closure input",
                [&]
                {
                    std::array<detail::CompensatedSum<double>, 3> sums;
                    for (std::size_t owned = 0; owned < volumes.size(); ++owned)
                    {
                        const auto& after = candidates[owned];
                        for (std::size_t p = 0; p < 4; ++p)
                        {
                            const auto phase = static_cast<P>(p);
                            sums[0] += before[owned].phase_amount(catalog, species.id, phase);
                            sums[1] += after.phase_amount(catalog, species.id, phase);
                            sums[2] +=
                                d_species_source_ledgers[owned].chemicalChange.phase_amount(catalog, species.id, phase);
                            sums[2] +=
                                d_species_source_ledgers[owned].externalChange.phase_amount(catalog, species.id, phase);
                            sums[2] +=
                                d_species_escape_ledgers[owned].externalChange.phase_amount(catalog, species.id, phase);
                        }
                    }
                    for (std::size_t i = 0; i < local.size(); ++i)
                        local[i] = narrow(sums[i].value());
                });
            Teuchos::reduceAll(
                *d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 3, local.data(), global.data());
            const double scale = std::max({std::abs(global[0]), std::abs(global[1]), std::abs(global[2])});
            require(
                std::abs((global[1] - global[0]) - global[2]) <= 4096 * std::numeric_limits<double>::epsilon() * scale,
                "Accepted multispecies source/transport/escape ledger does not close.");
        }
        publish_species_history(candidates, std::move(interphase_step), false, chemical_receipts);
        d_history_initialized = true;
        sync_all_fields();
        if constexpr (requires { d_transport_bubble_slip_volume_flux.sync_ghosts(); })
        {
            d_transport_bubble_slip_volume_flux.sync_ghosts();
            d_transport_bubble_carrier_volume_flux.sync_ghosts();
            d_transport_liquid_material_volume_flux.sync_ghosts();
        }
        collective_detail::collective_local_validation(*d_mesh, "Reacting accepted interval receipt",
            [&]
            {
                require(d_species_event_receipt.schema_fingerprint == catalog.fingerprint() &&
                            d_species_event_receipt.initialization_generation == d_species_generation &&
                            d_species_event_receipt.revision != std::numeric_limits<std::uint64_t>::max() &&
                            d_species_publication_nonce != std::numeric_limits<std::uint64_t>::max() &&
                            std::isfinite(time - dt) && time > time - dt,
                    "Reacting accepted interval receipt is invalid or exhausted.");
            });
        collective_detail::require_uniform_value(
            *d_mesh, d_species_event_receipt.revision, "Reacting accepted event revision");
        collective_detail::require_uniform_value(
            *d_mesh, d_species_publication_nonce, "Reacting publication nonce allocator");
        collective_detail::require_uniform_value(*d_mesh, time, "Reacting accepted interval end");
        collective_detail::require_uniform_value(*d_mesh, dt, "Reacting accepted interval duration");
        d_species_event_receipt = {true, d_species_event_receipt.revision + 1, d_species_generation,
            catalog.fingerprint(), time, dt, ++d_species_publication_nonce};
        d_liquid_transport_volume_receipt.event = d_species_event_receipt;
        number_escape.event = d_species_event_receipt;
        d_population_escape_receipt = std::move(number_escape);
        for (auto& job : jobs)
            if (job.task.schedule)
                d_eqmom_source_schedule[job.owned].leaves.swap(job.task.schedule->leaves);
    }
    catch (...)
    {
        restore(backup);
        throw;
    }
}
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto ReactingGasModel<Pack, MeshType>::evaluate_species_bubble_volume(
    scalar_type candidate_absolute_pressure_offset) const -> scalar_type
{
    validate_species_pressure_metadata(candidate_absolute_pressure_offset);
    detail::CompensatedSum<double> local;
    scalar_type local_volume{};
    collective_detail::collective_local_validation(*d_mesh, "Reacting candidate mixture bubble volume",
        [&]
        {
            if (!d_initial_state_initialized || !std::isfinite(candidate_absolute_pressure_offset))
                throw std::invalid_argument(
                    "Mixture volume evaluation requires initialized state and finite pressure offset.");
            const auto& catalog = d_options.reaction_mechanism->catalog();
            const auto owned_cells = d_mesh->num_owned_cells();
            const reacting_species_detail::OwnedSpeciesReadView species_view(*this, owned_cells);
            const reacting_species_detail::OwnedPopulationNumberReadView number_view(*this, owned_cells);
            const auto temperature = d_previous_temperature.owned_read_view();
            for (std::size_t owned = 0; owned < owned_cells; ++owned)
            {
                const auto cell = static_cast<local_ordinal_type>(owned);
                const double volume = d_mesh->cell_volume(cell);
                const auto state = species_view.state(owned, volume);
                auto environment = species_environment(cell, 0.0, temperature(owned, 0), volume);
                environment.absolutePressure = reacting_species_detail::shifted_pressure(
                    environment.absolutePressure, candidate_absolute_pressure_offset, d_absolute_pressure_offset);
                // Resolved inventory is stationary in this backend, but occupies
                // EOS volume just as it does in alpha_g and pressure validation.
                std::vector<double> resolved(catalog.species().size());
                for (std::size_t s = 0; s < resolved.size(); ++s)
                    resolved[s] = state.amount(catalog, catalog.species()[s].id, Reacting::SpeciesPhase::Resolved);
                if (reacting_species_detail::total(resolved) > 0)
                    local += reacting_species_detail::mass(catalog, resolved) /
                             d_options.gas_thermodynamics
                                 ->evaluate(environment.temperature, environment.absolutePressure,
                                     reacting_species_detail::composition(resolved))
                                 .density;
                const auto shapes = d_options.eqmom ? std::span(&d_eqmom_shapes.at(owned), 1)
                                                     : std::span<const Reacting::EqmomCompactShapeState>{};
                const auto conditions = population_conditions(
                    state, number_view.numbers(owned, volume), environment, shapes);
                for (std::size_t p = 0; p < conditions.size(); ++p)
                    if (reacting_species_detail::total(state.dispersedPopulations[p].amounts) > 0.0)
                        local += reacting_species_detail::mass(catalog, state.dispersedPopulations[p].amounts) /
                                 conditions[p].properties.density;
            }
            local_volume = reacting_species_detail::narrow(local.value());
        });
    return global_sum(local_volume);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::refresh_species_thermodynamics(scalar_type time, const field_type& temperature,
    const field_type& gauge_pressure, const velocity_field_type& velocity, const material_type& material)
{
    if (!species_enabled())
        throw std::logic_error("Species EOS refresh requires a general species schema.");
    initialize_state(time, temperature, gauge_pressure, velocity, material, false);
}
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
ReactingGasOptions ReactingGasModel<Pack, MeshType>::require_options(
    const SP<const mesh_type>& mesh, ReactingGasOptions options)
{
    collective_detail::collective_local_validation(
        *mesh, "Reacting model options", [&] { validate_reacting_gas_options(options); });
    collective_detail::require_uniform_value(
        *mesh, static_cast<int>(static_cast<bool>(options.reaction_mechanism)), "Reacting typed schema presence");
    collective_detail::require_uniform_value(*mesh, static_cast<int>(options.mode), "Reacting model selection");
    collective_detail::require_uniform_value(*mesh,
        static_cast<unsigned long long>(reacting_species_detail::configuration_signature(options)),
        "Reacting complete options/mechanism/property/source control-flow metadata");
    return options;
}
} // namespace SimpleFluid

#include "equations/ReactingSpeciesHistory.ipp"

#include "equations/ReactingSpeciesPressure.ipp"
