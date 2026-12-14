/** @file ReactingSpeciesFields.tcc
 * @brief Schema-indexed species fields, initialization, and constitutive queries.
 */
#include "equations/details/ReactingSpeciesArithmetic.hh"

#include "MoM/details/EqmomPopulationStepper.hh"
#include "equations/BoussinesqEqmomOptions.hh"
#include "equations/BubblePopulationKinetics.hh"
#include "equations/details/BoussinesqEqmomGeometry.hh"
#include "equations/details/BoussinesqEqmomReduction.hh"
#include "geometry/MeshConcepts.hh"
#include "materials/GasLiquidProperties.hh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace SimpleFluid
{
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
