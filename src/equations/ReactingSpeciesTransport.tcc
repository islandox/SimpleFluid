/** @file ReactingSpeciesTransport.tcc
 * @brief Species transport preflight, boundary budgets, and canonical volume fluxes.
 */
#include "equations/details/ReactingSpeciesAdvanceState.hh"

#include "FVM/ALEControlVolumeState.hh"
#include "equations/details/ReactingSpeciesArithmetic.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace SimpleFluid
{
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::validate_species_carrier(const SpeciesAdvanceInput& input)
{
    using reacting_species_detail::require;

    collective_detail::collective_local_validation(*d_mesh, "Bouss fixed carrier support",
        [&]
        {
            require(!d_options.bouss_reference || input.ale == nullptr,
                "Coordinated Bouss reference-volume source does not qualify ALE transport.");
            if (d_options.bouss_reference && d_options.bouss_sources->vapor &&
                !d_options.bouss_sources->vapor->walls.empty())
            {
                require(input.wall_heat && input.wall_heat->size() == d_mesh->num_owned_cells(),
                    "Wall-enabled finite vapor requires certified heat packets, including empty owners.");
                for (const auto& packet : *input.wall_heat)
                    require(packet.producer && packet.geometryEpoch == mesh_geometry_epoch(*d_mesh) &&
                                packet.configurationSignature ==
                                    Reacting::bouss_configuration_signature(
                                        *d_options.bouss_reference, *d_options.bouss_sources) &&
                                packet.intervalEnd == input.time && packet.duration == input.dt,
                        "Stale or foreign finite wall-heat owner/geometry/interval packet.");
            }
        });
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::prepare_species_predecessor(SpeciesAdvanceState& step_data)
{
    using reacting_species_detail::require;
    const auto time = step_data.input.time;
    const auto dt = step_data.input.dt;
    const auto& temperature = step_data.input.temperature;
    const auto& gauge_pressure = step_data.input.gauge_pressure;
    const auto& velocity = step_data.input.velocity;
    const auto& liquid_flux = step_data.input.liquid_flux;
    const auto ale = step_data.input.ale;
    auto& volumes = step_data.volumes;
    auto& before = step_data.before;
    auto& beforeNumbers = step_data.beforeNumbers;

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
    step_data.oldVolumes = ale ? ale->old_cell_volumes() : std::span<const real_t>{};
    const auto oldVolumes = step_data.oldVolumes;
    reconstruct_species_derived(temperature, oldVolumes);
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
    if (!d_species_transport_scratch)
        d_species_transport_scratch = std::make_unique<SpeciesTransportScratch>(d_mesh);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::prepare_species_escape(SpeciesAdvanceState& step_data)
{
    const auto& catalog = d_options.reaction_mechanism->catalog();
    const auto& liquid_flux = step_data.input.liquid_flux;
    auto& volumes = step_data.volumes;
    auto& before = step_data.before;
    auto& escapedEnergy = step_data.escapedEnergy;
    auto& escapedMass = step_data.escapedMass;
    auto& liquid_molar_packets = step_data.liquid_molar_packets;
    auto& liquid_packet_scratch = step_data.liquid_packet_scratch;

    d_species_escape_ledgers.resize(volumes.size());
    for (std::size_t owned = 0; owned < volumes.size(); ++owned)
    {
        d_species_escape_ledgers[owned] = {};
        d_species_escape_ledgers[owned].externalChange = reacting_species_detail::zero_like(before[owned]);
        d_species_escape_ledgers[owned].chemicalChange = reacting_species_detail::zero_like(before[owned]);
    }
    escapedEnergy.resize(volumes.size());
    escapedMass.resize(volumes.size());
    collective_detail::collective_local_validation(*d_mesh, "Liquid canonical packet workspace",
        [&]
        {
            liquid_molar_packets.resize(catalog.species().size());
            for (auto& species : liquid_molar_packets)
                species.resize(liquid_flux.owned_face_ids().size());
            liquid_packet_scratch = std::make_unique<face_flux_field_type>(d_mesh, "liquid_species_molar_packet");
        });
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
const ReactingSpeciesProperties* ReactingGasModel<Pack, MeshType>::species_property(Reacting::SpeciesId id) const
{
    for (const auto& property : d_options.species_properties)
        if (property.species == id)
            return &property;
    return nullptr;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::record_escape(SpeciesAdvanceState& step_data, Reacting::SpeciesId id,
    Reacting::SpeciesPhase phase, std::string_view population, const field_type& rates)
{
    using reacting_species_detail::require;
    const auto& catalog = d_options.reaction_mechanism->catalog();
    const auto dt = step_data.input.dt;
    const auto& velocity = step_data.input.velocity;
    auto& volumes = step_data.volumes;
    auto& escapedMass = step_data.escapedMass;

    collective_detail::collective_local_validation(*d_mesh, "Reacting species boundary budgets",
        [&]
        {
            const auto* property = species_property(id);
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
                const double mass = detail::binary64::product({amount, catalog.species()[catalog.index(id)].molarMass});
                Reacting::ExternalSpeciesTransfer event{"physical boundary", id, phase, -amount, -mass, 0.0,
                    {-mass * velocity_view(owned, 0), -mass * velocity_view(owned, 1), -mass * velocity_view(owned, 2)},
                    std::string(population)};
                ledger.externalTransfers.push_back(event);
                escapedMass[owned] += event.mass;
                // A given species/compartment is transported once, so no endpoint subtraction is needed.
                if (population.empty())
                    ledger.externalChange
                        .amounts[static_cast<std::size_t>(phase) * catalog.species().size() + catalog.index(id)] =
                        -amount;
                else
                {
                    const auto found = std::ranges::find(d_options.population_ids, population);
                    ledger.externalChange.dispersedPopulations[found - d_options.population_ids.begin()]
                        .amounts[catalog.index(id)] = -amount;
                }
            }
        });
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::record_number_escape(
    SpeciesAdvanceState& step_data, std::size_t p, const field_type& escape_field)
{
    using reacting_species_detail::narrow;
    using reacting_species_detail::require;
    const auto dt = step_data.input.dt;
    auto& volumes = step_data.volumes;
    auto& local_number_escape = step_data.local_number_escape;

    collective_detail::collective_local_validation(*d_mesh, "Population number boundary packet",
        [&]
        {
            detail::CompensatedSum<double> escaped;
            const auto rates = escape_field.owned_read_view();
            for (std::size_t owned = 0; owned < volumes.size(); ++owned)
            {
                const double rate = rates(owned, 0);
                require(std::isfinite(rate) && rate >= 0, "Population escape rate must be finite/nonnegative.");
                escaped.append(detail::binary64::product_terms({rate, volumes[owned], dt}));
            }
            local_number_escape[p] = narrow(escaped.value());
            require(local_number_escape[p] >= 0, "Population escaped number must be nonnegative.");
        });
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::prepare_species_diffusivity(
    const SpeciesAdvanceState& step_data, Reacting::SpeciesId id)
{
    using reacting_species_detail::require;
    const auto& catalog = d_options.reaction_mechanism->catalog();
    const auto time = step_data.input.time;
    const auto dt = step_data.input.dt;
    const auto& temperature = step_data.input.temperature;
    const auto ale = step_data.input.ale;
    const auto oldVolumes = step_data.oldVolumes;
    auto& volumes = step_data.volumes;
    auto& before = step_data.before;

    const auto* property = species_property(id);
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
                const double value = property
                                         ? (property->diffusivity_provider ? property->diffusivity_provider(context)
                                                                           : property->diffusivity)
                                         : 0.0;
                require(std::isfinite(value) && value >= 0.0, "Supplied species diffusivity is invalid.");
                d_species_diffusivity.owned_write_view()(owned, 0) = value;
            }
        });
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::prepare_species_carriers(SpeciesAdvanceState& step_data)
{
    using reacting_species_detail::require;
    auto& workspace = *d_species_transport_scratch;
    const auto time = step_data.input.time;
    const auto dt = step_data.input.dt;
    const auto& temperature = step_data.input.temperature;
    const auto& liquid_flux = step_data.input.liquid_flux;
    const auto& material = step_data.input.material;
    const auto ale = step_data.input.ale;
    const auto axis = step_data.input.axis;
    const auto oldVolumes = step_data.oldVolumes;
    auto& volumes = step_data.volumes;
    auto& before = step_data.before;
    auto& beforeNumbers = step_data.beforeNumbers;
    auto& number_escape = step_data.number_escape;
    auto& local_number_escape = step_data.local_number_escape;
    auto& global_number_escape = step_data.global_number_escape;

    if (d_options.batched_species_transport)
        for (const auto& species : d_species_fields)
            prepare_species_diffusivity(step_data, species.id);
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
    step_data.eqmom = static_cast<bool>(d_options.eqmom);
    if (!step_data.eqmom)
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

    step_data.explicit_populations =
        (d_options.population_advection_scheme == PopulationAdvectionScheme::ExplicitSspRk2Mc);
    if (!step_data.eqmom && (d_options.batched_species_transport || step_data.explicit_populations))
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
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::advance_explicit_species_populations(SpeciesAdvanceState& step_data)
{
    using P = Reacting::SpeciesPhase;
    auto& workspace = *d_species_transport_scratch;
    const auto dt = step_data.input.dt;
    const auto ale = step_data.input.ale;
    const auto oldVolumes = step_data.oldVolumes;
    auto& volumes = step_data.volumes;
    auto& before = step_data.before;
    const auto eqmom = step_data.eqmom;
    const auto explicit_populations = step_data.explicit_populations;

    if (eqmom)
    {
        d_eqmom_transport(before, volumes, oldVolumes, d_escape_number_rate);
        record_number_escape(step_data, 0, d_escape_number_rate);
        for (const auto& species : d_species_fields)
            record_escape(step_data, species.id, P::Dispersed, d_options.population_ids.front(), *species.escape);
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
            record_number_escape(step_data, p, d_escape_number_rate);
            for (auto& species : d_species_fields)
            {
                record_escape(step_data, species.id, P::Dispersed, id, *species.escape);
            }
        }
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::complete_species_escape(SpeciesAdvanceState& step_data)
{
    using reacting_species_detail::narrow;
    using reacting_species_detail::require;
    const auto& catalog = d_options.reaction_mechanism->catalog();
    const auto time = step_data.input.time;
    const auto dt = step_data.input.dt;
    const auto& temperature = step_data.input.temperature;
    auto& volumes = step_data.volumes;
    auto& escapedEnergy = step_data.escapedEnergy;
    auto& number_escape = step_data.number_escape;
    auto& local_number_escape = step_data.local_number_escape;
    auto& global_number_escape = step_data.global_number_escape;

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
                const auto environment = species_environment(cell, time - dt, temperature.value(cell), volumes[owned]);
                const Reacting::ReactionContext context{catalog, state, environment};
                std::array<detail::CompensatedSum<double>, 3> momentum;
                for (auto& event : d_species_escape_ledgers[owned].externalTransfers)
                {
                    const auto* property = species_property(event.species);
                    const double enthalpy = property->carried_molar_enthalpy(context, event.phase, event.population);
                    require(std::isfinite(enthalpy), "Supplied boundary species enthalpy is invalid.");
                    event.energy = detail::binary64::product({event.moles, enthalpy});
                    escapedEnergy[owned] += event.energy;
                    for (std::size_t component = 0; component < 3; ++component)
                        momentum[component] += event.momentum[component];
                }
                for (std::size_t component = 0; component < 3; ++component)
                    d_species_escape_ledgers[owned].externalMomentum[component] = narrow(momentum[component].value());
            }
        });
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::certify_liquid_volume_flux(const SpeciesAdvanceState& step_data)
{
    using reacting_species_detail::narrow;
    using reacting_species_detail::require;
    using P = Reacting::SpeciesPhase;
    const auto& catalog = d_options.reaction_mechanism->catalog();
    const auto& liquid_flux = step_data.input.liquid_flux;
    auto& volumes = step_data.volumes;
    auto& liquid_molar_packets = step_data.liquid_molar_packets;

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
                const auto density = reacting_species_detail::liquid_density(d_options,
                    d_previous_temperature.local_value(donor), d_absolute_pressure.local_value(donor), concentration);
                const double packet = detail::binary64::product({mass_rate.value()}, density);
                require((carrier > 0 && packet >= 0) || (carrier < 0 && packet <= 0),
                    "Liquid material-volume packet changed canonical orientation.");
                d_transport_liquid_material_volume_flux.owned_write_view()(
                    d_transport_liquid_material_volume_flux.owned_row(face), 0) = packet;
            }
        });
    Teuchos::reduceAll(
        *d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_incomplete_carrier, &incomplete_carrier);
    d_liquid_transport_volume_receipt = {{}, mesh_geometry_epoch(*d_mesh), incomplete_carrier == 0};
    if constexpr (requires { d_transport_liquid_material_volume_flux.sync_ghosts(); })
        d_transport_liquid_material_volume_flux.sync_ghosts();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::record_population_volume_flux(const SpeciesAdvanceState& step_data)
{
    const auto& liquid_flux = step_data.input.liquid_flux;
    const auto axis = step_data.input.axis;
    const auto eqmom = step_data.eqmom;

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
}

} // namespace SimpleFluid
