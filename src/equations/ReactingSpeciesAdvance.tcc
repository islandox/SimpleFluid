/** @file ReactingSpeciesAdvance.tcc
 * @brief Reacting species transaction and finite-volume transport dispatch.
 */
#include "equations/details/ReactingSpeciesAdvanceState.hh"

#include "geometry/GeometryExecutionGuard.hh"

#include <memory>
#include <vector>

namespace SimpleFluid
{
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
template<class Transport>
void ReactingGasModel<Pack, MeshType>::advance_species_fields(Transport& transport, scalar_type time, scalar_type dt,
    const field_type& temperature, const field_type& gauge_pressure, const velocity_field_type& velocity,
    const face_flux_field_type& liquid_flux, const material_type& material, const FVM::ALEControlVolumeState* ale,
    Dimension axis, const std::vector<Reacting::BoussWallHeatBudget>* wall_heat)
{
    const SpeciesAdvanceInput input{
        time, dt, temperature, gauge_pressure, velocity, liquid_flux, material, ale, axis, wall_heat};
    validate_species_carrier(input);
    const auto backup = snapshot();
    try
    {
        using Execution = decltype(acquire_mesh_execution(*d_mesh));
        std::unique_ptr<Execution> execution;
        collective_detail::collective_local_validation(*d_mesh, "Reacting species geometry execution",
            [&] { execution.reset(new Execution(acquire_mesh_execution(*d_mesh))); });
        SpeciesAdvanceState step_data{input};
        prepare_species_predecessor(step_data);
        transport.begin_stage();
        prepare_species_escape(step_data);
        prepare_species_carriers(step_data);
        if (d_options.batched_species_transport)
            advance_batched_species_transport(transport, step_data);
        else
            advance_scalar_species_transport(transport, step_data);
        advance_explicit_species_populations(step_data);
        complete_species_escape(step_data);
        certify_liquid_volume_flux(step_data);
        record_population_volume_flux(step_data);
        prepare_species_candidates(step_data);
        preview_species_sources(step_data);
        publish_species_candidates(step_data);
        check_species_closure(step_data);
        accept_species_advance(step_data);
    }
    catch (...)
    {
        restore(backup);
        throw;
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
template<class Transport>
void ReactingGasModel<Pack, MeshType>::advance_batched_species_transport(
    Transport& transport, SpeciesAdvanceState& step_data)
{
    using P = Reacting::SpeciesPhase;
    const auto& catalog = d_options.reaction_mechanism->catalog();
    auto& workspace = *d_species_transport_scratch;
    const auto dt = step_data.input.dt;
    const auto& liquid_flux = step_data.input.liquid_flux;
    const auto ale = step_data.input.ale;
    const auto axis = step_data.input.axis;
    auto& liquid_molar_packets = step_data.liquid_molar_packets;
    const auto eqmom = step_data.eqmom;
    const auto explicit_populations = step_data.explicit_populations;

    prepare_transport_flux(workspace.liquid_clamped_flux, liquid_flux, nullptr, axis);

    const auto stage_epoch = ++workspace.coefficient_epoch;
    const auto& liquid = workspace.liquid_clamped_flux;
    const auto& zero = workspace.zero_flux;
    const bool advect_dissolved = d_options.solution_transport == ReactingTransportMode::Advective;
    const auto& dissolved = advect_dissolved ? liquid : zero;
    const auto dissolved_epoch = advect_dissolved ? stage_epoch : std::uint64_t{1};
    std::vector<CarrierColumnRequest> columns;
    columns.reserve(3 * d_species_fields.size() + d_options.population_ids.size() * (1 + d_species_fields.size()));

    for (auto& species : d_species_fields)
    {
        const auto species_idx = catalog.index(species.id);
        columns.push_back({BatchedColumnTarget{.field = species.phases[0].get(),
                               .escape_target = species.escape.get(),
                               .work_lane = 0,
                               .species_index = species_idx,
                               .liquid_weighted = true,
                               .record_escape = true,
                               .escape_phase = P::Liquid,
                               .accumulate_liquid_packet = true},
            "liquid", liquid, stage_epoch});
        columns.push_back({BatchedColumnTarget{.field = species.phases[1].get(),
                               .escape_target = species.escape.get(),
                               .work_lane = 0,
                               .species_index = species_idx,
                               .liquid_weighted = true,
                               .record_escape = true,
                               .escape_phase = P::Dissolved,
                               .accumulate_liquid_packet = true},
            "dissolved", dissolved, dissolved_epoch});
    }
    for (auto& species : d_species_fields)
    {
        columns.push_back({BatchedColumnTarget{.field = species.phases[3].get(),
                               .escape_target = species.escape.get(),
                               .work_lane = 4,
                               .species_index = catalog.index(species.id),
                               .escape_phase = P::Resolved},
            "resolved", zero, 1});
    }

    if (!eqmom && !explicit_populations)
    {
        for (std::size_t p = 0; p < d_options.population_ids.size(); ++p)
        {
            const auto& id = d_options.population_ids[p];
            const auto& flux = *workspace.population_fluxes[p];
            columns.push_back({BatchedColumnTarget{.field = &mutable_population_number(id),
                                   .escape_target = &d_escape_number_rate,
                                   .work_lane = 1,
                                   .species_index = p,
                                   .is_population_number = true,
                                   .record_escape = true,
                                   .escape_phase = P::Dispersed,
                                   .escape_population = id},
                "number", flux, stage_epoch});
            for (auto& species : d_species_fields)
            {
                columns.push_back({BatchedColumnTarget{.field = species.populations[p].get(),
                                       .escape_target = species.escape.get(),
                                       .work_lane = 2,
                                       .species_index = catalog.index(species.id),
                                       .record_escape = true,
                                       .escape_phase = P::Dispersed,
                                       .escape_population = id},
                    id, flux, stage_epoch});
            }
        }
    }

    const auto escape_recorder = [&](const BatchedColumnTarget& target, const field_type& escape_field)
    {
        if (target.is_population_number)
        {
            record_number_escape(step_data, target.species_index, escape_field);
            return;
        }
        if (target.record_escape)
        {
            record_escape(step_data, catalog.species()[target.species_index].id, target.escape_phase,
                target.escape_population, escape_field);
        }
    };

    transport.transport_grouped(columns, stage_epoch, dt, ale, liquid_molar_packets, escape_recorder);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
template<class Transport>
void ReactingGasModel<Pack, MeshType>::advance_scalar_species_transport(
    Transport& transport, SpeciesAdvanceState& step_data)
{
    using P = Reacting::SpeciesPhase;
    const auto& catalog = d_options.reaction_mechanism->catalog();
    auto& workspace = *d_species_transport_scratch;
    const auto dt = step_data.input.dt;
    const auto& liquid_flux = step_data.input.liquid_flux;
    const auto ale = step_data.input.ale;
    const auto axis = step_data.input.axis;
    const auto oldVolumes = step_data.oldVolumes;
    auto& liquid_molar_packets = step_data.liquid_molar_packets;
    auto& liquid_packet_scratch = step_data.liquid_packet_scratch;
    const auto eqmom = step_data.eqmom;
    const auto explicit_populations = step_data.explicit_populations;

    face_flux_field_type* active_liquid_packet = nullptr;
    const auto transport_one = [&](field_type& field, field_type& escape, const face_flux_field_type& flux,
                                   field_type* slip, bool liquid_weighted, ScalarTransportRole role)
    {
        escape.put_scalar(0.0);
        if (active_liquid_packet)
            active_liquid_packet->put_scalar(0.0);
        if (global_integral(field, oldVolumes) == scalar_type{})
        {
            field.put_scalar(0.0);
            return;
        }
        // Film diffusivity does not enable an unclosed bulk mass/energy diffusion model.
        transport.transport_scalar(
            {field, dt, flux, slip, liquid_weighted, escape, ale, axis, role, nullptr, active_liquid_packet});
    };
    for (auto& species : d_species_fields)
    {
        prepare_species_diffusivity(step_data, species.id);
        active_liquid_packet = liquid_packet_scratch.get();
        transport_one(*species.phases[0], *species.escape, liquid_flux, nullptr, true, ScalarTransportRole::Liquid);
        record_escape(step_data, species.id, P::Liquid, {}, *species.escape);
        const auto species_index = catalog.index(species.id);
        for (const auto face : liquid_packet_scratch->owned_face_ids())
            liquid_molar_packets[species_index][liquid_packet_scratch->owned_row(face)] +=
                liquid_packet_scratch->value(face);
        const auto& dissolvedFlux =
            d_options.solution_transport == ReactingTransportMode::Advective ? liquid_flux : workspace.zero_flux;
        transport_one(*species.phases[1], *species.escape, dissolvedFlux, nullptr, true, ScalarTransportRole::Liquid);
        record_escape(step_data, species.id, P::Dissolved, {}, *species.escape);
        for (const auto face : liquid_packet_scratch->owned_face_ids())
            liquid_molar_packets[species_index][liquid_packet_scratch->owned_row(face)] +=
                liquid_packet_scratch->value(face);
        active_liquid_packet = nullptr;
        // This dispersed-bubble backend declares a stationary resolved compartment.
        // Its zero carrier still needs conservative accepted-old/trial-new ALE storage.
        // Advecting resolved interfaces are owned by the VoF phase-flux backend.
        transport_one(
            *species.phases[3], *species.escape, workspace.zero_flux, nullptr, false, ScalarTransportRole::Resolved);
    }
    if (!eqmom && !explicit_populations)
    {
        for (std::size_t p = 0; p < d_options.population_ids.size(); ++p)
        {
            const auto& id = d_options.population_ids[p];
            auto& slip = *d_population_slip_fields[p];
            slip.sync_ghosts();
            transport.begin_scalar_population();
            transport_one(mutable_population_number(id), d_escape_number_rate, liquid_flux, &slip, false,
                ScalarTransportRole::PopulationNumber);
            record_number_escape(step_data, p, d_escape_number_rate);
            for (auto& species : d_species_fields)
            {
                transport_one(*species.populations[p], *species.escape, liquid_flux, &slip, false,
                    ScalarTransportRole::PopulationSpecies);
                record_escape(step_data, species.id, P::Dispersed, id, *species.escape);
            }
        }
    }
}

} // namespace SimpleFluid
