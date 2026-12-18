/**
 * @file PlanarALETransport.tcc
 * @brief Conservative temperature and gas transport on one planar-ALE trial.
 */

#include "equations/BoussinesqEqmomOptions.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/details/BoussinesqEqmomReduction.hh"
#include "equations/details/EqmomReplay.hh"
#include "materials/GasLiquidProperties.hh"
#include "solvers/details/ALEGasLeaderTrace.hh"
#include "solvers/details/coupling/PlanarALE.hh"
#include "utils/CompensatedSum.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace SimpleFluid
{

/** @brief Compare accepted-to-trial gas state before comparing successive correctors. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::capture_gas_state()
{
    collective_detail::collective_local_validation(*d_solver.d_mesh, "ALE accepted species/source state",
        [&]
        {
            if (coupler.species_surface_enabled())
            {
                gas_slots.emplace(coupler.d_reacting_gas_model->options().reaction_mechanism->catalog());
                if (detail::ale_species::gas_leader_trace_enabled())
                    gas_trace_corrector = 1;
            }
            previous_gas_state = GasReference::capture(gas_state_layout(), [&](auto& sink) { visit_gas_state(sink); });
        });
}

/** @brief Size the typed species convergence snapshot from the model's current schema. */
template<TpetraTypePack Pack>
detail::ale_species::SnapshotLayout MultiphysicsSolverCoupler<Pack>::PlanarALEStep::gas_state_layout() const
{
    if (!coupler.species_surface_enabled())
        return {};

    const auto& model = *coupler.d_reacting_gas_model;
    const auto& options = model.options();
    const auto& catalog = options.reaction_mechanism->catalog();
    const auto& slots = gas_slots.value();
    slots.require_catalog(catalog);
    const auto& events = model.species_step_events();
    const auto& subsets = model.species_subset_source_changes();
    detail::ale_species::PhaseOmissions omitted{slots.count()};
    if (omitted.liquid_only_species != 0)
    {
        for (const auto& event : events)
            omitted.nonliquid_events += slots.omit_event(catalog, event);
        for (const auto& subset : subsets)
            omitted.gas_subsets += slots.liquid_only(catalog, subset.species);
    }
    using detail::ale_species::SnapshotLayout;
    const auto owned = d_solver.d_mesh->num_owned_cells();
    const auto species = catalog.species().size();
    const auto populations = options.population_ids.size();
    if (!options.eqmom)
        return SnapshotLayout::typed(owned, species, populations, events.size(), subsets.size(), omitted);

    if (!options.eqmom->schema)
        throw std::invalid_argument("ALE EQMOM convergence requires a configured schema.");
    const auto& schema = *options.eqmom->schema;
    std::vector<detail::ale_species::SegmentScale> scales;
    scales.reserve(schema.segments().size());
    using enum Reacting::EqmomKernelKind;
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
    {
        const auto& segment = schema.segments()[r];
        if (segment.kernel != Beta && segment.kernel != ShiftedGamma)
            throw std::invalid_argument("Unknown ALE EQMOM kernel.");
        scales.push_back(
            {schema.moment_offset(r), schema.moment_width(r), segment.kernel == Beta, segment.upper_mass_kg});
    }
    return SnapshotLayout::typed(owned, species, populations, events.size(), subsets.size(), omitted,
        schema.total_moment_width(), schema.fingerprint(), options.eqmom->minimum_overlap_transfer_mass_kg, scales);
}

/** @brief Save the accepted shared temperature and carrier pressure for every transport replay. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::capture_eqmom_thermodynamic_state()
{
    if (!coupler.species_surface_enabled() || !coupler.d_reacting_gas_model->options().eqmom)
        return;
    const auto& gas = *coupler.d_reacting_gas_model;
    collective_detail::collective_local_validation(*d_solver.d_mesh, "ALE accepted EQMOM thermodynamic state",
        [&]
        {
            if (!std::same_as<Pack, DefaultTpetraTypes> || !gas.options().gas_thermodynamics)
                throw std::invalid_argument("ALE EQMOM requires native field storage and gas thermodynamics.");
            auto& plan = eqmom_transport.emplace();
            const auto cells = d_solver.d_mesh->num_owned_cells();
            plan.temperature.resize(cells);
            plan.pressure.resize(cells);
            if (gas.options().population_substep_relative_tolerance > 0)
                plan.source_schedule.resize(cells);
            const auto temperature = d_solver.temperature().owned_read_view();
            const auto pressure = gas.absolute_pressure().owned_read_view();
            for (std::size_t row = 0; row < cells; ++row)
            {
                const double accepted_temperature = temperature(row, 0);
                const double accepted_pressure = pressure(row, 0);
                if (!std::isfinite(accepted_temperature) || accepted_temperature <= 0. ||
                    !std::isfinite(accepted_pressure) || accepted_pressure <= 0.)
                    throw std::invalid_argument("Accepted ALE EQMOM temperature and pressure must be positive.");
                plan.temperature[row] = accepted_temperature;
                plan.pressure[row] = accepted_pressure;
            }
        });
}

/** @brief Visit authoritative inventory and feedback inputs in nonlinear convergence order. */
template<TpetraTypePack Pack>
template<class Sink>
void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::visit_gas_state(Sink& sink) const
{
    if (coupler.species_surface_enabled())
        detail::ale_species::visit_typed_gas_state(
            *coupler.d_reacting_gas_model, *d_solver.d_mesh, gas_slots.value(), sink);
}

/** @brief Advance conservative liquid energy while retaining its mass preview. */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::advance_temperature(TrialState& trial)
{
    // Temperature stores sensible energy in the transported liquid,
    // not in the bubble-displaced mixture volume.  Build the
    // conservative trial liquid-mass density on the candidate mesh
    // before assembling rho*cp*T at the new time level.
    {
        const auto mass_timing = d_solver.d_solver_timings.scope(SolverPhase::ALEMassPreview);
        if (coupler.species_surface_enabled())
        {
            trial.species_accounting.emplace(
                coupler.prepare_species_surface_preview(d_solver.d_time + time_step, time_step));
            trial.temperature_mass_preview.emplace(coupler.d_liquid_mass_inventory->previewSpeciesMass(
                coupler.d_reacting_gas_model->liquid_mass_density(),
                coupler.d_reacting_gas_model->pure_liquid_density(), trial.species_accounting->species_liquid_source,
                trial.species_accounting->species_liquid_outflow, &*coupler.d_active_ale));
        }
        else
            trial.temperature_mass_preview.emplace(
                coupler.d_liquid_mass_inventory->previewCellwiseAdvance(time_step, *coupler.d_mesh_relative_face_flux,
                    nullptr, nullptr, d_solver.d_problem.linear_options(), &*coupler.d_active_ale));
    }
    coupler.d_ale_temperature_density =
        &coupler.d_liquid_mass_inventory->trialCellMassInventory(*trial.temperature_mass_preview);
    if (trial.temperature_mass_preview->transportStatistics())
    {
        d_solver.d_last_step_statistics.add(*trial.temperature_mass_preview->transportStatistics());
    }
    try
    {
        if (coupler.d_thermal_participant)
            d_solver.temperature_equation().set_boundary_heat_flux_snapshot(
                coupler.d_thermal_participant->preview_trial(d_solver.d_mesh, *thermal_guess));
        coupler.advance_temperature_transport(time_step);
    }
    catch (...)
    {
        coupler.d_ale_temperature_density = nullptr;
        throw;
    }
    coupler.d_ale_temperature_density = nullptr;
}

/** @brief Transport the EQMOM family on the existing trial and publish its conservative packets. */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::advance_eqmom_transport(reacting_gas_model_type& gas,
    std::span<const Reacting::CellSpeciesState> before, std::span<const double> volumes,
    std::span<const real_t> old_volumes, field_type& number_escape)
    requires std::same_as<Pack, DefaultTpetraTypes>
{
    using Sum = detail::CompensatedSum<double>;
    using detail::binary64::product;
    const auto& mesh = *d_solver.d_mesh;
    const auto& carrier = d_solver.projected_face_fluxes();
    const auto& plan = *eqmom_transport;
    const auto& options = *gas.options().eqmom;
    const auto& schema = *options.schema;
    const auto& catalog = schema.catalog();
    const auto species_count = catalog.species().size();
    const auto axis = static_cast<std::size_t>(coupler.d_ale_boundary->axis());
    Reacting::EqmomSolverState state;
    Reacting::EqmomSolverOptions transport_options;
    std::vector<double> prescribed_surface_tension;
    field_type* population_number = nullptr;
    collective_detail::collective_local_validation(mesh, "ALE EQMOM native transport predecessor",
        [&]
        {
            if (before.size() != volumes.size() || before.size() != gas.d_eqmom_shapes.size() ||
                before.size() != plan.temperature.size() || old_volumes.size() < before.size() || accepted_step < 0)
                throw std::invalid_argument("ALE EQMOM transport state differs from its accepted owned layout.");
            state.binding.schema = options.schema;
            state.binding.gas = gas.options().gas_thermodynamics;
            state.time_s = accepted_time;
            state.step = static_cast<std::uint64_t>(accepted_step);
            state.cells.resize(before.size());
            population_number = &gas.mutable_population_number(schema.population());
            const auto& gas_options = gas.options();
            if (gas_options.surface_tension_mode == SurfaceTensionMode::External || gas_options.surface_tension > 0)
                prescribed_surface_tension.resize(before.size());
            std::vector<double> fractions(species_count);
            for (std::size_t row = 0; row < before.size(); ++row)
            {
                const auto cell = static_cast<local_ordinal_type>(row);
                const auto& family = before[row].dispersedPopulations.at(0);
                if (family.id != schema.population() || family.amounts.size() != species_count)
                    throw std::invalid_argument("ALE EQMOM transport population differs from its bound schema.");
                auto& stock = state.cells[row];
                stock.species_moles = family.amounts;
                stock.number = product({population_number->value(cell), old_volumes[row]});
                stock.shape = gas.d_eqmom_shapes[row];
                stock.temperature_seed_K = plan.temperature[row];
                stock.carrier_pressure_pa = plan.pressure[row];
                stock.velocity = d_solver.velocity().value(cell);
                Sum total_moles;
                for (const double amount : stock.species_moles)
                    total_moles += amount;
                const auto moles = total_moles.value();
                double sigma = 0.;
                if (!prescribed_surface_tension.empty())
                {
                    sigma = gas_liquid_properties::supplied_surface_tension(gas_options.surface_tension_mode,
                        gas_options.surface_tension, gas_options.surface_tension_correlation, stock.temperature_seed_K);
                    if (!std::isfinite(sigma) || sigma < 0.)
                        throw std::invalid_argument("ALE EQMOM surface tension must be finite and nonnegative.");
                    prescribed_surface_tension[row] = sigma;
                }
                if (moles > 0. && sigma == 0.)
                {
                    for (std::size_t s = 0; s < species_count; ++s)
                        fractions[s] = product({stock.species_moles[s]}, moles);
                    const auto eos =
                        state.binding.gas->evaluate(stock.temperature_seed_K, stock.carrier_pressure_pa, fractions);
                    const double mass = product({schema.scaled_mass(stock.species_moles), schema.mass_scale_kg()});
                    stock.internal_energy_J = product({mass, eos.internal_energy});
                    stock.advected_material_volume_m3 = product({mass}, eos.density);
                }
            }
            transport_options.scheme = Reacting::EqmomTransportScheme::KineticEuler;
            transport_options.slip = [&options, axis](const Reacting::EqmomSlipSample& sample, const auto&)
            {
                const double density = product({sample.point.physical_mass_kg}, sample.volume_m3);
                const double speed = options.slip_speed(sample.radius_m, sample.temperature_K, density);
                if (!std::isfinite(speed) || speed < 0.)
                    throw std::invalid_argument("ALE EQMOM terminal speed must be finite and nonnegative.");
                Reacting::EqmomVector slip{};
                slip.component(axis) = speed;
                return slip;
            };
        });
    auto preview = Reacting::eqmom_solver_detail::preview_planar_transport(carrier, state, *coupler.d_active_ale,
        plan.geometry, time_step, transport_options, true, prescribed_surface_tension,
        options.beta_reduction ? &*options.beta_reduction : nullptr);
    collective_detail::collective_local_validation(mesh, "ALE EQMOM transport publication",
        [&]
        {
            const Reacting::eqmom_transport_detail::EqmomExpandedLayout layout(schema);
            const auto& owned_faces = carrier.owned_face_ids();
            std::vector<Sum> escaped_count(volumes.size());
            std::vector<std::vector<Sum>> escaped_moles(species_count, std::vector<Sum>(volumes.size()));
            for (const auto row : preview.top_face_rows)
            {
                const auto cell = static_cast<std::size_t>(mesh.owner_cell(owned_faces.at(row)));
                const auto& packet = preview.transport.owned_faces.at(row).forward;
                for (std::size_t s = 0; s < species_count; ++s)
                    escaped_moles[s].at(cell) += packet.channels[s];
                for (std::size_t r = 0; r < schema.segments().size(); ++r)
                    escaped_count.at(cell) += packet.channels[layout.moment(r, 0)];
            }
            auto& carrier_flux = gas.d_transport_bubble_carrier_volume_flux;
            auto& slip_flux = gas.d_transport_bubble_slip_volume_flux;
            for (const auto face : owned_faces)
            {
                const auto& packet = preview.transport.owned_faces.at(carrier.owned_row(face));
                const double carrier_volume =
                    packet.forward.carrier_material_volume_m3 - packet.backward.carrier_material_volume_m3;
                Sum slip_volume;
                slip_volume += packet.forward.material_volume_m3;
                slip_volume += -packet.backward.material_volume_m3;
                slip_volume += -packet.forward.carrier_material_volume_m3;
                slip_volume += packet.backward.carrier_material_volume_m3;
                carrier_flux.set_owned_value(face, product({carrier_volume}, time_step));
                slip_flux.set_owned_value(face, product({slip_volume.value()}, time_step));
            }
            for (std::size_t row = 0; row < volumes.size(); ++row)
            {
                const auto cell = static_cast<local_ordinal_type>(row);
                auto& stock = preview.transport.state.cells[row];
                const double volume = volumes[row];
                population_number->set_owned_value(cell, product({stock.number}, volume));
                number_escape.set_owned_value(cell,
                    product({escaped_count[row].value()}, volume, detail::binary64::default_tolerance, time_step));
                for (auto& species : gas.d_species_fields)
                {
                    const auto s = catalog.index(species.id);
                    species.populations.front()->set_owned_value(cell, product({stock.species_moles[s]}, volume));
                    species.escape->set_owned_value(cell, product({escaped_moles[s][row].value()}, volume,
                                                              detail::binary64::default_tolerance, time_step));
                }
                if (options.beta_reduction && stock.number > 0)
                {
                    // Certify the handoff against the native stocks recovered
                    // from the fields after rounding to stored densities.
                    const auto stored = gas.cell_species_state(cell, volume);
                    const double stored_number = gas.cell_population_numbers(cell, volume).front().number;
                    Reacting::boussinesq_eqmom_detail::apply_beta_reduction(
                        options, stored_number, stored.dispersedPopulations.front().amounts, stock.shape);
                }
                gas.d_eqmom_shapes[row] = std::move(stock.shape);
            }
        });
    gas.d_transport_bubble_carrier_volume_flux.sync_ghosts();
    gas.d_transport_bubble_slip_volume_flux.sync_ghosts();
}

/** @brief Advance reacting_gas with trial temperature, pressure, and relative transport. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::advance_gas()
{
    if (coupler.d_reacting_gas_model && coupler.d_reacting_gas_model->enabled())
    {
        const auto pressure_mode = coupler.d_reacting_gas_model->options().pressure_mode;
        auto offset = static_cast<scalar_type>(coupler.d_free_surface_model->headspacePressure());
        if (pressure_mode == ReactingPressureMode::Reconstructed)
        {
            // The reacting reconstruction subtracts the gauge mean;
            // this offset therefore makes p_abs=p_h on the p_gauge=0 top.
            offset += coupler.volume_weighted_mean_pressure();
        }
        const bool typed = coupler.species_surface_enabled();
        if (typed)
            collective_detail::collective_local_validation(*d_solver.d_mesh, "ALE source event receipt",
                [&]
                {
                    coupler.d_species_surface_accounting.require_before_advance(
                        coupler.d_reacting_gas_model->species_event_receipt(), d_solver.d_time);
                });
        else
            coupler.d_reacting_gas_model->set_absolute_pressure_offset(offset);
        {
            const auto gas_timing = d_solver.d_solver_timings.scope(SolverPhase::Gas);
            auto& gas = *coupler.d_reacting_gas_model;
            const bool monitor_schedule = typed && gas.options().population_substep_relative_tolerance > 0;
            std::vector<std::size_t> previous_schedule;
            std::vector<Reacting::eqmom_source_detail::SubstepSchedule> previous_eqmom_schedule;
            if (monitor_schedule)
                collective_detail::collective_local_validation(*d_solver.d_mesh, "ALE previous population schedule",
                    [&]
                    {
                        if (eqmom_transport)
                            previous_eqmom_schedule = eqmom_transport->source_schedule;
                        else
                            previous_schedule = population_substeps;
                    });
            namespace Source = Reacting::eqmom_source_detail;
            Source::ReplayBatch batch{replay_guard.provisional, replay_guard.diff};
            if (replay_guard.enabled || replay_guard.diff)
                collective_detail::collective_local_validation(*d_solver.d_mesh, "ALE EQMOM replay storage",
                    [&]
                    {
                        batch.resize(previous_eqmom_schedule.size(),
                            replay_guard.enabled ? &replay_guard.previous_active : nullptr);
                    });
            const bool watching = !replay_guard.watched.empty();
            if (watching)
                batch.configure_watch(replay_guard.watched);
            const auto flush_watch = [&]
            {
                if (watching)
                    batch.flush_watch(accepted_step + 1, replay_guard.corrector,
                        d_solver.d_mesh->owned_cell_map()->getComm()->getRank());
            };
            std::exception_ptr provisional_error;
            gas.d_population_substep_schedule = population_substeps;
            if (eqmom_transport)
                gas.d_eqmom_source_schedule = eqmom_transport->source_schedule;
            try
            {
                if constexpr (std::same_as<Pack, DefaultTpetraTypes>)
                {
                    if (eqmom_transport)
                    {
                        collective_detail::collective_local_validation(*d_solver.d_mesh, "ALE EQMOM trial transport",
                            [&]
                            {
                                gas.d_eqmom_transport =
                                    [this, &gas](auto before, auto volumes, auto old_volumes, field_type& number_escape)
                                { advance_eqmom_transport(gas, before, volumes, old_volumes, number_escape); };
                            });
                    }
                }
                const auto advance = [&]
                {
                    coupler.d_reacting_gas_transport_driver->advance(d_solver.d_time + time_step, time_step,
                        typed ? *thermal_guess : d_solver.temperature(), d_solver.pressure(), d_solver.velocity(),
                        *coupler.d_mesh_relative_face_flux, d_solver.stored_material_properties(),
                        &*coupler.d_active_ale, coupler.d_free_surface_options.gravity_axis);
                };
                if (replay_guard.enabled || replay_guard.diff || watching)
                {
                    Source::ReplayScope scope(&gas, batch);
                    advance();
                }
                else
                    advance();
                flush_watch();
            }
            catch (...)
            {
                flush_watch();
                gas.d_eqmom_transport = nullptr;
                gas.d_eqmom_source_schedule = {};
                gas.d_population_substep_schedule = {};
                if (!replay_guard.provisional)
                    throw;
                provisional_error = std::current_exception();
            }
            gas.d_eqmom_transport = nullptr;
            gas.d_eqmom_source_schedule = {};
            gas.d_population_substep_schedule = {};
            const auto& comm = *d_solver.d_mesh->owned_cell_map()->getComm();
            if (replay_guard.provisional)
            {
                // A failure before reaching the source (for example a
                // transport configuration error) is not a replay failure.
                const unsigned long long local[]{batch.skipped(), batch.source_failed, bool(provisional_error),
                    previous_eqmom_schedule != eqmom_transport->source_schedule};
                unsigned long long global[4]{};
                Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 4, local, global);
                replay_guard.skipped = global[0];
                if (global[2] && !global[0] && !global[1])
                {
                    if (provisional_error)
                        std::rethrow_exception(provisional_error);
                    throw std::runtime_error("ALE gas advance failed on another rank before provisional replay.");
                }
                if (global[2] || global[3])
                {
                    eqmom_transport->source_schedule.swap(previous_eqmom_schedule);
                    if (replay_guard.trace && comm.getRank() == 0)
                        std::fprintf(stderr,
                            "ALE_REPLAY_RETRY step=%d corrector=%d discarded_skips=%llu source_failure=%d "
                            "grid_changed=%d\n",
                            accepted_step + 1, replay_guard.corrector, global[0], int(global[1] != 0),
                            int(global[3] != 0));
                    throw RetryCertified{};
                }
            }
            if (replay_guard.enabled)
                batch.complete();
            if (monitor_schedule)
            {
                const int local = eqmom_transport ? previous_eqmom_schedule != eqmom_transport->source_schedule
                                                  : previous_schedule != population_substeps;
                int changed = 0;
                Teuchos::reduceAll(
                    *d_solver.d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local, &changed);
                population_schedule_changed = changed != 0;
                if (changed && replay_guard.diff)
                    batch.trace_changes(comm, accepted_step + 1, replay_guard.corrector, previous_eqmom_schedule,
                        eqmom_transport->source_schedule);
            }
        }
        {
            const auto material_timing = d_solver.d_solver_timings.scope(SolverPhase::ALEMaterial);
            coupler.update_void_fraction_models(time_step);
        }
    }
}

/** @brief Capture next material coefficients and their normalized Picard residual. */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::evaluate_material_state(TrialState& trial)
{
    const auto phase_timing = d_solver.d_solver_timings.scope(SolverPhase::ALEMaterial);
    coupler.refresh_material_feedback(d_solver.d_time + time_step);
    trial.next_density_guess.resize(d_solver.d_mesh->num_owned_cells());
    trial.next_heat_capacity_guess.resize(d_solver.d_mesh->num_owned_cells());
    {
        const auto density = d_solver.stored_material_properties().density.owned_read_view();
        const auto heat_capacity = d_solver.stored_material_properties().specific_heat_capacity.owned_read_view();
        for (size_t owned = 0; owned < d_solver.d_mesh->num_owned_cells(); ++owned)
        {
            trial.next_density_guess[owned] = density(owned, 0);
            trial.next_heat_capacity_guess[owned] = heat_capacity(owned, 0);
        }
    }
    scalar_type local_material_state_residual{};
    for (size_t owned = 0; owned < d_solver.d_mesh->num_owned_cells(); ++owned)
    {
        const auto density_scale =
            std::max({scalar_type{1}, std::abs(density_guess[owned]), std::abs(trial.next_density_guess[owned])});
        const auto heat_capacity_scale = std::max(
            {scalar_type{1}, std::abs(heat_capacity_guess[owned]), std::abs(trial.next_heat_capacity_guess[owned])});
        local_material_state_residual = std::max(local_material_state_residual,
            std::max(std::abs(trial.next_density_guess[owned] - density_guess[owned]) / density_scale,
                std::abs(trial.next_heat_capacity_guess[owned] - heat_capacity_guess[owned]) / heat_capacity_scale));
    }
    trial.material_state_residual = {};
    Teuchos::reduceAll(*d_solver.d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1,
        &local_material_state_residual, &trial.material_state_residual);
}

/** @brief Capture next gas state and its normalized Picard residual. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::evaluate_gas_state(TrialState& trial)
{
    if (coupler.species_surface_enabled())
    {
        scalar_type local{};
        std::optional<detail::ale_species::SnapshotLeaders> leaders;
        if (gas_trace_corrector)
            leaders.emplace();
        collective_detail::collective_local_validation(*d_solver.d_mesh, "ALE full species/event convergence",
            [&]
            {
                trial.pending_gas_reference = GasReference::stage(
                    std::exchange(previous_gas_state, {}), gas_state_layout(),
                    [&](auto& sink) { visit_gas_state(sink); }, last_local_species, leaders ? &*leaders : nullptr);
                local = last_local_species.residual;
            });
        Teuchos::reduceAll(
            *d_solver.d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local, &trial.gas_state_residual);
        if (leaders)
            detail::ale_species::trace_gas_leaders(d_solver.d_mesh->owned_cell_map()->getComm()->getRank(),
                static_cast<long long>(accepted_step) + 1, gas_trace_corrector++, trial.gas_state_residual, *leaders);
        trial.gas_field_residual.fill(
            0); // The full-schema gate above is authoritative; no fixed-slot observation is retained.
        return;
    }
    const auto phase_timing = d_solver.d_solver_timings.scope(SolverPhase::ALEResidual);
    std::array<scalar_type, 1 + ALEConvergenceObservation::gas_field_count> local{}, global{};
    if (coupler.d_reacting_gas_model && coupler.d_reacting_gas_model->enabled() && !previous_gas_state.empty())
        local.fill(scalar_type{1});
    Teuchos::reduceAll(*d_solver.d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX,
        static_cast<int>(local.size()), local.data(), global.data());
    trial.gas_state_residual = global[0];
    std::copy(global.begin() + 1, global.end(), trial.gas_field_residual.begin());
}

} // namespace SimpleFluid
