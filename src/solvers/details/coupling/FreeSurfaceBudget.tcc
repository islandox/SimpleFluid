/**
 * @file FreeSurfaceBudget.tcc
 * @brief Solution inventories, headspace updates and accepted level publication.
 */

#include "equations/CollectiveValidation.hh"
#include "equations/SpeciesInventoryHistory.hh"
#include "solvers/FieldStateTransaction.hh"
#include "solvers/MultiphysicsSolverCoupler.hh"

#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>

namespace SimpleFluid
{

/** @brief Evaluate pure liquid density without reusing a void mixture. */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::pure_liquid_density(local_ordinal_type cell_lid) const -> scalar_type
{
    if (d_material_feedback_model)
    {
        const auto density_mode = d_material_feedback_model->options().density_mode;
        if (density_mode == DensityFeedbackMode::BoussinesqVoid || density_mode == DensityFeedbackMode::Mixture)
        {
            return d_material_feedback_model->pure_liquid_density(d_solver->temperature().value(cell_lid));
        }
    }
    return d_solver->stored_material_properties().density.value(cell_lid);
}

/** @brief Return the configured headspace temperature for one closure. */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::headspace_temperature(scalar_type time) const -> scalar_type
{
    const auto& options = d_free_surface_options.headspace;
    if (options.temperature_mode == HeadspaceTemperatureMode::Fixed)
    {
        return options.initial_temperature;
    }
    if (options.temperature_mode == HeadspaceTemperatureMode::Prescribed)
    {
        return prescribed_headspace_temperature(options, time);
    }
    if (options.temperature_mode == HeadspaceTemperatureMode::External)
    {
        std::optional<scalar_type> supplied;
        collective_detail::collective_local_validation(*d_solver->d_mesh, "External headspace temperature",
            [&]
            {
                if (!d_thermal_participant)
                    throw std::invalid_argument("External headspace temperature has no thermal owner.");
                supplied = d_thermal_participant->trial_cavity_temperature();
                if (!supplied || !std::isfinite(*supplied) || *supplied <= scalar_type{})
                    throw std::invalid_argument(
                        "Thermal participant must supply a finite positive cavity temperature.");
            });
        scalar_type low{}, high{};
        Teuchos::reduceAll(*d_solver->d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MIN, 1, &*supplied, &low);
        Teuchos::reduceAll(*d_solver->d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &*supplied, &high);
        if (low != high)
            throw std::invalid_argument("External cavity temperature must agree on every mesh rank.");
        return *supplied;
    }

    scalar_type local_temperature_volume{};
    scalar_type local_volume{};
    for (size_t owned = 0; owned < d_solver->d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid = static_cast<local_ordinal_type>(owned);
        const auto volume = static_cast<scalar_type>(d_solver->d_mesh->cell_volume(cell_lid));
        local_temperature_volume += d_solver->temperature().value(cell_lid) * volume;
        local_volume += volume;
    }
    scalar_type local_values[]{local_temperature_volume, local_volume};
    scalar_type global_values[2]{};
    Teuchos::reduceAll(
        *d_solver->d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 2, local_values, global_values);
    if (!(global_values[1] > scalar_type{}) || !std::isfinite(global_values[0]))
    {
        throw std::runtime_error("Bulk-liquid headspace temperature requires finite temperature "
                                 "and positive global mesh volume.");
    }
    const auto average = global_values[0] / global_values[1];
    if (!std::isfinite(average) || average <= scalar_type{})
    {
        throw std::runtime_error("Bulk-liquid headspace temperature must be finite and positive.");
    }
    return average;
}

/** @brief Integrate the authoritative scalar void over owned cells. */
template<TpetraTypePack Pack> auto MultiphysicsSolverCoupler<Pack>::scalar_void_volume() const -> scalar_type
{
    if (!d_scalar_void_fraction_model)
    {
        return {};
    }
    scalar_type local_volume{};
    for (size_t owned = 0; owned < d_solver->d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid = static_cast<local_ordinal_type>(owned);
        local_volume += d_scalar_void_fraction_model->alpha_g().value(cell_lid) *
                        static_cast<scalar_type>(d_solver->d_mesh->cell_volume(cell_lid));
    }
    scalar_type global_volume{};
    Teuchos::reduceAll(
        *d_solver->d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_volume, &global_volume);
    return global_volume;
}

/** @brief Assemble callbacks and conservative gas compartments. */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::make_free_surface_update(
    scalar_type time, bool initializing, const FreeSurfaceAccountingPreview* preview) -> FreeSurfaceUpdate
{
    if (!d_liquid_mass_inventory || !d_free_surface_model)
    {
        throw std::logic_error("Free-surface update requires both model and liquid inventory.");
    }

    FreeSurfaceUpdate update;
    const bool use_mean_pressure_shift =
        d_free_surface_options.mode == FreeSurfaceMode::PlanarALE &&
        d_reacting_gas_model && d_reacting_gas_model->enabled() &&
        d_reacting_gas_model->options().pressure_mode == ReactingPressureMode::Reconstructed;
    const scalar_type mean_pressure_shift =
        use_mean_pressure_shift ? volume_weighted_mean_pressure() : scalar_type{};
    const auto liquid_volume = preview ? preview->liquid.liquid_volume : d_liquid_mass_inventory->liquidVolume();
    if (species_surface_enabled())
        update.liquid_volume_at_pressure = [this, mean_pressure_shift](real_t pressure)
        {
            return static_cast<real_t>(d_reacting_gas_model->evaluate_liquid_volume(
                static_cast<scalar_type>(pressure) + mean_pressure_shift));
        };
    else
        update.liquid_volume_at_pressure = [liquid_volume](real_t) { return static_cast<real_t>(liquid_volume); };
    update.liquid_volume_deficit = preview ? static_cast<real_t>(preview->liquid_volume_deficit) : real_t{};
    update.bubble_volume_at_pressure = [this, mean_pressure_shift](real_t pressure)
    {
        if (d_reacting_gas_model && d_reacting_gas_model->enabled() &&
            d_reacting_gas_model->supplies_void_fraction())
        {
            const auto pressure_mode = d_reacting_gas_model->options().pressure_mode;
            if (pressure_mode != ReactingPressureMode::Constant &&
                pressure_mode != ReactingPressureMode::Reconstructed)
            {
                throw std::logic_error("Planar free-surface bubble closure requires constant or "
                                       "reconstructed reacting pressure.");
            }
            const auto pressure_offset = static_cast<scalar_type>(pressure) + mean_pressure_shift;
            return static_cast<real_t>(d_reacting_gas_model->evaluate_submerged_bubble_volume(pressure_offset));
        }
        if (d_boiling_source_model && d_boiling_source_model->enabled())
        {
            return static_cast<real_t>(d_boiling_source_model->global_submerged_steam_volume());
        }
        return real_t{};
    };

    if (d_reacting_gas_model && d_reacting_gas_model->enabled() && d_reacting_gas_model->supplies_void_fraction())
    {
        if (species_surface_enabled())
        {
            if (!initializing && (!preview || !preview->species || !preview->species_gas))
                throw std::logic_error("An accepted typed surface step requires its exact event receipt preview.");
            const auto typed = initializing ? prepare_species_surface_preview(time, scalar_type{}, true) : *preview;
            update.gas = *typed.species_gas;
            update.minimum_valid_absolute_pressure = d_reacting_gas_model->minimum_valid_absolute_pressure_offset();
            if (use_mean_pressure_shift)
                update.minimum_valid_absolute_pressure -= mean_pressure_shift;
            update.headspace_temperature = headspace_temperature(time);
            update.time = time;
            update.time_step = initializing ? real_t{} : d_solver->time_step();
            return update;
        }
    }
    update.headspace_temperature = headspace_temperature(time);
    update.time = time;
    update.time_step = initializing ? real_t{} : static_cast<real_t>(d_solver->d_problem.time_options().time_step);
    return update;
}

/** Pure collective current gas-subset inventory. All species/population identities
 * come from the immutable schema; no reserved gas slot or phase renormalization.
 */
template<TpetraTypePack Pack>
FreeSurfaceGasInventory MultiphysicsSolverCoupler<Pack>::current_species_surface_inventory() const
{
    const auto& mesh = *d_solver->d_mesh;
    const auto& options = d_reacting_gas_model->options();
    const auto& catalog = options.reaction_mechanism->catalog();
    const auto ns = catalog.species().size(), stride = std::size_t{2} + options.population_ids.size();
    std::vector<detail::surface_species::Sum> sums;
    std::vector<scalar_type> local, global;
    collective_detail::collective_local_validation(mesh, "Species surface inventory reduction",
        [&]
        {
            if (ns > std::size_t(std::numeric_limits<int>::max()) / stride)
                throw std::invalid_argument("Species surface reduction exceeds MPI ordinal range.");
            sums.resize(ns * stride);
            const auto owned_cells = mesh.num_owned_cells();
            const reacting_species_detail::OwnedSpeciesReadView species_view(*d_reacting_gas_model, owned_cells);
            for (std::size_t owned = 0; owned < owned_cells; ++owned)
            {
                const auto cell = static_cast<local_ordinal_type>(owned);
                const auto state = species_view.state(owned, mesh.cell_volume(cell));
                for (std::size_t s = 0; s < ns; ++s)
                {
                    const auto id = catalog.species()[s].id;
                    sums[s * stride] += state.amount(catalog, id, Reacting::SpeciesPhase::Dissolved);
                    sums[s * stride + 1] += state.amount(catalog, id, Reacting::SpeciesPhase::Resolved);
                    for (std::size_t p = 0; p < options.population_ids.size(); ++p)
                        sums[s * stride + p + 2] +=
                            state.amount(catalog, id, Reacting::SpeciesPhase::Dispersed, options.population_ids[p]);
                }
            }
            local.resize(sums.size());
            global.resize(sums.size());
            for (std::size_t i = 0; i < sums.size(); ++i)
                local[i] = detail::surface_species::narrow(sums[i].value());
        });
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, static_cast<int>(local.size()),
        local.data(), global.data());
    FreeSurfaceGasInventory gas;
    collective_detail::collective_local_validation(mesh, "Species surface inventory publication",
        [&]
        {
            for (std::size_t s = 0; s < ns; ++s)
            {
                const auto& name = catalog.species()[s].name;
                gas.dissolved_moles[name] = detail::surface_species::narrow(global[s * stride]);
                detail::surface_species::Sum submerged;
                submerged += global[s * stride + 1];
                for (std::size_t p = 0; p < options.population_ids.size(); ++p)
                {
                    const auto amount = detail::surface_species::narrow(global[s * stride + p + 2]);
                    gas.submerged_population_moles[options.population_ids[p]][name] = amount;
                    submerged += amount;
                }
                gas.submerged_moles[name] = detail::surface_species::narrow(submerged.value());
            }
        });
    return gas;
}

template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::prepare_species_surface_preview(
    scalar_type interval_end, scalar_type time_step, bool initializing) -> FreeSurfaceAccountingPreview
{
    const auto& mesh = *d_solver->d_mesh;
    const auto& catalog = d_reacting_gas_model->options().reaction_mechanism->catalog();
    FreeSurfaceAccountingPreview result;
    result.species_gas.emplace(current_species_surface_inventory());
    auto& gas = *result.species_gas;
    collective_detail::collective_local_validation(mesh, "Species surface accepted event receipt",
        [&]
        {
            if (initializing)
                result.species = d_species_surface_accounting;
            else
                result.species = d_species_surface_accounting.preview(catalog,
                    d_reacting_gas_model->species_event_receipt(), interval_end, time_step,
                    d_reacting_gas_model->species_step_events(), d_reacting_gas_model->species_subset_source_changes(),
                    d_reacting_gas_model->physical_escape_events(), gas.escaped_moles_this_step,
                    result.species_liquid_source, result.species_liquid_outflow);
            gas.initial_moles = result.species->initial;
            gas.generated_moles = detail::surface_species::Accounting::report(result.species->production);
            gas.consumed_moles = detail::surface_species::Accounting::report(result.species->consumption);
            gas.net_source_moles = detail::surface_species::Accounting::report(result.species->net_source);
            gas.other_sink_moles = detail::surface_species::Accounting::report(result.species->dissolved_outflow);
        });
    return result;
}

template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::surface_pressure_offset(scalar_type headspace_pressure) const -> scalar_type
{
    if (d_free_surface_options.mode == FreeSurfaceMode::PlanarALE &&
        d_reacting_gas_model->options().pressure_mode == ReactingPressureMode::Reconstructed)
        return headspace_pressure + volume_weighted_mean_pressure();
    return headspace_pressure;
}

/** Fixed-grid typed reporting/closure transaction. No liquid transport solve,
 * no source reevaluation, and no phase-energy debit inferred from escape traces.
 * The enclosing physical-step rollback also owns this model/bridge state.
 */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::advance_species_free_surface(scalar_type time_step)
{
    auto accounting = prepare_species_surface_preview(d_solver->d_time + time_step, time_step);
    auto mass = d_liquid_mass_inventory->previewSpeciesMass(d_reacting_gas_model->liquid_mass_density(),
        d_reacting_gas_model->pure_liquid_density(), accounting.species_liquid_source,
        accounting.species_liquid_outflow);
    accounting.liquid = mass.diagnostics();
    const auto surface =
        d_free_surface_model->previewUpdate(make_free_surface_update(d_solver->d_time + time_step, false, &accounting));
    // Only a physically accepted closure may change the retained pressure.
    const auto offset = surface_pressure_offset(surface.headspacePressure());
    if (offset != d_reacting_gas_model->absolute_pressure_offset())
    {
        d_reacting_gas_model->set_absolute_pressure_offset(offset);
        // Mass is unchanged by pressure publication; report the accepted EOS density,
        // not the lagged pressure used for the source/transport substep.
        mass = d_liquid_mass_inventory->previewSpeciesMass(d_reacting_gas_model->liquid_mass_density(),
            d_reacting_gas_model->pure_liquid_density(), accounting.species_liquid_source,
            accounting.species_liquid_outflow);
    }
    d_free_surface_model->commitUpdate(surface);
    d_liquid_mass_inventory->commitPhaseChange(mass);
    d_species_surface_accounting = std::move(*accounting.species);
    publish_free_surface_fields();
}

/** @brief Initialize a configured free-surface after fields are usable. */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::initialize_free_surface_if_needed(
    bool allow_default_fields, bool dependencies_already_refreshed, bool preserve_on_failure)
{
    if (!d_free_surface_model || d_free_surface_model->initialized() ||
        (!d_solver->d_primary_fields_initialized && !allow_default_fields))
    {
        return;
    }
    if (!d_liquid_mass_inventory)
    {
        throw std::logic_error("Configured free-surface model lacks its liquid-mass inventory.");
    }
    try
    {
        if (!dependencies_already_refreshed && d_solver->d_physical_model_enabled)
        {
            update_context_type context{d_solver->d_time, d_solver->d_step_index, *d_solver->d_mesh,
                d_solver->temperature(), d_solver->pressure(), d_solver->velocity()};
            d_solver->stored_material_properties().update(context);
        }
        if (!dependencies_already_refreshed && d_material_feedback_model)
        {
            refresh_material_feedback(d_solver->d_time);
        }
        if (!dependencies_already_refreshed)
        {
            initialize_reacting_gas_state(d_solver->d_step_index == 0 &&
                !(d_reacting_gas_model && d_reacting_gas_model->species_enabled()));
            if (d_material_feedback_model && d_reacting_gas_model && d_reacting_gas_model->supplies_void_fraction())
            {
                refresh_material_feedback(d_solver->d_time);
            }
        }

        const auto initial_volume = configured_initial_liquid_volume(d_free_surface_options).value_or(real_t{});
        if (species_surface_enabled())
        {
            d_liquid_mass_inventory->initializeFromSpecies(
                d_reacting_gas_model->liquid_mass_density(), d_reacting_gas_model->pure_liquid_density());
            auto initial_gas = current_species_surface_inventory();
            auto amounts = initial_gas.dissolved_moles;
            for (const auto& [name, amount] : initial_gas.submerged_moles)
                amounts[name] += amount;
            for (const auto& [name, amount] : d_free_surface_options.headspace.initial_moles)
                amounts[name] += amount;
            d_species_surface_accounting.initialize(d_reacting_gas_model->options().reaction_mechanism->catalog(),
                d_reacting_gas_model->species_event_receipt(), std::move(amounts), d_solver->d_time);
        }
        else
            d_liquid_mass_inventory->initialize(static_cast<scalar_type>(initial_volume),
                [this](local_ordinal_type cell_lid) { return pure_liquid_density(cell_lid); });
        const auto configured_volume = configured_initial_liquid_volume(d_free_surface_options);
        if (!species_surface_enabled() && d_free_surface_options.liquid_mass.initial_liquid_mass && configured_volume)
        {
            const auto actual_volume = static_cast<real_t>(d_liquid_mass_inventory->liquidVolume());
            const auto scale = std::max(std::abs(*configured_volume), std::abs(actual_volume));
            const auto tolerance = d_free_surface_options.coupling.volume_absolute_tolerance +
                                   d_free_surface_options.coupling.volume_relative_tolerance * scale;
            if (std::abs(actual_volume - *configured_volume) > tolerance)
            {
                throw std::invalid_argument("Configured initial liquid mass and fill volume/level are "
                                            "inconsistent at the initialized pure-liquid density.");
            }
        }
        d_free_surface_model->initialize(make_free_surface_update(d_solver->d_time, true));
        if (d_reacting_gas_model && d_reacting_gas_model->enabled() &&
            d_reacting_gas_model->supplies_void_fraction())
        {
            const auto pressure_mode = d_reacting_gas_model->options().pressure_mode;
            if (pressure_mode == ReactingPressureMode::Constant ||
                pressure_mode == ReactingPressureMode::Reconstructed)
            {
                auto offset = static_cast<scalar_type>(d_free_surface_model->headspacePressure());
                if (d_free_surface_options.mode == FreeSurfaceMode::PlanarALE &&
                    pressure_mode == ReactingPressureMode::Reconstructed)
                {
                    offset += volume_weighted_mean_pressure();
                }
                d_reacting_gas_model->set_absolute_pressure_offset(offset);
                if (species_surface_enabled())
                {
                    const auto eos_report = d_liquid_mass_inventory->previewSpeciesMass(
                        d_reacting_gas_model->liquid_mass_density(), d_reacting_gas_model->pure_liquid_density(), 0, 0);
                    d_liquid_mass_inventory->commitPhaseChange(eos_report);
                    if (configured_volume)
                    {
                        const auto actual = static_cast<real_t>(d_liquid_mass_inventory->liquidVolume());
                        const auto scale = std::max(std::abs(*configured_volume), std::abs(actual));
                        const auto tolerance = d_free_surface_options.coupling.volume_absolute_tolerance +
                                               d_free_surface_options.coupling.volume_relative_tolerance * scale;
                        if (std::abs(actual - *configured_volume) > tolerance)
                            throw std::invalid_argument("Configured fill disagrees with actual species liquid volume "
                                                        "at the accepted initial pressure.");
                    }
                }
            }
        }
        // Lazy primary-field initialization must complete the same ALE
        // geometry/support preflight as configure_free_surface().  Do this
        // before publishing fields or accepted history.
        initialize_planar_ale_if_needed();
        publish_free_surface_fields();
        record_free_surface_history();
    }
    catch (...)
    {
        if (!preserve_on_failure)
            remove_free_surface_model();
        throw;
    }
}

/** @brief Apply accepted phase change and close the planar volume budget. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::advance_free_surface(scalar_type time_step)
{
    const auto phase_timing = d_solver->d_solver_timings.scope(SolverPhase::FreeSurface);
    if (!d_free_surface_model)
    {
        return;
    }
    initialize_free_surface_if_needed(true);
    if (species_surface_enabled())
    {
        advance_species_free_surface(time_step);
        return;
    }

    scalar_type evaporated_mass{};
    scalar_type condensed_mass{};
    const field_type* evaporation_mass_rate = nullptr;
    const field_type* condensation_mass_rate = nullptr;
    if (d_boiling_source_model && d_boiling_source_model->enabled())
    {
        if (d_boiling_source_model->phase_change_completion_pending())
        {
            throw std::logic_error("Free-surface liquid mass cannot advance before boiling "
                                   "scalar-void completion.");
        }
        evaporated_mass = d_boiling_source_model->accepted_evaporation_mass_this_step();
        condensed_mass = d_boiling_source_model->condensed_liquid_mass_this_step();
        evaporation_mass_rate = &d_boiling_source_model->phase_change_mass_rate();
        condensation_mass_rate = &d_boiling_source_model->condensation_mass_rate();
    }
    d_liquid_mass_inventory->updatePureLiquidDensity(
        [this](local_ordinal_type cell_lid) { return pure_liquid_density(cell_lid); });

    FreeSurfaceAccountingPreview preview;
    const auto current_liquid = d_liquid_mass_inventory->diagnostics();
    const auto phase_change_preview = [&]
    {
        if (d_liquid_mass_inventory->mode() == LiquidVolumeMode::CellMassInventory)
        {
            return d_liquid_mass_inventory->previewCellwiseAdvance(time_step, d_solver->projected_face_fluxes(),
                evaporation_mass_rate, condensation_mass_rate, LinearSolverOptions{});
        }
        return d_liquid_mass_inventory->previewPhaseChange(evaporated_mass, condensed_mass);
    }();
    preview.liquid = phase_change_preview.diagnostics();
    if (d_liquid_mass_inventory->mode() == LiquidVolumeMode::CellMassInventory && d_boiling_source_model &&
        d_boiling_source_model->enabled())
    {
        const auto integrated_evaporation =
            preview.liquid.cumulative_evaporated_mass - current_liquid.cumulative_evaporated_mass;
        const auto integrated_condensation =
            preview.liquid.cumulative_condensed_mass - current_liquid.cumulative_condensed_mass;
        const auto scale = std::max({scalar_type{1}, std::abs(evaporated_mass), std::abs(condensed_mass)});
        const auto tolerance = scalar_type{1024} * std::numeric_limits<scalar_type>::epsilon() * scale;
        if (std::abs(integrated_evaporation - evaporated_mass) > tolerance ||
            std::abs(integrated_condensation - condensed_mass) > tolerance)
        {
            throw std::runtime_error(
                "Cellwise liquid-mass sources disagree with the accepted boiling phase-change totals.");
        }
    }
    preview.liquid_volume_deficit = (preview.liquid.dryout_mass_deficit - current_liquid.dryout_mass_deficit) *
                                    preview.liquid.mass_weighted_specific_volume;
    d_free_surface_model->update(make_free_surface_update(d_solver->d_time + time_step, false, &preview));
    d_liquid_mass_inventory->commitPhaseChange(phase_change_preview);
    if (phase_change_preview.transportStatistics())
    {
        d_solver->d_last_step_statistics.add(*phase_change_preview.transportStatistics());
    }
    if (d_reacting_gas_model && d_reacting_gas_model->enabled() && d_reacting_gas_model->supplies_void_fraction())
    {
        const auto pressure_mode = d_reacting_gas_model->options().pressure_mode;
        if (pressure_mode == ReactingPressureMode::Constant || pressure_mode == ReactingPressureMode::Reconstructed)
        {
            d_reacting_gas_model->set_absolute_pressure_offset(d_free_surface_model->headspacePressure());
        }
    }
    publish_free_surface_fields();
}

/** @brief Publish global diagnostics and a cell-centre occupancy mask. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::publish_free_surface_fields()
{
    if (!d_free_surface_model || !d_free_surface_model->initialized() || !d_clear_level || !d_pool_level ||
        !d_headspace_pressure || !d_pool_occupancy)
    {
        throw std::logic_error("Free-surface output fields require initialized owned state.");
    }
    const auto diagnostics = d_free_surface_model->diagnostics();
    d_clear_level->put_scalar(diagnostics.clear_level);
    d_pool_level->put_scalar(diagnostics.pool_level);
    d_headspace_pressure->put_scalar(diagnostics.headspace.pressure);

    scalar_type local_occupancy_volume{};
    const auto axis = static_cast<size_t>(d_free_surface_options.gravity_axis);
    for (size_t owned = 0; owned < d_solver->d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid = static_cast<local_ordinal_type>(owned);
        const auto coordinate = static_cast<scalar_type>(d_solver->d_mesh->cell_centroid(cell_lid).component(axis));
        const auto occupancy = coordinate <= diagnostics.pool_level ? scalar_type{1} : scalar_type{};
        d_pool_occupancy->set_owned_value(cell_lid, occupancy);
        local_occupancy_volume += occupancy * static_cast<scalar_type>(d_solver->d_mesh->cell_volume(cell_lid));
    }
    d_pool_occupancy->sync_ghosts();
    scalar_type global_occupancy_volume{};
    Teuchos::reduceAll(*d_solver->d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_occupancy_volume,
        &global_occupancy_volume);
    d_pool_occupancy_volume_error = global_occupancy_volume - static_cast<scalar_type>(diagnostics.pool_volume);
}

/** @brief Append one accepted, already reduced free-surface history record. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::record_free_surface_history()
{
    if (!d_free_surface_model || !d_free_surface_model->initialized() || !d_liquid_mass_inventory ||
        !d_liquid_mass_inventory->initialized())
    {
        throw std::logic_error("Free-surface history requires initialized model and liquid inventory state.");
    }
    FreeSurfaceHistoryRecord record;
    record.free_surface = d_free_surface_model->diagnostics();
    record.liquid_mass = d_liquid_mass_inventory->diagnostics();
    record.pool_occupancy_volume_error = d_pool_occupancy_volume_error;
    if (species_surface_enabled())
    {
        record.catalogued_species = true;
        record.species_event = d_reacting_gas_model->species_event_receipt();
    }

    if (d_boiling_source_model && d_boiling_source_model->enabled())
    {
        record.boiling = d_boiling_source_model->last_phase_change_diagnostics();
    }
    if (d_free_surface_options.mode == FreeSurfaceMode::PlanarALE && d_planar_ale_diagnostics.initialized)
    {
        record.planar_ale = d_planar_ale_diagnostics;
    }
    d_free_surface_history.push_back(std::move(record));
}

} // namespace SimpleFluid
