/**
 * @file PlanarALEBalance.tcc
 * @brief Planar-ALE ledger previews, convergence gates, and accepted publication.
 */

#include "FVM/CellOperators.hh"
#include "equations/CollectiveValidation.hh"
#include "geometry/GeometryEpoch.hh"
#include "solvers/details/coupling/PlanarALE.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace SimpleFluid
{

/** @brief Preview liquid and surface ledgers after validating typed species closure. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::preview_surface(TrialState& trial)
{
    const auto phase_timing = d_solver.d_solver_timings.scope(SolverPhase::ALESurfacePreview);
    if (coupler.species_surface_enabled())
    {
        if (!trial.species_accounting || !trial.temperature_mass_preview)
            throw std::logic_error("Typed ALE surface lacks its exact source/mass receipt.");
        auto& accounting = *trial.species_accounting;
        trial.liquid_preview.emplace(coupler.d_liquid_mass_inventory->refreshCellwiseDensity(
            *trial.temperature_mass_preview, [this](local_ordinal_type cell)
            { return coupler.d_reacting_gas_model->pure_liquid_density().value(cell); }));
        accounting.liquid = trial.liquid_preview->diagnostics();
        trial.surface_preview.emplace(coupler.d_free_surface_model->previewUpdate(
            coupler.make_free_surface_update(d_solver.d_time + time_step, false, &accounting)));
        // A successfully closed surface preview authorizes pressure publication
        // inside this rollback-owned geometry/physics trial, without a new event.
        const auto next_offset = coupler.surface_pressure_offset(trial.surface_preview->headspacePressure());
        if (next_offset != coupler.d_reacting_gas_model->absolute_pressure_offset())
        {
            const auto receipt = coupler.d_reacting_gas_model->species_event_receipt();
            coupler.d_reacting_gas_model->set_absolute_pressure_offset(next_offset);
            if (receipt != coupler.d_reacting_gas_model->species_event_receipt())
                throw std::logic_error("Pressure publication changed the source receipt.");
            // The thermal-density refresh consumed the original preview nonce.
            // Pressure refresh must extend the current immutable preview, not revive its stale predecessor.
            trial.liquid_preview.emplace(coupler.d_liquid_mass_inventory->refreshCellwiseDensity(*trial.liquid_preview,
                [this](local_ordinal_type cell)
                { return coupler.d_reacting_gas_model->pure_liquid_density().value(cell); }));
            accounting.liquid = trial.liquid_preview->diagnostics();
        }
        trial.gas_inventory_residual = {};
        for (const auto& history : coupler.d_reacting_gas_model->species_histories())
            trial.gas_inventory_residual =
                std::max(trial.gas_inventory_residual, static_cast<scalar_type>(std::abs(history.inventory_error)));
        return;
    }
    {
        const auto mass_timing = d_solver.d_solver_timings.scope(SolverPhase::ALEMassVolumeRefresh);
        trial.liquid_preview.emplace(
            coupler.d_liquid_mass_inventory->refreshCellwiseDensity(*trial.temperature_mass_preview,
                [this](local_ordinal_type cell) { return coupler.pure_liquid_density(cell); }));
    }
    FreeSurfaceAccountingPreview accounting;
    accounting.liquid = trial.liquid_preview->diagnostics();

    trial.gas_inventory_residual = {};

    trial.surface_preview.emplace(coupler.d_free_surface_model->previewUpdate(
        coupler.make_free_surface_update(d_solver.d_time + time_step, false, &accounting)));
}

/** @brief Publish transported bubble slip and reduce its outward escape rate. */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::PlanarALEStep::update_bubble_slip_flux() -> scalar_type
{
    if (coupler.d_reacting_gas_model && coupler.d_reacting_gas_model->enabled())
    {
        const auto& transported_slip = coupler.d_reacting_gas_model->transported_bubble_slip_volume_flux();
        for (const auto face_lid : coupler.d_bubble_slip_volume_flux->owned_face_ids())
        {
            coupler.d_bubble_slip_volume_flux->set_owned_value(face_lid, transported_slip.value(face_lid));
        }
        coupler.d_bubble_slip_volume_flux->sync_ghosts();
    }
    else
    {
        coupler.d_bubble_slip_volume_flux->put_scalar(scalar_type{});
        coupler.d_bubble_slip_volume_flux->sync_ghosts();
    }

    scalar_type local_escape_volume_rate{};
    for (const auto face_lid : coupler.d_bubble_slip_volume_flux->owned_face_ids())
    {
        if (coupler.d_ale_boundary->contains(face_lid))
        {
            local_escape_volume_rate += std::max(coupler.d_bubble_slip_volume_flux->value(face_lid), scalar_type{});
        }
    }
    scalar_type escape_volume_rate{};
    Teuchos::reduceAll(*d_solver.d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_escape_volume_rate,
        &escape_volume_rate);

    return escape_volume_rate;
}

/** @brief Build the material carrier flux and preview volume continuity. */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::preview_volume_balance(TrialState& trial)
{
    const auto phase_timing = d_solver.d_solver_timings.scope(SolverPhase::ALEVolumeBalance);
    trial.trial_mass = &coupler.d_liquid_mass_inventory->trialCellMassInventory(*trial.liquid_preview);
    const auto escape_volume_rate = update_bubble_slip_flux();

    const auto& liquid_density = coupler.species_surface_enabled()
                                     ? coupler.d_reacting_gas_model->pure_liquid_density()
                                     : coupler.d_liquid_mass_inventory->pureLiquidDensity();
    trial.new_material_volume =
        coupler.material_volumes(*trial.trial_mass, liquid_density, coupler.d_active_ale->new_cell_volumes());
    trial.carrier_material_volume_flux.emplace(d_solver.d_mesh, 0.0, "carrierMaterialVolumeFlux");
    const auto* transported_bubble_carrier =
        coupler.d_reacting_gas_model && coupler.d_reacting_gas_model->enabled()
            ? &coupler.d_reacting_gas_model->transported_bubble_carrier_volume_flux()
            : nullptr;
    const face_flux_field_type* transported_liquid = nullptr;
    if (coupler.species_surface_enabled())
    {
        collective_detail::collective_local_validation(*d_solver.d_mesh, "ALE exact liquid face-volume receipt",
            [&]
            {
                const auto& receipt = coupler.d_reacting_gas_model->liquid_transport_volume_receipt();
                if (!receipt.complete_carrier || receipt.geometry_epoch != mesh_geometry_epoch(*d_solver.d_mesh) ||
                    receipt.event != coupler.d_reacting_gas_model->species_event_receipt())
                    throw std::logic_error(
                        "ALE liquid face-volume packet is incomplete, stale or belongs to another event.");
            });
        transported_liquid = &coupler.d_reacting_gas_model->transported_liquid_material_volume_flux();
    }
    collective_detail::collective_local_validation(*d_solver.d_mesh, "ALE material carrier packet",
        [&]
        {
            for (const auto face_lid : trial.carrier_material_volume_flux->owned_face_ids())
            {
                const auto carrier_flux = coupler.d_mesh_relative_face_flux->value(face_lid);
                const auto owner = d_solver.d_mesh->owner_cell(face_lid);
                auto upwind = owner;
                if (carrier_flux < scalar_type{} && d_solver.d_mesh->is_interior_face(face_lid))
                {
                    upwind = d_solver.d_mesh->opposite_or_periodic_neighbor_cell(face_lid, owner);
                }
                const auto liquid_mass = trial.trial_mass->local_value(upwind);
                const auto density = liquid_density.local_value(upwind);
                if (!std::isfinite(liquid_mass) || liquid_mass < 0 ||
                    (liquid_mass > 0 && (!std::isfinite(density) || density <= 0)))
                    throw std::runtime_error("Occupied trial liquid has no valid EOS volume.");
                const auto liquid_fraction = liquid_mass == 0 ? scalar_type{} : liquid_mass / density;
                const auto bubble_carrier_flux =
                    transported_bubble_carrier == nullptr ? scalar_type{} : transported_bubble_carrier->value(face_lid);
                const auto liquid_packet =
                    transported_liquid ? transported_liquid->value(face_lid) : carrier_flux * liquid_fraction;
                trial.carrier_material_volume_flux->set_owned_value(face_lid, liquid_packet + bubble_carrier_flux);
            }
        });
    trial.carrier_material_volume_flux->sync_ghosts();
    if (coupler.d_ale_target_generation == std::numeric_limits<std::uint64_t>::max())
    {
        throw std::overflow_error("planarALE continuity-target generation exhausted.");
    }
    const auto ledger_generation = ++coupler.d_ale_target_generation;
    const typename volume_continuity_model_type::Inputs volume_inputs{.ale = *coupler.d_active_ale,
        .old_material_volume = old_material_volume,
        .new_material_volume = trial.new_material_volume,
        .carrier_relative_flux = *coupler.d_mesh_relative_face_flux,
        .carrier_material_volume_flux = &*trial.carrier_material_volume_flux,
        .bubble_slip_volume_flux = coupler.d_bubble_slip_volume_flux.get(),
        .old_pool_volume = static_cast<scalar_type>(accepted_surface.pool_volume),
        .new_pool_volume = static_cast<scalar_type>(trial.surface_preview->diagnostics().pool_volume),
        .bubble_escape_volume_rate = escape_volume_rate,
        .other_outflow_volume_rate = scalar_type{},
        .previous_target = target_guess,
        .mesh_volume_correction_rate = mesh_volume_correction_rate};
    {
        const auto volume_timing = d_solver.d_solver_timings.scope(SolverPhase::ALEVolumePreview);
        trial.volume_trial.emplace(coupler.d_volume_continuity_model->preview(volume_inputs, ledger_generation));
    }
}

/** @brief Check extensive sensible energy against prescribed source and boundary work. */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::validate_energy_balance(TrialState& trial)
{
    const auto phase_timing = d_solver.d_solver_timings.scope(SolverPhase::ALEEnergyBalance);
    const auto new_energy = coupler.total_sensible_energy(*trial.trial_mass,
        d_solver.stored_material_properties().specific_heat_capacity, coupler.d_active_ale->new_cell_volumes());
    scalar_type local_added_energy{};
    for (size_t owned = 0; owned < d_solver.d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<local_ordinal_type>(owned);
        local_added_energy +=
            static_cast<scalar_type>(coupler.d_active_ale->new_cell_volumes()[owned]) * time_step *
            (d_solver.stored_temperature_sources().total_power_density(cell) +
                (coupler.species_surface_enabled() ? coupler.d_reacting_gas_model->thermal_source().value(cell)
                                                   : scalar_type{}));
    }
    scalar_type added_energy{};
    Teuchos::reduceAll(
        *d_solver.d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_added_energy, &added_energy);
    trial.boundary_energy = time_step * d_solver.temperature_equation().last_prescribed_boundary_power();
    trial.energy_residual = new_energy - old_energy - added_energy + trial.boundary_energy;
    trial.energy_scale = std::max({scalar_type{1}, std::abs(new_energy), std::abs(old_energy), std::abs(added_energy),
        std::abs(trial.boundary_energy)});
    const auto energy_tolerance = scalar_type{4096} * std::numeric_limits<scalar_type>::epsilon() * trial.energy_scale +
                                  scalar_type{1.0e-9} * trial.energy_scale;
    if (std::abs(trial.energy_residual) > energy_tolerance)
    {
        throw std::runtime_error("planarALE sensible-energy closure exceeded its physical tolerance: residual=" +
                                 std::to_string(trial.energy_residual) +
                                 " J, tolerance=" + std::to_string(energy_tolerance) + " J.");
    }
}

/** @brief Publish cellwise continuity and reduce its physical residual and target scale. */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::PlanarALEStep::evaluate_continuity(const TrialState& trial)
    -> std::pair<continuity_residual_type, scalar_type>
{
    scalar_type local_final_l2_squared{};
    scalar_type local_final_normalization_squared{};
    scalar_type local_final_maximum{};
    scalar_type local_target_scale{};
    {
        // Keep one checked geometry view for the whole local traversal.
        // Release it before collective reduction.
        const auto execution = acquire_mesh_execution(*d_solver.d_mesh);
        for (size_t owned = 0; owned < d_solver.d_mesh->num_owned_cells(); ++owned)
        {
            const auto cell = static_cast<local_ordinal_type>(owned);
            const auto balance = FVM::cell_flux_balance<Pack>(*d_solver.d_mesh, d_solver.projected_face_fluxes(), cell);
            const auto target = trial.volume_trial->target().integrated_rate(cell);
            const auto residual = balance - target;
            coupler.d_continuity_residual->set_owned_value(cell, residual);
            local_final_l2_squared += residual * residual;
            local_final_normalization_squared += std::max(balance * balance, target * target);
            local_final_maximum = std::max(local_final_maximum, std::abs(residual));
            local_target_scale =
                std::max(local_target_scale, std::max(std::abs(target_guess[owned]), std::abs(target)));
        }
    }
    const std::array<scalar_type, 2> local_continuity_squared{
        local_final_l2_squared, local_final_normalization_squared};
    std::array<scalar_type, 2> global_continuity_squared{};
    const std::array<scalar_type, 2> local_maxima{local_final_maximum, local_target_scale};
    std::array<scalar_type, 2> global_maxima{};
    Teuchos::reduceAll(*d_solver.d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM,
        static_cast<int>(local_continuity_squared.size()), local_continuity_squared.data(),
        global_continuity_squared.data());
    Teuchos::reduceAll(*d_solver.d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX,
        static_cast<int>(local_maxima.size()), local_maxima.data(), global_maxima.data());
    const auto final_l2 = std::sqrt(global_continuity_squared[0]);
    const auto final_normalization = std::sqrt(global_continuity_squared[1]);
    return {continuity_residual_type{final_l2, global_maxima[0],
                final_normalization > scalar_type{} ? final_l2 / final_normalization : final_l2, final_normalization},
        global_maxima[1]};
}

/** @brief Validate and reduce the external thermal convergence residual. */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::PlanarALEStep::evaluate_thermal_residual() -> scalar_type
{
    scalar_type thermal_residual{};
    if (coupler.d_thermal_participant)
    {
        thermal_residual = coupler.d_thermal_participant->residual(d_solver.temperature());
        collective_detail::collective_local_validation(*d_solver.d_mesh, "ALE thermal residual",
            [&]
            {
                if (!std::isfinite(thermal_residual) || thermal_residual < scalar_type{})
                    throw std::runtime_error("Thermal participant returned invalid residual.");
            });
        scalar_type global_thermal_residual{};
        Teuchos::reduceAll(*d_solver.d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &thermal_residual,
            &global_thermal_residual);
        thermal_residual = global_thermal_residual;
    }
    return thermal_residual;
}

/** @brief Record residual histories and apply all physical acceptance gates. */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::evaluate_convergence(TrialState& trial, int corrector)
{
    const auto phase_timing = d_solver.d_solver_timings.scope(SolverPhase::ALEResidual);
    trial.level_residual = static_cast<scalar_type>(trial.surface_preview->diagnostics().pool_level) - candidate_level;
    last_level_residual = trial.level_residual;
    const auto level_scale = std::max({scalar_type{1}, std::abs(candidate_level),
        std::abs(static_cast<scalar_type>(trial.surface_preview->diagnostics().pool_level))});
    trial.level_tolerance =
        static_cast<scalar_type>(coupler.d_free_surface_options.ale.level_absolute_tolerance) +
        static_cast<scalar_type>(coupler.d_free_surface_options.ale.level_relative_tolerance) * level_scale;
    scalar_type target_scale{};
    std::tie(trial.final_continuity, target_scale) = evaluate_continuity(trial);
    trial.target_tolerance =
        static_cast<scalar_type>(coupler.d_free_surface_options.coupling.volume_absolute_tolerance) / time_step +
        static_cast<scalar_type>(coupler.d_free_surface_options.coupling.volume_relative_tolerance) *
            std::max(scalar_type{1}, target_scale);
    last_target_tolerance = trial.target_tolerance;
    const auto continuity_tolerance = trial.target_tolerance;
    trial.pool_volume_mismatch = coupler.d_ale_boundary->diagnostics().global_mesh_volume -
                                 static_cast<scalar_type>(trial.surface_preview->diagnostics().pool_volume);
    const auto pool_volume_scale =
        std::max({scalar_type{1}, std::abs(coupler.d_ale_boundary->diagnostics().global_mesh_volume),
            std::abs(static_cast<scalar_type>(trial.surface_preview->diagnostics().pool_volume))});
    trial.pool_volume_tolerance =
        static_cast<scalar_type>(coupler.d_free_surface_options.coupling.volume_absolute_tolerance) +
        static_cast<scalar_type>(coupler.d_free_surface_options.coupling.volume_relative_tolerance) * pool_volume_scale;
    if (coupler.d_free_surface_options.ale.level_tolerance_from_volume)
        trial.level_tolerance = trial.pool_volume_tolerance / top_area;
    last_level_tolerance = trial.level_tolerance;
    last_target_change = trial.volume_trial->diagnostics().maximum_target_change;
    last_continuity_maximum = trial.final_continuity.maximum;
    last_pool_volume_mismatch = trial.pool_volume_mismatch;
    last_pool_volume_tolerance = trial.pool_volume_tolerance;
    last_material_state_residual = trial.material_state_residual;
    last_gas_state_residual = trial.gas_state_residual;
    level_residual_history.push_back(trial.level_residual);
    target_change_history.push_back(last_target_change);
    continuity_maximum_history.push_back(last_continuity_maximum);
    material_state_residual_history.push_back(trial.material_state_residual);
    gas_state_residual_history.push_back(trial.gas_state_residual);
    trial.thermal_residual = evaluate_thermal_residual();
    last_thermal_state_residual = trial.thermal_residual;
    trial.converged = trial.thermal_residual <= scalar_type{1} &&
                      std::abs(trial.level_residual) <= trial.level_tolerance &&
                      trial.volume_trial->diagnostics().maximum_target_change <= trial.target_tolerance &&
                      trial.final_continuity.maximum <= continuity_tolerance &&
                      std::abs(trial.pool_volume_mismatch) <= trial.pool_volume_tolerance &&
                      trial.material_state_residual <= state_relative_tolerance &&
                      trial.gas_state_residual <= state_relative_tolerance;
    const auto normalized = [](scalar_type residual, scalar_type tolerance)
    {
        return tolerance > scalar_type{}   ? static_cast<double>(std::abs(residual) / tolerance)
               : residual == scalar_type{} ? 0.
                                           : std::numeric_limits<double>::infinity();
    };
    // Diagnostic division never replaces the original comparisons at a tolerance boundary.
    coupler.d_ale_convergence_statistics.record(
        {static_cast<double>(trial.thermal_residual), normalized(trial.level_residual, trial.level_tolerance),
            normalized(last_target_change, trial.target_tolerance),
            normalized(trial.final_continuity.maximum, continuity_tolerance),
            normalized(trial.pool_volume_mismatch, trial.pool_volume_tolerance),
            normalized(trial.material_state_residual, state_relative_tolerance),
            normalized(trial.gas_state_residual, state_relative_tolerance)},
        {!(trial.thermal_residual <= scalar_type{1}), !(std::abs(trial.level_residual) <= trial.level_tolerance),
            !(last_target_change <= trial.target_tolerance), !(trial.final_continuity.maximum <= continuity_tolerance),
            !(std::abs(trial.pool_volume_mismatch) <= trial.pool_volume_tolerance),
            !(trial.material_state_residual <= state_relative_tolerance),
            !(trial.gas_state_residual <= state_relative_tolerance)});
    ALEConvergenceObservation observation;
    observation.check = coupler.d_ale_convergence_statistics.checks;
    observation.step = d_solver.d_step_index;
    observation.corrector = corrector;
    observation.time = static_cast<double>(d_solver.d_time);
    observation.time_step = static_cast<double>(time_step);
    observation.gas_tolerance = static_cast<double>(state_relative_tolerance);
    const std::array<bool, ALEConvergenceStatistics::criterion_count> failed{
        !(trial.thermal_residual <= scalar_type{1}), !(std::abs(trial.level_residual) <= trial.level_tolerance),
        !(last_target_change <= trial.target_tolerance), !(trial.final_continuity.maximum <= continuity_tolerance),
        !(std::abs(trial.pool_volume_mismatch) <= trial.pool_volume_tolerance),
        !(trial.material_state_residual <= state_relative_tolerance),
        !(trial.gas_state_residual <= state_relative_tolerance)};
    for (size_t i = 0; i < failed.size(); ++i)
        if (failed[i])
            observation.blocking_mask |= size_t{1} << i;
    for (size_t i = 0; i < trial.gas_field_residual.size(); ++i)
        observation.gas_relative_change[i] = static_cast<double>(trial.gas_field_residual[i]);
    collective_detail::collective_local_validation(*d_solver.d_mesh, "ALE convergence observer",
        [&]
        {
            if (coupler.d_ale_convergence_observer)
                coupler.d_ale_convergence_observer(observation);
        });
}

/** @brief Publish one accepted diagnostic record with its corrector histories. */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::publish_diagnostics(
    const TrialState& trial, const MeshMotionDiagnostics& motion_diagnostics, int corrector)
{
    PlanarALEStepDiagnostics accepted_diagnostics;
    accepted_diagnostics.initialized = true;
    accepted_diagnostics.old_geometry_epoch = motion_diagnostics.old_geometry_epoch;
    accepted_diagnostics.new_geometry_epoch = motion_diagnostics.new_geometry_epoch;
    accepted_diagnostics.old_mesh_volume = accepted_mesh_volume;
    accepted_diagnostics.new_mesh_volume = coupler.d_ale_boundary->diagnostics().global_mesh_volume;
    accepted_diagnostics.mesh_vessel_mismatch = trial.pool_volume_mismatch;
    accepted_diagnostics.maximum_gcl_residual = motion_diagnostics.maximum_absolute_gcl_residual;
    accepted_diagnostics.maximum_normalized_gcl_residual = motion_diagnostics.maximum_normalized_gcl_residual;
    accepted_diagnostics.mesh_quality = motion_diagnostics.mesh_quality;
    accepted_diagnostics.outer_correctors = corrector;
    accepted_diagnostics.level_residual = trial.level_residual;
    accepted_diagnostics.pressure_residual = static_cast<scalar_type>(
        trial.surface_preview->headspacePressure() - coupler.d_free_surface_model->headspacePressure());
    accepted_diagnostics.material_state_residual = trial.material_state_residual;
    accepted_diagnostics.gas_state_residual = trial.gas_state_residual;
    accepted_diagnostics.thermal_state_residual = trial.thermal_residual;
    accepted_diagnostics.outward_boundary_energy = trial.boundary_energy;
    accepted_diagnostics.energy_residual = trial.energy_residual;
    accepted_diagnostics.normalized_energy_residual = trial.energy_residual / trial.energy_scale;
    accepted_diagnostics.liquid_mass_residual = trial.liquid_preview->diagnostics().step_mass_balance_residual;
    accepted_diagnostics.gas_inventory_residual = trial.gas_inventory_residual;
    accepted_diagnostics.volume_source = trial.volume_trial->diagnostics();
    accepted_diagnostics.continuity = trial.final_continuity;
    accepted_diagnostics.level_residual_history = std::move(level_residual_history);
    accepted_diagnostics.target_change_history = std::move(target_change_history);
    accepted_diagnostics.continuity_maximum_history = std::move(continuity_maximum_history);
    accepted_diagnostics.material_state_residual_history = std::move(material_state_residual_history);
    accepted_diagnostics.gas_state_residual_history = std::move(gas_state_residual_history);
    accepted_diagnostics.rejected_transactions = accepted_ale_diagnostics.rejected_transactions;
    coupler.d_planar_ale_diagnostics = std::move(accepted_diagnostics);
}

/** @brief Commit ledgers and publication before releasing the active geometry trial. */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::commit_trial(const TrialState& trial, int corrector)
{
    const auto phase_timing = d_solver.d_solver_timings.scope(SolverPhase::ALECommit);
    if (coupler.d_thermal_participant)
        coupler.d_thermal_participant->validate_commit();
    if (coupler.species_surface_enabled())
    {
        // Every corrector reuses one accepted baseline. Publish the final temperature/
        // headspace-pressure state before closing the rollback-owned transaction.
        auto& mirror = *coupler.d_scalar_void_fraction_model;
        mirror.mirror(coupler.d_reacting_gas_model->alpha_g(), time_step);
        collective_detail::collective_local_validation(*d_solver.d_mesh, "ALE whole-step void diagnostic",
            [&]
            {
                for (std::size_t owned = 0; owned < accepted_alpha.size(); ++owned)
                {
                    const auto cell = static_cast<local_ordinal_type>(owned);
                    mirror.d_source_alpha_total.set_owned_value(
                        cell, (mirror.alpha_g().value(cell) - accepted_alpha[owned]) / time_step);
                }
            });
        mirror.d_source_alpha_total.sync_ghosts();
    }
    const auto motion_diagnostics = coupler.d_ale_motion->diagnostics();
    for (size_t owned = 0; owned < d_solver.d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<local_ordinal_type>(owned);
        coupler.d_mesh_volume_rate->set_owned_value(cell,
            static_cast<scalar_type>(
                (coupler.d_active_ale->new_cell_volumes()[owned] - coupler.d_active_ale->old_cell_volumes()[owned]) /
                time_step));
    }
    coupler.d_mesh_volume_rate->sync_ghosts();
    coupler.d_free_surface_model->commitUpdate(*trial.surface_preview);
    coupler.d_liquid_mass_inventory->commitPhaseChange(*trial.liquid_preview);
    if (trial.species_accounting)
        coupler.d_species_surface_accounting = *trial.species_accounting->species;
    if (trial.liquid_preview->transportStatistics())
    {
        d_solver.d_last_step_statistics.add(*trial.liquid_preview->transportStatistics());
    }
    coupler.d_volume_continuity_model->commit(*trial.volume_trial);
    coupler.d_continuity_residual->sync_ghosts();
    d_solver.d_last_volume_continuity_residuals = trial.final_continuity;
    d_solver.pressure_velocity_residuals().continuity = trial.final_continuity.l2;

    publish_diagnostics(trial, motion_diagnostics, corrector);

    coupler.publish_free_surface_fields();
    coupler.record_free_surface_history();
    // Leave the geometry trial active until every other
    // potentially throwing accepted-state publication has
    // completed.  A failure above or in finish_step() can then
    // still roll geometry, fields, ledgers, time, and history
    // back together.
    d_solver.finish_step();
    if (coupler.d_thermal_participant)
        coupler.d_thermal_participant->commit();
    coupler.d_ale_motion->accept_trial();
    coupler.d_ale_temperature_density = nullptr;
    coupler.d_active_ale.reset();
    d_solver.clear_volume_continuity_target();
    coupler.clear_ale_pressure_boundary();
}

} // namespace SimpleFluid
