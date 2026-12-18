/**
 * @file PlanarALE.tcc
 * @brief Planar-ALE trial scheduling, accepted snapshots, and rollback.
 */

#include "MoM/details/EqmomNodePreview.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/details/coupling/ALEThermalPredictor.hh"
#include "solvers/details/coupling/PlanarALE.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace SimpleFluid
{

template<TpetraTypePack Pack>
template<class Model>
std::optional<typename Model::StateSnapshot> MultiphysicsSolverCoupler<Pack>::PlanarALEStep::capture_optional(
    const std::unique_ptr<Model>& model)
{
    if (model)
        return model->snapshot();
    return std::nullopt;
}

template<TpetraTypePack Pack>
MultiphysicsSolverCoupler<Pack>::PlanarALEStep::PlanarALEStep(MultiphysicsSolverCoupler& owner)
    : coupler(owner), d_solver(*owner.d_solver), pressure_snapshot(d_solver.pressure()),
      pressure_correction_snapshot(d_solver.pressure_correction()), velocity_snapshot(d_solver.velocity()),
      predictor_gradient_snapshot(d_solver.predictor_pressure_gradient()),
      predictor_velocity_snapshot(d_solver.predictor_velocity()), old_flux_snapshot(d_solver.old_face_fluxes()),
      projected_flux_snapshot(d_solver.projected_face_fluxes()),
      relative_flux_snapshot(*coupler.d_mesh_relative_face_flux),
      bubble_slip_flux_snapshot(*coupler.d_bubble_slip_volume_flux),
      mesh_volume_rate_snapshot(*coupler.d_mesh_volume_rate), temperature_snapshot(d_solver.temperature()),
      clear_level_snapshot(*coupler.d_clear_level), pool_level_snapshot(*coupler.d_pool_level),
      headspace_pressure_snapshot(*coupler.d_headspace_pressure), occupancy_snapshot(*coupler.d_pool_occupancy),
      continuity_residual_snapshot(*coupler.d_continuity_residual),
      prescribed_heat_snapshot(capture_optional(coupler.d_prescribed_heat_source)),
      material_snapshot(d_solver.stored_material_properties().snapshot()),
      material_feedback_snapshot(capture_optional(coupler.d_material_feedback_model)),
      liquid_snapshot(coupler.d_liquid_mass_inventory->snapshot()),
      free_surface_snapshot(coupler.d_free_surface_model->snapshot()),
      species_surface_snapshot(coupler.d_species_surface_accounting),
      volume_model_snapshot(coupler.d_volume_continuity_model->snapshot()),
      reacting_snapshot(capture_optional(coupler.d_reacting_gas_model)),
      void_snapshot(capture_optional(coupler.d_scalar_void_fraction_model)),
      accepted_statistics(d_solver.d_last_step_statistics), accepted_residuals(d_solver.pressure_velocity_residuals()),
      accepted_volume_residuals(d_solver.last_volume_continuity_residuals()),
      accepted_solver_diagnostics(d_solver.d_accepted_diagnostic_ale), accepted_time(d_solver.d_time),
      accepted_step(d_solver.d_step_index), accepted_history_size(coupler.d_free_surface_history.size()),
      accepted_ale_diagnostics(coupler.d_planar_ale_diagnostics),
      accepted_occupancy_volume_error(coupler.d_pool_occupancy_volume_error)
{
    if (owner.d_free_surface_options.ale.aitken)
        collective_detail::collective_local_validation(*d_solver.d_mesh, "ALE Aitken initialization",
            [&]
            {
                target_aitken.emplace(
                    SafeguardedAitkenOptions{.initial_relaxation = owner.d_free_surface_options.ale.initial_relaxation,
                        .fallback_relaxation = owner.d_free_surface_options.ale.relaxation,
                        .minimum_relaxation = owner.d_free_surface_options.ale.minimum_relaxation,
                        .maximum_relaxation = owner.d_free_surface_options.ale.maximum_relaxation});
            });
    capture_geometry_and_energy();
    capture_thermal_state();
    initialize_iteration();
    capture_eqmom_thermodynamic_state();
    if (eqmom_transport && coupler.d_reacting_gas_model->options().population_substep_relative_tolerance > 0)
    {
        auto& guard = replay_guard;
        guard.read_watch(accepted_step + 1);
        guard.enabled = guard.flag("SIMPLEFLUID_ALE_PROVISIONAL_REPLAY");
        guard.diff = guard.flag("SIMPLEFLUID_ALE_SCHEDULE_DIFF_TRACE");
        guard.trace = guard.diff || guard.flag("SIMPLEFLUID_ALE_REPLAY_TRACE");
        collective_detail::require_uniform_value(*d_solver.d_mesh,
            int(guard.enabled) + 2 * int(guard.diff) + 4 * int(guard.trace), "ALE EQMOM replay controls");
    }
    if (!eqmom_transport && coupler.species_surface_enabled() &&
        coupler.d_reacting_gas_model->options().population_substep_relative_tolerance > 0)
        collective_detail::collective_local_validation(*d_solver.d_mesh, "ALE population schedule",
            [&] { population_substeps.assign(d_solver.d_mesh->num_owned_cells(), 1); });
}

/** @brief Run the coupled corrector schedule with one outward rollback boundary. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::run()
{
    try
    {
        begin_thermal_substep();
        for (int corrector = 1; corrector <= coupler.d_free_surface_options.ale.maximum_correctors; ++corrector)
        {
            const auto timing = d_solver.d_solver_timings.scope(SolverPhase::ALETrial);
            replay_guard.begin(
                corrector, coupler.d_free_surface_options.ale.maximum_correctors, last_gas_state_residual);
            TrialState trial;
            prepare_trial();
            advance_flow();
            if (coupler.species_surface_enabled())
            {
                try
                {
                    advance_gas();
                }
                catch (const RetryCertified&)
                {
                    // No references or Picard guesses have advanced. Redo the
                    // entire trial from accepted inventories on every rank.
                    replay_guard.retry();
                    restore_accepted(false);
                    prepare_trial();
                    advance_flow();
                    advance_gas();
                }
                advance_temperature(trial);
                coupler.d_reacting_gas_model->refresh_species_thermodynamics(d_solver.d_time + time_step,
                    d_solver.temperature(), d_solver.pressure(), d_solver.velocity(),
                    d_solver.stored_material_properties());
                coupler.update_void_fraction_models(time_step);
                preview_surface(trial);
                evaluate_material_state(trial);
                evaluate_gas_state(trial);
            }
            else
            {
                advance_temperature(trial);
                advance_gas();
                evaluate_material_state(trial);
                evaluate_gas_state(trial);
                preview_surface(trial);
            }
            preview_volume_balance(trial);
            validate_energy_balance(trial);
            if (population_schedule_changed)
                replay_guard.changed();
            if (corrector > 1 && population_schedule_changed)
            {
                // The new grid defines a different map. Start a fresh secant and
                // use this valid trial as the first species reference on that map.
                if (target_aitken)
                    target_aitken->reset();
                replay_trial(trial);
                continue;
            }
            evaluate_convergence(trial, corrector);
            const bool accept =
                population_schedule_changed && replay_guard.enabled ? false : replay_guard.accept(trial.converged);
            if (replay_guard.trace && d_solver.d_mesh->owned_cell_map()->getComm()->getRank() == 0)
                std::fprintf(stderr,
                    "ALE_REPLAY step=%d corrector=%d provisional=%d skipped_full=%llu retries=%u gates_pass=%d "
                    "accepted=%d uncertified_at_acceptance=%llu\n",
                    accepted_step + 1, corrector, int(replay_guard.provisional), replay_guard.skipped,
                    replay_guard.retries, int(trial.converged), int(accept), accept ? replay_guard.skipped : 0ULL);
            if (accept)
            {
                commit_trial(trial, corrector);
                return;
            }
            replay_trial(trial);
        }
        throw_nonconvergence();
    }
    catch (...)
    {
        reject(std::current_exception());
    }
}

/** @brief Freeze old geometry, storage coefficients, and extensive energy. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::capture_geometry_and_energy()
{
    if (coupler.species_surface_enabled())
        collective_detail::collective_local_validation(*d_solver.d_mesh, "ALE accepted void diagnostic baseline",
            [&]
            {
                accepted_alpha.resize(d_solver.d_mesh->num_owned_cells());
                for (std::size_t owned = 0; owned < accepted_alpha.size(); ++owned)
                    accepted_alpha[owned] =
                        coupler.d_scalar_void_fraction_model->alpha_g().value(static_cast<local_ordinal_type>(owned));
            });
    accepted_cell_volumes.resize(d_solver.d_mesh->num_local_cells());
    for (size_t local = 0; local < accepted_cell_volumes.size(); ++local)
    {
        accepted_cell_volumes[local] = d_solver.d_mesh->cell_volume(static_cast<local_ordinal_type>(local));
    }
    scalar_type local_accepted_mesh_volume{};
    for (size_t owned = 0; owned < d_solver.d_mesh->num_owned_cells(); ++owned)
    {
        local_accepted_mesh_volume += static_cast<scalar_type>(accepted_cell_volumes[owned]);
    }
    accepted_mesh_volume = {};
    Teuchos::reduceAll(*d_solver.d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1,
        &local_accepted_mesh_volume, &accepted_mesh_volume);
    {
        const auto density = d_solver.stored_material_properties().density.owned_read_view();
        const auto heat_capacity = d_solver.stored_material_properties().specific_heat_capacity.owned_read_view();
        auto old_density = coupler.d_ale_old_density->owned_write_view();
        auto old_heat_capacity = coupler.d_ale_old_heat_capacity->owned_write_view();
        for (size_t owned = 0; owned < d_solver.d_mesh->num_owned_cells(); ++owned)
        {
            old_density(owned, 0) =
                coupler.species_surface_enabled()
                    ? coupler.d_reacting_gas_model->liquid_mass_density().value(static_cast<local_ordinal_type>(owned))
                    : density(owned, 0);
            old_heat_capacity(owned, 0) = heat_capacity(owned, 0);
        }
    }
    coupler.d_ale_old_density->sync_ghosts();
    coupler.d_ale_old_heat_capacity->sync_ghosts();
    old_material_volume = coupler.material_volumes(coupler.d_liquid_mass_inventory->cellMassInventory(),
        coupler.d_liquid_mass_inventory->pureLiquidDensity(), accepted_cell_volumes);
    old_energy = coupler.total_sensible_energy(
        coupler.d_liquid_mass_inventory->cellMassInventory(), *coupler.d_ale_old_heat_capacity, accepted_cell_volumes);
    accepted_surface = coupler.d_free_surface_model->diagnostics();
    time_step = static_cast<scalar_type>(d_solver.d_problem.time_options().time_step);
}

/** @brief Capture external thermal state and initialize its Picard guess. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::capture_thermal_state()
{
    accepted_thermal = coupler.d_thermal_participant ? coupler.d_thermal_participant->capture_state() : nullptr;
    if (coupler.d_thermal_participant)
        collective_detail::collective_local_validation(*d_solver.d_mesh, "ALE thermal accepted state",
            [&]
            {
                if (coupler.d_thermal_participant && !accepted_thermal)
                    throw std::invalid_argument("Thermal participant returned a null accepted state.");
            });
    accepted_thermal_flux = d_solver.temperature_equation().boundary_heat_flux();
    if (coupler.d_thermal_participant || coupler.species_surface_enabled())
    {
        thermal_guess = std::make_unique<field_type>(d_solver.d_mesh, "ale_thermal_guess");
        const auto source = d_solver.temperature().owned_read_view();
        bool predicted = false;
        if (coupler.species_surface_enabled() && coupler.d_prescribed_heat_source)
        {
            // step() has refreshed interval power on the accepted mesh. Use
            // the same V * dt * qdot scaling as the sensible-energy ledger.
            // Only scratch is written, before the first geometry trial.
            const auto& options = coupler.d_reacting_gas_model->options();
            int valid = detail::ale_thermal::requested() && options.liquid_thermodynamics && options.gas_thermodynamics;
            if (valid)
            {
                const auto density = coupler.d_liquid_mass_inventory->cellMassInventory().owned_read_view();
                const auto cp = coupler.d_ale_old_heat_capacity->owned_read_view();
                const auto power = coupler.d_prescribed_heat_source->field().owned_read_view();
                auto destination = thermal_guess->owned_write_view();
                for (size_t owned = 0; owned < d_solver.d_mesh->num_owned_cells(); ++owned)
                {
                    const auto volume = accepted_cell_volumes[owned];
                    const auto next = detail::ale_thermal::predict(source(owned, 0),
                        volume * time_step * power(owned, 0), volume * density(owned, 0), cp(owned, 0),
                        options.liquid_thermodynamics->bounds(), options.gas_thermodynamics->bounds());
                    if (!next)
                    {
                        valid = 0;
                        break;
                    }
                    destination(owned, 0) = *next;
                }
            }
            // Empty owners participate. A disabled rank or any invalid cell
            // discards the tentative field on every rank before ghost sync.
            int all_valid{};
            Teuchos::reduceAll(
                *d_solver.d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MIN, 1, &valid, &all_valid);
            predicted = all_valid != 0;
        }
        if (!predicted)
        {
            auto destination = thermal_guess->owned_write_view();
            for (size_t owned = 0; owned < d_solver.d_mesh->num_owned_cells(); ++owned)
                destination(owned, 0) = source(owned, 0);
        }
        thermal_guess->sync_ghosts();
    }
}

/** @brief Seed target and material guesses from the accepted state. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::initialize_iteration()
{
    target_guess.assign(d_solver.d_mesh->num_owned_cells(), scalar_type{});
    density_guess.resize(d_solver.d_mesh->num_owned_cells());
    heat_capacity_guess.resize(d_solver.d_mesh->num_owned_cells());
    {
        const auto density = coupler.d_ale_old_density->owned_read_view();
        const auto heat_capacity = coupler.d_ale_old_heat_capacity->owned_read_view();
        for (size_t owned = 0; owned < d_solver.d_mesh->num_owned_cells(); ++owned)
        {
            density_guess[owned] = density(owned, 0);
            heat_capacity_guess[owned] = heat_capacity(owned, 0);
        }
    }
    // Pressure prescribes the exact swept flux on the moving top. Its global
    // source and trial geometry must therefore describe the same volume change.
    // The thermodynamic pool level can differ from accepted mesh coordinates
    // within the outer-corrector tolerance; it is not an exact geometric origin.
    accepted_mesh_level = coupler.d_ale_boundary->diagnostics().surface_elevation;
    top_area = coupler.d_ale_boundary->diagnostics().global_area;
    candidate_level = accepted_mesh_level;
    // A rate-only physical ledger preserves any accepted pool/mesh offset.
    // Remove that offset over this step in both pressure and swept geometry.
    // Recompute from restored accepted state and the current dt; a previous
    // step's numerical correction must not become the new physical predictor.
    mesh_volume_correction_rate =
        (static_cast<scalar_type>(accepted_surface.pool_volume) - accepted_mesh_volume) / time_step;
    for (size_t owned = 0; owned < target_guess.size(); ++owned)
    {
        const auto cell = static_cast<local_ordinal_type>(owned);
        if (coupler.d_volume_continuity_model->generation() != 0)
        {
            target_guess[owned] = coupler.d_volume_continuity_model->material_source_field().value(cell) +
                                  coupler.d_volume_continuity_model->slip_contribution_field().value(cell);
        }
        target_guess[owned] += mesh_volume_correction_rate *
                               (static_cast<scalar_type>(accepted_cell_volumes[owned]) / accepted_mesh_volume);
    }

    capture_gas_state();
}

/** @brief Restore accepted physics; internal replay may defer metric reconstruction. */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::restore_accepted(bool refresh_metrics)
{
    const auto restore_timing = d_solver.d_solver_timings.scope(SolverPhase::ALERestore);
    d_solver.clear_volume_continuity_target();
    coupler.clear_ale_pressure_boundary();
    coupler.d_ale_temperature_density = nullptr;
    coupler.d_active_ale.reset();
    if (coupler.d_ale_motion->has_active_trial())
    {
        coupler.d_ale_motion->rollback_trial();
    }
    if (refresh_metrics)
    {
        coupler.refresh_geometry_dependent_state();
        coupler.d_ale_boundary->refresh(coupler.d_free_surface_model->volumeMap());
    }
    pressure_snapshot.restore(d_solver.pressure());
    pressure_correction_snapshot.restore(d_solver.pressure_correction());
    velocity_snapshot.restore(d_solver.velocity());
    predictor_gradient_snapshot.restore(d_solver.predictor_pressure_gradient());
    predictor_velocity_snapshot.restore(d_solver.predictor_velocity());
    old_flux_snapshot.restore(d_solver.old_face_fluxes());
    projected_flux_snapshot.restore(d_solver.projected_face_fluxes());
    relative_flux_snapshot.restore(*coupler.d_mesh_relative_face_flux);
    bubble_slip_flux_snapshot.restore(*coupler.d_bubble_slip_volume_flux);
    temperature_snapshot.restore(d_solver.temperature());
    if (coupler.d_thermal_participant && accepted_thermal)
        coupler.d_thermal_participant->restore_state(
            refresh_metrics || !substep_thermal ? *accepted_thermal : *substep_thermal);
    if (coupler.d_thermal_participant)
        d_solver.temperature_equation().set_boundary_heat_flux_snapshot(accepted_thermal_flux);
    if (refresh_metrics)
    {
        mesh_volume_rate_snapshot.restore(*coupler.d_mesh_volume_rate);
        clear_level_snapshot.restore(*coupler.d_clear_level);
        pool_level_snapshot.restore(*coupler.d_pool_level);
        headspace_pressure_snapshot.restore(*coupler.d_headspace_pressure);
        occupancy_snapshot.restore(*coupler.d_pool_occupancy);
        continuity_residual_snapshot.restore(*coupler.d_continuity_residual);
    }
    if (prescribed_heat_snapshot)
        coupler.d_prescribed_heat_source->restore(*prescribed_heat_snapshot);
    d_solver.stored_material_properties().restore(material_snapshot);
    if (material_feedback_snapshot)
    {
        coupler.d_material_feedback_model->restore(*material_feedback_snapshot);
    }
    coupler.d_liquid_mass_inventory->restore(liquid_snapshot);
    coupler.d_free_surface_model->restore(free_surface_snapshot);
    coupler.d_species_surface_accounting = species_surface_snapshot;
    coupler.d_volume_continuity_model->restore(volume_model_snapshot);
    if (reacting_snapshot)
    {
        const auto gas_restore_timing = d_solver.d_solver_timings.scope(SolverPhase::GasRestore);
        if (refresh_metrics)
            coupler.d_reacting_gas_model->restore(*reacting_snapshot);
        else
            coupler.d_reacting_gas_model->restore_for_ale_replay(*reacting_snapshot);
    }
    if (void_snapshot)
        coupler.d_scalar_void_fraction_model->restore(*void_snapshot);
    d_solver.d_last_step_statistics = accepted_statistics;
    d_solver.pressure_velocity_residuals() = accepted_residuals;
    d_solver.d_last_volume_continuity_residuals = accepted_volume_residuals;
    d_solver.d_accepted_diagnostic_ale = accepted_solver_diagnostics;
    d_solver.d_time = accepted_time;
    d_solver.d_step_index = accepted_step;
    coupler.d_free_surface_history.resize(accepted_history_size);
    coupler.d_planar_ale_diagnostics = accepted_ale_diagnostics;
    coupler.d_pool_occupancy_volume_error = accepted_occupancy_volume_error;
}

/** @brief Begin the external thermal transaction inside the rollback boundary. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::begin_thermal_substep()
{
    if (coupler.d_thermal_participant)
    {
        coupler.d_thermal_participant->begin_substep(d_solver.d_time, time_step);
        substep_thermal = coupler.d_thermal_participant->capture_state();
        collective_detail::collective_local_validation(*d_solver.d_mesh, "ALE thermal substep state",
            [&]
            {
                if (!substep_thermal)
                    throw std::invalid_argument("Thermal participant returned a null substep state.");
            });
    }
}

/** @brief Move to a candidate geometry and publish its Picard coefficients. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::prepare_trial()
{
    const auto phase_timing = d_solver.d_solver_timings.scope(SolverPhase::ALEPrepare);
    scalar_type local_target_integral{};
    for (const auto value : target_guess)
        local_target_integral += value;
    scalar_type target_integral{};
    Teuchos::reduceAll(*d_solver.d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_target_integral,
        &target_integral);
    candidate_level = accepted_mesh_level + time_step * target_integral / top_area;
    {
        const auto geometry_timing = d_solver.d_solver_timings.scope(SolverPhase::ALEGeometry);
        if constexpr (std::same_as<Pack, DefaultTpetraTypes>)
        {
            // A rollback restores the accepted coordinates and can advance the mesh epoch.
            if (eqmom_transport)
                eqmom_transport->geometry = Reacting::eqmom_solver_detail::capture_planar_transport_geometry(
                    d_solver.projected_face_fluxes(), static_cast<std::size_t>(coupler.d_ale_boundary->axis()),
                    accepted_mesh_level, coupler.d_ale_boundary->name());
        }
        coupler.d_ale_motion->begin_trial(candidate_level, time_step);
        coupler.d_active_ale.emplace(
            FVM::make_validated_planar_ale_control_volume_state(*d_solver.d_mesh, *coupler.d_ale_motion));
        coupler.refresh_geometry_dependent_state();
    }
    if (coupler.d_prescribed_heat_source && coupler.d_prescribed_heat_source->has_interval_energy())
        coupler.d_prescribed_heat_source->refresh_interval_energy(d_solver.d_time, time_step);
    // Picard data from the preceding outer trial supplies the
    // new-time rho/cp coefficients. Accepted-old coefficients remain
    // in d_ale_old_* for the conservative transient RHS.
    {
        auto density = d_solver.stored_material_properties().density.owned_write_view();
        auto heat_capacity = d_solver.stored_material_properties().specific_heat_capacity.owned_write_view();
        for (size_t owned = 0; owned < d_solver.d_mesh->num_owned_cells(); ++owned)
        {
            density(owned, 0) = density_guess[owned];
            heat_capacity(owned, 0) = heat_capacity_guess[owned];
        }
    }
    d_solver.stored_material_properties().density.sync_ghosts();
    d_solver.stored_material_properties().specific_heat_capacity.sync_ghosts();
    coupler.d_ale_boundary->refresh(coupler.d_free_surface_model->volumeMap());
    coupler.d_ale_boundary->apply_kinematic_velocity(
        *coupler.d_active_ale, d_solver.boussinesq_velocity_boundary_cache());
}

/** @brief Solve and refine pressure/velocity against the same swept-volume target. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::advance_flow()
{
    if (coupler.d_ale_target_generation == std::numeric_limits<std::uint64_t>::max())
    {
        throw std::overflow_error("planarALE continuity-target generation exhausted.");
    }
    const auto solve_generation = ++coupler.d_ale_target_generation;
    const continuity_target_type solve_target(d_solver.d_mesh, target_guess, solve_generation);
    d_solver.set_volume_continuity_target(solve_target);
    coupler.configure_ale_pressure_boundary(solve_generation);
    d_solver.solve_flow(
        {coupler.d_active_ale ? &*coupler.d_active_ale : nullptr, coupler.d_mesh_relative_face_flux.get()});
    scalar_type local_solve_target_scale{};
    for (const auto value : target_guess)
    {
        local_solve_target_scale = std::max(local_solve_target_scale, std::abs(value));
    }
    scalar_type solve_target_scale{};
    Teuchos::reduceAll(*d_solver.d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_solve_target_scale,
        &solve_target_scale);
    const auto strict_pressure_tolerance =
        static_cast<scalar_type>(coupler.d_free_surface_options.coupling.volume_absolute_tolerance) / time_step +
        static_cast<scalar_type>(coupler.d_free_surface_options.coupling.volume_relative_tolerance) *
            std::max(scalar_type{1}, solve_target_scale);
    d_solver.refine_volume_continuity(coupler.d_free_surface_options.ale.maximum_correctors, strict_pressure_tolerance);
    coupler.form_mesh_relative_flux(d_solver.projected_face_fluxes());
}

/** @brief Preserve next guesses across accepted-state restoration. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::replay_trial(TrialState& trial)
{
    const auto phase_timing = d_solver.d_solver_timings.scope(SolverPhase::ALEReplay);
    std::vector<scalar_type> next_target;
    auto relaxation = static_cast<scalar_type>(coupler.d_free_surface_options.ale.relaxation);
    if (coupler.d_free_surface_options.ale.aitken)
    {
        SafeguardedAitken::Products local_products{}, global_products{};
        collective_detail::collective_local_validation(*d_solver.d_mesh, "ALE Aitken target residual",
            [&]
            {
                std::vector<double> residual(target_guess.size()), weights(target_guess.size());
                if (!std::isfinite(accepted_mesh_volume) || accepted_mesh_volume <= 0.0 || !std::isfinite(time_step) ||
                    time_step <= 0.0)
                    throw std::invalid_argument(
                        "ALE Aitken scaling requires positive finite accepted volume and time step.");
                for (size_t owned = 0; owned < target_guess.size(); ++owned)
                {
                    const auto volume = static_cast<double>(accepted_cell_volumes[owned]);
                    if (!std::isfinite(volume) || volume <= 0.0)
                        throw std::invalid_argument(
                            "ALE Aitken scaling requires positive finite accepted cell volumes.");
                    residual[owned] = static_cast<double>(trial.volume_trial->target().integrated_rate(
                                                              static_cast<local_ordinal_type>(owned)) -
                                                          target_guess[owned]) *
                                      static_cast<double>(time_step) / volume;
                    weights[owned] = volume / static_cast<double>(accepted_mesh_volume);
                }
                local_products = target_aitken->prepare(residual, weights);
            });
        Teuchos::reduceAll(*d_solver.d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM,
            static_cast<int>(local_products.size()), local_products.data(), global_products.data());
        relaxation = static_cast<scalar_type>(target_aitken->finish(global_products));
    }
    collective_detail::collective_local_validation(*d_solver.d_mesh, "ALE replay guesses",
        [&]
        {
            next_target.resize(target_guess.size());
            for (size_t owned = 0; owned < next_target.size(); ++owned)
            {
                next_target[owned] = target_guess[owned] + relaxation * (trial.volume_trial->target().integrated_rate(
                                                                             static_cast<local_ordinal_type>(owned)) -
                                                                            target_guess[owned]);
            }
            if (thermal_guess)
            {
                const auto source = d_solver.temperature().owned_read_view();
                auto destination = thermal_guess->owned_write_view();
                for (size_t owned = 0; owned < d_solver.d_mesh->num_owned_cells(); ++owned)
                    destination(owned, 0) = source(owned, 0);
            }
        });
    // No geometry-dependent consumer runs between this internal
    // rollback and the next candidate's begin_trial/refresh. Preserve
    // all accepted physical state now; reconstruct metrics only for
    // the candidate. Any exception (including begin/refresh failure)
    // reaches the eager restore below before leaving this function.
    if (thermal_guess)
        thermal_guess->sync_ghosts();
    restore_accepted(false);
    target_guess = std::move(next_target);
    density_guess = std::move(trial.next_density_guess);
    heat_capacity_guess = std::move(trial.next_heat_capacity_guess);
    previous_gas_state = std::move(trial.pending_gas_reference);
}

/** @brief Report the last physical residuals when correctors are exhausted. */
template<TpetraTypePack Pack>
[[noreturn]] void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::throw_nonconvergence() const
{
    std::ostringstream message;
    message << std::scientific << std::setprecision(std::numeric_limits<scalar_type>::max_digits10)
            << "planarALE outer level/continuity corrector did not converge in "
            << coupler.d_free_surface_options.ale.maximum_correctors
            << " iterations: level residual=" << last_level_residual << " m (tolerance=" << last_level_tolerance
            << "), target change=" << last_target_change << " m^3/s (tolerance=" << last_target_tolerance
            << "), continuity maximum=" << last_continuity_maximum
            << " m^3/s, mesh/pool-volume mismatch=" << last_pool_volume_mismatch
            << " m^3 (tolerance=" << last_pool_volume_tolerance
            << " m^3), material-state residual=" << last_material_state_residual
            << " (tolerance=" << state_relative_tolerance << "), gas-state residual=" << last_gas_state_residual
            << " (tolerance=" << state_relative_tolerance << "), thermal-state residual=" << last_thermal_state_residual
            << " (tolerance=1).";
    if (coupler.species_surface_enabled() && last_local_species.index != std::numeric_limits<std::size_t>::max())
        message << " Local largest species/event residual at entry " << last_local_species.index
                << ": before=" << last_local_species.before.value << ", after=" << last_local_species.after.value
                << ", before_cancellation_allowance=" << last_local_species.before.cancellation_allowance
                << ", after_cancellation_allowance=" << last_local_species.after.cancellation_allowance << '.';
    throw std::runtime_error(message.str());
}

/** @brief Eagerly roll back every accepted ledger, then rethrow the trial failure. */
template<TpetraTypePack Pack>
[[noreturn]] void MultiphysicsSolverCoupler<Pack>::PlanarALEStep::reject(std::exception_ptr failure)
{
    std::string reason = "unknown planarALE transaction failure";
    try
    {
        if (failure)
        {
            std::rethrow_exception(failure);
        }
    }
    catch (const std::exception& error)
    {
        reason = error.what();
    }
    catch (...)
    {
    }
    restore_accepted();
    coupler.d_planar_ale_diagnostics.rejected_transactions = accepted_ale_diagnostics.rejected_transactions + 1;
    coupler.d_planar_ale_diagnostics.last_rejection_reason = std::move(reason);
    std::rethrow_exception(failure);
}

/** @brief Initialize a planar-ALE step, then delegate its rollback-safe trial schedule. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::step_planar_ale()
{
    const auto timing = d_solver->d_solver_timings.scope(SolverPhase::ALE);
    d_ale_temperature_density = nullptr;
    if (d_solver->d_step_index == 0)
    {
        d_solver->temperature().sync_ghosts();
    }
    if (d_solver->d_physical_model_enabled)
    {
        refresh_physical_models();
    }
    initialize_free_surface_if_needed(true, d_solver->d_physical_model_enabled);
    initialize_planar_ale_if_needed();
    if (!d_ale_motion || !d_ale_boundary || !d_volume_continuity_model || !d_mesh_relative_face_flux ||
        !d_bubble_slip_volume_flux || !d_mesh_volume_rate || !d_continuity_residual || !d_ale_old_density ||
        !d_ale_old_heat_capacity)
    {
        throw std::logic_error("planarALE did not initialize its geometry, flux, and volume-source owners.");
    }

    PlanarALEStep transaction(*this);
    if constexpr (std::same_as<Pack, DefaultTpetraTypes>)
    {
        if (d_reacting_gas_model && d_reacting_gas_model->options().eqmom)
        {
            Reacting::eqmom_source_detail::EqmomNodePreview preview(
                d_solver->d_mesh->owned_cell_map()->getComm(), d_reacting_gas_model.get());
            try
            {
                transaction.run();
            }
            catch (...)
            {
                preview.close_collectively();
                throw;
            }
            preview.close_collectively();
            return;
        }
    }
    transaction.run();
}

} // namespace SimpleFluid
