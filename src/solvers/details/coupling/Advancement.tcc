/**
 * @file Advancement.tcc
 * @brief Controller dispatch, fixed-grid physics ordering and failure recovery.
 */

#include "equations/BoussFiniteVapor.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/FieldStateTransaction.hh"
#include "solvers/MultiphysicsSolverCoupler.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>

namespace SimpleFluid
{

/**
 * @brief Advance or mirror the scalar void-fraction model for one step.
 *
 * @tparam Pack Tpetra type pack.
 * @param time_step Physical time-step size.
 */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::update_void_fraction_models(scalar_type time_step)
{
    if (!d_scalar_void_fraction_model)
    {
        return;
    }

    if (d_reacting_gas_model && d_reacting_gas_model->supplies_void_fraction())
    {
        d_scalar_void_fraction_model->mirror(d_reacting_gas_model->alpha_g(), time_step);
        return;
    }

    if (!d_scalar_void_fraction_driver)
        d_scalar_void_fraction_driver.emplace(d_solver->d_mesh);
    d_scalar_void_fraction_driver->advance(*d_scalar_void_fraction_model, time_step,
        d_reacting_gas_model ? &d_reacting_gas_model->source_alpha_reaction() : nullptr,
        d_boiling_source_model ? &d_boiling_source_model->source_alpha_boil() : nullptr);

    // This is the sole accepted steam-inventory completion point.  It must
    // immediately follow the scalar explicit update so the same accepted
    // source and collapse are used for liquid-mass accounting.
    if (d_boiling_source_model)
    {
        d_boiling_source_model->complete_void_fraction_update(
            time_step, *d_scalar_void_fraction_model, d_free_surface_model != nullptr);
    }
}

/**
 * @brief Advance optional sources whose state is needed by temperature transport.
 *
 * @tparam Pack Tpetra type pack.
 * @param time_step Physical time-step size.
 * @return true when Schema-owned reacting gas must be advanced after temperature.
 */
template<TpetraTypePack Pack>
bool MultiphysicsSolverCoupler<Pack>::advance_pre_temperature_models(scalar_type time_step)
{
    const auto phase_timing = d_solver->d_solver_timings.scope(SolverPhase::PreTemperatureModels);
    prepare_bouss_wall_heat(time_step);
    if (d_reacting_gas_model && d_reacting_gas_model->options().bouss_reference)
        collective_detail::collective_local_validation(*d_solver->d_mesh, "Updated Bouss scalar cp",
            [&]
            {
                const auto cp = d_reacting_gas_model->options().bouss_reference->heatCapacity;
                for (std::size_t owned = 0; owned < d_solver->d_mesh->num_owned_cells(); ++owned)
                    if (d_solver->stored_material_properties().specific_heat_capacity.value(
                            static_cast<local_ordinal_type>(owned)) != cp)
                        throw std::invalid_argument(
                            "Updated variable cp is outside the fixed-capacity Bouss vapor contract.");
            });

    const bool species_before_temperature =
        d_reacting_gas_model && d_reacting_gas_model->enabled() && d_reacting_gas_model->species_enabled() &&
        d_reacting_gas_model->options().source_schedule == ReactingSourceSchedule::BeforeTemperature;
    const auto species_after_temperature = d_reacting_gas_model && d_reacting_gas_model->enabled() &&
                                           d_reacting_gas_model->supplies_void_fraction() &&
                                           !species_before_temperature;
    if (species_before_temperature)
    {
        if (species_surface_enabled())
            collective_detail::collective_local_validation(*d_solver->d_mesh, "Species surface pre-advance receipt",
                [&]
                {
                    d_species_surface_accounting.require_before_advance(
                        d_reacting_gas_model->species_event_receipt(), d_solver->d_time);
                });
        const auto gas_timing = d_solver->d_solver_timings.scope(SolverPhase::Gas);
        d_reacting_gas_transport_driver->advance(d_solver->d_time + time_step, time_step, d_solver->temperature(),
            d_solver->pressure(), d_solver->velocity(), d_solver->projected_face_fluxes(),
            d_solver->stored_material_properties());
    }

    if (!species_after_temperature)
    {
        if (d_boiling_source_model)
        {
            if (!d_scalar_void_fraction_model)
            {
                throw std::runtime_error("Boiling requires the authoritative scalar void model.");
            }
            d_boiling_source_model->update(time_step, d_solver->temperature(), d_solver->stored_material_properties(),
                *d_scalar_void_fraction_model,
                d_reacting_gas_model && d_reacting_gas_model->enabled()
                    ? &d_reacting_gas_model->source_alpha_reaction()
                    : nullptr);
        }
        update_void_fraction_models(time_step);
    }

    return species_after_temperature;
}

/**
 * @brief Advance temperature-dependent models and refresh transport fields.
 *
 * Required authoritative fields are checked here, after upstream models have
 * had their normal opportunity to publish them.
 *
 * @tparam Pack Tpetra type pack.
 * @param time_step Physical time-step size.
 * @param species_after_temperature Whether Schema-owned reacting gas advances in this phase.
 */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::advance_post_temperature_models(
    scalar_type time_step, bool species_after_temperature)
{
    const auto phase_timing = d_solver->d_solver_timings.scope(SolverPhase::PostTemperatureModels);
    if (species_after_temperature)
    {
        {
            const auto gas_timing = d_solver->d_solver_timings.scope(SolverPhase::Gas);
            d_reacting_gas_transport_driver->advance(d_solver->d_time + time_step, time_step, d_solver->temperature(),
                d_solver->pressure(), d_solver->velocity(), d_solver->projected_face_fluxes(),
                d_solver->stored_material_properties());
        }
        update_void_fraction_models(time_step);
    }

    if (d_reacting_gas_model && d_reacting_gas_model->enabled() && d_reacting_gas_model->species_enabled())
    {
        d_reacting_gas_model->refresh_species_thermodynamics(d_solver->d_time + time_step, d_solver->temperature(),
            d_solver->pressure(), d_solver->velocity(), d_solver->stored_material_properties());
        // Only the supplied EOS can change void in this thermal refresh.
        // step() publishes the complete interval rate after all final refreshes.
        if (!d_reacting_gas_model->options().bouss_reference)
            update_void_fraction_models(time_step);
    }
    refresh_material_feedback(d_solver->d_time + time_step);
    advance_free_surface(time_step);
    if (auto* turbulence = d_solver->find_turbulence_model())
    {
        turbulence->refresh_effective_properties(
            d_solver->stored_material_properties(), d_solver->d_model_options.reference_density);
    }
}

/** @brief Pass numeric carrier, storage, and source inputs to the temperature equation stage. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::advance_temperature_transport(scalar_type time_step)
{
    const field_type* power_release = d_boiling_source_model
        ? &d_boiling_source_model->condensation_latent_heat_release() : nullptr;
    if (d_reacting_gas_model && d_reacting_gas_model->enabled() && d_reacting_gas_model->species_enabled())
    {
        if (!d_combined_heat_release)
            d_combined_heat_release = std::make_unique<field_type>(d_solver->d_mesh, "combinedReactionHeat");
        collective_detail::collective_local_validation(*d_solver->d_mesh, "Combined reaction thermal source", [&]
        {
            for (size_t c = 0; c < d_solver->d_mesh->num_owned_cells(); ++c)
            {
                const auto cell = static_cast<local_ordinal_type>(c);
                const auto value = d_reacting_gas_model->thermal_source().value(cell) +
                    (power_release ? power_release->value(cell) : scalar_type{});
                if (!std::isfinite(value)) throw std::runtime_error("Nonfinite combined reaction heat source.");
                d_combined_heat_release->set_owned_value(cell, value);
            }
        });
        d_combined_heat_release->sync_ghosts();
        power_release = d_combined_heat_release.get();
    }
    const typename solver_type::TemperatureTransportInputs inputs{d_active_ale ? &*d_active_ale : nullptr,
        d_active_ale && d_liquid_mass_inventory ? &d_liquid_mass_inventory->cellMassInventory() : nullptr,
        d_active_ale ? d_ale_old_heat_capacity.get() : nullptr,
        d_reacting_gas_model && d_reacting_gas_model->options().bouss_reference
            ? d_bouss_temperature_density.get()
            : (d_active_ale ? d_ale_temperature_density : nullptr),
        d_active_ale ? d_mesh_relative_face_flux.get() : nullptr,
        d_boiling_source_model ? &d_boiling_source_model->latent_heat_sink() : nullptr, power_release};
    validate_bouss_wall_heat();
    try
    {
        d_solver->advance_temperature_transport(time_step, inputs);
    }
    catch (...)
    {
        restore_bouss_wall_heat();
        throw;
    }
    restore_bouss_wall_heat();
}

/** Capture only for SAS or typed species. Restore actions replay in registration order. */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::capture_fixed_grid_state(
    AcceptedStateRollback& physics_rollback, typename solver_type::turbulence_model_type* sas_model)
{
    if (d_material_feedback_model)
        physics_rollback.capture_model(*d_material_feedback_model);
    if (d_scalar_void_fraction_model)
        physics_rollback.capture_model(*d_scalar_void_fraction_model);
    if (d_reacting_gas_model)
        physics_rollback.add([this, saved = d_reacting_gas_model->snapshot()]
            { d_reacting_gas_model->restore_for_initialization_rollback(saved); });
    if (d_boiling_source_model)
        physics_rollback.capture_model(*d_boiling_source_model);
    if (d_free_surface_model)
        physics_rollback.capture_model(*d_free_surface_model);
    if (d_liquid_mass_inventory)
        physics_rollback.capture_model(*d_liquid_mass_inventory);
    physics_rollback.capture_model(d_species_surface_accounting);
    for (auto* field :
        {d_clear_level.get(), d_pool_level.get(), d_headspace_pressure.get(), d_pool_occupancy.get()})
        if (field)
            physics_rollback.capture(*field);
    physics_rollback.add(
        [this, history_size = d_free_surface_history.size(), occupancy_error = d_pool_occupancy_volume_error,
            failed = d_free_surface_step_failed]
        {
            d_free_surface_history.resize(history_size);
            d_pool_occupancy_volume_error = occupancy_error;
            d_free_surface_step_failed = failed;
        });
    physics_rollback.capture(d_solver->temperature());
    for (const auto& [name, source] : d_solver->stored_temperature_sources().entries())
        physics_rollback.capture(source->field());
    physics_rollback.capture(d_solver->pressure());
    physics_rollback.capture(d_solver->pressure_correction());
    physics_rollback.capture(d_solver->velocity());
    physics_rollback.capture(d_solver->predictor_pressure_gradient());
    physics_rollback.capture(d_solver->predictor_velocity());
    physics_rollback.capture(d_solver->old_face_fluxes());
    physics_rollback.capture(d_solver->projected_face_fluxes());
    physics_rollback.add(
        [this, residuals = d_solver->pressure_velocity_residuals(),
            volume = d_solver->d_last_volume_continuity_residuals]
        {
            d_solver->pressure_velocity_residuals() = residuals;
            d_solver->d_last_volume_continuity_residuals = volume;
        });
    physics_rollback.add([this, saved = d_solver->stored_material_properties().snapshot()]
        { d_solver->stored_material_properties().restore(saved); });
    if (sas_model)
        physics_rollback.add([sas_model, saved = sas_model->snapshot()] { sas_model->restore(saved); });
    physics_rollback.add(
        [this, saved = d_solver->d_last_nonlinear_result] { d_solver->d_last_nonlinear_result = saved; });
    physics_rollback.add(
        [this, time = d_solver->d_time, step = d_solver->d_step_index,
            statistics = d_solver->d_last_step_statistics, primary_initialized = d_solver->d_primary_fields_initialized]
        {
            d_solver->d_time = time;
            d_solver->d_step_index = step;
            d_solver->d_last_step_statistics = statistics;
            d_solver->d_primary_fields_initialized = primary_initialized;
        });
}

/** Flow acceptance distinguishes a rejected nonlinear solve from a later model failure. */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::advance_fixed_grid(bool transactional_physics, bool& flow_accepted)
{
    if (d_solver->d_step_index == 0)
    {
        d_solver->temperature().sync_ghosts();
    }
    if (d_solver->d_physical_model_enabled)
    {
        refresh_physical_models();
    }
    initialize_free_surface_if_needed(true, d_solver->d_physical_model_enabled, transactional_physics);
    // Intermediate mirrors supply current void to thermal/material models.
    // Retain the interval's starting value independently of those refreshes.
    const bool mirror_species = d_reacting_gas_model && d_reacting_gas_model->enabled() &&
                                d_reacting_gas_model->species_enabled() && d_scalar_void_fraction_model;
    std::vector<scalar_type> step_start_alpha;
    if (mirror_species)
        collective_detail::collective_local_validation(*d_solver->d_mesh, "Step-start species void",
            [&]
            {
                step_start_alpha.resize(d_solver->d_mesh->num_owned_cells());
                for (std::size_t owned = 0; owned < step_start_alpha.size(); ++owned)
                    step_start_alpha[owned] =
                        d_scalar_void_fraction_model->alpha_g().value(static_cast<local_ordinal_type>(owned));
            });
    if (auto* turbulence = d_solver->find_turbulence_model())
    {
        turbulence->refresh_effective_properties(
            d_solver->stored_material_properties(), d_solver->d_model_options.reference_density);
    }

    d_solver->solve_flow({d_active_ale ? &*d_active_ale : nullptr, d_mesh_relative_face_flux.get()});
    flow_accepted = true;
    const auto time_step = d_solver->d_problem.time_options().time_step;
    d_solver->advance_turbulence(time_step);
    const auto species_after_temperature = advance_pre_temperature_models(time_step);
    advance_temperature_transport(time_step);
    advance_post_temperature_models(time_step, species_after_temperature);
    if (mirror_species)
    {
        // Include the final temperature and headspace-pressure EOS refresh.
        d_scalar_void_fraction_model->mirror(d_reacting_gas_model->alpha_g(), time_step);
        auto& source = d_scalar_void_fraction_model->d_source_alpha_total;
        for (std::size_t owned = 0; owned < step_start_alpha.size(); ++owned)
        {
            const auto cell = static_cast<local_ordinal_type>(owned);
            source.set_owned_value(cell,
                (d_scalar_void_fraction_model->alpha_g().value(cell) - step_start_alpha[owned]) / time_step);
        }
        source.sync_ghosts();
    }

    d_solver->finish_step();
    if (d_free_surface_model)
    {
        record_free_surface_history();
    }
}

/**
 * @brief Advance the solution by one time step.
 *
 * Performs: face-flux computation, momentum advance, pressure projection,
 * corrected face fluxes, and semi-implicit temperature advance.  Periodic
 * boundary synchronisation is applied at the start of the first step and
 * after the updates.
 *
 * @tparam Pack Tpetra type pack.
 * @throws std::logic_error if incompatible Schema-owned reacting gas coupling is active.
 * @throws std::runtime_error if an enabled model lacks its required fraction field.
 */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::step()
{
    const auto phase_timing = d_solver->d_solver_timings.scope(SolverPhase::Step);
    d_solver->validate_pressure_velocity_selection();
    validate_step_coupling();
    if (d_prescribed_heat_source && d_prescribed_heat_source->has_interval_energy())
        d_prescribed_heat_source->refresh_interval_energy(d_solver->d_time, d_solver->time_step());
    if (d_free_surface_model && d_free_surface_options.mode == FreeSurfaceMode::PlanarALE)
    {
        // begin_step() intentionally clears per-step numerical statistics.
        // Preserve the last accepted report outside the ALE transaction so a
        // rejected later step restores it rather than publishing a cleared
        // or partially accumulated trial report.
        const auto accepted_statistics = d_solver->d_last_step_statistics;
        const auto accepted_volume_residuals = d_solver->d_last_volume_continuity_residuals;
        d_solver->begin_step();
        try
        {
            step_planar_ale();
        }
        catch (...)
        {
            d_solver->d_last_step_statistics = accepted_statistics;
            d_solver->d_last_volume_continuity_residuals = accepted_volume_residuals;
            throw;
        }
        return;
    }
    AcceptedStateRollback physics_rollback;
    auto* sas_model = d_solver->find_turbulence_model();
    const bool active_sas =
        sas_model && sas_model->type() == TurbulenceModelType::SSTKOmegaSAS && sas_model->options().sas.enabled;
    const bool transactional_physics = active_sas ||
        (d_reacting_gas_model && d_reacting_gas_model->enabled() && d_reacting_gas_model->species_enabled());
    if (sas_model)
        sas_model->validate_time_mode(d_solver->d_problem.time_options().physical_time);
    if (transactional_physics)
        capture_fixed_grid_state(physics_rollback, sas_model);
    const bool nonlinear_flow =
        d_solver->d_problem.time_options().pressure_velocity_coupling == PressureVelocityCoupling::CoupledNonlinear;
    // Preserve accepted reports and primary ghosts until the private flow
    // solve succeeds. Model refresh occurs once outside all NOX callbacks.
    if (!nonlinear_flow)
        d_solver->begin_step();
    std::optional<typename material_type::StateSnapshot> nonlinear_material_snapshot;
    std::optional<typename material_feedback_model_type::StateSnapshot> nonlinear_feedback_snapshot;
    std::optional<typename reacting_gas_model_type::StateSnapshot> nonlinear_gas_snapshot;
    std::optional<typename scalar_void_fraction_model_type::StateSnapshot> nonlinear_void_snapshot;
    if (nonlinear_flow && !transactional_physics)
    {
        nonlinear_material_snapshot.emplace(d_solver->stored_material_properties().snapshot());
        if (d_material_feedback_model)
            nonlinear_feedback_snapshot.emplace(d_material_feedback_model->snapshot());
        if (d_reacting_gas_model)
            nonlinear_gas_snapshot.emplace(d_reacting_gas_model->snapshot());
        if (d_scalar_void_fraction_model)
            nonlinear_void_snapshot.emplace(d_scalar_void_fraction_model->snapshot());
    }
    bool flow_accepted = false;
    const bool free_surface_active = d_free_surface_model != nullptr;
    try
    {
        advance_fixed_grid(transactional_physics, flow_accepted);
    }
    catch (...)
    {
        restore_bouss_wall_heat();
        if (nonlinear_flow && !flow_accepted && !transactional_physics)
        {
            d_solver->stored_material_properties().restore(*nonlinear_material_snapshot);
            if (nonlinear_feedback_snapshot)
                d_material_feedback_model->restore(*nonlinear_feedback_snapshot);
            if (nonlinear_gas_snapshot)
                d_reacting_gas_model->restore(*nonlinear_gas_snapshot);
            if (nonlinear_void_snapshot)
                d_scalar_void_fraction_model->restore(*nonlinear_void_snapshot);
            if (auto* turbulence = d_solver->find_turbulence_model())
                turbulence->refresh_effective_properties(
                    d_solver->stored_material_properties(), d_solver->d_model_options.reference_density);
        }
        if (transactional_physics)
        {
            d_solver->invalidate_pressure_predictor();
            physics_rollback.restore();
        }
        if (!transactional_physics && (free_surface_active || (nonlinear_flow && flow_accepted)))
        {
            d_free_surface_step_failed = true;
        }
        throw;
    }
}

/** @brief Drive only this controller's coupled step, preserving core progress formatting. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::step(ProgressStream& progress)
{
    step();
    if (d_solver->d_mesh->owned_cell_map()->getComm()->getRank() == 0)
        progress.write(d_solver->step_index(), d_solver->d_problem.time_options().steps, d_solver->time(),
            d_solver->last_step_statistics());
}
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::run(int steps)
{
    if (steps < 0)
        throw std::invalid_argument("MultiphysicsSolverCoupler::run steps cannot be negative.");
    for (int i = 0; i < steps; ++i)
        step();
}
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::run(int steps, ProgressStream& progress)
{
    if (steps < 0)
        throw std::invalid_argument("MultiphysicsSolverCoupler::run steps cannot be negative.");
    const auto final_step = d_solver->d_step_index + steps;
    for (int i = 0; i < steps; ++i)
    {
        step();
        if (d_solver->d_mesh->owned_cell_map()->getComm()->getRank() == 0)
            progress.write(d_solver->step_index(), final_step, d_solver->time(), d_solver->last_step_statistics());
    }
}
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::run()
{
    run(d_solver->d_problem.time_options().steps);
}
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::run(ProgressStream& progress)
{
    run(d_solver->d_problem.time_options().steps, progress);
}

} // namespace SimpleFluid
