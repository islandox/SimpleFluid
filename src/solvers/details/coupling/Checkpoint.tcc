/**
 * @file Checkpoint.tcc
 * @brief Coupling interval capture, replay and acceptance.
 */

#include "equations/BoussFiniteVapor.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/FieldStateTransaction.hh"
#include "solvers/MultiphysicsSolverCoupler.hh"
#include "solvers/details/coupling/Configuration.hh"

#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <limits>
#include <memory>
#include <utility>

namespace SimpleFluid
{

/** Complete physical interval state. Geometry epochs and preview nonces stay monotonic. */
template<TpetraTypePack Pack> struct MultiphysicsSolverCoupler<Pack>::CouplingState
{
    const MultiphysicsSolverCoupler* owner = nullptr;
    std::string configuration;
    std::vector<const void*> model_owners;
    std::vector<std::pair<field_type*, FieldStateSnapshot<field_type>>> scalar_fields;
    std::vector<std::pair<velocity_field_type*, FieldStateSnapshot<velocity_field_type>>> vector_fields;
    std::vector<std::pair<face_flux_field_type*, FieldStateSnapshot<face_flux_field_type>>> face_fields;
    std::vector<std::pair<volumetric_source_type*, bool>> sources;
    SP<const typename thermal_participant_type::State> thermal;
    SP<const typename temperature_equation_type::boundary_cache_type> thermal_flux;
    typename ale_motion_type::StateSnapshot geometry;
    typename material_type::StateSnapshot material;
    typename material_feedback_model_type::StateSnapshot feedback;
    typename liquid_mass_inventory_type::StateSnapshot liquid;
    std::optional<typename free_surface_model_type::StateSnapshot> surface;
    detail::surface_species::Accounting species_surface;
    std::optional<typename volume_continuity_model_type::StateSnapshot> continuity;
    std::optional<typename reacting_gas_model_type::StateSnapshot> gas;
    std::optional<typename scalar_void_fraction_model_type::StateSnapshot> void_state;
    std::optional<typename prescribed_heat_source_type::StateSnapshot> prescribed_heat;
    std::optional<typename solver_type::DiagnosticALEState> solver_diagnostics;
    std::vector<scalar_type> pressure_update_history;
    std::vector<std::vector<scalar_type>> pressure_correction_history;
    scalar_type time = {}, time_step = {}, occupancy_error = {};
    int step_index = 0;
    bool primary_initialized = false, failed = false;
    step_statistics_type statistics;
    residual_type residuals;
    continuity_residual_type volume_residuals;
    NonlinearSolveResult nonlinear_result;
    PlanarALEStepDiagnostics ale_diagnostics;
    size_t history_size = 0;
};

template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::set_thermal_step_participant(SP<thermal_participant_type> participant)
{
    collective_detail::collective_local_validation(*d_solver->d_mesh, "ALE thermal participant installation",
        [&]
        {
            if (participant && d_reacting_gas_model && d_reacting_gas_model->options().bouss_reference)
                throw std::invalid_argument(
                    "A finite Bouss cp*T/latent owner cannot also own native phase-U thermal coupling.");
            if (!d_active_coupling_checkpoint.expired() || d_active_ale ||
                (d_ale_motion && d_ale_motion->has_active_trial()))
                throw std::logic_error("Cannot replace thermal participant during a live coupling transaction.");
            if (participant && (!d_solver->physical_transport_enabled()))
                throw std::invalid_argument("Thermal participant requires mapped physical temperature transport.");
        });
    int local = participant ? 1 : 0, low = 0, high = 0;
    Teuchos::reduceAll(*d_solver->d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MIN, 1, &local, &low);
    Teuchos::reduceAll(*d_solver->d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local, &high);
    if (low != high)
        throw std::invalid_argument("Thermal participant installation differs across ranks.");
    std::string signature;
    collective_detail::collective_local_validation(*d_solver->d_mesh, "ALE thermal configuration",
        [&]
        {
            if (participant)
                signature = participant->configuration_signature();
            if (signature.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
                throw std::invalid_argument("Thermal configuration signature is too large.");
        });
    auto comm = d_solver->d_mesh->owned_cell_map()->getComm();
    int root_size = static_cast<int>(signature.size());
    Teuchos::broadcast(*comm, 0, 1, &root_size);
    std::string root_signature = comm->getRank() == 0 ? signature : std::string(root_size, '\0');
    if (root_size)
        Teuchos::broadcast(*comm, 0, root_size, root_signature.data());
    collective_detail::collective_local_validation(*d_solver->d_mesh, "ALE thermal rank agreement",
        [&]
        {
            if (signature != root_signature)
                throw std::invalid_argument("Thermal participant configuration must agree on every rank.");
        });
    // Removing a participant removes its prescribed thermal boundary snapshot.
    if (d_thermal_participant && !participant)
        d_solver->temperature_equation().set_boundary_heat_flux_snapshot(
            std::make_shared<const typename temperature_equation_type::boundary_cache_type>(
                typename temperature_equation_type::boundary_cache_type{{}, d_solver->d_mesh}));
    d_thermal_participant = std::move(participant);
}

template<TpetraTypePack Pack> std::string MultiphysicsSolverCoupler<Pack>::coupling_configuration_signature() const
{
    auto time_options = d_solver->d_problem.time_options();
    time_options.time_step = 1.0; // Subcycling may change dt; configuration may not change.
    std::vector<std::pair<std::string, bool>> sources;
    for (const auto& [name, source] : d_solver->stored_temperature_sources().entries())
        sources.emplace_back(name, true); // Enabled flags are checkpointed physical source state.
    return (d_thermal_participant ? d_thermal_participant->configuration_signature() : std::string{}) +
           (d_free_surface_model
                   ? coupling_detail::encode_headspace_metadata(d_free_surface_model->headspace().metadata())
                   : std::string{}) +
           coupling_detail::encode_free_surface_options(d_free_surface_options) +
           coupling_detail::encode_planar_ale_runtime_options(time_options, d_solver->d_problem.linear_options(),
               d_solver->pressure_linear_solver_options(), d_solver->momentum_linear_solver_options(),
               d_solver->d_model_options, d_material_feedback_model ? &d_material_feedback_model->options() : nullptr,
               d_reacting_gas_model ? &d_reacting_gas_model->options() : nullptr,
               d_solver->d_problem.boundary_conditions(), sources, d_solver->has_mutable_mesh_handle(),
               d_solver->physical_transport_enabled(), d_solver->stored_turbulence_model().enabled(),
               d_boiling_source_model && d_boiling_source_model->enabled(),
               d_scalar_void_fraction_explicitly_configured, d_solver->stored_material_properties().has_updater(),
               d_solver->stored_temperature_sources().has_dynamic_updates());
}

template<TpetraTypePack Pack> auto MultiphysicsSolverCoupler<Pack>::create_coupling_checkpoint() -> CouplingCheckpoint
{
    collective_detail::collective_local_validation(*d_solver->d_mesh, "ALE coupling checkpoint",
        [&]
        {
            if (!planar_ale_enabled() || !d_active_coupling_checkpoint.expired() || d_active_ale ||
                d_free_surface_step_failed ||
                d_solver->d_problem.time_options().pressure_velocity_coupling != PressureVelocityCoupling::PISO)
                throw std::logic_error(
                    "Coupling checkpoints require idle, healthy planar ALE/PISO and no live checkpoint.");
        });
    validate_collective_model_state();
    validate_planar_ale_support(d_free_surface_options);
    initialize_free_surface_if_needed(true, false);
    initialize_planar_ale_if_needed();
    auto saved = std::make_shared<CouplingState>();
    saved->owner = this;
    saved->configuration = coupling_configuration_signature();
    saved->model_owners = {d_ale_motion.get(), d_free_surface_model.get(), d_liquid_mass_inventory.get(),
        d_volume_continuity_model.get(), d_material_feedback_model.get(), d_reacting_gas_model.get(),
        d_scalar_void_fraction_model.get(), d_prescribed_heat_source.get(), d_thermal_participant.get()};
    if (d_thermal_participant)
        saved->thermal = d_thermal_participant->capture_state();
    if (d_thermal_participant)
        collective_detail::collective_local_validation(*d_solver->d_mesh, "ALE thermal checkpoint state",
            [&]
            {
                if (d_thermal_participant && !saved->thermal)
                    throw std::invalid_argument("Thermal participant returned a null checkpoint state.");
            });
    saved->thermal_flux = d_solver->temperature_equation().boundary_heat_flux();
    saved->geometry = d_ale_motion->snapshot();
    for (auto* field :
        {&d_solver->pressure(), &d_solver->pressure_correction(), &d_solver->temperature(), d_clear_level.get(),
            d_pool_level.get(), d_headspace_pressure.get(), d_pool_occupancy.get(), d_mesh_volume_rate.get(),
            d_continuity_residual.get(), d_ale_old_density.get(), d_ale_old_heat_capacity.get()})
        saved->scalar_fields.emplace_back(field, FieldStateSnapshot(*field));
    for (auto* field :
        {&d_solver->velocity(), &d_solver->predictor_pressure_gradient(), &d_solver->predictor_velocity()})
        saved->vector_fields.emplace_back(field, FieldStateSnapshot(*field));
    for (auto* field : {&d_solver->old_face_fluxes(), &d_solver->projected_face_fluxes(),
             d_mesh_relative_face_flux.get(), d_bubble_slip_volume_flux.get()})
        saved->face_fields.emplace_back(field, FieldStateSnapshot(*field));
    for (const auto& [name, source] : d_solver->stored_temperature_sources().entries())
    {
        saved->sources.emplace_back(source.get(), source->enabled());
        saved->scalar_fields.emplace_back(&source->field(), FieldStateSnapshot(source->field()));
    }
    saved->material = d_solver->stored_material_properties().snapshot();
    saved->feedback = d_material_feedback_model->snapshot();
    saved->liquid = d_liquid_mass_inventory->snapshot();
    saved->surface.emplace(d_free_surface_model->snapshot());
    saved->species_surface = d_species_surface_accounting;
    saved->continuity.emplace(d_volume_continuity_model->snapshot());
    if (d_reacting_gas_model)
        saved->gas.emplace(d_reacting_gas_model->snapshot());
    if (d_scalar_void_fraction_model)
        saved->void_state.emplace(d_scalar_void_fraction_model->snapshot());
    if (d_prescribed_heat_source)
        saved->prescribed_heat.emplace(d_prescribed_heat_source->snapshot());
    saved->solver_diagnostics=d_solver->d_accepted_diagnostic_ale;
    saved->pressure_update_history=d_solver->d_pressure_update_history;
    saved->pressure_correction_history=d_solver->d_correction_norms_by_step;
    saved->time = d_solver->d_time;
    saved->time_step = d_solver->time_step();
    saved->step_index = d_solver->d_step_index;
    saved->primary_initialized = d_solver->d_primary_fields_initialized;
    saved->failed = d_free_surface_step_failed;
    saved->statistics = d_solver->d_last_step_statistics;
    saved->residuals = d_solver->pressure_velocity_residuals();
    saved->volume_residuals = d_solver->d_last_volume_continuity_residuals;
    saved->nonlinear_result = d_solver->d_last_nonlinear_result;
    saved->ale_diagnostics = d_planar_ale_diagnostics;
    saved->occupancy_error = d_pool_occupancy_volume_error;
    saved->history_size = d_free_surface_history.size();
    d_active_coupling_checkpoint = saved;
    return CouplingCheckpoint(std::move(saved));
}

template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::validate_coupling_checkpoint(const CouplingCheckpoint& checkpoint) const
{
    const auto& saved = checkpoint.d_state;
    collective_detail::collective_local_validation(*d_solver->d_mesh, "ALE interval checkpoint validation",
        [&]
        {
            const std::vector<const void*> owners{d_ale_motion.get(), d_free_surface_model.get(),
                d_liquid_mass_inventory.get(), d_volume_continuity_model.get(), d_material_feedback_model.get(),
                d_reacting_gas_model.get(), d_scalar_void_fraction_model.get(), d_prescribed_heat_source.get(),
                d_thermal_participant.get()};
            if (!saved || saved->owner != this || saved.get() != d_active_coupling_checkpoint.lock().get() ||
                saved->model_owners != owners || saved->configuration != coupling_configuration_signature() ||
                d_active_ale || !d_ale_motion || d_ale_motion->has_active_trial() ||
                d_free_surface_history.size() < saved->history_size)
                throw std::invalid_argument("Coupling checkpoint is stale, foreign, active, or reconfigured.");
            size_t index = 0;
            if (saved->sources.size() != d_solver->stored_temperature_sources().entries().size())
                throw std::invalid_argument("Coupling source registry changed after checkpoint.");
            for (const auto& [name, source] : d_solver->stored_temperature_sources().entries())
                if (saved->sources[index++].first != source.get())
                    throw std::invalid_argument("Coupling source ownership changed after checkpoint.");
        });
}

template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::restore_coupling_checkpoint(const CouplingCheckpoint& checkpoint)
{
    validate_coupling_checkpoint(checkpoint);
    const auto& saved = *checkpoint.d_state;
    d_solver->clear_volume_continuity_target();
    clear_ale_pressure_boundary();
    d_ale_temperature_density = nullptr;
    d_active_ale.reset();
    d_ale_motion->restore(saved.geometry);
    refresh_geometry_dependent_state();
    d_ale_boundary->refresh(d_free_surface_model->volumeMap());
    for (const auto& [field, state] : saved.scalar_fields)
        state.restore(*field);
    for (const auto& [field, state] : saved.vector_fields)
        state.restore(*field);
    for (const auto& [field, state] : saved.face_fields)
        state.restore(*field);
    for (const auto& [source, enabled] : saved.sources)
        source->set_enabled(enabled);
    d_solver->stored_material_properties().restore(saved.material);
    d_material_feedback_model->restore(saved.feedback);
    d_liquid_mass_inventory->restore(saved.liquid);
    d_free_surface_model->restore(*saved.surface);
    d_species_surface_accounting = saved.species_surface;
    d_volume_continuity_model->restore(*saved.continuity);
    if (saved.gas)
        d_reacting_gas_model->restore(*saved.gas);
    if (saved.void_state)
        d_scalar_void_fraction_model->restore(*saved.void_state);
    if (saved.prescribed_heat)
        d_prescribed_heat_source->restore(*saved.prescribed_heat);
    if (saved.thermal)
        d_thermal_participant->restore_state(*saved.thermal);
    if (d_thermal_participant)
        d_solver->temperature_equation().set_boundary_heat_flux_snapshot(saved.thermal_flux);
    d_solver->d_accepted_diagnostic_ale=saved.solver_diagnostics;
    d_solver->d_pressure_update_history=saved.pressure_update_history;
    d_solver->d_correction_norms_by_step=saved.pressure_correction_history;
    d_solver->d_time = saved.time;
    d_solver->set_time_step(saved.time_step);
    d_solver->d_step_index = saved.step_index;
    d_solver->d_primary_fields_initialized = saved.primary_initialized;
    d_free_surface_step_failed = saved.failed;
    d_solver->d_last_step_statistics = saved.statistics;
    d_solver->pressure_velocity_residuals() = saved.residuals;
    d_solver->d_last_volume_continuity_residuals = saved.volume_residuals;
    d_solver->d_last_nonlinear_result = saved.nonlinear_result;
    d_planar_ale_diagnostics = saved.ale_diagnostics;
    d_pool_occupancy_volume_error = saved.occupancy_error;
    // A valid checkpoint preserves the accepted prefix; trials only append.
    d_free_surface_history.resize(saved.history_size);
}

template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::validate_coupling_checkpoint_acceptance(
    const CouplingCheckpoint& checkpoint) const
{
    validate_coupling_checkpoint(checkpoint);
    collective_detail::collective_local_validation(*d_solver->d_mesh, "ALE interval acceptance",
        [&]
        {
            if (d_free_surface_step_failed)
                throw std::logic_error("A failed coupling interval cannot be accepted.");
            if (d_prescribed_heat_source && d_prescribed_heat_source->has_interval_energy())
            {
                const auto end = d_prescribed_heat_source->interval_end_time();
                // A clock-scale tolerance can exceed a short energy interval and
                // accept its budget without executing any physical substep.
                const auto tolerance = scalar_type{32} * std::numeric_limits<scalar_type>::epsilon() *
                                       d_prescribed_heat_source->interval_duration();
                if (!std::isfinite(d_solver->d_time) || std::abs(d_solver->d_time - end) > tolerance)
                    throw std::logic_error(
                        "Accept the complete prescribed_heat-energy interval, not a partial subcycle.");
            }
        });
}

template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::accept_coupling_checkpoint(CouplingCheckpoint& checkpoint)
{
    validate_coupling_checkpoint_acceptance(checkpoint);
    d_active_coupling_checkpoint.reset();
    checkpoint.d_state.reset();
}

template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::set_coupling_interval_energy(
    std::span<const scalar_type> owned_cell_energy_joules, scalar_type interval_duration)
{
    collective_detail::collective_local_validation(*d_solver->d_mesh, "Coupling interval source selection",
        [&]
        {
            const auto checkpoint = d_active_coupling_checkpoint.lock();
            if (checkpoint && d_solver->d_time != checkpoint->time)
                throw std::logic_error("Restore the coupling checkpoint before replacing an interval energy budget.");
            if (!planar_ale_enabled() || !d_prescribed_heat_source || d_active_ale ||
                (d_ale_motion && d_ale_motion->has_active_trial()))
                throw std::logic_error(
                    "Interval energy requires an idle planar ALE solver with a prescribed_heat source.");
        });
    d_prescribed_heat_source->set_interval_energy(owned_cell_energy_joules, d_solver->d_time, interval_duration);
}

} // namespace SimpleFluid
