/**
 * @file PlanarALE.hh
 * @brief Private accepted snapshot and trial storage for one planar-ALE step.
 */
#pragma once

#include "MoM/details/EqmomPopulationStepper.hh"
#include "solvers/FieldStateTransaction.hh"
#include "solvers/MultiphysicsSolverCoupler.hh"
#include "solvers/SafeguardedAitken.hh"
#include "solvers/details/ALEReplayGuard.hh"
#include "solvers/details/ALESpeciesSnapshot.hh"
#include "solvers/details/ALESpeciesVisit.hh"
#include "solvers/details/LowMachEqmomFacade.hh"

#include <array>
#include <concepts>
#include <cstddef>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace SimpleFluid
{

/** @brief Own one accepted snapshot and the trial schedule for a planar-ALE step.
 * Preview lifetimes span each corrector. Rollback and collectives are explicit.
 */
template<TpetraTypePack Pack> struct MultiphysicsSolverCoupler<Pack>::PlanarALEStep
{
    using GasReference = detail::ale_species::SnapshotReference;

    struct EqmomTransportPlan
    {
        Reacting::eqmom_solver_detail::EqmomPlanarTransportGeometry geometry;
        std::vector<double> temperature, pressure;
        std::vector<Reacting::eqmom_source_detail::SubstepSchedule> source_schedule;
    };

    /** Preview ownership lasts through commit or internal replay of one corrector. */
    struct TrialState
    {
        std::optional<typename liquid_mass_inventory_type::PhaseChangePreview> temperature_mass_preview;
        std::vector<scalar_type> next_density_guess, next_heat_capacity_guess;
        GasReference pending_gas_reference;
        std::optional<typename liquid_mass_inventory_type::PhaseChangePreview> liquid_preview;
        std::optional<typename free_surface_model_type::UpdatePreview> surface_preview;
        std::optional<FreeSurfaceAccountingPreview> species_accounting;
        const field_type* trial_mass = nullptr;
        std::vector<scalar_type> new_material_volume;
        std::optional<face_flux_field_type> carrier_material_volume_flux;
        std::optional<typename volume_continuity_model_type::Trial> volume_trial;
        scalar_type material_state_residual{}, gas_state_residual{}, gas_inventory_residual{};
        std::array<scalar_type, ALEConvergenceObservation::gas_field_count> gas_field_residual{};
        scalar_type boundary_energy{}, energy_residual{}, energy_scale{};
        scalar_type level_residual{}, level_tolerance{}, target_tolerance{};
        continuity_residual_type final_continuity;
        scalar_type pool_volume_mismatch{}, pool_volume_tolerance{}, thermal_residual{};
        bool converged = false;
    };

    MultiphysicsSolverCoupler& coupler;
    solver_type& d_solver;
    FieldStateSnapshot<field_type> pressure_snapshot;
    FieldStateSnapshot<field_type> pressure_correction_snapshot;
    FieldStateSnapshot<velocity_field_type> velocity_snapshot;
    FieldStateSnapshot<velocity_field_type> predictor_gradient_snapshot;
    FieldStateSnapshot<velocity_field_type> predictor_velocity_snapshot;
    FieldStateSnapshot<face_flux_field_type> old_flux_snapshot;
    FieldStateSnapshot<face_flux_field_type> projected_flux_snapshot;
    FieldStateSnapshot<face_flux_field_type> relative_flux_snapshot;
    FieldStateSnapshot<face_flux_field_type> bubble_slip_flux_snapshot;
    FieldStateSnapshot<field_type> mesh_volume_rate_snapshot;
    FieldStateSnapshot<field_type> temperature_snapshot;
    FieldStateSnapshot<field_type> clear_level_snapshot;
    FieldStateSnapshot<field_type> pool_level_snapshot;
    FieldStateSnapshot<field_type> headspace_pressure_snapshot;
    FieldStateSnapshot<field_type> occupancy_snapshot;
    FieldStateSnapshot<field_type> continuity_residual_snapshot;
    std::optional<typename prescribed_heat_source_type::StateSnapshot> prescribed_heat_snapshot;
    const typename material_type::StateSnapshot material_snapshot;
    std::optional<typename material_feedback_model_type::StateSnapshot> material_feedback_snapshot;
    const typename liquid_mass_inventory_type::StateSnapshot liquid_snapshot;
    const typename free_surface_model_type::StateSnapshot free_surface_snapshot;
    const detail::surface_species::Accounting species_surface_snapshot;
    const typename volume_continuity_model_type::StateSnapshot volume_model_snapshot;
    std::optional<typename reacting_gas_model_type::StateSnapshot> reacting_snapshot;
    std::optional<typename scalar_void_fraction_model_type::StateSnapshot> void_snapshot;
    const step_statistics_type accepted_statistics;
    const residual_type accepted_residuals;
    const continuity_residual_type accepted_volume_residuals;
    const std::optional<typename solver_type::DiagnosticALEState> accepted_solver_diagnostics;
    const scalar_type accepted_time;
    const int accepted_step;
    const std::size_t accepted_history_size;
    const PlanarALEStepDiagnostics accepted_ale_diagnostics;
    const scalar_type accepted_occupancy_volume_error;

    // Iteration history belongs to this accepted substep and survives only internal replay.
    std::optional<SafeguardedAitken> target_aitken;
    std::vector<std::size_t> population_substeps;
    bool population_schedule_changed = false;
    detail::ale_species::ReplayGuard replay_guard;
    struct RetryCertified
    {
    };
    std::vector<real_t> accepted_cell_volumes;
    scalar_type accepted_mesh_volume{}, old_energy{}, time_step{};
    std::vector<scalar_type> old_material_volume, accepted_alpha;
    free_surface_diagnostics_type accepted_surface;
    SP<const typename thermal_participant_type::State> accepted_thermal, substep_thermal;
    SP<const typename temperature_equation_type::boundary_cache_type> accepted_thermal_flux;
    std::unique_ptr<field_type> thermal_guess;
    std::vector<scalar_type> target_guess, density_guess, heat_capacity_guess;
    GasReference previous_gas_state;
    std::optional<detail::ale_species::LiquidOnlySlots> gas_slots;
    std::optional<EqmomTransportPlan> eqmom_transport;
    scalar_type accepted_mesh_level{}, top_area{}, candidate_level{}, mesh_volume_correction_rate{};
    scalar_type last_level_residual{}, last_target_change{}, last_continuity_maximum{};
    scalar_type last_level_tolerance{}, last_target_tolerance{}, last_pool_volume_mismatch{},
        last_pool_volume_tolerance{};
    scalar_type last_material_state_residual{}, last_gas_state_residual{}, last_thermal_state_residual{};
    detail::ale_species::SnapshotMaximum last_local_species;
    // A schedule change can replay a corrector without appending residual history.
    std::size_t gas_trace_corrector = 0;
    static constexpr scalar_type state_relative_tolerance{1.0e-10};
    std::vector<scalar_type> level_residual_history, target_change_history, continuity_maximum_history;
    std::vector<scalar_type> material_state_residual_history, gas_state_residual_history;

    explicit PlanarALEStep(MultiphysicsSolverCoupler& owner);
    void run();

    template<class Model>
    static std::optional<typename Model::StateSnapshot> capture_optional(const std::unique_ptr<Model>& model);
    void capture_geometry_and_energy();
    void capture_thermal_state();
    void initialize_iteration();
    void capture_gas_state();
    detail::ale_species::SnapshotLayout gas_state_layout() const;
    void capture_eqmom_thermodynamic_state();
    template<class Sink> void visit_gas_state(Sink& sink) const;

    void restore_accepted(bool refresh_metrics = true);
    void begin_thermal_substep();
    void prepare_trial();
    void advance_flow();
    void advance_temperature(TrialState& trial);
    void advance_gas();
    void advance_eqmom_transport(reacting_gas_model_type& gas, std::span<const Reacting::CellSpeciesState> before,
        std::span<const double> volumes, std::span<const real_t> old_volumes, field_type& number_escape)
        requires std::same_as<Pack, DefaultTpetraTypes>;

    void evaluate_material_state(TrialState& trial);
    void evaluate_gas_state(TrialState& trial);
    void preview_surface(TrialState& trial);
    scalar_type update_bubble_slip_flux();
    void preview_volume_balance(TrialState& trial);
    void validate_energy_balance(TrialState& trial);
    std::pair<continuity_residual_type, scalar_type> evaluate_continuity(const TrialState& trial);
    scalar_type evaluate_thermal_residual();
    void evaluate_convergence(TrialState& trial, int corrector);

    void publish_diagnostics(const TrialState& trial, const MeshMotionDiagnostics& motion_diagnostics, int corrector);
    void commit_trial(const TrialState& trial, int corrector);
    void replay_trial(TrialState& trial);
    [[noreturn]] void throw_nonconvergence() const;
    [[noreturn]] void reject(std::exception_ptr failure);
};

} // namespace SimpleFluid
