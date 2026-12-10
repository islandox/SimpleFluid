/** @file ReactingVesselThermal.cc
 * @brief Hidden ReactingMixtureCoupler coordination for opt-in VesselThermal participants.
 */
#include "solvers/details/ReactingVesselThermal.hh"

#include "equations/CollectiveValidation.hh"

#include <Teuchos_CommHelpers.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace SimpleFluid::Reacting::reacting_vessel_thermal_detail
{
namespace
{
using low_mach_detail::check;
using vessel_thermal_detail::validate_uniform_signature;
} // namespace

ReactingVesselThermal::PreviewSession::PreviewSession(
    const ReactingVesselThermal& owner, const LowMachMixtureSolver::Mesh& mesh, double accepted_time, double time_step)
    : d_participant(owner.participant())
{
    const std::string signature = validate_uniform_signature(mesh, *d_participant, "Vessel thermal preview start");
    collective_detail::collective_local_validation(mesh, "Vessel thermal preview signature and baseline",
        [&]
        {
            check(signature == owner.configuration_signature(),
                "ThermalStepParticipant configuration signature changed before preview.");
            check(std::isfinite(accepted_time) && std::isfinite(time_step) && time_step > 0.0,
                "Vessel thermal preview requires finite accepted time and positive timestep.");
        });
    collective_detail::collective_local_validation(mesh, "Vessel thermal preview baseline capture",
        [&]
        {
            d_accepted_state = d_participant->capture_state();
            check(bool(d_accepted_state), "ThermalStepParticipant::capture_state returned null before begin_substep.");
        });

    try
    {
        SP<const vessel_thermal_detail::Participant::State> substep_baseline;
        collective_detail::collective_local_validation(
            mesh, "Vessel thermal begin_substep", [&] { d_participant->begin_substep(accepted_time, time_step); });
        collective_detail::collective_local_validation(mesh, "Vessel thermal substep baseline capture",
            [&]
            {
                substep_baseline = d_participant->capture_state();
                check(
                    bool(substep_baseline), "ThermalStepParticipant::capture_state returned null after begin_substep.");
                d_transaction = std::make_unique<vessel_thermal_detail::Transaction>(d_participant,
                    owner.recipient_phase(), accepted_time, time_step, owner.configuration_signature(),
                    std::move(substep_baseline), owner.d_minimum_relaxation);
            });
    }
    catch (...)
    {
        restore_accepted(mesh);
        throw;
    }
}

void ReactingVesselThermal::PreviewSession::restore_accepted(const LowMachMixtureSolver::Mesh& mesh)
{
    if (d_restored)
        return;
    collective_detail::collective_local_validation(mesh, "Vessel thermal restore accepted baseline after preview",
        [&] { d_participant->restore_state(*d_accepted_state); });
    d_restored = true;
}

ReactingVesselThermal::CommitStaging::CommitStaging(SP<vessel_thermal_detail::Participant> participant,
    SP<const vessel_thermal_detail::Participant::State> prior_accepted)
    : d_participant(std::move(participant)), d_prior_accepted(std::move(prior_accepted))
{
}

void ReactingVesselThermal::CommitStaging::rollback(const LowMachMixtureSolver::Mesh& mesh)
{
    if (d_finished || !d_participant || !d_prior_accepted)
        return;
    collective_detail::collective_local_validation(mesh, "Vessel thermal rollback to prior accepted state",
        [&] { d_participant->restore_state(*d_prior_accepted); });
    d_finished = true;
}

void ReactingVesselThermal::CommitStaging::publish() noexcept
{
    if (d_finished)
        return;
    d_participant->commit();
    d_finished = true;
}

ReactingVesselThermal::ReactingVesselThermal(const LowMachMixtureSolver& flow, const ReactingMixtureOptions& options)
{
    const auto& mesh = *flow.mesh();
    const auto& cfg = options.vessel_thermal;
    const auto& flow_options = flow.options();
    collective_detail::collective_local_validation(mesh, "Vessel thermal coupler attachment capability",
        [&]
        {
            check(bool(cfg) && bool(cfg->participant),
                "Attached vessel thermal coupling requires a non-null ThermalStepParticipant.");
            check(std::isfinite(cfg->minimum_relaxation) && cfg->minimum_relaxation > 0.0 &&
                      cfg->minimum_relaxation <= 1.0,
                "Vessel thermal minimum_relaxation must lie in (0, 1].");
            check(flow_options.thermal_mode == PhaseThermalMode::Equilibrium,
                "Phase 4 vessel thermal coupling requires PhaseThermalMode::Equilibrium.");
            check(
                cfg->recipient_phase < flow_options.phase_roles.size() &&
                    flow_options.phase_roles[cfg->recipient_phase].role == LowMachMixtureSolver::PhaseRole::BulkLiquid,
                "Vessel thermal recipient_phase must identify a PhaseRole::BulkLiquid phase.");
            check(options.liquid_phase == cfg->recipient_phase || flow_options.phase_roles[cfg->recipient_phase].role ==
                                                                      LowMachMixtureSolver::PhaseRole::BulkLiquid,
                "Vessel thermal recipient_phase must be a BulkLiquid phase.");
        });
    collective_detail::require_uniform_value(mesh, cfg->recipient_phase, "Vessel thermal recipient phase index");
    collective_detail::require_uniform_value(mesh, cfg->minimum_relaxation, "Vessel thermal minimum relaxation");
    d_participant = cfg->participant;
    d_recipient_phase = cfg->recipient_phase;
    d_minimum_relaxation = cfg->minimum_relaxation;
    d_signature = validate_uniform_signature(mesh, *d_participant, "Vessel thermal coupler initialization");
}

ReactingVesselThermal::PreviewSession ReactingVesselThermal::begin_preview(
    const LowMachMixtureSolver& flow, double accepted_time, double time_step) const
{
    return PreviewSession(*this, *flow.mesh(), accepted_time, time_step);
}

ReactingVesselThermal::CommitStaging ReactingVesselThermal::prepare_commit(const LowMachMixtureSolver::Mesh& mesh,
    const std::shared_ptr<const vessel_thermal_detail::Candidate>& candidate) const
{
    const std::string signature = validate_uniform_signature(mesh, *d_participant, "Vessel thermal commit");
    collective_detail::collective_local_validation(mesh, "Vessel thermal candidate preparation",
        [&]
        {
            check(signature == d_signature, "ThermalStepParticipant configuration signature changed before commit.");
            check(bool(candidate) && bool(candidate->state),
                "Committed trial is missing its retained ThermalStepParticipant candidate state.");
        });
    SP<const vessel_thermal_detail::Participant::State> prior_accepted;
    collective_detail::collective_local_validation(mesh, "Vessel thermal accepted state capture before commit",
        [&]
        {
            prior_accepted = d_participant->capture_state();
            check(bool(prior_accepted), "ThermalStepParticipant::capture_state returned null before commit.");
        });

    CommitStaging staged(d_participant, std::move(prior_accepted));
    try
    {
        collective_detail::collective_local_validation(mesh, "Vessel thermal candidate restore before validation",
            [&] { d_participant->restore_state(*candidate->state); });
        collective_detail::collective_local_validation(
            mesh, "Vessel thermal candidate validation", [&] { d_participant->validate_commit(); });
    }
    catch (...)
    {
        staged.rollback(mesh);
        throw;
    }
    return staged;
}

SP<const vessel_thermal_detail::Participant::State> ReactingVesselThermal::checkpoint(
    const LowMachMixtureSolver::Mesh& mesh) const
{
    const std::string signature = validate_uniform_signature(mesh, *d_participant, "Vessel thermal checkpoint");
    SP<const vessel_thermal_detail::Participant::State> saved;
    collective_detail::collective_local_validation(mesh, "Vessel thermal checkpoint capture",
        [&]
        {
            check(
                signature == d_signature, "ThermalStepParticipant configuration signature changed before checkpoint.");
            saved = d_participant->capture_state();
            check(bool(saved), "ThermalStepParticipant::capture_state returned null during checkpoint.");
        });
    return saved;
}

ReactingVesselThermal::CommitStaging ReactingVesselThermal::prepare_restore(
    const LowMachMixtureSolver::Mesh& mesh, const SP<const vessel_thermal_detail::Participant::State>& saved) const
{
    const std::string signature = validate_uniform_signature(mesh, *d_participant, "Vessel thermal restore");
    collective_detail::collective_local_validation(mesh, "Vessel thermal checkpoint restore preflight",
        [&]
        {
            check(signature == d_signature, "ThermalStepParticipant configuration signature changed before restore.");
            check(bool(saved), "Vessel thermal checkpoint has no saved participant state.");
        });
    SP<const vessel_thermal_detail::Participant::State> prior_accepted;
    collective_detail::collective_local_validation(mesh, "Vessel thermal accepted state capture before restore",
        [&]
        {
            prior_accepted = d_participant->capture_state();
            check(bool(prior_accepted), "ThermalStepParticipant::capture_state returned null before restore.");
        });

    CommitStaging staged(d_participant, std::move(prior_accepted));
    try
    {
        collective_detail::collective_local_validation(
            mesh, "Vessel thermal checkpoint restoration", [&] { d_participant->restore_state(*saved); });
    }
    catch (...)
    {
        staged.rollback(mesh);
        throw;
    }
    return staged;
}

MixtureVesselThermalDiagnostics ReactingVesselThermal::summarize_diagnostics(
    const LowMachMixtureSolver::Mesh& mesh, const LowMachMixtureSolver::VesselThermalReceipt& receipt) const
{
    const std::size_t local_faces = receipt.face_receipts.size();
    std::size_t global_faces = 0;
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_faces, &global_faces);
    MixtureVesselThermalDiagnostics summary;
    summary.configuration_signature = receipt.configuration_signature;
    summary.recipient_phase = receipt.recipient_phase;
    summary.interval_start_s = receipt.interval_start_s;
    summary.time_step_s = receipt.time_step_s;
    summary.geometry_epoch = receipt.geometry_epoch;
    summary.evaluations = receipt.evaluations;
    summary.maximum_residual = receipt.maximum_residual;
    summary.outward_energy_j = receipt.outward_energy_j;
    summary.fluid_heat_added_j = receipt.fluid_heat_added_j;
    summary.local_active_faces = local_faces;
    summary.global_active_faces = global_faces;
    return summary;
}
} // namespace SimpleFluid::Reacting::reacting_vessel_thermal_detail
