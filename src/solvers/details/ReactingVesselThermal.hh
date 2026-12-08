/** @file ReactingVesselThermal.hh
 * @brief Hidden ReactingMixtureCoupler coordination for opt-in VesselThermal participants.
 */
#pragma once

#include "solvers/ReactingMixtureCoupler.hh"
#include "solvers/details/LowMachVesselThermal.hh"

#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace SimpleFluid::Reacting::reacting_vessel_thermal_detail
{
class SIMPLEFLUID_SOLVERS_LOCAL ReactingVesselThermal
{
public:
    class SIMPLEFLUID_SOLVERS_LOCAL PreviewSession
    {
    public:
        PreviewSession(const ReactingVesselThermal& owner, const LowMachMixtureSolver::Mesh& mesh, double accepted_time,
            double time_step);
        ~PreviewSession();

        PreviewSession(PreviewSession&& other) noexcept
            : d_participant(std::move(other.d_participant)), d_accepted_state(std::move(other.d_accepted_state)),
              d_transaction(std::move(other.d_transaction)), d_restored(std::exchange(other.d_restored, true))
        {
        }
        PreviewSession(const PreviewSession&) = delete;
        PreviewSession& operator=(const PreviewSession&) = delete;
        PreviewSession& operator=(PreviewSession&&) = delete;

        [[nodiscard]] vessel_thermal_detail::Transaction& transaction() noexcept { return *d_transaction; }
        void rollback(const LowMachMixtureSolver::Mesh& mesh) noexcept;
        void finish(const LowMachMixtureSolver::Mesh& mesh);

    private:
        SP<vessel_thermal_detail::Participant> d_participant;
        SP<const vessel_thermal_detail::Participant::State> d_accepted_state;
        std::unique_ptr<vessel_thermal_detail::Transaction> d_transaction;
        bool d_restored = false;
    };

    class SIMPLEFLUID_SOLVERS_LOCAL CommitStaging
    {
    public:
        CommitStaging(SP<vessel_thermal_detail::Participant> participant,
            SP<const vessel_thermal_detail::Participant::State> prior_accepted);

        CommitStaging(CommitStaging&& other) noexcept
            : d_participant(std::move(other.d_participant)), d_prior_accepted(std::move(other.d_prior_accepted)),
              d_finished(std::exchange(other.d_finished, true))
        {
        }
        CommitStaging(const CommitStaging&) = delete;
        CommitStaging& operator=(const CommitStaging&) = delete;
        CommitStaging& operator=(CommitStaging&&) = delete;

        void rollback(const LowMachMixtureSolver::Mesh& mesh) noexcept;
        void disarm() noexcept { d_finished = true; }
        void publish() noexcept;

    private:
        SP<vessel_thermal_detail::Participant> d_participant;
        SP<const vessel_thermal_detail::Participant::State> d_prior_accepted;
        bool d_finished = false;
    };

    ReactingVesselThermal(const LowMachMixtureSolver& flow, const ReactingMixtureOptions& options);

    [[nodiscard]] PreviewSession begin_preview(
        const LowMachMixtureSolver& flow, double accepted_time, double time_step) const;

    [[nodiscard]] CommitStaging prepare_commit(const LowMachMixtureSolver::Mesh& mesh,
        const std::shared_ptr<const vessel_thermal_detail::Candidate>& candidate) const;

    [[nodiscard]] SP<const vessel_thermal_detail::Participant::State> checkpoint(
        const LowMachMixtureSolver::Mesh& mesh) const;

    [[nodiscard]] CommitStaging prepare_restore(
        const LowMachMixtureSolver::Mesh& mesh, const SP<const vessel_thermal_detail::Participant::State>& saved) const;

    [[nodiscard]] MixtureVesselThermalDiagnostics summarize_diagnostics(
        const LowMachMixtureSolver::Mesh& mesh, const LowMachMixtureSolver::VesselThermalReceipt& receipt) const;

    [[nodiscard]] const SP<vessel_thermal_detail::Participant>& participant() const noexcept { return d_participant; }
    [[nodiscard]] std::size_t recipient_phase() const noexcept { return d_recipient_phase; }
    [[nodiscard]] const std::string& configuration_signature() const noexcept { return d_signature; }

private:
    SP<vessel_thermal_detail::Participant> d_participant;
    std::size_t d_recipient_phase = 0;
    double d_minimum_relaxation = 0.1;
    std::string d_signature;
};
} // namespace SimpleFluid::Reacting::reacting_vessel_thermal_detail
