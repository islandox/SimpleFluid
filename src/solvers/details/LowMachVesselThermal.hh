/** @file LowMachVesselThermal.hh
 * @brief Hidden Low-Mach wall-energy integration and ThermalStepParticipant transaction support.
 */
#pragma once

#include "FVM/BoundaryCache.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/ThermalStepParticipant.hh"
#include "solvers/details/LowMachMixtureSolverInternal.hh"

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting::vessel_thermal_detail
{
using Participant = ThermalStepParticipant<DefaultTpetraTypes>;
using BoundaryCache = FVM::MeshBoundaryCache<DefaultTpetraTypes, LowMachMixtureSolver::Mesh>;

struct SIMPLEFLUID_SOLVERS_LOCAL Candidate
{
    SP<const Participant::State> state;
};

[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL std::string validate_uniform_signature(
    const LowMachMixtureSolver::Mesh& mesh, const Participant& participant, std::string_view context);

class SIMPLEFLUID_SOLVERS_LOCAL Transaction
{
public:
    Transaction(SP<Participant> participant, std::size_t recipient_phase, double interval_start_s, double time_step_s,
        std::string expected_signature, SP<const Participant::State> substep_baseline, double minimum_relaxation);

    ~Transaction();

    Transaction(const Transaction&) = delete;
    Transaction& operator=(const Transaction&) = delete;

    void begin_flow_preview(const LowMachMixtureSolver::Mesh& mesh, const LowMachMixtureSolver::Options& options,
        const LowMachMixtureSolver::State& accepted);

    void evaluate_trial_flux(const SP<const LowMachMixtureSolver::Mesh>& mesh,
        const LowMachMixtureSolver::Options& options, const LowMachMixtureSolver::State& thermodynamic_guess,
        const LowMachMixtureSolver::State& trial_state, std::span<const std::vector<double>> advected_volumes,
        std::vector<double>& cell_wall_heat_added_j);

    [[nodiscard]] double evaluate_residual(const SP<const LowMachMixtureSolver::Mesh>& mesh,
        const LowMachMixtureSolver::Options& options, const LowMachMixtureSolver::State& trial_state);

    void prepare_next_guess(const LowMachMixtureSolver::Mesh& mesh, const LowMachMixtureSolver::Options& options,
        const LowMachMixtureSolver::State& current_guess_state, const LowMachMixtureSolver::State& recovered_state);

    void apply_standalone_guess_updates(const LowMachMixtureSolver::Mesh& mesh,
        const LowMachMixtureSolver::Options& options, LowMachMixtureSolver::State& next_guess_state,
        std::span<const unsigned char> updated_by_fourier);

    [[nodiscard]] std::pair<std::shared_ptr<const Candidate>, LowMachMixtureSolver::VesselThermalReceipt>
    capture_converged_result(const LowMachMixtureSolver::Mesh& mesh, std::uint64_t geometry_epoch);

    void restore_substep_baseline(const LowMachMixtureSolver::Mesh& mesh);

    [[nodiscard]] std::size_t recipient_phase() const noexcept { return d_recipient_phase; }
    [[nodiscard]] std::span<const double> wall_conductances() const noexcept { return d_wall_conductances; }
    [[nodiscard]] double last_residual() const noexcept { return d_last_residual; }

private:
    SP<Participant> d_participant;
    std::size_t d_recipient_phase = 0;
    double d_interval_start_s = 0.0;
    double d_time_step_s = 0.0;
    std::string d_expected_signature;
    SP<const Participant::State> d_substep_baseline;
    double d_minimum_relaxation = 0.1;

    bool d_has_trial_mutation = false;
    bool d_has_previous_guess = false;
    bool d_has_nonzero_flux = false;
    int d_evaluations = 0;
    double d_last_residual = 0.0;

    std::vector<double> d_current_guess_T;
    std::vector<double> d_current_cell_power;
    std::vector<double> d_previous_guess_T;
    std::vector<double> d_previous_cell_power;
    std::vector<double> d_wall_conductances;
    std::vector<unsigned char> d_active_boundary_cell;
    std::vector<double> d_next_cell_temperature;
    std::vector<LowMachMixtureSolver::VesselThermalFaceReceipt> d_current_face_receipts;
    double d_local_outward_energy_j = 0.0;
    double d_global_outward_energy_j = 0.0;

    struct AitkenHolder;
    std::unique_ptr<AitkenHolder> d_aitken;
};
} // namespace SimpleFluid::Reacting::vessel_thermal_detail
