/** @file LowMachConservation.hh
 * @brief Private physical conservation ledger for a converged low-Mach trial.
 */
#pragma once

#include "solvers/details/LowMachMixtureSolverInternal.hh"

namespace SimpleFluid::Reacting::low_mach_detail
{
SIMPLEFLUID_SOLVERS_LOCAL Solver::Vector stored_drift_momentum(
    const Solver::CellState& cell, size_t phase, double mass);
}

namespace SimpleFluid::Reacting::vented_detail
{
struct SIMPLEFLUID_SOLVERS_LOCAL EscapeTotals;
}

namespace SimpleFluid::Reacting::viscous_momentum_detail
{
struct SIMPLEFLUID_SOLVERS_LOCAL WallLedger;
}

namespace SimpleFluid::Reacting
{
struct SIMPLEFLUID_SOLVERS_LOCAL LowMachMixtureSolver::Implementation::ConservationLedger
{
    struct Inputs
    {
        Implementation& flow;
        const State& accepted;
        const State& trial;
        Diagnostics& result;
        std::span<const CellSources> sources;
        const vented_detail::EscapeTotals& escaped;
        const eqmom_native_detail::SourceBatch* eqmom_sources;
        const PressureConditionedThermalBatch* thermal_batch;
        const FVM::ALEControlVolumeState* ale;
        double dt;
        bool capillary, sectional_thermal, balanced_forcing, split_impulse;
        std::span<const std::vector<double>> old_caloric_scales, new_caloric_scales, eqmom_source_energy;
        std::span<const PressureConditionedThermalEvaluation> thermal_evaluations;
        std::span<const double> wall_energy, turb_energy;
        double caloric_transport_magnitude, phase_work_magnitude, turb_fourier_exchange_j,
            energy_transport_operand_magnitude;
        const std::array<low_mach_detail::NativeSum, 3>& pressure_debit;
        const viscous_momentum_detail::WallLedger& wall_ledger;
        // The final turbulence advance consumes these same local impulse terms.
        std::array<low_mach_detail::NativeSum, 3>& local_reynolds_impulse;
        double& local_reynolds_scale;
    };

    explicit ConservationLedger(Inputs inputs);
    void validate();

private:
    void accumulate_owned();
    void validate_mass_and_energy();
    void validate_qbmm_shape();
    void validate_population_numbers();
    void validate_species();
    void validate_momentum();
    void accumulate_reynolds_impulse();

    const Inputs inputs;
    const Mesh& mesh;
    const std::size_t nc, np, ns;
    double old_mass = 0, new_mass = 0, external_mass = 0;
    detail::CompensatedSum<double> old_energy, new_energy, external_energy, wall_heat_added_local;
    detail::CompensatedSum<double> caloric_storage_scale, caloric_source_scale, energy_operand_scale;
    std::vector<double> old_species, new_species, source_species;
    std::array<low_mach_detail::NativeSum, 3> momentum_change, external_momentum, body_momentum, other_momentum;
    Vector momentum_operand_scale{};
};
} // namespace SimpleFluid::Reacting
