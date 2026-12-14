/** @file LowMachPressureClosure.hh
 * @brief Pressure interval, caloric feasibility and per-corrector recovery.
 */
#pragma once

#include "solvers/details/LowMachCaloricRecovery.hh"
#include "solvers/details/LowMachMixtureSolverInternal.hh"
#include <exception>
#include <vector>

namespace SimpleFluid::Reacting
{
/** One bounded pressure solve. Source callbacks have already completed.
 * Only recovered caloric state, warm starts and diagnostics are updated here.
 */
struct SIMPLEFLUID_SOLVERS_LOCAL LowMachMixtureSolver::Implementation::PressureClosure
{
    Implementation& flow;
    State& trial;
    Diagnostics& result;
    double dt;
    const vented_detail::Boundary* vented;
    const PressureConditionedThermalBatch* thermal_batch;
    const eqmom_native_detail::SourceBatch* eqmom_sources;
    bool capillary, sectional_thermal, forced_explicit_family;
    bool has_fourier_stages;
    const std::vector<std::vector<double>>& adv_volumes;
    const std::vector<std::vector<double>>& caloric_energy_target;
    std::vector<std::vector<double>>& conditioned_temperature_resolution;
    std::vector<std::vector<qbmm_capillary_detail::PressureSeeds>>& capillary_seeds;

    const Mesh& mesh = *flow.mesh;
    const size_t nc = trial.cells.size(), np = flow.eos.size();
    std::vector<low_mach_detail::CaloricCell> thermal = std::vector<low_mach_detail::CaloricCell>(nc);
    double vented_volume_ratio = 1.;
    double lower = 0., upper = 0.;

    void solve(double pressure_guess);

private:
    double constrain_pressure();
    CaloricPressureInterval search_interval(
        const std::exception_ptr& initial_error, std::vector<unsigned char>& supplied_certification);
    double discover_seed(const std::exception_ptr& initial_error);
    bool evaluate_seed(double candidate, const std::vector<unsigned char>& supplied_certification);
};
} // namespace SimpleFluid::Reacting
