/** @file EqmomThermalClosures.hh
 * @brief Internal companion phase closures for sectional EQMOM thermal recovery.
 */
#pragma once

#include "MoM/EqmomThermalReplay.hh"

namespace SimpleFluid::Reacting
{
struct EqmomEquilibriumPhaseSample
{
    double volume_m3, internal_energy_J;
    double dvolume_dp_l, dvolume_dT, dinternal_energy_dp_l, dinternal_energy_dT;
    double dynamic_viscosity = 0;
};

struct EqmomEquilibriumPhaseClosure
{
    ThermodynamicBounds bounds;
    std::function<EqmomEquilibriumPhaseSample(double temperature_K, double carrier_pressure_pa)> evaluate;
};

namespace eqmom_thermal_detail
{
struct EquilibriumControls
{
    std::span<const EqmomEquilibriumPhaseClosure> other_phase_closures = {}; ///< Empty evaluator uses the phase EOS.
    bool include_pressure_work = true;
};

struct ReplayControls
{
    std::span<const EqmomEquilibriumPhaseClosure> other_phase_closures = {};
    std::optional<double> temperature_seed_K = {};
    bool retain_diagnostics = true;
};

class FilmArchive;
struct ReplayWindow
{
    std::size_t resident_bytes = 0;
    std::shared_ptr<FilmArchive> archive;
};

/// Freeze validated native stages before retaining a multi-cell source wave.
SIMPLEFLUID_SOLVERS_LOCAL void compact_native_replay(
    const EqmomPopulationSchema& schema, std::shared_ptr<const EqmomSubstepReplayRecord>& record, ReplayWindow& window);

[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL EqmomCapillaryEquilibriumState solve_eqmom_capillary_equilibrium(
    const EqmomCapillaryEquilibriumInput& input, double carrier_pressure_pa, EquilibriumControls controls,
    int* rounding = nullptr);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL EqmomThermalReplayEvaluation evaluate_eqmom_thermal_replay(
    const EqmomThermalReplayConfig& config, const EqmomCellThermalInput& input, double carrier_pressure_pa,
    ReplayControls controls, int* final_rounding = nullptr);
} // namespace eqmom_thermal_detail
} // namespace SimpleFluid::Reacting
