/** @file LowMachEqmomNativeThermal.hh
 * @brief Private common-temperature recovery for native sectional EQMOM cells.
 */
#pragma once

#include "MoM/details/EqmomThermalClosures.hh"
#include "solvers/LowMachMixtureSolver.hh"
#include "solvers/details/LowMachGasInventory.hh"

namespace SimpleFluid::Reacting::eqmom_native_detail
{
struct SIMPLEFLUID_SOLVERS_LOCAL PhaseCaloricState
{
    double volume = 0, energy = 0, viscosity = 0, caloric_scale = 0;
    double enthalpy_temperature = 0; ///< Extensive derivative of U + p_carrier V at frozen stock and pressure.
};

struct SIMPLEFLUID_SOLVERS_LOCAL ThermalRecovery
{
    LowMachMixtureSolver::CellState cell;
    std::vector<double> volumes, viscosities, caloric_scales, replay_external_energy;
    double volume = 0, derivative = 0, work = 0, work_magnitude = 0, pressure_operands = 0;
    std::vector<vented_detail::GasInventory> gas_inventory;
};

[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL ThermodynamicBounds pressure_temperature_bounds(
    const LowMachMixtureSolver::Options& options, const PhaseThermalState& phase, std::size_t index);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL inline bool active_capillary_family(
    const LowMachMixtureSolver::Options& options, std::size_t index) noexcept
{
    const auto& laws = options.eqmom_surface_tension_laws;
    return index < laws.size() && laws[index] && !laws[index]->identically_zero;
}
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL PhaseCaloricState sample_phase_caloric(
    const LowMachMixtureSolver::CellState& cell, const LowMachMixtureSolver::Options& options, std::size_t index,
    double temperature, double pressure);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL PhaseCaloricState sample_accepted_phase(
    const LowMachMixtureSolver::CellState& cell, const LowMachMixtureSolver::Options& options, std::size_t index);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL PhaseThermalRecovery recover_initial(
    const LowMachMixtureSolver::CellState& cell, const LowMachMixtureSolver::Options& options, double control_volume);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL std::vector<EqmomEquilibriumPhaseClosure> conditioned_phase_closures(
    const LowMachMixtureSolver::CellState& cell, const LowMachMixtureSolver::Options& options,
    const SourceBatch* sources, std::size_t owned_cell);
/** Recover the final common-temperature endpoint at carrier pressure.
 * When requested, fill the physical phase slots with the final caloric
 * resolution in kelvins for the next Fourier guess. Absent slots receive zero.
 */
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL ThermalRecovery recover_work(const LowMachMixtureSolver::CellState& cell,
    const LowMachMixtureSolver::Options& options, const SourceBatch* sources, std::size_t owned_cell,
    std::span<const double> advected_volumes, double carrier_pressure,
    std::optional<double> conditioned_total_energy = {}, std::span<double> temperature_resolution = {},
    bool capture_inventory = false);
} // namespace SimpleFluid::Reacting::eqmom_native_detail
