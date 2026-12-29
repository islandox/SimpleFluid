/** @file LowMachCaloricRecovery.hh
 * @brief Private caloric recovery for low-Mach pressure trials.
 */
#pragma once

#include "equations/PressureConditionedThermal.hh"
#include "solvers/LowMachMixtureSolver.hh"
#include "solvers/details/LowMachGasInventory.hh"
#include "solvers/details/LowMachQbmmCapillaryRecovery.hh"
#include "utils/export_helper.hh"
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace SimpleFluid::Reacting::low_mach_detail
{
class SIMPLEFLUID_SOLVERS_LOCAL CaloricRangeError final : public std::domain_error
{
public:
    using std::domain_error::domain_error;
};

struct SIMPLEFLUID_SOLVERS_LOCAL CaloricCell
{
    LowMachMixtureSolver::CellState cell;
    std::vector<double> volumes;
    double volume = 0, derivative = 0, work = 0, roundoff = 0, work_magnitude = 0, pressure_operands = 0;
    std::optional<PressureConditionedThermalEvaluation> conditioned;
    std::vector<double> viscosities, caloric_scales;
    std::vector<double> sectional_source_energy;
    double sectional_reservoir_energy = 0.;
    std::vector<vented_detail::GasInventory> gas_inventory;
};

// U_new+p_new*V_new = U_adv+source+p_new*V_adv owns actual phase-volume work once.
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL CaloricCell recover_enthalpy(const LowMachMixtureSolver::CellState& transported,
    std::span<const double> advected_volumes, double p0, const LowMachMixtureSolver::Options& options,
    bool check_exact_enthalpy_seed, const FrozenInterphasePlan* conditioned_plan = nullptr,
    std::span<const double> caloric_energy_target = {}, std::span<double> temperature_resolution = {},
    std::span<qbmm_capillary_detail::PressureSeeds> capillary_seeds = {},
    const eqmom_native_detail::SourceBatch* eqmom_sources = nullptr, std::size_t owned_cell = 0,
    bool capture_inventory = false);
} // namespace SimpleFluid::Reacting::low_mach_detail
