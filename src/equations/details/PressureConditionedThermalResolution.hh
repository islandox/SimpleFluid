#pragma once

#include "MoM/details/EqmomThermalClosures.hh"
#include "equations/PressureConditionedThermal.hh"

namespace SimpleFluid::Reacting::conditioned_thermal_detail
{
// The optional Kelvin radii describe how the final phase temperatures were
// resolved. They are transient inputs to the next source corrector.
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL PressureConditionedThermalEvaluation evaluate_with_resolution(
    const FrozenInterphasePlan& plan, std::span<const PhaseThermalState> final_templates,
    std::span<const double> advected_energy, std::span<const double> advected_volumes, double pressure,
    PhaseThermalMode mode, ThermalEvaluationControls controls, std::span<double> temperature_resolution,
    std::span<const EqmomEquilibriumPhaseClosure> frozen_phases = {});

[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL CaloricPressureInterval pressure_bounds_with_frozen_phases(
    const FrozenInterphasePlan& plan, std::span<const PhaseThermalState> phases,
    std::span<const std::optional<ThermodynamicBounds>> frozen_bounds);
} // namespace SimpleFluid::Reacting::conditioned_thermal_detail
