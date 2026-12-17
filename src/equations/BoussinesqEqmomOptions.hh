/** @file BoussinesqEqmomOptions.hh
 * @brief One fixed-composition EQMOM family in the finite-species Boussinesq model.
 */
#pragma once

#include "MoM/quadratures/EqmomBetaReduction.hh"
#include "MoM/EqmomPopulationEvents.hh"

#include <functional>
#include <memory>
#include <optional>

namespace SimpleFluid::Reacting
{
struct ReactionContext;

struct BoussinesqEqmomOptions
{
    /** Sizes and coordinates of all transported segment blocks. Mass boundaries are in kg. */
    std::shared_ptr<const EqmomPopulationSchema> schema;
    /** Construct local events at the current liquid temperature and carrier pressure. */
    std::function<EqmomEventBatch(const ReactionContext&, double duration_s,
        double liquid_density_kg_m3, double liquid_dynamic_viscosity_pa_s)> events;
    /** Nonnegative terminal speed against gravity, evaluated for each quadrature point. */
    std::function<double(double radius_m, double temperature_K, double gas_density_kg_m3)> slip_speed;
    /** Opt in to certified one-kernel reductions at Boussinesq publication boundaries. */
    std::optional<EqmomBetaReductionPolicy> beta_reduction{};
    /// Optional film retention and step-doubling mass floors, in kg per cell.
    double minimum_overlap_transfer_mass_kg = 0., absolute_mass_tolerance_kg = 0.;
};
} // namespace SimpleFluid::Reacting
