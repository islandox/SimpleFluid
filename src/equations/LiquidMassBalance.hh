/**
 * @file LiquidMassBalance.hh
 * @brief Physical liquid inventory diagnostics and conservation tolerances.
 */
#pragma once

#include <algorithm>
#include <limits>

namespace SimpleFluid
{

/** Diagnostics for the selected liquid-material inventory. */
template<class Scalar> struct LiquidMassInventoryDiagnostics
{
    Scalar initial_mass = {};                   ///< [kg]
    Scalar total_mass = {};                     ///< [kg]
    Scalar cumulative_evaporated_mass = {};     ///< [kg]
    Scalar cumulative_condensed_mass = {};      ///< [kg]
    Scalar cumulative_species_mass_change = {}; ///< Signed chemical/external liquid mass [kg].
    Scalar cumulative_species_outflow = {};     ///< Liquid-carried species boundary withdrawal [kg].
    Scalar species_step_mass_change = {};       ///< Current signed source/phase-transfer budget [kg].
    Scalar species_step_outflow = {};           ///< Current physical liquid-species outflow [kg].
    Scalar dryout_mass_deficit = {};            ///< [kg]
    Scalar mass_weighted_specific_volume = {};  ///< [m^3/kg]
    Scalar liquid_volume = {};                  ///< [m^3]
    Scalar step_mass_balance_residual = {};     ///< [kg]
    Scalar normalized_step_mass_balance_residual = {};
    Scalar mass_balance_residual = {}; ///< [kg]
    Scalar normalized_mass_balance_residual = {};
};

namespace liquid_mass_detail
{

template<class Scalar> [[nodiscard]] constexpr Scalar species_mass_closure_tolerance(Scalar scale)
{
    return std::max(Scalar{4096} * std::numeric_limits<Scalar>::epsilon(), Scalar{1e-10}) * scale +
           Scalar{64} * std::numeric_limits<Scalar>::denorm_min();
}

template<class Scalar> [[nodiscard]] constexpr Scalar mass_closure_tolerance(Scalar scale)
{
    // The physical acceptance gate is independent of the linear tolerance.
    constexpr Scalar maximum_normalized_mass_error = Scalar{1.0e-10};
    const auto normalized =
        std::max(Scalar{4096} * std::numeric_limits<Scalar>::epsilon(), maximum_normalized_mass_error);
    return normalized * std::max(Scalar{1}, scale);
}

} // namespace liquid_mass_detail
} // namespace SimpleFluid
