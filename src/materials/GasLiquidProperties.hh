/**
 * @file GasLiquidProperties.hh
 * @brief Scalar gas–liquid equilibrium and supplied surface properties.
 */
#pragma once

#include "dataclass/typedefs.hh"
#include "utils/export_helper.hh"

#include <functional>
#include <string_view>

namespace SimpleFluid
{

/**
 * @brief Surface-tension correlation selection.
 */
enum class SurfaceTensionMode
{
    Constant,
    External ///< Evaluate a caller-supplied surface-tension correlation.
};

namespace gas_liquid_properties
{

/** @brief Evaluate H_i f_i from a Henry coefficient and its mixture species fugacity. */
SIMPLEFLUID_LOCAL inline real_t henry_equilibrium_concentration(real_t henry_coefficient, real_t fugacity)
{
    return henry_coefficient * fugacity;
}

/** @brief Read the supplied surface tension for a configured mode. The caller applies its admissibility rules. */
SIMPLEFLUID_LOCAL inline real_t supplied_surface_tension(SurfaceTensionMode mode, real_t constant,
    const std::function<real_t(real_t)>& correlation, real_t temperature_kelvin)
{
    return mode == SurfaceTensionMode::External ? correlation(temperature_kelvin) : constant;
}

/** @brief Evaluate a supplied law that requires positive surface tension and a positive callback temperature. */
SIMPLEFLUID_LOCAL real_t positive_surface_tension(SurfaceTensionMode mode, real_t constant,
    const std::function<real_t(real_t)>& correlation, real_t temperature_kelvin);

} // namespace gas_liquid_properties

namespace BubbleGasPhysics
{

/** @brief Require a finite strictly positive value. */
SIMPLEFLUID_EQUATIONS_EXPORT real_t
require_positive(real_t value, std::string_view label);

/** @brief Require a finite non-negative value. */
SIMPLEFLUID_EQUATIONS_EXPORT real_t
require_non_negative(real_t value, std::string_view label);

/** @brief Henry-law equilibrium concentration including Laplace pressure. */
SIMPLEFLUID_EQUATIONS_EXPORT real_t henry_equilibrium_concentration(
    real_t henry_coefficient, real_t liquid_pressure, real_t surface_tension, real_t bubble_radius);

} // namespace BubbleGasPhysics
} // namespace SimpleFluid
