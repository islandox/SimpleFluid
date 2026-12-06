/**
 * @file GasLiquidProperties.cc
 * @brief Scalar gas–liquid equilibrium and supplied surface properties.
 */
#include "materials/GasLiquidProperties.hh"

#include <cmath>
#include <stdexcept>
#include <string>

namespace SimpleFluid::BubbleGasPhysics
{

real_t require_positive(real_t value, std::string_view label)
{
    if (!std::isfinite(value) || value <= 0.0)
    {
        throw std::invalid_argument(std::string(label) + " must be finite and positive.");
    }
    return value;
}

real_t require_non_negative(real_t value, std::string_view label)
{
    if (!std::isfinite(value) || value < 0.0)
    {
        throw std::invalid_argument(std::string(label) + " must be finite and non-negative.");
    }
    return value;
}

real_t henry_equilibrium_concentration(
    real_t henry_coefficient, real_t liquid_pressure, real_t surface_tension, real_t bubble_radius)
{
    require_non_negative(henry_coefficient, "Henry coefficient");
    require_positive(liquid_pressure, "liquid pressure");
    require_non_negative(surface_tension, "surface tension");
    require_positive(bubble_radius, "bubble radius");
    return gas_liquid_properties::henry_equilibrium_concentration(
        henry_coefficient, liquid_pressure + 2.0 * surface_tension / bubble_radius);
}

} // namespace SimpleFluid::BubbleGasPhysics

namespace SimpleFluid::gas_liquid_properties
{

real_t positive_surface_tension(SurfaceTensionMode mode, real_t constant,
    const std::function<real_t(real_t)>& correlation, real_t temperature_kelvin)
{
    using BubbleGasPhysics::require_positive;
    switch (mode)
    {
    case SurfaceTensionMode::Constant:
        return require_positive(constant, "surface tension");
    case SurfaceTensionMode::External:
        require_positive(temperature_kelvin, "temperature");
        if (!correlation)
            throw std::invalid_argument("External surface tension requires a correlation callback.");
        return require_positive(correlation(temperature_kelvin), "surface tension");
    }
    throw std::invalid_argument("Unknown surface tension mode.");
}

} // namespace SimpleFluid::gas_liquid_properties
