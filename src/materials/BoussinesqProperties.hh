/**
 * @file BoussinesqProperties.hh
 * @brief Scalar Boussinesq material and feedback laws.
 */
#pragma once

#include "dataclass/typedefs.hh"
#include "utils/export_helper.hh"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace SimpleFluid
{

/**
 * @brief Density update modes for thermal and void feedback.
 */
enum class DensityFeedbackMode
{
    Constant,                  ///< Preserve the reference density.
    BoussinesqTemperatureOnly, ///< Apply temperature-dependent liquid density.
    BoussinesqVoid,            ///< Blend Boussinesq liquid and gas densities.
    Mixture                    ///< Blend constant liquid and gas densities.
};

/**
 * @brief Dynamic-viscosity update modes.
 */
enum class ViscosityFeedbackMode
{
    Constant ///< Preserve the reference dynamic viscosity.
};

/**
 * @brief Runtime controls for material-property feedback.
 */
struct MaterialFeedbackOptions
{
    DensityFeedbackMode density_mode = DensityFeedbackMode::Constant;
    ViscosityFeedbackMode viscosity_mode = ViscosityFeedbackMode::Constant;
    real_t reference_density = 1.0;
    real_t liquid_density = 1.0; ///< Constant liquid density for mixture mode.
    real_t gas_density = 1.0; ///< Gas density used by void-aware modes.
    real_t reference_temperature = 0.0;
    real_t thermal_expansion = 0.0;
    real_t reference_dynamic_viscosity = 1.0;
    real_t min_density = 1.0e-12; ///< Positive density floor.
    real_t min_viscosity = 0.0; ///< Non-negative viscosity floor.
};

/**
 * @brief Validate material-feedback constants and floors.
 *
 * @param options Candidate feedback configuration.
 */
inline void validate_material_feedback_options(
    const MaterialFeedbackOptions& options)
{
    const real_t values[] = {
        options.reference_density,
        options.liquid_density,
        options.gas_density,
        options.reference_temperature,
        options.thermal_expansion,
        options.reference_dynamic_viscosity,
        options.min_density,
        options.min_viscosity};
    for (const auto value : values)
    {
        if (!std::isfinite(value))
        {
            throw std::invalid_argument(
                "Material feedback options must be finite.");
        }
    }
    if (options.reference_density <= 0.0
        || options.liquid_density <= 0.0
        || options.gas_density <= 0.0
        || options.min_density <= 0.0)
    {
        throw std::invalid_argument(
            "Material feedback density values must be positive.");
    }
    if (options.reference_dynamic_viscosity < 0.0
        || options.min_viscosity < 0.0)
    {
        throw std::invalid_argument(
            "Material feedback viscosity values cannot be negative.");
    }
}

namespace boussinesq_properties
{

/** @brief Derive dynamic viscosity (Pa s) from kinematic viscosity (m^2/s). */
SIMPLEFLUID_LOCAL inline real_t dynamic_viscosity(real_t reference_density, real_t kinematic_viscosity)
{
    return reference_density * kinematic_viscosity;
}

/** @brief Derive thermal conductivity (W/(m K)) from thermal diffusivity (m^2/s). */
SIMPLEFLUID_LOCAL inline real_t thermal_conductivity(
    real_t reference_density, real_t specific_heat_capacity, real_t thermal_diffusivity)
{
    return reference_density * specific_heat_capacity * thermal_diffusivity;
}

/** @brief Evaluate the unfloored, bubble-free liquid density (kg/m^3) at the supplied temperature (K). */
template<class Scalar>
SIMPLEFLUID_LOCAL Scalar pure_liquid_density(const MaterialFeedbackOptions& options, Scalar temperature)
{
    if (!std::isfinite(temperature))
    {
        throw std::invalid_argument("Pure-liquid density requires a finite temperature.");
    }

    Scalar density = options.reference_density;
    switch (options.density_mode)
    {
        case DensityFeedbackMode::Constant:
            density = options.reference_density;
            break;
        case DensityFeedbackMode::BoussinesqTemperatureOnly:
        case DensityFeedbackMode::BoussinesqVoid:
            density = options.reference_density
                    * (1.0 - options.thermal_expansion * (temperature - options.reference_temperature));
            break;
        case DensityFeedbackMode::Mixture:
            density = options.liquid_density;
            break;
    }
    if (!std::isfinite(density) || density <= Scalar{})
    {
        throw std::runtime_error("Pure-liquid density is non-positive or non-finite.");
    }
    return density;
}

/** @brief Blend the liquid and gas densities at gas void fraction alpha. */
template<class LiquidDensity, class Scalar>
SIMPLEFLUID_LOCAL Scalar void_weighted_density(LiquidDensity liquid_density, real_t gas_density, Scalar alpha)
{
    return liquid_density * (1.0 - alpha) + gas_density * alpha;
}

/** @brief Evaluate constant dynamic viscosity with the configured publication floor. */
SIMPLEFLUID_LOCAL inline real_t constant_viscosity(const MaterialFeedbackOptions& options)
{
    return std::max(options.reference_dynamic_viscosity, options.min_viscosity);
}

} // namespace boussinesq_properties
} // namespace SimpleFluid
