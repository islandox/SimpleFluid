/** @file ALEThermalPredictor.hh
 * @brief Initial temperature estimate from the prescribed substep energy.
 */
#pragma once

#include "materials/MixtureThermodynamics.hh"
#include "utils/export_helper.hh"

#include <cmath>
#include <cstdlib>
#include <optional>
#include <string_view>

namespace SimpleFluid::detail::ale_thermal
{
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL inline bool requested() noexcept
{
    const char* flag = std::getenv("SIMPLEFLUID_ALE_THERMAL_PREDICTOR");
    return flag && std::string_view(flag) == "1";
}

/** Compute an iterate in kelvin from accepted liquid kg and J/(kg K). */
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL inline std::optional<double> predict(double temperature, double energy,
    double mass, double cp, const Reacting::ThermodynamicBounds& liquid,
    const Reacting::ThermodynamicBounds& gas) noexcept
{
    const double capacity = mass * cp;
    if (!(mass > 0 && cp > 0 && capacity > 0 && std::isfinite(capacity) && std::isfinite(energy)))
        return {};
    const double next = temperature + energy / capacity;
    if (!(std::isfinite(next) && next > 0 && next >= liquid.minimum_temperature && next <= liquid.maximum_temperature &&
            next >= gas.minimum_temperature && next <= gas.maximum_temperature))
        return {};
    return next;
}
} // namespace SimpleFluid::detail::ale_thermal
