/** @file QbmmReportNumber.hh
 * @brief Scale a QBMM diagnostic without changing kernel acceptance.
 */
#pragma once

#include "utils/export_helper.hh"
#include <cmath>
#include <limits>

namespace SimpleFluid::Reacting::qbmm_detail
{
SIMPLEFLUID_EQUATIONS_LOCAL inline double diagnostic_double(double value, int exponent = 0)
{
    if (value == 0)
        return value;
    const auto scaled = exponent == 0 ? value : std::scalbn(value, exponent);
    return std::isfinite(scaled) && scaled != 0 ? scaled : std::numeric_limits<double>::quiet_NaN();
}
// The solver report also receives ABI-stable, caller-supplied receipt values.
SIMPLEFLUID_EQUATIONS_LOCAL inline double diagnostic_double(long double stored)
{
    constexpr auto unavailable = std::numeric_limits<double>::quiet_NaN();
    constexpr auto maximum = std::numeric_limits<double>::max();
    if (!std::isfinite(stored) || stored > maximum || stored < -maximum)
        return unavailable;
    const double value = static_cast<double>(stored);
    return value == 0 && stored != 0 ? unavailable : value;
}
} // namespace SimpleFluid::Reacting::qbmm_detail
