/** @file LowMachFourierScale.hh
 * @brief Absolute-temperature reference for comparing signed heat transfers.
 */
#pragma once

#include "utils/details/Binary64Arithmetic.hh"
#include "utils/export_helper.hh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

namespace SimpleFluid::Reacting::fourier_thermal_detail
{
/** The reference G dt max(|T_left|, |T_right|) can exceed the binary64 range
 * even for a representable heat packet. Keep ordinary references in joules.
 */
struct SIMPLEFLUID_SOLVERS_LOCAL HeatScale
{
    double value;
    int exponent;

    [[nodiscard]] static HeatScale contact(double conductance, double dt, double left, double right)
    {
        if (conductance == 0.)
            return {};
        int power, shift;
        const double temperature = std::max(std::abs(left), std::abs(right));
        const auto product = detail::binary64::normalized_ratio({conductance, dt, temperature}, {}, power);
        const double mantissa = std::frexp(product.value(), &shift);
        power += shift;
        if (power < std::numeric_limits<double>::min_exponent || power > std::numeric_limits<double>::max_exponent)
            return {mantissa, power};
        return {std::scalbn(mantissa, power), 0};
    }

    [[nodiscard]] bool valid() const
    {
        if (exponent == 0)
            return std::isfinite(value) && value >= 0.;
        constexpr int smallest = std::numeric_limits<double>::min_exponent - std::numeric_limits<double>::digits;
        constexpr int largest = std::numeric_limits<double>::max_exponent;
        return value >= .5 && value < 1. && exponent >= 3 * smallest && exponent <= 3 * largest;
    }

    [[nodiscard]] bool operator<(const HeatScale& other) const
    {
        if (exponent == other.exponent)
            return value < other.value;
        const auto key = [](HeatScale scale)
        {
            int shift;
            const double mantissa = std::frexp(scale.value, &shift);
            return std::tuple{mantissa > 0., scale.exponent + shift, mantissa};
        };
        return key(*this) < key(other);
    }

    /** factor is the common rescaling applied to the gap operands to avoid overflow. */
    [[nodiscard]] double normalized_gap(double gap, double tolerance, double factor = 1.) const
    {
        if (gap == 0.)
            return 0.;
        if (!(value > 0.) || !std::isfinite(gap))
            return std::numeric_limits<double>::infinity();
        int shift;
        const auto ratio = detail::binary64::normalized_ratio({gap}, {factor, value, tolerance}, shift);
        return std::scalbn(ratio.value(), shift - exponent);
    }
};
} // namespace SimpleFluid::Reacting::fourier_thermal_detail
