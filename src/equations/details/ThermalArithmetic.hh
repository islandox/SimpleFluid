#pragma once

#include "utils/details/Binary64Arithmetic.hh"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace SimpleFluid::Reacting::thermal_arithmetic
{
namespace binary64 = SimpleFluid::detail::binary64;

inline double upper_add(double left, double right)
{
    if (left == 0. || right == 0.)
        return left + right;
    return std::nextafter(left + right, std::numeric_limits<double>::infinity());
}

inline double sum_residual(double left, double right, double sum)
{
    return std::abs(left) >= std::abs(right) ? (left - sum) + right : (right - sum) + left;
}

/** Signed thermal reduction with an outward bound on errors that do not fit
 * in either of its two binary64 components. */
struct Sum
{
    double high = 0., low = 0., magnitude = 0., lost = 0.;

    void add(double operand)
    {
        const double next = high + operand;
        const double residual = sum_residual(high, operand, next);
        const double corrected = low + residual;
        magnitude += std::abs(operand);
        if (!std::isfinite(next) || !std::isfinite(corrected) || !std::isfinite(magnitude))
            throw std::invalid_argument("Raw thermal accumulator overflow or nonfinite operand.");
        lost = upper_add(lost, std::abs(sum_residual(low, residual, corrected)));
        high = next;
        low = corrected;
    }

    void add_storage(long double operand)
    {
        const auto [leading, correction] = binary64::split_storage(operand);
        add(leading);
        add(correction);
    }

    void append(const Sum& other, double sign = 1.)
    {
        add(sign * other.high);
        add(sign * other.low);
        lost = upper_add(lost, other.lost);
    }

    void add_product(double a, double b)
    {
        if (a == 0. || b == 0.)
            return;
        const double product = a * b;
        if (std::abs(product) >= 0x1p-968 && std::isfinite(product))
        {
            add(product);
            add(std::fma(a, b, -product));
            return;
        }

        // At this scale FMA alone cannot distinguish a zero residual from
        // an unrepresentable residual. Recompute on normalized significands.
        int ea, eb;
        const double fa = std::frexp(a, &ea), fb = std::frexp(b, &eb);
        const double p = fa * fb, r = std::fma(fa, fb, -p);
        const int exponent = ea + eb;
        if (!std::isnormal(product))
        {
            const double rounded = binary64::checked_scale(p + r, exponent, std::numeric_limits<double>::epsilon());
            const double restored = std::scalbn(rounded, -exponent);
            const double missing = (p - restored) + r;
            if (std::abs(missing) > std::numeric_limits<double>::epsilon() * std::abs(p))
                throw std::invalid_argument("Thermal product is not representable.");
            if (missing != 0.)
                lost = upper_add(lost, std::numeric_limits<double>::denorm_min());
            add(rounded);
            return;
        }
        const double correction = std::scalbn(r, exponent);
        if (r != 0. && std::scalbn(correction, -exponent) != r)
            lost = upper_add(lost, std::numeric_limits<double>::denorm_min());
        add(product);
        add(correction);
    }

    void add_scaled(const Sum& other, double factor)
    {
        add_product(other.high, factor);
        add_product(other.low, factor);
        if (other.lost != 0. && factor != 0.)
            lost =
                upper_add(lost, std::nextafter(std::abs(factor) * other.lost, std::numeric_limits<double>::infinity()));
    }

    double value() const { return high + low; }

    double error_bound() const { return upper_add(lost, std::abs(sum_residual(high, low, value()))); }
};
} // namespace SimpleFluid::Reacting::thermal_arithmetic
