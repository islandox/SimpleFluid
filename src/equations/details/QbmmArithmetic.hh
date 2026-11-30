#pragma once

#include "equations/QbmmMoments.hh"
#include "utils/CompensatedSum.hh"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace SimpleFluid::Reacting::qbmm_detail
{
using Sum = detail::CompensatedSum<double>;

inline bool close(double a, double b, double tolerance = qbmm_reconstruction_tolerance)
{
    return std::isfinite(a) && std::isfinite(b) &&
           (a == b || std::abs(a - b) / std::max(std::abs(a), std::abs(b)) <= tolerance);
}

inline double checked_scale(double value, int exponent, double tolerance = qbmm_reconstruction_tolerance)
{
    const double scaled = std::scalbn(value, exponent);
    if (!std::isfinite(scaled) ||
        (value != 0 &&
            (scaled == 0 || (std::abs(scaled) < std::numeric_limits<double>::min() &&
                                std::abs(value - std::scalbn(scaled, -exponent)) / std::abs(value) > tolerance))))
        throw std::invalid_argument("QBMM arithmetic result is outside the representable range.");
    return scaled;
}

// Keep the product residual through subsequent products and signed reductions.
// Return false when the factors need to be evaluated at a common binary scale.
inline bool multiply(Sum& term, double factor)
{
    const auto [high, correction] = term.components();
    const double product = high * factor;
    if (!std::isnormal(product))
        return false;
    Sum result;
    result += product;
    result += std::fma(high, factor, -product);
    result += correction * factor;
    term = result;
    return true;
}

inline Sum product_terms(std::initializer_list<double> factors, double divisor = 1,
    double tolerance = qbmm_reconstruction_tolerance, double second_divisor = 1)
{
    if (!std::ranges::all_of(factors, [](double factor) { return std::isfinite(factor); }) || !std::isfinite(divisor) ||
        divisor == 0 || !std::isfinite(second_divisor) || second_divisor == 0)
        throw std::invalid_argument("QBMM arithmetic needs finite factors and a nonzero divisor.");
    if (std::ranges::find(factors, 0.) != factors.end())
        return {};
    const auto divide = [](Sum& term, double denominator)
    {
        if (denominator == 1)
            return true;
        const auto [high, correction] = term.components();
        const double quotient = high / denominator;
        if (!std::isnormal(quotient))
            return false;
        Sum result;
        result += quotient;
        result += std::fma(-quotient, denominator, high) / denominator;
        result += correction / denominator;
        term = result;
        return true;
    };

    Sum term;
    term += 1;
    if (std::ranges::all_of(factors, [&](double factor) { return multiply(term, factor); }) && divide(term, divisor) &&
        divide(term, second_divisor) && std::isfinite(term.value()))
        return term;

    // A nonzero intermediate left the normal range. Retrying with exact dyadic
    // scaling also lets us measure any relative loss at the subnormal boundary.
    int exponent = 0;
    term = {};
    term += 1;
    for (const double factor : factors)
    {
        int shift;
        multiply(term, std::frexp(factor, &shift));
        exponent += shift;
    }
    for (const double denominator : {divisor, second_divisor})
    {
        int shift;
        divide(term, std::frexp(denominator, &shift));
        exponent -= shift;
    }
    const auto [high, correction] = term.components();
    Sum result;
    const double rounded = checked_scale(term.value(), exponent, tolerance);
    const double scaled_high = std::scalbn(high, exponent);
    if (!std::isnormal(rounded) || !std::isnormal(scaled_high))
        result += rounded;
    else
    {
        result += scaled_high;
        result += std::scalbn(correction, exponent);
    }
    return result;
}

inline double product(std::initializer_list<double> factors, double divisor = 1,
    double tolerance = qbmm_reconstruction_tolerance, double second_divisor = 1)
{
    return product_terms(factors, divisor, tolerance, second_divisor).value();
}

inline std::array<Sum, 4> atom_terms(double count, double mass)
{
    std::array<Sum, 4> result{};
    result[0] += count;
    bool normal = true;
    for (std::size_t k = 1; k < result.size(); ++k)
    {
        result[k] = result[k - 1];
        normal = normal && multiply(result[k], mass);
        if (!normal)
            result[k] = k == 1
                            ? product_terms({count, mass})
                            : (k == 2 ? product_terms({count, mass, mass}) : product_terms({count, mass, mass, mass}));
    }
    return result;
}
} // namespace SimpleFluid::Reacting::qbmm_detail
