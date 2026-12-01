#pragma once

#include "utils/CompensatedSum.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace SimpleFluid::detail::binary64
{
using Sum = CompensatedSum<double>;
inline constexpr double epsilon = std::numeric_limits<double>::epsilon();
inline constexpr double default_tolerance = 128 * epsilon;

inline bool close(double a, double b, double tolerance = default_tolerance)
{
    return std::isfinite(a) && std::isfinite(b) &&
           (a == b || std::abs(a - b) / std::max(std::abs(a), std::abs(b)) <= tolerance);
}

inline double checked_scale(double value, int exponent, double tolerance = default_tolerance)
{
    const double scaled = std::scalbn(value, exponent);
    if (!std::isfinite(scaled) ||
        (value != 0 &&
            (scaled == 0 || (std::abs(scaled) < std::numeric_limits<double>::min() &&
                                std::abs(value - std::scalbn(scaled, -exponent)) / std::abs(value) > tolerance))))
        throw std::invalid_argument("Binary64 arithmetic result is outside the representable range.");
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

inline bool divide(Sum& term, double denominator)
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
}

// Return the product of the normalized factors together with its binary
// scale. The caller can combine related exponents before materializing a
// quantity, for example when squaring a ratio whose inputs span the range.
inline Sum normalized_ratio(
    std::initializer_list<double> factors, std::initializer_list<double> divisors, int& exponent)
{
    exponent = 0;
    if (std::ranges::find(factors, 0.) != factors.end())
        return {};
    Sum term;
    term += 1;
    for (const double factor : factors)
    {
        int shift;
        multiply(term, std::frexp(factor, &shift));
        exponent += shift;
    }
    for (const double divisor : divisors)
    {
        int shift;
        divide(term, std::frexp(divisor, &shift));
        exponent -= shift;
    }
    return term;
}

inline Sum product_terms(std::initializer_list<double> factors, double divisor = 1,
    double tolerance = default_tolerance, double second_divisor = 1)
{
    if (!std::ranges::all_of(factors, [](double factor) { return std::isfinite(factor); }) || !std::isfinite(divisor) ||
        divisor == 0 || !std::isfinite(second_divisor) || second_divisor == 0)
        throw std::invalid_argument("Binary64 arithmetic needs finite factors and a nonzero divisor.");
    if (std::ranges::find(factors, 0.) != factors.end())
        return {};
    Sum term;
    term += 1;
    if (std::ranges::all_of(factors, [&](double factor) { return multiply(term, factor); }) && divide(term, divisor) &&
        divide(term, second_divisor) && std::isfinite(term.value()))
        return term;

    // A nonzero intermediate left the normal range. Retrying with exact dyadic
    // scaling also lets us measure any relative loss at the subnormal boundary.
    int exponent;
    term = normalized_ratio(factors, {divisor, second_divisor}, exponent);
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

inline double product(std::initializer_list<double> factors, double divisor = 1, double tolerance = default_tolerance,
    double second_divisor = 1)
{
    return product_terms(factors, divisor, tolerance, second_divisor).value();
}

// Add the original signed product as two terms. Callers that publish an
// individually represented product use product_terms for range admission.
inline void append_product(Sum& sum, double lhs, double rhs)
{
    const double high = lhs * rhs;
    sum += high;
    sum += std::fma(lhs, rhs, -high);
}

// Add lhs * rhs in the caller's common binary unit before either raw
// operand product can overflow or lose a subnormal sign.
inline void append_scaled_product(Sum& sum, double lhs, double rhs, int shift)
{
    if (lhs == 0 || rhs == 0)
        return;
    if (shift == 0)
    {
        append_product(sum, lhs, rhs);
        return;
    }
    int lhs_exponent, rhs_exponent;
    const double a = std::frexp(lhs, &lhs_exponent);
    const double b = std::frexp(rhs, &rhs_exponent);
    const int exponent = lhs_exponent + rhs_exponent + shift;
    const double high = a * b;
    sum += std::scalbn(high, exponent);
    sum += std::scalbn(std::fma(a, b, -high), exponent);
}

// The wide public fields are a storage boundary. Retain the residual of the
// conversion so a caller-supplied debit cannot disappear on narrowing.
inline std::array<double, 2> split_storage(long double stored)
{
    constexpr double maximum = std::numeric_limits<double>::max();
    if (!std::isfinite(stored) || stored < -maximum || stored > maximum)
        throw std::invalid_argument("Raw storage value exceeds binary64 range.");
    const double high = static_cast<double>(stored);
    const auto residual = stored - high;
    const double correction = static_cast<double>(residual);
    if (correction != residual)
        throw std::invalid_argument("Raw storage loses a nonzero binary64 residual.");
    return {high, correction};
}

template<class Scalar> inline Sum storage_sum(const std::array<Scalar, 2>& parts)
{
    Sum result;
    for (const Scalar part : parts)
        if constexpr (std::is_same_v<Scalar, double>)
            result += part;
        else
            for (const double term : split_storage(part))
                result += term;
    return result;
}

// Preserve ABI-locked accumulator storage while computing each update in
// binary64. Reuse both terms when previewing, committing, and resuming state.
template<class Scalar> inline CompensatedSum<Scalar> store_sum(const Sum& value)
{
    const auto [high, correction] = value.components();
    return CompensatedSum<Scalar>::from_components(high, correction);
}

template<class Scalar> inline double add_to_storage_sum(CompensatedSum<Scalar>& storage, double term)
{
    Sum value = storage_sum(storage.components());
    value += term;
    const double rounded = value.value();
    if (std::isfinite(rounded))
        storage = store_sum<Scalar>(value);
    return rounded;
}
} // namespace SimpleFluid::detail::binary64
