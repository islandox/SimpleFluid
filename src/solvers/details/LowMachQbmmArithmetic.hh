#pragma once

#include "equations/details/QbmmArithmetic.hh"

#include <bit>

namespace SimpleFluid::Reacting::qbmm_explicit_detail
{
using Accumulator = detail::CompensatedSum<double>;
inline constexpr double eps = std::numeric_limits<double>::epsilon();

inline double rounded_rate(double amount, double duration = 1.)
{
    if (!std::isfinite(duration) || duration <= 0)
        throw std::invalid_argument("Invalid QBMM kinetic packet divisor.");
    const double rate = amount / duration;
    if (!std::isfinite(rate))
        throw std::invalid_argument("QBMM kinetic face receipt overflows binary64.");
    return rate;
}

inline double rounded_rate(const Accumulator& amount, double duration = 1.)
{
    const double value = amount.value();
    const double rate = rounded_rate(value, duration);
    if (value == 0 || duration == 1)
        return rate;

    const auto [high, correction] = amount.components();
    if (std::isnormal(rate))
    {
        Accumulator error;
        error += std::fma(-rate, duration, high);
        error += correction;
        return rounded_rate(rate + error.value() / duration);
    }

    // Test the exact midpoint in a normal range. Rounding the numerator
    // before division can otherwise move a subnormal tie to the wrong side.
    int numerator_exponent, divisor_exponent;
    std::frexp(value, &numerator_exponent);
    const double divisor = std::frexp(duration, &divisor_exponent);
    const int shift = divisor_exponent - numerator_exponent;
    if (shift > 1076)
        return rate;
    constexpr double quantum = std::numeric_limits<double>::denorm_min();
    const double candidate = std::scalbn(rate, shift);
    const auto residual = [&](double target)
    {
        Accumulator error;
        error += std::fma(-target, divisor, std::scalbn(high, -numerator_exponent));
        error += std::scalbn(correction, -numerator_exponent);
        return error.value();
    };
    const double difference = residual(candidate);
    if (difference == 0)
        return rate;
    const double half_quantum = std::scalbn(quantum, shift - 1);
    const double at_midpoint = residual(candidate + std::copysign(half_quantum, difference));
    const bool odd = (std::bit_cast<std::uint64_t>(rate) & 1) != 0;
    if ((at_midpoint == 0 && odd) || (at_midpoint != 0 && std::signbit(at_midpoint) == std::signbit(difference)))
        return rate + std::copysign(quantum, difference);
    return rate;
}

inline double represented(double amount, double divisor = 1.)
{
    if (!std::isfinite(divisor) || divisor <= 0)
        throw std::invalid_argument("Invalid QBMM kinetic packet divisor.");
    return qbmm_detail::product({amount}, divisor, eps);
}

inline double represented(const Accumulator& amount, double divisor = 1.)
{
    const double value = amount.value();
    const double rate = rounded_rate(amount, divisor);
    if (rate == 0 && value != 0)
        throw std::invalid_argument("QBMM kinetic transfer underflows binary64.");
    if (std::fpclassify(rate) == FP_SUBNORMAL)
    {
        int numerator_exponent, divisor_exponent;
        std::frexp(value, &numerator_exponent);
        const double denominator = std::frexp(divisor, &divisor_exponent);
        const auto [high, correction] = amount.components();
        const double normalized_rate = std::scalbn(rate, divisor_exponent - numerator_exponent);
        Accumulator error;
        error += std::fma(-normalized_rate, denominator, std::scalbn(high, -numerator_exponent));
        error += std::scalbn(correction, -numerator_exponent);
        if (std::abs(error.value() / std::scalbn(value, -numerator_exponent)) > eps)
            throw std::invalid_argument("QBMM kinetic transfer loses relative precision.");
    }
    return rate;
}
} // namespace SimpleFluid::Reacting::qbmm_explicit_detail
