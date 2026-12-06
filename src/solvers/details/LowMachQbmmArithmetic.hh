#pragma once

#include "MoM/quadratures/details/QbmmArithmetic.hh"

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

template<class Area, class Vector>
double projected_rate(double carrier, const Area& area, const Vector& owner,
    std::type_identity_t<const Vector*> neighbor = nullptr, double mesh_sweep = 0.)
{
    using detail::binary64::append_product;
    using detail::binary64::append_scaled_product;
    if (!std::isfinite(carrier) || !std::isfinite(mesh_sweep))
        throw std::invalid_argument("Nonfinite QBMM carrier or mesh sweep.");
    const std::array velocities{&owner, neighbor};
    const int weight_shift = neighbor ? -1 : 0;
    Accumulator rate;
    rate += carrier;
    rate += -mesh_sweep;
    bool normal = true;
    const double carrier_scale = std::max(std::abs(carrier), std::abs(mesh_sweep));
    int exponent = carrier_scale == 0. ? std::numeric_limits<int>::min() : std::ilogb(carrier_scale);
    for (const auto* velocity : velocities)
        if (velocity)
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                const double u = velocity->component(axis), a = area.component(axis);
                if (!std::isfinite(u) || !std::isfinite(a))
                    throw std::invalid_argument("Nonfinite QBMM slip projection operand.");
                if (u == 0. || a == 0.)
                    continue;
                exponent = std::max(exponent, std::ilogb(std::abs(u)) + std::ilogb(std::abs(a)) + weight_shift);
                const double weighted_area = std::scalbn(a, weight_shift);
                const double product = u * weighted_area;
                // Reserve exponent range for the entire binary64 product residual.
                if (std::abs(product) >= 0x1p-968 && std::isfinite(product) &&
                    std::scalbn(weighted_area, -weight_shift) == a)
                    append_product(rate, u, weighted_area);
                else
                    normal = false;
            }
    if (normal && std::isfinite(rate.value()))
        return represented(rate);

    // Scale the whole projection when a product may overflow or lose a
    // residual. Keep the midpoint contributions separate so neither the
    // interpolation nor the normal slip rounds before carrier cancellation.
    rate = {};
    rate += std::scalbn(carrier, -exponent);
    rate += std::scalbn(-mesh_sweep, -exponent);
    for (const auto* velocity : velocities)
        if (velocity)
            for (std::size_t axis = 0; axis < 3; ++axis)
                append_scaled_product(rate, velocity->component(axis), area.component(axis), weight_shift - exponent);

    if (exponent >= 0)
        return qbmm_detail::checked_scale(rate.value(), exponent, eps);
    const int divisor_exponent = std::min(-exponent, std::numeric_limits<double>::max_exponent - 1);
    Accumulator numerator;
    for (const double part : rate.components())
        numerator += std::scalbn(part, exponent + divisor_exponent);
    if (numerator.value() == 0. && rate.value() != 0.)
        throw std::invalid_argument("QBMM slip projection underflows binary64.");
    return represented(numerator, std::scalbn(1., divisor_exponent));
}
} // namespace SimpleFluid::Reacting::qbmm_explicit_detail
