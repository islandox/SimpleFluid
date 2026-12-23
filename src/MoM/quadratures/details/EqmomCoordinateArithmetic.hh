#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace SimpleFluid::Reacting::eqmom_coordinate_detail
{
// Normal binary64 decomposition and normal-to-normal shifts are exact
// exponent edits. Leave exceptional values and boundary rounding to libm.
template<class T>
inline constexpr bool binary64_layout =
    sizeof(T) == sizeof(std::uint64_t) && std::numeric_limits<T>::is_iec559 && std::numeric_limits<T>::digits == 53 &&
    std::numeric_limits<T>::max_exponent == 1024 &&
    (std::endian::native == std::endian::little || std::endian::native == std::endian::big);

template<class T> [[gnu::always_inline]] inline T dyadic_fraction(T value, int* exponent)
{
    if constexpr (binary64_layout<T>)
    {
        const auto bits = std::bit_cast<std::uint64_t>(value);
        constexpr std::uint64_t mask = 0x7ffULL << 52;
        const auto e = (bits & mask) >> 52;
        if (e > 0 && e < 2047)
        {
            *exponent = static_cast<int>(e) - 1022;
            return std::bit_cast<T>((bits & ~mask) | (1022ULL << 52));
        }
        if ((bits << 1) == 0)
        {
            *exponent = 0;
            return value;
        }
    }
    return std::frexp(value, exponent);
}

template<class T> inline T dyadic_scale(T value, int shift)
{
    if constexpr (binary64_layout<T>)
    {
        const auto bits = std::bit_cast<std::uint64_t>(value);
        constexpr std::uint64_t mask = 0x7ffULL << 52;
        const auto e = static_cast<std::int64_t>((bits & mask) >> 52);
        const auto target = e + static_cast<std::int64_t>(shift);
        if (e > 0 && e < 2047 && target > 0 && target < 2047)
            return std::bit_cast<T>((bits & ~mask) | (static_cast<std::uint64_t>(target) << 52));
        if ((bits << 1) == 0)
            return value;
    }
    return std::scalbn(value, shift);
}

inline double mass_product_ratio(double a, double b, double c, double divisor, int exponent = 0)
{
    int a_exp, b_exp, c_exp, divisor_exp;
    const double mantissa = dyadic_fraction(a, &a_exp) * dyadic_fraction(b, &b_exp) * dyadic_fraction(c, &c_exp) /
                            dyadic_fraction(divisor, &divisor_exp);
    return dyadic_scale(mantissa, exponent + a_exp + b_exp + c_exp - divisor_exp);
}

inline double cube_residual(double root, double mass)
{
    const double square = root * root;
    return std::fma(root, std::fma(root, root, -square), std::fma(root, square, -mass));
}

inline double bracketed_cubic_root(double mass)
{
    if (mass == 0)
        return 0;
    int exponent;
    dyadic_fraction(mass, &exponent);
    const int units = exponent / 3;
    const double scaled = dyadic_scale(mass, -3 * units);
    double seed = std::cbrt(scaled);
    seed -= cube_residual(seed, scaled) / (3 * seed * seed);
    const double lower = std::nextafter(seed, 0.);
    const double upper = std::nextafter(seed, std::numeric_limits<double>::infinity());
    if (!(cube_residual(lower, scaled) <= 0 && cube_residual(upper, scaled) >= 0))
        throw std::invalid_argument("EQMOM cube root failed its binary-scaled residual bracket.");
    return dyadic_scale(seed, units);
}

// Scaling also covers a near-cut difference whose numerator is subnormal in kg.
inline double difference_of_cubes_ratio(double difference, double left, double right)
{
    int units;
    dyadic_fraction(std::max(std::abs(left), std::abs(right)), &units);
    const double a = dyadic_scale(left, -units);
    const double b = dyadic_scale(right, -units);
    const double denominator = std::fma(a, a, std::fma(a, b, b * b));
    return mass_product_ratio(difference, 1, 1, denominator, -2 * units);
}

inline bool resolvable_overlap_width(double lower_mass, double upper_mass, double lower_root, double upper_root)
{
    const double width = difference_of_cubes_ratio(upper_mass - lower_mass, upper_root, lower_root);
    return std::nextafter(lower_mass, upper_mass) < upper_mass && std::isfinite(width) &&
           lower_root + width > lower_root;
}
} // namespace SimpleFluid::Reacting::eqmom_coordinate_detail
