#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace SimpleFluid::Reacting::eqmom_coordinate_detail
{
inline double mass_product_ratio(double a, double b, double c, double divisor, int exponent = 0)
{
    int a_exp, b_exp, c_exp, divisor_exp;
    const double mantissa =
        std::frexp(a, &a_exp) * std::frexp(b, &b_exp) * std::frexp(c, &c_exp) / std::frexp(divisor, &divisor_exp);
    return std::scalbn(mantissa, exponent + a_exp + b_exp + c_exp - divisor_exp);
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
    std::frexp(mass, &exponent);
    const int units = exponent / 3;
    const double scaled = std::scalbn(mass, -3 * units);
    double seed = std::cbrt(scaled);
    seed -= cube_residual(seed, scaled) / (3 * seed * seed);
    const double lower = std::nextafter(seed, 0.);
    const double upper = std::nextafter(seed, std::numeric_limits<double>::infinity());
    if (!(cube_residual(lower, scaled) <= 0 && cube_residual(upper, scaled) >= 0))
        throw std::invalid_argument("EQMOM cube root failed its binary-scaled residual bracket.");
    return std::scalbn(seed, units);
}

// Scaling also covers a near-cut difference whose numerator is subnormal in kg.
inline double difference_of_cubes_ratio(double difference, double left, double right)
{
    int units;
    std::frexp(std::max(std::abs(left), std::abs(right)), &units);
    const double a = std::scalbn(left, -units);
    const double b = std::scalbn(right, -units);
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
