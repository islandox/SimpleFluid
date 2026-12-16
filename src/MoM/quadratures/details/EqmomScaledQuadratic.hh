#pragma once

#include "MoM/quadratures/details/EqmomCoordinateArithmetic.hh"
#include "utils/details/Binary64Arithmetic.hh"

namespace SimpleFluid::Reacting::eqmom_inversion_detail::scaled_quadratic
{
namespace
{
namespace binary64 = detail::binary64;
using binary64::Sum;
using eqmom_coordinate_detail::mass_product_ratio;
inline constexpr double epsilon = binary64::epsilon;
inline constexpr double quantum = std::numeric_limits<double>::denorm_min();
inline constexpr double infinity = std::numeric_limits<double>::infinity();

struct Estimate
{
    double value = 0, error = 0;

    [[nodiscard]] double lower() const { return std::nextafter(value - error, -infinity); }
    [[nodiscard]] double upper() const { return std::nextafter(value + error, infinity); }
    [[nodiscard]] double absolute_upper() const { return std::max(-lower(), upper()); }
    [[nodiscard]] bool positive() const { return std::isfinite(upper()) && lower() > 0; }
};

inline Estimate rounded(double value, double error)
{
    return {value, (error + epsilon * std::abs(value) + quantum) * (1 + 8 * epsilon)};
}

inline Estimate operator+(Estimate a, Estimate b)
{
    return rounded(a.value + b.value, a.error + b.error);
}

inline Estimate operator-(Estimate a, Estimate b)
{
    return a + Estimate{-b.value, b.error};
}

inline Estimate operator*(Estimate a, Estimate b)
{
    return rounded(a.value * b.value, std::abs(a.value) * b.error + std::abs(b.value) * a.error + a.error * b.error);
}

inline Estimate scale_binary(Estimate estimate, int exponent)
{
    if (exponent == 0)
        return estimate;
    return rounded(std::scalbn(estimate.value, exponent), std::scalbn(estimate.error, exponent) + quantum);
}

inline Estimate with_compensated_value(Estimate approximate, const Sum& exact_terms)
{
    const double value = exact_terms.value();
    return rounded(value, approximate.error + std::abs(value - approximate.value));
}

inline Sum multiply(const Sum& a, const Sum& b)
{
    Sum product;
    const auto [ah, al] = a.components();
    const auto [bh, bl] = b.components();
    binary64::append_product(product, ah, bh);
    product += ah * bl;
    product += al * bh;
    product += al * bl;
    return product;
}

inline Sum quotient(double numerator, double divisor, int shift)
{
    int exponent;
    const auto parts = binary64::normalized_ratio({numerator}, {divisor}, exponent);
    const auto [hi, lo] = parts.components();
    return Sum::from_components(std::scalbn(hi, exponent - shift), std::scalbn(lo, exponent - shift));
}

inline double cell_radius(double x, double divisor, int shift = 0)
{
    const double above = std::nextafter(x, infinity);
    const double spacing = std::isfinite(above) ? above - x : x - std::nextafter(x, 0.);
    // Divide by count before materializing the half-quantum.
    return mass_product_ratio(spacing, 1, 1, divisor, -1 - shift) * (1 + 4 * epsilon) + quantum;
}

inline Estimate normalized_difference(double after, double before, double count, int shift = 0)
{
    Sum difference;
    difference += after;
    difference += -before;
    Sum normalized;
    for (const double component : difference.components())
        normalized.append(quotient(component, count, shift));
    const double value = normalized.value();
    const double count_error = cell_radius(count, count);
    return rounded(
        value, (cell_radius(after, count, shift) + cell_radius(before, count, shift) + std::abs(value) * count_error) /
                   (1 - count_error));
}

inline Estimate normalized_moment(double moment, double count, int shift = 0)
{
    const double value = quotient(moment, count, shift).value();
    const double count_error = cell_radius(count, count);
    return rounded(value, (cell_radius(moment, count, shift) + std::abs(value) * count_error) / (1 - count_error));
}

inline double positive_root(double a, double b, double c)
{
    // Solve a x^2 + b x - c = 0 using a common binary unit.
    if (!(a > 0 && c > 0 && std::isfinite(a) && std::isfinite(b) && std::isfinite(c)))
        return std::numeric_limits<double>::quiet_NaN();
    const int exponent = std::ilogb(std::max({a, std::abs(b), c}));
    a = std::scalbn(a, -exponent);
    b = std::scalbn(b, -exponent);
    c = std::scalbn(c, -exponent);
    const double disc = std::hypot(b, 2 * std::sqrt(a) * std::sqrt(c));
    return b >= 0 ? (2 * c) / (b + disc) : (disc - b) / (2 * a);
}

struct PositiveRoot
{
    double value, lower, upper;

    [[nodiscard]] bool resolved() const
    {
        return lower > 0 && lower <= value && value <= upper && std::isfinite(upper);
    }
};

inline PositiveRoot enclose_positive_root(Estimate a, Estimate b, Estimate c)
{
    const double root = positive_root(a.value, b.value, c.value);
    // The positive root decreases with a and b and increases with c.
    const double lo = std::nextafter(positive_root(a.upper(), b.upper(), c.lower()) * (1 - 16 * epsilon), 0.);
    const double hi = std::nextafter(positive_root(a.lower(), b.lower(), c.upper()) * (1 + 16 * epsilon), infinity);
    return {root, lo, hi};
}
} // namespace
} // namespace SimpleFluid::Reacting::eqmom_inversion_detail::scaled_quadratic
