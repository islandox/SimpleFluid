#pragma once

#include "utils/details/Binary64Arithmetic.hh"

namespace SimpleFluid::detail::geometry_arithmetic
{
using binary64::Sum;

inline Sum difference(double a, double b)
{
    Sum result;
    result += a;
    result += -b;
    return result;
}

// Exact dyadic scaling keeps translated coordinates small enough for
// fourth-order local moments, and normally leaves the operands unchanged.
inline int coordinate_shift(double magnitude)
{
    return std::isfinite(magnitude) && magnitude > 0 && (magnitude < 0x1p-200 || magnitude > 0x1p200)
               ? -std::ilogb(magnitude)
               : 0;
}

inline void append_product(Sum& total, const Sum& a, const Sum& b, double sign = 1)
{
    for (const double first : a.components())
        for (const double second : b.components())
            if (first != 0 && second != 0)
                binary64::append_product(total, sign * first, second);
}

inline void append_scaled(Sum& total, const Sum& source, double factor)
{
    for (const double part : source.components())
        if (part != 0 && factor != 0)
            binary64::append_product(total, part, factor);
}

// A binary64 quotient can round to the integer immediately below the requested
// ceiling. Decide the boundary with the original scaled numerator/denominator.
inline size_t interval_ceiling(const Sum& numerator, const Sum& denominator, size_t maximum, const char* message)
{
    const double estimate = std::ceil(numerator.value() / denominator.value());
    if (!std::isfinite(estimate) || estimate > static_cast<double>(maximum) + 1 || estimate < 0)
        throw std::overflow_error(message);
    size_t count = static_cast<size_t>(estimate);
    const double magnitude = std::max(std::abs(numerator.value()), std::abs(denominator.value()));
    const int shift = coordinate_shift(magnitude);
    const auto fits = [&](size_t candidate)
    {
        Sum margin;
        for (const double part : numerator.components())
            margin += std::scalbn(part, shift);
        for (const double part : denominator.components())
            binary64::append_product(margin, std::scalbn(part, shift), -static_cast<double>(candidate));
        return margin.value() <= 0;
    };
    if (count > 0 && fits(count - 1))
        --count;
    else if (!fits(count))
        ++count;
    if (count > maximum)
        throw std::overflow_error(message);
    return count;
}

template<class Point> inline Sum signed_xy_area_twice(const Point& origin, const Point& a, const Point& b)
{
    Sum area;
    append_product(area, difference(a.x, origin.x), difference(b.y, origin.y));
    append_product(area, difference(a.y, origin.y), difference(b.x, origin.x), -1);
    return area;
}

template<class Vector> inline Sum scalar_triple_product(const Vector& a, const Vector& b, const Vector& c)
{
    Sum result;
    for (size_t i = 0; i < 3; ++i)
    {
        const size_t j = (i + 1) % 3, k = (i + 2) % 3;
        Sum cross;
        binary64::append_product(cross, b.component(j), c.component(k));
        binary64::append_product(cross, -b.component(k), c.component(j));
        append_scaled(result, cross, a.component(i));
    }
    return result;
}
} // namespace SimpleFluid::detail::geometry_arithmetic
