#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

namespace SimpleFluid::Reacting::eqmom_test
{
/** Integrate the crossing polynomial analytically in the Bernstein basis on the clipped interval. */
inline double analytic_crossing_mass(double lower, double upper, double before, double after)
{
    const double a = std::clamp(std::min(before, after), lower, upper);
    const double b = std::clamp(std::max(before, after), lower, upper);
    if (!(a < b))
        return a * a * a;

    const double width = upper - lower;
    const double sa = (a - lower) / width, sb = (b - lower) / width;
    const double ca = (upper - a) / width, cb = (upper - b) / width;
    const std::array density{sa * ca, sa * cb + sb * ca, sb * cb};
    const std::array mass{a * a * a, 3 * a * a * b, 3 * a * b * b, b * b * b};

    // The integral of t^k (1-t)^(n-k) is 1/[(n+1) binom(n,k)].
    constexpr std::array inverse_binomial{1., 1. / 5, 1. / 10, 1. / 10, 1. / 5, 1.};
    double weighted_mass = 0.;
    for (std::size_t i = 0; i < density.size(); ++i)
        for (std::size_t j = 0; j < mass.size(); ++j)
            weighted_mass += density[i] * mass[j] * inverse_binomial[i + j];
    return weighted_mass / (2 * (density[0] + .5 * density[1] + density[2]));
}
} // namespace SimpleFluid::Reacting::eqmom_test
