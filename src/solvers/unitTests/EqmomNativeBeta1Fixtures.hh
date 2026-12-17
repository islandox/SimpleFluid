#pragma once

#include "MoM/quadratures/EqmomMoments.hh"

#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <vector>

namespace SimpleFluid::Reacting::native_beta1_test
{
inline constexpr double reference_mass = 4.4078864244546934e-14;
inline constexpr double minimum_mass = 1.8667888253607224e-22;
inline constexpr EqmomClosureVersions versions{
    .inversion = EqmomInversionVersion::StrictCentered, .packing = EqmomPackingVersion::NativeCubicBeta1};

inline std::vector<EqmomSegmentSpec> segments()
{
    using enum EqmomCoordinateKind;
    using enum EqmomKernelKind;
    // Cubic reference radii of 2, 10 and 50 micrometres define the three mass cuts.
    constexpr double first_cut = reference_mass * .04 * .04 * .04;
    constexpr double second_cut = reference_mass * .2 * .2 * .2;
    std::vector<EqmomSegmentSpec> specs{{minimum_mass, first_cut, Beta, 1, 4, 0, CubeRootPhysicalMass},
        {first_cut, second_cut, Beta, 1, 4, 1, CubeRootPhysicalMass},
        {second_cut, reference_mass, Beta, 1, 4, 2, CubeRootPhysicalMass},
        {reference_mass, std::numeric_limits<double>::infinity(), ShiftedGamma, 2, 4, 3, CubeRootPhysicalMass}};
    for (std::size_t r = 1; r < specs.size(); ++r)
    {
        const double root =
            std::lerp(std::cbrt(specs[r - 1].lower_mass_kg), std::cbrt(specs[r - 1].upper_mass_kg), .75);
        specs[r].lower_mass_kg = root * root * root;
    }
    return specs;
}

inline std::array<double, 4> mass_polynomial(const EqmomPopulationSchema& schema, std::size_t r)
{
    const auto& spec = schema.segments()[r];
    const double b = std::cbrt(spec.lower_mass_kg);
    const double a =
        std::isfinite(spec.upper_mass_kg) ? std::cbrt(spec.upper_mass_kg) - b : std::cbrt(schema.mass_scale_kg());
    return {spec.lower_mass_kg, 3. * b * b * a, 3. * b * a * a, a * a * a};
}

inline double curvature(const std::array<double, 4>& kg, double second, double third)
{
    return (kg[2] * second + kg[3] * third) / (kg[2] + kg[3]);
}

// Positive analytic measure in each local coordinate. The tail contains two Gamma kernels with shared width.
inline double raw_moment(std::size_t segment, std::size_t k, bool right = false)
{
    if (segment != 3)
        return right ? 2. / (k + 2.) : 2. / ((k + 1.) * (k + 2.));
    double first = .75, second = .25;
    for (std::size_t j = 0; j < k; ++j)
    {
        first *= .5 + j * .0625;
        second *= 1. + j * .0625;
    }
    return first + second;
}

// Integrate a rate that is affine in the local coordinate alongside each native channel.
inline EqmomExpandedMoments moments(
    const EqmomPopulationSchema& schema, double count, bool right = false, double constant = 1., double slope = 0.)
{
    EqmomExpandedMoments result{std::vector<double>(schema.total_moment_width())};
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
    {
        const auto integral = [&](std::size_t k)
        { return count * (constant * raw_moment(r, k, right) + slope * raw_moment(r, k + 1, right)); };
        auto block = result.segment(schema, r);
        for (std::size_t k = 0; k < block.size(); ++k)
            block[k] = integral(k);
        if (r != 3)
            block[2] = curvature(mass_polynomial(schema, r), integral(2), integral(3));
    }
    return result;
}

inline double mass(const EqmomPopulationSchema& schema, std::size_t r, std::span<const double> block)
{
    const auto kg = mass_polynomial(schema, r);
    const double offset = kg[0] * block[0] + kg[1] * block[1];
    return schema.segments()[r].cubic_beta1() ? offset + (kg[2] + kg[3]) * block[2]
                                              : offset + kg[2] * block[2] + kg[3] * block[3];
}
} // namespace SimpleFluid::Reacting::native_beta1_test
