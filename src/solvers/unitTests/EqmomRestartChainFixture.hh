#pragma once

#include "MoM/quadratures/EqmomMoments.hh"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace SimpleFluid::Reacting::eqmom_restart_test
{
enum class Basis
{
    CubicBeta1,
    CubicBeta2,
    PhysicalBeta1
};

// Reference cubic radii in micrometres and the reference physical mass constants.
inline constexpr std::array cut_radii{2., 10., 50.};
inline constexpr double minimum_mass_kg = 1.8667888253607224e-22;
inline constexpr double mass_scale_kg = 2.1411969704311708e-21;
inline constexpr double mass_at_50_micrometres_kg = 4.4078864244546934e-14;

struct Chain
{
    Basis basis = Basis::CubicBeta1;
    std::array<double, 3> overlap_start{.75, .75, .75};

    EqmomClosureVersions versions() const
    {
        return {.inversion = EqmomInversionVersion::StrictCentered,
            .packing =
                basis == Basis::CubicBeta1 ? EqmomPackingVersion::NativeCubicBeta1 : EqmomPackingVersion::CompactShape};
    }

    std::vector<EqmomSegmentSpec> segments() const
    {
        constexpr auto cubic = EqmomCoordinateKind::CubeRootPhysicalMass;
        const auto bounded_coordinate = basis == Basis::PhysicalBeta1 ? EqmomCoordinateKind::PhysicalMass : cubic;
        const auto mass = [](double radius)
        {
            const double x = radius / cut_radii.back();
            return mass_at_50_micrometres_kg * x * x * x;
        };
        std::vector<EqmomSegmentSpec> result;
        double lower = cut_radii.back() * std::cbrt(minimum_mass_kg / mass_at_50_micrometres_kg);
        for (std::size_t i = 0; i < cut_radii.size(); ++i)
        {
            const double upper = cut_radii[i];
            result.push_back({i == 0 ? minimum_mass_kg : mass(lower), mass(upper), EqmomKernelKind::Beta,
                basis == Basis::CubicBeta2 ? 2u : 1u, 4, static_cast<std::uint32_t>(i), bounded_coordinate});
            lower = std::lerp(lower, upper, overlap_start[i]);
        }
        result.push_back(
            {mass(lower), std::numeric_limits<double>::infinity(), EqmomKernelKind::ShiftedGamma, 2, 4, 3, cubic});
        return result;
    }
};

struct Seed
{
    EqmomExpandedMoments moments;
    std::array<double, 4> segment_mass_kg{};
    double number = 0.;

    double mass_kg() const { return std::accumulate(segment_mass_kg.begin(), segment_mass_kg.end(), 0.); }
};

inline Seed seed(const EqmomPopulationSchema& schema, double scale = 1.)
{
    // Uniform bounded kernels and two separated Gamma kernels of common
    // width. Integrate raw orders independently, then form the native slots.
    constexpr std::array counts{0x1p44L, 0x1p39L, 0x1p34L, 0x1p31L};
    Seed result{EqmomExpandedMoments{std::vector<double>(schema.total_moment_width())}};
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
    {
        const auto& spec = schema.segments()[r];
        const long double count = scale * counts[r];
        const bool bounded = spec.kernel == EqmomKernelKind::Beta;
        std::array<long double, 5> raw{};
        if (bounded)
        {
            for (std::size_t k = 0; k < raw.size(); ++k)
                raw[k] = count / static_cast<long double>(k + 1);
        }
        else
        {
            // Resolve tail stock on the same physical scale as the last
            // bounded section, expressed in the schema's Gamma coordinate.
            const long double tail_scale =
                std::cbrt(static_cast<long double>(mass_at_50_micrometres_kg) / schema.mass_scale_kg());
            for (const long double mean : {.25L, .75L})
            {
                long double moment = count / 2;
                for (std::size_t k = 0; k < raw.size(); ++k)
                {
                    raw[k] += moment;
                    moment *= tail_scale * (mean + static_cast<long double>(k) / 8);
                }
            }
        }

        auto block = result.moments.segment(schema, r);
        for (std::size_t k = 0; k < block.size(); ++k)
            block[k] = static_cast<double>(raw[k]);
        if (spec.coordinate == EqmomCoordinateKind::PhysicalMass)
        {
            result.segment_mass_kg[r] =
                static_cast<double>(spec.lower_mass_kg * raw[0] + (spec.upper_mass_kg - spec.lower_mass_kg) * raw[1]);
        }
        else
        {
            const long double b = std::cbrt(static_cast<long double>(spec.lower_mass_kg));
            const long double a = bounded ? std::cbrt(static_cast<long double>(spec.upper_mass_kg)) - b
                                          : std::cbrt(static_cast<long double>(schema.mass_scale_kg()));
            const long double c2 = 3 * b * a * a, c3 = a * a * a;
            result.segment_mass_kg[r] =
                static_cast<double>(b * b * b * raw[0] + 3 * b * b * a * raw[1] + c2 * raw[2] + c3 * raw[3]);
            if (spec.primary_nodes == 1)
                block[2] = static_cast<double>((c2 * raw[2] + c3 * raw[3]) / (c2 + c3));
        }
        result.number += static_cast<double>(count);
    }
    return result;
}
} // namespace SimpleFluid::Reacting::eqmom_restart_test
