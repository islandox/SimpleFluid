#pragma once

#include "equations/EqmomMoments.hh"

namespace SimpleFluid::Reacting::eqmom_inversion_detail
{
struct PrimaryFit
{
    std::array<double, 2> means{}, fractions{};
    std::size_t size = 0;
    double width = 0;
};

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomSegmentInversion invert_centered(
    const EqmomPopulationSchema& schema, std::size_t segment, std::span<const double> input, int raw_exponent);

// The candidate is in binary64 local coordinates. The certificate independently
// scales the original raw block and evaluates the published candidate in those units.
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomSegmentInversion certify_centered(const EqmomPopulationSchema& schema,
    std::size_t segment, std::span<const double> input, const PrimaryFit& fit, EqmomInversionStatus status);
} // namespace SimpleFluid::Reacting::eqmom_inversion_detail
