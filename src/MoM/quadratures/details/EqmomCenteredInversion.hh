#pragma once

#include "MoM/quadratures/EqmomMoments.hh"

#include <cmath>
#include <optional>

namespace SimpleFluid::Reacting::eqmom_inversion_detail
{
// Positive arguments. Form only powers of a ratio in [0,1], so even
// very small compact intervals retain the same relative shoulder.
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL inline double softmin_8(double a, double b)
{
    const double m = std::min(a, b), r = m / std::max(a, b);
    const double r2 = r * r, r4 = r2 * r2;
    return m * std::exp(-.125 * std::log1p(r4 * r4));
}

struct PrimaryFit
{
    std::array<double, 5> means{}, fractions{};
    std::size_t size = 0;
    // Both widths use the same binary exponent as the means. A blend
    // stores the two-node group first, then the three-node group.
    double width = 0, three_width = 0;
};

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL inline bool supports_center_pinned_beta(
    const EqmomSegmentSpec& spec, EqmomInversionVersion version)
{
    return version == EqmomInversionVersion::StrictCentered && spec.kernel == EqmomKernelKind::Beta &&
           spec.coordinate == EqmomCoordinateKind::CubeRootPhysicalMass && spec.primary_nodes == 2;
}

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomSegmentInversion invert_centered(
    const EqmomPopulationSchema& schema, std::size_t segment, std::span<const double> input, int raw_exponent);

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL bool is_center_pinned_beta_support_failure(
    const EqmomPopulationSchema& schema, std::size_t segment, std::span<const double> input);

/** Certify interior Beta moment realizability and bound the between-primary
 * variance fraction of every compatible common-width two-node representation.
 */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL std::optional<double> beta_between_primary_bound(
    const EqmomPopulationSchema& schema, std::size_t segment, std::span<const double> input);

// The candidate is in binary64 local coordinates. The certificate independently
// scales the original raw block and evaluates the published candidate in those units.
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomSegmentInversion certify_centered(const EqmomPopulationSchema& schema,
    std::size_t segment, std::span<const double> input, const PrimaryFit& fit, EqmomInversionStatus status);
} // namespace SimpleFluid::Reacting::eqmom_inversion_detail
