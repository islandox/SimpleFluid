/** @file EqmomSourceMeasure.hh
 * @brief Restricted component measures for segmented EQMOM sources.
 */
#pragma once

#include "MoM/quadratures/EqmomMoments.hh"
#include "utils/export_helper.hh"

#include <array>
#include <vector>

namespace SimpleFluid::Reacting
{
/** Count-weighted local moments of orders zero through four on [lower, upper).
 * Bounds must lie in the kernel support. A Gamma upper bound can be infinite.
 * Deep Beta tails use a density-scaled incomplete integral before count
 * weighting. This query never applies the positive rule's omission policy.
 * @throws std::invalid_argument For invalid input or an unrepresentable restriction.
 */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT std::array<double, 5> eqmom_restricted_moments(
    EqmomKernelKind kernel, const EqmomPrimaryComponent& component, double lower_local, double upper_local);
} // namespace SimpleFluid::Reacting

namespace SimpleFluid::Reacting::eqmom_coordinate_detail
{
class EqmomSegmentCoordinate;
}

namespace SimpleFluid::Reacting::eqmom_source_detail
{
struct MeasureNode
{
    double local;
    double weight;
    // Filled by native matching for continuous rules. Raw panel nodes and atoms leave this unset.
    double mass_kg = 0.;
};

/** Count density at an interior point of a continuous kernel. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL double density(
    EqmomKernelKind kernel, const EqmomPrimaryComponent& component, double local);

/** Omission proof for an exhausted routed panel with subnormal total count.
 * Requires a normal parent and all five enclosing probabilities at most 2^-200.
 */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL bool negligible_subnormal_count(
    EqmomKernelKind kernel, const EqmomPrimaryComponent& component, double lo, double hi);

/** Positive rule checked through order four against the restricted measure.
 * For a normal parent count, omit a subnormal restricted count before
 * quadrature if all five enclosing probabilities are at most 2^-200.
 * Otherwise a failed numerical certificate may omit a
 * tail only if all five enclosing probabilities are at most 2^-200 and
 * either a restricted order is below normal or a bound is below 2^-850.
 * Retain every certified normal-count rule. Count underflow and unresolved subnormal
 * narrow restrictions also require the five bounds for omission.
 */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL std::vector<MeasureNode> positive_rule(EqmomKernelKind kernel,
    const EqmomPrimaryComponent& component, double lo, double hi,
    const eqmom_coordinate_detail::EqmomSegmentCoordinate& coordinate, unsigned refinement = 0,
    bool cluster_upper = false);

/** Restricted source rule with cubic clustering at or near preimages of zero physical mass. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL std::vector<MeasureNode> mapped_zero_positive_rule(EqmomKernelKind kernel,
    const EqmomPrimaryComponent& component, double lo, double hi,
    const eqmom_coordinate_detail::EqmomSegmentCoordinate& coordinate, bool at_lower, bool at_upper);

/** Workspace for the fixed primary kernel of one continuous film component. */
struct PositiveRuleCache
{
    using Moments = std::array<double, 5>;

    struct Decision
    {
        Moments whole, split;
        unsigned depth;
        bool accepted;
    };

    struct Panel
    {
        double lo, hi;
        std::vector<Decision> decisions;
        std::vector<MeasureNode> nodes;
    };

    double support_lo, support_hi;
    std::vector<Panel> panels;
    // Raw-panel reuse can affect how much of a negligible tail's split
    // budget remains. Track accesses and replacements for whole-rule reuse.
    std::size_t revision = 0;
    bool consulted = false;
};

/** Reuse raw stationary-panel results after checking the original adaptive
 * decisions against the current interval reference. Match native moments on
 * the assembled restriction every time. The cache is bound to this kernel. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL std::vector<MeasureNode> cached_positive_rule(EqmomKernelKind kernel,
    const EqmomPrimaryComponent& component, double lo, double hi,
    const eqmom_coordinate_detail::EqmomSegmentCoordinate& coordinate, PositiveRuleCache& cache);
} // namespace SimpleFluid::Reacting::eqmom_source_detail
