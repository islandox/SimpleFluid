/** @file EqmomSourceMeasure.hh
 * @brief Restricted component measures for segmented EQMOM sources.
 */
#pragma once

#include "MoM/quadratures/EqmomMoments.hh"
#include "utils/export_helper.hh"

#include <array>
#include <cstddef>
#include <cstdint>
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
/** Private policy for restricted measures. Only routed film children opt in by default. */
enum class PositiveRulePolicy : std::uint8_t
{
    Legacy,
    KernelAdapted,
    Collision ///< Compare full-support Gaussian orders before subdividing the donor.
};

enum class PanelMethod : std::uint8_t
{
    FullBetaJacobi,
    LeftJacobi,
    RightJacobi,
    Legendre,
    PeakLegendre,
    ShoulderJacobi,
    FullGammaLaguerre,
    ShiftedLaguerre,
    MappedJacobi,
    Reference,
    BetaLaguerre,
    Count
};

enum class FilmPanelDomain : std::uint8_t
{
    Full,
    Left,
    Right,
    Interior,
    Peak,
    Mapped,
    InfiniteTail,
    Count
};

enum class WheelerMode : std::uint8_t
{
    Off,
    R4,
    R6,
    All4,
    All6,
    R6Tail5
};

struct WheelerTrial
{
    WheelerMode mode;
    std::size_t donor;
    bool speculative = false;

    unsigned order() const
    {
        if (mode == WheelerMode::All4 || (donor <= 1 && mode == WheelerMode::R4))
            return 4;
        if (mode == WheelerMode::All6 || (donor <= 1 && (mode == WheelerMode::R6 || mode == WheelerMode::R6Tail5)))
            return 6;
        return 0;
    }
};

// Mutually exclusive reasons for entering reference integration on routed children.
enum class LegacyReason : std::uint8_t
{
    NearMinimum,
    Cancellation,
    FinalDepth,
    Explicit,
    Tail,
    Selector,
    Subnormal,
    Raw,
    Matching,
    Exception,
    Count
};

// Exactly one terminal outcome per routed fallback. Intermediate attempts
// (including failed lower orders) never contribute to these bins.
enum class PanelFailure : std::uint8_t
{
    Split,
    LeftShoulder,
    Shoulder,
    PeakClearance,
    PeakNarrow,
    Build,
    Support,
    Budget,
    OrderSix,
    ChildUnavailable,
    ChildDisagreement,
    Composite,
    OrderEight,
    OrderTen,
    OrderTwelve,
    FiveOrders,
    CountMismatch,
    Mass,
    Positive,
    Subnormal,
    Exception,
    Count
};

struct PanelCacheStatistics
{
    std::size_t lookups = 0, hits = 0, cold = 0, shift = 0, decisions = 0;
};

/** Caller-owned cumulative counters. Methods distinguish full support, endpoint, interior, peak,
 * mapped and infinite-tail work. Density work includes anchors, smooth remainders, deep-tail
 * derivatives and narrow target rules. Reference tails are distinct from whole-rule fallbacks.
 */
struct PanelStatistics
{
    std::array<std::size_t, static_cast<std::size_t>(PanelMethod::Count)> methods{};
    std::array<std::size_t, 17> orders{};
    std::array<std::size_t, static_cast<std::size_t>(FilmPanelDomain::Count)> routed_domains{};
    // Nonempty construction counts exclude cache hits. Film callers also
    // report the actual rule traffic including reused certificates.
    std::size_t nonempty_rules = 0, cache_hits = 0, reused_nodes = 0;
    std::size_t retention_rules = 0, retention_nodes = 0, routed_rules = 0, routed_nodes = 0;
    std::size_t attempts = 0, subdivisions = 0, escalations = 0, fallbacks = 0, reference_tails = 0;
    std::size_t density_evaluations = 0, target_evaluations = 0, narrow_targets = 0, retained_nodes = 0;
    std::size_t raw_failures = 0, matching_failures = 0, candidate_exceptions = 0;
    std::size_t cdf_hits = 0, cdf_misses = 0;
    double max_relative_tilt = 0.;
    std::size_t rule_evictions = 0, stable_hits = 0, stable_evictions = 0, peak_entries = 0, peak_nodes = 0;
    std::size_t kg_failures = 0;
    std::size_t wheeler_attempts = 0, wheeler_certified = 0, wheeler_fallbacks = 0, wheeler_unwinds = 0;
    std::size_t retention_total = 0, retention_eligible = 0, retention_adapted_used = 0, retention_adapted_fallback = 0;
    std::size_t retention_shadow_decision_flips = 0, retention_legacy_nodes = 0, retention_adapted_nodes = 0;
    std::array<std::size_t, static_cast<std::size_t>(PanelFailure::Count)> terminal{};
    PanelCacheStatistics retention_cache{}, routed_cache{}, other_cache{};
    // Actual routed reference integrations only, excluding cache hits and retention.
    std::array<std::size_t, static_cast<std::size_t>(LegacyReason::Count)> routed_legacy{};
};

/** One continuous solve's unweighted endpoint probabilities. Each slot has
 * separate lower/upper values for the five shifts of the exact base shape.
 * Counts, interval differences, lift decisions and certificates are never cached.
 */
struct EndpointTailCache
{
    enum class Guard : std::uint8_t
    {
        Gamma,
        FractionalBeta
    };
    struct Key
    {
        std::uint64_t a, b, scale, x;
        int rounding;
        Guard guard;
        bool operator==(const Key&) const = default;
    };
    struct Entry
    {
        Key key;
        std::array<double, 10> values;
        unsigned valid = 0;
    };
    std::array<std::array<Entry, 2>, 16> sets;
};

/** Apply the public restricted-moment semantics with a solve-local endpoint workspace. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL std::array<double, 5> cached_restricted_moments(EqmomKernelKind kind,
    const EqmomPrimaryComponent& component, double lo, double hi, EndpointTailCache& tails,
    PanelStatistics* stats = nullptr);

struct MeasureNode
{
    double local;
    double weight;
    // Filled by native matching for continuous rules. Raw panel nodes and atoms leave this unset.
    double mass_kg = 0.;
};

/** Whether ordinary finite film roots may try the embedded G7–K15 rule. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL bool k15_enabled();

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
    bool cluster_upper = false, PositiveRulePolicy policy = PositiveRulePolicy::Legacy,
    PanelStatistics* stats = nullptr, EndpointTailCache* tails = nullptr);

/** Restricted source rule with cubic clustering at or near preimages of zero physical mass. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL std::vector<MeasureNode> mapped_zero_positive_rule(EqmomKernelKind kernel,
    const EqmomPrimaryComponent& component, double lo, double hi,
    const eqmom_coordinate_detail::EqmomSegmentCoordinate& coordinate, bool at_lower, bool at_upper,
    PositiveRulePolicy policy = PositiveRulePolicy::Legacy, PanelStatistics* stats = nullptr,
    EndpointTailCache* tails = nullptr, LegacyReason reason = LegacyReason::Count);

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
        int density_shift = 0;
        bool k15 = false;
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
    const eqmom_coordinate_detail::EqmomSegmentCoordinate& coordinate, PositiveRuleCache& cache,
    PositiveRulePolicy policy = PositiveRulePolicy::Legacy, PanelStatistics* stats = nullptr,
    EndpointTailCache* tails = nullptr, LegacyReason reason = LegacyReason::Count, bool retention = false);
} // namespace SimpleFluid::Reacting::eqmom_source_detail
