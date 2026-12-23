/** @file EqmomKernelPanelTests.cc
 * @brief Dispatch, cost, allocation and source-certificate regressions for the opt-in rules.
 */
#include "MoM/quadratures/details/EqmomKernelPanel.hh"
#include "MoM/unitTests/EqmomKernelPanelFixtures.hh"
#include "MoM/unitTests/EqmomNativeOverlapFixture.hh"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <iostream>
#include <limits>
#include <new>
#include <numeric>
#include <optional>
#include <string>

namespace
{
thread_local bool measuring = false;
thread_local std::size_t allocations = 0;

void* allocate(std::size_t bytes)
{
    if (measuring)
        ++allocations;
    if (void* p = std::malloc(bytes ? bytes : 1))
        return p;
    throw std::bad_alloc();
}
} // namespace

void* operator new(std::size_t size)
{
    return allocate(size);
}
void* operator new[](std::size_t size)
{
    return allocate(size);
}
void operator delete(void* p) noexcept
{
    std::free(p);
}
void operator delete[](void* p) noexcept
{
    std::free(p);
}
void operator delete(void* p, std::size_t) noexcept
{
    std::free(p);
}
void operator delete[](void* p, std::size_t) noexcept
{
    std::free(p);
}

namespace SimpleFluid::Reacting::eqmom_source_detail
{
namespace
{
using eqmom_coordinate_detail::EqmomSegmentCoordinate;
using enum EqmomKernelKind;
using enum PositiveRulePolicy;
constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr double epsilon = std::numeric_limits<double>::epsilon();

using Case = eqmom_test::KernelPanelCase;
using eqmom_test::captured;

EqmomPopulationSchema captured_schema()
{
    const auto base = eqmom_test::native_overlap_schema();
    std::vector<EqmomSegmentSpec> specs(base.segments().begin(), base.segments().end());
    constexpr std::array lower{
        1.8667888253607224e-22, 2.0859589031446275e-18, 1.9664574287000397e-16, 2.1828076039362972e-14};
    constexpr std::array upper{4.7804686164174462e-18, 3.9345219113900975e-16, 4.4078864244546934e-14, infinity};
    for (std::size_t i = 0; i < specs.size(); ++i)
    {
        specs[i].lower_mass_kg = lower[i];
        specs[i].upper_mass_kg = upper[i];
    }
    return {std::make_shared<const SpeciesCatalog>(base.catalog()), base.catalog_fingerprint(), base.population(),
        eqmom_test::NativeOverlapGas{}, base.mass_scale_kg(), {{7, 1.}}, std::move(specs), base.lower_boundary_policy(),
        base.upper_boundary_policy(), base.closure_versions()};
}

void check_certificate(const Case& test, const EqmomSegmentCoordinate& coordinate, std::span<const MeasureNode> nodes)
{
    const auto target = eqmom_restricted_moments(test.kind, test.component, test.lo, test.hi);
    ASSERT_FALSE(nodes.empty());
    std::array<detail::CompensatedSum<double>, 5> raw{};
    detail::CompensatedSum<double> kg;
    const int shift = -std::ilogb(target[0]);
    for (const auto& node : nodes)
    {
        ASSERT_GT(node.weight, 0.);
        ASSERT_GT(node.local, test.lo);
        ASSERT_LT(node.local, test.hi);
        ASSERT_EQ(node.mass_kg, coordinate.local_to_physical_mass_kg(node.local));
        double power = std::scalbn(node.weight, shift);
        detail::binary64::append_product(kg, power, node.mass_kg);
        for (auto& sum : raw)
        {
            sum += power;
            power *= node.local;
        }
    }
    auto scaled = target;
    for (std::size_t k = 0; k < raw.size(); ++k)
    {
        scaled[k] = std::scalbn(target[k], shift);
        ASSERT_GT(scaled[k], 0.);
        EXPECT_LE(std::abs(raw[k].value() - scaled[k]) / scaled[k], k == 0 ? 16 * epsilon : 32e-12 + 8 * epsilon);
    }
    const double expected = coordinate.segment_mass_kg(scaled);
    EXPECT_LE(std::abs(kg.value() - expected) / expected, 16 * epsilon);
}

void compare_rules(const Case& test, const EqmomSegmentCoordinate& coordinate)
{
    SCOPED_TRACE(test.name);
    PanelStatistics legacy, adapted;
    const auto before =
        positive_rule(test.kind, test.component, test.lo, test.hi, coordinate, 0, false, Legacy, &legacy);
    const auto after =
        positive_rule(test.kind, test.component, test.lo, test.hi, coordinate, 0, false, KernelAdapted, &adapted);
    std::cout << test.name << " nodes=" << before.size() << "->" << after.size()
              << " density=" << legacy.density_evaluations << "->" << adapted.density_evaluations
              << " target=" << adapted.target_evaluations << " fallbacks=" << adapted.fallbacks
              << " tilt=" << adapted.max_relative_tilt << '\n';
    check_certificate(test, coordinate, before);
    check_certificate(test, coordinate, after);
    EXPECT_EQ(adapted.fallbacks, 0u);
    EXPECT_EQ(after.size(), 4u);
    EXPECT_EQ(after.size(), adapted.retained_nodes);
    EXPECT_LT(adapted.density_evaluations, legacy.density_evaluations);
    EXPECT_EQ(legacy.target_evaluations, adapted.target_evaluations);
    if (adapted.narrow_targets)
    {
        EXPECT_GE(adapted.target_evaluations, 48u);
        EXPECT_EQ(adapted.orders[4], 3u);
        EXPECT_EQ(before.size(), 16u);
    }
}

// Compare against the generic arithmetic, including both parts of each
// subtotal. Restoring the environment matters for other tests in this image.
struct ArithmeticEnvironment
{
    std::fenv_t saved{};
    int saved_errno = errno;
    ArithmeticEnvironment() { std::fegetenv(&saved); }
    ~ArithmeticEnvironment()
    {
        std::fesetenv(&saved);
        errno = saved_errno;
    }
};

auto bits_of(double value)
{
    return std::bit_cast<std::uint64_t>(value);
}

TEST(EqmomBinary64, AllExponentFieldsAndBoundaryShifts)
{
    ArithmeticEnvironment restore;
    using namespace eqmom_coordinate_detail;
    using Limits = std::numeric_limits<int>;
    for (int rounding : {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO})
    {
        ASSERT_EQ(std::fesetround(rounding), 0);
        for (std::uint64_t field = 0; field <= 2047; ++field)
            for (auto sign : {0ULL, 1ULL << 63})
                for (auto trailing : {0ULL, 1ULL, 1ULL << 51, (1ULL << 52) - 1})
                {
                    volatile double input = std::bit_cast<double>(sign | (field << 52) | trailing);
                    const double x = input;
                    int a = 0, b = 0;
                    ASSERT_EQ(bits_of(dyadic_fraction(x, &a)), bits_of(std::frexp(x, &b)));
                    if (field != 2047)
                        ASSERT_EQ(a, b);
                    const int e = static_cast<int>(field);
                    for (int shift : {Limits::min(), -1075, -1074, -1023, -1022, -1, 0, 1, 1022, 1023, 1074,
                             Limits::max(), -e, 1 - e, 2046 - e, 2047 - e})
                    {
                        ASSERT_EQ(bits_of(dyadic_scale(x, shift)), bits_of(std::scalbn(x, shift)))
                            << std::hexfloat << x << " shift " << shift;
                    }
                }
        // Both sides of a tie rounding from the largest subnormal into the minimum normal.
        for (double x : {0x1.ffffffffffffep-1022, 0x1.fffffffffffffp-1022, 0x1p-1021, -0x1.fffffffffffffp-1022,
                 0x1p-1022, -0x1p-1022})
            for (int shift : {-1, -53, 2046})
            {
                volatile double input = x;
                std::feclearexcept(FE_ALL_EXCEPT);
                errno = 0;
                const double expected = std::scalbn(input, shift);
                const int error = errno, flags = std::fetestexcept(FE_ALL_EXCEPT);
                std::feclearexcept(FE_ALL_EXCEPT);
                errno = 0;
                const double result = dyadic_scale(input, shift);
                const int actual_error = errno, actual_flags = std::fetestexcept(FE_ALL_EXCEPT);
                EXPECT_EQ(bits_of(result), bits_of(expected));
                EXPECT_EQ(actual_error, error);
                EXPECT_EQ(actual_flags, flags);
            }
    }
}

TEST(EqmomBinary64, ScaledChainsPreserveEachCompensatedComponent)
{
    ArithmeticEnvironment restore;
    using namespace eqmom_coordinate_detail;
    const auto compare = [](const ScaledMass& a, const ScaledMass& b)
    {
        ASSERT_EQ(a.exponent, b.exponent);
        for (auto i : {0, 1})
            ASSERT_EQ(bits_of(a.mantissa.components()[i]), bits_of(b.mantissa.components()[i]));
        ASSERT_EQ(bits_of(a.in_units(0)), bits_of(std::scalbn(b.mantissa.value(), b.exponent)));
    };
    constexpr std::array values{0., -0., 0x1p-1074, -0x1p-1074, 0x0.fffffffffffffp-1022, 0x1p-1022, 0x1p-900,
        0x1.0000000000001p-1, -.5, .7, .9999999999999999, 1., -1., 1.1, 0x1.fffffffffffffp1023};
    for (int rounding : {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO})
    {
        ASSERT_EQ(std::fesetround(rounding), 0);
        for (double a : values)
            for (double b : values)
            {
                auto reference = ScaledMass::product({a, b});
                auto result = ScaledMass::positive_product(a, b);
                compare(result, reference);
                for (double x : {.7, -.375, 0x1.0000000000001p-1, 0x1p-1074, -0.})
                {
                    int shift;
                    const auto fraction = std::frexp(x, &shift);
                    if (fraction == 0 || reference.mantissa.value() == 0)
                        reference = {};
                    else
                    {
                        detail::binary64::multiply(reference.mantissa, fraction);
                        reference.exponent += shift;
                    }
                    result.multiply_by(ScaledMass::Factor(x), rounding == FE_TONEAREST);
                    compare(result, reference);
                }
            }
    }
}
TEST(EqmomBinary64, CompensatedResidualsAndUnrepresentableProducts)
{
    using namespace eqmom_coordinate_detail;
    ArithmeticEnvironment restore;
    ASSERT_EQ(std::fesetround(FE_TONEAREST), 0);
    // A zero term resets its exponent. If a nonzero term fails the
    // normal-product guard the old mantissa survives the exponent advance.
    for (double high : {0., -0., 0x1p-1074, 0x1p-1022, 1., -1., .75, -.75})
    {
        for (double low : {0., -0., 0x1p-1074, -0x1p-1074, 0x1p-53, -0x1p-53, .75, -.75})
        {
            for (double multiplier : {0., -0., .5, -.5, .9, 2., 0x1p-1074})
            {
                ScaledMass actual{Sum::from_components(high, low), 13};
                auto expected = actual;
                int shift;
                const double factor = std::frexp(multiplier, &shift);
                if (factor == 0 || expected.mantissa.value() == 0)
                    expected = {};
                else
                {
                    detail::binary64::multiply(expected.mantissa, factor);
                    expected.exponent += shift;
                }
                actual.multiply_by(ScaledMass::Factor(multiplier), true);
                ASSERT_EQ(actual.exponent, expected.exponent);
                for (auto i : {0, 1})
                    ASSERT_EQ(bits_of(actual.mantissa.components()[i]), bits_of(expected.mantissa.components()[i]));
            }
        }
    }
}

TEST(EqmomKernelPanel, RoutedRecoveryCertifiesOnceAndCountsOnlyTerminalMisses)
{
    const auto schema = captured_schema();
    const EqmomSegmentCoordinate coordinate(schema, 1);
    const auto check = [&](const Case& test, unsigned size, bool matching)
    {
        SCOPED_TRACE(test.name);
        PanelStatistics stats;
        const PanelRequest r{Beta, test.component, test.lo, test.hi, 0, false, false};
        const auto nodes = routed_positive_rule(r, coordinate, &stats);
        check_certificate(test, coordinate, nodes);
        EXPECT_EQ(stats.fallbacks, 0u);
        EXPECT_EQ(std::accumulate(stats.terminal.begin(), stats.terminal.end(), std::size_t{}), 0u);
        EXPECT_EQ(nodes.size(), size);
        if (matching)
            EXPECT_EQ(stats.matching_failures, 1u);
        else
            EXPECT_TRUE(std::isfinite(choose_kernel_panel(r).split));
    };
    check({"post-match", Beta, {29082496710.468906, .054675510398074945, 0., .025643335443321515}, .025702189439050581,
              .051404378878101162, 1},
        8, true);
    check({"finite split", Beta, {665.89700000145115, .051884573166901475, 0., .0073035358185638199},
              .022466638114204053, .044933276228408106, 1},
        16, false);
}

TEST(EqmomKernelPanel, RoutedFailuresKeepTheLastCertificateAndLegacyRule)
{
    const auto schema = captured_schema();
    const EqmomSegmentCoordinate coordinate(schema, 1);
    const EqmomPrimaryComponent donor{1., .5, 0., .0005};
    const auto check = [&](double lo, double hi, PanelFailure reason)
    {
        PanelStatistics stats;
        auto nodes = routed_positive_rule({Beta, donor, lo, hi, 0, false, false}, coordinate, &stats);
        const auto original = positive_rule(Beta, donor, lo, hi, coordinate);
        // A routed fallback must reproduce the selected film estimator.
        // Non-film positive_rule always retains the original GL16 layout.
        PositiveRuleCache cache{lo, hi, {}};
        const auto legacy = k15_enabled() ? cached_positive_rule(Beta, donor, lo, hi, coordinate, cache, Legacy,
                                                nullptr, nullptr, LegacyReason::Count, true)
                                          : original;
        EXPECT_EQ(stats.orders[15] > 0, k15_enabled());
        EXPECT_LE(nodes.size(), original.size());
        check_certificate({"fallback", Beta, donor, lo, hi, 1}, coordinate, nodes);
        ASSERT_EQ(nodes.size(), legacy.size());
        for (std::size_t i = 0; i < nodes.size(); ++i)
        {
            EXPECT_EQ(nodes[i].local, legacy[i].local);
            EXPECT_EQ(nodes[i].weight, legacy[i].weight);
        }
        EXPECT_EQ(stats.fallbacks, 1u);
        EXPECT_EQ(std::accumulate(stats.terminal.begin(), stats.terminal.end(), std::size_t{}), 1u);
        EXPECT_EQ(stats.terminal[static_cast<std::size_t>(reason)], 1u);
    };
    check(.49, .75, PanelFailure::PeakClearance);
    check(.36, .362, PanelFailure::FiveOrders);
    check(.638, .64, PanelFailure::FiveOrders);
}

TEST(EqmomKernelPanel, StationarySubpanelsDistinguishHitsAndInvalidations)
{
    const auto schema = captured_schema();
    const EqmomSegmentCoordinate coordinate(schema, 1);
    PositiveRuleCache cache{.25, .375, {}};
    PanelStatistics stats;
    const auto build = [&]
    {
        return cached_positive_rule(
            Beta, {1., .5, 0., .5}, .25, .375, coordinate, cache, Legacy, &stats, nullptr, LegacyReason::Count, true);
    };
    ASSERT_FALSE(build().empty());
    ASSERT_FALSE(cache.panels.empty());
    ASSERT_FALSE(build().empty());
    ++cache.panels.front().density_shift;
    ASSERT_FALSE(build().empty());
    ASSERT_FALSE(cache.panels.front().decisions.empty());
    auto& decision = cache.panels.front().decisions.front();
    decision.accepted = !decision.accepted;
    ASSERT_FALSE(build().empty());
    const auto& c = stats.retention_cache;
    EXPECT_EQ(c.lookups, 4u);
    EXPECT_EQ(c.hits, 1u);
    EXPECT_EQ(c.shift, 1u);
    EXPECT_EQ(c.decisions, 1u);
    EXPECT_EQ(c.cold, 1u);
}

TEST(EqmomKernelPanel, KronrodRootPromotesBeforeBisecting)
{
    struct RestoreFlag
    {
        static constexpr const char* name() { return "SIMPLEFLUID_EQMOM_K15"; }
        const char* previous = std::getenv(name());
        const std::optional<std::string> saved = previous ? std::optional<std::string>{previous} : std::nullopt;
        ~RestoreFlag()
        {
            if (saved)
                setenv(name(), saved->c_str(), 1);
            else
                unsetenv(name());
        }
    } flag;
    const auto schema = captured_schema();
    const EqmomSegmentCoordinate coordinate(schema, 1);
    constexpr Case uniform{"uniform", Beta, {1., .5, 0., .5}, .25, .375, 1};
    constexpr Case promotion{"promotion", Beta, {1., .5, 0., .01}, .25, .375, 1};
    constexpr Case subdivision{"subdivision", Beta, {1., .5, 0., .01}, .01, .10, 1};
    const auto build = [&](const Case& test, PositiveRuleCache& cache, PanelStatistics& stats,
                           LegacyReason reason = LegacyReason::Count)
    {
        return cached_positive_rule(
            test.kind, test.component, test.lo, test.hi, coordinate, cache, Legacy, &stats, nullptr, reason, true);
    };
    const auto expect_same = [](const auto& actual, const auto& expected)
    {
        ASSERT_EQ(actual.size(), expected.size());
        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            EXPECT_EQ(actual[i].local, expected[i].local);
            EXPECT_EQ(actual[i].weight, expected[i].weight);
            EXPECT_EQ(actual[i].mass_kg, expected[i].mass_kg);
        }
    };

    PositiveRuleCache cache{uniform.lo, uniform.hi, {}};
    ASSERT_EQ(setenv(flag.name(), "0", 1), 0);
    PanelStatistics legacy_stats;
    const auto legacy = build(uniform, cache, legacy_stats);
    ASSERT_EQ(legacy.size(), 16u);
    EXPECT_EQ(legacy_stats.orders[16], 3u);
    EXPECT_EQ(legacy_stats.orders[15], 0u);

    ASSERT_EQ(setenv(flag.name(), "1", 1), 0);
    PanelStatistics embedded_stats;
    const auto embedded = build(uniform, cache, embedded_stats);
    check_certificate(uniform, coordinate, embedded);
    ASSERT_EQ(embedded.size(), 15u);
    EXPECT_EQ(embedded_stats.orders[15], 1u);
    EXPECT_EQ(embedded_stats.orders[16], 0u);
    EXPECT_EQ(embedded_stats.density_evaluations, 15u);
    ASSERT_EQ(cache.panels.size(), 2u);
    EXPECT_FALSE(cache.panels.front().k15);
    EXPECT_TRUE(cache.panels.back().k15);
    const auto revision = cache.revision;

    PanelStatistics reused_stats;
    expect_same(build(uniform, cache, reused_stats), embedded);
    EXPECT_EQ(reused_stats.retention_cache.hits, 1u);
    EXPECT_EQ(reused_stats.density_evaluations, 0u);
    EXPECT_EQ(cache.revision, revision);

    // A corrupt embedded subtotal still cannot leave the original moment gate.
    // Retrying must reuse the separate unmodified GL16 history.
    cache.panels.back().nodes.front().weight *= 2.;
    PanelStatistics retry_stats;
    expect_same(build(uniform, cache, retry_stats), legacy);
    EXPECT_EQ(retry_stats.retention_cache.hits, 2u);
    EXPECT_EQ(cache.revision, revision);
    for (const auto reason : {LegacyReason::NearMinimum, LegacyReason::Cancellation, LegacyReason::FinalDepth})
    {
        PanelStatistics protected_stats;
        expect_same(build(uniform, cache, protected_stats, reason), legacy);
        EXPECT_EQ(protected_stats.retention_cache.hits, 1u);
        EXPECT_EQ(protected_stats.orders[15], 0u);
    }

    PositiveRuleCache promoted_cache{promotion.lo, promotion.hi, {}};
    PanelStatistics promoted_stats;
    const auto promoted = build(promotion, promoted_cache, promoted_stats);
    check_certificate(promotion, coordinate, promoted);
    EXPECT_EQ(promoted.size(), 16u);
    EXPECT_EQ(promoted_stats.orders[15], 1u);
    EXPECT_EQ(promoted_stats.orders[16], 1u);
    EXPECT_EQ(promoted_stats.density_evaluations, 31u);

    PositiveRuleCache split_cache{subdivision.lo, subdivision.hi, {}};
    PanelStatistics split_stats;
    const auto split = build(subdivision, split_cache, split_stats);
    check_certificate(subdivision, coordinate, split);
    EXPECT_EQ(split_stats.orders[15], 1u);
    EXPECT_GT(split.size(), 16u);
    ASSERT_EQ(setenv(flag.name(), "0", 1), 0);
    PanelStatistics standard_stats;
    expect_same(build(subdivision, split_cache, standard_stats), split);
    EXPECT_EQ(standard_stats.orders[16], split_stats.orders[16]);
}

TEST(EqmomKernelPanel, ScreenedTailUsesOneFiveNodeRuleOnlyOnEligibleDonors)
{
    const auto schema = captured_schema();
    const EqmomSegmentCoordinate coordinate(schema, 0);
    constexpr Case tail{"tail", Beta, {29082496710.468906, .054675510398074945, 0., .025643335443321515},
        .37115557117380793, .68752781115393646, 0};
    PanelStatistics stats;
    WheelerTrial trial{WheelerMode::R6Tail5, 0};
    const PanelRequest request{Beta, tail.component, tail.lo, tail.hi, 0, false, false};
    const auto nodes = routed_positive_rule(request, coordinate, &stats, nullptr, &trial);
    ASSERT_TRUE(trial.speculative);
    ASSERT_EQ(nodes.size(), 5u);
    EXPECT_EQ(stats.wheeler_attempts, 1u);
    check_certificate(tail, coordinate, nodes);
    trial.donor = 2;
    static_cast<void>(routed_positive_rule(request, coordinate, &stats, nullptr, &trial));
    EXPECT_FALSE(trial.speculative);
    EXPECT_EQ(stats.wheeler_attempts, 1u);
}

TEST(EqmomKernelPanel, Step11RoundedNormalizationPreservesTracePanelMass)
{
    const auto schema = captured_schema();
    const EqmomSegmentCoordinate coordinate(schema, 1);
    // At C3 and C8 the normalized subtotal was within 16 epsilon, but
    // summing the rounded weights moved the result one spacing outside.
    constexpr double lo = .067249751688431531, hi = .077914355537008026;
    constexpr std::array panels{
        Case{"C3 cell 8319", Beta, {8.7063497787795828e-49, .018691477816757625, 0., 6.7624657368205783e-05}, lo,
            .077914373475980694, 1},
        Case{"C7 cell 8117 on C8 bounds", Beta, {5.5370057535093256e-49, .01136912821824386, 0., .00011453473699521672},
            lo, hi, 1},
        Case{
            "C8 cell 8117", Beta, {5.5370057534843082e-49, .011369128218243733, 0., .00011453473699521565}, lo, hi, 1}};
    for (auto panel : panels)
    {
        SCOPED_TRACE(panel.name);
        const auto upper = std::bit_cast<std::int64_t>(panel.hi);
        for (int offset = -32; offset <= 32; ++offset)
        {
            SCOPED_TRACE(offset);
            panel.hi = std::bit_cast<double>(upper + offset);
            const auto legacy = positive_rule(Beta, panel.component, lo, panel.hi, coordinate, 0, false, Legacy);
            check_certificate(panel, coordinate, legacy);
            const auto routed =
                routed_positive_rule({Beta, panel.component, lo, panel.hi, 0, false, false}, coordinate);
            check_certificate(panel, coordinate, routed);
        }
    }
}

TEST(EqmomKernelPanel, CapturedInteriorRestrictionsRetainFiveOrdersAndPhysicalMass)
{
    const auto schema = captured_schema();
    for (const auto& test : captured)
        compare_rules(test, EqmomSegmentCoordinate{schema, test.segment});
}

TEST(EqmomKernelPanel, FullAndRestrictedWork)
{
    const auto schema = eqmom_test::annular_source_schema();
    for (const auto& test : {Case{"Beta", Beta, {2., .5, 0., .25}, 0., 1., 0},
             Case{"Gamma", ShiftedGamma, {1., 1., 0., 1.}, 0., infinity, 1},
             Case{"Left", Beta, {1., .25, 0., .25}, 0., .25, 0}, Case{"Right", Beta, {1., .75, 0., .25}, .75, 1., 0},
             Case{"ExponentialTail", ShiftedGamma, {1., 1., 0., 1.}, 8., infinity, 1}})
        compare_rules(test, EqmomSegmentCoordinate{schema, test.segment});
}

TEST(EqmomKernelPanel, WheelerAdmissionAndRankLossLeaveTheReferenceIntact)
{
    const auto schema = eqmom_test::native_overlap_schema();
    const EqmomSegmentCoordinate coordinate(schema, 0);
    const EqmomPrimaryComponent donor{29082496710.468906, .054675510398074945, 0., .025643335443321515};
    const PanelRequest request{Beta, donor, .054783331193679369, .37115557117380793, 0, false, false};
    const auto legacy = routed_positive_rule(request, coordinate);
    PanelStatistics stats;
    WheelerTrial trial{WheelerMode::R6, 2};
    const auto excluded = routed_positive_rule(request, coordinate, &stats, nullptr, &trial);
    EXPECT_FALSE(trial.speculative);
    EXPECT_EQ(stats.wheeler_attempts, 0u);
    ASSERT_EQ(excluded.size(), legacy.size());
    for (std::size_t i = 0; i < legacy.size(); ++i)
    {
        EXPECT_EQ(excluded[i].weight, legacy[i].weight);
        EXPECT_EQ(excluded[i].local, legacy[i].local);
    }
    trial.mode = WheelerMode::All6;
    const auto enabled = routed_positive_rule(request, coordinate, &stats, nullptr, &trial);
    EXPECT_TRUE(trial.speculative);
    EXPECT_EQ(enabled.size(), 6u);
    EXPECT_EQ(stats.wheeler_certified, 1u);
    // A near-atomic, clipped peak has normal targets but insufficient
    // precision in its monomial pivots. No failed weights may survive.
    const EqmomPrimaryComponent concentrated{1., .5, 0., 5e-7};
    const PanelRequest hard{Beta, concentrated, .5, .504, 0, false, false};
    const auto baseline = routed_positive_rule(hard, coordinate);
    const auto fallback = routed_positive_rule(hard, coordinate, &stats, nullptr, &trial);
    ASSERT_EQ(fallback.size(), baseline.size());
    EXPECT_FALSE(trial.speculative);
    EXPECT_EQ(stats.wheeler_attempts, 2u);
    EXPECT_EQ(stats.wheeler_fallbacks, 1u);
    for (std::size_t i = 0; i < baseline.size(); ++i)
    {
        EXPECT_EQ(fallback[i].local, baseline[i].local);
        EXPECT_EQ(fallback[i].weight, baseline[i].weight);
        EXPECT_EQ(fallback[i].mass_kg, baseline[i].mass_kg);
    }
    SmallRule rule;
    const auto targets = eqmom_restricted_moments(Beta, donor, request.lo, request.hi);
    EXPECT_FALSE(build_peak_wheeler({Beta, donor, request.lo, request.hi, 0, true, false}, 6, targets, rule));
    EXPECT_FALSE(build_peak_wheeler({Beta, donor, request.lo, request.hi, 1, false, false}, 6, targets, rule));
    EXPECT_FALSE(build_peak_wheeler(request, 7, targets, rule));
    EXPECT_FALSE(build_peak_wheeler(request, 4, {1., .125, .015625, .001953125, .000244140625}, rule));
    EXPECT_TRUE(rule.active().empty());
}

TEST(EqmomKernelPanel, FixedCapacityConstructionDoesNotAllocate)
{
    GaussianScratch scratch;
    SmallRule rule;
    constexpr EqmomPrimaryComponent beta{1., .5, 0., .5}, gamma{1., 1., 0., 1.};
    const std::array requests{PanelRequest{Beta, beta, 0., 1., 0, false, false},
        PanelRequest{ShiftedGamma, gamma, 0., infinity, 0, false, false},
        PanelRequest{Beta, beta, .45, .46, 0, false, false}, PanelRequest{Beta, beta, 0., .1, 0, false, false},
        PanelRequest{Beta, beta, .9, 1., 0, false, false}, PanelRequest{Beta, beta, .4, .41, 0, true, false},
        PanelRequest{ShiftedGamma, gamma, 8., infinity, 0, false, false},
        PanelRequest{ShiftedGamma, gamma, 0., .1, 0, false, false}};
    constexpr EqmomPrimaryComponent peak{29082496710.468906, .054675510398074945, 0., .025643335443321515};
    const PanelRequest restriction{Beta, peak, .054783331193679369, .37115557117380793, 0, false, false};
    const auto moments = eqmom_restricted_moments(Beta, peak, restriction.lo, restriction.hi);
    bool built = true;
    allocations = 0;
    measuring = true;
    for (unsigned order : {4u, 5u, 6u})
        built &= build_peak_wheeler(restriction, order, moments, rule);
    for (unsigned order : {4u, 5u, 6u})
    {
        built &= small_beta(order, .3, .01, scratch, rule);
        built &= small_gamma(order, 1., .01, scratch, rule);
        built &= small_power(order, .25, scratch, rule);
        built &= small_legendre(order, rule);
        built &= small_laguerre(order, rule);
    }
    built &= small_power(8, 70., scratch, rule);
    built &= small_legendre(8, rule);
    built &= small_legendre(10, rule);
    built &= small_legendre(12, rule);
    built &= small_laguerre(8, rule);
    built &= small_laguerre(10, rule);
    constexpr EqmomPrimaryComponent shoulder{1., .04, 0., .01};
    const PanelRequest panel{Beta, shoulder, .39959566650246836, .74261246904004174, 0, false, false};
    built &= build_kernel_panel(panel, static_beta_panel(panel), scratch, rule) == CandidateStatus::Built;
    for (const auto& request : requests)
        built &= build_kernel_panel(request, choose_kernel_panel(request), scratch, rule) == CandidateStatus::Built;
    measuring = false;
    EXPECT_TRUE(built);
    EXPECT_EQ(allocations, 0u);
}

TEST(EqmomKernelPanel, StaticShoulderScreensPreserveFiniteSupport)
{
    constexpr EqmomPrimaryComponent donor{1., .04, 0., .01};
    const auto method = [&](double lo, double hi, bool mapped = false)
    { return static_beta_panel({Beta, donor, lo, hi, 0, mapped, false}).method; };
    EXPECT_EQ(method(.39, .74, true), PanelMethod::Reference);
    EXPECT_EQ(method(.01, .1), PanelMethod::Reference);
    const double lo = .4, slope = 95 / .6 - 3 / .4;
    EXPECT_EQ(method(lo, lo + 35.99 / slope), PanelMethod::Reference);
    EXPECT_EQ(method(lo, lo + 36.01 / slope), PanelMethod::BetaLaguerre);
    GaussianScratch scratch;
    SmallRule rule;
    EXPECT_NE(build_kernel_panel(
                  {Beta, donor, lo, lo + 10 / slope, 0, false, false}, {PanelMethod::BetaLaguerre, 10}, scratch, rule),
        CandidateStatus::Built);
    EXPECT_EQ(rule.size, 0u);
}

TEST(EqmomKernelPanel, OmissionNeedsAllFiveBoundsAndPhysicalSupport)
{
    const auto schema = eqmom_test::annular_source_schema();
    const EqmomSegmentCoordinate gamma{schema, 1};
    const auto adapted = [&](EqmomPrimaryComponent c, double lo, double hi)
    { return positive_rule(ShiftedGamma, c, lo, hi, gamma, 0, false, KernelAdapted); };
    constexpr double scale = 0x1p-15;
    constexpr EqmomPrimaryComponent tail{0x1p-794, scale, 0., scale};
    EXPECT_THROW((void) adapted(tail, 153 * scale, 154 * scale), std::invalid_argument);
    EXPECT_TRUE(adapted(tail, 156 * scale, 157 * scale).empty());
    EXPECT_TRUE(adapted({1., 1., 0., 1.}, 746., infinity).empty());
    EXPECT_THROW((void) adapted({0x1p-860, 1., 0., 1.}, 153., infinity), std::invalid_argument);
    EXPECT_THROW((void) adapted({0x1p-30, 1., 0., 1.}, 0., 0x1p-1001), std::invalid_argument);
    EXPECT_TRUE(adapted({0x1p100, 1., 0., 1.}, 735., 736.).empty());
    EXPECT_TRUE(adapted({1., .5, 0., 0.}, 0., .5).empty());
    ASSERT_EQ(adapted({1., .5, 0., 0.}, .5, 1.).size(), 1u);
}
TEST(EqmomKernelPanel, PeakWindowsCoverTheModeAndKeepBothResidualTails)
{
    const auto schema = eqmom_test::annular_source_schema();
    for (const auto& test : {Case{"BetaPeak", Beta, {1., .5, 0., 5e-7}, .1, .9, 0},
             Case{"GammaPeak", ShiftedGamma, {1., 10., 0., .001}, 2., 12., 1}})
    {
        SCOPED_TRACE(test.name);
        const EqmomSegmentCoordinate coordinate{schema, test.segment};
        const PanelRequest request{test.kind, test.component, test.lo, test.hi, 0, false, false};
        const auto window = kernel_panel_peak(request);
        ASSERT_TRUE(window);
        EXPECT_EQ(choose_kernel_panel(request).method, PanelMethod::PeakLegendre);
        EXPECT_EQ(window->lo, std::fma(-6., window->width, window->mode));
        EXPECT_EQ(window->hi, std::fma(6., window->width, window->mode));
        PanelStatistics stats;
        const auto nodes =
            positive_rule(test.kind, test.component, test.lo, test.hi, coordinate, 0, false, KernelAdapted, &stats);
        ASSERT_EQ(stats.fallbacks, 0u);
        EXPECT_GT(stats.orders[8], 1u);
        ASSERT_FALSE(nodes.empty());
        EXPECT_EQ(stats.reference_tails, 0u);
        EXPECT_EQ(stats.methods[static_cast<std::size_t>(PanelMethod::ShoulderJacobi)], 2u);
        EXPECT_LT(nodes.front().local, std::fma(-8., window->width, window->mode));
        EXPECT_GT(nodes.back().local, std::fma(8., window->width, window->mode));
        check_certificate(test, coordinate, nodes);
        PanelStatistics baseline;
        const auto legacy =
            positive_rule(test.kind, test.component, test.lo, test.hi, coordinate, 0, false, Legacy, &baseline);
        EXPECT_LE(nodes.size(), legacy.size());
        EXPECT_LE(stats.density_evaluations, baseline.density_evaluations);
        std::cout << test.name << " nodes=" << legacy.size() << "->" << nodes.size()
                  << " density=" << baseline.density_evaluations << "->" << stats.density_evaluations
                  << " GL8=" << stats.orders[8] << " reference tails=" << stats.reference_tails << '\n';
    }
}

TEST(EqmomKernelPanel, SplitAndOrderDecisionsAreOnlyProposals)
{
    constexpr EqmomPrimaryComponent gamma{1., .5, 0., .125};
    const PanelRequest before_mode{ShiftedGamma, gamma, .25, infinity, 0, false, false};
    const auto tail = choose_kernel_panel(before_mode);
    EXPECT_LE(std::abs(tail.split / (19. * .125) - 1), 2 * epsilon);
    GaussianScratch scratch;
    SmallRule rule;
    EXPECT_EQ(build_kernel_panel(before_mode, tail, scratch, rule), CandidateStatus::Subdivide);
    EXPECT_EQ(rule.size, 0u);
    constexpr EqmomPrimaryComponent singular{1., .5, 0., 1.};
    const PanelRequest near_zero{Beta, singular, 1e-6, .1, 0, false, false};
    EXPECT_EQ(choose_kernel_panel(near_zero).split, std::sqrt(near_zero.lo) * std::sqrt(near_zero.hi));
    const PanelRequest near_one{Beta, singular, .9, 1 - 1e-6, 0, false, false};
    EXPECT_EQ(choose_kernel_panel(near_one).split, 1 - std::sqrt(1 - near_one.lo) * std::sqrt(1 - near_one.hi));
    const auto schema = eqmom_test::annular_source_schema();
    const EqmomSegmentCoordinate beta{schema, 0};
    constexpr Case difficult{"Beta8", Beta, {1., .5, 0., 1. / 16}, .4, .6, 0};
    PanelStatistics stats;
    const auto accepted = positive_rule(Beta, difficult.component, .4, .6, beta, 0, false, KernelAdapted, &stats);
    EXPECT_GT(stats.raw_failures, 0u);
    EXPECT_GT(stats.subdivisions, 0u);
    EXPECT_EQ(stats.fallbacks, 0u);
    check_certificate(difficult, beta, accepted);
    constexpr EqmomPrimaryComponent uniform{1., .5, 0., .5};
    PanelStatistics mapped;
    const auto both = mapped_zero_positive_rule(Beta, uniform, .35, .42, beta, true, true, KernelAdapted, &mapped);
    EXPECT_GT(mapped.subdivisions, 0u);
    EXPECT_GE(mapped.methods[static_cast<std::size_t>(PanelMethod::MappedJacobi)], 2u);
    EXPECT_EQ(mapped.fallbacks, 0u);
    check_certificate({"Both", Beta, uniform, .35, .42, 0}, beta, both);
}

TEST(EqmomKernelPanel, AdjacentEndpointsAndInvalidRequestsKeepReferenceSemantics)
{
    const auto schema = eqmom_test::annular_source_schema();
    const EqmomSegmentCoordinate beta{schema, 0};
    constexpr EqmomPrimaryComponent uniform{1., .5, 0., .5};
    for (const auto policy : {Legacy, KernelAdapted})
    {
        EXPECT_THROW((void) positive_rule(Beta, uniform, std::nextafter(1., 0.), 1., beta, 0, false, policy),
            std::invalid_argument);
        EXPECT_THROW((void) positive_rule(Beta, uniform, 0., std::nextafter(0., 1.), beta, 0, false, policy),
            std::invalid_argument);
        EXPECT_THROW((void) positive_rule(Beta, uniform, .9, .8, beta, 0, false, policy), std::invalid_argument);
        EXPECT_THROW((void) positive_rule(Beta, uniform, 0., 1., beta, 9, false, policy), std::invalid_argument);
    }
}

TEST(EqmomKernelPanel, RetentionTrialRejectsMappedAndUnresolvedWithoutRawCacheMutation)
{
    const auto schema = captured_schema();
    const EqmomSegmentCoordinate coordinate(schema, 1);
    constexpr EqmomPrimaryComponent uniform{1., .5, 0., .5};
    PositiveRuleCache cache{.25, .375, {}};
    const auto original = cached_positive_rule(Beta, uniform, .25, .375, coordinate, cache);
    auto revision = cache.revision;
    PanelStatistics stats;
    EndpointTailCache tails;
    auto candidate = try_retention_rule({Beta, uniform, .25, .375, 0, false, false}, coordinate, &stats, &tails);
    EXPECT_EQ(stats.orders[16], 0u);
    EXPECT_GT(stats.attempts, 0u);
    // Normal count alone does not prove a complete positive GL16 grid.
    EXPECT_FALSE(try_retention_rule({Beta, {0x1p-500, .5, 0., .5}, .25, .375, 0, false, false}, coordinate));
    EXPECT_FALSE(try_retention_rule({Beta, uniform, .25, std::nextafter(.25, 1.), 0, false, false}, coordinate));
    ASSERT_TRUE(candidate);
    EXPECT_EQ(candidate->size(), 4u);
    EXPECT_FALSE(try_retention_rule({Beta, uniform, .25, .375, 0, true, false}, coordinate));
    EXPECT_FALSE(try_retention_rule({Beta, uniform, .25, .375, 0, false, true}, coordinate));
    EXPECT_FALSE(try_retention_rule({Beta, uniform, 0., .375, 0, false, false}, coordinate));
    EXPECT_FALSE(try_retention_rule({Beta, {0x1p-1040, .5, 0., .5}, .25, .375, 0, false, false}, coordinate));
    const auto reused = cached_positive_rule(Beta, uniform, .25, .375, coordinate, cache);
    EXPECT_EQ(cache.revision, revision);
    ASSERT_EQ(reused.size(), original.size());
    for (std::size_t i = 0; i < original.size(); ++i)
        EXPECT_EQ(reused[i].weight, original[i].weight);
}

TEST(EqmomKernelPanel, ExistingRawPanelCacheCannotSubstituteForAnAdaptedCertificate)
{
    const auto schema = eqmom_test::annular_source_schema();
    const EqmomSegmentCoordinate coordinate{schema, 0};
    constexpr EqmomPrimaryComponent uniform{1., .5, 0., .5};
    PositiveRuleCache cache{.25, .375, {}};
    const auto before = cached_positive_rule(Beta, uniform, .25, .375, coordinate, cache);
    ASSERT_EQ(before.size(), 16u);
    const auto revision = cache.revision;
    const auto small = cached_positive_rule(Beta, uniform, .25, .375, coordinate, cache, KernelAdapted);
    EXPECT_EQ(small.size(), 4u);
    EXPECT_EQ(cache.revision, revision);
    const auto after = cached_positive_rule(Beta, uniform, .25, .375, coordinate, cache);
    ASSERT_EQ(before.size(), after.size());
    for (std::size_t i = 0; i < before.size(); ++i)
    {
        EXPECT_EQ(before[i].local, after[i].local);
        EXPECT_EQ(before[i].weight, after[i].weight);
        EXPECT_EQ(before[i].mass_kg, after[i].mass_kg);
    }
}
TEST(EqmomKernelPanel, ExplicitRefinementChangesTheIntegrationGrid)
{
    const auto schema = eqmom_test::annular_source_schema();
    const EqmomSegmentCoordinate beta{schema, 0};
    constexpr EqmomPrimaryComponent uniform{1., .5, 0., .5};
    for (unsigned depth : {0u, 1u, 2u})
    {
        const auto nodes = positive_rule(Beta, uniform, 0., 1., beta, depth, false, KernelAdapted);
        ASSERT_EQ(nodes.size(), 4u << depth);
        for (std::size_t i = 0; i < nodes.size(); ++i)
            EXPECT_EQ(std::floor(std::ldexp(nodes[i].local, depth)), static_cast<double>(i / 4));
    }
}

TEST(EqmomKernelPanel, Run28PreservesConditionalDensityOnParentAndChildren)
{
    const auto& test = captured[1];
    const auto schema = captured_schema();
    const EqmomSegmentCoordinate coordinate{schema, test.segment};
    const double a = test.component.local_mean / test.component.width,
                 b = (1 - test.component.local_mean) / test.component.width;
    const double mid = std::midpoint(test.lo, test.hi);
    for (const auto& [lo, hi] : {std::pair{test.lo, test.hi}, std::pair{test.lo, mid}, std::pair{mid, test.hi}})
    {
        const auto nodes = positive_rule(Beta, test.component, lo, hi, coordinate, 0, false, KernelAdapted);
        ASSERT_EQ(nodes.size(), 4u);
        for (std::size_t j = 0; j < 2; ++j)
        {
            const auto& left = nodes[j];
            const auto& right = nodes[3 - j];
            const double dx = right.local - left.local;
            const double ratio =
                std::exp((a - 1) * std::log1p(dx / left.local) + (b - 1) * std::log1p(-dx / (1 - left.local)));
            EXPECT_LE(std::abs((right.weight / left.weight) / ratio - 1), 1e-11);
        }
    }
}

TEST(EqmomKernelPanel, BeforeModeTransitionAndSteepInfiniteTailStayCertified)
{
    const auto schema = eqmom_test::annular_source_schema();
    const EqmomSegmentCoordinate coord{schema, 1};
    for (const auto& test : {Case{"BeforeMode", ShiftedGamma, {1., .5, 0., .125}, .25, infinity, 1},
             Case{"SteepTail", ShiftedGamma, {1., 10., 0., 1.}, 1., infinity, 1}})
    {
        SCOPED_TRACE(test.name);
        PanelStatistics stats;
        const auto nodes =
            positive_rule(test.kind, test.component, test.lo, test.hi, coord, 0, false, KernelAdapted, &stats);
        EXPECT_EQ(stats.fallbacks, 0u);
        EXPECT_GT(stats.subdivisions, 0u);
        if (test.component.width == 1.)
            EXPECT_EQ(stats.reference_tails, 1u);
        else
            EXPECT_GT(stats.methods[static_cast<std::size_t>(PanelMethod::ShiftedLaguerre)], 0u);
        check_certificate(test, coord, nodes);
    }
}
TEST(EqmomKernelPanel, ShiftedLaguerreVariationDependsOnTheCandidateOrder)
{
    // At A=1.9 and k=1.5, D4 is about 0.89 but D5 exceeds one.
    const EqmomPrimaryComponent component{1., 1.5, 0., 1.};
    const PanelRequest request{ShiftedGamma, component, 1.9, infinity, 0, false, false};
    const auto choice = choose_kernel_panel(request);
    EXPECT_EQ(choice.method, PanelMethod::ShiftedLaguerre);
    EXPECT_EQ(choice.order, 4u);
    SmallRule rule;
    GaussianScratch scratch;
    ASSERT_EQ(build_kernel_panel(request, choice, scratch, rule), CandidateStatus::Built);
    EXPECT_EQ(rule.size, 4u);
}

TEST(EqmomKernelPanel, AFailedFifthOrderCandidateEscalatesBeforeSubdivision)
{
    const auto schema = eqmom_test::annular_source_schema();
    const EqmomSegmentCoordinate coordinate{schema, 0};
    constexpr Case test{"U-shaped", Beta, {1., .2 / (.2 + .4), 0., 1. / (.2 + .4)}, .25, .37, 0};
    PanelStatistics stats;
    const auto result =
        positive_rule(test.kind, test.component, test.lo, test.hi, coordinate, 0, false, KernelAdapted, &stats);
    EXPECT_EQ(stats.orders[5], 1u);
    EXPECT_EQ(stats.orders[6], 1u);
    EXPECT_EQ(stats.escalations, 1u);
    EXPECT_EQ(stats.subdivisions, 0u);
    EXPECT_EQ(stats.fallbacks, 0u);
    ASSERT_EQ(result.size(), 6u);
    check_certificate(test, coordinate, result);
}
TEST(EqmomKernelPanel, EndpointTailCacheSeparatesShiftsDirectionsAndWorkers)
{
    const auto worker = []
    {
        EndpointTailCache tails;
        PanelStatistics stats;
        const auto check = [&](EqmomKernelKind kind, const EqmomPrimaryComponent& c, double lo, double hi)
        {
            const auto actual = cached_restricted_moments(kind, c, lo, hi, tails, &stats);
            const auto expected = eqmom_restricted_moments(kind, c, lo, hi);
            for (std::size_t k = 0; k < actual.size(); ++k)
                EXPECT_EQ(std::bit_cast<std::uint64_t>(actual[k]), std::bit_cast<std::uint64_t>(expected[k]));
        };
        constexpr EqmomPrimaryComponent component{1., .25, 0., .125};
        check(Beta, component, .125, .375);
        EXPECT_EQ(stats.cdf_misses, 15u);
        EXPECT_EQ(stats.cdf_hits, 0u);
        check(Beta, component, .125, .375);
        EXPECT_EQ(stats.cdf_hits, 15u);
        // Both sides of the shared boundary may be required. Each side
        // belongs to the same endpoint, but has its own rounded probability.
        check(Beta, component, .375, .75);
        check(Beta, component, .375, std::nextafter(.75, 1.));
        check(Beta, {1., std::nextafter(.25, 1.), 0., .125}, .375, .75);
        check(ShiftedGamma, component, .375, .75);
        check(ShiftedGamma, {1., .5, 0., .25}, .375, .75);
        // Cycle many more boundaries than the table has entries.
        for (unsigned i = 1; i <= 96; ++i)
            check(Beta, component, i / 128., (i + 1) / 128.);
        EXPECT_THROW((void) cached_restricted_moments(Beta, component, .75, .375, tails), std::invalid_argument);
        check(Beta, component, .125, .375);
        return std::pair{stats.cdf_hits, stats.cdf_misses};
    };
    auto lane = std::async(std::launch::async, worker);
    EXPECT_EQ(worker(), lane.get());
}

TEST(EqmomKernelPanel, EndpointTailCacheRetainsLiftAndFractionalGuard)
{
    EndpointTailCache tails;
    PanelStatistics stats;
    const auto check = [&](const EqmomPrimaryComponent& c, double lo, double hi)
    {
        const auto expected = eqmom_restricted_moments(Beta, c, lo, hi);
        const auto actual = cached_restricted_moments(Beta, c, lo, hi, tails, &stats);
        EXPECT_EQ(actual, expected);
        const auto before = stats.cdf_hits;
        EXPECT_EQ(cached_restricted_moments(Beta, c, lo, hi, tails, &stats), expected);
        EXPECT_EQ(stats.cdf_hits - before, 15u);
    };
    // Run 36 cell 24600. Same normalized probabilities, different
    // extensive products and narrow-panel binary lifts.
    constexpr double lo = .74999829472764024, hi = .74999832137252087;
    for (double count : {2271056.2302454826, 1e20, std::scalbn(1e20, 900)})
        check({count, .0079207078973760597, 0., .0018708514748078354}, lo, hi);
    EXPECT_EQ(stats.cdf_misses, 15u);
    EXPECT_EQ(stats.narrow_targets, 6u);
    // Run 37 cell 19456 and its reflection exercise the guarded
    // continued fraction with the small second shape on either side.
    constexpr EqmomPrimaryComponent donor{9.094745643984357, .027673453194766714, 0., .00070281590141175836};
    constexpr double a = .40862408538922651, b = .4192920333173763;
    check(donor, a, b);
    check({donor.weight, 1 - donor.local_mean, 0., donor.width}, 1 - b, 1 - a);
    const auto schema = captured_schema();
    const EqmomSegmentCoordinate coordinate{schema, 1};
    for (const auto policy : {Legacy, KernelAdapted})
    {
        const auto fresh = positive_rule(Beta, donor, a, b, coordinate, 0, false, policy);
        const auto cached = positive_rule(Beta, donor, a, b, coordinate, 0, false, policy, &stats, &tails);
        ASSERT_FALSE(fresh.empty());
        ASSERT_EQ(cached.size(), fresh.size());
        for (std::size_t i = 0; i < fresh.size(); ++i)
        {
            EXPECT_EQ(cached[i].local, fresh[i].local);
            EXPECT_EQ(cached[i].weight, fresh[i].weight);
            EXPECT_EQ(cached[i].mass_kg, fresh[i].mass_kg);
        }
    }
}
} // namespace
} // namespace SimpleFluid::Reacting::eqmom_source_detail
