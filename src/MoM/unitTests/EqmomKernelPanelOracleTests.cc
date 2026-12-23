/** @file EqmomKernelPanelOracleTests.cc
 * @brief Independent multiprecision moments and physical projections of positive kernel panels.
 */
#include "MoM/quadratures/EqmomSourceMeasure.hh"
#include "MoM/quadratures/details/EqmomKernelPanel.hh"
#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"
#include "MoM/quadratures/details/EqmomSmallGaussianRule.hh"
#include "MoM/unitTests/EqmomKernelPanelFixtures.hh"
#include "MoM/unitTests/EqmomNativeOverlapFixture.hh"

#include <boost/math/special_functions/beta.hpp>
#include <boost/math/special_functions/gamma.hpp>
#include <boost/multiprecision/cpp_dec_float.hpp>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace
{
using eqmom_coordinate_detail::EqmomSegmentCoordinate;
using eqmom_source_detail::GaussianScratch;
using eqmom_source_detail::MeasureNode;
using eqmom_source_detail::PositiveRulePolicy;
using eqmom_source_detail::SmallRule;
using Real = boost::multiprecision::cpp_dec_float_100;
using Moments = std::array<Real, 5>;

constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr double epsilon = std::numeric_limits<double>::epsilon();
constexpr double raw_tolerance = 32e-12 + 8 * epsilon;
constexpr double stock_tolerance = 16 * epsilon;
constexpr double oracle_tolerance = 1e-12;
constexpr auto beta = EqmomKernelKind::Beta;
constexpr auto gamma = EqmomKernelKind::ShiftedGamma;
constexpr auto physical = EqmomCoordinateKind::PhysicalMass;
constexpr auto cubic = EqmomCoordinateKind::CubeRootPhysicalMass;

void expect_relative(const Real& actual, const Real& expected, double tolerance)
{
    ASSERT_GT(expected, 0);
    const Real relative_error = abs(actual / expected - 1);
    EXPECT_LE(relative_error.convert_to<double>(), tolerance) << "actual " << actual << ", expected " << expected;
}

template<std::size_t Size>
std::array<Real, Size> power_sums(std::span<const MeasureNode> nodes, std::size_t orders = Size)
{
    std::array<Real, Size> sums{};
    for (const auto& node : nodes)
    {
        const Real local = node.local;
        Real term = node.weight;
        for (std::size_t k = 0; k < orders; ++k)
        {
            sums[k] += term;
            term *= local;
        }
    }
    return sums;
}

// Full-support reference moments use rising factorials. No recurrence coefficients,
// eigensolver, tabulated nodes or production moment routine enter this calculation.
void check_gaussian(const SmallRule& rule, unsigned order, double upper, const Real& shape, const Real& other_shape,
    const Real& scale, double count = 1.)
{
    ASSERT_EQ(rule.size, order);
    for (const auto& node : rule.active())
    {
        ASSERT_GT(node.local, 0.);
        ASSERT_LT(node.local, upper);
        ASSERT_GT(node.weight, 0.);
        ASSERT_TRUE(std::isfinite(node.weight));
    }
    const auto actual = power_sums<24>(rule.active(), 2 * order);
    Real expected = count;
    for (unsigned k = 0; k < 2 * order; ++k)
    {
        SCOPED_TRACE(k);
        expect_relative(actual[k], expected, 128 * epsilon);
        expected *= (shape + k) * scale;
        if (other_shape != 0)
            expected /= shape + other_shape + k;
    }
}

TEST(EqmomSmallGaussianOracle, LegendreAndOrdinaryLaguerreExactness)
{
    SmallRule rule;
    for (const auto order : {4u, 5u, 6u, 8u, 10u, 12u})
    {
        SCOPED_TRACE(order);
        ASSERT_TRUE(eqmom_source_detail::small_legendre(order, rule));
        check_gaussian(rule, order, 1., 1, 1, 1);
        if (order == 12)
            continue;
        ASSERT_TRUE(eqmom_source_detail::small_laguerre(order, rule));
        check_gaussian(rule, order, infinity, 1, 0, 1);
    }
}

TEST(EqmomSmallGaussianOracle, BetaAndOneSidedPowerExactness)
{
    constexpr std::array shapes{
        1e-8, 1e-5, 1e-3, .01, .1, .25, .5, .9, 1., 1.01, 1.5, 2., 4., 8., 16., 64., 256., 1e3, 1e4, 1e5, 1e6};
    SmallRule rule;
    GaussianScratch scratch;
    for (const auto order : {4u, 5u, 6u, 8u})
    {
        SCOPED_TRACE(order);
        for (const double a : shapes)
        {
            SCOPED_TRACE(a);
            ASSERT_TRUE(eqmom_source_detail::small_power(order, a, scratch, rule));
            check_gaussian(rule, order, 1., a, 1, 1);
            if (order == 8)
                continue;
            for (const double b : shapes)
            {
                SCOPED_TRACE(b);
                const double mean = a / (a + b), width = 1 / (a + b);
                ASSERT_TRUE(eqmom_source_detail::small_beta(order, mean, width, scratch, rule));
                // Use the represented mean and width, including for pairs whose
                // complementary shape is sensitive to mean rounding.
                check_gaussian(rule, order, 1., Real(mean) / width, (1 - Real(mean)) / width, 1);
            }
        }
    }
}

TEST(EqmomSmallGaussianOracle, GeneralizedLaguerreExactnessAcrossScales)
{
    constexpr std::array shapes{1e-8, 1e-4, .01, .1, .5, .9, 1., 1.01, 2., 4., 8., 16., 64., 256., 1e3, 1e4, 1e6};
    constexpr std::array scales{0x1p-400, 0x1p-100, 1e-6, 1e-2, 1., 1e2, 0x1p100, 0x1p400};
    SmallRule rule;
    GaussianScratch scratch;
    for (const auto order : {4u, 5u, 6u})
    {
        SCOPED_TRACE(order);
        for (const double shape : shapes)
        {
            SCOPED_TRACE(shape);
            for (const double scale : scales)
            {
                SCOPED_TRACE(scale);
                const double mean = shape * scale;
                ASSERT_TRUE(eqmom_source_detail::small_gamma(order, mean, scale, scratch, rule));
                check_gaussian(rule, order, infinity, Real(mean) / scale, 0, scale);
            }
        }
    }
}

TEST(EqmomSmallGaussianOracle, ExtensiveWeightsPreserveRepresentedStocks)
{
    constexpr unsigned order = 6;
    constexpr double subnormal_count = 0x1p-1050;
    GaussianScratch scratch;
    SmallRule rule;
    ASSERT_TRUE(eqmom_source_detail::small_beta(order, .5, .5, scratch, rule, subnormal_count));
    ASSERT_EQ(rule.size, order);
    std::array<Real, 2 * order> weight_roundoff{};
    const Real quantum = ldexp(Real(1), -1074);
    for (const auto& node : rule.active())
    {
        EXPECT_GT(node.local, 0.);
        EXPECT_LT(node.local, 1.);
        EXPECT_GT(node.weight, 0.);
        EXPECT_LT(node.weight, std::numeric_limits<double>::min());
        Real term = quantum / 2;
        for (auto& roundoff : weight_roundoff)
        {
            roundoff += term;
            term *= node.local;
        }
    }
    const auto actual = power_sums<2 * order>(rule.active());
    for (std::size_t k = 0; k < actual.size(); ++k)
    {
        SCOPED_TRACE(k);
        const Real expected = Real(subnormal_count) / (k + 1);
        // Propagate half a quantum per stored weight plus Gaussian roundoff.
        const Real limit = weight_roundoff[k] + 128 * epsilon * expected;
        const Real error = abs(actual[k] - expected);
        EXPECT_LE(error, limit);
    }

    constexpr double mean = 0x1p-1023, count = 0x1p100;
    ASSERT_TRUE(eqmom_source_detail::small_gamma(order, mean, 1., scratch, rule, count));
    check_gaussian(rule, order, infinity, mean, 0, 1, count);
}

Real beta_probability(const Real& a, const Real& b, const Real& lo, const Real& hi)
{
    if (hi <= a / (a + b))
        return boost::math::ibeta(a, b, hi) - boost::math::ibeta(a, b, lo);
    return boost::math::ibetac(a, b, lo) - boost::math::ibetac(a, b, hi);
}

Real gamma_probability(const Real& shape, const Real& lo, const Real& hi, bool unbounded)
{
    if (unbounded)
        return boost::math::gamma_q(shape, lo);
    if (hi <= shape)
        return boost::math::gamma_p(shape, hi) - boost::math::gamma_p(shape, lo);
    return boost::math::gamma_q(shape, lo) - boost::math::gamma_q(shape, hi);
}

Moments restricted_oracle(EqmomKernelKind kind, const EqmomPrimaryComponent& component, double lo, double hi)
{
    Moments answer{};
    const Real width = component.width, mean = component.local_mean, a = mean / width, b = (1 - mean) / width;
    Real multiplier = component.weight;
    for (std::size_t k = 0; k < answer.size(); ++k)
    {
        const Real shape = a + k;
        if (kind == beta)
        {
            answer[k] = multiplier * beta_probability(shape, b, lo, hi);
            multiplier *= shape / (a + b + k);
        }
        else
        {
            const bool unbounded = std::isinf(hi);
            answer[k] = multiplier *
                        gamma_probability(shape, Real(lo) / width, unbounded ? Real(0) : Real(hi) / width, unbounded);
            multiplier *= shape * width;
        }
    }
    return answer;
}

TEST(EqmomKernelPanelOracle, FractionalBetaTailBoundaryAndReflection)
{
    using Binary64 = boost::math::policies::policy<boost::math::policies::promote_double<false>>;
    // Dyadic endpoints and complementary means make reflection exact.
    // The three cuts put the count above, just below and well below the
    // recurrence guard. The last leading tail is still above 2^-850.
    for (const double shape : {39., 39.375, 39.99, 40., 40.5})
    {
        SCOPED_TRACE(shape);
        constexpr double width = 0x1p-11;
        const double mean = 1 - (1 - shape * width);
        const EqmomPrimaryComponent upper{1., mean, 0., width}, lower{1., 1 - mean, 0., width};
        const double a = mean / width, b = (1 - mean) / width;
        for (const double lo : {.265625, .26953125, .3046875})
        {
            SCOPED_TRACE(lo);
            const double tail = eqmom_restricted_moments(beta, upper, lo, 1.)[0];
            const double reflected = eqmom_restricted_moments(beta, lower, 0., 1. - lo)[0];
            const Real reference = beta_probability(Real(a), Real(b), Real(lo), 1);
            expect_relative(tail, reference, oracle_tolerance);
            expect_relative(reflected, reference, oracle_tolerance);
            if (reference >= ldexp(Real(1), -700) || a >= 40)
            {
                EXPECT_EQ(tail, boost::math::ibetac(a, b, lo, Binary64{}));
                EXPECT_EQ(reflected, boost::math::ibeta(b, a, 1. - lo, Binary64{}));
            }
            for (const double span : {0x1p-7, 0x1p-20})
            {
                SCOPED_TRACE(span);
                const double hi = lo + span;
                const auto check = [](const EqmomPrimaryComponent& donor, double l, double h)
                {
                    const auto expected = restricted_oracle(beta, donor, l, h);
                    const auto result = eqmom_restricted_moments(beta, donor, l, h);
                    for (std::size_t k = 0; k < result.size(); ++k)
                    {
                        SCOPED_TRACE(k);
                        expect_relative(result[k], expected[k], oracle_tolerance);
                    }
                };
                check(upper, lo, hi);
                check(lower, 1. - hi, 1. - lo);
            }
        }
    }
}

TEST(EqmomKernelPanelOracle, FractionalBetaTailKeepsTheSmallComplement)
{
    // The second case has 1-x == 1 in binary64 and a finite derivative
    // despite overflow in the direct derivative's intermediate product.
    for (const auto [p, q] : {std::pair{0x1p30, std::nextafter(39., 40.)}, {0x1p720, 39.375}})
    {
        SCOPED_TRACE(p);
        const double width = 1 / (p + q), x = 705 / p;
        const EqmomPrimaryComponent component{1., q * width, 0., width};
        ASSERT_EQ(component.local_mean / width, q);
        ASSERT_EQ((1 - component.local_mean) / width, p);
        const double result = eqmom_restricted_moments(beta, component, x, 1.)[0];
        const Real reference =
            p == 0x1p30 ? beta_probability(Real(q), Real(p), Real(x), 1) : boost::math::gamma_q(Real(q), Real(705));
        expect_relative(result, reference, oracle_tolerance);
    }
}

TEST(EqmomKernelPanelOracle, ExtensiveShiftedExponentialSurvivesUnderflowOfTheDensity)
{
    // The raw builder can carry the parent count through exp(-1000).
    // This does not authorize bypassing the source measure's omission policy.
    const EqmomPrimaryComponent component{1e250, 1., 0., 1.};
    const eqmom_source_detail::PanelRequest request{gamma, component, 1000., infinity, 0, false, false};
    SmallRule rule;
    GaussianScratch scratch;
    ASSERT_EQ(build_kernel_panel(request, choose_kernel_panel(request), scratch, rule),
        eqmom_source_detail::CandidateStatus::Built);
    ASSERT_EQ(rule.size, 4u);
    const auto actual = power_sums<8>(rule.active());
    Real boundary = Real(component.weight) * exp(Real(-1000));
    Real exact = boundary;
    for (std::size_t k = 0; k < actual.size(); ++k)
    {
        expect_relative(actual[k], exact, oracle_tolerance);
        boundary *= 1000;
        exact = boundary + (k + 1) * exact;
    }
}

TEST(EqmomKernelPanelOracle, IncompleteIntegralsAgreeWithClosedForms)
{
    constexpr EqmomPrimaryComponent uniform{1., .5, 0., .5}, exponential{1., 1., 0., 1.};
    const auto beta_moments = restricted_oracle(beta, uniform, .75, 1.);
    constexpr double lower = 700., upper = 700.125;
    const auto gamma_moments = restricted_oracle(gamma, exponential, lower, upper);
    Real left = exp(-Real(lower)), right = exp(-Real(upper));
    Real left_integral = left, right_integral = right;
    for (std::size_t k = 0; k < beta_moments.size(); ++k)
    {
        SCOPED_TRACE(k);
        const Real uniform_integral = (1 - pow(Real(.75), k + 1)) / (k + 1);
        expect_relative(beta_moments[k], uniform_integral, 1e-90);
        expect_relative(gamma_moments[k], left_integral - right_integral, 1e-90);
        // Integrate x^(k+1) exp(-x) by parts at each endpoint.
        left *= lower;
        right *= upper;
        left_integral = left + (k + 1) * left_integral;
        right_integral = right + (k + 1) * right_integral;
    }
}

EqmomPopulationSchema source_schema(EqmomKernelKind kernel, EqmomCoordinateKind coordinate, double lower, double upper)
{
    struct GasRole
    {
        enum class Role
        {
            DispersedGas
        } role = Role::DispersedGas;
        std::string_view identity = "bubbles";
    };
    const auto catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{7, "H2", .002, {{"H", 2}}, {SpeciesPhase::Dispersed}}});
    const bool native = coordinate == cubic && kernel == beta;
    return {catalog, catalog->fingerprint(), "bubbles", GasRole{}, 1., {{7, 1.}},
        {{lower, upper, kernel, native ? 1u : 2u, 6, 0, coordinate}},
        lower == 0 ? EqmomLowerBoundaryPolicy::OpenZero : EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum,
        std::isinf(upper) ? EqmomUpperBoundaryPolicy::Unbounded : EqmomUpperBoundaryPolicy::FiniteOutletRequired,
        {.inversion = EqmomInversionVersion::StrictCentered,
            .packing = native ? EqmomPackingVersion::NativeCubicBeta1 : EqmomPackingVersion::CompactShape}};
}

// Construct the physical polynomial from the input masses in multiprecision.
std::array<Real, 4> mass_coefficients(const EqmomSegmentSpec& spec, double mass_scale)
{
    const Real lower = spec.lower_mass_kg;
    const Real scale = spec.kernel == beta ? Real(spec.upper_mass_kg) - lower : Real(mass_scale);
    if (spec.coordinate == physical)
        return {lower, scale, 0, 0};
    const Real root = cbrt(lower);
    const Real width = spec.kernel == beta ? cbrt(Real(spec.upper_mass_kg)) - root : cbrt(scale);
    return {lower, 3 * root * root * width, 3 * root * width * width, width * width * width};
}

Real contract(const std::array<Real, 4>& mass, const Moments& moments)
{
    return mass[0] * moments[0] + mass[1] * moments[1] + mass[2] * moments[2] + mass[3] * moments[3];
}

void check_restricted_nodes(const EqmomPopulationSchema& schema, const EqmomPrimaryComponent& component, double lo,
    double hi, std::span<const MeasureNode> nodes)
{
    ASSERT_FALSE(nodes.empty());
    const auto& spec = schema.segments().front();
    const EqmomSegmentCoordinate coordinate{schema, 0};
    const auto expected = restricted_oracle(spec.kernel, component, lo, hi);
    const auto authority = eqmom_restricted_moments(spec.kernel, component, lo, hi);
    const auto mass = mass_coefficients(spec, schema.mass_scale_kg());
    const Real curvature = mass[2] + mass[3];
    const auto actual = power_sums<5>(nodes);
    Real kg = 0, native_curvature = 0;
    for (const auto& node : nodes)
    {
        ASSERT_GT(node.local, lo);
        ASSERT_LT(node.local, hi);
        ASSERT_GT(node.weight, 0.);
        ASSERT_TRUE(std::isfinite(node.weight));
        ASSERT_GT(node.mass_kg, spec.lower_mass_kg);
        ASSERT_LT(node.mass_kg, spec.upper_mass_kg);
        const Real x = node.local;
        const Real mapped_kg = mass[0] + x * (mass[1] + x * (mass[2] + x * mass[3]));
        expect_relative(node.mass_kg, mapped_kg, stock_tolerance);
        kg += Real(node.weight) * node.mass_kg;
        if (spec.cubic_beta1())
            native_curvature += coordinate.native_packet(node.local, node.weight)[2];
    }

    Moments authority_real{};
    for (std::size_t k = 0; k < expected.size(); ++k)
    {
        SCOPED_TRACE(k);
        expect_relative(authority[k], expected[k], oracle_tolerance);
        expect_relative(actual[k], authority[k], k == 0 ? stock_tolerance + epsilon : raw_tolerance);
        expect_relative(actual[k], expected[k], k == 0 ? oracle_tolerance + stock_tolerance : raw_tolerance);
        authority_real[k] = authority[k];
    }
    expect_relative(kg, contract(mass, authority_real), stock_tolerance + epsilon);
    expect_relative(kg, contract(mass, expected), oracle_tolerance + stock_tolerance);

    if (spec.cubic_beta1())
    {
        const Real expected_curvature = (mass[2] * expected[2] + mass[3] * expected[3]) / curvature;
        expect_relative(native_curvature, expected_curvature, raw_tolerance);
        expect_relative(mass[0] * actual[0] + mass[1] * actual[1] + curvature * native_curvature, kg, stock_tolerance);
    }
}

EqmomPrimaryComponent beta_component(double a, double b, double count = 1.)
{
    return {count, a / (a + b), 0., 1 / (a + b)};
}

struct Restriction
{
    const char* name;
    EqmomPrimaryComponent component;
    double lo, hi;
};

void check_restrictions(const EqmomPopulationSchema& schema, std::span<const Restriction> cases)
{
    const EqmomSegmentCoordinate coordinate{schema, 0};
    const auto kernel = schema.segments().front().kernel;
    for (const auto& [name, component, lo, hi] : cases)
    {
        SCOPED_TRACE(name);
        SCOPED_TRACE(::testing::Message() << std::hexfloat << '[' << lo << ", " << hi << ']');
        std::vector<MeasureNode> nodes;
        ASSERT_NO_THROW(nodes = eqmom_source_detail::positive_rule(
                            kernel, component, lo, hi, coordinate, 0, false, PositiveRulePolicy::KernelAdapted));
        check_restricted_nodes(schema, component, lo, hi, nodes);
    }
}

TEST(EqmomKernelPanelOracle, BetaRestrictionsOnPhysicalAndCubicCoordinates)
{
    const auto uniform = beta_component(1., 1., 1e-100);
    const auto physical_schema = source_schema(beta, physical, 0., 1.);
    check_restrictions(physical_schema, std::array{Restriction{"uniform full support", uniform, 0., 1.},
                                            Restriction{"very small count", beta_component(1., 1., 1e-305), 0., 1.}});
    for (const double cut : {std::nextafter(.75, 0.), .75, std::nextafter(.75, 1.)})
        check_restrictions(physical_schema,
            std::array{Restriction{"left of cut", uniform, 0., cut}, Restriction{"right of cut", uniform, cut, 1.}});

    const auto zero_origin = source_schema(beta, cubic, 0., 1.);
    check_restrictions(
        zero_origin, std::array{Restriction{"singular at both ends", beta_component(.5, .5), 0., 1.},
                         Restriction{"singular left endpoint", beta_component(.25, 4., 1e-225), 0., .125},
                         Restriction{"singular right endpoint", beta_component(4., .25, 1e10), .875, 1.},
                         Restriction{"short interval near zero", uniform, 0., 0x1p-40},
                         Restriction{"short interval near one", uniform, 1. - 0x1p-40, 1.}});

    const auto shifted = source_schema(beta, cubic, 1., 8.);
    const auto narrow = beta_component(1e4, 1e4, 1e100);
    const double deviation = .5 / std::sqrt(20001.);
    check_restrictions(
        shifted, std::array{Restriction{"shifted cubic full support", beta_component(3., 5., 1e250), 0., 1.},
                     Restriction{"million-shape peak and both tails", beta_component(1e6, 1e6), .1, .9},
                     Restriction{"smooth interior", beta_component(3., 5.), .39, .41},
                     Restriction{"interior requires higher order", beta_component(8., 8.), .4, .6},
                     Restriction{"narrow peak window", narrow, .5 - 4 * deviation, .5 + 4 * deviation},
                     Restriction{"short interval at narrow mode", narrow, .5 - .01 * deviation, .5 + .01 * deviation},
                     Restriction{"deep Beta tail", beta_component(100., 2., 1e100), .001, .00105}});
}

TEST(EqmomKernelPanelOracle, GammaRestrictionsOnPhysicalAndShiftedCubicCoordinates)
{
    const EqmomPrimaryComponent moderate{3., .5, 0., .125};
    check_restrictions(source_schema(gamma, physical, 1., infinity),
        std::array{Restriction{"Gamma full support", moderate, 0., infinity},
            Restriction{"unbounded cut before mode", moderate, .25, infinity},
            Restriction{"unbounded cut at mode", moderate, .375, infinity},
            Restriction{"unbounded cut beyond mode", moderate, 1., infinity}});

    const EqmomPrimaryComponent exponential{1., 1., 0., 1.}, singular{1., .125, 0., .25};
    const EqmomPrimaryComponent narrow{1e100, 10., 0., 1e-3};
    check_restrictions(source_schema(gamma, cubic, 8., infinity),
        std::array{Restriction{"shifted cubic full support", moderate, 0., infinity},
            Restriction{"singular finite endpoint", singular, 0., .025},
            Restriction{"interior near the origin", singular, .003, .007},
            Restriction{"exponential unbounded tail", exponential, 3., infinity},
            Restriction{"short interior", exponential, 1., 1.02},
            Restriction{"narrow peak far from lower bound", narrow, 2., 12.},
            Restriction{"represented far exponential tail", exponential, 700., 700.125}});
}

TEST(EqmomKernelPanelOracle, RoutedShouldersAndSplitAgreeWithIndependentBetaIntegrals)
{
    using namespace eqmom_source_detail;
    const auto schema = source_schema(beta, cubic, 2.0859589031446275e-18, 3.9345219113900975e-16);
    const EqmomSegmentCoordinate coordinate(schema, 0);
    const std::array cases{Restriction{"left", beta_component(1000, 1000), .4, .402},
        Restriction{"right", beta_component(1000, 1000), .598, .6},
        Restriction{"steep", {665.89700000145115, .051884573166901475, 0., .0073035358185638199}, .40144955721797815,
            .74632025047106132},
        Restriction{"split", {665.89700000145115, .051884573166901475, 0., .0073035358185638199}, .022466638114204053,
            .044933276228408106},
        Restriction{"matching", {29082496710.468906, .054675510398074945, 0., .025643335443321515}, .025702189439050581,
            .051404378878101162}};
    for (const auto& test : cases)
    {
        SCOPED_TRACE(test.name);
        const PanelRequest r{beta, test.component, test.lo, test.hi, 0, false, false};
        PanelStatistics stats;
        const auto nodes = routed_positive_rule(r, coordinate, &stats);
        const auto legacy = positive_rule(beta, test.component, test.lo, test.hi, coordinate);
        EXPECT_EQ(stats.fallbacks, 0u);
        EXPECT_GT(stats.orders[8] + stats.orders[10], 0u);
        check_restricted_nodes(schema, test.component, test.lo, test.hi, nodes);
        check_restricted_nodes(schema, test.component, test.lo, test.hi, legacy);
    }
}

TEST(EqmomKernelPanelOracle, StaticShouldersReproduceFiniteBetaIntegrals)
{
    using namespace eqmom_source_detail;
    const auto schema = source_schema(beta, cubic, 2.0859589031446275e-18, 3.9345219113900975e-16);
    const EqmomSegmentCoordinate coordinate(schema, 0);
    const EqmomPrimaryComponent donor{29082496710.468906, .054675510398074945, 0., .025643335443321515};
    const auto check = [&](const Restriction& test, unsigned order, PanelMethod method)
    {
        SCOPED_TRACE(test.name);
        const PanelRequest r{beta, test.component, test.lo, test.hi, 0, false, false};
        const auto proposal = static_beta_panel(r);
        EXPECT_EQ(proposal.order, order);
        EXPECT_EQ(proposal.method, method);
        PanelStatistics stats;
        const auto nodes = routed_positive_rule(r, coordinate, &stats);
        EXPECT_EQ(stats.fallbacks, 0u);
        EXPECT_EQ(stats.orders[order], 1u);
        EXPECT_EQ(nodes.size(), order);
        check_restricted_nodes(schema, test.component, test.lo, test.hi, nodes);
        check_restricted_nodes(schema, test.component, test.lo, test.hi,
            positive_rule(beta, test.component, test.lo, test.hi, coordinate));
    };
    check({"GL10", donor, .62919941235276422, .68959970617638211}, 10, PanelMethod::Legendre);
    check({"GL12 split", {59705660651.110794, .12107397308740282, 0., .049834018978120086}, .38743974542118592,
              .71890383545153447},
        12, PanelMethod::Legendre);
    check({"Laguerre8", {1.3943542065652171e-53, .0013182033309520743, 0., .00042303888937543336}, .024860372442746588,
              .049720744885493176},
        8, PanelMethod::BetaLaguerre);
    check({"Laguerre10 right", {665.89700000000005, .04, 0., .0099999999999999985}, .39959566650246836,
              .74261246904004174},
        10, PanelMethod::BetaLaguerre);
    check({"Laguerre10 attached", {1., .13043478260869565, 0., .0017391304347826088}, 0., .030917013167172838}, 10,
        PanelMethod::BetaLaguerre);
}

// Rejected proposals stay test-only. On this curved Beta shoulder the
// transformed density is finite, but a low-order rule misses the far end.
TEST(EqmomKernelPanelOracle, ExponentialAndAsymmetricSplitMissTheRawGate)
{
    using namespace eqmom_source_detail;
    for (bool reflect : {false, true})
    {
        const auto c = reflect ? beta_component(500, 10) : beta_component(10, 500);
        const double lo = reflect ? 1 - .09424802444619354 : .042863654188643442;
        const double hi = reflect ? 1 - .042863654188643442 : .09424802444619354;
        const double h = hi - lo, e = reflect ? hi : lo, a = c.local_mean / c.width, b = (1 - c.local_mean) / c.width;
        const double v = h * std::abs((a - 1) / e - (b - 1) / (1 - e)),
                     q = .5 * h * h * ((a - 1) / (e * e) + (b - 1) / ((1 - e) * (1 - e)));
        ASSERT_GT(v, 12.);
        ASSERT_LT(v, 36.);
        const auto target = restricted_oracle(beta, c, lo, hi);
        for (unsigned order : {8u, 10u, 0u})
        {
            Real count = 0;
            const auto piece = [&](unsigned n, double start, double width)
            {
                SmallRule rule;
                ASSERT_TRUE(small_legendre(n, rule));
                for (auto point : rule.active())
                {
                    const double u =
                        order ? -std::log1p(point.local * std::expm1(-v)) / v : std::fma(width, point.local, start);
                    const double jac =
                        order ? -std::expm1(-v) / (v * std::fma(point.local, std::expm1(-v), 1.)) : width;
                    const double x = std::fma(reflect ? -h : h, u, e);
                    ASSERT_GT(x, lo);
                    ASSERT_LT(x, hi);
                    const double weight = point.weight * h * jac * density(beta, c, x);
                    ASSERT_GT(weight, 0.);
                    ASSERT_TRUE(std::isfinite(weight));
                    count += weight;
                }
            };
            if (order)
                piece(order, 0., 1.);
            else
            {
                const double cut = std::min(.5, 4 / (v + std::sqrt(2 * q)));
                piece(8, 0., cut);
                piece(6, cut, 1 - cut);
            }
            EXPECT_GT(abs(count / target[0] - 1), raw_tolerance);
        }
    }
}

TEST(EqmomKernelPanelOracle, WheelerMatchesIndependentShiftedBetaThroughDegreeEleven)
{
    using namespace eqmom_source_detail;
    const auto schema = eqmom_test::native_overlap_schema();
    // Captured panel geometries include an outside mode and a right clip.
    constexpr std::array cases{
        eqmom_test::KernelPanelCase{"decay", beta, {29082496710.468906, .054675510398074945, 0., .025643335443321515},
            .054783331193679369, .37115557117380793, 0},
        eqmom_test::KernelPanelCase{"attached", beta,
            {1.4511154369092572e-9, .005027666667610894, 0., .0015191203092192371}, 0., .022466638085895475, 1},
        eqmom_test::KernelPanelCase{"inside", beta, {666.0423244823465, .062417582849183445, 0., .005736104741758369},
            .056578863964895004, .4030660515489155, 1},
        eqmom_test::KernelPanelCase{
            "right clip", beta, {10000., .25, 0., .004000000000000009}, .0503311216022216, .40009808120939533, 2}};
    for (const auto& test : cases)
    {
        SCOPED_TRACE(test.name);
        const auto& c = test.component;
        const EqmomSegmentCoordinate coordinate(schema, test.segment);
        const PanelRequest request{beta, c, test.lo, test.hi, 0, false, false};
        const auto targets = eqmom_restricted_moments(beta, c, test.lo, test.hi);
        const Real mean = c.local_mean, width = c.width, a = mean / width, b = (1 - mean) / width;
        std::array<Real, 12> expected{};
        Real multiplier = c.weight;
        for (unsigned k = 0; k < 12; ++k)
        {
            expected[k] = multiplier * beta_probability(a + k, b, test.lo, test.hi);
            multiplier *= (a + k) / (a + b + k);
        }
        for (auto mode : {WheelerMode::All4, WheelerMode::All6})
        {
            WheelerTrial trial{mode, test.segment};
            SmallRule raw;
            ASSERT_TRUE(build_peak_wheeler(request, trial.order(), targets, raw));
            const auto powers = power_sums<12>(raw.active(), 2 * trial.order());
            for (unsigned k = 0; k < 2 * trial.order(); ++k)
                expect_relative(powers[k], expected[k], oracle_tolerance);
            PanelStatistics stats;
            const auto nodes = routed_positive_rule(request, coordinate, &stats, nullptr, &trial);
            ASSERT_TRUE(trial.speculative);
            ASSERT_EQ(nodes.size(), trial.order());
            EXPECT_EQ(stats.wheeler_attempts, 1u);
            EXPECT_EQ(stats.wheeler_certified, 1u);
            EXPECT_LE(stats.density_evaluations, 2u);
            const auto actual = power_sums<5>(nodes);
            Real kg = 0;
            for (auto node : nodes)
            {
                EXPECT_GT(node.local, test.lo);
                EXPECT_LT(node.local, test.hi);
                EXPECT_GT(node.weight, 0.);
                EXPECT_TRUE(std::isnormal(node.weight));
                EXPECT_EQ(node.mass_kg, coordinate.local_to_physical_mass_kg(node.local));
                kg += Real(node.weight) * node.mass_kg;
            }
            for (unsigned k = 0; k < 5; ++k)
                expect_relative(actual[k], expected[k], oracle_tolerance);
            expect_relative(kg, coordinate.segment_mass_kg(targets), stock_tolerance + epsilon);
        }
    }
}

TEST(EqmomKernelPanelOracle, CapturedDonorsMatchIndependentComplementaryBetaIntegrals)
{
    for (const auto& test : eqmom_test::captured)
    {
        SCOPED_TRACE(test.name);
        const auto schema = test.segment == 0
                                ? source_schema(beta, cubic, 1.8667888253607224e-22, 4.7804686164174462e-18)
                                : source_schema(beta, cubic, 2.0859589031446275e-18, 3.9345219113900975e-16);
        check_restrictions(schema, std::array{Restriction{test.name, test.component, test.lo, test.hi}});
    }
}

TEST(EqmomKernelPanelOracle, MappedZeroEndpointPowers)
{
    const auto schema = source_schema(beta, cubic, 0., 1.);
    const EqmomSegmentCoordinate coordinate{schema, 0};
    constexpr double length = .25;
    for (const bool upper : {false, true})
    {
        SCOPED_TRACE(upper);
        // Shape 1/3 at the mapped endpoint and one at the opposite endpoint.
        const EqmomPrimaryComponent component{1., upper ? .75 : .25, 0., .75};
        const double lo = upper ? 1 - length : 0., hi = upper ? 1. : length;
        eqmom_source_detail::PanelStatistics stats;
        const auto nodes = eqmom_source_detail::mapped_zero_positive_rule(
            beta, component, lo, hi, coordinate, !upper, upper, PositiveRulePolicy::KernelAdapted, &stats);
        EXPECT_EQ(stats.fallbacks, 0u);
        check_restricted_nodes(schema, component, lo, hi, nodes);

        Moments image{};
        for (const auto& node : nodes)
        {
            const Real distance = upper ? 1 - Real(node.local) : Real(node.local);
            const Real mapped = cbrt(distance);
            Real term = node.weight;
            for (auto& sum : image)
            {
                sum += term;
                term *= mapped;
            }
        }
        // Integrate distance^(k/3) against the exact one-sided power density.
        const Real shape = Real(1) / 3;
        for (std::size_t k = 0; k < image.size(); ++k)
        {
            SCOPED_TRACE(k);
            const Real power = shape + Real(k) / 3;
            const Real expected = shape * pow(Real(length), power) / power;
            expect_relative(image[k], expected, raw_tolerance);
        }
    }
}
} // namespace
} // namespace SimpleFluid::Reacting
