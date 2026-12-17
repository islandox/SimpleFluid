/** @file EqmomKernelFilmTests.cc
 * @brief Manufactured physical oracles for continuous film with both routed quadrature policies.
 */
#include "MoM/details/EqmomPopulationEventWork.hh"

#include <boost/math/quadrature/tanh_sinh.hpp>
#include <boost/math/special_functions/beta.hpp>
#include <boost/multiprecision/cpp_dec_float.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace
{
using eqmom_source_detail::PositiveRulePolicy;
using Real = boost::multiprecision::number<boost::multiprecision::cpp_dec_float<50>, boost::multiprecision::et_off>;

constexpr std::array policies{PositiveRulePolicy::Legacy, PositiveRulePolicy::KernelAdapted};
constexpr double target_dissolved = 4.;
constexpr double overlap_begin_root = .75;
constexpr double receiver_end_root = 2.;
constexpr double overlap_begin_kg = .421875;
constexpr double accuracy = 2e-9;

struct FilmGas
{
    enum class Role
    {
        DispersedGas
    } role = Role::DispersedGas;
    std::string_view identity = "bubbles";
};

EqmomPopulationSchema film_schema()
{
    using Phase = SpeciesPhase;
    const auto catalog = std::make_shared<const SpeciesCatalog>(std::vector<SpeciesDefinition>{
        {7, "A", 1., {{"A", 1}}, {Phase::Dissolved, Phase::Dispersed, Phase::Resolved}}});
    constexpr auto beta = EqmomKernelKind::Beta;
    constexpr auto cubic = EqmomCoordinateKind::CubeRootPhysicalMass;
    return {catalog, catalog->fingerprint(), "bubbles", FilmGas{}, 1., {{7, 1.}},
        {{0., 1., beta, 1, 6, 0, cubic}, {overlap_begin_kg, 8., beta, 1, 6, 1, cubic}},
        EqmomLowerBoundaryPolicy::OpenZero, EqmomUpperBoundaryPolicy::FiniteOutletRequired,
        {.inversion = EqmomInversionVersion::StrictCentered, .packing = EqmomPackingVersion::NativeCubicBeta1}};
}

template<class T> T cube(T x)
{
    return x * x * x;
}

template<class T> struct FilmParameters
{
    T coefficient, area, equilibrium;
};

struct BetaDensity
{
    unsigned alpha = 2, beta = 2;

    Real raw(unsigned k) const
    {
        Real moment = 1;
        for (unsigned i = 0; i < k; ++i)
            moment *= Real(alpha + i) / (alpha + beta + i);
        return moment;
    }
};

struct Predecessor
{
    CellSpeciesState species;
    EqmomPopulationState population;
};

// The zero-origin donor stores [N, E[x], E[x^3]]. A positive-origin receiver
// stores [N, E[y], E[(3 b y^2 + d y^3)/(3 b+d)]], with root origin b and width d.
template<class T> T receiver_curvature(T y)
{
    constexpr double b = overlap_begin_root, d = receiver_end_root - b;
    return y * y * (3 * b + d * y) / (3 * b + d);
}

Real stationary_kg()
{
    constexpr double b = overlap_begin_root, d = receiver_end_root - b;
    const BetaDensity density;
    return b * b * b + 3 * b * b * d * density.raw(1) + 3 * b * d * d * density.raw(2) + d * d * d * density.raw(3);
}

Real stationary_curvature()
{
    constexpr double b = overlap_begin_root, d = receiver_end_root - b;
    const BetaDensity density;
    return (3 * b * density.raw(2) + d * density.raw(3)) / (3 * b + d);
}

Predecessor make_predecessor(
    const EqmomPopulationSchema& schema, BetaDensity density, double dissolved, bool stationary)
{
    EqmomExpandedMoments moments{
        {1., density.raw(1).convert_to<double>(), density.raw(3).convert_to<double>(), 0., 0., 0.}};
    if (stationary)
    {
        auto receiver = moments.segment(schema, 1);
        receiver[0] = 1.;
        receiver[1] = .5;
        receiver[2] = stationary_curvature().convert_to<double>();
    }
    CellSpeciesState species(schema.catalog());
    const double gas = (density.raw(3) + (stationary ? stationary_kg() : Real(0))).convert_to<double>();
    species.dispersedPopulations = {{schema.population(), {gas}}};
    species.set_amount(schema.catalog(), 7, SpeciesPhase::Dissolved, dissolved);
    const double number = stationary ? 2. : 1.;
    auto shape = eqmom_pack_moments(schema, number, species.dispersedPopulations.front().amounts, moments);
    return {std::move(species), {number, std::move(shape)}};
}

// Find the physical integration breaks against the prescribed dissolved root, independently of the production
// probes. The mesh brackets the known simple roots of these manufactured maps, including both sides of the parabola.
std::vector<Real> reference_cuts(const std::function<Real(const Real&)>& image)
{
    std::vector<Real> cuts{0, overlap_begin_root, 1};
    const auto locate = [&](const auto& residual)
    {
        constexpr unsigned search_intervals = 64;
        Real left = 0, left_value = residual(left);
        for (unsigned i = 1; i <= search_intervals; ++i)
        {
            const Real right = Real(i) / search_intervals, right_value = residual(right);
            if (right_value == 0)
                cuts.push_back(right);
            if ((left_value < 0 && right_value > 0) || (left_value > 0 && right_value < 0))
            {
                Real lo = left, hi = right;
                for (unsigned digit = 0; digit < 128; ++digit)
                {
                    const Real mid = (lo + hi) / 2;
                    const Real value = residual(mid);
                    if (value == 0)
                    {
                        lo = hi = mid;
                        break;
                    }
                    if ((value < 0) == (left_value < 0))
                        lo = mid;
                    else
                        hi = mid;
                }
                cuts.push_back((lo + hi) / 2);
            }
            left = right;
            left_value = right_value;
        }
    };
    for (double edge : {0., overlap_begin_kg, 1.})
        locate([&](const Real& x) -> Real { return image(x) - edge; });
    locate([&](const Real& x) -> Real { return image(x) - cube(x); });
    std::ranges::sort(cuts);
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    return cuts;
}

// For the forward branch, integrate the Hermite crossing density over the traversed part of the band and
// divide by its integral over the remaining band. Boole's rule is exact through degree five, which also
// covers the conditional crossing kg after multiplying the quadratic density by physical root cubed.
Real forward_branch(const Real& before_root, const Real& after_root, bool mass_weighted = false)
{
    constexpr double width = 1. - overlap_begin_root;
    const Real start = std::max(Real(0), (before_root - overlap_begin_root) / width);
    const Real finish = std::min(Real(1), (after_root - overlap_begin_root) / width);
    if (finish <= start)
        return 0;
    if (!mass_weighted && finish == 1)
        return 1;
    constexpr std::array weights{7, 32, 12, 32, 7};
    Real integral = 0;
    for (std::size_t j = 0; j < weights.size(); ++j)
    {
        const Real q = start + (finish - start) * j / 4;
        const Real kg = cube(Real(overlap_begin_root + width * q));
        integral += weights[j] * q * (1 - q) * (mass_weighted ? kg : Real(1));
    }
    const Real remaining = (1 - start) * (1 - start) * (1 + 2 * start) / 6;
    return (finish - start) * integral / (90 * remaining);
}

struct FilmReference
{
    std::array<std::array<Real, 3>, 2> moments{};
    std::array<Real, 2> squared_mass{};
    std::array<Real, 3> exchange{};
    Real forward_count{}, forward_kg{}, gas{}, dissolved_before{}, exit_count{};
};

FilmReference reference_solution(
    const std::function<FilmParameters<Real>(Real)>& law, BetaDensity density, bool stationary)
{
    const auto image = [&](const Real& x) -> Real
    {
        const auto p = law(x);
        return cube(x) + p.coefficient * p.area * (target_dissolved - p.equilibrium);
    };
    const auto cuts = reference_cuts(image);
    const Real normalizer = 1 / boost::math::beta(Real(density.alpha), Real(density.beta));
    const boost::math::quadrature::tanh_sinh<Real> integrate;
    const auto integral = [&](const std::function<Real(const Real&)>& integrand)
    {
        const auto weighted = [&](const Real& x) -> Real
        { return normalizer * pow(x, density.alpha - 1) * pow(1 - x, density.beta - 1) * integrand(x); };
        const Real tolerance("1e-23");
        Real total = 0;
        for (std::size_t i = 1; i < cuts.size(); ++i)
        {
            Real error, norm;
            total += integrate.integrate(weighted, cuts[i - 1], cuts[i], tolerance, &error, &norm);
            EXPECT_LE(error, tolerance * norm);
        }
        return total;
    };

    FilmReference expected;
    expected.gas = integral([&](const Real& x) { return std::max(Real(0), image(x)); });
    expected.forward_count =
        integral([&](const Real& x) { return forward_branch(x, cbrt(std::max(Real(0), image(x)))); });
    expected.forward_kg =
        integral([&](const Real& x) { return forward_branch(x, cbrt(std::max(Real(0), image(x))), true); });
    expected.exit_count = integral([&](const Real& x) { return Real(image(x) <= 0); });
    expected.exchange[0] = integral([&](const Real& x) { return std::max(Real(0), image(x) - cube(x)); });
    expected.exchange[1] =
        integral([&](const Real& x) { return image(x) > 0 ? std::min(Real(0), image(x) - cube(x)) : Real(0); });
    expected.exchange[2] = integral([&](const Real& x) { return image(x) <= 0 ? -cube(x) : Real(0); });
    for (std::size_t r = 0; r < expected.moments.size(); ++r)
    {
        const auto routed = [&](const Real& x, const auto& integrand) -> Real
        {
            const Real kg = image(x);
            if (kg <= 0)
                return 0;
            const Real root = cbrt(kg);
            const Real transfer = forward_branch(x, root);
            const Real y = r == 0 ? root : (root - overlap_begin_root) / (receiver_end_root - overlap_begin_root);
            return (r == 0 ? 1 - transfer : transfer) * integrand(y, kg);
        };
        expected.moments[r][0] =
            integral([&](const Real& x) { return routed(x, [](const Real&, const Real&) { return Real(1); }); });
        expected.moments[r][1] =
            integral([&](const Real& x) { return routed(x, [](const Real& y, const Real&) { return y; }); });
        expected.moments[r][2] = integral([&](const Real& x)
            { return routed(x, [r](const Real& y, const Real& kg) { return r == 0 ? kg : receiver_curvature(y); }); });
        expected.squared_mass[r] =
            integral([&](const Real& x) { return routed(x, [](const Real&, const Real& kg) { return kg * kg; }); });
    }
    // Invert the total mass balance to manufacture the initial dissolved stock for this prescribed root.
    expected.dissolved_before = target_dissolved + expected.gas - density.raw(3);
    if (stationary)
    {
        expected.moments[1][0] += 1;
        expected.moments[1][1] += .5;
        expected.moments[1][2] += stationary_curvature();
        expected.gas += stationary_kg();
    }
    return expected;
}

template<class Law> EqmomEventBatch make_batch(const EqmomPopulationSchema& schema, const Law& law)
{
    EqmomEventBatch batch;
    batch.family_fingerprint = schema.fingerprint();
    batch.duration_s = 1.;
    batch.lower_outlet = EqmomPhaseExchange::Dissolved;
    batch.film = EqmomImplicitFilm{7, 1., [law](const EqmomSecondaryPoint& point, std::uint32_t)
        {
            if (point.segment_index == 1)
                return EqmomFilmValues{0., 1., 0.};
            const auto p = law(point.local_coordinate);
            return EqmomFilmValues{p.coefficient, p.area, p.equilibrium};
        }};
    return batch;
}

void check_value(const Real& actual, const Real& expected, double tolerance = accuracy)
{
    if (expected == 0)
        EXPECT_EQ(actual, 0);
    else
        EXPECT_LE(abs((actual - expected) / expected), tolerance) << "actual " << actual << ", expected " << expected;
}

void check_result(const EqmomPopulationSchema& schema, const EqmomPopulationAdvance& result,
    const FilmReference& expected, BetaDensity density, bool stationary)
{
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    ASSERT_EQ(result.replay.size(), 1u);
    const auto& step = *result.replay.front();
    ASSERT_TRUE(step.dissolved_film && step.dissolved_film->includes_lower_outlet);
    ASSERT_TRUE(step.dissolved_film->grouped_material);
    ASSERT_EQ(step.crossings.size(), 1u);
    const auto& join = step.crossings.front();
    ASSERT_EQ(join.left_incidence.size(), 1u);
    ASSERT_EQ(join.right_incidence.size(), 1u);
    check_value(join.forward_count, expected.forward_count);
    check_value(join.left_incidence.front(), expected.forward_kg);
    EXPECT_EQ(join.backward_count, 0.);
    EXPECT_EQ(join.right_incidence.front(), 0.);
    for (std::size_t i = 0; i < expected.exchange.size(); ++i)
    {
        SCOPED_TRACE(i);
        const auto& group = (*step.dissolved_film->grouped_material)[i];
        check_value(group.family_moles, expected.exchange[i]);
        check_value(ldexp(Real(group.signed_kg_mantissa[0]) + group.signed_kg_mantissa[1], group.kg_exponent),
            expected.exchange[i]);
    }

    std::array<Real, 2> squared_mass{};
    std::array<Real, 5> donor_orders{};
    Real exits = 0;
    for (const auto& node : step.allocations)
    {
        if (node.kind == EqmomAllocationKind::Film)
        {
            ASSERT_EQ(node.donor_segment, 0u);
            const Real x = cbrt(Real(node.donor_mass_kg));
            Real order = node.count;
            for (Real& sum : donor_orders)
            {
                sum += order;
                order *= x;
            }
        }
        if (node.kind == EqmomAllocationKind::FilmDestination)
        {
            ASSERT_TRUE(node.second_donor_segment);
            const Real kg = node.product_mass_kg;
            squared_mass.at(*node.second_donor_segment) += node.count * kg * kg;
        }
        if (node.kind == EqmomAllocationKind::LowerOutlet)
            exits += node.count;
    }
    for (unsigned k = 0; k < donor_orders.size(); ++k)
    {
        SCOPED_TRACE(k);
        check_value(donor_orders[k], density.raw(k), eqmom_event_detail::roundoff);
    }
    for (std::size_t r = 0; r < expected.moments.size(); ++r)
    {
        SCOPED_TRACE(r);
        const auto actual = result.endpoint->moments.segment(schema, r);
        for (std::size_t k = 0; k < actual.size(); ++k)
        {
            SCOPED_TRACE(k);
            check_value(actual[k], expected.moments[r][k]);
        }
        check_value(squared_mass[r], expected.squared_mass[r]);
    }
    if (stationary)
        EXPECT_TRUE(std::ranges::equal(
            result.endpoint->moments.segment(schema, 1), step.predecessor_moments.segment(schema, 1)));
    const auto& species = result.endpoint->species;
    const double dissolved = species.amount(schema.catalog(), 7, SpeciesPhase::Dissolved);
    const double gas = species.amount(schema.catalog(), 7, SpeciesPhase::Dispersed, schema.population());
    check_value(exits, expected.exit_count);
    check_value(result.endpoint->population.number, (stationary ? 2 : 1) - expected.exit_count);
    check_value(gas, expected.gas);
    constexpr double roundoff = 64 * std::numeric_limits<double>::epsilon();
    EXPECT_LE(std::abs(dissolved / target_dissolved - 1), eqmom_event_detail::roundoff);
    EXPECT_LE(abs((Real(dissolved) + gas) / (target_dissolved + expected.gas) - 1), roundoff);
}

void check_film(const auto& law, BetaDensity density = {}, bool stationary = false, bool deep_tail = false)
{
    const auto schema = film_schema();
    const FilmReference expected = reference_solution(law, density, stationary);
    const auto initial = make_predecessor(schema, density, expected.dissolved_before.convert_to<double>(), stationary);
    const auto batch = make_batch(schema, law);
    if (deep_tail)
    {
        ASSERT_GT(expected.forward_count, 0);
        ASSERT_LT(expected.forward_count, Real("1e-18"));
        ASSERT_EQ(expected.forward_count, expected.moments[1][0]);
    }
    for (const auto policy : policies)
    {
        SCOPED_TRACE(static_cast<int>(policy));
        eqmom_source_detail::PanelStatistics stats;
        const auto result = eqmom_event_detail::advance_trial(schema, initial.species, initial.population, batch, {},
            nullptr, false, {.routed_policy = policy, .panel_stats = &stats});
        EXPECT_GT(stats.routed_rules, 0u);
        if (policy == PositiveRulePolicy::KernelAdapted)
        {
            EXPECT_GT(stats.attempts, 0u);
            EXPECT_GT(stats.routed_nodes, 0u);
            EXPECT_GT(stats.retention_nodes, 0u);
        }
        check_result(schema, result, expected, density, stationary);
    }
}

TEST(EqmomKernelFilm, ConstantCoefficientAndArea)
{
    check_film([]<class T>(T) { return FilmParameters<T>{T(.125), T(.5), T(3.5)}; });
}

TEST(EqmomKernelFilm, PolynomialTransferAndSquaredDestinationMass)
{
    check_film([]<class T>(T x) { return FilmParameters<T>{(.25 + x + x * x) / 16, T(1), T(3.5)}; });
}

TEST(EqmomKernelFilm, FractionalRadiusAndSurfaceArea)
{
    check_film(
        []<class T>(T x)
        {
            using std::cbrt;
            const T radius = cbrt(T(.5 + cube(x)));
            return FilmParameters<T>{cbrt(T(.25 + cube(x))) / 8, radius * radius, T(3.5)};
        });
}

TEST(EqmomKernelFilm, PrescribedInteriorEquilibriumReversal)
{
    check_film([]<class T>(T x) { return FilmParameters<T>{cube(x) / 8, T(1), target_dissolved + (x - .375) / 2}; });
}

TEST(EqmomKernelFilm, SteepContinuousTransition)
{
    for (const auto width : {1. / 16, 1. / 32})
    {
        SCOPED_TRACE(width);
        check_film(
            [width]<class T>(T x)
            {
                using std::tanh;
                return FilmParameters<T>{(2 + tanh((x - overlap_begin_root) / width)) / 64, T(1), T(3.5)};
            });
    }
}

TEST(EqmomKernelFilm, UnresolvedDownwardJumpRejects)
{
    const auto schema = film_schema();
    const auto initial = make_predecessor(schema, {}, target_dissolved, false);
    const auto batch = make_batch(
        schema, [](double x) { return FilmParameters<double>{cube(x) * (x < 1. / 3 ? .125 : .75), 1., 4.5}; });
    for (const auto policy : policies)
    {
        SCOPED_TRACE(static_cast<int>(policy));
        const auto result = eqmom_event_detail::advance_trial(
            schema, initial.species, initial.population, batch, {}, nullptr, false, {.routed_policy = policy});
        EXPECT_EQ(result.status, EqmomEventStatus::IntegrationFailure) << result.diagnostic;
        EXPECT_TRUE(result.diagnostic.contains("did not resolve")) << result.diagnostic;
        EXPECT_FALSE(result.endpoint);
        EXPECT_TRUE(result.replay.empty());
    }
}

TEST(EqmomKernelFilm, NonmonotoneDoubleEdgeAndZeroOriginDestination)
{
    // Positive overlap edges lie below the parabola maximum and above its two zero-mass preimages.
    // The surviving left-destination first moment has a cube-root singularity at the lower preimage.
    check_film(
        []<class T>(T x)
        {
            const T image = 9 * (x - .25) * (1 - x);
            return FilmParameters<T>{T(1), T(1), target_dissolved + cube(x) - image};
        });
}

TEST(EqmomKernelFilm, StationaryNeighborRetainsItsNativeBlock)
{
    check_film([]<class T>(T x) { return FilmParameters<T>{cube(x) / 8, T(1), T(4.5)}; }, {}, true);
}

TEST(EqmomKernelFilm, EmptyReceiverFromDeepTail)
{
    check_film(
        []<class T>(T x)
        {
            constexpr double root_increment = .03125;
            return FilmParameters<T>{
                root_increment * (3 * x * (x + root_increment) + root_increment * root_increment), T(1), T(3)};
        },
        {8, 60}, false, true);
}
} // namespace
} // namespace SimpleFluid::Reacting
