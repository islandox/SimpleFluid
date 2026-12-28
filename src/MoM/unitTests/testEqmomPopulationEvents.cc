/** @file testEqmomPopulationEvents.cc
 * @brief Independent physical-coordinate source and front propagation oracles.
 */
#include "MoM/EqmomJoinTransfers.hh"
#include "MoM/EqmomPopulationEvents.hh"
#include "MoM/EqmomThermalReplay.hh"
#include "MoM/details/EqmomOverlap.hh"
#include "MoM/details/EqmomPopulationEventWork.hh"
#include "MoM/details/EqmomPopulationFilmSolve.hh"
#include "MoM/details/EqmomPopulationStepper.hh"
#include "MoM/details/EqmomSourceReceipts.hh"
#include "MoM/quadratures/EqmomSourceMeasure.hh"
#include "MoM/quadratures/QbmmMoments.hh"
#include "MoM/quadratures/details/EqmomGaussianRule.hh"
#include "MoM/quadratures/details/EqmomKernelPanel.hh"
#include "MoM/unitTests/EqmomCoordinateFixtures.hh"
#include "MoM/unitTests/EqmomNativeOverlapFixture.hh"
#include "equations/details/EqmomPreviewTask.hh"
#include "materials/PartialMolarEnthalpy.hh"
#include "utils/CompensatedSum.hh"

#include <boost/math/quadrature/gauss.hpp>
#include <boost/math/special_functions/beta.hpp>
#include <boost/multiprecision/cpp_int.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <numeric>
#include <sstream>
#include <string_view>
#include <tuple>

namespace SimpleFluid::Reacting
{
namespace
{
using Sum = SimpleFluid::detail::CompensatedSum<double>;
using Status = EqmomEventStatus;
using Phase = SpeciesPhase;
using RulePolicy = eqmom_source_detail::PositiveRulePolicy;
constexpr std::array rule_policies{RulePolicy::Legacy, RulePolicy::KernelAdapted};
constexpr double inf = std::numeric_limits<double>::infinity();

struct PhaseBinding
{
    enum class Role
    {
        DispersedGas
    } role = Role::DispersedGas;
    std::string identity = "bubbles";
};

EqmomPopulationSchema make_family(const std::vector<double>& edges, std::vector<unsigned> orders = {},
    std::optional<double> regime_boundary = {}, unsigned secondary_count = 0)
{
    const auto catalog = std::make_shared<const SpeciesCatalog>(std::vector<SpeciesDefinition>{
        {7, "A", 1., {{"A", 1}}, {Phase::Dissolved, Phase::Dispersed, Phase::Resolved}}});
    if (orders.empty())
        orders.assign(edges.size() - 1, 1);
    std::vector<EqmomSegmentSpec> specs;
    for (std::size_t r = 0; r < orders.size(); ++r)
        specs.push_back({edges.at(r), edges.at(r + 1),
            std::isfinite(edges[r + 1]) ? EqmomKernelKind::Beta : EqmomKernelKind::ShiftedGamma, orders[r],
            secondary_count ? secondary_count : orders[r] + 1,
            regime_boundary ? static_cast<unsigned>(edges[r] >= *regime_boundary) : static_cast<std::uint32_t>(r)});
    return {catalog, catalog->fingerprint(), "bubbles", PhaseBinding{}, 1., {{7, 1.}}, std::move(specs),
        edges.front() == 0 ? EqmomLowerBoundaryPolicy::OpenZero : EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum,
        std::isfinite(edges.back()) ? EqmomUpperBoundaryPolicy::FiniteOutletRequired
                                    : EqmomUpperBoundaryPolicy::Unbounded};
}

EqmomExpandedMoments uniform_moments(const EqmomPopulationSchema& schema, double low, double high)
{
    EqmomExpandedMoments expected;
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
    {
        const auto& s = schema.segments()[r];
        const double d = schema.segment_physical_scale_kg(r);
        const double a = std::max(s.lower_mass_kg, low);
        const double b = std::min(s.upper_mass_kg, high);
        for (std::size_t k = 1; k <= schema.moment_width(r); ++k)
            expected.moments.push_back(
                b <= a ? 0.
                       : d / static_cast<double>(k) *
                             (std::pow((b - s.lower_mass_kg) / d, k) - std::pow((a - s.lower_mass_kg) / d, k)));
    }
    return expected;
}

struct Initial
{
    CellSpeciesState species;
    EqmomPopulationState population;
};

Initial initial(const EqmomPopulationSchema& s, double number, double mass, const EqmomExpandedMoments& m)
{
    CellSpeciesState stocks(s.catalog());
    stocks.dispersedPopulations = {{"bubbles", {mass}}};
    stocks.set_amount(s.catalog(), 7, Phase::Dissolved, 64.);
    return {stocks, {number, eqmom_pack_moments(s, number, std::array{mass}, m)}};
}

Initial slab(const EqmomPopulationSchema& s, double a, double b)
{
    return initial(s, b - a, (b - a) * std::midpoint(a, b), uniform_moments(s, a, b));
}

Initial dirac(const EqmomPopulationSchema& s, double x)
{
    CellSpeciesState stocks(s.catalog());
    stocks.dispersedPopulations = {{"bubbles", {x}}};
    stocks.set_amount(s.catalog(), 7, Phase::Dissolved, 64.);
    return {stocks, {1., eqmom_initialize_monodisperse(s, 1., std::array{x})}};
}

EqmomEventBatch batch(const EqmomPopulationSchema& s, double h)
{
    EqmomEventBatch result;
    result.family_fingerprint = s.fingerprint();
    result.duration_s = h;
    result.step_id = 17;
    return result;
}

EqmomGrowthLaw speeds(const EqmomPopulationSchema& s, std::vector<double> values)
{
    if (values.size() == 1)
        values.resize(s.segments().size(), values.front());
    EqmomGrowthLaw law;
    for (std::size_t r = 0; r < s.segments().size(); ++r)
        law.affine.push_back({s.segments()[r].law_regime_tag, 0., values.at(r), 0.});
    return law;
}

double mass(const EqmomPopulationSchema& s, const EqmomPopulationEndpoint& e)
{
    return e.species.amount(s.catalog(), 7, Phase::Dispersed, "bubbles");
}

void check_compact_receipts(const EqmomPopulationSchema& schema, const EqmomPopulationAdvance& expanded,
    const EqmomPopulationAdvance& compact, const eqmom_source_detail::BoussinesqSourceReceipts& receipts)
{
    ASSERT_TRUE(expanded.accepted()) << expanded.diagnostic;
    ASSERT_TRUE(compact.accepted()) << compact.diagnostic;
    EXPECT_TRUE(compact.replay.empty());
    EXPECT_EQ(compact.attempted_steps, expanded.attempted_steps);
    EXPECT_EQ(compact.refinements, expanded.refinements);
    EXPECT_EQ(compact.crossing_refinements, expanded.crossing_refinements);
    EXPECT_EQ(compact.endpoint->moments.moments, expanded.endpoint->moments.moments);
    EXPECT_EQ(compact.endpoint->population.shape.extra_scalars, expanded.endpoint->population.shape.extra_scalars);
    EXPECT_EQ(compact.endpoint->population.shape.omitted_count_segment,
        expanded.endpoint->population.shape.omitted_count_segment);
    EXPECT_EQ(compact.endpoint->population.shape.omitted_mass_moment_segment,
        expanded.endpoint->population.shape.omitted_mass_moment_segment);
    EXPECT_EQ(compact.endpoint->population.number, expanded.endpoint->population.number);
    EXPECT_EQ(compact.endpoint->species.amounts, expanded.endpoint->species.amounts);
    const auto& compact_populations = compact.endpoint->species.dispersedPopulations;
    const auto& expanded_populations = expanded.endpoint->species.dispersedPopulations;
    ASSERT_EQ(compact_populations.size(), expanded_populations.size());
    for (std::size_t r = 0; r < compact_populations.size(); ++r)
    {
        EXPECT_EQ(compact_populations[r].id, expanded_populations[r].id);
        EXPECT_EQ(compact_populations[r].amounts, expanded_populations[r].amounts);
    }
    ASSERT_EQ(compact.crossings.size(), expanded.crossings.size());
    for (std::size_t i = 0; i < compact.crossings.size(); ++i)
    {
        EXPECT_EQ(compact.crossings[i].forward_count, expanded.crossings[i].forward_count);
        EXPECT_EQ(compact.crossings[i].backward_count, expanded.crossings[i].backward_count);
        EXPECT_EQ(compact.crossings[i].scaled_moments, expanded.crossings[i].scaled_moments);
    }

    using Exchange = eqmom_source_detail::BoussinesqSourceReceipts::Exchange;
    std::vector<Exchange> exchanges;
    std::size_t reduced = 0;
    bool dissolved_counterparts = true;
    Sum lower_exits;
    for (const auto& record : expanded.replay)
    {
        reduced += record->beta_reduction.has_value();
        const bool grouped = record->dissolved_film && record->dissolved_film->grouped_material;
        if (grouped)
            for (const auto& group : *record->dissolved_film->grouped_material)
                if (group.family_moles != 0)
                    exchanges.push_back({schema.catalog().index(record->dissolved_film->species), group.family_moles});
        for (const auto& event : record->allocations)
        {
            if (event.kind == EqmomAllocationKind::LowerOutlet)
                lower_exits += event.count;
            if (grouped && (event.kind == EqmomAllocationKind::Film || event.kind == EqmomAllocationKind::LowerOutlet))
                continue;
            for (std::size_t s = 0; s < event.family_mole_change.size(); ++s)
                if (event.family_mole_change[s] != 0)
                {
                    dissolved_counterparts &=
                        event.counterpart && std::holds_alternative<EqmomPhaseExchange>(*event.counterpart) &&
                        std::get<EqmomPhaseExchange>(*event.counterpart) == EqmomPhaseExchange::Dissolved;
                    exchanges.push_back({s, event.family_mole_change[s]});
                }
        }
    }
    EXPECT_EQ(receipts.exchanges, exchanges);
    EXPECT_EQ(receipts.lower_exit_count, lower_exits.value());
    EXPECT_EQ(receipts.substeps, expanded.replay.size());
    EXPECT_EQ(receipts.reduced_substeps, reduced);
    EXPECT_EQ(receipts.dissolved_counterparts, dissolved_counterparts);
}

void check_moments(const EqmomExpandedMoments& observed, const EqmomExpandedMoments& expected)
{
    ASSERT_EQ(observed.moments.size(), expected.moments.size());
    for (std::size_t i = 0; i < expected.moments.size(); ++i)
    {
        SCOPED_TRACE(i);
        EXPECT_NEAR(observed.moments[i], expected.moments[i], 2e-11 * std::max(1., std::abs(expected.moments[i])));
    }
}

TEST(EqmomGrowthTest, TranslatesContinuousSlabInBothDirectionsAcrossUnequalSegmentsAndThinSweptStrips)
{
    const auto s = make_family({0, 1, 3, 3.125, 3.375, 3.5, 6, 8});
    const auto pre = slab(s, 1, 6);
    double max_swept_error = 0;
    for (double displacement : {.75, -.75, .03125, -.03125})
    {
        SCOPED_TRACE(displacement);
        auto b = batch(s, std::abs(displacement));
        b.growth = speeds(s, {std::copysign(1., displacement)});
        const auto result = advance_eqmom_population(s, pre.species, pre.population, b);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        const auto& e = result.endpoint.value();
        check_moments(e.moments, uniform_moments(s, 1 + displacement, 6 + displacement));
        EXPECT_NEAR(mass(s, e), 17.5 + 5 * displacement, 3e-12);
        EXPECT_NEAR(e.species.amount(s.catalog(), 7, Phase::Dissolved), 64. - 5 * displacement, 3e-12);
        EXPECT_NEAR(e.population.number, 5., 2e-13);
        ASSERT_EQ(result.crossings.size(), s.segments().size() - 1);
        for (std::size_t r = 1; r < s.segments().size(); ++r)
        {
            const auto& receipt = result.crossings[r - 1];
            const double cut = s.segments()[r].lower_mass_kg;
            const double lo = std::max(1., std::min(cut, cut - displacement));
            const double hi = std::min(6., std::max(cut, cut - displacement));
            const double swept = std::max(0., hi - lo);
            const double net = std::copysign(swept, displacement);
            EXPECT_EQ(receipt.right_segment, r);
            EXPECT_NEAR(receipt.forward_count, displacement > 0 ? swept : 0., 4e-13);
            EXPECT_NEAR(receipt.backward_count, displacement < 0 ? swept : 0., 4e-13);
            max_swept_error = std::max(max_swept_error, std::abs(receipt.net_count - net));
            EXPECT_NEAR(receipt.net_count, net, 4e-13);
            for (std::size_t k = 0; k < receipt.scaled_moments.size(); ++k)
                EXPECT_NEAR(receipt.scaled_moments[k], std::pow(cut, k) * net, 4e-13 * std::pow(cut, k));
            ASSERT_EQ(receipt.left_incidence.size(), s.moment_width(r - 1));
            ASSERT_EQ(receipt.right_incidence.size(), s.moment_width(r));
            for (const double value : receipt.left_incidence)
                EXPECT_NEAR(value, -net, 4e-13);
            for (std::size_t k = 0; k < receipt.right_incidence.size(); ++k)
                EXPECT_NEAR(receipt.right_incidence[k], k == 0 ? net : 0., 4e-13);
        }
    }
    RecordProperty("max_swept_count_error", ::testing::PrintToString(max_swept_error));
}

TEST(EqmomGrowthTest, ConservesCountAndMaterialAcrossBetaAndShiftedGammaInterface)
{
    const auto s = make_family({0, 1, inf}, {}, {}, 4);
    const double gamma_width = s.segment_physical_scale_kg(1);
    const Initial beta = slab(s, 0., 1.);
    const Initial gamma = initial(s, 1., 1. + gamma_width, {{0., 0., 0., 1., 1., 2.}});
    for (const double displacement : {.125, -.125})
    {
        SCOPED_TRACE(displacement);
        const bool forward = displacement > 0;
        const auto& pre = forward ? beta : gamma;
        auto b = batch(s, std::abs(displacement));
        b.growth = speeds(s, {std::copysign(1., displacement)});
        const auto result = advance_eqmom_population(s, pre.species, pre.population, b);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        const auto& e = *result.endpoint;
        const double swept = forward ? displacement : -std::expm1(displacement / gamma_width);
        const double net = std::copysign(swept, displacement);
        EXPECT_NEAR(e.population.number, 1., 2e-12);
        EXPECT_NEAR(e.moments.segment(s, 1)[0], forward ? swept : 1. - swept, 2e-12);
        EXPECT_NEAR(mass(s, e), (forward ? .5 : 1. + gamma_width) + displacement, 2e-12);
        EXPECT_NEAR(e.species.amount(s.catalog(), 7, Phase::Dissolved), 64. - displacement, 2e-12);
        ASSERT_EQ(result.crossings.size(), 1u);
        const auto& receipt = result.crossings.front();
        EXPECT_EQ(receipt.right_segment, 1u);
        EXPECT_NEAR(receipt.forward_count, forward ? swept : 0., 2e-12);
        EXPECT_NEAR(receipt.backward_count, forward ? 0. : swept, 2e-12);
        EXPECT_NEAR(receipt.net_count, net, 2e-12);
        for (const double value : receipt.scaled_moments)
            EXPECT_NEAR(value, net, 2e-12);
        ASSERT_EQ(receipt.left_incidence.size(), 3u);
        ASSERT_EQ(receipt.right_incidence.size(), 3u);
        for (const double value : receipt.left_incidence)
            EXPECT_NEAR(value, -net, 2e-12);
        EXPECT_NEAR(receipt.right_incidence[0], net, 2e-12);
        EXPECT_EQ(receipt.right_incidence[1], 0.);
        EXPECT_EQ(receipt.right_incidence[2], 0.);
    }
}

TEST(EqmomGrowthTest, ChainsReceivingSpeedsAcrossEmptySegmentsAndResolvesEndpointOwnership)
{
    const auto s = make_family({0, 2, 2.125, 2.375, 4});
    const auto pre = dirac(s, 1.75);
    auto b = batch(s, .5);
    b.growth = speeds(s, {1, 2, 4, .5});
    // Flight times are 1/4, 1/16 and 1/16; the final 1/8 second is spent at speed 1/2.
    const auto result = advance_eqmom_population(s, pre.species, pre.population, b);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    EXPECT_NEAR(mass(s, *result.endpoint), 2.4375, 1e-13);
    for (const auto& receipt : result.crossings)
        EXPECT_NEAR(receipt.forward_count, 1., 1e-14);
    for (const auto [x, speed, expected] : {std::array{1.75, 1., 1.}, std::array{2.125, -0.5, 0.}})
    {
        const auto atom = dirac(s, x);
        b.duration_s = .25;
        b.growth = speeds(s, {speed});
        const auto at_cut = advance_eqmom_population(s, atom.species, atom.population, b);
        ASSERT_TRUE(at_cut.accepted()) << at_cut.diagnostic;
        EXPECT_NEAR(at_cut.endpoint->moments.segment(s, 1)[0], 1., 1e-14);
        EXPECT_NEAR(at_cut.endpoint->moments.segment(s, 1)[1], 0., 1e-14);
        EXPECT_NEAR(at_cut.crossings.at(0).net_count, expected, 1e-14);
    }
}

TEST(EqmomGrowthTest, RejectsTrappingAndIndeterminateTransmissionAndRoutesFiniteOutlet)
{
    const auto s = make_family({0, 2, 3});
    const auto pre = dirac(s, 1.75);
    auto b = batch(s, .5);
    for (const auto [speed, status] : {std::pair{-1., Status::BoundaryTrapping}, {0., Status::NonuniqueTransmission}})
    {
        b.growth = speeds(s, {1., speed});
        const auto rejected = advance_eqmom_population(s, pre.species, pre.population, b);
        EXPECT_EQ(rejected.status, status) << rejected.diagnostic;
        EXPECT_FALSE(rejected.endpoint);
        EXPECT_TRUE(rejected.replay.empty());
    }
    b.duration_s = 2.;
    b.growth = speeds(s, {1.});
    const auto missing = advance_eqmom_population(s, pre.species, pre.population, b);
    EXPECT_EQ(missing.status, Status::MissingBoundaryOutlet) << missing.diagnostic;
    EXPECT_FALSE(missing.endpoint);
    b.upper_outlet = EqmomPhaseExchange::BulkGas;
    const auto routed = advance_eqmom_population(s, pre.species, pre.population, b);
    ASSERT_TRUE(routed.accepted()) << routed.diagnostic;
    EXPECT_NEAR(routed.endpoint->population.number, 0., 1e-14);
    EXPECT_NEAR(routed.endpoint->species.amount(s.catalog(), 7, Phase::Resolved), 3., 1e-14);
    EXPECT_NEAR(routed.endpoint->species.amount(s.catalog(), 7, Phase::Dissolved), 62.75, 1e-14);
}

TEST(EqmomGrowthTest, DeclaredTimeReversalPreservesGrossCrossingsInBothDirections)
{
    const auto s = make_family({0, 2, 4});
    const auto pre = dirac(s, 1.75);
    auto b = batch(s, 1.);
    b.growth.emplace();
    b.growth->rate = [](double, std::uint32_t, double time) { return time < .5 ? 1. : -1.; };
    b.growth->time_breaks_s = {.5};
    const auto result = advance_eqmom_population(s, pre.species, pre.population, b);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    EXPECT_NEAR(mass(s, *result.endpoint), 1.75, 4e-12);
    EXPECT_NEAR(result.crossings.at(0).forward_count, 1., 1e-13);
    EXPECT_NEAR(result.crossings.at(0).backward_count, 1., 1e-13);
    EXPECT_NEAR(result.crossings.at(0).net_count, 0., 1e-13);
}

TEST(EqmomGrowthTest, OstwaldCriticalMassSeparatesShrinkingAndGrowingBranches)
{
    const auto s = make_family({0, .5, 1, 2, 2.125, 4});
    auto b = batch(s, .75);
    b.growth.emplace();
    b.growth->rate = [](double x, std::uint32_t, double) { return std::cbrt(x) - 1.; };
    b.growth->turning_masses_kg = {1.};
    // Integrating dx / (cbrt(x)-1) gives 3*(u*u/2 + u + log(abs(u-1))), u=cbrt(x).
    const auto primitive = [](double x)
    {
        const double u = std::cbrt(x);
        return 3. * (u * u / 2. + u + std::log(std::abs(u - 1.)));
    };
    for (double x : {.5625, 1., 1.96875})
    {
        const auto pre = dirac(s, x);
        const auto result = advance_eqmom_population(s, pre.species, pre.population, b);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        double expected = x;
        if (x != 1.)
        {
            double a = x < 1. ? .0625 : x;
            double c = x < 1. ? x : 4.;
            for (unsigned i = 0; i < 60; ++i)
            {
                const double mid = std::midpoint(a, c);
                if ((primitive(mid) - primitive(x) < b.duration_s) == (x > 1.))
                    a = mid;
                else
                    c = mid;
            }
            expected = std::midpoint(a, c);
        }
        EXPECT_NEAR(mass(s, *result.endpoint), expected, 3e-9);
        for (const auto& receipt : result.crossings)
        {
            const double cut = receipt.boundary_mass_kg;
            const int net = int(expected >= cut) - int(x >= cut);
            EXPECT_NEAR(receipt.net_count, net, 1e-13);
        }
    }
}

// Three-point Gauss-Legendre integrates these degree <= 5 polynomials exactly.
template<class F> double polynomial_integral(double a, double b, F f)
{
    if (b <= a)
        return 0.;
    const double mid = std::midpoint(a, b), half = (b - a) / 2., off = half * std::sqrt(.6);
    return half / 9. * (5. * f(mid - off) + 8. * f(mid) + 5. * f(mid + off));
}

TEST(EqmomCollisionTest, IntegratesSameAndUnlikeParentSegmentsWithDiagonalProductCuts)
{
    // Two independent Uniform(1,2) parents have a triangular sum density, peaking at mass 3.
    for (const auto& cuts : {std::vector{1., 2., 4.}, std::vector{1., 1.5, 2., 4.},
             std::vector{0., 1., 1.5, 2., 2.25, 2.875, 3., 3.5, 4., 6.}})
    {
        SCOPED_TRACE(cuts.size() - 1);
        const auto s = make_family(cuts);
        const auto pre = slab(s, 1., 2.);
        for (const auto [constant, additive] : {std::pair{.5, 0.}, {0., .25}})
        {
            auto b = batch(s, .25);
            b.bulk_volume_m3 = 2.;
            b.coalescence.constant = constant;
            b.coalescence.additive = additive;
            const auto result = advance_eqmom_population(s, pre.species, pre.population, b);
            ASSERT_TRUE(result.accepted()) << result.diagnostic;
            const double h = b.duration_s / b.bulk_volume_m3;
            const double merges = h / 2. * (constant + 3. * additive);
            EXPECT_NEAR(result.endpoint->population.number, 1. - merges, 2e-12);
            EXPECT_NEAR(mass(s, *result.endpoint), 1.5, 2e-12);
            EXPECT_NEAR(result.replay.at(0)->coalescence_count, merges, 2e-12);
            EqmomExpandedMoments expected;
            for (std::size_t r = 0; r < s.segments().size(); ++r)
            {
                const auto& spec = s.segments()[r];
                for (std::size_t k = 0; k < s.moment_width(r); ++k)
                {
                    const auto basis = [&](double x)
                    { return std::pow((x - spec.lower_mass_kg) / s.segment_physical_scale_kg(r), k); };
                    const auto retained = [&](double x)
                    { return basis(x) * (1. - h * (constant + additive * (x + 1.5))); };
                    const auto products = [&](double x)
                    { return basis(x) * std::min(x - 2., 4. - x) * h / 2. * (constant + additive * x); };
                    expected.moments.push_back(polynomial_integral(std::max(spec.lower_mass_kg, 1.),
                                                   std::min(spec.upper_mass_kg, 2.), retained) +
                                               polynomial_integral(std::max(spec.lower_mass_kg, 2.),
                                                   std::min(spec.upper_mass_kg, 3.), products) +
                                               polynomial_integral(std::max(spec.lower_mass_kg, 3.),
                                                   std::min(spec.upper_mass_kg, 4.), products));
                }
            }
            check_moments(result.endpoint->moments, expected);
        }
    }
}

TEST(EqmomCollisionTest, ProductExactlyOnCutBelongsToRightSegment)
{
    const auto s = make_family({0, 2, 3, 4});
    const auto pre = dirac(s, 1.5);
    auto b = batch(s, .25);
    b.coalescence.constant = 1.;
    const auto result = advance_eqmom_population(s, pre.species, pre.population, b);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    EXPECT_NEAR(result.endpoint->population.number, .875, 1e-14);
    EXPECT_NEAR(result.endpoint->moments.segment(s, 0)[0], .75, 1e-14);
    EXPECT_NEAR(result.endpoint->moments.segment(s, 1)[0], 0., 1e-14);
    EXPECT_NEAR(result.endpoint->moments.segment(s, 2)[0], .125, 1e-14);
    EXPECT_NEAR(result.endpoint->moments.segment(s, 2)[1], 0., 1e-14);
}
TEST(EqmomFrontTest, MeasuresMatchedSlabLeakageArrivalAndRareTailAtTwoIndependentTimesteps)
{
    struct Layout
    {
        std::string name;
        std::vector<double> cuts;
        std::vector<unsigned> orders;
    };
    const std::array<Layout, 3> layouts{{{"two_n2", {0, 2, inf}, {2, 2}},
        {"five_n1", {0, .5, 1, 1.5, 2, inf}, {1, 1, 1, 1, 1}}, {"heterogeneous", {0, .75, 1.5, 2, inf}, {1, 1, 1, 2}}}};
    // The characteristic translates both a unit-density slab and a dilute shifted Gamma(128,1/256) tail.
    // Gross crossings originate only in the slab. Its right edge reaches mass 2 at t=0.5.
    constexpr double rare = 0x1p-6, boundary = 2.;
    constexpr double count = 1.5 + rare, initial_mass = 1.125 + 2.5 * rare;
    for (const auto& layout : layouts)
    {
        const auto s = make_family(layout.cuts, layout.orders, boundary);
        const auto tail = s.segments().size() - 1;
        auto exact = [&](double t)
        {
            auto m = uniform_moments(s, t, 1.5 + t);
            auto block = m.segment(s, tail);
            // E[(Z+t)^k] for Z ~ Gamma(128,1/256), using raw moments (128)_j / 256^j.
            for (std::size_t k = 0; k < block.size(); ++k)
            {
                double raw = 1., choose = 1.;
                for (std::size_t j = 0; j <= k; ++j)
                {
                    block[k] += rare * choose * raw * std::pow(t, k - j);
                    raw *= (128. + j) / 256.;
                    choose *= static_cast<double>(k - j) / (j + 1);
                }
            }
            return m;
        };
        for (const double h : {.25, .125})
        {
            const auto key = layout.name + (h == .25 ? "_h025_" : "_h0125_");
            SCOPED_TRACE(key);
            auto cell = initial(s, count, initial_mass, exact(0.));
            auto b = batch(s, h);
            b.growth.emplace();
            b.growth->affine = {{0, 0., 1., 0.}, {1, 0., 1., 0.}};
            Sum gross;
            double arrival = inf, leakage = 0., lag = 0., minimum_tail = inf, max_local_error = 0.;
            double rare_residual = 0., max_count_error = 0., max_mass_error = 0., first_step_crossing_error = 0.;
            std::size_t samples = 0, peak_samples = 0, allocations = 0, panels = 0, evaluations = 0;
            const int steps = static_cast<int>(std::lround(1. / h));
            for (int step = 0; step < steps; ++step)
            {
                SCOPED_TRACE(step);
                b.start_time_s = step * h;
                const double t = (step + 1) * h;
                const auto update = advance_eqmom_population(s, cell.species, cell.population, b);
                ASSERT_TRUE(update.accepted()) << update.diagnostic;
                const auto& end = *update.endpoint;
                const auto& receipt = update.crossings.at(tail - 1);
                EXPECT_NEAR(receipt.backward_count, 0., 1e-13);
                gross += receipt.forward_count;
                if (gross.value() > 1e-12)
                    arrival = std::min(arrival, t);
                const double reference = std::max(0., t - .5);
                if (step == 0)
                    first_step_crossing_error = gross.value() - reference;
                if (t <= .5)
                    leakage = std::max(leakage, gross.value());
                lag = std::max(lag, reference - gross.value());
                const double in_tail = end.moments.segment(s, tail)[0];
                minimum_tail = std::min(minimum_tail, in_tail);
                rare_residual = std::max(rare_residual, std::abs((in_tail - gross.value()) - rare));
                max_count_error = std::max(max_count_error, std::abs(end.population.number - count));
                max_mass_error = std::max(max_mass_error, std::abs(mass(s, end) - (initial_mass + count * t)));
                EXPECT_NEAR(in_tail, rare + gross.value(), 2e-12);
                EXPECT_GE(in_tail, rare - 1e-13);
                EXPECT_NEAR(end.population.number, count, 3e-12);
                EXPECT_NEAR(mass(s, end), initial_mass + count * t, 3e-12);
                auto oracle = exact(t);
                for (std::size_t i = 0; i < oracle.moments.size(); ++i)
                    max_local_error = std::max(max_local_error, std::abs(oracle.moments[i] - end.moments.moments[i]));
                const auto& replay = *update.replay.at(0);
                samples += replay.predecessor_samples.size();
                peak_samples = std::max(peak_samples, replay.predecessor_samples.size());
                allocations += replay.allocations.size();
                panels += replay.donor_panels;
                evaluations += replay.donor_evaluations;
                cell = {end.species, end.population};
            }
            ASSERT_TRUE(std::isfinite(arrival));
            EXPECT_GT(gross.value(), .4);
            EXPECT_LT(gross.value(), .65);
            EXPECT_LT(leakage, .05);
            EXPECT_LT(lag, .05);
            EXPECT_LT(max_local_error, .25);
            const auto metric = [&](const std::string& name, double value)
            { RecordProperty(key + name, ::testing::PrintToString(value)); };
            metric("detected_arrival_s", arrival);
            metric("arrival_error_s", arrival - .5);
            metric("first_step_crossing_error", first_step_crossing_error);
            metric("gross_crossing", gross.value());
            metric("gross_crossing_error", gross.value() - .5);
            metric("premature_crossing", leakage);
            metric("maximum_crossing_deficit", lag);
            metric("minimum_tail_count", minimum_tail);
            metric("rare_retention_residual", rare_residual);
            metric("max_count_error", max_count_error);
            metric("max_mass_error_kg", max_mass_error);
            metric("max_local_moment_error", max_local_error);
            metric("moment_columns", s.total_moment_width());
            metric("sample_capacity", s.max_quadrature_points());
            metric("donor_panels", panels);
            metric("donor_evaluations", evaluations);
            metric("predecessor_samples", samples);
            metric("peak_active_samples", peak_samples);
            metric("replay_allocations", allocations);
        }
    }
}
} // namespace
} // namespace SimpleFluid::Reacting

namespace SimpleFluid::Reacting
{
namespace
{
struct SourceTestPhase
{
    enum class Role
    {
        DispersedGas
    };
    Role role = Role::DispersedGas;
    std::string identity = "source-test";
};

struct SourceTestCell
{
    std::shared_ptr<const SpeciesCatalog> catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{9, "A", 1., {{"X", 1}}, {SpeciesPhase::Dispersed, SpeciesPhase::Dissolved}}});
    EqmomPopulationSchema schema;
    CellSpeciesState species{*catalog};

    SourceTestCell()
        : schema(catalog, catalog->fingerprint(), "source-test", SourceTestPhase{}, 1., {{9, 1.}},
              {{0, 1, EqmomKernelKind::Beta, 1, 2, 10}, {1, 4, EqmomKernelKind::Beta, 1, 2, 20}},
              EqmomLowerBoundaryPolicy::OpenZero, EqmomUpperBoundaryPolicy::FiniteOutletRequired)
    {
        species.dispersedPopulations.push_back({schema.population(), {0.}});
    }

    EqmomPopulationState mono(double x, double dissolved)
    {
        species.set_amount(*catalog, 9, SpeciesPhase::Dispersed, x, schema.population());
        species.set_amount(*catalog, 9, SpeciesPhase::Dissolved, dissolved);
        return {1., eqmom_initialize_monodisperse(schema, 1., std::array{x})};
    }

    [[nodiscard]] EqmomEventBatch batch(double dt = 1.) const
    {
        EqmomEventBatch b;
        b.family_fingerprint = schema.fingerprint();
        b.duration_s = dt;
        return b;
    }
};

TEST(EqmomPopulationEventsTest, OutputResolvedBreakupPairsDaughtersFromOneParentReservation)
{
    for (const auto& example : {std::array{1.5, .5, 2., 0.}, std::array{1.5, .25, 1., 1.}, std::array{3., .5, 0., 2.}})
    {
        const auto [mass, eta, small_count, large_count] = example;
        SourceTestCell cell;
        const auto initial = cell.mono(mass, 0.);
        auto batch = cell.batch();
        batch.breakup = EqmomBreakupLaw{[](double, std::uint32_t) { return 1.; }, {1., 1.}, {}, {{eta, 1.}}};
        const auto update = advance_eqmom_population(cell.schema, cell.species, initial, batch);
        ASSERT_TRUE(update.accepted()) << update.diagnostic;
        EXPECT_NEAR(update.endpoint->population.number, 2., 2e-13);
        EXPECT_NEAR(update.endpoint->moments.segment(cell.schema, 0)[0], small_count, 2e-13);
        EXPECT_NEAR(update.endpoint->moments.segment(cell.schema, 1)[0], large_count, 2e-13);
        EXPECT_NEAR(
            update.endpoint->species.amount(*cell.catalog, 9, SpeciesPhase::Dispersed, cell.schema.population()), mass,
            2e-13 * mass);
        ASSERT_EQ(update.replay.front()->allocations.size(), 1u);
        const auto& pair = update.replay.front()->allocations.front();
        EXPECT_NEAR(pair.product_mass_kg + pair.second_product_mass_kg, mass, 2e-13 * mass);
    }

    SourceTestCell cell;
    const auto initial = cell.mono(2., 0.);
    auto batch = cell.batch();
    batch.breakup = EqmomBreakupLaw{
        [](double, std::uint32_t) { return 1.; }, {1., 1.}, [](double, double, std::uint32_t) { return 1.; }, {}};
    const auto result = advance_eqmom_population(cell.schema, cell.species, initial, batch);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    // The two daughters together have unit density on [0, 2].
    for (std::size_t k = 0; k < 3; ++k)
    {
        const double expected = 1. / static_cast<double>(k + 1);
        EXPECT_NEAR(result.endpoint->moments.segment(cell.schema, 0)[k], expected, 2e-12 * expected);
        EXPECT_NEAR(result.endpoint->moments.segment(cell.schema, 1)[k], expected * std::pow(1. / 3., k),
            2e-12 * expected * std::pow(1. / 3., k));
    }
}

TEST(EqmomPopulationEventsTest, JointCountAndMaterialShortfallsAreAtomic)
{
    SourceTestCell cell;
    const auto initial = cell.mono(.5, .125);
    auto batch = cell.batch();
    batch.growth.emplace();
    batch.growth->affine = {{10, 0., .125, 0.}, {20, 0., .125, 0.}};
    batch.growth->reserved_fraction = .5;
    batch.breakup = EqmomBreakupLaw{[](double, std::uint32_t) { return .5; }, {.5, .5}, {}, {{.5, 1.}}};
    batch.coalescence.constant = .125;
    const auto count = advance_eqmom_population(cell.schema, cell.species, initial, batch);
    EXPECT_EQ(count.status, EqmomEventStatus::CountDonorOverdraw) << count.diagnostic;
    ASSERT_TRUE(count.shortfall);
    EXPECT_EQ(count.shortfall->segment, 0u);
    EXPECT_NEAR(count.shortfall->requested, 1.125, 2e-14);
    EXPECT_NEAR(count.shortfall->available, 1., 2e-14);
    EXPECT_FALSE(count.endpoint);
    EXPECT_TRUE(count.replay.empty());

    batch = cell.batch();
    batch.birth_atoms = {{.5, .5, EqmomPhaseExchange::Dissolved}};
    batch.disappearance =
        EqmomDisappearanceLaw{[](double, std::uint32_t) { return .5; }, {.5, .5}, EqmomPhaseExchange::Dissolved};
    const auto material = advance_eqmom_population(cell.schema, cell.species, initial, batch);
    EXPECT_EQ(material.status, EqmomEventStatus::SpeciesDonorOverdraw) << material.diagnostic;
    ASSERT_TRUE(material.shortfall);
    EXPECT_EQ(material.shortfall->species, 9u);
    EXPECT_EQ(material.shortfall->phase, SpeciesPhase::Dissolved);
    EXPECT_NEAR(material.shortfall->requested, .25, 2e-14);
    EXPECT_NEAR(material.shortfall->available, .125, 2e-14);
    EXPECT_FALSE(material.endpoint);
    EXPECT_TRUE(material.replay.empty());
}

TEST(EqmomPopulationEventsTest, FilmRejectsGrowthAndDisappearanceRegardlessOfOccupancy)
{
    for (const bool occupied : {false, true})
    {
        SCOPED_TRACE(occupied);
        SourceTestCell cell;
        const auto initial =
            occupied ? cell.mono(.5, 2.)
                     : EqmomPopulationState{0., eqmom_initialize_monodisperse(cell.schema, 0., std::array{0.})};
        auto film_only = cell.batch();
        film_only.film = EqmomImplicitFilm{9, 1., [](const EqmomSecondaryPoint&, std::uint32_t)
            {
                ADD_FAILURE() << "Incompatible batches must reject before evaluating the film law.";
                return EqmomFilmValues{1., 1., 1.};
            }};
        auto growth = film_only;
        growth.growth.emplace();
        growth.growth->affine = {{10, 0., .125, 0.}, {20, 0., .125, 0.}};
        auto disappearance = film_only;
        disappearance.disappearance = EqmomDisappearanceLaw{
            [](double, std::uint32_t) { return .125; }, {.125, .125}, EqmomPhaseExchange::Dissolved};

        for (const auto& [mechanism, batch] : {std::pair{"growth", &growth}, {"disappearance", &disappearance}})
        {
            SCOPED_TRACE(mechanism);
            const auto result = advance_eqmom_population(cell.schema, cell.species, initial, *batch);
            EXPECT_EQ(result.status, EqmomEventStatus::InvalidInput) << result.diagnostic;
            EXPECT_FALSE(result.endpoint);
            EXPECT_TRUE(result.replay.empty());
        }
    }
}

TEST(EqmomPopulationEventsTest, StiffFilmUsesSharedDissolvedStockAndSuppliedArea)
{
    SourceTestCell cell;
    cell.species.set_amount(*cell.catalog, 9, SpeciesPhase::Dispersed, 2.5, cell.schema.population());
    cell.species.set_amount(*cell.catalog, 9, SpeciesPhase::Dissolved, 2.);
    const EqmomExpandedMoments deposited{{1., .5, .25, 1., 1. / 3., 1. / 9.}};
    const EqmomPopulationState initial{2., eqmom_pack_moments(cell.schema, 2., std::array{2.5}, deposited)};
    auto batch = cell.batch();
    batch.film = EqmomImplicitFilm{9, 1.,
        [](const EqmomSecondaryPoint&, std::uint32_t tag) { return EqmomFilmValues{1e12, tag == 10 ? 1. : 3., 1.}; }};
    const auto update = advance_eqmom_population(cell.schema, cell.species, initial, batch);
    ASSERT_TRUE(update.accepted()) << update.diagnostic;
    const double exchange = 4e12 / (1. + 4e12);
    EXPECT_NEAR(update.endpoint->species.amount(*cell.catalog, 9, SpeciesPhase::Dissolved), 2. - exchange, 5e-14);
    ASSERT_EQ(update.endpoint->quadrature.points.size(), 2u);
    EXPECT_NEAR(update.endpoint->quadrature.points[0].physical_mass_kg, .5 + .25 * exchange, 5e-14);
    EXPECT_NEAR(update.endpoint->quadrature.points[1].physical_mass_kg, 2. + .75 * exchange, 5e-14);
}

thread_local std::size_t film_evaluations = 0;

EqmomFilmValues observe_frozen_film(double, std::uint32_t, double rate, double equilibrium)
{
    ++film_evaluations;
    return {rate, 1., equilibrium};
}

TEST(EqmomPopulationEventsTest, FrozenFilmIdentityComparesExactInputs)
{
    using eqmom_source_detail::FrozenMassFilmLaw;
    const FrozenMassFilmLaw positive_zero(observe_frozen_film, .25, 0.);
    const FrozenMassFilmLaw same(observe_frozen_film, .25, 0.);
    const FrozenMassFilmLaw negative_zero(observe_frozen_film, .25, -0.);
    const FrozenMassFilmLaw changed_rate(observe_frozen_film, std::nextafter(.25, 1.), 0.);
    EXPECT_TRUE(positive_zero.matches(same));
    EXPECT_FALSE(positive_zero.matches(negative_zero));
    EXPECT_FALSE(positive_zero.matches(changed_rate));

    const FrozenMassFilmLaw changed_function(
        +[](double, std::uint32_t, double rate, double equilibrium) { return EqmomFilmValues{rate, 1., equilibrium}; },
        .25, 0.);
    EXPECT_FALSE(positive_zero.matches(changed_function));
    auto original = positive_zero;
    const FrozenMassFilmLaw bound(std::move(original));
    EXPECT_TRUE(original.matches(bound));
}

TEST(EqmomPopulationEventsTest, FrozenFilmLawRequiresAnEvaluator)
{
    using eqmom_source_detail::FrozenMassFilmLaw;
    constexpr decltype(&observe_frozen_film) missing = nullptr;
    EXPECT_THROW(FrozenMassFilmLaw(missing, .25, 0.), std::invalid_argument);
}

TEST(EqmomPopulationEventsTest, FrozenFilmChecksEachBuiltStageBeforeReusingRawValues)
{
    using eqmom_source_detail::FrozenMassFilmLaw;
    SourceTestCell cell;
    const auto initial = cell.mono(.5, .25);
    const auto interval = cell.batch(1. / 32);
    constexpr double rate = 1. / 64;
    const auto run = [&](bool freeze_law, bool change_law)
    {
        const auto stages = [&](const CellSpeciesState&, double, double duration)
        {
            const bool full = duration == interval.duration_s;
            auto batch = cell.batch();
            const double equilibrium = change_law && !full ? -0. : 0.;
            batch.film = EqmomImplicitFilm{9, full ? 1. : .5, {}};
            if (freeze_law)
                batch.film->values = FrozenMassFilmLaw(observe_frozen_film, rate, equilibrium);
            else
                batch.film->values = [=](const EqmomSecondaryPoint& point, std::uint32_t regime)
                { return observe_frozen_film(point.physical_mass_kg, regime, rate, equilibrium); };
            return batch;
        };
        film_evaluations = 0;
        return eqmom_source_detail::advance_substepped(cell.schema, cell.species, initial, interval, {}, stages);
    };

    const auto arbitrary = run(false, false);
    ASSERT_TRUE(arbitrary.accepted()) << arbitrary.diagnostic;
    EXPECT_EQ(film_evaluations, 3u);
    const auto same_law = run(true, false);
    ASSERT_TRUE(same_law.accepted()) << same_law.diagnostic;
    EXPECT_EQ(film_evaluations, 2u);
    EXPECT_EQ(arbitrary.endpoint->moments.moments, same_law.endpoint->moments.moments);
    const auto changed_law = run(true, true);
    ASSERT_TRUE(changed_law.accepted()) << changed_law.diagnostic;
    EXPECT_EQ(film_evaluations, 3u);
    EXPECT_EQ(arbitrary.endpoint->moments.moments, changed_law.endpoint->moments.moments);
}

TEST(EqmomPopulationEventsTest, FilmOverdrawRetriesWithoutAcceptingNegativeDonorMass)
{
    SourceTestCell cell;
    const auto initial = cell.mono(.5, 0.);
    auto batch = cell.batch();
    batch.film = EqmomImplicitFilm{9, 1., [](const EqmomSecondaryPoint& point, std::uint32_t)
        { return EqmomFilmValues{4. * point.physical_mass_kg, 1., 1.}; }};

    const auto coarse = advance_eqmom_population(cell.schema, cell.species, initial, batch);
    ASSERT_EQ(coarse.status, EqmomEventStatus::SpeciesDonorOverdraw);
    ASSERT_TRUE(coarse.shortfall);
    EXPECT_NEAR(coarse.shortfall->requested, 2. / 3., 2e-15);
    EXPECT_EQ(coarse.shortfall->available, .5);
    EXPECT_EQ(coarse.shortfall->phase, SpeciesPhase::Dispersed);
    EXPECT_FALSE(coarse.endpoint);
    EXPECT_TRUE(coarse.replay.empty());

    const auto refined = advance_eqmom_population_substepped(cell.schema, cell.species, initial, batch);
    ASSERT_TRUE(refined.accepted()) << refined.diagnostic;
    EXPECT_GT(refined.refinements, 0u);
    EXPECT_EQ(refined.endpoint->population.number, 1.);
    const auto& species = refined.endpoint->species;
    const double dispersed = species.amount(*cell.catalog, 9, SpeciesPhase::Dispersed, cell.schema.population());
    EXPECT_GT(dispersed, 0.);
    EXPECT_LT(dispersed, .5);
    EXPECT_NEAR(dispersed + species.amount(*cell.catalog, 9, SpeciesPhase::Dissolved), .5, 2e-14);
}

TEST(EqmomPopulationEventsTest, CompleteFilmDissolutionSuppliesTheSurvivingSample)
{
    const auto schema = make_family({.5, 1.5, 4.5});
    auto pre = initial(schema, 2., 3.75, {{1., .25, .0625, 1., .5, .25}});
    pre.species.set_amount(schema.catalog(), 7, Phase::Dissolved, 0.);
    auto events = batch(schema, 1.);
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    events.film = EqmomImplicitFilm{7, 1.,
        [](const EqmomSecondaryPoint&, std::uint32_t tag) { return EqmomFilmValues{1., 1., tag == 0 ? 4. : 0.}; }};

    const auto result = advance_eqmom_population(schema, pre.species, pre.population, events);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    EXPECT_EQ(result.endpoint->population.number, 1.);
    EXPECT_EQ(mass(schema, *result.endpoint), 3.375);
    EXPECT_EQ(result.endpoint->species.amount(schema.catalog(), 7, Phase::Dissolved), .375);
    const auto& record = *result.replay.front();
    ASSERT_TRUE(record.dissolved_film);
    EXPECT_FALSE(record.dissolved_film->exhausted_original_stock);
    ASSERT_EQ(record.allocations.size(), 3u);
    EXPECT_EQ(record.allocations[0].family_mole_change, std::vector{-.25});
    EXPECT_EQ(record.allocations[0].product_mass_kg, .5);
    EXPECT_EQ(record.allocations[1].kind, EqmomAllocationKind::LowerOutlet);
    EXPECT_EQ(record.allocations[1].donor_mass_kg, .5);
    EXPECT_EQ(record.allocations[1].family_mole_change, std::vector{-.5});
    EXPECT_EQ(record.allocations[2].family_mole_change, std::vector{.375});
    EXPECT_EQ(record.allocations[2].product_mass_kg, 3.375);
}

TEST(EqmomPopulationEventsTest, CompleteFilmDissolutionReconcilesExactNativeVacuum)
{
    const auto schema = make_family({.5, 1.5, 4.5});
    auto pre = initial(schema, 2., 3.75, {{1., .25, .0625, 1., .5, .25}});
    pre.species.set_amount(schema.catalog(), 7, Phase::Dissolved, .25);
    auto events = batch(schema, 1.);
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    events.film = EqmomImplicitFilm{
        7, 1., [](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{1., 1., 16.}; }};

    const auto result = advance_eqmom_population(schema, pre.species, pre.population, events);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    EXPECT_EQ(result.endpoint->population.number, 0.);
    EXPECT_EQ(mass(schema, *result.endpoint), 0.);
    EXPECT_EQ(result.endpoint->species.amount(schema.catalog(), 7, Phase::Dissolved), 4.);
    EXPECT_TRUE(result.endpoint->quadrature.points.empty());
    const auto& record = *result.replay.front();
    ASSERT_TRUE(record.dissolved_film);
    EXPECT_TRUE(record.dissolved_film->exhausted_original_stock);
    EXPECT_EQ(result.crossings.front().backward_count, 1.);
    EXPECT_EQ(record.allocations.size(), 4u);
    EXPECT_TRUE(std::ranges::all_of(record.successor_moments.moments, [](double value) { return value == 0; }));
}

TEST(EqmomPopulationEventsTest, CompleteFilmDissolutionRequiresTheDissolvedOutlet)
{
    const auto schema = make_family({.5, 1.5});
    auto pre = dirac(schema, .75);
    pre.species.set_amount(schema.catalog(), 7, Phase::Dissolved, 0.);
    auto events = batch(schema, 1.);
    events.film =
        EqmomImplicitFilm{7, 1., [](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{1., 1., 4.}; }};
    const std::array<std::optional<EqmomTransferCounterpart>, 2> outlets{
        std::nullopt, EqmomTransferCounterpart{EqmomPhaseExchange::BulkGas}};
    for (const auto& outlet : outlets)
    {
        events.lower_outlet = outlet;
        const auto result = advance_eqmom_population(schema, pre.species, pre.population, events);
        EXPECT_EQ(result.status, Status::SpeciesDonorOverdraw) << result.diagnostic;
        ASSERT_TRUE(result.shortfall);
        EXPECT_EQ(result.shortfall->requested, 2.);
        EXPECT_EQ(result.shortfall->available, .75);
        EXPECT_FALSE(result.endpoint);
        EXPECT_TRUE(result.replay.empty());
    }
}

TEST(EqmomPopulationEventsTest, ClosedFilmOutletAccountsForEveryExtinctSample)
{
    const auto schema = make_family({.5, 1.5});
    auto pre = slab(schema, .5, .75);
    pre.species.set_amount(schema.catalog(), 7, Phase::Dissolved, 0.);
    auto events = batch(schema, 1.);
    events.film = EqmomImplicitFilm{
        7, 1., [](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{1., 1., .375}; }};

    const auto missing = advance_eqmom_population(schema, pre.species, pre.population, events);
    EXPECT_EQ(missing.status, Status::MissingBoundaryOutlet) << missing.diagnostic;
    EXPECT_FALSE(missing.endpoint);
    EXPECT_TRUE(missing.replay.empty());
    events.lower_outlet = EqmomPhaseExchange::BulkGas;
    const auto result = advance_eqmom_population(schema, pre.species, pre.population, events);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    EXPECT_EQ(result.endpoint->population.number, 0.);
    EXPECT_EQ(mass(schema, *result.endpoint), 0.);
    EXPECT_TRUE(result.endpoint->quadrature.points.empty());
    EXPECT_NEAR(result.endpoint->species.amount(schema.catalog(), 7, Phase::Dissolved), .075, 2e-15);
    EXPECT_NEAR(result.endpoint->species.amount(schema.catalog(), 7, Phase::Resolved), .08125, 2e-15);
    ASSERT_EQ(result.replay.size(), 1u);
    const auto& record = *result.replay.front();
    ASSERT_GT(record.predecessor_samples.size(), 1u);
    EXPECT_EQ(record.allocations.size(), 2 * record.predecessor_samples.size());
    std::size_t films = 0, outlets = 0;
    Sum outlet_count, film_moles, outlet_moles;
    for (const auto& event : record.allocations)
    {
        ASSERT_EQ(event.family_mole_change.size(), 1u);
        ASSERT_TRUE(event.counterpart);
        const auto* phase = std::get_if<EqmomPhaseExchange>(&*event.counterpart);
        ASSERT_NE(phase, nullptr);
        if (event.kind == EqmomAllocationKind::Film)
        {
            ++films;
            EXPECT_EQ(*phase, EqmomPhaseExchange::Dissolved);
            EXPECT_NEAR(event.product_mass_kg, event.donor_mass_kg - .3, 2e-15);
            film_moles += event.family_mole_change.front();
        }
        else
        {
            ASSERT_EQ(event.kind, EqmomAllocationKind::LowerOutlet);
            ++outlets;
            EXPECT_EQ(*phase, EqmomPhaseExchange::BulkGas);
            EXPECT_GT(event.donor_mass_kg, 0.);
            EXPECT_LT(event.donor_mass_kg, .5);
            outlet_count += event.count;
            outlet_moles += event.family_mole_change.front();
        }
    }
    EXPECT_EQ(films, record.predecessor_samples.size());
    EXPECT_EQ(outlets, films);
    EXPECT_NEAR(outlet_count.value(), pre.population.number, 2e-15);
    EXPECT_NEAR(film_moles.value(), -.075, 2e-15);
    EXPECT_NEAR(outlet_moles.value(), -.08125, 2e-15);
    EXPECT_TRUE(
        std::ranges::all_of(result.endpoint->population.shape.extra_scalars, [](double value) { return value == 0; }));

    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    // Extinguish the entire support of the reconstructed Beta, including its
    // tail beyond the original secondary nodes.
    events.film->values = [](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{1., 1., 4.}; };
    const auto dissolved = advance_eqmom_population(schema, pre.species, pre.population, events);
    ASSERT_TRUE(dissolved.accepted()) << dissolved.diagnostic;
    EXPECT_EQ(dissolved.endpoint->population.number, 0.);
    EXPECT_EQ(mass(schema, *dissolved.endpoint), 0.);
    EXPECT_NEAR(dissolved.endpoint->species.amount(schema.catalog(), 7, Phase::Dissolved), .15625, 2e-15);
    EXPECT_EQ(dissolved.endpoint->species.amount(schema.catalog(), 7, Phase::Resolved), 0.);
}

TEST(EqmomPopulationEventsTest, ContinuousFilmOutletSweepsSmoothlyAcrossAFormerNode)
{
    const auto schema = make_family({1., 2.});
    const auto original = slab(schema, 1., 2.);
    const auto moments =
        eqmom_unpack_moments(schema, original.population.number, std::array{1.5}, original.population.shape);
    const auto rule = build_eqmom_quadrature(schema, moments, invert_eqmom_moments(schema, moments));
    ASSERT_EQ(rule.points.size(), 2u);
    constexpr double equilibrium = 2.;
    auto events = batch(schema, 1.);
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    events.film = EqmomImplicitFilm{
        7, 1., [](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{1., 1., equilibrium}; }};

    for (const double offset : {-1e-7, 0., 1e-7})
    {
        // Uniform native density on [1,2]. The film translates by -cut
        // and the entire initial stock on [1,1+cut) returns to solution.
        const double cut = rule.points.front().local_coordinate + offset;
        const double available = equilibrium - 3. * cut + .5 * cut * cut;
        auto stocks = original.species;
        stocks.set_amount(schema.catalog(), 7, Phase::Dissolved, available);
        const auto advanced = advance_eqmom_population(schema, stocks, original.population, events);
        ASSERT_TRUE(advanced.accepted()) << advanced.diagnostic;
        const auto& endpoint = *advanced.endpoint;
        EXPECT_NEAR(endpoint.population.number, 1. - cut, 8e-14);
        EXPECT_NEAR(endpoint.moments.moments[1], .5 * (1. - cut) * (1. - cut), 8e-14);
        const double dissolved = endpoint.species.amount(schema.catalog(), 7, Phase::Dissolved);
        EXPECT_NEAR(dissolved, equilibrium - cut, 8e-14);
        EXPECT_NEAR(dissolved + mass(schema, endpoint), available + 1.5, 8e-15);
        ASSERT_EQ(advanced.replay.size(), 1u);
        const auto& record = *advanced.replay.front();
        ASSERT_TRUE(record.dissolved_film && record.dissolved_film->includes_lower_outlet);
        EXPECT_EQ(record.predecessor_samples.size(), rule.points.size());
        Sum returned;
        for (const auto& allocation : record.allocations)
            if (allocation.kind == EqmomAllocationKind::LowerOutlet)
                returned += allocation.count;
        EXPECT_NEAR(returned.value(), cut, 8e-14);
        EXPECT_NEAR(returned.value() + endpoint.population.number, 1., 8e-15);
    }
}

TEST(EqmomPopulationEventsTest, NonmonotoneContinuousFilmRetainsBothSurvivingIntervals)
{
    const auto schema = make_family({1., 2.});
    auto pre = slab(schema, 1., 2.);
    constexpr double dissolved = 64., alpha = .0625;
    // At the shared root the product mass is 1 + (x-1/4)(x-3/4). The middle half
    // of the uniform donor exits. Integrating over the two surviving quarters gives
    // local moments (1/2, 1/24, 19/3840) and a total mass of 13/24.
    pre.species.set_amount(schema.catalog(), 7, Phase::Dissolved, dissolved + 13. / 24. - 1.5);
    auto events = batch(schema, 1.);
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    events.film = EqmomImplicitFilm{7, 1., [](const EqmomSecondaryPoint& point, std::uint32_t)
        {
            const double x = point.local_coordinate;
            const double product = 1. + (x - .25) * (x - .75);
            return EqmomFilmValues{alpha, 1., dissolved + (point.physical_mass_kg - product) / alpha};
        }};
    const auto advance = advance_eqmom_population(schema, pre.species, pre.population, events);
    ASSERT_TRUE(advance.accepted()) << advance.diagnostic;
    ASSERT_EQ(advance.replay.size(), 1u);
    const auto& record = *advance.replay.front();
    ASSERT_TRUE(record.dissolved_film && record.dissolved_film->includes_lower_outlet);
    ASSERT_TRUE(record.dissolved_film->grouped_material);
    EXPECT_NEAR((*record.dissolved_film->grouped_material)[2].family_moles, -.75, 8e-14);
    const auto& endpoint = *advance.endpoint;
    EXPECT_NEAR(endpoint.species.amount(schema.catalog(), 7, Phase::Dissolved), dissolved, 8e-14);
    EXPECT_NEAR(mass(schema, endpoint), 13. / 24., 8e-14);
    const auto moments = endpoint.moments.segment(schema, 0);
    EXPECT_NEAR(moments[0], .5, 8e-14);
    EXPECT_NEAR(moments[1], 1. / 24., 8e-14);
    EXPECT_NEAR(moments[2], 19. / 3840., 8e-14);

    Sum left, right, exited;
    for (const auto& entry : record.allocations)
    {
        if (entry.kind != EqmomAllocationKind::Film)
            continue;
        const double x = entry.donor_mass_kg - 1.;
        if (x < .25 || x >= .75)
        {
            EXPECT_GE(entry.product_mass_kg, 1.);
            (x < .25 ? left : right) += entry.count;
        }
        else
        {
            EXPECT_EQ(entry.product_mass_kg, 1.);
            exited += entry.count;
        }
    }
    EXPECT_NEAR(left.value(), .25, 8e-14);
    EXPECT_NEAR(right.value(), .25, 8e-14);
    EXPECT_NEAR(exited.value(), .5, 8e-14);
}

TEST(EqmomPopulationEventsTest, ContinuousFilmProbesStayWithinRepresentedSkewBetaSupport)
{
    constexpr double floor = 1e-7;
    const auto schema = make_family({floor, 1. + floor});
    constexpr double mean = .00053767825890722876, width = .00023037463995694972;
    constexpr double second = mean * (mean + width) / (1. + width);
    auto pre = initial(schema, 1., floor + mean, {{1., mean, second}});
    pre.species.set_amount(schema.catalog(), 7, Phase::Dissolved, 1.);
    auto events = batch(schema, 1.);
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    events.film = EqmomImplicitFilm{7, 1., [](const EqmomSecondaryPoint& point, std::uint32_t)
        {
            if (point.local_coordinate > .1)
                throw std::domain_error("Film law outside its applicable mass range.");
            return EqmomFilmValues{1e-6, 1., 0.};
        }};

    const auto advanced = advance_eqmom_population(schema, pre.species, pre.population, events);
    ASSERT_TRUE(advanced.accepted()) << advanced.diagnostic;
    EXPECT_NEAR(advanced.endpoint->population.number, 1., 8e-15);
    const double dissolved = advanced.endpoint->species.amount(schema.catalog(), 7, Phase::Dissolved);
    EXPECT_NEAR(dissolved, 1. / (1. + 1e-6), 8e-15);
    EXPECT_NEAR(dissolved + mass(schema, *advanced.endpoint), 1. + floor + mean, 8e-15);

    // A microscopic shrinkage puts a cut in the far left tail. All five
    // represented raw moments and the frozen nodes remain on the surviving
    // side, so the dissolved outlet takes the identical fast path.
    events.film->values = [](const EqmomSecondaryPoint&, std::uint32_t)
    { return EqmomFilmValues{1e-6, 1., 1. + 2e-6}; };
    const auto near_cut = advance_eqmom_population(schema, pre.species, pre.population, events);
    ASSERT_TRUE(near_cut.accepted()) << near_cut.diagnostic;
    ASSERT_TRUE(near_cut.replay.front()->dissolved_film);
    EXPECT_FALSE(near_cut.replay.front()->dissolved_film->includes_lower_outlet);
    events.lower_outlet = EqmomPhaseExchange::BulkGas;
    const auto reference = advance_eqmom_population(schema, pre.species, pre.population, events);
    ASSERT_TRUE(reference.accepted()) << reference.diagnostic;
    EXPECT_EQ(near_cut.endpoint->moments.moments, reference.endpoint->moments.moments);
}

TEST(EqmomPopulationEventsTest, ClosedFilmOutletExtinctionSurvivesStepDoubling)
{
    const auto schema = make_family({.5, 1.5});
    auto pre = dirac(schema, .75);
    pre.species.set_amount(schema.catalog(), 7, Phase::Dissolved, 0.);
    auto events = batch(schema, 1.);
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    events.film =
        EqmomImplicitFilm{7, 1., [](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{1., 1., .6}; }};
    EqmomSubstepControls controls;
    controls.absolute_moment_tolerance = 0.;
    const auto result = advance_eqmom_population_substepped(schema, pre.species, pre.population, events, controls);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    EXPECT_EQ(result.endpoint->population.number, 0.);
    EXPECT_EQ(mass(schema, *result.endpoint), 0.);
    EXPECT_EQ(result.endpoint->species.amount(schema.catalog(), 7, Phase::Dissolved), .75);
    ASSERT_EQ(result.replay.size(), 2u);
    const auto& first = *result.replay[0];
    const auto& second = *result.replay[1];
    EXPECT_EQ(first.successor_moments.moments.front(), 1.);
    EXPECT_EQ(second.predecessor_moments.moments, first.successor_moments.moments);
    EXPECT_EQ(second.successor_moments.moments.front(), 0.);
    const auto outlet =
        std::ranges::find(second.allocations, EqmomAllocationKind::LowerOutlet, &EqmomFrozenAllocationReceipt::kind);
    ASSERT_NE(outlet, second.allocations.end());
    EXPECT_EQ(outlet->count, 1.);
    EXPECT_EQ(outlet->donor_mass_kg, .5);
}

TEST(EqmomPopulationEventsTest, FilmExactlyAtZeroNeedsNoMaterialOutlet)
{
    const auto schema = make_family({.5, 1.5});
    auto pre = dirac(schema, .75);
    pre.species.set_amount(schema.catalog(), 7, Phase::Dissolved, 0.);
    auto events = batch(schema, 1.);
    events.film = EqmomImplicitFilm{
        7, 1., [](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{1., 1., 1.5}; }};

    const auto result = advance_eqmom_population(schema, pre.species, pre.population, events);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    EXPECT_EQ(result.endpoint->population.number, 0.);
    EXPECT_EQ(mass(schema, *result.endpoint), 0.);
    EXPECT_EQ(result.endpoint->species.amount(schema.catalog(), 7, Phase::Dissolved), .75);
    ASSERT_EQ(result.replay.size(), 1u);
    const auto& allocations = result.replay.front()->allocations;
    ASSERT_EQ(allocations.size(), 2u);
    const auto outlet =
        std::ranges::find(allocations, EqmomAllocationKind::LowerOutlet, &EqmomFrozenAllocationReceipt::kind);
    ASSERT_NE(outlet, allocations.end());
    EXPECT_EQ(outlet->count, 1.);
    EXPECT_EQ(outlet->donor_mass_kg, 0.);
    EXPECT_FALSE(outlet->counterpart);
    EXPECT_TRUE(outlet->family_mole_change.empty());
}
} // namespace
} // namespace SimpleFluid::Reacting

namespace SimpleFluid::Reacting
{
namespace
{
TEST(EqmomPopulationEventsTest, StepDoublingCommitsChronologicalReceiptsAndRefinesGrossCrossings)
{
    SourceTestCell cell;
    const auto atom = cell.mono(.5, 0.);
    auto single = cell.batch();
    single.disappearance =
        EqmomDisappearanceLaw{[](double, std::uint32_t) { return .5; }, {.5, .5}, EqmomPhaseExchange::Dissolved};
    EqmomSubstepControls controls;
    controls.relative_tolerance = .01;
    const auto integrated = advance_eqmom_population_substepped(cell.schema, cell.species, atom, single, controls);
    ASSERT_TRUE(integrated.accepted()) << integrated.diagnostic;
    EXPECT_GT(integrated.refinements, 0u);
    EXPECT_NEAR(integrated.endpoint->population.number, std::exp(-.5), .012);
    double previous_end = single.start_time_s;
    for (const auto& stage : integrated.replay)
    {
        EXPECT_NEAR(stage->start_time_s, previous_end, 1e-14);
        EXPECT_EQ(stage->family_fingerprint, cell.schema.fingerprint());
        previous_end = stage->start_time_s + stage->duration_s;
    }
    EXPECT_NEAR(previous_end, 1., 1e-14);

    cell.species.set_amount(*cell.catalog, 9, SpeciesPhase::Dissolved, 2.);
    const EqmomExpandedMoments uniform{{1., .5, 1. / 3., 0., 0., 0.}};
    const EqmomPopulationState slab{1., eqmom_pack_moments(cell.schema, 1., std::array{.5}, uniform)};
    auto reversing = cell.batch();
    reversing.growth.emplace();
    // Translate a tenth of the uniform slab through the interface on each leg.
    constexpr double speed = .2;
    reversing.growth->rate = [](double, std::uint32_t, double t) { return t < .5 ? speed : -speed; };
    reversing.growth->time_breaks_s = {.5};
    const auto full = advance_eqmom_population(cell.schema, cell.species, slab, reversing);
    ASSERT_TRUE(full.accepted()) << full.diagnostic;
    EXPECT_NEAR(full.crossings.front().forward_count, speed / 2, 2e-12);
    EXPECT_NEAR(full.crossings.front().backward_count, speed / 2, 2e-12);
    EXPECT_NEAR(full.crossings.front().net_count, 0., 2e-12);
    controls.relative_tolerance = .001;
    controls.max_halvings = 2;
    const auto refined = advance_eqmom_population_substepped(cell.schema, cell.species, slab, reversing, controls);
    EXPECT_GT(refined.crossing_refinements, 0u) << refined.diagnostic;
    if (!refined.accepted())
    {
        EXPECT_EQ(refined.status, EqmomEventStatus::StepSizeExhausted);
        EXPECT_TRUE(refined.replay.empty());
        EXPECT_FALSE(refined.endpoint);
    }
}

TEST(EqmomPopulationEventsTest, StepDoublingExhaustionReportsRejectedTrialAndMomentComparison)
{
    SourceTestCell cell;
    const auto atom = cell.mono(.5, 0.);
    auto single = cell.batch();
    EqmomSubstepControls controls;
    controls.max_halvings = 0;
    single.disappearance =
        EqmomDisappearanceLaw{[](double, std::uint32_t) { return 1.5; }, {1.5, 1.5}, EqmomPhaseExchange::Dissolved};
    const auto failed = advance_eqmom_population_substepped(cell.schema, cell.species, atom, single, controls);
    EXPECT_EQ(failed.status, Status::StepSizeExhausted);
    EXPECT_EQ(failed.attempted_steps, 3u);
    EXPECT_TRUE(failed.diagnostic.contains(
        "Full step rejected with CountDonorOverdraw: Joint EQMOM withdrawals exceed the frozen donor count."));
    ASSERT_TRUE(failed.shortfall);
    EXPECT_EQ(failed.shortfall->requested, 1.5);
    EXPECT_EQ(failed.shortfall->available, 1.);
    EXPECT_TRUE(failed.replay.empty());
    EXPECT_FALSE(failed.endpoint);

    single.disappearance =
        EqmomDisappearanceLaw{[](double, std::uint32_t) { return .5; }, {.5, .5}, EqmomPhaseExchange::Dissolved};
    const auto disagreed = advance_eqmom_population_substepped(cell.schema, cell.species, atom, single, controls);
    EXPECT_EQ(disagreed.status, Status::StepSizeExhausted);
    EXPECT_EQ(disagreed.attempted_steps, 3u);
    EXPECT_TRUE(disagreed.diagnostic.contains("Comparison failed the moment tolerance"));
    const std::string label = "max relative moment error ";
    const auto pos = disagreed.diagnostic.find(label);
    ASSERT_NE(pos, std::string::npos) << disagreed.diagnostic;
    EXPECT_NEAR(std::stod(disagreed.diagnostic.substr(pos + label.size())), 1. / 9., 1e-14);
    EXPECT_TRUE(disagreed.diagnostic.contains("at moment index 0. leaf_v1"));
    EXPECT_TRUE(disagreed.crossings.empty());
    EXPECT_TRUE(disagreed.replay.empty());
    EXPECT_FALSE(disagreed.endpoint);
}

TEST(EqmomPopulationEventsTest, MassControlsDefaultToZeroAndRejectInvalidValues)
{
    const auto schema = make_family({0., 1.});
    const auto pre = dirac(schema, .5);
    const auto events = batch(schema, 1.);
    EqmomSubstepControls controls;
    EXPECT_EQ(controls.source.minimum_overlap_transfer_mass_kg, 0.);
    EXPECT_EQ(controls.absolute_mass_tolerance_kg, 0.);
    for (const double invalid : {-1., inf, std::numeric_limits<double>::quiet_NaN()})
    {
        SCOPED_TRACE(invalid);
        controls.source.minimum_overlap_transfer_mass_kg = invalid;
        EXPECT_EQ(advance_eqmom_population(schema, pre.species, pre.population, events, controls.source).status,
            Status::InvalidInput);
        controls.source.minimum_overlap_transfer_mass_kg = 0.;
        controls.absolute_mass_tolerance_kg = invalid;
        EXPECT_EQ(advance_eqmom_population_substepped(schema, pre.species, pre.population, events, controls).status,
            Status::InvalidInput);
    }
}

TEST(EqmomPopulationEventsTest, AbsoluteMassToleranceRequiresBothSegmentEndpoints)
{
    const auto schema = make_family({0., 1.});
    auto events = batch(schema, 1.);
    events.disappearance =
        EqmomDisappearanceLaw{[](double, std::uint32_t) { return .5; }, {.5}, EqmomPhaseExchange::Dissolved};
    const auto run = [&](double count, double tolerance)
    {
        const double kg = .5 * count;
        const auto pre = initial(schema, count, kg, {{count, kg, .25 * count}});
        return advance_eqmom_population_substepped(schema, pre.species, pre.population, events,
            {.relative_tolerance = .02,
                .absolute_moment_tolerance = 0.,
                .max_halvings = 0,
                .absolute_mass_tolerance_kg = tolerance});
    };
    // Full and two half-steps leave 1/2 and 9/16 of the entire family.
    // Their relative discrepancy is 1/9, independent of the initial inventory.
    constexpr double count = 0x1p-88, kg = .5 * count;
    for (const auto& rejected : {run(count, 0.), run(count, .53125 * kg), run(1., kg)})
    {
        EXPECT_EQ(rejected.status, Status::StepSizeExhausted) << rejected.diagnostic;
        EXPECT_TRUE(rejected.diagnostic.contains("moment tolerance")) << rejected.diagnostic;
        EXPECT_FALSE(rejected.endpoint);
        EXPECT_TRUE(rejected.replay.empty());
    }
    const auto accepted = run(count, .5625 * kg);
    ASSERT_TRUE(accepted.accepted()) << accepted.diagnostic;
    EXPECT_EQ(accepted.refinements, 0u);
    EXPECT_EQ(accepted.endpoint->population.number, .5625 * count);
    EXPECT_EQ(mass(schema, *accepted.endpoint), .5625 * kg);
}

// Manufacture certified full and refined endpoints with independent atom
// rates. With no film or growth the half-step rates integrate to one second.
EqmomPopulationAdvance compare_births(const EqmomPopulationSchema& schema, std::vector<EqmomBirthAtom> full,
    std::vector<EqmomBirthAtom> refined, double rtol = .02)
{
    const auto vacuum = initial(schema, 0., 0., {std::vector<double>(schema.total_moment_width())});
    const auto stages = [&](const CellSpeciesState&, double, double duration)
    {
        auto events = batch(schema, duration);
        events.birth_atoms = duration == 1. ? full : refined;
        return events;
    };
    return eqmom_source_detail::advance_substepped(schema, vacuum.species, vacuum.population, batch(schema, 1.),
        {.relative_tolerance = rtol, .absolute_moment_tolerance = 0., .max_halvings = 0}, stages);
}

TEST(EqmomPopulationEventsTest, Run33Cell24516TraceReceiverRetainsRefinedCubicCurvature)
{
    constexpr auto cube = EqmomCoordinateKind::CubeRootPhysicalMass;
    const auto schema = eqmom_test::with_coordinates(make_family({0., 1., 8.}, {1, 1}, {}, 4), std::array{cube, cube},
        EqmomClosureVersions{
            .inversion = EqmomInversionVersion::StrictCentered, .packing = EqmomPackingVersion::NativeCubicBeta1});
    // Match the Step 12 shares with two atoms. On the second segment m = (1+x)^3
    // and Z/N = x^2 (3+x)/4. Only Z differs by more than 2% (about 2.167%).
    constexpr auto source = EqmomPhaseExchange::Dissolved;
    constexpr double x = .25, y = .25265;
    const EqmomBirthAtom bulk{1., 1. / 64, source};
    const auto run = [&](double count)
    {
        return compare_births(schema, {bulk, {count, (1 + x) * (1 + x) * (1 + x), source}},
            {bulk, {count, (1 + y) * (1 + y) * (1 + y), source}}, .02);
    };
    constexpr double count = 1.115e-14; // About 1.4e-12 of family kg.
    const auto trace = run(count);
    ASSERT_TRUE(trace.accepted()) << trace.diagnostic;
    EXPECT_EQ(trace.refinements, 0u);
    EXPECT_EQ(trace.replay.size(), 2u);
    const auto receiver = trace.endpoint->moments.segment(schema, 1);
    EXPECT_EQ(receiver.front(), count);
    const double z = count * y * y * (3 + y) / 4;
    EXPECT_NEAR(receiver[2], z, 1e-12 * z);

    const auto heavy = run(1.6e-10); // About 2e-8 of family kg, still trace by count.
    EXPECT_EQ(heavy.status, Status::StepSizeExhausted) << heavy.diagnostic;
    EXPECT_TRUE(heavy.diagnostic.contains("Segment 1 slot 2 (Z)")) << heavy.diagnostic;
}

TEST(EqmomPopulationEventsTest, TraceCountLimitScalesWithToleranceUpToTheCeiling)
{
    const auto schema = make_family({0., 1., 2.});
    constexpr auto source = EqmomPhaseExchange::Dissolved;
    // Only the halves populate segment 0. Its mass share is below the count limit throughout.
    for (const auto [rtol, limit] : {std::pair{.001, 1e-9}, std::pair{.02, 1e-8}, std::pair{.5, 1e-8}})
    {
        SCOPED_TRACE(rtol);
        const auto run = [&](double count)
        {
            const EqmomBirthAtom bulk{1 - count, 1.5, source};
            return compare_births(schema, {bulk}, {bulk, {count, .25, source}}, rtol);
        };
        const auto trace = run(limit);
        ASSERT_TRUE(trace.accepted()) << trace.diagnostic;
        EXPECT_EQ(trace.endpoint->moments.segment(schema, 0).front(), limit);
        const auto active = run(2 * limit);
        EXPECT_EQ(active.status, Status::StepSizeExhausted) << active.diagnostic;
        EXPECT_TRUE(active.diagnostic.contains("at moment index 0.")) << active.diagnostic;
    }
}

TEST(EqmomPopulationEventsTest, EitherSignificantCountOrSignificantMassProtectsTheWholeSegment)
{
    const auto schema = make_family({0., .25, inf}, {2, 2});
    constexpr auto source = EqmomPhaseExchange::Dissolved;
    // The Gamma atom carries about 1e-14 of the count but 1e-5 of the kg.
    // A 0.6% change in local coordinate violates 2% only in the fourth order.
    const EqmomBirthAtom small{1., 5e-10, source};
    const auto heavy = compare_births(schema, {small, {1e-14, .5, source}}, {small, {1e-14, .5015, source}});
    EXPECT_EQ(heavy.status, Status::StepSizeExhausted) << heavy.diagnostic;
    EXPECT_TRUE(heavy.diagnostic.contains("at moment index 9.")) << heavy.diagnostic;

    // Reverse the population ratio. The Beta atom now carries about 1e-5
    // of the count and 1e-14 of the kg, with M4/N well below 1e-12.
    const EqmomBirthAtom large{1., .5, source};
    const auto light = compare_births(schema, {large, {1e-5, 5e-10, source}}, {large, {1e-5, 5.03e-10, source}});
    EXPECT_EQ(light.status, Status::StepSizeExhausted) << light.diagnostic;
    EXPECT_TRUE(light.diagnostic.contains("at moment index 4.")) << light.diagnostic;
}

TEST(EqmomPopulationEventsTest, ActiveBeta2FourthOrderRetainsRelativeToleranceAtAnyPopulationScale)
{
    const auto schema = make_family({0., 1.}, {2});
    constexpr auto source = EqmomPhaseExchange::Dissolved;
    // An atom at x has M4/N = x^4. Only M4 differs by more than 2%.
    for (const auto [count, x] : {std::pair{1., 1e-4}, std::pair{1e-20, 1e-20}})
    {
        SCOPED_TRACE(count);
        const auto result = compare_births(schema, {{count, x, source}}, {{count, 1.006 * x, source}});
        EXPECT_EQ(result.status, Status::StepSizeExhausted) << result.diagnostic;
        EXPECT_TRUE(result.diagnostic.contains("at moment index 4.")) << result.diagnostic;
        EXPECT_FALSE(result.endpoint);
        EXPECT_TRUE(result.replay.empty());
    }
}

TEST(EqmomPopulationEventsTest, ActiveCubicBeta1RetainsRelativeToleranceOnSmallCurvature)
{
    const auto schema = eqmom_test::with_coordinates(make_family({0., 1.}, {1}, {}, 4),
        std::array{EqmomCoordinateKind::CubeRootPhysicalMass},
        EqmomClosureVersions{
            .inversion = EqmomInversionVersion::StrictCentered, .packing = EqmomPackingVersion::NativeCubicBeta1});
    // With zero lower mass, Z/N = x^3. These dyadic coordinates keep
    // both atoms exact and change M1 by less than 1% but Z by over 2%.
    constexpr auto source = EqmomPhaseExchange::Dissolved;
    constexpr double x = 0x1p-16, y = x * 129 / 128;
    const auto result = compare_births(schema, {{1., x * x * x, source}}, {{1., y * y * y, source}});
    EXPECT_EQ(result.status, Status::StepSizeExhausted) << result.diagnostic;
    EXPECT_TRUE(result.diagnostic.contains("Segment 0 slot 2 (Z)")) << result.diagnostic;
}

TEST(EqmomPopulationEventsTest, HardCutGrossTrafficIsActiveByCountOrByMassEvenWithIdenticalEndpoints)
{
    // Both paths end with the same two atoms. Only the refined path
    // transports one of them across the cut before the bulk birth.
    for (const bool forward : {true, false})
    {
        SCOPED_TRACE(forward);
        const double cut = forward ? 1. : 1e-9;
        const double bulk = forward ? 1e-9 : 1.;
        const double n = forward ? 1e-14 : 1e-5;
        const double from = (forward ? .5 : 1.5) * cut, to = (forward ? 1.5 : .5) * cut;
        const auto schema = make_family({0., cut, inf}, {1, 2});
        const auto vacuum = initial(schema, 0., 0., {std::vector<double>(schema.total_moment_width())});
        const auto stages = [&](const CellSpeciesState&, double start, double duration)
        {
            auto events = batch(schema, duration);
            constexpr auto source = EqmomPhaseExchange::Dissolved;
            if (duration == 1.)
                events.birth_atoms = {{1., bulk, source}, {n, to, source}};
            else if (start == 0.)
                events.birth_atoms = {{2 * n, from, source}};
            else
            {
                events.growth = speeds(schema, {2 * (to - from)});
                events.birth_atoms = {{2., bulk, source}};
            }
            return events;
        };
        const auto result = eqmom_source_detail::advance_substepped(schema, vacuum.species, vacuum.population,
            batch(schema, 1.), {.relative_tolerance = .02, .absolute_moment_tolerance = 0., .max_halvings = 0}, stages);
        EXPECT_EQ(result.status, Status::StepSizeExhausted) << result.diagnostic;
        EXPECT_TRUE(result.diagnostic.contains("Comparison failed the gross crossing tolerance")) << result.diagnostic;
        EXPECT_TRUE(result.diagnostic.contains(forward ? "forward count" : "backward count")) << result.diagnostic;
        EXPECT_FALSE(result.diagnostic.contains("moment error")) << result.diagnostic;
    }
}

TEST(EqmomPopulationEventsTest, TightToleranceNarrowsTheTraceExemptionAndDiagnosticsIgnoreTraceErrors)
{
    const auto schema = make_family({0., 1., 2., inf});
    constexpr auto source = EqmomPhaseExchange::Dissolved;
    const EqmomBirthAtom bulk{1., 1.5, source}, tail{1e-14, .5, source};
    const auto normal = compare_births(schema, {bulk}, {bulk, tail});
    ASSERT_TRUE(normal.accepted()) << normal.diagnostic;
    EXPECT_EQ(normal.endpoint->moments.segment(schema, 0).front(), tail.number_per_s);
    const auto tight = compare_births(schema, {bulk}, {bulk, tail}, 1e-10);
    EXPECT_EQ(tight.status, Status::StepSizeExhausted) << tight.diagnostic;
    EXPECT_TRUE(tight.diagnostic.contains("at moment index 0.")) << tight.diagnostic;

    // A 100% trace mismatch must not hide the smaller active error in segment 1.
    const auto mixed = compare_births(schema, {bulk, tail}, {{1., 1.55, source}});
    EXPECT_EQ(mixed.status, Status::StepSizeExhausted) << mixed.diagnostic;
    EXPECT_TRUE(mixed.diagnostic.contains("at moment index 5.")) << mixed.diagnostic;
}

TEST(EqmomPopulationEventsTest, RestrictedMomentsRetainNarrowBetaWindowsAndFarGammaTails)
{
    constexpr double interval = 0x1p-20;
    const auto beta = eqmom_restricted_moments(EqmomKernelKind::Beta, {1., .4, 0., .2}, 1. - interval, 1.);
    const double beta_count = interval * interval * interval * std::fma(-3., interval, 4.);
    EXPECT_NEAR(beta[0], beta_count, 1e-11 * beta_count);

    const auto arcsine = eqmom_restricted_moments(EqmomKernelKind::Beta, {1., .5, 0., 1.}, 0., interval);
    const double arcsine_count = 2. * std::asin(std::sqrt(interval)) / std::acos(-1.);
    EXPECT_NEAR(arcsine[0], arcsine_count, 2e-13 * arcsine_count);

    constexpr double lower = 300.;
    const auto gamma = eqmom_restricted_moments(
        EqmomKernelKind::ShiftedGamma, {1., 1., 0., 1.}, lower, std::numeric_limits<double>::infinity());
    double moment = std::exp(-lower);
    const double density = moment;
    for (std::size_t k = 0; k < gamma.size(); ++k)
    {
        EXPECT_NEAR(gamma[k], moment, 2e-13 * moment);
        moment = std::fma(static_cast<double>(k + 1), moment, density * std::pow(lower, k + 1));
    }
}
} // namespace
} // namespace SimpleFluid::Reacting

namespace SimpleFluid::Reacting
{
namespace
{
TEST(EqmomPopulationEventsTest, AffineTravelAndClosedLowerTerminalHaveIndependentMassOracles)
{
    SourceTestCell cell;
    const auto atom = cell.mono(.75, 2.);
    auto batch = cell.batch();
    batch.growth.emplace();
    batch.growth->affine = {{10, 0., 1., .25}, {20, 0., .5, .25}};
    const auto grown = advance_eqmom_population(cell.schema, cell.species, atom, batch);
    ASSERT_TRUE(grown.accepted()) << grown.diagnostic;
    const double arrival = std::log1p(.25 * .25 / (1. + .25 * .75)) / .25;
    const double mass = 1. + (.5 + .25) * std::expm1(.25 * (1. - arrival)) / .25;
    EXPECT_NEAR(grown.endpoint->quadrature.points.front().physical_mass_kg, mass, 4e-14 * mass);
    EXPECT_NEAR(grown.crossings.front().forward_count, 1., 4e-14);

    const EqmomPopulationSchema closed(cell.catalog, cell.catalog->fingerprint(), "source-test", SourceTestPhase{}, 1.,
        {{9, 1.}}, {{.25, 2., EqmomKernelKind::Beta, 1, 2, 10}}, EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum,
        EqmomUpperBoundaryPolicy::FiniteOutletRequired);
    cell.species.set_amount(*cell.catalog, 9, SpeciesPhase::Dispersed, .5, closed.population());
    const EqmomPopulationState falling{1., eqmom_initialize_monodisperse(closed, 1., std::array{.5})};
    batch.family_fingerprint = closed.fingerprint();
    batch.growth->affine = {{10, 0., -.25, 0.}};
    const auto missing = advance_eqmom_population(closed, cell.species, falling, batch);
    EXPECT_EQ(missing.status, EqmomEventStatus::MissingBoundaryOutlet) << missing.diagnostic;
    batch.lower_outlet = EqmomReservoirExchange{"terminal"};
    const auto terminal = advance_eqmom_population(closed, cell.species, falling, batch);
    ASSERT_TRUE(terminal.accepted()) << terminal.diagnostic;
    EXPECT_NEAR(terminal.endpoint->population.number, 0., 4e-14);
    EXPECT_NEAR(terminal.endpoint->species.amount(*cell.catalog, 9, SpeciesPhase::Dissolved), 2.25, 4e-14);
}

TEST(EqmomPopulationEventsTest, ContinuousBirthAddsOnlyItsPositiveMeasureAndPairedMaterial)
{
    SourceTestCell cell;
    const EqmomPopulationState empty{0., eqmom_initialize_monodisperse(cell.schema, 0., std::array{0.})};
    auto batch = cell.batch(.5);
    batch.birth_kernels = {{0, {2., .5, 0., .5}, EqmomReservoirExchange{"nucleation"}}};
    const auto result = advance_eqmom_population(cell.schema, cell.species, empty, batch);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    const auto small = result.endpoint->moments.segment(cell.schema, 0);
    for (std::size_t k = 0; k < small.size(); ++k)
    {
        const double expected = 1. / static_cast<double>(k + 1);
        EXPECT_NEAR(small[k], expected, 4e-14 * expected);
    }
    EXPECT_NEAR(result.endpoint->species.amount(*cell.catalog, 9, SpeciesPhase::Dispersed, cell.schema.population()),
        .5, 4e-14);
    EXPECT_TRUE(result.replay.front()->predecessor_samples.empty());
}
} // namespace
} // namespace SimpleFluid::Reacting

namespace SimpleFluid::Reacting
{
namespace
{
using Kind = EqmomCoordinateKind;
constexpr auto cube = Kind::CubeRootPhysicalMass;
constexpr auto physical = Kind::PhysicalMass;
constexpr double source_roundoff = 4096 * std::numeric_limits<double>::epsilon();

Initial coordinate_initial(
    const EqmomPopulationSchema& kernel, double number, double kg, const EqmomExpandedMoments& moments)
{
    const auto& schema = kernel;
    CellSpeciesState stocks(schema.catalog());
    stocks.dispersedPopulations = {{schema.population(), {kg}}};
    stocks.set_amount(schema.catalog(), 7, Phase::Dissolved, 64.);
    return {stocks, {number, eqmom_pack_moments(kernel, number, std::array{kg}, moments)}};
}

Initial coordinate_atom(const EqmomPopulationSchema& kernel, double number, double kg)
{
    const auto& schema = kernel;
    const double total = kg * number;
    CellSpeciesState stocks(schema.catalog());
    stocks.dispersedPopulations = {{schema.population(), {total}}};
    stocks.set_amount(schema.catalog(), 7, Phase::Dissolved, 64.);
    return {stocks, {number, eqmom_initialize_monodisperse(kernel, number, std::array{total})}};
}

void near_source(double actual, double expected, double tolerance = 8 * source_roundoff)
{
    if (expected == 0)
        EXPECT_EQ(actual, 0.);
    else
        EXPECT_LE(std::abs(actual - expected) / std::abs(expected), tolerance);
}

void near_source(std::span<const double> actual, std::span<const double> expected, double tolerance)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t k = 0; k < actual.size(); ++k)
    {
        SCOPED_TRACE(k);
        near_source(actual[k], expected[k], tolerance);
    }
}

double integrate_simpson(double a, double b, unsigned n, auto integrand)
{
    Sum total;
    const double h = (b - a) / n;
    total += integrand(a);
    total += integrand(b);
    for (unsigned i = 1; i < n; ++i)
        total += (i % 2 ? 4 : 2) * integrand(a + i * h);
    return (h / 3) * total.value();
}

TEST(EqmomCoordinateSourceTest, PhysicalTranslationUsesDestinationMomentsAcrossCubicAndMixedCuts)
{
    constexpr double displacement = .25;
    constexpr double tolerance = 8e-10;
    double maximum_error = 0.;
    for (const auto receiver : {cube, physical})
    {
        SCOPED_TRACE(static_cast<int>(receiver));
        const auto schema = make_family({0., 1., 8.}, {2, receiver == cube ? 2u : 1u});
        const std::array kinds{cube, receiver};
        const auto kernel = eqmom_test::with_coordinates(schema, kinds);
        EqmomExpandedMoments original{{1., .5, 1. / 3., .25, .2}};
        original.moments.resize(schema.total_moment_width());
        const auto pre = coordinate_initial(kernel, 1., .25, original);
        auto input = batch(kernel, 1.);
        input.growth = speeds(schema, {displacement});
        const auto result = advance_eqmom_population(kernel, pre.species, pre.population, input, {tolerance / 4, 6});
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        const auto& next = *result.endpoint;
        const double front = std::cbrt(1. - displacement);
        near_source(result.crossings[0].forward_count, 1. - front, tolerance);
        near_source(result.crossings[0].backward_count, 0.);
        near_source(next.population.number, 1.);
        near_source(mass(schema, next), .25 + displacement);
        near_source(next.species.amount(schema.catalog(), 7, Phase::Dissolved), 64. - displacement);
        for (std::size_t r = 0; r < 2; ++r)
        {
            const auto moments = next.moments.segment(schema, r);
            for (unsigned k = 0; k < moments.size(); ++k)
            {
                SCOPED_TRACE(::testing::Message() << "segment " << r << ", order " << k);
                const auto function = [&](double x)
                {
                    const double kg = x * x * x + displacement;
                    const double y = r == 0 ? std::cbrt(kg) : receiver == cube ? std::cbrt(kg) - 1. : (kg - 1.) / 7.;
                    return std::pow(y, k);
                };
                const double a = r == 0 ? 0. : front, b = r == 0 ? front : 1.;
                const double reference = integrate_simpson(a, b, 4096, function);
                near_source(integrate_simpson(a, b, 2048, function), reference, tolerance / 16);
                near_source(moments[k], reference, tolerance);
                maximum_error = std::max(maximum_error, std::abs(moments[k] - reference) / reference);
            }
        }
        EXPECT_EQ(result.crossings[0].left_incidence.size(), 5u);
        EXPECT_EQ(result.crossings[0].right_incidence.size(), schema.moment_width(1));
        EXPECT_TRUE(eqmom_source_detail::crossing_mass_balances(kernel, result.crossings[0]));
        // A nonlinear transported-coordinate map needs a comparison rule.
        EXPECT_GT(result.replay[0]->donor_evaluations, result.replay[0]->allocations.size());
    }
    std::ostringstream metric;
    metric << std::scientific << maximum_error;
    testing::Test::RecordProperty("max_translation_moment_relative_error", metric.str());
}

TEST(EqmomCoordinateSourceTest, PhysicalAtomEntersAWideCubicSegmentInKg)
{
    const auto schema = make_family({.125, 1., 1e8}, {1, 2});
    constexpr std::array kinds{physical, cube};
    const auto kernel = eqmom_test::with_coordinates(schema, kinds);
    const auto pre = coordinate_atom(kernel, 1., .5);
    auto input = batch(kernel, 1.);
    input.growth = speeds(schema, {1e6});
    input.growth->counterpart = EqmomReservoirExchange{"feed"};
    const auto result = advance_eqmom_population(kernel, pre.species, pre.population, input);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    ASSERT_EQ(result.endpoint->quadrature.points.size(), 1u);
    EXPECT_EQ(result.endpoint->quadrature.points[0].segment_index, 1u);
    near_source(result.crossings[0].forward_count, 1.);
    near_source(result.endpoint->quadrature.points[0].physical_mass_kg, 1e6 + .5);
    const double local = (std::cbrt(1e6 + .5) - 1.) / (std::cbrt(1e8) - 1.);
    for (std::size_t k = 0; k < 5; ++k)
        near_source(result.endpoint->moments.segment(schema, 1)[k], std::pow(local, k));
}

TEST(EqmomCoordinateSourceTest, GammaDilationAndShrinkagePreserveFiveAnalyticMomentsAndHalfStepChronology)
{
    const auto schema = make_family({0., inf}, {2});
    constexpr std::array kinds{cube};
    const auto kernel = eqmom_test::with_coordinates(schema, kinds);
    EqmomExpandedMoments original{{1., .5, .3125, .234375, .205078125}};
    const auto pre = coordinate_initial(kernel, 1., original.moments[3], original);
    for (const double ratio : {.5, 2.})
    {
        SCOPED_TRACE(ratio);
        auto input = batch(kernel, 1.);
        input.growth = EqmomGrowthLaw{};
        input.growth->affine = {{0, 0., 0., 3 * std::log(ratio)}};
        // A zero refinement budget can only succeed along a certified local-affine route.
        const auto full = advance_eqmom_population(kernel, pre.species, pre.population, input, {2e-10, 0});
        ASSERT_TRUE(full.accepted()) << full.diagnostic;
        for (std::size_t k = 0; k < original.moments.size(); ++k)
            near_source(full.endpoint->moments.moments[k], original.moments[k] * std::pow(ratio, k), 2e-10);
        near_source(mass(schema, *full.endpoint), original.moments[3] * ratio * ratio * ratio, 2e-10);

        EqmomSubstepControls controls;
        controls.source = {2e-10, 0};
        controls.relative_tolerance = 1e-8;
        controls.absolute_moment_tolerance = 0;
        const auto steps = advance_eqmom_population_substepped(kernel, pre.species, pre.population, input, controls);
        ASSERT_TRUE(steps.accepted()) << steps.diagnostic;
        ASSERT_EQ(steps.replay.size(), 2u);
        for (std::size_t i = 0; i < steps.replay.size(); ++i)
        {
            near_source(steps.replay[i]->start_time_s, .5 * i);
            near_source(steps.replay[i]->duration_s, .5);
            if (i > 0)
                EXPECT_GT(steps.replay[i]->substep_id, steps.replay[i - 1]->substep_id);
        }
        near_source(steps.endpoint->moments.moments, full.endpoint->moments.moments, 2e-10);
        ++input.family_fingerprint;
        const auto failed = advance_eqmom_population_substepped(kernel, pre.species, pre.population, input, controls);
        EXPECT_FALSE(failed.accepted());
    }
}

TEST(EqmomCoordinateSourceTest, ThinTwoWayMixedCrossingKeepsGrossTrafficWhenNetIsZero)
{
    const auto schema = make_family({0., 1., 8.}, {2, 1});
    constexpr std::array kinds{cube, physical};
    const auto kernel = eqmom_test::with_coordinates(schema, kinds);
    constexpr double start = 1. - 0x1p-12, speed = 0x1p-10;
    const auto pre = coordinate_atom(kernel, 1., start);
    auto input = batch(kernel, 1.);
    input.growth.emplace();
    input.growth->time_breaks_s = {.5};
    input.growth->rate = [](double, std::uint32_t, double time) { return time < .5 ? speed : -speed; };
    const auto result = advance_eqmom_population(kernel, pre.species, pre.population, input);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    near_source(result.crossings[0].forward_count, 1.);
    near_source(result.crossings[0].backward_count, 1.);
    EXPECT_EQ(result.crossings[0].net_count, 0.);
    EXPECT_TRUE(eqmom_source_detail::crossing_mass_balances(kernel, result.crossings[0]));
    ASSERT_EQ(result.endpoint->quadrature.points.size(), 1u);
    near_source(result.endpoint->quadrature.points[0].physical_mass_kg, start);
    ASSERT_EQ(result.replay.front()->allocations.size(), 2u);
    near_source(result.replay.front()->allocations[0].product_mass_kg, start + .5 * speed);
    near_source(result.replay.front()->allocations[1].product_mass_kg, start);
}

TEST(EqmomCoordinateSourceTest, MixedCoalescenceCertifiesSameBinSymmetryAndUnlikeDonors)
{
    const auto schema = make_family({0., 1., 9.}, {2, 1});
    constexpr std::array kinds{cube, physical};
    const auto kernel = eqmom_test::with_coordinates(schema, kinds);
    const auto same = coordinate_atom(kernel, 2., .75);
    auto input = batch(kernel, 1.);
    input.coalescence.constant = .5;
    const auto same_bin = advance_eqmom_population(kernel, same.species, same.population, input);
    ASSERT_TRUE(same_bin.accepted()) << same_bin.diagnostic;
    ASSERT_EQ(same_bin.endpoint->quadrature.points.size(), 1u);
    near_source(same_bin.endpoint->quadrature.points[0].physical_mass_kg, 1.5);
    near_source(same_bin.replay[0]->coalescence_count, 1.);

    const double x = std::cbrt(.5), y = (2.5 - 1.) / 8.;
    const auto unlike = coordinate_initial(kernel, 2., 3., {{1., x, x * x, .5, .5 * x, 1., y, y * y}});
    input.coalescence.constant = 0;
    input.coalescence.support_bound = .5;
    input.coalescence.kernel = [](double a, double b) { return (a < 1.) != (b < 1.) ? .5 : 0.; };
    const auto split = advance_eqmom_population(kernel, unlike.species, unlike.population, input);
    ASSERT_TRUE(split.accepted()) << split.diagnostic;
    near_source(split.endpoint->population.number, 1.5);
    near_source(split.replay[0]->coalescence_count, .5);
    near_source(mass(schema, *split.endpoint), 3.);
    const auto target = split.endpoint->moments.segment(schema, 1);
    for (std::size_t k = 0; k < target.size(); ++k)
        near_source(target[k], .5 * (std::pow(y, k) + std::pow(.25, k)));
}

Initial two_segment_collision_stock(const EqmomPopulationSchema& schema, double small_count, double large_count)
{
    // Dirac donors at 0.5 and 2 kg in the sections [0,1) and [1,infinity).
    return initial(schema, small_count + large_count, .5 * small_count + 2. * large_count,
        {{small_count, .5 * small_count, .25 * small_count, large_count, large_count, large_count}});
}

TEST(EqmomSegmentPairBoundsTest, TraceDonorsReserveOnlyTheirOccupiedPartnerCounts)
{
    const auto schema = make_family({0., 1., inf});
    constexpr double trace_count = 1e-51;
    const auto pre = two_segment_collision_stock(schema, 1., trace_count);
    auto events = batch(schema, 1.);
    events.bulk_volume_m3 = 2.;
    events.coalescence.kernel = [](double x, double y) { return (x < 1.) != (y < 1.) ? .125 : 0.; };
    events.coalescence.support_bound = 4.;
    events.coalescence.segment_pair_bound = [](const auto&, std::size_t r, std::size_t s)
    {
        return r != s ? .25 : r == 0 ? 0. : 4.;
    };

    const auto result = advance_eqmom_population(schema, pre.species, pre.population, events);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    ASSERT_EQ(result.replay.size(), 1u);
    const auto& record = *result.replay.front();
    const double mergers = .0625 * trace_count;
    near_source(record.coalescence_count, mergers);
    const auto trace = result.endpoint->moments.segment(schema, 1);
    // The product replaces one trace parent and raises its local mass from 1 to 1.5.
    near_source(trace[0], trace_count);
    near_source(trace[1], trace_count + .5 * mergers);
    near_source(trace[2], trace_count + 1.25 * mergers);
    EXPECT_EQ(result.endpoint->species.dispersedPopulations.front().amounts,
        pre.species.dispersedPopulations.front().amounts);

    events.coalescence.segment_pair_bound = {};
    const auto scalar = advance_eqmom_population(schema, pre.species, pre.population, events);
    ASSERT_EQ(scalar.status, Status::CountDonorOverdraw) << scalar.diagnostic;
    ASSERT_TRUE(scalar.shortfall);
    near_source(scalar.shortfall->requested, 2.);
    events.coalescence.support_bound = .25;
    events.coalescence.occupied_bound = [](const auto&, std::size_t highest) { return highest == 0 ? .25 : 4.; };
    const auto dynamic_scalar = advance_eqmom_population(schema, pre.species, pre.population, events);
    ASSERT_EQ(dynamic_scalar.status, Status::CountDonorOverdraw) << dynamic_scalar.diagnostic;
    ASSERT_TRUE(dynamic_scalar.shortfall);
    near_source(dynamic_scalar.shortfall->requested, 2.);

    events.coalescence.occupied_bound = {};
    const auto tight_scalar = advance_eqmom_population(schema, pre.species, pre.population, events);
    ASSERT_TRUE(tight_scalar.accepted()) << tight_scalar.diagnostic;
    near_source(tight_scalar.replay.front()->coalescence_count, mergers);
    near_source(tight_scalar.endpoint->moments.segment(schema, 1), trace, source_roundoff);
}

TEST(EqmomSegmentPairBoundsTest, TraceDonorRejectsAFullOrExcessiveReservation)
{
    const auto schema = make_family({0., 1., inf});
    const auto pre = two_segment_collision_stock(schema, 1., 1e-51);
    for (const double rate : {2., 2.5})
    {
        SCOPED_TRACE(rate);
        auto events = batch(schema, 1.);
        events.bulk_volume_m3 = 2.;
        std::size_t kernel_calls = 0;
        events.coalescence.kernel = [&](double x, double y)
        {
            ++kernel_calls;
            return (x < 1.) != (y < 1.) ? rate : 0.;
        };
        events.coalescence.segment_pair_bound = [rate](const auto&, std::size_t r, std::size_t s)
        { return r != s ? rate : 0.; };

        const auto failed = advance_eqmom_population(schema, pre.species, pre.population, events);
        ASSERT_EQ(failed.status, Status::CountDonorOverdraw) << failed.diagnostic;
        ASSERT_TRUE(failed.shortfall);
        EXPECT_EQ(failed.shortfall->segment, 1u);
        EXPECT_EQ(failed.shortfall->available, 1.);
        near_source(failed.shortfall->requested, .5 * rate);
        EXPECT_EQ(kernel_calls, 0u);
        EXPECT_FALSE(failed.endpoint);
        EXPECT_TRUE(failed.replay.empty());
    }
}

TEST(EqmomSegmentPairBoundsTest, FullSumOfThirdsRejectsBeforeSampling)
{
    const auto schema = make_family({0., 1., inf});
    const auto input = two_segment_collision_stock(schema, 1., 2.);
    auto events = batch(schema, 1.);
    events.bulk_volume_m3 = 3.;
    events.coalescence.segment_pair_bound = [](const auto&, std::size_t, std::size_t) { return 1.; };
    events.coalescence.kernel = [](double, double)
    {
        ADD_FAILURE() << "A full reservation must reject before sampling.";
        return 0.;
    };
    const auto result = advance_eqmom_population(schema, input.species, input.population, events);
    EXPECT_EQ(result.status, Status::CountDonorOverdraw);
    EXPECT_TRUE(result.replay.empty());
}

TEST(EqmomSegmentPairBoundsTest, SecondaryWithdrawalScalesTheWholeFraction)
{
    const auto schema = make_family({0., 1., inf});
    constexpr double n = 0x1p-51;
    const auto input = two_segment_collision_stock(schema, n, 0.);
    auto events = batch(schema, 0x1p1000);
    events.bulk_volume_m3 = 0x1p-50;
    events.collision_measure = EqmomCollisionMeasure::Secondary;
    for (const bool custom_kernel : {false, true})
    {
        SCOPED_TRACE(custom_kernel);
        if (custom_kernel)
        {
            events.coalescence = {};
            events.coalescence.kernel = [](double, double) { return 0x1p-1000; };
            events.coalescence.segment_pair_bound = [](const auto&, std::size_t, std::size_t) { return 0x1p-1000; };
        }
        else
            events.coalescence.constant = 0x1p-1000;
        const auto result = advance_eqmom_population(schema, input.species, input.population, events);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        EXPECT_EQ(result.replay.front()->coalescence_count, n / 4.);
        EXPECT_EQ(result.endpoint->population.number, 3. * n / 4.);
    }
}

TEST(EqmomSegmentPairBoundsTest, SecondaryTraceDonorUsesActualPartnerRatesWithoutSubdividing)
{
    const auto schema = make_family({0., 1., 2., inf});
    constexpr double dominant = 0x1p33, trace = 0x1p-106, rate = 0x1p-50;
    const auto pre = initial(schema, dominant, .5 * dominant,
        {{dominant, .5 * dominant, .25 * dominant, 0., 0., 0., trace, 2. * trace, 4. * trace}});
    auto events = batch(schema, 1.);
    std::size_t calls = 0;
    events.coalescence.kernel = [&](double x, double y)
    {
        ++calls;
        return (x < 1.) != (y < 1.) ? rate : 0.;
    };
    events.coalescence.segment_pair_bound = [](const auto&, std::size_t r, std::size_t s)
    { return r == 0 && s == 0 ? 0. : 1.; };

    const auto continuous = advance_eqmom_population(schema, pre.species, pre.population, events);
    ASSERT_EQ(continuous.status, Status::CountDonorOverdraw) << continuous.diagnostic;
    ASSERT_TRUE(continuous.shortfall);
    EXPECT_EQ(continuous.shortfall->segment, 2u);
    EXPECT_FALSE(continuous.shortfall->sample);
    EXPECT_EQ(calls, 0u);

    events.collision_measure = EqmomCollisionMeasure::Secondary;
    EqmomSubstepControls controls;
    controls.absolute_moment_tolerance = 0.;
    controls.max_halvings = 0;
    const auto result = advance_eqmom_population_substepped(schema, pre.species, pre.population, events, controls);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    EXPECT_EQ(result.attempted_steps, 3u);
    EXPECT_EQ(result.refinements, 0u);
    ASSERT_EQ(result.replay.size(), 2u);
    const double mergers = (rate * dominant) * trace;
    for (const auto& step : result.replay)
        near_source(step->coalescence_count, .5 * mergers);
    near_source(result.endpoint->moments.segment(schema, 2).front(), trace);
    EXPECT_EQ(result.endpoint->species.dispersedPopulations.front().amounts,
        pre.species.dispersedPopulations.front().amounts);
}

TEST(EqmomSegmentPairBoundsTest, SecondaryRejectsJointOverdrawBeforeEvaluatingDaughters)
{
    const auto schema = make_family({0., 1., inf});
    const auto pre = two_segment_collision_stock(schema, 4., 2.);
    auto events = batch(schema, 1.);
    events.collision_measure = EqmomCollisionMeasure::Secondary;
    events.coalescence.kernel = [](double x, double y) { return (x < 1.) != (y < 1.) ? .125 : 0.; };
    events.coalescence.support_bound = .125;
    for (const double split : {.5, .625})
    {
        SCOPED_TRACE(split);
        events.breakup = EqmomBreakupLaw{[=](double x, auto) { return x < 1. ? .125 : split; }, {1., 1.},
            [](double, double, auto)
            {
                ADD_FAILURE() << "No breakup allocation may be planned until all donors pass joint reservation.";
                return 1.;
            },
            {}};
        const auto result = advance_eqmom_population(schema, pre.species, pre.population, events);
        ASSERT_EQ(result.status, Status::CountDonorOverdraw) << result.diagnostic;
        ASSERT_TRUE(result.shortfall);
        EXPECT_EQ(result.shortfall->segment, 1u);
        EXPECT_EQ(result.shortfall->sample, 1u);
        EXPECT_EQ(result.shortfall->available, 2.);
        EXPECT_EQ(result.shortfall->requested, 2. * (.5 + split));
        EXPECT_FALSE(result.endpoint);
        EXPECT_TRUE(result.replay.empty());
    }
}

TEST(EqmomSegmentPairBoundsTest, SecondaryRequiresFiniteNonnegativeAndExactlySymmetricRates)
{
    const auto schema = make_family({0., 1., inf});
    const auto pre = two_segment_collision_stock(schema, 1., 1.);
    auto events = batch(schema, .125);
    events.collision_measure = EqmomCollisionMeasure::Secondary;
    events.coalescence.support_bound = .25;
    for (const double bad : {-1., inf, std::numeric_limits<double>::quiet_NaN(), std::nextafter(.125, .25)})
    {
        SCOPED_TRACE(bad);
        events.coalescence.kernel = [=](double x, double y) { return x < y ? bad : .125; };
        const auto result = advance_eqmom_population(schema, pre.species, pre.population, events);
        EXPECT_EQ(result.status, Status::InvalidInput) << result.diagnostic;
        EXPECT_FALSE(result.endpoint);
        EXPECT_TRUE(result.replay.empty());
    }
}

TEST(EqmomSegmentPairBoundsTest, SecondaryFallbackUsesBothNodeMaximaAndIntersectsFinitePrefixes)
{
    namespace Events = eqmom_event_detail;
    const auto schema = make_family({0., 1., inf}, {1, 2});
    // A unit atom at 1/2 kg and two half-count tail atoms at 2 and 4 kg.
    const EqmomExpandedMoments moments{{1., .5, .25, 1., 2., 5., 14., 41.}};
    const auto inversion = invert_eqmom_moments(schema, moments);
    ASSERT_TRUE(inversion.valid());
    auto rule = build_eqmom_quadrature(schema, moments, inversion);
    ASSERT_EQ(rule.segment(1).size(), 2u);
    const auto largest = std::ranges::max(rule.segment(1), {}, &EqmomSecondaryPoint::physical_mass_kg).physical_mass_kg;
    near_source(largest, 4.);
    const std::vector moles{3.5};
    const Events::Frozen frozen{moles, moments, inversion, rule, 3.5, 2.};
    const EqmomSourceControls controls;
    auto events = batch(schema, .25);
    events.collision_measure = EqmomCollisionMeasure::Secondary;
    auto& law = events.coalescence;
    law.kernel = [](double, double) { return 0.; };
    law.segment_pair_bound = [](const auto&, std::size_t r, std::size_t s) -> std::optional<double>
    { return r == 0 && s == 0 ? std::optional{.25} : std::nullopt; };
    std::vector<std::pair<double, double>> calls;
    law.mass_pair_bound = [&](double a, double b)
    {
        calls.emplace_back(a, b);
        return a == b ? 1. : .5;
    };
    for (const bool capped_prefix : {false, true})
    {
        calls.clear();
        law.occupied_bound = [=](const auto&, std::size_t r) -> std::optional<double>
        {
            if (r == 0)
                return .125;
            return capped_prefix ? std::optional{.75} : std::nullopt;
        };
        Events::SourceWork work(schema, events, controls, frozen, false, nullptr, {});
        Events::certify_support(work);
        EXPECT_EQ(calls, (std::vector<std::pair<double, double>>{{.5, largest}, {largest, .5}, {largest, largest}}));
        EXPECT_EQ(work.coalescence_pair_bounds[0], (std::vector<double>{.125, .5}));
        EXPECT_EQ(work.coalescence_pair_bounds[1], (std::vector<double>{.5, capped_prefix ? .75 : 1.}));
        EXPECT_TRUE(work.coalescence_pair_fractions.empty());
    }

    // An occupied label without a valid secondary rule cannot borrow another label's maximum.
    for (const double bad : {0., -1., inf, std::numeric_limits<double>::quiet_NaN()})
    {
        rule.points.back().physical_mass_kg = bad;
        Events::SourceWork work(schema, events, controls, frozen, false, nullptr, {});
        EXPECT_THROW(Events::certify_support(work), Events::Failure);
    }
    rule.points.resize(1);
    Events::SourceWork missing(schema, events, controls, frozen, false, nullptr, {});
    EXPECT_THROW(Events::certify_support(missing), Events::Failure);
}

TEST(EqmomSegmentPairBoundsTest, SecondaryFallbackRejectsMissingInvalidOrUnderstatedCertificates)
{
    const auto schema = make_family({0., 1., inf});
    const auto pre = two_segment_collision_stock(schema, 1., 1.);
    auto events = batch(schema, .125);
    auto& law = events.coalescence;
    law.kernel = [](double, double) { return .25; };
    law.segment_pair_bound = [](const auto&, std::size_t r, std::size_t s) -> std::optional<double>
    { return r == 0 && s == 0 ? std::optional{.25} : std::nullopt; };
    const auto reject = [&](Status status)
    {
        const auto result = advance_eqmom_population(schema, pre.species, pre.population, events);
        EXPECT_EQ(result.status, status) << result.diagnostic;
        EXPECT_FALSE(result.endpoint);
        EXPECT_TRUE(result.replay.empty());
    };
    law.mass_pair_bound = [](double, double) { return .25; };
    reject(Status::SupportViolation); // A discrete certificate cannot authorize continuous cubature.
    events.collision_measure = EqmomCollisionMeasure::Secondary;
    law.mass_pair_bound = {};
    reject(Status::SupportViolation);
    for (const double bad : {-1., inf, std::numeric_limits<double>::quiet_NaN()})
    {
        law.mass_pair_bound = [=](double, double) { return bad; };
        reject(Status::SupportViolation);
        law.mass_pair_bound = [](double, double) { return .25; };
        law.occupied_bound = [=](const auto&, std::size_t r) { return r == 0 ? .25 : bad; };
        reject(Status::SupportViolation);
        law.occupied_bound = {};
    }
    law.mass_pair_bound = [](double a, double b) { return a < b ? .25 : .5; };
    reject(Status::InvalidInput);
    law.mass_pair_bound = [](double, double) { return .125; };
    reject(Status::InvalidInput);
    law.mass_pair_bound = [](double, double) { return 4.; };
    const auto accepted = advance_eqmom_population(schema, pre.species, pre.population, events);
    ASSERT_TRUE(accepted.accepted()) << accepted.diagnostic;
    near_source(accepted.replay.front()->coalescence_count, .0625);
}

TEST(EqmomSegmentPairBoundsTest, SecondaryCorrectorRechecksActualWithdrawalsFromNewTailDonors)
{
    const auto schema = make_family({0., 1., inf});
    const auto pre = dirac(schema, .75);
    auto events = batch(schema, 1.);
    events.collision_measure = EqmomCollisionMeasure::Secondary;
    events.film = EqmomImplicitFilm{7, 1., [](const auto&, auto)
        {
            ADD_FAILURE() << "Film may run only after the collision corrector passes.";
            return EqmomFilmValues{0., 1., 0.};
        }};
    events.coalescence.kernel = [](double x, double y)
    {
        if ((x < 1.) != (y < 1.))
            return 3.;
        return x < 1. ? .5 : 0.;
    };
    events.coalescence.segment_pair_bound = [](const auto&, std::size_t, std::size_t) { return 4.; };

    // The first Euler step creates 1/8 new tail donors and leaves 3/4
    // of the original donors. Their cross rate gives the tail a 9/8 debit.
    const auto result = advance_eqmom_population(schema, pre.species, pre.population, events);
    EXPECT_EQ(result.status, Status::CountDonorOverdraw) << result.diagnostic;
    EXPECT_TRUE(result.diagnostic.starts_with("First collision"));
    ASSERT_TRUE(result.shortfall);
    EXPECT_EQ(result.shortfall->segment, 1u);
    EXPECT_EQ(result.shortfall->sample, 1u);
    EXPECT_EQ(result.shortfall->available, .125);
    EXPECT_EQ(result.shortfall->requested, .125 * 1.125);
    EXPECT_FALSE(result.endpoint);
    EXPECT_TRUE(result.replay.empty());
}

TEST(EqmomSegmentPairBoundsTest, SecondaryCorrectorRecertifiesTheShiftedTailBeforeSampling)
{
    const auto schema = make_family({0., 1., inf}, {1, 2});
    const auto pre = dirac(schema, 2.);
    auto events = batch(schema, 1.);
    events.collision_measure = EqmomCollisionMeasure::Secondary;
    events.film = EqmomImplicitFilm{7, 1., [](const auto&, auto) { return EqmomFilmValues{0., 1., 0.}; }};
    events.coalescence.segment_pair_bound = [](const auto&, std::size_t, std::size_t) { return std::nullopt; };
    std::vector<double> maxima;
    events.coalescence.mass_pair_bound = [&](double x, double y)
    {
        EXPECT_EQ(x, y);
        maxima.push_back(x);
        return x > 3. ? inf : .25;
    };
    events.coalescence.kernel = [](double x, double y)
    {
        EXPECT_EQ(x, 2.);
        EXPECT_EQ(y, 2.);
        return .25;
    };
    const auto result = advance_eqmom_population(schema, pre.species, pre.population, events);
    EXPECT_EQ(result.status, Status::SupportViolation) << result.diagnostic;
    EXPECT_TRUE(result.diagnostic.starts_with("First collision"));
    EXPECT_FALSE(result.endpoint);
    EXPECT_TRUE(result.replay.empty());
    ASSERT_EQ(maxima.size(), 2u);
    near_source(maxima[0], 2.);
    near_source(maxima[1], 4.);
}

TEST(EqmomSegmentPairBoundsTest, RejectsMissingMalformedAndViolatedOccupiedCertificates)
{
    const auto schema = make_family({0., 1., inf});
    const auto pre = two_segment_collision_stock(schema, 1., 1e-51);
    enum class Defect
    {
        Missing,
        Asymmetric,
        Negative,
        Nonfinite,
        Understated
    };
    for (const auto defect :
        {Defect::Missing, Defect::Asymmetric, Defect::Negative, Defect::Nonfinite, Defect::Understated})
    {
        SCOPED_TRACE(static_cast<int>(defect));
        auto events = batch(schema, 1.);
        std::size_t kernel_calls = 0;
        events.coalescence.kernel = [&](double x, double y)
        {
            ++kernel_calls;
            return (x < 1.) != (y < 1.) ? .25 : 0.;
        };
        events.coalescence.support_bound = .5;
        events.coalescence.segment_pair_bound = [defect](
                                                    const auto&, std::size_t r, std::size_t s) -> std::optional<double>
        {
            if (r == s)
                return .25;
            switch (defect)
            {
                case Defect::Missing:
                    return std::nullopt;
                case Defect::Asymmetric:
                    return r < s ? .25 : .5;
                case Defect::Negative:
                    return -.25;
                case Defect::Nonfinite:
                    return inf;
                case Defect::Understated:
                    return .125;
            }
            return std::nullopt;
        };

        const auto failed = advance_eqmom_population(schema, pre.species, pre.population, events);
        const auto status = defect == Defect::Asymmetric || defect == Defect::Understated ? Status::InvalidInput
                                                                                          : Status::SupportViolation;
        EXPECT_EQ(failed.status, status) << failed.diagnostic;
        EXPECT_EQ(kernel_calls > 0, defect == Defect::Understated);
        EXPECT_FALSE(failed.endpoint);
        EXPECT_TRUE(failed.replay.empty());
    }
}

TEST(EqmomCoordinateSourceTest, TinyBreakupAndPairCountsKeepDestinationFourthOrdersInTheComparison)
{
    // A uniform donor on [0,1] has a small daughter at x / 2^14.
    // Two such donors have a product at (x+y-1) / 2^14 above the cut.
    // The event counts are normal, while these fourth orders are subnormal.
    const auto schema = make_family({0., 1., 16385.}, {2, 2});
    for (bool pairs : {false, true})
    {
        SCOPED_TRACE(pairs);
        const double count = pairs ? 0x1p-500 : 0x1p-1000;
        auto moments = uniform_moments(schema, 0., 1.);
        for (auto& value : moments.moments)
            value *= count;
        const auto inversion = invert_eqmom_moments(schema, moments);
        ASSERT_TRUE(inversion.valid());
        const auto rule = build_eqmom_quadrature(schema, moments, inversion);
        const std::vector moles{count / 2};
        const eqmom_event_detail::Frozen frozen{moles, moments, inversion, rule, count / 2, count};
        auto events = batch(schema, 1.);
        if (pairs)
            events.coalescence.constant = .5;
        else
            events.breakup = EqmomBreakupLaw{[](double, std::uint32_t) { return .5; }, {.5, .5}, {}, {{0x1p-14, 1.}}};
        const double fourth = pairs ? count * count * 0x1p-56 / 120 : count * 0x1p-56 / 10;
        ASSERT_EQ(std::fpclassify(fourth), FP_SUBNORMAL);
        const EqmomSourceControls controls{.max_panel_refinements = 1};
        eqmom_event_detail::SourceWork work{schema, events, controls, frozen, false, nullptr, {}};
        try
        {
            eqmom_event_detail::integrate_donors(work);
            eqmom_event_detail::integrate_pairs(work);
        }
        catch (const eqmom_event_detail::Failure& failure)
        {
            ADD_FAILURE() << failure.message;
            continue;
        }
        if (pairs)
        {
            near_source(work.coalesced.value(), count * count / 4);
            near_source(work.created[schema.moment_offset(1)].value(), count * count / 8);
        }
        else
        {
            near_source(work.broken.value(), count / 2);
            near_source(work.created[0].value(), count);
        }
    }
}

TEST(EqmomCoordinateSourceTest, ContinuousCubicPairUsesAnalyticDiagonalVolumeAndMixedDestinationOrders)
{
    const auto schema = make_family({0., 1., 9.}, {2, 1});
    constexpr std::array kinds{cube, physical};
    const auto kernel = eqmom_test::with_coordinates(schema, kinds);
    constexpr double frequency = .25;
    const auto pre = coordinate_initial(kernel, 1., .25, {{1., .5, 1. / 3., .25, .2, 0., 0., 0.}});
    auto input = batch(kernel, 1.);
    input.coalescence.constant = frequency;
    const auto result = advance_eqmom_population(kernel, pre.species, pre.population, input, {1e-7, 3});
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    constexpr double events = frequency / 2;
    near_source(result.replay[0]->coalescence_count, events, 2e-7);
    near_source(mass(schema, *result.endpoint), .25);
    near_source(result.endpoint->population.number, 1 - events);
    // The donor is uniform on roots x,y in [0,1]. For z=x³+y³<1,
    // the first-quadrant superellipse volume is C*z^(2/3).
    const double g = std::tgamma(4. / 3.), c = (g * g) / std::tgamma(5. / 3.);
    const auto below = [c](std::size_t k) { return c * 2 / (k + 2); };
    const double above_count = 1 - below(0);
    const double above_first = .5 - below(3);
    const double above_second = (2. / 7 + .125) - below(6);
    const auto left = result.endpoint->moments.segment(schema, 0);
    for (std::size_t k = 0; k < left.size(); ++k)
        near_source(left[k], (1 - frequency) / (k + 1) + events * below(k), 2e-7);
    const std::array expected{events * above_count, events * (above_first - above_count) / 8,
        events * (above_second - 2 * above_first + above_count) / 64};
    near_source(result.endpoint->moments.segment(schema, 1), expected, 2e-7);
}

TEST(EqmomCoordinateSourceTest, DaughterRefinementFindsFourthMomentMissedByParentFractionChecks)
{
    constexpr double cut = 1.875, parent = 2., tolerance = 2e-12;
    const auto schema = make_family({0., cut, cut + 1.}, {2, 1});
    constexpr std::array kinds{cube, physical};
    const auto kernel = eqmom_test::with_coordinates(schema, kinds);
    const auto pre = coordinate_atom(kernel, 1., parent);
    auto input = batch(kernel, 1.);
    input.breakup = EqmomBreakupLaw{
        [](double, std::uint32_t) { return 1.; }, {1., 1.}, [](double, double, std::uint32_t) { return 1.; }, {}};

    // Reproduce the former, untransformed fine Gauss panels. Both labeled
    // fraction marginals are polynomials of degree <=4, but the receiving
    // cube-root fourth moment is proportional to eta^(4/3).
    constexpr std::array z{.1834346424956498, .5255324099163290, .7966664774136267, .9602898564975363};
    constexpr std::array w{.3626837833783620, .3137066458778873, .2223810344533745, .1012285362903763};
    std::array<Sum, 9> old;
    Sum old_destination;
    const std::array bounds{0., 1. - cut / parent, cut / parent, 1.};
    for (std::size_t i = 1; i < bounds.size(); ++i)
        for (const auto [a, b] : {std::pair{bounds[i - 1], std::midpoint(bounds[i - 1], bounds[i])},
                 std::pair{std::midpoint(bounds[i - 1], bounds[i]), bounds[i]}})
            for (std::size_t j = 0; j < z.size(); ++j)
                for (const double sign : {-1., 1.})
                {
                    const double h = .5 * (b - a), eta = std::midpoint(a, b) + sign * h * z[j];
                    for (unsigned k = 0; k <= 4; ++k)
                        old[k] += h * w[j] * std::pow(eta, k);
                    for (unsigned k = 1; k <= 4; ++k)
                        old[k + 4] += h * w[j] * std::pow(1 - eta, k);
                    for (const double kg : {parent * eta, parent * (1 - eta)})
                        if (kg < cut)
                            old_destination += h * w[j] * std::pow(std::cbrt(kg / cut), 4);
                }
    for (unsigned k = 0; k <= 4; ++k)
        near_source(old[k].value(), 1. / (k + 1), tolerance);
    for (unsigned k = 1; k <= 4; ++k)
        near_source(old[k + 4].value(), 1. / (k + 1), tolerance);
    const double fourth = 6 * cut / (parent * 7);
    EXPECT_GT(std::abs(old_destination.value() - fourth) / fourth, tolerance);

    const auto refined = advance_eqmom_population(kernel, pre.species, pre.population, input, {tolerance, 8});
    ASSERT_TRUE(refined.accepted()) << refined.diagnostic;
    near_source(refined.endpoint->population.number, 2.);
    near_source(mass(schema, *refined.endpoint), parent);
    for (std::size_t k = 0; k < 5; ++k)
        near_source(refined.endpoint->moments.segment(schema, 0)[k], 6 * cut / (parent * (k + 3)), 8 * tolerance);
    for (std::size_t k = 0; k < 3; ++k)
        near_source(refined.endpoint->moments.segment(schema, 1)[k],
            (2 / parent) * std::pow(parent - cut, k + 1) / (k + 1), 8 * tolerance);

    input.breakup->daughter_density = {};
    input.breakup->daughters = {{.015625, 1.}};
    const auto discrete = advance_eqmom_population(kernel, pre.species, pre.population, input);
    ASSERT_TRUE(discrete.accepted()) << discrete.diagnostic;
    ASSERT_EQ(discrete.endpoint->quadrature.points.size(), 2u);
    EXPECT_EQ(discrete.endpoint->quadrature.points[0].segment_index, 0u);
    EXPECT_EQ(discrete.endpoint->quadrature.points[1].segment_index, 1u);
    near_source(discrete.endpoint->quadrature.points[0].physical_mass_kg, .03125);
    near_source(discrete.endpoint->quadrature.points[1].physical_mass_kg, 1.96875);
}

TEST(EqmomCoordinateSourceTest, CubicBirthExpectationAndDisappearanceBalanceIndependentLedgers)
{
    const auto schema = make_family({0., 1., 9.}, {2, 1});
    constexpr std::array kinds{cube, physical};
    const auto kernel = eqmom_test::with_coordinates(schema, kinds);
    const auto pre = coordinate_atom(kernel, 1., 2.);
    auto events = batch(kernel, 1.);
    events.disappearance = EqmomDisappearanceLaw{
        [](double, std::uint32_t tag) { return tag == 1 ? 1. : 0.; }, {0., 1.}, EqmomPhaseExchange::Dissolved};
    events.birth_kernels = {{0, {1., .5, 9., .5}, EqmomReservoirExchange{"birth"}}};
    const auto result = advance_eqmom_population(kernel, pre.species, pre.population, events);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    // Uniform x on [0,1]. The deliberately unrelated supplied kg mean 9
    // carries no material authority. E[m] = E[x^3] = 1/4.
    for (std::size_t k = 0; k < 5; ++k)
        near_source(result.endpoint->moments.segment(schema, 0)[k], 1. / (k + 1));
    near_source(mass(schema, *result.endpoint), .25);
    near_source(result.endpoint->species.amount(schema.catalog(), 7, Phase::Dissolved), 66.);
    Sum born, removed;
    for (const auto& entry : result.replay[0]->allocations)
        if (entry.kind == EqmomAllocationKind::Birth)
            born += entry.family_mole_change.at(0);
        else if (entry.kind == EqmomAllocationKind::Disappearance)
            removed += entry.family_mole_change.at(0);
    near_source(born.value(), .25);
    near_source(removed.value(), -2.);
}

TEST(EqmomCoordinateSourceTest, SubstepsReduceCertifiedBetaBeforeTheNextReplayPredecessor)
{
    constexpr double cut = 1., width = .001, rare = 0x1p-10, separation = 0x1p-6;
    constexpr std::array coordinates{cube, physical};
    const auto schema = eqmom_test::with_coordinates(make_family({0., cut, inf}, {2, 1}, {}, 4), coordinates,
        EqmomClosureVersions{.inversion = EqmomInversionVersion::StrictCentered});
    const auto pre = coordinate_atom(schema, 0., 0.);
    auto births = batch(schema, 1.);
    for (const auto [count, mean] :
        {std::pair{rare, .6 - (1 - rare) * separation}, std::pair{1 - rare, .6 + rare * separation}})
    {
        const double mass = cut * mean * (mean + width) * (mean + 2 * width) / ((1 + width) * (1 + 2 * width));
        births.birth_kernels.push_back(make_eqmom_beta_birth_for_mean_mass(
            schema, count, mass, {EqmomBetaBirthWidthBasis::AbsoluteLocal, width}, EqmomPhaseExchange::Dissolved));
    }
    const auto born = advance_eqmom_population(schema, pre.species, pre.population, births);
    ASSERT_TRUE(born.accepted()) << born.diagnostic;
    const auto& stock = *born.endpoint;
    ASSERT_EQ(invert_eqmom_moments(schema, stock.moments).segments[0].status, EqmomInversionStatus::TwoKernels);
    const auto interval = batch(schema, 1.);
    EqmomSubstepControls controls;
    const auto original =
        advance_eqmom_population_substepped(schema, stock.species, stock.population, interval, controls);
    ASSERT_TRUE(original.accepted()) << original.diagnostic;
    ASSERT_EQ(original.replay.size(), 2u);
    EXPECT_EQ(original.endpoint->moments.moments, stock.moments.moments);
    EXPECT_FALSE(original.replay.front()->beta_reduction);

    controls.beta_reduction = EqmomBetaReductionPolicy::qualification();
    const auto reduced =
        advance_eqmom_population_substepped(schema, stock.species, stock.population, interval, controls);
    ASSERT_TRUE(reduced.accepted()) << reduced.diagnostic;
    ASSERT_EQ(reduced.replay.size(), 2u);
    const auto& first = *reduced.replay[0];
    const auto& second = *reduced.replay[1];
    ASSERT_TRUE(first.beta_reduction);
    EXPECT_EQ(first.beta_reduction->physical_successor.moments, original.replay[0]->successor_moments.moments);
    EXPECT_EQ(first.successor_moments.moments, second.predecessor_moments.moments);
    EXPECT_EQ(second.successor_moments.moments, reduced.endpoint->moments.moments);
    EXPECT_EQ(second.predecessor_samples.size(), 4u);
    EXPECT_FALSE(second.beta_reduction);
    EXPECT_EQ(reduced.endpoint->population.number, stock.population.number);
    EXPECT_EQ(mass(schema, *reduced.endpoint), mass(schema, stock));
    EXPECT_EQ(
        invert_eqmom_moments(schema, reduced.endpoint->moments).segments[0].status, EqmomInversionStatus::OneKernel);
    eqmom_source_detail::BoussinesqSourceReceipts receipts;
    const auto compact = eqmom_source_detail::advance_substepped(schema, stock.species, stock.population, interval,
        controls, {}, nullptr, &*controls.beta_reduction, true, &receipts);
    check_compact_receipts(schema, reduced, compact, receipts);
    EXPECT_EQ(receipts.reduced_substeps, 1u);

    // Both replay formats must abandon a speculative reduction and retain
    // the previously published receipts and schedule for a certified retry.
    eqmom_source_detail::ReplayControl replay{.provisional = true};
    eqmom_source_detail::SubstepSchedule schedule{{2, 3}};
    const auto previous = receipts;
    for (const bool compact_mode : {false, true})
    {
        const auto provisional = eqmom_source_detail::advance_window_substepped(schema, stock.species, stock.population,
            interval, controls, {}, &schedule, &*controls.beta_reduction, true, compact_mode ? &receipts : nullptr,
            nullptr, RulePolicy::KernelAdapted, nullptr, &replay);
        EXPECT_EQ(provisional.status, Status::IntegrationFailure) << provisional.diagnostic;
        EXPECT_TRUE(provisional.diagnostic.contains("certified Beta reduction"));
        EXPECT_FALSE(provisional.endpoint);
        EXPECT_TRUE(provisional.replay.empty());
        EXPECT_EQ(receipts.reduced_substeps, previous.reduced_substeps);
        EXPECT_EQ(receipts.exchanges, previous.exchanges);
        EXPECT_EQ(schedule.leaves, (std::vector<std::uint32_t>{2, 3}));
        EXPECT_EQ(replay.skipped, 1u);
    }
}

TEST(EqmomCoordinateSourceTest, ThreeKernelClosurePreservesNativeStockAndPhysicalReplay)
{
    constexpr std::array coordinates{cube, physical, physical, physical, physical, physical};
    constexpr double first_cut = 2. + 0x1p-8, second_cut = first_cut + 0x1p-6;
    const auto schema = eqmom_test::with_coordinates(
        make_family({0., 1., 2., first_cut, second_cut, second_cut + 1., inf}, {2, 1, 1, 1, 1, 1}, {}, 4), coordinates,
        EqmomClosureVersions{.inversion = EqmomInversionVersion::StrictCentered});
    // Three positive interior atoms. The two-primary closure has no supported
    // common-width solution and the atomic mean-pinned left shoulder is negative.
    constexpr std::array atoms{std::pair{.8125, 0x1p-8}, std::pair{.140625, 13. / 64.}, std::pair{.046875, 63. / 64.}};
    constexpr auto raw = [&]
    {
        std::array<double, 5> block{};
        for (const auto [count, x] : atoms)
        {
            double order = count;
            for (auto& moment : block)
            {
                moment += order;
                order *= x;
            }
        }
        return block;
    }();
    using Inversion = EqmomInversionStatus;
    ASSERT_EQ(invert_eqmom_segment(schema, 0, raw).status, Inversion::ThreeKernels);
    constexpr std::size_t sibling = 5;
    constexpr double sibling_mass = 4., transported_distance = 2.;
    constexpr double incoming_kg = transported_distance + raw[3] + sibling_mass;
    constexpr double endpoint_kg = raw[3] + sibling_mass;
    EqmomExpandedMoments incoming{std::vector<double>(schema.total_moment_width())};
    const auto insert_atom = [&](std::size_t segment, double count, double kg)
    {
        const auto& bin = schema.segments()[segment];
        const double x = (kg - bin.lower_mass_kg) / schema.segment_physical_scale_kg(segment);
        std::ranges::copy(std::array{count, count * x, count * x * x}, incoming.segment(schema, segment).begin());
    };
    for (std::size_t i = 0; i < atoms.size(); ++i)
    {
        const auto [count, x] = atoms[i];
        insert_atom(i + 2, count, transported_distance + x * x * x);
    }
    insert_atom(sibling, 1., sibling_mass);
    const auto pre = coordinate_initial(schema, 2., incoming_kg, incoming);
    const auto frozen = eqmom_unpack_moments(schema, 2., std::array{incoming_kg}, pre.population.shape);
    const auto initial_fit = invert_eqmom_moments(schema, frozen);
    for (std::size_t bin = 2; bin <= sibling; ++bin)
        ASSERT_EQ(initial_fit.segments[bin].status, Inversion::Dirac) << bin;

    // The first half moves the three atoms into the same cubic bin. Rates
    // vanish during the rest of the interval. The second half uses the
    // recovered shape and reintegrates its moments.
    auto events = batch(schema, 1.);
    events.growth.emplace();
    events.growth->rate = [](double, std::uint32_t regime, double t) { return regime < sibling && t < .5 ? -4. : 0.; };
    events.growth->time_breaks_s = {.5};
    const auto direct = advance_eqmom_population(schema, pre.species, pre.population, events);
    ASSERT_TRUE(direct.accepted()) << direct.diagnostic;
    near_source(direct.endpoint->moments.segment(schema, 0), raw, 3e-8);
    // This block has no feasible compact positive-width path. Its certified
    // interior atomic limit contributes one secondary point per primary.
    ASSERT_EQ(direct.endpoint->quadrature.segment(0).size(), 3u);
    for (const auto& point : direct.endpoint->quadrature.segment(0))
        EXPECT_TRUE(point.is_dirac);
    EXPECT_EQ(direct.endpoint->population.number, 2.);
    near_source(mass(schema, *direct.endpoint), endpoint_kg);

    EqmomSubstepControls controls;
    controls.max_halvings = 0;
    controls.beta_reduction = EqmomBetaReductionPolicy::qualification();
    const auto accepted = eqmom_source_detail::advance_substepped(
        schema, pre.species, pre.population, events, controls, {}, nullptr, &*controls.beta_reduction);
    ASSERT_TRUE(accepted.accepted()) << accepted.diagnostic;
    ASSERT_EQ(accepted.replay.size(), 2u);
    const auto& first = *accepted.replay[0];
    const auto& second = *accepted.replay[1];
    EXPECT_FALSE(first.beta_reduction);
    EXPECT_FALSE(second.beta_reduction);
    near_source(first.successor_moments.segment(schema, 0), raw, 3e-8);
    EXPECT_TRUE(std::ranges::equal(first.successor_moments.segment(schema, sibling), frozen.segment(schema, sibling)));
    EXPECT_EQ(first.successor_moments, second.predecessor_moments);
    near_source(second.successor_moments.moments, second.predecessor_moments.moments,
        512 * std::numeric_limits<double>::epsilon());
    near_source(second.successor_moments.segment(schema, 0), raw, 3e-8);
    EXPECT_DOUBLE_EQ(second.start_time_s, .5);
    ASSERT_EQ(invert_eqmom_moments(schema, accepted.endpoint->moments).segments[0].status, Inversion::ThreeKernels);
    EXPECT_EQ(accepted.endpoint->population.number, 2.);
    near_source(mass(schema, *accepted.endpoint), endpoint_kg);
    near_source(accepted.endpoint->species.amount(schema.catalog(), 7, Phase::Dissolved), 64. + transported_distance);
    Sum growth_moles;
    for (const auto& entry : first.allocations)
    {
        ASSERT_EQ(entry.kind, EqmomAllocationKind::Growth);
        growth_moles += entry.family_mole_change.at(0);
    }
    near_source(growth_moles.value(), -transported_distance);
}

TEST(EqmomCoordinateSourceTest, StiffFilmAndOutletExhaustOriginalCubicStockBeforeBirth)
{
    const auto schema = make_family({.015625, 1., 9.}, {2, 1});
    constexpr std::array kinds{cube, physical};
    const auto kernel = eqmom_test::with_coordinates(schema, kinds);
    const auto pre = coordinate_atom(kernel, 1., .75);
    auto events = batch(kernel, 1.);
    constexpr double alpha = 0x1p35, equilibrium = 64. + .7421875;
    events.film = EqmomImplicitFilm{7, 1., [](const EqmomSecondaryPoint& point, std::uint32_t)
        { return EqmomFilmValues{alpha / point.physical_mass_kg, point.physical_mass_kg, equilibrium}; }};
    events.lower_outlet = EqmomReservoirExchange{"outlet"};
    events.birth_atoms = {{.5, .5, EqmomReservoirExchange{"birth"}}};
    auto result = advance_eqmom_population(kernel, pre.species, pre.population, events);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    const double transferred = (equilibrium - 64.) / (1 + 1 / alpha);
    near_source(result.endpoint->species.amount(schema.catalog(), 7, Phase::Dissolved), 64. + transferred);
    near_source(result.endpoint->population.number, .5);
    near_source(mass(schema, *result.endpoint), .25);
    const auto& allocations = result.replay[0]->allocations;
    ASSERT_EQ(allocations.size(), 3u);
    EXPECT_EQ(allocations[0].kind, EqmomAllocationKind::Film);
    EXPECT_EQ(allocations[1].kind, EqmomAllocationKind::LowerOutlet);
    EXPECT_EQ(allocations[2].kind, EqmomAllocationKind::Birth);
    Sum withdrawal;
    for (const auto& entry : allocations)
        if (entry.kind == EqmomAllocationKind::Film || entry.kind == EqmomAllocationKind::LowerOutlet)
            withdrawal += entry.family_mole_change.at(0);
    near_source(withdrawal.value(), -.75);
}
using WidthBasis = EqmomBetaBirthWidthBasis;
using Rational = boost::multiprecision::cpp_rational;

Rational exact_change(const eqmom_source_detail::NativeMaterialStep::Expansion& expansion)
{
    return Rational(expansion[0]) + expansion[1];
}

void check_material_balance(const Rational& gas, const Rational& liquid)
{
    // The two compensated changes round independently. Scale the defect by the transferred moles.
    const Rational defect = abs(gas + liquid);
    const Rational allowance = Rational(source_roundoff) * (abs(gas) + abs(liquid));
    EXPECT_LE(defect, allowance);
}

void check_film_group(const EqmomFilmMaterialGroup& group, const Rational& expected_kg, double molar_mass)
{
    if (expected_kg == 0)
    {
        EXPECT_EQ(group.family_moles, 0.);
        EXPECT_EQ(group.signed_kg_mantissa, (std::array{0., 0.}));
        return;
    }

    Rational represented_kg = Rational(group.signed_kg_mantissa[0]) + Rational(group.signed_kg_mantissa[1]);
    const boost::multiprecision::cpp_int scale = boost::multiprecision::cpp_int(1) << std::abs(group.kg_exponent);
    if (group.kg_exponent < 0)
        represented_kg /= scale;
    else
        represented_kg *= scale;
    const Rational relative_error = (represented_kg - expected_kg) / expected_kg;
    EXPECT_LE(std::abs(relative_error.convert_to<double>()), 32 * std::numeric_limits<double>::epsilon());

    const Rational expected_moles = expected_kg / Rational(molar_mass);
    near_source(group.family_moles, expected_moles.convert_to<double>(), 32 * std::numeric_limits<double>::epsilon());
}

TEST(EqmomEndpointQuadratureTest, ShiftedJacobiReproducesBetaPolynomialMoments)
{
    constexpr double epsilon = std::numeric_limits<double>::epsilon();
    for (const double shape : {1.e-3, .05, .14847442703902963, .15, 1.25, 3.75})
    {
        SCOPED_TRACE(shape);
        const double width = 1 / (1 + shape);
        auto matrix = eqmom_quadrature_detail::shifted_beta_jacobi(6, shape * width, width);
        const auto vectors = eqmom_quadrature_detail::first_eigenvector_components(matrix);
        std::array<Sum, 12> sums;
        for (std::size_t i = 0; i < vectors.size(); ++i)
        {
            const double x = matrix.diagonal[i];
            double weight = vectors[i] * vectors[i];
            EXPECT_GT(x, 0.);
            EXPECT_LT(x, 1.);
            EXPECT_GT(weight, 0.);
            for (auto& sum : sums)
            {
                sum += weight;
                weight *= x;
            }
        }
        for (std::size_t k = 0; k < sums.size(); ++k)
            near_source(sums[k].value(), shape / (shape + static_cast<double>(k)), 128 * epsilon);
    }
}

void check_endpoint_panel(const EqmomPopulationSchema& schema, std::size_t segment,
    const EqmomPrimaryComponent& component, double lo, double hi, unsigned refinement = 0, bool cluster_upper = false,
    double count_scale = 1., RulePolicy policy = RulePolicy::Legacy)
{
    const auto& spec = schema.segments()[segment];
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, segment};
    auto expected = eqmom_restricted_moments(spec.kernel, component, lo, hi);
    for (auto& order : expected)
        order *= count_scale;
    const auto rule = eqmom_source_detail::positive_rule(
        spec.kernel, component, lo, hi, coordinate, refinement, cluster_upper, policy);
    ASSERT_FALSE(rule.empty());
    std::array<Sum, 5> sums;
    Sum kg;
    for (const auto& node : rule)
    {
        EXPECT_GT(node.local, lo);
        EXPECT_LT(node.local, hi);
        EXPECT_GT(node.weight, 0.);
        const double mass = coordinate.local_to_physical_mass_kg(node.local);
        EXPECT_TRUE(std::isfinite(mass));
        EXPECT_GT(mass, spec.lower_mass_kg);
        EXPECT_LT(mass, spec.upper_mass_kg);
        double moment = node.weight * count_scale;
        kg += moment * mass;
        for (auto& sum : sums)
        {
            sum += moment;
            moment *= node.local;
        }
    }
    constexpr double epsilon = std::numeric_limits<double>::epsilon();
    near_source(sums.front().value(), expected.front(), 16 * epsilon);
    for (std::size_t k = 1; k < sums.size(); ++k)
        near_source(sums[k].value(), expected[k], std::ldexp(32e-12, -static_cast<int>(refinement)) + 8 * epsilon);
    near_source(kg.value(), coordinate.segment_mass_kg(expected), 16 * epsilon);
}

TEST(EqmomEndpointQuadratureTest, AcceptedPanelsEmitTheirUnsplitGaussNodesInOrder)
{
    const auto schema = eqmom_test::annular_source_schema();
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 0};
    constexpr EqmomPrimaryComponent uniform{1., .5, 0., .5};
    constexpr auto beta = EqmomKernelKind::Beta;
    // Unit-density Beta. Both dyadic restrictions lie inside one smooth panel.
    for (const double lo : {.125, .25})
    {
        const double hi = lo + .125;
        eqmom_source_detail::PositiveRuleCache cache{lo, hi, {}};
        const auto rule =
            eqmom_source_detail::cached_positive_rule(beta, uniform, lo, hi, coordinate, cache, RulePolicy::Legacy);
        ASSERT_EQ(rule.size(), 16u);
        ASSERT_EQ(cache.panels.size(), 1u);
        const auto& panel = cache.panels.front();
        ASSERT_EQ(panel.decisions.size(), 1u);
        ASSERT_TRUE(panel.decisions.front().accepted);
        ASSERT_EQ(panel.nodes.size(), 16u);

        // Innermost and outermost GL16 pairs on [-1,1], before global moment matching.
        const auto check_pair = [&](unsigned index, double abscissa, double weight)
        {
            for (unsigned side = 0; side < 2; ++side)
            {
                const double t = std::fma(side == 0 ? -.5 : .5, abscissa, .5);
                const double x = std::fma(hi - lo, t, lo);
                const double density = eqmom_source_detail::density(beta, uniform, x);
                EXPECT_EQ(panel.nodes[index + side].local, x);
                EXPECT_EQ(panel.nodes[index + side].weight, ((hi - lo) * density) * (.5 * weight));
            }
        };
        check_pair(0, .0950125098376374401853, .189450610455068496285);
        check_pair(14, .989400934991649932596, .027152459411754094852);
    }
}

TEST(EqmomEndpointQuadratureTest, CachedStationaryPanelsMatchEachNewRestrictionExactly)
{
    const auto schema = eqmom_test::annular_source_schema();
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 0};
    constexpr EqmomPrimaryComponent component{16925054144.503691, .0021011392297231655, 0., .00032198392595018428};
    constexpr double hi = .04, original_cut = .00022731795328063481;
    constexpr auto beta = EqmomKernelKind::Beta;
    eqmom_source_detail::PositiveRuleCache cache{0., hi, {}};
    for (double lo : {original_cut, .0001, .001, .004, original_cut})
    {
        SCOPED_TRACE(lo);
        const auto rebuilt = eqmom_source_detail::positive_rule(beta, component, lo, hi, coordinate);
        const auto reused = eqmom_source_detail::cached_positive_rule(beta, component, lo, hi, coordinate, cache);
        ASSERT_FALSE(cache.panels.empty());
        ASSERT_FALSE(rebuilt.empty());
        ASSERT_EQ(reused.size(), rebuilt.size());
        for (std::size_t j = 0; j < rebuilt.size(); ++j)
        {
            EXPECT_EQ(reused[j].local, rebuilt[j].local);
            EXPECT_EQ(reused[j].weight, rebuilt[j].weight);
        }
    }
}

TEST(EqmomEndpointQuadratureTest, ResolvesBothCell24421ExitPanels)
{
    const auto schema = eqmom_test::annular_source_schema();
    const EqmomPrimaryComponent component{213336516.11505118, 5.9553681932012659e-05, 0., 0.00040110396867440158};
    for (const double hi : {2.7619902829614217e-07, 8.8385716196195865e-04})
    {
        SCOPED_TRACE(hi);
        ASSERT_NO_THROW(check_endpoint_panel(schema, 0, component, 0., hi));
    }
}

TEST(EqmomEndpointQuadratureTest, ResolvesStep17Cell17161FilmPanel)
{
    const auto schema = eqmom_test::annular_source_schema();
    constexpr EqmomPrimaryComponent component{14.976010428665468, .97221290294173435, 0., .0015462746621959687};
    for (const bool cluster_upper : {false, true})
    {
        SCOPED_TRACE(cluster_upper);
        ASSERT_NO_THROW(
            check_endpoint_panel(schema, 0, component, .99999989541611134, .99999989705023462, 0, cluster_upper));
    }
}

TEST(EqmomEndpointQuadratureTest, ResolvesNearOneBetaInteriorWithBothPanelMappings)
{
    const auto schema = eqmom_test::annular_source_schema();
    constexpr EqmomPrimaryComponent component{1., .5, 0., .03125}; // Beta(16, 16).
    constexpr double lo = 1 - 6e-10, hi = 1 - 2e-10;
    for (const bool cluster_upper : {false, true})
    {
        SCOPED_TRACE(cluster_upper);
        ASSERT_NO_THROW(check_endpoint_panel(schema, 0, component, lo, hi, 0, cluster_upper));
    }
}

TEST(EqmomEndpointQuadratureTest, NearOneNarrowBetaRestrictionMatchesPolynomialIntegral)
{
    constexpr EqmomPrimaryComponent component{1., .5, 0., .03125}; // Beta(16, 16).
    constexpr double lo = 0x1.ffffffff24171p-1, hi = 0x1.ffffffff24190p-1;
    // Integrate u^15 (1-u)^(15+k) by binomial expansion on the exact
    // endpoint complements and divide by B(16, 16).
    constexpr std::array expected{1.655415872917515867e-155, 1.655415872751971417e-155, 1.655415872586426967e-155,
        1.655415872420882517e-155, 1.655415872255338067e-155};
    const auto moments = eqmom_restricted_moments(EqmomKernelKind::Beta, component, lo, hi);
    near_source(moments, expected, 3e-13);
}

TEST(EqmomEndpointQuadratureTest, Step10Cell24553MixedTailDoesNotExhaustSubdivision)
{
    const auto schema = eqmom_test::annular_source_schema();
    constexpr EqmomPrimaryComponent component{78618.459210074812, .031103907322166998, 0., .00028277956209264715};
    constexpr double lo = 1.7053596639488745e-05, hi = 1.732865464980308e-05;
    // The captured Beta restriction has a normal count but only 32 units
    // of the subnormal lattice in order three. Repeat with Gamma on the same interval.
    for (std::size_t segment : {0u, 1u})
    {
        SCOPED_TRACE(segment);
        const auto kind = schema.segments()[segment].kernel;
        const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, segment};
        const auto reference = eqmom_restricted_moments(kind, component, lo, hi);
        ASSERT_TRUE(std::isnormal(reference[0]));
        for (std::size_t k = 1; k <= 3; ++k)
            ASSERT_EQ(std::fpclassify(reference[k]), FP_SUBNORMAL);
        ASSERT_EQ(reference[4], 0.);
        EXPECT_LT(reference[0] / component.weight, 0x1p-200);
        EXPECT_TRUE(eqmom_source_detail::positive_rule(kind, component, lo, hi, coordinate).empty());
        eqmom_source_detail::PositiveRuleCache cache{lo, hi, {}};
        EXPECT_TRUE(eqmom_source_detail::cached_positive_rule(kind, component, lo, hi, coordinate, cache).empty());
        EXPECT_TRUE(cache.panels.empty());
    }
}

void check_scaled_beta_rule(const eqmom_coordinate_detail::EqmomSegmentCoordinate& coordinate,
    const EqmomPrimaryComponent& component, double lo, double hi, int shift, const std::array<double, 5>& expected)
{
    constexpr auto kind = EqmomKernelKind::Beta;
    eqmom_source_detail::PositiveRuleCache cache{lo, hi, {}};
    for (bool use_cache : {false, true})
    {
        const auto nodes = use_cache
                               ? eqmom_source_detail::cached_positive_rule(kind, component, lo, hi, coordinate, cache)
                               : eqmom_source_detail::positive_rule(kind, component, lo, hi, coordinate);
        ASSERT_FALSE(nodes.empty());
        std::array<Sum, 5> orders;
        Sum kg;
        for (const auto& node : nodes)
        {
            EXPECT_GT(node.weight, 0.);
            EXPECT_GT(node.local, lo);
            EXPECT_LT(node.local, hi);
            double power = std::scalbn(node.weight, shift);
            kg += coordinate.local_to_physical_mass_kg(node.local) * power;
            for (auto& order : orders)
            {
                order += power;
                power *= node.local;
            }
        }
        constexpr double tolerance = 16 * std::numeric_limits<double>::epsilon();
        near_source(orders[0].value(), expected[0], tolerance);
        for (std::size_t k = 1; k < orders.size(); ++k)
            near_source(orders[k].value(), expected[k], 32e-12);
        near_source(kg.value(), coordinate.segment_mass_kg(expected), tolerance);
    }
    EXPECT_TRUE(cache.panels.empty());
}

// Run 28, Step 9, cell 24409, corrector 5, first half-trial 22.
constexpr EqmomPrimaryComponent run28_donor{
    6571842257.178131, 0.04374563081553334, 2.2334449032372427e-21, 0.00274658852401427};

TEST(EqmomEndpointQuadratureTest, NarrowTailOrdersShareOneConditionalDistribution)
{
    const auto schema = eqmom_test::with_coordinates(make_family({0., 1., inf}, {2, 2}), std::array{cube, cube});
    struct Case
    {
        std::size_t segment;
        EqmomPrimaryComponent component;
        double lo, hi;
        std::array<double, 5> moments;
    };
    // Independent high-precision integrals on binary64 endpoints. Integrate
    // the density's Taylor series at the first Run 28 ancestor's left endpoint,
    // expand (1-u)^k against 511 u^510 for Beta(1,511), and use finite incomplete
    // Gamma sums for exp(-x). The Gamma intervals straddle the 1% CDF switch.
    constexpr std::array<Case, 4> cases{{
        {0, run28_donor, .7499887785078847, .75,
            {3.928457426851619e-178, 2.946320972139321e-178, 2.2097241557704723e-178, 1.6572806869514838e-178,
                1.2429511928994416e-178}},
        {0, {1., 0x1p-9, 0., 0x1p-9}, .7, .7 + 0x1p-14,
            {6.360672481107124e-269, 4.452661492516104e-269, 3.116996581474343e-269, 2.181991088117542e-269,
                1.527459202212822e-269}},
        {1, {1., 1., 0., 1.}, 650., 650. + 0x1p-10,
            {4.9897037995002715e-286, 3.2433099056574387e-283, 2.1081530220673915e-280, 1.3703004935483717e-277,
                8.906959897900804e-275}},
        {1, {1., 1., 0., 1.}, 650., 650. + 0x1p-6,
            {7.925346906123846e-285, 5.151537244512264e-282, 3.348539350671067e-279, 2.1765766704835545e-276,
                1.4147917962415391e-273}},
    }};
    constexpr double tolerance = 16 * std::numeric_limits<double>::epsilon();
    for (const auto& [segment, component, lo, hi, expected] : cases)
    {
        SCOPED_TRACE(hi - lo);
        const auto kind = schema.segments()[segment].kernel;
        const auto actual = eqmom_restricted_moments(kind, component, lo, hi);
        near_source(actual, expected, 1e-12);
        for (std::size_t k = 1; k < actual.size(); ++k)
            near_source(actual[k] / actual[0], expected[k] / expected[0], tolerance);

        const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, segment};
        eqmom_source_detail::PositiveRuleCache cache{lo, hi, {}};
        const auto rule = eqmom_source_detail::cached_positive_rule(kind, component, lo, hi, coordinate, cache);
        ASSERT_EQ(cache.panels.size(), 1u);
        const auto& raw = cache.panels.front().nodes;
        ASSERT_EQ(rule.size(), raw.size());
        ASSERT_FALSE(rule.empty());
        // A common count normalization leaves every weight ratio unchanged.
        const auto [first, last] = std::ranges::minmax_element(raw, {}, &eqmom_source_detail::MeasureNode::local);
        near_source(rule.front().weight / first->weight, rule.back().weight / last->weight, tolerance);
        check_endpoint_panel(schema, segment, component, lo, hi);
    }
}

TEST(EqmomEndpointQuadratureTest, NarrowBetaRestrictionRecoversPowersInLiftedCountUnits)
{
    const auto schema = eqmom_test::with_coordinates(make_family({0., 1.}, {2}), std::array{cube});
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 0};
    constexpr EqmomPrimaryComponent uniform{0x1p-881, .5, 0., .5};
    constexpr double lo = 0x1p-65, hi = lo + 0x1p-76;
    const auto raw = eqmom_restricted_moments(EqmomKernelKind::Beta, uniform, lo, hi);
    ASSERT_TRUE(std::isnormal(raw[0]));
    ASSERT_EQ(raw[4], 0.);
    // Exact midpoint integrals of x^k for a unit-density slab.
    constexpr double x = std::midpoint(lo, hi), h = (hi - lo) / 2, xx = x * x, hh = h * h;
    std::array expected{1., x, xx + hh / 3, x * (xx + hh), xx * xx + 2 * xx * hh + hh * hh / 5};
    for (auto& order : expected)
        order *= hi - lo;
    check_scaled_beta_rule(coordinate, uniform, lo, hi, 881, expected);
}

TEST(EqmomEndpointQuadratureTest, WideCubicPartitionsConserveCountAndPhysicalMass)
{
    const auto schema = eqmom_test::with_coordinates(make_family({0., 1., inf}, {2, 2}), std::array{cube, cube});
    constexpr EqmomPrimaryComponent component{3., .375, 0., .125}; // Beta(3,5) or Gamma(3,1/8).
    constexpr double tolerance = 16 * std::numeric_limits<double>::epsilon();
    for (const auto [segment, end] : {std::pair{0u, 1.}, std::pair{1u, 1.}, std::pair{1u, inf}})
    {
        SCOPED_TRACE(end);
        const auto kind = schema.segments()[segment].kernel;
        const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, segment};
        const auto full = eqmom_restricted_moments(kind, component, 0., end);
        const double kg = coordinate.segment_mass_kg(full);
        for (const double cut : {.125, .375, .75})
        {
            SCOPED_TRACE(cut);
            Sum count, mass, restricted_count, restricted_mass;
            for (const auto [lo, hi] : {std::pair{0., cut}, std::pair{cut, end}})
            {
                const auto part = eqmom_restricted_moments(kind, component, lo, hi);
                const auto rule = eqmom_source_detail::positive_rule(kind, component, lo, hi, coordinate);
                ASSERT_FALSE(rule.empty());
                Sum n, m;
                for (const auto& node : rule)
                {
                    ASSERT_GT(node.weight, 0.);
                    n += node.weight;
                    m += node.weight * coordinate.local_to_physical_mass_kg(node.local);
                }
                near_source(n.value(), part[0], tolerance);
                const double part_kg = coordinate.segment_mass_kg(part);
                near_source(m.value(), part_kg, tolerance);
                restricted_count += part[0];
                restricted_mass += part_kg;
                count.append(n);
                mass.append(m);
            }
            near_source(restricted_count.value(), full[0], tolerance);
            near_source(restricted_mass.value(), kg, tolerance);
            near_source(count.value(), full[0], tolerance);
            near_source(mass.value(), kg, tolerance);
        }
    }
}

TEST(EqmomEndpointQuadratureTest, SmallBlendFractionRetainsAResolvedMixedOrderPanel)
{
    // A low-weight Beta component gives a positive fourth order with
    // just 22 subnormal quanta. Even an eligible tail must keep a certified rule.
    const auto schema = eqmom_test::annular_source_schema();
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 0};
    constexpr EqmomPrimaryComponent component{9.6191617347423889e-07, .054449999999999138, 0., .00041275};
    constexpr double lo = .00011047337284307012, hi = .00011244611164383923;
    constexpr auto kind = EqmomKernelKind::Beta;
    const auto raw = eqmom_restricted_moments(kind, component, lo, hi);
    ASSERT_TRUE(std::isnormal(raw[0]));
    ASSERT_LT(raw[0] / component.weight, 0x1p-200);
    ASSERT_EQ(std::fpclassify(raw[4]), FP_SUBNORMAL);
    auto scaled = component;
    scaled.weight *= 0x1p256;
    const auto expected = eqmom_restricted_moments(kind, scaled, lo, hi);
    check_scaled_beta_rule(coordinate, component, lo, hi, 256, expected);
}

TEST(EqmomEndpointQuadratureTest, RecoversUnderflowedBetaOrdersBeyond128Bits)
{
    const auto schema = eqmom_test::with_coordinates(make_family({0., 1.}, {2}), std::array{cube});
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 0};
    constexpr EqmomPrimaryComponent uniform{0x1p-881, .5, 0., .5};
    constexpr double lo = 0x1p-65, hi = 2 * lo;
    const auto raw = eqmom_restricted_moments(EqmomKernelKind::Beta, uniform, lo, hi);
    ASSERT_EQ(raw[0], 0x1p-946);
    ASSERT_GT(raw[0] / uniform.weight, 0x1p-200);
    ASSERT_EQ(raw[2], std::numeric_limits<double>::denorm_min());
    ASSERT_EQ(raw[4], 0.);
    // Integrate x^k on [lo, 2 lo] in unit parent count. Even after a
    // 128-bit lift the extensive fourth order would still round to zero.
    constexpr std::array expected{lo, 1.5 * 0x1p-130, (7. / 3) * 0x1p-195, 3.75 * 0x1p-260, 6.2 * 0x1p-325};
    ASSERT_EQ(std::scalbn(expected.back(), 128 - 881), 0.);
    check_scaled_beta_rule(coordinate, uniform, lo, hi, 881, expected);
}

TEST(EqmomEndpointQuadratureTest, SignificantBetaPanelsMustCertifyAfterRescaling)
{
    const auto schema = eqmom_test::annular_source_schema();
    const eqmom_coordinate_detail::EqmomSegmentCoordinate beta{schema, 0};
    constexpr EqmomPrimaryComponent uniform{0x1p-1000, .5, 0., .5};
    constexpr double lo = 1.7053596639488745e-05, hi = 1.732865464980308e-05;
    const auto reference = eqmom_restricted_moments(EqmomKernelKind::Beta, uniform, lo, hi);
    ASSERT_TRUE(std::isnormal(reference[0]));
    ASSERT_EQ(std::fpclassify(reference[3]), FP_SUBNORMAL);
    ASSERT_EQ(reference[4], 0.);
    ASSERT_GT(hi - lo, 0x1p-200);
    check_scaled_beta_rule(
        beta, uniform, lo, hi, 1000, eqmom_restricted_moments(EqmomKernelKind::Beta, {1., .5, 0., .5}, lo, hi));

    // With only 16 count quanta, the same uniform parent cannot supply
    // positive weights that certify. This significant panel must reject.
    constexpr double edge = 0x1p-70;
    const auto tiny = eqmom_restricted_moments(EqmomKernelKind::Beta, uniform, edge, 2 * edge);
    ASSERT_EQ(tiny[0], 16 * std::numeric_limits<double>::denorm_min());
    ASSERT_GT(tiny[0] / uniform.weight, 0x1p-200);
    const auto unit = make_family({0., 1.});
    const eqmom_coordinate_detail::EqmomSegmentCoordinate linear{unit, 0};
    EXPECT_THROW((void) eqmom_source_detail::positive_rule(EqmomKernelKind::Beta, uniform, edge, 2 * edge, linear),
        std::invalid_argument);

    // If even the rescaled fourth order underflows, agreement between
    // two rounded zeros is no certificate for a substantial Beta interval.
    constexpr EqmomPrimaryComponent concentrated{0x1p-800, 0x1p-530, 0., 0x1p-530};
    const auto central = eqmom_restricted_moments(EqmomKernelKind::Beta, concentrated, 0x1p-530, 0x1p-529);
    ASSERT_GT(central[0] / concentrated.weight, .2);
    ASSERT_EQ(central[4], 0.);
    EXPECT_THROW(
        (void) eqmom_source_detail::positive_rule(EqmomKernelKind::Beta, concentrated, 0x1p-530, 0x1p-529, linear),
        std::invalid_argument);
}

TEST(EqmomEndpointQuadratureTest, GammaFourthOrderAloneCanPreventTailOmission)
{
    const auto schema = eqmom_test::annular_source_schema();
    const eqmom_coordinate_detail::EqmomSegmentCoordinate gamma{schema, 1};
    // For an exponential the order-k upper bound is exp(-t) sum_{j=0}^k t^j/j!.
    // Only order four exceeds the limit at t=153. All five pass at t=156.
    constexpr double scale = 0x1p-15;
    constexpr EqmomPrimaryComponent exponential{0x1p-794, scale, 0., scale};
    constexpr auto kind = EqmomKernelKind::ShiftedGamma;
    for (const double t : {153., 156.})
    {
        SCOPED_TRACE(t);
        const double third = std::exp(-t) * (1 + t + t * t / 2 + t * t * t / 6);
        const double fourth = third + std::exp(-t) * (t * t * t * t / 24);
        ASSERT_LT(third, 0x1p-200);
        ASSERT_EQ(fourth > 0x1p-200, t == 153.);
        const auto tail = eqmom_restricted_moments(kind, exponential, t * scale, (t + 1) * scale);
        ASSERT_TRUE(std::isnormal(tail[0]));
        ASSERT_EQ(std::fpclassify(tail[3]), FP_SUBNORMAL);
        eqmom_source_detail::PositiveRuleCache cache{t * scale, (t + 1) * scale, {}};
        const auto rule = [&]
        {
            return eqmom_source_detail::cached_positive_rule(
                kind, exponential, t * scale, (t + 1) * scale, gamma, cache);
        };
        if (t == 153.)
            EXPECT_THROW((void) rule(), std::invalid_argument);
        else
            EXPECT_TRUE(rule().empty());
    }
}

EqmomPopulationSchema step9_cell24408_schema()
{
    return eqmom_test::with_coordinates(make_family({1.8667888253607224e-22, 4.7804686164174462e-18}, {1}, {}, 4),
        std::array{EqmomCoordinateKind::CubeRootPhysicalMass},
        EqmomClosureVersions{
            .inversion = EqmomInversionVersion::StrictCentered, .packing = EqmomPackingVersion::NativeCubicBeta1});
}

TEST(EqmomEndpointQuadratureTest, Run24Step9Cell24408RecoversSubnormalProbabilitiesAndPreservesParent)
{
    const auto schema = step9_cell24408_schema();
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 0};
    constexpr auto beta = EqmomKernelKind::Beta;
    constexpr EqmomPrimaryComponent component{1139688182.6769905, .035963126085355936, 0., .014558822612985555};
    // The first three enclosing probabilities are subnormal. Independent
    // 100-digit complementary Beta integrals give five normal extensive orders.
    constexpr double start = .99998194150429565, end = .99998222366829104;
    constexpr std::array expected{2.2677087250268843e-303, 2.2676680397544667e-303, 2.2676273552120063e-303,
        2.2675866713994842e-303, 2.2675459883168901e-303};
    near_source(eqmom_restricted_moments(beta, component, start, end), expected, 1e-12);
    for (const auto policy : rule_policies)
        ASSERT_NO_FATAL_FAILURE(check_endpoint_panel(schema, 0, component, start, end, 0, false, 0x1p100, policy));

    // Farther out, the first two probabilities genuinely round to zero.
    constexpr double lo = .999989, hi = .9999892;
    const auto restricted = eqmom_restricted_moments(beta, component, lo, hi);
    ASSERT_EQ(restricted[0], 0.);
    ASSERT_EQ(restricted[1], 0.);
    for (std::size_t k = 2; k < restricted.size(); ++k)
        ASSERT_GT(restricted[k], 0.);
    const auto parent = eqmom_restricted_moments(beta, component, 0., 1.);
    EXPECT_EQ(eqmom_restricted_moments(beta, component, 0., lo), parent);
    for (std::size_t k = 0; k < parent.size(); ++k)
        EXPECT_EQ(parent[k] + restricted[k], parent[k]);
    check_endpoint_panel(schema, 0, component, 0., 1.);
    EXPECT_TRUE(eqmom_source_detail::positive_rule(beta, component, lo, hi, coordinate).empty());
    eqmom_source_detail::PositiveRuleCache cache{lo, hi, {}};
    EXPECT_TRUE(eqmom_source_detail::cached_positive_rule(beta, component, lo, hi, coordinate, cache).empty());
    EXPECT_TRUE(cache.panels.empty());
}

TEST(EqmomEndpointQuadratureTest, Run25bStep9Cell24408RetainsAllDeepBetaTailOrders)
{
    const auto schema = step9_cell24408_schema();
    constexpr auto beta = EqmomKernelKind::Beta;
    constexpr EqmomPrimaryComponent component{6571842685.2867279, .043790732841454315, 0., .0026893875967529276};
    constexpr double lo = .87499095140305072, hi = .87889691863439601;
    // Independent complementary Beta integrals at 112 decimal digits on the
    // exact binary64 inputs, rounded once to double.
    constexpr std::array restricted{3.4100729189308461e-286, 2.9849856882692732e-286, 2.6128886998737367e-286,
        2.2871762790262349e-286, 2.0020662098123454e-286};
    near_source(eqmom_restricted_moments(beta, component, lo, hi), restricted, 1e-12);
    for (const auto policy : rule_policies)
        ASSERT_NO_FATAL_FAILURE(check_endpoint_panel(schema, 0, component, lo, hi, 0, false, 1., policy));

    constexpr std::array parent{
        component.weight, 287785807.30745685, 13340441.366510991, 652433.64505514596, 33563.690982841457};
    near_source(eqmom_restricted_moments(beta, component, 0., 1.), parent, 1e-12);
    check_endpoint_panel(schema, 0, component, 0., 1.);
}

TEST(EqmomEndpointQuadratureTest, DeepBetaAndGammaTailsCertifyAtUnitAndLargeCounts)
{
    const auto schema = make_family({0., 1., inf});
    constexpr double gamma_scale = 0x1p-6;
    struct Case
    {
        std::size_t segment;
        EqmomPrimaryComponent component;
        double lo, hi;
        std::array<double, 5> expected;
    };
    // The Beta references use complementary Beta integrals. The exponential
    // Gamma references use the finite upper incomplete Gamma sums for orders 0–4.
    constexpr std::array<Case, 3> cases{{
        {0, {1., .043790732841454315, 0., .0026893875967529276}, .8827, .885,
            {8.7926933152390918e-306, 7.7642011516658756e-306, 6.8560138977554463e-306, 6.0540591265875597e-306,
                5.3459105177149653e-306}},
        {1, {1., gamma_scale, 0., gamma_scale}, 702 * gamma_scale, 703 * gamma_scale,
            {8.4347772750192287e-306, 9.2574055944325398e-305, 1.0160264974896418e-303, 1.1151180523163391e-302,
                1.2238740560947068e-301}},
        {1, {0x1p100, gamma_scale, 0., gamma_scale}, 679 * gamma_scale, 680 * gamma_scale,
            {1.0419485376185681e-265, 1.106122837190587e-264, 1.1742498761099124e-263, 1.2465731310949089e-262,
                1.323351077058236e-261}},
    }};
    for (const auto& [segment, component, lo, hi, expected] : cases)
    {
        SCOPED_TRACE(lo);
        const auto kind = schema.segments()[segment].kernel;
        near_source(eqmom_restricted_moments(kind, component, lo, hi), expected, 1e-12);
        ASSERT_NO_FATAL_FAILURE(check_endpoint_panel(schema, segment, component, lo, hi));
    }
}

TEST(EqmomEndpointQuadratureTest, FailedDeepGammaRuleCanOmitAllNormalExtensiveOrders)
{
    const auto schema = make_family({0., inf});
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 0};
    constexpr auto gamma = EqmomKernelKind::ShiftedGamma;
    constexpr EqmomPrimaryComponent component{0x1p100, 1., 0., 1.};
    constexpr double lo = 735., hi = 736.;
    // The unweighted density is subnormal throughout this panel. Evaluating
    // it before applying the count loses precision needed by the rule.
    ASSERT_EQ(std::fpclassify(std::exp(-lo)), FP_SUBNORMAL);
    const auto restricted = eqmom_restricted_moments(gamma, component, lo, hi);
    ASSERT_TRUE(std::ranges::all_of(restricted, [](double order) { return std::isnormal(order); }));
    EXPECT_TRUE(eqmom_source_detail::positive_rule(gamma, component, lo, hi, coordinate).empty());
    eqmom_source_detail::PositiveRuleCache cache{lo, hi, {}};
    EXPECT_TRUE(eqmom_source_detail::cached_positive_rule(gamma, component, lo, hi, coordinate, cache).empty());
}

TEST(EqmomEndpointQuadratureTest, SubnormalCountCannotOmitASignificantGammaPanel)
{
    const auto schema = make_family({0., inf});
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 0};
    constexpr auto gamma = EqmomKernelKind::ShiftedGamma;
    constexpr double scale = 0x1p-7, lo = 120 * scale, hi = 121 * scale;
    constexpr EqmomPrimaryComponent component{0x1p-900, scale, 0., scale};
    // The order-zero enclosing upper probability exceeds the omission bound.
    // The extensive count rounds to a single subnormal quantum.
    ASSERT_GT(std::exp(-lo / scale), 0x1p-200);
    EXPECT_EQ(eqmom_restricted_moments(gamma, component, lo, hi)[0], std::numeric_limits<double>::denorm_min());
    EXPECT_THROW(
        (void) eqmom_source_detail::positive_rule(gamma, component, lo, hi, coordinate), std::invalid_argument);
}

TEST(EqmomEndpointQuadratureTest, NarrowRestrictionNeedsSubnormalExtensiveOrderAndNegligibleTails)
{
    const auto schema = eqmom_test::annular_source_schema();
    const eqmom_coordinate_detail::EqmomSegmentCoordinate beta{schema, 0}, gamma{schema, 1};
    // For a uniform Beta the enclosing order-k fraction is hi^(k+1).
    // The count is normal but even the enclosing fourth moment is subnormal.
    constexpr EqmomPrimaryComponent uniform{1., .5, 0., .5};
    constexpr double lo = 0x1p-208, hi = lo + 0x1p-218;
    constexpr auto bounded = EqmomKernelKind::Beta;
    EXPECT_THROW((void) eqmom_restricted_moments(bounded, uniform, lo, hi), std::invalid_argument);
    EXPECT_TRUE(eqmom_source_detail::positive_rule(bounded, uniform, lo, hi, beta).empty());
    // Keep the enclosing fourth order subnormal while the count bound fails.
    constexpr EqmomPrimaryComponent dilute{0x1p-40, .5, 0., .5};
    constexpr double significant = 0x1p-199;
    EXPECT_THROW((void) eqmom_source_detail::positive_rule(bounded, dilute, significant, significant + 0x1p-244, beta),
        std::invalid_argument);

    // The same unresolved probability can represent a normal extensive count.
    constexpr auto kind = EqmomKernelKind::ShiftedGamma;
    constexpr EqmomPrimaryComponent exponential{1., 1., 0., 1.};
    constexpr double start = 720., end = start + 0x1p-10;
    const double count = std::exp(-start) * -std::expm1(start - end);
    ASSERT_EQ(std::fpclassify(count), FP_SUBNORMAL);
    ASSERT_TRUE(std::isnormal(0x1p100 * count));
    EXPECT_THROW((void) eqmom_restricted_moments(kind, exponential, start, end), std::invalid_argument);
    EXPECT_TRUE(eqmom_source_detail::positive_rule(kind, exponential, start, end, gamma).empty());
    EXPECT_THROW((void) eqmom_source_detail::positive_rule(kind, {0x1p100, 1., 0., 1.}, start, end, gamma),
        std::invalid_argument);
    EXPECT_THROW((void) eqmom_source_detail::positive_rule(kind, {0x1p-1023, 1., 0., 1.}, start, end, gamma),
        std::invalid_argument);
}

TEST(EqmomEndpointQuadratureTest, TailOmissionPreservesCountAndPhysicalSupportRejections)
{
    const auto schema = eqmom_test::annular_source_schema();
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 1};
    constexpr auto gamma = EqmomKernelKind::ShiftedGamma;
    // The exponential count underflows before its higher orders do.
    constexpr EqmomPrimaryComponent exponential{1., 1., 0., 1.};
    const auto tail = eqmom_restricted_moments(gamma, exponential, 746., inf);
    ASSERT_EQ(tail[0], 0.);
    ASSERT_GT(tail[4], 0.);
    EXPECT_TRUE(eqmom_source_detail::positive_rule(gamma, exponential, 746., inf, coordinate).empty());

    // At 153 only the fourth-order exponential tail exceeds the omission bound.
    constexpr EqmomPrimaryComponent dilute{0x1p-860, 1., 0., 1.};
    const auto significant = eqmom_restricted_moments(gamma, dilute, 153., inf);
    ASSERT_EQ(significant[0], 0.);
    ASSERT_GT(significant[4], 24 * dilute.weight * 0x1p-200);
    EXPECT_THROW(
        (void) eqmom_source_detail::positive_rule(gamma, dilute, 153., inf, coordinate), std::invalid_argument);

    // For Beta(a,1) with a at the bottom of the lattice, 1 - .75^a
    // rounds to zero before multiplication by the count. M1 survives.
    constexpr EqmomPrimaryComponent skew{16., std::numeric_limits<double>::denorm_min(), 0., 1.};
    constexpr auto beta = EqmomKernelKind::Beta;
    const auto upper = eqmom_restricted_moments(beta, skew, .75, 1.);
    ASSERT_EQ(upper[0], 0.);
    ASSERT_GT(upper[1], 0.);
    const eqmom_coordinate_detail::EqmomSegmentCoordinate bounded{schema, 0};
    EXPECT_THROW((void) eqmom_source_detail::positive_rule(beta, skew, .75, 1., bounded), std::invalid_argument);

    // Every local node rounds onto the positive lower kg cut. A negligible
    // probability does not make that physical coordinate representable.
    constexpr EqmomPrimaryComponent tiny{0x1p-30, 1., 0., 1.};
    constexpr double hi = 0x1p-1001;
    ASSERT_GT(eqmom_restricted_moments(gamma, tiny, 0., hi)[0], 0.);
    EXPECT_THROW((void) eqmom_source_detail::positive_rule(gamma, tiny, 0., hi, coordinate), std::invalid_argument);
}

TEST(EqmomEndpointQuadratureTest, NegligibleTailAttemptsNativeMatchingOnlyForNormalCounts)
{
    const auto schema = eqmom_test::annular_source_schema();
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 1};
    constexpr auto gamma = EqmomKernelKind::ShiftedGamma;
    constexpr double scale = 0x1p-10;
    // The subnormal count skips integration. The normal count passes raw
    // integration but loses the post-match certificate.
    for (const auto [weight, t] : {std::pair{2048., 718.}, std::pair{131072., 719.109375}})
    {
        SCOPED_TRACE(t);
        const EqmomPrimaryComponent component{weight, scale, 0., scale};
        const double lo = t * scale, hi = (t + 1) * scale;
        eqmom_source_detail::PositiveRuleCache cache{lo, hi, {}};
        for (int pass = 0; pass < 2; ++pass)
        {
            const auto rule = eqmom_source_detail::cached_positive_rule(gamma, component, lo, hi, coordinate, cache);
            EXPECT_TRUE(rule.empty());
            if (t == 718.)
            {
                ASSERT_EQ(std::fpclassify(eqmom_restricted_moments(gamma, component, lo, hi)[0]), FP_SUBNORMAL);
                EXPECT_TRUE(cache.panels.empty());
            }
            else
            {
                ASSERT_TRUE(std::isnormal(eqmom_restricted_moments(gamma, component, lo, hi)[0]));
                ASSERT_EQ(cache.panels.size(), 1u);
                EXPECT_FALSE(cache.panels.front().nodes.empty());
            }
        }
    }
    // A nearby mixed panel certifies and must keep its positive nodes.
    constexpr EqmomPrimaryComponent resolved{131072., scale, 0., scale};
    constexpr double lo = 719 * scale, hi = 720 * scale;
    const auto reference = eqmom_restricted_moments(gamma, resolved, lo, hi);
    ASSERT_TRUE(std::isnormal(reference[0]));
    ASSERT_EQ(std::fpclassify(reference[3]), FP_SUBNORMAL);
    // Scale the oracle before the kg contraction. Individual unscaled
    // products would round to only a few units of the subnormal lattice.
    check_endpoint_panel(schema, 1, resolved, lo, hi, 0, false, 0x1p1022);
}

TEST(EqmomEndpointQuadratureTest, PreservesStep10Cell24420DissolutionPanel)
{
    const auto schema = eqmom_test::annular_source_schema();
    // Both kernels in the retained step-10 witness share the same exit cut.
    constexpr double width = 0.00032198392595018428;
    for (const auto& component : {EqmomPrimaryComponent{16925054144.503691, .0021011392297231655, 0., width},
             EqmomPrimaryComponent{41005.715787725516, .024908307017646035, 0., width}})
    {
        SCOPED_TRACE(component.local_mean);
        ASSERT_NO_THROW(check_endpoint_panel(schema, 0, component, 0., .00022731795328063481));
    }
}

TEST(EqmomEndpointQuadratureTest, ResolvesSingularEndpointsThroughSubdivision)
{
    const auto schema = eqmom_test::annular_source_schema();
    for (const double shape : {.05, 1.e-3})
    {
        SCOPED_TRACE(shape);
        ASSERT_NO_THROW(check_endpoint_panel(schema, 0, {1., shape / 3., 0., 1. / 3.}, 0., 1e-6, 2));
    }
    ASSERT_NO_THROW(check_endpoint_panel(schema, 0, {1., 1. - .15 / 3., 0., 1. / 3.}, 1 - 1e-5, 1., 2));
    ASSERT_NO_THROW(check_endpoint_panel(schema, 1, {1., .15 / 3., 0., 1. / 3.}, 0., 1e-5, 2));
    // Width=1/3 puts all default mean/deviation cuts outside this thin interval,
    // so the two endpoint features occur on the same original panel.
    ASSERT_NO_THROW(check_endpoint_panel(schema, 0, {1., .05 / 3., 0., 1. / 3.}, 0., 1e-6, 2, true));
    // Both endpoint rules contribute to this full-support restriction.
    ASSERT_NO_THROW(check_endpoint_panel(schema, 0, {1., .5, 0., 4.}, 0., 1.));
}

TEST(EqmomEndpointQuadratureTest, ContinuousFilmAdvancesCell24421Predecessor)
{
    const auto schema = eqmom_test::annular_frozen_source_schema();
    constexpr std::array moles{1.7563154854486969e-07};
    constexpr double number = 11988217459.369318;
    constexpr double dissolved = 1.1548680896268904e-05;
    const EqmomExpandedMoments moments{
        {number, 80708572.975836486, 585165.236212736, 4476.0607363849058, 36.018157837789573, 0., 0., 0., 0., 0.}};
    CellSpeciesState stocks(schema.catalog());
    stocks.dispersedPopulations = {{schema.population(), {moles.front()}}};
    stocks.set_amount(schema.catalog(), 7, Phase::Dissolved, dissolved);
    const EqmomPopulationState state{number, eqmom_pack_moments(schema, number, moles, moments)};
    ASSERT_EQ(
        invert_eqmom_moments(schema, eqmom_unpack_moments(schema, number, moles, state.shape)).segments.front().status,
        EqmomInversionStatus::TwoKernels);

    auto events = batch(schema, 2.4414062500810463e-08);
    events.start_time_s = .022409375000000002;
    events.bulk_volume_m3 = 5.5420367348708313e-07;
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 0};
    constexpr double liquid_volume = 5.5307086739056725e-07;
    constexpr double coefficient = 1e-6 / number;
    constexpr double molar_mass = .002;
    // Controlled film law with the captured exit scale, independent of the host correlations.
    const double shrink = coordinate.local_to_physical_mass_kg(1.7676737810953099e-05) - coordinate.lower_mass_kg();
    const double equilibrium = (dissolved + shrink / (molar_mass * coefficient)) / liquid_volume;
    const double rate = coefficient * liquid_volume / events.duration_s;
    events.film = EqmomImplicitFilm{7, liquid_volume,
        [=](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{rate, 1., equilibrium}; }};
    const auto full = advance_eqmom_population(schema, stocks, state, events);
    ASSERT_TRUE(full.accepted()) << full.diagnostic;
    ASSERT_EQ(full.replay.size(), 1u);
    ASSERT_TRUE(full.replay.front()->dissolved_film);
    EXPECT_TRUE(full.replay.front()->dissolved_film->includes_lower_outlet);
    EXPECT_GT(full.endpoint->population.number, 0.);
    EXPECT_LT(full.endpoint->population.number, number);
    const auto& endpoint = full.endpoint->species;
    const double end_dissolved = endpoint.amount(schema.catalog(), 7, Phase::Dissolved);
    const double end_dispersed = endpoint.amount(schema.catalog(), 7, Phase::Dispersed, schema.population());
    EXPECT_GT(end_dissolved, dissolved);
    near_source(end_dissolved + end_dispersed, dissolved + moles.front(), 64 * std::numeric_limits<double>::epsilon());

    events.film->values = [=](const EqmomSecondaryPoint& point, std::uint32_t regime)
    { return observe_frozen_film(point.physical_mass_kg, regime, rate, equilibrium); };
    const EqmomSubstepControls controls{.relative_tolerance = .02, .absolute_moment_tolerance = 0.};
    film_evaluations = 0;
    const auto adaptive = advance_eqmom_population_substepped(schema, stocks, state, events, controls);
    ASSERT_TRUE(adaptive.accepted()) << adaptive.diagnostic;
    const auto uncached_evaluations = film_evaluations;

    // Moving cuts grow the per-attempt maps. Borrowed values must leave phase stocks and ordered receipts exact.
    events.film->values = eqmom_source_detail::FrozenMassFilmLaw(observe_frozen_film, rate, equilibrium);
    film_evaluations = 0;
    const auto reused = advance_eqmom_population_substepped(schema, stocks, state, events, controls);
    ASSERT_TRUE(reused.accepted()) << reused.diagnostic;
#ifdef __GLIBCXX__
    EXPECT_LT(film_evaluations, uncached_evaluations);
#else
    EXPECT_LE(film_evaluations, uncached_evaluations);
#endif
    EXPECT_EQ(reused.attempted_steps, adaptive.attempted_steps);
    EXPECT_EQ(reused.refinements, adaptive.refinements);
    EXPECT_EQ(reused.endpoint->moments.moments, adaptive.endpoint->moments.moments);
    EXPECT_EQ(mass(schema, *reused.endpoint), mass(schema, *adaptive.endpoint));
    EXPECT_EQ(reused.endpoint->species.amount(schema.catalog(), 7, Phase::Dissolved),
        adaptive.endpoint->species.amount(schema.catalog(), 7, Phase::Dissolved));
    ASSERT_EQ(reused.replay.size(), adaptive.replay.size());
    for (std::size_t i = 0; i < reused.replay.size(); ++i)
    {
        const auto& a = *adaptive.replay[i];
        const auto& b = *reused.replay[i];
        EXPECT_EQ(a.start_time_s, b.start_time_s);
        EXPECT_EQ(a.duration_s, b.duration_s);
        EXPECT_EQ(a.substep_id, b.substep_id);
        EXPECT_EQ(a.signed_moment_change.moments, b.signed_moment_change.moments);
        ASSERT_TRUE(a.dissolved_film && b.dissolved_film);
        EXPECT_EQ(a.dissolved_film->grouped_material, b.dissolved_film->grouped_material);
        ASSERT_EQ(a.allocations.size(), b.allocations.size());
        for (std::size_t j = 0; j < a.allocations.size(); ++j)
        {
            EXPECT_EQ(a.allocations[j].kind, b.allocations[j].kind);
            EXPECT_EQ(a.allocations[j].count, b.allocations[j].count);
            EXPECT_EQ(a.allocations[j].donor_mass_kg, b.allocations[j].donor_mass_kg);
            EXPECT_EQ(a.allocations[j].product_mass_kg, b.allocations[j].product_mass_kg);
            EXPECT_EQ(a.allocations[j].family_mole_change, b.allocations[j].family_mole_change);
        }
    }
}

TEST(EqmomPopulationEventsTest, StrictCenteredReplacesTheSingularDonorBeforeFilm)
{
    const auto schema = eqmom_test::annular_source_schema();
    for (const auto& trial : std::span{eqmom_test::annular_film_trials}.last(2))
    {
        SCOPED_TRACE(trial.name);
        const auto advance = eqmom_test::advance_annular_film(schema, trial);
        ASSERT_TRUE(advance.accepted()) << advance.diagnostic;
        ASSERT_EQ(advance.replay.size(), 1u);
        const auto& record = *advance.replay.front();
        const auto inversion = invert_eqmom_moments(schema, record.predecessor_moments);
        const auto& fit = inversion.segments.front();
        ASSERT_EQ(fit.status, EqmomInversionStatus::ThreeKernels);
        EXPECT_GT(fit.components[0].local_mean, fit.components[0].width);
        EXPECT_GT(fit.components[0].width, 0.);
        EXPECT_FALSE(record.beta_reduction);
        Sum count;
        count += advance.endpoint->population.number;
        for (const auto& allocation : record.allocations)
            if (allocation.kind == EqmomAllocationKind::LowerOutlet)
                count += allocation.count;
        near_source(count.value(), trial.cell.moments[0], source_roundoff);
        near_source(
            advance.endpoint->species.amount(schema.catalog(), 7, Phase::Dissolved) + mass(schema, *advance.endpoint),
            trial.cell.dissolved_moles + trial.cell.gas_moles, source_roundoff);
    }
}

TEST(EqmomPopulationEventsTest, CapturedCelataFilmPreservesConvergedSourceAndExitLedgers)
{
    struct Reference
    {
        double dissolved, dispersed;
        std::array<double, 5> signed_change;
        std::array<double, 3> grouped_moles;
    };
    // Integrate the three-component cell 24420 density independently on panels
    // split at the outlet and zero exchange. Gauss–Legendre orders 32, 64 and 96
    // give the same ledger within these tolerances. Cell 24421 retains the singular
    // donor and frozen positive-rule results from 6fb29030, with the uptake and
    // surviving shrinkage from the independent 64-point integration.
    const std::array references{
        Reference{1.1672487934871748e-05, 2.210206136549371e-08,
            {-364388.8615395337, -208776.96224056365, -79.92468050113536, 1.6561519860777716, .01151311801394393},
            {1.4039385458012912e-10, -1.4865343479328474e-10, -4.8224017708619487e-14}},
        Reference{1.1548582709860689e-05, 1.7572973495308535e-07,
            {-142939780.61796352, 21269.42203967048, 311.67808032569695, 3.4022172364874299, .034696728558445286},
            {1.117881588820298e-10, -2.0406322043769249e-13, -1.3397687445943257e-11}},
        Reference{1.1534644203569712e-05, 1.8966824124406294e-07,
            {-211865731.57750249, 2752746.4149491233, 38819.513909169895, 430.48067213535575, 4.456457761242234},
            {1.4059075478326964e-08, -3.0332298726529383e-13, -2.2079456148709169e-11}}};
    for (std::size_t i = 0; i < references.size(); ++i)
    {
        const auto schema = i == 0 ? eqmom_test::annular_source_schema() : eqmom_test::annular_frozen_source_schema();
        const auto& trial = eqmom_test::annular_film_trials.at(i);
        const auto& reference = references[i];
        SCOPED_TRACE(trial.name);
        const auto advance = eqmom_test::advance_annular_film(schema, trial);
        ASSERT_TRUE(advance.accepted()) << advance.diagnostic;
        ASSERT_EQ(advance.replay.size(), 1u);
        const auto& record = *advance.replay.front();
        ASSERT_TRUE(record.dissolved_film && record.dissolved_film->includes_lower_outlet);
        ASSERT_TRUE(record.dissolved_film->grouped_material);
        const auto& groups = *record.dissolved_film->grouped_material;
        const auto& endpoint = *advance.endpoint;
        const double dissolved = endpoint.species.amount(schema.catalog(), 7, Phase::Dissolved);
        near_source(dissolved, reference.dissolved, 8 * std::numeric_limits<double>::epsilon());
        near_source(mass(schema, endpoint), reference.dispersed, source_roundoff);
        near_source(endpoint.population.number, trial.cell.moments[0] + reference.signed_change[0], source_roundoff);
        near_source(record.signed_moment_change.segment(schema, 0), reference.signed_change, 2e-9);
        for (std::size_t k = 0; k < reference.signed_change.size(); ++k)
            near_source(endpoint.moments.segment(schema, 0)[k], trial.cell.moments[k] + reference.signed_change[k],
                source_roundoff);
        for (double value : endpoint.moments.segment(schema, 1))
            EXPECT_EQ(value, 0.);

        std::array<Rational, 3> route_kg{};
        Sum exit_count, terminal_kg;
        for (std::size_t j = 0; j < record.allocations.size(); ++j)
        {
            const auto& film = record.allocations[j];
            ASSERT_EQ(film.kind, EqmomAllocationKind::Film);
            ASSERT_GT(film.count, 0.);
            const Rational count(film.count), old_mass(film.donor_mass_kg), new_mass(film.product_mass_kg);
            if (j + 1 < record.allocations.size() && record.allocations[j + 1].kind == EqmomAllocationKind::LowerOutlet)
            {
                ASSERT_LT(j + 1, record.allocations.size());
                const auto& exit = record.allocations[++j];
                ASSERT_EQ(exit.kind, EqmomAllocationKind::LowerOutlet);
                EXPECT_EQ(exit.count, film.count);
                EXPECT_EQ(film.product_mass_kg, schema.segments().front().lower_mass_kg);
                EXPECT_EQ(exit.donor_mass_kg, film.product_mass_kg);
                route_kg[2] -= count * old_mass;
                exit_count += exit.count;
                terminal_kg += exit.count * exit.donor_mass_kg;
            }
            else
                route_kg[new_mass > old_mass ? 0 : 1] += count * (new_mass - old_mass);
        }
        near_source(exit_count.value(), -reference.signed_change[0], source_roundoff);
        near_source(terminal_kg.value(), -reference.signed_change[0] * schema.segments().front().lower_mass_kg, 2e-9);
        for (std::size_t route = 0; route < groups.size(); ++route)
        {
            check_film_group(groups[route], route_kg[route], schema.mixture_molar_mass_kg_per_mol());
            near_source(groups[route].family_moles, reference.grouped_moles[route], 2e-9);
        }
        near_source(dissolved + mass(schema, endpoint), trial.cell.dissolved_moles + trial.cell.gas_moles,
            8 * std::numeric_limits<double>::epsilon());
    }
}

TEST(EqmomCoordinateSourceTest, ContinuousFilmGroupsUnrepresentableTerminalNodesByRoute)
{
    constexpr double lower = 1.8667888253607224e-22, upper = 4.4078864244546934e-14;
    constexpr double reference = 2.1411969704311708e-21, molar_mass = .002;
    const auto catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{7, "A", molar_mass, {{"A", 1}}, {Phase::Dissolved, Phase::Dispersed}}});
    const EqmomPopulationSchema schema(catalog, catalog->fingerprint(), "bubbles", PhaseBinding{}, reference, {{7, 1.}},
        {{lower, upper, EqmomKernelKind::Beta, 2, 4, 0, cube},
            {upper, inf, EqmomKernelKind::ShiftedGamma, 2, 4, 0, cube}},
        EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum, EqmomUpperBoundaryPolicy::Unbounded,
        {.inversion = EqmomInversionVersion::StrictCentered});
    enum class NativeTail
    {
        Underflow,
        SubnormalRoundTrip
    };
    struct Predecessor
    {
        std::array<double, 5> moments;
        double gas_moles, dissolved_moles, cut;
        EqmomInversionStatus inversion;
        NativeTail tail;
    };
    // Cubic predecessor moments with two, three and five active Beta kernels. A constant per-bubble
    // shrinkage puts the lower cut through the relevant tail without relying on a film correlation.
    // The three-kernel control uses a thinner cut to expose a positive terminal kg packet below
    // the native mole range with the certified primary nodes.
    const std::array predecessors{
        Predecessor{{17000000000., 34102000., 71538.436925046015, 158.21837116572513, .37723422875574886},
            1.8577512731771264e-08, 1.1672479627067517e-05, .0004096, EqmomInversionStatus::BlendedKernels,
            NativeTail::Underflow},
        Predecessor{{17000000000., 36873524.466076955, 91310.22439240411, 277.09445622128965, 1.0634134186710065},
            2.3771901245949027e-08, 1.1672479627067517e-05, .0004096, EqmomInversionStatus::TwoKernels,
            NativeTail::SubnormalRoundTrip},
        Predecessor{
            {9691967030.5506783, 19834877.465351786, 42978.545175369378, 98.463953430893568, .24326935313510334},
            1.1074265934949484e-08, 1.169237556398571e-05, .00015, EqmomInversionStatus::ThreeKernels,
            NativeTail::Underflow}};
    for (const auto& before : predecessors)
    {
        SCOPED_TRACE(before.moments[0]);
        CellSpeciesState stocks(*catalog);
        const std::array moles{before.gas_moles};
        stocks.dispersedPopulations = {{schema.population(), {moles.front()}}};
        stocks.set_amount(*catalog, 7, Phase::Dissolved, before.dissolved_moles);
        EqmomExpandedMoments moments;
        moments.moments.resize(schema.total_moment_width());
        std::ranges::copy(before.moments, moments.moments.begin());
        const double count = before.moments[0];
        const EqmomPopulationState state{count, eqmom_pack_moments(schema, count, moles, moments)};
        moments = eqmom_unpack_moments(schema, count, moles, state.shape);
        const auto inversion = invert_eqmom_moments(schema, moments);
        ASSERT_EQ(inversion.segments.front().status, before.inversion);

        auto events = batch(schema, 1.);
        events.lower_outlet = EqmomPhaseExchange::Dissolved;
        const double root = std::lerp(std::cbrt(lower), std::cbrt(upper), before.cut);
        const double shrink = root * root * root - lower;
        const double coefficient = 1e-6 / count;
        const double equilibrium = before.dissolved_moles + shrink / (molar_mass * coefficient);
        events.film = EqmomImplicitFilm{7, 1.,
            [=](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{coefficient, 1., equilibrium}; }};
        const auto result = advance_eqmom_population(schema, stocks, state, events);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        ASSERT_EQ(result.replay.size(), 1u);
        const auto& record = *result.replay.front();
        ASSERT_TRUE(record.dissolved_film && record.dissolved_film->includes_lower_outlet);
        ASSERT_TRUE(record.dissolved_film->grouped_material);
        EXPECT_EQ(record.predecessor_samples.size(), 4 * inversion.segments.front().active_components);

        const auto& grouped = *record.dissolved_film->grouped_material;
        Rational surviving_kg, lower_kg;
        Sum film_count, lower_count, native_exchange;
        bool has_unrepresentable_node = false;
        for (const auto& allocation : record.allocations)
        {
            if (allocation.kind == EqmomAllocationKind::Film)
            {
                film_count += allocation.count;
                const Rational donor(allocation.donor_mass_kg), product(allocation.product_mass_kg);
                EXPECT_GE(allocation.product_mass_kg, lower);
                if (allocation.product_mass_kg == lower)
                    lower_kg -= Rational(allocation.count) * donor;
                else
                    surviving_kg += Rational(allocation.count) * (product - donor);
            }
            else if (allocation.kind == EqmomAllocationKind::LowerOutlet)
            {
                lower_count += allocation.count;
                const Rational exact_kg = Rational(allocation.donor_mass_kg) * Rational(allocation.count);
                const Rational scaled_kg = exact_kg / Rational(reference);
                const Rational moles = exact_kg / Rational(molar_mass);
                const double native_moles = moles.convert_to<double>();
                if (scaled_kg.convert_to<double>() == 0. || exact_kg == 0)
                    continue;
                if (before.tail == NativeTail::Underflow && native_moles == 0.)
                {
                    has_unrepresentable_node = true;
                    EXPECT_EQ(allocation.family_mole_change.at(0), 0.);
                }
                else if (before.tail == NativeTail::SubnormalRoundTrip && std::fpclassify(native_moles) == FP_SUBNORMAL)
                {
                    const Rational error = (Rational(native_moles) - moles) / moles;
                    if (std::abs(error.convert_to<double>()) > 1e-10)
                    {
                        has_unrepresentable_node = true;
                        EXPECT_LT(allocation.family_mole_change.at(0), 0.);
                    }
                }
            }
        }
        EXPECT_TRUE(has_unrepresentable_node);
        EXPECT_GT(lower_count.value(), 0.);
        EXPECT_LT(result.endpoint->population.number, count);
        near_source(film_count.value(), count);
        near_source(result.endpoint->population.number + lower_count.value(), count);
        check_film_group(grouped[0], Rational(0), molar_mass);
        check_film_group(grouped[1], surviving_kg, molar_mass);
        check_film_group(grouped[2], lower_kg, molar_mass);
        native_exchange += grouped[1].family_moles;
        native_exchange += grouped[2].family_moles;
        near_source(mass(schema, *result.endpoint) - native_exchange.value(), before.gas_moles);
        near_source(result.endpoint->species.amount(*catalog, 7, Phase::Dissolved) + native_exchange.value(),
            before.dissolved_moles);
        eqmom_source_detail::BoussinesqSourceReceipts receipts;
        const auto compact =
            eqmom_source_detail::advance_once(schema, stocks, state, events, {}, nullptr, false, &receipts);
        check_compact_receipts(schema, result, compact, receipts);
        EXPECT_EQ(receipts.exchanges.size(), 2u);
    }
}

TEST(EqmomCoordinateSourceTest, ContinuousFilmRetainsAWholeRouteBelowNativeMoleRange)
{
    constexpr double molar_mass = 0x1p1020, lower = 0x1p-32, count = 0x1p-30;
    const auto catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{7, "A", molar_mass, {{"A", 1}}, {Phase::Dissolved, Phase::Dispersed}}});
    const EqmomPopulationSchema schema(catalog, catalog->fingerprint(), "bubbles", PhaseBinding{}, 1., {{7, 1.}},
        {{lower, 2 * lower, EqmomKernelKind::Beta, 1, 3, 0}, {2 * lower, 2., EqmomKernelKind::Beta, 1, 3, 1}},
        EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum, EqmomUpperBoundaryPolicy::FiniteOutletRequired);

    const EqmomExpandedMoments moments{{count, .5 * count, count / 3., 1., .5, 1. / 3.}};
    const double gas_moles = (1. + lower + 1.5 * lower * count) / molar_mass;
    CellSpeciesState stocks(*catalog);
    stocks.dispersedPopulations = {{schema.population(), {gas_moles}}};
    stocks.set_amount(*catalog, 7, Phase::Dissolved, 1.);
    const EqmomPopulationState state{
        1. + count, eqmom_pack_moments(schema, 1. + count, std::array{gas_moles}, moments)};

    auto events = batch(schema, 1.);
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    events.film = EqmomImplicitFilm{7, 1., [](const EqmomSecondaryPoint&, std::uint32_t tag)
        { return tag == 0 ? EqmomFilmValues{0x1p-1054, 1., 2.} : EqmomFilmValues{1., 1., 1.}; }};
    const auto result = advance_eqmom_population(schema, stocks, state, events);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    ASSERT_EQ(result.replay.size(), 1u);
    const auto& record = *result.replay.front();
    ASSERT_TRUE(record.dissolved_film && record.dissolved_film->includes_lower_outlet);
    ASSERT_TRUE(record.dissolved_film->grouped_material);
    const auto& grouped = *record.dissolved_film->grouped_material;

    // The small segment has uniform unit-coordinate density. Its first quarter leaves,
    // and the remaining three quarters each lose one quarter of the bin width.
    check_film_group(grouped[0], Rational(0), molar_mass);
    check_film_group(grouped[1], -Rational(count) * Rational(lower) * Rational(3, 16), molar_mass);
    check_film_group(grouped[2], -Rational(count) * Rational(lower) * Rational(9, 32), molar_mass);
    eqmom_source_detail::BoussinesqSourceReceipts receipts;
    const auto compact =
        eqmom_source_detail::advance_once(schema, stocks, state, events, {}, nullptr, false, &receipts);
    check_compact_receipts(schema, result, compact, receipts);
    EXPECT_TRUE(receipts.exchanges.empty());
    EXPECT_GT(receipts.lower_exit_count, 0.);
    EXPECT_EQ(grouped[1].family_moles, 0.);
    EXPECT_EQ(grouped[2].family_moles, 0.);
    near_source(result.endpoint->moments.segment(schema, 0).front(), .75 * count);
    EXPECT_EQ(mass(schema, *result.endpoint), gas_moles);
    EXPECT_EQ(result.endpoint->species.amount(*catalog, 7, Phase::Dissolved), 1.);
    Sum terminal_count;
    for (const auto& allocation : record.allocations)
        if (allocation.kind == EqmomAllocationKind::LowerOutlet)
        {
            terminal_count += allocation.count;
            EXPECT_GT(allocation.donor_mass_kg, 0.);
            EXPECT_EQ(allocation.family_mole_change.at(0), 0.);
        }
    near_source(terminal_count.value(), .25 * count);
}

constexpr EqmomBetaBirthWidth relative_birth{WidthBasis::FractionOfNearestEndpointDistance, .01};
constexpr EqmomBetaBirthWidth absolute_birth{WidthBasis::AbsoluteLocal, .01};
constexpr double birth_roundoff = 64 * std::numeric_limits<double>::epsilon();

Rational cubic_birth_mass(double origin, double mean, double width)
{
    // Independent beta-integral oracle with exact binary64 inputs and a=1.
    const Rational b(origin), p(mean), s(width);
    const Rational k2 = p * (p + s) / (1 + s), k3 = k2 * (p + 2 * s) / (1 + 2 * s);
    return b * b * b + 3 * b * b * p + 3 * b * k2 + k3;
}

TEST(EqmomTargetedBirthTest, AffineAndCubicTargetMassWithResolvedCutDistances)
{
    const auto affine = make_family({2., 6., inf});
    const auto birth =
        make_eqmom_beta_birth_for_mean_mass(affine, 2., 3.5, relative_birth, EqmomPhaseExchange::Dissolved);
    EXPECT_EQ(birth.segment, 0u);
    EXPECT_EQ(birth.rate.local_mean, .375);
    EXPECT_EQ(birth.rate.width, .01 * .375);
    EXPECT_EQ(birth.rate.weight, 2.);
    EXPECT_EQ(birth.target_mean_mass_kg, 3.5);

    for (const double b : {0., 1., 0x1p10, 0x1p20})
    {
        const double lower = b * b * b, upper = (b + 1) * (b + 1) * (b + 1);
        const auto cubic = eqmom_test::with_coordinates(make_family({lower, upper, inf}, {2, 1}),
            std::array{cube, physical}, EqmomClosureVersions{.inversion = EqmomInversionVersion::StrictCentered});
        for (const auto width : {absolute_birth, relative_birth})
            for (const double mean : {.25, .75, 1 - 0x1p-16})
            {
                SCOPED_TRACE(::testing::Message()
                             << "b " << b << " mean " << mean << " basis " << static_cast<int>(width.basis));
                const double sigma =
                    width.basis == WidthBasis::AbsoluteLocal ? width.value : width.value * std::min(mean, 1 - mean);
                const double target = cubic_birth_mass(b, mean, sigma).convert_to<double>();
                const auto resolved =
                    make_eqmom_beta_birth_for_mean_mass(cubic, 2., target, width, EqmomPhaseExchange::Dissolved);
                EXPECT_NEAR(resolved.rate.local_mean, mean, birth_roundoff * (1 + b));
                near_source(cubic_birth_mass(b, resolved.rate.local_mean, resolved.rate.width).convert_to<double>(),
                    target, birth_roundoff);
            }
        for (const double target :
            {lower, upper, std::nextafter(lower, upper), std::nextafter(upper, lower), 2 * upper, inf, -1.})
            EXPECT_THROW((void) make_eqmom_beta_birth_for_mean_mass(
                             cubic, 1., target, relative_birth, EqmomPhaseExchange::Dissolved),
                std::invalid_argument);
    }
    EXPECT_THROW(
        (void) make_eqmom_beta_birth_for_mean_mass(affine, -1., 3.5, relative_birth, EqmomPhaseExchange::Dissolved),
        std::invalid_argument);
    EXPECT_THROW((void) make_eqmom_beta_birth_for_mean_mass(
                     affine, 1., 3.5, {WidthBasis::AbsoluteLocal, 0.}, EqmomPhaseExchange::Dissolved),
        std::invalid_argument);
    EXPECT_THROW((void) make_eqmom_beta_birth_for_mean_mass(
                     affine, 1., 3.5, {static_cast<WidthBasis>(-1), .01}, EqmomPhaseExchange::Dissolved),
        std::invalid_argument);
}

TEST(EqmomTargetedBirthTest, MicrobubbleBirthWidthsReplayConservativeMomentsAtTheLowerEndpoint)
{
    const auto schema = eqmom_test::with_coordinates(make_family({0., 1.}, {2}), std::array{cube},
        EqmomClosureVersions{.inversion = EqmomInversionVersion::StrictCentered});
    const auto empty = coordinate_atom(schema, 0., 0.);
    constexpr double target = 1e-18;
    auto events = batch(schema, .5);
    const auto make = [&](EqmomBetaBirthWidth width)
    { return make_eqmom_beta_birth_for_mean_mass(schema, 2., target, width, EqmomReservoirExchange{"birth"}); };
    for (const double fraction : {.005, .01, .025})
    {
        SCOPED_TRACE(fraction);
        const auto relative = make({WidthBasis::FractionOfNearestEndpointDistance, fraction});
        near_source(relative.rate.local_mean / relative.rate.width, 1 / fraction, birth_roundoff);
        near_source(cubic_birth_mass(0., relative.rate.local_mean, relative.rate.width).convert_to<double>(), target,
            birth_roundoff);
        events.birth_kernels = {relative};
        const auto result = advance_eqmom_population(schema, empty.species, empty.population, events);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        EXPECT_EQ(result.endpoint->population.number, 1.);
        near_source(mass(schema, *result.endpoint), target, birth_roundoff);
        Sum count, mass_replay, mol;
        for (const auto& sample : result.replay.front()->allocations)
        {
            EXPECT_EQ(sample.kind, EqmomAllocationKind::Birth);
            EXPECT_GT(sample.count, 0.);
            EXPECT_GT(sample.product_mass_kg, 0.);
            count += sample.count;
            mass_replay += sample.count * sample.product_mass_kg;
            mol += sample.family_mole_change[0];
        }
        near_source(count.value(), 1., birth_roundoff);
        near_source(mass_replay.value(), target, birth_roundoff);
        near_source(mol.value(), target, birth_roundoff);
    }

    const auto absolute = make(absolute_birth);
    EXPECT_LT(absolute.rate.local_mean / absolute.rate.width, 1e-12);
    near_source(cubic_birth_mass(0., absolute.rate.local_mean, absolute.rate.width).convert_to<double>(), target,
        birth_roundoff);
    EqmomExpandedMoments raw;
    const auto block = eqmom_restricted_moments(EqmomKernelKind::Beta, absolute.rate, 0., 1.);
    raw.moments.assign(block.begin(), block.end());
    const auto inv = invert_eqmom_moments(schema, raw);
    ASSERT_TRUE(inv.valid());
    EXPECT_NO_THROW((void) build_eqmom_quadrature(schema, raw, inv));
    events.birth_kernels = {absolute};
    const auto result = advance_eqmom_population(schema, empty.species, empty.population, events);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    near_source(result.endpoint->population.number, 1., birth_roundoff);
    near_source(mass(schema, *result.endpoint), target, birth_roundoff);
    std::array<double, 5> expected;
    for (std::size_t k = 0; k < expected.size(); ++k)
        expected[k] = events.duration_s * block[k];
    near_source(result.endpoint->moments.segment(schema, 0), expected, birth_roundoff);
    for (const auto& sample : result.replay.front()->allocations)
    {
        EXPECT_EQ(sample.kind, EqmomAllocationKind::Birth);
        EXPECT_GT(sample.product_mass_kg, 0.);
        EXPECT_GT(sample.count, 0.);
    }
}

TEST(EqmomTargetedBirthTest, NarrowNucleationRetainsPositiveThreeKernelWidthThroughShrinkage)
{
    const auto schema = eqmom_test::with_coordinates(make_family({0., 1.}, {2}, {}, 4), std::array{cube},
        EqmomClosureVersions{.inversion = EqmomInversionVersion::StrictCentered});
    auto empty = coordinate_atom(schema, 0., 0.);
    constexpr double dissolved = 1e-5, mean = .0055, fraction = 1e-5, shrinkage_rate = -.125;
    empty.species.set_amount(schema.catalog(), 7, Phase::Dissolved, dissolved);
    auto nucleation = batch(schema, .5);
    auto shrinkage = batch(schema, .5);
    shrinkage.start_time_s = nucleation.duration_s;
    shrinkage.growth.emplace();
    shrinkage.growth->affine = {{0, 0., 0., shrinkage_rate}};

    // The cubic coordinate scales under dm/dt = shrinkage_rate*m, so every
    // raw order and the dissolved return have independent closed forms.
    const double local_scale = std::exp(shrinkage_rate * shrinkage.duration_s / 3);
    for (const auto [cv, separation] : {std::pair{.001, .1}, {.01, .1}, {.05, .25}})
    {
        SCOPED_TRACE(cv);
        const double width = mean * cv * cv / (1 - mean - mean * cv * cv);
        nucleation.birth_kernels = {{0, {2 * (1 - fraction), mean, 0., width}, EqmomPhaseExchange::Dissolved},
            {0, {2 * fraction, mean * (1 + separation), 0., width}, EqmomPhaseExchange::Dissolved}};
        std::array<Rational, 5> birth_moments{};
        for (const auto& kernel : nucleation.birth_kernels)
        {
            const auto& rate = kernel.rate;
            Rational order = Rational(rate.weight) * Rational(nucleation.duration_s);
            for (std::size_t k = 0; k < birth_moments.size(); ++k)
            {
                birth_moments[k] += order;
                const Rational shift = k * Rational(rate.width);
                order *= (Rational(rate.local_mean) + shift) / (1 + shift);
            }
        }
        const auto born = advance_eqmom_population(schema, empty.species, empty.population, nucleation);
        ASSERT_TRUE(born.accepted()) << born.diagnostic;
        const auto changed =
            advance_eqmom_population(schema, born.endpoint->species, born.endpoint->population, shrinkage);
        ASSERT_TRUE(changed.accepted()) << changed.diagnostic;
        ASSERT_EQ(changed.replay.size(), 1u);
        const auto& source = *changed.replay.front();
        ASSERT_EQ(source.predecessor_moments, born.endpoint->moments);
        ASSERT_EQ(source.successor_moments, changed.endpoint->moments);
        EXPECT_FALSE(source.beta_reduction);
        ASSERT_EQ(source.predecessor_samples.size(), 12u);
        for (const auto& point : source.predecessor_samples)
            EXPECT_FALSE(point.is_dirac);
        ASSERT_FALSE(source.allocations.empty());
        Sum returned;
        for (const auto& allocation : source.allocations)
        {
            EXPECT_EQ(allocation.kind, EqmomAllocationKind::Growth);
            EXPECT_LT(allocation.product_mass_kg, allocation.donor_mass_kg);
            returned += -allocation.family_mole_change.at(0);
        }
        const double birth_mass = birth_moments[3].convert_to<double>();
        near_source(returned.value(), birth_mass * -std::expm1(shrinkage_rate * shrinkage.duration_s),
            EqmomSourceControls{}.integration_relative_tolerance);

        for (const auto* endpoint : {&*born.endpoint, &*changed.endpoint})
        {
            const auto raw = endpoint->moments.segment(schema, 0);
            const double scale = endpoint == &*born.endpoint ? 1. : local_scale;
            for (std::size_t k = 0; k < raw.size(); ++k)
                near_source(raw[k], birth_moments[k].convert_to<double>() * std::pow(scale, k));
            EXPECT_EQ(endpoint->population.number, raw[0]);
            near_source(mass(schema, *endpoint), birth_mass * std::pow(scale, 3));
            near_source(endpoint->species.amount(schema.catalog(), 7, Phase::Dissolved),
                dissolved - birth_mass * std::pow(scale, 3));

            const auto fit = invert_eqmom_segment(schema, 0, raw);
            ASSERT_EQ(fit.status, EqmomInversionStatus::ThreeKernels);
            ASSERT_EQ(fit.active_components, 3u);
            const double sigma = fit.components.front().width;
            ASSERT_GT(sigma, 0.);
            ASSERT_EQ(endpoint->quadrature.segment(0).size(), 12u);
            for (const auto& point : endpoint->quadrature.points)
            {
                EXPECT_FALSE(point.is_dirac);
                EXPECT_GT(point.weight, 0.);
                EXPECT_GT(point.local_coordinate, 0.);
                EXPECT_LT(point.local_coordinate, 1.);
            }

            const auto positive_hankel = [](const std::array<Rational, 5>& moments)
            {
                const auto& [m0, m1, m2, m3, m4] = moments;
                return m0 * (m2 * m4 - m3 * m3) - m1 * (m1 * m4 - m2 * m3) + m2 * (m1 * m3 - m2 * m2) > 0;
            };
            std::array<Rational, 5> stored{};
            std::ranges::transform(raw, stored.begin(), [](double m) { return Rational(m); });
            EXPECT_TRUE(positive_hankel(stored));

            // Undo the Beta recurrence in exact rational arithmetic. Positive
            // Hankel determinant certifies three distinct primary abscissae.
            std::array<Rational, 5> primary{}, coefficients{1};
            primary[0] = Rational(raw[0]);
            Rational denominator = 1;
            for (std::size_t k = 1; k < raw.size(); ++k)
            {
                const Rational shift = (k - 1) * Rational(sigma);
                for (std::size_t j = k; j > 0; --j)
                    coefficients[j] = coefficients[j - 1] + shift * coefficients[j];
                coefficients[0] *= shift;
                denominator *= 1 + shift;
                primary[k] = denominator * Rational(raw[k]);
                for (std::size_t j = 0; j < k; ++j)
                    primary[k] -= coefficients[j] * primary[j];
            }
            EXPECT_TRUE(positive_hankel(primary));
        }
    }
}

TEST(EqmomTargetedBirthTest, WidthPoliciesReplayAtMatchedTargetsAcrossUnitShape)
{
    const auto schema = eqmom_test::with_coordinates(make_family({0., 1.}, {2}), std::array{cube},
        EqmomClosureVersions{.inversion = EqmomInversionVersion::StrictCentered});
    const auto empty = coordinate_atom(schema, 0., 0.);
    for (const double mean : {.005, .01, .03})
    {
        SCOPED_TRACE(mean);
        const double target = cubic_birth_mass(0., mean, .01).convert_to<double>();
        for (const auto width : {absolute_birth, relative_birth})
        {
            SCOPED_TRACE(static_cast<int>(width.basis));
            const auto birth =
                make_eqmom_beta_birth_for_mean_mass(schema, 1., target, width, EqmomPhaseExchange::Dissolved);
            if (width.basis == WidthBasis::AbsoluteLocal)
                near_source(birth.rate.local_mean / birth.rate.width, mean / .01, birth_roundoff);
            else
                near_source(birth.rate.local_mean / birth.rate.width, 100., birth_roundoff);
            auto events = batch(schema, 1.);
            events.birth_kernels = {birth};
            const auto result = advance_eqmom_population(schema, empty.species, empty.population, events);
            ASSERT_TRUE(result.accepted()) << result.diagnostic;
            EXPECT_EQ(result.endpoint->population.number, 1.);
            near_source(mass(schema, *result.endpoint), target, birth_roundoff);
            EXPECT_EQ(result.endpoint->quadrature.points.size(), 3u);
        }
    }
}

TEST(EqmomCoordinateSourceTest, NarrowSkewedBetaReplayResolvesTheOuterTail)
{
    const auto schema = eqmom_test::with_coordinates(make_family({0., 1.}, {2}), std::array{cube},
        EqmomClosureVersions{.inversion = EqmomInversionVersion::StrictCentered});
    const auto empty = coordinate_atom(schema, 0., 0.);
    constexpr double mean = 9.9e-7, width = .01 * mean;
    auto events = batch(schema, 1.);
    events.birth_kernels = {{0, {1., mean, 9., width}, EqmomReservoirExchange{"raw birth"}}};
    const auto result = advance_eqmom_population(schema, empty.species, empty.population, events);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    const Rational p(mean), s(width);
    const Rational k3 = cubic_birth_mass(0., mean, width);
    const Rational k4 = k3 * (p + 3 * s) / (1 + 3 * s);
    Sum fourth;
    for (const auto& sample : result.replay.front()->allocations)
    {
        const double x = std::cbrt(sample.product_mass_kg);
        fourth += sample.count * x * sample.product_mass_kg;
    }
    near_source(fourth.value(), k4.convert_to<double>(), 3.2e-11 + 8 * std::numeric_limits<double>::epsilon());
    near_source(mass(schema, *result.endpoint), k3.convert_to<double>(), birth_roundoff);
}

TEST(EqmomTargetedBirthTest, ReservesExactTargetSpeciesAndKeepsChronologicalHalfSteps)
{
    const std::vector phases{Phase::Dissolved, Phase::Dispersed, Phase::Resolved};
    const auto catalog = std::make_shared<const SpeciesCatalog>(std::vector<SpeciesDefinition>{
        {7, "A", 2., {{"A", 1}}, phases}, {8, "B", 4., {{"B", 1}}, phases}, {9, "C", 8., {{"C", 1}}, phases}});
    const EqmomPopulationSchema schema{catalog, catalog->fingerprint(), "bubbles", PhaseBinding{}, 1.,
        {{7, .25}, {8, .75}, {9, 0.}}, {{0., 1., EqmomKernelKind::Beta, 1, 3}}, EqmomLowerBoundaryPolicy::OpenZero,
        EqmomUpperBoundaryPolicy::FiniteOutletRequired};
    const EqmomPopulationState empty{0., eqmom_initialize_monodisperse(schema, 0., std::array{0., 0., 0.})};
    CellSpeciesState stocks(*catalog);
    stocks.dispersedPopulations.push_back({schema.population(), {0., 0., 0.}});
    constexpr double target = .375;
    const std::array packet{target * .25 / 2., target * .75 / 4., 0.};
    for (std::size_t s = 0; s < packet.size(); ++s)
        stocks.set_amount(*catalog, static_cast<SpeciesId>(7 + s), Phase::Dissolved, packet[s]);
    auto events = batch(schema, .5);
    const auto birth =
        make_eqmom_beta_birth_for_mean_mass(schema, 2., target, relative_birth, EqmomPhaseExchange::Dissolved);
    events.birth_kernels = {birth};
    const auto complete = advance_eqmom_population(schema, stocks, empty, events);
    ASSERT_TRUE(complete.accepted()) << complete.diagnostic;
    EXPECT_EQ(complete.endpoint->population.number, 1.);
    std::array<Sum, 3> replay_moles{};
    for (const auto& sample : complete.replay.front()->allocations)
        for (std::size_t s = 0; s < packet.size(); ++s)
            replay_moles[s] += sample.family_mole_change[s];
    for (std::size_t s = 0; s < packet.size(); ++s)
    {
        const auto id = static_cast<SpeciesId>(7 + s);
        EXPECT_EQ(complete.endpoint->species.amount(*catalog, id, Phase::Dissolved), 0.);
        EXPECT_EQ(complete.endpoint->species.amount(*catalog, id, Phase::Dispersed, schema.population()), packet[s]);
        near_source(replay_moles[s].value(), packet[s], birth_roundoff);
    }

    const auto refined = advance_eqmom_population_substepped(schema, stocks, empty, events);
    ASSERT_TRUE(refined.accepted()) << refined.diagnostic;
    ASSERT_EQ(refined.replay.size(), 2u);
    EXPECT_EQ(refined.replay[1]->start_time_s, .25);
    EXPECT_EQ(refined.replay[0]->successor_moments.moments, refined.replay[1]->predecessor_moments.moments);
    EXPECT_EQ(refined.endpoint->population.number, 1.);
    near_source(refined.endpoint->moments.moments, complete.endpoint->moments.moments, birth_roundoff);
    eqmom_source_detail::BoussinesqSourceReceipts receipts;
    const auto compact = eqmom_source_detail::advance_substepped(
        schema, stocks, empty, events, {}, {}, nullptr, nullptr, false, &receipts);
    check_compact_receipts(schema, refined, compact, receipts);

    auto short_stocks = stocks;
    short_stocks.set_amount(*catalog, 8, Phase::Dissolved, std::nextafter(packet[1], 0.));
    const auto shortfall = advance_eqmom_population(schema, short_stocks, empty, events);
    EXPECT_EQ(shortfall.status, Status::SpeciesDonorOverdraw);
    ASSERT_TRUE(shortfall.shortfall);
    EXPECT_EQ(shortfall.shortfall->species, 8);
    EXPECT_FALSE(shortfall.endpoint);
    EXPECT_TRUE(shortfall.replay.empty());
    const auto good_receipts = receipts;
    const auto compact_failure =
        eqmom_source_detail::advance_once(schema, short_stocks, empty, events, {}, nullptr, false, &receipts);
    EXPECT_EQ(compact_failure.status, shortfall.status);
    EXPECT_EQ(compact_failure.diagnostic, shortfall.diagnostic);
    EXPECT_EQ(receipts.exchanges, good_receipts.exchanges);
    EXPECT_EQ(receipts.substeps, good_receipts.substeps);

    events.birth_kernels.push_back(birth);
    const auto competing = advance_eqmom_population(schema, stocks, empty, events);
    EXPECT_EQ(competing.status, Status::SpeciesDonorOverdraw);
    EXPECT_FALSE(competing.endpoint);
    events.birth_kernels = {birth};
    auto opposing = birth;
    events.birth_kernels.front().target_mean_mass_kg = target * 1.01;
    opposing.target_mean_mass_kg = target * .99;
    events.birth_kernels.push_back(opposing);
    const auto changed = advance_eqmom_population(schema, stocks, empty, events);
    EXPECT_EQ(changed.status, Status::IntegrationFailure);
    EXPECT_FALSE(changed.endpoint);

    events.birth_kernels = {
        make_eqmom_beta_birth_for_mean_mass(schema, 0., target, relative_birth, EqmomPhaseExchange::Dissolved)};
    const auto zero = advance_eqmom_population(schema, stocks, empty, events);
    ASSERT_TRUE(zero.accepted()) << zero.diagnostic;
    EXPECT_EQ(zero.endpoint->population.number, 0.);
    EXPECT_TRUE(zero.replay.front()->allocations.empty());
    EXPECT_EQ(zero.endpoint->species.amount(*catalog, 8, Phase::Dissolved), packet[1]);
}

TEST(EqmomTargetedBirthTest, BroadenedPredecessorFeedsGrowthCoalescenceBreakupAndFilm)
{
    const auto schema = make_family({0., 1., inf});
    const auto empty = coordinate_atom(schema, 0., 0.);
    constexpr double kg = .5;
    auto events = batch(schema, 1.);
    events.birth_kernels = {make_eqmom_beta_birth_for_mean_mass(
        schema, 1., kg, {WidthBasis::AbsoluteLocal, .5}, EqmomPhaseExchange::Dissolved)};
    const auto born = advance_eqmom_population(schema, empty.species, empty.population, events);
    ASSERT_TRUE(born.accepted()) << born.diagnostic;
    EXPECT_GT(born.endpoint->quadrature.points.size(), 1u);
    auto next = batch(schema, .5);
    next.start_time_s = 1.;
    next.substep_id = 1;
    const auto step = [&](const EqmomEventBatch& next_events)
    { return advance_eqmom_population(schema, born.endpoint->species, born.endpoint->population, next_events); };

    next.growth.emplace();
    next.growth->affine = {{0, 0., 0., .0625}, {1, 0., 0., .0625}};
    const auto grown = step(next);
    ASSERT_TRUE(grown.accepted()) << grown.diagnostic;
    near_source(grown.endpoint->population.number, 1., 2e-9);
    near_source(mass(schema, *grown.endpoint), kg * std::exp(.03125), 2e-9);
    EXPECT_EQ(grown.replay.front()->predecessor_samples.size(), born.endpoint->quadrature.points.size());

    next.growth.reset();
    next.coalescence.constant = .125;
    const auto merged = step(next);
    ASSERT_TRUE(merged.accepted()) << merged.diagnostic;
    near_source(merged.endpoint->population.number, 1 - .03125, 2e-9);
    near_source(mass(schema, *merged.endpoint), kg, 2e-9);

    next.coalescence = {};
    next.breakup = EqmomBreakupLaw{[](double, std::uint32_t) { return .125; }, {.125, .125}, {}, {{.5, 1.}}};
    const auto split = step(next);
    ASSERT_TRUE(split.accepted()) << split.diagnostic;
    near_source(split.endpoint->population.number, 1 + .0625, 2e-9);
    near_source(mass(schema, *split.endpoint), kg, 2e-9);

    next.breakup.reset();
    const double dissolved = 64. - kg;
    next.film = EqmomImplicitFilm{7, 1.,
        [dissolved](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{.25, 1., dissolved + .125}; }};
    const auto film = step(next);
    ASSERT_TRUE(film.accepted()) << film.diagnostic;
    near_source(film.endpoint->population.number, 1., 2e-9);
    near_source(mass(schema, *film.endpoint), kg - (.125 * .125) / (1 + .125), 2e-9);
}

TEST(EqmomPredecessorReuseTest, ReadsExactStockShapeAndPivotChangesBeforeBorrowingAClosure)
{
    const auto schema = make_family({0., 1., 2.});
    const auto base = initial(schema, 2.125, 2.0625, {{1.125, .5625, .375, 1., .5, 1. / 3.}});
    ASSERT_EQ(base.population.shape.omitted_count_segment, 0u);
    ASSERT_EQ(base.population.shape.omitted_mass_moment_segment, 0u);
    const auto base_moments =
        eqmom_unpack_moments(schema, base.population.number, std::array{2.0625}, base.population.shape);
    const auto events = batch(schema, 1.);
    using Edit = void (*)(Initial&, const EqmomPopulationSchema&);
    const std::array<Edit, 5> edits{[](Initial& input, const EqmomPopulationSchema& s)
        { input.species.set_amount(s.catalog(), 7, Phase::Dispersed, std::nextafter(2.0625, inf), s.population()); },
        [](Initial& input, const EqmomPopulationSchema&)
        { input.population.number = std::nextafter(input.population.number, inf); },
        [](Initial& input, const EqmomPopulationSchema&)
        { input.population.shape.extra_scalars.front() = std::nextafter(.375, inf); },
        [](Initial& input, const EqmomPopulationSchema&) { input.population.shape.omitted_count_segment = 1; },
        [](Initial& input, const EqmomPopulationSchema&) { input.population.shape.omitted_mass_moment_segment = 1; }};

    for (std::size_t i = 0; i < edits.size(); ++i)
    {
        SCOPED_TRACE(i);
        auto input = base;
        auto edited = base;
        edits[i](edited, schema);
        const std::array edited_moles{
            edited.species.amount(schema.catalog(), 7, Phase::Dispersed, schema.population())};
        const auto edited_moments =
            eqmom_unpack_moments(schema, edited.population.number, edited_moles, edited.population.shape);
        ASSERT_NE(base_moments.moments, edited_moments.moments);
        std::size_t calls = 0;
        const auto stage_events = [&](const CellSpeciesState&, double, double)
        {
            if (++calls == 2)
                edits[i](input, schema);
            return events;
        };
        const auto result = eqmom_source_detail::advance_substepped(schema, input.species, input.population, events,
            {.relative_tolerance = .75, .max_halvings = 0}, stage_events);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        ASSERT_EQ(result.replay.size(), 2u);
        EXPECT_EQ(calls, 3u);
        EXPECT_EQ(result.replay[0]->substep_id, events.substep_id + 1);
        EXPECT_EQ(result.replay[1]->substep_id, events.substep_id + 2);
        EXPECT_EQ(result.replay[0]->predecessor_moments.moments, edited_moments.moments);
        EXPECT_EQ(result.replay[1]->predecessor_moments.moments, result.replay[0]->successor_moments.moments);
    }
}

TEST(EqmomPredecessorReuseTest, CarriesOnlyTheCertifiedBetaBornIntoVacuum)
{
    const auto schema = eqmom_test::annular_source_schema();
    constexpr double start = .022499999999999999;
    constexpr double duration = 3.1249999999996558e-6;
    constexpr double dissolved = 2.8667243168913745e-05;
    const auto vacuum = initial(schema, 0., 0., {std::vector<double>(schema.total_moment_width())});

    // The first trial is the captured cell 24216 birth. The second uses its
    // birth law at the next lower binary64 temperature.
    constexpr std::array targets{2.2767777218502192e-21, 2.2767777218502184e-21};
    constexpr std::array rates{1123580636038866.8, 1123580636038867.1};
    constexpr std::array native_status{EqmomInversionStatus::TwoKernels, EqmomInversionStatus::OneKernel};
    std::array<double, targets.size()> endpoint_counts{};
    for (std::size_t i = 0; i < targets.size(); ++i)
    {
        SCOPED_TRACE(i);
        auto input = vacuum;
        input.species.set_amount(schema.catalog(), 7, Phase::Dissolved, dissolved);
        auto events = batch(schema, duration);
        events.start_time_s = start;
        const auto birth = make_eqmom_beta_birth_for_mean_mass(schema, rates[i], targets[i],
            {WidthBasis::FractionOfNearestEndpointDistance, .01}, EqmomPhaseExchange::Dissolved);
        events.birth_kernels = {birth};

        // Cell 24216's film is present in the first half and sees no donors.
        std::vector<EqmomSecondaryPoint> donors;
        const auto stage = [&](const CellSpeciesState&, double time, double dt)
        {
            auto candidate = events;
            if (time > start)
                candidate.birth_kernels.clear();
            else if (dt == duration)
                candidate.birth_kernels.front().rate.weight *= .5;
            candidate.film =
                EqmomImplicitFilm{7, 1.3627682584749855e-06, [&](const EqmomSecondaryPoint& point, std::uint32_t)
                    {
                        donors.push_back(point);
                        return EqmomFilmValues{0., 1., 1.};
                    }};
            return candidate;
        };
        const auto result = eqmom_source_detail::advance_substepped(
            schema, input.species, input.population, events, {.relative_tolerance = .02, .max_halvings = 0}, stage);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        ASSERT_EQ(result.replay.size(), 2u);
        const auto& first = *result.replay.front();
        const auto& next = *result.replay.back();
        EXPECT_TRUE(first.predecessor_samples.empty());
        EXPECT_EQ(first.successor_moments.moments, next.predecessor_moments.moments);
        const auto canonical = invert_eqmom_moments(schema, first.successor_moments);
        EXPECT_EQ(canonical.segments.front().status, native_status[i]);
        EXPECT_EQ(next.predecessor_samples.size(),
            canonical.segments.front().active_components * schema.segments().front().quadrature_order);
        ASSERT_EQ(donors.size(), schema.segments().front().quadrature_order);

        std::array<Sum, 5> moments;
        Sum kg;
        for (const auto& node : donors)
        {
            EXPECT_EQ(node.segment_index, 0u);
            EXPECT_EQ(node.primary_component_index, 0u);
            EXPECT_FALSE(node.is_dirac);
            EXPECT_GT(node.weight, 0.);
            EXPECT_GT(node.physical_mass_kg, schema.segments().front().lower_mass_kg);
            EXPECT_LT(node.physical_mass_kg, schema.segments().front().upper_mass_kg);
            kg += node.weight * node.physical_mass_kg;
            double monomial = node.weight;
            for (auto& order : moments)
            {
                order += monomial;
                monomial *= node.local_coordinate;
            }
        }
        const auto packed = next.predecessor_moments.segment(schema, 0);
        const double born = rates[i] * first.duration_s;
        EXPECT_EQ(packed.front(), born);
        for (std::size_t k = 0; k < moments.size(); ++k)
            near_source(moments[k].value(), packed[k], source_roundoff);
        near_source(kg.value(), born * targets[i], birth_roundoff);
        near_source(
            kg.value(), mass(schema, *result.endpoint) * schema.mixture_molar_mass_kg_per_mol(), birth_roundoff);
        endpoint_counts[i] = result.endpoint->population.number;
    }
    near_source(endpoint_counts[0], endpoint_counts[1], 1e-12);
}

TEST(EqmomPredecessorReuseTest, InvertsMixedBirthEndpointsWithOrWithoutAnOccupiedPredecessor)
{
    const auto schema = make_family({0., 1.}, {2}, {}, 4);
    const auto vacuum = coordinate_atom(schema, 0., 0.);
    auto events = batch(schema, 1.);
    events.birth_kernels = {{0, {.375, .25, .25, .125}, EqmomPhaseExchange::Dissolved}};
    const auto first = advance_eqmom_population(schema, vacuum.species, vacuum.population, events);
    ASSERT_TRUE(first.accepted()) << first.diagnostic;
    const EqmomBirthKernel other{0, {.625, .75, .75, .125}, EqmomPhaseExchange::Dissolved};

    for (const bool occupied : {false, true})
    {
        SCOPED_TRACE(occupied);
        auto trial = events;
        if (occupied)
            trial.birth_kernels.clear();
        trial.birth_kernels.push_back(other);
        const auto& stocks = occupied ? first.endpoint->species : vacuum.species;
        const auto& state = occupied ? first.endpoint->population : vacuum.population;
        const auto stage = [&](const CellSpeciesState&, double time, double dt)
        {
            auto candidate = trial;
            if (time > 0)
                candidate.birth_kernels.clear();
            else
                for (auto& birth : candidate.birth_kernels)
                    birth.rate.weight /= dt;
            return candidate;
        };
        const auto result = eqmom_source_detail::advance_substepped(
            schema, stocks, state, trial, {.relative_tolerance = .02, .max_halvings = 0}, stage);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        ASSERT_EQ(result.replay.size(), 2u);
        const auto& next = *result.replay[1];
        const auto inversion = invert_eqmom_moments(schema, next.predecessor_moments);
        ASSERT_EQ(inversion.segments.front().status, EqmomInversionStatus::TwoKernels);
        const auto canonical = build_eqmom_quadrature(schema, next.predecessor_moments, inversion);
        const auto point = [](const EqmomSecondaryPoint& node)
        { return std::tuple{node.primary_component_index, node.local_coordinate, node.weight}; };
        EXPECT_TRUE(
            std::ranges::equal(next.predecessor_samples, canonical.points, std::ranges::equal_to{}, point, point));
    }
}

TEST(EqmomPredecessorReuseTest, MatchesIndependentlyFrozenVacuumThreePrimaryBetaAndShiftedGamma)
{
    const auto schema = eqmom_test::annular_source_schema();
    const auto beta = initial(schema, 9691967030.5506783, 1.1074265934949484e-08,
        {{9691967030.5506783, 19834877.465351786, 42978.545175369378, 98.463953430893568, .24326935313510334, 0., 0.,
            0., 0., 0.}});
    const EqmomExpandedMoments gamma_moments{{0., 0., 0., 0., 0., 1., .5, .3125, .234375, .205078125}};
    const auto gamma_kg =
        eqmom_coordinate_detail::EqmomSegmentCoordinate{schema, 1}.segment_mass_kg(gamma_moments.segment(schema, 1));
    const auto gamma = initial(schema, 1., gamma_kg / schema.mixture_molar_mass_kg_per_mol(), gamma_moments);
    const auto vacuum = initial(schema, 0., 0., {std::vector<double>(schema.total_moment_width())});
    const auto events = batch(schema, 1.);
    for (const auto* input : {&vacuum, &beta, &gamma})
    {
        SCOPED_TRACE(input->population.number);
        const auto adaptive = advance_eqmom_population_substepped(schema, input->species, input->population, events);
        ASSERT_TRUE(adaptive.accepted()) << adaptive.diagnostic;
        ASSERT_EQ(adaptive.replay.size(), 2u);
        if (input == &beta)
        {
            const auto inversion = invert_eqmom_moments(schema, adaptive.replay.front()->predecessor_moments);
            ASSERT_EQ(inversion.segments.front().status, EqmomInversionStatus::ThreeKernels);
        }
        auto half = events;
        half.duration_s *= .5;
        ++half.substep_id;
        const auto first = advance_eqmom_population(schema, input->species, input->population, half);
        ASSERT_TRUE(first.accepted()) << first.diagnostic;
        half.start_time_s += half.duration_s;
        ++half.substep_id;
        const auto second = advance_eqmom_population(schema, first.endpoint->species, first.endpoint->population, half);
        ASSERT_TRUE(second.accepted()) << second.diagnostic;
        const auto point = [](const EqmomSecondaryPoint& node)
        {
            return std::tuple{node.segment_index, node.primary_component_index, node.physical_mass_kg,
                node.local_coordinate, node.weight, node.is_dirac};
        };
        for (std::size_t i = 0; i < adaptive.replay.size(); ++i)
        {
            const auto& observed = *adaptive.replay[i];
            const auto& rebuilt = *(i == 0 ? first.replay.front() : second.replay.front());
            EXPECT_EQ(observed.predecessor_moments.moments, rebuilt.predecessor_moments.moments);
            EXPECT_EQ(observed.successor_moments.moments, rebuilt.successor_moments.moments);
            EXPECT_EQ(observed.substep_id, rebuilt.substep_id);
            EXPECT_TRUE(std::ranges::equal(
                observed.predecessor_samples, rebuilt.predecessor_samples, std::ranges::equal_to{}, point, point));
        }
    }
}

TEST(EqmomPreviewTaskTest, DetachedEqualsSerial)
{
    namespace E = eqmom_source_detail;
    const auto schema = std::make_shared<const EqmomPopulationSchema>(eqmom_test::annular_source_schema());
    const auto vacuum = initial(*schema, 0., 0., {std::vector<double>(schema->total_moment_width())});
    const auto occupied = initial(*schema, 9691967030.5506783, 1.1074265934949484e-08,
        {{9691967030.5506783, 19834877.465351786, 42978.545175369378, 98.463953430893568, .24326935313510334, 0., 0.,
            0., 0., 0.}});
    const auto& capture = eqmom_test::step10_cell24420;
    EqmomExpandedMoments raw{std::vector<double>(schema->total_moment_width())};
    std::ranges::copy(capture.moments, raw.segment(*schema, 0).begin());
    const auto two = initial(*schema, capture.moments.front(), capture.gas_moles, raw);
    const EqmomExpandedMoments gamma_raw{{0., 0., 0., 0., 0., 1., .5, .3125, .234375, .205078125}};
    const double gamma_kg =
        eqmom_coordinate_detail::EqmomSegmentCoordinate{*schema, 1}.segment_mass_kg(gamma_raw.segment(*schema, 1));
    const auto gamma = initial(*schema, 1., gamma_kg / schema->mixture_molar_mass_kg_per_mol(), gamma_raw);
    const auto same_bits = [](double left, double right)
    { return std::bit_cast<std::uint64_t>(left) == std::bit_cast<std::uint64_t>(right); };
    const std::array cases{std::pair{&vacuum, false}, std::pair{&vacuum, true}, std::pair{&two, false},
        std::pair{&occupied, false}, std::pair{&gamma, false}};
    for (const auto [input, birth] : cases)
        for (const double accuracy : {0., .02})
        {
            auto events = batch(*schema, 1e-5);
            if (birth)
                events.birth_kernels = {make_eqmom_beta_birth_for_mean_mass(*schema, 1123580636038866.8,
                    2.2767777218502192e-21, {EqmomBetaBirthWidthBasis::FractionOfNearestEndpointDistance, .01},
                    EqmomPhaseExchange::Dissolved)};
            const E::StageEvents stages = [events](const CellSpeciesState&, double, double) { return events; };
            E::EqmomPreviewTask task{schema, input->species, input->population, events, stages, E::SubstepSchedule{},
                {.relative_tolerance = accuracy,
                    .absolute_moment_tolerance = 0.,
                    .beta_reduction = EqmomBetaReductionPolicy::qualification()}};
            auto serial_schedule = *task.schedule;
            E::BoussinesqSourceReceipts receipts;
            const auto serial = accuracy > 0
                                    ? E::advance_substepped(*schema, input->species, input->population, events,
                                          {.relative_tolerance = accuracy, .absolute_moment_tolerance = 0.}, stages,
                                          &serial_schedule, &*task.controls.beta_reduction, false, &receipts)
                                    : E::advance_once(*schema, input->species, input->population, events, {},
                                          &*task.controls.beta_reduction, false, &receipts);
            ASSERT_TRUE(serial.accepted()) << serial.diagnostic;
            const auto result = E::evaluate_eqmom_preview(task);
            EXPECT_TRUE(std::ranges::equal(
                result.advance.endpoint->moments.moments, serial.endpoint->moments.moments, same_bits));
            const auto& a = result.advance.endpoint->population;
            const auto& b = serial.endpoint->population;
            EXPECT_EQ(a.number, b.number);
            EXPECT_TRUE(std::ranges::equal(a.shape.extra_scalars, b.shape.extra_scalars, same_bits));
            EXPECT_EQ(a.shape.omitted_count_segment, b.shape.omitted_count_segment);
            EXPECT_EQ(a.shape.omitted_mass_moment_segment, b.shape.omitted_mass_moment_segment);
            EXPECT_TRUE(std::ranges::equal(
                result.advance.endpoint->species.amounts, serial.endpoint->species.amounts, same_bits));
            EXPECT_EQ(mass(*schema, *result.advance.endpoint), mass(*schema, *serial.endpoint));
            EXPECT_EQ(result.receipts.exchanges, receipts.exchanges);
            EXPECT_EQ(result.receipts.lower_exit_count, receipts.lower_exit_count);
            EXPECT_EQ(result.receipts.substeps, receipts.substeps);
            EXPECT_EQ(result.receipts.reduced_substeps, receipts.reduced_substeps);
            EXPECT_EQ(*task.schedule, serial_schedule);
        }
}

TEST(EqmomPreviewTaskTest, DetachedFilmRetainsGrossRoutesAndNativeStocks)
{
    namespace E = eqmom_source_detail;
    const auto schema = std::make_shared<const EqmomPopulationSchema>(make_family({1., 2., inf}, {1, 1}, {}, 3));
    auto pre = slab(*schema, 1., 2.);
    pre.species.set_amount(schema->catalog(), 7, Phase::Dissolved, 8.);
    auto events = batch(*schema, 1.);
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    events.film = EqmomImplicitFilm{7, 1., [](const EqmomSecondaryPoint& point, std::uint32_t)
        {
            constexpr double solved = 8. + 313. / 2304.;
            const double x = point.local_coordinate;
            const double change = (2. / 3.) * (x - 3. / 8.) * (7. / 8. - x);
            return EqmomFilmValues{1., 1., solved - change};
        }};
    E::EqmomPreviewTask task{schema, pre.species, pre.population, events, {}, {}, {.relative_tolerance = 0.}};
    E::BoussinesqSourceReceipts receipts;
    const auto ordinary = E::advance_once(*schema, pre.species, pre.population, events, {}, nullptr, false, &receipts);
    ASSERT_TRUE(ordinary.accepted()) << ordinary.diagnostic;
    const auto detached = E::evaluate_eqmom_preview(task);
    ASSERT_TRUE(detached.advance.endpoint);
    EXPECT_EQ(detached.advance.endpoint->moments.moments, ordinary.endpoint->moments.moments);
    EXPECT_EQ(detached.receipts.exchanges, receipts.exchanges);
    ASSERT_EQ(detached.receipts.exchanges.size(), 3u);
    constexpr std::array moles{1. / 72., -13. / 768., -17. / 128.};
    for (std::size_t i = 0; i < moles.size(); ++i)
        near_source(detached.receipts.exchanges[i].family_moles, moles[i], 2e-11);
    near_source(detached.advance.endpoint->population.number, 7. / 8., source_roundoff);
    near_source(mass(*schema, *detached.advance.endpoint) +
                    detached.advance.endpoint->species.amount(schema->catalog(), 7, Phase::Dissolved),
        9.5, 8 * std::numeric_limits<double>::epsilon());
}

std::vector<EqmomSegmentSpec> cubic_segments()
{
    using Coordinate = EqmomCoordinateKind;
    return {{1., 64., EqmomKernelKind::Beta, 2, 3, 0, Coordinate::CubeRootPhysicalMass},
        {64., inf, EqmomKernelKind::ShiftedGamma, 2, 4, 1, Coordinate::CubeRootPhysicalMass}};
}

EqmomPopulationSchema overlap_family(std::vector<EqmomSegmentSpec> specs, double scale = 1.)
{
    const auto catalog = std::make_shared<const SpeciesCatalog>(std::vector<SpeciesDefinition>{
        {7, "A", 1., {{"A", 1}}, {Phase::Dissolved, Phase::Dispersed, Phase::Resolved}}});
    const auto lower = specs.front().lower_mass_kg == 0 ? EqmomLowerBoundaryPolicy::OpenZero
                                                        : EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum;
    const auto upper = std::isfinite(specs.back().upper_mass_kg) ? EqmomUpperBoundaryPolicy::FiniteOutletRequired
                                                                 : EqmomUpperBoundaryPolicy::Unbounded;
    return {
        catalog, catalog->fingerprint(), "bubbles", PhaseBinding{}, scale, {{7, 1.}}, std::move(specs), lower, upper};
}

EqmomPopulationSchema overlapping_family()
{
    const auto specs = cubic_segments();
    return overlap_family(make_eqmom_overlapping_segments(specs.front(), specs.back()));
}

TEST(EqmomStrangTest, RepeatedSecondaryCollisionsPreserveThePhysicalCountProjection)
{
    namespace Events = eqmom_event_detail;
    // A birth from vacuum followed by 71 collision exposures. Each merges
    // two unit masses into one dimer. Model the measured 133 ulps of total
    // positive-rule M0 drift at the constructive endpoint boundary.
    constexpr double packet = 800030109.99044538, sampled = 800030109.99046123;
    constexpr int exposures = 71;
    constexpr double stock = packet + exposures;
    constexpr double unit = 0x1p-23;
    const auto schema = make_family({0., inf});
    auto input = initial(schema, stock, stock, {{stock, stock, stock}});
    const std::vector moles{stock};
    auto moments = eqmom_unpack_moments(schema, stock, moles, input.population.shape);
    auto events = batch(schema, .5);
    events.collision_measure = EqmomCollisionMeasure::Secondary;
    const EqmomSourceControls controls;
    for (int i = 0; i < exposures; ++i)
    {
        const auto inversion = invert_eqmom_moments(schema, moments);
        const auto rule = build_eqmom_quadrature(schema, moments, inversion);
        const Events::Frozen frozen{moles, moments, inversion, rule, stock, input.population.number};
        Events::SourceWork work{schema, events, controls, frozen, true, nullptr, {}};
        work.record.stage = i % 2 ? EqmomReplayStage::FirstCollision : EqmomReplayStage::LastCollision;
        work.retain(0, 1., input.population.number - i - 2.);
        if (i)
            work.retain(0, 2., i);
        work.debit(0, 1., 2.);
        work.produce(0, 2., 1.);
        work.coalesced += 1.;
        work.endpoint[0] += i < 62 ? 2. * unit : unit;
        auto result = Events::finish(work, input.species, input.population, nullptr, false, nullptr, {});
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        EXPECT_EQ(result.endpoint->species.dispersedPopulations.front().amounts, moles);
        EXPECT_EQ(result.replay.front()->coalescence_count, 1.);
        EXPECT_EQ(result.replay.front()->signed_moment_change.moments.front(), -1.);
        input.population = std::move(result.endpoint->population);
        moments = std::move(result.endpoint->moments);
    }
    constexpr double gate = 64 * std::numeric_limits<double>::epsilon() * sampled;
    EXPECT_EQ(sampled - packet, 133 * unit);
    EXPECT_GT(sampled - packet, gate);
    EXPECT_EQ(input.population.number, packet);
    EXPECT_EQ(moments.moments.front(), packet);
}

TEST(EqmomOverlapTest, FilmRetainsResolvedPositiveCountWhenExitSubtractionCannotPack)
{
    // Model the panel sums at the endpoint boundary. A half-epsilon
    // understatement of the outlet becomes 512 epsilon in the survivor.
    constexpr double remaining = 0x1p-10, outlet = 1 - remaining - 0x1p-53;
    constexpr double kg = 15.625; // Local x=1/2 in the first cubic segment.
    const auto schema = overlapping_family();
    const auto initial = coordinate_atom(schema, 1., kg);
    const std::vector moles{kg};
    const auto before = eqmom_unpack_moments(schema, 1., moles, initial.population.shape);
    const auto inversion = invert_eqmom_moments(schema, before);
    const auto rule = build_eqmom_quadrature(schema, before, inversion);
    const eqmom_event_detail::Frozen frozen{moles, before, inversion, rule, kg, 1.};
    const EqmomSourceControls controls;
    auto events = batch(schema, 1.);
    events.film.emplace();
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    eqmom_event_detail::SourceWork work{schema, events, controls, frozen, false, nullptr, {}};
    work.debit(0, .5, outlet);
    work.retain(0, .5, remaining);
    work.outlet += outlet;
    work.exchange(std::array{-(1 - remaining) * kg}, EqmomPhaseExchange::Dissolved);
    const auto result =
        eqmom_event_detail::finish(work, initial.species, initial.population, nullptr, false, nullptr, {});
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    EXPECT_EQ(result.endpoint->population.number, remaining);
    EXPECT_EQ(mass(schema, *result.endpoint), remaining * kg);
    EXPECT_THROW((void) eqmom_pack_moments(schema, 1 - outlet, std::array{remaining * kg}, result.endpoint->moments),
        std::invalid_argument);
}

EqmomPopulationSchema annular_overlap_schema()
{
    const auto base = eqmom_test::annular_source_schema();
    return {std::make_shared<const SpeciesCatalog>(base.catalog()), base.catalog_fingerprint(), base.population(),
        PhaseBinding{}, base.mass_scale_kg(), {{7, 1.}},
        make_eqmom_overlapping_segments(base.segments()[0], base.segments()[1]), base.lower_boundary_policy(),
        base.upper_boundary_policy(), base.closure_versions()};
}

EqmomFilmValues annular_step12_film(
    double kg, std::uint32_t, double temperature, double tension, double density, double diffusivity)
{
    namespace Physics = BubbleGasPhysics;
    constexpr double pressure = 101325., viscosity = .0023873834597070028;
    constexpr double molar_mass = .002, gas_constant = 8.31446261815324, pi = std::numbers::pi;
    const double mol = kg / molar_mass;
    const double rhs = mol * gas_constant * temperature / (4 * pi / 3);
    const double upper = std::min(std::cbrt(rhs / pressure), std::sqrt(rhs / (2 * tension)));
    const auto radius =
        Physics::solve_bubble_radius(mol, pressure, tension, gas_constant, temperature, .5 * upper, 2 * upper);
    if (!radius.converged)
        throw std::runtime_error("Step 12 film capillary solve failed.");
    const double r = radius.radius, gas_pressure = pressure + 2 * tension / r;
    const double gas_density = gas_pressure * molar_mass / (gas_constant * temperature);
    const auto slip = Physics::celata2007_bubble_rise_velocity(r, density, gas_density, viscosity, tension, 9.81);
    if (!slip.converged)
        throw std::runtime_error("Step 12 film Celata solve failed.");
    const auto transfer = Physics::bubble_mass_transfer(
        BubbleMassTransferMode::FengMichaelidesRigid, diffusivity, r, density, viscosity, slip.velocity);
    return EqmomFilmValues{transfer.coefficient, 4 * pi * r * r, 1e-5 * gas_pressure};
}

// Run 19, Step 12, cell 24276, node 348. Accepted half 110 starts from inversion 219.
EqmomEventBatch annular_half_110(const EqmomPopulationSchema& schema, bool corrector18)
{
    auto events = batch(schema, 1.9531249999954481e-07);
    events.start_time_s = .022536132812500005;
    events.bulk_volume_m3 = corrector18 ? 1.3629438626568512e-06 : 1.3629438626713712e-06;
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    // The trace omits diffusivity. Infer it from the leading component's exit CDF and
    // the recorded dissolved endpoint using the same capillary and transfer laws.
    if (corrector18)
        events.film = EqmomImplicitFilm{7, 1.3620730859614759e-06,
            eqmom_source_detail::FrozenMassFilmLaw(
                annular_step12_film, 332.576608175589, .071026825530101298, 1512.8920537046288, 1.00223245333e-08)};
    else
        events.film = EqmomImplicitFilm{7, 1.362071927165067e-06,
            eqmom_source_detail::FrozenMassFilmLaw(
                annular_step12_film, 332.57660815738939, .071026825532355772, 1512.8920537159518, 1.00223245301e-08)};
    return events;
}

// Independently bracket the preimage of the lower outlet at a given dissolved endpoint.
double lower_exit_integral(const EqmomPopulationSchema& schema, const EqmomEventBatch& events, double dissolved,
    std::span<const EqmomPrimaryComponent> components)
{
    const auto& segment = schema.segments().front();
    const double concentration = dissolved / events.film->liquid_volume_m3;
    double lo = 0., hi = .002;
    for (unsigned iteration = 0; iteration < 60; ++iteration)
    {
        const double x = std::midpoint(lo, hi);
        const double root = std::lerp(std::cbrt(segment.lower_mass_kg), std::cbrt(segment.upper_mass_kg), x);
        const double kg = root * root * root;
        const auto law = events.film->values({0, 0, kg, x}, 0);
        const double change = events.duration_s * law.coefficient_m_per_s * law.transfer_area_m2 *
                              (concentration - law.equilibrium_mol_per_m3) * schema.mixture_molar_mass_kg_per_mol();
        if (kg + change <= segment.lower_mass_kg)
            lo = x;
        else
            hi = x;
    }
    Sum count;
    for (const auto& c : components)
        count += c.weight * boost::math::ibeta(c.local_mean / c.width, (1 - c.local_mean) / c.width, lo);
    return count.value();
}

void compare_routed_film(const EqmomPopulationAdvance& actual, const EqmomPopulationAdvance& expected);

struct FilmObservables
{
    double exits = 0., squared_mass = 0., dissolved = 0.;
    std::array<double, 3> density{};
};

void check_continuous_film(const EqmomPopulationSchema& schema, const Initial& before, const EqmomEventBatch& events,
    EqmomInversionStatus status, FilmObservables& observed)
{
    const auto step = advance_eqmom_population(schema, before.species, before.population, events);
    ASSERT_TRUE(step.accepted()) << step.diagnostic;
    ASSERT_EQ(step.replay.size(), 1u);
    const auto& record = *step.replay.front();
    ASSERT_TRUE(record.dissolved_film && record.dissolved_film->includes_lower_outlet);
    EXPECT_FALSE(record.beta_reduction);
    const auto fit = invert_eqmom_segment(schema, 0, record.predecessor_moments.segment(schema, 0));
    ASSERT_EQ(fit.status, status);
    ASSERT_EQ(fit.active_components, status == EqmomInversionStatus::BlendedKernels ? 5u
                                     : status == EqmomInversionStatus::ThreeKernels ? 3u
                                                                                    : 2u);
    const auto components = std::span{fit.components}.first(fit.active_components);
    ASSERT_EQ(record.predecessor_samples.size(), 4 * components.size());
    Sum exits, squared_mass, analytic;
    for (const auto& allocation : record.allocations)
        if (allocation.kind == EqmomAllocationKind::LowerOutlet)
            exits += allocation.count;
    observed.exits = exits.value();
    EXPECT_GT(observed.exits, 0.);
    const auto& catalog = schema.catalog();
    observed.dissolved = step.endpoint->species.amount(catalog, 7, Phase::Dissolved);
    near_source(observed.exits, lower_exit_integral(schema, events, observed.dissolved, components),
        EqmomSourceControls{}.integration_relative_tolerance);
    near_source(step.endpoint->population.number + observed.exits, before.population.number, source_roundoff);
    near_source(observed.dissolved + mass(schema, *step.endpoint),
        before.species.amount(catalog, 7, Phase::Dissolved) +
            before.species.amount(catalog, 7, Phase::Dispersed, schema.population()),
        source_roundoff);
    for (const auto& point : record.predecessor_samples)
        squared_mass += point.weight * point.physical_mass_kg * point.physical_mass_kg;
    observed.squared_mass = squared_mass.value();

    // A four-point rule integrates (b + a X)^6. Evaluate it again by the Beta moment recurrence.
    const double b = std::cbrt(schema.segments()[0].lower_mass_kg);
    const double a = std::cbrt(schema.segments()[0].upper_mass_kg) - b;
    constexpr std::array locations{.00012625, .0025, .0075};
    for (const auto& c : components)
    {
        ASSERT_GT(c.width, 0.);
        check_endpoint_panel(schema, 0, c, 0., 1.);
        double moment = c.weight;
        unsigned k = 0;
        for (double coefficient : {1., 6., 15., 20., 15., 6., 1.})
        {
            analytic += coefficient * std::pow(b, 6 - k) * std::pow(a, k) * moment;
            moment *= (c.local_mean + k * c.width) / (1 + k * c.width);
            ++k;
        }
        for (std::size_t j = 0; j < locations.size(); ++j)
            observed.density[j] += eqmom_source_detail::density(EqmomKernelKind::Beta, c, locations[j]);
    }
    near_source(observed.squared_mass, analytic.value(), source_roundoff);
}

TEST(EqmomOverlapTest, Step12Cell24276Inversion219KeepsHalf110DissolutionContinuous)
{
    const auto schema = annular_overlap_schema();
    const std::array<EqmomExpandedMoments, 2> midpoint{
        EqmomExpandedMoments{{17260795520.973778, 41887396.482858531, 118936.25843772753, 389.15917890546029,
            1.572207176378557, 0., 0., 0., 0., 0.}},
        EqmomExpandedMoments{{17260857987.343651, 41887563.403625242, 118936.24028517958, 389.15795142790927,
            1.5721985958826246, 0., 0., 0., 0., 0.}}};
    constexpr std::array gas{3.0066185504601014e-08, 3.0066191320682522e-08};
    constexpr std::array dissolved{2.8645071688804582e-05, 2.8645047371816113e-05};
    constexpr std::array old_solved{2.8644996991017303e-05, 2.8644958610374591e-05};
    constexpr std::array old_exits{170469161.51581118, 21685.436779083491};
    // Independent implicit balance and lower-tail integration of the compact rules.
    constexpr std::array expected_exits{6494.64668150021, 6492.95152014003};
    constexpr std::array old_leading{
        EqmomPrimaryComponent{1355683895.7092071, .00041275055629134088, 0., .00020637527814567044},
        EqmomPrimaryComponent{17260840706.656864, .0024266849869699243, 0., .00041273622538832419}};
    std::array<FilmObservables, 2> data{};
    for (std::size_t i = 0; i < data.size(); ++i)
    {
        SCOPED_TRACE(18 + i);
        const auto events = annular_half_110(schema, i == 0);
        // The other logged components contribute just 0.012452 exits at 18 and <1e-289 at 19.
        near_source(lower_exit_integral(schema, events, old_solved[i], std::span{old_leading}.subspan(i, 1)),
            old_exits[i], EqmomSourceControls{}.integration_relative_tolerance);
        const double number = midpoint[i].moments[0];
        auto before = initial(schema, number, gas[i], midpoint[i]);
        before.species.set_amount(schema.catalog(), 7, Phase::Dissolved, dissolved[i]);
        ASSERT_EQ(eqmom_unpack_moments(schema, number, std::array{gas[i]}, before.population.shape), midpoint[i]);
        ASSERT_NO_FATAL_FAILURE(
            check_continuous_film(schema, before, events, EqmomInversionStatus::ThreeKernels, data[i]));
        const auto legacy = eqmom_source_detail::advance_once(schema, before.species, before.population, events, {},
            nullptr, false, nullptr, nullptr, RulePolicy::Legacy);
        compare_routed_film(advance_eqmom_population(schema, before.species, before.population, events), legacy);
        near_source(data[i].exits, expected_exits[i], 1e-3);
        std::ostringstream metrics;
        metrics.precision(17);
        metrics << data[i].exits << ' ' << data[i].squared_mass;
        for (const double value : data[i].density)
            metrics << ' ' << value;
        RecordProperty(i == 0 ? "corrector18_exits_kg2_densities" : "corrector19_exits_kg2_densities", metrics.str());
        metrics.str("");
        metrics << data[i].dissolved;
        RecordProperty(i == 0 ? "corrector18_dissolved_moles" : "corrector19_dissolved_moles", metrics.str());
    }
    near_source(data[1].exits, data[0].exits, 1e-3);
    near_source(data[1].squared_mass, data[0].squared_mass, 1e-3);
    near_source(data[1].density, data[0].density, 1e-3);
}

TEST(EqmomOverlapTest, ContinuousFilmAndSquaredMassCrossBothBetaBlendRamps)
{
    using enum EqmomInversionStatus;
    const auto schema = annular_overlap_schema();
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 0};
    const auto events = annular_half_110(schema, true);
    // Keep the primaries within six standard deviations and both endpoint
    // shapes above two on the fraction sweep. Use balanced populations on
    // the left-shape sweep so only the endpoint activation changes.
    for (bool endpoint : {false, true})
    {
        SCOPED_TRACE(endpoint);
        std::ostringstream metrics;
        metrics.precision(17);
        const auto sample = [&](double parameter, EqmomInversionStatus expected, FilmObservables& result)
        {
            SCOPED_TRACE(parameter);
            constexpr double count = 1.7e10, width = .00041275;
            const double fraction = endpoint ? .25 : parameter;
            const double left = endpoint ? parameter * width : .00242668;
            const double right = endpoint ? .004 : .0075;
            EqmomExpandedMoments raw{std::vector<double>(schema.total_moment_width())};
            auto beta = raw.segment(schema, 0);
            Rational low = Rational(count) * (1 - Rational(fraction)), high = Rational(count) * Rational(fraction);
            for (unsigned k = 0; k < beta.size(); ++k)
            {
                beta[k] = (low + high).convert_to<double>();
                const Rational shift = k * Rational(width);
                low *= (Rational(left) + shift) / (1 + shift);
                high *= (Rational(right) + shift) / (1 + shift);
            }
            const double gas = coordinate.segment_mass_kg(beta) / schema.mixture_molar_mass_kg_per_mol();
            auto before = initial(schema, count, gas, raw);
            before.species.set_amount(schema.catalog(), 7, Phase::Dissolved, 2.8645071688804582e-05);
            ASSERT_NO_FATAL_FAILURE(check_continuous_film(schema, before, events, expected, result));
            metrics << parameter << ' ' << result.exits << ' ' << result.squared_mass << ' ';
        };
        const auto bounds = endpoint ? std::array{1.5, 1.75, 2.} : std::array{1e-4, std::sqrt(1e-7), 1e-3};
        std::array<FilmObservables, 17> sweep{};
        for (std::size_t i = 0; i < bounds.size(); ++i)
        {
            FilmObservables below, above;
            ASSERT_NO_FATAL_FAILURE(sample(bounds[i] * (1 - 1e-5), i == 0 ? ThreeKernels : BlendedKernels, below));
            ASSERT_NO_FATAL_FAILURE(sample(bounds[i] * (1 + 1e-5), i == 2 ? TwoKernels : BlendedKernels, above));
            near_source(above.exits, below.exits, 1e-3);
            near_source(above.density, below.density, 1e-3);
            near_source(above.squared_mass, below.squared_mass, 1e-3);
            if (i == 1)
                continue;
            (i == 0 ? sweep.front() : sweep.back()) = i == 0 ? below : above;
            FilmObservables left, right;
            ASSERT_NO_FATAL_FAILURE(sample(bounds[i] * (1 - 2e-5), i == 0 ? ThreeKernels : BlendedKernels, left));
            ASSERT_NO_FATAL_FAILURE(sample(bounds[i] * (1 + 2e-5), i == 2 ? TwoKernels : BlendedKernels, right));
            // Compare one-sided slopes in relative units, including at a flat shoulder.
            for (const auto field : {&FilmObservables::exits, &FilmObservables::squared_mass})
            {
                const double difference = (right.*field - above.*field) - (below.*field - left.*field);
                EXPECT_LT(std::abs(difference) / (1e-5 * below.*field), .01);
            }
        }
        // Uniform steps in the normalized ramp variable. The entering and leaving
        // densities can have opposite trends at the outlet, so allow a smooth minimum.
        for (std::size_t i = 1; i + 1 < sweep.size(); ++i)
        {
            const double t = static_cast<double>(i) / (sweep.size() - 1);
            const double parameter = endpoint ? 1.5 + .5 * t : std::pow(10., t - 4);
            ASSERT_NO_FATAL_FAILURE(sample(parameter, BlendedKernels, sweep[i]));
        }
        double variation = 0.;
        for (std::size_t i = 1; i < sweep.size(); ++i)
        {
            EXPECT_GT(sweep[i].squared_mass, sweep[i - 1].squared_mass);
            if (endpoint)
                EXPECT_LT(sweep[i].exits, sweep[i - 1].exits);
            const double change = std::abs(sweep[i].exits - sweep[i - 1].exits);
            EXPECT_LT(change, .25 * std::max(sweep.front().exits, sweep.back().exits));
            variation += change;
        }
        EXPECT_LT(variation, 2 * std::abs(sweep.front().exits - sweep.back().exits));
        if (endpoint)
        {
            // A cap only on the active left shoulder jumps when a dip
            // disappears at the transition from the left pin to the center.
            FilmObservables below, above;
            ASSERT_NO_FATAL_FAILURE(sample(1.13071208, ThreeKernels, below));
            ASSERT_NO_FATAL_FAILURE(sample(1.13071211, ThreeKernels, above));
            near_source(above.exits, below.exits, 1e-6);
            near_source(above.squared_mass, below.squared_mass, 1e-6);
        }
        else
        {
            FilmObservables small, large;
            ASSERT_NO_FATAL_FAILURE(sample(5e-5, ThreeKernels, small));
            ASSERT_NO_FATAL_FAILURE(sample(2e-3, TwoKernels, large));
        }
        RecordProperty(endpoint ? "shape_exits_kg2" : "fraction_exits_kg2", metrics.str());
    }
}

EqmomEventBatch native_step12_batch(const EqmomPopulationSchema& schema)
{
    auto events = batch(schema, 2.4414062497341016e-08);
    events.start_time_s = .022532812500000002;
    events.bulk_volume_m3 = 1.3628953392322849e-06;
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    events.birth_kernels = {make_eqmom_beta_birth_for_mean_mass(
        schema, 1127163807453175.2, 2.2765802001421209e-21, relative_birth, EqmomPhaseExchange::Dissolved)};
    events.film = EqmomImplicitFilm{7, 1.3627461292076972e-06,
        eqmom_source_detail::FrozenMassFilmLaw(
            annular_step12_film, 332.5000583546333, .07103630912850387, 1512.939678613845, 1.0008873067979198e-08)};
    return events;
}

constexpr EqmomPrimaryComponent run22_component{
    3.9650864519558457e-225, 0.00031797846115050261, 0., 0.00015645314887212966};

constexpr double run26_lo = .067245035662147207, run26_hi = .067245111727087276;

void check_run26_panel(double weight, bool discontinuous, unsigned depth, RulePolicy policy)
{
    const auto base = eqmom_test::run22_schema();
    std::vector<EqmomSegmentSpec> specs(base.segments().begin(), base.segments().end());
    specs[0].upper_mass_kg = 4.7804686164174462e-18;
    const EqmomPopulationSchema schema{std::make_shared<const SpeciesCatalog>(base.catalog()),
        base.catalog_fingerprint(), base.population(), eqmom_test::NativeOverlapGas{}, base.mass_scale_kg(), {{7, 1.}},
        std::move(specs), base.lower_boundary_policy(), base.upper_boundary_policy(), base.closure_versions()};
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 1};
    const double edge = schema.segments()[0].upper_mass_kg;
    for (double x : {run26_lo, run26_hi})
    {
        const double gap = 1 - coordinate.local_to_physical_mass_kg(x) / edge;
        ASSERT_GT(gap, 49e-6);
        ASSERT_LT(gap, 52e-6);
    }

    // The Run 26 bounds are exact. Use the neighboring cell's shape
    // and vary only its count to isolate the effect of binary units.
    auto donor = run22_component;
    donor.weight = weight;
    constexpr auto beta = EqmomKernelKind::Beta;
    // Complementary incomplete Beta integrals on the binary64 inputs,
    // evaluated independently with 100 decimal digits.
    constexpr double probability = 1.7963112901442789e-194;
    const double expected_count = weight * probability;
    const auto raw = eqmom_restricted_moments(beta, donor, 0., 1.);
    const auto native = coordinate.project_raw_moments(raw);
    eqmom_test::NativeOverlapInput pre(schema);
    auto block = pre.moments.segment(schema, 1);
    std::copy_n(native.begin(), block.size(), block.begin());
    pre.pack(1.);
    auto inversion = invert_eqmom_moments(schema, pre.moments);
    ASSERT_TRUE(inversion.valid());
    donor.physical_mean_kg = coordinate.segment_mass_kg(raw) / weight;
    inversion.segments[1].components[0] = donor;
    auto rule = build_eqmom_quadrature(schema, pre.moments, inversion);
    // Supply a probe inside the negative-drive interval so the two
    // zero-transfer cuts isolate this panel at dissolved increment zero.
    const double mid = std::midpoint(run26_lo, run26_hi);
    rule.points.push_back({1, 0, coordinate.local_to_physical_mass_kg(mid), mid, expected_count, false});
    for (std::size_t i = 2; i < rule.segment_offsets.size(); ++i)
        ++rule.segment_offsets[i];
    const auto& moles = pre.species.dispersedPopulations.front().amounts;
    const eqmom_event_detail::Frozen frozen{moles, pre.moments, inversion, rule, schema.scaled_mass(moles), weight};
    const EqmomSourceControls controls{.max_panel_refinements = depth};
    ASSERT_EQ(controls.integration_relative_tolerance, 2e-9);
    auto events = batch(schema, 1.);
    events.film = EqmomImplicitFilm{7, 1., [=](const EqmomSecondaryPoint& point, std::uint32_t)
        {
            const double x = point.local_coordinate;
            if (x <= run26_lo || x >= run26_hi)
                return EqmomFilmValues{1e-40, 1., 0.};
            const double loss = discontinuous && x > std::lerp(run26_lo, run26_hi, .37) ? 2e-22 : 1e-22;
            return EqmomFilmValues{loss / eqmom_test::hydrogen_kg_per_mol, 1., 2.};
        }};
    eqmom_event_detail::SourceWork work{schema, events, controls, frozen, false, nullptr, {}};
    work.routed_policy = policy;
    std::vector<EqmomSecondaryPoint> points;
    std::vector<eqmom_event_detail::FilmSample> samples;
    double solved = 0.;
    try
    {
        ASSERT_TRUE(eqmom_event_detail::solve_continuous_film(work, 0, 1., false, nullptr, solved, points, samples));
    }
    catch (const eqmom_event_detail::Failure& failure)
    {
        ASSERT_TRUE(discontinuous) << failure.message;
        EXPECT_EQ(failure.status, Status::IntegrationFailure);
        EXPECT_NE(failure.message.find("did not resolve destination moments and gross join transfers on donor 1"),
            std::string::npos)
            << failure.message;
        return;
    }
    ASSERT_FALSE(discontinuous);
    ASSERT_EQ(solved, 1.);
    Sum count;
    for (std::size_t i = 0; i < points.size(); ++i)
    {
        const auto& point = points[i];
        if (run26_lo < point.local_coordinate && point.local_coordinate < run26_hi)
        {
            count += point.weight;
            const double loss = point.physical_mass_kg - samples[i].mass;
            ASSERT_GT(loss, 0.);
            if (weight == 1e-113)
                EXPECT_EQ(std::fpclassify(point.weight), FP_SUBNORMAL);
            if (weight == 1e-100)
            {
                EXPECT_TRUE(std::isnormal(point.weight));
                EXPECT_EQ(std::fpclassify(point.weight * loss), FP_SUBNORMAL);
                EXPECT_EQ(std::fpclassify(point.weight *
                                          work.overlap->crossing_mass_kg(0, point.physical_mass_kg, samples[i].mass)),
                    FP_SUBNORMAL);
            }
        }
    }
    if (std::fpclassify(expected_count) == FP_SUBNORMAL)
    {
        const auto rule_on = [&](double lo, double hi)
        { return eqmom_source_detail::positive_rule(beta, donor, lo, hi, coordinate, 0, false, policy); };
        if (depth == 1)
        {
            ASSERT_TRUE(rule_on(run26_lo, run26_hi).empty());
            ASSERT_TRUE(rule_on(run26_lo, mid).empty());
            ASSERT_TRUE(rule_on(mid, run26_hi).empty());
        }
        else
        {
            // At this scale even an individual count has insufficient
            // precision. The positive rule itself rejects the candidate.
            ASSERT_TRUE(rule_on(run26_lo, run26_hi).empty());
            auto unit = donor;
            unit.weight = 1.;
            const auto candidates =
                eqmom_source_detail::positive_rule(beta, unit, run26_lo, run26_hi, coordinate, 0, false, policy);
            ASSERT_FALSE(candidates.empty());
            for (const auto& node : candidates)
            {
                const double tiny = weight * node.weight;
                ASSERT_EQ(std::fpclassify(tiny), FP_SUBNORMAL);
                // The packet-by-packet resolution bound was measured on the
                // legacy node layout. Both policies must still omit the panel.
                if (policy == RulePolicy::Legacy)
                    EXPECT_GT(
                        std::numeric_limits<double>::denorm_min() / tiny, controls.integration_relative_tolerance);
            }
        }
        // The order-four enclosing upper tail is largest (9.52e-183).
        ASSERT_TRUE(eqmom_source_detail::negligible_subnormal_count(beta, donor, run26_lo, run26_hi));
        EXPECT_EQ(count.value(), 0.);
    }
    else
    {
        EXPECT_FALSE(eqmom_source_detail::negligible_subnormal_count(beta, donor, run26_lo, run26_hi));
        near_source(count.value(), expected_count, controls.integration_relative_tolerance);
    }
}

TEST(EqmomOverlapTest, Run26Join0SubnormalMassProducts)
{
    for (const auto policy : rule_policies)
        check_run26_panel(1e-100, false, 6, policy);
}

TEST(EqmomOverlapTest, Run26Join0UnitWeight)
{
    for (const auto policy : rule_policies)
        check_run26_panel(1., false, 6, policy);
}

TEST(EqmomOverlapTest, Run26Join0NegligibleSubnormalCount)
{
    for (const auto policy : rule_policies)
    {
        // Retain certified subnormal nodes when their total is normal.
        check_run26_panel(1e-113, false, 6, policy);
        check_run26_panel(1e-120, false, 6, policy);
        // Formerly only the left child certified. Omit both children and their parent.
        check_run26_panel(6.918309709189419e-115, false, 1, policy);
    }
}

TEST(EqmomOverlapTest, Run26Join0UnresolvedNormalPanelStillFails)
{
    for (const auto policy : rule_policies)
        check_run26_panel(1., true, 6, policy);
}

void check_run27_film(RulePolicy policy)
{
    // Reproduce the Run 27 weight range with Beta(.08, 535). At equilibrium
    // the first panel extends from zero to the start of the overlap.
    const auto schema = eqmom_test::native_overlap_schema();
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 0};
    constexpr double width = 1. / (535. + .08);
    constexpr EqmomPrimaryComponent donor{1e9, .08 * width, 0., width};
    const auto raw = eqmom_restricted_moments(EqmomKernelKind::Beta, donor, 0., 1.);
    const auto native = coordinate.project_raw_moments(raw);
    eqmom_test::NativeOverlapInput pre(schema);
    auto block = pre.moments.segment(schema, 0);
    std::copy_n(native.begin(), block.size(), block.begin());
    pre.pack(1.);
    const auto inversion = invert_eqmom_moments(schema, pre.moments);
    ASSERT_TRUE(inversion.valid());
    const auto rule = build_eqmom_quadrature(schema, pre.moments, inversion);
    const auto& moles = pre.species.dispersedPopulations.front().amounts;
    const eqmom_event_detail::Frozen frozen{
        moles, pre.moments, inversion, rule, schema.scaled_mass(moles), donor.weight};
    auto events = batch(schema, 1.);
    events.film =
        EqmomImplicitFilm{7, 1., [](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{1., 1., 1.}; }};
    const EqmomSourceControls controls;
    eqmom_event_detail::SourceWork work{schema, events, controls, frozen, false, nullptr, {}};
    work.routed_policy = policy;
    std::vector<EqmomSecondaryPoint> points;
    std::vector<eqmom_event_detail::FilmSample> samples;
    double solved = 0.;
    ASSERT_TRUE(eqmom_event_detail::solve_continuous_film(work, 0, 1., false, nullptr, solved, points, samples));
    EXPECT_EQ(solved, 1.);

    Sum count;
    double peak = 0., tail = inf;
    for (const auto& point : points)
    {
        ASSERT_GT(point.weight, 0.);
        count += point.weight;
        if (point.physical_mass_kg < schema.segments()[1].lower_mass_kg)
        {
            peak = std::max(peak, point.weight);
            tail = std::min(tail, point.weight);
        }
    }
    near_source(count.value(), donor.weight, source_roundoff);
    ASSERT_EQ(std::ilogb(peak), 29);
    ASSERT_EQ(std::fpclassify(tail), FP_SUBNORMAL);
    EXPECT_EQ(std::scalbn(tail, -29), 0.);
}

TEST(EqmomOverlapTest, Run27LargeBetaPanelRetainsPositiveSubnormalFilmWeight)
{
    for (const auto policy : rule_policies)
        check_run27_film(policy);
}

constexpr double run28_lo = 0.74999228522417072, run28_hi = 0.74999263589579934;
constexpr double run28_mid = std::midpoint(run28_lo, run28_hi);
constexpr double run28_receiver_tolerance = 1e-11;

EqmomPopulationSchema run28_schema()
{
    const auto base = eqmom_test::native_overlap_schema();
    std::vector<EqmomSegmentSpec> specs(base.segments().begin(), base.segments().end());
    constexpr std::array lower{
        1.8667888253607224e-22, 2.0859589031446275e-18, 1.9664574287000397e-16, 2.1828076039362972e-14};
    constexpr std::array upper{4.7804686164174462e-18, 3.9345219113900975e-16, 4.4078864244546934e-14, inf};
    for (std::size_t i = 0; i < specs.size(); ++i)
    {
        specs[i].lower_mass_kg = lower[i];
        specs[i].upper_mass_kg = upper[i];
    }
    return {std::make_shared<const SpeciesCatalog>(base.catalog()), base.catalog_fingerprint(), base.population(),
        eqmom_test::NativeOverlapGas{}, base.mass_scale_kg(), {{7, 1.}}, std::move(specs), base.lower_boundary_policy(),
        base.upper_boundary_policy(), base.closure_versions()};
}

void add_run28_receiver(const EqmomPopulationSchema& schema, const eqmom_source_detail::EqmomOverlap& overlap,
    double before, double after, double weight, std::array<Sum, 3>& receiver)
{
    EXPECT_LT(before, schema.segments()[1].lower_mass_kg);
    EXPECT_GT(after, schema.segments()[1].lower_mass_kg);
    EXPECT_LT(after, schema.segments()[0].upper_mass_kg);
    const auto route = overlap.route(0, before, after, weight);
    EXPECT_EQ(route.outlet, eqmom_source_detail::OverlapOutlet::None);
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 1};
    const double local = coordinate.physical_mass_kg_to_local(after);
    route.for_each(
        [&](std::size_t segment, double part)
        {
            if (segment == 1)
            {
                const auto native = coordinate.native_packet(local, part);
                for (std::size_t k = 0; k < receiver.size(); ++k)
                    receiver[k] += native[k];
            }
        });
}

// Post-film masses in ascending quadrature-node order from the last comparison
// at the recorded 4.3077380349011428e-13 mol dissolved increment.
constexpr std::array run28_post_film_kg{
    std::array{2.0859868684776972e-18, 2.0859869311233565e-18, 2.0859870414498983e-18, 2.085987195495413e-18,
        2.0859873876954873e-18, 2.085987611104296e-18, 2.0859878576475425e-18, 2.0859881184146382e-18,
        2.0859883839808536e-18, 2.0859886447479933e-18, 2.085988891291321e-18, 2.0859891147002372e-18,
        2.0859893069004294e-18, 2.0859894609460554e-18, 2.0859895712726865e-18, 2.0859896339184e-18},
    std::array{2.0859868610714296e-18, 2.0859868923942597e-18, 2.0859869475575282e-18, 2.085987024580283e-18,
        2.0859871206803127e-18, 2.0859872323847067e-18, 2.0859873556563122e-18, 2.0859874860398358e-18,
        2.0859876188229144e-18, 2.0859877492064496e-18, 2.0859878724780755e-18, 2.0859879841824957e-18,
        2.085988080282555e-18, 2.0859881573053375e-18, 2.085988212468629e-18, 2.0859882437914723e-18},
    std::array{2.0859882586040137e-18, 2.0859882899268576e-18, 2.0859883450901516e-18, 2.0859884221129407e-18,
        2.085988518213013e-18, 2.0859886299174568e-18, 2.085988753189117e-18, 2.0859888835726995e-18,
        2.0859890163558375e-18, 2.0859891467394304e-18, 2.085989270011111e-18, 2.085989381715582e-18,
        2.0859894778156837e-18, 2.085989554838501e-18, 2.0859896100018165e-18, 2.085989641324674e-18}};

// Independently integrate the normalized Beta density and the Hermite
// transfer into (N, M1, Z) using 68-digit Gauss-Legendre nodes and recorded kg.
constexpr std::array run28_reference{
    std::array{8.0157952214787163e-189, 7.9512690009054319e-195, 3.0613834926224801e-201},
    std::array{3.8176700700090481e-189, 3.6926712778558439e-195, 1.3855875180911660e-201},
    std::array{4.1981251514661003e-189, 4.2585977230438876e-195, 1.6757959745281849e-201}};

TEST(EqmomOverlapTest, Run28Cell24409NarrowBetaPanelsRetainShapeAndReceiverMoments)
{
    const auto schema = run28_schema();
    const eqmom_coordinate_detail::EqmomSegmentCoordinate donor{schema, 0};
    const eqmom_source_detail::EqmomOverlap overlap(schema);
    constexpr std::array bounds{
        std::pair{run28_lo, run28_hi}, std::pair{run28_lo, run28_mid}, std::pair{run28_mid, run28_hi}};
    std::array<std::array<double, 3>, bounds.size()> routed{};
    for (std::size_t panel = 0; panel < bounds.size(); ++panel)
    {
        SCOPED_TRACE(panel);
        const auto [lo, hi] = bounds[panel];
        const auto nodes = eqmom_source_detail::positive_rule(
            EqmomKernelKind::Beta, run28_donor, lo, hi, donor, 0, false, RulePolicy::Legacy);
        ASSERT_EQ(nodes.size(), run28_post_film_kg[panel].size());
        // Symmetric Gauss-Legendre nodes have equal geometric weights. Their
        // probability ratio depends only on the analytic Beta density, and
        // exposes the former end-to-end weight adjustments of order 1e-7.
        const double a = run28_donor.local_mean / run28_donor.width;
        const double b = (1. - run28_donor.local_mean) / run28_donor.width;
        for (std::size_t j = 0; j < nodes.size() / 2; ++j)
        {
            const auto& left = nodes[j];
            const auto& right = nodes[nodes.size() - 1 - j];
            const double dx = right.local - left.local;
            const double log_ratio =
                (a - 1) * std::log1p(dx / left.local) + (b - 1) * std::log1p(-dx / (1 - left.local));
            near_source(right.weight / left.weight, std::exp(log_ratio), run28_receiver_tolerance);
        }
        std::array<Sum, 3> receiver{};
        for (std::size_t j = 0; j < nodes.size(); ++j)
            add_run28_receiver(schema, overlap, donor.local_to_physical_mass_kg(nodes[j].local),
                run28_post_film_kg[panel][j], nodes[j].weight, receiver);
        for (std::size_t k = 0; k < receiver.size(); ++k)
            routed[panel][k] = receiver[k].value();
        near_source(routed[panel], run28_reference[panel], run28_receiver_tolerance);
    }
    for (std::size_t k : {1u, 2u})
    {
        const double split = routed[1][k] + routed[2][k];
        const double error = std::abs(routed[0][k] - split) / std::max(routed[0][k], split);
        RecordProperty(k == 1 ? "M1_relative_error" : "Z_relative_error", error);
        EXPECT_LE(error, run28_receiver_tolerance);
    }
}

double run28_gain_kg(double x)
{
    return std::lerp(8.9441446796855e-23, 8.9441496696146e-23, (x - run28_lo) / (run28_hi - run28_lo));
}

void check_run28_film(RulePolicy policy)
{
    const auto schema = run28_schema();
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 0};
    eqmom_test::NativeOverlapInput pre(schema);
    const auto block = pre.moments.segment(schema, 0);
    block[0] = run28_donor.weight;
    block[1] = 287489385.16043586;
    block[2] = 1860987.4839090877;
    pre.pack(1.);
    const auto inversion = invert_eqmom_moments(schema, pre.moments);
    ASSERT_TRUE(inversion.valid());
    const auto& primary = inversion.segments[0].components[0];
    ASSERT_EQ(primary.weight, run28_donor.weight);
    near_source(primary.local_mean, run28_donor.local_mean, 16 * std::numeric_limits<double>::epsilon());
    near_source(primary.width, run28_donor.width, 16 * std::numeric_limits<double>::epsilon());
    auto rule = build_eqmom_quadrature(schema, pre.moments, inversion);
    // Bracket the growth interval with a probe carrying its integrated
    // count, too small to change any represented predecessor moment.
    rule.points.push_back(
        {0, 0, coordinate.local_to_physical_mass_kg(run28_mid), run28_mid, 1.2308759206414489e-179, false});
    for (std::size_t i = 1; i < rule.segment_offsets.size(); ++i)
        ++rule.segment_offsets[i];
    const auto& moles = pre.species.dispersedPopulations.front().amounts;
    const eqmom_event_detail::Frozen frozen{
        moles, pre.moments, inversion, rule, schema.scaled_mass(moles), run28_donor.weight};
    auto events = batch(schema, 1.);
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    events.film = EqmomImplicitFilm{7, 1., [](const EqmomSecondaryPoint& point, std::uint32_t)
        {
            const double x = point.local_coordinate;
            // Outside the interval the drive reverses but the displacement rounds to zero.
            if (x < run28_lo || x >= run28_hi)
                return EqmomFilmValues{1e-40, 1., 2.};
            // Affine fit to the recorded positive film displacement in kg.
            return EqmomFilmValues{run28_gain_kg(x) / eqmom_test::hydrogen_kg_per_mol, 1., 0.};
        }};
    const EqmomSourceControls controls;
    eqmom_event_detail::SourceWork work{schema, events, controls, frozen, false, nullptr, {}};
    work.routed_policy = policy;
    ASSERT_TRUE(work.overlap);
    std::vector<EqmomSecondaryPoint> points;
    std::vector<eqmom_event_detail::FilmSample> samples;
    double solved = 0.;
    try
    {
        ASSERT_TRUE(eqmom_event_detail::solve_continuous_film(work, 0, 1., false, nullptr, solved, points, samples));
    }
    catch (const eqmom_event_detail::Failure& failure)
    {
        FAIL() << failure.message;
    }
    EXPECT_EQ(solved, 1.);
    ASSERT_EQ(points.size(), samples.size());
    std::array<Sum, 3> receiver{};
    std::size_t left = 0, right = 0;
    for (std::size_t j = 0; j < points.size(); ++j)
    {
        const auto& point = points[j];
        if (point.local_coordinate <= run28_lo || point.local_coordinate >= run28_hi)
            continue;
        if (point.local_coordinate < run28_mid)
            ++left;
        else
            ++right;
        add_run28_receiver(schema, *work.overlap, point.physical_mass_kg, samples[j].mass, point.weight, receiver);
    }
    if (policy == RulePolicy::Legacy)
    {
        EXPECT_EQ(left, run28_post_film_kg[1].size());
        EXPECT_EQ(right, run28_post_film_kg[2].size());
    }
    else
    {
        EXPECT_GT(left, 0u);
        EXPECT_GT(right, 0u);
    }
    for (std::size_t k = 0; k < receiver.size(); ++k)
        near_source(receiver[k].value(), run28_reference[1][k] + run28_reference[2][k], run28_receiver_tolerance);
}

TEST(EqmomOverlapTest, Run28Cell24409ContinuousFilmAcceptsTheRoutedNarrowPanel)
{
    check_run28_film(RulePolicy::Legacy);
}

TEST(EqmomOverlapTest, Run28Cell24409KernelAdaptedContinuousFilmAcceptsTheRoutedNarrowPanel)
{
    check_run28_film(RulePolicy::KernelAdapted);
}

// Freeze a forward transfer inside one overlap, with all predecessors below the
// receiving edge. Independently integrate the normalized Beta density, the
// Hermite branch, the conditional crossing kg, and both cubic native packets.
template<class Gain>
void check_routed_beta_panel(const EqmomPopulationSchema& schema, std::size_t donor,
    const EqmomPrimaryComponent& kernel, double lo, double hi, int lift, Gain gain)
{
    namespace E = eqmom_event_detail;
    using Rule = boost::math::quadrature::gauss<long double, 30>;
    const auto receiver = donor + 1;
    const auto specs = schema.segments();
    const auto orders = schema.total_moment_width();
    const auto traffic = orders + 4 * donor;
    const auto uptake = orders + 4 * (specs.size() - 1);
    const auto slots = uptake + 5;
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, donor};
    const eqmom_source_detail::EqmomOverlap overlap(schema);
    const auto root_delta = [](long double kg, long double base, long double base_root)
    {
        const long double root = std::cbrt(kg);
        return (kg - base) / (root * root + root * base_root + base_root * base_root);
    };
    const long double a = static_cast<long double>(kernel.local_mean) / kernel.width;
    const long double b = (1.L - kernel.local_mean) / kernel.width;
    const long double log_count = std::log(std::scalbn(static_cast<long double>(kernel.weight), lift));
    const long double log_beta = std::lgamma(a) + std::lgamma(b) - std::lgamma(a + b);
    const long double band_base = specs[receiver].lower_mass_kg;
    const long double band_root = std::cbrt(band_base);
    const long double band_width = root_delta(specs[donor].upper_mass_kg, band_base, band_root);
    const auto reference = [&](unsigned panels)
    {
        std::vector<long double> sums(slots);
        for (unsigned p = 0; p < panels; ++p)
        {
            const long double left = std::lerp(
                static_cast<long double>(lo), static_cast<long double>(hi), static_cast<long double>(p) / panels);
            const long double right = std::lerp(
                static_cast<long double>(lo), static_cast<long double>(hi), static_cast<long double>(p + 1) / panels);
            const long double half = (right - left) / 2;
            for (std::size_t j = 0; j < Rule::abscissa().size(); ++j)
                for (int sign : {-1, 1})
                {
                    const long double x = std::midpoint(left, right) + sign * half * Rule::abscissa()[j];
                    const double before = coordinate.local_to_physical_mass_kg(static_cast<double>(x));
                    const double after = before + gain(static_cast<double>(x));
                    EXPECT_LT(before, band_base);
                    EXPECT_GT(after, band_base);
                    EXPECT_LT(after, specs[donor].upper_mass_kg);
                    const long double weight =
                        half * Rule::weights()[j] *
                        std::exp(log_count - log_beta + (a - 1) * std::log(x) + (b - 1) * std::log1p(-x));
                    const long double s = root_delta(after, band_base, band_root) / band_width;
                    const long double crossing = s * s * (3 - 2 * s);
                    const auto add_native = [&](std::size_t segment, long double count)
                    {
                        const auto offset = schema.moment_offset(segment);
                        const long double base = specs[segment].lower_mass_kg;
                        const long double root = std::cbrt(base);
                        const long double width = root_delta(specs[segment].upper_mass_kg, base, root);
                        const long double y = root_delta(after, base, root) / width;
                        sums[offset] += count;
                        sums[offset + 1] += count * y;
                        sums[offset + 2] += count * y * y * (3 * root + width * y) / (3 * root + width);
                    };
                    add_native(donor, weight * (1 - crossing));
                    add_native(receiver, weight * crossing);
                    const long double crossing_kg = boost::math::quadrature::gauss<long double, 5>::integrate(
                        [&](long double u)
                        {
                            const long double root = band_root + u * band_width;
                            return root * root * root * 6 * u * (1 - u);
                        },
                        0.L, s);
                    sums[traffic] += weight * crossing;
                    sums[traffic + 1] += weight * crossing_kg;
                    sums[uptake] += weight * (static_cast<long double>(after) - before);
                }
        }
        return std::vector<double>(sums.begin(), sums.end());
    };
    const auto expected = reference(16);
    const double tolerance = EqmomSourceControls{}.integration_relative_tolerance;
    near_source(reference(8), expected, tolerance / 8);
    ASSERT_GT(expected[schema.moment_offset(receiver) + 2], 0.);
    ASSERT_GT(expected[traffic + 1], 0.);
    for (const auto policy : rule_policies)
    {
        SCOPED_TRACE(static_cast<int>(policy));
        std::array<E::MomentSums, 2> sums{E::MomentSums(slots), E::MomentSums(slots)};
        const double mid = std::midpoint(lo, hi);
        const std::array bounds{std::pair{lo, hi}, std::pair{lo, mid}, std::pair{mid, hi}};
        for (std::size_t p = 0; p < bounds.size(); ++p)
        {
            const auto [left, right] = bounds[p];
            // Production freezes the parent on Legacy. Only the two
            // children use the tighter routed predecessor certificate.
            const bool adapted = p != 0 && policy == RulePolicy::KernelAdapted;
            eqmom_source_detail::PanelStatistics stats;
            const auto nodes =
                adapted ? eqmom_source_detail::routed_positive_rule(
                              {EqmomKernelKind::Beta, kernel, left, right, 0, false, false}, coordinate, &stats)
                        : eqmom_source_detail::positive_rule(
                              EqmomKernelKind::Beta, kernel, left, right, coordinate, 0, false, RulePolicy::Legacy);
            ASSERT_EQ(nodes.size(), adapted ? 4u : 16u);
            EXPECT_EQ(stats.fallbacks, 0u);
            for (const auto& node : nodes)
            {
                const double before = coordinate.local_to_physical_mass_kg(node.local);
                E::add_film_signature(schema, overlap, sums[p != 0], donor, node.local, before,
                    before + gain(node.local), node.weight, lift);
            }
        }
        near_source(E::values(sums[0]), expected, tolerance);
        near_source(E::values(sums[1]), expected, tolerance);
        EXPECT_TRUE(E::same_signature(E::values(sums[0]), E::values(sums[1]), tolerance));
    }
}

TEST(EqmomOverlapTest, Run28Cell24409RoutedPanelPoliciesMatchIndependentIntegration)
{
    check_routed_beta_panel(run28_schema(), 0, run28_donor, run28_lo, run28_hi, 596, run28_gain_kg);
}

TEST(EqmomEndpointQuadratureTest, ExhaustedFilmTailRequiresNormalParentAndAllFiveBounds)
{
    using eqmom_source_detail::negligible_subnormal_count;
    constexpr auto beta = EqmomKernelKind::Beta;
    constexpr EqmomPrimaryComponent uniform{0x1p-1022, .5, 0., .5};
    EXPECT_FALSE(negligible_subnormal_count(beta, uniform, 0., .25));
    EXPECT_FALSE(negligible_subnormal_count(beta, {0x1p-1023, .5, 0., .5}, 0., 0x1p-201));
    // For an exponential at t=153 only the order-four enclosing
    // probability exceeds 2^-200. At t=156 all five are below it.
    constexpr EqmomPrimaryComponent exponential{0x1p-810, 1., 0., 1.};
    EXPECT_FALSE(negligible_subnormal_count(EqmomKernelKind::ShiftedGamma, exponential, 153., 154.));
    EXPECT_TRUE(negligible_subnormal_count(EqmomKernelKind::ShiftedGamma, exponential, 156., 157.));
}

TEST(EqmomEndpointQuadratureTest, Run22Step9Cell24408PreservesParentOnSubnormalJoinPanel)
{
    const auto schema = eqmom_test::run22_schema();
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 1};
    constexpr auto beta = EqmomKernelKind::Beta;
    constexpr double lo = .033623661420796161, hi = .034674400840196039;
    ASSERT_LT(coordinate.local_to_physical_mass_kg(hi), schema.segments()[0].upper_mass_kg);
    const auto restricted = eqmom_restricted_moments(beta, run22_component, lo, hi);
    ASSERT_EQ(std::fpclassify(restricted[0]), FP_SUBNORMAL);
    ASSERT_EQ(restricted[4], 3 * std::numeric_limits<double>::denorm_min());
    ASSERT_LT(restricted[0] / run22_component.weight, 0x1p-200);
    const auto parent = eqmom_restricted_moments(beta, run22_component, 0., 1.);
    EXPECT_EQ(eqmom_restricted_moments(beta, run22_component, 0., lo), parent);
    for (std::size_t k = 0; k < parent.size(); ++k)
        EXPECT_EQ(parent[k] + restricted[k], parent[k]);
    EXPECT_EQ(coordinate.segment_mass_kg(restricted), 0.);
    for (const auto policy : rule_policies)
    {
        EXPECT_TRUE(
            eqmom_source_detail::positive_rule(beta, run22_component, lo, hi, coordinate, 0, false, policy).empty());
        eqmom_source_detail::PositiveRuleCache cache{lo, hi, {}};
        EXPECT_TRUE(eqmom_source_detail::cached_positive_rule(beta, run22_component, lo, hi, coordinate, cache, policy)
                .empty());
        check_endpoint_panel(schema, 1, run22_component, 0., 1., 0, false, 1., policy);
    }
}

void check_run22_film(RulePolicy policy)
{
    const auto schema = eqmom_test::run22_schema();
    const auto& spec = schema.segments()[1];
    const auto& donor = run22_component;
    constexpr double rate = 1. / 64.;
    const double b = std::cbrt(spec.lower_mass_kg), a = std::cbrt(spec.upper_mass_kg) - b;
    const double x1 = donor.local_mean;
    const double x2 = x1 * (x1 + donor.width) / (1. + donor.width);
    const double x3 = x2 * (x1 + 2. * donor.width) / (1. + 2. * donor.width);
    const double excess_kg = donor.weight * a * (3. * b * b * x1 + a * (3. * b * x2 + a * x3));
    const double initial_kg = donor.weight * spec.lower_mass_kg + excess_kg;

    eqmom_test::NativeOverlapInput pre(schema);
    auto block = pre.moments.segment(schema, 1);
    block[0] = donor.weight;
    block[1] = donor.weight * x1;
    block[2] = donor.weight * (3. * b * x2 + a * x3) / (3. * b + a);
    pre.pack(0.);
    const double molar_mass = schema.mixture_molar_mass_kg_per_mol();
    near_source(pre.species.amount(schema.catalog(), 7, Phase::Dispersed, schema.population()) * molar_mass, initial_kg,
        source_roundoff);

    constexpr double dt = 1.e-4 / 8192;
    auto events = batch(schema, dt);
    events.start_time_s = .0223 - dt;
    // At this stock scale the dissolved concentration stays negligible beside equilibrium.
    // Shrink toward a point just below Join 0, crossing its lower edge.
    const double lower = spec.lower_mass_kg * (1 - 0x1p-10);
    const double loss_kg = rate * (excess_kg + donor.weight * (spec.lower_mass_kg - lower));
    const auto film = [lower, molar_mass](double equilibrium)
    {
        return EqmomImplicitFilm{7, 1., [=](const EqmomSecondaryPoint& p, std::uint32_t)
            {
                const double excess = std::max(0., p.physical_mass_kg - lower);
                return EqmomFilmValues{(rate / dt) * excess / molar_mass, 1., equilibrium};
            }};
    };
    events.film = film(1.);
    const EqmomSubstepControls controls{.relative_tolerance = .02, .absolute_moment_tolerance = 0.};
    namespace E = eqmom_source_detail;
    const auto stages = [&](const CellSpeciesState&, double start, double duration)
    {
        auto stage = events;
        stage.start_time_s = start;
        stage.duration_s = duration;
        return stage;
    };
    const auto full = E::advance_once(
        schema, pre.species, pre.population, events, controls.source, nullptr, false, nullptr, nullptr, policy);
    ASSERT_TRUE(full.accepted()) << full.diagnostic;
    const auto result = E::advance_substepped(schema, pre.species, pre.population, events, controls, stages, nullptr,
        nullptr, false, nullptr, nullptr, policy);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    for (const auto* advance : {&full, &result})
    {
        ASSERT_EQ(advance->crossings.size(), 3u);
        const auto& join = advance->crossings[0];
        ASSERT_EQ(join.right_incidence.size(), 1u);
        EXPECT_GT(join.right_incidence.front(), 0.);
        EXPECT_GT(join.backward_count, 0.);
        EXPECT_EQ(join.forward_count, 0.);
        for (std::size_t r : {1u, 2u})
        {
            EXPECT_EQ(advance->crossings[r].forward_count, 0.);
            EXPECT_EQ(advance->crossings[r].backward_count, 0.);
        }
        const auto& endpoint = *advance->endpoint;
        near_source(endpoint.moments.segment(schema, 0).front(), join.backward_count, source_roundoff);
        near_source(endpoint.moments.segment(schema, 1).front() + join.backward_count, donor.weight, source_roundoff);
        near_source(endpoint.population.number, donor.weight, source_roundoff);
        const double dispersed = mass(schema, endpoint) * molar_mass;
        const double dissolved = endpoint.species.amount(schema.catalog(), 7, Phase::Dissolved) * molar_mass;
        near_source(dispersed + dissolved, initial_kg, source_roundoff);
        near_source(dissolved, loss_kg, advance == &full ? source_roundoff : controls.relative_tolerance);
    }

    // Reverse the drive on the same predecessor. The tiny uptake leaves
    // the dissolved stock unchanged on its own lattice but grows the donor.
    pre.pack(1.);
    events.film = film(0.);
    const auto growth = E::advance_substepped(schema, pre.species, pre.population, events, controls, stages, nullptr,
        nullptr, false, nullptr, nullptr, policy);
    ASSERT_TRUE(growth.accepted()) << growth.diagnostic;
    EXPECT_EQ(growth.crossings[0].backward_count, 0.);
    near_source(growth.endpoint->population.number, donor.weight, source_roundoff);
    near_source(mass(schema, *growth.endpoint) * molar_mass - initial_kg, loss_kg, controls.relative_tolerance);
}

TEST(EqmomOverlapTest, Run22ContinuousFilmConservesTinyBetaDonorAcrossJoin0)
{
    for (const auto policy : rule_policies)
        check_run22_film(policy);
}

constexpr double overlap_floor_kg = 1.67e-27;

TEST(EqmomOverlapTest, ContinuousOverlapFloorRetainsTheNativeDonorUnlessSupportIsLost)
{
    const auto schema = eqmom_test::native_overlap_schema();
    const auto& donor = schema.segments()[1];
    const double molar_mass = schema.mixture_molar_mass_kg_per_mol();
    const double target = eqmom_test::overlap_mass(schema, 1, .75);
    // In one second a bubble moves 1/8 of the way to the target in kg.
    // The Beta(2,2) count above the preimage of the overlap start is
    // (1-x)^2 (1+2x). Even counting that whole tail at the donor cut is safe.
    constexpr double count = 0x1p-36;
    const double preimage = (8 * schema.segments()[2].lower_mass_kg - target) / 7;
    const double low = std::cbrt(donor.lower_mass_kg);
    const double x = (std::cbrt(preimage) - low) / (std::cbrt(donor.upper_mass_kg) - low);
    ASSERT_LT(count * (1 - x) * (1 - x) * (1 + 2 * x) * donor.upper_mass_kg, overlap_floor_kg);
    ASSERT_GT(count * donor.upper_mass_kg, overlap_floor_kg);
    for (const auto [number, goal] : {std::pair{count, target}, std::pair{4096 * count, target},
             std::pair{count / 16, eqmom_test::overlap_mass(schema, 1, 1.25)}})
    {
        SCOPED_TRACE(number);
        eqmom_test::NativeOverlapInput pre(schema);
        pre.beta22(1, number);
        pre.pack(1.);
        auto events = batch(schema, 1.);
        events.film = EqmomImplicitFilm{7, 1., [=](const EqmomSecondaryPoint& p, std::uint32_t)
            { return EqmomFilmValues{goal / (8 * molar_mass), 1., p.physical_mass_kg / goal}; }};
        const auto ordinary = advance_eqmom_population(schema, pre.species, pre.population, events);
        ASSERT_TRUE(ordinary.accepted()) << ordinary.diagnostic;
        const auto& crossing = ordinary.crossings.at(1);
        ASSERT_GT(crossing.forward_count, 0.);
        ASSERT_TRUE(std::isnormal(crossing.left_incidence.at(0)));
        const auto controlled = advance_eqmom_population(
            schema, pre.species, pre.population, events, {.minimum_overlap_transfer_mass_kg = overlap_floor_kg});
        ASSERT_TRUE(controlled.accepted()) << controlled.diagnostic;
        const auto& next = *controlled.endpoint;
        if (number != count)
        {
            // Ordinary routing applies above the floor and when any part exits the support.
            if (number > count)
                EXPECT_GT(crossing.left_incidence.front(), overlap_floor_kg);
            else
                EXPECT_LT(number * goal, overlap_floor_kg);
            EXPECT_EQ(next.moments, ordinary.endpoint->moments);
            EXPECT_EQ(controlled.crossings.at(1).forward_count, crossing.forward_count);
            EXPECT_EQ(controlled.crossings.at(1).left_incidence, crossing.left_incidence);
            continue;
        }
        EXPECT_LT(crossing.left_incidence.front(), overlap_floor_kg);
        EXPECT_EQ(next.population.number, count);
        EXPECT_EQ(next.moments.segment(schema, 1).front(), count);
        EXPECT_EQ(next.moments.segment(schema, 2).front(), 0.);
        const double before = pre.species.dispersedPopulations.front().amounts.front() * molar_mass;
        const double expected = (7 * before + count * goal) / 8;
        near_source(mass(schema, next) * molar_mass, expected, source_roundoff);
        near_source(mass(schema, *ordinary.endpoint) * molar_mass, expected, source_roundoff);
        ASSERT_EQ(controlled.replay.size(), 1u);
        for (const auto& join : controlled.replay.front()->crossings)
        {
            EXPECT_EQ(join.forward_count, 0.);
            EXPECT_EQ(join.backward_count, 0.);
            EXPECT_EQ(join.left_incidence.at(0), 0.);
            EXPECT_EQ(join.right_incidence.at(0), 0.);
        }
        // Account for each actual packet in exact arithmetic, independently of quadrature error.
        Rational count_delta, mass_delta;
        for (const auto& event : controlled.replay.front()->allocations)
        {
            const bool destination = event.kind == EqmomAllocationKind::FilmDestination;
            if (destination)
                EXPECT_EQ(event.second_donor_segment, event.donor_segment);
            else
                ASSERT_EQ(event.kind, EqmomAllocationKind::Film);
            const Rational n = destination ? event.count : -event.count;
            count_delta += n;
            mass_delta += n * event.product_mass_kg;
        }
        EXPECT_EQ(count_delta, 0);
        EXPECT_EQ(mass_delta, 0);
    }
}

TEST(EqmomOverlapTest, ContinuousBackwardOverlapFloorUsesTheLowerTail)
{
    const auto schema = eqmom_test::native_overlap_schema();
    const auto& donor = schema.segments()[1];
    const double edge = schema.segments()[0].upper_mass_kg;
    const double target = eqmom_test::overlap_mass(schema, 0, .25);
    constexpr double count = 0x1p-29;
    const double x = (std::cbrt((8 * edge - target) / 7) - std::cbrt(donor.lower_mass_kg)) /
                     (std::cbrt(donor.upper_mass_kg) - std::cbrt(donor.lower_mass_kg));
    // Beta(2,2) cumulative count at the last backward preimage.
    ASSERT_LT(count * x * x * (3 - 2 * x) * edge, overlap_floor_kg);
    ASSERT_GT(count * edge, overlap_floor_kg);
    eqmom_test::NativeOverlapInput pre(schema);
    pre.beta22(1, count);
    pre.pack(1.);
    auto events = batch(schema, 1.);
    events.film = EqmomImplicitFilm{7, 1., [=](const EqmomSecondaryPoint& p, std::uint32_t)
        { return EqmomFilmValues{target / (8 * eqmom_test::hydrogen_kg_per_mol), 1., p.physical_mass_kg / target}; }};
    const auto ordinary = advance_eqmom_population(schema, pre.species, pre.population, events);
    ASSERT_TRUE(ordinary.accepted()) << ordinary.diagnostic;
    EXPECT_GT(ordinary.crossings[0].backward_count, 0.);
    const auto retained = advance_eqmom_population(
        schema, pre.species, pre.population, events, {.minimum_overlap_transfer_mass_kg = overlap_floor_kg});
    ASSERT_TRUE(retained.accepted()) << retained.diagnostic;
    EXPECT_EQ(retained.crossings[0].backward_count, 0.);
    EXPECT_EQ(retained.crossings[0].right_incidence.front(), 0.);
    EXPECT_EQ(retained.endpoint->moments.segment(schema, 1).front(), count);
}

TEST(EqmomOverlapTest, DiscreteBackwardOverlapFloorCannotRetainAnEscapingAtom)
{
    const auto schema = overlapping_family();
    constexpr double count = 0x1p-96, from = 64.;
    const auto pre = coordinate_atom(schema, count, from);
    ASSERT_LT(from * count, overlap_floor_kg);
    // The right donor starts at the top of [27,64]. Reaching its lower edge forces transfer.
    for (const double to : {42.875, 27., 15.625})
    {
        SCOPED_TRACE(to);
        auto events = batch(schema, 1.);
        events.film = EqmomImplicitFilm{
            7, 1., [=](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{1., 1., 64. + from - to}; }};
        const auto ordinary = advance_eqmom_population(schema, pre.species, pre.population, events);
        ASSERT_TRUE(ordinary.accepted()) << ordinary.diagnostic;
        EXPECT_GT(ordinary.crossings.at(0).backward_count, 0.);
        const auto controlled = advance_eqmom_population(
            schema, pre.species, pre.population, events, {.minimum_overlap_transfer_mass_kg = overlap_floor_kg});
        ASSERT_TRUE(controlled.accepted()) << controlled.diagnostic;
        const auto& join = controlled.crossings.at(0);
        EXPECT_EQ(join.backward_count, to > 27. ? 0. : count);
        EXPECT_EQ(join.right_incidence.at(0), to > 27. ? 0. : ordinary.crossings.at(0).right_incidence.at(0));
        const auto arrived = controlled.endpoint->quadrature.segment(to > 27. ? 1 : 0);
        ASSERT_EQ(arrived.size(), 1u);
        EXPECT_EQ(arrived.front().weight, count);
        near_source(arrived.front().physical_mass_kg, to, source_roundoff);
    }
}

TEST(EqmomOverlapTest, AbsoluteMassToleranceAcceptsTwoRetainedHalvesAcrossTheOverlapFloor)
{
    const auto schema = overlapping_family();
    constexpr double count = 0x1p-94, from = 28., to = 36., increment = to - from;
    const auto pre = coordinate_atom(schema, count, from);
    // The second half starts in the slower region. Its final mass is
    // (1/2 + 1/16) of the full increment above the original mass.
    ASSERT_GT(count * to, overlap_floor_kg);
    ASSERT_LT(count * (from + .5625 * increment), overlap_floor_kg);
    auto events = batch(schema, 1.);
    events.film = EqmomImplicitFilm{7, 1., [=](const EqmomSecondaryPoint& p, std::uint32_t)
        {
            const double rate = p.physical_mass_kg < from + .25 * increment ? increment : increment / 8;
            return EqmomFilmValues{rate / 64., 1., 0.};
        }};
    EqmomSubstepControls controls{.source = {.minimum_overlap_transfer_mass_kg = overlap_floor_kg},
        .relative_tolerance = .02,
        .absolute_moment_tolerance = 0.,
        .max_halvings = 0};
    const auto full = advance_eqmom_population(schema, pre.species, pre.population, events, controls.source);
    ASSERT_TRUE(full.accepted()) << full.diagnostic;
    const double gross = full.crossings.at(0).left_incidence.at(0);
    ASSERT_GT(gross, 0.);
    ASSERT_LT(gross, 2 * overlap_floor_kg);
    auto half = events;
    half.duration_s = .5;
    const auto first = advance_eqmom_population(schema, pre.species, pre.population, half, controls.source);
    ASSERT_TRUE(first.accepted()) << first.diagnostic;
    EXPECT_EQ(first.crossings.at(0).forward_count, 0.);
    half.start_time_s = .5;
    const auto unfiltered = advance_eqmom_population(schema, first.endpoint->species, first.endpoint->population, half);
    ASSERT_TRUE(unfiltered.accepted()) << unfiltered.diagnostic;
    EXPECT_GT(unfiltered.crossings.at(0).forward_count, 0.);
    for (const double tolerance : {0., gross / 2})
    {
        controls.absolute_mass_tolerance_kg = tolerance;
        const auto rejected =
            advance_eqmom_population_substepped(schema, pre.species, pre.population, events, controls);
        EXPECT_EQ(rejected.status, Status::StepSizeExhausted) << rejected.diagnostic;
        EXPECT_TRUE(rejected.diagnostic.contains("gross crossing tolerance")) << rejected.diagnostic;
        EXPECT_FALSE(rejected.endpoint);
    }
    controls.absolute_mass_tolerance_kg = 2 * overlap_floor_kg;
    const auto result = advance_eqmom_population_substepped(schema, pre.species, pre.population, events, controls);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    EXPECT_EQ(result.attempted_steps, 3u);
    EXPECT_EQ(result.refinements, 0u);
    EXPECT_EQ(result.crossing_refinements, 0u);
    ASSERT_EQ(result.replay.size(), 2u);
    for (const auto& step : result.replay)
    {
        EXPECT_EQ(step->crossings.at(0).forward_count, 0.);
        EXPECT_EQ(step->crossings.at(0).left_incidence.at(0), 0.);
    }
    eqmom_source_detail::EqmomPreviewTask task{
        std::make_shared<const EqmomPopulationSchema>(schema), pre.species, pre.population, events, {}, {}, controls};
    const auto preview = eqmom_source_detail::evaluate_eqmom_preview(task);
    check_compact_receipts(schema, result, preview.advance, preview.receipts);
    const auto retained = result.endpoint->quadrature.segment(0);
    ASSERT_EQ(retained.size(), 1u);
    EXPECT_EQ(retained.front().weight, count);
    near_source(retained.front().physical_mass_kg, from + .5625 * increment, source_roundoff);
}

TEST(EqmomOverlapTest, NativeFirstOccupationResolvesStep12WithoutAnAbsoluteFloor)
{
    const auto schema = eqmom_test::native_overlap_schema();
    // Independent projection of the Step 12 cell 24457 PRE onto the 2 micrometre segment.
    constexpr double number = 29082496710.468906, dissolved = 2.8707947814577777e-05;
    constexpr std::array moles{4.854200586840432e-08};
    EqmomExpandedMoments moments{std::vector<double>(schema.total_moment_width())};
    std::ranges::copy(std::array{number, 1590100351.295223, 25120987.97312575}, moments.moments.begin());
    const EqmomPopulationState state{number, eqmom_pack_moments(schema, number, moles, moments)};
    CellSpeciesState stocks(schema.catalog());
    stocks.dispersedPopulations = {{schema.population(), {moles.front()}}};
    stocks.set_amount(schema.catalog(), 7, Phase::Dissolved, dissolved);
    const auto events = native_step12_batch(schema);
    const auto full = advance_eqmom_population(schema, stocks, state, events);
    ASSERT_TRUE(full.accepted()) << full.diagnostic;
    const auto forward = full.crossings[0].forward_count;
    ASSERT_GT(forward, 0.);
    EXPECT_LT(forward, number * std::numeric_limits<double>::epsilon());
    near_source(full.endpoint->moments.segment(schema, 1)[0], forward, source_roundoff);
    const auto stage_events = [&](const CellSpeciesState&, double start, double)
    {
        auto stage = events;
        if (start > events.start_time_s)
            stage.film->liquid_volume_m3 = 1.3627461291838335e-06;
        return stage;
    };
    EqmomSubstepControls controls{.relative_tolerance = .02, .absolute_moment_tolerance = 0., .max_halvings = 0};
    const auto result = eqmom_source_detail::advance_substepped(schema, stocks, state, events, controls, stage_events);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    RecordProperty("refinements", static_cast<int>(result.refinements));
    RecordProperty("full_forward", testing::PrintToString(forward));
    RecordProperty("accepted_forward", testing::PrintToString(result.crossings[0].forward_count));
    EXPECT_EQ(result.refinements, 0u);
    EXPECT_EQ(result.crossing_refinements, 0u);
    ASSERT_EQ(result.replay.size(), 2u);
    const auto refined = result.crossings[0].forward_count;
    EXPECT_GT(std::abs(refined - forward), controls.relative_tolerance * std::max(refined, forward));
    EXPECT_LT(refined, number * 1e-12);
    EXPECT_LT(result.crossings[0].left_incidence.front(), moles.front() * .002 * 1e-12);
    for (const auto& step : result.replay)
        EXPECT_FALSE(step->beta_reduction);
    const auto receiver = result.endpoint->moments.segment(schema, 1);
    for (const auto value : receiver)
        EXPECT_GT(value, 0.);
    near_source(receiver.front(), result.crossings[0].forward_count, source_roundoff);
    EXPECT_EQ(result.crossings[1].forward_count, 0.);
    EXPECT_EQ(result.crossings[2].forward_count, 0.);
    const auto& final = result.endpoint->species;
    near_source(mass(schema, *result.endpoint) + final.amount(schema.catalog(), 7, Phase::Dissolved),
        dissolved + moles.front(), source_roundoff);
}

TEST(EqmomOverlapTest, NativeVacuumBirthAndFilmExposeFirstOccupationOrdering)
{
    const auto schema = eqmom_test::native_overlap_schema();
    const auto events = native_step12_batch(schema);
    const EqmomExpandedMoments empty{std::vector<double>(schema.total_moment_width())};
    auto vacuum = initial(schema, 0., 0., empty);
    vacuum.species.set_amount(schema.catalog(), 7, Phase::Dissolved, 2.8707947814577777e-05);
    const auto& birth = events.birth_kernels.front().rate;
    EXPECT_EQ(birth.width, .01 * std::min(birth.local_mean, 1 - birth.local_mean));
    EXPECT_EQ(boost::math::ibetac(birth.local_mean / birth.width, (1 - birth.local_mean) / birth.width, .75), 0.);
    RecordProperty("birth_mean", testing::PrintToString(birth.local_mean));
    EqmomSubstepControls controls{.relative_tolerance = .02, .absolute_moment_tolerance = 0., .max_halvings = 12};
    const auto full = advance_eqmom_population(schema, vacuum.species, vacuum.population, events);
    ASSERT_TRUE(full.accepted()) << full.diagnostic;
    EXPECT_EQ(full.crossings[0].forward_count, 0.);
    near_source(mass(schema, *full.endpoint) * .002,
        birth.weight * events.duration_s * *events.birth_kernels[0].target_mean_mass_kg,
        64 * std::numeric_limits<double>::epsilon());
    const auto result =
        advance_eqmom_population_substepped(schema, vacuum.species, vacuum.population, events, controls);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    EXPECT_EQ(result.refinements, 0u);
    ASSERT_EQ(result.replay.size(), 2u);
    for (const auto& step : result.replay)
        EXPECT_EQ(step->crossings[0].forward_count, 0.);
    EXPECT_EQ(result.endpoint->moments.segment(schema, 1).front(), 0.);

    // A second birth has a representable overlap tail. The full step cannot move
    // it, while the second half advances the first half's newborn population.
    auto exposed = batch(schema, 1.);
    exposed.birth_kernels = {{0, {1., .3, 0., .003}, EqmomPhaseExchange::Dissolved}};
    const auto& donor = exposed.birth_kernels.front().rate;
    // The upper tail is positive even though dropping it changes none of the
    // five rounded donor integrals. A donor-only support check would miss it.
    constexpr auto beta = EqmomKernelKind::Beta;
    EXPECT_EQ(eqmom_restricted_moments(beta, donor, 0., .75), eqmom_restricted_moments(beta, donor, 0., 1.));
    EXPECT_GT(eqmom_restricted_moments(beta, donor, .75, 1.)[0], 0.);
    exposed.film = EqmomImplicitFilm{
        7, 1., [](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{1e-13, 1., 0.}; }};
    const auto once = advance_eqmom_population(schema, vacuum.species, vacuum.population, exposed);
    ASSERT_TRUE(once.accepted()) << once.diagnostic;
    EXPECT_EQ(once.crossings[0].forward_count, 0.);
    auto half = exposed;
    half.duration_s = .5;
    const auto first = advance_eqmom_population(schema, vacuum.species, vacuum.population, half);
    ASSERT_TRUE(first.accepted()) << first.diagnostic;
    half.start_time_s = .5;
    const auto second = advance_eqmom_population(schema, first.endpoint->species, first.endpoint->population, half);
    ASSERT_TRUE(second.accepted()) << second.diagnostic;
    EXPECT_GT(second.crossings[0].forward_count, 0.);
    RecordProperty("synthetic_halves_forward", testing::PrintToString(second.crossings[0].forward_count));
    const auto trace =
        advance_eqmom_population_substepped(schema, vacuum.species, vacuum.population, exposed, controls);
    ASSERT_TRUE(trace.accepted()) << trace.diagnostic;
    EXPECT_EQ(trace.refinements, 0u);
    ASSERT_EQ(trace.replay.size(), 2u);
    EXPECT_EQ(trace.endpoint->moments, second.endpoint->moments);
    EXPECT_EQ(trace.crossings[0].forward_count, second.crossings[0].forward_count);
    EXPECT_EQ(trace.crossings[0].left_incidence, second.crossings[0].left_incidence);
    near_source(trace.endpoint->moments.segment(schema, 1).front(), trace.crossings[0].forward_count, source_roundoff);

    // Move the same birth to the overlap start. Film now transfers a
    // significant fraction of the first half's births before the next birth.
    exposed.birth_kernels.front().rate.local_mean = .75;
    half = exposed;
    half.duration_s = .5;
    const auto born = advance_eqmom_population(schema, vacuum.species, vacuum.population, half);
    ASSERT_TRUE(born.accepted()) << born.diagnostic;
    half.start_time_s = .5;
    const auto moved = advance_eqmom_population(schema, born.endpoint->species, born.endpoint->population, half);
    ASSERT_TRUE(moved.accepted()) << moved.diagnostic;
    EXPECT_GT(moved.crossings[0].forward_count, 1e-8 * moved.endpoint->population.number);
    const auto rejected =
        advance_eqmom_population_substepped(schema, vacuum.species, vacuum.population, exposed, controls);
    EXPECT_EQ(rejected.status, Status::StepSizeExhausted) << rejected.diagnostic;
    EXPECT_EQ(rejected.refinements, controls.max_halvings);
    EXPECT_GT(rejected.crossing_refinements, 0u);
    EXPECT_TRUE(rejected.diagnostic.contains("first occupation")) << rejected.diagnostic;
    EXPECT_TRUE(rejected.diagnostic.contains("join 0")) << rejected.diagnostic;
    EXPECT_FALSE(rejected.endpoint);
    EXPECT_TRUE(rejected.replay.empty());
}

TEST(EqmomCoordinateSourceTest, NativeAffineDilationProjectsRawRestrictionsOnBothSidesOfAHardCut)
{
    const auto base = make_family({0., 1., 8., inf}, {1, 2, 2}, {}, 4);
    const auto schema = eqmom_test::with_coordinates(base, std::array{cube, cube, cube},
        EqmomClosureVersions{
            .inversion = EqmomInversionVersion::StrictCentered, .packing = EqmomPackingVersion::NativeCubicBeta1});
    // Uniform in root mass on [0,1], then dilation by two. The destination
    // is uniform on [0,2], so both local measures have weight 1/2.
    const EqmomExpandedMoments before{{1., .5, .25, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.}};
    const auto pre = coordinate_initial(schema, 1., .25, before);
    auto events = batch(schema, 1.);
    events.growth.emplace();
    for (const auto& spec : schema.segments())
        events.growth->affine.push_back({spec.law_regime_tag, 0., 0., 3 * std::log(2.)});
    const auto result = advance_eqmom_population(schema, pre.species, pre.population, events, {2e-9, 0});
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    near_source(result.crossings[0].forward_count, .5, source_roundoff);
    const std::vector<double> expected{.5, .25, .125, .5, .25, 1. / 6, .125, .1, 0., 0., 0., 0., 0.};
    near_source(result.endpoint->moments.moments, expected, source_roundoff);
    near_source(mass(schema, *result.endpoint), 2., source_roundoff);
    for (auto& law : events.growth->affine)
        law.slope_per_s *= -1;
    const auto back =
        advance_eqmom_population(schema, result.endpoint->species, result.endpoint->population, events, {2e-9, 0});
    ASSERT_TRUE(back.accepted()) << back.diagnostic;
    near_source(back.crossings[0].backward_count, .5, source_roundoff);
    near_source(back.endpoint->moments.moments, before.moments, source_roundoff);
    near_source(mass(schema, *back.endpoint), .25, source_roundoff);
}

TEST(EqmomOverlapTest, Step12Cell24457PassesFilmAndBirthStepDoubling)
{
    const auto schema = annular_overlap_schema();
    const auto& catalog = schema.catalog();
    ASSERT_TRUE(schema.join_has_overlap(0));
    ASSERT_EQ(schema.segments()[1].lower_mass_kg, 1.8595770853168236e-14);
    ASSERT_EQ(schema.segments()[0].upper_mass_kg, 4.4078864244546934e-14);

    // Exact native stocks, compact shape, and expanded PRE from the Step 12 leaf witness.
    constexpr double number = 29082496710.468906, dissolved = 2.8707947814577777e-05;
    constexpr std::array moles{4.854200586840432e-08};
    const EqmomPopulationState state{
        number, {{61130274.811882138, 183459.45887683806, 4.0482375977818776, 0., 0., 0., 0., 0.}, 0, 0}};
    const EqmomExpandedMoments witness{
        {number, 61130274.811882138, 183459.45887683806, 715.9496986588922, 4.0482375977818776, 0., 0., 0., 0., 0.}};
    ASSERT_EQ(eqmom_unpack_moments(schema, number, moles, state.shape), witness);
    ASSERT_EQ(invert_eqmom_moments(schema, witness).segments.front().status, EqmomInversionStatus::ThreeKernels);
    CellSpeciesState stocks(catalog);
    stocks.dispersedPopulations = {{schema.population(), {moles.front()}}};
    stocks.set_amount(catalog, 7, Phase::Dissolved, dissolved);

    constexpr double birth_rate = 1127163807453175.2, birth_mass = 2.2765802001421209e-21;
    auto events = batch(schema, 2.4414062497341016e-08);
    events.start_time_s = .022532812500000002;
    events.bulk_volume_m3 = 1.3628953392322849e-06;
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    events.birth_kernels = {make_eqmom_beta_birth_for_mean_mass(
        schema, birth_rate, birth_mass, relative_birth, EqmomPhaseExchange::Dissolved)};
    // Reconstruct the frozen film from the witness sample equilibrium and donor masses.
    // The pressure and temperature reproduce the capillary law over both occupied mass ranges.
    events.film = EqmomImplicitFilm{7, 1.3627461292076972e-06,
        eqmom_source_detail::FrozenMassFilmLaw(
            annular_step12_film, 332.5000583546333, .07103630912850387, 1512.939678613845, 1.0008873067979198e-08)};

    const EqmomSubstepControls controls{.relative_tolerance = .02,
        .absolute_moment_tolerance = 0.,
        .max_halvings = 0,
        .beta_reduction = EqmomBetaReductionPolicy::qualification()};
    const auto full =
        eqmom_source_detail::advance_once(schema, stocks, state, events, controls.source, &*controls.beta_reduction);
    ASSERT_TRUE(full.accepted()) << full.diagnostic;

    const auto dispersed_moles = [&](const CellSpeciesState& species)
    { return species.amount(catalog, 7, Phase::Dispersed, schema.population()); };
    const auto dissolved_moles = [&](const CellSpeciesState& species)
    { return species.amount(catalog, 7, Phase::Dissolved); };
    std::array phase_stocks{std::pair{moles.front(), dissolved}, std::pair{0., 0.}, std::pair{0., 0.}};
    const auto stage_events = [&](const CellSpeciesState& species, double start, double)
    {
        auto stage = events;
        if (start > events.start_time_s)
        {
            stage.film->liquid_volume_m3 = 1.3627461291838335e-06;
            phase_stocks[1] = {dispersed_moles(species), dissolved_moles(species)};
        }
        return stage;
    };
    const auto legacy = eqmom_source_detail::advance_substepped(schema, stocks, state, events, controls, stage_events,
        nullptr, &*controls.beta_reduction, false, nullptr, nullptr, RulePolicy::Legacy);
    eqmom_source_detail::NativeMaterialSteps material;
    const auto refined = eqmom_source_detail::advance_substepped(schema, stocks, state, events, controls, stage_events,
        nullptr, &*controls.beta_reduction, false, nullptr, &material);
    compare_routed_film(refined, legacy);
    ASSERT_TRUE(refined.accepted()) << refined.diagnostic;
    ASSERT_EQ(refined.replay.size(), 2u);
    ASSERT_EQ(material.size(), 2u);
    EXPECT_EQ(refined.attempted_steps, 3u);
    EXPECT_EQ(refined.refinements, 0u);
    EXPECT_EQ(refined.crossing_refinements, 0u);
    EXPECT_EQ(refined.replay[0]->predecessor_moments, witness);
    EXPECT_EQ(refined.replay[0]->successor_moments, refined.replay[1]->predecessor_moments);
    EXPECT_EQ(refined.replay[1]->successor_moments, refined.endpoint->moments);
    phase_stocks[2] = {dispersed_moles(refined.endpoint->species), dissolved_moles(refined.endpoint->species)};

    const auto check_no_traffic = [](const auto& crossings)
    {
        ASSERT_EQ(crossings.size(), 1u);
        const auto& join = crossings.front();
        EXPECT_EQ(join.boundary_mass_kg, 0.);
        EXPECT_EQ(join.forward_count, 0.);
        EXPECT_EQ(join.backward_count, 0.);
        EXPECT_EQ(join.left_incidence, std::vector{0.});
        EXPECT_EQ(join.right_incidence, std::vector{0.});
    };
    ASSERT_EQ(full.replay.size(), 1u);
    EXPECT_FALSE(full.replay.front()->beta_reduction);
    EXPECT_EQ(invert_eqmom_moments(schema, full.endpoint->moments).segments.front().status,
        EqmomInversionStatus::ThreeKernels);
    check_no_traffic(full.crossings);
    check_no_traffic(refined.crossings);
    const auto decimal = [](double value)
    {
        std::ostringstream out;
        out.precision(std::numeric_limits<double>::max_digits10);
        out << value;
        return out.str();
    };
    double max_relative_error = 0.;
    std::size_t max_relative_error_order = 0;
    for (std::size_t k = 0; k < schema.total_moment_width(); ++k)
    {
        SCOPED_TRACE(k);
        const double a = full.endpoint->moments.moments[k], b = refined.endpoint->moments.moments[k];
        const double scale = std::max(std::abs(a), std::abs(b));
        EXPECT_LE(std::abs(a - b), controls.relative_tolerance * scale);
        if (scale > 0.)
        {
            const double relative_error = std::abs(a - b) / scale;
            if (relative_error > max_relative_error)
            {
                max_relative_error = relative_error;
                max_relative_error_order = k;
            }
        }
    }
    RecordProperty("max_relative_moment_error", decimal(max_relative_error));
    RecordProperty("max_relative_moment_error_index", static_cast<int>(max_relative_error_order));
    Sum full_lower_exits;
    for (const auto& allocation : full.replay.front()->allocations)
        if (allocation.kind == EqmomAllocationKind::LowerOutlet)
            full_lower_exits += allocation.count;
    EXPECT_GT(full_lower_exits.value(), 0.);
    RecordProperty("full_step_lower_outlet_count", decimal(full_lower_exits.value()));
    constexpr std::array lower_count_properties{"first_half_lower_outlet_count", "second_half_lower_outlet_count"};
    for (std::size_t i = 0; i < refined.replay.size(); ++i)
    {
        SCOPED_TRACE(i);
        const auto& step = *refined.replay[i];
        EXPECT_FALSE(step.beta_reduction);
        EXPECT_EQ(invert_eqmom_moments(schema, step.successor_moments).segments.front().status,
            EqmomInversionStatus::ThreeKernels);
        check_no_traffic(step.crossings);
        for (const double m : step.successor_moments.segment(schema, 1))
            EXPECT_EQ(m, 0.);
        ASSERT_TRUE(step.dissolved_film && step.dissolved_film->grouped_material);
        const auto& film = *step.dissolved_film->grouped_material;
        EXPECT_GT(film[0].family_moles, 0.);
        EXPECT_LT(film[1].family_moles, 0.);
        EXPECT_LT(film[2].family_moles, 0.);

        Sum born, lower_exits;
        for (const auto& allocation : step.allocations)
            if (allocation.kind == EqmomAllocationKind::Birth)
                born += allocation.count;
            else if (allocation.kind == EqmomAllocationKind::LowerOutlet)
                lower_exits += allocation.count;
        EXPECT_GT(lower_exits.value(), 0.);
        RecordProperty(lower_count_properties.at(i), decimal(lower_exits.value()));
        const double target_births = birth_rate * step.duration_s;
        near_source(born.value(), target_births, birth_roundoff);
        Sum expected_count;
        expected_count += step.predecessor_moments.moments[0];
        expected_count += target_births;
        for (double part : lower_exits.components())
            expected_count += -part;
        EXPECT_EQ(step.successor_moments.moments[0], expected_count.value());

        const auto& ledger = material[i];
        const Rational delta_gas = exact_change(ledger.family.at(0).change);
        const Rational delta_dissolved = exact_change(ledger.dissolved.at(0).change);
        check_material_balance(delta_gas, delta_dissolved);
        EXPECT_EQ(phase_stocks[i + 1].first, (Rational(phase_stocks[i].first) + delta_gas).convert_to<double>());
        EXPECT_EQ(
            phase_stocks[i + 1].second, (Rational(phase_stocks[i].second) + delta_dissolved).convert_to<double>());
        Sum exchanged;
        exchanged += target_births * birth_mass / schema.mixture_molar_mass_kg_per_mol();
        for (const auto& route : film)
            exchanged += route.family_moles;
        near_source(delta_gas.convert_to<double>(), exchanged.value(), birth_roundoff);
    }
    EXPECT_EQ(refined.endpoint->population.number, refined.endpoint->moments.moments[0]);
}

TEST(EqmomOverlapTest, SchemaSeparatesNativeSupportFromUnlabeledAssignment)
{
    const auto specs = cubic_segments();
    const auto hard_cut = overlap_family(specs);
    const auto equal_cut = overlap_family(make_eqmom_overlapping_segments(specs.front(), specs.back(), 1.));
    const auto overlap = overlapping_family();
    ASSERT_TRUE(overlap.has_overlap());
    EXPECT_FALSE(equal_cut.has_overlap());
    EXPECT_TRUE(std::ranges::equal(hard_cut.canonical_bytes(), equal_cut.canonical_bytes()));
    EXPECT_EQ(hard_cut.fingerprint(), equal_cut.fingerprint());
    EXPECT_FALSE(std::ranges::equal(hard_cut.canonical_bytes(), overlap.canonical_bytes()));
    EXPECT_NE(hard_cut.fingerprint(), overlap.fingerprint());
    EXPECT_EQ(overlap.closure_versions().inversion, hard_cut.closure_versions().inversion);
    EXPECT_EQ(overlap.segments()[0].upper_mass_kg, 64.);
    EXPECT_EQ(overlap.segments()[1].lower_mass_kg, 27.);
    EXPECT_TRUE(overlap.segment_supports_mass(0, 1.));
    EXPECT_TRUE(overlap.segment_supports_mass(0, 27.));
    EXPECT_TRUE(overlap.segment_supports_mass(1, 27.));
    EXPECT_FALSE(overlap.segment_supports_mass(0, 64.));
    EXPECT_FALSE(overlap.segment_supports_mass(1, std::nextafter(27., 0.)));
    EXPECT_FALSE(overlap.segment_supports_mass(1, inf));
    EXPECT_FALSE(overlap.segment_supports_mass(2, 64.));
    EXPECT_EQ(overlap.owning_segment(27.), 0u);
    EXPECT_EQ(overlap.owning_segment(std::nextafter(64., 0.)), 0u);
    EXPECT_EQ(overlap.owning_segment(64.), 1u);
    EXPECT_EQ(hard_cut.owning_segment(64.), 1u);
}

TEST(EqmomOverlapTest, RejectsGapsInvalidOverlapLayoutsAndUnresolvedWidths)
{
    const auto specs = cubic_segments();
    for (const double cut : {std::nextafter(64., inf), 1., .5, std::nextafter(64., 0.)})
    {
        auto invalid = specs;
        invalid[1].lower_mass_kg = cut;
        EXPECT_THROW((void) overlap_family(invalid), std::invalid_argument);
    }
    auto invalid = make_eqmom_overlapping_segments(specs.front(), specs.back());
    invalid[1].coordinate = EqmomCoordinateKind::PhysicalMass;
    EXPECT_THROW((void) overlap_family(invalid), std::invalid_argument);
    invalid[1] = {27., 125., EqmomKernelKind::Beta, 2, 3, 0, EqmomCoordinateKind::CubeRootPhysicalMass};
    EXPECT_TRUE(overlap_family(invalid).has_overlap());
    invalid.push_back(specs.back());
    invalid.back().lower_mass_kg = 63.;
    EXPECT_THROW((void) overlap_family(invalid), std::invalid_argument);
    for (const double fraction : {0., -.5, .25, std::nextafter(1., inf), inf})
        EXPECT_THROW(
            (void) make_eqmom_overlapping_segments(specs.front(), specs.back(), fraction), std::invalid_argument);
}

TEST(EqmomOverlapTest, InitializationAndMigrationKeepTheOriginalCut)
{
    const auto schema = overlapping_family();
    for (const auto [kg, segment] : {std::pair{27., 0u}, {42.875, 0u}, {64., 1u}})
    {
        SCOPED_TRACE(kg);
        const std::array native{kg};
        const auto initialized = eqmom_initialize_monodisperse(schema, 1., native);
        const auto migrated = eqmom_migrate_mass_pivots(schema, 1., native, std::array{QbmmAtom{1., kg}});
        for (const auto* shape : {&initialized, &migrated})
        {
            const auto raw = eqmom_unpack_moments(schema, 1., native, *shape);
            const auto fit = invert_eqmom_moments(schema, raw);
            ASSERT_TRUE(fit.valid());
            const auto rule = build_eqmom_quadrature(schema, raw, fit);
            ASSERT_EQ(rule.points.size(), 1u);
            EXPECT_EQ(rule.points.front().segment_index, segment);
            near_source(rule.points.front().physical_mass_kg, kg, source_roundoff);
        }
    }
    constexpr double scale = 1. + 0x1p-27, pivot = 64. * (1. - 0x1p-27);
    const auto scaled =
        overlap_family(make_eqmom_overlapping_segments(cubic_segments()[0], cubic_segments()[1]), scale);
    ASSERT_EQ(pivot * scale, 64.);
    ASSERT_LT(std::fma(pivot, scale, -64.), 0.);
    EXPECT_THROW((void) eqmom_migrate_mass_pivots(scaled, 1., std::array{64.}, std::array{QbmmAtom{1., pivot}}),
        std::invalid_argument);
}

TEST(EqmomOverlapTest, LabeledGammaSurvivesActiveEquilibriumAndCharacteristicGrowthRejects)
{
    const auto schema = overlapping_family();
    // Gamma local mean 1/2 has root mass 3.5. Unlabeled assignment at that size would choose Beta.
    const EqmomExpandedMoments raw{{0., 0., 0., 0., 0., 1., .5, .25, .125, .0625}};
    const auto pre = initial(schema, 1., 42.875, raw);
    auto events = batch(schema, 1.);
    events.film = EqmomImplicitFilm{
        7, 1., [](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{1., 1., 64.}; }};
    const auto unchanged = advance_eqmom_population(schema, pre.species, pre.population, events);
    ASSERT_TRUE(unchanged.accepted()) << unchanged.diagnostic;
    EXPECT_EQ(unchanged.endpoint->moments.moments, raw.moments);
    ASSERT_EQ(unchanged.crossings.size(), 1u);
    EXPECT_EQ(unchanged.crossings.front().forward_count, 0.);
    EXPECT_EQ(unchanged.crossings.front().backward_count, 0.);
    ASSERT_EQ(unchanged.replay.size(), 1u);
    EXPECT_TRUE(unchanged.replay.front()->allocations.empty());
    ASSERT_EQ(unchanged.endpoint->quadrature.points.size(), 1u);
    EXPECT_EQ(unchanged.endpoint->quadrature.points.front().segment_index, 1u);
    EXPECT_EQ(unchanged.endpoint->population.shape.extra_scalars, pre.population.shape.extra_scalars);
    events.film.reset();
    events.growth = speeds(schema, {1.});
    const auto rejected = advance_eqmom_population(schema, pre.species, pre.population, events);
    EXPECT_EQ(rejected.status, Status::InvalidInput);
    EXPECT_FALSE(rejected.endpoint);
}

Rational exact_overlap_weight(const eqmom_source_detail::OverlapPacketWeight& branch)
{
    Rational total;
    branch.for_each(
        [&](double part)
        {
            EXPECT_GT(part, 0.);
            EXPECT_TRUE(std::isfinite(part));
            total += Rational(part);
        });
    return total;
}

TEST(EqmomOverlapTest, PositiveSubpacketsBalanceExactlyAcrossTheBinary64Range)
{
    using eqmom_source_detail::split_overlap_weight;
    for (const auto [weight, small] : {std::pair{1., 0x1p-60}, {1., std::numeric_limits<double>::denorm_min()},
             {std::numeric_limits<double>::max(), 0x1p-1000}, {1., 0x1.8p-54}, {0x1p-1072, 0x1p-1074}, {1., .5}})
        for (const bool smaller_transfers : {false, true})
        {
            SCOPED_TRACE(weight);
            SCOPED_TRACE(small);
            const auto split = split_overlap_weight(weight, small, smaller_transfers);
            const Rational staying = exact_overlap_weight(split.staying);
            const Rational transferred = exact_overlap_weight(split.transferred);
            EXPECT_EQ(staying + transferred, Rational(weight));
            EXPECT_EQ(smaller_transfers ? transferred : staying, Rational(small));
            EXPECT_EQ(split.dissolved, 0.);
        }
}

TEST(EqmomOverlapTest, DirectionalHardBranchesAndClosedMinimum)
{
    const auto schema = overlapping_family();
    const eqmom_source_detail::EqmomOverlap overlap(schema);
    for (const auto [donor, before, after, staying, transferred, dissolved] :
        {std::tuple{0u, 8., 27., 2., 0., 0.}, {0u, 8., 64., 0., 2., 0.}, {0u, 42.875, 125., 0., 2., 0.},
            {1u, 125., 64., 2., 0., 0.}, {1u, 125., 27., 0., 2., 0.}, {1u, 42.875, 8., 0., 2., 0.},
            {0u, 42.875, 32., 2., 0., 0.}, {1u, 42.875, 50., 2., 0., 0.}, {0u, 42.875, 42.875, 2., 0., 0.},
            {1u, 42.875, 42.875, 2., 0., 0.}, {1u, 27., 27., 2., 0., 0.}, {0u, 1., 1., 2., 0., 0.},
            {0u, 8., 1., 0., 0., 2.}, {1u, 42.875, .5, 0., 0., 2.}})
    {
        SCOPED_TRACE(donor);
        SCOPED_TRACE(before);
        SCOPED_TRACE(after);
        const auto split = overlap.split(donor, before, after, 2.);
        EXPECT_EQ(exact_overlap_weight(split.staying), Rational(staying));
        EXPECT_EQ(exact_overlap_weight(split.transferred), Rational(transferred));
        EXPECT_EQ(split.dissolved, dissolved);
    }
}

Rational overlap_survival(std::size_t donor, double root)
{
    const Rational s = std::clamp(root - 3., 0., 1.);
    const Rational gamma = s * s * (3 - 2 * s);
    return donor == 0 ? Rational(1 - gamma) : gamma;
}

TEST(EqmomOverlapTest, HermiteTransferAndSurvivalMatchRationalRootMassOracles)
{
    const auto schema = overlapping_family();
    const eqmom_source_detail::EqmomOverlap overlap(schema);
    constexpr double tolerance = 32 * std::numeric_limits<double>::epsilon();
    const auto kg = [](double root) { return root * root * root; };
    for (const auto [donor, before, after] : {std::tuple{0u, 2., 3.125}, {0u, 3., 3.875}, {0u, 3.25, 3.375},
             {0u, 3.25, 3.9375}, {1u, 5., 3.875}, {1u, 4., 3.125}, {1u, 3.75, 3.625}, {1u, 3.75, 3.0625}})
    {
        SCOPED_TRACE(before);
        SCOPED_TRACE(after);
        constexpr double weight = 1.625;
        const Rational stay = Rational(weight) * overlap_survival(donor, after) / overlap_survival(donor, before);
        const Rational transfer = Rational(weight) - stay;
        const auto split = overlap.split(donor, kg(before), kg(after), weight);
        const Rational staying = exact_overlap_weight(split.staying);
        const Rational transferred = exact_overlap_weight(split.transferred);
        EXPECT_EQ(staying + transferred, Rational(weight));
        near_source(staying.convert_to<double>(), stay.convert_to<double>(), tolerance);
        near_source(transferred.convert_to<double>(), transfer.convert_to<double>(), tolerance);
    }
    for (const std::size_t donor : {0, 1})
    {
        const double from = donor == 0 ? 3.125 : 3.875;
        const double to = donor == 0 ? 3.875 : 3.125;
        const Rational expected = overlap_survival(donor, to) / overlap_survival(donor, from);
        for (const unsigned substeps : {1, 2, 4, 8, 16})
        {
            double staying = 1.;
            for (unsigned i = 0; i < substeps; ++i)
            {
                const double begin = from + (to - from) * i / substeps;
                const double end = from + (to - from) * (i + 1) / substeps;
                const auto split = overlap.split(donor, kg(begin), kg(end), staying);
                staying = exact_overlap_weight(split.staying).convert_to<double>();
            }
            near_source(staying, expected.convert_to<double>(), 2 * tolerance);
        }
    }
}

TEST(EqmomOverlapTest, AdjacentMassesRetainTransfersAndSurvivalAtBothEdges)
{
    const auto schema = overlapping_family();
    const eqmom_source_detail::EqmomOverlap overlap(schema);
    constexpr double tolerance = 64 * std::numeric_limits<double>::epsilon();
    const double above_lower = std::nextafter(27., inf), below_upper = std::nextafter(64., 0.);
    // The first derivative of the cube root at either exact endpoint gives the distance to one ULP.
    const double lower_distance = (above_lower - 27.) / 27., upper_distance = (64. - below_upper) / 48.;
    const double lower_small = 3 * lower_distance * lower_distance, upper_small = 3 * upper_distance * upper_distance;
    for (const auto [donor, before, after, transmits, expected] :
        {std::tuple{0u, 27., above_lower, true, lower_small}, {1u, 64., below_upper, true, upper_small},
            {0u, 42.875, below_upper, false, 2 * upper_small}, {1u, 42.875, above_lower, false, 2 * lower_small}})
    {
        const auto split = overlap.split(donor, before, after, 1.);
        const Rational stay = exact_overlap_weight(split.staying), transfer = exact_overlap_weight(split.transferred);
        EXPECT_EQ(stay + transfer, Rational(1));
        near_source((transmits ? transfer : stay).convert_to<double>(), expected, tolerance);
    }
    constexpr double mid = 42.875;
    for (const std::size_t donor : {0, 1})
    {
        const double after = std::nextafter(mid, donor == 0 ? inf : 0.);
        const auto split = overlap.split(donor, mid, after, 1.);
        const double expected = 3 * std::abs(after - mid) / (3 * 3.5 * 3.5);
        near_source(exact_overlap_weight(split.transferred).convert_to<double>(), expected, tolerance);
    }
}

TEST(EqmomOverlapTest, ScalesSmallBranchBeforeItsProbabilityUnderflows)
{
    auto specs = cubic_segments();
    specs[0].lower_mass_kg = 0.;
    specs[0].upper_mass_kg = 0x1p900;
    specs[1].lower_mass_kg = std::numeric_limits<double>::denorm_min();
    const auto schema = overlap_family(specs, 0x1p900);
    const eqmom_source_detail::EqmomOverlap overlap(schema);
    const double lo = specs[1].lower_mass_kg;
    const auto split = overlap.split(0, lo, 2 * lo, 0x1p900);
    const Rational transfer = exact_overlap_weight(split.transferred);
    EXPECT_EQ(exact_overlap_weight(split.staying) + transfer, Rational(0x1p900));
    const double delta = std::cbrt(2.) - 1.;
    near_source(transfer.convert_to<double>(), std::scalbn(3 * delta * delta, -416),
        64 * std::numeric_limits<double>::epsilon());
}

constexpr double physical_cube(double x)
{
    return x * x * x;
}

// Integrate the polynomial x^k (x - lower)(upper - x) in exact arithmetic.
double conditional_crossing_kg(double lower, double upper, double before, double after)
{
    const Rational l(lower), h(upper);
    const Rational a(std::clamp(std::min(before, after), lower, upper));
    const Rational b(std::clamp(std::max(before, after), lower, upper));
    if (a == b)
        return Rational(a * a * a).convert_to<double>();
    const auto primitive = [&](const Rational& x, unsigned k) -> Rational
    {
        Rational power = x;
        for (unsigned i = 0; i < k; ++i)
            power *= x;
        return power * (-x * x / (k + 3) + (l + h) * x / (k + 2) - l * h / (k + 1));
    };
    const Rational integral = primitive(b, 3) - primitive(a, 3);
    const Rational probability = primitive(b, 0) - primitive(a, 0);
    return Rational(integral / probability).convert_to<double>();
}

TEST(EqmomOverlapTest, ConditionalCrossingMassMatchesPartialFullAndReversedIntegrals)
{
    const auto schema = overlapping_family();
    const eqmom_source_detail::EqmomOverlap overlap(schema);
    constexpr double tolerance = 32 * std::numeric_limits<double>::epsilon();
    for (const auto [before, after] :
        {std::pair{2., 3.25}, {3.25, 3.75}, {3.25, 5.}, {2., 5.}, {3., 3. + 0x1p-32}, {4. - 0x1p-32, 4.}})
    {
        SCOPED_TRACE(before);
        SCOPED_TRACE(after);
        const double expected = conditional_crossing_kg(3., 4., before, after);
        const double from = physical_cube(before), to = physical_cube(after);
        const double forward = overlap.crossing_mass_kg(0, from, to);
        const double backward = overlap.crossing_mass_kg(0, to, from);
        near_source(forward, expected, tolerance);
        EXPECT_EQ(forward, backward);
        EXPECT_GT(forward, physical_cube(std::max(before, 3.)));
        EXPECT_LT(forward, physical_cube(std::min(after, 4.)));
    }
}

TEST(EqmomOverlapTest, ConditionalCrossingMassResolvesAdjacentKgEndpoints)
{
    const auto schema = overlapping_family();
    const eqmom_source_detail::EqmomOverlap overlap(schema);
    constexpr double lower = 27., midpoint = 42.875, upper = 64.;
    const double above_lower = std::nextafter(lower, inf), below_upper = std::nextafter(upper, 0.);
    // The density in kg starts linearly at the lower edge and ends linearly
    // at the upper edge. Across one ULP the averages lie two-thirds and
    // one-third of the way into the respective intervals.
    EXPECT_EQ(overlap.crossing_mass_kg(0, lower, above_lower), above_lower);
    EXPECT_EQ(overlap.crossing_mass_kg(0, upper, below_upper), below_upper);
    const double above_midpoint = std::nextafter(midpoint, inf);
    const double middle = overlap.crossing_mass_kg(0, midpoint, above_midpoint);
    EXPECT_GE(middle, midpoint);
    EXPECT_LE(middle, above_midpoint);
    EXPECT_EQ(middle, overlap.crossing_mass_kg(0, above_midpoint, midpoint));
}

TEST(EqmomOverlapTest, ConditionalCrossingMassConvergesToExactHardCut)
{
    const auto specs = cubic_segments();
    const auto hard = overlap_family(make_eqmom_overlapping_segments(specs.front(), specs.back(), 1.));
    const eqmom_source_detail::EqmomOverlap hard_cut(hard);
    constexpr double lower = 8., upper = 125., cut = 64.;
    EXPECT_EQ(hard_cut.crossing_mass_kg(0, lower, upper), cut);
    EXPECT_EQ(hard_cut.crossing_mass_kg(0, upper, lower), cut);
    double prior_error = cut;
    for (const double fraction : {1 - 0x1p-4, 1 - 0x1p-16, 1 - 0x1p-40})
    {
        const auto narrow = overlap_family(make_eqmom_overlapping_segments(specs.front(), specs.back(), fraction));
        const eqmom_source_detail::EqmomOverlap overlap(narrow);
        const double actual = overlap.crossing_mass_kg(0, lower, upper);
        const double expected = conditional_crossing_kg(4 * fraction, 4., 2., 5.);
        near_source(actual, expected, 32 * std::numeric_limits<double>::epsilon());
        EXPECT_LT(actual, cut);
        EXPECT_LT(cut - actual, prior_error);
        prior_error = cut - actual;
    }
}

constexpr std::array chain_lower_roots{.75, 1.5}, chain_upper_roots{1., 2.};

std::vector<EqmomSegmentSpec> chain_specs()
{
    constexpr auto cubic = EqmomCoordinateKind::CubeRootPhysicalMass;
    return {{0., 1., EqmomKernelKind::Beta, 2, 6, 0, cubic}, {1., 8., EqmomKernelKind::Beta, 2, 6, 1, cubic},
        {8., inf, EqmomKernelKind::ShiftedGamma, 2, 6, 2, cubic}};
}

Initial with_reference_atom(const EqmomPopulationSchema& schema, double moving_kg)
{
    // Keep the omitted cubic order resolved even when the moving packet arrives near a positive lower cut.
    constexpr QbmmAtom reference{.25, 64.};
    const auto native = schema.species_moles(moving_kg + reference.count * reference.mass_over_scale);
    const std::array pivots{QbmmAtom{1., moving_kg}, reference};
    const double count = 1. + reference.count;
    CellSpeciesState species(schema.catalog());
    species.dispersedPopulations = {{"bubbles", native}};
    species.set_amount(schema.catalog(), 7, Phase::Dissolved, 64.);
    return {std::move(species), {count, eqmom_migrate_mass_pivots(schema, count, native, pivots)}};
}

TEST(EqmomOverlapTest, ChainSupportsMixedAndTouchingJoinsWithoutChangingHardCutIdentity)
{
    const auto hard = overlap_family(chain_specs());
    const auto built_hard = overlap_family(make_eqmom_overlapping_segments(chain_specs(), {1., 1.}));
    EXPECT_TRUE(std::ranges::equal(hard.canonical_bytes(), built_hard.canonical_bytes()));
    const auto mixed = overlap_family(make_eqmom_overlapping_segments(chain_specs(), {1., .75}));
    EXPECT_FALSE(mixed.join_has_overlap(0));
    EXPECT_TRUE(mixed.join_has_overlap(1));
    EXPECT_EQ(mixed.owning_segment(4.), 1u);
    EXPECT_TRUE(mixed.segment_supports_mass(2, 4.));
    const eqmom_source_detail::EqmomOverlap mixed_router(mixed);
    std::array<double, 3> mixed_weights{};
    mixed_router.route(0, physical_cube(.875), physical_cube(1.75), 1.)
        .for_each([&](std::size_t r, double weight) { mixed_weights[r] += weight; });
    EXPECT_EQ(mixed_weights, (std::array{0., .5, .5}));
    const auto touching = overlap_family(make_eqmom_overlapping_segments(chain_specs(), {.75, .5}));
    EXPECT_EQ(touching.segments()[2].lower_mass_kg, touching.segments()[0].upper_mass_kg);
    eqmom_source_detail::EqmomOverlap router(touching);
    std::array<double, 3> weights{};
    router.product(1., 3.).for_each([&](std::size_t r, double weight) { weights[r] += weight; });
    EXPECT_EQ(weights, (std::array{0., 3., 0.}));
    EXPECT_THROW((void) make_eqmom_overlapping_segments(chain_specs(), {.75, .49}), std::invalid_argument);
    EXPECT_THROW((void) make_eqmom_overlapping_segments(chain_specs(), {.75}), std::invalid_argument);
    auto four = chain_specs();
    four.back().upper_mass_kg = 64.;
    four.back().kernel = EqmomKernelKind::Beta;
    four.push_back({64., inf, EqmomKernelKind::ShiftedGamma, 2, 6, 3, EqmomCoordinateKind::CubeRootPhysicalMass});
    const auto chain = overlap_family(make_eqmom_overlapping_segments(four, {.75, 1., .75}));
    EXPECT_EQ(chain.extra_scalar_count(), 18u);
    EXPECT_EQ(chain.owning_segment(64.), 3u);
    EXPECT_TRUE(chain.join_has_overlap(2));
}

TEST(EqmomOverlapTest, TwoJoinFilmRoutesBothDirectionsThroughAnEmptyMiddleSegment)
{
    const auto chain = overlap_family(make_eqmom_overlapping_segments(chain_specs(), {.75, .75}));
    for (const auto [from, to, donor, forward] : {std::tuple{.875, 1.75, 0u, true}, {2.25, .875, 2u, false}})
    {
        SCOPED_TRACE(from);
        const auto pre = dirac(chain, physical_cube(from));
        auto events = batch(chain, 1.);
        const double change = physical_cube(to) - physical_cube(from);
        // For one bubble with alpha = 1, implicit balance gives an exchange of (64 - equilibrium)/2.
        events.film = EqmomImplicitFilm{7, 1.,
            [change](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{1., 1., 64. - 2 * change}; }};
        const auto routed = advance_eqmom_population(chain, pre.species, pre.population, events);
        ASSERT_TRUE(routed.accepted()) << routed.diagnostic;
        ASSERT_EQ(routed.crossings.size(), 2u);
        const std::array count{forward ? 1. : .5, forward ? .5 : 1.};
        std::array<double, 2> crossing_kg{};
        for (std::size_t j = 0; j < crossing_kg.size(); ++j)
            crossing_kg[j] = count[j] * conditional_crossing_kg(chain_lower_roots[j], chain_upper_roots[j], from, to);
        ASSERT_EQ(routed.endpoint->quadrature.points.size(), 2u);
        for (std::size_t i = 0; i < 2; ++i)
        {
            const auto& node = routed.endpoint->quadrature.points[i];
            EXPECT_EQ(node.segment_index, i + forward);
            near_source(node.weight, .5, source_roundoff);
            near_source(node.physical_mass_kg, physical_cube(to), source_roundoff);
            const auto& traffic = routed.crossings[i];
            near_source(forward ? traffic.forward_count : traffic.backward_count, count[i], source_roundoff);
            EXPECT_EQ(forward ? traffic.backward_count : traffic.forward_count, 0.);
            near_source(
                (forward ? traffic.left_incidence : traffic.right_incidence).front(), crossing_kg[i], source_roundoff);
        }
        EXPECT_EQ(routed.endpoint->population.number, 1.);
        near_source(mass(chain, *routed.endpoint), physical_cube(to), source_roundoff);
        near_source(routed.endpoint->species.amount(chain.catalog(), 7, Phase::Dissolved) + physical_cube(to),
            64. + physical_cube(from), source_roundoff);
        const auto transfer = evaluate_eqmom_join_transfers(chain, routed.replay,
            [donor](std::size_t segment, double)
            {
                EXPECT_EQ(segment, donor);
                return std::array{2., -3., 0.};
            });
        ASSERT_EQ(transfer.joins.size(), 2u);
        for (std::size_t i = 0; i < 2; ++i)
        {
            const auto& direction = forward ? transfer.joins[i].forward : transfer.joins[i].backward;
            near_source(direction.mass_kg, crossing_kg[i], source_roundoff);
            near_source(direction.species_moles[0], crossing_kg[i], source_roundoff);
            const auto debit = direction.donor_force_N(transfer.duration_s);
            const auto credit = direction.recipient_force_N(transfer.duration_s);
            EXPECT_EQ(debit[0] + credit[0], 0.);
            EXPECT_EQ(debit[1] + credit[1], 0.);
        }
        eqmom_source_detail::BoussinesqSourceReceipts compact;
        const auto preview =
            eqmom_source_detail::advance_once(chain, pre.species, pre.population, events, {}, nullptr, false, &compact);
        ASSERT_TRUE(preview.accepted()) << preview.diagnostic;
        EXPECT_EQ(preview.endpoint->moments.moments, routed.endpoint->moments.moments);
        for (std::size_t i = 0; i < 2; ++i)
        {
            EXPECT_EQ(preview.crossings[i].left_incidence, routed.crossings[i].left_incidence);
            EXPECT_EQ(preview.crossings[i].right_incidence, routed.crossings[i].right_incidence);
        }
        eqmom_source_detail::EqmomPreviewTask task{std::make_shared<const EqmomPopulationSchema>(chain), pre.species,
            pre.population, events, {}, {}, {.relative_tolerance = 0.}};
        const auto detached = eqmom_source_detail::evaluate_eqmom_preview(task);
        ASSERT_TRUE(detached.advance.accepted()) << detached.advance.diagnostic;
        EXPECT_EQ(detached.receipts.exchanges, compact.exchanges);
        EXPECT_EQ(detached.advance.endpoint->moments.moments, preview.endpoint->moments.moments);
        for (std::size_t i = 0; i < 2; ++i)
        {
            EXPECT_EQ(detached.advance.crossings[i].left_incidence, preview.crossings[i].left_incidence);
            EXPECT_EQ(detached.advance.crossings[i].right_incidence, preview.crossings[i].right_incidence);
        }
    }
}

TEST(EqmomOverlapTest, CompleteFilmDissolutionFromEitherSideReturnsOnlyToTheLiquid)
{
    const auto pair = overlapping_family();
    const auto chain = overlap_family(make_eqmom_overlapping_segments(chain_specs(), {.75, .75}));
    for (const auto& [family, kg, donor] :
        {std::tuple{&pair, 8., 0u}, {&pair, 125., 1u}, {&chain, physical_cube(.875), 0u}, {&chain, 125., 2u}})
    {
        SCOPED_TRACE(kg);
        const auto pre = dirac(*family, kg);
        ASSERT_EQ(family->owning_segment(kg), donor);
        auto events = batch(*family, 1.);
        events.lower_outlet = EqmomPhaseExchange::Dissolved;
        events.film = EqmomImplicitFilm{
            7, 1., [](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{1., 1., 350.}; }};
        const auto exited = advance_eqmom_population(*family, pre.species, pre.population, events);
        ASSERT_TRUE(exited.accepted()) << exited.diagnostic;
        EXPECT_EQ(exited.endpoint->population.number, 0.);
        EXPECT_EQ(mass(*family, *exited.endpoint), 0.);
        EXPECT_EQ(exited.endpoint->species.amount(family->catalog(), 7, Phase::Dissolved), 64. + kg);
        for (const auto& traffic : exited.crossings)
            EXPECT_EQ(traffic.forward_count + traffic.backward_count, 0.);
    }
}

TEST(EqmomOverlapTest, FiniteUpperOutletReportsTraversedJoinsAndDebitsMaterialOnce)
{
    auto specs = chain_specs();
    specs.back().kernel = EqmomKernelKind::Beta;
    specs.back().upper_mass_kg = 27.;
    constexpr double from = .875, to = 4., change = physical_cube(to) - physical_cube(from);
    for (const bool hard_first : {false, true})
    {
        SCOPED_TRACE(hard_first);
        const auto chain = overlap_family(make_eqmom_overlapping_segments(specs, {hard_first ? 1. : .75, .75}));
        auto pre = dirac(chain, physical_cube(from));
        pre.species.set_amount(chain.catalog(), 7, Phase::Dissolved, 256.);
        auto events = batch(chain, 1.);
        events.upper_outlet = EqmomReservoirExchange{"overflow"};
        events.film = EqmomImplicitFilm{7, 1.,
            [](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{1., 1., 256. - 2 * change}; }};
        const auto escaped = advance_eqmom_population(chain, pre.species, pre.population, events);
        ASSERT_TRUE(escaped.accepted()) << escaped.diagnostic;
        EXPECT_EQ(escaped.endpoint->population.number, 0.);
        EXPECT_EQ(mass(chain, *escaped.endpoint), 0.);
        ASSERT_EQ(escaped.crossings.size(), chain_upper_roots.size());
        for (std::size_t j = 0; j < escaped.crossings.size(); ++j)
        {
            const auto& traffic = escaped.crossings[j];
            EXPECT_EQ(traffic.forward_count, 1.);
            ASSERT_EQ(traffic.left_incidence.size(), 1u);
            if (j == 0 && hard_first)
                EXPECT_EQ(traffic.left_incidence.front(), 1.);
            else
                near_source(traffic.left_incidence.front(),
                    conditional_crossing_kg(chain_lower_roots[j], chain_upper_roots[j], from, to), source_roundoff);
        }
        EXPECT_EQ(escaped.endpoint->species.amount(chain.catalog(), 7, Phase::Dissolved), 256. - change);
        const auto& allocations = escaped.replay.front()->allocations;
        ASSERT_EQ(allocations.size(), 3u);
        EXPECT_EQ(allocations.back().kind, EqmomAllocationKind::UpperOutlet);
        EXPECT_EQ(allocations.back().family_mole_change, (std::vector{-physical_cube(to)}));
    }
}

TEST(EqmomOverlapTest, SharedFilmRetainsTransferBelowOneDissolvedStockUlp)
{
    const auto chain = overlap_family(make_eqmom_overlapping_segments(chain_specs(), {.75, .75}));
    constexpr double available = 0x1p50;
    for (const bool grows : {true, false})
    {
        SCOPED_TRACE(grows);
        const double before = physical_cube(grows ? .875 : 1.015625);
        const double equilibrium = std::nextafter(available, grows ? 0. : inf);
        // One active unit-weight donor with unit coefficient solves delta_m = (n_old - n_eq)/2.
        const double change = (available - equilibrium) / 2;
        const double after = before + change;
        auto pre = with_reference_atom(chain, before);
        pre.species.set_amount(chain.catalog(), 7, Phase::Dissolved, available);
        auto events = batch(chain, 1.);
        events.film = EqmomImplicitFilm{7, 1., [=](const EqmomSecondaryPoint& point, std::uint32_t)
            { return EqmomFilmValues{point.physical_mass_kg < 32. ? 1. : 0., 1., equilibrium}; }};
        const auto result = advance_eqmom_population(chain, pre.species, pre.population, events);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        near_source(mass(chain, *result.endpoint), 16. + after, source_roundoff);
        EXPECT_EQ(result.endpoint->species.amount(chain.catalog(), 7, Phase::Dissolved), available);
        const auto& traffic = result.crossings[0];
        const auto phi = [](double kg)
        {
            const double s = (std::cbrt(kg) - .75) / .25;
            return s * s * (3 - 2 * s);
        };
        const double count = grows ? (phi(after) - phi(before)) / (1 - phi(before)) : 1 - phi(after);
        const double crossing_kg = conditional_crossing_kg(.75, 1., std::cbrt(before), std::cbrt(after));
        near_source(grows ? traffic.forward_count : traffic.backward_count, count, source_roundoff);
        near_source(
            (grows ? traffic.left_incidence : traffic.right_incidence).front(), count * crossing_kg, source_roundoff);
    }
}

TEST(EqmomOverlapTest, ActiveNeighborFilmPreservesStationaryGammaCubicOrderAcrossSubsteps)
{
    auto specs = chain_specs();
    specs.back().kernel = EqmomKernelKind::Beta;
    specs.back().upper_mass_kg = 27.;
    specs.push_back({27., inf, EqmomKernelKind::ShiftedGamma, 2, 3, 3, EqmomCoordinateKind::CubeRootPhysicalMass});
    const auto chain = overlap_family(make_eqmom_overlapping_segments(std::move(specs), {.75, .75, 1.}));
    constexpr std::array anchor{0x1p-8, 0.05078125, 0.66015625, 8.58203125, 111.56640625};
    constexpr double anchor_kg = 16., moving_count = 8.;
    EqmomExpandedMoments raw{std::vector<double>(chain.total_moment_width())};
    std::ranges::copy(anchor, raw.segment(chain, 3).begin());
    auto moving = raw.segment(chain, 0);
    for (std::size_t k = 0; k < moving.size(); ++k)
        moving[k] = moving_count / (k + 1);
    auto state = initial(chain, moving_count + anchor[0], anchor_kg + moving_count * .25, raw);
    ASSERT_EQ(state.population.shape.omitted_mass_moment_segment, 3u);
    const auto original = eqmom_unpack_moments(
        chain, state.population.number, state.species.dispersedPopulations.front().amounts, state.population.shape);
    ASSERT_TRUE(std::ranges::equal(original.segment(chain, 3), anchor));

    bool stored_anchor = false, crossed = false;
    constexpr double change = .04;
    for (std::size_t step = 0; step < 6; ++step)
    {
        SCOPED_TRACE(step);
        const double dissolved = state.species.amount(chain.catalog(), 7, Phase::Dissolved);
        auto events = batch(chain, .125);
        events.start_time_s = step * .125;
        events.film = EqmomImplicitFilm{7, 1., [=](const EqmomSecondaryPoint& point, std::uint32_t)
            {
                const double coefficient = point.segment_index == 3 ? 0. : 8.;
                return EqmomFilmValues{coefficient, 1., dissolved - (1 + moving_count) * change};
            }};
        const auto result = advance_eqmom_population(chain, state.species, state.population, events);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        const auto& accepted = *result.endpoint;
        EXPECT_TRUE(std::ranges::equal(accepted.moments.segment(chain, 3), anchor));
        near_source(accepted.population.number, moving_count + anchor[0], source_roundoff);
        near_source(mass(chain, accepted), anchor_kg + moving_count * (.25 + (step + 1) * change), source_roundoff);
        EXPECT_EQ(result.crossings[2].forward_count, 0.);
        EXPECT_EQ(result.crossings[2].backward_count, 0.);
        stored_anchor |= accepted.population.shape.omitted_mass_moment_segment != 3;
        crossed |= result.crossings[0].forward_count > 0;
        state = {accepted.species, accepted.population};
    }
    EXPECT_TRUE(stored_anchor);
    EXPECT_TRUE(crossed);
}

TEST(EqmomOverlapTest, NonmonotoneFilmFindsBothSidesOfACutAndDissolvesTheLowerPanel)
{
    const auto chain = overlap_family(make_eqmom_overlapping_segments(chain_specs(), {.75, .75}));
    EqmomExpandedMoments raw{std::vector<double>(chain.total_moment_width())};
    auto beta = raw.segment(chain, 0);
    for (std::size_t k = 0; k < beta.size(); ++k)
        beta[k] = 1. / (k + 1);
    const auto pre = initial(chain, 1., .25, raw);

    // The parabola has two preimages of each positive band edge, distinct
    // from the original edge. Its integral over [.25, 1] is 81/128 kg.
    const auto image = [](double u) { return 9 * (u - .25) * (1 - u); };
    constexpr double gas = 81. / 128, liquid = 64.25 - gas;
    auto events = batch(chain, 1.);
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    events.film = EqmomImplicitFilm{7, 1., [=](const EqmomSecondaryPoint& point, std::uint32_t)
        { return EqmomFilmValues{1., 1., liquid + point.physical_mass_kg - image(point.local_coordinate)}; }};
    const auto result = advance_eqmom_population(chain, pre.species, pre.population, events);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    near_source(mass(chain, *result.endpoint), gas, source_roundoff);
    near_source(result.endpoint->population.number, .75, source_roundoff);
    near_source(result.endpoint->species.amount(chain.catalog(), 7, Phase::Dissolved), liquid, source_roundoff);

    const auto transfer = [&](double before, bool weighted)
    {
        constexpr double lower = .75, upper = 1.;
        const double a = std::clamp(before, lower, upper);
        const double b = std::clamp(std::cbrt(image(before)), lower, upper);
        if (!(a < b))
            return 0.;
        const double right = upper - a;
        const double original_survival = right * right * (upper - lower + 2 * (a - lower)) / 6.;
        // Boole's five-point rule integrates the polynomial crossing density
        // exactly, including when weighted by physical mass.
        constexpr std::array weights{7., 32., 12., 32., 7.};
        double integral = 0.;
        for (std::size_t i = 0; i < weights.size(); ++i)
        {
            const double root = std::lerp(a, b, static_cast<double>(i) / 4.);
            integral += weights[i] * (root - lower) * (upper - root) * (weighted ? physical_cube(root) : 1.);
        }
        return (b - a) * integral / (90 * original_survival);
    };
    const double count = integrate_simpson(.25, 1., 1 << 17, [&](double u) { return transfer(u, false); });
    const double kg = integrate_simpson(.25, 1., 1 << 17, [&](double u) { return transfer(u, true); });
    const auto& traffic = result.crossings[0];
    near_source(traffic.forward_count, count, 2e-9);
    near_source(traffic.left_incidence.front(), kg, 2e-9);
    EXPECT_EQ(traffic.backward_count, 0.);
    EXPECT_EQ(result.crossings[1].forward_count, 0.);
    RecordProperty("forward_count", ::testing::PrintToString(traffic.forward_count));
    RecordProperty("forward_kg", ::testing::PrintToString(traffic.left_incidence.front()));
}

TEST(EqmomOverlapTest, FilmCutsWithinBoundaryUlpToleranceSnapToSupportBoundary)
{
    const auto chain = overlap_family(make_eqmom_overlapping_segments(chain_specs(), {.75, .75}));
    EqmomExpandedMoments raw{std::vector<double>(chain.total_moment_width())};
    auto beta = raw.segment(chain, 0);
    for (std::size_t k = 0; k < beta.size(); ++k)
        beta[k] = 1. / (k + 1);
    const auto pre = initial(chain, 1., .25, raw);

    const double upper_ulp = 1. - std::nextafter(1., 0.);
    for (const int offset_ulps : {1, 16})
    {
        SCOPED_TRACE(offset_ulps);
        const double upper_cut = 1. - offset_ulps * upper_ulp;
        const auto image = [upper_cut](double u) { return 9. * (u - .25) * (upper_cut - u); };
        const double gas = 9. * physical_cube(upper_cut - .25) / 6.;
        const double liquid = 64.25 - gas;
        auto events = batch(chain, 1.);
        events.lower_outlet = EqmomPhaseExchange::Dissolved;
        events.film = EqmomImplicitFilm{7, 1., [=](const EqmomSecondaryPoint& point, std::uint32_t)
            { return EqmomFilmValues{1., 1., liquid + point.physical_mass_kg - image(point.local_coordinate)}; }};
        const auto result = advance_eqmom_population(chain, pre.species, pre.population, events);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        near_source(mass(chain, *result.endpoint), gas, source_roundoff);
        near_source(result.endpoint->population.number, .75, source_roundoff);
        near_source(result.endpoint->species.amount(chain.catalog(), 7, Phase::Dissolved), liquid, source_roundoff);
    }
}

TEST(EqmomOverlapTest, MappedZeroRuleCombinesCubicClusteringWithNativeEndpointPowers)
{
    const auto schema = overlapping_family();
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 0};
    constexpr double length = .25;
    for (const double shape : {.5, 1.5})
        for (const bool upper : {false, true})
        {
            SCOPED_TRACE(shape);
            SCOPED_TRACE(upper);
            // Beta(shape, 1) and its reflection have the exact endpoint density shape*d^(shape-1).
            const double width = 1 / (1 + shape);
            const EqmomPrimaryComponent component{1., upper ? width : shape * width, 0., width};
            const double lo = upper ? 1 - length : 0., hi = upper ? 1. : length;
            const auto nodes = eqmom_source_detail::mapped_zero_positive_rule(
                EqmomKernelKind::Beta, component, lo, hi, coordinate, !upper, upper);
            std::array<Sum, 5> moments;
            for (const auto& node : nodes)
            {
                EXPECT_GT(node.weight, 0.);
                const double x = std::cbrt(upper ? 1 - node.local : node.local);
                double contribution = node.weight;
                for (auto& order : moments)
                {
                    order += contribution;
                    contribution *= x;
                }
            }
            for (std::size_t k = 0; k < moments.size(); ++k)
            {
                const double exponent = shape + static_cast<double>(k) / 3;
                near_source(moments[k].value(), shape * std::pow(length, exponent) / exponent, 2e-11);
            }
        }
}

TEST(EqmomOverlapTest, UnlabeledBirthUsesFinalSizeAndDeclaredKernelKeepsItsLabel)
{
    const auto chain = overlap_family(make_eqmom_overlapping_segments(chain_specs(), {.75, .75}));
    const auto vacuum = initial(chain, 0., 0., EqmomExpandedMoments{std::vector<double>(chain.total_moment_width())});
    auto events = batch(chain, 1.);
    events.birth_atoms.push_back({2., physical_cube(1.75), EqmomPhaseExchange::Dissolved});
    const auto born = advance_eqmom_population(chain, vacuum.species, vacuum.population, events);
    ASSERT_TRUE(born.accepted()) << born.diagnostic;
    ASSERT_EQ(born.endpoint->quadrature.points.size(), 2u);
    EXPECT_EQ(born.endpoint->moments.segment(chain, 0)[0], 0.);
    EXPECT_EQ(born.endpoint->moments.segment(chain, 1)[0], 1.);
    EXPECT_EQ(born.endpoint->moments.segment(chain, 2)[0], 1.);
    events.birth_atoms.clear();
    events.birth_kernels.push_back({2, {2., .25, 0.}, EqmomPhaseExchange::Dissolved});
    const auto declared = advance_eqmom_population(chain, vacuum.species, vacuum.population, events);
    ASSERT_TRUE(declared.accepted()) << declared.diagnostic;
    EXPECT_EQ(declared.endpoint->moments.segment(chain, 1)[0], 0.);
    EXPECT_EQ(declared.endpoint->moments.segment(chain, 2)[0], 2.);
}

TEST(EqmomOverlapTest, ContinuousBetaAndGammaFilmMakeRealizableReceivingMeasures)
{
    const auto chain = overlap_family(make_eqmom_overlapping_segments(chain_specs(), {.75, .75}));
    double min_hankel = inf, min_localizer = inf, min_receiving_abscissa = inf;
    double max_count_defect = 0., max_kg_defect = 0.;
    std::vector<unsigned> inversion_status;
    std::vector<std::vector<double>> inversion_widths;
    for (const auto& [donor, target, alpha, beta, change] : {std::tuple{0u, 1u, 1.5, .75, .4}, {0u, 1u, 1.5, 1.25, .4},
             {1u, 2u, 1.75, 1.25, 1.}, {2u, 1u, .75, 0., -1.}, {2u, 1u, 1.25, 0., -1.}})
    {
        SCOPED_TRACE(donor);
        SCOPED_TRACE(alpha);
        SCOPED_TRACE(beta);
        const bool tail = donor == 2;
        EqmomExpandedMoments raw{std::vector<double>(chain.total_moment_width())};
        auto block = raw.segment(chain, donor);
        block[0] = 1.;
        for (std::size_t k = 1; k < block.size(); ++k)
        {
            const double n = static_cast<double>(k - 1);
            block[k] = block[k - 1] * (alpha + n) * (tail ? .75 : 1 / (alpha + beta + n));
        }
        const std::array origins{0., .75, 1.5}, widths{1., 1.25, 1.};
        const double b = origins[donor], a = widths[donor];
        const double kg =
            physical_cube(b) + 3 * b * b * a * block[1] + 3 * b * a * a * block[2] + physical_cube(a) * block[3];
        const auto pre = initial(chain, 1., kg, raw);
        auto events = batch(chain, 1.);
        events.film = EqmomImplicitFilm{7, 1.,
            [change](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{1., 1., 64. - 2 * change}; }};
        const auto routed = advance_eqmom_population(chain, pre.species, pre.population, events);
        ASSERT_TRUE(routed.accepted()) << routed.diagnostic;
        near_source(routed.endpoint->population.number, 1., source_roundoff);
        const double gas = mass(chain, *routed.endpoint);
        const double liquid = routed.endpoint->species.amount(chain.catalog(), 7, Phase::Dissolved);
        near_source(gas, kg + change, source_roundoff);
        near_source(liquid, 64. - change, source_roundoff);
        max_count_defect = std::max(max_count_defect, std::abs(routed.endpoint->population.number - 1.));
        max_kg_defect = std::max(max_kg_defect, std::abs((gas + liquid) - (kg + 64.)) / (kg + 64.));
        const auto recipient = routed.endpoint->moments.segment(chain, target);
        ASSERT_GT(recipient[0], 0.);
        const double h1 = recipient[1] / recipient[0], h2 = recipient[2] / recipient[0];
        const double h3 = recipient[3] / recipient[0], h4 = recipient[4] / recipient[0];
        const double variance = h2 - h1 * h1;
        const double covariance = h3 - h1 * h2;
        const double hankel = variance * (h4 - h2 * h2) - covariance * covariance;
        const double localizer = target == 2 ? h1 * h3 - h2 * h2 : (h1 - h2) * (h3 - h4) - (h2 - h3) * (h2 - h3);
        EXPECT_GT(variance, 0.);
        EXPECT_GT(hankel, 0.);
        EXPECT_GT(localizer, 0.);
        min_hankel = std::min(min_hankel, hankel);
        min_localizer = std::min(min_localizer, localizer);
        const auto fit = invert_eqmom_moments(chain, routed.endpoint->moments);
        ASSERT_TRUE(fit.valid());
        const auto& receiving = fit.segments[target];
        inversion_status.push_back(static_cast<unsigned>(receiving.status));
        auto& component_widths = inversion_widths.emplace_back();
        for (const auto& kernel : std::span{receiving.components}.first(receiving.active_components))
            component_widths.push_back(kernel.width);
        ASSERT_FALSE(routed.endpoint->quadrature.segment(target).empty());
        for (const auto& point : routed.endpoint->quadrature.segment(target))
        {
            EXPECT_GT(point.weight, 0.);
            EXPECT_GT(point.local_coordinate, 0.);
            min_receiving_abscissa = std::min(min_receiving_abscissa, point.local_coordinate);
            if (target == 1)
                EXPECT_LT(point.local_coordinate, 1.);
        }
    }
    RecordProperty("min_normalized_Hankel", ::testing::PrintToString(min_hankel));
    RecordProperty("min_normalized_localizer", ::testing::PrintToString(min_localizer));
    RecordProperty("min_receiving_local_abscissa", ::testing::PrintToString(min_receiving_abscissa));
    RecordProperty("max_count_defect", ::testing::PrintToString(max_count_defect));
    RecordProperty("max_relative_gas_plus_liquid_kg_defect", ::testing::PrintToString(max_kg_defect));
    RecordProperty("receiver_inversion_status", ::testing::PrintToString(inversion_status));
    RecordProperty("receiver_local_kernel_widths", ::testing::PrintToString(inversion_widths));
}

TEST(EqmomOverlapTest, MonotoneSubstepsPreserveAnalyticLabelWeightsAcrossTwoJoins)
{
    const auto chain = overlap_family(make_eqmom_overlapping_segments(chain_specs(), {.75, .75}));
    const auto hard = overlap_family(chain_specs());
    const eqmom_source_detail::EqmomOverlap router(chain);
    constexpr double tolerance = 64 * std::numeric_limits<double>::epsilon();
    for (const auto [from, to, donor, forward] : {std::tuple{.875, 1.75, 0u, true}, {2.25, .875, 2u, false}})
    {
        const std::array expected{forward ? 0. : .5, .5, forward ? .5 : 0.};
        const std::array expected_count{forward ? 1. : .5, forward ? .5 : 1.};
        std::array<double, 2> expected_kg{};
        for (std::size_t j = 0; j < expected_kg.size(); ++j)
            expected_kg[j] =
                expected_count[j] * conditional_crossing_kg(chain_lower_roots[j], chain_upper_roots[j], from, to);
        double max_routed_kg_error = 0., max_reinverted_kg_error = 0.;
        double single_transfer = 0.;
        for (const unsigned steps : {1, 2, 4, 8, 16})
        {
            SCOPED_TRACE(steps);
            SCOPED_TRACE(donor);
            std::array<double, 3> labels{};
            labels[donor] = 1.;
            std::array<Sum, 2> routed_kg;
            for (unsigned i = 0; i < steps; ++i)
            {
                std::array<Rational, 3> next{};
                const double a = std::lerp(from, to, double(i) / steps);
                const double b = std::lerp(from, to, double(i + 1) / steps);
                const double before = physical_cube(a), after = physical_cube(b);
                for (std::size_t r = 0; r < labels.size(); ++r)
                    if (labels[r] > 0)
                        router.route(r, before, after, labels[r])
                            .for_each(
                                [&](std::size_t target, double weight)
                                {
                                    next[target] += Rational(weight);
                                    for (std::size_t j = std::min(r, target); j < std::max(r, target); ++j)
                                        routed_kg[j] += weight * router.crossing_mass_kg(j, before, after);
                                });
                for (std::size_t r = 0; r < labels.size(); ++r)
                    labels[r] = next[r].convert_to<double>();
            }
            for (std::size_t r = 0; r < labels.size(); ++r)
                near_source(labels[r], expected[r], tolerance);
            for (std::size_t j = 0; j < expected_kg.size(); ++j)
            {
                near_source(routed_kg[j].value(), expected_kg[j], tolerance);
                max_routed_kg_error =
                    std::max(max_routed_kg_error, std::abs(routed_kg[j].value() - expected_kg[j]) / expected_kg[j]);
            }

            for (const auto* schema : {&chain, &hard})
            {
                auto state = with_reference_atom(*schema, physical_cube(from));
                std::array<Sum, 2> traffic, crossing_kg;
                for (unsigned i = 0; i < steps; ++i)
                {
                    const double a = std::lerp(from, to, double(i) / steps);
                    const double b = std::lerp(from, to, double(i + 1) / steps);
                    const double change = physical_cube(b) - physical_cube(a);
                    const double stock = state.species.amount(schema->catalog(), 7, Phase::Dissolved);
                    auto events = batch(*schema, 1. / steps);
                    events.film = EqmomImplicitFilm{7, 1., [=](const EqmomSecondaryPoint& point, std::uint32_t)
                        {
                            return EqmomFilmValues{
                                point.physical_mass_kg < 32. ? static_cast<double>(steps) : 0., 1., stock - 2 * change};
                        }};
                    const auto next = advance_eqmom_population(*schema, state.species, state.population, events);
                    ASSERT_TRUE(next.accepted())
                        << " substep=" << i << " overlap=" << schema->has_overlap() << ' ' << next.diagnostic;
                    for (std::size_t j = 0; j < traffic.size(); ++j)
                    {
                        const auto& crossing = next.crossings[j];
                        traffic[j] += forward ? crossing.forward_count : crossing.backward_count;
                        if (schema->has_overlap())
                            crossing_kg[j] += (forward ? crossing.left_incidence : crossing.right_incidence).front();
                        else
                            crossing_kg[j] += (forward ? 1. : -1.) * crossing.scaled_moments[1];
                    }
                    state = {next.endpoint->species, next.endpoint->population};
                }
                const auto native = state.species.dispersedPopulations.front().amounts;
                const auto raw = eqmom_unpack_moments(*schema, state.population.number, native, state.population.shape);
                near_source(schema->scaled_mass(native), physical_cube(to) + 16., source_roundoff);
                if (schema->has_overlap())
                {
                    for (std::size_t r = 0; r < labels.size(); ++r)
                        near_source(raw.segment(*schema, r)[0], expected[r] + (r == 2 ? .25 : 0.), source_roundoff);
                    for (std::size_t j = 0; j < expected_kg.size(); ++j)
                    {
                        near_source(crossing_kg[j].value(), expected_kg[j], source_roundoff);
                        max_reinverted_kg_error = std::max(max_reinverted_kg_error,
                            std::abs(crossing_kg[j].value() - expected_kg[j]) / expected_kg[j]);
                    }
                    const double transferred = traffic[forward ? 1 : 0].value();
                    near_source(transferred, .5, source_roundoff);
                    if (steps == 1)
                        single_transfer = transferred;
                    if (steps == 16)
                    {
                        EXPECT_GE(transferred / single_transfer, .8);
                        RecordProperty(forward ? "growth_T16_over_T1" : "shrink_T16_over_T1",
                            ::testing::PrintToString(transferred / single_transfer));
                    }
                }
                else
                {
                    near_source(traffic[forward ? 1 : 0].value(), forward ? 0. : 1., source_roundoff);
                    near_source(crossing_kg[0].value(), 1., source_roundoff);
                    near_source(crossing_kg[1].value(), forward ? 0. : 8., source_roundoff);
                }
            }
        }
        RecordProperty(forward ? "growth_max_routed_kg_relative_error" : "shrink_max_routed_kg_relative_error",
            ::testing::PrintToString(max_routed_kg_error));
        RecordProperty(forward ? "growth_max_reinverted_kg_relative_error" : "shrink_max_reinverted_kg_relative_error",
            ::testing::PrintToString(max_reinverted_kg_error));
    }

    const double from = .875, displacement = 0x1p-9;
    std::array<double, 2> transfer{};
    for (const auto* schema : {&chain, &hard})
        for (std::size_t i = 0; i < transfer.size(); ++i)
        {
            const auto pre = dirac(*schema, physical_cube(from));
            const double dt = std::ldexp(1., -static_cast<int>(i));
            const double change = physical_cube(from + dt * displacement) - physical_cube(from);
            auto events = batch(*schema, dt);
            events.film = EqmomImplicitFilm{7, 1., [=](const EqmomSecondaryPoint&, std::uint32_t)
                { return EqmomFilmValues{1 / dt, 1., 64. - 2 * change}; }};
            const auto result = advance_eqmom_population(*schema, pre.species, pre.population, events);
            ASSERT_TRUE(result.accepted()) << result.diagnostic;
            if (schema->has_overlap())
                transfer[i] = result.crossings[0].forward_count;
            else
                EXPECT_EQ(result.crossings[0].forward_count, 0.);
        }
    const double exponent = std::log2(transfer[0] / transfer[1]);
    EXPECT_GE(exponent, .85);
    EXPECT_LE(exponent, 1.15);
    RecordProperty("small_step_exponent", ::testing::PrintToString(exponent));
}

TEST(EqmomOverlapTest, OverlapFloorCombinesBothPrimaryAtomsOfOneDonor)
{
    const auto schema = overlap_family(make_eqmom_overlapping_segments(chain_specs(), {.75, .75}));
    constexpr std::array pivots{QbmmAtom{1., physical_cube(.8125)}, QbmmAtom{1., physical_cube(.9375)}};
    constexpr double kg = pivots[0].mass_over_scale + pivots[1].mass_over_scale;
    CellSpeciesState stock(schema.catalog());
    stock.dispersedPopulations = {{"bubbles", {kg}}};
    stock.set_amount(schema.catalog(), 7, Phase::Dissolved, 64.);
    const EqmomPopulationState pre{2., eqmom_migrate_mass_pivots(schema, 2., std::array{kg}, pivots)};
    auto events = batch(schema, 1.);
    // With two unit weights each bubble gains 1/32 kg. Both remain
    // below 1 kg individually, while their total remains above it.
    events.film = EqmomImplicitFilm{
        7, 1., [](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{1., 1., 64. - 3. / 32}; }};
    constexpr double total = kg + 2. / 32;
    const auto split =
        advance_eqmom_population(schema, stock, pre, events, {.minimum_overlap_transfer_mass_kg = total});
    ASSERT_TRUE(split.accepted()) << split.diagnostic;
    ASSERT_EQ(split.replay.front()->predecessor_samples.size(), 2u);
    EXPECT_GT(split.crossings.at(0).forward_count, 0.);
    const auto retained = advance_eqmom_population(
        schema, stock, pre, events, {.minimum_overlap_transfer_mass_kg = std::nextafter(total, inf)});
    ASSERT_TRUE(retained.accepted()) << retained.diagnostic;
    EXPECT_EQ(retained.crossings.at(0).forward_count, 0.);
    EXPECT_EQ(retained.endpoint->moments.segment(schema, 0).front(), 2.);
    near_source(mass(schema, *retained.endpoint), kg + 2. / 32, source_roundoff);
}

TEST(EqmomOverlapTest, OppositeJoinTrafficRetainsDifferentMassesAndDonorVelocities)
{
    const auto chain = overlap_family(make_eqmom_overlapping_segments(chain_specs(), {.75, .75}));
    constexpr double from_left = .625, from_right = 1.375, to_left = .9375, to_right = .8125;
    const std::array pivots{QbmmAtom{1., physical_cube(from_left)}, QbmmAtom{1., physical_cube(from_right)}};
    const double kg = pivots[0].mass_over_scale + pivots[1].mass_over_scale;
    CellSpeciesState stock(chain.catalog());
    stock.dispersedPopulations = {{"bubbles", {kg}}};
    stock.set_amount(chain.catalog(), 7, Phase::Dissolved, 64.);
    const EqmomPopulationState pre{2., eqmom_migrate_mass_pivots(chain, 2., std::array{kg}, pivots)};
    constexpr std::array change{
        physical_cube(to_left) - physical_cube(from_left), physical_cube(to_right) - physical_cube(from_right)};
    constexpr double dissolved = 64. - change[0] - change[1];
    auto events = batch(chain, 1.);
    events.film = EqmomImplicitFilm{7, 1., [=](const EqmomSecondaryPoint& p, std::uint32_t)
        { return EqmomFilmValues{1., 1., dissolved - change.at(p.segment_index)}; }};
    const auto result = advance_eqmom_population(chain, stock, pre, events);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    constexpr double expected_count = 27. / 32.;
    const auto& traffic = result.crossings[0];
    near_source(traffic.forward_count, expected_count, source_roundoff);
    near_source(traffic.backward_count, expected_count, source_roundoff);
    EXPECT_EQ(traffic.net_count, 0.);
    const auto transfer = evaluate_eqmom_join_transfers(
        chain, result.replay, [](std::size_t donor, double) { return std::array{donor == 0 ? 2. : -4., 0., 0.}; });
    const auto& join = transfer.joins[0];
    const double forward_kg = expected_count * conditional_crossing_kg(.75, 1., from_left, to_left);
    const double backward_kg = expected_count * conditional_crossing_kg(.75, 1., from_right, to_right);
    near_source(join.forward.mass_kg, forward_kg, source_roundoff);
    near_source(join.backward.mass_kg, backward_kg, source_roundoff);
    near_source(join.forward.impulse_kg_m_per_s[0], 2. * forward_kg, source_roundoff);
    near_source(join.backward.impulse_kg_m_per_s[0], -4. * backward_kg, source_roundoff);
    near_source(traffic.scaled_moments[1], forward_kg - backward_kg, source_roundoff);
}

TEST(EqmomOverlapTest, MultispeciesCollisionsAndDaughtersRouteTheSameProductMass)
{
    const auto catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{7, "A", 1., {{"A", 1}}, {Phase::Dissolved, Phase::Dispersed}},
            {8, "B", 2., {{"B", 1}}, {Phase::Dissolved, Phase::Dispersed}}});
    const EqmomPopulationSchema chain{catalog, catalog->fingerprint(), "bubbles", PhaseBinding{}, 1.,
        {{7, .25}, {8, .75}}, make_eqmom_overlapping_segments(chain_specs(), {.75, .75})};
    const double product_mass = physical_cube(1.75);
    for (const bool breakup : {false, true})
    {
        SCOPED_TRACE(breakup);
        const auto pre = with_reference_atom(chain, breakup ? 2 * product_mass : .5 * product_mass);
        const auto& moles = pre.species.dispersedPopulations.front().amounts;
        auto events = batch(chain, 1.);
        if (breakup)
            events.breakup = EqmomBreakupLaw{
                [](double x, std::uint32_t) { return x < 32. ? .25 : 0.; }, {.25, .25, .25}, {}, {{.5, 1.}}};
        else
            events.coalescence = {
                .kernel = [](double x, double y) { return x < 32. && y < 32. ? .5 : 0.; }, .support_bound = .5};
        const auto result = advance_eqmom_population(chain, pre.species, pre.population, events);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        EXPECT_EQ(result.endpoint->species.dispersedPopulations.front().amounts, moles);
        EXPECT_EQ(result.endpoint->population.number, breakup ? 1.5 : 1.);
        near_source(result.endpoint->moments.segment(chain, 1)[0], breakup ? .25 : .625, source_roundoff);
        near_source(result.endpoint->moments.segment(chain, 2)[0], breakup ? 1.25 : .375, source_roundoff);
        events.breakup.reset();
        events.coalescence = {};
        events.film = EqmomImplicitFilm{
            7, 1., [](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{1., 1., 0.}; }};
        const auto rejected = advance_eqmom_population(chain, pre.species, pre.population, events);
        EXPECT_EQ(rejected.status, Status::InvalidInput);
    }
}

EqmomEventBatch conditional_film_batch(const EqmomPopulationSchema& schema, double dt, double threshold_stock,
    double film_equilibrium_stock, double max_birth_moles_per_s)
{
    // One-molar-mass fixture with V=2. The first bin has unit total film
    // conductance per bubble and higher bins, including newborns, have none.
    auto events = batch(schema, dt);
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    events.film = EqmomImplicitFilm{7, 2., [=](const EqmomSecondaryPoint&, std::uint32_t tag)
        { return EqmomFilmValues{tag == 0 ? 2. : 0., 1., film_equilibrium_stock / 2.}; }};
    events.birth_equilibrium_mol_per_m3 = threshold_stock / 2.;
    events.birth_atoms = {{max_birth_moles_per_s / 4., 4., EqmomPhaseExchange::Dissolved}};
    return events;
}

struct ConditionalFilmReceipts
{
    Sum births, birth_moles, film_moles, lower_exits;
};

ConditionalFilmReceipts conditional_film_receipts(const EqmomPopulationAdvance& advance)
{
    ConditionalFilmReceipts totals;
    for (const auto& record : advance.replay)
    {
        const bool grouped = record->dissolved_film && record->dissolved_film->grouped_material;
        if (grouped)
            for (const auto& group : *record->dissolved_film->grouped_material)
                totals.film_moles += group.family_moles;
        for (const auto& allocation : record->allocations)
        {
            if (allocation.kind == EqmomAllocationKind::Birth)
            {
                totals.births += allocation.count;
                totals.birth_moles += allocation.family_mole_change.at(0);
            }
            if (allocation.kind == EqmomAllocationKind::LowerOutlet)
                totals.lower_exits += allocation.count;
            if (!grouped &&
                (allocation.kind == EqmomAllocationKind::Film || allocation.kind == EqmomAllocationKind::LowerOutlet))
                for (const double amount : allocation.family_mole_change)
                    totals.film_moles += amount;
        }
    }
    return totals;
}

void check_conditional_film_balance(const EqmomPopulationSchema& schema, const EqmomPopulationAdvance& result,
    double dissolved, double film, double birth, double total)
{
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    ASSERT_FALSE(result.replay.empty());
    const auto& endpoint = *result.endpoint;
    const auto receipts = conditional_film_receipts(result);
    const double liquid = endpoint.species.amount(schema.catalog(), 7, Phase::Dissolved);
    near_source(liquid, dissolved);
    near_source(receipts.film_moles.value(), film);
    near_source(receipts.birth_moles.value(), birth);
    near_source(mass(schema, endpoint) + liquid, total);
}

EqmomEventBatch split_events(const EqmomPopulationSchema& schema, double dt)
{
    auto events = batch(schema, dt);
    events.coalescence.constant = .9;
    events.breakup = EqmomBreakupLaw{[](double, auto) { return .14; }, {.14}, {}, {{.5, 1.}}};
    events.film = EqmomImplicitFilm{7, 1., [](const EqmomSecondaryPoint& point, auto)
        { return EqmomFilmValues{.4 + .12 * point.physical_mass_kg, 1., 0.}; }};
    return events;
}

TEST(EqmomSegmentPairBoundsTest, StrangCollisionHalfStepsFollowTheCrossSectionSSPRK2Count)
{
    const auto schema = make_family({0., 1., inf});
    constexpr double small_count = 8., large_count = 1., kernel = .125;
    const auto pre = two_segment_collision_stock(schema, small_count, large_count);
    auto events = batch(schema, 2.);
    events.bulk_volume_m3 = 4.;
    events.film = EqmomImplicitFilm{7, 1., [](const auto&, auto) { return EqmomFilmValues{0., 1., 0.}; }};
    events.coalescence.kernel = [](double x, double y) { return (x < 1.) != (y < 1.) ? kernel : 0.; };
    events.coalescence.support_bound = 1.;
    events.coalescence.segment_pair_bound = [](const auto&, std::size_t r, std::size_t s)
    {
        return r != s ? .25 : r == 0 ? .0625 : .5;
    };

    for (const auto measure : {EqmomCollisionMeasure::Continuous, EqmomCollisionMeasure::Secondary})
    {
        SCOPED_TRACE(static_cast<int>(measure));
        events.collision_measure = measure;
        const auto result = advance_eqmom_population(schema, pre.species, pre.population, events);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        ASSERT_EQ(result.replay.size(), 3u);
        EXPECT_EQ(result.replay[0]->stage, EqmomReplayStage::FirstCollision);
        EXPECT_EQ(result.replay[1]->stage, EqmomReplayStage::FilmAndBirths);
        EXPECT_EQ(result.replay[2]->stage, EqmomReplayStage::LastCollision);
        EXPECT_EQ(result.replay[1]->coalescence_count, 0.);

        // Only cross-section merges occur and each product stays in the large section.
        // The resulting dN_small/dt = -K N_small N_large / V is linear.
        const double euler_loss = .5 * events.duration_s * kernel * large_count / events.bulk_volume_m3;
        const double ssprk_loss = euler_loss * (1. - .5 * euler_loss);
        double expected_small = small_count;
        for (const auto index : {0u, 2u})
        {
            const auto& stage = *result.replay[index];
            const double mergers = expected_small * ssprk_loss;
            expected_small -= mergers;
            near_source(stage.coalescence_count, mergers);
            near_source(stage.successor_moments.segment(schema, 0)[0], expected_small);
            near_source(stage.successor_moments.segment(schema, 1)[0], large_count);
        }
        const auto& endpoint = *result.endpoint;
        near_source(endpoint.population.number, expected_small + large_count);
        near_source(endpoint.moments.segment(schema, 1)[1], large_count + .5 * (small_count - expected_small));
        EXPECT_EQ(
            endpoint.species.dispersedPopulations.front().amounts, pre.species.dispersedPopulations.front().amounts);
        EXPECT_EQ(endpoint.species.amount(schema.catalog(), 7, Phase::Dissolved),
            pre.species.amount(schema.catalog(), 7, Phase::Dissolved));
    }
}

TEST(EqmomSegmentPairBoundsTest, StrangPredictorCertifiesNewlyOccupiedSections)
{
    const auto schema = make_family({0., 1., inf});
    const auto pre = dirac(schema, .75);
    auto events = batch(schema, 1.);
    events.film = EqmomImplicitFilm{7, 1., [](const auto&, auto) { return EqmomFilmValues{0., 1., 0.}; }};
    events.coalescence.segment_pair_bound = [](const auto&, std::size_t r, std::size_t s) -> std::optional<double>
    { return r == 0 && s == 0 ? std::optional{.25} : std::nullopt; };

    for (const auto measure : {EqmomCollisionMeasure::Continuous, EqmomCollisionMeasure::Secondary})
    {
        SCOPED_TRACE(static_cast<int>(measure));
        std::size_t initial_pairs = 0, new_pairs = 0;
        events.collision_measure = measure;
        events.coalescence.kernel = [&](double x, double y)
        {
            if (x >= 1. || y >= 1.)
            {
                ++new_pairs;
                return 0.;
            }
            ++initial_pairs;
            return .25;
        };
        const auto failed = advance_eqmom_population(schema, pre.species, pre.population, events);
        ASSERT_EQ(failed.status, Status::SupportViolation) << failed.diagnostic;
        EXPECT_TRUE(failed.diagnostic.starts_with("First collision"));
        EXPECT_GT(initial_pairs, 0u);
        EXPECT_EQ(new_pairs, 0u);
        EXPECT_FALSE(failed.endpoint);
        EXPECT_TRUE(failed.replay.empty());
    }
}

TEST(EqmomStrangTest, NoncommutingMassDependentFilmConvergesAtSecondOrder)
{
    // Constant K and equal breakup close exactly through M2. The affine
    // conductance makes uptake depend on N and hence on collision order.
    // Integrate the unsplit equations independently by classical RK4.
    using State = std::array<double, 3>;
    const auto rhs = [](State y)
    {
        const auto [n, m, q] = y;
        const double dissolved = 3. - m;
        return State{.14 * n - .45 * n * n, (.4 * n + .12 * m) * dissolved,
            .9 * m * m - .07 * q + 2. * (.4 * m + .12 * q) * dissolved};
    };
    State reference{1., 1., 1.25};
    constexpr int fine = 4096;
    const auto shifted = [&](const State& derivative, double factor)
    {
        auto y = reference;
        for (unsigned k = 0; k < y.size(); ++k)
            y[k] += factor * derivative[k] / fine;
        return y;
    };
    for (int i = 0; i < fine; ++i)
    {
        const auto a = rhs(reference), b = rhs(shifted(a, .5)), c = rhs(shifted(b, .5)), d = rhs(shifted(c, 1.));
        for (unsigned k = 0; k < reference.size(); ++k)
            reference[k] += (a[k] + 2. * (b[k] + c[k]) + d[k]) / (6. * fine);
    }

    const auto schema = make_family({0., inf});
    State previous{};
    for (const int steps : {4, 8, 16, 32})
    {
        SCOPED_TRACE(steps);
        auto state = initial(schema, 1., 1., {{1., 1., 1.25}});
        state.species.set_amount(schema.catalog(), 7, Phase::Dissolved, 2.);
        auto events = split_events(schema, 1. / steps);
        for (int j = 0; j < steps; ++j)
        {
            events.start_time_s = j * events.duration_s;
            auto result = advance_eqmom_population(schema, state.species, state.population, events);
            ASSERT_TRUE(result.accepted()) << result.diagnostic;
            auto& endpoint = *result.endpoint;
            near_source(mass(schema, endpoint) + endpoint.species.amount(schema.catalog(), 7, Phase::Dissolved), 3.,
                source_roundoff);
            if (j + 1 == steps)
            {
                for (unsigned k = 0; k < reference.size(); ++k)
                {
                    SCOPED_TRACE(k);
                    const double error = std::abs(endpoint.moments.moments[k] / reference[k] - 1.);
                    ASSERT_GT(error, 0.);
                    const auto key = "M" + std::to_string(k) + "_n" + std::to_string(steps);
                    std::ostringstream value;
                    value.precision(12);
                    value << error;
                    RecordProperty(key, value.str());
                    if (previous[k] > 0.)
                        EXPECT_NEAR(std::log2(previous[k] / error), 2., .06);
                    previous[k] = error;
                }
            }
            state = {std::move(endpoint.species), std::move(endpoint.population)};
        }
    }
}

TEST(EqmomStrangTest, VacantBirthAndEitherCollisionOverdrawRetryWholeIntervals)
{
    using namespace eqmom_source_detail;
    const auto schema = make_family({0., inf});
    for (const bool vacant : {false, true})
    {
        SCOPED_TRACE(vacant);
        const auto input = coordinate_atom(schema, vacant ? 0. : 1., vacant ? 0. : 1.);
        auto events = split_events(schema, 1.);
        events.film->values = [](const auto&, auto) { return EqmomFilmValues{.001, 1., 0.}; };
        events.coalescence.constant = 2.25;
        if (vacant)
        {
            events.birth_atoms = {{1., 1., EqmomPhaseExchange::Dissolved}};
            events.birth_equilibrium_mol_per_m3 = 1.;
        }
        const auto failed = advance_eqmom_population(schema, input.species, input.population, events);
        ASSERT_EQ(failed.status, Status::CountDonorOverdraw) << failed.diagnostic;
        EXPECT_TRUE(failed.diagnostic.starts_with(vacant ? "Last collision" : "First collision"));
        ASSERT_TRUE(failed.shortfall);
        EXPECT_GT(failed.shortfall->requested, failed.shortfall->available);
        EXPECT_FALSE(failed.endpoint);
        EXPECT_TRUE(failed.replay.empty());

        SubstepSchedule schedule;
        NativeMaterialSteps materials(1);
        const auto exhausted = advance_window_substepped(schema, input.species, input.population, events,
            {.max_halvings = 0}, {}, &schedule, nullptr, false, nullptr, &materials);
        EXPECT_EQ(exhausted.status, Status::StepSizeExhausted);
        EXPECT_TRUE(schedule.leaves.empty());
        EXPECT_EQ(materials.size(), 1u);
        EXPECT_TRUE(materials.front().family.empty());
        constexpr EqmomSubstepControls controls{.relative_tolerance = .01};
        const auto accepted = advance_window_substepped(schema, input.species, input.population, events, controls, {},
            &schedule, nullptr, false, nullptr, &materials);
        ASSERT_TRUE(accepted.accepted()) << accepted.diagnostic;
        EXPECT_GT(accepted.refinements, 0u);
        ASSERT_FALSE(schedule.leaves.empty());
        ASSERT_EQ(accepted.replay.size(), 6 * schedule.leaves.size() - vacant);
        ASSERT_EQ(materials.size(), accepted.replay.size());
        const auto& path = accepted.replay;
        EXPECT_EQ(path.front()->stage, vacant ? EqmomReplayStage::FilmAndBirths : EqmomReplayStage::FirstCollision);
        if (vacant)
        {
            EXPECT_EQ(path[0]->successor_moments.moments[0], path[0]->duration_s);
            EXPECT_EQ(path[1]->stage, EqmomReplayStage::LastCollision);
            EXPECT_GT(path[1]->coalescence_count, 0.);
            EXPECT_GT(path[1]->breakup_count, 0.);
        }
        double elapsed = 0.;
        for (std::size_t i = 0; i < path.size(); ++i)
        {
            if (i)
                EXPECT_EQ(path[i - 1]->successor_moments, path[i]->predecessor_moments);
            if (path[i]->stage == EqmomReplayStage::FilmAndBirths)
            {
                EXPECT_EQ(path[i]->start_time_s, elapsed);
                elapsed += path[i]->duration_s;
            }
            else
            {
                EXPECT_EQ(materials[i].family.front().change, NativeMaterialStep::Expansion{});
                EXPECT_EQ(materials[i].dissolved.front().change, NativeMaterialStep::Expansion{});
            }
        }
        EXPECT_EQ(elapsed, 1.);
        BoussinesqSourceReceipts receipts;
        const auto compact = advance_window_substepped(
            schema, input.species, input.population, events, controls, {}, nullptr, nullptr, false, &receipts);
        check_compact_receipts(schema, accepted, compact, receipts);
        const auto standalone =
            advance_eqmom_population_substepped(schema, input.species, input.population, events, controls);
        ASSERT_TRUE(standalone.accepted()) << standalone.diagnostic;
        EXPECT_EQ(standalone.endpoint->moments, accepted.endpoint->moments);
    }
}

TEST(EqmomStrangTest, UnsplitFilmRetainsBinary64BackwardEulerAndSplitVacancySkipsCollisions)
{
    const auto schema = make_family({0., inf});
    auto input = dirac(schema, 1.);
    input.species.set_amount(schema.catalog(), 7, Phase::Dissolved, 2.);
    auto events = batch(schema, 1.);
    events.film = EqmomImplicitFilm{7, 1., [](const auto&, auto) { return EqmomFilmValues{1., 1., 0.}; }};
    const auto film = advance_eqmom_population(schema, input.species, input.population, events);
    ASSERT_TRUE(film.accepted()) << film.diagnostic;
    ASSERT_EQ(film.replay.size(), 1u);
    EXPECT_EQ(film.replay.front()->stage, EqmomReplayStage::Unsplit);
    EXPECT_EQ(film.endpoint->moments.moments, (std::vector<double>{1., 2., 4.}));
    EXPECT_EQ(film.endpoint->species.amount(schema.catalog(), 7, Phase::Dissolved), 1.);
    EXPECT_EQ(film.replay.front()->signed_moment_change.moments, (std::vector<double>{0., 1., 3.}));

    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    events.film->values = [](const auto&, auto) { return EqmomFilmValues{1., 1., 32.}; };
    events.breakup = EqmomBreakupLaw{[](double, auto) { return .125; }, {.125}, {}, {{.5, 1.}}};
    const auto exhausted = advance_eqmom_population(schema, input.species, input.population, events);
    ASSERT_TRUE(exhausted.accepted()) << exhausted.diagnostic;
    ASSERT_EQ(exhausted.replay.size(), 2u);
    EXPECT_EQ(exhausted.replay.back()->stage, EqmomReplayStage::FilmAndBirths);
    EXPECT_EQ(exhausted.endpoint->population.number, 0.);
    EXPECT_EQ(exhausted.endpoint->species.amount(schema.catalog(), 7, Phase::Dissolved), 3.);
}

void check_split_film_collision_replay(bool overlap, bool retain = false)
{
    using enum EqmomAllocationKind;
    constexpr double initial_kg = .6875, initial_dissolved = 17., threshold = 16., birth_kg = .75;
    constexpr double capacity = 2., pressure = 1e5, temperature = 320.;
    constexpr std::array initial_moles{initial_kg};
    constexpr double gas_cv = 20., liquid_cv = 40., gas_R = 8.31446261815324, liquid_v = .001;
    constexpr ThermodynamicBounds bounds{250., 400., 1e4, 1e8};
    const auto catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{7, "A", 1., {{"A", 1}}, {Phase::Dissolved, Phase::Dispersed}}});
    const auto gas = make_ideal_gas_mixture(catalog, {{gas_cv, temperature, gas_cv * temperature}}, bounds);
    const auto liquid = make_linear_compressible_mixture_liquid(catalog, bounds,
        [](std::span<const double>)
        {
            return LinearCompressibleMixtureLiquid{
                temperature, pressure, 1 / liquid_v, liquid_cv, 0., 0., liquid_cv * temperature};
        });
    const PartialMolarEnthalpyLaw gas_h{{"ideal A", 1, catalog->fingerprint()}, bounds,
        [](double t, double, std::span<const double>)
        { return PartialMolarEnthalpyPoint{{(gas_cv + gas_R) * t}, {gas_cv + gas_R}, {0.}}; }};
    const PartialMolarEnthalpyLaw liquid_h{{"dissolved A", 1, catalog->fingerprint()}, bounds,
        [](double t, double p, std::span<const double>)
        { return PartialMolarEnthalpyPoint{{liquid_cv * t + p * liquid_v}, {liquid_cv}, {liquid_v}}; }};
    const std::array counterparts{EqmomThermalCounterpartBinding{EqmomPhaseExchange::Dissolved, 0, &liquid_h}};
    const std::array phases{PhaseThermalState{liquid, {initial_dissolved}, pressure}};
    constexpr double energy = (initial_kg * gas_cv + initial_dissolved * liquid_cv) * temperature;

    constexpr auto beta = EqmomKernelKind::Beta;
    // Pin the third origin at 9/8 kg in both layouts. The first band
    // admits the two zero-width packets under strict compact recovery.
    const double band = retain ? .89104736328125 : .88634765625, second = retain ? 1. : .9921875;
    const double cut = overlap && !retain ? 1.1517846027818042 : 1.125;
    const std::vector<EqmomSegmentSpec> cuts{{0., 1., beta, 1, 4, 0, cube}, {1., cut, beta, 1, 4, 1, cube},
        {cut, 2., beta, 1, 4, 2, cube}, {2., inf, EqmomKernelKind::ShiftedGamma, 2, 4, 3, cube}};
    const EqmomPopulationSchema schema{catalog, catalog->fingerprint(), "bubbles", PhaseBinding{}, 1., {{7, 1.}},
        overlap ? make_eqmom_overlapping_segments(cuts, {band, second, .9375}) : cuts,
        EqmomLowerBoundaryPolicy::OpenZero, EqmomUpperBoundaryPolicy::Unbounded,
        {.inversion = EqmomInversionVersion::StrictCentered, .packing = EqmomPackingVersion::NativeCubicBeta1}};
    ASSERT_EQ(schema.segments()[2].lower_mass_kg, 1.125);
    auto pre = coordinate_atom(schema, 1., initial_kg);
    pre.species.set_amount(*catalog, 7, Phase::Dissolved, initial_dissolved);
    const auto pre_moments = eqmom_unpack_moments(schema, 1., initial_moles, pre.population.shape);
    const auto pre_rule = build_eqmom_quadrature(schema, pre_moments, invert_eqmom_moments(schema, pre_moments));

    const double collision_rate = retain ? .5 : .25, breakup_rate = collision_rate;
    auto events = batch(schema, 1.);
    // Two physical sizes, with the small one growing into a band. Only the small
    // bubbles merge and only the large ones divide. The two-state rate
    // equations give an independent count oracle across both cuts.
    events.coalescence.kernel = [collision_rate](double x, double y) { return x < 1. && y < 1. ? collision_rate : 0.; };
    events.coalescence.support_bound = collision_rate;
    events.breakup = EqmomBreakupLaw{[breakup_rate](double, std::uint32_t tag) { return tag >= 2 ? breakup_rate : 0.; },
        {0., 0., breakup_rate, breakup_rate}, {}, {{.5, 1.}}};
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    events.birth_equilibrium_mol_per_m3 = threshold;
    events.birth_atoms = {{capacity / birth_kg, birth_kg, EqmomPhaseExchange::Dissolved}};
    events.film = EqmomImplicitFilm{7, 1., [](const EqmomSecondaryPoint&, std::uint32_t tag)
        { return EqmomFilmValues{1. / 24., tag >= 2 ? 2. : 1., threshold - 1.}; }};
    const auto result = advance_eqmom_population(
        schema, pre.species, pre.population, events, {.minimum_overlap_transfer_mass_kg = retain ? 10. : 0.});
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    constexpr std::array stages{
        EqmomReplayStage::FirstCollision, EqmomReplayStage::FilmAndBirths, EqmomReplayStage::LastCollision};
    ASSERT_EQ(result.replay.size(), stages.size());
    const auto& endpoint = *result.endpoint;
    const double dissolved = endpoint.species.amount(*catalog, 7, Phase::Dissolved);
    const auto& final_moles = endpoint.species.dispersedPopulations.front().amounts;

    const auto transfers = conditional_film_receipts(result);
    EXPECT_GT(transfers.birth_moles.value(), 0.);
    EXPECT_LT(transfers.birth_moles.value(), capacity);
    EXPECT_GT(transfers.film_moles.value(), 0.);
    EXPECT_EQ(transfers.lower_exits.value(), 0.);
    near_source(transfers.births.value() * birth_kg, transfers.birth_moles.value(), source_roundoff);
    near_source(dissolved, threshold, source_roundoff);
    near_source(final_moles.front(), initial_kg + initial_dissolved - threshold, source_roundoff);
    near_source(
        transfers.birth_moles.value() + transfers.film_moles.value(), initial_dissolved - threshold, source_roundoff);

    Sum expected_number, forward_count, forward_kg;
    expected_number += 1.;
    double expected_kg = initial_kg, small = 1., large = 0.;
    std::array<Sum, 2> routed_births;
    const auto* moments = &pre_moments;
    for (std::size_t j = 0; j < result.replay.size(); ++j)
    {
        SCOPED_TRACE(j);
        const auto& record = result.replay[j];
        const bool film = stages[j] == EqmomReplayStage::FilmAndBirths;
        EXPECT_EQ(record->stage, stages[j]);
        EXPECT_EQ(record->step_id, events.step_id);
        EXPECT_EQ(record->substep_id, events.substep_id);
        EXPECT_EQ(record->duration_s, film ? 1. : .5);
        EXPECT_EQ(record->predecessor_moments, *moments);
        ASSERT_FALSE(record->beta_reduction);
        for (std::size_t k = 0; k < schema.total_moment_width(); ++k)
        {
            const double before = record->predecessor_moments.moments[k];
            const double after = record->successor_moments.moments[k];
            EXPECT_NEAR(
                before + record->signed_moment_change.moments[k], after, source_roundoff * std::max(before, after));
        }
        moments = &record->successor_moments;
        if (film)
        {
            EXPECT_EQ(record->breakup_count, 0.);
            EXPECT_EQ(record->coalescence_count, 0.);
            expected_number += transfers.births.value();
            small += transfers.births.value();
            expected_kg += initial_dissolved - threshold;
        }
        else
        {
            const double h = record->duration_s;
            const double change = h * (breakup_rate * large - .5 * collision_rate * small * small);
            const double predicted_small = small + 2. * change, predicted_large = large - change;
            const double merged = .25 * h * collision_rate * (small * small + predicted_small * predicted_small);
            const double broken = .5 * h * breakup_rate * (large + predicted_large);
            small += 2. * (broken - merged);
            large += merged - broken;
            constexpr double rule_tolerance = EqmomSourceControls{}.integration_relative_tolerance;
            near_source(record->coalescence_count, merged, rule_tolerance);
            near_source(record->breakup_count, broken, rule_tolerance);
            expected_number += record->breakup_count;
            expected_number += -record->coalescence_count;
        }
        Sum native_count, native_kg;
        for (std::size_t r = 0; r < schema.segments().size(); ++r)
        {
            const auto block = moments->segment(schema, r);
            native_count += block[0];
            native_kg += eqmom_coordinate_detail::EqmomSegmentCoordinate{schema, r}.native_segment_mass_kg(block);
        }
        near_source(native_count.value(), expected_number.value(), source_roundoff);
        near_source(native_kg.value(), expected_kg, source_roundoff);
        for (const auto& allocation : record->allocations)
        {
            if (allocation.kind == Film || allocation.kind == Birth)
                EXPECT_TRUE(film);
            if (film && allocation.kind == ProductDestination && allocation.product_mass_kg == birth_kg)
            {
                ASSERT_TRUE(allocation.second_donor_segment);
                ASSERT_LT(*allocation.second_donor_segment, routed_births.size());
                routed_births[*allocation.second_donor_segment] += allocation.count;
            }
        }
        ASSERT_EQ(record->crossings.size(), 3u);
        const auto& first_join = record->crossings.front();
        forward_count += first_join.forward_count;
        forward_kg +=
            overlap ? first_join.left_incidence.front() : first_join.forward_count * first_join.boundary_mass_kg;
    }
    EXPECT_EQ(*moments, endpoint.moments);
    near_source(endpoint.population.number, expected_number.value(), source_roundoff);
    if (overlap)
    {
        if (retain)
            EXPECT_EQ(forward_count.value(), 0.);
        else
            EXPECT_GT(forward_count.value(), 0.);
        const auto velocity = [](std::size_t, double) { return std::array{1., 0., 0.}; };
        const auto joins = evaluate_eqmom_join_transfers(schema, result.replay, velocity);
        EXPECT_EQ(joins.duration_s, events.duration_s);
        near_source(joins.joins.front().forward.count, forward_count.value(), source_roundoff);
        near_source(joins.joins.front().forward.mass_kg, forward_kg.value(), source_roundoff);
        auto damaged = result.replay;
        damaged.pop_back();
        EXPECT_THROW((void) evaluate_eqmom_join_transfers(schema, damaged, velocity), std::invalid_argument);
        const double root = (std::cbrt(birth_kg) - band) / (1. - band);
        const double right_fraction = root * root * (3. - 2. * root);
        near_source(routed_births[0].value(), (1. - right_fraction) * transfers.births.value(), source_roundoff);
        near_source(routed_births[1].value(), right_fraction * transfers.births.value(), source_roundoff);
        std::array<Sum, 4> products;
        const auto& last = *result.replay.back();
        for (const auto& event : last.allocations)
            if (event.kind == ProductDestination)
                products.at(event.second_donor_segment.value()) += event.count;
        near_source(products[0].value(), 2. * (1. - right_fraction) * last.breakup_count, source_roundoff);
        near_source(products[1].value(), 2. * right_fraction * last.breakup_count, source_roundoff);
        near_source(products[2].value(), last.coalescence_count, source_roundoff);
        EXPECT_EQ(products[3].value(), 0.);
        if (!retain)
        {
            EXPECT_GT(forward_kg.value(), schema.segments()[1].lower_mass_kg * forward_count.value());
            EXPECT_LT(forward_kg.value(), schema.segments()[0].upper_mass_kg * forward_count.value());
        }
    }

    for (const double sigma : {0., 1e3})
    {
        SCOPED_TRACE(sigma);
        const SurfaceTensionLaw tension{
            "constant A", 1, 250., 400., false, [sigma](double) { return SurfaceTensionPoint{sigma, 0.}; }};
        constexpr double sphere_factor = 4. * std::numbers::pi / 3.;
        // Independent radius equation at the initial temperature and pressure.
        const double rhs = initial_kg * gas_R * temperature / sphere_factor;
        double lo = 0., hi = std::cbrt(rhs / pressure);
        for (unsigned i = 0; i < 64; ++i)
        {
            const double r = std::midpoint(lo, hi);
            if (r * r * (pressure * r + 2 * sigma) < rhs)
                lo = r;
            else
                hi = r;
        }
        const double work_volume = initial_dissolved * liquid_v + sphere_factor * physical_cube(std::midpoint(lo, hi));
        const EqmomCellThermalInput input{{1., initial_moles, pre_moments, pre_rule},
            {endpoint.population.number, final_moles, endpoint.moments, endpoint.quadrature}, phases, result.replay,
            energy, work_volume, {}};
        const EqmomThermalReplayConfig config{schema, *gas, tension, gas_h, counterparts, {}, {}, {true, true},
            QbmmCapillaryEnergyBasis::MechanicalGasInternalEnergy};
        const auto replay = evaluate_eqmom_thermal_replay(config, input, pressure);
        ASSERT_EQ(replay.anchors.size(), result.replay.size());
        near_source(replay.anchors.front().temperature_K, temperature, 2e-10);
        ASSERT_EQ(replay.final.phases.size(), 1u);
        near_source(replay.final.phases.front().moles.front(), dissolved, source_roundoff);
        EXPECT_EQ(replay.external_energy_J, 0.);
        const double final_energy = (final_moles.front() * gas_cv + dissolved * liquid_cv) * replay.final.temperature_K;
        near_source(replay.final.total_internal_energy_J, final_energy, 2e-10);
        near_source(final_energy + pressure * (replay.final.total_volume_m3 - work_volume), energy, 2e-10);
        for (const auto& material : replay.materials)
        {
            EXPECT_EQ(material.family_energy_J + material.counterpart_energy_J, 0.);
            if (material.kind == Birth || material.kind == Film)
            {
                const double donor_temperature = replay.anchors.at(material.substep).temperature_K;
                near_source(material.family_energy_J,
                    material.family_mole_change.front() * (liquid_cv * donor_temperature + pressure * liquid_v),
                    source_roundoff);
            }
        }
        Sum replayed_forward_count, replayed_forward_kg;
        for (const auto& crossing : replay.interfaces)
        {
            const auto& node = crossing.common_state.node;
            near_source(node.absolute_pressure_pa, pressure + 2 * sigma / node.radius_m, 2e-10);
            if (crossing.right_segment == 1)
            {
                replayed_forward_count += crossing.forward_count;
                replayed_forward_kg += crossing.forward_count * node.mass_kg;
            }
        }
        near_source(replayed_forward_count.value(), forward_count.value(), source_roundoff);
        near_source(replayed_forward_kg.value(), forward_kg.value(), source_roundoff);
    }
}

TEST(EqmomPopulationEventsTest, SplitFilmConservesAndReplaysHardCut)
{
    check_split_film_collision_replay(false);
}

TEST(EqmomPopulationEventsTest, SplitFilmConservesAndReplaysOverlap)
{
    check_split_film_collision_replay(true);
}

TEST(EqmomPopulationEventsTest, SplitFilmConservesAndReplaysWithInteriorRetention)
{
    check_split_film_collision_replay(true, true);
}

TEST(EqmomStrangTest, HalfQuantumPairRejectsBeforeFullOrCompactPublication)
{
    const auto schema = make_family({0., inf});
    const auto input = dirac(schema, 1.);
    auto events = split_events(schema, 1.);
    events.breakup.reset();
    events.coalescence.constant = 4. * std::numeric_limits<double>::denorm_min();
    const auto full = advance_eqmom_population(schema, input.species, input.population, events);
    eqmom_source_detail::BoussinesqSourceReceipts receipts;
    const auto compact = eqmom_source_detail::advance_once(
        schema, input.species, input.population, events, {}, nullptr, false, &receipts);
    EXPECT_EQ(full.status, Status::IntegrationFailure) << full.diagnostic;
    EXPECT_EQ(compact.status, full.status);
    EXPECT_FALSE(full.endpoint);
    EXPECT_FALSE(compact.endpoint);
    EXPECT_TRUE(full.replay.empty());
    EXPECT_EQ(receipts.substeps, 0u);
}

TEST(EqmomConditionalBirthTest, CoupledLinearFilmUsesTheEndpointOnAllThreeBranches)
{
    const auto schema = make_family({0., 3.5, 8.});
    auto pre = dirac(schema, 3.);
    struct Example
    {
        const char* name;
        double stock, film_equilibrium, capacity, dissolved, film, birth;
    };
    // Here F(n)=n-e, with one predecessor and h=1. The entry from above
    // has n0=3, e=2.5, n*=2 and B=2. Film-first would reach 2.75 and then
    // consume only .75 to pin the endpoint. The coupled debit is 1.5.
    constexpr std::array examples{Example{"sliding at equality", 2., 2.5, 2., 2., -.5, .5},
        Example{"entry from above", 3., 2.5, 2., 2., -.5, 1.5},
        Example{"entry from below", 1.75, 2.5, 2., 2., -.5, .25}, Example{"full birth", 5., 2.5, 2., 2.75, .25, 2.},
        Example{"sub-saturation", 1., 2.5, 2., 1.75, -.75, 0.},
        Example{"equality without return", 2., 2., 2., 2., 0., 0.},
        Example{"zero power with active film", 2., 2.5, 0., 2.25, -.25, 0.}};
    for (const auto& [name, stock, equilibrium, capacity, dissolved, film, birth] : examples)
    {
        SCOPED_TRACE(name);
        pre.species.set_amount(schema.catalog(), 7, Phase::Dissolved, stock);
        const auto events = conditional_film_batch(schema, 1., 2., equilibrium, capacity);
        const auto result = advance_eqmom_population(schema, pre.species, pre.population, events);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        check_conditional_film_balance(schema, result, dissolved, film, birth, stock + 3.);
        near_source(conditional_film_receipts(result).births.value(), birth / 4.);
        const auto& endpoint = *result.endpoint;
        near_source(endpoint.population.number, 1. + birth / 4.);
        const auto donor = endpoint.moments.segment(schema, 0);
        const auto newborn = endpoint.moments.segment(schema, 1);
        for (std::size_t k = 0; k < donor.size(); ++k)
        {
            near_source(donor[k], std::pow((3. + film) / 3.5, k));
            near_source(newborn[k], (birth / 4.) * std::pow(1. / 9., k));
        }
        if (birth == 0.)
            EXPECT_TRUE(std::ranges::none_of(result.replay.front()->allocations,
                [](const auto& allocation) { return allocation.kind == EqmomAllocationKind::Birth; }));
    }
}

TEST(EqmomConditionalBirthTest, SlidingDeparturePassesThroughZeroAndFullDuty)
{
    const auto schema = make_family({0., 3.5, 8.});
    auto pre = dirac(schema, 3.);
    pre.species.set_amount(schema.catalog(), 7, Phase::Dissolved, 2.);
    constexpr double h = .25;
    struct Example
    {
        double supply_at_threshold, duty, dissolved;
    };
    constexpr std::array examples{Example{-1. / 16., 0., 2. - 1. / 80.}, Example{0., 0., 2.},
        Example{1. / 16., 1. / 16., 2.}, Example{15. / 16., 15. / 16., 2.}, Example{1., 1., 2.},
        Example{17. / 16., 1., 2. + 1. / 80.}};
    for (const auto& [supply, duty, dissolved] : examples)
    {
        SCOPED_TRACE(supply);
        const auto events = conditional_film_batch(schema, h, 2., 2. + supply, 1.);
        const auto result = advance_eqmom_population(schema, pre.species, pre.population, events);
        const double birth = h * duty;
        check_conditional_film_balance(schema, result, dissolved, 2. - dissolved - birth, birth, 5.);
    }
}

TEST(EqmomConditionalBirthTest, ConstantSlidingPreservesIntegratedBirthsOnHalvedSteps)
{
    const auto schema = make_family({0., 3.5, 8.});
    auto pre = dirac(schema, 3.);
    pre.species.set_amount(schema.catalog(), 7, Phase::Dissolved, 2.);
    const auto full_events = conditional_film_batch(schema, 1., 2., 2.5, 2.);
    const auto full = advance_eqmom_population(schema, pre.species, pre.population, full_events);
    ASSERT_TRUE(full.accepted()) << full.diagnostic;
    check_conditional_film_balance(schema, full, 2., -.5, .5, 5.);

    const auto adaptive = advance_eqmom_population_substepped(schema, pre.species, pre.population, full_events);
    ASSERT_TRUE(adaptive.accepted()) << adaptive.diagnostic;
    EXPECT_EQ(adaptive.refinements, 0u);
    ASSERT_EQ(adaptive.replay.size(), 2u);
    EXPECT_EQ(adaptive.replay[0]->successor_moments.moments, adaptive.replay[1]->predecessor_moments.moments);
    check_conditional_film_balance(schema, adaptive, 2., -.5, .5, 5.);

    for (const int steps : {2, 4, 8})
    {
        SCOPED_TRACE(steps);
        const double h = 1. / steps;
        auto state = pre;
        Sum film, birth;
        for (int i = 0; i < steps; ++i)
        {
            auto events = conditional_film_batch(schema, h, 2., 2.5, 2.);
            events.start_time_s = i * h;
            const auto result = advance_eqmom_population(schema, state.species, state.population, events);
            ASSERT_TRUE(result.accepted()) << result.diagnostic;
            check_conditional_film_balance(schema, result, 2., -.5 * h, .5 * h, 5.);
            const auto receipts = conditional_film_receipts(result);
            film.append(receipts.film_moles);
            birth.append(receipts.birth_moles);
            state = {result.endpoint->species, result.endpoint->population};
        }
        near_source(film.value(), -.5);
        near_source(birth.value(), .5);
        near_source(state.population.number, full.endpoint->population.number);
    }
}

TEST(EqmomConditionalBirthTest, TransverseCrossingHasFirstOrderLocalBirthDiscrepancy)
{
    const auto schema = make_family({0., 3.5, 8.});
    for (const double h : {.25, .125, .0625})
    {
        SCOPED_TRACE(h);
        auto pre = dirac(schema, 3.);
        const double stock = 2. - 1.25 * h;
        pre.species.set_amount(schema.catalog(), 7, Phase::Dissolved, stock);
        // At n*=2, the film returns 2.5 mol/s and maximal births consume
        // 1 mol/s. The first half reaches equality with no birth debit.
        const auto full_events = conditional_film_batch(schema, h, 2., 4.5, 1.);
        const auto full = advance_eqmom_population(schema, pre.species, pre.population, full_events);
        ASSERT_TRUE(full.accepted()) << full.diagnostic;
        const double full_dissolved = 2. + .25 * h / (1. + h);
        check_conditional_film_balance(schema, full, full_dissolved, stock - full_dissolved - h, h, stock + 3.);

        auto half_events = conditional_film_batch(schema, .5 * h, 2., 4.5, 1.);
        const auto first = advance_eqmom_population(schema, pre.species, pre.population, half_events);
        ASSERT_TRUE(first.accepted()) << first.diagnostic;
        check_conditional_film_balance(schema, first, 2., -1.25 * h, 0., stock + 3.);
        half_events.start_time_s = .5 * h;
        const auto second =
            advance_eqmom_population(schema, first.endpoint->species, first.endpoint->population, half_events);
        ASSERT_TRUE(second.accepted()) << second.diagnostic;
        const double half_dissolved = 2. + .75 * h / (1. + .5 * h);
        check_conditional_film_balance(
            schema, second, half_dissolved, 2. - half_dissolved - .5 * h, .5 * h, stock + 3.);
        const double unmatched_birth = conditional_film_receipts(full).birth_moles.value() -
                                       conditional_film_receipts(first).birth_moles.value() -
                                       conditional_film_receipts(second).birth_moles.value();
        near_source(unmatched_birth / h, .5);
    }
}

TEST(EqmomConditionalBirthTest, FullDutySmoothFilmConvergesUnderTimestepHalving)
{
    const auto schema = make_family({0., 3.5, 8.});
    const double exact = 2. + std::exp(-1.);
    double previous_error = 0.;
    for (const int steps : {4, 8, 16})
    {
        SCOPED_TRACE(steps);
        auto state = dirac(schema, 3.);
        state.species.set_amount(schema.catalog(), 7, Phase::Dissolved, 3.);
        const double h = 1. / steps;
        Sum birth;
        for (int i = 0; i < steps; ++i)
        {
            auto events = conditional_film_batch(schema, h, 1., 2.5, .5);
            events.start_time_s = i * h;
            const auto result = advance_eqmom_population(schema, state.species, state.population, events);
            ASSERT_TRUE(result.accepted()) << result.diagnostic;
            birth.append(conditional_film_receipts(result).birth_moles);
            state = {result.endpoint->species, result.endpoint->population};
        }
        // Full duty gives n'=2-n. The N-step backward-Euler factor is
        // (1+h)^(-N); the exact decay factor at unit time is exp(-1).
        const double dissolved = state.species.amount(schema.catalog(), 7, Phase::Dissolved);
        near_source(dissolved, 2. + std::pow(1. + h, -steps));
        near_source(birth.value(), .5);
        const double error = std::abs(dissolved - exact) / exact;
        if (previous_error > 0.)
        {
            EXPECT_GT(previous_error / error, 1.8);
            EXPECT_LT(previous_error / error, 2.);
        }
        previous_error = error;
    }
}

TEST(EqmomConditionalBirthTest, EmptyPredecessorUsesAlgebraicBirthWithoutSampling)
{
    const auto schema = make_family({0., 3.5, 8.});
    auto empty = coordinate_atom(schema, 0., 0.);
    for (const auto& [stock, threshold, capacity, dissolved, birth] :
        {std::array{1., 2., 2., 1., 0.}, std::array{2., 2., 2., 2., 0.}, std::array{3., 2., 2., 2., 1.},
            std::array{5., 2., 2., 3., 2.}, std::array{.5, 0., .5, 0., .5}})
    {
        SCOPED_TRACE(stock);
        empty.species.set_amount(schema.catalog(), 7, Phase::Dissolved, stock);
        auto events = conditional_film_batch(schema, 1., threshold, 2.5, capacity);
        events.film->values = [](const EqmomSecondaryPoint&, std::uint32_t)
        {
            ADD_FAILURE() << "An empty predecessor has no film samples.";
            return EqmomFilmValues{};
        };
        const auto result = advance_eqmom_population(schema, empty.species, empty.population, events);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        check_conditional_film_balance(schema, result, dissolved, 0., birth, stock);
        EXPECT_TRUE(result.replay.front()->predecessor_samples.empty());
        near_source(result.endpoint->population.number, birth / 4.);
    }
}

TEST(EqmomConditionalBirthTest, ContinuousLowerCutAccountsForSurvivingShrinkageAndFullReturns)
{
    const auto schema = make_family({1., 2., 8.});
    auto pre = slab(schema, 1., 2.);
    for (const auto& [stock, cut, birth] :
        {std::array{121. / 128., .375, 0.}, std::array{1.625, .25, 11. / 32.}, std::array{273. / 128., .125, .5}})
    {
        SCOPED_TRACE(cut);
        pre.species.set_amount(schema.catalog(), 7, Phase::Dissolved, stock);
        const auto events = conditional_film_batch(schema, 1., 1.75, 2., .5);
        const auto result = advance_eqmom_population(schema, pre.species, pre.population, events);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        // The unit density translates by -cut. The removed band contributes
        // cut*(1+cut/2) mol; the rest contributes cut*(1-cut) mol.
        const double retained = 1. - cut;
        const double returns = cut * (1. + .5 * cut) + cut * retained;
        check_conditional_film_balance(schema, result, 2. - cut, -returns, birth, stock + 1.5);
        const auto& record = *result.replay.front();
        ASSERT_TRUE(record.dissolved_film);
        EXPECT_TRUE(record.dissolved_film->includes_lower_outlet);
        const auto moments = result.endpoint->moments.segment(schema, 0);
        for (std::size_t k = 0; k < moments.size(); ++k)
            near_source(moments[k], std::pow(retained, k + 1) / (k + 1));
        near_source(conditional_film_receipts(result).lower_exits.value(), cut);
        near_source(result.endpoint->population.number, retained + birth / 4.);
    }
}

TEST(EqmomConditionalBirthTest, FullyExhaustedPredecessorReturnsItsNativeStockBeforeBirthAudit)
{
    const auto schema = make_family({1., 3., 8.});
    auto pre = dirac(schema, 1.25);
    pre.species.set_amount(schema.catalog(), 7, Phase::Dissolved, 2.);
    const auto events = conditional_film_batch(schema, 1., 2., 6., 2.);
    const auto result = advance_eqmom_population(schema, pre.species, pre.population, events);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    check_conditional_film_balance(schema, result, 2., -1.25, 1.25, 3.25);
    ASSERT_TRUE(result.replay.front()->dissolved_film);
    EXPECT_TRUE(result.replay.front()->dissolved_film->exhausted_original_stock);
    EXPECT_EQ(result.endpoint->moments.segment(schema, 0)[0], 0.);
    near_source(conditional_film_receipts(result).lower_exits.value(), 1.);
    near_source(result.endpoint->population.number, 1.25 / 4.);
}

TEST(EqmomConditionalBirthTest, AtomicLowerExitThatSkipsTheRootRejectsWithoutPublication)
{
    const auto schema = make_family({1., 3., 8.});
    auto pre = dirac(schema, 2.);
    pre.species.set_amount(schema.catalog(), 7, Phase::Dissolved, 1.);
    // The donor exits abruptly at n=2.5. The residual jumps from -.5
    // to +.5; a debit in [0,.25] cannot make the residual zero at the switch.
    // At n*=4 the threshold itself is unreachable, but the off branch
    // must still certify a root across the same atomic jump.
    for (double threshold : {2.5, 4.})
    {
        SCOPED_TRACE(threshold);
        const auto events = conditional_film_batch(schema, 1., threshold, 3.5, .25);
        const auto result = advance_eqmom_population(schema, pre.species, pre.population, events);
        EXPECT_EQ(result.status, Status::IntegrationFailure) << result.diagnostic;
        EXPECT_FALSE(result.endpoint);
        EXPECT_TRUE(result.replay.empty());
    }
}

TEST(EqmomConditionalBirthTest, OpposingDiscreteFilmTransfersReserveOnlyNetUptakeWithoutAnOutlet)
{
    const auto schema = make_family({0., 4., 8.});
    auto pre = initial(schema, 2., 9., EqmomExpandedMoments{{1., .5, .25, 1., .75, .5625}});
    pre.species.set_amount(schema.catalog(), 7, Phase::Dissolved, 1.);
    auto events = batch(schema, 1.);
    events.film = EqmomImplicitFilm{7, 1.,
        [](const EqmomSecondaryPoint&, std::uint32_t tag) { return EqmomFilmValues{1., 1., tag == 0 ? 0. : 2.5}; }};
    events.birth_equilibrium_mol_per_m3 = 1.;
    events.birth_atoms = {{1. / 5.5, 5.5, EqmomPhaseExchange::Dissolved}};
    // The first atom takes 1 mol and the other returns 1.5. The original
    // stock need only fund the .5 mol birth, despite the gross film uptake.
    eqmom_source_detail::NativeMaterialSteps material;
    const auto result = eqmom_source_detail::advance_once(
        schema, pre.species, pre.population, events, {}, nullptr, false, nullptr, &material);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    check_conditional_film_balance(schema, result, 1., -.5, .5, 10.);
    ASSERT_TRUE(result.replay.front()->dissolved_film);
    EXPECT_FALSE(result.replay.front()->dissolved_film->includes_lower_outlet);
    ASSERT_EQ(material.size(), 1u);
    const auto& reserved = material.front().dissolved.front().original_debit;
    near_source(reserved[0] + reserved[1], .5);
}

TEST(EqmomConditionalBirthTest, SameStageDissolutionCannotFundBirths)
{
    const auto schema = make_family({1., 3., 8.});
    auto pre = dirac(schema, 2.);
    pre.species.set_amount(schema.catalog(), 7, Phase::Dissolved, .5);
    // Return 2 mol, pin dissolved stock at 1 mol and request 1.5 mol of
    // birth. Only .5 mol of original dissolved material can fund births.
    const auto events = conditional_film_batch(schema, 1., 1., 6., 2.);
    const auto result = advance_eqmom_population(schema, pre.species, pre.population, events);
    EXPECT_EQ(result.status, Status::SpeciesDonorOverdraw) << result.diagnostic;
    ASSERT_TRUE(result.shortfall);
    EXPECT_EQ(result.shortfall->species, 7u);
    EXPECT_EQ(result.shortfall->phase, Phase::Dissolved);
    near_source(result.shortfall->requested, 1.5);
    near_source(result.shortfall->available, .5);
    EXPECT_FALSE(result.endpoint);
    EXPECT_TRUE(result.replay.empty());
}

TEST(EqmomConditionalBirthTest, AtomicAndCubicKernelsShareTheDutyFromThePhysicalMean)
{
    const auto schema = eqmom_test::with_coordinates(make_family({0., 1., 8.}, {2, 1}), std::array{cube, physical},
        EqmomClosureVersions{.inversion = EqmomInversionVersion::StrictCentered});
    auto empty = coordinate_atom(schema, 0., 0.);
    empty.species.set_amount(schema.catalog(), 7, Phase::Dissolved, 3.);
    constexpr double mean = .25, width = .01;
    const double physical_mean = cubic_birth_mass(0., mean, width).convert_to<double>();
    for (const bool targeted : {false, true})
    {
        SCOPED_TRACE(targeted);
        auto events = conditional_film_batch(schema, 1., 2., 0., 0.);
        events.birth_atoms = {{1., 2., EqmomPhaseExchange::Dissolved}};
        events.birth_kernels = {targeted ? make_eqmom_beta_birth_for_mean_mass(
                                               schema, 2., physical_mean, absolute_birth, EqmomPhaseExchange::Dissolved)
                                         : EqmomBirthKernel{0, {2., mean, 1., width}, EqmomPhaseExchange::Dissolved}};
        const auto result = advance_eqmom_population(schema, empty.species, empty.population, events);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        check_conditional_film_balance(schema, result, 2., 0., 1., 3.);
        const double duty = 1. / (2. + 2. * physical_mean);
        const auto& endpoint = *result.endpoint;
        near_source(endpoint.moments.segment(schema, 0)[0], 2. * duty);
        near_source(endpoint.moments.segment(schema, 1)[0], duty);
        Sum kernel_count, kernel_moles, atom_count, atom_moles;
        for (const auto& allocation : result.replay.front()->allocations)
        {
            if (allocation.kind != EqmomAllocationKind::Birth)
                continue;
            if (allocation.product_mass_kg < 1.)
            {
                kernel_count += allocation.count;
                kernel_moles += allocation.family_mole_change.at(0);
            }
            else
            {
                atom_count += allocation.count;
                atom_moles += allocation.family_mole_change.at(0);
            }
        }
        near_source(kernel_count.value(), 2. * duty);
        near_source(atom_count.value(), duty);
        near_source(kernel_moles.value(), 2. * duty * physical_mean);
        near_source(atom_moles.value(), 2. * duty);
    }
}

TEST(EqmomConditionalBirthTest, InvalidThresholdBatchesRejectBeforeSampling)
{
    const auto schema = make_family({0., 3.5, 8.});
    const auto pre = dirac(schema, 3.);
    auto events = conditional_film_batch(schema, 1., 2., 2.5, 2.);
    events.film->values = [](const EqmomSecondaryPoint&, std::uint32_t)
    {
        ADD_FAILURE() << "Invalid conditional batches must reject before sampling.";
        return EqmomFilmValues{};
    };
    auto negative = events, infinite = events, nan = events, dry = events, missing_film = events, mixed = events;
    negative.birth_equilibrium_mol_per_m3 = -1.;
    infinite.birth_equilibrium_mol_per_m3 = inf;
    nan.birth_equilibrium_mol_per_m3 = std::numeric_limits<double>::quiet_NaN();
    dry.film->liquid_volume_m3 = 0.;
    missing_film.film.reset();
    mixed.birth_atoms.push_back({1., 4., EqmomPhaseExchange::BulkGas});
    for (const auto& invalid : {&negative, &infinite, &nan, &dry, &missing_film, &mixed})
    {
        const auto result = advance_eqmom_population(schema, pre.species, pre.population, *invalid);
        EXPECT_EQ(result.status, Status::InvalidInput) << result.diagnostic;
        EXPECT_FALSE(result.endpoint);
        EXPECT_TRUE(result.replay.empty());
    }
}

TEST(EqmomConditionalBirthTest, UnreachableThresholdAndZeroCapacityPreserveTheFilmSolve)
{
    const auto schema = overlapping_family();
    const auto pre = coordinate_atom(schema, 1., 15.625);
    auto events = conditional_film_batch(schema, 1., 64., 65., 0.);
    auto reference = events;
    reference.birth_equilibrium_mol_per_m3.reset();
    reference.birth_atoms.clear();
    const auto original = advance_eqmom_population(schema, pre.species, pre.population, reference);
    ASSERT_TRUE(original.accepted()) << original.diagnostic;
    for (const int scenario : {0, 1, 2})
    {
        SCOPED_TRACE(scenario);
        auto trial = events;
        if (scenario == 1)
            trial.birth_atoms.clear();
        if (scenario == 2)
        {
            // Evaluating this switch would overflow the equilibrium stock.
            trial.birth_equilibrium_mol_per_m3 = std::numeric_limits<double>::max();
            trial.birth_atoms.front().number_per_s = 1.;
        }
        const auto result = advance_eqmom_population(schema, pre.species, pre.population, trial);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        EXPECT_EQ(result.endpoint->moments, original.endpoint->moments);
        EXPECT_EQ(result.endpoint->species.amounts, original.endpoint->species.amounts);
        EXPECT_EQ(result.replay.front()->dissolved_film->grouped_material,
            original.replay.front()->dissolved_film->grouped_material);
        EXPECT_EQ(conditional_film_receipts(result).births.value(), 0.);
    }
    events.lower_outlet.reset();
    EXPECT_EQ(advance_eqmom_population(schema, pre.species, pre.population, events).status, Status::InvalidInput);
}

TEST(EqmomConditionalBirthTest, DisengagedThresholdRetainsUnconditionalBirthAndFilmReceipts)
{
    const auto schema = make_family({0., 3.5, 8.});
    auto pre = dirac(schema, 3.);
    pre.species.set_amount(schema.catalog(), 7, Phase::Dissolved, 3.);
    auto legacy = batch(schema, 1.);
    legacy.lower_outlet = EqmomPhaseExchange::Dissolved;
    legacy.film = EqmomImplicitFilm{7, 2.,
        [](const EqmomSecondaryPoint&, std::uint32_t tag) { return EqmomFilmValues{tag == 0 ? 2. : 0., 1., 1.25}; }};
    legacy.birth_atoms = {{.5, 4., EqmomPhaseExchange::Dissolved}};
    auto disengaged = conditional_film_batch(schema, 1., 2., 2.5, 2.);
    disengaged.birth_equilibrium_mol_per_m3.reset();

    const auto original = advance_eqmom_population(schema, pre.species, pre.population, legacy);
    const auto result = advance_eqmom_population(schema, pre.species, pre.population, disengaged);
    ASSERT_TRUE(original.accepted()) << original.diagnostic;
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    // The unthresholded BE film reaches 2.75 and the full birth debit then
    // leaves .75 mol dissolved. Keep both original exchange receipts.
    check_conditional_film_balance(schema, result, .75, .25, 2., 6.);
    EXPECT_EQ(result.endpoint->moments.moments, original.endpoint->moments.moments);
    const auto& actual = result.replay.front()->allocations;
    const auto& expected = original.replay.front()->allocations;
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i)
    {
        EXPECT_EQ(actual[i].kind, expected[i].kind);
        EXPECT_EQ(actual[i].count, expected[i].count);
        EXPECT_EQ(actual[i].donor_mass_kg, expected[i].donor_mass_kg);
        EXPECT_EQ(actual[i].product_mass_kg, expected[i].product_mass_kg);
        EXPECT_EQ(actual[i].family_mole_change, expected[i].family_mole_change);
    }
}

// Run 29, Step 10, Picard corrector 1, cell 24048. The fixture preserves the
// captured schema and trial states.
struct Run29Cell24048
{
    static constexpr SpeciesId hydrogen = 2;
    static constexpr double birth_rate = 349014634545412.3, birth_mass = 2.2762223161236455e-21;
    static constexpr double bulk_volume = 4.1924145316716176e-07, density = 1512.99499707458;
    static constexpr double temperature = 332.41114231606144, tension = .07104732727661171;
    static constexpr double pressure = 101325., henry = 1e-5, molar_mass = .002;
    // Temperature comes from the recorded liquid mass and volume and the host EOS.
    // The host nucleation radius correlation at these conditions gives this radius.
    static constexpr double birth_radius = 7.092517752597063e-08;
    static constexpr double equilibrium = henry * (pressure + 2 * tension / birth_radius);
    static constexpr double start = .0223, duration = .0001;
    static constexpr double leaf_start = .022324609375, leaf_duration = 2.4414062500810463e-08;
    static constexpr double vacuum_dissolved = 8.823810834894573e-06, leaf_dissolved = 8.82350380632998e-06;

    static EqmomPopulationSchema make_schema()
    {
        const auto catalog = std::make_shared<const SpeciesCatalog>(std::vector<SpeciesDefinition>{
            {1, "solution_water", .018000000000000002, {{"H1", 2.}, {"O16", 1.}}, {Phase::Liquid}},
            {hydrogen, "solution_hydrogen", molar_mass, {{"H1", 2.}},
                {Phase::Dissolved, Phase::Dispersed, Phase::Resolved}},
            {3, "retained_hydrogen_peroxide", .034, {{"H1", 2.}, {"O16", 2.}}, {Phase::Liquid}},
            {103, "retained_N14", .01400132444687866, {{"N14", 1.}}, {Phase::Liquid}},
            {104, "retained_O16", .016001513653575612, {{"O16", 1.}}, {Phase::Liquid}},
            {105, "retained_U235", .2350222317868918, {{"U235", 1.}}, {Phase::Liquid}},
            {106, "retained_U238", .2380225155969372, {{"U238", 1.}}, {Phase::Liquid}}});
        return {catalog, catalog->fingerprint(), "eqmom", PhaseBinding{.identity = "eqmom"}, 2.1411969704311708e-21,
            {{1, 0.}, {hydrogen, 1.}, {3, 0.}, {103, 0.}, {104, 0.}, {105, 0.}, {106, 0.}},
            {{1.8667888253607224e-22, 4.7804686164174462e-18, EqmomKernelKind::Beta, 1, 4, 0, cube},
                {2.0859589031446275e-18, 3.9345219113900975e-16, EqmomKernelKind::Beta, 1, 4, 0, cube},
                {1.9664574287000397e-16, 4.4078864244546934e-14, EqmomKernelKind::Beta, 1, 4, 0, cube},
                {2.1828076039362972e-14, inf, EqmomKernelKind::ShiftedGamma, 2, 4, 0, cube}},
            EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum, EqmomUpperBoundaryPolicy::Unbounded,
            {.inversion = EqmomInversionVersion::StrictCentered, .packing = EqmomPackingVersion::NativeCubicBeta1}};
    }

    static CellSpeciesState stocks(const EqmomPopulationSchema& schema, double dissolved, double dispersed)
    {
        const auto& catalog = schema.catalog();
        CellSpeciesState result(catalog);
        result.amounts = {0.01983830902619179, 0., 8.823810834894573e-06, 0.0015803310461700473, 0.0059616815355052,
            6.766383181714894e-05, 0.0006026212394093908, 0., dissolved, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
            0., 0., 0., 0., 0., 0., 0.};
        result.dispersedPopulations = {{schema.population(), {0., dispersed, 0., 0., 0., 0., 0.}}};
        return result;
    }

    static double liquid_volume(const EqmomPopulationSchema& schema, const CellSpeciesState& species)
    {
        namespace B64 = SimpleFluid::detail::binary64;
        const auto& catalog = schema.catalog();
        B64::Sum liquid_mass;
        for (const auto& definition : catalog.species())
        {
            const auto moles = species.amount(catalog, definition.id, Phase::Liquid) +
                               species.amount(catalog, definition.id, Phase::Dissolved);
            liquid_mass.append(B64::product_terms({moles, definition.molarMass}));
        }
        return liquid_mass.value() / density;
    }

    static EqmomFilmValues film(double kg, std::uint32_t)
    {
        namespace Physics = BubbleGasPhysics;
        constexpr double gas_constant = 8.31446261815324, pi = std::numbers::pi;
        // Winter2022 at the recovered temperature and the host reference viscosity.
        constexpr double diffusivity = 9.993263492202253e-09, viscosity = .0023873834597070028;
        const double moles = kg / molar_mass;
        const double rhs = moles * gas_constant * temperature / (4 * pi / 3);
        const double upper = std::min(std::cbrt(rhs / pressure), std::sqrt(rhs / (2 * tension)));
        const auto radius =
            Physics::solve_bubble_radius(moles, pressure, tension, gas_constant, temperature, .5 * upper, 2 * upper);
        if (!radius.converged)
            throw std::runtime_error("Run 29 cell 24048 capillary radius solve failed.");
        const double r = radius.radius, gas_pressure = pressure + 2 * tension / r;
        const double gas_density = gas_pressure * molar_mass / (gas_constant * temperature);
        const auto slip = Physics::celata2007_bubble_rise_velocity(r, density, gas_density, viscosity, tension, 9.81);
        if (!slip.converged)
            throw std::runtime_error("Run 29 cell 24048 Celata solve failed.");
        const auto transfer = Physics::bubble_mass_transfer(
            BubbleMassTransferMode::FengMichaelidesRigid, diffusivity, r, density, viscosity, slip.velocity);
        return {transfer.coefficient, 4 * pi * r * r, henry * gas_pressure};
    }

    static double dissolved(const EqmomPopulationSchema& schema, const CellSpeciesState& species)
    {
        return species.amount(schema.catalog(), hydrogen, Phase::Dissolved);
    }

    static double dispersed(const EqmomPopulationSchema& schema, const CellSpeciesState& species)
    {
        return species.amount(schema.catalog(), hydrogen, Phase::Dispersed, schema.population());
    }

    static EqmomEventBatch events(const EqmomPopulationSchema& schema, const CellSpeciesState& species, double time,
        double step, bool conditional)
    {
        auto result = batch(schema, step);
        result.step_id = 9;
        result.start_time_s = time;
        result.bulk_volume_m3 = bulk_volume;
        result.lower_outlet = EqmomPhaseExchange::Dissolved;
        const double volume = liquid_volume(schema, species);
        result.film = EqmomImplicitFilm{hydrogen, volume, eqmom_source_detail::FrozenMassFilmLaw(film)};
        if (conditional)
            result.birth_equilibrium_mol_per_m3 = equilibrium;
        if (conditional || dissolved(schema, species) > equilibrium * volume)
            result.birth_kernels.push_back(make_eqmom_beta_birth_for_mean_mass(
                schema, birth_rate, birth_mass, relative_birth, EqmomPhaseExchange::Dissolved));
        return result;
    }
};

TEST(EqmomEndpointQuadratureTest, Run37Step19FractionalBetaFilmPanels)
{
    const auto schema = Run29Cell24048::make_schema();
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 1};
    struct Panel
    {
        unsigned cell;
        EqmomPrimaryComponent donor;
        double lo, hi;
        std::array<double, 5> exact;
    };
    // Independent 80-digit positive hypergeometric series for both
    // complementary tails, using the captured binary64 kernel parameters.
    constexpr std::array panels{Panel{19456, {9.094745643984357, .027673453194766714, 0., .00070281590141175836},
                                    .40862408538922651, .4192920333173763,
                                    {7.882785795133645919e-255, 3.224603437749821133e-255, 1.319086916958477161e-255,
                                        5.395988646579484946e-256, 2.207339610265475512e-256}},
        Panel{19422, {9.0949471852523587, .027673465895498638, 0., .00070281898393644807}, .40862408538921274,
            .4192920333173622,
            {7.903579955577529640e-255, 3.233109700034821011e-255, 1.322566575779037167e-255, 5.410222912442819550e-256,
                2.213162438774254934e-256}},
        Panel{19405, {9.0959399900746085, .027673810844536149, 0., .00070285531603580338}, .40862408538921152,
            .41929203331736087,
            {8.158847374251207321e-255, 3.337531883166676172e-255, 1.365282584379813220e-255, 5.584961603304750736e-256,
                2.284643008763509115e-256}}};
    for (const auto& [cell, donor, lo, hi, exact] : panels)
    {
        SCOPED_TRACE(cell);
        const auto reference = eqmom_restricted_moments(EqmomKernelKind::Beta, donor, lo, hi);
        near_source(reference, exact, 1e-12);
        double peak = 0.;
        for (std::size_t k = 0; k < reference.size(); ++k)
            peak = std::max(peak, std::abs(reference[k] - exact[k]) / exact[k]);
        RecordProperty("cell_" + std::to_string(cell) + "_peak_error", testing::PrintToString(peak));
        for (const auto policy : rule_policies)
        {
            SCOPED_TRACE(static_cast<int>(policy));
            const auto rule =
                eqmom_source_detail::positive_rule(EqmomKernelKind::Beta, donor, lo, hi, coordinate, 0, false, policy);
            ASSERT_FALSE(rule.empty());
            std::array<Sum, 5> raw;
            Sum mass;
            for (const auto& node : rule)
            {
                EXPECT_GT(node.local, lo);
                EXPECT_LT(node.local, hi);
                EXPECT_GT(node.weight, 0.);
                double term = node.weight;
                for (auto& order : raw)
                {
                    order += term;
                    term *= node.local;
                }
                mass += node.weight * node.mass_kg;
            }
            for (std::size_t k = 0; k < raw.size(); ++k)
            {
                SCOPED_TRACE(k);
                near_source(raw[k].value(), exact[k], 1e-12);
                near_source(raw[k].value(), reference[k], 3.2e-11);
            }
            near_source(
                mass.value(), coordinate.segment_mass_kg(reference), 16 * std::numeric_limits<double>::epsilon());
        }
    }
}

TEST(EqmomEndpointQuadratureTest, Run36Step15Cell24600NarrowBetaTail)
{
    namespace Source = eqmom_source_detail;
    const auto schema = Run29Cell24048::make_schema();
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 1};
    constexpr auto beta = EqmomKernelKind::Beta;
    constexpr double lo = .74999829472764024, hi = .74999832137252087;
    constexpr EqmomPrimaryComponent captured{2271056.2302454826, .0079207078973760597, 0., .0018708514748078354};
    // Independent 80-decimal-digit integration of the local binomial
    // series at the midpoint using the binary64 shape parameters.
    constexpr std::array expected{2.245018286301209075e-310, 1.683759916267117518e-310, 1.262817088362673108e-310,
        9.471106796485762486e-311, 7.103314072724758845e-311};
    constexpr std::array large_expected{9.885348748315848271e-297, 7.413994835720632132e-297, 5.560483582681582868e-297,
        4.170353278950743172e-297, 3.127757903183642692e-297};
    auto large = captured;
    large.weight = 1e20;
    const auto small = eqmom_restricted_moments(beta, captured, lo, hi);
    const auto raised = eqmom_restricted_moments(beta, large, lo, hi);
    for (std::size_t k = 0; k < small.size(); ++k)
    {
        SCOPED_TRACE(k);
        ASSERT_EQ(std::fpclassify(small[k]), FP_SUBNORMAL);
        ASSERT_TRUE(std::isnormal(raised[k]));
        EXPECT_LE(std::abs(small[k] - expected[k]), std::numeric_limits<double>::denorm_min());
        near_source(raised[k], large_expected[k], 16 * std::numeric_limits<double>::epsilon());
    }

    auto enormous = large;
    enormous.weight = std::scalbn(large.weight, 900);
    const auto scaled = eqmom_restricted_moments(beta, enormous, lo, hi);
    for (std::size_t k = 0; k < raised.size(); ++k)
        EXPECT_EQ(scaled[k], std::scalbn(raised[k], 900));

    // All five enclosing probabilities meet the existing tail bound.
    // Only the captured subnormal count qualifies for pre-rule omission.
    EXPECT_TRUE(Source::negligible_subnormal_count(beta, captured, lo, hi));
    EXPECT_FALSE(Source::negligible_subnormal_count(beta, large, lo, hi));
    for (const auto policy : rule_policies)
    {
        EXPECT_TRUE(Source::positive_rule(beta, captured, lo, hi, coordinate, 0, false, policy).empty());
        ASSERT_NO_FATAL_FAILURE(check_endpoint_panel(schema, 1, large, lo, hi, 0, false, 0x1p512, policy));
    }
    Source::PositiveRuleCache cache{lo, hi, {}};
    EXPECT_TRUE(Source::cached_positive_rule(beta, captured, lo, hi, coordinate, cache).empty());
    EXPECT_TRUE(cache.panels.empty());
    const auto fresh = Source::cached_positive_rule(beta, large, lo, hi, coordinate, cache);
    ASSERT_FALSE(fresh.empty());
    const auto reused = Source::cached_positive_rule(beta, large, lo, hi, coordinate, cache);
    EXPECT_TRUE(std::ranges::equal(fresh, reused, [](const auto& a, const auto& b)
        { return a.local == b.local && a.weight == b.weight && a.mass_kg == b.mass_kg; }));
    Source::PanelStatistics stats;
    EXPECT_TRUE(Source::routed_positive_rule({beta, captured, lo, hi, 0, false, false}, coordinate, &stats).empty());
    EXPECT_FALSE(Source::routed_positive_rule({beta, large, lo, hi, 0, false, false}, coordinate, &stats).empty());
    EXPECT_GE(stats.narrow_targets, 2u);
}

TEST(EqmomEndpointQuadratureTest, NarrowBetaLiftRecoversNormalFirstMomentBeyondUnitRange)
{
    // The uniform panel's first moment is below the unit lattice even
    // with a 512-bit lift. The parent makes it normal in extensive units.
    constexpr EqmomPrimaryComponent uniform{0x1p950, .5, 0., .5};
    constexpr double lo = 0x1p-920, hi = lo + 0x1p-930;
    const auto raw = eqmom_restricted_moments(EqmomKernelKind::Beta, uniform, lo, hi);
    const double count = (hi - lo) * uniform.weight;
    near_source(raw[0], count, 16 * std::numeric_limits<double>::epsilon());
    ASSERT_TRUE(std::isnormal(raw[1]));
    near_source(raw[1], count * std::midpoint(lo, hi), 16 * std::numeric_limits<double>::epsilon());
    for (std::size_t k = 2; k < raw.size(); ++k)
        EXPECT_EQ(raw[k], 0.);
}

TEST(EqmomEndpointQuadratureTest, NarrowGammaLiftsBeforeApplyingThePanelLength)
{
    // The exponential density is normal while the interval probability is
    // subnormal. Its analytic integral is available without CDF subtraction.
    constexpr double start = 700., h = 0x1p-30, scale = 0x1p-7;
    constexpr EqmomPrimaryComponent exponential{0x1p100, scale, 0., scale};
    const double expected = std::scalbn(std::exp(-start), 100) * -std::expm1(-h);
    const auto raw =
        eqmom_restricted_moments(EqmomKernelKind::ShiftedGamma, exponential, start * scale, (start + h) * scale);
    EXPECT_EQ(std::fpclassify(expected / exponential.weight), FP_SUBNORMAL);
    near_source(raw[0], expected, 1e-12);
}

TEST(EqmomOverlapTest, RequiresNormalFourthOrderAtGammaJoin)
{
    namespace E = eqmom_source_detail;
    const auto schema = overlapping_family();
    const E::EqmomOverlap overlap(schema);
    constexpr double n = 0x1p-990;
    // The Gamma scale is one. The Hermite fraction is x^2(3-2x) on this unit band.
    for (double x : {0x1p-15, 0x1p-14, 0x1p-6, 0x1p-5})
    {
        const double after = physical_cube(3. + x);
        const double transfer = n * x * x * (3 - 2 * x);
        ASSERT_TRUE(std::isnormal(transfer));
        ASSERT_GT(transfer * x * x * x, 0.);
        const double fourth = transfer * x * x * x * x;
        ASSERT_EQ(std::fpclassify(fourth), x == 0x1p-15 ? FP_ZERO : x == 0x1p-5 ? FP_NORMAL : FP_SUBNORMAL);
        if (x == 0x1p-6)
            ASSERT_TRUE(std::isnormal(transfer * x * x * x));
        // Eight nodes with x=2^-6 make a normal fourth order in aggregate.
        for (int nodes : {1, 8})
        {
            E::FilmTransfer total;
            for (int q = 0; q < nodes; ++q)
                total.add(schema, overlap, 0, 8., after, n);
            const bool retained = !(x == 0x1p-5 || (x == 0x1p-6 && nodes == 8));
            EXPECT_EQ(total.retain(), retained);
            E::EqmomOverlap routed(schema);
            routed.retention.resize(schema.segments().size());
            routed.retention[0].forward = total.retain();
            for (int shift : {0, 990})
            {
                std::array<Rational, 2> counts{};
                for (int q = 0; q < nodes; ++q)
                    routed.route(0, 8., after, std::scalbn(n, shift))
                        .for_each([&](std::size_t r, double w) { counts[r] += Rational(w); });
                EXPECT_EQ(counts[0] + counts[1], Rational(nodes) * std::scalbn(n, shift));
                near_source(counts[1].convert_to<double>(), retained ? 0. : std::scalbn(nodes * transfer, shift),
                    source_roundoff);
            }
        }
    }
}

TEST(EqmomOverlapTest, NormalCountBoundaryAppliesOnlyInsideDonorSupport)
{
    namespace E = eqmom_source_detail;
    const auto specs = cubic_segments();
    const auto schema = overlap_family(make_eqmom_overlapping_segments(specs.front(), specs.back()), 0x1p-6);
    const E::EqmomOverlap overlap(schema);
    // At the band midpoint exactly half transfers. The Gamma coordinate is
    // two, so only the count can be subnormal at this boundary.
    constexpr double minimum = std::numeric_limits<double>::min();
    for (double count : {std::nextafter(minimum, 0.), minimum})
        for (double after : {physical_cube(3.5), 64., 125.})
        {
            const bool inside = after < 64.;
            const double n = inside ? 2 * count : count;
            EXPECT_EQ(exact_overlap_weight(overlap.route(0, 8., after, n).weights[inside ? 1 : 0]), Rational(count));
            for (int nodes : {1, 2})
            {
                E::FilmTransfer total;
                for (int q = 0; q < nodes; ++q)
                    total.add(schema, overlap, 0, 8., after, n);
                const bool retained = inside && nodes == 1 && count < minimum;
                EXPECT_EQ(total.retain(), retained);
                E::EqmomOverlap routed(schema);
                routed.retention.resize(schema.segments().size());
                routed.retention[0].forward = total.retain();
                for (int shift : {0, 1021})
                {
                    std::array<Rational, 2> counts{};
                    for (int q = 0; q < nodes; ++q)
                        routed.route(0, 8., after, std::scalbn(n, shift))
                            .for_each([&](std::size_t r, double w) { counts[r] += Rational(w); });
                    EXPECT_EQ(counts[0] + counts[1], Rational(nodes) * std::scalbn(n, shift));
                    EXPECT_EQ(counts[1], retained ? Rational(0) : Rational(nodes) * std::scalbn(count, shift));
                }
            }
        }
}

TEST(EqmomOverlapTest, NormalDonorTransferIncludesUnderflowingCorrection)
{
    namespace E = eqmom_source_detail;
    const auto schema = overlapping_family();
    const E::EqmomOverlap overlap(schema);
    constexpr double n = 0x1.0000000000009p-1019, after = physical_cube(3.75);
    // In denorm_min units, N = 2^55 + 72. At x=.75 the staying 5/32 rounds
    // to 5*2^50 + 11. The 27/32 transfer has a one-quantum correction whose
    // fourth order rounds to zero, while the leading packet is representable.
    const auto route = overlap.route(0, 8., after, n);
    const Rational q(std::numeric_limits<double>::denorm_min());
    const Rational staying(5 * (1LL << 50) + 11);
    EXPECT_EQ(exact_overlap_weight(route.weights[0]) / q, staying);
    E::FilmTransfer total;
    total.add(schema, overlap, 0, 8., after, n);
    ASSERT_FALSE(total.retain());
    E::EqmomOverlap routed(schema);
    routed.retention.resize(schema.segments().size());
    routed.retention[0].forward = total.retain();
    for (int shift : {0, 1019})
    {
        std::array<Rational, 2> counts{};
        routed.route(0, 8., after, std::scalbn(n, shift))
            .for_each([&](std::size_t r, double w) { counts[r] += Rational(w); });
        EXPECT_EQ(counts[0] + counts[1], Rational(std::scalbn(n, shift)));
        EXPECT_EQ(counts[0] / Rational(std::scalbn(std::numeric_limits<double>::denorm_min(), shift)), staying);
    }
}

TEST(EqmomEndpointQuadratureTest, SubnormalTailRequiresTwoResolvedPhysicalMasses)
{
    const auto schema = overlap_family(cubic_segments());
    const eqmom_coordinate_detail::EqmomSegmentCoordinate gamma{schema, 1};
    constexpr EqmomPrimaryComponent exponential{0x1p-772, 0x1p200, 0., 0x1p200};
    constexpr auto kind = EqmomKernelKind::ShiftedGamma;
    constexpr double hi = 0x1p-52;
    // The only possible mass above the lower cut is its immediate successor.
    ASSERT_EQ(gamma.local_to_physical_mass_kg(hi), std::nextafter(64., inf));
    ASSERT_EQ(std::fpclassify(eqmom_restricted_moments(kind, exponential, 0., hi)[0]), FP_SUBNORMAL);
    ASSERT_TRUE(eqmom_source_detail::negligible_subnormal_count(kind, exponential, 0., hi));
    EXPECT_THROW((void) eqmom_source_detail::positive_rule(kind, exponential, 0., hi, gamma), std::invalid_argument);
}

// The second Beta spans a very wide range in cube-root kg. A finite
// displacement through the band [27,64) lands very close to its local zero.
EqmomPopulationSchema wide_overlap_receiver()
{
    const auto base = make_family({1., 64.});
    return {std::make_shared<const SpeciesCatalog>(base.catalog()), base.catalog_fingerprint(), "bubbles",
        PhaseBinding{}, 1., {{7, 1.}},
        {{1., 64., EqmomKernelKind::Beta, 1, 4, 0, cube}, {27., 0x1p135, EqmomKernelKind::Beta, 1, 4, 0, cube}},
        EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum, EqmomUpperBoundaryPolicy::FiniteOutletRequired,
        {.inversion = EqmomInversionVersion::StrictCentered, .packing = EqmomPackingVersion::NativeCubicBeta1}};
}

TEST(EqmomOverlapTest, NormalPanelRetainsUnderflowingCurvatureInDonor)
{
    namespace E = eqmom_source_detail;
    const auto schema = wide_overlap_receiver();
    constexpr double n = 0x1p-970;
    // Uniform x in [0,1], m=(1+3x)^3. E[m]=85/4 and Z/N=(E[x^2]+E[x^3])/2.
    const auto pre = initial(schema, n, 21.25 * n, {{n, n / 2, n * (7. / 24), 0., 0., 0.}});
    auto events = batch(schema, 1.);
    // The dissolved stock stays at 64 to binary64 precision. Map m to 32+m/4.
    events.film = EqmomImplicitFilm{7, 1., [](const EqmomSecondaryPoint& point, std::uint32_t)
        { return EqmomFilmValues{1., 1., 32. + .75 * point.physical_mass_kg}; }};
    E::NativeMaterialSteps ledger;
    const auto result =
        E::advance_once(schema, pre.species, pre.population, events, {}, nullptr, false, nullptr, &ledger);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    const auto& endpoint = *result.endpoint;
    EXPECT_EQ(endpoint.population.number, n);
    EXPECT_EQ(mass(schema, endpoint), 37.3125 * n);
    EXPECT_EQ(endpoint.moments.segment(schema, 0)[0], n);
    for (double slot : endpoint.moments.segment(schema, 1))
        EXPECT_EQ(slot, 0.);
    ASSERT_TRUE(invert_eqmom_moments(schema, endpoint.moments).valid());
    EXPECT_EQ(eqmom_unpack_moments(schema, n, std::array{mass(schema, endpoint)}, endpoint.population.shape),
        endpoint.moments);
    ASSERT_EQ(result.crossings.size(), 1u);
    const auto& join = result.crossings.front();
    EXPECT_EQ(join.forward_count, 0.);
    EXPECT_EQ(join.backward_count, 0.);
    EXPECT_EQ(join.left_incidence.front(), 0.);
    EXPECT_EQ(join.right_incidence.front(), 0.);
    ASSERT_EQ(result.replay.size(), 1u);
    const auto& replay = *result.replay.front();
    EXPECT_EQ(replay.successor_moments, endpoint.moments);
    const E::EqmomOverlap overlap(schema);
    E::EqmomOverlap routed(schema);
    ASSERT_TRUE(replay.dissolved_film);
    routed.retention = replay.dissolved_film->retention;
    ASSERT_EQ(routed.retention.size(), schema.segments().size());
    EXPECT_TRUE(routed.retention[0].forward);
    const eqmom_coordinate_detail::EqmomSegmentCoordinate receiver{schema, 1};
    Rational count, kg;
    std::size_t normal_transfers = 0;
    for (const auto& a : replay.allocations)
    {
        if (a.kind == EqmomAllocationKind::Film)
        {
            count += Rational(a.count);
            kg += Rational(a.count) * a.product_mass_kg;
            const double y = receiver.physical_mass_kg_to_local(a.product_mass_kg);
            ASSERT_GT(y, 0.);
            const auto route = overlap.route(0, a.donor_mass_kg, a.product_mass_kg, a.count);
            route.for_each(
                [&](std::size_t r, double w)
                {
                    if (r == 1 && std::isnormal(w))
                    {
                        ++normal_transfers;
                        const auto packet = receiver.native_packet(y, w);
                        EXPECT_GT(packet[1], 0.);
                        EXPECT_EQ(packet[2], 0.);
                        EXPECT_GT(receiver.native_packet(y, std::scalbn(w, 970))[2], 0.);
                    }
                });
            // The lifted comparison must use the published donor label too.
            Rational lifted;
            routed.route(0, a.donor_mass_kg, a.product_mass_kg, std::scalbn(a.count, 970))
                .for_each(
                    [&](std::size_t r, double w)
                    {
                        EXPECT_EQ(r, 0u);
                        lifted += Rational(w);
                    });
            EXPECT_EQ(lifted, Rational(std::scalbn(a.count, 970)));
        }
        else
        {
            ASSERT_EQ(a.kind, EqmomAllocationKind::FilmDestination);
            EXPECT_EQ(a.second_donor_segment, 0u);
            count -= Rational(a.count);
            kg -= Rational(a.count) * a.product_mass_kg;
        }
    }
    EXPECT_GT(normal_transfers, 0u);
    EXPECT_EQ(count, Rational(0));
    EXPECT_EQ(kg, Rational(0));
    ASSERT_EQ(ledger.size(), 1u);
    const auto& gas = ledger.front().family.at(0).change;
    const auto& liquid = ledger.front().dissolved.at(0).change;
    check_material_balance(exact_change(gas), exact_change(liquid));
    E::BoussinesqSourceReceipts receipts;
    const auto compact = E::advance_once(schema, pre.species, pre.population, events, {}, nullptr, false, &receipts);
    check_compact_receipts(schema, result, compact, receipts);
}

TEST(EqmomOverlapTest, RejectsUnderflowingCurvatureBeyondDonorSupport)
{
    const auto schema = wide_overlap_receiver();
    constexpr double n = 0x1p-970, before = 8., after = 125.;
    const eqmom_coordinate_detail::EqmomSegmentCoordinate receiver{schema, 1};
    const auto packet = receiver.native_packet(receiver.physical_mass_kg_to_local(after), n);
    ASSERT_GT(packet[1], 0.);
    ASSERT_EQ(packet[2], 0.);
    ASSERT_GT(after, schema.segments()[0].upper_mass_kg);
    const auto pre = initial(schema, n, before * n, {{n, n / 3, n * (2. / 27), 0., 0., 0.}});
    auto events = batch(schema, 1.);
    events.film = EqmomImplicitFilm{
        7, 1., [](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{after - before, 1., 63.}; }};
    const auto result = advance_eqmom_population(schema, pre.species, pre.population, events);
    EXPECT_EQ(result.status, Status::UnrepresentableEndpoint) << result.diagnostic;
    EXPECT_FALSE(result.endpoint);
    EXPECT_TRUE(result.replay.empty());
}

TEST(EqmomOverlapTest, Run30Cell24528OmitsParentAndChildBeforeQuadrature)
{
    using namespace eqmom_source_detail;
    constexpr auto beta = EqmomKernelKind::Beta;
    constexpr EqmomPrimaryComponent donor{
        2.5078728586617087e-05, .007268241724773248, 2.310840633097369e-18, .001923831036869784};
    const auto schema = Run29Cell24048::make_schema();
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 1};
    constexpr double lo = .7499999999999997;
    // Final partitions in the direct observer, sequences 39, 41 and 42.
    for (double end : {.9999972237339259, .9999986118554807, .9999993059248697})
        for (double hi : {end, std::midpoint(lo, end)})
        {
            SCOPED_TRACE(hi);
            const auto tail = eqmom_restricted_moments(beta, donor, lo, hi);
            ASSERT_EQ(std::fpclassify(tail[0]), FP_SUBNORMAL);
            ASSERT_TRUE(negligible_subnormal_count(beta, donor, lo, hi));
            const auto parent = eqmom_restricted_moments(beta, donor, 0., 1.);
            for (std::size_t k = 0; k < tail.size(); ++k)
                EXPECT_EQ(parent[k] + tail[k], parent[k]);
            for (const auto policy : rule_policies)
            {
                EXPECT_TRUE(positive_rule(beta, donor, lo, hi, coordinate, 0, false, policy).empty());
                PositiveRuleCache cache{lo, hi, {}};
                EXPECT_TRUE(cached_positive_rule(beta, donor, lo, hi, coordinate, cache, policy).empty());
                EXPECT_TRUE(cache.panels.empty());
            }
        }
}

CellSpeciesState cell24528_stocks(const EqmomPopulationSchema& schema, double dissolved, double dispersed)
{
    CellSpeciesState stocks(schema.catalog());
    stocks.dispersedPopulations = {{schema.population(), {0., dispersed, 0., 0., 0., 0., 0.}}};
    stocks.amounts = {.019811631921380794, 0., 8.865979632475665e-06, .001578214533912286, .0059536971501592635,
        6.757321072241368e-05, .0006018141583594502, 0., dissolved, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
        0., 0., 0., 0., 0., 0.};
    return stocks;
}

EqmomEventBatch cell24528_film(
    const EqmomPopulationSchema& schema, std::uint64_t seq, double time, double dt, double liquid_volume)
{
    using Cell = Run29Cell24048;
    namespace E = eqmom_source_detail;
    auto events = batch(schema, dt);
    events.step_id = 9;
    events.substep_id = seq;
    events.start_time_s = time;
    events.bulk_volume_m3 = 4.192414393164028e-07;
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    // Reconstruct the host EOS and Winter diffusivity from the captured liquid inventory and volume.
    events.film = EqmomImplicitFilm{Cell::hydrogen, liquid_volume,
        E::FrozenMassFilmLaw(
            annular_step12_film, 332.61979423428454, .07102147618627275, 1512.8651858152064, 1.0029918500449108e-08)};
    events.birth_equilibrium_mol_per_m3 = 21.027279369037796;
    // The recorded branch has zero duty. Supply a positive maximum to exercise the threshold probe.
    events.birth_kernels.push_back(make_eqmom_beta_birth_for_mean_mass(
        schema, Cell::birth_rate, 2.2770621668613986e-21, relative_birth, EqmomPhaseExchange::Dissolved));
    return events;
}

void compare_routed_film(const EqmomPopulationAdvance& actual, const EqmomPopulationAdvance& expected)
{
    constexpr double tolerance = EqmomSourceControls{}.integration_relative_tolerance;
    ASSERT_TRUE(actual.accepted()) << actual.diagnostic;
    ASSERT_TRUE(expected.accepted()) << expected.diagnostic;
    near_source(actual.endpoint->moments.moments, expected.endpoint->moments.moments, tolerance);
    near_source(actual.endpoint->species.amounts, expected.endpoint->species.amounts, tolerance);
    near_source(actual.endpoint->species.dispersedPopulations.front().amounts,
        expected.endpoint->species.dispersedPopulations.front().amounts, tolerance);
    ASSERT_EQ(actual.crossings.size(), expected.crossings.size());
    for (std::size_t i = 0; i < actual.crossings.size(); ++i)
    {
        SCOPED_TRACE(i);
        const auto& a = actual.crossings[i];
        const auto& b = expected.crossings[i];
        near_source(a.forward_count, b.forward_count, tolerance);
        near_source(a.backward_count, b.backward_count, tolerance);
        near_source(a.left_incidence, b.left_incidence, tolerance);
        near_source(a.right_incidence, b.right_incidence, tolerance);
    }
    ASSERT_EQ(actual.replay.size(), expected.replay.size());
    for (std::size_t i = 0; i < actual.replay.size(); ++i)
    {
        SCOPED_TRACE(i);
        const auto& a = *actual.replay[i];
        const auto& b = *expected.replay[i];
        EXPECT_EQ(a.start_time_s, b.start_time_s);
        EXPECT_EQ(a.duration_s, b.duration_s);
        ASSERT_TRUE(a.dissolved_film);
        ASSERT_TRUE(b.dissolved_film);
        const auto& film = *a.dissolved_film;
        const auto& baseline = *b.dissolved_film;
        const auto lower_count = [](const auto& step)
        {
            Sum count;
            for (const auto& packet : step.allocations)
                if (packet.kind == EqmomAllocationKind::LowerOutlet)
                    count += packet.count;
            return count.value();
        };
        near_source(lower_count(a), lower_count(b), tolerance);
        EXPECT_EQ(film.exhausted_original_stock, baseline.exhausted_original_stock);
        EXPECT_EQ(film.includes_lower_outlet, baseline.includes_lower_outlet);
        ASSERT_EQ(film.retention.size(), baseline.retention.size());
        for (std::size_t r = 0; r < film.retention.size(); ++r)
        {
            EXPECT_EQ(film.retention[r].forward, baseline.retention[r].forward);
            EXPECT_EQ(film.retention[r].backward, baseline.retention[r].backward);
        }
        ASSERT_EQ(film.grouped_material.has_value(), baseline.grouped_material.has_value());
        if (film.grouped_material)
            for (std::size_t group = 0; group < film.grouped_material->size(); ++group)
                near_source(film.grouped_material->at(group).family_moles,
                    baseline.grouped_material->at(group).family_moles, tolerance);
        near_source(a.successor_moments.moments, b.successor_moments.moments, tolerance);
    }
}

TEST(EqmomOverlapTest, Run23TraceTransferScalesSurviveBothRoutedPolicies)
{
    namespace E = eqmom_source_detail;
    const auto schema = eqmom_test::run22_schema();
    eqmom_test::NativeOverlapInput input(schema);
    constexpr double count = 1e10, dissolved = 1e-5, mean = .045, width = .0022053;
    const EqmomPrimaryComponent donor{count, mean, 0., width};
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 0};
    const auto raw = eqmom_restricted_moments(EqmomKernelKind::Beta, donor, 0., 1.);
    const auto native = coordinate.project_raw_moments(raw);
    const auto block = input.moments.segment(schema, 0);
    std::copy_n(native.begin(), block.size(), block.begin());
    input.pack(dissolved);
    // Only the historical transfer scales are available. Reuse the saturating
    // manufactured law from NativeTraceFirstOccupationPublishesBothRefinedReceipts.
    const auto stages = [&](const CellSpeciesState&, double start, double duration)
    {
        auto events = batch(schema, duration);
        events.start_time_s = start;
        events.film = EqmomImplicitFilm{7, 1., [](const EqmomSecondaryPoint& point, std::uint32_t)
            {
                constexpr double rate = .045 / (dissolved * eqmom_test::hydrogen_kg_per_mol);
                const double kg = point.physical_mass_kg;
                return EqmomFilmValues{rate * kg / (1 + kg / 5e-20), 1., 0.};
            }};
        return events;
    };
    const EqmomSubstepControls controls{.relative_tolerance = .02, .absolute_moment_tolerance = 0., .max_halvings = 0};
    const auto events = stages(input.species, 0., 1.);
    std::array<EqmomPopulationAdvance, rule_policies.size()> results;
    for (std::size_t i = 0; i < rule_policies.size(); ++i)
    {
        const auto policy = rule_policies[i];
        const auto full = E::advance_once(
            schema, input.species, input.population, events, controls.source, nullptr, false, nullptr, nullptr, policy);
        ASSERT_TRUE(full.accepted()) << full.diagnostic;
        auto& result = results[i];
        result = E::advance_substepped(schema, input.species, input.population, events, controls, stages, nullptr,
            nullptr, false, nullptr, nullptr, policy);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        ASSERT_EQ(result.replay.size(), 2u);
        const auto& crossing = result.crossings.at(0);
        near_source(crossing.forward_count, 1.54e-224, .01);
        near_source(crossing.left_incidence.at(0), 3.23e-242, .01);
        near_source(full.crossings.at(0).forward_count / crossing.forward_count, .52, .02);
        EXPECT_GT(result.endpoint->moments.segment(schema, 1)[2], 0.);
    }
    compare_routed_film(results[1], results[0]);
}

TEST(EqmomOverlapTest, Run30Cell24528AcceptsParentFullAndHalfFilmTrials)
{
    using Cell = Run29Cell24048;
    namespace E = eqmom_source_detail;
    const auto schema = Cell::make_schema();
    ASSERT_EQ(schema.fingerprint(), 17337481015724464536ULL);
    // Step 10, corrector 1. Recover the unlogged dispersed H2 from the previous
    // accepted native blocks, including segment 0 curvature 51627218.85581337.
    constexpr double dissolved = 8.735393555424952e-06, dispersed = 1.305860518969393e-07;
    const auto stocks = cell24528_stocks(schema, dissolved, dispersed);
    const EqmomPopulationState state{
        5128483399.342637, {{893282593.4260964, 1.8227826151751395e-07, 0., 0., 0., 0., 2.5078728586617087e-05, 0., 0.,
                                6.599373182547717e-10, 0., 0.},
                               0, 0}};
    const auto before =
        eqmom_unpack_moments(schema, state.number, stocks.dispersedPopulations.front().amounts, state.shape);
    near_source(before.moments[2], 51627218.85581337, source_roundoff);
    const auto donor = invert_eqmom_moments(schema, before).segments[1].components[0];
    EXPECT_EQ(donor.weight, 2.5078728586617087e-05);
    near_source(donor.local_mean, .007268241724773248, source_roundoff);
    near_source(donor.width, .001923831036869784, source_roundoff);
    for (const auto [seq, dt, increment] : {std::tuple{39, 4.8828125001620926e-08, -1.3185012815046722e-10},
             {41, 2.4414062500810463e-08, -6.592576481008997e-11},
             {42, 1.2207031250405231e-08, -3.2963057591544007e-11}})
    {
        SCOPED_TRACE(seq);
        const auto events = cell24528_film(schema, seq, .022337500000000003, dt, 4.18689042010919e-07);
        E::NativeMaterialSteps material;
        const auto result = E::advance_once(schema, stocks, state, events, {}, nullptr, false, nullptr, &material);
        const auto legacy =
            E::advance_once(schema, stocks, state, events, {}, nullptr, false, nullptr, nullptr, RulePolicy::Legacy);
        ASSERT_NO_FATAL_FAILURE(compare_routed_film(result, legacy));
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        ASSERT_EQ(result.replay.size(), 1u);
        const auto& replay = *result.replay.front();
        const auto& endpoint = *result.endpoint;
        EXPECT_EQ(replay.predecessor_moments, before);
        EXPECT_EQ(replay.successor_moments, endpoint.moments);
        EXPECT_EQ(eqmom_unpack_moments(schema, endpoint.population.number,
                      endpoint.species.dispersedPopulations.front().amounts, endpoint.population.shape),
            endpoint.moments);
        ASSERT_TRUE(invert_eqmom_moments(schema, endpoint.moments).valid());
        ASSERT_EQ(result.crossings.size(), 3u);
        EXPECT_GT(result.crossings[0].forward_count, 0.);
        EXPECT_GT(result.crossings[0].left_incidence.front(), 0.);
        for (std::size_t i : {1u, 2u})
        {
            const auto& join = result.crossings[i];
            EXPECT_EQ(join.forward_count, 0.);
            EXPECT_EQ(join.backward_count, 0.);
            EXPECT_EQ(join.left_incidence.front(), 0.);
            EXPECT_EQ(join.right_incidence.front(), 0.);
            for (double slot : endpoint.moments.segment(schema, i + 1))
                EXPECT_EQ(slot, 0.);
        }
        Sum exits, forward;
        Rational count_balance, kg_balance;
        for (const auto& a : replay.allocations)
        {
            EXPECT_NE(a.kind, EqmomAllocationKind::Birth);
            if (a.kind == EqmomAllocationKind::Film)
            {
                count_balance += Rational(a.count);
                kg_balance += Rational(a.count) * a.product_mass_kg;
            }
            if (a.kind == EqmomAllocationKind::LowerOutlet)
            {
                exits += a.count;
                count_balance -= Rational(a.count);
                kg_balance -= Rational(a.count) * a.donor_mass_kg;
            }
            if (a.kind == EqmomAllocationKind::FilmDestination)
            {
                count_balance -= Rational(a.count);
                kg_balance -= Rational(a.count) * a.product_mass_kg;
                ASSERT_TRUE(a.second_donor_segment);
                EXPECT_LT(*a.second_donor_segment, 2u);
                if (a.donor_segment == 0 && a.second_donor_segment == 1)
                    forward += a.count;
            }
        }
        EXPECT_EQ(count_balance, Rational(0));
        EXPECT_EQ(kg_balance, Rational(0));
        EXPECT_EQ(result.crossings[0].forward_count, forward.value());
        EXPECT_EQ(endpoint.population.number, state.number - exits.value());
        ASSERT_EQ(material.size(), 1u);
        const auto h = schema.catalog().index(Cell::hydrogen);
        const Rational gas = exact_change(material.front().family.at(h).change);
        const Rational liquid = exact_change(material.front().dissolved.at(h).change);
        check_material_balance(gas, liquid);
        near_source(liquid.convert_to<double>(), increment, source_roundoff);
        EXPECT_EQ(Cell::dispersed(schema, endpoint.species), (Rational(dispersed) + gas).convert_to<double>());
        EXPECT_EQ(Cell::dissolved(schema, endpoint.species), (Rational(dissolved) + liquid).convert_to<double>());
        E::BoussinesqSourceReceipts receipts;
        const auto compact = E::advance_once(schema, stocks, state, events, {}, nullptr, false, &receipts);
        check_compact_receipts(schema, result, compact, receipts);
    }
}

TEST(EqmomOverlapTest, Run31Cell24528RetainsSubnormalReceiverPacketsAtPostFilmMass)
{
    using Cell = Run29Cell24048;
    namespace E = eqmom_source_detail;
    const auto schema = Cell::make_schema();
    // Step 10, corrector 1, node 6144, first half. Recover dispersed H2 from
    // the preceding native blocks (segment 0 curvature 66339708.62593639).
    constexpr double dissolved = 8.699497701283165e-06, dispersed = 1.6648190603872558e-07;
    const auto stocks = cell24528_stocks(schema, dissolved, dispersed);
    const EqmomPopulationState state{
        5128160747.383295, {{999667457.1996169, 3.492999263451134e-07, 0., 0., 0., 0., 4.073111394183456e-05, 0., 0.,
                                1.448669492222304e-09, 0., 0.},
                               0, 0}};
    const auto events = cell24528_film(schema, 57, .022350000000000002, 1.2207031250405231e-08, 4.186889945567844e-07);
    E::NativeMaterialSteps material;
    // The captured number and weights of receiver packets describe the legacy nodes.
    const auto result =
        E::advance_once(schema, stocks, state, events, {}, nullptr, false, nullptr, &material, RulePolicy::Legacy);
    const auto adapted =
        E::advance_once(schema, stocks, state, events, {}, nullptr, false, nullptr, nullptr, RulePolicy::KernelAdapted);
    ASSERT_NO_FATAL_FAILURE(compare_routed_film(adapted, result));
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    ASSERT_EQ(result.replay.size(), 1u);
    const auto& replay = *result.replay.front();
    near_source(replay.predecessor_moments.moments[2], 66339708.62593639, source_roundoff);
    EXPECT_EQ(replay.successor_moments, result.endpoint->moments);
    for (double slot : result.endpoint->moments.segment(schema, 2))
        EXPECT_EQ(slot, 0.);
    ASSERT_EQ(result.crossings.size(), 3u);
    const auto& join = result.crossings[1];
    EXPECT_EQ(join.forward_count, 0.);
    EXPECT_EQ(join.backward_count, 0.);
    EXPECT_EQ(join.left_incidence.front(), 0.);
    EXPECT_EQ(join.right_incidence.front(), 0.);

    const E::EqmomOverlap overlap(schema);
    E::EqmomOverlap routed(schema);
    ASSERT_TRUE(replay.dissolved_film);
    routed.retention = replay.dissolved_film->retention;
    ASSERT_EQ(routed.retention.size(), schema.segments().size());
    EXPECT_TRUE(routed.retention[1].forward);
    const eqmom_coordinate_detail::EqmomSegmentCoordinate receiver{schema, 2};
    std::array<double, 3> raw{};
    std::size_t retained = 0;
    Rational count, kg;
    Sum forward;
    for (const auto& a : replay.allocations)
    {
        if (a.kind == EqmomAllocationKind::FilmDestination)
        {
            count -= Rational(a.count);
            kg -= Rational(a.count) * a.product_mass_kg;
            ASSERT_TRUE(a.second_donor_segment);
            EXPECT_LT(*a.second_donor_segment, 2u);
            if (a.donor_segment == 1 && a.product_mass_kg > schema.segments()[2].lower_mass_kg)
                EXPECT_EQ(a.second_donor_segment, 1u);
            if (a.donor_segment == 0 && a.second_donor_segment == 1)
                forward += a.count;
        }
        else if (a.kind == EqmomAllocationKind::LowerOutlet)
        {
            count -= Rational(a.count);
            kg -= Rational(a.count) * a.donor_mass_kg;
        }
        else
        {
            ASSERT_EQ(a.kind, EqmomAllocationKind::Film);
            count += Rational(a.count);
            kg += Rational(a.count) * a.product_mass_kg;
            if (a.donor_segment != 1 || a.product_mass_kg <= schema.segments()[2].lower_mass_kg)
                continue;
            ASSERT_LT(a.product_mass_kg, schema.segments()[1].upper_mass_kg);
            const auto route = overlap.route(1, a.donor_mass_kg, a.product_mass_kg, a.count);
            const double y = receiver.physical_mass_kg_to_local(a.product_mass_kg);
            route.for_each(
                [&](std::size_t r, double w)
                {
                    if (r != 2)
                        return;
                    const auto packet = receiver.native_packet(y, w);
                    if (packet[2] > 0.)
                    {
                        ++retained;
                        EXPECT_EQ(std::fpclassify(packet[2]), FP_SUBNORMAL);
                        for (std::size_t k = 0; k < raw.size(); ++k)
                            raw[k] += packet[k];
                    }
                });
            // The peak of the two Run 31 rules was 1.3011965351548835e-306.
            for (int shift : {0, -std::ilogb(1.3011965351548835e-306)})
                routed.route(1, a.donor_mass_kg, a.product_mass_kg, std::scalbn(a.count, shift))
                    .for_each(
                        [&](std::size_t r, double w)
                        {
                            EXPECT_EQ(r, 1u);
                            EXPECT_EQ(w, std::scalbn(a.count, shift));
                        });
        }
    }
    EXPECT_EQ(retained, 11u);
    EXPECT_EQ(raw, (std::array{1.5494852718058762e-313, 3.1364255566668179e-317, 3.4831628031807881e-321}));
    // Check the candidate's physically available receiver packets before
    // applying the frozen retention decision. Compare in lifted count units
    // so the Z comparison does not depend on individual subnormal rounding.
    const auto potential = [&](const EqmomSubstepReplayRecord& record)
    {
        std::array<Sum, 3> terms{};
        for (const auto& allocation : record.allocations)
            if (allocation.kind == EqmomAllocationKind::Film && allocation.donor_segment == 1 &&
                allocation.product_mass_kg > schema.segments()[2].lower_mass_kg)
            {
                const auto route = overlap.route(
                    1, allocation.donor_mass_kg, allocation.product_mass_kg, std::scalbn(allocation.count, 1016));
                const double y = receiver.physical_mass_kg_to_local(allocation.product_mass_kg);
                route.for_each(
                    [&](std::size_t segment, double weight)
                    {
                        if (segment != 2)
                            return;
                        const auto packet = receiver.native_packet(y, weight);
                        for (std::size_t k = 0; k < terms.size(); ++k)
                            terms[k] += packet[k];
                    });
            }
        return std::array{terms[0].value(), terms[1].value(), terms[2].value()};
    };
    const auto candidate = potential(*adapted.replay.front());
    ASSERT_GT(candidate[2], 0.);
    near_source(candidate, potential(replay), EqmomSourceControls{}.integration_relative_tolerance);
    EXPECT_EQ(count, Rational(0));
    EXPECT_EQ(kg, Rational(0));
    EXPECT_GT(forward.value(), 0.);
    EXPECT_EQ(result.crossings[0].forward_count, forward.value());
    ASSERT_EQ(material.size(), 1u);
    const auto h = schema.catalog().index(Cell::hydrogen);
    const auto& gas = material.front().family.at(h).change;
    const auto& liquid = material.front().dissolved.at(h).change;
    check_material_balance(exact_change(gas), exact_change(liquid));
    near_source(liquid[0] + liquid[1], -3.8701416942898116e-11, source_roundoff);
}

TEST(EqmomOverlapTest, Run29Cell24048Depth12PassesConditionalBirthComparison)
{
    using Cell = Run29Cell24048;
    namespace E = eqmom_source_detail;
    const auto schema = Cell::make_schema();
    ASSERT_EQ(schema.fingerprint(), 17337481015724464536ULL);

    // Trial 551's endpoint identifies the trial 564 predecessor. Contract its two
    // native Beta1 moment blocks to recover the unlogged named-population stock.
    const EqmomExpandedMoments predecessor{{269274044.8348281, 9173374.767223854, 87630.18573506476,
        1.6405396192560968e-19, 5.196067793115566e-22, 9.383368251515874e-25, 0., 0., 0., 0., 0., 0., 0., 0.}};
    const auto initial = Cell::stocks(schema, Cell::leaf_dissolved, 3.0702856458790347e-10);
    // Trial 564's compact scalars place both omitted slots in the occupied first segment.
    const EqmomPopulationState state{
        predecessor.moments.front(), {{9173374.767223854, 5.196067793115566e-22, 0., 0., 0., 0., 1.6405396192560968e-19,
                                          0., 0., 9.383368251515874e-25, 0., 0.},
                                         0, 0}};
    const auto initial_gas = initial.dispersedPopulations.front().amounts;
    const auto unpacked = eqmom_unpack_moments(schema, state.number, initial_gas, state.shape);
    near_source(unpacked.moments, predecessor.moments, source_roundoff);
    ASSERT_TRUE(invert_eqmom_moments(schema, unpacked).valid());

    // The interval is already at depth 12 in the 100 us source tree.
    const EqmomSubstepControls controls{.relative_tolerance = .02, .absolute_moment_tolerance = 0., .max_halvings = 0};
    const double midpoint = .02232462158203125;
    const auto legacy_stages = [&](const CellSpeciesState& species, double start, double step)
    { return Cell::events(schema, species, start, step, false); };
    auto legacy_batch = legacy_stages(initial, Cell::leaf_start, Cell::leaf_duration);
    legacy_batch.substep_id = 564;
    near_source(legacy_batch.film->liquid_volume_m3, 4.1921473937103245e-07, source_roundoff);
    ASSERT_TRUE(legacy_batch.birth_kernels.empty());
    const auto legacy_full = advance_eqmom_population(schema, initial, state, legacy_batch);
    ASSERT_TRUE(legacy_full.accepted()) << legacy_full.diagnostic;
    const auto legacy_left_batch = legacy_stages(initial, Cell::leaf_start, midpoint - Cell::leaf_start);
    ASSERT_TRUE(legacy_left_batch.birth_kernels.empty());
    const auto legacy_left = advance_eqmom_population(schema, initial, state, legacy_left_batch);
    ASSERT_TRUE(legacy_left.accepted()) << legacy_left.diagnostic;
    const auto& legacy_midpoint = legacy_left.endpoint->species;
    const auto legacy_right_batch = legacy_stages(legacy_midpoint, midpoint, midpoint - Cell::leaf_start);
    near_source(legacy_right_batch.film->liquid_volume_m3, 4.192147393711912e-07, source_roundoff);
    near_source(Cell::dissolved(schema, legacy_midpoint), 8.823503926425836e-06, source_roundoff);
    ASSERT_EQ(legacy_right_batch.birth_kernels.size(), 1u);
    const auto legacy_right =
        advance_eqmom_population(schema, legacy_midpoint, legacy_left.endpoint->population, legacy_right_batch);
    ASSERT_TRUE(legacy_right.accepted()) << legacy_right.diagnostic;

    const double full_m1 = legacy_full.endpoint->moments.moments[1];
    const double halves_m1 = legacy_right.endpoint->moments.moments[1];
    const double legacy_error = std::abs(full_m1 - halves_m1) / std::max(full_m1, halves_m1);
    near_source(full_m1, 9150501.012269635, source_roundoff);
    near_source(halves_m1, 9344193.587521035, source_roundoff);
    near_source(legacy_error, .020728656083289266, source_roundoff);
    EXPECT_GT(legacy_error, controls.relative_tolerance);
    const auto rejected = E::advance_substepped(schema, initial, state, legacy_batch, controls, legacy_stages);
    EXPECT_EQ(rejected.status, Status::StepSizeExhausted) << rejected.diagnostic;
    EXPECT_TRUE(rejected.diagnostic.contains("Segment 0 slot 1")) << rejected.diagnostic;
    EXPECT_EQ(rejected.attempted_steps, 3u);
    EXPECT_FALSE(rejected.endpoint);
    EXPECT_TRUE(rejected.replay.empty());
    RecordProperty("legacy_m1_relative_error", testing::PrintToString(legacy_error));
    const auto rejected_with_legacy_panels = E::advance_substepped(schema, initial, state, legacy_batch, controls,
        legacy_stages, nullptr, nullptr, false, nullptr, nullptr, RulePolicy::Legacy);
    EXPECT_EQ(rejected_with_legacy_panels.status, Status::StepSizeExhausted) << rejected_with_legacy_panels.diagnostic;
    EXPECT_TRUE(rejected_with_legacy_panels.diagnostic.contains("Segment 0 slot 1"));
    EXPECT_FALSE(rejected_with_legacy_panels.endpoint);
    EXPECT_TRUE(rejected_with_legacy_panels.replay.empty());

    const auto conditional_stages = [&](const CellSpeciesState& species, double start, double step)
    { return Cell::events(schema, species, start, step, true); };
    auto conditional = conditional_stages(initial, Cell::leaf_start, Cell::leaf_duration);
    conditional.substep_id = 564;
    near_source(conditional.birth_kernels.front().rate.local_mean, .04546678232075716, source_roundoff);
    near_source(conditional.birth_kernels.front().rate.width, .0004546678232075716, source_roundoff);
    const auto full = advance_eqmom_population(schema, initial, state, conditional);
    ASSERT_TRUE(full.accepted()) << full.diagnostic;
    E::NativeMaterialSteps material;
    std::array dissolved_starts{Cell::leaf_dissolved, Cell::leaf_dissolved};
    std::array dispersed_starts{Cell::dispersed(schema, initial), Cell::dispersed(schema, initial)};
    const auto stages = [&](const CellSpeciesState& species, double start, double step)
    {
        if (start == midpoint)
        {
            dissolved_starts[1] = Cell::dissolved(schema, species);
            dispersed_starts[1] = Cell::dispersed(schema, species);
        }
        return conditional_stages(species, start, step);
    };
    const auto accepted = E::advance_substepped(
        schema, initial, state, conditional, controls, stages, nullptr, nullptr, false, nullptr, &material);
    ASSERT_TRUE(accepted.accepted()) << accepted.diagnostic;
    const auto accepted_with_legacy_panels = E::advance_substepped(schema, initial, state, conditional, controls,
        conditional_stages, nullptr, nullptr, false, nullptr, nullptr, RulePolicy::Legacy);
    ASSERT_NO_FATAL_FAILURE(compare_routed_film(accepted, accepted_with_legacy_panels));
    EXPECT_EQ(accepted.attempted_steps, 3u);
    EXPECT_EQ(accepted.refinements, 0u);
    EXPECT_EQ(accepted.crossing_refinements, 0u);
    ASSERT_EQ(accepted.replay.size(), 2u);
    ASSERT_EQ(material.size(), 2u);
    EXPECT_EQ(accepted.replay.front()->predecessor_moments, unpacked);
    EXPECT_EQ(accepted.replay.front()->successor_moments, accepted.replay.back()->predecessor_moments);
    EXPECT_EQ(accepted.replay.back()->successor_moments, accepted.endpoint->moments);

    // The production comparison checks every active moment and both gross directions.
    for (std::size_t k = 0; k < schema.moment_width(0); ++k)
    {
        SCOPED_TRACE(k);
        const double a = full.endpoint->moments.moments[k], b = accepted.endpoint->moments.moments[k];
        EXPECT_LE(std::abs(a - b), controls.relative_tolerance * std::max(a, b));
        if (k == 1)
            RecordProperty("conditional_m1_relative_error", testing::PrintToString(std::abs(a - b) / std::max(a, b)));
    }
    EXPECT_TRUE(invert_eqmom_moments(schema, accepted.endpoint->moments).valid());
    EXPECT_EQ(eqmom_unpack_moments(schema, accepted.endpoint->population.number,
                  accepted.endpoint->species.dispersedPopulations.front().amounts, accepted.endpoint->population.shape),
        accepted.endpoint->moments);

    const double final_dissolved = Cell::dissolved(schema, accepted.endpoint->species);
    const double final_dispersed = Cell::dispersed(schema, accepted.endpoint->species);
    near_source(final_dissolved + final_dispersed, Cell::leaf_dissolved + dispersed_starts[0], source_roundoff);
    near_source(Cell::dissolved(schema, full.endpoint->species), Cell::equilibrium * conditional.film->liquid_volume_m3,
        64 * std::numeric_limits<double>::epsilon());

    E::BoussinesqSourceReceipts receipts;
    const auto compact = E::advance_substepped(
        schema, initial, state, conditional, controls, conditional_stages, nullptr, nullptr, false, &receipts);
    check_compact_receipts(schema, accepted, compact, receipts);

    const auto species_index = schema.catalog().index(Cell::hydrogen);
    for (std::size_t i = 0; i < material.size(); ++i)
    {
        SCOPED_TRACE(i);
        const auto& replay = *accepted.replay[i];
        ASSERT_TRUE(replay.dissolved_film && replay.dissolved_film->grouped_material);
        const auto& film = *replay.dissolved_film->grouped_material;
        Sum transfers, gross, born;
        for (const auto& entry : film)
        {
            transfers += entry.family_moles;
            gross += std::abs(entry.family_moles);
        }
        for (const auto& allocation : replay.allocations)
            if (allocation.kind == EqmomAllocationKind::Birth)
            {
                const auto birth = allocation.family_mole_change.at(species_index);
                born += birth;
                transfers += birth;
                gross += birth;
            }
        EXPECT_LT(film[1].family_moles + film[2].family_moles, 0.);
        EXPECT_GT(born.value(), 0.);
        EXPECT_LT(born.value(), Cell::birth_rate * replay.duration_s * Cell::birth_mass / Cell::molar_mass);
        const auto gas_change = exact_change(material[i].family.at(species_index).change);
        const auto dissolved_change = exact_change(material[i].dissolved.at(species_index).change);
        check_material_balance(gas_change, dissolved_change);
        EXPECT_LE(std::abs(gas_change.convert_to<double>() - transfers.value()), birth_roundoff * gross.value());
        const double next_gas = i == 0 ? dispersed_starts[1] : final_dispersed;
        const double next_dissolved = i == 0 ? dissolved_starts[1] : final_dissolved;
        EXPECT_EQ(next_gas, (Rational(dispersed_starts[i]) + gas_change).convert_to<double>());
        EXPECT_EQ(next_dissolved, (Rational(dissolved_starts[i]) + dissolved_change).convert_to<double>());
    }
}

TEST(EqmomOverlapTest, Run29Cell24048VacuumIntervalKeepsConditionalTrialsBelowRun29Baseline)
{
    using Cell = Run29Cell24048;
    namespace E = eqmom_source_detail;
    const auto schema = Cell::make_schema();
    ASSERT_EQ(schema.fingerprint(), 17337481015724464536ULL);
    const auto initial = Cell::stocks(schema, Cell::vacuum_dissolved, 0.);
    const EqmomPopulationState vacuum{0., {std::vector<double>(schema.extra_scalar_count()), 0, 0}};
    const EqmomSubstepControls controls{.relative_tolerance = .02, .absolute_moment_tolerance = 0., .max_halvings = 12};
    const auto conditional_stages = [&](const CellSpeciesState& species, double start, double step)
    { return Cell::events(schema, species, start, step, true); };
    const auto conditional = conditional_stages(initial, Cell::start, Cell::duration);
    near_source(conditional.film->liquid_volume_m3, 4.192147397768878e-07, source_roundoff);
    const auto full = advance_eqmom_population(schema, initial, vacuum, conditional);
    ASSERT_TRUE(full.accepted()) << full.diagnostic;
    const auto expected_birth =
        (Rational(Cell::vacuum_dissolved) - Rational(Cell::equilibrium) * Rational(conditional.film->liquid_volume_m3))
            .convert_to<double>();
    near_source(Cell::dispersed(schema, full.endpoint->species), expected_birth, source_roundoff);
    near_source(
        full.endpoint->population.number, expected_birth * Cell::molar_mass / Cell::birth_mass, source_roundoff);

    const auto legacy_stages = [&](const CellSpeciesState& species, double start, double step)
    { return Cell::events(schema, species, start, step, false); };
    const auto legacy_batch = legacy_stages(initial, Cell::start, Cell::duration);
    E::BoussinesqSourceReceipts legacy_receipts;
    const auto legacy = E::advance_substepped(schema, initial, vacuum, legacy_batch, controls, legacy_stages, nullptr,
        nullptr, false, &legacy_receipts, nullptr, RulePolicy::Legacy);
    EXPECT_EQ(legacy.status, Status::StepSizeExhausted) << legacy.diagnostic;
    // With a common donor decision the legacy traversal reaches the original
    // Run 29 moment rejection instead of stopping at the packet-weight cliff.
    constexpr std::size_t run29_trials = 567;
    EXPECT_EQ(legacy.attempted_steps, run29_trials);
    EXPECT_NE(legacy.diagnostic.find("Comparison failed the moment tolerance"), std::string::npos) << legacy.diagnostic;
    EXPECT_NE(legacy.diagnostic.find("Segment 0 slot 1"), std::string::npos) << legacy.diagnostic;
    EXPECT_FALSE(legacy.endpoint);
    EXPECT_EQ(legacy_receipts.substeps, 0u);

    E::BoussinesqSourceReceipts receipts;
    E::SubstepSchedule schedule;
    const auto result = E::advance_substepped(schema, initial, vacuum, conditional, controls, conditional_stages,
        &schedule, nullptr, false, &receipts, nullptr, RulePolicy::Legacy);
    const auto depth = schedule.leaves.empty() ? 0 : std::bit_width(std::ranges::max(schedule.leaves)) - 1;
    RecordProperty("conditional_max_depth", static_cast<int>(depth));
    EXPECT_LT(depth, controls.max_halvings);
    RecordProperty("legacy_trials", static_cast<int>(legacy.attempted_steps));
    RecordProperty("conditional_trials", static_cast<int>(result.attempted_steps));
    RecordProperty("conditional_substeps", static_cast<int>(receipts.substeps));
    // The recorded legacy traversal reached 91 successful comparisons (182 halves)
    // before its last rejection. The enclosing source step published none of them.
    constexpr std::size_t run29_successful_halves = 182;
    RecordProperty("run29_legacy_trials", static_cast<int>(run29_trials));
    RecordProperty("run29_legacy_successful_halves_before_rejection", static_cast<int>(run29_successful_halves));

    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    EXPECT_GT(receipts.substeps, 0u);
    EXPECT_EQ(result.attempted_steps, 69u);
    EXPECT_LT(2 * receipts.substeps, run29_successful_halves);
    EXPECT_LT(2 * result.attempted_steps, run29_trials);
    EXPECT_EQ(receipts.reduced_substeps, 0u);
    EXPECT_TRUE(receipts.dissolved_counterparts);
    EXPECT_TRUE(invert_eqmom_moments(schema, result.endpoint->moments).valid());
    near_source(Cell::dissolved(schema, result.endpoint->species) + Cell::dispersed(schema, result.endpoint->species),
        Cell::vacuum_dissolved, source_roundoff);
    E::BoussinesqSourceReceipts shadow;
    const auto rejected = E::advance_substepped(
        schema, initial, vacuum, legacy_batch, controls, legacy_stages, nullptr, nullptr, false, &shadow);
    EXPECT_EQ(rejected.status, legacy.status) << rejected.diagnostic;
    EXPECT_FALSE(rejected.endpoint);
    EXPECT_EQ(shadow.substeps, 0u);
    EXPECT_TRUE(rejected.diagnostic.contains("Segment 0 slot 1")) << rejected.diagnostic;
    E::SubstepSchedule adapted_schedule;
    const auto adapted = E::advance_substepped(
        schema, initial, vacuum, conditional, controls, conditional_stages, &adapted_schedule, nullptr, false, &shadow);
    ASSERT_TRUE(adapted.accepted()) << adapted.diagnostic;
    EXPECT_EQ(adapted_schedule, schedule);
    EXPECT_EQ(shadow.substeps, receipts.substeps);
    EXPECT_EQ(shadow.reduced_substeps, 0u);
    near_source(adapted.endpoint->moments.moments, result.endpoint->moments.moments,
        controls.source.integration_relative_tolerance);
    near_source(Cell::dissolved(schema, adapted.endpoint->species) + Cell::dispersed(schema, adapted.endpoint->species),
        Cell::vacuum_dissolved, source_roundoff);
}

struct Run33FilmIntegral
{
    long double dissolved_increment = 0.;
    long double receiver_curvature = 0.;
    long double forward_count = 0.;
    long double forward_kg = 0.;
};

Run33FilmIntegral run33_film_integral(const EqmomPopulationSchema& schema, const EqmomExpandedMoments& before,
    const EqmomEventBatch& events, double dissolved, unsigned panels)
{
    using Rule = boost::math::quadrature::gauss<long double, 30>;
    constexpr double molar_mass = Run29Cell24048::molar_mass;
    const auto inversion = invert_eqmom_moments(schema, before);
    const eqmom_source_detail::EqmomOverlap overlap(schema);
    const eqmom_coordinate_detail::EqmomSegmentCoordinate receiver{schema, 1};
    const auto specs = schema.segments();
    const double lower = specs[0].lower_mass_kg;
    const auto& film = *events.film;
    const auto& birth = events.birth_kernels.front();
    const long double birth_moles = static_cast<long double>(events.duration_s) * birth.rate.weight *
                                    birth.target_mean_mass_kg.value() / molar_mass;
    const auto integrate = [&](long double change, bool receipts)
    {
        Run33FilmIntegral result{change + birth_moles};
        for (std::size_t r : {0u, 1u})
        {
            const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, r};
            const auto& kernel = inversion.segments[r].components[0];
            const long double a = static_cast<long double>(kernel.local_mean) / kernel.width;
            const long double b = (1.L - kernel.local_mean) / kernel.width;
            const long double log_normalization =
                std::log(kernel.weight) + std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b);
            const auto masses = [&](double x)
            {
                const double kg = coordinate.local_to_physical_mass_kg(x);
                const auto film_values = film.values({r, 0, kg, x, 1., false}, specs[r].law_regime_tag);
                const long double drive =
                    dissolved + change -
                    static_cast<long double>(film.liquid_volume_m3) * film_values.equilibrium_mol_per_m3;
                const long double delta = events.duration_s / film.liquid_volume_m3 * film_values.coefficient_m_per_s *
                                          film_values.transfer_area_m2 * drive * molar_mass;
                return std::pair{kg, static_cast<double>(kg + delta)};
            };
            // Split at all reachable physical edges in this two-segment
            // witness. Bisect the preimages independently of the routed solver.
            std::vector<double> cuts{0., 1.};
            const auto add_cut = [&](double edge, bool after)
            {
                const auto mapped = [&](double x)
                {
                    const auto [input, output] = masses(x);
                    return after ? output : input;
                };
                double lo = 0., hi = 1.;
                if (!(mapped(lo) < edge && edge < mapped(hi)))
                    return;
                for (unsigned j = 0; j < 53; ++j)
                {
                    const double mid = std::midpoint(lo, hi);
                    (mapped(mid) < edge ? lo : hi) = mid;
                }
                cuts.push_back(std::midpoint(lo, hi));
            };
            for (double edge : {lower, specs[1].lower_mass_kg, specs[0].upper_mass_kg})
            {
                add_cut(edge, true);
                if (receipts)
                    add_cut(edge, false);
            }
            std::ranges::sort(cuts);
            for (std::size_t panel = 1; panel < cuts.size(); ++panel)
            {
                const long double lo = cuts[panel - 1], width = cuts[panel] - lo;
                for (unsigned part = 0; part < panels; ++part)
                    for (std::size_t j = 0; j < Rule::abscissa().size(); ++j)
                        for (int sign : {-1, 1})
                        {
                            const long double t = (part + .5L + sign * .5L * Rule::abscissa()[j]) / panels;
                            // Cubic clustering integrates the near-zero Beta
                            // density without sampling its endpoints.
                            const long double x = lo + width * (lo == 0 ? t * t * t : t);
                            const long double dx = lo == 0 ? width * 3 * t * t : width;
                            const auto [kg, after] = masses(static_cast<double>(x));
                            const long double count =
                                dx * Rule::weights()[j] / (2 * panels) *
                                std::exp(log_normalization + (a - 1) * std::log(x) + (b - 1) * std::log1p(-x));
                            const long double delta = after < lower ? -kg : static_cast<long double>(after) - kg;
                            result.dissolved_increment += count * delta / molar_mass;
                            if (!receipts || after < lower)
                                continue;
                            overlap.route(r, kg, after, 1.)
                                .for_each(
                                    [&](std::size_t recipient, double part)
                                    {
                                        if (recipient != 1)
                                            return;
                                        const double y = receiver.physical_mass_kg_to_local(after);
                                        result.receiver_curvature += count * receiver.native_packet(y, part)[2];
                                        if (r == 0)
                                        {
                                            result.forward_count += count * part;
                                            result.forward_kg += count * part * overlap.crossing_mass_kg(0, kg, after);
                                        }
                                    });
                        }
            }
        }
        return result;
    };
    long double lo = -1e-9L, hi = 1e-9L;
    EXPECT_LT(integrate(lo, false).dissolved_increment, 0.L);
    EXPECT_GT(integrate(hi, false).dissolved_increment, 0.L);
    for (unsigned i = 0; i < 50; ++i)
    {
        const long double mid = std::midpoint(lo, hi);
        (integrate(mid, false).dissolved_increment < 0 ? lo : hi) = mid;
    }
    const auto root = std::midpoint(lo, hi);
    auto result = integrate(root, true);
    result.dissolved_increment = root;
    return result;
}

TEST(EqmomOverlapTest, Run33Cell24516CapturedFilmPreservesTraceCurvature)
{
    using Cell = Run29Cell24048;
    namespace E = eqmom_source_detail;
    const auto schema = Cell::make_schema();
    // Run 33 Step 12, corrector 1, leaf 4102. Trial 38 provides the missing
    // bulk curvature used to recover the named hydrogen stock of trial 42.
    const EqmomExpandedMoments predecessor{{403725704.9259473, 40236310.03265206, 1481316.243230908,
        2.8881705436597744e-06, 1.8323224474975727e-08, 6.547023909001702e-11, 0., 0., 0., 0., 0., 0., 0., 0.}};
    Sum initial_mass;
    for (std::size_t segment : {0u, 1u})
        initial_mass += eqmom_coordinate_detail::EqmomSegmentCoordinate(schema, segment)
                            .native_segment_mass_kg(predecessor.segment(schema, segment));
    constexpr double dissolved = 2.8774099777035707e-05;
    auto stocks = Cell::stocks(schema, dissolved, initial_mass.value() / Cell::molar_mass);
    stocks.amounts = {.06448488334138713, 0., 2.8778096114655085e-05, .005136917993901438, .019378641726912785,
        .00021994350869724812, .0019588401403184148, 0., dissolved, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
        0., 0., 0., 0., 0., 0.};
    const EqmomPopulationState state{
        403725704.92595017, {{40236310.03265206, 1.8323224474975727e-08, 0., 0., 0., 0., 2.8881705436597744e-06, 0., 0.,
                                 6.547023909001702e-11, 0., 0.},
                                0, 0}};
    const auto before =
        eqmom_unpack_moments(schema, state.number, stocks.dispersedPopulations.front().amounts, state.shape);
    near_source(before.moments, predecessor.moments, source_roundoff);
    // The run log records liquid volume and composition. Invert the host
    // uranyl-nitrate EOS at that density, then evaluate its surface tension
    // and Winter2022 diffusivity at the recovered temperature.
    constexpr double start = .022500146484374997, step = 2.4414062500810463e-08;
    constexpr double density = 1512.923262213734, volume = 1.3627358921021332e-06;
    const auto stages = [&](const CellSpeciesState& species, double time, double duration)
    {
        auto events = batch(schema, duration);
        events.step_id = 11;
        events.start_time_s = time;
        events.bulk_volume_m3 = 1.3628835291520674e-06;
        events.lower_outlet = EqmomPhaseExchange::Dissolved;
        events.film = EqmomImplicitFilm{Cell::hydrogen,
            volume + (Cell::dissolved(schema, species) - dissolved) * Cell::molar_mass / density,
            E::FrozenMassFilmLaw(
                annular_step12_film, 332.52644522885328, .071033039886298083, density, 1.0013508473675363e-08)};
        events.birth_equilibrium_mol_per_m3 = 21.03640950615585;
        events.birth_kernels.push_back(make_eqmom_beta_birth_for_mean_mass(
            schema, 1127976947254330.8, 2.276686410545607e-21, relative_birth, EqmomPhaseExchange::Dissolved));
        return events;
    };
    const EqmomSubstepControls controls{.source = {.minimum_overlap_transfer_mass_kg = 1.6605390671738466e-27},
        .relative_tolerance = .02,
        .absolute_moment_tolerance = 0.,
        .max_halvings = 0,
        .absolute_mass_tolerance_kg = 3.321078134347693e-27};
    const auto interval = stages(stocks, start, step);
    const auto oracle = run33_film_integral(schema, before, interval, dissolved, 8);
    const auto check = run33_film_integral(schema, before, interval, dissolved, 4);
    near_source(
        static_cast<double>(check.dissolved_increment), static_cast<double>(oracle.dissolved_increment), 2.5e-10);
    near_source(static_cast<double>(check.receiver_curvature), static_cast<double>(oracle.receiver_curvature), 2.5e-10);
    near_source(static_cast<double>(check.forward_count), static_cast<double>(oracle.forward_count), 2.5e-10);
    near_source(static_cast<double>(check.forward_kg), static_cast<double>(oracle.forward_kg), 2.5e-10);
    std::array<EqmomPopulationAdvance, rule_policies.size()> results;
    for (std::size_t i = 0; i < rule_policies.size(); ++i)
    {
        const auto policy = rule_policies[i];
        SCOPED_TRACE(static_cast<int>(policy));
        const auto full =
            E::advance_once(schema, stocks, state, interval, controls.source, nullptr, false, nullptr, nullptr, policy);
        ASSERT_TRUE(full.accepted()) << full.diagnostic;
        const double tolerance = controls.source.integration_relative_tolerance;
        const double oracle_dissolved = static_cast<double>(dissolved + oracle.dissolved_increment);
        near_source(Cell::dissolved(schema, full.endpoint->species), oracle_dissolved, source_roundoff);
        near_source(
            full.endpoint->moments.segment(schema, 1)[2], static_cast<double>(oracle.receiver_curvature), tolerance);
        near_source(full.crossings.at(0).forward_count, static_cast<double>(oracle.forward_count), tolerance);
        near_source(full.crossings.at(0).left_incidence.at(0), static_cast<double>(oracle.forward_kg), tolerance);
        auto& refined = results[i];
        refined = E::advance_substepped(
            schema, stocks, state, interval, controls, stages, nullptr, nullptr, false, nullptr, nullptr, policy);
        ASSERT_TRUE(refined.accepted()) << refined.diagnostic;
        EXPECT_EQ(refined.attempted_steps, 3u);
        EXPECT_EQ(refined.refinements, 0u);
        ASSERT_EQ(refined.replay.size(), 2u);
        EXPECT_EQ(refined.replay.front()->predecessor_moments, before);
        EXPECT_EQ(refined.replay.front()->successor_moments, refined.replay.back()->predecessor_moments);
        EXPECT_EQ(refined.replay.back()->successor_moments, refined.endpoint->moments);
        ASSERT_GT(refined.crossings.at(0).forward_count, 0.);
        const auto one = full.endpoint->moments.segment(schema, 1);
        const auto two = refined.endpoint->moments.segment(schema, 1);
        for (std::size_t k : {0u, 1u})
            EXPECT_LE(std::abs(one[k] - two[k]) / std::max(one[k], two[k]), controls.relative_tolerance);
        ASSERT_GT(two[2], 0.);
        // Recovered physical conditions preserve the original >2% curvature
        // discrepancy even though the current trace control accepts the interval.
        EXPECT_GT(std::abs(one[2] - two[2]) / std::max(one[2], two[2]), controls.relative_tolerance);
        const eqmom_coordinate_detail::EqmomSegmentCoordinate receiver{schema, 1};
        const double receiver_kg = std::max(receiver.native_segment_mass_kg(one), receiver.native_segment_mass_kg(two));
        const double family_kg = std::max(Cell::dispersed(schema, full.endpoint->species),
                                     Cell::dispersed(schema, refined.endpoint->species)) *
                                 Cell::molar_mass;
        EXPECT_GT(receiver_kg / family_kg, 1e-12);
        EXPECT_LT(receiver_kg / family_kg, 1e-8);
        near_source(one[2], 1.1062252680860332e-10, 1e-6);
        near_source(two[2], 1.1307313343397017e-10, 1e-6);
        near_source(
            Cell::dissolved(schema, refined.endpoint->species) + Cell::dispersed(schema, refined.endpoint->species),
            dissolved + initial_mass.value() / Cell::molar_mass, source_roundoff);
    }
    compare_routed_film(results[1], results[0]);
}

// Run 32 Step 10, cell 24540, full trial 355. Isolate the 10 micrometre donor
// and use its near-join growth throughout the support, including the upper edge.
constexpr EqmomPrimaryComponent run32_donor{
    .0004123984711773988, .019628177110607114, 2.7292490727914024e-18, .002015218447374339};
constexpr double run32_growth_kg = 1.032535e-21;

EqmomPopulationAdvance run32_growth(const EqmomPopulationSchema& schema, double floor,
    eqmom_source_detail::NativeMaterialSteps& material, RulePolicy policy = RulePolicy::KernelAdapted)
{
    using Cell = Run29Cell24048;
    EqmomExpandedMoments moments{std::vector<double>(schema.total_moment_width())};
    auto block = moments.segment(schema, 1);
    block[0] = run32_donor.weight;
    block[1] = 8.094630232413587e-06;
    block[2] = 7.033494567987653e-08;
    const eqmom_coordinate_detail::EqmomSegmentCoordinate donor{schema, 1};
    const auto stocks = Cell::stocks(schema, 1., donor.native_segment_mass_kg(block) / Cell::molar_mass);
    const EqmomPopulationState state{
        block[0], eqmom_pack_moments(schema, block[0], stocks.dispersedPopulations.front().amounts, moments)};
    auto events = batch(schema, 1.);
    events.film = EqmomImplicitFilm{Cell::hydrogen, 1., [](const EqmomSecondaryPoint&, std::uint32_t)
        { return EqmomFilmValues{run32_growth_kg / Cell::molar_mass, 1., 0.}; }};
    return eqmom_source_detail::advance_once(schema, stocks, state, events, {.minimum_overlap_transfer_mass_kg = floor},
        nullptr, false, nullptr, &material, policy);
}

TEST(EqmomOverlapTest, Run32Cell24540ActivePanelAgreesWithBothChildren)
{
    namespace E = eqmom_event_detail;
    const auto schema = Run29Cell24048::make_schema();
    ASSERT_EQ(schema.fingerprint(), 17337481015724464536ULL);
    eqmom_source_detail::NativeMaterialSteps material;
    const auto active = run32_growth(schema, 0., material, RulePolicy::Legacy);
    ASSERT_TRUE(active.accepted()) << active.diagnostic;
    ASSERT_GT(active.crossings.at(1).forward_count, 0.);
    eqmom_source_detail::EqmomOverlap overlap(schema);
    overlap.retention = active.replay.at(0)->dissolved_film.value().retention;
    ASSERT_FALSE(overlap.retention.at(1).forward);

    // Recorded post-film kg at dissolved increment 6.7226380641109971e-08 mol,
    // in node order on the parent, left child and right child.
    constexpr std::array after{1.966466142422699e-16, 1.9664661496546342e-16, 1.966466162390941e-16,
        1.9664661801742493e-16, 1.9664662023621916e-16, 1.966466228152929e-16, 1.9664662566143477e-16,
        1.9664662867177916e-16, 1.9664663173752527e-16, 1.9664663474786974e-16, 1.966466375940117e-16,
        1.9664664017308559e-16, 1.9664664239188e-16, 1.9664664417021098e-16, 1.9664664544384178e-16,
        1.9664664616703536e-16, 1.9664661415677052e-16, 1.9664661451836728e-16, 1.9664661515518266e-16,
        1.9664661604434807e-16, 1.966466171537452e-16, 1.9664661844328197e-16, 1.966466198663529e-16,
        1.9664662137152508e-16, 1.966466229043981e-16, 1.9664662440957027e-16, 1.9664662583264122e-16,
        1.9664662712217804e-16, 1.966466282315752e-16, 1.9664662912074066e-16, 1.9664662975755604e-16,
        1.9664663011915282e-16, 1.9664663029015159e-16, 1.9664663065174834e-16, 1.9664663128856378e-16,
        1.966466321777292e-16, 1.9664663328712641e-16, 1.9664663457666323e-16, 1.9664663599973426e-16,
        1.966466375049065e-16, 1.9664663903777963e-16, 1.9664664054295187e-16, 1.9664664196602293e-16,
        1.966466432555598e-16, 1.9664664436495702e-16, 1.966466452541225e-16, 1.9664664589093797e-16,
        1.9664664625253475e-16};
    constexpr double lo = .74999973713613777, hi = .74999978970891013, mid = std::midpoint(lo, hi);
    constexpr std::array bounds{std::pair{lo, hi}, std::pair{lo, mid}, std::pair{mid, hi}};
    const eqmom_coordinate_detail::EqmomSegmentCoordinate donor{schema, 1};
    std::array<E::MomentSums, 2> sums{E::MomentSums(31), E::MomentSums(31)};
    for (std::size_t panel = 0; panel < bounds.size(); ++panel)
    {
        const auto [a, b] = bounds[panel];
        const auto nodes = eqmom_source_detail::positive_rule(
            EqmomKernelKind::Beta, run32_donor, a, b, donor, 0, false, RulePolicy::Legacy);
        ASSERT_EQ(nodes.size(), 16u);
        auto& signature = sums[panel != 0];
        for (std::size_t i = 0; i < nodes.size(); ++i)
        {
            const double before = donor.local_to_physical_mass_kg(nodes[i].local);
            const double kg = after[16 * panel + i];
            ASSERT_LT(before, schema.segments()[2].lower_mass_kg);
            ASSERT_GT(kg, schema.segments()[2].lower_mass_kg);
            ASSERT_LT(kg, schema.segments()[1].upper_mass_kg);
            E::add_film_signature(schema, overlap, signature, 1, nodes[i].local, before, kg, nodes[i].weight, 944);
        }
    }
    const auto coarse = E::values(sums[0]), split = E::values(sums[1]);
    // Independent 80-digit smoothstep and integrated crossing mass, in the
    // recorded 2^944 count units. Slots 6-8 and 18-19 formerly failed.
    constexpr std::array expected{1.0720815574481073e-09, 3.1783771350250453e-16, 3.5013305200724966e-23,
        1.0720815574481073e-09, 2.108209086173682e-25};
    constexpr std::array slots{6u, 7u, 8u, 18u, 19u};
    double worst = 0.;
    for (std::size_t i = 0; i < slots.size(); ++i)
    {
        const auto k = slots[i];
        near_source(coarse[k], expected[i], 2e-9);
        worst = std::max(worst, std::abs(coarse[k] - split[k]) / std::max(coarse[k], split[k]));
    }
    RecordProperty("max_relative_error", ::testing::PrintToString(worst));
    EXPECT_LT(worst, 2e-9);
    EXPECT_TRUE(E::same_signature(coarse, split, 2e-9));
}

TEST(EqmomOverlapTest, Run32Cell24540OmittedUpperExitAllowsForwardRetention)
{
    using Cell = Run29Cell24048;
    const auto schema = Cell::make_schema();
    const eqmom_coordinate_detail::EqmomSegmentCoordinate donor{schema, 1};
    const double upper = schema.segments()[1].upper_mass_kg;
    ASSERT_GT(upper + run32_growth_kg, upper);
    const double cut = donor.physical_mass_kg_to_local(upper - run32_growth_kg);
    ASSERT_TRUE(eqmom_source_detail::positive_rule(EqmomKernelKind::Beta, run32_donor, cut, 1., donor).empty());
    eqmom_source_detail::NativeMaterialSteps material;
    const auto result = run32_growth(schema, 1.674e-27, material);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    const auto& replay = *result.replay.at(0);
    EXPECT_TRUE(replay.dissolved_film.value().retention.at(1).forward);
    EXPECT_EQ(result.crossings.at(1).forward_count, 0.);
    EXPECT_EQ(result.crossings.at(1).left_incidence.at(0), 0.);
    for (double slot : result.endpoint->moments.segment(schema, 2))
        EXPECT_EQ(slot, 0.);
    EXPECT_EQ(result.endpoint->population.number, run32_donor.weight);
    EXPECT_EQ(result.endpoint->moments.segment(schema, 1).front(), run32_donor.weight);
    const auto h = schema.catalog().index(Cell::hydrogen);
    const auto& gas = material.at(0).family.at(h).change;
    const auto& liquid = material.at(0).dissolved.at(h).change;
    check_material_balance(exact_change(gas), exact_change(liquid));
    near_source(gas[0] + gas[1], run32_donor.weight * run32_growth_kg / Cell::molar_mass, source_roundoff);
    const double before = donor.native_segment_mass_kg(replay.predecessor_moments.segment(schema, 1));
    near_source(donor.native_segment_mass_kg(result.endpoint->moments.segment(schema, 1)),
        before + run32_donor.weight * run32_growth_kg, source_roundoff);
}

TEST(EqmomOverlapTest, Run32Cell24540RoutedPanelPoliciesMatchIndependentIntegration)
{
    const auto schema = Run29Cell24048::make_schema();
    constexpr double lo = .74999973713613777, hi = .74999978970891013;
    constexpr double t = .0052995325041750337; // Lower fraction of the outer GL16 pair.
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 1};
    const double x0 = std::lerp(lo, hi, t), x1 = std::lerp(lo, hi, 1 - t);
    const double gain0 = 1.966466142422699e-16 - coordinate.local_to_physical_mass_kg(x0);
    const double gain1 = 1.9664664616703536e-16 - coordinate.local_to_physical_mass_kg(x1);
    // Recover the affine variation of film displacement from the captured
    // outer nodes, then evaluate it at either policy's own abscissas.
    check_routed_beta_panel(
        schema, 1, run32_donor, lo, hi, 944, [&](double x) { return std::lerp(gain0, gain1, (x - x0) / (x1 - x0)); });
    for (double floor : {0., 1.674e-27})
    {
        SCOPED_TRACE(floor);
        eqmom_source_detail::NativeMaterialSteps legacy_material, adapted_material;
        compare_routed_film(run32_growth(schema, floor, adapted_material),
            run32_growth(schema, floor, legacy_material, RulePolicy::Legacy));
    }
}

TEST(EqmomOverlapTest, BackwardRetentionDistinguishesAnOmittedExitFromAnOccupiedOne)
{
    const auto schema = eqmom_test::native_overlap_schema();
    const eqmom_coordinate_detail::EqmomSegmentCoordinate donor{schema, 1};
    const double lower = schema.segments()[1].lower_mass_kg;
    const double loss = lower / 8;
    const double exit = donor.physical_mass_kg_to_local(lower + loss);
    for (const double shape : {2., 256.})
    {
        SCOPED_TRACE(shape);
        constexpr auto beta = EqmomKernelKind::Beta;
        const EqmomPrimaryComponent kernel{1., .5, 0., .5 / shape};
        const bool omitted = shape == 256.;
        ASSERT_EQ(eqmom_source_detail::positive_rule(beta, kernel, 0., exit, donor).empty(), omitted);
        const auto native = donor.project_raw_moments(eqmom_restricted_moments(beta, kernel, 0., 1.));
        eqmom_test::NativeOverlapInput pre(schema);
        auto block = pre.moments.segment(schema, 1);
        std::copy_n(native.begin(), block.size(), block.begin());
        pre.pack(1.);
        auto events = batch(schema, 1.);
        events.film = EqmomImplicitFilm{7, 1., [=](const EqmomSecondaryPoint&, std::uint32_t)
            { return EqmomFilmValues{loss / eqmom_test::hydrogen_kg_per_mol, 1., 2.}; }};
        const auto result = advance_eqmom_population(
            schema, pre.species, pre.population, events, {.minimum_overlap_transfer_mass_kg = 1.});
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        const auto& replay = *result.replay.at(0);
        EXPECT_EQ(replay.dissolved_film.value().retention.at(1).backward, omitted);
        EXPECT_EQ(result.crossings.at(0).backward_count == 0., omitted);
        EXPECT_EQ(result.endpoint->moments.segment(schema, 0).front() == 0., omitted);
    }
}

TEST(EqmomOverlapTest, Beta2ExitCanBeInvisibleInAllFiveDonorMoments)
{
    const auto schema = overlapping_family();
    constexpr EqmomPrimaryComponent donor{1., .5, 0., 1. / 256};
    constexpr auto beta = EqmomKernelKind::Beta;
    const auto raw = eqmom_restricted_moments(beta, donor, 0., 1.);
    ASSERT_EQ(eqmom_restricted_moments(beta, donor, .125, .875), raw);
    constexpr double exit = .90625;
    const double expected = boost::math::ibetac(128., 128., exit);
    ASSERT_GT(expected, 0.);
    EqmomExpandedMoments moments{std::vector<double>(schema.total_moment_width())};
    std::ranges::copy(raw, moments.moments.begin());
    const double kg = 1. + 9 * raw[1] + 27 * (raw[2] + raw[3]);
    const auto pre = initial(schema, 1., kg, moments);
    // With unit count and coefficient the implicit increment is half the initial drive.
    constexpr double growth = 64. - physical_cube(1. + 3 * exit);
    auto events = batch(schema, 1.);
    events.film = EqmomImplicitFilm{
        7, 1., [](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{1., 1., 64. - 2 * growth}; }};
    const auto result = advance_eqmom_population(
        schema, pre.species, pre.population, events, {.minimum_overlap_transfer_mass_kg = 128.});
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    const auto& replay = *result.replay.at(0);
    EXPECT_FALSE(replay.dissolved_film.value().retention.at(0).forward);
    Sum exits;
    for (const auto& a : replay.allocations)
        if (a.kind == EqmomAllocationKind::FilmDestination && a.product_mass_kg >= 64.)
            exits += a.count;
    near_source(exits.value(), expected, 2e-9);
    EXPECT_GT(result.crossings.at(0).forward_count, exits.value());
}

TEST(EqmomOverlapTest, OccupiedUpperExitOverridesLargeForwardFloor)
{
    const auto schema = eqmom_test::native_overlap_schema();
    eqmom_test::NativeOverlapInput pre(schema);
    pre.beta22(1);
    pre.pack(1.);
    const double upper = schema.segments()[1].upper_mass_kg;
    const double growth = upper / 16;
    auto events = batch(schema, 1.);
    events.film = EqmomImplicitFilm{7, 1., [=](const EqmomSecondaryPoint&, std::uint32_t)
        { return EqmomFilmValues{growth / eqmom_test::hydrogen_kg_per_mol, 1., 0.}; }};
    const auto result =
        advance_eqmom_population(schema, pre.species, pre.population, events, {.minimum_overlap_transfer_mass_kg = 1.});
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    const auto& replay = *result.replay.at(0);
    EXPECT_FALSE(replay.dissolved_film.value().retention.at(1).forward);
    Sum exits;
    for (const auto& a : replay.allocations)
        if (a.kind == EqmomAllocationKind::FilmDestination && a.product_mass_kg >= upper)
        {
            EXPECT_EQ(a.second_donor_segment, 2u);
            exits += a.count;
        }
    EXPECT_GT(exits.value(), 0.);
    EXPECT_GT(result.crossings.at(1).forward_count, exits.value());
    near_source(
        result.endpoint->moments.segment(schema, 2).front(), result.crossings.at(1).forward_count, source_roundoff);
}

} // namespace
} // namespace SimpleFluid::Reacting

namespace SimpleFluid::Reacting::phase22_probes
{
namespace
{
namespace Events = eqmom_event_detail;
namespace Source = eqmom_source_detail;
using Run29 = Run29Cell24048;

EqmomFilmValues captured_film(
    double kg, std::uint32_t, double temperature, double tension, double diffusivity, double density)
{
    constexpr double pressure = Run29::pressure, viscosity = .002387383459707003;
    constexpr double gas_constant = 8.31446261815324, pi = std::numbers::pi;
    const double moles = kg / Run29::molar_mass;
    const double rhs = moles * gas_constant * temperature / (4 * pi / 3);
    const double upper = std::min(std::cbrt(rhs / pressure), std::sqrt(rhs / (2 * tension)));
    const auto radius = BubbleGasPhysics::solve_bubble_radius(
        moles, pressure, tension, gas_constant, temperature, .5 * upper, 2 * upper);
    if (!radius.converged)
        throw std::runtime_error("Capillary radius solve failed.");
    const double r = radius.radius, gas_pressure = pressure + 2 * tension / r;
    const double gas_density = gas_pressure * Run29::molar_mass / (gas_constant * temperature);
    const auto slip =
        BubbleGasPhysics::celata2007_bubble_rise_velocity(r, density, gas_density, viscosity, tension, 9.81);
    if (!slip.converged)
        throw std::runtime_error("Celata solve failed.");
    const auto transfer = BubbleGasPhysics::bubble_mass_transfer(
        BubbleMassTransferMode::FengMichaelidesRigid, diffusivity, r, density, viscosity, slip.velocity);
    return {transfer.coefficient, 4 * pi * r * r, Run29::henry * gas_pressure};
}

double captured_liquid_volume(const EqmomPopulationSchema& schema, const CellSpeciesState& stocks, double density)
{
    namespace B64 = SimpleFluid::detail::binary64;
    const auto& catalog = schema.catalog();
    B64::Sum mass;
    for (const auto& definition : catalog.species())
    {
        const double moles = stocks.amount(catalog, definition.id, Phase::Liquid) +
                             stocks.amount(catalog, definition.id, Phase::Dissolved);
        mass.append(B64::product_terms({moles, definition.molarMass}));
    }
    return mass.value() / density;
}

// Run 34, cell 8273, Step 10, first corrector. Compact stocks and the first
// stage environment were captured together.
struct Run34Cell8273Fixture
{
    static constexpr double temperature = 332.5687413362865, bulk_volume = 4.192414393164028e-07;
    static constexpr double density = 1512.8969480009569, tension = .07102780004377254;
    static constexpr double diffusivity = 1.0020941611472762e-08;
    static constexpr double birth_rate = 350525364942939.4, birth_mass = 2.2768566614986205e-21;
    static constexpr double equilibrium = 21.03227197297476, liquid_volume = 4.1900192525166675e-07;
    static constexpr double start = .0223, duration = .0001;

    static EqmomPopulationEndpoint captured(const EqmomPopulationSchema& schema)
    {
        auto stocks = Run29::stocks(schema, 8.837309820163792e-06, 2.2165651206796615e-08);
        constexpr std::array liquid{.019826873096025956, 0., 8.859475470015047e-06, .0015794265401852092,
            .005958269353835017, 6.762510427269938e-05, .0006022763278043467};
        std::ranges::copy(liquid, stocks.amounts.begin());
        EqmomPopulationState population{
            1727838731.3138273, {{218294040.06899965, 7.249940409604908e-10, 0., 0., 0., 0., 1.2842441314701393e-07, 0.,
                                     0., 2.1078415886971522e-12, 0., 0.},
                                    0, 0}};
        auto moments = eqmom_unpack_moments(
            schema, population.number, stocks.dispersedPopulations.front().amounts, population.shape);
        return {std::move(stocks), std::move(population), std::move(moments), {}};
    }

    static EqmomPopulationEndpoint fitted(const EqmomPopulationSchema& schema)
    {
        using Coordinate = eqmom_coordinate_detail::EqmomSegmentCoordinate;
        auto endpoint = captured(schema);
        endpoint.moments.moments.assign(schema.total_moment_width(), 0.);
        constexpr double donor_count = 315427734.43613845, receiver_count = .5103190624144573;
        const auto set_beta = [&](std::size_t segment, double count, double alpha, double beta)
        {
            const double m1 = count * alpha / (alpha + beta);
            const double m2 = m1 * (alpha + 1) / (alpha + beta + 1);
            const double m3 = m2 * (alpha + 2) / (alpha + beta + 2);
            const auto projected = Coordinate{schema, segment}.project_raw_moments(std::array{count, m1, m2, m3});
            std::copy_n(
                projected.begin(), schema.moment_width(segment), endpoint.moments.segment(schema, segment).begin());
            return Coordinate{schema, segment}.native_segment_mass_kg(endpoint.moments.segment(schema, segment));
        };
        const double donor_kg = set_beta(0, donor_count, 6.552538074187402, 11.826986568179912);
        const double receiver_kg = set_beta(1, receiver_count, 20., 1980.);
        auto& gas = endpoint.species.dispersedPopulations.front().amounts;
        gas[schema.catalog().index(Run29::hydrogen)] = donor_kg / Run29::molar_mass + receiver_kg / Run29::molar_mass;
        const double number = donor_count + receiver_count;
        endpoint.population = {number, eqmom_pack_moments(schema, number, gas, endpoint.moments)};
        endpoint.moments = eqmom_unpack_moments(schema, number, gas, endpoint.population.shape);
        return endpoint;
    }

    static EqmomEventBatch events(
        const EqmomPopulationSchema& schema, const CellSpeciesState& stocks, double time, double step)
    {
        auto result = batch(schema, step);
        result.step_id = 9;
        result.start_time_s = time;
        result.bulk_volume_m3 = bulk_volume;
        result.lower_outlet = EqmomPhaseExchange::Dissolved;
        result.film = EqmomImplicitFilm{Run29::hydrogen, captured_liquid_volume(schema, stocks, density),
            Source::FrozenMassFilmLaw(captured_film, temperature, tension, diffusivity, density)};
        result.birth_equilibrium_mol_per_m3 = equilibrium;
        result.birth_kernels.push_back(make_eqmom_beta_birth_for_mean_mass(
            schema, birth_rate, birth_mass, relative_birth, EqmomPhaseExchange::Dissolved));
        return result;
    }

    static EqmomSubstepControls controls()
    {
        constexpr double molecule_mass = Run29::molar_mass / 6.02214076e23;
        return {.source = {.minimum_overlap_transfer_mass_kg = .5 * molecule_mass},
            .relative_tolerance = .02,
            .absolute_moment_tolerance = 0.,
            .absolute_mass_tolerance_kg = molecule_mass};
    }
};

double total_hydrogen(const EqmomPopulationSchema& schema, const CellSpeciesState& stocks)
{
    return Run29::dissolved(schema, stocks) + Run29::dispersed(schema, stocks);
}

double family_number(const EqmomPopulationSchema& schema, const EqmomExpandedMoments& moments)
{
    Sum total;
    for (std::size_t segment = 0; segment < schema.segments().size(); ++segment)
        total += moments.segment(schema, segment).front();
    return total.value();
}

struct CountLedger
{
    Sum born, lower;
};

CountLedger check_closed_step(const EqmomPopulationSchema& schema, const EqmomSubstepReplayRecord& record,
    const Source::NativeMaterialStep& material)
{
    const double predecessor = family_number(schema, record.predecessor_moments);
    if (predecessor > 0.)
        EXPECT_TRUE(record.dissolved_film && record.dissolved_film->grouped_material);
    CountLedger counts;
    bool upper_outlet = false;
    for (const auto& receipt : record.allocations)
    {
        if (receipt.kind == EqmomAllocationKind::Birth)
            counts.born += receipt.count;
        if (receipt.kind == EqmomAllocationKind::LowerOutlet)
            counts.lower += receipt.count;
        upper_outlet |= receipt.kind == EqmomAllocationKind::UpperOutlet;
    }
    EXPECT_FALSE(upper_outlet);
    near_source(family_number(schema, record.successor_moments) + counts.lower.value(),
        predecessor + counts.born.value(), source_roundoff);
    const auto i = schema.catalog().index(Run29::hydrogen);
    check_material_balance(exact_change(material.family.at(i).change), exact_change(material.dissolved.at(i).change));
    return counts;
}

void check_closed_window(const EqmomPopulationSchema& schema, const CellSpeciesState& initial,
    const EqmomPopulationAdvance& result, const Source::NativeMaterialSteps& material)
{
    ASSERT_TRUE(result.endpoint);
    ASSERT_FALSE(result.replay.empty());
    ASSERT_EQ(result.replay.size(), material.size());
    const auto species = schema.catalog().index(Run29::hydrogen);
    double gas = Run29::dispersed(schema, initial), liquid = Run29::dissolved(schema, initial);
    Sum born, lower;
    for (std::size_t i = 0; i < result.replay.size(); ++i)
    {
        SCOPED_TRACE(i);
        const auto& record = *result.replay[i];
        if (i > 0)
        {
            const auto& previous = *result.replay[i - 1];
            EXPECT_EQ(record.predecessor_moments, previous.successor_moments);
            EXPECT_EQ(record.start_time_s, previous.start_time_s + previous.duration_s);
            EXPECT_GT(record.substep_id, previous.substep_id);
        }
        const auto counts = check_closed_step(schema, record, material[i]);
        born.append(counts.born);
        lower.append(counts.lower);
        gas = (Rational(gas) + exact_change(material[i].family.at(species).change)).convert_to<double>();
        liquid = (Rational(liquid) + exact_change(material[i].dissolved.at(species).change)).convert_to<double>();
        near_source(gas + liquid, total_hydrogen(schema, initial), source_roundoff);
    }
    EXPECT_EQ(result.replay.back()->successor_moments, result.endpoint->moments);
    near_source(gas, Run29::dispersed(schema, result.endpoint->species), source_roundoff);
    near_source(liquid, Run29::dissolved(schema, result.endpoint->species), source_roundoff);
    near_source(result.endpoint->population.number + lower.value(),
        family_number(schema, result.replay.front()->predecessor_moments) + born.value(), source_roundoff);
    near_source(total_hydrogen(schema, result.endpoint->species), total_hydrogen(schema, initial), source_roundoff);
}

TEST(EqmomOverlapTest, Run29Cell24048WindowCohorts)
{
    const auto schema = Run29::make_schema();
    const auto initial = Run29::stocks(schema, Run29::vacuum_dissolved, 0.);
    const EqmomPopulationState vacuum{0., {std::vector<double>(schema.extra_scalar_count()), 0, 0}};
    const EqmomSubstepControls controls{.relative_tolerance = .02, .absolute_moment_tolerance = 0., .max_halvings = 12};
    const auto stages = [&](const CellSpeciesState& stocks, double time, double step)
    { return Run29::events(schema, stocks, time, step, true); };
    const auto window = stages(initial, Run29::start, Run29::duration);
    Source::SubstepSchedule schedule;
    Source::NativeMaterialSteps material;
    const auto result = Source::advance_window_substepped(
        schema, initial, vacuum, window, controls, stages, &schedule, nullptr, false, nullptr, &material);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    ASSERT_FALSE(schedule.leaves.empty());
    const auto depth = std::bit_width(std::ranges::max(schedule.leaves)) - 1;
    RecordProperty("window_depth", static_cast<int>(depth));
    RecordProperty("window_trials", static_cast<int>(result.attempted_steps));
    RecordProperty("window_substeps", static_cast<int>(result.replay.size()));
    EXPECT_LE(depth, 5u);
    EXPECT_EQ(result.attempted_steps, 93u);
    EXPECT_EQ(result.replay.size(), 32u);
    EXPECT_LT(2 * result.attempted_steps, 567u);
    EXPECT_LT(2 * result.replay.size(), 182u);
    ASSERT_NO_FATAL_FAILURE(check_closed_window(schema, initial, result, material));
    EXPECT_TRUE(invert_eqmom_moments(schema, result.endpoint->moments).valid());

    Source::BoussinesqSourceReceipts receipts;
    Source::SubstepSchedule compact_schedule;
    const auto compact = Source::advance_window_substepped(
        schema, initial, vacuum, window, controls, stages, &compact_schedule, nullptr, false, &receipts);
    ASSERT_NO_FATAL_FAILURE(check_compact_receipts(schema, result, compact, receipts));
    EXPECT_EQ(compact_schedule, schedule);
    EXPECT_EQ(receipts.reduced_substeps, 0u);
    EXPECT_TRUE(receipts.dissolved_counterparts);
}

// Run 34 design B uses two positive nodes in each of 16 equal-probability
// panels for each birth, with the incoming survivor refitted on every stage.
constexpr std::array run34_metrics{"receiver_count", "join0_forward_kg", "join0_forward_count", "donor_count",
    "gas_hydrogen_mol", "dissolved_hydrogen_mol", "born_count", "lower_exit_count"};
using Run34Metrics = std::array<double, run34_metrics.size()>;

struct Run34Reference
{
    std::size_t steps;
    Run34Metrics values;
};

// Independent trajectory assembly in the Phase 22 prototype.
constexpr std::array run34_reference{
    Run34Reference{32, {1.036477340223406e-05, 2.2667572138514403e-23, 1.0236348989087051e-05, 5308729284.060813,
                           1.8478564923859925e-07, 8.6746898221319913e-06, 7667742358.1267986, 4086851805.3798013}},
    Run34Reference{64, {9.4545331938884566e-06, 2.0660985360136566e-23, 9.3261087807414372e-06, 5411061639.7905483,
                           1.9273290717581452e-07, 8.6667425641947695e-06, 7870509486.4872694, 4187286578.0105381}},
    Run34Reference{128, {8.8395035949120156e-06, 1.9302524713545331e-23, 8.7110791817650047e-06, 5447994034.6246786,
                            1.9693148880844014e-07, 8.6625439825621522e-06, 7941590299.4884701, 4221434996.1776061}},
    Run34Reference{256, {8.1726376562680645e-06, 1.782564112979745e-23, 8.0442132431210502e-06, 5475069908.6844912,
                            1.9920965336152968e-07, 8.6602658180090567e-06, 7996817527.348093, 4249586349.9774199}},
    Run34Reference{512, {7.6871562137709086e-06, 1.6749669708361205e-23, 7.5587318006238951e-06, 5481540664.5196257,
                            2.0030608267872313e-07, 8.6591693886918459e-06, 8010052284.8288879, 4256350351.623076}},
    Run34Reference{1024, {7.4121753220184297e-06, 1.614010836168904e-23, 7.2837509088713435e-06, 5488968271.3899698,
                             2.0090458399889569e-07, 8.6585708873717174e-06, 8025806419.9267998, 4264676879.8506546}},
    Run34Reference{2048, {7.2709684309777653e-06, 1.5827074256665353e-23, 7.1425440178306849e-06, 5489612348.0823536,
                             2.0117343257367906e-07, 8.6583020387968926e-06, 8027167781.1639929, 4265394164.3954453}}};

double relative_change(double a, double b)
{
    return std::abs(a - b) / std::max(std::abs(a), std::abs(b));
}

void run34_uniform_window(const EqmomPopulationSchema& schema, const EqmomPopulationEndpoint& initial,
    std::size_t steps, Run34Metrics& metrics)
{
    using Cell = Run34Cell8273Fixture;
    auto endpoint = initial;
    Events::WindowMeasure measure{endpoint.moments, {}};
    Events::CohortCache cache;
    const auto controls = Cell::controls();
    const double h = Cell::duration / static_cast<double>(steps);
    Sum born, lower, forward_kg, forward_count;
    const double hydrogen = total_hydrogen(schema, endpoint.species);
    for (std::size_t i = 0; i < steps; ++i)
    {
        SCOPED_TRACE(i);
        auto events = Cell::events(schema, endpoint.species, Cell::start + static_cast<double>(i) * h, h);
        events.substep_id = i;
        Events::WindowMeasure next;
        Source::NativeMaterialSteps material;
        Events::TrialStorage trial;
        trial.measure = {&measure, &next, &cache};
        trial.material = &material;
        auto result = Events::advance_trial(
            schema, endpoint.species, endpoint.population, events, controls.source, nullptr, false, trial);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        ASSERT_EQ(result.replay.size(), 1u);
        ASSERT_EQ(result.crossings.size(), 3u);
        ASSERT_TRUE(result.endpoint);
        const auto& record = *result.replay.front();
        EXPECT_EQ(record.predecessor_moments, endpoint.moments);
        EXPECT_EQ(record.successor_moments, result.endpoint->moments);
        EXPECT_EQ(record.substep_id, i);
        ASSERT_EQ(material.size(), 1u);
        const auto counts = check_closed_step(schema, record, material.front());
        born.append(counts.born);
        lower.append(counts.lower);
        forward_kg += result.crossings.front().left_incidence.front();
        forward_count += result.crossings.front().forward_count;
        for (std::size_t join = 0; join < result.crossings.size(); ++join)
        {
            const auto& crossing = result.crossings[join];
            EXPECT_EQ(crossing.backward_count, 0.);
            EXPECT_EQ(crossing.right_incidence.front(), 0.);
            if (join > 0)
            {
                EXPECT_EQ(crossing.forward_count, 0.);
                EXPECT_EQ(crossing.left_incidence.front(), 0.);
            }
        }
        near_source(total_hydrogen(schema, result.endpoint->species), total_hydrogen(schema, endpoint.species),
            source_roundoff);
        endpoint = std::move(*result.endpoint);
        measure = std::move(next);
    }
    const double receiver = endpoint.moments.segment(schema, 1).front();
    near_source(receiver, initial.moments.segment(schema, 1).front() + forward_count.value(), source_roundoff);
    near_source(endpoint.population.number + lower.value(), initial.population.number + born.value(), source_roundoff);
    near_source(total_hydrogen(schema, endpoint.species), hydrogen, source_roundoff);
    metrics = {receiver, forward_kg.value(), forward_count.value(), endpoint.moments.segment(schema, 0).front(),
        Run29::dispersed(schema, endpoint.species), Run29::dissolved(schema, endpoint.species), born.value(),
        lower.value()};
}

TEST(EqmomOverlapTest, Run34Cell8273)
{
    using Cell = Run34Cell8273Fixture;
    const auto schema = Run29::make_schema();
    ASSERT_EQ(schema.fingerprint(), 17337481015724464536ULL);
    const auto initial = Cell::captured(schema);
    ASSERT_TRUE(invert_eqmom_moments(schema, initial.moments).valid());
    near_source(Cell::events(schema, initial.species, Cell::start, Cell::duration).film->liquid_volume_m3,
        Cell::liquid_volume, source_roundoff);

    const char* fine_sweep = std::getenv("SIMPLEFLUID_EQMOM_FINE_SWEEP");
    const bool fine = fine_sweep && std::string_view(fine_sweep) == "1";
    const std::size_t levels = fine ? run34_reference.size() : 4u;
    Run34Metrics previous{}, previous_defects{}, defects{};
    for (std::size_t level = 0; level < levels; ++level)
    {
        const auto& reference = run34_reference[level];
        SCOPED_TRACE(reference.steps);
        Run34Metrics metrics{};
        ASSERT_NO_FATAL_FAILURE(run34_uniform_window(schema, initial, reference.steps, metrics));
        const auto suffix = "_" + std::to_string(reference.steps);
        for (std::size_t i = 0; i < metrics.size(); ++i)
        {
            SCOPED_TRACE(run34_metrics[i]);
            EXPECT_GT(metrics[i], 0.);
            near_source(metrics[i], reference.values[i], 1e-5);
            const auto name = run34_metrics[i] + suffix;
            RecordProperty(name, testing::PrintToString(metrics[i]));
            if (level > 0)
            {
                defects[i] = relative_change(metrics[i], previous[i]);
                RecordProperty(name + "_defect", testing::PrintToString(defects[i]));
            }
        }
        if (level > 0)
        {
            EXPECT_LT(metrics[0], previous[0]);
            EXPECT_LT(metrics[1], previous[1]);
        }
        if (level + 1 < levels)
            previous_defects = defects;
        previous = metrics;
    }
    // The focused grid ends before the receiver's window-scale defect reaches
    // 2%. The optional sweep exercises the first finer pair that passes it.
    if (fine)
    {
        EXPECT_LT(defects[0], previous_defects[0]);
        EXPECT_LT(defects[1], previous_defects[1]);
        for (std::size_t i = 0; i < defects.size(); ++i)
        {
            SCOPED_TRACE(run34_metrics[i]);
            EXPECT_LE(defects[i], Cell::controls().relative_tolerance);
        }
    }
}

TEST(EqmomOverlapTest, FittedStep14)
{
    using Cell = Run34Cell8273Fixture;
    const auto schema = Run29::make_schema();
    const auto initial = Cell::fitted(schema);
    ASSERT_TRUE(invert_eqmom_moments(schema, initial.moments).valid());
    auto controls = Cell::controls();
    controls.max_halvings = 0;
    const double duration = std::ldexp(Cell::duration, -12);
    const auto stages = [&](const CellSpeciesState& stocks, double time, double step)
    { return Cell::events(schema, stocks, time, step); };
    const auto interval = stages(initial.species, Cell::start, duration);
    const double end = Cell::start + duration, midpoint = std::midpoint(Cell::start, end);
    const auto full = advance_eqmom_population(schema, initial.species, initial.population, interval, controls.source);
    const auto first = advance_eqmom_population(schema, initial.species, initial.population,
        stages(initial.species, Cell::start, midpoint - Cell::start), controls.source);
    ASSERT_TRUE(full.accepted()) << full.diagnostic;
    ASSERT_TRUE(first.accepted()) << first.diagnostic;
    const auto mixed_right = advance_eqmom_population(schema, first.endpoint->species, first.endpoint->population,
        stages(first.endpoint->species, midpoint, end - midpoint), controls.source);
    ASSERT_TRUE(mixed_right.accepted()) << mixed_right.diagnostic;

    const auto mixed =
        Source::advance_substepped(schema, initial.species, initial.population, interval, controls, stages);
    EXPECT_EQ(mixed.status, Status::StepSizeExhausted) << mixed.diagnostic;
    EXPECT_TRUE(mixed.diagnostic.contains("Segment 1 slot 2 (Z)")) << mixed.diagnostic;
    EXPECT_TRUE(mixed.diagnostic.contains("forward kg")) << mixed.diagnostic;
    EXPECT_FALSE(mixed.endpoint);
    EXPECT_TRUE(mixed.replay.empty());

    const auto forward_kg = [](const EqmomPopulationAdvance& leg) { return leg.crossings.at(0).left_incidence.at(0); };
    const auto receiver_z = [&](const EqmomPopulationAdvance& leg)
    { return leg.endpoint->moments.segment(schema, 1)[2]; };
    const double mixed_kg_ratio = (forward_kg(first) + forward_kg(mixed_right)) / forward_kg(full);
    const double mixed_z_ratio = receiver_z(mixed_right) / receiver_z(full);
    near_source(mixed_kg_ratio, 1.2936558601241255, 5e-6);
    near_source(mixed_z_ratio, 1.3348097288969629, 5e-6);
    EXPECT_GT(relative_change(mixed_kg_ratio, 1.), controls.relative_tolerance);
    EXPECT_GT(relative_change(mixed_z_ratio, 1.), controls.relative_tolerance);

    Source::NativeMaterialSteps material;
    const auto separated = Source::advance_window_substepped(schema, initial.species, initial.population, interval,
        controls, stages, nullptr, nullptr, false, nullptr, &material);
    ASSERT_TRUE(separated.accepted()) << separated.diagnostic;
    EXPECT_EQ(separated.attempted_steps, 3u);
    EXPECT_EQ(separated.refinements, 0u);
    EXPECT_EQ(separated.crossing_refinements, 0u);
    ASSERT_EQ(separated.replay.size(), 2u);
    ASSERT_NO_FATAL_FAILURE(check_closed_window(schema, initial.species, separated, material));
    EXPECT_EQ(separated.replay.front()->predecessor_moments, initial.moments);
    EXPECT_EQ(separated.replay.front()->crossings.at(0).left_incidence, first.crossings.at(0).left_incidence);

    const double separated_kg_ratio = forward_kg(separated) / forward_kg(full);
    const double separated_z_ratio = receiver_z(separated) / receiver_z(full);
    near_source(separated_kg_ratio, .99984522535694165, 5e-6);
    near_source(separated_z_ratio, .99982177271706696, 5e-6);
    EXPECT_LT(relative_change(separated_kg_ratio, 1.), .001);
    EXPECT_LT(relative_change(separated_z_ratio, 1.), .001);
    RecordProperty("mixed_forward_kg_ratio", testing::PrintToString(mixed_kg_ratio));
    RecordProperty("mixed_receiver_z_ratio", testing::PrintToString(mixed_z_ratio));
    RecordProperty("separated_forward_kg_ratio", testing::PrintToString(separated_kg_ratio));
    RecordProperty("separated_receiver_z_ratio", testing::PrintToString(separated_z_ratio));

    const auto births = [](const EqmomSubstepReplayRecord& record)
    {
        std::vector<double> counts;
        for (const auto& allocation : record.allocations)
            if (allocation.kind == EqmomAllocationKind::Birth)
                counts.push_back(allocation.count);
        return counts;
    };
    const auto first_births = births(*separated.replay.front());
    ASSERT_FALSE(first_births.empty());
    EXPECT_EQ(first_births, births(*first.replay.front()));
    Sum born;
    for (const double count : first_births)
        born += count;
    near_source(born.value(), Cell::birth_rate * (midpoint - Cell::start), source_roundoff);
}
} // namespace
} // namespace SimpleFluid::Reacting::phase22_probes

namespace SimpleFluid::Reacting
{
namespace
{
namespace Window = eqmom_event_detail;
namespace Steps = eqmom_source_detail;

EqmomPopulationSchema window_schema(double overlap_start = .75)
{
    auto specs = chain_specs();
    specs[0].lower_mass_kg = 1. / 64;
    specs.back().upper_mass_kg = 27.;
    for (auto& spec : specs)
    {
        spec.kernel = EqmomKernelKind::Beta;
        spec.primary_nodes = 1;
    }
    const auto catalog = std::make_shared<const SpeciesCatalog>(std::vector<SpeciesDefinition>{
        {7, "A", 1., {{"A", 1}}, {Phase::Dissolved, Phase::Dispersed, Phase::Resolved}}});
    return {catalog, catalog->fingerprint(), "bubbles", PhaseBinding{}, 1., {{7, 1.}},
        make_eqmom_overlapping_segments(specs, {overlap_start, .75}), EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum,
        EqmomUpperBoundaryPolicy::FiniteOutletRequired,
        {.inversion = EqmomInversionVersion::StrictCentered, .packing = EqmomPackingVersion::NativeCubicBeta1}};
}

EqmomFilmValues constant_window_film(double, std::uint32_t, double equilibrium)
{
    return {1., 1., equilibrium};
}

EqmomEventBatch window_film(const EqmomPopulationSchema& schema, double equilibrium)
{
    auto events = batch(schema, 1.);
    events.film = EqmomImplicitFilm{7, 1., Steps::FrozenMassFilmLaw(constant_window_film, equilibrium)};
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    return events;
}

EqmomEventBatch window_birth(const EqmomPopulationSchema& schema, double threshold)
{
    auto events = window_film(schema, 64.);
    events.film->values = [](const auto&, auto) { return EqmomFilmValues{}; };
    events.birth_kernels.push_back(make_eqmom_beta_birth_for_mean_mass(schema, 2., .125,
        {EqmomBetaBirthWidthBasis::FractionOfNearestEndpointDistance, .001}, EqmomPhaseExchange::Dissolved));
    events.birth_equilibrium_mol_per_m3 = threshold;
    return events;
}

TEST(EqmomStrangTest, WindowRefitsNewbornsOnceAndRestartsFrozenFilmOnEachTrial)
{
    // A refreshed first half keeps its new kernel separate. The next
    // collision must consume that kernel exactly once through the aggregate.
    const auto base = window_schema(1.);
    auto cuts = std::vector<EqmomSegmentSpec>(base.segments().begin(), base.segments().end());
    cuts.front().lower_mass_kg = 0.;
    const EqmomPopulationSchema schema{std::make_shared<const SpeciesCatalog>(base.catalog()),
        base.catalog_fingerprint(), "bubbles", PhaseBinding{}, 1., {{7, 1.}}, cuts, EqmomLowerBoundaryPolicy::OpenZero,
        EqmomUpperBoundaryPolicy::FiniteOutletRequired, base.closure_versions()};
    const auto empty = coordinate_atom(schema, 0., 0.);
    auto events = window_birth(schema, 1.);
    events.birth_kernels.front() = make_eqmom_beta_birth_for_mean_mass(schema, 2., .125,
        {EqmomBetaBirthWidthBasis::FractionOfNearestEndpointDistance, .1}, EqmomPhaseExchange::Dissolved);
    events.duration_s = .5;
    Window::CohortCache cache;
    Window::WindowMeasure start, middle, finish;
    const auto first = Window::advance_trial(
        schema, empty.species, empty.population, events, {}, nullptr, false, {.measure = {&start, &middle, &cache}});
    ASSERT_TRUE(first.accepted()) << first.diagnostic;
    ASSERT_FALSE(middle.atoms.empty());
    const auto& born = *first.endpoint;
    auto split = events;
    split.start_time_s = .5;
    split.film->values = Steps::FrozenMassFilmLaw(+[](double, std::uint32_t) { return EqmomFilmValues{}; });
    split.breakup = EqmomBreakupLaw{[](double, auto) { return .01; }, {.01, .01, .01}, {}, {{.5, 1.}}};
    Window::FilmCoefficientReuse reuse(true);
    const auto second = Window::advance_trial(schema, born.species, born.population, split, {}, nullptr, false,
        {.film_reuse = &reuse, .measure = {&middle, &finish, &cache}});
    ASSERT_TRUE(second.accepted()) << second.diagnostic;
    ASSERT_EQ(second.replay.size(), 3u);
    EXPECT_EQ(second.replay.front()->predecessor_moments, born.moments);
    EXPECT_GT(second.replay.front()->breakup_count, 0.);
    EXPECT_GT(second.replay.back()->breakup_count, second.replay.front()->breakup_count);
    EXPECT_TRUE(finish.atoms.empty());
    EXPECT_TRUE(finish.bands.empty());
    EXPECT_EQ(finish.base, second.endpoint->moments);
    near_source(mass(schema, *second.endpoint), .25, source_roundoff);

    events.duration_s = 1.;
    const auto stages = [&](const CellSpeciesState&, double time, double) { return time == 0 ? events : split; };
    const auto result = Steps::advance_window_substepped(
        schema, empty.species, empty.population, events, {.relative_tolerance = .01}, stages);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    ASSERT_EQ(result.replay.size(), 4u);
    EXPECT_EQ(result.endpoint->moments, second.endpoint->moments);
    EXPECT_EQ(result.endpoint->species.amounts, second.endpoint->species.amounts);
    near_source(conditional_film_receipts(result).births.value(), 2., source_roundoff);
}

TEST(EqmomStrangTest, FilmOutletDoesNotAuthorizeAProductOutsideDispersedSupport)
{
    const auto schema = make_family({0., 1.});
    const auto input = dirac(schema, .75);
    auto events = window_film(schema, 64.);
    events.upper_outlet = EqmomPhaseExchange::BulkGas;
    events.coalescence.constant = .25;
    const auto failed = advance_eqmom_population(schema, input.species, input.population, events);
    EXPECT_EQ(failed.status, Status::SupportViolation);
    EXPECT_FALSE(failed.endpoint);
    EXPECT_TRUE(failed.replay.empty());

    events.coalescence = {};
    events.breakup = EqmomBreakupLaw{[](double, auto) { return .125; }, {.125}, {}, {{.5, 1.}}};
    events.film = window_film(schema, 63.5).film;
    const auto exit = advance_eqmom_population(schema, input.species, input.population, events);
    ASSERT_TRUE(exit.accepted()) << exit.diagnostic;
    ASSERT_EQ(exit.replay.size(), 3u);
    EXPECT_GT(exit.endpoint->population.number, 0.);
    const auto& species = exit.endpoint->species;
    const auto bulk = species.amount(schema.catalog(), 7, Phase::Resolved);
    EXPECT_GT(bulk, 0.);
    near_source(bulk + mass(schema, *exit.endpoint) + species.amount(schema.catalog(), 7, Phase::Dissolved), 64.75,
        source_roundoff);
}

Window::WindowMeasure window_atoms(const EqmomPopulationSchema& schema, double kg)
{
    return {{std::vector<double>(schema.total_moment_width())}, {{0, kg, .5}, {0, kg, .5}}};
}

TEST(EqmomOverlapTest, CenteredWindowBirthShapes)
{
    const auto schema = window_schema();
    const EqmomExpandedMoments vacuum{std::vector<double>(schema.total_moment_width())};
    const auto inverse = invert_eqmom_moments(schema, vacuum);
    const auto quadrature = build_eqmom_quadrature(schema, vacuum, inverse);
    const std::vector<double> moles{0.};
    const Window::Frozen frozen{moles, vacuum, inverse, quadrature, 0., 0.};
    const auto events = batch(schema, 1.);
    const EqmomSourceControls controls;
    Window::SourceWork work(schema, events, controls, frozen, false, nullptr, {});
    // The first coordinate maps x to kg = (1/4 + 3x/4)^3.
    const auto reference = [](double mean, double width)
    {
        Window::RawMoments raw{1.};
        for (unsigned k = 1; k < raw.size(); ++k)
            raw[k] = raw[k - 1] * (mean + (k - 1) * width) / (1 + (k - 1) * width);
        return std::pair{raw, (1 + 9 * mean + 27 * (raw[2] + raw[3])) / 64};
    };

    // These include Beta(2,2), the arcsine law and asymmetric endpoint singularities.
    for (const auto [mean, width] : {std::pair{.001, .00001}, {.999, .00001}, {.01, .0001}, {.99, .0001}, {.5, .25},
             {.5, 1.}, {.125, 1.}, {.375, 1.}, {.625, 1.}})
    {
        SCOPED_TRACE(testing::Message() << "mean=" << mean << " width=" << width);
        Window::CohortCache cache;
        Window::WindowMeasure start;
        for (const double m : {mean, std::nextafter(mean, 1.)})
        {
            const auto [expected, kg] = reference(m, width);
            Window::WindowMeasure end;
            work.measure = {&start, &end, &cache};
            try
            {
                Window::emit_cohort(work, 0, {1., m, kg, width}, expected, kg);
            }
            catch (const Window::Failure& failure)
            {
                FAIL() << failure.message;
            }
            ASSERT_EQ(end.atoms.size(), 32u);
            ASSERT_EQ(cache.entries.size(), m == mean ? 1u : 2u);
            const auto& rule = cache.entries.back().nodes;
            ASSERT_EQ(rule.size(), 32u);
            std::array<Sum, 4> raw;
            double previous = 0;
            for (std::size_t i = 0; i < rule.size(); ++i)
            {
                const auto& point = rule[i];
                EXPECT_GT(point.local, previous);
                EXPECT_LT(point.local, 1.);
                EXPECT_GT(point.weight, 0.);
                if (m == .5 && width == 1.)
                {
                    // Analytic arcsine quantiles are sin²(j pi / 32).
                    const auto edge = [](std::size_t j)
                    {
                        const auto y = std::sin(j * std::numbers::pi / 32);
                        return y * y;
                    };
                    EXPECT_GT(point.local, edge(i / 2));
                    EXPECT_LT(point.local, edge(i / 2 + 1));
                }
                previous = point.local;
                double power = point.weight;
                for (auto& moment : raw)
                {
                    moment += power;
                    power *= point.local;
                }
                if (m != mean)
                {
                    const auto& original = cache.entries.front().nodes[i];
                    near_source(point.local, original.local, 1e-11);
                    near_source(point.weight, original.weight, 1e-11);
                }
            }
            for (std::size_t k = 0; k < raw.size(); ++k)
                near_source(raw[k].value(), expected[k], source_roundoff);
            Sum mass;
            for (const auto& atom : end.atoms)
                mass += atom.weight * atom.mass_kg;
            near_source(mass.value(), kg, 64 * std::numeric_limits<double>::epsilon());
        }
    }

    // A large symmetric width places the first quantile below the
    // binary64 lattice. Reject it without publishing a partial rule.
    Window::CohortCache cache;
    Window::WindowMeasure start, end;
    work.measure = {&start, &end, &cache};
    try
    {
        const auto [expected, kg] = reference(.5, 200.);
        Window::emit_cohort(work, 0, {1., .5, kg, 200.}, expected, kg);
        FAIL() << "unrepresentable panel was accepted";
    }
    catch (const Window::Failure& failure)
    {
        EXPECT_EQ(failure.status, Status::IntegrationFailure);
    }
    EXPECT_TRUE(cache.entries.empty());
    EXPECT_TRUE(end.atoms.empty());
}

TEST(EqmomOverlapTest, WindowBirthProjection)
{
    const auto schema = window_schema();
    const auto empty = coordinate_atom(schema, 0., 0.);
    Window::CohortCache cache;
    Window::WindowMeasure start, end;
    for (const double threshold : {65., 63.875, 63.})
    {
        auto events = window_birth(schema, threshold);
        int samples = 0;
        events.film->values = [&](const EqmomSecondaryPoint& point, auto)
        {
            samples += point.is_dirac;
            return EqmomFilmValues{};
        };
        const auto result = Window::advance_trial(
            schema, empty.species, empty.population, events, {}, nullptr, false, {.measure = {&start, &end, &cache}});
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        EXPECT_EQ(samples, 0);
        const double count = threshold > 64 ? 0 : threshold == 63.875 ? 1 : 2;
        EXPECT_EQ(end.atoms.size(), count ? 32u : 0u);
        EXPECT_TRUE(std::ranges::all_of(end.base.moments, [](double value) { return value == 0; }));
        near_source(result.endpoint->population.number, count, source_roundoff);
        near_source(mass(schema, *result.endpoint), .125 * count, source_roundoff);
        const auto& birth = events.birth_kernels.front().rate;
        std::array<Sum, 4> raw;
        Sum kg;
        double prior = 0;
        for (const auto& atom : end.atoms)
        {
            EXPECT_EQ(atom.segment, 0u);
            EXPECT_GT(atom.weight, 0.);
            const auto x = (std::cbrt(atom.mass_kg) - .25) / .75;
            EXPECT_GT(x, prior);
            EXPECT_LT(x, 1.);
            prior = x;
            double term = atom.weight;
            for (auto& moment : raw)
            {
                moment += term;
                term *= x;
            }
            kg += atom.weight * atom.mass_kg;
        }
        double expected = count;
        for (unsigned k = 0; k < raw.size(); ++k)
        {
            near_source(raw[k].value(), expected, source_roundoff);
            expected *= (birth.local_mean + k * birth.width) / (1 + k * birth.width);
        }
        near_source(kg.value(), .125 * count, 64 * std::numeric_limits<double>::epsilon());
        Window::WindowMeasure next;
        events.birth_kernels.front().rate.weight = 0.;
        const auto second = Window::advance_trial(schema, result.endpoint->species, result.endpoint->population, events,
            {}, nullptr, false, {.measure = {&end, &next, &cache}});
        ASSERT_TRUE(second.accepted()) << second.diagnostic;
        EXPECT_EQ(next.atoms, end.atoms);
        EXPECT_EQ(samples, count ? 32 : 0);
        EXPECT_EQ(second.endpoint->moments, result.endpoint->moments);
    }
    EXPECT_EQ(cache.entries.size(), 1u);

    // Equal labels and exact mass bits may share a trajectory. Verify the
    // exact dyadic expansion, including a gap larger than one significand.
    auto packets = window_atoms(schema, .125);
    packets.atoms.push_back({0, .125, 0x1p-123});
    packets.atoms.push_back({0, std::nextafter(.125, 1.), .25});
    packets.atoms.push_back({1, .125, .25});
    Window::coalesce_cohorts(packets, cache);
    ASSERT_EQ(packets.atoms.size(), 4u);
    EXPECT_EQ(packets.atoms[0].weight, 1.);
    EXPECT_EQ(packets.atoms[1].weight, 0x1p-123);
    EXPECT_EQ(packets.atoms[2].mass_kg, std::nextafter(.125, 1.));
    EXPECT_EQ(packets.atoms[3].segment, 1u);
}

TEST(EqmomOverlapTest, WindowBirthProjectionResolvesBandBeyondLastNode)
{
    // Uniform in cube root on [.25, 1]. Even the rightmost of the 32
    // Gauss points misses the entire swept interval for this narrow join.
    constexpr double edge = .999, delta = .005, target = (1. - 1. / 256) / 3;
    const auto schema = window_schema(edge);
    const auto empty = coordinate_atom(schema, 0., 0.);
    auto birth = window_birth(schema, 1.);
    birth.birth_kernels = {make_eqmom_beta_birth_for_mean_mass(
        schema, 1., target, {EqmomBetaBirthWidthBasis::AbsoluteLocal, .5}, EqmomPhaseExchange::Dissolved)};
    Window::WindowMeasure start, fresh, end;
    Window::CohortCache cache;
    const auto first = Window::advance_trial(
        schema, empty.species, empty.population, birth, {}, nullptr, false, {.measure = {&start, &fresh, &cache}});
    ASSERT_TRUE(first.accepted()) << first.diagnostic;
    ASSERT_EQ(fresh.atoms.size(), 32u);
    ASSERT_EQ(fresh.bands.size(), 1u);
    EXPECT_LT(fresh.atoms.back().mass_kg + delta, physical_cube(edge));
    const auto move = window_film(schema, 64. - target - 2 * delta);
    const auto crossed = Window::advance_trial(schema, first.endpoint->species, first.endpoint->population, move, {},
        nullptr, false, {.measure = {&fresh, &end, &cache}});
    ASSERT_TRUE(crossed.accepted()) << crossed.diagnostic;
    const auto lower = std::cbrt(physical_cube(edge) - delta), upper = std::cbrt(1. - delta);
    // This displacement exceeds the band width. Everyone starting above
    // upper leaves the donor and the partial interval starts below the band.
    const auto partial = boost::math::quadrature::gauss<double, 30>::integrate(
        [&](double x)
        {
            const auto t = (std::cbrt(physical_cube(x) + delta) - edge) / (1 - edge);
            return t * t * (3 - 2 * t);
        },
        lower, upper);
    const double expected = (1. - upper + partial) / .75;
    near_source(crossed.crossings.front().forward_count, expected, 2e-9);
    near_source(crossed.endpoint->moments.segment(schema, 1).front(), expected, 2e-9);
    EXPECT_TRUE(end.bands.empty());
    EXPECT_TRUE(std::ranges::all_of(end.base.moments, [](double value) { return value == 0.; }));
    EXPECT_TRUE(std::ranges::any_of(end.atoms, [](const auto& atom) { return atom.segment == 1; }));
}

TEST(EqmomOverlapTest, WindowRoutes)
{
    const auto schema = window_schema();
    constexpr double before = .125, after = physical_cube(.875), growth = after - before;
    const auto input = coordinate_atom(schema, 1., before);
    auto start = window_atoms(schema, before);
    Window::WindowMeasure end, next;
    Window::CohortCache cache;
    const auto apply = [&](const EqmomEventBatch& events, double floor = 0.)
    {
        return Window::advance_trial(schema, input.species, input.population, events,
            {.minimum_overlap_transfer_mass_kg = floor}, nullptr, false, {.measure = {&start, &end, &cache, true}});
    };
    const auto stationary = apply(window_film(schema, 64.));
    ASSERT_TRUE(stationary.accepted()) << stationary.diagnostic;
    EXPECT_EQ(stationary.endpoint->population.shape, input.population.shape);
    EXPECT_EQ(end.atoms.size(), 1u);
    EXPECT_EQ(end.atoms.front().weight, 1.);
    EXPECT_EQ(end.atoms.front().mass_kg, before);
    const auto move = window_film(schema, 64. - 2 * growth);
    const auto retained = apply(move, .9);
    ASSERT_TRUE(retained.accepted()) << retained.diagnostic;
    EXPECT_EQ(retained.crossings[0].forward_count, 0.);
    // Each atom has post-film kg below .5. The donor sum exceeds it.
    const auto crossed = apply(move, .5);
    ASSERT_TRUE(crossed.accepted()) << crossed.diagnostic;
    const auto& join = crossed.crossings.front();
    near_source(join.forward_count, .5, source_roundoff);
    near_source(join.left_incidence.front(), .5 * conditional_crossing_kg(.75, 1., .5, .875), source_roundoff);
    EXPECT_EQ(join.backward_count, 0.);
    EXPECT_EQ(end.atoms.size(), 2u);
    EXPECT_TRUE(std::ranges::all_of(end.base.moments, [](double value) { return value == 0; }));
    auto reverse = window_film(schema, 64. + growth);
    const auto reversed = Window::advance_trial(schema, crossed.endpoint->species, crossed.endpoint->population,
        reverse, {}, nullptr, false, {.measure = {&end, &next, &cache}});
    ASSERT_TRUE(reversed.accepted()) << reversed.diagnostic;
    near_source(reversed.crossings.front().backward_count, join.forward_count, source_roundoff);
    near_source(reversed.crossings.front().right_incidence.front(), join.left_incidence.front(), source_roundoff);
    near_source(mass(schema, *reversed.endpoint), before, source_roundoff);
    EXPECT_TRUE(std::ranges::all_of(next.atoms, [](auto atom) { return atom.segment == 0; }));

    const auto bypass = apply(window_film(schema, 64. - 2 * (12. - before)));
    ASSERT_TRUE(bypass.accepted()) << bypass.diagnostic;
    ASSERT_EQ(end.atoms.size(), 1u);
    EXPECT_EQ(end.atoms.front().segment, 2u);
    for (unsigned j = 0; j < 2; ++j)
    {
        const auto upper = double(j + 1);
        EXPECT_EQ(bypass.crossings[j].forward_count, 1.);
        near_source(bypass.crossings[j].left_incidence.front(),
            conditional_crossing_kg(.75 * upper, upper, .5, std::cbrt(12.)), source_roundoff);
    }
    auto overflow = window_film(schema, 64. - 2 * (30. - before));
    EXPECT_EQ(apply(overflow).status, Status::MissingBoundaryOutlet);
    overflow.upper_outlet = EqmomReservoirExchange{"overflow"};
    const auto upper = apply(overflow);
    ASSERT_TRUE(upper.accepted()) << upper.diagnostic;
    EXPECT_TRUE(end.atoms.empty());
    EXPECT_EQ(upper.endpoint->population.number, 0.);
    const auto lower = apply(window_film(schema, 64. + 2 * before - .0078125));
    ASSERT_TRUE(lower.accepted()) << lower.diagnostic;
    EXPECT_TRUE(end.atoms.empty());
    EXPECT_EQ(lower.endpoint->species.amount(schema.catalog(), 7, Phase::Dissolved), 64. + before);
    EXPECT_EQ(lower.endpoint->population.number, 0.);
    // The jump at the positive lower cut leaves no zero of the residual.
    EXPECT_EQ(apply(window_film(schema, 64. + 2 * before - 1.5 / 64)).status, Status::IntegrationFailure);
    auto illegal = move;
    illegal.disappearance = EqmomDisappearanceLaw{[](double, auto) { return .1; }, {.1, .1, .1}};
    EXPECT_EQ(apply(illegal).status, Status::InvalidInput);
    const auto idle = apply(batch(schema, 1.));
    ASSERT_TRUE(idle.accepted()) << idle.diagnostic;
    EXPECT_EQ(end.atoms, start.atoms);
    // Every incompatible batch starts once from the aggregate.
    for (unsigned kind = 0; kind < 5; ++kind)
    {
        auto events = batch(schema, 1.);
        switch (kind)
        {
            case 0:
                events.birth_atoms.push_back({1., before, EqmomPhaseExchange::Dissolved});
                break;
            case 1:
                events.birth_kernels = window_birth(schema, 0.).birth_kernels;
                break;
            case 2:
                events.coalescence.constant = .1;
                break;
            case 3:
                events.breakup = EqmomBreakupLaw{[](double, auto) { return .1; }, {.1, .1, .1}, {}, {{.5, 1.}}};
                break;
            default:
                events.disappearance = EqmomDisappearanceLaw{[](double, auto) { return .1; }, {.1, .1, .1}};
                break;
        }
        const auto reference = advance_eqmom_population(schema, input.species, input.population, events);
        const auto result = apply(events);
        ASSERT_TRUE(reference.accepted()) << reference.diagnostic;
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        EXPECT_TRUE(end.atoms.empty());
        EXPECT_EQ(end.base, reference.endpoint->moments);
        EXPECT_EQ(result.endpoint->species.amounts, reference.endpoint->species.amounts);
        EXPECT_EQ(start.atoms.size(), 2u);
    }
}

TEST(EqmomProvisionalReplay, ChronologicalCohortsKeepCertifiedIdsAndCatchALateSplit)
{
    const auto schema = window_schema();
    const auto input = coordinate_atom(schema, 0., 0.);
    auto events = window_birth(schema, 1.);
    events.substep_id = 100;
    const EqmomSubstepControls controls{.relative_tolerance = .02, .absolute_moment_tolerance = 0., .max_halvings = 4};
    Steps::SubstepSchedule schedule{{2, 3}};
    Steps::ReplayControl replay{.trace = true};
    std::vector<std::pair<double, double>> calls;
    bool late = false;
    const auto stages = [&](const CellSpeciesState&, double start, double duration)
    {
        calls.emplace_back(start, duration);
        auto stage = events;
        // Only the omitted right estimator sees this late change. Neither
        // the endpoints nor the chronological grid detect it on their own.
        if (late && start == .5 && duration == .5)
            stage.birth_kernels.front().rate.weight *= 2;
        return stage;
    };
    const auto run = [&](Steps::BoussinesqSourceReceipts* compact = nullptr)
    {
        calls.clear();
        return Steps::advance_window_substepped(schema, input.species, input.population, events, controls, stages,
            &schedule, nullptr, false, compact, nullptr, RulePolicy::KernelAdapted, nullptr, &replay);
    };
    const auto certified = run();
    ASSERT_TRUE(certified.accepted()) << certified.diagnostic;
    EXPECT_EQ(calls.size(), 6u);
    EXPECT_EQ(replay.skipped, 0u);
    EXPECT_EQ(replay.leaf, 0u);
    ASSERT_EQ(certified.replay.size(), 4u);
    Steps::BoussinesqSourceReceipts reference;
    ASSERT_TRUE(run(&reference).accepted());
    late = true;
    replay.provisional = true;
    const auto provisional = run();
    ASSERT_TRUE(provisional.accepted()) << provisional.diagnostic;
    EXPECT_EQ(calls, (std::vector<std::pair<double, double>>{{0., .25}, {.25, .25}, {.5, .25}, {.75, .25}}));
    EXPECT_EQ(provisional.attempted_steps, 4u);
    EXPECT_EQ(replay.skipped, 2u);
    EXPECT_EQ(schedule.leaves, (std::vector<std::uint32_t>{2, 3}));
    EXPECT_EQ(provisional.endpoint->moments, certified.endpoint->moments);
    EXPECT_EQ(provisional.endpoint->species.amounts, certified.endpoint->species.amounts);
    EXPECT_EQ(provisional.endpoint->species.dispersedPopulations.front().amounts,
        certified.endpoint->species.dispersedPopulations.front().amounts);
    ASSERT_EQ(provisional.replay.size(), certified.replay.size());
    constexpr std::array ids{101u, 102u, 104u, 105u};
    for (std::size_t i = 0; i < ids.size(); ++i)
    {
        const auto& a = *provisional.replay[i];
        const auto& b = *certified.replay[i];
        EXPECT_EQ(a.substep_id, b.substep_id);
        EXPECT_EQ(a.substep_id, ids[i]);
        EXPECT_EQ(a.predecessor_moments, b.predecessor_moments);
        EXPECT_EQ(a.successor_moments, b.successor_moments);
        EXPECT_EQ(a.signed_moment_change, b.signed_moment_change);
        ASSERT_EQ(a.allocations.size(), b.allocations.size());
        for (std::size_t j = 0; j < a.allocations.size(); ++j)
        {
            EXPECT_EQ(a.allocations[j].kind, b.allocations[j].kind);
            EXPECT_EQ(a.allocations[j].count, b.allocations[j].count);
            EXPECT_EQ(a.allocations[j].product_mass_kg, b.allocations[j].product_mass_kg);
            EXPECT_EQ(a.allocations[j].family_mole_change, b.allocations[j].family_mole_change);
        }
    }
    Steps::BoussinesqSourceReceipts compact;
    ASSERT_TRUE(run(&compact).accepted());
    EXPECT_EQ(compact.exchanges, reference.exchanges);
    EXPECT_EQ(compact.lower_exit_count, reference.lower_exit_count);
    EXPECT_EQ(compact.substeps, reference.substeps);
    replay.provisional = false;
    const auto refined = run();
    ASSERT_TRUE(refined.accepted()) << refined.diagnostic;
    EXPECT_EQ(refined.refinements, 1u);
    EXPECT_EQ(schedule.leaves, (std::vector<std::uint32_t>{2, 6, 7}));
    EXPECT_EQ(replay.leaf, 3u);
    EXPECT_STREQ(replay.reason, "moment");
    EXPECT_EQ(replay.segment, 0u);
    EXPECT_NEAR(replay.ratio, (1. / 3.) / controls.relative_tolerance, 1e-11);
    EXPECT_EQ(replay.skipped, 0u);
    const auto verification = run();
    ASSERT_TRUE(verification.accepted());
    EXPECT_EQ(replay.leaf, 0u);
    EXPECT_EQ(verification.refinements, 0u);
    EXPECT_EQ(verification.endpoint->moments, refined.endpoint->moments);
}

TEST(EqmomProvisionalReplay, ColdTreeIsCertifiedAndFailedHalfDoesNotRefineOrPublish)
{
    const auto schema = window_schema();
    const auto input = coordinate_atom(schema, 0., 0.);
    const auto events = window_birth(schema, 1.);
    Steps::SubstepSchedule schedule;
    Steps::ReplayControl replay{.provisional = true, .trace = true};
    Steps::BoussinesqSourceReceipts receipts;
    const auto run = [&](double bad_duration)
    {
        return Steps::advance_window_substepped(
            schema, input.species, input.population, events,
            {.relative_tolerance = .02, .absolute_moment_tolerance = 0., .max_halvings = 4},
            [&](const CellSpeciesState&, double start, double duration)
            {
                if (start != .5 || (duration != bad_duration && !(bad_duration == .5 && duration == .25)))
                    return events;
                auto unavailable = batch(schema, duration);
                unavailable.birth_atoms = {{4096., .125, EqmomPhaseExchange::Dissolved}};
                return unavailable;
            },
            &schedule, nullptr, false, &receipts, nullptr, RulePolicy::KernelAdapted, nullptr, &replay);
    };
    const auto cold = run(0.);
    ASSERT_TRUE(cold.accepted()) << cold.diagnostic;
    EXPECT_EQ(cold.attempted_steps, 3u);
    EXPECT_EQ(replay.skipped, 0u);
    schedule.leaves = {2, 3};
    const auto before = receipts;
    const auto rejected = run(.25);
    EXPECT_EQ(rejected.status, Status::SpeciesDonorOverdraw) << rejected.diagnostic;
    EXPECT_FALSE(rejected.endpoint);
    EXPECT_EQ(rejected.refinements, 0u);
    EXPECT_EQ(replay.skipped, 2u);
    EXPECT_EQ(schedule.leaves, (std::vector<std::uint32_t>{2, 3}));
    EXPECT_EQ(receipts.exchanges, before.exchanges);
    EXPECT_EQ(receipts.substeps, before.substeps);
    replay.provisional = false;
    Steps::LeafWatch watch;
    watch.nodes = {3};
    replay.watch = &watch;
    const auto refined = run(.5);
    ASSERT_TRUE(refined.accepted()) << refined.diagnostic;
    EXPECT_EQ(replay.leaf, 3u);
    EXPECT_FALSE(replay.diagnostic.empty());
    EXPECT_EQ(replay.diagnostic, rejected.diagnostic);
    ASSERT_EQ(watch.records.size(), 3u);
    EXPECT_TRUE(watch.records[0].starts_with("node=3 "));
    EXPECT_NE(watch.records[0].find("full_diagnostic="), std::string::npos);
    EXPECT_NE(watch.records[1].find("midpoint{atoms="), std::string::npos);
    EXPECT_NE(replay.children.find("child={node=6 reason=full"), std::string::npos);
    EXPECT_NE(replay.children.find(replay.diagnostic), std::string::npos);
    EXPECT_TRUE(watch.records[1].starts_with("node=6 "));
    EXPECT_TRUE(watch.records[2].starts_with("node=7 "));
    EXPECT_NE(watch.records[2].find("err_over_rtol="), std::string::npos);
    EXPECT_NE(watch.records[2].find("(0x"), std::string::npos);
    EXPECT_STREQ(replay.reason, "full");
    EXPECT_EQ(replay.status, Status::SpeciesDonorOverdraw);
    EXPECT_EQ(schedule.leaves, (std::vector<std::uint32_t>{2, 12, 13, 7}));
}

TEST(EqmomOverlapTest, WindowChronology)
{
    const auto schema = window_schema();
    const auto input = coordinate_atom(schema, 0., 0.);
    const auto events = window_birth(schema, 1.);
    Steps::SubstepSchedule schedule{{2, 3}};
    Steps::NativeMaterialSteps journal;
    EqmomSubstepControls controls{.relative_tolerance = .02, .absolute_moment_tolerance = 0., .max_halvings = 4};
    std::size_t calls = 0;
    const auto stages = [&](const CellSpeciesState&, double time, double h)
    {
        ++calls;
        auto stage = events;
        // Only the full right candidate has this large debit. The children
        // are evaluated on the undamaged left history.
        if (time == .5 && h == .5)
            stage.birth_kernels[0].rate.weight *= 2;
        return stage;
    };
    const auto run = [&]
    {
        return Steps::advance_window_substepped(schema, input.species, input.population, events, controls, stages,
            &schedule, nullptr, false, nullptr, &journal);
    };
    const auto result = run();
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    EXPECT_EQ(calls, 12u);
    EXPECT_EQ(result.attempted_steps, calls);
    EXPECT_EQ(result.refinements, 1u);
    EXPECT_EQ(schedule.leaves, (std::vector<std::uint32_t>{2, 6, 7}));
    ASSERT_EQ(result.replay.size(), 6u);
    ASSERT_EQ(result.replay.size(), journal.size());
    near_source(result.endpoint->population.number, 2., source_roundoff);
    near_source(mass(schema, *result.endpoint), .25, source_roundoff);
    double t = 0;
    for (std::size_t j = 0; j < journal.size(); ++j)
    {
        const auto& record = *result.replay[j];
        EXPECT_EQ(record.start_time_s, t);
        t += record.duration_s;
        if (j)
            EXPECT_EQ(record.predecessor_moments, result.replay[j - 1]->successor_moments);
        for (std::size_t k = 0; k < record.signed_moment_change.moments.size(); ++k)
            near_source(record.predecessor_moments.moments[k] + record.signed_moment_change.moments[k],
                record.successor_moments.moments[k], source_roundoff);
        for (unsigned k = 0; k < 2; ++k)
            EXPECT_EQ(journal[j].family[0].change[k], -journal[j].dissolved[0].change[k]);
    }
    EXPECT_EQ(t, 1.);
    calls = 0;
    const auto replay = run();
    ASSERT_TRUE(replay.accepted()) << replay.diagnostic;
    EXPECT_EQ(calls, 9u);
    EXPECT_EQ(result.endpoint->moments, replay.endpoint->moments);
    EXPECT_EQ(result.endpoint->species.amounts, replay.endpoint->species.amounts);
    for (std::size_t j = 0; j < journal.size(); ++j)
        EXPECT_EQ(result.replay[j]->signed_moment_change, replay.replay[j]->signed_moment_change);
    const auto saved = schedule;
    Steps::BoussinesqSourceReceipts compact;
    compact.substeps = 77;
    const auto failed = Steps::advance_window_substepped(
        schema, input.species, input.population, events, controls,
        [&](const auto&, double t, double)
        {
            auto stage = events;
            if (t >= .75)
                stage.film->liquid_volume_m3 = -1.;
            return stage;
        },
        &schedule, nullptr, false, &compact, &journal);
    EXPECT_EQ(failed.status, Status::InvalidInput);
    EXPECT_EQ(compact.substeps, 77u);
    EXPECT_EQ(journal.size(), 6u);
    EXPECT_EQ(schedule, saved);
    EXPECT_FALSE(failed.endpoint);
    EXPECT_TRUE(failed.replay.empty());

    // Identical compact stocks can describe either a base Dirac or two
    // positive packets. A borrowed aggregate must not decide which law runs.
    const auto atom = coordinate_atom(schema, 1., .125);
    Window::CohortCache cache;
    auto split = window_atoms(schema, .125);
    auto single = split;
    single.atoms = {{0, .125, 1.}};
    Window::WindowMeasure end;
    std::optional<Window::ClosureStorage> shared;
    auto film = window_film(schema, 64.);
    film.film->values = [](const auto& p, auto) { return EqmomFilmValues{1., 1., 64. - p.weight * .125}; };
    const auto trial = [&](const auto& start)
    {
        return Window::advance_trial(schema, atom.species, atom.population, film, {}, nullptr, false,
            {.shared = &shared, .measure = {&start, &end, &cache}});
    };
    // A stationary frozen law in a refreshable window cannot erase
    // distinctions which the next callback may observe.
    Window::WindowMeasure kept;
    const auto identity = Window::advance_trial(schema, atom.species, atom.population, window_film(schema, 64.), {},
        nullptr, false, {.measure = {&split, &kept, &cache}});
    ASSERT_TRUE(identity.accepted()) << identity.diagnostic;
    ASSERT_EQ(kept.atoms, split.atoms);
    const auto a = trial(kept), b = trial(single);
    ASSERT_TRUE(a.accepted()) << a.diagnostic;
    ASSERT_TRUE(b.accepted()) << b.diagnostic;
    near_source(mass(schema, *a.endpoint), .125 + .03125, source_roundoff);
    near_source(mass(schema, *b.endpoint), .125 + .0625, source_roundoff);
}

TEST(EqmomOverlapTest, FailedLeafWitness)
{
    const auto schema = window_schema();
    const auto pre = coordinate_atom(schema, 1., .125);
    EqmomSubstepControls controls{.relative_tolerance = .02, .absolute_moment_tolerance = 0., .max_halvings = 0};
    auto events = window_film(schema, 64. - 2 * (physical_cube(.875) - .125));
    events.substep_id = 9;
    std::size_t calls = 0;
    const auto run = [&]
    {
        calls = 0;
        return Steps::advance_window_substepped(schema, pre.species, pre.population, events, controls,
            [&](const auto&, double, double)
            {
                ++calls;
                return events;
            });
    };
    using Cell = phase22_probes::Run34Cell8273Fixture;
    const auto family = Run29Cell24048::make_schema();
    const auto seed = Cell::fitted(family);
    auto interval = Cell::events(family, seed.species, Cell::start, std::ldexp(Cell::duration, -12));
    interval.substep_id = 9;
    auto strict = Cell::controls();
    strict.max_halvings = 0;
    strict.relative_tolerance = 1e-5;
    Steps::BoussinesqSourceReceipts sentinel;
    sentinel.substeps = 13;
    const auto comparison = Steps::advance_window_substepped(
        family, seed.species, seed.population, interval, strict,
        [&](const auto& state, double time, double step)
        {
            ++calls;
            return Cell::events(family, state, time, step);
        },
        nullptr, nullptr, false, &sentinel);
    EXPECT_EQ(comparison.status, Status::StepSizeExhausted) << comparison.diagnostic;
    EXPECT_EQ(calls, 3u);
    EXPECT_EQ(sentinel.substeps, 13u);
    for (const auto key : {"Comparison failed", "moment index", "gross crossing", "leaf_v1 fingerprint=", "step=9",
             "node=1 depth=0", "full{id=9", "left{id=10", "right{id=11", "alpha=", "beta=", "aggregate=", "base=",
             "atoms=32", "D_before=", "retention=", "gross=", "groups=", "births=", "maximum="})
        EXPECT_TRUE(comparison.diagnostic.contains(key)) << key << " " << comparison.diagnostic;
    events.film.reset();
    events.disappearance = EqmomDisappearanceLaw{[](double, auto) { return 3.; }, {3., 3., 3.}};
    const auto rejected = run();
    EXPECT_EQ(rejected.status, Status::StepSizeExhausted);
    EXPECT_EQ(calls, 2u);
    EXPECT_TRUE(rejected.diagnostic.contains("Full step rejected with CountDonorOverdraw")) << rejected.diagnostic;
    EXPECT_TRUE(rejected.diagnostic.contains("right=missing end=missing")) << rejected.diagnostic;
    ASSERT_TRUE(rejected.shortfall);
    EXPECT_EQ(rejected.shortfall->requested, 3.);
    EXPECT_EQ(rejected.shortfall->available, 1.);
    events = window_film(schema, 64.);
    const auto accepted = run();
    ASSERT_TRUE(accepted.accepted()) << accepted.diagnostic;
    EXPECT_EQ(calls, 3u);
    EXPECT_TRUE(accepted.diagnostic.empty());
}
} // namespace
} // namespace SimpleFluid::Reacting

namespace SimpleFluid::Reacting::phase22_probes
{
namespace
{
// Run 35, Step 9, geometry cell 24476 (rank 2, owned index 8341).
// Stocks and frozen film inputs are from the captured corrector tasks.
struct Run35Corrector
{
    int iteration;
    double temperature, tension, diffusivity, liquid_volume, dissolved, equilibrium;
    double birth_rate, birth_mass, birth_mean, birth_width;
    std::array<double, 7> liquid;

    static constexpr double start = .0222, duration = .0001;
    static constexpr double bulk_volume = 4.192181102767173e-07, density = 1512.8808022023497;

    EqmomEventBatch events(
        const EqmomPopulationSchema& schema, const CellSpeciesState& stocks, double t, double h) const
    {
        auto result = batch(schema, h);
        result.step_id = 8;
        result.start_time_s = t;
        result.bulk_volume_m3 = bulk_volume;
        result.lower_outlet = EqmomPhaseExchange::Dissolved;
        result.film = EqmomImplicitFilm{Run29::hydrogen, captured_liquid_volume(schema, stocks, density),
            Source::FrozenMassFilmLaw(captured_film, temperature, tension, diffusivity, density)};
        result.birth_equilibrium_mol_per_m3 = equilibrium;
        result.birth_kernels.push_back(
            {0, {birth_rate, birth_mean, birth_mass, birth_width}, EqmomPhaseExchange::Dissolved, birth_mass});
        return result;
    }
};

constexpr std::array run35_correctors{
    Run35Corrector{29, 332.5946932596164, .07102458530027536, 1.0025504209179396e-08, 4.190112179824447e-07,
        8.826359773778447e-06, 21.029733851546244, 350756901900823.7, 2.2769611259807243e-21, .045475461742287206,
        .0004547546174228721,
        {.019827166269674616, 0., 8.826359773778447e-06, .0015794446024674494, .005958337492453681,
            6.762587763169313e-05, .0006022832154213028}},
    Run35Corrector{30, 332.5946932596165, .07102458530027535, 1.0025504209179416e-08, 4.1901121798242503e-07,
        8.826359773778033e-06, 21.029733851546222, 350756901900823.25, 2.276961125980727e-21, .04547546174228724,
        .0004547546174228724,
        {.019827166269673686, 0., 8.826359773778033e-06, .0015794446024673754, .005958337492453402,
            6.762587763168995e-05, .0006022832154212745}}};

// The 50-digit incomplete-Beta calculation gave the same
// rounded unit weights for both captured binary64 parameter pairs.
constexpr std::array run35_oracle_weights{.013776227606620953, .048723772393379043, .0286325686415424,
    .0338674313584576, .02989845098037194, .032601549019628057, .030428001601710025, .032071998398289975,
    .030730743475557046, .03176925652444295, .030937185678679976, .031562814321320028, .031097400731042526,
    .031402599268957478, .031236263487992088, .031263736512007909, .031369643578153347, .031130356421846656,
    .03151122035481594, .03098877964518406, .031677385914542645, .030822614085457355, .031894352961146601,
    .030605647038853403, .032215305741516154, .030284694258483846, .032779028854266042, .029720971145733962,
    .034126360102409929, .028373639897590071, .050206446359340129, .012293553640659871};

TEST(EqmomOverlapTest, Run35Cell24476AdjacentCorrectorsKeepNewbornWeightsAndExitIdentities)
{
    const auto schema = Run29::make_schema();
    const auto controls = Run34Cell8273Fixture::controls();
    const Source::SubstepSchedule inherited{{4, 10, 44, 45, 23, 48, 49, 50, 51, 104, 105, 53, 27, 28, 29, 30, 31}};
    constexpr std::size_t nodes = run35_oracle_weights.size();
    std::array<std::vector<std::pair<std::size_t, std::size_t>>, run35_correctors.size()> exits;
    std::array<std::vector<std::size_t>, run35_correctors.size()> survivors;
    std::array<std::array<double, 6>, run35_correctors.size()> metrics{};
    double maximum_weight_error = 0.;
    for (std::size_t i = 0; i < run35_correctors.size(); ++i)
    {
        const auto& input = run35_correctors[i];
        SCOPED_TRACE(input.iteration);
        auto initial = Run29::stocks(schema, input.dissolved, 0.);
        std::ranges::copy(input.liquid, initial.amounts.begin());
        const EqmomPopulationState vacuum{0., {std::vector<double>(schema.extra_scalar_count()), 0, 0}};
        auto schedule = inherited;
        const auto stages = [&](const CellSpeciesState& stocks, double t, double h)
        { return input.events(schema, stocks, t, h); };
        const auto interval = stages(initial, Run35Corrector::start, Run35Corrector::duration);
        near_source(interval.film->liquid_volume_m3, input.liquid_volume, 16 * std::numeric_limits<double>::epsilon());
        Source::NativeMaterialSteps material;
        const auto window = Source::advance_window_substepped(
            schema, initial, vacuum, interval, controls, stages, &schedule, nullptr, false, nullptr, &material);
        ASSERT_TRUE(window.accepted()) << window.diagnostic;
        EXPECT_EQ(schedule, inherited);
        EXPECT_EQ(window.attempted_steps, 51u);
        ASSERT_EQ(window.replay.size(), 34u);
        ASSERT_NO_FATAL_FAILURE(check_closed_window(schema, initial, window, material));

        // Replay the accepted halves with an inspectable cache and tag packets
        // by emission stage and node. The refreshed law retains emission order.
        EqmomPopulationEndpoint endpoint{initial, vacuum, window.replay.front()->predecessor_moments, {}};
        Events::WindowMeasure measure{endpoint.moments, {}};
        Events::CohortCache cache;
        std::vector<std::size_t> identities;
        Sum lower_count, returned_moles;
        std::size_t visits = 0;
        for (std::size_t step = 0; step < window.replay.size(); ++step)
        {
            SCOPED_TRACE(step);
            const auto& record = *window.replay[step];
            auto events = stages(endpoint.species, record.start_time_s, record.duration_s);
            events.substep_id = record.substep_id;
            Events::WindowMeasure next;
            Events::CompactStepReceipts receipts;
            auto trial = Events::advance_trial(schema, endpoint.species, endpoint.population, events, controls.source,
                nullptr, false, {.replay = false, .compact = &receipts, .measure = {&measure, &next, &cache}});
            ASSERT_TRUE(trial.accepted()) << trial.diagnostic;
            ASSERT_TRUE(next.bands.empty());
            ASSERT_LE(receipts.lower_exits.size(), measure.atoms.size());
            visits += measure.atoms.size();
            const std::size_t retained = measure.atoms.size() - receipts.lower_exits.size();
            ASSERT_EQ(next.atoms.size(), retained + (step < 7 ? nodes : 0));
            std::vector<std::size_t> next_identities;
            std::size_t kept = 0, lost = 0;
            const double volume = events.film->liquid_volume_m3;
            const double dissolved = Run29::dissolved(schema, trial.endpoint->species);
            for (std::size_t j = 0; j < measure.atoms.size(); ++j)
            {
                const auto& atom = measure.atoms[j];
                const auto film = events.film->values({0, 0, atom.mass_kg, 0., atom.weight, true}, 0);
                const double drive = std::fma(-volume, film.equilibrium_mol_per_m3, dissolved);
                const double rate = film.coefficient_m_per_s * film.transfer_area_m2;
                const double mapped =
                    std::fma((events.duration_s / volume) * rate * drive, Run29::molar_mass, atom.mass_kg);
                if (mapped > schema.segments().front().lower_mass_kg)
                {
                    ASSERT_LT(kept, retained);
                    EXPECT_EQ(next.atoms[kept].segment, 0u);
                    EXPECT_EQ(next.atoms[kept++].weight, atom.weight);
                    next_identities.push_back(identities[j]);
                }
                else
                {
                    ASSERT_LT(lost, receipts.lower_exits.size());
                    EXPECT_EQ(receipts.lower_exits[lost++], atom.weight);
                    lower_count += atom.weight;
                    exits[i].emplace_back(step, identities[j]);
                }
            }
            EXPECT_EQ(kept, retained);
            EXPECT_EQ(lost, receipts.lower_exits.size());
            for (std::size_t node = 0; node < next.atoms.size() - retained; ++node)
                next_identities.push_back(step * nodes + node);
            identities = std::move(next_identities);
            returned_moles += -receipts.grouped_exchanges[1].family_moles;
            returned_moles += -receipts.grouped_exchanges[2].family_moles;
            endpoint = std::move(*trial.endpoint);
            measure = std::move(next);
        }
        EXPECT_EQ(endpoint.moments, window.endpoint->moments);
        EXPECT_EQ(endpoint.species.amounts, window.endpoint->species.amounts);
        EXPECT_EQ(visits, 4922u);
        EXPECT_EQ(exits[i].size(), 116u);
        EXPECT_EQ(identities.size(), 108u);
        survivors[i] = std::move(identities);
        for (std::size_t birth = 0; birth < 4; ++birth)
        {
            constexpr std::array<std::size_t, 4> exit_steps{27, 30, 32, 33};
            EXPECT_TRUE(
                std::ranges::find(exits[i], std::pair{exit_steps[birth], birth * nodes + 16}) != exits[i].end());
            EXPECT_TRUE(std::ranges::find(survivors[i], birth * nodes + 17) != survivors[i].end());
        }

        ASSERT_EQ(cache.entries.size(), 1u);
        EXPECT_EQ(cache.entries.front().key.mean, std::bit_cast<std::uint64_t>(input.birth_mean));
        EXPECT_EQ(cache.entries.front().key.width, std::bit_cast<std::uint64_t>(input.birth_width));
        const auto& rule = cache.entries.front().nodes;
        ASSERT_EQ(rule.size(), nodes);
        std::array<Sum, 4> raw;
        double weight_error = 0.;
        for (std::size_t node = 0; node < nodes; ++node)
        {
            SCOPED_TRACE(node);
            const double error = std::abs(rule[node].weight - run35_oracle_weights[node]) / run35_oracle_weights[node];
            EXPECT_LE(error, 1e-12);
            weight_error = std::max(weight_error, error);
            double term = rule[node].weight;
            for (auto& order : raw)
            {
                order += term;
                term *= rule[node].local;
            }
        }
        double expected = 1.;
        for (std::size_t order = 0; order < raw.size(); ++order)
        {
            near_source(raw[order].value(), expected, source_roundoff);
            const double k = static_cast<double>(order);
            expected *= (input.birth_mean + k * input.birth_width) / (1 + k * input.birth_width);
        }
        maximum_weight_error = std::max(maximum_weight_error, weight_error);
        RecordProperty(
            "corrector_" + std::to_string(input.iteration) + "_max_weight_error", testing::PrintToString(weight_error));
        RecordProperty("corrector_" + std::to_string(input.iteration) + "_node_17_weight",
            testing::PrintToString(rule[17].weight));
        const auto& end = *window.endpoint;
        metrics[i] = {end.population.number, end.moments.segment(schema, 0)[2], Run29::dispersed(schema, end.species),
            Run29::dissolved(schema, end.species), lower_count.value(), returned_moles.value()};
    }
    EXPECT_EQ(exits[0], exits[1]);
    EXPECT_EQ(survivors[0], survivors[1]);
    constexpr std::array metric_names{"count", "z", "dispersed", "dissolved", "lower_exit_count", "returned_moles"};
    double maximum_change = 0.;
    for (std::size_t i = 0; i < metric_names.size(); ++i)
    {
        const double change = relative_change(metrics[0][i], metrics[1][i]);
        EXPECT_LT(change, 1e-11) << metric_names[i];
        maximum_change = std::max(maximum_change, change);
        RecordProperty(std::string(metric_names[i]) + "_relative_change", testing::PrintToString(change));
    }
    RecordProperty("maximum_corrector_relative_change", testing::PrintToString(maximum_change));
    RecordProperty("maximum_unit_weight_error", testing::PrintToString(maximum_weight_error));
}

TEST(EqmomOverlapTest, Run36Step15Cell24600AcceptsCapturedTerminalLeaf)
{
    const auto schema = Run29::make_schema();
    ASSERT_EQ(schema.fingerprint(), 17337481015724464536ULL);

    // Run 36 leaf_v1. Driver step 15, rank 2, owned index 8465.
    // The native aggregate and base are identical, with zero incoming cohort atoms.
    constexpr double start = .022887499999999998, midpoint = .022887512207031249;
    constexpr double duration = 2.4414062500810463e-08, end = start + duration;
    constexpr double dissolved = 4.9457857898789823e-06, dispersed = 5.4607699226953796e-06;
    constexpr double volume = 4.8030273280217815e-07, equilibrium = 20.934056787912979;
    const EqmomExpandedMoments captured{{6740372188.0541811, 4615650664.0314865, 2275528474.4001503, 2271056.2302454826,
        17988.373018290498, 69.436608052001361, 3.7324458332039697e-54, 1.9151975420571302e-56, 4.0425197128839111e-59,
        0., 0., 0., 0., 0.}};
    const auto initial = Run29::stocks(schema, dissolved, dispersed);
    const auto& gas = initial.dispersedPopulations.front().amounts;
    const double count = family_number(schema, captured);
    const EqmomPopulationState state{count, eqmom_pack_moments(schema, count, gas, captured)};
    ASSERT_EQ(eqmom_unpack_moments(schema, count, gas, state.shape), captured);
    const auto inversion = invert_eqmom_moments(schema, captured);
    ASSERT_TRUE(inversion.valid());
    for (std::size_t segment = 0; segment < 3; ++segment)
        EXPECT_EQ(inversion.segments[segment].status, EqmomInversionStatus::OneKernel);
    EXPECT_EQ(inversion.segments.back().status, EqmomInversionStatus::Empty);

    // Invert the host nucleation equilibrium at 101325 Pa to recover T and
    // evaluate the host surface tension, Winter2022 diffusivity and liquid EOS.
    constexpr double temperature = 333.5762481031118, tension = .07090316682237434;
    constexpr double diffusivity = 1.019907432211699e-08, density = 1512.2701350612876;
    constexpr double birth_mass = 2.2809134927749643e-21;
    // The capture has no local power or bulk volume. Use the nominal power
    // density and captured liquid volume for the unused candidate birth rate.
    constexpr double birth_rate = 5.6576e9 * 1.5e-7 * volume * Run29::molar_mass / birth_mass;
    const auto build_events = [&](const CellSpeciesState& stocks, double t, double h)
    {
        auto events = batch(schema, h);
        events.step_id = 14;
        events.substep_id = 39;
        events.start_time_s = t;
        events.bulk_volume_m3 = volume;
        events.lower_outlet = EqmomPhaseExchange::Dissolved;
        // The other liquid stocks are frozen across the leaf. Only the
        // dissolved H2 mass changes the stage volume at fixed T and pressure.
        const double delta = Run29::dissolved(schema, stocks) - dissolved;
        events.film = EqmomImplicitFilm{Run29::hydrogen, std::fma(delta, Run29::molar_mass / density, volume),
            Source::FrozenMassFilmLaw(captured_film, temperature, tension, diffusivity, density)};
        events.birth_equilibrium_mol_per_m3 = equilibrium;
        events.birth_kernels.push_back(make_eqmom_beta_birth_for_mean_mass(
            schema, birth_rate, birth_mass, relative_birth, EqmomPhaseExchange::Dissolved));
        return events;
    };
    std::vector<std::array<double, 5>> stages;
    const auto refresh = [&](const CellSpeciesState& stocks, double t, double h)
    {
        auto events = build_events(stocks, t, h);
        stages.push_back({t, h, events.film->liquid_volume_m3, events.birth_equilibrium_mol_per_m3.value(),
            Run29::dissolved(schema, stocks)});
        return events;
    };
    // Run 36 already exhausted its 12 halvings at dyadic node 7680.
    auto controls = Run34Cell8273Fixture::controls();
    controls.max_halvings = 0;
    Source::SubstepSchedule schedule;
    Source::NativeMaterialSteps material;
    const auto events = build_events(initial, start, duration);
    const auto result = Source::advance_window_substepped(
        schema, initial, state, events, controls, refresh, &schedule, nullptr, false, nullptr, &material);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    EXPECT_EQ(result.attempted_steps, 3u);
    EXPECT_EQ(result.refinements, 0u);
    EXPECT_EQ(result.crossing_refinements, 0u);
    EXPECT_TRUE(schedule.leaves.empty());
    ASSERT_EQ(stages.size(), 3u);
    EXPECT_EQ(stages[0], (std::array{start, duration, volume, equilibrium, dissolved}));
    EXPECT_EQ(stages[1], (std::array{start, midpoint - start, volume, equilibrium, dissolved}));
    EXPECT_EQ(stages[2][0], midpoint);
    EXPECT_EQ(stages[2][1], end - midpoint);

    // Only the two half-steps publish replay. IDs 39 and 40 were captured;
    // acceptance of the refreshed right half newly produces trial 41.
    ASSERT_EQ(result.replay.size(), 2u);
    EXPECT_EQ(result.replay.front()->substep_id, 40u);
    EXPECT_EQ(result.replay.back()->substep_id, 41u);
    EXPECT_EQ(result.replay.front()->predecessor_moments, captured);
    for (const auto& half : result.replay)
    {
        EXPECT_EQ(half->step_id, 14u);
        EXPECT_FALSE(half->beta_reduction);
        EXPECT_FALSE(std::ranges::any_of(
            half->allocations, [](const auto& allocation) { return allocation.kind == EqmomAllocationKind::Birth; }));
    }
    ASSERT_NO_FATAL_FAILURE(check_closed_window(schema, initial, result, material));
    RecordProperty("leaf_count", testing::PrintToString(result.endpoint->population.number));
    RecordProperty("leaf_dissolved", testing::PrintToString(Run29::dissolved(schema, result.endpoint->species)));
    RecordProperty("leaf_dispersed", testing::PrintToString(Run29::dispersed(schema, result.endpoint->species)));
}
} // namespace
} // namespace SimpleFluid::Reacting::phase22_probes

namespace SimpleFluid::Reacting::phase22_probes
{
namespace
{
struct Run37TerminalLeaf
{
    EqmomExpandedMoments aggregate;
    double dissolved, dispersed, liquid_volume, equilibrium;
    double temperature, tension, diffusivity, density, birth_mass;
};

void check_run37_terminal_leaf(const Run37TerminalLeaf& capture)
{
    const auto schema = Run29::make_schema();
    ASSERT_EQ(schema.fingerprint(), 17337481015724464536ULL);

    // Driver Step 19 has receipt revision 18. All three leaf_v1 witnesses have
    // identical base and aggregate blocks and no incoming newborn cohort.
    constexpr std::uint64_t step = 18, full_trial = 68;
    constexpr double start = .023278124999999997, midpoint = .023278137207031247;
    constexpr double duration = 2.4414062500810463e-08, end = start + duration;
    const auto initial = Run29::stocks(schema, capture.dissolved, capture.dispersed);
    const auto& gas = initial.dispersedPopulations.front().amounts;
    const double count = family_number(schema, capture.aggregate);
    const EqmomPopulationState state{count, eqmom_pack_moments(schema, count, gas, capture.aggregate)};
    ASSERT_EQ(eqmom_unpack_moments(schema, count, gas, state.shape), capture.aggregate);
    const auto inversion = invert_eqmom_moments(schema, capture.aggregate);
    ASSERT_TRUE(inversion.valid());
    for (std::size_t segment = 0; segment < 3; ++segment)
        EXPECT_EQ(inversion.segments[segment].status, EqmomInversionStatus::OneKernel);
    EXPECT_EQ(inversion.segments.back().status, EqmomInversionStatus::Empty);

    // Recover T from each captured C* using the host nucleation and surface
    // tension correlations at 101325 Pa. Evaluate Winter2022 diffusivity and
    // the host liquid EOS at that T. The capture lacks per-cell power and bulk
    // volume, so use nominal power density and the captured liquid volume for
    // the candidate birth rate. Complete gas return would still leave the liquid undersaturated.
    ASSERT_LT(total_hydrogen(schema, initial), capture.equilibrium * capture.liquid_volume);
    const double birth_rate = 5.6576e9 * 1.5e-7 * capture.liquid_volume * Run29::molar_mass / capture.birth_mass;
    const auto build_events = [&](const CellSpeciesState& stocks, double t, double h)
    {
        auto events = batch(schema, h);
        events.step_id = step;
        events.substep_id = full_trial;
        events.start_time_s = t;
        events.bulk_volume_m3 = capture.liquid_volume;
        events.lower_outlet = EqmomPhaseExchange::Dissolved;
        // Freeze the uncaptured non-H2 liquid mass. Refresh volume for the
        // dissolved H2 change at fixed T and pressure.
        const double delta = Run29::dissolved(schema, stocks) - capture.dissolved;
        events.film = EqmomImplicitFilm{Run29::hydrogen,
            std::fma(delta, Run29::molar_mass / capture.density, capture.liquid_volume),
            Source::FrozenMassFilmLaw(
                captured_film, capture.temperature, capture.tension, capture.diffusivity, capture.density)};
        events.birth_equilibrium_mol_per_m3 = capture.equilibrium;
        events.birth_kernels.push_back(make_eqmom_beta_birth_for_mean_mass(
            schema, birth_rate, capture.birth_mass, relative_birth, EqmomPhaseExchange::Dissolved));
        return events;
    };
    std::vector<std::array<double, 6>> stages;
    const auto refresh = [&](const CellSpeciesState& stocks, double t, double h)
    {
        auto events = build_events(stocks, t, h);
        stages.push_back({t, h, events.film->liquid_volume_m3, events.birth_equilibrium_mol_per_m3.value(),
            Run29::dissolved(schema, stocks), Run29::dispersed(schema, stocks)});
        return events;
    };

    auto controls = Run34Cell8273Fixture::controls();
    ASSERT_EQ(controls.relative_tolerance, .02);
    ASSERT_EQ(controls.absolute_moment_tolerance, 0.);
    ASSERT_EQ(controls.absolute_mass_tolerance_kg, 3.3210781343476932e-27);
    ASSERT_EQ(controls.source.minimum_overlap_transfer_mass_kg, 1.6605390671738466e-27);
    // The captured leaf at dyadic node 7296 had already reached depth 12.
    ASSERT_EQ(controls.max_halvings, 12u);
    controls.max_halvings = 0;
    Source::SubstepSchedule schedule;
    Source::NativeMaterialSteps material;
    const auto events = build_events(initial, start, duration);
    const auto result = Source::advance_window_substepped(
        schema, initial, state, events, controls, refresh, &schedule, nullptr, false, nullptr, &material);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    EXPECT_EQ(result.attempted_steps, 3u);
    EXPECT_EQ(result.refinements, 0u);
    EXPECT_EQ(result.crossing_refinements, 0u);
    EXPECT_TRUE(schedule.leaves.empty());
    ASSERT_EQ(stages.size(), 3u);
    EXPECT_EQ(stages[0], (std::array{start, duration, capture.liquid_volume, capture.equilibrium, capture.dissolved,
                             capture.dispersed}));
    EXPECT_EQ(stages[1], (std::array{start, midpoint - start, capture.liquid_volume, capture.equilibrium,
                             capture.dissolved, capture.dispersed}));
    EXPECT_EQ(stages[2][0], midpoint);
    EXPECT_EQ(stages[2][1], end - midpoint);
    EXPECT_LT(stages[2][4] + stages[2][5], capture.equilibrium * stages[2][2]);

    // Full trial 68 is only used for the comparison. Left trial 69 and the
    // refreshed right trial 70 publish the accepted chronological replay.
    ASSERT_EQ(result.replay.size(), 2u);
    EXPECT_EQ(result.replay.front()->predecessor_moments, capture.aggregate);
    for (std::size_t i = 0; i < result.replay.size(); ++i)
    {
        SCOPED_TRACE(i);
        const auto& half = result.replay[i];
        EXPECT_EQ(half->step_id, step);
        EXPECT_EQ(half->substep_id, full_trial + i + 1);
        EXPECT_EQ(half->start_time_s, stages[i + 1][0]);
        EXPECT_EQ(half->duration_s, stages[i + 1][1]);
        EXPECT_FALSE(half->beta_reduction);
        EXPECT_FALSE(std::ranges::any_of(
            half->allocations, [](const auto& allocation) { return allocation.kind == EqmomAllocationKind::Birth; }));
    }
    ASSERT_NO_FATAL_FAILURE(check_closed_window(schema, initial, result, material));
    testing::Test::RecordProperty("leaf_count", testing::PrintToString(result.endpoint->population.number));
    testing::Test::RecordProperty(
        "leaf_dissolved", testing::PrintToString(Run29::dissolved(schema, result.endpoint->species)));
    testing::Test::RecordProperty(
        "leaf_dispersed", testing::PrintToString(Run29::dispersed(schema, result.endpoint->species)));
}

TEST(EqmomOverlapTest, Run37Step19Cell19456AcceptsCapturedTerminalLeaf)
{
    // Rank 0, owned index 5555.
    check_run37_terminal_leaf({{{356516.17540622503, 187044.43443652015, 57399.949790788181, 9.094745643984357,
                                   .25168301789710956, .00289487754918367, 1.6602022579509473e-83,
                                   1.0299246100698091e-85, 2.4275141753697382e-88, 0., 0., 0., 0., 0.}},
        .00013058214907723023, 1.3827472109582304e-10, 6.4298605299169618e-06, 21.167634481739849, 331.1911078268656,
        .07119878349746077, 9.780696037627008e-09, 1513.7540325767236, 2.2713139531124107e-21});
}

TEST(EqmomOverlapTest, Run37Step19Cell19422AcceptsCapturedTerminalLeaf)
{
    // Rank 1, owned index 5123.
    check_run37_terminal_leaf({{{356515.20102711272, 187043.98630874325, 57399.865503972804, 9.0949471852523587,
                                   .25168871075244248, .0028949447116603379, 1.6606904105080297e-83,
                                   1.0302276276190407e-85, 2.4282288811166601e-88, 0., 0., 0., 0., 0.}},
        .00013058215061201965, 1.382745169530712e-10, 6.4298605295504998e-06, 21.167634455641057, 331.19110809127363,
        .07119878346458156, 9.780696083369392e-09, 1513.7540324122242, 2.271313954175693e-21});
}

TEST(EqmomOverlapTest, Run37Step19Cell19405AcceptsCapturedTerminalLeaf)
{
    // Rank 2, owned index 4609.
    check_run37_terminal_leaf({{{356509.69504401344, 187040.97299353968, 57398.895796204313, 9.0959399900746085,
                                   .25171932273857672, .0028953374241458421, 1.6719476165201503e-83,
                                   1.0372157812911399e-85, 2.4447121582822017e-88, 0., 0., 0., 0., 0.}},
        .00013058215071127535, 1.3827218396598385e-10, 6.4298605298967846e-06, 21.167634451383307, 331.191108134409,
        .07119878345921767, 9.780696090831789e-09, 1513.7540323853877, 2.2713139543491582e-21});
}
} // namespace
} // namespace SimpleFluid::Reacting::phase22_probes
