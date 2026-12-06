#include "MoM/EqmomPopulationEvents.hh"
#include "MoM/quadratures/EqmomSourceMeasure.hh"
#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"
#include "MoM/unitTests/EqmomOverlapReference.hh"
#include "utils/CompensatedSum.hh"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace
{
struct ScalingPhase
{
    enum class Role
    {
        DispersedGas
    } role = Role::DispersedGas;
    std::string identity = "scaling";
};

constexpr SpeciesId film_species = 7;

EqmomPopulationSchema scaling_family(double lower_root_fraction)
{
    const auto catalog = std::make_shared<const SpeciesCatalog>(std::vector<SpeciesDefinition>{
        {film_species, "A", 1., {{"A", 1}}, {SpeciesPhase::Dispersed, SpeciesPhase::Dissolved}}});
    constexpr auto cubic = EqmomCoordinateKind::CubeRootPhysicalMass;
    constexpr EqmomSegmentSpec beta{0., 1., EqmomKernelKind::Beta, 2, 4, 0, cubic};
    constexpr EqmomSegmentSpec gamma{
        1., std::numeric_limits<double>::infinity(), EqmomKernelKind::ShiftedGamma, 2, 4, 1, cubic};
    return {catalog, catalog->fingerprint(), "scaling", ScalingPhase{}, 1., {{film_species, 1.}},
        make_eqmom_overlapping_segments(beta, gamma, lower_root_fraction)};
}

struct ScalingState
{
    CellSpeciesState species;
    EqmomPopulationState population;
};

ScalingState beta_donor(const EqmomPopulationSchema& schema)
{
    // Beta(1,2) in root mass has density 2(1-u), so each raw moment is 2/[(k+1)(k+2)].
    EqmomExpandedMoments moments{std::vector<double>(schema.total_moment_width())};
    auto beta = moments.segment(schema, 0);
    for (std::size_t k = 0; k < beta.size(); ++k)
        beta[k] = 2. / static_cast<double>((k + 1) * (k + 2));
    const std::array native{beta[3]};
    CellSpeciesState species(schema.catalog());
    species.dispersedPopulations = {{schema.population(), {native.front()}}};
    species.set_amount(schema.catalog(), film_species, SpeciesPhase::Dissolved, 64.);
    return {std::move(species), {1., eqmom_pack_moments(schema, 1., native, moments)}};
}

EqmomPopulationAdvance constant_kg_growth(
    const EqmomPopulationSchema& schema, const ScalingState& state, double delta_kg, double dt)
{
    const double dissolved = state.species.amount(schema.catalog(), film_species, SpeciesPhase::Dissolved);
    EqmomEventBatch batch;
    batch.family_fingerprint = schema.fingerprint();
    batch.duration_s = dt;
    // Total count, molar mass, and liquid volume are one. The final dissolved stock is dissolved - delta_kg.
    batch.film = EqmomImplicitFilm{film_species, 1., [=](const EqmomSecondaryPoint&, std::uint32_t)
        { return EqmomFilmValues{1. / dt, 1., dissolved - 2 * delta_kg}; }};
    return advance_eqmom_population(schema, state.species, state.population, batch);
}

double beta_band_transfer_kg(double delta)
{
    constexpr double lower = .75, upper = 1.;
    constexpr double lower_kg = lower * lower * lower;
    const auto survive = [](double root)
    {
        const double s = std::clamp((root - lower) / (upper - lower), 0., 1.);
        return (1 - s) * (1 - s) * (1 + 2 * s);
    };
    const auto flux = [&](double u)
    {
        if (u == 1.)
            return 0.;
        const double post = std::cbrt(u * u * u + delta);
        const double transfer_fraction = 1 - survive(post) / survive(u);
        return 2 * (1 - u) * transfer_fraction * eqmom_test::analytic_crossing_mass(lower, upper, u, post);
    };
    const std::array cuts{std::cbrt(lower_kg - delta), lower, std::cbrt(1 - delta), upper};
    detail::CompensatedSum<double> total;
    for (std::size_t j = 1; j < cuts.size(); ++j)
    {
        constexpr unsigned panels = 8192;
        const double a = cuts[j - 1], b = cuts[j], h = (b - a) / panels;
        detail::CompensatedSum<double> sum;
        sum += flux(a);
        sum += flux(b);
        for (unsigned i = 1; i < panels; ++i)
            sum += (i % 2 == 0 ? 2. : 4.) * flux(std::fma(static_cast<double>(i), h, a));
        total += h * sum.value() / 3;
    }
    return total.value();
}

TEST(EqmomOverlapTest, HardCutSecondaryRuleMissesAnalyticBetaTail)
{
    const auto hard_cut = scaling_family(1.);
    const auto overlap = scaling_family(.75);
    constexpr std::array tail_widths{0x1p-6, 0x1p-7};
    std::array<double, tail_widths.size()> deltas{}, hard_reference_count{}, overlap_count{};
    for (std::size_t scale = 0; scale < tail_widths.size(); ++scale)
    {
        const double width = tail_widths[scale], preimage = 1. - width;
        const double delta = 1. - preimage * preimage * preimage;
        // Each bubble in the analytic hard tail crosses at 1 kg.
        const double reference_count = width * width;
        const double reference_kg = reference_count;
        deltas[scale] = delta;
        hard_reference_count[scale] = reference_count;
        RecordProperty("hard_reference_count_" + std::to_string(scale), ::testing::PrintToString(reference_count));
        RecordProperty("hard_reference_kg_" + std::to_string(scale), ::testing::PrintToString(reference_kg));

        for (const unsigned substeps : {1, 2, 4, 8, 16})
        {
            SCOPED_TRACE(width);
            SCOPED_TRACE(substeps);
            auto state = beta_donor(hard_cut);
            const double increment = delta / substeps;
            for (unsigned step = 0; step < substeps; ++step)
            {
                SCOPED_TRACE(step);
                const auto& native = state.species.dispersedPopulations.front().amounts;
                const auto moments =
                    eqmom_unpack_moments(hard_cut, state.population.number, native, state.population.shape);
                const auto inversion = invert_eqmom_moments(hard_cut, moments);
                ASSERT_TRUE(inversion.valid());
                const auto rule = build_eqmom_quadrature(hard_cut, moments, inversion);
                ASSERT_FALSE(rule.segment(0).empty());
                for (const auto& point : rule.segment(0))
                    EXPECT_LT(point.physical_mass_kg + increment, 1.);
                const auto trial = constant_kg_growth(hard_cut, state, increment, 1. / substeps);
                ASSERT_TRUE(trial.accepted()) << trial.diagnostic;
                ASSERT_EQ(trial.crossings.size(), 1u);
                EXPECT_EQ(trial.crossings.front().forward_count, 0.);
                EXPECT_EQ(trial.crossings.front().scaled_moments[1], 0.);
                EXPECT_TRUE(trial.endpoint->quadrature.segment(1).empty());
                state = {trial.endpoint->species, trial.endpoint->population};
            }
            EXPECT_NEAR(state.species.dispersedPopulations.front().amounts.front(), .1 + delta, 5e-12 * delta);
        }

        const auto smooth = constant_kg_growth(overlap, beta_donor(overlap), delta, 1.);
        ASSERT_TRUE(smooth.accepted()) << smooth.diagnostic;
        ASSERT_EQ(smooth.crossings.size(), 1u);
        const auto& join = smooth.crossings.front();
        ASSERT_EQ(join.left_incidence.size(), 1u);
        // The initial interval [13/16,7/8] contains 5/256 bubbles. Its Hermite-weight derivative is
        // at least 9/8 in the normalized overlap coordinate along these trajectories, and the root
        // shift is at least delta/3. The band width is 1/4 and dividing by survival increases the transfer.
        const double overlap_lower_bound = (5. / 256.) * 1.5 * delta;
        EXPECT_GT(join.forward_count, overlap_lower_bound);
        EXPECT_GT(join.left_incidence.front(), join.forward_count * .421875);
        EXPECT_LT(join.left_incidence.front(), join.forward_count);
        const double band_reference_kg = beta_band_transfer_kg(delta);
        EXPECT_NEAR(join.left_incidence.front(), band_reference_kg, 2e-9 * band_reference_kg);
        EXPECT_NEAR(
            smooth.endpoint->moments.segment(overlap, 1).front(), join.forward_count, 2e-9 * join.forward_count);
        overlap_count[scale] = join.forward_count;
        RecordProperty("overlap_transfer_count_" + std::to_string(scale), ::testing::PrintToString(join.forward_count));
        RecordProperty(
            "overlap_transfer_kg_" + std::to_string(scale), ::testing::PrintToString(join.left_incidence[0]));
    }
    const double shift_ratio = deltas[0] / deltas[1];
    const double analytic_exponent =
        std::log(hard_reference_count[0] / hard_reference_count[1]) / std::log(shift_ratio);
    const double overlap_exponent = std::log(overlap_count[0] / overlap_count[1]) / std::log(shift_ratio);
    EXPECT_NEAR(analytic_exponent, 2., .03);
    EXPECT_NEAR(overlap_exponent, 1., .15);
    RecordProperty("analytic_hard_cut_count_exponent", ::testing::PrintToString(analytic_exponent));
    RecordProperty("overlap_count_exponent", ::testing::PrintToString(overlap_exponent));
}

TEST(EqmomEndpointQuadratureTest, NegligibleSubnormalGammaTailDoesNotRejectItsParent)
{
    const auto schema = scaling_family(.75);
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 1};
    constexpr auto gamma = EqmomKernelKind::ShiftedGamma;
    constexpr EqmomPrimaryComponent component{0.99935442374138805, 0.78298055232181329, 0., 0.0012596647681215054};
    constexpr double lo = 0.09804611339584525, hi = 0.10120889124732413;
    const auto restricted = eqmom_restricted_moments(gamma, component, lo, hi);
    EXPECT_DOUBLE_EQ(restricted[0], 1.0606601284919881e-319);
    EXPECT_EQ(restricted[4], 2 * std::numeric_limits<double>::denorm_min());
    EXPECT_TRUE(eqmom_source_detail::positive_rule(gamma, component, lo, hi, coordinate).empty());
    eqmom_source_detail::PositiveRuleCache cache{0., std::numeric_limits<double>::infinity(), {}};
    EXPECT_TRUE(eqmom_source_detail::cached_positive_rule(gamma, component, lo, hi, coordinate, cache).empty());

    // The adjacent panel carries resolved orders and still passes the strict
    // positive-rule certificates, including the cubic physical kg integral.
    constexpr double neighbor_hi = .125;
    const auto expected = eqmom_restricted_moments(gamma, component, hi, neighbor_hi);
    ASSERT_TRUE(std::isnormal(expected.back()));
    const auto nodes = eqmom_source_detail::cached_positive_rule(gamma, component, hi, neighbor_hi, coordinate, cache);
    ASSERT_FALSE(nodes.empty());
    std::array<detail::CompensatedSum<double>, 5> recovered;
    detail::CompensatedSum<double> kg;
    for (const auto& [local, weight] : nodes)
    {
        EXPECT_GT(local, hi);
        EXPECT_LT(local, neighbor_hi);
        EXPECT_GT(weight, 0.);
        kg += weight * coordinate.local_to_physical_mass_kg(local);
        double moment = weight;
        for (auto& sum : recovered)
        {
            sum += moment;
            moment *= local;
        }
    }
    constexpr double mass_tolerance = 16 * std::numeric_limits<double>::epsilon();
    EXPECT_NEAR(recovered[0].value() / expected[0], 1., mass_tolerance);
    for (std::size_t k = 1; k < recovered.size(); ++k)
        EXPECT_NEAR(recovered[k].value() / expected[k], 1., 32e-12 + mass_tolerance);
    EXPECT_NEAR(kg.value() / coordinate.segment_mass_kg(expected), 1., mass_tolerance);
}

TEST(EqmomEndpointQuadratureTest, BoundsSubnormalGammaSubdivisionBeforeCaching)
{
    const auto schema = scaling_family(.75);
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 1};
    constexpr auto gamma = EqmomKernelKind::ShiftedGamma;
    constexpr double scale = 0x1p-10;
    constexpr EqmomPrimaryComponent exponential{1., scale, 0., scale};
    constexpr double lo = 730 * scale, hi = 731 * scale;
    const auto restricted = eqmom_restricted_moments(gamma, exponential, lo, hi);
    for (const double moment : restricted)
        ASSERT_EQ(std::fpclassify(moment), FP_SUBNORMAL);
    EXPECT_DOUBLE_EQ(restricted.front(), std::exp(-730.) - std::exp(-731.));

    // There is one uncut work interval. A raw rule that finishes subdivision
    // enters this cache before the final analytic and physical kg certificates.
    eqmom_source_detail::PositiveRuleCache cache{lo, hi, {}};
    const auto nodes = eqmom_source_detail::cached_positive_rule(gamma, exponential, lo, hi, coordinate, cache);
    EXPECT_TRUE(nodes.empty());
    EXPECT_TRUE(cache.panels.empty());
}

TEST(EqmomEndpointQuadratureTest, OccupiedSubnormalGammaStillRequiresARepresentableRule)
{
    const auto schema = scaling_family(.75);
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, 1};
    constexpr auto gamma = EqmomKernelKind::ShiftedGamma;
    constexpr double lo = .015625, hi = .75;
    constexpr EqmomPrimaryComponent resolved{0x1.8p-1023, .125, 0., .125};
    const auto reference = eqmom_restricted_moments(gamma, resolved, lo, hi);
    for (const double moment : reference)
        ASSERT_EQ(std::fpclassify(moment), FP_SUBNORMAL);
    const auto nodes = eqmom_source_detail::positive_rule(gamma, resolved, lo, hi, coordinate);
    ASSERT_FALSE(nodes.empty());
    detail::CompensatedSum<double> count;
    for (const auto& node : nodes)
        count += node.weight;
    EXPECT_NEAR(count.value() / reference[0], 1., 16 * std::numeric_limits<double>::epsilon());

    auto unresolved = resolved;
    unresolved.weight = std::numeric_limits<double>::denorm_min();
    EXPECT_EQ(eqmom_restricted_moments(gamma, unresolved, lo, hi)[0], unresolved.weight);
    EXPECT_THROW(
        (void) eqmom_source_detail::positive_rule(gamma, unresolved, lo, hi, coordinate), std::invalid_argument);

    unresolved.local_mean = unresolved.width = 1.;
    constexpr double infinity = std::numeric_limits<double>::infinity();
    const auto zero_count = eqmom_restricted_moments(gamma, unresolved, 2., infinity);
    EXPECT_EQ(zero_count[0], 0.);
    EXPECT_GT(zero_count[4], 0.);
    EXPECT_THROW(
        (void) eqmom_source_detail::positive_rule(gamma, unresolved, 2., infinity, coordinate), std::invalid_argument);
}
} // namespace
} // namespace SimpleFluid::Reacting
