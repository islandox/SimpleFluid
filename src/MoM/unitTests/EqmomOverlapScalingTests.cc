#include "MoM/EqmomPopulationEvents.hh"
#include "MoM/details/EqmomOverlap.hh"
#include "MoM/quadratures/EqmomSourceMeasure.hh"
#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"
#include "MoM/unitTests/EqmomNativeOverlapFixture.hh"
#include "MoM/unitTests/EqmomOverlapReference.hh"
#include "utils/CompensatedSum.hh"

#include <gtest/gtest.h>

#include <algorithm>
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
    for (const auto& node : nodes)
    {
        const auto local = node.local, weight = node.weight;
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

// Independent composite Simpson integral of a translated Beta(2,2). Split at
// both original band edges and their preimages. Integrate the receiver at the
// final mass and the traffic at the conditional Hermite crossing mass.
std::array<double, 9> translated_beta22(
    const EqmomPopulationSchema& schema, std::size_t join, double dx, unsigned panels)
{
    const double b = std::cbrt(schema.segments()[join].lower_mass_kg);
    const double upper = std::cbrt(schema.segments()[join].upper_mass_kg), a = upper - b;
    const auto& receiver = schema.segments()[join + 1];
    const double lower = std::cbrt(receiver.lower_mass_kg);
    const bool gamma = receiver.kernel == EqmomKernelKind::ShiftedGamma;
    const double width = gamma ? std::cbrt(schema.mass_scale_kg()) : std::cbrt(receiver.upper_mass_kg) - lower;
    const auto survival = [](double x)
    {
        const double t = std::clamp(4 * (1 - x), 0., 1.);
        return t * t * (3 - 2 * t);
    };
    const std::array cuts{0., .75 - dx, .75, 1. - dx, 1.};
    std::array<detail::CompensatedSum<double>, 9> sums;
    for (std::size_t j = 1; j < cuts.size(); ++j)
    {
        const double h = (cuts[j] - cuts[j - 1]) / panels;
        for (unsigned i = 0; i <= panels; ++i)
        {
            const double x = cuts[j - 1] + i * h, y = x + dx;
            if (x == 1.)
                continue;
            const double factor = i == 0 || i == panels ? 1. : (i % 2 == 0 ? 2. : 4.);
            const double weight = h * factor * 2 * x * (1 - x);
            const double stay = survival(y) / survival(x);
            const double kept = weight * stay, moved = weight * (1 - stay);
            sums[0] += kept;
            sums[1] += kept * y;
            sums[2] += kept * y * y * (3 * b + a * y) / (3 * b + a);
            if (moved == 0.)
                continue;
            const double before = b + a * x, after = b + a * y, u = (after - lower) / width;
            sums[3] += moved;
            sums[4] += moved * u;
            sums[5] += moved * u * u * (gamma ? 1. : (3 * lower + width * u) / (3 * lower + width));
            if (gamma)
            {
                sums[6] += moved * u * u * u;
                sums[7] += moved * u * u * u * u;
            }
            sums[8] += moved * eqmom_test::analytic_crossing_mass(lower, upper, before, after);
        }
    }
    std::array<double, 9> result;
    std::ranges::transform(sums, result.begin(), [](const auto& sum) { return sum.value(); });
    return result;
}

TEST(EqmomOverlapTest, NativeContinuousFilmMatchesConditionalHermiteIntegralAtEveryJoin)
{
    const auto schema = eqmom_test::native_overlap_schema();
    constexpr double dx = 1. / 32;
    for (std::size_t join = 0; join < 3; ++join)
    {
        SCOPED_TRACE(join);
        const auto coarse = translated_beta22(schema, join, dx, 2048);
        const auto reference = translated_beta22(schema, join, dx, 4096);
        for (std::size_t k = 0; k < reference.size(); ++k)
            EXPECT_NEAR(coarse[k], reference[k], 2e-11 * reference[k]);
        const double b = std::cbrt(schema.segments()[join].lower_mass_kg);
        const double a = std::cbrt(schema.segments()[join].upper_mass_kg) - b, d = a * dx;
        // E[x]=1/2, E[x²]=3/10. Prescribe the exact mean uptake so the shared
        // dissolved solution is one and the film translates root mass by d.
        const double uptake = d * (3 * (b * b + b * a + .3 * a * a) + d * (3 * (b + .5 * a) + d));
        eqmom_test::NativeOverlapInput input(schema);
        input.beta22(join);
        input.pack(1. + uptake / eqmom_test::hydrogen_kg_per_mol);
        EqmomEventBatch events;
        events.family_fingerprint = schema.fingerprint();
        events.duration_s = 1.;
        events.film = EqmomImplicitFilm{7, 1., [=](const EqmomSecondaryPoint& point, std::uint32_t)
            {
                const double root = b + a * point.local_coordinate;
                const double kg = d * (3 * root * root + d * (3 * root + d));
                return EqmomFilmValues{kg / eqmom_test::hydrogen_kg_per_mol, 1., 0.};
            }};
        const auto result = advance_eqmom_population(schema, input.species, input.population, events);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        const auto& traffic = result.crossings.at(join);
        constexpr double tol = 2e-9;
        ASSERT_GT(reference[3], 0.);
        EXPECT_NEAR(traffic.forward_count, reference[3], tol * reference[3]);
        EXPECT_NEAR(traffic.left_incidence.at(0), reference[8], tol * reference[8]);
        EXPECT_EQ(traffic.backward_count, 0.);
        EXPECT_EQ(traffic.right_incidence.at(0), 0.);
        for (const auto r : {join, join + 1})
        {
            const auto block = result.endpoint->moments.segment(schema, r);
            for (std::size_t k = 0; k < block.size(); ++k)
            {
                const double expected = reference[3 * (r - join) + k];
                EXPECT_NEAR(block[k], expected, tol * expected) << "segment " << r << " slot " << k;
            }
        }
        const double initial = input.species.dispersedPopulations.front().amounts.at(0);
        const double final = result.endpoint->species.dispersedPopulations.front().amounts.at(0);
        EXPECT_NEAR((final - initial) * eqmom_test::hydrogen_kg_per_mol, uptake, tol * uptake);
    }
}

// A direct difference of two cube roots loses an adjacent representable kg.
// Use the log of their ratio to compute the short root interval independently.
double root_gap(double from, double to)
{
    return std::cbrt(from) * std::expm1(std::log1p((to - from) / from) / 3.);
}

TEST(EqmomOverlapTest, NativeBandEdgesAndAdjacentMassesResolveBothBranches)
{
    const auto schema = eqmom_test::native_overlap_schema();
    const eqmom_source_detail::EqmomOverlap router(schema);
    for (std::size_t join = 0; join < 3; ++join)
    {
        SCOPED_TRACE(join);
        const double lower = schema.segments()[join + 1].lower_mass_kg, upper = schema.segments()[join].upper_mass_kg;
        for (const bool forward : {false, true})
        {
            SCOPED_TRACE(forward);
            const double before = eqmom_test::overlap_mass(schema, join, forward ? -.25 : 1.25);
            for (const double edge : {lower, upper})
                for (const double after : {std::nextafter(edge, 0.), edge, std::nextafter(edge, 2 * edge)})
                {
                    SCOPED_TRACE(::testing::PrintToString(after));
                    std::array<double, 4> labels{};
                    const auto route = router.route(forward ? join : join + 1, before, after, 1.);
                    ASSERT_EQ(route.outlet, eqmom_source_detail::OverlapOutlet::None);
                    route.for_each([&](std::size_t r, double w) { labels.at(r) += w; });
                    const double t =
                        lower < after && after < upper ? std::abs(root_gap(edge, after)) / root_gap(lower, upper) : 0.;
                    const double small = t * t * (3 - 2 * t);
                    EXPECT_NEAR(labels[edge == lower ? join + 1 : join], small,
                        64 * std::numeric_limits<double>::epsilon() * small);
                    EXPECT_EQ(labels[edge == lower ? join : join + 1], 1.);
                }
        }
    }
}

TEST(EqmomOverlapTest, SharedCubicAbscissaPreservesEndpointsAndPacketOrder)
{
    const auto schema = scaling_family(.75);
    const eqmom_source_detail::EqmomOverlap router(schema);
    using eqmom_coordinate_detail::EqmomMassAbscissa;
    const auto left = router.coordinate(0), right = router.coordinate(1);
    constexpr double lo = 27. / 64., hi = 1., middle = 343. / 512.;
    const EqmomMassAbscissa start(lo), finish(middle);
    const auto half = router.route(0, start, finish, 1.);
    EXPECT_EQ(half.weights[0].stock, 1.);
    EXPECT_EQ(half.weights[0].debit, .5);
    EXPECT_EQ(half.weights[1].stock, .5);
    EXPECT_EQ(left.physical_mass_kg_to_local(finish), .875);
    EXPECT_EQ(right.physical_mass_kg_to_local(finish), .125);
    EXPECT_EQ(left.local_to_physical_mass_kg(.875), middle);
    EXPECT_EQ(right.local_to_physical_mass_kg(.125), middle);
    EXPECT_EQ(right.physical_mass_kg_to_local(start), 0.);
    EXPECT_EQ(left.physical_mass_kg_to_local(EqmomMassAbscissa(hi)), 1.);
    // At 1 - 2^-53 kg the near-upper root distance is smaller than half a local ULP.
    EXPECT_THROW(
        (void) left.physical_mass_kg_to_local(EqmomMassAbscissa(std::nextafter(hi, 0.))), std::invalid_argument);

    const EqmomMassAbscissa adjacent(std::nextafter(lo, hi));
    const auto narrow = router.route(0, start, adjacent, 1.);
    ASSERT_GT(narrow.weights[1].stock, 0.);
    EXPECT_LT(narrow.weights[1].stock, std::numeric_limits<double>::epsilon() / 2);
    EXPECT_EQ(router.crossing_mass_kg(0, start, adjacent), adjacent.kg());
    EXPECT_EQ(router.crossing_mass_kg(0, adjacent, start), adjacent.kg());
    using Packet = std::pair<std::size_t, double>;
    std::vector<Packet> individual, grouped;
    narrow.for_each([&](std::size_t r, double weight) { individual.emplace_back(r, weight); });
    narrow.for_each_segment([&](std::size_t r, const auto& packet)
        { packet.for_each([&](double weight) { grouped.emplace_back(r, weight); }); });
    ASSERT_GE(individual.size(), 3);
    EXPECT_EQ(individual.front(), (Packet{0, std::nextafter(1., 0.)}));
    EXPECT_EQ(individual.back(), (Packet{1, narrow.weights[1].stock}));
    EXPECT_EQ(grouped, individual);
}

TEST(EqmomOverlapTest, PreparedCubicCoordinatePreservesCompensatedPackets)
{
    const auto schema = eqmom_test::native_overlap_schema();
    const eqmom_source_detail::EqmomOverlap router(schema);
    for (std::size_t r = 0; r < 3; ++r)
    {
        SCOPED_TRACE(r);
        const eqmom_coordinate_detail::EqmomSegmentCoordinate original{schema, r};
        const auto prepared = router.coordinate(r);
        EXPECT_EQ(std::fpclassify(prepared.native_packet(.5, std::numeric_limits<double>::min())[2]), FP_SUBNORMAL);
        for (const double local : {0., .5, .75, .99, 1.})
        {
            SCOPED_TRACE(local);
            const double kg = original.local_to_physical_mass_kg(local);
            EXPECT_EQ(prepared.local_to_physical_mass_kg(local), kg);
            EXPECT_EQ(prepared.physical_mass_kg_to_local(kg), original.physical_mass_kg_to_local(kg));
            for (const double count : {std::numeric_limits<double>::min(), 1., 0x1p900})
                EXPECT_EQ(prepared.native_packet(local, count), original.native_packet(local, count));
        }
    }
}

TEST(EqmomOverlapTest, NativeMovingDonorPreservesAndFeedsSubUlpReceiver)
{
    const auto schema = eqmom_test::native_overlap_schema();
    constexpr double tiny = 1e-20, tol = 4096 * std::numeric_limits<double>::epsilon();
    const double lower = schema.segments()[1].lower_mass_kg, upper = schema.segments()[0].upper_mass_kg;
    const double from = eqmom_test::overlap_mass(schema, 0, -.5);
    for (const bool enters : {false, true})
    {
        SCOPED_TRACE(enters);
        const double to = enters ? lower * (1 + 2e-11) : .95 * lower;
        eqmom_test::NativeOverlapInput input(schema);
        input.atom(0, from);
        input.beta22(1, tiny);
        input.beta22(2);
        const auto result = input.move_atoms({to - from, 0., 0., 0.});
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        EXPECT_EQ(input.population.number, 2.);
        EXPECT_EQ(result.endpoint->population.number, 2.);
        const auto before = input.moments.segment(schema, 1);
        const auto after = result.endpoint->moments.segment(schema, 1);
        const auto& traffic = result.crossings.at(0);
        if (!enters)
        {
            EXPECT_EQ(traffic.forward_count, 0.);
            EXPECT_TRUE(std::ranges::equal(before, after));
            continue;
        }
        // Condition on the actual binary64 resized mass. A single ulp of it
        // can change the tiny transfer by much more than roundoff in count.
        const auto& records = result.replay.at(0)->allocations;
        const auto moved = std::ranges::find(records, EqmomAllocationKind::Film, &EqmomFrozenAllocationReceipt::kind);
        ASSERT_NE(moved, records.end());
        const double post = moved->product_mass_kg;
        EXPECT_NEAR(post, to, 8 * std::numeric_limits<double>::epsilon() * to);
        const double z = root_gap(lower, post) / root_gap(lower, upper);
        const double transfer = z * z * (3 - 2 * z);
        ASSERT_GT(transfer, 0.);
        ASSERT_LT(transfer, tiny);
        EXPECT_NEAR(traffic.forward_count, transfer, tol * transfer);
        EXPECT_NEAR(traffic.left_incidence.at(0), transfer * lower, 2e-9 * transfer * lower);
        const double b = std::cbrt(lower), a = std::cbrt(schema.segments()[1].upper_mass_kg) - b;
        const double u = root_gap(lower, post) / a;
        const std::array delta{transfer, transfer * u, transfer * u * u * (3 * b + a * u) / (3 * b + a)};
        const auto signed_change = result.replay.front()->signed_moment_change.segment(schema, 1);
        for (std::size_t k = 0; k < after.size(); ++k)
        {
            EXPECT_NEAR(after[k], before[k] + delta[k], tol * before[k]);
            EXPECT_NEAR(signed_change[k], delta[k], tol * delta[k]);
        }
    }
}

TEST(EqmomOverlapTest, NativeTraceFirstOccupationPublishesBothRefinedReceipts)
{
    const auto schema = eqmom_test::run22_schema();
    constexpr double number = 1e10, dissolved = 1e-5;
    constexpr double p = .045, sigma = .0022053;
    constexpr double m2 = p * (p + sigma) / (1 + sigma), m3 = m2 * (p + 2 * sigma) / (1 + 2 * sigma);
    const double b = std::cbrt(schema.segments()[0].lower_mass_kg);
    const double a = std::cbrt(schema.segments()[0].upper_mass_kg) - b;
    eqmom_test::NativeOverlapInput input(schema);
    auto donor = input.moments.segment(schema, 0);
    donor[0] = number;
    donor[1] = number * p;
    donor[2] = number * (3 * b * m2 + a * m3) / (3 * b + a);
    input.pack(dissolved);
    ASSERT_EQ(input.moments.segment(schema, 1).front(), 0.);

    // A smooth, saturating growth law reproduces the Run 23 count and kg scales.
    // The refit after the first half broadens the tail exposed to the second half.
    constexpr double molar_mass = eqmom_test::hydrogen_kg_per_mol;
    constexpr double growth_rate = .045 / (dissolved * molar_mass), saturation_kg = 5e-20;
    EqmomEventBatch events;
    events.family_fingerprint = schema.fingerprint();
    events.duration_s = 1.;
    events.film = EqmomImplicitFilm{film_species, 1., [](const EqmomSecondaryPoint& point, std::uint32_t)
        {
            const double mass = point.physical_mass_kg;
            return EqmomFilmValues{growth_rate * mass / (1 + mass / saturation_kg), 1., 0.};
        }};
    const EqmomSubstepControls controls{.relative_tolerance = .02, .absolute_moment_tolerance = 0., .max_halvings = 0};

    const auto full = advance_eqmom_population(schema, input.species, input.population, events, controls.source);
    ASSERT_TRUE(full.accepted()) << full.diagnostic;
    auto half = events;
    half.duration_s = .5;
    const auto first = advance_eqmom_population(schema, input.species, input.population, half, controls.source);
    ASSERT_TRUE(first.accepted()) << first.diagnostic;
    half.start_time_s = .5;
    const auto second =
        advance_eqmom_population(schema, first.endpoint->species, first.endpoint->population, half, controls.source);
    ASSERT_TRUE(second.accepted()) << second.diagnostic;

    const auto& left = first.crossings.at(0);
    const auto& right = second.crossings.at(0);
    const double forward = left.forward_count + right.forward_count;
    const double forward_kg = left.left_incidence.at(0) + right.left_incidence.at(0);
    EXPECT_NEAR(forward / 1.54e-224, 1., .01);
    EXPECT_NEAR(forward_kg / 3.23e-242, 1., .01);
    EXPECT_NEAR(full.crossings.at(0).forward_count / forward, .52, .01);
    EXPECT_NEAR(full.crossings.at(0).left_incidence.at(0) / forward_kg, .52, .01);

    const auto gas_moles = [&](const CellSpeciesState& stock)
    { return stock.amount(schema.catalog(), film_species, SpeciesPhase::Dispersed, schema.population()); };
    const eqmom_coordinate_detail::EqmomSegmentCoordinate receiver{schema, 1};
    constexpr double trace_fraction = 1e-12;
    for (const auto* trial : {&full, &second})
    {
        const auto& endpoint = *trial->endpoint;
        const auto block = endpoint.moments.segment(schema, 1);
        for (const double moment : block)
            EXPECT_GT(moment, 0.);
        EXPECT_LT(block.front() / endpoint.population.number, trace_fraction);
        EXPECT_LT(receiver.native_segment_mass_kg(block) / (gas_moles(endpoint.species) * molar_mass), trace_fraction);
    }

    const auto result = advance_eqmom_population_substepped(schema, input.species, input.population, events, controls);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    EXPECT_EQ(result.attempted_steps, 3u);
    EXPECT_EQ(result.refinements, 0u);
    EXPECT_EQ(result.crossing_refinements, 0u);
    ASSERT_EQ(result.replay.size(), 2u);
    for (std::size_t i = 0; i < result.replay.size(); ++i)
    {
        const auto& record = *result.replay[i];
        const auto& expected = i == 0 ? left : right;
        const auto& actual = record.crossings.at(0);
        EXPECT_EQ(record.start_time_s, .5 * i);
        EXPECT_EQ(record.duration_s, .5);
        EXPECT_EQ(actual.forward_count, expected.forward_count);
        EXPECT_EQ(actual.left_incidence, expected.left_incidence);
    }
    EXPECT_EQ(result.replay[1]->predecessor_moments.moments, result.replay[0]->successor_moments.moments);
    EXPECT_EQ(result.endpoint->moments.moments, second.endpoint->moments.moments);
    const auto received = result.endpoint->moments.segment(schema, 1);
    EXPECT_NEAR(received.front() / forward, 1., 64 * std::numeric_limits<double>::epsilon());
    EXPECT_NEAR(full.endpoint->moments.segment(schema, 1).front() / received.front(), .52, .01);
    EXPECT_EQ(result.crossings.at(0).forward_count, forward);
    EXPECT_EQ(result.crossings.at(0).left_incidence.at(0), forward_kg);
    for (const auto& join : result.crossings)
    {
        EXPECT_EQ(join.backward_count, 0.);
        EXPECT_EQ(join.right_incidence.at(0), 0.);
        if (join.right_segment != 1)
        {
            EXPECT_EQ(join.forward_count, 0.);
            EXPECT_EQ(join.left_incidence.at(0), 0.);
        }
    }

    EXPECT_EQ(result.endpoint->population.number, number);
    const auto& final = result.endpoint->species;
    const double gas = gas_moles(final), original_gas = gas_moles(input.species);
    EXPECT_GT(gas, original_gas);
    EXPECT_EQ(gas, gas_moles(second.endpoint->species));
    const double final_dissolved = final.amount(schema.catalog(), film_species, SpeciesPhase::Dissolved);
    EXPECT_LT(final_dissolved, dissolved);
    EXPECT_NEAR((gas + final_dissolved) / (original_gas + dissolved), 1., 64 * std::numeric_limits<double>::epsilon());
}

TEST(EqmomOverlapTest, NativeBackwardSubdivisionsPreserveHermiteSurvivalAtEveryJoin)
{
    const auto schema = eqmom_test::native_overlap_schema();
    const eqmom_source_detail::EqmomOverlap router(schema);
    constexpr double tol = 64 * std::numeric_limits<double>::epsilon();
    for (std::size_t j = 0; j < 3; ++j)
    {
        SCOPED_TRACE(j);
        const double lo = schema.segments()[j + 1].lower_mass_kg, hi = schema.segments()[j].upper_mass_kg;
        const double from = eqmom_test::overlap_mass(schema, j, .5), to = eqmom_test::overlap_mass(schema, j, .25);
        const auto right = [&](double mass)
        {
            const double z = root_gap(lo, mass) / root_gap(lo, hi);
            return z * z * (3 - 2 * z);
        };
        const double remaining = right(to) / right(from);
        const double kg = (1 - remaining) * eqmom_test::analytic_crossing_mass(
                                                std::cbrt(lo), std::cbrt(hi), std::cbrt(from), std::cbrt(to));
        for (const unsigned steps : {1, 2, 4, 8, 16})
        {
            SCOPED_TRACE(steps);
            detail::CompensatedSum<double> transferred, crossing;
            double donor = 1., before = from;
            for (unsigned i = 1; i <= steps; ++i)
            {
                const double after = std::lerp(from, to, double(i) / steps);
                const auto route = router.route(j + 1, before, after, donor);
                detail::CompensatedSum<double> stay;
                route.for_each(
                    [&](std::size_t r, double w)
                    {
                        if (r == j)
                        {
                            transferred += w;
                            crossing += w * router.crossing_mass_kg(j, before, after);
                        }
                        else
                        {
                            EXPECT_EQ(r, j + 1);
                            stay += w;
                        }
                    });
                donor = stay.value();
                before = after;
            }
            EXPECT_NEAR(donor, remaining, tol * remaining);
            EXPECT_NEAR(transferred.value(), 1 - remaining, tol * (1 - remaining));
            EXPECT_NEAR(crossing.value(), kg, tol * kg);
        }
    }
}
} // namespace
} // namespace SimpleFluid::Reacting
