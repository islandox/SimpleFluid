#include "MoM/EqmomPopulationEvents.hh"
#include "MoM/unitTests/EqmomNativeOverlapFixture.hh"
#include "MoM/unitTests/EqmomOverlapReference.hh"
#include "utils/CompensatedSum.hh"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace
{
using Sum = detail::CompensatedSum<double>;
using Phase = SpeciesPhase;
constexpr SpeciesId species_id = 7;
constexpr double duration = .5, initial_liquid = 64.;
constexpr std::array equilibrium{24., 90.}, band_lower{.75, 1.5}, band_upper{1., 2.};
constexpr double anchor_count = 0x1p-8, anchor_mass = 4096.;
constexpr std::array beta22{1., .5, .3, .2, 1. / 7.};

constexpr double cube(double u)
{
    return u * u * u;
}

double film_coefficient(double kg)
{
    if (kg >= 32.)
        return 0.;
    const double m2 = kg * kg;
    return .05 + .5 * m2 * m2 / (cube(.4) * .4 + m2 * m2);
}

struct Leg
{
    std::array<double, 5> moments{};
    std::array<std::array<double, 2>, 2> traffic{}; // Hard and smooth labels, then join.
};

struct Particle
{
    double count, kg;
    std::array<std::array<double, 3>, 2> labels;
};

void reference_crossings(Particle& p, double post, bool smooth, bool grow, std::array<double, 2>& kg)
{
    const auto right_weight = [](std::size_t join, double u)
    {
        const double s = std::clamp((u - band_lower[join]) / (band_upper[join] - band_lower[join]), 0., 1.);
        return s * s * (3 - 2 * s);
    };
    const double before = std::cbrt(p.kg), after = std::cbrt(post);
    const auto& before_label = p.labels[smooth];
    std::array<double, 3> next{};
    for (std::size_t donor = 0; donor < before_label.size(); ++donor)
    {
        double transferred = before_label[donor];
        std::size_t r = donor;
        while (transferred > 0 && (grow ? r < band_upper.size() : r > 0))
        {
            const auto join = grow ? r : r - 1;
            double stay;
            if (!smooth)
                stay = grow ? after < band_upper[join] : after >= band_upper[join];
            else if (grow)
                stay = after >= band_upper[join]   ? 0.
                       : after <= band_lower[join] ? 1.
                                                   : (1 - right_weight(join, after)) / (1 - right_weight(join, before));
            else
                stay = after <= band_lower[join]   ? 0.
                       : after >= band_upper[join] ? 1.
                                                   : right_weight(join, after) / right_weight(join, before);
            next[r] += stay * transferred;
            transferred *= 1 - stay;
            if (transferred > 0)
            {
                const double mass =
                    smooth ? eqmom_test::analytic_crossing_mass(band_lower[join], band_upper[join], before, after)
                           : cube(band_upper[join]);
                kg[join] += transferred * mass;
            }
            r = grow ? r + 1 : r - 1;
        }
        next[r] += transferred;
    }
    p.labels[smooth] = next;
}

std::array<Leg, 2> reference_cycle(unsigned particles, unsigned steps)
{
    // Exact Beta(2,2) bin weights at the corresponding root-mass midpoints.
    const auto cdf = [](double u) { return u * u * (3 - 2 * u); };
    std::vector<Particle> ensemble;
    ensemble.reserve(particles);
    for (unsigned i = 0; i < particles; ++i)
    {
        const double count = cdf(double(i + 1) / particles) - cdf(double(i) / particles);
        const std::array label{count, 0., 0.};
        ensemble.push_back({count, cube((i + .5) / particles), {label, label}});
    }
    const double dt = duration / steps;
    std::vector<double> alpha(ensemble.size());
    double dissolved = initial_liquid;
    std::array<Leg, 2> cycle{};
    for (std::size_t leg = 0; leg < cycle.size(); ++leg)
    {
        const double saturation = equilibrium[leg];
        for (unsigned i = 0; i < steps; ++i)
        {
            for (std::size_t j = 0; j < ensemble.size(); ++j)
                alpha[j] = dt * film_coefficient(ensemble[j].kg);
            double lo = 0., hi = std::max(dissolved, saturation);
            for (unsigned iteration = 0; iteration < 52; ++iteration)
            {
                const double trial = std::midpoint(lo, hi);
                Sum balance;
                balance += trial - dissolved;
                for (std::size_t j = 0; j < ensemble.size(); ++j)
                {
                    const auto& p = ensemble[j];
                    balance += p.count * std::max(-p.kg, alpha[j] * (trial - saturation));
                }
                if (balance.value() > 0)
                    hi = trial;
                else
                    lo = trial;
            }
            dissolved = std::midpoint(lo, hi);
            for (std::size_t j = 0; j < ensemble.size(); ++j)
            {
                auto& p = ensemble[j];
                if (p.count == 0)
                    continue;
                const double post = std::max(0., std::fma(alpha[j], dissolved - saturation, p.kg));
                reference_crossings(p, post, false, leg == 0, cycle[leg].traffic[0]);
                if (post > 0)
                    reference_crossings(p, post, true, leg == 0, cycle[leg].traffic[1]);
                else
                    p.count = 0.;
                p.kg = post;
            }
        }
        std::array<Sum, 5> moments;
        for (const auto& p : ensemble)
        {
            double term = p.count;
            const double u = std::cbrt(p.kg);
            for (auto& order : moments)
            {
                order += term;
                term *= u;
            }
        }
        for (std::size_t k = 0; k < moments.size(); ++k)
            cycle[leg].moments[k] = moments[k].value();
    }
    return cycle;
}

struct PhaseBinding
{
    enum class Role
    {
        DispersedGas
    } role = Role::DispersedGas;
    std::string_view identity = "bubbles";
};

std::optional<std::array<Leg, 2>> eqmom_cycle(bool smooth, unsigned steps)
{
    const auto catalog = std::make_shared<const SpeciesCatalog>(std::vector<SpeciesDefinition>{
        {species_id, "A", 1., {{"A", 1}}, {Phase::Dissolved, Phase::Dispersed, Phase::Resolved}}});
    constexpr auto cubic = EqmomCoordinateKind::CubeRootPhysicalMass;
    std::vector<EqmomSegmentSpec> specs{{0., 1., EqmomKernelKind::Beta, 2, 3, 0, cubic},
        {1., 8., EqmomKernelKind::Beta, 2, 3, 1, cubic}, {8., 27., EqmomKernelKind::Beta, 2, 3, 2, cubic},
        {27., std::numeric_limits<double>::infinity(), EqmomKernelKind::ShiftedGamma, 2, 3, 3, cubic}};
    if (smooth)
        specs = make_eqmom_overlapping_segments(std::move(specs), {.75, .75, 1.});
    const EqmomPopulationSchema schema{catalog, catalog->fingerprint(), "bubbles", PhaseBinding{}, 1.,
        {{species_id, 1.}}, std::move(specs), EqmomLowerBoundaryPolicy::OpenZero, EqmomUpperBoundaryPolicy::Unbounded,
        {.inversion = EqmomInversionVersion::StrictCentered}};
    EqmomExpandedMoments raw{std::vector<double>(schema.total_moment_width())};
    std::ranges::copy(beta22, raw.segment(schema, 0).begin());
    double anchor_order = anchor_count;
    for (double& order : raw.segment(schema, 3))
    {
        order = anchor_order;
        anchor_order *= 13.; // root 16 minus the anchor segment origin at root 3
    }
    constexpr double initial_gas = beta22[3] + anchor_count * anchor_mass;
    CellSpeciesState species(*catalog);
    species.dispersedPopulations = {{"bubbles", {initial_gas}}};
    species.set_amount(*catalog, species_id, Phase::Dissolved, initial_liquid);
    EqmomPopulationState state{
        1. + anchor_count, eqmom_pack_moments(schema, 1. + anchor_count, std::array{initial_gas}, raw)};

    std::array<Leg, 2> cycle{};
    const double dt = duration / steps;
    for (std::size_t leg = 0; leg < cycle.size(); ++leg)
    {
        auto& sample = cycle[leg];
        for (unsigned i = 0; i < steps; ++i)
        {
            EqmomEventBatch events;
            events.family_fingerprint = schema.fingerprint();
            events.step_id = 17;
            events.duration_s = dt;
            events.start_time_s = duration * leg + dt * i;
            events.lower_outlet = EqmomPhaseExchange::Dissolved;
            events.film = EqmomImplicitFilm{species_id, 1.,
                [saturation = equilibrium[leg]](const EqmomSecondaryPoint& p, std::uint32_t)
                { return EqmomFilmValues{film_coefficient(p.physical_mass_kg), 1., saturation}; }};
            auto result = advance_eqmom_population(schema, species, state, events);
            if (!result.accepted())
            {
                ADD_FAILURE() << "overlap=" << smooth << " leg=" << leg << " substep=" << i << ' ' << result.diagnostic;
                return std::nullopt;
            }

            auto& end = *result.endpoint;
            std::array<Sum, 5> moments;
            for (const auto& p : end.quadrature.points)
            {
                if (p.segment_index == 3)
                    continue;
                const double u = std::cbrt(p.physical_mass_kg);
                double term = p.weight;
                for (auto& order : moments)
                {
                    order += term;
                    term *= u;
                }
            }
            for (std::size_t k = 0; k < moments.size(); ++k)
                sample.moments[k] = moments[k].value();
            for (std::size_t j = 0; j < sample.traffic[smooth].size(); ++j)
            {
                const auto& join = result.crossings[j];
                sample.traffic[smooth][j] +=
                    smooth ? (leg == 0 ? join.left_incidence.front() : join.right_incidence.front())
                           : join.boundary_mass_kg * (leg == 0 ? join.forward_count : join.backward_count);
            }

            const double dissolved = end.species.amount(*catalog, species_id, Phase::Dissolved);
            const double gas = end.species.amount(*catalog, species_id, Phase::Dispersed, schema.population());
            EXPECT_NEAR(gas + dissolved, initial_gas + initial_liquid,
                (initial_gas + initial_liquid) * 4096 * std::numeric_limits<double>::epsilon());
            EXPECT_EQ(dissolved > equilibrium[leg], leg == 0);
            species = std::move(end.species);
            state = std::move(end.population);
        }
    }
    return cycle;
}

std::array<double, 2> max_cycle_errors(
    const std::array<Leg, 2>& actual, const std::array<Leg, 2>& expected, bool smooth)
{
    std::array<double, 2> error{};
    for (std::size_t leg = 0; leg < actual.size(); ++leg)
    {
        // Gate 5 compares M0 through M3. The report also records M4.
        for (std::size_t k = 0; k < 4; ++k)
        {
            const double peak = std::max(expected[0].moments[k], expected[1].moments[k]);
            error[0] = std::max(error[0], std::abs(actual[leg].moments[k] - expected[leg].moments[k]) / peak);
        }
        for (std::size_t j = 0; j < actual[leg].traffic[smooth].size(); ++j)
        {
            const double total = expected[0].traffic[smooth][j] + expected[1].traffic[smooth][j];
            error[1] =
                std::max(error[1], std::abs(actual[leg].traffic[smooth][j] - expected[leg].traffic[smooth][j]) / total);
        }
    }
    return error;
}

TEST(EqmomOverlapTest, SchemeAResolvedReversalImprovesMomentAndJoinMassAccuracy)
{
    // Resolve the smaller difference between the two closures with
    // another temporal refinement. Retain the previous reference and
    // require both independent uncertainty estimates to improve.
    const auto reference = reference_cycle(4096, 128);
    const auto fewer_particles = reference_cycle(2048, 128);
    const auto larger_steps = reference_cycle(4096, 64);
    const auto coarse_space = reference_cycle(2048, 64);
    const auto coarse_time = reference_cycle(4096, 32);
    for (const bool smooth : {false, true})
        for (const auto& leg : reference)
            for (const double mass : leg.traffic[smooth])
                ASSERT_GT(mass, 0.);

    for (const unsigned steps : {8, 16})
    {
        SCOPED_TRACE(steps);
        std::array<std::array<double, 2>, 2> error{}, uncertainty{};
        for (const bool smooth : {false, true})
        {
            const auto actual = eqmom_cycle(smooth, steps);
            ASSERT_TRUE(actual);
            error[smooth] = max_cycle_errors(*actual, reference, smooth);
            const auto space = max_cycle_errors(fewer_particles, reference, smooth);
            const auto time = max_cycle_errors(larger_steps, reference, smooth);
            const auto previous_space = max_cycle_errors(coarse_space, larger_steps, smooth);
            const auto previous_time = max_cycle_errors(coarse_time, larger_steps, smooth);
            for (std::size_t metric = 0; metric < error[smooth].size(); ++metric)
            {
                uncertainty[smooth][metric] = space[metric] + time[metric];
                EXPECT_LT(uncertainty[smooth][metric], previous_space[metric] + previous_time[metric]);
            }
            const auto key = std::to_string(steps) + (smooth ? "_overlap" : "_hard");
            RecordProperty(
                "coarse_errors_" + key, ::testing::PrintToString(max_cycle_errors(*actual, larger_steps, smooth)));
            RecordProperty("max_errors_" + key, ::testing::PrintToString(error[smooth]));
            RecordProperty("reference_uncertainty_" + key, ::testing::PrintToString(uncertainty[smooth]));
            for (std::size_t leg = 0; leg < actual->size(); ++leg)
            {
                const auto leg_key = key + "_leg_" + std::to_string(leg);
                RecordProperty("physical_" + leg_key, ::testing::PrintToString((*actual)[leg].moments));
                RecordProperty("traffic_kg_" + leg_key, ::testing::PrintToString((*actual)[leg].traffic[smooth]));
                RecordProperty("particle_kg_" + leg_key, ::testing::PrintToString(reference[leg].traffic[smooth]));
            }
        }
        for (std::size_t metric = 0; metric < error[0].size(); ++metric)
        {
            SCOPED_TRACE(metric);
            EXPECT_GT(error[0][metric] - error[1][metric], uncertainty[0][metric] + uncertainty[1][metric]);
        }
    }
}

TEST(EqmomOverlapTest, NativeFilmCrossesThreeJoinsInOneDisplacementBothWays)
{
    const auto schema = eqmom_test::native_overlap_schema();
    const double small = eqmom_test::overlap_mass(schema, 0, -.5);
    const double large = eqmom_test::overlap_mass(schema, 2, 1.5);
    for (const bool forward : {false, true})
    {
        SCOPED_TRACE(forward);
        const auto donor = forward ? 0u : 3u, destination = 3u - donor;
        const double from = forward ? small : large, to = forward ? large : small;
        eqmom_test::NativeOverlapInput input(schema);
        input.atom(donor, from);
        // An interior Beta supplies a well-resolved compact mass pivot for the moving atom.
        input.beta22(1, 4096.);
        std::array<double, 4> change{};
        change[donor] = to - from;
        const auto result = input.move_atoms(change);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        ASSERT_EQ(result.crossings.size(), 3u);
        for (std::size_t j = 0; j < 3; ++j)
        {
            SCOPED_TRACE(j);
            const auto& traffic = result.crossings[j];
            EXPECT_EQ(traffic.forward_count, forward ? 1. : 0.);
            EXPECT_EQ(traffic.backward_count, forward ? 0. : 1.);
            const double expected =
                eqmom_test::analytic_crossing_mass(std::cbrt(schema.segments()[j + 1].lower_mass_kg),
                    std::cbrt(schema.segments()[j].upper_mass_kg), std::cbrt(from), std::cbrt(to));
            EXPECT_NEAR((forward ? traffic.left_incidence : traffic.right_incidence).at(0), expected,
                64 * std::numeric_limits<double>::epsilon() * expected);
            EXPECT_EQ((forward ? traffic.right_incidence : traffic.left_incidence).at(0), 0.);
        }
        const auto& end = *result.endpoint;
        EXPECT_EQ(end.moments.segment(schema, donor)[0], 0.);
        EXPECT_EQ(end.moments.segment(schema, 1)[0], 4096.);
        EXPECT_EQ(end.moments.segment(schema, 2)[0], 0.);
        const auto arrived = end.quadrature.segment(destination);
        ASSERT_EQ(arrived.size(), 1u);
        EXPECT_EQ(arrived.front().weight, 1.);
        // A large shrink subtracts two masses of the original scale.
        EXPECT_NEAR(arrived.front().physical_mass_kg, to, 64 * std::numeric_limits<double>::epsilon() * large);
    }
}

TEST(EqmomOverlapTest, NativeFilmRetainsOpposingConditionalCountsAndUnequalCrossingMasses)
{
    const auto schema = eqmom_test::native_overlap_schema();
    const double from = eqmom_test::overlap_mass(schema, 0, .5);
    const double grown = eqmom_test::overlap_mass(schema, 0, .75);
    const double shrunk = eqmom_test::overlap_mass(schema, 0, .25);
    eqmom_test::NativeOverlapInput input(schema);
    input.atom(0, from);
    input.atom(1, from);
    input.beta22(2);
    const auto result = input.move_atoms({grown - from, shrunk - from, 0., 0.});
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    const auto& traffic = result.crossings.at(0);
    // At the midpoint both labels have survival 1/2. H(1/4)=5/32.
    constexpr double transferred = 1. - (5. / 32) / .5;
    constexpr double tol = 4096 * std::numeric_limits<double>::epsilon();
    EXPECT_NEAR(traffic.forward_count, transferred, tol * transferred);
    EXPECT_NEAR(traffic.backward_count, transferred, tol * transferred);
    EXPECT_NEAR(traffic.net_count, 0., tol * transferred);
    const auto kg = [&](double to)
    {
        return transferred * eqmom_test::analytic_crossing_mass(std::cbrt(schema.segments()[1].lower_mass_kg),
                                 std::cbrt(schema.segments()[0].upper_mass_kg), std::cbrt(from), std::cbrt(to));
    };
    EXPECT_NEAR(traffic.left_incidence.at(0), kg(grown), tol * kg(grown));
    EXPECT_NEAR(traffic.right_incidence.at(0), kg(shrunk), tol * kg(shrunk));
    EXPECT_NEAR(traffic.scaled_moments[1] * schema.mass_scale_kg(), kg(grown) - kg(shrunk), tol * kg(grown));
    for (std::size_t r = 0; r < 2; ++r)
    {
        const auto native = result.endpoint->moments.segment(schema, r);
        EXPECT_NEAR(native[0], 1., tol);
        const double b = std::cbrt(schema.segments()[r].lower_mass_kg);
        const double a = std::cbrt(schema.segments()[r].upper_mass_kg) - b;
        const double x = (std::cbrt(grown) - b) / a, y = (std::cbrt(shrunk) - b) / a;
        const auto phi = [&](double u) { return u * u * (3 * b + a * u) / (3 * b + a); };
        const double fraction = r == 0 ? 1 - transferred : transferred;
        EXPECT_NEAR(native[1], std::lerp(y, x, fraction), tol * native[1]);
        EXPECT_NEAR(native[2], std::lerp(phi(y), phi(x), fraction), tol * native[2]);
    }
}
} // namespace
} // namespace SimpleFluid::Reacting
