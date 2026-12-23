/** @file EqmomFilmRuleReuseTests.cc
 * @brief Exact predecessor restrictions, scratch isolation and native publication.
 */
#include "MoM/details/EqmomPopulationEventWork.hh"
#include "MoM/details/EqmomPopulationFilmSolve.hh"
#include "MoM/unitTests/EqmomNativeOverlapFixture.hh"

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdlib>
#include <future>
#include <iostream>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace SimpleFluid::Reacting
{
namespace
{
namespace E = eqmom_event_detail;

void compare_film(const EqmomPopulationAdvance& observed, const EqmomPopulationAdvance& reference)
{
    ASSERT_TRUE(observed.accepted()) << observed.diagnostic;
    ASSERT_TRUE(reference.accepted()) << reference.diagnostic;
    EXPECT_EQ(observed.endpoint->moments.moments, reference.endpoint->moments.moments);
    EXPECT_EQ(observed.endpoint->species.amounts, reference.endpoint->species.amounts);
    EXPECT_EQ(observed.endpoint->population.shape.extra_scalars, reference.endpoint->population.shape.extra_scalars);
    ASSERT_EQ(observed.replay.size(), 1u);
    ASSERT_EQ(reference.replay.size(), 1u);
    const auto& a = *observed.replay.front();
    const auto& b = *reference.replay.front();
    EXPECT_EQ(a.signed_moment_change.moments, b.signed_moment_change.moments);
    ASSERT_TRUE(a.dissolved_film && b.dissolved_film);
    ASSERT_FALSE(a.crossings.empty());
    ASSERT_FALSE(b.crossings.empty());
    EXPECT_EQ(a.dissolved_film->grouped_material, b.dissolved_film->grouped_material);
    EXPECT_EQ(a.crossings.front().scaled_moments, b.crossings.front().scaled_moments);
    ASSERT_EQ(a.allocations.size(), b.allocations.size());
    for (std::size_t i = 0; i < a.allocations.size(); ++i)
    {
        const auto& x = a.allocations[i];
        const auto& y = b.allocations[i];
        EXPECT_EQ(x.kind, y.kind);
        EXPECT_EQ(x.donor_segment, y.donor_segment);
        EXPECT_EQ(x.second_donor_segment, y.second_donor_segment);
        EXPECT_EQ(x.count, y.count);
        EXPECT_EQ(x.donor_mass_kg, y.donor_mass_kg);
        EXPECT_EQ(x.product_mass_kg, y.product_mass_kg);
        EXPECT_EQ(x.family_mole_change, y.family_mole_change);
    }
}

TEST(EqmomFilmRuleReuseTest, LiftedExchangeFloorKeepsNativeOrdersAndDirectionalSupport)
{
    // Two native orders, one join and the five cell channels.
    constexpr double tolerance = 2e-9;
    std::array<double, 11> a;
    a.fill(1.e-20);
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        SCOPED_TRACE(i);
        auto b = a;
        b[i] *= 2;
        const auto compare = [&](double count, double mass, int shift)
        { return E::same_routed_signature(a, b, tolerance, 2, count, mass, shift); };
        const bool count = i == 2 || i == 4 || i == 8 || i == 10;
        EXPECT_FALSE(compare(1., 1., 0));
        EXPECT_EQ(compare(1., 0., 4), count);
        EXPECT_EQ(compare(0., 1., 4), !count && i >= 2);
        EXPECT_FALSE(compare(0., 0., 4));
        b[i] = -a[i];
        EXPECT_FALSE(compare(1., 1., 4));
        b[i] = 0;
        EXPECT_FALSE(compare(1., 1., 4));
    }
}

TEST(EqmomFilmRuleReuseTest, WheelerCacheSeparatesPolicyAndStandardReplay)
{
    using eqmom_source_detail::WheelerMode;
    const E::FilmRules::Key standard{};
    auto embedded = standard;
    embedded.k15 = true;
    EXPECT_FALSE(standard.matches(embedded));
    auto r6 = standard;
    r6.wheeler = WheelerMode::R6;
    auto r4 = r6;
    r4.wheeler = WheelerMode::R4;
    auto stress = r6;
    stress.wheeler = WheelerMode::All6;
    EXPECT_NE(standard, r6);
    EXPECT_NE(r6, r4);
    EXPECT_NE(r6, stress);
    auto speculative = r6;
    speculative.role = E::FilmRules::Role::Speculative;
    EXPECT_TRUE(speculative.matches(r6));
    EXPECT_FALSE(speculative.matches(standard));
    EXPECT_FALSE(speculative.matches(r4));
    EXPECT_FALSE(speculative.matches(stress));
}

// The unguarded R6 comparison exhausted the 50 micrometre donor at
// temporal node 4096 on [0.050331121602221598, 0.061263445767667048].
TEST(EqmomFilmRuleReuseTest, WheelerUnwindsThreeOccupiedDonorsBeforeSpendingDepth)
{
    using namespace eqmom_source_detail;
    constexpr auto flag = "SIMPLEFLUID_EQMOM_PEAK_WHEELER";
    struct Restore
    {
        const char* key;
        std::optional<std::string> old;
        ~Restore()
        {
            if (old)
                setenv(key, old->c_str(), 1);
            else
                unsetenv(key);
        }
    } restore{flag, {}};
    if (const auto* value = std::getenv(flag))
        restore.old = value;
    const auto schema = eqmom_test::native_overlap_schema();
    eqmom_test::NativeOverlapInput input(schema);
    std::ranges::copy(
        std::array{29082496710.468906, 1590100351.295223, 25120987.97312575}, input.moments.segment(schema, 0).begin());
    for (std::size_t r : {1u, 2u})
    {
        const auto spec = schema.segments()[r];
        const double b = std::cbrt(spec.lower_mass_kg), a = std::cbrt(spec.upper_mass_kg) - b;
        const double n = r == 1 ? 665.897 : .125, mean = .04, width = .01;
        const double m2 = mean * (mean + width) / (1 + width);
        const double m3 = m2 * (mean + 2 * width) / (1 + 2 * width);
        std::ranges::copy(
            std::array{n, n * mean, n * (3 * b * m2 + a * m3) / (3 * b + a)}, input.moments.segment(schema, r).begin());
    }
    input.pack(2.8707947814577777e-05);
    EqmomEventBatch events;
    events.family_fingerprint = schema.fingerprint();
    events.step_id = 11;
    events.substep_id = 100;
    events.start_time_s = .0225;
    events.duration_s = 102.4e-6;
    events.bulk_volume_m3 = 1.3628953392322849e-6;
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    events.film = EqmomImplicitFilm{7, 1.3627461292076972e-6,
        eqmom_test::rigid_law(1.0008873067979198e-08, 1512.939678613845, .0023873834597070028, 332.5000583546333,
            101325., .07103630912850387)};
    events.birth_equilibrium_mol_per_m3 = 20.4;
    constexpr EqmomBetaBirthWidth width{EqmomBetaBirthWidthBasis::FractionOfNearestEndpointDistance, .01};
    events.birth_kernels = {make_eqmom_beta_birth_for_mean_mass(
        schema, 1127163807453175.2, 2.2765802001421209e-21, width, EqmomPhaseExchange::Dissolved)};
    EqmomSubstepControls controls;
    controls.source.minimum_overlap_transfer_mass_kg = 1.6605390671738466e-27;
    controls.relative_tolerance = .02;
    controls.absolute_moment_tolerance = 0.;
    controls.max_halvings = 12;
    controls.absolute_mass_tolerance_kg = 3.321078134347693e-27;
    std::size_t scoped_attempts = 0, scoped_unwinds = 0;
    for (const char* mode : {"6", "6:all"})
    {
        SCOPED_TRACE(mode);
        ASSERT_EQ(setenv(flag, mode, 1), 0);
        PanelStatistics stats;
        SubstepSchedule schedule;
        const auto result = advance_window_substepped(schema, input.species, input.population, events, controls, {},
            &schedule, nullptr, true, nullptr, nullptr, PositiveRulePolicy::KernelAdapted, &stats);
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        EXPECT_EQ(schedule.leaves, (std::vector<std::uint32_t>{16, 17, 9, 10, 11, 24, 25, 13, 14, 30, 31}));
        EXPECT_EQ(result.replay.size(), 22u);
        EXPECT_EQ(result.attempted_steps, 63u);
        EXPECT_GT(stats.wheeler_attempts, scoped_attempts);
        EXPECT_EQ(stats.wheeler_attempts, stats.wheeler_certified + stats.wheeler_fallbacks);
        EXPECT_GT(stats.wheeler_unwinds, scoped_unwinds);
        scoped_attempts = stats.wheeler_attempts;
        scoped_unwinds = stats.wheeler_unwinds;
    }
}

TEST(EqmomFilmRuleReuseTest, PhysicalEnclosureSpansRigidTransferAndDragRegimes)
{
    using namespace eqmom_source_detail;
    constexpr double R = 8.31446261815324, temperature = 332.5, pressure = 101325., tension = .071, gravity = 9.81;
    constexpr double rho = 1513., viscosity = .00239;
    const auto mass = [](double r)
    { return (4 * std::numbers::pi / 3) * r * r * (pressure * r + 2 * tension) * .002 / (R * temperature); };
    std::array<unsigned, 5> regimes{};
    bool deformed = false, spherical = false;
    for (double center : {1e-7, 1e-6, 1e-5, 3e-5, 1e-3, 4e-3})
    {
        // Separate slip properties keep the transfer correlation within
        // its Re window even for the deformed Celata branch.
        const bool large = center >= 1e-3;
        const double transfer_rho = large ? 1. : rho, transfer_mu = large ? 10. : viscosity;
        const double lo = mass(center * .995), hi = mass(center * 1.005);
        for (double D : {1e-3, 1e-4, 1e-5, 1e-7, 1e-8, 5e-9, 1e-9, 1e-10, 1.22e-11, 1e-11, 1e-12, 1e-13})
        {
            const RigidFilmBounds envelope{
                D, transfer_rho, transfer_mu, .002, temperature, pressure, tension, 1e-5, rho, viscosity, gravity};
            const auto bounds = envelope(lo, hi, 0);
            if (!bounds)
                continue;
            for (unsigned j = 0; j <= 128; ++j)
            {
                const double n = std::lerp(lo, hi, j / 128.) / .002;
                const double rhs = n * R * temperature / (4 * std::numbers::pi / 3);
                const double seed = std::min(std::cbrt(rhs / pressure), std::sqrt(rhs / (2 * tension)));
                const auto bubble =
                    BubbleGasPhysics::solve_bubble_radius(n, pressure, tension, R, temperature, seed / 2, seed * 2);
                ASSERT_TRUE(bubble.converged);
                const double r = bubble.radius, p = pressure + 2 * tension / r;
                const auto slip = BubbleGasPhysics::celata2007_bubble_rise_velocity(
                    r, rho, p * .002 / (R * temperature), viscosity, tension, gravity);
                ASSERT_TRUE(slip.converged);
                const double sphere = 24 * (1 + .15 * std::pow(slip.reynolds, .687)) / slip.reynolds;
                deformed |= slip.drag_coefficient > 1.01 * sphere;
                spherical |= slip.drag_coefficient <= 1.01 * sphere;
                const auto transfer = BubbleGasPhysics::bubble_mass_transfer(
                    BubbleMassTransferMode::FengMichaelidesRigid, D, r, transfer_rho, transfer_mu, slip.velocity);
                const double pe = transfer.peclet;
                ++regimes[pe <= .3 ? 0 : pe < 1 ? 1 : pe <= 200 ? 2 : pe < 250 ? 3 : 4];
                ASSERT_LE(bounds->low.coefficient_m_per_s, transfer.coefficient);
                ASSERT_GE(bounds->high.coefficient_m_per_s, transfer.coefficient);
                ASSERT_LE(bounds->low.transfer_area_m2, 4 * std::numbers::pi * r * r);
                ASSERT_GE(bounds->high.transfer_area_m2, 4 * std::numbers::pi * r * r);
                ASSERT_LE(bounds->low.equilibrium_mol_per_m3, 1e-5 * p);
                ASSERT_GE(bounds->high.equilibrium_mol_per_m3, 1e-5 * p);
            }
        }
    }
    std::cout << "rigid enclosure samples=" << std::accumulate(regimes.begin(), regimes.end(), 0u) << " by regime";
    for (auto n : regimes)
        std::cout << ' ' << n;
    std::cout << '\n';
    for (auto count : regimes)
        EXPECT_GT(count, 0u);
    EXPECT_TRUE(deformed);
    EXPECT_TRUE(spherical);
    const RigidFilmBounds restricted{
        1e-8, rho, viscosity, .002, temperature, pressure, tension, 1e-5, rho, viscosity, gravity};
    EXPECT_FALSE(restricted(0., mass(1e-5), 0));
    EXPECT_FALSE(restricted(mass(1e-5), mass(.01), 0));
}

TEST(EqmomFilmRuleReuseTest, PhysicalRetentionKeepsFrozenIdentityAndShadowDecisions)
{
    using namespace eqmom_source_detail;
    constexpr auto flag = "SIMPLEFLUID_EQMOM_ADAPTED_RETENTION";
    struct Restore
    {
        const char* key;
        std::optional<std::string> saved;
        ~Restore()
        {
            if (saved)
                setenv(key, saved->c_str(), 1);
            else
                unsetenv(key);
        }
    } restore{flag, {}};
    if (auto* old = std::getenv(flag))
        restore.saved = old;
    const auto schema = eqmom_test::native_overlap_schema();
    eqmom_test::NativeOverlapInput input(schema);
    const auto spec = schema.segments()[1];
    const double b = std::cbrt(spec.lower_mass_kg), a = std::cbrt(spec.upper_mass_kg) - b;
    constexpr double n = 665.897, mean = .04, width = .01;
    constexpr double m2 = mean * (mean + width) / (1 + width), m3 = m2 * (mean + 2 * width) / (1 + 2 * width);
    std::ranges::copy(
        std::array{n, n * mean, n * (3 * b * m2 + a * m3) / (3 * b + a)}, input.moments.segment(schema, 1).begin());
    input.pack(2.8707947814577777e-05);
    EqmomEventBatch batch;
    batch.family_fingerprint = schema.fingerprint();
    batch.duration_s = 3.125e-6;
    auto law = eqmom_test::rigid_law(1e-8, 1513., .00239, 332.5, 101325., .071);
    auto plain = law.with_enclosure({});
    EXPECT_TRUE(law.matches(plain));
    EXPECT_TRUE(plain.matches(law));
    EXPECT_FALSE(plain.enclosure());
    ASSERT_TRUE(law.enclosure());
    batch.film = EqmomImplicitFilm{7, 1.3627461292076972e-6, law};
    E::FilmCoefficientReuse reuse;
    ASSERT_TRUE(reuse.begin(*batch.film));
    PanelStatistics stats;
    auto run = [&](const char* mode)
    {
        if (mode)
            setenv(flag, mode, 1);
        else
            unsetenv(flag);
        stats = {};
        return E::advance_trial(
            schema, input.species, input.population, batch, {}, nullptr, false, {.panel_stats = &stats});
    };
    const auto reference = run("0");
    ASSERT_TRUE(reference.accepted()) << reference.diagnostic;
    const auto shadow = run("shadow");
    compare_film(shadow, reference);
    EXPECT_GT(stats.retention_adapted_used, 0u);
    EXPECT_LT(stats.retention_adapted_nodes, stats.retention_legacy_nodes);
    EXPECT_EQ(stats.retention_shadow_decision_flips, 0u);
    const auto active = run("1");
    ASSERT_TRUE(active.accepted()) << active.diagnostic;
    EXPECT_GT(stats.retention_adapted_used, 0u);
    EXPECT_EQ(active.endpoint->moments.moments, reference.endpoint->moments.moments);
    EXPECT_EQ(active.endpoint->species.amounts, reference.endpoint->species.amounts);
    compare_film(run(nullptr), active);
    EXPECT_GT(stats.retention_adapted_used, 0u);
    batch.film->values = plain;
    compare_film(run("1"), reference);
    EXPECT_EQ(stats.retention_eligible, 0u);
}

TEST(EqmomFilmRuleReuseTest, RetentionFloorEqualityAndOccupiedExitAreStrict)
{
    eqmom_source_detail::FilmTransfer transfer;
    transfer.mass_bound.add({.25, .5});
    EXPECT_FALSE(transfer.retain(.125));
    EXPECT_TRUE(transfer.retain(std::nextafter(.125, 1.)));
    transfer.occupied_exit = true;
    EXPECT_FALSE(transfer.retain(1.));
}

TEST(EqmomFilmRuleReuseTest, CertifiedInteriorRetentionAndShadowKeepFilmAndRawHistory)
{
    constexpr auto flag = "SIMPLEFLUID_EQMOM_ADAPTED_RETENTION";
    struct Restore
    {
        const char* key;
        std::optional<std::string> old;
        ~Restore()
        {
            if (old)
                setenv(key, old->c_str(), 1);
            else
                unsetenv(key);
        }
    } restore{flag, {}};
    if (const auto* saved = std::getenv(flag))
        restore.old = saved;
    const auto schema = eqmom_test::native_overlap_schema();
    eqmom_test::NativeOverlapInput input(schema);
    input.beta22(0);
    input.pack(1.);
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate(schema, 0);
    const double a = coordinate.local_to_physical_mass_kg(.25), b = coordinate.local_to_physical_mass_kg(.5);
    // Two drive reversals delimit a strictly interior parent. Even the
    // maximum permitted displacement is below half a kg spacing.
    E::EnclosedFilmLaw law{[=](double kg, unsigned) { return EqmomFilmValues{1e-60, 1., kg > a && kg < b ? .5 : 1.5}; },
        [](double, double, unsigned) { return E::EnclosedFilmLaw::Bounds{{1e-60, 1., .5}, {1e-60, 1., 1.5}}; }};
    EqmomEventBatch events;
    events.family_fingerprint = schema.fingerprint();
    events.duration_s = 1.;
    events.film = EqmomImplicitFilm{7, 1., law};
    std::optional<E::ClosureStorage> shared;
    eqmom_source_detail::PanelStatistics stats;
    const auto run = [&](const char* mode, unsigned depth = 6)
    {
        setenv(flag, mode, 1);
        stats = {};
        EqmomSourceControls controls;
        controls.max_panel_refinements = depth;
        return E::advance_trial(schema, input.species, input.population, events, controls, nullptr, false,
            {.shared = &shared, .panel_stats = &stats});
    };
    auto reference = run("0");
    ASSERT_TRUE(reference.accepted()) << reference.diagnostic;
    ASSERT_TRUE(shared);
    EXPECT_TRUE(shared->film_rules.parents.empty());
    for (auto mode : {"shadow", "1"})
    {
        compare_film(run(mode), reference);
        EXPECT_GT(stats.retention_total, stats.retention_eligible);
        EXPECT_GT(stats.retention_adapted_used, 0u);
        EXPECT_EQ(stats.retention_shadow_decision_flips, 0u);
        if (std::string_view(mode) == "shadow")
            EXPECT_GT(stats.retention_legacy_nodes, stats.retention_adapted_nodes);
        else
            EXPECT_EQ(stats.retention_legacy_nodes, 0u);
        ASSERT_FALSE(shared->film_rules.parents.empty());
        auto key = shared->film_rules.parents.front().key;
        EXPECT_EQ(key.role, E::FilmRules::Role::AdaptedRetention);
        key.role = E::FilmRules::Role::Standard;
        EXPECT_NE(key, shared->film_rules.parents.front().key);
    }
    // No callback may authorize a parent when its enclosure is unavailable.
    auto rejected = law;
    rejected.enclose = [](double, double, unsigned) -> std::optional<E::EnclosedFilmLaw::Bounds>
    { throw std::invalid_argument("unresolved panel"); };
    events.film->values = rejected;
    compare_film(run("1"), reference);
    EXPECT_EQ(stats.retention_eligible, 0u);
    events.film->values = law;
    const auto shallow = run("0", 1);
    EXPECT_EQ(run("1", 1).status, shallow.status);
    EXPECT_EQ(stats.retention_eligible, 0u);
    events.film->values = [law](const EqmomSecondaryPoint& p, unsigned regime) { return law(p, regime); };
    compare_film(run("1"), reference);
    EXPECT_EQ(stats.retention_eligible, 0u);
    // A single drive reversal leaves just one interior panel, starting
    // within the positive-minimum layer. A second reversal would also
    // create a separate, eligible identity panel above it.
    auto near = law;
    const double edge = coordinate.local_to_physical_mass_kg(.0001);
    ASSERT_LT(edge, 4 * schema.segments()[0].lower_mass_kg);
    near.evaluate = [=](double kg, unsigned) { return EqmomFilmValues{1e-60, 1., kg > edge ? .5 : 1.5}; };
    events.film->values = near;
    const auto boundary = run("0");
    compare_film(run("1"), boundary);
    EXPECT_EQ(stats.retention_eligible, 0u);

    // A nonzero, cancellation-sensitive displacement must not pass the
    // rounded-identity test or change the original lower-exit rejection.
    auto small = law;
    small.evaluate = [=](double kg, unsigned) { return EqmomFilmValues{1e-23, 1., kg > a && kg < b ? .5 : 1.5}; };
    small.enclose = [](double, double, unsigned)
    { return E::EnclosedFilmLaw::Bounds{{1e-23, 1., .5}, {1e-23, 1., 1.5}}; };
    events.film->values = small;
    const auto exit = run("0");
    ASSERT_FALSE(exit.accepted());
    const auto retry = run("1");
    EXPECT_EQ(retry.status, exit.status);
    EXPECT_EQ(retry.diagnostic, exit.diagnostic);
    EXPECT_EQ(stats.retention_eligible, 0u);

    // A wider valid enclosure cannot exclude cancellation or occupied exits.
    law.enclose = [](double, double, unsigned) { return E::EnclosedFilmLaw::Bounds{{0., 0., 0.}, {1., 1., 2.}}; };
    events.film->values = law;
    compare_film(run("1"), reference);
    EXPECT_EQ(stats.retention_eligible, 0u);
}

TEST(EqmomFilmRuleReuseTest, DisplacementCachesOnlyCertifiedCoordinatesForTheSameLayout)
{
    const auto schema = eqmom_test::native_overlap_schema();
    const auto shifted = eqmom_test::run22_schema();
    using namespace eqmom_source_detail;
    const EqmomOverlap overlap(schema), other(shifted);
    const double kg = eqmom_test::overlap_mass(schema, 0, .5);
    for (const auto before : {std::nextafter(kg, 0.), std::nextafter(kg, 2 * kg)})
    {
        FilmGeometry geometry(before, kg);
        for (auto r : {1u, 0u, 1u})
        {
            EXPECT_EQ(geometry.coordinate(overlap.coordinate(r)), overlap.coordinate(r).physical_mass_kg_to_local(kg));
            EXPECT_EQ(geometry.coordinate(other.coordinate(r)), other.coordinate(r).physical_mass_kg_to_local(kg));
        }
        EXPECT_EQ(
            overlap.crossing_mass_kg(0, geometry.start, geometry.finish), overlap.crossing_mass_kg(0, before, kg));
        const auto donor = before < kg ? 0u : 1u;
        const auto cached = geometry.certified_receiver();
        const EqmomMassAbscissa same(kg), changed(before);
        for (auto r : {0u, 1u})
        {
            const auto mapping = overlap.coordinate(r), different = other.coordinate(r);
            EXPECT_EQ(cached.coordinate(mapping, same), mapping.physical_mass_kg_to_local(same));
            EXPECT_EQ(cached.coordinate(mapping, changed), mapping.physical_mass_kg_to_local(changed));
            EXPECT_EQ(cached.coordinate(different, same), different.physical_mass_kg_to_local(same));
        }
        for (const auto count : {1., 0x1p-1024})
        {
            FilmTransfer fresh, reused;
            fresh.add(schema, overlap, donor, before, kg, count);
            reused.add(schema, overlap, donor, geometry, count);
            EXPECT_EQ(fresh.width, reused.width);
            for (std::size_t k = 0; k < fresh.width; ++k)
                EXPECT_EQ(fresh.moments[k].value(), reused.moments[k].value());
        }
    }
}

TEST(EqmomFilmRuleReuseTest, SharedRestrictionsPreserveFineTrialAcrossRejectionAndConcurrentSolves)
{
    const auto schema = eqmom_test::native_overlap_schema();
    eqmom_test::NativeOverlapInput input(schema);
    input.beta22(0);
    // Moving cuts on the first donor must be rebuilt. The stationary donor
    // supplies identical restrictions at both durations.
    input.beta22(2);
    input.pack(1.);
    const double b = std::cbrt(schema.segments()[0].lower_mass_kg);
    const double a = std::cbrt(schema.segments()[0].upper_mass_kg) - b;
    auto law = [=](const EqmomSecondaryPoint& point, std::uint32_t)
    {
        if (point.segment_index == 2)
            return EqmomFilmValues{0., 1., 0.};
        const double y = b + a * point.local_coordinate, d = a / 32;
        return EqmomFilmValues{d * (3 * y * y + d * (3 * y + d)) / eqmom_test::hydrogen_kg_per_mol, 1., 0.};
    };
    EqmomEventBatch full;
    full.family_fingerprint = schema.fingerprint();
    full.duration_s = 1.;
    full.film = EqmomImplicitFilm{7, 1., law};
    auto half = full;
    half.duration_s /= 2;
    std::optional<E::ClosureStorage> shared;
    const auto run = [&](const EqmomEventBatch& events, EqmomSourceControls controls = {})
    {
        return E::advance_trial(
            schema, input.species, input.population, events, controls, nullptr, false, {.shared = &shared});
    };
    const auto estimator = run(full);
    ASSERT_TRUE(estimator.accepted()) << estimator.diagnostic;
    ASSERT_TRUE(shared);
    const auto& rules = shared->film_rules;
    ASSERT_FALSE(rules.entries.empty());
    EXPECT_LE(rules.nodes, E::FilmRules::max_nodes);
    EXPECT_LE(rules.entries.size(), E::FilmRules::max_entries);
    for (const auto& entry : rules.entries)
    {
        ASSERT_FALSE(entry.nodes.empty());
        const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, entry.key.segment};
        for (const auto& node : entry.nodes)
        {
            EXPECT_GT(node.weight, 0.);
            EXPECT_EQ(node.mass_kg, coordinate.local_to_physical_mass_kg(node.local));
        }
    }

    const auto fresh = [&] { return advance_eqmom_population(schema, input.species, input.population, half); };
    const auto reference = fresh();
    ASSERT_TRUE(reference.accepted()) << reference.diagnostic;
    EXPECT_NE(estimator.endpoint->moments.moments, reference.endpoint->moments.moments);
    std::optional<E::ClosureStorage> cold;
    compare_film(E::advance_trial(schema, input.species, input.population, half, {}, nullptr, false, {.shared = &cold}),
        reference);
    ASSERT_TRUE(cold);
    const auto hits = rules.hits;
    compare_film(run(half), reference);
    EXPECT_GT(rules.hits - hits, cold->film_rules.hits);

    // A Legacy solve against a warmed adapted predecessor must publish
    // exactly the same packet stream as a fresh Legacy solve.
    using enum eqmom_source_detail::PositiveRulePolicy;
    const auto legacy =
        E::advance_trial(schema, input.species, input.population, half, {}, nullptr, false, {.routed_policy = Legacy});
    compare_film(E::advance_trial(schema, input.species, input.population, half, {}, nullptr, false,
                     {.shared = &shared, .routed_policy = Legacy}),
        legacy);
    compare_film(run(half), reference);
    for (const auto policy : {Legacy, KernelAdapted})
        EXPECT_TRUE(std::ranges::any_of(rules.entries, [&](const auto& entry) { return entry.key.policy == policy; }));

    ASSERT_GT(rules.protected_entries, 0u);
    const auto key = rules.entries.front().key;
    eqmom_source_detail::PanelStatistics pressure;
    for (unsigned i = 1; i <= 16; ++i)
    {
        auto moving = half;
        moving.duration_s += i / 128.;
        const auto result = E::advance_trial(schema, input.species, input.population, moving, {}, nullptr, false,
            {.shared = &shared, .panel_stats = &pressure});
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
    }
    EXPECT_GT(pressure.rule_evictions, 0u);
    EXPECT_EQ(rules.entries.front().key, key);
    EXPECT_LE(rules.protected_entries, E::FilmRules::max_entries / 4);
    EXPECT_LE(rules.protected_nodes, E::FilmRules::max_nodes / 4);
    EXPECT_LE(pressure.peak_entries, E::FilmRules::max_entries);
    EXPECT_LE(pressure.peak_nodes, E::FilmRules::max_nodes);

    auto broken = half;
    broken.film->values = [law, calls = 0](const EqmomSecondaryPoint& point, std::uint32_t regime) mutable
    {
        if (++calls == 80)
            throw std::invalid_argument("injected film failure");
        return law(point, regime);
    };
    const auto failed = run(broken);
    EXPECT_EQ(failed.diagnostic, "injected film failure");
    EXPECT_FALSE(failed.endpoint);
    EXPECT_TRUE(failed.replay.empty());
    auto worker = std::async(std::launch::async, fresh);
    compare_film(run(half), reference);
    compare_film(worker.get(), reference);

    EqmomSourceControls changed;
    changed.integration_relative_tolerance = std::nextafter(changed.integration_relative_tolerance, 1.);
    compare_film(run(half, changed), advance_eqmom_population(schema, input.species, input.population, half, changed));
    EXPECT_TRUE(std::ranges::any_of(rules.entries, [&](const auto& entry)
        { return entry.key.tolerance == std::bit_cast<std::uint64_t>(changed.integration_relative_tolerance); }));
}

TEST(EqmomFilmRuleReuseTest, SmallRelativeDisplacementsKeepReferenceSamplingForGrossExchange)
{
    const auto schema = eqmom_test::native_overlap_schema();
    eqmom_test::NativeOverlapInput input(schema);
    input.beta22(0);
    input.pack(1.);
    EqmomEventBatch events;
    events.family_fingerprint = schema.fingerprint();
    events.duration_s = 1.;
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    // The annular capillary case has relative changes of order 1e-6.
    // The signature tolerance on the difference spans only a few kg ulps.
    events.film = EqmomImplicitFilm{7, 1., [](const EqmomSecondaryPoint& p, std::uint32_t)
        { return EqmomFilmValues{0x1p-20 * p.physical_mass_kg / eqmom_test::hydrogen_kg_per_mol, 1., 2.}; }};
    eqmom_source_detail::PanelStatistics stats;
    const auto current =
        E::advance_trial(schema, input.species, input.population, events, {}, nullptr, false, {.panel_stats = &stats});
    const auto legacy = E::advance_trial(schema, input.species, input.population, events, {}, nullptr, false,
        {.routed_policy = eqmom_source_detail::PositiveRulePolicy::Legacy});
    ASSERT_NO_FATAL_FAILURE(compare_film(current, legacy));
    EXPECT_GT(stats.routed_nodes, 0u);
    EXPECT_EQ(stats.attempts, 0u);
}

TEST(EqmomFilmRuleReuseTest, PositiveRemaindersAppendIndependentlyToBothLedgers)
{
    const auto schema = eqmom_test::native_overlap_schema();
    eqmom_test::NativeOverlapInput input(schema);
    input.beta22(0);
    input.pack(1.);
    const auto inversion = invert_eqmom_moments(schema, input.moments);
    const auto rule = build_eqmom_quadrature(schema, input.moments, inversion);
    const auto& moles = input.species.dispersedPopulations.front().amounts;
    const E::Frozen frozen{moles, input.moments, inversion, rule, schema.scaled_mass(moles), 1.};
    const EqmomEventBatch batch;
    const EqmomSourceControls controls;
    E::SourceWork work(schema, batch, controls, frozen, false, nullptr, {});
    for (std::size_t k = 0; k < work.endpoint.size(); ++k)
    {
        work.endpoint[k] += 1.;
        work.created[k] += 0x1p-51;
    }
    auto endpoint = work.endpoint, created = work.created;
    for (const auto r : {0u, 3u})
    {
        const eqmom_source_detail::OverlapPacketWeight branch{1., 0x1p-60};
        branch.for_each(
            [&](double weight)
            {
                E::add_atom(schema, endpoint, r, .37, weight);
                E::add_atom(schema, created, r, .37, weight);
                work.produce(r, .37, weight);
            });
    }
    for (std::size_t k = 0; k < endpoint.size(); ++k)
    {
        EXPECT_EQ(work.endpoint[k].components(), endpoint[k].components());
        EXPECT_EQ(work.created[k].components(), created[k].components());
    }
}
} // namespace
} // namespace SimpleFluid::Reacting
