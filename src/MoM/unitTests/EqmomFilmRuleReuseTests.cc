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
        EXPECT_GT(stats.retention_legacy_nodes, stats.retention_adapted_nodes);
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
    // Move the first drive cut into the positive-minimum boundary layer.
    auto near = law;
    const double edge = coordinate.local_to_physical_mass_kg(.0001);
    ASSERT_LT(edge, 4 * schema.segments()[0].lower_mass_kg);
    near.evaluate = [=](double kg, unsigned) { return EqmomFilmValues{1e-60, 1., kg > edge && kg < b ? .5 : 1.5}; };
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
