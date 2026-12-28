/** @file EqmomOverlapBalanceTests.cc
 * @brief Native inventory and stationary label checks for overlapping EQMOM supports.
 */
#include "MoM/EqmomPopulationEvents.hh"
#include "MoM/details/EqmomPopulationEventWork.hh"
#include "MoM/details/EqmomPopulationFilmSolve.hh"
#include "MoM/details/EqmomPopulationStepper.hh"
#include "MoM/unitTests/EqmomNativeOverlapFixture.hh"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace
{
using Phase = SpeciesPhase;
constexpr SpeciesId species_a = 17, species_b = 18, species_c = 19;
constexpr double infinity = std::numeric_limits<double>::infinity();

struct PhaseBinding
{
    enum class Role
    {
        DispersedGas
    } role = Role::DispersedGas;

    std::string_view identity = "bubbles";
};

EqmomPopulationSchema overlap_family(double mass_fraction_a = 1., bool first_allows_dissolved = true)
{
    const std::vector all_phases{Phase::Dispersed, Phase::Dissolved, Phase::Resolved};
    const auto catalog = std::make_shared<const SpeciesCatalog>(std::vector<SpeciesDefinition>{
        {species_a, "A", 1., {{"A", 1}}, first_allows_dissolved ? all_phases : std::vector{Phase::Dispersed}},
        {species_b, "B", 2., {{"B", 1}}, all_phases}, {species_c, "C", 4., {{"C", 1}}, all_phases}});
    constexpr auto cubic = EqmomCoordinateKind::CubeRootPhysicalMass;
    // Root supports [1,3), [2,4), and [3,infinity) give two unit-width overlap bands.
    return {catalog, catalog->fingerprint(), "bubbles", PhaseBinding{}, 1.,
        {{species_a, mass_fraction_a}, {species_b, 1 - mass_fraction_a}, {species_c, 0.}},
        {{1., 27., EqmomKernelKind::Beta, 2, 4, 1, cubic}, {8., 64., EqmomKernelKind::Beta, 2, 4, 2, cubic},
            {27., infinity, EqmomKernelKind::ShiftedGamma, 2, 4, 3, cubic}},
        EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum};
}

EqmomEventBatch batch(const EqmomPopulationSchema& family)
{
    EqmomEventBatch events;
    events.family_fingerprint = family.fingerprint();
    events.duration_s = .5;
    return events;
}

bool same_bits(double a, double b)
{
    return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
}

TEST(EqmomOverlapTest, SplitBirthRejectsNativeDonorOneUlpShort)
{
    const auto family = overlap_family(.25);
    const auto& catalog = family.catalog();
    const EqmomPopulationState empty{0., eqmom_initialize_monodisperse(family, 0., std::array{0., 0., 0.})};
    constexpr double mass = 2.5 * 2.5 * 2.5;
    constexpr double demand_a = mass / 4., demand_b = mass * 3. / 8.;
    const double short_b = std::nextafter(demand_b, 0.);
    CellSpeciesState stocks(catalog);
    stocks.dispersedPopulations = {{family.population(), {0., 0., 0.}}};
    stocks.set_amount(catalog, species_a, Phase::Dissolved, demand_a);
    stocks.set_amount(catalog, species_b, Phase::Dissolved, demand_b);
    stocks.set_amount(catalog, species_b, Phase::Resolved, 2 * demand_b);
    stocks.set_amount(catalog, species_c, Phase::Dissolved, 3.);
    auto events = batch(family);
    events.birth_atoms = {{2., mass, EqmomPhaseExchange::Dissolved}};

    const auto complete = advance_eqmom_population(family, stocks, empty, events);
    ASSERT_TRUE(complete.accepted()) << complete.diagnostic;
    ASSERT_TRUE(complete.endpoint);
    const auto& endpoint = *complete.endpoint;
    EXPECT_EQ(endpoint.population.number, 1.);
    // The center of [2,3] assigns equal count to both native labels.
    EXPECT_EQ(endpoint.moments.segment(family, 0)[0], .5);
    EXPECT_EQ(endpoint.moments.segment(family, 1)[0], .5);
    EXPECT_EQ(endpoint.moments.segment(family, 2)[0], 0.);
    EXPECT_EQ(endpoint.species.amount(catalog, species_a, Phase::Dissolved), 0.);
    EXPECT_EQ(endpoint.species.amount(catalog, species_b, Phase::Dissolved), 0.);
    EXPECT_EQ(endpoint.species.amount(catalog, species_b, Phase::Resolved), 2 * demand_b);
    EXPECT_EQ(endpoint.species.amount(catalog, species_c, Phase::Dissolved), 3.);
    ASSERT_EQ(endpoint.species.dispersedPopulations.size(), 1u);
    EXPECT_EQ(endpoint.species.dispersedPopulations.front().amounts, (std::vector{demand_a, demand_b, 0.}));

    stocks.set_amount(catalog, species_b, Phase::Dissolved, short_b);
    const auto rejected = advance_eqmom_population(family, stocks, empty, events);
    EXPECT_EQ(rejected.status, EqmomEventStatus::SpeciesDonorOverdraw);
    ASSERT_TRUE(rejected.shortfall);
    EXPECT_EQ(rejected.shortfall->species, species_b);
    EXPECT_EQ(rejected.shortfall->phase, Phase::Dissolved);
    EXPECT_EQ(rejected.shortfall->requested, demand_b);
    EXPECT_EQ(rejected.shortfall->available, short_b);
    EXPECT_FALSE(rejected.endpoint);
    EXPECT_TRUE(rejected.replay.empty());
    EXPECT_TRUE(rejected.crossings.empty());

    eqmom_source_detail::BoussinesqSourceReceipts receipts;
    receipts.exchanges = {{2, -.5}};
    receipts.substeps = 3;
    const auto saved = receipts;
    const auto compact =
        eqmom_source_detail::advance_once(family, stocks, empty, events, {}, nullptr, false, &receipts);
    EXPECT_EQ(compact.status, rejected.status);
    EXPECT_EQ(compact.diagnostic, rejected.diagnostic);
    EXPECT_FALSE(compact.endpoint);
    EXPECT_EQ(receipts.exchanges, saved.exchanges);
    EXPECT_EQ(receipts.substeps, saved.substeps);
}

TEST(EqmomOverlapTest, FilmRejectsExcludedSpeciesAndUndissolvedPhaseBeforeEvaluatingLaw)
{
    for (const bool first_allows_dissolved : {false, true})
    {
        SCOPED_TRACE(first_allows_dissolved);
        const auto family = overlap_family(1., first_allows_dissolved);
        constexpr std::array native{64., 0., 0.};
        constexpr double count = 0x1p-6; // One represented root-16 atom with a resolved cubic residual.
        CellSpeciesState stocks(family.catalog());
        stocks.dispersedPopulations = {{family.population(), {native.begin(), native.end()}}};
        stocks.set_amount(family.catalog(), species_c, Phase::Dissolved, 4.);
        const EqmomPopulationState initial{count, eqmom_initialize_monodisperse(family, count, native)};
        const auto selected = first_allows_dissolved ? species_c : species_a;
        bool evaluated = false;
        auto events = batch(family);
        events.film = EqmomImplicitFilm{selected, 1., [&](const EqmomSecondaryPoint&, std::uint32_t)
            {
                evaluated = true;
                return EqmomFilmValues{1., 1., 0.};
            }};
        const auto rejected = advance_eqmom_population(family, stocks, initial, events);
        EXPECT_EQ(rejected.status, EqmomEventStatus::InvalidInput);
        EXPECT_NE(
            rejected.diagnostic.find(first_allows_dissolved ? "pure transferred species" : "allowed in Dissolved"),
            std::string::npos);
        EXPECT_FALSE(rejected.endpoint);
        EXPECT_TRUE(rejected.replay.empty());
        EXPECT_FALSE(evaluated);
    }
}

TEST(EqmomOverlapTest, RepeatedStationaryFilmPreservesEitherLabelInEachBandBitwise)
{
    const auto family = overlap_family();
    constexpr std::array masses{2.5 * 2.5 * 2.5, 3.5 * 3.5 * 3.5};
    constexpr std::array counts{1., .5};
    constexpr double anchor_count = 0x1p-6;
    constexpr std::array native{masses[0] * counts[0] + masses[1] * counts[1] + anchor_count * 4096., 0., 0.};
    constexpr double number = counts[0] + counts[1] + anchor_count;
    CellSpeciesState stocks(family.catalog());
    stocks.dispersedPopulations = {{family.population(), {native.begin(), native.end()}}};
    stocks.set_amount(family.catalog(), species_a, Phase::Dissolved, 8.);
    stocks.set_amount(family.catalog(), species_c, Phase::Dissolved, 4.);

    for (const bool right : {false, true})
    {
        SCOPED_TRACE(right);
        EqmomExpandedMoments raw{std::vector<double>(family.total_moment_width())};
        const auto atom = [&](std::size_t label, double local, double count)
        {
            for (double& value : raw.segment(family, label))
            {
                value += count;
                count *= local;
            }
        };
        // For each midpoint put all in-band stock in the chosen label.
        atom(right ? 1 : 0, right ? .25 : .75, counts[0]);
        atom(right ? 2 : 1, right ? .5 : .75, counts[1]);
        atom(2, 13., anchor_count);
        const EqmomPopulationState original{number, eqmom_pack_moments(family, number, native, raw)};
        const auto canonical = eqmom_unpack_moments(family, number, native, original.shape);
        for (const bool active : {false, true})
        {
            SCOPED_TRACE(active);
            auto current = original;
            auto inventory = stocks;
            auto events = batch(family);
            std::array<unsigned, 3> evaluations{};
            events.film = EqmomImplicitFilm{species_a, 2., [&](const EqmomSecondaryPoint& point, std::uint32_t tag)
                {
                    ++evaluations.at(point.segment_index);
                    // Active film is at the exact dissolved concentration. The inactive law has a driving force.
                    return EqmomFilmValues{active ? .125 * tag : 0., .125 * point.physical_mass_kg, active ? 4. : 16.};
                }};
            for (std::uint64_t step = 0; step < 4; ++step)
            {
                SCOPED_TRACE(step);
                events.step_id = step;
                events.start_time_s = static_cast<double>(step) * events.duration_s;
                auto next = advance_eqmom_population(family, inventory, current, events);
                ASSERT_TRUE(next.accepted()) << next.diagnostic;
                ASSERT_TRUE(next.endpoint);
                const auto& endpoint = *next.endpoint;
                EXPECT_TRUE(same_bits(endpoint.population.number, original.number));
                EXPECT_EQ(endpoint.population.shape.omitted_count_segment, original.shape.omitted_count_segment);
                EXPECT_EQ(
                    endpoint.population.shape.omitted_mass_moment_segment, original.shape.omitted_mass_moment_segment);
                EXPECT_TRUE(std::ranges::equal(
                    endpoint.population.shape.extra_scalars, original.shape.extra_scalars, same_bits));
                EXPECT_TRUE(std::ranges::equal(endpoint.moments.moments, canonical.moments, same_bits));
                EXPECT_TRUE(std::ranges::equal(endpoint.species.amounts, stocks.amounts, same_bits));
                ASSERT_EQ(endpoint.species.dispersedPopulations.size(), 1u);
                EXPECT_TRUE(
                    std::ranges::equal(endpoint.species.dispersedPopulations.front().amounts, native, same_bits));
                ASSERT_EQ(next.crossings.size(), 2u);
                for (const auto& join : next.crossings)
                {
                    const auto zero = [](double value) { return same_bits(value, 0.); };
                    EXPECT_TRUE(zero(join.forward_count));
                    EXPECT_TRUE(zero(join.backward_count));
                    EXPECT_TRUE(zero(join.net_count));
                    EXPECT_TRUE(std::ranges::all_of(join.scaled_moments, zero));
                    EXPECT_TRUE(std::ranges::equal(join.left_incidence, std::array{0.}, same_bits));
                    EXPECT_TRUE(std::ranges::equal(join.right_incidence, std::array{0.}, same_bits));
                }
                ASSERT_EQ(next.replay.size(), 1u);
                EXPECT_TRUE(next.replay.front()->allocations.empty());
                current = std::move(next.endpoint->population);
                inventory = std::move(next.endpoint->species);
            }
            EXPECT_GT(evaluations[right ? 1 : 0], 0u);
            EXPECT_GT(evaluations[right ? 2 : 1], 0u);
        }
    }
}

TEST(EqmomOverlapTest, NativeStationaryFilmKeepsBothLabelsBitwiseAtEveryJoin)
{
    const auto schema = eqmom_test::native_overlap_schema();
    for (std::size_t join = 0; join < 3; ++join)
    {
        SCOPED_TRACE(join);
        eqmom_test::NativeOverlapInput input(schema);
        const double mass = eqmom_test::overlap_mass(schema, join, .5);
        input.atom(join, mass);
        input.atom(join + 1, mass, .5);
        // Leave the two labeled atoms explicit in compact storage.
        input.beta22(join == 2 ? 1 : 2, 4096.);
        input.pack(1.);
        const auto& shape = input.population.shape;
        const auto& native = input.species.dispersedPopulations.front().amounts;
        const auto canonical = eqmom_unpack_moments(schema, input.population.number, native, shape);
        for (const bool equilibrium : {false, true})
        {
            SCOPED_TRACE(equilibrium);
            auto events = batch(schema);
            events.film = EqmomImplicitFilm{7, 1., [=](const EqmomSecondaryPoint&, std::uint32_t)
                { return equilibrium ? EqmomFilmValues{.125, 1., 1.} : EqmomFilmValues{0., 1., 2.}; }};
            const auto result = advance_eqmom_population_substepped(schema, input.species, input.population, events,
                {.relative_tolerance = .02, .absolute_moment_tolerance = 0.});
            ASSERT_TRUE(result.accepted()) << result.diagnostic;
            ASSERT_EQ(result.replay.size(), 2u);
            const auto& end = *result.endpoint;
            EXPECT_TRUE(same_bits(end.population.number, input.population.number));
            EXPECT_EQ(end.population.shape.omitted_count_segment, shape.omitted_count_segment);
            EXPECT_EQ(end.population.shape.omitted_mass_moment_segment, shape.omitted_mass_moment_segment);
            EXPECT_TRUE(std::ranges::equal(end.population.shape.extra_scalars, shape.extra_scalars, same_bits));
            EXPECT_TRUE(std::ranges::equal(end.moments.moments, canonical.moments, same_bits));
            EXPECT_TRUE(std::ranges::equal(end.species.amounts, input.species.amounts, same_bits));
            EXPECT_TRUE(std::ranges::equal(end.species.dispersedPopulations.front().amounts, native, same_bits));
            for (const auto& record : result.replay)
            {
                EXPECT_TRUE(record->allocations.empty());
                EXPECT_TRUE(std::ranges::equal(record->successor_moments.moments, canonical.moments, same_bits));
            }
            ASSERT_EQ(result.crossings.size(), 3u);
            for (const auto& traffic : result.crossings)
            {
                EXPECT_EQ(traffic.forward_count, 0.);
                EXPECT_EQ(traffic.backward_count, 0.);
                EXPECT_EQ(traffic.left_incidence.at(0), 0.);
                EXPECT_EQ(traffic.right_incidence.at(0), 0.);
            }
        }
    }
}

EqmomEventBatch singular_join_film(eqmom_test::NativeOverlapInput& input, bool declare_birth)
{
    namespace Steps = eqmom_source_detail;
    const auto& schema = input.schema;
    const auto& donor = schema.segments().front();
    const double lo = std::cbrt(donor.lower_mass_kg), hi = std::cbrt(donor.upper_mass_kg);
    // X = 1 - U^5 for a uniform U has Beta(1, 1/5) density.
    auto block = input.moments.segment(schema, 0);
    block[0] = 1.;
    block[1] = 1. / 1.2;
    const double second = block[1] * 2. / 2.2, third = second * 3. / 3.2;
    block[2] = (3. * lo * second + (hi - lo) * third) / (3. * lo + hi - lo);
    constexpr double dissolved = 1.e-6;
    input.pack(dissolved);
    const double delta = donor.upper_mass_kg * 1.e-4;
    auto events = batch(schema);
    events.duration_s = 1.;
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    if (declare_birth)
    {
        events.birth_equilibrium_mol_per_m3 = 2. * dissolved;
        events.birth_kernels.push_back(make_eqmom_beta_birth_for_mean_mass(schema, 1., donor.upper_mass_kg / 8.,
            {EqmomBetaBirthWidthBasis::FractionOfNearestEndpointDistance, .01}, EqmomPhaseExchange::Dissolved));
    }
    events.film = EqmomImplicitFilm{7, 1.,
        Steps::FrozenMassFilmLaw(
            +[](double, std::uint32_t, double k) { return EqmomFilmValues{k, 1., 0.}; },
            delta / (eqmom_test::hydrogen_kg_per_mol * dissolved))};
    return events;
}

void check_singular_join(bool declare_birth)
{
    namespace Steps = eqmom_source_detail;
    const auto schema = eqmom_test::native_overlap_schema();
    eqmom_test::NativeOverlapInput input(schema);
    const auto events = singular_join_film(input, declare_birth);
    const auto& donor = schema.segments().front();
    const double lo = std::cbrt(donor.lower_mass_kg), hi = std::cbrt(donor.upper_mass_kg);
    const double edge = std::cbrt(schema.segments()[1].lower_mass_kg);
    const double delta = donor.upper_mass_kg * 1.e-4;
    EqmomSubstepControls controls{.relative_tolerance = .02, .absolute_moment_tolerance = 0., .max_halvings = 0};
    Steps::SubstepSchedule schedule;
    const auto solve = [&]
    {
        return Steps::advance_window_substepped(
            schema, input.species, input.population, events, controls, {}, &schedule);
    };
    EXPECT_EQ(solve().status, EqmomEventStatus::StepSizeExhausted);
    EXPECT_TRUE(schedule.leaves.empty());
    controls.max_halvings = 4;
    const auto result = solve();
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    ASSERT_FALSE(schedule.leaves.empty());

    // Independently integrate the conditional Hermite loss on the original
    // distribution. Depletion changes the imposed displacement by less than 1e-12.
    const auto survival = [&](double root)
    {
        if (root <= edge)
            return 1.;
        if (root >= hi)
            return 0.;
        const double u = (hi - root) / (hi - edge);
        return u * u * (3. - 2. * u);
    };
    double expected = 0.;
    constexpr int panels = 16384;
    for (int i = 0; i < panels; ++i)
    {
        const double root = hi - (hi - lo) * std::pow((i + .5) / panels, 5);
        const double moved = survival(std::cbrt(root * root * root + delta));
        expected += moved == 0. ? 1. : 1. - moved / survival(root);
    }
    expected /= panels;
    const auto& transfer = result.crossings.front();
    EXPECT_NEAR(transfer.forward_count, expected, controls.relative_tolerance * expected);
    EXPECT_EQ(transfer.backward_count, 0.);
    EXPECT_NEAR(result.endpoint->population.number, 1., 4096 * std::numeric_limits<double>::epsilon());
    const auto gas = [&](const CellSpeciesState& state)
    { return state.amount(schema.catalog(), 7, Phase::Dispersed, schema.population()); };
    const double uptake = delta / eqmom_test::hydrogen_kg_per_mol;
    EXPECT_NEAR(gas(result.endpoint->species) - gas(input.species), uptake, 1.e-8 * uptake);
    const auto repeated = solve();
    ASSERT_TRUE(repeated.accepted()) << repeated.diagnostic;
    EXPECT_EQ(repeated.endpoint->moments, result.endpoint->moments);
    EXPECT_EQ(repeated.crossings.front().forward_count, transfer.forward_count);
}

TEST(EqmomOverlapTest, RefinedFilmMovesTheIncomingSingularTailOnlyOnce)
{
    check_singular_join(true);
}

TEST(EqmomOverlapTest, RefinedFilmPreservesTheSingularJoinWithoutBirths)
{
    check_singular_join(false);
}

TEST(EqmomOverlapTest, PairEnvelopeUsesEveryNativeCountAndTheTighterCertifiedPrefix)
{
    namespace Events = eqmom_event_detail;
    const auto family = eqmom_test::native_overlap_schema();
    eqmom_test::NativeOverlapInput input(family);
    input.beta22(0, 8.);
    input.beta22(1, 2.);
    input.beta22(2, 1.e-51);
    input.pack(1.);
    const auto& moles = input.species.dispersedPopulations.front().amounts;
    const auto fit = invert_eqmom_moments(family, input.moments);
    const auto rule = build_eqmom_quadrature(family, input.moments, fit);
    const Events::Frozen frozen{moles, input.moments, fit, rule, family.scaled_mass(moles), input.population.number};
    auto events = batch(family);
    events.duration_s = .125;
    events.bulk_volume_m3 = 2.;
    auto& law = events.coalescence;
    law.kernel = [](double, double) { return 0.; };
    law.occupied_bound = [](const auto&, std::size_t r) { return std::array{.03125, .25, 607. * .25}.at(r); };
    law.segment_pair_bound = [](const auto&, std::size_t r, std::size_t s)
    {
        if (r == 2 && s == 2)
            return 200.;
        if (r == 2 || s == 2)
            return 1.;
        return r == s ? 1. : .125;
    };
    const EqmomSourceControls controls;
    Events::SourceWork work(family, events, controls, frozen, true, nullptr, {});
    Events::certify_support(work);
    // The trace donor itself must reserve against all ten ordinary partners.
    // In the other direction even the trace increment survives in the sum.
    const auto& q = work.coalescence_pair_fractions;
    ASSERT_EQ(q.size(), 4u);
    EXPECT_EQ(q[0].value(), (8. * .03125 + 2. * .125) / 16.);
    EXPECT_EQ(q[1].value(), (8. * .125 + 2. * .25) / 16.);
    EXPECT_EQ(q[2].value(), 10. / 16.);
    EXPECT_EQ(q[0].components()[1], 1.e-51 / 16.);
    EXPECT_EQ(q[3].value(), 0.);
    EXPECT_TRUE(work.coalescence_pair_bounds[3].empty());
}

EqmomPopulationSchema narrow_overlap_family()
{
    const auto base = eqmom_test::native_overlap_schema();
    auto segments = std::vector<EqmomSegmentSpec>(base.segments().begin(), base.segments().end());
    segments[0].upper_mass_kg = 4.7804686164174462e-18;
    segments[1].lower_mass_kg = 2.0859589031446275e-18;
    segments[1].upper_mass_kg = 3.9345219113900975e-16;
    segments[2].lower_mass_kg = 1.9664574287000397e-16;
    segments[3].lower_mass_kg = 2.1828076039362972e-14;
    return {std::make_shared<const SpeciesCatalog>(base.catalog()), base.catalog_fingerprint(), base.population(),
        PhaseBinding{}, base.mass_scale_kg(), {{7, 1.}}, segments, base.lower_boundary_policy(),
        base.upper_boundary_policy(), base.closure_versions()};
}

TEST(EqmomOverlapTest, CenteredFilmPredictorSwitchSplitsAnAlreadyCrossedBetaTail)
{
    const auto schema = narrow_overlap_family();
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate(schema, 0);
    const EqmomPrimaryComponent component{9844824.3762049675, .96184553126594197, 0., .0035659849475719605};
    constexpr double duration = 2.4414062500810463e-8, volume = 4.1277320341677889e-7;
    constexpr double dissolved = 8.5879311403163976e-6, increment = 4.5473046128716595e-7;
    constexpr double molar = eqmom_test::hydrogen_kg_per_mol;
    const eqmom_event_detail::CenteredFilmLaw centered{schema,
        eqmom_test::rigid_law(1.025127436102279e-8, 1512.1019018930031, .0023873834597070028, 333.86929738528801,
            132218.5340331496, .07086698067959353),
        dissolved, molar, volume, .5 * duration};
    constexpr double lo = .99999130823930249, mid = .99999157985682419, hi = .99999185147434599;
    // The mass used to sample the law crosses the upper cut inside the left child.
    // The implicit destination lies beyond that cut everywhere in both children.
    const double upper = schema.segments()[0].upper_mass_kg;
    const auto predicted = [&](double x)
    {
        const EqmomSecondaryPoint point{0, 0, coordinate.local_to_physical_mass_kg(x), x, 1., false};
        return centered.predict(point, centered.law(point, 0));
    };
    double left = lo, right = mid;
    ASSERT_LT(predicted(left), upper);
    ASSERT_GE(predicted(right), upper);
    while (std::nextafter(left, right) < right)
    {
        const double x = std::midpoint(left, right);
        (predicted(x) < upper ? left : right) = x;
    }
    const auto integrate = [&](double a, double b)
    {
        std::array<detail::CompensatedSum<double>, 3> totals;
        for (const auto& node : eqmom_source_detail::positive_rule(EqmomKernelKind::Beta, component, a, b, coordinate))
        {
            const EqmomSecondaryPoint donor{0, 0, node.mass_kg, node.local, 1., false};
            const auto values = centered(donor, 0);
            const double alpha = duration / volume * values.coefficient_m_per_s * values.transfer_area_m2;
            const double drive = std::fma(-volume, values.equilibrium_mol_per_m3, dissolved) + .5 * increment;
            const double finish = std::fma(alpha * drive, molar, node.mass_kg);
            EXPECT_GT(finish, upper);
            totals[0] += node.weight;
            totals[1] += node.weight * node.mass_kg;
            totals[2] += node.weight * (finish - node.mass_kg);
        }
        return std::array{totals[0].value(), totals[1].value(), totals[2].value()};
    };
    const auto whole = integrate(lo, hi), first = integrate(lo, mid), second = integrate(mid, hi);
    constexpr double tolerance = EqmomSourceControls{}.integration_relative_tolerance;
    EXPECT_NEAR(first[0], 1.2897317725632738e-29, tolerance * first[0]);
    EXPECT_NEAR(first[1], 6.165369252675882e-47, tolerance * first[1]);
    for (std::size_t k : {0u, 1u})
        EXPECT_NEAR(whole[k], first[k] + second[k], tolerance * whole[k]);
    EXPECT_GT(std::abs(whole[2] - (first[2] + second[2])), tolerance * whole[2]);
    for (const auto [a, b] : {std::pair{lo, right}, std::pair{right, hi}})
    {
        const double m = std::midpoint(a, b);
        const auto coarse = integrate(a, b), lower = integrate(a, m), upper_half = integrate(m, b);
        for (std::size_t k = 0; k < coarse.size(); ++k)
            EXPECT_NEAR(coarse[k], lower[k] + upper_half[k], tolerance * coarse[k]);
    }
}

TEST(EqmomOverlapTest, ContinuousBaseRepeatedFilmReproducesNativeDonorMassAndCurvature)
{
    const auto schema = narrow_overlap_family();
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coord(schema, 0);
    eqmom_test::NativeOverlapInput input(schema);
    auto block = input.moments.segment(schema, 0);
    block[0] = 510342218.75736278;
    block[1] = 163056392.44679257;
    block[2] = 20273820.864524636;
    input.pack(8.99286281067567e-6);
    auto events = batch(schema);
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    events.duration_s = 2.4414062500810463e-8;
    events.film = EqmomImplicitFilm{7, 4.1926235364746883e-7,
        [](const EqmomSecondaryPoint& p, std::uint32_t) { return EqmomFilmValues{1., p.physical_mass_kg, 0.}; }};
    constexpr double eps = std::numeric_limits<double>::epsilon();
    detail::CompensatedSum<double> cumulative;
    double largest = 0.;
    for (int i = 0; i < 236; ++i)
    {
        auto result = advance_eqmom_population(schema, input.species, input.population, events,
            {.minimum_overlap_transfer_mass_kg = eqmom_test::hydrogen_kg_per_mol / (2. * 6.02214076e23)});
        ASSERT_TRUE(result.accepted()) << result.diagnostic;
        const auto& step = *result.replay.front();
        const auto base = step.predecessor_moments.segment(schema, 0);
        detail::CompensatedSum<double> discrepancy;
        coord.append_native_mass_to(discrepancy, base, 0);
        std::array<detail::CompensatedSum<double>, 3> recovered{};
        for (const auto& packet : step.allocations)
        {
            if (packet.kind != EqmomAllocationKind::Film || packet.donor_segment != 0)
                continue;
            eqmom_coordinate_detail::append_native_mass_product(
                discrepancy, -packet.count, packet.donor_mass_kg, 0, false);
            const auto m = coord.native_packet(coord.physical_mass_kg_to_local(packet.donor_mass_kg), packet.count);
            for (std::size_t k = 0; k < 3; ++k)
                recovered[k] += m[k];
        }
        cumulative.append(discrepancy);
        for (std::size_t k = 0; k < 3; ++k)
            largest = std::max(largest, std::abs(recovered[k].value() - base[k]) / base[k]);
        input.species = std::move(result.endpoint->species);
        input.population = std::move(result.endpoint->population);
        events.start_time_s += events.duration_s;
    }
    EXPECT_LE(largest, 8. * eps);
    EXPECT_LE(std::abs(cumulative.value()), 256. * eps * coord.native_mass_term(2, block[2]).in_units(0));
}

TEST(EqmomOverlapTest, ContinuousBaseFitsNarrowPositiveRuleAndRejectsInfeasiblePivots)
{
    namespace Events = eqmom_event_detail;
    const auto schema = eqmom_test::native_overlap_schema();
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coord(schema, 0);
    const double eps = std::numeric_limits<double>::epsilon();
    const auto make = [&](double h)
    {
        std::vector<EqmomSecondaryPoint> points;
        for (double x : {.5 - h, .5, .5 + h})
            points.push_back({0, 0, coord.local_to_physical_mass_kg(x), x, 1.});
        return points;
    };
    auto moments = [&](const auto& points)
    {
        std::array<double, 3> m{};
        for (const auto& p : points)
        {
            const auto v = coord.native_packet(p.local_coordinate, p.weight);
            for (std::size_t k = 0; k < m.size(); ++k)
                m[k] += v[k];
        }
        return m;
    };
    auto points = make(.01);
    const auto target = moments(points);
    points[1].weight += 16. * eps;
    Events::match_film_base(coord, target, points, EqmomSourceControls{}.integration_relative_tolerance);
    const auto result = moments(points);
    for (std::size_t k = 0; k < 3; ++k)
    {
        EXPECT_GT(points[k].weight, 0.);
        EXPECT_NEAR(result[k], target[k], 2. * eps * target[k]);
    }
    auto narrow = make(1.e-8);
    auto impossible = moments(narrow);
    impossible[2] += 32. * eps * impossible[2];
    EXPECT_THROW(
        Events::match_film_base(coord, impossible, narrow, EqmomSourceControls{}.integration_relative_tolerance),
        Events::Failure);
    auto deficient = make(0.);
    auto missing = moments(deficient);
    missing[0] += 16. * eps;
    EXPECT_THROW(
        Events::match_film_base(coord, missing, deficient, EqmomSourceControls{}.integration_relative_tolerance),
        Events::Failure);
}

TEST(EqmomOverlapTest, CorrectedBaseKeepsTheDepletedSmoothEdgeAcrossSecondaryCollisions)
{
    namespace Events = eqmom_event_detail;
    const auto schema = eqmom_test::native_overlap_schema();
    eqmom_test::NativeOverlapInput input(schema);
    auto events = singular_join_film(input, true);
    // Beta(6,5/4) has a finite first loss rate but an unbounded second
    // variation at the upper edge. Build the native Z from its raw powers.
    const auto& donor = schema.segments().front();
    const double lo = std::cbrt(donor.lower_mass_kg), hi = std::cbrt(donor.upper_mass_kg);
    auto block = input.moments.segment(schema, 0);
    block[1] = 6. / 7.25;
    const double second = block[1] * 7. / 8.25, third = second * 8. / 9.25;
    block[2] = (3. * lo * second + (hi - lo) * third) / (2. * lo + hi);
    input.pack(1.e-6);
    events.collision_measure = EqmomCollisionMeasure::Secondary;
    events.coalescence.constant = 1.e-5;
    Events::WindowMeasure initial, midpoint, end;
    Events::CohortCache cache;
    const auto left = Events::advance_trial(schema, input.species, input.population, events, {}, nullptr, false,
        {.measure = {&initial, &midpoint, &cache, true, true}});
    ASSERT_TRUE(left.accepted()) << left.diagnostic;
    ASSERT_FALSE(midpoint.atoms.empty());
    ASSERT_EQ(left.replay.size(), 3u);
    EXPECT_GT(left.crossings[0].forward_count, 0.);
    EXPECT_GT(left.replay.back()->coalescence_count, 0.);
    events.start_time_s = events.duration_s;
    const auto right = Events::advance_trial(schema, left.endpoint->species, left.endpoint->population, events, {},
        nullptr, false, {.measure = {&midpoint, &end, &cache, true, true}});
    ASSERT_TRUE(right.accepted()) << right.diagnostic;
    ASSERT_EQ(right.replay.size(), 3u);
    EXPECT_EQ(right.replay.front()->predecessor_moments, left.endpoint->moments);
    double merged = 0.;
    for (const auto* half : {&left, &right})
        for (const auto& stage : half->replay)
            merged += stage->coalescence_count;
    detail::CompensatedSum<double> count;
    for (const auto& a : end.atoms)
        count += a.weight;
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
        count += end.base.segment(schema, r)[0];
    EXPECT_NEAR(count.value(), 1. - merged, 64. * std::numeric_limits<double>::epsilon());
    EXPECT_NEAR(right.endpoint->population.number, 1. - merged, 64. * std::numeric_limits<double>::epsilon());
}

TEST(EqmomOverlapTest, RefinedSecondaryCollisionsRetainOnlyTheCommonNewbornSurvivors)
{
    namespace Events = eqmom_event_detail;
    const auto schema = eqmom_test::native_overlap_schema();
    eqmom_test::NativeOverlapInput input(schema);
    input.pack(1.);
    auto events = batch(schema);
    events.duration_s = .5;
    events.bulk_volume_m3 = 1.;
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    events.birth_equilibrium_mol_per_m3 = .5;
    const double target = schema.segments().front().upper_mass_kg / 8.;
    events.birth_kernels.push_back(make_eqmom_beta_birth_for_mean_mass(schema, 8., target,
        {EqmomBetaBirthWidthBasis::FractionOfNearestEndpointDistance, .01}, EqmomPhaseExchange::Dissolved));
    events.film = EqmomImplicitFilm{7, 1.,
        eqmom_source_detail::FrozenMassFilmLaw(
            +[](double, std::uint32_t, double k) { return EqmomFilmValues{k, 1., 1.}; }, 0.)};
    events.collision_measure = EqmomCollisionMeasure::Secondary;
    events.coalescence.constant = .25;
    Events::WindowMeasure initial, end;
    Events::CohortCache cache;
    const auto result = Events::advance_trial(schema, input.species, input.population, events, {}, nullptr, false,
        {.measure = {&initial, &end, &cache, true, true}});
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    ASSERT_EQ(result.replay.size(), 2u);
    // Vacuum gives four births and just the final collision. During 1/4 s
    // the Euler predictor merges 1/2 pair. The second exposure therefore
    // sees 3.5 donors. Each merger removes two and returns one to the base.
    constexpr double loss1 = 4. / 16., loss2 = 3.5 / 16.;
    constexpr double merged = (4. * loss1 + 3.5 * loss2) / 4.;
    constexpr double survivors = 2. * (1. + (1. - loss1) * (1. - loss2));
    constexpr double products = (.5 * (1. - loss2) + 3.5 * loss2 / 2.) / 2.;
    constexpr double tol = 64. * std::numeric_limits<double>::epsilon();
    double cohorts = 0., base = 0.;
    for (const auto& atom : end.atoms)
        cohorts += atom.weight;
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
        base += end.base.segment(schema, r)[0];
    EXPECT_NEAR(result.replay.back()->coalescence_count, merged, tol * merged);
    EXPECT_NEAR(cohorts, survivors, tol * survivors);
    EXPECT_NEAR(base, products, tol * products);
    EXPECT_NEAR(result.endpoint->population.number, 4. - merged, tol * (4. - merged));
}

TEST(EqmomOverlapTest, RefinedSecondaryCollisionsKeepNarrowBirthsOutOfTheIncomingTail)
{
    namespace Steps = eqmom_source_detail;
    const auto schema = narrow_overlap_family();
    eqmom_test::NativeOverlapInput input(schema);
    input.moments.moments = {865455.71111243288, 402984.65800654865, 98661.378389824167, 1.357696586932918e-10,
        5.2585609490861479e-13, 1.5273104030573157e-15, 1.1668690174060017e-44, 2.4981793399297911e-47,
        2.9105735323551792e-50, 0., 0., 0., 0., 0.};
    constexpr double dissolved = 8.9500912385821215e-6;
    input.pack(dissolved);
    auto events = batch(schema);
    constexpr double half = 1.2207031250405232e-8, born = 4358858.3767611561;
    constexpr double target = .002 * 4.8754820934196875e-12 / born;
    events.duration_s = 4. * half;
    events.bulk_volume_m3 = 4.192585362704862e-7;
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    events.birth_equilibrium_mol_per_m3 = 21.321833923734271;
    events.birth_kernels.push_back(make_eqmom_beta_birth_for_mean_mass(schema, born / half, target,
        {EqmomBetaBirthWidthBasis::FractionOfNearestEndpointDistance, .01}, EqmomPhaseExchange::Dissolved));
    events.film =
        EqmomImplicitFilm{7, events.bulk_volume_m3, eqmom_test::rigid_law(1.e-8, 1513., .0024, 333., 105000., .071)};
    events.collision_measure = EqmomCollisionMeasure::Secondary;
    events.coalescence.constant = 1.e-19;
    const EqmomSubstepControls controls{.source = {.minimum_overlap_transfer_mass_kg = 1.6605390671738466e-27},
        .relative_tolerance = .02,
        .absolute_moment_tolerance = 0.,
        .max_halvings = 1,
        .absolute_mass_tolerance_kg = 3.3210781343476932e-27};
    Steps::SubstepSchedule schedule{{2, 3}};
    const auto result =
        Steps::advance_window_substepped(schema, input.species, input.population, events, controls, {}, &schedule);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    ASSERT_EQ(result.replay.size(), 12u);
    double merged = 0., births = 0., exits = 0.;
    for (const auto& rec : result.replay)
    {
        merged += rec->coalescence_count;
        for (const auto& a : rec->allocations)
        {
            if (a.kind == EqmomAllocationKind::Birth)
                births += a.count;
            if (a.kind == EqmomAllocationKind::LowerOutlet)
                exits += a.count;
        }
    }
    EXPECT_GT(merged, 0.);
    EXPECT_NEAR(births, 4. * born, 1.e-12 * born);
    EXPECT_LT(exits, 1.e-8);
    EXPECT_LT(result.crossings.front().forward_count, 1.e-8);
    const auto expected = input.population.number + 4. * born - merged;
    EXPECT_NEAR(result.endpoint->population.number, expected, 64. * std::numeric_limits<double>::epsilon() * expected);
    const auto total = [](const auto& family, const auto& stocks)
    {
        return stocks.amount(family.catalog(), 7, Phase::Dissolved) +
               stocks.amount(family.catalog(), 7, Phase::Dispersed, family.population());
    };
    EXPECT_NEAR(total(schema, result.endpoint->species), total(schema, input.species),
        64. * std::numeric_limits<double>::epsilon() * dissolved);
}

TEST(EqmomOverlapTest, SecondaryCollisionsDiscardRefinedFilmDescendants)
{
    namespace Events = eqmom_event_detail;
    const auto schema = eqmom_test::native_overlap_schema();
    eqmom_test::NativeOverlapInput input(schema);
    auto batch = singular_join_film(input, false);
    batch.duration_s = .25;
    Events::WindowMeasure initial, history, end;
    Events::CohortCache cache;
    const auto film = Events::advance_trial(schema, input.species, input.population, batch, {}, nullptr, false,
        {.measure = {&initial, &history, &cache, true, true}});
    ASSERT_TRUE(film.accepted()) << film.diagnostic;
    ASSERT_FALSE(history.atoms.empty());
    const auto& before = *film.endpoint;

    // The aggregate already includes all descendants. An isolated split
    // starting there must agree with the trial carrying the packet history.
    batch.start_time_s = batch.duration_s;
    batch.collision_measure = EqmomCollisionMeasure::Secondary;
    batch.coalescence.constant = .01;
    const auto minimum = schema.segments().front().lower_mass_kg;
    batch.breakup = EqmomBreakupLaw{[minimum](double kg, auto) { return kg > 2. * minimum ? .02 : 0.; },
        std::vector<double>(schema.segments().size(), .02), {}, {{.5, 1.}}};
    const auto isolated = advance_eqmom_population(schema, before.species, before.population, batch);
    ASSERT_TRUE(isolated.accepted()) << isolated.diagnostic;
    const auto split = Events::advance_trial(schema, before.species, before.population, batch, {}, nullptr, false,
        {.measure = {&history, &end, &cache, true, true}});
    ASSERT_TRUE(split.accepted()) << split.diagnostic;
    ASSERT_EQ(split.replay.size(), 3u);
    ASSERT_EQ(isolated.replay.size(), split.replay.size());
    for (std::size_t i = 0; i < split.replay.size(); ++i)
    {
        const auto& stage = *split.replay[i];
        EXPECT_EQ(stage.predecessor_moments, i ? split.replay[i - 1]->successor_moments : before.moments);
        EXPECT_EQ(stage.successor_moments, isolated.replay[i]->successor_moments);
        if (i != 1)
        {
            EXPECT_GT(stage.coalescence_count, 0.);
            EXPECT_GT(stage.breakup_count, 0.);
        }
    }
    EXPECT_EQ(split.endpoint->species.amounts, isolated.endpoint->species.amounts);
    EXPECT_EQ(split.endpoint->species.dispersedPopulations.front().amounts,
        isolated.endpoint->species.dispersedPopulations.front().amounts);
    EXPECT_TRUE(end.atoms.empty());
    EXPECT_TRUE(end.bands.empty());
    EXPECT_EQ(end.base, split.endpoint->moments);
}

void check_singular_dissolution(bool declare_birth)
{
    namespace Steps = eqmom_source_detail;
    const auto schema = eqmom_test::native_overlap_schema();
    eqmom_test::NativeOverlapInput input(schema);
    const auto& donor = schema.segments().front();
    const double lo = std::cbrt(donor.lower_mass_kg), hi = std::cbrt(donor.upper_mass_kg);
    // Beta(1/3, 1) has raw powers E[X^k] = 1 / (3k + 1).
    auto block = input.moments.segment(schema, 0);
    block[0] = 1.;
    block[1] = .25;
    block[2] = (3. * lo / 7. + (hi - lo) / 10.) / (2. * lo + hi);
    input.pack(0.);
    const double loss = donor.lower_mass_kg * .5;
    auto events = batch(schema);
    events.duration_s = 1.;
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    if (declare_birth)
    {
        events.birth_equilibrium_mol_per_m3 = 2.;
        events.birth_kernels.push_back(make_eqmom_beta_birth_for_mean_mass(schema, 1., donor.upper_mass_kg / 8.,
            {EqmomBetaBirthWidthBasis::FractionOfNearestEndpointDistance, .01}, EqmomPhaseExchange::Dissolved));
    }
    events.film = EqmomImplicitFilm{7, 1.,
        Steps::FrozenMassFilmLaw(
            +[](double, std::uint32_t, double k) { return EqmomFilmValues{k, 1., 1.}; },
            loss / eqmom_test::hydrogen_kg_per_mol)};
    const EqmomSubstepControls controls{.relative_tolerance = .02, .absolute_moment_tolerance = 0., .max_halvings = 12};
    const auto result = Steps::advance_window_substepped(schema, input.species, input.population, events, controls, {});
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    EXPECT_GT(result.refinements, 0u);
    const double cut = (std::cbrt(donor.lower_mass_kg + loss) - lo) / (hi - lo);
    const double expected = 1. - std::cbrt(cut);
    EXPECT_NEAR(result.endpoint->population.number, expected, controls.relative_tolerance * expected);
    double exited = 0.;
    for (const auto& leg : result.replay)
        for (const auto& allocation : leg->allocations)
            if (allocation.kind == EqmomAllocationKind::LowerOutlet)
                exited += allocation.count;
    EXPECT_NEAR(result.endpoint->population.number + exited, 1., 4096 * std::numeric_limits<double>::epsilon());
}

TEST(EqmomOverlapTest, RefinedFilmDoesNotRepopulateTheDissolutionCut)
{
    check_singular_dissolution(true);
}

TEST(EqmomOverlapTest, RefinedFilmPreservesTheDissolutionCutWithoutBirths)
{
    check_singular_dissolution(false);
}

TEST(EqmomOverlapTest, NativeExhaustedMiddleDonorKeepsSimultaneousIncomingMaterial)
{
    const auto schema = eqmom_test::native_overlap_schema();
    const auto mass = [&](std::size_t j, double z) { return eqmom_test::overlap_mass(schema, j, z); };
    const double initial = mass(0, -.5), incoming = mass(0, 1.5);
    const double displaced = mass(1, -.5), outgoing = mass(1, 1.5);
    eqmom_test::NativeOverlapInput input(schema);
    input.atom(0, initial);
    input.atom(1, displaced, 2.);
    input.beta22(2);
    const auto result = input.move_atoms({incoming - initial, outgoing - displaced, 0., 0.});
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    const auto& end = *result.endpoint;
    EXPECT_EQ(end.population.number, 4.);
    EXPECT_EQ(end.moments.segment(schema, 0)[0], 0.);
    EXPECT_EQ(end.moments.segment(schema, 1)[0], 1.);
    EXPECT_EQ(end.moments.segment(schema, 2)[0], 3.);
    EXPECT_EQ(result.crossings.at(0).forward_count, 1.);
    EXPECT_EQ(result.crossings.at(1).forward_count, 2.);
    EXPECT_EQ(result.crossings.at(2).forward_count, 0.);
    const auto arrived = end.quadrature.segment(1);
    ASSERT_EQ(arrived.size(), 1u);
    EXPECT_NEAR(arrived.front().physical_mass_kg, incoming, 4096 * std::numeric_limits<double>::epsilon() * incoming);
    std::array<double, 2> routed{};
    for (const auto& item : result.replay.at(0)->allocations)
        if (item.kind == EqmomAllocationKind::FilmDestination)
        {
            const auto donor = item.donor_segment.value();
            EXPECT_EQ(item.second_donor_segment, donor + 1);
            routed.at(donor) += item.count;
        }
    EXPECT_EQ(routed, (std::array{1., 2.}));
}

TEST(EqmomOverlapTest, NativePositiveLowerExitReturnsFilmAndResidualHydrogenOnce)
{
    const auto schema = eqmom_test::native_overlap_schema();
    eqmom_test::NativeOverlapInput input(schema);
    input.beta22(0);
    input.pack(0.);
    const double minimum = schema.segments()[0].lower_mass_kg;
    const double initial = input.species.dispersedPopulations.front().amounts.at(0);
    auto events = batch(schema);
    events.duration_s = 1.;
    // Leave approximately half the minimum kg on every bubble, so the outlet
    // must account for positive residual material as well as the film exchange.
    events.film = EqmomImplicitFilm{7, 1., [=](const EqmomSecondaryPoint& p, std::uint32_t)
        { return EqmomFilmValues{(p.physical_mass_kg - minimum / 2) / eqmom_test::hydrogen_kg_per_mol, 1., 1.}; }};
    const auto missing = advance_eqmom_population(schema, input.species, input.population, events);
    EXPECT_EQ(missing.status, EqmomEventStatus::MissingBoundaryOutlet) << missing.diagnostic;
    EXPECT_FALSE(missing.endpoint);
    EXPECT_TRUE(missing.replay.empty());
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    const auto result = advance_eqmom_population(schema, input.species, input.population, events);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    const auto& end = *result.endpoint;
    EXPECT_EQ(end.population.number, 0.);
    EXPECT_TRUE(end.quadrature.points.empty());
    EXPECT_TRUE(std::ranges::all_of(end.moments.moments, [](double x) { return x == 0.; }));
    EXPECT_EQ(end.species.amount(schema.catalog(), 7, Phase::Dissolved), initial);
    EXPECT_EQ(end.species.amount(schema.catalog(), 7, Phase::Dispersed, schema.population()), 0.);
    for (const auto& traffic : result.crossings)
        EXPECT_EQ(traffic.forward_count + traffic.backward_count, 0.);
    const auto& record = *result.replay.at(0);
    ASSERT_TRUE(record.dissolved_film);
    EXPECT_TRUE(record.dissolved_film->includes_lower_outlet);
    EXPECT_TRUE(record.dissolved_film->exhausted_original_stock);
    ASSERT_TRUE(record.dissolved_film->grouped_material);
    const auto& groups = *record.dissolved_film->grouped_material;
    EXPECT_EQ(groups[0].family_moles, 0.);
    EXPECT_EQ(groups[1].family_moles, 0.);
    constexpr double tol = 4096 * std::numeric_limits<double>::epsilon();
    EXPECT_NEAR(groups[2].family_moles, -initial, tol * initial);
    detail::CompensatedSum<double> exited, film_kg, terminal_kg;
    for (const auto& item : record.allocations)
    {
        if (item.kind == EqmomAllocationKind::Film)
            film_kg += item.count * (item.donor_mass_kg - item.product_mass_kg);
        else
        {
            ASSERT_EQ(item.kind, EqmomAllocationKind::LowerOutlet);
            EXPECT_GT(item.donor_mass_kg, 0.);
            EXPECT_LT(item.donor_mass_kg, minimum);
            exited += item.count;
            terminal_kg += item.count * item.donor_mass_kg;
        }
    }
    EXPECT_NEAR(exited.value(), 1., tol);
    EXPECT_GT(film_kg.value(), 0.);
    EXPECT_GT(terminal_kg.value(), 0.);
    EXPECT_NEAR((film_kg.value() + terminal_kg.value()) / eqmom_test::hydrogen_kg_per_mol, initial, tol * initial);
}
} // namespace
} // namespace SimpleFluid::Reacting
