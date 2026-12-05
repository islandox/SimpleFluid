/** @file EqmomOverlapBalanceTests.cc
 * @brief Native inventory and stationary label checks for overlapping EQMOM supports.
 */
#include "equations/EqmomPopulationEvents.hh"
#include "equations/details/EqmomPopulationStepper.hh"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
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
} // namespace
} // namespace SimpleFluid::Reacting
