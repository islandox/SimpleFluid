/** @file LowMachFilmResponseTests.cc
 * @brief Analytic pressure response against independent continuous-film advances.
 */
#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"
#include "solvers/details/LowMachFilmResponse.hh"
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <numeric>

namespace SimpleFluid::Reacting::vented_detail
{
namespace
{
using Law = eqmom_source_detail::FrozenMassFilmLaw;
constexpr double anchor = 100000., henry = 1.e-6;
constexpr std::array bubble_pressure{300000., 120000.};

// Invert the ideal-gas Laplace law with a bracket independent of the
// pressure predictor. At fixed mass p_b - p is proportional to cbrt(p_b).
double internal_pressure(double p, std::uint32_t tag)
{
    const double base = bubble_pressure[tag];
    double lo = p, hi = 2. * base;
    for (int i = 0; i < 60; ++i)
    {
        const double m = std::midpoint(lo, hi);
        (m - p < (base - anchor) * std::cbrt(m / base) ? lo : hi) = m;
    }
    return std::midpoint(lo, hi);
}

EqmomFilmValues law_values(double, std::uint32_t tag, double p)
{
    return {tag ? .25 : 64., 1., henry * internal_pressure(p, tag)};
}

Law::PressurePartial partial(double, std::uint32_t tag)
{
    return {tag ? .25 : 64., ideal_henry_derivative(henry, anchor, bubble_pressure[tag])};
}

TEST(LowMachFilmResponse, MetadataRetainsFrozenReuseAndCoefficientEnclosuresInEitherOrder)
{
    static_assert(sizeof(Law) == sizeof(std::shared_ptr<const void>));
    const Law plain(law_values, anchor);
    EXPECT_EQ(plain.pressure_partial(), nullptr);
    const auto bounds = [](double lo, double hi, std::uint32_t tag)
    { return Law::Bounds{law_values(lo, tag, anchor), law_values(hi, tag, anchor)}; };
    const auto enclosed = plain.with_enclosure(bounds);
    EXPECT_EQ(enclosed.pressure_partial(), nullptr);
    for (const auto& tagged :
        {enclosed.with_pressure_partial(partial), plain.with_pressure_partial(partial).with_enclosure(bounds)})
    {
        const EqmomImplicitFilm film{7, 1., tagged};
        const auto* stored = film.values.target<Law>();
        ASSERT_NE(stored, nullptr);
        EXPECT_TRUE(stored->matches(plain));
        EXPECT_TRUE(Law(law_values, anchor).matches(*stored));
        EXPECT_FALSE(stored->matches(Law(law_values, anchor + 1.)));
        ASSERT_NE(stored->enclosure(), nullptr);
        ASSERT_NE(stored->pressure_partial(), nullptr);
        const auto bound = (*stored->enclosure())(1., 2., 0);
        ASSERT_TRUE(bound);
        EXPECT_EQ(bound->low.equilibrium_mol_per_m3, film.values({}, 0).equilibrium_mol_per_m3);
        EXPECT_EQ((*stored->pressure_partial())(1., 0).equilibrium_mol_per_m3_per_Pa,
            partial(1., 0).equilibrium_mol_per_m3_per_Pa);
        const auto unbounded = stored->with_enclosure({});
        EXPECT_EQ(unbounded.enclosure(), nullptr);
        EXPECT_NE(unbounded.pressure_partial(), nullptr);
        const auto untagged = stored->with_pressure_partial({});
        EXPECT_NE(untagged.enclosure(), nullptr);
        EXPECT_EQ(untagged.pressure_partial(), nullptr);
    }
}

struct FilmPool
{
    struct Phase
    {
        enum class Role
        {
            DispersedGas
        } role = Role::DispersedGas;
        std::string identity = "bubbles";
    };
    std::shared_ptr<const SpeciesCatalog> catalog =
        std::make_shared<const SpeciesCatalog>(std::vector<SpeciesDefinition>{
            {7, "vapor", 1., {{"V", 1.}}, {SpeciesPhase::Dissolved, SpeciesPhase::Dispersed}}});
    // A smooth join forces the continuous panel solver even without an outlet.
    EqmomPopulationSchema family{catalog, catalog->fingerprint(), "bubbles", Phase{}, 1., {{7, 1.}},
        {{1., 8., EqmomKernelKind::Beta, 1, 4, 0, EqmomCoordinateKind::CubeRootPhysicalMass},
            {3.375, 27., EqmomKernelKind::Beta, 1, 4, 1, EqmomCoordinateKind::CubeRootPhysicalMass},
            {21.952, std::numeric_limits<double>::infinity(), EqmomKernelKind::ShiftedGamma, 2, 4, 1,
                EqmomCoordinateKind::CubeRootPhysicalMass}},
        EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum, EqmomUpperBoundaryPolicy::Unbounded,
        {EqmomInversionVersion::StrictCentered, EqmomQuadratureVersion::Gaussian,
            EqmomPackingVersion::NativeCubicBeta1}};
    CellSpeciesState species{*catalog};
    EqmomPopulationState population;

    explicit FilmPool(std::size_t occupied)
    {
        EqmomExpandedMoments moments{std::vector<double>(family.total_moment_width())};
        double moles = 0.;
        for (std::size_t r = 0; r < occupied; ++r)
        {
            const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{family, r};
            const double x = r ? .5 : .25;
            // A finite-width Beta law avoids a rank transition when
            // the receiving stock is compacted. Integrate its raw powers.
            std::array<double, 4> raw{1.};
            constexpr double concentration = 256.;
            for (size_t k = 1; k < raw.size(); ++k)
                raw[k] = raw[k - 1] * (x * concentration + k - 1.) / (concentration + k - 1.);
            const auto packet = coordinate.project_raw_moments(raw);
            auto segment = moments.segment(family, r);
            std::copy_n(packet.begin(), segment.size(), segment.begin());
            moles += coordinate.native_segment_mass_kg(segment);
        }
        species.dispersedPopulations = {{"bubbles", {moles}}};
        species.set_amount(*catalog, 7, SpeciesPhase::Dissolved, 1.);
        population.number = static_cast<double>(occupied);
        population.shape = eqmom_pack_moments(family, population.number, std::array{moles}, moments);
    }
    EqmomEventBatch events(double p) const
    {
        EqmomEventBatch events;
        events.family_fingerprint = family.fingerprint();
        events.duration_s = 1.;
        events.lower_outlet = EqmomPhaseExchange::Dissolved;
        events.film = EqmomImplicitFilm{7, 1., Law(law_values, p).with_pressure_partial(partial)};
        return events;
    }
};

TEST(LowMachFilmResponse, SharedDissolvedPoolMatchesContinuousFilmWithContrastingLaplacePressures)
{
    for (std::size_t n : {1u, 2u})
    {
        SCOPED_TRACE(n);
        FilmPool pool(n);
        const auto events = pool.events(anchor);
        FilmResponse response(pool.family, events);
        const auto trial = advance_eqmom_population(pool.family, pool.species, pool.population, events);
        ASSERT_TRUE(trial.accepted()) << trial.diagnostic;
        ASSERT_EQ(trial.replay.size(), 1u);
        const auto& stage = *trial.replay.front();
        ASSERT_TRUE(stage.dissolved_film && stage.dissolved_film->grouped_material);
        response.accept(stage);
        const auto packets = response.finish();
        ASSERT_EQ(packets.size(), 3u);
        constexpr double step = 64.;
        const auto plus =
            advance_eqmom_population(pool.family, pool.species, pool.population, pool.events(anchor + step));
        const auto minus =
            advance_eqmom_population(pool.family, pool.species, pool.population, pool.events(anchor - step));
        ASSERT_TRUE(plus.accepted()) << plus.diagnostic;
        ASSERT_TRUE(minus.accepted()) << minus.diagnostic;
        double weighted = 0., reference = 0.;
        for (std::size_t r = 0; r < n; ++r)
        {
            // Compare film exchange on the donor support. Final segment
            // moments also contain moving join labels, whose redistribution
            // is not a separate transfer from the dissolved pool.
            const auto kg = [&](const auto& result)
            {
                detail::CompensatedSum<double> change;
                for (const auto& packet : result.replay.front()->allocations)
                    if (packet.kind == EqmomAllocationKind::Film && packet.donor_segment == r)
                        change += packet.count * (packet.product_mass_kg - packet.donor_mass_kg);
                return change.value();
            };
            const auto slope = (kg(plus) - kg(minus)) / (2. * step);
            ASSERT_TRUE(packets[r].film_kg_per_pa);
            EXPECT_NEAR(*packets[r].film_kg_per_pa / slope, 1., 2.e-7);
            EXPECT_EQ(packets[r].birth_kg, 0.);
            const double v = anchor / bubble_pressure[r];
            weighted += v * (*packets[r].film_kg_per_pa);
            reference += v * slope;
        }
        EXPECT_NEAR(weighted / reference, 1., 2.e-7);
        EXPECT_LT(weighted, 0.);
        if (n == 1)
            EXPECT_NEAR(
                *packets[0].film_kg_per_pa / (-64. * partial(0., 0).equilibrium_mol_per_m3_per_Pa / 65.), 1., 1.e-13);
        else
            EXPECT_GT(*packets[1].film_kg_per_pa, 0.); // A shared pool redistributes the response.
    }
}

TEST(LowMachFilmResponse, EquilibriumAndMovingDonorsShareTheSameSegment)
{
    FilmPool pool(1);
    const auto events = pool.events(anchor);
    FilmResponse response(pool.family, events);
    EqmomSubstepReplayRecord record;
    record.duration_s = 1.;
    record.predecessor_samples = {{0, 0, 2., 0., 1., true}, {0, 1, 3., 0., 2., true}};
    record.allocations = {{EqmomAllocationKind::Film, 1., 0, {}, 2., 0., 2.125}};
    response.accept(record);
    const auto packet = response.finish().front();
    ASSERT_TRUE(packet.film_kg_per_pa);
    const double expected = -192. * partial(0., 0).equilibrium_mol_per_m3_per_Pa / 193.;
    EXPECT_NEAR(*packet.film_kg_per_pa / expected, 1., 1.e-13);
    record.stage = EqmomReplayStage::FilmAndBirths;
    FilmResponse split(pool.family, events);
    split.accept(record);
    EXPECT_FALSE(split.finish().front().film_kg_per_pa);
}

TEST(LowMachFilmResponse, SplitStageUsesThePredictedMidpointMassAndPool)
{
    FilmPool pool(1);
    auto events = pool.events(anchor);
    const Law frozen(+[](double, std::uint32_t) { return EqmomFilmValues{.125, 1., .5}; });
    events.film->values = frozen.with_pressure_partial(
        [](double mass, std::uint32_t) { return Law::PressurePartial{.125, mass, EqmomFilmValues{.125, 1., .5}}; });
    FilmResponse response(pool.family, events, true, &pool.species);
    EqmomSubstepReplayRecord record;
    record.duration_s = 1.;
    record.stage = EqmomReplayStage::FilmAndBirths;
    record.allocations = {{EqmomAllocationKind::Film, 1., 0, {}, 2., 0., 2.05}};
    response.accept(record);
    const auto packets = response.finish();
    ASSERT_TRUE(packets[0].film_kg_per_pa);
    // m_mid = 2 + .5*.125*(1-.5). Midpoint pool denominator is 1+.125/2.
    const double expected = -.125 * 2.03125 / 1.0625;
    EXPECT_NEAR(*packets[0].film_kg_per_pa / expected, 1., 1.e-14);
}

TEST(LowMachFilmResponse, RoutedBirthAndFirstPassageDebitAreDistinctFromTheFilmDonor)
{
    using enum EqmomAllocationKind;
    FilmPool pool(1);
    auto events = pool.events(anchor);
    FilmResponse response(pool.family, events);
    EqmomSubstepReplayRecord record;
    record.duration_s = 1.;
    record.allocations = {{Film, 2., 0, {}, 2., 0., 1.}, {LowerOutlet, 2., 0, {}, 1.},
        {ProductDestination, .25, {}, 0, 0., 0., 4.}, {ProductDestination, .75, {}, 1, 0., 0., 4.},
        {Birth, 1., {}, {}, 0., 0., 4.}, {Birth, 1., {}, {}, 0., 0., 5.}, {ProductDestination, 1., {}, 1, 0., 0., 5.}};
    response.accept(record);
    auto packets = response.finish();
    ASSERT_EQ(packets.size(), 3u);
    EXPECT_EQ(packets[0].film_kg, -4.);
    EXPECT_EQ(packets[0].film_count, 2.);
    EXPECT_EQ(packets[0].birth_kg, 1.);
    EXPECT_EQ(packets[1].birth_kg, 8.);
    EXPECT_EQ(packets[1].film_kg, 0.);
    EXPECT_FALSE(packets[0].film_kg_per_pa);
    EXPECT_FALSE(packets[1].film_kg_per_pa);
    FilmResponse inactive(pool.family, events, false);
    inactive.accept(record);
    EXPECT_TRUE(inactive.finish().empty());
}

TEST(LowMachFilmResponse, OpaqueConstantEquilibriumNeverImpliesHenrySensitivity)
{
    FilmPool pool(2);
    auto events = pool.events(anchor);
    events.film->values = [](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{1., 1., .5}; };
    const auto result = advance_eqmom_population(pool.family, pool.species, pool.population, events);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    FilmResponse response(pool.family, events);
    for (const auto& stage : result.replay)
        response.accept(*stage);
    const auto packets = response.finish();
    for (const auto& packet : std::span(packets).first(2))
    {
        EXPECT_GT(packet.film_kg, 0.);
        EXPECT_FALSE(packet.film_kg_per_pa);
    }
}
} // namespace
} // namespace SimpleFluid::Reacting::vented_detail
