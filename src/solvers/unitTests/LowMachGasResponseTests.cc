/** @file LowMachGasResponseTests.cc
 * @brief Measured source branches and their pressure correction in a coupled preview.
 */
#include "solvers/details/LowMachEqmomNativeSources.hh"
#include "solvers/details/LowMachGasResponse.hh"
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <random>

namespace SimpleFluid::Reacting::vented_detail
{
namespace
{
TEST(LowMachGasResponse, ExactLinearLimitAndPiecewiseCompressionIncludeFixedStockOnce)
{
    std::array<GasResponse, 2> phases;
    auto& gas = phases[0];
    gas.update(100., 32., 64., 64., 1., true);
    gas.update(101., 16., 48., 48., 1., true);
    // No off sample. Even a large increment must use the same secant.
    for (double dp : {-128., 0., 128.})
    {
        EXPECT_EQ(gas_slope(phases, 1., dp), 17.);
        EXPECT_EQ(gas_change(phases, 1., dp), 17. * dp);
    }
    // Two different thresholds at +2 and -3 Pa. Integrate the three
    // constant slopes independently of the order of the phases.
    gas.hinge = {16., 2., 2., true};
    phases[1].hinge = {8., 1., -3., false};
    EXPECT_EQ(gas_change(phases, 1., 0.), 0.);
    EXPECT_EQ(gas_slope(phases, 1., 0.), 18.);
    EXPECT_EQ(gas_slope(phases, 1., 5.), 4.);
    EXPECT_EQ(gas_slope(phases, 1., -5.), 25.);
    EXPECT_EQ(gas_change(phases, 1., 2.), 36.);
    EXPECT_EQ(gas_change(phases, 1., 5.), 36. + 3. * 4.);
    EXPECT_EQ(gas_change(phases, 1., -3.), -54.);
    EXPECT_EQ(gas_change(phases, 1., -5.), -54. - 2. * 25.);
}

TEST(LowMachGasResponse, ContinuingFilmAboveCompressionPreservesTheBirthSlopeOnReturn)
{
    // The film branch is steeper than the fixed-stock EOS. The forming
    // branch is over 5800 times steeper again. Neither is a dry sample.
    constexpr double threshold = 131072., fixed = 1.e-15;
    constexpr double birth = 1.645e-11, film = 2.831e-15, background = 8.e-11;
    GasResponse response;
    const auto observe = [&](double offset)
    {
        const double source = background - offset * (offset < 0. ? birth : film);
        response.update(threshold + offset, source, 1., 1., fixed, offset < 0.);
    };
    observe(-4.);
    observe(-2.);
    observe(6.);
    for (double delta : {3., 5., -1., -3., 2.})
    {
        observe(delta);
        const auto& fit = response.hinge;
        EXPECT_NEAR(fit.c_off / film, 1., 2.e-11);
        EXPECT_NEAR(fit.c_on / birth, 1., 2.e-13);
        EXPECT_GT(fit.c_off, fixed);
        EXPECT_GT(fit.c_on, 5800. * fit.c_off);
        EXPECT_NEAR(fit.switch_delta / -delta, 1., 2.e-13);
        EXPECT_NEAR(fit.slope(-2. * delta) / (delta > 0. ? birth : film), 1., 2.e-11);
        EXPECT_NEAR(fit.change(-2. * delta) / (-delta * (birth + film)), 1., 2.e-13);
    }
}

TEST(LowMachGasResponse, DisappearanceUsesTheFormingVolumeAndContradictorySupportDropsTheStaleBoundary)
{
    GasResponse response;
    response.update(100., 8., 8., 16., 1., true);
    response.update(101., 4., 4., 8., 1., true);
    response.update(104., 0., 0., 0., 1., false);
    EXPECT_EQ(response.hinge.switch_delta, -2.);
    EXPECT_EQ(response.hinge.change(-3.), -8.);
    EXPECT_EQ(response.hinge.change(4.), 0.);
    // Production above the last off pressure invalidates that bracket.
    response.update(105., 2., 2., 4., 1., true);
    EXPECT_EQ(response.hinge.c_on, response.hinge.c_off);
    EXPECT_EQ(response.hinge.change(8.), 8. * response.hinge.slope(0.));
    // A new dry sample below the forming point cannot define a decreasing switch.
    response.update(103., 0., 0., 0., 1., false);
    EXPECT_EQ(response.hinge.change(-10.), 0.);
}

TEST(LowMachGasResponse, AdjacentPressureSamplesCannotCreateAnUnresolvedSwitchSlope)
{
    GasResponse gas;
    gas.update(128., .5, 1., 1., 0., true);
    gas.update(std::nextafter(128., 129.), 0., 0., 0., 0., false);
    EXPECT_EQ(gas.hinge.c_on, 0.);
    EXPECT_EQ(gas.hinge.c_off, 0.);
}

TEST(LowMachGasResponse, CollisionBeforeFilmSeedsFromDissolvedStockAndRefinementDiscardsTheBracket)
{
    const SpeciesCatalog catalog({{7, "vapor", .25, {}, {SpeciesPhase::Dissolved, SpeciesPhase::Dispersed}}});
    eqmom_native_detail::SourceReceipt receipt;
    receipt.predecessor.population.number = 1.;
    receipt.dissolved_predecessor_moles = {8.};
    auto collision = std::make_shared<EqmomSubstepReplayRecord>();
    collision->stage = EqmomReplayStage::FirstCollision;
    collision->coalescence_count = 1.;
    collision->duration_s = .5;
    auto exchange = std::make_shared<EqmomSubstepReplayRecord>();
    exchange->stage = EqmomReplayStage::FilmAndBirths;
    exchange->dissolved_film.emplace().species = 7;
    exchange->duration_s = 1.;
    auto last = std::make_shared<EqmomSubstepReplayRecord>(*collision);
    last->stage = EqmomReplayStage::LastCollision;
    receipt.replay = {collision, exchange, last};
    GasResponse response;
    EXPECT_EQ(response.update_forming(128., .5, 1., .25, 1.e-15, receipt, catalog), .25 * 2. / 128.);
    auto unsplit = std::make_shared<EqmomSubstepReplayRecord>(*exchange);
    unsplit->stage = EqmomReplayStage::Unsplit;
    auto same_interval = receipt;
    same_interval.replay = {unsplit};
    response.update(132., .125, .75, .75 * .28125, 1.e-15, false, &same_interval);
    ASSERT_GT(response.hinge.c_on, response.hinge.c_off);
    receipt.reused_substep_schedule = true;
    receipt.refinements = 1;
    response.update_forming(128., .375, 1., .25, 1.e-15, receipt, catalog);
    // The partition jump is excluded from pressure differencing. Value
    // the incremental gas using the change at the same transported mass.
    constexpr double incremental = (.25 - .75 * .28125) / .25;
    EXPECT_EQ(response.hinge.c_on, incremental * 2. / 128.);
    EXPECT_EQ(response.hinge.c_off, response.hinge.c_on);
}

struct EnvelopeCell
{
    struct Sample
    {
        double p, birth, film;
        std::optional<double> partial = 0.;
        int leaves = 2;
        bool retained = false, refined = false, track = true;
        double specific = 1.;
    };

    GasResponse gas;
    Compression response(double dp = 0.) const { return gas_response({&gas, 1}, 0., dp); }

    void sample(const Sample& x)
    {
        static const SpeciesCatalog catalog({{7, "vapor", 1., {}, {SpeciesPhase::Dissolved, SpeciesPhase::Dispersed}}});
        eqmom_native_detail::SourceReceipt receipt;
        receipt.reused_substep_schedule = x.retained;
        receipt.refinements = x.refined;
        auto leaf = std::make_shared<EqmomSubstepReplayRecord>();
        leaf->duration_s = 1. / x.leaves;
        receipt.replay.assign(x.leaves, leaf);

        // Incompressible quadrature isolates transfer from inventory compression.
        GasInventory anchor;
        anchor.pressure = x.p;
        anchor.segments.resize(1);
        if (x.specific > 0.)
        {
            const double mass = 32. + x.birth + x.film, volume = mass * x.specific;
            anchor.segments[0] = {mass, volume, {{volume, std::numeric_limits<double>::infinity(), 0.}}};
        }
        const std::array transfers{SegmentTransfer{
            .birth_kg = x.birth, .film_kg = x.film, .birth_count = x.birth, .film_kg_per_pa = x.partial}};
        gas.sample_segments(std::move(anchor), transfers, x.p, 0., &receipt, catalog, x.track);
    }
};

TEST(LowMachGasResponse, EndpointVolumesBracketBirthAcrossFreshSchedules)
{
    for (const bool track : {false, true})
    {
        EnvelopeCell cell;
        cell.sample({104., 0., 0., {}, 2, false, false, track, 0.});
        cell.sample({100., 2., 6., 0., 8});
        EXPECT_EQ(cell.response(4.).change, 8.);
    }
    EnvelopeCell cell;
    cell.sample({100., 2., 0., 0., 4});
    cell.sample({104., 0., 0., 0., 2, false, false, true, 3.});
    // The lost gas occupied 2 m³ on the forming side, even though
    // the remaining population has three times that specific volume.
    EXPECT_EQ(cell.response(-4.).change, -2.);
    cell.sample({100., 2., 6., 0., 4, true, true});
    EXPECT_EQ(cell.response().tangent, 0.);
}

TEST(LowMachGasResponse, SaturatedFormationUsesBothSecantsInsideThePressureBracket)
{
    EnvelopeCell cell;
    cell.sample({104., 0., 0.});
    cell.sample({100., 7., 0.});
    cell.sample({101., 6., 0.});
    // The interpolating quadratic through (100,7), (101,6), (104,0)
    // has derivative -1.25 at the middle observation.
    EXPECT_EQ(cell.response().tangent, 1.25);
    EXPECT_EQ(cell.response(4.).tangent, 0.);
}

TEST(LowMachGasResponse, CrossingTightensOnlyOnAMissedReturn)
{
    EnvelopeCell cell;
    cell.sample({100., 2., 6.});
    cell.sample({101., 1., 3.});
    cell.sample({103., 0., 0.});
    EXPECT_EQ(cell.response(-1.).change, 0.);
    EXPECT_EQ(cell.response(-2.).change, -4.);
    for (int leaves : {4, 8})
    {
        EnvelopeCell dry;
        dry.sample({100., 2., 6.});
        dry.sample({104., 0., 0., 0., 4});
        dry.sample({103., 0., 0., 0., leaves});
        EXPECT_EQ(dry.response(-3.).change, -3.);
        dry.sample({104., 0., 0., 0., leaves});
        EXPECT_EQ(dry.response(-4.).tangent, 1.);
        dry.sample({99., 0., 0., 0., leaves});
        const double slope = dry.response(-1.).tangent;
        EXPECT_GT(slope, 0.);
        dry.sample({std::nextafter(99., 100.), 0., 0., 0., leaves});
        EXPECT_EQ(dry.response(-1.).tangent, slope);
    }
}

TEST(LowMachGasResponse, UnresolvedOrReversedTransfersPreserveTheFitAndRefreshExplicitPartials)
{
    EnvelopeCell cell;
    cell.sample({100., 3., 6., -1.});
    cell.sample({101., 2., 3., -1.});
    EXPECT_EQ(cell.response().tangent, 4.);
    cell.sample({101., 2., 3., -1.25});
    EXPECT_EQ(cell.response().tangent, 4.25);
    cell.sample({std::nextafter(101., 102.), 2., 3., -1.25});
    EXPECT_EQ(cell.response().tangent, 4.25);
    for (bool retained : {false, true})
    {
        auto reversed = cell;
        reversed.sample({101. + 2.e-6, .5, 5., 0., retained ? 2 : 4, retained});
        EXPECT_EQ(reversed.response().tangent, 4.25);
    }
    EnvelopeCell opaque;
    opaque.sample({100., 0., 6., {}});
    opaque.sample({101., 0., 3., {}});
    opaque.sample({101., 0., 3., {}});
    EXPECT_EQ(opaque.response().tangent, 3.);

    EnvelopeCell tail;
    tail.sample({104., 0., 0., -1.});
    tail.sample({100., 2., 6., -1.});
    tail.sample({101., 1., 8., {}});
    EXPECT_EQ(tail.response().tangent, 2.);
    EXPECT_EQ(tail.response(4.).tangent, 1.);
}

TEST(LowMachGasResponse, MixedFilmReplayRedistributesTheOriginalRatesOnce)
{
    const SpeciesCatalog catalog({{7, "vapor", 1., {}, {SpeciesPhase::Dissolved, SpeciesPhase::Dispersed}}});
    GasResponse gas;
    const auto sample = [&](double p, double film)
    {
        GasInventory anchor;
        anchor.pressure = p;
        anchor.segments.resize(2, {1., 1., {{1., std::numeric_limits<double>::infinity(), 0.}}});
        const std::array transfers{SegmentTransfer{.film_kg = film}, SegmentTransfer{.film_kg_per_pa = 1.}};
        gas.sample_segments(std::move(anchor), transfers, p, 0., nullptr, catalog, true);
    };
    sample(100., 6.);
    for (int i = 0; i < 3; ++i)
    {
        sample(101., 3.);
        EXPECT_EQ(gas_slope({&gas, 1}, 0., 0.), 2.);
    }
}

TEST(LowMachGasResponse, NarrowActivationBandConvergesOnAUniformPeriodicRow)
{
    // The periodic face Laplacian vanishes on the uniform mode. The
    // boundary conductance equals the birth compliance, so equilibrium
    // lies at half the activation width regardless of pressure scale.
    constexpr double p0 = 1.e5, conductance = 0x1p-34;
    for (const double width : {0x1p-10, 0x1p-9})
    {
        std::array<EnvelopeCell, 36> row;
        double p = p0;
        for (int i = 0; i < 4; ++i)
        {
            const double birth = conductance * std::max(0., p0 + width - p);
            double next = 0.;
            for (auto& cell : row)
            {
                cell.sample({p, birth, 0., 0., birth > 0. ? 8 : 2});
                double lo = -2. * width, hi = 2. * width;
                for (int j = 0; j < 60; ++j)
                {
                    const double x = std::midpoint(lo, hi);
                    if (conductance * x + cell.response(x).change < birth - conductance * (p - p0))
                        lo = x;
                    else
                        hi = x;
                }
                const double candidate = p + std::midpoint(lo, hi);
                if (next != 0.)
                    EXPECT_EQ(candidate, next);
                next = candidate;
            }
            p = next;
            if (i >= 1)
                EXPECT_EQ(p, p0 + width / 2.);
        }
    }
}

TEST(LowMachGasResponse, SeededHistoriesStayMonotoneAndIdempotent)
{
    std::mt19937_64 random(0x19625);
    for (int run = 0; run < 2048; ++run)
    {
        EnvelopeCell cell;
        double p = 1.e5;
        int leaves = 2;
        for (int i = 0; i < 32; ++i)
        {
            double dp = int(random() % 11) - 5;
            if (random() % 5 == 0)
                dp = std::nextafter(p, p + 1.) - p;
            if (random() % 9 == 0)
                dp = 0.;
            p += dp;
            const bool retained = random() % 2, refined = retained && random() % 6 == 0;
            if (!retained || refined)
                leaves = 2 << (random() % 3);
            const double birth = random() % 3 == 0 ? 0. : (1 + random() % 32) / 8.;
            const double film = (int(random() % 49) - 16) / 8.;
            std::optional<double> partial;
            if (random() % 2)
                partial = (int(random() % 7) - 4) / 8.;
            const EnvelopeCell::Sample sample{p, birth, film, partial, leaves, retained, refined};
            cell.sample(sample);
            if (refined)
                ASSERT_EQ(cell.gas.segments[0].births.hinge.c_on, 0.);
            auto copy = cell;
            if (!refined)
                copy.sample(sample);
            double last = -std::numeric_limits<double>::infinity();
            for (double x : {-10., -1., 0., 1., 10.})
            {
                const auto q = cell.response(x);
                ASSERT_TRUE(q.valid);
                ASSERT_GE(q.tangent, 0.);
                ASSERT_GE(q.change, last);
                if (x == 0.)
                    ASSERT_EQ(q.change, 0.);
                last = q.change;
                const auto replay = copy.response(x);
                ASSERT_EQ(replay.change, q.change);
                ASSERT_EQ(replay.tangent, q.tangent);
            }
        }
    }
}

TEST(LowMachGasResponse, SegmentIntegralMatchesTangentThroughLargeExcursions)
{
    GasResponse gas;
    gas.inventory.pressure = 100000.;
    gas.inventory.segments = {
        {1., 1., {{.4, 101000., 1000.}, {.6, 110000., 10000.}}}, {2., 3., {{3., 135000., 35000.}}}};
    gas.isothermal = gas.inventory.evaluate(0.).tangent;
    gas.segments.resize(2);
    gas.segments[0].births.hinge = {.001, 0., -7500., false};
    gas.segments[1].births.hinge = {.003, 0., 15000., true};
    gas.segments[0].film_compliance = .0002;
    gas.segments[1].film_compliance = .0001;
    const auto q = [&](double x) { return gas_response({&gas, 1}, 1.1 * gas.isothermal, x); };
    double last = -std::numeric_limits<double>::infinity();
    for (int x = -80000; x <= 120000; x += 25)
    {
        const auto endpoint = q(x);
        ASSERT_TRUE(endpoint.valid);
        ASSERT_GE(endpoint.change, last);
        last = endpoint.change;
        if (x == -7500 || x == 15000)
        {
            const auto left = q(x - .001), right = q(x + .001);
            EXPECT_NEAR((right.change - left.change) / (.001 * (left.tangent + right.tangent)), 1., 1.e-6);
        }
        else
        {
            const double fd = (q(x + .25).change - q(x - .25).change) / .5;
            ASSERT_NEAR(fd / endpoint.tangent, 1., 1.e-7);
        }
    }
    gas.segments.clear();
    const auto flat = [&](double x) { return gas_response({&gas, 1}, gas.isothermal / 2., x); };
    EXPECT_EQ(flat(150000.).tangent, 0.);
    EXPECT_NEAR(flat(150000.).change / flat(300000.).change, 1., 1.e-12);
}

TEST(LowMachGasResponse, RejectsMalformedInputsAndResolvesStrongCompression)
{
    EnvelopeCell missing;
    missing.sample({100., 1., 0., 0., 2, false, false, true, 0.});
    EXPECT_EQ(missing.response(1.).change, 0.);
    EnvelopeCell trace;
    trace.sample({100., 2.e-270, 0.});
    trace.sample({101., 1.e-270, 0.});
    EXPECT_NEAR(trace.response().tangent / 1.e-270, 1., 1.e-13);
    EnvelopeCell cell;
    cell.sample({100., 0., 0., std::numeric_limits<double>::quiet_NaN()});
    EXPECT_FALSE(cell.response().valid);
    cell.sample({101., 0., 0., -1.e308, 2, false, false, true, 4.});
    EXPECT_FALSE(cell.response().valid);
    cell.sample({102., 0., 0.});
    cell.gas.segments.front().births.hinge = {0., 2., 0., false};
    EXPECT_FALSE(cell.response(1.).valid);
    EXPECT_FALSE(gas_response({}, -1., 1.).valid);

    GasResponse gas;
    gas.inventory.pressure = 1.;
    gas.inventory.segments = {{1., 1., {{1., 1., 0.}}}};
    gas.isothermal = 1.;
    const auto q = gas_response({&gas, 1}, 1., 0x1p54);
    ASSERT_TRUE(q.valid);
    EXPECT_DOUBLE_EQ(q.change, 1.);
    EXPECT_DOUBLE_EQ(q.tangent, 0x1p-108);
}

TEST(LowMachGasResponse, ReorderedSubstepsOfEqualCountResetTheFilmSecant)
{
    eqmom_native_detail::SourceReceipt receipt;
    auto short_step = std::make_shared<EqmomSubstepReplayRecord>();
    short_step->duration_s = .25;
    auto long_step = std::make_shared<EqmomSubstepReplayRecord>();
    long_step->duration_s = .5;
    receipt.replay = {short_step, short_step, long_step};
    GasResponse response;
    const auto observe = [&](double p, double source)
    { return response.update(p, source, 1., 1., 1.e-15, false, &receipt); };
    EXPECT_EQ(observe(100., .75), 0.);
    EXPECT_EQ(observe(101., .625), .125);
    receipt.replay = {long_step, short_step, short_step};
    EXPECT_EQ(observe(102., .25), 0.);
    EXPECT_EQ(observe(103., .1875), .0625);
}
} // namespace
} // namespace SimpleFluid::Reacting::vented_detail
