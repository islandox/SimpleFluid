/** @file LowMachGasResponseTests.cc
 * @brief Measured source branches and their pressure correction in a coupled preview.
 */
#include "solvers/details/LowMachEqmomNativeSources.hh"
#include "solvers/details/LowMachGasResponse.hh"
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <memory>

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
