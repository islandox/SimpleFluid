/** @file testLowMachPressurePredictor.cc
 * @brief Independent scalar and distributed roots for the pressure active-set iteration.
 */
#include "solvers/details/LowMachPressurePredictor.hh"
#include "utils/testing_environment.hh"
#include <Teuchos_CommHelpers.hpp>
#include <Tpetra_Core.hpp>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdlib>
#include <gtest/gtest.h>
#include <limits>

namespace SimpleFluid::Reacting::vented_detail
{
namespace
{
testing::Environment* const environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);

class LowMachPressurePredictor : public testing::Test
{
protected:
    const Teuchos::RCP<const Teuchos::Comm<int>> comm = Tpetra::getDefaultComm();

    void SetUp() override
    {
        if (const char* ranks = std::getenv("SIMPLEFLUID_PREDICTOR_RANKS"))
            ASSERT_EQ(comm->getSize(), std::stoi(ranks));
        RecordProperty("actual_mpi_ranks", comm->getSize());
    }
};

TEST_F(LowMachPressurePredictor, StationaryIncrementChecksTheGroundedRowAndAllPhysicalRates)
{
    std::vector<double> rhs, weights;
    // With L=16 the two free rows give sqrt(98), but the omitted
    // gauge row raises the compatible norm to sqrt(294) > L.
    const std::array target{14., -7., -7.};
    for (int i = 0; i < 3; ++i)
        if (i % comm->getSize() == comm->getRank())
        {
            rhs.push_back(target[i]);
            weights.push_back(1. / 3.);
        }
    const auto norm = [&](double physical, double linear, double defect = 0.)
    { return stationary_pressure_norm(*comm, rhs, weights, defect, physical, linear); };
    EXPECT_FALSE(norm(128., 16.));
    EXPECT_FALSE(norm(128., 1.e200));
    for (double& value : rhs)
        value *= .5;
    const auto half = norm(128., 16.);
    ASSERT_TRUE(half);
    EXPECT_NEAR(*half / std::sqrt(73.5), 1., 8. * std::numeric_limits<double>::epsilon());
    EXPECT_FALSE(norm(128., 8.));
    EXPECT_FALSE(norm(128., comm->getRank() == 0 ? 0. : 16.));
    // Retain a measurable norm when its unscaled square would underflow.
    for (double& value : rhs)
        value = std::ldexp(value, -600);
    const auto tiny = norm(128., 1.e200);
    ASSERT_TRUE(tiny);
    EXPECT_NEAR(std::ldexp(*tiny, 600) / std::sqrt(73.5), 1., 8. * std::numeric_limits<double>::epsilon());
    for (double& value : rhs)
        value = std::ldexp(value, 600);
    // Subtracting a uniform defect leaves compatible rows within the
    // linear gate, but an unmodified physical row still exceeds 128.
    for (double& value : rhs)
        value += 128.;
    EXPECT_FALSE(norm(128., 16., 384.));
}

TEST_F(LowMachPressurePredictor, StationaryIncrementResolvesSubnormalRowsOnOneOrSeveralOwners)
{
    constexpr double smallest = std::numeric_limits<double>::denorm_min();
    for (bool distributed : {false, true})
    {
        std::vector<double> rhs, weights;
        for (int i = 0; i < 4; ++i)
            if ((distributed ? i % comm->getSize() : 0) == comm->getRank())
            {
                rhs.push_back(i % 2 ? -smallest : smallest);
                weights.push_back(.25);
            }
        // Four equal magnitudes have norm twice the smallest positive
        // number, including with all four rows on the same rank.
        EXPECT_FALSE(stationary_pressure_norm(*comm, rhs, weights, 0., 8. * smallest, smallest));
        const auto norm = stationary_pressure_norm(*comm, rhs, weights, 0., 16. * smallest, 2. * smallest);
        ASSERT_TRUE(norm);
        EXPECT_EQ(*norm, 2. * smallest);
    }
}

TEST_F(LowMachPressurePredictor, FrozenCapProposalChecksBothRatesAndEveryOwner)
{
    const bool owner = comm->getRank() == comm->getSize() - 1;
    std::vector<GasResponse> gas(owner ? 1 : 0);
    const std::vector<double> first(gas.size(), .25), slope(gas.size(), .5), fixed(gas.size(), 1.);
    std::vector<PressureInterval> interval(gas.size(), {1., -2., 2.});
    const PressurePredictor predictor{gas, fixed, 1, .5, interval, 1.e-12};
    const auto resolved = [&](double ideal, double represented)
    { return predictor.resolves_cap_move(*comm, first, slope, ideal, represented, 1.e-10); };
    if (owner)
        gas.front().hinge = {4., 1., 1., true};
    EXPECT_TRUE(resolved(1., 1.25));
    EXPECT_FALSE(resolved(1., 2.)); // Only the represented move crosses onset.
    EXPECT_FALSE(resolved(2., 1.));
    EXPECT_FALSE(resolved(1., 0.));
    EXPECT_FALSE(resolved(1., -1.));
    EXPECT_FALSE(resolved(1., std::numeric_limits<double>::infinity()));
    if (owner)
        gas.front().hinge = {};
    EXPECT_FALSE(resolved(3.5, 3.5)); // Upper bound is open.
    EXPECT_TRUE(resolved(3., 3.));

    // A directed mode on an empty rank still vetoes the shortcut.
    const int rounding = std::fegetround();
    if (comm->getRank() == 0)
        EXPECT_EQ(std::fesetround(FE_UPWARD), 0);
    EXPECT_FALSE(resolved(3., 3.));
    EXPECT_EQ(std::fesetround(rounding), 0);
    EXPECT_TRUE(resolved(3., 3.));

    // A rounded product of two plus a nearly cancelling offset
    // lands at the open upper bound. The exact product is 2 - 2*eps^2.
    constexpr double eps = std::numeric_limits<double>::epsilon();
    constexpr double rate = 2. * (1. - eps);
    const std::vector<double> start(gas.size(), -2. + eps), response(gas.size(), 1. + eps);
    if (owner)
        interval[0] = {1., -3., eps};
    EXPECT_FALSE(predictor.resolves_cap_move(*comm, start, response, rate, rate, 1.e-10));
    if (owner)
        interval[0].upper = std::nextafter(eps, 1.);
    EXPECT_TRUE(predictor.resolves_cap_move(*comm, start, response, rate, rate, 1.e-10));
}

TEST_F(LowMachPressurePredictor, FrozenCapChecksNonlinearCompressionAtTheCellVolumeScale)
{
    const bool owner = comm->getRank() == 0;
    std::vector<GasResponse> gas(owner ? 1 : 0);
    if (owner)
    {
        gas.front().inventory.pressure = 100.;
        gas.front().inventory.segments.push_back({1., 1., {{1., 100., 0.}}});
        gas.front().isothermal = .01;
    }
    const std::vector<double> fixed(gas.size(), .01), first(gas.size(), 0.), slope(gas.size(), 1.);
    const std::vector<PressureInterval> interval(gas.size(), {2., -90., 90.});
    // Compression dp/(100+dp) differs from dp/100 by
    // dp^2/(100*(100+dp)). Normalize this by the two-unit cell volume.
    const double reference = 1. / (100. * 101. * 2.);
    const PressurePredictor predictor{gas, fixed, 1, 1., interval, 1.01 * reference};
    EXPECT_TRUE(predictor.resolves_cap_move(*comm, first, slope, 1., 1., 2. * reference));
    EXPECT_FALSE(predictor.resolves_cap_move(*comm, first, slope, 1., 1., .99 * reference));
    EXPECT_FALSE(predictor.resolves_cap_move(*comm, first, slope, 1., 1.1, 2. * reference));
}

TEST_F(LowMachPressurePredictor, ExactRootOnEitherSideAndNoSolveAtTheKink)
{
    std::array<GasResponse, 1> gas;
    const std::array fixed{1.};
    const PressurePredictor predictor{gas, fixed, 1, .5};
    for (const double sign : {-1., 1.})
    {
        gas[0].hinge = {7., 1., sign * 2., sign > 0.};
        // The scalar face coefficient is 4. The two total tangents are 20 and 8.
        const double start = sign > 0. ? 20. : 8., end = 28. - start;
        for (double distance : {0., 1., 2., 2.125, 8.})
        {
            const double target = sign * (std::min(2., distance) * start + std::max(0., distance - 2.) * end);
            const std::array first{target / start};
            int solves = 1;
            auto solution = predictor.refine(*comm, first,
                [&](auto diagonal, auto shift, auto pressure)
                {
                    ++solves;
                    pressure[0] = (target + shift[0]) / (4. + diagonal[0]);
                    return true;
                });
            ASSERT_TRUE(solution.converged);
            EXPECT_EQ(solution.solves, solves);
            EXPECT_EQ(solves, distance <= 2. ? 1 : 2);
            EXPECT_EQ(solves == 1 ? first[0] : solution.pressure[0], sign * distance);
        }
    }
}

TEST_F(LowMachPressurePredictor, ZeroStorageAtShutoffCanReactivateOnTheFirstCorrection)
{
    std::array<GasResponse, 1> gas;
    gas.front().hinge = {4., 0., -1., false};
    const std::array fixed{0.};
    const PressurePredictor predictor{gas, fixed, 1, 1.};
    // Unit face response. The dry first solve has no EOS term. The exact
    // correction satisfies x + 4 (x + 1) = -6 on the forming side.
    const std::array first{-6.};
    auto solution = predictor.refine(*comm, first,
        [](auto diagonal, auto shift, auto pressure)
        {
            pressure[0] = (-6. + shift[0]) / (1. + diagonal[0]);
            return true;
        });
    ASSERT_TRUE(solution.converged);
    ASSERT_EQ(solution.solves, 2);
    EXPECT_EQ(solution.pressure[0], -2.);
}

TEST_F(LowMachPressurePredictor, ContinuingFilmAvoidsRepeatedOuterSwitches)
{
    constexpr double threshold = 131072., active = 1.645e-11, film = 2.831e-15, stock = 1.e-15, dt = 1.e-4;
    constexpr double target = -208. * (stock + film);
    constexpr double root = target / (stock + active);
    const auto source = [=](double p) { return 8.e-11 - p * (p < 0. ? active : film); };
    int replays = 0;
    const auto residual = [&](double p)
    {
        ++replays;
        return stock * p + (source(0.) - source(p)) - target;
    };
    // Both predictors have seen the same on/off pair and the return along the film.
    std::array<GasResponse, 1> gas;
    for (double p : {-4., -2., 6., 3.})
        gas[0].update(threshold + p, source(p), 1., 1., stock, p < 0.);
    const std::array fixed{stock};
    const PressurePredictor predictor{gas, fixed, 1, dt};
    constexpr double initial = 3.;
    const double rhs = -residual(initial) / dt;
    const std::array first{rhs * dt / (stock + gas[0].hinge.slope(0.))};
    EXPECT_NEAR((initial + first[0]) / -208., 1., 2.e-11);
    auto solution = predictor.refine(*comm, first,
        [&](auto diagonal, auto shift, auto pressure)
        {
            pressure[0] = (rhs + shift[0]) / diagonal[0];
            return true;
        });
    ASSERT_TRUE(solution.converged);
    ASSERT_EQ(solution.solves, 2);
    const double final = initial + solution.pressure[0];
    EXPECT_NEAR(final / root, 1., 1.e-10);
    EXPECT_LT(std::abs(residual(final) / target), 1.e-10);

    // Independent single-secant corrector. Film changes exceed stock compression,
    // so the old retention cutoff never activates. Count the common return sample
    // and the final replay, excluding the three shared history observations.
    EXPECT_EQ(replays, 2);
    RecordProperty("hinge_outer_evaluations", replays);
    double p = initial, previous = 6.;
    int evaluations = 0;
    for (; evaluations < 20; ++evaluations)
    {
        const double r = residual(p);
        if (std::abs(r / target) < 1.e-10)
            break;
        const double b = (source(previous) - source(p)) / (p - previous);
        EXPECT_GT(b, stock);
        previous = p;
        p -= r / (stock + b);
    }
    EXPECT_EQ(evaluations, 20);
    RecordProperty("linear_outer_evaluations", evaluations);
    RecordProperty("hinge_inner_solves", solution.solves);
}

TEST_F(LowMachPressurePredictor, DistributedOppositeCrossingsHaveOneCommonRoot)
{
    // Four cells in a line with unit face coefficients. Strict diagonal
    // dominance on every branch makes the manufactured root unique.
    constexpr std::array exact{-3., 4., -5., 6.};
    constexpr size_t n = exact.size();
    std::vector<size_t> index;
    std::vector<GasResponse> gas;
    std::vector<double> fixed, diagonal, first;
    for (size_t i = comm->getRank(); i < n; i += comm->getSize())
    {
        index.push_back(i);
        gas.emplace_back().hinge = {6., 1., i % 2 ? 1. : -1., bool(i % 2)};
        fixed.push_back(2.);
        diagonal.push_back(i % 2 ? 16. : 6.);
    }
    const auto solve = [&](std::span<const double> tangent, std::span<const double> shift, std::span<double> pressure)
    {
        std::array<double, 2 * n> local{}, all{};
        for (size_t j = 0; j < index.size(); ++j)
        {
            local[index[j]] = tangent[j];
            local[n + index[j]] = shift.empty() ? 0. : shift[j];
        }
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_SUM, int(all.size()), local.data(), all.data());
        std::array<double, n> d{}, b{};
        for (size_t i = 0; i < n; ++i)
        {
            const int faces = (i > 0) + (i + 1 < n);
            d[i] = all[i] + faces;
            const double divergence = faces * exact[i] - (i ? exact[i - 1] : 0.) - (i + 1 < n ? exact[i + 1] : 0.);
            // Integrate one Pa on the starting branch and the remainder on the other.
            const double compression = i % 2 ? 16. + 6. * (exact[i] - 1.) : -6. + 16. * (exact[i] + 1.);
            b[i] = divergence + compression + all[n + i];
            if (i)
            {
                d[i] -= 1. / d[i - 1];
                b[i] += b[i - 1] / d[i - 1];
            }
        }
        for (size_t i = n; i-- > 0;)
            b[i] = (b[i] + (i + 1 < n ? b[i + 1] : 0.)) / d[i];
        for (size_t j = 0; j < index.size(); ++j)
            pressure[j] = b[index[j]];
        return true;
    };
    first.resize(index.size());
    solve(diagonal, {}, first);
    const PressurePredictor predictor{gas, fixed, 1, .5};
    auto solution = predictor.refine(*comm, first, solve);
    ASSERT_TRUE(solution.converged);
    ASSERT_GE(solution.solves, 2);
    EXPECT_LE(solution.solves, 4);
    for (size_t j = 0; j < index.size(); ++j)
        EXPECT_NEAR(solution.pressure[j] / exact[index[j]], 1., 1.e-14);
    RecordProperty("inner_solves", solution.solves);
}

TEST_F(LowMachPressurePredictor, FormingPlateauResolvesNeighbouringGrossTransferOnAHeldHeight)
{
    // A forming cell feeds a pressure-sensitive neighbour. Both volume
    // defects are small long before successive gross transfers agree.
    constexpr double specific = 3.5744, fixed = 2.195e-15;
    constexpr double start = 146511.5296975519, target = 146513.1692;
    constexpr double mass = 1.170870039129708e-10, uptake_slope = 8.e-16;
    const SpeciesCatalog catalog({{1, "gas", .025, {}, {SpeciesPhase::Dispersed}}});
    std::array<GasResponse, 1> gas;
    const auto observe = [&](double pressure, double birth, double total)
    {
        GasInventory stock;
        stock.pressure = pressure;
        const double volume = specific * total;
        stock.segments.push_back({total, volume, {{volume, std::numeric_limits<double>::infinity(), 0.}}});
        const std::array transfer{SegmentTransfer{.birth_kg = birth, .film_kg = total - birth}};
        gas.front().sample_segments(std::move(stock), transfer, pressure, fixed, nullptr, catalog, true);
    };
    // Measured approach to the forming plateau. Births then change by
    // rounding units while total uptake continues to fall with pressure.
    observe(146509.2154275278, 2.52306365065105e-12, 1.175887652281355e-10);
    observe(146511.1147922847, 2.473342858097647e-12, 1.171039368536697e-10);
    double p = start, birth = 2.471634735595999e-12;
    // Eliminate the second row of a two-cell chain with a fixed outlet.
    // The neighbouring cell follows three quarters of the pressure change.
    constexpr double link = 8.4e-13, outlet = 2.8e-13;
    constexpr double share = link / (link + outlet), face = link * (1. - share);
    const auto gross = [](double pressure) { return 1070.395 - .431 * (pressure - start); };
    double previous = gross(start), change = 0.;
    for (int sweep = 0; sweep < 6; ++sweep)
    {
        if (sweep >= 2)
            birth = std::nextafter(birth, 1.);
        observe(p, birth, mass - uptake_slope * (p - start));
        const double current = gross(start + share * (p - start));
        change = std::abs(current - previous) / (1.e-8 * std::max(previous, current));
        if (sweep == 1)
            EXPECT_GT(change, 1.);
        previous = current;
        const double residual = (face + fixed + specific * uptake_slope) * (target - p);
        EXPECT_LT(std::abs(residual), 1.225e-11);
        const auto response = gas_response(gas, fixed, 0.);
        ASSERT_TRUE(response.valid);
        p += residual / (face + response.tangent);
    }
    EXPECT_LE(change, 1.);
    EXPECT_NEAR(p / target, 1., 1.e-10);
}

TEST_F(LowMachPressurePredictor, SectionalInventoryPoolAndBirthUseDistinctVolumesOnEmptyRanks)
{
    // The small segment has twice the internal pressure of the large
    // segment. Both have the same p_b v, but only the first receives births.
    const bool owner = comm->getRank() == 0;
    std::vector<GasResponse> gas(owner ? 1 : 0);
    constexpr double smallVolume = .005, largeVolume = .1, p = 1.e5, face = 1.e-7, background = 2.e-7;
    constexpr double iso = 3. * smallVolume / (5. * p) + largeVolume / p;
    constexpr double on = 1.6e-5, mediumFilm = 1.e-9, largeFilm = 2.e-9, onset = -100.;
    std::vector<double> fixed(gas.size(), iso + background);
    const SpeciesCatalog catalog({{1, "gas", .025, {}, {SpeciesPhase::Dispersed}}});
    if (owner)
    {
        GasInventory anchor;
        anchor.pressure = p;
        anchor.segments.resize(3);
        anchor.segments[0] = {.01, smallVolume, {{smallVolume, 2. * p, p}}};
        anchor.segments[2] = {.1, largeVolume, {{largeVolume, p, 0.}}};
        for (double offset : {-300., -200., 0.})
        {
            std::array<SegmentTransfer, 3> transfers{};
            transfers[0].birth_kg = on * std::max(0., onset - offset);
            transfers[0].film_kg_per_pa = -mediumFilm;
            transfers[2].film_kg_per_pa = -largeFilm;
            // The large offset is film, never a nucleation sample.
            transfers[2].film_kg = .001;
            gas.front().sample_segments(anchor, transfers, p + offset, fixed.front(), nullptr, catalog, true);
        }
        EXPECT_NEAR(gas.front().segments[0].births.hinge.switch_delta / onset, 1., 1.e-13);
        EXPECT_EQ(gas.front().segments[2].births.hinge.c_on, 0.);
    }
    const std::vector<PressureInterval> interval(gas.size(), {1., -90000., 90000.});
    const PressurePredictor predictor{gas, fixed, 1, 1., interval, 1.e-12};
    // Independent bisection in radius and Simpson integration of v(p).
    const auto v = [](double x)
    {
        double lo = .25, hi = 2.;
        for (int i = 0; i < 60; ++i)
        {
            const double y = .5 * (lo + hi);
            if (2. * p * y * y * y - p * y < p + x)
                lo = y;
            else
                hi = y;
        }
        return .5 / (hi * hi * hi);
    };
    const auto integral = [&](double x)
    {
        double sum = v(0.) + v(x);
        for (int i = 1; i < 128; ++i)
            sum += (i % 2 ? 4. : 2.) * v(x * i / 128.);
        return sum * x / (3. * 128.);
    };
    const double slope0 = background + iso + .5 * mediumFilm + largeFilm;
    if (owner)
    {
        const auto zero = predictor.evaluate(0, 0.);
        EXPECT_EQ(zero.change, 0.);
        EXPECT_NEAR(zero.tangent / slope0, 1., 1.e-14);
    }
    for (double exact : {1.e-5, 25000., -1200.})
    {
        const double stock = smallVolume * (1. - 2. * v(exact)) + largeVolume * exact / (p + exact);
        const double pool = mediumFilm * integral(exact) + largeFilm * p * std::log1p(exact / p);
        const double birth = exact < onset ? on * (integral(exact) - integral(onset)) : 0.;
        const double rhs =
            exact == 1.e-5 ? (face + slope0) * exact : (face + background) * exact + stock + pool + birth;
        const std::vector<double> first(gas.size(), rhs / (face + slope0));
        const auto solution = predictor.refine(*comm, first,
            [&](auto d, auto shift, auto x)
            {
                if (owner)
                    x[0] = (rhs + shift[0]) / (face + d[0]);
                return true;
            });
        ASSERT_TRUE(solution.converged);
        if (exact == 1.e-5)
            EXPECT_EQ(solution.solves, 1);
        else
        {
            EXPECT_GT(solution.solves, 1);
            EXPECT_LE(solution.solves, 8);
            if (owner)
            {
                EXPECT_NEAR(solution.pressure[0] / exact, 1., 2.e-10);
                EXPECT_NEAR(
                    predictor.evaluate(0, exact).change / (background * exact + stock + pool + birth), 1., 2.e-12);
            }
            RecordProperty(exact < 0. ? "combined_crossing_solves" : "smooth_solves", solution.solves);
        }
    }
}

TEST_F(LowMachPressurePredictor, DampedDryTrialCanCrossTheHingeOnTheNextSolve)
{
    const bool owner = comm->getRank() == 0;
    std::vector<GasResponse> gas(owner ? 1 : 0);
    if (owner)
        gas[0].hinge = {4., 0., -1.2, false};
    const std::vector<double> fixed(gas.size(), 0.), rhs(gas.size(), -4.);
    const std::vector<PressureInterval> interval(gas.size(), {1., -2., 100.});
    const PressurePredictor predictor{gas, fixed, 1, 1., interval, 1.e-12, rhs};
    const auto result = predictor.refine(*comm, rhs,
        [&](auto diagonal, auto shift, auto pressure)
        {
            if (owner)
                pressure[0] = (rhs[0] + shift[0]) / (1. + diagonal[0]);
            return true;
        });
    ASSERT_TRUE(result.converged);
    // The analytic interval limit reaches the forming side on the
    // first trial, without the extra solve required by halving.
    EXPECT_EQ(result.solves, 2);
    if (owner)
        EXPECT_NEAR(result.pressure[0] / -1.76, 1., 1.e-14);
}

TEST_F(LowMachPressurePredictor, NarrowIntervalAndAdjacentKinkResolveOnEmptyRanks)
{
    // Eliminate the cap row of a two-cell chain with equal volume
    // weights. Its remaining equation is face*x + Q(x) = load.
    const bool owner = comm->getRank() == 0;
    const auto verify = [&](double face, double slope, double threshold, double exact, double load)
    {
        std::vector<GasResponse> gas(owner ? 1 : 0);
        if (owner)
            gas[0].hinge = {slope, 0., threshold, false};
        const std::vector<double> fixed(gas.size(), 0.), rhs(gas.size(), load), first(gas.size(), load / face);
        const std::vector<PressureInterval> interval(gas.size(), {1., -4., 4.});
        const PressurePredictor predictor{gas, fixed, 1, 1., interval, 1.e-12, rhs};
        const auto result = predictor.refine(*comm, first,
            [&](auto diagonal, auto shift, auto pressure)
            {
                if (owner)
                    pressure[0] = (load + shift[0]) / (face + diagonal[0]);
                return true;
            });
        ASSERT_TRUE(result.converged);
        EXPECT_LE(result.solves, 2);
        if (owner)
        {
            const double x = result.solves == 1 ? first[0] : result.pressure.at(0);
            EXPECT_NEAR(x / exact, 1., 1.e-14);
            EXPECT_NEAR(face * x + slope * std::min(x - threshold, 0.), load, 1.e-14);
        }
    };
    // Even after 24 halvings the unconstrained trial is outside.
    verify(0x1p-32, 1., -.5, -1., -.5 - 0x1p-32);
    // The two affine roots round to opposite sides of the same kink.
    verify(3., .1, -2.7, -2.7, 3. * -2.7);
}

TEST_F(LowMachPressurePredictor, FeasibleFirstSolveNearThePressurePoleMustReduceTheResidual)
{
    const bool owner = comm->getRank() == 0;
    constexpr double bulk = 1024., face = 0x1p-32;
    constexpr double load = -1023. * (face + 1. / bulk);
    std::vector<GasResponse> gas(owner ? 1 : 0);
    if (owner)
    {
        gas[0].inventory.pressure = bulk;
        gas[0].inventory.segments.push_back({1., 1., {{1., bulk, 0.}}});
        gas[0].isothermal = 1. / bulk;
    }
    const std::vector<double> fixed(gas.size(), 1. / bulk), rhs(gas.size(), load), first(gas.size(), -1023.);
    const std::vector<PressureInterval> interval(gas.size(), {1., -1023.5, bulk});
    const PressurePredictor predictor{gas, fixed, 1, 1., interval, 1.e-12, rhs};
    const auto result = predictor.refine(*comm, first,
        [&](auto diagonal, auto shift, auto pressure)
        {
            if (owner)
                pressure[0] = (load + shift[0]) / (face + diagonal[0]);
            return true;
        });
    ASSERT_TRUE(result.converged);
    EXPECT_LE(result.solves, 5);
    if (owner)
    {
        const auto residual = [](double x) { return face * x + x / (bulk + x) - load; };
        EXPECT_GT(std::abs(residual(first[0])), 1000. * std::abs(residual(0.)));
        EXPECT_NEAR(residual(result.pressure.at(0)), 0., 1.e-12);
    }
}

TEST_F(LowMachPressurePredictor, OutOfDomainTrialBacktracksAndImpossibleRootKeepsFirstSolution)
{
    const bool owner = comm->getRank() == 0;
    std::vector<GasResponse> gas(owner ? 1 : 0);
    if (owner)
    {
        gas[0].inventory.pressure = 100.;
        gas[0].inventory.segments.push_back({1., 1., {{1., 100., 0.}}});
        gas[0].isothermal = .01;
    }
    std::vector<double> fixed(gas.size(), .01);
    std::vector<PressureInterval> interval(gas.size(), {1., -90., 100.});
    for (double rhs : {-3., -20.})
    {
        const std::vector<double> target(gas.size(), rhs);
        const PressurePredictor predictor{gas, fixed, 1, 1., interval, 1.e-12, target};
        const std::vector<double> first(gas.size(), rhs * 100.);
        const auto result = predictor.refine(*comm, first,
            [&](auto d, auto shift, auto x)
            {
                if (owner)
                    x[0] = (rhs + shift[0]) / d[0];
                return true;
            });
        EXPECT_EQ(result.converged, rhs == -3.);
        EXPECT_LE(result.attempted, 8);
        if (rhs == -3. && owner && result.converged)
            EXPECT_NEAR(result.pressure[0] / -75., 1., 1.e-13);
        if (rhs == -20.)
        {
            EXPECT_EQ(result.solves, 1);
            EXPECT_TRUE(result.pressure.empty());
        }
    }
}

TEST_F(LowMachPressurePredictor, EmptyRanksFollowCrossingsFailuresAndBoundedFallback)
{
    const bool owner = comm->getRank() == 0;
    std::vector<GasResponse> gas(owner ? 1 : 0);
    if (owner)
        gas.front().hinge = {4., 1., 1., true};
    const std::vector<double> fixed(gas.size(), 1.), first(gas.size(), 2.);
    const PressurePredictor predictor{gas, fixed, 1, 1.};
    for (int mode : {0, 1, 2, 3})
    {
        int calls = 0;
        const auto solution = predictor.refine(*comm, first,
            [&](auto, auto, auto pressure)
            {
                ++calls;
                if (owner)
                    pressure[0] = mode == 0   ? 3.5
                                  : mode == 1 ? std::numeric_limits<double>::infinity()
                                  : calls % 2 ? 0.
                                              : 2.;
                return mode != 2 || !owner;
            });
        EXPECT_EQ(solution.converged, mode == 0);
        EXPECT_EQ(calls, mode == 3 ? 7 : 1);
        EXPECT_EQ(solution.attempted, calls + 1);
        EXPECT_EQ(solution.solves, solution.converged ? calls + 1 : 1);
        if (!solution.converged)
            EXPECT_TRUE(solution.pressure.empty());
        if (owner)
            EXPECT_EQ(first.front(), 2.);
    }
}
} // namespace
} // namespace SimpleFluid::Reacting::vented_detail
