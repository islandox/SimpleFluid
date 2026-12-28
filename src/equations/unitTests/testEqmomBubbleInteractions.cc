/** @file testEqmomBubbleInteractions.cc
 * @brief Direct physical rate and support certificates for EQMOM bubble interactions.
 */

#include "equations/EqmomBubbleInteractions.hh"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace
{
constexpr double pi = std::numbers::pi;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double relative_tolerance = 512. * std::numeric_limits<double>::epsilon();
constexpr double gas_density = 1.4;
constexpr double small_diameter = .25e-3;
constexpr double large_diameter = .7e-3;

constexpr double bubble_mass(double diameter)
{
    return (pi / 6.) * gas_density * diameter * diameter * diameter;
}

void expect_relative(double actual, double expected)
{
    EXPECT_NEAR(actual / expected, 1., relative_tolerance);
}

void expect_mechanism(const EqmomCollisionMechanism& actual, const EqmomCollisionMechanism& expected)
{
    expect_relative(actual.frequency_m3_per_s, expected.frequency_m3_per_s);
    expect_relative(actual.force_N, expected.force_N);
    expect_relative(actual.contact_s, expected.contact_s);
    expect_relative(actual.drainage_s, expected.drainage_s);
    if (expected.efficiency == 0.)
        EXPECT_EQ(actual.efficiency, 0.);
    else
        expect_relative(actual.efficiency, expected.efficiency);
}

EqmomBubbleProperties bubble_properties()
{
    return {.rho_l = 1546.,
        .mu_l = .00244,
        .sigma = .07,
        .gravity_m_per_s2 = 9.81,
        .shear_per_s = 80.,
        .dissipation_m2_per_s3 = 1.e-6,
        .diameter_m = [](double mass) { return std::cbrt(mass / ((pi / 6.) * gas_density)); },
        .rise_speed_m_per_s = [](double diameter) { return 10. * diameter / (1. + 100. * diameter); },
        .maximum_rise_speed_m_per_s = .1,
        .maximum_diameter_m = {}};
}

struct DispersedPhase
{
    enum class Role
    {
        DispersedGas
    } role = Role::DispersedGas;
    std::string identity = "bubbles";
};

EqmomPopulationSchema family(const std::vector<double>& cuts, std::uint32_t tail_primary_nodes = 1)
{
    const auto catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{7, "A", .028, {{"A", 1}}, {SpeciesPhase::Dissolved, SpeciesPhase::Dispersed}}});
    std::vector<EqmomSegmentSpec> segments;
    for (std::size_t i = 1; i < cuts.size(); ++i)
    {
        const bool finite = std::isfinite(cuts[i]);
        const auto kernel = finite ? EqmomKernelKind::Beta : EqmomKernelKind::ShiftedGamma;
        segments.push_back(
            {cuts[i - 1], cuts[i], kernel, finite ? 1u : tail_primary_nodes, 4, static_cast<std::uint32_t>(17 * i)});
    }
    return {catalog, catalog->fingerprint(), "bubbles", DispersedPhase{}, bubble_mass(1.e-4), {{7, 1.}},
        std::move(segments),
        cuts.front() == 0. ? EqmomLowerBoundaryPolicy::OpenZero : EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum,
        std::isfinite(cuts.back()) ? EqmomUpperBoundaryPolicy::FiniteOutletRequired
                                   : EqmomUpperBoundaryPolicy::Unbounded};
}

TEST(EqmomBubbleInteractionsTest, BuoyancyShearAndViscousTurbulenceMatchIndependentRates)
{
    const auto properties = bubble_properties();
    const auto actual =
        evaluate_eqmom_coalescence(properties, bubble_mass(small_diameter), bubble_mass(large_diameter));

    // SI benchmarks from direct substitution at 0.25 and 0.70 mm with u(d) = 10d/(1 + 100d).
    expect_relative(actual.equivalent_radius_m, .00018421052631578945);
    expect_relative(actual.initial_thickness_m, 1.8421052631578947e-5);
    expect_relative(actual.rupture_thickness_m, 1.611927526427901e-8);
    expect_mechanism(actual.buoyancy,
        {2.9083184783203887e-9, 3.6149733259814552e-8, .044896198830409365, .21630795990387913, .008083283625681675});
    expect_mechanism(actual.shear,
        {1.1431666666666665e-8, 1.2485611667474646e-7, .0125, .50661399824904874, 2.5028042768555085e-18});
    ASSERT_TRUE(actual.viscous_turbulence);
    expect_mechanism(actual.turbulence,
        {1.1055939717108009e-10, 1.2423091038971965e-9, 1.2562907681657638, 2.216281051228683, .17133294455866382});
    expect_relative(actual.kernel_m3_per_s, 4.2451230200026637e-11);
}

TEST(EqmomBubbleInteractionsTest, InertialTurbulenceAndDrainageCutoffMatchIndependentRates)
{
    auto properties = bubble_properties();
    properties.dissipation_m2_per_s3 = .001;
    const auto inertial =
        evaluate_eqmom_coalescence(properties, bubble_mass(small_diameter), bubble_mass(large_diameter));
    ASSERT_FALSE(inertial.viscous_turbulence);
    expect_mechanism(inertial.turbulence,
        {2.7471809610995271e-9, 8.4700220665458956e-9, .018169848208442078, .3572326970314107, 2.8936650427388126e-9});
    expect_relative(inertial.kernel_m3_per_s, 2.3508771083496186e-11);

    properties.dissipation_m2_per_s3 = .1;
    const auto drained =
        evaluate_eqmom_coalescence(properties, bubble_mass(small_diameter), bubble_mass(large_diameter));
    ASSERT_FALSE(drained.viscous_turbulence);
    expect_mechanism(drained.turbulence,
        {1.2751284472953185e-8, 1.8248109365502029e-7, .0039145751292881288, .72332812580992578, 0.});
    EXPECT_GT(drained.turbulence.drainage_s / drained.turbulence.contact_s, 50.);
    expect_relative(drained.kernel_m3_per_s, 2.3508763134074673e-11);
}

TEST(EqmomBubbleInteractionsTest, ZeroDissipationAndEqualRiseSpeedDisableTheirMechanisms)
{
    auto properties = bubble_properties();
    properties.dissipation_m2_per_s3 = 0.;
    const auto no_turbulence =
        evaluate_eqmom_coalescence(properties, bubble_mass(small_diameter), bubble_mass(large_diameter));
    EXPECT_EQ(no_turbulence.turbulence.frequency_m3_per_s, 0.);
    EXPECT_EQ(no_turbulence.turbulence.efficiency, 0.);
    expect_relative(no_turbulence.kernel_m3_per_s, 2.3508763134074673e-11);

    const auto equal_rise =
        evaluate_eqmom_coalescence(properties, bubble_mass(large_diameter), bubble_mass(large_diameter));
    EXPECT_EQ(equal_rise.buoyancy.frequency_m3_per_s, 0.);
    EXPECT_EQ(equal_rise.buoyancy.efficiency, 0.);
    EXPECT_GT(equal_rise.shear.frequency_m3_per_s, 0.);
}

TEST(EqmomBubbleInteractionsTest, InitialFilmAtOrBelowRuptureThicknessCoalescesWithUnitEfficiency)
{
    auto properties = bubble_properties();
    // Evaluate a capped initial film just below rupture thickness, then well below it.
    properties.diameter_m = [](double mass) { return mass; };
    properties.rise_speed_m_per_s = [](double diameter) { return .125 * diameter / (1. + diameter); };
    properties.maximum_rise_speed_m_per_s = 1.;
    const double x = .0078125;
    const double y = .015625;
    constexpr double max_initial_film = 1.e-4;
    const double radius = x * y / (x + y);
    const double critical_hamaker = 8. * pi * properties.sigma * std::pow(max_initial_film, 3) / radius;
    for (double multiple : {1. + 64. * std::numeric_limits<double>::epsilon(), 2.})
    {
        const auto actual = evaluate_eqmom_coalescence(properties, x, y, {.hamaker_J = multiple * critical_hamaker});
        EXPECT_EQ(actual.initial_thickness_m, max_initial_film);
        ASSERT_GE(actual.rupture_thickness_m, actual.initial_thickness_m);
        for (const auto* mechanism : {&actual.buoyancy, &actual.shear, &actual.turbulence})
        {
            EXPECT_GT(mechanism->frequency_m3_per_s, 0.);
            EXPECT_EQ(mechanism->drainage_s, 0.);
            EXPECT_EQ(mechanism->efficiency, 1.);
        }
        expect_relative(actual.kernel_m3_per_s, actual.buoyancy.frequency_m3_per_s + actual.shear.frequency_m3_per_s +
                                                    actual.turbulence.frequency_m3_per_s);
    }
}

TEST(EqmomBubbleInteractionsTest, CoalescenceKernelIsExactlySymmetricAndBoundedAcrossMicronToMillimeterSizes)
{
    const auto properties = bubble_properties();
    const auto schema = family({bubble_mass(1.e-6), bubble_mass(1.e-4), bubble_mass(3.e-3)});
    const auto law = make_eqmom_coalescence_law(schema, std::array{1., 3.}, properties);
    ASSERT_TRUE(law.kernel);
    ASSERT_TRUE(std::isfinite(law.support_bound));
    // Sum of the three unsuppressed maxima at d1 = d2 = 3 mm and delta u = 0.1 m/s.
    constexpr double upper = 5.727963806441999e-6;
    EXPECT_GE(law.support_bound, upper);
    expect_relative(law.support_bound, upper);

    for (int i = 0; i <= 24; ++i)
    {
        const double x = bubble_mass(1.e-6 * std::pow(3000., i / 24.));
        for (int j = 0; j <= 24; ++j)
        {
            SCOPED_TRACE(::testing::Message() << "mass grid indices " << i << ", " << j);
            const double y = bubble_mass(1.e-6 * std::pow(3000., j / 24.));
            const double forward = law.kernel(x, y);
            EXPECT_GE(forward, 0.);
            EXPECT_LE(forward, law.support_bound);
            EXPECT_EQ(std::bit_cast<std::uint64_t>(forward), std::bit_cast<std::uint64_t>(law.kernel(y, x)));
        }
    }
}

TEST(EqmomBubbleInteractionsTest, PairCertificatesUseBothDiameterBoundsAndTheGlobalSpeedBound)
{
    constexpr std::array upper_diameters{1.e-5, 2.e-4, 3.e-3};
    const auto schema = family({bubble_mass(1.e-6), bubble_mass(upper_diameters[0]), bubble_mass(upper_diameters[1]),
        bubble_mass(upper_diameters[2])});
    auto properties = bubble_properties();
    properties.rise_speed_m_per_s = [](double diameter)
    {
        const double phase = std::sin(5.e4 * diameter);
        return .1 * phase * phase;
    };
    const auto law = make_eqmom_coalescence_law(schema, std::array{1., 0., 0.}, properties);
    ASSERT_TRUE(law.segment_pair_bound);
    ASSERT_TRUE(law.mass_pair_bound);

    const double dissipation = properties.dissipation_m2_per_s3;
    for (std::size_t i = 0; i < upper_diameters.size(); ++i)
        for (std::size_t j = i; j < upper_diameters.size(); ++j)
        {
            SCOPED_TRACE(::testing::Message() << "segment pair " << i << ", " << j);
            const double a = upper_diameters[i], b = upper_diameters[j];
            const double area = pi * std::pow((a + b) / 2., 2);
            const double cube = std::pow(a + b, 3);
            const double viscous = .162 * cube * std::sqrt(dissipation * properties.rho_l / properties.mu_l);
            const double inertial =
                .356 * area * std::cbrt(dissipation) * std::sqrt(std::pow(a, 2. / 3.) + std::pow(b, 2. / 3.));
            const double expected = area * properties.maximum_rise_speed_m_per_s + cube * properties.shear_per_s / 6. +
                                    std::min(viscous, inertial);
            const auto bound = law.segment_pair_bound(schema, i, j);
            ASSERT_TRUE(bound);
            EXPECT_EQ(bound, law.segment_pair_bound(schema, j, i));
            EXPECT_EQ(*bound, law.mass_pair_bound(bubble_mass(a), bubble_mass(b)));
            EXPECT_GE(*bound, expected);
            expect_relative(*bound, expected);
            for (int k = 0; k < 8; ++k)
                for (int l = 0; l < 8; ++l)
                {
                    const auto& left = schema.segments()[i];
                    const auto& right = schema.segments()[j];
                    const double x = std::lerp(left.lower_mass_kg, left.upper_mass_kg, k / 8.);
                    const double y = std::lerp(right.lower_mass_kg, right.upper_mass_kg, l / 8.);
                    EXPECT_LE(law.kernel(x, y), *bound);
                }
        }
}

TEST(EqmomBubbleInteractionsTest, CertifiedRiseCeilingTightensDifferentialRiseWithoutAssumingMonotoneSlip)
{
    const auto schema = family({bubble_mass(1.e-6), bubble_mass(2.e-6), bubble_mass(10.e-6), bubble_mass(50.e-6)});
    auto p = bubble_properties();
    p.shear_per_s = 0.;
    p.dissipation_m2_per_s3 = 0.;
    p.rise_speed_m_per_s = [](double d) { return 1.e5 * d * d * std::abs(std::sin(1.e6 * d)); };
    p.rise_speed_ceiling_m_per_s = [](double d) { return 1.e5 * d * d; };
    const auto law = make_eqmom_coalescence_law(schema, std::array{1., 0., 1.e-51}, p);
    const auto cross = law.segment_pair_bound(schema, 0, 2).value();
    expect_relative(cross, pi / 4. * 52.e-6 * 52.e-6 * (1.e5 * 50.e-6 * 50.e-6));
    EXPECT_LT(cross, law.support_bound);
    EXPECT_LE(law.kernel(bubble_mass(1.5e-6), bubble_mass(37.e-6)), cross);
    p.rise_speed_ceiling_m_per_s = [](double) { return -1.; };
    EXPECT_THROW((void) make_eqmom_coalescence_law(schema, std::array{1., 0., 1.e-51}, p), std::invalid_argument);
    p.rise_speed_ceiling_m_per_s = [](double) { return 0.; };
    const auto invalid = make_eqmom_coalescence_law(schema, std::array{1., 0., 1.e-51}, p);
    EXPECT_THROW((void) invalid.kernel(bubble_mass(1.5e-6), bubble_mass(37.e-6)), std::invalid_argument);
}

TEST(EqmomBubbleInteractionsTest, DisabledModelsLeaveTheEventLawsEmpty)
{
    const auto schema = family({bubble_mass(1.e-6), bubble_mass(1.e-3)});
    const auto properties = bubble_properties();
    const auto coalescence =
        make_eqmom_coalescence_law(schema, std::array{1.}, properties, {.model = EqmomCoalescenceModel::None});
    EXPECT_FALSE(coalescence.kernel);
    EXPECT_EQ(coalescence.support_bound, 0.);
    EXPECT_FALSE(coalescence.segment_pair_bound);
    EXPECT_FALSE(coalescence.mass_pair_bound);
    EXPECT_FALSE(make_eqmom_breakup_law(schema, properties));
}

TEST(EqmomBubbleInteractionsTest, BreakupStartsOnlyAboveTheCapillaryAndWeberThresholds)
{
    auto properties = bubble_properties();
    properties.rho_l = 96.;
    properties.mu_l = .5;
    properties.sigma = .25;
    properties.maximum_rise_speed_m_per_s = 1.;
    properties.diameter_m = [](double) { return .125; };
    const auto schema = family({0., 1.});
    const auto tag = schema.segments().front().law_regime_tag;

    struct Conditions
    {
        double shear, rise_speed, frequency;
    };
    // Ca = shear / 8 and We = 48 u². The respective critical values are 0.5 and 12.
    for (const auto [shear, speed, expected] : std::array{Conditions{2., .25, 0.}, Conditions{4., .5, 0.},
             Conditions{8., .5, 2.}, Conditions{4., 1., 4.5}, Conditions{8., 1., 6.5}})
    {
        SCOPED_TRACE(::testing::Message() << "shear " << shear << ", rise speed " << speed);
        properties.shear_per_s = shear;
        properties.rise_speed_m_per_s = [speed](double) { return speed; };
        const auto law = make_eqmom_breakup_law(schema, properties, {.model = EqmomBreakupModel::CapillaryWeber});
        ASSERT_TRUE(law);
        const double frequency = law->frequency(.25, tag);
        if (expected == 0.)
            EXPECT_EQ(frequency, 0.);
        else
            expect_relative(frequency, expected);
    }
}

TEST(EqmomBubbleInteractionsTest, MicrometerBubblesWithZeroGravityHaveNoBreakupUnderSubcriticalShear)
{
    auto properties = bubble_properties();
    properties.gravity_m_per_s2 = 0.;
    properties.rise_speed_m_per_s = [](double) { return 0.; };
    properties.maximum_rise_speed_m_per_s = 0.;
    const auto schema = family({0., bubble_mass(5.e-6)});
    const auto law = make_eqmom_breakup_law(schema, properties, {.model = EqmomBreakupModel::CapillaryWeber});
    ASSERT_TRUE(law);
    EXPECT_EQ(law->frequency(bubble_mass(1.e-6), schema.segments().front().law_regime_tag), 0.);
    ASSERT_EQ(law->support_bounds.size(), 1u);
    EXPECT_EQ(law->support_bounds.front(), 0.);
}

TEST(EqmomBubbleInteractionsTest, RisingMicrobubblesRemainSubcriticalThroughReynoldsOneHundred)
{
    auto p = bubble_properties();
    const double speed = 100. * p.mu_l / (p.rho_l * 1.e-4);
    p.rise_speed_m_per_s = [speed](double) { return speed; };
    p.maximum_rise_speed_m_per_s = speed;
    const auto schema = family({0., bubble_mass(1.e-4)});
    const auto law = make_eqmom_breakup_law(schema, p, {.model = EqmomBreakupModel::CapillaryWeber});
    ASSERT_TRUE(law);
    for (double d : {1.e-6, 1.e-5, 5.e-5, 1.e-4})
    {
        EXPECT_LT(p.rho_l * speed * speed * d / p.sigma, 12.);
        EXPECT_EQ(law->frequency(bubble_mass(d), 17), 0.);
    }
    EXPECT_EQ(law->support_bounds.front(), 0.);
}

TEST(EqmomBubbleInteractionsTest, SmoothBetaBreakupRecoversAnalyticDaughterSecondMoment)
{
    const auto schema = family({0., inf});
    auto p = bubble_properties();
    p.shear_per_s = 1.e5;
    p.rise_speed_m_per_s = [](double) { return 0.; };
    p.maximum_rise_speed_m_per_s = 0.;
    const double kg = bubble_mass(1.e-3), moles = kg / .028;
    CellSpeciesState stocks(schema.catalog());
    stocks.dispersedPopulations = {{schema.population(), {moles}}};
    const EqmomPopulationState input{1., eqmom_initialize_monodisperse(schema, 1., std::array{moles})};
    EqmomEventBatch batch;
    batch.family_fingerprint = schema.fingerprint();
    batch.duration_s = 1.e-6;
    batch.breakup = make_eqmom_breakup_law(
        schema, p, {.model = EqmomBreakupModel::CapillaryWeber, .daughters = EqmomBreakupDaughterMode::SmoothBeta});
    const auto result = advance_eqmom_population(schema, stocks, input, batch);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    const double ca = p.mu_l * p.shear_per_s * 1.e-3 / (2. * p.sigma);
    const double fraction = batch.duration_s * p.shear_per_s * std::pow(1. - .5 / ca, 2);
    const auto& step = *result.replay.front();
    expect_relative(step.breakup_count, fraction);
    expect_relative(result.endpoint->population.number, 1. + fraction);
    EXPECT_EQ(result.endpoint->species.dispersedPopulations.front().amounts[0], moles);
    // E[eta²+(1-eta)²] = 3/5 for the Beta(2,2) distribution.
    expect_relative(step.successor_moments.moments[2], step.predecessor_moments.moments[2] * (1. - .4 * fraction));
}

TEST(EqmomBubbleInteractionsTest, BreakupSupportBoundsFollowSegmentOrderAndCertifyPositiveRates)
{
    const auto schema = family({bubble_mass(1.e-6), bubble_mass(1.e-5), bubble_mass(2.e-4), bubble_mass(3.e-3)});
    auto properties = bubble_properties();
    properties.shear_per_s = 2.e5;
    properties.rise_speed_m_per_s = [](double diameter) { return 1000. * diameter / (1. + 250. * diameter); };
    properties.maximum_rise_speed_m_per_s = 4.;
    const auto law = make_eqmom_breakup_law(schema, properties, {.model = EqmomBreakupModel::CapillaryWeber});
    ASSERT_TRUE(law);
    ASSERT_EQ(law->support_bounds.size(), schema.segments().size());

    for (std::size_t i = 0; i < schema.segments().size(); ++i)
    {
        SCOPED_TRACE(i);
        const auto& segment = schema.segments()[i];
        EXPECT_TRUE(std::isfinite(law->support_bounds[i]));
        for (int j = 0; j < 32; ++j)
        {
            const double mass = std::lerp(segment.lower_mass_kg, segment.upper_mass_kg, j / 32.);
            const double frequency = law->frequency(mass, segment.law_regime_tag);
            EXPECT_GE(frequency, 0.);
            EXPECT_LE(frequency, law->support_bounds[i]);
        }
    }
    EXPECT_EQ(law->support_bounds[0], 0.);
    EXPECT_GT(law->frequency(bubble_mass(1.9e-4), schema.segments()[1].law_regime_tag), 0.);
    EXPECT_GT(law->frequency(bubble_mass(2.9e-3), schema.segments()[2].law_regime_tag), 0.);
}

TEST(EqmomBubbleInteractionsTest, SymmetricAndSmoothDaughterLawsHaveUnitProbabilityAndEqualMeanMass)
{
    const auto schema = family({0., bubble_mass(1.e-3)});
    const double parent = bubble_mass(.5e-3);
    const auto tag = schema.segments().front().law_regime_tag;
    const auto properties = bubble_properties();
    const auto symmetric = make_eqmom_breakup_law(schema, properties, {.model = EqmomBreakupModel::CapillaryWeber});
    ASSERT_TRUE(symmetric);
    EXPECT_FALSE(symmetric->daughter_density);
    ASSERT_EQ(symmetric->daughters.size(), 1u);
    EXPECT_EQ(symmetric->daughters.front().fraction, .5);
    EXPECT_EQ(symmetric->daughters.front().probability, 1.);

    const auto smooth = make_eqmom_breakup_law(schema, properties,
        {.model = EqmomBreakupModel::CapillaryWeber,
            .daughters = EqmomBreakupDaughterMode::SmoothBeta,
            .beta_shape = 3.});
    ASSERT_TRUE(smooth);
    ASSERT_TRUE(smooth->daughter_density);
    EXPECT_TRUE(smooth->daughters.empty());
    const auto density = [&](double fraction) { return smooth->daughter_density(fraction, parent, tag); };
    EXPECT_EQ(density(0.), 0.);
    EXPECT_EQ(density(1.), 0.);
    for (double fraction : {.125, .25, .5})
    {
        expect_relative(density(fraction), density(1. - fraction));
        expect_relative(density(fraction), 30. * std::pow(fraction * (1. - fraction), 2));
    }

    // A three-point Gauss rule integrates Beta(3,3) and its first moment exactly.
    const double displacement = std::sqrt(3. / 5.) / 2.;
    const double minus = density(.5 - displacement), middle = density(.5), plus = density(.5 + displacement);
    const double probability = (5. / 18.) * (minus + plus) + (4. / 9.) * middle;
    const double first_moment =
        (5. / 18.) * ((.5 - displacement) * minus + (.5 + displacement) * plus) + (2. / 9.) * middle;
    expect_relative(probability, 1.);
    expect_relative(first_moment, .5);
}

TEST(EqmomBubbleInteractionsTest, LawsOwnTheirPhysicalPropertySnapshots)
{
    const auto schema = family({0., bubble_mass(3.e-3)});
    const auto tag = schema.segments().front().law_regime_tag;
    auto properties = bubble_properties();
    properties.shear_per_s = 2.e5;
    const double x = bubble_mass(2.e-3), y = bubble_mass(2.8e-3);
    const auto coalescence = make_eqmom_coalescence_law(schema, std::array{1.}, properties);
    const auto breakup = make_eqmom_breakup_law(schema, properties, {.model = EqmomBreakupModel::CapillaryWeber});
    ASSERT_TRUE(coalescence.kernel);
    ASSERT_TRUE(coalescence.mass_pair_bound);
    ASSERT_TRUE(breakup);
    const double coalescence_rate = coalescence.kernel(x, y), breakup_rate = breakup->frequency(x, tag);
    const double pair_bound = coalescence.mass_pair_bound(x, y);
    ASSERT_GT(coalescence_rate, 0.);
    ASSERT_GT(breakup_rate, 0.);

    properties = bubble_properties();
    properties.diameter_m = [](double) -> double { throw std::runtime_error("Borrowed diameter map"); };
    EXPECT_EQ(coalescence.kernel(x, y), coalescence_rate);
    EXPECT_EQ(coalescence.mass_pair_bound(x, y), pair_bound);
    EXPECT_EQ(breakup->frequency(x, tag), breakup_rate);
}

TEST(EqmomBubbleInteractionsTest, OccupiedUnboundedTailRequiresGlobalDiameterCertificateForCoalescence)
{
    auto properties = bubble_properties();
    const double cut = bubble_mass(1.e-3);
    const auto schema = family({0., cut, inf});
    const auto vacant = make_eqmom_coalescence_law(schema, std::array{1., 0.}, properties);
    EXPECT_TRUE(vacant.kernel);
    EXPECT_GT(vacant.support_bound, 0.);
    ASSERT_TRUE(vacant.occupied_bound);
    EXPECT_EQ(vacant.occupied_bound(schema, 0), vacant.support_bound);
    EXPECT_FALSE(vacant.occupied_bound(schema, 1));
    ASSERT_TRUE(vacant.segment_pair_bound);
    EXPECT_EQ(vacant.segment_pair_bound(schema, 0, 0), vacant.support_bound);
    EXPECT_FALSE(vacant.segment_pair_bound(schema, 0, 1));
    EXPECT_FALSE(vacant.segment_pair_bound(schema, 1, 0));
    EXPECT_FALSE(vacant.segment_pair_bound(schema, 1, 1));
    EXPECT_THROW((void) make_eqmom_coalescence_law(schema, std::array{1., 1.}, properties), std::invalid_argument);
    EXPECT_THROW((void) make_eqmom_coalescence_law(schema, std::array{1., 1e-51}, properties), std::invalid_argument);

    const auto breakup = make_eqmom_breakup_law(schema, properties, {.model = EqmomBreakupModel::CapillaryWeber});
    ASSERT_TRUE(breakup);
    ASSERT_EQ(breakup->support_bounds.size(), 2u);
    const double frequency = breakup->frequency(1.e100, schema.segments().back().law_regime_tag);
    EXPECT_GT(frequency, 0.);
    EXPECT_LE(frequency, breakup->support_bounds.back());

    constexpr double upper_diameter = 3.e-3;
    properties.diameter_m = [cut](double mass) { return upper_diameter / (1. + cut / mass); };
    properties.maximum_diameter_m = upper_diameter;
    const auto occupied = make_eqmom_coalescence_law(schema, std::array{1., 1.}, properties);
    ASSERT_TRUE(occupied.kernel);
    EXPECT_GT(occupied.support_bound, vacant.support_bound);
    ASSERT_TRUE(occupied.segment_pair_bound);
    const auto finite_pair = occupied.segment_pair_bound(schema, 0, 0);
    const auto mixed_pair = occupied.segment_pair_bound(schema, 0, 1);
    const auto tail_pair = occupied.segment_pair_bound(schema, 1, 1);
    ASSERT_TRUE(finite_pair && mixed_pair && tail_pair);
    EXPECT_LT(*finite_pair, *mixed_pair);
    EXPECT_LT(*mixed_pair, *tail_pair);
    EXPECT_EQ(mixed_pair, occupied.segment_pair_bound(schema, 1, 0));
    for (double mass : {cut, 1024. * cut, 1.e100})
    {
        const double kernel = occupied.kernel(.1 * cut, mass);
        EXPECT_GE(kernel, 0.);
        EXPECT_LE(kernel, *mixed_pair);
    }
}

TEST(EqmomBubbleInteractionsTest, SecondaryCoalescenceAndBreakupCertifyUncappedShiftedGamma2Points)
{
    const double cut = bubble_mass(1.e-3);
    const auto schema = family({0., cut, inf}, 2);
    auto properties = bubble_properties();
    properties.shear_per_s = 2.e5;
    try
    {
        (void) make_eqmom_coalescence_law(schema, std::array{1., 1.}, properties);
        FAIL() << "Continuous coalescence accepted an uncapped occupied tail.";
    }
    catch (const std::invalid_argument& error)
    {
        EXPECT_STREQ(error.what(), "Occupied unbounded EQMOM coalescence requires a global diameter bound.");
    }
    constexpr EqmomCoalescenceOptions options{.hamaker_J = 1.e-7, .measure = EqmomCollisionMeasure::Secondary};
    const auto law = make_eqmom_coalescence_law(schema, std::array{1., 1.}, properties, options);
    const auto bounded = make_eqmom_coalescence_law(schema, std::array{1., 0.}, properties, options);
    const auto tail = make_eqmom_coalescence_law(schema, std::array{0., 1.}, properties, options);
    ASSERT_TRUE(law.kernel);
    ASSERT_TRUE(law.occupied_bound);
    ASSERT_TRUE(law.segment_pair_bound);
    ASSERT_TRUE(law.mass_pair_bound);
    EXPECT_GT(law.support_bound, 0.);
    EXPECT_EQ(law.support_bound, bounded.support_bound);
    EXPECT_EQ(tail.support_bound, 0.);
    EXPECT_EQ(law.occupied_bound(schema, 0), law.support_bound);
    EXPECT_EQ(law.segment_pair_bound(schema, 0, 0), law.support_bound);
    EXPECT_FALSE(law.occupied_bound(schema, 1));
    EXPECT_FALSE(law.segment_pair_bound(schema, 0, 1));
    EXPECT_FALSE(law.segment_pair_bound(schema, 1, 0));
    EXPECT_FALSE(law.segment_pair_bound(schema, 1, 1));

    for (const double invalid : {0., -cut, inf, std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW((void) law.mass_pair_bound(cut, invalid), std::invalid_argument);
        EXPECT_THROW((void) law.mass_pair_bound(invalid, cut), std::invalid_argument);
    }

    // A unit-count atom at local 1/2 and a (3/8, 5/8) mixture of Gamma(4, 1/8) and Gamma(16, 1/8).
    const EqmomExpandedMoments moments{{1., .5, .25, 1., 1.4375, 2.7734375, 6.064453125, 14.271240234375}};
    const auto inversion = invert_eqmom_moments(schema, moments);
    ASSERT_TRUE(inversion.valid());
    ASSERT_EQ(inversion.segments[1].status, EqmomInversionStatus::TwoKernels);
    const auto rule = build_eqmom_quadrature(schema, moments, inversion);
    ASSERT_EQ(rule.segment(0).size(), 1u);
    ASSERT_EQ(rule.segment(1).size(), 8u);
    const auto breakup = make_eqmom_breakup_law(schema, properties, {.model = EqmomBreakupModel::CapillaryWeber});
    ASSERT_TRUE(breakup);
    for (const auto& x : rule.points)
    {
        const auto tag = schema.segments()[x.segment_index].law_regime_tag;
        const double frequency = breakup->frequency(x.physical_mass_kg, tag);
        EXPECT_GT(frequency, 0.);
        EXPECT_LE(frequency, breakup->support_bounds[x.segment_index]);
        for (const auto& y : rule.points)
        {
            const double a = x.physical_mass_kg, b = y.physical_mass_kg;
            const double bound = law.mass_pair_bound(a, b), kernel = law.kernel(a, b);
            EXPECT_TRUE(std::isfinite(bound));
            EXPECT_GT(kernel, 0.);
            EXPECT_LE(kernel, bound);
            EXPECT_EQ(std::bit_cast<std::uint64_t>(bound), std::bit_cast<std::uint64_t>(law.mass_pair_bound(b, a)));
            EXPECT_EQ(std::bit_cast<std::uint64_t>(kernel), std::bit_cast<std::uint64_t>(law.kernel(b, a)));
        }
    }
}

TEST(EqmomBubbleInteractionsTest, WeberBoundSurvivesAnUnderflowingSpeedCube)
{
    const auto schema = family({0., 1., inf});
    const EqmomBubbleProperties p{.rho_l = 1.,
        .mu_l = 1.,
        .sigma = 1.e-220,
        .diameter_m = [](double) { return 3.; },
        .rise_speed_m_per_s = [](double) { return 1.e-110; },
        .maximum_rise_speed_m_per_s = 1.e-110};
    const auto law = make_eqmom_breakup_law(schema, p, {.model = EqmomBreakupModel::CapillaryWeber, .critical_we = 1.});
    ASSERT_TRUE(law);
    for (const auto bound : law->support_bounds)
    {
        expect_relative(bound, 4.e-110 / 27.);
        EXPECT_LE(law->frequency(3., 34), bound);
    }
}

TEST(EqmomBubbleInteractionsTest, ConcentratedBetaPeakRetainsItsNormalization)
{
    const auto schema = family({0., 1.});
    const auto law = make_eqmom_breakup_law(schema, bubble_properties(),
        {.model = EqmomBreakupModel::CapillaryWeber,
            .daughters = EqmomBreakupDaughterMode::SmoothBeta,
            .beta_shape = 1.e16});
    ASSERT_TRUE(law);
    // The first omitted correction to the gamma ratio is 1/(8p).
    expect_relative(law->daughter_density(.5, .25, 17), 2.e8 / std::sqrt(pi));
}

TEST(EqmomBubbleInteractionsTest, RejectsInvalidPropertiesOptionsAndSegmentCounts)
{
    const auto schema = family({0., bubble_mass(3.e-3)});
    const auto valid = bubble_properties();
    constexpr EqmomBreakupOptions breakup{.model = EqmomBreakupModel::CapillaryWeber};
    auto bad = valid;
    bad.mu_l = 0.;
    EXPECT_THROW((void) make_eqmom_coalescence_law(schema, std::array{1.}, bad), std::invalid_argument);
    EXPECT_THROW((void) make_eqmom_breakup_law(schema, bad, breakup), std::invalid_argument);
    bad = valid;
    bad.dissipation_m2_per_s3 = -1.;
    EXPECT_THROW((void) make_eqmom_coalescence_law(schema, std::array{1.}, bad), std::invalid_argument);
    bad = valid;
    bad.rise_speed_m_per_s = {};
    EXPECT_THROW((void) make_eqmom_coalescence_law(schema, std::array{1.}, bad), std::invalid_argument);
    EXPECT_THROW((void) make_eqmom_breakup_law(schema, bad, breakup), std::invalid_argument);
    bad = valid;
    bad.maximum_rise_speed_m_per_s = 0.;
    EXPECT_THROW((void) evaluate_eqmom_coalescence(bad, bubble_mass(small_diameter), bubble_mass(large_diameter)),
        std::invalid_argument);
    EXPECT_THROW(
        (void) make_eqmom_coalescence_law(schema, std::array{1.}, valid, {.hamaker_J = 0.}), std::invalid_argument);
    EXPECT_THROW((void) make_eqmom_coalescence_law(schema, std::array{1., 0.}, valid), std::invalid_argument);
    EXPECT_THROW((void) make_eqmom_coalescence_law(schema, std::array{-1.}, valid), std::invalid_argument);
    EXPECT_THROW((void) make_eqmom_breakup_law(schema, valid, {.model = breakup.model, .critical_ca = 0.}),
        std::invalid_argument);
    EXPECT_THROW((void) make_eqmom_breakup_law(schema, valid, {.model = breakup.model, .critical_we = inf}),
        std::invalid_argument);
    EXPECT_THROW((void) make_eqmom_breakup_law(schema, valid,
                     {.model = breakup.model, .daughters = EqmomBreakupDaughterMode::SmoothBeta, .beta_shape = 1.}),
        std::invalid_argument);
}
} // namespace
} // namespace SimpleFluid::Reacting
