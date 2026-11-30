/** Independent local interphase energy, pressure and donor oracles. */
#include "ConditionedThermalTestSupport.hh"
#include "equations/QbmmCapillaryThermodynamics.hh"
#include "utils/testing_environment.hh"
#include "utils/testing_long_double.hh"
#include <gtest/gtest.h>
#include <numbers>
#include <numeric>

namespace
{
using namespace SimpleFluid;
namespace R = Reacting;
testing::Environment* const environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);
using namespace SimpleFluid::Testing::ConditionedTransfer;

TEST(PressureConditionedThermalTest, CurvedEnthalpySharesEachTrialPointAndResolvesItsTemperatureBracket)
{
    const auto species = std::make_shared<const R::SpeciesCatalog>(
        std::vector<R::SpeciesDefinition>{{1, "liquid", 1, {{"A", 1}}, {R::SpeciesPhase::Liquid}}});
    size_t calls = 0;
    const auto liquid = std::make_shared<const R::MixtureThermodynamics>(species, R::ThermodynamicBounds{1, 5, .5, 2},
        R::EOSKind::Liquid,
        [&](double t, double p, std::span<const double>)
        {
            ++calls;
            const double square = t * t, fourth = square * square, eighth = fourth * fourth;
            return R::MixtureThermodynamicPoint{1, eighth - 1, eighth - 1 + p, 8 * eighth / t, 0, 0, 0, {}, {}};
        });
    const auto config = std::make_shared<const R::InterphaseConfiguration>(
        R::InterphaseConfiguration{{"octic-liquid", 1, species->fingerprint()},
            {{"no-heat", R::InterphaseStageKind::Heat, {}, {{0, 1}}}}, {nullptr, nullptr}, nullptr});
    // The midpoint is 3 K. For the interior target its Newton step exceeds 5 K.
    // Bisection from [1,5] takes 42 trials to reach this dyadic temperature.
    const double interior = 4.375 + 0x1p-40;
    const double near_root_h = std::nextafter(std::pow(4.75, 8), std::numeric_limits<double>::infinity());
    for (const auto mode : {R::PhaseThermalMode::Equilibrium, R::PhaseThermalMode::SeparatePhaseTemperatures})
        for (const auto [h, expected] : {std::pair{1., 1.}, std::pair{390625., 5.},
                 std::pair{std::pow(interior, 8), interior}, std::pair{near_root_h, std::pow(near_root_h, .125)}})
        {
            SCOPED_TRACE(::testing::Message() << "enthalpy " << h << ", mode " << static_cast<int>(mode));
            const std::array phases{
                R::PhaseThermalState{liquid, {1}, 1, h - 1, 1}, R::PhaseThermalState{liquid, {0}, 1, 0, 0}};
            const auto plan = R::compile_interphase_plan(config, phases, {{0}}, {{}, {}}, {});
            calls = 0;
            const auto result = R::evaluate_pressure_conditioned_thermal(
                plan, phases, std::array{h - 1, 0.}, std::array{1., 0.}, 1, mode);
            ASSERT_EQ(result.anchors.size(), 2u);
            if (expected == 1. || expected == 5.)
                EXPECT_EQ(result.phases[0].temperature, expected);
            else
                EXPECT_NEAR(result.phases[0].temperature, expected, 8 * std::numeric_limits<double>::epsilon() * expected);
            EXPECT_NEAR(result.phases[0].internal_energy, h - 1., 16 * std::numeric_limits<double>::epsilon() * h);
            EXPECT_EQ(result.total_volume, 1.);
            EXPECT_EQ(result.pressure_work, 0.);
            if (expected == interior)
            {
                RecordProperty(mode == R::PhaseThermalMode::Equilibrium ? "equilibrium_eos_calls_for_two_anchors"
                                                                        : "separate_eos_calls_for_two_anchors",
                    std::to_string(calls));
                EXPECT_LT(calls, 21 * result.anchors.size());
            }
        }
}

TEST(PressureConditionedThermalTest, SteepCaloricTangentDoesNotHideExtensiveEnergyError)
{
    const auto species = std::make_shared<const R::SpeciesCatalog>(
        std::vector<R::SpeciesDefinition>{{1, "liquid", 1, {{"A", 1}}, {R::SpeciesPhase::Liquid}}});
    const auto energy = [](double t) { return t + .01 * std::atan((t - 300.) / 1e-16); };
    const auto liquid = std::make_shared<const R::MixtureThermodynamics>(species,
        R::ThermodynamicBounds{299., 301., .5, 2.}, R::EOSKind::Liquid,
        [energy](double t, double p, std::span<const double>)
        {
            const double x = (t - 300.) / 1e-16, u = energy(t);
            return R::MixtureThermodynamicPoint{1., u, u + p, 1. + 1e14 / (1. + x * x), 0, 0, 0, {}, {}};
        });
    const auto config = std::make_shared<const R::InterphaseConfiguration>(
        R::InterphaseConfiguration{{"steep-liquid", 1, species->fingerprint()},
            {{"no-heat", R::InterphaseStageKind::Heat, {}, {{0, 1}}}}, {nullptr, nullptr}, nullptr});
    constexpr double expected_temperature = 300.25;
    const double expected_energy = energy(expected_temperature);
    const std::array phases{R::PhaseThermalState{liquid, {1}, 1, expected_energy, expected_temperature},
        R::PhaseThermalState{liquid, {0}, 1, 0, 0}};
    const auto plan = R::compile_interphase_plan(config, phases, {{0}}, {{}, {}}, {});
    for (const auto mode : {R::PhaseThermalMode::Equilibrium, R::PhaseThermalMode::SeparatePhaseTemperatures})
    {
        const auto result = R::evaluate_pressure_conditioned_thermal(
            plan, phases, std::array{expected_energy, 0.}, std::array{1., 0.}, 1., mode);
        EXPECT_DOUBLE_EQ(result.phases[0].temperature, expected_temperature);
        EXPECT_DOUBLE_EQ(result.phases[0].internal_energy, expected_energy);
        EXPECT_EQ(result.total_volume, 1.);
        EXPECT_EQ(result.pressure_work, 0.);
    }
}

TEST(PressureConditionedThermalTest, CompleteDonorAndInitiallyAbsentVaporCloseAtNewPressureWithRetainedOtherGas)
{
    Fixture f;
    const auto plan = f.plan();
    const auto accepted = f.before;
    const double expected_p = 140000;
    const auto result = f.evaluate(plan, expected_p);
    EXPECT_NEAR(result.total_volume, 1, 2e-10);
    EXPECT_NEAR(f.root(plan), expected_p, 2e-9 * expected_p);
    const double expected_t = expected_p / (200 + .4 * gas_constant);
    EXPECT_NEAR(result.phases[1].temperature, expected_t, 2e-9 * expected_t);
    EXPECT_NEAR(result.phases[2].temperature, expected_t, 2e-9 * expected_t);
    EXPECT_EQ(result.phases[0].moles, std::vector<double>({0, 0}));
    EXPECT_DOUBLE_EQ(result.phases[0].internal_energy, 0);
    EXPECT_DOUBLE_EQ(result.phases[0].temperature, 0);
    EXPECT_DOUBLE_EQ(result.phases[1].moles[0], f.nl);
    EXPECT_DOUBLE_EQ(result.phases[2].moles[1], f.ng);
    EXPECT_NEAR(result.volume_pressure_derivative, -cv / (cp * expected_p), 2e-10 * cv / (cp * expected_p));
    EXPECT_NEAR(result.pressure_work, 0, 2e-8);
    EXPECT_NE(f.root(plan), p_old);
    // Frozen old carried H would force donor emptiness at p_old, incompatible with closed V=1.
    // Along the actual enthalpy/work path the off-root volume is the independent expression below.
    EXPECT_NEAR(
        f.evaluate(plan, p_old).total_volume, (gas_constant / cp) * f.physical_U0 / p_old + gas_constant / cp, 2e-10);
    EXPECT_EQ(f.before[0].moles, accepted[0].moles);
    EXPECT_DOUBLE_EQ(f.before[0].internal_energy, accepted[0].internal_energy);
}
TEST(PressureConditionedThermalTest, StrongIndependentHeatWithEmptyReceiverUsesSameBoundsAndPressureTangent)
{
    Fixture f;
    const auto plan = f.plan(.5 * f.physical_U0);
    const auto result = f.evaluate(plan, 210000);
    EXPECT_NEAR(result.total_volume, 1, 2e-10);
    EXPECT_NEAR(f.root(plan), 210000, 2e-9 * 210000);
    const double expected_t = 210000 / (200 + .4 * gas_constant);
    EXPECT_NEAR(result.phases[1].temperature, expected_t, 2e-9 * expected_t);
    EXPECT_LT(expected_t, 1200);
    EXPECT_DOUBLE_EQ(result.phases[0].temperature, 0);
    EXPECT_DOUBLE_EQ(result.phases[1].moles[0], f.nl);
    const double energy = std::accumulate(result.phases.begin(), result.phases.end(), 0.,
        [](double u, const auto& phase) { return u + phase.internal_energy; });
    EXPECT_NEAR(energy, 1.5 * f.physical_U0, 2e-10 * 1.5 * f.physical_U0);
}
TEST(PressureConditionedThermalTest, SeparateTemperatureReceiverMayBeInfeasibleWithoutExplicitHeatAllocation)
{
    Fixture f;
    const auto plan = f.plan();
    EXPECT_THROW(
        (void) f.evaluate(plan, 140000, R::PhaseThermalMode::SeparatePhaseTemperatures), R::ThermalCaloricRangeError);
}
TEST(PressureConditionedThermalTest, PerSpeciesCaloricReferenceShiftsPreservePhysicalPressureTemperatureAndTangent)
{
    Fixture base, shifted(1e6, -3e5);
    const auto first = base.plan(), second = shifted.plan();
    const auto a = base.evaluate(first, 140000), b = shifted.evaluate(second, 140000);
    EXPECT_NEAR(shifted.root(second), base.root(first), 2e-9 * 140000);
    for (size_t p = 0; p < a.phases.size(); ++p)
    {
        EXPECT_NEAR(a.phases[p].temperature, b.phases[p].temperature,
            2e-9 * std::max(a.phases[p].temperature, b.phases[p].temperature));
        EXPECT_EQ(a.phases[p].moles, b.phases[p].moles);
    }
    EXPECT_NEAR(
        a.volume_pressure_derivative, b.volume_pressure_derivative, 2e-10 * std::abs(a.volume_pressure_derivative));
}
TEST(PressureConditionedThermalTest, RawLargeStaticCancellationRetainsIndependentFiniteHeatBeforeDynamicNarrowing)
{
    Fixture f;
    const auto plan = R::compile_interphase_plan(f.configuration, f.before, {{0}}, {{1e20L, -1e20L, 10}, {}, {}}, {10});
    const auto result = f.evaluate(plan, p_old);
    const double applied = std::accumulate(result.applied_phase_energy.begin(), result.applied_phase_energy.end(), 0.);
    EXPECT_NEAR(applied, 10, 2e-8);
    const double u = std::accumulate(result.phases.begin(), result.phases.end(), 0.,
        [](double v, const auto& phase) { return v + phase.internal_energy; });
    const double old = std::accumulate(f.Uadv.begin(), f.Uadv.end(), 0.);
    EXPECT_NEAR(u - old - result.pressure_work, 10, 2e-8);
}
TEST(PressureConditionedThermalTest, JointOriginalEventDonorsCannotBorrowIncomingMaterial)
{
    Fixture f;
    auto config = *f.configuration;
    config.stages[0].material.push_back({44, 0, 1});
    auto compiled = std::make_shared<const R::InterphaseConfiguration>(config);
    EXPECT_THROW((void) R::compile_interphase_plan(compiled, f.before, {{.3, .2}}, {{}, {}, {}}, {}), std::exception);
    EXPECT_DOUBLE_EQ(f.before[0].moles[0], .4);
}
TEST(PressureConditionedThermalTest, HeatAfterDisappearanceCannotReadInventedDonorTemperature)
{
    Fixture f;
    auto config = *f.configuration;
    config.stages.push_back({"after-empty-heat", R::InterphaseStageKind::Heat, {}, {{0, 2}}});
    auto shared = std::make_shared<const R::InterphaseConfiguration>(config);
    const auto plan = R::compile_interphase_plan(shared, f.before, {{.4}, {1}}, {{}, {}, {}}, {});
    EXPECT_THROW((void) f.evaluate(plan, 140000), std::invalid_argument);
}
TEST(PressureConditionedThermalTest, GenuineProviderAndEulerDerivativeFailuresAreHardNotCaloricSearchSignals)
{
    for (int scenario = 0; scenario < 3; ++scenario)
    {
        Fixture f;
        auto config = *f.configuration;
        const auto original = config.phase_enthalpy[0];
        config.phase_enthalpy[0] = std::make_shared<const R::PartialMolarEnthalpyLaw>(R::PartialMolarEnthalpyLaw{
            original->metadata, original->bounds, [original, scenario](double t, double p, std::span<const double> x)
            {
                if (scenario == 0)
                    throw std::logic_error("Real supplied partial-h failure.");
                auto h = original->evaluate(t, p, x);
                if (scenario == 1)
                    h.temperature[0] *= 2;
                else
                    h.pressure[0] *= 2;
                return h;
            }});
        auto shared = std::make_shared<const R::InterphaseConfiguration>(config);
        const auto plan = R::compile_interphase_plan(shared, f.before, {{.4}}, {{}, {}, {}}, {});
        if (scenario == 0)
            EXPECT_THROW((void) f.evaluate(plan, 140000), std::logic_error);
        else
            EXPECT_THROW((void) f.evaluate(plan, 140000), std::invalid_argument);
    }
}
TEST(PressureConditionedThermalTest, TrulyImpossibleHeatThrowsTypedRangeAndDoesNotAlterFrozenAmounts)
{
    Fixture f;
    const auto plan = f.plan(4 * f.physical_U0);
    const auto original = plan.amounts;
    for (double p : {50000., 100000., 1000000.})
        EXPECT_THROW((void) f.evaluate(plan, p), R::ThermalCaloricRangeError);
    EXPECT_EQ(plan.amounts, original);
    EXPECT_DOUBLE_EQ(f.before[0].moles[0], .4);
}
TEST(PressureConditionedThermalTest, PressureTrialsEvaluateConstitutiveLawWithoutAnyKineticCallbackOrAmountChange)
{
    Fixture f;
    int kinetic_calls = 0;
    auto integrate = [&]
    {
        ++kinetic_calls;
        return f.plan();
    };
    const auto plan = integrate();
    const auto original = plan.amounts;
    for (double p : {90000., 100000., 140000., 150000.})
        (void) f.evaluate(plan, p);
    EXPECT_EQ(kinetic_calls, 1);
    EXPECT_GE(f.constitutive_calls, 4);
    EXPECT_EQ(plan.amounts, original);
}
TEST(PressureConditionedThermalTest, PartialEvaporationAndReversedCondensationRetainNoncondensableAndCloseEnergy)
{
    Fixture f;
    const double amount = .1 * f.nl;
    const auto evaporation = f.plan(0, amount);
    const double liquid_mass = .4 - amount;
    const double e_ref = f.before[0].internal_energy / .4;
    const double expected_t =
        (f.physical_U0 - liquid_mass * e_ref + liquid_mass * 1000 * 300) / (liquid_mass * 1000 + cv * (f.ng + amount));
    const double expected_p = (f.ng + amount) * gas_constant * expected_t / (1 - liquid_mass);
    const auto first = f.evaluate(evaporation, expected_p);
    EXPECT_NEAR(first.total_volume, 1, 2e-10);
    EXPECT_NEAR(first.phases[1].temperature, expected_t, 2e-9 * expected_t);
    EXPECT_DOUBLE_EQ(first.phases[2].moles[1], f.ng);
    auto configuration = *f.configuration;
    configuration.stages = {{"explicit-reverse-condensation", R::InterphaseStageKind::Material, {{44, 1, 0}}, {}}};
    configuration.phase_enthalpy[1] = std::make_shared<const R::PartialMolarEnthalpyLaw>(
        R::PartialMolarEnthalpyLaw{{"analytic-ideal-gas-partial-h", 1, f.catalog->fingerprint()},
            {250, 1200, 50000, 1000000}, [](double t, double, std::span<const double>)
            { return R::PartialMolarEnthalpyPoint{{cp * t, cp * t}, {cp, cp}, {0, 0}}; }});
    auto shared = std::make_shared<const R::InterphaseConfiguration>(configuration);
    const auto condensation = R::compile_interphase_plan(shared, first.phases, {{amount}}, {{}, {}, {}}, {});
    auto templates = first.phases;
    std::vector<double> U;
    for (size_t a = 0; a < templates.size(); ++a)
    {
        U.push_back(templates[a].internal_energy);
        templates[a].moles = condensation.final_moles[a];
    }
    const auto second = R::evaluate_pressure_conditioned_thermal(
        condensation, templates, U, first.volumes, p_old, R::PhaseThermalMode::Equilibrium);
    EXPECT_NEAR(second.total_volume, 1, 2e-10);
    EXPECT_NEAR(second.phases[0].temperature, 300, 2e-9 * 300);
    EXPECT_EQ(second.phases[1].moles, std::vector<double>({0, 0}));
    EXPECT_DOUBLE_EQ(second.phases[1].internal_energy, 0);
    EXPECT_DOUBLE_EQ(second.phases[2].moles[1], f.ng);
    for (size_t a = 0; a < f.before.size(); ++a)
        EXPECT_NEAR(second.phases[a].internal_energy, f.before[a].internal_energy,
            2e-10 * std::max(std::abs(second.phases[a].internal_energy), std::abs(f.before[a].internal_energy)));
}
TEST(PressureConditionedThermalTest, SeparatePhaseHeatRelaxationHasIndependentClosedAdiabaticPressureWorkOracle)
{
    Fixture f;
    auto before = f.before;
    before[0].temperature = 350;
    before[0].internal_energy += .4 * 1000 * 50;
    auto configuration = *f.configuration;
    configuration.stages = {{"explicit-supplied-heat", R::InterphaseStageKind::Heat, {}, {{0, 2}}}};
    auto shared = std::make_shared<const R::InterphaseConfiguration>(configuration);
    const auto plan = R::compile_interphase_plan(shared, before, {{100}}, {{}, {}, {}}, {});
    std::vector<double> U;
    for (const auto& phase : before)
        U.push_back(phase.internal_energy);
    const double liquid_t = 350 - 100 / (.4 * 1000), gas_t = 300 + 100 / (f.ng * cv);
    const double pressure = p_old * gas_t / 300;
    const auto result = R::evaluate_pressure_conditioned_thermal(
        plan, before, U, f.Vadv, pressure, R::PhaseThermalMode::SeparatePhaseTemperatures);
    EXPECT_NEAR(result.phases[0].temperature, liquid_t, 2e-9 * liquid_t);
    EXPECT_NEAR(result.phases[2].temperature, gas_t, 2e-9 * gas_t);
    EXPECT_NEAR(result.total_volume, 1, 2e-10);
    EXPECT_NEAR(result.pressure_work, 0, 2e-8);
    EXPECT_DOUBLE_EQ(result.raw_conductive_heat[0], -100);
    EXPECT_DOUBLE_EQ(result.raw_conductive_heat[2], 100);
    double energy = 0, original = 0;
    for (size_t a = 0; a < before.size(); ++a)
    {
        energy += result.phases[a].internal_energy;
        original += U[a];
    }
    EXPECT_NEAR(energy, original, 2e-10 * std::abs(original));
}
TEST(PressureConditionedThermalTest, EqualTemperatureZeroHeatIsTheEquilibriumLimitWithoutCreatedPhaseEnergy)
{
    Fixture f;
    auto configuration = *f.configuration;
    configuration.stages = {{"zero-heat-limit", R::InterphaseStageKind::Heat, {}, {{0, 2}}}};
    auto shared = std::make_shared<const R::InterphaseConfiguration>(configuration);
    const auto plan = R::compile_interphase_plan(shared, f.before, {{0}}, {{}, {}, {}}, {});
    const auto result = R::evaluate_pressure_conditioned_thermal(
        plan, f.before, f.Uadv, f.Vadv, p_old, R::PhaseThermalMode::Equilibrium);
    EXPECT_NEAR(result.total_volume, 1, 2e-10);
    EXPECT_DOUBLE_EQ(result.phases[1].temperature, 0);
    EXPECT_DOUBLE_EQ(result.phases[1].internal_energy, 0);
    EXPECT_NEAR(result.phases[0].temperature, 300, 2e-9 * 300);
    EXPECT_NEAR(result.phases[2].temperature, 300, 2e-9 * 300);
    EXPECT_DOUBLE_EQ(result.raw_conductive_heat[0], 0);
    EXPECT_DOUBLE_EQ(result.raw_conductive_heat[2], 0);
}
TEST(PressureConditionedThermalTest, IndependentExcludedVolumeMixtureUsesActualNonidealEnthalpyPressureTangent)
{
    Fixture f;
    constexpr std::array<double, 2> b{.001, .002};
    f.gas = std::make_shared<const R::MixtureThermodynamics>(f.catalog,
        R::ThermodynamicBounds{250, 1200, 50000, 1000000}, R::EOSKind::Gas,
        [catalog = f.catalog](double t, double p, std::span<const double> x)
        {
            double mass = 0, covolume = 0;
            for (size_t i = 0; i < x.size(); ++i)
            {
                mass += x[i] * catalog->species()[i].molarMass;
                covolume += x[i] * (i == 0 ? .001 : .002);
            }
            const double volume = gas_constant * t / p + covolume;
            R::MixtureThermodynamicPoint point;
            point.density = mass / volume;
            point.internal_energy = cv * t / mass;
            point.enthalpy = (cp * t + p * covolume) / mass;
            point.internal_energy_temperature = cv / mass;
            point.internal_energy_pressure = 0;
            point.density_temperature = -mass * gas_constant / (p * volume * volume);
            point.density_pressure = mass * gas_constant * t / (p * p * volume * volume);
            point.fugacities.resize(x.size());
            for (size_t i = 0; i < x.size(); ++i)
                point.fugacities[i] = x[i] * p * std::exp((i == 0 ? .001 : .002) * p / (gas_constant * t));
            return point;
        });
    f.ng = .6 / (gas_constant * 300 / p_old + b[1]);
    f.before[1].thermodynamics = f.gas;
    f.before[2].thermodynamics = f.gas;
    f.before[2].moles = {0, f.ng};
    f.before[2].internal_energy = cv * f.ng * 300;
    f.Uadv[2] = f.before[2].internal_energy;
    f.physical_U0 = f.Uadv[0] + f.Uadv[2];
    const auto plan = f.plan();
    const double excluded = f.nl * b[0] + f.ng * b[1];
    const double pressure = (gas_constant / cv) * f.physical_U0 / (1 - excluded);
    const double temperature = f.physical_U0 / (cv * (f.nl + f.ng));
    const auto result = f.evaluate(plan, pressure);
    EXPECT_NEAR(result.total_volume, 1, 2e-10);
    EXPECT_NEAR(result.phases[1].temperature, temperature, 2e-9 * temperature);
    EXPECT_NEAR(result.volume_pressure_derivative, -(cv / cp) * (1 - excluded) / pressure,
        2e-10 * (cv / cp) * (1 - excluded) / pressure);
    EXPECT_DOUBLE_EQ(result.phases[2].moles[1], f.ng);
    EXPECT_DOUBLE_EQ(result.phases[0].internal_energy, 0);
    EXPECT_GT(pressure, p_old);
}
TEST(PressureConditionedThermalTest, JointHeatDonorsCannotBorrowIncomingEnergyOrHideBehindCommonTemperature)
{
    Fixture f;
    auto configuration = *f.configuration;
    configuration.stages = {{"joint-finite-heat", R::InterphaseStageKind::Heat, {}, {{2, 0}, {0, 2}}}};
    auto shared = std::make_shared<const R::InterphaseConfiguration>(configuration);
    // Liquid has only .4*cp*(300-250)=20000 J sensible capacity at this pressure.
    // Incoming 20000 J does not finance a simultaneous outgoing 30000 J.
    const auto plan = R::compile_interphase_plan(shared, f.before, {{20000, 30000}}, {{}, {}, {}}, {});
    EXPECT_THROW((void) f.evaluate(plan, p_old), R::ThermalCaloricRangeError);
}
TEST(PressureConditionedThermalTest, GrossMaterialReservationRetainsAnOverdrawSmallerThanThePositiveStockUlp)
{
    Fixture f;
    auto configuration = *f.configuration;
    configuration.stages[0].material.push_back({44, 0, 1});
    auto shared = std::make_shared<const R::InterphaseConfiguration>(configuration);
    EXPECT_THROW((void) R::compile_interphase_plan(shared, f.before, {{.4, 1e-30}}, {{}, {}, {}}, {}), std::exception);
    EXPECT_DOUBLE_EQ(f.before[0].moles[0], .4);
}
TEST(PressureConditionedThermalTest, OrderedMaterialStagesMayUseOnlyActualPrecedingStageCreditAndReplayExactly)
{
    Fixture f;
    auto configuration = *f.configuration;
    auto gas_partial = std::make_shared<const R::PartialMolarEnthalpyLaw>(
        R::PartialMolarEnthalpyLaw{{"ordered-ideal-gas-partials", 1, f.catalog->fingerprint()}, f.gas->bounds(),
            [](double t, double, std::span<const double>)
            { return R::PartialMolarEnthalpyPoint{{cp * t, cp * t}, {cp, cp}, {0, 0}}; }});
    configuration.phase_enthalpy = {gas_partial, gas_partial, nullptr};
    configuration.stages = {{"first-admission", R::InterphaseStageKind::Material, {{44, 0, 1}}, {}},
        {"funded-next-stage", R::InterphaseStageKind::Material, {{44, 1, 2}}, {}}};
    const auto shared = std::make_shared<const R::InterphaseConfiguration>(configuration);
    const std::vector<R::PhaseThermalState> before{
        {f.gas, {2, 0}, p_old, 2 * cv * T0, T0}, {f.gas, {0, 0}, p_old, 0, 0}, {f.gas, {0, 0}, p_old, 0, 0}};
    const std::vector<double> energy{2 * cv * T0, 0, 0}, volumes{2 * gas_constant * T0 / p_old, 0, 0};
    const auto plan = R::compile_interphase_plan(shared, before, {{1}, {1}}, {{}, {}, {}}, {});
    EXPECT_EQ(plan.final_moles, std::vector<std::vector<double>>({{1, 0}, {0, 0}, {1, 0}}));
    auto templates = before;
    for (size_t a = 0; a < templates.size(); ++a)
        templates[a].moles = plan.final_moles[a];
    const auto evaluate = [&]
    {
        return R::evaluate_pressure_conditioned_thermal(
            plan, templates, energy, volumes, p_old, R::PhaseThermalMode::Equilibrium);
    };
    const auto result = evaluate(), replay = evaluate();
    EXPECT_NEAR(result.total_volume, volumes[0], 2e-10 * volumes[0]);
    EXPECT_NEAR(result.pressure_work, 0, 2e-8);
    EXPECT_EQ(plan.amounts, std::vector<std::vector<double>>({{1}, {1}}));
    for (size_t a = 0; a < templates.size(); ++a)
    {
        EXPECT_EQ(result.phases[a].moles, plan.final_moles[a]);
        if (a == 1)
            EXPECT_DOUBLE_EQ(result.phases[a].temperature, 0);
        else
            EXPECT_NEAR(result.phases[a].temperature, T0, 2e-9 * T0);
        EXPECT_EQ(result.phases[a].moles, replay.phases[a].moles);
        EXPECT_DOUBLE_EQ(result.phases[a].internal_energy, replay.phases[a].internal_energy);
        EXPECT_DOUBLE_EQ(result.phases[a].temperature, replay.phases[a].temperature);
    }
    // The same two transfers in one stage cannot borrow the simultaneously incoming molecule.
    configuration.stages = {{"simultaneous-unfunded", R::InterphaseStageKind::Material, {{44, 0, 1}, {44, 1, 2}}, {}}};
    EXPECT_THROW((void) R::compile_interphase_plan(std::make_shared<const R::InterphaseConfiguration>(configuration),
                     before, {{1, 1}}, {{}, {}, {}}, {}),
        std::invalid_argument);
    EXPECT_DOUBLE_EQ(before[0].moles[0], 2);
    EXPECT_DOUBLE_EQ(before[1].moles[0], 0);
}
TEST(PressureConditionedThermalTest, OrderedSubUlpDebitCannotResetTheNextStageDonorMarginOrPressureReplay)
{
    Fixture f;
    auto configuration = *f.configuration;
    auto gas_partial = std::make_shared<const R::PartialMolarEnthalpyLaw>(
        R::PartialMolarEnthalpyLaw{{"huge-stock-ideal-gas-partials", 1, f.catalog->fingerprint()}, f.gas->bounds(),
            [](double t, double, std::span<const double>)
            { return R::PartialMolarEnthalpyPoint{{cp * t, cp * t}, {cp, cp}, {0, 0}}; }});
    configuration.phase_enthalpy = {gas_partial, nullptr, nullptr};
    configuration.stages = {{"small-first-debit", R::InterphaseStageKind::Material, {{44, 0, 1}}, {}},
        {"unfunded-complete-debit", R::InterphaseStageKind::Material, {{44, 0, 2}}, {}}};
    const auto shared = std::make_shared<const R::InterphaseConfiguration>(configuration);
    const std::vector<R::PhaseThermalState> before{
        {f.gas, {1e20, 0}, p_old, 1e20 * cv * T0, T0}, {f.gas, {0, 0}, p_old, 0, 0}, {f.gas, {0, 0}, p_old, 0, 0}};
    EXPECT_THROW(
        (void) R::compile_interphase_plan(shared, before, {{1}, {1e20}}, {{}, {}, {}}, {}), std::invalid_argument);

    // Public frozen-plan data are independently validated on pressure-domain and caloric replay.
    // Forge the previously accepted rounded projection to exercise both replay consumers independently.
    auto forged = R::compile_interphase_plan(shared, before, {{0}, {0}}, {{}, {}, {}}, {});
    forged.amounts = {{1}, {1e20}};
    forged.final_moles = {{0, 0}, {1, 0}, {1e20, 0}};
    auto templates = before;
    for (size_t a = 0; a < templates.size(); ++a)
        templates[a].moles = forged.final_moles[a];
    const std::vector<double> energy{1e20 * cv * T0, 0, 0}, volumes{1e20 * gas_constant * T0 / p_old, 0, 0};
    EXPECT_THROW((void) R::interphase_pressure_bounds(forged, templates), std::invalid_argument);
    EXPECT_THROW((void) R::evaluate_pressure_conditioned_thermal(
                     forged, templates, energy, volumes, p_old, R::PhaseThermalMode::Equilibrium),
        std::invalid_argument);
    EXPECT_EQ(forged.amounts, std::vector<std::vector<double>>({{1}, {1e20}}));
    EXPECT_DOUBLE_EQ(before[0].moles[0], 1e20);
    EXPECT_DOUBLE_EQ(before[1].moles[0], 0);
}
TEST(PressureConditionedThermalTest, UpstreamStaticDepletionIsExplicitlyUnsupportedEvenWhenOldPressureCancelsItsEnergy)
{
    Fixture f;
    auto predecessor = f.before;
    predecessor[0].moles = {0, 0};
    predecessor[1].moles = {f.nl, 0};
    const double old_h = f.Uadv[0] + p_old * f.Vadv[0];
    const auto plan = R::compile_interphase_plan(f.configuration, predecessor, {{0}}, {{-old_h}, {old_h}, {}}, {});
    EXPECT_THROW((void) R::evaluate_pressure_conditioned_thermal(
                     plan, predecessor, f.Uadv, f.Vadv, p_old, R::PhaseThermalMode::Equilibrium),
        std::invalid_argument);
    EXPECT_EQ(f.before[0].moles, std::vector<double>({.4, 0}));
}

TEST(PressureConditionedThermalTest, RawPredecessorDebitSurvivesCompilationAndPressureReplay)
{
    Fixture f;
    auto configuration = *f.configuration;
    auto partial = std::make_shared<const R::PartialMolarEnthalpyLaw>(
        R::PartialMolarEnthalpyLaw{{"raw ideal gas partials", 1, f.catalog->fingerprint()}, f.gas->bounds(),
            [](double t, double, std::span<const double>)
            { return R::PartialMolarEnthalpyPoint{{cp * t, cp * t}, {cp, cp}, {0, 0}}; }});
    configuration.phase_enthalpy = {partial, nullptr, nullptr};
    const auto shared = std::make_shared<const R::InterphaseConfiguration>(configuration);
    const std::vector<R::PhaseThermalState> before{
        {f.gas, {1e20, 0}, p_old, 1e20 * cv * T0, T0}, {f.gas, {0, 0}, p_old, 0, 0},
        {f.gas, {0, 0}, p_old, 0, 0}};
    std::vector<std::vector<std::array<long double, 2>>> raw(3, std::vector<std::array<long double, 2>>(2));
    raw[0][0] = {1e20, -1};
    EXPECT_THROW(
        (void) R::compile_interphase_plan(shared, before, {{1e20}}, {{}, {}, {}}, {}, raw), std::invalid_argument);
    auto forged = R::compile_interphase_plan(shared, before, {{0}}, {{}, {}, {}}, {}, raw);
    EXPECT_EQ(forged.raw_pre_moles, raw);
    forged.amounts = {{1e20}};
    forged.final_moles = {{0, 0}, {1e20, 0}, {0, 0}};
    auto templates = before;
    for (std::size_t a = 0; a < templates.size(); ++a)
        templates[a].moles = forged.final_moles[a];
    const std::vector<double> energy{1e20 * cv * T0, 0, 0},
        volume{1e20 * gas_constant * T0 / p_old, 0, 0};
    EXPECT_THROW((void) R::interphase_pressure_bounds(forged, templates), std::invalid_argument);
    EXPECT_THROW((void) R::evaluate_pressure_conditioned_thermal(
                     forged, templates, energy, volume, p_old, R::PhaseThermalMode::Equilibrium),
        std::invalid_argument);
    EXPECT_DOUBLE_EQ(before[0].moles[0], 1e20);
}
TEST(PressureConditionedThermalTest, RawPredecessorCreditFundsHighAndCorrectionOutgoingMaterialEvents)
{
    Fixture f;
    auto configuration = *f.configuration;
    auto partial = std::make_shared<const R::PartialMolarEnthalpyLaw>(
        R::PartialMolarEnthalpyLaw{{"funded raw ideal gas partials", 1, f.catalog->fingerprint()}, f.gas->bounds(),
            [](double t, double, std::span<const double>)
            { return R::PartialMolarEnthalpyPoint{{cp * t, cp * t}, {cp, cp}, {0, 0}}; }});
    configuration.phase_enthalpy = {partial, nullptr, nullptr};
    configuration.stages = {{"joint predecessor funding", R::InterphaseStageKind::Material,
        {{44, 0, 1}, {44, 0, 2}}, {}}};
    const auto shared = std::make_shared<const R::InterphaseConfiguration>(configuration);
    const std::vector<R::PhaseThermalState> before{
        {f.gas, {1e20, 0}, p_old, 1e20 * cv * T0, T0}, {f.gas, {0, 0}, p_old, 0, 0},
        {f.gas, {0, 0}, p_old, 0, 0}};
    std::vector<std::vector<std::array<long double, 2>>> raw(3, std::vector<std::array<long double, 2>>(2));
    raw[0][0] = {1e20, 1};
    EXPECT_THROW(
        (void) R::compile_interphase_plan(shared, before, {{1e20, 1}}, {{}, {}, {}}, {}), std::invalid_argument);
    const auto plan = R::compile_interphase_plan(shared, before, {{1e20, 1}}, {{}, {}, {}}, {}, raw);
    EXPECT_EQ(plan.final_moles, std::vector<std::vector<double>>({{0, 0}, {1e20, 0}, {1, 0}}));
    auto templates = before;
    for (std::size_t a = 0; a < templates.size(); ++a)
        templates[a].moles = plan.final_moles[a];
    const std::vector<double> energy{1e20 * cv * T0, 0, 0},
        volume{1e20 * gas_constant * T0 / p_old, 0, 0};
    const auto evaluated = R::evaluate_pressure_conditioned_thermal(
        plan, templates, energy, volume, p_old, R::PhaseThermalMode::Equilibrium);
    EXPECT_DOUBLE_EQ(evaluated.phases[2].moles[0], 1);
    EXPECT_EQ(evaluated.material_events.size(), 2u);
    EXPECT_EQ(plan.raw_pre_moles, raw);
    const auto bounds = R::interphase_pressure_bounds(plan, templates);
    EXPECT_LE(bounds.lower, p_old);
    EXPECT_GE(bounds.upper, p_old);
    auto malformed = raw;
    malformed[0][0] = {2e20, 0};
    EXPECT_THROW((void) R::compile_interphase_plan(shared, before, {{0, 0}}, {{}, {}, {}}, {}, malformed),
        std::invalid_argument);
}

struct CapillaryReplayCase
{
    struct GasBinding
    {
        enum class Role
        {
            DispersedGas
        };
        Role role = Role::DispersedGas;
        std::string identity = "bubbles";
    };
    static constexpr double pressure = 90000, temperature = 360, gas_R = 8, gas_cv = 20, liquid_cv = 80,
                            covolume = 1e-4, liquid_v = .001, mass_scale = .125, sigma0 = 2000, sigma_T = 2;
    static constexpr auto dissolved = R::SpeciesPhase::Dissolved;
    static constexpr auto atoms = std::array{R::QbmmAtom{2, 1}, R::QbmmAtom{1, 2}};
    static constexpr R::QbmmShapeState shape{6, 10};
    static constexpr double count = 3, gas_moles = .5, liquid_moles = 3;
    const double shift;
    const std::shared_ptr<const R::SpeciesCatalog> catalog = std::make_shared<const R::SpeciesCatalog>(
        std::vector<R::SpeciesDefinition>{{1, "soluble", 1, {{"X", 1}}, {dissolved, R::SpeciesPhase::Dispersed}}});
    const std::shared_ptr<const R::QbmmPopulationSchema> schema = std::make_shared<const R::QbmmPopulationSchema>(
        catalog, catalog->fingerprint(), "bubbles", GasBinding{}, mass_scale, std::vector<R::QbmmMassFraction>{{1, 1}});
    const std::shared_ptr<const R::SurfaceTensionLaw> surface = std::make_shared<const R::SurfaceTensionLaw>(
        "linear-sigma", 1, 200, 1200, false, [](double t) { return R::SurfaceTensionPoint{sigma(t), sigma_T}; });
    std::array<R::PhaseThermalState, 2> before;
    std::array<double, 2> energy, volumes;
    std::vector<std::shared_ptr<const R::PartialMolarEnthalpyLaw>> partials;

    static double sigma(double t) { return sigma0 + sigma_T * (t - temperature); }
    static double h(double t, double p) { return (gas_cv + gas_R) * t + covolume * p; }
    double u(double t, double p) const { return gas_cv * t + gas_R * t * shift / (p + shift); }

    struct Bubble
    {
        double q, volume, area;
    };
    Bubble bubble(double m, double t, double p) const
    {
        // Independent radius-space root: the EOS volumes at infinite internal pressure
        // and at carrier pressure bound the physical radius.
        const auto radius = [](double v) { return std::cbrt(3 * v / (4 * std::numbers::pi)); };
        const auto volume = [](double r) { return (4 * std::numbers::pi / 3) * r * r * r; };
        double lo = radius(m * covolume), hi = radius(m * (covolume + gas_R * t / (p + shift)));
        for (int i = 0; i < 80; ++i)
        {
            const auto r = std::midpoint(lo, hi);
            const auto q = p + 2 * sigma(t) / r;
            if (volume(r) < m * (covolume + gas_R * t / (q + shift)))
                lo = r;
            else
                hi = r;
        }
        const auto r = std::midpoint(lo, hi);
        return {p + 2 * sigma(t) / r, volume(r), 4 * std::numbers::pi * r * r};
    }

    explicit CapillaryReplayCase(double pressure_shift, double maximum_gas_pressure = 1e6) : shift(pressure_shift)
    {
        const R::ThermodynamicBounds liquid_bounds{200, 1200, 10000, 1e6},
            gas_bounds{200, 1200, 100000, maximum_gas_pressure};
        const auto liquid = std::make_shared<const R::MixtureThermodynamics>(catalog, liquid_bounds, R::EOSKind::Liquid,
            [](double t, double p, std::span<const double>)
            {
                return R::MixtureThermodynamicPoint{
                    1 / liquid_v, liquid_cv * t, liquid_cv * t + liquid_v * p, liquid_cv, 0, 0, 0, {}, {}, .001, .1};
            });
        const auto gas = std::make_shared<const R::MixtureThermodynamics>(catalog, gas_bounds, R::EOSKind::Gas,
            [pressure_shift](double t, double p, std::span<const double>)
            {
                const double q = p + pressure_shift, v = covolume + gas_R * t / q, rho = 1 / v;
                const double cv_at_p = gas_cv + gas_R * pressure_shift / q;
                return R::MixtureThermodynamicPoint{rho, cv_at_p * t, h(t, p), cv_at_p,
                    -gas_R * t * pressure_shift / (q * q), -rho * rho * gas_R / q, rho * rho * gas_R * t / (q * q), {p},
                    {}, 1e-5 + p * 1e-11, .02};
            });
        energy = {liquid_cv * temperature * liquid_moles, 0};
        volumes = {liquid_v * liquid_moles, 0};
        for (const auto& atom : atoms)
        {
            const double mass = mass_scale * atom.mass_over_scale;
            const auto b = bubble(mass, temperature, pressure);
            energy[1] += atom.count * mass * u(temperature, b.q);
            volumes[1] += atom.count * b.volume;
        }
        before = {R::PhaseThermalState{liquid, {liquid_moles}, pressure, energy[0], temperature},
            R::PhaseThermalState{gas, {gas_moles}, pressure, energy[1], temperature}};
        partials = {
            std::make_shared<const R::PartialMolarEnthalpyLaw>(
                R::PartialMolarEnthalpyLaw{{"incompressible-h", 1, catalog->fingerprint()}, liquid_bounds,
                    [](double t, double p, std::span<const double>)
                    { return R::PartialMolarEnthalpyPoint{{liquid_cv * t + liquid_v * p}, {liquid_cv}, {liquid_v}}; }}),
            std::make_shared<const R::PartialMolarEnthalpyLaw>(R::PartialMolarEnthalpyLaw{
                {"Noble-Abel-h", 1, catalog->fingerprint()}, gas_bounds, [](double t, double p, std::span<const double>)
                { return R::PartialMolarEnthalpyPoint{{h(t, p)}, {gas_cv + gas_R}, {covolume}}; }})};
    }

    static R::QbmmQuadrature represented_donors()
    {
        const auto q = R::invert_qbmm_moments({count, gas_moles / mass_scale, shape.H2, shape.H3});
        if (q.active_atoms != atoms.size())
            throw std::runtime_error("Capillary replay fixture needs both represented donor nodes.");
        return q;
    }

    static R::QbmmResize resize_node(const R::QbmmQuadrature& q, size_t i, double destination)
    {
        const auto& atom = q.atoms[i];
        const double moles = mass_scale * atom.count * std::abs(destination - atom.mass_over_scale);
        return {i, atom.count, destination, internal(moles)};
    }

    static std::array<double, 2> disappearance_moles(const R::QbmmQuadrature& q)
    {
        const auto& large = q.atoms[1];
        const double large_moles = mass_scale * large.count * large.mass_over_scale;
        return {gas_moles - large_moles, large_moles};
    }

    R::FrozenInterphasePlan freeze(std::vector<R::QbmmPopulationEvent> operations, bool paired, bool sequential) const
    {
        R::CellSpeciesState stock(*catalog);
        stock.set_amount(*catalog, 1, dissolved, liquid_moles);
        stock.dispersedPopulations = {{schema->population(), {gas_moles}}};
        const R::QbmmCellView view{schema->population(), catalog->fingerprint(), stock.dispersedPopulations[0].amounts,
            count, shape, schema->fingerprint()};
        const auto advanced =
            R::advance_qbmm_population(*schema, stock, view, {schema->fingerprint(), 0, .125, std::move(operations)});
        if (!advanced.endpoint)
            throw std::runtime_error(advanced.diagnostic);
        const auto& endpoint = *advanced.endpoint;
        R::FrozenMaterialSourceTail tail;
        R::FrozenMaterialSourceTail::Substep packets;
        R::FrozenCapillaryStep step{0, sequential ? std::optional<size_t>(0) : std::nullopt,
            {{1, endpoint.count, endpoint.shape, endpoint.receipts}}, {}};
        R::InterphaseConfiguration configuration{
            {"capillary-replay", 1, catalog->fingerprint()}, {}, partials, nullptr};
        std::vector<std::vector<double>> amounts;
        if (paired)
        {
            configuration.stages.push_back(
                {"gas-liquid", R::InterphaseStageKind::Material, {{1, 1, 0}, {1, 0, 1}}, {}});
            tail.paired_stage = 0;
            packets.paired_amounts.resize(2);
            amounts = {{0, 0}};
        }
        for (size_t i = 0; i < endpoint.receipts.size(); ++i)
            for (size_t k = 0; k < endpoint.receipts[i].transfers.size(); ++k)
            {
                const auto& transfer = endpoint.receipts[i].transfers[k];
                const double amount = transfer.transfer.moles[0];
                if (const auto* external = std::get_if<R::QbmmReservoirExchange>(&transfer.transfer.counterpart))
                    packets.reservoirs.push_back({1, {transfer.into_family ? amount : -amount}, external->energy_j});
                else
                {
                    const size_t slot = transfer.into_family ? 1 : 0;
                    auto& row = packets.paired_amounts.at(slot);
                    step.allocations.push_back({slot, row.size(), 0, i, k});
                    row.push_back(amount);
                    amounts[0][slot] += amount;
                }
            }
        if (sequential)
            tail.substeps.push_back(std::move(packets));
        else
        {
            tail.paired_amounts = std::move(packets.paired_amounts);
            tail.reservoirs = std::move(packets.reservoirs);
        }
        const std::vector<std::vector<std::array<long double, 2>>> raw{{{liquid_moles, 0}}, {{gas_moles, 0}}};
        auto plan = R::compile_interphase_plan(std::make_shared<const R::InterphaseConfiguration>(configuration),
            before, std::move(amounts), {{}, {}}, {}, raw, std::move(tail));
        plan.capillary.emplace(R::FrozenCapillaryReplay{
            {std::nullopt, R::FrozenCapillaryFamily{schema, surface, count, shape}}, {std::move(step)}});
        return plan;
    }

    R::PressureConditionedThermalEvaluation evaluate(const R::FrozenInterphasePlan& plan, double p,
        R::PhaseThermalMode mode = R::PhaseThermalMode::SeparatePhaseTemperatures) const
    {
        auto final = before;
        for (size_t a = 0; a < final.size(); ++a)
            final[a].moles = plan.final_moles[a];
        return R::evaluate_pressure_conditioned_thermal(plan, final, energy, volumes, p, mode);
    }

    static R::QbmmMaterialTransfer internal(double amount) { return {R::QbmmPhaseExchange{dissolved}, {amount}}; }
};

TEST(PressureConditionedThermalTest, CapillaryNonidealNodeTransfersUsePredecessorAndUncompressedProductPressures)
{
    SIMPLEFLUID_REQUIRE_EXTENDED_LONG_DOUBLE_TEST();
    using F = CapillaryReplayCase;
    for (double shift : {0., 50000.})
    {
        SCOPED_TRACE(shift);
        F f(shift);
        const auto q = F::represented_donors();
        const auto& small = q.atoms[0];
        const double partial_count = small.count / 2;
        auto plan = f.freeze({{"shrink", 1,
                                  R::QbmmResize{0, partial_count, .5,
                                      F::internal(F::mass_scale * partial_count * (small.mass_over_scale - .5))}},
                                 {"grow", 1, F::resize_node(q, 1, 3)}},
            true, false);
        const auto bounds = R::interphase_pressure_bounds(plan, f.before);
        EXPECT_LT(bounds.lower, F::pressure);
        EXPECT_LT(F::pressure, f.before[1].thermodynamics->bounds().minimum_pressure);
        for (auto mode : {R::PhaseThermalMode::SeparatePhaseTemperatures, R::PhaseThermalMode::Equilibrium})
        {
            const auto value = f.evaluate(plan, F::pressure, mode);
            constexpr double dp = .5;
            const auto low = f.evaluate(plan, F::pressure - dp, mode), high = f.evaluate(plan, F::pressure + dp, mode);
            ASSERT_EQ(value.material_events.size(), 2u);
            const auto& outgoing = value.material_events[0];
            const auto& incoming = value.material_events[1];
            ASSERT_TRUE(outgoing.donor_node);
            ASSERT_TRUE(incoming.product_node);
            ASSERT_TRUE(low.material_events[0].donor_node && high.material_events[0].donor_node);
            ASSERT_TRUE(low.material_events[1].product_node && high.material_events[1].product_node);
            const auto donor = f.bubble(F::mass_scale, F::temperature, F::pressure);
            const auto product = f.bubble(3 * F::mass_scale, value.phases[1].temperature, F::pressure);
            EXPECT_NEAR(outgoing.donor_node->absolute_pressure, donor.q, 1e-8);
            EXPECT_NEAR(incoming.product_node->absolute_pressure, product.q, 1e-8);
            EXPECT_NEAR(outgoing.carried_energy, .0625 * F::h(F::temperature, donor.q), 1e-10);
            EXPECT_NEAR(
                incoming.carried_energy, .125 * (F::liquid_cv * F::temperature + F::liquid_v * F::pressure), 1e-10);
            EXPECT_NEAR(incoming.product_node->molar_enthalpy, F::h(value.phases[1].temperature, product.q), 1e-9);
            EXPECT_NEAR(value.volume_pressure_derivative, (high.total_volume - low.total_volume) / (2 * dp), 1e-13);
            for (size_t j = 0; j < value.anchors.size(); ++j)
                for (size_t a = 0; a < value.phases.size(); ++a)
                    EXPECT_NEAR(value.anchors[j].temperature_pressure_derivative[a],
                        (high.anchors[j].temperature[a] - low.anchors[j].temperature[a]) / (2 * dp), 1e-10);
            for (size_t j = 0; j < 2; ++j)
            {
                const auto& lo = low.material_events[j];
                const auto& hi = high.material_events[j];
                EXPECT_NEAR(value.material_events[j].carried_energy_pressure_derivative,
                    (hi.carried_energy - lo.carried_energy) / (2 * dp), 1e-9);
                const auto& node = j == 0 ? value.material_events[j].donor_node : value.material_events[j].product_node;
                const auto& lo_node = j == 0 ? lo.donor_node : lo.product_node;
                const auto& hi_node = j == 0 ? hi.donor_node : hi.product_node;
                EXPECT_NEAR(node->pressure_carrier_derivative,
                    (hi_node->absolute_pressure - lo_node->absolute_pressure) / (2 * dp), 1e-8);
                EXPECT_NEAR(node->molar_enthalpy_carrier_derivative,
                    (hi_node->molar_enthalpy - lo_node->molar_enthalpy) / (2 * dp), 1e-8);
            }
            EXPECT_NEAR(value.phases[0].internal_energy + value.phases[1].internal_energy - f.energy[0] - f.energy[1],
                value.pressure_work, 1e-9);
        }
    }
}

TEST(PressureConditionedThermalTest, CapillaryCompleteDisappearanceRedistributesOnlyAnalyticSignedResidual)
{
    SIMPLEFLUID_REQUIRE_EXTENDED_LONG_DOUBLE_TEST();
    using F = CapillaryReplayCase;
    F f(50000);
    const auto q = F::represented_donors();
    const auto moles = F::disappearance_moles(q);
    auto plan = f.freeze({{"dissolve-small", 1, R::QbmmDisappearance{0, q.atoms[0].count, F::internal(moles[0])}},
                             {"dissolve-large", 1, R::QbmmDisappearance{1, q.atoms[1].count, F::internal(moles[1])}}},
        true, true);
    const auto result = f.evaluate(plan, F::pressure);
    constexpr double dp = .5;
    const auto low = f.evaluate(plan, F::pressure - dp), high = f.evaluate(plan, F::pressure + dp);
    ASSERT_EQ(result.capillary_redistribution.size(), F::atoms.size());
    EXPECT_EQ(result.phases[1].moles, std::vector<double>{0.});
    EXPECT_EQ(result.phases[1].internal_energy, 0);
    EXPECT_EQ(result.phases[1].temperature, 0);
    EXPECT_EQ(result.volumes[1], 0);
    double redistributed = 0;
    for (size_t i = 0; i < F::atoms.size(); ++i)
    {
        const auto atom = F::atoms[i];
        const auto donor = f.bubble(atom.mass_over_scale * F::mass_scale, F::temperature, F::pressure);
        const double gamma = -(2. / 3.) * F::sigma0 * donor.area * atom.count;
        const auto& receipt = result.capillary_redistribution[i];
        EXPECT_EQ(receipt.atom, i);
        EXPECT_EQ(receipt.substep, 0);
        EXPECT_EQ(receipt.donor, 1);
        EXPECT_EQ(receipt.recipient, 0);
        EXPECT_NEAR(receipt.signed_energy, gamma, 1e-12);
        EXPECT_NEAR(receipt.signed_energy_pressure_derivative,
            (high.capillary_redistribution[i].signed_energy - low.capillary_redistribution[i].signed_energy) / (2 * dp),
            1e-10);
        redistributed += gamma;
    }
    EXPECT_NEAR(result.raw_capillary_redistribution[0], redistributed, 1e-12);
    EXPECT_NEAR(result.raw_capillary_redistribution[1], -redistributed, 1e-12);
    EXPECT_NEAR(result.applied_phase_energy[0], f.energy[1] + F::pressure * f.volumes[1], 1e-10);
    EXPECT_NEAR(result.applied_phase_energy[0] + result.applied_phase_energy[1], 0, 1e-12);
}

TEST(PressureConditionedThermalTest, CapillaryCompleteExternalDisappearanceRequiresDeclaredEnergyToCloseDonor)
{
    SIMPLEFLUID_REQUIRE_EXTENDED_LONG_DOUBLE_TEST();
    using F = CapillaryReplayCase;
    F f(50000);
    const auto q = F::represented_donors();
    const auto moles = F::disappearance_moles(q);
    const auto plan = [&](double escaped_energy)
    {
        return f.freeze({{"escape-small", 1,
                             R::QbmmDisappearance{0, q.atoms[0].count,
                                 {R::QbmmReservoirExchange{"outside", -.5 * escaped_energy}, {moles[0]}}}},
                            {"escape-large", 1,
                                R::QbmmDisappearance{1, q.atoms[1].count,
                                    {R::QbmmReservoirExchange{"outside", -.5 * escaped_energy}, {moles[1]}}}}},
            false, true);
    };
    const double escaped_energy = f.energy[1] + F::pressure * f.volumes[1];
    const auto result = f.evaluate(plan(escaped_energy), F::pressure);
    EXPECT_EQ(result.phases[1].internal_energy, 0);
    EXPECT_EQ(result.volumes[1], 0);
    EXPECT_EQ(result.applied_phase_energy[0], 0);
    EXPECT_NEAR(result.applied_phase_energy[1], -escaped_energy, 1e-12 * escaped_energy);
    EXPECT_TRUE(result.capillary_redistribution.empty());
    EXPECT_THROW((void) f.evaluate(plan(escaped_energy + .01), F::pressure), R::ThermalCaloricRangeError);
}

TEST(PressureConditionedThermalTest, CapillaryTopologyOnlyAnchorChangesVolumeWithoutMaterialPackets)
{
    using F = CapillaryReplayCase;
    F f(50000);
    for (const bool sequential : {false, true})
    {
        auto plan = f.freeze({{"breakup", 1, R::QbmmBreakup{1, .5, {{2, 1}}}}}, false, sequential);
        const auto result = f.evaluate(plan, F::pressure);
        ASSERT_EQ(result.anchors.size(), 2u);
        EXPECT_TRUE(result.material_events.empty());
        EXPECT_TRUE(result.capillary_redistribution.empty());
        EXPECT_EQ(result.phases[1].moles, f.before[1].moles);
        const double t = result.phases[1].temperature;
        const auto small = f.bubble(F::mass_scale, t, F::pressure);
        const auto large = f.bubble(2 * F::mass_scale, t, F::pressure);
        EXPECT_NEAR(result.volumes[1], 3 * small.volume + .5 * large.volume, 1e-14);
        EXPECT_GT(std::abs(result.volumes[1] - f.volumes[1]), 1e-6);
        EXPECT_NEAR(result.phases[1].internal_energy - f.energy[1], result.pressure_work, 1e-11);
    }
}

TEST(PressureConditionedThermalTest, CapillaryRejectsInfeasibleDaughterHiddenByMomentCompression)
{
    using F = CapillaryReplayCase;
    constexpr double maximum_gas_pressure = 180000;
    constexpr double small_daughter = 1. / 1024.;
    F f(50000, maximum_gas_pressure);
    auto plan = f.freeze(
        {{"breakup", 1, R::QbmmBreakup{1, .125, {{1, small_daughter}, {1, 2 - small_daughter}}}}}, false, false);
    const auto& endpoint = plan.capillary->steps[0].endpoints[0];
    const auto& final_moles = plan.final_moles[1];
    const R::QbmmCellView view{f.schema->population(), f.catalog->fingerprint(), final_moles, endpoint.count,
        endpoint.shape, f.schema->fingerprint()};
    const auto family = R::solve_qbmm_capillary_family(
        *f.schema, view, *f.before[1].thermodynamics, *f.surface, F::temperature, F::pressure);
    EXPECT_EQ(family.active_atoms, 2);
    EXPECT_GT(f.bubble(F::mass_scale * small_daughter, F::temperature, F::pressure).q, maximum_gas_pressure);
    EXPECT_THROW((void) f.evaluate(plan, F::pressure), R::ThermalCaloricRangeError);
}

} // namespace
