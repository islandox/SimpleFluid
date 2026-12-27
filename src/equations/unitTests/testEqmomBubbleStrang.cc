#include "equations/EqmomBubbleInteractions.hh"

#include "MoM/EqmomThermalReplay.hh"
#include "equations/Celata2007Slip.hh"
#include "materials/PartialMolarEnthalpy.hh"
#include "utils/CompensatedSum.hh"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>

namespace SimpleFluid::Reacting
{
namespace
{
using std::numbers::pi;
using Phase = SpeciesPhase;
using Sum = detail::CompensatedSum<double>;
constexpr double molar_mass = .002, pressure = 1.e5, temperature = 320., sigma = .07, gas_constant = 8.31446261815324;
constexpr double rho = 1546., viscosity = .00244, gravity = 9.81, cv = 20.4, cp = 4000.;
constexpr double dissolved = 2., volume = dissolved * molar_mass / rho;
constexpr double roundoff = 4096. * std::numeric_limits<double>::epsilon();

struct Gas
{
    enum class Role
    {
        DispersedGas
    } role = Role::DispersedGas;
    std::string identity = "hydrogen";
};

double hydrogen_mass(double d)
{
    return pi / 6. * d * d * (pressure * d + 4. * sigma) * molar_mass / (gas_constant * temperature);
}

double diameter(double kg)
{
    double lo = 0., hi = std::cbrt(6. * kg * gas_constant * temperature / (pi * pressure * molar_mass));
    for (int i = 0; i < 64; ++i)
    {
        const double middle = std::midpoint(lo, hi);
        if (hydrogen_mass(middle) < kg)
            lo = middle;
        else
            hi = middle;
    }
    return std::midpoint(lo, hi);
}

EqmomPopulationSchema family()
{
    const auto catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{7, "H2", molar_mass, {{"H", 2}}, {Phase::Dispersed, Phase::Dissolved}}});
    std::vector<EqmomSegmentSpec> cuts;
    double lower = hydrogen_mass(.1e-6);
    constexpr auto cubic = EqmomCoordinateKind::CubeRootPhysicalMass;
    for (double d : {2.e-6, 10.e-6, 50.e-6})
    {
        cuts.push_back({lower, hydrogen_mass(d), EqmomKernelKind::Beta, 1, 4, 0, cubic});
        lower = hydrogen_mass(d);
    }
    cuts.push_back({lower, std::numeric_limits<double>::infinity(), EqmomKernelKind::ShiftedGamma, 2, 4, 0, cubic});
    return {catalog, catalog->fingerprint(), "hydrogen", Gas{}, hydrogen_mass(1.e-6), {{7, 1.}},
        make_eqmom_overlapping_segments(cuts, {.75, .75, .75}), EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum,
        EqmomUpperBoundaryPolicy::Unbounded,
        {.inversion = EqmomInversionVersion::StrictCentered, .packing = EqmomPackingVersion::NativeCubicBeta1}};
}

EqmomBubbleProperties properties()
{
    return {.rho_l = rho,
        .mu_l = viscosity,
        .sigma = sigma,
        .gravity_m_per_s2 = gravity,
        .shear_per_s = 50.,
        .dissipation_m2_per_s3 = 1.e-6,
        .diameter_m = diameter,
        .rise_speed_m_per_s =
            [](double d)
        {
            const double gas_density = hydrogen_mass(d) / (pi / 6. * d * d * d);
            return evaluate_celata2007_slip(
                .5 * d, rho, gas_density, viscosity, sigma, {.gravity_m_per_s2 = {0., 0., -gravity}})
                .speed;
        },
        .maximum_rise_speed_m_per_s = .01};
}

void check_energy(const EqmomPopulationSchema& schema, const EqmomPopulationAdvance& result, double gas_moles)
{
    constexpr ThermodynamicBounds bounds{250., 400., 1.e4, 1.e10};
    const auto catalog = std::make_shared<const SpeciesCatalog>(schema.catalog());
    const auto gas = make_ideal_gas_mixture(catalog, {{cv, temperature, cv * temperature}}, bounds);
    const auto liquid = make_linear_compressible_mixture_liquid(catalog, bounds, [](std::span<const double>)
        { return LinearCompressibleMixtureLiquid{temperature, pressure, rho, cp, 0., 0., cp * temperature}; });
    const PartialMolarEnthalpyLaw gas_h{{"ideal hydrogen", 1, catalog->fingerprint()}, bounds,
        [](double t, double, std::span<const double>)
        { return PartialMolarEnthalpyPoint{{(cv + gas_constant) * t}, {cv + gas_constant}, {0.}}; }};
    const PartialMolarEnthalpyLaw liquid_h{{"liquid", 1, catalog->fingerprint()}, bounds,
        [](double t, double p, std::span<const double>)
        {
            return PartialMolarEnthalpyPoint{{molar_mass * (cp * t + p / rho)}, {molar_mass * cp}, {molar_mass / rho}};
        }};
    const std::array bindings{EqmomThermalCounterpartBinding{EqmomPhaseExchange::Dissolved, 0, &liquid_h}};
    const std::array phases{PhaseThermalState{liquid, {dissolved}, pressure}};
    const SurfaceTensionLaw tension{
        "constant", 1, 250., 400., false, [](double) { return SurfaceTensionPoint{sigma, 0.}; }};
    const EqmomThermalReplayConfig config{schema, *gas, tension, gas_h, bindings, {}, {}, {true, true},
        QbmmCapillaryEnergyBasis::MechanicalGasInternalEnergy};
    const auto& pre = result.replay.front()->predecessor_moments;
    const auto initial = build_eqmom_quadrature(schema, pre, invert_eqmom_moments(schema, pre));
    const auto& end = *result.endpoint;
    const auto& final_moles = end.species.dispersedPopulations.front().amounts;
    const std::array stock{gas_moles};
    const double energy = (gas_moles * cv + dissolved * molar_mass * cp) * temperature;
    double work_volume = volume;
    for (const auto& node : initial.points)
        work_volume += pi / 6. * node.weight * std::pow(diameter(node.physical_mass_kg), 3);
    const EqmomCellThermalInput input{{pre.moments.front(), stock, pre, initial},
        {end.population.number, final_moles, end.moments, end.quadrature}, phases, result.replay, energy, work_volume,
        {}};
    const auto replay = evaluate_eqmom_thermal_replay(config, input, pressure);
    ASSERT_EQ(replay.anchors.size(), 3u);
    EXPECT_NEAR(replay.anchors.front().temperature_K, temperature, 2.e-10 * temperature);
    const auto& final = replay.final;
    const double final_dissolved = end.species.amount(*catalog, 7, Phase::Dissolved);
    EXPECT_NEAR(final.phases.front().moles.front(), final_dissolved, roundoff * dissolved);
    EXPECT_NEAR(final.family.total_mass_kg, final_moles[0] * molar_mass, roundoff * final_moles[0] * molar_mass);
    const double actual_energy = (final_moles[0] * cv + final_dissolved * molar_mass * cp) * final.temperature_K;
    EXPECT_NEAR(actual_energy + pressure * (final.total_volume_m3 - work_volume), energy, 2.e-10 * energy);
    EXPECT_EQ(replay.external_energy_J, 0.);
    for (const auto& exchange : replay.materials)
        EXPECT_EQ(exchange.family_energy_J, -exchange.counterpart_energy_J);
}

void advance_hydrogen(EqmomBreakupModel model)
{
    const auto schema = family();
    const double count = 1.e7, kg = hydrogen_mass(1.3e-6) * count, moles = kg / molar_mass;
    CellSpeciesState species(schema.catalog());
    species.dispersedPopulations = {{schema.population(), {moles}}};
    species.set_amount(schema.catalog(), 7, Phase::Dissolved, dissolved);
    EqmomPopulationState population{count, eqmom_initialize_monodisperse(schema, count, std::array{moles})};
    const auto local = properties();
    EqmomEventBatch events;
    events.family_fingerprint = schema.fingerprint();
    events.bulk_volume_m3 = volume;
    events.duration_s = .001;
    events.collision_measure = EqmomCollisionMeasure::Secondary;
    events.coalescence = make_eqmom_coalescence_law(schema, std::array{count, 0., 0., 0.}, local);
    // Lower the onset for this manufactured active breakup case, keeping the physical rate law.
    events.breakup = make_eqmom_breakup_law(schema, local, {.model = model, .critical_ca = 1.e-7});
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    events.film = EqmomImplicitFilm{7, volume, [](const EqmomSecondaryPoint& point, auto)
        {
            const double d = diameter(point.physical_mass_kg);
            return EqmomFilmValues{1.e-6, pi * d * d, dissolved / volume - 100.};
        }};
    const auto result = advance_eqmom_population(schema, species, population, events);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    ASSERT_EQ(result.replay.size(), 3u);
    const auto& end = *result.endpoint;
    EXPECT_GT(end.moments.segment(schema, 1).front(), 0.);
    const double final_moles = end.species.dispersedPopulations.front().amounts[0];
    EXPECT_GT(final_moles, moles);
    EXPECT_NEAR(final_moles + end.species.amount(schema.catalog(), 7, Phase::Dissolved), moles + dissolved,
        roundoff * dissolved);
    Sum expected;
    expected += count;
    for (std::size_t i = 0; i < 3; ++i)
    {
        const auto& stage = *result.replay[i];
        if (i)
            EXPECT_EQ(stage.predecessor_moments, result.replay[i - 1]->successor_moments);
        if (i != 1)
        {
            EXPECT_GT(stage.coalescence_count, 0.);
            if (model == EqmomBreakupModel::None)
                EXPECT_EQ(stage.breakup_count, 0.);
            else
                EXPECT_GT(stage.breakup_count, 0.);
        }
        // Contract the native (N, M1, Z) blocks independently of the
        // species ledger. This trajectory stays below the Gamma tail.
        const auto& moments = stage.successor_moments;
        EXPECT_EQ(moments.segment(schema, 3).front(), 0.);
        Sum physical;
        for (std::size_t r = 0; r < 3; ++r)
        {
            const auto block = moments.segment(schema, r);
            const auto& segment = schema.segments()[r];
            const double b = std::cbrt(segment.lower_mass_kg);
            const double a = std::cbrt(segment.upper_mass_kg) - b;
            physical += segment.lower_mass_kg * block[0];
            physical += 3. * b * b * a * block[1];
            physical += (3. * b + a) * a * a * block[2];
        }
        const double expected_kg = i == 0 ? kg : final_moles * molar_mass;
        EXPECT_NEAR(physical.value(), expected_kg, roundoff * expected_kg);
        expected += stage.breakup_count;
        expected += -stage.coalescence_count;
        for (std::size_t j = 0; j < schema.total_moment_width(); ++j)
        {
            const double before = stage.predecessor_moments.moments[j], after = stage.successor_moments.moments[j];
            EXPECT_NEAR(before + stage.signed_moment_change.moments[j], after, roundoff * std::max(before, after));
        }
        for (const auto& a : stage.allocations)
        {
            if (a.kind == EqmomAllocationKind::Breakup)
                EXPECT_EQ(a.product_mass_kg + a.second_product_mass_kg, a.donor_mass_kg);
            if (a.kind == EqmomAllocationKind::Coalescence)
                EXPECT_EQ(a.product_mass_kg, a.donor_mass_kg + a.second_donor_mass_kg);
        }
    }
    EXPECT_NEAR(expected.value(), end.population.number, roundoff * count);
    check_energy(schema, result, moles);
}

TEST(EqmomBubbleStrangTest, HydrogenFilmAndRigidDrainage)
{
    advance_hydrogen(EqmomBreakupModel::None);
}
TEST(EqmomBubbleStrangTest, HydrogenFilmRigidDrainageAndBreakup)
{
    advance_hydrogen(EqmomBreakupModel::CapillaryWeber);
}

EqmomPopulationSchema bounded_and_tail()
{
    const auto catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{7, "H2", 1., {{"H", 2}}, {Phase::Dispersed, Phase::Dissolved}}});
    return {catalog, catalog->fingerprint(), "hydrogen", Gas{}, 1., {{7, 1.}},
        {{0., 1., EqmomKernelKind::Beta, 1, 2},
            {1., std::numeric_limits<double>::infinity(), EqmomKernelKind::ShiftedGamma, 1, 2}}};
}

TEST(EqmomBubbleStrangTest, ContinuousPairRuleRecoversBothNonlinearMarginals)
{
    const auto schema = bounded_and_tail();
    // With immediate rupture and d(x)=1 mm*(1+x²), a two-node secondary
    // partner would miss the sixth moment of this uniform donor.
    const EqmomBubbleProperties p{.rho_l = rho,
        .mu_l = viscosity,
        .sigma = sigma,
        .shear_per_s = 1.,
        .diameter_m = [](double x) { return .001 * (1. + x * x); },
        .rise_speed_m_per_s = [](double) { return 0.; }};
    constexpr double n = 1.e6;
    const EqmomExpandedMoments uniform{{n, n / 2., n / 3., 0., 0., 0.}};
    CellSpeciesState species(schema.catalog());
    species.dispersedPopulations = {{schema.population(), {n / 2.}}};
    EqmomPopulationState population{n, eqmom_pack_moments(schema, n, std::array{n / 2.}, uniform)};
    EqmomEventBatch batch;
    batch.family_fingerprint = schema.fingerprint();
    batch.duration_s = 1.;
    batch.coalescence = make_eqmom_coalescence_law(schema, std::array{n, 0.}, p, {.hamaker_J = 1.e-7});
    const auto result = advance_eqmom_population(schema, species, population, batch);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    // E[(a(X)+a(Y))³] = 2 E[a³]+6 E[a²] E[a] for independent U(0,1).
    constexpr double first = 1. + 1. / 3., second = 1. + 2. / 3. + 1. / 5., third = 1. + 1. + 3. / 5. + 1. / 7.;
    constexpr double merged = .5 * n * n * 1.e-9 / 6. * (2. * third + 6. * second * first);
    EXPECT_NEAR(result.replay.front()->coalescence_count, merged, roundoff * merged);
    EXPECT_NEAR(result.endpoint->population.number, n - merged, roundoff * n);
    EXPECT_EQ(result.endpoint->species.dispersedPopulations.front().amounts.front(), n / 2.);
    EXPECT_GT(result.endpoint->moments.segment(schema, 1).front(), 0.);
    const auto next = advance_eqmom_population(schema, result.endpoint->species, result.endpoint->population, batch);
    EXPECT_EQ(next.status, EqmomEventStatus::SupportViolation);
    EXPECT_FALSE(next.endpoint);
}

TEST(EqmomBubbleStrangTest, SecondaryFactorySharesPairRatesOnlyWithinTheFrozenRule)
{
    const auto schema = bounded_and_tail();
    // Count physical evaluations independently of the value returned by the law.
    const auto diameters = std::make_shared<std::atomic<std::size_t>>(0);
    const EqmomBubbleProperties p{.rho_l = rho,
        .mu_l = viscosity,
        .sigma = sigma,
        .shear_per_s = 1.,
        .diameter_m =
            [diameters](double x)
        {
            ++*diameters;
            return .001 * (1. + x * x);
        },
        .rise_speed_m_per_s = [](double) { return 0.; }};
    constexpr double n = 1.e6;
    const EqmomExpandedMoments uniform{{n, n / 2., n / 3., 0., 0., 0.}};
    CellSpeciesState species(schema.catalog());
    species.dispersedPopulations = {{schema.population(), {n / 2.}}};
    EqmomPopulationState initial{n, eqmom_pack_moments(schema, n, std::array{n / 2.}, uniform)};
    EqmomEventBatch batch;
    batch.family_fingerprint = schema.fingerprint();
    batch.duration_s = 1.;
    batch.collision_measure = EqmomCollisionMeasure::Secondary;
    batch.coalescence = make_eqmom_coalescence_law(schema, std::array{n, 0.}, p, {.hamaker_J = 1.e-7});
    const auto law = batch.coalescence;
    *diameters = 0;
    const auto frozen = advance_eqmom_population(schema, species, initial, batch);
    ASSERT_TRUE(frozen.accepted()) << frozen.diagnostic;
    const auto frozen_calls = diameters->load();

    // Uniform mass has the two Gauss nodes below. Immediate rupture gives K = (a+b)^3 / 6.
    double mergers = 0.;
    for (double x : {.5 - .5 / std::sqrt(3.), .5 + .5 / std::sqrt(3.)})
        for (double y : {.5 - .5 / std::sqrt(3.), .5 + .5 / std::sqrt(3.)})
            mergers += n * n / 8. * std::pow(.001 * (2. + x * x + y * y), 3) / 6.;
    ASSERT_EQ(frozen.replay.size(), 1u);
    EXPECT_NEAR(frozen.replay.front()->coalescence_count, mergers, roundoff * mergers);

    const auto calls = std::make_shared<std::atomic<std::size_t>>(0);
    batch.coalescence.kernel = [fn = law.kernel, calls](double x, double y)
    {
        ++*calls;
        return fn(x, y);
    };
    *diameters = 0;
    const auto wrapped = advance_eqmom_population(schema, species, initial, batch);
    ASSERT_TRUE(wrapped.accepted()) << wrapped.diagnostic;
    ASSERT_EQ(wrapped.replay.size(), 1u);
    // The opaque kernel is evaluated both ways for four marginal and three event pairs.
    EXPECT_EQ(calls->load(), 14u);
    if (std::fegetround() >= 0)
        EXPECT_LT(frozen_calls, diameters->load());
    EXPECT_EQ(frozen.endpoint->moments, wrapped.endpoint->moments);
    EXPECT_EQ(frozen.replay.front()->coalescence_count, wrapped.replay.front()->coalescence_count);

    batch.coalescence.kernel = [](double x, double y) { return x < y ? 1.e-12 : 0.; };
    const auto asymmetric = advance_eqmom_population(schema, species, initial, batch);
    EXPECT_EQ(asymmetric.status, EqmomEventStatus::InvalidInput);
    EXPECT_FALSE(asymmetric.endpoint);
    EXPECT_TRUE(asymmetric.replay.empty());

    // A new evaluation must apply the new certificate before publishing any events.
    batch.coalescence = law;
    batch.coalescence.segment_pair_bound = [](const auto&, std::size_t, std::size_t) { return 0.; };
    const auto rejected = advance_eqmom_population(schema, species, initial, batch);
    EXPECT_EQ(rejected.status, EqmomEventStatus::InvalidInput);
    EXPECT_FALSE(rejected.endpoint);
    EXPECT_TRUE(rejected.replay.empty());
}

TEST(EqmomBubbleStrangTest, NewTailAtPredictorOrBirthNeedsItsOwnCertificate)
{
    const auto schema = bounded_and_tail();
    const EqmomBubbleProperties p{.rho_l = rho,
        .mu_l = viscosity,
        .sigma = sigma,
        .shear_per_s = 1.,
        .diameter_m = [](double) { return .001; },
        .rise_speed_m_per_s = [](double) { return 0.; }};
    for (bool birth : {false, true})
    {
        SCOPED_TRACE(birth);
        CellSpeciesState species(schema.catalog());
        const double n = birth ? 0. : 1.e6, stock = n * .75;
        species.dispersedPopulations = {{schema.population(), {stock}}};
        species.set_amount(schema.catalog(), 7, Phase::Dissolved, 10.);
        const EqmomPopulationState population{n, eqmom_initialize_monodisperse(schema, n, std::array{stock})};
        EqmomEventBatch batch;
        batch.family_fingerprint = schema.fingerprint();
        batch.duration_s = 1.;
        batch.film = EqmomImplicitFilm{7, 1., [](const auto&, auto) { return EqmomFilmValues{}; }};
        if (birth)
            batch.birth_atoms = {{1., 1.5, EqmomPhaseExchange::Dissolved}};
        batch.coalescence = make_eqmom_coalescence_law(schema, std::array{n, 0.}, p, {.hamaker_J = 1.e-7});
        const auto failed = advance_eqmom_population(schema, species, population, batch);
        EXPECT_EQ(failed.status, EqmomEventStatus::SupportViolation) << failed.diagnostic;
        EXPECT_TRUE(failed.diagnostic.starts_with(birth ? "Last collision" : "First collision"));
        EXPECT_FALSE(failed.endpoint);
        EXPECT_TRUE(failed.replay.empty());
        auto certified = p;
        certified.maximum_diameter_m = .001;
        batch.coalescence = make_eqmom_coalescence_law(schema, std::array{n, 0.}, certified, {.hamaker_J = 1.e-7});
        const auto accepted = advance_eqmom_population(schema, species, population, batch);
        ASSERT_TRUE(accepted.accepted()) << accepted.diagnostic;
        EXPECT_GT(accepted.replay.back()->coalescence_count, 0.);
    }
}
} // namespace
} // namespace SimpleFluid::Reacting
