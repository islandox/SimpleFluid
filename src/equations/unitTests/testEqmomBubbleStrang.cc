#include "equations/EqmomBubbleInteractions.hh"

#include "MoM/EqmomThermalReplay.hh"
#include "MoM/unitTests/EqmomCoordinateFixtures.hh"
#include "equations/Celata2007Slip.hh"
#include "materials/PartialMolarEnthalpy.hh"
#include "utils/CompensatedSum.hh"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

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

// Contract the three cubic Beta1 blocks independently of the species ledger.
double beta_mass(const EqmomPopulationSchema& schema, const EqmomExpandedMoments& moments)
{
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
    return physical.value();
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
        const double expected_kg = i == 0 ? kg : final_moles * molar_mass;
        EXPECT_NEAR(beta_mass(schema, moments), expected_kg, roundoff * expected_kg);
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

TEST(EqmomBubbleStrangTest, CenteredFilmResolvesTheUpperEdgeAtTheBirthThreshold)
{
    constexpr auto cubic = EqmomCoordinateKind::CubeRootPhysicalMass;
    const auto base = family();
    const auto catalog = std::make_shared<const SpeciesCatalog>(base.catalog());
    const EqmomPopulationSchema schema{catalog, catalog->fingerprint(), base.population(), Gas{},
        2.1411969704311708e-21, {{7, 1.}},
        {{1.8667888253607224e-22, 4.7804686164174462e-18, EqmomKernelKind::Beta, 1, 4, 0, cubic},
            {2.0859589031446275e-18, 3.9345219113900975e-16, EqmomKernelKind::Beta, 1, 4, 0, cubic},
            {1.9664574287000397e-16, 4.4078864244546934e-14, EqmomKernelKind::Beta, 1, 4, 0, cubic},
            {2.1828076039362972e-14, std::numeric_limits<double>::infinity(), EqmomKernelKind::ShiftedGamma, 2, 4, 0,
                cubic}},
        base.lower_boundary_policy(), base.upper_boundary_policy(), base.closure_versions()};
    constexpr SpeciesId hydrogen = 7;
    constexpr double start_dissolved = 8.5879311403163976e-06, start_dispersed = 4.6059998613304551e-07;
    constexpr double number = 210933247.75940552;
    const EqmomExpandedMoments before{{9844824.3763597012, 9469200.332498882, 8796988.6278258301, 201088423.38304582,
        11873273.656651681, 298174.20000011084, 8.4337147538330554e-40, 4.6930675136094746e-42, 1.0301208664939518e-44,
        0., 0., 0., 0., 0.}};
    const EqmomPopulationState initial{number, eqmom_pack_moments(schema, number, std::array{start_dispersed}, before)};
    CellSpeciesState stocks(schema.catalog());
    stocks.dispersedPopulations = {{schema.population(), {start_dispersed}}};
    stocks.set_amount(schema.catalog(), hydrogen, Phase::Dissolved, start_dissolved);

    constexpr double duration = 2.4414062500810463e-08, liquid_volume = 4.1277320341677889e-07;
    constexpr double threshold = 21.90709456610038, maximum_half_birth_moles = 4.8368708840569777e-12;
    constexpr double diffusivity = 1.025127436102279e-08, density = 1512.1019018930031;
    constexpr double liquid_viscosity = 0.0023873834597070028, liquid_temperature = 333.86929738528801;
    constexpr double carrier_pressure = 132218.5340331496, tension = 0.07086698067959353;
    const double birth_pressure = threshold / 1.e-5;
    const double birth_radius = 2. * tension / (birth_pressure - carrier_pressure);
    const double birth_mass = molar_mass * (4. * std::numbers::pi / 3.) * birth_radius * birth_radius * birth_radius *
                              birth_pressure / (gas_constant * liquid_temperature);

    EqmomEventBatch events;
    events.family_fingerprint = schema.fingerprint();
    events.start_time_s = 0.023356201171874993;
    events.duration_s = duration;
    events.bulk_volume_m3 = 4.1948943844607342e-07;
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    events.birth_equilibrium_mol_per_m3 = threshold;
    events.birth_kernels.push_back(make_eqmom_beta_birth_for_mean_mass(schema,
        maximum_half_birth_moles * molar_mass / (.5 * duration * birth_mass), birth_mass,
        {EqmomBetaBirthWidthBasis::FractionOfNearestEndpointDistance, .01}, EqmomPhaseExchange::Dissolved));
    events.film = EqmomImplicitFilm{hydrogen, liquid_volume,
        eqmom_test::rigid_law(diffusivity, density, liquid_viscosity, liquid_temperature, carrier_pressure, tension)};
    events.collision_measure = EqmomCollisionMeasure::Secondary;
    // Bound differential rise with the spherical Stokes and deformation drag limits.
    constexpr double slip_tolerance = 1.e-10;
    constexpr double gas_factor = molar_mass / (gas_constant * liquid_temperature);
    constexpr double infinity = std::numeric_limits<double>::infinity();
    const auto outward = [](double x)
    { return std::nextafter(x * (1. + 128. * std::numeric_limits<double>::epsilon()), infinity); };
    const double stokes = outward((1. + slip_tolerance) * gravity * density / (18. * liquid_viscosity));
    constexpr double contrast = density - carrier_pressure * gas_factor;
    const double transition =
        outward(std::max(8. * tension * gas_factor / contrast, std::sqrt(8. * tension / (gravity * contrast))));
    const double acceleration = outward((1. + slip_tolerance) * gravity);
    const auto stokes_speed = [=](double d) { return outward(stokes * d * d); };
    const auto slip_bound = [=](double d)
    {
        if (d <= transition)
            return stokes_speed(d);
        return std::min(stokes_speed(d), std::max(stokes_speed(transition), outward(std::sqrt(acceleration * d))));
    };
    const double last_diameter = 2. * std::sqrt(std::numeric_limits<double>::max()) / std::sqrt(gravity);
    const EqmomBubbleProperties properties{.rho_l = density,
        .mu_l = liquid_viscosity,
        .sigma = tension,
        .gravity_m_per_s2 = gravity,
        .diameter_m =
            [](double kg)
        {
            const double target = kg / molar_mass * gas_constant * liquid_temperature / (4. * std::numbers::pi / 3.);
            const double upper = std::min(std::cbrt(target / carrier_pressure), std::sqrt(target / (2. * tension)));
            const auto root = BubbleGasPhysics::solve_bubble_radius(
                kg / molar_mass, carrier_pressure, tension, gas_constant, liquid_temperature, .5 * upper, 2. * upper);
            if (!root.converged)
                throw std::runtime_error("Capillary diameter solve did not converge.");
            const auto pv = [](double r) { return r * r * (carrier_pressure * r + 2. * tension); };
            double r = root.radius;
            r -= (pv(r) - target) / (r * (3. * carrier_pressure * r + 4. * tension));
            for (int i = 0; i < 16; ++i)
            {
                const double previous = std::nextafter(r, 0.);
                if (pv(r) < target)
                    r = std::nextafter(r, infinity);
                else if (pv(previous) >= target)
                    r = previous;
                else
                    return 2. * r;
            }
            throw std::runtime_error("Capillary diameter ordering did not resolve.");
        },
        .rise_speed_m_per_s =
            [](double d)
        {
            const double rho_g = (carrier_pressure + 4. * tension / d) * gas_factor;
            return evaluate_celata2007_slip(.5 * d, density, rho_g, liquid_viscosity, tension,
                {.gravity_m_per_s2 = {0., 0., -gravity}, .relative_tolerance = slip_tolerance})
                .speed;
        },
        .maximum_rise_speed_m_per_s =
            std::max(stokes_speed(transition), outward(std::sqrt(acceleration * last_diameter))),
        .rise_speed_ceiling_m_per_s = slip_bound};
    events.coalescence = make_eqmom_coalescence_law(schema,
        std::array{before.moments[0], before.moments[3], before.moments[6], before.moments[9]}, properties,
        {.measure = EqmomCollisionMeasure::Secondary});
    events.breakup = make_eqmom_breakup_law(schema, properties, {.model = EqmomBreakupModel::CapillaryWeber});
    // Cap the maximum active Weber ramp by one and bound u/d on each side of the drag transition.
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
    {
        const double upper = schema.segments()[r].upper_mass_kg;
        const double d = std::isfinite(upper) ? properties.diameter_m(upper) : infinity;
        const double rate =
            d <= transition ? stokes * d : std::max(stokes * transition, std::sqrt(acceleration / transition));
        auto& bound = events.breakup->support_bounds[r];
        bound = std::min(bound, outward(rate));
    }

    const EqmomSubstepControls controls{.source = {.minimum_overlap_transfer_mass_kg = 1.6605390671738466e-27},
        .relative_tolerance = .02,
        .absolute_moment_tolerance = 0.,
        .max_halvings = 0,
        .absolute_mass_tolerance_kg = 3.3210781343476932e-27};
    const auto full = advance_eqmom_population(schema, stocks, initial, events, controls.source);
    ASSERT_TRUE(full.accepted()) << full.diagnostic;
    const auto refined = advance_eqmom_population_substepped(schema, stocks, initial, events, controls);
    ASSERT_TRUE(refined.accepted()) << refined.diagnostic;
    EXPECT_EQ(refined.attempted_steps, 3u);
    EXPECT_EQ(refined.refinements, 0u);
    ASSERT_EQ(full.replay.size(), 3u);
    ASSERT_EQ(refined.replay.size(), 6u);
    constexpr double transfer_roundoff = 64. * std::numeric_limits<double>::epsilon();
    constexpr double packing_roundoff = 256. * std::numeric_limits<double>::epsilon();
    constexpr std::array stages{
        EqmomReplayStage::FirstCollision, EqmomReplayStage::FilmAndBirths, EqmomReplayStage::LastCollision};
    const auto check = [&](const EqmomPopulationAdvance& result)
    {
        ASSERT_TRUE(result.endpoint);
        const auto& end = *result.endpoint;
        Sum merged, transferred;
        for (std::size_t i = 0; i < result.replay.size(); ++i)
        {
            SCOPED_TRACE(i);
            const auto& record = *result.replay[i];
            const auto stage = stages[i % stages.size()];
            EXPECT_EQ(record.stage, stage);
            if (i)
                EXPECT_EQ(record.predecessor_moments, result.replay[i - 1]->successor_moments);
            for (std::size_t k = 0; k < schema.total_moment_width(); ++k)
            {
                SCOPED_TRACE(k);
                const double a = record.predecessor_moments.moments[k], b = record.successor_moments.moments[k];
                const double change = record.signed_moment_change.moments[k];
                EXPECT_NEAR(a + change, b, packing_roundoff * std::max(std::abs(a), std::abs(b)));
            }

            Sum stage_moles, stage_kg, gross_kg;
            if (stage == EqmomReplayStage::FilmAndBirths)
            {
                ASSERT_TRUE(record.dissolved_film && record.dissolved_film->grouped_material);
                for (const auto& group : *record.dissolved_film->grouped_material)
                {
                    const double high = std::ldexp(group.signed_kg_mantissa[0], group.kg_exponent);
                    const double low = std::ldexp(group.signed_kg_mantissa[1], group.kg_exponent);
                    stage_moles += group.family_moles;
                    stage_kg += high;
                    stage_kg += low;
                    gross_kg += std::abs(high);
                }
                EXPECT_NEAR(stage_kg.value(), molar_mass * stage_moles.value(), transfer_roundoff * gross_kg.value());
            }

            EXPECT_EQ(record.successor_moments.segment(schema, 3).front(), 0.);
            transferred.append(stage_moles);
            const double gas_kg = (start_dispersed + transferred.value()) * molar_mass;
            const double change_kg = beta_mass(schema, record.signed_moment_change);
            EXPECT_NEAR(change_kg, stage_kg.value(), transfer_roundoff * gross_kg.value() + packing_roundoff * gas_kg);
            EXPECT_NEAR(beta_mass(schema, record.successor_moments), gas_kg, packing_roundoff * gas_kg);
            merged += record.coalescence_count;
            EXPECT_EQ(record.breakup_count, 0.);
            EXPECT_TRUE(std::ranges::none_of(record.allocations,
                [](const auto& receipt)
                {
                    return receipt.kind == EqmomAllocationKind::Birth ||
                           receipt.kind == EqmomAllocationKind::LowerOutlet ||
                           receipt.kind == EqmomAllocationKind::UpperOutlet;
                }));
        }
        EXPECT_GT(merged.value(), 0.);
        EXPECT_EQ(result.replay.back()->successor_moments, end.moments);
        EXPECT_NEAR(end.population.number, number - merged.value(), transfer_roundoff * number);
        const double end_dissolved = end.species.amount(schema.catalog(), hydrogen, Phase::Dissolved);
        const double end_dispersed =
            end.species.amount(schema.catalog(), hydrogen, Phase::Dispersed, schema.population());
        const double uptake = start_dissolved - end_dissolved;
        EXPECT_GT(uptake, 0.);
        EXPECT_NEAR(end_dissolved, start_dissolved - transferred.value(), transfer_roundoff * start_dissolved);
        EXPECT_NEAR(end_dispersed, start_dispersed + transferred.value(), transfer_roundoff * start_dispersed);
        EXPECT_NEAR(end_dissolved + end_dispersed, start_dissolved + start_dispersed,
            transfer_roundoff * (start_dissolved + start_dispersed));
        EXPECT_NEAR(uptake, 2.38114188503e-11, controls.relative_tolerance * uptake);
        EXPECT_GT(result.crossings.front().forward_count, 0.);
    };
    check(full);
    check(refined);
    const auto& one = full.endpoint->moments.moments;
    const auto& two = refined.endpoint->moments.moments;
    for (std::size_t k = 0; k < two.size(); ++k)
    {
        SCOPED_TRACE(k);
        EXPECT_NEAR(one[k], two[k], controls.relative_tolerance * std::max(std::abs(one[k]), std::abs(two[k])));
    }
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

constexpr double tail_cut_diameter = 50.e-6, shear = 50., dissipation = 1.e-6, maximum_speed = .01;
constexpr double hamaker = 1.e-7, critical_ca = 1.e-5;
constexpr std::size_t largest_beta = 2, gamma_tail = 3;

double bounded_rise(double d)
{
    return maximum_speed * (d / (d + tail_cut_diameter));
}

double encounters(double a, double b, double relative_speed)
{
    const double span = a + b;
    const double viscous = .162 * std::pow(span, 3) * std::sqrt(dissipation * rho / viscosity);
    const double inertial =
        .089 * pi * std::pow(span, 2) * std::cbrt(dissipation) * std::sqrt(std::pow(a, 2. / 3.) + std::pow(b, 2. / 3.));
    return pi * std::pow(span, 2) * relative_speed / 4. + std::pow(span, 3) * shear / 6. + std::min(viscous, inertial);
}

std::pair<double, double> cubic_basis(const EqmomPopulationSchema& schema, std::size_t r)
{
    const auto& segment = schema.segments()[r];
    const double b = std::cbrt(segment.lower_mass_kg);
    const double a = segment.kernel == EqmomKernelKind::Beta ? std::cbrt(segment.upper_mass_kg) - b
                                                             : std::cbrt(schema.mass_scale_kg());
    return {b, a};
}

void add_represented_atom(
    const EqmomPopulationSchema& schema, std::span<Sum> moments, std::size_t r, double kg, double count)
{
    const auto [b, a] = cubic_basis(schema, r);
    const double x = (std::cbrt(kg) - b) / a;
    const auto block = moments.subspan(schema.moment_offset(r), schema.moment_width(r));
    if (schema.segments()[r].kernel == EqmomKernelKind::Beta)
    {
        block[0] += count;
        block[1] += count * x;
        block[2] += count * x * x * (3. * b + a * x) / (3. * b + a);
    }
    else
        for (std::size_t k = 0; k < block.size(); ++k)
            block[k] += count * std::pow(x, static_cast<int>(k));
}

double represented_mass(const EqmomPopulationSchema& schema, const EqmomExpandedMoments& moments)
{
    Sum kg;
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
    {
        const auto [b, a] = cubic_basis(schema, r);
        const auto block = moments.segment(schema, r);
        kg += schema.segments()[r].lower_mass_kg * block[0];
        kg += 3. * b * b * a * block[1];
        if (schema.segments()[r].kernel == EqmomKernelKind::Beta)
            kg += (3. * b + a) * a * a * block[2];
        else
        {
            kg += 3. * b * a * a * block[2];
            kg += a * a * a * block[3];
        }
    }
    return kg.value();
}

double represented_count(const EqmomPopulationSchema& schema, const EqmomExpandedMoments& moments)
{
    Sum count;
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
        count += moments.segment(schema, r).front();
    return count.value();
}

struct CollisionChange
{
    Sum mergers, splits;
    std::vector<Sum> moments;
};

CollisionChange collision_oracle(
    const EqmomPopulationSchema& schema, std::span<const EqmomSecondaryPoint> points, const EqmomEventBatch& collision)
{
    CollisionChange change{{}, {}, std::vector<Sum>(schema.total_moment_width())};
    const auto add_product = [&](double mass, double count)
    {
        const auto segments = schema.segments();
        const auto left =
            std::ranges::find_if(segments, [mass](const auto& spec) { return mass < spec.upper_mass_kg; });
        const auto r = static_cast<std::size_t>(left - segments.begin());
        double right_count = 0.;
        if (r + 1 < segments.size() && mass > segments[r + 1].lower_mass_kg)
        {
            const double low = std::cbrt(segments[r + 1].lower_mass_kg);
            const double t = (std::cbrt(mass) - low) / (std::cbrt(left->upper_mass_kg) - low);
            right_count = count * t * t * (3. - 2. * t);
            add_represented_atom(schema, change.moments, r + 1, mass, right_count);
        }
        add_represented_atom(schema, change.moments, r, mass, count - right_count);
    };
    std::array<double, gamma_tail + 1> maximum_mass{};
    for (const auto& point : points)
        maximum_mass[point.segment_index] = std::max(maximum_mass[point.segment_index], point.physical_mass_kg);
    for (std::size_t i = 0; i < points.size(); ++i)
    {
        const auto& a = points[i];
        const double da = diameter(a.physical_mass_kg), ua = bounded_rise(da);
        const double capillary_number = viscosity * shear * da / (2. * sigma);
        const double ramp = std::max(0., 1. - critical_ca / capillary_number);
        // The Weber mechanism is subcritical at every sampled diameter.
        EXPECT_LT(rho * ua * ua * da / sigma, 12.);
        const double split = collision.duration_s * a.weight * shear * ramp * ramp;
        if (split > 0.)
        {
            change.splits += split;
            add_represented_atom(schema, change.moments, a.segment_index, a.physical_mass_kg, -split);
            add_product(.5 * a.physical_mass_kg, 2. * split);
        }
        for (std::size_t j = i; j < points.size(); ++j)
        {
            const auto& b = points[j];
            const double db = diameter(b.physical_mass_kg), equivalent_radius = da * db / (da + db);
            // Immediate rupture makes the encounter sums an independent oracle for the kernel.
            EXPECT_LE(
                std::min(1.e-4, .1 * equivalent_radius), std::cbrt(hamaker * equivalent_radius / (8. * pi * sigma)));
            const double rate = encounters(da, db, std::abs(ua - bounded_rise(db)));
            if (b.segment_index == gamma_tail)
            {
                const double x = maximum_mass[a.segment_index], y = maximum_mass[b.segment_index];
                const double bound = collision.coalescence.mass_pair_bound(x, y);
                const double envelope = encounters(diameter(x), diameter(y), maximum_speed);
                EXPECT_LE(rate, bound);
                EXPECT_LE(envelope, bound);
                EXPECT_NEAR(bound, envelope, roundoff * envelope);
            }
            const double merge =
                collision.duration_s / collision.bulk_volume_m3 * a.weight * b.weight * rate * (i == j ? .5 : 1.);
            change.mergers += merge;
            add_represented_atom(schema, change.moments, a.segment_index, a.physical_mass_kg, -merge);
            add_represented_atom(schema, change.moments, b.segment_index, b.physical_mass_kg, -merge);
            add_product(a.physical_mass_kg + b.physical_mass_kg, merge);
        }
    }
    return change;
}

void check_collision_half_step(const EqmomPopulationSchema& schema, const CellSpeciesState& species,
    EqmomEventBatch collision, const EqmomSubstepReplayRecord& record)
{
    using enum EqmomAllocationKind;
    collision.duration_s = record.duration_s;
    collision.start_time_s = record.start_time_s;
    collision.film.reset();
    collision.birth_atoms.clear();

    const auto& before = record.predecessor_moments;
    const auto& moles = species.dispersedPopulations.front().amounts;
    const double count = represented_count(schema, before);
    const EqmomPopulationState state{count, eqmom_pack_moments(schema, count, moles, before)};
    const auto initial = collision_oracle(schema, record.predecessor_samples, collision);
    // The unsplit public operator exposes the Euler predictor. Certify its moment change independently,
    // then evaluate the second Euler rate on its new quadrature.
    const auto predictor = advance_eqmom_population(schema, species, state, collision);
    ASSERT_TRUE(predictor.accepted()) << predictor.diagnostic;
    EXPECT_EQ(predictor.endpoint->species.dispersedPopulations.front().amounts, moles);
    const auto corrected = collision_oracle(schema, predictor.endpoint->quadrature.points, collision);
    EXPECT_GT(predictor.endpoint->moments.segment(schema, gamma_tail).front(), 0.);
    EXPECT_TRUE(std::ranges::any_of(record.allocations,
        [](const auto& a) { return a.kind == Coalescence && a.second_donor_segment == gamma_tail; }));

    const double mergers = std::midpoint(initial.mergers.value(), corrected.mergers.value());
    const double splits = std::midpoint(initial.splits.value(), corrected.splits.value());
    EXPECT_GT(mergers, 0.);
    EXPECT_GT(splits, 0.);
    EXPECT_NEAR(record.coalescence_count, mergers, roundoff * mergers);
    EXPECT_NEAR(record.breakup_count, splits, roundoff * splits);
    EXPECT_NEAR(represented_count(schema, record.successor_moments), count + splits - mergers, roundoff * count);
    EXPECT_NEAR(represented_mass(schema, record.successor_moments), moles.front() * molar_mass,
        roundoff * moles.front() * molar_mass);
    for (std::size_t k = 0; k < before.moments.size(); ++k)
    {
        SCOPED_TRACE(k);
        const double pre = before.moments[k], pred = predictor.endpoint->moments.moments[k];
        const double post = record.successor_moments.moments[k];
        const double expected_change = std::midpoint(initial.moments[k].value(), corrected.moments[k].value());
        EXPECT_NEAR(pred, pre + initial.moments[k].value(), roundoff * std::max(pre, pred));
        EXPECT_NEAR(record.signed_moment_change.moments[k], expected_change, roundoff * std::max(pre, post));
        EXPECT_NEAR(post, pre + expected_change, roundoff * std::max(pre, post));
    }
}

TEST(EqmomBubbleStrangTest, UncappedSecondaryCollisionsRefitTailAroundFilmAndBirths)
{
    using enum EqmomAllocationKind;
    const auto schema = family();
    constexpr double count = 1.e7, dissolved_before = 4.e-5, duration = .001, transfer_area = 4.e-9;
    constexpr double coefficient = .01 * volume / (count * duration * transfer_area);
    const double initial_mass = hydrogen_mass(37.e-6), birth_mass = hydrogen_mass(34.e-6);
    const double moles = count * initial_mass / molar_mass;
    CellSpeciesState species(schema.catalog());
    species.dispersedPopulations = {{schema.population(), {moles}}};
    species.set_amount(schema.catalog(), 7, Phase::Dissolved, dissolved_before);
    const EqmomPopulationState state{count, eqmom_initialize_monodisperse(schema, count, std::array{moles})};
    const EqmomBubbleProperties local{.rho_l = rho,
        .mu_l = viscosity,
        .sigma = sigma,
        .shear_per_s = shear,
        .dissipation_m2_per_s3 = dissipation,
        .diameter_m = diameter,
        .rise_speed_m_per_s = bounded_rise,
        .maximum_rise_speed_m_per_s = maximum_speed};
    EqmomEventBatch batch;
    batch.family_fingerprint = schema.fingerprint();
    batch.bulk_volume_m3 = volume;
    batch.start_time_s = .125;
    batch.duration_s = duration;
    batch.collision_measure = EqmomCollisionMeasure::Secondary;
    batch.coalescence = make_eqmom_coalescence_law(schema, std::array{0., 0., count, 0.}, local,
        {.model = EqmomCoalescenceModel::MultiMechanismRigidDrainage,
            .hamaker_J = hamaker,
            .measure = batch.collision_measure});
    batch.breakup =
        make_eqmom_breakup_law(schema, local, {.model = EqmomBreakupModel::CapillaryWeber, .critical_ca = critical_ca});
    batch.film =
        EqmomImplicitFilm{7, volume, [](const auto&, auto) { return EqmomFilmValues{coefficient, transfer_area, 0.}; }};
    batch.lower_outlet = EqmomPhaseExchange::Dissolved;
    batch.birth_atoms = {{2.e8, birth_mass, EqmomPhaseExchange::Dissolved}};

    ASSERT_TRUE(batch.coalescence.mass_pair_bound);
    EXPECT_FALSE(batch.coalescence.segment_pair_bound(schema, largest_beta, gamma_tail));
    EXPECT_FALSE(batch.coalescence.occupied_bound(schema, gamma_tail));
    const auto result = advance_eqmom_population(schema, species, state, batch);
    ASSERT_TRUE(result.accepted()) << result.diagnostic;
    ASSERT_EQ(result.replay.size(), 3u);
    const auto& first = *result.replay[0];
    const auto& film = *result.replay[1];
    const auto& last = *result.replay[2];
    EXPECT_EQ(first.stage, EqmomReplayStage::FirstCollision);
    EXPECT_EQ(film.stage, EqmomReplayStage::FilmAndBirths);
    EXPECT_EQ(last.stage, EqmomReplayStage::LastCollision);
    EXPECT_EQ(first.start_time_s, batch.start_time_s);
    EXPECT_EQ(film.start_time_s, batch.start_time_s);
    EXPECT_EQ(last.start_time_s, batch.start_time_s + .5 * duration);
    EXPECT_EQ(first.duration_s, .5 * duration);
    EXPECT_EQ(film.duration_s, duration);
    EXPECT_EQ(last.duration_s, .5 * duration);
    EXPECT_EQ(first.successor_moments, film.predecessor_moments);
    EXPECT_EQ(film.successor_moments, last.predecessor_moments);
    EXPECT_EQ(last.successor_moments, result.endpoint->moments);
    EXPECT_EQ(first.predecessor_moments.segment(schema, gamma_tail).front(), 0.);
    EXPECT_GT(first.successor_moments.segment(schema, gamma_tail).front(), 0.);
    ASSERT_EQ(first.predecessor_samples.size(), 1u);
    const double merged_mass = 2. * first.predecessor_samples.front().physical_mass_kg;
    EXPECT_GT(merged_mass, schema.segments()[gamma_tail].lower_mass_kg);
    EXPECT_LT(merged_mass, hydrogen_mass(tail_cut_diameter));

    const double incoming_count = count + first.breakup_count - first.coalescence_count;
    const double alpha = incoming_count * coefficient * transfer_area * duration / volume;
    const double uptake = dissolved_before * alpha / (1. + .5 * alpha);
    const double born = batch.birth_atoms.front().number_per_s * duration;
    const double birth_moles = born * birth_mass / molar_mass;
    const double transferred = uptake + birth_moles;
    const double expected_moles = moles + transferred;
    const auto& end = *result.endpoint;
    const double actual_moles = end.species.dispersedPopulations.front().amounts.front();
    const double actual_dissolved = end.species.amount(schema.catalog(), 7, Phase::Dissolved);
    EXPECT_NEAR(actual_moles - moles, transferred, roundoff * transferred);
    EXPECT_NEAR(dissolved_before - actual_dissolved, transferred, roundoff * transferred);
    EXPECT_NEAR(actual_moles + actual_dissolved, moles + dissolved_before, roundoff * transferred);
    EXPECT_NEAR(represented_mass(schema, film.successor_moments), expected_moles * molar_mass,
        roundoff * expected_moles * molar_mass);
    const double expected_number = incoming_count + born + last.breakup_count - last.coalescence_count;
    EXPECT_NEAR(end.population.number, expected_number, roundoff * count);
    EXPECT_EQ(film.coalescence_count, 0.);
    EXPECT_EQ(film.breakup_count, 0.);
    Sum film_count, birth_count;
    for (const auto& a : film.allocations)
    {
        if (a.kind == Film)
        {
            film_count += a.count;
            const double delta = uptake / incoming_count * molar_mass;
            EXPECT_NEAR(a.product_mass_kg - a.donor_mass_kg, delta, roundoff * delta);
        }
        if (a.kind == Birth)
        {
            birth_count += a.count;
            EXPECT_EQ(a.product_mass_kg, birth_mass);
        }
    }
    EXPECT_NEAR(film_count.value(), incoming_count, roundoff * incoming_count);
    EXPECT_NEAR(birth_count.value(), born, roundoff * born);

    ASSERT_NO_FATAL_FAILURE(check_collision_half_step(schema, species, batch, first));
    ASSERT_NO_FATAL_FAILURE(check_collision_half_step(schema, end.species, batch, last));
    std::vector<Sum> quadrature_moments(schema.total_moment_width());
    for (const auto& point : end.quadrature.points)
        add_represented_atom(schema, quadrature_moments, point.segment_index, point.physical_mass_kg, point.weight);
    for (std::size_t k = 0; k < quadrature_moments.size(); ++k)
        EXPECT_NEAR(quadrature_moments[k].value(), end.moments.moments[k], roundoff * end.moments.moments[k]);

    // A deliberately unsound certificate must be consulted as soon as the private predictor creates the tail.
    const auto bound = batch.coalescence.mass_pair_bound;
    batch.coalescence.mass_pair_bound = [bound, cut = schema.segments()[gamma_tail].lower_mass_kg](double x, double y)
    { return std::max(x, y) >= cut ? 0. : bound(x, y); };
    const auto rejected = advance_eqmom_population(schema, species, state, batch);
    EXPECT_EQ(rejected.status, EqmomEventStatus::InvalidInput) << rejected.diagnostic;
    EXPECT_TRUE(rejected.diagnostic.starts_with("First collision"));
    EXPECT_FALSE(rejected.endpoint);
    EXPECT_TRUE(rejected.replay.empty());
}
} // namespace
} // namespace SimpleFluid::Reacting
