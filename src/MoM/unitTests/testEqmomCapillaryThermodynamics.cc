/** @file testEqmomCapillaryThermodynamics.cc
 * @brief Radius-space, continuum and frozen-rule references for local EQMOM capillary recovery.
 */
#include "MoM/EqmomCapillaryThermodynamics.hh"
#include "MoM/EqmomJoinTransfers.hh"
#include "MoM/EqmomThermalReplay.hh"
#include "MoM/details/EqmomSourceReceipts.hh"
#include "MoM/quadratures/EqmomSourceMeasure.hh"
#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"
#include "MoM/unitTests/EqmomCoordinateFixtures.hh"
#include "MoM/unitTests/EqmomNativeOverlapFixture.hh"
#include "materials/PartialMolarEnthalpy.hh"
#include "utils/CompensatedSum.hh"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace
{
namespace family_reference
{
using Sum = SimpleFluid::detail::CompensatedSum<double>;
constexpr double mass_scale = 0x1p-60, count_scale = 0x1p54;
constexpr double reference_T = 340., reference_p = 1e5, reference_sigma = 0.06, sigma_slope = -0.0002;
constexpr double R = 300., cv = 900., stiffening = 1.2e5, molar_mass = 0.025;
constexpr double pi = std::numbers::pi;
constexpr EqmomCapillaryDomainPolicy certified_tail{false, true};

struct GasBinding
{
    enum class Role
    {
        DispersedGas
    };
    Role role = Role::DispersedGas;
    std::string identity = "bubbles";
};

struct Population
{
    std::shared_ptr<const SpeciesCatalog> species;
    double lower;
    EqmomPopulationSchema schema;
    EqmomExpandedMoments moments;
    EqmomQuadratureRule rule;
    double number, mass;
    std::array<double, 1> moles;

    // Bounded Beta(2,3) has local moments 1, 2/5, 1/5. The unbounded Gamma(2,3) has 1, 6, 54.
    explicit Population(std::uint32_t order, double lower_scaled = 0.25, double tail_count = 2 * count_scale)
        : species(std::make_shared<const SpeciesCatalog>(
              std::vector<SpeciesDefinition>{{7, "A", molar_mass, {{"X", 1}}, {SpeciesPhase::Dispersed}}})),
          lower(lower_scaled * mass_scale),
          schema(species, species->fingerprint(), "bubbles", GasBinding{}, mass_scale, {{7, 1.}},
              {{lower, 2 * mass_scale, EqmomKernelKind::Beta, 1, order},
                  {2 * mass_scale, std::numeric_limits<double>::infinity(), EqmomKernelKind::ShiftedGamma, 1, order}},
              lower_scaled == 0 ? EqmomLowerBoundaryPolicy::OpenZero : EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum),
          moments{{3 * count_scale, 1.2 * count_scale, 0.6 * count_scale, tail_count, 6 * tail_count, 54 * tail_count}},
          rule(build_eqmom_quadrature(schema, moments, invert_eqmom_moments(schema, moments))),
          number(3 * count_scale + tail_count),
          mass(std::fma(3 * count_scale, std::lerp(lower, 2 * mass_scale, 0.4), tail_count * 8 * mass_scale)),
          moles{mass / molar_mass}
    {
    }

    EqmomCapillaryFamilyState solve(const MixtureThermodynamics& gas, const SurfaceTensionLaw& law, double T, double p,
        EqmomCapillaryDomainPolicy domain = certified_tail) const
    {
        return solve_eqmom_capillary_family(schema, number, moles, moments, rule, gas, law, T, p, {}, domain);
    }

    EqmomCapillaryEquilibriumInput trial(const MixtureThermodynamics& gas, const SurfaceTensionLaw& law, double energy,
        double work_volume, std::span<const PhaseThermalState> phases = {}) const
    {
        return {schema, number, moles, moments, rule, gas, law, phases, energy, work_volume, {}, {}, certified_tail};
    }
};

MixtureThermodynamics gas_eos(const Population& pop, double shift, double maximum_pressure = 1e7)
{
    // p+P = rho*R*T, e=cv*T+P/rho. P=0 is the ideal-gas limit.
    return {pop.species, {250., 480., 100., maximum_pressure}, EOSKind::Gas,
        [shift](double T, double q, std::span<const double>)
        {
            const double v = R * T / (q + shift), rho = 1 / v, e = std::fma(shift, v, cv * T);
            return MixtureThermodynamicPoint{rho, e, std::fma(q, v, e), cv + shift * v / T, -shift * v / (q + shift),
                -rho / T, rho / (q + shift), {q}, {}};
        }};
}

SurfaceTensionLaw tension_law()
{
    return {"eqmom-reference-linear", 1, 250., 480., false, [](double T)
        { return SurfaceTensionPoint{std::fma(sigma_slope, T - reference_T, reference_sigma), sigma_slope}; }};
}

void near_fraction(double value, double expected, double relative = 2e-11)
{
    EXPECT_NEAR(value, expected, relative * std::abs(expected));
}

enum Observable : std::size_t
{
    volume,
    area,
    energy,
    volume_p,
    volume_T,
    energy_p,
    energy_T,
    observable_count
};

using Observables = std::array<double, observable_count>;
using Integrals = std::array<Sum, observable_count>;

struct Bubble
{
    double r, q;
    Observables values;
};

Bubble radius_cubic(double mass, double T, double p, double sigma, double sigma_T, double shift)
{
    // Solve (p+P)r^3 + 2*sigma*r^2 = C by bracketing the physical radius.
    const double C = 3 * mass * R * T / (4 * pi);
    double lo = 0, hi = std::cbrt(C / (p + shift));
    for (unsigned iteration = 0; iteration < 64; ++iteration)
    {
        const double r = std::midpoint(lo, hi);
        if (std::fma(r * r, std::fma(p + shift, r, 2 * sigma), -C) > 0)
            hi = r;
        else
            lo = r;
    }
    const double r = std::midpoint(lo, hi), A = 4 * pi * r * r, V = A * r / 3.;
    const double derivative = r * std::fma(3 * (p + shift), r, 4 * sigma);
    const double Vp = -A * r * r * r / derivative;
    const double VT = A * std::fma(-2 * sigma_T, r * r, C / T) / derivative;
    return {r, p + 2 * sigma / r,
        {V, A, std::fma(shift, V, mass * cv * T), Vp, VT, shift * Vp, std::fma(shift, VT, mass * cv)}};
}

Observables reported(const EqmomCapillarySegmentState& state)
{
    return {state.total_volume_m3, state.total_area_m2, state.total_internal_energy_J, state.dtotal_volume_dp_l,
        state.dtotal_volume_dT, state.dtotal_internal_energy_dp_l, state.dtotal_internal_energy_dT};
}

void accumulate(Integrals& integrals, const Observables& values, double weight)
{
    for (std::size_t k = 0; k < values.size(); ++k)
    {
        const double product = weight * values[k];
        integrals[k] += product;
        integrals[k] += std::fma(weight, values[k], -product);
    }
}

Observables totals(const Integrals& integral)
{
    Observables result;
    std::ranges::transform(integral, result.begin(), [](const Sum& sum) { return sum.value(); });
    return result;
}

// Integrate the two analytic probability densities directly. Each panel uses an eight-point
// Gauss-Legendre rule on z in (0,1). The Gamma map y=z/(1-z) covers its entire unbounded domain.
Observables continuum(std::size_t segment, unsigned panels)
{
    constexpr std::array abscissae{0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363};
    constexpr std::array weights{0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763};
    Integrals sums;
    const double half_width = 0.5 / panels;
    for (unsigned panel = 0; panel < panels; ++panel)
        for (std::size_t j = 0; j < weights.size(); ++j)
            for (const double sign : {-1., 1.})
            {
                const double z = std::fma(sign * half_width, abscissae[j], (panel + 0.5) / panels);
                const double y = segment == 0 ? z : z / (1 - z);
                const double density = segment == 0 ? 3 * count_scale * 12 * z * (1 - z) * (1 - z)
                                                    : 2 * count_scale * y * std::exp(-y / 3) / (9 * (1 - z) * (1 - z));
                const double mass = (segment == 0 ? std::lerp(0.25, 2., y) : 2 + y) * mass_scale;
                const auto bubble =
                    radius_cubic(mass, reference_T, reference_p, reference_sigma, sigma_slope, stiffening);
                accumulate(sums, bubble.values, half_width * weights[j] * density);
            }
    return totals(sums);
}

TEST(EqmomCapillaryThermodynamicsTest, IdealRadiusCubicOnEveryFrozenSampleAndSegment)
{
    const Population pop(8);
    const auto gas = gas_eos(pop, 0.);
    const auto law = tension_law();
    const auto result = pop.solve(gas, law, reference_T, reference_p);
    constexpr double cell_volume = 1.7;
    const auto view = eqmom_capillary_geometry(pop.schema, result, cell_volume);
    ASSERT_EQ(result.segments.size(), 2u);
    Integrals family;
    for (std::size_t s = 0; s < 2; ++s)
    {
        SCOPED_TRACE(s);
        const auto& segment = result.segments[s];
        EXPECT_TRUE(segment.occupied);
        EXPECT_TRUE(segment.continuous);
        EXPECT_EQ(segment.support_lower_mass_kg, pop.schema.segments()[s].lower_mass_kg);
        EXPECT_EQ(segment.support_upper_mass_kg, pop.schema.segments()[s].upper_mass_kg);
        const auto expected_rule = pop.rule.segment(s);
        const auto points = result.segment_points(s);
        ASSERT_EQ(points.size(), expected_rule.size());
        ASSERT_FALSE(points.empty());
        EXPECT_EQ(segment.minimum_sample_mass_kg, expected_rule.front().physical_mass_kg);
        EXPECT_EQ(segment.maximum_sample_mass_kg, expected_rule.back().physical_mass_kg);
        Integrals sums;
        for (std::size_t j = 0; j < points.size(); ++j)
        {
            const auto& sample = expected_rule[j];
            const auto& node = points[j].node;
            const auto ref =
                radius_cubic(sample.physical_mass_kg, reference_T, reference_p, reference_sigma, sigma_slope, 0.);
            EXPECT_EQ(points[j].sample.segment_index, s);
            EXPECT_EQ(points[j].sample.physical_mass_kg, sample.physical_mass_kg);
            EXPECT_EQ(points[j].sample.weight, sample.weight);
            near_fraction(node.radius_m, ref.r);
            near_fraction(node.absolute_pressure_pa, ref.q);
            near_fraction(node.area_m2, ref.values[area]);
            near_fraction(node.volume_m3, ref.values[volume]);
            accumulate(sums, ref.values, sample.weight);
        }
        const auto expected = totals(sums);
        const auto actual = reported(segment);
        for (std::size_t k = 0; k < actual.size(); ++k)
            near_fraction(actual[k], expected[k]);
        const auto& geometry = view.segments.at(s);
        EXPECT_FALSE(geometry.absent);
        EXPECT_EQ(geometry.support_min_mass_kg, segment.support_lower_mass_kg);
        EXPECT_EQ(geometry.support_max_mass_kg, segment.support_upper_mass_kg);
        near_fraction(geometry.area_density, expected[area] / cell_volume);
        near_fraction(geometry.d32, 6 * expected[volume] / expected[area]);
        const auto smallest = radius_cubic(
            points.front().sample.physical_mass_kg, reference_T, reference_p, reference_sigma, sigma_slope, 0.);
        const auto largest = radius_cubic(
            points.back().sample.physical_mass_kg, reference_T, reference_p, reference_sigma, sigma_slope, 0.);
        near_fraction(geometry.min_quadrature_diameter_m, 2 * smallest.r);
        near_fraction(geometry.max_quadrature_diameter_m, 2 * largest.r);
        near_fraction(geometry.laplace_pressure_min_pa, 2 * reference_sigma / largest.r);
        near_fraction(geometry.laplace_pressure_max_pa, 2 * reference_sigma / smallest.r);
        accumulate(family, expected, 1.);
    }
    const auto expected = totals(family);
    near_fraction(result.total_volume_m3, expected[volume]);
    near_fraction(result.total_area_m2, expected[area]);
    near_fraction(view.number_density, pop.number / cell_volume);
    near_fraction(view.mass_kg, pop.mass);
    near_fraction(view.area_density, expected[area] / cell_volume);
    near_fraction(view.d32, 6 * expected[volume] / expected[area]);
    near_fraction(result.total_internal_energy_J, expected[energy]);
    near_fraction(result.carrier_enthalpy_J, std::fma(reference_p, expected[volume], expected[energy]));
    near_fraction(result.total_count, pop.number);
    near_fraction(result.total_mass_kg, pop.mass);
}

TEST(EqmomCapillaryThermodynamicsTest, SecondaryOrderConvergesToIndependentContinuumGeometryEnergyAndSusceptibility)
{
    std::array<Observables, 2> exact{continuum(0, 256), continuum(1, 256)};
    Integrals full;
    for (std::size_t s = 0; s < 2; ++s)
    {
        const auto coarse_reference = continuum(s, 128);
        for (std::size_t k = 0; k < observable_count; ++k)
            near_fraction(coarse_reference[k], exact[s][k], 2e-12);
        accumulate(full, exact[s], 1.);
    }
    const auto integral = totals(full);
    const double T_prime = -std::fma(reference_p, integral[volume_p], integral[energy_p]) /
                           std::fma(reference_p, integral[volume_T], integral[energy_T]);
    const double chi = -std::fma(integral[volume_T], T_prime, integral[volume_p]);
    const auto law = tension_law();
    std::array<Observables, 2> previous_error;
    double previous_chi_error = 0.;
    for (std::uint32_t order : {2u, 4u, 32u})
    {
        SCOPED_TRACE(order);
        const Population pop(order);
        const auto gas = gas_eos(pop, stiffening);
        const auto family = pop.solve(gas, law, reference_T, reference_p);
        for (std::size_t s = 0; s < 2; ++s)
        {
            const auto actual = reported(family.segments.at(s));
            for (std::size_t k = 0; k < actual.size(); ++k)
            {
                SCOPED_TRACE(::testing::Message() << "segment=" << s << ", observable=" << k);
                const double error = std::abs(actual[k] / exact[s][k] - 1.);
                if (order > 2)
                    EXPECT_LT(error, previous_error[s][k]);
                if (order == 32)
                    EXPECT_LT(error, 1e-7);
                previous_error[s][k] = error;
            }
        }
        // Hold the continuum target and work volume fixed across all production quadrature orders.
        const auto equilibrium =
            solve_eqmom_capillary_equilibrium(pop.trial(gas, law, integral[energy], integral[volume]), reference_p);
        const double error = std::abs(equilibrium.compressibility_m3_per_Pa / chi - 1.);
        if (order > 2)
            EXPECT_LT(error, previous_chi_error);
        if (order == 32)
        {
            near_fraction(equilibrium.temperature_K, reference_T, 1e-7);
            near_fraction(equilibrium.dtemperature_dp_l, T_prime, 1e-7);
            EXPECT_LT(error, 1e-7);
        }
        previous_chi_error = error;
    }
}

TEST(EqmomCapillaryThermodynamicsTest, FrozenRuleDifferencesResolveAllPartialsAndCommonTemperatureWorkSource)
{
    const Population pop(8);
    const auto gas = gas_eos(pop, stiffening);
    const auto law = tension_law();
    const auto family = pop.solve(gas, law, reference_T, reference_p);
    constexpr double dp = 2., dT = 0.004;
    const auto plus_p = pop.solve(gas, law, reference_T, reference_p + dp);
    const auto minus_p = pop.solve(gas, law, reference_T, reference_p - dp);
    const auto plus_T = pop.solve(gas, law, reference_T + dT, reference_p);
    const auto minus_T = pop.solve(gas, law, reference_T - dT, reference_p);
    near_fraction(family.dtotal_volume_dp_l, (plus_p.total_volume_m3 - minus_p.total_volume_m3) / (2 * dp), 1e-7);
    near_fraction(family.dtotal_volume_dT, (plus_T.total_volume_m3 - minus_T.total_volume_m3) / (2 * dT), 1e-7);
    near_fraction(family.dtotal_internal_energy_dp_l,
        (plus_p.total_internal_energy_J - minus_p.total_internal_energy_J) / (2 * dp), 1e-7);
    near_fraction(family.dtotal_internal_energy_dT,
        (plus_T.total_internal_energy_J - minus_T.total_internal_energy_J) / (2 * dT), 1e-7);

    // A second occupied phase has a constant volume and a known heat capacity.
    constexpr double liquid_mass = 0.07, liquid_cv = 2300., liquid_density = 810.;
    const auto liquid_eos = make_linear_compressible_mixture_liquid(pop.species, gas.bounds(),
        [](std::span<const double>)
        { return LinearCompressibleMixtureLiquid{reference_T, reference_p, liquid_density, liquid_cv, 0., 0., 0.}; });
    const std::array other{PhaseThermalState{liquid_eos, {liquid_mass / molar_mass}, reference_p, 0., reference_T}};
    constexpr double liquid_volume = liquid_mass / liquid_density;
    const double target_V = family.total_volume_m3 + liquid_volume;
    const double work_V = 1.2 * target_V;
    constexpr double source_J = 1000., source_T = 27., source_p = 0.005;
    auto trial = pop.trial(
        gas, law, std::fma(reference_p, target_V - work_V, family.total_internal_energy_J - source_J), work_V, other);
    trial.source = [](double T, double p)
    {
        return EqmomEnergySource{
            std::fma(source_T, T - reference_T, std::fma(source_p, p - reference_p, source_J)), source_p, source_T};
    };
    const auto root = solve_eqmom_capillary_equilibrium(trial, reference_p);
    const auto above = solve_eqmom_capillary_equilibrium(trial, reference_p + dp);
    const auto below = solve_eqmom_capillary_equilibrium(trial, reference_p - dp);
    near_fraction(root.temperature_K, reference_T);
    ASSERT_EQ(root.phases.size(), 1u);
    ASSERT_EQ(root.phase_volumes_m3.size(), 1u);
    near_fraction(root.phase_volumes_m3.front(), liquid_volume);
    near_fraction(root.phases.front().temperature, reference_T);
    near_fraction(root.dresidual_dT, std::fma(reference_p, family.dtotal_volume_dT,
                                         family.dtotal_internal_energy_dT + liquid_mass * liquid_cv - source_T));
    near_fraction(root.dresidual_dp_l, std::fma(reference_p, family.dtotal_volume_dp_l,
                                           family.dtotal_internal_energy_dp_l + (target_V - work_V) - source_p));
    near_fraction(root.dtemperature_dp_l, (above.temperature_K - below.temperature_K) / (2 * dp), 1e-7);
    near_fraction(root.compressibility_m3_per_Pa, (below.total_volume_m3 - above.total_volume_m3) / (2 * dp), 1e-7);
}

Observables piston(const Population& pop, double T, double p, double slope)
{
    Integrals integral;
    for (const auto& sample : pop.rule.points)
    {
        const auto bubble = radius_cubic(sample.physical_mass_kg, T, p, slope * (T - reference_T), slope, stiffening);
        accumulate(integral, bubble.values, sample.weight);
    }
    return totals(integral);
}

TEST(EqmomCapillaryThermodynamicsTest, AdiabaticCompressionAndExpansionFromZeroTensionWithOneSidedSlope)
{
    const Population pop(6);
    const auto gas = gas_eos(pop, stiffening);
    for (const double direction : {1., -1.})
    {
        SCOPED_TRACE(direction);
        const double slope = direction * 0.00008;
        const double Tmin = direction > 0 ? reference_T : 280., Tmax = direction > 0 ? 410. : reference_T;
        const SurfaceTensionLaw law{"eqmom-piston", 1, Tmin, Tmax, false,
            [slope](double T) { return SurfaceTensionPoint{slope * (T - reference_T), slope}; }};
        const auto initial = piston(pop, reference_T, reference_p, slope);
        const auto state = pop.solve(gas, law, reference_T, reference_p);
        EXPECT_EQ(state.surface_tension_N_per_m, 0.);
        EXPECT_EQ(state.d_surface_tension_dT_N_per_m_K, slope);
        near_fraction(state.dtotal_volume_dT, initial[volume_T]);
        near_fraction(state.dtotal_internal_energy_dT, initial[energy_T]);
        for (const auto& point : state.points)
            near_fraction(point.node.dp_a_dT, 2 * slope / point.node.radius_m);

        const double p = std::fma(0.1 * direction, reference_p, reference_p);
        double a = Tmin, b = Tmax;
        for (unsigned k = 0; k < 60; ++k)
        {
            const double T = std::midpoint(a, b);
            const auto ref = piston(pop, T, p, slope);
            if (std::fma(p, ref[volume] - initial[volume], ref[energy] - initial[energy]) > 0.)
                b = T;
            else
                a = T;
        }
        const double expected_T = std::midpoint(a, b);
        ASSERT_GT(expected_T, Tmin);
        ASSERT_LT(expected_T, Tmax);
        const auto expected = piston(pop, expected_T, p, slope);
        const auto trial = pop.trial(gas, law, initial[energy], initial[volume]);
        const auto endpoint = solve_eqmom_capillary_equilibrium(trial, p);
        near_fraction(endpoint.temperature_K, expected_T);
        near_fraction(endpoint.total_volume_m3, expected[volume]);
        near_fraction(endpoint.total_internal_energy_J, expected[energy]);
        const double work = -p * (endpoint.total_volume_m3 - initial[volume]);
        EXPECT_GT(direction * work, 0.);
        EXPECT_GT(direction * (endpoint.temperature_K - reference_T), 0.);
        near_fraction(endpoint.total_internal_energy_J - initial[energy], work, 4e-9);
    }
}

TEST(EqmomCapillaryThermodynamicsTest, PhysicalSupportAdmissionUsesMoreThanFiniteSampleExtrema)
{
    const auto law = tension_law();
    const Population open(6, 0., 0.);
    const auto gas = gas_eos(open, 0.);
    // Every finite sample fits the EOS. The physical support still reaches arbitrarily small positive masses.
    for (const auto& sample : open.rule.points)
    {
        const auto bubble =
            radius_cubic(sample.physical_mass_kg, reference_T, reference_p, reference_sigma, sigma_slope, 0.);
        ASSERT_LT(bubble.q, gas.bounds().maximum_pressure);
    }
    EXPECT_THROW((void) open.solve(gas, law, reference_T, reference_p, {}), std::domain_error);

    const Population bounded(6, 0.25, 0.);
    const auto bounded_gas = gas_eos(bounded, 0.);
    const auto accepted = bounded.solve(bounded_gas, law, reference_T, reference_p, {});
    EXPECT_TRUE(accepted.segments.at(0).occupied);
    EXPECT_FALSE(accepted.segments.at(1).occupied);
    near_fraction(accepted.total_mass_kg, bounded.mass);
    const double q_boundary = radius_cubic(bounded.lower, reference_T, reference_p, reference_sigma, sigma_slope, 0.).q;
    const double q_smallest_sample = radius_cubic(
        bounded.rule.points.front().physical_mass_kg, reference_T, reference_p, reference_sigma, sigma_slope, 0.)
                                         .q;
    ASSERT_GT(q_boundary, q_smallest_sample);
    const auto between = gas_eos(bounded, 0., std::midpoint(q_boundary, q_smallest_sample));
    EXPECT_THROW((void) bounded.solve(between, law, reference_T, reference_p, {}), std::domain_error);
    const auto too_narrow = gas_eos(bounded, 0., std::midpoint(q_smallest_sample, reference_p));
    EXPECT_THROW((void) bounded.solve(too_narrow, law, reference_T, reference_p, {true, true}), std::domain_error);
    const Population active_tail(6);
    const auto tail_gas = gas_eos(active_tail, 0.);
    EXPECT_THROW((void) active_tail.solve(tail_gas, law, reference_T, reference_p, {}), std::domain_error);
    const auto admitted = active_tail.solve(tail_gas, law, reference_T, reference_p, certified_tail);
    EXPECT_TRUE(admitted.segments.at(1).continuous);
    auto trial = active_tail.trial(tail_gas, law, admitted.total_internal_energy_J, admitted.total_volume_m3);
    trial.basis = QbmmCapillaryEnergyBasis::FullInterfacialEnergy;
    EXPECT_THROW((void) solve_eqmom_capillary_equilibrium(trial, reference_p), std::invalid_argument);
    EXPECT_THROW((void) solve_eqmom_capillary_family(active_tail.schema, active_tail.number, active_tail.moles,
                     active_tail.moments, active_tail.rule, tail_gas, law, reference_T, reference_p, {}, certified_tail,
                     QbmmCapillaryEnergyBasis::FullInterfacialEnergy),
        std::invalid_argument);
}
TEST(EqmomCapillaryThermodynamicsTest, PublicFrozenRuleRejectsAnAlteredWeight)
{
    Population population(8);
    const auto gas = gas_eos(population, 0.);
    const auto law = tension_law();
    const auto original = population.solve(gas, law, reference_T, reference_p);
    ASSERT_FALSE(population.rule.points.empty());
    population.rule.points.front().weight *= .5;
    EXPECT_THROW((void) population.solve(gas, law, reference_T, reference_p), std::invalid_argument);
    const auto trial = population.trial(gas, law, original.total_internal_energy_J, original.total_volume_m3);
    EXPECT_THROW((void) solve_eqmom_capillary_equilibrium(trial, reference_p), std::invalid_argument);
}

} // namespace family_reference
} // namespace
} // namespace SimpleFluid::Reacting

namespace SimpleFluid::Reacting
{
namespace replay_reference
{
using Sum = detail::CompensatedSum<double>;
constexpr double xscale = 0x1p-60, molecular_weight = 0x1p-6;
constexpr double p0 = 1e5, t0 = 340, gas_r = 400, gas_cv = 1000, stiffening = 5e4, covolume = 1e-3;
constexpr double liquid_cv = 4100, liquid_v0 = 1e-3, liquid_k = 1e-12;
constexpr double tension0 = .05, tension_T = -1e-4;
constexpr ThermodynamicBounds limits{270., 520., 1e3, 4e6};
constexpr double pi = std::numbers::pi;

struct GasRole
{
    enum class Role
    {
        DispersedGas
    };
    Role role = Role::DispersedGas;
    std::string identity = "replay";
};

struct Case
{
    std::shared_ptr<const SpeciesCatalog> catalog =
        std::make_shared<const SpeciesCatalog>(std::vector<SpeciesDefinition>{{1, "A", molecular_weight, {{"A", 1}},
            {SpeciesPhase::Dissolved, SpeciesPhase::Dispersed, SpeciesPhase::Resolved}}});
    EqmomPopulationSchema schema;

    explicit Case(bool bounded = false)
        : schema(catalog, catalog->fingerprint(), "replay", GasRole{}, xscale, {{1, 1.}},
              {{xscale, 2 * xscale, EqmomKernelKind::Beta, 1, 3, 11},
                  {2 * xscale, bounded ? 3 * xscale : std::numeric_limits<double>::infinity(),
                      bounded ? EqmomKernelKind::Beta : EqmomKernelKind::ShiftedGamma, 2, 4, 22}},
              EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum,
              bounded ? EqmomUpperBoundaryPolicy::FiniteOutletRequired : EqmomUpperBoundaryPolicy::Unbounded)
    {
    }

    Case(double lower, double upper, EqmomInversionVersion inversion = EqmomInversionVersion::StrictCentered)
        : schema(catalog, catalog->fingerprint(), "replay", GasRole{}, xscale, {{1, 1.}},
              {{lower, upper, EqmomKernelKind::Beta, 2, 4, 11, EqmomCoordinateKind::CubeRootPhysicalMass}},
              EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum, EqmomUpperBoundaryPolicy::FiniteOutletRequired,
              {.inversion = inversion}),
          surface("zero-replay-tension", 1, 270., 520., true, [](double) { return SurfaceTensionPoint{}; })
    {
    }

    explicit Case(EqmomPopulationSchema family, SurfaceTensionLaw law)
        : catalog(std::make_shared<const SpeciesCatalog>(family.catalog())), schema(std::move(family)),
          surface(std::move(law))
    {
    }

    SurfaceTensionLaw surface{"linear-replay-tension", 1, 270., 520., false,
        [](double t) { return SurfaceTensionPoint{std::fma(tension_T, t - t0, tension0), tension_T}; }};
};

// Gibbs derivatives give v=b+RT/(p+P), h=(cv+R)T+bp+reference, and the liquid
// has v=v0-k(p-p0) and constant isobaric specific heat.
std::shared_ptr<const MixtureThermodynamics> gas(const Case& c, double reference)
{
    return std::make_shared<const MixtureThermodynamics>(c.catalog, limits, EOSKind::Gas,
        [reference](double t, double q, std::span<const double>)
        {
            const double vt = gas_r / (q + stiffening), vp = -vt * t / (q + stiffening);
            const double v = std::fma(vt, t, covolume);
            const double e = std::fma(stiffening * vt, t, std::fma(gas_cv, t, reference));
            return MixtureThermodynamicPoint{1 / v, e, std::fma(q, v, e), gas_cv + stiffening * vt, stiffening * vp,
                -vt / (v * v), -vp / (v * v), {q}};
        });
}

double liquid_volume(double p)
{
    return std::fma(-liquid_k, p - p0, liquid_v0);
}

double liquid_energy(double t, double p, double reference)
{
    return std::fma(.5 * liquid_k * (p - p0), p + p0, std::fma(liquid_cv, t, reference));
}

std::shared_ptr<const MixtureThermodynamics> liquid(const Case& c, double reference)
{
    return std::make_shared<const MixtureThermodynamics>(c.catalog, limits, EOSKind::Liquid,
        [reference](double t, double p, std::span<const double>)
        {
            const double v = liquid_volume(p), e = liquid_energy(t, p, reference);
            return MixtureThermodynamicPoint{
                1 / v, e, std::fma(p, v, e), liquid_cv, liquid_k * p, 0., liquid_k / (v * v)};
        });
}

PartialMolarEnthalpyLaw gas_enthalpy(const Case& c, double ref, double extra_pressure = 0)
{
    return {{"nonideal-gas-h", 1, c.catalog->fingerprint()}, limits,
        [ref, extra_pressure, weight = c.schema.mixture_molar_mass_kg_per_mol()](
            double t, double p, std::span<const double>)
        {
            return PartialMolarEnthalpyPoint{{weight * (std::fma(gas_cv + gas_r, t, covolume * p) + ref)},
                {weight * (gas_cv + gas_r)}, {weight * (covolume + extra_pressure)}};
        }};
}

PartialMolarEnthalpyLaw liquid_enthalpy(const Case& c, double ref)
{
    return {{"compressible-liquid-h", 1, c.catalog->fingerprint()}, limits,
        [ref, weight = c.schema.mixture_molar_mass_kg_per_mol()](double t, double p, std::span<const double>)
        {
            return PartialMolarEnthalpyPoint{{weight * std::fma(p, liquid_volume(p), liquid_energy(t, p, ref))},
                {weight * liquid_cv}, {weight * liquid_volume(p)}};
        }};
}

struct Bubble
{
    double radius, volume, q, internal_energy;
};

Bubble bubble(double mass, double t, double p, double reference, std::optional<double> surface_tension = {})
{
    const auto sphere = [](double r) { return (4. / 3.) * pi * r * r * r; };
    const double sigma = surface_tension.value_or(std::fma(tension_T, t - t0, tension0));
    double low = 0;
    double high = std::cbrt((3. / (4. * pi)) * mass * (covolume + gas_r * t / (p + stiffening)));
    for (unsigned k = 0; k < 80; ++k)
    {
        const double r = std::midpoint(low, high);
        const double mechanical = (sphere(r) - mass * covolume) * ((p + stiffening) * r + 2. * sigma);
        if (mechanical > mass * gas_r * t * r)
            high = r;
        else
            low = r;
    }
    const double r = std::midpoint(low, high);
    const double volume = sphere(r);
    return {r, volume, p + 2. * sigma / r,
        std::fma(stiffening, volume - mass * covolume, mass * std::fma(gas_cv, t, reference))};
}

double redistribution(double mass, double count, double t, double p)
{
    const auto gas = bubble(mass, t, p, 0.);
    return (-8. * pi / 3.) * count * std::fma(tension_T, t - t0, tension0) * gas.radius * gas.radius;
}

struct MaterialState
{
    double number;
    std::vector<double> moles;
    EqmomExpandedMoments moments;
    EqmomQuadratureRule rule;

    EqmomFrozenThermalStock view() const { return {number, moles, moments, rule}; }
};

struct Plan
{
    MaterialState before, after;
    std::vector<std::shared_ptr<const EqmomSubstepReplayRecord>> substeps;
};

std::vector<double> dispersed(const Case& c, const CellSpeciesState& state)
{
    return {state.amount(*c.catalog, 1, SpeciesPhase::Dispersed, c.schema.population())};
}

Plan source_plan(const Case& c, bool lower_dissolution = false, bool complete_film = false)
{
    constexpr double mass = 1.5 * xscale;
    CellSpeciesState species(*c.catalog);
    species.dispersedPopulations.push_back({c.schema.population(), {mass / molecular_weight}});
    species.set_amount(*c.catalog, 1, SpeciesPhase::Dissolved, 8. * xscale / molecular_weight);
    auto moles = dispersed(c, species);
    EqmomPopulationState count{1., eqmom_initialize_monodisperse(c.schema, 1., moles)};
    auto moments = eqmom_unpack_moments(c.schema, count.number, moles, count.shape);
    auto rule = build_eqmom_quadrature(c.schema, moments, invert_eqmom_moments(c.schema, moments));
    Plan plan{{count.number, moles, std::move(moments), std::move(rule)}, {}, {}};
    const auto step = [&](EqmomEventBatch batch)
    {
        batch.family_fingerprint = c.schema.fingerprint();
        batch.step_id = 91;
        batch.substep_id = plan.substeps.size();
        batch.start_time_s = static_cast<double>(plan.substeps.size());
        batch.duration_s = 1.;
        const auto advance = advance_eqmom_population(c.schema, species, count, batch);
        if (!advance.accepted())
            throw std::runtime_error("E2 test setup failed: " + advance.diagnostic);
        plan.substeps.push_back(advance.replay.at(0));
        species = advance.endpoint->species;
        count = advance.endpoint->population;
        plan.after = {count.number, dispersed(c, species), advance.endpoint->moments, advance.endpoint->quadrature};
    };

    if (complete_film)
    {
        EqmomEventBatch film;
        film.lower_outlet = EqmomPhaseExchange::Dissolved;
        film.film = EqmomImplicitFilm{1, 1., [](const EqmomSecondaryPoint&, std::uint32_t)
            { return EqmomFilmValues{1., 1., 16. * xscale / molecular_weight}; }};
        step(film);
        return plan;
    }
    EqmomEventBatch growth;
    growth.growth.emplace();
    const double speed = (lower_dissolution ? -.5 : .75) * xscale;
    growth.growth->affine = {{11, 0., speed, 0.}, {22, 0., speed, 0.}};
    if (lower_dissolution)
        growth.lower_outlet = EqmomPhaseExchange::Dissolved;
    step(growth);
    if (lower_dissolution)
        return plan;

    EqmomEventBatch film;
    film.film = EqmomImplicitFilm{1, 1., [](const EqmomSecondaryPoint&, std::uint32_t)
        { return EqmomFilmValues{.125, 2., 6. * xscale / molecular_weight}; }};
    step(film);

    EqmomEventBatch merger;
    merger.coalescence.constant = 1.;
    step(merger);

    EqmomEventBatch split;
    split.breakup = EqmomBreakupLaw{[](double, std::uint32_t) { return 1.; }, {1., 1.}, {}, {{.25, 1.}}};
    step(split);

    EqmomEventBatch extraction;
    extraction.disappearance = EqmomDisappearanceLaw{
        [](double, std::uint32_t tag) { return tag == 11 ? 1. : 0.; }, {1., 0.}, EqmomReservoirExchange{"vent"}};
    step(extraction);
    return plan;
}

EqmomThermalReplayEvaluation evaluate(const Case& c, const Plan& plan, double pressure, double formation_reference = 0,
    double enthalpy_partial_error = 0, double dissolved_moles = 8. * xscale / molecular_weight)
{
    const auto gas_eos = gas(c, formation_reference);
    const auto liquid_eos = liquid(c, formation_reference);
    const auto gas_h = gas_enthalpy(c, formation_reference, enthalpy_partial_error);
    const auto liquid_h = liquid_enthalpy(c, formation_reference);
    const std::array counterparts{EqmomThermalCounterpartBinding{EqmomPhaseExchange::Dissolved, 0, &liquid_h}};
    const std::array reservoirs{EqmomThermalReservoirBinding{"vent"}};
    EqmomThermalReplayConfig config{c.schema, *gas_eos, c.surface, gas_h, counterparts, reservoirs};
    config.domain.unbounded_tail_certified = true;
    const std::array phases{PhaseThermalState{liquid_eos, {dissolved_moles}, p0}};
    const double liquid_kg = dissolved_moles * c.schema.mixture_molar_mass_kg_per_mol();
    Sum energy, volume;
    energy += liquid_kg * liquid_energy(t0, p0, formation_reference);
    volume += liquid_kg * liquid_volume(p0);
    const double sigma = c.surface.evaluate(t0).sigma_N_per_m;
    for (const auto& sample : plan.before.rule.points)
    {
        const auto initial = bubble(sample.physical_mass_kg, t0, p0, formation_reference, sigma);
        energy += sample.weight * initial.internal_energy;
        volume += sample.weight * initial.volume;
    }
    const EqmomCellThermalInput input{
        plan.before.view(), plan.after.view(), phases, plan.substeps, energy.value(), volume.value()};
    try
    {
        return evaluate_eqmom_thermal_replay(config, input, pressure);
    }
    catch (const std::domain_error& error)
    {
        throw std::domain_error("Replay fixture at pressure " + std::to_string(pressure) + ", formation reference " +
                                std::to_string(formation_reference) + ": " + error.what());
    }
}

void near(double actual, double expected, double relative = 2e-11)
{
    EXPECT_NEAR(actual, expected, relative * std::abs(expected));
}

void expect_replay_point_bits(const EqmomGasReplayPoint& cached, const EqmomGasReplayPoint& uncached)
{
    const auto compare = [](std::span<const double> left, std::span<const double> right)
    {
        ASSERT_EQ(left.size(), right.size());
        for (std::size_t i = 0; i < left.size(); ++i)
            EXPECT_EQ(std::bit_cast<std::uint64_t>(left[i]), std::bit_cast<std::uint64_t>(right[i])) << i;
    };
    const auto scalars = [](const EqmomGasReplayPoint& point)
    {
        const auto& n = point.node;
        const auto& eos = n.point;
        return std::array{n.count, n.mass_kg, n.radius_m, n.diameter_m, n.volume_m3, n.area_m2, n.absolute_pressure_pa,
            n.laplace_pressure_pa, n.stability_margin, n.internal_energy_J, n.carrier_enthalpy_J, n.dr_dp_l, n.dr_dT,
            n.dp_a_dp_l, n.dp_a_dT, n.dvolume_dp_l, n.dvolume_dT, n.darea_dp_l, n.darea_dT, n.dinternal_energy_dp_l,
            n.dinternal_energy_dT, n.dcarrier_enthalpy_dp_l, n.dcarrier_enthalpy_dT, eos.density, eos.internal_energy,
            eos.enthalpy, eos.internal_energy_temperature, eos.internal_energy_pressure, eos.density_temperature,
            eos.density_pressure, eos.dynamic_viscosity, eos.thermal_conductivity, point.internal_pressure_tangent};
    };
    compare(scalars(cached), scalars(uncached));
    compare(cached.node.point.fugacities, uncached.node.point.fugacities);
    compare(cached.node.point.chemical_potentials, uncached.node.point.chemical_potentials);
    compare(cached.molar_enthalpy, uncached.molar_enthalpy);
    compare(cached.enthalpy_temperature, uncached.enthalpy_temperature);
    compare(cached.enthalpy_pressure, uncached.enthalpy_pressure);
    compare(cached.enthalpy_pressure_tangent, uncached.enthalpy_pressure_tangent);
}

TEST(EqmomCapillaryThermodynamicsTest, SharedGasPressureSamplesPreserveDistinctNodes)
{
    struct RestoreRounding
    {
        int saved = std::fegetround();
        ~RestoreRounding() { std::fesetround(saved); }
    } restore;
    ASSERT_EQ(std::fesetround(FE_TONEAREST), 0);
    const family_reference::Population population(8);
    constexpr ThermodynamicBounds bounds{250., 480., 100., 1e7};
    const auto gas = make_ideal_gas_mixture(population.species, {{22.5, 300., 250.}}, bounds);
    const MixtureThermodynamics uncached(population.species, bounds, EOSKind::Gas,
        [&](double temperature, double pressure, std::span<const double> fractions)
        { return gas->evaluate(temperature, pressure, fractions); });

    for (const double sigma : {0., .06})
        for (const bool change_rounding : {false, true})
        {
            SCOPED_TRACE(testing::Message() << "sigma=" << sigma << ", change rounding=" << change_rounding);
            const auto trial = [&](const MixtureThermodynamics& eos)
            {
                EXPECT_EQ(std::fesetround(FE_TONEAREST), 0);
                std::size_t calls = 0;
                const SurfaceTensionLaw law("shared-pressure-samples", 1, bounds.minimum_temperature,
                    bounds.maximum_temperature, sigma == 0,
                    [&](double)
                    {
                        // The family and first node are sampled before the transition.
                        if (++calls == 3 && change_rounding)
                            EXPECT_EQ(std::fesetround(FE_UPWARD), 0);
                        return SurfaceTensionPoint{sigma, 0.};
                    });
                auto result = population.solve(eos, law, 340., 1e5);
                EXPECT_EQ(calls, population.rule.points.size() + 1);
                EXPECT_EQ(std::fegetround(), change_rounding ? FE_UPWARD : FE_TONEAREST);
                return result;
            };
            const auto expected = trial(uncached);
            const auto actual = trial(*gas);
            ASSERT_EQ(actual.points.size(), population.rule.points.size());
            ASSERT_EQ(actual.points.size(), expected.points.size());
            for (std::size_t i = 0; i < actual.points.size(); ++i)
                expect_replay_point_bits({actual.points[i].node}, {expected.points[i].node});
            EXPECT_EQ(std::bit_cast<std::uint64_t>(actual.total_volume_m3),
                std::bit_cast<std::uint64_t>(expected.total_volume_m3));
            EXPECT_EQ(std::bit_cast<std::uint64_t>(actual.dtotal_volume_dp_l),
                std::bit_cast<std::uint64_t>(expected.dtotal_volume_dp_l));
        }
}

TEST(EqmomThermalReplayTest, CapillaryCachePreservesReceiptBitsAndLatchesProviderRoundingChanges)
{
    struct RestoreRounding
    {
        int saved = std::fegetround();
        ~RestoreRounding() { std::fesetround(saved); }
    } restore;
    ASSERT_EQ(std::fesetround(FE_TONEAREST), 0);
    const Case c;
    constexpr double mass = 2.5 * xscale;
    const std::vector native{mass / molecular_weight};
    CellSpeciesState stocks(*c.catalog);
    stocks.dispersedPopulations.push_back({c.schema.population(), native});
    const EqmomPopulationState pre{1., eqmom_initialize_monodisperse(c.schema, 1., native)};
    auto moments = eqmom_unpack_moments(c.schema, pre.number, native, pre.shape);
    auto rule = build_eqmom_quadrature(c.schema, moments, invert_eqmom_moments(c.schema, moments));
    EqmomEventBatch events;
    events.family_fingerprint = c.schema.fingerprint();
    events.step_id = 11;
    events.substep_id = 3;
    events.duration_s = 1.;
    events.breakup = EqmomBreakupLaw{[](double, std::uint32_t) { return .25; }, {0., 1.}, {}, {{.5, 1.}}};
    const auto update = advance_eqmom_population(c.schema, stocks, pre, events);
    ASSERT_TRUE(update.accepted()) << update.diagnostic;
    ASSERT_EQ(update.replay.size(), 1u);
    auto record = std::make_shared<EqmomSubstepReplayRecord>(*update.replay.front());
    ASSERT_EQ(record->allocations.size(), 1u);
    record->allocations.push_back(record->allocations.front());
    record->allocations[0].count *= .25;
    record->allocations[1].count *= .75;
    ASSERT_NE(record->allocations[0].count, record->allocations[1].count);
    ASSERT_EQ(record->allocations.front().product_mass_kg, record->allocations.front().second_product_mass_kg);

    const auto& endpoint = *update.endpoint;
    const Plan plan{{pre.number, native, std::move(moments), std::move(rule)},
        {endpoint.population.number, dispersed(c, endpoint.species), endpoint.moments, endpoint.quadrature}, {record}};
    const auto eos = gas(c, 0.);
    const std::array fractions{1.};
    const auto initial = solve_qbmm_capillary_node(*eos, fractions, c.surface, mass, pre.number, t0, p0);
    EqmomCellThermalInput input{
        plan.before.view(), plan.after.view(), {}, plan.substeps, initial.internal_energy_J, initial.volume_m3};

    enum class Transition
    {
        None,
        Tension,
        Gas
    };
    const auto trial = [&](Transition transition)
    {
        std::size_t calls = 0, switches = 0, resumes = 0;
        const auto base = gas_enthalpy(c, 0.);
        const PartialMolarEnthalpyLaw enthalpy{base.metadata, base.bounds,
            [&](double t, double p, std::span<const double> x)
            {
                ++calls;
                return base.evaluate(t, p, x);
            }};
        // Switch on the first new mass after the donor cache is populated.
        // The next EOS evaluation restores nearest before computing its properties.
        const SurfaceTensionLaw surface("rounding-transition", 1, limits.minimum_temperature,
            limits.maximum_temperature, false,
            [&](double t)
            {
                const auto value = c.surface.evaluate(t);
                if (transition == Transition::Tension && calls == 1 && switches == 0)
                {
                    EXPECT_EQ(std::fesetround(FE_UPWARD), 0);
                    ++switches;
                }
                return value;
            });
        const MixtureThermodynamics observed(c.catalog, limits, EOSKind::Gas,
            [&](double t, double p, std::span<const double> x)
            {
                if (resumes != switches)
                {
                    EXPECT_EQ(std::fegetround(), FE_UPWARD);
                    EXPECT_EQ(std::fesetround(FE_TONEAREST), 0);
                    ++resumes;
                }
                auto point = eos->evaluate(t, p, x);
                if (transition == Transition::Gas && calls == 1 && switches == 0)
                {
                    EXPECT_EQ(std::fesetround(FE_UPWARD), 0);
                    ++switches;
                }
                return point;
            });
        const EqmomThermalReplayConfig config{c.schema, observed, surface, enthalpy, {}, {}, {}, {false, true}};
        auto result = evaluate_eqmom_thermal_replay(config, input, p0);
        EXPECT_EQ(std::fegetround(), FE_TONEAREST);
        return std::tuple{std::move(result), calls, switches, resumes};
    };

    const auto [cached, cached_calls, no_switches, no_resumes] = trial(Transition::None);
    EXPECT_EQ(cached_calls, 2u);
    EXPECT_EQ(no_switches, 0u);
    EXPECT_EQ(no_resumes, 0u);
    ASSERT_EQ(cached.materials.size(), 2u);
    for (const auto transition : {Transition::Tension, Transition::Gas})
    {
        const auto [fresh, calls, switches, resumes] = trial(transition);
        EXPECT_EQ(calls, 6u);
        EXPECT_EQ(switches, 1u);
        EXPECT_EQ(resumes, 1u);
        ASSERT_EQ(cached.materials.size(), fresh.materials.size());
        for (std::size_t i = 0; i < cached.materials.size(); ++i)
        {
            const auto& a = cached.materials[i];
            const auto& b = fresh.materials[i];
            ASSERT_EQ(a.donors.size(), 1u);
            ASSERT_EQ(b.donors.size(), 1u);
            ASSERT_EQ(a.products.size(), 2u);
            ASSERT_EQ(b.products.size(), 2u);
            EXPECT_EQ(a.donors[0].node.count, record->allocations[i].count);
            expect_replay_point_bits(a.donors[0], b.donors[0]);
            for (std::size_t j = 0; j < a.products.size(); ++j)
            {
                EXPECT_EQ(a.products[j].node.count, record->allocations[i].count);
                // An EOS callback can change the first pressure solve's actual arithmetic.
                if (transition == Transition::Tension || i != 0 || j != 0)
                    expect_replay_point_bits(a.products[j], b.products[j]);
            }
        }
        EXPECT_EQ(std::bit_cast<std::uint64_t>(cached.final.temperature_K),
            std::bit_cast<std::uint64_t>(fresh.final.temperature_K));
        EXPECT_EQ(std::bit_cast<std::uint64_t>(cached.final.total_volume_m3),
            std::bit_cast<std::uint64_t>(fresh.final.total_volume_m3));
    }

    auto poisoned = std::make_shared<EqmomSubstepReplayRecord>(*record);
    poisoned->allocations[1].product_mass_kg = 0x1p-40 * xscale;
    poisoned->allocations[1].second_product_mass_kg =
        poisoned->allocations[1].donor_mass_kg - poisoned->allocations[1].product_mass_kg;
    const std::array<std::shared_ptr<const EqmomSubstepReplayRecord>, 1> poisoned_plan{poisoned};
    input.substeps = poisoned_plan;
    const auto enthalpy = gas_enthalpy(c, 0.);
    const EqmomThermalReplayConfig config{c.schema, *eos, c.surface, enthalpy, {}, {}, {}, {false, true}};
    try
    {
        (void) evaluate_eqmom_thermal_replay(config, input, p0);
        FAIL() << "An out-of-branch daughter was admitted.";
    }
    catch (const std::domain_error& error)
    {
        const std::string_view message = error.what();
        for (const std::string_view field : {"stage Unsplit", "step 11", "substep 3", "ordinal 1", "Breakup product",
                 "donor_kg=", "product_kg=", "T_K=", "p_l_Pa="})
            EXPECT_NE(message.find(field), std::string_view::npos) << message;
    }
}

TEST(EqmomThermalReplayTest, CompleteFilmDissolutionReplaysExactVacuum)
{
    const Case c;
    const auto plan = source_plan(c, false, true);
    ASSERT_EQ(plan.after.number, 0.);
    ASSERT_TRUE(plan.substeps.front()->dissolved_film);
    EXPECT_TRUE(plan.substeps.front()->dissolved_film->exhausted_original_stock);
    const auto replay = evaluate(c, plan, p0);
    ASSERT_EQ(replay.materials.size(), 2u);
    const auto& resize = replay.materials.front();
    ASSERT_EQ(resize.products.size(), 1u);
    EXPECT_EQ(resize.products.front().node.mass_kg, xscale);
    near(resize.family_mole_change.front(), -.5 * xscale / molecular_weight);
    const auto& terminal = replay.materials.back();
    EXPECT_EQ(terminal.kind, EqmomAllocationKind::LowerOutlet);
    near(terminal.family_mole_change.front(), -xscale / molecular_weight);
    ASSERT_EQ(replay.disappearances.size(), 1u);
    EXPECT_EQ(replay.disappearances.front().mass_kg, xscale);
    EXPECT_TRUE(replay.final.family.points.empty());
}

TEST(EqmomThermalReplayTest, ExplicitLegacyFilmAllocationsKeepTheirTerminalGeometry)
{
    const Case c;
    auto plan = source_plan(c, false, true);
    const auto production = plan.substeps.front();
    ASSERT_TRUE(production->dissolved_film);
    constexpr double original = 1.5 * xscale;
    constexpr double starting_dissolved = 8. * xscale / molecular_weight;
    const std::array cases{
        std::pair{0., false}, std::pair{.5 * xscale, false}, std::pair{0., true}, std::pair{.5 * xscale, true}};
    for (const auto& [legacy_mass, grouped] : cases)
    {
        SCOPED_TRACE(testing::Message() << "mass=" << legacy_mass << " grouped=" << grouped);
        auto record = std::make_shared<EqmomSubstepReplayRecord>(*production);
        record->dissolved_film->includes_lower_outlet = grouped;
        record->dissolved_film->grouped_material.reset();
        if (grouped)
        {
            eqmom_source_detail::FilmMaterial material;
            material.add(1., original, legacy_mass, xscale);
            record->dissolved_film->grouped_material = material.groups(c.schema, 0);
        }
        record->allocations = {{EqmomAllocationKind::Film, 1., 0, {}, original, 0., legacy_mass, 0.,
                                   EqmomPhaseExchange::Dissolved, {(legacy_mass - original) / molecular_weight}},
            {EqmomAllocationKind::LowerOutlet, 1., 0, {}, legacy_mass}};
        if (legacy_mass > 0.)
        {
            auto& outlet = record->allocations.back();
            outlet.counterpart = EqmomPhaseExchange::Dissolved;
            outlet.family_mole_change = {-legacy_mass / molecular_weight};
        }
        plan.substeps.front() = std::move(record);
        const auto replay = evaluate(c, plan, p0);
        ASSERT_EQ(replay.materials.size(), 2u);
        ASSERT_EQ(replay.disappearances.size(), legacy_mass > 0. ? 1u : 0u);
        EXPECT_TRUE(replay.final.family.points.empty());
        near(replay.final.phases.front().moles.front(), starting_dissolved + original / molecular_weight);
        const auto& film = replay.materials.front();
        const auto& outlet = replay.materials.back();
        const double temperature = replay.anchors.front().temperature_K;
        const auto h = [&](double kg)
        { return (gas_cv + gas_r) * temperature + covolume * bubble(kg, temperature, p0, 0.).q; };
        near(film.family_energy_J, (legacy_mass - original) * h(original));
        if (legacy_mass > 0.)
        {
            ASSERT_EQ(film.products.size(), 1u);
            EXPECT_EQ(film.products.front().node.mass_kg, legacy_mass);
            near(outlet.family_energy_J, -legacy_mass * h(legacy_mass));
            near(replay.disappearances.front().recipient_energy_J, redistribution(legacy_mass, 1., temperature, p0));
            EXPECT_EQ(replay.disappearances.front().mass_kg, legacy_mass);
        }
        else
        {
            EXPECT_TRUE(film.products.empty());
            EXPECT_TRUE(outlet.donors.empty());
            EXPECT_EQ(outlet.family_energy_J, 0.);
        }
    }
}

Plan atomic_film_plan(const Case& c, double mass, double dissolved, double unrestricted_mass)
{
    const auto& schema = c.schema;
    const auto species = c.catalog->species().front().id;
    const double molar_mass = schema.mixture_molar_mass_kg_per_mol();
    const std::vector moles{mass / molar_mass};
    CellSpeciesState stocks(*c.catalog);
    stocks.dispersedPopulations.push_back({schema.population(), moles});
    stocks.set_amount(*c.catalog, species, SpeciesPhase::Dissolved, dissolved);
    const EqmomPopulationState state{1., eqmom_initialize_monodisperse(schema, 1., moles)};
    auto moments = eqmom_unpack_moments(schema, 1., moles, state.shape);
    auto rule = build_eqmom_quadrature(schema, moments, invert_eqmom_moments(schema, moments));
    EqmomEventBatch events;
    events.family_fingerprint = schema.fingerprint();
    events.duration_s = 1.;
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    // With one donor, unit coefficient and liquid volume, the unrestricted
    // implicit solve transfers (initial dissolved - equilibrium) / 2.
    const double donor_mass = rule.points.at(0).physical_mass_kg;
    const double equilibrium = dissolved + 2. * (donor_mass - unrestricted_mass) / molar_mass;
    const double predicted = std::fma(.5 * (dissolved - equilibrium), molar_mass, donor_mass);
    EXPECT_NEAR(predicted, unrestricted_mass, 4. * std::numeric_limits<double>::epsilon() * donor_mass);
    events.film = EqmomImplicitFilm{
        species, 1., [=](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{1., 1., equilibrium}; }};
    const auto advance = advance_eqmom_population(schema, stocks, state, events);
    if (!advance.accepted())
        throw std::runtime_error("Atomic film fixture failed: " + advance.diagnostic);
    const auto& endpoint = *advance.endpoint;
    return {{1., moles, std::move(moments), std::move(rule)},
        {endpoint.population.number, endpoint.species.dispersedPopulations.front().amounts, endpoint.moments,
            endpoint.quadrature},
        advance.replay};
}

TEST(EqmomThermalReplayTest, DissolvedOutletAdmitsTheMinimumForSubminimumHydrogenFilmProducts)
{
    constexpr double lower = 1.8667888253607224e-22, donor = 1.975551064e-22;
    constexpr double molar_mass = eqmom_test::hydrogen_kg_per_mol, dissolved = 8. * donor / molar_mass;
    const auto catalog = std::make_shared<const SpeciesCatalog>(std::vector<SpeciesDefinition>{
        {1, "H2", molar_mass, {{"H", 2}}, {SpeciesPhase::Dissolved, SpeciesPhase::Dispersed}}});
    constexpr double sigma0 = .00025, sigma_T = -1e-7;
    const Case c({catalog, catalog->fingerprint(), "replay", GasRole{}, lower, {{1, 1.}},
                     {{lower, 2 * lower, EqmomKernelKind::Beta, 1, 4, 11}},
                     EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum, EqmomUpperBoundaryPolicy::FiniteOutletRequired},
        {"subminimum-product-tension", 1, 270., 520., false,
            [](double t) { return SurfaceTensionPoint{std::fma(sigma_T, t - t0, sigma0), sigma_T}; }});
    constexpr std::array unrestricted_masses{8.430285755143382e-29, 8.432262945067408e-29, 8.439456106985695e-29,
        8.438138536124598e-29, 8.437253463132056e-29, 8.432010302931473e-29, +0., -1e-28};
    for (const double unrestricted : unrestricted_masses)
    {
        SCOPED_TRACE(unrestricted);
        if (unrestricted > 0.)
            EXPECT_GT(bubble(unrestricted, t0, p0, 0., sigma0).q, limits.maximum_pressure);
        EXPECT_LT(bubble(lower, t0, p0, 0., sigma0).q, limits.maximum_pressure);
        const auto plan = atomic_film_plan(c, donor, dissolved, unrestricted);
        ASSERT_EQ(plan.substeps.size(), 1u);
        const auto& record = *plan.substeps.front();
        ASSERT_EQ(record.allocations.size(), 2u);
        const auto& film = record.allocations.front();
        const auto& outlet = record.allocations.back();
        EXPECT_EQ(film.kind, EqmomAllocationKind::Film);
        EXPECT_EQ(outlet.kind, EqmomAllocationKind::LowerOutlet);
        EXPECT_EQ(film.count, 1.);
        EXPECT_EQ(outlet.count, 1.);
        near(film.donor_mass_kg, donor);
        EXPECT_EQ(film.product_mass_kg, lower);
        EXPECT_EQ(outlet.donor_mass_kg, lower);
        EXPECT_EQ(outlet.product_mass_kg, 0.);
        EXPECT_EQ(plan.after.number, 0.);
        EXPECT_EQ(plan.after.moles.front(), 0.);
        for (std::size_t k = 0; k < plan.before.moments.moments.size(); ++k)
        {
            EXPECT_EQ(plan.after.moments.moments[k], 0.);
            near(record.signed_moment_change.moments.at(k), -plan.before.moments.moments[k]);
        }
        ASSERT_EQ(film.family_mole_change.size(), 1u);
        ASSERT_EQ(outlet.family_mole_change.size(), 1u);
        near(film.family_mole_change.front() * molar_mass, lower - donor);
        near(outlet.family_mole_change.front() * molar_mass, -lower);
        near((film.family_mole_change.front() + outlet.family_mole_change.front()) * molar_mass, -donor);

        const auto at = [&](double p) { return evaluate(c, plan, p, 0., 0., dissolved); };
        const auto center = at(p0);
        constexpr double dp = 8.;
        const auto low = at(p0 - dp), high = at(p0 + dp);
        ASSERT_EQ(center.materials.size(), 2u);
        ASSERT_EQ(center.disappearances.size(), 1u);
        EXPECT_TRUE(center.final.family.points.empty());
        near(center.final.phases.front().moles.front(), dissolved + donor / molar_mass);
        EXPECT_EQ(center.external_energy_J, 0.);
        EXPECT_EQ(center.external_energy_pressure_tangent, 0.);
        const double t = center.anchors.front().temperature_K;
        const double sigma = c.surface.evaluate(t).sigma_N_per_m;
        near(t, t0);
        for (std::size_t i = 0; i < center.materials.size(); ++i)
        {
            const double from = i == 0 ? donor : lower;
            const double to = i == 0 ? lower : 0.;
            const auto& material = center.materials[i];
            ASSERT_EQ(material.donors.size(), 1u);
            const auto reference = bubble(from, t, p0, 0., sigma);
            near(material.donors.front().node.absolute_pressure_pa, reference.q);
            near(material.family_energy_J, (to - from) * ((gas_cv + gas_r) * t + covolume * reference.q));
            EXPECT_EQ(material.family_energy_J, -material.counterpart_energy_J);
            EXPECT_EQ(material.family_energy_pressure_tangent, -material.counterpart_energy_pressure_tangent);
            near(material.family_energy_pressure_tangent,
                (high.materials.at(i).family_energy_J - low.materials.at(i).family_energy_J) / (2. * dp), 3e-6);
        }
        const auto& terminal = center.disappearances.front();
        EXPECT_EQ(terminal.mass_kg, lower);
        EXPECT_EQ(terminal.count, 1.);
        const auto boundary = bubble(lower, t, p0, 0., sigma);
        near(terminal.recipient_energy_J, (-8. * pi / 3.) * sigma * boundary.radius * boundary.radius);
        near(terminal.recipient_energy_pressure_tangent,
            (high.disappearances.at(0).recipient_energy_J - low.disappearances.at(0).recipient_energy_J) / (2. * dp),
            3e-6);
        const auto initial_gas = bubble(donor, t0, p0, 0., sigma0);
        const double initial_enthalpy = initial_gas.internal_energy + p0 * initial_gas.volume +
                                        dissolved * molar_mass * (liquid_energy(t0, p0, 0.) + p0 * liquid_volume(p0));
        near(center.final.total_internal_energy_J + p0 * center.final.total_volume_m3, initial_enthalpy);
    }
}

TEST(EqmomThermalReplayTest, LowerBoundaryAtomExitsOnlyWhenShrinking)
{
    const Case c;
    constexpr double dissolved = 8. * xscale / molecular_weight;
    for (const double unrestricted : {xscale, 0., -std::numeric_limits<double>::epsilon() * xscale})
    {
        SCOPED_TRACE(unrestricted);
        const auto plan = atomic_film_plan(c, xscale, dissolved, unrestricted);
        const auto replay = evaluate(c, plan, p0);
        if (unrestricted == xscale)
        {
            EXPECT_EQ(plan.after.number, 1.);
            EXPECT_EQ(plan.after.moments.moments, plan.before.moments.moments);
            EXPECT_TRUE(replay.disappearances.empty());
            EXPECT_EQ(replay.final.phases.front().moles.front(), dissolved);
            for (const auto& material : replay.materials)
                EXPECT_EQ(material.family_energy_J, 0.);
            continue;
        }
        EXPECT_EQ(plan.after.number, 0.);
        ASSERT_EQ(replay.materials.size(), 2u);
        const auto& film = replay.materials.front();
        ASSERT_EQ(film.donors.size(), 1u);
        ASSERT_EQ(film.products.size(), 1u);
        EXPECT_EQ(film.donors.front().node.mass_kg, xscale);
        EXPECT_EQ(film.products.front().node.mass_kg, xscale);
        EXPECT_EQ(film.family_mole_change.front(), 0.);
        EXPECT_EQ(film.family_energy_J, 0.);
        EXPECT_EQ(film.family_energy_pressure_tangent, 0.);
        ASSERT_EQ(replay.disappearances.size(), 1u);
        EXPECT_EQ(replay.disappearances.front().mass_kg, xscale);
        EXPECT_EQ(replay.disappearances.front().count, 1.);
        near(replay.final.phases.front().moles.front(), dissolved + xscale / molecular_weight);
    }
}

TEST(EqmomThermalReplayTest, ConditionalFilmKeepsAnIndependentHardCutReservoirSeparate)
{
    const Case c;
    constexpr double unit = xscale / molecular_weight;
    const std::vector moles{1.5 * unit};
    CellSpeciesState stocks(*c.catalog);
    stocks.dispersedPopulations.push_back({c.schema.population(), moles});
    stocks.set_amount(*c.catalog, 1, SpeciesPhase::Dissolved, 8. * unit);
    const EqmomPopulationState pre{1., eqmom_initialize_monodisperse(c.schema, 1., moles)};
    auto moments = eqmom_unpack_moments(c.schema, 1., moles, pre.shape);
    auto rule = build_eqmom_quadrature(c.schema, moments, invert_eqmom_moments(c.schema, moments));
    EqmomEventBatch events;
    events.family_fingerprint = c.schema.fingerprint();
    events.duration_s = 1.;
    events.birth_equilibrium_mol_per_m3 = 8. * unit;
    events.film = EqmomImplicitFilm{
        1, 1., [](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{1., 1., 8.75 * unit}; }};
    events.lower_outlet = EqmomReservoirExchange{"vent"};
    events.birth_atoms = {{1., 2.5 * xscale, EqmomPhaseExchange::Dissolved}};
    const auto update = advance_eqmom_population(c.schema, stocks, pre, events);
    ASSERT_TRUE(update.accepted()) << update.diagnostic;
    const auto& after = *update.endpoint;
    const Plan plan{{1., moles, std::move(moments), std::move(rule)},
        {after.population.number, dispersed(c, after.species), after.moments, after.quadrature}, update.replay};
    // Half the donor dissolves and supports births. The vent takes the other half.
    const auto replay = evaluate(c, plan, p0);
    ASSERT_EQ(replay.materials.size(), 3u);
    EXPECT_EQ(replay.materials[1].kind, EqmomAllocationKind::LowerOutlet);
    near(replay.materials[1].family_mole_change.front(), -.75 * unit);
    near(replay.materials[2].family_mole_change.front(), .75 * unit);
    near(replay.final.phases.front().moles.front(), 8. * unit);
    near(replay.final.family.total_mass_kg, .75 * xscale);
    EXPECT_LT(replay.external_energy_J, 0.);
}

TEST(EqmomThermalReplayTest, OverlapRoutesUseConditionalCrossingMassAtEachJoin)
{
    const Case base;
    constexpr auto cubic = EqmomCoordinateKind::CubeRootPhysicalMass;
    const Case c({base.catalog, base.catalog->fingerprint(), "replay", GasRole{}, xscale, {{1, 1.}},
                     {{xscale / 8, xscale, EqmomKernelKind::Beta, 2, 4, 11, cubic},
                         {.421875 * xscale, 8. * xscale, EqmomKernelKind::Beta, 2, 4, 22, cubic},
                         {3.375 * xscale, std::numeric_limits<double>::infinity(), EqmomKernelKind::ShiftedGamma, 2, 4,
                             33, cubic}},
                     EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum},
        base.surface);
    // Integrate u^3 s(1-s) over the traversed root intervals [7/8,1] and
    // [3/2,7/4], then divide by the integrated s(1-s).
    constexpr double before_mass = (343. / 512.) * xscale, after_mass = (343. / 64.) * xscale;
    constexpr std::array crossing_mass{(8049. / 10240.) * xscale, (5839. / 1280.) * xscale};
    constexpr double dissolved = 64. * xscale / molecular_weight;
    constexpr double uptake = (after_mass - before_mass) / molecular_weight;
    const std::vector<double> native{before_mass / molecular_weight};
    CellSpeciesState species(*c.catalog);
    species.dispersedPopulations.push_back({c.schema.population(), native});
    species.set_amount(*c.catalog, 1, SpeciesPhase::Dissolved, dissolved);
    const EqmomPopulationState original{1., eqmom_initialize_monodisperse(c.schema, 1., native)};
    auto moments = eqmom_unpack_moments(c.schema, 1., native, original.shape);
    auto rule = build_eqmom_quadrature(c.schema, moments, invert_eqmom_moments(c.schema, moments));
    EqmomEventBatch film;
    film.family_fingerprint = c.schema.fingerprint();
    film.duration_s = 1.;
    film.film = EqmomImplicitFilm{1, 1.,
        [](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{1., 1., dissolved - 2 * uptake}; }};
    const auto advance = advance_eqmom_population(c.schema, species, original, film);
    ASSERT_TRUE(advance.accepted()) << advance.diagnostic;
    const auto& endpoint = *advance.endpoint;
    const Plan plan{{1., native, std::move(moments), std::move(rule)},
        {endpoint.population.number, dispersed(c, endpoint.species), endpoint.moments, endpoint.quadrature},
        advance.replay};
    const auto recovered = evaluate(c, plan, p0, 0., 0., dissolved);
    ASSERT_EQ(recovered.materials.size(), 1u);
    EXPECT_EQ(recovered.materials.front().kind, EqmomAllocationKind::Film);
    near(recovered.materials.front().family_mole_change.front(), uptake);
    near(recovered.final.family.total_mass_kg, after_mass);
    near(recovered.final.phases[0].moles[0], dissolved - uptake);
    std::array<Sum, 2> thermal_counts;
    for (const auto& receipt : recovered.interfaces)
    {
        const auto join = receipt.right_segment - 1;
        thermal_counts.at(join) += receipt.forward_count;
        EXPECT_EQ(receipt.backward_count, 0.);
        near(receipt.common_state.node.mass_kg, crossing_mass.at(join));
        EXPECT_EQ(receipt.redistribution_J, 0.);
    }
    const auto transfers = evaluate_eqmom_join_transfers(c.schema, advance.replay,
        [&](std::size_t label, double mass)
        {
            EXPECT_EQ(label, 0u);
            near(mass, before_mass);
            return std::array{2., 0., -3.};
        });
    ASSERT_EQ(transfers.joins.size(), 2u);
    EXPECT_EQ(transfers.duration_s, 1.);
    for (std::size_t i = 0; i < transfers.joins.size(); ++i)
    {
        const double expected_count = i == 0 ? 1. : .5;
        const double expected_kg = expected_count * crossing_mass[i];
        const auto& traffic = transfers.joins[i].forward;
        near(thermal_counts[i].value(), expected_count);
        near(traffic.count, expected_count);
        near(traffic.mass_kg, expected_kg);
        near(traffic.species_moles.front(), expected_kg / molecular_weight);
        near(traffic.impulse_kg_m_per_s[0], 2. * expected_kg);
        near(traffic.impulse_kg_m_per_s[2], -3. * expected_kg);
        const auto gain = traffic.recipient_force_N(transfers.duration_s);
        const auto loss = traffic.donor_force_N(transfers.duration_s);
        for (std::size_t d = 0; d < gain.size(); ++d)
            EXPECT_EQ(gain[d] + loss[d], 0.);
        EXPECT_EQ(transfers.joins[i].backward.count, 0.);
    }

    auto tampered = plan;
    auto record = std::make_shared<EqmomSubstepReplayRecord>(*plan.substeps.front());
    auto route = std::ranges::find(
        record->allocations, EqmomAllocationKind::FilmDestination, &EqmomFrozenAllocationReceipt::kind);
    ASSERT_NE(route, record->allocations.end());
    route->count = std::nextafter(route->count, 0.);
    tampered.substeps.front() = record;
    EXPECT_THROW((void) evaluate(c, tampered, p0, 0., 0., dissolved), std::invalid_argument);
}

void check_retained_film_replay(const EqmomSubstepReplayRecord& record, const EqmomThermalReplayEvaluation& replay)
{
    EXPECT_TRUE(replay.interfaces.empty());
    EXPECT_TRUE(replay.disappearances.empty());
    EXPECT_EQ(replay.external_energy_J, 0.);
    EXPECT_EQ(replay.external_energy_pressure_tangent, 0.);
    std::size_t material = 0;
    for (std::size_t i = 0; i < record.allocations.size(); ++i)
    {
        const auto& allocation = record.allocations[i];
        if (allocation.kind == EqmomAllocationKind::FilmDestination)
            continue;
        ASSERT_EQ(allocation.kind, EqmomAllocationKind::Film);
        ASSERT_LT(material, replay.materials.size());
        const auto& entry = replay.materials[material++];
        EXPECT_EQ(entry.allocation, i);
        EXPECT_EQ(entry.family_mole_change, allocation.family_mole_change);
        ASSERT_EQ(entry.donors.size(), 1u);
        ASSERT_EQ(entry.products.size(), 1u);
        EXPECT_EQ(entry.donors.front().node.count, allocation.count);
        EXPECT_EQ(entry.products.front().node.count, allocation.count);
        EXPECT_EQ(entry.donors.front().node.mass_kg, allocation.donor_mass_kg);
        EXPECT_EQ(entry.products.front().node.mass_kg, allocation.product_mass_kg);
    }
    EXPECT_GT(material, 0u);
    EXPECT_EQ(material, replay.materials.size());
}

TEST(EqmomThermalReplayTest, FilmReplaysDonorLabelForSubnormalReceiverCurvature)
{
    const Case base;
    constexpr auto cubic = EqmomCoordinateKind::CubeRootPhysicalMass;
    const Case c(
        {base.catalog, base.catalog->fingerprint(), "replay", GasRole{}, 1., {{1, 1.}},
            {{.125, 1., EqmomKernelKind::Beta, 1, 4, 11, cubic}, {.421875, 8., EqmomKernelKind::Beta, 1, 4, 22, cubic}},
            EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum, EqmomUpperBoundaryPolicy::FiniteOutletRequired,
            {.inversion = EqmomInversionVersion::StrictCentered, .packing = EqmomPackingVersion::NativeCubicBeta1}},
        base.surface);
    constexpr double count = 0x1p-975;
    constexpr double before_mass = 125. / 512., after_root = .75 + 0x1p-14;
    constexpr double after_mass = after_root * after_root * after_root;
    constexpr double uptake_per_bubble = (after_mass - before_mass) / molecular_weight;
    constexpr double dissolved = 64. * count;
    const std::vector<double> native{count * before_mass / molecular_weight};
    CellSpeciesState species(*c.catalog);
    species.dispersedPopulations.push_back({c.schema.population(), native});
    species.set_amount(*c.catalog, 1, SpeciesPhase::Dissolved, dissolved);
    const EqmomPopulationState original{count, eqmom_initialize_monodisperse(c.schema, count, native)};
    auto moments = eqmom_unpack_moments(c.schema, count, native, original.shape);
    auto rule = build_eqmom_quadrature(c.schema, moments, invert_eqmom_moments(c.schema, moments));
    EqmomEventBatch film;
    film.family_fingerprint = c.schema.fingerprint();
    film.duration_s = 1.;
    film.film = EqmomImplicitFilm{1, count, [](const EqmomSecondaryPoint&, std::uint32_t)
        { return EqmomFilmValues{1., 1., 64. - 2. * uptake_per_bubble}; }};
    const EqmomSourceControls controls{.minimum_overlap_transfer_mass_kg = 0.};
    const auto advance = advance_eqmom_population(c.schema, species, original, film, controls);
    ASSERT_TRUE(advance.accepted()) << advance.diagnostic;
    ASSERT_EQ(advance.replay.size(), 1u);
    const auto& record = *advance.replay.front();
    ASSERT_TRUE(record.dissolved_film);
    ASSERT_EQ(record.dissolved_film->retention.size(), c.schema.segments().size());
    EXPECT_TRUE(record.dissolved_film->retention[0].forward);
    EXPECT_EQ(record.crossings.at(0).forward_count, 0.);
    ASSERT_EQ(record.allocations.size(), 2u);
    const auto& route = record.allocations.back();
    ASSERT_EQ(route.kind, EqmomAllocationKind::FilmDestination);
    ASSERT_EQ(route.donor_segment, 0u);
    ASSERT_EQ(route.second_donor_segment, 0u);
    EXPECT_EQ(route.count, count);
    near(route.product_mass_kg, after_mass);
    ASSERT_LT(route.donor_mass_kg, c.schema.segments()[1].lower_mass_kg);
    ASSERT_GT(route.product_mass_kg, c.schema.segments()[1].lower_mass_kg);
    ASSERT_LT(route.product_mass_kg, c.schema.segments()[0].upper_mass_kg);

    // The roots of the overlap edges are 3/4 and 1. With a start below the
    // band, the receiving fraction is the cubic Hermite CDF at the end root.
    const double z = 4. * (std::cbrt(route.product_mass_kg) - .75);
    const double crossing_count = count * z * z * (3. - 2. * z);
    const eqmom_coordinate_detail::EqmomSegmentCoordinate receiver{c.schema, 1};
    const auto packet =
        receiver.native_packet(receiver.physical_mass_kg_to_local(route.product_mass_kg), crossing_count);
    EXPECT_TRUE(std::isnormal(packet[0]));
    EXPECT_TRUE(std::isnormal(packet[1]));
    EXPECT_EQ(std::fpclassify(packet[2]), FP_SUBNORMAL);

    const auto& endpoint = *advance.endpoint;
    Plan plan{{count, native, std::move(moments), std::move(rule)},
        {endpoint.population.number, dispersed(c, endpoint.species), endpoint.moments, endpoint.quadrature},
        advance.replay};
    const auto replay = evaluate(c, plan, p0, 0., 0., dissolved);
    check_retained_film_replay(record, replay);
    EXPECT_FALSE(replay.final.family.segments[1].occupied);
    near(replay.final.family.total_mass_kg, count * after_mass);
    near(replay.final.phases[0].moles[0], dissolved - count * uptake_per_bubble);

    auto tampered = std::make_shared<EqmomSubstepReplayRecord>(record);
    plan.substeps.front() = tampered;
    tampered->dissolved_film->retention[0].forward = false;
    EXPECT_THROW((void) evaluate(c, plan, p0, 0., 0., dissolved), std::invalid_argument);
    tampered->dissolved_film->retention[0].forward = true;
    tampered->allocations.back().second_donor_segment = 1;
    EXPECT_THROW((void) evaluate(c, plan, p0, 0., 0., dissolved), std::invalid_argument);
}

TEST(EqmomThermalReplayTest, Run32Cell24540ReplaysGrowingBeta1WithOmittedUpperExit)
{
    // Isolate the 10 micrometre donor from trial 355. Use its measured
    // growth near the join as a constant increment at unit concentration.
    const Case c(eqmom_test::run22_schema(), Case{}.surface);
    constexpr std::size_t donor = 1, receiver = 2;
    constexpr std::array stock{.0004123984711773988, 8.094630232413587e-6, 7.033494567987653e-8};
    constexpr double growth_kg = 1.032535e-21, dissolved = 1.;
    eqmom_test::NativeOverlapInput input(c.schema);
    std::ranges::copy(stock, input.moments.segment(c.schema, donor).begin());
    input.pack(dissolved);
    const auto& native = input.species.dispersedPopulations.front().amounts;
    const auto pre = eqmom_unpack_moments(c.schema, stock[0], native, input.population.shape);
    const auto inversion = invert_eqmom_moments(c.schema, pre);
    ASSERT_EQ(inversion.segments[donor].status, EqmomInversionStatus::OneKernel);
    const auto& kernel = inversion.segments[donor].components.front();
    const double upper = c.schema.segments()[donor].upper_mass_kg;
    const double edge = c.schema.segments()[receiver].lower_mass_kg;
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{c.schema, donor};
    const double exit = coordinate.physical_mass_kg_to_local(upper - growth_kg);
    ASSERT_LT(exit, 1.);
    ASSERT_EQ(eqmom_restricted_moments(EqmomKernelKind::Beta, kernel, exit, 1.)[0], 0.);

    EqmomEventBatch film;
    film.family_fingerprint = c.schema.fingerprint();
    film.duration_s = 1.;
    film.lower_outlet = EqmomPhaseExchange::Dissolved;
    film.film = EqmomImplicitFilm{7, 1., [](const EqmomSecondaryPoint&, std::uint32_t)
        { return EqmomFilmValues{growth_kg / eqmom_test::hydrogen_kg_per_mol, 1., 0.}; }};
    const EqmomSourceControls controls{.minimum_overlap_transfer_mass_kg = 1.674e-27};
    const auto advance = advance_eqmom_population(c.schema, input.species, input.population, film, controls);
    ASSERT_TRUE(advance.accepted()) << advance.diagnostic;
    ASSERT_EQ(advance.replay.size(), 1u);
    const auto& record = *advance.replay.front();
    ASSERT_TRUE(record.dissolved_film && record.dissolved_film->grouped_material);
    ASSERT_EQ(record.dissolved_film->retention.size(), c.schema.segments().size());
    EXPECT_TRUE(record.dissolved_film->retention[donor].forward);
    EXPECT_EQ(record.crossings.at(donor).forward_count, 0.);
    EXPECT_EQ(record.crossings.at(donor).left_incidence.front(), 0.);
    Sum band_count;
    for (const auto& route : record.allocations)
    {
        if (route.kind != EqmomAllocationKind::FilmDestination)
            continue;
        EXPECT_EQ(route.donor_segment, donor);
        EXPECT_EQ(route.second_donor_segment, donor);
        EXPECT_LT(route.product_mass_kg, upper);
        near(route.product_mass_kg, route.donor_mass_kg + growth_kg);
        if (route.donor_mass_kg < edge && route.product_mass_kg > edge)
            band_count += route.count;
    }
    EXPECT_TRUE(std::isnormal(band_count.value()));
    const auto& endpoint = *advance.endpoint;
    const auto& after = endpoint.species.dispersedPopulations.front().amounts;
    Plan plan{{stock[0], native, pre, build_eqmom_quadrature(c.schema, pre, inversion)},
        {endpoint.population.number, after, endpoint.moments, endpoint.quadrature}, advance.replay};
    const auto replay = evaluate(c, plan, p0, 0., 0., dissolved);
    check_retained_film_replay(record, replay);
    EXPECT_FALSE(replay.final.family.segments[receiver].occupied);
    near(replay.final.family.total_count, stock[0]);
    near(replay.final.family.total_mass_kg, native.front() * eqmom_test::hydrogen_kg_per_mol + stock[0] * growth_kg);
    EXPECT_EQ(
        replay.final.phases.front().moles.front(), endpoint.species.amount(*c.catalog, 7, SpeciesPhase::Dissolved));

    auto tampered = std::make_shared<EqmomSubstepReplayRecord>(record);
    tampered->dissolved_film->retention[donor].forward = false;
    plan.substeps.front() = tampered;
    EXPECT_THROW((void) evaluate(c, plan, p0, 0., 0., dissolved), std::invalid_argument);
}

TEST(EqmomThermalReplayTest, NativeBeta1RejectsChangedCurvatureAndGrossJoinReceipts)
{
    const Case c(eqmom_test::native_overlap_schema(), Case{}.surface);
    eqmom_test::NativeOverlapInput input(c.schema);
    const double before = eqmom_test::overlap_mass(c.schema, 0, .25);
    const double after = eqmom_test::overlap_mass(c.schema, 0, .75);
    input.atom(0, before);
    input.beta22(2);
    const auto advance = input.move_atoms({after - before, 0., 0., 0.});
    ASSERT_TRUE(advance.accepted()) << advance.diagnostic;
    ASSERT_EQ(advance.replay.size(), 1u);
    const auto& pre = advance.replay.front()->predecessor_moments;
    const auto& endpoint = *advance.endpoint;
    const auto& original = input.species.dispersedPopulations.at(0).amounts;
    const double dissolved = input.species.amount(*c.catalog, 7, SpeciesPhase::Dissolved);
    const Plan plan{{input.population.number, original, pre,
                        build_eqmom_quadrature(c.schema, pre, invert_eqmom_moments(c.schema, pre))},
        {endpoint.population.number, endpoint.species.dispersedPopulations.at(0).amounts, endpoint.moments,
            endpoint.quadrature},
        advance.replay};
    const auto replay = evaluate(c, plan, p0, 0., 0., dissolved);
    ASSERT_FALSE(replay.interfaces.empty());
    EXPECT_LE(replay.interfaces.size(), 2u);
    Sum forward_count;
    for (const auto& receipt : replay.interfaces)
    {
        EXPECT_EQ(receipt.right_segment, 1u);
        EXPECT_EQ(receipt.backward_count, 0.);
        EXPECT_EQ(receipt.redistribution_J, 0.);
        forward_count += receipt.forward_count;
    }
    // 1 - (1-H(.75))/(1-H(.25)).
    near(forward_count.value(), 1. - 5. / 27.);
    near(replay.final.family.total_mass_kg, original[0] * eqmom_test::hydrogen_kg_per_mol + after - before);
    const auto reject = [&](auto mutate)
    {
        auto tampered = plan;
        auto record = std::make_shared<EqmomSubstepReplayRecord>(*plan.substeps.front());
        mutate(*record);
        tampered.substeps.front() = record;
        EXPECT_THROW((void) evaluate(c, tampered, p0, 0., 0., dissolved), std::invalid_argument);
    };
    reject(
        [&](auto& record)
        {
            // Keep the signed ledger and endpoint mutually consistent. Only
            // remapping the frozen film destinations can certify the physical Z.
            record.signed_moment_change.segment(c.schema, 1)[2] *= 1.125;
            record.successor_moments.segment(c.schema, 1)[2] *= 1.125;
        });
    reject([](auto& record) { record.crossings[0].left_incidence[0] *= 1.125; });
    reject([](auto& record) { record.crossings[0].forward_count *= 1.125; });
}

TEST(EqmomThermalReplayTest, MappedCollisionReplayRetainsOverlapLabelsAcrossManyMasses)
{
    constexpr auto cube = EqmomCoordinateKind::CubeRootPhysicalMass;
    constexpr double third_lower = 42.875 * xscale;
    constexpr double shared_mass = 5.359375 * xscale;
    const auto catalog = Case{}.catalog;
    const Case c(
        EqmomPopulationSchema{catalog, catalog->fingerprint(), "replay", GasRole{}, xscale, {{1, 1.}},
            {{xscale, 8. * xscale, EqmomKernelKind::Beta, 1, 4, 0, cube},
                {3.375 * xscale, third_lower, EqmomKernelKind::Beta, 1, 4, 1, cube},
                {third_lower, 125. * xscale, EqmomKernelKind::Beta, 1, 16, 2, cube},
                {125. * xscale, 512. * xscale, EqmomKernelKind::Beta, 1, 4, 3, cube}},
            EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum, EqmomUpperBoundaryPolicy::FiniteOutletRequired,
            {.inversion = EqmomInversionVersion::StrictCentered, .packing = EqmomPackingVersion::NativeCubicBeta1}},
        make_constant_surface_tension_law(0., "common-pressure replay", 1, 270., 520.));
    using eqmom_coordinate_detail::EqmomSegmentCoordinate;
    EqmomExpandedMoments moments{std::vector<double>(c.schema.total_moment_width())};
    Sum gas_mass;
    for (std::size_t r = 0; r < 2; ++r)
    {
        const EqmomSegmentCoordinate coordinate{c.schema, r};
        const auto packet = coordinate.native_packet(coordinate.physical_mass_kg_to_local(shared_mass), 1.);
        const auto block = moments.segment(c.schema, r);
        std::ranges::copy(std::span{packet}.first(block.size()), block.begin());
        gas_mass += shared_mass;
    }
    // A Beta(2, 2) kernel in the third section yields many distinct
    // products. Its normalized curvature is (10.5 * .3 + 1.5 * .2) / 12.
    const std::array interior{4., 2., 4. * (10.5 * .3 + 1.5 * .2) / 12.};
    std::ranges::copy(interior, moments.segment(c.schema, 2).begin());
    gas_mass += EqmomSegmentCoordinate{c.schema, 2}.native_segment_mass_kg(interior);

    const std::vector moles{gas_mass.value() / molecular_weight};
    CellSpeciesState species(*catalog);
    species.dispersedPopulations.push_back({c.schema.population(), moles});
    const EqmomPopulationState stock{6., eqmom_pack_moments(c.schema, 6., moles, moments)};
    EqmomEventBatch events;
    events.family_fingerprint = c.schema.fingerprint();
    events.duration_s = .125;
    events.collision_measure = EqmomCollisionMeasure::Secondary;
    events.coalescence.constant = .03125;
    const auto advance = advance_eqmom_population(c.schema, species, stock, events);
    ASSERT_TRUE(advance.accepted()) << advance.diagnostic;
    ASSERT_EQ(advance.replay.size(), 1u);
    const auto& record = *advance.replay.front();
    const auto& endpoint = *advance.endpoint;
    EXPECT_EQ(dispersed(c, endpoint.species), moles);

    using enum EqmomAllocationKind;
    const auto equal_mass_pair = [](const EqmomFrozenAllocationReceipt& a)
    {
        return a.kind == Coalescence && a.donor_segment == 0 && a.second_donor_segment == 1 &&
               a.donor_mass_kg == a.second_donor_mass_kg;
    };
    ASSERT_TRUE(std::ranges::any_of(record.allocations, equal_mass_pair));
    std::set<std::pair<std::size_t, double>> mapped;
    for (const auto& a : record.allocations)
    {
        if (a.kind == Coalescence)
        {
            mapped.emplace(*a.donor_segment, a.donor_mass_kg);
            mapped.emplace(*a.second_donor_segment, a.second_donor_mass_kg);
        }
        else if (a.kind == ProductDestination)
            mapped.emplace(*a.second_donor_segment, a.product_mass_kg);
    }
    ASSERT_GT(mapped.size(), 64u);

    const auto& before = record.predecessor_moments;
    const Plan plan{
        {stock.number, moles, before, build_eqmom_quadrature(c.schema, before, invert_eqmom_moments(c.schema, before))},
        {endpoint.population.number, dispersed(c, endpoint.species), endpoint.moments, endpoint.quadrature},
        advance.replay};
    const auto expected = evaluate(c, plan, p0, 0., 0., 0.);
    auto repeated = std::make_shared<EqmomSubstepReplayRecord>(record);
    repeated->allocations.clear();
    // Visit more masses than the cache can hold twice. Halving each event and
    // destination preserves the original chronological stock and moment ledgers.
    for (unsigned pass = 0; pass < 2; ++pass)
        for (auto a : record.allocations)
        {
            a.count *= .5;
            repeated->allocations.push_back(std::move(a));
        }
    auto replay_plan = plan;
    replay_plan.substeps.front() = repeated;
    const auto actual = evaluate(c, replay_plan, p0, 0., 0., 0.);
    EXPECT_EQ(actual.final.total_volume_m3, expected.final.total_volume_m3);
    EXPECT_EQ(actual.final.total_internal_energy_J, expected.final.total_internal_energy_J);

    auto tampered = std::make_shared<EqmomSubstepReplayRecord>(*repeated);
    const auto second_pass = std::span{tampered->allocations}.last(record.allocations.size());
    const auto invalid = std::ranges::find_if(second_pass, equal_mass_pair);
    ASSERT_NE(invalid, second_pass.end());
    // Both sections admit the physical mass. Only the mapped ledger rejects the
    // substituted label because the recorded moment debit belongs to the other section.
    invalid->second_donor_segment = invalid->donor_segment;
    replay_plan.substeps.front() = tampered;
    try
    {
        (void) evaluate(c, replay_plan, p0, 0., 0., 0.);
        ADD_FAILURE() << "An invalid donor label was admitted";
    }
    catch (const std::invalid_argument& error)
    {
        EXPECT_NE(std::string_view(error.what()).find("signed local moment ledger"), std::string_view::npos);
    }
}

TEST(EqmomThermalReplayTest, WindowCohortsAtPressure)
{
    using enum EqmomAllocationKind;
    constexpr auto beta = EqmomKernelKind::Beta;
    constexpr auto cubic = EqmomCoordinateKind::CubeRootPhysicalMass;
    constexpr double unit = xscale / molecular_weight, dissolved = 512. * unit;
    constexpr double low_kg = (729. / 512.) * xscale, crossing_kg = (15625. / 512.) * xscale;
    const Case base;
    const Case c(
        EqmomPopulationSchema{base.catalog, base.catalog->fingerprint(), "replay", GasRole{}, xscale, {{1, 1.}},
            {{xscale, 8. * xscale, beta, 1, 4, 11, cubic}, {3.375 * xscale, 27. * xscale, beta, 1, 4, 22, cubic},
                {27. * xscale, 64. * xscale, beta, 1, 4, 33, cubic},
                {64. * xscale, 125. * xscale, beta, 1, 4, 44, cubic}},
            EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum, EqmomUpperBoundaryPolicy::FiniteOutletRequired,
            {.inversion = EqmomInversionVersion::StrictCentered, .packing = EqmomPackingVersion::NativeCubicBeta1}},
        base.surface);
    CellSpeciesState stocks(*c.catalog);
    const std::vector native{(low_kg + crossing_kg) / molecular_weight};
    stocks.dispersedPopulations.push_back({c.schema.population(), native});
    stocks.set_amount(*c.catalog, 1, SpeciesPhase::Dissolved, dissolved);
    EqmomExpandedMoments moments{std::vector<double>(c.schema.total_moment_width())};
    const auto set_atom = [&](std::size_t r, double kg)
    {
        const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{c.schema, r};
        const auto packet = coordinate.native_packet(coordinate.physical_mass_kg_to_local(kg), 1.);
        std::copy_n(packet.begin(), c.schema.moment_width(r), moments.segment(c.schema, r).begin());
    };
    set_atom(0, low_kg);
    set_atom(2, crossing_kg);
    const EqmomPopulationState initial{2., eqmom_pack_moments(c.schema, 2., native, moments)};
    moments = eqmom_unpack_moments(c.schema, initial.number, native, initial.shape);
    auto initial_rule = build_eqmom_quadrature(c.schema, moments, invert_eqmom_moments(c.schema, moments));

    EqmomEventBatch events;
    events.family_fingerprint = c.schema.fingerprint();
    events.step_id = 91;
    events.duration_s = 1.;
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    events.birth_equilibrium_mol_per_m3 = 0.;
    events.film = EqmomImplicitFilm{1, 1., [](const EqmomSecondaryPoint& sample, std::uint32_t tag)
        {
            // The two middle labels share the same film law. On the newborn
            // label the mass decrement vanishes at its lower cut.
            const double rate = tag == 11 ? .01 : tag == 44 ? 1e-4 * (sample.physical_mass_kg / xscale - 64.) : .08;
            return EqmomFilmValues{rate, 1., 640. * unit};
        }};
    constexpr EqmomBetaBirthWidth width{EqmomBetaBirthWidthBasis::FractionOfNearestEndpointDistance, .1};
    events.birth_kernels = {
        make_eqmom_beta_birth_for_mean_mass(c.schema, .125, 88. * xscale, width, EqmomPhaseExchange::Dissolved),
        make_eqmom_beta_birth_for_mean_mass(c.schema, .25, 101. * xscale, width, EqmomPhaseExchange::Dissolved)};
    // A deliberately coarse source tolerance admits the half-step pair for
    // the thermal replay fixture. All replay and conservation checks retain their own tolerances.
    const auto advanced = advance_eqmom_population_substepped(
        c.schema, stocks, initial, events, {.relative_tolerance = .4, .absolute_moment_tolerance = 0.});
    ASSERT_TRUE(advanced.accepted()) << advanced.diagnostic;
    ASSERT_GE(advanced.replay.size(), 2u);
    const auto& endpoint = *advanced.endpoint;
    const Plan plan{{initial.number, native, std::move(moments), std::move(initial_rule)},
        {endpoint.population.number, dispersed(c, endpoint.species), endpoint.moments, endpoint.quadrature},
        advanced.replay};
    const auto replay_at = [&](double pressure) { return evaluate(c, plan, pressure, 0., 0., dissolved); };
    const auto center = replay_at(p0);
    ASSERT_EQ(center.anchors.size(), plan.substeps.size());
    const auto sample_identity = [](const EqmomSecondaryPoint& p)
    {
        return std::tuple{
            p.segment_index, p.primary_component_index, p.physical_mass_kg, p.local_coordinate, p.weight, p.is_dirac};
    };
    std::size_t exposed_cohorts = 0;
    for (std::size_t i = 0; i < plan.substeps.size(); ++i)
    {
        SCOPED_TRACE(i);
        const auto& step = *plan.substeps[i];
        const auto& before = i == 0 ? plan.before.moments : plan.substeps[i - 1]->successor_moments;
        EXPECT_EQ(step.family_fingerprint, c.schema.fingerprint());
        EXPECT_EQ(step.predecessor_moments, before);
        EXPECT_EQ(center.anchors[i].step_id, step.step_id);
        EXPECT_EQ(center.anchors[i].substep_id, step.substep_id);
        if (i > 0)
        {
            const auto& previous = *plan.substeps[i - 1];
            EXPECT_EQ(step.start_time_s, previous.start_time_s + previous.duration_s);
            EXPECT_GT(step.substep_id, previous.substep_id);
        }
        const auto canonical = build_eqmom_quadrature(c.schema, before, invert_eqmom_moments(c.schema, before));
        EXPECT_LE(step.predecessor_samples.size(), c.schema.max_quadrature_points());
        EXPECT_TRUE(
            std::ranges::equal(step.predecessor_samples, canonical.points, {}, sample_identity, sample_identity));
        const auto cohort_donors = std::ranges::count_if(
            step.allocations, [](const auto& a) { return a.kind == Film && a.donor_segment == 3u; });
        exposed_cohorts = std::max(exposed_cohorts, static_cast<std::size_t>(cohort_donors));
    }
    EXPECT_GT(exposed_cohorts, c.schema.max_quadrature_points());
    EXPECT_EQ(plan.substeps.back()->successor_moments, plan.after.moments);
    near(endpoint.moments.segment(c.schema, 3)[0], .375);
    near(endpoint.population.number, 1.375);
    const double final_dissolved = endpoint.species.amount(*c.catalog, 1, SpeciesPhase::Dissolved);
    near(center.final.phases.front().moles.front(), final_dissolved);
    near(final_dissolved + plan.after.moles.front(), dissolved + native.front());
    EXPECT_EQ(center.external_energy_J, 0.);
    EXPECT_EQ(center.external_energy_pressure_tangent, 0.);
    EXPECT_GT(center.final.family.total_area_m2, 0.);
    EXPECT_GT(center.final.family.surface_tension_N_per_m, 0.);

    std::size_t crossed_step = plan.substeps.size();
    for (const auto& crossing : center.interfaces)
    {
        EXPECT_EQ(crossing.right_segment, 2u);
        EXPECT_EQ(crossing.forward_count, 0.);
        EXPECT_GT(crossing.backward_count, 0.);
        EXPECT_GT(crossing.common_state.node.absolute_pressure_pa, p0);
        EXPECT_EQ(crossing.redistribution_J, 0.);
        EXPECT_EQ(crossing.redistribution_pressure_tangent, 0.);
        crossed_step = std::min(crossed_step, crossing.substep);
    }
    ASSERT_LT(crossed_step, plan.substeps.size());
    ASSERT_EQ(center.disappearances.size(), 1u);
    const auto& terminal = center.disappearances.front();
    EXPECT_EQ(terminal.mass_kg, xscale);
    near(terminal.count, 1.);
    ASSERT_TRUE(std::holds_alternative<EqmomPhaseExchange>(terminal.recipient));
    EXPECT_EQ(std::get<EqmomPhaseExchange>(terminal.recipient), EqmomPhaseExchange::Dissolved);
    const auto terminal_energy = [&](const EqmomThermalReplayEvaluation& evaluated, double pressure)
    {
        return redistribution(
            terminal.mass_kg, terminal.count, evaluated.anchors[terminal.substep].temperature_K, pressure);
    };
    near(terminal.recipient_energy_J, terminal_energy(center, p0));
    for (const auto& receipt : center.materials)
    {
        EXPECT_EQ(receipt.family_energy_J, -receipt.counterpart_energy_J);
        EXPECT_EQ(receipt.family_energy_pressure_tangent, -receipt.counterpart_energy_pressure_tangent);
        const double temperature = center.anchors[receipt.substep].temperature_K;
        if (receipt.kind == Birth)
        {
            const double h = molecular_weight * std::fma(p0, liquid_volume(p0), liquid_energy(temperature, p0, 0.));
            near(receipt.family_energy_J, receipt.family_mole_change.front() * h);
        }
        for (const auto& point : receipt.donors)
        {
            const auto independent = bubble(point.node.mass_kg, temperature, p0, 0.);
            near(point.node.absolute_pressure_pa, independent.q);
            near(point.node.area_m2, 4. * pi * independent.radius * independent.radius);
            const double h = molecular_weight * std::fma(gas_cv + gas_r, temperature, covolume * independent.q);
            near(point.molar_enthalpy.front(), h);
            near(receipt.family_energy_J, receipt.family_mole_change.front() * h);
        }
    }
    constexpr double dp = 10.;
    const auto low = replay_at(p0 - dp), high = replay_at(p0 + dp);
    near(center.final.dtemperature_dp_l, (high.final.temperature_K - low.final.temperature_K) / (2. * dp), 2e-7);
    near(center.final.compressibility_m3_per_Pa, (low.final.total_volume_m3 - high.final.total_volume_m3) / (2. * dp),
        2e-7);
    near(terminal.recipient_energy_pressure_tangent,
        (terminal_energy(high, p0 + dp) - terminal_energy(low, p0 - dp)) / (2. * dp), 2e-7);

    const auto rejects = [&](std::size_t step, auto mutate)
    {
        auto changed = plan;
        auto record = std::make_shared<EqmomSubstepReplayRecord>(*plan.substeps[step]);
        mutate(*record);
        changed.substeps[step] = std::move(record);
        EXPECT_THROW((void) evaluate(c, changed, p0, 0., 0., dissolved), std::invalid_argument);
    };
    rejects(terminal.substep, [&](auto& record) { record.allocations[terminal.allocation].donor_mass_kg *= 1.125; });
    rejects(0,
        [&](auto& record)
        {
            record.signed_moment_change.segment(c.schema, 3)[2] *= 1.125;
            record.successor_moments.segment(c.schema, 3)[2] *= 1.125;
        });
    const auto& routed = plan.substeps[crossed_step]->allocations;
    const auto destination = std::ranges::find_if(routed, [](const auto& a)
        { return a.kind == FilmDestination && a.donor_segment == 2u && a.second_donor_segment == 1u; });
    ASSERT_NE(destination, routed.end());
    const auto route = static_cast<std::size_t>(destination - routed.begin());
    rejects(crossed_step, [&](auto& record) { record.allocations[route].second_donor_segment = 2u; });
    ASSERT_TRUE(plan.substeps[crossed_step]->dissolved_film);
    rejects(crossed_step, [](auto& record) { record.dissolved_film->retention.pop_back(); });
    rejects(terminal.substep,
        [](auto& record) { (*record.dissolved_film->grouped_material)[2].signed_kg_mantissa[0] *= 1.125; });

    EqmomEventBatch exhaust;
    exhaust.family_fingerprint = c.schema.fingerprint();
    exhaust.step_id = events.step_id + 1;
    exhaust.start_time_s = events.duration_s;
    exhaust.duration_s = 1.;
    exhaust.lower_outlet = EqmomPhaseExchange::Dissolved;
    exhaust.film = EqmomImplicitFilm{
        1, 1., [](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{1., 1., 4096. * unit}; }};
    const auto emptied = advance_eqmom_population(c.schema, endpoint.species, endpoint.population, exhaust);
    ASSERT_TRUE(emptied.accepted()) << emptied.diagnostic;
    const auto& vacuum = *emptied.endpoint;
    auto terminal_plan = plan;
    terminal_plan.substeps.push_back(emptied.replay.front());
    terminal_plan.after = {vacuum.population.number, dispersed(c, vacuum.species), vacuum.moments, vacuum.quadrature};
    const auto emptied_replay = evaluate(c, terminal_plan, p0, 0., 0., dissolved);
    EXPECT_EQ(vacuum.population.number, 0.);
    EXPECT_EQ(emptied_replay.final.family.total_mass_kg, 0.);
    EXPECT_EQ(emptied_replay.final.family.total_area_m2, 0.);
    EXPECT_TRUE(emptied_replay.final.family.points.empty());
    near(emptied_replay.final.phases.front().moles.front(), dissolved + native.front());
}

TEST(EqmomThermalReplayTest, ContinuousBeta1ReplaysSubatomicOverlapRetention)
{
    const Case c(eqmom_test::native_overlap_schema(), Case{}.surface);
    constexpr std::size_t donor = 2, receiver = 3;
    constexpr double floor_kg = 1.67e-27, count = 1.;
    constexpr double first = 2. / 32., second = first * (3. / 33.), third = second * (4. / 34.);
    const auto& segment = c.schema.segments()[donor];
    const double b = std::cbrt(segment.lower_mass_kg), a = std::cbrt(segment.upper_mass_kg) - b;
    const auto mean_kg = [&](double origin, double width)
    {
        return origin * origin * origin + 3 * origin * origin * width * first + 3 * origin * width * width * second +
               width * width * width * third;
    };
    constexpr double contraction = 1. / 32.;
    const double target_root = b + .875 * a;
    const double before_kg = count * mean_kg(b, a);
    const double after_kg = count * mean_kg(std::lerp(b, target_root, contraction), a * (1. - contraction));
    const double molar_mass = c.schema.mixture_molar_mass_kg_per_mol();
    const double dissolved_after = 64. * segment.upper_mass_kg / molar_mass;
    const double dissolved_before = dissolved_after + (after_kg - before_kg) / molar_mass;
    eqmom_test::NativeOverlapInput input(c.schema);
    auto block = input.moments.segment(c.schema, donor);
    block[0] = count;
    block[1] = count * first;
    block[2] = count * (3 * b * second + a * third) / (3 * b + a);
    input.pack(dissolved_before);
    const auto& native = input.species.dispersedPopulations.front().amounts;
    const auto moments = eqmom_unpack_moments(c.schema, count, native, input.population.shape);
    const auto inversion = invert_eqmom_moments(c.schema, moments);
    ASSERT_EQ(inversion.segments[donor].status, EqmomInversionStatus::OneKernel);
    const auto rule = build_eqmom_quadrature(c.schema, moments, inversion);

    // The smooth band starts at x=.75. The affine root map enters it only
    // from x>.7 and stays inside the donor support on the full unit interval.
    // The Beta(2,30) survival probability at x=.7 is (1-x)^30(1+30x).
    constexpr double bound_x = .7;
    ASSERT_LT(std::lerp(bound_x, .875, contraction), .75);
    ASSERT_GT(std::lerp(0., .875, contraction), 0.);
    ASSERT_LT(std::lerp(1., .875, contraction), 1.);
    const double band_mass_bound = count * std::pow(1. - bound_x, 30) * (1. + 30. * bound_x) * segment.upper_mass_kg;
    ASSERT_LT(band_mass_bound, floor_kg);
    ASSERT_GT(before_kg, floor_kg);

    EqmomEventBatch film;
    film.family_fingerprint = c.schema.fingerprint();
    film.duration_s = 1.;
    film.lower_outlet = EqmomPhaseExchange::Dissolved;
    film.film = EqmomImplicitFilm{7, 1., [=](const EqmomSecondaryPoint& point, std::uint32_t)
        {
            constexpr double coefficient = .125;
            const double root = std::lerp(std::cbrt(point.physical_mass_kg), target_root, contraction);
            const double change = root * root * root - point.physical_mass_kg;
            return EqmomFilmValues{coefficient, 1., dissolved_after - change / (coefficient * molar_mass)};
        }};

    for (const bool retain : {false, true})
    {
        SCOPED_TRACE(retain);
        EqmomSourceControls controls;
        if (retain)
            controls.minimum_overlap_transfer_mass_kg = floor_kg;
        const auto advance = advance_eqmom_population(c.schema, input.species, input.population, film, controls);
        ASSERT_TRUE(advance.accepted()) << advance.diagnostic;
        ASSERT_EQ(advance.replay.size(), 1u);
        const auto& record = *advance.replay.front();
        const auto& endpoint = *advance.endpoint;
        const auto& endpoint_moles = endpoint.species.dispersedPopulations.front().amounts;
        const auto& join = record.crossings.at(donor);
        const auto receiver_block = endpoint.moments.segment(c.schema, receiver);
        EXPECT_EQ(join.backward_count, 0.);
        EXPECT_EQ(join.right_incidence.front(), 0.);
        if (retain)
        {
            EXPECT_EQ(join.forward_count, 0.);
            EXPECT_EQ(join.left_incidence.front(), 0.);
            for (const double value : receiver_block)
                EXPECT_EQ(value, 0.);
        }
        else
        {
            EXPECT_TRUE(std::isnormal(join.forward_count));
            EXPECT_GT(join.left_incidence.front(), 0.);
            EXPECT_LT(join.left_incidence.front(), floor_kg);
            for (const double value : receiver_block)
                EXPECT_TRUE(std::isnormal(value));
        }

        Sum destination_count, destination_kg, retained_in_band;
        for (const auto& route : record.allocations)
        {
            if (route.kind != EqmomAllocationKind::FilmDestination)
                continue;
            EXPECT_EQ(route.donor_segment, donor);
            ASSERT_TRUE(route.second_donor_segment);
            EXPECT_GE(*route.second_donor_segment, donor);
            EXPECT_LE(*route.second_donor_segment, retain ? donor : receiver);
            EXPECT_GT(route.product_mass_kg, segment.lower_mass_kg);
            EXPECT_LT(route.product_mass_kg, segment.upper_mass_kg);
            if (*route.second_donor_segment == donor &&
                route.product_mass_kg > c.schema.segments()[receiver].lower_mass_kg)
                retained_in_band += route.count;
            destination_count += route.count;
            destination_kg += route.count * route.product_mass_kg;
        }
        EXPECT_GT(retained_in_band.value(), 0.);
        near(destination_count.value(), count);
        near(destination_kg.value(), after_kg);
        near(endpoint.population.number, count);
        near(endpoint_moles.front() * molar_mass, after_kg);

        Plan plan{{count, native, moments, rule},
            {endpoint.population.number, endpoint_moles, endpoint.moments, endpoint.quadrature}, advance.replay};
        const auto replay = evaluate(c, plan, p0, 0., 0., dissolved_before);
        EXPECT_EQ(replay.interfaces.empty(), retain);
        Sum thermal_crossings;
        for (const auto& traffic : replay.interfaces)
        {
            EXPECT_EQ(traffic.right_segment, receiver);
            EXPECT_EQ(traffic.backward_count, 0.);
            thermal_crossings += traffic.forward_count;
        }
        near(thermal_crossings.value(), join.forward_count);
        EXPECT_EQ(replay.final.family.segments[receiver].occupied, !retain);
        EXPECT_TRUE(replay.disappearances.empty());
        near(replay.final.family.total_count, count);
        near(replay.final.family.total_mass_kg, after_kg);
        near(replay.final.phases.front().moles.front(), dissolved_after);
        near(replay.final.phases.front().moles.front() + endpoint_moles.front(), dissolved_before + native.front());
        EXPECT_EQ(replay.external_energy_J, 0.);

        if (retain)
        {
            ASSERT_TRUE(record.dissolved_film);
            ASSERT_FALSE(record.dissolved_film->retention.empty());
            auto tampered = std::make_shared<EqmomSubstepReplayRecord>(record);
            tampered->dissolved_film->retention.clear();
            plan.substeps.front() = std::move(tampered);
            EXPECT_THROW((void) evaluate(c, plan, p0, 0., 0., dissolved_before), std::invalid_argument);
        }
    }
}

TEST(EqmomThermalReplayTest, ContinuousFilmPreimageReplaysNativeStockAndOutlet)
{
    const Case c;
    const double unit = xscale / molecular_weight;
    constexpr double cut = .25;
    CellSpeciesState stocks(*c.catalog);
    stocks.dispersedPopulations.push_back({c.schema.population(), {1.5 * unit}});
    stocks.set_amount(*c.catalog, 1, SpeciesPhase::Dissolved, 8. * unit);
    auto moles = dispersed(c, stocks);
    EqmomExpandedMoments moments;
    moments.moments.resize(c.schema.total_moment_width());
    auto beta = moments.segment(c.schema, 0);
    beta[0] = 1.;
    beta[1] = .5;
    beta[2] = 1. / 3.;
    const EqmomPopulationState predecessor{1., eqmom_pack_moments(c.schema, 1., moles, moments)};
    moments = eqmom_unpack_moments(c.schema, 1., moles, predecessor.shape);
    auto rule = build_eqmom_quadrature(c.schema, moments, invert_eqmom_moments(c.schema, moments));
    EqmomEventBatch film;
    film.family_fingerprint = c.schema.fingerprint();
    film.duration_s = 1.;
    film.lower_outlet = EqmomPhaseExchange::Dissolved;
    film.film = EqmomImplicitFilm{1, 1., [unit](const EqmomSecondaryPoint&, std::uint32_t)
        { return EqmomFilmValues{1., 1., (8. + 3. * cut - .5 * cut * cut) * unit}; }};
    const auto advance = advance_eqmom_population(c.schema, stocks, predecessor, film);
    ASSERT_TRUE(advance.accepted()) << advance.diagnostic;
    const auto& endpoint = *advance.endpoint;
    EXPECT_NEAR(endpoint.population.number, 1. - cut, 8e-14);
    const Plan plan{{1., moles, moments, rule},
        {endpoint.population.number, dispersed(c, endpoint.species), endpoint.moments, endpoint.quadrature},
        advance.replay};
    const auto replay = evaluate(c, plan, p0);
    Sum removed, family_transfer;
    const auto& anchor = replay.anchors.front();
    for (const auto& allocation : replay.materials)
    {
        if (allocation.kind == EqmomAllocationKind::LowerOutlet)
        {
            const auto& node = allocation.donors.front().node;
            removed += node.count;
            EXPECT_EQ(node.mass_kg, xscale);
            const auto expected = bubble(xscale, anchor.temperature_K, p0, 0.);
            near(node.absolute_pressure_pa, expected.q);
            const double h = molecular_weight * ((gas_cv + gas_r) * anchor.temperature_K + covolume * expected.q);
            near(allocation.family_energy_J, allocation.family_mole_change.front() * h);
            EXPECT_EQ(allocation.counterpart_energy_pressure_tangent, -allocation.family_energy_pressure_tangent);
        }
        if (!allocation.family_mole_change.empty())
            family_transfer += allocation.family_mole_change.front();
    }
    ASSERT_FALSE(replay.disappearances.empty());
    for (const auto& outlet : replay.disappearances)
        near(outlet.recipient_energy_J, redistribution(outlet.mass_kg, outlet.count, anchor.temperature_K, p0));
    EXPECT_NEAR(removed.value(), cut, 8e-14);
    EXPECT_NEAR(family_transfer.value(), plan.after.moles.front() - moles.front(), 8e-14 * unit);
}

TEST(EqmomThermalReplayTest, ContinuousFilmResolvesBothGrossTransferDirections)
{
    const Case c;
    constexpr double unit = xscale / molecular_weight;
    constexpr double lower_exit = 1. / 8, first_zero = 3. / 8, second_zero = 7. / 8;
    // For a uniform Beta on donor mass xscale*(1+x), prescribe the solved mass
    // change (2/3)*(x-first_zero)*(second_zero-x) in units of xscale. The
    // mapped mass is increasing, crosses the lower outlet at x=1/8, and stays
    // below the upper segment boundary. Integrate the quadratic over each
    // surviving route and debit the original donor mass on [0,1/8].
    constexpr std::array expected{1. / 72, -13. / 768, -17. / 128};
    constexpr double dissolved = 8. * unit, solved = (8. + 313. / 2304) * unit;
    const std::vector moles{1.5 * unit};
    EqmomExpandedMoments moments;
    moments.moments.resize(c.schema.total_moment_width());
    auto beta = moments.segment(c.schema, 0);
    beta[0] = 1.;
    beta[1] = .5;
    beta[2] = 1. / 3.;
    const EqmomPopulationState predecessor{1., eqmom_pack_moments(c.schema, 1., moles, moments)};
    moments = eqmom_unpack_moments(c.schema, 1., moles, predecessor.shape);
    const auto rule = build_eqmom_quadrature(c.schema, moments, invert_eqmom_moments(c.schema, moments));
    EqmomEventBatch film;
    film.family_fingerprint = c.schema.fingerprint();
    film.duration_s = 1.;
    film.lower_outlet = EqmomPhaseExchange::Dissolved;
    film.film = EqmomImplicitFilm{1, 1., [](const EqmomSecondaryPoint& point, std::uint32_t)
        {
            const double x = point.local_coordinate;
            const double change = (2. / 3) * (x - first_zero) * (second_zero - x);
            return EqmomFilmValues{1., 1., std::fma(-change, unit, solved)};
        }};

    for (const double starting_moles : {dissolved, std::nextafter(dissolved, 2 * dissolved)})
    {
        CellSpeciesState stocks(*c.catalog);
        stocks.dispersedPopulations.push_back({c.schema.population(), moles});
        stocks.set_amount(*c.catalog, 1, SpeciesPhase::Dissolved, starting_moles);
        const auto advance = advance_eqmom_population(c.schema, stocks, predecessor, film);
        ASSERT_TRUE(advance.accepted()) << advance.diagnostic;
        ASSERT_EQ(advance.replay.size(), 1u);
        const auto& record = *advance.replay.front();
        ASSERT_TRUE(record.dissolved_film && record.dissolved_film->grouped_material);
        ASSERT_TRUE(record.dissolved_film->includes_lower_outlet);
        const auto& groups = *record.dissolved_film->grouped_material;
        for (std::size_t leg = 0; leg < expected.size(); ++leg)
            near(groups[leg].family_moles, expected[leg] * unit);

        const auto& endpoint = *advance.endpoint;
        const double dissolved_after = endpoint.species.amount(*c.catalog, 1, SpeciesPhase::Dissolved);
        near(endpoint.population.number, 1. - lower_exit);
        near(dissolved_after, solved);
        Plan plan{{1., moles, moments, rule},
            {endpoint.population.number, dispersed(c, endpoint.species), endpoint.moments, endpoint.quadrature},
            advance.replay};
        EXPECT_DOUBLE_EQ(dissolved_after + plan.after.moles.front(), starting_moles + moles.front());

        const auto replay = evaluate(c, plan, p0, 0., 0., starting_moles);
        ASSERT_EQ(replay.anchors.size(), 1u);
        ASSERT_EQ(replay.materials.size(), record.allocations.size());
        ASSERT_FALSE(replay.disappearances.empty());
        EXPECT_TRUE(replay.interfaces.empty());
        EXPECT_DOUBLE_EQ(replay.final.phases.front().moles.front(), dissolved_after);
        EXPECT_EQ(replay.external_energy_J, 0.);
        EXPECT_EQ(replay.external_energy_pressure_tangent, 0.);
        std::array<Sum, 3> replayed;
        for (const auto& material : replay.materials)
        {
            ASSERT_EQ(material.family_mole_change.size(), 1u);
            const double change = material.family_mole_change.front();
            const bool exits =
                material.kind == EqmomAllocationKind::LowerOutlet ||
                (material.allocation + 1 < record.allocations.size() &&
                    record.allocations[material.allocation + 1].kind == EqmomAllocationKind::LowerOutlet);
            replayed[exits ? 2 : change < 0 ? 1 : 0] += change;
            EXPECT_EQ(material.family_energy_J, -material.counterpart_energy_J);
            EXPECT_EQ(material.family_energy_pressure_tangent, -material.counterpart_energy_pressure_tangent);
        }
        for (std::size_t leg = 0; leg < replayed.size(); ++leg)
            near(replayed[leg].value(), expected[leg] * unit);

        auto tampered = std::make_shared<EqmomSubstepReplayRecord>(record);
        (*tampered->dissolved_film->grouped_material)[0].signed_kg_mantissa[0] *= 1.01;
        plan.substeps.front() = std::move(tampered);
        EXPECT_THROW(evaluate(c, plan, p0, 0., 0., starting_moles), std::invalid_argument);
    }
}

TEST(EqmomThermalReplayTest, GroupedContinuousFilmReplaysSubnormalTerminalDonors)
{
    constexpr double lower = 1.8667888253607224e-22, upper = 4.4078864244546934e-14;
    const Case c(lower, upper);
    // Means .002 and .006, upper fraction .0015 and width .00008
    // put the two-kernel donor in the interior of the distance ramp.
    EqmomExpandedMoments moments{{17000000000., 34102000., 71538.436925046015, 158.21837116572513, .37723422875574886}};
    const double count = moments.moments[0];
    const double gas_kg = 1.8577512731771264e-08 * .002;
    const std::vector moles{gas_kg / molecular_weight};
    const EqmomPopulationState state{count, eqmom_pack_moments(c.schema, count, moles, moments)};
    moments = eqmom_unpack_moments(c.schema, count, moles, state.shape);
    const auto inversion = invert_eqmom_moments(c.schema, moments);
    ASSERT_EQ(inversion.segments.front().status, EqmomInversionStatus::BlendedKernels);
    auto rule = build_eqmom_quadrature(c.schema, moments, inversion);

    CellSpeciesState stocks(*c.catalog);
    stocks.dispersedPopulations.push_back({c.schema.population(), moles});
    constexpr double dissolved = 1.1672479627067517e-05 * .002 / molecular_weight;
    stocks.set_amount(*c.catalog, 1, SpeciesPhase::Dissolved, dissolved);
    EqmomEventBatch film;
    film.family_fingerprint = c.schema.fingerprint();
    film.duration_s = 1.;
    film.lower_outlet = EqmomPhaseExchange::Dissolved;
    const double root = std::lerp(std::cbrt(lower), std::cbrt(upper), .0004096);
    const double shrink = root * root * root - lower;
    const double coefficient = 1e-6 / count;
    const double equilibrium = dissolved + shrink / (molecular_weight * coefficient);
    film.film = EqmomImplicitFilm{1, 1.,
        [=](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{coefficient, 1., equilibrium}; }};
    const auto advance = advance_eqmom_population(c.schema, stocks, state, film);
    ASSERT_TRUE(advance.accepted()) << advance.diagnostic;
    ASSERT_EQ(advance.replay.size(), 1u);
    const auto& record = *advance.replay.front();
    ASSERT_TRUE(record.dissolved_film && record.dissolved_film->grouped_material);
    const auto& endpoint = *advance.endpoint;
    Plan plan{{count, moles, std::move(moments), std::move(rule)},
        {endpoint.population.number, dispersed(c, endpoint.species), endpoint.moments, endpoint.quadrature},
        advance.replay};

    const auto replay = evaluate(c, plan, p0, 0., 0., dissolved);
    EXPECT_EQ(replay.anchors.size(), 1u);
    ASSERT_EQ(replay.materials.size(), record.allocations.size());
    Sum removed;
    bool retained_underflowed_terminal = false;
    for (const auto& entry : replay.materials)
    {
        if (entry.kind != EqmomAllocationKind::LowerOutlet)
            continue;
        const auto& allocation = record.allocations.at(entry.allocation);
        removed += allocation.count;
        ASSERT_EQ(entry.donors.size(), 1u);
        EXPECT_EQ(entry.donors.front().node.count, allocation.count);
        EXPECT_EQ(entry.donors.front().node.mass_kg, allocation.donor_mass_kg);
        if (std::fpclassify(allocation.count) == FP_SUBNORMAL && allocation.family_mole_change.front() == 0.)
            retained_underflowed_terminal = true;
    }
    EXPECT_TRUE(retained_underflowed_terminal);
    near(removed.value() + plan.after.number, count);
    const double dissolved_after = endpoint.species.amount(*c.catalog, 1, SpeciesPhase::Dissolved);
    near(replay.final.phases.front().moles.front(), dissolved_after);
    near(plan.after.moles.front() + dissolved_after, moles.front() + dissolved);
    EXPECT_EQ(replay.external_energy_J, 0.);
    EXPECT_EQ(replay.external_energy_pressure_tangent, 0.);

    const double liquid_before_kg = dissolved * molecular_weight;
    const double liquid_after_kg = dissolved_after * molecular_weight;
    const double gas_after_kg = plan.after.moles.front() * molecular_weight;
    const double initial_enthalpy =
        gas_kg * ((gas_cv + gas_r) * t0 + covolume * p0) + liquid_before_kg * (liquid_cv * t0 + liquid_v0 * p0);
    const double heat_capacity = gas_after_kg * (gas_cv + gas_r) + liquid_after_kg * liquid_cv;
    const double expected_temperature =
        (initial_enthalpy - p0 * (gas_after_kg * covolume + liquid_after_kg * liquid_v0)) / heat_capacity;
    near(replay.final.temperature_K, expected_temperature);

    auto tampered = std::make_shared<EqmomSubstepReplayRecord>(record);
    auto& lower_group = (*tampered->dissolved_film->grouped_material)[2];
    lower_group.signed_kg_mantissa[0] *= .99;
    plan.substeps.front() = tampered;
    EXPECT_THROW(evaluate(c, plan, p0, 0., 0., dissolved), std::invalid_argument);
}

TEST(EqmomThermalReplayTest, SingularExitReplaysRestrictedInventoryAndRejectsTampering)
{
    // Exercise the singular donor explicitly. StrictCentered now selects
    // an interior three-kernel measure before reaching this shape.
    const Case c(1.8667888253607224e-22, 4.4078864244546934e-14, EqmomInversionVersion::LegacyContinuation);
    constexpr double count = 11988217459.369318;
    constexpr double dissolved = 1.1548680896268904e-05 * .002 / molecular_weight;
    const std::vector moles{1.7563154854486969e-07 * .002 / molecular_weight};
    EqmomExpandedMoments moments{{count, 80708572.975836486, 585165.236212736, 4476.0607363849058, 36.018157837789573}};
    const EqmomPopulationState state{count, eqmom_pack_moments(c.schema, count, moles, moments)};
    moments = eqmom_unpack_moments(c.schema, count, moles, state.shape);
    const auto inversion = invert_eqmom_moments(c.schema, moments);
    ASSERT_EQ(inversion.segments.front().status, EqmomInversionStatus::TwoKernels);
    auto rule = build_eqmom_quadrature(c.schema, moments, inversion);
    CellSpeciesState stocks(*c.catalog);
    stocks.dispersedPopulations.push_back({c.schema.population(), moles});
    stocks.set_amount(*c.catalog, 1, SpeciesPhase::Dissolved, dissolved);
    EqmomEventBatch film;
    film.family_fingerprint = c.schema.fingerprint();
    film.start_time_s = .022409375000000002;
    film.duration_s = 2.4414062500810463e-08;
    film.lower_outlet = EqmomPhaseExchange::Dissolved;
    const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{c.schema, 0};
    constexpr double coefficient = 1e-6 / count;
    const double shrink = coordinate.local_to_physical_mass_kg(1.7676737810953099e-05) - coordinate.lower_mass_kg();
    const double equilibrium = dissolved + shrink / (molecular_weight * coefficient);
    const double rate = coefficient / film.duration_s;
    film.film = EqmomImplicitFilm{
        1, 1., [=](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{rate, 1., equilibrium}; }};

    const auto advance = advance_eqmom_population(c.schema, stocks, state, film);
    ASSERT_TRUE(advance.accepted()) << advance.diagnostic;
    const auto& endpoint = *advance.endpoint;
    const auto& record = *advance.replay.front();
    ASSERT_TRUE(record.dissolved_film && record.dissolved_film->grouped_material);
    const double after_dissolved = endpoint.species.amount(*c.catalog, 1, SpeciesPhase::Dissolved);
    const double final_cut = coordinate.physical_mass_kg_to_local(
        std::fma(coefficient * molecular_weight, equilibrium - after_dissolved, coordinate.lower_mass_kg()));
    std::array<Sum, 5> reference, debited;
    for (const auto& component : std::span{inversion.segments.front().components}.first(2))
    {
        const auto restricted = eqmom_restricted_moments(EqmomKernelKind::Beta, component, 0., final_cut);
        for (std::size_t k = 0; k < reference.size(); ++k)
            reference[k] += restricted[k];
    }
    for (std::size_t i = 1; i < record.allocations.size(); ++i)
    {
        if (record.allocations[i].kind != EqmomAllocationKind::LowerOutlet)
            continue;
        const auto& resize = record.allocations[i - 1];
        ASSERT_EQ(resize.kind, EqmomAllocationKind::Film);
        const double x = coordinate.physical_mass_kg_to_local(resize.donor_mass_kg);
        double value = resize.count;
        for (auto& entry : debited)
        {
            entry += value;
            value *= x;
        }
    }
    std::array<double, 5> restricted{};
    for (std::size_t k = 0; k < restricted.size(); ++k)
    {
        restricted[k] = reference[k].value();
        near(debited[k].value(), restricted[k]);
    }
    near(count - endpoint.population.number, restricted[0]);
    const auto& exit = (*record.dissolved_film->grouped_material)[2];
    near(-exit.family_moles * molecular_weight, coordinate.segment_mass_kg(restricted));
    Plan plan{{count, moles, std::move(moments), std::move(rule)},
        {endpoint.population.number, dispersed(c, endpoint.species), endpoint.moments, endpoint.quadrature},
        advance.replay};
    const auto replay = evaluate(c, plan, p0, 0., 0., dissolved);
    near(replay.final.phases.front().moles.front(), after_dissolved);
    near(after_dissolved + plan.after.moles.front(), dissolved + moles.front());
    auto tampered = std::make_shared<EqmomSubstepReplayRecord>(record);
    (*tampered->dissolved_film->grouped_material)[2].signed_kg_mantissa[1] += .01;
    plan.substeps.front() = std::move(tampered);
    EXPECT_THROW(evaluate(c, plan, p0, 0., 0., dissolved), std::invalid_argument);
}

TEST(EqmomThermalReplayTest, CapturedCelataFilmPreservesBothExitLegsAndCapillaryRedistribution)
{
    const SurfaceTensionLaw tension{"weak-linear-tension", 1, 270., 520., false,
        [](double t) { return SurfaceTensionPoint{std::fma(-1e-7, t - t0, 5e-5), -1e-7}; }};
    for (std::size_t i = 0; i < 3; ++i)
    {
        const Case c(
            i == 0 ? eqmom_test::annular_source_schema() : eqmom_test::annular_frozen_source_schema(), tension);
        const auto& trial = eqmom_test::annular_film_trials.at(i);
        SCOPED_TRACE(i);
        const auto advance = eqmom_test::advance_annular_film(c.schema, trial);
        ASSERT_TRUE(advance.accepted()) << advance.diagnostic;
        ASSERT_EQ(advance.replay.size(), 1u);
        const auto& record = *advance.replay.front();
        const auto& endpoint = *advance.endpoint;
        const auto& before = record.predecessor_moments;
        const auto before_rule = build_eqmom_quadrature(c.schema, before, invert_eqmom_moments(c.schema, before));
        const Plan plan{{trial.cell.moments.front(), {trial.cell.gas_moles}, before, before_rule},
            {endpoint.population.number, endpoint.species.dispersedPopulations.at(0).amounts, endpoint.moments,
                endpoint.quadrature},
            advance.replay};
        const auto replay = evaluate(c, plan, p0, 0., 0., trial.cell.dissolved_moles);
        ASSERT_EQ(replay.anchors.size(), 1u);
        ASSERT_EQ(replay.materials.size(), record.allocations.size());
        near(replay.final.phases.at(0).moles.at(0), endpoint.species.amount(*c.catalog, 7, SpeciesPhase::Dissolved));
        EXPECT_EQ(replay.external_energy_J, 0.);
        EXPECT_EQ(replay.external_energy_pressure_tangent, 0.);

        // Cancellation in total enthalpy can hide a change in the small outlet leg.
        std::array<Sum, 4> energy, tangent;
        std::array<Sum, 4> expected_energy, expected_tangent;
        Sum expected_gamma, expected_gamma_tangent;
        Sum gamma, gamma_tangent;
        std::size_t outlets = 0;
        const double lower = c.schema.segments().front().lower_mass_kg;
        const double temperature = replay.anchors.front().temperature_K;
        const double temperature_prime = replay.anchors.front().dtemperature_dp_l;
        near(temperature, t0);
        const auto [sigma, d_sigma_dT] = tension.evaluate(temperature);
        const double sigma_prime = d_sigma_dT * temperature_prime;
        for (std::size_t j = 0; j < record.allocations.size(); ++j)
        {
            const auto& allocation = record.allocations[j];
            const auto& material = replay.materials[j];
            EXPECT_EQ(material.kind, allocation.kind);
            EXPECT_EQ(material.family_energy_J, -material.counterpart_energy_J);
            EXPECT_EQ(material.family_energy_pressure_tangent, -material.counterpart_energy_pressure_tangent);
            std::size_t leg = 0;
            if (allocation.kind == EqmomAllocationKind::LowerOutlet)
            {
                leg = 3;
                ++outlets;
                EXPECT_EQ(allocation.donor_mass_kg, lower);
                ASSERT_EQ(material.donors.size(), 1u);
            }
            else
            {
                ASSERT_EQ(allocation.kind, EqmomAllocationKind::Film);
                if (j + 1 < record.allocations.size() &&
                    record.allocations[j + 1].kind == EqmomAllocationKind::LowerOutlet)
                {
                    leg = 2;
                    EXPECT_EQ(allocation.product_mass_kg, lower);
                }
                else if (allocation.product_mass_kg < allocation.donor_mass_kg)
                    leg = 1;
            }
            energy[leg] += material.family_energy_J;
            tangent[leg] += material.family_energy_pressure_tangent;
            // Compute each allocation's enthalpy from its physical
            // kg and the original donor EOS at the common thermal anchor.
            const double kg = allocation.count * (allocation.product_mass_kg - allocation.donor_mass_kg);
            if (leg == 0)
            {
                expected_energy[leg] += kg * (liquid_energy(temperature, p0, 0.) + p0 * liquid_volume(p0));
                expected_tangent[leg] += kg * (liquid_cv * temperature_prime + liquid_volume(p0));
            }
            else if (allocation.donor_mass_kg > 0.)
            {
                const double mass = allocation.donor_mass_kg;
                const auto donor = bubble(mass, temperature, p0, 0., sigma);
                const double r = donor.radius, area = 4 * pi * r * r;
                const double free_volume = donor.volume - mass * covolume;
                const double laplace_slope = 2 * sigma / (r * r);
                const double pressure_term = 1 + 2 * sigma_prime / r;
                const double radius_prime = (mass * gas_r * temperature_prime - free_volume * pressure_term) /
                                            (area * (donor.q + stiffening) - free_volume * laplace_slope);
                const double pressure_prime = pressure_term - laplace_slope * radius_prime;
                expected_energy[leg] += kg * ((gas_cv + gas_r) * temperature + covolume * donor.q);
                expected_tangent[leg] += kg * ((gas_cv + gas_r) * temperature_prime + covolume * pressure_prime);
                if (leg == 3)
                {
                    const double area_factor = -2 * allocation.count * area / 3;
                    expected_gamma += area_factor * sigma;
                    expected_gamma_tangent += area_factor * (sigma_prime + 2 * sigma * radius_prime / r);
                }
            }
        }
        ASSERT_EQ(replay.disappearances.size(), outlets);
        for (const auto& outlet : replay.disappearances)
        {
            const auto& allocation = record.allocations.at(outlet.allocation);
            ASSERT_EQ(allocation.kind, EqmomAllocationKind::LowerOutlet);
            EXPECT_EQ(outlet.mass_kg, allocation.donor_mass_kg);
            EXPECT_EQ(outlet.count, allocation.count);
            gamma += outlet.recipient_energy_J;
            gamma_tangent += outlet.recipient_energy_pressure_tangent;
        }
        for (std::size_t leg = 0; leg < energy.size(); ++leg)
        {
            SCOPED_TRACE(leg);
            EXPECT_GT(std::abs(expected_energy[leg].value()), 0.);
            near(energy[leg].value(), expected_energy[leg].value());
            near(tangent[leg].value(), expected_tangent[leg].value());
        }
        near(gamma.value(), expected_gamma.value());
        near(gamma_tangent.value(), expected_gamma_tangent.value());
    }
}

TEST(EqmomThermalReplayTest, ThreeKernelPredecessorKeepsContinuousFilmAndThermalLedgers)
{
    // Binary rescaling leaves the cubic shape unchanged and moves its
    // total dispersed mass to the order of the thermal fixture's mass scale.
    constexpr double lower = 1.8667888253607224e-22 * 0x1p12;
    constexpr double upper = 4.4078864244546934e-14 * 0x1p12;
    const Case c(lower, upper);
    EqmomExpandedMoments moments{
        {5584887298.8971109, 11552542.618324278, 24719.065804378894, 54.651170875624373, .12570934819896568}};
    for (auto& value : moments.moments)
        value *= 0x1p-32;
    const auto count = moments.moments[0];
    const double b = std::cbrt(lower), a = std::cbrt(upper) - b;
    const auto& m = moments.moments;
    const double kg = lower * m[0] + 3 * b * b * a * m[1] + 3 * b * a * a * m[2] + a * a * a * m[3];
    const std::vector moles{kg / molecular_weight};
    const EqmomPopulationState population{count, eqmom_pack_moments(c.schema, count, moles, moments)};
    moments = eqmom_unpack_moments(c.schema, count, moles, population.shape);
    const auto inversion = invert_eqmom_moments(c.schema, moments);
    ASSERT_EQ(inversion.segments[0].status, EqmomInversionStatus::ThreeKernels);
    auto rule = build_eqmom_quadrature(c.schema, moments, inversion);
    ASSERT_EQ(rule.points.size(), 12u);

    constexpr double dissolved = 512. * xscale / molecular_weight;
    CellSpeciesState stocks(*c.catalog);
    stocks.dispersedPopulations.push_back({c.schema.population(), moles});
    stocks.set_amount(*c.catalog, 1, SpeciesPhase::Dissolved, dissolved);
    EqmomEventBatch film;
    film.family_fingerprint = c.schema.fingerprint();
    film.duration_s = 1.;
    film.lower_outlet = EqmomPhaseExchange::Dissolved;
    const double coefficient = .01 / count;
    const double cut_root = b + a * .0012;
    const double target_shrinkage = cut_root * cut_root * cut_root - lower;
    const double equilibrium = dissolved + target_shrinkage / (coefficient * molecular_weight);
    film.film = EqmomImplicitFilm{1, 1.,
        [=](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{coefficient, 1., equilibrium}; }};
    const auto advance = advance_eqmom_population(c.schema, stocks, population, film);
    ASSERT_TRUE(advance.accepted()) << advance.diagnostic;
    ASSERT_EQ(advance.replay.size(), 1u);
    const auto& record = *advance.replay.front();
    ASSERT_TRUE(record.dissolved_film && record.dissolved_film->includes_lower_outlet);
    EXPECT_EQ(record.predecessor_samples.size(), 12u);
    const auto& endpoint = *advance.endpoint;
    EXPECT_GT(endpoint.population.number, 0.);
    EXPECT_LT(endpoint.population.number, count);
    const Plan plan{{count, moles, std::move(moments), std::move(rule)},
        {endpoint.population.number, dispersed(c, endpoint.species), endpoint.moments, endpoint.quadrature},
        advance.replay};
    const auto replay = evaluate(c, plan, p0, 0., 0., dissolved);
    EXPECT_EQ(replay.final.family.points.size(), endpoint.quadrature.points.size());
    Sum removed, family_transfer;
    for (const auto& allocation : replay.materials)
    {
        if (allocation.kind == EqmomAllocationKind::LowerOutlet)
        {
            const auto& physical = record.allocations.at(allocation.allocation);
            if (physical.donor_mass_kg > 0.)
            {
                ASSERT_EQ(allocation.donors.size(), 1u);
                EXPECT_EQ(allocation.donors.front().node.count, physical.count);
            }
            else
                EXPECT_TRUE(allocation.donors.empty()); // Film exhaustion already removed the mass.
            removed += physical.count;
        }
        if (!allocation.family_mole_change.empty())
            family_transfer += allocation.family_mole_change.front();
    }
    EXPECT_GT(removed.value(), 0.);
    near(removed.value() + endpoint.population.number, count);
    near(plan.after.moles.front() - family_transfer.value(), moles.front());
    near(plan.after.moles.front() + replay.final.phases.front().moles.front(), moles.front() + dissolved);
    EXPECT_EQ(replay.external_energy_J, 0.);

    // At constant pressure with zero tension, the energy and work balance
    // conserves the sum of the stiffened-gas and liquid enthalpies.
    const double liquid_before = dissolved * molecular_weight;
    const double gas_after = plan.after.moles.front() * molecular_weight;
    const double liquid_after = liquid_before + kg - gas_after;
    const double heat_capacity_after = gas_after * (gas_cv + gas_r) + liquid_after * liquid_cv;
    const double initial_enthalpy =
        kg * ((gas_cv + gas_r) * t0 + covolume * p0) + liquid_before * (liquid_cv * t0 + liquid_v0 * p0);
    const double expected_temperature =
        (initial_enthalpy - p0 * (gas_after * covolume + liquid_v0 * liquid_after)) / heat_capacity_after;
    near(replay.final.temperature_K, expected_temperature);
}

TEST(EqmomThermalReplayTest, NonidealChronologicalPlanCarriesTotalTangentsAndChecksRawProducts)
{
    const Case c;
    const auto plan = source_plan(c);
    constexpr double dp = 10.;
    const auto center = evaluate(c, plan, p0);
    const auto low = evaluate(c, plan, p0 - dp);
    const auto high = evaluate(c, plan, p0 + dp);
    ASSERT_EQ(center.anchors.size(), 5u);
    ASSERT_EQ(center.interfaces.size(), 1u);
    const auto& crossing = center.interfaces.front();
    near(crossing.forward_count, 1.);
    const double crossing_energy_scale =
        std::abs(redistribution(2. * xscale, 1., center.anchors.front().temperature_K, p0));
    EXPECT_NEAR(crossing.redistribution_J, 0., 2e-11 * crossing_energy_scale);
    EXPECT_NEAR(crossing.redistribution_pressure_tangent, 0., 2e-11 * crossing_energy_scale / p0);
    near(crossing.common_state.node.mass_kg, 2. * xscale);
    const auto& crossed = plan.substeps.front()->successor_moments;
    EXPECT_NEAR(crossed.segment(c.schema, 0)[0], 0., 2e-11);
    near(crossed.segment(c.schema, 1)[0], 1.);

    EXPECT_GT(center.final.compressibility_m3_per_Pa, 0.);
    near(center.final.dtemperature_dp_l, (high.final.temperature_K - low.final.temperature_K) / (2. * dp), 2e-7);
    near(center.final.compressibility_m3_per_Pa, (low.final.total_volume_m3 - high.final.total_volume_m3) / (2. * dp),
        2e-7);
    near(center.external_energy_pressure_tangent, (high.external_energy_J - low.external_energy_J) / (2. * dp), 2e-7);

    ASSERT_EQ(center.disappearances.size(), 1u);
    const auto& disappearance = center.disappearances.front();
    const auto measure = [&](const EqmomThermalReplayEvaluation& trial, double pressure)
    {
        return redistribution(
            disappearance.mass_kg, disappearance.count, trial.anchors[disappearance.substep].temperature_K, pressure);
    };
    near(disappearance.recipient_energy_J, measure(center, p0));
    near(disappearance.recipient_energy_pressure_tangent, (measure(high, p0 + dp) - measure(low, p0 - dp)) / (2. * dp),
        2e-7);

    for (const auto& receipt : center.materials)
    {
        const double temperature = center.anchors[receipt.substep].temperature_K;
        near(receipt.family_energy_J, -receipt.counterpart_energy_J);
        near(receipt.family_energy_pressure_tangent, -receipt.counterpart_energy_pressure_tangent);
        for (const auto& point : receipt.products)
        {
            const auto reference = bubble(point.node.mass_kg, temperature, p0, 0.);
            near(point.node.absolute_pressure_pa, reference.q);
            near(point.molar_enthalpy.front(),
                molecular_weight * std::fma(gas_cv + gas_r, temperature, covolume * reference.q));
            near(point.enthalpy_temperature.front(), molecular_weight * (gas_cv + gas_r));
            near(point.enthalpy_pressure.front(), molecular_weight * covolume);
        }
    }
    const auto shifted = evaluate(c, plan, p0, 4e8);
    near(shifted.disappearances.front().recipient_energy_J, disappearance.recipient_energy_J, 2e-8);
    near(shifted.disappearances.front().recipient_energy_pressure_tangent,
        disappearance.recipient_energy_pressure_tangent, 2e-8);
    near(shifted.final.temperature_K, center.final.temperature_K, 2e-8);
    EXPECT_THROW((void) evaluate(c, plan, p0, 0., .01), std::invalid_argument);

    auto poisoned = plan;
    auto raw = std::make_shared<EqmomSubstepReplayRecord>(*poisoned.substeps.at(3));
    auto& daughters = raw->allocations.at(0);
    ASSERT_EQ(daughters.kind, EqmomAllocationKind::Breakup);
    daughters.product_mass_kg = std::scalbn(xscale, -40);
    daughters.second_product_mass_kg = daughters.donor_mass_kg - daughters.product_mass_kg;
    poisoned.substeps[3] = std::move(raw);
    EXPECT_THROW((void) evaluate(c, poisoned, p0), std::domain_error);
}

TEST(EqmomThermalReplayTest, ContinuousInternalCrossingCanEmptyOneSegmentWithoutRedistribution)
{
    const Case c(true);
    const std::vector<double> moles{1.5 * xscale / molecular_weight};
    CellSpeciesState species(*c.catalog);
    species.dispersedPopulations.push_back({c.schema.population(), moles});
    species.set_amount(*c.catalog, 1, SpeciesPhase::Dissolved, 8. * xscale / molecular_weight);
    // Uniform donor slab on [xscale, 2*xscale) exactly fills the receiving
    // bin after translation. Its internal crossing carries no terminal area.
    EqmomExpandedMoments original{{1., .5, 1. / 3., 0., 0., 0., 0., 0.}};
    const EqmomPopulationState population{1., eqmom_pack_moments(c.schema, 1., moles, original)};
    auto frozen = eqmom_unpack_moments(c.schema, population.number, moles, population.shape);
    auto rule = build_eqmom_quadrature(c.schema, frozen, invert_eqmom_moments(c.schema, frozen));
    EqmomEventBatch batch;
    batch.family_fingerprint = c.schema.fingerprint();
    batch.duration_s = 1.;
    batch.growth.emplace();
    batch.growth->affine = {{11, 0., xscale, 0.}, {22, 0., xscale, 0.}};
    const auto advanced = advance_eqmom_population(c.schema, species, population, batch);
    ASSERT_TRUE(advanced.accepted()) << advanced.diagnostic;
    const auto& crossed = *advanced.endpoint;
    // The second record carries only its predecessor's points, as emitted by E2.
    batch.growth.reset();
    batch.start_time_s = 1.;
    batch.substep_id = 1;
    const auto frozen_again = advance_eqmom_population(c.schema, crossed.species, crossed.population, batch);
    ASSERT_TRUE(frozen_again.accepted()) << frozen_again.diagnostic;
    const auto& endpoint = *frozen_again.endpoint;
    const Plan plan{{1., moles, std::move(frozen), std::move(rule)},
        {endpoint.population.number, dispersed(c, endpoint.species), endpoint.moments, endpoint.quadrature},
        {advanced.replay.front(), frozen_again.replay.front()}};
    const auto result = evaluate(c, plan, p0);
    ASSERT_EQ(result.anchors.size(), 2u);
    ASSERT_EQ(result.interfaces.size(), 1u);
    near(result.interfaces.front().forward_count, 1.);
    const double crossing_energy_scale =
        std::abs(redistribution(2. * xscale, 1., result.anchors.front().temperature_K, p0));
    EXPECT_NEAR(result.interfaces.front().redistribution_J, 0., 2e-11 * crossing_energy_scale);
    EXPECT_NEAR(result.interfaces.front().redistribution_pressure_tangent, 0., 2e-11 * crossing_energy_scale / p0);
    EXPECT_TRUE(result.disappearances.empty());
    EXPECT_FALSE(result.final.family.segments.front().occupied);
    EXPECT_TRUE(result.final.family.segments.back().continuous);
}

TEST(EqmomThermalReplayTest, LowerTerminalRedistributesOnlyTheSurvivingTerminalMeasure)
{
    const Case c;
    const auto plan = source_plan(c, true);
    const auto result = evaluate(c, plan, p0);
    ASSERT_EQ(result.disappearances.size(), 1u);
    const auto& terminal = result.disappearances.front();
    EXPECT_FALSE(result.final.family.occupied);
    near(terminal.mass_kg, xscale);
    near(terminal.count, 1.);
    near(terminal.recipient_energy_J, redistribution(xscale, 1., result.anchors.front().temperature_K, p0));
    EXPECT_NEAR(result.external_energy_J, 0., 2e-11 * std::abs(terminal.recipient_energy_J));
    Sum removed;
    for (const auto& material : result.materials)
        for (const double amount : material.family_mole_change)
            removed += -amount;
    near(removed.value(), 1.5 * xscale / molecular_weight);
}
} // namespace replay_reference
} // namespace SimpleFluid::Reacting

namespace SimpleFluid::Reacting
{
namespace
{
TEST(EqmomCoordinateCapillaryTest, NativeCubicBeta1AndGamma2MatchAnalyticQuadratureAndCapillaryMass)
{
    using namespace family_reference;
    constexpr auto cubic = EqmomCoordinateKind::CubeRootPhysicalMass;
    constexpr auto beta = EqmomKernelKind::Beta;
    constexpr double tolerance = 4096 * std::numeric_limits<double>::epsilon();
    const Population material(4);
    const EqmomPopulationSchema schema{material.species, material.species->fingerprint(), "bubbles", GasBinding{},
        mass_scale, {{7, 1.}},
        {{mass_scale, 8 * mass_scale, beta, 1, 4, 0, cubic}, {8 * mass_scale, 27 * mass_scale, beta, 1, 4, 0, cubic},
            {27 * mass_scale, 64 * mass_scale, beta, 1, 4, 0, cubic},
            {64 * mass_scale, std::numeric_limits<double>::infinity(), EqmomKernelKind::ShiftedGamma, 2, 4, 0, cubic}},
        EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum, EqmomUpperBoundaryPolicy::Unbounded,
        {.inversion = EqmomInversionVersion::StrictCentered, .packing = EqmomPackingVersion::NativeCubicBeta1}};

    // The support endpoints are exact cubes of integer multiples of 2^-20.
    // Every segment therefore uses m(x) = mass_scale * (b + x)^3, including the Gamma tail.
    constexpr std::array counts{3 * count_scale, 2 * count_scale, 4 * count_scale, 5 * count_scale};
    constexpr std::array alpha{2., 3., 4., 2.};
    constexpr std::array beta_shapes{3., 4., 2.};
    constexpr double gamma_scale = 0.25;
    constexpr std::array choose_six{1., 6., 15., 20., 15., 6., 1.};
    std::array<double, counts.size()> segment_mass{}, segment_mass_squared{};
    EqmomExpandedMoments moments;
    for (std::size_t r = 0; r < counts.size(); ++r)
    {
        const double b = static_cast<double>(r + 1);
        const bool bounded = r < beta_shapes.size();
        // Ratios of Beta integrals and Gamma integrals give their raw normalized moments.
        std::array<double, choose_six.size()> raw{1.};
        for (std::size_t k = 1; k < raw.size(); ++k)
        {
            const double power = static_cast<double>(k - 1);
            raw[k] =
                raw[k - 1] * (alpha[r] + power) * (bounded ? 1 / (alpha[r] + beta_shapes[r] + power) : gamma_scale);
        }
        segment_mass[r] = counts[r] * mass_scale * (b * b * b + 3 * b * b * raw[1] + 3 * b * raw[2] + raw[3]);
        for (std::size_t k = 0; k < raw.size(); ++k)
            segment_mass_squared[r] += choose_six[k] * std::pow(b, static_cast<int>(6 - k)) * raw[k];
        segment_mass_squared[r] *= counts[r] * mass_scale * mass_scale;
        if (bounded)
        {
            const double z = (3 * b * raw[2] + raw[3]) / (3 * b + 1);
            moments.moments.insert(moments.moments.end(), {counts[r], counts[r] * raw[1], counts[r] * z});
        }
        else
            for (std::size_t k = 0; k < 5; ++k)
                moments.moments.push_back(counts[r] * raw[k]);
    }

    const auto inversion = invert_eqmom_moments(schema, moments);
    ASSERT_TRUE(inversion.valid());
    const auto rule = build_eqmom_quadrature(schema, moments, inversion);
    const double number = std::accumulate(counts.begin(), counts.end(), 0.);
    const double mass = std::accumulate(segment_mass.begin(), segment_mass.end(), 0.);
    const std::array moles{mass / molar_mass};
    const auto gas = gas_eos(material, 0.);
    const auto law = tension_law();
    EXPECT_THROW(
        (void) solve_eqmom_capillary_family(schema, number, moles, moments, rule, gas, law, reference_T, reference_p),
        std::domain_error);
    const auto family = solve_eqmom_capillary_family(
        schema, number, moles, moments, rule, gas, law, reference_T, reference_p, {}, certified_tail);
    const auto geometry = eqmom_capillary_geometry(schema, family, 1.);
    near_fraction(family.total_mass_kg, mass, tolerance);
    near_fraction(family.total_internal_energy_J, cv * reference_T * mass);
    for (std::size_t r = 0; r < counts.size(); ++r)
    {
        SCOPED_TRACE(r);
        const double b = static_cast<double>(r + 1);
        EXPECT_EQ(inversion.segments[r].status, EqmomInversionStatus::OneKernel);
        EXPECT_EQ(inversion.segments[r].active_components, 1u);
        ASSERT_EQ(rule.segment(r).size(), 4u);
        double previous_mass = schema.segments()[r].lower_mass_kg;
        Sum count, local_mean, curvature, sampled_mass, sampled_mass_squared;
        for (const auto& point : family.segment_points(r))
        {
            const auto& sample = point.sample;
            const double x = sample.local_coordinate;
            const double root = b + x;
            const double kg = mass_scale * root * root * root;
            EXPECT_GT(sample.weight, 0.);
            EXPECT_GT(sample.physical_mass_kg, previous_mass);
            EXPECT_LT(sample.physical_mass_kg, schema.segments()[r].upper_mass_kg);
            near_fraction(sample.physical_mass_kg, kg, tolerance);
            previous_mass = sample.physical_mass_kg;
            count += sample.weight;
            local_mean += sample.weight * x;
            curvature += sample.weight * x * x * (3 * b + x) / (3 * b + 1);
            sampled_mass += sample.weight * sample.physical_mass_kg;
            sampled_mass_squared += sample.weight * sample.physical_mass_kg * sample.physical_mass_kg;
            const auto ref = radius_cubic(kg, reference_T, reference_p, reference_sigma, sigma_slope, 0.);
            near_fraction(point.node.radius_m, ref.r);
            near_fraction(point.node.absolute_pressure_pa, ref.q);
        }
        const auto block = moments.segment(schema, r);
        near_fraction(count.value(), block[0], tolerance);
        near_fraction(local_mean.value(), block[1], tolerance);
        if (r < beta_shapes.size())
            near_fraction(curvature.value(), block[2], tolerance);
        near_fraction(sampled_mass.value(), segment_mass[r], tolerance);
        near_fraction(sampled_mass_squared.value(), segment_mass_squared[r], tolerance);
        near_fraction(family.segments[r].total_mass_kg, segment_mass[r], tolerance);
        near_fraction(geometry.segments[r].mass_kg, segment_mass[r], tolerance);
    }

    auto changed_curvature = moments;
    changed_curvature.segment(schema, 0)[2] = counts[0] / 5; // E[X^2] of Beta(2,3), which differs from E[phi(X)].
    EXPECT_THROW((void) build_eqmom_quadrature(schema, changed_curvature, inversion), std::invalid_argument);
    auto wrong_rank = inversion;
    for (const auto status : {EqmomInversionStatus::Empty, EqmomInversionStatus::TwoKernels,
             EqmomInversionStatus::Dirac, EqmomInversionStatus::EndpointDirac})
    {
        wrong_rank.segments[0].status = status;
        EXPECT_THROW((void) build_eqmom_quadrature(schema, moments, wrong_rank), std::invalid_argument);
    }
    auto extended = inversion;
    extended.segments[0].status = EqmomInversionStatus::ThreeKernels;
    extended.segments[0].active_components = 3;
    EXPECT_THROW((void) build_eqmom_quadrature(schema, moments, extended), std::invalid_argument);
}

TEST(EqmomCoordinateCapillaryTest, CubicAndMixedZeroTensionGeometryMatchesAnalyticMassAndRootArea)
{
    using namespace family_reference;
    using Kind = EqmomCoordinateKind;
    const Population material(8);
    const auto gas = gas_eos(material, 0.);
    SurfaceTensionLaw zero{"zero", 1, 250., 480., false, [](double) { return SurfaceTensionPoint{0., 0.}; }};
    double maximum_geometry_error = 0., maximum_tangent_error = 0.;
    const auto check_geometry = [&](double actual, double expected, double budget = 2e-12)
    {
        near_fraction(actual, expected, budget);
        maximum_geometry_error = std::max(maximum_geometry_error, std::abs(actual - expected) / std::abs(expected));
    };
    for (const auto right : {Kind::CubeRootPhysicalMass, Kind::PhysicalMass})
    {
        SCOPED_TRACE(static_cast<int>(right));
        const bool cube = right == Kind::CubeRootPhysicalMass;
        const EqmomPopulationSchema schema{material.species, material.species->fingerprint(), "bubbles", GasBinding{},
            mass_scale, {{7, 1.}},
            {{mass_scale / 8, 8 * mass_scale, EqmomKernelKind::Beta, 2, 3, 0},
                {8 * mass_scale, 64 * mass_scale, EqmomKernelKind::Beta, cube ? 2u : 1u, cube ? 3u : 24u, 1}},
            EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum, EqmomUpperBoundaryPolicy::FiniteOutletRequired};
        const std::array kinds{Kind::CubeRootPhysicalMass, right};
        const auto coordinate = eqmom_test::with_coordinates(schema, kinds);
        const double left_count = count_scale, right_count = count_scale / 64;
        EqmomExpandedMoments moments;
        for (const auto [count, width] : {std::pair{left_count, 5u}, std::pair{right_count, cube ? 5u : 3u}})
            for (unsigned k = 0; k < width; ++k)
                moments.moments.push_back(count / (k + 1));

        // Left uniform root abscissae span [1/2,2]; the right is either
        // uniform on roots [2,4] or uniform in kg on [8,64].
        const double count = left_count + right_count;
        const double left_mass = left_count * (85. / 32) * mass_scale;
        const double right_mass = right_count * (cube ? 30. : 36.) * mass_scale;
        const std::array moles{(left_mass + right_mass) / molar_mass};
        const auto fit = invert_eqmom_moments(coordinate, moments);
        ASSERT_TRUE(fit.valid());
        const auto rule = build_eqmom_quadrature(coordinate, moments, fit);
        const auto solve = [&](const SurfaceTensionLaw& law, double p, double t)
        { return solve_eqmom_capillary_family(coordinate, count, moles, moments, rule, gas, law, t, p); };

        const auto common = solve(zero, reference_p, reference_T);
        const double rho = reference_p / (R * reference_T);
        const auto area_scale = std::cbrt(36 * pi) * std::pow(mass_scale / rho, 2. / 3);
        const double left_area = area_scale * left_count * (7. / 4);
        const double right_area = area_scale * right_count * (cube ? 28. / 3 : (3. / 5) * (1024. - 32.) / 56.);
        const double expected_volume = (left_mass + right_mass) / rho;
        check_geometry(common.total_volume_m3, expected_volume, 2e-12);
        check_geometry(common.total_area_m2, left_area + right_area, 2e-12);
        check_geometry(common.segments[0].total_mass_kg, left_mass, 2e-12);
        check_geometry(common.segments[1].total_mass_kg, right_mass, 2e-12);
        const auto geometry = eqmom_capillary_geometry(coordinate, common, 1.);
        check_geometry(geometry.d32, 6 * expected_volume / (left_area + right_area), 2e-12);

        constexpr double sigma = .02, sigma_T = -5e-5;
        const SurfaceTensionLaw law{"coordinate-linear", 1, 250., 480., false,
            [](double t) { return SurfaceTensionPoint{std::fma(sigma_T, t - reference_T, sigma), sigma_T}; }};
        const auto curved = solve(law, reference_p, reference_T);
        for (const auto& point : curved.points)
        {
            const auto ref = radius_cubic(point.sample.physical_mass_kg, reference_T, reference_p, sigma, sigma_T, 0.);
            check_geometry(point.node.radius_m, ref.r, 2e-11);
            check_geometry(point.node.absolute_pressure_pa, ref.q, 2e-11);
        }

        // The centered p and T differences should show second-order decay
        // before rounding dominates. Compare the finest step to the tangent.
        for (const bool pressure : {true, false})
        {
            const double exact = pressure ? curved.dtotal_volume_dp_l : curved.dtotal_volume_dT;
            std::array<double, 3> errors{};
            for (unsigned i = 0; i < errors.size(); ++i)
            {
                const double h = std::ldexp(pressure ? 800. : 8., -static_cast<int>(i));
                const double dp = pressure ? h : 0., dt = pressure ? 0. : h;
                const auto plus = solve(law, reference_p + dp, reference_T + dt);
                const auto minus = solve(law, reference_p - dp, reference_T - dt);
                const double derivative = (plus.total_volume_m3 - minus.total_volume_m3) / (2 * h);
                errors[i] = std::abs(derivative - exact) / std::abs(exact);
            }
            EXPECT_LT(errors[1], .5 * errors[0]);
            EXPECT_LT(errors[2], .5 * errors[1]);
            EXPECT_LT(errors[2], 2e-5);
            maximum_tangent_error = std::max(maximum_tangent_error, errors[2]);
        }
    }
    std::ostringstream geometry, tangent;
    geometry << std::scientific << maximum_geometry_error;
    tangent << std::scientific << maximum_tangent_error;
    testing::Test::RecordProperty("max_capillary_geometry_relative_error", geometry.str());
    testing::Test::RecordProperty("max_capillary_fd_tangent_relative_error", tangent.str());
}

TEST(EqmomCoordinateCapillaryTest, AtmosphericHydrogenRecoversNanometreAndMillimetreBubblesTogether)
{
    using family_reference::GasBinding;
    using family_reference::near_fraction;
    using family_reference::Sum;
    constexpr double pressure = 101325., temperature = 300., sigma = .07531;
    constexpr double molar_mass = .00201588, gas_constant = 8.31446261815324, cv_molar = 20.4;
    constexpr double specific_R = gas_constant / molar_mass, sigma_T = -1.5e-4;
    constexpr double four_pi = 4 * std::numbers::pi;
    constexpr double epsilon = std::numeric_limits<double>::epsilon();
    constexpr auto cubic = EqmomCoordinateKind::CubeRootPhysicalMass;
    constexpr auto beta = EqmomKernelKind::Beta;
    const auto mass_at_radius = [](double radius)
    { return (pressure * radius + 2 * sigma) * (four_pi / 3) * radius * radius / (specific_R * temperature); };
    const auto catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{7, "H2", molar_mass, {{"H", 2}}, {SpeciesPhase::Dispersed}}});
    const double cut0 = mass_at_radius(5.e-9), cut1 = mass_at_radius(30.e-9), cut2 = mass_at_radius(80.e-9);
    const double cut3 = mass_at_radius(1.e-3), big_mass = mass_at_radius(1.e-2);
    const double tail_width = (std::cbrt(big_mass) - std::cbrt(cut3)) / 8;
    const double mass_scale = tail_width * tail_width * tail_width;
    const EqmomPopulationSchema schema{catalog, catalog->fingerprint(), "bubbles", GasBinding{}, mass_scale, {{7, 1.}},
        {{cut0, cut1, beta, 1, 4, 0, cubic}, {cut1, cut2, beta, 1, 4, 1, cubic}, {cut2, cut3, beta, 1, 4, 2, cubic},
            {cut3, std::numeric_limits<double>::infinity(), EqmomKernelKind::ShiftedGamma, 2, 4, 3, cubic}},
        EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum, EqmomUpperBoundaryPolicy::Unbounded,
        {.inversion = EqmomInversionVersion::StrictCentered, .packing = EqmomPackingVersion::NativeCubicBeta1}};
    const ThermodynamicBounds bounds{280., 320., 1.e4, 1.e8};
    const auto gas = make_ideal_gas_mixture(catalog, {{cv_molar, temperature, cv_molar * temperature}}, bounds);
    const SurfaceTensionLaw law{"atmospheric-hydrogen", 1, 280., 320., false,
        [](double t) { return SurfaceTensionPoint{std::fma(sigma_T, t - temperature, sigma), sigma_T}; }};

    constexpr std::array radii{10.e-9, 63.7e-9, 100.e-9};
    constexpr double nano_count = 0x1p24, tail_count = 2.;
    EqmomExpandedMoments moments{std::vector<double>(schema.total_moment_width())};
    Sum mass;
    for (std::size_t i = 0; i < radii.size(); ++i)
    {
        const double kg = mass_at_radius(radii[i]);
        const eqmom_coordinate_detail::EqmomSegmentCoordinate coord{schema, i};
        const auto packet = coord.native_packet(coord.physical_mass_kg_to_local(kg), nano_count);
        std::ranges::copy_n(packet.begin(), moments.segment(schema, i).size(), moments.segment(schema, i).begin());
        mass += nano_count * kg;
    }
    // The two-atom Gamma2 limit has one bubble at local coordinate zero
    // and one at eight, which sets their radii to 1 mm and 10 mm.
    auto tail = moments.segment(schema, radii.size());
    constexpr std::array tail_raw{2., 8., 64., 512., 4096.};
    std::ranges::copy(tail_raw, tail.begin());
    mass += cut3;
    mass += big_mass;
    constexpr double count = radii.size() * nano_count + tail_count;
    const std::array moles{mass.value() / molar_mass};
    const auto fit = invert_eqmom_moments(schema, moments);
    ASSERT_TRUE(fit.valid());
    const auto rule = build_eqmom_quadrature(schema, moments, fit);
    const auto family = solve_eqmom_capillary_family(
        schema, count, moles, moments, rule, *gas, law, temperature, pressure, {{}, pressure}, {false, true});
    ASSERT_EQ(family.segments.size(), 4u);
    for (std::size_t i = 0; i < radii.size(); ++i)
    {
        ASSERT_EQ(family.segment_points(i).size(), 1u);
        const auto& node = family.segment_points(i).front().node;
        near_fraction(node.radius_m, radii[i]);
        // At the common lower endpoint the unshifted ideal-gas radius makes
        // the pressure residual slope negative for each of these samples.
        const double lower_radius =
            std::cbrt(mass_at_radius(radii[i]) * specific_R * temperature / ((four_pi / 3) * pressure));
        EXPECT_LT(1 - 2 * sigma / (3 * lower_radius * pressure), 0.);
    }
    ASSERT_EQ(family.segment_points(3).size(), 2u);
    near_fraction(family.segment_points(3).front().node.radius_m, 1.e-3);
    near_fraction(family.segment_points(3).back().node.radius_m, 1.e-2);

    Sum volume, volume_p, volume_T;
    for (const auto& [sample, node] : family.points)
    {
        SCOPED_TRACE(sample.physical_mass_kg);
        // Independent radius-space root of p*r^3 + 2*sigma*r^2 = C.
        const double C = sample.physical_mass_kg * specific_R * temperature / (four_pi / 3);
        double lo = 0., hi = std::cbrt(C / pressure);
        for (int k = 0; k < 64; ++k)
        {
            const double r = std::midpoint(lo, hi);
            if (r * r * (pressure * r + 2 * sigma) > C)
                hi = r;
            else
                lo = r;
        }
        const double r = std::midpoint(lo, hi), q = pressure + 2 * sigma / r;
        const double slope = r * (3 * pressure * r + 4 * sigma);
        const double rp = -r * r * r / slope, rT = (C / temperature - 2 * sigma_T * r * r) / slope;
        const double V = four_pi / 3 * r * r * r, Vp = four_pi * r * r * rp, VT = four_pi * r * r * rT;
        near_fraction(node.absolute_pressure_pa, q);
        EXPECT_GT(node.stability_margin, 2. / 3.);
        near_fraction(node.stability_margin, (2 + pressure / q) / 3);
        near_fraction(node.dp_a_dp_l, 1 - 2 * sigma * rp / (r * r));
        near_fraction(node.dp_a_dT, 2 * sigma_T / r - 2 * sigma * rT / (r * r));
        near_fraction(node.volume_m3, V);
        near_fraction(node.dvolume_dp_l, Vp);
        near_fraction(node.dvolume_dT, VT);
        EXPECT_LE(std::abs(std::fma(-sigma, 2 / node.radius_m, node.absolute_pressure_pa - pressure)),
            16 * epsilon * node.absolute_pressure_pa);
        volume += sample.weight * V;
        volume_p += sample.weight * Vp;
        volume_T += sample.weight * VT;
    }

    const double heat_capacity = moles[0] * cv_molar;
    const PartialMolarEnthalpyLaw enthalpy{{"ideal-hydrogen", 1, catalog->fingerprint()}, bounds,
        [](double t, double, std::span<const double>)
        {
            constexpr double cp = cv_molar + gas_constant;
            return PartialMolarEnthalpyPoint{{cp * t}, {cp}, {0.}};
        }};
    const EqmomFrozenThermalStock stock{count, moles, moments, rule};
    const EqmomCellThermalInput input{stock, stock, {}, {}, heat_capacity * temperature, volume.value(), {}};
    const EqmomThermalReplayConfig config{schema, *gas, law, enthalpy, {}, {}, {}, {false, true}};
    const auto replay = evaluate_eqmom_thermal_replay(config, input, pressure);
    near_fraction(replay.final.temperature_K, temperature);
    near_fraction(replay.final.total_volume_m3, volume.value());
    const double dT_dp = -pressure * volume_p.value() / (heat_capacity + pressure * volume_T.value());
    near_fraction(replay.final.dtemperature_dp_l, dT_dp);
    near_fraction(replay.final.compressibility_m3_per_Pa, -volume_p.value() - volume_T.value() * dT_dp);

    const auto& nano = family.segment_points(1).front().node;
    const std::array fractions{1.};
    const double q = nano.absolute_pressure_pa;
    // The first range ends below the stable root, and the second starts above it.
    for (const auto interval : {CaloricPressureInterval{pressure, .95 * q}, CaloricPressureInterval{1.05 * q, 1.e8}})
        EXPECT_THROW(
            (void) solve_qbmm_capillary_node(*gas, fractions, law, nano.mass_kg, 1., temperature, pressure, {interval}),
            std::domain_error);
}

TEST(EqmomCoordinateCapillaryTest, UnstableOrNonmonotonePressureSamplesCannotAdmitABracket)
{
    constexpr double p = 101325., T = 300., sigma = .07531;
    constexpr double mass = (4. / 3.) * std::numbers::pi * (2 * sigma) * (2 * sigma) * (2 * sigma);
    const auto catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{7, "H2", .00201588, {{"H", 2}}, {SpeciesPhase::Dispersed}}});
    // With v=1/L^3 and this bubble mass, the Laplace jump is L itself.
    // The residual F=(q-p)-L starts negative, rises above zero, decreases
    // in the unstable third interval, and then rises toward the upper bound.
    const MixtureThermodynamics gas{catalog, {280., 320., p, p + 100}, EOSKind::Gas,
        [](double t, double q, std::span<const double>)
        {
            constexpr std::array offsets{0., 10., 30., 60.}, jumps{1., 12., 18., 54.}, slopes{1.1, .3, 1.2, .2};
            const double x = q - p;
            double integral_v = 0.;
            std::size_t i = 0;
            for (; i + 1 < offsets.size() && x >= offsets[i + 1]; ++i)
                integral_v += (1 / (jumps[i] * jumps[i]) - 1 / (jumps[i + 1] * jumps[i + 1])) / (2 * slopes[i]);
            const double jump = std::fma(slopes[i], x - offsets[i], jumps[i]);
            integral_v += (1 / (jumps[i] * jumps[i]) - 1 / (jump * jump)) / (2 * slopes[i]);
            const double rho = jump * jump * jump, rho_p = 3 * jump * jump * slopes[i];
            const double h = 7000 * t + integral_v;
            return MixtureThermodynamicPoint{rho, h - q / rho, h, 7000., q * rho_p / (rho * rho), 0., rho_p, {q}};
        }};
    const auto law = make_constant_surface_tension_law(sigma);
    const std::array fractions{1.};
    const auto solve = [&](double lo, double hi, std::optional<double> seed = {})
    { return solve_qbmm_capillary_node(gas, fractions, law, mass, 1., T, p, {CaloricPressureInterval{lo, hi}, seed}); };
    // At offset 10 + 2/0.7 the stable seed resolves F, but the upper endpoint is unstable.
    EXPECT_THROW((void) solve(p, p + 50, p + 10 + 2 / .7), std::domain_error);
    EXPECT_THROW((void) solve(p, p + 50), std::domain_error);          // Unstable upper bound.
    EXPECT_THROW((void) solve(p, p + 11), std::domain_error);          // Stable upper bound with negative residual.
    EXPECT_THROW((void) solve(p, p + 100), std::domain_error);         // Unstable, positive-residual midpoint.
    EXPECT_THROW((void) solve(p + 50, p + 100), std::domain_error);    // No admissible lower bound.
    EXPECT_THROW((void) solve(p, p + 100, p + 50), std::domain_error); // Unresolved seed on the unstable side.
    try
    {
        // Both the seed and the upper bound are stable, but F(seed) > F(upper).
        (void) solve(p, p + 65, p + 28);
        FAIL() << "A sampled nonmonotone branch must be rejected before narrowing the bracket.";
    }
    catch (const std::domain_error& error)
    {
        EXPECT_NE(std::string_view{error.what()}.find("non-monotone"), std::string_view::npos);
    }
}

TEST(EqmomTargetedBirthThermalReplayTest, BroadenedBirthReplaysChronologicallyWithCapillaryPressure)
{
    using namespace replay_reference;
    const Case c(true);
    constexpr double target = 1.375 * xscale;
    CellSpeciesState stocks(*c.catalog);
    stocks.dispersedPopulations.push_back({c.schema.population(), {0.}});
    stocks.set_amount(*c.catalog, 1, SpeciesPhase::Dissolved, 8. * xscale / molecular_weight);
    const std::vector<double> native{0.};
    const EqmomPopulationState empty{0., eqmom_initialize_monodisperse(c.schema, 0., native)};
    auto initial = eqmom_unpack_moments(c.schema, 0., native, empty.shape);
    auto initial_rule = build_eqmom_quadrature(c.schema, initial, invert_eqmom_moments(c.schema, initial));

    EqmomEventBatch events;
    events.family_fingerprint = c.schema.fingerprint();
    events.step_id = 91;
    events.duration_s = 1.;
    events.birth_kernels = {make_eqmom_beta_birth_for_mean_mass(c.schema, 1., target,
        {EqmomBetaBirthWidthBasis::FractionOfNearestEndpointDistance, .01}, EqmomPhaseExchange::Dissolved)};
    const auto update = advance_eqmom_population_substepped(c.schema, stocks, empty, events);
    ASSERT_TRUE(update.accepted()) << update.diagnostic;
    ASSERT_EQ(update.replay.size(), 2u);
    EXPECT_TRUE(update.replay.front()->predecessor_samples.empty());
    EXPECT_EQ(update.replay.back()->predecessor_samples.size(), 3u);
    EXPECT_EQ(update.replay.back()->start_time_s, .5);
    const auto& endpoint = *update.endpoint;
    const Plan plan{{0., native, std::move(initial), std::move(initial_rule)},
        {endpoint.population.number, dispersed(c, endpoint.species), endpoint.moments, endpoint.quadrature},
        update.replay};
    const auto replay = evaluate(c, plan, p0);
    ASSERT_EQ(replay.anchors.size(), 2u);
    EXPECT_EQ(endpoint.population.number, 1.);
    near(replay.final.family.total_mass_kg, target);
    near(replay.final.phases[0].moles[0] * molecular_weight, 8. * xscale - target);

    Sum capillary_volume;
    for (const auto& sample : endpoint.quadrature.points)
    {
        const auto reference = bubble(sample.physical_mass_kg, replay.final.temperature_K, p0, 0.);
        EXPECT_GT(reference.q, p0);
        capillary_volume += sample.weight * reference.volume;
    }
    near(replay.final.family.total_volume_m3, capillary_volume.value());
}

TEST(EqmomTargetedBirthThermalReplayTest, SlidingBirthAndFilmKeepTheirGrossTransfersAcrossPressureReplay)
{
    using namespace replay_reference;
    const Case c;
    constexpr double unit = xscale / molecular_weight, dissolved = 8. * unit, target = 1.375 * xscale;
    const std::vector moles{3. * unit};
    CellSpeciesState stocks(*c.catalog);
    stocks.dispersedPopulations.push_back({c.schema.population(), moles});
    stocks.set_amount(*c.catalog, 1, SpeciesPhase::Dissolved, dissolved);
    const EqmomPopulationState predecessor{1., eqmom_initialize_monodisperse(c.schema, 1., moles)};
    auto moments = eqmom_unpack_moments(c.schema, 1., moles, predecessor.shape);
    auto rule = build_eqmom_quadrature(c.schema, moments, invert_eqmom_moments(c.schema, moments));

    EqmomEventBatch events;
    events.family_fingerprint = c.schema.fingerprint();
    events.duration_s = 1.;
    events.lower_outlet = EqmomPhaseExchange::Dissolved;
    events.birth_equilibrium_mol_per_m3 = dissolved;
    events.film = EqmomImplicitFilm{1, 1., [](const EqmomSecondaryPoint&, std::uint32_t regime)
        { return EqmomFilmValues{regime == 22 ? .5 : 0., 1., 9. * unit}; }};
    events.birth_kernels = {make_eqmom_beta_birth_for_mean_mass(c.schema, 2., target,
        {EqmomBetaBirthWidthBasis::FractionOfNearestEndpointDistance, .01}, EqmomPhaseExchange::Dissolved)};
    const auto update = advance_eqmom_population_substepped(c.schema, stocks, predecessor, events);
    ASSERT_TRUE(update.accepted()) << update.diagnostic;
    ASSERT_EQ(update.replay.size(), 2u);
    const auto& endpoint = *update.endpoint;
    // One tail bubble returns a quarter of the mole unit in each half-step.
    // At the threshold each half consumes precisely that amount in the Beta births.
    near(endpoint.population.number, 1. + .5 * xscale / target);
    near(endpoint.species.amount(*c.catalog, 1, SpeciesPhase::Dissolved), dissolved);
    const Plan plan{{1., moles, std::move(moments), std::move(rule)},
        {endpoint.population.number, dispersed(c, endpoint.species), endpoint.moments, endpoint.quadrature},
        update.replay};
    double reference_volume = 0.;
    for (const double pressure : {p0, 1.125 * p0})
    {
        const auto replay = evaluate(c, plan, pressure, 0., 0., dissolved);
        ASSERT_EQ(replay.anchors.size(), 2u);
        std::array<Sum, 2> born, dissolved_by_film;
        for (const auto& material : replay.materials)
        {
            if (material.kind != EqmomAllocationKind::Birth && material.kind != EqmomAllocationKind::Film)
                continue;
            ASSERT_EQ(material.family_mole_change.size(), 1u);
            ASSERT_LT(material.substep, born.size());
            if (material.kind == EqmomAllocationKind::Birth)
                born[material.substep] += material.family_mole_change.front();
            else
                dissolved_by_film[material.substep] += -material.family_mole_change.front();
        }
        for (std::size_t i = 0; i < born.size(); ++i)
        {
            near(born[i].value(), .25 * unit);
            near(dissolved_by_film[i].value(), .25 * unit);
        }
        near(replay.final.phases.front().moles.front(), dissolved);
        near(replay.final.family.total_mass_kg, 3. * xscale);
        EXPECT_EQ(replay.external_energy_J, 0.);
        if (pressure == p0)
            reference_volume = replay.final.family.total_volume_m3;
        else
            EXPECT_LT(replay.final.family.total_volume_m3, reference_volume);
    }
}

TEST(EqmomCoordinateThermalReplayTest, MixedChronologicalCrossingReconcilesEnergyAndRejectsChangedAllocations)
{
    using namespace replay_reference;
    using Kind = EqmomCoordinateKind;
    const Case c;
    constexpr std::array kinds{Kind::PhysicalMass, Kind::CubeRootPhysicalMass};
    const auto coordinate = eqmom_test::with_coordinates(c.schema, kinds);
    constexpr double original_mass = 1.5 * xscale, final_mass = 25. * xscale, liquid_kg = 64. * xscale;
    CellSpeciesState species(*c.catalog);
    std::vector<double> native{original_mass / molecular_weight};
    species.dispersedPopulations.push_back({c.schema.population(), native});
    species.set_amount(*c.catalog, 1, SpeciesPhase::Dissolved, liquid_kg / molecular_weight);
    const EqmomPopulationState original{1., eqmom_initialize_monodisperse(coordinate, 1., native)};
    auto moments = eqmom_unpack_moments(coordinate, 1., native, original.shape);
    auto rule = build_eqmom_quadrature(coordinate, moments, invert_eqmom_moments(coordinate, moments));

    EqmomEventBatch batch;
    batch.family_fingerprint = coordinate.fingerprint();
    batch.step_id = 11;
    batch.duration_s = 1.;
    batch.growth.emplace();
    batch.growth->affine = {{11, 0., final_mass - original_mass, 0.}, {22, 0., final_mass - original_mass, 0.}};
    const auto growth = advance_eqmom_population(coordinate, species, original, batch);
    ASSERT_TRUE(growth.accepted()) << growth.diagnostic;
    auto next = *growth.endpoint;
    batch.growth.reset();
    batch.start_time_s = 1.;
    batch.substep_id = 1;
    const auto stationary = advance_eqmom_population(coordinate, next.species, next.population, batch);
    ASSERT_TRUE(stationary.accepted()) << stationary.diagnostic;
    next = *stationary.endpoint;
    const Plan plan{{1., native, std::move(moments), std::move(rule)},
        {next.population.number, dispersed(c, next.species), next.moments, next.quadrature},
        {growth.replay.front(), stationary.replay.front()}};

    const auto gas_eos = gas(c, 0.);
    const auto liquid_eos = liquid(c, 0.);
    const auto gas_h = gas_enthalpy(c, 0.);
    const auto liquid_h = liquid_enthalpy(c, 0.);
    const std::array counterparts{EqmomThermalCounterpartBinding{EqmomPhaseExchange::Dissolved, 0, &liquid_h}};
    EqmomThermalReplayConfig config{coordinate, *gas_eos, c.surface, gas_h, counterparts, {}};
    config.domain.unbounded_tail_certified = true;
    const std::array phases{PhaseThermalState{liquid_eos, {liquid_kg / molecular_weight}, p0}};
    const auto seed = bubble(original_mass, t0, p0, 0.);
    const double advected = seed.internal_energy + liquid_kg * liquid_energy(t0, p0, 0.);
    const double volume = seed.volume + liquid_kg * liquid_volume(p0);
    const auto evaluate_plan = [&](const Plan& replay, double pressure)
    {
        const EqmomCellThermalInput input{
            replay.before.view(), replay.after.view(), phases, replay.substeps, advected, volume};
        return evaluate_eqmom_thermal_replay(config, input, pressure);
    };
    const auto recovered = evaluate_plan(plan, p0);
    ASSERT_EQ(recovered.anchors.size(), 2u);
    ASSERT_EQ(recovered.interfaces.size(), 1u);
    near(recovered.interfaces[0].forward_count, 1.);
    EXPECT_EQ(recovered.interfaces[0].redistribution_J, 0.);
    near(recovered.final.family.total_mass_kg, final_mass);
    near(recovered.final.phases[0].moles[0] * molecular_weight, liquid_kg - (final_mass - original_mass));
    const double t = recovered.final.temperature_K;
    const auto target = bubble(final_mass, t, p0, 0.);
    const double remaining_liquid = liquid_kg - (final_mass - original_mass);
    const double final_volume = target.volume + remaining_liquid * liquid_volume(p0);
    const double final_energy = target.internal_energy + remaining_liquid * liquid_energy(t, p0, 0.);
    near(recovered.final.total_volume_m3, final_volume);
    const double work = p0 * (final_volume - volume);
    const double energy_scale = std::abs(final_energy) + std::abs(work) + std::abs(advected);
    const double energy_error = std::abs(final_energy + work - advected) / energy_scale;
    EXPECT_LE(energy_error, 2e-11);
    std::ostringstream metric;
    metric << std::scientific << energy_error;
    testing::Test::RecordProperty("max_replay_work_relative_error", metric.str());

    constexpr double dp = 25.;
    const auto plus = evaluate_plan(plan, p0 + dp);
    const auto minus = evaluate_plan(plan, p0 - dp);
    near((minus.final.total_volume_m3 - plus.final.total_volume_m3) / (2 * dp),
        recovered.final.compressibility_m3_per_Pa, 1e-6);

    Plan altered = plan;
    auto record = std::make_shared<EqmomSubstepReplayRecord>(*plan.substeps.front());
    ASSERT_EQ(record->allocations.size(), 1u);
    record->allocations[0].product_mass_kg += xscale;
    record->allocations[0].family_mole_change[0] += xscale / molecular_weight;
    altered.substeps.front() = record;
    try
    {
        (void) evaluate_plan(altered, p0);
        FAIL() << "Changed physical allocations cannot pass the local moment audit.";
    }
    catch (const std::invalid_argument& error)
    {
        EXPECT_NE(std::string_view{error.what()}.find("signed local moment ledger"), std::string_view::npos);
    }
    record = std::make_shared<EqmomSubstepReplayRecord>(*plan.substeps.front());
    record->family_fingerprint = c.schema.fingerprint();
    altered.substeps.front() = record;
    EXPECT_THROW((void) evaluate_plan(altered, p0), std::invalid_argument);
}
} // namespace
} // namespace SimpleFluid::Reacting
