/** @file testQbmmCapillaryThermodynamics.cc
 * @brief Independent local mechanical equilibrium, differentiation and gas-energy work references.
 */
#include "MoM/QbmmCapillaryThermodynamics.hh"

#include "MoM/QbmmPopulationSchema.hh"
#include "materials/PhaseThermodynamics.hh"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
namespace R = SimpleFluid::Reacting;
constexpr double pi = std::numbers::pi;
constexpr double scale = 1e-18, temperature = 340., liquid_pressure = 1e5;
constexpr double molar_gas_constant = 8., sigma0 = 0.06, sigma_slope = -2e-4;
constexpr R::ThermodynamicBounds bounds{250., 500., 1e3, 4e6};
constexpr std::array pure_x{1., 0.};

std::shared_ptr<const R::SpeciesCatalog> catalog()
{
    const std::vector phases{R::SpeciesPhase::Dispersed};
    return std::make_shared<const R::SpeciesCatalog>(
        std::vector<R::SpeciesDefinition>{{1, "A", 0.020, {{"X", 1}}, phases}, {2, "B", 0.040, {{"X", 2}}, phases}});
}

struct GasBinding
{
    enum class Role
    {
        DispersedGas
    };
    Role role = Role::DispersedGas;
    std::string identity = "bubbles";
};

R::QbmmPopulationSchema make_schema(const std::shared_ptr<const R::SpeciesCatalog>& species, bool mixed)
{
    const double y = mixed ? 0.5 : 1.;
    return {species, species->fingerprint(), "bubbles", GasBinding{}, scale, {{1, y}, {2, 1. - y}}};
}

struct Stock
{
    double count;
    R::QbmmShapeState shape;
    std::vector<double> moles;

    R::QbmmCellView view(const R::QbmmPopulationSchema& schema) const
    {
        return {schema.population(), schema.catalog().fingerprint(), moles, count, shape, schema.fingerprint()};
    }
};

// Rank one carries 5 bubbles of mass 2*scale. Rank two carries 2 of scale and 3 of 4*scale.
Stock stock(const R::QbmmPopulationSchema& schema, bool two)
{
    return {
        5., two ? R::QbmmShapeState{50., 194.} : R::QbmmShapeState{20., 40.}, schema.species_moles(two ? 14. : 10.)};
}

std::shared_ptr<const R::MixtureThermodynamics> ideal_gas(
    const std::shared_ptr<const R::SpeciesCatalog>& species, R::ThermodynamicBounds domain = bounds)
{
    return R::make_ideal_gas_mixture(species, {{20., 300., 6000.}, {32., 300., 9600.}}, domain,
        R::EnergyConvention::IncludesFormationEnergy, molar_gas_constant);
}

void near_relative(double got, double expected, double tolerance = 2e-11)
{
    EXPECT_NEAR(got, expected, tolerance * std::abs(expected));
}

double sphere_volume(double r)
{
    return 4. * pi / 3. * r * r * r;
}

// Independent radius-space bracket for v=b+RT/(p+P). For b=P=0 the polynomial is
// p_l*r^3 + 2*sigma*r^2 - 3*m*R*T/(4*pi). No production root or EOS callback is used.
struct ReferenceNode
{
    double radius, pressure, volume, area, energy, carrier;
};

ReferenceNode reference_node(double m, double T, double pl, double sigma, double gas_constant, double cv,
    double covolume = 0., double stiffening_pressure = 0.)
{
    double lo = std::cbrt(3. * m * covolume / (4. * pi));
    double hi = std::cbrt(3. * m * (covolume + gas_constant * T / (pl + stiffening_pressure)) / (4. * pi));
    for (unsigned iter = 0; iter < 80; ++iter)
    {
        const double r = std::midpoint(lo, hi);
        const double residual = (sphere_volume(r) - m * covolume) * ((pl + stiffening_pressure) * r + 2. * sigma) -
                                m * gas_constant * T * r;
        if (residual > 0.)
            hi = r;
        else
            lo = r;
    }
    const double r = std::midpoint(lo, hi), volume = sphere_volume(r), pressure = pl + 2. * sigma / r;
    const double energy = m * cv * T + stiffening_pressure * (volume - m * covolume);
    return {r, pressure, volume, 4. * pi * r * r, energy, energy + pl * volume};
}

TEST(QbmmCapillaryThermodynamicsTest, IdealCubicForPureAndMixedGasAtBothMomentRanks)
{
    const auto species = catalog();
    const auto gas = ideal_gas(species);
    const auto law = R::make_constant_surface_tension_law(sigma0);
    for (bool mixed : {false, true})
    {
        const auto schema = make_schema(species, mixed);
        const double gas_constant = mixed ? 300. : 400., cv = mixed ? 900. : 1000.;
        for (bool two : {false, true})
        {
            SCOPED_TRACE(::testing::Message() << "mixed=" << mixed << " two=" << two);
            const auto cell = stock(schema, two);
            const auto family =
                R::solve_qbmm_capillary_family(schema, cell.view(schema), *gas, law, temperature, liquid_pressure);
            ASSERT_EQ(family.active_atoms, two ? 2u : 1u);
            EXPECT_EQ(family.energy_basis, R::QbmmCapillaryEnergyBasis::MechanicalGasInternalEnergy);
            near_relative(family.surface_tension_N_per_m, sigma0);
            EXPECT_EQ(family.d_surface_tension_dT_N_per_m_K, 0.);
            double volume = 0., area = 0., energy = 0., carrier = 0., min_margin = 1.;
            for (unsigned i = 0; i < family.active_atoms; ++i)
            {
                const double m = scale * (two ? (i == 0 ? 1. : 4.) : 2.), count = two ? (i == 0 ? 2. : 3.) : 5.;
                const auto expected = reference_node(m, temperature, liquid_pressure, sigma0, gas_constant, cv);
                const auto& node = family.nodes[i];
                near_relative(node.count, count);
                near_relative(node.mass_kg, m);
                near_relative(node.radius_m, expected.radius);
                near_relative(node.diameter_m, 2. * expected.radius);
                near_relative(node.absolute_pressure_pa, expected.pressure);
                near_relative(node.laplace_pressure_pa, 2. * sigma0 / expected.radius);
                near_relative(node.volume_m3, expected.volume);
                near_relative(node.area_m2, expected.area);
                near_relative(node.point.density, m / expected.volume);
                near_relative(node.internal_energy_J, expected.energy);
                near_relative(node.carrier_enthalpy_J, expected.carrier);
                const double margin = 1. - 2. * sigma0 / (3. * expected.radius * expected.pressure);
                near_relative(node.stability_margin, margin);
                min_margin = std::min(min_margin, margin);
                volume += count * expected.volume;
                area += count * expected.area;
                energy += count * expected.energy;
                carrier += count * expected.carrier;
            }
            near_relative(family.minimum_stability_margin, min_margin);
            near_relative(family.total_count, cell.count);
            near_relative(family.total_mass_kg, scale * (two ? 14. : 10.));
            near_relative(family.total_volume_m3, volume);
            near_relative(family.total_area_m2, area);
            near_relative(family.total_internal_energy_J, energy);
            near_relative(family.carrier_enthalpy_J, carrier);
            const auto geometry = R::qbmm_geometry(family, 0.125);
            ASSERT_TRUE(geometry.surface_tension_N_per_m);
            EXPECT_EQ(*geometry.surface_tension_N_per_m, sigma0);
            near_relative(geometry.area_density, area / 0.125);
            ASSERT_TRUE(geometry.d32);
            near_relative(*geometry.d32, 6. * volume / area);
            for (unsigned i = 0; i < family.active_atoms; ++i)
            {
                EXPECT_EQ(geometry.absolute_pressure_pa[i], family.nodes[i].absolute_pressure_pa);
                EXPECT_EQ(geometry.laplace_pressure_pa[i], family.nodes[i].laplace_pressure_pa);
                EXPECT_EQ(geometry.density_kg_per_m3[i], family.nodes[i].point.density);
            }
        }
    }
}

TEST(QbmmCapillaryThermodynamicsTest, EosBoundsConstrainInternalAbsolutePressure)
{
    const auto species = catalog();
    const auto law = R::make_constant_surface_tension_law(sigma0);
    const auto gas = ideal_gas(species, {250., 500., 1e5, 1e6});
    const double pl = 5e4;
    const auto expected = reference_node(scale, temperature, pl, sigma0, 400., 1000.);
    ASSERT_GT(expected.pressure, gas->bounds().minimum_pressure);
    near_relative(R::solve_qbmm_capillary_node(*gas, pure_x, law, scale, 1., temperature, pl).absolute_pressure_pa,
        expected.pressure);
    ASSERT_GT(reference_node(1e-24, temperature, pl, sigma0, 400., 1000.).pressure, gas->bounds().maximum_pressure);
    EXPECT_THROW((void) R::solve_qbmm_capillary_node(*gas, pure_x, law, 1e-24, 1., temperature, pl), std::domain_error);

    const auto tiny_tension = R::make_constant_surface_tension_law(1e-24);
    const auto tiny = R::solve_qbmm_capillary_node(*gas, pure_x, tiny_tension, scale, 1., temperature, 2e5);
    near_relative(tiny.absolute_pressure_pa, 2e5, 1e-14);
    EXPECT_TRUE(std::isfinite(tiny.radius_m));
    EXPECT_GT(tiny.radius_m, 0.);
    EXPECT_TRUE(std::isfinite(tiny.volume_m3));
    EXPECT_GT(tiny.volume_m3, 0.);
    near_relative(tiny.stability_margin, 1., 1e-14);
}

TEST(QbmmCapillaryThermodynamicsTest, ResolvedWarmPressureChecksUpperEndpointOnce)
{
    const auto species = catalog();
    const auto ideal = ideal_gas(species);
    // At q=RT the density is exactly one. Unit radius and a one-pascal
    // jump place the root exactly on either endpoint without sign ambiguity.
    constexpr double seed = 400. * temperature, carrier = seed - 1.;
    const double mass = sphere_volume(1.);
    const auto law = R::make_constant_surface_tension_law(.5);
    unsigned calls = 0;
    const R::MixtureThermodynamics gas{species, bounds, R::EOSKind::Gas,
        [&](double t, double p, std::span<const double> x)
        {
            ++calls;
            return ideal->evaluate(t, p, x);
        }};
    for (const auto interval : {R::CaloricPressureInterval{carrier, bounds.maximum_pressure},
             R::CaloricPressureInterval{seed, bounds.maximum_pressure}, R::CaloricPressureInterval{carrier, seed}})
    {
        calls = 0;
        const auto node =
            R::solve_qbmm_capillary_node(gas, pure_x, law, mass, 1., temperature, carrier, {interval, seed});
        EXPECT_EQ(calls, interval.upper == seed ? 1u : 2u);
        EXPECT_EQ(node.absolute_pressure_pa, seed);
    }
    // Both excluded roots are within the numerical residual tolerance.
    for (const auto interval : {R::CaloricPressureInterval{carrier, std::nextafter(seed, carrier)},
             R::CaloricPressureInterval{std::nextafter(seed, bounds.maximum_pressure), bounds.maximum_pressure}})
        EXPECT_THROW((void) R::solve_qbmm_capillary_node(gas, pure_x, law, mass, 1., temperature, carrier, {interval}),
            std::domain_error);
}

TEST(QbmmCapillaryThermodynamicsTest, ConvergesRelativeToInternalPressureBelowOnePascal)
{
    constexpr double pl = 1e-16, expected_pressure = 2e-16;
    // At T=1 K, R=1 J/(kg K) gives rho=q and an exactly cancelling caloric identity.
    const R::MixtureThermodynamics gas{catalog(), {0.5, 2., 0.5e-16, 3e-16}, R::EOSKind::Gas,
        [](double t, double q, std::span<const double> x)
        {
            const double rho = q / t;
            return R::MixtureThermodynamicPoint{rho, t, 2. * t, 1., 0., -rho / t, 1. / t, {q * x[0], q * x[1]}, {}};
        }};
    const double mass = sphere_volume(1.) * expected_pressure;
    const auto law = R::make_constant_surface_tension_law((expected_pressure - pl) / 2.);
    const auto node = R::solve_qbmm_capillary_node(gas, pure_x, law, mass, 1., 1., pl);
    near_relative(node.absolute_pressure_pa, expected_pressure, 1e-12);
    near_relative(node.radius_m, 1., 1e-12);
}

TEST(QbmmCapillaryThermodynamicsTest, CompatibleRoundedStocksUseTheDeclaredFixedComposition)
{
    const auto species = catalog();
    const auto schema = make_schema(species, true);
    const auto ideal = ideal_gas(species);
    auto material = stock(schema, true);
    const double rounding = 48 * std::numeric_limits<double>::epsilon();
    material.moles[0] *= 1 + rounding;
    material.moles[1] *= 1 - rounding;
    unsigned calls = 0;
    const R::MixtureThermodynamics gas{species, bounds, R::EOSKind::Gas,
        [&](double t, double p, std::span<const double> x)
        {
            ++calls;
            near_relative(x[0], 2. / 3., 1e-14);
            near_relative(x[1], 1. / 3., 1e-14);
            return ideal->evaluate(t, p, x);
        }};
    const auto law = R::make_constant_surface_tension_law(0.);
    const auto result =
        R::solve_qbmm_capillary_family(schema, material.view(schema), gas, law, temperature, liquid_pressure);
    EXPECT_EQ(result.active_atoms, 2u);
    EXPECT_EQ(calls, 1u);
}

R::SurfaceTensionLaw variable_tension()
{
    return {"linear-test", 1, 250., 500., false,
        [](double t) { return R::SurfaceTensionPoint{sigma0 + sigma_slope * (t - temperature), sigma_slope}; },
        "sigma(340)=0.06,slope=-0.0002"};
}

TEST(QbmmCapillaryThermodynamicsTest, LawMetadataDomainOutputsAndEnergyBasis)
{
    const auto eval = [](double) { return R::SurfaceTensionPoint{0., 0.}; };
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(R::SurfaceTensionLaw("", 1, 200., 500., false, eval), std::invalid_argument);
    EXPECT_THROW(R::SurfaceTensionLaw("test", 0, 200., 500., false, eval), std::invalid_argument);
    EXPECT_THROW(R::SurfaceTensionLaw("test", 1, 500., 200., false, eval), std::invalid_argument);
    EXPECT_THROW(R::SurfaceTensionLaw("test", 1, nan, 500., false, eval), std::invalid_argument);
    EXPECT_THROW(R::SurfaceTensionLaw("test", 1, 200., 500., false, {}), std::invalid_argument);
    EXPECT_THROW((void) R::make_constant_surface_tension_law(-1.), std::invalid_argument);
    const auto law = variable_tension();
    EXPECT_THROW((void) law.evaluate(249.), std::invalid_argument);
    EXPECT_THROW((void) law.evaluate(501.), std::invalid_argument);
    EXPECT_THROW((void) law.evaluate(nan), std::invalid_argument);
    for (const auto bad :
        {R::SurfaceTensionPoint{-0.01, 0.}, R::SurfaceTensionPoint{nan, 0.}, R::SurfaceTensionPoint{0., nan}})
        EXPECT_THROW(
            (void) R::SurfaceTensionLaw("invalid", 1, 200., 500., false, [bad](double) { return bad; }).evaluate(300.),
            std::invalid_argument);
    for (const auto bad : {R::SurfaceTensionPoint{0.01, 0.}, R::SurfaceTensionPoint{0., 1.}})
        EXPECT_THROW((void) R::SurfaceTensionLaw("false-zero", 1, 200., 500., true, [bad](double) { return bad; })
                         .evaluate(300.),
            std::invalid_argument);
    const auto species = catalog();
    const auto gas = ideal_gas(species);
    const auto unsupported = R::QbmmCapillaryEnergyBasis::FullInterfacialEnergy;
    EXPECT_THROW(R::validate_qbmm_capillary_energy_basis(unsupported), std::invalid_argument);
    EXPECT_THROW((void) R::solve_qbmm_capillary_node(
                     *gas, pure_x, law, scale, 1., temperature, liquid_pressure, {}, unsupported),
        std::invalid_argument);
    const auto schema = make_schema(species, false);
    const Stock empty{0., {}, {0., 0.}};
    EXPECT_THROW((void) R::solve_qbmm_capillary_family(
                     schema, empty.view(schema), *gas, law, temperature, liquid_pressure, {}, unsupported),
        std::invalid_argument);
}

TEST(QbmmCapillaryThermodynamicsTest, ImmutableSignatureDistinguishesEveryDeclaredLawInput)
{
    const auto eval = [](double) { return R::SurfaceTensionPoint{0., 0.}; };
    const auto signature = [&](std::string id, std::uint64_t rev, double lo, double hi, bool zero, std::string params)
    { return R::surface_tension_law_signature(R::SurfaceTensionLaw(id, rev, lo, hi, zero, eval, params)); };
    const auto expected = signature("model", 2, 275., 500., true, "a=0");
    EXPECT_EQ(expected, signature("model", 2, 275., 500., true, "a=0"));
    EXPECT_NE(expected, signature("other", 2, 275., 500., true, "a=0"));
    EXPECT_NE(expected, signature("model", 3, 275., 500., true, "a=0"));
    EXPECT_NE(expected, signature("model", 2, std::nextafter(275., 276.), 500., true, "a=0"));
    EXPECT_NE(expected, signature("model", 2, 275., std::nextafter(500., 501.), true, "a=0"));
    EXPECT_NE(expected, signature("model", 2, 275., 500., false, "a=0"));
    EXPECT_NE(expected, signature("model", 2, 275., 500., true, "a=1"));
    EXPECT_NE(R::surface_tension_law_signature(R::make_constant_surface_tension_law(sigma0)),
        R::surface_tension_law_signature(R::make_constant_surface_tension_law(std::nextafter(sigma0, 1.))));
}

constexpr double covolume = 0.045, nonideal_R = 300., nonideal_cv = 920.;

// A pressure shift in the Noble-Abel volume gives nonzero e_p while retaining
// e_p = -T*v_T-p*v_p. Heat capacities at constant volume stay positive.
R::MixtureThermodynamics covolume_gas(const std::shared_ptr<const R::SpeciesCatalog>& species, double shift)
{
    return {species, bounds, R::EOSKind::Gas, [shift](double t, double p, std::span<const double> x)
        {
            const double v = covolume + nonideal_R * t / (p + shift), rho = 1. / v;
            const double vt = nonideal_R / (p + shift), vp = -nonideal_R * t / ((p + shift) * (p + shift));
            const double e = nonideal_cv * t + shift * (v - covolume);
            return R::MixtureThermodynamicPoint{rho, e, e + p * v, nonideal_cv + shift * vt, shift * vp,
                -vt * rho * rho, -vp * rho * rho, {x[0] * p, x[1] * p}, {}};
        }};
}

std::array<double, 6> central_slopes(double mass, double shift, bool varying_temperature)
{
    const double dT = varying_temperature ? 0.004 : 0., dp = varying_temperature ? 0. : 2.;
    const auto sample = [&](double sign)
    {
        const double t = temperature + sign * dT;
        const auto n = reference_node(mass, t, liquid_pressure + sign * dp, sigma0 + (t - temperature) * sigma_slope,
            nonideal_R, nonideal_cv, covolume, shift);
        return std::array{n.radius, n.pressure, n.volume, n.area, n.energy, n.carrier};
    };
    const auto above = sample(1.), below = sample(-1.);
    std::array<double, 6> slope{};
    for (unsigned j = 0; j < slope.size(); ++j)
        slope[j] = (above[j] - below[j]) / (2. * (dT + dp));
    return slope;
}

TEST(QbmmCapillaryThermodynamicsTest, AllNodeAndExtensivePartialsAgainstIndependentRadiusSpaceDifferences)
{
    const auto species = catalog();
    const auto schema = make_schema(species, true);
    const auto law = variable_tension();
    const auto cell = stock(schema, true);
    for (double shift : {0., 1.2e5})
    {
        SCOPED_TRACE(shift);
        const auto gas = covolume_gas(species, shift);
        const auto result =
            R::solve_qbmm_capillary_family(schema, cell.view(schema), gas, law, temperature, liquid_pressure);
        ASSERT_EQ(result.active_atoms, 2u);
        EXPECT_EQ(result.d_surface_tension_dT_N_per_m_K, sigma_slope);
        for (unsigned i = 0; i < 2; ++i)
        {
            const double mass = (i == 0 ? 1. : 4.) * scale;
            const auto expected =
                reference_node(mass, temperature, liquid_pressure, sigma0, nonideal_R, nonideal_cv, covolume, shift);
            const auto& n = result.nodes[i];
            near_relative(n.radius_m, expected.radius);
            near_relative(n.absolute_pressure_pa, expected.pressure);
            near_relative(n.point.density, mass / expected.volume);
            near_relative(n.internal_energy_J, expected.energy);
            near_relative(n.carrier_enthalpy_J, expected.carrier);
        }
        for (bool varying_temperature : {false, true})
        {
            SCOPED_TRACE(varying_temperature);
            std::array<double, 4> extensive{};
            for (unsigned i = 0; i < 2; ++i)
            {
                SCOPED_TRACE(i);
                const double mass = (i == 0 ? 1. : 4.) * scale;
                const auto reference = central_slopes(mass, shift, varying_temperature);
                const auto& n = result.nodes[i];
                const auto analytical = varying_temperature
                                            ? std::array{n.dr_dT, n.dp_a_dT, n.dvolume_dT, n.darea_dT,
                                                  n.dinternal_energy_dT, n.dcarrier_enthalpy_dT}
                                            : std::array{n.dr_dp_l, n.dp_a_dp_l, n.dvolume_dp_l, n.darea_dp_l,
                                                  n.dinternal_energy_dp_l, n.dcarrier_enthalpy_dp_l};
                for (unsigned j = 0; j < reference.size(); ++j)
                {
                    SCOPED_TRACE(j);
                    near_relative(analytical[j], reference[j], 2e-7);
                }
                for (unsigned j = 0; j < extensive.size(); ++j)
                    extensive[j] += (i == 0 ? 2. : 3.) * reference[j + 2];
            }
            const auto aggregate = varying_temperature
                                       ? std::array{result.dtotal_volume_dT, result.dtotal_area_dT,
                                             result.dtotal_internal_energy_dT, result.dcarrier_enthalpy_dT}
                                       : std::array{result.dtotal_volume_dp_l, result.dtotal_area_dp_l,
                                             result.dtotal_internal_energy_dp_l, result.dcarrier_enthalpy_dp_l};
            for (unsigned j = 0; j < extensive.size(); ++j)
            {
                SCOPED_TRACE(j);
                near_relative(aggregate[j], extensive[j], 2e-7);
            }
        }
    }
}

TEST(QbmmCapillaryThermodynamicsTest, ZeroAtTminRetainsOneSidedSurfaceTensionDerivative)
{
    const auto gas = ideal_gas(catalog());
    constexpr double slope = 0.0004;
    const R::SurfaceTensionLaw law{"endpoint", 2, temperature, 490., false,
        [](double t) { return R::SurfaceTensionPoint{slope * (t - temperature), slope}; }};
    const auto node = R::solve_qbmm_capillary_node(*gas, pure_x, law, scale, 1., temperature, liquid_pressure);
    const auto ref = reference_node(scale, temperature, liquid_pressure, 0., 400., 1000.);
    near_relative(node.absolute_pressure_pa, liquid_pressure);
    near_relative(node.dp_a_dT, 2. * slope / ref.radius);
    const double step = 1e-4;
    const auto next = reference_node(scale, temperature + step, liquid_pressure, slope * step, 400., 1000.);
    near_relative(node.dr_dT, (next.radius - ref.radius) / step, 4e-6);
    near_relative(node.dvolume_dT, (next.volume - ref.volume) / step, 4e-6);
}

// With v=exp(-(p-p_f)/K), the pressure jump equals 3K at p_f for this mass.
// The equilibrium carrier pressure p-3K*exp((p-p_f)/(3K)) has a maximum there.
TEST(QbmmCapillaryThermodynamicsTest, PositiveAbsolutePressureFoldRequiresStableBranch)
{
    constexpr double pf = 4e5, K = 5e4, carrier_fold = pf - 3. * K;
    const double mass = sphere_volume(2. * sigma0 / (3. * K));
    const auto law = R::make_constant_surface_tension_law(sigma0);
    const R::MixtureThermodynamics gas{catalog(), {250., 500., 2e5, 5.5e5}, R::EOSKind::Gas,
        [](double t, double p, std::span<const double> x)
        {
            const double v = std::exp(-(p - pf) / K), rho = 1. / v;
            const double e = 2000. * t - (p + K) * v;
            return R::MixtureThermodynamicPoint{
                rho, e, e + p * v, 2000., p * v / K, 0., rho / K, {p * x[0], p * x[1]}, {}};
        }};
    const auto branch = [](double lo, double hi, double seed)
    { return R::QbmmCapillaryBranchOptions{R::CaloricPressureInterval{lo, hi}, seed}; };
    const auto solve = [&](double pl, R::QbmmCapillaryBranchOptions options)
    { return R::solve_qbmm_capillary_node(gas, pure_x, law, mass, 1., temperature, pl, options); };
    constexpr double stable = 3.5e5;
    const double exponential = std::exp((stable - pf) / (3. * K));
    const double pl = stable - 3. * K * exponential;
    ASSERT_LT(pl, carrier_fold);
    const auto node = solve(pl, branch(3e5, 3.95e5, 3.1e5));
    near_relative(node.absolute_pressure_pa, stable);
    near_relative(node.stability_margin, 1. - exponential);
    near_relative(node.dp_a_dp_l, 1. / (1. - exponential));
    EXPECT_THROW((void) solve(pl, {}), std::domain_error);

    // The approach from the stable side has a small positive margin and a large pressure susceptibility.
    const double near_fold = pf - 150.;
    const double exponent = (near_fold - pf) / (3. * K);
    const double margin = -std::expm1(exponent);
    const auto near_node = solve(near_fold - 3. * K * std::exp(exponent), branch(pf - 300., pf - 10., pf - 250.));
    near_relative(near_node.absolute_pressure_pa, near_fold, 1e-9);
    EXPECT_GT(near_node.stability_margin, 1e-12);
    near_relative(near_node.dp_a_dp_l, 1. / margin, 3e-6);
    EXPECT_THROW((void) solve(pl, branch(4.1e5, 5e5, 4.5e5)), std::domain_error);
    EXPECT_THROW((void) solve(carrier_fold + 10., branch(3e5, 3.999e5, 3.8e5)), std::domain_error);
    EXPECT_THROW((void) solve(carrier_fold, branch(pf, 4.5e5, 4.2e5)), std::domain_error);
}

TEST(QbmmCapillaryThermodynamicsTest, RejectsNonpositiveCompressibilityAndTensileCarrierPressure)
{
    const auto species = catalog();
    const R::MixtureThermodynamics bad{species, bounds, R::EOSKind::Gas,
        [](double t, double p, std::span<const double> x)
        { return R::MixtureThermodynamicPoint{1., t, t + p, 1., 0., 0., -1e-8, {p * x[0], p * x[1]}, {}}; }};
    const auto law = R::make_constant_surface_tension_law(sigma0);
    EXPECT_THROW((void) R::solve_qbmm_capillary_node(bad, pure_x, law, scale, 1., temperature, liquid_pressure),
        std::invalid_argument);

    // For an isothermal ideal bubble p_l=C/r^3-2*sigma/r has its Blake minimum at r_c.
    const auto ideal = ideal_gas(species);
    const double C = 3. * scale * 400. * temperature / (4. * pi);
    const double rc = std::sqrt(3. * C / (2. * sigma0));
    const auto carrier = [&](double r) { return C / (r * r * r) - 2. * sigma0 / r; };
    near_relative(carrier(rc), -4. * sigma0 / (3. * rc));
    EXPECT_GT(carrier(0.99 * rc), carrier(rc));
    EXPECT_GT(carrier(1.01 * rc), carrier(rc));
    EXPECT_GT(C / (rc * rc * rc), 0.);
    for (double pl : {0., carrier(rc)})
        EXPECT_THROW((void) R::solve_qbmm_capillary_node(*ideal, pure_x, law, scale, 1., temperature, pl),
            std::invalid_argument);
}

TEST(QbmmCapillaryThermodynamicsTest, AbsenceAndInvalidInventoriesNeverSampleProviders)
{
    const auto species = catalog();
    const auto schema = make_schema(species, true);
    unsigned eos_calls = 0, law_calls = 0;
    const R::MixtureThermodynamics gas{species, bounds, R::EOSKind::Gas,
        [&](double, double, std::span<const double>) -> R::MixtureThermodynamicPoint
        {
            ++eos_calls;
            throw std::logic_error("unexpected EOS evaluation");
        }};
    const R::SurfaceTensionLaw law{"traced", 1, 250., 500., false, [&](double) -> R::SurfaceTensionPoint
        {
            ++law_calls;
            throw std::logic_error("unexpected tension evaluation");
        }};
    const Stock empty{0., {}, {0., 0.}};
    const auto solve = [&](R::QbmmCellView view)
    { return R::solve_qbmm_capillary_family(schema, view, gas, law, temperature, liquid_pressure); };
    const auto state = solve(empty.view(schema));
    EXPECT_EQ(state.active_atoms, 0u);
    for (double value : {state.total_mass_kg, state.total_count, state.total_volume_m3, state.total_area_m2,
             state.total_internal_energy_J, state.carrier_enthalpy_J, state.dtotal_volume_dp_l, state.dtotal_volume_dT,
             state.dtotal_area_dp_l, state.dtotal_area_dT, state.dtotal_internal_energy_dp_l,
             state.dtotal_internal_energy_dT, state.dcarrier_enthalpy_dp_l, state.dcarrier_enthalpy_dT})
        EXPECT_EQ(value, 0.);
    const auto geom = R::qbmm_geometry(state, 1.);
    EXPECT_FALSE(geom.surface_tension_N_per_m);
    EXPECT_FALSE(geom.d32);
    EXPECT_FALSE(geom.min_diameter);
    EXPECT_FALSE(geom.max_diameter);
    EXPECT_EQ(geom.active_atoms, 0u);
    for (const auto& array :
        {geom.radius_m, geom.diameter_m, geom.absolute_pressure_pa, geom.laplace_pressure_pa, geom.density_kg_per_m3})
        EXPECT_EQ(array, (std::array<double, 2>{}));
    auto invalid = stock(schema, false);
    invalid.shape.H2 = 1.;
    EXPECT_THROW((void) solve(invalid.view(schema)), std::invalid_argument);
    auto foreign = empty.view(schema);
    ++foreign.schema_fingerprint;
    EXPECT_THROW((void) solve(foreign), std::invalid_argument);
    auto wrong_catalog = empty.view(schema);
    ++wrong_catalog.catalog_fingerprint;
    EXPECT_THROW((void) solve(wrong_catalog), std::invalid_argument);
    EXPECT_EQ(eos_calls, 0u);
    EXPECT_EQ(law_calls, 0u);
}

TEST(QbmmCapillaryThermodynamicsTest, ZeroTensionMatchesCommonPressureEosAndLegacyGeometryAtBothRanks)
{
    const auto species = catalog();
    const auto gas = ideal_gas(species);
    const auto law = R::make_constant_surface_tension_law(0.);
    const auto schema = make_schema(species, true);
    for (bool two : {false, true})
    {
        SCOPED_TRACE(two);
        const auto material = stock(schema, two);
        const auto view = material.view(schema);
        const double mole_sum = material.moles[0] + material.moles[1];
        const std::array x{material.moles[0] / mole_sum, material.moles[1] / mole_sum};
        const auto point = gas->evaluate(temperature, liquid_pressure, x);
        const auto result = R::solve_qbmm_capillary_family(schema, view, *gas, law, temperature, liquid_pressure);
        ASSERT_EQ(result.active_atoms, two ? 2u : 1u);
        const double mass = material.moles[0] * 0.020 + material.moles[1] * 0.040;
        near_relative(result.total_volume_m3, mass / point.density, 1e-12);
        near_relative(result.total_internal_energy_J, mass * point.internal_energy, 1e-12);
        near_relative(result.carrier_enthalpy_J, mass * point.enthalpy, 1e-12);
        near_relative(result.dtotal_internal_energy_dT, mass * point.internal_energy_temperature, 1e-12);
        EXPECT_EQ(result.dtotal_internal_energy_dp_l, 0.);
        near_relative(result.dtotal_volume_dT, result.total_volume_m3 / temperature, 1e-12);
        near_relative(result.dtotal_volume_dp_l, -result.total_volume_m3 / liquid_pressure, 1e-12);

        const double bulk_volume = 0.125;
        const auto previous = R::qbmm_geometry(schema, view, bulk_volume, 1. / point.density);
        const auto current = R::qbmm_geometry(result, bulk_volume);
        ASSERT_EQ(current.active_atoms, previous.active_atoms);
        EXPECT_EQ(current.surface_tension_N_per_m, 0.);
        near_relative(current.number_density, previous.number_density, 1e-12);
        near_relative(current.mass_kg, previous.mass_kg, 1e-12);
        near_relative(current.area_density, previous.area_density, 1e-12);
        ASSERT_TRUE(current.d32);
        ASSERT_TRUE(current.min_diameter);
        ASSERT_TRUE(current.max_diameter);
        near_relative(*current.d32, *previous.d32, 1e-12);
        near_relative(*current.min_diameter, *previous.min_diameter, 1e-12);
        near_relative(*current.max_diameter, *previous.max_diameter, 1e-12);
        for (unsigned i = 0; i < previous.diameter_moment_density.size(); ++i)
            near_relative(current.diameter_moment_density[i], previous.diameter_moment_density[i], 1e-12);
        for (unsigned i = 0; i < previous.active_atoms; ++i)
        {
            const auto& node = result.nodes[i];
            EXPECT_EQ(node.absolute_pressure_pa, liquid_pressure);
            EXPECT_EQ(node.laplace_pressure_pa, 0.);
            EXPECT_EQ(node.dp_a_dp_l, 1.);
            EXPECT_EQ(node.dp_a_dT, 0.);
            near_relative(node.point.density, point.density, 1e-12);
            near_relative(node.point.internal_energy, point.internal_energy, 1e-12);
            near_relative(node.point.enthalpy, point.enthalpy, 1e-12);
            near_relative(current.mass_kg_per_bubble[i], previous.mass_kg_per_bubble[i], 1e-12);
            near_relative(current.radius_m[i], previous.radius_m[i], 1e-12);
            near_relative(current.diameter_m[i], previous.diameter_m[i], 1e-12);
        }
    }
}

TEST(QbmmCapillaryThermodynamicsTest, MechanicalCarrierWorkAlongIntegratedIdealGasPath)
{
    const auto species = catalog();
    const auto schema = make_schema(species, false);
    const auto cell = stock(schema, false);
    const auto gas = ideal_gas(species);
    const auto law = R::make_constant_surface_tension_law(sigma0);
    constexpr double m = 2. * scale, cv = 1000., gas_constant = 400., exponent = gas_constant / cv;
    const auto initial = reference_node(m, temperature, liquid_pressure, sigma0, gas_constant, cv);
    const double lap0 = 2. * sigma0 / initial.radius;
    // Integrate m*cv*dT=-p_l*dV in s=V/V0 with p_l=mRT/V-lap0*s^(-1/3).
    // The integrating factor s^(R/cv) gives a closed-form trajectory and its tangent.
    const double coefficient = lap0 * initial.volume / (m * cv * (exponent + 2. / 3.));
    for (double s : {0.82, 1., 1.18})
    {
        SCOPED_TRACE(s);
        const double t = (temperature - coefficient) * std::pow(s, -exponent) + coefficient * std::pow(s, 2. / 3.);
        const double dt_ds = -exponent * (temperature - coefficient) * std::pow(s, -exponent - 1.) +
                             2. / 3. * coefficient * std::pow(s, -1. / 3.);
        const double p = m * gas_constant * t / (initial.volume * s) - lap0 * std::pow(s, -1. / 3.);
        const double dp_ds =
            m * gas_constant / initial.volume * (dt_ds / s - t / (s * s)) + lap0 / 3. * std::pow(s, -4. / 3.);
        const auto result = R::solve_qbmm_capillary_family(schema, cell.view(schema), *gas, law, t, p);
        const double dt_dp = (result.total_volume_m3 - result.dcarrier_enthalpy_dp_l) / result.dcarrier_enthalpy_dT;
        const double dv_dp = result.dtotal_volume_dp_l + result.dtotal_volume_dT * dt_dp;
        near_relative(result.total_volume_m3, cell.count * s * initial.volume);
        near_relative(dt_dp, dt_ds / dp_ds);
        near_relative(dv_dp, cell.count * initial.volume / dp_ds);
        near_relative(result.dtotal_internal_energy_dp_l + result.dtotal_internal_energy_dT * dt_dp, -p * dv_dp);
    }
}
} // namespace
