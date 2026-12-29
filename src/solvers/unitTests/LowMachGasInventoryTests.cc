/** @file LowMachGasInventoryTests.cc
 * @brief Direct EOS comparisons for the frozen-pressure inventory predictor.
 */
#include "solvers/details/LowMachGasResponse.hh"
#include <array>
#include <chrono>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <numbers>

namespace SimpleFluid::Reacting::vented_detail
{
namespace
{
struct GasRole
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
    static constexpr double temperature = 300., pressure = 1.e5, sigma = .06, molar_mass = .025;
    static constexpr double constant = 8., pv = constant * temperature / molar_mass;
    static constexpr EqmomCapillaryDomainPolicy domain{false, true};

    static double mass(double diameter)
    {
        return (pressure + 4. * sigma / diameter) * (std::numbers::pi / 6.) * diameter * diameter * diameter / pv;
    }
    const std::shared_ptr<const SpeciesCatalog> catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{1, "gas", molar_mass, {{"X", 1.}}, {SpeciesPhase::Dispersed}}});
    const std::shared_ptr<const MixtureThermodynamics> gas = make_ideal_gas_mixture(
        catalog, {{20., temperature, 6000.}}, {200., 500., 500., 1.e6}, EnergyConvention::SensibleEnergy, constant);
    const SurfaceTensionLaw law = make_constant_surface_tension_law(sigma);
    const double small = mass(2.e-6), medium = mass(10.e-6), large = mass(64.e-6);
    const double a = 1.5 * small, b = 2. * medium - a, scale = (large - b) / 2.;
    const EqmomPopulationSchema schema{catalog, catalog->fingerprint(), "bubbles", GasRole{}, scale, {{1, 1.}},
        {{.5 * small, a, EqmomKernelKind::Beta, 1, 4}, {a, b, EqmomKernelKind::Beta, 1, 4},
            {b, std::numeric_limits<double>::infinity(), EqmomKernelKind::ShiftedGamma, 2, 4}},
        EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum};
    // Unit midpoint atoms on both bounded segments. On the tail use
    // two equally weighted atoms at local coordinates 1.5 and 2.5.
    const EqmomExpandedMoments moments{{65536., 32768., 16384., 512., 256., 128., 2., 4., 8.5, 19., 44.125}};
    const EqmomQuadratureRule rule = build_eqmom_quadrature(schema, moments, invert_eqmom_moments(schema, moments));
    const std::array<double, 1> moles{(65536. * small + 512. * medium + 2. * large) / molar_mass};

    EqmomCapillaryFamilyState solve(double p) const
    {
        return solve_eqmom_capillary_family(
            schema, 66050., moles, moments, rule, *gas, law, temperature, p, {}, domain);
    }
};

TEST(LowMachGasInventory, FrozenCapillarySamplesTrackPressureAndSpecificVolumeIntegrals)
{
    const Population p;
    const auto state = p.solve(p.pressure);
    const auto inventory = GasInventory::capture(p.schema, state, *p.gas, p.pressure, p.temperature, {}, p.domain);
    ASSERT_EQ(inventory.segments.size(), 3u);
    ASSERT_EQ(inventory.segments[2].nodes.size(), 2u);
    EXPECT_NEAR(state.segment_points(0)[0].node.diameter_m / 2.e-6, 1., 1.e-11);
    EXPECT_NEAR(state.segment_points(1)[0].node.diameter_m / 10.e-6, 1., 1.e-11);
    EXPECT_GT(state.segment_points(2)[0].node.diameter_m, 50.e-6);
    const auto zero = inventory.evaluate(0.);
    ASSERT_TRUE(zero.valid);
    EXPECT_EQ(zero.compression, 0.);
    EXPECT_NEAR(zero.tangent / -state.dtotal_volume_dp_l, 1., 8. * std::numeric_limits<double>::epsilon());
    std::array<GasResponse, 1> cell;
    cell.front().inventory = inventory;
    cell.front().isothermal = zero.tangent;
    const double fixed = zero.tangent * 1.125;
    EXPECT_EQ(gas_response(cell, fixed, 0.).tangent, fixed);
    EXPECT_EQ(gas_response(cell, fixed, 0.).change, 0.);
    double previous = -std::numeric_limits<double>::infinity();
    for (double dp : {-90000., -20000., -1000., -200., 200., 1000., 20000., 500000.})
    {
        SCOPED_TRACE(dp);
        const auto trial = p.solve(p.pressure + dp);
        const auto predicted = inventory.evaluate(dp);
        ASSERT_TRUE(predicted.valid);
        EXPECT_GT(predicted.compression, previous);
        previous = predicted.compression;
        const double change = state.total_volume_m3 - trial.total_volume_m3;
        EXPECT_NEAR(predicted.compression / change, 1., 2.e-10);
        EXPECT_NEAR(predicted.tangent / -trial.dtotal_volume_dp_l, 1., 2.e-11);
        const auto combined = gas_response(cell, fixed, dp);
        EXPECT_NEAR(combined.change / (change + (fixed - zero.tangent) * dp), 1., 2.e-10);
        for (std::size_t r = 0; r < 3; ++r)
        {
            const auto specific = inventory.specific(r, dp);
            ASSERT_TRUE(specific.valid);
            const auto& segment = trial.segments[r];
            EXPECT_NEAR(specific.volume * segment.total_mass_kg / segment.total_volume_m3, 1., 2.e-11);
            EXPECT_NEAR(specific.derivative * segment.total_mass_kg / segment.dtotal_volume_dp_l, 1., 2.e-11);
            const double h = (p.pressure + dp) * 1.e-5;
            const double derivative = (inventory.integral(r, dp + h) - inventory.integral(r, dp - h)) / (2. * h);
            EXPECT_NEAR(derivative / specific.volume, 1., 2.e-9);
        }
    }
    EXPECT_FALSE(inventory.evaluate(-p.pressure).valid);
    EXPECT_FALSE(inventory.evaluate(900000.).valid);
    EXPECT_FALSE(inventory.evaluate(std::numeric_limits<double>::infinity()).valid);
    // Timing covers the production local function only, outside the direct EOS oracle.
    const auto start = std::chrono::steady_clock::now();
    double total = 0.;
    constexpr int calls = 4096;
    for (int i = 0; i < calls; ++i)
        total += inventory.evaluate(double(i)).compression;
    const auto elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    EXPECT_GT(total, 0.);
    RecordProperty("inventory_us_per_cell", std::to_string(elapsed / calls));
}

TEST(LowMachGasInventory, AffineDensityCallbackIsFrozenWithoutInnerProviderCalls)
{
    const Population p;
    int samples = 0;
    const MixtureThermodynamics gas(p.catalog, p.gas->bounds(), EOSKind::Gas,
        [&](double temperature, double q, std::span<const double>)
        {
            ++samples;
            constexpr double shift = 50000., r = 320., cv = 800.;
            const double v = r * temperature / (q + shift);
            const double energy = cv * temperature + shift * v;
            return MixtureThermodynamicPoint{1. / v, energy, energy + q * v, cv + shift * v / temperature,
                -shift * v / (q + shift), -1. / (v * temperature), 1. / (r * temperature), {q}};
        });
    const auto solve = [&](double dp)
    {
        return solve_eqmom_capillary_family(
            p.schema, 66050., p.moles, p.moments, p.rule, gas, p.law, p.temperature, p.pressure + dp, {}, p.domain);
    };
    const auto state = solve(0.);
    const auto inventory = GasInventory::capture(p.schema, state, gas, p.pressure, p.temperature, {}, p.domain);
    for (double dp : {-35000., 70000.})
    {
        const auto trial = solve(dp);
        const int before = samples;
        const auto response = inventory.evaluate(dp);
        ASSERT_TRUE(response.valid);
        EXPECT_NEAR(response.compression / (state.total_volume_m3 - trial.total_volume_m3), 1., 2.e-11);
        EXPECT_NEAR(response.tangent / -trial.dtotal_volume_dp_l, 1., 2.e-11);
        EXPECT_TRUE(inventory.specific(1, dp).valid);
        EXPECT_TRUE(std::isfinite(inventory.integral(1, dp)));
        EXPECT_EQ(samples, before);
    }
}

TEST(LowMachGasInventory, EmptyReceivingSegmentUsesBirthMassWithoutAddingInventory)
{
    const Population p;
    auto state = p.solve(p.pressure);
    const auto prior = GasInventory::capture(p.schema, state, *p.gas, p.pressure, p.temperature, {}, p.domain);
    EqmomCapillaryFamilyState empty;
    empty.surface_tension_N_per_m = std::numeric_limits<double>::quiet_NaN();
    auto vanished =
        GasInventory::capture(p.schema, empty, *p.gas, p.pressure + 1000., p.temperature + 1., {}, p.domain);
    ASSERT_FALSE(vanished.specific(0, 0., p.small).valid);
    vanished.inherit_empty_temperature(prior);
    EXPECT_NEAR(vanished.specific(0, 0., p.small).volume / prior.specific(0, 1000.).volume, 1., 2.e-11);
    EXPECT_EQ(vanished.evaluate(1000.).compression, 0.);
    state.segments[0] = {};
    const auto inventory = GasInventory::capture(p.schema, state, *p.gas, p.pressure, p.temperature, {}, p.domain);
    for (double dp : {-20000., 0., 30000.})
    {
        const auto trial = p.solve(p.pressure + dp);
        const auto specific = inventory.specific(0, dp, p.small);
        ASSERT_TRUE(specific.valid);
        const auto& birth = trial.segments[0];
        EXPECT_NEAR(specific.volume * birth.total_mass_kg / birth.total_volume_m3, 1., 2.e-11);
        EXPECT_LT(specific.volume, inventory.specific(2, dp).volume);
        const auto response = inventory.evaluate(dp);
        const double other_tangent = -trial.segments[1].dtotal_volume_dp_l - trial.segments[2].dtotal_volume_dp_l;
        EXPECT_NEAR(response.tangent / other_tangent, 1., 2.e-11);
    }
}
} // namespace
} // namespace SimpleFluid::Reacting::vented_detail
