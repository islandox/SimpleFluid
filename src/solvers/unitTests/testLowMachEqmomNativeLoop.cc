/** @file testLowMachEqmomNativeLoop.cc
 * @brief Public standalone and analytical oracles for native Low-Mach sectional EQMOM.
 */
#include "MoM/EqmomJoinTransfers.hh"
#include "MoM/EqmomThermalReplay.hh"
#include "MoM/details/EqmomThermalClosures.hh"
#include "MoM/details/QbmmCapillaryGasSamples.hh"
#include "equations/EqmomBubbleInteractions.hh"
#include "solvers/LowMachEqmom.hh"
#include "solvers/ReactingMixtureCoupler.hh"
#include "solvers/details/LowMachEqmomNativeSources.hh"
#include "solvers/details/LowMachEqmomNativeThermal.hh"
#include "solvers/details/LowMachSourceStage.hh"
#include "solvers/details/LowMachVentedSurface.hh"
#include "solvers/unitTests/CoupledRestartTestSupport.hh"
#include "solvers/unitTests/EqmomNativeBeta1Fixtures.hh"
#include "solvers/unitTests/LowMachEqmomNativeFixtures.hh"
#include "utils/details/FloatingPointMode.hh"
#include "utils/testing_environment.hh"

#include <Teuchos_CommHelpers.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <ostream>
#include <string>
#include <variant>
#include <vector>

#if defined(__SSE__)
#include <xmmintrin.h>
#endif

namespace SimpleFluid::Reacting
{
namespace
{
const auto environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);
using namespace native_eqmom_test;

void relative(double actual, double expected, double scale = 0., double tolerance = 6e-9)
{
    EXPECT_NEAR(actual, expected, tolerance * std::max(std::abs(expected), std::abs(scale)));
}

void vector_near(Vector actual, Vector expected, double scale, double tolerance = 6e-9)
{
    for (std::size_t j = 0; j < 3; ++j)
        relative(actual.component(j), expected.component(j), scale, tolerance);
}

void check_moments(const EqmomPopulationSchema& family, const EqmomExpandedMoments& actual,
    const EqmomExpandedMoments& expected, double tolerance = 6e-9)
{
    ASSERT_EQ(actual.moments.size(), expected.moments.size());
    for (std::size_t s = 0; s < family.segments().size(); ++s)
    {
        const auto a = actual.segment(family, s);
        const auto e = expected.segment(family, s);
        for (std::size_t k = 0; k < e.size(); ++k)
        {
            SCOPED_TRACE(testing::Message() << "segment " << s << " order " << k);
            relative(a[k], e[k], e[0], tolerance);
        }
    }
}

std::vector<double> owned_volumes(const Flow::Mesh& mesh)
{
    std::vector<double> volumes;
    for (std::size_t c = 0; c < mesh.num_owned_cells(); ++c)
        volumes.push_back(mesh.cell_volume(static_cast<LO>(c)));
    return volumes;
}

class LowMachEqmomNativeLoop : public testing::Test
{
    void SetUp() override
    {
        if (const auto* expected = std::getenv("SIMPLEFLUID_NATIVE_EQMOM_RANKS"))
            ASSERT_EQ(ranks(), std::stoi(expected));
        RecordProperty("actual_mpi_ranks", ranks());
    }
};

void sample_restage_gas(
    vented_detail::GasResponse& gas, eqmom_native_detail::SourceReceipt& receipt, double sampled, bool forming)
{
    // Use the actual sectional sampling path. The caloric anchor and the
    // first segment's film history must not supply the birth pressure.
    const SpeciesCatalog catalog(
        {{dissolved_species, "vapor", 1., {{"V", 1.}}, {SpeciesPhase::Dissolved, SpeciesPhase::Dispersed}}});
    vented_detail::GasInventory anchor;
    anchor.pressure = sampled + 1.;
    anchor.segments.resize(2);
    anchor.segments[1] = {1., 1., {{1., anchor.pressure, 0.}}};
    receipt.segment_transfers.resize(2);
    receipt.segment_transfers[1].birth_kg = forming ? .125 : 0.;
    gas.sample_segments(std::move(anchor), receipt.segment_transfers, sampled, 0., &receipt, catalog, true);
}

TEST_F(LowMachEqmomNativeLoop, RefinedBirthRestageStaysOnTheFormingSideOfShutoff)
{
    const auto mesh = grid({0., 1.});
    constexpr double sampled = 146261.99668179356, projected = 146502.07238137315;
    constexpr double datum = 101325., shutoff = 146450.;
    // A second corrector refined the active source. At the new height the
    // cold partition would switch off for the full projected pressure.
    constexpr double cap_increment = .117;
    ASSERT_GT(projected + cap_increment, shutoff);
    const auto nc = mesh->num_owned_cells();
    Flow::State guess;
    guess.thermodynamic_pressure = datum;
    guess.cells.resize(nc);
    eqmom_native_detail::SourceBatch sources{};
    sources.cells.resize(nc);
    vented_detail::CoupledStep step;
    step.response.resize(nc * 3);
    for (size_t c = 0; c < nc; ++c)
    {
        auto& cell = guess.cells[c];
        cell.mechanical_pressure = projected - datum;
        cell.phases.resize(3);
        sources.cells[c].resize(3);
        for (size_t a = 1; a < 3; ++a)
        {
            auto& receipt = sources.cells[c][a].emplace();
            receipt.reused_substep_schedule = true;
            receipt.refinements = 8;
            sample_restage_gas(step.response[c * 3 + a], receipt, sampled, true);
        }
    }
    step.damp_restage_pressure(guess, sources);
    int active = 0;
    for (const auto& cell : guess.cells)
    {
        // Two forming families still warrant just one correction.
        constexpr double expected = (sampled + projected) / 2.;
        EXPECT_EQ(datum + cell.mechanical_pressure, expected);
        for (const auto& phase : cell.phases)
            EXPECT_EQ(phase.absolute_pressure, expected);
        active += cell.phases[0].absolute_pressure + cap_increment < shutoff;
    }
    EXPECT_EQ(sum(*mesh, active), 1);
}

TEST_F(LowMachEqmomNativeLoop, RefinedBirthRestageLeavesOtherPressureGuessesIntact)
{
    const auto mesh = grid({0., 1., 2., 3., 4.});
    Flow::State guess;
    guess.thermodynamic_pressure = 100.;
    eqmom_native_detail::SourceBatch sources{};
    vented_detail::CoupledStep step;
    for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
    {
        const auto z = mesh->cell_centroid(static_cast<LO>(c)).z;
        auto& cell = guess.cells.emplace_back();
        cell.mechanical_pressure = 20.;
        cell.phases.resize(2);
        for (auto& phase : cell.phases)
            phase.absolute_pressure = 120.;
        auto& receipt = sources.cells.emplace_back(2)[1].emplace();
        receipt.reused_substep_schedule = z >= 1.;
        receipt.refinements = z >= 1. && z < 2. ? 0 : 1;
        step.response.emplace_back();
        auto& gas = step.response.emplace_back();
        sample_restage_gas(gas, receipt, z >= 3. ? 130. : 110., z < 2. || z >= 3.);
    }
    // Fresh partition, unchanged partition, inactive, and falling pressure.
    step.damp_restage_pressure(guess, sources);
    for (const auto& cell : guess.cells)
    {
        EXPECT_EQ(cell.mechanical_pressure, 20.);
        for (const auto& phase : cell.phases)
            EXPECT_EQ(phase.absolute_pressure, 120.);
    }
}

TEST_F(LowMachEqmomNativeLoop, RisingPressureBoundsDecayOnAFormingPlateau)
{
    // With unit specific volume and unit compression, the resolved secant
    // drops from 16 to 5. A second projection must keep at least half
    // the approaching slope even though 5 exceeds the geometric mean 4.
    vented_detail::CoupledStep::GasResponse response;
    EXPECT_EQ(response.update(100., 32., 64., 64., 1., true), 0.);
    EXPECT_EQ(response.update(101., 16., 48., 48., 1., true), 16.);
    auto falling = response;
    EXPECT_EQ(response.update(102., 11., 43., 43., 1., true), 8.);
    EXPECT_EQ(falling.update(100., 21., 53., 53., 1., true), 5.);
}

TEST_F(LowMachEqmomNativeLoop, FallingPressureRetainsShutoffResponseWithContinuingFilm)
{
    using vented_detail::CoupledStep;
    struct Sample
    {
        double pressure, source_mass, specific_volume, fixed_compliance;
        bool forming;
    };
    constexpr std::array samples{
        Sample{133285.57892862189, 1.0750695376028615e-10, 2.9266780025144508, 1.2867237590921756e-15, true},
        Sample{133300.34140068589, 4.6881095982469765e-11, 3.7887873402239594, 1.0425089204457733e-15, false},
        Sample{133299.39879484894, 4.6881290129335194e-11, 3.7888025597593598, 1.0425182127281608e-15, false}};
    const auto update = [](CoupledStep::GasResponse& response, const Sample& sample)
    {
        constexpr double gas_mass = 0x1p-30;
        return response.update(sample.pressure, sample.source_mass, gas_mass, sample.specific_volume * gas_mass,
            sample.fixed_compliance, sample.forming);
    };
    constexpr double shutoff_slope = 1.2019149880362948e-11;
    constexpr double film_slope = 7.8037299565235114e-16;
    const auto& shutoff = samples[1];
    const auto& falling = samples[2];
    const double pressure_drop = shutoff.pressure - falling.pressure;
    const double compression = falling.fixed_compliance * pressure_drop;
    ASSERT_GT(falling.source_mass * falling.specific_volume, compression);
    ASSERT_LT(film_slope * pressure_drop, compression);

    CoupledStep::GasResponse response;
    EXPECT_EQ(update(response, samples[0]), 0.);
    EXPECT_EQ(update(response, shutoff), 0.);
    relative(response.hinge.c_on, shutoff_slope, 0., 1e-12);
    auto response_at_shutoff = response;
    relative(update(response, falling), film_slope, 0., 1e-12);
    const auto check_return = [&](const auto& fit, double off_slope)
    {
        // Both observed branches remain available. The returning pressure
        // crosses the threshold and integrates each slope over its own interval.
        const double dp = samples[0].pressure - falling.pressure;
        ASSERT_GT(fit.switch_delta, dp);
        ASSERT_LT(fit.switch_delta, 0.);
        relative(fit.c_on, shutoff_slope, 0., 1e-12);
        relative(fit.c_off, off_slope, 0., 1e-12);
        const double change = off_slope * fit.switch_delta + shutoff_slope * (dp - fit.switch_delta);
        relative(fit.change(dp), change, 0., 1e-12);
    };
    check_return(response.hinge, film_slope);

    // The same film samples without a preceding shutoff establish only a film secant.
    CoupledStep::GasResponse film_only;
    EXPECT_EQ(update(film_only, shutoff), 0.);
    relative(update(film_only, falling), film_slope, 0., 1e-12);

    // Rising pressure or a film response exceeding compression changes
    // only the inactive slope. Neither condition discards the birth samples.
    const double reverse_slope = film_slope * shutoff.specific_volume / falling.specific_volume;
    relative(update(response, shutoff), reverse_slope, 0., 1e-12);
    relative(response.hinge.c_on, shutoff_slope, 0., 1e-12);
    auto larger_change = falling;
    larger_change.source_mass = shutoff.source_mass + 1e-13;
    const double larger_film_slope =
        larger_change.specific_volume * (larger_change.source_mass - shutoff.source_mass) / pressure_drop;
    ASSERT_GT(larger_film_slope * pressure_drop, compression);
    ASSERT_LT(larger_film_slope, shutoff_slope / 2.);
    relative(update(response_at_shutoff, larger_change), larger_film_slope, 0., 1e-12);
    check_return(response_at_shutoff.hinge, larger_film_slope);
}

TEST_F(LowMachEqmomNativeLoop, BlendedBetaHasItsOwnGlobalReportSlot)
{
    // The two Beta means have lower shapes 1.75 and 24. The endpoint
    // ramp is active even though both populations have substantial count.
    EqmomExpandedMoments raw{std::vector<double>(5)};
    double a = .75, b = .25;
    for (std::size_t k = 0; k < raw.moments.size(); ++k)
    {
        raw.moments[k] = a + b;
        a *= (1.75 + k) / (32. + k);
        b *= (24. + k) / (32. + k);
    }
    // On this support X^3 is the physical mass in kg.
    auto segment = beta(0., 1.);
    segment.coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
    const double kg = raw.moments[3];
    Problem p(grid({0., 1.}), [kg](Vector) { return Seed{{{1., kg}}, {}, {}, .5, .25}; }, Scheme::NativeImplicit, false,
        false, {segment});
    for (auto& stock : p.standalone_initial.cells)
        stock.shape = eqmom_pack_moments(*p.family, stock.number, stock.species_moles, raw);
    const auto report = report_eqmom_state(*p.mesh, p.standalone_initial);
    ASSERT_EQ(report.segments.size(), 1u);
    const std::array<unsigned long long, 8> expected{0, 0, 0, 0, 0, 0, 0, 1};
    EXPECT_EQ(report.segments.front().status_counts, expected);
    for (const auto& cell : report.owned_cells)
        EXPECT_EQ(cell.segments.front().status, EqmomInversionStatus::BlendedKernels);
    EXPECT_EQ(report.number, 1.);
    EXPECT_EQ(report.mass_kg, kg);
    relative(report.moment_mass_kg, kg, 0., 1e-14);
}

TEST_F(LowMachEqmomNativeLoop, SectionalLaplaceStateFeedsDiscreteSourceTransportGateAndReport)
{
    // Replace the ordinary gas with a distinct discrete population of the same vapor.
    // Only the sectional family has surface tension. Its shifted ideal gas has
    // v=T/(p_b+shift) and e=e_ref+cv*(T-T_ref)+shift*v, so both V and U resolve p_b.
    constexpr auto discrete = carrier_phase;
    constexpr double shift = 2., count = .5, mass = .5, liquid_volume = .75 / liquid_density;
    const auto sectional_volume = [](double t, double p) { return count * sphere_volume(mass, t, p + shift, tension); };
    const double section = sectional_volume(initial_temperature, initial_pressure);
    const double discrete_volume = 1. - liquid_volume - section;
    const double discrete_moles = discrete_volume * initial_pressure / initial_temperature;
    const double gas_fraction = discrete_volume + section;
    const double flat_fraction = discrete_volume + count * mass * initial_temperature / (initial_pressure + shift);
    const double width = (flat_fraction - gas_fraction) / 4.;
    ASSERT_GT(width, 0.);
    enum class Case
    {
        Implicit,
        FlatGate,
        DiscreteKinetic
    };
    for (const auto mode : {Case::Implicit, Case::FlatGate, Case::DiscreteKinetic})
    {
        SCOPED_TRACE(static_cast<int>(mode));
        const bool flat_gate = mode == Case::FlatGate;
        const bool discrete_kinetic = mode == Case::DiscreteKinetic;
        Problem p(
            grid({0., 1.}), [](Vector) { return Seed{{{count, mass}}, {}, {}, .5, .25}; }, Scheme::NativeImplicit,
            false, true);
        EXPECT_EQ(sum(*p.mesh, int(p.mesh->num_owned_cells() == 0)), ranks() - 1);
        auto gas_bounds = bounds;
        if (discrete_kinetic)
        {
            // The sectional EOS accepts bubble pressures only. A direct evaluation at 8 Pa must fail.
            gas_bounds.minimum_pressure = 8.25;
            p.options.minimum_pressure = 7.9;
        }
        const auto sectional_gas = std::make_shared<const MixtureThermodynamics>(p.catalog, gas_bounds, EOSKind::Gas,
            [](double t, double pressure, std::span<const double> x)
            {
                const double q = pressure + shift, v = t / q;
                const double e = reference_energy + heat_capacity * (t - initial_temperature) + shift * v;
                return MixtureThermodynamicPoint{1. / v, e, e + pressure * v, heat_capacity + shift / q, -shift * v / q,
                    -q / (t * t), 1. / t, {pressure * x[0], pressure * x[1], pressure * x[2]}, {}};
            });
        const double center = flat_gate ? flat_fraction : gas_fraction;
        QbmmClosureVersions versions;
        versions.laws = {{"combined gas occupancy", 1, QbmmLawKind::TransportProperty, "gas volume / bulk volume",
            "dimensionless", QbmmApplicabilityGate::RejectOutside, true,
            {{QbmmRangeVariable::GasVolumeFraction, center - width, center + width, {}}}}};
        if (discrete_kinetic)
        {
            p.options.qbmm_model.family_transport = QbmmModelOptions::FamilyTransport::KineticEuler;
            p.options.qbmm_model.velocity = QbmmModelOptions::Velocity::NodeDependentSlip;
            auto& law = versions.laws.front();
            law.kind = QbmmLawKind::NodeSlip;
            law.output_units = "m/s";
            p.options.qbmm_node_slip_laws = {nullptr, nullptr,
                std::make_shared<const QbmmNodeSlipLaw>(QbmmNodeSlipLaw{law, [=](const QbmmNodeSlipInput& node)
                    {
                        relative(node.gas_volume_fraction, gas_fraction);
                        relative(node.phase_volume_m3, discrete_volume);
                        return std::array{node.gas_volume_fraction / 8., 0., 0.};
                    }})};
            p.options.qbmm_eos_law_identities = {ThermalLawIdentity{"constant liquid", 1, p.catalog->fingerprint()},
                ThermalLawIdentity{"shifted sectional EOS", 1, p.catalog->fingerprint()}, std::nullopt};
        }
        auto& role = p.options.phase_roles[discrete];
        role = {Flow::PhaseRole::DispersedGas, "discrete vapor"};
        const auto family =
            std::make_shared<const QbmmPopulationSchema>(p.catalog, p.catalog->fingerprint(), role.identity, role, 1.,
                std::vector<QbmmMassFraction>{{1, 0.}, {dissolved_species, 1.}, {3, 0.}}, versions);
        p.options.qbmm_families = {nullptr, nullptr, family};
        p.initial.qbmm_families = {std::nullopt, std::nullopt, Flow::qbmm_family_stamp(*family)};
        for (auto& cell : p.initial.cells)
        {
            cell.phases[bubble_phase].thermodynamics = sectional_gas;
            cell.phases[bubble_phase].internal_energy = count * mass * reference_energy + shift * section;
            auto& gas = cell.phases[discrete];
            gas.moles = {0., discrete_moles, 0.};
            gas.internal_energy = discrete_moles * reference_energy;
            cell.phase_numbers[discrete] = discrete_moles;
            cell.qbmm_shape = {std::nullopt, std::nullopt, QbmmShapeState{discrete_moles, discrete_moles}};
        }
        const std::vector eos{p.liquid, sectional_gas, p.gas};
        if (mode == Case::Implicit)
        {
            // A sampled slip has no prescribed phase velocity. The report must include its
            // retained momentum exactly once alongside the discrete population.
            auto kinetic = p.options;
            kinetic.eqmom_model.scheme = Scheme::KineticEuler;
            kinetic.eqmom_slip_laws = {nullptr,
                std::make_shared<const Flow::EqmomNativeSlipLaw>(
                    Flow::EqmomNativeSlipLaw{"sectional drift", 1, p.catalog->fingerprint(),
                        [](const EqmomSlipSample&, const EqmomSolverCell&) { return Vector{.5, 0., 0.}; }, {}}),
                nullptr};
            auto moving = p.initial;
            for (auto& cell : moving.cells)
                cell.velocity = Vector{-.125, 0., 0.};
            Flow sample(p.mesh, eos, kinetic);
            sample.initialize(moving);
            const double drift = count * mass * .5 / (.75 + count * mass + discrete_moles);
            const auto report = sample.qbmm_report();
            EXPECT_EQ(report.cells.size(), moving.cells.size());
            for (const auto& cell : report.cells)
            {
                relative(cell.mass_weighted_drift.x, drift);
                relative(cell.barycentric_velocity.x, -.125 + drift);
            }
        }
        p.flow = std::make_shared<Flow>(p.mesh, eos, p.options);
        p.flow->initialize(p.initial);
        int calls = 0;
        ReactingMixtureOptions options;
        options.mechanism = std::make_shared<const ReactionMechanism>(
            p.catalog, std::vector<ReactionDefinition>{}, p.gas->energy_convention());
        options.phases = {
            {SpeciesPhase::Liquid, {}, {SpeciesPhase::Liquid, SpeciesPhase::Dissolved, SpeciesPhase::Liquid}},
            {SpeciesPhase::Dispersed, family_name, {}}, {SpeciesPhase::Dispersed, role.identity, {}}};
        options.qbmm_population = std::make_shared<const MixtureQbmmProvider>(MixtureQbmmProvider{
            {"constructive", 1, p.catalog->fingerprint()}, nullptr, [&](const MixtureQbmmContext& ctx)
            {
                ++calls;
                EXPECT_EQ(ctx.phase, discrete);
                const auto& gas = ctx.phases[bubble_phase];
                const double volume = sectional_volume(gas.temperature, gas.absolute_pressure);
                const double energy =
                    count * mass * (reference_energy + heat_capacity * (gas.temperature - initial_temperature)) +
                    shift * volume;
                relative(ctx.phase_volumes[bubble_phase], volume);
                relative(ctx.phase_volumes[liquid_phase], liquid_volume);
                relative(ctx.phase_volumes[discrete], discrete_volume);
                relative(gas.internal_energy, energy);
                EXPECT_TRUE(ctx.law_inputs && ctx.law_inputs->gas_volume_fraction);
                if (ctx.law_inputs && ctx.law_inputs->gas_volume_fraction)
                    relative(*ctx.law_inputs->gas_volume_fraction, gas_fraction);
                return std::vector<QbmmEventOperation>{};
            }});
        Coupler coupling(p.flow, options);
        if (flat_gate)
        {
            // A gate admitting only the flat-pressure volume must fail before any source callback.
            const auto revision = p.flow->state().revision;
            EXPECT_THROW((void) coupling.preview(dt), std::exception);
            EXPECT_EQ(calls, 0);
            EXPECT_EQ(p.flow->state().revision, revision);
            continue;
        }
        const auto trial = coupling.preview(dt);
        EXPECT_GT(sum(*p.mesh, calls), 0);
        const auto check_report = [&](const Flow::QbmmReport& report)
        {
            ASSERT_EQ(report.cells.size(), p.mesh->num_owned_cells());
            if (discrete_kinetic)
            {
                // Inspect the actual donor-stage receipt separately from the recovered endpoint.
                ASSERT_TRUE(report.interval);
                EXPECT_EQ(report.interval->kinetic_substeps, 1);
                const auto& receipts = report.interval->local_kinetic_law_receipts;
                ASSERT_EQ(receipts.size(), report.cells.size());
                for (const auto& receipt : receipts)
                {
                    EXPECT_EQ(receipt.phase, discrete);
                    EXPECT_EQ(receipt.substep, 0u);
                    EXPECT_EQ(receipt.duration, dt);
                    relative(receipt.slip_velocity.x, gas_fraction / 8.);
                    ASSERT_EQ(receipt.applicability.ranges.size(), 1u);
                    const auto& observed = receipt.applicability.ranges.front();
                    ASSERT_TRUE(observed.observed_minimum && observed.observed_maximum);
                    relative(*observed.observed_minimum, gas_fraction);
                    relative(*observed.observed_maximum, gas_fraction);
                }
            }
            for (const auto& cell : report.cells)
            {
                relative(cell.gas_volume_fraction, gas_fraction);
                relative(cell.dispersed_gas_volume_fraction, gas_fraction);
                EXPECT_EQ(cell.passive_gas_volume_fraction, 0.);
                ASSERT_TRUE(cell.families[discrete]);
                const auto& row = *cell.families[discrete];
                relative(row.phase_volume_m3, discrete_volume);
                ASSERT_EQ(row.applicability.size(), 1u);
                EXPECT_TRUE(row.applicability.front().gate_passed);
            }
        };
        check_report(coupling.qbmm_report(trial));
        coupling.commit(trial);
        check_report(coupling.qbmm_report());
    }
}

EqmomExpandedMoments moments(const Problem& p, const Flow::CellState& cell)
{
    return eqmom_unpack_moments(
        *p.family, *cell.phase_numbers[bubble_phase], cell.phases[bubble_phase].moles, *cell.eqmom_shape[bubble_phase]);
}

struct Totals
{
    std::array<double, 3> moles{};
    std::vector<double> moments;
    double count = 0., energy = 0., mass = 0.;
    Vector momentum{};
};

Totals totals(const Problem& p, const Flow::State& state)
{
    Totals out;
    out.moments.resize(p.family->total_moment_width());
    for (const auto& cell : state.cells)
    {
        double mass = 0.;
        for (const auto& phase : cell.phases)
        {
            out.energy += phase.internal_energy;
            for (std::size_t i = 0; i < phase.moles.size(); ++i)
            {
                out.moles[i] += phase.moles[i];
                mass += phase.moles[i] * p.catalog->species()[i].molarMass;
            }
        }
        out.mass += mass;
        out.momentum = out.momentum + cell.velocity * mass;
        if (!cell.eqmom_kinetic_drift_momentum.empty() && cell.eqmom_kinetic_drift_momentum[bubble_phase])
            out.momentum = out.momentum + *cell.eqmom_kinetic_drift_momentum[bubble_phase];
        else if (p.options.eqmom_model.use_supplied_drift)
            out.momentum = out.momentum + cell.drift_velocity[bubble_phase] * cell.phases[bubble_phase].moles[1];
        out.count += *cell.phase_numbers[bubble_phase];
        const auto m = moments(p, cell);
        for (std::size_t k = 0; k < m.moments.size(); ++k)
            out.moments[k] += m.moments[k];
    }
    for (double& n : out.moles)
        n = sum(*p.mesh, n);
    for (double& m : out.moments)
        m = sum(*p.mesh, m);
    out.count = sum(*p.mesh, out.count);
    out.mass = sum(*p.mesh, out.mass);
    out.energy = sum(*p.mesh, out.energy);
    out.momentum = {sum(*p.mesh, out.momentum.x), sum(*p.mesh, out.momentum.y), sum(*p.mesh, out.momentum.z)};
    return out;
}

void check_budget(const Totals& before, const Totals& after, const Flow::Diagnostics& d)
{
    for (std::size_t i = 0; i < before.moles.size(); ++i)
        relative(after.moles[i], before.moles[i]);
    relative(after.mass, before.mass);
    relative(after.energy, before.energy + d.pressure_work, heat_capacity * initial_temperature * before.mass);
    vector_near(after.momentum - before.momentum, d.pressure_impulse + d.external_impulse + d.wall_viscous_impulse,
        before.mass);
    EXPECT_LE(d.maximum_continuity_residual, 1e-9);
}

void check_no_sources(const Problem& p, const Totals& before, const Totals& after)
{
    relative(after.count, before.count);
    check_moments(*p.family, {after.moments}, {before.moments});
}

void check_packet(const EqmomPopulationSchema& family, const auto& actual, const EqmomSolverPacket& oracle)
{
    ASSERT_EQ(actual.species_moles.size(), oracle.species_moles.size());
    for (std::size_t i = 0; i < oracle.species_moles.size(); ++i)
        relative(actual.species_moles[i], oracle.species_moles[i]);
    check_moments(family, actual.moments, oracle.moments);
    relative(actual.mass_kg, oracle.mass_kg);
    relative(actual.internal_energy_J, oracle.internal_energy_J, oracle.mass_kg * heat_capacity);
    relative(actual.material_volume_m3, oracle.material_volume_m3);
    for (std::size_t j = 0; j < 3; ++j)
    {
        relative(actual.momentum[j], oracle.momentum[j], oracle.mass_kg);
        relative(actual.drift_momentum[j], oracle.drift_momentum[j], oracle.mass_kg);
    }
}

constexpr auto sample_slip = [](const EqmomSlipSample& sample, const EqmomSolverCell&)
{ return Vector{0., 0., sample.point.segment_index == 0 ? .125 : -.0625}; };

constexpr auto sample_speed_bound = [](std::size_t, const Vector& area) { return area.norm(); };

constexpr double native_beta1_count = 1e11;

void populate_native_chain(Problem& p, const std::function<bool(Vector)>& occupied)
{
    namespace B = native_beta1_test;
    for (std::size_t c = 0; c < p.initial.cells.size(); ++c)
    {
        if (!occupied(p.mesh->cell_centroid(static_cast<LO>(c))))
            continue;
        const auto raw = B::moments(*p.family, native_beta1_count);
        double kg = 0.;
        for (std::size_t r = 0; r < p.family->segments().size(); ++r)
            kg += B::mass(*p.family, r, raw.segment(*p.family, r));
        const double number = p.family->segments().size() * native_beta1_count;
        auto& cell = p.initial.cells[c];
        auto& stock = p.standalone_initial.cells[c];
        stock.species_moles[1] = kg;
        stock.number = number;
        stock.shape = eqmom_pack_moments(*p.family, number, stock.species_moles, raw);
        stock.internal_energy_J = reference_energy * kg;
        stock.advected_material_volume_m3 = kg * initial_temperature / initial_pressure;
        stock.temperature_seed_K = initial_temperature;
        cell.phase_numbers[bubble_phase] = number;
        cell.eqmom_shape[bubble_phase] = stock.shape;
        auto& bubble = cell.phases[bubble_phase];
        bubble.moles = stock.species_moles;
        bubble.internal_energy = stock.internal_energy_J;
        bubble.temperature = initial_temperature;
        auto& carrier = cell.phases[carrier_phase];
        carrier.moles[2] -= kg;
        carrier.internal_energy = carrier.moles[2] * reference_energy;
    }
}

TEST_F(LowMachEqmomNativeLoop, MovingCapExhaustsEveryNativeBeta1AndGammaChannel)
{
    namespace B = native_beta1_test;
    Problem p(
        grid({0., 1.}), [](Vector) { return Seed{}; }, Scheme::KineticEuler, false, false, B::segments(), B::versions,
        B::reference_mass);
    populate_native_chain(p, [](Vector) { return true; });
    constexpr double target = 1.125;
    EqmomFaceField flux(p.mesh, 0., "native Beta1 moving cap carrier");
    for (const auto face : flux.owned_face_ids())
        if (p.mesh->face_area_vector(face).z > 0.)
            flux.set_owned_value(face, (target - 1.) / dt);
    flux.sync_ghosts();
    Flow::PlanarMotion motion(p.mesh);
    const EqmomSolverOptions options{.scheme = Scheme::KineticEuler,
        .kinetic_cfl = 1.,
        .max_substeps = 1,
        .slip = [](const EqmomSlipSample&, const EqmomSolverCell&) { return Vector{0., 0., 1. / dt}; }};
    const auto escaped =
        advance_eqmom_planar_ale_with_escape(flux, p.standalone_initial, motion, target, dt, "zmax", options);
    EXPECT_EQ(escaped.advance.substep_durations_s, (std::vector{dt}));
    EXPECT_EQ(escaped.advance.maximum_cfl, 1.);
    EXPECT_EQ(sum(*p.mesh, static_cast<int>(escaped.top_face_rows.size())), 1);
    const auto expected = B::moments(*p.family, native_beta1_count);
    double escape_kg = 0.;
    for (std::size_t r = 0; r < p.family->segments().size(); ++r)
        escape_kg += B::mass(*p.family, r, expected.segment(*p.family, r));
    for (const auto f : escaped.top_face_rows)
    {
        const auto& face = escaped.advance.owned_faces.at(f);
        check_moments(*p.family, face.forward.moments, expected, 4096 * std::numeric_limits<double>::epsilon());
        relative(face.forward.mass_kg, escape_kg);
        relative(face.forward.species_moles.at(1), escape_kg);
        relative(face.forward.material_volume_m3, escape_kg * initial_temperature / initial_pressure);
        relative(face.forward.drift_momentum[2], escape_kg / dt);
        EXPECT_EQ(face.backward.mass_kg, 0.);
    }
    const auto report = report_eqmom_state(*p.mesh, escaped.advance.state);
    EXPECT_EQ(report.number, 0.);
    EXPECT_EQ(report.mass_kg, 0.);
    EXPECT_EQ(report.advected_material_volume_m3, 0.);
    EXPECT_EQ(report.internal_energy_J, 0.);
    for (const auto& block : report.segments)
        EXPECT_EQ(block.moments, std::vector<double>(block.moments.size()));
    for (const double work : escaped.advance.mechanical_work_J)
        EXPECT_EQ(work, 0.);
}

void compare_transport(const Problem& p, const Flow::Trial& trial, const EqmomAdvancementResult& oracle, bool planar)
{
    ASSERT_EQ(
        sum(*p.mesh, static_cast<int>(trial.owned_phase_transport().size() == oracle.owned_faces.size())), ranks());
    double local_transport = 0.;
    for (std::size_t f = 0; f < oracle.owned_faces.size(); ++f)
    {
        const auto& actual = trial.owned_phase_transport()[f];
        EXPECT_TRUE(actual.eqmom_flux.at(bubble_phase));
        if (!actual.eqmom_flux.at(bubble_phase))
            continue;
        const auto& packet = *actual.eqmom_flux[bubble_phase];
        const auto& expected = oracle.owned_faces[f];
        check_packet(*p.family, packet.forward, expected.forward);
        check_packet(*p.family, packet.backward, expected.backward);
        relative(packet.material_volume_flux,
            (expected.forward.material_volume_m3 - expected.backward.material_volume_m3) / dt,
            (expected.forward.material_volume_m3 + expected.backward.material_volume_m3) / dt);
        const double relative_carrier = actual.carrier_volume_flux - actual.mesh_volume_flux;
        relative(packet.theta * relative_carrier + packet.slip_volume_flux + packet.pressure_rounding_flux,
            packet.material_volume_flux,
            (expected.forward.material_volume_m3 + expected.backward.material_volume_m3) / dt);
        local_transport += expected.forward.mass_kg + expected.backward.mass_kg;
    }
    EXPECT_GT(sum(*p.mesh, local_transport), 0.);
    ASSERT_EQ(trial.state().cells.size(), oracle.state.cells.size());
    for (std::size_t c = 0; c < oracle.state.cells.size(); ++c)
    {
        SCOPED_TRACE(c);
        const auto& e = oracle.state.cells[c];
        const auto& cell = trial.state().cells[c];
        const auto& inventory = trial.transport_snapshot().cells[c].phases[bubble_phase];
        const auto& phase = cell.phases[bubble_phase];
        const auto expanded = eqmom_unpack_moments(*p.family, e.number, e.species_moles, e.shape);
        check_moments(*p.family, moments(p, cell), expanded);
        check_moments(*p.family,
            eqmom_unpack_moments(*p.family, *inventory.population_number, inventory.moles, *inventory.eqmom_shape),
            expanded);
        relative(inventory.moles[1], e.species_moles[1]);
        relative(phase.moles[1], e.species_moles[1]);
        relative(*cell.phase_numbers[bubble_phase], e.number);
        relative(inventory.advected_material_volume, e.advected_material_volume_m3);
        relative(inventory.internal_energy, e.internal_energy_J - (planar ? oracle.mechanical_work_J[c] : 0.),
            heat_capacity * e.species_moles[1]);
        if (e.number == 0.)
        {
            EXPECT_EQ(phase.internal_energy, 0.);
            EXPECT_EQ(phase.temperature, 0.);
            continue;
        }
        const double pressure = phase.absolute_pressure;
        const auto parcel_temperature = [&](double moles, double energy, double advected_volume)
        {
            return (energy + pressure * advected_volume +
                       moles * (heat_capacity * initial_temperature - reference_energy)) /
                   (moles * (heat_capacity + 1.));
        };
        if (planar)
            relative(e.temperature_seed_K,
                parcel_temperature(e.species_moles[1], inventory.internal_energy, e.advected_material_volume_m3),
                initial_temperature);
        // The native energy balance closes on the two gases at one temperature. Each transported
        // volume packet enters once with its phase's energy and mole inventory.
        const auto& carrier = trial.transport_snapshot().cells[c].phases[carrier_phase];
        const double common_temperature = parcel_temperature(e.species_moles[1] + carrier.moles[2],
            inventory.internal_energy + carrier.internal_energy,
            e.advected_material_volume_m3 + carrier.advected_material_volume);
        relative(phase.temperature, common_temperature, initial_temperature);
        const double expected_volume = e.species_moles[1] * common_temperature / pressure;
        relative(phase.moles[1] * phase.temperature / pressure, expected_volume);
        relative(phase.internal_energy,
            phase.moles[1] * (reference_energy + heat_capacity * (common_temperature - initial_temperature)),
            heat_capacity * e.species_moles[1]);
    }
}

struct TransportCase
{
    const char* name;
    Scheme scheme;
    bool supplied_drift, sampled;
};

void PrintTo(const TransportCase& selection, std::ostream* stream)
{
    *stream << selection.name;
}

class LowMachEqmomNativeTransport : public LowMachEqmomNativeLoop, public testing::WithParamInterface<TransportCase>
{
};

TEST_P(LowMachEqmomNativeTransport, FixedAndPrescribedPlanarMatchStandalone)
{
    const auto selection = GetParam();
    for (const bool planar : {false, true})
    {
        SCOPED_TRACE(planar ? "planar" : "fixed");
        const auto seed = [&](Vector point)
        {
            const double sx = point.x < 1. ? -1. : 1.;
            const double sz = point.z - 1.5;
            // The circulation supplies shared-carrier transport into the initial vacuum. Supplied axial
            // drift is confined to the interior layer so the two end caps have zero normal family drift.
            return Seed{
                sx == 1. && sz == 1. ? std::vector<QbmmAtom>{} : std::vector<QbmmAtom>{{.25, .5625}, {.125, 2.}},
                {.0625 * sz, 0., -.0625 * sx}, {0., 0., sz == 0. ? .03125 : 0.}};
        };
        Problem p(grid({0., 1., 2., 3.}, {0., 1., 2.}), seed, selection.scheme, selection.supplied_drift);
        p.broaden_transport_seeds();
        EqmomSolverOptions oracle_options;
        oracle_options.scheme = selection.scheme;
        oracle_options.use_supplied_drift = selection.supplied_drift;
        if (selection.sampled)
        {
            oracle_options.slip = sample_slip;
            oracle_options.continuous_normal_speed_bound = sample_speed_bound;
            p.options.eqmom_slip_laws = {nullptr,
                std::make_shared<const Flow::EqmomNativeSlipLaw>(Flow::EqmomNativeSlipLaw{
                    "opposing sectional slip", 1, p.catalog->fingerprint(), sample_slip, sample_speed_bound}),
                nullptr};
        }
        p.initialize();
        const auto before = totals(p, p.flow->state());
        const auto old_epoch = p.mesh->geometry_epoch();
        const auto old_volumes = owned_volumes(*p.mesh);
        constexpr double target = 3.015625;
        std::optional<Flow::PlanarMotion> motion;
        if (planar)
            motion.emplace(p.mesh);
        Flow::Trial trial;
        ASSERT_NO_THROW(trial = planar ? p.flow->preview_ale(dt, *motion, target) : p.flow->preview(dt));
        RecordProperty(planar ? "planar_correctors" : "fixed_correctors", trial.diagnostics().correctors);
        EXPECT_EQ(p.mesh->geometry_epoch(), old_epoch);
        EXPECT_EQ(owned_volumes(*p.mesh), old_volumes);
        EXPECT_EQ(p.flow->state().time, 0.);
        auto oracle_mesh = grid({0., 1., 2., 3.}, {0., 1., 2.});
        EqmomFaceField oracle_flux(oracle_mesh, 0., "standalone matched stage carrier flux");
        for (const auto face : oracle_flux.owned_face_ids())
            oracle_flux.set_owned_value(
                face, trial.owned_phase_transport()[oracle_flux.owned_row(face)].carrier_volume_flux);
        oracle_flux.sync_ghosts();
        EqmomAdvancementResult oracle;
        if (planar)
        {
            std::vector<double> pressure;
            for (const auto& cell : trial.state().cells)
                pressure.push_back(cell.phases[carrier_phase].absolute_pressure);
            oracle_options.planar_carrier_pressures_pa = pressure;
            Flow::PlanarMotion oracle_motion(oracle_mesh);
            ASSERT_NO_THROW(oracle = advance_eqmom_planar_ale(
                                oracle_flux, p.standalone_initial, oracle_motion, target, dt, oracle_options));
        }
        else
            ASSERT_NO_THROW(oracle = advance_eqmom_fixed(oracle_flux, p.standalone_initial, dt, oracle_options));
        compare_transport(p, trial, oracle, planar);
        int local_arrival = 0;
        for (std::size_t c = 0; c < oracle.state.cells.size(); ++c)
            if (p.standalone_initial.cells[c].number == 0. && oracle.state.cells[c].number > 0.)
                ++local_arrival;
        EXPECT_EQ(sum(*p.mesh, local_arrival), 1);
        const auto after = totals(p, trial.state());
        check_budget(before, after, trial.diagnostics());
        check_no_sources(p, before, after);
    }
}

INSTANTIATE_TEST_SUITE_P(Integrators, LowMachEqmomNativeTransport,
    testing::Values(TransportCase{"ImplicitShared", Scheme::NativeImplicit, false, false},
        TransportCase{"ImplicitSupplied", Scheme::NativeImplicit, true, false},
        TransportCase{"KineticSampleSlip", Scheme::KineticEuler, false, true},
        TransportCase{"KineticSupplied", Scheme::KineticEuler, true, false},
        TransportCase{"LinearShared", Scheme::RealizableLinearSSPRK2, false, false},
        TransportCase{"LinearSupplied", Scheme::RealizableLinearSSPRK2, true, false},
        TransportCase{"LinearTvdMcShared", Scheme::TvdMc, false, false},
        TransportCase{"LinearTvdMcSupplied", Scheme::TvdMc, true, false}),
    [](const testing::TestParamInfo<TransportCase>& info) { return info.param.name; });

TEST_F(LowMachEqmomNativeLoop, KineticCounterflowKeepsTheSymmetricMomentumRate)
{
    Problem p(grid({0., 1., 2.}), [](Vector) { return Seed{{{.25, .5}, {.125, 2.}}}; }, Scheme::KineticEuler);
    p.options.eqmom_slip_laws = {nullptr,
        std::make_shared<const Flow::EqmomNativeSlipLaw>(
            Flow::EqmomNativeSlipLaw{"equal opposed mass rates", 1, p.catalog->fingerprint(), sample_slip, {}}),
        nullptr};
    p.initialize();
    const auto before = totals(p, p.flow->state());
    auto trial = p.flow->preview(dt);
    int counterflow_faces = 0;
    for (const auto& face : trial.owned_phase_transport())
    {
        const auto& f = *face.eqmom_flux[bubble_phase];
        if (f.forward.mass_kg == 0. || f.backward.mass_kg == 0.)
            continue;
        ++counterflow_faces;
        const double directional_rate = .25 * .5 * .125;
        relative(f.forward.mass_kg / dt, directional_rate);
        relative(f.backward.mass_kg / dt, directional_rate);
        relative(face.momentum_mass_flux, 0., directional_rate);
        relative(face.symmetric_mass_flux, directional_rate);
        relative(std::abs(face.drift_momentum_flux.z), directional_rate * (.125 + .0625));
    }
    EXPECT_EQ(sum(*p.mesh, counterflow_faces), 1);
    const auto after = totals(p, trial.state());
    check_budget(before, after, trial.diagnostics());
    check_no_sources(p, before, after);
}

TEST_F(LowMachEqmomNativeLoop, SampledSlipUsesRecoveredEndpointMaterialVolume)
{
    constexpr double slip_per_volume = .5;
    Problem p(grid({0., 1., 2.}), [](Vector) { return Seed{{{.25, .5625}, {.125, 2.}}}; }, Scheme::KineticEuler);
    p.broaden_transport_seeds();
    p.options.eqmom_slip_laws = {nullptr,
        std::make_shared<const Flow::EqmomNativeSlipLaw>(
            Flow::EqmomNativeSlipLaw{"volume-weighted sectional slip", 1, p.catalog->fingerprint(),
                [](const EqmomSlipSample& sample, const EqmomSolverCell& stock)
                {
                    const double local_speed = slip_per_volume * stock.advected_material_volume_m3;
                    return Vector{0., local_speed * (1. + sample.point.local_coordinate), 0.};
                },
                {}}),
        nullptr};
    p.initialize();
    EXPECT_EQ(sum(*p.mesh, int(p.mesh->num_owned_cells() == 0)), std::max(0, ranks() - 2));

    const auto check_drift = [&](const Flow::State& state)
    {
        double total_volume = 0.;
        for (const auto& cell : state.cells)
        {
            const auto& phase = cell.phases[bubble_phase];
            const double volume = phase.moles[1] * phase.temperature / phase.absolute_pressure;
            const auto raw = moments(p, cell);
            const auto quadrature = build_eqmom_quadrature(*p.family, raw, invert_eqmom_moments(*p.family, raw));
            double mass_weighted_shape = 0.;
            for (const auto& point : quadrature.points)
                mass_weighted_shape += point.weight * point.physical_mass_kg * (1. + point.local_coordinate);
            const double expected = slip_per_volume * volume * mass_weighted_shape;
            EXPECT_GT(expected, 0.);
            EXPECT_TRUE(cell.eqmom_kinetic_drift_momentum.at(bubble_phase));
            vector_near(cell.eqmom_kinetic_drift_momentum[bubble_phase].value_or(Vector{}), {0., expected, 0.},
                expected, 1e-10);
            total_volume += volume;
        }
        return sum(*p.mesh, total_volume);
    };
    const double initial_volume = check_drift(p.flow->state());
    Flow::PlanarMotion motion(p.mesh);
    const auto trial = p.flow->preview_ale(dt, motion, 2.0625);
    const double moved_volume = check_drift(trial.state());
    EXPECT_GT(moved_volume - initial_volume, .02 * initial_volume);
    p.flow->commit_ale(trial, motion);
    EXPECT_EQ(p.flow->state().time, dt);
    relative(check_drift(p.flow->state()), moved_volume, moved_volume, 1e-10);
}

TEST_F(LowMachEqmomNativeLoop, TvdMcReturnsWholeUnrepresentablePacket)
{
    constexpr double smallest_flux = std::numeric_limits<double>::denorm_min();
    Problem p(
        grid({0., 1., 2.}), [](Vector) { return Seed{{{.25, .5}, {.125, 1.}}, {}, {0., 0., smallest_flux}}; },
        Scheme::TvdMc, true);
    p.initialize();
    const auto trial = p.flow->preview(dt);
    EqmomFaceField carrier(p.mesh, 0., "matched carrier during whole-packet return");
    for (const auto f : carrier.owned_face_ids())
        carrier.set_owned_value(f, trial.owned_phase_transport()[carrier.owned_row(f)].carrier_volume_flux);
    carrier.sync_ghosts();
    const auto oracle =
        advance_eqmom_fixed(carrier, p.standalone_initial, dt, {.scheme = Scheme::TvdMc, .use_supplied_drift = true});
    EXPECT_GT(oracle.returned_packets, 0u);
    EXPECT_EQ(trial.diagnostics().linear_upstream_returned_packets, oracle.returned_packets);
    ASSERT_EQ(trial.owned_phase_transport().size(), oracle.owned_faces.size());
    for (std::size_t f = 0; f < oracle.owned_faces.size(); ++f)
    {
        const auto& packet = *trial.owned_phase_transport()[f].eqmom_flux[bubble_phase];
        check_packet(*p.family, packet.forward, oracle.owned_faces[f].forward);
        check_packet(*p.family, packet.backward, oracle.owned_faces[f].backward);
        EXPECT_EQ(packet.forward.mass_kg, 0.);
        EXPECT_EQ(packet.backward.mass_kg, 0.);
        EXPECT_EQ(packet.material_volume_flux, 0.);
    }
    check_no_sources(p, totals(p, p.flow->state()), totals(p, trial.state()));
}

EqmomEventBatch beta_birth(const MixtureEqmomContext& ctx)
{
    EqmomEventBatch batch;
    batch.birth_kernels.push_back(make_eqmom_beta_birth_for_mean_mass(
        ctx.family, 2., .5, {EqmomBetaBirthWidthBasis::AbsoluteLocal, .125}, EqmomPhaseExchange::Dissolved));
    return batch;
}

EqmomEventBatch dissolving_film(const MixtureEqmomContext& ctx)
{
    EqmomEventBatch batch;
    batch.lower_outlet = EqmomPhaseExchange::Dissolved;
    batch.film = EqmomImplicitFilm{dissolved_species, ctx.phase_volumes[liquid_phase],
        [](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{64., 1., 80.}; }};
    return batch;
}

void check_source_balance(const Problem& p, const Coupler::Trial& trial, const Totals& before, double scale)
{
    const auto after = totals(p, trial.state());
    check_budget(before, after, trial.diagnostics().flow);
    ASSERT_TRUE(trial.eqmom_source_receipt());
    EqmomExpandedMoments expected{before.moments};
    for (std::size_t k = 0; k < expected.moments.size(); ++k)
    {
        double change = 0.;
        for (const auto& cell : trial.eqmom_source_receipt()->cells)
        {
            const auto& record = *cell[bubble_phase];
            change += record.successor.moments.moments[k] - record.predecessor.moments.moments[k];
        }
        expected.moments[k] += sum(*p.mesh, change);
        relative(after.moments[k], expected.moments[k], scale);
    }
    relative(after.count, before.count + trial.diagnostics().population_number_changes.at(bubble_phase), scale);
}

TEST_F(LowMachEqmomNativeLoop, GrossResolutionPreservesDirectionalMolesAndStrictShapeChecks)
{
    constexpr double kg = 3.3210781343476932e-27, tolerance = 1.e-8;
    Problem p(grid({0., 1., 2.}), [](Vector) { return Seed{.liquid_moles = .5, .dissolved_moles = .25}; });
    p.initialize();
    auto control = p.reacting(beta_birth);
    control.eqmom_substep_controls.emplace().absolute_mass_tolerance_kg = kg;
    Coupler coupler(p.flow, control);
    const auto trial = coupler.preview(dt);
    const auto& refs = trial.eqmom_source_receipt()->gross_references;
    // Three phases, three species, no reactions or face stages. The fixture
    // uses one kg/mol for vapor and a one kg upper cut for the first Beta.
    constexpr size_t first = 2 * (3 * 3 + 4 * 3 + 2);
    const size_t moles = first + 2 * (p.family->total_moment_width() + 1);
    ASSERT_GT(refs.size(), moles + 1);
    EXPECT_EQ(refs[moles + 1].scale, kg);
    EXPECT_EQ(refs[first].scale, kg);
    EXPECT_EQ(refs[first + 2 * p.family->moment_offset(1)].scale, 0.); // unbounded tail
    EXPECT_EQ(refs[moles + 4].event_mass_tolerance_kg, kg);            // total births
    EXPECT_EQ(refs[first - 1].scale, 0.);                              // chemistry

    std::vector<Flow::GrossChannelMetadata> metadata(refs.size());
    metadata[moles + 1] = {Flow::GrossResidualStage::EqmomPopulation, bubble_phase, -1};
    const auto rows = p.mesh->num_owned_cells();
    std::vector<std::vector<double>> now(rows, std::vector<double>(refs.size())), old = now;
    const double packet = 745 * std::numeric_limits<double>::denorm_min();
    for (size_t c = 0; c < rows; ++c)
    {
        now[c][moles] = old[c][moles] = .25; // resolved opposing transfer
        now[c][moles + 1] = packet;
    }
    const auto compare = [&](const auto& a, const auto& b)
    { return source_stage_detail::event_error(a, b, tolerance, {}, *p.mesh, metadata, refs); };
    if (rows)
    {
        const auto strict = source_stage_detail::event_error(now, old, tolerance, {}, *p.mesh, metadata);
        EXPECT_EQ(strict.residual, 1. / tolerance);
        const auto forward = compare(now, old);
        ASSERT_TRUE(forward.winner);
        EXPECT_EQ(forward.winner->channel, moles + 1);
        EXPECT_EQ(forward.winner->current_packet, packet);
        EXPECT_EQ(forward.winner->previous_packet, 0.);
        EXPECT_EQ(forward.winner->scale, kg);
        EXPECT_EQ(forward.residual, packet / kg / tolerance);
        EXPECT_LT(forward.residual, 1.);
        EXPECT_EQ(compare(old, now).residual, forward.residual);
        // The aggregate birth reference comes from the realized replay
        // products, even with an unbounded segment elsewhere in the family.
        const auto& masses = trial.eqmom_source_receipt()->gross_event_masses;
        const auto birth = moles + 4;
        metadata[birth] = {Flow::GrossResidualStage::EqmomPopulation, bubble_phase, 1};
        const auto births = [&]
        { return source_stage_detail::event_error(now, old, tolerance, {}, *p.mesh, metadata, refs, masses, masses); };
        const double bound = masses[bubble_phase].birth_kg;
        ASSERT_GT(bound, 0.);
        now[0][birth] = 1.e-172;
        const auto tiny = births();
        ASSERT_TRUE(tiny.winner);
        EXPECT_EQ(tiny.winner->channel, birth);
        EXPECT_EQ(tiny.winner->scale, kg / bound);
        EXPECT_LT(tiny.residual, 1.);
        now[0][birth] = 2. * kg / bound;
        old[0][birth] = now[0][birth] * (1. - 2. * tolerance);
        EXPECT_GT(births().residual, 1.);
        now[0][birth] = old[0][birth] = 0.;
        // A tiny change in a resolved transfer still uses its relative scale.
        now[0][moles + 1] = 2. * kg;
        old[0][moles + 1] = (1. - 2. * tolerance) * now[0][moles + 1];
        EXPECT_GT(compare(now, old).residual, 1.);
        // An isolated shape discrepancy has no count packet to certify it.
        now[0][first + 2] = 1.e-51;
        EXPECT_EQ(compare(now, old).residual, 1. / tolerance);
    }
}

TEST_F(LowMachEqmomNativeLoop, GrossResolutionRetainsTraceBirthAndRejectsResolvedSwitch)
{
    constexpr double resolution = 3.3210781343476932e-27;
    for (const double count : {3.281e-51, 1.e-12})
    {
        Problem p(grid({0., 1., 2.}), [](Vector) { return Seed{.liquid_moles = .5, .dissolved_moles = .25}; },
            Scheme::NativeImplicit, false, false, {beta(), beta(1., 2., 2, 1), gamma(2., 2)});
        p.initialize();
        auto control = p.reacting(
            [count](const MixtureEqmomContext& ctx)
            {
                auto batch = beta_birth(ctx);
                if (ctx.stage.corrector % 2)
                    batch.birth_kernels.push_back(make_eqmom_beta_birth_for_mean_mass(ctx.family, count / dt, 1.5,
                        {EqmomBetaBirthWidthBasis::AbsoluteLocal, .125}, EqmomPhaseExchange::Dissolved));
                return batch;
            });
        control.eqmom_substep_controls.emplace().absolute_mass_tolerance_kg = resolution;
        control.maximum_correctors = 6;
        control.source_relative_tolerance = 1.e-8;
        Coupler coupler(p.flow, control);
        const auto before = p.flow->state();
        if (count > resolution)
        {
            try
            {
                (void) coupler.preview(dt);
                FAIL() << "Resolved count change was accepted";
            }
            catch (const Flow::SourceCorrectorExhausted& failure)
            {
                const auto& last = failure.gross_residual_evaluations().back();
                ASSERT_TRUE(last.winner);
                EXPECT_EQ(last.winner->channel_metadata.stage, Flow::GrossResidualStage::EqmomPopulation);
                EXPECT_EQ(last.winner->relative_tolerance, control.source_relative_tolerance);
                EXPECT_EQ(last.normalized_residual, 1. / control.source_relative_tolerance);
            }
        }
        else
        {
            const auto trial = coupler.preview(dt);
            EXPECT_LE(trial.diagnostics().flow.maximum_event_residual, 1.);
            EXPECT_GT(trial.diagnostics().flow.maximum_event_residual, 0.);
        }
        EXPECT_EQ(p.flow->state().revision, before.revision);
        EXPECT_EQ(p.flow->state().time, before.time);
        for (size_t c = 0; c < before.cells.size(); ++c)
        {
            EXPECT_EQ(p.flow->state().cells[c].phases[liquid_phase].moles, before.cells[c].phases[liquid_phase].moles);
            EXPECT_EQ(p.flow->state().cells[c].phase_numbers, before.cells[c].phase_numbers);
        }
    }
}

TEST_F(LowMachEqmomNativeLoop, GrossResolutionUsesOriginalMassForAnUnboundedFilmOutlet)
{
    constexpr double count = .125, bubble_mass = 2., mass_tolerance = .125, tolerance = 1.e-8;
    Problem p(grid({0., 1., 2.}), [](Vector) { return Seed{{{count, bubble_mass}}, {}, {}, .5, .25}; });
    p.initialize();
    auto control = p.reacting(dissolving_film);
    control.eqmom_substep_controls.emplace().absolute_mass_tolerance_kg = mass_tolerance;
    Coupler coupler(p.flow, control);
    const auto before = totals(p, p.flow->state());
    const auto trial = coupler.preview(dt);
    const auto& receipts = *trial.eqmom_source_receipt();
    const auto& masses = receipts.gross_event_masses;
    const auto& refs = receipts.gross_references;
    constexpr size_t first = 2 * (3 * 3 + 4 * 3 + 2);
    const size_t death = first + 2 * (p.family->total_moment_width() + 3) + 1;
    ASSERT_GT(refs.size(), death);
    EXPECT_EQ(refs[death].event_mass_tolerance_kg, mass_tolerance);
    std::vector<Flow::GrossChannelMetadata> metadata(refs.size());
    metadata[death] = {Flow::GrossResidualStage::EqmomPopulation, bubble_phase, -1};
    const auto cells = receipts.cells.size();
    ASSERT_EQ(masses.size(), cells * roles.size());
    std::vector<std::vector<double>> now(cells, std::vector<double>(refs.size())), old = now;
    auto old_masses = masses;
    for (size_t c = 0; c < cells; ++c)
    {
        const auto& source = *receipts.cells[c][bubble_phase];
        const auto event = c * roles.size() + bubble_phase;
        relative(source.deaths, count);
        EXPECT_EQ(source.births, 0.);
        relative(masses[event].death_kg, bubble_mass);
        EXPECT_EQ(*trial.state().cells[c].phase_numbers[bubble_phase], 0.);
        for (const auto& step : source.replay)
            for (const auto& allocation : step->allocations)
                if (allocation.kind == EqmomAllocationKind::LowerOutlet)
                    EXPECT_EQ(allocation.donor_mass_kg, p.family->segments().front().lower_mass_kg);

        // The previous evaluation may have removed larger bubbles on the
        // unbounded support. The larger bound sets the count scale.
        old_masses[event].death_kg = 8.;
        now[c][death] = tolerance * mass_tolerance / (2. * 8.);
        old[c][death] = 2. * now[c][death];
    }
    const auto compare = [&](const auto& a, const auto& b, const auto& x, const auto& y)
    { return source_stage_detail::event_error(a, b, tolerance, {}, *p.mesh, metadata, refs, x, y); };
    if (!masses.empty())
    {
        const auto trace = compare(now, old, masses, old_masses);
        ASSERT_TRUE(trace.winner);
        EXPECT_EQ(trace.winner->channel, death);
        EXPECT_EQ(trace.winner->scale, mass_tolerance / 8.);
        EXPECT_EQ(trace.residual, .5);
        EXPECT_EQ(compare(old, now, old_masses, masses).residual, trace.residual);
        for (size_t c = 0; c < cells; ++c)
        {
            now[c][death] = mass_tolerance / 4.;
            old[c][death] = (1. - 2. * tolerance) * now[c][death];
        }
        const auto resolved = compare(now, old, masses, old_masses);
        ASSERT_TRUE(resolved.winner);
        EXPECT_EQ(resolved.winner->scale, mass_tolerance / 4.);
        EXPECT_GT(resolved.residual, 1.);
    }
    check_source_balance(p, trial, before, count);
}

TEST_F(LowMachEqmomNativeLoop, GrossResolutionConvergesPureLossWithTheSameMassTransfer)
{
    constexpr double stock_count = .125, light = .5, heavy = .75, loss_kg = 0x1p-50;
    constexpr double mass_tolerance = 0x1p-16;
    Problem p(
        grid({0., 1., 2.}), [](Vector) { return Seed{{{stock_count, light}, {stock_count, heavy}}, {}, {}, .5, .25}; });
    p.initialize();
    auto control = p.reacting(
        [](const MixtureEqmomContext& ctx)
        {
            const double selected = ctx.stage.corrector % 2 ? light : heavy;
            const double rate = loss_kg / (dt * stock_count * selected);
            EqmomEventBatch batch;
            batch.disappearance = EqmomDisappearanceLaw{[selected, rate](double kg, std::uint32_t)
                { return ((kg < std::midpoint(light, heavy)) == (selected == light)) ? rate : 0.; }, {rate, 0.},
                EqmomPhaseExchange::Dissolved};
            return batch;
        });
    control.eqmom_substep_controls.emplace().absolute_mass_tolerance_kg = mass_tolerance;
    control.maximum_correctors = 6;
    control.source_relative_tolerance = 1.e-8;
    Coupler coupler(p.flow, control);
    const auto before = totals(p, p.flow->state());
    const auto trial = coupler.preview(dt);
    EXPECT_GT(trial.diagnostics().flow.maximum_event_residual, 0.);
    EXPECT_LE(trial.diagnostics().flow.maximum_event_residual, 1.);
    EXPECT_LE(trial.diagnostics().flow.maximum_source_residual, 1.);
    const auto& receipts = *trial.eqmom_source_receipt();
    for (size_t c = 0; c < receipts.cells.size(); ++c)
    {
        const auto& source = *receipts.cells[c][bubble_phase];
        const auto& mass = receipts.gross_event_masses[c * roles.size() + bubble_phase];
        EXPECT_EQ(source.births, 0.);
        EXPECT_LT(source.count_change, 0.);
        relative(source.count_change, -source.deaths);
        relative(source.deaths * mass.death_kg, loss_kg);
    }
    check_source_balance(p, trial, before, stock_count);
}

TEST_F(LowMachEqmomNativeLoop, GrossResolutionRejectsResolvedDisappearanceAndRollsBack)
{
    constexpr double n = .125, loss = 0x1p-14;
    Problem p(grid({0., 1., 2.}), [](Vector) { return Seed{{{n, .5}, {n, .75}}, {}, {}, .5, .25}; });
    p.initialize();
    auto control = p.reacting(
        [](const MixtureEqmomContext& ctx)
        {
            const double selected = ctx.stage.corrector % 2 ? .5 : .75;
            const double rate = loss / (dt * n * selected);
            EqmomEventBatch batch;
            batch.disappearance = EqmomDisappearanceLaw{[selected, rate](double mass, std::uint32_t)
                { return (mass < .625) == (selected < .625) ? rate : 0.; }, {rate, 0.}, EqmomPhaseExchange::Dissolved};
            return batch;
        });
    control.eqmom_substep_controls.emplace().absolute_mass_tolerance_kg = 0x1p-16;
    control.maximum_correctors = 6;
    control.source_relative_tolerance = 1.e-8;
    Coupler coupler(p.flow, control);
    const auto before = p.flow->state();
    try
    {
        (void) coupler.preview(dt);
        FAIL() << "Resolved disappearance accepted";
    }
    catch (const Flow::SourceCorrectorExhausted& failure)
    {
        const auto& last = failure.gross_residual_evaluations().back();
        ASSERT_TRUE(last.winner);
        EXPECT_EQ(last.winner->channel_metadata.stage, Flow::GrossResidualStage::EqmomPopulation);
        EXPECT_GT(last.normalized_residual, 1.);
    }
    EXPECT_EQ(p.flow->state().revision, before.revision);
    EXPECT_EQ(p.flow->state().time, before.time);
    for (size_t c = 0; c < before.cells.size(); ++c)
    {
        EXPECT_EQ(p.flow->state().cells[c].phase_numbers, before.cells[c].phase_numbers);
        EXPECT_EQ(p.flow->state().cells[c].phases[bubble_phase].moles, before.cells[c].phases[bubble_phase].moles);
        EXPECT_EQ(p.flow->state().cells[c].phases[liquid_phase].moles, before.cells[c].phases[liquid_phase].moles);
    }
}

TEST_F(LowMachEqmomNativeLoop, GrossResolutionSignedCountRequiresTraceTurnoverWithoutCollisions)
{
    constexpr double kg = .5;
    const eqmom_native_detail::GrossEventMass pure_loss{.death_kg = 4., .deaths = .0625};
    const eqmom_native_detail::GrossEventMass none{};
    EXPECT_EQ(source_stage_detail::signed_count_reference(none, pure_loss, kg), .125);
    EXPECT_EQ(source_stage_detail::signed_count_reference(pure_loss, none, kg), .125);
    auto balanced = pure_loss;
    balanced.births = balanced.deaths = .125;
    balanced.birth_kg = balanced.death_kg;
    EXPECT_EQ(source_stage_detail::signed_count_reference(balanced, pure_loss, kg), 0.);
    auto collision = pure_loss;
    collision.has_collision = true;
    EXPECT_EQ(source_stage_detail::signed_count_reference(collision, none, kg), 0.);
}

TEST_F(LowMachEqmomNativeLoop, BetaBirthFromVacuumAndFilmExhaustionPairTheDissolvedStock)
{
    Problem p(grid({0., 1., 2.}), [](Vector) { return Seed{.liquid_moles = .5, .dissolved_moles = .25}; });
    p.initialize();
    int calls = 0;
    auto control = p.reacting(
        [&](const MixtureEqmomContext& ctx)
        {
            ++calls;
            EXPECT_EQ(ctx.phase, bubble_phase);
            EXPECT_EQ(ctx.family.fingerprint(), p.family->fingerprint());
            EXPECT_GT(ctx.phase_volumes[liquid_phase], 0.);
            if (ctx.accepted_time == 0.)
            {
                EXPECT_EQ(ctx.population.number, 0.);
                EXPECT_TRUE(ctx.quadrature.points.empty());
                EXPECT_EQ(ctx.material.amount(*p.catalog, dissolved_species, SpeciesPhase::Dissolved), .25);
                return beta_birth(ctx);
            }
            EXPECT_GT(ctx.population.number, 0.);
            EXPECT_FALSE(ctx.quadrature.points.empty());
            return dissolving_film(ctx);
        });
    Coupler coupler(p.flow, control);
    const auto before = totals(p, p.flow->state());
    const auto born = coupler.preview(dt);
    const auto& stock = *born.eqmom_source_receipt();
    ASSERT_EQ(stock.cells.size(), p.mesh->num_owned_cells());
    const double born_count = 2. * dt, born_mass = .5 * born_count;
    // For the first bin x=(m-.125)/.875 and beta parameters obey mean=a/(a+b), a+b=1/width.
    const double mean = (.5 - .125) / .875, concentration = 1. / .125;
    EqmomExpandedMoments expected{std::vector<double>(p.family->total_moment_width())};
    double raw = born_count;
    auto first = expected.segment(*p.family, 0);
    for (std::size_t order = 0; order < first.size(); ++order)
    {
        first[order] = raw;
        raw *= (mean * concentration + order) / (concentration + order);
    }
    for (std::size_t c = 0; c < stock.cells.size(); ++c)
    {
        const auto& endpoint = born.state().cells[c];
        relative(endpoint.phases[liquid_phase].moles[1], .25 - born_mass);
        relative(endpoint.phases[bubble_phase].moles[1], born_mass);
        relative(*endpoint.phase_numbers[bubble_phase], born_count);
        check_moments(*p.family, moments(p, endpoint), expected);
        ASSERT_TRUE(stock.cells[c][bubble_phase]);
        ASSERT_EQ(stock.cells[c][bubble_phase]->replay.size(), 1u);
        EXPECT_EQ(stock.cells[c][bubble_phase]->predecessor.population.number, 0.);
    }
    EXPECT_EQ(calls, born.diagnostics().flow.source_evaluations * static_cast<int>(p.mesh->num_owned_cells()));
    check_source_balance(p, born, before, born_count);
    const int birth_calls = calls;
    coupler.commit(born);
    EXPECT_EQ(calls, birth_calls);
    const auto gone = coupler.preview(dt);
    const auto& returns = *gone.eqmom_source_receipt();
    for (std::size_t c = 0; c < returns.cells.size(); ++c)
    {
        const auto& endpoint = gone.state().cells[c];
        EXPECT_EQ(*endpoint.phase_numbers[bubble_phase], 0.);
        EXPECT_EQ(endpoint.phases[bubble_phase].moles[1], 0.);
        EXPECT_EQ(endpoint.phases[bubble_phase].internal_energy, 0.);
        relative(endpoint.phases[liquid_phase].moles[1], .25);
        const auto& replay = returns.cells[c][bubble_phase]->replay.at(0);
        ASSERT_TRUE(replay->dissolved_film);
        EXPECT_TRUE(replay->dissolved_film->exhausted_original_stock);
        double returned_count = 0.;
        for (const auto& entry : replay->allocations)
            if (entry.kind == EqmomAllocationKind::LowerOutlet)
                returned_count += entry.count;
        relative(returned_count, born_count);
    }
    check_source_balance(p, gone, totals(p, p.flow->state()), born_count);
}

TEST_F(LowMachEqmomNativeLoop, CollisionBreakupAndDisappearanceHaveTheConstructiveMomentChanges)
{
    constexpr double n = .5, m = .5, coefficient = .125;
    Problem p(grid({0., 1., 2.}), [](Vector) { return Seed{{{n, m}}, {}, {}, .5, .25}; });
    p.initialize();
    Coupler coupler(p.flow, p.reacting(
                                [](const MixtureEqmomContext&)
                                {
                                    EqmomEventBatch batch;
                                    batch.coalescence.constant = coefficient;
                                    batch.breakup = EqmomBreakupLaw{[](double, std::uint32_t) { return coefficient; },
                                        {coefficient, coefficient}, {}, {{.5, 1.}}};
                                    batch.disappearance =
                                        EqmomDisappearanceLaw{[](double, std::uint32_t) { return coefficient; },
                                            {coefficient, coefficient}, EqmomPhaseExchange::Dissolved};
                                    return batch;
                                }));
    const auto trial = coupler.preview(dt);
    const double merged = .5 * coefficient * n * n * dt, broken = coefficient * n * dt, gone = coefficient * n * dt;
    for (std::size_t c = 0; c < trial.state().cells.size(); ++c)
    {
        const auto& endpoint = trial.state().cells[c];
        relative(endpoint.phases[bubble_phase].moles[1], n * m - gone * m);
        relative(endpoint.phases[liquid_phase].moles[1], .25 + gone * m);
        relative(*endpoint.phase_numbers[bubble_phase], n - merged + broken - gone);
        EqmomExpandedMoments expected{std::vector<double>(p.family->total_moment_width())};
        const auto deposit = [&](std::size_t segment, double count, double x)
        {
            for (double& v : expected.segment(*p.family, segment))
            {
                v += count;
                count *= x;
            }
        };
        deposit(0, n - 2 * merged - broken - gone, (m - .125) / .875);
        deposit(0, 2 * broken, (.5 * m - .125) / .875);
        deposit(1, merged, 0.);
        check_moments(*p.family, moments(p, endpoint), expected);
        const auto& record = trial.eqmom_source_receipt()->cells[c][bubble_phase]->replay.at(0);
        relative(record->coalescence_count, merged);
        relative(record->breakup_count, broken);
    }
    check_source_balance(p, trial, totals(p, p.flow->state()), n);
}

TEST_F(LowMachEqmomNativeLoop, StepDoublingRetainsChronologicalDisappearance)
{
    constexpr double count = .5, mass = .5, decay = .5 / dt;
    Problem p(grid({0., 1., 2.}), [](Vector) { return Seed{{{count, mass}}, {}, {}, .5, .25}; });
    p.initialize();
    std::vector<std::size_t> correctors;
    auto control = p.reacting(
        [&](const MixtureEqmomContext& ctx)
        {
            correctors.push_back(ctx.stage.corrector);
            EqmomEventBatch batch;
            batch.disappearance = EqmomDisappearanceLaw{
                [](double, std::uint32_t) { return decay; }, {decay, decay}, EqmomPhaseExchange::Dissolved};
            return batch;
        });
    control.eqmom_substep_controls.emplace().relative_tolerance = .01;
    Coupler coupler(p.flow, control);
    const auto trial = coupler.preview(dt);
    for (std::size_t c = 0; c < trial.state().cells.size(); ++c)
    {
        const auto& receipt = *trial.eqmom_source_receipt()->cells[c][bubble_phase];
        EXPECT_GT(receipt.replay.size(), 2u);
        EXPECT_TRUE(receipt.reused_substep_schedule);
        double clock = 0., analytic_discrete_count = count;
        for (std::size_t j = 0; j < receipt.replay.size(); ++j)
        {
            const auto& substep = *receipt.replay[j];
            relative(substep.start_time_s, clock, dt);
            EXPECT_GT(substep.duration_s, 0.);
            clock += substep.duration_s;
            analytic_discrete_count *= (1. - decay * substep.duration_s);
            if (j > 0)
            {
                EXPECT_GT(substep.substep_id, receipt.replay[j - 1]->substep_id);
                EXPECT_EQ(substep.predecessor_moments.moments, receipt.replay[j - 1]->successor_moments.moments);
            }
        }
        relative(clock, dt);
        const auto& endpoint = trial.state().cells[c];
        relative(*endpoint.phase_numbers[bubble_phase], analytic_discrete_count);
        EXPECT_NEAR(*endpoint.phase_numbers[bubble_phase], count * std::exp(-.5), .012 * count);
        relative(endpoint.phases[liquid_phase].moles[1], .25 + mass * (count - analytic_discrete_count));
    }
    ASSERT_GT(trial.diagnostics().flow.source_evaluations, 1);
    EXPECT_EQ(correctors.size(),
        p.mesh->num_owned_cells() * static_cast<std::size_t>(trial.diagnostics().flow.source_evaluations));
    check_source_balance(p, trial, totals(p, p.flow->state()), count);
}

void check_state_equal(const Flow::State& actual, const Flow::State& expected)
{
    EXPECT_EQ(actual.thermodynamic_pressure, expected.thermodynamic_pressure);
    EXPECT_EQ(actual.time, expected.time);
    ASSERT_EQ(actual.cells.size(), expected.cells.size());
    for (std::size_t i = 0; i < actual.cells.size(); ++i)
    {
        const auto& a = actual.cells[i];
        const auto& e = expected.cells[i];
        EXPECT_EQ(a.phase_numbers, e.phase_numbers);
        EXPECT_EQ(a.mechanical_pressure, e.mechanical_pressure);
        vector_near(a.velocity, e.velocity, 0., 0.);
        EXPECT_EQ(a.eqmom_kinetic_drift_momentum, e.eqmom_kinetic_drift_momentum);
        ASSERT_TRUE(a.eqmom_shape[bubble_phase]);
        ASSERT_TRUE(e.eqmom_shape[bubble_phase]);
        const auto& ashape = *a.eqmom_shape[bubble_phase];
        const auto& eshape = *e.eqmom_shape[bubble_phase];
        EXPECT_EQ(ashape.extra_scalars, eshape.extra_scalars);
        EXPECT_EQ(ashape.omitted_count_segment, eshape.omitted_count_segment);
        EXPECT_EQ(ashape.omitted_mass_moment_segment, eshape.omitted_mass_moment_segment);
        for (std::size_t p = 0; p < a.phases.size(); ++p)
        {
            EXPECT_EQ(a.phases[p].moles, e.phases[p].moles);
            EXPECT_EQ(a.phases[p].internal_energy, e.phases[p].internal_energy);
            EXPECT_EQ(a.phases[p].absolute_pressure, e.phases[p].absolute_pressure);
            EXPECT_EQ(a.phases[p].temperature, e.phases[p].temperature);
        }
    }
}

TEST_F(LowMachEqmomNativeLoop, DonorOverdrawAndCompetingLawsRejectWithoutMutation)
{
    for (const bool overdraw : {false, true})
    {
        SCOPED_TRACE(overdraw);
        Problem p(grid({0., 1., 2.}), [](Vector) { return Seed{{{.25, .5}}, {}, {}, .5, .0625}; });
        p.initialize();
        const auto saved = p.flow->state();
        Coupler coupler(
            p.flow, p.reacting(
                        [&](const MixtureEqmomContext& ctx)
                        {
                            if (p.mesh->cell_centroid(static_cast<LO>(ctx.owned_cell)).z > 1.)
                                return EqmomEventBatch{};
                            if (overdraw)
                                return beta_birth(ctx); // Requires .125 mol, twice the available dissolved stock.
                            auto batch = dissolving_film(ctx);
                            batch.growth.emplace().rate = [](double, std::uint32_t, double) { return .125; };
                            batch.film->values = [](const EqmomSecondaryPoint&, std::uint32_t)
                            {
                                ADD_FAILURE() << "Competing event laws must reject before evaluating the film.";
                                return EqmomFilmValues{};
                            };
                            return batch;
                        }));
        EXPECT_THROW((void) coupler.preview(dt), std::exception);
        check_state_equal(p.flow->state(), saved);
        EXPECT_EQ(p.flow->state().revision, saved.revision);
    }
}

void check_seeded_collision_replay(const EqmomThermalReplayConfig& config, const EqmomCellThermalInput& input,
    double pressure, const EqmomThermalReplayEvaluation& original)
{
    const auto first_merger = [](const auto& materials)
    { return std::ranges::find(materials, EqmomAllocationKind::Coalescence, &EqmomMaterialReplayReceipt::kind); };
    const auto it = first_merger(original.materials);
    ASSERT_NE(it, original.materials.end());
    const auto& merger = *it;
    ASSERT_EQ(merger.donors.size(), 2u);
    const double seed = merger.donors.front().node.absolute_pressure_pa;
    auto seeded = config;
    seeded.branch.pressure_seed_pa = seed;
    const auto replay = evaluate_eqmom_thermal_replay(seeded, input, pressure);
    const auto seeded_it = first_merger(replay.materials);
    ASSERT_NE(seeded_it, replay.materials.end());
    const auto& first = *seeded_it;
    ASSERT_LT(first.substep, replay.anchors.size());
    ASSERT_EQ(first.donors.size(), 2u);
    ASSERT_EQ(first.products.size(), 1u);
    for (const auto* gas : {&first.donors[0], &first.donors[1], &first.products[0]})
    {
        const auto& node = gas->node;
        const double temperature = replay.anchors[first.substep].temperature_K;
        const double volume = sphere_volume(node.mass_kg, temperature, pressure, tension);
        const double q = node.mass_kg * temperature / volume;
        relative(node.absolute_pressure_pa, q, 0., 1e-13);
        relative(node.point.density, node.mass_kg / volume, 0., 1e-13);
        relative(node.dp_a_dp_l, 1. / (1. - (q - pressure) / (3. * q)), 0., 1e-13);
        EXPECT_EQ(node.point.fugacities, (std::vector<double>{0., node.absolute_pressure_pa, 0.}));
    }
    relative(first.donors[0].node.absolute_pressure_pa, seed, 0., 1e-13);
    EXPECT_EQ(first.donors[1].node.absolute_pressure_pa, first.donors[0].node.absolute_pressure_pa);
    EXPECT_LT(first.products[0].node.absolute_pressure_pa, seed);
    relative(replay.final.total_volume_m3, original.final.total_volume_m3, 0., 1e-13);
}

void check_reexpanded_outlet_replay(const EqmomThermalReplayConfig& config, EqmomCellThermalInput input,
    double pressure, const EqmomThermalReplayEvaluation& compact)
{
    std::vector<std::shared_ptr<const EqmomSubstepReplayRecord>> expanded;
    bool compact_outlet = false;
    const double lower = config.schema.segments().front().lower_mass_kg;
    for (const auto& step : input.substeps)
    {
        const auto* tape = eqmom_join_detail::native_replay(step);
        if (!tape)
        {
            expanded.push_back(step);
            continue;
        }
        auto raw = std::make_shared<EqmomSubstepReplayRecord>(*step);
        raw->allocations.clear();
        tape->visit(config.schema, *step, [&](const auto& a) { raw->allocations.push_back(a); }, false);
        const auto tail = std::span(step->allocations).last(tape->tail);
        raw->allocations.insert(raw->allocations.end(), tail.begin(), tail.end());
        for (std::size_t i = 1; i < raw->allocations.size(); ++i)
        {
            const auto& terminal = raw->allocations[i];
            if (terminal.kind != EqmomAllocationKind::LowerOutlet)
                continue;
            compact_outlet = true;
            const auto& film = raw->allocations[i - 1];
            EXPECT_EQ(film.kind, EqmomAllocationKind::Film);
            EXPECT_EQ(film.product_mass_kg, lower);
            EXPECT_EQ(terminal.donor_mass_kg, lower);
            EXPECT_EQ(terminal.count, film.count);
        }
        expanded.push_back(std::move(raw));
    }
    ASSERT_TRUE(compact_outlet);
    input.substeps = expanded;
    const auto raw = evaluate_eqmom_thermal_replay(config, input, pressure);
    EXPECT_EQ(raw.final.temperature_K, compact.final.temperature_K);
    EXPECT_EQ(raw.final.total_volume_m3, compact.final.total_volume_m3);
    EXPECT_EQ(raw.final.total_internal_energy_J, compact.final.total_internal_energy_J);
    EXPECT_EQ(raw.final.compressibility_m3_per_Pa, compact.final.compressibility_m3_per_Pa);
    EXPECT_EQ(raw.final.phases[0].moles, compact.final.phases[0].moles);
    EXPECT_EQ(raw.external_energy_J, compact.external_energy_J);
    EXPECT_EQ(raw.external_energy_pressure_tangent, compact.external_energy_pressure_tangent);
    ASSERT_FALSE(compact.disappearances.empty());
    ASSERT_EQ(raw.disappearances.size(), compact.disappearances.size());
    for (std::size_t i = 0; i < raw.disappearances.size(); ++i)
    {
        const auto& a = raw.disappearances[i];
        const auto& b = compact.disappearances[i];
        EXPECT_EQ(a.mass_kg, lower);
        EXPECT_EQ(a.mass_kg, b.mass_kg);
        EXPECT_EQ(a.count, b.count);
        EXPECT_EQ(a.recipient_energy_J, b.recipient_energy_J);
        EXPECT_EQ(a.recipient_energy_pressure_tangent, b.recipient_energy_pressure_tangent);
    }
    ASSERT_EQ(raw.materials.size(), compact.materials.size());
    for (std::size_t i = 0; i < raw.materials.size(); ++i)
    {
        const auto& a = raw.materials[i];
        const auto& b = compact.materials[i];
        EXPECT_EQ(a.kind, b.kind);
        EXPECT_EQ(a.family_mole_change, b.family_mole_change);
        EXPECT_EQ(a.family_energy_J, b.family_energy_J);
        EXPECT_EQ(a.family_energy_pressure_tangent, b.family_energy_pressure_tangent);
    }
}

void check_capillary_replay(
    const Problem& p, const Coupler::Trial& trial, bool check_seed = false, bool check_outlet_expansion = false)
{
    const auto& batch = *trial.eqmom_source_receipt();
    const std::array counterpart{
        EqmomThermalCounterpartBinding{EqmomPhaseExchange::Dissolved, 0, p.liquid_enthalpy.get()}};
    const EqmomThermalReplayConfig config{*p.family, *p.gas, *p.surface, *p.gas_enthalpy, counterpart, {},
        p.options.eqmom_model.capillary_branch, p.options.eqmom_model.capillary_domain};
    double local_work = 0.;
    for (std::size_t c = 0; c < trial.state().cells.size(); ++c)
    {
        const auto& record = *batch.cells[c][bubble_phase];
        const auto& transport = trial.transport_snapshot().cells[c];
        const auto& endpoint = trial.state().cells[c];
        const auto& gas = endpoint.phases[bubble_phase];
        const double pressure = endpoint.phases[carrier_phase].absolute_pressure;
        const std::array others{PhaseThermalState{p.liquid, batch.pre_eqmom_moles[c][liquid_phase]},
            PhaseThermalState{p.gas, batch.pre_eqmom_moles[c][carrier_phase]}};
        const auto stock = [](const auto& input)
        { return EqmomFrozenThermalStock{input.population.number, input.moles, input.moments, input.quadrature}; };
        double advected_energy = 0., work_volume = 0.;
        for (const auto& phase : transport.phases)
        {
            advected_energy += phase.internal_energy;
            work_volume += phase.advected_material_volume;
        }
        const EqmomCellThermalInput input{stock(record.predecessor), stock(record.successor), others, record.replay,
            advected_energy, work_volume, {}};
        const auto expected = evaluate_eqmom_thermal_replay(config, input, pressure);
        if (check_seed)
            check_seeded_collision_replay(config, input, pressure, expected);
        if (check_outlet_expansion)
            check_reexpanded_outlet_replay(config, input, pressure, expected);
        EXPECT_EQ(expected.anchors.size(), record.replay.size());
        for (std::size_t j = 0; j < std::min(expected.anchors.size(), record.replay.size()); ++j)
        {
            EXPECT_EQ(expected.anchors[j].step_id, record.replay[j]->step_id);
            EXPECT_EQ(expected.anchors[j].substep_id, record.replay[j]->substep_id);
        }
        std::vector<double> replayed_coalescence(record.replay.size()), replayed_breakup(record.replay.size());
        for (const auto& material : expected.materials)
        {
            using enum EqmomAllocationKind;
            if (material.kind == Coalescence || material.kind == Breakup)
            {
                SCOPED_TRACE(
                    testing::Message() << "substep " << material.substep << " allocation " << material.allocation);
                const bool merger = material.kind == Coalescence;
                EXPECT_EQ(material.donors.size(), merger ? 2u : 1u);
                EXPECT_EQ(material.products.size(), merger ? 1u : 2u);
                EXPECT_FALSE(material.counterpart);
                EXPECT_TRUE(material.family_mole_change.empty());
                EXPECT_EQ(material.family_energy_J, 0.);
                EXPECT_EQ(material.counterpart_energy_J, 0.);
                EXPECT_LT(material.substep, expected.anchors.size());
                EXPECT_LT(material.substep, record.replay.size());
                if (material.donors.empty() || material.substep >= expected.anchors.size() ||
                    material.substep >= record.replay.size())
                    continue;
                const double count = material.donors.front().node.count;
                EXPECT_GT(count, 0.);
                (merger ? replayed_coalescence : replayed_breakup)[material.substep] += count;
                const double temperature = expected.anchors[material.substep].temperature_K;
                const auto total_kg = [&](const std::vector<EqmomGasReplayPoint>& points)
                {
                    double kg = 0.;
                    for (const auto& point : points)
                    {
                        const auto& node = point.node;
                        EXPECT_EQ(node.count, count);
                        EXPECT_GT(node.mass_kg, 0.);
                        EXPECT_GT(node.absolute_pressure_pa, pressure);
                        relative(node.volume_m3, sphere_volume(node.mass_kg, temperature, pressure, tension));
                        kg += node.count * node.mass_kg;
                    }
                    return kg;
                };
                relative(total_kg(material.products), total_kg(material.donors), 0., 1e-13);
            }
        }
        for (std::size_t j = 0; j < record.replay.size(); ++j)
        {
            SCOPED_TRACE(j);
            relative(replayed_coalescence[j], record.replay[j]->coalescence_count);
            relative(replayed_breakup[j], record.replay[j]->breakup_count);
        }
        const auto& final = expected.final;
        relative(final.total_volume_m3, trial.transport_snapshot().new_control_volumes[c]);
        relative(endpoint.phases[liquid_phase].temperature, final.temperature_K);
        relative(endpoint.phases[carrier_phase].temperature, final.temperature_K);
        if (record.successor.population.number > 0.)
            relative(gas.temperature, final.temperature_K);
        else
            EXPECT_EQ(gas.temperature, 0.);
        relative(gas.internal_energy, final.family.total_internal_energy_J, heat_capacity * gas.moles[1]);
        relative(endpoint.phases[liquid_phase].internal_energy, final.phases[0].internal_energy, heat_capacity);
        relative(endpoint.phases[carrier_phase].internal_energy, final.phases[1].internal_energy, heat_capacity);
        EXPECT_EQ(expected.external_energy_J, 0.);
        const double eps = 1e-5 * pressure;
        const auto plus = evaluate_eqmom_thermal_replay(config, input, pressure + eps);
        const auto minus = evaluate_eqmom_thermal_replay(config, input, pressure - eps);
        const double finite_difference = (plus.final.total_volume_m3 - minus.final.total_volume_m3) / (2 * eps);
        EXPECT_GT(final.compressibility_m3_per_Pa, 0.);
        relative(-final.compressibility_m3_per_Pa, finite_difference, 0., 2e-7);
        if (record.successor.population.number > 0.)
            EXPECT_LT(final.family.total_volume_m3, gas.moles[1] * gas.temperature / pressure);
        local_work += -pressure * (final.total_volume_m3 - work_volume);
    }
    relative(trial.diagnostics().flow.pressure_work, sum(*p.mesh, local_work),
        sum(*p.mesh, static_cast<double>(p.mesh->num_owned_cells())) * initial_pressure);
}

void check_combined_source_replay(const Problem& p, const Coupler::Trial& trial, bool adaptive, double coalescence_rate,
    double breakup_rate, double& local_count_change)
{
    using enum EqmomAllocationKind;
    const std::array stages{
        EqmomReplayStage::FirstCollision, EqmomReplayStage::FilmAndBirths, EqmomReplayStage::LastCollision};
    ASSERT_TRUE(trial.eqmom_source_receipt());
    const auto& source = *trial.eqmom_source_receipt();
    for (std::size_t c = 0; c < source.cells.size(); ++c)
    {
        SCOPED_TRACE(c);
        ASSERT_TRUE(source.cells[c][bubble_phase]);
        const auto& receipt = *source.cells[c][bubble_phase];
        const auto& records = receipt.replay;
        EXPECT_EQ(receipt.reused_substep_schedule, adaptive);
        ASSERT_FALSE(records.empty());
        ASSERT_EQ(records.size() % 3, 0u);
        if (adaptive)
            EXPECT_GT(records.size(), 6u);
        else
            EXPECT_EQ(records.size(), 3u);
        const double volume = trial.transport_snapshot().new_control_volumes[c];
        double clock = 0., count_change = 0., film_uptake = 0., born_count = 0.;
        for (std::size_t j = 0; j < records.size(); ++j)
        {
            SCOPED_TRACE(j);
            const auto& stage = *records[j];
            if (j > 0)
                EXPECT_EQ(stage.predecessor_moments.moments, records[j - 1]->successor_moments.moments);
            const auto& film = *records[j / stages.size() * stages.size() + 1];
            EXPECT_EQ(stage.stage, stages[j % 3]);
            EXPECT_EQ(stage.substep_id, film.substep_id);
            EXPECT_EQ(stage.step_id, film.step_id);
            const double n = stage.predecessor_moments.moments[0];
            double delta = 0., transferred_mass = 0.;
            if (j % 3 == 1)
            {
                ASSERT_TRUE(stage.dissolved_film);
                EXPECT_EQ(stage.dissolved_film->species, dissolved_species);
                EXPECT_EQ(stage.coalescence_count, 0.);
                EXPECT_EQ(stage.breakup_count, 0.);
                double uptake = 0.;
                for (const auto& allocation : stage.allocations)
                {
                    ASSERT_TRUE(allocation.counterpart);
                    const auto* phase = std::get_if<EqmomPhaseExchange>(&*allocation.counterpart);
                    ASSERT_NE(phase, nullptr);
                    EXPECT_EQ(*phase, EqmomPhaseExchange::Dissolved);
                    ASSERT_EQ(allocation.family_mole_change.size(), p.catalog->species().size());
                    if (allocation.kind == Birth)
                    {
                        EXPECT_EQ(allocation.product_mass_kg, combined_birth_mass);
                        delta += allocation.count;
                    }
                    else
                    {
                        EXPECT_EQ(allocation.kind, Film);
                        EXPECT_GT(allocation.product_mass_kg, allocation.donor_mass_kg);
                        uptake += allocation.family_mole_change[1];
                    }
                }
                relative(delta, combined_birth_rate * stage.duration_s);
                EXPECT_GT(uptake, 0.);
                film_uptake += uptake;
                born_count += delta;
                transferred_mass = uptake + delta * combined_birth_mass;
            }
            else
            {
                EXPECT_FALSE(stage.dissolved_film);
                EXPECT_EQ(stage.allocations.capacity(), 0u);
                relative(stage.duration_s, .5 * film.duration_s);
                relative(stage.start_time_s, clock + (j % 3 == 2 ? stage.duration_s : 0.), dt);
                // In one C/B leg, unordered collisions scale with n^2 and breakups with n.
                // SSPRK2 averages the rates at the predecessor and the Euler predictor.
                const double collision_factor = .5 * coalescence_rate * stage.duration_s / volume;
                const double breakup_factor = breakup_rate * stage.duration_s;
                const double predicted = n - collision_factor * n * n + breakup_factor * n;
                relative(stage.coalescence_count, .5 * collision_factor * (n * n + predicted * predicted));
                relative(stage.breakup_count, .5 * breakup_factor * (n + predicted));
                EXPECT_GT(stage.coalescence_count, 0.);
                if (breakup_rate > 0.)
                    EXPECT_GT(stage.breakup_count, 0.);
                delta = stage.breakup_count - stage.coalescence_count;
                if (j % 3 == 0 && j > 0)
                    EXPECT_GT(stage.substep_id, records[j - 1]->substep_id);
            }
            relative(stage.successor_moments.moments[0], n + delta);
            relative(stage.successor_moments.moments[1], stage.predecessor_moments.moments[1] + transferred_mass);
            count_change += delta;
            if (j % 3 == 2)
            {
                relative(film.start_time_s, clock, dt);
                clock += film.duration_s;
            }
        }
        relative(clock, dt);
        relative(receipt.births, combined_birth_rate * dt);
        relative(receipt.count_change, count_change);
        EXPECT_EQ(receipt.deaths, 0.);
        const double exchange = film_uptake + born_count * combined_birth_mass;
        relative(receipt.successor.moles[1] - receipt.predecessor.moles[1], exchange);
        relative(source.pre_eqmom_moles[c][liquid_phase][1] - source.final_moles[c][liquid_phase][1], exchange);
        local_count_change += count_change;
    }
}

TEST_F(LowMachEqmomNativeLoop, HardCutFilmLossRetainsItsDonorWhenTheFinalMassRoundsBack)
{
    auto p = combined_capillary_problem(grid({0., 1., 2.}));
    p.initialize();
    Coupler coupling(p.flow, p.reacting(
                                 [](const MixtureEqmomContext& ctx)
                                 {
                                     EqmomEventBatch batch;
                                     batch.lower_outlet = EqmomPhaseExchange::Dissolved;
                                     batch.film = EqmomImplicitFilm{dissolved_species, ctx.phase_volumes[liquid_phase],
                                         [](const EqmomSecondaryPoint&, std::uint32_t)
                                         { return EqmomFilmValues{0x1p-56, 1., 8.}; }};
                                     return batch;
                                 }));
    const auto trial = coupling.preview(dt);
    ASSERT_TRUE(trial.eqmom_source_receipt());
    check_capillary_replay(p, trial);
    for (const auto& row : trial.eqmom_source_receipt()->cells)
    {
        const auto& receipt = row[bubble_phase].value();
        ASSERT_EQ(receipt.replay.size(), 1u);
        const auto& stage = *receipt.replay.front();
        ASSERT_TRUE(stage.dissolved_film);
        ASSERT_FALSE(stage.dissolved_film->grouped_material);
        ASSERT_EQ(stage.allocations.size(), 1u);
        const auto& film = stage.allocations.front();
        ASSERT_EQ(film.kind, EqmomAllocationKind::Film);
        EXPECT_EQ(film.donor_mass_kg, film.product_mass_kg);
        EXPECT_LT(film.family_mole_change.at(1), 0.);
    }
}

TEST_F(LowMachEqmomNativeLoop, CompactCollisionStillChecksMergedGasAndRollsBack)
{
    auto p = combined_capillary_problem(grid({0., 1., 2.}));
    p.initialize();
    const auto saved = p.flow->state();
    // Two identical half-kilogram donors produce a one-kilogram bubble. Its
    // Laplace pressure differs from the donor pressure at the initial anchor.
    constexpr double product_mass = 1.;
    const double product_pressure = product_mass * initial_temperature /
                                    sphere_volume(product_mass, initial_temperature, initial_pressure, tension);
    bool seen_product = false;
    const auto law = p.gas_enthalpy;
    p.gas_enthalpy = std::make_shared<const PartialMolarEnthalpyLaw>(PartialMolarEnthalpyLaw{law->metadata, law->bounds,
        [law, product_pressure, &seen_product](double temperature, double pressure, std::span<const double> fractions)
        {
            auto point = law->evaluate(temperature, pressure, fractions);
            if (std::abs(pressure - product_pressure) <= 1e-10 * product_pressure)
            {
                seen_product = true;
                point.value[1] += 1.; // Break the intrinsic enthalpy identity only for the product.
            }
            return point;
        }});
    Coupler coupling(p.flow, p.reacting(combined_capillary_events));
    EXPECT_THROW((void) coupling.preview(dt), std::exception);
    EXPECT_GT(sum(*p.mesh, int(seen_product)), 0);
    check_state_equal(p.flow->state(), saved);
    EXPECT_EQ(p.flow->state().revision, saved.revision);
}

TEST_F(LowMachEqmomNativeLoop, CompactDissolvedOutletMatchesExpandedReplayAndSurvivesRollback)
{
    using enum EqmomCoordinateKind;
    using enum EqmomKernelKind;
    constexpr double lower = .125, count = .25;
    const auto sections = make_eqmom_overlapping_segments({lower, 4., Beta, 1, 6, 0, CubeRootPhysicalMass},
        {4., infinity, ShiftedGamma, 2, 5, 1, CubeRootPhysicalMass}, .6);
    Problem p(
        grid({0., 1., 2.}), [](Vector) { return Seed{{{count, 1.}}, {}, {}, .5, .25}; }, Scheme::NativeImplicit, false,
        true, sections, native_beta1_test::versions);
    p.initialize();
    bool reject = false, saw_failure = false;
    auto controls = p.reacting(
        [&](const MixtureEqmomContext& ctx)
        {
            if (reject && p.mesh->cell_centroid(static_cast<LO>(ctx.owned_cell)).z < 1.)
            {
                saw_failure = true;
                throw std::domain_error("Injected dissolved film provider failure");
            }
            auto batch = dissolving_film(ctx);
            batch.collision_measure = EqmomCollisionMeasure::Secondary;
            batch.coalescence.constant = .125;
            return batch;
        });
    Coupler coupling(p.flow, controls);
    const auto saved = p.flow->state();
    const auto checkpoint = coupling.checkpoint();
    const auto retained = coupling.preview(dt);
    ASSERT_TRUE(retained.eqmom_source_receipt());
    check_capillary_replay(p, retained, false, true);
    check_source_balance(p, retained, totals(p, saved), count);
    for (const auto& cell : retained.state().cells)
    {
        EXPECT_EQ(*cell.phase_numbers[bubble_phase], 0.);
        EXPECT_EQ(cell.phases[bubble_phase].moles[1], 0.);
        relative(cell.phases[liquid_phase].moles[1], .25 + count);
    }
    reject = true;
    EXPECT_THROW((void) coupling.preview(dt), std::exception);
    EXPECT_EQ(sum(*p.mesh, static_cast<int>(saw_failure)), 1);
    check_state_equal(p.flow->state(), saved);
    EXPECT_EQ(p.flow->state().revision, saved.revision);
    coupling.commit(retained);
    const auto accepted = p.flow->state();
    coupling.restore(checkpoint);
    check_state_equal(p.flow->state(), saved);
    reject = false;
    const auto retry = coupling.preview(dt);
    coupling.commit(retry);
    check_state_equal(p.flow->state(), accepted);
}

TEST_F(LowMachEqmomNativeLoop, FilmCoalescenceAndBreakupReplayInAcceptedOrder)
{
    for (const bool adaptive : {false, true})
    {
        SCOPED_TRACE(adaptive);
        auto p = combined_capillary_problem(grid({0., 1., 2.}));
        p.initialize();
        EXPECT_EQ(sum(*p.mesh, int(p.mesh->num_owned_cells() == 0)), std::max(0, ranks() - 2));
        auto options = p.reacting(
            [](const MixtureEqmomContext& ctx)
            {
                EXPECT_NE(ctx.capillary, nullptr);
                if (ctx.capillary)
                    EXPECT_GT(ctx.capillary->total_volume_m3, 0.);
                return combined_capillary_events(ctx);
            });
        if (adaptive)
        {
            options.eqmom_substep_controls.emplace().relative_tolerance = 5e-6;
            options.planar_motion = std::make_shared<const MixturePlanarMotionProvider>(MixturePlanarMotionProvider{
                p.mesh, {}, "combined capillary source compression", 1, [](double, double) { return 1.96875; }});
        }
        Coupler coupling(p.flow, options);
        const auto before = totals(p, p.flow->state());
        const auto trial = coupling.preview(dt);
        if (adaptive)
            EXPECT_GT(trial.diagnostics().flow.pressure_work, 0.);
        check_capillary_replay(p, trial, !adaptive);
        check_source_balance(p, trial, before, .5);
        double local_count_change = 0.;
        check_combined_source_replay(p, trial, adaptive, combined_coalescence, combined_breakup, local_count_change);
        relative(trial.diagnostics().population_number_changes.at(bubble_phase), sum(*p.mesh, local_count_change));
    }
}

TEST_F(LowMachEqmomNativeLoop, OverlappingStrangStagesBoundRetainedPacketsAndReplayEveryTransfer)
{
    constexpr auto cube = EqmomCoordinateKind::CubeRootPhysicalMass;
    const auto sections = make_eqmom_overlapping_segments({.125, 4., EqmomKernelKind::Beta, 1, 6, 0, cube},
        {4., infinity, EqmomKernelKind::ShiftedGamma, 2, 5, 1, cube}, .6);
    Problem p(
        grid({0., 1., 2.}), [](Vector) { return Seed{{{.25, 1.}}, {}, {}, .5, .25}; }, Scheme::NativeImplicit, false,
        true, sections, native_beta1_test::versions);
    p.initialize();
    auto options = p.reacting(
        [](const MixtureEqmomContext& ctx)
        {
            EqmomEventBatch batch;
            batch.collision_measure = EqmomCollisionMeasure::Secondary;
            batch.coalescence.constant = .125;
            batch.lower_outlet = EqmomPhaseExchange::Dissolved;
            batch.film = EqmomImplicitFilm{dissolved_species, ctx.phase_volumes[liquid_phase],
                [](const EqmomSecondaryPoint& point, std::uint32_t)
                { return EqmomFilmValues{.03125, point.physical_mass_kg, 0.}; }};
            return batch;
        });
    options.eqmom_substep_controls.emplace().relative_tolerance = .02;
    Coupler coupling(p.flow, options);
    const auto before = totals(p, p.flow->state());
    const auto trial = coupling.preview(dt);
    check_source_balance(p, trial, before, .25);
    check_capillary_replay(p, trial);
    ASSERT_TRUE(trial.eqmom_source_receipt());
    for (const auto& row : trial.eqmom_source_receipt()->cells)
    {
        const auto& receipt = row[bubble_phase].value();
        ASSERT_GE(receipt.replay.size(), 6u);
        ASSERT_EQ(receipt.replay.front()->stage, EqmomReplayStage::FirstCollision);
        ASSERT_FALSE(receipt.replay.front()->dissolved_film);
        // Seeding uses the film species' dissolved stock from before the source sweep.
        constexpr double specific_volume = .25;
        const auto vapor = p.catalog->index(dissolved_species);
        ASSERT_GT(receipt.dissolved_predecessor_moles.at(vapor), 0.);
        const double donor_kg = receipt.dissolved_predecessor_moles[vapor] * p.catalog->species()[vapor].molarMass;
        vented_detail::CoupledStep::GasResponse response;
        response.update_forming(initial_pressure, .125, 1., specific_volume, 1e-15, receipt, *p.catalog);
        relative(response.hinge.slope(0.), specific_volume * donor_kg / initial_pressure, 0., 1e-12);

        // A newly refined onset has a different film partition from
        // the inactive sample. The source jump is not a pressure secant.
        auto refined = receipt;
        refined.reused_substep_schedule = true;
        refined.refinements = 1;
        vented_detail::CoupledStep::GasResponse onset;
        onset.update(initial_pressure + 1., .125, .75, .75 * .28125, 1e-15, false);
        onset.update_forming(initial_pressure, .375, 1., specific_volume, 1e-15, refined, *p.catalog);
        constexpr double marginal = (.25 - .75 * .28125) / .25;
        relative(onset.hinge.slope(0.), marginal * donor_kg / initial_pressure, 0., 1e-12);

        auto without_film = receipt;
        without_film.replay.resize(1);
        vented_detail::CoupledStep::GasResponse no_film;
        no_film.update_forming(initial_pressure, .125, 1., specific_volume, 1e-15, without_film, *p.catalog);
        EXPECT_EQ(no_film.hinge.slope(0.), 0.);

        auto without_predecessor = receipt;
        without_predecessor.predecessor.population.number = 0.;
        vented_detail::CoupledStep::GasResponse no_predecessor;
        no_predecessor.update_forming(
            initial_pressure, .125, 1., specific_volume, 1e-15, without_predecessor, *p.catalog);
        EXPECT_EQ(no_predecessor.hinge.slope(0.), 0.);

        double merged = 0., uptake = 0., forward = 0., kg = 0.;
        for (const auto& stage : receipt.replay)
        {
            if (stage->stage == EqmomReplayStage::FilmAndBirths)
            {
                ASSERT_TRUE(stage->dissolved_film);
                ASSERT_TRUE(stage->dissolved_film->grouped_material);
                ASSERT_EQ(stage->allocations.size(), 1u);
                EXPECT_NE(eqmom_join_detail::native_replay(stage), nullptr);
                forward += stage->crossings.front().forward_count;
                kg += stage->crossings.front().left_incidence.front();
                const auto& exchange = stage->allocations.front();
                EXPECT_EQ(exchange.kind, EqmomAllocationKind::Film);
                EXPECT_GT(exchange.family_mole_change.at(1), 0.);
                uptake += exchange.family_mole_change[1];
            }
            else
            {
                EXPECT_EQ(stage->allocations.capacity(), 0u);
                EXPECT_GT(stage->coalescence_count, 0.);
                merged += stage->coalescence_count;
            }
        }
        const auto transfers = evaluate_eqmom_join_transfers(
            *p.family, receipt.replay, [](std::size_t, double) { return std::array{2., 0., 0.}; });
        ASSERT_EQ(transfers.joins.size(), 1u);
        EXPECT_GT(forward, 0.);
        relative(transfers.joins.front().forward.count, forward);
        relative(transfers.joins.front().forward.mass_kg, kg);
        relative(transfers.joins.front().forward.impulse_kg_m_per_s[0], 2. * kg);
        relative(receipt.successor.population.number, .25 - merged);
        relative(receipt.successor.moles[1], .25 + uptake);
    }
}

TEST_F(LowMachEqmomNativeLoop, PhysicalInteractionFactoryClosesCapillaryReplay)
{
    // A bounded constant interaction diameter makes the rates independent of the unbounded Gamma support.
    // The capillary thermal solver still evaluates each donor and product at its actual mass.
    constexpr double diameter = .01, viscosity = .125, shear = 1., hamaker = 1e-7;
    const EqmomBubbleProperties properties{.rho_l = liquid_density,
        .mu_l = viscosity,
        .sigma = tension,
        .shear_per_s = shear,
        .diameter_m = [](double) { return diameter; },
        .rise_speed_m_per_s = [](double) { return 0.; },
        .maximum_diameter_m = diameter};
    constexpr double capillary_number = viscosity * shear * diameter / (2. * tension);
    constexpr double critical_ca = .8 * capillary_number;
    // There is no rise or turbulence. The prescribed Hamaker value puts this pair at unit shear efficiency.
    constexpr double coalescence_rate = (2. * diameter) * (2. * diameter) * (2. * diameter) * shear / 6.;
    constexpr double active_breakup_rate = shear * .2 * .2;
    for (const auto breakup_model : {EqmomBreakupModel::None, EqmomBreakupModel::CapillaryWeber})
    {
        SCOPED_TRACE(static_cast<int>(breakup_model));
        auto p = combined_capillary_problem(grid({0., 1., 2.}));
        p.initialize();
        EXPECT_EQ(sum(*p.mesh, int(p.mesh->num_owned_cells() == 0)), std::max(0, ranks() - 2));
        auto options = p.reacting(
            [=](const MixtureEqmomContext& ctx)
            {
                EXPECT_NE(ctx.capillary, nullptr);
                auto batch = combined_capillary_events(ctx);
                const std::array counts{ctx.population.number};
                batch.coalescence = make_eqmom_coalescence_law(ctx.family, counts, properties, {.hamaker_J = hamaker});
                batch.breakup = make_eqmom_breakup_law(
                    ctx.family, properties, {.model = breakup_model, .critical_ca = critical_ca});
                return batch;
            });
        Coupler coupling(p.flow, options);
        const auto before = totals(p, p.flow->state());
        const auto trial = coupling.preview(dt);
        check_capillary_replay(p, trial);
        check_source_balance(p, trial, before, .5);
        const double breakup_rate = breakup_model == EqmomBreakupModel::CapillaryWeber ? active_breakup_rate : 0.;
        double local_count_change = 0.;
        check_combined_source_replay(p, trial, false, coalescence_rate, breakup_rate, local_count_change);
        relative(trial.diagnostics().population_number_changes.at(bubble_phase), sum(*p.mesh, local_count_change));
    }
}

TEST_F(LowMachEqmomNativeLoop, UncappedGammaInteractionsReplayAndResume)
{
    constexpr double count = .5, mass = .5, width = .0625;
    Problem p(grid({0., 1., 2.}), [](Vector) { return Seed{{{count, mass}}, {}, {}, .5, .25}; }, Scheme::NativeImplicit,
        false, true, {gamma(0.)});
    EXPECT_EQ(sum(*p.mesh, int(p.mesh->num_owned_cells() == 0)), std::max(0, ranks() - 2));
    p.options.qbmm_eos_law_identities = {
        ThermalLawIdentity{"constant liquid", 1, p.catalog->fingerprint()}, std::nullopt, std::nullopt};

    // Two equal-weight shifted Gamma kernels give the same count and kg as the seed.
    EqmomExpandedMoments raw{std::vector<double>(p.family->total_moment_width())};
    for (double mean : {.375, .625})
    {
        double moment = .5 * count;
        for (std::size_t k = 0; k < raw.moments.size(); ++k)
        {
            raw.moments[k] += moment;
            moment *= mean + width * k;
        }
    }
    const auto inversion = invert_eqmom_moments(*p.family, raw);
    ASSERT_EQ(inversion.segments.at(0).status, EqmomInversionStatus::TwoKernels);
    const auto rule = build_eqmom_quadrature(*p.family, raw, inversion);
    double bubble_volume = 0.;
    for (const auto& point : rule.points)
        bubble_volume +=
            point.weight * sphere_volume(point.physical_mass_kg, initial_temperature, initial_pressure, tension);
    for (std::size_t c = 0; c < p.initial.cells.size(); ++c)
    {
        auto& cell = p.initial.cells[c];
        cell.eqmom_shape[bubble_phase] = eqmom_pack_moments(*p.family, count, cell.phases[bubble_phase].moles, raw);
        const double liquid_volume = .75 / liquid_density;
        const double carrier_volume = p.mesh->cell_volume(static_cast<LO>(c)) - liquid_volume - bubble_volume;
        cell.phases[carrier_phase].moles[2] = carrier_volume * initial_pressure / initial_temperature;
        cell.phases[carrier_phase].internal_energy = cell.phases[carrier_phase].moles[2] * reference_energy;
    }
    p.initialize();

    const auto options = p.reacting(
        [](const MixtureEqmomContext& ctx)
        {
            EXPECT_NE(ctx.capillary, nullptr);
            const double temperature = ctx.phases[bubble_phase].temperature;
            const double pressure = ctx.phases[carrier_phase].absolute_pressure;
            const EqmomBubbleProperties properties{.rho_l = liquid_density,
                .mu_l = .125,
                .sigma = tension,
                .shear_per_s = .125,
                .diameter_m = [=](double kg)
                { return std::cbrt(6. * sphere_volume(kg, temperature, pressure, tension) / std::numbers::pi); },
                .rise_speed_m_per_s = [](double) { return 0.; },
                .maximum_diameter_m = std::nullopt};
            EqmomEventBatch batch;
            batch.collision_measure = EqmomCollisionMeasure::Secondary;
            const std::array counts{ctx.population.number};
            batch.coalescence = make_eqmom_coalescence_law(ctx.family, counts, properties,
                {.model = EqmomCoalescenceModel::MultiMechanismRigidDrainage,
                    .hamaker_J = 1e-7,
                    .measure = EqmomCollisionMeasure::Secondary});
            batch.breakup = make_eqmom_breakup_law(
                ctx.family, properties, {.model = EqmomBreakupModel::CapillaryWeber, .critical_ca = .01});
            batch.lower_outlet = EqmomPhaseExchange::Dissolved;
            batch.film = EqmomImplicitFilm{dissolved_species, ctx.phase_volumes[liquid_phase],
                [](const EqmomSecondaryPoint& point, std::uint32_t)
                { return EqmomFilmValues{.03125, point.physical_mass_kg, 0.}; }};
            return batch;
        });
    Coupler coupling(p.flow, options);
    const auto before = totals(p, p.flow->state());
    const auto trial = coupling.preview(dt);
    ASSERT_TRUE(trial.eqmom_source_receipt());
    check_capillary_replay(p, trial);
    check_source_balance(p, trial, before, count);
    double local_count_change = 0.;
    const auto check_stages = [&](const auto& row)
    {
        ASSERT_TRUE(row[bubble_phase]);
        const auto& receipt = *row[bubble_phase];
        ASSERT_EQ(receipt.replay.size(), 3u);
        const auto& first = *receipt.replay[0];
        const auto& film = *receipt.replay[1];
        const auto& last = *receipt.replay[2];
        EXPECT_EQ(first.stage, EqmomReplayStage::FirstCollision);
        EXPECT_EQ(film.stage, EqmomReplayStage::FilmAndBirths);
        EXPECT_EQ(last.stage, EqmomReplayStage::LastCollision);
        EXPECT_EQ(first.successor_moments, film.predecessor_moments);
        EXPECT_EQ(film.successor_moments, last.predecessor_moments);
        for (const auto* stage : {&first, &last})
        {
            EXPECT_EQ(stage->substep_id, film.substep_id);
            EXPECT_EQ(stage->duration_s, .5 * dt);
            EXPECT_GT(stage->coalescence_count, 0.);
            EXPECT_GT(stage->breakup_count, 0.);
            relative(stage->successor_moments.moments[1], stage->predecessor_moments.moments[1]);
        }
        ASSERT_TRUE(film.dissolved_film);
        EXPECT_EQ(film.duration_s, dt);
        relative(film.successor_moments.moments[0], film.predecessor_moments.moments[0]);
        EXPECT_GT(film.successor_moments.moments[1], film.predecessor_moments.moments[1]);
        const double count_change =
            first.breakup_count + last.breakup_count - first.coalescence_count - last.coalescence_count;
        relative(receipt.successor.population.number, receipt.predecessor.population.number + count_change);
        local_count_change += count_change;
    };
    for (const auto& row : trial.eqmom_source_receipt()->cells)
        check_stages(row);
    relative(trial.diagnostics().population_number_changes.at(bubble_phase), sum(*p.mesh, local_count_change));
    coupling.commit(trial);

    const auto image = coupling.serialize_coupled_restart();
    auto resumed_flow = std::make_shared<Flow>(p.mesh, std::vector{p.liquid, p.gas, p.gas}, p.options);
    resumed_flow->initialize(p.initial);
    Coupler resumed(resumed_flow, options);
    resumed.restore_coupled_restart(image);
    check_state_equal(resumed_flow->state(), p.flow->state());
    (void) resumed.advance(dt);
    (void) coupling.advance(dt);
    using coupled_restart_test::canonical_v14_body;
    EXPECT_EQ(canonical_v14_body(resumed.serialize_coupled_restart()),
        canonical_v14_body(coupling.serialize_coupled_restart()));
}

TEST_F(LowMachEqmomNativeLoop, TwoSectionalFamiliesRetainTheirOwnCaloricScales)
{
    // A stationary one-cell gas mixture. Only the first family has a Laplace jump.
    constexpr double count = .25, mass = .5;
    Problem p(grid({0., 1.}), [](Vector) { return Seed{{{count, mass}}}; }, Scheme::NativeImplicit, false, true);
    auto& role = p.options.phase_roles[carrier_phase];
    role = {Flow::PhaseRole::DispersedGas, "second vapor"};
    const auto second =
        std::make_shared<const EqmomPopulationSchema>(p.catalog, p.catalog->fingerprint(), role.identity, role, 1.,
            std::vector<EqmomMassFraction>{{1, 0.}, {dissolved_species, 1.}, {3, 0.}}, std::vector{beta(), gamma()},
            EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum, EqmomUpperBoundaryPolicy::Unbounded);
    p.options.eqmom_families[carrier_phase] = second;
    const double first_volume = count * sphere_volume(mass, initial_temperature, initial_pressure, tension);
    const double second_mass = (1. - first_volume) * initial_pressure / initial_temperature;
    for (auto& cell : p.initial.cells)
    {
        auto& gas = cell.phases[carrier_phase];
        gas.moles = {0., second_mass, 0.};
        cell.phase_numbers[carrier_phase] = second_mass;
        cell.eqmom_shape[carrier_phase] =
            eqmom_migrate_mass_pivots(*second, second_mass, gas.moles, std::array{QbmmAtom{second_mass, 1.}});
    }
    p.initialize();
    const auto trial = p.flow->preview(dt);
    // Both storage endpoints contribute m T Cv. There are no sources, face transfers or volume changes.
    relative(trial.diagnostics().caloric_energy_scale,
        2. * (count * mass + second_mass) * initial_temperature * heat_capacity);
    relative(trial.state().thermodynamic_pressure, initial_pressure);
    for (const auto& cell : trial.state().cells)
    {
        relative(cell.phases[bubble_phase].internal_energy, count * mass * reference_energy);
        relative(cell.phases[carrier_phase].internal_energy, second_mass * reference_energy);
    }
}

#if defined(__SSE__)
TEST_F(LowMachEqmomNativeLoop, CapillaryPressureCacheObservesSubnormalControls)
{
    struct RestoreControls
    {
        int rounding = std::fegetround();
        unsigned mxcsr = _mm_getcsr();
        ~RestoreControls()
        {
            std::fesetround(rounding);
            _mm_setcsr(mxcsr);
        }
    } restore;
    ASSERT_EQ(std::fesetround(FE_TONEAREST), 0);
    constexpr unsigned ftz = 0x8000u, daz = 0x0040u;
    const auto ieee_mode = _mm_getcsr() & ~(ftz | daz);
    const auto catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{1, "carrier", 1., {{"A", 1.}}, {SpeciesPhase::Dispersed}},
            {2, "trace", 1., {{"B", 1.}}, {SpeciesPhase::Dispersed}}});
    constexpr double temperature = 2., pressure = 0x1p-40;
    constexpr ThermodynamicBounds limits{1., 4., 0x1p-80, 0x1p-38};
    const auto gas = make_ideal_gas_mixture(
        catalog, {{2., temperature, 0.}, {2., temperature, 0.}}, limits, EnergyConvention::IncludesFormationEnergy, 1.);
    const std::array fractions{1., std::nextafter(0x1p-1000, 1.)};
    const auto flat = make_constant_surface_tension_law(0.);
    constexpr auto basis = QbmmCapillaryEnergyBasis::MechanicalGasInternalEnergy;

    _mm_setcsr(ieee_mode);
    qbmm_capillary_detail::CapillaryGasSamples warmed(*gas, fractions, temperature);
    const auto curved = make_constant_surface_tension_law(pressure);
    ASSERT_GT(warmed.solve(curved, .5, 1., pressure, {}, basis, nullptr).absolute_pressure_pa, pressure);
    // The new upper bound misses the warmed upper slot. It is an uncached
    // positive-tension pressure trial and its trace fugacity rounds to zero.
    constexpr double clipped_carrier = 0x1p-78;
    QbmmCapillaryBranchOptions clipped;
    clipped.internal_pressure_interval = CaloricPressureInterval{clipped_carrier, 0x1p-76};
    const auto expect_fugacity_rejection = [](auto evaluate)
    {
        try
        {
            (void) evaluate();
            ADD_FAILURE() << "An unrepresentable trace fugacity was admitted.";
        }
        catch (const std::invalid_argument& error)
        {
            EXPECT_STREQ(error.what(), "Mixture fugacity is invalid.");
        }
    };
    expect_fugacity_rejection([&]
        { return solve_qbmm_capillary_node(*gas, fractions, curved, .5, 1., temperature, clipped_carrier, clipped); });
    expect_fugacity_rejection([&] { return warmed.solve(curved, .5, 1., clipped_carrier, clipped, basis, nullptr); });

    for (const auto control : {ftz, daz})
    {
        _mm_setcsr(ieee_mode);
        qbmm_capillary_detail::CapillaryGasSamples samples(*gas, fractions, temperature);
        const auto first = samples.solve(flat, .5, 1., pressure, {}, basis, nullptr);
        ASSERT_EQ(first.point.fugacities.at(1), 0x1p-1040);

        const SurfaceTensionLaw switch_mode("subnormal controls", 1, 1., 4., true,
            [control](double)
            {
                _mm_setcsr(_mm_getcsr() | control);
                return SurfaceTensionPoint{};
            });
        EXPECT_THROW((void) samples.solve(switch_mode, .5, 1., pressure, {}, basis, nullptr), std::invalid_argument);
        EXPECT_EQ(std::fegetround(), FE_TONEAREST);
    }
}
#endif

TEST_F(LowMachEqmomNativeLoop, PreparedRuleRechecksAfterRoundingModeChanges)
{
    struct RestoreRounding
    {
        int saved = std::fegetround();
#if defined(__SSE__)
        unsigned mxcsr = _mm_getcsr();
#endif
        ~RestoreRounding()
        {
            std::fesetround(saved);
#if defined(__SSE__)
            _mm_setcsr(mxcsr);
#endif
        }
    } restore;
    ASSERT_EQ(std::fesetround(FE_TONEAREST), 0);
#if defined(__SSE__)
    _mm_setcsr(_mm_getcsr() & ~0x8040u);
#endif
    const auto catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{1, "test gas", 1., {{"G", 1.}}, {SpeciesPhase::Dispersed}}});
    const auto gas = make_ideal_gas_mixture(catalog, {{2., initial_temperature, 0.}}, bounds);
    const EqmomPopulationSchema schema(catalog, catalog->fingerprint(), family_name, roles[bubble_phase], 1., {{1, 1.}},
        {beta(), gamma()}, EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum);
    const auto law = make_constant_surface_tension_law(0.);
    constexpr double count = .25;
    const std::array moles{.125};
    const auto shape = eqmom_initialize_monodisperse(schema, count, moles);
    const auto moments = eqmom_unpack_moments(schema, count, moles, shape);
    auto rule = build_eqmom_quadrature(schema, moments, invert_eqmom_moments(schema, moments));
    const int construction_mode = detail::floating_point_mode();
    const EqmomFrozenThermalStock stock{count, moles, moments, rule};
    ASSERT_FALSE(rule.points.empty());

    ASSERT_EQ(std::fesetround(FE_UPWARD), 0);
    const auto sample = [&]
    {
        return eqmom_thermal_detail::sample_eqmom_capillary_family(schema, stock, *gas, law, initial_temperature,
            initial_pressure, {}, {}, QbmmCapillaryEnergyBasis::MechanicalGasInternalEnergy, construction_mode);
    };
    const auto expected = solve_eqmom_capillary_family(
        schema, count, moles, moments, rule, *gas, law, initial_temperature, initial_pressure);
    EXPECT_EQ(sample().total_volume_m3, expected.total_volume_m3);
    rule.points.front().weight *= .5;
    EXPECT_THROW((void) sample(), std::invalid_argument);
#if defined(__SSE__)
    ASSERT_EQ(std::fesetround(FE_TONEAREST), 0);
    const unsigned mxcsr = _mm_getcsr();
    for (const unsigned control : {0x8000u, 0x0040u})
    {
        _mm_setcsr(mxcsr | control);
        EXPECT_EQ(std::fegetround(), FE_TONEAREST);
        EXPECT_THROW((void) sample(), std::invalid_argument);
    }
    _mm_setcsr(mxcsr);
#endif
}

TEST_F(LowMachEqmomNativeLoop, FinalGasViscositySurvivesARestoredRoundingMode)
{
    struct RestoreRounding
    {
        int mode = std::fegetround();
        ~RestoreRounding()
        {
            if (mode >= 0)
                (void) std::fesetround(mode);
        }
    } original_rounding;
    ASSERT_EQ(std::fesetround(FE_UPWARD), 0);
    ASSERT_EQ(std::fesetround(FE_TONEAREST), 0);

    constexpr double count = .625, mass = .4;
    const auto catalog = std::make_shared<const SpeciesCatalog>(std::vector<SpeciesDefinition>{
        {1, "test species", 1., {{"G", 1.}}, {SpeciesPhase::Liquid, SpeciesPhase::Dispersed}}});
    const auto gas = make_ideal_gas_mixture(catalog, {{2., initial_temperature, 0.}}, bounds,
        EnergyConvention::IncludesFormationEnergy, 1.,
        [](double, double, std::span<const double>)
        {
            (void) std::fesetround(FE_UPWARD);
            return std::pair{1., 1.};
        });
    const auto liquid = std::make_shared<const MixtureThermodynamics>(catalog, bounds, EOSKind::Liquid,
        [](double temperature, double pressure, std::span<const double>)
        {
            (void) std::fesetround(FE_TONEAREST);
            const double energy = temperature - initial_temperature;
            return MixtureThermodynamicPoint{1., energy, energy + pressure, 1., 0., 0., 0., {pressure}, {}, 1., 1.};
        });
    const auto schema = std::make_shared<const EqmomPopulationSchema>(catalog, catalog->fingerprint(), family_name,
        roles[bubble_phase], 1., std::vector<EqmomMassFraction>{{1, 1.}}, std::vector{beta(0., 1., 1), gamma()},
        EqmomLowerBoundaryPolicy::OpenZero, EqmomUpperBoundaryPolicy::Unbounded);
    Flow::Options options;
    options.eqmom_families = {nullptr, schema};
    Flow::CellState cell;
    cell.phases = {{liquid, {.9375}, initial_pressure, 0., initial_temperature},
        {gas, {.25}, initial_pressure, 0., initial_temperature}};
    cell.phase_numbers = {std::nullopt, count};
    EqmomExpandedMoments moments{std::vector<double>(schema->total_moment_width())};
    double moment = count;
    for (double& order : moments.segment(*schema, 0))
    {
        order = moment;
        moment *= mass;
    }
    cell.eqmom_shape = {std::nullopt, eqmom_pack_moments(*schema, count, cell.phases[bubble_phase].moles, moments)};

    // The gas rounds its count-volume product upward. The liquid restores nearest before the endpoint uses it.
    const auto recovered =
        eqmom_native_detail::recover_work(cell, options, nullptr, 0, std::array{.9375, .0625}, initial_pressure);
    ASSERT_EQ(std::fesetround(FE_TONEAREST), 0);
    const auto canonical = eqmom_native_detail::sample_accepted_phase(recovered.cell, options, bubble_phase);
    EXPECT_EQ(canonical.viscosity, 1.);
    EXPECT_EQ(recovered.viscosities.at(bubble_phase), canonical.viscosity);
}

TEST_F(LowMachEqmomNativeLoop, ActiveCapillaryReplayClosesFixedAndMovingPressureRoots)
{
    for (const bool planar : {false, true})
    {
        SCOPED_TRACE(planar ? "closed prescribed planar" : "fixed");
        Problem p(
            grid({0., 1., 2.}), [](Vector) { return Seed{.liquid_moles = .5, .dissolved_moles = .25}; },
            Scheme::NativeImplicit, false, true);
        p.initialize();
        int source_calls = 0;
        auto controls = p.reacting(
            [&](const MixtureEqmomContext& ctx)
            {
                ++source_calls;
                EXPECT_GT(ctx.phase_volumes[liquid_phase], 0.);
                EXPECT_EQ(ctx.capillary != nullptr, ctx.population.number > 0.);
                return ctx.accepted_time == 0. ? beta_birth(ctx) : dissolving_film(ctx);
            });
        if (planar)
            controls.planar_motion = std::make_shared<const MixturePlanarMotionProvider>(
                MixturePlanarMotionProvider{p.mesh, {}, "closed compression then expansion", 1,
                    [](double time, double) { return time == 0. ? 1.96875 : 2.015625; }});
        Coupler coupler(p.flow, controls);
        for (std::size_t step = 0; step < 2; ++step)
        {
            SCOPED_TRACE(step);
            const auto before = totals(p, p.flow->state());
            const auto old_epoch = p.mesh->geometry_epoch();
            source_calls = 0;
            const auto trial = coupler.preview(dt);
            EXPECT_EQ(p.mesh->geometry_epoch(), old_epoch);
            EXPECT_EQ(source_calls,
                trial.diagnostics().flow.source_evaluations * static_cast<int>(p.mesh->num_owned_cells()));
            if (planar && step == 0)
                EXPECT_GT(trial.diagnostics().flow.pressure_work, 0.);
            if (planar && step == 1)
                EXPECT_LT(trial.diagnostics().flow.pressure_work, 0.);
            check_capillary_replay(p, trial);
            check_source_balance(p, trial, before, 2. * dt);
            const int calls = source_calls;
            coupler.commit(trial);
            EXPECT_EQ(source_calls, calls);
        }
    }
}

TEST_F(LowMachEqmomNativeLoop, PrescribedPlanarPhysicalWallsCloseCapillaryMomentumAndMaterial)
{
    Problem p(
        grid({0., 1., 2.}), [](Vector) { return Seed{{{.25, .125}}, {}, {}, .5, .25}; }, Scheme::NativeImplicit, false,
        true);
    p.options.wall_momentum.policy = Flow::WallMomentumPolicy::PhysicalViscousWalls;
    for (const auto* patch : {"xmin", "xmax", "ymin", "ymax", "zmin", "zmax"})
        p.options.wall_momentum.patches[patch] = {};
    p.options.wall_momentum.patches["zmax"].condition = Flow::WallVelocityCondition::MovingCapNoSlip;
    p.options.wall_momentum.patches["ymax"] = {Flow::WallVelocityCondition::PrescribedTangentialWall, {.125, 0., 0.}};
    p.options.mixture_dynamic_viscosity = [](auto, auto) { return .05; };
    p.initialize();
    const auto before = totals(p, p.flow->state());
    Flow::PlanarMotion motion(p.mesh);
    const auto trial = p.flow->preview_ale(dt, motion, 2.015625);
    const auto& diagnostics = trial.diagnostics();
    EXPECT_GT(diagnostics.wall_viscous_impulse.x, 0.);
    EXPECT_GT(diagnostics.moving_wall_viscous_work_J, 0.);
    EXPECT_LT(diagnostics.pressure_work, 0.);
    const auto after = totals(p, trial.state());
    check_budget(before, after, diagnostics);
    check_no_sources(p, before, after);
    p.flow->commit_ale(trial, motion);
    EXPECT_EQ(p.flow->state().time, dt);
}

TEST_F(LowMachEqmomNativeLoop, BetaReductionIsOptInAndSeparatelyAuditsProjection)
{
    constexpr double upper = 1. + 0x1p-16, first_cut = 3. + 0x1p-17, second_cut = 3. + 7 * 0x1p-19;
    constexpr double scale = .0625;
    auto first = beta(1., upper);
    first.coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
    const std::vector<EqmomSegmentSpec> segments{first, beta(upper, 3. - 0x1p-17, 1, 1),
        beta(3. - 0x1p-17, first_cut, 1, 2), beta(first_cut, second_cut, 1, 3),
        beta(second_cut, second_cut + 0x1p-16, 1, 4),
        {second_cut + 0x1p-16, infinity, EqmomKernelKind::ShiftedGamma, 1, 4, 5}};
    const auto seed = [](Vector)
    {
        Seed stock{.liquid_moles = .5, .dissolved_moles = .25};
        // Keep the atom at 1 kg stationary. Shifting the next two by -2 kg
        // makes the computed interior pins round back onto the lower kg cut.
        for (const auto& [number, mass] : {std::pair{13. / 16., 1.}, std::pair{5. / 32., 3. + 3 * 0x1p-18},
                 std::pair{1. / 32., 3. + 0x1p-16 - 0x1p-45}})
            stock.bubbles.push_back({number * scale, mass});
        stock.bubbles.push_back({scale, 4.});
        return stock;
    };
    for (const bool reduction : {false, true})
    {
        Problem p(grid({0., 1., 2.}), seed, Scheme::NativeImplicit, false, false, segments);
        if (reduction)
            p.options.eqmom_model.beta_reduction = EqmomBetaReductionPolicy::qualification();
        p.initialize();
        const auto accepted = p.flow->state();
        {
            Coupler inactive(p.flow, p.reacting([](const auto&) { return EqmomEventBatch{}; }));
            const auto unchanged = inactive.preview(dt);
            check_no_sources(p, totals(p, accepted), totals(p, unchanged.state()));
            const auto& projection = unchanged.diagnostics().flow.eqmom_beta_projection.at(bubble_phase);
            EXPECT_TRUE(std::ranges::all_of(projection.moments, [](double x) { return x == 0.; }));
        }
        auto controls = p.reacting(
            [](const MixtureEqmomContext& ctx)
            {
                EqmomEventBatch batch;
                batch.growth.emplace().rate = [](double mass, std::uint32_t tag, double t)
                { return mass > 1. && tag < 5 && t < .5 * dt ? -4. / dt : 0.; };
                batch.growth->time_breaks_s = {ctx.accepted_time + .5 * dt};
                return batch;
            });
        controls.eqmom_substep_controls.emplace().max_halvings = 0;
        Coupler coupler(p.flow, controls);
        if (!reduction)
        {
            EXPECT_THROW((void) coupler.preview(dt), std::exception);
            check_state_equal(p.flow->state(), accepted);
            continue;
        }
        const auto trial = coupler.preview(dt);
        EqmomExpandedMoments projection{std::vector<double>(p.family->total_moment_width())};
        for (std::size_t c = 0; c < trial.state().cells.size(); ++c)
        {
            const auto& receipt = *trial.eqmom_source_receipt()->cells[c][bubble_phase];
            ASSERT_EQ(receipt.replay.size(), 2u);
            ASSERT_TRUE(receipt.replay.front()->beta_reduction);
            EXPECT_FALSE(receipt.replay.back()->beta_reduction);
            EXPECT_EQ(
                receipt.replay.front()->successor_moments.moments, receipt.replay.back()->predecessor_moments.moments);
            const auto& original = receipt.replay.front()->beta_reduction->physical_successor;
            const auto physical = original.segment(*p.family, 0);
            for (std::size_t r = 1; r < p.family->segments().size(); ++r)
                EXPECT_TRUE(std::ranges::equal(
                    original.segment(*p.family, r), receipt.replay.front()->successor_moments.segment(*p.family, r)));
            const auto reduced = receipt.replay.front()->successor_moments.segment(*p.family, 0);
            EXPECT_EQ(reduced[0], physical[0]);
            EXPECT_EQ(reduced[1], physical[1]);
            EXPECT_EQ(invert_eqmom_segment(*p.family, 0, physical).status, EqmomInversionStatus::NoAdmissibleWidth);
            // For this shifted cubic segment, 3b ΔM2 + a ΔM3 vanishes.
            const double a = p.family->segment_coordinate_width(0);
            relative(3 * (reduced[2] - physical[2]) + a * (reduced[3] - physical[3]), 0., 3 * physical[2],
                512 * std::numeric_limits<double>::epsilon());
            EXPECT_GT(std::abs(reduced[2] - physical[2]), 1e-8 * scale);
            EXPECT_GT(std::abs(reduced[3] - physical[3]), .001 * scale);
            EXPECT_GT(std::abs(reduced[4] - physical[4]), .001 * scale);
            const auto& cell = trial.state().cells[c];
            relative(*cell.phase_numbers[bubble_phase], 2 * scale);
            relative(cell.phases[bubble_phase].moles[1],
                accepted.cells[c].phases[bubble_phase].moles[1] - 2 * (3. / 16.) * scale);
            EXPECT_EQ(
                invert_eqmom_moments(*p.family, moments(p, cell)).segments[0].status, EqmomInversionStatus::OneKernel);
            for (std::size_t k = 0; k < physical.size(); ++k)
                projection.moments[k] += reduced[k] - physical[k];
        }
        const auto& actual = trial.diagnostics().flow.eqmom_beta_projection.at(bubble_phase);
        ASSERT_EQ(actual.moments.size(), projection.moments.size());
        for (std::size_t k = 0; k < projection.moments.size(); ++k)
            relative(actual.moments[k], sum(*p.mesh, projection.moments[k]), scale);
        check_source_balance(p, trial, totals(p, accepted), scale);
    }
}

void check_retained_preview_after_failure(bool native_beta1)
{
    const auto middle = [](Vector point) { return point.z > 1. && point.z < 2.; };
    const auto seed = [&](Vector point)
    {
        return Seed{
            !native_beta1 && middle(point) ? std::vector<QbmmAtom>{{.25, .5625}, {.125, 2.}} : std::vector<QbmmAtom>{},
            {}, {}, .5, .25};
    };
    namespace B = native_beta1_test;
    const auto segments = native_beta1 ? B::segments() : std::vector{beta(), gamma()};
    const auto versions = native_beta1 ? B::versions : eqmom_test::centered_versions;
    const double mass_scale = native_beta1 ? B::reference_mass : 1.;
    Problem p(grid({0., 1., 2., 3.}), seed, Scheme::KineticEuler, false, false, segments, versions, mass_scale);
    Problem control(grid({0., 1., 2., 3.}), seed, Scheme::KineticEuler, false, false, segments, versions, mass_scale);
    for (auto* problem : {&p, &control})
    {
        if (native_beta1)
        {
            populate_native_chain(*problem, middle);
            problem->options.eqmom_model.beta_reduction = EqmomBetaReductionPolicy::qualification();
        }
        else
            problem->broaden_transport_seeds();
        problem->options.eqmom_slip_laws = {nullptr,
            std::make_shared<const Flow::EqmomNativeSlipLaw>(Flow::EqmomNativeSlipLaw{
                "middle donor splits", 1, problem->catalog->fingerprint(), sample_slip, sample_speed_bound}),
            nullptr};
        problem->initialize();
    }
    const int empties = sum(*p.mesh, static_cast<int>(p.mesh->num_owned_cells() == 0));
    EXPECT_EQ(empties, std::max(0, ranks() - 3));
    EXPECT_EQ(sum(*p.mesh, static_cast<int>(p.mesh->num_owned_cells())), 3);
    testing::Test::RecordProperty("empty_owners", empties);
    const auto original = p.flow->state();
    const auto original_epoch = p.mesh->geometry_epoch();
    const auto original_volumes = owned_volumes(*p.mesh);
    EXPECT_THROW((void) p.flow->serialize_qbmm_restart(), std::exception);
    bool fail = false;
    int local_failure = 0;
    const auto controls = [&](const Problem& problem, bool can_fail)
    {
        auto options = problem.reacting(
            [&, mesh = problem.mesh, segments = problem.family->segments().size(), can_fail](
                const MixtureEqmomContext& ctx)
            {
                const double z = mesh->cell_centroid(static_cast<LO>(ctx.owned_cell)).z;
                if (can_fail && fail && ctx.stage.corrector > 0 && z > 1. && z < 2.)
                {
                    ++local_failure;
                    throw std::domain_error("Injected late sectional source failure on the middle owner");
                }
                EqmomEventBatch events;
                constexpr double decay = .375 / dt;
                events.disappearance = EqmomDisappearanceLaw{[](double, std::uint32_t) { return decay; },
                    std::vector<double>(segments, decay), EqmomPhaseExchange::Dissolved};
                return events;
            });
        auto& substeps = options.eqmom_substep_controls.emplace();
        substeps.relative_tolerance = native_beta1 ? .02 : .01;
        if (native_beta1)
            substeps.absolute_moment_tolerance = 0.;
        options.planar_motion = std::make_shared<const MixturePlanarMotionProvider>(MixturePlanarMotionProvider{
            problem.mesh, {}, "rollback piston", 1, [](double, double) { return 3.015625; }});
        return options;
    };
    Coupler tested(p.flow, controls(p, true));
    Coupler uninterrupted(control.flow, controls(control, false));
    const auto checkpoint = tested.checkpoint();
    const auto retained = tested.preview(dt);
    int arrivals = 0;
    for (std::size_t c = 0; c < retained.state().cells.size(); ++c)
        if (*original.cells[c].phase_numbers[bubble_phase] == 0. &&
            *retained.state().cells[c].phase_numbers[bubble_phase] > 0.)
            ++arrivals;
    EXPECT_EQ(sum(*p.mesh, arrivals), 2);
    int retained_schedules = 0;
    for (const auto& row : retained.eqmom_source_receipt()->cells)
    {
        retained_schedules += row[bubble_phase]->reused_substep_schedule;
        if (native_beta1)
        {
            const auto& defect = row[bubble_phase]->beta_reduction_moment_change.moments;
            EXPECT_EQ(defect, std::vector<double>(p.family->total_moment_width()));
        }
    }
    EXPECT_GT(sum(*p.mesh, retained_schedules), 0);
    if (native_beta1)
    {
        const auto& defect = retained.diagnostics().flow.eqmom_beta_projection.at(bubble_phase).moments;
        EXPECT_EQ(defect, std::vector<double>(p.family->total_moment_width()));
        check_source_balance(p, retained, totals(p, original), native_beta1_count);
    }
    auto verify_accepted_origin = [&]
    {
        check_state_equal(p.flow->state(), original);
        EXPECT_EQ(p.flow->state().revision, original.revision);
        EXPECT_EQ(p.mesh->geometry_epoch(), original_epoch);
        EXPECT_EQ(owned_volumes(*p.mesh), original_volumes);
    };
    verify_accepted_origin();
    fail = true;
    EXPECT_THROW((void) tested.preview(dt), std::exception);
    EXPECT_EQ(sum(*p.mesh, local_failure), 1);
    verify_accepted_origin();
    const auto expected = uninterrupted.preview(dt);
    uninterrupted.commit(expected);
    tested.commit(retained);
    check_state_equal(p.flow->state(), control.flow->state());
    EXPECT_GT(p.mesh->geometry_epoch(), original_epoch);
    EXPECT_EQ(owned_volumes(*p.mesh), owned_volumes(*control.mesh));
    EXPECT_EQ(tested.diagnostics().flow.pressure_work, uninterrupted.diagnostics().flow.pressure_work);
    tested.restore(checkpoint);
    check_state_equal(p.flow->state(), original);
    EXPECT_EQ(owned_volumes(*p.mesh), original_volumes);
    fail = false;
    const auto retry = tested.preview(dt);
    tested.commit(retry);
    check_state_equal(p.flow->state(), control.flow->state());
}

TEST_F(LowMachEqmomNativeLoop, RetainedPreviewSurvivesLaterRankLocalFailure)
{
    check_retained_preview_after_failure(false);
}

TEST_F(LowMachEqmomNativeLoop, NativeBeta1RetainsPreviewAcrossLatePlanarFailure)
{
    check_retained_preview_after_failure(true);
}
} // namespace
} // namespace SimpleFluid::Reacting
