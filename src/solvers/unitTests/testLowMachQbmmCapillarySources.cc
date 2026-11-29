/** Native controller capillary sources checked against independent closed-cell thermodynamics. */
#include "equations/QbmmLawInputs.hh"
#include "geometry/mesh/OrthogonalCartesian3D.hh"
#include "solvers/ReactingMixtureCoupler.hh"
#include "utils/testing_environment.hh"

#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <gtest/gtest.h>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace
{
using namespace SimpleFluid;
namespace R = Reacting;
using Flow = R::LowMachMixtureSolver;
using Coupler = R::ReactingMixtureCoupler;
using Model = R::QbmmModelOptions;
using Phase = R::SpeciesPhase;
using Kind = R::QbmmEventKind;
using Atom = R::QbmmAtom;
using Operations = std::vector<R::QbmmEventOperation>;
using Law = std::function<Operations(const R::MixtureQbmmContext&)>;
using Variable = R::QbmmRangeVariable;
testing::Environment* const environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);

constexpr double t0 = 300., p0 = 80000., dt = 0x1p-7;
constexpr double sigma = .06, mass_scale = 0x1p-46, number = 0x1p38;
constexpr double molar_mass = .02, liquid_density = 800., liquid_cv = 2000.;
constexpr double gas_R = 400., gas_cv = 1000., b = .05, shift = 45000.;
constexpr R::SpeciesId material_id = 17;
constexpr R::ThermodynamicBounds bounds{200., 450., 10000., 2e6};

enum class Mode
{
    Implicit,
    SuppliedSlip,
    Kinetic,
    Linear,
    TvdMc
};

struct GasNode
{
    double radius, volume, pressure;
};

GasNode reference_node(double mass, double temperature, double carrier_pressure)
{
    constexpr double sphere = 4. * std::numbers::pi / 3.;
    double low = std::cbrt(mass * b / sphere);
    double high = std::cbrt(mass * (b + gas_R * temperature / (carrier_pressure + shift)) / sphere);
    for (unsigned i = 0; i < 80; ++i)
    {
        const double r = std::midpoint(low, high);
        if ((sphere * r * r * r - b * mass) * ((carrier_pressure + shift) * r + 2. * sigma) >
            mass * gas_R * temperature * r)
            high = r;
        else
            low = r;
    }
    const double r = std::midpoint(low, high);
    return {r, sphere * r * r * r, carrier_pressure + 2. * sigma / r};
}

struct Family
{
    double mass = 0., volume = 0., area = 0.;
    R::QbmmMomentBlock moments{};
};

Family reference_family(std::span<const Atom> atoms, double temperature, double pressure)
{
    Family result;
    for (const auto [count, size] : atoms)
    {
        const double mass = size * mass_scale;
        const auto node = reference_node(mass, temperature, pressure);
        result.mass += count * mass;
        result.volume += count * node.volume;
        result.area += count * 4. * std::numbers::pi * node.radius * node.radius;
        double power = 1.;
        for (auto& moment : result.moments)
        {
            moment += count * power;
            power *= size;
        }
    }
    return result;
}

void near(double actual, double expected, double relative = 5e-8)
{
    EXPECT_NEAR(actual, expected, relative * std::abs(expected));
}

const R::QbmmLawMetadata& node_ranges()
{
    static const R::QbmmLawMetadata metadata{"capillary node slip", 1, R::QbmmLawKind::NodeSlip,
        "frozen carrier and resolved node conditions", "m/s", R::QbmmApplicabilityGate::RejectOutside, true,
        {{Variable::NodeAbsolutePressurePa, bounds.minimum_pressure, bounds.maximum_pressure, {}},
            {Variable::NodeLaplacePressurePa, 0., bounds.maximum_pressure, {}},
            {Variable::NodeConcentrationMolPerM3, 0., 1e6, 0}, {Variable::SurfaceTensionNPerM, sigma, sigma, {}}}};
    return metadata;
}

struct Fixture
{
    SP<Flow::Mesh> mesh;
    std::shared_ptr<const R::SpeciesCatalog> catalog;
    std::vector<std::shared_ptr<const R::MixtureThermodynamics>> eos;
    Flow::State initial;
    std::shared_ptr<Flow> flow;
    int calls = 0, node_calls = 0;

    Fixture(Mode mode, std::span<const Atom> atoms, bool two_cells = false)
    {
        const auto ranks = Tpetra::getDefaultComm()->getSize();
        if (const char* expected = std::getenv("SIMPLEFLUID_CAPILLARY_RANKS"))
            EXPECT_EQ(ranks, std::stoi(expected));
        Flow::Mesh::DistributionOptions partition{.allow_empty_partitions = true};
        partition.orthogonal_partitions =
            two_cells ? std::array<size_t, 3>{1, 1, size_t(ranks)} : std::array<size_t, 3>{1, size_t(ranks), 1};
        const ArrReal horizontal{0., 1.};
        const ArrReal vertical = two_cells ? ArrReal{0., .5, 1.} : horizontal;
        mesh = std::make_shared<Flow::Mesh>(
            std::make_shared<Flow::Mesh::Cartesian>(Vec3D<ArrReal>{horizontal, horizontal, vertical}), partition);
        if (!two_cells)
            EXPECT_EQ(sum(int(mesh->num_owned_cells() == 0)), ranks - 1);

        catalog = std::make_shared<const R::SpeciesCatalog>(std::vector<R::SpeciesDefinition>{
            {material_id, "material", molar_mass, {{"X", 1}}, {Phase::Liquid, Phase::Dispersed, Phase::Resolved}},
            {31, "isomer", molar_mass, {{"X", 1}}, {Phase::Liquid}}});
        eos.push_back(R::make_linear_compressible_mixture_liquid(catalog, bounds, [](auto)
            { return R::LinearCompressibleMixtureLiquid{t0, p0, liquid_density, liquid_cv, 0., 0., liquid_cv * t0}; }));
        eos.push_back(std::make_shared<const R::MixtureThermodynamics>(catalog, bounds, R::EOSKind::Gas,
            [](double temperature, double pressure, std::span<const double>)
            {
                const double q = pressure + shift;
                const double v = b + gas_R * temperature / q, density = 1. / v;
                const double vt = gas_R / q, vp = -gas_R * temperature / (q * q);
                const double energy = gas_cv * temperature + shift * (v - b);
                return R::MixtureThermodynamicPoint{density, energy, energy + pressure * v, gas_cv + shift * vt,
                    shift * vp, -vt * density * density, -vp * density * density, {pressure, 0.}, {}};
            }));
        const R::IdealGasCaloricSpecies gas_data{gas_cv * molar_mass, t0, gas_cv * t0 * molar_mass};
        eos.push_back(R::make_ideal_gas_mixture(
            catalog, {gas_data, gas_data}, bounds, R::EnergyConvention::IncludesFormationEnergy, gas_R * molar_mass));

        Flow::Options options;
        options.minimum_pressure = 45000.;
        options.maximum_pressure = 160000.;
        options.linear.preconditioner = LinearPreconditioner::None;
        options.linear.tolerance = 1e-12;
        options.qbmm_model.capillarity = true;
        options.phase_roles = {{Flow::PhaseRole::BulkLiquid, "liquid"}, {Flow::PhaseRole::DispersedGas, "bubbles"},
            {Flow::PhaseRole::BulkGas, "background gas"}};
        options.qbmm_surface_tension_laws = {nullptr,
            std::make_shared<const R::SurfaceTensionLaw>(R::make_constant_surface_tension_law(sigma)), nullptr};
        for (const auto& phase : options.phase_roles)
            options.qbmm_eos_law_identities.emplace_back(
                R::ThermalLawIdentity{phase.identity, 1, catalog->fingerprint()});
        R::QbmmClosureVersions versions;
        if (mode == Mode::SuppliedSlip)
            options.qbmm_model.velocity = Model::Velocity::SuppliedPhaseSlip;
        if (mode == Mode::Linear || mode == Mode::TvdMc)
        {
            options.qbmm_model.family_transport = Model::FamilyTransport::RealizableLinearSSPRK2;
            if (mode == Mode::TvdMc)
                options.qbmm_model.linear_slope_limiter = Model::LinearSlopeLimiter::TvdMc;
        }
        if (mode == Mode::Kinetic)
        {
            options.qbmm_model.family_transport = Model::FamilyTransport::KineticEuler;
            options.qbmm_model.velocity = Model::Velocity::NodeDependentSlip;
            versions.laws.push_back(node_ranges());
            options.qbmm_node_slip_laws = {nullptr,
                std::make_shared<const R::QbmmNodeSlipLaw>(R::QbmmNodeSlipLaw{node_ranges(),
                    [this](const R::QbmmNodeSlipInput& input)
                    {
                        ++node_calls;
                        EXPECT_NE(input.capillary_node, nullptr);
                        const auto ref =
                            reference_node(input.mass_kg_per_bubble, input.temperature_K, input.absolute_pressure_pa);
                        near(input.diameter_m, 2. * ref.radius);
                        if (input.capillary_node)
                        {
                            near(input.capillary_node->pressure_pa, ref.pressure);
                            near(input.capillary_node->node_concentration_mol_per_m3.at(0),
                                input.mass_kg_per_bubble / (molar_mass * ref.volume));
                        }
                        const double family_count = input.number_density_per_m3 * input.bulk_volume_m3;
                        const double other_count = family_count - input.count;
                        const double other_mass =
                            input.mass_kg_per_bubble < 1.5 * mass_scale ? 2. * mass_scale : mass_scale;
                        const double family_mass = input.count * input.mass_kg_per_bubble + other_count * other_mass;
                        near(input.phase_concentration_mol_per_m3[0],
                            family_mass / (molar_mass * input.phase_volume_m3));
                        return std::array{0., 0., 0.};
                    }}),
                nullptr};
        }
        else
            versions.laws.push_back({"population pressure range", 1, R::QbmmLawKind::IntegratedPopulation,
                "internal absolute node pressure", "integrated events", R::QbmmApplicabilityGate::ReportOnly,
                !atoms.empty(),
                {{Variable::NodeAbsolutePressurePa, bounds.minimum_pressure, bounds.maximum_pressure, {}}}});
        const auto family = std::make_shared<const R::QbmmPopulationSchema>(catalog, catalog->fingerprint(), "bubbles",
            options.phase_roles[1], mass_scale, std::vector<R::QbmmMassFraction>{{material_id, 1.}, {31, 0.}},
            versions);
        options.qbmm_families = {nullptr, family, nullptr};
        initial.thermodynamic_pressure = p0;
        initial.qbmm_families = {std::nullopt, Flow::qbmm_family_stamp(*family), std::nullopt};
        for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
        {
            const auto local = static_cast<Flow::Pack::local_ordinal_type>(c);
            const double bulk = mesh->cell_volume(local);
            const double temperature = !two_cells || mesh->cell_centroid(local).z < .5 ? t0 : t0 + 10.;
            const auto bubbles = reference_family(atoms, temperature, p0);
            const double liquid = .75 * bulk, ml = liquid * liquid_density;
            const double mg = (bulk - liquid - bubbles.volume) * p0 / (gas_R * temperature);
            auto& cell = initial.cells.emplace_back();
            cell.phases = {{eos[0], {ml / molar_mass, 0.}, p0, ml * liquid_cv * temperature, temperature},
                {eos[1], {bubbles.mass / molar_mass, 0.}, p0,
                    bubbles.mass * gas_cv * temperature + shift * (bubbles.volume - b * bubbles.mass),
                    bubbles.mass == 0 ? 0. : temperature},
                {eos[2], {mg / molar_mass, 0.}, p0, mg * gas_cv * temperature, temperature}};
            cell.phase_numbers = {std::nullopt, bubbles.moments[0], std::nullopt};
            cell.qbmm_shape = {std::nullopt, R::QbmmShapeState{bubbles.moments[2], bubbles.moments[3]}, std::nullopt};
            if (mode == Mode::SuppliedSlip)
                cell.drift_velocity.resize(eos.size());
        }
        flow = std::make_shared<Flow>(mesh, eos, options);
        flow->initialize(initial);
    }

    template<class T> T sum(T local) const
    {
        T global{};
        Teuchos::reduceAll(*mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local, &global);
        return global;
    }

    R::ReactingMixtureOptions controls(Law law = {}, bool paired = false)
    {
        R::ReactingMixtureOptions result;
        const auto fp = catalog->fingerprint();
        result.mechanism = std::make_shared<const R::ReactionMechanism>(
            catalog, std::vector<R::ReactionDefinition>{}, eos[0]->energy_convention());
        result.phases = {{Phase::Liquid, {}, {Phase::Liquid, Phase::Liquid}}, {Phase::Dispersed, "bubbles", {}},
            {Phase::Resolved, {}, {}}};
        result.source_identity = "capillary source integration";
        if (!law)
            return result;
        std::shared_ptr<const R::InterphaseConfiguration> transfers;
        if (paired)
        {
            R::InterphaseConfiguration config;
            config.metadata = {"two-way capillary exchange", 1, fp};
            config.stages = {
                {"family transfer", R::InterphaseStageKind::Material, {{material_id, 0, 1}, {material_id, 1, 0}}, {}}};
            const auto partials = [fp](std::string name, double cv, double pressure_partial)
            {
                return std::make_shared<const R::PartialMolarEnthalpyLaw>(
                    R::PartialMolarEnthalpyLaw{{std::move(name), 1, fp}, bounds,
                        [cv, pressure_partial](double t, double pressure, std::span<const double>)
                        {
                            const double h = molar_mass * (cv * t + pressure_partial * pressure);
                            const double ht = molar_mass * cv, hp = molar_mass * pressure_partial;
                            return R::PartialMolarEnthalpyPoint{{h, h}, {ht, ht}, {hp, hp}};
                        }});
            };
            config.phase_enthalpy = {partials("liquid partials", liquid_cv, 1. / liquid_density),
                partials("Noble-Abel partials", gas_cv + gas_R, b), nullptr};
            transfers = std::make_shared<const R::InterphaseConfiguration>(std::move(config));
        }
        result.qbmm_population = std::make_shared<const R::MixtureQbmmProvider>(R::MixtureQbmmProvider{
            {"constructive", 1, fp}, transfers, [this, law = std::move(law)](const R::MixtureQbmmContext& input)
            {
                ++calls;
                const auto& frozen = *input.law_inputs;
                const auto& phase = input.phases[input.phase];
                EXPECT_EQ(frozen.absolute_pressure_pa, phase.absolute_pressure);
                EXPECT_EQ(frozen.time_step_s, input.time_step);
                if (input.quadrature.active_atoms == 0)
                {
                    EXPECT_FALSE(frozen.phase_concentration_mol_per_m3);
                    EXPECT_FALSE(frozen.capillary_nodes[0]);
                }
                else
                {
                    std::array<Atom, 2> atoms{};
                    std::copy_n(input.quadrature.atoms.begin(), input.quadrature.active_atoms, atoms.begin());
                    const auto ref = reference_family(std::span(atoms).first(input.quadrature.active_atoms),
                        phase.temperature, phase.absolute_pressure);
                    near(input.phase_volumes[input.phase], ref.volume);
                    near(frozen.phase_concentration_mol_per_m3->at(0), ref.mass / (molar_mass * ref.volume));
                    const R::QbmmLawMetadata probe{"capillary source probe", 1, R::QbmmLawKind::MassTransfer,
                        "node thermodynamics", "mol", R::QbmmApplicabilityGate::RejectOutside, true,
                        node_ranges().ranges};
                    const auto observed = R::evaluate_qbmm_applicability(probe, frozen);
                    EXPECT_TRUE(observed.gate_passed);
                    std::array<double, 2> pressures{};
                    for (unsigned a = 0; a < input.quadrature.active_atoms; ++a)
                    {
                        EXPECT_TRUE(frozen.capillary_nodes[a]);
                        const double mass = atoms[a].mass_over_scale * mass_scale;
                        const auto node = reference_node(mass, phase.temperature, phase.absolute_pressure);
                        pressures[a] = node.pressure;
                        if (const auto& capillary = frozen.capillary_nodes[a])
                        {
                            near(capillary->pressure_pa, node.pressure);
                            near(capillary->laplace_pressure_pa, node.pressure - phase.absolute_pressure);
                            near(capillary->density_kg_per_m3, mass / node.volume);
                            near(capillary->node_concentration_mol_per_m3.at(0), mass / (molar_mass * node.volume));
                        }
                    }
                    const auto pressure_limits =
                        std::ranges::minmax(std::span(pressures).first(input.quadrature.active_atoms));
                    if (observed.gate_passed)
                    {
                        near(*observed.ranges[0].observed_minimum, pressure_limits.min);
                        near(*observed.ranges[0].observed_maximum, pressure_limits.max);
                    }
                    if (input.quadrature.active_atoms == 2 && frozen.capillary_nodes[0])
                    {
                        auto single = node_ranges();
                        const double p = frozen.capillary_nodes[0]->pressure_pa;
                        single.ranges = {{Variable::NodeAbsolutePressurePa, p, p, {}}};
                        const auto family_check = R::evaluate_qbmm_applicability(single, frozen);
                        const auto first = R::evaluate_qbmm_node_slip_applicability(single, frozen, 0, 0.);
                        const auto second = R::evaluate_qbmm_node_slip_applicability(single, frozen, 1, 0.);
                        EXPECT_FALSE(family_check.gate_passed);
                        EXPECT_TRUE(first.gate_passed);
                        EXPECT_FALSE(second.gate_passed);
                        near(*first.ranges[0].observed_minimum, pressures[0]);
                        near(*second.ranges[0].observed_minimum, pressures[1]);
                    }
                }
                return law(input);
            }});
        return result;
    }
};

R::QbmmMaterialTransfer liquid_transfer(double scaled_mass)
{
    return {R::QbmmPhaseExchange{Phase::Liquid}, {scaled_mass * mass_scale / molar_mass, 0.}};
}

double total_energy(const Flow::CellState& cell)
{
    return std::accumulate(cell.phases.begin(), cell.phases.end(), 0.,
        [](double sum, const auto& phase) { return sum + phase.internal_energy; });
}

double piston_surface(double time, double step)
{
    return std::fma(.125, time + step, 1.);
}

void prescribe_piston(const Fixture& fixture, R::ReactingMixtureOptions& options)
{
    options.planar_motion = std::make_shared<const R::MixturePlanarMotionProvider>(
        R::MixturePlanarMotionProvider{fixture.mesh, {}, "capillary-source piston", 1, piston_surface});
}

void check_constructive_events(bool moving)
{
    static constexpr double heating = 400.;
    struct Case
    {
        Mode mode;
        Kind kind;
        std::vector<Atom> before, after;
        R::QbmmEventOperation operation;
        double signed_scaled_mass, transfer_size;
    };
    const std::vector<Case> cases{{Mode::Implicit, Kind::Birth, {}, {{number, 1.}},
                                      R::QbmmBirth{{{{number, 1.}, liquid_transfer(number)}}}, number, 1.},
        {Mode::SuppliedSlip, Kind::Growth, {{number, 1.}, {number, 2.}}, {{2. * number, 2.}},
            R::QbmmResize{0, number, 2., liquid_transfer(number)}, number, 2.},
        {Mode::Kinetic, Kind::Shrinkage, {{number, 1.}, {number, 2.}}, {{2. * number, 1.}},
            R::QbmmResize{1, number, 1., liquid_transfer(number)}, -number, 2.},
        {Mode::Implicit, Kind::Disappearance, {{number, 2.}}, {},
            R::QbmmDisappearance{0, number, liquid_transfer(2. * number)}, -2. * number, 2.},
        {Mode::Linear, Kind::Coalescence, {{2. * number, 1.}}, {{number, 2.}}, R::QbmmCoalescence{0, 0, number}, 0.,
            0.},
        {Mode::TvdMc, Kind::Breakup, {{number, 2.}}, {{2. * number, 1.}}, R::QbmmBreakup{0, number, {{2., 1.}}}, 0.,
            0.}};
    for (const auto& test : cases)
    {
        const Mode mode = moving && test.mode == Mode::Kinetic ? Mode::Implicit : test.mode;
        SCOPED_TRACE(static_cast<int>(test.kind));
        Fixture f(mode, test.before);
        const double target = moving ? piston_surface(0., dt) : 1.;
        bool inject_fault = false;
        int faults = 0;
        auto controls = f.controls(
            [&](const auto& input)
            {
                const auto& location = input.law_inputs->location;
                const double surface = moving ? piston_surface(0., input.time_step) : 1.;
                if (location)
                {
                    EXPECT_EQ(location->geometryEpoch, f.mesh->geometry_epoch());
                    near(location->centroid[2], surface / 2., 1e-13);
                }
                EXPECT_TRUE(location);
                near(input.law_inputs->bulk_volume_m3, surface, 1e-13);
                if (inject_fault)
                {
                    ++faults;
                    throw std::runtime_error("Capillary source fault on the sole planar cell owner.");
                }
                return Operations{test.operation};
            },
            test.signed_scaled_mass != 0.);
        if (moving)
            prescribe_piston(f, controls);
        controls.source = [](const auto&, double)
        {
            R::ReactionSourceInput input;
            input.heat.integratedEnergy = heating;
            return input;
        };
        Coupler controller(f.flow, controls);
        const auto trial = controller.preview(dt);
        const auto report = controller.qbmm_report(trial);
        ASSERT_TRUE(trial.interphase_receipt());
        near(trial.diagnostics().external_heat, heating, 1e-13);
        const double piston_work = -trial.state().thermodynamic_pressure * (target - 1.);
        EXPECT_NEAR(trial.diagnostics().flow.pressure_work, piston_work, .01);
        EXPECT_NEAR(trial.diagnostics().net_thermal_energy, heating, 1e-6);
        EXPECT_NEAR(trial.diagnostics().external_mass, 0., 1e-13 * number * mass_scale);
        EXPECT_GT(f.sum(f.calls), 0);
        if (mode == Mode::Kinetic)
            EXPECT_GT(f.sum(f.node_calls), 0);

        for (size_t c = 0; c < trial.state().cells.size(); ++c)
        {
            const auto& original = f.initial.cells[c];
            const auto& cell = trial.state().cells[c];
            const auto& evaluation = trial.final_thermal_evaluations()[c];
            const auto& family = *report.cells[c].families[1];
            ASSERT_TRUE(trial.local_qbmm_sources()[c][1]);
            const auto& receipt = *trial.local_qbmm_sources()[c][1];
            ASSERT_EQ(receipt.events.size(), 1u);
            EXPECT_EQ(receipt.events[0].kind, test.kind);
            EXPECT_EQ(receipt.events[0].duration, dt);
            const double delta_mass = test.signed_scaled_mass * mass_scale;
            const double liquid_mass = original.phases[0].moles[0] * molar_mass - delta_mass;
            const double background_mass = original.phases[2].moles[0] * molar_mass;
            const double pressure = cell.phases[1].absolute_pressure, temperature = cell.phases[0].temperature;
            // With a closed cell, the available gas volume is 1 - V_liquid. The total gas
            // energy at each pressure follows the independent radius solution for the new atoms.
            const auto ref = reference_family(test.after, temperature, pressure);
            const double gas_mass = ref.mass;
            const double gas_volume = background_mass * gas_R * temperature / pressure;
            EXPECT_NEAR(liquid_mass / liquid_density + ref.volume + gas_volume, target, 4e-9);
            EXPECT_NEAR(total_energy(cell), total_energy(original) + heating + piston_work, .01);
            near(trial.transport_snapshot().old_control_volumes[c], 1., 1e-13);
            near(trial.transport_snapshot().new_control_volumes[c], target, 1e-13);
            const auto before = reference_family(test.before, t0, p0);
            const double advected_bubbles = trial.transport_snapshot().cells[c].phases[1].advected_material_volume;
            EXPECT_NEAR(advected_bubbles, before.volume, 1e-13);
            if (!test.after.empty())
            {
                ASSERT_TRUE(family.capillary && family.capillary->work_volume_difference_m3);
                EXPECT_NEAR(*family.capillary->work_volume_difference_m3, ref.volume - before.volume, 1e-12);
            }
            near(cell.phases[0].moles[0], liquid_mass / molar_mass, 1e-13);
            near(cell.phases[1].moles[0], gas_mass / molar_mass, 1e-13);
            near(cell.phases[2].moles[0], original.phases[2].moles[0], 1e-13);
            near(cell.phases[0].internal_energy, liquid_mass * liquid_cv * temperature);
            near(cell.phases[1].internal_energy, gas_mass * gas_cv * temperature + shift * (ref.volume - b * gas_mass));
            near(cell.phases[2].internal_energy, background_mass * gas_cv * temperature);
            near(family.phase_volume_m3, ref.volume);
            ASSERT_TRUE(family.geometry);
            near(family.geometry->area_density, ref.area / target);
            for (size_t k = 0; k < ref.moments.size(); ++k)
                near(family.moments[k], ref.moments[k], 1e-13);
            if (mode != Mode::Kinetic && !test.after.empty())
            {
                const auto range = std::ranges::find_if(family.applicability,
                    [](const auto& evaluation) { return evaluation.metadata.identity == "population pressure range"; });
                ASSERT_NE(range, family.applicability.end());
                ASSERT_EQ(range->ranges.size(), 1u);
                EXPECT_TRUE(range->applicable);
                EXPECT_TRUE(range->gate_passed);
                EXPECT_EQ(range->ranges[0].status, R::QbmmRangeStatus::WithinRange);
                ASSERT_TRUE(range->ranges[0].observed_minimum);
                ASSERT_TRUE(range->ranges[0].observed_maximum);
                const auto node =
                    reference_node(test.after.front().mass_over_scale * mass_scale, temperature, pressure);
                near(*range->ranges[0].observed_minimum, node.pressure);
                near(*range->ranges[0].observed_maximum, node.pressure);
            }
            if (test.after.empty())
            {
                EXPECT_EQ(cell.phases[1].temperature, 0.);
                EXPECT_FALSE(family.phase_concentration_mol_per_m3);
            }
            for (size_t p = 0; p < cell.phases.size(); ++p)
            {
                const auto& transported = trial.transport_snapshot().cells[c].phases[p];
                const double work = -pressure * (evaluation.volumes[p] - transported.advected_material_volume);
                EXPECT_NEAR(cell.phases[p].internal_energy - transported.internal_energy,
                    evaluation.applied_phase_energy[p] + work, .01);
            }
            if (delta_mass == 0)
            {
                EXPECT_TRUE(evaluation.material_events.empty());
                continue;
            }
            ASSERT_EQ(evaluation.material_events.size(), 1u);
            const auto& thermal = evaluation.material_events[0];
            const auto& anchor = evaluation.anchors.at(thermal.stage);
            const double donor_temperature = anchor.temperature[delta_mass > 0 ? 0 : 1];
            const auto node = reference_node(test.transfer_size * mass_scale, donor_temperature, pressure);
            const double h = delta_mass > 0 ? molar_mass * (liquid_cv * donor_temperature + pressure / liquid_density)
                                            : molar_mass * ((gas_cv + gas_R) * donor_temperature + b * node.pressure);
            near(static_cast<double>(thermal.carried_energy), std::abs(delta_mass) / molar_mass * h, 2e-10);
            if (delta_mass < 0)
            {
                ASSERT_TRUE(thermal.donor_node);
                near(thermal.donor_node->absolute_pressure, node.pressure, 2e-10);
                const double carrier_h = molar_mass * ((gas_cv + gas_R) * donor_temperature + b * pressure);
                EXPECT_GT(static_cast<double>(thermal.carried_energy), -delta_mass / molar_mass * carrier_h);
                if (test.after.empty())
                {
                    const double depleted_count = -test.signed_scaled_mass / test.transfer_size;
                    const double released = depleted_count * (pressure - node.pressure) * node.volume;
                    ASSERT_EQ(evaluation.capillary_redistribution.size(), 1u);
                    near(evaluation.capillary_redistribution[0].signed_energy, released, 2e-10);
                    near(evaluation.raw_capillary_redistribution[0], released, 2e-10);
                    near(evaluation.raw_capillary_redistribution[1], -released, 2e-10);
                }
            }
            else
            {
                ASSERT_TRUE(thermal.product_node);
                const auto product = reference_node(test.transfer_size * mass_scale, temperature, pressure);
                near(thermal.product_node->absolute_pressure, product.pressure, 2e-10);
                near(thermal.product_node->molar_enthalpy,
                    molar_mass * ((gas_cv + gas_R) * temperature + b * product.pressure), 2e-10);
            }
        }
        if (moving)
            EXPECT_GT(trial.transport_snapshot().new_geometry_epoch, trial.transport_snapshot().old_geometry_epoch);
        if (moving && test.kind == Kind::Disappearance)
        {
            const auto before = controller.qbmm_report();
            const auto previous = f.flow->state();
            std::vector<double> face_flux;
            for (size_t frow = 0; frow < f.mesh->num_owned_faces(); ++frow)
                face_flux.push_back(
                    f.flow->volume_flux().local_value(static_cast<Flow::Pack::local_ordinal_type>(frow)));
            inject_fault = true;
            EXPECT_THROW((void) controller.preview(2. * dt), std::exception);
            inject_fault = false;
            EXPECT_EQ(f.sum(faults), 1);
            const auto accepted = controller.qbmm_report();
            EXPECT_EQ(accepted.provenance.geometry_epoch, before.provenance.geometry_epoch);
            EXPECT_EQ(accepted.provenance.revision, before.provenance.revision);
            EXPECT_EQ(accepted.provenance.generation, before.provenance.generation);
            EXPECT_NEAR(f.flow->state().time, 0., 1e-13 * dt);
            near(f.flow->state().thermodynamic_pressure, previous.thermodynamic_pressure, 1e-13);
            for (size_t c = 0; c < f.mesh->num_owned_cells(); ++c)
            {
                const auto row = static_cast<Flow::Pack::local_ordinal_type>(c);
                near(f.mesh->cell_volume(row), 1., 1e-13);
                near(f.mesh->cell_centroid(row).z, .5, 1e-13);
                near(f.flow->density().local_value(row), before.cells[c].mixture_density_kg_per_m3, 1e-13);
                const auto& actual = f.flow->state().cells[c];
                const auto& expected = previous.cells[c];
                for (size_t p = 0; p < actual.phases.size(); ++p)
                {
                    near(actual.phases[p].internal_energy, expected.phases[p].internal_energy, 1e-13);
                    EXPECT_NEAR(actual.phases[p].moles[0], expected.phases[p].moles[0], 1e-13);
                }
                near(*actual.phase_numbers[1], *expected.phase_numbers[1], 1e-13);
                near(actual.qbmm_shape[1]->H2, expected.qbmm_shape[1]->H2, 1e-13);
                near(actual.qbmm_shape[1]->H3, expected.qbmm_shape[1]->H3, 1e-13);
            }
            for (size_t frow = 0; frow < face_flux.size(); ++frow)
                EXPECT_NEAR(f.flow->volume_flux().local_value(static_cast<Flow::Pack::local_ordinal_type>(frow)),
                    face_flux[frow], 1e-13);
            EXPECT_EQ(controller.qbmm_report(trial).provenance.preview_id, report.provenance.preview_id);
        }
        const int calls = f.calls, node_calls = f.node_calls;
        controller.commit(trial);
        EXPECT_EQ(f.calls, calls);
        EXPECT_EQ(f.node_calls, node_calls);
        const auto archive = controller.serialize_qbmm_restart();
        controller.restore_qbmm_restart(archive);
        EXPECT_EQ(f.calls, calls);
        EXPECT_EQ(f.node_calls, node_calls);
        near(f.flow->state().time, dt, 1e-13);
        for (size_t c = 0; c < trial.state().cells.size(); ++c)
        {
            const auto& restored = f.flow->state().cells[c].phases[1];
            const auto& accepted = trial.state().cells[c].phases[1];
            near(restored.temperature, accepted.temperature, 1e-13);
            near(restored.absolute_pressure, accepted.absolute_pressure, 1e-13);
            near(restored.internal_energy, accepted.internal_energy, 1e-13);
        }
    }
}

TEST(QbmmCapillarySources, ConstructiveEventsCloseEnergyVolumeAndNonidealNodeEnthalpyAcrossIntegrators)
{
    check_constructive_events(false);
}

TEST(QbmmCapillarySources, MovingConstructiveEventsCloseEnergyVolumeAndNonidealNodeEnthalpyAcrossIntegrators)
{
    check_constructive_events(true);
}

TEST(QbmmCapillarySources, SingleOwnerInvalidAllocationDoesNotPublishOrInvalidateValidPreview)
{
    const std::array atoms{Atom{number, 2.}};
    Fixture f(Mode::Kinetic, atoms);
    Coupler controller(f.flow, f.controls(
                                   [](const auto& ctx)
                                   {
                                       const double count = ctx.time_step > dt ? 2. * number : number;
                                       return Operations{R::QbmmBreakup{0, count, {{2., 1.}}}};
                                   }));
    const auto retained = controller.preview(dt);
    const auto revision = f.flow->state().revision;
    EXPECT_THROW((void) controller.preview(2. * dt), std::exception);
    EXPECT_EQ(f.flow->state().revision, revision);
    EXPECT_NEAR(f.flow->state().time, 0., 1e-13 * dt);
    const int calls = f.calls, node_calls = f.node_calls;
    controller.commit(retained);
    EXPECT_EQ(f.calls, calls);
    EXPECT_EQ(f.node_calls, node_calls);
    near(f.flow->state().time, dt, 1e-13);
    for (const auto& cell : f.flow->state().cells)
        near(*cell.phase_numbers[1], 2. * number, 1e-13);
}

TEST(QbmmCapillarySources, UnbracketedRawDaughterRejectsEvenWhenCompressedNodesAreAdmissible)
{
    const std::array atoms{Atom{number, 2.}, Atom{number, 4.}};
    static constexpr double daughter = 0x1p-26, sibling = 2. - daughter, broken_count = .25 * number;
    const std::array endpoint{
        Atom{number - broken_count, 2.}, atoms[1], Atom{broken_count, daughter}, Atom{broken_count, sibling}};
    const auto compressed = R::invert_qbmm_moments(reference_family(endpoint, t0, p0).moments);
    ASSERT_EQ(compressed.status, R::InversionStatus::TwoNodes);
    for (const auto& atom : compressed.atoms)
        EXPECT_LT(reference_node(atom.mass_over_scale * mass_scale, t0, p0).pressure, bounds.maximum_pressure);
    // At the upper EOS pressure endpoint even the highest supported temperature gives
    // an insufficient pressure jump bracket for the original small daughter.
    const double v_upper = b + gas_R * bounds.maximum_temperature / (bounds.maximum_pressure + shift);
    const double r_upper = std::cbrt(daughter * mass_scale * v_upper / (4. * std::numbers::pi / 3.));
    EXPECT_GT(2. * sigma / r_upper, bounds.maximum_pressure);

    Fixture f(Mode::Implicit, atoms);
    Coupler controller(f.flow, f.controls(
                                   [](const auto& ctx)
                                   {
                                       if (ctx.time_step <= dt)
                                           return Operations{};
                                       return Operations{
                                           R::QbmmBreakup{0, broken_count, {{1., daughter}, {1., sibling}}}};
                                   }));
    const auto retained = controller.preview(dt);
    const auto revision = f.flow->state().revision;
    const int good_calls = f.calls;
    EXPECT_THROW((void) controller.preview(2. * dt), std::exception);
    EXPECT_GT(f.sum(f.calls - good_calls), 0);
    EXPECT_EQ(f.flow->state().revision, revision);
    EXPECT_NEAR(f.flow->state().time, 0., 1e-13 * dt);
    const int calls = f.calls;
    controller.commit(retained);
    EXPECT_EQ(f.calls, calls);
    near(f.flow->state().time, dt, 1e-13);
}

TEST(QbmmCapillarySources, CompleteExternalExtractionClosesWithItsDeclaredEnergy)
{
    const std::array atoms{Atom{number, 2.}};
    constexpr double liquid_volume = .75, gas_volume = 1. - liquid_volume;
    const auto original = reference_family(atoms, t0, p0);
    const double background_mass = (gas_volume - original.volume) * p0 / (gas_R * t0);
    const double final_temperature = t0 * gas_volume / (gas_volume - original.volume);
    const auto anchor = reference_family(atoms, final_temperature, p0);
    // At p0 the imposed heat raises all three phases to the donor anchor temperature.
    // The remaining background gas fills all free volume at the same temperature.
    const double heating =
        (liquid_volume * liquid_density * liquid_cv + background_mass * (gas_cv + gas_R) + original.mass * gas_cv) *
            (final_temperature - t0) +
        (shift + p0) * (anchor.volume - original.volume);
    const double extraction = -(
        original.mass * gas_cv * final_temperature + shift * (anchor.volume - b * original.mass) + p0 * anchor.volume);

    Fixture f(Mode::Implicit, atoms);
    auto controls = f.controls(
        [mass = original.mass, extraction](const auto&)
        {
            return Operations{R::QbmmDisappearance{
                0, number, {R::QbmmReservoirExchange{"complete extraction", extraction, {}}, {mass / molar_mass, 0.}}}};
        });
    controls.source = [heating](const auto&, double)
    {
        R::ReactionSourceInput input;
        input.heat.integratedEnergy = heating;
        return input;
    };
    Coupler controller(f.flow, controls);
    const auto trial = controller.preview(dt);
    near(trial.state().thermodynamic_pressure, p0, 5e-9);
    near(trial.diagnostics().external_heat, heating, 1e-13);
    near(trial.diagnostics().transfer_energy, extraction, 1e-13);
    near(trial.diagnostics().external_mass, -original.mass, 1e-13);
    EXPECT_NEAR(trial.diagnostics().flow.pressure_work, 0., .01);
    for (size_t c = 0; c < trial.state().cells.size(); ++c)
    {
        const auto& cell = trial.state().cells[c];
        EXPECT_EQ(cell.phases[1].moles, (std::vector<double>{0., 0.}));
        EXPECT_EQ(cell.phases[1].internal_energy, 0.);
        EXPECT_EQ(cell.phases[1].temperature, 0.);
        EXPECT_EQ(cell.phase_numbers[1], 0.);
        EXPECT_EQ(cell.qbmm_shape[1], R::QbmmShapeState{});
        near(cell.phases[0].temperature, final_temperature, 5e-9);
        near(cell.phases[2].temperature, final_temperature, 5e-9);
        EXPECT_TRUE(trial.final_thermal_evaluations()[c].capillary_redistribution.empty());
        EXPECT_NEAR(total_energy(cell) - total_energy(f.initial.cells[c]), heating + extraction, .01);
    }
    controller.commit(trial);
    near(f.flow->state().time, dt, 1e-13);
}

void check_ordered_chemistry_and_heat(bool moving)
{
    const std::array atoms{Atom{number, 1.}, Atom{number, 2.}};
    static constexpr double extent = .125, external_heat = 150., interphase_heat = 50., conductivity = 2.5;
    Fixture f(Mode::Implicit, atoms, true);
    auto controls = f.controls();
    const double target = moving ? piston_surface(0., dt) : 1.;
    if (moving)
        prescribe_piston(f, controls);
    const auto fp = f.catalog->fingerprint();
    controls.mechanism = std::make_shared<const R::ReactionMechanism>(f.catalog,
        std::vector<R::ReactionDefinition>{
            {42, "liquid isomerization", {{material_id, Phase::Liquid, -1., {}}, {31, Phase::Liquid, 1., {}}}, 0.}},
        f.eos[0]->energy_convention());
    controls.source = [&](const R::CoupledReactionContext& context, double)
    {
        const auto& geometry = context.reaction.environment;
        const auto row = static_cast<Flow::Pack::local_ordinal_type>(context.owned_cell);
        near(geometry.bulkVolume, target / 2., 1e-13);
        if (geometry.location)
        {
            EXPECT_EQ(geometry.location->geometryEpoch, f.mesh->geometry_epoch());
            near(geometry.location->centroid[2], f.mesh->cell_centroid(row).z, 1e-13);
        }
        EXPECT_TRUE(geometry.location);
        R::ReactionSourceInput input;
        input.integratedExtents = {{42, extent}};
        input.heat.integratedEnergy = external_heat;
        return input;
    };
    R::InterphaseConfiguration thermal{{"capillary heat contact", 1, fp},
        {{"liquid-bubble exchange", R::InterphaseStageKind::Heat, {}, {{0, 1}}}}, {nullptr, nullptr, nullptr}, {}};
    controls.interphase = std::make_shared<const R::MixtureInterphaseEventProvider>(R::MixtureInterphaseEventProvider{
        {"prescribed heat exchange", 1, fp}, std::make_shared<const R::InterphaseConfiguration>(std::move(thermal)),
        [&](const R::MixtureInterphaseContext& context)
        {
            const auto row = static_cast<Flow::Pack::local_ordinal_type>(context.owned_cell);
            if (context.location)
            {
                EXPECT_EQ(context.location->geometryEpoch, f.mesh->geometry_epoch());
                near(context.location->centroid[2], f.mesh->cell_centroid(row).z, 1e-13);
            }
            EXPECT_TRUE(context.location);
            return std::vector<std::vector<double>>{{interphase_heat}};
        }});
    int face_calls = 0;
    controls.face_transport = {{"bubble-phase heat conduction", 1, fp, 1, {},
        R::MixtureFourierLaw{"piston contact conductance", 1, fp, [&](const R::MixtureFaceContext& face)
            {
                ++face_calls;
                near(face.area, 1., 1e-13);
                near(face.center[2], target / 2., 1e-13);
                near(face.center_distance, target / 2., 1e-13);
                for (const auto* side : {&face.owner, &face.neighbor})
                {
                    near(side->bulk_volume, target / 2., 1e-13);
                    // An identical two-node support with equal weights is preserved by upwinding each moment.
                    const double count = side->physical_moles[0] * molar_mass / (3. * mass_scale);
                    const std::array support{Atom{count, 1.}, Atom{count, 2.}};
                    const auto ref = reference_family(support, side->temperature, side->absolute_pressure);
                    near(side->phase_volume, ref.volume);
                    near(side->density, ref.mass / ref.volume);
                }
                return conductivity * face.area / face.center_distance;
            }}}};
    Coupler controller(f.flow, controls);
    const auto trial = controller.preview(dt);
    ASSERT_TRUE(trial.interphase_receipt());
    ASSERT_EQ(trial.final_thermal_evaluations().size(), f.mesh->num_owned_cells());
    ASSERT_EQ(trial.diagnostics().reaction_extents.size(), 1u);
    near(trial.diagnostics().reaction_extents[0], 2. * extent, 1e-13);
    near(trial.diagnostics().external_heat, 2. * external_heat, 1e-13);
    EXPECT_GT(f.sum(face_calls), 0);

    double energy_change = 0.;
    std::array<double, 2> temperatures{}, face_energy{};
    for (size_t c = 0; c < trial.state().cells.size(); ++c)
    {
        const auto local = static_cast<Flow::Pack::local_ordinal_type>(c);
        const std::size_t layer = f.mesh->cell_centroid(local).z > .5;
        const auto& cell = trial.state().cells[c];
        const auto& transported = trial.transport_snapshot().cells[c];
        const auto& plan = trial.interphase_receipt()->cells[c];
        const auto& evaluation = trial.final_thermal_evaluations()[c];
        EXPECT_NEAR(cell.phases[0].moles[0], transported.phases[0].moles[0] - extent, 1e-9);
        near(cell.phases[0].moles[1], extent, 1e-11);
        near(*cell.phase_numbers[1], *transported.phases[1].population_number, 1e-13);
        near(cell.qbmm_shape[1]->H2, transported.phases[1].qbmm_shape->H2, 1e-13);
        near(cell.qbmm_shape[1]->H3, transported.phases[1].qbmm_shape->H3, 1e-13);
        near(static_cast<double>(evaluation.raw_conductive_heat[0]), -interphase_heat, 1e-13);
        near(static_cast<double>(evaluation.raw_conductive_heat[1]), interphase_heat, 1e-13);
        near(trial.transport_snapshot().old_control_volumes[c], .5, 1e-13);
        near(trial.transport_snapshot().new_control_volumes[c], target / 2., 1e-13);
        temperatures[layer] = cell.phases[1].temperature;
        face_energy[layer] = std::accumulate(plan.raw_static_energy[1].begin(), plan.raw_static_energy[1].end(), 0.);
        energy_change += total_energy(cell) - total_energy(f.initial.cells[c]);
    }
    const double lower_temperature = f.sum(temperatures[0]), upper_temperature = f.sum(temperatures[1]);
    const double expected_face_energy = dt * conductivity * (upper_temperature - lower_temperature) / (target / 2.);
    EXPECT_GT(expected_face_energy, 0.);
    EXPECT_NEAR(f.sum(face_energy[0]), expected_face_energy, 1e-6);
    EXPECT_NEAR(f.sum(face_energy[1]), -expected_face_energy, 1e-6);
    EXPECT_NEAR(f.sum(energy_change), 2. * external_heat + trial.diagnostics().flow.pressure_work, .02);
    if (moving)
    {
        const int calls = face_calls;
        controller.commit(trial);
        EXPECT_EQ(face_calls, calls);
        for (size_t c = 0; c < f.mesh->num_owned_cells(); ++c)
            near(f.mesh->cell_volume(static_cast<Flow::Pack::local_ordinal_type>(c)), target / 2., 1e-13);
    }
}

TEST(QbmmCapillarySources, OrderedChemistryFourierAndInterphaseHeatFollowTheCapillaryEndpoint)
{
    check_ordered_chemistry_and_heat(false);
}

TEST(QbmmCapillarySources, MovingChemistryFourierAndInterphaseUseTrialGeometry)
{
    check_ordered_chemistry_and_heat(true);
}
} // namespace
