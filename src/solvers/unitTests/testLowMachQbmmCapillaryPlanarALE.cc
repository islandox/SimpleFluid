/** Prescribed planar ALE capillary transport, work, and restart contracts. */
#include "QbmmPoolTestSupport.hh"
#include "QbmmRestartTestSupport.hh"
#include "geometry/mesh/OrthogonalCartesian3D.hh"
#include "solvers/ReactingMixtureCoupler.hh"
#include "utils/testing_environment.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace
{
using namespace SimpleFluid;
namespace R = Reacting;
namespace IO = Testing::QbmmRestart;
using Flow = R::LowMachMixtureSolver;
using Coupler = R::ReactingMixtureCoupler;
using Model = R::QbmmModelOptions;
using LO = Flow::Pack::local_ordinal_type;
using Phase = R::SpeciesPhase;
const auto environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);

constexpr double p0 = 64., t0 = 8., cv = 2., gas_R = 1., liquid_density = 16.;
constexpr double sigma0 = .45, mass_scale = .125, sphere = 4. * std::numbers::pi / 3.;
constexpr double dt = .125;
constexpr R::SpeciesId species = 47;

enum class Mode
{
    Shared,
    SuppliedSlip,
    Linear,
    TvdMc
};
constexpr std::array modes{Mode::Shared, Mode::SuppliedSlip, Mode::Linear, Mode::TvdMc};

void near(double actual, double expected, double scale, double tolerance = 3e-8)
{
    EXPECT_NEAR(actual, expected, tolerance * scale);
}

struct Gas
{
    double b = 0., shift = 0.;
};

struct Node
{
    double radius, volume, pressure, energy;
};

Node node(double mass, double temperature, double pressure, double tension, Gas gas)
{
    // A shifted Noble–Abel gas satisfies (v/m - b)(p + 2 sigma/r + shift) = R T.
    // Solve in radius space rather than using the production pressure-space kernel.
    double lower = std::cbrt(mass * gas.b / sphere);
    double upper = std::cbrt(mass * (gas.b + gas_R * temperature / (pressure + gas.shift)) / sphere);
    for (int i = 0; i < 56; ++i)
    {
        const double r = std::midpoint(lower, upper);
        const double v = sphere * r * r * r;
        if ((v - mass * gas.b) * ((pressure + gas.shift) * r + 2. * tension) < mass * gas_R * temperature * r)
            lower = r;
        else
            upper = r;
    }
    const double r = std::midpoint(lower, upper), v = sphere * r * r * r;
    return {r, v, pressure + 2. * tension / r, mass * cv * temperature + gas.shift * (v - mass * gas.b)};
}

struct OracleState
{
    double pressure, temperature, energy, volume;
};

OracleState reference_step(
    double old_energy, double old_volume, double new_volume, double liquid_mass, double weight, double tension, Gas gas)
{
    const double target_gas_volume = new_volume - liquid_mass / liquid_density;
    // At prescribed total volume the pressure-sensitive contribution to U is known directly.
    const double gas_mass = 5. * weight * mass_scale, heat_capacity = cv * (liquid_mass + gas_mass);
    const auto evaluate = [&](double pressure)
    {
        const double energy = std::fma(-pressure, new_volume - old_volume, old_energy);
        const double temperature = (energy - gas.shift * (target_gas_volume - gas_mass * gas.b)) / heat_capacity;
        const auto small = node(mass_scale, temperature, pressure, tension, gas);
        const auto large = node(3. * mass_scale, temperature, pressure, tension, gas);
        return OracleState{
            pressure, temperature, energy, liquid_mass / liquid_density + weight * (2. * small.volume + large.volume)};
    };
    double lower = 32., upper = 112.;
    EXPECT_GT(evaluate(lower).volume, new_volume);
    EXPECT_LT(evaluate(upper).volume, new_volume);
    for (int i = 0; i < 56; ++i)
    {
        const double pressure = std::midpoint(lower, upper);
        if (evaluate(pressure).volume > new_volume)
            lower = pressure;
        else
            upper = pressure;
    }
    return evaluate(std::midpoint(lower, upper));
}

struct Scenario
{
    Mode mode = Mode::Shared;
    Gas gas;
    bool capillary = true;
    double tension = sigma0;
    std::optional<double> gravity;
    bool coupled = false;
    bool hydrostatic = false;
    bool stratified = false;
    bool anchored_motion = false;
    size_t cells = 1;
    double wall_speed = -.015625;
    std::string target_identity = "prescribed capillary test lid";
    std::uint64_t target_revision = 1;
    double minimum_gas_pressure = 16.;
};

struct Vessel
{
    Scenario setup;
    std::shared_ptr<Flow::Mesh> mesh;
    std::shared_ptr<const R::SpeciesCatalog> catalog;
    std::vector<std::shared_ptr<const R::MixtureThermodynamics>> eos;
    Flow::Options options;
    PlanarALEMeshMotionOptions motion_options;
    std::shared_ptr<Flow> flow;
    std::unique_ptr<Flow::PlanarMotion> motion;
    std::unique_ptr<Coupler> controller;

    explicit Vessel(Scenario spec = {}) : setup(std::move(spec))
    {
        const auto comm = Tpetra::getDefaultComm();
        const auto ranks = static_cast<size_t>(comm->getSize());
        for (const char* key : {"SIMPLEFLUID_CAPILLARY_RANKS", "SIMPLEFLUID_CAPILLARY_ALE_RESTART_RANKS"})
            if (const char* expected = std::getenv(key))
                EXPECT_EQ(ranks, std::stoul(expected));
        ArrReal edges;
        for (size_t i = 0; i <= setup.cells; ++i)
            edges.push_back(double(i) / setup.cells);
        mesh = std::make_shared<Flow::Mesh>(
            std::make_shared<Flow::Mesh::Cartesian>(Vec3D<ArrReal>{ArrReal{0., 1.}, ArrReal{0., 1.}, edges}),
            Flow::Mesh::DistributionOptions{
                .allow_empty_partitions = true, .orthogonal_partitions = std::array<size_t, 3>{1, 1, ranks}});
        EXPECT_EQ(sum(static_cast<int>(mesh->num_owned_cells() == 0)), int(ranks - std::min(ranks, setup.cells)));
        catalog = std::make_shared<const R::SpeciesCatalog>(std::vector<R::SpeciesDefinition>{{species,
            "capillary piston material", 1., {{"X", 1}}, {Phase::Liquid, Phase::Dispersed, Phase::Resolved}}});
        constexpr R::ThermodynamicBounds bounds{2., 16., 16., 144.};
        const R::ThermodynamicBounds gas_bounds{2., 16., setup.minimum_gas_pressure, 144.};
        auto liquid = R::make_linear_compressible_mixture_liquid(catalog, bounds,
            [](auto) { return R::LinearCompressibleMixtureLiquid{t0, p0, liquid_density, cv, 0., 0., cv * t0}; });
        std::shared_ptr<const R::MixtureThermodynamics> gas;
        if (setup.gas.b > 0.)
            gas = std::make_shared<const R::MixtureThermodynamics>(catalog, gas_bounds, R::EOSKind::Gas,
                [g = setup.gas](double t, double p, std::span<const double>)
                {
                    const double q = p + g.shift, v = g.b + gas_R * t / q, rho = 1. / v;
                    const double vt = gas_R / q, vp = -gas_R * t / (q * q);
                    const double e = cv * t + g.shift * (v - g.b);
                    return R::MixtureThermodynamicPoint{
                        rho, e, e + p * v, cv + g.shift * vt, g.shift * vp, -vt * rho * rho, -vp * rho * rho, {p}, {}};
                });
        else
            gas = R::make_ideal_gas_mixture(
                catalog, {{cv, t0, cv * t0}}, gas_bounds, R::EnergyConvention::IncludesFormationEnergy, gas_R);
        eos = {liquid, gas};
        options.minimum_pressure = bounds.minimum_pressure;
        options.maximum_pressure = bounds.maximum_pressure;
        options.linear.preconditioner = LinearPreconditioner::None;
        options.linear.tolerance = 1e-12;
        options.phase_roles = {{Flow::PhaseRole::BulkLiquid, "liquid"}, {Flow::PhaseRole::DispersedGas, "bubbles"}};
        options.qbmm_eos_law_identities = {R::ThermalLawIdentity{"piston liquid", 1, catalog->fingerprint()},
            R::ThermalLawIdentity{"piston gas", 1, catalog->fingerprint()}};
        options.qbmm_families = {
            nullptr, std::make_shared<const R::QbmmPopulationSchema>(catalog, catalog->fingerprint(), "bubbles",
                         options.phase_roles[1], mass_scale, std::vector<R::QbmmMassFraction>{{species, 1.}})};
        options.qbmm_model.capillarity = setup.capillary;
        if (setup.capillary)
            options.qbmm_surface_tension_laws = {
                nullptr, std::make_shared<const R::SurfaceTensionLaw>(
                             R::make_constant_surface_tension_law(setup.tension, "piston capillary tension"))};
        if (setup.mode == Mode::SuppliedSlip)
            options.qbmm_model.velocity = Model::Velocity::SuppliedPhaseSlip;
        if (setup.mode == Mode::Linear || setup.mode == Mode::TvdMc)
            options.qbmm_model.family_transport = Model::FamilyTransport::RealizableLinearSSPRK2;
        if (setup.mode == Mode::TvdMc)
            options.qbmm_model.linear_slope_limiter = Model::LinearSlopeLimiter::TvdMc;
        if (setup.anchored_motion)
            motion_options.deformation_start_elevation = .25;
        flow = std::make_shared<Flow>(mesh, eos, options);
        Flow::State state;
        state.thermodynamic_pressure = p0;
        state.qbmm_families = {std::nullopt, Flow::qbmm_family_stamp(*options.qbmm_families[1])};
        for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
        {
            const auto id = static_cast<LO>(c);
            const double volume = mesh->cell_volume(id), z = mesh->cell_centroid(id).z;
            const double pressure = p0 + (setup.hydrostatic ? setup.gravity.value_or(0.) * 12. * (z - .5) : 0.);
            const auto a = node(mass_scale, t0, pressure, tension(), setup.gas);
            const auto b = node(3. * mass_scale, t0, pressure, tension(), setup.gas);
            const double family_volume = 2. * a.volume + b.volume;
            const double density = setup.stratified ? 12. + (z - .5) : 12.;
            const double weight =
                volume * (liquid_density - density) / (liquid_density * family_volume - 5. * mass_scale);
            const double liquid_mass = liquid_density * (volume - weight * family_volume);
            auto& cell = state.cells.emplace_back();
            cell.mechanical_pressure = pressure - p0;
            cell.phases = {{liquid, {liquid_mass}, pressure, liquid_mass * cv * t0, t0},
                {gas, {weight * 5. * mass_scale}, pressure, weight * (2. * a.energy + b.energy), t0}};
            cell.phase_numbers = {std::nullopt, 3. * weight};
            cell.qbmm_shape = {std::nullopt, R::QbmmShapeState{11. * weight, 29. * weight}};
            if (setup.mode == Mode::SuppliedSlip)
            {
                cell.drift_velocity.resize(eos.size());
                // The middle layer drives a relative stream with stationary drift at both walls.
                if (setup.cells == 3 && z > 1. / 3. && z < 2. / 3.)
                    cell.drift_velocity[1].z = .001;
            }
        }
        flow->initialize(std::move(state));

        if (setup.coupled || setup.gravity)
        {
            R::ReactingMixtureOptions controls;
            controls.mechanism = std::make_shared<const R::ReactionMechanism>(
                catalog, std::vector<R::ReactionDefinition>{}, gas->energy_convention());
            controls.phases = {{Phase::Liquid, {}, {}}, {Phase::Dispersed, "bubbles", {}}};
            controls.source_identity = "inert moving capillary piston";
            if (setup.gravity)
                controls.body_acceleration = Flow::Vector{0., 0., *setup.gravity};
            controls.planar_motion = std::make_shared<const R::MixturePlanarMotionProvider>(
                R::MixturePlanarMotionProvider{mesh, motion_options, setup.target_identity, setup.target_revision,
                    [speed = setup.wall_speed](double time, double step) { return 1. + speed * (time + step); }});
            controller = std::make_unique<Coupler>(flow, controls);
        }
        else
            motion = std::make_unique<Flow::PlanarMotion>(mesh, motion_options);
    }

    template<class T> T sum(T local) const
    {
        T global{};
        Teuchos::reduceAll(*mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local, &global);
        return global;
    }

    double tension() const { return setup.capillary ? setup.tension : 0.; }
    double target(double h) const { return 1. + setup.wall_speed * (flow->state().time + h); }

    double height() const
    {
        double local = 0.;
        for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
            local += mesh->cell_volume(static_cast<LO>(c));
        return sum(local);
    }

    double energy() const
    {
        double local = 0.;
        for (const auto& cell : flow->state().cells)
            for (const auto& phase : cell.phases)
                local += phase.internal_energy;
        return sum(local);
    }

    template<class Check> void step(double h, Check&& check)
    {
        if (controller)
        {
            const auto trial = controller->preview(h);
            check(trial.state(), trial.transport_snapshot(), trial.owned_phase_transport(),
                controller->qbmm_report(trial), trial.diagnostics().flow);
            controller->commit(trial);
        }
        else
        {
            const auto trial = flow->preview_ale(h, *motion, target(h));
            check(trial.state(), trial.transport_snapshot(), trial.owned_phase_transport(), flow->qbmm_report(trial),
                trial.diagnostics());
            flow->commit_ale(trial, *motion);
        }
    }

    void advance(double h = dt)
    {
        step(h, [](const auto&...) {});
    }
    Flow::QbmmReport report() const { return controller ? controller->qbmm_report() : flow->qbmm_report(); }

    std::vector<std::byte> archive() const
    {
        return controller ? controller->serialize_qbmm_restart()
                          : flow->serialize_qbmm_restart(*motion, setup.target_identity, setup.target_revision);
    }

    void restore(std::span<const std::byte> image)
    {
        if (controller)
            controller->restore_qbmm_restart(image);
        else
            flow->restore_qbmm_restart(image, *motion, setup.target_identity, setup.target_revision);
    }
};

void check_report(const Vessel& f, const Flow::State& state, const Flow::QbmmReport& report,
    const Flow::TransportSnapshot* interval = nullptr)
{
    EXPECT_EQ(report.capillary_energy_basis.has_value(), f.setup.capillary);
    if (!f.setup.capillary)
        return;
    EXPECT_EQ(report.capillary_energy_basis, R::QbmmCapillaryEnergyBasis::MechanicalGasInternalEnergy);
    double local = std::numeric_limits<double>::infinity(), global = 0.;
    for (size_t c = 0; c < state.cells.size(); ++c)
    {
        const auto& row = *report.cells.at(c).families.at(1);
        const auto& phase = state.cells[c].phases[1];
        if (!row.capillary)
        {
            EXPECT_TRUE(row.quadrature.status == R::InversionStatus::Absent);
            continue;
        }
        const auto& capillary = *row.capillary;
        near(capillary.carrier_pressure_pa, phase.absolute_pressure, p0);
        near(capillary.surface_tension_N_per_m, f.tension(), sigma0);
        near(capillary.surface_internal_energy_j, 0., std::abs(phase.internal_energy));
        near(capillary.conserved_energy_j, phase.internal_energy, std::abs(phase.internal_energy));
        double volume = 0., energy = 0., minimum = 1.;
        for (size_t a = 0; a < std::min<size_t>(capillary.nodes.size(), capillary.active_atoms); ++a)
        {
            const auto& atom = row.quadrature.atoms[a];
            const double mass = atom.mass_over_scale * mass_scale;
            const auto ref = node(mass, phase.temperature, phase.absolute_pressure, f.tension(), f.setup.gas);
            const auto& actual = capillary.nodes[a];
            near(actual.count, atom.count, atom.count);
            near(actual.mass_kg_per_bubble, mass, mass);
            near(actual.radius_m, ref.radius, ref.radius);
            near(actual.absolute_pressure_pa, ref.pressure, p0);
            near(actual.volume_m3, ref.volume, ref.volume);
            near(actual.density_kg_per_m3, mass / ref.volume, mass / ref.volume);
            const double v = ref.volume / mass, q = ref.pressure + f.setup.gas.shift;
            const double margin = 1. - (ref.pressure - phase.absolute_pressure) * (v - f.setup.gas.b) / (3. * v * q);
            near(actual.stability_margin, margin, 1.);
            minimum = std::min(minimum, margin);
            volume += atom.count * ref.volume;
            energy += atom.count * ref.energy;
        }
        near(row.phase_volume_m3, volume, report.cells[c].bulk_volume_m3);
        near(capillary.gas_internal_energy_j, energy, std::abs(energy));
        near(capillary.minimum_stability_margin, minimum, 1.);
        local = std::min(local, minimum);
        if (interval)
        {
            EXPECT_TRUE(capillary.work_volume_difference_m3.has_value());
            if (capillary.work_volume_difference_m3)
                near(*capillary.work_volume_difference_m3,
                    volume - interval->cells[c].phases[1].advected_material_volume, report.cells[c].bulk_volume_m3);
        }
    }
    Teuchos::reduceAll(*f.mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MIN, 1, &local, &global);
    const auto reduced = report.families.at(1)->minimum_capillary_stability_margin;
    EXPECT_EQ(reduced.has_value(), std::isfinite(global));
    if (reduced)
        near(*reduced, global, 1.);
}

std::uint64_t word(std::span<const std::byte> image, size_t index)
{
    std::uint64_t result = 0;
    for (size_t i = 0; i < 8; ++i)
        result |= std::to_integer<std::uint64_t>(image[index * 8 + i]) << (8 * i);
    return result;
}

void check_tag(std::span<const std::byte> image, Mode mode)
{
    ASSERT_GE(image.size(), 24u);
    EXPECT_EQ(word(image, 1), 11u);
    EXPECT_EQ(word(image, 2), 20u + static_cast<unsigned>(mode));
}

void compare_endpoint(const Vessel& actual, const Vessel& expected)
{
    near(actual.height(), expected.height(), 1.);
    const auto& a = actual.flow->state();
    const auto& b = expected.flow->state();
    near(a.time, b.time, 1.);
    near(a.thermodynamic_pressure, b.thermodynamic_pressure, p0);
    ASSERT_EQ(a.cells.size(), b.cells.size());
    for (size_t c = 0; c < a.cells.size(); ++c)
    {
        near((a.cells[c].velocity - b.cells[c].velocity).norm(), 0., 1.);
        near(a.cells[c].mechanical_pressure, b.cells[c].mechanical_pressure, p0);
        near(*a.cells[c].phase_numbers[1], *b.cells[c].phase_numbers[1], *b.cells[c].phase_numbers[1]);
        near(a.cells[c].qbmm_shape[1]->H2, b.cells[c].qbmm_shape[1]->H2, b.cells[c].qbmm_shape[1]->H2);
        near(a.cells[c].qbmm_shape[1]->H3, b.cells[c].qbmm_shape[1]->H3, b.cells[c].qbmm_shape[1]->H3);
        for (size_t p = 0; p < a.cells[c].phases.size(); ++p)
        {
            const auto& x = a.cells[c].phases[p];
            const auto& y = b.cells[c].phases[p];
            near(x.absolute_pressure, y.absolute_pressure, p0);
            near(x.temperature, y.temperature, t0);
            near(x.internal_energy, y.internal_energy, y.internal_energy);
            near(x.moles[0], y.moles[0], y.moles[0]);
        }
    }
    for (const auto id : actual.flow->volume_flux().owned_face_ids())
        near(actual.flow->volume_flux().owned_value(id), expected.flow->volume_flux().owned_value(id), 1.);
}

double check_piston_step(Vessel& f, double h)
{
    const auto accepted = f.flow->state();
    const double previous_energy = f.energy(), previous_height = f.height(), next_height = f.target(h);
    const double liquid = f.sum(accepted.cells.empty() ? 0. : accepted.cells[0].phases[0].moles[0]);
    const double weight = f.sum(accepted.cells.empty() ? 0. : *accepted.cells[0].phase_numbers[1] / 3.);
    const auto expected =
        reference_step(previous_energy, previous_height, next_height, liquid, weight, f.tension(), f.setup.gas);

    f.step(h,
        [&](const Flow::State& state, const Flow::TransportSnapshot& snapshot,
            std::span<const Flow::PhaseFaceTransport> faces, const Flow::QbmmReport& report,
            const Flow::Diagnostics& diagnostics)
        {
            // The live geometry remains on the accepted surface until commit.
            near(f.height(), previous_height, 1., 1e-13);
            check_report(f, state, report, &snapshot);
            near(state.thermodynamic_pressure, expected.pressure, p0);
            const double work = -expected.pressure * (next_height - previous_height);
            near(diagnostics.pressure_work, work, p0, 8e-8);
            EXPECT_LE(diagnostics.maximum_continuity_residual, f.options.continuity_tolerance);
            EXPECT_LE(diagnostics.maximum_occupancy_error, f.options.volume_relative_tolerance);
            EXPECT_EQ(diagnostics.body_acceleration_m_per_s2.has_value(), f.setup.gravity.has_value());
            if (f.setup.gravity)
            {
                EXPECT_TRUE(diagnostics.impulse_parts);
                if (diagnostics.impulse_parts)
                    near(diagnostics.impulse_parts->body.z, *f.setup.gravity * (liquid + 5. * weight * mass_scale) * h,
                        16. * std::abs(*f.setup.gravity) * h, 1e-10);
            }
            for (size_t c = 0; c < state.cells.size(); ++c)
            {
                near(snapshot.old_control_volumes[c], previous_height, 1., 1e-13);
                near(snapshot.new_control_volumes[c], next_height, 1., 1e-13);
                near(snapshot.cells[c].phases[1].advected_material_volume, previous_height - liquid / liquid_density,
                    1., 1e-12);
                near(state.cells[c].phases[0].temperature, expected.temperature, t0);
                near(state.cells[c].phases[1].temperature, expected.temperature, t0);
                near(state.cells[c].phases[1].moles[0], 5. * weight * mass_scale, 5. * weight * mass_scale, 1e-12);
                near(*state.cells[c].phase_numbers[1], 3. * weight, 3. * weight, 1e-12);
                near(state.cells[c].qbmm_shape[1]->H2, 11. * weight, 11. * weight, 1e-12);
                near(state.cells[c].qbmm_shape[1]->H3, 29. * weight, 29. * weight, 1e-12);
            }
            double swept = 0.;
            for (const auto& face : faces)
            {
                swept += face.mesh_volume_flux;
                near(face.carrier_volume_flux, face.mesh_volume_flux, 1., 1e-12);
                near(face.qbmm_flux[1]->material_volume_flux, 0., 1., 1e-12);
                near(face.qbmm_flux[1]->population_number_flux, 0., 1., 1e-12);
            }
            near(f.sum(swept) * h, next_height - previous_height, 1., 1e-13);
        });
    near(f.height(), next_height, 1., 1e-13);
    near(f.energy(), expected.energy, previous_energy);
    const auto report = f.report();
    EXPECT_EQ(report.receipt_history, Flow::QbmmReceiptHistory::Available);
    for (const auto& cell : report.cells)
    {
        const auto difference = cell.families[1]->capillary->work_volume_difference_m3;
        EXPECT_TRUE(difference);
        if (difference)
            near(*difference, next_height - previous_height, 1.);
    }
    return f.flow->state().thermodynamic_pressure;
}

TEST(QbmmCapillaryPlanarALE, PistonCompressionAndExpansionMatchIndependentCapillaryWork)
{
    for (const auto mode : modes)
        for (const auto gas : {Gas{}, Gas{.004, 12.}})
            for (double speed : {-.125, .125})
            {
                SCOPED_TRACE(testing::Message()
                             << "mode " << int(mode) << ", pressure shift " << gas.shift << ", lid speed " << speed);
                Vessel f({.mode = mode, .gas = gas, .wall_speed = speed});
                check_piston_step(f, dt);
            }

    const Scenario spec{.mode = Mode::TvdMc, .gas = {.004, 12.}, .gravity = -.125, .wall_speed = -.125};
    Vessel coarse(spec), fine(spec);
    const double coarse_pressure = check_piston_step(coarse, dt);
    double fine_pressure = 0.;
    for (int i = 0; i < 4; ++i)
        fine_pressure = check_piston_step(fine, dt / 4.);
    Vessel reference(spec);
    const auto& old = reference.flow->state();
    const double liquid = reference.sum(old.cells.empty() ? 0. : old.cells[0].phases[0].moles[0]);
    const double weight = reference.sum(old.cells.empty() ? 0. : *old.cells[0].phase_numbers[1] / 3.);
    double energy = reference.energy(), surface = 1., pressure = 0.;
    for (int i = 1; i <= 128; ++i)
    {
        const double next = 1. + spec.wall_speed * dt * (double(i) / 128.);
        const auto update = reference_step(energy, surface, next, liquid, weight, sigma0, spec.gas);
        surface = next;
        energy = update.energy;
        pressure = update.pressure;
    }
    EXPECT_LT(std::abs(fine_pressure - pressure), .4 * std::abs(coarse_pressure - pressure));
}

TEST(QbmmCapillaryPlanarALE, InteriorPacketsKeepAdvectedWorkOnGhostedDeformingColumns)
{
    using Face = Flow::Traits::scalar_face_type;
    for (const auto mode : modes)
        for (auto gravity : {std::optional<double>{}, std::optional<double>{0.}})
        {
            SCOPED_TRACE(testing::Message() << "mode " << int(mode) << ", forced " << bool(gravity));
            const bool supplied = mode == Mode::SuppliedSlip;
            Vessel f({.mode = mode,
                .gas = {.004, 12.},
                .gravity = gravity,
                .anchored_motion = true,
                .cells = supplied ? size_t{3} : size_t{2}});
            const auto old = f.report();
            const double initial_energy = f.energy(), displacement = f.target(dt) - 1.;
            f.step(dt,
                [&](const Flow::State& state, const Flow::TransportSnapshot& snapshot,
                    std::span<const Flow::PhaseFaceTransport> faces, const Flow::QbmmReport& report,
                    const Flow::Diagnostics& diagnostics)
                {
                    check_report(f, state, report, &snapshot);
                    Face material(f.mesh, 0., "capillary test work rate"),
                        count(f.mesh, 0., "capillary test count rate");
                    double local_rate = 0., local_slip = 0.;
                    for (const auto face : material.owned_face_ids())
                    {
                        const auto& receipt = faces[material.owned_row(face)];
                        const auto& packet = *receipt.qbmm_flux[1];
                        material.set_owned_value(face, packet.material_volume_flux);
                        count.set_owned_value(face, packet.population_number_flux);
                        if (f.mesh->is_interior_face(face))
                        {
                            const double normal = f.mesh->face_normal(face).z;
                            const double deformation = (f.mesh->face_centroid(face).z - .25) / .75;
                            near(receipt.mesh_volume_flux * dt, normal * displacement * deformation, 1., 1e-13);
                            local_rate += std::abs(packet.material_volume_flux);
                            if (supplied)
                                local_slip += std::abs(receipt.phase_volume_flux[1] - receipt.carrier_volume_flux);
                        }
                        else
                        {
                            near(packet.material_volume_flux, 0., 1., 1e-13);
                            near(receipt.carrier_volume_flux, receipt.mesh_volume_flux, 1., 1e-13);
                        }
                    }
                    material.sync_ghosts();
                    count.sync_ghosts();
                    EXPECT_GT(f.sum(local_rate), 1e-8);
                    if (supplied)
                        EXPECT_GT(f.sum(local_slip), 1e-4);
                    double local_work = 0.;
                    for (size_t c = 0; c < state.cells.size(); ++c)
                    {
                        const auto id = static_cast<LO>(c);
                        const auto& transported = snapshot.cells[c].phases[1];
                        const auto& endpoint = *report.cells[c].families[1];
                        const auto& before = *old.cells[c].families[1];
                        double divergence = 0., count_divergence = 0.;
                        for (const auto face : f.mesh->faces(id))
                        {
                            const double sign = f.mesh->owner_cell(face) == id ? 1. : -1.;
                            divergence += sign * material.local_value(face);
                            count_divergence += sign * count.local_value(face);
                        }
                        const double work_volume = before.phase_volume_m3 - dt * divergence;
                        near(transported.advected_material_volume, work_volume, .5, 2e-12);
                        near(endpoint.moments[0], before.moments[0] - dt * count_divergence, before.moments[0], 2e-11);
                        const double liquid_volume = state.cells[c].phases[0].moles[0] / liquid_density;
                        near(snapshot.new_control_volumes[c], liquid_volume + endpoint.phase_volume_m3, .5);
                        const double p = state.cells[c].phases[1].absolute_pressure;
                        const auto& transported_liquid = snapshot.cells[c].phases[0];
                        const double work = -p * ((endpoint.phase_volume_m3 - work_volume) +
                                                     (liquid_volume - transported_liquid.advected_material_volume));
                        // Common temperature determines how each phase holds the work.
                        const double delta_energy =
                            (state.cells[c].phases[1].internal_energy - transported.internal_energy) +
                            (state.cells[c].phases[0].internal_energy - transported_liquid.internal_energy);
                        near(delta_energy, work, p0);
                        local_work += work;
                    }
                    near(diagnostics.pressure_work, f.sum(local_work), p0);
                    EXPECT_LE(diagnostics.maximum_continuity_residual, f.options.continuity_tolerance);
                    near(
                        initial_energy + diagnostics.pressure_work,
                        [&]
                        {
                            double local = 0.;
                            for (const auto& cell : state.cells)
                                for (const auto& phase : cell.phases)
                                    local += phase.internal_energy;
                            return f.sum(local);
                        }(),
                        initial_energy);
                });
        }
}

TEST(QbmmCapillaryPlanarALE, HydrostaticColumnsAndBuoyancyUseTheMovingGravityPath)
{
    for (const auto mode : modes)
        for (auto gravity : {std::optional<double>{}, std::optional<double>{0.}, std::optional<double>{-.125}})
        {
            Vessel f({.mode = mode, .gravity = gravity, .hydrostatic = true, .cells = 2, .wall_speed = 0.});
            const auto initial = f.flow->state();
            f.advance();
            const auto report = f.report();
            for (size_t c = 0; c < initial.cells.size(); ++c)
            {
                const auto& cell = f.flow->state().cells[c];
                near(cell.velocity.norm(), 0., 1., 1e-9);
                near(cell.phases[1].absolute_pressure, initial.cells[c].phases[1].absolute_pressure, p0, 1e-9);
            }
            EXPECT_EQ(report.body_acceleration_m_per_s2.has_value(), gravity.has_value());
            if (gravity)
            {
                EXPECT_TRUE(report.external_impulses_kg_m_per_s);
                if (report.external_impulses_kg_m_per_s)
                    near(report.external_impulses_kg_m_per_s->body.z, 12. * *gravity * dt, 1., 1e-10);
            }
        }

    Vessel moving({.mode = Mode::Shared, .gravity = -.5, .stratified = true, .cells = 2});
    moving.advance();
    std::array<double, 2> pressure{};
    for (size_t c = 0; c < moving.mesh->num_owned_cells(); ++c)
    {
        const bool upper = moving.mesh->cell_centroid(static_cast<LO>(c)).z > .5;
        pressure[upper] = moving.flow->state().cells[c].mechanical_pressure;
    }
    EXPECT_GT(moving.sum(pressure[0]) - moving.sum(pressure[1]), 1.);
    near(moving.height(), 1. + moving.setup.wall_speed * dt, 1., 1e-13);
}

TEST(QbmmCapillaryPlanarALE, PortableContinuation)
{
    const auto comm = Tpetra::getDefaultComm();
    const auto* writer = std::getenv("SIMPLEFLUID_CAPILLARY_ALE_RESTART_WRITE");
    const auto* reader = std::getenv("SIMPLEFLUID_CAPILLARY_ALE_RESTART_READ");
    for (const auto mode : modes)
        for (auto gravity : {std::optional<double>{}, std::optional<double>{-.125}})
        {
            SCOPED_TRACE(testing::Message() << "mode " << int(mode) << ", forced " << bool(gravity));
            const Scenario spec{.mode = mode, .gas = {.004, 12.}, .gravity = gravity};
            const std::string prefix = "." + std::to_string(int(mode)) + (gravity ? ".forced" : ".unforced");
            const std::string saved = prefix + ".saved", expected = prefix + ".continued";
            Vessel original(spec), resumed(spec);
            std::vector<std::byte> image;
            if (reader)
            {
                image = IO::read_restart(*comm, reader, saved.c_str());
                original.restore(IO::read_restart(*comm, reader, expected.c_str()));
            }
            else
            {
                original.advance();
                image = original.archive();
                original.advance();
                original.advance();
                if (writer)
                {
                    IO::write_restart(*comm, writer, saved.c_str(), image);
                    IO::write_restart(*comm, writer, expected.c_str(), original.archive());
                }
            }
            check_tag(image, mode);
            resumed.restore(image);
            const auto restored = resumed.report();
            EXPECT_EQ(restored.receipt_history, Flow::QbmmReceiptHistory::UnavailableAfterPortableRestart);
            EXPECT_FALSE(restored.interval);
            EXPECT_EQ(restored.provenance.controller_configuration_signature.has_value(), gravity.has_value());
            EXPECT_EQ(restored.body_acceleration_m_per_s2.has_value(), gravity.has_value());
            for (const auto& cell : restored.cells)
                EXPECT_FALSE(cell.families[1]->capillary->work_volume_difference_m3);
            resumed.advance();
            resumed.advance();
            compare_endpoint(resumed, original);
            check_tag(resumed.archive(), mode);
        }
}

TEST(QbmmCapillaryPlanarALE, PortableRestoreUsesNodePressuresForGasValidation)
{
    const Scenario spec{.gas = {.004, 12.}, .minimum_gas_pressure = 66.};
    Vessel f(spec), resumed(spec);
    f.advance();
    const auto report = f.report();
    for (const auto& cell : report.cells)
    {
        const auto& capillary = *cell.families[1]->capillary;
        EXPECT_LT(capillary.carrier_pressure_pa, spec.minimum_gas_pressure);
        for (size_t a = 0; a < capillary.active_atoms; ++a)
            EXPECT_GT(capillary.nodes[a].absolute_pressure_pa, spec.minimum_gas_pressure);
    }
    resumed.restore(f.archive());
    resumed.advance();
    f.advance();
    compare_endpoint(resumed, f);
}

TEST(QbmmCapillaryPlanarALE, IdenticallyZeroLawUsesPlanarV11AndReplaysCommonPressure)
{
    for (const auto mode : modes)
        for (auto gravity : {std::optional<double>{}, std::optional<double>{0.}})
        {
            const Scenario spec{.mode = mode, .tension = 0., .gravity = gravity};
            auto common_spec = spec;
            common_spec.capillary = false;
            Vessel original(spec), resumed(spec), common(common_spec);
            original.advance();
            const auto image = original.archive();
            check_tag(image, mode);
            resumed.restore(image);
            common.advance();
            for (int i = 0; i < 2; ++i)
            {
                resumed.advance();
                common.advance();
                compare_endpoint(resumed, common);
            }
            check_report(resumed, resumed.flow->state(), resumed.report());
        }
}

TEST(QbmmCapillaryPlanarALE, ResealedTamperingAndReferenceMismatchRollbackBeforePublication)
{
    const Scenario spec{.mode = Mode::TvdMc};
    Vessel f(spec);
    f.advance();
    const auto old = f.archive();
    f.advance();
    Vessel expected(spec);
    expected.restore(f.archive());
    const auto retained = f.flow->preview_ale(dt, *f.motion, f.target(dt));
    const auto epoch = f.mesh->geometry_epoch();
    const auto& comm = *f.mesh->owned_cell_map()->getComm();

    // The capillary header stores six words, phase-ordered law signatures, and
    // four linear and planar policy revisions. Absent acceleration and absent
    // impulse history then take one word each.
    size_t geometry_offset = (3 + 6 + 4 + 2) * 8;
    for (const auto& law : f.options.qbmm_surface_tension_laws)
        geometry_offset += 8 + (law ? 8 + R::surface_tension_law_signature(*law).size() : 0);
    for (const auto offset : {2 * size_t{8}, 4 * size_t{8}, geometry_offset, geometry_offset + 8})
    {
        SCOPED_TRACE(offset);
        auto bad = old;
        bad.resize(bad.size() - 16);
        // The last rank owns no cells on the MPI runs.
        if (comm.getRank() == comm.getSize() - 1)
            bad.at(offset) ^= std::byte{1};
        IO::append_restart_checksums(comm, bad);
        try
        {
            f.restore(bad);
            ADD_FAILURE() << "Accepted a resealed planar capillary shard";
        }
        catch (const std::exception& e)
        {
            if (offset == geometry_offset)
                EXPECT_NE(
                    std::string_view(e.what()).find(
                        comm.getRank() == comm.getSize() - 1 ? "accepted planar geometry" : "restart physical state"),
                    std::string_view::npos)
                    << e.what();
        }
        EXPECT_EQ(f.mesh->geometry_epoch(), epoch);
        EXPECT_FALSE(f.motion->has_active_trial());
        compare_endpoint(f, expected);
    }
    f.flow->commit_ale(retained, *f.motion);
    expected.advance();
    compare_endpoint(f, expected);

    const auto checkpoint = f.flow->checkpoint(*f.motion);
    f.advance();
    f.flow->restore(checkpoint, *f.motion);
    compare_endpoint(f, expected);
    const auto restored = f.report();
    EXPECT_EQ(restored.provenance.origin, Flow::QbmmStateOrigin::Checkpoint);
    EXPECT_FALSE(restored.provenance.controller_configuration_signature);
    check_report(f, f.flow->state(), restored, &retained.transport_snapshot());

    auto wrong_target = spec;
    wrong_target.target_identity = "another lid law";
    Vessel rejected(wrong_target);
    EXPECT_THROW(rejected.restore(old), std::exception);
    near(rejected.height(), 1., 1.);
    wrong_target = spec;
    ++wrong_target.target_revision;
    Vessel revision(wrong_target);
    EXPECT_THROW(revision.restore(old), std::exception);
    auto wrong_law = spec;
    wrong_law.tension *= 2.;
    Vessel law(wrong_law);
    EXPECT_THROW(law.restore(old), std::exception);
}

TEST(QbmmCapillaryPlanarALE, DistinctArchiveVersionsAndUnsupportedCapabilitiesReject)
{
    for (const auto mode : {Mode::Shared, Mode::TvdMc})
    {
        Vessel capillary({.mode = mode}), legacy({.mode = mode, .capillary = false});
        const auto plane = capillary.archive(), fixed = capillary.flow->serialize_qbmm_restart();
        const auto old = legacy.archive();
        check_tag(plane, mode);
        EXPECT_EQ(word(old, 1), mode == Mode::Shared ? 6u : 9u);
        EXPECT_THROW(capillary.restore(old), std::exception);
        EXPECT_THROW(legacy.restore(plane), std::exception);
        EXPECT_THROW(capillary.flow->restore_qbmm_restart(plane), std::exception);
        EXPECT_THROW(capillary.restore(fixed), std::exception);
    }

    Vessel f;
    Testing::QbmmPool::Fixture pool;
    pool.start();
    const auto v10 = pool.controller->serialize_qbmm_restart();
    EXPECT_EQ(word(v10, 1), 10u);
    EXPECT_THROW(f.restore(v10), std::exception);
    EXPECT_THROW(pool.controller->restore_qbmm_restart(f.archive()), std::exception);

    auto options = f.options;
    options.qbmm_capillary_energy_basis = R::QbmmCapillaryEnergyBasis::FullInterfacialEnergy;
    EXPECT_THROW((void) Flow(f.mesh, f.eos, options), std::exception);
    options = f.options;
    options.qbmm_model.independent_node_temperatures = true;
    EXPECT_THROW((void) Flow(f.mesh, f.eos, options), std::exception);

    options = f.options;
    auto eos = f.eos;
    eos.push_back(eos[1]);
    options.phase_roles.push_back({Flow::PhaseRole::DispersedGas, "count-only"});
    options.qbmm_families.push_back(nullptr);
    options.qbmm_surface_tension_laws.push_back(nullptr);
    options.qbmm_eos_law_identities.push_back(std::nullopt);
    EXPECT_THROW((void) Flow(f.mesh, eos, options), std::exception);

    options.phase_roles.back() = {Flow::PhaseRole::BulkGas, "pool"};
    options.qbmm_model.bulk_gas_conversion = true;
    const std::array permitted{species};
    const std::array bound{false, true, false};
    options.qbmm_bulk_gas_pool = std::make_shared<const R::QbmmBulkGasPoolBinding>(f.catalog, f.catalog->fingerprint(),
        std::span(options.phase_roles), 2, permitted, R::QbmmPoolConversionDirection::Bidirectional, bound);
    EXPECT_THROW((void) Flow(f.mesh, eos, options), std::exception);

    options = f.options;
    options.qbmm_model.family_transport = Model::FamilyTransport::KineticEuler;
    options.qbmm_model.velocity = Model::Velocity::NodeDependentSlip;
    const R::QbmmLawMetadata slip{"stationary capillary nodes", 1, R::QbmmLawKind::NodeSlip, "node", "m/s"};
    R::QbmmClosureVersions versions;
    versions.laws.push_back(slip);
    options.qbmm_families[1] = std::make_shared<const R::QbmmPopulationSchema>(f.catalog, f.catalog->fingerprint(),
        "bubbles", options.phase_roles[1], mass_scale, std::vector<R::QbmmMassFraction>{{species, 1.}}, versions);
    options.qbmm_node_slip_laws = {nullptr, std::make_shared<const R::QbmmNodeSlipLaw>(R::QbmmNodeSlipLaw{slip,
                                                [](const R::QbmmNodeSlipInput&) { return std::array{0., 0., 0.}; }})};
    Flow kinetic(f.mesh, f.eos, options);
    auto initial = f.flow->state();
    initial.qbmm_families[1] = Flow::qbmm_family_stamp(*options.qbmm_families[1]);
    kinetic.initialize(std::move(initial));
    const auto trial = kinetic.preview_ale(dt, *f.motion, .999);
    EXPECT_GT(trial.diagnostics().kinetic_substeps, 0);
    near(f.height(), 1., 1.);
    const auto image = kinetic.serialize_qbmm_restart(*f.motion);
    EXPECT_EQ(word(image, 1), 12u);
    EXPECT_EQ(word(image, 2), 26u);
}
} // namespace
