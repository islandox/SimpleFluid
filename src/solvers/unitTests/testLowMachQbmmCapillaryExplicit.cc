/** Source-free explicit capillary transport. Independent particle-volume and finite-volume oracles. */
#include "equations/QbmmBulkGasPool.hh"
#include "geometry/mesh/OrthogonalCartesian3D.hh"
#include "solvers/ReactingMixtureCoupler.hh"
#include "solvers/details/LowMachQbmmKineticTransport.hh"
#include "solvers/details/LowMachQbmmLinearTransport.hh"
#include "utils/testing_environment.hh"

#include <Teuchos_CommHelpers.hpp>
#include <array>
#include <cmath>
#include <cstdlib>
#include <gtest/gtest.h>
#include <numbers>
#include <numeric>
#include <string_view>

namespace
{
using namespace SimpleFluid;
namespace R = Reacting;
using Flow = R::LowMachMixtureSolver;
using Coupler = R::ReactingMixtureCoupler;
using Phase = R::SpeciesPhase;
using Model = R::QbmmModelOptions;
using LO = Flow::Pack::local_ordinal_type;
using Eos = std::shared_ptr<const R::MixtureThermodynamics>;
using Weights = std::array<double, 2>;
testing::Environment* const environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);

constexpr double sigma = .06, mass_scale = 0x1p-56, p0 = 80000., t0 = 300., gas_R = 400., gas_cv = 1000.;
constexpr double molar_mass = .02, liquid_rho = 800., liquid_cv = 2300., dt = 1. / 64.;
constexpr Weights xi{1., 4.};

struct Node
{
    double radius, volume, energy;
};

// Independent radius solve for (v/m-b)(p_l+2*sigma/r+P)=RT. The ideal gas has b=P=0.
Node node(double mass, double t, double pl, double tension, bool nonideal)
{
    constexpr double sphere = 4. * std::numbers::pi / 3.;
    const double b = nonideal ? .045 : 0., shift = nonideal ? 45000. : 0.;
    double low = std::cbrt(mass * b / sphere);
    double high = std::cbrt(mass * (b + gas_R * t / (pl + shift)) / sphere);
    for (unsigned iteration = 0; iteration < 64; ++iteration)
    {
        const double r = std::midpoint(low, high), v = sphere * r * r * r;
        if ((v - mass * b) * ((pl + shift) * r + 2. * tension) > mass * gas_R * t * r)
            high = r;
        else
            low = r;
    }
    const double r = std::midpoint(low, high), volume = sphere * r * r * r;
    return {r, volume, mass * gas_cv * t + shift * (volume - mass * b)};
}

enum class Mode
{
    Kinetic,
    Linear,
    Tvd
};
constexpr std::array modes{Mode::Kinetic, Mode::Linear, Mode::Tvd};

struct Case
{
    Mode mode;
    bool nonideal = false, mixed = false, empty = false, swirl = false, slip = false, plume = false;
    double head_gravity = 0., tension = sigma;
    unsigned layers = 2;
    bool capillary = true;
};

void near(double actual, double expected, double magnitude, double tolerance = 3e-9)
{
    EXPECT_NEAR(actual, expected, magnitude * tolerance);
}

struct Material
{
    R::QbmmMomentBlock moments{};
    double mass = 0., volume = 0., energy = 0., area = 0.;
};

Material material(const Weights& counts, double t, double pl, double tension, bool nonideal)
{
    Material values;
    for (unsigned a = 0; a < 2; ++a)
    {
        const auto n = node(xi[a] * mass_scale, t, pl, tension, nonideal);
        double power = 1.;
        for (double& moment : values.moments)
        {
            moment += counts[a] * power;
            power *= xi[a];
        }
        values.mass += counts[a] * xi[a] * mass_scale;
        values.energy += counts[a] * n.energy;
        values.volume += counts[a] * n.volume;
        values.area += counts[a] * 4. * std::numbers::pi * n.radius * n.radius;
    }
    return values;
}

Weights weights(const Flow::CellState& cell, size_t phase)
{
    const double number = *cell.phase_numbers[phase];
    const double scaled_mass = cell.phases[phase].moles.front() * molar_mass / mass_scale;
    const double large = (scaled_mass - number) / (xi[1] - xi[0]);
    return {number - large, large};
}

struct Vessel
{
    Case spec;
    SP<Flow::Mesh> grid;
    std::shared_ptr<const R::SpeciesCatalog> catalog;
    std::vector<Eos> eos;
    Flow::Options options;
    Flow::State initial;
    std::shared_ptr<Flow> flow;
    unsigned columns;

    explicit Vessel(Case setup) : spec(setup), columns(spec.plume || spec.swirl ? 2 : 1)
    {
        const auto ranks = Tpetra::getDefaultComm()->getSize();
        if (const char* expected = std::getenv("SIMPLEFLUID_CAPILLARY_RANKS"))
            EXPECT_EQ(ranks, std::stoi(expected));
        ArrReal z;
        for (unsigned i = 0; i <= spec.layers; ++i)
            z.push_back(double(i) / spec.layers);
        Flow::Mesh::DistributionOptions partition{.allow_empty_partitions = true};
        partition.orthogonal_partitions =
            spec.empty ? std::array<size_t, 3>{1, size_t(ranks), 1} : std::array<size_t, 3>{1, 1, size_t(ranks)};
        grid = std::make_shared<Flow::Mesh>(std::make_shared<Flow::Mesh::Cartesian>(Vec3D<ArrReal>{
                                                columns == 2 ? ArrReal{0., .5, 1.} : ArrReal{0., 1.}, {0., 1.}, z}),
            partition);
        if (spec.empty)
            EXPECT_EQ(sum(int(grid->num_owned_cells() == 0)), ranks - 1);
        catalog = std::make_shared<const R::SpeciesCatalog>(std::vector<R::SpeciesDefinition>{
            {17, "material", molar_mass, {{"X", 1}}, {Phase::Liquid, Phase::Dispersed, Phase::Resolved}}});
        const R::ThermodynamicBounds bounds{200., 450., 10000., 2e6};
        eos.push_back(R::make_linear_compressible_mixture_liquid(catalog, bounds, [](auto)
            { return R::LinearCompressibleMixtureLiquid{t0, p0, liquid_rho, liquid_cv, 0., 0., liquid_cv * t0}; }));
        Eos gas;
        if (!spec.nonideal)
            gas = R::make_ideal_gas_mixture(catalog, {{gas_cv * molar_mass, t0, gas_cv * t0 * molar_mass}}, bounds,
                R::EnergyConvention::IncludesFormationEnergy, gas_R * molar_mass);
        else
            gas = std::make_shared<const R::MixtureThermodynamics>(catalog, bounds, R::EOSKind::Gas,
                [](double t, double p, std::span<const double>)
                {
                    const double q = p + 45000., v = .045 + gas_R * t / q, rho = 1. / v;
                    const double vt = gas_R / q, vp = -gas_R * t / (q * q);
                    const double e = gas_cv * t + 45000. * (v - .045);
                    return R::MixtureThermodynamicPoint{rho, e, e + p * v, gas_cv + 45000. * vt, 45000. * vp,
                        -vt * rho * rho, -vp * rho * rho, {p}, {}};
                });
        options.minimum_pressure = 45000.;
        options.maximum_pressure = 160000.;
        options.linear.preconditioner = LinearPreconditioner::None;
        options.linear.tolerance = 1e-12;
        options.qbmm_model.capillarity = spec.capillary;
        options.qbmm_model.family_transport = spec.mode == Mode::Kinetic
                                                  ? Model::FamilyTransport::KineticEuler
                                                  : Model::FamilyTransport::RealizableLinearSSPRK2;
        options.qbmm_model.velocity =
            spec.mode == Mode::Kinetic ? Model::Velocity::NodeDependentSlip : Model::Velocity::SharedCarrier;
        options.qbmm_model.linear_slope_limiter =
            spec.mode == Mode::Tvd ? Model::LinearSlopeLimiter::TvdMc : Model::LinearSlopeLimiter::RealizabilityOnly;
        options.phase_roles = {{Flow::PhaseRole::BulkLiquid, "liquid"}};
        options.qbmm_families = {nullptr};
        if (spec.capillary)
            options.qbmm_surface_tension_laws = {nullptr};
        if (spec.mode == Mode::Kinetic)
            options.qbmm_node_slip_laws = {nullptr};
        options.qbmm_eos_law_identities = {R::ThermalLawIdentity{"constant liquid", 1, catalog->fingerprint()}};
        initial.qbmm_families = {std::nullopt};
        for (unsigned p = 1; p <= (spec.mixed ? 2u : 1u); ++p)
        {
            const std::string name = p == 1 ? "bubbles" : "untensed";
            eos.push_back(gas);
            options.phase_roles.push_back({Flow::PhaseRole::DispersedGas, name});
            options.qbmm_eos_law_identities.push_back(R::ThermalLawIdentity{"test gas", 1, catalog->fingerprint()});
            if (spec.capillary)
                options.qbmm_surface_tension_laws.push_back(
                    std::make_shared<const R::SurfaceTensionLaw>(R::make_constant_surface_tension_law(tension(p))));
            R::QbmmClosureVersions versions;
            if (spec.mode == Mode::Kinetic)
            {
                const R::QbmmLawMetadata metadata{
                    name + " slip", 1, R::QbmmLawKind::NodeSlip, "capillary diameter and phase concentrations", "m/s"};
                versions.laws.push_back(metadata);
                options.qbmm_node_slip_laws.push_back(std::make_shared<const R::QbmmNodeSlipLaw>(
                    R::QbmmNodeSlipLaw{metadata, [this, p](const R::QbmmNodeSlipInput& input)
                        {
                            const unsigned a = input.mass_kg_per_bubble > 2. * mass_scale;
                            const auto n = node(input.mass_kg_per_bubble, input.temperature_K,
                                input.absolute_pressure_pa, tension(p), spec.nonideal);
                            near(input.diameter_m, 2. * n.radius, 2. * n.radius);
                            Weights w{};
                            w[a] = input.count;
                            w[1 - a] = input.number_density_per_m3 * input.bulk_volume_m3 - input.count;
                            const auto ref =
                                material(w, input.temperature_K, input.absolute_pressure_pa, tension(p), spec.nonideal);
                            near(input.phase_volume_m3, ref.volume, ref.volume);
                            near(input.area_density_per_m, ref.area / input.bulk_volume_m3,
                                ref.area / input.bulk_volume_m3);
                            const double concentration = ref.mass / (molar_mass * ref.volume);
                            near(input.phase_concentration_mol_per_m3.front(), concentration, concentration);
                            if (tension(p) > 0.)
                            {
                                EXPECT_TRUE(input.capillary_node);
                                if (input.capillary_node)
                                {
                                    const double node_concentration =
                                        input.mass_kg_per_bubble / (molar_mass * n.volume);
                                    near(input.capillary_node->node_concentration_mol_per_m3.front(),
                                        node_concentration, node_concentration);
                                    const double pressure = input.absolute_pressure_pa + 2. * tension(p) / n.radius;
                                    near(input.capillary_node->pressure_pa, pressure, pressure);
                                }
                            }
                            if (!spec.mixed)
                                near(input.gas_volume_fraction, ref.volume / input.bulk_volume_m3,
                                    ref.volume / input.bulk_volume_m3);
                            EXPECT_TRUE(input.carrier_liquid_concentration_mol_per_m3);
                            if (input.carrier_liquid_concentration_mol_per_m3)
                                near(input.carrier_liquid_concentration_mol_per_m3->front(), liquid_rho / molar_mass,
                                    liquid_rho / molar_mass);
                            return std::array{0., 0., spec.slip ? (a == 0 ? .125 : -.25) : 0.};
                        }}));
            }
            options.qbmm_families.push_back(
                std::make_shared<const R::QbmmPopulationSchema>(catalog, catalog->fingerprint(), name,
                    options.phase_roles[p], mass_scale, std::vector<R::QbmmMassFraction>{{17, 1.}}, versions));
            initial.qbmm_families.push_back(Flow::qbmm_family_stamp(*options.qbmm_families[p]));
        }
        initial.thermodynamic_pressure = p0;
        for (size_t i = 0; i < grid->num_owned_cells(); ++i)
        {
            const auto id = static_cast<LO>(i);
            const auto x = grid->cell_centroid(id);
            const double volume = grid->cell_volume(id);
            const double pl = p0 + 700. * spec.head_gravity * (x.z - .5);
            auto& c = initial.cells.emplace_back();
            c.mechanical_pressure = pl - p0;
            if (spec.swirl)
                c.velocity = {.5 - x.z, 0., x.x - .5};
            c.phases.resize(eos.size());
            c.phase_numbers.resize(eos.size());
            c.qbmm_shape.resize(eos.size());
            double liquid_volume = volume;
            for (size_t p = 1; p < eos.size(); ++p)
            {
                const auto unit = material({.4, .6}, t0, pl, tension(p), spec.nonideal);
                // Force exactly the manufactured mixture density, even in a mixed-family column.
                const double density = spec.plume ? (x.x < .5 ? 640. : 750.) : 700.;
                const double n =
                    volume * (liquid_rho - density) / ((eos.size() - 1) * (liquid_rho * unit.volume - unit.mass));
                const auto family = material({.4 * n, .6 * n}, t0, pl, tension(p), spec.nonideal);
                c.phases[p] = {gas, {family.mass / molar_mass}, pl, family.energy, t0};
                c.phase_numbers[p] = family.moments[0];
                c.qbmm_shape[p] = R::QbmmShapeState{family.moments[2], family.moments[3]};
                liquid_volume -= family.volume;
            }
            const double liquid_mass = liquid_volume * liquid_rho;
            c.phases[0] = {eos[0], {liquid_mass / molar_mass}, pl, liquid_mass * liquid_cv * t0, t0};
        }
        flow = std::make_shared<Flow>(grid, eos, options);
        flow->initialize(initial);
    }

    double tension(size_t p) const { return p == 1 && spec.capillary ? spec.tension : 0.; }

    template<class T> T sum(T value) const
    {
        T result{};
        Teuchos::reduceAll(*grid->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &value, &result);
        return result;
    }

    R::ReactingMixtureOptions controls(double g) const
    {
        R::ReactingMixtureOptions result;
        result.mechanism = std::make_shared<const R::ReactionMechanism>(
            catalog, std::vector<R::ReactionDefinition>{}, eos[0]->energy_convention());
        result.phases = {{Phase::Liquid, {}, {Phase::Liquid}}, {Phase::Dispersed, "bubbles", {}}};
        if (spec.mixed)
            result.phases.push_back({Phase::Dispersed, "untensed", {}});
        result.source_identity = "inert explicit capillary column";
        result.body_acceleration = Flow::Vector{0., 0., g};
        return result;
    }
};

template<class Trial> double check_recovery(const Vessel& v, const Trial& trial, const Flow::QbmmReport& report)
{
    double gross_work = 0.;
    for (size_t i = 0; i < trial.state().cells.size(); ++i)
    {
        const auto& c = trial.state().cells[i];
        const auto& adv = trial.transport_snapshot().cells[i].phases;
        const auto& row = report.cells.at(i);
        const double bulk = v.grid->cell_volume(static_cast<LO>(i));
        const double pl = c.phases[0].absolute_pressure, t = c.phases[0].temperature;
        const double liquid_mass = c.phases[0].moles.front() * molar_mass;
        double volume = liquid_mass / liquid_rho, energy = liquid_mass * liquid_cv * t;
        double transported_volume = adv[0].advected_material_volume, transported_energy = adv[0].internal_energy;
        near(
            pl, trial.state().thermodynamic_pressure + c.mechanical_pressure, pl, v.options.thermal_relative_tolerance);
        for (size_t p = 1; p < c.phases.size(); ++p)
        {
            const auto& family = row.families.at(p).value();
            const auto w = weights(c, p);
            const auto ref = material(w, t, pl, v.tension(p), v.spec.nonideal);
            EXPECT_EQ(family.quadrature.status, R::InversionStatus::TwoNodes);
            for (unsigned a = 0; a < 2; ++a)
            {
                const auto n = node(xi[a] * mass_scale, t, pl, v.tension(p), v.spec.nonideal);
                const auto& atom = family.quadrature.atoms[a];
                near(atom.count, w[a], *c.phase_numbers[p]);
                near(atom.mass_over_scale, xi[a], xi[a]);
                near(family.geometry.value().radius_m[a], n.radius, n.radius);
            }
            near(c.phases[p].internal_energy, ref.energy, ref.energy);
            near(family.phase_volume_m3, ref.volume, ref.volume);
            near(family.phase_density_kg_per_m3.value(), ref.mass / ref.volume, ref.mass / ref.volume);
            near(family.geometry->area_density, ref.area / bulk, ref.area / bulk);
            near(family.phase_concentration_mol_per_m3->front(), ref.mass / (molar_mass * ref.volume),
                ref.mass / (molar_mass * ref.volume));
            volume += ref.volume;
            energy += ref.energy;
            transported_energy += adv[p].internal_energy;
            transported_volume += adv[p].advected_material_volume;
        }
        near(volume, bulk, bulk, v.options.volume_relative_tolerance);
        const double work = -pl * (volume - transported_volume);
        EXPECT_NEAR(energy - transported_energy, work,
            3e-9 * std::abs(work) + 256. * std::numeric_limits<double>::epsilon() * std::abs(transported_energy));
        gross_work += std::abs(work);
    }
    return v.sum(gross_work);
}

TEST(QbmmCapillaryExplicit, UniformAndMixedFamiliesPreserveHydrostaticsWithEmptyOwners)
{
    for (const auto mode : modes)
        for (const double g : {0., -1.})
        {
            Vessel v({.mode = mode, .nonideal = true, .mixed = true, .empty = true, .head_gravity = g});
            Coupler controller(v.flow, v.controls(g));
            const auto trial = controller.preview(dt);
            check_recovery(v, trial, controller.qbmm_report(trial));
            const auto& d = trial.diagnostics().flow;
            near(d.external_impulse.z, 700. * dt * g, 700. * dt);
            near(d.pressure_impulse.z, -700. * dt * g, 700. * dt);
            for (size_t i = 0; i < trial.state().cells.size(); ++i)
            {
                const auto& c = trial.state().cells[i];
                near(c.velocity.norm(), 0., 1., 1e-9);
                near(c.phases[0].absolute_pressure, p0 + v.initial.cells[i].mechanical_pressure, p0, 2e-11);
                for (size_t p = 1; p < c.phases.size(); ++p)
                    near(*c.phase_numbers[p], *v.initial.cells[i].phase_numbers[p],
                        *v.initial.cells[i].phase_numbers[p]);
            }
            controller.commit(trial);
        }
}

TEST(QbmmCapillaryExplicit, DensityContrastDrivesBuoyancyAndFiniteCompressionWork)
{
    for (const auto mode : modes)
    {
        constexpr double g = -1.;
        Vessel v({.mode = mode, .plume = true, .head_gravity = g});
        Coupler controller(v.flow, v.controls(g));
        auto trial = controller.preview(dt);
        const double work = check_recovery(v, trial, controller.qbmm_report(trial));
        EXPECT_GT(work, 1e-7);
        const auto& d = trial.diagnostics().flow;
        near(d.external_impulse.z, .5 * (640. + 750.) * dt * g, 700. * dt);
        EXPECT_LE(d.maximum_continuity_residual, v.options.continuity_tolerance);
        double light = 0., heavy = 0.;
        for (size_t i = 0; i < trial.state().cells.size(); ++i)
        {
            const auto id = static_cast<LO>(i);
            const double impulse = trial.state().cells[i].velocity.z * v.grid->cell_volume(id);
            if (v.grid->cell_centroid(id).x < .5)
                light += impulse;
            else
                heavy += impulse;
        }
        EXPECT_GT(v.sum(light), 1e-7);
        EXPECT_LT(v.sum(heavy), -1e-7);
    }
}

TEST(QbmmCapillaryExplicit, CirculationTransportsUniformFamiliesAcrossOwners)
{
    for (const auto mode : modes)
    {
        Vessel v({.mode = mode, .mixed = true, .swirl = true});
        const auto trial = v.flow->preview(dt);
        check_recovery(v, trial, v.flow->qbmm_report(trial));
        const auto& d = trial.diagnostics();
        if (mode == Mode::Kinetic)
            EXPECT_EQ(d.kinetic_substeps, 1);
        else
        {
            EXPECT_EQ(d.linear_stages, 2u);
            EXPECT_EQ(d.linear_substeps, 1);
        }
        int moving = 0, remote = 0;
        for (size_t f = 0; f < v.grid->num_owned_faces(); ++f)
        {
            const LO id = static_cast<LO>(f);
            const auto& face = trial.owned_phase_transport()[f];
            if (!v.grid->is_interior_face(id))
                continue;
            const double phi = face.carrier_volume_flux;
            if (std::abs(phi) > 1e-4)
            {
                ++moving;
                remote +=
                    !v.grid->is_owned_cell(v.grid->owner_cell(id)) || !v.grid->is_owned_cell(v.grid->neighbor_cell(id));
            }
            for (size_t p = 1; p < v.eos.size(); ++p)
            {
                const auto unit = material({.4, .6}, t0, p0, v.tension(p), false);
                const double concentration = .5 * (liquid_rho - 700.) / (liquid_rho * unit.volume - unit.mass);
                const auto& packet = face.qbmm_flux[p].value();
                near(packet.population_number_flux, phi * concentration, concentration);
                near(packet.material_volume_flux, phi * concentration * unit.volume, concentration * unit.volume);
            }
        }
        EXPECT_GT(v.sum(moving), 0);
        if (v.grid->owned_cell_map()->getComm()->getSize() > 1)
            EXPECT_GT(v.sum(remote), 0);
        for (size_t i = 0; i < trial.state().cells.size(); ++i)
            for (size_t p = 1; p < v.eos.size(); ++p)
                near(*trial.state().cells[i].phase_numbers[p], *v.initial.cells[i].phase_numbers[p],
                    *v.initial.cells[i].phase_numbers[p]);
    }
}

std::vector<std::vector<double>> material_volumes(const Vessel& v, const Flow::State& state)
{
    std::vector<std::vector<double>> result;
    for (const auto& c : state.cells)
    {
        auto& row = result.emplace_back();
        row.push_back(c.phases[0].moles[0] * molar_mass / liquid_rho);
        for (size_t p = 1; p < c.phases.size(); ++p)
            row.push_back(material(
                weights(c, p), c.phases[p].temperature, c.phases[p].absolute_pressure, v.tension(p), v.spec.nonideal)
                    .volume);
    }
    return result;
}

void check_packet(const Flow::QbmmDirectionalFlux& packet, const Material& expected, double rate)
{
    for (unsigned k = 0; k < 4; ++k)
        near(packet.moment_flux[k], rate * expected.moments[k], std::abs(rate) * expected.moments[k]);
    near(packet.mass_flux, rate * expected.mass, std::abs(rate) * expected.mass);
    near(packet.species_molar_flux.front(), rate * expected.mass / molar_mass,
        std::abs(rate) * expected.mass / molar_mass);
    near(packet.internal_energy_flux, rate * expected.energy, std::abs(rate) * expected.energy);
    near(packet.material_volume_flux, rate * expected.volume, std::abs(rate) * expected.volume);
}

TEST(QbmmCapillaryExplicit, DifferentialKineticPacketsUseEachNodesVolumeAndNonidealEnergy)
{
    Vessel v({.mode = Mode::Kinetic, .nonideal = true, .slip = true, .layers = 4});
    auto candidate = v.initial;
    const auto volumes = material_volumes(v, v.initial);
    Flow::Traits::scalar_face_type carrier(v.grid, 0., "stationary carrier");
    const auto result =
        R::qbmm_kinetic_detail::transport(v.grid, v.options, v.initial, v.initial, candidate, carrier, volumes, dt, 0);
    EXPECT_EQ(result.substeps, 1);
    constexpr double dz = .25;
    const auto unit = material({.4, .6}, t0, p0, sigma, true);
    const double concentration = (liquid_rho - 700.) / (liquid_rho * unit.volume - unit.mass);
    const auto small = material({.4 * concentration, 0.}, t0, p0, sigma, true);
    const auto large = material({0., .6 * concentration}, t0, p0, sigma, true);
    int remote = 0;
    for (auto face : carrier.owned_face_ids())
    {
        if (!v.grid->is_interior_face(face))
            continue;
        const double nz = v.grid->face_normal(face).z;
        const auto& packet = result.owned_flux.at(1).at(carrier.owned_row(face));
        const auto& streams = packet.kinetic.value();
        check_packet(nz > 0. ? streams.forward : streams.backward, small, nz * .125);
        check_packet(nz > 0. ? streams.backward : streams.forward, large, nz * (-.25));
        const double volume_flux = nz * (.125 * small.volume - .25 * large.volume);
        const double gross = .125 * small.volume + .25 * large.volume;
        near(packet.material_volume_flux, volume_flux, gross);
        near(streams.slip_volume_flux, volume_flux, gross);
        near(streams.theta, small.volume + large.volume, small.volume + large.volume);
        remote +=
            !v.grid->is_owned_cell(v.grid->owner_cell(face)) || !v.grid->is_owned_cell(v.grid->neighbor_cell(face));
    }
    if (v.grid->owned_cell_map()->getComm()->getSize() > 1)
        EXPECT_GT(v.sum(remote), 0);
    for (size_t i = 0; i < candidate.cells.size(); ++i)
    {
        const double z = v.grid->cell_centroid(static_cast<LO>(i)).z;
        const int upward = int(z > 1. - dz) - int(z < dz);
        const Weights w{.4 * concentration * (dz + upward * dt * .125), .6 * concentration * (dz - upward * dt * .25)};
        const auto expected = material(w, t0, p0, sigma, true);
        const auto& c = candidate.cells[i];
        near(*c.phase_numbers[1], expected.moments[0], expected.moments[0]);
        near(c.phases[1].moles[0], expected.mass / molar_mass, expected.mass / molar_mass);
        near(c.qbmm_shape[1]->H2, expected.moments[2], expected.moments[2]);
        near(c.qbmm_shape[1]->H3, expected.moments[3], expected.moments[3]);
        near(c.phases[1].internal_energy, expected.energy, expected.energy);
        near(result.advected_material_volumes[i][1], expected.volume, expected.volume);
    }
}

TEST(QbmmCapillaryExplicit, TwoFacesDrainACapillaryDonorIntoVacuum)
{
    Vessel v({.mode = Mode::Kinetic, .layers = 4});
    constexpr double depth = .25;
    const auto donor = material({0x1p44, 0x1p43}, t0, p0, sigma, false);
    auto state = v.initial;
    const auto layer = [&](size_t c) { return size_t(v.grid->cell_centroid(static_cast<LO>(c)).z / depth); };
    bool owns_donor = false;
    for (size_t c = 0; c < state.cells.size(); ++c)
    {
        const bool occupied = layer(c) == 1;
        owns_donor |= occupied;
        const auto stock = occupied ? donor : Material{};
        auto& cell = state.cells[c];
        cell.phases[1] = {v.eos[1], {stock.mass / molar_mass}, p0, stock.energy, occupied ? t0 : 0.};
        cell.phase_numbers[1] = stock.moments[0];
        cell.qbmm_shape[1] = R::QbmmShapeState{stock.moments[2], stock.moments[3]};
        const double liquid = liquid_rho * (depth - stock.volume);
        cell.phases[0].moles[0] = liquid / molar_mass;
        cell.phases[0].internal_energy = liquid * liquid_cv * t0;
    }
    const auto volumes = material_volumes(v, state);
    Flow::Traits::scalar_face_type carrier(v.grid, 0., "two-face evacuation");
    int outgoing_faces = 0, partition_faces = 0;
    for (auto face : carrier.owned_face_ids())
        if (v.grid->is_interior_face(face))
        {
            const double z = v.grid->face_centroid(face).z;
            const double rate = z < .375 ? -.25 : (z < .625 ? .75 : 0.);
            carrier.set_owned_value(face, rate * v.grid->face_normal(face).z);
            if (rate != 0)
            {
                ++outgoing_faces;
                partition_faces += !v.grid->is_owned_cell(v.grid->owner_cell(face)) ||
                                   !v.grid->is_owned_cell(v.grid->neighbor_cell(face));
            }
        }
    carrier.sync_ghosts();
    EXPECT_EQ(v.sum(outgoing_faces), 2);
    if (v.grid->owned_cell_map()->getComm()->getSize() > 1)
        EXPECT_GT(v.sum(partition_faces), 0);

    auto candidate = state;
    const auto result =
        R::qbmm_kinetic_detail::transport(v.grid, v.options, state, state, candidate, carrier, volumes, depth, 0);
    EXPECT_EQ(result.substeps, 1);
    constexpr std::array arrival_fraction{.25, 0., .75, 0.};
    for (size_t c = 0; c < candidate.cells.size(); ++c)
    {
        const double fraction = arrival_fraction[layer(c)];
        const auto& cell = candidate.cells[c];
        near(*cell.phase_numbers[1], fraction * donor.moments[0], donor.moments[0]);
        near(cell.phases[1].moles[0], fraction * donor.mass / molar_mass, donor.mass / molar_mass);
        near(cell.qbmm_shape[1]->H2, fraction * donor.moments[2], donor.moments[2]);
        near(cell.qbmm_shape[1]->H3, fraction * donor.moments[3], donor.moments[3]);
        near(cell.phases[1].internal_energy, fraction * donor.energy, donor.energy);
        near(result.advected_material_volumes[c][1], fraction * donor.volume, donor.volume);
    }

    // At a different frozen carrier pressure, the same count withdrawals leave a resolved work-volume defect.
    auto guess = state;
    guess.thermodynamic_pressure += p0 / 4.;
    candidate = state;
    try
    {
        (void) R::qbmm_kinetic_detail::transport(
            v.grid, v.options, state, guess, candidate, carrier, volumes, depth, 0);
        ADD_FAILURE() << "A resolved work-volume defect must reject complete evacuation.";
    }
    catch (const std::exception& error)
    {
        const auto expected = owns_donor ? "inconsistent canonical energy/work-volume packets"
                                         : "QBMM kinetic interval receipts and work volumes";
        EXPECT_NE(std::string_view(error.what()).find(expected), std::string_view::npos) << error.what();
    }
}

// In a uniform four-cell column, only the central face transports. Its unlimited
// trace is q1+(q2-q0)/4. Both the incident traces and retained stocks remain
// within their stencil bounds for this ramp over the prescribed time interval.
using RampStock = std::array<double, 3>; // Two size-class counts and total family internal energy.
using Ramp = std::array<RampStock, 4>;

RampStock face_trace(const Ramp& cells, bool extremum)
{
    if (extremum)
        return cells[1];
    RampStock q{};
    for (size_t k = 0; k < q.size(); ++k)
        q[k] = cells[1][k] + .25 * (cells[2][k] - cells[0][k]);
    return q;
}

Material ramp_material(const RampStock& q)
{
    const double mass = mass_scale * (q[0] + 4. * q[1]);
    return material({q[0], q[1]}, q[2] / (mass * gas_cv), p0, sigma, false);
}

double advance_ramp(Mode mode, unsigned steps, bool extremum = false)
{
    Vessel v({.mode = mode, .layers = 4});
    auto state = v.initial;
    constexpr double dz = .25, interval = .0625, count_scale = 1e14;
    const double h = interval / steps;
    std::array<Weights, 4> initial{{{1., 1.}, {2., 2.}, {3.2, 2.8}, {4., 4.}}};
    if (extremum)
    {
        // All extensive channels peak in the exporting cell. Extrapolation
        // increases every trace beyond that peak, so MC must give zero slope.
        initial[1] = {3.5, 3.2};
        initial[2] = {2.1, 2.3};
    }
    const auto temperature = [&](size_t j) { return mode == Mode::Tvd && !extremum ? t0 : t0 + 5. * j; };
    Ramp cells{};
    for (size_t j = 0; j < cells.size(); ++j)
    {
        auto& q = cells[j];
        q[0] = initial[j][0] * count_scale;
        q[1] = initial[j][1] * count_scale;
        const double t = temperature(j);
        q[2] = (q[0] + 4. * q[1]) * mass_scale * gas_cv * t;
    }
    const auto first_trace = face_trace(cells, extremum);
    const double initial_number = cells[1][0] + cells[1][1];
    for (size_t i = 0; i < state.cells.size(); ++i)
    {
        const auto j = static_cast<size_t>(v.grid->cell_centroid(static_cast<LO>(i)).z / dz);
        const auto& q = cells[j];
        const auto m = ramp_material(q);
        auto& c = state.cells[i];
        c.phases[1] = {v.eos[1], {m.mass / molar_mass}, p0, q[2], temperature(j)};
        c.phase_numbers[1] = m.moments[0];
        c.qbmm_shape[1] = R::QbmmShapeState{m.moments[2], m.moments[3]};
    }
    auto volumes = material_volumes(v, state);
    Flow::Traits::scalar_face_type carrier(v.grid, 0., "central interface flux");
    for (auto face : carrier.owned_face_ids())
        if (v.grid->is_interior_face(face) && std::abs(v.grid->face_centroid(face).z - .5) < 1e-12)
            carrier.set_owned_value(face, dz * v.grid->face_normal(face).z);
    carrier.sync_ghosts();
    for (unsigned step = 0; step < steps; ++step)
    {
        const auto q1 = face_trace(cells, extremum);
        auto euler = cells;
        for (size_t k = 0; k < q1.size(); ++k)
        {
            euler[1][k] -= h * q1[k];
            euler[2][k] += h * q1[k];
        }
        const auto q2 = face_trace(euler, extremum);
        const auto m1 = ramp_material(q1), m2 = ramp_material(q2);
        auto candidate = state;
        auto result =
            R::qbmm_linear_detail::transport(v.grid, v.options, state, state, candidate, carrier, volumes, h, 0);
        EXPECT_EQ(result.substeps, 1);
        EXPECT_GT(std::abs(m1.volume - m2.volume), 1e-4 * m1.volume);
        for (size_t k = 0; k < q1.size(); ++k)
        {
            const double packet = .5 * h * (q1[k] + q2[k]);
            cells[1][k] -= packet;
            cells[2][k] += packet;
        }
        for (auto face : carrier.owned_face_ids())
        {
            if (std::abs(carrier.owned_value(face)) < 1e-12)
                continue;
            const double orientation = v.grid->face_normal(face).z;
            const auto& packet = result.owned_flux[1][carrier.owned_row(face)];
            near(packet.material_volume_flux, orientation * .5 * (m1.volume + m2.volume), m1.volume);
            near(packet.kinetic->theta, .5 * (m1.volume + m2.volume) / dz, m1.volume / dz);
            near(packet.internal_energy_flux, orientation * .5 * (q1[2] + q2[2]), q1[2]);
            for (unsigned k = 0; k < 4; ++k)
            {
                const auto& stream = orientation > 0. ? packet.kinetic->forward : packet.kinetic->backward;
                near(stream.moment_flux[k], orientation * .5 * (m1.moments[k] + m2.moments[k]), m1.moments[k]);
            }
        }
        for (size_t i = 0; i < candidate.cells.size(); ++i)
        {
            const size_t j = static_cast<size_t>(v.grid->cell_centroid(static_cast<LO>(i)).z / dz);
            const auto expected = ramp_material(cells[j]);
            const auto& c = candidate.cells[i];
            const auto w = weights(c, 1);
            for (unsigned a = 0; a < 2; ++a)
            {
                near(w[a], cells[j][a], cells[j][a]);
                EXPECT_GE(w[a], count_scale * (1. - 1e-10));
                EXPECT_LE(w[a], count_scale * (4. + 1e-10));
            }
            near(c.qbmm_shape[1]->H2, expected.moments[2], expected.moments[2]);
            near(c.qbmm_shape[1]->H3, expected.moments[3], expected.moments[3]);
            near(c.phases[1].internal_energy, cells[j][2], cells[j][2]);
            const double delta = (int(j == 2) - int(j == 1)) * .5 * h * (m1.volume + m2.volume);
            near(result.advected_material_volumes[i][1], volumes[i][1] + delta, volumes[i][1]);
        }
        state = std::move(candidate);
        volumes = std::move(result.advected_material_volumes);
    }
    double final_count = 0.;
    for (size_t i = 0; i < state.cells.size(); ++i)
        if (size_t(v.grid->cell_centroid(static_cast<LO>(i)).z / dz) == 1)
            final_count = *state.cells[i].phase_numbers[1];
    // The exporting trace obeys q'=-3q/4 since equal and opposite packets
    // change q1 and q2 while cell 0 remains fixed.
    // At a TVD extremum the donor mean is the face trace and decays at unit rate.
    const double decay = extremum ? 1. : .75;
    const double exact = initial_number + (first_trace[0] + first_trace[1]) * std::expm1(-decay * interval) / decay;
    return std::abs(v.sum(final_count) - exact) / initial_number;
}

TEST(QbmmCapillaryExplicit, BothSsprkStagesRecoverTheLimitedTraceAndConvergeAtSecondOrder)
{
    for (auto mode : {Mode::Linear, Mode::Tvd})
    {
        const double coarse = advance_ramp(mode, 1), medium = advance_ramp(mode, 2), fine = advance_ramp(mode, 4);
        EXPECT_GT(coarse / medium, 3.8);
        EXPECT_LT(coarse / medium, 4.3);
        EXPECT_GT(medium / fine, 3.8);
        EXPECT_LT(medium / fine, 4.3);
    }
}

TEST(QbmmCapillaryExplicit, TvdMcLimitsBothStagesAtAnExportingExtremum)
{
    const double coarse = advance_ramp(Mode::Tvd, 1, true);
    const double fine = advance_ramp(Mode::Tvd, 2, true);
    EXPECT_GT(coarse / fine, 3.8);
    EXPECT_LT(coarse / fine, 4.3);
}

TEST(QbmmCapillaryExplicit, ZeroTensionRecoversTheLegacyExplicitFlow)
{
    for (const auto mode : modes)
    {
        Case setup{.mode = mode, .swirl = true, .slip = mode == Mode::Kinetic, .tension = 0.};
        Vessel zero(setup);
        setup.capillary = false;
        Vessel legacy(setup);
        Coupler actual(zero.flow, zero.controls(0.)), reference(legacy.flow, legacy.controls(0.));
        auto a = actual.preview(dt), b = reference.preview(dt);
        near(a.state().thermodynamic_pressure, b.state().thermodynamic_pressure, p0, 1e-11);
        for (size_t i = 0; i < a.state().cells.size(); ++i)
        {
            const auto& c = a.state().cells[i];
            const auto& d = b.state().cells[i];
            near((c.velocity - d.velocity).norm(), 0., 1., 1e-11);
            near(c.phases[1].temperature, d.phases[1].temperature, t0);
            near(c.phases[1].internal_energy, d.phases[1].internal_energy, d.phases[1].internal_energy);
            near(*c.phase_numbers[1], *d.phase_numbers[1], *d.phase_numbers[1]);
            near(c.qbmm_shape[1]->H2, d.qbmm_shape[1]->H2, d.qbmm_shape[1]->H2);
            near(c.qbmm_shape[1]->H3, d.qbmm_shape[1]->H3, d.qbmm_shape[1]->H3);
            const auto& w = b.transport_snapshot().cells[i].phases[1].advected_material_volume;
            near(a.transport_snapshot().cells[i].phases[1].advected_material_volume, w, w);
        }
        for (size_t i = 0; i < a.owned_phase_transport().size(); ++i)
            near(a.owned_phase_transport()[i].material_volume_flux, b.owned_phase_transport()[i].material_volume_flux,
                1., 1e-11);
    }
}

TEST(QbmmCapillaryExplicit, IncompressibleAlePoolConversionAndLegacyRestartRejectBeforePublication)
{
    for (auto mode : modes)
    {
        Vessel v({.mode = mode, .empty = true});
        auto candidate = v.flow->preview(dt);
        const auto revision = v.flow->state().revision;
        if (mode == Mode::Kinetic)
        {
            // No dispersed volume is available to accommodate the prescribed compression.
            Flow::PlanarMotion motion(v.grid);
            EXPECT_THROW((void) v.flow->preview_ale(dt, motion, .95), std::exception);
        }
        std::vector<Flow::CellSources> sources(v.grid->num_owned_cells());
        for (auto& packet : sources)
            packet.species_moles = {{0.}, {1.}};
        EXPECT_THROW((void) v.flow->preview(dt, sources), std::exception);

        auto eos = v.eos;
        eos.push_back(eos.back());
        auto options = v.options;
        options.phase_roles.push_back({Flow::PhaseRole::BulkGas, "bulk"});
        options.qbmm_surface_tension_laws.push_back(nullptr);
        options.qbmm_families.push_back(nullptr);
        options.qbmm_eos_law_identities.push_back(options.qbmm_eos_law_identities.back());
        if (mode == Mode::Kinetic)
            options.qbmm_node_slip_laws.push_back(nullptr);
        options.qbmm_model.bulk_gas_conversion = true;
        const std::array<bool, 3> bound{false, true, false};
        const std::array<R::SpeciesId, 1> ids{17};
        options.qbmm_bulk_gas_pool =
            std::make_shared<const R::QbmmBulkGasPoolBinding>(v.catalog, v.catalog->fingerprint(),
                std::span(options.phase_roles), 2, ids, R::QbmmPoolConversionDirection::Bidirectional, bound);
        EXPECT_THROW((void) Flow(v.grid, eos, options), std::exception);
        Vessel legacy({.mode = mode, .empty = true, .capillary = false});
        const auto archive = legacy.flow->serialize_qbmm_restart();
        EXPECT_THROW(v.flow->restore_qbmm_restart(archive), std::exception);
        EXPECT_EQ(v.flow->state().revision, revision);
        v.flow->commit(candidate);
        near(v.flow->state().time, dt, dt);
    }
}
} // namespace
