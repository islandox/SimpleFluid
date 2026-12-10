/** Source-free native capillary pressure, material transport, and configuration boundaries. */
#include "MoM/QbmmBulkGasPool.hh"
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
testing::Environment* const environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);

constexpr double sigma = .06, scale = 0x1p-56, p0 = 80000., T0 = 300., Rgas = 400., cv = 1000.;
constexpr double molar_mass = .020, rho_l = 800., cv_l = 2300., dt = .015625;

void near(double actual, double expected, double magnitude, double relative = 2e-9)
{
    EXPECT_NEAR(actual, expected, relative * magnitude);
}

struct Gas
{
    double covolume = 0., shift = 0.;
};

struct Node
{
    double r, v, p, e;
};

// Bracket the geometric radius using its zero-tension value as an upper bound.
// For a shifted Noble-Abel gas, (v/m-b)*(p_l+2*sigma/r+P) = R*T.
Node reference_node(double m, double t, double pl, double tension, Gas gas)
{
    constexpr double sphere = 4. * std::numbers::pi / 3.;
    double lo = std::cbrt(m * gas.covolume / sphere);
    double hi = std::cbrt(m * (gas.covolume + Rgas * t / (pl + gas.shift)) / sphere);
    for (int iter = 0; iter < 80; ++iter)
    {
        const auto r = std::midpoint(lo, hi);
        const auto v = sphere * r * r * r;
        if ((v - m * gas.covolume) * ((pl + gas.shift) * r + 2. * tension) > m * Rgas * t * r)
            hi = r;
        else
            lo = r;
    }
    const double r = std::midpoint(lo, hi), v = sphere * r * r * r;
    return {r, v, pl + 2. * tension / r, m * cv * t + gas.shift * (v - m * gas.covolume)};
}

// The transported support is identical in every occupied donor, so H0 alone
// determines the weights independently of Wheeler inversion and the EOS.
struct Family
{
    double mass = 0., volume = 0., energy = 0., area = 0.;
    std::array<Node, 2> nodes{};
};

Family reference_family(bool two, double count, double t, double pl, double tension, Gas gas)
{
    Family result;
    for (int i = 0; i < (two ? 2 : 1); ++i)
    {
        const double m = scale * (two ? (i == 0 ? 1. : 4.) : 2.);
        const double weight = count * (two ? (i == 0 ? .4 : .6) : 1.);
        const auto n = reference_node(m, t, pl, tension, gas);
        result.nodes[i] = n;
        result.mass += weight * m;
        result.volume += weight * n.v;
        result.energy += weight * n.e;
        result.area += weight * 4. * std::numbers::pi * n.r * n.r;
    }
    return result;
}

struct Scenario
{
    bool two = true, cap = true, high_gas_minimum = false, loop = false, vacuum = false, empty_owners = false;
    Model::Velocity velocity = Model::Velocity::SharedCarrier;
    double tension = sigma, gravity = 0., base_pressure = p0;
    Gas gas{};
    bool turbulence = false;
};

struct Fixture
{
    Scenario s;
    SP<Flow::Mesh> mesh;
    std::shared_ptr<const R::SpeciesCatalog> catalog;
    std::vector<Eos> eos;
    Flow::Options options;
    std::shared_ptr<Flow> flow;
    Flow::State initial;
    int ranks = Tpetra::getDefaultComm()->getSize();

    explicit Fixture(Scenario setup = {}) : s(setup)
    {
        if (const char* expected = std::getenv("SIMPLEFLUID_CAPILLARY_RANKS"))
            EXPECT_EQ(ranks, std::stoi(expected));
        Flow::Mesh::DistributionOptions partition{.allow_empty_partitions = true};
        partition.orthogonal_partitions =
            s.empty_owners ? std::array<size_t, 3>{1, size_t(ranks), 1} : std::array<size_t, 3>{1, 1, size_t(ranks)};
        mesh = std::make_shared<Flow::Mesh>(
            std::make_shared<Meshes::OrthogonalCartesian3D>(
                Vec3D<ArrReal>{s.loop ? ArrReal{0., .5, 1.} : ArrReal{0., 1.}, {0., 1.}, {0., .5, 1.}}),
            partition);
        if (s.empty_owners)
            EXPECT_EQ(int(sum(mesh->num_owned_cells() == 0)), ranks - 1);
        catalog = std::make_shared<const R::SpeciesCatalog>(std::vector<R::SpeciesDefinition>{
            {17, "material", molar_mass, {{"X", 1}}, {Phase::Liquid, Phase::Dispersed, Phase::Resolved}}});
        const R::ThermodynamicBounds liquid_bounds{200., 450., 10000., 1e6};
        const R::ThermodynamicBounds gas_bounds{200., 450., s.high_gas_minimum ? 90000. : 10000., 2e6};
        auto liquid = R::make_linear_compressible_mixture_liquid(catalog, liquid_bounds,
            [](auto) { return R::LinearCompressibleMixtureLiquid{T0, p0, rho_l, cv_l, 0., 0., cv_l * T0, 0., 0.}; });
        Eos gas;
        if (s.gas.covolume == 0. && s.gas.shift == 0.)
            gas = R::make_ideal_gas_mixture(catalog, {{cv * molar_mass, T0, cv * T0 * molar_mass}}, gas_bounds,
                R::EnergyConvention::IncludesFormationEnergy, Rgas * molar_mass);
        else
            gas = std::make_shared<const R::MixtureThermodynamics>(catalog, gas_bounds, R::EOSKind::Gas,
                [g = s.gas](double t, double p, std::span<const double>)
                {
                    const double q = p + g.shift;
                    const double v = g.covolume + Rgas * t / q, rho = 1. / v;
                    const double vt = Rgas / q, vp = -Rgas * t / (q * q);
                    const double e = cv * t + g.shift * (v - g.covolume);
                    return R::MixtureThermodynamicPoint{
                        rho, e, e + p * v, cv + g.shift * vt, g.shift * vp, -vt * rho * rho, -vp * rho * rho, {p}, {}};
                });
        eos = {liquid, gas};
        options.minimum_pressure = 45000.;
        options.maximum_pressure = 160000.;
        options.linear.preconditioner = LinearPreconditioner::None;
        options.linear.tolerance = 1e-12;
        options.qbmm_model.capillarity = s.cap;
        options.qbmm_model.velocity = s.velocity;
        options.phase_roles = {{Flow::PhaseRole::BulkLiquid, "liquid"}, {Flow::PhaseRole::DispersedGas, "bubbles"}};
        options.qbmm_families = {
            nullptr, std::make_shared<const R::QbmmPopulationSchema>(catalog, catalog->fingerprint(), "bubbles",
                         options.phase_roles[1], scale, std::vector<R::QbmmMassFraction>{{17, 1.}})};
        if (s.cap)
            options.qbmm_surface_tension_laws = {nullptr, make_law(s.tension)};
        options.qbmm_eos_law_identities = {R::ThermalLawIdentity{"constant liquid", 1, catalog->fingerprint()},
            R::ThermalLawIdentity{"test gas", 1, catalog->fingerprint()}};
        if (s.turbulence)
        {
            options.turbulence.model = TurbulenceModelType::SSTKOmega;
            options.turbulence.initial_wall_distance = 1.;
            options.turbulence.initial_turbulent_kinetic_energy = .2;
            options.turbulence.initial_specific_dissipation_rate = 3.;
        }
        initial.thermodynamic_pressure = s.base_pressure;
        initial.qbmm_families = {std::nullopt, Flow::qbmm_family_stamp(*options.qbmm_families[1])};
        for (size_t i = 0; i < mesh->num_owned_cells(); ++i)
        {
            const auto id = static_cast<LO>(i);
            const auto x = mesh->cell_centroid(id);
            const double v = mesh->cell_volume(id);
            // Solve the liquid fill and particle weight for the specified uniform bulk density.
            constexpr double mixture_density = 700.;
            const double pl = s.base_pressure + mixture_density * s.gravity * (x.z - .5);
            const auto unit = reference_family(s.two, 1., T0, pl, s.cap ? s.tension : 0., s.gas);
            const double count =
                s.vacuum && x.z > .5 ? 0. : v * (rho_l - mixture_density) / (rho_l * unit.volume - unit.mass);
            const double ml = (v - count * unit.volume) * rho_l;
            auto& cell = initial.cells.emplace_back();
            cell.mechanical_pressure = pl - s.base_pressure;
            cell.phases = {{liquid, {ml / molar_mass}, pl, ml * cv_l * T0, T0},
                {gas, {count * unit.mass / molar_mass}, pl, count * unit.energy, count > 0. ? T0 : 0.}};
            cell.phase_numbers = {std::nullopt, count};
            cell.qbmm_shape = {
                std::nullopt, R::QbmmShapeState{count * (s.two ? 10. : 4.), count * (s.two ? 38.8 : 8.)}};
            if (s.loop)
            {
                const Flow::Vector circulation{.5 - x.z, 0., x.x - .5};
                if (s.velocity == Model::Velocity::SharedCarrier)
                    cell.velocity = circulation;
                else
                    cell.drift_velocity = {{}, circulation * .125};
            }
        }
        flow = std::make_shared<Flow>(mesh, eos, options);
        flow->initialize(initial);
    }

    static auto make_law(double tension) -> std::shared_ptr<const R::SurfaceTensionLaw>
    {
        return std::make_shared<const R::SurfaceTensionLaw>(R::make_constant_surface_tension_law(tension));
    }

    double sum(double value) const
    {
        double global = 0.;
        Teuchos::reduceAll(*mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &value, &global);
        return global;
    }

    R::ReactingMixtureOptions controls(std::optional<double> gravity) const
    {
        R::ReactingMixtureOptions result;
        result.mechanism = std::make_shared<const R::ReactionMechanism>(
            catalog, std::vector<R::ReactionDefinition>{}, eos.front()->energy_convention());
        result.phases = {{Phase::Liquid, {}, {Phase::Liquid}}, {Phase::Dispersed, "bubbles", {}}};
        result.source_identity = "inert capillary column";
        if (gravity)
            result.body_acceleration = Flow::Vector{0., 0., *gravity};
        return result;
    }
};

void check_report(const Fixture& f, const Flow::State& state, const Flow::QbmmReport& report)
{
    ASSERT_EQ(report.cells.size(), state.cells.size());
    for (size_t i = 0; i < state.cells.size(); ++i)
    {
        const auto& c = state.cells[i];
        const auto& row = report.cells[i];
        const auto& gas = c.phases[1];
        const auto& family = row.families.at(1).value();
        const double count = c.phase_numbers[1].value();
        const double pl = gas.absolute_pressure;
        const double projected = state.thermodynamic_pressure + c.mechanical_pressure;
        near(pl, projected, projected, f.options.thermal_relative_tolerance);
        near(family.absolute_pressure_pa, pl, pl, 2e-13);
        ASSERT_TRUE(family.geometry);
        const double bulk = f.mesh->cell_volume(static_cast<LO>(i));
        const double liquid_volume = c.phases[0].moles[0] * molar_mass / rho_l;
        if (count == 0.)
        {
            EXPECT_EQ(family.quadrature.status, R::InversionStatus::Absent);
            near(family.phase_volume_m3, 0., bulk, 1e-14);
            EXPECT_FALSE(family.phase_density_kg_per_m3);
            near(liquid_volume, bulk, bulk);
            continue;
        }
        const auto ref = reference_family(f.s.two, count, gas.temperature, pl, f.s.cap ? f.s.tension : 0., f.s.gas);
        EXPECT_EQ(family.quadrature.status, f.s.two ? R::InversionStatus::TwoNodes : R::InversionStatus::RankOne);
        near(ref.volume + liquid_volume, bulk, bulk);
        near(family.phase_volume_m3, ref.volume, ref.volume);
        near(family.phase_density_kg_per_m3.value(), ref.mass / ref.volume, ref.mass / ref.volume);
        near(family.geometry->area_density, ref.area / bulk, ref.area / bulk);
        near(gas.internal_energy, ref.energy, ref.energy);
        near(family.phase_fraction, ref.volume / bulk, ref.volume / bulk);
        for (unsigned a = 0; a < (f.s.two ? 2u : 1u); ++a)
        {
            const auto& n = ref.nodes[a];
            near(family.geometry->radius_m[a], n.r, n.r);
            const double m = scale * (f.s.two ? (a == 0 ? 1. : 4.) : 2.);
            const double r = family.geometry->radius_m[a];
            const double specific_volume = (4. * std::numbers::pi / 3.) * r * r * r / m;
            const double internal_pressure =
                Rgas * gas.temperature / (specific_volume - f.s.gas.covolume) - f.s.gas.shift;
            near(internal_pressure, pl + 2. * (f.s.cap ? f.s.tension : 0.) / r, n.p);
            if (f.s.high_gas_minimum)
            {
                EXPECT_LT(pl, gas.thermodynamics->bounds().minimum_pressure);
                EXPECT_GT(internal_pressure, gas.thermodynamics->bounds().minimum_pressure);
            }
        }
    }
}

TEST(QbmmCapillaryImplicit, StaticIsothermalCompressionAtBothMomentRanksAndNonidealPressureBounds)
{
    for (const bool two : {false, true})
        for (const Gas gas : {Gas{}, Gas{.045, 45000.}})
        {
            double previous_radius = 0.;
            for (const double pressure : {70000., 85000.})
            {
                Fixture f({.two = two,
                    .high_gas_minimum = true,
                    .empty_owners = true,
                    .base_pressure = pressure,
                    .gas = gas});
                auto trial = f.flow->preview(dt);
                const auto report = f.flow->qbmm_report(trial);
                check_report(f, trial.state(), report);
                for (const auto& cell : trial.state().cells)
                {
                    near(cell.phases[1].temperature, T0, T0, 2e-12);
                    near(cell.phases[1].absolute_pressure, pressure, pressure);
                }
                double local_radius = 0.;
                for (const auto& row : report.cells)
                    local_radius += row.families[1]->geometry->radius_m[0];
                const double radius = f.sum(local_radius) / 2.;
                if (previous_radius > 0.)
                    EXPECT_LT(radius, .99 * previous_radius);
                previous_radius = radius;
                f.flow->commit(trial);
                check_report(f, f.flow->state(), f.flow->qbmm_report());
            }
        }
}

TEST(QbmmCapillaryImplicit, SSTConductivityUsesCapillaryEnthalpyDerivativeBelowGasPressureFloor)
{
    Fixture f({.two = false, .high_gas_minimum = true, .empty_owners = true, .turbulence = true});
    const auto check_capacity = [&](const Flow::State& state, const Flow::TurbulenceDiagnostics& diagnostics)
    {
        ASSERT_GT(diagnostics.min_mu_t, 0.);
        for (const auto& cell : state.cells)
        {
            const auto& liquid = cell.phases[0];
            const auto& gas = cell.phases[1];
            const double carrier_pressure = gas.absolute_pressure;
            const double ml = liquid.moles[0] * molar_mass;
            const double mg = gas.moles[0] * molar_mass;
            const auto node = reference_node(2. * scale, gas.temperature, carrier_pressure, sigma, {});
            EXPECT_LT(carrier_pressure, gas.thermodynamics->bounds().minimum_pressure);
            EXPECT_GT(node.p, gas.thermodynamics->bounds().minimum_pressure);
            // Differentiate p_l*V + 2*sigma*V/r = m*R*T at fixed carrier pressure and bubble mass.
            const double dv_dT_per_kg = Rgas / (carrier_pressure + (2. / 3.) * (node.p - carrier_pressure));
            const double expected_cp = (ml * cv_l + mg * (cv + carrier_pressure * dv_dT_per_kg)) / (ml + mg);
            const double actual_cp =
                f.options.turbulence.turbulent_prandtl_number * diagnostics.min_k_t / diagnostics.min_mu_t;
            near(actual_cp, expected_cp, expected_cp, 5e-12);
        }
    };

    ASSERT_TRUE(f.flow->diagnostics().turbulence);
    check_capacity(f.flow->state(), *f.flow->diagnostics().turbulence);
    const auto diagnostics = f.flow->advance(dt);
    ASSERT_TRUE(diagnostics.turbulence);
    check_capacity(f.flow->state(), *diagnostics.turbulence);
}

template<class Trial> double check_work(const Fixture& f, const Trial& trial)
{
    double work = 0.;
    for (size_t i = 0; i < trial.state().cells.size(); ++i)
    {
        const auto& c = trial.state().cells[i];
        const auto& transported = trial.transport_snapshot().cells[i].phases;
        const double ml = c.phases[0].moles[0] * molar_mass, count = c.phase_numbers[1].value();
        const double pl = c.phases[0].absolute_pressure;
        const double wadv = transported[0].advected_material_volume + transported[1].advected_material_volume;
        const double eadv = transported[0].internal_energy + transported[1].internal_energy;
        const double gas_tension = f.s.cap ? f.s.tension : 0.;
        // Solve the backward-Euler adiabatic finite-step condition in T. All source and heat terms are zero.
        const auto caloric_residual = [&](double t)
        {
            auto gas = reference_family(f.s.two, count, t, pl, gas_tension, f.s.gas);
            return ml * cv_l * t + gas.energy - eadv + pl * (ml / rho_l + gas.volume - wadv);
        };
        double lo = 200., hi = 450.;
        EXPECT_LT(caloric_residual(lo), 0.);
        EXPECT_GT(caloric_residual(hi), 0.);
        for (int j = 0; j < 64; ++j)
        {
            const double t = std::midpoint(lo, hi);
            if (caloric_residual(t) > 0.)
                hi = t;
            else
                lo = t;
        }
        const auto t = c.phases[0].temperature;
        near(t, std::midpoint(lo, hi), t, 2e-11);
        const auto gas = reference_family(f.s.two, count, t, pl, gas_tension, f.s.gas);
        const double pv = -pl * (gas.volume + ml / rho_l - wadv);
        const double energy = c.phases[0].internal_energy + c.phases[1].internal_energy;
        EXPECT_NEAR(energy - eadv, pv, 2e-9 * std::abs(pv) + 100. * std::numeric_limits<double>::epsilon() * eadv);
        work += std::abs(pv);
    }
    return f.sum(work);
}

TEST(QbmmCapillaryImplicit, FlatPressureGravityTransientHasFiniteAdiabaticCompressionWork)
{
    for (const auto gas : {Gas{}, Gas{.045, 45000.}})
    {
        Fixture f({.gas = gas});
        Coupler controller(f.flow, f.controls(-1.));
        const auto trial = controller.preview(dt);
        check_report(f, trial.state(), controller.qbmm_report(trial));
        EXPECT_GT(check_work(f, trial), .01);
        EXPECT_LE(trial.diagnostics().flow.maximum_continuity_residual, f.options.continuity_tolerance);
        controller.commit(trial);
    }
}

TEST(QbmmCapillaryImplicit, HydrostaticColumnAndZeroGravityPreserveRest)
{
    for (double g : {-1., 0.})
    {
        Fixture f({.high_gas_minimum = true, .empty_owners = true, .gravity = g});
        for (int step = 0; step < 2; ++step)
        {
            Coupler controller(f.flow, f.controls(g));
            auto trial = controller.preview(dt);
            check_report(f, trial.state(), controller.qbmm_report(trial));
            const auto& d = trial.diagnostics().flow;
            ASSERT_TRUE(d.body_acceleration_m_per_s2);
            near(d.body_acceleration_m_per_s2->z, g, 1., 2e-14);
            near(d.external_impulse.z, 700. * dt * g, 700. * dt);
            near(d.pressure_impulse.z, -700. * dt * g, 700. * dt);
            for (size_t i = 0; i < trial.state().cells.size(); ++i)
            {
                const auto& c = trial.state().cells[i];
                const double z = f.mesh->cell_centroid(static_cast<LO>(i)).z;
                near(c.phases[1].absolute_pressure, p0 + 700. * g * (z - .5), p0, 2e-11);
                EXPECT_LT(c.velocity.norm(), 1e-9);
                near(*c.phase_numbers[1], *f.initial.cells[i].phase_numbers[1], *c.phase_numbers[1]);
            }
            for (const auto& face : trial.owned_phase_transport())
                EXPECT_LT(std::abs(face.material_volume_flux), 1e-10);
            controller.commit(trial);
        }
    }
}

TEST(QbmmCapillaryImplicit, SourceFreeControllerCanReattachToItsAcceptedState)
{
    for (double tension : {0., sigma})
        for (auto gravity : {std::optional<double>{}, std::optional<double>{0.}})
        {
            Fixture f({.empty_owners = true, .tension = tension});
            for (int step = 0; step < 2; ++step)
            {
                Coupler controller(f.flow, f.controls(gravity));
                controller.commit(controller.preview(dt));
            }
            near(f.flow->state().time, 2. * dt, 2. * dt, 1e-14);
        }
}

TEST(QbmmCapillaryImplicit, ExactVacuumRemainsStationaryWithAnOccupiedNeighbour)
{
    Fixture f({.vacuum = true, .empty_owners = true});
    const std::vector<Flow::CellSources> zero_sources(f.mesh->num_owned_cells());
    const auto trial = f.flow->preview(dt, zero_sources);
    check_report(f, trial.state(), f.flow->qbmm_report(trial));
    int absent = 0;
    for (size_t i = 0; i < f.initial.cells.size(); ++i)
    {
        if (*f.initial.cells[i].phase_numbers[1] > 0.)
            continue;
        ++absent;
        const auto& packet = trial.transport_snapshot().cells[i].phases[1];
        const auto& c = trial.state().cells[i];
        EXPECT_FALSE(*c.phase_numbers[1] > 0.);
        EXPECT_FALSE(packet.population_number.value() > 0.);
        near(packet.advected_material_volume, 0., f.mesh->cell_volume(static_cast<LO>(i)), 1e-14);
        near(c.phases[1].internal_energy, 0., 1., 1e-14);
        near(c.phases[1].temperature, 0., T0, 1e-14);
    }
    EXPECT_EQ(int(f.sum(absent)), 1);
}

// Accumulate the oriented rate of each conserved quantity on each physical cell across all owners.
TEST(QbmmCapillaryImplicit, SharedAndSuppliedSlipTransportVacuumArrivalAndExactWorkVolume)
{
    for (const auto mode : {Model::Velocity::SharedCarrier, Model::Velocity::SuppliedPhaseSlip})
    {
        Fixture f({.loop = true, .vacuum = true, .velocity = mode});
        auto trial = f.flow->preview(dt);
        check_report(f, trial.state(), f.flow->qbmm_report(trial));
        check_work(f, trial);
        constexpr size_t fields = 6;
        std::array<double, 4 * fields> net{}, global{};
        const auto index = [&](LO c)
        {
            const auto x = f.mesh->cell_centroid(c);
            return size_t(x.x > .5) + 2 * size_t(x.z > .5);
        };
        for (size_t i = 0; i < f.mesh->num_owned_faces(); ++i)
        {
            const auto face = static_cast<LO>(i);
            if (f.mesh->is_geometry_exterior_face(face))
                continue;
            const auto& q = trial.owned_phase_transport()[i].qbmm_flux[1].value();
            const std::array rates{q.species_molar_flux[0], q.population_number_flux, q.shape_flux.H2, q.shape_flux.H3,
                q.internal_energy_flux, q.material_volume_flux};
            const auto left = index(f.mesh->owner_cell(face)), right = index(f.mesh->neighbor_cell(face));
            for (size_t k = 0; k < fields; ++k)
            {
                net[left * fields + k] -= dt * rates[k];
                net[right * fields + k] += dt * rates[k];
            }
        }
        Teuchos::reduceAll(
            *f.mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, int(net.size()), net.data(), global.data());
        double arrivals = 0.;
        for (size_t i = 0; i < f.initial.cells.size(); ++i)
        {
            auto id = static_cast<LO>(i);
            const auto& before = f.initial.cells[i];
            const auto& packet = trial.transport_snapshot().cells[i].phases[1];
            const double n = *before.phase_numbers[1];
            const auto gas = reference_family(f.s.two, n, T0, p0, sigma, {});
            const std::array old{before.phases[1].moles[0], n, before.qbmm_shape[1]->H2, before.qbmm_shape[1]->H3,
                before.phases[1].internal_energy, gas.volume};
            const std::array adv{packet.moles[0], *packet.population_number, packet.qbmm_shape->H2,
                packet.qbmm_shape->H3, packet.internal_energy, packet.advected_material_volume};
            for (size_t k = 0; k < fields; ++k)
            {
                double change = global[fields * index(id) + k];
                near(adv[k], old[k] + change, std::abs(old[k]) + std::abs(change), 2e-9);
            }
            if (n == 0.)
                arrivals += adv[0];
        }
        EXPECT_GT(f.sum(arrivals), 1e-7);
        const auto& d = trial.diagnostics();
        EXPECT_LE(d.maximum_occupancy_error, f.options.volume_relative_tolerance);
        EXPECT_LE(d.maximum_continuity_residual, f.options.continuity_tolerance);
        EXPECT_LE(d.maximum_species_transport_residual, 1.);
        EXPECT_LE(d.maximum_population_transport_residual, 1.);
        EXPECT_LE(d.maximum_shape_transport_residual, 1.);
        EXPECT_LE(d.maximum_energy_transport_residual, 1.);
    }
}

template<class Trial> void compare_zero(const Fixture& f, const Trial& actual, const Trial& expected)
{
    const auto& a = actual.state();
    const auto& b = expected.state();
    near(a.thermodynamic_pressure, b.thermodynamic_pressure, p0, 2e-12);
    for (size_t i = 0; i < a.cells.size(); ++i)
    {
        const auto& c = a.cells[i];
        const auto& d = b.cells[i];
        near(c.mechanical_pressure, d.mechanical_pressure, p0, 2e-12);
        near((c.velocity - d.velocity).norm(), 0., 1., 1e-11);
        for (size_t p = 0; p < 2; ++p)
        {
            const auto& x = c.phases[p];
            const auto& y = d.phases[p];
            near(x.moles[0], y.moles[0], std::abs(y.moles[0]));
            near(x.temperature, y.temperature, T0);
            near(x.internal_energy, y.internal_energy, std::abs(y.internal_energy));
            const auto& ref = expected.transport_snapshot().cells[i].phases[p];
            const auto& got = actual.transport_snapshot().cells[i].phases[p];
            near(got.advected_material_volume, ref.advected_material_volume, f.mesh->cell_volume(static_cast<LO>(i)));
        }
        near(*c.phase_numbers[1], *d.phase_numbers[1], *d.phase_numbers[1]);
        near(c.qbmm_shape[1]->H2, d.qbmm_shape[1]->H2, d.qbmm_shape[1]->H2);
        near(c.qbmm_shape[1]->H3, d.qbmm_shape[1]->H3, d.qbmm_shape[1]->H3);
    }
    for (size_t j = 0; j < actual.owned_phase_transport().size(); ++j)
        near(actual.owned_phase_transport()[j].material_volume_flux,
            expected.owned_phase_transport()[j].material_volume_flux, 1., 1e-11);
}

TEST(QbmmCapillaryImplicit, ZeroTensionParityWithAbsentNonzeroAndEngagedZeroGravity)
{
    for (auto mode : {Model::Velocity::SharedCarrier, Model::Velocity::SuppliedPhaseSlip})
        for (auto gravity : std::array<std::optional<double>, 3>{std::nullopt, -.5, 0.})
        {
            Scenario setup{.cap = false, .loop = true, .vacuum = true, .velocity = mode, .tension = 0.};
            Fixture legacy(setup);
            setup.cap = true;
            Fixture zero(setup);
            if (gravity)
            {
                Coupler a(zero.flow, zero.controls(gravity)), b(legacy.flow, legacy.controls(gravity));
                auto candidate = a.preview(dt), ref = b.preview(dt);
                compare_zero(zero, candidate, ref);
                check_report(zero, candidate.state(), a.qbmm_report(candidate));
            }
            else
            {
                auto candidate = zero.flow->preview(dt), ref = legacy.flow->preview(dt);
                compare_zero(zero, candidate, ref);
                check_report(zero, candidate.state(), zero.flow->qbmm_report(candidate));
            }
        }
}

TEST(QbmmCapillaryImplicit, CollectiveLawBasisAndExactFamilySlotLayout)
{
    Fixture f({.empty_owners = true});
    const int rank = f.mesh->owned_cell_map()->getComm()->getRank();
    const auto reject = [&](Flow::Options o) { EXPECT_THROW((void) Flow(f.mesh, f.eos, o), std::exception); };
    if (f.ranks > 1)
    {
        auto o = f.options;
        if (rank == f.ranks - 1)
            o.qbmm_surface_tension_laws[1] = Fixture::make_law(.065);
        reject(o);
    }
    for (bool enabled : {false, true})
    {
        auto o = f.options;
        o.qbmm_model.capillarity = enabled;
        if (!enabled)
            o.qbmm_surface_tension_laws.clear();
        if (rank == f.ranks - 1)
            o.qbmm_capillary_energy_basis = R::QbmmCapillaryEnergyBasis::FullInterfacialEnergy;
        reject(o);
    }
    for (bool extras : {false, true})
    {
        // There is still one valid nonzero law and family in either malformed layout.
        auto o = f.options;
        auto gases = f.eos;
        gases.push_back(gases[1]);
        o.phase_roles.push_back({Flow::PhaseRole::DispersedGas, "second"});
        o.qbmm_families.push_back(std::make_shared<const R::QbmmPopulationSchema>(f.catalog, f.catalog->fingerprint(),
            "second", o.phase_roles[2], scale, std::vector<R::QbmmMassFraction>{{17, 1.}}));
        o.qbmm_surface_tension_laws.push_back(Fixture::make_law(sigma));
        o.qbmm_eos_law_identities.push_back(o.qbmm_eos_law_identities[1]);
        if (rank == f.ranks - 1)
        {
            if (extras)
                o.qbmm_surface_tension_laws[0] = Fixture::make_law(0.);
            else
                o.qbmm_surface_tension_laws[2].reset();
        }
        EXPECT_THROW((void) Flow(f.mesh, gases, o), std::exception);
    }
    auto o = f.options;
    auto gases = f.eos;
    gases.push_back(gases[1]);
    o.phase_roles.push_back({Flow::PhaseRole::DispersedGas, "count-only"});
    o.qbmm_families.push_back(nullptr);
    o.qbmm_surface_tension_laws.push_back(nullptr);
    o.qbmm_eos_law_identities.push_back(o.qbmm_eos_law_identities[1]);
    EXPECT_THROW((void) Flow(f.mesh, gases, o), std::exception);

    o.phase_roles[2] = {Flow::PhaseRole::BulkGas, "pool"};
    o.qbmm_model.bulk_gas_conversion = true;
    const std::array<bool, 3> bound{false, true, false};
    const std::array<R::SpeciesId, 1> ids{17};
    o.qbmm_bulk_gas_pool = std::make_shared<const R::QbmmBulkGasPoolBinding>(f.catalog, f.catalog->fingerprint(),
        std::span(o.phase_roles), 2, ids, R::QbmmPoolConversionDirection::Bidirectional, bound);
    EXPECT_THROW((void) Flow(f.mesh, gases, o), std::exception);
}

TEST(QbmmCapillaryImplicit, RejectsUnpairedSourcesLegacyRestartAndCountOnlyMigration)
{
    Fixture f({.empty_owners = true});
    auto retained = f.flow->preview(dt);
    const auto revision = f.flow->state().revision;
    const auto fp = f.catalog->fingerprint();
    const auto reject = [&](auto edit)
    {
        auto o = f.controls(0.);
        edit(o);
        EXPECT_THROW((void) Coupler(f.flow, o), std::exception);
        EXPECT_EQ(f.flow->state().revision, revision);
    };
    reject(
        [&](auto& o)
        {
            o.mechanism = std::make_shared<const R::ReactionMechanism>(f.catalog,
                std::vector<R::ReactionDefinition>{
                    {33, "phase change", {{17, Phase::Liquid, -1., {}}, {17, Phase::Dispersed, 1., "bubbles"}}, 0.}},
                f.eos[0]->energy_convention());
        });
    reject(
        [&](auto& o)
        {
            o.population_events =
                std::make_shared<const R::MixturePopulationEventProvider>(R::MixturePopulationEventProvider{"birth", 1,
                    fp, [](const auto&) { return std::vector<BubbleGasPhysics::PopulationNumberEvent>{}; }});
        });
    reject(
        [&](auto& o)
        {
            o.qbmm_population = std::make_shared<const R::MixtureQbmmProvider>(R::MixtureQbmmProvider{
                {"family", 1, fp}, nullptr, [](const auto&) { return std::vector<R::QbmmEventOperation>{}; }});
        });
    reject(
        [&](auto& o)
        {
            o.interphase = std::make_shared<const R::MixtureInterphaseEventProvider>(
                R::MixtureInterphaseEventProvider{{"interphase", 1, fp}, std::make_shared<R::InterphaseConfiguration>(),
                    [](const auto&) { return std::vector<std::vector<double>>{}; }});
        });
    reject([](auto& o) { o.qbmm_source_substep_relative_tolerance = 1e-5; });
    std::vector<Flow::CellSources> packets(f.mesh->num_owned_cells());
    for (auto& p : packets)
        p.species_moles = {{0.}, {1.}};
    EXPECT_THROW((void) f.flow->preview(dt, packets), std::exception);
    int calls = 0;
    auto generic =
        std::make_shared<const Flow::SourceStageProvider>(Flow::SourceStageProvider{"generic", 1, fp, [&](const auto&)
            {
                ++calls;
                return Flow::SourceStageResult{};
            }});
    EXPECT_THROW((void) f.flow->preview_with_sources(dt, generic), std::exception);
    EXPECT_EQ(calls, 0);
    EXPECT_EQ(f.flow->state().revision, revision);
    f.flow->commit(retained);

    Fixture legacy({.cap = false, .tension = 0.});
    auto archive = legacy.flow->serialize_qbmm_restart();
    for (double tension : {0., sigma})
    {
        Fixture target({.tension = tension});
        const auto staged = target.flow->preview(dt);
        EXPECT_THROW(target.flow->restore_qbmm_restart(archive), std::exception);
        auto count_options = target.options;
        count_options.qbmm_model.capillarity = false;
        count_options.qbmm_surface_tension_laws.clear();
        count_options.qbmm_families.clear();
        Flow count_only(target.mesh, target.eos, count_options);
        auto count_state = legacy.initial;
        count_state.qbmm_families.clear();
        Flow::QbmmInitialization choices;
        for (auto& c : count_state.cells)
        {
            c.qbmm_shape.clear();
            for (size_t p = 0; p < c.phases.size(); ++p)
                c.phases[p].thermodynamics = target.eos[p];
            const double n = *c.phase_numbers[1];
            choices.cells.push_back({std::nullopt, std::vector<R::QbmmAtom>{{.4 * n, 1.}, {.6 * n, 4.}}});
        }
        count_only.initialize(count_state);
        const auto checkpoint = count_only.checkpoint();
        EXPECT_THROW(target.flow->restore_qbmm_checkpoint(count_only, checkpoint, choices), std::exception);
        target.flow->commit(staged);
    }
}

TEST(QbmmCapillaryImplicit, CheckpointPreservesStandaloneIntervalUnderNewController)
{
    Fixture f({.empty_owners = true});
    f.flow->commit(f.flow->preview(dt));
    Coupler controller(f.flow, f.controls(std::nullopt));
    const auto saved = controller.checkpoint();
    controller.restore(saved);
    EXPECT_FALSE(controller.qbmm_report().provenance.controller_configuration_signature);
    const auto archive = controller.serialize_qbmm_restart();
    controller.restore_qbmm_restart(archive);
    near(f.flow->state().time, dt, dt);
    EXPECT_FALSE(controller.qbmm_report().provenance.controller_configuration_signature);
    controller.commit(controller.preview(dt));
    near(f.flow->state().time, 2. * dt, 2. * dt);
    EXPECT_TRUE(controller.qbmm_report().provenance.controller_configuration_signature);
    controller.restore_qbmm_restart(archive);
    near(f.flow->state().time, dt, dt);
    EXPECT_FALSE(controller.qbmm_report().provenance.controller_configuration_signature);
}

TEST(QbmmCapillaryImplicit, InitialPortableStateBindsAbsentAcceleration)
{
    Fixture source({.empty_owners = true});
    const auto archive = source.flow->serialize_qbmm_restart();
    Fixture target({.empty_owners = true});
    target.flow->restore_qbmm_restart(archive);
    EXPECT_THROW((void) Coupler(target.flow, target.controls(0.)), std::exception);
    Coupler controller(target.flow, target.controls(std::nullopt));
    controller.commit(controller.preview(dt));
    near(target.flow->state().time, dt, dt);
}

TEST(QbmmCapillaryImplicit, ExactlyMatchedGasEnergyWithIllConditionedReferenceRejectsCollectively)
{
    Fixture f({.two = false, .vacuum = true, .empty_owners = true});
    // This is the same ideal gas on every rank, with a constant shift in e and h.
    // The binary mass, atom count and reference make U at T0 exactly representable.
    constexpr double reference = 0x1p36, count = 0x1p50, mass = count * 2. * scale;
    const auto original = f.eos[1];
    f.eos[1] = std::make_shared<const R::MixtureThermodynamics>(f.catalog, original->bounds(), R::EOSKind::Gas,
        [original](double t, double p, std::span<const double> x)
        {
            auto node = original->evaluate(t, p, x);
            node.internal_energy = reference + cv * (t - T0);
            node.enthalpy = node.internal_energy + p / node.density;
            return node;
        });
    Flow flow(f.mesh, f.eos, f.options);
    auto state = f.initial;
    int affected = 0;
    for (size_t i = 0; i < state.cells.size(); ++i)
    {
        auto& c = state.cells[i];
        c.phases[1].thermodynamics = f.eos[1];
        if (*c.phase_numbers[1] == 0.)
            continue;
        ++affected;
        const double v = reference_family(false, count, T0, p0, sigma, {}).volume;
        const double ml = rho_l * (f.mesh->cell_volume(static_cast<LO>(i)) - v);
        c.phases[0] = {f.eos[0], {ml / molar_mass}, p0, ml * cv_l * T0, T0};
        c.phases[1] = {f.eos[1], {mass / molar_mass}, p0, mass * reference, T0};
        c.phase_numbers[1] = count;
        c.qbmm_shape[1] = R::QbmmShapeState{4. * count, 8. * count};
        const double roundoff = 64. * std::numeric_limits<double>::epsilon() * (2. * mass * reference + p0 * v);
        const double gas_budget = .25 * f.options.conservation_relative_tolerance * mass * cv * T0;
        EXPECT_GT(roundoff, gas_budget);
        EXPECT_LT(roundoff, gas_budget + .25 * f.options.conservation_relative_tolerance * ml * cv_l * T0);
    }
    EXPECT_EQ(int(f.sum(affected)), 1);
    if (affected)
        EXPECT_THROW(flow.initialize(state), std::invalid_argument);
    else
        EXPECT_THROW(flow.initialize(state), std::runtime_error); // Peer failure from collective_local_validation.
    EXPECT_FALSE(flow.initialized());
}

TEST(QbmmCapillaryImplicit, RankLocalUnbracketedNodeRollsBackAndRetainsEarlierTrial)
{
    Fixture f({.empty_owners = true});
    const auto good = f.flow->preview(dt);
    const auto revision = f.flow->state().revision;
    auto invalid = f.flow->state();
    if (!invalid.cells.empty())
    {
        auto& c = invalid.cells.front();
        // Same total mass, 2^30 more bubbles. Internal Laplace pressure exceeds the gas EOS upper endpoint.
        const double change = 0x1p30;
        *c.phase_numbers[1] *= change;
        c.qbmm_shape[1]->H2 /= change;
        c.qbmm_shape[1]->H3 /= change * change;
    }
    EXPECT_THROW(f.flow->initialize(invalid), std::exception);
    EXPECT_EQ(f.flow->state().revision, revision);
    check_report(f, f.flow->state(), f.flow->qbmm_report());
    f.flow->commit(good);
}

TEST(QbmmCapillaryImplicit, RankLocalCapillaryFoldRejectsWithoutReplacingLiveState)
{
    Fixture f({.two = false, .empty_owners = true});
    // v(p)=v_f*exp(-(p-p_f)/K). At the fold the Laplace jump is 3K.
    constexpr double pf = 145000., K = 20000., m = 2. * scale;
    constexpr double rf = 2. * sigma / (3. * K);
    constexpr double vf = (4. * std::numbers::pi / 3.) * rf * rf * rf / m;
    f.eos[1] = std::make_shared<const R::MixtureThermodynamics>(f.catalog,
        R::ThermodynamicBounds{200., 450., 60000., pf - 1.}, R::EOSKind::Gas,
        [](double t, double p, std::span<const double>)
        {
            double v = vf * std::exp(-(p - pf) / K), rho = 1. / v;
            double e = 4000. * t - (p + K) * v;
            return R::MixtureThermodynamicPoint{rho, e, e + p * v, 4000., p * v / K, 0., rho / K, {p}, {}};
        });
    double lo = p0, hi = pf;
    for (int j = 0; j < 80; ++j)
    {
        const double p = std::midpoint(lo, hi);
        if (p - 3. * K * std::exp((p - pf) / (3. * K)) > p0)
            hi = p;
        else
            lo = p;
    }
    const double p = std::midpoint(lo, hi), v = vf * std::exp(-(p - pf) / K);
    auto initial = f.initial;
    for (size_t i = 0; i < initial.cells.size(); ++i)
    {
        auto& c = initial.cells[i];
        const double bulk = f.mesh->cell_volume(static_cast<LO>(i));
        const double mg = .125 * bulk / v, ml = .875 * bulk * rho_l;
        c.phases[0] = {f.eos[0], {ml / molar_mass}, p0, ml * cv_l * T0, T0};
        c.phases[1] = {f.eos[1], {mg / molar_mass}, p0, mg * (4000. * T0 - (p + K) * v), T0};
        c.phase_numbers[1] = mg / m;
        c.qbmm_shape[1] = R::QbmmShapeState{4. * mg / m, 8. * mg / m};
    }
    Flow flow(f.mesh, f.eos, f.options);
    flow.initialize(initial);
    const auto retained = flow.preview(dt);
    const auto before = flow.state();
    auto bad = before;
    if (!bad.cells.empty())
    {
        auto& c = bad.cells.front();
        // Dividing each mass by eight doubles the jump. The new maximum
        // admissible carrier pressure is pf - 3*K*(1+log(2)), below p0.
        *c.phase_numbers[1] *= 8.;
        c.qbmm_shape[1]->H2 /= 8.;
        c.qbmm_shape[1]->H3 /= 64.;
    }
    EXPECT_THROW(flow.initialize(bad), std::exception);
    EXPECT_EQ(flow.state().revision, before.revision);
    for (size_t i = 0; i < before.cells.size(); ++i)
        near(*flow.state().cells[i].phase_numbers[1], *before.cells[i].phase_numbers[1],
            *before.cells[i].phase_numbers[1], 1e-14);
    flow.commit(retained);
}

} // namespace
