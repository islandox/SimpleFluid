/** Fixed-mesh capillary restart and reporting contracts. */
#include "QbmmPoolTestSupport.hh"
#include "QbmmRestartTestSupport.hh"
#include "geometry/mesh/OrthogonalCartesian3D.hh"
#include "geometry/mesh/OrthogonalCylindrial3D.hh"
#include "solvers/ReactingMixtureCoupler.hh"
#include "utils/testing_environment.hh"

#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <numeric>
#include <string_view>

namespace
{
using namespace SimpleFluid;
namespace R = Reacting;
namespace Restart = Testing::QbmmRestart;
using Flow = R::LowMachMixtureSolver;
using Model = R::QbmmModelOptions;
using Controller = R::ReactingMixtureCoupler;
using Phase = R::SpeciesPhase;
using V = Flow::Vector;
using LO = Flow::Pack::local_ordinal_type;
const auto environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);

constexpr double p0 = 80000., t0 = 300., sigma0 = .06, scale = 0x1p-56, dt = 1. / 64.;
constexpr double cv = 1000., gas_R = 400., liquid_cv = 2300., liquid_rho = 800., molar_mass = .02;
constexpr R::SpeciesId material_id = 17, isomer_id = 31;
constexpr std::array support{1., 3.};
constexpr double sphere_volume_factor = 4. * std::numbers::pi / 3.;
constexpr std::uint64_t restart_magic = 0x5453524d4d425153ULL;

enum class Mode
{
    Implicit,
    SuppliedSlip,
    Kinetic,
    AxialKinetic,
    Linear,
    TvdMc
};

constexpr std::array modes{
    Mode::Implicit, Mode::SuppliedSlip, Mode::Kinetic, Mode::AxialKinetic, Mode::Linear, Mode::TvdMc};

void near(double actual, double expected, double physical_scale, double relative = 3e-9)
{
    EXPECT_NEAR(actual, expected, relative * physical_scale);
}

void near_vector(const V& actual, const V& expected, double physical_scale)
{
    for (size_t axis = 0; axis < 3; ++axis)
        near(actual.component(axis), expected.component(axis), physical_scale);
}

// The ideal gas mass equation is p_l r^3 + 2 sigma r^2 = m R T / (4 pi / 3).
// Solve the increasing polynomial directly, independently of the pressure-space kernel.
double radius(double mass, double temperature, double liquid_pressure, double sigma)
{
    double lower = 0., upper = std::cbrt(mass * gas_R * temperature / (sphere_volume_factor * liquid_pressure));
    for (int i = 0; i < 64; ++i)
    {
        const double r = std::midpoint(lower, upper);
        if (sphere_volume_factor * r * r * (liquid_pressure * r + 2. * sigma) < mass * gas_R * temperature)
            lower = r;
        else
            upper = r;
    }
    return std::midpoint(lower, upper);
}

struct Scenario
{
    Mode mode = Mode::Implicit;
    bool capillarity = true, partitioned = false, coupled_sources = false, vacuum_upper = false;
    double tension = sigma0, minimum_law_temperature = 220., height = 1.;
    std::string_view law_identity = "portable capillary test law";
    std::uint64_t law_revision = 1, eos_revision = 1, viscosity_revision = 1;
    std::optional<double> gravity;
};

struct Fixture
{
    Scenario setup;
    std::shared_ptr<Flow::Mesh> mesh;
    std::shared_ptr<const R::SpeciesCatalog> catalog;
    std::vector<std::shared_ptr<const R::MixtureThermodynamics>> eos;
    Flow::Options options;
    std::shared_ptr<Flow> flow;
    mutable int node_calls = 0, chemistry_calls = 0, interphase_calls = 0, face_calls = 0, population_calls = 0;

    explicit Fixture(Scenario spec = {}, bool initialize = true) : setup(spec)
    {
        const auto comm = Tpetra::getDefaultComm();
        const auto ranks = size_t(comm->getSize());
        if (const char* expected = std::getenv("SIMPLEFLUID_CAPILLARY_RANKS"))
            EXPECT_EQ(comm->getSize(), std::atoi(expected));
        Flow::Mesh::DistributionOptions partition{.allow_empty_partitions = true};
        partition.orthogonal_partitions =
            setup.partitioned ? std::array<size_t, 3>{1, 1, ranks} : std::array<size_t, 3>{1, ranks, 1};
        const ArrReal z{0., setup.height / 2., setup.height};
        if (setup.mode == Mode::AxialKinetic)
            mesh = std::make_shared<Flow::Mesh>(
                std::make_shared<Flow::Mesh::Cylindrical>(Vec3D<ArrReal>{ArrReal{1., 2.}, ArrReal{0., .5}, z}),
                partition);
        else
            mesh = std::make_shared<Flow::Mesh>(
                std::make_shared<Flow::Mesh::Cartesian>(Vec3D<ArrReal>{ArrReal{0., 1.}, ArrReal{0., 1.}, z}),
                partition);
        EXPECT_EQ(sum(int(mesh->num_owned_cells() == 0)), int(ranks) - (setup.partitioned && ranks > 1 ? 2 : 1));

        catalog = std::make_shared<const R::SpeciesCatalog>(std::vector<R::SpeciesDefinition>{
            {material_id, "material", molar_mass, {{"X", 1}}, {Phase::Liquid, Phase::Dispersed, Phase::Resolved}},
            {isomer_id, "isomer", molar_mass, {{"X", 1}}, {Phase::Liquid}}});
        const R::ThermodynamicBounds bounds{200., 450., 10000., 2e6};
        auto liquid = R::make_linear_compressible_mixture_liquid(catalog, bounds, [](auto)
            { return R::LinearCompressibleMixtureLiquid{t0, p0, liquid_rho, liquid_cv, 0., 0., liquid_cv * t0}; });
        const R::IdealGasCaloricSpecies gas_data{cv * molar_mass, t0, cv * t0 * molar_mass};
        auto gas = R::make_ideal_gas_mixture(
            catalog, {gas_data, gas_data}, bounds, R::EnergyConvention::IncludesFormationEnergy, gas_R * molar_mass);
        eos = {liquid, gas};
        const auto fp = catalog->fingerprint();
        options.minimum_pressure = 45000.;
        options.maximum_pressure = 160000.;
        options.linear.preconditioner = LinearPreconditioner::None;
        options.linear.tolerance = 1e-12;
        options.phase_roles = {{Flow::PhaseRole::BulkLiquid, "liquid"}, {Flow::PhaseRole::DispersedGas, "bubbles"}};
        options.qbmm_eos_law_identities = {
            R::ThermalLawIdentity{"restart liquid", setup.eos_revision, fp}, std::nullopt};
        options.mixture_dynamic_viscosity = [](auto, auto) { return 0.; };
        options.qbmm_mixture_viscosity_identity = R::ThermalLawIdentity{"inviscid", setup.viscosity_revision, fp};
        options.qbmm_model.capillarity = setup.capillarity;
        if (setup.capillarity)
            options.qbmm_surface_tension_laws = {nullptr,
                std::make_shared<const R::SurfaceTensionLaw>(R::make_constant_surface_tension_law(setup.tension,
                    std::string(setup.law_identity), setup.law_revision, setup.minimum_law_temperature))};
        R::QbmmClosureVersions versions;
        if (setup.mode == Mode::SuppliedSlip)
            options.qbmm_model.velocity = Model::Velocity::SuppliedPhaseSlip;
        else if (setup.mode == Mode::Linear || setup.mode == Mode::TvdMc)
        {
            options.qbmm_model.family_transport = Model::FamilyTransport::RealizableLinearSSPRK2;
            if (setup.mode == Mode::TvdMc)
                options.qbmm_model.linear_slope_limiter = Model::LinearSlopeLimiter::TvdMc;
        }
        else if (setup.mode == Mode::Kinetic || setup.mode == Mode::AxialKinetic)
        {
            options.qbmm_model.family_transport = Model::FamilyTransport::KineticEuler;
            options.qbmm_model.velocity = Model::Velocity::NodeDependentSlip;
            const R::QbmmLawMetadata metadata{"axial restart slip", 1, R::QbmmLawKind::NodeSlip, "node", "m/s"};
            versions.laws.push_back(metadata);
            options.qbmm_node_slip_laws = {nullptr, std::make_shared<const R::QbmmNodeSlipLaw>(
                                                        R::QbmmNodeSlipLaw{metadata, [this](const R::QbmmNodeSlipInput&)
                                                            {
                                                                ++node_calls;
                                                                return std::array{0., 0., 0.};
                                                            }})};
        }
        if (setup.coupled_sources)
        {
            versions.source_identity = "restart breakup";
            versions.source = 1;
        }
        options.qbmm_families = {
            nullptr, std::make_shared<const R::QbmmPopulationSchema>(catalog, fp, "bubbles", options.phase_roles[1],
                         scale, std::vector<R::QbmmMassFraction>{{material_id, 1.}, {isomer_id, 0.}}, versions)};
        flow = std::make_shared<Flow>(mesh, eos, options);
        if (initialize)
            flow->initialize(initial_state());
    }

    template<typename T> T sum(T local) const
    {
        T global{};
        Teuchos::reduceAll(*mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local, &global);
        return global;
    }

    Flow::State initial_state() const
    {
        constexpr double mixture_density = 700.;
        Flow::State state;
        state.thermodynamic_pressure = p0;
        state.qbmm_families = {std::nullopt, Flow::qbmm_family_stamp(*options.qbmm_families[1])};
        for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
        {
            const auto cell_id = static_cast<LO>(c);
            const double z = mesh->cell_centroid(cell_id).z, bulk = mesh->cell_volume(cell_id);
            const bool upper = z > setup.height / 2.;
            const double t = t0 + (setup.coupled_sources && upper ? 10. : 0.);
            const double p = p0 + mixture_density * setup.gravity.value_or(0.) * (z - setup.height / 2.);
            const double sigma = setup.capillarity ? setup.tension : 0.;
            const double rs = radius(scale, t, p, sigma), rl = radius(3. * scale, t, p, sigma);
            const double unit_volume = sphere_volume_factor * (2. * rs * rs * rs + rl * rl * rl);
            const double count_unit = setup.vacuum_upper && upper ? 0.
                                                                  : bulk * (liquid_rho - mixture_density) /
                                                                        (liquid_rho * unit_volume - 5. * scale);
            const double gas_mass = count_unit * 5. * scale,
                         liquid_mass = (bulk - count_unit * unit_volume) * liquid_rho;
            auto& cell = state.cells.emplace_back();
            cell.mechanical_pressure = p - p0;
            cell.phases = {{eos[0], {liquid_mass / molar_mass, 0.}, p, liquid_mass * liquid_cv * t, t},
                {eos[1], {gas_mass / molar_mass, 0.}, p, gas_mass * cv * t, gas_mass > 0. ? t : 0.}};
            cell.phase_numbers = {std::nullopt, 3. * count_unit};
            cell.qbmm_shape = {std::nullopt, R::QbmmShapeState{11. * count_unit, 29. * count_unit}};
            if (setup.mode == Mode::SuppliedSlip)
                cell.drift_velocity.resize(eos.size());
        }
        return state;
    }

    R::ReactingMixtureOptions controls() const
    {
        R::ReactingMixtureOptions result;
        const auto fp = catalog->fingerprint();
        std::vector<R::ReactionDefinition> reactions;
        if (setup.coupled_sources)
            reactions.push_back({42, "liquid isomerization",
                {{material_id, Phase::Liquid, -1., {}}, {isomer_id, Phase::Liquid, 1., {}}}, 0.});
        result.mechanism =
            std::make_shared<const R::ReactionMechanism>(catalog, std::move(reactions), eos[0]->energy_convention());
        result.phases = {{Phase::Liquid, {}, {Phase::Liquid, Phase::Liquid}}, {Phase::Dispersed, "bubbles", {}}};
        result.source_identity = "capillary restart controller";
        if (setup.gravity)
            result.body_acceleration = V{0., 0., *setup.gravity};
        if (!setup.coupled_sources)
            return result;

        result.source = [this](const auto&, double)
        {
            ++chemistry_calls;
            R::ReactionSourceInput input;
            input.integratedExtents = {{42, .125}};
            input.heat.integratedEnergy = 150.;
            return input;
        };
        R::InterphaseConfiguration heat{{"restart heat slots", 1, fp},
            {{"liquid to bubble", R::InterphaseStageKind::Heat, {}, {{0, 1}}}}, {nullptr, nullptr}, {}};
        result.interphase = std::make_shared<const R::MixtureInterphaseEventProvider>(
            R::MixtureInterphaseEventProvider{{"restart interphase", 1, fp},
                std::make_shared<const R::InterphaseConfiguration>(std::move(heat)), [this](const auto&)
                {
                    ++interphase_calls;
                    return std::vector<std::vector<double>>{{50.}};
                }});
        result.face_transport = {{"restart Fourier", 1, fp, 1, {},
            R::MixtureFourierLaw{"bubble face conductance", 1, fp, [this](const auto&)
                {
                    ++face_calls;
                    return 5.;
                }}}};
        result.qbmm_population = std::make_shared<const R::MixtureQbmmProvider>(
            R::MixtureQbmmProvider{{"restart breakup", 1, fp}, nullptr, [this](const R::MixtureQbmmContext& input)
                {
                    ++population_calls;
                    if (input.quadrature.active_atoms != 2)
                        return std::vector<R::QbmmEventOperation>{};
                    const auto atom = input.quadrature.atoms[1];
                    return std::vector<R::QbmmEventOperation>{
                        R::QbmmBreakup{1, atom.count / 32., {{3., atom.mass_over_scale / 3.}}}};
                }});
        return result;
    }

    int callbacks() const { return node_calls + chemistry_calls + interphase_calls + face_calls + population_calls; }
};

std::uint64_t read_word(std::span<const std::byte> payload, size_t position)
{
    const auto bytes = payload.subspan(8 * position, 8);
    std::uint64_t word = 0;
    for (size_t i = 0; i < bytes.size(); ++i)
        word |= std::to_integer<std::uint64_t>(bytes[i]) << (8 * i);
    return word;
}

void expect_version(std::span<const std::byte> image, std::uint64_t version)
{
    ASSERT_GE(image.size(), 16u);
    EXPECT_EQ(read_word(image, 0), restart_magic);
    EXPECT_EQ(read_word(image, 1), version);
}

void expect_capillary_header(std::span<const std::byte> image, Mode mode)
{
    expect_version(image, 11);
    ASSERT_GE(image.size(), 40u);
    EXPECT_EQ(read_word(image, 2), 14 + static_cast<std::uint64_t>(mode));
    EXPECT_EQ(read_word(image, 3), 1u);
    EXPECT_EQ(
        read_word(image, 4), static_cast<std::uint64_t>(R::QbmmCapillaryEnergyBasis::MechanicalGasInternalEnergy));
}

void compare_states(const Flow::State& actual, const Flow::State& expected)
{
    EXPECT_EQ(actual.revision, expected.revision);
    ASSERT_EQ(actual.qbmm_families.size(), expected.qbmm_families.size());
    for (size_t p = 0; p < actual.qbmm_families.size(); ++p)
    {
        ASSERT_EQ(bool(actual.qbmm_families[p]), bool(expected.qbmm_families[p]));
        if (actual.qbmm_families[p])
        {
            EXPECT_EQ(actual.qbmm_families[p]->family_fingerprint, expected.qbmm_families[p]->family_fingerprint);
            EXPECT_EQ(actual.qbmm_families[p]->catalog_fingerprint, expected.qbmm_families[p]->catalog_fingerprint);
        }
    }
    near(actual.time, expected.time, std::max(dt, expected.time));
    near(actual.thermodynamic_pressure, expected.thermodynamic_pressure, p0);
    ASSERT_EQ(actual.cells.size(), expected.cells.size());
    for (size_t c = 0; c < actual.cells.size(); ++c)
    {
        const auto& a = actual.cells[c];
        const auto& b = expected.cells[c];
        near(a.mechanical_pressure, b.mechanical_pressure, support[1] * liquid_rho);
        near_vector(a.velocity, b.velocity, 1.);
        ASSERT_EQ(a.phases.size(), b.phases.size());
        for (size_t p = 0; p < a.phases.size(); ++p)
        {
            const auto& x = a.phases[p];
            const auto& y = b.phases[p];
            near(x.temperature, y.temperature, t0);
            near(x.absolute_pressure, y.absolute_pressure, p0);
            near(x.internal_energy, y.internal_energy, std::max(1., std::abs(y.internal_energy)));
            ASSERT_EQ(x.moles.size(), y.moles.size());
            for (size_t s = 0; s < x.moles.size(); ++s)
                near(x.moles[s], y.moles[s], std::max(1., y.moles[s]));
            ASSERT_EQ(bool(a.phase_numbers[p]), bool(b.phase_numbers[p]));
            if (a.phase_numbers[p])
                near(*a.phase_numbers[p], *b.phase_numbers[p], std::max(1., *b.phase_numbers[p]));
            ASSERT_EQ(bool(a.qbmm_shape[p]), bool(b.qbmm_shape[p]));
            if (a.qbmm_shape[p])
            {
                near(a.qbmm_shape[p]->H2, b.qbmm_shape[p]->H2, std::max(1., b.qbmm_shape[p]->H2));
                near(a.qbmm_shape[p]->H3, b.qbmm_shape[p]->H3, std::max(1., b.qbmm_shape[p]->H3));
            }
        }
        ASSERT_EQ(a.drift_velocity.size(), b.drift_velocity.size());
        for (size_t p = 0; p < a.drift_velocity.size(); ++p)
            near_vector(a.drift_velocity[p], b.drift_velocity[p], 1.);
        ASSERT_EQ(a.qbmm_kinetic_closure.size(), b.qbmm_kinetic_closure.size());
        for (size_t p = 0; p < a.qbmm_kinetic_closure.size(); ++p)
        {
            const auto& u = a.qbmm_kinetic_closure[p];
            const auto& v = b.qbmm_kinetic_closure[p];
            ASSERT_EQ(u.has_value(), v.has_value());
            if (u)
            {
                EXPECT_EQ(u->active_atoms, v->active_atoms);
                near_vector(u->drift_momentum, v->drift_momentum, 1.);
                for (size_t n = 0; n < v->active_atoms; ++n)
                    near_vector(u->node_velocities[n], v->node_velocities[n], 1.);
            }
        }
        ASSERT_EQ(a.qbmm_kinetic_eos_volumes.size(), b.qbmm_kinetic_eos_volumes.size());
        for (size_t p = 0; p < a.qbmm_kinetic_eos_volumes.size(); ++p)
            near(a.qbmm_kinetic_eos_volumes[p], b.qbmm_kinetic_eos_volumes[p], 1.);
    }
}

std::vector<double> face_values(const Flow& flow)
{
    std::vector<double> result;
    for (const auto face : flow.volume_flux().owned_face_ids())
        result.push_back(flow.volume_flux().owned_value(face));
    return result;
}

void compare_faces(std::span<const double> actual, std::span<const double> expected)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t f = 0; f < actual.size(); ++f)
        near(actual[f], expected[f], 1.);
}

void expect_report(const Fixture& f, const Flow::State& state, const Flow::QbmmReport& report,
    const Flow::TransportSnapshot* transport = nullptr)
{
    EXPECT_EQ(report.capillary_energy_basis.has_value(), f.setup.capillarity);
    if (f.setup.capillarity)
        EXPECT_EQ(report.capillary_energy_basis, R::QbmmCapillaryEnergyBasis::MechanicalGasInternalEnergy);
    EXPECT_EQ(report.cells.size(), state.cells.size());
    double local_minimum = std::numeric_limits<double>::infinity(), minimum = 0.;
    for (size_t c = 0; c < std::min(state.cells.size(), report.cells.size()); ++c)
    {
        const auto& phase = state.cells[c].phases[1];
        const auto& row = report.cells[c].families.at(1).value();
        const double count = *state.cells[c].phase_numbers[1];
        EXPECT_EQ(row.capillary.has_value(), f.setup.capillarity && count > 0.);
        if (!row.capillary)
            continue;
        const auto& gas = *row.capillary;
        near(gas.carrier_pressure_pa, phase.absolute_pressure, p0);
        near(gas.surface_tension_N_per_m, f.setup.tension, sigma0);
        near(gas.d_surface_tension_dT_N_per_m_K, 0., sigma0 / t0);
        EXPECT_EQ(gas.active_atoms, row.quadrature.active_atoms);
        EXPECT_TRUE(gas.active_atoms == 1 || gas.active_atoms == 2);
        double node_minimum = 1., volume = 0.;
        for (size_t a = 0; a < std::min<size_t>(gas.nodes.size(), gas.active_atoms); ++a)
        {
            const auto& node = gas.nodes[a];
            const auto& quadrature = row.quadrature.atoms[a];
            const double mass = quadrature.mass_over_scale * scale;
            const double r = radius(mass, phase.temperature, phase.absolute_pressure, f.setup.tension);
            const double jump = 2. * f.setup.tension / r;
            const double p = phase.absolute_pressure + jump;
            const double volume_per_bubble = mass * gas_R * phase.temperature / p;
            const double stability = 1. - jump / (3. * p);
            near(node.count, quadrature.count, count);
            near(node.mass_kg_per_bubble, mass, mass);
            near(node.absolute_pressure_pa, p, p);
            near(node.laplace_pressure_pa, jump, p);
            near(node.radius_m, r, r);
            near(node.diameter_m, 2. * r, 2. * r);
            near(node.volume_m3, volume_per_bubble, volume_per_bubble);
            near(node.area_m2, 4. * std::numbers::pi * r * r, 4. * std::numbers::pi * r * r);
            near(node.density_kg_per_m3, mass / volume_per_bubble, mass / volume_per_bubble);
            near(node.stability_margin, stability, 1.);
            node_minimum = std::min(node_minimum, stability);
            volume += quadrature.count * volume_per_bubble;
        }
        near(row.phase_volume_m3, volume, volume);
        near(gas.minimum_stability_margin, node_minimum, 1.);
        local_minimum = std::min(local_minimum, node_minimum);
        const double expected_energy = phase.moles[0] * molar_mass * cv * phase.temperature;
        near(gas.gas_internal_energy_j, expected_energy, expected_energy);
        near(gas.surface_internal_energy_j, 0., expected_energy);
        near(gas.conserved_energy_j, phase.internal_energy, expected_energy);
        EXPECT_EQ(gas.work_volume_difference_m3.has_value(), transport != nullptr);
        if (transport && gas.work_volume_difference_m3)
        {
            const auto work_volume = transport->cells[c].phases[1].advected_material_volume;
            near(*gas.work_volume_difference_m3, volume - work_volume, report.cells[c].bulk_volume_m3);
        }
    }
    Teuchos::reduceAll(*f.mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MIN, 1, &local_minimum, &minimum);
    const auto global = report.families.at(1)->minimum_capillary_stability_margin;
    EXPECT_EQ(global.has_value(), std::isfinite(minimum));
    if (global && std::isfinite(minimum))
        near(*global, minimum, 1.);
}

void expect_restored(const Fixture& fixture, const Flow::QbmmReport& report)
{
    EXPECT_EQ(report.provenance.origin, Flow::QbmmStateOrigin::PortableRestart);
    EXPECT_TRUE(report.provenance.archived_generation);
    EXPECT_EQ(report.receipt_history, fixture.flow->diagnostics().correctors > 0
                                          ? Flow::QbmmReceiptHistory::UnavailableAfterPortableRestart
                                          : Flow::QbmmReceiptHistory::NoInterval);
    EXPECT_FALSE(report.interval);
    EXPECT_EQ(report.body_acceleration_m_per_s2.has_value(), fixture.setup.gravity.has_value());
    if (fixture.setup.gravity && report.body_acceleration_m_per_s2)
        near_vector(*report.body_acceleration_m_per_s2, {0., 0., *fixture.setup.gravity}, 1.);
    expect_report(fixture, fixture.flow->state(), report);
}

TEST(QbmmCapillaryRestart, EffectiveLinearControlsBindAdvancementButNotBatchLayout)
{
    Fixture original;
    original.flow->advance(dt);
    const auto image = original.flow->serialize_qbmm_restart();
    auto opts = original.options;
    opts.momentum_linear = opts.linear;
    opts.carrier_transport_linear = opts.linear;
    opts.carrier_transport_linear->max_batch_width = 1;
    Flow equivalent(original.mesh, original.eos, opts);
    equivalent.restore_qbmm_restart(image);
    compare_states(equivalent.state(), original.flow->state());
    for (const auto role : {&Flow::Options::momentum_linear, &Flow::Options::carrier_transport_linear})
    {
        auto changed = opts;
        ++(changed.*role)->max_iterations;
        Flow receiver(original.mesh, original.eos, changed);
        EXPECT_THROW(receiver.restore_qbmm_restart(image), std::exception);
        EXPECT_FALSE(receiver.initialized());
    }
}

TEST(QbmmCapillaryRestart, FixedTransportModesContinueWithAndWithoutForcing)
{
    for (const auto mode : modes)
        for (const auto gravity : {std::optional<double>{}, std::optional<double>{-.125}})
        {
            SCOPED_TRACE(static_cast<int>(mode));
            SCOPED_TRACE(gravity.has_value());
            const Scenario setup{.mode = mode, .gravity = gravity};
            Fixture original(setup);
            std::unique_ptr<Controller> controller;
            if (gravity)
            {
                controller = std::make_unique<Controller>(original.flow, original.controls());
                controller->advance(dt);
            }
            else
                original.flow->advance(dt);
            const auto image =
                controller ? controller->serialize_qbmm_restart() : original.flow->serialize_qbmm_restart();
            expect_capillary_header(image, mode);

            Fixture resumed(setup, false);
            resumed.flow->restore_qbmm_restart(image);
            EXPECT_EQ(resumed.node_calls, 0);
            compare_states(resumed.flow->state(), original.flow->state());
            compare_faces(face_values(*resumed.flow), face_values(*original.flow));
            const auto restored = resumed.flow->qbmm_report();
            expect_restored(resumed, restored);
            EXPECT_EQ(restored.provenance.controller_configuration_signature.has_value(), gravity.has_value());
            EXPECT_EQ(restored.family_transport, original.options.qbmm_model.family_transport);
            EXPECT_EQ(restored.linear_slope_limiter, original.options.qbmm_model.linear_slope_limiter);
            std::unique_ptr<Controller> continuation;
            if (gravity)
                continuation = std::make_unique<Controller>(resumed.flow, resumed.controls());
            for (int step = 0; step < 2; ++step)
            {
                if (controller)
                {
                    controller->advance(dt);
                    continuation->advance(dt);
                }
                else
                {
                    original.flow->advance(dt);
                    resumed.flow->advance(dt);
                }
                compare_states(resumed.flow->state(), original.flow->state());
                compare_faces(face_values(*resumed.flow), face_values(*original.flow));
            }
            expect_capillary_header(
                continuation ? continuation->serialize_qbmm_restart() : resumed.flow->serialize_qbmm_restart(), mode);
        }
}

TEST(QbmmCapillaryRestart, ZeroTensionIsRecordedAndMatchesCommonPressureContinuation)
{
    for (const auto mode : modes)
        for (const auto gravity : {std::optional<double>{}, std::optional<double>{0.}})
        {
            SCOPED_TRACE(static_cast<int>(mode));
            SCOPED_TRACE(gravity.has_value());
            const Scenario zero{.mode = mode, .tension = 0., .gravity = gravity};
            const auto attach = [&](Fixture& fixture)
            { return gravity ? std::make_unique<Controller>(fixture.flow, fixture.controls()) : nullptr; };
            const auto step = [](Fixture& fixture, Controller* controller)
            {
                if (controller)
                    controller->advance(dt);
                else
                    fixture.flow->advance(dt);
            };

            Fixture original(zero);
            const auto original_controller = attach(original);
            step(original, original_controller.get());
            const auto image = original_controller ? original_controller->serialize_qbmm_restart()
                                                   : original.flow->serialize_qbmm_restart();
            expect_capillary_header(image, mode);
            Fixture resumed(zero, false);
            resumed.flow->restore_qbmm_restart(image);
            expect_restored(resumed, resumed.flow->qbmm_report());
            const auto resumed_controller = attach(resumed);

            auto common_setup = zero;
            common_setup.capillarity = false;
            Fixture common(common_setup);
            const auto common_controller = attach(common);
            step(common, common_controller.get());
            for (int interval = 0; interval < 2; ++interval)
            {
                step(resumed, resumed_controller.get());
                step(common, common_controller.get());
                compare_states(resumed.flow->state(), common.flow->state());
                compare_faces(face_values(*resumed.flow), face_values(*common.flow));
            }
            expect_report(common, common.flow->state(), common.flow->qbmm_report());
        }
}

void compare_coupled_diagnostics(const Controller::Diagnostics& actual, const Controller::Diagnostics& expected)
{
    EXPECT_EQ(actual.correctors, expected.correctors);
    ASSERT_EQ(actual.reaction_extents.size(), 1u);
    ASSERT_EQ(expected.reaction_extents.size(), 1u);
    near(actual.reaction_extents[0], expected.reaction_extents[0], 1.);
    near(actual.external_heat, expected.external_heat, 300.);
    near(actual.net_thermal_energy, expected.net_thermal_energy, 300.);
    near(actual.flow.pressure_work, expected.flow.pressure_work, 300.);
    ASSERT_EQ(actual.population_number_changes.size(), expected.population_number_changes.size());
    for (size_t p = 0; p < expected.population_number_changes.size(); ++p)
        near(actual.population_number_changes[p], expected.population_number_changes[p],
            std::max(1., std::abs(expected.population_number_changes[p])));
}

TEST(QbmmCapillaryRestart, CoupledChemistryPopulationInterphaseAndFourierReplay)
{
    const auto comm = Tpetra::getDefaultComm();
    const auto* writer = std::getenv("SIMPLEFLUID_C5_RESTART_WRITE");
    const auto* reader = std::getenv("SIMPLEFLUID_C5_RESTART_READ");
    if (writer || reader)
    {
        const auto* ranks = std::getenv("SIMPLEFLUID_C5_RESTART_RANKS");
        ASSERT_NE(ranks, nullptr);
        ASSERT_EQ(comm->getSize(), std::atoi(ranks));
    }
    const Scenario setup{.partitioned = true, .coupled_sources = true, .gravity = -.125};
    std::vector<std::byte> first, next;
    if (reader)
    {
        first = Restart::read_restart(*comm, reader, ".first");
        next = Restart::read_restart(*comm, reader, ".next");
    }
    else
    {
        Fixture running(setup);
        Controller controller(running.flow, running.controls());
        const auto trial = controller.preview(dt);
        const auto report = controller.qbmm_report(trial);
        expect_report(running, trial.state(), report, &trial.transport_snapshot());
        EXPECT_TRUE(trial.interphase_receipt());
        EXPECT_GT(running.sum(running.chemistry_calls), 0);
        EXPECT_GT(running.sum(running.interphase_calls), 0);
        EXPECT_GT(running.sum(running.face_calls), 0);
        EXPECT_GT(running.sum(running.population_calls), 0);
        ASSERT_EQ(trial.diagnostics().population_number_changes.size(), 2u);
        EXPECT_GT(trial.diagnostics().population_number_changes[1], 0.);
        controller.commit(trial);
        expect_report(running, running.flow->state(), controller.qbmm_report(), &trial.transport_snapshot());
        first = controller.serialize_qbmm_restart();
        controller.advance(dt);
        controller.advance(dt);
        next = controller.serialize_qbmm_restart();
        if (writer)
        {
            Restart::write_restart(*comm, writer, ".first", first);
            Restart::write_restart(*comm, writer, ".next", next);
            return;
        }
    }

    Fixture attached(setup);
    Controller continuation(attached.flow, attached.controls());
    continuation.restore_qbmm_restart(first);
    EXPECT_EQ(attached.callbacks(), 0);
    expect_restored(attached, continuation.qbmm_report());
    EXPECT_TRUE(continuation.qbmm_report().provenance.controller_configuration_signature);
    ASSERT_EQ(continuation.diagnostics().reaction_extents.size(), 1u);
    near(continuation.diagnostics().reaction_extents[0], .25, .25);
    near(continuation.diagnostics().external_heat, 300., 300.);

    Fixture native(setup, false);
    native.flow->restore_qbmm_restart(first);
    EXPECT_EQ(native.callbacks(), 0);
    auto different_source = native.controls();
    ++different_source.source_revision;
    EXPECT_THROW((void) Controller(native.flow, different_source), std::exception);
    compare_states(native.flow->state(), attached.flow->state());
    Controller native_continuation(native.flow, native.controls());

    for (int step = 0; step < 2; ++step)
    {
        continuation.advance(dt);
        native_continuation.advance(dt);
        compare_states(native.flow->state(), attached.flow->state());
        compare_coupled_diagnostics(native_continuation.diagnostics(), continuation.diagnostics());
    }
    Fixture reference(setup);
    Controller expected(reference.flow, reference.controls());
    expected.restore_qbmm_restart(next);
    compare_states(attached.flow->state(), reference.flow->state());
    compare_faces(face_values(*attached.flow), face_values(*reference.flow));
    compare_coupled_diagnostics(continuation.diagnostics(), expected.diagnostics());
}

TEST(QbmmCapillaryRestart, ArchiveAndConfiguredBindingsRejectAtomically)
{
    const Scenario spec{.mode = Mode::TvdMc, .gravity = 0.};
    Fixture owner(spec);
    Controller controller(owner.flow, owner.controls());
    controller.advance(dt);
    const auto image = controller.serialize_qbmm_restart();
    const auto previous = owner.flow->state();
    const auto previous_faces = face_values(*owner.flow);
    const auto retained = controller.preview(dt);
    const auto comm = owner.mesh->owned_cell_map()->getComm();

    // Reseal the local and global checksums so these fail on contract validation.
    for (const auto word : {2u, 3u, 4u, 5u, 6u})
    {
        SCOPED_TRACE(word);
        auto changed = image;
        changed.resize(changed.size() - 16);
        if (comm->getRank() == comm->getSize() - 1)
            changed[8 * word] ^= std::byte{1};
        Restart::append_restart_checksums(*comm, changed);
        EXPECT_THROW(controller.restore_qbmm_restart(changed), std::exception);
        compare_states(owner.flow->state(), previous);
        compare_faces(face_values(*owner.flow), previous_faces);
    }

    const auto law = R::surface_tension_law_signature(*owner.options.qbmm_surface_tension_laws[1]);
    const auto pattern = std::as_bytes(std::span(law));
    auto changed_law = image;
    changed_law.resize(changed_law.size() - 16);
    if (comm->getRank() == comm->getSize() - 1)
    {
        const auto entry = std::search(changed_law.begin(), changed_law.end(), pattern.begin(), pattern.end());
        EXPECT_NE(entry, changed_law.end());
        if (entry != changed_law.end())
            *entry ^= std::byte{1};
    }
    Restart::append_restart_checksums(*comm, changed_law);
    EXPECT_THROW(controller.restore_qbmm_restart(changed_law), std::exception);
    compare_states(owner.flow->state(), previous);
    EXPECT_TRUE(controller.qbmm_report(retained).interval);
    controller.commit(retained);
    near(owner.flow->state().time, previous.time + dt, previous.time + dt);

    const auto reject = [&](auto change, std::string_view name)
    {
        SCOPED_TRACE(name);
        auto target_spec = spec;
        change(target_spec);
        Fixture candidate(target_spec);
        Controller target(candidate.flow, candidate.controls());
        const auto initial = candidate.flow->state();
        const auto initial_faces = face_values(*candidate.flow);
        EXPECT_THROW(target.restore_qbmm_restart(image), std::exception);
        compare_states(candidate.flow->state(), initial);
        compare_faces(face_values(*candidate.flow), initial_faces);
    };
    reject([](auto& s) { s.tension *= 1.25; }, "surface tension coefficient");
    reject([](auto& s) { s.minimum_law_temperature += 10.; }, "surface tension validity bounds");
    reject([](auto& s) { s.law_identity = "different capillary law"; }, "surface tension identity");
    reject([](auto& s) { ++s.law_revision; }, "surface tension revision");
    reject([](auto& s) { s.tension = 0.; }, "identically zero declaration");
    reject([](auto& s) { ++s.eos_revision; }, "EOS identity");
    reject([](auto& s) { ++s.viscosity_revision; }, "mixture viscosity identity");
    reject([](auto& s) { s.mode = Mode::Implicit; }, "transport integrator");
    reject([](auto& s) { s.mode = Mode::Linear; }, "slope limiter");
    reject([](auto& s) { s.gravity.reset(); }, "zero gravity versus absent forcing");
    reject([](auto& s) { s.gravity = -.125; }, "acceleration magnitude");
    reject([](auto& s) { s.height = 1.125; }, "geometry");
    if (comm->getSize() > 1)
        reject([](auto& s) { s.partitioned = true; }, "partition");
}

TEST(QbmmCapillaryRestart, NativeAndCapillaryArchiveVersionsAreDistinct)
{
    for (const auto& [mode, version] : std::array{std::pair{Mode::Implicit, 5u}, std::pair{Mode::Kinetic, 7u},
             std::pair{Mode::Linear, 8u}, std::pair{Mode::TvdMc, 9u}})
    {
        SCOPED_TRACE(version);
        Fixture native({.mode = mode, .capillarity = false}), capillary({.mode = mode});
        const auto native_image = native.flow->serialize_qbmm_restart();
        const auto capillary_image = capillary.flow->serialize_qbmm_restart();
        expect_version(native_image, version);
        expect_capillary_header(capillary_image, mode);
        const auto original_native = native.flow->state(), original_capillary = capillary.flow->state();
        EXPECT_THROW(native.flow->restore_qbmm_restart(capillary_image), std::exception);
        EXPECT_THROW(capillary.flow->restore_qbmm_restart(native_image), std::exception);
        compare_states(native.flow->state(), original_native);
        compare_states(capillary.flow->state(), original_capillary);
    }

    Fixture capillary;
    const auto capillary_image = capillary.flow->serialize_qbmm_restart();
    {
        Fixture planar({.capillarity = false});
        Flow::PlanarMotion motion(planar.mesh);
        const auto planar_image = planar.flow->serialize_qbmm_restart(motion);
        expect_version(planar_image, 6);
        const auto original = planar.flow->state();
        EXPECT_THROW(capillary.flow->restore_qbmm_restart(planar_image), std::exception);
        EXPECT_THROW(planar.flow->restore_qbmm_restart(capillary_image, motion), std::exception);
        compare_states(planar.flow->state(), original);
    }
    {
        Testing::QbmmPool::Fixture pool;
        pool.start();
        const auto pool_image = pool.controller->serialize_qbmm_restart();
        expect_version(pool_image, 10);
        const auto original = pool.flow->state();
        EXPECT_THROW(capillary.flow->restore_qbmm_restart(pool_image), std::exception);
        EXPECT_THROW(pool.controller->restore_qbmm_restart(capillary_image), std::exception);
        compare_states(pool.flow->state(), original);
    }
}

TEST(QbmmCapillaryRestart, AbsentCellsAndMilestoneOneRejections)
{
    Fixture f({.partitioned = true, .vacuum_upper = true});
    const auto original = f.flow->state();
    expect_report(f, original, f.flow->qbmm_report());
    const auto bytes = f.flow->serialize_qbmm_restart();
    Fixture resumed(f.setup, false);
    resumed.flow->restore_qbmm_restart(bytes);
    compare_states(resumed.flow->state(), original);
    expect_restored(resumed, resumed.flow->qbmm_report());

    Flow::PlanarMotion motion(f.mesh);
    EXPECT_THROW(f.flow->restore_qbmm_restart(bytes, motion), std::exception);

    const auto model = [&](auto invalid)
    {
        auto options = f.options;
        invalid(options);
        EXPECT_THROW((void) Flow(f.mesh, f.eos, options), std::exception);
    };
    model([](auto& o) { o.qbmm_capillary_energy_basis = R::QbmmCapillaryEnergyBasis::FullInterfacialEnergy; });
    model([](auto& o) { o.qbmm_model.independent_node_temperatures = true; });

    auto extended_eos = f.eos;
    extended_eos.push_back(f.eos[1]);
    auto options = f.options;
    options.qbmm_families.push_back(nullptr);
    options.qbmm_surface_tension_laws.push_back(nullptr);
    options.qbmm_eos_law_identities.push_back(std::nullopt);
    options.phase_roles.push_back({Flow::PhaseRole::DispersedGas, "count-only"});
    EXPECT_THROW((void) Flow(f.mesh, extended_eos, options), std::exception);

    options.phase_roles.back() = {Flow::PhaseRole::BulkGas, "pool"};
    options.qbmm_model.bulk_gas_conversion = true;
    const std::array permitted{material_id};
    const std::array bound{false, true, false};
    options.qbmm_bulk_gas_pool = std::make_shared<const R::QbmmBulkGasPoolBinding>(f.catalog, f.catalog->fingerprint(),
        std::span(options.phase_roles), 2, permitted, R::QbmmPoolConversionDirection::Bidirectional, bound);
    EXPECT_THROW((void) Flow(f.mesh, extended_eos, options), std::exception);

    auto count_only_options = f.options;
    count_only_options.qbmm_model.capillarity = false;
    count_only_options.qbmm_families.clear();
    count_only_options.qbmm_surface_tension_laws.clear();
    Flow count_only(f.mesh, f.eos, count_only_options);
    auto count_only_state = original;
    count_only_state.qbmm_families.clear();
    Flow::QbmmInitialization seed;
    seed.cells.resize(original.cells.size(), {std::nullopt, Flow::QbmmMonodisperse{}});
    for (auto& cell : count_only_state.cells)
    {
        // Carry the same pressure/temperature through an independently filled common-pressure count-only cell.
        cell.qbmm_shape.clear();
        const double old_bubble_mass = cell.phases[1].moles[0] * molar_mass;
        const double gas_u = old_bubble_mass * cv * cell.phases[1].temperature;
        const double gas_volume_at_common_pressure = gas_u * gas_R / (cv * p0);
        const size_t c = &cell - count_only_state.cells.data();
        const double liquid_mass =
            (f.mesh->cell_volume(static_cast<LO>(c)) - gas_volume_at_common_pressure) * liquid_rho;
        cell.phases[0].moles[0] = liquid_mass / molar_mass;
        cell.phases[0].internal_energy = liquid_mass * liquid_cv * t0;
    }
    count_only.initialize(std::move(count_only_state));
    EXPECT_THROW(f.flow->restore_qbmm_checkpoint(count_only, count_only.checkpoint(), seed), std::exception);
    compare_states(f.flow->state(), original);
}
} // namespace
