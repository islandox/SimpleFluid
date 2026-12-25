/** Physical wall momentum and swept-cap traction on native meshes. */
#include "geometry/AnnularSemiStructuredMeshFactory.hh"
#include "geometry/mesh/MultiRegionMesh.hh"
#include "geometry/mesh/OrthogonalCartesian3D.hh"
#include "solvers/LowMachMixtureSolver.hh"
#include "solvers/ReactingMixtureCoupler.hh"
#include "utils/testing_environment.hh"

#include <Teuchos_CommHelpers.hpp>
#include <Teuchos_DefaultComm.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <gtest/gtest.h>
#include <memory>
#include <numbers>

namespace
{
using namespace SimpleFluid;
namespace R = Reacting;
using Flow = R::LowMachMixtureSolver;
using LO = Flow::Pack::local_ordinal_type;
using Vector = Flow::Vector;
using Condition = Flow::WallVelocityCondition;
using Stress = Flow::ViscousStressForm;
testing::Environment* const environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);

constexpr double pressure = 100000., temperature = 300., gas_constant = 8., cv = 20., molar_mass = .024;
constexpr double viscosity = .04;

int ranks()
{
    return Teuchos::DefaultComm<int>::getComm()->getSize();
}

class LowMachViscousWallALE : public testing::Test
{
    void SetUp() override
    {
        if (const auto* expected = std::getenv("SIMPLEFLUID_VISCOUS_WALL_RANKS"))
            ASSERT_EQ(ranks(), std::stoi(expected));
        RecordProperty("mpi_ranks", ranks());
    }
};

std::shared_ptr<Flow::Mesh> grid(ArrReal z, ArrReal x = {0., 1.}, bool periodic_x = false)
{
    Flow::Mesh::DistributionOptions distribution;
    distribution.allow_empty_partitions = true;
    distribution.orthogonal_partitions = std::array<size_t, 3>{1, 1, static_cast<size_t>(ranks())};
    return std::make_shared<Flow::Mesh>(
        std::make_shared<Flow::Mesh::Cartesian>(
            Vec3D<ArrReal>{std::move(x), ArrReal{0., 1.}, std::move(z)}, Vec3D<bool>{periodic_x, false, false}),
        distribution);
}

double reduce(const Flow::Mesh& mesh, double local, Teuchos::EReductionType operation = Teuchos::REDUCE_SUM)
{
    double global = 0.;
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), operation, 1, &local, &global);
    return global;
}

Flow::Options physical(bool periodic_x = false)
{
    Flow::Options options;
    options.minimum_pressure = 20000.;
    options.maximum_pressure = 1000000.;
    options.linear.preconditioner = LinearPreconditioner::None;
    options.linear.tolerance = 1e-13;
    options.wall_momentum.policy = Flow::WallMomentumPolicy::PhysicalViscousWalls;
    for (const auto* name : {"ymin", "ymax", "zmin", "zmax"})
        options.wall_momentum.patches[name] = {};
    if (!periodic_x)
        for (const auto* name : {"xmin", "xmax"})
            options.wall_momentum.patches[name] = {};
    return options;
}

Flow::Options piston_options()
{
    auto options = physical();
    options.wall_momentum.patches["zmax"].condition = Condition::MovingCapNoSlip;
    return options;
}

struct Gas
{
    std::shared_ptr<const R::SpeciesCatalog> catalog;
    std::shared_ptr<const R::MixtureThermodynamics> eos;
    std::optional<R::ThermalLawIdentity> identity;

    Gas(bool variable = false, bool qbmm = false, double mu = viscosity)
        : catalog(std::make_shared<const R::SpeciesCatalog>(std::vector<R::SpeciesDefinition>{
              {1, "a", molar_mass, {{"A", 1}}, {qbmm ? R::SpeciesPhase::Dispersed : R::SpeciesPhase::Resolved}},
              {2, "b", molar_mass, {{"B", 1}}, {R::SpeciesPhase::Resolved}}})),
          eos(R::make_ideal_gas_mixture(catalog,
              {{cv, temperature, cv * temperature}, {cv, temperature, cv * temperature}}, {2., 600., 1., 2000000.},
              R::EnergyConvention::SensibleEnergy, gas_constant,
              [variable, mu](double, double, std::span<const double> x)
              { return std::pair{variable ? mu * (.25 + x[1]) : mu, 0.}; })),
          identity(R::ThermalLawIdentity{"wall-test ideal gas transport", 1, catalog->fingerprint()})
    {
    }

    void bind_qbmm(Flow::Options& options) const
    {
        options.phase_roles = {{Flow::PhaseRole::DispersedGas, "piston gas"}};
        options.qbmm_families = {std::make_shared<const R::QbmmPopulationSchema>(catalog, catalog->fingerprint(),
            "piston gas", options.phase_roles[0], .001, std::vector<R::QbmmMassFraction>{{1, 1.}, {2, 0.}})};
        options.qbmm_eos_law_identities = {identity};
    }

    Flow::State state(const Flow::Mesh& mesh, const Flow::Options& options, double perturb = 0.,
        const std::function<Vector(Vector)>& velocity = {}, bool variable = false) const
    {
        Flow::State state;
        state.thermodynamic_pressure = pressure;
        if (!options.qbmm_families.empty())
            state.qbmm_families = {Flow::qbmm_family_stamp(*options.qbmm_families.front())};
        for (size_t c = 0; c < mesh.num_owned_cells(); ++c)
        {
            const auto cell = static_cast<LO>(c);
            const auto point = mesh.cell_centroid(cell);
            const double p = state.thermodynamic_pressure + (point.z < .5 ? perturb : -perturb);
            const double t = temperature;
            const double moles = p * mesh.cell_volume(cell) / (gas_constant * t);
            const double label = variable ? point.x : 0.;
            auto& row = state.cells.emplace_back();
            row.mechanical_pressure = p - state.thermodynamic_pressure;
            row.phases = {{eos, {moles * (1. - label), moles * label}, p, moles * cv * t, t}};
            if (velocity)
                row.velocity = velocity(point);
            if (!state.qbmm_families.empty())
            {
                const double weight = moles * molar_mass / .005;
                row.phase_numbers = {3. * weight};
                row.qbmm_shape = {R::QbmmShapeState{11. * weight, 29. * weight}};
            }
        }
        return state;
    }
};

Vector momentum(const Flow::Mesh& mesh, const Flow::State& state)
{
    Vector local{};
    for (const auto& cell : state.cells)
        local = local + cell.velocity * ((cell.phases[0].moles[0] + cell.phases[0].moles[1]) * molar_mass);
    return {reduce(mesh, local.x), reduce(mesh, local.y), reduce(mesh, local.z)};
}

void check_momentum(const Flow::Mesh& mesh, const Flow::State& before, const Flow::Trial& trial, double tolerance)
{
    const auto& d = trial.diagnostics();
    const auto residual = momentum(mesh, trial.state()) - momentum(mesh, before) - d.external_impulse -
                          d.pressure_impulse - d.wall_viscous_impulse;
    EXPECT_LT(residual.norm(), tolerance);
    EXPECT_LT(d.momentum_error.norm(), tolerance);
    EXPECT_NEAR(residual.norm(), d.momentum_error.norm(), tolerance);
}

void check_equal(const Flow::State& actual, const Flow::State& expected)
{
    EXPECT_EQ(actual.time, expected.time);
    EXPECT_EQ(actual.revision, expected.revision);
    EXPECT_EQ(actual.thermodynamic_pressure, expected.thermodynamic_pressure);
    ASSERT_EQ(actual.cells.size(), expected.cells.size());
    for (size_t c = 0; c < actual.cells.size(); ++c)
    {
        const auto& a = actual.cells[c];
        const auto& b = expected.cells[c];
        EXPECT_EQ(a.velocity, b.velocity);
        EXPECT_EQ(a.mechanical_pressure, b.mechanical_pressure);
        EXPECT_EQ(a.phases[0].moles, b.phases[0].moles);
        EXPECT_EQ(a.phases[0].temperature, b.phases[0].temperature);
        EXPECT_EQ(a.phases[0].absolute_pressure, b.phases[0].absolute_pressure);
        EXPECT_EQ(a.phases[0].internal_energy, b.phases[0].internal_energy);
        EXPECT_EQ(a.phase_numbers, b.phase_numbers);
        ASSERT_EQ(a.qbmm_shape.size(), b.qbmm_shape.size());
        for (size_t phase = 0; phase < a.qbmm_shape.size(); ++phase)
        {
            ASSERT_EQ(a.qbmm_shape[phase].has_value(), b.qbmm_shape[phase].has_value());
            if (a.qbmm_shape[phase])
            {
                EXPECT_EQ(a.qbmm_shape[phase]->H2, b.qbmm_shape[phase]->H2);
                EXPECT_EQ(a.qbmm_shape[phase]->H3, b.qbmm_shape[phase]->H3);
            }
        }
    }
}

TEST_F(LowMachViscousWallALE, Couette)
{
    constexpr double speed = .2, dt = .02;
    const auto mesh = grid({0., .125, .5, .75, 1.}, {0., .5, 1.}, true);
    if (ranks() == 2)
    {
        EXPECT_EQ(mesh->num_owned_cells(), 4u);
        for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
            EXPECT_EQ(
                mesh->cell_centroid(static_cast<LO>(c)).z < .5, mesh->owned_cell_map()->getComm()->getRank() == 0);
    }
    auto options = physical(true);
    for (const auto* name : {"ymin", "ymax"})
        options.wall_momentum.patches[name].condition = Condition::Slip;
    options.wall_momentum.patches["zmax"] = {Condition::PrescribedTangentialWall, {speed, 0., 0.}};
    const Gas gas;
    Flow flow(mesh, {gas.eos}, options);
    flow.initialize(gas.state(*mesh, options, 0., [&](Vector x) { return Vector{speed * x.z, 0., 0.}; }));
    auto before = flow.state();
    auto steady = flow.preview(dt);
    EXPECT_LT(steady.diagnostics().wall_viscous_impulse.norm(), 2e-14);
    EXPECT_NEAR(steady.diagnostics().moving_wall_viscous_work_J, dt * viscosity * speed * speed, 2e-15);
    for (size_t c = 0; c < before.cells.size(); ++c)
        EXPECT_LT((steady.state().cells[c].velocity - before.cells[c].velocity).norm(), 1e-13);

    flow.initialize(gas.state(*mesh, options));
    before = flow.state();
    const auto transient = flow.preview(dt);
    check_momentum(*mesh, before, transient, 2e-13);
    EXPECT_GT(transient.diagnostics().correctors, 1);
    EXPECT_GT(transient.diagnostics().wall_viscous_impulse.x, 0.);
    double lid_work = 0.;
    for (size_t c = 0; c < before.cells.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        const double z = mesh->cell_centroid(cell).z;
        const auto u = transient.state().cells[c].velocity;
        EXPECT_GT(u.x, 0.);
        EXPECT_LT(u.x, speed * z);
        EXPECT_NEAR(u.z, 0., 1e-14);
        if (z > .75)
            lid_work += dt * viscosity * (speed - u.x) * speed * .5 / (1. - z);
    }
    EXPECT_NEAR(transient.diagnostics().moving_wall_viscous_work_J, reduce(*mesh, lid_work), 2e-15);
}

TEST_F(LowMachViscousWallALE, RigidRotation)
{
    constexpr double omega = .25, dt = .05;
    const auto mesh = grid({0., 1.});
    auto options = physical();
    // One cell in the rotation plane. Its center is the rotation center and all four wall
    // face centroids have exactly tangential solid-body velocity. The y faces have zero shear.
    options.wall_momentum.patches["xmin"] = {Condition::PrescribedTangentialWall, {0., 0., omega / 2}};
    options.wall_momentum.patches["xmax"] = {Condition::PrescribedTangentialWall, {0., 0., -omega / 2}};
    options.wall_momentum.patches["zmin"] = {Condition::PrescribedTangentialWall, {-omega / 2, 0., 0.}};
    options.wall_momentum.patches["zmax"] = {Condition::PrescribedTangentialWall, {omega / 2, 0., 0.}};
    for (const auto* name : {"ymin", "ymax"})
        options.wall_momentum.patches[name].condition = Condition::Slip;
    const Gas gas;
    for (auto stress : {Stress::FullNewtonianDeviatoric, Stress::LaplacianOnly})
    {
        options.wall_momentum.stress = stress;
        Flow flow(mesh, {gas.eos}, options);
        flow.initialize(gas.state(
            *mesh, options, 0., [&](Vector x) { return Vector{omega * (x.z - .5), 0., -omega * (x.x - .5)}; }));
        const auto trial = flow.preview(dt);
        for (const auto& cell : trial.state().cells)
            EXPECT_EQ(cell.velocity, Vector{});
        EXPECT_LT(trial.diagnostics().wall_viscous_impulse.norm(), 1e-15);
        // Symmetry cancels the resultant in both models. The four face powers expose any residual stress.
        const double work = stress == Stress::LaplacianOnly ? 2. * dt * viscosity * omega * omega : 0.;
        EXPECT_NEAR(trial.diagnostics().moving_wall_viscous_work_J, work, 2e-16);
    }
}

TEST_F(LowMachViscousWallALE, VariableViscosityCrossShear)
{
    constexpr double dt = .01;
    const auto mesh = grid({0., .25, .5, .75, 1.}, {0., .25, .5, .75, 1.}, true);
    auto options = physical(true);
    for (const auto* name : {"ymin", "ymax"})
        options.wall_momentum.patches[name].condition = Condition::Slip;
    const Gas gas(true);
    const auto initial =
        gas.state(*mesh, options, 0., [](Vector x) { return Vector{.25 * x.z * (1. - x.z), 0., 0.}; }, true);
    Flow full(mesh, {gas.eos}, options);
    full.initialize(initial);
    const auto cross = full.preview(dt);
    check_momentum(*mesh, full.state(), cross, 3e-13);
    options.wall_momentum.stress = Stress::LaplacianOnly;
    Flow laplacian(mesh, {gas.eos}, options);
    laplacian.initialize(initial);
    const auto componentwise = laplacian.preview(dt);
    check_momentum(*mesh, laplacian.state(), componentwise, 3e-13);
    double difference = 0.;
    for (size_t c = 0; c < initial.cells.size(); ++c)
        difference = std::max(
            difference, std::abs(cross.state().cells[c].velocity.z - componentwise.state().cells[c].velocity.z));
    EXPECT_GT(reduce(*mesh, difference, Teuchos::REDUCE_MAX), 1e-6);
    EXPECT_GT(cross.diagnostics().correctors, 1);
}

TEST_F(LowMachViscousWallALE, HydrostaticRest)
{
    constexpr double dt = .02, perturb = .125, gravity = -.25, density = 2., p0 = 64., t0 = 8.;
    const auto mesh = grid({0., .5, 1.});
    auto options = physical();
    options.minimum_pressure = 32.;
    options.maximum_pressure = 128.;
    auto catalog = std::make_shared<const R::SpeciesCatalog>(
        std::vector<R::SpeciesDefinition>{{1, "column liquid", 1., {{"L", 1}}, {R::SpeciesPhase::Liquid}}});
    auto liquid = R::make_linear_compressible_mixture_liquid(catalog, {2., 16., 16., 128.},
        [=](auto) { return R::LinearCompressibleMixtureLiquid{t0, p0, density, 4., 0., 0., 32., viscosity, 0.}; });
    options.phase_roles = {{Flow::PhaseRole::BulkLiquid, "column liquid"}};
    auto flow = std::make_shared<Flow>(mesh, std::vector{liquid}, options);
    Flow::State initial;
    initial.thermodynamic_pressure = p0;
    for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        auto& row = initial.cells.emplace_back();
        row.mechanical_pressure = mesh->cell_centroid(cell).z < .5 ? perturb : -perturb;
        const double mass = density * mesh->cell_volume(cell);
        row.phases = {{liquid, {mass}, p0 + row.mechanical_pressure, 32. * mass, t0}};
    }
    flow->initialize(initial);
    const auto before = flow->state();
    R::ReactingMixtureOptions controls;
    controls.mechanism = std::make_shared<const R::ReactionMechanism>(
        catalog, std::vector<R::ReactionDefinition>{}, liquid->energy_convention());
    controls.phases = {{R::SpeciesPhase::Liquid, {}, {}}};
    controls.source_identity = "closed hydrostatic column";
    controls.source = [](const auto&, double) { return R::ReactionSourceInput{}; };
    controls.body_acceleration = Vector{0., 0., gravity};
    R::ReactingMixtureCoupler coupler(flow, std::move(controls));
    const auto trial = coupler.preview(dt);
    const auto& diagnostics = trial.diagnostics().flow;
    EXPECT_EQ(diagnostics.wall_viscous_impulse, Vector{});
    EXPECT_EQ(diagnostics.moving_wall_viscous_work_J, 0.);
    EXPECT_EQ(diagnostics.mass_error, 0.);
    EXPECT_EQ(diagnostics.internal_energy_error, 0.);
    EXPECT_DOUBLE_EQ(diagnostics.pressure_impulse.z, -density * gravity * dt);
    check_equal(trial.state(),
        [&]
        {
            auto expected = before;
            expected.time += dt;
            ++expected.revision;
            return expected;
        }());
    coupler.commit(trial);
    for (const auto face : flow->volume_flux().owned_face_ids())
        EXPECT_EQ(flow->volume_flux().owned_value(face), 0.);
}

TEST_F(LowMachViscousWallALE, OrthogonalCompositeLaplacianNeedsNoDeferredCorrector)
{
    using Composite = Flow::Mesh::MultiRegion;
    auto geometry = std::make_shared<Composite>(
        std::vector<Composite::Region>{Meshes::cartesian_region("box", {{{0., 1.}, {0., 1.}, {0., 1.}}})},
        std::vector<Composite::Interface>{}, Meshes::InterfaceTolerance{},
        Composite::BoundaryNamePolicy::MergeMatchingNames);
    auto mesh = std::make_shared<Flow::Mesh>(geometry, Flow::Mesh::DistributionOptions{.allow_empty_partitions = true});
    auto options = physical();
    constexpr double speed = .2, dt = .02;
    options.wall_momentum.patches["zmax"] = {Condition::PrescribedTangentialWall, {speed, 0., 0.}};
    options.wall_momentum.stress = Stress::LaplacianOnly;
    options.maximum_correctors = 1;
    const Gas gas;
    Flow flow(mesh, {gas.eos}, options);
    flow.initialize(gas.state(*mesh, options));
    const auto trial = flow.preview(dt);
    const double mass = pressure * molar_mass / (gas_constant * temperature);
    // Six unit-area Dirichlet walls at distance 1/2, with only the top moving.
    const double u = 2. * viscosity * speed / (mass / dt + 12. * viscosity);
    for (const auto& cell : trial.state().cells)
        EXPECT_NEAR(cell.velocity.x, u, 1.e-12 * u);
    EXPECT_EQ(trial.diagnostics().correctors, 1);
    EXPECT_NEAR(trial.diagnostics().wall_viscous_impulse.x, mass * u, 1.e-12 * mass * u);
    EXPECT_EQ(reduce(*mesh, mesh->num_owned_cells() == 0), ranks() - 1);
}

void check_skew_viscous_work(double stretch)
{
    using Prism = Flow::Mesh::SemiStructured;
    using Composite = Flow::Mesh::MultiRegion;
    std::array<Vector, 4> corners{{{-.625, 0., 0.}, {-.375, -.5, 0.}, {.625, 0., 0.}, {.375, .5, 0.}}};
    for (auto& corner : corners)
        corner.x *= stretch;
    const auto prism = [&](size_t first, size_t middle, size_t last, const Arr<Prism::BoundaryEdge>& boundary_edges)
    {
        return std::make_shared<Prism>(Arr<Vector>{corners[first], corners[middle], corners[last]},
            Arr<Arr<unsigned>>{{0, 1, 2}}, ArrReal{0., 1.}, boundary_edges);
    };
    const auto first = prism(0, 1, 2, {{0, 1, "wall0"}, {1, 2, "wall1"}, {2, 0, "diagonal"}});
    const auto second = prism(2, 3, 0, {{0, 1, "wall2"}, {1, 2, "wall3"}, {2, 0, "diagonal"}});
    const auto diagonal = [](const Prism& region) -> std::pair<int, uint64_t>
    {
        for (size_t f = 0; f < region.num_faces(); ++f)
        {
            const int batch = region.boundary_id(region.face_id(f));
            if (region.boundary_batch_name(batch) == "diagonal")
                return {batch, f};
        }
        throw std::logic_error("Rotated prism fixture has no diagonal wall.");
    };
    const auto [first_batch, first_face] = diagonal(*first);
    const auto [second_batch, second_face] = diagonal(*second);
    auto geometry = std::make_shared<Composite>(
        std::vector<Composite::Region>{Meshes::native_region("first", first), Meshes::native_region("second", second)},
        std::vector<Composite::Interface>{
            Meshes::ExplicitConformingInterface{0, 1, first_batch, second_batch, {{first_face, second_face}}}},
        Meshes::InterfaceTolerance{}, Composite::BoundaryNamePolicy::MergeMatchingNames);
    auto mesh = std::make_shared<Flow::Mesh>(geometry, Flow::Mesh::DistributionOptions{.allow_empty_partitions = true});

    double skew_interior = 0., partition_faces = 0., skew_walls = 0.;
    for (size_t f = 0; f < mesh->num_owned_faces(); ++f)
    {
        const LO face = static_cast<LO>(f);
        const LO owner = mesh->owner_cell(face);
        const bool exterior = mesh->is_geometry_exterior_face(face);
        const auto displacement =
            exterior ? mesh->face_centroid(face) - mesh->cell_centroid(owner) : mesh->cell_center_vector(face, owner);
        const auto normal = mesh->face_normal_outward(face, owner);
        const bool skew = (displacement - normal * normal.dot(displacement)).norm() > .01;
        if (exterior)
            skew_walls += skew;
        else
        {
            skew_interior += skew;
            partition_faces += !mesh->is_owned_cell(mesh->neighbor_cell(face));
        }
    }
    EXPECT_EQ(reduce(*mesh, skew_interior), 1.);
    EXPECT_GT(reduce(*mesh, skew_walls), 0.);
    EXPECT_EQ(reduce(*mesh, partition_faces), ranks() > 1 ? 1. : 0.);
    EXPECT_EQ(reduce(*mesh, mesh->num_owned_cells() == 0), std::max(0, ranks() - 2));

    constexpr double omega = .5, dt = .125;
    const double a = omega * stretch, b = omega / stretch, volume = .625 * stretch;
    const auto profile = [=](Vector x) -> Vector { return {-a * x.y, b * x.x, 0.}; };
    auto options = physical();
    options.wall_momentum.patches.clear();
    for (size_t i = 0; i < corners.size(); ++i)
        options.wall_momentum.patches["wall" + std::to_string(i)] = {
            Condition::PrescribedTangentialWall, profile((corners[i] + corners[(i + 1) % corners.size()]) * .5)};
    for (const auto* cap : {"zmin", "zmax"})
        options.wall_momentum.patches[cap] = {Condition::Slip, {}};
    const Gas gas;
    const auto initial = gas.state(*mesh, options, 0., profile);

    // The ellipse is an affine stretch of a circle. The linear velocity
    // is tangent at each chord midpoint and zero at the internal midpoint.
    // Both stress tensors are constant, so their resultant vanishes. Their
    // powers are the volume integrals of stress contracted with grad(u).
    const double laplacian_work = viscosity * (a * a + b * b) * volume * dt;
    const double newtonian_work = viscosity * (b - a) * (b - a) * volume * dt;
    for (const auto stress : {Stress::FullNewtonianDeviatoric, Stress::LaplacianOnly})
    {
        SCOPED_TRACE(static_cast<int>(stress));
        options.wall_momentum.stress = stress;
        Flow flow(mesh, {gas.eos}, options);
        flow.initialize(initial);
        const auto before = flow.state();
        const auto trial = flow.preview(dt);
        for (size_t c = 0; c < before.cells.size(); ++c)
            EXPECT_LT((trial.state().cells[c].velocity - before.cells[c].velocity).norm(), 1e-11 * omega);
        const double expected_work = stress == Stress::LaplacianOnly ? laplacian_work : newtonian_work;
        EXPECT_NEAR(trial.diagnostics().moving_wall_viscous_work_J, expected_work, 1e-10 * laplacian_work);
        EXPECT_LT(trial.diagnostics().wall_viscous_impulse.norm(), 1e-10 * laplacian_work / omega);
        check_momentum(*mesh, before, trial, 1e-10 * laplacian_work / omega);
    }
}

TEST_F(LowMachViscousWallALE, CompositeSkewRotationClosesViscousStressAndWallWork)
{
    check_skew_viscous_work(1.);
}

TEST_F(LowMachViscousWallALE, CompositeSkewShearRecoversNonzeroNewtonianWallWork)
{
    check_skew_viscous_work(2.);
}

TEST_F(LowMachViscousWallALE, ExpandingAndCompressingCap)
{
    constexpr double dt = .05;
    const Gas gas;
    for (const double height : {.999, 1.001})
        for (const double perturb : {-.025, .025})
        {
            SCOPED_TRACE(testing::Message() << height << " " << perturb);
            const auto mesh = grid({0., .5, 1.});
            EXPECT_EQ(reduce(*mesh, mesh->num_owned_cells() == 0), std::max(0, ranks() - 2));
            const auto options = piston_options();
            Flow flow(mesh, {gas.eos}, options);
            flow.initialize(gas.state(*mesh, options, perturb));
            Flow::PlanarMotion motion(mesh, {.deformation_start_elevation = .25});
            const auto before = flow.state();
            const auto trial = flow.preview_ale(dt, motion, height);
            check_momentum(*mesh, before, trial, 5e-12);
            const auto& d = trial.diagnostics();
            EXPECT_NEAR(d.mass_error, 0., 2e-14);
            EXPECT_NEAR(d.internal_energy_error, 0., 2e-7);
            EXPECT_GT(std::abs(d.wall_viscous_impulse.z), 1e-6);
            EXPECT_GT(d.moving_wall_viscous_work_J, 0.);
            EXPECT_LT(d.pressure_work * (height - 1.), 0.);
            flow.commit_ale(trial, motion);
            for (const auto face : flow.volume_flux().owned_face_ids())
                if (mesh->is_geometry_exterior_face(face))
                {
                    const auto name = mesh->boundary_batch_name(mesh->boundary_id(face));
                    EXPECT_EQ(flow.volume_flux().owned_value(face), motion.face_mesh_fluxes()[face]);
                    if (name != "zmax")
                        EXPECT_EQ(motion.face_mesh_fluxes()[face], 0.);
                }
        }

    for (const double height : {.999, 1.001})
    {
        // One CV admits an independent predictor: only its cap moves. Each of the four
        // stationary side faces damps axial motion despite tangential sliding of mesh nodes.
        const auto mesh = grid({0., 1.});
        const auto options = piston_options();
        Flow flow(mesh, {gas.eos}, options);
        flow.initialize(gas.state(*mesh, options));
        Flow::PlanarMotion motion(mesh);
        const auto trial = flow.preview_ale(dt, motion, height);
        const double wall = (height - 1.) / dt;
        const double mass = pressure * molar_mass / (gas_constant * temperature);
        const double cap_coefficient = (4. / 3.) * viscosity * 2. / height;
        const double side_coefficient = 8. * viscosity * height;
        const double velocity = cap_coefficient * wall / (mass / dt + 2. * cap_coefficient + side_coefficient);
        for (const auto& cell : trial.state().cells)
        {
            EXPECT_NEAR(cell.velocity.z, velocity, 4e-13);
            EXPECT_EQ(cell.velocity.x, 0.);
            EXPECT_EQ(cell.velocity.y, 0.);
        }
        EXPECT_NEAR(
            trial.diagnostics().moving_wall_viscous_work_J, dt * cap_coefficient * (wall - velocity) * wall, 4e-15);
        EXPECT_NEAR(trial.diagnostics().wall_viscous_impulse.z, mass * velocity, 4e-14);
        const double p = pressure / (height + gas_constant / cv * (height - 1.));
        EXPECT_NEAR(trial.diagnostics().pressure_work, -p * (height - 1.), 1e-7);
    }
}

void check_moving_annular_cap(const AnnularSemiStructuredMeshFactory::Options& geometry)
{
    using Factory = AnnularSemiStructuredMeshFactory;
    constexpr double dt = 2e-4, displacement = 1e-6, lid_speed = .03, annular_mu = .004;
    const Gas gas(false, false, annular_mu);
    for (const double sign : {-1., 1.})
    {
        SCOPED_TRACE(sign);
        const auto annulus = Factory(geometry).build();
        EXPECT_GT(annulus.counts.corner_cells, 0u);
        EXPECT_GT(annulus.counts.prism_cells, 0u);
        const auto mesh =
            std::make_shared<Flow::Mesh>(annulus.mesh, Flow::Mesh::DistributionOptions{.allow_empty_partitions = true});
        auto options = physical();
        options.wall_momentum.patches = {{"rmin", {}}, {"rmax", {}}, {"zmin", {}},
            {"zmax", {Condition::MovingCapNoSlip, {sign * lid_speed, 0., 0.}}}};
        const auto epoch = mesh->geometry_epoch();
        bool fail = false, observed_staged = false;
        options.mixture_dynamic_viscosity = [&](auto, auto)
        {
            if (fail && mesh->geometry_epoch() != epoch)
            {
                observed_staged = true;
                if (mesh->owned_cell_map()->getComm()->getRank() == 0)
                    throw std::runtime_error("Viscosity fault on staged annular geometry.");
            }
            return annular_mu;
        };
        Flow flow(mesh, {gas.eos}, options);
        flow.initialize(gas.state(*mesh, options));
        Flow::PlanarMotion motion(mesh);
        const auto before = flow.state();
        const double height = geometry.top + sign * displacement;
        const auto reference = flow.preview_ale(dt, motion, height);
        const auto& diagnostics = reference.diagnostics();
        EXPECT_GT(sign * diagnostics.wall_viscous_impulse.x, 0.);
        EXPECT_GT(diagnostics.moving_wall_viscous_work_J, 0.);
        EXPECT_LT(sign * diagnostics.pressure_work, 0.);
        EXPECT_NEAR(diagnostics.mass_error, 0., 1e-13 * annulus.cross_section_area);
        EXPECT_NEAR(diagnostics.internal_energy_error, 0., 1e-9);
        check_momentum(*mesh, before, reference, 2e-10 * pressure * annulus.cross_section_area * dt);
        EXPECT_EQ(mesh->geometry_epoch(), epoch);
        EXPECT_EQ(motion.snapshot().surface_elevation(), geometry.top);

        fail = true;
        EXPECT_THROW((void) flow.preview_ale(dt, motion, height), std::exception);
        EXPECT_GT(reduce(*mesh, observed_staged), 0.);
        EXPECT_EQ(mesh->geometry_epoch(), epoch);
        EXPECT_FALSE(motion.has_active_trial());
        EXPECT_EQ(motion.snapshot().surface_elevation(), geometry.top);
        check_equal(flow.state(), before);
        for (const auto face : flow.volume_flux().owned_face_ids())
            EXPECT_EQ(flow.volume_flux().owned_value(face), 0.);

        fail = false;
        const auto retry = flow.preview_ale(dt, motion, height);
        check_equal(retry.state(), reference.state());
        EXPECT_TRUE(std::ranges::equal(retry.owned_volume_flux(), reference.owned_volume_flux()));
        EXPECT_EQ(retry.diagnostics().wall_viscous_impulse, diagnostics.wall_viscous_impulse);
        EXPECT_EQ(retry.diagnostics().moving_wall_viscous_work_J, diagnostics.moving_wall_viscous_work_J);
        flow.commit_ale(retry, motion);
        double swept_cap_volume = 0.;
        for (const auto face : flow.volume_flux().owned_face_ids())
            if (mesh->is_geometry_exterior_face(face))
            {
                const double swept = motion.face_mesh_fluxes()[face];
                EXPECT_EQ(flow.volume_flux().owned_value(face), swept);
                if (mesh->boundary_batch_name(mesh->boundary_id(face)) == "zmax")
                    swept_cap_volume += dt * swept;
                else
                    EXPECT_EQ(swept, 0.);
            }
        const double expected_sweep = annulus.cross_section_area * (height - geometry.top);
        EXPECT_NEAR(reduce(*mesh, swept_cap_volume), expected_sweep, 1e-10 * std::abs(expected_sweep));
    }
}

TEST_F(LowMachViscousWallALE, WidePolygonRetainsAllCarrierAndMomentumNeighbors)
{
    using Composite = Flow::Mesh::MultiRegion;
    using Layer = Flow::Mesh::SemiStructured;
    constexpr unsigned sides = 32;
    Arr<Vector> points;
    Arr<Arr<unsigned>> cells(1);
    Arr<Layer::BoundaryEdge> walls;
    for (const double radius : {1., 2.})
        for (unsigned i = 0; i < sides; ++i)
        {
            const double angle = 2. * std::numbers::pi * i / sides;
            points.push_back({radius * std::cos(angle), radius * std::sin(angle), 0.});
        }
    for (unsigned i = 0; i < sides; ++i)
    {
        const auto j = (i + 1) % sides;
        cells.front().push_back(i);
        cells.push_back({i, i + sides, j + sides, j});
        walls.push_back({i + sides, j + sides, "wall"});
    }
    const auto slab = std::make_shared<Layer>(points, cells, ArrReal{0., 1.}, walls);
    const auto composite = std::make_shared<Composite>(
        std::vector<Composite::Region>{Meshes::native_region("disk", slab)}, std::vector<Composite::Interface>{},
        Meshes::InterfaceTolerance{}, Composite::BoundaryNamePolicy::MergeMatchingNames);
    auto mesh = std::make_shared<Flow::Mesh>(composite, Flow::Mesh::DistributionOptions{.allow_empty_partitions = true});
    constexpr double dt = 1. / 1024., height = 1.00001;
    const Gas gas(false, false, .004);
    auto options = physical();
    options.wall_momentum.patches = {{"wall", {}}, {"zmin", {}}, {"zmax", {Condition::MovingCapNoSlip, {}}}};
    Flow flow(mesh, {gas.eos}, options);
    flow.initialize(gas.state(*mesh, options));
    Flow::PlanarMotion motion(mesh);
    const auto trial = flow.preview_ale(dt, motion, height);
    const auto& ledger = trial.diagnostics();
    const double area = 2. * sides * std::sin(2. * std::numbers::pi / sides);
    const double p1 = pressure / (height + gas_constant / cv * (height - 1.));
    const double volume_change = area * (height - 1.);
    double sweep = 0.;
    for (const auto face : flow.volume_flux().owned_face_ids())
        if (mesh->is_geometry_exterior_face(face))
        {
            const double rate = trial.owned_phase_transport()[face].mesh_volume_flux;
            EXPECT_EQ(trial.owned_volume_flux()[face], rate);
            sweep += rate;
        }
    EXPECT_NEAR(dt * reduce(*mesh, sweep), volume_change, 2.e-12 * volume_change);
    EXPECT_NEAR(ledger.pressure_work, -p1 * volume_change, 5.e-8 * p1 * volume_change);
    EXPECT_LE(ledger.maximum_occupancy_error, options.volume_relative_tolerance);
    EXPECT_LE(ledger.maximum_continuity_residual, options.continuity_tolerance);
    EXPECT_GT(ledger.moving_wall_viscous_work_J, 0.);
    flow.commit_ale(trial, motion);
    EXPECT_EQ(composite->axial_edges().back(), height);
}

TEST_F(LowMachViscousWallALE, CompactMiteredCapRetainsSignedWallPowerAndRollsBack)
{
    check_moving_annular_cap({.inner_radius = .04,
        .outer_radius = .25,
        .bottom = 0.,
        .top = .5,
        .xy_spacing = .14,
        .z_spacing = .2,
        .wall_layers = 2,
        .first_layer_height = .025,
        .growth_ratio = 1.25});
}

TEST_F(LowMachViscousWallALE, MovingAnnularCapRetainsSignedWallPowerAndRollsBack)
{
    check_moving_annular_cap({.inner_radius = .04,
        .outer_radius = .09,
        .bottom = .2,
        .top = .25,
        .xy_spacing = .01,
        .z_spacing = .01,
        .wall_layers = 3,
        .first_layer_height = .002,
        .growth_ratio = 1.5});
}

TEST_F(LowMachViscousWallALE, LateViscosityFailureRollsBack)
{
    constexpr double dt = .05, first_target = 1.001, retry_target = .9997;
    const auto mesh = grid({0., .5, 1.});
    auto options = piston_options();
    const Gas gas;
    bool fail = false, observed_staged = false;
    auto epoch = mesh->geometry_epoch();
    options.mixture_dynamic_viscosity = [&](auto, auto)
    {
        if (mesh->geometry_epoch() != epoch)
        {
            observed_staged = true;
            if (fail && mesh->owned_cell_map()->getComm()->getRank() == 0)
                throw std::runtime_error("viscosity fault after mesh motion");
        }
        return viscosity;
    };
    Flow flow(mesh, {gas.eos}, options);
    flow.initialize(gas.state(*mesh, options));
    Flow::PlanarMotion motion(mesh);
    flow.commit_ale(flow.preview_ale(dt, motion, first_target), motion);
    epoch = mesh->geometry_epoch();
    fail = true;
    const auto before = flow.state();
    EXPECT_GT(momentum(*mesh, before).norm(), 0.);
    std::vector<double> flux;
    for (const auto face : flow.volume_flux().owned_face_ids())
        flux.push_back(flow.volume_flux().owned_value(face));
    const auto swept = motion.face_mesh_fluxes();
    const std::vector<double> before_swept(swept.begin(), swept.end());
    // The second failed preview reaches the same trial epoch with
    // different metrics from the successful retry.
    for (double target : {retry_target, 1.0004})
    {
        SCOPED_TRACE(target);
        observed_staged = false;
        EXPECT_THROW((void) flow.preview_ale(dt, motion, target), std::exception);
        EXPECT_GT(reduce(*mesh, observed_staged), 0.);
        EXPECT_EQ(mesh->geometry_epoch(), epoch);
        EXPECT_FALSE(motion.has_active_trial());
        EXPECT_EQ(motion.snapshot().surface_elevation(), first_target);
        EXPECT_TRUE(std::ranges::equal(motion.face_mesh_fluxes(), before_swept));
        check_equal(flow.state(), before);
        for (const auto face : flow.volume_flux().owned_face_ids())
            EXPECT_EQ(flow.volume_flux().owned_value(face), flux[flow.volume_flux().owned_row(face)]);
        for (size_t c = 0; c < before.cells.size(); ++c)
            EXPECT_EQ(flow.velocity().owned_value(static_cast<LO>(c)), before.cells[c].velocity);
    }

    fail = false;
    const auto retry = flow.preview_ale(dt, motion, retry_target);
    const auto control_mesh = grid({0., .5, 1.});
    const auto control_options = piston_options();
    Flow control(control_mesh, {gas.eos}, control_options);
    control.initialize(gas.state(*control_mesh, control_options));
    Flow::PlanarMotion control_motion(control_mesh);
    control.commit_ale(control.preview_ale(dt, control_motion, first_target), control_motion);
    const auto reference = control.preview_ale(dt, control_motion, retry_target);
    check_equal(retry.state(), reference.state());
    EXPECT_TRUE(std::ranges::equal(retry.owned_volume_flux(), reference.owned_volume_flux()));
    EXPECT_EQ(retry.diagnostics().wall_viscous_impulse, reference.diagnostics().wall_viscous_impulse);
    EXPECT_EQ(retry.diagnostics().moving_wall_viscous_work_J, reference.diagnostics().moving_wall_viscous_work_J);
}

TEST_F(LowMachViscousWallALE, RejectsInvalidPoliciesCollectively)
{
    const auto mesh = grid({0., 1.});
    const Gas gas;
    const auto epoch = mesh->geometry_epoch();
    for (const auto* mode : {"missing", "unknown", "normal", "condition", "stress", "rank"})
    {
        SCOPED_TRACE(mode);
        auto options = piston_options();
        const std::string_view selection = mode;
        if (selection == "missing")
            options.wall_momentum.patches.erase("ymax");
        if (selection == "unknown")
            options.wall_momentum.patches["wall"] = {};
        if (selection == "normal")
            options.wall_momentum.patches["xmax"] = {Condition::PrescribedTangentialWall, {1., 0., 0.}};
        if (selection == "condition")
            options.wall_momentum.patches["xmax"].condition = static_cast<Condition>(42);
        if (selection == "stress")
            options.wall_momentum.stress = static_cast<Stress>(42);
        if (selection == "rank")
        {
            // The last rank has no cells. Its disagreeing velocity must still reject the configuration.
            if (ranks() == 1)
                continue;
            options.wall_momentum.patches["zmax"].tangential_velocity.x =
                mesh->owned_cell_map()->getComm()->getRank() == ranks() - 1 ? 1. : 0.;
        }
        EXPECT_THROW((Flow(mesh, {gas.eos}, options)), std::exception);
        EXPECT_EQ(mesh->geometry_epoch(), epoch);
    }
    auto options = piston_options();
    options.wall_momentum.patches["xmin"].condition = Condition::MovingCapNoSlip;
    Flow wrong(mesh, {gas.eos}, options);
    wrong.initialize(gas.state(*mesh, options));
    Flow::PlanarMotion motion(mesh);
    EXPECT_THROW((void) wrong.preview_ale(.05, motion, 1.001), std::exception);
    EXPECT_THROW((void) wrong.preview(.05), std::exception);
    EXPECT_EQ(mesh->geometry_epoch(), epoch);

    options.wall_momentum = {};
    Flow legacy(mesh, {gas.eos}, options);
    legacy.initialize(gas.state(*mesh, options));
    EXPECT_THROW((void) legacy.preview_ale(.05, motion, 1.001), std::exception);
    EXPECT_EQ(legacy.state().revision, 0u);
    EXPECT_EQ(legacy.diagnostics().wall_viscous_impulse, Vector{});
    EXPECT_EQ(legacy.diagnostics().moving_wall_viscous_work_J, 0.);
}

TEST_F(LowMachViscousWallALE, PortableRestartBindsWallPolicy)
{
    constexpr double dt = .05, target = 1.001;
    const Gas viscous_gas(false, true);
    const Gas inviscid_gas(false, true, 0.);
    auto options = piston_options();
    viscous_gas.bind_qbmm(options);
    auto legacy_options = options;
    legacy_options.wall_momentum = {};
    auto mesh = grid({0., 1.});
    Flow viscous(mesh, {viscous_gas.eos}, options);
    viscous.initialize(viscous_gas.state(*mesh, options));
    Flow::PlanarMotion motion(mesh);
    viscous.commit_ale(viscous.preview_ale(dt, motion, target), motion);
    const auto archive = viscous.serialize_qbmm_restart(motion, "wall policy", 1);
    auto legacy_mesh = grid({0., 1.});
    Flow legacy(legacy_mesh, {inviscid_gas.eos}, legacy_options);
    legacy.initialize(inviscid_gas.state(*legacy_mesh, legacy_options));
    Flow::PlanarMotion legacy_motion(legacy_mesh);
    const auto legacy_archive = legacy.serialize_qbmm_restart(legacy_motion, "wall policy", 1);
    const auto epoch = legacy_mesh->geometry_epoch();
    EXPECT_THROW(legacy.restore_qbmm_restart(archive, legacy_motion, "wall policy", 1), std::exception);
    EXPECT_EQ(legacy_mesh->geometry_epoch(), epoch);

    for (const auto stress : {Stress::FullNewtonianDeviatoric, Stress::LaplacianOnly})
    {
        auto receiving_mesh = grid({0., 1.});
        options.wall_momentum.stress = stress;
        Flow receiving(receiving_mesh, {viscous_gas.eos}, options);
        receiving.initialize(viscous_gas.state(*receiving_mesh, options));
        Flow::PlanarMotion receiving_motion(receiving_mesh);
        const auto receiving_epoch = receiving_mesh->geometry_epoch();
        EXPECT_THROW(
            receiving.restore_qbmm_restart(legacy_archive, receiving_motion, "wall policy", 1), std::exception);
        EXPECT_EQ(receiving_mesh->geometry_epoch(), receiving_epoch);
        if (stress == Stress::LaplacianOnly)
        {
            EXPECT_THROW(receiving.restore_qbmm_restart(archive, receiving_motion, "wall policy", 1), std::exception);
            EXPECT_EQ(receiving_mesh->geometry_epoch(), receiving_epoch);
            continue;
        }
        receiving.restore_qbmm_restart(archive, receiving_motion, "wall policy", 1);
        check_equal(receiving.state(), viscous.state());
        EXPECT_EQ(receiving.diagnostics().wall_viscous_impulse, viscous.diagnostics().wall_viscous_impulse);
        EXPECT_EQ(receiving.diagnostics().moving_wall_viscous_work_J, viscous.diagnostics().moving_wall_viscous_work_J);
    }
}
} // namespace
