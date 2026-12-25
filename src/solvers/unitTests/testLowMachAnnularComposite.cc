/** @file testLowMachAnnularComposite.cc
 * @brief Native reacting-flow oracles on polygonal annuli with common affine Z motion.
 */
#include "FVM/ALEControlVolumeState.hh"
#include "geometry/AnnularSemiStructuredMeshFactory.hh"
#include "parallel/MeshPartitioner.hh"
#include "solvers/LowMachPressureDriver.hh"
#include "solvers/LowMachQbmmCelata2007Slip.hh"
#include "solvers/ReactingMixtureCoupler.hh"
#include "solvers/details/LowMachEqmomNativeSources.hh"
#include "solvers/details/LowMachVentedSurface.hh"
#include "solvers/unitTests/CoupledRestartTestSupport.hh"
#include "solvers/unitTests/EqmomNodeTestSupport.hh"
#include "solvers/unitTests/PrescribedFluxParticipant.hh"
#include "solvers/unitTests/QbmmRestartTestSupport.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <gtest/gtest.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace
{
const auto environment = testing::AddGlobalTestEnvironment(new eqmom_node_test::NodeEnvironment);
using Flow = LowMachMixtureSolver;
using Coupler = ReactingMixtureCoupler;
using HeightCoupling = MixtureVentedSurfaceOptions::HeightCoupling;
using Mesh = Flow::Mesh;
using LO = Flow::Pack::local_ordinal_type;
using Vector = Flow::Vector;
using Factory = AnnularSemiStructuredMeshFactory;
constexpr double height = .5, ambient = 8., temperature = 2., density = 8., capacity = 4.;
constexpr ThermodynamicBounds bounds{.5, 12., .25, 128.};

class LowMachAnnularComposite : public testing::Test
{
    void SetUp() override
    {
        const int size = Tpetra::getDefaultComm()->getSize();
        if (const auto* expected = std::getenv("SIMPLEFLUID_ANNULAR_ALE_RANKS"))
            ASSERT_EQ(size, std::stoi(expected));
        RecordProperty("actual_mpi_ranks", size);
    }
};

double global_sum(const Mesh& mesh, double value)
{
    double sum = 0.;
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &value, &sum);
    return sum;
}

void record_metric(const std::string& name, double value)
{
    std::ostringstream text;
    text << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
    testing::Test::RecordProperty(name, text.str());
}

struct CompositeVessel
{
    SP<Mesh::MultiRegion> geometry;
    SP<Mesh> mesh;
    double area;
    std::vector<std::string> fixed_walls;

    MixtureVentedSurfaceOptions surface() const
    {
        MixtureVentedSurfaceOptions value;
        value.mesh = mesh;
        value.top_boundary = "zmax";
        value.ambient_pressure = ambient;
        value.vessel = {.bottom_elevation = 0., .top_elevation = 1., .cross_section_area = area};
        value.coupling.minimum_absolute_pressure = 2.;
        value.coupling.maximum_absolute_pressure = 32.;
        return value;
    }
};

struct Annulus : CompositeVessel
{
    Factory::Result reference;

    explicit Annulus(bool corners, bool topology_aware, double z_spacing = .2, double first_layer = .025)
    {
        fixed_walls = {"rmin", "rmax", "zmin"};
        Factory::Options options{.inner_radius = .04,
            .outer_radius = .25,
            .bottom = 0.,
            .top = height,
            .xy_spacing = .14,
            .z_spacing = z_spacing,
            .wall_layers = corners ? 2u : 0u,
            .first_layer_height = first_layer,
            .growth_ratio = 1.25};
        reference = Factory(options).build();
        EXPECT_EQ(reference.counts.corner_cells > 0, corners);
        EXPECT_EQ(reference.counts.hex_cells > 0, corners);
        EXPECT_GT(reference.counts.prism_cells, 0u);
        const double outer = static_cast<double>(reference.counts.outer_angular_cells);
        const double inner = static_cast<double>(reference.counts.inner_angular_cells);
        // Inscribed outer polygon minus the circumscribed inner polygon.
        area = .5 * outer * options.outer_radius * options.outer_radius * std::sin(2. * std::numbers::pi / outer) -
               inner * options.inner_radius * options.inner_radius * std::tan(std::numbers::pi / inner);
        EXPECT_NEAR(reference.cross_section_area, area, 2.e-14 * area);
        geometry = Meshes::PlanarALEGeometryAccess::clone_unleased(*reference.mesh, {0., height});
        if (topology_aware)
        {
            CompositePartitionOptions distribution;
            distribution.policy = CompositePartitionOptions::Policy::TopologyAware;
            const auto partition = MeshPartitioner<Flow::Pack>::partition(
                CompositeMeshSource(reference.mesh), distribution, Tpetra::getDefaultComm());
            const Mesh prototype(partition);
            mesh = prototype.clone_with_mutable_geometry(geometry);
        }
        else
            mesh = std::make_shared<Mesh>(geometry, Mesh::DistributionOptions{.allow_empty_partitions = true});
        EXPECT_EQ(mesh->owned_cell_map()->getGlobalNumElements(), reference.counts.cells);
        EXPECT_EQ(mesh->owned_face_map()->getGlobalNumElements(), reference.counts.faces);
        EXPECT_EQ(mesh->geometry_identity(), geometry.get());
        EXPECT_FALSE(mesh->has_materialized_indexer());
        double local_volume = 0., local_cap = 0., skew = 0., partition = 0.;
        const auto lease = acquire_mesh_execution(*mesh);
        for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
            local_volume += mesh->cell_volume(static_cast<LO>(c));
        for (size_t f = 0; f < mesh->num_owned_faces(); ++f)
        {
            const auto face = static_cast<LO>(f);
            const auto area_vector = mesh->face_area_vector(face);
            if (mesh->is_geometry_exterior_face(face))
            {
                if (area_vector.z > 0.)
                {
                    EXPECT_EQ(mesh->boundary_batch_name(mesh->boundary_id(face)), "zmax");
                    local_cap += area_vector.z;
                }
                continue;
            }
            const auto delta = mesh->cell_center_vector(face, mesh->owner_cell(face));
            skew += delta.cross(area_vector).norm() > .05 * delta.norm() * area_vector.norm();
            partition += !mesh->is_owned_cell(mesh->neighbor_cell(face));
        }
        EXPECT_GT(global_sum(*mesh, skew), 0.);
        if (mesh->owned_cell_map()->getComm()->getSize() > 1)
        {
            EXPECT_GT(global_sum(*mesh, partition), 0.);
            if (reference.counts.axial_cells == 1)
                EXPECT_GT(global_sum(*mesh, local_cap > 0.), 1.);
        }
        EXPECT_NEAR(global_sum(*mesh, local_volume), height * area, 1.e-13 * height * area);
        EXPECT_NEAR(global_sum(*mesh, local_cap), area, 1.e-13 * area);
    }
};

Flow::Options controls()
{
    Flow::Options options;
    options.minimum_pressure = 2.;
    options.maximum_pressure = 32.;
    options.linear.verbosity = 0;
    options.linear.tolerance = 1.e-12;
    options.linear.preconditioner = LinearPreconditioner::ILU0;
    return options;
}

struct Liquid
{
    SP<const SpeciesCatalog> catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{1, "liquid", 1., {{"L", 1}}, {SpeciesPhase::Liquid}}});
    SP<const MixtureThermodynamics> eos;
    SP<Flow> flow;

    Liquid(const SP<Mesh>& mesh, double expansion, double compressibility, double gravity, double pressure_slope = 0.)
    {
        eos = make_linear_compressible_mixture_liquid(catalog, bounds,
            [=](std::span<const double>)
            {
                return LinearCompressibleMixtureLiquid{
                    temperature, ambient, density, capacity, expansion, compressibility, 0., 0., 0.};
            });
        auto options = controls();
        const auto liquid_identity = "liquid alpha " + std::to_string(std::bit_cast<std::uint64_t>(expansion)) +
                                     " chi " + std::to_string(std::bit_cast<std::uint64_t>(compressibility));
        options.qbmm_eos_law_identities = {ThermalLawIdentity{liquid_identity, 1, catalog->fingerprint()}};
        flow = std::make_shared<Flow>(mesh, std::vector{eos}, options);
        Flow::State state;
        state.thermodynamic_pressure = ambient;
        const auto lease = acquire_mesh_execution(*mesh);
        for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
        {
            const auto cell = static_cast<LO>(c);
            const auto center = mesh->cell_centroid(cell);
            const double pressure = ambient + density * gravity * (center.z - height) + pressure_slope * center.x;
            const double dp = pressure - ambient;
            const double volume = mesh->cell_volume(cell);
            const double v = (1. - compressibility * dp) / density;
            const double h = (ambient + (1. - expansion * temperature) * dp - .5 * compressibility * dp * dp) / density;
            auto& stock = state.cells.emplace_back();
            stock.mechanical_pressure = dp;
            stock.phases = {{eos, {volume / v}, pressure, (volume / v) * (h - pressure * v), temperature}};
        }
        flow->initialize(std::move(state));
    }

    ReactingMixtureOptions reacting(MixtureVentedSurfaceOptions cap) const
    {
        ReactingMixtureOptions options;
        options.mechanism = std::make_shared<const ReactionMechanism>(
            catalog, std::vector<ReactionDefinition>{}, eos->energy_convention());
        options.phases = {{SpeciesPhase::Liquid}};
        options.vented_surface = std::make_shared<const MixtureVentedSurfaceOptions>(std::move(cap));
        return options;
    }
};

TEST_F(LowMachAnnularComposite, HydrostaticRestIncludesMiteredPathsAndBothDecompositions)
{
    constexpr double g = -.125, dt = 1. / 128.;
    for (const bool corners : {false, true})
        for (const bool partitioned : {false, true})
        {
            SCOPED_TRACE(testing::Message() << "mitered=" << corners << " topology-aware=" << partitioned);
            const Annulus grid(corners, partitioned);
            const Liquid liquid(grid.mesh, 0., 0., g);
            auto options = liquid.reacting(grid.surface());
            options.body_acceleration = Vector{0., 0., g};
            Coupler controller(liquid.flow, options);
            const auto epoch = grid.mesh->geometry_epoch();
            const auto trial = controller.preview(dt);
            EXPECT_EQ(grid.mesh->geometry_epoch(), epoch);
            EXPECT_EQ(trial.diagnostics().vented_surface->geometry_elevation, height);
            EXPECT_LE(trial.diagnostics().flow.vented_surface->top_pressure_residual_pa,
                256. * std::numeric_limits<double>::epsilon() * ambient);
            for (size_t c = 0; c < trial.state().cells.size(); ++c)
            {
                const auto z = grid.mesh->cell_centroid(static_cast<LO>(c)).z;
                const auto& cell = trial.state().cells[c];
                EXPECT_NEAR(cell.phases[0].absolute_pressure, ambient + density * g * (z - height),
                    256 * std::numeric_limits<double>::epsilon() * ambient);
                EXPECT_LE(cell.velocity.norm(), 1.e-10 * std::abs(g) * dt);
            }
            controller.commit(trial);
            EXPECT_EQ(liquid.flow->state().time, dt);
            EXPECT_FALSE(grid.mesh->has_materialized_indexer());
        }
}

TEST_F(LowMachAnnularComposite, RoundedMiteredHeadsAndDyadicCapRemainExactlyAtRest)
{
    // Four dyadic bulk intervals keep the cap datum exactly representable
    // and the first bulk-to-wall growth ratio below the motion quality limit.
    const Annulus grid(true, true, .125, 1. / 32.);
    const Liquid liquid(grid.mesh, 0., 0., -.125);
    // A head difference on the miter is lost in the rounded absolute
    // pressures. The ordinary difference stencil alone cannot give exact rest.
    double nonzero = 0.;
    for (size_t f = 0; f < grid.mesh->num_owned_faces(); ++f)
    {
        const auto face = static_cast<LO>(f);
        if (grid.mesh->is_geometry_exterior_face(face))
            continue;
        const double z0 = grid.mesh->cell_centroid(grid.mesh->owner_cell(face)).z;
        const double z1 = grid.mesh->cell_centroid(grid.mesh->neighbor_cell(face)).z;
        const double p0 = ambient + (height - z0), p1 = ambient + (height - z1);
        nonzero += p1 - p0 != z0 - z1;
    }
    EXPECT_GT(global_sum(*grid.mesh, nonzero), 0.);
    auto options = liquid.reacting(grid.surface());
    options.body_acceleration = Vector{0., 0., -.125};
    Coupler controller(liquid.flow, options);
    const auto trial = controller.preview(1. / 128.);
    for (size_t c = 0; c < trial.state().cells.size(); ++c)
    {
        const auto& before = liquid.flow->state().cells[c];
        const auto& after = trial.state().cells[c];
        EXPECT_EQ(after.phases[0].absolute_pressure, before.phases[0].absolute_pressure);
        EXPECT_EQ(after.velocity, Vector{});
    }
    controller.commit(trial);
    for (const auto face : liquid.flow->volume_flux().owned_face_ids())
        EXPECT_EQ(liquid.flow->volume_flux().owned_value(face), 0.);
}

TEST_F(LowMachAnnularComposite, IncompatibleMiteredDensityHeadsUseTheBalancedPredictor)
{
    constexpr double g = -.125;
    const Annulus grid(true, true, .125, 1. / 32.);
    const auto& reference = *grid.reference.mesh;
    const auto fraction = [](double z) { return (height - z) * (height - z); };
    const auto rho = [&](double z) { return density + 4. * fraction(z); };
    const auto head = [&](double a, double b) { return .5 * (rho(a) + rho(b)) * g * (b - a); };

    // Integrate along all sorted elevations to construct the pressure a
    // vertical column would have. A mitered path can skip some levels.
    std::map<double, double, std::greater<>> pressure;
    for (size_t c = 0; c < reference.num_cells(); ++c)
        pressure.emplace(reference.cell_centroid(c).z, 0.);
    const double top = pressure.begin()->first;
    double prior = top, pi = -rho(top) * g * (height - top);
    for (auto& [z, value] : pressure)
    {
        pi += head(prior, z);
        value = (ambient + pi) - ambient;
        prior = z;
    }

    // Integrate along a spanning tree of actual cell connections. An
    // inconsistent chord witnesses a closed loop with nonzero head.
    std::vector<std::optional<double>> path(reference.num_cells());
    path.front() = 0.;
    std::vector<size_t> visited{0};
    double loop = 0.;
    for (size_t i = 0; i < visited.size(); ++i)
    {
        const auto c = visited[i];
        const double z = reference.cell_centroid(c).z;
        for (const auto face : reference.cell_faces(c))
        {
            const auto n = reference.owner_cell(face) == c ? reference.neighbor_cell(face) : reference.owner_cell(face);
            if (n == Mesh::MultiRegion::invalid_cell_id())
                continue;
            const double candidate = *path[c] + head(z, reference.cell_centroid(n).z);
            if (!path[n])
            {
                path[n] = candidate;
                visited.push_back(n);
            }
            else
                loop = std::max(loop, std::abs(*path[n] - candidate));
        }
    }
    EXPECT_EQ(visited.size(), reference.num_cells());
    EXPECT_GT(loop, 1024. * std::numeric_limits<double>::epsilon() * ambient);

    const auto catalog = std::make_shared<const SpeciesCatalog>(std::vector<SpeciesDefinition>{
        {1, "base", 1., {{"B", 1}}, {SpeciesPhase::Liquid}}, {2, "dense", 1., {{"D", 1}}, {SpeciesPhase::Liquid}}});
    const auto eos = make_linear_compressible_mixture_liquid(catalog, bounds,
        [](std::span<const double> x)
        {
            return LinearCompressibleMixtureLiquid{
                temperature, ambient, density + 4. * x[1], capacity, 0., 0., 8., 0., 0.};
        });
    auto flow = std::make_shared<Flow>(grid.mesh, std::vector{eos}, controls());
    Flow::State initial;
    initial.thermodynamic_pressure = ambient;
    for (size_t c = 0; c < grid.mesh->num_owned_cells(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        const double z = grid.mesh->cell_centroid(cell).z;
        const double n = rho(z) * grid.mesh->cell_volume(cell);
        auto& stock = initial.cells.emplace_back();
        stock.mechanical_pressure = pressure.at(z);
        stock.phases = {
            {eos, {n * (1. - fraction(z)), n * fraction(z)}, ambient + stock.mechanical_pressure, 8. * n, temperature}};
    }
    flow->initialize(std::move(initial));
    ReactingMixtureOptions options;
    options.mechanism =
        std::make_shared<const ReactionMechanism>(catalog, std::vector<ReactionDefinition>{}, eos->energy_convention());
    options.phases = {{SpeciesPhase::Liquid}};
    options.body_acceleration = Vector{0., 0., g};
    options.vented_surface = std::make_shared<const MixtureVentedSurfaceOptions>(grid.surface());
    Coupler controller(flow, options);
    const auto speed = [&](double dt)
    {
        const auto trial = controller.preview(dt);
        double local = 0., maximum = 0.;
        for (const auto& cell : trial.state().cells)
            local = std::max(local, cell.velocity.norm());
        Teuchos::reduceAll(*grid.mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local, &maximum);
        EXPECT_LE(trial.diagnostics().flow.maximum_continuity_residual, flow->options().continuity_tolerance);
        EXPECT_EQ(flow->state().time, 0.);
        return maximum;
    };
    const double full = speed(1. / 128.), half = speed(1. / 256.);
    EXPECT_GT(half, 0.);
    EXPECT_LT(half, full);
    record_metric("loop_head_pa", loop);
    record_metric("velocity_dt_1_128", full);
    record_metric("velocity_dt_1_256", half);
}

TEST_F(LowMachAnnularComposite, LateralPressurePerturbationDrivesTheBalancedPredictor)
{
    constexpr double slope = .125, dt = 1. / 1024.;
    const Annulus grid(false, true);
    constexpr double gravity = -.125;
    const Liquid liquid(grid.mesh, 0., 1. / 128., gravity, slope);
    auto options = liquid.reacting(grid.surface());
    options.body_acceleration = Vector{0., 0., gravity};
    Coupler controller(liquid.flow, options);
    const auto trial = controller.preview(dt);
    double momentum = 0.;
    for (const auto& cell : trial.state().cells)
        momentum += cell.velocity.x * cell.phases[0].moles[0];
    EXPECT_LT(global_sum(*grid.mesh, momentum), -.5 * dt * grid.area * height * slope);
    EXPECT_LE(trial.diagnostics().flow.maximum_continuity_residual, liquid.flow->options().continuity_tolerance);
}

TEST_F(LowMachAnnularComposite, LinearPressureRecoversVelocityAndFluxAcrossMovingMiteredJoins)
{
    using Pressure = LowMachPressureDriver::Equation;
    constexpr double dt = .125, fraction = .625, level = height * 1.03125;
    constexpr Vector gradient{1.25, -.75, .375};
    const auto expected = gradient * (-dt / density);
    double cut_joins = 0.;
    for (const bool partitioned : {false, true})
    {
        SCOPED_TRACE(partitioned);
        const Annulus grid(true, partitioned);
        const auto& mesh = grid.mesh;
        Flow::PlanarMotion motion(mesh);
        motion.begin_trial(level, dt);
        {
            const auto lease = acquire_mesh_execution(*mesh);
            const auto ale = FVM::make_validated_planar_ale_control_volume_state(*mesh, motion);
            Pressure equation(mesh);
            LowMachPressureDriver driver(mesh);
            Pressure::ScalarField rho(mesh, density, "density"), pressure(mesh, 0., "mechanical");
            Pressure::VectorField velocity(mesh, Vector{}, "velocity");
            Pressure::FaceField theta(mesh, fraction, "theta"), zero(mesh, 0., "anchor"),
                predictor(mesh, 0., "mesh predictor"), flux(mesh, 0., "carrier");
            for (const auto face : predictor.owned_face_ids())
                predictor.set_owned_value(face, ale.face_mesh_fluxes()[face]);
            predictor.sync_ghosts();

            // A linear pressure gives a constant physical velocity increment.
            // Integrate it directly on polygons without a two-point distance.
            const auto relative = [&](LO face)
            { return mesh->is_geometry_exterior_face(face) ? 0. : expected.dot(mesh->face_area_vector(face)); };
            std::vector<double> target(mesh->num_owned_cells()), chi(target.size());
            for (size_t c = 0; c < target.size(); ++c)
            {
                const auto cell = static_cast<LO>(c);
                for (const auto face : mesh->faces(cell))
                    target[c] += (mesh->owner_cell(face) == cell ? fraction : -fraction) * relative(face);
            }
            auto linear = controls().linear;
            linear.tolerance = 1.e-13;
            const auto result =
                driver.project(equation, {rho, dt, target, predictor, Pressure::CellPressureGradient::Interior},
                    Pressure::AnchoredMaterialALE{{chi, theta, zero, predictor}, ale}, {flux, pressure, velocity},
                    linear, 1.e-12);
            EXPECT_TRUE(result.linear.converged);
            EXPECT_LE(result.maximum_continuity_residual, 1.e-12);
            double joins = 0., tangential = 0.;
            std::array<double, 3> local_error{}, error{};
            const auto region = [&](LO cell)
            { return grid.geometry->native_cell(mesh->cell_geometry_global_id(cell)).first; };
            for (const auto face : flux.owned_face_ids())
            {
                const auto sweep = ale.face_mesh_fluxes()[face];
                if (mesh->is_geometry_exterior_face(face))
                {
                    EXPECT_EQ(flux.owned_value(face), sweep);
                    continue;
                }
                const auto left = mesh->owner_cell(face), right = mesh->neighbor_cell(face);
                const auto delta = mesh->cell_centroid(right) - mesh->cell_centroid(left);
                const double jump = pressure.local_value(right) - pressure.local_value(left);
                const double pressure_error = std::abs(jump - gradient.dot(delta)) / (gradient.norm() * delta.norm());
                const double flux_error = std::abs(flux.owned_value(face) - (sweep + relative(face))) /
                                          (expected.norm() * mesh->face_area(face));
                EXPECT_LE(pressure_error, 1.e-9);
                EXPECT_LE(flux_error, 1.e-9);
                local_error[0] = std::max(local_error[0], pressure_error);
                local_error[1] = std::max(local_error[1], flux_error);
                if (region(left) != region(right))
                {
                    ++joins;
                    cut_joins += !mesh->is_owned_cell(right);
                    const auto area = mesh->face_area_vector(face);
                    const auto normal = delta * (delta.dot(area) / delta.dot(delta));
                    tangential += std::abs(expected.dot(area - normal));
                }
            }
            EXPECT_GT(global_sum(*mesh, joins), 0.);
            EXPECT_GT(global_sum(*mesh, tangential), 0.);
            for (size_t c = 0; c < target.size(); ++c)
            {
                const double relative_error =
                    (velocity.owned_value(static_cast<LO>(c)) - expected).norm() / expected.norm();
                EXPECT_LE(relative_error, 1.e-9);
                local_error[2] = std::max(local_error[2], relative_error);
            }
            Teuchos::reduceAll(
                *mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 3, local_error.data(), error.data());
            const std::string prefix = partitioned ? "topology_aware_" : "contiguous_";
            record_metric(prefix + "max_scaled_jump_error", error[0]);
            record_metric(prefix + "max_scaled_flux_error", error[1]);
            record_metric(prefix + "max_relative_velocity_error", error[2]);
        }
        motion.rollback_trial();
        EXPECT_EQ(grid.geometry->axial_edges().back(), height);
        if (partitioned && mesh->owned_cell_map()->getComm()->getSize() > 1)
            EXPECT_GT(global_sum(*mesh, cut_joins), 0.);
    }
}

TEST_F(LowMachAnnularComposite, UniformHeatChangesTheMergedCapAndRetainsSignedWorkThroughRollback)
{
    constexpr double expansion = 1. / 64., change = .125, dt = .125;
    for (double sign : {-1., 1.})
    {
        const Annulus grid(false, sign > 0., height);
        ASSERT_EQ(grid.reference.counts.axial_cells, 1u);
        const Liquid liquid(grid.mesh, expansion, 1. / 128., 0.);
        auto cap = grid.surface();
        bool reject = false;
        const auto comm = grid.mesh->owned_cell_map()->getComm();
        cap.validate_preview = [&](const auto&)
        {
            if (reject && comm->getRank() == comm->getSize() - 1)
                throw std::runtime_error("Injected rejection of a fully evaluated moving annular cap.");
        };
        auto options = liquid.reacting(std::move(cap));
        options.source_identity = "uniform sensible enthalpy change";
        options.source = [sign](const CoupledReactionContext& context, double)
        {
            ReactionSourceInput input;
            input.heat.integratedEnergy = context.transported.phases[0].moles[0] * capacity * sign * change;
            return input;
        };
        Coupler controller(liquid.flow, options);
        const auto initial = controller.checkpoint();
        const auto epoch = grid.mesh->geometry_epoch();
        const auto trial = controller.preview(dt);
        const auto& frame = trial.transport_snapshot();
        const double ratio = 1. + expansion * sign * change;
        const double level = height * ratio;
        const double volume_change = grid.area * (level - height);
        const auto& diagnostics = trial.diagnostics();
        EXPECT_GT(diagnostics.vented_surface->height_iterations, 1);
        EXPECT_NEAR(diagnostics.vented_surface->geometry_elevation, level, 5.e-10 * height);
        EXPECT_NEAR(diagnostics.flow.pressure_work, -ambient * volume_change, 2.e-9 * ambient * height * grid.area);
        EXPECT_EQ(frame.old_geometry_epoch, epoch);
        EXPECT_GT(frame.new_geometry_epoch, epoch);
        double sweep = 0.;
        for (size_t c = 0; c < trial.state().cells.size(); ++c)
        {
            const auto& phase = trial.state().cells[c].phases[0];
            const auto old_volume = grid.mesh->cell_volume(static_cast<LO>(c));
            EXPECT_EQ(frame.old_control_volumes[c], old_volume);
            EXPECT_NEAR(frame.new_control_volumes[c], old_volume * ratio, 5.e-10 * old_volume);
            EXPECT_NEAR(phase.moles[0], density * old_volume, 2.e-10 * density * old_volume);
            EXPECT_NEAR(phase.temperature, temperature + sign * change, 2.e-9 * temperature);
            EXPECT_NEAR(phase.absolute_pressure, ambient, 2.e-9 * ambient);
        }
        for (const auto face : liquid.flow->volume_flux().owned_face_ids())
            if (grid.mesh->is_geometry_exterior_face(face))
            {
                const auto& packet = trial.owned_phase_transport()[face];
                EXPECT_EQ(packet.carrier_volume_flux, packet.mesh_volume_flux);
                sweep += packet.mesh_volume_flux;
            }
        EXPECT_NEAR(dt * global_sum(*grid.mesh, sweep), volume_change, 5.e-10 * height * grid.area);
        reject = true;
        EXPECT_THROW((void) controller.preview(dt), std::exception);
        EXPECT_EQ(grid.mesh->geometry_epoch(), epoch);
        EXPECT_EQ(grid.geometry->axial_edges().back(), height);
        EXPECT_EQ(liquid.flow->state().time, 0.);
        reject = false;
        controller.commit(trial);
        EXPECT_EQ(grid.geometry->axial_edges().back(), diagnostics.vented_surface->geometry_elevation);
        EXPECT_EQ(liquid.flow->state().time, dt);
        controller.restore(initial);
        EXPECT_EQ(grid.geometry->axial_edges().back(), height);
        EXPECT_EQ(liquid.flow->state().time, 0.);
        EXPECT_THROW(controller.commit(trial), std::exception);
    }
}

TEST_F(LowMachAnnularComposite, ASecondLowerUpwardPatchCannotHideBehindTheNamedCap)
{
    using Composite = Mesh::MultiRegion;
    const auto domain = std::make_shared<Composite>(
        std::vector<Composite::Region>{Meshes::cartesian_region("tall", {{{0., 1.}, {0., 1.}, {0., .25, .5}}}),
            Meshes::cartesian_region("short", {{{1., 2.}, {0., 1.}, {0., .25}}})},
        std::vector<Composite::Interface>{Meshes::StructuredPatchInterface{{0, 1, {0, 0}, {1, 1}}, {1, 0}}});
    const auto mesh = std::make_shared<Mesh>(domain, Mesh::DistributionOptions{.allow_empty_partitions = true});
    const Liquid liquid(mesh, 0., 0., 0.);
    const auto epoch = mesh->geometry_epoch();
    MixtureVentedSurfaceOptions cap;
    cap.mesh = mesh;
    cap.top_boundary = "tall/zmax";
    cap.ambient_pressure = ambient;
    cap.vessel = {.bottom_elevation = 0., .top_elevation = 1., .cross_section_area = 1.};
    cap.coupling.minimum_absolute_pressure = 2.;
    cap.coupling.maximum_absolute_pressure = 32.;
    try
    {
        Coupler rejected(liquid.flow, liquid.reacting(std::move(cap)));
        ADD_FAILURE() << "A second horizontal moving boundary was accepted as a vertical wall.";
    }
    catch (const std::exception& error)
    {
        const std::string message = error.what();
        EXPECT_TRUE(message.contains("complete outward upper cap") ||
                    message.contains("Native vented surface boundary failed on another rank"))
            << message;
    }
    EXPECT_EQ(mesh->geometry_epoch(), epoch);
    EXPECT_EQ(liquid.flow->state().time, 0.);
}

TEST_F(LowMachAnnularComposite, OversizedBulkToCornerGrowthRejectsBeforeMotion)
{
    // With only two bulk layers the normal growth ratio is 5.5, above
    // the default gate of 5. The smaller step cannot repair this geometry.
    const Annulus grid(true, true, .25, 1. / 32.);
    const Liquid liquid(grid.mesh, 0., 0., 0.);
    const auto epoch = grid.mesh->geometry_epoch();
    EXPECT_THROW({ Coupler rejected(liquid.flow, liquid.reacting(grid.surface())); }, std::invalid_argument);
    EXPECT_EQ(grid.mesh->geometry_epoch(), epoch);
    EXPECT_EQ(liquid.flow->state().time, 0.);
}

TEST_F(LowMachAnnularComposite, RefusesIncompatiblePressureAndInvalidCapWithoutPublishing)
{
    const Annulus grid(false, false);
    const Liquid liquid(grid.mesh, 0., 0., 0.);
    const auto epoch = grid.mesh->geometry_epoch();
    auto options = controls();
    options.linear.backend = LinearSolverBackend::Cg;
    options.linear.preconditioner = LinearPreconditioner::None;
    EXPECT_THROW((Flow(grid.mesh, {liquid.eos}, options)), std::exception);
    for (auto override : {&Flow::Options::momentum_linear, &Flow::Options::carrier_transport_linear})
    {
        auto mixed = controls();
        mixed.*override = options.linear;
        EXPECT_THROW((Flow(grid.mesh, {liquid.eos}, mixed)), std::exception);
        for (const auto prec : {LinearPreconditioner::DIC, LinearPreconditioner::MueLuSymmetric})
        {
            (mixed.*override)->backend = LinearSolverBackend::Gmres;
            (mixed.*override)->preconditioner = prec;
            EXPECT_THROW((Flow(grid.mesh, {liquid.eos}, mixed)), std::exception);
        }
    }
    for (const char* name : {"missing", "rmax", "zmin"})
    {
        auto cap = grid.surface();
        cap.top_boundary = name;
        EXPECT_THROW({ Coupler rejected(liquid.flow, liquid.reacting(std::move(cap))); }, std::exception);
    }
    EXPECT_EQ(grid.mesh->geometry_epoch(), epoch);
    EXPECT_EQ(liquid.flow->state().time, 0.);
}

TEST_F(LowMachAnnularComposite, EveryClosedSectionalSchemePreservesAnAdiabaticPiston)
{
    using Scheme = EqmomTransportScheme;
    constexpr double cv = 2., dt = .125, gas_fraction = .5;
    constexpr double gas_molar_density = ambient * gas_fraction / temperature;
    constexpr double liquid_mass_density = density * (1. - gas_fraction);
    const auto catalog = std::make_shared<const SpeciesCatalog>(std::vector<SpeciesDefinition>{
        {1, "liquid", 1., {{"L", 1}}, {SpeciesPhase::Liquid}}, {2, "gas", 1., {{"V", 1}}, {SpeciesPhase::Dispersed}}});
    const auto liquid = make_linear_compressible_mixture_liquid(catalog, bounds,
        [](std::span<const double>)
        {
            return LinearCompressibleMixtureLiquid{
                temperature, ambient, density, capacity, 0., 0., capacity * temperature, 0., 0.};
        });
    const auto gas =
        make_ideal_gas_mixture(catalog, std::vector<IdealGasCaloricSpecies>(2, {cv, temperature, cv * temperature}),
            bounds, EnergyConvention::IncludesFormationEnergy, 1.);
    auto options = controls();
    options.phase_roles = {{Flow::PhaseRole::BulkLiquid, "solvent"}, {Flow::PhaseRole::DispersedGas, "bubbles"}};
    const auto family = std::make_shared<const EqmomPopulationSchema>(catalog, catalog->fingerprint(), "bubbles",
        options.phase_roles[1], 1., std::vector<EqmomMassFraction>{{1, 0.}, {2, 1.}},
        std::vector<EqmomSegmentSpec>{{0., 1., EqmomKernelKind::Beta, 1, 3}}, EqmomLowerBoundaryPolicy::OpenZero,
        EqmomUpperBoundaryPolicy::FiniteOutletRequired);
    options.eqmom_families = {nullptr, family};
    for (const auto scheme :
        {Scheme::NativeImplicit, Scheme::KineticEuler, Scheme::RealizableLinearSSPRK2, Scheme::TvdMc})
    {
        SCOPED_TRACE(static_cast<int>(scheme));
        options.eqmom_model.scheme = scheme;
        const Annulus grid(false, scheme == Scheme::TvdMc || scheme == Scheme::KineticEuler, height);
        Flow flow(grid.mesh, {liquid, gas}, options);
        Flow::State state;
        state.thermodynamic_pressure = ambient;
        for (size_t c = 0; c < grid.mesh->num_owned_cells(); ++c)
        {
            const auto volume = grid.mesh->cell_volume(static_cast<LO>(c));
            const double amount = gas_molar_density * volume;
            const double mass = liquid_mass_density * volume;
            auto& row = state.cells.emplace_back();
            row.phases = {{liquid, {mass, 0.}, ambient, mass * capacity * temperature, temperature},
                {gas, {0., amount}, ambient, amount * cv * temperature, temperature}};
            row.phase_numbers = {std::nullopt, 2. * amount};
            row.eqmom_shape = {std::nullopt, eqmom_initialize_monodisperse(*family, 2. * amount, row.phases[1].moles)};
        }
        flow.initialize(state);
        Flow::PlanarMotion motion(grid.mesh);
        const auto saved = flow.checkpoint(motion);
        for (const double ratio : {.875, 1.125})
        {
            SCOPED_TRACE(ratio);
            // Liquid volume is fixed. Solve C (T1-T0) = -p1 (V1-V0)
            // with n T1 = p1 (V1 - Vl) for this single-layer mixture.
            const double heat_capacity = gas_molar_density * cv + liquid_mass_density * capacity;
            const double pressure =
                ambient * gas_fraction / (gas_fraction + (ratio - 1.) * (1. + gas_molar_density / heat_capacity));
            const double final_temperature = pressure * (gas_fraction + ratio - 1.) / gas_molar_density;
            const double work = -pressure * grid.area * height * (ratio - 1.);
            const auto trial = flow.preview_ale(dt, motion, height * ratio);
            EXPECT_NEAR(trial.diagnostics().pressure_work, work, 2.e-9 * std::abs(work));
            for (size_t c = 0; c < state.cells.size(); ++c)
            {
                const auto& stock = trial.state().cells[c];
                const auto& phase = stock.phases[1];
                const double number = *state.cells[c].phase_numbers[1];
                EXPECT_NEAR(phase.absolute_pressure, pressure, 2.e-9 * pressure);
                EXPECT_NEAR(phase.temperature, final_temperature, 2.e-9 * temperature);
                EXPECT_NEAR(phase.moles[1], number * .5, 2.e-10 * number);
                const auto raw =
                    eqmom_unpack_moments(*family, *stock.phase_numbers[1], phase.moles, *stock.eqmom_shape[1]);
                for (size_t k = 0; k < raw.moments.size(); ++k)
                    EXPECT_NEAR(raw.moments[k], std::ldexp(number, -static_cast<int>(k)), 2.e-10 * number);
            }
            flow.commit_ale(trial, motion);
            EXPECT_EQ(grid.geometry->axial_edges().back(), height * ratio);
            flow.restore(saved, motion);
            EXPECT_EQ(grid.geometry->axial_edges().back(), height);
        }
    }
}

struct IntactFilm
{
    static constexpr double sigma = 1. / 1024.;
    const std::thread::id owner = std::this_thread::get_id();
    std::atomic<int> calls{}, helpers{}, faults{};
    bool fail_first = false;
};

struct VentedGas
{
    static constexpr double mass_scale = 0x1p-18, cv = 2., reference_energy = -.125;
    static constexpr double viscosity = .01, conductivity = .015625;
    static constexpr Vector gravity{0., 0., -.125};
    static constexpr auto population = "sectional vapor";
    static constexpr SpeciesId vapor = 2;
    SP<const SpeciesCatalog> catalog;
    SP<const EqmomPopulationSchema> family;
    SP<Flow> flow;
    SP<Coupler> controller;
    bool reject = false, rejected = false;
    std::size_t conducting_pairs = 0;

    explicit VentedGas(const CompositeVessel& grid, bool film, int evaluation_cap = 0,
        SP<ThermalStepParticipant<Flow::Pack>> wall = {}, std::function<double(size_t)> heat = {},
        IntactFilm* intact = nullptr, bool collect_timings = false, bool warm = false,
        HeightCoupling height_coupling = HeightCoupling::Nested)
    {
        auto options = controls();
        catalog = std::make_shared<const SpeciesCatalog>(
            std::vector<SpeciesDefinition>{{1, "liquid", 1., {{"L", 1}}, {SpeciesPhase::Liquid}},
                {vapor, "vapor", 1., {{"V", 1}}, {SpeciesPhase::Dissolved, SpeciesPhase::Dispersed}}});
        const auto fingerprint = catalog->fingerprint();
        const auto solution = make_linear_compressible_mixture_liquid(catalog, bounds,
            [](std::span<const double>)
            {
                return LinearCompressibleMixtureLiquid{
                    temperature, ambient, density, capacity, 0., 0., reference_energy, viscosity, conductivity};
            });
        const auto gas =
            make_ideal_gas_mixture(catalog, std::vector<IdealGasCaloricSpecies>(2, {cv, temperature, reference_energy}),
                bounds, EnergyConvention::IncludesFormationEnergy, 1.);
        options.phase_roles = {{Flow::PhaseRole::BulkLiquid, "solution"}, {Flow::PhaseRole::DispersedGas, population}};
        constexpr auto cubic = EqmomCoordinateKind::CubeRootPhysicalMass;
        family = std::make_shared<const EqmomPopulationSchema>(catalog, fingerprint, population, options.phase_roles[1],
            mass_scale, std::vector<EqmomMassFraction>{{1, 0.}, {vapor, 1.}},
            make_eqmom_overlapping_segments({.125 * mass_scale, mass_scale, EqmomKernelKind::Beta, 2, 4, 0, cubic},
                {mass_scale, std::numeric_limits<double>::infinity(), EqmomKernelKind::ShiftedGamma, 2, 4, 0, cubic},
                .75),
            EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum, EqmomUpperBoundaryPolicy::Unbounded,
            EqmomClosureVersions{.inversion = EqmomInversionVersion::StrictCentered});
        options.eqmom_families = {nullptr, family};
        options.eqmom_model.scheme = EqmomTransportScheme::KineticEuler;
        options.eqmom_model.beta_reduction = EqmomBetaReductionPolicy::qualification();
        SP<const SurfaceTensionLaw> tension;
        if (intact)
        {
            tension = std::make_shared<const SurfaceTensionLaw>(make_constant_surface_tension_law(
                IntactFilm::sigma, "annular film", 1, bounds.minimum_temperature, bounds.maximum_temperature));
            options.eqmom_surface_tension_laws = {nullptr, tension};
            options.eqmom_model.capillary_domain = {true, true};
        }
        const auto slip = make_celata2007_eqmom_sample_slip(
            {family, gas, tension, options.eqmom_model.capillary_domain, {}},
            {Celata2007LiquidProperties{density, viscosity, intact ? std::nullopt : std::optional(.0625)}}, {gravity});
        options.eqmom_slip_laws = {nullptr, std::make_shared<const Flow::EqmomNativeSlipLaw>(Flow::EqmomNativeSlipLaw{
                                                "annular Celata sample slip", 1, fingerprint, slip, {}})};
        options.mixture_dynamic_viscosity = [](auto, auto) { return viscosity; };
        options.qbmm_eos_law_identities = {ThermalLawIdentity{"annular solvent", 1, fingerprint}, std::nullopt};
        options.qbmm_mixture_viscosity_identity = ThermalLawIdentity{"annular shared viscosity", 1, fingerprint};
        options.wall_momentum.policy = Flow::WallMomentumPolicy::PhysicalViscousWalls;
        options.wall_momentum.stress = Flow::ViscousStressForm::FullNewtonianDeviatoric;
        for (const auto& name : grid.fixed_walls)
            options.wall_momentum.patches[name] = {};
        options.wall_momentum.patches["zmax"].condition = Flow::WallVelocityCondition::MovingFreeSurfaceCap;
        flow = std::make_shared<Flow>(grid.mesh, std::vector{solution, gas}, options);

        Flow::State initial;
        initial.thermodynamic_pressure = ambient;
        for (size_t c = 0; c < grid.mesh->num_owned_cells(); ++c)
        {
            const auto cell = static_cast<LO>(c);
            const auto center = grid.mesh->cell_centroid(cell);
            const double v = grid.mesh->cell_volume(cell);
            const double p = ambient + density * gravity.z * (center.z - height);
            const double t = temperature + .25 * center.x;
            // Two resolved kernels per label, with known moments before size-dependent
            // sorting. Use Beta(2,6) and Beta(6,2), then Gamma(4,1/16) and Gamma(12,1/16).
            const std::array counts{.03125 * v / mass_scale, .00390625 * v / mass_scale};
            EqmomExpandedMoments raw{std::vector<double>(family->total_moment_width())};
            for (size_t segment = 0; segment < counts.size(); ++segment)
            {
                const auto moments = raw.segment(*family, segment);
                double a = .375, b = .625;
                for (size_t k = 0; k < moments.size(); ++k)
                {
                    moments[k] = counts[segment] * (a + b);
                    a *= segment == 0 ? (2. + k) / (8. + k) : (4. + k) / 16.;
                    b *= segment == 0 ? (6. + k) / (8. + k) : (12. + k) / 16.;
                }
            }
            // The local root coordinates map to r=(1+x)/2 and r=3/4+y.
            const auto left = raw.segment(*family, 0), right = raw.segment(*family, 1);
            const double kg = mass_scale * ((left[0] + 3 * left[1] + 3 * left[2] + left[3]) / 8. +
                                               (27 * right[0] + 108 * right[1] + 144 * right[2] + 64 * right[3]) / 64.);
            const double number = counts[0] + counts[1];
            double gas_volume = kg * t / p;
            if (intact)
            {
                const auto rule = build_eqmom_quadrature(*family, raw, invert_eqmom_moments(*family, raw));
                gas_volume = solve_eqmom_capillary_family(*family, number, std::array{0., kg}, raw, rule, *gas,
                    *tension, t, p, {}, options.eqmom_model.capillary_domain)
                                 .total_volume_m3;
                EXPECT_LT(gas_volume, kg * t / p);
            }
            const double vl = v - gas_volume;
            const double dissolved = vl / 16.;
            auto& row = initial.cells.emplace_back();
            row.mechanical_pressure = p - ambient;
            row.phases = {{solution, {density * vl - dissolved, dissolved}, p,
                              density * vl * (reference_energy + capacity * (t - temperature)), t},
                {gas, {0., kg}, p, kg * (reference_energy + cv * (t - temperature)), t}};
            row.phase_numbers = {std::nullopt, number};
            row.eqmom_shape = {std::nullopt, eqmom_pack_moments(*family, number, row.phases[1].moles, raw)};
        }
        flow->initialize(std::move(initial));
        ReactingMixtureOptions reacting;
        if (evaluation_cap)
            reacting.maximum_correctors = evaluation_cap;
        reacting.mechanism = std::make_shared<const ReactionMechanism>(
            catalog, std::vector<ReactionDefinition>{}, gas->energy_convention());
        reacting.phases = {{SpeciesPhase::Liquid, {}, {SpeciesPhase::Liquid, SpeciesPhase::Dissolved}},
            {SpeciesPhase::Dispersed, population, {}}};
        reacting.body_acceleration = gravity;
        if (wall)
            reacting.vessel_thermal =
                std::make_shared<const MixtureVesselThermalOptions>(MixtureVesselThermalOptions{std::move(wall), 0});
        MixtureFaceTransportOptions thermal;
        thermal.identity = "annular carrier conduction";
        thermal.schema_fingerprint = fingerprint;
        thermal.fourier =
            MixtureFourierLaw{"annular Fourier law", 1, fingerprint, [this](const MixtureFaceContext& face)
                {
                    if (face.owner.temperature != face.neighbor.temperature)
                        ++conducting_pairs;
                    return conductivity * face.area / face.center_distance;
                }};
        reacting.face_transport = {thermal};
        if (heat)
        {
            const auto plan =
                std::make_shared<const InterphaseConfiguration>(InterphaseConfiguration{{"signed heat", 1, fingerprint},
                    {{"liquid and gas", InterphaseStageKind::Heat, {}, {{0, 1}}}}, {nullptr, nullptr}, nullptr});
            reacting.interphase = std::make_shared<const MixtureInterphaseEventProvider>(MixtureInterphaseEventProvider{
                plan->metadata, plan, [heat = std::move(heat)](const MixtureInterphaseContext& input)
                { return std::vector<std::vector<double>>{{heat(input.owned_cell)}}; }});
        }
        auto cap = grid.surface();
        cap.escape_eqmom = true;
        cap.collect_height_timings = collect_timings;
        cap.warm_start_height_iterations = warm;
        cap.height_coupling = height_coupling;
        if (intact)
            cap.eqmom_escape_policy = EqmomEscapePolicy::IntactBubbles;
        cap.validate_preview = [this, rank = Tpetra::getDefaultComm()->getRank()](const auto&)
        {
            if (reject && rank == 0)
            {
                rejected = true;
                throw std::runtime_error("Injected late annular receiver failure.");
            }
        };
        reacting.vented_surface = std::make_shared<const MixtureVentedSurfaceOptions>(std::move(cap));
        if (film)
        {
            auto& substeps = reacting.eqmom_substep_controls.emplace();
            substeps.relative_tolerance = .02;
            substeps.absolute_moment_tolerance = 0.;
            substeps.beta_reduction = options.eqmom_model.beta_reduction;
            const auto enthalpy = std::make_shared<const PartialMolarEnthalpyLaw>(PartialMolarEnthalpyLaw{
                {"annular solution enthalpy", 1, fingerprint}, bounds, [](double t, double p, std::span<const double>)
                {
                    return PartialMolarEnthalpyPoint{
                        std::vector(2, reference_energy + capacity * (t - temperature) + p / density),
                        std::vector(2, capacity), std::vector(2, 1. / density)};
                }});
            reacting.eqmom_population = std::make_shared<const MixtureEqmomProvider>(
                MixtureEqmomProvider{.metadata = {"annular active film", 1, fingerprint},
                    .evaluate =
                        [mesh = grid.mesh, intact](const MixtureEqmomContext& context)
                    {
                        EqmomEventBatch events;
                        const bool first = mesh->cell_geometry_global_id(static_cast<LO>(context.owned_cell)) == 0;
                        EXPECT_EQ(context.capillary != nullptr, intact != nullptr);
                        if (context.capillary)
                        {
                            EXPECT_EQ(context.capillary->points.size(), context.quadrature.points.size());
                            EXPECT_EQ(context.capillary->total_volume_m3, context.phase_volumes[context.phase]);
                        }
                        if (intact || first)
                            events.film = EqmomImplicitFilm{vapor, context.phase_volumes[0],
                                [intact, fail = intact && first && intact->fail_first](
                                    const EqmomSecondaryPoint& point, std::uint32_t)
                                {
                                    if (intact)
                                    {
                                        ++intact->calls;
                                        if (std::this_thread::get_id() != intact->owner)
                                            ++intact->helpers;
                                        if (fail)
                                        {
                                            ++intact->faults;
                                            throw std::runtime_error("Rejected detached film evaluation.");
                                        }
                                    }
                                    return EqmomFilmValues{.015625 * point.local_coordinate, mass_scale, .125};
                                }};
                        return events;
                    },
                    .dissolved_enthalpy = enthalpy,
                    .event_execution = intact ? MixtureEqmomProvider::EventExecution::DetachedThreadSafe
                                              : MixtureEqmomProvider::EventExecution::OwnerOnly});
        }
        controller = std::make_shared<Coupler>(flow, std::move(reacting));
    }

    VentedGas(const VentedGas&) = delete;
    VentedGas& operator=(const VentedGas&) = delete;
};

struct HeatedCapResult
{
    struct Cell
    {
        Flow::Pack::global_ordinal_type geometry_id;
        double temperature, pressure, mass, energy;
        Vector velocity;
    };
    int source_evaluations = 0;
    double elevation = 0.;
    std::vector<Cell> cells;
};

void check_heated_cap(bool split_momentum, bool split_transport, bool warm = false,
    HeightCoupling height_coupling = HeightCoupling::Nested, HeatedCapResult* result = nullptr)
{
    // Reduce the first heated step to a mitered annulus with empty
    // dispersed stock and no chemistry. Radial heating keeps the azimuthal
    // contacts initially isothermal while depositing a finite energy packet.
    constexpr double dt = .005, p0 = 101325., t0 = 298.15, rho0 = 1534., cp = 2694.;
    constexpr double alpha = .00045, chi = 4.e-9, gravity = -9.81, mu = .002, conductivity = .55;
    constexpr double volumetric_power = 5.6576e9;
    constexpr ThermodynamicBounds liquid_bounds{250., 400., .5 * p0, 1.5 * p0};
    const Annulus grid(true, true, .15, .02);
    const auto& mesh = *grid.mesh;
    const auto catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{1, "solution", 1., {{"L", 1}}, {SpeciesPhase::Liquid}},
            {2, "vapor", 1., {{"V", 1}}, {SpeciesPhase::Dispersed}}});
    const auto fingerprint = catalog->fingerprint();
    size_t liquid_evaluations = 0;
    const auto liquid = std::make_shared<const MixtureThermodynamics>(catalog, liquid_bounds, EOSKind::Liquid,
        [&liquid_evaluations](double t, double p, std::span<const double>)
        {
            ++liquid_evaluations;
            // Gibbs-consistent compressible extension of the heated liquid's ambient-pressure law.
            const double factor = 1. - alpha * (t - t0);
            const double v0 = 1. / (rho0 * factor);
            const double v0_t = alpha * v0 / factor;
            const double v0_tt = 2. * alpha * v0_t / factor;
            const double dp = p - p0;
            const double v_p = -chi / rho0;
            const double v = v0 + v_p * dp;
            const double h = cp * t + (v0 - t * v0_t) * dp + .5 * v_p * dp * dp;
            return MixtureThermodynamicPoint{.density = 1. / v,
                .internal_energy = h - p * v,
                .enthalpy = h,
                .internal_energy_temperature = cp - t * v0_tt * dp - p * v0_t,
                .internal_energy_pressure = -t * v0_t - p * v_p,
                .density_temperature = -v0_t / (v * v),
                .density_pressure = -v_p / (v * v),
                .dynamic_viscosity = mu,
                .thermal_conductivity = conductivity};
        });
    const auto gas =
        make_ideal_gas_mixture(catalog, std::vector<IdealGasCaloricSpecies>(2, {20., t0, 0.}), liquid_bounds);

    Flow::Options flow_options;
    flow_options.minimum_pressure = liquid_bounds.minimum_pressure;
    flow_options.maximum_pressure = liquid_bounds.maximum_pressure;
    flow_options.linear.backend = LinearSolverBackend::Gmres;
    flow_options.linear.preconditioner = LinearPreconditioner::MueLu;
    flow_options.linear.tolerance = 1.e-10;
    flow_options.linear.max_iterations = 1000;
    flow_options.linear.verbosity = 0;
    auto advection = flow_options.linear;
    advection.backend = LinearSolverBackend::BiCGStab;
    advection.preconditioner = LinearPreconditioner::ILU0;
    if (split_momentum)
        flow_options.momentum_linear = advection;
    if (split_transport)
        flow_options.carrier_transport_linear = advection;
    flow_options.phase_roles = {{Flow::PhaseRole::BulkLiquid, "solution"}, {Flow::PhaseRole::DispersedGas, "vapor"}};
    constexpr auto cubic = EqmomCoordinateKind::CubeRootPhysicalMass;
    const auto family = std::make_shared<const EqmomPopulationSchema>(catalog, fingerprint, "vapor",
        flow_options.phase_roles[1], 1.e-12, std::vector<EqmomMassFraction>{{1, 0.}, {2, 1.}},
        std::vector<EqmomSegmentSpec>{
            {1.e-13, std::numeric_limits<double>::infinity(), EqmomKernelKind::ShiftedGamma, 2, 4, 0, cubic}},
        EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum, EqmomUpperBoundaryPolicy::Unbounded);
    flow_options.eqmom_families = {nullptr, family};
    flow_options.eqmom_model.scheme = EqmomTransportScheme::KineticEuler;
    flow_options.eqmom_slip_laws = {
        nullptr, std::make_shared<const Flow::EqmomNativeSlipLaw>(Flow::EqmomNativeSlipLaw{"constant axial vapor slip",
                     1, fingerprint, [](const auto&, const auto&) { return Vector{0., 0., .01}; }, {}})};
    flow_options.mixture_dynamic_viscosity = [](auto, auto) { return mu; };
    flow_options.qbmm_eos_law_identities = {
        ThermalLawIdentity{"heated compressible liquid", 1, fingerprint}, std::nullopt};
    flow_options.qbmm_mixture_viscosity_identity = ThermalLawIdentity{"heated liquid viscosity", 1, fingerprint};
    flow_options.wall_momentum.policy = Flow::WallMomentumPolicy::PhysicalViscousWalls;
    flow_options.wall_momentum.stress = Flow::ViscousStressForm::FullNewtonianDeviatoric;
    for (const auto& name : grid.fixed_walls)
        flow_options.wall_momentum.patches[name] = {};
    flow_options.wall_momentum.patches["zmax"].condition = Flow::WallVelocityCondition::MovingFreeSurfaceCap;
    const auto flow = std::make_shared<Flow>(grid.mesh, std::vector{liquid, gas}, flow_options);
    const std::vector<double> empty_gas(2, 0.);
    const auto empty_shape = eqmom_initialize_monodisperse(*family, 0., empty_gas);

    Flow::State initial;
    initial.thermodynamic_pressure = p0;
    std::vector<double> cell_power;
    double initial_mass = 0., initial_energy = 0., local_power = 0.;
    {
        const auto lease = acquire_mesh_execution(mesh);
        for (size_t c = 0; c < mesh.num_owned_cells(); ++c)
        {
            const auto cell = static_cast<LO>(c);
            const auto center = mesh.cell_centroid(cell);
            const double volume = mesh.cell_volume(cell);
            const double head = rho0 * gravity * (center.z - height);
            const double pressure = p0 + 2. * head / (1. + std::sqrt(1. - 2. * chi * head));
            const auto point = liquid->evaluate(t0, pressure, std::array{1., 0.});
            const double mass = point.density * volume;
            const double energy = mass * point.internal_energy;
            auto& row = initial.cells.emplace_back();
            row.mechanical_pressure = pressure - p0;
            row.phases = {{liquid, {mass, 0.}, pressure, energy, t0}, {gas, empty_gas, pressure, 0., 0.}};
            row.phase_numbers = {std::nullopt, 0.};
            row.eqmom_shape = {std::nullopt, empty_shape};
            initial_mass += mass;
            initial_energy += energy;
            const double radius = std::hypot(center.x, center.y);
            const double shape = 1. + .2 * (.5 - (radius - .04) / (.25 - .04)) + .05 * (center.z / height - .5);
            local_power += cell_power.emplace_back(volumetric_power * shape * volume);
        }
    }
    flow->initialize(std::move(initial));
    constexpr int maximum_source_evaluations = 20;
    ReactingMixtureOptions reacting;
    reacting.maximum_correctors = maximum_source_evaluations;
    reacting.mechanism = std::make_shared<const ReactionMechanism>(
        catalog, std::vector<ReactionDefinition>{}, liquid->energy_convention());
    reacting.phases = {{SpeciesPhase::Liquid}, {SpeciesPhase::Dispersed, "vapor", {}}};
    reacting.body_acceleration = Vector{0., 0., gravity};
    reacting.source_identity = "prescribed radial heat";
    size_t source_calls = 0;
    reacting.source = [&](const CoupledReactionContext& context, double step)
    {
        ++source_calls;
        ReactionSourceInput source;
        source.heat.integratedEnergy = step * cell_power.at(context.owned_cell);
        return source;
    };
    reacting.face_transport = {{.identity = "heated annular Fourier contacts",
        .schema_fingerprint = fingerprint,
        .physical_phase = 0,
        .fourier = MixtureFourierLaw{"annular liquid conduction", 1, fingerprint,
            [](const MixtureFaceContext& face) { return conductivity * face.area / face.center_distance; }}}};
    auto surface = grid.surface();
    surface.ambient_pressure = p0;
    surface.coupling.minimum_absolute_pressure = flow_options.minimum_pressure;
    surface.coupling.maximum_absolute_pressure = flow_options.maximum_pressure;
    surface.maximum_height_iterations = 30;
    surface.collect_height_timings = true;
    surface.warm_start_height_iterations = warm;
    surface.height_coupling = height_coupling;
    surface.level_relative_tolerance = 0.;
    surface.escape_eqmom = true;
    const auto surface_controls = surface.coupling;
    const double level_tolerance = surface.level_absolute_tolerance;
    reacting.vented_surface = std::make_shared<const MixtureVentedSurfaceOptions>(std::move(surface));

    Coupler controller(flow, std::move(reacting));
    const auto epoch = mesh.geometry_epoch();
    liquid_evaluations = 0;
    const auto start = std::chrono::steady_clock::now();
    const auto trial = [&]
    {
        try
        {
            return controller.preview(dt);
        }
        catch (const Flow::SourceCorrectorExhausted& error)
        {
            const auto heat = error.fourier_residual_evaluations();
            if (!heat.empty() && heat.back().winner)
            {
                const auto& last = heat.back();
                const auto& face = *last.winner;
                const double facing_bound = face.current_packet >= face.previous_packet
                                                ? face.current_decrease + face.previous_increase
                                                : face.previous_decrease + face.current_increase;
                ADD_FAILURE() << std::setprecision(17) << "Evaluation " << last.evaluation << " face "
                              << face.geometry_face.value() << " Fourier residual " << last.normalized_residual
                              << ", signed packets " << face.previous_packet << " -> " << face.current_packet
                              << " J, facing bound " << facing_bound << " J";
            }
            throw;
        }
    }();
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const auto preview_evaluations = liquid_evaluations;
    const auto& diagnostics = trial.diagnostics();
    const auto& accepted = diagnostics.flow;
    const bool coupled = height_coupling == HeightCoupling::CoupledPicard;
    EXPECT_EQ(accepted.correctors, accepted.source_evaluations);
    EXPECT_LE(accepted.correctors, coupled ? maximum_source_evaluations : 12);
    const auto& surface_work = *diagnostics.vented_surface;
    const auto& timings = surface_work.height_timings;
    ASSERT_EQ(timings.size(), static_cast<size_t>(surface_work.height_iterations));
    ASSERT_GT(timings.size(), 1U);
    EXPECT_EQ(timings.back().elevation, surface_work.geometry_elevation);
    const auto& trace = accepted.gross_residual_evaluations;
    const auto& heat = accepted.fourier_residual_evaluations;
    ASSERT_EQ(heat.size(), trace.size());
    ASSERT_TRUE(accepted.maximum_fourier_residual);
    EXPECT_LE(*accepted.maximum_fourier_residual, 1.);
    EXPECT_EQ(timings.back().correctors, coupled ? static_cast<int>(trace.size()) : accepted.correctors);
    EXPECT_GE(timings.back().refinements, accepted.transport_consistency_refinements);
    EXPECT_GE(timings.back().pressure.iterations, static_cast<size_t>(accepted.pressure_linear.iterations));
    EXPECT_GE(timings.back().momentum.iterations, static_cast<size_t>(accepted.momentum_linear.iterations));
    EXPECT_GE(timings.back().carrier.iterations, static_cast<size_t>(accepted.transport_linear.iterations));
    EXPECT_GE(timings.back().carrier.preconditioner_builds, accepted.transport_multi_rhs.preconditioner_builds);
    int total_source_evaluations = 0;
    const std::string work_prefix = coupled ? "coupled_" : warm ? "warm_nested_" : "nested_";
    for (size_t index = 0; index < timings.size(); ++index)
    {
        const auto& work = timings[index];
        SCOPED_TRACE(index + 1);
        EXPECT_EQ(work.warm_started, (coupled || warm) && index != 0);
        EXPECT_GE(work.correctors, coupled ? 1 : 2);
        EXPECT_EQ(work.source_evaluations, work.correctors);
        total_source_evaluations += work.source_evaluations;
        if (result)
            testing::Test::RecordProperty(
                work_prefix + "height_" + std::to_string(index + 1) + "_evaluations", work.source_evaluations);
        EXPECT_GT(work.geometry_seconds, 0.);
        EXPECT_GT(work.thermo_seconds, 0.);
        EXPECT_GT(work.fourier_seconds, 0.);
        EXPECT_GT(work.eqmom_transport_seconds, 0.);
        EXPECT_EQ(work.eqmom_source_seconds, 0.);
        EXPECT_GE(work.total_seconds, work.corrector_seconds);
        EXPECT_GE(work.corrector_seconds, work.transport_seconds + work.source_seconds + work.thermo_seconds +
                                              work.momentum_seconds + work.projection_seconds);
        EXPECT_GE(work.transport_seconds, work.carrier_assembly_seconds + work.carrier_repair_seconds);
        EXPECT_GE(work.momentum_seconds, work.momentum_assembly_seconds);
        for (const auto* solve : {&work.carrier, &work.momentum, &work.pressure})
        {
            EXPECT_GT(solve->krylov_passes, 0U);
            EXPECT_GT(solve->preconditioner_builds, 0U);
            EXPECT_GT(solve->setup_seconds, 0.);
            EXPECT_GT(solve->krylov_seconds, 0.);
            const bool split =
                (solve == &work.momentum && split_momentum) || (solve == &work.carrier && split_transport);
            const auto& expected = split ? advection : flow_options.linear;
            EXPECT_EQ(solve->backend, expected.backend);
            EXPECT_EQ(solve->preconditioner, expected.preconditioner);
        }
    }
    EXPECT_EQ(source_calls, static_cast<size_t>(total_source_evaluations) * mesh.num_owned_cells());
    if (coupled)
    {
        EXPECT_EQ(total_source_evaluations, accepted.source_evaluations);
        EXPECT_LE(total_source_evaluations, std::min(maximum_source_evaluations, flow_options.maximum_correctors));
        ASSERT_GE(trace.size(), 2U);
        EXPECT_EQ(trace.front().evaluation, 1);
        EXPECT_FALSE(trace.front().winner);
        EXPECT_EQ(trace.back().evaluation, timings.back().source_evaluations);
        ASSERT_TRUE(trace.back().winner);
        EXPECT_FALSE(trace.back().winner->fourier_stage);
        EXPECT_LE(trace.back().normalized_residual, 1.);
        EXPECT_LE(trace.back().normalized_flux_change, 1.);
        EXPECT_FALSE(heat.front().winner);
        ASSERT_TRUE(heat.back().winner);
        EXPECT_TRUE(heat.back().winner->fourier_stage);
        EXPECT_EQ(heat.back().winner->relative_tolerance, flow_options.thermal_relative_tolerance);
        EXPECT_EQ(heat.back().normalized_flux_change, trace.back().normalized_flux_change);
        EXPECT_LE(heat.back().normalized_residual, *accepted.maximum_fourier_residual);
        EXPECT_GT(accepted.maximum_fourier_gross_comparison_uncertainty_j.value_or(0.), 0.);
    }
    EXPECT_LE(accepted.maximum_source_residual, 1.);
    EXPECT_LE(accepted.maximum_transport_residual, 1.);
    EXPECT_LE(accepted.maximum_thermal_residual, 1.);
    EXPECT_LE(accepted.maximum_event_residual, 1.);
    testing::Test::RecordProperty(result ? work_prefix + "source_evaluations" : "source_correctors",
        result ? total_source_evaluations : accepted.correctors);
    record_metric(result ? work_prefix + "gross_residual" : "gross_residual", accepted.maximum_event_residual);
    record_metric(result ? work_prefix + "fourier_residual" : "fourier_residual", *accepted.maximum_fourier_residual);
    EXPECT_TRUE(accepted.pressure_linear.converged);
    EXPECT_LE(accepted.pressure_linear.achieved_tolerance, flow_options.linear.tolerance);
    EXPECT_GT(accepted.kinetic_substeps, 0);
    EXPECT_GT(diagnostics.vented_surface->geometry_elevation, height);
    EXPECT_EQ(mesh.geometry_epoch(), epoch);
    const auto& vented = accepted.vented_surface.value();
    EXPECT_LE(accepted.maximum_occupancy_error, flow_options.volume_relative_tolerance);
    EXPECT_LE(accepted.maximum_continuity_residual,
        flow_options.continuity_tolerance * std::max(1., vented.physical_continuity_scale));
    EXPECT_LE(
        std::abs(vented.volume_residual_m3), surface_controls.volume_absolute_tolerance +
                                                 surface_controls.volume_relative_tolerance * vented.mesh_volume_m3);
    EXPECT_LE(std::abs(vented.top_pressure_residual_pa),
        surface_controls.absolute_tolerance + surface_controls.relative_tolerance * p0);
    EXPECT_NEAR(surface_work.surface.pool_level, surface_work.geometry_elevation, level_tolerance);

    double mass = 0., energy = 0., sweep = 0.;
    for (const auto& cell : trial.state().cells)
    {
        EXPECT_GT(cell.phases[0].temperature, t0);
        EXPECT_EQ(cell.phases[1].moles, empty_gas);
        EXPECT_EQ(cell.phases[1].internal_energy, 0.);
        EXPECT_EQ(cell.phase_numbers[1], 0.);
        mass += cell.phases[0].moles[0];
        energy += cell.phases[0].internal_energy;
    }
    for (const auto face : flow->volume_flux().owned_face_ids())
        if (mesh.is_geometry_exterior_face(face))
        {
            const auto& packet = trial.owned_phase_transport()[flow->volume_flux().owned_row(face)];
            EXPECT_EQ(packet.carrier_volume_flux, packet.mesh_volume_flux);
            sweep += packet.mesh_volume_flux;
        }
    const double prescribed_heat = dt * global_sum(mesh, local_power);
    const double conservation = flow_options.conservation_relative_tolerance;
    EXPECT_NEAR(diagnostics.external_heat, prescribed_heat, conservation * prescribed_heat);
    const double mass_error = global_sum(mesh, mass - initial_mass);
    const double energy_error = global_sum(mesh, energy - initial_energy) - (prescribed_heat + accepted.pressure_work);
    EXPECT_NEAR(mass_error, 0., conservation * global_sum(mesh, initial_mass));
    EXPECT_NEAR(energy_error, 0., conservation * global_sum(mesh, initial_energy));
    EXPECT_NEAR(dt * global_sum(mesh, sweep), grid.area * (diagnostics.vented_surface->geometry_elevation - height),
        1.e-12 * grid.area * height);
    controller.commit(trial);
    EXPECT_EQ(flow->state().time, dt);
    EXPECT_EQ(grid.geometry->axial_edges().back(), diagnostics.vented_surface->geometry_elevation);
    if (result)
    {
        result->source_evaluations = total_source_evaluations;
        result->elevation = surface_work.geometry_elevation;
        double maximum_time = 0.;
        const auto& comm = *mesh.owned_cell_map()->getComm();
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &elapsed, &maximum_time);
        size_t total_evaluations = 0;
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &preview_evaluations, &total_evaluations);
        testing::Test::RecordProperty(work_prefix + "liquid_eos_evaluations", std::to_string(total_evaluations));
        record_metric(work_prefix + "preview_seconds", maximum_time);
        record_metric(work_prefix + "mass_error_kg", mass_error);
        record_metric(work_prefix + "energy_error_j", energy_error);
        if (comm.getRank() == 0)
        {
            std::ostringstream summary;
            summary << std::setprecision(12) << "Heated cap " << work_prefix << "preview_seconds=" << maximum_time
                    << " liquid_eos_evaluations=" << total_evaluations << " mass_error_kg=" << mass_error
                    << " energy_error_j=" << energy_error << " gross_residual=" << accepted.maximum_event_residual
                    << " fourier_residual=" << *accepted.maximum_fourier_residual << " evaluations=";
            for (const auto& frame : timings)
                summary << ' ' << frame.source_evaluations;
            std::cout << summary.str() << '\n';
        }
        for (size_t c = 0; c < flow->state().cells.size(); ++c)
        {
            const auto& phase = flow->state().cells[c].phases[0];
            result->cells.push_back({mesh.cell_geometry_global_id(static_cast<LO>(c)), phase.temperature,
                phase.absolute_pressure, phase.moles[0], phase.internal_energy, flow->state().cells[c].velocity});
        }
    }
}

TEST_F(LowMachAnnularComposite, HeatedHydrostaticCapConvergesWithInitiallyIsothermalContacts)
{
    check_heated_cap(false, false);
}

TEST_F(LowMachAnnularComposite, HeatedCapWithIndependentMomentumSolver)
{
    check_heated_cap(true, false);
}

TEST_F(LowMachAnnularComposite, HeatedCapWithIndependentCarrierSolver)
{
    check_heated_cap(false, true);
}

TEST_F(LowMachAnnularComposite, WarmProjectedFluxRetainsTheIntegratedPressureCorrection)
{
    // Axial stretching doubles the horizontal area component of this tilted face. A uniform
    // axial velocity still has the same normal volume rate. All values are exact dyadics.
    const Vector next{2., 0., 2.};
    const vented_detail::HeightSeed::Face axial{{1., 0., 2.}, {0., 0., 2.}, 4.125};
    EXPECT_EQ(axial.projected_flux(next, 0.), 4.125);
    const vented_detail::HeightSeed::Face oblique{{1., 0., 2.}, {-3., 0., 2.}, 1.125};
    EXPECT_EQ(oblique.projected_flux(next, 0.), -1.875);
    EXPECT_EQ(oblique.projected_flux(oblique.area, 0.), oblique.flux);
    const vented_detail::HeightSeed::Face moving{{1., 0., 2.}, {0., 0., .25}, .5, .5};
    EXPECT_EQ(moving.projected_flux(next, -.125), -.125);
    const vented_detail::HeightSeed::Face through{{1., 0., 2.}, {1., 0., 0.}, .625, .5};
    EXPECT_EQ(through.projected_flux(next, -.125), 1.);
}

TEST_F(LowMachAnnularComposite, WarmHeatedCapKeepsTheFourierAndPressureGates)
{
    check_heated_cap(true, true, true);
}

TEST_F(LowMachAnnularComposite, CoupledPicardHeatedCapKeepsFourierAndPressureGates)
{
    HeatedCapResult nested, warm_nested, coupled;
    ASSERT_NO_FATAL_FAILURE(check_heated_cap(true, true, false, HeightCoupling::Nested, &nested));
    ASSERT_NO_FATAL_FAILURE(check_heated_cap(true, true, true, HeightCoupling::Nested, &warm_nested));
    ASSERT_NO_FATAL_FAILURE(check_heated_cap(true, true, false, HeightCoupling::CoupledPicard, &coupled));
    EXPECT_LT(coupled.source_evaluations, nested.source_evaluations);
    EXPECT_LT(coupled.source_evaluations, warm_nested.source_evaluations);
    // Independently converged routes agree on the cap and on the owned liquid endpoint.
    const double relative_tolerance = 16. * Flow::Options{}.thermal_relative_tolerance;
    for (const auto* reference : {&nested, &warm_nested})
    {
        EXPECT_NEAR(
            coupled.elevation, reference->elevation, 2. * MixtureVentedSurfaceOptions{}.level_absolute_tolerance);
        EXPECT_EQ(coupled.cells.size(), reference->cells.size());
        std::array<double, 4> local{}, global{};
        for (size_t c = 0; c < std::min(coupled.cells.size(), reference->cells.size()); ++c)
        {
            const auto& actual = coupled.cells[c];
            const auto& expected = reference->cells[c];
            SCOPED_TRACE(expected.geometry_id);
            EXPECT_EQ(actual.geometry_id, expected.geometry_id);
            EXPECT_NEAR(actual.temperature, expected.temperature, relative_tolerance * expected.temperature);
            EXPECT_NEAR(actual.pressure, expected.pressure, relative_tolerance * expected.pressure);
            EXPECT_NEAR(actual.mass, expected.mass, relative_tolerance * expected.mass);
            EXPECT_NEAR(actual.energy, expected.energy, relative_tolerance * std::abs(expected.energy));
            local[0] = std::max(local[0], expected.velocity.norm());
            local[1] = std::max(local[1], (actual.velocity - expected.velocity).norm());
            local[2] = std::max(local[2], std::abs(actual.temperature - expected.temperature));
            local[3] = std::max(local[3], std::abs(actual.pressure - expected.pressure));
        }
        const auto comm = Tpetra::getDefaultComm();
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, int(local.size()), local.data(), global.data());
        EXPECT_LE(global[1], relative_tolerance * global[0]);
        if (comm->getRank() == 0)
            std::cout << "Heated cap differences from " << (reference == &nested ? "nested" : "warm nested")
                      << " velocity_m_s=" << global[1] << " temperature_K=" << global[2] << " pressure_Pa=" << global[3]
                      << '\n';
    }
}

struct SplitColumn : CompositeVessel
{
    explicit SplitColumn(double fine_right = 1.)
    {
        using Composite = Mesh::MultiRegion;
        auto bottom = Meshes::cartesian_region("bottom", {{{0., 1.}, {0., 1.}, {0., height / 2.}}});
        auto top = Meshes::cartesian_region("top", {{{0., .5, fine_right}, {0., 1.}, {height / 2., height}}});
        Meshes::NonconformingInterface join{0, 1, 5, 4, {}};
        for (size_t f = 0; f < bottom.layout().faces; ++f)
            if (bottom.topology().boundary_id(f) == join.coarse_boundary)
                join.faces.push_back({f, {}});
        for (size_t f = 0; f < top.layout().faces; ++f)
            if (top.topology().boundary_id(f) == join.fine_boundary)
                join.faces.at(0).fine_faces.push_back(f);
        geometry = std::make_shared<Composite>(std::vector<Composite::Region>{bottom, top},
            std::vector<Composite::Interface>{join}, Meshes::InterfaceTolerance{},
            Composite::BoundaryNamePolicy::MergeMatchingNames);
        mesh = std::make_shared<Mesh>(geometry, Mesh::DistributionOptions{.allow_empty_partitions = true});
        area = 1.;
        fixed_walls = {"xmin", "xmax", "ymin", "ymax", "zmin"};
    }
};

void check_portable_reexport(std::span<const std::byte> saved, std::span<const std::byte> reexported);

TEST_F(LowMachAnnularComposite, TiledInterfaceDebitsTheLowerCellOnceAndRestoresEverySweep)
{
    constexpr double dt = 1. / 1024.;
    EXPECT_THROW((void) SplitColumn(.875), std::invalid_argument);
    const SplitColumn grid;
    const auto& mesh = *grid.mesh;
    const auto ranks = mesh.owned_cell_map()->getComm()->getSize();
    EXPECT_EQ(global_sum(mesh, mesh.num_owned_cells() == 0), std::max(0, ranks - 3));
    const auto& join = std::get<Meshes::NonconformingInterface>(grid.geometry->interfaces().at(0));
    const auto tiles = grid.geometry->logical_faces({0, join.faces.front().coarse_face});
    ASSERT_EQ(tiles.size(), 2u);
    VentedGas gas(grid, false);
    const auto before = gas.flow->state();
    const auto epoch = mesh.geometry_epoch();
    const auto trial = gas.controller->preview(dt);
    const auto& diag = trial.diagnostics();
    const double level = diag.vented_surface->geometry_elevation;
    EXPECT_NE(level, height);
    EXPECT_EQ(grid.geometry->axial_edges().back(), height);
    EXPECT_EQ(mesh.geometry_epoch(), epoch);
    EXPECT_GT(global_sum(mesh, gas.conducting_pairs), 0.);
    EXPECT_GT(diag.flow.wall_viscous_impulse.norm(), 0.);
    double transferred = 0., counted = 0., swept = 0., cuts = 0.;
    std::array<double, 10> moments{}, lost{}, scale{};
    for (const auto face : gas.flow->volume_flux().owned_face_ids())
    {
        if (std::ranges::find(tiles, mesh.face_geometry_global_id(face)) == tiles.end())
            continue;
        EXPECT_FALSE(mesh.is_geometry_exterior_face(face));
        EXPECT_EQ(mesh.cell_geometry_global_id(mesh.neighbor_cell(face)), 0);
        cuts += !mesh.is_owned_cell(mesh.neighbor_cell(face));
        const auto& packet = trial.owned_phase_transport()[face];
        const auto& bubble = packet.eqmom_flux.at(1).value();
        EXPECT_EQ(bubble.forward.mass_kg, 0.);
        EXPECT_GT(bubble.backward.mass_kg, 0.);
        transferred += bubble.backward.mass_kg;
        for (size_t k = 0; k < moments.size(); ++k)
            moments[k] += bubble.backward.moments.moments[k];
        // Each canonical normal points down. Its area is 1/2 and the
        // interface moves by half the displacement of the upper cap.
        EXPECT_NEAR(dt * packet.mesh_volume_flux, -.25 * (level - height),
            64. * std::numeric_limits<double>::epsilon() * height);
        swept += dt * packet.mesh_volume_flux;
        ++counted;
    }
    EXPECT_EQ(global_sum(mesh, counted), 2.);
    if (ranks > 1)
        EXPECT_GT(global_sum(mesh, cuts), 0.);
    EXPECT_NEAR(
        global_sum(mesh, swept), -.5 * (level - height), 128. * std::numeric_limits<double>::epsilon() * height);
    double debit = 0., stock = 0.;
    for (size_t c = 0; c < before.cells.size(); ++c)
    {
        if (mesh.cell_geometry_global_id(static_cast<LO>(c)) != 0)
            continue;
        const auto& old = before.cells[c];
        const auto& updated = trial.transport_snapshot().cells[c].phases[1];
        stock = old.phases[1].moles[1];
        debit = stock - updated.moles[1];
        const auto initial =
            eqmom_unpack_moments(*gas.family, *old.phase_numbers[1], old.phases[1].moles, *old.eqmom_shape[1]);
        const auto next =
            eqmom_unpack_moments(*gas.family, *updated.population_number, updated.moles, *updated.eqmom_shape);
        for (size_t k = 0; k < lost.size(); ++k)
        {
            scale[k] = initial.moments[k];
            lost[k] = initial.moments[k] - next.moments[k];
        }
    }
    EXPECT_GT(global_sum(mesh, transferred), 0.);
    EXPECT_NEAR(global_sum(mesh, debit), global_sum(mesh, transferred), 1.e-12 * global_sum(mesh, stock));
    for (size_t k = 0; k < lost.size(); ++k)
        EXPECT_NEAR(global_sum(mesh, lost[k]), global_sum(mesh, moments[k]), 1.e-12 * global_sum(mesh, scale[k]));
    gas.controller->commit(trial);
    EXPECT_EQ(grid.geometry->axial_edges().back(), level);
    const SplitColumn fresh;
    VentedGas resumed(fresh, false);
    const auto saved = gas.controller->serialize_coupled_restart();
    resumed.controller->restore_coupled_restart(saved);
    check_portable_reexport(saved, resumed.controller->serialize_coupled_restart());
    EXPECT_EQ(fresh.geometry->axial_edges(), grid.geometry->axial_edges());
    for (const auto face : gas.flow->volume_flux().owned_face_ids())
        EXPECT_EQ(resumed.flow->volume_flux().owned_value(face), gas.flow->volume_flux().owned_value(face));
}

constexpr double film_dt = 1. / 1024.;

void verify_overlap_film(
    const CompositeVessel& grid, VentedGas& gas, const Coupler::Trial& trial, bool corners, bool all_cells)
{
    constexpr double dt = film_dt;
    ASSERT_TRUE(gas.family->join_has_overlap(0));
    ASSERT_EQ(gas.family->total_moment_width(), 10u);
    const auto& before = gas.flow->state();
    auto& controller = *gas.controller;
    const auto& ledger = trial.diagnostics();
    const auto& escaped = ledger.flow.eqmom_escape.at(1).value();
    const auto& surface = ledger.vented_surface.value();
    EXPECT_NE(surface.geometry_elevation, height);
    EXPECT_GT(surface.height_iterations, 1);
    EXPECT_GT(escaped.mass_kg, 0.);
    EXPECT_GT(escaped.count, 0.);
    EXPECT_GT(global_sum(*grid.mesh, static_cast<double>(gas.conducting_pairs)), 0.);
    EXPECT_LE(ledger.flow.maximum_event_residual, 1.);
    EXPECT_LE(ledger.flow.maximum_fourier_residual.value_or(std::numeric_limits<double>::infinity()), 1.);
    EXPECT_EQ(ledger.flow.source_evaluations, ledger.flow.correctors);
    EXPECT_EQ(ledger.correctors, ledger.flow.correctors);
    EXPECT_LE(ledger.correctors, ReactingMixtureOptions{}.maximum_correctors);
    EXPECT_LE(ledger.flow.maximum_occupancy_error, gas.flow->options().volume_relative_tolerance);
    EXPECT_LE(ledger.flow.maximum_continuity_residual,
        gas.flow->options().continuity_tolerance * std::max(1., ledger.flow.vented_surface->physical_continuity_scale));
    EXPECT_EQ(grid.geometry->axial_edges().back(), height);
    EXPECT_EQ(gas.flow->state().time, 0.);

    double vented = 0., sweep = 0., internal = 0., joined = 0., sloped_sweeps = 0.;
    std::array<double, 10> cap_moments{};
    for (const auto face : gas.flow->volume_flux().owned_face_ids())
    {
        const auto& packet = trial.owned_phase_transport()[face];
        const auto& family = packet.eqmom_flux.at(1).value();
        if (!grid.mesh->is_geometry_exterior_face(face))
        {
            internal += family.forward.mass_kg + family.backward.mass_kg;
            if (corners)
            {
                const auto region = [&](LO cell)
                { return grid.geometry->native_cell(grid.mesh->cell_geometry_global_id(cell)).first; };
                if (region(grid.mesh->owner_cell(face)) != region(grid.mesh->neighbor_cell(face)))
                    joined += family.forward.mass_kg + family.backward.mass_kg;
                const auto area = grid.mesh->face_area_vector(face);
                if (area.z != 0. && (area.x != 0. || area.y != 0.))
                    sloped_sweeps += std::abs(packet.mesh_volume_flux);
            }
            continue;
        }
        EXPECT_EQ(packet.carrier_volume_flux, packet.mesh_volume_flux);
        EXPECT_EQ(family.backward.mass_kg, 0.);
        if (grid.mesh->boundary_batch_name(grid.mesh->boundary_id(face)) != "zmax")
        {
            EXPECT_EQ(family.forward.mass_kg, 0.);
            continue;
        }
        sweep += packet.mesh_volume_flux;
        vented += family.forward.mass_kg;
        for (size_t k = 0; k < cap_moments.size(); ++k)
            cap_moments[k] += family.forward.moments.moments[k];
    }
    EXPECT_GT(global_sum(*grid.mesh, internal), 0.);
    if (corners)
    {
        EXPECT_GT(global_sum(*grid.mesh, joined), 0.);
        EXPECT_GT(global_sum(*grid.mesh, sloped_sweeps), 0.);
    }
    EXPECT_NEAR(global_sum(*grid.mesh, vented), escaped.mass_kg, 2.e-12 * escaped.mass_kg);
    EXPECT_NEAR(dt * global_sum(*grid.mesh, sweep), grid.area * (surface.geometry_elevation - height),
        256. * std::numeric_limits<double>::epsilon() * grid.area * height);
    EXPECT_TRUE(trial.eqmom_source_receipt());
    double liquid_gain = 0., lost_gas = 0., material = 0., energy = 0., before_mass = 0., energy_scale = 0.;
    double number_change = 0., active = 0.;
    Vector momentum_change{};
    std::array<double, 10> moment_balance{}, moment_scale{};
    for (size_t c = 0; c < before.cells.size(); ++c)
    {
        const auto& old = before.cells[c];
        const auto& next = trial.state().cells[c];
        const auto& transported = trial.transport_snapshot().cells[c].phases;
        const auto cell = static_cast<LO>(c);
        if (all_cells || grid.mesh->cell_geometry_global_id(cell) == 0)
        {
            const auto& source = trial.eqmom_source_receipt()->cells[c][1].value();
            EXPECT_GE(source.replay.size(), 2u);
            EXPECT_GT(next.phases[0].moles[1], transported[0].moles[1]);
            ++active;
        }
        const auto momentum = [](const Flow::CellState& state)
        {
            const double mass = state.phases[0].moles[0] + state.phases[0].moles[1] + state.phases[1].moles[1];
            return state.velocity * mass + *state.eqmom_kinetic_drift_momentum[1];
        };
        momentum_change = momentum_change + (momentum(next) - momentum(old));
        number_change += *next.phase_numbers[1] - *old.phase_numbers[1];
        liquid_gain += next.phases[0].moles[1] - transported[0].moles[1];
        lost_gas += transported[1].moles[1] - next.phases[1].moles[1];
        for (size_t p = 0; p < 2; ++p)
        {
            before_mass += old.phases[p].moles[1];
            material += next.phases[p].moles[1] - old.phases[p].moles[1];
            energy += next.phases[p].internal_energy - old.phases[p].internal_energy;
            energy_scale += std::abs(old.phases[p].internal_energy) + std::abs(next.phases[p].internal_energy);
        }
        const auto raw = [&](const auto& phase, double n, const auto& shape)
        { return eqmom_unpack_moments(*gas.family, n, phase.moles, *shape); };
        const auto first = raw(old.phases[1], *old.phase_numbers[1], old.eqmom_shape[1]);
        const auto advected = raw(transported[1], *transported[1].population_number, transported[1].eqmom_shape);
        for (size_t k = 0; k < moment_balance.size(); ++k)
        {
            moment_balance[k] += advected.moments[k] - first.moments[k];
            moment_scale[k] += first.moments[k];
        }
    }
    const double cells = global_sum(*grid.mesh, before.cells.size());
    EXPECT_EQ(global_sum(*grid.mesh, active), all_cells ? cells : 1.);
    const auto impulse = ledger.flow.external_impulse + ledger.flow.pressure_impulse + ledger.flow.wall_viscous_impulse;
    const double impulse_scale = ledger.flow.external_impulse.norm() + ledger.flow.pressure_impulse.norm() +
                                 ledger.flow.wall_viscous_impulse.norm() + escaped.physical_momentum.norm();
    for (size_t axis = 0; axis < 3; ++axis)
        EXPECT_NEAR(global_sum(*grid.mesh, momentum_change.component(axis)) + escaped.physical_momentum.component(axis),
            impulse.component(axis), gas.flow->options().conservation_relative_tolerance * impulse_scale);
    EXPECT_NEAR(global_sum(*grid.mesh, number_change) + escaped.count, 0.,
        gas.flow->options().conservation_relative_tolerance *
            global_sum(*grid.mesh, moment_scale[0] + moment_scale[5]));
    const double gain = global_sum(*grid.mesh, liquid_gain);
    EXPECT_GT(gain, 0.);
    const double mass_scale = global_sum(*grid.mesh, before_mass);
    const double material_defect = global_sum(*grid.mesh, material) + escaped.mass_kg;
    const double energy_defect = global_sum(*grid.mesh, energy) + escaped.internal_energy_J - ledger.flow.pressure_work;
    const double energy_norm = global_sum(*grid.mesh, energy_scale);
    EXPECT_NEAR(gain, global_sum(*grid.mesh, lost_gas), 1.e-12 * mass_scale);
    EXPECT_LE(std::abs(material_defect), gas.flow->options().conservation_relative_tolerance * mass_scale);
    EXPECT_LE(std::abs(energy_defect), gas.flow->options().conservation_relative_tolerance * energy_norm);
    double worst_moment = 0.;
    for (size_t k = 0; k < moment_balance.size(); ++k)
    {
        EXPECT_GT(escaped.moments.moments[k], 0.);
        EXPECT_EQ(ledger.flow.eqmom_beta_projection[1].moments[k], 0.);
        EXPECT_NEAR(
            global_sum(*grid.mesh, cap_moments[k]), escaped.moments.moments[k], 2.e-12 * escaped.moments.moments[k]);
        const double defect = global_sum(*grid.mesh, moment_balance[k]) + escaped.moments.moments[k];
        const double stock = global_sum(*grid.mesh, moment_scale[k]);
        EXPECT_GT(stock, 0.);
        EXPECT_LE(std::abs(defect), gas.flow->options().conservation_relative_tolerance * stock);
        worst_moment = std::max(worst_moment, std::abs(defect) / stock);
    }
    record_metric("global_cells", cells);
    record_metric("height_change_m", surface.geometry_elevation - height);
    record_metric("escaped_mass_kg", escaped.mass_kg);
    record_metric("relative_material_defect", std::abs(material_defect) / mass_scale);
    record_metric("scaled_energy_defect", std::abs(energy_defect) / energy_norm);
    record_metric("max_relative_transport_moment_defect", worst_moment);
    record_metric("maximum_occupancy_error", ledger.flow.maximum_occupancy_error);
    record_metric("maximum_continuity_residual", ledger.flow.maximum_continuity_residual);
    EXPECT_GT(ledger.flow.wall_viscous_impulse.norm(), 0.);
    EXPECT_EQ(controller.diagnostics().vented_surface->receiver.at(1)->count, 0.);
    controller.commit(trial);
    EXPECT_EQ(controller.diagnostics().vented_surface->receiver.at(1)->count, escaped.count);
    EXPECT_EQ(grid.geometry->axial_edges().back(), surface.geometry_elevation);
    EXPECT_THROW(controller.commit(trial), std::exception);
    EXPECT_EQ(controller.diagnostics().vented_surface->receiver.at(1)->count, escaped.count);
}

void check_overlap_film(bool corners)
{
    const Annulus grid(corners, true);
    VentedGas gas(grid, true);
    const auto epoch = grid.mesh->geometry_epoch();
    const auto trial = gas.controller->preview(film_dt);
    EXPECT_EQ(grid.mesh->geometry_epoch(), epoch);
    EXPECT_GT(trial.diagnostics().flow.maximum_fourier_gross_comparison_uncertainty_j.value_or(0.), 0.);
    verify_overlap_film(grid, gas, trial, corners, false);
}

TEST_F(LowMachAnnularComposite, WarmIntactFilmAndEscapeKeepOnlyTheConvergedReceiver)
{
    const SplitColumn grid;
    IntactFilm probe;
    VentedGas gas(grid, true, 0, {}, {}, &probe, true, true);
    const auto trial = gas.controller->preview(film_dt);
    const auto& timings = trial.diagnostics().vented_surface->height_timings;
    ASSERT_GT(timings.size(), 1U);
    EXPECT_FALSE(timings.front().warm_started);
    EXPECT_TRUE(timings.back().warm_started);
    EXPECT_GE(timings.back().source_evaluations, 2);
    const auto epoch = grid.mesh->geometry_epoch();
    gas.reject = true;
    EXPECT_THROW((void) gas.controller->preview(film_dt), std::exception);
    gas.reject = false;
    EXPECT_EQ(grid.mesh->geometry_epoch(), epoch);
    EXPECT_EQ(gas.controller->diagnostics().vented_surface->receiver.at(1)->mass_kg, 0.);
    verify_overlap_film(grid, gas, trial, false, true);
    const auto archive = gas.controller->serialize_coupled_restart();
    const auto continuous = gas.controller->advance(film_dt);
    const auto reference = coupled_restart_test::canonical_v14_body(gas.controller->serialize_coupled_restart());
    gas.controller->restore_coupled_restart(archive);
    EXPECT_TRUE(gas.controller->diagnostics().vented_surface->height_timings.empty());
    const auto replay = gas.controller->advance(film_dt);
    EXPECT_FALSE(replay.vented_surface->height_timings.front().warm_started);
    EXPECT_EQ(continuous.vented_surface->height_iterations, replay.vented_surface->height_iterations);
    EXPECT_EQ(coupled_restart_test::canonical_v14_body(gas.controller->serialize_coupled_restart()), reference);
}

TEST_F(LowMachAnnularComposite, CoupledPicardIntactFilmRetainsPreviewAfterRankFailure)
{
    const SplitColumn grid;
    IntactFilm probe;
    VentedGas gas(grid, true, 0, {}, {}, &probe, true, false, HeightCoupling::CoupledPicard);
    auto& controller = *gas.controller;
    const auto baseline = controller.serialize_coupled_restart();
    const auto epoch = grid.mesh->geometry_epoch();
    const auto retained = controller.preview(film_dt);
    const auto& diagnostics = retained.diagnostics();
    const auto& work = diagnostics.vented_surface->height_timings;
    ASSERT_GT(work.size(), 1U);
    EXPECT_FALSE(work.front().warm_started);
    EXPECT_TRUE(work.back().warm_started);
    EXPECT_GE(work.back().source_evaluations, 2);
    EXPECT_GT(work.back().eqmom_source_seconds, 0.);
    EXPECT_GT(global_sum(*grid.mesh, probe.calls.load()), 0.);
    const auto& packet = diagnostics.flow.eqmom_escape.at(1).value();
    EXPECT_GT(packet.material_volume_m3, 0.);
    EXPECT_GT(packet.physical_momentum.z, 0.);
    EXPECT_NEAR(packet.exported_enthalpy_J, packet.internal_energy_J + ambient * packet.material_volume_m3,
        2.e-12 * ambient * packet.material_volume_m3);
    EXPECT_EQ(controller.serialize_coupled_restart(), baseline);

    gas.reject = true;
    EXPECT_THROW((void) controller.preview(film_dt), std::exception);
    EXPECT_EQ(global_sum(*grid.mesh, gas.rejected), 1.);
    EXPECT_EQ(grid.mesh->geometry_epoch(), epoch);
    EXPECT_EQ(controller.serialize_coupled_restart(), baseline);
    verify_overlap_film(grid, gas, retained, false, true);
    EXPECT_EQ(controller.diagnostics().vented_surface->receiver.at(1)->mass_kg, packet.mass_kg);
}

TEST_F(LowMachAnnularComposite, IntactFilmAndEscapeMatchOffAcrossTiledMovingInterface)
{
    using namespace eqmom_node_test;
    using coupled_restart_test::canonical_v14_body;
    std::vector<std::byte> first, second;
    std::vector<Flow::PhaseFaceTransport> faces;
    for (const auto* policy : {"off", "sleep", "threads"})
    {
        SCOPED_TRACE(policy);
        const ScopedSetting selection(mode, policy);
        const bool threaded = std::string_view(policy) == "threads";
        const SplitColumn grid;
        IntactFilm probe;
        VentedGas gas(grid, true, 0, {}, {}, &probe, threaded);
        auto& controller = *gas.controller;
        const auto epoch = grid.mesh->geometry_epoch();
        const auto start = std::chrono::steady_clock::now();
        const auto trial = controller.preview(film_dt);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        record_metric(std::string(policy) + "_preview_s", std::chrono::duration<double>(elapsed).count());
        EXPECT_EQ(grid.mesh->geometry_epoch(), epoch);
        const auto& timings = trial.diagnostics().vented_surface->height_timings;
        if (threaded)
        {
            ASSERT_FALSE(timings.empty());
            EXPECT_GT(timings.back().eqmom_source_seconds, 0.);
            EXPECT_GE(timings.back().source_seconds, timings.back().eqmom_source_seconds);
        }
        else
            EXPECT_TRUE(timings.empty());
        const auto& packet = *trial.diagnostics().flow.eqmom_escape.at(1);
        EXPECT_GT(packet.material_volume_m3, 0.);
        EXPECT_GT(packet.physical_momentum.z, 0.);
        EXPECT_NEAR(packet.exported_enthalpy_J, packet.internal_energy_J + ambient * packet.material_volume_m3,
            2.e-12 * ambient * packet.material_volume_m3);
        // The paired film transfers cancel in the sum over phases. Subtract the carrier work to
        // isolate actual net Fourier heat in the colder and hotter halves of the tiled upper layer.
        double contact_heat = 0.;
        for (size_t c = 0; c < trial.state().cells.size(); ++c)
        {
            const auto center = grid.mesh->cell_centroid(static_cast<LO>(c));
            if (center.z < height / 2.)
                continue;
            const auto& final = trial.state().cells[c].phases;
            const auto& adv = trial.transport_snapshot().cells[c].phases;
            double heat = final[0].absolute_pressure * trial.transport_snapshot().new_control_volumes[c];
            for (size_t p = 0; p < final.size(); ++p)
                heat += final[p].internal_energy - adv[p].internal_energy -
                        final[p].absolute_pressure * adv[p].advected_material_volume;
            EXPECT_GT((.5 - center.x) * heat, 0.);
            contact_heat += std::abs(heat);
        }
        EXPECT_GT(global_sum(*grid.mesh, contact_heat), 0.);
        EXPECT_GT(global_sum(*grid.mesh, probe.calls.load()), 0.);
        const auto helpers = global_sum(*grid.mesh, probe.helpers.load());
        if (!threaded)
            EXPECT_EQ(helpers, 0.);
        else
        {
            // With three cells and four ranks every owner is already single-cell or empty.
            if (Tpetra::getDefaultComm()->getSize() < 3 && std::getenv("SIMPLEFLUID_EQMOM_TEST_REQUIRE_HELPERS"))
                EXPECT_GT(helpers, 0.);
            record_metric("helper_film_calls", helpers);
            probe.fail_first = true;
            EXPECT_THROW((void) controller.preview(film_dt), std::exception);
            probe.fail_first = false;
            EXPECT_EQ(global_sum(*grid.mesh, probe.faults.load() > 0), 1.);
            gas.reject = true;
            EXPECT_THROW((void) controller.preview(film_dt), std::exception);
            gas.reject = false;
            EXPECT_EQ(global_sum(*grid.mesh, gas.rejected), 1.);
            EXPECT_EQ(grid.mesh->geometry_epoch(), epoch);
            EXPECT_EQ(controller.diagnostics().vented_surface->receiver.at(1)->mass_kg, 0.);
        }
        const auto transport = trial.owned_phase_transport();
        if (first.empty())
            faces.assign(transport.begin(), transport.end());
        else
            EXPECT_TRUE(std::ranges::equal(faces, transport));
        verify_overlap_film(grid, gas, trial, false, true);
        const auto image = controller.serialize_coupled_restart();
        if (first.empty())
            first = image;
        else
            EXPECT_EQ(canonical_v14_body(image), canonical_v14_body(first));
        if (threaded)
        {
            controller.restore_coupled_restart(first);
            check_portable_reexport(first, controller.serialize_coupled_restart());
        }
        (void) controller.advance(film_dt);
        const auto continued = canonical_v14_body(controller.serialize_coupled_restart());
        if (second.empty())
            second = continued;
        else
            EXPECT_EQ(continued, second);
    }
}

TEST_F(LowMachAnnularComposite, OverlapFilmConductionAndCelataEscapeShareTheMovingViscousFrame)
{
    check_overlap_film(false);
}

TEST_F(LowMachAnnularComposite, MiteredOverlapFilmConductionAndCelataEscape)
{
    check_overlap_film(true);
}

TEST_F(LowMachAnnularComposite, ExhaustedCoupledBudgetCannotPublishAPartialHeight)
{
    constexpr double dt = 1. / 1024.;
    const Annulus grid(false, false);
    VentedGas gas(grid, true, 2);
    const auto epoch = grid.mesh->geometry_epoch();
    try
    {
        (void) gas.controller->preview(dt);
        ADD_FAILURE() << "Accepted before the source and pressure iterations converged.";
    }
    catch (const Flow::SourceCorrectorExhausted& error)
    {
        EXPECT_EQ(error.source_stage().corrector, 1u);
        EXPECT_EQ(error.gross_residual_evaluations().size(), 2u);
    }
    EXPECT_EQ(grid.mesh->geometry_epoch(), epoch);
    EXPECT_EQ(grid.geometry->axial_edges().back(), height);
    EXPECT_EQ(gas.flow->state().time, 0.);
    EXPECT_EQ(gas.controller->diagnostics().vented_surface->receiver.at(1)->mass_kg, 0.);
}

TEST_F(LowMachAnnularComposite, RankLocalReceiverRejectionKeepsTheEarlierGasTrialUsable)
{
    constexpr double dt = 1. / 1024.;
    const Annulus grid(false, false, height);
    VentedGas gas(grid, false);
    const auto epoch = grid.mesh->geometry_epoch();
    const auto retained = gas.controller->preview(dt);
    const auto escaped = retained.diagnostics().flow.eqmom_escape.at(1)->mass_kg;
    EXPECT_GT(escaped, 0.);
    gas.reject = true;
    EXPECT_THROW((void) gas.controller->preview(dt), std::exception);
    EXPECT_EQ(global_sum(*grid.mesh, gas.rejected), 1.);
    EXPECT_EQ(grid.mesh->geometry_epoch(), epoch);
    EXPECT_EQ(grid.geometry->axial_edges().back(), height);
    EXPECT_EQ(gas.flow->state().time, 0.);
    EXPECT_EQ(gas.controller->diagnostics().vented_surface->receiver.at(1)->mass_kg, 0.);
    gas.controller->commit(retained);
    EXPECT_EQ(gas.controller->diagnostics().vented_surface->receiver.at(1)->mass_kg, escaped);
    EXPECT_EQ(gas.flow->state().time, dt);
    EXPECT_EQ(grid.geometry->axial_edges().back(), retained.diagnostics().vented_surface->geometry_elevation);

    // On the second step the final height is nearly stationary. A viscous
    // confirmation must retain the independent material comparison.
    gas.reject = false;
    const auto continued = gas.controller->advance(dt);
    EXPECT_EQ(gas.flow->state().time, 2. * dt);
    EXPECT_GT(continued.vented_surface->receiver.at(1)->mass_kg, escaped);
    const auto& flow = continued.flow;
    EXPECT_EQ(flow.correctors, flow.source_evaluations);
    EXPECT_EQ(flow.gross_residual_evaluations.size(), static_cast<size_t>(flow.source_evaluations));
    EXPECT_LE(flow.maximum_event_residual, 1.);
    EXPECT_LE(flow.maximum_transport_residual, 1.);
    EXPECT_LE(flow.maximum_occupancy_error, gas.flow->options().volume_relative_tolerance);
    EXPECT_GT(flow.maximum_fourier_gross_comparison_uncertainty_j.value_or(0.), 0.);
    if (!flow.gross_residual_evaluations.empty())
        EXPECT_GE(flow.maximum_event_residual, flow.gross_residual_evaluations.back().normalized_residual);
    ASSERT_TRUE(flow.maximum_fourier_residual);
    EXPECT_LE(*flow.maximum_fourier_residual, 1.);
    ASSERT_EQ(flow.fourier_residual_evaluations.size(), static_cast<size_t>(flow.source_evaluations));
    EXPECT_GE(*flow.maximum_fourier_residual, flow.fourier_residual_evaluations.back().normalized_residual);
}

TEST_F(LowMachAnnularComposite, VentedGasCommitsOnlyTheAcceptedWettedWallHeat)
{
    constexpr double dt = 1. / 1024.;
    for (const double flux : {0., .0625, -.0625})
    {
        SCOPED_TRACE(flux);
        const Annulus grid(false, true, height);
        const auto wall = std::make_shared<Testing::PrescribedFluxParticipant>(
            std::vector<std::string>{"rmin", "rmax"}, flux, "annular vessel " + std::to_string(flux), 0);
        VentedGas gas(grid, false, 0, wall);
        auto& controller = *gas.controller;
        const auto initial = controller.checkpoint();
        const double outer = grid.reference.counts.outer_angular_cells;
        const double inner = grid.reference.counts.inner_angular_cells;
        const double perimeter =
            2. * (.25 * outer * std::sin(std::numbers::pi / outer) + .04 * inner * std::tan(std::numbers::pi / inner));
        double total = 0.;
        for (int step = 0; step < 2; ++step)
        {
            const auto epoch = grid.mesh->geometry_epoch();
            const auto trial = controller.preview(dt);
            const auto& diagnostics = trial.diagnostics();
            const auto& receipt = diagnostics.flow.vessel_thermal.value();
            const double level = diagnostics.vented_surface->geometry_elevation;
            const double expected = dt * flux * perimeter * level;
            const double tolerance = 5.e-13 * std::abs(expected);
            EXPECT_NE(level, height);
            EXPECT_EQ(receipt.geometry_epoch, trial.transport_snapshot().new_geometry_epoch);
            EXPECT_EQ(receipt.evaluations, diagnostics.flow.correctors);
            EXPECT_LE(receipt.maximum_residual, 1.);
            EXPECT_NEAR(receipt.outward_energy_j, expected, tolerance);
            EXPECT_EQ(receipt.fluid_heat_added_j, -receipt.outward_energy_j);
            EXPECT_EQ(diagnostics.vessel_thermal->outward_energy_j, receipt.outward_energy_j);
            double area = 0., change = 0., stock = 0.;
            for (const auto& face : receipt.face_receipts)
                area += face.trial_face_area_m2;
            EXPECT_NEAR(global_sum(*grid.mesh, area), perimeter * level, 5.e-13 * perimeter * level);
            for (size_t c = 0; c < trial.state().cells.size(); ++c)
                for (size_t p = 0; p < 2; ++p)
                {
                    const double u = gas.flow->state().cells[c].phases[p].internal_energy;
                    change += trial.state().cells[c].phases[p].internal_energy - u;
                    stock += std::abs(u);
                }
            const auto& escaped = diagnostics.flow.eqmom_escape.at(1).value();
            EXPECT_GT(escaped.mass_kg, 0.);
            EXPECT_NEAR(global_sum(*grid.mesh, change) + escaped.internal_energy_J + expected,
                diagnostics.flow.pressure_work,
                gas.flow->options().conservation_relative_tolerance * global_sum(*grid.mesh, stock));
            if (flux > 0. && step == 0)
            {
                wall->arm_failure(true, false, true);
                EXPECT_THROW((void) controller.preview(dt), std::exception);
                wall->arm_failure(false);
            }
            EXPECT_EQ(wall->commits(), step);
            EXPECT_NEAR(wall->committed_outward_energy(), total, 5.e-13 * std::abs(total));
            EXPECT_EQ(grid.mesh->geometry_epoch(), epoch);
            controller.commit(trial);
            total += expected;
            EXPECT_EQ(wall->commits(), step + 1);
            EXPECT_NEAR(wall->committed_outward_energy(), total, 5.e-13 * std::abs(total));
        }
        controller.restore(initial);
        EXPECT_EQ(wall->commits(), 0);
        EXPECT_EQ(wall->committed_outward_energy(), 0.);
        EXPECT_EQ(controller.diagnostics().vented_surface->receiver.at(1)->count, 0.);
        EXPECT_EQ(grid.geometry->axial_edges().back(), height);
        EXPECT_EQ(gas.flow->state().time, 0.);
    }
}

TEST_F(LowMachAnnularComposite, ConditionedHeatUsesFrozenSectionalStocksWithoutCapillaryRedistribution)
{
    constexpr double dt = 1. / 1024., heat = 0x1p-27;
    const Annulus grid(false, true, height);
    size_t calls = 0;
    const auto packet = [&](size_t c)
    {
        ++calls;
        const auto id = grid.mesh->cell_geometry_global_id(static_cast<LO>(c));
        return std::array{-heat, 0., heat}[id % 3];
    };
    VentedGas gas(grid, false, 0, {}, packet);
    const auto trial = gas.controller->preview(dt);
    const auto& source = trial.interphase_receipt();
    ASSERT_TRUE(source);
    const auto& transport = trial.transport_snapshot();
    const auto& diagnostics = trial.diagnostics().flow;
    EXPECT_EQ(source->source.old_geometry_epoch, transport.old_geometry_epoch);
    EXPECT_EQ(source->source.new_geometry_epoch, transport.new_geometry_epoch);
    EXPECT_EQ(source->source.corrector + 1, diagnostics.source_evaluations);
    EXPECT_LE(diagnostics.maximum_conditioned_thermal_residual, 1.);
    EXPECT_GE(diagnostics.maximum_source_residual, diagnostics.maximum_conditioned_thermal_residual);
    EXPECT_EQ(source->cells.size(), trial.state().cells.size());
    EXPECT_EQ(trial.final_thermal_evaluations().size(), trial.state().cells.size());
    std::array<double, 3> observed{};
    double declared = 0., stock = 0.;
    for (size_t c = 0; c < trial.state().cells.size(); ++c)
    {
        const auto& plan = source->cells.at(c);
        const auto& result = trial.final_thermal_evaluations()[c];
        const auto slot = grid.mesh->cell_geometry_global_id(static_cast<LO>(c)) % 3;
        ++observed[slot];
        const double q = (static_cast<int>(slot) - 1) * heat;
        EXPECT_FALSE(plan.capillary);
        EXPECT_EQ(plan.amounts.at(0).at(0), q);
        EXPECT_EQ(result.raw_conductive_heat.at(0), -q);
        EXPECT_EQ(result.raw_conductive_heat.at(1), q);
        EXPECT_TRUE(result.capillary_redistribution.empty());
        EXPECT_EQ(result.raw_capillary_redistribution, (std::vector<double>{0., 0.}));
        EXPECT_EQ(plan.pre_moles.at(1), plan.final_moles.at(1));
        for (size_t a = 0; a < 2; ++a)
        {
            const auto& phase = trial.state().cells[c].phases[a];
            const auto& advected = transport.cells[c].phases[a];
            const double p = phase.absolute_pressure;
            const double v =
                a == 0 ? (phase.moles[0] + phase.moles[1]) / density : phase.moles[1] * phase.temperature / p;
            const double work = -p * (v - advected.advected_material_volume);
            const double applied = phase.internal_energy - advected.internal_energy - work;
            const double scale = std::abs(phase.internal_energy) + std::abs(advected.internal_energy) + std::abs(p * v);
            EXPECT_NEAR(result.applied_phase_energy.at(a), applied, 1.e-12 * scale);
            declared += applied;
            stock += scale;
        }
    }
    for (const double count : observed)
        EXPECT_GT(global_sum(*grid.mesh, count), 0.);
    EXPECT_LE(std::abs(global_sum(*grid.mesh, declared)),
        gas.flow->options().conservation_relative_tolerance * global_sum(*grid.mesh, stock));
    const auto evaluated = calls;
    gas.controller->commit(trial);
    EXPECT_EQ(calls, evaluated);
    EXPECT_EQ(gas.flow->state().time, dt);

    // The next nearly stationary step can repeat a converged temperature
    // while resolving the remaining stress. Re-evaluate the full heat plan.
    const auto next = gas.controller->advance(dt);
    EXPECT_LE(next.flow.maximum_conditioned_thermal_residual, 1.);
    EXPECT_GE(next.flow.maximum_source_residual, next.flow.maximum_conditioned_thermal_residual);
    EXPECT_EQ(next.flow.correctors, next.flow.source_evaluations);
    EXPECT_EQ(next.flow.gross_residual_evaluations.size(), static_cast<size_t>(next.flow.correctors));
    EXPECT_GT(next.flow.maximum_fourier_gross_comparison_uncertainty_j.value_or(0.), 0.);
    EXPECT_GT(next.vented_surface->receiver.at(1)->count, next.flow.eqmom_escape.at(1)->count);
}

namespace Restart = Testing::QbmmRestart;
using coupled_restart_test::canonical_v14_body;

struct FrameOffsets
{
    size_t geometry, old_volumes, sweeps, origin;
};

FrameOffsets moving_offsets(const coupled_restart_test::Envelope& view)
{
    namespace wire = coupled_restart_io;
    wire::Reader r(view.solver);
    const auto offset = [&] { return static_cast<size_t>(r.remaining.data() - view.body.data()); };
    (void) r.word(); // Partition.
    const auto geometry = offset();
    (void) r.word();
    (void) r.number(); // Time.
    (void) r.word();   // Revision.
    (void) r.number(); // Pressure.
    (void) r.word();   // Generation.
    (void) r.word();   // Logical geometry.
    r.expect_word(0, "Unexpected discrete QBMM family.");
    for (int i = 0; i < 2; ++i)
        if (r.flag())
            (void) r.vector();
    for (int i = 0; i < 3; ++i)
        (void) r.flag();
    if (r.flag())
        (void) r.word();
    r.expect_word(1, "Expected a moving archive.");
    (void) r.number(); // Surface.
    const auto old_volumes = offset() + wire::word_size;
    (void) r.double_vector();
    (void) r.double_vector();
    const auto sweeps = offset() + wire::word_size;
    (void) r.double_vector();
    // Motion diagnostics have 3 kinematic values, 2 epochs, 2 GCL residuals,
    // 2 counts, 7 quality metrics and the trial flag.
    for (int i = 0; i < 3 + 2 + 2 + 2 + 7; ++i)
        (void) r.word();
    r.expect_word(0, "Unexpected active motion trial in the archive.");
    r.expect_word(1, "Missing QBMM publication.");
    return {geometry, old_volumes, sweeps, offset()};
}

void check_portable_reexport(std::span<const std::byte> saved, std::span<const std::byte> reexported)
{
    namespace wire = coupled_restart_io;
    const auto frame = coupled_restart_test::decode_envelope(saved);
    const auto origin = moving_offsets(frame).origin;
    wire::Reader history(frame.body.subspan(origin));
    history.expect_word(static_cast<std::uint64_t>(Flow::QbmmStateOrigin::Corrector), "Expected a corrector.");
    const auto availability = history.word();
    ASSERT_FALSE(history.flag());

    // Portable restore records the source generation for the first time. Predict that extra
    // word and the new origin explicitly, then require all other portable bytes to agree.
    const auto generation = wire::Reader(frame.solver.subspan(5 * wire::word_size)).word();
    wire::Writer publication, length;
    publication.word(static_cast<std::uint64_t>(Flow::QbmmStateOrigin::PortableRestart));
    publication.word(availability);
    publication.flag(true);
    publication.word(generation);
    length.word(frame.solver.size() + wire::word_size);
    auto expected = canonical_v14_body(saved);
    const auto size_offset = (frame.solver.data() - frame.body.data()) - wire::word_size;
    std::ranges::copy(length.bytes, expected.begin() + size_offset);
    expected.insert(expected.begin() + origin, wire::word_size, std::byte{});
    std::ranges::copy(publication.bytes, expected.begin() + origin);
    EXPECT_EQ(canonical_v14_body(reexported), expected);
}

TEST_F(LowMachAnnularComposite, MovingV14ContinuationMatchesUninterrupted)
{
    constexpr double dt = 1. / 1024.;
    const Annulus grid(false, true, height / 2.);
    VentedGas gas(grid, false);
    const auto& comm = *grid.mesh->owned_cell_map()->getComm();
    auto& controller = *gas.controller;
    if (const auto* input = std::getenv("SIMPLEFLUID_ANNULAR_ALE_READ"))
    {
        const auto archive = Restart::read_restart(comm, input, ".first");
        const auto expected = Restart::read_restart(comm, input, ".second");
        controller.restore_coupled_restart(archive);
        EXPECT_NE(grid.geometry->axial_edges().back(), height);
        const auto next = controller.advance(dt);
        EXPECT_GT(next.vented_surface->receiver.at(1)->count, next.flow.eqmom_escape.at(1)->count);
        EXPECT_EQ(canonical_v14_body(controller.serialize_coupled_restart()), canonical_v14_body(expected));
        return;
    }

    const auto trial = controller.preview(dt);
    double interior_sweep = 0.;
    for (const auto face : gas.flow->volume_flux().owned_face_ids())
        if (!grid.mesh->is_geometry_exterior_face(face))
            interior_sweep += std::abs(trial.owned_phase_transport()[face].mesh_volume_flux);
    EXPECT_GT(global_sum(*grid.mesh, interior_sweep), 0.);
    controller.commit(trial);
    const auto first = controller.diagnostics();
    EXPECT_GT(first.flow.eqmom_escape.at(1)->count, 0.);
    EXPECT_NE(first.vented_surface->geometry_elevation, height);
    const auto archive = controller.serialize_coupled_restart();
    const auto checkpoint = controller.checkpoint();
    (void) controller.advance(dt);
    const auto expected = controller.serialize_coupled_restart();
    if (const auto* output = std::getenv("SIMPLEFLUID_ANNULAR_ALE_WRITE"))
    {
        Restart::write_restart(comm, output, ".first", archive);
        Restart::write_restart(comm, output, ".second", expected);
        return;
    }
    const auto epoch = grid.mesh->geometry_epoch();
    controller.restore(checkpoint);
    EXPECT_GT(grid.mesh->geometry_epoch(), epoch);
    const auto restored = controller.serialize_coupled_restart();
    namespace wire = coupled_restart_io;
    const auto first_frame = coupled_restart_test::decode_envelope(archive);
    const auto origin = moving_offsets(first_frame).origin;
    wire::Reader(first_frame.body.subspan(origin))
        .expect_word(static_cast<std::uint64_t>(Flow::QbmmStateOrigin::Corrector), "Expected a published corrector.");
    auto expected_checkpoint = canonical_v14_body(archive);
    wire::Writer checkpoint_tag;
    checkpoint_tag.word(static_cast<std::uint64_t>(Flow::QbmmStateOrigin::Checkpoint));
    std::copy(checkpoint_tag.bytes.begin(), checkpoint_tag.bytes.end(), expected_checkpoint.begin() + origin);
    EXPECT_EQ(canonical_v14_body(restored), expected_checkpoint);
    const Annulus fresh(false, true, height / 2.);
    VentedGas resumed(fresh, false);
    resumed.controller->restore_coupled_restart(restored);
    EXPECT_EQ(fresh.geometry->axial_edges(), grid.geometry->axial_edges());
    for (const auto face : gas.flow->volume_flux().owned_face_ids())
        EXPECT_EQ(resumed.flow->volume_flux().owned_value(face), gas.flow->volume_flux().owned_value(face));
    (void) resumed.controller->advance(dt);
    EXPECT_EQ(canonical_v14_body(resumed.controller->serialize_coupled_restart()), canonical_v14_body(expected));

    // Restore an interval whose predecessor is already displaced from the
    // reference geometry. Compare the entire motion history before the origin.
    controller.restore_coupled_restart(expected);
    EXPECT_EQ(grid.geometry->axial_edges(), fresh.geometry->axial_edges());
    const auto reencoded = controller.serialize_coupled_restart();
    const auto interval = [](std::span<const std::byte> archive)
    {
        const auto frame = coupled_restart_test::decode_envelope(archive);
        const auto offsets = moving_offsets(frame);
        return frame.body.subspan(offsets.old_volumes, offsets.origin - offsets.old_volumes);
    };
    EXPECT_TRUE(std::ranges::equal(interval(reencoded), interval(expected)));
}

enum class CorruptField
{
    Geometry,
    OldVolume,
    Sweep
};

std::vector<std::byte> corrupt_moving_frame(const Mesh& mesh, std::span<const std::byte> shard, CorruptField field)
{
    namespace wire = coupled_restart_io;
    const auto view = coupled_restart_test::decode_envelope(shard);
    const auto [geometry, old_volumes, sweeps, origin] = moving_offsets(view);
    std::vector<std::byte> body(view.body.begin(), view.body.end());
    const auto& comm = *mesh.owned_cell_map()->getComm();
    if (comm.getRank() == 0)
    {
        size_t word = geometry;
        if (field == CorruptField::OldVolume)
            word = old_volumes;
        if (field == CorruptField::Sweep)
        {
            size_t face = 0;
            while (face < mesh.num_owned_faces() && mesh.is_geometry_exterior_face(static_cast<LO>(face)))
                ++face;
            EXPECT_LT(face, mesh.num_owned_faces());
            if (face < mesh.num_owned_faces())
                word = sweeps + face * wire::word_size;
        }
        // A low-bit error in an old volume or a zero internal sweep is
        // invisible to the finite GCL tolerance. The affine replay is exact.
        body.at(word) ^= std::byte{1};
    }
    Restart::append_restart_checksums(comm, body);
    return body;
}

TEST_F(LowMachAnnularComposite, ChecksummedRestagingFailureLeavesGeometryFieldsAndReceiverUntouched)
{
    constexpr double dt = 1. / 1024.;
    const Annulus original(false, false, height);
    VentedGas writer(original, false);
    (void) writer.controller->advance(dt);
    const auto saved = writer.controller->serialize_coupled_restart();
    const Annulus target(false, false, height);
    VentedGas receiver(target, false);
    const auto retained = receiver.controller->preview(dt);
    const auto epoch = target.mesh->geometry_epoch();
    const auto prior = receiver.controller->serialize_coupled_restart();
    for (const auto field : {CorruptField::Geometry, CorruptField::OldVolume, CorruptField::Sweep})
    {
        SCOPED_TRACE(static_cast<int>(field));
        const auto altered = corrupt_moving_frame(*target.mesh, saved, field);
        try
        {
            receiver.controller->restore_coupled_restart(altered);
            ADD_FAILURE() << "Accepted a checksummed but inconsistent composite frame.";
        }
        catch (const std::exception& error)
        {
            const auto expected = field == CorruptField::Geometry    ? "restored planar geometry differs"
                                  : field == CorruptField::OldVolume ? "composite old volume differs"
                                                                     : "composite face sweep differs";
            const bool culprit = target.mesh->owned_cell_map()->getComm()->getRank() == 0;
            EXPECT_NE(
                std::string(error.what()).find(culprit ? expected : "planar restored geometry failed on another rank"),
                std::string::npos)
                << error.what();
        }
        EXPECT_EQ(target.mesh->geometry_epoch(), epoch);
        EXPECT_EQ(target.geometry->axial_edges().back(), height);
        EXPECT_EQ(receiver.flow->state().time, 0.);
        EXPECT_EQ(receiver.controller->serialize_coupled_restart(), prior);
    }
    receiver.controller->commit(retained);
    EXPECT_EQ(canonical_v14_body(receiver.controller->serialize_coupled_restart()), canonical_v14_body(saved));
}

TEST_F(LowMachAnnularComposite, V14RequiresTheOriginalFrozenRegionCatalogOnEmptyOwners)
{
    using Composite = Mesh::MultiRegion;
    const auto make = [](const std::string& name)
    {
        const auto region = Meshes::cartesian_region(name, {{{0., 1.}, {0., 1.}, {0., height}}});
        auto mesh =
            std::make_shared<Composite>(std::vector<Composite::Region>{region}, std::vector<Composite::Interface>{},
                Meshes::InterfaceTolerance{}, Composite::BoundaryNamePolicy::MergeMatchingNames);
        return std::make_shared<Mesh>(mesh, Mesh::DistributionOptions{.allow_empty_partitions = true});
    };
    const auto surface = [](const SP<Mesh>& mesh)
    {
        MixtureVentedSurfaceOptions cap;
        cap.mesh = mesh;
        cap.top_boundary = "zmax";
        cap.ambient_pressure = ambient;
        cap.vessel = {.bottom_elevation = 0., .top_elevation = 1., .cross_section_area = 1.};
        cap.coupling.minimum_absolute_pressure = 2.;
        cap.coupling.maximum_absolute_pressure = 32.;
        return cap;
    };
    const auto original = make("first"), changed = make("different");
    const Liquid writer(original, 0., 0., 0.), receiver(changed, 0., 0., 0.);
    Coupler a(writer.flow, writer.reacting(surface(original)));
    Coupler b(receiver.flow, receiver.reacting(surface(changed)));
    EXPECT_EQ(
        global_sum(*changed, changed->num_owned_cells() == 0), changed->owned_cell_map()->getComm()->getSize() - 1);
    const auto before = b.serialize_coupled_restart();
    const auto image = a.serialize_coupled_restart();
    const auto local_geometry = [](std::span<const std::byte> archive)
    {
        coupled_restart_io::Reader r(coupled_restart_test::decode_envelope(archive).solver);
        (void) r.word(); // Partition.
        return r.word();
    };
    // The aggregate checksum would differ even on an empty rank without a local check.
    EXPECT_NE(local_geometry(before), local_geometry(image));
    EXPECT_THROW(b.restore_coupled_restart(image), std::exception);
    EXPECT_EQ(b.serialize_coupled_restart(), before);
}
} // namespace
} // namespace SimpleFluid::Reacting
