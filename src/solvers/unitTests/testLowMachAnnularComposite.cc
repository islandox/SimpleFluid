/** @file testLowMachAnnularComposite.cc
 * @brief Native reacting-flow oracles on polygonal annuli with common affine Z motion.
 */
#include "geometry/AnnularSemiStructuredMeshFactory.hh"
#include "parallel/MeshPartitioner.hh"
#include "solvers/ReactingMixtureCoupler.hh"
#include "utils/testing_environment.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace
{
const auto environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);
using Flow = LowMachMixtureSolver;
using Coupler = ReactingMixtureCoupler;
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

struct Annulus
{
    Factory::Result reference;
    SP<Mesh::MultiRegion> geometry;
    SP<Mesh> mesh;
    double area;

    explicit Annulus(bool corners, bool topology_aware, double z_spacing = .2, double first_layer = .025)
    {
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
            EXPECT_GT(global_sum(*mesh, partition), 0.);
        EXPECT_NEAR(global_sum(*mesh, local_volume), height * area, 1.e-13 * height * area);
        EXPECT_NEAR(global_sum(*mesh, local_cap), area, 1.e-13 * area);
    }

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
        flow = std::make_shared<Flow>(mesh, std::vector{eos}, controls());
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
    for (const char* name : {"missing", "rmax", "zmin"})
    {
        auto cap = grid.surface();
        cap.top_boundary = name;
        EXPECT_THROW({ Coupler rejected(liquid.flow, liquid.reacting(std::move(cap))); }, std::exception);
    }
    EXPECT_EQ(grid.mesh->geometry_epoch(), epoch);
    EXPECT_EQ(liquid.flow->state().time, 0.);
}
} // namespace
} // namespace SimpleFluid::Reacting
