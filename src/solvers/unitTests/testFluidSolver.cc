/**
 * @file testFluidSolver.cc
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Tests for the reusable incompressible fluid solver.
 * @version 0.1
 * @date 2026-06-21
 *
 * @copyright Copyright (c) 2026
 *
 */

#include <gtest/gtest.h>

#include "FVM/FaceFlux.hh"
#include "geometry/MeshFactory.hh"
#include "geometry/PlanarALEMeshMotion.hh"
#include "geometry/MeshReorderingFactory.hh"
#include "geometry/unitTests/test_mesh_helpers.hh"
#include "io/unitTests/test_vtu_helpers.hh"
#include "solvers/BoussinesqSolver.hh"
#include "solvers/FluidSolver.hh"
#include "utils/testing_environment.hh"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <numbers>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace
{

using Pack = SimpleFluid::TpetraTypes<>;
using Mesh = SimpleFluid::MeshHandle<Pack>;

using utils_test::KokkosEnvironment;

testing::Environment* const kokkos_environment =
    testing::AddGlobalTestEnvironment(new KokkosEnvironment);

/** @brief Build a single-cell box mesh. @return Assembled mesh. */
SimpleFluid::SP<Mesh> make_single_cell_mesh()
{
    auto database = std::make_shared<SimpleFluid::Database>();
    database->set("dimension", 3);
    database->set("mesh_size", SimpleFluid::real_t{1.0});
    database->set(
        "domain_type",
        static_cast<int>(SimpleFluid::MeshFactory::DomainType::BOX));
    database->set("X", SimpleFluid::ArrReal{0.0, 1.0});
    database->set("Y", SimpleFluid::ArrReal{0.0, 1.0});
    database->set("Z", SimpleFluid::ArrReal{0.0, 1.0});
    database->set(
        "domain_exterior_face_types",
        SimpleFluid::ArrString{
            "xmin", "xmax", "ymin", "ymax", "zmin", "zmax"});
    return SimpleFluid::MeshFactory(database).template build_handle<Pack>();
}

/** @brief Build a two-cell line mesh along x. @return Assembled mesh. */
SimpleFluid::SP<Mesh> make_two_cell_line_mesh()
{
    auto database = std::make_shared<SimpleFluid::Database>();
    database->set("dimension", 3);
    database->set("mesh_size", SimpleFluid::real_t{0.5});
    database->set(
        "domain_type",
        static_cast<int>(SimpleFluid::MeshFactory::DomainType::BOX));
    database->set("X", SimpleFluid::ArrReal{0.0, 0.5, 1.0});
    database->set("Y", SimpleFluid::ArrReal{0.0, 1.0});
    database->set("Z", SimpleFluid::ArrReal{0.0, 1.0});
    database->set(
        "domain_exterior_face_types",
        SimpleFluid::ArrString{
            "xmin", "xmax", "ymin", "ymax", "zmin", "zmax"});
    return SimpleFluid::MeshFactory(database).template build_handle<Pack>();
}

/** @brief Expose protected FluidSolver hooks for focused unit tests. */
class TestFluidSolver : public SimpleFluid::FluidSolver<Pack>
{
public:
    using SimpleFluid::FluidSolver<Pack>::FluidSolver;

    SimpleFluid::LinearSolveSummary advance_momentum_once()
    {
        return advance_momentum();
    }

    bool pressure_preconditioner_reuse_enabled()
    {
        return native_pressure_projection_driver().linear_solver_options().reuse_preconditioner;
    }

    auto runtime_mesh_handle() const
    {
        return d_problem.mesh_ptr();
    }

    auto pressure_mesh_handle() const
    {
        return pressure().mesh_ptr();
    }

    auto velocity_mesh_handle() const
    {
        return velocity().mesh_ptr();
    }

    auto momentum_mesh_handle() { return native_momentum_equation().mesh_ptr(); }

    auto mutable_runtime_mesh_handle() const { return mutable_mesh_handle(); }

    void refresh_geometry_after_motion() { refresh_geometry_dependent_state(); }

    auto solution_topology() const { return fluid_solution_writer().topology_handle(); }

    const auto& final_face_fluxes() { return projected_face_fluxes(); }

    auto pressure_flux_mesh_handle() { return native_pressure_face_flux_workspace().mesh_ptr(); }
};

/** @brief Override pressure normalization to represent water-density scaling. */
class WaterPressureFluidSolver : public SimpleFluid::FluidSolver<Pack>
{
public:
    using SimpleFluid::FluidSolver<Pack>::FluidSolver;

protected:
    Pack::scalar_type pressure_reference_density() const noexcept override { return 1000.0; }
};

/** @brief Exercise the public FieldStored contract of the virtual hook. */
class PublicMomentumHookFluidSolver : public SimpleFluid::FluidSolver<Pack>
{
public:
    using SimpleFluid::FluidSolver<Pack>::FluidSolver;

protected:
    SimpleFluid::LinearSolveSummary advance_momentum() override
    {
        for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
        {
            velocity().set_value(static_cast<Pack::local_ordinal_type>(owned), {2.0, 0.0, 0.0});
        }
        return {};
    }
};

/** @brief Verify native mesh dispatch remains an overridable hook. */
class NativeMomentumEquationHookFluidSolver
    : public SimpleFluid::FluidSolver<Pack>
{
public:
    using SimpleFluid::FluidSolver<Pack>::FluidSolver;

    bool native_hook_called() const noexcept
    {
        return d_native_hook_called;
    }

protected:
    momentum_equation_type& native_momentum_equation() override
    {
        d_native_hook_called = true;
        return SimpleFluid::FluidSolver<Pack>::native_momentum_equation();
    }

private:
    bool d_native_hook_called = false;
};

} // namespace

static_assert(std::is_base_of_v<
              SimpleFluid::FluidSolver<Pack>,
              SimpleFluid::BoussinesqSolver<Pack>>);

/** @brief A supplied runtime handle is shared rather than reconstructed. */
TEST(FluidSolverTest, ReusesProvidedRuntimeMeshHandle)
{
    auto handle = make_single_cell_mesh();
    TestFluidSolver solver(handle, {});

    EXPECT_EQ(solver.runtime_mesh_handle(), handle);
    EXPECT_EQ(solver.pressure_mesh_handle(), handle);
    EXPECT_EQ(solver.velocity_mesh_handle(), handle);
    EXPECT_EQ(solver.momentum_mesh_handle(), handle);
    EXPECT_EQ(solver.pressure_flux_mesh_handle(), handle);
}

/** @brief Mutable construction retains the exact native handle only. */
TEST(FluidSolverTest, MutableNativeConstructionPreservesOneHandleAndConstViews)
{
    using Handle = SimpleFluid::MeshHandle<Pack>;
    using Cartesian = Handle::Cartesian;
    auto geometry = std::make_shared<Cartesian>(
        SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{
            {0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0, 2.0}}});
    auto handle = std::make_shared<Handle>(geometry);

    TestFluidSolver mutable_solver(handle, {});
    EXPECT_TRUE(mutable_solver.has_mutable_mesh_handle());
    EXPECT_EQ(mutable_solver.mutable_runtime_mesh_handle(), handle);
    EXPECT_EQ(mutable_solver.runtime_mesh_handle().get(), handle.get());
    EXPECT_EQ(mutable_solver.pressure_mesh_handle().get(), handle.get());
    EXPECT_EQ(mutable_solver.velocity_mesh_handle().get(), handle.get());
    EXPECT_EQ(
        mutable_solver.runtime_mesh_handle()->geometry_identity(),
        geometry.get());

    SimpleFluid::SP<const Handle> const_view = handle;
    TestFluidSolver const_solver(const_view, {});
    EXPECT_FALSE(const_solver.has_mutable_mesh_handle());
    EXPECT_FALSE(const_solver.mutable_runtime_mesh_handle());
    EXPECT_EQ(const_solver.runtime_mesh_handle(), const_view);

    Handle::CartesianPtr read_only_geometry = geometry;
    auto read_only_handle =
        std::make_shared<Handle>(std::move(read_only_geometry));
    TestFluidSolver read_only_solver(read_only_handle, {});
    EXPECT_FALSE(read_only_solver.has_mutable_mesh_handle());
    EXPECT_EQ(read_only_solver.runtime_mesh_handle().get(),
              read_only_handle.get());
}

/** @brief Motion stales core caches until the central solver refresh runs. */
TEST(FluidSolverTest, CentralGeometryRefreshRestoresCoreCachesAndVtuPoints)
{
    using Handle = SimpleFluid::MeshHandle<Pack>;
    using Cartesian = Handle::Cartesian;
    auto geometry = std::make_shared<Cartesian>(
        SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{
            {0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0, 2.0}}});
    auto handle = std::make_shared<Handle>(geometry);
    TestFluidSolver solver(handle, {});

    const auto old_topology = solver.solution_topology();
    ASSERT_TRUE(old_topology);
    const auto old_max_z = std::ranges::max(
        old_topology->points, {}, [](const auto& point) { return point.z; }).z;
    EXPECT_DOUBLE_EQ(old_max_z, 2.0);

    SimpleFluid::PlanarALEMeshMotion<Pack> motion(handle);
    motion.begin_trial(3.0, 1.0);
    EXPECT_THROW(solver.advance_momentum_once(), std::invalid_argument);

    solver.refresh_geometry_after_motion();
    EXPECT_NO_THROW(solver.advance_momentum_once());
    const auto trial_topology = solver.solution_topology();
    ASSERT_TRUE(trial_topology);
    EXPECT_NE(trial_topology, old_topology);
    const auto trial_max_z = std::ranges::max(
        trial_topology->points, {}, [](const auto& point) { return point.z; }).z;
    EXPECT_DOUBLE_EQ(trial_max_z, 3.0);

    motion.rollback_trial();
    EXPECT_THROW(solver.advance_momentum_once(), std::invalid_argument);
    solver.refresh_geometry_after_motion();
    EXPECT_NO_THROW(solver.advance_momentum_once());
    const auto restored_topology = solver.solution_topology();
    ASSERT_TRUE(restored_topology);
    const auto restored_max_z = std::ranges::max(
        restored_topology->points, {}, [](const auto& point) { return point.z; }).z;
    EXPECT_DOUBLE_EQ(restored_max_z, 2.0);
}

/** @brief Const construction shares one exact handle across equations and fields. */
TEST(FluidSolverTest, ConstNativeConstructionPreservesFieldAndWorkspaceIdentity)
{
    SimpleFluid::SP<const Mesh> mesh = make_single_cell_mesh();
    TestFluidSolver solver(mesh, {});

    ASSERT_TRUE(solver.runtime_mesh_handle());
    EXPECT_EQ(solver.runtime_mesh_handle(), mesh);
    EXPECT_EQ(solver.pressure_mesh_handle(), solver.runtime_mesh_handle());
    EXPECT_EQ(solver.velocity_mesh_handle(), solver.runtime_mesh_handle());
    EXPECT_EQ(solver.momentum_mesh_handle(), mesh);
    EXPECT_EQ(solver.pressure_flux_mesh_handle(), mesh);
    EXPECT_FALSE(solver.has_mutable_mesh_handle());
}

/** @brief Native equations and fields preserve a selected-first local layout. */
TEST(FluidSolverTest, PreservesReorderedNativeHandleAndLocalFieldRows)
{
    auto handle = make_two_cell_line_mesh();
    const auto layout =
        SimpleFluid::MeshReorderingFactory<Pack>::selected_cells_first(
            std::move(handle),
            [](Pack::global_ordinal_type,
               const SimpleFluid::MeshHandle<Pack>::Vec3& center)
            {
                return center.x > 0.5;
            });

    ASSERT_TRUE(layout.mesh->has_reordered_cells());
    TestFluidSolver solver(layout.mesh, {});
    EXPECT_EQ(solver.runtime_mesh_handle(), layout.mesh);
    EXPECT_EQ(solver.momentum_mesh_handle(), layout.mesh);
    EXPECT_EQ(solver.pressure_flux_mesh_handle(), layout.mesh);
    for (size_t owned = 0; owned < layout.mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(owned);
        const auto x = layout.mesh->cell_centroid(cell).x;
        solver.pressure().set_value(cell, x);
        EXPECT_DOUBLE_EQ(solver.pressure().value(cell), x);
        EXPECT_DOUBLE_EQ(solver.pressure().local_value(cell), x);
    }
}

/** @brief Pressure correction preserves a derived public momentum update. */
TEST(FluidSolverTest, PreservesPublicMomentumHookUpdatesOnNativeMesh)
{
    PublicMomentumHookFluidSolver solver(make_single_cell_mesh(), {});
    solver.step();

    const auto updated = solver.velocity().value(0);
    EXPECT_NEAR(updated.x, 2.0, 1.0e-12);
    EXPECT_NEAR(updated.y, 0.0, 1.0e-12);
    EXPECT_NEAR(updated.z, 0.0, 1.0e-12);
}

/** @brief Native runtime handles advance each supported geometry family. */
TEST(FluidSolverTest, RunsNativeMeshFamilies)
{
    using Cartesian = SimpleFluid::Meshes::OrthogonalCartesian3D;
    using Cylindrical = SimpleFluid::Meshes::OrthogonalCylindrial3D;
    using SemiStructured = SimpleFluid::Meshes::SemiStructuredXY_Z;

    std::vector<SimpleFluid::SP<const SimpleFluid::MeshHandle<Pack>>> meshes;
    meshes.push_back(std::make_shared<SimpleFluid::MeshHandle<Pack>>(
        std::make_shared<Cartesian>(
            SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{
                {0.0, 0.5, 1.0},
                {0.0, 1.0},
                {0.0, 1.0}}})));
    meshes.push_back(std::make_shared<SimpleFluid::MeshHandle<Pack>>(
        std::make_shared<Cylindrical>(
            SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{
                {1.0, 2.0},
                {0.0, std::numbers::pi, 2.0 * std::numbers::pi},
                {0.0, 1.0}}})));
    meshes.push_back(std::make_shared<SimpleFluid::MeshHandle<Pack>>(
        std::make_shared<SemiStructured>(
            SimpleFluid::Arr<SemiStructured::Vec3>{
                {0.0, 0.0, 0.0},
                {1.0, 0.0, 0.0},
                {1.0, 1.0, 0.0},
                {0.0, 1.0, 0.0}},
            SimpleFluid::Arr<SimpleFluid::Arr<unsigned>>{
                {0, 1, 3}, {1, 2, 3}},
            SimpleFluid::ArrReal{0.0, 1.0})));
    meshes.push_back(std::make_shared<SimpleFluid::MeshHandle<Pack>>(
        SimpleFluid::test::make_unstructured_hex_line(2)));

    SimpleFluid::TimeStepperOptions time_options;
    time_options.time_step = 1.0e-2;
    time_options.steps = 1;
    time_options.kinematic_viscosity = 0.0;

    for (size_t mesh_index = 0; mesh_index < meshes.size(); ++mesh_index)
    {
        SCOPED_TRACE(mesh_index);
        const auto& mesh = meshes[mesh_index];

        TestFluidSolver solver(mesh, {}, time_options);
        EXPECT_EQ(solver.runtime_mesh_handle(), mesh);
        EXPECT_EQ(solver.pressure_mesh_handle(), mesh);
        EXPECT_EQ(solver.velocity_mesh_handle(), mesh);

        solver.run();
        EXPECT_EQ(solver.step_index(), 1);
        const auto step_timing = solver.solver_phase_timing(SimpleFluid::SolverPhase::Step);
        EXPECT_EQ(step_timing.calls, 1u);
        EXPECT_GE(step_timing.seconds, 0.0);
        EXPECT_EQ(solver.solver_phase_timing(SimpleFluid::SolverPhase::PressureVelocity).calls, 1u);
        EXPECT_GT(solver.solver_phase_timing(SimpleFluid::SolverPhase::Momentum).calls, 0u);
        EXPECT_GT(solver.solver_phase_timing(SimpleFluid::SolverPhase::PressureProjection).calls, 0u);
        EXPECT_TRUE(std::isfinite(solver.pressure().value(0)));
        const auto velocity = solver.velocity().value(0);
        EXPECT_TRUE(std::isfinite(velocity.x));
        EXPECT_TRUE(std::isfinite(velocity.y));
        EXPECT_TRUE(std::isfinite(velocity.z));

        const auto output_file = std::filesystem::temp_directory_path() /
                                 ("SimpleFluid_native_solver_" +
                                     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "_" +
                                     std::to_string(mesh_index) + ".vtu");
        solver.write_solution_vtu(output_file.string());
        EXPECT_TRUE(std::filesystem::exists(output_file));
        std::filesystem::remove(output_file);
    }
}

/** @brief Native handles execute the monolithic solver without conversion. */
TEST(FluidSolverTest, RunsCoupledKrylovOnNativeMeshHandle)
{
    using Cartesian = SimpleFluid::Meshes::OrthogonalCartesian3D;
    using Cylindrical = SimpleFluid::Meshes::OrthogonalCylindrial3D;
    using SemiStructured = SimpleFluid::Meshes::SemiStructuredXY_Z;

    std::vector<SimpleFluid::SP<const SimpleFluid::MeshHandle<Pack>>> meshes;
    meshes.push_back(std::make_shared<SimpleFluid::MeshHandle<Pack>>(std::make_shared<Cartesian>(
        SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{{0.0, 0.5, 1.0}, {0.0, 1.0}, {0.0, 1.0}}})));
    meshes.push_back(std::make_shared<SimpleFluid::MeshHandle<Pack>>(
        std::make_shared<Cylindrical>(SimpleFluid::Vec3D<SimpleFluid::ArrReal>{
            {{1.0, 2.0}, {0.0, std::numbers::pi, 2.0 * std::numbers::pi}, {0.0, 1.0}}})));
    meshes.push_back(std::make_shared<SimpleFluid::MeshHandle<Pack>>(std::make_shared<SemiStructured>(
        SimpleFluid::Arr<SemiStructured::Vec3>{{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 1.0, 0.0}, {0.0, 1.0, 0.0}},
        SimpleFluid::Arr<SimpleFluid::Arr<unsigned>>{{0, 1, 3}, {1, 2, 3}}, SimpleFluid::ArrReal{0.0, 1.0})));
    meshes.push_back(std::make_shared<SimpleFluid::MeshHandle<Pack>>(
        SimpleFluid::test::make_unstructured_hex_line(2)));

    SimpleFluid::TimeStepperOptions time_options;
    time_options.time_step = 1.0e-2;
    time_options.pressure_velocity_coupling = SimpleFluid::PressureVelocityCoupling::CoupledKrylov;

    for (size_t mesh_index = 0; mesh_index < meshes.size(); ++mesh_index)
    {
        SCOPED_TRACE(mesh_index);
        const auto& mesh = meshes[mesh_index];

        TestFluidSolver solver(mesh, {}, time_options);

        EXPECT_NO_THROW(solver.step());
        EXPECT_EQ(solver.step_index(), 1);
        for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
        {
            const auto cell_lid = static_cast<Pack::local_ordinal_type>(owned);
            EXPECT_TRUE(std::isfinite(solver.pressure().value(cell_lid)));
            const auto velocity = solver.velocity().value(cell_lid);
            EXPECT_TRUE(std::isfinite(velocity.x));
            EXPECT_TRUE(std::isfinite(velocity.y));
            EXPECT_TRUE(std::isfinite(velocity.z));
        }
        const auto flux_values = solver.final_face_fluxes().owned_read_view();
        double continuity_norm_squared = 0.0;
        double continuity_maximum = 0.0;
        for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
        {
            const auto cell = static_cast<Pack::local_ordinal_type>(owned);
            const auto balance = SimpleFluid::FVM::cell_flux_balance<Pack>(
                *mesh, solver.final_face_fluxes(), flux_values, cell);
            continuity_norm_squared += balance * balance;
            continuity_maximum =
                std::max(continuity_maximum, std::abs(balance));
        }
        EXPECT_NEAR(solver.last_volume_continuity_residuals().l2,
            std::sqrt(continuity_norm_squared), 1.0e-14);
        EXPECT_NEAR(solver.last_volume_continuity_residuals().maximum,
            continuity_maximum, 1.0e-14);
    }
}

/** @brief Native handles dispatch through their dedicated equation hook. */
TEST(FluidSolverTest, DispatchesNativeMomentumEquationHook)
{
    auto cartesian = std::make_shared<SimpleFluid::Meshes::OrthogonalCartesian3D>(
        SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{{0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0}}});
    auto mesh = std::make_shared<SimpleFluid::MeshHandle<Pack>>(cartesian);
    SimpleFluid::TimeStepperOptions time_options;
    time_options.time_step = 1.0e-2;
    NativeMomentumEquationHookFluidSolver solver(mesh, {}, time_options);

    solver.step();
    EXPECT_TRUE(solver.native_hook_called());
}

/**
 * @brief Verify transport and pressure policies are independently selectable.
 */
TEST(FluidSolverTest, ExposesIndependentLinearSolverPolicies)
{
    auto mesh = make_single_cell_mesh();

    SimpleFluid::LinearSolverOptions transport_options;
    transport_options.backend = SimpleFluid::LinearSolverBackend::BiCGStab;
    transport_options.preconditioner = SimpleFluid::LinearPreconditioner::ILU0;
    TestFluidSolver solver(mesh, {}, {}, transport_options);

    EXPECT_EQ(
        solver.linear_solver_options().backend,
        SimpleFluid::LinearSolverBackend::BiCGStab);
    EXPECT_EQ(
        solver.linear_solver_options().preconditioner,
        SimpleFluid::LinearPreconditioner::ILU0);
    EXPECT_EQ(
        solver.pressure_linear_solver_options().backend,
        SimpleFluid::LinearSolverBackend::BiCGStab);
    EXPECT_EQ(
        solver.pressure_linear_solver_options().preconditioner,
        SimpleFluid::LinearPreconditioner::MueLu);
    EXPECT_TRUE(
        solver.pressure_linear_solver_options().reuse_preconditioner);

    auto replacement_transport = solver.linear_solver_options();
    replacement_transport.backend =
        SimpleFluid::LinearSolverBackend::Gmres;
    replacement_transport.preconditioner =
        SimpleFluid::LinearPreconditioner::Jacobi;
    solver.set_linear_solver_options(replacement_transport);

    EXPECT_EQ(
        solver.linear_solver_options().backend,
        SimpleFluid::LinearSolverBackend::Gmres);
    EXPECT_EQ(
        solver.linear_solver_options().preconditioner,
        SimpleFluid::LinearPreconditioner::Jacobi);
    EXPECT_EQ(
        solver.pressure_linear_solver_options().preconditioner,
        SimpleFluid::LinearPreconditioner::MueLu);

    auto momentum = solver.linear_solver_options();
    momentum.backend = SimpleFluid::LinearSolverBackend::BiCGStab;
    momentum.preconditioner = SimpleFluid::LinearPreconditioner::ILU0;
    solver.set_momentum_linear_solver_options(momentum);
    EXPECT_EQ(solver.momentum_linear_solver_options().preconditioner, SimpleFluid::LinearPreconditioner::ILU0);
    EXPECT_EQ(solver.linear_solver_options().preconditioner, SimpleFluid::LinearPreconditioner::Jacobi);
    replacement_transport.tolerance = 1e-9;
    solver.set_linear_solver_options(replacement_transport);
    EXPECT_DOUBLE_EQ(solver.momentum_linear_solver_options().tolerance, momentum.tolerance);
    solver.clear_momentum_linear_solver_options();
    EXPECT_DOUBLE_EQ(solver.momentum_linear_solver_options().tolerance, 1e-9);

    auto replacement_pressure =
        solver.pressure_linear_solver_options();
    replacement_pressure.preconditioner =
        SimpleFluid::LinearPreconditioner::Jacobi;
    replacement_pressure.reuse_preconditioner = false;
    solver.set_pressure_linear_solver_options(replacement_pressure);

    EXPECT_EQ(
        solver.pressure_linear_solver_options().backend,
        SimpleFluid::LinearSolverBackend::BiCGStab);
    EXPECT_EQ(
        solver.pressure_linear_solver_options().preconditioner,
        SimpleFluid::LinearPreconditioner::Jacobi);
    EXPECT_FALSE(
        solver.pressure_linear_solver_options().reuse_preconditioner);
}

/**
 * @brief Verify that FluidSolver advances pressure and velocity over two
 *        time steps on a single-cell mesh with zero viscosity.
 */
TEST(FluidSolverTest, AdvancesPressureVelocityWithoutThermalFields)
{
    auto mesh = make_single_cell_mesh();

    SimpleFluid::TimeStepperOptions time_options;
    time_options.time_step = 0.1;
    time_options.steps = 2;
    time_options.kinematic_viscosity = 0.0;

    SimpleFluid::LinearSolverOptions linear_options;
    linear_options.tolerance = 1.0e-13;

    TestFluidSolver solver(
        mesh, {}, time_options, linear_options);
    EXPECT_TRUE(solver.pressure_preconditioner_reuse_enabled());
    solver.run();

    EXPECT_EQ(solver.step_index(), 2);
    EXPECT_NEAR(solver.time(), 0.2, 1.0e-14);
    EXPECT_NEAR(solver.pressure().value(0), 0.0, 1.0e-12);
    const auto velocity = solver.velocity().value(0);
    EXPECT_NEAR(velocity.x, 0.0, 1.0e-12);
    EXPECT_NEAR(velocity.y, 0.0, 1.0e-12);
    EXPECT_NEAR(velocity.z, 0.0, 1.0e-12);

    const auto residuals = solver.last_pressure_velocity_residuals();
    const auto statistics = solver.last_step_statistics();
    EXPECT_TRUE(statistics.converged);
    EXPECT_NEAR(statistics.momentum, residuals.momentum, 1.0e-12);
    EXPECT_NEAR(statistics.pressure, residuals.pressure, 1.0e-12);
    EXPECT_NEAR(statistics.continuity, residuals.continuity, 1.0e-12);
}

/**
 * @brief Confirm that the momentum predictor uses the previous pressure
 *        gradient, producing a linear velocity ramp on a two-cell mesh.
 */
TEST(FluidSolverTest, MomentumPredictorIncludesOldPressureGradient)
{
    auto mesh = make_two_cell_line_mesh();

    SimpleFluid::TimeStepperOptions time_options;
    time_options.time_step = 0.1;
    time_options.kinematic_viscosity = 0.0;

    SimpleFluid::BoundaryConditionSet bcs;
    bcs.pressure["xmin"] = {
        SimpleFluid::BoundaryConditionType::Neumann, -1.0};
    bcs.pressure["xmax"] = {
        SimpleFluid::BoundaryConditionType::Neumann, 1.0};
    TestFluidSolver solver(mesh, bcs, time_options);
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid =
            static_cast<Mesh::local_ordinal_type>(owned);
        solver.pressure().set_value(
            cell_lid, mesh->cell_centroid(cell_lid).x);
    }
    solver.pressure().sync_ghosts();

    const auto summary = solver.advance_momentum_once();

    EXPECT_TRUE(summary.converged);
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid =
            static_cast<Mesh::local_ordinal_type>(owned);
        const auto velocity = solver.velocity().value(cell_lid);
        EXPECT_NEAR(velocity.x, -time_options.time_step, 1.0e-12);
        EXPECT_NEAR(velocity.y, 0.0, 1.0e-12);
        EXPECT_NEAR(velocity.z, 0.0, 1.0e-12);
    }
}

/** @brief Verify segregated coupling modes enforce physical outlet pressure. */
TEST(FluidSolverTest,
     SegregatedModesHonorPhysicalDirichletPressureBoundary)
{
    for (const auto coupling : {
             SimpleFluid::PressureVelocityCoupling::SIMPLE,
             SimpleFluid::PressureVelocityCoupling::PISO,
             SimpleFluid::PressureVelocityCoupling::PIMPLE})
    {
        auto mesh = make_single_cell_mesh();
        SimpleFluid::BoundaryConditionSet bcs;
        bcs.pressure["xmax"] = {
            SimpleFluid::BoundaryConditionType::Dirichlet, 1000.0};
        bcs.velocity["xmax"] = {
            SimpleFluid::BoundaryConditionType::Neumann, {}};
        for (const auto* name :
             {"xmin", "ymin", "ymax", "zmin", "zmax"})
        {
            bcs.velocity[name] = {
                SimpleFluid::BoundaryConditionType::NoSlip, {}};
        }

        SimpleFluid::TimeStepperOptions time_options;
        time_options.time_step = 0.1;
        time_options.kinematic_viscosity = 0.0;
        time_options.pressure_velocity_coupling = coupling;
        time_options.n_pressure_correctors = 2;
        time_options.n_outer_correctors = 1;

        SimpleFluid::LinearSolverOptions linear_options;
        linear_options.tolerance = 1.0e-12;
        WaterPressureFluidSolver solver(
            mesh, bcs, time_options, linear_options);
        solver.step();

        EXPECT_NEAR(
            solver.pressure().value(0),
            1000.0,
            1.0e-8);
        const auto velocity = solver.velocity().value(0);
        EXPECT_NEAR(
            velocity.x, 0.0, 1.0e-10);
        EXPECT_NEAR(velocity.y, 0.0, 1.0e-12);
        EXPECT_NEAR(velocity.z, 0.0, 1.0e-12);
        const auto cache =
            SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
                solver.velocity().mesh_ptr(), bcs);
        SimpleFluid::ScalarFaceFieldStored<Pack> final_fluxes(
            solver.velocity().mesh_ptr(),
            "final_pressure_weighted_fluxes");
        SimpleFluid::FVM::pressure_weighted_face_fluxes(
            solver.velocity(),
            solver.pressure(),
            time_options.time_step / 1000.0,
            cache,
            bcs.pressure,
            final_fluxes);
        const auto final_imbalance = std::abs(
            SimpleFluid::FVM::cell_flux_balance<Pack>(
                solver.velocity().mesh(), final_fluxes, 0));
        EXPECT_NEAR(
            solver.last_pressure_velocity_residuals().continuity,
            final_imbalance,
            1.0e-12);
        EXPECT_TRUE(solver.last_step_statistics().converged);
    }
}

/** @brief Verify coupled Krylov enforces a Dirichlet pressure outlet. */
TEST(FluidSolverTest,
     CoupledKrylovHonorsDirichletPressureOutlet)
{
    auto mesh = make_single_cell_mesh();
    SimpleFluid::BoundaryConditionSet bcs;
    bcs.pressure["xmax"] = {
        SimpleFluid::BoundaryConditionType::Dirichlet, 1.0};
    bcs.velocity["xmax"] = {
        SimpleFluid::BoundaryConditionType::Neumann, {}};
    for (const auto* name :
         {"xmin", "ymin", "ymax", "zmin", "zmax"})
    {
        bcs.velocity[name] = {
            SimpleFluid::BoundaryConditionType::NoSlip, {}};
    }

    SimpleFluid::TimeStepperOptions time_options;
    time_options.time_step = 0.1;
    time_options.kinematic_viscosity = 0.0;
    time_options.pressure_velocity_coupling =
        SimpleFluid::PressureVelocityCoupling::CoupledKrylov;

    SimpleFluid::LinearSolverOptions linear_options;
    linear_options.tolerance = 1.0e-12;
    linear_options.max_iterations = 200;
    SimpleFluid::FluidSolver<Pack> solver(
        mesh, bcs, time_options, linear_options);
    solver.step();

    EXPECT_TRUE(solver.last_step_statistics().converged);
    EXPECT_NEAR(solver.pressure().value(0), 1.0, 1.0e-10);
    const auto velocity = solver.velocity().value(0);
    EXPECT_NEAR(velocity.x, 0.0, 1.0e-10);
    EXPECT_NEAR(velocity.y, 0.0, 1.0e-10);
    EXPECT_NEAR(velocity.z, 0.0, 1.0e-10);
    EXPECT_NEAR(
        solver.last_pressure_velocity_residuals().continuity,
        0.0,
        1.0e-10);
}

/**
 * @brief Check VTU pressure and velocity from owned storage with stale overlap copies.
 */
TEST(FluidSolverTest, WritesOnlyCoreFluidFields)
{
    auto mesh = make_two_cell_line_mesh();
    SimpleFluid::FluidSolver<Pack> solver(mesh, {});
    ASSERT_EQ(mesh->num_owned_cells(), 2u);
    constexpr std::array pressure{17.0, 24.0};
    constexpr std::array velocity{1.25, 2.5, 3.75, 4.5, 5.25, 6.75};
    solver.pressure().put_value(-1.0);
    solver.velocity().put_value({-2.0, -3.0, -4.0});
    for (Pack::local_ordinal_type cell = 0; cell < 2; ++cell)
    {
        const auto index = static_cast<std::size_t>(cell);
        const auto offset = 3 * index;
        solver.pressure().set_owned_value(cell, pressure[index]);
        solver.velocity().set_owned_value(cell, {velocity[offset], velocity[offset + 1], velocity[offset + 2]});
    }

    const auto unique_id =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const auto output_file =
        std::filesystem::temp_directory_path()
        / ("SimpleFluid_testFluidSolver_"
           + std::to_string(unique_id) + ".vtu");
    solver.write_solution_vtu(output_file.string());

    std::ifstream input(output_file, std::ios::binary);
    ASSERT_TRUE(input.good());
    const std::string contents(
        (std::istreambuf_iterator<char>(input)),
        std::istreambuf_iterator<char>());
    input.close();
    std::filesystem::remove(output_file);

    const std::string_view marker = "<AppendedData encoding=\"raw\">\n_";
    const auto appended = contents.find(marker);
    ASSERT_NE(appended, std::string::npos);
    const std::string_view metadata(contents.data(), appended);
    const std::string_view payload(contents.data() + appended + marker.size(),
                                   contents.size() - appended - marker.size());
    EXPECT_EQ(metadata.find("Name=\"temperature\""), std::string_view::npos);

    const auto expect_cell_data = [&](std::string_view declaration, const auto& expected)
    {
        SCOPED_TRACE(declaration);
        const auto start = metadata.find(declaration);
        ASSERT_NE(start, std::string_view::npos);
        const auto* offset_begin = metadata.data() + start + declaration.size();
        const auto* metadata_end = metadata.data() + metadata.size();
        std::size_t offset{};
        const auto [end, error] = std::from_chars(offset_begin, metadata_end, offset);
        ASSERT_EQ(error, std::errc{});
        ASSERT_NE(end, metadata_end);
        ASSERT_EQ(*end, '"');

        constexpr auto header_size = sizeof(std::uint64_t);
        const auto data_size = expected.size() * sizeof(double);
        ASSERT_LE(offset, payload.size());
        ASSERT_GE(payload.size() - offset, header_size + data_size);
        using SimpleFluid::test::read_little_endian;
        ASSERT_EQ(read_little_endian<std::uint64_t>(payload, offset), data_size);
        for (std::size_t i = 0; i < expected.size(); ++i)
            EXPECT_DOUBLE_EQ(read_little_endian<double>(payload, offset + header_size + i * sizeof(double)),
                             expected[i]);
    };
    expect_cell_data("type=\"Float64\" Name=\"pressure\" format=\"appended\" offset=\"", pressure);
    expect_cell_data("type=\"Float64\" Name=\"velocity\" NumberOfComponents=\"3\" format=\"appended\" offset=\"",
                     velocity);
    EXPECT_DOUBLE_EQ(solver.pressure().local_value(0), -1.0);
    EXPECT_DOUBLE_EQ(solver.velocity().local_value(0).x, -2.0);
}

/**
 * @brief Validate a single coupled-Krylov pressure-velocity step on a
 *        single-cell mesh with zero viscosity.
 */
TEST(FluidSolverTest, SupportsCoupledKrylovPressureVelocitySolve)
{
    auto mesh = make_single_cell_mesh();

    SimpleFluid::TimeStepperOptions time_options;
    time_options.time_step = 0.1;
    time_options.kinematic_viscosity = 0.0;
    time_options.pressure_velocity_coupling =
        SimpleFluid::PressureVelocityCoupling::CoupledKrylov;

    SimpleFluid::FluidSolver<Pack> solver(mesh, {}, time_options);
    solver.step();

    EXPECT_EQ(solver.step_index(), 1);
    EXPECT_TRUE(solver.last_step_statistics().converged);
    EXPECT_EQ(solver.last_step_statistics().nonlinear_iterations, 1);
    EXPECT_TRUE(std::isfinite(
        solver.last_pressure_velocity_residuals().continuity));
}
