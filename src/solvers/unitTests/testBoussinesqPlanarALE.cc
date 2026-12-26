/**
 * @file testBoussinesqPlanarALE.cc
 * @brief Solver-level acceptance and rollback tests for constrained planar ALE.
 */

#include "solvers/unitTests/CoupledBackendTestSupport.hh"
#include <gtest/gtest.h>
#include <sstream>

#include "ALESpeciesDenseOracle.hh"
#include "GeneralGasModelTestSupport.hh"
#include "ReactingMixtureTestSupport.hh"
#include "SurfaceGasFixtureSupport.hh"
#include "equations/BoussinesqEqmomOptions.hh"
#include "equations/EqmomBubbleInteractions.hh"
#include "equations/details/PreparedEqmomEvents.hh"
#include "geometry/MeshReorderingFactory.hh"
#include "geometry/mesh/OrthogonalCartesian3D.hh"
#include "geometry/mesh/OrthogonalCylindrial3D.hh"
#include "geometry/mesh/SemiStructuredXY_Z.hh"
#include "solvers/BoussinesqSolver.hh"
#include "solvers/LowMachMixtureSolver.hh"
#include "solvers/MultiphysicsSolverCoupler.hh"
#include "solvers/ScalarVoidFractionDriver.hh"
#include "solvers/details/ALESpeciesVisit.hh"
#include "solvers/details/coupling/ALEThermalPredictor.hh"
#include "solvers/unitTests/EqmomNativeBeta1Fixtures.hh"
#include "solvers/unitTests/EqmomNodeTestSupport.hh"
#include "utils/testing_environment.hh"
#include <chrono>
#include <thread>

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numbers>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{

using Pack = SimpleFluid::TpetraTypes<>;
using Handle = SimpleFluid::MeshHandle<Pack>;
using BaseSolver = SimpleFluid::BoussinesqSolver<Pack>;
class Solver final : public BaseSolver
{
public:
    using BaseSolver::BaseSolver;

    SimpleFluid::BoundaryConditionType cached_velocity_boundary_type(const std::string& name)
    {
        return SimpleFluid::FluidSolver<Pack>::native_velocity_boundary_cache().type_by_name.at(name);
    }

    const canonical_velocity_boundary_cache_type& cached_velocity_boundary_cache()
    {
        return SimpleFluid::FluidSolver<Pack>::native_velocity_boundary_cache();
    }

    auto& mutable_pressure_corrected_face_fluxes() { return SimpleFluid::FluidSolver<Pack>::projected_face_fluxes(); }

    auto solution_topology() const { return SimpleFluid::FluidSolver<Pack>::fluid_solution_writer().topology_handle(); }
};
using ScalarField = SimpleFluid::ScalarCellFieldStored<Pack>;
using FaceFlux = SimpleFluid::ScalarFaceFieldStored<Pack>;
using FaceVelocity = SimpleFluid::VectorFaceFieldStored<Pack>;
using Source = SimpleFluid::VolumetricScalarSource<Pack, Handle>;
using Coupling = SimpleFluid::PressureVelocityCoupling;
namespace SurfaceGas = SimpleFluid::Testing::SurfaceGas;

class PlanarALETestEnvironment : public utils_test::KokkosEnvironment
{
public:
    void SetUp() override
    {
#ifdef HAVE_TEUCHOS_MPI
        int initialized = 0;
        MPI_Initialized(&initialized);
        // The prepared-preview test requires FUNNELED in serial and under mpiexec.
        if (!initialized)
        {
            utils_test::configure_openmpi_local_test_backend();
            int level = MPI_THREAD_SINGLE;
            ASSERT_EQ(MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &level), MPI_SUCCESS);
            owns_mpi_ = true;
            ASSERT_GE(level, MPI_THREAD_FUNNELED);
        }
#endif
        utils_test::KokkosEnvironment::SetUp();
    }

    void TearDown() override
    {
        utils_test::KokkosEnvironment::TearDown();
#ifdef HAVE_TEUCHOS_MPI
        if (owns_mpi_)
            MPI_Finalize();
#endif
    }

private:
    bool owns_mpi_ = false;
};
testing::Environment* const kokkos_environment = testing::AddGlobalTestEnvironment(new PlanarALETestEnvironment);

/** Build a unit-area, two-cell vertical column on the default communicator. */
SimpleFluid::SP<Handle> make_column()
{
    auto geometry = std::make_shared<SimpleFluid::Meshes::OrthogonalCartesian3D>(
        SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{{0.0, 1.0}, {0.0, 1.0}, {0.0, 0.5, 1.0}}});
    return std::make_shared<Handle>(std::move(geometry));
}

SimpleFluid::BoundaryConditionSet planar_boundaries()
{
    SimpleFluid::BoundaryConditionSet boundaries;
    for (const auto* name : {"xmin", "xmax", "ymin", "ymax", "zmin", "zmax"})
    {
        boundaries.temperature[name] = {SimpleFluid::BoundaryConditionType::Neumann, 0.0};
        boundaries.velocity[name] = {SimpleFluid::BoundaryConditionType::NoSlip, {}};
        boundaries.pressure[name] = {SimpleFluid::BoundaryConditionType::Neumann, 0.0};
    }
    boundaries.velocity["zmax"] = {SimpleFluid::BoundaryConditionType::Slip, {}};
    boundaries.pressure["zmax"] = {SimpleFluid::BoundaryConditionType::Dirichlet, 0.0};
    return boundaries;
}

SimpleFluid::TimeStepperOptions time_options(Coupling coupling)
{
    SimpleFluid::TimeStepperOptions options;
    options.time_step = 1.0e-2;
    options.steps = 1;
    options.thermal_diffusivity = 0.0;
    options.kinematic_viscosity = 0.0;
    options.thermal_expansion = 0.0;
    options.gravity_x = 0.0;
    options.gravity_y = 0.0;
    options.gravity_z = 0.0;
    options.reference_temperature = 300.0;
    options.pressure_velocity_coupling = coupling;
    options.n_pressure_correctors = 2;
    options.n_outer_correctors = 2;
    return options;
}

SimpleFluid::BoussinesqModelOptions physical_options()
{
    SimpleFluid::BoussinesqModelOptions options;
    options.reference_density = 10.0;
    options.density = 10.0;
    options.specific_heat_capacity = 2.0;
    options.dynamic_viscosity = 1.0e-2;
    options.thermal_conductivity = 0.0;
    return options;
}

SimpleFluid::MaterialFeedbackOptions material_feedback_options()
{
    SimpleFluid::MaterialFeedbackOptions options;
    options.density_mode = SimpleFluid::DensityFeedbackMode::BoussinesqTemperatureOnly;
    options.reference_density = 10.0;
    options.liquid_density = 10.0;
    options.gas_density = 1.0;
    options.reference_temperature = 300.0;
    options.thermal_expansion = 1.0e-3;
    options.reference_dynamic_viscosity = 1.0e-2;
    options.min_density = 1.0;
    return options;
}

SimpleFluid::FreeSurfaceOptions free_surface_options(int maximum_correctors)
{
    SimpleFluid::FreeSurfaceOptions options;
    options.enabled = true;
    options.mode = SimpleFluid::FreeSurfaceMode::PlanarALE;
    options.gravity_axis = SimpleFluid::Dimension::Z;
    options.range_policy = SimpleFluid::FreeSurfaceRangePolicy::Error;
    options.initial_liquid_volume = 1.0;
    options.vessel.mode = SimpleFluid::VesselVolumeMapMode::ConstantArea;
    options.vessel.bottom_elevation = 0.0;
    options.vessel.top_elevation = 2.0;
    options.vessel.cross_section_area = 1.0;
    options.vessel.total_internal_volume = 2.0;
    options.liquid_mass.mode = SimpleFluid::LiquidVolumeMode::CellMassInventory;
    options.liquid_mass.depletion_policy = SimpleFluid::FreeSurfaceRangePolicy::Error;
    options.headspace.mode = SimpleFluid::HeadspaceMode::Vented;
    options.headspace.ambient_pressure = 101325.0;
    options.headspace.initial_pressure = 101325.0;
    options.headspace.initial_temperature = 300.0;
    options.ale.top_boundary = "zmax";
    options.ale.maximum_correctors = maximum_correctors;
    options.ale.level_absolute_tolerance = 1.0e-13;
    options.ale.level_relative_tolerance = 0.0;
    options.ale.relaxation = 1.0;
    return options;
}

SimpleFluid::ReactingGasOptions gas_options(const ScalarField* prescribed = nullptr)
{
    auto options = SurfaceGas::options({}, prescribed ? SurfaceGas::prescribed_power(prescribed) : SurfaceGas::Power{});
    options.pressure_mode = SimpleFluid::ReactingPressureMode::Constant;
    options.rise_velocity_mode = SimpleFluid::BubbleRiseVelocityMode::ZeroSlip;
    options.free_surface_patches = {"zmax"};
    return options;
}

struct ConfiguredCase
{
    SimpleFluid::SP<Handle> mesh;
    std::shared_ptr<Solver> solver;
    std::unique_ptr<SimpleFluid::MultiphysicsSolverCoupler<Pack>> coupling;
    Source* heat_source = nullptr;
};

ConfiguredCase make_case(Coupling coupling, double power_density, int maximum_correctors, bool include_gas = false,
    double bubble_slip_velocity = 0.0, bool zero_gas_tolerance = false,
    SimpleFluid::ReactingPressureMode pressure_mode = SimpleFluid::ReactingPressureMode::Constant,
    bool use_celata_slip = false,
    SimpleFluid::CoupledOperatorBackend backend = SimpleFluid::CoupledOperatorBackend::Assembled,
    SimpleFluid::CoupledWorkspacePolicy workspace = SimpleFluid::CoupledWorkspacePolicy::CachedProducts,
    SimpleFluid::FVM::CellGradientScheme gradient = SimpleFluid::FVM::CellGradientScheme::LeastSquares,
    bool track_donor = false,
    SimpleFluid::BubbleMassTransferMode mass_transfer_mode = SimpleFluid::BubbleMassTransferMode::Hughmark)
{
    auto mesh = make_column();
    SimpleFluid::LinearSolverOptions linear_options;
    linear_options.tolerance = 1.0e-13;
    linear_options.max_iterations = 500;
    auto options = time_options(coupling);
    options.coupled_operator_backend = backend;
    options.coupled_workspace_policy = workspace;
    options.pressure_gradient_scheme = gradient;
    auto solver = std::make_shared<Solver>(mesh, planar_boundaries(), options, linear_options, physical_options());
    auto solver_coupling = std::make_unique<SimpleFluid::MultiphysicsSolverCoupler<Pack>>(solver);

    solver_coupling->configure_material_feedback(material_feedback_options());
    auto* heat_source = &solver->add_temperature_source("planar_ale_heat", power_density);
    if (include_gas)
    {
        solver_coupling->add_prescribed_heat_source().initialize_constant(0.0);
        auto gas = gas_options(&solver_coupling->find_prescribed_heat_source()->field());
        gas.pressure_mode = pressure_mode;
        gas.mass_transfer_mode = mass_transfer_mode;
        if (bubble_slip_velocity > 0.0)
        {
            gas.rise_velocity_mode = SimpleFluid::BubbleRiseVelocityMode::ConstantSlip;
            gas.constant_slip_velocity = bubble_slip_velocity;
        }
        if (use_celata_slip)
        {
            gas.rise_velocity_mode = SimpleFluid::BubbleRiseVelocityMode::Celata2007;
        }
        auto& gas_model = solver_coupling->configure_reacting_gas(gas);
        (void) gas_model;
        (void) track_donor; // Typed histories retain actual finite inventories, never a fabricated deficit.
    }
    solver_coupling->initialize_linear_temperature({0.0, 0.0, 1.0}, 300.0, 300.0);
    auto surface_options = free_surface_options(maximum_correctors);
    if (zero_gas_tolerance)
    {
        surface_options.coupling.gas_absolute_tolerance = 0.0;
        surface_options.coupling.gas_relative_tolerance = 0.0;
    }
    if (solver_coupling->configure_free_surface(surface_options) == nullptr)
    {
        throw std::logic_error("The planar-ALE test fixture did not create a free-surface model.");
    }
    return {std::move(mesh), std::move(solver), std::move(solver_coupling), heat_source};
}

template<class Mutator> void expect_free_surface_option_rejected(Mutator&& mutator)
{
    auto mesh = make_column();
    auto solver = std::make_shared<Solver>(mesh, planar_boundaries(), time_options(Coupling::PISO),
        SimpleFluid::LinearSolverOptions{}, physical_options());
    auto solver_coupling = std::make_unique<SimpleFluid::MultiphysicsSolverCoupler<Pack>>(solver);
    solver_coupling->configure_material_feedback(material_feedback_options());
    solver_coupling->initialize_linear_temperature({0.0, 0.0, 1.0}, 300.0, 300.0);
    auto options = free_surface_options(4);
    std::forward<Mutator>(mutator)(options);
    EXPECT_THROW(static_cast<void>(solver_coupling->configure_free_surface(options)), std::invalid_argument);
    EXPECT_FALSE(solver_coupling->planar_ale_enabled());
    EXPECT_EQ(solver_coupling->find_free_surface_model(), nullptr);
}

template<class Configure> void expect_active_model_rejected(Configure&& configure)
{
    auto mesh = make_column();
    auto solver = std::make_shared<Solver>(mesh, planar_boundaries(), time_options(Coupling::PISO),
        SimpleFluid::LinearSolverOptions{}, physical_options());
    auto solver_coupling = std::make_unique<SimpleFluid::MultiphysicsSolverCoupler<Pack>>(solver);
    solver_coupling->configure_material_feedback(material_feedback_options());
    std::forward<Configure>(configure)(*solver_coupling);
    solver_coupling->initialize_linear_temperature({0.0, 0.0, 1.0}, 300.0, 300.0);
    EXPECT_THROW(
        static_cast<void>(solver_coupling->configure_free_surface(free_surface_options(4))), std::invalid_argument);
    EXPECT_FALSE(solver_coupling->planar_ale_enabled());
    EXPECT_EQ(solver_coupling->find_free_surface_model(), nullptr);
}

double global_mesh_volume(const Handle& mesh)
{
    double local_volume = 0.0;
    for (size_t owned = 0; owned < mesh.num_owned_cells(); ++owned)
    {
        local_volume += mesh.cell_volume(static_cast<Pack::local_ordinal_type>(owned));
    }
    double global_volume = 0.0;
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_volume, &global_volume);
    return global_volume;
}

double top_elevation(const Handle& mesh)
{
    double local_top = -std::numeric_limits<double>::infinity();
    int local_faces = 0;
    for (const auto& [batch_id, batch] : mesh.boundary_batches())
    {
        if (mesh.boundary_batch_name(batch_id) != "zmax")
        {
            continue;
        }
        for (const auto face_lid : batch.face_lids)
        {
            if (mesh.is_owned_face(face_lid))
            {
                local_top = std::max(local_top, mesh.face_centroid(face_lid).z);
                ++local_faces;
            }
        }
    }
    double global_top = local_top;
    int global_faces = 0;
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_top, &global_top);
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_faces, &global_faces);
    if (global_faces == 0 || !std::isfinite(global_top))
    {
        throw std::logic_error("The planar-ALE test mesh has no owned zmax face.");
    }
    return global_top;
}

void expect_zero_relative_top_flux(const ConfiguredCase& state)
{
    const auto& flux = state.coupling->mesh_relative_face_fluxes();
    double local_maximum = 0.0;
    int local_faces = 0;
    for (const auto& [batch_id, batch] : state.mesh->boundary_batches())
    {
        if (state.mesh->boundary_batch_name(batch_id) != "zmax")
        {
            continue;
        }
        for (const auto face_lid : batch.face_lids)
        {
            if (flux.is_owned_face(face_lid))
            {
                local_maximum = std::max(local_maximum, std::abs(flux.value(face_lid)));
                ++local_faces;
            }
        }
    }
    double global_maximum = 0.0;
    int global_faces = 0;
    Teuchos::reduceAll(
        *state.mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_maximum, &global_maximum);
    Teuchos::reduceAll(*state.mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_faces, &global_faces);
    EXPECT_GT(global_faces, 0);
    EXPECT_NEAR(global_maximum, 0.0, 1.0e-14);
}

double independent_maximum_courant_number(const ConfiguredCase& state, const FaceFlux& flux)
{
    double local_maximum = 0.0;
    for (size_t owned = 0; owned < state.mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(owned);
        double absolute_flux_sum = 0.0;
        for (const auto face_lid : state.mesh->faces(cell))
        {
            absolute_flux_sum += std::abs(flux.local_value(face_lid));
        }
        local_maximum = std::max(
            local_maximum, 0.5 * state.solver->time_step() * absolute_flux_sum / state.mesh->cell_volume(cell));
    }
    double global_maximum = 0.0;
    Teuchos::reduceAll(
        *state.mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_maximum, &global_maximum);
    return global_maximum;
}

void record_ale_residuals(const SimpleFluid::MultiphysicsSolverCoupler<Pack>::PlanarALEStepDiagnostics& diagnostics)
{
    testing::Test::RecordProperty("gcl_max_m3_per_s", diagnostics.maximum_gcl_residual);
    testing::Test::RecordProperty("continuity_max_m3_per_s", diagnostics.continuity.maximum);
    testing::Test::RecordProperty("liquid_mass_residual_kg", diagnostics.liquid_mass_residual);
    testing::Test::RecordProperty("gas_inventory_residual_mol", diagnostics.gas_inventory_residual);
    testing::Test::RecordProperty("mesh_pool_mismatch_m3", diagnostics.mesh_vessel_mismatch);
    testing::Test::RecordProperty(
        "source_pool_closure_m3_per_s", diagnostics.volume_source.source_pool_closure_residual);
    testing::Test::RecordProperty("energy_residual_j", diagnostics.energy_residual);
}

struct GeometrySnapshot
{
    std::uint64_t epoch = 0;
    std::vector<double> cell_volumes;
    std::vector<Handle::Vec3> cell_centroids;
    std::vector<Handle::Vec3> face_centroids;
};

GeometrySnapshot capture_geometry(const Handle& mesh)
{
    GeometrySnapshot result;
    result.epoch = mesh.geometry_epoch();
    result.cell_volumes.reserve(mesh.num_local_cells());
    result.cell_centroids.reserve(mesh.num_local_cells());
    result.face_centroids.reserve(mesh.num_faces());
    for (size_t local = 0; local < mesh.num_local_cells(); ++local)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(local);
        result.cell_volumes.push_back(mesh.cell_volume(cell));
        result.cell_centroids.push_back(mesh.cell_centroid(cell));
    }
    for (size_t local = 0; local < mesh.num_faces(); ++local)
    {
        result.face_centroids.push_back(mesh.face_centroid(static_cast<Pack::local_ordinal_type>(local)));
    }
    return result;
}

void expect_geometry_restored(const Handle& mesh, const GeometrySnapshot& expected)
{
    EXPECT_GT(mesh.geometry_epoch(), expected.epoch);
    ASSERT_EQ(mesh.num_local_cells(), expected.cell_volumes.size());
    ASSERT_EQ(mesh.num_faces(), expected.face_centroids.size());
    for (size_t local = 0; local < mesh.num_local_cells(); ++local)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(local);
        EXPECT_DOUBLE_EQ(mesh.cell_volume(cell), expected.cell_volumes[local]);
        const auto centroid = mesh.cell_centroid(cell);
        EXPECT_DOUBLE_EQ(centroid.x, expected.cell_centroids[local].x);
        EXPECT_DOUBLE_EQ(centroid.y, expected.cell_centroids[local].y);
        EXPECT_DOUBLE_EQ(centroid.z, expected.cell_centroids[local].z);
    }
    for (size_t local = 0; local < mesh.num_faces(); ++local)
    {
        const auto centroid = mesh.face_centroid(static_cast<Pack::local_ordinal_type>(local));
        EXPECT_DOUBLE_EQ(centroid.x, expected.face_centroids[local].x);
        EXPECT_DOUBLE_EQ(centroid.y, expected.face_centroids[local].y);
        EXPECT_DOUBLE_EQ(centroid.z, expected.face_centroids[local].z);
    }
}

struct PrimarySnapshot
{
    std::vector<double> temperature;
    std::vector<double> pressure;
    std::vector<Handle::Vec3> velocity;
};

PrimarySnapshot capture_primary(const Solver& solver)
{
    PrimarySnapshot result;
    const auto owned_cells = solver.temperature().num_owned_cells();
    result.temperature.reserve(owned_cells);
    result.pressure.reserve(owned_cells);
    result.velocity.reserve(owned_cells);
    for (size_t owned = 0; owned < owned_cells; ++owned)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(owned);
        result.temperature.push_back(solver.temperature().value(cell));
        result.pressure.push_back(solver.pressure().value(cell));
        result.velocity.push_back(solver.velocity().value(cell));
    }
    return result;
}

void expect_primary_restored(const Solver& solver, const PrimarySnapshot& expected)
{
    ASSERT_EQ(solver.temperature().num_owned_cells(), expected.temperature.size());
    for (size_t owned = 0; owned < expected.temperature.size(); ++owned)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(owned);
        EXPECT_DOUBLE_EQ(solver.temperature().value(cell), expected.temperature[owned]);
        EXPECT_DOUBLE_EQ(solver.pressure().value(cell), expected.pressure[owned]);
        const auto velocity = solver.velocity().value(cell);
        EXPECT_DOUBLE_EQ(velocity.x, expected.velocity[owned].x);
        EXPECT_DOUBLE_EQ(velocity.y, expected.velocity[owned].y);
        EXPECT_DOUBLE_EQ(velocity.z, expected.velocity[owned].z);
    }
}

using FieldValues = std::map<std::string, std::vector<double>>;

std::vector<double> capture_owned_values(const ScalarField& field)
{
    std::vector<double> result;
    result.reserve(field.num_owned_cells());
    for (size_t owned = 0; owned < field.num_owned_cells(); ++owned)
    {
        result.push_back(field.value(static_cast<Pack::local_ordinal_type>(owned)));
    }
    return result;
}

void expect_owned_values(const ScalarField& field, const std::vector<double>& expected)
{
    ASSERT_EQ(field.num_owned_cells(), expected.size());
    for (size_t owned = 0; owned < expected.size(); ++owned)
    {
        EXPECT_DOUBLE_EQ(field.value(static_cast<Pack::local_ordinal_type>(owned)), expected[owned]);
    }
}

struct FaceValues
{
    std::vector<Pack::local_ordinal_type> local_ids;
    std::vector<double> values;
    bool operator==(const FaceValues&) const = default;
};

FaceValues capture_owned_face_values(const Solver::face_flux_field_type& field)
{
    FaceValues result;
    for (const auto face_lid : field.owned_face_ids())
    {
        result.local_ids.push_back(face_lid);
        result.values.push_back(field.value(face_lid));
    }
    return result;
}

void expect_owned_face_values(const Solver::face_flux_field_type& field, const FaceValues& expected)
{
    ASSERT_EQ(field.owned_face_ids().size(), expected.local_ids.size());
    ASSERT_EQ(expected.local_ids.size(), expected.values.size());
    for (size_t index = 0; index < expected.local_ids.size(); ++index)
    {
        EXPECT_DOUBLE_EQ(field.value(expected.local_ids[index]), expected.values[index]);
    }
}

FieldValues capture_gas_fields(const SimpleFluid::MultiphysicsSolverCoupler<Pack>::reacting_gas_model_type& gas)
{
    FieldValues result;
    for (const auto& [name, field] : gas.output_fields())
    {
        auto& values = result[name];
        values.reserve(field->num_owned_cells());
        for (size_t owned = 0; owned < field->num_owned_cells(); ++owned)
        {
            values.push_back(field->value(static_cast<Pack::local_ordinal_type>(owned)));
        }
    }
    return result;
}

void expect_gas_fields_restored(
    const SimpleFluid::MultiphysicsSolverCoupler<Pack>::reacting_gas_model_type& gas, const FieldValues& expected)
{
    const auto actual = capture_gas_fields(gas);
    ASSERT_EQ(actual.size(), expected.size());
    for (const auto& [name, values] : expected)
    {
        const auto found = actual.find(name);
        ASSERT_NE(found, actual.end()) << name;
        ASSERT_EQ(found->second.size(), values.size()) << name;
        for (size_t index = 0; index < values.size(); ++index)
        {
            EXPECT_DOUBLE_EQ(found->second[index], values[index]) << name;
        }
    }
}

const char* coupling_name(const testing::TestParamInfo<Coupling>& parameter)
{
    switch (parameter.param)
    {
        case Coupling::SIMPLE:
            return "SIMPLE";
        case Coupling::PISO:
            return "PISO";
        case Coupling::PIMPLE:
            return "PIMPLE";
        case Coupling::CoupledKrylov:
            return "CoupledKrylov";
    }
    return "Unknown";
}

class BoussinesqPlanarALECouplingTest : public testing::TestWithParam<Coupling>
{
};

TEST_P(BoussinesqPlanarALECouplingTest, AcceptsStationaryStepWithoutChangingExtensiveState)
{
    auto state = make_case(GetParam(), 0.0, 3);
    const auto initial_epoch = state.mesh->geometry_epoch();
    const auto initial_volume = global_mesh_volume(*state.mesh);
    const auto initial_top = top_elevation(*state.mesh);
    const auto initial_mass = state.coupling->liquid_mass_inventory().totalMass();
    const auto initial_history = state.coupling->free_surface_history().size();

    ASSERT_TRUE(state.coupling->planar_ale_enabled());
    ASSERT_NO_THROW(state.coupling->step());

    EXPECT_EQ(state.solver->step_index(), 1);
    EXPECT_NEAR(state.solver->time(), 1.0e-2, 1.0e-15);
    EXPECT_EQ(state.coupling->free_surface_history().size(), initial_history + 1);
    EXPECT_GT(state.mesh->geometry_epoch(), initial_epoch);
    EXPECT_DOUBLE_EQ(global_mesh_volume(*state.mesh), initial_volume);
    EXPECT_DOUBLE_EQ(top_elevation(*state.mesh), initial_top);
    EXPECT_DOUBLE_EQ(state.coupling->liquid_mass_inventory().totalMass(), initial_mass);
    EXPECT_DOUBLE_EQ(state.coupling->free_surface_diagnostics().pool_level, initial_top);
    EXPECT_DOUBLE_EQ(state.coupling->free_surface_diagnostics().pool_volume, initial_volume);
    EXPECT_TRUE(state.solver->last_step_statistics().converged);
    EXPECT_LE(state.solver->last_volume_continuity_residuals().maximum, 1.0e-12);

    const auto& diagnostics = state.coupling->planar_ale_diagnostics();
    EXPECT_TRUE(diagnostics.initialized);
    EXPECT_EQ(diagnostics.outer_correctors, 1);
    EXPECT_DOUBLE_EQ(diagnostics.old_mesh_volume, initial_volume);
    EXPECT_DOUBLE_EQ(diagnostics.new_mesh_volume, initial_volume);
    EXPECT_NEAR(diagnostics.maximum_gcl_residual, 0.0, 1.0e-14);
    EXPECT_NEAR(diagnostics.volume_source.source_pool_closure_residual, 0.0, 1.0e-14);
    expect_zero_relative_top_flux(state);
}

TEST_P(BoussinesqPlanarALECouplingTest, AppliesOneNonzeroThermalVolumeTargetInEveryCouplingAlgorithm)
{
    auto state = make_case(GetParam(), 1.0e-4, 8);

    ASSERT_NO_THROW(state.coupling->step());

    const auto surface = state.coupling->free_surface_diagnostics();
    const auto& diagnostics = state.coupling->planar_ale_diagnostics();
    record_ale_residuals(diagnostics);
    EXPECT_GT(diagnostics.volume_source.global_material_source, 0.0);
    EXPECT_NEAR(global_mesh_volume(*state.mesh), surface.pool_volume, 2.0e-12);
    EXPECT_NEAR(top_elevation(*state.mesh), surface.pool_level, 2.0e-12);
    EXPECT_NEAR(diagnostics.volume_source.source_pool_closure_residual, 0.0, 1.0e-10);
    EXPECT_LE(diagnostics.continuity.maximum, 3.0e-10);
    EXPECT_NEAR(diagnostics.liquid_mass_residual, 0.0, 1.0e-12);
    expect_zero_relative_top_flux(state);
}

TEST_P(BoussinesqPlanarALECouplingTest, PreservesTangentialFlowAtMovingSlipTop)
{
    auto state = make_case(GetParam(), 1.0e-4, 8);
    for (size_t owned = 0; owned < state.mesh->num_owned_cells(); ++owned)
    {
        state.solver->velocity().set_owned_value(
            static_cast<Pack::local_ordinal_type>(owned), SimpleFluid::vec3<double>{0.2, -0.1, 0.0});
    }
    state.solver->velocity().sync_ghosts();
    const auto old_top = top_elevation(*state.mesh);

    ASSERT_NO_THROW(state.coupling->step());
    ASSERT_GT(top_elevation(*state.mesh), old_top);
    ASSERT_EQ(state.solver->cached_velocity_boundary_type("zmax"), SimpleFluid::BoundaryConditionType::Slip);

    FaceVelocity face_velocity(state.mesh, "accepted_moving_slip_face_velocity");
    SimpleFluid::FVM::face_velocities(
        state.solver->velocity(), state.solver->cached_velocity_boundary_cache(), face_velocity);
    double local_maximum_tangential_speed = 0.0;
    int local_faces = 0;
    for (const auto& [batch_id, batch] : state.mesh->boundary_batches())
    {
        if (state.mesh->boundary_batch_name(batch_id) != "zmax")
        {
            continue;
        }
        for (const auto face_lid : batch.face_lids)
        {
            if (!face_velocity.is_owned_face(face_lid))
            {
                continue;
            }
            ++local_faces;
            const auto owner = state.mesh->owner_cell(face_lid);
            const auto normal = state.mesh->face_normal_outward(face_lid, owner);
            const auto owner_velocity = state.solver->velocity().local_value(owner);
            const auto expected = owner_velocity - normal * owner_velocity.dot(normal);
            const auto actual = face_velocity.value(face_lid);
            EXPECT_NEAR(actual.x, expected.x, 1.0e-14);
            EXPECT_NEAR(actual.y, expected.y, 1.0e-14);
            EXPECT_NEAR(actual.z, expected.z, 1.0e-14);
            EXPECT_NEAR(actual.dot(normal), 0.0, 1.0e-14);
            local_maximum_tangential_speed = std::max(local_maximum_tangential_speed, actual.norm());
        }
    }
    double global_maximum_tangential_speed = 0.0;
    int global_faces = 0;
    Teuchos::reduceAll(*state.mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1,
        &local_maximum_tangential_speed, &global_maximum_tangential_speed);
    Teuchos::reduceAll(*state.mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_faces, &global_faces);
    EXPECT_GT(global_faces, 0);
    EXPECT_GT(global_maximum_tangential_speed, 0.1);
    expect_zero_relative_top_flux(state);
}

TEST_P(BoussinesqPlanarALECouplingTest, CourantUsesMeshRelativeTransportFluxWithZeroRelativeTopFlux)
{
    auto state = make_case(GetParam(), 0.1, 8);
    const auto old_top = top_elevation(*state.mesh);
    ASSERT_NO_THROW(state.coupling->step());
    ASSERT_GT(top_elevation(*state.mesh), old_top);
    expect_zero_relative_top_flux(state);

    const auto relative_courant =
        independent_maximum_courant_number(state, state.coupling->mesh_relative_face_fluxes());
    const auto absolute_courant =
        independent_maximum_courant_number(state, state.solver->pressure_corrected_face_fluxes());
    ASSERT_GT(absolute_courant, 1.0e-9);
    EXPECT_LT(relative_courant, 1.0e-11);
    EXPECT_LT(relative_courant, absolute_courant * 1.0e-3);
    EXPECT_NEAR(state.coupling->maximum_courant_number(), relative_courant, 1.0e-15);

    const auto& base_solver = static_cast<const SimpleFluid::FluidSolver<Pack>&>(*state.solver);
    // The core keeps its standalone absolute-flux diagnostic; ALE diagnostics belong to the external controller.
    EXPECT_NEAR(base_solver.maximum_courant_number(), absolute_courant, 1.0e-15);
}

TEST_P(BoussinesqPlanarALECouplingTest, FinalDiagnosticsRetainAcceptedAleGeometryStorageAndSources)
{
    auto state = make_case(GetParam(), 1.0e-4, 8);
    state.solver->enable_diagnostic_history();
    ASSERT_NO_THROW(state.coupling->step());
    SimpleFluid::SolverDiagnosticsOptions options;
    options.include_cell_data = true;
    options.include_face_data = true;
    const auto before_time = state.solver->time();
    const auto before_step = state.solver->step_index();
    const auto report = state.solver->evaluate_diagnostics(options);
    const auto repeated = state.solver->evaluate_diagnostics(options);
    EXPECT_EQ(report.geometry_kind, "frozen_ALE_geometry");
    ASSERT_TRUE(report.gcl_max.has_value());
    EXPECT_LT(*report.gcl_max, 1e-10);
    ASSERT_TRUE(report.temperature_storage.has_value());
    ASSERT_TRUE(report.temperature_total.has_value());
    EXPECT_GT(report.relative_face_flux.size(), 0u);
    for (size_t component = 0; component < 3; ++component)
    {
        ASSERT_TRUE(report.momentum_storage[component].has_value());
        ASSERT_TRUE(report.momentum_total[component].has_value());
        for (size_t i = 0; i < report.cell_volume.size(); ++i)
            EXPECT_NEAR(report.momentum_total[component]->integrated[i],
                report.momentum[component].integrated[i] + report.momentum_storage[component]->integrated[i], 1e-12);
    }
    for (size_t i = 0; i < report.cell_volume.size(); ++i)
        EXPECT_NEAR(report.temperature_total->integrated[i],
            report.temperature->integrated[i] + report.temperature_storage->integrated[i], 1e-9);
    EXPECT_DOUBLE_EQ(report.temperature_total->volume_rms, repeated.temperature_total->volume_rms);
    EXPECT_EQ(state.solver->step_index(), before_step);
    EXPECT_DOUBLE_EQ(state.solver->time(), before_time);
}

INSTANTIATE_TEST_SUITE_P(PlanarALECouplingModes, BoussinesqPlanarALECouplingTest,
    testing::Values(Coupling::SIMPLE, Coupling::PISO, Coupling::PIMPLE, Coupling::CoupledKrylov), coupling_name);

TEST_P(BoussinesqPlanarALECouplingTest, RemovesAcceptedMeshPoolDefectAfterHeatingStops)
{
    auto state = make_case(GetParam(), 1.0e-4, 40);
    auto options = free_surface_options(40);
    options.ale.level_absolute_tolerance = 2.0e-10;
    options.ale.relaxation = 0.5;
    state.coupling->configure_free_surface(options);
    const auto initial_mass = state.coupling->liquid_mass_inventory().totalMass();
    ASSERT_NO_THROW(state.coupling->step());
    const auto initial_defect =
        state.coupling->free_surface_diagnostics().pool_volume - global_mesh_volume(*state.mesh);
    ASSERT_GT(initial_defect, 1.0e-13);
    ASSERT_LT(initial_defect, options.ale.level_absolute_tolerance);

    state.heat_source->initialize(0.0);
    for (int step = 0; step < 3; ++step)
    {
        SCOPED_TRACE(step);
        ASSERT_NO_THROW(state.coupling->step());
        const auto& diagnostics = state.coupling->planar_ale_diagnostics();
        if (step > 0)
            EXPECT_LT(std::abs(diagnostics.mesh_vessel_mismatch), initial_defect * 0.1);
        EXPECT_NEAR(state.coupling->liquid_mass_inventory().totalMass(), initial_mass, 1.0e-12);
        EXPECT_LE(diagnostics.continuity.maximum, 2.0e-10);
        EXPECT_NEAR(diagnostics.volume_source.source_pool_closure_residual, 0.0, 1.0e-12);
        EXPECT_NEAR(diagnostics.energy_residual, 0.0, 1.0e-8);
        expect_zero_relative_top_flux(state);
    }
}

TEST(BoussinesqPlanarALETest, CorrectsBothDefectSignsAcrossCheckpointReplayAndTimeStepChanges)
{
    for (double defect : {-8.0e-11, 8.0e-11})
    {
        SCOPED_TRACE(defect);
        auto state = make_case(Coupling::PISO, 0.0, 12);
        auto options = free_surface_options(12);
        options.initial_liquid_volume = 1.0 + defect;
        options.ale.level_absolute_tolerance = 2.0e-10;
        state.coupling->configure_free_surface(options);
        auto& solver = *state.solver;
        auto& solver_coupling = *state.coupling;
        auto checkpoint = solver_coupling.create_coupling_checkpoint();
        const auto initial_mass = solver_coupling.liquid_mass_inventory().totalMass();
        const auto initial_volume = global_mesh_volume(*state.mesh);
        const auto initial_defect = solver_coupling.free_surface_diagnostics().pool_volume - initial_volume;
        ASSERT_GT(std::abs(initial_defect), 5.0e-11);
        for (double dt : {0.01, 0.004})
        {
            SCOPED_TRACE(dt);
            solver_coupling.restore_coupling_checkpoint(checkpoint);
            EXPECT_DOUBLE_EQ(global_mesh_volume(*state.mesh), initial_volume);
            solver.set_time_step(dt);
            ASSERT_NO_THROW(solver_coupling.step());
            const auto& diagnostics = solver_coupling.planar_ale_diagnostics();
            EXPECT_NEAR(diagnostics.volume_source.global_mesh_volume_correction, initial_defect / dt, 1.0e-18);
            EXPECT_NEAR(diagnostics.volume_source.global_material_source, 0.0, 1.0e-12);
            EXPECT_NEAR(diagnostics.mesh_vessel_mismatch, 0.0, 2.0e-14);
            EXPECT_NEAR(diagnostics.maximum_gcl_residual, 0.0, 2.0e-13);
            EXPECT_NEAR(solver_coupling.liquid_mass_inventory().totalMass(), initial_mass, 1.0e-12);
            EXPECT_NEAR(diagnostics.energy_residual, 0.0, 1.0e-8);
            expect_zero_relative_top_flux(state);
        }
        solver_coupling.accept_coupling_checkpoint(checkpoint);
    }
}

TEST(BoussinesqPlanarALETest, VolumeBudgetLevelPolicyAcceptsAndCorrectsAnInitialDefect)
{
    constexpr double area = 0.25;
    for (double defect : {-8.0e-11, 8.0e-11})
    {
        SCOPED_TRACE(defect);
        auto geometry = std::make_shared<SimpleFluid::Meshes::OrthogonalCartesian3D>(
            SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{{0.0, area}, {0.0, 1.0}, {0.0, 0.5, 1.0}}});
        auto mesh = std::make_shared<Handle>(std::move(geometry));
        auto solver = std::make_shared<Solver>(mesh, planar_boundaries(), time_options(Coupling::PISO),
            SimpleFluid::LinearSolverOptions{}, physical_options());
        auto solver_coupling = std::make_unique<SimpleFluid::MultiphysicsSolverCoupler<Pack>>(solver);
        solver_coupling->configure_material_feedback(material_feedback_options());
        solver_coupling->initialize_linear_temperature({0.0, 0.0, 1.0}, 300.0, 300.0);
        ConfiguredCase state{mesh, std::move(solver), std::move(solver_coupling), nullptr};
        auto options = free_surface_options(12);
        options.initial_liquid_volume = area + defect;
        options.vessel.cross_section_area = area;
        options.vessel.total_internal_volume = 2.0 * area;
        options.ale.level_absolute_tolerance = 0.0;
        options.ale.level_relative_tolerance = 0.0;
        EXPECT_THROW(state.coupling->configure_free_surface(options), std::invalid_argument);
        options.ale.level_tolerance_from_volume = true;
        options.initial_liquid_volume = area + 2.0e-10;
        EXPECT_THROW(state.coupling->configure_free_surface(options), std::invalid_argument);
        options.initial_liquid_volume = area + defect;
        ASSERT_NO_THROW(state.coupling->configure_free_surface(options));
        const auto mass = state.coupling->liquid_mass_inventory().totalMass();
        ASSERT_NO_THROW(state.coupling->step());
        const auto& diagnostics = state.coupling->planar_ale_diagnostics();
        EXPECT_NEAR(diagnostics.mesh_vessel_mismatch, 0.0, 2.0e-14);
        EXPECT_NEAR(state.coupling->liquid_mass_inventory().totalMass(), mass, 1.0e-12);
        EXPECT_NEAR(diagnostics.volume_source.source_pool_closure_residual, 0.0, 1.0e-12);
        expect_zero_relative_top_flux(state);
    }
}

TEST(BoussinesqPlanarALETest, RepeatedWeakHeatingKeepsMeshPoolDefectBounded)
{
    auto state = make_case(Coupling::PISO, 0.0, 40);
    auto options = free_surface_options(40);
    options.ale.level_absolute_tolerance = 2.0e-10;
    options.ale.relaxation = 0.5;
    state.coupling->configure_free_surface(options);
    const auto initial_mass = state.coupling->liquid_mass_inventory().totalMass();
    for (int step = 0; step < 40; ++step)
    {
        SCOPED_TRACE(step);
        state.heat_source->initialize(1.0e-4 * (1 + step % 3));
        ASSERT_NO_THROW(state.coupling->step());
        const auto& diagnostics = state.coupling->planar_ale_diagnostics();
        EXPECT_LT(std::abs(diagnostics.mesh_vessel_mismatch), 5.0e-12);
        EXPECT_NEAR(state.coupling->liquid_mass_inventory().totalMass(), initial_mass, 1.0e-12);
        EXPECT_LE(diagnostics.continuity.maximum, 2.0e-10);
        EXPECT_NEAR(diagnostics.volume_source.source_pool_closure_residual, 0.0, 1.0e-12);
        expect_zero_relative_top_flux(state);
    }
}

TEST(BoussinesqPlanarALETest, AitkenHeatingClosesBalancesAndRestartsHistoryAfterCheckpointReplay)
{
    auto state = make_case(Coupling::PISO, 1.0e-3, 40);
    auto options = free_surface_options(40);
    options.ale.relaxation = 0.5;
    options.ale.aitken = true;
    state.coupling->configure_free_surface(options);
    auto checkpoint = state.coupling->create_coupling_checkpoint();
    const auto initial_mass = state.coupling->liquid_mass_inventory().totalMass();
    const auto geometry = capture_geometry(*state.mesh);
    state.coupling->set_ale_convergence_observer(
        [](const auto& row)
        {
            if (row.corrector == 2)
                throw std::runtime_error("Reject an accelerated trial before commit.");
        });
    EXPECT_THROW(state.coupling->step(), std::runtime_error);
    EXPECT_DOUBLE_EQ(state.solver->time(), 0.0);
    expect_geometry_restored(*state.mesh, geometry);
    state.coupling->set_ale_convergence_observer({});
    std::vector<double> first_history;
    double first_top = 0.0;
    for (int replay = 0; replay < 2; ++replay)
    {
        SCOPED_TRACE(replay);
        if (replay)
            state.coupling->restore_coupling_checkpoint(checkpoint);
        ASSERT_NO_THROW(state.coupling->step());
        const auto& diagnostics = state.coupling->planar_ale_diagnostics();
        EXPECT_NEAR(state.coupling->liquid_mass_inventory().totalMass(), initial_mass, 1.0e-12);
        EXPECT_NEAR(diagnostics.mesh_vessel_mismatch, 0.0, 2.0e-12);
        EXPECT_NEAR(diagnostics.maximum_gcl_residual, 0.0, 1.0e-12);
        EXPECT_NEAR(diagnostics.volume_source.source_pool_closure_residual, 0.0, 1.0e-10);
        EXPECT_LE(diagnostics.continuity.maximum, 3.0e-10);
        EXPECT_LE(std::abs(diagnostics.liquid_mass_residual), 1.0e-12);
        EXPECT_LE(std::abs(diagnostics.energy_residual), 6.1e-6);
        expect_zero_relative_top_flux(state);
        if (!replay)
        {
            first_history = diagnostics.target_change_history;
            first_top = top_elevation(*state.mesh);
        }
        else
        {
            EXPECT_EQ(diagnostics.target_change_history, first_history);
            EXPECT_DOUBLE_EQ(top_elevation(*state.mesh), first_top);
        }
    }
    state.coupling->accept_coupling_checkpoint(checkpoint);
    // A subsequent accepted substep also starts with a fresh accelerator.
    ASSERT_NO_THROW(state.coupling->step());
    EXPECT_NEAR(state.coupling->liquid_mass_inventory().totalMass(), initial_mass, 1.0e-12);
    EXPECT_LE(state.coupling->planar_ale_diagnostics().continuity.maximum, 3.0e-10);
    expect_zero_relative_top_flux(state);
}

TEST(BoussinesqPlanarALETest, CompositeCoupledHeatingAndRollback)
{
    for (const auto selection : SimpleFluid::test::coupled_backend_selections)
        for (const auto gradient :
            {SimpleFluid::FVM::CellGradientScheme::LeastSquares, SimpleFluid::FVM::CellGradientScheme::GaussLinear})
        {
            SCOPED_TRACE(SimpleFluid::test::backend_name(selection));
            SCOPED_TRACE(static_cast<int>(gradient));
            auto state = make_case(Coupling::CoupledKrylov, 1.0e-4, 8, false, 0., false,
                SimpleFluid::ReactingPressureMode::Constant, false, selection.backend, selection.workspace, gradient);
            ASSERT_NO_THROW(state.coupling->step());
            const auto& diagnostics = state.coupling->planar_ale_diagnostics();
            EXPECT_GT(diagnostics.volume_source.global_material_source, 0.);
            EXPECT_LE(diagnostics.continuity.maximum, 3.0e-10);
            EXPECT_NEAR(diagnostics.liquid_mass_residual, 0., 1.0e-12);
            EXPECT_NEAR(
                global_mesh_volume(*state.mesh), state.coupling->free_surface_diagnostics().pool_volume, 2.0e-12);
            expect_zero_relative_top_flux(state);

            auto rejected = make_case(Coupling::CoupledKrylov, 1.0, 2, false, 0., false,
                SimpleFluid::ReactingPressureMode::Constant, false, selection.backend, selection.workspace, gradient);
            const auto volume = global_mesh_volume(*rejected.mesh);
            const auto top = top_elevation(*rejected.mesh);
            EXPECT_THROW(rejected.coupling->step(), std::runtime_error);
            EXPECT_EQ(rejected.solver->step_index(), 0);
            EXPECT_DOUBLE_EQ(global_mesh_volume(*rejected.mesh), volume);
            EXPECT_DOUBLE_EQ(top_elevation(*rejected.mesh), top);
        }
}

TEST(BoussinesqPlanarALETest, UniformHeatingMovesTopAndClosesConservativeBalances)
{
    constexpr double power_density = 1.0e-3;
    constexpr double time_step = 1.0e-2;
    constexpr double density = 10.0;
    constexpr double heat_capacity = 2.0;
    constexpr double expansion = 1.0e-3;
    constexpr double initial_temperature = 300.0;

    auto state = make_case(Coupling::PISO, power_density, 4);
    const auto old_epoch = state.mesh->geometry_epoch();
    const auto old_top = top_elevation(*state.mesh);
    const auto old_mass = state.coupling->liquid_mass_inventory().totalMass();
    const auto old_history = state.coupling->free_surface_history().size();

    state.solver->reset_solver_phase_timings();
    ASSERT_NO_THROW(state.coupling->step());

    const auto expected_temperature = initial_temperature + power_density * time_step / (density * heat_capacity);
    const auto expected_density = density * (1.0 - expansion * (expected_temperature - initial_temperature));
    const auto expected_level = old_mass / expected_density;
    const auto new_top = top_elevation(*state.mesh);
    const auto mesh_volume = global_mesh_volume(*state.mesh);
    const auto surface = state.coupling->free_surface_diagnostics();
    const auto& diagnostics = state.coupling->planar_ale_diagnostics();
    record_ale_residuals(diagnostics);

    EXPECT_EQ(state.solver->step_index(), 1);
    EXPECT_NEAR(state.solver->time(), time_step, 1.0e-15);
    EXPECT_EQ(state.coupling->free_surface_history().size(), old_history + 1);
    EXPECT_GT(state.mesh->geometry_epoch(), old_epoch);
    EXPECT_GT(new_top, old_top);
    EXPECT_NEAR(new_top, expected_level, 2.0e-12);
    EXPECT_NEAR(mesh_volume, expected_level, 2.0e-12);
    EXPECT_NEAR(surface.pool_level, new_top, 2.0e-12);
    EXPECT_NEAR(surface.pool_volume, mesh_volume, 2.0e-12);
    EXPECT_NEAR(state.coupling->liquid_mass_inventory().totalMass(), old_mass, 1.0e-12);
    for (size_t owned = 0; owned < state.mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(owned);
        // The strict pressure correction redistributes the uniform heating by
        // at most 1.197e-9 K between these two moving control volumes.
        EXPECT_NEAR(state.solver->temperature().value(cell), expected_temperature, 2.0e-9);
        EXPECT_NEAR(state.coupling->rho_liquid().value(cell), expected_density, 2.0e-10);
    }
    EXPECT_GE(diagnostics.outer_correctors, 2);
    EXPECT_LE(diagnostics.outer_correctors, 4);
    // Successful Picard replay refreshes only candidate geometry, never the
    // transient accepted mesh between two candidate trials.
    EXPECT_EQ(state.solver->solver_phase_timing(SimpleFluid::SolverPhase::GeometryRefresh).calls,
        state.solver->solver_phase_timing(SimpleFluid::SolverPhase::ALEGeometry).calls);
    EXPECT_EQ(state.solver->solver_phase_timing(SimpleFluid::SolverPhase::ALERestore).calls,
        static_cast<std::uint64_t>(diagnostics.outer_correctors - 1));
    EXPECT_EQ(diagnostics.level_residual_history.size(), static_cast<size_t>(diagnostics.outer_correctors));
    EXPECT_EQ(diagnostics.target_change_history.size(), static_cast<size_t>(diagnostics.outer_correctors));
    EXPECT_EQ(diagnostics.continuity_maximum_history.size(), static_cast<size_t>(diagnostics.outer_correctors));
    EXPECT_EQ(diagnostics.material_state_residual_history.size(), static_cast<size_t>(diagnostics.outer_correctors));
    EXPECT_EQ(diagnostics.gas_state_residual_history.size(), static_cast<size_t>(diagnostics.outer_correctors));
    ASSERT_FALSE(diagnostics.level_residual_history.empty());
    EXPECT_DOUBLE_EQ(diagnostics.level_residual_history.back(), diagnostics.level_residual);
    EXPECT_DOUBLE_EQ(diagnostics.target_change_history.back(), diagnostics.volume_source.maximum_target_change);
    EXPECT_DOUBLE_EQ(diagnostics.continuity_maximum_history.back(), diagnostics.continuity.maximum);
    EXPECT_DOUBLE_EQ(diagnostics.material_state_residual_history.back(), diagnostics.material_state_residual);
    EXPECT_DOUBLE_EQ(diagnostics.gas_state_residual_history.back(), diagnostics.gas_state_residual);
    EXPECT_NEAR(diagnostics.mesh_vessel_mismatch, 0.0, 2.0e-12);
    EXPECT_NEAR(diagnostics.maximum_gcl_residual, 0.0, 1.0e-12);
    EXPECT_NEAR(diagnostics.volume_source.source_pool_closure_residual, 0.0, 1.0e-10);
    EXPECT_LE(diagnostics.continuity.maximum, 3.0e-10);
    EXPECT_LE(std::abs(diagnostics.liquid_mass_residual), 1.0e-12);
    EXPECT_LE(std::abs(diagnostics.energy_residual), 6.1e-6);
    expect_zero_relative_top_flux(state);
}

TEST(BoussinesqPlanarALETest, ConfiguringAlePreservesAcceptedStationaryCourantFlux)
{
    auto mesh = make_column();
    SimpleFluid::LinearSolverOptions linear_options;
    linear_options.tolerance = 1.0e-13;
    linear_options.max_iterations = 500;
    auto solver = std::make_shared<Solver>(
        mesh, planar_boundaries(), time_options(Coupling::PISO), linear_options, physical_options());
    auto solver_coupling = std::make_unique<SimpleFluid::MultiphysicsSolverCoupler<Pack>>(solver);
    solver_coupling->configure_material_feedback(material_feedback_options());
    solver_coupling->initialize_linear_temperature({0.0, 0.0, 1.0}, 300.0, 300.0);

    auto& accepted_absolute_flux = solver->mutable_pressure_corrected_face_fluxes();
    for (const auto face_lid : accepted_absolute_flux.owned_face_ids())
    {
        accepted_absolute_flux.set_owned_value(face_lid, 0.01 * (1.0 + static_cast<double>(face_lid)));
    }
    accepted_absolute_flux.sync_ghosts();
    const auto fixed_grid_courant = solver_coupling->maximum_courant_number();
    ASSERT_GT(fixed_grid_courant, 0.0);

    ASSERT_NE(solver_coupling->configure_free_surface(free_surface_options(4)), nullptr);
    ASSERT_TRUE(solver_coupling->planar_ale_enabled());
    const auto& accepted_relative_flux = solver_coupling->mesh_relative_face_fluxes();
    for (size_t face = 0; face < mesh->num_faces(); ++face)
    {
        const auto face_lid = static_cast<Pack::local_ordinal_type>(face);
        EXPECT_DOUBLE_EQ(accepted_relative_flux.local_value(face_lid), accepted_absolute_flux.local_value(face_lid));
    }
    EXPECT_DOUBLE_EQ(solver_coupling->maximum_courant_number(), fixed_grid_courant);
    const auto& base_solver = static_cast<const SimpleFluid::FluidSolver<Pack>&>(*solver);
    EXPECT_DOUBLE_EQ(base_solver.maximum_courant_number(), fixed_grid_courant);
}

TEST(BoussinesqPlanarALETest, HeatingThenCoolingContractsAndRecoversTheAcceptedState)
{
    constexpr double power_density = 1.0e-3;
    constexpr double time_step = 1.0e-2;
    auto state = make_case(Coupling::PISO, power_density, 5);
    const auto initial_top = top_elevation(*state.mesh);
    const auto initial_volume = global_mesh_volume(*state.mesh);
    const auto initial_mass = state.coupling->liquid_mass_inventory().totalMass();
    const auto initial_temperature = state.solver->temperature().value(0);

    ASSERT_NO_THROW(state.coupling->step());
    const auto expanded_top = top_elevation(*state.mesh);
    const auto expanded_volume = global_mesh_volume(*state.mesh);
    ASSERT_GT(expanded_top, initial_top);
    ASSERT_GT(expanded_volume, initial_volume);

    // The source is volumetric on the trial-new mesh.  Scale the cooling so
    // its final-volume integral exactly removes the preceding accepted heat.
    state.heat_source->initialize(-power_density * expanded_volume / initial_volume);
    ASSERT_NO_THROW(state.coupling->step());

    const auto& diagnostics = state.coupling->planar_ale_diagnostics();
    EXPECT_LT(top_elevation(*state.mesh), expanded_top);
    EXPECT_NEAR(top_elevation(*state.mesh), initial_top, 3.0e-12);
    EXPECT_NEAR(global_mesh_volume(*state.mesh), initial_volume, 3.0e-12);
    EXPECT_NEAR(state.solver->temperature().value(0), initial_temperature, 3.0e-9);
    EXPECT_NEAR(state.coupling->liquid_mass_inventory().totalMass(), initial_mass, 2.0e-12);
    EXPECT_NEAR(diagnostics.maximum_gcl_residual, 0.0, 1.0e-12);
    EXPECT_NEAR(diagnostics.volume_source.source_pool_closure_residual, 0.0, 1.0e-10);
    EXPECT_LE(diagnostics.continuity.maximum, 3.0e-10);
    EXPECT_LE(std::abs(diagnostics.liquid_mass_residual), 1.0e-12);
    EXPECT_LE(std::abs(diagnostics.energy_residual), 6.1e-6);
    EXPECT_EQ(state.solver->step_index(), 2);
    EXPECT_NEAR(state.solver->time(), 2.0 * time_step, 1.0e-15);
    expect_zero_relative_top_flux(state);
}

TEST(BoussinesqPlanarALETest, KeepsConfiguredSlipBoundaryDuringAndAfterAle)
{
    auto state = make_case(Coupling::PISO, 1.0, 6);
    const auto old_top = top_elevation(*state.mesh);
    ASSERT_NO_THROW(state.coupling->step());
    ASSERT_GT(top_elevation(*state.mesh), old_top);
    EXPECT_EQ(state.solver->cached_velocity_boundary_type("zmax"), SimpleFluid::BoundaryConditionType::Slip);

    ASSERT_TRUE(state.coupling->remove_free_surface_model());
    EXPECT_EQ(state.solver->cached_velocity_boundary_type("zmax"), SimpleFluid::BoundaryConditionType::Slip);
}

TEST(BoussinesqPlanarALETest, AcceptedMotionUpdatesVtuPointsAndPublishesAleDiagnostics)
{
    if (Tpetra::getDefaultComm()->getSize() != 1)
    {
        GTEST_SKIP() << "This accepted-file assertion uses one serial output path.";
    }
    auto state = make_case(Coupling::PISO, 1.0, 6);
    ASSERT_NO_THROW(state.coupling->step());
    const auto accepted_top = top_elevation(*state.mesh);
    const auto topology = state.solver->solution_topology();
    ASSERT_TRUE(topology);
    const auto maximum_point_z = std::ranges::max(topology->points, {}, [](const auto& point) { return point.z; }).z;
    EXPECT_NEAR(maximum_point_z, accepted_top, 2.0e-12);

    const auto filename = std::filesystem::temp_directory_path() / "simplefluid_planar_ale_accepted.vtu";
    SimpleFluid::SolutionOutputOptions output_options;
    output_options.include_free_surface_fields = true;
    ASSERT_NO_THROW(state.coupling->write_solution_vtu(filename.string(), output_options));
    std::ifstream input(filename, std::ios::binary);
    ASSERT_TRUE(input);
    const std::string contents{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    EXPECT_NE(contents.find("Name=\"meshVolumeRate\""), std::string::npos);
    EXPECT_NE(contents.find("Name=\"volumeSourceRate\""), std::string::npos);
    EXPECT_NE(contents.find("Name=\"continuityTarget\""), std::string::npos);
    EXPECT_NE(contents.find("Name=\"continuityResidual\""), std::string::npos);
    EXPECT_NE(contents.find("Name=\"liquidMassInventory\""), std::string::npos);
    input.close();
    std::filesystem::remove(filename);
}

TEST(BoussinesqPlanarALETest, AcceptedMotionWritesCurrentParallelPiecesAndPvtuDiagnostics)
{
    const auto comm = Tpetra::getDefaultComm();
    if (comm->getSize() != 2)
    {
        GTEST_SKIP() << "This PVTU assertion requires exactly two ranks.";
    }
    auto state = make_case(Coupling::PISO, 1.0, 6);
    ASSERT_NO_THROW(state.coupling->step());
    const auto accepted_top = top_elevation(*state.mesh);
    const auto topology = state.solver->solution_topology();
    ASSERT_TRUE(topology);
    const auto local_maximum_point_z =
        std::ranges::max(topology->points, {}, [](const auto& point) { return point.z; }).z;
    double maximum_point_z{};
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &local_maximum_point_z, &maximum_point_z);
    EXPECT_NEAR(maximum_point_z, accepted_top, 2.0e-12);

    const auto filename = std::filesystem::temp_directory_path() / "simplefluid_planar_ale_parallel_accepted.vtu";
    SimpleFluid::SolutionOutputOptions output_options;
    output_options.include_free_surface_fields = true;
    ASSERT_NO_THROW(state.coupling->write_parallel_solution_vtu(filename.string(), output_options));

    const auto piece_filename =
        SimpleFluid::VTUWriter::rank_piece_filename(filename.string(), comm->getRank(), comm->getSize());
    std::ifstream piece_input(piece_filename, std::ios::binary);
    EXPECT_TRUE(piece_input);
    const std::string piece_contents{std::istreambuf_iterator<char>(piece_input), std::istreambuf_iterator<char>()};
    for (const auto* field :
        {"meshVolumeRate", "volumeSourceRate", "bubbleSlipVolumeRate", "continuityTarget", "continuityResidual"})
    {
        EXPECT_NE(piece_contents.find("Name=\"" + std::string(field) + "\""), std::string::npos);
    }
    piece_input.close();

    if (comm->getRank() == 0)
    {
        const auto index_filename = SimpleFluid::VTUWriter::parallel_index_filename(filename.string());
        std::ifstream index_input(index_filename);
        EXPECT_TRUE(index_input);
        const std::string index_contents{std::istreambuf_iterator<char>(index_input), std::istreambuf_iterator<char>()};
        EXPECT_NE(index_contents.find("type=\"PUnstructuredGrid\""), std::string::npos);
        EXPECT_NE(index_contents.find("_rank0.vtu\""), std::string::npos);
        EXPECT_NE(index_contents.find("_rank1.vtu\""), std::string::npos);
        EXPECT_NE(index_contents.find("Name=\"continuityResidual\""), std::string::npos);
        index_input.close();
    }
    comm->barrier();
    std::filesystem::remove(piece_filename);
    comm->barrier();
    if (comm->getRank() == 0)
    {
        std::filesystem::remove(SimpleFluid::VTUWriter::parallel_index_filename(filename.string()));
    }
    comm->barrier();
}

TEST(BoussinesqPlanarALETest, StationaryGasCanConvergeOnTheFirstAleTrial)
{
    auto state = make_case(Coupling::PISO, 0.0, 4, true);
    std::vector<SimpleFluid::ALEConvergenceObservation> observations;
    state.coupling->set_ale_convergence_observer([&](const auto& row) { observations.push_back(row); });
    auto checkpoint = state.coupling->create_coupling_checkpoint();
    for (double dt : {0.01, 0.004})
    {
        state.coupling->restore_coupling_checkpoint(checkpoint);
        state.solver->set_time_step(dt);
        ASSERT_NO_THROW(state.coupling->step());
        const auto& diagnostics = state.coupling->planar_ale_diagnostics();
        EXPECT_EQ(diagnostics.outer_correctors, 1);
        ASSERT_EQ(diagnostics.gas_state_residual_history.size(), 1u);
        EXPECT_LE(diagnostics.gas_state_residual_history.front(), 8 * std::numeric_limits<double>::epsilon());
        ASSERT_FALSE(observations.empty());
        EXPECT_EQ(observations.back().corrector, 1);
        EXPECT_EQ(observations.back().blocking_mask, 0u);
        for (const auto value : observations.back().gas_relative_change)
            EXPECT_LE(value, 8 * std::numeric_limits<double>::epsilon());
        EXPECT_NEAR(SurfaceGas::compartment(*state.coupling->find_reacting_gas_model(), SurfaceGas::Phase::Dissolved),
            1.0, 1.e-14);
        expect_zero_relative_top_flux(state);
    }
    state.coupling->accept_coupling_checkpoint(checkpoint);
    ASSERT_EQ(observations.size(), 2u);
    EXPECT_EQ(observations[1].check, observations[0].check + 1);
}

TEST(BoussinesqPlanarALETest, GasProductionStillRequiresAConvergedTrialComparison)
{
    auto state = make_case(Coupling::PISO, 0.0, 40, true);
    std::vector<SimpleFluid::ALEConvergenceObservation> observations;
    state.coupling->set_ale_convergence_observer([&](const auto& row) { observations.push_back(row); });
    state.coupling->find_prescribed_heat_source()->initialize_constant(2000.0);
    ASSERT_NO_THROW(state.coupling->step());
    const auto& diagnostics = state.coupling->planar_ale_diagnostics();
    ASSERT_GE(diagnostics.gas_state_residual_history.size(), 2u);
    // New bubble populations start from zero; their normalized physical
    // increment is one, even though the artificial first-pass sentinel is gone.
    EXPECT_DOUBLE_EQ(diagnostics.gas_state_residual_history.front(), 1.0);
    EXPECT_LE(diagnostics.gas_state_residual_history.back(), 1.e-10);
    ASSERT_EQ(observations.size(), diagnostics.gas_state_residual_history.size());
    for (size_t i = 0; i < observations.size(); ++i)
    {
        const auto& row = observations[i];
        EXPECT_EQ(row.corrector, i + 1);
        for (const auto legacy : row.gas_relative_change)
            EXPECT_DOUBLE_EQ(legacy, 0);
        EXPECT_EQ(
            (row.blocking_mask & (size_t{1} << 6)) != 0, diagnostics.gas_state_residual_history[i] > row.gas_tolerance);
    }
    const auto* gas = state.coupling->find_reacting_gas_model();
    const double produced = SurfaceGas::supplied(*gas);
    EXPECT_NEAR(produced, 2000.0 * 0.01 * 2.e-7 * global_mesh_volume(*state.mesh), 1.e-15);
    EXPECT_NEAR(gas->global_species_moles(SurfaceGas::gas_id) + SurfaceGas::escaped(*gas), 1.0 + produced, 1.e-12);
}

TEST(BoussinesqPlanarALETest, AitkenGasProductionKeepsUnrelaxedDiagnosticsAndInventoryGates)
{
    auto state = make_case(Coupling::PISO, 0.0, 40, true);
    auto options = free_surface_options(40);
    options.ale.aitken = true;
    options.ale.relaxation = 0.5;
    state.coupling->configure_free_surface(options);
    std::vector<SimpleFluid::ALEConvergenceObservation> observations;
    state.coupling->set_ale_convergence_observer([&](const auto& row) { observations.push_back(row); });
    state.coupling->find_prescribed_heat_source()->initialize_constant(2000.0);
    ASSERT_NO_THROW(state.coupling->step());
    const auto& diagnostics = state.coupling->planar_ale_diagnostics();
    ASSERT_GE(diagnostics.gas_state_residual_history.size(), 2u);
    // New bubble populations start from zero; their normalized physical
    // increment is one, even though the artificial first-pass sentinel is gone.
    EXPECT_DOUBLE_EQ(diagnostics.gas_state_residual_history.front(), 1.0);
    EXPECT_LE(diagnostics.gas_state_residual_history.back(), 1.e-10);
    ASSERT_EQ(observations.size(), diagnostics.gas_state_residual_history.size());
    for (size_t i = 0; i < observations.size(); ++i)
    {
        const auto& row = observations[i];
        EXPECT_EQ(row.corrector, i + 1);
        for (const auto legacy : row.gas_relative_change)
            EXPECT_DOUBLE_EQ(legacy, 0);
        EXPECT_EQ(
            (row.blocking_mask & (size_t{1} << 6)) != 0, diagnostics.gas_state_residual_history[i] > row.gas_tolerance);
    }
    const auto* gas = state.coupling->find_reacting_gas_model();
    const double produced = SurfaceGas::supplied(*gas);
    EXPECT_NEAR(produced, 2000.0 * 0.01 * 2.e-7 * global_mesh_volume(*state.mesh), 1.e-15);
    EXPECT_NEAR(gas->global_species_moles(SurfaceGas::gas_id) + SurfaceGas::escaped(*gas), 1.0 + produced, 1.e-12);
}

TEST(BoussinesqPlanarALETest, ConvergenceObserverFailureRejectsTheStepCollectively)
{
    auto state = make_case(Coupling::PISO, 0.0, 4, true);
    const auto history_size = state.coupling->free_surface_history().size();
    const auto rank = state.mesh->owned_cell_map()->getComm()->getRank();
    state.coupling->set_ale_convergence_observer(
        [rank](const auto&)
        {
            if (rank == 0)
                throw std::runtime_error("diagnostic output failed");
        });
    EXPECT_THROW(state.coupling->step(), std::runtime_error);
    EXPECT_DOUBLE_EQ(state.solver->time(), 0.);
    EXPECT_EQ(state.coupling->free_surface_history().size(), history_size);
    const auto checks = state.coupling->ale_convergence_statistics().checks;
    EXPECT_GT(checks, 0u);
    state.coupling->set_ale_convergence_observer({});
    EXPECT_NO_THROW(state.coupling->step());
    EXPECT_GT(state.coupling->ale_convergence_statistics().checks, checks);
    EXPECT_DOUBLE_EQ(state.solver->time(), .01);
}

TEST(BoussinesqPlanarALETest, SuppliedGasGenerationUsesTheAcceptedMovingGeometryAndClosesInventory)
{
    // The explicitly supplied external-feed/count law checks ALE dispatch,
    // accepted-state conservation and independent ideal-mixture/Laplace reconstruction.
    auto state = make_case(Coupling::PISO, 0.0, 8, true, 0.0, false, SimpleFluid::ReactingPressureMode::Constant, false,
        SimpleFluid::CoupledOperatorBackend::Assembled, SimpleFluid::CoupledWorkspacePolicy::CachedProducts,
        SimpleFluid::FVM::CellGradientScheme::LeastSquares, false,
        SimpleFluid::BubbleMassTransferMode::SphericalDiffusion);
    auto* gas = state.coupling->find_reacting_gas_model();
    auto* prescribed_heat = state.coupling->find_prescribed_heat_source();
    ASSERT_NE(gas, nullptr);
    ASSERT_NE(prescribed_heat, nullptr);
    EXPECT_EQ(gas->options().mass_transfer_mode, SimpleFluid::BubbleMassTransferMode::SphericalDiffusion);
    prescribed_heat->initialize_constant(1.0e-3);
    const auto old_generated = SurfaceGas::supplied(*gas);
    const auto old_epoch = state.mesh->geometry_epoch();

    ASSERT_NO_THROW(state.coupling->step());

    const auto surface = state.coupling->free_surface_diagnostics();
    const auto& ale = state.coupling->planar_ale_diagnostics();
    record_ale_residuals(ale);
    EXPECT_GT(SurfaceGas::supplied(*gas), old_generated);
    EXPECT_GT(state.mesh->geometry_epoch(), old_epoch);
    EXPECT_NEAR(global_mesh_volume(*state.mesh), surface.pool_volume, 2.0e-12);
    EXPECT_NEAR(top_elevation(*state.mesh), surface.pool_level, 2.0e-12);
    EXPECT_NEAR(SurfaceGas::inventory_error(*gas), 0.0, 1.0e-12);
    EXPECT_NEAR(ale.gas_inventory_residual, 0.0, 1.0e-12);
    EXPECT_GE(ale.outer_correctors, 2);
    EXPECT_LE(ale.gas_state_residual, 1.0e-10);
    EXPECT_EQ(ale.gas_state_residual_history.size(), static_cast<size_t>(ale.outer_correctors));
    EXPECT_NEAR(ale.volume_source.source_pool_closure_residual, 0.0, 1.0e-10);
    EXPECT_LE(ale.continuity.maximum, 3.0e-10);
    // The D/r accepted-transfer oracle is the two-gas fixed-grid test. Here retain
    // the moving geometry/radius reconstruction purpose independently of legacy fields.
    double local_bubble_volume = 0;
    for (size_t owned = 0; owned < state.mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(owned);
        const double volume = state.mesh->cell_volume(cell);
        const double pressure = gas->absolute_pressure().value(cell);
        const double temperature = state.solver->temperature().value(cell);
        const auto material = gas->cell_species_state(cell, volume);
        for (const auto& population : gas->options().population_ids)
        {
            const double count = gas->population_number_field(population).value(cell) * volume;
            double moles = 0;
            for (const auto& species : gas->options().reaction_mechanism->catalog().species())
                moles += material.amount(
                    gas->options().reaction_mechanism->catalog(), species.id, SurfaceGas::Phase::Dispersed, population);
            if (count == 0)
            {
                EXPECT_DOUBLE_EQ(moles, 0);
                continue;
            }
            const double rhs = 3 * moles * SurfaceGas::M::gas_constant * temperature / (4 * std::numbers::pi * count);
            double lo = 0, hi = .1;
            for (int iteration = 0; iteration < 100; ++iteration)
            {
                const double radius = std::midpoint(lo, hi);
                if (pressure * radius * radius * radius + 2 * .07 * radius * radius < rhs)
                    lo = radius;
                else
                    hi = radius;
            }
            const double radius = std::midpoint(lo, hi);
            ASSERT_GT(radius, 0);
            local_bubble_volume += count * 4 * std::numbers::pi * radius * radius * radius / 3;
        }
    }
    double global_bubble_volume = 0;
    Teuchos::reduceAll(
        *state.mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_bubble_volume, &global_bubble_volume);
    EXPECT_NEAR(surface.submerged_bubble_volume, global_bubble_volume, global_bubble_volume * 1e-12);
    expect_zero_relative_top_flux(state);
}

TEST(BoussinesqPlanarALETest, MovingTopBubbleEscapeTransfersToTheVentExactlyOnceAfterCommit)
{
    auto state = make_case(Coupling::PISO, 0.0, 10, true, 100.0);
    auto* gas = state.coupling->find_reacting_gas_model();
    auto* prescribed_heat = state.coupling->find_prescribed_heat_source();
    ASSERT_NE(gas, nullptr);
    ASSERT_NE(prescribed_heat, nullptr);
    prescribed_heat->initialize_constant(1.0e3);

    // Accepted populations are transported before this step's supplied
    // reservoir/nucleation packets.  Prime one accepted step so the following
    // moving-mesh transport step has a nonzero bubble population to vent.
    ASSERT_NO_THROW(state.coupling->step());
    const auto old_cumulative_escape = SurfaceGas::escaped(*gas);
    const auto old_vented = state.coupling->free_surface_diagnostics().vented_gas_moles;
    const auto old_vented_h2 = old_vented.contains(SurfaceGas::gas_name) ? old_vented.at(SurfaceGas::gas_name) : 0.0;

    ASSERT_NO_THROW(state.coupling->step());

    const auto statistics = gas->last_statistics();
    const auto surface = state.coupling->free_surface_diagnostics();
    record_ale_residuals(state.coupling->planar_ale_diagnostics());
    ASSERT_GT(SurfaceGas::step_escaped(*gas), 0.0);
    ASSERT_TRUE(surface.escaped_gas_moles_this_step.contains(SurfaceGas::gas_name));
    ASSERT_TRUE(surface.vented_gas_moles.contains(SurfaceGas::gas_name));
    EXPECT_NEAR(surface.escaped_gas_moles_this_step.at(SurfaceGas::gas_name), SurfaceGas::step_escaped(*gas), 1.0e-14);
    EXPECT_NEAR(SurfaceGas::escaped(*gas) - old_cumulative_escape, SurfaceGas::step_escaped(*gas), 1.0e-14);
    EXPECT_NEAR(
        surface.vented_gas_moles.at(SurfaceGas::gas_name) - old_vented_h2, SurfaceGas::step_escaped(*gas), 1.0e-14);
    EXPECT_NEAR(state.coupling->planar_ale_diagnostics().gas_inventory_residual, 0.0, 1.0e-12);
    EXPECT_GE(state.coupling->planar_ale_diagnostics().outer_correctors, 2);
    EXPECT_LE(state.coupling->planar_ale_diagnostics().gas_state_residual, 1.0e-10);
    EXPECT_NEAR(global_mesh_volume(*state.mesh), surface.pool_volume, 2.0e-12);
    expect_zero_relative_top_flux(state);
}

TEST(BoussinesqPlanarALETest, ReconstructedPressureRunsInsideTheAcceptedAleTransaction)
{
    auto state = make_case(Coupling::PISO, 0.0, 10, true, 0.0, false, SimpleFluid::ReactingPressureMode::Reconstructed);
    auto* gas = state.coupling->find_reacting_gas_model();
    auto* prescribed_heat = state.coupling->find_prescribed_heat_source();
    ASSERT_NE(gas, nullptr);
    ASSERT_NE(prescribed_heat, nullptr);
    prescribed_heat->initialize_constant(1.0e-3);

    ASSERT_NO_THROW(state.coupling->step());
    for (size_t owned = 0; owned < state.mesh->num_owned_cells(); ++owned)
    {
        EXPECT_GT(gas->absolute_pressure().value(static_cast<Pack::local_ordinal_type>(owned)), 0.0);
    }
    EXPECT_NEAR(SurfaceGas::inventory_error(*gas), 0.0, 1.0e-12);
    EXPECT_LE(state.coupling->planar_ale_diagnostics().continuity.maximum, 3.0e-10);
}

TEST(BoussinesqPlanarALETest, CelataSlipRunsThroughSolverIntegratedMovingTopEscape)
{
    auto state =
        make_case(Coupling::PISO, 0.0, 12, true, 0.0, false, SimpleFluid::ReactingPressureMode::Constant, true);
    auto* gas = state.coupling->find_reacting_gas_model();
    auto* prescribed_heat = state.coupling->find_prescribed_heat_source();
    ASSERT_NE(gas, nullptr);
    ASSERT_NE(prescribed_heat, nullptr);
    prescribed_heat->initialize_constant(1.0e3);

    ASSERT_NO_THROW(state.coupling->step());
    ASSERT_NO_THROW(state.coupling->step());
    EXPECT_GT(SurfaceGas::step_escaped(*gas), 0.0);
    EXPECT_NEAR(SurfaceGas::inventory_error(*gas), 0.0, 1.0e-12);
    EXPECT_LE(state.coupling->planar_ale_diagnostics().continuity.maximum, 3.0e-10);
}

TEST(BoussinesqPlanarALETest, StrictGasStepClosureFailureRollsBackTheWholeTransaction)
{
    auto state = make_case(Coupling::PISO, 0.0, 8, true, 0.0, true);
    auto* gas = state.coupling->find_reacting_gas_model();
    auto* prescribed_heat = state.coupling->find_prescribed_heat_source();
    ASSERT_NE(gas, nullptr);
    ASSERT_NE(prescribed_heat, nullptr);
    prescribed_heat->initialize_constant(1.0e-3);
    const auto geometry = capture_geometry(*state.mesh);
    const auto primary = capture_primary(*state.solver);
    const auto old_generated = SurfaceGas::supplied(*gas);
    const auto old_escape = SurfaceGas::escaped(*gas);
    const auto old_history = state.coupling->free_surface_history().size();

    std::string failure;
    try
    {
        state.coupling->step();
        FAIL() << "Expected zero-tolerance gas closure to reject roundoff.";
    }
    catch (const std::runtime_error& error)
    {
        failure = error.what();
    }
    EXPECT_NE(failure.find("gas-inventory closure for species"), std::string::npos) << failure;
    expect_geometry_restored(*state.mesh, geometry);
    expect_primary_restored(*state.solver, primary);
    EXPECT_DOUBLE_EQ(SurfaceGas::supplied(*gas), old_generated);
    EXPECT_DOUBLE_EQ(SurfaceGas::escaped(*gas), old_escape);
    EXPECT_EQ(state.solver->step_index(), 0);
    EXPECT_DOUBLE_EQ(state.solver->time(), 0.0);
    EXPECT_EQ(state.coupling->free_surface_history().size(), old_history);
    EXPECT_EQ(state.coupling->planar_ale_diagnostics().rejected_transactions, 1U);
}

TEST(BoussinesqPlanarALETest, PublicScalarVoidRestoreRefreshesRollbackGeometry)
{
    auto mesh = make_column();
    SimpleFluid::ScalarVoidFractionOptions options;
    options.alpha_diffusivity = 0.1;
    SimpleFluid::ScalarVoidFractionModel<Pack, Handle> model(mesh, options);
    SimpleFluid::ScalarVoidFractionDriver<Pack, Handle> driver(mesh);
    ScalarField initial(mesh, "initial_alpha");
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(owned);
        initial.set_owned_value(cell, mesh->cell_centroid(cell).z < 0.5 ? 0.8 : 0.1);
    }
    initial.sync_ghosts();
    model.initialize_from(initial);
    const auto accepted = model.snapshot();
    driver.advance(model, 0.1, nullptr, nullptr);
    const auto expected = capture_owned_values(model.alpha_g());
    const auto expected_liquid = capture_owned_values(model.alpha_l());
    const auto expected_source = capture_owned_values(model.source_alpha_total());
    SimpleFluid::PlanarALEMeshMotion<Pack> motion(mesh);
    motion.begin_trial(1.2, 0.1);
    ScalarField source(mesh, 0.1, "alpha_source");
    EXPECT_THROW(driver.advance(model, 0.1, &source, nullptr), std::invalid_argument);
    expect_owned_values(model.alpha_g(), expected);
    expect_owned_values(model.alpha_l(), expected_liquid);
    expect_owned_values(model.source_alpha_total(), expected_source);
    driver.refresh_geometry();
    model.restore(accepted);
    driver.advance(model, 0.1, nullptr, nullptr);
    motion.rollback_trial();
    // The next driver advance observes the public restore and refreshes the
    // rollback geometry before assembling diffusion.
    ASSERT_NO_THROW(model.restore(accepted));
    ASSERT_NO_THROW(driver.advance(model, 0.1, nullptr, nullptr));
    expect_owned_values(model.alpha_g(), expected);
    SimpleFluid::ScalarVoidFractionModel<Pack, Handle> foreign(mesh, options);
    EXPECT_THROW(model.restore(foreign.snapshot()), std::invalid_argument);
    expect_owned_values(model.alpha_g(), expected);
}

TEST(BoussinesqPlanarALETest, MeshMotionLimitFailureLeavesAcceptedStateUntouched)
{
    auto mesh = make_column();
    SimpleFluid::LinearSolverOptions linear_options;
    linear_options.tolerance = 1.0e-13;
    auto solver = std::make_shared<Solver>(
        mesh, planar_boundaries(), time_options(Coupling::PISO), linear_options, physical_options());
    auto solver_coupling = std::make_unique<SimpleFluid::MultiphysicsSolverCoupler<Pack>>(solver);
    solver_coupling->configure_material_feedback(material_feedback_options());
    solver->add_temperature_source("motion_limit_heat", 1.0);
    solver_coupling->initialize_linear_temperature({0.0, 0.0, 1.0}, 300.0, 300.0);
    auto options = free_surface_options(6);
    options.ale.maximum_level_change = 1.0e-12;
    ASSERT_NE(solver_coupling->configure_free_surface(options), nullptr);
    const auto geometry = capture_geometry(*mesh);
    const auto primary = capture_primary(*solver);
    const auto history = solver_coupling->free_surface_history().size();

    solver->reset_solver_phase_timings();
    EXPECT_THROW(solver_coupling->step(), std::invalid_argument);
    // The stationary first candidate completes and rolls back internally;
    // the next candidate fails begin_trial's movement limit. The outward
    // catch must still refresh the accepted mesh before returning.
    EXPECT_EQ(solver->solver_phase_timing(SimpleFluid::SolverPhase::ALEGeometry).calls, 2u);
    EXPECT_EQ(solver->solver_phase_timing(SimpleFluid::SolverPhase::ALERestore).calls, 2u);
    EXPECT_EQ(solver->solver_phase_timing(SimpleFluid::SolverPhase::GeometryRefresh).calls, 2u);
    expect_geometry_restored(*mesh, geometry);
    expect_primary_restored(*solver, primary);
    EXPECT_EQ(solver->step_index(), 0);
    EXPECT_DOUBLE_EQ(solver->time(), 0.0);
    EXPECT_EQ(solver_coupling->free_surface_history().size(), history);
    EXPECT_EQ(solver_coupling->planar_ale_diagnostics().rejected_transactions, 1U);
}

TEST(BoussinesqPlanarALETest, MomentumTransportPolicyFailureRollsBackAndCanRetry)
{
    auto state = make_case(Coupling::PISO, 1.0, 6);
    const auto geometry = capture_geometry(*state.mesh);
    const auto primary = capture_primary(*state.solver);
    const auto history = state.coupling->free_surface_history().size();
    const auto valid_options = state.solver->linear_solver_options();
    auto invalid_options = valid_options;
    invalid_options.max_iterations = 0;
    state.solver->set_linear_solver_options(invalid_options);

    EXPECT_THROW(state.coupling->step(), std::invalid_argument);
    expect_geometry_restored(*state.mesh, geometry);
    expect_primary_restored(*state.solver, primary);
    EXPECT_EQ(state.solver->step_index(), 0);
    EXPECT_DOUBLE_EQ(state.solver->time(), 0.0);
    EXPECT_EQ(state.coupling->free_surface_history().size(), history);

    state.solver->set_linear_solver_options(valid_options);
    state.heat_source->set_enabled(false);
    ASSERT_NO_THROW(state.coupling->step());
    EXPECT_EQ(state.solver->step_index(), 1);
}

TEST(BoussinesqPlanarALETest, FailedOuterTrialRestoresGeometryFieldsLedgersAndCanRetry)
{
    auto state = make_case(Coupling::PISO, 1.0, 2, true);
    const auto geometry = capture_geometry(*state.mesh);
    const auto primary = capture_primary(*state.solver);
    const auto initial_time = state.solver->time();
    const auto initial_step = state.solver->step_index();
    const auto initial_history = state.coupling->free_surface_history().size();
    const auto initial_surface = state.coupling->free_surface_diagnostics();
    const auto initial_liquid = state.coupling->liquid_mass_inventory().diagnostics();
    const auto initial_liquid_field = capture_owned_values(state.coupling->liquid_mass_inventory().cellMassInventory());
    const auto initial_density = capture_owned_values(state.coupling->liquid_mass_inventory().pureLiquidDensity());
    const auto initial_material_density = capture_owned_values(state.solver->material_properties().density);
    const auto initial_heat_capacity = capture_owned_values(state.solver->material_properties().specific_heat_capacity);
    const auto initial_clear_level_field = capture_owned_values(state.coupling->clear_level());
    const auto initial_pool_level_field = capture_owned_values(state.coupling->pool_level());
    const auto initial_headspace_pressure_field = capture_owned_values(state.coupling->headspace_pressure());
    const auto initial_pool_occupancy_field = capture_owned_values(state.coupling->pool_occupancy());
    const auto initial_absolute_flux = capture_owned_face_values(state.solver->pressure_corrected_face_fluxes());
    const auto initial_relative_flux = capture_owned_face_values(state.coupling->mesh_relative_face_fluxes());
    const auto initial_occupancy_error = state.coupling->pool_occupancy_volume_error();
    const auto* initial_feedback = state.coupling->find_material_feedback_model();
    ASSERT_NE(initial_feedback, nullptr);
    const auto initial_feedback_density = capture_owned_values(initial_feedback->density_feedback());
    const auto initial_feedback_viscosity = capture_owned_values(initial_feedback->viscosity_feedback());

    auto* gas = state.coupling->find_reacting_gas_model();
    ASSERT_NE(gas, nullptr);
    const auto initial_gas_fields = capture_gas_fields(*gas);
    const auto initial_species_receipt = gas->species_event_receipt();
    const auto initial_species_histories = gas->species_histories();
    const auto initial_source_ledgers = gas->source_ledgers();
    const auto initial_dissolved = SurfaceGas::compartment(*gas, SurfaceGas::Phase::Dissolved);
    const auto initial_micro = SurfaceGas::compartment(*gas, SurfaceGas::Phase::Dispersed, SurfaceGas::micro);
    const auto initial_large = SurfaceGas::compartment(*gas, SurfaceGas::Phase::Dispersed, SurfaceGas::large);
    const auto initial_generated = SurfaceGas::supplied(*gas);
    const auto initial_escape = SurfaceGas::escaped(*gas);
    const auto initial_pressure_offset = gas->absolute_pressure_offset();
    const auto initial_committed_escape = state.coupling->find_free_surface_model()->committedEscapedMoles();

    state.solver->reset_solver_phase_timings();
    std::string failure;
    try
    {
        state.coupling->step();
        FAIL() << "Expected the bounded planar-ALE trial to fail.";
    }
    catch (const std::runtime_error& error)
    {
        failure = error.what();
    }

    EXPECT_NE(failure.find("outer level/continuity corrector did not converge"), std::string::npos) << failure;
    EXPECT_EQ(state.solver->solver_phase_timing(SimpleFluid::SolverPhase::ALEGeometry).calls, 2u);
    EXPECT_EQ(state.solver->solver_phase_timing(SimpleFluid::SolverPhase::ALERestore).calls, 3u);
    EXPECT_EQ(state.solver->solver_phase_timing(SimpleFluid::SolverPhase::GeometryRefresh).calls, 3u);
    EXPECT_EQ(state.solver->solver_phase_timing(SimpleFluid::SolverPhase::GasRestore).calls, 3u);
    expect_geometry_restored(*state.mesh, geometry);
    expect_primary_restored(*state.solver, primary);
    EXPECT_DOUBLE_EQ(state.solver->time(), initial_time);
    EXPECT_EQ(state.solver->step_index(), initial_step);
    EXPECT_EQ(state.coupling->free_surface_history().size(), initial_history);

    const auto restored_surface = state.coupling->free_surface_diagnostics();
    EXPECT_DOUBLE_EQ(restored_surface.clear_level, initial_surface.clear_level);
    EXPECT_DOUBLE_EQ(restored_surface.pool_level, initial_surface.pool_level);
    EXPECT_DOUBLE_EQ(restored_surface.liquid_volume, initial_surface.liquid_volume);
    EXPECT_DOUBLE_EQ(restored_surface.pool_volume, initial_surface.pool_volume);
    EXPECT_DOUBLE_EQ(restored_surface.headspace.pressure, initial_surface.headspace.pressure);
    EXPECT_EQ(state.coupling->find_free_surface_model()->committedEscapedMoles(), initial_committed_escape);

    const auto restored_liquid = state.coupling->liquid_mass_inventory().diagnostics();
    EXPECT_DOUBLE_EQ(restored_liquid.total_mass, initial_liquid.total_mass);
    EXPECT_DOUBLE_EQ(restored_liquid.liquid_volume, initial_liquid.liquid_volume);
    EXPECT_DOUBLE_EQ(restored_liquid.step_mass_balance_residual, initial_liquid.step_mass_balance_residual);
    const auto restored_liquid_field =
        capture_owned_values(state.coupling->liquid_mass_inventory().cellMassInventory());
    const auto restored_density = capture_owned_values(state.coupling->liquid_mass_inventory().pureLiquidDensity());
    ASSERT_EQ(restored_liquid_field.size(), initial_liquid_field.size());
    ASSERT_EQ(restored_density.size(), initial_density.size());
    for (size_t owned = 0; owned < initial_liquid_field.size(); ++owned)
    {
        EXPECT_DOUBLE_EQ(restored_liquid_field[owned], initial_liquid_field[owned]);
        EXPECT_DOUBLE_EQ(restored_density[owned], initial_density[owned]);
    }
    expect_owned_values(state.solver->material_properties().density, initial_material_density);
    expect_owned_values(state.solver->material_properties().specific_heat_capacity, initial_heat_capacity);
    expect_owned_values(state.coupling->clear_level(), initial_clear_level_field);
    expect_owned_values(state.coupling->pool_level(), initial_pool_level_field);
    expect_owned_values(state.coupling->headspace_pressure(), initial_headspace_pressure_field);
    expect_owned_values(state.coupling->pool_occupancy(), initial_pool_occupancy_field);
    expect_owned_face_values(state.solver->pressure_corrected_face_fluxes(), initial_absolute_flux);
    expect_owned_face_values(state.coupling->mesh_relative_face_fluxes(), initial_relative_flux);
    EXPECT_DOUBLE_EQ(state.coupling->pool_occupancy_volume_error(), initial_occupancy_error);
    const auto* restored_feedback = state.coupling->find_material_feedback_model();
    ASSERT_NE(restored_feedback, nullptr);
    expect_owned_values(restored_feedback->density_feedback(), initial_feedback_density);
    expect_owned_values(restored_feedback->viscosity_feedback(), initial_feedback_viscosity);

    expect_gas_fields_restored(*gas, initial_gas_fields);
    EXPECT_EQ(gas->species_event_receipt(), initial_species_receipt);
    EXPECT_EQ(gas->species_histories(), initial_species_histories);
    SurfaceGas::M::expect_same_ledgers(gas->source_ledgers(), initial_source_ledgers);
    EXPECT_DOUBLE_EQ(SurfaceGas::compartment(*gas, SurfaceGas::Phase::Dissolved), initial_dissolved);
    EXPECT_DOUBLE_EQ(SurfaceGas::compartment(*gas, SurfaceGas::Phase::Dispersed, SurfaceGas::micro), initial_micro);
    EXPECT_DOUBLE_EQ(SurfaceGas::compartment(*gas, SurfaceGas::Phase::Dispersed, SurfaceGas::large), initial_large);
    EXPECT_DOUBLE_EQ(SurfaceGas::supplied(*gas), initial_generated);
    EXPECT_DOUBLE_EQ(SurfaceGas::escaped(*gas), initial_escape);
    EXPECT_DOUBLE_EQ(gas->absolute_pressure_offset(), initial_pressure_offset);

    const auto& rejected = state.coupling->planar_ale_diagnostics();
    EXPECT_EQ(rejected.rejected_transactions, 1U);
    EXPECT_EQ(rejected.last_rejection_reason, failure);

    state.heat_source->set_enabled(false);
    ASSERT_NO_THROW(state.coupling->step());

    EXPECT_EQ(state.solver->step_index(), initial_step + 1);
    EXPECT_NEAR(state.solver->time(), initial_time + 1.0e-2, 1.0e-15);
    EXPECT_EQ(state.coupling->free_surface_history().size(), initial_history + 1);
    EXPECT_DOUBLE_EQ(top_elevation(*state.mesh), initial_surface.pool_level);
    EXPECT_DOUBLE_EQ(state.coupling->liquid_mass_inventory().totalMass(), initial_liquid.total_mass);
    EXPECT_DOUBLE_EQ(SurfaceGas::compartment(*gas, SurfaceGas::Phase::Dissolved), initial_dissolved);
    EXPECT_DOUBLE_EQ(SurfaceGas::escaped(*gas), initial_escape);
    EXPECT_EQ(state.coupling->planar_ale_diagnostics().rejected_transactions, 1U);
    EXPECT_TRUE(state.solver->last_step_statistics().converged);
    expect_zero_relative_top_flux(state);

    // A later rejected step must retain the preceding accepted numerical
    // report; begin_step() must not make a cleared trial report observable.
    const auto accepted_statistics = state.solver->last_step_statistics();
    const auto accepted_volume_residuals = state.solver->last_volume_continuity_residuals();
    auto invalid_pressure_options = state.solver->pressure_linear_solver_options();
    invalid_pressure_options.max_iterations = 0;
    state.solver->set_pressure_linear_solver_options(invalid_pressure_options);
    EXPECT_THROW(state.coupling->step(), std::invalid_argument);
    const auto& restored_statistics = state.solver->last_step_statistics();
    EXPECT_EQ(restored_statistics.converged, accepted_statistics.converged);
    EXPECT_EQ(restored_statistics.nonlinear_iterations, accepted_statistics.nonlinear_iterations);
    EXPECT_EQ(restored_statistics.linear_solves, accepted_statistics.linear_solves);
    EXPECT_EQ(restored_statistics.krylov_iterations, accepted_statistics.krylov_iterations);
    EXPECT_DOUBLE_EQ(restored_statistics.achieved_tolerance, accepted_statistics.achieved_tolerance);
    EXPECT_DOUBLE_EQ(restored_statistics.momentum, accepted_statistics.momentum);
    EXPECT_DOUBLE_EQ(restored_statistics.pressure, accepted_statistics.pressure);
    EXPECT_DOUBLE_EQ(restored_statistics.temperature, accepted_statistics.temperature);
    EXPECT_DOUBLE_EQ(restored_statistics.continuity, accepted_statistics.continuity);
    const auto& restored_volume_residuals = state.solver->last_volume_continuity_residuals();
    EXPECT_DOUBLE_EQ(restored_volume_residuals.l2, accepted_volume_residuals.l2);
    EXPECT_DOUBLE_EQ(restored_volume_residuals.maximum, accepted_volume_residuals.maximum);
    EXPECT_DOUBLE_EQ(restored_volume_residuals.normalized_l2, accepted_volume_residuals.normalized_l2);
    EXPECT_DOUBLE_EQ(restored_volume_residuals.normalization, accepted_volume_residuals.normalization);
}

TEST(BoussinesqPlanarALETest, PressureSolveFailureInsideTrialRollsBackAndCanRetry)
{
    for (const auto method :
        {SimpleFluid::PressureProjectionMethod::Anderson, SimpleFluid::PressureProjectionMethod::FullOperator})
    {
        SCOPED_TRACE(static_cast<int>(method));
        auto state = make_case(Coupling::PISO, 0.0, 3);
        if (method == SimpleFluid::PressureProjectionMethod::FullOperator)
        {
            auto options = state.solver->pressure_linear_solver_options();
            options.backend = SimpleFluid::LinearSolverBackend::BiCGStab;
            options.preconditioner = SimpleFluid::LinearPreconditioner::ILUT;
            state.solver->set_pressure_linear_solver_options(options);
        }
        state.solver->set_pressure_projection_method(method);
        const auto geometry = capture_geometry(*state.mesh);
        const auto primary = capture_primary(*state.solver);
        const auto initial_time = state.solver->time();
        const auto initial_step = state.solver->step_index();
        const auto initial_history = state.coupling->free_surface_history().size();
        const auto initial_surface = state.coupling->free_surface_diagnostics();
        const auto initial_liquid = state.coupling->liquid_mass_inventory().diagnostics();
        const auto initial_liquid_field =
            capture_owned_values(state.coupling->liquid_mass_inventory().cellMassInventory());
        const auto initial_density = capture_owned_values(state.coupling->liquid_mass_inventory().pureLiquidDensity());
        const auto initial_clear_level_field = capture_owned_values(state.coupling->clear_level());
        const auto initial_pool_level_field = capture_owned_values(state.coupling->pool_level());
        const auto initial_headspace_pressure_field = capture_owned_values(state.coupling->headspace_pressure());
        const auto initial_pool_occupancy_field = capture_owned_values(state.coupling->pool_occupancy());
        const auto initial_absolute_flux = capture_owned_face_values(state.solver->pressure_corrected_face_fluxes());

        state.solver->reset_solver_phase_timings();
        const auto valid_pressure_options = state.solver->pressure_linear_solver_options();
        auto invalid_pressure_options = valid_pressure_options;
        invalid_pressure_options.max_iterations = 0;
        state.solver->set_pressure_linear_solver_options(invalid_pressure_options);

        std::string failure;
        try
        {
            state.coupling->step();
            FAIL() << "Expected the in-trial pressure solve to reject its policy.";
        }
        catch (const std::invalid_argument& error)
        {
            failure = error.what();
        }

        EXPECT_NE(failure.find("BelosLinearSolver requires positive maximum iterations"), std::string::npos) << failure;
        EXPECT_EQ(state.solver->solver_phase_timing(SimpleFluid::SolverPhase::Step).calls, 1u);
        EXPECT_EQ(state.solver->solver_phase_timing(SimpleFluid::SolverPhase::ALE).calls, 1u);
        EXPECT_GT(state.solver->solver_phase_timing(SimpleFluid::SolverPhase::PressureProjection).calls, 0u);
        const auto rejected_trial_calls = state.solver->solver_phase_timing(SimpleFluid::SolverPhase::ALETrial).calls;
        EXPECT_GT(rejected_trial_calls, 0u);
        expect_geometry_restored(*state.mesh, geometry);
        expect_primary_restored(*state.solver, primary);
        EXPECT_DOUBLE_EQ(state.solver->time(), initial_time);
        EXPECT_EQ(state.solver->step_index(), initial_step);
        EXPECT_EQ(state.coupling->free_surface_history().size(), initial_history);

        const auto restored_surface = state.coupling->free_surface_diagnostics();
        EXPECT_DOUBLE_EQ(restored_surface.clear_level, initial_surface.clear_level);
        EXPECT_DOUBLE_EQ(restored_surface.pool_level, initial_surface.pool_level);
        EXPECT_DOUBLE_EQ(restored_surface.liquid_volume, initial_surface.liquid_volume);
        EXPECT_DOUBLE_EQ(restored_surface.pool_volume, initial_surface.pool_volume);
        EXPECT_DOUBLE_EQ(restored_surface.headspace.pressure, initial_surface.headspace.pressure);
        const auto restored_liquid = state.coupling->liquid_mass_inventory().diagnostics();
        EXPECT_DOUBLE_EQ(restored_liquid.total_mass, initial_liquid.total_mass);
        EXPECT_DOUBLE_EQ(restored_liquid.liquid_volume, initial_liquid.liquid_volume);
        expect_owned_values(state.coupling->liquid_mass_inventory().cellMassInventory(), initial_liquid_field);
        expect_owned_values(state.coupling->liquid_mass_inventory().pureLiquidDensity(), initial_density);
        expect_owned_values(state.coupling->clear_level(), initial_clear_level_field);
        expect_owned_values(state.coupling->pool_level(), initial_pool_level_field);
        expect_owned_values(state.coupling->headspace_pressure(), initial_headspace_pressure_field);
        expect_owned_values(state.coupling->pool_occupancy(), initial_pool_occupancy_field);
        expect_owned_face_values(state.solver->pressure_corrected_face_fluxes(), initial_absolute_flux);
        EXPECT_EQ(state.coupling->planar_ale_diagnostics().rejected_transactions, 1U);
        EXPECT_EQ(state.coupling->planar_ale_diagnostics().last_rejection_reason, failure);

        state.solver->set_pressure_linear_solver_options(valid_pressure_options);
        ASSERT_NO_THROW(state.coupling->step());
        EXPECT_EQ(state.solver->solver_phase_timing(SimpleFluid::SolverPhase::Step).calls, 2u);
        EXPECT_EQ(state.solver->solver_phase_timing(SimpleFluid::SolverPhase::ALE).calls, 2u);
        EXPECT_GT(state.solver->solver_phase_timing(SimpleFluid::SolverPhase::ALETrial).calls, rejected_trial_calls);

        EXPECT_EQ(state.solver->step_index(), initial_step + 1);
        EXPECT_NEAR(state.solver->time(), initial_time + 1.0e-2, 1.0e-15);
        EXPECT_EQ(state.coupling->free_surface_history().size(), initial_history + 1);
        EXPECT_DOUBLE_EQ(top_elevation(*state.mesh), initial_surface.pool_level);
        EXPECT_DOUBLE_EQ(state.coupling->liquid_mass_inventory().totalMass(), initial_liquid.total_mass);
        EXPECT_EQ(state.coupling->planar_ale_diagnostics().rejected_transactions, 1U);
        EXPECT_TRUE(state.solver->last_step_statistics().converged);
        expect_zero_relative_top_flux(state);
    }
}

enum class MatrixMeshFamily
{
    Cartesian,
    Cylindrical,
    SemiStructured,
    Composite
};

struct MatrixCase
{
    MatrixMeshFamily family = MatrixMeshFamily::Cartesian;
    SimpleFluid::Dimension axis = SimpleFluid::Dimension::Z;
    const char* moving_boundary = "zmax";
    double cross_section_area = 1.0;
    bool single_layer_xy_partition = false;
};

SimpleFluid::SP<Handle> make_matrix_mesh(const MatrixCase& test_case)
{
    switch (test_case.family)
    {
        case MatrixMeshFamily::Cartesian: {
            SimpleFluid::Vec3D<SimpleFluid::ArrReal> edges{{{0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0}}};
            edges[static_cast<size_t>(test_case.axis)] = {0.0, 0.5, 1.0};
            return std::make_shared<Handle>(
                std::make_shared<SimpleFluid::Meshes::OrthogonalCartesian3D>(std::move(edges)));
        }
        case MatrixMeshFamily::Cylindrical:
            return std::make_shared<Handle>(
                std::make_shared<SimpleFluid::Meshes::OrthogonalCylindrial3D>(SimpleFluid::Vec3D<SimpleFluid::ArrReal>{
                    {{1.0, 2.0}, {0.0, 0.5 * std::numbers::pi}, {0.0, 0.5, 1.0}}}));
        case MatrixMeshFamily::Composite:
            return std::make_shared<Handle>(std::make_shared<SimpleFluid::Meshes::MultiRegionMesh>(
                std::vector<SimpleFluid::Meshes::MultiRegionMesh::Region>{
                    SimpleFluid::Meshes::cartesian_region("left", {{{0, 0.5}, {0, 1}, {0, 0.5, 1}}}),
                    SimpleFluid::Meshes::cartesian_region("right", {{{0.5, 1}, {0, 1}, {0, 0.5, 1}}})},
                std::vector<SimpleFluid::Meshes::MultiRegionMesh::Interface>{
                    SimpleFluid::Meshes::StructuredPatchInterface{{0, 1}, {1, 0}}},
                SimpleFluid::Meshes::InterfaceTolerance{},
                SimpleFluid::Meshes::MultiRegionMesh::BoundaryNamePolicy::MergeMatchingNames));
        case MatrixMeshFamily::SemiStructured: {
            Handle::DistributionOptions distribution;
            distribution.allow_empty_partitions = true;
            if (test_case.single_layer_xy_partition)
                return std::make_shared<Handle>(
                    std::make_shared<SimpleFluid::Meshes::SemiStructuredXY_Z>(
                        SimpleFluid::Arr<SimpleFluid::Meshes::SemiStructuredXY_Z::Vec3>{
                            {0., 0., 0.}, {.45, 0., 0.}, {1., 0., 0.}, {0., 1., 0.}, {.55, 1., 0.}, {1., 1., 0.}},
                        SimpleFluid::Arr<SimpleFluid::Arr<unsigned>>{{0, 1, 4, 3}, {1, 2, 5, 4}},
                        SimpleFluid::ArrReal{0., 1.}),
                    distribution);
            return std::make_shared<Handle>(
                std::make_shared<SimpleFluid::Meshes::SemiStructuredXY_Z>(
                    SimpleFluid::Arr<SimpleFluid::Meshes::SemiStructuredXY_Z::Vec3>{
                        {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 1.0, 0.0}, {0.0, 1.0, 0.0}},
                    SimpleFluid::Arr<SimpleFluid::Arr<unsigned>>{{0, 1, 2, 3}}, SimpleFluid::ArrReal{0.0, 0.5, 1.0}),
                distribution);
        }
    }
    throw std::logic_error("Unknown planar-ALE support-matrix mesh family.");
}

SimpleFluid::BoundaryConditionSet matrix_boundaries(const Handle& mesh, const std::string& moving_boundary)
{
    SimpleFluid::BoundaryConditionSet boundaries;
    for (const auto& [batch_id, batch] : mesh.boundary_batches())
    {
        (void) batch;
        const auto name = mesh.boundary_batch_name(batch_id);
        boundaries.temperature[name] = {SimpleFluid::BoundaryConditionType::Neumann, 0.0};
        boundaries.velocity[name] = {SimpleFluid::BoundaryConditionType::NoSlip, {}};
        boundaries.pressure[name] = {SimpleFluid::BoundaryConditionType::Neumann, 0.0};
    }
    boundaries.velocity[moving_boundary] = {SimpleFluid::BoundaryConditionType::Slip, {}};
    boundaries.pressure[moving_boundary] = {SimpleFluid::BoundaryConditionType::Dirichlet, 0.0};
    return boundaries;
}

SimpleFluid::TimeStepperOptions matrix_time_options(SimpleFluid::Dimension gravity_axis)
{
    auto options = time_options(Coupling::PISO);
    options.gravity_x = 0.0;
    options.gravity_y = 0.0;
    options.gravity_z = 0.0;
    switch (gravity_axis)
    {
        case SimpleFluid::Dimension::X:
            options.gravity_x = -9.81;
            break;
        case SimpleFluid::Dimension::Y:
            options.gravity_y = -9.81;
            break;
        case SimpleFluid::Dimension::Z:
            options.gravity_z = -9.81;
            break;
    }
    return options;
}

SimpleFluid::FreeSurfaceOptions matrix_free_surface_options(const MatrixCase& test_case)
{
    auto options = free_surface_options(5);
    options.gravity_axis = test_case.axis;
    options.initial_liquid_volume = test_case.cross_section_area;
    options.vessel.cross_section_area = test_case.cross_section_area;
    options.vessel.total_internal_volume = 2.0 * test_case.cross_section_area;
    options.ale.top_boundary = test_case.moving_boundary;
    return options;
}

struct MatrixConfiguredCase
{
    SimpleFluid::SP<Handle> mesh;
    std::shared_ptr<Solver> solver;
    std::unique_ptr<SimpleFluid::MultiphysicsSolverCoupler<Pack>> coupling;
    MatrixCase definition;
};

MatrixConfiguredCase configure_matrix_case(const MatrixCase& test_case, double power_density,
    Coupling coupling = Coupling::PISO, SimpleFluid::test::CoupledBackendSelection selection = {},
    SimpleFluid::FVM::CellGradientScheme gradient = SimpleFluid::FVM::CellGradientScheme::LeastSquares)
{
    auto mesh = make_matrix_mesh(test_case);
    SimpleFluid::LinearSolverOptions linear_options;
    linear_options.tolerance = 1.0e-13;
    linear_options.max_iterations = 500;
    auto options = SimpleFluid::test::with_coupled_backend(matrix_time_options(test_case.axis), selection);
    options.pressure_velocity_coupling = coupling;
    options.pressure_gradient_scheme = gradient;
    auto solver = std::make_shared<Solver>(
        mesh, matrix_boundaries(*mesh, test_case.moving_boundary), options, linear_options, physical_options());
    auto solver_coupling = std::make_unique<SimpleFluid::MultiphysicsSolverCoupler<Pack>>(solver);
    solver_coupling->configure_material_feedback(material_feedback_options());
    solver->add_temperature_source("matrix_uniform_heat", power_density);

    Handle::Vec3 direction{};
    direction.component(static_cast<size_t>(test_case.axis)) = 1.0;
    solver_coupling->initialize_linear_temperature(direction, 300.0, 300.0);
    if (solver_coupling->configure_free_surface(matrix_free_surface_options(test_case)) == nullptr)
    {
        throw std::logic_error("The planar-ALE support-matrix case did not create a model.");
    }
    return {std::move(mesh), std::move(solver), std::move(solver_coupling), test_case};
}

double boundary_elevation(const Handle& mesh, const MatrixCase& test_case)
{
    const auto axis = static_cast<size_t>(test_case.axis);
    double local_minimum = std::numeric_limits<double>::infinity();
    double local_maximum = -std::numeric_limits<double>::infinity();
    int local_faces = 0;
    for (const auto& [batch_id, batch] : mesh.boundary_batches())
    {
        if (mesh.boundary_batch_name(batch_id) != test_case.moving_boundary)
        {
            continue;
        }
        for (const auto face_lid : batch.face_lids)
        {
            if (!mesh.is_owned_face(face_lid))
            {
                continue;
            }
            const auto elevation = mesh.face_centroid(face_lid).component(axis);
            local_minimum = std::min(local_minimum, elevation);
            local_maximum = std::max(local_maximum, elevation);
            ++local_faces;
        }
    }

    double global_minimum{};
    double global_maximum{};
    int global_faces = 0;
    const auto communicator = mesh.owned_cell_map()->getComm();
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, 1, &local_minimum, &global_minimum);
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_maximum, &global_maximum);
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_SUM, 1, &local_faces, &global_faces);
    if (global_faces == 0 || !std::isfinite(global_minimum) || !std::isfinite(global_maximum))
    {
        throw std::logic_error("The support-matrix moving boundary has no owned face.");
    }
    EXPECT_NEAR(global_minimum, global_maximum, 1.0e-14);
    return global_maximum;
}

void expect_matrix_top_kinematics(const MatrixConfiguredCase& state, double old_surface_elevation, double time_step)
{
    const auto& absolute = state.solver->pressure_corrected_face_fluxes();
    const auto& relative = state.coupling->mesh_relative_face_fluxes();
    const auto new_surface_elevation = boundary_elevation(*state.mesh, state.definition);
    const auto speed = (new_surface_elevation - old_surface_elevation) / time_step;

    double local_absolute_error = 0.0;
    int local_relative_not_exactly_zero = 0;
    int local_faces = 0;
    for (const auto& [batch_id, batch] : state.mesh->boundary_batches())
    {
        if (state.mesh->boundary_batch_name(batch_id) != state.definition.moving_boundary)
        {
            continue;
        }
        for (const auto face_lid : batch.face_lids)
        {
            if (!absolute.is_owned_face(face_lid))
            {
                continue;
            }
            const auto expected_mesh_flux = speed * state.mesh->face_area(face_lid);
            local_absolute_error =
                std::max(local_absolute_error, std::abs(absolute.value(face_lid) - expected_mesh_flux));
            local_relative_not_exactly_zero = local_relative_not_exactly_zero || relative.value(face_lid) != 0.0;
            ++local_faces;
        }
    }

    double global_absolute_error = 0.0;
    int any_relative_not_exactly_zero = 0;
    int global_faces = 0;
    const auto communicator = state.mesh->owned_cell_map()->getComm();
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_absolute_error, &global_absolute_error);
    Teuchos::reduceAll(
        *communicator, Teuchos::REDUCE_MAX, 1, &local_relative_not_exactly_zero, &any_relative_not_exactly_zero);
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_SUM, 1, &local_faces, &global_faces);
    EXPECT_GT(global_faces, 0);
    EXPECT_LE(global_absolute_error, 1.0e-12);
    EXPECT_EQ(any_relative_not_exactly_zero, 0);
}

void exercise_supported_matrix_case(const MatrixCase& test_case, Coupling coupling = Coupling::PISO,
    SimpleFluid::test::CoupledBackendSelection selection = {},
    SimpleFluid::FVM::CellGradientScheme gradient = SimpleFluid::FVM::CellGradientScheme::LeastSquares)
{
    constexpr double power_density = 1.0e-3;
    constexpr double time_step = 1.0e-2;
    auto state = configure_matrix_case(test_case, power_density, coupling, selection, gradient);
    if (test_case.family == MatrixMeshFamily::SemiStructured)
    {
        const auto comm = state.mesh->owned_cell_map()->getComm();
        const int local_empty = state.mesh->num_owned_cells() == 0 ? 1 : 0;
        int empty = 0;
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_SUM, 1, &local_empty, &empty);
        EXPECT_EQ(empty, std::max(0, comm->getSize() - 2));
    }
    const auto old_epoch = state.mesh->geometry_epoch();
    const auto old_surface = boundary_elevation(*state.mesh, test_case);
    const auto old_volume = global_mesh_volume(*state.mesh);
    const auto old_mass = state.coupling->liquid_mass_inventory().totalMass();

    ASSERT_TRUE(state.coupling->planar_ale_enabled());
    ASSERT_NO_THROW(state.coupling->step());

    const auto new_surface = boundary_elevation(*state.mesh, test_case);
    const auto new_volume = global_mesh_volume(*state.mesh);
    const auto surface = state.coupling->free_surface_diagnostics();
    const auto& diagnostics = state.coupling->planar_ale_diagnostics();
    record_ale_residuals(diagnostics);
    EXPECT_EQ(state.solver->step_index(), 1);
    EXPECT_NEAR(state.solver->time(), time_step, 1.0e-15);
    EXPECT_GT(state.mesh->geometry_epoch(), old_epoch);
    EXPECT_GT(new_surface, old_surface);
    EXPECT_GT(new_volume, old_volume);
    EXPECT_NEAR(surface.pool_level, new_surface, 2.0e-11);
    EXPECT_NEAR(surface.pool_volume, new_volume, 2.0e-11);
    EXPECT_NEAR(new_volume, test_case.cross_section_area * new_surface, 2.0e-11);
    EXPECT_NEAR(state.coupling->liquid_mass_inventory().totalMass(), old_mass, 2.0e-11);
    EXPECT_TRUE(state.solver->last_step_statistics().converged);
    EXPECT_TRUE(diagnostics.initialized);
    EXPECT_GE(diagnostics.outer_correctors, 2);
    EXPECT_LE(diagnostics.outer_correctors, 5);
    EXPECT_NEAR(diagnostics.old_mesh_volume, old_volume, 2.0e-13);
    EXPECT_NEAR(diagnostics.new_mesh_volume, new_volume, 2.0e-13);
    EXPECT_NEAR(diagnostics.mesh_vessel_mismatch, 0.0, 2.0e-11);
    EXPECT_NEAR(diagnostics.maximum_gcl_residual, 0.0, 2.0e-12);
    EXPECT_NEAR(diagnostics.volume_source.source_pool_closure_residual, 0.0, 2.0e-10);
    EXPECT_LE(diagnostics.continuity.maximum, 5.0e-10);
    EXPECT_LE(state.solver->last_volume_continuity_residuals().maximum, 5.0e-10);
    expect_matrix_top_kinematics(state, old_surface, time_step);
}

TEST(BoussinesqPlanarALESupportMatrixTest, CoupledBackendsCoverSupportedMotionAxes)
{
    const MatrixCase cases[] = {{MatrixMeshFamily::Cartesian, SimpleFluid::Dimension::X, "xmax", 1.},
        {MatrixMeshFamily::Cartesian, SimpleFluid::Dimension::Y, "ymax", 1.},
        {MatrixMeshFamily::Cartesian, SimpleFluid::Dimension::Z, "zmax", 1.},
        {MatrixMeshFamily::Cylindrical, SimpleFluid::Dimension::Z, "zmax", .75 * std::numbers::pi}};
    for (const auto& definition : cases)
        for (const auto selection : SimpleFluid::test::coupled_backend_selections)
            for (const auto gradient :
                {SimpleFluid::FVM::CellGradientScheme::LeastSquares, SimpleFluid::FVM::CellGradientScheme::GaussLinear})
            {
                SCOPED_TRACE(static_cast<int>(definition.family));
                SCOPED_TRACE(static_cast<int>(definition.axis));
                SCOPED_TRACE(SimpleFluid::test::backend_name(selection));
                SCOPED_TRACE(static_cast<int>(gradient));
                exercise_supported_matrix_case(definition, Coupling::CoupledKrylov, selection, gradient);
            }
}

TEST(BoussinesqPlanarALESupportMatrixTest, CoupledBackendsCoverSemiStructuredMotion)
{
    for (const auto selection : SimpleFluid::test::coupled_backend_selections)
        for (const auto gradient :
            {SimpleFluid::FVM::CellGradientScheme::LeastSquares, SimpleFluid::FVM::CellGradientScheme::GaussLinear})
        {
            SCOPED_TRACE(SimpleFluid::test::backend_name(selection));
            exercise_supported_matrix_case({MatrixMeshFamily::SemiStructured, SimpleFluid::Dimension::Z, "zmax", 1.},
                Coupling::CoupledKrylov, selection, gradient);
        }
}

TEST(BoussinesqPlanarALESupportMatrixTest, AcceptsCompositeAxialMotion)
{
    for (const auto coupling : {Coupling::PISO, Coupling::CoupledKrylov})
        for (const auto selection : SimpleFluid::test::backends_for(coupling))
            exercise_supported_matrix_case(
                {MatrixMeshFamily::Composite, SimpleFluid::Dimension::Z, "zmax", 1.0}, coupling, selection);
}

TEST(BoussinesqPlanarALESupportMatrixTest, AcceptsCartesianMotionAndGravityAlongX)
{
    exercise_supported_matrix_case({MatrixMeshFamily::Cartesian, SimpleFluid::Dimension::X, "xmax", 1.0});
}

TEST(BoussinesqPlanarALESupportMatrixTest, AcceptsCartesianMotionAndGravityAlongY)
{
    exercise_supported_matrix_case({MatrixMeshFamily::Cartesian, SimpleFluid::Dimension::Y, "ymax", 1.0});
}

TEST(BoussinesqPlanarALESupportMatrixTest, AcceptsCylindricalAxialMotionAndGravityAlongZ)
{
    constexpr double area = 0.75 * std::numbers::pi;
    exercise_supported_matrix_case({MatrixMeshFamily::Cylindrical, SimpleFluid::Dimension::Z, "zmax", area});
}

TEST(BoussinesqPlanarALESupportMatrixTest, AcceptsSemiStructuredAxialMotionAndGravityAlongZ)
{
    exercise_supported_matrix_case({MatrixMeshFamily::SemiStructured, SimpleFluid::Dimension::Z, "zmax", 1.0});
}

TEST(BoussinesqPlanarALESupportMatrixTest, AcceptsSemiStructuredSingleLayerXYPartition)
{
    exercise_supported_matrix_case({MatrixMeshFamily::SemiStructured, SimpleFluid::Dimension::Z, "zmax", 1.0, true});
}

TEST(BoussinesqPlanarALESupportMatrixTest, SemiStructuredTrialFailureRestoresGeometryFieldsAndCanRetry)
{
    auto state =
        configure_matrix_case({MatrixMeshFamily::SemiStructured, SimpleFluid::Dimension::Z, "zmax", 1.0, true}, 1.e-3);
    const auto geometry = capture_geometry(*state.mesh);
    const auto primary = capture_primary(*state.solver);
    const auto initial_epoch = state.mesh->geometry_epoch();
    const auto initial_time = state.solver->time();
    const auto initial_mass = state.coupling->liquid_mass_inventory().totalMass();
    const auto initial_history = state.coupling->free_surface_history().size();
    const auto valid = state.solver->pressure_linear_solver_options();
    auto invalid = valid;
    invalid.max_iterations = 0;
    state.solver->set_pressure_linear_solver_options(invalid);
    EXPECT_THROW(state.coupling->step(), std::invalid_argument);
    EXPECT_GT(state.mesh->geometry_epoch(), initial_epoch);
    expect_geometry_restored(*state.mesh, geometry);
    expect_primary_restored(*state.solver, primary);
    EXPECT_DOUBLE_EQ(state.solver->time(), initial_time);
    EXPECT_DOUBLE_EQ(state.coupling->liquid_mass_inventory().totalMass(), initial_mass);
    EXPECT_EQ(state.coupling->free_surface_history().size(), initial_history);
    state.solver->set_pressure_linear_solver_options(valid);
    ASSERT_NO_THROW(state.coupling->step());
    EXPECT_EQ(state.solver->step_index(), 1);
    EXPECT_EQ(state.coupling->free_surface_history().size(), initial_history + 1);
    EXPECT_NEAR(state.coupling->liquid_mass_inventory().totalMass(), initial_mass, 2.e-11);
    EXPECT_LE(state.coupling->planar_ale_diagnostics().continuity.maximum, 5.e-10);
}

void expect_nonaxial_family_rejected(MatrixCase test_case)
{
    auto mesh = make_matrix_mesh(test_case);
    SimpleFluid::LinearSolverOptions linear_options;
    auto solver = std::make_shared<Solver>(mesh, matrix_boundaries(*mesh, test_case.moving_boundary),
        matrix_time_options(test_case.axis), linear_options, physical_options());
    auto solver_coupling = std::make_unique<SimpleFluid::MultiphysicsSolverCoupler<Pack>>(solver);
    solver_coupling->configure_material_feedback(material_feedback_options());
    solver_coupling->initialize_linear_temperature({0.0, 0.0, 1.0}, 300.0, 300.0);

    std::string diagnostic;
    try
    {
        static_cast<void>(solver_coupling->configure_free_surface(matrix_free_surface_options(test_case)));
        FAIL() << "Expected a nonaxial planar-ALE mesh family to be rejected.";
    }
    catch (const std::invalid_argument& error)
    {
        diagnostic = error.what();
    }
    EXPECT_NE(diagnostic.find("axial"), std::string::npos) << diagnostic;
    EXPECT_FALSE(solver_coupling->planar_ale_enabled());
    EXPECT_EQ(solver_coupling->find_free_surface_model(), nullptr);
}

TEST(BoussinesqPlanarALESupportMatrixTest, RejectsNonaxialCylindricalMotion)
{
    constexpr double area = 0.75 * std::numbers::pi;
    expect_nonaxial_family_rejected({MatrixMeshFamily::Cylindrical, SimpleFluid::Dimension::X, "zmax", area});
}

TEST(BoussinesqPlanarALESupportMatrixTest, RejectsNonaxialSemiStructuredMotion)
{
    expect_nonaxial_family_rejected({MatrixMeshFamily::SemiStructured, SimpleFluid::Dimension::Y, "zmax", 1.0});
}

TEST(BoussinesqPlanarALESupportMatrixTest, RejectsUnsupportedVesselLiquidRangeAndHeadspaceOwnership)
{
    expect_free_surface_option_rejected(
        [](auto& options)
        {
            options.vessel.mode = SimpleFluid::VesselVolumeMapMode::Tabulated;
            options.vessel.height_table = {0.0, 1.0, 2.0};
            options.vessel.volume_table = {0.0, 1.0, 2.0};
        });
    expect_free_surface_option_rejected(
        [](auto& options) { options.liquid_mass.mode = SimpleFluid::LiquidVolumeMode::GlobalConstantMass; });
    expect_free_surface_option_rejected(
        [](auto& options) { options.range_policy = SimpleFluid::FreeSurfaceRangePolicy::ClampAndReport; });
    expect_free_surface_option_rejected(
        [](auto& options)
        {
            options.headspace.mode = SimpleFluid::HeadspaceMode::Closed;
            options.headspace.total_internal_volume = 2.0;
        });
    expect_free_surface_option_rejected(
        [](auto& options) { options.headspace.temperature_mode = SimpleFluid::HeadspaceTemperatureMode::BulkLiquid; });
}

TEST(BoussinesqPlanarALESupportMatrixTest, RejectsUnmigratedOptionalTransportModelsBeforeMotion)
{
    expect_active_model_rejected([](SimpleFluid::MultiphysicsSolverCoupler<Pack>& coupling)
        { coupling.configure_scalar_void_fraction(SimpleFluid::ScalarVoidFractionOptions{}); });
    expect_active_model_rejected(
        [](SimpleFluid::MultiphysicsSolverCoupler<Pack>& coupling)
        {
            SimpleFluid::BoilingSourceOptions options;
            options.enable_bulk_boiling = true;
            coupling.configure_boiling_source(options);
        });
    expect_active_model_rejected(
        [](SimpleFluid::MultiphysicsSolverCoupler<Pack>& coupling)
        {
            SimpleFluid::TurbulenceModelOptions options;
            options.model = SimpleFluid::TurbulenceModelType::StandardKEpsilon;
            coupling.boussinesq_solver().configure_turbulence(options);
        });
    expect_active_model_rejected([](SimpleFluid::MultiphysicsSolverCoupler<Pack>& coupling)
        { coupling.set_material_updater([](const auto&, auto&) {}); });
    expect_active_model_rejected([](SimpleFluid::MultiphysicsSolverCoupler<Pack>& coupling)
        { coupling.add_temperature_source("dynamic_source", 0.0).set_updater([](const auto&, auto&) {}); });
}

TEST(BoussinesqPlanarALESupportMatrixTest, RejectsNonadiabaticAndOpenNonmovingBoundaries)
{
    for (int scenario = 0; scenario < 2; ++scenario)
    {
        auto boundaries = planar_boundaries();
        if (scenario == 0)
        {
            boundaries.temperature["xmin"] = {SimpleFluid::BoundaryConditionType::Dirichlet, 300.0};
        }
        else
        {
            boundaries.velocity["xmax"] = {SimpleFluid::BoundaryConditionType::Dirichlet, Handle::Vec3{1.0, 0.0, 0.0}};
        }
        auto mesh = make_column();
        auto solver = std::make_shared<Solver>(
            mesh, boundaries, time_options(Coupling::PISO), SimpleFluid::LinearSolverOptions{}, physical_options());
        auto solver_coupling = std::make_unique<SimpleFluid::MultiphysicsSolverCoupler<Pack>>(solver);
        solver_coupling->configure_material_feedback(material_feedback_options());
        solver_coupling->initialize_linear_temperature({0.0, 0.0, 1.0}, 300.0, 300.0);
        EXPECT_THROW(
            static_cast<void>(solver_coupling->configure_free_surface(free_surface_options(4))), std::invalid_argument);
        EXPECT_FALSE(solver_coupling->planar_ale_enabled());
        EXPECT_EQ(solver_coupling->find_free_surface_model(), nullptr);
    }
}

TEST(BoussinesqPlanarALESupportMatrixTest, AcceptsTypedIndependentGasWithoutPrescribedHeatSourceAtSetup)
{
    auto mesh = make_column();
    auto solver = std::make_shared<Solver>(mesh, planar_boundaries(), time_options(Coupling::PISO),
        SimpleFluid::LinearSolverOptions{}, physical_options());
    auto solver_coupling = std::make_unique<SimpleFluid::MultiphysicsSolverCoupler<Pack>>(solver);
    solver_coupling->configure_material_feedback(material_feedback_options());
    solver_coupling->configure_reacting_gas(gas_options());
    solver_coupling->initialize_linear_temperature({0.0, 0.0, 1.0}, 300.0, 300.0);
    ASSERT_NE(solver_coupling->configure_free_surface(free_surface_options(4)), nullptr);
    EXPECT_TRUE(solver_coupling->planar_ale_enabled());
    EXPECT_NO_THROW(solver_coupling->step());
    EXPECT_DOUBLE_EQ(SurfaceGas::supplied(*solver_coupling->find_reacting_gas_model()), 0);
}

TEST(BoussinesqPlanarALESupportMatrixTest, RejectsTypedReactingGasWithOnlyOneOuterCorrector)
{
    auto mesh = make_column();
    auto solver = std::make_shared<Solver>(mesh, planar_boundaries(), time_options(Coupling::PISO),
        SimpleFluid::LinearSolverOptions{}, physical_options());
    auto solver_coupling = std::make_unique<SimpleFluid::MultiphysicsSolverCoupler<Pack>>(solver);
    solver_coupling->configure_material_feedback(material_feedback_options());
    solver_coupling->add_prescribed_heat_source().initialize_constant(0.0);
    solver_coupling->configure_reacting_gas(gas_options());
    solver_coupling->initialize_linear_temperature({0.0, 0.0, 1.0}, 300.0, 300.0);
    auto options = free_surface_options(1);
    EXPECT_THROW(static_cast<void>(solver_coupling->configure_free_surface(options)), std::invalid_argument);
    EXPECT_FALSE(solver_coupling->planar_ale_enabled());
    EXPECT_EQ(solver_coupling->find_free_surface_model(), nullptr);
}

TEST(BoussinesqPlanarALESupportMatrixTest, RejectsGeometryDependentPrescribedHeatProfileBeforeMotion)
{
    auto state = make_case(Coupling::PISO, 0.0, 5, true);
    auto* prescribed_heat = state.coupling->find_prescribed_heat_source();
    ASSERT_NE(prescribed_heat, nullptr);
    prescribed_heat->initialize_gaussian(1.0, Handle::Vec3{0.5, 0.5, 0.0}, Handle::Vec3{1.0, 1.0, 0.5});
    const auto geometry = capture_geometry(*state.mesh);
    const auto primary = capture_primary(*state.solver);

    EXPECT_THROW(state.coupling->step(), std::invalid_argument);
    EXPECT_EQ(state.solver->step_index(), 0);
    EXPECT_DOUBLE_EQ(state.solver->time(), 0.0);
    EXPECT_EQ(state.mesh->geometry_epoch(), geometry.epoch);
    expect_primary_restored(*state.solver, primary);
}

TEST(BoussinesqPlanarALESupportMatrixTest, RejectsGeometryDependentThermalPrescribedHeatProfileWithoutReactingGas)
{
    auto state = make_case(Coupling::PISO, 0.0, 5);
    auto& prescribed_heat = state.coupling->add_prescribed_heat_source();
    prescribed_heat.initialize_gaussian(1.0, Handle::Vec3{0.5, 0.5, 0.0}, Handle::Vec3{1.0, 1.0, 0.5});
    const auto geometry = capture_geometry(*state.mesh);
    const auto primary = capture_primary(*state.solver);

    EXPECT_THROW(state.coupling->step(), std::invalid_argument);
    EXPECT_EQ(state.solver->step_index(), 0);
    EXPECT_DOUBLE_EQ(state.solver->time(), 0.0);
    EXPECT_EQ(state.mesh->geometry_epoch(), geometry.epoch);
    expect_primary_restored(*state.solver, primary);
}

TEST(BoussinesqPlanarALESupportMatrixTest, RejectsGravityThatIsNotInwardAndAxial)
{
    for (const auto gravity : {Handle::Vec3{-1.0, 0.0, 0.0}, Handle::Vec3{0.0, 0.0, 1.0}})
    {
        auto mesh = make_column();
        auto options = time_options(Coupling::PISO);
        options.gravity_x = gravity.x;
        options.gravity_y = gravity.y;
        options.gravity_z = gravity.z;
        auto solver = std::make_shared<Solver>(
            mesh, planar_boundaries(), options, SimpleFluid::LinearSolverOptions{}, physical_options());
        auto solver_coupling = std::make_unique<SimpleFluid::MultiphysicsSolverCoupler<Pack>>(solver);
        solver_coupling->configure_material_feedback(material_feedback_options());
        solver_coupling->initialize_linear_temperature({0.0, 0.0, 1.0}, 300.0, 300.0);
        EXPECT_THROW(
            static_cast<void>(solver_coupling->configure_free_surface(free_surface_options(4))), std::invalid_argument);
        EXPECT_FALSE(solver_coupling->planar_ale_enabled());
    }
}

TEST(BoussinesqPlanarALESupportMatrixTest, ConfigurationRejectsGeometryBeforePrimaryFieldsOrHistory)
{
    auto mesh = make_column();
    auto solver = std::make_shared<Solver>(mesh, planar_boundaries(), time_options(Coupling::PISO),
        SimpleFluid::LinearSolverOptions{}, physical_options());
    auto solver_coupling = std::make_unique<SimpleFluid::MultiphysicsSolverCoupler<Pack>>(solver);
    solver_coupling->configure_material_feedback(material_feedback_options());
    auto invalid_geometry = free_surface_options(4);
    invalid_geometry.vessel.cross_section_area = 2.0;
    invalid_geometry.vessel.total_internal_volume = 4.0;
    const auto initial_primary = capture_primary(*solver);
    EXPECT_THROW(static_cast<void>(solver_coupling->configure_free_surface(invalid_geometry)), std::invalid_argument);
    EXPECT_EQ(solver_coupling->find_free_surface_model(), nullptr);
    EXPECT_TRUE(solver_coupling->free_surface_history().empty());
    EXPECT_FALSE(solver_coupling->planar_ale_enabled());
    expect_primary_restored(*solver, initial_primary);
}

TEST(BoussinesqPlanarALESupportMatrixTest, CollectivelyRejectsRankDivergentRuntimeChoicesBeforeMotion)
{
    const auto communicator = Tpetra::getDefaultComm();
    if (communicator->getSize() != 2)
    {
        GTEST_SKIP() << "This collective preflight check requires two ranks.";
    }
    auto mesh = make_column();
    const auto coupling = communicator->getRank() == 0 ? Coupling::SIMPLE : Coupling::CoupledKrylov;
    auto solver = std::make_shared<Solver>(
        mesh, planar_boundaries(), time_options(coupling), SimpleFluid::LinearSolverOptions{}, physical_options());
    auto solver_coupling = std::make_unique<SimpleFluid::MultiphysicsSolverCoupler<Pack>>(solver);
    solver_coupling->configure_material_feedback(material_feedback_options());
    solver_coupling->initialize_linear_temperature({0.0, 0.0, 1.0}, 300.0, 300.0);
    EXPECT_THROW(
        static_cast<void>(solver_coupling->configure_free_surface(free_surface_options(4))), std::invalid_argument);
    EXPECT_FALSE(solver_coupling->planar_ale_enabled());
    EXPECT_EQ(solver_coupling->find_free_surface_model(), nullptr);
}

TEST(BoussinesqPlanarALESupportMatrixTest, RejectsRankDivergentLevelTolerancePolicyBeforeMotion)
{
    const auto comm = Tpetra::getDefaultComm();
    if (comm->getSize() != 2)
        GTEST_SKIP() << "Requires two ranks.";
    auto mesh = make_column();
    auto solver_shared = std::make_shared<Solver>(mesh, planar_boundaries(), time_options(Coupling::PISO),
        SimpleFluid::LinearSolverOptions{}, physical_options());
    auto& solver = *solver_shared;
    SimpleFluid::MultiphysicsSolverCoupler<Pack> solver_coupling(solver_shared);
    solver_coupling.configure_material_feedback(material_feedback_options());
    solver_coupling.initialize_linear_temperature({0.0, 0.0, 1.0}, 300.0, 300.0);
    auto options = free_surface_options(4);
    options.ale.level_tolerance_from_volume = comm->getRank() == 1;
    EXPECT_THROW(static_cast<void>(solver_coupling.configure_free_surface(options)), std::invalid_argument);
    EXPECT_FALSE(solver_coupling.planar_ale_enabled());
}

TEST(BoussinesqPlanarALESupportMatrixTest, RejectsRankDivergentAitkenOptionsBeforeMotion)
{
    const auto comm = Tpetra::getDefaultComm();
    if (comm->getSize() != 2)
        GTEST_SKIP() << "Requires two ranks.";
    auto state = make_case(Coupling::PISO, 0.0, 4);
    for (int choice = 0; choice < 4; ++choice)
    {
        auto options = free_surface_options(4);
        if (comm->getRank() == 1)
        {
            if (choice == 0)
                options.ale.aitken = true;
            if (choice == 1)
                options.ale.initial_relaxation = 0.8;
            if (choice == 2)
                options.ale.minimum_relaxation = 0.2;
            if (choice == 3)
            {
                options.ale.maximum_relaxation = 0.9;
                options.ale.initial_relaxation = 0.9;
            }
        }
        EXPECT_THROW(state.coupling->configure_free_surface(options), std::invalid_argument);
    }
}

TEST(BoussinesqPlanarALESupportMatrixTest, RejectsDivergentMomentumPolicyBeforeMotion)
{
    const auto comm = Tpetra::getDefaultComm();
    if (comm->getSize() != 2)
        GTEST_SKIP() << "Requires two ranks.";
    auto mesh = make_column();
    auto solver_shared = std::make_shared<Solver>(mesh, planar_boundaries(), time_options(Coupling::PISO),
        SimpleFluid::LinearSolverOptions{}, physical_options());
    auto& solver = *solver_shared;
    SimpleFluid::MultiphysicsSolverCoupler<Pack> solver_coupling(solver_shared);
    solver_coupling.configure_material_feedback(material_feedback_options());
    solver_coupling.initialize_linear_temperature({0.0, 0.0, 1.0}, 300.0, 300.0);
    auto momentum = solver.linear_solver_options();
    momentum.backend = SimpleFluid::LinearSolverBackend::BiCGStab;
    momentum.preconditioner = SimpleFluid::LinearPreconditioner::ILU0;
    solver.set_momentum_linear_solver_options(momentum);
    if (comm->getRank() == 1)
        solver.clear_momentum_linear_solver_options();
    EXPECT_THROW(
        static_cast<void>(solver_coupling.configure_free_surface(free_surface_options(4))), std::invalid_argument);
    EXPECT_FALSE(solver_coupling.planar_ale_enabled());
}

/** Integrate physical liquid sensible energy independently of the solver report. */
double coupling_sensible_energy(const ConfiguredCase& state)
{
    double local = 0.0;
    const auto& mass = state.coupling->liquid_mass_inventory().cellMassInventory();
    const auto& cp = state.solver->material_properties().specific_heat_capacity;
    for (size_t owned = 0; owned < state.mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(owned);
        local +=
            state.mesh->cell_volume(cell) * mass.value(cell) * cp.value(cell) * state.solver->temperature().value(cell);
    }
    double global = 0.0;
    Teuchos::reduceAll(*state.mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local, &global);
    return global;
}

TEST(BoussinesqCouplingIntervalTest, ReplaysMovingNonuniformEnergyAndGasAfterTwoAcceptedSubsteps)
{
    auto state = make_case(Coupling::PISO, 0.0, 25, true, 0.0, false, SimpleFluid::ReactingPressureMode::Constant,
        false, SimpleFluid::CoupledOperatorBackend::Assembled, SimpleFluid::CoupledWorkspacePolicy::CachedProducts,
        SimpleFluid::FVM::CellGradientScheme::LeastSquares, true);
    auto& solver = *state.solver;
    auto& solver_coupling = *state.coupling;
    auto& coupling = solver_coupling;
    auto* gas = coupling.find_reacting_gas_model();
    const auto initial_energy = coupling_sensible_energy(state);
    const auto initial_species_moles = gas->global_species_moles(SurfaceGas::gas_id);
    const auto initial_history = solver_coupling.free_surface_history().size();
    std::vector<double> energy(state.mesh->num_owned_cells());
    for (size_t owned = 0; owned < energy.size(); ++owned)
        energy[owned] = state.mesh->cell_centroid(static_cast<Pack::local_ordinal_type>(owned)).z < 0.5 ? 0.01 : 0.02;
    auto checkpoint = coupling.create_coupling_checkpoint();
    EXPECT_THROW(static_cast<void>(solver_coupling.create_coupling_checkpoint()), std::logic_error);
    solver.reset_solver_phase_timings();
    coupling.set_coupling_interval_energy(energy, 0.02);
    coupling.step();
    EXPECT_NEAR(solver_coupling.find_prescribed_heat_source()->integrated_power(), 1.5, 1.e-13);
    EXPECT_THROW(solver_coupling.accept_coupling_checkpoint(checkpoint), std::logic_error);
    EXPECT_THROW(solver_coupling.set_coupling_interval_energy(energy, 0.02), std::logic_error);
    solver_coupling.step();
    const auto accepted_time = solver.time();
    EXPECT_EQ(solver.solver_phase_timing(SimpleFluid::SolverPhase::GeometryRefresh).calls,
        solver.solver_phase_timing(SimpleFluid::SolverPhase::ALEGeometry).calls);
    EXPECT_GT(solver.solver_phase_timing(SimpleFluid::SolverPhase::ALERestore).calls, 0u);
    EXPECT_EQ(solver.solver_phase_timing(SimpleFluid::SolverPhase::GasRestore).calls,
        solver.solver_phase_timing(SimpleFluid::SolverPhase::ALERestore).calls);
    const auto accepted_level = top_elevation(*state.mesh);
    const auto accepted_energy = coupling_sensible_energy(state);
    const auto accepted_species_moles = gas->global_species_moles(SurfaceGas::gas_id);
    const auto accepted_generation = SurfaceGas::supplied(*gas);
    const auto advanced_epoch = state.mesh->geometry_epoch();
    const auto accepted_geometry = capture_geometry(*state.mesh);
    const auto accepted_primary = capture_primary(solver);
    const auto accepted_absolute_flux = capture_owned_face_values(solver.pressure_corrected_face_fluxes());
    const auto accepted_relative_flux = capture_owned_face_values(solver_coupling.mesh_relative_face_fluxes());
    const auto accepted_mass = capture_owned_values(solver_coupling.liquid_mass_inventory().cellMassInventory());
    const auto accepted_gas_fields = capture_gas_fields(*gas);
    const auto accepted_species_receipt = gas->species_event_receipt();
    const auto accepted_species_histories = gas->species_histories();
    const auto accepted_source_ledgers = gas->source_ledgers();
    const auto accepted_history = solver_coupling.free_surface_history();
    std::vector<double> accepted_temperature;
    for (size_t owned = 0; owned < energy.size(); ++owned)
        accepted_temperature.push_back(solver.temperature().value(static_cast<Pack::local_ordinal_type>(owned)));
    EXPECT_NEAR(accepted_energy - initial_energy, 0.03, 2.e-8);
    EXPECT_GT(accepted_level, 1.0);
    EXPECT_NEAR(accepted_generation, 0.03 * SurfaceGas::supplied_mol_per_joule, 1.e-16);
    EXPECT_NEAR(accepted_species_moles - initial_species_moles, accepted_generation, 2.e-12);
    EXPECT_NEAR(SurfaceGas::inventory_error(*gas), 0.0, 2.e-12);
    EXPECT_NEAR(SurfaceGas::history(*gas).external_supply, accepted_generation, 2e-12);
    EXPECT_NEAR(SurfaceGas::history(*gas).current_moles + SurfaceGas::history(*gas).physical_outflow,
        SurfaceGas::history(*gas).initial_moles + accepted_generation, 2e-12);

    solver_coupling.restore_coupling_checkpoint(checkpoint);
    EXPECT_GT(state.mesh->geometry_epoch(), advanced_epoch);
    EXPECT_DOUBLE_EQ(solver.time(), 0.0);
    EXPECT_EQ(solver.step_index(), 0);
    EXPECT_DOUBLE_EQ(top_elevation(*state.mesh), 1.0);
    EXPECT_EQ(solver_coupling.free_surface_history().size(), initial_history);
    EXPECT_DOUBLE_EQ(SurfaceGas::supplied(*gas), 0.0);
    EXPECT_NEAR(gas->global_species_moles(SurfaceGas::gas_id), initial_species_moles, 1.e-14);
    EXPECT_DOUBLE_EQ(SurfaceGas::history(*gas).external_supply, 0);
    EXPECT_NEAR(SurfaceGas::history(*gas).current_moles, initial_species_moles, 1e-14);
    auto alternate_energy = energy;
    for (auto& value : alternate_energy)
        value *= 0.5;
    solver_coupling.set_coupling_interval_energy(alternate_energy, 0.02);
    solver_coupling.step();
    solver_coupling.step();
    EXPECT_LT(coupling_sensible_energy(state), accepted_energy);
    solver_coupling.restore_coupling_checkpoint(checkpoint);
    EXPECT_DOUBLE_EQ(solver.time(), 0.0);
    EXPECT_DOUBLE_EQ(top_elevation(*state.mesh), 1.0);
    EXPECT_DOUBLE_EQ(SurfaceGas::supplied(*gas), 0.0);
    solver_coupling.set_coupling_interval_energy(energy, 0.02);
    solver_coupling.step();
    solver_coupling.step();
    EXPECT_DOUBLE_EQ(solver.time(), accepted_time);
    EXPECT_NEAR(top_elevation(*state.mesh), accepted_level, 1.e-13);
    EXPECT_NEAR(coupling_sensible_energy(state), accepted_energy, 2.e-8);
    EXPECT_NEAR(SurfaceGas::supplied(*gas), accepted_generation, 1.e-16);
    EXPECT_EQ(solver_coupling.free_surface_history().size(), initial_history + 2);
    expect_geometry_restored(*state.mesh, accepted_geometry);
    expect_primary_restored(solver, accepted_primary);
    expect_owned_face_values(solver.pressure_corrected_face_fluxes(), accepted_absolute_flux);
    expect_owned_face_values(solver_coupling.mesh_relative_face_fluxes(), accepted_relative_flux);
    expect_owned_values(solver_coupling.liquid_mass_inventory().cellMassInventory(), accepted_mass);
    expect_gas_fields_restored(*gas, accepted_gas_fields);
    EXPECT_EQ(gas->species_histories(), accepted_species_histories);
    SurfaceGas::M::expect_same_ledgers(gas->source_ledgers(), accepted_source_ledgers);
    EXPECT_EQ(gas->species_event_receipt().revision, accepted_species_receipt.revision);
    EXPECT_DOUBLE_EQ(gas->species_event_receipt().interval_end, accepted_species_receipt.interval_end);
    EXPECT_DOUBLE_EQ(gas->species_event_receipt().time_step, accepted_species_receipt.time_step);
    EXPECT_GT(gas->species_event_receipt().publication_nonce, accepted_species_receipt.publication_nonce);
    ASSERT_EQ(solver_coupling.free_surface_history().size(), accepted_history.size());
    for (size_t step = 0; step < accepted_history.size(); ++step)
    {
        EXPECT_DOUBLE_EQ(solver_coupling.free_surface_history()[step].free_surface.pool_level,
            accepted_history[step].free_surface.pool_level);
        EXPECT_DOUBLE_EQ(solver_coupling.free_surface_history()[step].liquid_mass.total_mass,
            accepted_history[step].liquid_mass.total_mass);
    }
    for (size_t owned = 0; owned < energy.size(); ++owned)
        EXPECT_NEAR(solver.temperature().value(static_cast<Pack::local_ordinal_type>(owned)),
            accepted_temperature[owned], 1.e-11);
    coupling.accept_coupling_checkpoint(checkpoint);
    EXPECT_THROW(solver_coupling.restore_coupling_checkpoint(checkpoint), std::invalid_argument);
}

TEST(BoussinesqCouplingIntervalTest, RepeatedReplayPreservesAcceptedHistoryPrefix)
{
    auto state = make_case(Coupling::PISO, 0.0, 4);
    auto& solver = *state.solver;
    auto& solver_coupling = *state.coupling;
    solver_coupling.step();
    solver_coupling.step();
    const auto prefix = solver_coupling.free_surface_history();
    ASSERT_GE(prefix.size(), 2U);
    const auto accepted_time = solver.time();
    auto checkpoint = solver_coupling.create_coupling_checkpoint();
    for (int replay = 0; replay < 2; ++replay)
    {
        solver_coupling.step();
        ASSERT_EQ(solver_coupling.free_surface_history().size(), prefix.size() + 1);
        solver_coupling.restore_coupling_checkpoint(checkpoint);
        EXPECT_DOUBLE_EQ(solver.time(), accepted_time);
        ASSERT_EQ(solver_coupling.free_surface_history().size(), prefix.size());
        for (size_t record = 0; record < prefix.size(); ++record)
        {
            const auto& actual = solver_coupling.free_surface_history()[record];
            EXPECT_DOUBLE_EQ(actual.free_surface.pool_level, prefix[record].free_surface.pool_level);
            EXPECT_DOUBLE_EQ(actual.liquid_mass.total_mass, prefix[record].liquid_mass.total_mass);
            ASSERT_EQ(actual.planar_ale.has_value(), prefix[record].planar_ale.has_value());
            if (actual.planar_ale)
            {
                EXPECT_EQ(actual.planar_ale->level_residual_history, prefix[record].planar_ale->level_residual_history);
                EXPECT_EQ(actual.planar_ale->target_change_history, prefix[record].planar_ale->target_change_history);
                EXPECT_EQ(actual.planar_ale->continuity_maximum_history,
                    prefix[record].planar_ale->continuity_maximum_history);
                EXPECT_EQ(actual.planar_ale->material_state_residual_history,
                    prefix[record].planar_ale->material_state_residual_history);
                EXPECT_EQ(actual.planar_ale->gas_state_residual_history,
                    prefix[record].planar_ale->gas_state_residual_history);
            }
        }
    }
    solver_coupling.step();
    solver_coupling.accept_coupling_checkpoint(checkpoint);
    EXPECT_EQ(solver_coupling.free_surface_history().size(), prefix.size() + 1);
}

TEST(BoussinesqCouplingIntervalTest, SignedCoolingIntervalConservesEnergyAndReplaysMovingGeometry)
{
    auto state = make_case(Coupling::PISO, 0.0, 25);
    auto& coupling = *state.coupling;
    coupling.add_prescribed_heat_source().initialize_constant(0.0);
    const auto initial_energy = coupling_sensible_energy(state);
    const auto initial_history = coupling.free_surface_history().size();
    auto checkpoint = coupling.create_coupling_checkpoint();
    std::vector<double> energy(state.mesh->num_owned_cells());
    for (size_t owned = 0; owned < energy.size(); ++owned)
        energy[owned] = -2.0 * state.mesh->cell_volume(static_cast<Pack::local_ordinal_type>(owned));
    coupling.set_coupling_interval_energy(energy, 0.02);
    coupling.step();
    coupling.step();
    EXPECT_NEAR(coupling_sensible_energy(state) - initial_energy, -2.0, 2.e-8);
    EXPECT_LT(top_elevation(*state.mesh), 1.0);
    const auto accepted_level = top_elevation(*state.mesh);
    coupling.restore_coupling_checkpoint(checkpoint);
    EXPECT_NEAR(coupling_sensible_energy(state), initial_energy, 2.e-8);
    EXPECT_EQ(coupling.free_surface_history().size(), initial_history);
    coupling.set_coupling_interval_energy(energy, 0.02);
    coupling.step();
    coupling.step();
    EXPECT_DOUBLE_EQ(top_elevation(*state.mesh), accepted_level);
    EXPECT_NEAR(coupling_sensible_energy(state) - initial_energy, -2.0, 2.e-8);
    coupling.accept_coupling_checkpoint(checkpoint);
}

TEST(BoussinesqCouplingIntervalTest, RejectsInvalidBudgetAndRestoresSourceAfterFailedTrial)
{
    auto state = make_case(Coupling::PISO, 0.0, 1);
    state.coupling->add_prescribed_heat_source().initialize_constant(0.0);
    auto& solver = *state.solver;
    auto& solver_coupling = *state.coupling;
    auto checkpoint = solver_coupling.create_coupling_checkpoint();
    std::vector<double> invalid(state.mesh->num_owned_cells(), 0.0);
    if (state.mesh->owned_cell_map()->getComm()->getRank() == 0 && !invalid.empty())
        invalid[0] = std::numeric_limits<double>::quiet_NaN(); // Signed cooling is a valid budget.
    EXPECT_THROW(solver_coupling.set_coupling_interval_energy(invalid, 0.01), std::exception);
    std::vector<double> energy(state.mesh->num_owned_cells(), 0.01);
    EXPECT_THROW(solver_coupling.set_coupling_interval_energy(energy, 0.0), std::invalid_argument);
    solver_coupling.set_coupling_interval_energy(energy, 0.01);
    const auto before_source = solver_coupling.find_prescribed_heat_source()->integrated_power();
    EXPECT_THROW(solver_coupling.step(), std::runtime_error);
    EXPECT_DOUBLE_EQ(solver.time(), 0.0);
    EXPECT_DOUBLE_EQ(top_elevation(*state.mesh), 1.0);
    EXPECT_DOUBLE_EQ(solver_coupling.find_prescribed_heat_source()->integrated_power(), before_source);
    const Solver& observer = solver;
    auto& observer_coupling = solver_coupling;
    EXPECT_THROW(observer_coupling.validate_coupling_checkpoint_acceptance(checkpoint), std::logic_error);
    EXPECT_THROW(observer_coupling.validate_coupling_checkpoint_acceptance(checkpoint), std::logic_error);
    solver_coupling.restore_coupling_checkpoint(checkpoint);
    EXPECT_DOUBLE_EQ(solver_coupling.find_prescribed_heat_source()->integrated_power(), 0.0);
    EXPECT_FALSE(solver_coupling.find_prescribed_heat_source()->has_interval_energy());
    EXPECT_NO_THROW(observer_coupling.validate_coupling_checkpoint_acceptance(checkpoint));
    solver_coupling.accept_coupling_checkpoint(checkpoint);
}

TEST(BoussinesqCouplingIntervalTest, AcceptancePreflightPreservesPartialAndCompleteCheckpoints)
{
    auto state = make_case(Coupling::PISO, 0.0, 25);
    auto& solver = *state.solver;
    auto& solver_coupling = *state.coupling;
    const Solver& observer = solver;
    auto& observer_coupling = solver_coupling;
    auto& source = solver_coupling.add_prescribed_heat_source();
    source.initialize_constant(0.0);
    auto checkpoint = solver_coupling.create_coupling_checkpoint();
    const std::vector<double> energy(state.mesh->num_owned_cells(), 0.01);
    solver_coupling.set_coupling_interval_energy(energy, 0.02);
    solver_coupling.step();
    EXPECT_THROW(observer_coupling.validate_coupling_checkpoint_acceptance(checkpoint), std::logic_error);
    EXPECT_THROW(observer_coupling.validate_coupling_checkpoint_acceptance(checkpoint), std::logic_error);
    solver_coupling.restore_coupling_checkpoint(checkpoint);
    EXPECT_DOUBLE_EQ(solver.time(), 0.0);
    EXPECT_FALSE(source.has_interval_energy());
    solver_coupling.set_coupling_interval_energy(energy, 0.02);
    solver_coupling.step();
    solver_coupling.step();

    const auto primary = capture_primary(observer);
    const auto source_values = capture_owned_values(source.field());
    const auto mass_values = capture_owned_values(solver_coupling.liquid_mass_inventory().cellMassInventory());
    const auto geometry = capture_geometry(*state.mesh);
    const auto history = solver_coupling.free_surface_history();
    const double power = source.integrated_power();
    EXPECT_NO_THROW(observer_coupling.validate_coupling_checkpoint_acceptance(checkpoint));
    EXPECT_NO_THROW(observer_coupling.validate_coupling_checkpoint_acceptance(checkpoint));
    EXPECT_DOUBLE_EQ(solver.time(), 0.02);
    EXPECT_EQ(solver.step_index(), 2);
    EXPECT_EQ(state.mesh->geometry_epoch(), geometry.epoch);
    EXPECT_EQ(capture_geometry(*state.mesh).cell_volumes, geometry.cell_volumes);
    expect_primary_restored(observer, primary);
    expect_owned_values(source.field(), source_values);
    expect_owned_values(solver_coupling.liquid_mass_inventory().cellMassInventory(), mass_values);
    EXPECT_TRUE(source.has_interval_energy());
    EXPECT_DOUBLE_EQ(source.interval_duration(), 0.02);
    EXPECT_DOUBLE_EQ(source.interval_end_time(), 0.02);
    EXPECT_DOUBLE_EQ(source.integrated_power(), power);
    ASSERT_EQ(solver_coupling.free_surface_history().size(), history.size());
    for (size_t record = 0; record < history.size(); ++record)
    {
        EXPECT_DOUBLE_EQ(solver_coupling.free_surface_history()[record].free_surface.pool_level,
            history[record].free_surface.pool_level);
        EXPECT_DOUBLE_EQ(solver_coupling.free_surface_history()[record].liquid_mass.total_mass,
            history[record].liquid_mass.total_mass);
    }
    EXPECT_THROW(static_cast<void>(solver_coupling.create_coupling_checkpoint()), std::logic_error);
    solver_coupling.accept_coupling_checkpoint(checkpoint);
    EXPECT_THROW(observer_coupling.validate_coupling_checkpoint_acceptance(checkpoint), std::invalid_argument);
    EXPECT_THROW(solver_coupling.accept_coupling_checkpoint(checkpoint), std::invalid_argument);
}

TEST(BoussinesqCouplingIntervalTest, AcceptancePreflightRejectsForeignAndRankLocalForeignTokens)
{
    auto first = make_case(Coupling::PISO, 0.0, 25);
    auto second = make_case(Coupling::PISO, 0.0, 25);
    auto first_checkpoint = first.coupling->create_coupling_checkpoint();
    auto second_checkpoint = second.coupling->create_coupling_checkpoint();
    const Solver& first_observer = *first.solver;
    auto& first_observer_coupling = *first.coupling;
    const Solver& second_observer = *second.solver;
    auto& second_observer_coupling = *second.coupling;
    EXPECT_THROW(
        first_observer_coupling.validate_coupling_checkpoint_acceptance(second_checkpoint), std::invalid_argument);
    const auto& rank_local_token = Tpetra::getDefaultComm()->getRank() == 0 ? second_checkpoint : first_checkpoint;
    EXPECT_THROW(first_observer_coupling.validate_coupling_checkpoint_acceptance(rank_local_token), std::exception);
    EXPECT_NO_THROW(first_observer_coupling.validate_coupling_checkpoint_acceptance(first_checkpoint));
    EXPECT_NO_THROW(second_observer_coupling.validate_coupling_checkpoint_acceptance(second_checkpoint));
    first.coupling->restore_coupling_checkpoint(first_checkpoint);
    second.coupling->restore_coupling_checkpoint(second_checkpoint);
    first.coupling->accept_coupling_checkpoint(first_checkpoint);
    second.coupling->accept_coupling_checkpoint(second_checkpoint);
}

TEST(BoussinesqCouplingIntervalTest, ShortEnergyIntervalCannotBeAcceptedWithoutAdvancing)
{
    auto state = make_case(Coupling::PISO, 0.0, 25);
    auto& solver = *state.solver;
    auto& solver_coupling = *state.coupling;
    solver_coupling.add_prescribed_heat_source().initialize_constant(0.0);
    auto checkpoint = solver_coupling.create_coupling_checkpoint();
    const std::vector<double> energy(state.mesh->num_owned_cells(), 1.e-6);
    solver_coupling.set_coupling_interval_energy(energy, 1.e-16);
    const Solver& observer = solver;
    auto& observer_coupling = solver_coupling;
    EXPECT_THROW(observer_coupling.validate_coupling_checkpoint_acceptance(checkpoint), std::logic_error);
    EXPECT_THROW(solver_coupling.accept_coupling_checkpoint(checkpoint), std::logic_error);
    EXPECT_DOUBLE_EQ(solver.time(), 0.0);
    solver_coupling.restore_coupling_checkpoint(checkpoint);
    EXPECT_FALSE(solver_coupling.find_prescribed_heat_source()->has_interval_energy());
    solver_coupling.accept_coupling_checkpoint(checkpoint);
}

TEST(BoussinesqCouplingIntervalTest, AcceptanceRejectsOneUlpShortOfCanonicalIntervalEnd)
{
    auto state = make_case(Coupling::PISO, 0.0, 25);
    auto& solver = *state.solver;
    auto& solver_coupling = *state.coupling;
    const Solver& observer = solver;
    auto& observer_coupling = solver_coupling;
    solver_coupling.add_prescribed_heat_source().initialize_constant(0.0);
    solver.set_time_step(0.002);
    solver_coupling.step();
    auto checkpoint = solver_coupling.create_coupling_checkpoint();
    const double start = solver.time();
    const double canonical_end = start + 5.e-5;
    const double duration = canonical_end - start;
    const std::vector<double> energy(state.mesh->num_owned_cells(), 0.0);
    solver_coupling.set_coupling_interval_energy(energy, duration);
    const double partial_end = std::nextafter(canonical_end, start);
    solver.set_time_step(partial_end - start);
    solver_coupling.step();
    EXPECT_DOUBLE_EQ(solver.time(), partial_end);
    ASSERT_GT(canonical_end - solver.time(), 32.0 * std::numeric_limits<double>::epsilon() * duration);
    EXPECT_THROW(observer_coupling.validate_coupling_checkpoint_acceptance(checkpoint), std::logic_error);
    EXPECT_THROW(solver_coupling.accept_coupling_checkpoint(checkpoint), std::logic_error);
    solver_coupling.restore_coupling_checkpoint(checkpoint);
    solver_coupling.set_coupling_interval_energy(energy, duration);
    solver.set_time_step(duration);
    solver_coupling.step();
    EXPECT_DOUBLE_EQ(solver.time(), canonical_end);
    EXPECT_NO_THROW(observer_coupling.validate_coupling_checkpoint_acceptance(checkpoint));
    solver_coupling.accept_coupling_checkpoint(checkpoint);
}

TEST(BoussinesqCouplingIntervalTest, RejectsEndpointOverrunAndUnresolvableSourceTimes)
{
    auto state = make_case(Coupling::PISO, 0.0, 25);
    auto& source = state.coupling->add_prescribed_heat_source();
    const std::vector<double> energy(state.mesh->num_owned_cells(), 1.e-6);
    source.set_interval_energy(energy, 0.0, 1.e-16);
    const double short_power = source.integrated_power();
    EXPECT_THROW(source.refresh_interval_energy(1.e-16, 1.e-16), std::invalid_argument);
    EXPECT_THROW(source.refresh_interval_energy(0.0, 2.e-16), std::invalid_argument);
    EXPECT_DOUBLE_EQ(source.integrated_power(), short_power);

    source.set_interval_energy(energy, 1.0, 1.0);
    const double power = source.integrated_power();
    EXPECT_THROW(source.refresh_interval_energy(1.0, std::numeric_limits<double>::denorm_min()), std::invalid_argument);
    EXPECT_THROW(source.set_interval_energy(energy, 1.e8, 1.e-8), std::invalid_argument);
    EXPECT_DOUBLE_EQ(source.integrated_power(), power);
    EXPECT_DOUBLE_EQ(source.interval_end_time(), 2.0);

    // Even advancing by one representable clock tick must not silently round
    // a requested substep by a significant fraction of the energy interval.
    const double start = 1.e8;
    const double tick = std::nextafter(start, std::numeric_limits<double>::infinity()) - start;
    source.set_interval_energy(energy, start, 2.0 * tick);
    const double large_clock_power = source.integrated_power();
    EXPECT_THROW(source.refresh_interval_energy(start, 1.25 * tick), std::invalid_argument);
    EXPECT_DOUBLE_EQ(source.integrated_power(), large_clock_power);
    EXPECT_NO_THROW(source.refresh_interval_energy(start, tick));
    EXPECT_NO_THROW(source.refresh_interval_energy(start + tick, tick));
}

TEST(BoussinesqCouplingIntervalTest, UnequalSubcyclesReplayTheSameEnergyAndHydrogenBudgets)
{
    auto state = make_case(Coupling::PISO, 0.0, 25, true, 0.0, false, SimpleFluid::ReactingPressureMode::Constant,
        false, SimpleFluid::CoupledOperatorBackend::Assembled, SimpleFluid::CoupledWorkspacePolicy::CachedProducts,
        SimpleFluid::FVM::CellGradientScheme::LeastSquares, true);
    auto& solver = *state.solver;
    auto& solver_coupling = *state.coupling;
    auto* gas = solver_coupling.find_reacting_gas_model();
    const auto before_energy = coupling_sensible_energy(state);
    const auto before_species_moles = gas->global_species_moles(SurfaceGas::gas_id);
    const auto history_size = solver_coupling.free_surface_history().size();
    std::vector<double> energy(state.mesh->num_owned_cells());
    for (size_t owned = 0; owned < energy.size(); ++owned)
        energy[owned] = state.mesh->cell_centroid(static_cast<Pack::local_ordinal_type>(owned)).z < 0.5 ? 0.01 : 0.02;
    auto checkpoint = solver_coupling.create_coupling_checkpoint();
    std::vector<double> first_temperatures;
    double first_level = 0.0;
    for (int attempt = 0; attempt < 2; ++attempt)
    {
        SCOPED_TRACE(attempt);
        if (attempt != 0)
            solver_coupling.restore_coupling_checkpoint(checkpoint);
        solver_coupling.set_coupling_interval_energy(energy, 0.02);
        for (double dt : {0.003, 0.007, 0.01})
        {
            solver.set_time_step(dt);
            solver_coupling.step();
        }
        EXPECT_NEAR(solver.time(), 0.02, 1.e-17);
        EXPECT_NEAR(coupling_sensible_energy(state) - before_energy, 0.03, 2.e-8);
        const double generated = 0.03 * SurfaceGas::supplied_mol_per_joule;
        EXPECT_NEAR(SurfaceGas::supplied(*gas), generated, 1.e-16);
        EXPECT_NEAR(gas->global_species_moles(SurfaceGas::gas_id) - before_species_moles, generated, 2.e-12);
        EXPECT_NEAR(SurfaceGas::inventory_error(*gas), 0.0, 2.e-12);
        EXPECT_EQ(solver_coupling.free_surface_history().size(), history_size + 3);
        for (size_t owned = 0; owned < energy.size(); ++owned)
        {
            const double temperature = solver.temperature().value(static_cast<Pack::local_ordinal_type>(owned));
            if (attempt == 0)
                first_temperatures.push_back(temperature);
            else
                EXPECT_NEAR(temperature, first_temperatures[owned], 1.e-11);
        }
        if (attempt == 0)
            first_level = top_elevation(*state.mesh);
        else
            EXPECT_NEAR(top_elevation(*state.mesh), first_level, 1.e-13);
    }
    solver_coupling.accept_coupling_checkpoint(checkpoint);
}

TEST(BoussinesqCouplingIntervalTest, ConsecutiveSmallAnnularIntervalsReplayEnergyAndHydrogen)
{
    // Match the physical scales and solver configuration of the external host's
    // annular consumer: the thermal increment is tiny relative to M*cp*T.
    constexpr double inner_radius = 0.04;
    constexpr double outer_radius = 0.25;
    constexpr double initial_height = 0.5;
    constexpr double initial_mass = 148.20868454718243;
    constexpr double specific_heat = 4200.0;
    constexpr double initial_temperature = 300.0;
    constexpr double interval_duration = 1.e-4;
    constexpr double interval_energy = 0.10133263268392909;
    constexpr double external_mol_per_joule = 1.5e-7;
    const double area = std::numbers::pi * (outer_radius * outer_radius - inner_radius * inner_radius);
    const double density = initial_mass / (area * initial_height);
    const auto uniform_edges = [](double begin, double end, int cells)
    {
        SimpleFluid::ArrReal result(static_cast<size_t>(cells) + 1);
        for (int i = 0; i <= cells; ++i)
            result[static_cast<size_t>(i)] = std::lerp(begin, end, static_cast<double>(i) / cells);
        return result;
    };
    auto geometry = std::make_shared<Handle::Cylindrical>(
        SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{uniform_edges(inner_radius, outer_radius, 2),
            uniform_edges(0.0, 2.0 * std::numbers::pi, 4), uniform_edges(0.0, initial_height, 4)}});
    const auto communicator = Tpetra::getDefaultComm();
    Handle::DistributionOptions distribution;
    distribution.partition = static_cast<size_t>(communicator->getRank());
    distribution.partitions = static_cast<size_t>(communicator->getSize());
    distribution.allow_empty_partitions = true;
    auto mesh = std::make_shared<Handle>(std::move(geometry), distribution);

    SimpleFluid::BoundaryConditionSet boundaries;
    for (const auto* name : {"rmin", "rmax", "zmin", "zmax"})
    {
        boundaries.temperature[name] = {SimpleFluid::BoundaryConditionType::Neumann, 0.0};
        boundaries.pressure[name] = {SimpleFluid::BoundaryConditionType::Neumann, 0.0};
        boundaries.velocity[name] = {SimpleFluid::BoundaryConditionType::NoSlip, {}};
    }
    boundaries.pressure["zmax"] = {SimpleFluid::BoundaryConditionType::Dirichlet, 0.0};
    boundaries.velocity["zmax"] = {SimpleFluid::BoundaryConditionType::Slip, {}};
    SimpleFluid::TimeStepperOptions time;
    time.time_step = interval_duration;
    time.steps = 1;
    time.reference_temperature = initial_temperature;
    time.thermal_expansion = 2.1e-4;
    time.gravity_z = 0.0;
    time.pressure_velocity_coupling = Coupling::PISO;
    time.n_pressure_correctors = 2;
    SimpleFluid::LinearSolverOptions linear;
    linear.tolerance = 1.e-11;
    linear.max_iterations = 1000;
    SimpleFluid::BoussinesqModelOptions material;
    material.reference_density = density;
    material.density = density;
    material.specific_heat_capacity = specific_heat;
    material.dynamic_viscosity = 1.e-3;
    material.thermal_conductivity = 0.6;
    auto solver_owner = std::make_shared<Solver>(mesh, boundaries, time, linear, material);
    auto solver_owner_coupling = std::make_unique<SimpleFluid::MultiphysicsSolverCoupler<Pack>>(solver_owner);
    auto& solver = *solver_owner;
    auto& solver_coupling = *solver_owner_coupling;
    SimpleFluid::MaterialFeedbackOptions thermal;
    thermal.density_mode = SimpleFluid::DensityFeedbackMode::BoussinesqTemperatureOnly;
    thermal.reference_density = density;
    thermal.liquid_density = density;
    thermal.reference_temperature = initial_temperature;
    thermal.thermal_expansion = 2.1e-4;
    thermal.reference_dynamic_viscosity = 1.e-3;
    solver_coupling.configure_material_feedback(thermal);
    solver_coupling.add_prescribed_heat_source().initialize_constant(0.0);
    SurfaceGas::Initial initial;
    initial.liquid_density = density;
    initial.reference_temperature = initial_temperature;
    initial.expansion = 2.1e-4;
    initial.compressibility = 4.5e-10;
    initial.dissolved_concentration = 0;
    auto gas_options = SurfaceGas::options(initial,
        SurfaceGas::prescribed_power(&solver_coupling.find_prescribed_heat_source()->field()), external_mol_per_joule);
    gas_options.pressure_mode = SimpleFluid::ReactingPressureMode::Constant;
    gas_options.rise_velocity_mode = SimpleFluid::BubbleRiseVelocityMode::ConstantSlip;
    gas_options.constant_slip_velocity = 0.0;
    gas_options.free_surface_patches = {"zmax"};
    auto& gas = solver_coupling.configure_reacting_gas(gas_options);
    // Accepted catalog-keyed source/escape histories own replay, not a donor-deficit proxy.
    solver_coupling.initialize_linear_temperature({0.0, 0.0, 1.0}, initial_temperature, initial_temperature);
    SimpleFluid::FreeSurfaceOptions surface;
    surface.enabled = true;
    surface.mode = SimpleFluid::FreeSurfaceMode::PlanarALE;
    surface.gravity_axis = SimpleFluid::Dimension::Z;
    surface.range_policy = SimpleFluid::FreeSurfaceRangePolicy::Error;
    surface.initial_liquid_volume = area * initial_height;
    surface.vessel.mode = SimpleFluid::VesselVolumeMapMode::ConstantArea;
    surface.vessel.bottom_elevation = 0.0;
    surface.vessel.top_elevation = 1.0;
    surface.vessel.cross_section_area = area;
    surface.vessel.total_internal_volume = area;
    surface.liquid_mass.mode = SimpleFluid::LiquidVolumeMode::CellMassInventory;
    surface.liquid_mass.depletion_policy = SimpleFluid::FreeSurfaceRangePolicy::Error;
    surface.headspace.mode = SimpleFluid::HeadspaceMode::Vented;
    surface.headspace.ambient_pressure = 101325.0;
    surface.headspace.initial_pressure = 101325.0;
    surface.headspace.initial_temperature = initial_temperature;
    surface.ale.top_boundary = "zmax";
    surface.ale.maximum_correctors = 30;
    ASSERT_NE(solver_coupling.configure_free_surface(surface), nullptr);
    ConfiguredCase state{mesh, std::move(solver_owner), std::move(solver_owner_coupling), nullptr};

    // Axisymmetric, nonuniform radial/axial source; normalize owned volumes
    // so serial and independently partitioned MPI runs receive the same joules.
    const std::array<double, 4> axial_shape{0.8, 1.2, 1.5, 0.9};
    std::vector<double> energy(mesh->num_owned_cells());
    double local_weight = 0.0;
    for (size_t owned = 0; owned < energy.size(); ++owned)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(owned);
        const auto gid = mesh->cell_global_id(cell);
        const size_t radial = static_cast<size_t>(gid) % 2;
        const size_t axial = static_cast<size_t>(gid) / 8;
        energy[owned] = mesh->cell_volume(cell) * axial_shape[axial] * (radial == 0 ? 1.0 : 0.7);
        local_weight += energy[owned];
    }
    double global_weight = 0.0;
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_SUM, 1, &local_weight, &global_weight);
    for (auto& value : energy)
        value *= interval_energy / global_weight;
    const auto initial_sensible_energy = coupling_sensible_energy(state);
    const auto initial_history_size = solver_coupling.free_surface_history().size();
    EXPECT_NEAR(solver_coupling.liquid_mass_inventory().totalMass(), initial_mass, 2.e-11);

    for (int interval = 0; interval < 2; ++interval)
    {
        SCOPED_TRACE(interval);
        auto checkpoint = solver_coupling.create_coupling_checkpoint();
        std::vector<double> first_temperatures;
        double first_level = 0.0;
        for (int attempt = 0; attempt < 2; ++attempt)
        {
            SCOPED_TRACE(attempt);
            solver_coupling.restore_coupling_checkpoint(checkpoint);
            solver_coupling.set_coupling_interval_energy(energy, interval_duration);
            ASSERT_NO_THROW(solver_coupling.step());
            const double cumulative_energy = (interval + 1) * interval_energy;
            const double produced = cumulative_energy * external_mol_per_joule;
            EXPECT_NEAR(solver.time(), (interval + 1) * interval_duration, 1.e-19);
            EXPECT_NEAR(coupling_sensible_energy(state) - initial_sensible_energy, cumulative_energy, 2.e-6);
            // Keep the established cumulative liquid-mass conservation gate
            // at this 148 kg scale, independently of the transport solver.
            EXPECT_NEAR(solver_coupling.liquid_mass_inventory().totalMass(), initial_mass,
                std::max(4096.0 * std::numeric_limits<double>::epsilon(), 1.e-10) * initial_mass);
            EXPECT_NEAR(SurfaceGas::supplied(gas), produced, 1.e-18);
            EXPECT_NEAR(gas.global_species_moles(SurfaceGas::gas_id) + SurfaceGas::escaped(gas), produced, 1.e-17);
            EXPECT_NEAR(SurfaceGas::inventory_error(gas), 0.0, 1.e-17);
            EXPECT_NEAR(top_elevation(*mesh), solver_coupling.free_surface_diagnostics().pool_level,
                surface.ale.level_absolute_tolerance + surface.ale.level_relative_tolerance);
            EXPECT_EQ(solver_coupling.free_surface_history().size(), initial_history_size + interval + 1);
            for (size_t owned = 0; owned < energy.size(); ++owned)
            {
                const auto cell = static_cast<Pack::local_ordinal_type>(owned);
                const auto temperature = solver.temperature().value(cell);
                if (attempt == 0)
                    first_temperatures.push_back(temperature);
                else
                    EXPECT_NEAR(temperature, first_temperatures[owned], 1.e-11);
            }
            if (attempt == 0)
                first_level = top_elevation(*mesh);
            else
                EXPECT_NEAR(top_elevation(*mesh), first_level, 1.e-13);
        }
        solver_coupling.accept_coupling_checkpoint(checkpoint);
    }
}

TEST(BoussinesqCouplingIntervalTest, AnnularConsecutiveIntervalsPreserveLiquidMass)
{
    // The annular coupling case, including its bulk/gas solver tolerances.
    // A 1 W source must not accumulate liquid mass error over accepted intervals.
    constexpr double inner_radius = 0.03815;
    constexpr double outer_radius = 0.25;
    constexpr double bottom = 0.1;
    constexpr double initial_top = 0.60852;
    constexpr double vessel_top = 2.1;
    constexpr double initial_mass = 151.09200565656749;
    constexpr double initial_temperature = 298.85;
    constexpr double interval_duration = 0.01;
    constexpr double interval_energy = 0.01;
    constexpr double external_mol_per_joule = 1.5e-7;
    constexpr int radial_cells = 4, angular_cells = 8, axial_cells = 8;
    const double area = std::numbers::pi * (outer_radius * outer_radius - inner_radius * inner_radius);
    const double density = initial_mass / (area * (initial_top - bottom));
    const double mass_tolerance = 4096.0 * std::numeric_limits<double>::epsilon() * initial_mass;
    const auto uniform_edges = [](double begin, double end, int cells)
    {
        SimpleFluid::ArrReal result(static_cast<size_t>(cells) + 1);
        for (int i = 0; i <= cells; ++i)
            result[static_cast<size_t>(i)] = std::lerp(begin, end, static_cast<double>(i) / cells);
        return result;
    };
    auto geometry = std::make_shared<Handle::Cylindrical>(
        SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{uniform_edges(inner_radius, outer_radius, radial_cells),
            uniform_edges(0.0, 2.0 * std::numbers::pi, angular_cells),
            uniform_edges(bottom, initial_top, axial_cells)}});
    const auto communicator = Tpetra::getDefaultComm();
    Handle::DistributionOptions distribution;
    distribution.partition = static_cast<size_t>(communicator->getRank());
    distribution.partitions = static_cast<size_t>(communicator->getSize());
    distribution.allow_empty_partitions = true;
    auto mesh = std::make_shared<Handle>(std::move(geometry), distribution);
    SimpleFluid::BoundaryConditionSet boundaries;
    for (const auto* name : {"rmin", "rmax", "zmin", "zmax"})
    {
        boundaries.temperature[name] = {SimpleFluid::BoundaryConditionType::Neumann, 0.0};
        boundaries.pressure[name] = {SimpleFluid::BoundaryConditionType::Neumann, 0.0};
        boundaries.velocity[name] = {SimpleFluid::BoundaryConditionType::NoSlip, {}};
    }
    boundaries.pressure["zmax"] = {SimpleFluid::BoundaryConditionType::Dirichlet, 0.0};
    boundaries.velocity["zmax"] = {SimpleFluid::BoundaryConditionType::Slip, {}};
    SimpleFluid::TimeStepperOptions time;
    time.time_step = 0.005;
    time.steps = 1;
    time.reference_temperature = initial_temperature;
    time.thermal_expansion = 2.1e-4;
    time.gravity_z = -9.81;
    time.pressure_velocity_coupling = Coupling::PISO;
    time.n_pressure_correctors = 2;
    SimpleFluid::LinearSolverOptions linear;
    linear.tolerance = 1.e-11;
    linear.max_iterations = 1000;
    SimpleFluid::BoussinesqModelOptions material;
    material.reference_density = density;
    material.density = density;
    material.specific_heat_capacity = 4200.0;
    material.dynamic_viscosity = 1.e-3;
    material.thermal_conductivity = 0.6;
    auto solver_shared = std::make_shared<Solver>(mesh, boundaries, time, linear, material);
    auto& solver = *solver_shared;
    SimpleFluid::MultiphysicsSolverCoupler<Pack> solver_coupling(solver_shared);
    SimpleFluid::MaterialFeedbackOptions thermal;
    thermal.density_mode = SimpleFluid::DensityFeedbackMode::BoussinesqTemperatureOnly;
    thermal.reference_density = density;
    thermal.liquid_density = density;
    thermal.reference_temperature = initial_temperature;
    thermal.thermal_expansion = 2.1e-4;
    thermal.reference_dynamic_viscosity = 1.e-3;
    solver_coupling.configure_material_feedback(thermal);
    solver_coupling.add_prescribed_heat_source().initialize_constant(0.0);
    SurfaceGas::Initial initial;
    initial.liquid_density = density;
    initial.reference_temperature = initial_temperature;
    initial.expansion = 2.1e-4;
    initial.compressibility = 4.5e-10;
    initial.dissolved_concentration = 0;
    auto gas_options = SurfaceGas::options(initial,
        SurfaceGas::prescribed_power(&solver_coupling.find_prescribed_heat_source()->field()), external_mol_per_joule);
    gas_options.pressure_mode = SimpleFluid::ReactingPressureMode::Constant;
    gas_options.rise_velocity_mode = SimpleFluid::BubbleRiseVelocityMode::ConstantSlip;
    gas_options.constant_slip_velocity = 0.01;
    gas_options.free_surface_patches = {"zmax"};
    gas_options.transport_solver_tolerance = 1e-14;
    auto& gas = solver_coupling.configure_reacting_gas(gas_options);
    // Accepted catalog-keyed source/escape histories own replay, not a donor-deficit proxy.
    solver_coupling.initialize_linear_temperature({0.0, 0.0, 1.0}, initial_temperature, initial_temperature);
    SimpleFluid::FreeSurfaceOptions surface;
    surface.enabled = true;
    surface.mode = SimpleFluid::FreeSurfaceMode::PlanarALE;
    surface.gravity_axis = SimpleFluid::Dimension::Z;
    surface.range_policy = SimpleFluid::FreeSurfaceRangePolicy::Error;
    surface.initial_liquid_volume = area * (initial_top - bottom);
    surface.vessel.mode = SimpleFluid::VesselVolumeMapMode::ConstantArea;
    surface.vessel.bottom_elevation = bottom;
    surface.vessel.top_elevation = vessel_top;
    surface.vessel.cross_section_area = area;
    surface.vessel.total_internal_volume = area * (vessel_top - bottom);
    surface.liquid_mass.mode = SimpleFluid::LiquidVolumeMode::CellMassInventory;
    surface.liquid_mass.depletion_policy = SimpleFluid::FreeSurfaceRangePolicy::Error;
    surface.headspace.mode = SimpleFluid::HeadspaceMode::Vented;
    surface.headspace.ambient_pressure = 101325.0;
    surface.headspace.initial_pressure = 101325.0;
    surface.headspace.initial_temperature = initial_temperature;
    surface.ale.top_boundary = "zmax";
    surface.ale.maximum_correctors = 30;
    ASSERT_NE(solver_coupling.configure_free_surface(surface), nullptr);

    const std::array<double, axial_cells> axial_shape{0.5, 0.8, 1.2, 1.5, 1.4, 1.1, 0.8, 0.5};
    const std::array<double, radial_cells> radial_shape{1.0, 1.2, 0.9, 0.7};
    std::vector<double> energy(mesh->num_owned_cells());
    double local_weight = 0.0;
    for (size_t owned = 0; owned < energy.size(); ++owned)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(owned);
        const auto gid = static_cast<size_t>(mesh->cell_global_id(cell));
        const size_t radial = gid % radial_cells;
        const size_t axial = gid / (radial_cells * angular_cells);
        energy[owned] = mesh->cell_volume(cell) * axial_shape[axial] * radial_shape[radial];
        local_weight += energy[owned];
    }
    double global_weight = 0.0;
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_SUM, 1, &local_weight, &global_weight);
    for (auto& value : energy)
        value *= interval_energy / global_weight;
    const auto initial_history_size = solver_coupling.free_surface_history().size();
    EXPECT_NEAR(solver_coupling.liquid_mass_inventory().totalMass(), initial_mass, mass_tolerance);

    size_t accepted_substeps = 0;
    for (int interval = 0; interval < 12; ++interval)
    {
        SCOPED_TRACE(interval);
        const double start = interval * interval_duration;
        const double end = (interval + 1) * interval_duration;
        const double duration = end - start;
        // Match the consumer's endpoint arithmetic: a represented 0.01 s
        // interval may need three substeps under the 0.005 s maximum.
        const int substeps = static_cast<int>(std::ceil(duration / time.time_step));
        auto checkpoint = solver_coupling.create_coupling_checkpoint();
        std::vector<double> first_temperatures;
        double first_level = 0.0, first_mass = 0.0, first_external_supply = 0.0;
        const int attempts = interval == 5 ? 2 : 1;
        for (int attempt = 0; attempt < attempts; ++attempt)
        {
            SCOPED_TRACE(attempt);
            solver_coupling.restore_coupling_checkpoint(checkpoint);
            EXPECT_DOUBLE_EQ(solver.time(), start);
            solver_coupling.set_coupling_interval_energy(energy, duration);
            for (int substep = 0; substep < substeps; ++substep)
            {
                const double endpoint = substep + 1 == substeps ? end : start + duration * (substep + 1) / substeps;
                solver.set_time_step(endpoint - solver.time());
                ASSERT_NO_THROW(solver_coupling.step());
            }
            const double mass = solver_coupling.liquid_mass_inventory().totalMass();
            const double produced = (interval + 1) * interval_energy * external_mol_per_joule;
            EXPECT_NEAR(mass, initial_mass, mass_tolerance);
            EXPECT_DOUBLE_EQ(solver.time(), end);
            EXPECT_NEAR(SurfaceGas::supplied(gas), produced, 1.e-18);
            EXPECT_NEAR(gas.global_species_moles(SurfaceGas::gas_id) + SurfaceGas::escaped(gas), produced, 1.e-17);
            EXPECT_EQ(
                solver_coupling.free_surface_history().size(), initial_history_size + accepted_substeps + substeps);
            EXPECT_NEAR(top_elevation(*mesh), solver_coupling.free_surface_diagnostics().pool_level,
                surface.ale.level_absolute_tolerance + surface.ale.level_relative_tolerance);
            if (interval == 5)
            {
                for (size_t owned = 0; owned < energy.size(); ++owned)
                {
                    const auto temperature = solver.temperature().value(static_cast<Pack::local_ordinal_type>(owned));
                    if (attempt == 0)
                        first_temperatures.push_back(temperature);
                    else
                        EXPECT_NEAR(temperature, first_temperatures[owned], 1.e-11);
                }
                if (attempt == 0)
                {
                    first_level = top_elevation(*mesh);
                    first_mass = mass;
                    first_external_supply = SurfaceGas::supplied(gas);
                }
                else
                {
                    EXPECT_NEAR(top_elevation(*mesh), first_level, 1.e-13);
                    EXPECT_NEAR(mass, first_mass, mass_tolerance);
                    EXPECT_NEAR(SurfaceGas::supplied(gas), first_external_supply, 1.e-18);
                }
            }
        }
        solver_coupling.accept_coupling_checkpoint(checkpoint);
        accepted_substeps += static_cast<size_t>(substeps);
    }
}

TEST(BoussinesqCouplingIntervalTest, RejectsForeignCheckpointAndPreservesTrialState)
{
    auto first = make_case(Coupling::PISO, 0.0, 25, true);
    auto second = make_case(Coupling::PISO, 0.0, 25, true);
    auto checkpoint = first.coupling->create_coupling_checkpoint();
    EXPECT_THROW(second.coupling->restore_coupling_checkpoint(checkpoint), std::invalid_argument);
    EXPECT_DOUBLE_EQ(second.solver->time(), 0.0);
    first.coupling->accept_coupling_checkpoint(checkpoint);
}

TEST(BoussinesqCouplingIntervalTest, RestoresAnnularGeometryAfterAcceptedSubcycles)
{
    constexpr double area = 0.75 * std::numbers::pi;
    auto state = configure_matrix_case({MatrixMeshFamily::Cylindrical, SimpleFluid::Dimension::Z, "zmax", area}, 0.0);
    auto& solver = *state.solver;
    auto& solver_coupling = *state.coupling;
    solver_coupling.add_prescribed_heat_source().initialize_constant(0.0);
    const auto original_geometry = capture_geometry(*state.mesh);
    const auto original_map = state.mesh->owned_cell_map();
    solver.reset_solver_phase_timings();
    auto checkpoint = solver_coupling.create_coupling_checkpoint();
    std::vector<double> energy(state.mesh->num_owned_cells());
    for (size_t owned = 0; owned < energy.size(); ++owned)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(owned);
        energy[owned] = state.mesh->cell_volume(cell) * 1.e-6 * (state.mesh->cell_centroid(cell).z < 0.5 ? 1.0 : 2.0);
    }
    solver_coupling.set_coupling_interval_energy(energy, 0.02);
    solver_coupling.step();
    solver_coupling.step();
    const auto epoch = state.mesh->geometry_epoch();
    EXPECT_GT(boundary_elevation(*state.mesh, state.definition), 1.0);
    const auto attempt_timings = solver.solver_phase_timings();
    const auto gates = solver_coupling.ale_convergence_statistics();
    EXPECT_EQ(gates.checks, solver.solver_phase_timing(SimpleFluid::SolverPhase::ALETrial).calls);
    EXPECT_EQ(gates.converged_checks, 2u);
    EXPECT_EQ(solver.solver_phase_timing(SimpleFluid::SolverPhase::Step).calls, 2u);
    EXPECT_EQ(solver.solver_phase_timing(SimpleFluid::SolverPhase::ALE).calls, 2u);
    EXPECT_GE(solver.solver_phase_timing(SimpleFluid::SolverPhase::ALETrial).calls, 2u);
    solver_coupling.restore_coupling_checkpoint(checkpoint);
    const auto restored_timings = solver.solver_phase_timings();
    EXPECT_EQ(solver_coupling.ale_convergence_statistics().checks, gates.checks);
    EXPECT_EQ(solver_coupling.ale_convergence_statistics().blocking_combinations, gates.blocking_combinations);
    for (std::size_t phase = 0; phase < attempt_timings.size(); ++phase)
    {
        SCOPED_TRACE(attempt_timings[phase].name);
        if (phase == static_cast<std::size_t>(SimpleFluid::SolverPhase::GeometryRefresh))
        {
            // Restoring geometry adds real work to cumulative diagnostics.
            EXPECT_EQ(restored_timings[phase].calls, attempt_timings[phase].calls + 1u);
            EXPECT_GE(restored_timings[phase].seconds, attempt_timings[phase].seconds);
        }
        else
        {
            EXPECT_EQ(restored_timings[phase].calls, attempt_timings[phase].calls);
            EXPECT_EQ(restored_timings[phase].seconds, attempt_timings[phase].seconds);
        }
    }
    EXPECT_GT(state.mesh->geometry_epoch(), epoch);
    EXPECT_EQ(state.mesh->owned_cell_map().getRawPtr(), original_map.getRawPtr());
    expect_geometry_restored(*state.mesh, original_geometry);
    EXPECT_DOUBLE_EQ(solver.time(), 0.0);
    solver_coupling.accept_coupling_checkpoint(checkpoint);
}

TEST(BoussinesqCouplingIntervalTest, ReplayedBubbleEscapeCommitsTheVentLedgerOnlyOnce)
{
    auto state = make_case(Coupling::PISO, 0.0, 20, true, 100.0);
    auto& solver = *state.solver;
    auto& solver_coupling = *state.coupling;
    auto* gas = solver_coupling.find_reacting_gas_model();
    solver_coupling.find_prescribed_heat_source()->initialize_constant(1.e3);
    solver_coupling.step(); // Create populations that can escape during the coupled interval.
    const auto history_size = solver_coupling.free_surface_history().size();
    const auto escape_before = SurfaceGas::escaped(*gas);
    solver.reset_solver_phase_timings();
    auto checkpoint = solver_coupling.create_coupling_checkpoint();
    std::vector<double> no_energy(state.mesh->num_owned_cells(), 0.0);
    solver_coupling.set_coupling_interval_energy(no_energy, 0.02);
    solver_coupling.step();
    solver_coupling.step();
    const auto escaped = SurfaceGas::escaped(*gas);
    const auto vented = solver_coupling.free_surface_diagnostics().vented_gas_moles.at(SurfaceGas::gas_name);
    ASSERT_GT(escaped, escape_before);
    const auto first_step_seconds = solver.solver_phase_timing(SimpleFluid::SolverPhase::Step).seconds;
    EXPECT_EQ(solver.solver_phase_timing(SimpleFluid::SolverPhase::Step).calls, 2u);
    const auto gas_attempts = solver.solver_phase_timing(SimpleFluid::SolverPhase::Gas).calls;
    const auto gate_attempts = solver_coupling.ale_convergence_statistics().checks;
    EXPECT_GT(gas_attempts, 0u);
    solver_coupling.restore_coupling_checkpoint(checkpoint);
    EXPECT_EQ(solver.solver_phase_timing(SimpleFluid::SolverPhase::Step).calls, 2u);
    EXPECT_EQ(solver_coupling.ale_convergence_statistics().checks, gate_attempts);
    EXPECT_EQ(solver.solver_phase_timing(SimpleFluid::SolverPhase::Gas).calls, gas_attempts);
    EXPECT_DOUBLE_EQ(SurfaceGas::escaped(*gas), escape_before);
    EXPECT_EQ(solver_coupling.free_surface_history().size(), history_size);
    solver_coupling.set_coupling_interval_energy(no_energy, 0.02);
    solver_coupling.step();
    solver_coupling.step();
    solver_coupling.accept_coupling_checkpoint(checkpoint);
    EXPECT_EQ(solver.solver_phase_timing(SimpleFluid::SolverPhase::Step).calls, 4u);
    EXPECT_GT(solver_coupling.ale_convergence_statistics().checks, gate_attempts);
    EXPECT_GT(solver.solver_phase_timing(SimpleFluid::SolverPhase::Gas).calls, gas_attempts);
    EXPECT_GE(solver.solver_phase_timing(SimpleFluid::SolverPhase::Step).seconds, first_step_seconds);
    EXPECT_NEAR(SurfaceGas::escaped(*gas), escaped, 1.e-14);
    EXPECT_NEAR(solver_coupling.free_surface_diagnostics().vented_gas_moles.at(SurfaceGas::gas_name), vented, 1.e-14);
    EXPECT_EQ(solver_coupling.free_surface_history().size(), history_size + 2);
}

TEST(BoussinesqCouplingIntervalTest, CheckpointInitializesLazyMaterialAndGasDependencies)
{
    auto mesh = make_column();
    auto solver_shared = std::make_shared<Solver>(mesh, planar_boundaries(), time_options(Coupling::PISO),
        SimpleFluid::LinearSolverOptions{}, physical_options());
    auto& solver = *solver_shared;
    SimpleFluid::MultiphysicsSolverCoupler<Pack> solver_coupling(solver_shared);
    solver_coupling.configure_material_feedback(material_feedback_options());
    solver_coupling.add_prescribed_heat_source().initialize_constant(0.0);
    auto& gas = solver_coupling.configure_reacting_gas(gas_options());
    // Accepted catalog-keyed source/escape histories own replay, not a donor-deficit proxy.
    // Supported direct field initialization without initialize_linear_temperature().
    solver.temperature().put_scalar(300.0);
    ASSERT_NE(solver_coupling.configure_free_surface(free_surface_options(10)), nullptr);
    EXPECT_FALSE(gas.initial_state_initialized());
    auto checkpoint = solver_coupling.create_coupling_checkpoint();
    EXPECT_TRUE(gas.initial_state_initialized());
    EXPECT_TRUE(solver_coupling.find_free_surface_model()->initialized());
    EXPECT_NEAR(SurfaceGas::compartment(gas, SurfaceGas::Phase::Dissolved), 1.0, 1.e-14);
    solver_coupling.restore_coupling_checkpoint(checkpoint);
    EXPECT_TRUE(solver_coupling.planar_ale_enabled());
    solver_coupling.accept_coupling_checkpoint(checkpoint);
}

namespace TypedSpeciesSurface
{
namespace M = SimpleFluid::Testing::ReactingMixture;
namespace R = SimpleFluid::Reacting;
using Model = SimpleFluid::MultiphysicsSolverCoupler<Pack>::reacting_gas_model_type;
double global_mass(const Model& model)
{
    double local = 0, global = 0;
    const auto& field = model.liquid_mass_density();
    for (std::size_t c = 0; c < field.mesh().num_owned_cells(); ++c)
        local += field.value(static_cast<Pack::local_ordinal_type>(c)) *
                 field.mesh().cell_volume(static_cast<Pack::local_ordinal_type>(c));
    Teuchos::reduceAll(*field.mesh().owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local, &global);
    return global;
}
ConfiguredCase make_with_settings(const SimpleFluid::ReactingGasOptions& settings, int maximum_correctors,
    std::size_t cells = 2, bool reordered = false)
{
    Handle::DistributionOptions distribution;
    distribution.allow_empty_partitions = true;
    std::vector<double> edges(cells + 1);
    for (std::size_t i = 0; i <= cells; ++i)
        edges[i] = static_cast<double>(i) / static_cast<double>(cells);
    auto geometry = std::make_shared<SimpleFluid::Meshes::OrthogonalCartesian3D>(
        SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{{0., 1.}, {0., 1.}, edges}});
    auto grid = std::make_shared<Handle>(std::move(geometry), distribution);
    if (reordered)
    {
        auto layout = SimpleFluid::MeshReorderingFactory<Pack>::selected_cells_first(
            std::move(grid), [](auto geometry_id, const auto&) { return geometry_id % 2 != 0; });
        grid = std::const_pointer_cast<Handle>(std::move(layout.mesh));
    }

    // Resolve the small bubble displacement against the much larger finite liquid inventory.
    // Physical convergence/conservation tolerances retain the common fixture's original values.
    SimpleFluid::LinearSolverOptions linear;
    linear.tolerance = 1e-13;
    linear.preconditioner = SimpleFluid::LinearPreconditioner::None;
    auto solver =
        std::make_shared<Solver>(grid, planar_boundaries(), time_options(Coupling::PISO), linear, physical_options());
    auto coupling = std::make_unique<SimpleFluid::MultiphysicsSolverCoupler<Pack>>(solver);
    coupling->configure_material_feedback(material_feedback_options());
    auto& gas = coupling->configure_reacting_gas(settings);
    coupling->find_reacting_gas_transport_driver()->set_transport_linear_solver_options(linear);
    coupling->initialize_heated_box(300, 300);
    auto options = free_surface_options(maximum_correctors);
    options.initial_liquid_volume.reset();
    options.liquid_mass.initial_liquid_mass = global_mass(gas);
    coupling->configure_free_surface(options);
    return {std::move(grid), std::move(solver), std::move(coupling), nullptr};
}

ConfiguredCase make(double heat_rate = .4, bool bubbles = false, bool fail_expanded_volume = false,
    decltype(SimpleFluid::ReactingGasOptions::species_source) custom_source = {}, int maximum_correctors = 60,
    double expansion = 1e-3)
{
    M::Mixture mixture(false, false, R::EnergyConvention::SensibleEnergy, 0);
    mixture.liquid = R::make_linear_compressible_mixture_liquid(
        mixture.catalog, M::bounds,
        [expansion](std::span<const double>)
        {
            // Valid caloric derivative over the EOS bounds; the Boussinesq temperature owner still uses cp=2.
            return R::LinearCompressibleMixtureLiquid{300, 101325, 10, 100000, expansion, 1e-9, 0, .01, 0};
        },
        R::EnergyConvention::SensibleEnergy);
    M::InitialMixture seed;
    seed.product_concentration = .2;
    if (bubbles)
        seed.populations = {{"micro", 1e4, 1e-9, .25}, {"large", 2e3, 2e-9, .6}};
    auto settings = M::field_options(mixture, seed);
    settings.reference_pressure = 101325;
    settings.species_properties = {mixture.transport(M::gas_one, 0, 1e-5), mixture.transport(M::gas_two, 0, 2e-5)};
    settings.rise_velocity_mode = SimpleFluid::BubbleRiseVelocityMode::ConstantSlip;
    settings.constant_slip_velocity = bubbles ? .02 : 0;
    settings.free_surface_patches = {"zmax"};
    settings.initial_species_state = [mixture, seed](const R::ReactionEnvironment& environment, std::int64_t gid)
    {
        auto local = seed;
        local.reactant_concentration = gid == 0 ? .2 : .1;
        return M::initial_cell(mixture, environment, local).species;
    };
    settings.species_source = [heat_rate, fail_expanded_volume](const R::ReactionContext& context, double duration)
    {
        const double reactant = context.state.amount(context.catalog, M::reactant, R::SpeciesPhase::Liquid);
        if (fail_expanded_volume && duration > 1e-3 && context.environment.bulkVolume > .5 * (1 + 1e-8) &&
            reactant / context.environment.bulkVolume > .15)
            throw std::runtime_error("manufactured bottom-cell expanded-volume source failure");
        R::ReactionSourceInput source;
        source.heat.integratedEnergy = heat_rate * duration * context.environment.bulkVolume;
        return source;
    };
    if (custom_source)
        settings.species_source = std::move(custom_source);
    return make_with_settings(settings, maximum_correctors);
}
} // namespace TypedSpeciesSurface

namespace Dense = SimpleFluid::Testing::ALESpeciesDense;

struct ObservedGasSlots
{
    const Dense::State& dense;
    int rank;
    std::size_t ordinal = 0;

    void skip(std::size_t count)
    {
        ASSERT_LE(count, dense.size() - ordinal) << "oversized skip at dense ordinal " << ordinal;
        for (; count > 0; --count, ++ordinal)
        {
            const auto& slot = dense[ordinal];
            SCOPED_TRACE(testing::Message() << "rank " << rank << ", skipped slot " << ordinal << " " << slot.identity);
            EXPECT_TRUE(slot.structural_zero);
            EXPECT_EQ(slot.value, 0.);
            EXPECT_EQ(slot.allowance, 0.);
        }
    }

    void ordinary(double value) { emitted(Dense::SlotKind::Ordinary, value, 0); }
    void signed_net(double value, double allowance) { emitted(Dense::SlotKind::SignedNet, value, allowance); }
    void eqmom_segment(std::size_t owned, std::size_t segment, std::span<const double> block)
    {
        for (std::size_t k = 0; k < block.size(); ++k)
        {
            ASSERT_LT(ordinal, dense.size());
            EXPECT_EQ(dense[ordinal].identity,
                "cell[" + std::to_string(owned) + "]/eqmom/" + std::to_string(segment) + "/" + std::to_string(k));
            ordinary(block[k]);
        }
    }

    void emitted(Dense::SlotKind kind, double value, double allowance)
    {
        ASSERT_LT(ordinal, dense.size());
        const auto& slot = dense[ordinal];
        SCOPED_TRACE(testing::Message() << "rank " << rank << ", emitted slot " << ordinal << " " << slot.identity);
        ++ordinal;
        EXPECT_FALSE(slot.structural_zero);
        EXPECT_EQ(kind, slot.kind);
        EXPECT_EQ(value, slot.value);
        EXPECT_EQ(allowance, slot.allowance);
        if (slot.value == 0.)
            EXPECT_EQ(std::signbit(value), std::signbit(slot.value));
        if (slot.allowance == 0.)
            EXPECT_EQ(std::signbit(allowance), std::signbit(slot.allowance));
    }
};

template<class Model> Dense::State check_gas_slots(const Model& gas, const Handle& mesh)
{
    auto expected = Dense::capture(gas, mesh);
    ObservedGasSlots observed{expected, mesh.owned_cell_map()->getComm()->getRank()};
    SimpleFluid::detail::ale_species::visit_typed_gas_state(gas, mesh, observed);
    EXPECT_EQ(observed.ordinal, expected.size());
    return expected;
}

class DenseCorrectorTrace
{
public:
    explicit DenseCorrectorTrace(const ConfiguredCase& fixture)
        : mesh(*fixture.mesh), gas(*fixture.coupling->find_reacting_gas_model()), previous(check_gas_slots(gas, mesh))
    {
    }

    void observe(const SimpleFluid::ALEConvergenceObservation& row)
    {
        SCOPED_TRACE(testing::Message() << "corrector " << row.corrector);
        auto current = check_gas_slots(gas, mesh);
        last = Dense::compare(previous, current);
        previous = std::move(current);
        rows.push_back(row);
        local_maxima.push_back(last.residual);
    }

    std::vector<double> check_gates() const
    {
        const auto& comm = *mesh.owned_cell_map()->getComm();
        const int count = static_cast<int>(local_maxima.size());
        int shortest = 0, longest = 0;
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, 1, &count, &shortest);
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &count, &longest);
        EXPECT_EQ(shortest, longest);
        std::vector<double> global(shortest);
        if (shortest > 0)
            Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, shortest, local_maxima.data(), global.data());
        for (int i = 0; i < shortest; ++i)
        {
            SCOPED_TRACE(i);
            EXPECT_EQ(rows[i].corrector, i + 1);
            EXPECT_EQ((rows[i].blocking_mask & (std::size_t{1} << 6)) != 0, global[i] > rows[i].gas_tolerance);
        }
        return global;
    }

    const Handle& mesh;
    const TypedSpeciesSurface::Model& gas;
    Dense::State previous;
    Dense::Maximum last;
    std::vector<SimpleFluid::ALEConvergenceObservation> rows;
    std::vector<double> local_maxima;
};

TEST(ALESpeciesDenseOracleTest, VisitsNamedSlotsForChemistryPopulationExchangeAndEscape)
{
    namespace G = SimpleFluid::Testing::GeneralGasModel;
    namespace M = TypedSpeciesSurface::M;
    namespace R = TypedSpeciesSurface::R;
    using P = R::SpeciesPhase;
    auto parameters = G::populated(); // Both named bins contain both gases and slip through the top boundary.
    parameters.reactant_concentration = .1;
    parameters.source = [](const R::ReactionContext& context, double dt)
    {
        const double cell = context.environment.location.value().centroid[2] > .5 ? 2. : 1.;
        const double n = cell * 1e-6 * dt;
        R::ReactionSourceInput source;
        source.integratedExtents = {{M::conversion, 4 * n}};
        source.heat.integratedEnergy = .125 * cell * dt;
        source.externalTransfers = {{"liquid", M::reactant, P::Liquid, n, .010 * n, cell, {}, {}},
            {"dissolved", M::gas_two, P::Dissolved, 3 * n, .004 * (3 * n), -2 * cell, {0., cell, 0.}, {}},
            {"feed", M::gas_one, P::Dispersed, n, .002 * n, 3 * cell, {-5 * cell, 7 * cell, 11 * cell}, "large"},
            {"draw", M::gas_one, P::Dispersed, -2 * n, .002 * (-2 * n), -13 * cell, {17 * cell, -19 * cell, -23 * cell},
                "large"}};
        return source;
    };
    parameters.population = [](const G::B::MultispeciesPopulationContext&, double dt)
    {
        G::B::MultispeciesPopulationPacket packet;
        packet.transfers = {{M::gas_two, P::Dissolved, P::Dispersed, {}, "micro", 2e-7 * dt},
            {M::gas_one, P::Dispersed, P::Dissolved, "large", {}, 1e-7 * dt}};
        return packet;
    };
    G::Fixture<Handle> fixture(make_column(), parameters);
    fixture.initialize();
    const auto& gas = fixture.model;
    EXPECT_TRUE(gas.source_ledgers().empty());
    EXPECT_TRUE(gas.population_ledgers().empty());
    EXPECT_TRUE(gas.escape_ledgers().empty());
    const auto initial = check_gas_slots(gas, *fixture.grid);
    constexpr double dt = .01;
    fixture.advance(dt, dt);
    const auto populated = check_gas_slots(gas, *fixture.grid);
    EXPECT_EQ(initial.size(), populated.size());

    const auto& catalog = gas.options().reaction_mechanism->catalog();
    const auto owned = fixture.grid->num_owned_cells();
    ASSERT_EQ(gas.source_ledgers().size(), owned);
    ASSERT_EQ(gas.population_ledgers().size(), owned);
    ASSERT_EQ(gas.escape_ledgers().size(), owned);
    for (std::size_t i = 0; i < owned; ++i)
    {
        const bool top = fixture.grid->cell_centroid(static_cast<Pack::local_ordinal_type>(i)).z > .5;
        const auto& source = gas.source_ledgers()[i];
        EXPECT_LT(source.chemicalChange.amount(catalog, M::reactant, P::Liquid), 0.);
        EXPECT_GT(source.externalChange.amount(catalog, M::reactant, P::Liquid), 0.);
        EXPECT_LT(source.externalChange.amount(catalog, M::gas_one, P::Dispersed, "large"), 0.);
        const auto& exchange = gas.population_ledgers()[i].chemicalChange;
        EXPECT_GT(exchange.amount(catalog, M::gas_two, P::Dispersed, "micro"), 0.);
        EXPECT_LT(exchange.amount(catalog, M::gas_one, P::Dispersed, "large"), 0.);
        const auto escaped = gas.escape_ledgers()[i].externalChange.amount(catalog, M::gas_one, P::Dispersed, "large");
        if (top)
            EXPECT_LT(escaped, 0.);
        else
            EXPECT_EQ(escaped, 0.);
    }
    const auto subset = std::ranges::find(populated, "subset/finite_reactant/solution", &Dense::Entry::identity);
    ASSERT_NE(subset, populated.end());
    EXPECT_LT(subset->value, 0.);
    EXPECT_GT(subset->allowance, 0.);
}

TEST(ALESpeciesDenseOracleTest, SuccessiveMixedPopulationTrialsMatchDenseResidualHistory)
{
    auto fixture = TypedSpeciesSurface::make(0, true);
    auto& coupling = *fixture.coupling;
    const auto& gas = *coupling.find_reacting_gas_model();
    EXPECT_TRUE(gas.source_ledgers().empty());
    EXPECT_TRUE(gas.population_ledgers().empty());
    EXPECT_TRUE(gas.escape_ledgers().empty());
    DenseCorrectorTrace trace(fixture);
    coupling.set_ale_convergence_observer([&](const auto& row) { trace.observe(row); });
    coupling.step();
    const auto expected = trace.check_gates();
    const auto& history = coupling.planar_ale_diagnostics().gas_state_residual_history;
    ASSERT_EQ(history.size(), expected.size());
    ASSERT_GE(history.size(), 2u);
    EXPECT_EQ(expected.front(), 1.);
    EXPECT_LT(expected.back(), expected.front());
    EXPECT_GT(gas.physical_escape_events().size(), 0u);
    for (std::size_t i = 0; i < expected.size(); ++i)
        EXPECT_EQ(history[i], expected[i]) << "corrector " << i + 1;
}

TEST(ALESpeciesDenseOracleTest, DissolvedOnlyGrossEventsStraddleTheGasGateAfterLiquidOnlyOmissions)
{
    namespace R = TypedSpeciesSurface::R;
    using Phase = R::SpeciesPhase;
    constexpr R::SpeciesId solvent = 73, tracer = 19;
    constexpr auto convention = R::EnergyConvention::SensibleEnergy;
    const auto catalog = std::make_shared<const R::SpeciesCatalog>(std::vector<R::SpeciesDefinition>{
        {solvent, "solvent", 1., {{"S", 1}}, {Phase::Liquid}}, {tracer, "tracer", .5, {{"T", 1}}, {Phase::Dissolved}}});
    SimpleFluid::ReactingGasOptions settings;
    settings.mode = SimpleFluid::ReactingGasMode::Species;
    settings.solution_transport = SimpleFluid::ReactingTransportMode::Advective;
    settings.bubble_transport = SimpleFluid::BubbleTransportMode::General;
    settings.rise_velocity_mode = SimpleFluid::BubbleRiseVelocityMode::ZeroSlip;
    settings.free_surface_patches = {"zmax"};
    settings.population_ids = {"small", "large"};
    settings.reference_pressure = 101325.;
    settings.reaction_mechanism =
        std::make_shared<const R::ReactionMechanism>(catalog, std::vector<R::ReactionDefinition>{}, convention);
    const R::ThermodynamicBounds bounds{250, 500, 10000, 2e6};
    settings.gas_thermodynamics = R::make_ideal_gas_mixture(catalog, {{20, 300, 0}, {20, 300, 0}}, bounds, convention);
    settings.liquid_thermodynamics = R::make_linear_compressible_mixture_liquid(
        catalog, bounds, [](std::span<const double>)
        { return R::LinearCompressibleMixtureLiquid{300, 101325, 10, 2, 0, 0, 0, .01, 0}; }, convention);
    settings.initial_species_state = [catalog](const R::ReactionEnvironment& env, std::int64_t)
    {
        R::CellSpeciesState state(*catalog);
        state.dispersedPopulations = {{"small", {0., 0.}}, {"large", {0., 0.}}};
        state.set_amount(*catalog, solvent, Phase::Liquid, 9.5 * env.bulkVolume);
        state.set_amount(*catalog, tracer, Phase::Dissolved, env.bulkVolume);
        return state;
    };
    settings.initial_population_numbers = [](const R::ReactionContext&) { return std::vector<double>{0., 0.}; };

    // Adjacent binary64 packet sizes straddle the gate. The power-of-two dt
    // and two-cell sum preserve their relative difference in the global receipts.
    constexpr double gate = 1e-10, dt = 1. / 64;
    const double above = 1. - gate;
    const double below = std::nextafter(above, 1.);
    ASSERT_GT(1. - above, gate);
    ASSERT_LT(1. - below, gate);
    for (const double scale : {below, above})
    {
        SCOPED_TRACE(testing::Message() << "expected residual " << std::setprecision(17) << 1. - scale);
        settings.species_source = [scale](const R::ReactionContext& context, double duration)
        {
            const double moles = duration * (context.environment.time < duration / 2 ? 1. : scale);
            R::ReactionSourceInput source;
            source.externalTransfers = {{"in", tracer, Phase::Dissolved, moles, .5 * moles, 0., {}, {}},
                {"out", tracer, Phase::Dissolved, -moles, -.5 * moles, 0., {}, {}}};
            return source;
        };
        auto fixture = TypedSpeciesSurface::make_with_settings(settings, 4);
        auto& coupling = *fixture.coupling;
        fixture.solver->set_time_step(dt);
        const auto& gas = *coupling.find_reacting_gas_model();
        EXPECT_TRUE(gas.source_ledgers().empty());
        EXPECT_TRUE(gas.population_ledgers().empty());
        EXPECT_TRUE(gas.escape_ledgers().empty());
        const auto cold = check_gas_slots(gas, *fixture.mesh);
        // Five nonliquid compartments in seven cell arrays, eight event slots
        // per compartment, and the gas subset. The dissolved-only tracer contributes none.
        const auto omitted = 35 * fixture.mesh->num_owned_cells() + 5 * 8 + 1;
        EXPECT_EQ(std::ranges::count(cold, true, &Dense::Entry::structural_zero), omitted);
        coupling.step();
        EXPECT_EQ(gas.source_ledgers().size(), fixture.mesh->num_owned_cells());
        EXPECT_EQ(gas.population_ledgers().size(), fixture.mesh->num_owned_cells());
        EXPECT_EQ(gas.escape_ledgers().size(), fixture.mesh->num_owned_cells());

        DenseCorrectorTrace trace(fixture);
        const auto tracer_net =
            std::ranges::find(trace.previous, "event/tracer/dissolved/signed source", &Dense::Entry::identity);
        EXPECT_NE(tracer_net, trace.previous.end());
        if (tracer_net != trace.previous.end())
        {
            EXPECT_FALSE(tracer_net->structural_zero);
            EXPECT_EQ(tracer_net->value, 0.);
            EXPECT_GT(tracer_net->allowance, 0.);
        }
        coupling.set_ale_convergence_observer([&](const auto& row) { trace.observe(row); });
        coupling.step();
        const auto residuals = trace.check_gates();
        ASSERT_FALSE(residuals.empty());
        EXPECT_EQ(residuals.front(), 1. - scale);
        EXPECT_EQ(trace.rows.front().gas_tolerance, gate);
        EXPECT_EQ(coupling.planar_ale_diagnostics().gas_state_residual_history, residuals);
        EXPECT_EQ(residuals.size(), scale == above ? 2u : 1u);
    }
}

void expect_dense_failure_slot(const DenseCorrectorTrace& trace, const std::string& reason)
{
    ASSERT_LT(trace.last.slot, trace.previous.size());
    EXPECT_FALSE(trace.previous[trace.last.slot].structural_zero);
    // This winner follows omitted slots, so a packed-storage index would differ.
    EXPECT_TRUE(std::any_of(trace.previous.begin(), trace.previous.begin() + trace.last.slot,
        [](const auto& entry) { return entry.structural_zero; }));
    EXPECT_NE(reason.find("Local largest species/event residual at entry " + std::to_string(trace.last.slot) + ":"),
        std::string::npos)
        << reason;
}

TEST(ALESpeciesDenseOracleTest, OpposingPacketsSelectDenseSlotAndRollbackBeforeRetry)
{
    namespace M = TypedSpeciesSurface::M;
    namespace R = TypedSpeciesSurface::R;
    using Phase = R::SpeciesPhase;
    const auto source = [](const R::ReactionContext& context, double dt)
    {
        const bool upper = context.environment.location.value().centroid[2] > .5;
        const bool expanded = context.environment.bulkVolume > .5 * (1 + 1e-8);
        const double z = expanded ? (upper ? 4. : 2.) : 1.;
        const double amount = 1e-4 * dt;
        R::ReactionSourceInput input;
        input.heat.integratedEnergy = dt > 1e-3 ? .4 * dt * context.environment.bulkVolume : 0.;
        input.externalTransfers = {{"feed", M::gas_two, Phase::Dissolved, amount, .004 * amount, 3., {-5., 7., z}, {}},
            {"draw", M::gas_two, Phase::Dissolved, -2 * amount, -.008 * amount, -3., {5., -7., -z}, {}},
            {"replace", M::product, Phase::Liquid, amount, .004 * amount, 0., {}, {}}};
        return input;
    };
    constexpr int limit = 2;
    auto fixture = TypedSpeciesSurface::make(0, false, false, source, limit);
    auto& coupling = *fixture.coupling;
    const auto& gas = *coupling.find_reacting_gas_model();
    const auto accepted = Dense::capture(gas, *fixture.mesh);
    const auto receipt = gas.species_event_receipt();
    const auto history_size = coupling.free_surface_history().size();
    const auto geometry = capture_geometry(*fixture.mesh);
    DenseCorrectorTrace failure(fixture);
    coupling.set_ale_convergence_observer([&](const auto& row) { failure.observe(row); });
    EXPECT_THROW(coupling.step(), std::runtime_error);
    const auto rejected = failure.check_gates();
    ASSERT_EQ(rejected.size(), limit);
    EXPECT_EQ(rejected.back(), .75);
    const auto& diagnostics = coupling.planar_ale_diagnostics();
    EXPECT_EQ(diagnostics.rejected_transactions, 1u);
    expect_dense_failure_slot(failure, diagnostics.last_rejection_reason);
    EXPECT_EQ(check_gas_slots(gas, *fixture.mesh), accepted);
    EXPECT_EQ(gas.species_event_receipt(), receipt);
    EXPECT_EQ(coupling.free_surface_history().size(), history_size);
    EXPECT_EQ(fixture.solver->time(), 0.);
    expect_geometry_restored(*fixture.mesh, geometry);

    fixture.solver->set_time_step(1e-3);
    DenseCorrectorTrace retry(fixture);
    coupling.set_ale_convergence_observer([&](const auto& row) { retry.observe(row); });
    coupling.step();
    const auto expected = retry.check_gates();
    EXPECT_EQ(coupling.planar_ale_diagnostics().gas_state_residual_history, expected);
    ASSERT_GE(expected.size(), 2u);
    EXPECT_EQ(expected.front(), rejected.front());
    EXPECT_EQ(gas.species_event_receipt().revision, receipt.revision + 1);
    EXPECT_EQ(coupling.free_surface_history().size(), history_size + 1);
    const auto& events = gas.species_step_events();
    const auto draw = std::ranges::find_if(
        events, [](const auto& e) { return e.species == M::gas_two && e.phase == Phase::Dissolved; });
    EXPECT_NE(draw, events.end());
    if (draw != events.end())
    {
        EXPECT_GT(draw->external_supply, 0.);
        EXPECT_GT(draw->external_withdrawal, draw->external_supply);
        EXPECT_LT(draw->signed_source_change, 0.);
    }

    const auto populated = Dense::capture(gas, *fixture.mesh);
    const auto accepted_receipt = gas.species_event_receipt();
    const auto accepted_history = coupling.planar_ale_diagnostics().gas_state_residual_history;
    fixture.solver->set_time_step(.01);
    DenseCorrectorTrace warm(fixture);
    coupling.set_ale_convergence_observer([&](const auto& row) { warm.observe(row); });
    EXPECT_THROW(coupling.step(), std::runtime_error);
    const auto warm_residuals = warm.check_gates();
    ASSERT_EQ(warm_residuals.size(), limit);
    EXPECT_EQ(warm_residuals.back(), .75);
    expect_dense_failure_slot(warm, coupling.planar_ale_diagnostics().last_rejection_reason);
    EXPECT_EQ(check_gas_slots(gas, *fixture.mesh), populated);
    EXPECT_EQ(gas.species_event_receipt(), accepted_receipt);
    EXPECT_EQ(coupling.planar_ale_diagnostics().gas_state_residual_history, accepted_history);
    EXPECT_EQ(fixture.solver->time(), accepted_receipt.interval_end);
    EXPECT_EQ(coupling.free_surface_history().size(), history_size + 1);
}

TEST(BoussinesqSpeciesPlanarALETest, ThermalPredictorChecksBothEosAndAcceptedCapacity)
{
    using SimpleFluid::detail::ale_thermal::predict;
    constexpr SimpleFluid::Reacting::ThermodynamicBounds liquid{250., 450., 1., 2.}, gas{260., 500., 1., 2.};
    EXPECT_EQ(predict(300., 40., 2., 4., liquid, gas), 305.);
    EXPECT_EQ(predict(300., 0., 2., 4., liquid, gas), 300.);
    EXPECT_EQ(predict(300., -320., 2., 4., liquid, gas), 260.);
    EXPECT_EQ(predict(300., 1200., 2., 4., liquid, gas), 450.);
    EXPECT_FALSE(predict(300., -321., 2., 4., liquid, gas));
    EXPECT_FALSE(predict(300., 1201., 2., 4., liquid, gas));
    for (double invalid : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_FALSE(predict(300., 40., invalid, 4., liquid, gas));
        EXPECT_FALSE(predict(300., 40., 2., invalid, liquid, gas));
    }
    EXPECT_FALSE(predict(300., std::numeric_limits<double>::infinity(), 2., 4., liquid, gas));
}

TEST(BoussinesqSpeciesPlanarALETest, ThermalPredictorSeedsOnlyTheFirstIterateAndChargesHalfTheInterval)
{
    namespace R = SimpleFluid::Reacting;
    constexpr auto flag = "SIMPLEFLUID_ALE_THERMAL_PREDICTOR";
    struct Restore
    {
        std::optional<std::string> previous;
        ~Restore()
        {
            if (previous)
                setenv("SIMPLEFLUID_ALE_THERMAL_PREDICTOR", previous->c_str(), 1);
            else
                unsetenv("SIMPLEFLUID_ALE_THERMAL_PREDICTOR");
        }
    } restore;
    if (const auto* value = std::getenv(flag))
        restore.previous = value;
    const auto comm = Tpetra::getDefaultComm();
    for (const double expansion : {0., 1e-3})
    {
        SCOPED_TRACE(expansion);
        std::vector<double> baseline;
        for (int mode : {0, 1, 2, 3})
        {
            SCOPED_TRACE(mode);
            // One disabled rank, including an empty owner, must veto prediction globally.
            if (mode == 2 && comm->getSize() == 1)
                continue;
            setenv(flag, mode == 0 || (mode == 2 && comm->getRank() == comm->getSize() - 1) ? "0" : "1", 1);
            std::optional<double> first;
            bool active = false;
            const auto source = [&](const R::ReactionContext& context, double)
            {
                if (active && !first)
                    first = context.environment.temperature;
                if (active && mode == 3)
                    throw std::runtime_error("Stop after observing the collective EOS fallback");
                return R::ReactionSourceInput{};
            };
            auto state = TypedSpeciesSurface::make(0., false, false, source, 60, expansion);
            auto& coupling = *state.coupling;
            coupling.add_prescribed_heat_source().initialize_constant(0.);
            const auto n = state.mesh->num_owned_cells();
            std::vector<double> energy(n, .004);
            // One cell would exceed the temperature domain. Observe only the seed
            // and force rollback before the physical source is applied.
            if (mode == 3)
                for (size_t i = 0; i < n; ++i)
                    if (state.mesh->cell_geometry_global_id(static_cast<Pack::local_ordinal_type>(i)) == 0)
                        energy[i] = 1e6;
            coupling.set_coupling_interval_energy(energy, .02);
            const double old_energy = coupling_sensible_energy(state);
            double seed = 300.;
            if (mode == 1 && n)
            {
                const double mass =
                    coupling.liquid_mass_inventory().cellMassInventory().value(0) * state.mesh->cell_volume(0);
                seed += .002 / (mass * state.solver->material_properties().specific_heat_capacity.value(0));
            }
            std::optional<std::size_t> final_mask;
            coupling.set_ale_convergence_observer(
                [&](const auto& observation) { final_mask = observation.blocking_mask; });
            active = true;
            if (mode == 3)
            {
                EXPECT_THROW(coupling.step(), std::exception);
                EXPECT_EQ(state.solver->time(), 0.);
                EXPECT_EQ(coupling_sensible_energy(state), old_energy);
            }
            else
            {
                ASSERT_NO_THROW(coupling.step());
                EXPECT_EQ(state.solver->time(), .01);
                EXPECT_EQ(final_mask, 0u);
                EXPECT_NEAR(coupling_sensible_energy(state) - old_energy, .004, 2e-8);
                for (size_t i = 0; i < n; ++i)
                {
                    const double value = state.solver->temperature().value(static_cast<Pack::local_ordinal_type>(i));
                    if (mode == 0)
                        baseline.push_back(value);
                    else if (expansion == 0 || mode == 2)
                        EXPECT_EQ(value, baseline.at(i));
                    else
                        // A different iterate changes roundoff on a moving grid.
                        EXPECT_LE(std::abs(value / baseline.at(i) - 1), 16 * std::numeric_limits<double>::epsilon());
                }
            }
            if (n)
            {
                ASSERT_TRUE(first.has_value());
                EXPECT_DOUBLE_EQ(*first, seed);
            }
        }
    }
}

TEST(BoussinesqSpeciesPlanarALETest, FollowsTransportedLiquidAndExactEOSFacePacketsOnActualEmptyOwners)
{
    auto configured = TypedSpeciesSurface::make();
    auto& coupling = *configured.coupling;
    auto& gas = *coupling.find_reacting_gas_model();
    const double old_mass = coupling.liquid_mass_inventory().totalMass();
    const auto before = gas.species_event_receipt();
    coupling.step();
    EXPECT_TRUE(coupling.liquid_mass_inventory().speciesBound());
    EXPECT_NEAR(coupling.liquid_mass_inventory().totalMass(), old_mass, 2e-12);
    EXPECT_EQ(gas.species_event_receipt().revision, before.revision + 1);
    EXPECT_EQ(gas.liquid_transport_volume_receipt().event, gas.species_event_receipt());
    EXPECT_EQ(gas.liquid_transport_volume_receipt().geometry_epoch, SimpleFluid::mesh_geometry_epoch(*configured.mesh));
    EXPECT_TRUE(gas.liquid_transport_volume_receipt().complete_carrier);
    EXPECT_GT(coupling.free_surface_diagnostics().pool_level, 1.);
    EXPECT_NEAR(coupling.planar_ale_diagnostics().liquid_mass_residual, 0., 1e-12);
    int local_empty = configured.mesh->num_owned_cells() == 0, empty = 0;
    Teuchos::reduceAll(*configured.mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_empty, &empty);
    if (configured.mesh->owned_cell_map()->getComm()->getSize() == 4)
        EXPECT_EQ(empty, 2);
}

TEST(BoussinesqSpeciesPlanarALETest, ConstantPressureStepPreservesLastStatisticsVoidVolume)
{
    auto configured = TypedSpeciesSurface::make(0, true);
    auto& coupling = *configured.coupling;
    auto& gas = *coupling.find_reacting_gas_model();
    const double pressure_before = gas.absolute_pressure_offset();
    const double initial_void = gas.global_submerged_bubble_volume();
    ASSERT_GT(initial_void, 0.0);
    EXPECT_NEAR(gas.last_statistics().void_volume, initial_void, 1.0e-12);

    coupling.step();
    const auto surface = coupling.free_surface_diagnostics();
    EXPECT_DOUBLE_EQ(surface.headspace.pressure, pressure_before);
    EXPECT_DOUBLE_EQ(gas.absolute_pressure_offset(), pressure_before);
    const double actual_void = gas.global_submerged_bubble_volume();
    EXPECT_GT(actual_void, 0.0);
    EXPECT_NEAR(surface.submerged_bubble_volume, actual_void, 1.0e-12);
    EXPECT_NEAR(gas.last_statistics().void_volume, actual_void, 1.0e-12);
}
TEST(BoussinesqSpeciesPlanarALETest, MixedPopulationEscapeAndIntervalReplayCommitEverySpeciesOnce)
{
    auto configured = TypedSpeciesSurface::make(0, true);
    auto& coupling = *configured.coupling;
    auto& gas = *coupling.find_reacting_gas_model();
    auto checkpoint = coupling.create_coupling_checkpoint();
    const auto accepted_receipt = gas.species_event_receipt();
    const auto* scalar = coupling.find_scalar_void_fraction_model();
    ASSERT_NE(scalar, nullptr);
    std::vector<double> accepted_alpha, accepted_source;
    for (std::size_t owned = 0; owned < configured.mesh->num_owned_cells(); ++owned)
        accepted_alpha.push_back(scalar->alpha_g().value(static_cast<Pack::local_ordinal_type>(owned)));
    coupling.step();
    const auto accepted_surface = coupling.free_surface_diagnostics();
    const auto accepted_events = gas.physical_escape_events();
    const auto accepted_step = gas.species_event_receipt();
    const auto accepted_mass = coupling.liquid_mass_inventory().totalMass();
    double local_change = 0., global_change = 0.;
    for (std::size_t owned = 0; owned < accepted_alpha.size(); ++owned)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(owned);
        const double change = scalar->alpha_g().value(cell) - accepted_alpha[owned];
        local_change = std::max(local_change, std::abs(change));
        EXPECT_DOUBLE_EQ(scalar->alpha_g().value(cell), gas.alpha_g().value(cell));
        EXPECT_NEAR(scalar->source_alpha_total().value(cell), change / accepted_step.time_step, 1e-13);
        accepted_source.push_back(scalar->source_alpha_total().value(cell));
    }
    Teuchos::reduceAll(
        *configured.mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_change, &global_change);
    EXPECT_GT(global_change, 0.); // The full-step assertion must see actual population transport/escape.
    SimpleFluid::GasMolesBySpecies expected;
    for (const auto& event : accepted_events)
        if (event.phase == SimpleFluid::Reacting::SpeciesPhase::Dispersed ||
            event.phase == SimpleFluid::Reacting::SpeciesPhase::Resolved)
            expected[gas.options()
                    .reaction_mechanism->catalog()
                    .species()[gas.options().reaction_mechanism->catalog().index(event.species)]
                    .name] += event.moles;
    for (const auto& name : {"gas_one", "gas_two"})
    {
        EXPECT_GT(expected.at(name), 0);
        EXPECT_DOUBLE_EQ(accepted_surface.vented_gas_moles.at(name), expected.at(name));
    }
    coupling.restore_coupling_checkpoint(checkpoint);
    EXPECT_EQ(gas.species_event_receipt(), accepted_receipt);
    EXPECT_TRUE(coupling.free_surface_diagnostics().vented_gas_moles.empty());
    coupling.step();
    EXPECT_EQ(gas.species_event_receipt().revision, accepted_step.revision);
    EXPECT_DOUBLE_EQ(gas.species_event_receipt().interval_end, accepted_step.interval_end);
    EXPECT_DOUBLE_EQ(gas.species_event_receipt().time_step, accepted_step.time_step);
    EXPECT_GT(gas.species_event_receipt().publication_nonce, accepted_step.publication_nonce);
    EXPECT_EQ(gas.physical_escape_events(), accepted_events);
    EXPECT_EQ(coupling.free_surface_diagnostics().vented_gas_moles, accepted_surface.vented_gas_moles);
    EXPECT_DOUBLE_EQ(coupling.liquid_mass_inventory().totalMass(), accepted_mass);
    for (std::size_t owned = 0; owned < accepted_source.size(); ++owned)
        EXPECT_DOUBLE_EQ(
            scalar->source_alpha_total().value(static_cast<Pack::local_ordinal_type>(owned)), accepted_source[owned]);
    coupling.accept_coupling_checkpoint(checkpoint);
}
TEST(BoussinesqSpeciesPlanarALETest, RankLocalSourceFailureAfterMotionRestoresGeometryReceiptAndRetries)
{
    auto configured = TypedSpeciesSurface::make(.4, false, true);
    auto& coupling = *configured.coupling;
    auto& gas = *coupling.find_reacting_gas_model();
    const auto receipt = gas.species_event_receipt();
    const auto surface = coupling.free_surface_diagnostics();
    const auto history = coupling.free_surface_history().size();
    const auto mass = coupling.liquid_mass_inventory().totalMass();
    const SimpleFluid::Testing::ReactingMixture::SavedReactingState<TypedSpeciesSurface::Model> saved(gas);
    std::vector<double> volumes;
    for (std::size_t c = 0; c < configured.mesh->num_owned_cells(); ++c)
        volumes.push_back(configured.mesh->cell_volume(static_cast<Pack::local_ordinal_type>(c)));
    EXPECT_ANY_THROW(coupling.step());
    saved.expect_restored(gas);
    EXPECT_EQ(gas.species_event_receipt(), receipt);
    EXPECT_DOUBLE_EQ(configured.solver->time(), 0.);
    EXPECT_DOUBLE_EQ(coupling.liquid_mass_inventory().totalMass(), mass);
    EXPECT_DOUBLE_EQ(coupling.free_surface_diagnostics().pool_level, surface.pool_level);
    EXPECT_EQ(coupling.free_surface_history().size(), history);
    for (std::size_t c = 0; c < volumes.size(); ++c)
        EXPECT_DOUBLE_EQ(configured.mesh->cell_volume(static_cast<Pack::local_ordinal_type>(c)), volumes[c]);
    // Remain below the manufactured duration threshold while resolving the
    // accepted volume increment before division by dt on double-only platforms.
    configured.solver->set_time_step(std::nextafter(1e-3, 0.));
    EXPECT_NO_THROW(coupling.step());
    EXPECT_EQ(gas.species_event_receipt().revision, receipt.revision + 1);
}

TEST(BoussinesqSpeciesPlanarALETest, ContinuousBirthAtEqualNumberAndKgHasShapeDependentCapEscape)
{
    namespace M = SimpleFluid::Testing::ReactingMixture;
    namespace R = SimpleFluid::Reacting;
    constexpr double dt = .01, cut_mass = 1e-11, rate = 2.5e5;
    constexpr double birth_count = rate * dt;
    // Beta(2,2) and Beta(3/4,1) both have E[x^3]=1/5. Their
    // fourth moments are 1/7 and 3/19, respectively.
    constexpr std::array shapes{std::array{2., 2.}, std::array{.75, 1.}};
    constexpr std::array fourth{1. / 7, 3. / 19};
    std::array<double, 2> escape{};
    double worst_local_moment_error = 0.;
    for (std::size_t variant = 0; variant < shapes.size(); ++variant)
    {
        SCOPED_TRACE(variant);
        const auto [a, b] = shapes[variant];
        M::Mixture mixture(false, false, R::EnergyConvention::SensibleEnergy, 0);
        mixture.liquid = R::make_linear_compressible_mixture_liquid(
            mixture.catalog, M::bounds, [](std::span<const double>)
            { return R::LinearCompressibleMixtureLiquid{300, 101325, 10, 100000, 1e-3, 1e-9, 0, .01, 0}; },
            R::EnergyConvention::SensibleEnergy);
        M::InitialMixture seed;
        seed.populations = {{"micro", 0., 0., 1.}};
        auto options = M::field_options(mixture, seed);
        options.reference_pressure = 101325.;
        options.rise_velocity_mode = SimpleFluid::BubbleRiseVelocityMode::ZeroSlip;
        options.free_surface_patches = {"zmax"};
        options.population_substep_relative_tolerance = .01;
        bool birth = true;
        auto eqmom = std::make_shared<R::BoussinesqEqmomOptions>();
        using Flow = R::LowMachMixtureSolver;
        std::vector<R::EqmomMassFraction> fractions;
        for (const auto& species : mixture.catalog->species())
            fractions.push_back({species.id, species.id == M::gas_one ? 1. : 0.});
        eqmom->schema =
            std::make_shared<const R::EqmomPopulationSchema>(mixture.catalog, mixture.catalog->fingerprint(), "micro",
                Flow::PhaseRoleDescriptor{Flow::PhaseRole::DispersedGas, "micro"}, cut_mass, std::move(fractions),
                std::vector<R::EqmomSegmentSpec>{
                    {0., cut_mass, R::EqmomKernelKind::Beta, 2, 3, 0, R::EqmomCoordinateKind::CubeRootPhysicalMass},
                    {cut_mass, std::numeric_limits<double>::infinity(), R::EqmomKernelKind::ShiftedGamma, 1, 2}});
        eqmom->events = [&](const R::ReactionContext&, double, double, double)
        {
            R::EqmomEventBatch event;
            if (birth)
                event.birth_kernels.push_back(
                    {0, {rate, a / (a + b), 0., 1 / (a + b)}, R::EqmomPhaseExchange::Dissolved});
            return event;
        };
        // At zero tension and common T,p, radius is proportional to x.
        // The first nonzero cap kg flux is therefore proportional to E[x^4].
        eqmom->slip_speed = [&](double radius, double, double) { return birth ? 0. : 100 * radius; };
        options.eqmom = eqmom;

        auto configured = TypedSpeciesSurface::make_with_settings(options, 60);
        const auto& comm = *configured.mesh->owned_cell_map()->getComm();
        auto& coupling = *configured.coupling;
        auto& gas = *coupling.find_reacting_gas_model();
        coupling.step();
        EXPECT_TRUE(std::ranges::none_of(gas.physical_escape_events(),
            [](const auto& event) { return event.phase == R::SpeciesPhase::Dispersed && event.moles > 0.; }));
        const auto baseline_vent = coupling.free_surface_diagnostics().vented_gas_moles;
        const auto gas_one_vented = [](const auto& vent)
        {
            const auto found = vent.find("gas_one");
            return found != vent.end() ? found->second : 0.;
        };
        const auto& schema = *eqmom->schema;
        for (std::size_t c = 0; c < configured.mesh->num_owned_cells(); ++c)
        {
            const auto cell = static_cast<Pack::local_ordinal_type>(c);
            const auto count = gas.population_number_field("micro").value(cell) * configured.mesh->cell_volume(cell);
            const auto state = gas.cell_species_state(cell);
            const auto& moles = state.dispersedPopulations.front().amounts;
            EXPECT_NEAR(count, birth_count, 2e-10 * birth_count);
            EXPECT_NEAR(schema.scaled_mass(moles), birth_count / 5, 2e-10 * birth_count / 5);
            const auto expanded = eqmom_unpack_moments(schema, count, moles, gas.eqmom_shapes()[c]);
            const auto block = expanded.segment(schema, 0);
            double expected = birth_count;
            for (unsigned k = 0; k < block.size(); ++k)
            {
                SCOPED_TRACE(k);
                const double error = std::abs(block[k] - expected) / expected;
                EXPECT_LE(error, 2e-10);
                worst_local_moment_error = std::max(worst_local_moment_error, error);
                expected *= (a + k) / (a + b + k);
            }
        }

        auto checkpoint = coupling.create_coupling_checkpoint();
        const auto previous_receipt = gas.species_event_receipt();
        birth = false;
        const auto advance = [&]
        {
            coupling.step();
            EXPECT_EQ(gas.species_event_receipt().revision, previous_receipt.revision + 1);
            double escaped = 0.;
            for (const auto& event : gas.physical_escape_events())
                if (event.species == M::gas_one && event.phase == R::SpeciesPhase::Dispersed)
                    escaped += event.moles;
            EXPECT_GT(escaped, 0.);
            const auto vented = coupling.free_surface_diagnostics().vented_gas_moles;
            const double before = gas_one_vented(baseline_vent);
            const double after = gas_one_vented(vented);
            EXPECT_NEAR(after - before, escaped,
                4096 * std::numeric_limits<double>::epsilon() * (std::abs(before) + std::abs(after) + escaped));
            return escaped;
        };
        escape[variant] = advance();
        coupling.restore_coupling_checkpoint(checkpoint);
        EXPECT_EQ(gas.species_event_receipt(), previous_receipt);
        EXPECT_EQ(coupling.free_surface_diagnostics().vented_gas_moles, baseline_vent);
        const auto replay = advance();
        EXPECT_NEAR(replay, escape[variant], 2e-10 * escape[variant]);
        coupling.accept_coupling_checkpoint(checkpoint);
        double global_error = 0;
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &worst_local_moment_error, &global_error);
        worst_local_moment_error = global_error;
    }
    // Require a resolved change with the predicted sign. The margin allows
    // for the independently converged carrier and geometry trial responses.
    EXPECT_GT(escape[1] - escape[0], .5 * (fourth[1] / fourth[0] - 1) * escape[0]);
    std::ostringstream metric;
    metric << std::scientific << worst_local_moment_error;
    testing::Test::RecordProperty("max_host_birth_moment_relative_error", metric.str());
}

TEST(BoussinesqSpeciesPlanarALETest, EqmomMassTargetedNucleationUsesTheActualCellVolume)
{
    namespace M = SimpleFluid::Testing::ReactingMixture;
    namespace R = SimpleFluid::Reacting;
    constexpr double dt = .01, cut_mass = 1e-11, target = cut_mass / 8, volumetric_rate = 2.5e5;
    M::Mixture mixture(false, false, R::EnergyConvention::SensibleEnergy, 0);
    mixture.liquid = R::make_linear_compressible_mixture_liquid(
        mixture.catalog, M::bounds, [](std::span<const double>)
        { return R::LinearCompressibleMixtureLiquid{300, 101325, 10, 100000, 1e-3, 1e-9, 0, .01, 0}; },
        R::EnergyConvention::SensibleEnergy);
    M::InitialMixture seed;
    seed.populations = {{"micro", 0., 0., 1.}};
    auto options = M::field_options(mixture, seed);
    options.reference_pressure = 101325.;
    options.rise_velocity_mode = SimpleFluid::BubbleRiseVelocityMode::ZeroSlip;
    options.free_surface_patches = {"zmax"};
    options.population_substep_relative_tolerance = .01;
    auto eqmom = std::make_shared<R::BoussinesqEqmomOptions>();
    using Flow = R::LowMachMixtureSolver;
    std::vector<R::EqmomMassFraction> fractions;
    for (const auto& species : mixture.catalog->species())
        fractions.push_back({species.id, species.id == M::gas_one ? 1. : 0.});
    eqmom->schema = std::make_shared<const R::EqmomPopulationSchema>(mixture.catalog, mixture.catalog->fingerprint(),
        "micro", Flow::PhaseRoleDescriptor{Flow::PhaseRole::DispersedGas, "micro"}, cut_mass, std::move(fractions),
        std::vector<R::EqmomSegmentSpec>{
            {0., cut_mass, R::EqmomKernelKind::Beta, 2, 3, 0, R::EqmomCoordinateKind::CubeRootPhysicalMass},
            {cut_mass, std::numeric_limits<double>::infinity(), R::EqmomKernelKind::ShiftedGamma, 1, 2}},
        R::EqmomLowerBoundaryPolicy::OpenZero, R::EqmomUpperBoundaryPolicy::Unbounded,
        R::EqmomClosureVersions{.inversion = R::EqmomInversionVersion::StrictCentered});
    const auto& schema = *eqmom->schema;
    std::size_t callbacks = 0;
    eqmom->events = [&](const R::ReactionContext& context, double, double, double)
    {
        ++callbacks;
        R::EqmomEventBatch events;
        events.birth_kernels.push_back(R::make_eqmom_beta_birth_for_mean_mass(schema,
            volumetric_rate * context.environment.bulkVolume, target,
            {R::EqmomBetaBirthWidthBasis::FractionOfNearestEndpointDistance, .01}, R::EqmomPhaseExchange::Dissolved));
        return events;
    };
    eqmom->slip_speed = [](double, double, double) { return 0.; };
    options.eqmom = eqmom;

    auto configured = TypedSpeciesSurface::make_with_settings(options, 60);
    auto& coupling = *configured.coupling;
    auto& gas = *coupling.find_reacting_gas_model();
    coupling.step();
    const auto& comm = *configured.mesh->owned_cell_map()->getComm();
    if (const char* required = std::getenv("SIMPLEFLUID_BOUSS_EQMOM_RANKS"))
        EXPECT_EQ(comm.getSize(), std::stoi(required));
    const int local_empty = configured.mesh->num_owned_cells() == 0 ? 1 : 0;
    int empty_owners = 0;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &local_empty, &empty_owners);
    EXPECT_GE(empty_owners, std::max(0, comm.getSize() - 2));
    testing::Test::RecordProperty("actual_mpi_ranks", comm.getSize());
    testing::Test::RecordProperty("empty_owners", empty_owners);
    const int local_callbacks = callbacks > 0 ? 1 : 0;
    int any_callbacks = 0;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &local_callbacks, &any_callbacks);
    EXPECT_EQ(any_callbacks, 1);
    for (std::size_t c = 0; c < configured.mesh->num_owned_cells(); ++c)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(c);
        const double density = gas.population_number_field("micro").value(cell);
        const double count = density * configured.mesh->cell_volume(cell);
        EXPECT_NEAR(density, volumetric_rate * dt, 2e-9 * volumetric_rate * dt);
        const auto state = gas.cell_species_state(cell);
        const auto& moles = state.dispersedPopulations.front().amounts;
        EXPECT_NEAR(schema.scaled_mass(moles), count * target / cut_mass, 2e-10 * count * target / cut_mass);
        const auto expanded = eqmom_unpack_moments(schema, count, moles, gas.eqmom_shapes()[c]);
        const auto inv = invert_eqmom_moments(schema, expanded);
        ASSERT_TRUE(inv.valid());
        ASSERT_EQ(inv.segments[0].status, R::EqmomInversionStatus::OneKernel);
        const auto& primary = inv.segments[0].components.front();
        EXPECT_NEAR(primary.physical_mean_kg, target, 2e-10 * target);
        EXPECT_LT(primary.local_mean, .5);
        EXPECT_NEAR(primary.width / primary.local_mean, .01, 2e-10);
    }
}

void check_prepared_eqmom_publication(bool native_beta1, bool conditional_birth = false)
{
    SCOPED_TRACE(conditional_birth ? "conditional births" : "unconditional births");
    namespace M = SimpleFluid::Testing::ReactingMixture;
    namespace R = SimpleFluid::Reacting;
    namespace E = R::eqmom_source_detail;
    namespace B = R::native_beta1_test;
    using Flow = R::LowMachMixtureSolver;
    constexpr double cut_mass = 1e-11, target = cut_mass / 8;
    constexpr double tail_count_density = 32000., film_coefficient = 1e-9, threshold = .2;
    constexpr double dt = .01, gas_molar_mass = .002;
    M::Mixture mixture(false, false, R::EnergyConvention::SensibleEnergy, 0);
    mixture.liquid = R::make_linear_compressible_mixture_liquid(
        mixture.catalog, M::bounds, [](std::span<const double>)
        { return R::LinearCompressibleMixtureLiquid{300, 101325, 10, 100000, 1e-3, 1e-9, 0, .01, 0}; },
        R::EnergyConvention::SensibleEnergy);
    M::InitialMixture seed;
    seed.populations = {{"micro", 0., 0., 1.}};
    if (conditional_birth)
    {
        seed.dissolved_one_concentration = threshold;
        seed.populations.front() = {"micro", tail_count_density, 1.5 * cut_mass / gas_molar_mass, 1.};
    }
    auto options = M::field_options(mixture, seed);
    options.reference_pressure = 101325.;
    options.rise_velocity_mode = SimpleFluid::BubbleRiseVelocityMode::ZeroSlip;
    options.free_surface_patches = {"zmax"};
    options.population_substep_relative_tolerance = native_beta1 ? .02 : .01;
    auto model = std::make_shared<R::BoussinesqEqmomOptions>();
    std::vector<R::EqmomMassFraction> fractions;
    for (const auto& species : mixture.catalog->species())
        fractions.push_back({species.id, species.id == M::gas_one ? 1. : 0.});
    auto segments =
        native_beta1 ? B::segments()
                     : std::vector<R::EqmomSegmentSpec>{{0., cut_mass, R::EqmomKernelKind::Beta, 2, 3, 0,
                                                            R::EqmomCoordinateKind::CubeRootPhysicalMass},
                           {cut_mass, std::numeric_limits<double>::infinity(), R::EqmomKernelKind::ShiftedGamma, 1, 2}};
    const auto lower =
        native_beta1 ? R::EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum : R::EqmomLowerBoundaryPolicy::OpenZero;
    const auto versions =
        native_beta1 ? B::versions : R::EqmomClosureVersions{.inversion = R::EqmomInversionVersion::StrictCentered};
    model->schema = std::make_shared<const R::EqmomPopulationSchema>(mixture.catalog, mixture.catalog->fingerprint(),
        "micro", Flow::PhaseRoleDescriptor{Flow::PhaseRole::DispersedGas, "micro"},
        native_beta1 ? B::reference_mass : cut_mass, std::move(fractions), std::move(segments), lower,
        R::EqmomUpperBoundaryPolicy::Unbounded, versions);
    if (native_beta1)
        model->beta_reduction = R::EqmomBetaReductionPolicy::qualification();
    model->slip_speed = [](double, double, double) { return 0.; };
    enum class Fault
    {
        None,
        Source,
        Publication
    };
    const int owner_rank = Tpetra::getDefaultComm()->getRank();
    std::array<double, 3> beta_mass{};
    if (native_beta1)
    {
        const auto& schema = *model->schema;
        const auto unit_stock = B::moments(schema, 1.);
        for (std::size_t r = 0; r < beta_mass.size(); ++r)
            beta_mass[r] = B::mass(schema, r, unit_stock.segment(schema, r));
    }
    const auto events = [schema = model->schema, owner_rank, native_beta1, beta_mass, conditional_birth](
                            const R::ReactionContext& context, double duration, std::size_t owned, Fault fault)
    {
        if (owner_rank != 0)
            return R::EqmomEventBatch{};
        if (duration < .009)
        {
            if (owned == 0)
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            if (fault == Fault::Source || (fault == Fault::Publication && owned > 0))
                throw std::runtime_error("prepared cell " + std::to_string(owned));
        }
        R::EqmomEventBatch result;
        const R::EqmomTransferCounterpart donor =
            fault == Fault::Publication && owned == 0
                ? R::EqmomTransferCounterpart{R::EqmomReservoirExchange{"synthetic donor"}}
                : R::EqmomTransferCounterpart{R::EqmomPhaseExchange::Dissolved};
        const double rate = (250000. + 100 * owned) * context.environment.bulkVolume;
        if (native_beta1)
        {
            for (const double kg : beta_mass)
                result.birth_kernels.push_back(R::make_eqmom_beta_birth_for_mean_mass(
                    *schema, rate, kg, {R::EqmomBetaBirthWidthBasis::AbsoluteLocal, 1. / 3.}, donor));
            result.birth_kernels.push_back({3, {rate, .5, 0., 0.}, donor});
        }
        else
            result.birth_kernels.push_back(R::make_eqmom_beta_birth_for_mean_mass(
                *schema, rate, target, {R::EqmomBetaBirthWidthBasis::FractionOfNearestEndpointDistance, .01}, donor));
        if (conditional_birth && fault != Fault::Publication)
        {
            result.birth_equilibrium_mol_per_m3 = double{threshold};
            result.lower_outlet = R::EqmomPhaseExchange::Dissolved;
            result.film = R::EqmomImplicitFilm{M::gas_one, context.environment.liquidVolume,
                [](const R::EqmomSecondaryPoint& point, std::uint32_t)
                { return R::EqmomFilmValues{point.segment_index == 1 ? film_coefficient : 0., 1., threshold + 1.}; }};
        }
        return result;
    };
    Fault fault = Fault::None;
    std::optional<std::size_t> failed;
    std::size_t preparations = 0;
    model->events = [events, &fault](const R::ReactionContext& context, double dt, double, double)
    { return events(context, dt, *context.environment.location->ownedCell, fault); };

    const auto prepare = [events, &fault, &preparations](const R::ReactionContext& context) -> E::EqmomEvents
    {
        ++preparations;
        return [events, owned = *context.environment.location->ownedCell, fail = fault](const R::ReactionContext& stage,
                   double dt, double, double) { return events(stage, dt, owned, fail); };
    };
    auto independent_model = *model;
    auto independent_options = options;
    E::bind_prepared_eqmom_callbacks(independent_options, independent_model, prepare, {});
    E::bind_prepared_eqmom_callbacks(options, *model, prepare, [&](std::size_t owned) { failed = owned; });
    options.eqmom = model;

    const auto* previous = std::getenv("SIMPLEFLUID_EQMOM_NODE_MODE");
    const std::optional<std::string> mode = previous ? std::optional<std::string>{previous} : std::nullopt;
    const auto cells = conditional_birth ? 2u : 8u;
    setenv("SIMPLEFLUID_EQMOM_NODE_MODE", "off", 1);
    auto serial = TypedSpeciesSurface::make_with_settings(options, 60, cells, true);
    double active_tail_count = 0.;
    if (conditional_birth && owner_rank == 0)
        for (std::size_t c = 0; c < serial.mesh->num_owned_cells(); ++c)
            active_tail_count +=
                tail_count_density * serial.mesh->cell_volume(static_cast<Pack::local_ordinal_type>(c));
    serial.coupling->step();
    EXPECT_EQ(preparations, 0u);
    setenv("SIMPLEFLUID_EQMOM_NODE_MODE", "threads", 1);
    auto candidate = TypedSpeciesSurface::make_with_settings(options, 60, cells, true);
    auto& gas = *candidate.coupling->find_reacting_gas_model();
    const M::SavedReactingState<TypedSpeciesSurface::Model> accepted(gas);
    const std::vector<R::EqmomCompactShapeState> accepted_shapes(gas.eqmom_shapes().begin(), gas.eqmom_shapes().end());
    const auto accepted_geometry = capture_geometry(*candidate.mesh);
    const auto accepted_primary = capture_primary(*candidate.solver);
    const auto accepted_history = candidate.coupling->free_surface_history().size();
    for (const auto injection : {Fault::Source, Fault::Publication})
    {
        fault = injection;
        failed.reset();
        try
        {
            candidate.coupling->step();
            ADD_FAILURE() << "Manufactured source failure was accepted.";
        }
        catch (const std::invalid_argument& error)
        {
            EXPECT_EQ(owner_rank, 0);
            EXPECT_EQ(injection, Fault::Publication);
            EXPECT_STREQ(error.what(), "Boussinesq EQMOM source transfers require a dissolved counterpart.");
        }
        catch (const std::runtime_error& error)
        {
            if (owner_rank == 0)
            {
                EXPECT_EQ(injection, Fault::Source);
                EXPECT_STREQ(error.what(), "prepared cell 0");
            }
            else
                EXPECT_STREQ(error.what(), "Reacting joint species and population preview failed on another rank.");
        }
        accepted.expect_restored(gas);
        EXPECT_EQ(candidate.solver->time(), 0.);
        EXPECT_EQ(candidate.coupling->free_surface_history().size(), accepted_history);
        const auto geometry = capture_geometry(*candidate.mesh);
        EXPECT_GT(geometry.epoch, accepted_geometry.epoch);
        EXPECT_EQ(geometry.cell_volumes, accepted_geometry.cell_volumes);
        EXPECT_EQ(geometry.cell_centroids, accepted_geometry.cell_centroids);
        EXPECT_EQ(geometry.face_centroids, accepted_geometry.face_centroids);
        const auto primary = capture_primary(*candidate.solver);
        EXPECT_EQ(primary.temperature, accepted_primary.temperature);
        EXPECT_EQ(primary.pressure, accepted_primary.pressure);
        EXPECT_EQ(primary.velocity, accepted_primary.velocity);
        ASSERT_EQ(gas.eqmom_shapes().size(), accepted_shapes.size());
        for (std::size_t c = 0; c < accepted_shapes.size(); ++c)
        {
            EXPECT_EQ(gas.eqmom_shapes()[c].omitted_count_segment, accepted_shapes[c].omitted_count_segment);
            EXPECT_EQ(
                gas.eqmom_shapes()[c].omitted_mass_moment_segment, accepted_shapes[c].omitted_mass_moment_segment);
            EXPECT_EQ(gas.eqmom_shapes()[c].extra_scalars, accepted_shapes[c].extra_scalars);
        }
        if (owner_rank == 0 && candidate.mesh->num_owned_cells())
            EXPECT_EQ(failed, 0);
        else
            EXPECT_FALSE(failed.has_value());
    }
    fault = Fault::None;
    candidate.coupling->step();
    if (candidate.mesh->num_owned_cells())
        EXPECT_GT(preparations, 0u);
    const auto& reference = *serial.coupling->find_reacting_gas_model();
    EXPECT_EQ(gas.species_step_events(), reference.species_step_events());
    EXPECT_EQ(gas.species_subset_source_changes(), reference.species_subset_source_changes());
    if (conditional_birth)
    {
        const auto& comm = *candidate.mesh->owned_cell_map()->getComm();
        const int empty = candidate.mesh->num_owned_cells() == 0;
        int empty_owners = 0;
        double count = 0.;
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &empty, &empty_owners);
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &active_tail_count, &count);
        EXPECT_EQ(empty_owners, std::max(0, comm.getSize() - static_cast<int>(cells)));
        const auto& ledger = gas.species_step_events();
        const auto dissolved = std::ranges::find_if(ledger,
            [](const auto& event) { return event.species == M::gas_one && event.phase == R::SpeciesPhase::Dissolved; });
        ASSERT_NE(dissolved, ledger.end());
        // Only the original tail bubbles exchange through film. At equilibrium they return
        // coefficient * dt moles each, and a fractional Beta birth consumes that return.
        const double transferred = count * film_coefficient * dt;
        ASSERT_GT(transferred, 0.);
        EXPECT_NEAR(dissolved->interphase_inflow, transferred, 1e-6 * transferred);
        EXPECT_NEAR(dissolved->interphase_outflow, transferred, 1e-3 * transferred);
    }
    ASSERT_EQ(gas.eqmom_shapes().size(), reference.eqmom_shapes().size());
    for (std::size_t owned = 0; owned < gas.eqmom_shapes().size(); ++owned)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(owned);
        EXPECT_EQ(
            gas.population_number_field("micro").value(cell), reference.population_number_field("micro").value(cell));
        EXPECT_EQ(gas.cell_species_state(cell).amounts, reference.cell_species_state(cell).amounts);
        EXPECT_EQ(gas.eqmom_shapes()[owned].extra_scalars, reference.eqmom_shapes()[owned].extra_scalars);
        EXPECT_EQ(gas.population_ledgers()[owned].substeps, reference.population_ledgers()[owned].substeps);
        EXPECT_EQ(gas.thermal_source().value(cell), reference.thermal_source().value(cell));
        if (native_beta1 && owner_rank == 0)
        {
            const auto& schema = *model->schema;
            const double number = gas.population_number_field("micro").value(cell) * candidate.mesh->cell_volume(cell);
            const auto stock = gas.cell_species_state(cell);
            const auto actual = eqmom_unpack_moments(
                schema, number, stock.dispersedPopulations.front().amounts, gas.eqmom_shapes()[owned]);
            auto expected = B::moments(schema, number / 4.);
            auto tail = expected.segment(schema, 3);
            for (std::size_t k = 0; k < tail.size(); ++k)
                tail[k] = std::ldexp(number / 4., -static_cast<int>(k));
            ASSERT_GT(number, 0.);
            for (std::size_t k = 0; k < expected.moments.size(); ++k)
                EXPECT_NEAR(actual.moments[k], expected.moments[k], 2e-9 * expected.moments[k]);
        }
    }

    const auto expect_ordinary = [&](const SimpleFluid::ReactingGasOptions& settings)
    {
        const auto before = preparations;
        auto trial = TypedSpeciesSurface::make_with_settings(settings, 60, cells, true);
        trial.coupling->step();
        EXPECT_EQ(preparations, before);
        EXPECT_EQ(trial.coupling->find_reacting_gas_model()->species_step_events(), reference.species_step_events());
    };
    auto decorated = options;
    auto decorated_model = std::make_shared<R::BoussinesqEqmomOptions>(*model);
    decorated_model->events = [callback = model->events](const R::ReactionContext& context, double dt, double density,
                                  double viscosity) { return callback(context, dt, density, viscosity); };
    decorated.eqmom = decorated_model;
    expect_ordinary(decorated);

    auto replaced_chemistry = options;
    replaced_chemistry.species_source = std::move(independent_options.species_source);
    expect_ordinary(replaced_chemistry);

    if (mode)
        setenv("SIMPLEFLUID_EQMOM_NODE_MODE", mode->c_str(), 1);
    else
        unsetenv("SIMPLEFLUID_EQMOM_NODE_MODE");
}

TEST(ReactingSpeciesModelTest, PreparedPreviewPreservesPublicationOrderAndRollback)
{
    check_prepared_eqmom_publication(false);
    check_prepared_eqmom_publication(false, true);
}

TEST(BoussinesqSpeciesPlanarALETest, NativeBeta1PreparedAndOrdinaryPublicationAgreeAfterRollback)
{
    check_prepared_eqmom_publication(true);
}

TEST(BoussinesqSpeciesPlanarALETest, EqmomTrialReductionKeepsResolvedBetaAcrossCorrectorReplay)
{
    namespace M = SimpleFluid::Testing::ReactingMixture;
    namespace R = SimpleFluid::Reacting;
    using Status = R::EqmomInversionStatus;
    constexpr double dt = .01, cut_mass = 1e-11, volumetric_rate = 2.5e5;
    constexpr double width = .001, fraction = 0x1p-10, separation = 0x1p-6;
    constexpr std::array weights{fraction, 1 - fraction};
    constexpr std::array means{.6 - (1 - fraction) * separation, .6 + fraction * separation};
    std::array<double, 2> component_masses{};
    double mean_mass = 0.;
    for (std::size_t i = 0; i < weights.size(); ++i)
    {
        component_masses[i] =
            cut_mass * means[i] * (means[i] + width) * (means[i] + 2 * width) / ((1 + width) * (1 + 2 * width));
        mean_mass += weights[i] * component_masses[i];
    }

    std::vector<R::EqmomCompactShapeState> default_shapes;
    for (const bool reduce : {false, true})
    {
        SCOPED_TRACE(reduce);
        M::Mixture mixture(false, false, R::EnergyConvention::SensibleEnergy, 0);
        mixture.liquid = R::make_linear_compressible_mixture_liquid(
            mixture.catalog, M::bounds, [](std::span<const double>)
            { return R::LinearCompressibleMixtureLiquid{300, 101325, 10, 100000, 1e-3, 1e-9, 0, .01, 0}; },
            R::EnergyConvention::SensibleEnergy);
        M::InitialMixture seed;
        seed.populations = {{"micro", 0., 0., 1.}};
        auto settings = M::field_options(mixture, seed);
        settings.reference_pressure = 101325.;
        settings.rise_velocity_mode = SimpleFluid::BubbleRiseVelocityMode::ZeroSlip;
        settings.free_surface_patches = {"zmax"};
        auto eqmom = std::make_shared<R::BoussinesqEqmomOptions>();
        EXPECT_FALSE(eqmom->beta_reduction.has_value());
        if (reduce)
            eqmom->beta_reduction = R::EqmomBetaReductionPolicy::qualification();
        using Flow = R::LowMachMixtureSolver;
        std::vector<R::EqmomMassFraction> fractions;
        for (const auto& species : mixture.catalog->species())
            fractions.push_back({species.id, species.id == M::gas_one ? 1. : 0.});
        eqmom->schema =
            std::make_shared<const R::EqmomPopulationSchema>(mixture.catalog, mixture.catalog->fingerprint(), "micro",
                Flow::PhaseRoleDescriptor{Flow::PhaseRole::DispersedGas, "micro"}, cut_mass, std::move(fractions),
                std::vector<R::EqmomSegmentSpec>{
                    {0., cut_mass, R::EqmomKernelKind::Beta, 2, 4, 0, R::EqmomCoordinateKind::CubeRootPhysicalMass},
                    {cut_mass, std::numeric_limits<double>::infinity(), R::EqmomKernelKind::ShiftedGamma, 1, 2}},
                R::EqmomLowerBoundaryPolicy::OpenZero, R::EqmomUpperBoundaryPolicy::Unbounded,
                R::EqmomClosureVersions{.inversion = R::EqmomInversionVersion::StrictCentered});
        eqmom->events = [&](const R::ReactionContext& context, double, double, double)
        {
            R::EqmomEventBatch batch;
            const double rate = volumetric_rate * context.environment.bulkVolume;
            for (std::size_t i = 0; i < weights.size(); ++i)
                batch.birth_kernels.push_back(
                    R::make_eqmom_beta_birth_for_mean_mass(*eqmom->schema, rate * weights[i], component_masses[i],
                        {R::EqmomBetaBirthWidthBasis::AbsoluteLocal, width}, R::EqmomPhaseExchange::Dissolved));
            return batch;
        };
        eqmom->slip_speed = [](double, double, double) { return 0.; };
        settings.eqmom = eqmom;

        auto configured = TypedSpeciesSurface::make_with_settings(settings, 60);
        auto& coupling = *configured.coupling;
        auto& gas = *coupling.find_reacting_gas_model();
        const auto& comm = *configured.mesh->owned_cell_map()->getComm();
        const auto& schema = *eqmom->schema;
        const auto gas_species = schema.catalog().index(M::gas_one);
        const auto molar_mass = schema.mixture_molar_mass_kg_per_mol();
        auto checkpoint = coupling.create_coupling_checkpoint();
        const M::SavedReactingState<TypedSpeciesSurface::Model> before(gas);
        const std::vector initial_shapes(gas.eqmom_shapes().begin(), gas.eqmom_shapes().end());
        const auto expect_shapes = [&](const std::vector<R::EqmomCompactShapeState>& expected)
        {
            ASSERT_EQ(gas.eqmom_shapes().size(), expected.size());
            for (std::size_t c = 0; c < expected.size(); ++c)
            {
                const auto& actual = gas.eqmom_shapes()[c];
                EXPECT_EQ(actual.extra_scalars, expected[c].extra_scalars);
                EXPECT_EQ(actual.omitted_count_segment, expected[c].omitted_count_segment);
                EXPECT_EQ(actual.omitted_mass_moment_segment, expected[c].omitted_mass_moment_segment);
            }
        };
        int checked = 0;
        coupling.set_ale_convergence_observer(
            [&](const auto&)
            {
                if (++checked == 2 && comm.getRank() == 0)
                    throw std::runtime_error("manufactured rejection after EQMOM corrector replay");
            });
        EXPECT_THROW(coupling.step(), std::runtime_error);
        EXPECT_EQ(checked, 2);
        EXPECT_DOUBLE_EQ(configured.solver->time(), 0.);
        before.expect_restored(gas);
        expect_shapes(initial_shapes);

        checked = 0;
        coupling.set_ale_convergence_observer([&](const auto&) { ++checked; });
        ASSERT_NO_THROW(coupling.step());
        EXPECT_GE(checked, 2);
        EXPECT_DOUBLE_EQ(configured.solver->time(), dt);
        std::vector<double> accepted_counts;
        std::vector<R::CellSpeciesState> accepted_species;
        for (std::size_t c = 0; c < configured.mesh->num_owned_cells(); ++c)
        {
            const auto cell = static_cast<Pack::local_ordinal_type>(c);
            const double count = gas.population_number_field("micro").value(cell) * configured.mesh->cell_volume(cell);
            const double expected_count = dt * volumetric_rate * configured.mesh->cell_volume(cell);
            const double expected_mass = expected_count * mean_mass;
            const auto state = gas.cell_species_state(cell);
            const auto& moles = state.dispersedPopulations.front().amounts;
            EXPECT_NEAR(count, expected_count, 2e-10 * expected_count);
            EXPECT_NEAR(moles[gas_species] * molar_mass, expected_mass, 2e-10 * expected_mass);
            const auto moments = R::eqmom_unpack_moments(schema, count, moles, gas.eqmom_shapes()[c]);
            const auto inversion = R::invert_eqmom_moments(schema, moments);
            EXPECT_EQ(inversion.segments[0].status, Status::TwoKernels);
            EXPECT_EQ(gas.population_ledgers()[c].eqmom_reduced_substeps, 0u);
            const auto eligible = R::propose_eqmom_mass_preserving_beta1(
                schema, count, moles, moments, 0, R::EqmomBetaReductionPolicy::qualification());
            EXPECT_TRUE(eligible.candidate.has_value());
            EXPECT_NEAR(cut_mass * moments.segment(schema, 0)[3], expected_mass, 2e-10 * expected_mass);
            accepted_counts.push_back(count);
            accepted_species.push_back(state);
        }
        const std::vector accepted_shapes(gas.eqmom_shapes().begin(), gas.eqmom_shapes().end());
        if (reduce)
            expect_shapes(default_shapes);
        else
            default_shapes = accepted_shapes;
        coupling.restore_coupling_checkpoint(checkpoint);
        before.expect_restored(gas);
        expect_shapes(initial_shapes);
        ASSERT_NO_THROW(coupling.step());
        EXPECT_DOUBLE_EQ(configured.solver->time(), dt);
        for (std::size_t c = 0; c < accepted_counts.size(); ++c)
        {
            const auto cell = static_cast<Pack::local_ordinal_type>(c);
            EXPECT_DOUBLE_EQ(gas.population_number_field("micro").value(cell) * configured.mesh->cell_volume(cell),
                accepted_counts[c]);
            M::expect_same_species_state(gas.cell_species_state(cell), accepted_species[c]);
        }
        expect_shapes(accepted_shapes);
        coupling.accept_coupling_checkpoint(checkpoint);
    }
}

TEST(BoussinesqSpeciesPlanarALETest, EqmomRefinedSourceGridSurvivesCorrectorReplayAndFailedStep)
{
    namespace M = SimpleFluid::Testing::ReactingMixture;
    namespace R = SimpleFluid::Reacting;
    constexpr double dt = .01, cut_mass = 1e-11;
    M::Mixture mixture(false, false, R::EnergyConvention::SensibleEnergy, 0);
    mixture.liquid = R::make_linear_compressible_mixture_liquid(
        mixture.catalog, M::bounds, [](std::span<const double>)
        { return R::LinearCompressibleMixtureLiquid{300, 101325, 10, 100000, 1e-3, 1e-9, 0, .01, 0}; },
        R::EnergyConvention::SensibleEnergy);
    M::InitialMixture seed;
    seed.populations = {{"micro", 1e4, 1e-9, 1.}};
    auto settings = M::field_options(mixture, seed, 0., .4);
    settings.reference_pressure = 101325;
    settings.rise_velocity_mode = SimpleFluid::BubbleRiseVelocityMode::ZeroSlip;
    settings.free_surface_patches = {"zmax"};
    settings.population_substep_relative_tolerance = .01;
    auto eqmom = std::make_shared<R::BoussinesqEqmomOptions>();
    using Flow = R::LowMachMixtureSolver;
    std::vector<R::EqmomMassFraction> fractions;
    for (const auto& species : mixture.catalog->species())
        fractions.push_back({species.id, species.id == M::gas_one ? 1. : 0.});
    eqmom->schema = std::make_shared<const R::EqmomPopulationSchema>(mixture.catalog, mixture.catalog->fingerprint(),
        "micro", Flow::PhaseRoleDescriptor{Flow::PhaseRole::DispersedGas, "micro"}, cut_mass, std::move(fractions),
        std::vector<R::EqmomSegmentSpec>{
            {0., cut_mass, R::EqmomKernelKind::Beta, 2, 4, 0, R::EqmomCoordinateKind::CubeRootPhysicalMass},
            {cut_mass, std::numeric_limits<double>::infinity(), R::EqmomKernelKind::ShiftedGamma, 1, 4}});
    std::size_t coarse_disagreement_calls = 0;
    std::size_t full_interval_calls = 0;
    eqmom->events = [&](const R::ReactionContext&, double duration, double, double)
    {
        R::EqmomEventBatch batch;
        if (duration > .75 * dt)
        {
            ++full_interval_calls;
            // Manufacture a disagreement in the coarse accuracy probe. The
            // shorter physical stages have no disappearance and preserve stock.
            if (coarse_disagreement_calls > 0)
            {
                --coarse_disagreement_calls;
                batch.disappearance = R::EqmomDisappearanceLaw{[](double, std::uint32_t) { return 50.; }, {50., 50.}};
            }
        }
        return batch;
    };
    eqmom->slip_speed = [](double, double, double) { return 0.; };
    settings.eqmom = eqmom;

    auto configured = TypedSpeciesSurface::make_with_settings(settings, 60);
    auto& coupling = *configured.coupling;
    auto& gas = *coupling.find_reacting_gas_model();
    auto checkpoint = coupling.create_coupling_checkpoint();
    const M::SavedReactingState<TypedSpeciesSurface::Model> saved(gas);
    const auto receipt = gas.species_event_receipt();
    const auto history = coupling.free_surface_history().size();
    const auto level = top_elevation(*configured.mesh);
    const auto cells = configured.mesh->num_owned_cells();
    const auto rank = configured.mesh->owned_cell_map()->getComm()->getRank();
    for (const bool reject : {true, false})
    {
        SCOPED_TRACE(reject);
        coarse_disagreement_calls = 0;
        full_interval_calls = 0;
        std::vector<int> checked_correctors;
        coupling.set_ale_convergence_observer(
            [&](const auto& observation)
            {
                checked_correctors.push_back(observation.corrector);
                if (checked_correctors.size() == 1)
                {
                    EXPECT_EQ(observation.corrector, 1);
                    EXPECT_NE(observation.blocking_mask, 0u);
                    EXPECT_EQ(full_interval_calls, 2 * cells); // Event discovery and root accuracy probe.
                    full_interval_calls = 0;
                    coarse_disagreement_calls = rank == 0 ? 2 * cells : 0;
                }
                else if (checked_correctors.size() == 2)
                {
                    EXPECT_EQ(observation.corrector, 3);
                    // Corrector 2 discovers events and tests the original root.
                    // Rank zero has a retained pair of shorter intervals.
                    // Other ranks still discover and test the original root.
                    EXPECT_EQ(full_interval_calls, (rank == 0 ? 3 : 4) * cells);
                    EXPECT_EQ(coarse_disagreement_calls, 0u);
                    if (reject && rank == 0)
                        throw std::runtime_error("manufactured stable-grid observer failure");
                }
            });
        if (reject)
        {
            EXPECT_THROW(coupling.step(), std::runtime_error);
            saved.expect_restored(gas);
            EXPECT_EQ(gas.species_event_receipt(), receipt);
            EXPECT_DOUBLE_EQ(configured.solver->time(), 0.);
            EXPECT_DOUBLE_EQ(top_elevation(*configured.mesh), level);
            EXPECT_EQ(coupling.free_surface_history().size(), history);
            coupling.restore_coupling_checkpoint(checkpoint);
        }
        else
        {
            EXPECT_NO_THROW(coupling.step());
            EXPECT_EQ(gas.species_event_receipt().revision, receipt.revision + 1);
            EXPECT_DOUBLE_EQ(configured.solver->time(), dt);
            EXPECT_EQ(coupling.free_surface_history().size(), history + 1);
        }
        ASSERT_GE(checked_correctors.size(), 2u);
        coupling.set_ale_convergence_observer({});
    }
    coupling.accept_coupling_checkpoint(checkpoint);
}

TEST(BoussinesqSpeciesPlanarALETest, RetainedReplayRetriesCollectivelyAndCertifiesLateSplit)
{
    namespace M = SimpleFluid::Testing::ReactingMixture;
    namespace R = SimpleFluid::Reacting;
    constexpr double dt = .01, cut_mass = 1e-11;
    M::Mixture mixture(false, false, R::EnergyConvention::SensibleEnergy, 0);
    mixture.liquid = R::make_linear_compressible_mixture_liquid(
        mixture.catalog, M::bounds, [](std::span<const double>)
        { return R::LinearCompressibleMixtureLiquid{300, 101325, 10, 100000, 1e-3, 1e-9, 0, .01, 0}; },
        R::EnergyConvention::SensibleEnergy);
    M::InitialMixture seed;
    seed.populations = {{"micro", 1e4, 1e-9, 1.}};
    auto settings = M::field_options(mixture, seed, 0., .4);
    settings.reference_pressure = 101325;
    settings.rise_velocity_mode = SimpleFluid::BubbleRiseVelocityMode::ZeroSlip;
    settings.free_surface_patches = {"zmax"};
    settings.population_substep_relative_tolerance = .01;
    auto eqmom = std::make_shared<R::BoussinesqEqmomOptions>();
    using Flow = R::LowMachMixtureSolver;
    std::vector<R::EqmomMassFraction> fractions;
    for (const auto& species : mixture.catalog->species())
        fractions.push_back({species.id, species.id == M::gas_one ? 1. : 0.});
    eqmom->schema = std::make_shared<const R::EqmomPopulationSchema>(mixture.catalog, mixture.catalog->fingerprint(),
        "micro", Flow::PhaseRoleDescriptor{Flow::PhaseRole::DispersedGas, "micro"}, cut_mass, std::move(fractions),
        std::vector<R::EqmomSegmentSpec>{
            {0., cut_mass, R::EqmomKernelKind::Beta, 2, 4, 0, R::EqmomCoordinateKind::CubeRootPhysicalMass},
            {cut_mass, std::numeric_limits<double>::infinity(), R::EqmomKernelKind::ShiftedGamma, 1, 4}});

    using R::eqmom_node_test::ScopedSetting;
    const ScopedSetting enable("SIMPLEFLUID_ALE_PROVISIONAL_REPLAY", "1");
    const ScopedSetting trace("SIMPLEFLUID_ALE_SCHEDULE_DIFF_TRACE", "1");
    const auto rank = Tpetra::getDefaultComm()->getRank();
    std::optional<PrimarySnapshot> accepted;
    for (const char* execution : {"off", "sleep", "threads"})
        for (int failure : {0, 1, 2})
        {
            SCOPED_TRACE(execution);
            SCOPED_TRACE(failure);
            const ScopedSetting mode(R::eqmom_node_test::mode, execution);
            const bool retry = failure != 0;
            int last = 0;
            std::atomic<bool> injected = false;
            std::atomic<std::size_t> whole_leaves = 0;
            const auto events = [&](const R::ReactionContext&, double duration, double, double)
            {
                // Discovery splits the root. On the first stable pass add a
                // small physical transfer to force a gas residual above 1e-6.
                if (last == 2 && retry && rank == 0 && duration < .4 * dt && (!injected.exchange(true) || failure == 2))
                {
                    injected = true;
                    throw std::runtime_error("one-rank provisional probe failure");
                }
                const bool leaf = duration > .4 * dt && duration < .6 * dt;
                if (leaf)
                    ++whole_leaves;
                const double rate = (!last && duration > .75 * dt) || (last == 3 && leaf) ? 50. : last ? .01 : 0.;
                R::EqmomEventBatch batch;
                if (rate)
                    batch.disappearance =
                        R::EqmomDisappearanceLaw{[rate](double, std::uint32_t) { return rate; }, {rate, rate}};
                return batch;
            };
            eqmom->slip_speed = [](double, double, double) { return 0.; };
            auto options = settings;
            auto model = std::make_shared<R::BoussinesqEqmomOptions>(*eqmom);
            model->events = events;
            if (std::string_view(execution) != "off")
                R::eqmom_source_detail::bind_prepared_eqmom_callbacks(
                    options, *model, [&](const R::ReactionContext&) { return events; }, {});
            options.eqmom = model;

            auto configured = TypedSpeciesSurface::make_with_settings(options, 60);
            auto& coupling = *configured.coupling;
            auto& gas = *coupling.find_reacting_gas_model();

            std::vector<int> checks;
            std::vector<std::size_t> masks;
            coupling.set_ale_convergence_observer(
                [&](const auto& row)
                {
                    if (row.corrector == 2)
                        EXPECT_TRUE(row.blocking_mask & 0x40);
                    if (row.corrector == 3)
                        EXPECT_EQ(whole_leaves.load(), retry ? 2 * configured.mesh->num_owned_cells() : 0u);
                    whole_leaves = 0;
                    last = row.corrector;
                    checks.push_back(last);
                    masks.push_back(row.blocking_mask);
                });
            const auto revision = gas.species_event_receipt().revision;
            if (failure == 2)
            {
                const auto snapshot = capture_primary(*configured.solver);
                const M::SavedReactingState<TypedSpeciesSurface::Model> saved(gas);
                EXPECT_THROW(coupling.step(), std::exception);
                EXPECT_EQ(gas.species_event_receipt().revision, revision);
                saved.expect_restored(gas);
                expect_primary_restored(*configured.solver, snapshot);
                EXPECT_EQ(configured.solver->time(), 0.);
                continue;
            }
            ASSERT_NO_THROW(coupling.step());
            if (!accepted)
                accepted = capture_primary(*configured.solver);
            else
                expect_primary_restored(*configured.solver, *accepted);
            EXPECT_EQ(injected.load(), retry && rank == 0);
            EXPECT_EQ(gas.species_event_receipt().revision, revision + 1);
            EXPECT_DOUBLE_EQ(configured.solver->time(), dt);
            // C3 passes the physical gates but cannot publish. C4
            // refines and becomes the certified reference for C5.
            ASSERT_EQ(checks, (std::vector<int>{1, 2, 3, 5}));
            EXPECT_EQ(masks[2], 0u);
            EXPECT_EQ(masks[3], 0u);
        }
}

void check_eqmom_overlap_heated_cap_escape(SimpleFluid::Reacting::EqmomInversionVersion inversion)
{
    namespace M = SimpleFluid::Testing::ReactingMixture;
    namespace R = SimpleFluid::Reacting;
    namespace E = R::eqmom_source_detail;
    using Phase = R::SpeciesPhase;
    using Flow = R::LowMachMixtureSolver;
    using LO = Pack::local_ordinal_type;
    constexpr double cut = 1e-11, molar_mass = .002, number_density = 32000.;
    // The high state has a resolved native Gamma cubic moment after packing.
    constexpr double small_root = .875, large_root = 1.5;
    constexpr double small_mass = cut * small_root * small_root * small_root;
    constexpr double large_mass = cut * large_root * large_root * large_root;
    constexpr double relative = 2e-9;

    M::Mixture mixture(false, false, R::EnergyConvention::SensibleEnergy, 0);
    mixture.liquid = R::make_linear_compressible_mixture_liquid(
        mixture.catalog, M::bounds, [](std::span<const double>)
        { return R::LinearCompressibleMixtureLiquid{300, 101325, 10, 100000, 1e-3, 1e-9, 0, .01, 0}; },
        R::EnergyConvention::SensibleEnergy);
    M::InitialMixture initial;
    initial.dissolved_one_concentration = 8.;
    initial.populations = {{"micro", number_density, small_mass / molar_mass, 1.}};
    auto options = M::field_options(mixture, initial, 0., 40.);
    options.reference_pressure = 101325.;
    options.rise_velocity_mode = SimpleFluid::BubbleRiseVelocityMode::ZeroSlip;
    options.free_surface_patches = {"zmax"};
    const auto model = std::make_shared<R::BoussinesqEqmomOptions>();
    std::vector<R::EqmomMassFraction> fractions;
    for (const auto& species : mixture.catalog->species())
        fractions.push_back({species.id, species.id == M::gas_one ? 1. : 0.});
    constexpr auto cubic = R::EqmomCoordinateKind::CubeRootPhysicalMass;
    model->schema = std::make_shared<const R::EqmomPopulationSchema>(mixture.catalog, mixture.catalog->fingerprint(),
        "micro", Flow::PhaseRoleDescriptor{Flow::PhaseRole::DispersedGas, "micro"}, cut, std::move(fractions),
        R::make_eqmom_overlapping_segments({0., cut, R::EqmomKernelKind::Beta, 2, 4, 0, cubic},
            {cut, std::numeric_limits<double>::infinity(), R::EqmomKernelKind::ShiftedGamma, 2, 4, 1, cubic}, .75),
        R::EqmomLowerBoundaryPolicy::OpenZero, R::EqmomUpperBoundaryPolicy::Unbounded,
        R::EqmomClosureVersions{.inversion = inversion});
    const auto& schema = *model->schema;
    ASSERT_TRUE(schema.has_overlap());
    const auto& catalog = schema.catalog();
    const auto species_count = catalog.species().size();
    const auto transferred_species = catalog.index(M::gas_one);

    bool shrink = false;
    const auto make_events = [=](bool shrinking) -> E::EqmomEvents
    {
        return [=](const R::ReactionContext& context, double dt, double, double)
        {
            const double before = shrinking ? large_mass : small_mass;
            const double after = shrinking ? small_mass : large_mass;
            const double change = (after - before) / molar_mass;
            const double stock = context.state.amount(context.catalog, M::gas_one, Phase::Dissolved);
            const double native = context.state.amount(context.catalog, M::gas_one, Phase::Dispersed, "micro");
            const double liquid = context.environment.liquidVolume;
            const double bubbles = native * molar_mass / before;
            constexpr double coefficient = .1, area = 2e-6;
            // For a monodisperse donor, the independent dissolved balance is
            // final stock = stock - bubbles * change. Choose equilibrium there.
            const double equilibrium = (stock - bubbles * change) / liquid - change / (dt * coefficient * area);
            R::EqmomEventBatch batch;
            batch.film = R::EqmomImplicitFilm{M::gas_one, liquid, [=](const R::EqmomSecondaryPoint&, std::uint32_t)
                { return R::EqmomFilmValues{coefficient, area, equilibrium}; }};
            return batch;
        };
    };
    model->events = [&](const R::ReactionContext& context, double dt, double density, double viscosity)
    { return make_events(shrink)(context, dt, density, viscosity); };
    model->slip_speed = [&](double, double, double) { return shrink ? .04 : 0.; };
    std::size_t preparations = 0;
    E::bind_prepared_eqmom_callbacks(options, *model,
        [&](const R::ReactionContext&)
        {
            ++preparations;
            return make_events(shrink);
        },
        {});
    options.eqmom = model;

    struct RestoreNodeMode
    {
        std::optional<std::string> previous;
        ~RestoreNodeMode()
        {
            if (previous)
                setenv("SIMPLEFLUID_EQMOM_NODE_MODE", previous->c_str(), 1);
            else
                unsetenv("SIMPLEFLUID_EQMOM_NODE_MODE");
        }
    };
    const auto* saved_mode = std::getenv("SIMPLEFLUID_EQMOM_NODE_MODE");
    const RestoreNodeMode restore_mode{saved_mode ? std::optional<std::string>{saved_mode} : std::nullopt};
    const auto& comm = *Tpetra::getDefaultComm();
    const auto rank = comm.getRank();
    const auto cells = comm.getSize() == 4 ? 2u : 4u;
    if (const char* ranks = std::getenv("SIMPLEFLUID_BOUSS_EQMOM_RANKS"))
        ASSERT_EQ(comm.getSize(), std::stoi(ranks));

    struct Totals
    {
        std::vector<double> species;
        double bubbles, escaped_bubbles, escaped_moles;
    };
    const auto check_state = [&](const ConfiguredCase& fixture, double root, std::array<double, 2> label)
    {
        const auto& gas = *fixture.coupling->find_reacting_gas_model();
        std::vector<double> local(species_count), global(species_count);
        double local_count = 0., count = 0.;
        const std::array coordinate{root, root - .75};
        for (std::size_t c = 0; c < fixture.mesh->num_owned_cells(); ++c)
        {
            const auto cell = static_cast<LO>(c);
            const double number = gas.population_number_field("micro").value(cell) * fixture.mesh->cell_volume(cell);
            local_count += number;
            const auto stock = gas.cell_species_state(cell);
            for (std::size_t s = 0; s < species_count; ++s)
            {
                const auto id = catalog.species()[s].id;
                local[s] += stock.amount(catalog, id, Phase::Liquid) + stock.amount(catalog, id, Phase::Dissolved) +
                            stock.amount(catalog, id, Phase::Resolved) +
                            stock.amount(catalog, id, Phase::Dispersed, "micro");
            }
            const auto& moles = stock.dispersedPopulations.front().amounts;
            const auto expanded = R::eqmom_unpack_moments(schema, number, moles, gas.eqmom_shapes()[c]);
            for (std::size_t segment = 0; segment < label.size(); ++segment)
            {
                const auto block = expanded.segment(schema, segment);
                if (inversion == R::EqmomInversionVersion::StrictCentered)
                    EXPECT_EQ(R::invert_eqmom_segment(schema, segment, block).status,
                        label[segment] == 0. ? R::EqmomInversionStatus::Empty : R::EqmomInversionStatus::Dirac);
                double expected = number * label[segment];
                for (const double moment : block)
                {
                    if (expected == 0.)
                        EXPECT_EQ(moment, 0.);
                    else
                        EXPECT_NEAR(moment, expected, relative * expected);
                    expected *= coordinate[segment];
                }
            }
        }
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, static_cast<int>(species_count), local.data(), global.data());
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &local_count, &count);
        double escaped_bubbles = 0., escaped_moles = 0.;
        EXPECT_EQ(gas.population_escape_receipt().event, gas.species_event_receipt());
        for (const auto& event : gas.population_escape_receipt().events)
        {
            EXPECT_EQ(event.population, "micro");
            escaped_bubbles += event.number;
        }
        for (const auto& event : gas.physical_escape_events())
        {
            EXPECT_EQ(event.species, M::gas_one);
            EXPECT_EQ(event.phase, Phase::Dispersed);
            EXPECT_EQ(event.population, "micro");
            EXPECT_NEAR(event.mass, molar_mass * event.moles, relative * event.mass);
            escaped_moles += event.moles;
        }
        return Totals{std::move(global), count, escaped_bubbles, escaped_moles};
    };
    const auto check_film =
        [&](const ConfiguredCase& fixture, const Totals& before, const Totals& after, bool shrinking)
    {
        const auto& gas = *fixture.coupling->find_reacting_gas_model();
        const double change = after.bubbles * (large_mass - small_mass) / molar_mass;
        for (const auto phase : {Phase::Dissolved, Phase::Dispersed})
        {
            const auto& events = gas.species_step_events();
            const auto event = std::ranges::find_if(events,
                [&](const auto& e)
                {
                    return e.species == M::gas_one && e.phase == phase &&
                           e.population == (phase == Phase::Dispersed ? "micro" : "");
                });
            ASSERT_NE(event, events.end());
            const bool receives = (phase == Phase::Dissolved) == shrinking;
            EXPECT_NEAR(receives ? event->interphase_inflow : event->interphase_outflow, change, relative * change);
            EXPECT_EQ(receives ? event->interphase_outflow : event->interphase_inflow, 0.);
        }
        EXPECT_NEAR(after.bubbles + after.escaped_bubbles, before.bubbles, relative * before.bubbles);
        for (std::size_t s = 0; s < species_count; ++s)
        {
            const double escaped = s == transferred_species ? after.escaped_moles : 0.;
            EXPECT_NEAR(after.species[s] + escaped, before.species[s], relative * before.species[s]);
        }
    };
    const auto bits = [](double value) { return std::bit_cast<std::uint64_t>(value); };
    const auto expect_same_shape = [&](const auto& actual, const auto& expected)
    {
        EXPECT_EQ(actual.omitted_count_segment, expected.omitted_count_segment);
        EXPECT_EQ(actual.omitted_mass_moment_segment, expected.omitted_mass_moment_segment);
        ASSERT_EQ(actual.extra_scalars.size(), expected.extra_scalars.size());
        for (std::size_t k = 0; k < actual.extra_scalars.size(); ++k)
            EXPECT_EQ(bits(actual.extra_scalars[k]), bits(expected.extra_scalars[k])) << "compact order " << k;
    };
    const auto expect_exact = [&](const ConfiguredCase& fixture, const ConfiguredCase& reference)
    {
        const auto& actual = *fixture.coupling->find_reacting_gas_model();
        const auto& expected = *reference.coupling->find_reacting_gas_model();
        EXPECT_EQ(actual.species_step_events(), expected.species_step_events());
        EXPECT_EQ(actual.species_histories(), expected.species_histories());
        EXPECT_EQ(actual.physical_escape_events(), expected.physical_escape_events());
        EXPECT_EQ(actual.population_escape_receipt().events, expected.population_escape_receipt().events);
        EXPECT_EQ(fixture.coupling->free_surface_history().size(), reference.coupling->free_surface_history().size());
        EXPECT_EQ(fixture.coupling->free_surface_diagnostics().vented_gas_moles,
            reference.coupling->free_surface_diagnostics().vented_gas_moles);
        EXPECT_EQ(fixture.coupling->free_surface_diagnostics().headspace_gas_moles,
            reference.coupling->free_surface_diagnostics().headspace_gas_moles);
        EXPECT_EQ(bits(top_elevation(*fixture.mesh)), bits(top_elevation(*reference.mesh)));
        ASSERT_EQ(actual.eqmom_shapes().size(), expected.eqmom_shapes().size());
        for (std::size_t c = 0; c < actual.eqmom_shapes().size(); ++c)
        {
            const auto cell = static_cast<LO>(c);
            EXPECT_EQ(bits(fixture.mesh->cell_volume(cell)), bits(reference.mesh->cell_volume(cell)));
            EXPECT_EQ(
                bits(fixture.solver->temperature().value(cell)), bits(reference.solver->temperature().value(cell)));
            EXPECT_EQ(bits(actual.population_number_field("micro").value(cell)),
                bits(expected.population_number_field("micro").value(cell)));
            M::expect_same_species_state(actual.cell_species_state(cell), expected.cell_species_state(cell));
            expect_same_shape(actual.eqmom_shapes()[c], expected.eqmom_shapes()[c]);
            EXPECT_EQ(bits(actual.thermal_source().value(cell)), bits(expected.thermal_source().value(cell)));
            M::expect_same_ledger(actual.population_ledgers()[c], expected.population_ledgers()[c]);
        }
    };

    setenv("SIMPLEFLUID_EQMOM_NODE_MODE", "off", 1);
    auto serial = TypedSpeciesSurface::make_with_settings(options, 60, cells);
    const auto initial_level = top_elevation(*serial.mesh);
    const auto start = check_state(serial, small_root, {1., 0.});
    EXPECT_NEAR(start.bubbles, number_density, relative * number_density);
    ASSERT_NO_THROW(serial.coupling->step());
    EXPECT_EQ(preparations, 0u);
    const auto grown = check_state(serial, large_root, {0., 1.});
    check_film(serial, start, grown, false);
    EXPECT_EQ(grown.escaped_bubbles, 0.);
    EXPECT_EQ(grown.escaped_moles, 0.);
    const auto grown_surface = serial.coupling->free_surface_diagnostics();
    EXPECT_GT(top_elevation(*serial.mesh), initial_level);
    for (const double temperature : capture_primary(*serial.solver).temperature)
        EXPECT_GT(temperature, 300.);

    setenv("SIMPLEFLUID_EQMOM_NODE_MODE", "threads", 1);
    auto threaded = TypedSpeciesSurface::make_with_settings(options, 60, cells);
    const int empty = threaded.mesh->num_owned_cells() == 0;
    int empty_ranks = 0;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &empty, &empty_ranks);
    EXPECT_EQ(empty_ranks, std::max(0, comm.getSize() - static_cast<int>(cells)));
    ASSERT_NO_THROW(threaded.coupling->step());
    if (threaded.mesh->num_owned_cells())
        EXPECT_GT(preparations, 0u);
    expect_exact(threaded, serial);

    auto checkpoint = threaded.coupling->create_coupling_checkpoint();
    const auto& gas = *threaded.coupling->find_reacting_gas_model();
    const M::SavedReactingState<TypedSpeciesSurface::Model> saved(gas);
    const auto geometry = capture_geometry(*threaded.mesh);
    const auto primary = capture_primary(*threaded.solver);
    const auto number_receipt = gas.population_escape_receipt();
    const auto history = threaded.coupling->free_surface_history().size();
    const auto previous_time = threaded.solver->time();
    const auto previous_level = top_elevation(*threaded.mesh);
    const auto previous_mass = threaded.coupling->liquid_mass_inventory().totalMass();
    const auto previous_surface = threaded.coupling->free_surface_diagnostics();
    const std::vector shapes(gas.eqmom_shapes().begin(), gas.eqmom_shapes().end());
    const auto check_rollback = [&]
    {
        saved.expect_restored(gas);
        EXPECT_EQ(gas.population_escape_receipt(), number_receipt);
        EXPECT_EQ(threaded.coupling->free_surface_history().size(), history);
        const auto& restored = threaded.coupling->free_surface_diagnostics();
        EXPECT_EQ(restored.vented_gas_moles, previous_surface.vented_gas_moles);
        EXPECT_EQ(restored.headspace_gas_moles, previous_surface.headspace_gas_moles);
        EXPECT_EQ(restored.headspace.pressure, previous_surface.headspace.pressure);
        EXPECT_EQ(threaded.solver->time(), previous_time);
        EXPECT_EQ(top_elevation(*threaded.mesh), previous_level);
        EXPECT_EQ(threaded.coupling->liquid_mass_inventory().totalMass(), previous_mass);
        expect_geometry_restored(*threaded.mesh, geometry);
        expect_primary_restored(*threaded.solver, primary);
        ASSERT_EQ(gas.eqmom_shapes().size(), shapes.size());
        for (std::size_t c = 0; c < shapes.size(); ++c)
            expect_same_shape(gas.eqmom_shapes()[c], shapes[c]);
    };
    shrink = true;
    std::size_t observer_calls = 0;
    threaded.coupling->set_ale_convergence_observer(
        [&](const auto&)
        {
            ++observer_calls;
            if (rank == 0)
                throw std::runtime_error("manufactured overlap shrink corrector rejection");
        });
    EXPECT_THROW(threaded.coupling->step(), std::runtime_error);
    EXPECT_EQ(observer_calls, 1u);
    check_rollback();
    threaded.coupling->set_ale_convergence_observer({});

    setenv("SIMPLEFLUID_EQMOM_NODE_MODE", "off", 1);
    const auto serial_preparations = preparations;
    ASSERT_NO_THROW(serial.coupling->step());
    EXPECT_EQ(preparations, serial_preparations);
    // The final root is centered in [.75,1], so the two Hermite weights are both 1/2.
    const auto shrunk = check_state(serial, small_root, {.5, .5});
    check_film(serial, grown, shrunk, true);
    EXPECT_GT(shrunk.escaped_bubbles, 0.);
    EXPECT_GT(shrunk.escaped_moles, 0.);
    EXPECT_NEAR(
        shrunk.escaped_moles, shrunk.escaped_bubbles * large_mass / molar_mass, relative * shrunk.escaped_moles);
    const auto surface = serial.coupling->free_surface_diagnostics();
    const auto& vented = surface.vented_gas_moles;
    const auto first_vent = grown_surface.vented_gas_moles.find("gas_one");
    const double previously_vented = first_vent == grown_surface.vented_gas_moles.end() ? 0. : first_vent->second;
    ASSERT_TRUE(vented.contains("gas_one"));
    EXPECT_NEAR(vented.at("gas_one") - previously_vented, shrunk.escaped_moles, relative * shrunk.escaped_moles);
    EXPECT_EQ(surface.headspace_gas_moles, grown_surface.headspace_gas_moles);
    EXPECT_EQ(surface.headspace.pressure, grown_surface.headspace.pressure);
    EXPECT_NE(top_elevation(*serial.mesh), previous_level);

    setenv("SIMPLEFLUID_EQMOM_NODE_MODE", "threads", 1);
    ASSERT_NO_THROW(threaded.coupling->step());
    expect_exact(threaded, serial);
    const auto accepted = gas.species_event_receipt();
    EXPECT_EQ(accepted.revision, number_receipt.event.revision + 1);
    EXPECT_EQ(threaded.coupling->free_surface_history().size(), history + 1);
    threaded.coupling->restore_coupling_checkpoint(checkpoint);
    check_rollback();
    ASSERT_NO_THROW(threaded.coupling->step());
    expect_exact(threaded, serial);
    EXPECT_EQ(gas.species_event_receipt().revision, accepted.revision);
    EXPECT_EQ(gas.species_event_receipt().interval_end, accepted.interval_end);
    EXPECT_GT(gas.species_event_receipt().publication_nonce, accepted.publication_nonce);
    threaded.coupling->accept_coupling_checkpoint(checkpoint);
}

TEST(BoussinesqSpeciesPlanarALETest, EqmomOverlapHeatedCapEscapePreparedParityAndRollback)
{
    check_eqmom_overlap_heated_cap_escape(SimpleFluid::Reacting::EqmomInversionVersion::LegacyContinuation);
}

TEST(BoussinesqSpeciesPlanarALETest, EqmomOverlapHeatedCapEscapeStrictCenteredPreparedParityAndRollback)
{
    check_eqmom_overlap_heated_cap_escape(SimpleFluid::Reacting::EqmomInversionVersion::StrictCentered);
}

TEST(BoussinesqSpeciesPlanarALETest, EqmomCombinedFilmCollisionHeatingConservesAndReplays)
{
    namespace M = SimpleFluid::Testing::ReactingMixture;
    namespace R = SimpleFluid::Reacting;
    using Phase = R::SpeciesPhase;
    using LO = Pack::local_ordinal_type;
    using Flow = R::LowMachMixtureSolver;
    constexpr double dt = .01, pressure = 101325., sigma = .07, heat = 40.;
    constexpr double cut = 1e-11, small_mass = .75 * cut, molar_mass = .002, number_density = 32000.;
    constexpr double merger_rate = 8e-5, split_rate = 2., film_coefficient = .25, equilibrium = 4.;

    M::Mixture mixture(false, false, R::EnergyConvention::SensibleEnergy, 0);
    mixture.liquid = R::make_linear_compressible_mixture_liquid(
        mixture.catalog, M::bounds, [](std::span<const double>)
        { return R::LinearCompressibleMixtureLiquid{300, pressure, 10, 100000, 1e-3, 1e-9, 0, .01, 0}; },
        R::EnergyConvention::SensibleEnergy);
    M::InitialMixture initial;
    initial.dissolved_one_concentration = 8.;
    // The generic initializer fills the liquid at common pressure. Start
    // vacant and create both sizes with the actual capillary volume law.
    initial.populations = {{"micro", 0., 0., 1.}};
    auto options = M::field_options(mixture, initial, 0., heat);
    options.reference_pressure = pressure;
    options.surface_tension = sigma;
    options.rise_velocity_mode = SimpleFluid::BubbleRiseVelocityMode::ZeroSlip;
    options.free_surface_patches = {"zmax"};
    options.population_substep_relative_tolerance = .01;
    auto model = std::make_shared<R::BoussinesqEqmomOptions>();
    std::vector<R::EqmomMassFraction> fractions;
    for (const auto& species : mixture.catalog->species())
        fractions.push_back({species.id, species.id == M::gas_one ? 1. : 0.});
    model->schema = std::make_shared<const R::EqmomPopulationSchema>(mixture.catalog, mixture.catalog->fingerprint(),
        "micro", Flow::PhaseRoleDescriptor{Flow::PhaseRole::DispersedGas, "micro"}, cut, std::move(fractions),
        std::vector<R::EqmomSegmentSpec>{{0., cut, R::EqmomKernelKind::Beta, 1, 4, 0},
            {cut, std::numeric_limits<double>::infinity(), R::EqmomKernelKind::ShiftedGamma, 1, 4, 1}});
    const auto combined_events = [](double liquid_volume)
    {
        R::EqmomEventBatch batch;
        // Equal daughters and a film area proportional to mass preserve the 2:1 mass ratio.
        batch.coalescence.kernel = [](double first, double second)
        { return first < cut && second < cut ? merger_rate : 0.; };
        batch.coalescence.support_bound = merger_rate;
        batch.breakup = R::EqmomBreakupLaw{[](double, std::uint32_t regime) { return regime == 1 ? split_rate : 0.; },
            {0., split_rate}, {}, {{.5, 1.}}};
        batch.film = R::EqmomImplicitFilm{M::gas_one, liquid_volume, [](const R::EqmomSecondaryPoint& donor, auto)
            { return R::EqmomFilmValues{film_coefficient, donor.physical_mass_kg / molar_mass, equilibrium}; }};
        return batch;
    };
    bool seed_population = true;
    model->events = [&](const R::ReactionContext& context, double, double, double)
    {
        if (!seed_population)
            return combined_events(context.environment.liquidVolume);
        R::EqmomEventBatch batch;
        batch.birth_atoms.push_back(
            {number_density * context.environment.bulkVolume / dt, small_mass, R::EqmomPhaseExchange::Dissolved});
        batch.birth_atoms.push_back({.25 * number_density * context.environment.bulkVolume / dt, 2. * small_mass,
            R::EqmomPhaseExchange::Dissolved});
        return batch;
    };
    model->slip_speed = [](double, double, double) { return 0.; };
    options.eqmom = model;

    auto configured = TypedSpeciesSurface::make_with_settings(options, 60);
    auto& coupling = *configured.coupling;
    auto& gas = *coupling.find_reacting_gas_model();
    const auto& comm = *configured.mesh->owned_cell_map()->getComm();
    const auto& schema = *model->schema;
    if (const char* ranks = std::getenv("SIMPLEFLUID_BOUSS_EQMOM_RANKS"))
        EXPECT_EQ(comm.getSize(), std::stoi(ranks));
    const int local_empty = configured.mesh->num_owned_cells() == 0;
    int empty_owners = 0;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &local_empty, &empty_owners);
    EXPECT_EQ(empty_owners, std::max(0, comm.getSize() - 2));
    testing::Test::RecordProperty("actual_mpi_ranks", comm.getSize());
    testing::Test::RecordProperty("empty_owners", empty_owners);
    ASSERT_NO_THROW(coupling.step());
    seed_population = false;

    auto checkpoint = coupling.create_coupling_checkpoint();
    const auto before_geometry = capture_geometry(*configured.mesh);
    const auto before_primary = capture_primary(*configured.solver);
    const auto before_history = coupling.free_surface_history().size();
    const auto before_receipt = gas.species_event_receipt();
    const M::SavedReactingState<TypedSpeciesSurface::Model> before(gas);
    const std::vector before_shapes(gas.eqmom_shapes().begin(), gas.eqmom_shapes().end());
    const auto expect_rollback = [&]
    {
        before.expect_restored(gas);
        EXPECT_TRUE(std::ranges::equal(gas.eqmom_shapes(), before_shapes));
        EXPECT_DOUBLE_EQ(configured.solver->time(), dt);
        EXPECT_EQ(coupling.free_surface_history().size(), before_history);
        expect_geometry_restored(*configured.mesh, before_geometry);
        expect_primary_restored(*configured.solver, before_primary);
    };

    double local_initial_moles = 0., local_initial_dispersed = 0., local_film = 0., local_mergers = 0.,
           local_splits = 0.;
    int local_reference_failure = 0;
    std::vector<double> reference_counts;
    for (std::size_t c = 0; c < configured.mesh->num_owned_cells(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        const double volume = configured.mesh->cell_volume(cell);
        const double count = gas.population_number_field("micro").value(cell) * volume;
        const auto species = gas.cell_species_state(cell);
        const double dissolved = species.amount(schema.catalog(), M::gas_one, Phase::Dissolved);
        const double dispersed = species.amount(schema.catalog(), M::gas_one, Phase::Dispersed, "micro");
        local_initial_moles += dissolved + dispersed;
        local_initial_dispersed += dispersed;

        auto batch = combined_events(volume);
        batch.family_fingerprint = schema.fingerprint();
        batch.start_time_s = dt;
        batch.duration_s = dt;
        batch.bulk_volume_m3 = volume;
        const auto reference = R::advance_eqmom_population_substepped(schema, species, {count, before_shapes[c]}, batch,
            {.relative_tolerance = options.population_substep_relative_tolerance, .absolute_moment_tolerance = 0.});
        if (!reference.accepted())
        {
            ADD_FAILURE() << reference.diagnostic;
            local_reference_failure = 1;
            continue;
        }
        double mergers = 0., splits = 0.;
        for (const auto& record : reference.replay)
        {
            mergers += record->coalescence_count;
            splits += record->breakup_count;
        }
        EXPECT_GT(mergers, 0.);
        EXPECT_GT(splits, 0.);
        EXPECT_NEAR(reference.endpoint->population.number, count + splits - mergers, 2e-12 * count);
        const double transfer =
            reference.endpoint->species.amount(schema.catalog(), M::gas_one, Phase::Dispersed, "micro") - dispersed;
        // The whole family's mass is invariant under mergers and splits.
        // With area proportional to mass, the first-order film uptake is scalar.
        const double first_order = dt * film_coefficient * dispersed * (dissolved / volume - equilibrium);
        EXPECT_NEAR(transfer, first_order, .01 * first_order);
        local_film += transfer;
        local_mergers += mergers;
        local_splits += splits;
        reference_counts.push_back(reference.endpoint->population.number);
    }
    int reference_failure = 0;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &local_reference_failure, &reference_failure);
    ASSERT_EQ(reference_failure, 0);
    const std::array local_reference{
        local_initial_moles, local_initial_dispersed, local_film, local_mergers, local_splits};
    std::array<double, 5> reference{};
    Teuchos::reduceAll(
        comm, Teuchos::REDUCE_SUM, static_cast<int>(reference.size()), local_reference.data(), reference.data());
    const auto [initial_moles, initial_dispersed, expected_film, mergers, splits] = reference;
    EXPECT_GT(mergers, splits);
    EXPECT_GT(splits, 0.);

    int correctors = 0;
    coupling.set_ale_convergence_observer(
        [&](const auto&)
        {
            if (++correctors == 2 && comm.getRank() == 0)
                throw std::runtime_error("manufactured combined EQMOM corrector rejection");
        });
    EXPECT_THROW(coupling.step(), std::runtime_error);
    EXPECT_EQ(correctors, 2);
    expect_rollback();
    coupling.set_ale_convergence_observer({});
    ASSERT_NO_THROW(coupling.step());

    double local_final_moles = 0., local_final_dispersed = 0., local_capillary_volume = 0.;
    for (std::size_t c = 0; c < configured.mesh->num_owned_cells(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        const double count = gas.population_number_field("micro").value(cell) * configured.mesh->cell_volume(cell);
        const auto state = gas.cell_species_state(cell);
        const double dispersed = state.amount(schema.catalog(), M::gas_one, Phase::Dispersed, "micro");
        local_final_moles += state.amount(schema.catalog(), M::gas_one, Phase::Dissolved) + dispersed;
        local_final_dispersed += dispersed;
        EXPECT_NEAR(count, reference_counts[c], 2e-6 * reference_counts[c]);
        EXPECT_NEAR(gas.thermal_source().value(cell), heat, 2e-12 * heat);
        const double temperature = configured.solver->temperature().value(cell);
        EXPECT_GT(temperature, before_primary.temperature[c]);
        const auto moments =
            R::eqmom_unpack_moments(schema, count, state.dispersedPopulations.front().amounts, gas.eqmom_shapes()[c]);
        const auto rule = R::build_eqmom_quadrature(schema, moments, R::invert_eqmom_moments(schema, moments));
        constexpr double sphere = 4. * std::numbers::pi / 3.;
        for (const auto& point : rule.points)
        {
            const double nRT = point.physical_mass_kg / molar_mass * M::gas_constant * temperature;
            double lower = 0., upper = std::cbrt(nRT / (sphere * pressure));
            for (int iteration = 0; iteration < 60; ++iteration)
            {
                const double radius = std::midpoint(lower, upper);
                if (sphere * radius * radius * (pressure * radius + 2. * sigma) < nRT)
                    lower = radius;
                else
                    upper = radius;
            }
            const double radius = std::midpoint(lower, upper);
            local_capillary_volume += point.weight * sphere * radius * radius * radius;
        }
    }
    const std::array local_final{local_final_moles, local_final_dispersed, local_capillary_volume};
    std::array<double, 3> final{};
    Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, static_cast<int>(final.size()), local_final.data(), final.data());
    const auto [final_moles, final_dispersed, capillary_volume] = final;
    EXPECT_NEAR(final_moles, initial_moles, 2e-11 * initial_moles);
    EXPECT_NEAR(gas.global_submerged_bubble_volume(), capillary_volume, 2e-9 * capillary_volume);
    std::array<double, 2> film{};
    for (const auto& event : gas.species_step_events())
        if (event.species == M::gas_one)
        {
            if (event.phase == Phase::Dissolved)
                film[0] = event.interphase_outflow;
            if (event.phase == Phase::Dispersed && event.population == "micro")
                film[1] = event.interphase_inflow;
        }
    EXPECT_GT(film[0], 0.);
    EXPECT_DOUBLE_EQ(film[0], film[1]);
    // The standalone source uses the accepted bulk volume. The coupled
    // source balances its film against the liquid volume of each ALE trial.
    EXPECT_NEAR(film[0], expected_film, 1e-4 * expected_film);
    EXPECT_NEAR(final_dispersed - initial_dispersed, film[0], 2e-9 * film[0]);
    EXPECT_TRUE(gas.physical_escape_events().empty());
    EXPECT_EQ(gas.species_event_receipt().revision, before_receipt.revision + 1);
    EXPECT_EQ(coupling.free_surface_history().size(), before_history + 1);

    const auto accepted_primary = capture_primary(*configured.solver);
    const auto accepted_events = gas.species_step_events();
    const auto accepted_histories = gas.species_histories();
    const std::vector accepted_shapes(gas.eqmom_shapes().begin(), gas.eqmom_shapes().end());
    const auto accepted_level = top_elevation(*configured.mesh);
    coupling.restore_coupling_checkpoint(checkpoint);
    expect_rollback();
    ASSERT_NO_THROW(coupling.step());
    expect_primary_restored(*configured.solver, accepted_primary);
    EXPECT_TRUE(std::ranges::equal(gas.eqmom_shapes(), accepted_shapes));
    EXPECT_EQ(gas.species_step_events(), accepted_events);
    EXPECT_EQ(gas.species_histories(), accepted_histories);
    EXPECT_DOUBLE_EQ(top_elevation(*configured.mesh), accepted_level);
    EXPECT_EQ(gas.species_event_receipt().revision, before_receipt.revision + 1);
    EXPECT_EQ(coupling.free_surface_history().size(), before_history + 1);
    coupling.accept_coupling_checkpoint(checkpoint);
}

TEST(BoussinesqSpeciesPlanarALETest, EqmomPhysicalInteractionsConserveWithAndWithoutBreakup)
{
    namespace M = SimpleFluid::Testing::ReactingMixture;
    namespace R = SimpleFluid::Reacting;
    using Phase = R::SpeciesPhase;
    using LO = Pack::local_ordinal_type;
    using Flow = R::LowMachMixtureSolver;
    constexpr double dt = .01, pressure = 101325., sigma = .07, viscosity = .01;
    constexpr double mass = 4.4e-14, diameter = 1e-4, shear = 10., number_density = 1e9;
    constexpr double film_coefficient = 1e-6, equilibrium = 4.;

    M::Mixture mixture(false, false, R::EnergyConvention::SensibleEnergy, 0);
    mixture.liquid = R::make_linear_compressible_mixture_liquid(
        mixture.catalog, M::bounds, [](std::span<const double>)
        { return R::LinearCompressibleMixtureLiquid{300, pressure, 10, 100000, 1e-3, 1e-9, 0, .01, 0}; },
        R::EnergyConvention::SensibleEnergy);
    M::InitialMixture initial;
    initial.dissolved_one_concentration = 8.;
    // Seed from vacuum so the coupled source closes the initial bubble volume with Laplace pressure.
    initial.populations = {{"micro", 0., 0., 1.}};
    auto options = M::field_options(mixture, initial);
    options.reference_pressure = pressure;
    options.surface_tension = sigma;
    options.rise_velocity_mode = SimpleFluid::BubbleRiseVelocityMode::ZeroSlip;
    options.free_surface_patches = {"zmax"};
    options.population_substep_relative_tolerance = .01;
    std::vector<R::EqmomMassFraction> fractions;
    for (const auto& species : mixture.catalog->species())
        fractions.push_back({species.id, species.id == M::gas_one ? 1. : 0.});
    const auto schema =
        std::make_shared<const R::EqmomPopulationSchema>(mixture.catalog, mixture.catalog->fingerprint(), "micro",
            Flow::PhaseRoleDescriptor{Flow::PhaseRole::DispersedGas, "micro"}, mass, std::move(fractions),
            std::vector<R::EqmomSegmentSpec>{
                {0., std::numeric_limits<double>::infinity(), R::EqmomKernelKind::ShiftedGamma, 1, 3}},
            R::EqmomLowerBoundaryPolicy::OpenZero, R::EqmomUpperBoundaryPolicy::Unbounded);

    for (auto breakup : {R::EqmomBreakupModel::None, R::EqmomBreakupModel::CapillaryWeber})
    {
        const bool splits_enabled = breakup == R::EqmomBreakupModel::CapillaryWeber;
        SCOPED_TRACE(splits_enabled ? "CapillaryWeber" : "None");
        auto model = std::make_shared<R::BoussinesqEqmomOptions>();
        model->schema = schema;
        bool seed = true;
        model->events = [&, breakup](const R::ReactionContext& context, double, double rho, double mu)
        {
            R::EqmomEventBatch batch;
            if (seed)
            {
                batch.birth_atoms.push_back(
                    {number_density * context.environment.bulkVolume / dt, mass, R::EqmomPhaseExchange::Dissolved});
                return batch;
            }

            const R::EqmomBubbleProperties properties{.rho_l = rho,
                .mu_l = mu,
                .sigma = sigma,
                .shear_per_s = shear,
                .diameter_m = [](double) { return diameter; },
                .rise_speed_m_per_s = [](double) { return 0.; },
                .maximum_diameter_m = diameter};
            batch.coalescence = R::make_eqmom_coalescence_law(*schema, std::array{1.}, properties,
                {.model = R::EqmomCoalescenceModel::MultiMechanismRigidDrainage, .hamaker_J = 1e-15});
            batch.breakup = R::make_eqmom_breakup_law(*schema, properties,
                {.model = breakup, .critical_ca = .95 * viscosity * shear * diameter / (2. * sigma)});
            batch.film = R::EqmomImplicitFilm{M::gas_one, context.environment.liquidVolume,
                [](const R::EqmomSecondaryPoint&, std::uint32_t)
                { return R::EqmomFilmValues{film_coefficient, std::numbers::pi * diameter * diameter, equilibrium}; }};
            return batch;
        };
        model->slip_speed = [](double, double, double) { return 0.; };
        options.eqmom = model;

        auto configured = TypedSpeciesSurface::make_with_settings(options, 60);
        auto& coupling = *configured.coupling;
        auto& gas = *coupling.find_reacting_gas_model();
        const auto& mesh = *configured.mesh;
        const auto& comm = *mesh.owned_cell_map()->getComm();
        if (const char* ranks = std::getenv("SIMPLEFLUID_BOUSS_EQMOM_RANKS"))
            EXPECT_EQ(comm.getSize(), std::stoi(ranks));
        const int local_empty = mesh.num_owned_cells() == 0;
        int empty_owners = 0;
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &local_empty, &empty_owners);
        EXPECT_EQ(empty_owners, std::max(0, comm.getSize() - 2));
        if (!splits_enabled)
        {
            testing::Test::RecordProperty("actual_mpi_ranks", comm.getSize());
            testing::Test::RecordProperty("empty_owners", empty_owners);
        }
        ASSERT_NO_THROW(coupling.step());
        seed = false;
        const auto revision = gas.species_event_receipt().revision;
        const auto history_size = coupling.free_surface_history().size();

        double local_moles = 0., local_dispersed = 0., local_count = 0., local_mergers = 0., local_splits = 0.;
        int local_reference_failure = 0;
        for (std::size_t c = 0; c < mesh.num_owned_cells(); ++c)
        {
            const auto cell = static_cast<LO>(c);
            const double volume = mesh.cell_volume(cell);
            const double count = gas.population_number_field("micro").value(cell) * volume;
            const auto state = gas.cell_species_state(cell);
            const double dispersed = state.amount(schema->catalog(), M::gas_one, Phase::Dispersed, "micro");
            local_moles += state.amount(schema->catalog(), M::gas_one, Phase::Dissolved) + dispersed;
            local_dispersed += dispersed;
            local_count += count;

            const R::ReactionEnvironment environment{dt, configured.solver->temperature().value(cell),
                gas.absolute_pressure().value(cell), gas.liquid_volume(cell), volume};
            auto batch = model->events(
                {schema->catalog(), state, environment}, dt, gas.pure_liquid_density().value(cell), viscosity);
            batch.family_fingerprint = schema->fingerprint();
            batch.start_time_s = dt;
            batch.duration_s = dt;
            batch.bulk_volume_m3 = volume;
            const auto source = R::advance_eqmom_population_substepped(*schema, state, {count, gas.eqmom_shapes()[c]},
                batch,
                {.relative_tolerance = options.population_substep_relative_tolerance, .absolute_moment_tolerance = 0.});
            if (!source.accepted())
            {
                ADD_FAILURE() << source.diagnostic;
                local_reference_failure = 1;
                continue;
            }
            for (const auto& exposure : source.replay)
            {
                local_mergers += exposure->coalescence_count;
                local_splits += exposure->breakup_count;
            }
        }
        int reference_failure = 0;
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &local_reference_failure, &reference_failure);
        ASSERT_EQ(reference_failure, 0);
        const std::array local_initial{local_moles, local_dispersed, local_count, local_mergers, local_splits};
        std::array<double, 5> initial_totals{};
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 5, local_initial.data(), initial_totals.data());
        const auto [initial_moles, initial_dispersed, initial_count, mergers, splits] = initial_totals;
        EXPECT_GT(mergers, 0.);
        if (splits_enabled)
            EXPECT_GT(splits, 0.);
        else
            EXPECT_DOUBLE_EQ(splits, 0.);

        ASSERT_NO_THROW(coupling.step());
        local_moles = local_dispersed = local_count = 0.;
        double local_common_pressure_volume = 0.;
        for (std::size_t c = 0; c < mesh.num_owned_cells(); ++c)
        {
            const auto cell = static_cast<LO>(c);
            const auto state = gas.cell_species_state(cell);
            const double dispersed = state.amount(schema->catalog(), M::gas_one, Phase::Dispersed, "micro");
            local_moles += state.amount(schema->catalog(), M::gas_one, Phase::Dissolved) + dispersed;
            local_dispersed += dispersed;
            local_count += gas.population_number_field("micro").value(cell) * mesh.cell_volume(cell);
            local_common_pressure_volume += dispersed * M::gas_constant * configured.solver->temperature().value(cell) /
                                            gas.absolute_pressure().value(cell);
        }
        const std::array local_final{local_moles, local_dispersed, local_count, local_common_pressure_volume};
        std::array<double, 4> final_totals{};
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 4, local_final.data(), final_totals.data());
        const auto [final_moles, final_dispersed, final_count, common_pressure_volume] = final_totals;
        EXPECT_NEAR(final_moles, initial_moles, 2e-11 * initial_moles);
        // The reference uses frozen accepted volumes. The ALE source measures the corrected trial volumes.
        EXPECT_NEAR(final_count - initial_count, splits - mergers, .02 * (splits + mergers));
        const double capillary_volume = gas.global_submerged_bubble_volume();
        EXPECT_GT(capillary_volume, 0.);
        EXPECT_LT(capillary_volume, .99 * common_pressure_volume);

        std::array<double, 2> uptake{};
        for (const auto& event : gas.species_step_events())
            if (event.species == M::gas_one)
            {
                if (event.phase == Phase::Dissolved)
                    uptake[0] = event.interphase_outflow;
                if (event.phase == Phase::Dispersed && event.population == "micro")
                    uptake[1] = event.interphase_inflow;
            }
        EXPECT_GT(uptake[0], 0.);
        EXPECT_DOUBLE_EQ(uptake[0], uptake[1]);
        EXPECT_NEAR(final_dispersed - initial_dispersed, uptake[0], 5e-7 * uptake[0]);
        EXPECT_TRUE(gas.physical_escape_events().empty());
        EXPECT_EQ(gas.species_event_receipt().revision, revision + 1);
        EXPECT_EQ(coupling.free_surface_history().size(), history_size + 1);
    }
}

TEST(BoussinesqSpeciesPlanarALETest, EqmomSubatomicGateAndRemoteOwner)
{
    namespace M = TypedSpeciesSurface::M;
    namespace R = TypedSpeciesSurface::R;
    using Phase = R::SpeciesPhase;
    using Flow = R::LowMachMixtureSolver;
    // Keep the carrier response below the gas gate on the unperturbed owner.
    // The configured count threshold stays at one for this physical cut.
    constexpr double cut = 1e-13, dt = .01, gate = 1e-10, relative = 2e-12;
    constexpr double tiny = 0x1p-40;
    const auto& comm = *Tpetra::getDefaultComm();
    if (const char* ranks = std::getenv("SIMPLEFLUID_BOUSS_EQMOM_RANKS"))
        ASSERT_EQ(comm.getSize(), std::stoi(ranks));
    M::Mixture mixture(false, false, R::EnergyConvention::SensibleEnergy, 0);
    mixture.liquid = R::make_linear_compressible_mixture_liquid(
        mixture.catalog, M::bounds, [](std::span<const double>)
        { return R::LinearCompressibleMixtureLiquid{300, 101325, 10, 100000, 1e-3, 1e-9, 0, .01, 0}; },
        R::EnergyConvention::SensibleEnergy);
    M::InitialMixture seed;
    seed.populations = {{"micro", 0., 0., 1.}};

    enum class Change
    {
        TinyShape,
        ActiveShape,
        DissolvedStock,
        TotalCount
    };
    for (const auto change : {Change::TinyShape, Change::ActiveShape, Change::DissolvedStock, Change::TotalCount})
    {
        SCOPED_TRACE(static_cast<int>(change));
        auto settings = M::field_options(mixture, seed);
        settings.reference_pressure = 101325.;
        settings.rise_velocity_mode = SimpleFluid::BubbleRiseVelocityMode::ZeroSlip;
        settings.free_surface_patches = {"zmax"};
        settings.population_substep_relative_tolerance = .02;
        auto model = std::make_shared<R::BoussinesqEqmomOptions>();
        std::vector<R::EqmomMassFraction> fractions;
        for (const auto& species : mixture.catalog->species())
            fractions.push_back({species.id, species.id == M::gas_one ? 1. : 0.});
        model->schema =
            std::make_shared<const R::EqmomPopulationSchema>(mixture.catalog, mixture.catalog->fingerprint(), "micro",
                Flow::PhaseRoleDescriptor{Flow::PhaseRole::DispersedGas, "micro"}, cut, std::move(fractions),
                std::vector<R::EqmomSegmentSpec>{
                    {0., cut, R::EqmomKernelKind::Beta, 2, 4, 0, R::EqmomCoordinateKind::CubeRootPhysicalMass},
                    {cut, std::numeric_limits<double>::infinity(), R::EqmomKernelKind::ShiftedGamma, 1, 2}},
                R::EqmomLowerBoundaryPolicy::OpenZero, R::EqmomUpperBoundaryPolicy::Unbounded,
                R::EqmomClosureVersions{.inversion = R::EqmomInversionVersion::StrictCentered});
        // A configured one-count threshold makes the two test populations
        // exactly distinguishable without relying on SI-scale inventory rounding.
        model->minimum_overlap_transfer_mass_kg = cut;
        model->slip_speed = [](double, double, double) { return 0.; };
        int perturbing_rank = -1;
        bool modified = false;
        const auto perturb = [&](const R::ReactionContext& context)
        { return modified && comm.getRank() == perturbing_rank && context.environment.location->ownedCell == 0; };
        const double number = change == Change::ActiveShape ? 8. : tiny;
        model->events = [&](const R::ReactionContext& context, double, double, double)
        {
            const bool changed_cell = perturb(context);
            R::EqmomEventBatch batch;
            if (changed_cell && change == Change::TotalCount)
                batch.birth_kernels.push_back(R::make_eqmom_beta_birth_for_mean_mass(*model->schema, 2 * number / dt,
                    cut / 10, {R::EqmomBetaBirthWidthBasis::FractionOfNearestEndpointDistance, .01},
                    R::EqmomPhaseExchange::Dissolved));
            else
            {
                const bool alternate = changed_cell && (change == Change::TinyShape || change == Change::ActiveShape);
                const double a = alternate ? .75 : 2.;
                const double b = alternate ? 1. : 2.;
                batch.birth_kernels.push_back(
                    {0, {number / dt, a / (a + b), 0., 1 / (a + b)}, R::EqmomPhaseExchange::Dissolved, cut / 5});
            }
            return batch;
        };
        settings.species_source = [&](const R::ReactionContext& context, double)
        {
            R::ReactionSourceInput source;
            if (change == Change::DissolvedStock && perturb(context))
                source.externalTransfers = {{"gas feed", M::gas_two, Phase::Dissolved, 1e-4, .004 * 1e-4, 0., {}, {}}};
            return source;
        };
        settings.eqmom = model;
        auto fixture = TypedSpeciesSurface::make_with_settings(settings, 60);
        const int candidate = fixture.mesh->num_owned_cells() == 0 ? -1 : comm.getRank();
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &candidate, &perturbing_rank);
        EXPECT_GE(perturbing_rank, comm.getSize() > 1 ? 1 : 0);
        const int empty = fixture.mesh->num_owned_cells() == 0;
        int empty_ranks = 0;
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &empty, &empty_ranks);
        EXPECT_EQ(empty_ranks, std::max(0, comm.getSize() - 2));

        DenseCorrectorTrace trace(fixture);
        std::vector<Dense::State> trials;
        fixture.coupling->set_ale_convergence_observer(
            [&](const auto& row)
            {
                trace.observe(row);
                trials.push_back(trace.previous);
                modified = true;
            });
        ASSERT_NO_THROW(fixture.coupling->step());
        const auto residuals = trace.check_gates();
        ASSERT_GE(residuals.size(), 2u);
        EXPECT_EQ(fixture.coupling->planar_ale_diagnostics().gas_state_residual_history, residuals);
        EXPECT_EQ(trace.rows[1].gas_tolerance, gate);
        EXPECT_EQ((trace.rows[1].blocking_mask & 0x40) != 0, change != Change::TinyShape);
        EXPECT_LE(residuals.back(), gate);

        const auto raw = Dense::compare(trials[0], trials[1], false);
        if (comm.getRank() != perturbing_rank)
        {
            if (change != Change::DissolvedStock)
                EXPECT_LE(raw.residual, gate);
            continue;
        }
        const auto stock = [&](std::size_t trial, const std::string& name)
        {
            const auto it = std::ranges::find(trials[trial], "cell[0]/" + name, &Dense::Entry::identity);
            if (it == trials[trial].end())
                throw std::logic_error("Dense EQMOM oracle has no " + name);
            return it->value;
        };
        EXPECT_NEAR(stock(0, "number/micro"), number, relative * number);
        const double expected_number = change == Change::TotalCount ? 2 * number : number;
        EXPECT_NEAR(stock(1, "number/micro"), expected_number, relative * expected_number);
        const double kg = number * cut / 5;
        for (std::size_t i = 0; i < 2; ++i)
            EXPECT_NEAR(.002 * stock(i, "stock/population/micro/gas_one"), kg, relative * kg);
        switch (change)
        {
            case Change::TinyShape:
            case Change::ActiveShape:
                EXPECT_GT(raw.residual, .1);
                EXPECT_LT(raw.slot, trials[1].size());
                if (raw.slot < trials[1].size())
                    EXPECT_TRUE(trials[1][raw.slot].identity.starts_with("cell[0]/eqmom/0/"));
                // Both beta laws have E[x^3]=1/5, while their fourth orders differ.
                EXPECT_NEAR(stock(0, "eqmom/0/3"), number / 5, relative * number);
                EXPECT_NEAR(stock(1, "eqmom/0/3"), number / 5, relative * number);
                EXPECT_NEAR(stock(0, "eqmom/0/4"), number / 7, relative * number);
                EXPECT_NEAR(stock(1, "eqmom/0/4"), number * (3. / 19), relative * number);
                if (change == Change::ActiveShape)
                    EXPECT_EQ(residuals[1], raw.residual);
                break;
            case Change::DissolvedStock:
                EXPECT_NEAR(stock(1, "stock/dissolved/gas_two") - stock(0, "stock/dissolved/gas_two"), 1e-4, 1e-12);
                EXPECT_EQ(residuals[1], 1.);
                break;
            case Change::TotalCount: {
                EXPECT_NEAR(residuals[1], .5, relative);
                const auto leader = Dense::compare(trials[0], trials[1]).slot;
                EXPECT_LT(leader, trials[1].size());
                if (leader < trials[1].size())
                    EXPECT_EQ(trials[1][leader].identity, "cell[0]/number/micro");
                break;
            }
        }
    }
}

TEST(BoussinesqSpeciesPlanarALETest, EqmomWindowRollback)
{
    namespace M = TypedSpeciesSurface::M;
    namespace R = TypedSpeciesSurface::R;
    namespace B = R::native_beta1_test;
    namespace E = R::eqmom_source_detail;
    using Flow = R::LowMachMixtureSolver;
    using Phase = R::SpeciesPhase;
    constexpr double dt = .01, threshold = .19, rate = 250000., molar_mass = .002;
    const auto& comm = *Tpetra::getDefaultComm();
    if (const char* ranks = std::getenv("SIMPLEFLUID_BOUSS_EQMOM_RANKS"))
        ASSERT_EQ(comm.getSize(), std::stoi(ranks));
    const auto cells = comm.getSize() == 4 ? 2u : 4u;
    M::Mixture mixture(false, false, R::EnergyConvention::SensibleEnergy, 0);
    mixture.liquid = R::make_linear_compressible_mixture_liquid(
        mixture.catalog, M::bounds, [](std::span<const double>)
        { return R::LinearCompressibleMixtureLiquid{300, 101325, 10, 100000, 1e-3, 1e-9, 0, .01, 0}; },
        R::EnergyConvention::SensibleEnergy);
    M::InitialMixture seed;
    seed.dissolved_one_concentration = .2;
    seed.populations = {{"micro", 32000., 1.5 * B::reference_mass / molar_mass, 1.}};
    auto settings = M::field_options(mixture, seed, 0., .4);
    settings.reference_pressure = 101325.;
    settings.rise_velocity_mode = SimpleFluid::BubbleRiseVelocityMode::ZeroSlip;
    settings.free_surface_patches = {"zmax"};
    settings.population_substep_relative_tolerance = .02;
    std::vector<R::EqmomMassFraction> fractions;
    for (const auto& species : mixture.catalog->species())
        fractions.push_back({species.id, species.id == M::gas_one ? 1. : 0.});
    const auto schema = std::make_shared<const R::EqmomPopulationSchema>(mixture.catalog,
        mixture.catalog->fingerprint(), "micro", Flow::PhaseRoleDescriptor{Flow::PhaseRole::DispersedGas, "micro"},
        B::reference_mass, std::move(fractions), B::segments(), R::EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum,
        R::EqmomUpperBoundaryPolicy::Unbounded, B::versions);
    const double birth_kg = B::mass(*schema, 0, B::moments(*schema, 1.).segment(*schema, 0));
    using StageHistory = std::map<std::uint64_t, std::vector<std::array<double, 2>>>;
    StageHistory stages;
    std::size_t preparations = 0, helper_calls = 0;
    std::mutex stage_mutex;
    const auto owner_thread = std::this_thread::get_id();
    bool active = false;
    const auto events = [&](const R::ReactionContext& context, double duration, double, double)
    {
        if (!active)
            return R::EqmomEventBatch{};
        {
            std::lock_guard lock(stage_mutex);
            stages[context.environment.location->geometryCellId].push_back({context.environment.time, duration});
            helper_calls += std::this_thread::get_id() != owner_thread;
        }
        R::EqmomEventBatch batch;
        // Force the root to split while keeping both children on a smooth
        // conditional birth and film law. Each cell follows the same window.
        const double count_rate = duration > .75 * dt ? 2 * rate : rate;
        batch.birth_kernels.push_back(R::make_eqmom_beta_birth_for_mean_mass(*schema, count_rate, birth_kg,
            {R::EqmomBetaBirthWidthBasis::AbsoluteLocal, 1. / 3.}, R::EqmomPhaseExchange::Dissolved));
        batch.birth_equilibrium_mol_per_m3 = threshold;
        batch.lower_outlet = R::EqmomPhaseExchange::Dissolved;
        batch.film = R::EqmomImplicitFilm{M::gas_one, context.environment.liquidVolume,
            [](const R::EqmomSecondaryPoint& point, std::uint32_t)
            { return R::EqmomFilmValues{point.segment_index == 3 ? 1e-10 : 0., 1., threshold + 1.}; }};
        return batch;
    };
    const auto make_case = [&](bool prepared)
    {
        auto options = settings;
        auto model = std::make_shared<R::BoussinesqEqmomOptions>();
        model->schema = schema;
        model->minimum_overlap_transfer_mass_kg = 1.6605390671738466e-27;
        model->absolute_mass_tolerance_kg = 3.3210781343476932e-27;
        model->slip_speed = [](double, double, double) { return 0.; };
        model->events = events;
        if (prepared)
            E::bind_prepared_eqmom_callbacks(options, *model,
                [&](const R::ReactionContext&)
                {
                    ++preparations;
                    return events;
                },
                {});
        options.eqmom = std::move(model);
        return TypedSpeciesSurface::make_with_settings(options, 60, cells, true);
    };
    struct RestoreNodeMode
    {
        std::optional<std::string> previous;
        ~RestoreNodeMode()
        {
            if (previous)
                setenv("SIMPLEFLUID_EQMOM_NODE_MODE", previous->c_str(), 1);
            else
                unsetenv("SIMPLEFLUID_EQMOM_NODE_MODE");
        }
    };
    const auto* original_mode = std::getenv("SIMPLEFLUID_EQMOM_NODE_MODE");
    const RestoreNodeMode restore_mode{original_mode ? std::optional<std::string>{original_mode} : std::nullopt};
    setenv("SIMPLEFLUID_EQMOM_NODE_MODE", "off", 1);
    auto clean = make_case(false);
    ASSERT_NO_THROW(clean.coupling->step());
    active = true;
    ASSERT_NO_THROW(clean.coupling->step());
    const auto& reference = *clean.coupling->find_reacting_gas_model();
    const auto clean_stages = stages;
    const auto clean_geometry = capture_geometry(*clean.mesh);
    const auto clean_primary = capture_primary(*clean.solver);
    const auto clean_dense = check_gas_slots(reference, *clean.mesh);
    const auto clean_flux = capture_owned_face_values(clean.solver->pressure_corrected_face_fluxes());
    const auto clean_relative_flux = capture_owned_face_values(clean.coupling->mesh_relative_face_fluxes());
    EXPECT_EQ(clean_stages.size(), clean.mesh->num_owned_cells());
    for (const auto& [id, stages] : clean_stages)
        EXPECT_TRUE(std::ranges::any_of(stages, [](const auto& stage) { return stage[1] <= dt / 4; })) << id;

    std::size_t threaded_helper_calls = 0;
    for (const bool prepared : {false, true})
        for (const bool workers : {false, true})
        {
            SCOPED_TRACE(testing::Message() << "prepared " << prepared << " workers " << workers);
            setenv("SIMPLEFLUID_EQMOM_NODE_MODE", workers ? "threads" : "off", 1);
            active = false;
            auto candidate = make_case(prepared);
            auto& coupling = *candidate.coupling;
            ASSERT_NO_THROW(coupling.step());
            const auto& gas = *coupling.find_reacting_gas_model();
            const M::SavedReactingState<TypedSpeciesSurface::Model> saved(gas);
            const auto before_density = capture_owned_values(gas.population_number_field("micro"));
            const auto before_dense = check_gas_slots(gas, *candidate.mesh);
            const std::vector before_shapes(gas.eqmom_shapes().begin(), gas.eqmom_shapes().end());
            const auto before_geometry = capture_geometry(*candidate.mesh);
            const auto before_primary = capture_primary(*candidate.solver);
            const auto before_flux = capture_owned_face_values(candidate.solver->pressure_corrected_face_fluxes());
            const auto before_relative_flux = capture_owned_face_values(coupling.mesh_relative_face_fluxes());
            const auto before_receipt = gas.population_escape_receipt();
            const auto before_history = coupling.free_surface_history().size();
            const auto before_gas_residuals = coupling.planar_ale_diagnostics().gas_state_residual_history;
            const auto before_time = candidate.solver->time();
            const auto before_step = candidate.solver->step_index();
            const auto before_mass = coupling.liquid_mass_inventory().totalMass();
            const auto before_level = top_elevation(*candidate.mesh);
            const auto before_surface = coupling.free_surface_diagnostics();
            const int empty = candidate.mesh->num_owned_cells() == 0;
            int empty_ranks = 0;
            Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &empty, &empty_ranks);
            EXPECT_EQ(empty_ranks, std::max(0, comm.getSize() - static_cast<int>(cells)));

            active = true;
            stages.clear();
            std::size_t observed = 0;
            coupling.set_ale_convergence_observer(
                [&](const auto& observation)
                {
                    EXPECT_EQ(observation.corrector, 1);
                    ++observed;
                    if (!empty)
                    {
                        EXPECT_NE(check_gas_slots(gas, *candidate.mesh), before_dense);
                        const auto& ledger = gas.population_ledgers().front();
                        EXPECT_LT(
                            ledger.chemicalChange.amount(schema->catalog(), M::gas_one, Phase::Dispersed, "micro"), 0.);
                        EXPECT_GE(ledger.substeps, 4u);
                        const auto state = gas.cell_species_state(0);
                        const double count =
                            gas.population_number_field("micro").value(0) * candidate.mesh->cell_volume(0);
                        const auto moments = R::eqmom_unpack_moments(
                            *schema, count, state.dispersedPopulations.front().amounts, gas.eqmom_shapes().front());
                        EXPECT_NEAR(moments.segment(*schema, 0).front(), rate * dt, 1e-9 * rate * dt);
                    }
                    if (comm.getRank() == comm.getSize() - 1)
                        throw std::runtime_error("manufactured failure after EQMOM window staging");
                });
            EXPECT_THROW(coupling.step(), std::runtime_error);
            EXPECT_EQ(observed, 1u);
            coupling.set_ale_convergence_observer({});
            saved.expect_restored(gas);
            EXPECT_EQ(check_gas_slots(gas, *candidate.mesh), before_dense);
            EXPECT_EQ(capture_owned_values(gas.population_number_field("micro")), before_density);
            EXPECT_TRUE(std::ranges::equal(gas.eqmom_shapes(), before_shapes));
            EXPECT_EQ(gas.population_escape_receipt(), before_receipt);
            EXPECT_EQ(coupling.free_surface_history().size(), before_history);
            EXPECT_EQ(coupling.planar_ale_diagnostics().gas_state_residual_history, before_gas_residuals);
            EXPECT_EQ(candidate.solver->time(), before_time);
            EXPECT_EQ(candidate.solver->step_index(), before_step);
            EXPECT_EQ(coupling.liquid_mass_inventory().totalMass(), before_mass);
            EXPECT_EQ(top_elevation(*candidate.mesh), before_level);
            EXPECT_EQ(coupling.free_surface_diagnostics().vented_gas_moles, before_surface.vented_gas_moles);
            EXPECT_EQ(coupling.free_surface_diagnostics().headspace_gas_moles, before_surface.headspace_gas_moles);
            expect_geometry_restored(*candidate.mesh, before_geometry);
            expect_primary_restored(*candidate.solver, before_primary);
            EXPECT_EQ(capture_owned_face_values(candidate.solver->pressure_corrected_face_fluxes()), before_flux);
            EXPECT_EQ(capture_owned_face_values(coupling.mesh_relative_face_fluxes()), before_relative_flux);

            stages.clear();
            preparations = helper_calls = 0;
            ASSERT_NO_THROW(coupling.step());
            EXPECT_EQ(stages, clean_stages);
#ifdef HAVE_TEUCHOS_MPI
            EXPECT_EQ(preparations > 0, prepared && workers && !empty);
#else
            EXPECT_EQ(preparations, 0u);
#endif
            if (prepared && workers)
                threaded_helper_calls = helper_calls;
            else
                EXPECT_EQ(helper_calls, 0u);
            EXPECT_TRUE(std::ranges::equal(gas.eqmom_shapes(), reference.eqmom_shapes()));
            EXPECT_EQ(check_gas_slots(gas, *candidate.mesh), clean_dense);
            EXPECT_EQ(gas.species_step_events(), reference.species_step_events());
            EXPECT_EQ(gas.species_histories(), reference.species_histories());
            M::expect_same_ledgers(gas.population_ledgers(), reference.population_ledgers());
            EXPECT_EQ(gas.population_escape_receipt().events, reference.population_escape_receipt().events);
            EXPECT_EQ(gas.species_event_receipt().revision, before_receipt.event.revision + 1);
            EXPECT_EQ(gas.species_event_receipt().interval_end, reference.species_event_receipt().interval_end);
            EXPECT_EQ(coupling.free_surface_history().size(), before_history + 1);
            EXPECT_EQ(coupling.free_surface_history().size(), clean.coupling->free_surface_history().size());
            EXPECT_EQ(coupling.planar_ale_diagnostics().gas_state_residual_history,
                clean.coupling->planar_ale_diagnostics().gas_state_residual_history);
            const auto geometry = capture_geometry(*candidate.mesh);
            EXPECT_EQ(geometry.cell_volumes, clean_geometry.cell_volumes);
            EXPECT_EQ(geometry.cell_centroids, clean_geometry.cell_centroids);
            EXPECT_EQ(geometry.face_centroids, clean_geometry.face_centroids);
            const auto primary = capture_primary(*candidate.solver);
            EXPECT_EQ(primary.temperature, clean_primary.temperature);
            EXPECT_EQ(primary.pressure, clean_primary.pressure);
            EXPECT_EQ(primary.velocity, clean_primary.velocity);
            EXPECT_EQ(capture_owned_face_values(candidate.solver->pressure_corrected_face_fluxes()), clean_flux);
            EXPECT_EQ(capture_owned_face_values(coupling.mesh_relative_face_fluxes()), clean_relative_flux);
        }
    const double local = static_cast<double>(threaded_helper_calls);
    double total = 0.;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &local, &total);
    testing::Test::RecordProperty("eqmom_stage_callbacks_on_helpers", std::to_string(static_cast<std::size_t>(total)));
}

} // namespace

namespace
{
class ConstantThermalParticipant final : public SimpleFluid::ThermalStepParticipant<Pack>
{
public:
    struct Saved final : State
    {
        double energy{}, trial{}, dt{}, cavity = 300.;
        int commits{};
        std::vector<double> guess;
    };
    explicit ConstantThermalParticipant(double flux) : d_flux(flux) {}
    std::string configuration_signature() const override { return "constant:" + std::to_string(d_flux); }
    SimpleFluid::SP<const State> capture_state() const override { return std::make_shared<const Saved>(d_state); }
    void restore_state(const State& state) override { d_state = dynamic_cast<const Saved&>(state); }
    void begin_substep(double, double dt) override
    {
        d_state.dt = dt;
        d_state.trial = 0;
    }
    SimpleFluid::SP<const boundary_cache_type> preview_trial(
        SimpleFluid::SP<const mesh_type> mesh, const field_type& guess) override
    {
        d_state.guess.resize(mesh->num_owned_cells());
        const auto values = guess.owned_read_view();
        for (size_t owned = 0; owned < d_state.guess.size(); ++owned)
            d_state.guess[owned] = values(owned, 0);
        auto flux = std::make_shared<boundary_cache_type>();
        flux->mesh = mesh;
        double local_power = 0;
        for (const auto& [id, batch] : mesh->boundary_batches())
            if (mesh->boundary_batch_name(id) == "xmax")
            {
                flux->value[id] = SimpleFluid::Arr<double>(batch.face_lids.size(), d_flux);
                for (const auto face : batch.face_lids)
                    if (mesh->is_owned_cell(mesh->owner_cell(face)))
                        local_power += mesh->face_area(face) * d_flux;
            }
        double power = 0;
        Teuchos::reduceAll(*mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_power, &power);
        d_state.trial = power * d_state.dt;
        d_state.cavity = 310.;
        return flux;
    }
    double residual(const field_type& solved) const override
    {
        double local = 0, global = 0;
        const auto values = solved.owned_read_view();
        for (size_t owned = 0; owned < d_state.guess.size(); ++owned)
            local = std::max(local, std::abs(values(owned, 0) - d_state.guess[owned]) / 1.e-8);
        Teuchos::reduceAll(*solved.mesh().owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local, &global);
        return global;
    }
    std::optional<double> trial_cavity_temperature() const override { return d_state.cavity; }
    void validate_commit() const override {}
    void commit() noexcept override
    {
        d_state.energy += d_state.trial;
        ++d_state.commits;
    }
    double energy() const { return d_state.energy; }
    int commits() const { return d_state.commits; }

private:
    double d_flux;
    Saved d_state;
};

ConfiguredCase make_thermal_case(double flux, int correctors, bool external_temperature = false)
{
    auto mesh = make_column();
    auto physical = physical_options();
    physical.thermal_conductivity = 1.0;
    SimpleFluid::LinearSolverOptions linear;
    linear.tolerance = 1.e-13;
    linear.max_iterations = 500;
    auto solver = std::make_shared<Solver>(mesh, planar_boundaries(), time_options(Coupling::PISO), linear, physical);
    auto solver_coupling = std::make_unique<SimpleFluid::MultiphysicsSolverCoupler<Pack>>(solver);
    solver_coupling->configure_material_feedback(material_feedback_options());
    solver_coupling->initialize_linear_temperature({0., 0., 1.}, 300., 300.);
    solver_coupling->set_thermal_step_participant(std::make_shared<ConstantThermalParticipant>(flux));
    auto surface = free_surface_options(correctors);
    if (external_temperature)
        surface.headspace.temperature_mode = SimpleFluid::HeadspaceTemperatureMode::External;
    solver_coupling->configure_free_surface(surface);
    return {mesh, std::move(solver), std::move(solver_coupling), nullptr};
}
} // namespace

TEST(BoussinesqPlanarALETest, ThermalParticipantUsesMovingAreaAndCheckpointReplay)
{
    auto state = make_thermal_case(1.e-3, 8);
    auto participant =
        std::dynamic_pointer_cast<ConstantThermalParticipant>(state.coupling->thermal_step_participant());
    const auto old_energy = coupling_sensible_energy(state);
    auto checkpoint = state.coupling->create_coupling_checkpoint();
    EXPECT_THROW(state.coupling->set_thermal_step_participant(nullptr), std::logic_error);
    ASSERT_NO_THROW(state.coupling->step());
    const auto accepted_energy = coupling_sensible_energy(state);
    const auto escaped = participant->energy();
    const auto accepted_top = top_elevation(*state.mesh);
    EXPECT_EQ(participant->commits(), 1);
    EXPECT_LT(accepted_top, 1.0);
    EXPECT_NEAR(escaped, 1.e-5 * accepted_top, 1.e-14);
    EXPECT_NEAR(accepted_energy - old_energy + escaped, 0., 2.e-8);
    EXPECT_NEAR(state.coupling->planar_ale_diagnostics().energy_residual, 0., 2.e-8);
    ASSERT_NO_THROW(state.coupling->restore_coupling_checkpoint(checkpoint));
    EXPECT_EQ(participant->commits(), 0);
    EXPECT_DOUBLE_EQ(participant->energy(), 0.);
    ASSERT_NO_THROW(state.coupling->step());
    EXPECT_EQ(participant->commits(), 1);
    EXPECT_DOUBLE_EQ(participant->energy(), escaped);
    EXPECT_NEAR(coupling_sensible_energy(state), accepted_energy, 2.e-8);
    EXPECT_NO_THROW(state.coupling->accept_coupling_checkpoint(checkpoint));
}

TEST(BoussinesqPlanarALETest, ThermalParticipantFailedCorrectorRestoresExternalInventory)
{
    auto state = make_thermal_case(1.e-3, 1);
    auto participant =
        std::dynamic_pointer_cast<ConstantThermalParticipant>(state.coupling->thermal_step_participant());
    const auto old_energy = coupling_sensible_energy(state);
    EXPECT_THROW(state.coupling->step(), std::runtime_error);
    EXPECT_EQ(participant->commits(), 0);
    EXPECT_DOUBLE_EQ(participant->energy(), 0.);
    EXPECT_NEAR(coupling_sensible_energy(state), old_energy, 1.e-12);
    EXPECT_DOUBLE_EQ(top_elevation(*state.mesh), 1.);
}

TEST(BoussinesqPlanarALETest, ZeroThermalParticipantPreservesDefaultFields)
{
    auto coupled = make_thermal_case(0., 4);
    auto reference = make_thermal_case(0., 4);
    reference.coupling->set_thermal_step_participant(nullptr);
    ASSERT_NO_THROW(coupled.coupling->step());
    ASSERT_NO_THROW(reference.coupling->step());
    for (size_t owned = 0; owned < coupled.mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(owned);
        EXPECT_DOUBLE_EQ(coupled.solver->temperature().value(cell), reference.solver->temperature().value(cell));
        EXPECT_DOUBLE_EQ(coupled.solver->pressure().value(cell), reference.solver->pressure().value(cell));
    }
    EXPECT_DOUBLE_EQ(top_elevation(*coupled.mesh), top_elevation(*reference.mesh));
}

TEST(BoussinesqPlanarALETest, ExternalThermalTemperatureUsesParticipantAndRollsBack)
{
    auto state = make_thermal_case(1.e-3, 8, true);
    auto checkpoint = state.coupling->create_coupling_checkpoint();
    EXPECT_DOUBLE_EQ(state.coupling->free_surface_diagnostics().headspace.temperature, 300.);
    ASSERT_NO_THROW(state.coupling->step());
    EXPECT_DOUBLE_EQ(state.coupling->free_surface_diagnostics().headspace.temperature, 310.);
    EXPECT_DOUBLE_EQ(state.coupling->free_surface_diagnostics().headspace.pressure, 101325.);
    ASSERT_NO_THROW(state.coupling->restore_coupling_checkpoint(checkpoint));
    EXPECT_DOUBLE_EQ(state.coupling->free_surface_diagnostics().headspace.temperature, 300.);
    ASSERT_NO_THROW(state.coupling->step());
    EXPECT_DOUBLE_EQ(state.coupling->free_surface_diagnostics().headspace.temperature, 310.);
    EXPECT_NO_THROW(state.coupling->accept_coupling_checkpoint(checkpoint));
}

/** The external controller shares the core solver and owns its own optional models. */
TEST(MultiphysicsSolverCouplerTest, ConfiguresExternalModelsAndKeepsSolverInstancesIndependent)
{
    auto mesh = make_column();
    auto solver_shared = std::make_shared<Solver>(mesh, planar_boundaries(), time_options(Coupling::PISO),
        SimpleFluid::LinearSolverOptions{}, physical_options());
    auto& solver = *solver_shared;
    SimpleFluid::MultiphysicsSolverCoupler<Pack> solver_coupling(solver_shared);
    auto& coupling = solver_coupling;
    EXPECT_EQ(&coupling.boussinesq_solver(), &solver);
    const auto& observer = std::as_const(solver_coupling);
    EXPECT_EQ(&coupling, &observer);
    EXPECT_FALSE(observer.planar_ale_enabled());
    EXPECT_EQ(observer.find_reacting_gas_model(), nullptr);

    auto& feedback = coupling.configure_material_feedback(material_feedback_options());
    auto& gas = coupling.configure_reacting_gas(gas_options());
    auto& heat = coupling.add_temperature_source("coupler_heat", 0.01);
    coupling.add_prescribed_heat_source().initialize_constant(0.0);
    solver_coupling.initialize_linear_temperature({0.0, 0.0, 1.0}, 300.0, 300.0);
    auto* surface = coupling.configure_free_surface(free_surface_options(25));
    ASSERT_NE(surface, nullptr);
    EXPECT_EQ(solver_coupling.find_material_feedback_model(), &feedback);
    EXPECT_EQ(solver_coupling.find_reacting_gas_model(), &gas);
    EXPECT_EQ(std::as_const(solver_coupling).find_reacting_gas_model(), observer.find_reacting_gas_model());
    EXPECT_EQ(solver.find_temperature_source("coupler_heat"), &heat);
    EXPECT_EQ(solver_coupling.find_free_surface_model(), surface);
    EXPECT_EQ(&solver_coupling.liquid_mass_inventory(), &observer.liquid_mass_inventory());
    EXPECT_EQ(&solver_coupling.planar_ale_diagnostics(), &observer.planar_ale_diagnostics());
    EXPECT_EQ(&solver_coupling.free_surface_history(), &observer.free_surface_history());

    auto other_mesh = make_column();
    auto other_shared = std::make_shared<Solver>(other_mesh, planar_boundaries(), time_options(Coupling::PISO),
        SimpleFluid::LinearSolverOptions{}, physical_options());
    auto& other = *other_shared;
    SimpleFluid::MultiphysicsSolverCoupler<Pack> other_coupling(other_shared);
    EXPECT_EQ(other_coupling.find_reacting_gas_model(), nullptr);
    EXPECT_FALSE(other_coupling.planar_ale_enabled());
    EXPECT_EQ(other.find_temperature_source("coupler_heat"), nullptr);

    EXPECT_TRUE(solver_coupling.remove_reacting_gas_model());
    EXPECT_EQ(observer.find_reacting_gas_model(), nullptr);
    EXPECT_EQ(observer.find_free_surface_model(), nullptr);
    EXPECT_FALSE(observer.planar_ale_enabled());
}

/** Controller lifetime prevents bypass and releases the solver without a reverse call. */
TEST(MultiphysicsSolverCouplerTest, SharedBindingIsExclusiveAndReleasesStandaloneAdvancement)
{
    auto mesh = make_column();
    auto boundaries = planar_boundaries();
    boundaries.pressure["zmax"] = {SimpleFluid::BoundaryConditionType::Neumann, 0.0};
    auto solver_shared = std::make_shared<Solver>(
        mesh, boundaries, time_options(Coupling::PISO), SimpleFluid::LinearSolverOptions{}, physical_options());
    auto& solver = *solver_shared;
    solver.initialize_heated_box(300.0, 300.0);
    {
        SimpleFluid::MultiphysicsSolverCoupler<Pack> coupling(solver_shared);
        EXPECT_THROW(SimpleFluid::MultiphysicsSolverCoupler<Pack> duplicate(solver_shared), std::exception);
        EXPECT_THROW(solver.step(), std::exception);
        EXPECT_EQ(solver.step_index(), 0);
        coupling.step();
        EXPECT_EQ(solver.step_index(), 1);
    }
    EXPECT_NO_THROW(solver.step());
    EXPECT_EQ(solver.step_index(), 2);
    SimpleFluid::MultiphysicsSolverCoupler<Pack> replacement(solver_shared);
    EXPECT_NO_THROW(replacement.step());
    EXPECT_EQ(solver.step_index(), 3);
}

/** Shared ownership keeps the core alive through stepping and checkpoint replay. */
TEST(MultiphysicsSolverCouplerTest, RetainsSolverAfterCallerReleaseAndReleasesItOnDestruction)
{
    auto state = make_case(Coupling::PISO, 0.01, 25, true);
    const std::weak_ptr<Solver> lifetime = state.solver;
    const auto* identity = state.solver.get();
    auto coupling = std::move(state.coupling);
    state.solver.reset();
    ASSERT_FALSE(lifetime.expired());
    EXPECT_EQ(&coupling->boussinesq_solver(), identity);

    auto checkpoint = coupling->create_coupling_checkpoint();
    ASSERT_NO_THROW(coupling->step());
    EXPECT_EQ(coupling->boussinesq_solver().step_index(), 1);
    ASSERT_NO_THROW(coupling->restore_coupling_checkpoint(checkpoint));
    EXPECT_EQ(coupling->boussinesq_solver().step_index(), 0);
    EXPECT_DOUBLE_EQ(coupling->boussinesq_solver().time(), 0.0);
    ASSERT_NO_THROW(coupling->accept_coupling_checkpoint(checkpoint));

    coupling.reset();
    EXPECT_TRUE(lifetime.expired());
}

/** The controller requires a real shared owner instead of a borrowed solver. */
TEST(MultiphysicsSolverCouplerTest, RejectsNullSolverOwnership)
{
    using Coupler = SimpleFluid::MultiphysicsSolverCoupler<Pack>;
    static_assert(std::is_constructible_v<Coupler, std::shared_ptr<Solver>>);
    static_assert(!std::is_constructible_v<Coupler, Solver&>);
    EXPECT_THROW(Coupler(Coupler::solver_pointer{}), std::invalid_argument);
}

/** Disabled optional models preserve independent core flow/heat advancement. */
TEST(MultiphysicsSolverCouplerTest, DisabledControllerMatchesStandaloneSolver)
{
    auto bare_mesh = make_column();
    auto coupled_mesh = make_column();
    auto time = time_options(Coupling::PISO);
    auto material = physical_options();
    SimpleFluid::LinearSolverOptions linear;
    linear.tolerance = 1.e-13;
    auto boundaries = planar_boundaries();
    boundaries.pressure["zmax"] = {SimpleFluid::BoundaryConditionType::Neumann, 0.0};
    Solver bare(bare_mesh, boundaries, time, linear, material);
    auto core_shared = std::make_shared<Solver>(coupled_mesh, boundaries, time, linear, material);
    auto& core = *core_shared;
    SimpleFluid::MultiphysicsSolverCoupler<Pack> coupling(core_shared);
    bare.add_temperature_source("heat", 0.1);
    coupling.add_temperature_source("heat", 0.1);
    bare.initialize_heated_box(300.0, 300.0);
    coupling.initialize_heated_box(300.0, 300.0);
    for (int step = 0; step < 3; ++step)
    {
        bare.step();
        coupling.step();
        expect_primary_restored(core, capture_primary(bare));
        EXPECT_DOUBLE_EQ(core.time(), bare.time());
        EXPECT_EQ(core.step_index(), bare.step_index());
    }
}
