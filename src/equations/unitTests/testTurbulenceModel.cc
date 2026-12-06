/**
 * @file testTurbulenceModel.cc
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Direct runtime tests for two-equation turbulence model ownership.
 * @version 0.1
 * @date 2026-07-21
 *
 * @copyright Copyright (c) 2026
 *
 */

#include <gtest/gtest.h>

#include "solvers/TurbulenceSolveDriver.hh"
#include "solvers/WallDistanceSolveDriver.hh"
#include "geometry/mesh/OrthogonalCartesian3D.hh"
#include "geometry/PlanarALEMeshMotion.hh"
#include "geometry/unitTests/test_mesh_helpers.hh"
#include "geometry/unitTests/test_skewed_prism_mesh_helpers.hh"
#include "utils/testing_environment.hh"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace
{

using Pack = SimpleFluid::DefaultTpetraTypes;
using Mesh = SimpleFluid::MeshHandle<Pack>;
using FieldType = SimpleFluid::CellField<Pack>;
using VectorFieldType = SimpleFluid::VectorCellField<Pack>;
using MaterialType = SimpleFluid::MaterialPropertyFields<Pack>;
using Model = SimpleFluid::TurbulenceModel<Pack>;
using ModelOptions = SimpleFluid::TurbulenceModelOptions;
using ModelType = SimpleFluid::TurbulenceModelType;

using utils_test::KokkosEnvironment;

testing::Environment* const kokkos_environment =
    testing::AddGlobalTestEnvironment(new KokkosEnvironment);

/** @brief Runtime turbulence model and its expected secondary field name. */
struct ModelCase
{
    const char* name;
    ModelType type;
    bool epsilon_family;
    bool requires_wall_distance;
};

constexpr std::array active_models{
    ModelCase{"standardKEpsilon", ModelType::StandardKEpsilon, true, false},
    ModelCase{"RNGKEpsilon", ModelType::RNGKEpsilon, true, false},
    ModelCase{"realizableKEpsilon", ModelType::RealizableKEpsilon, true, false},
    ModelCase{"standardKOmega", ModelType::StandardKOmega, false, false},
    ModelCase{"BSLKOmega", ModelType::BSLKOmega, false, true},
    ModelCase{"SSTKOmega", ModelType::SSTKOmega, false, true}};

constexpr double reference_density = 1000.0;
constexpr double density = 997.0;
constexpr double heat_capacity = 4180.0;
constexpr double molecular_viscosity = 1.5e-3;
constexpr double molecular_conductivity = 0.61;
constexpr double turbulent_prandtl_number = 0.85;

SimpleFluid::SP<Mesh> make_single_cell_mesh()
{
    return SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_single_hex_database());
}

SimpleFluid::SP<Mesh> make_two_cell_mesh()
{
    return SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_two_hex_database());
}

MaterialType make_material(SimpleFluid::SP<const Mesh> mesh)
{
    SimpleFluid::TimeStepperOptions time_options;
    SimpleFluid::BoussinesqModelOptions options;
    options.reference_density = reference_density;
    options.density = density;
    options.specific_heat_capacity = heat_capacity;
    options.dynamic_viscosity = molecular_viscosity;
    options.thermal_conductivity = molecular_conductivity;
    return MaterialType(std::move(mesh), options, time_options);
}

ModelOptions make_model_options(ModelType type)
{
    ModelOptions options;
    options.model = type;
    options.initial_turbulent_kinetic_energy = 0.2;
    options.initial_dissipation_rate = 0.05;
    options.initial_specific_dissipation_rate = 2.0;
    options.min_turbulent_kinetic_energy = 1.0e-10;
    options.min_dissipation_rate = 2.0e-10;
    options.min_specific_dissipation_rate = 3.0e-10;
    options.turbulent_prandtl_number = turbulent_prandtl_number;
    if (type == ModelType::BSLKOmega || type == ModelType::SSTKOmega)
    {
        options.initial_wall_distance = 0.25;
    }
    return options;
}

/** @brief Native FieldStored turbulence advances without a legacy mesh. */
TEST(TurbulenceModelTest, AdvancesStandardKEpsilonOnNativeMeshHandle)
{
    using NativeMesh = SimpleFluid::MeshHandle<Pack>;
    using NativeTraits = SimpleFluid::MeshFieldTraits<Pack, NativeMesh>;
    using NativeMaterial = SimpleFluid::MaterialPropertyFields<Pack, NativeMesh>;
    using NativeModel = SimpleFluid::TurbulenceModel<Pack, NativeMesh>;

    auto cartesian = std::make_shared<
        SimpleFluid::Meshes::OrthogonalCartesian3D>(
        SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{
            {0.0, 0.5, 1.0},
            {0.0, 1.0},
            {0.0, 1.0}}});
    SimpleFluid::SP<const NativeMesh> mesh =
        std::make_shared<NativeMesh>(cartesian);

    SimpleFluid::BoundaryConditionSet boundary_conditions;
    SimpleFluid::TimeStepperOptions time_options;
    SimpleFluid::BoussinesqModelOptions material_options;
    material_options.reference_density = reference_density;
    material_options.density = density;
    material_options.specific_heat_capacity = heat_capacity;
    material_options.dynamic_viscosity = molecular_viscosity;
    material_options.thermal_conductivity = molecular_conductivity;
    NativeMaterial material(mesh, material_options, time_options);

    NativeModel model(mesh, boundary_conditions);
    SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;
    model_driver.configure(model,
        make_model_options(ModelType::StandardKEpsilon), material,
        reference_density);

    typename NativeTraits::vector_cell_type velocity(mesh, "velocity");
    typename NativeTraits::scalar_face_type face_fluxes(
        mesh, 0.0, "projected_face_fluxes");
    const auto velocity_boundary_cache =
        SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
            mesh, boundary_conditions);

    const auto summary = model_driver.advance(model,
        velocity, face_fluxes, velocity_boundary_cache, 0.1, material,
        reference_density,
        SimpleFluid::FVM::NonOrthogonalTreatment::Explicit);

    EXPECT_TRUE(summary.converged);
    EXPECT_EQ(summary.solves, 2);
    auto diagnostic = model_driver.evaluate_diagnostics(model, velocity, face_fluxes, velocity_boundary_cache,
        0.1, material, reference_density, SimpleFluid::FVM::NonOrthogonalTreatment::Explicit);
    EXPECT_EQ(diagnostic.k.pde.included_count, mesh->num_owned_cells());
    EXPECT_TRUE(std::isfinite(diagnostic.k.pde.dimensionless));
    EXPECT_EQ(diagnostic.model->turbulent_kinetic_energy().mesh_ptr().get(), mesh.get());

    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid = static_cast<Pack::local_ordinal_type>(owned);
        EXPECT_TRUE(std::isfinite(
            model.turbulent_kinetic_energy().value(cell_lid)));
        EXPECT_GT(model.turbulent_kinetic_energy().value(cell_lid), 0.0);
        EXPECT_TRUE(std::isfinite(
            model.turbulent_kinematic_viscosity().value(cell_lid)));
    }
}

/** @brief Verifies null-mesh rejection before boundary-cache construction. */
TEST(TurbulenceModelTest, RejectsNullMeshBeforeBuildingBoundaryCaches)
{
    SimpleFluid::BoundaryConditionSet boundary_conditions;
    EXPECT_THROW((Model(SimpleFluid::SP<const Mesh>{}, boundary_conditions)),
                 std::invalid_argument);
}

/** @brief Verifies closure configuration, family fields, and clean model disabling. */
TEST(TurbulenceModelTest, ConfiguresEveryClosureExposesFamilyFieldsAndDisablesCleanly)
{
    auto mesh = make_single_cell_mesh();
    auto material = make_material(mesh);
    SimpleFluid::BoundaryConditionSet boundary_conditions;
    Model model(mesh, boundary_conditions);
    SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;

    EXPECT_FALSE(model.enabled());
    EXPECT_EQ(model.type(), ModelType::Laminar);
    EXPECT_TRUE(model.output_fields().empty());
    EXPECT_EQ(model.dissipation_rate(), nullptr);
    EXPECT_EQ(model.specific_dissipation_rate(), nullptr);
    EXPECT_THROW(static_cast<void>(model.turbulent_kinetic_energy()), std::logic_error);
    EXPECT_FALSE(model.disable());

    for (const auto& entry : active_models)
    {
        SCOPED_TRACE(entry.name);
        model_driver.configure(model, make_model_options(entry.type), material, reference_density);

        ASSERT_TRUE(model.enabled());
        EXPECT_EQ(model.type(), entry.type);
        EXPECT_EQ(model.options().model, entry.type);
        EXPECT_EQ(model.options().initial_wall_distance.has_value(), entry.requires_wall_distance);
        EXPECT_DOUBLE_EQ(model.turbulent_kinetic_energy().value(0), 0.2);

        const auto* epsilon = model.dissipation_rate();
        const auto* omega = model.specific_dissipation_rate();
        if (entry.epsilon_family)
        {
            ASSERT_NE(epsilon, nullptr);
            EXPECT_EQ(omega, nullptr);
            EXPECT_DOUBLE_EQ(epsilon->value(0), 0.05);
        }
        else
        {
            EXPECT_EQ(epsilon, nullptr);
            ASSERT_NE(omega, nullptr);
            EXPECT_DOUBLE_EQ(omega->value(0), 2.0);
        }

        const auto& output = model.output_fields();
        ASSERT_EQ(output.size(), entry.requires_wall_distance ? 6U : 5U);
        EXPECT_EQ(output.at("k"), &model.turbulent_kinetic_energy());
        EXPECT_EQ(output.at(entry.epsilon_family ? "epsilon" : "omega"),
                  entry.epsilon_family ? epsilon : omega);
        EXPECT_EQ(output.at("nu_t"), &model.turbulent_kinematic_viscosity());
        EXPECT_EQ(output.at("mu_eff"), &model.effective_dynamic_viscosity());
        EXPECT_EQ(output.at("lambda_eff"), &model.effective_thermal_conductivity());
        EXPECT_EQ(output.count(entry.epsilon_family ? "omega" : "epsilon"), 0U);
        if (entry.requires_wall_distance)
        {
            ASSERT_NE(model.wall_distance(), nullptr);
            EXPECT_EQ(output.at("wall_distance"), model.wall_distance());
        }
        else
        {
            EXPECT_EQ(model.wall_distance(), nullptr);
            EXPECT_EQ(output.count("wall_distance"), 0U);
        }
    }

    EXPECT_TRUE(model.disable());
    EXPECT_FALSE(model.enabled());
    EXPECT_EQ(model.type(), ModelType::Laminar);
    EXPECT_TRUE(model.output_fields().empty());
    EXPECT_EQ(model.dissipation_rate(), nullptr);
    EXPECT_EQ(model.specific_dissipation_rate(), nullptr);
    EXPECT_THROW(static_cast<void>(model.turbulent_kinetic_energy()), std::logic_error);
    EXPECT_FALSE(model.disable());
}

/** @brief Verifies positive eddy viscosity and effective properties for every closure. */
TEST(TurbulenceModelTest, EveryClosureInitializesPositiveEddyViscosityAndEffectiveProperties)
{
    auto mesh = make_single_cell_mesh();
    auto material = make_material(mesh);
    SimpleFluid::BoundaryConditionSet boundary_conditions;
    Model model(mesh, boundary_conditions);
    SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;

    for (const auto& entry : active_models)
    {
        SCOPED_TRACE(entry.name);
        for (const auto scheme : {SimpleFluid::FVM::CellGradientScheme::LeastSquares,
                 SimpleFluid::FVM::CellGradientScheme::GaussLinear,
                 SimpleFluid::FVM::CellGradientScheme::LeastSquares})
        {
            auto options = make_model_options(entry.type);
            options.gradient_scheme = scheme;
            model_driver.configure(model, options, material, reference_density);

            const auto nu_t = model.turbulent_kinematic_viscosity().value(0);
            ASSERT_TRUE(std::isfinite(nu_t));
            EXPECT_GT(nu_t, 0.0);

            const auto expected_dynamic_viscosity =
                material.dynamic_viscosity.value(0) + reference_density * nu_t;
            const auto expected_thermal_conductivity =
                material.thermal_conductivity.value(0) + material.density.value(0) *
                                                             material.specific_heat_capacity.value(0) *
                                                             nu_t / options.turbulent_prandtl_number;
            EXPECT_DOUBLE_EQ(model.effective_dynamic_viscosity().value(0), expected_dynamic_viscosity);
            EXPECT_DOUBLE_EQ(model.effective_thermal_conductivity().value(0),
                             expected_thermal_conductivity);
            EXPECT_GT(model.effective_dynamic_viscosity().value(0),
                      material.dynamic_viscosity.value(0));
            EXPECT_GT(model.effective_thermal_conductivity().value(0),
                      material.thermal_conductivity.value(0));
        }
    }
}

/** @brief State-owned Gauss geometry follows motion and rollback without reconfiguration. */
TEST(TurbulenceModelTest, GaussRestartGradientsRefreshAfterMotionAndRollback)
{
    using Handle = SimpleFluid::MeshHandle<Pack>;
    using NativeModel = SimpleFluid::TurbulenceModel<Pack, Handle>;
    auto mesh = std::make_shared<Handle>(std::make_shared<SimpleFluid::Meshes::OrthogonalCartesian3D>(
        SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{{0, .5, 1}, {0, .5, 1}, {0, .5, 1}}}));
    SimpleFluid::BoussinesqModelOptions material_options;
    material_options.reference_density = reference_density;
    material_options.density = density;
    material_options.specific_heat_capacity = heat_capacity;
    material_options.dynamic_viscosity = molecular_viscosity;
    material_options.thermal_conductivity = molecular_conductivity;
    NativeModel::material_type material(mesh, material_options, SimpleFluid::TimeStepperOptions{});
    SimpleFluid::BoundaryConditionSet boundaries;
    NativeModel model(mesh, boundaries);
    SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;
    auto options = make_model_options(ModelType::SSTKOmega);
    options.gradient_scheme = SimpleFluid::FVM::CellGradientScheme::GaussLinear;
    model_driver.configure(model, options, material, reference_density);
    NativeModel::field_type k(mesh, "restart_k"), omega(mesh, "restart_omega"), nu_t(mesh, .012, "restart_nu_t");
    NativeModel::velocity_field_type velocity(mesh, "restart_velocity"), expected(mesh, "expected_gradient");
    SimpleFluid::PlanarALEMeshMotion<Pack> motion(mesh);
    const auto check = [&]
    {
        for (size_t cell = 0; cell < mesh->num_owned_cells(); ++cell)
        {
            const auto center = mesh->cell_centroid(cell);
            k.set_owned_value(cell, .2 + .3 * center.z * center.z);
            omega.set_owned_value(cell, 2. + center.z);
        }
        k.sync_ghosts();
        omega.sync_ghosts();
        model.restore_transported_state(k, omega, nu_t, velocity, material, reference_density);
        SimpleFluid::FVM::gauss_linear_cell_gradient(k, expected);
        const auto actual = model.turbulent_kinetic_energy_gradient().owned_read_view();
        const auto reference = expected.owned_read_view();
        for (size_t cell = 0; cell < mesh->num_owned_cells(); ++cell)
            for (size_t component = 0; component < 3; ++component)
                EXPECT_EQ(actual(cell, component), reference(cell, component));
    };
    check();
    motion.begin_trial(1.3, .2);
    motion.accept_trial();
    check();
    motion.begin_trial(.8, .2);
    check();
    motion.rollback_trial();
    check();
}

/** @brief Verifies restart publication and dependent-property reconstruction. */
TEST(TurbulenceModelTest, RestoresTransportedStateTransactionally)
{
    auto mesh = make_single_cell_mesh();
    auto material = make_material(mesh);
    SimpleFluid::BoundaryConditionSet boundary_conditions;
    Model model(mesh, boundary_conditions);
    SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;
    const auto options =
        make_model_options(ModelType::StandardKEpsilon);
    model_driver.configure(model, options, material, reference_density);

    FieldType k(mesh, 0.4, "restart_k");
    FieldType epsilon(mesh, 0.08, "restart_epsilon");
    FieldType nu_t(mesh, 0.012, "restart_nu_t");
    VectorFieldType velocity(
        mesh, VectorFieldType::vec_type{0.5, -0.25, 0.1},
        "restart_velocity");
    model.restore_transported_state(
        k, epsilon, nu_t, velocity, material,
        reference_density);

    EXPECT_DOUBLE_EQ(
        model.turbulent_kinetic_energy().value(0), 0.4);
    ASSERT_NE(model.dissipation_rate(), nullptr);
    EXPECT_DOUBLE_EQ(
        model.dissipation_rate()->value(0), 0.08);
    EXPECT_DOUBLE_EQ(
        model.turbulent_kinematic_viscosity().value(0), 0.012);
    EXPECT_DOUBLE_EQ(
        model.effective_dynamic_viscosity().value(0),
        molecular_viscosity + reference_density * 0.012);
    EXPECT_DOUBLE_EQ(
        model.effective_thermal_conductivity().value(0),
        molecular_conductivity
      + density * heat_capacity * 0.012
            / turbulent_prandtl_number);

    FieldType invalid_k(mesh, -1.0, "invalid_restart_k");
    EXPECT_THROW(
        model.restore_transported_state(
            invalid_k, epsilon, nu_t, velocity, material,
            reference_density),
        std::invalid_argument);
    EXPECT_DOUBLE_EQ(
        model.turbulent_kinetic_energy().value(0), 0.4);
}

/** @brief Verifies configuration rollback after effective-property overflow. */
TEST(TurbulenceModelTest, ConfigureRejectsEffectivePropertyOverflowAndPreservesActiveModel)
{
    auto mesh = make_single_cell_mesh();
    auto material = make_material(mesh);
    SimpleFluid::BoundaryConditionSet boundary_conditions;
    Model model(mesh, boundary_conditions);
    SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;

    const auto active_options = make_model_options(ModelType::StandardKEpsilon);
    model_driver.configure(model, active_options, material, reference_density);

    const auto* const active_k = &model.turbulent_kinetic_energy();
    const auto* const active_epsilon = model.dissipation_rate();
    ASSERT_NE(active_epsilon, nullptr);
    const auto initial_k = active_k->value(0);
    const auto initial_epsilon = active_epsilon->value(0);
    const auto initial_mu_eff = model.effective_dynamic_viscosity().value(0);
    const auto initial_lambda_eff = model.effective_thermal_conductivity().value(0);

    auto overflowing_options = make_model_options(ModelType::RNGKEpsilon);
    overflowing_options.initial_turbulent_kinetic_energy = 10.0;
    overflowing_options.initial_dissipation_rate = 1.0e-3;
    EXPECT_ANY_THROW(
        model_driver.configure(model, overflowing_options, material, std::numeric_limits<double>::max()));

    EXPECT_TRUE(model.enabled());
    EXPECT_EQ(model.type(), ModelType::StandardKEpsilon);
    EXPECT_EQ(model.options().model, ModelType::StandardKEpsilon);
    EXPECT_DOUBLE_EQ(model.options().initial_turbulent_kinetic_energy,
                     active_options.initial_turbulent_kinetic_energy);
    EXPECT_EQ(&model.turbulent_kinetic_energy(), active_k);
    EXPECT_EQ(model.dissipation_rate(), active_epsilon);
    EXPECT_DOUBLE_EQ(model.turbulent_kinetic_energy().value(0), initial_k);
    ASSERT_NE(model.dissipation_rate(), nullptr);
    EXPECT_DOUBLE_EQ(model.dissipation_rate()->value(0), initial_epsilon);
    EXPECT_DOUBLE_EQ(model.effective_dynamic_viscosity().value(0), initial_mu_eff);
    EXPECT_DOUBLE_EQ(model.effective_thermal_conductivity().value(0), initial_lambda_eff);
}

/** @brief Verifies rejection of unsafe active scalar boundary data. */
TEST(TurbulenceModelTest, ConfigureRejectsUnsafeActiveScalarBoundaryData)
{
    const auto expect_rejected =
        [](const SimpleFluid::BoundaryConditionSet& boundaries)
    {
        auto mesh = make_single_cell_mesh();
        auto material = make_material(mesh);
        Model model(mesh, boundaries);
        SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;
        EXPECT_THROW(
            model_driver.configure(model,
                make_model_options(ModelType::StandardKEpsilon),
                material,
                reference_density),
            std::invalid_argument);
        EXPECT_FALSE(model.enabled());
    };

    SimpleFluid::BoundaryConditionSet non_finite_k;
    non_finite_k.turbulence.turbulent_kinetic_energy["xmin"] = {
        SimpleFluid::BoundaryConditionType::Dirichlet,
        std::numeric_limits<double>::quiet_NaN()};
    expect_rejected(non_finite_k);

    SimpleFluid::BoundaryConditionSet below_floor_k;
    below_floor_k.turbulence.turbulent_kinetic_energy["xmin"] = {
        SimpleFluid::BoundaryConditionType::Dirichlet, 0.0};
    expect_rejected(below_floor_k);

    SimpleFluid::BoundaryConditionSet below_floor_epsilon;
    below_floor_epsilon.turbulence.dissipation_rate["xmin"] = {
        SimpleFluid::BoundaryConditionType::Dirichlet, 0.0};
    expect_rejected(below_floor_epsilon);
}

/** @brief Verifies atomic rejection of effective-property overflow during refresh. */
TEST(TurbulenceModelTest, RefreshRejectsEffectivePropertyOverflowWithoutPartialPublication)
{
    auto mesh = make_two_cell_mesh();
    ASSERT_EQ(mesh->num_owned_cells(), 2U);
    auto material = make_material(mesh);
    SimpleFluid::BoundaryConditionSet boundary_conditions;
    Model model(mesh, boundary_conditions);
    SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;
    model_driver.configure(model, make_model_options(ModelType::StandardKEpsilon), material, reference_density);

    std::array<double, 2> initial_mu_eff{};
    std::array<double, 2> initial_lambda_eff{};
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid = static_cast<Mesh::local_ordinal_type>(owned);
        initial_mu_eff[owned] = model.effective_dynamic_viscosity().value(cell_lid);
        initial_lambda_eff[owned] = model.effective_thermal_conductivity().value(cell_lid);
    }

    material.dynamic_viscosity.set_owned_value(0, 2.0 * molecular_viscosity);
    material.thermal_conductivity.set_owned_value(0, 2.0 * molecular_conductivity);
    material.specific_heat_capacity.set_owned_value(1, std::numeric_limits<double>::max());
    material.dynamic_viscosity.sync_ghosts();
    material.thermal_conductivity.sync_ghosts();
    material.specific_heat_capacity.sync_ghosts();

    EXPECT_ANY_THROW(model.refresh_effective_properties(material, reference_density));

    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid = static_cast<Mesh::local_ordinal_type>(owned);
        EXPECT_DOUBLE_EQ(model.effective_dynamic_viscosity().value(cell_lid),
                         initial_mu_eff[owned]);
        EXPECT_DOUBLE_EQ(model.effective_thermal_conductivity().value(cell_lid),
                         initial_lambda_eff[owned]);
    }
}

/** @brief Verifies configured and replacement wall-distance validation for BSL and SST. */
TEST(TurbulenceModelTest, BSLAndSSTValidateConfiguredAndReplacementWallDistance)
{
    const std::array menter_models{ModelType::BSLKOmega, ModelType::SSTKOmega};
    const std::array invalid_distances{0.0, -0.1, std::numeric_limits<double>::infinity(),
                                       std::numeric_limits<double>::quiet_NaN()};

    for (const auto type : menter_models)
    {
        SCOPED_TRACE(SimpleFluid::to_string(type));
        auto mesh = make_single_cell_mesh();
        auto other_mesh = make_single_cell_mesh();
        auto material = make_material(mesh);
        SimpleFluid::BoundaryConditionSet boundary_conditions;
        Model model(mesh, boundary_conditions);
        SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;

        auto missing_distance = make_model_options(type);
        missing_distance.initial_wall_distance.reset();
        EXPECT_THROW(model_driver.configure(model, missing_distance, material, reference_density),
                     std::invalid_argument);

        for (const auto distance : invalid_distances)
        {
            auto invalid_options = make_model_options(type);
            invalid_options.initial_wall_distance = distance;
            EXPECT_THROW(model_driver.configure(model, invalid_options, material, reference_density),
                         std::invalid_argument);
        }

        model_driver.configure(model, make_model_options(type), material, reference_density);
        FieldType valid_distance(mesh, 0.125, "wall_distance");
        EXPECT_NO_THROW(model.set_wall_distance(
            valid_distance, material, reference_density));

        for (const auto distance : invalid_distances)
        {
            FieldType invalid_distance(mesh, distance, "invalid_wall_distance");
            EXPECT_THROW(
                model.set_wall_distance(
                    invalid_distance, material, reference_density),
                std::invalid_argument);
        }

        FieldType wrong_mesh_distance(other_mesh, 0.125, "wrong_mesh_wall_distance");
        EXPECT_THROW(
            model.set_wall_distance(
                wrong_mesh_distance, material, reference_density),
            std::invalid_argument);
        EXPECT_NO_THROW(model.set_wall_distance(
            valid_distance, material, reference_density));
    }
}

/**
 * @brief Verifies an SST distance replacement immediately refreshes accepted momentum data.
 */
TEST(TurbulenceModelTest, SetWallDistanceTransactionallyRefreshesSSTDerivedProperties)
{
    auto mesh = make_two_cell_mesh();
    auto other_mesh = make_two_cell_mesh();
    auto material = make_material(mesh);
    SimpleFluid::BoundaryConditionSet boundary_conditions;
    boundary_conditions.velocity["xmin"] = {
        SimpleFluid::BoundaryConditionType::Dirichlet,
        {0.0, 0.0, 0.0}};
    boundary_conditions.velocity["xmax"] = {
        SimpleFluid::BoundaryConditionType::Dirichlet,
        {0.0, 200.0, 0.0}};

    auto options = make_model_options(ModelType::SSTKOmega);
    options.initial_wall_distance = 1.0e6;
    Model model(mesh, boundary_conditions);
    SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;
    model_driver.configure(model, options, material, reference_density);

    VectorFieldType velocity(mesh, "velocity");
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid =
            static_cast<Mesh::local_ordinal_type>(owned);
        const auto x = mesh->cell_centroid(cell_lid).x;
        velocity.set_owned_value(
            cell_lid, {0.0, 100.0 * x, 0.0});
    }
    velocity.sync_ghosts();
    const auto velocity_boundary_cache =
        SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
            mesh, boundary_conditions);
    SimpleFluid::FaceField<Pack> zero_fluxes(
        mesh, 0.0, "projected_face_fluxes");
    const auto summary = model_driver.advance(model,
        velocity, zero_fluxes, velocity_boundary_cache, 1.0e-8,
        material, reference_density,
        SimpleFluid::FVM::NonOrthogonalTreatment::Explicit);
    ASSERT_TRUE(summary.converged);
    ASSERT_NE(model.specific_dissipation_rate(), nullptr);
    ASSERT_NE(model.wall_distance(), nullptr);

    std::array<double, 2> accepted_k{};
    std::array<double, 2> accepted_omega{};
    std::array<double, 2> old_nu_t{};
    std::array<double, 2> old_mu_eff{};
    std::array<double, 2> old_lambda_eff{};
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid =
            static_cast<Mesh::local_ordinal_type>(owned);
        accepted_k[owned] =
            model.turbulent_kinetic_energy().value(cell_lid);
        accepted_omega[owned] =
            model.specific_dissipation_rate()->value(cell_lid);
        old_nu_t[owned] =
            model.turbulent_kinematic_viscosity().value(cell_lid);
        old_mu_eff[owned] =
            model.effective_dynamic_viscosity().value(cell_lid);
        old_lambda_eff[owned] =
            model.effective_thermal_conductivity().value(cell_lid);
    }

    FieldType near_wall_distance(
        mesh, 0.01, "near_wall_distance");
    model.set_wall_distance(
        near_wall_distance, material, reference_density);

    bool limiter_changed = false;
    bool effective_properties_changed = false;
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid =
            static_cast<Mesh::local_ordinal_type>(owned);
        const auto nu_t =
            model.turbulent_kinematic_viscosity().value(cell_lid);
        limiter_changed =
            limiter_changed || nu_t != old_nu_t[owned];
        if (nu_t != old_nu_t[owned])
        {
            EXPECT_NE(
                model.effective_dynamic_viscosity().value(cell_lid),
                old_mu_eff[owned]);
            EXPECT_NE(
                model.effective_thermal_conductivity().value(cell_lid),
                old_lambda_eff[owned]);
            effective_properties_changed = true;
        }
        EXPECT_DOUBLE_EQ(
            model.turbulent_kinetic_energy().value(cell_lid),
            accepted_k[owned]);
        EXPECT_DOUBLE_EQ(
            model.specific_dissipation_rate()->value(cell_lid),
            accepted_omega[owned]);
        EXPECT_DOUBLE_EQ(
            model.wall_distance()->value(cell_lid), 0.01);
        EXPECT_DOUBLE_EQ(
            model.effective_dynamic_viscosity().value(cell_lid),
            material.dynamic_viscosity.value(cell_lid)
                + reference_density * nu_t);
        EXPECT_DOUBLE_EQ(
            model.effective_thermal_conductivity().value(cell_lid),
            material.thermal_conductivity.value(cell_lid)
                + material.density.value(cell_lid)
                      * material.specific_heat_capacity.value(cell_lid)
                      * nu_t / options.turbulent_prandtl_number);
    }
    EXPECT_TRUE(limiter_changed);
    EXPECT_TRUE(effective_properties_changed);

    std::array<double, 2> committed_distance{};
    std::array<double, 2> committed_nu_t{};
    std::array<double, 2> committed_mu_eff{};
    std::array<double, 2> committed_lambda_eff{};
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid =
            static_cast<Mesh::local_ordinal_type>(owned);
        committed_distance[owned] =
            model.wall_distance()->value(cell_lid);
        committed_nu_t[owned] =
            model.turbulent_kinematic_viscosity().value(cell_lid);
        committed_mu_eff[owned] =
            model.effective_dynamic_viscosity().value(cell_lid);
        committed_lambda_eff[owned] =
            model.effective_thermal_conductivity().value(cell_lid);
    }

    auto overflow_material = make_material(mesh);
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        overflow_material.specific_heat_capacity.set_owned_value(
            static_cast<Mesh::local_ordinal_type>(owned),
            std::numeric_limits<double>::max());
    }
    overflow_material.specific_heat_capacity.sync_ghosts();
    FieldType rejected_distance(
        mesh, 0.02, "rejected_distance");
    EXPECT_THROW(
        model.set_wall_distance(
            rejected_distance, overflow_material, reference_density),
        std::overflow_error);

    FieldType non_positive_distance(
        mesh, 0.0, "non_positive_distance");
    EXPECT_THROW(
        model.set_wall_distance(
            non_positive_distance, material, reference_density),
        std::invalid_argument);
    FieldType wrong_mesh_distance(
        other_mesh, 0.02, "wrong_mesh_distance");
    EXPECT_THROW(
        model.set_wall_distance(
            wrong_mesh_distance, material, reference_density),
        std::invalid_argument);
    auto wrong_mesh_material = make_material(other_mesh);
    EXPECT_THROW(
        model.set_wall_distance(
            rejected_distance, wrong_mesh_material, reference_density),
        std::invalid_argument);
    EXPECT_THROW(
        model.set_wall_distance(
            rejected_distance, material, -reference_density),
        std::invalid_argument);

    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid =
            static_cast<Mesh::local_ordinal_type>(owned);
        EXPECT_DOUBLE_EQ(
            model.wall_distance()->value(cell_lid),
            committed_distance[owned]);
        EXPECT_DOUBLE_EQ(
            model.turbulent_kinematic_viscosity().value(cell_lid),
            committed_nu_t[owned]);
        EXPECT_DOUBLE_EQ(
            model.effective_dynamic_viscosity().value(cell_lid),
            committed_mu_eff[owned]);
        EXPECT_DOUBLE_EQ(
            model.effective_thermal_conductivity().value(cell_lid),
            committed_lambda_eff[owned]);
        EXPECT_DOUBLE_EQ(
            model.turbulent_kinetic_energy().value(cell_lid),
            accepted_k[owned]);
        EXPECT_DOUBLE_EQ(
            model.specific_dissipation_rate()->value(cell_lid),
            accepted_omega[owned]);
    }
}

/**
 * @brief Automatic SST distance immediately initializes its momentum properties.
 */
TEST(TurbulenceModelTest, AutomaticWallDistanceImmediatelyInitializesSSTDerivedProperties)
{
    auto mesh = make_single_cell_mesh();
    auto material = make_material(mesh);
    SimpleFluid::BoundaryConditionSet boundary_conditions;
    boundary_conditions.velocity["xmin"] = {
        SimpleFluid::BoundaryConditionType::NoSlip, {}};
    boundary_conditions.velocity["xmax"] = {
        SimpleFluid::BoundaryConditionType::Dirichlet,
        {0.0, 1.0, 0.0}};

    auto automatic_options =
        make_model_options(ModelType::SSTKOmega);
    automatic_options.initial_turbulent_kinetic_energy = 1.0e-8;
    automatic_options.initial_specific_dissipation_rate = 0.01;
    automatic_options.initial_wall_distance.reset();
    automatic_options.wall_distance_equation.linear_solver.tolerance =
        1.0e-13;
    automatic_options.wall_distance_equation.linear_solver.max_iterations =
        500;

    Model automatic_model(mesh, boundary_conditions);
    SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(automatic_model)::mesh_type> automatic_model_driver;
    ASSERT_NO_THROW(
        automatic_model_driver.configure(automatic_model,
            automatic_options, material, reference_density));
    ASSERT_NE(automatic_model.wall_distance(), nullptr);

    FieldType automatic_distance(mesh, "automatic_wall_distance_copy");
    automatic_distance.owned_data().update(
        1.0, automatic_model.wall_distance()->owned_data(), 0.0);
    automatic_distance.sync_ghosts();

    auto explicit_options = automatic_options;
    explicit_options.initial_wall_distance = 1.0e6;
    Model explicit_model(mesh, boundary_conditions);
    SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(explicit_model)::mesh_type> explicit_model_driver;
    ASSERT_NO_THROW(
        explicit_model_driver.configure(explicit_model,
            explicit_options, material, reference_density));
    const auto placeholder_nu_t =
        explicit_model.turbulent_kinematic_viscosity().value(0);
    ASSERT_NO_THROW(
        explicit_model.set_wall_distance(
            automatic_distance, material, reference_density));

    const auto automatic_nu_t =
        automatic_model.turbulent_kinematic_viscosity().value(0);
    const auto refreshed_nu_t =
        explicit_model.turbulent_kinematic_viscosity().value(0);
    EXPECT_LT(
        automatic_nu_t,
        automatic_options.initial_turbulent_kinetic_energy
            / automatic_options.initial_specific_dissipation_rate);
    EXPECT_NE(placeholder_nu_t, refreshed_nu_t);
    EXPECT_DOUBLE_EQ(automatic_nu_t, refreshed_nu_t);

    const auto expected_dynamic_viscosity =
        material.dynamic_viscosity.value(0)
        + reference_density * automatic_nu_t;
    const auto expected_thermal_conductivity =
        material.thermal_conductivity.value(0)
        + material.density.value(0)
              * material.specific_heat_capacity.value(0)
              * automatic_nu_t
              / automatic_options.turbulent_prandtl_number;
    EXPECT_DOUBLE_EQ(
        automatic_model.effective_dynamic_viscosity().value(0),
        expected_dynamic_viscosity);
    EXPECT_DOUBLE_EQ(
        automatic_model.effective_thermal_conductivity().value(0),
        expected_thermal_conductivity);
    EXPECT_DOUBLE_EQ(
        automatic_model.effective_dynamic_viscosity().value(0),
        explicit_model.effective_dynamic_viscosity().value(0));
    EXPECT_DOUBLE_EQ(
        automatic_model.effective_thermal_conductivity().value(0),
        explicit_model.effective_thermal_conductivity().value(0));
}

/**
 * @brief SST refresh immediately applies unsaturated F2 viscosity changes atomically.
 */
TEST(TurbulenceModelTest, RefreshTransactionallyRecomputesSSTEddyViscosity)
{
    auto mesh = make_single_cell_mesh();
    auto material = make_material(mesh);
    SimpleFluid::BoundaryConditionSet boundary_conditions;
    boundary_conditions.velocity["xmin"] = {
        SimpleFluid::BoundaryConditionType::NoSlip, {}};
    boundary_conditions.velocity["xmax"] = {
        SimpleFluid::BoundaryConditionType::Dirichlet,
        {0.0, 1.0, 0.0}};

    auto options = make_model_options(ModelType::SSTKOmega);
    options.initial_turbulent_kinetic_energy = 1.0e-8;
    options.initial_specific_dissipation_rate = 0.01;
    options.initial_wall_distance = 0.5;
    Model model(mesh, boundary_conditions);
    SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;
    model_driver.configure(model, options, material, reference_density);

    const auto initial_nu_t =
        model.turbulent_kinematic_viscosity().value(0);
    material.dynamic_viscosity.set_owned_value(
        0, 2.0 * molecular_viscosity);
    material.dynamic_viscosity.sync_ghosts();
    ASSERT_NO_THROW(
        model.refresh_effective_properties(
            material, reference_density));

    const auto refreshed_nu_t =
        model.turbulent_kinematic_viscosity().value(0);
    const SimpleFluid::MenterKOmegaInvariants invariants{
        2.0 * molecular_viscosity / reference_density,
        0.5, 0.0, 1.0};
    const SimpleFluid::SSTKOmegaEquation closure;
    const auto f2 = closure.blending_function_2(
        {options.initial_turbulent_kinetic_energy,
         options.initial_specific_dissipation_rate},
        invariants);
    ASSERT_GT(f2, 0.0);
    ASSERT_LT(f2, 0.99);
    EXPECT_LT(refreshed_nu_t, initial_nu_t);
    EXPECT_NEAR(
        refreshed_nu_t,
        closure.turbulent_kinematic_viscosity(
            {options.initial_turbulent_kinetic_energy,
             options.initial_specific_dissipation_rate},
            invariants),
        1.0e-18);
    EXPECT_DOUBLE_EQ(
        model.effective_dynamic_viscosity().value(0),
        2.0 * molecular_viscosity
            + reference_density * refreshed_nu_t);
    EXPECT_DOUBLE_EQ(
        model.effective_thermal_conductivity().value(0),
        molecular_conductivity
            + density * heat_capacity * refreshed_nu_t
                  / options.turbulent_prandtl_number);

    const auto accepted_nu_t = refreshed_nu_t;
    const auto accepted_mu_eff =
        model.effective_dynamic_viscosity().value(0);
    const auto accepted_lambda_eff =
        model.effective_thermal_conductivity().value(0);
    auto rejected_material = make_material(mesh);
    rejected_material.dynamic_viscosity.set_owned_value(
        0, 3.0 * molecular_viscosity);
    rejected_material.specific_heat_capacity.set_owned_value(
        0, std::numeric_limits<double>::max());
    rejected_material.dynamic_viscosity.sync_ghosts();
    rejected_material.specific_heat_capacity.sync_ghosts();

    EXPECT_THROW(
        model.refresh_effective_properties(
            rejected_material, reference_density),
        std::overflow_error);
    EXPECT_DOUBLE_EQ(
        model.turbulent_kinematic_viscosity().value(0),
        accepted_nu_t);
    EXPECT_DOUBLE_EQ(
        model.effective_dynamic_viscosity().value(0),
        accepted_mu_eff);
    EXPECT_DOUBLE_EQ(
        model.effective_thermal_conductivity().value(0),
        accepted_lambda_eff);
}

/**
 * @brief Verifies wall-distance replacement rejects inactive and non-Menter closures.
 */
TEST(TurbulenceModelTest, SetWallDistanceRejectsDisabledAndNonMenterModelsWithoutMutation)
{
    auto mesh = make_single_cell_mesh();
    auto material = make_material(mesh);
    SimpleFluid::BoundaryConditionSet boundary_conditions;
    Model model(mesh, boundary_conditions);
    SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;
    FieldType distance(mesh, 0.25, "wall_distance");

    EXPECT_THROW(
        model.set_wall_distance(
            distance, material, reference_density),
        std::logic_error);

    model_driver.configure(model,
        make_model_options(ModelType::StandardKEpsilon), material,
        reference_density);
    ASSERT_NE(model.dissipation_rate(), nullptr);
    const auto accepted_k =
        model.turbulent_kinetic_energy().value(0);
    const auto accepted_epsilon =
        model.dissipation_rate()->value(0);
    const auto accepted_nu_t =
        model.turbulent_kinematic_viscosity().value(0);
    const auto accepted_mu_eff =
        model.effective_dynamic_viscosity().value(0);
    const auto accepted_lambda_eff =
        model.effective_thermal_conductivity().value(0);

    EXPECT_THROW(
        model.set_wall_distance(
            distance, material, reference_density),
        std::logic_error);
    EXPECT_DOUBLE_EQ(
        model.turbulent_kinetic_energy().value(0), accepted_k);
    EXPECT_DOUBLE_EQ(
        model.dissipation_rate()->value(0), accepted_epsilon);
    EXPECT_DOUBLE_EQ(
        model.turbulent_kinematic_viscosity().value(0),
        accepted_nu_t);
    EXPECT_DOUBLE_EQ(
        model.effective_dynamic_viscosity().value(0),
        accepted_mu_eff);
    EXPECT_DOUBLE_EQ(
        model.effective_thermal_conductivity().value(0),
        accepted_lambda_eff);
}

/**
 * @brief Explicit anchors augment rather than replace every no-slip wall.
 */
TEST(TurbulenceModelTest, AutomaticWallDistanceUsesUnionOfAllNoSlipWalls)
{
    auto mesh = SimpleFluid::test::build_mesh<Pack>(
        SimpleFluid::test::make_box_database(8, 1, 1, 0.125));
    auto material = make_material(mesh);
    SimpleFluid::BoundaryConditionSet boundary_conditions;
    boundary_conditions.velocity["xmin"] = {
        SimpleFluid::BoundaryConditionType::NoSlip, {}};
    boundary_conditions.velocity["xmax"] = {
        SimpleFluid::BoundaryConditionType::NoSlip, {}};

    auto options = make_model_options(ModelType::SSTKOmega);
    options.initial_wall_distance.reset();
    options.wall_distance_boundaries = {"xmin"};
    options.wall_distance_equation.linear_solver.tolerance = 1.0e-13;
    options.wall_distance_equation.linear_solver.max_iterations = 500;

    Model model(mesh, boundary_conditions);
    SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;
    ASSERT_NO_THROW(
        model_driver.configure(model, options, material, reference_density));
    ASSERT_NE(model.wall_distance(), nullptr);

    FieldType union_distance(mesh, "union_wall_distance");
    FieldType explicit_only_distance(mesh, "explicit_only_wall_distance");
    SimpleFluid::PoissonWallDistanceEquation<Pack> equation(mesh);
    SimpleFluid::WallDistanceSolveDriver<Pack>{}.solve(equation,
        {"xmin", "xmax"}, union_distance,
        options.wall_distance_equation);
    SimpleFluid::WallDistanceSolveDriver<Pack>{}.solve(equation,
        {"xmin"}, explicit_only_distance,
        options.wall_distance_equation);

    bool differs_from_explicit_only = false;
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid =
            static_cast<Mesh::local_ordinal_type>(owned);
        EXPECT_NEAR(
            model.wall_distance()->value(cell_lid),
            union_distance.value(cell_lid), 1.0e-12);
        differs_from_explicit_only =
            differs_from_explicit_only
            || std::abs(
                   union_distance.value(cell_lid)
                   - explicit_only_distance.value(cell_lid))
                   > 1.0e-8;
    }
    EXPECT_TRUE(differs_from_explicit_only);
}

/** @brief Explicit wall-distance anchors must be no-slip velocity patches. */
TEST(TurbulenceModelTest, AutomaticWallDistanceRejectsNonNoSlipAnchor)
{
    auto mesh = make_single_cell_mesh();
    auto material = make_material(mesh);
    SimpleFluid::BoundaryConditionSet boundary_conditions;
    boundary_conditions.velocity["xmin"] = {
        SimpleFluid::BoundaryConditionType::Slip, {}};

    auto options = make_model_options(ModelType::SSTKOmega);
    options.initial_wall_distance.reset();
    options.wall_distance_boundaries = {"xmin"};

    Model model(mesh, boundary_conditions);
    SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;
    EXPECT_THROW(
        model_driver.configure(model, options, material, reference_density),
        std::invalid_argument);
    EXPECT_FALSE(model.enabled());
}

/**
 * @brief Automatic distance configures SST on genuinely non-orthogonal cells.
 */
TEST(TurbulenceModelTest, AutomaticWallDistanceConfiguresOnSkewedMesh)
{
    auto mesh = SimpleFluid::test::make_skewed_prism_mesh<Pack>();
    auto material = make_material(mesh);
    SimpleFluid::BoundaryConditionSet boundary_conditions;
    boundary_conditions.velocity["xmin"] = {
        SimpleFluid::BoundaryConditionType::NoSlip, {}};

    auto options = make_model_options(ModelType::SSTKOmega);
    options.initial_wall_distance.reset();
    options.wall_distance_equation.non_orthogonal_treatment =
        SimpleFluid::FVM::NonOrthogonalTreatment::Explicit;
    options.wall_distance_equation.non_orthogonal_correctors = 3;
    options.wall_distance_equation.linear_solver.max_iterations = 500;
    options.wall_distance_equation.linear_solver.tolerance = 1.0e-12;

    Model model(mesh, boundary_conditions);
    SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;
    ASSERT_NO_THROW(
        model_driver.configure(model, options, material, reference_density));
    ASSERT_NE(model.wall_distance(), nullptr);
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid =
            static_cast<Mesh::local_ordinal_type>(owned);
        EXPECT_TRUE(std::isfinite(model.wall_distance()->value(cell_lid)));
        EXPECT_GT(model.wall_distance()->value(cell_lid), 0.0);
    }
}

/** @brief Verifies that every active closure advances both transport equations. */
TEST(TurbulenceModelTest, EveryClosureAdvancesBothTransportEquations)
{
    for (const auto& entry : active_models)
    {
        SCOPED_TRACE(entry.name);
        auto mesh = make_two_cell_mesh();
        auto material = make_material(mesh);
        SimpleFluid::BoundaryConditionSet boundary_conditions;
        boundary_conditions.velocity["xmin"] = {SimpleFluid::BoundaryConditionType::Dirichlet,
                                                {0.0, 0.0, 0.0}};
        boundary_conditions.velocity["xmax"] = {SimpleFluid::BoundaryConditionType::Dirichlet,
                                                {1.0, 0.25, 0.0}};
        boundary_conditions.turbulence.turbulent_kinetic_energy["xmin"] = {
            SimpleFluid::BoundaryConditionType::Dirichlet, 0.15};
        boundary_conditions.turbulence.turbulent_kinetic_energy["xmax"] = {
            SimpleFluid::BoundaryConditionType::Dirichlet, 0.25};
        boundary_conditions.turbulence.dissipation_rate["xmin"] = {
            SimpleFluid::BoundaryConditionType::Dirichlet, 0.04};
        boundary_conditions.turbulence.dissipation_rate["xmax"] = {
            SimpleFluid::BoundaryConditionType::Dirichlet, 0.06};
        boundary_conditions.turbulence.specific_dissipation_rate["xmin"] = {
            SimpleFluid::BoundaryConditionType::Dirichlet, 1.8};
        boundary_conditions.turbulence.specific_dissipation_rate["xmax"] = {
            SimpleFluid::BoundaryConditionType::Dirichlet, 2.2};

        Model model(mesh, boundary_conditions);
        SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;
        model_driver.configure(model, make_model_options(entry.type), material, reference_density);

        double maximum_initial_k_gradient = 0.0;
        for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
        {
            const auto cell_lid = static_cast<Mesh::local_ordinal_type>(owned);
            const auto gradient =
                model.turbulent_kinetic_energy_gradient().value(cell_lid);
            maximum_initial_k_gradient = std::max(
                maximum_initial_k_gradient,
                std::sqrt(gradient.dot(gradient)));
        }
        EXPECT_GT(maximum_initial_k_gradient, 0.0);

        VectorFieldType velocity(mesh, "velocity");
        for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
        {
            const auto cell_lid = static_cast<Mesh::local_ordinal_type>(owned);
            const auto x = mesh->cell_centroid(cell_lid).x;
            velocity.set_owned_value(cell_lid, {x, 0.25 * x, 0.0});
        }
        velocity.sync_ghosts();
        const auto boundary_cache =
            SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(mesh, boundary_conditions);
        SimpleFluid::FaceField<Pack> zero_fluxes(mesh, 0.0, "projected_face_fluxes");

        const auto summary =
            model_driver.advance(model, velocity, zero_fluxes, boundary_cache, 1.0e-4, material,
                          reference_density, SimpleFluid::FVM::NonOrthogonalTreatment::Explicit);

        ASSERT_TRUE(summary.converged);
        EXPECT_EQ(summary.solves, 2);
        const auto* secondary =
            entry.epsilon_family ? model.dissipation_rate() : model.specific_dissipation_rate();
        ASSERT_NE(secondary, nullptr);
        for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
        {
            const auto cell_lid = static_cast<Mesh::local_ordinal_type>(owned);
            EXPECT_TRUE(std::isfinite(model.turbulent_kinetic_energy().value(cell_lid)));
            EXPECT_TRUE(std::isfinite(secondary->value(cell_lid)));
            EXPECT_TRUE(std::isfinite(model.turbulent_kinematic_viscosity().value(cell_lid)));
            const auto k_gradient =
                model.turbulent_kinetic_energy_gradient().value(cell_lid);
            EXPECT_TRUE(std::isfinite(k_gradient.x));
            EXPECT_TRUE(std::isfinite(k_gradient.y));
            EXPECT_TRUE(std::isfinite(k_gradient.z));
            EXPECT_GT(model.turbulent_kinetic_energy().value(cell_lid), 0.0);
            EXPECT_GT(secondary->value(cell_lid), 0.0);
            EXPECT_GT(model.turbulent_kinematic_viscosity().value(cell_lid), 0.0);
        }
    }
}

/** @brief Verifies boundary-aware shear and solve reporting for standard k-epsilon. */
TEST(TurbulenceModelTest, StandardKEpsilonAdvanceUsesBoundaryAwareShearAndReportsTwoSolves)
{
    auto mesh = make_two_cell_mesh();
    auto material = make_material(mesh);
    SimpleFluid::BoundaryConditionSet boundary_conditions;
    boundary_conditions.velocity["xmin"] = {SimpleFluid::BoundaryConditionType::Dirichlet,
                                            {0.0, 0.0, 0.0}};
    boundary_conditions.velocity["xmax"] = {SimpleFluid::BoundaryConditionType::Dirichlet,
                                            {2.0, 0.5, -0.2}};
    ASSERT_TRUE(boundary_conditions.turbulence.turbulent_kinetic_energy.empty());
    ASSERT_TRUE(boundary_conditions.turbulence.dissipation_rate.empty());

    Model model(mesh, boundary_conditions);
    SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;
    const auto options = make_model_options(ModelType::StandardKEpsilon);
    model_driver.configure(model, options, material, reference_density);

    VectorFieldType velocity(mesh, "velocity");
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid = static_cast<Mesh::local_ordinal_type>(owned);
        const auto x = mesh->cell_centroid(cell_lid).x;
        velocity.set_owned_value(cell_lid, {x, 0.25 * x, -0.1 * x});
    }
    velocity.sync_ghosts();

    const auto velocity_boundary_cache =
        SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(mesh, boundary_conditions);
    SimpleFluid::FaceField<Pack> zero_fluxes(mesh, 0.0, "projected_face_fluxes");
    SimpleFluid::LinearSolverOptions linear_options;
    linear_options.tolerance = 1.0e-12;

    const auto summary = model_driver.advance(model,
        velocity, zero_fluxes, velocity_boundary_cache, 1.0e-2, material, reference_density,
        SimpleFluid::FVM::NonOrthogonalTreatment::Explicit, linear_options);

    ASSERT_TRUE(summary.converged);
    EXPECT_EQ(summary.solves, 2);
    EXPECT_GE(summary.iterations, 0);
    EXPECT_TRUE(std::isfinite(summary.achieved_tolerance));
    EXPECT_GE(summary.achieved_tolerance, 0.0);

    const auto* epsilon = model.dissipation_rate();
    ASSERT_NE(epsilon, nullptr);
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid = static_cast<Mesh::local_ordinal_type>(owned);
        const std::array values{model.turbulent_kinetic_energy().value(cell_lid),
                                epsilon->value(cell_lid),
                                model.turbulent_kinematic_viscosity().value(cell_lid),
                                model.effective_dynamic_viscosity().value(cell_lid),
                                model.effective_thermal_conductivity().value(cell_lid)};
        for (const auto value : values)
        {
            EXPECT_TRUE(std::isfinite(value));
            EXPECT_GT(value, 0.0);
        }
        EXPECT_GT(model.turbulent_kinetic_energy().value(cell_lid),
                  options.initial_turbulent_kinetic_energy);
        EXPECT_GT(epsilon->value(cell_lid), options.initial_dissipation_rate);
    }
}

/** @brief Verifies high-Re epsilon constraints and publication of wall-face properties. */
TEST(TurbulenceModelTest, HighReWallTreatmentConstrainsEpsilonAndPublishesFaceProperties)
{
    auto mesh = make_single_cell_mesh();
    auto material = make_material(mesh);
    SimpleFluid::BoundaryConditionSet boundary_conditions;
    boundary_conditions.velocity["xmin"] = {
        SimpleFluid::BoundaryConditionType::NoSlip, {}};

    auto options = make_model_options(ModelType::StandardKEpsilon);
    options.wall_treatment =
        SimpleFluid::TurbulenceWallTreatmentType::StandardHighReKEpsilon;
    options.wall_options.boundary_names = {"xmin"};
    Model model(mesh, boundary_conditions);
    SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;
    model_driver.configure(model, options, material, reference_density);

    ASSERT_NE(model.wall_y_plus(), nullptr);
    EXPECT_EQ(model.output_fields().at("wall_y_plus"), model.wall_y_plus());
    const auto* initial_mu_cache =
        model.effective_dynamic_viscosity_boundary_cache();
    const auto* initial_lambda_cache =
        model.effective_thermal_conductivity_boundary_cache();
    ASSERT_NE(initial_mu_cache, nullptr);
    ASSERT_NE(initial_lambda_cache, nullptr);
    ASSERT_EQ(initial_mu_cache->value.size(), 1U);

    VectorFieldType velocity(mesh, "velocity");
    velocity.set_owned_value(0, {0.0, 2.0, 0.0});
    velocity.sync_ghosts();
    const auto velocity_cache =
        SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
            mesh, boundary_conditions);
    SimpleFluid::FaceField<Pack> zero_fluxes(mesh, 0.0, "projected_face_fluxes");

    const auto initial_k = options.initial_turbulent_kinetic_energy;
    const auto expected_epsilon =
        std::pow(options.wall_options.c_mu, 0.75) *
        initial_k * std::sqrt(initial_k) /
        (options.wall_options.kappa * 0.5);
    const auto summary = model_driver.advance(model,
        velocity, zero_fluxes, velocity_cache, 1.0e-4, material,
        reference_density, SimpleFluid::FVM::NonOrthogonalTreatment::Explicit);

    ASSERT_TRUE(summary.converged);
    ASSERT_NE(model.dissipation_rate(), nullptr);
    EXPECT_NEAR(model.dissipation_rate()->value(0), expected_epsilon, 1.0e-11);
    ASSERT_NE(model.wall_y_plus(), nullptr);
    EXPECT_GT(model.wall_y_plus()->value(0), 0.0);
    const auto& wall_statistics = model.wall_y_plus_statistics();
    ASSERT_EQ(wall_statistics.size(), 1U);
    EXPECT_EQ(wall_statistics.front().boundary_name, "xmin");
    EXPECT_EQ(wall_statistics.front().global_face_count, 1U);
    EXPECT_NEAR(
        wall_statistics.front().maximum,
        model.wall_y_plus()->value(0), 1.0e-14);
    const auto* wall_mu = model.effective_dynamic_viscosity_boundary_cache();
    ASSERT_NE(wall_mu, nullptr);
    ASSERT_EQ(wall_mu->value.size(), 1U);
    EXPECT_GT(wall_mu->value.begin()->second.at(0), molecular_viscosity);

    const auto k_before_second = model.turbulent_kinetic_energy().value(0);
    const auto y_plus_before_second = model.wall_y_plus()->value(0);
    const auto mu_before_second = wall_mu->value.begin()->second.at(0);
    const auto lambda_before_second =
        model.effective_thermal_conductivity_boundary_cache()
            ->value.begin()->second.at(0);
    velocity.set_owned_value(0, {0.0, 4.0, 0.0});
    velocity.sync_ghosts();
    const auto expected_second_epsilon =
        std::pow(options.wall_options.c_mu, 0.75) *
        k_before_second * std::sqrt(k_before_second) /
        (options.wall_options.kappa * 0.5);
    const auto second_summary = model_driver.advance(model,
        velocity, zero_fluxes, velocity_cache, 1.0e-4, material,
        reference_density, SimpleFluid::FVM::NonOrthogonalTreatment::Explicit);

    ASSERT_TRUE(second_summary.converged);
    EXPECT_NEAR(model.dissipation_rate()->value(0), expected_second_epsilon,
                1.0e-11);
    EXPECT_NE(model.turbulent_kinetic_energy().value(0), k_before_second);
    EXPECT_NE(model.wall_y_plus()->value(0), y_plus_before_second);
    EXPECT_NE(model.effective_dynamic_viscosity_boundary_cache()
                  ->value.begin()->second.at(0),
              mu_before_second);
    EXPECT_NE(model.effective_thermal_conductivity_boundary_cache()
                  ->value.begin()->second.at(0),
              lambda_before_second);

    EXPECT_TRUE(model.disable());
    EXPECT_EQ(model.options().wall_treatment,
              SimpleFluid::TurbulenceWallTreatmentType::None);
    EXPECT_TRUE(model.options().wall_options.boundary_names.empty());
    EXPECT_EQ(model.wall_y_plus(), nullptr);
    EXPECT_TRUE(model.wall_y_plus_statistics().empty());
    EXPECT_EQ(model.effective_dynamic_viscosity_boundary_cache(), nullptr);
}

/**
 * @brief Verifies resolved standard/realizable k-epsilon wall coupling.
 */
TEST(TurbulenceModelTest,
     ResolvedKEpsilonWallTreatmentConstrainsEpsilonForSupportedClosures)
{
    for (const auto model_type :
         {ModelType::StandardKEpsilon, ModelType::RealizableKEpsilon})
    {
        SCOPED_TRACE(std::string(SimpleFluid::to_string(model_type)));
        auto mesh = make_single_cell_mesh();
        auto material = make_material(mesh);
        SimpleFluid::BoundaryConditionSet boundary_conditions;
        boundary_conditions.velocity["xmin"] = {
            SimpleFluid::BoundaryConditionType::NoSlip, {}};

        auto options = make_model_options(model_type);
        options.wall_treatment =
            SimpleFluid::TurbulenceWallTreatmentType::
                ResolvedLowReKEpsilon;
        options.wall_options.boundary_names = {"xmin"};
        Model model(mesh, boundary_conditions);
        SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;
        model_driver.configure(model, options, material, reference_density);

        const auto* wall_mu =
            model.effective_dynamic_viscosity_boundary_cache();
        const auto* wall_lambda =
            model.effective_thermal_conductivity_boundary_cache();
        ASSERT_NE(wall_mu, nullptr);
        ASSERT_NE(wall_lambda, nullptr);
        EXPECT_NEAR(wall_mu->value.begin()->second.at(0),
                    molecular_viscosity, 1.0e-15);
        EXPECT_NEAR(wall_lambda->value.begin()->second.at(0),
                    molecular_conductivity, 1.0e-15);

        VectorFieldType velocity(mesh, "velocity");
        velocity.set_owned_value(0, {0.0, 2.0e-6, 0.0});
        velocity.sync_ghosts();
        const auto velocity_cache =
            SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
                mesh, boundary_conditions);
        SimpleFluid::FaceField<Pack> zero_fluxes(
            mesh, 0.0, "projected_face_fluxes");
        constexpr double wall_distance = 0.5;
        const auto molecular_nu =
            molecular_viscosity / reference_density;
        const auto expected_epsilon =
            2.0 * molecular_nu *
            options.initial_turbulent_kinetic_energy /
            (wall_distance * wall_distance);
        const auto summary = model_driver.advance(model,
            velocity, zero_fluxes, velocity_cache, 1.0e-6, material,
            reference_density,
            SimpleFluid::FVM::NonOrthogonalTreatment::Explicit);

        ASSERT_TRUE(summary.converged);
        ASSERT_NE(model.dissipation_rate(), nullptr);
        EXPECT_NEAR(model.dissipation_rate()->value(0), expected_epsilon,
                    1.0e-14);
        EXPECT_GT(model.turbulent_kinetic_energy().value(0), 0.0);
        ASSERT_NE(model.wall_y_plus(), nullptr);
        EXPECT_GT(model.wall_y_plus()->value(0), 0.0);
        EXPECT_NEAR(model.effective_dynamic_viscosity_boundary_cache()
                        ->value.begin()->second.at(0),
                    molecular_viscosity, 1.0e-15);
        EXPECT_NEAR(model.effective_thermal_conductivity_boundary_cache()
                        ->value.begin()->second.at(0),
                    molecular_conductivity, 1.0e-15);
    }
}

/**
 * @brief A late effective-property failure preserves accepted wall publication.
 */
TEST(TurbulenceModelTest, AdvanceRollsBackFieldsAndWallPublicationAfterLateFailure)
{
    auto mesh = make_two_cell_mesh();
    auto material = make_material(mesh);
    SimpleFluid::BoundaryConditionSet boundary_conditions;
    boundary_conditions.velocity["xmin"] = {
        SimpleFluid::BoundaryConditionType::NoSlip, {}};

    auto options = make_model_options(ModelType::StandardKEpsilon);
    options.wall_treatment =
        SimpleFluid::TurbulenceWallTreatmentType::StandardHighReKEpsilon;
    options.wall_options.boundary_names = {"xmin"};
    Model model(mesh, boundary_conditions);
    SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;
    model_driver.configure(model, options, material, reference_density);

    VectorFieldType velocity(mesh, "velocity");
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        velocity.set_owned_value(
            static_cast<Mesh::local_ordinal_type>(owned),
            {0.0, 1.0, 0.0});
    }
    velocity.sync_ghosts();
    const auto velocity_cache =
        SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
            mesh, boundary_conditions);
    SimpleFluid::FaceField<Pack> zero_fluxes(
        mesh, 0.0, "projected_face_fluxes");
    ASSERT_TRUE(
        model_driver.advance(model,
                 velocity, zero_fluxes, velocity_cache, 1.0e-4,
                 material, reference_density,
                 SimpleFluid::FVM::NonOrthogonalTreatment::Explicit)
            .converged);

    std::array<double, 2> accepted_k{};
    std::array<double, 2> accepted_epsilon{};
    std::array<double, 2> accepted_nu_t{};
    std::array<double, 2> accepted_mu_eff{};
    std::array<double, 2> accepted_lambda_eff{};
    std::array<double, 2> accepted_y_plus{};
    std::array<std::array<double, 4>, 2> accepted_coefficients{};
    const std::array coefficients{model.turbulent_kinetic_energy_source(), model.turbulent_kinetic_energy_sink(),
        model.secondary_source(), model.secondary_sink()};
    std::array<VectorFieldType::vec_type, 2> accepted_k_gradient{};
    ASSERT_NE(model.dissipation_rate(), nullptr);
    ASSERT_NE(model.wall_y_plus(), nullptr);
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid =
            static_cast<Mesh::local_ordinal_type>(owned);
        accepted_k[owned] =
            model.turbulent_kinetic_energy().value(cell_lid);
        accepted_epsilon[owned] =
            model.dissipation_rate()->value(cell_lid);
        accepted_nu_t[owned] =
            model.turbulent_kinematic_viscosity().value(cell_lid);
        accepted_mu_eff[owned] =
            model.effective_dynamic_viscosity().value(cell_lid);
        accepted_lambda_eff[owned] =
            model.effective_thermal_conductivity().value(cell_lid);
        accepted_y_plus[owned] =
            model.wall_y_plus()->value(cell_lid);
        accepted_k_gradient[owned] =
            model.turbulent_kinetic_energy_gradient().value(cell_lid);
        for (size_t index = 0; index < coefficients.size(); ++index)
            accepted_coefficients[owned][index] = coefficients[index]->value(cell_lid);
    }
    const auto accepted_statistics =
        model.wall_y_plus_statistics();
    const auto accepted_wall_mu =
        model.effective_dynamic_viscosity_boundary_cache()
            ->value.begin()->second.at(0);
    const auto accepted_wall_lambda =
        model.effective_thermal_conductivity_boundary_cache()
            ->value.begin()->second.at(0);

    auto rejected_material = make_material(mesh);
    rejected_material.specific_heat_capacity.set_owned_value(
        1, std::numeric_limits<double>::max());
    rejected_material.specific_heat_capacity.sync_ghosts();
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        velocity.set_owned_value(
            static_cast<Mesh::local_ordinal_type>(owned),
            {0.0, 4.0, 0.0});
    }
    velocity.sync_ghosts();

    EXPECT_THROW(
        model_driver.advance(model,
            velocity, zero_fluxes, velocity_cache, 1.0e-4,
            rejected_material, reference_density,
            SimpleFluid::FVM::NonOrthogonalTreatment::Explicit),
        std::overflow_error);

    ASSERT_EQ(
        model.wall_y_plus_statistics().size(),
        accepted_statistics.size());
    for (size_t index = 0; index < accepted_statistics.size(); ++index)
    {
        EXPECT_EQ(
            model.wall_y_plus_statistics()[index].boundary_name,
            accepted_statistics[index].boundary_name);
        EXPECT_EQ(
            model.wall_y_plus_statistics()[index].global_face_count,
            accepted_statistics[index].global_face_count);
        EXPECT_DOUBLE_EQ(
            model.wall_y_plus_statistics()[index].minimum,
            accepted_statistics[index].minimum);
        EXPECT_DOUBLE_EQ(
            model.wall_y_plus_statistics()[index].maximum,
            accepted_statistics[index].maximum);
        EXPECT_DOUBLE_EQ(
            model.wall_y_plus_statistics()[index].area_weighted_mean,
            accepted_statistics[index].area_weighted_mean);
    }
    EXPECT_DOUBLE_EQ(
        model.effective_dynamic_viscosity_boundary_cache()
            ->value.begin()->second.at(0),
        accepted_wall_mu);
    EXPECT_DOUBLE_EQ(
        model.effective_thermal_conductivity_boundary_cache()
            ->value.begin()->second.at(0),
        accepted_wall_lambda);
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid =
            static_cast<Mesh::local_ordinal_type>(owned);
        EXPECT_DOUBLE_EQ(
            model.turbulent_kinetic_energy().value(cell_lid),
            accepted_k[owned]);
        EXPECT_DOUBLE_EQ(
            model.dissipation_rate()->value(cell_lid),
            accepted_epsilon[owned]);
        EXPECT_DOUBLE_EQ(
            model.turbulent_kinematic_viscosity().value(cell_lid),
            accepted_nu_t[owned]);
        EXPECT_DOUBLE_EQ(
            model.effective_dynamic_viscosity().value(cell_lid),
            accepted_mu_eff[owned]);
        EXPECT_DOUBLE_EQ(
            model.effective_thermal_conductivity().value(cell_lid),
            accepted_lambda_eff[owned]);
        EXPECT_DOUBLE_EQ(
            model.wall_y_plus()->value(cell_lid),
            accepted_y_plus[owned]);
        for (size_t index = 0; index < coefficients.size(); ++index)
            EXPECT_DOUBLE_EQ(coefficients[index]->value(cell_lid), accepted_coefficients[owned][index]);
        const auto gradient =
            model.turbulent_kinetic_energy_gradient().value(cell_lid);
        EXPECT_DOUBLE_EQ(
            gradient.x, accepted_k_gradient[owned].x);
        EXPECT_DOUBLE_EQ(
            gradient.y, accepted_k_gradient[owned].y);
        EXPECT_DOUBLE_EQ(
            gradient.z, accepted_k_gradient[owned].z);
    }
}

/** @brief Verifies propagation of wall C-mu into the standard k-epsilon closure. */
TEST(TurbulenceModelTest, KEpsilonWallCmuAlsoConfiguresItsStandardClosure)
{
    auto mesh = make_single_cell_mesh();
    auto material = make_material(mesh);
    SimpleFluid::BoundaryConditionSet boundary_conditions;
    boundary_conditions.velocity["xmin"] = {
        SimpleFluid::BoundaryConditionType::NoSlip, {}};

    for (const auto treatment :
         {SimpleFluid::TurbulenceWallTreatmentType::StandardHighReKEpsilon,
          SimpleFluid::TurbulenceWallTreatmentType::ResolvedLowReKEpsilon})
    {
        SCOPED_TRACE(std::string(SimpleFluid::to_string(treatment)));
        auto options = make_model_options(ModelType::StandardKEpsilon);
        options.wall_treatment = treatment;
        options.wall_options.boundary_names = {"xmin"};
        options.wall_options.c_mu = 0.08;

        Model model(mesh, boundary_conditions);
        SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;
        model_driver.configure(model, options, material, reference_density);

        const auto expected_nu_t =
            options.wall_options.c_mu *
            options.initial_turbulent_kinetic_energy *
            options.initial_turbulent_kinetic_energy /
            options.initial_dissipation_rate;
        EXPECT_DOUBLE_EQ(model.turbulent_kinematic_viscosity().value(0),
                         expected_nu_t);
    }
}

/** @brief Verifies molecular wall transport under resolved SST treatment. */
TEST(TurbulenceModelTest, ResolvedSSTWallTreatmentKeepsWallTransportMolecular)
{
    auto mesh = make_single_cell_mesh();
    auto material = make_material(mesh);
    SimpleFluid::BoundaryConditionSet boundary_conditions;
    boundary_conditions.velocity["xmin"] = {
        SimpleFluid::BoundaryConditionType::NoSlip, {}};
    boundary_conditions.turbulence.turbulent_kinetic_energy["xmin"] = {
        SimpleFluid::BoundaryConditionType::Dirichlet, 0.0};

    auto options = make_model_options(ModelType::SSTKOmega);
    options.wall_treatment =
        SimpleFluid::TurbulenceWallTreatmentType::ResolvedLowReSST;
    options.wall_options.boundary_names = {"xmin"};
    Model model(mesh, boundary_conditions);
    SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;
    model_driver.configure(model, options, material, reference_density);

    const auto* wall_mu = model.effective_dynamic_viscosity_boundary_cache();
    const auto* wall_lambda = model.effective_thermal_conductivity_boundary_cache();
    ASSERT_NE(wall_mu, nullptr);
    ASSERT_NE(wall_lambda, nullptr);
    EXPECT_NEAR(wall_mu->value.begin()->second.at(0), molecular_viscosity, 1.0e-15);
    EXPECT_NEAR(wall_lambda->value.begin()->second.at(0), molecular_conductivity, 1.0e-15);

    VectorFieldType velocity(mesh, "velocity");
    velocity.set_owned_value(0, {0.0, 1.0, 0.0});
    velocity.sync_ghosts();
    const auto velocity_cache =
        SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
            mesh, boundary_conditions);
    SimpleFluid::FaceField<Pack> zero_fluxes(mesh, 0.0, "projected_face_fluxes");
    const auto summary = model_driver.advance(model,
        velocity, zero_fluxes, velocity_cache, 1.0e-6, material,
        reference_density, SimpleFluid::FVM::NonOrthogonalTreatment::Explicit);

    ASSERT_TRUE(summary.converged);
    ASSERT_NE(model.specific_dissipation_rate(), nullptr);
    EXPECT_GT(model.turbulent_kinetic_energy().value(0), 0.0);
    EXPECT_GT(model.specific_dissipation_rate()->value(0), 0.0);
    ASSERT_NE(model.wall_y_plus(), nullptr);
    EXPECT_GT(model.wall_y_plus()->value(0), 0.0);
    wall_mu = model.effective_dynamic_viscosity_boundary_cache();
    wall_lambda = model.effective_thermal_conductivity_boundary_cache();
    EXPECT_NEAR(wall_mu->value.begin()->second.at(0), molecular_viscosity, 1.0e-15);
    EXPECT_NEAR(wall_lambda->value.begin()->second.at(0), molecular_conductivity, 1.0e-15);
}

/** @brief Verifies rejection of unknown and non-no-slip wall-treatment boundaries. */
TEST(TurbulenceModelTest, WallTreatmentRejectsUnknownAndNonNoSlipBoundaries)
{
    auto mesh = make_single_cell_mesh();
    auto material = make_material(mesh);
    auto options = make_model_options(ModelType::StandardKEpsilon);
    options.wall_treatment =
        SimpleFluid::TurbulenceWallTreatmentType::StandardHighReKEpsilon;
    options.wall_options.boundary_names = {"xmin"};

    SimpleFluid::BoundaryConditionSet slip;
    slip.velocity["xmin"] = {SimpleFluid::BoundaryConditionType::Slip, {}};
    Model slip_model(mesh, slip);
    SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(slip_model)::mesh_type> slip_model_driver;
    EXPECT_THROW(slip_model_driver.configure(slip_model, options, material, reference_density),
                 std::invalid_argument);

    options.wall_options.boundary_names = {"notAPatch"};
    SimpleFluid::BoundaryConditionSet missing;
    missing.velocity["notAPatch"] = {
        SimpleFluid::BoundaryConditionType::NoSlip, {}};
    Model missing_model(mesh, missing);
    SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(missing_model)::mesh_type> missing_model_driver;
    EXPECT_THROW(missing_model_driver.configure(missing_model, options, material, reference_density),
                 std::invalid_argument);
}


TEST(TurbulenceModelTest, NativeSteadyDiagnosticsCoverEveryClosureWithoutChangingAcceptedState)
{
    auto mesh = make_single_cell_mesh();
    auto material = make_material(mesh);
    SimpleFluid::BoundaryConditionSet boundaries;
    VectorFieldType velocity(mesh, "velocity");
    SimpleFluid::FaceField<Pack> flux(mesh, 0.0, "flux");
    const auto cache = SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(mesh, boundaries);
    const std::array types{ModelType::StandardKEpsilon, ModelType::RNGKEpsilon,
        ModelType::RealizableKEpsilon, ModelType::StandardKOmega,
        ModelType::BSLKOmega, ModelType::SSTKOmega, ModelType::SSTKOmegaSAS};
    for (auto type : types)
    {
        SCOPED_TRACE(static_cast<int>(type));
        Model model(mesh, boundaries);
        SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;
        auto options = make_model_options(type);
        options.initial_wall_distance = 0.25;
        model_driver.configure(model, options, material, reference_density);
        const auto k = model.turbulent_kinetic_energy().value(0);
        const auto nu = model.turbulent_kinematic_viscosity().value(0);
        auto diagnostic = model_driver.evaluate_diagnostics(model, velocity, flux, cache, 0.1,
            material, reference_density, SimpleFluid::FVM::NonOrthogonalTreatment::Explicit,
            nullptr, true, true);
        EXPECT_EQ(diagnostic.k.pde.included_count, 1);
        EXPECT_GT(diagnostic.k.pde.max_density, 0);
        EXPECT_TRUE(std::isfinite(diagnostic.secondary.pde.max_density));
        EXPECT_DOUBLE_EQ(model.turbulent_kinetic_energy().value(0), k);
        EXPECT_DOUBLE_EQ(model.turbulent_kinematic_viscosity().value(0), nu);
        EXPECT_EQ(model.clipping_statistics().count, 0);
        if (type == ModelType::SSTKOmegaSAS)
        {
            EXPECT_FALSE(model.sas_statistics().valid);
            EXPECT_TRUE(diagnostic.model->sas_statistics().valid);
            EXPECT_THROW(model_driver.evaluate_diagnostics(model, velocity, flux, cache, 0.1,
                material, reference_density, SimpleFluid::FVM::NonOrthogonalTreatment::Explicit,
                nullptr, false), std::invalid_argument);
        }

        EXPECT_TRUE(std::isfinite(diagnostic.model->effective_dynamic_viscosity().value(0)));
        Model baseline(mesh, boundaries);
        SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(baseline)::mesh_type> baseline_driver;
        baseline_driver.configure(baseline, options, material, reference_density);
        model_driver.advance(model, velocity, flux, cache, 0.1, material, reference_density,
            SimpleFluid::FVM::NonOrthogonalTreatment::Explicit);
        baseline_driver.advance(baseline, velocity, flux, cache, 0.1, material, reference_density,
            SimpleFluid::FVM::NonOrthogonalTreatment::Explicit);
        EXPECT_DOUBLE_EQ(model.turbulent_kinetic_energy().value(0),
                         baseline.turbulent_kinetic_energy().value(0));
        EXPECT_DOUBLE_EQ(model.turbulent_kinematic_viscosity().value(0),
                         baseline.turbulent_kinematic_viscosity().value(0));

    }
}


TEST(TurbulenceModelTest, DiagnosticsKeepWallRowsSeparateAndWallCachesIndependent)
{
    auto mesh = make_single_cell_mesh();
    auto material = make_material(mesh);
    SimpleFluid::BoundaryConditionSet boundaries;
    boundaries.velocity["xmin"] = {SimpleFluid::BoundaryConditionType::NoSlip, {}};
    VectorFieldType velocity(mesh, "velocity");
    velocity.set_owned_value(0, {0, 1, 0});
    velocity.sync_ghosts();
    SimpleFluid::FaceField<Pack> flux(mesh, 0.0, "flux");
    const auto cache = SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(mesh, boundaries);
    for (auto treatment : {SimpleFluid::TurbulenceWallTreatmentType::StandardHighReKEpsilon,
                          SimpleFluid::TurbulenceWallTreatmentType::ResolvedLowReKEpsilon})
    {
        Model model(mesh, boundaries);
        SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;
        auto options = make_model_options(ModelType::StandardKEpsilon);
        options.wall_treatment = treatment;
        options.wall_options.boundary_names = {"xmin"};
        model_driver.configure(model, options, material, reference_density);
        auto diagnostics = model_driver.evaluate_diagnostics(model, velocity, flux, cache, 0.1,
            material, reference_density, SimpleFluid::FVM::NonOrthogonalTreatment::Explicit);
        EXPECT_EQ(diagnostics.secondary.pde.included_count, 0);
        EXPECT_EQ(diagnostics.secondary.constraints.included_count, 1);
        EXPECT_NE(diagnostics.model->effective_dynamic_viscosity_boundary_cache(), nullptr);
        EXPECT_NE(diagnostics.model->effective_dynamic_viscosity_boundary_cache(),
                  model.effective_dynamic_viscosity_boundary_cache());
        EXPECT_DOUBLE_EQ(model.dissipation_rate()->value(0), options.initial_dissipation_rate);
    }
}


TEST(TurbulenceModelTest, AcceptedClippingRecordsStaySeparateAndSurviveDiagnosticsAndRestore)
{
    auto mesh = make_single_cell_mesh();
    auto material = make_material(mesh);
    SimpleFluid::BoundaryConditionSet boundaries;
    Model model(mesh, boundaries);
    SimpleFluid::TurbulenceSolveDriver<Pack, typename decltype(model)::mesh_type> model_driver;
    auto options = make_model_options(ModelType::StandardKEpsilon);
    options.min_turbulent_kinetic_energy = 0.19;
    options.min_dissipation_rate = 0.049;
    model_driver.configure(model, options, material, reference_density);
    VectorFieldType velocity(mesh, "velocity");
    SimpleFluid::FaceField<Pack> flux(mesh, 0.0, "flux");
    const auto cache = SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(mesh, boundaries);
    model_driver.advance(model, velocity, flux, cache, 1.0, material, reference_density,
        SimpleFluid::FVM::NonOrthogonalTreatment::Explicit);
    const auto before = model.clipping_statistics_by_field();
    EXPECT_EQ(before.k.count, 1);
    EXPECT_EQ(before.secondary.count, 1);
    EXPECT_GT(before.k.max_correction, 0);
    EXPECT_GT(before.secondary.max_correction, 0);
    const auto snapshot = model.snapshot();
    model_driver.evaluate_diagnostics(model, velocity, flux, cache, 1.0, material, reference_density,
        SimpleFluid::FVM::NonOrthogonalTreatment::Explicit);
    EXPECT_DOUBLE_EQ(model.clipping_statistics_by_field().k.volume_integral, before.k.volume_integral);
    EXPECT_DOUBLE_EQ(model.clipping_statistics_by_field().secondary.volume_integral, before.secondary.volume_integral);
    model.restore(snapshot);
    EXPECT_DOUBLE_EQ(model.clipping_statistics_by_field().k.max_correction, before.k.max_correction);
    EXPECT_DOUBLE_EQ(model.clipping_statistics_by_field().secondary.max_correction, before.secondary.max_correction);
}

} // namespace
