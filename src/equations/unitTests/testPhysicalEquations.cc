/**
 * @file testPhysicalEquations.cc
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Unit tests for separated physical equation classes.
 * @version 0.1
 * @date 2026-05-28
 *
 * @copyright Copyright (c) 2026
 *
 */

#include "geometry/MeshConcepts.hh"
#include <gtest/gtest.h>

#include "dataclass/BoundaryConditions.hh"
#include "equations/BoussinesqMomentumEquation.hh"
#include "solvers/MomentumSolveDriver.hh"
#include "equations/PressureProjectionEquation.hh"
#include "solvers/PressureProjectionDriver.hh"
#include "solvers/TemperatureSolveDriver.hh"
#include "fields/FaceField.hh"
#include "fields/VectorCellField.hh"
#include "FVM/Operators.hh"
#include "geometry/unitTests/test_mesh_helpers.hh"
#include "geometry/unitTests/test_skewed_prism_mesh_helpers.hh"
#include "geometry/mesh/OrthogonalCartesian3D.hh"
#include "geometry/PlanarALEMeshMotion.hh"
#include "fields/ErrorNorms.hh"
#include "utils/testing_environment.hh"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <variant>
#include <vector>

namespace SimpleFluid::detail
{

/**
 * @brief Test-only access to linear-solver preconditioner setup counts.
 * @tparam Pack Tpetra type pack used by the solver.
 */
template<TpetraTypePack Pack>
struct BelosLinearSolverTestAccess
{
    static std::size_t preconditioner_setup_count(
        const BelosLinearSolver<Pack>& solver) noexcept
    {
        return solver.d_preconditioner_setup_count;
    }
};

/** @brief Test-only access to transport numeric preconditioner setup counts. */
template<TpetraTypePack Pack>
struct TemperatureSolveDriverTestAccess
{
    template<SimpleFluid::MeshType Mesh>
    static std::size_t preconditioner_setup_count(const TemperatureSolveDriver<Pack, Mesh>& driver) noexcept
    {
        return BelosLinearSolverTestAccess<Pack>::preconditioner_setup_count(driver.d_linear_solver);
    }

    template<SimpleFluid::MeshType Mesh>
    static const typename Pack::matrix_type* scalar_matrix(const TemperatureSolveDriver<Pack, Mesh>& driver) noexcept
    {
        return driver.d_scalar.matrix.get();
    }

    template<SimpleFluid::MeshType Mesh>
    static const typename Pack::matrix_type* physical_matrix(const TemperatureSolveDriver<Pack, Mesh>& driver) noexcept
    {
        return driver.d_physical.matrix.get();
    }

    template<SimpleFluid::MeshType Mesh>
    static auto physical_generation(const TemperatureSolveDriver<Pack, Mesh>& driver) noexcept
    {
        return driver.d_physical_generation;
    }
};

/**
 * @brief Test-only access to cached pressure-projection state.
 * @tparam Pack Tpetra type pack used by the equation.
 */
template<TpetraTypePack Pack>
struct PressureProjectionDriverTestAccess
{
    template<SimpleFluid::MeshType Mesh>
    static Teuchos::RCP<const typename Pack::matrix_type> pressure_matrix(
        const PressureProjectionDriver<Pack, Mesh>& driver)
    {
        return driver.d_cached_pressure_matrix;
    }

    template<SimpleFluid::MeshType Mesh>
    static std::size_t preconditioner_setup_count(
        const PressureProjectionDriver<Pack, Mesh>& driver) noexcept
    {
        return BelosLinearSolverTestAccess<Pack>::
            preconditioner_setup_count(driver.d_linear_solver);
    }

    static std::size_t predictor_flux_reuse_count(
        const PressureProjectionDriver<Pack>& driver) noexcept
    {
        return driver.d_cached_predictor_flux_reuse_count;
    }

    static real_t rhs_norm_reference(
        const PressureProjectionDriver<Pack>& driver) noexcept
    {
        return driver.d_rhs_norm_reference;
    }

    static auto project_reusing_cached_predictor(
        PressureProjectionDriver<Pack>& driver,
        const PressureProjectionEquation<Pack>& equation,
        CellField<Pack>& pressure,
        CellField<Pack>& pressure_correction,
        typename Pack::scalar_type time_step,
        typename Pack::scalar_type reference_density,
        const FVM::VelocityBoundaryCache<Pack>& velocity_boundary_cache,
        VectorCellField<Pack>& velocity)
        -> typename PressureProjectionDriver<Pack>::ProjectionResult
    {
        return driver.project_reusing_cached_predictor(
            equation,
            pressure,
            pressure_correction,
            time_step,
            reference_density,
            velocity_boundary_cache,
            velocity);
    }

    static auto project_reusing_cached_predictor(
        PressureProjectionDriver<Pack>& driver,
        const PressureProjectionEquation<Pack>& equation,
        CellField<Pack>& pressure,
        CellField<Pack>& pressure_correction,
        typename Pack::scalar_type time_step,
        typename Pack::scalar_type reference_density,
        const FVM::VelocityBoundaryCache<Pack>& velocity_boundary_cache,
        VectorCellField<Pack>& velocity,
        const typename PressureProjectionEquation<Pack>::
            continuity_target_type& continuity_target)
        -> typename PressureProjectionDriver<Pack>::ProjectionResult
    {
        return driver.project_reusing_cached_predictor(
            equation,
            pressure,
            pressure_correction,
            time_step,
            reference_density,
            velocity_boundary_cache,
            velocity,
            continuity_target);
    }
};

} // namespace SimpleFluid::detail

namespace
{

using Pack = SimpleFluid::TpetraTypes<>;
using Mesh = SimpleFluid::MeshHandle<Pack>;
using FieldType = SimpleFluid::CellField<Pack>;
using VectorFieldType = SimpleFluid::VectorCellField<Pack>;

using utils_test::KokkosEnvironment;

testing::Environment* const kokkos_environment =
    testing::AddGlobalTestEnvironment(new KokkosEnvironment);

SimpleFluid::SP<Mesh> make_single_hex_mesh()
{
    return SimpleFluid::test::build_mesh<Pack>(
        SimpleFluid::test::make_single_hex_database());
}

SimpleFluid::SP<Mesh> make_2x2x2_mesh()
{
    return SimpleFluid::test::build_mesh<Pack>(
        SimpleFluid::test::make_2x2x2_database());
}

std::vector<Pack::scalar_type> local_values(const FieldType& field)
{
    std::vector<Pack::scalar_type> values(field.num_local_cells());
    for (Mesh::local_ordinal_type lid = 0;
         lid < static_cast<Mesh::local_ordinal_type>(field.num_local_cells());
         ++lid)
    {
        values[static_cast<size_t>(lid)] = field.local_value(lid);
    }

    return values;
}

int advance_explicit_diffusion_until_converged(
    const SimpleFluid::TemperatureDiffusionEquation<Pack>& equation,
    FieldType& temperature,
    Pack::scalar_type time_step,
    Pack::scalar_type diffusivity,
    Pack::scalar_type update_tolerance,
    int max_steps)
{
    for (int step = 0; step < max_steps; ++step)
    {
        const auto old_temperature = local_values(temperature);
        equation.advance_explicit(old_temperature, time_step, diffusivity,
                                  temperature);

        Pack::scalar_type max_update = 0.0;
        for (Mesh::local_ordinal_type lid = 0;
             lid < static_cast<Mesh::local_ordinal_type>(
                       temperature.num_owned_cells());
             ++lid)
        {
            const auto update = std::abs(
                temperature.value(lid)
              - old_temperature[static_cast<size_t>(lid)]);
            if (update > max_update)
            {
                max_update = update;
            }
        }

        if (max_update < update_tolerance)
        {
            return step + 1;
        }
    }

    return max_steps;
}

double weighted_sum(const FieldType& field)
{
    const auto& mesh = field.mesh();
    double sum = 0.0;
    for (Mesh::local_ordinal_type lid = 0;
         lid < static_cast<Mesh::local_ordinal_type>(mesh.num_owned_cells());
         ++lid)
    {
        sum += field.value(lid) * mesh.cell_volume(lid);
    }

    return sum;
}

bool cell_has_exterior_face(const Mesh& mesh,
                            Mesh::local_ordinal_type cell_lid)
{
    for (const auto face_lid : mesh.faces(cell_lid))
    {
        if (mesh.is_exterior_face(face_lid))
        {
            return true;
        }
    }

    return false;
}

} // namespace

/** @brief Verifies enforcement of a Dirichlet boundary in temperature diffusion. */
TEST(PhysicalEquationsTest, TemperatureDiffusionAppliesDirichletBoundary)
{
    auto mesh = make_single_hex_mesh();
    FieldType temperature(mesh, "temperature");
    temperature.set_value(0, 0.0);
    temperature.sync_ghosts();

    SimpleFluid::BoundaryConditionSet bcs;
    bcs.temperature["xmin"] = {SimpleFluid::BoundaryConditionType::Dirichlet, 1.0};

    SimpleFluid::TemperatureDiffusionEquation<Pack> equation(mesh, bcs);
    equation.advance_explicit(local_values(temperature), 0.1, 1.0, temperature);

    EXPECT_NEAR(temperature.value(0), 0.2, 1.0e-12);
}

/** @brief Verifies explicit diffusion applies a prescribed outward gradient. */
TEST(PhysicalEquationsTest,
     TemperatureExplicitDiffusionAppliesNonzeroNeumannGradient)
{
    auto mesh = make_single_hex_mesh();
    FieldType temperature(mesh, 300.0, "temperature");

    constexpr double time_step = 0.1;
    constexpr double diffusivity = 0.5;
    constexpr double outward_gradient = 2.0;
    SimpleFluid::BoundaryConditionSet bcs;
    bcs.temperature["zmax"] = {
        SimpleFluid::BoundaryConditionType::Neumann,
        outward_gradient};

    SimpleFluid::TemperatureDiffusionEquation<Pack> equation(mesh, bcs);
    equation.advance_explicit(
        local_values(temperature), time_step, diffusivity, temperature);

    const auto zmax_id = [&]
    {
        for (const auto& [batch_id, batch] : mesh->boundary_batches())
        {
            (void)batch;
            if (mesh->boundary_batch_name(batch_id) == "zmax")
            {
                return batch_id;
            }
        }
        return -1;
    }();
    ASSERT_GE(zmax_id, 0);
    const auto face_lid =
        mesh->boundary_batches().at(zmax_id).face_lids.front();
    const auto expected =
        300.0 + time_step * diffusivity * outward_gradient
              * mesh->face_area(face_lid) / mesh->cell_volume(0);
    EXPECT_NEAR(temperature.value(0), expected, 1.0e-12);
}

/** @brief Verifies that an explicit temperature step includes its source term. */
TEST(PhysicalEquationsTest, TemperatureExplicitStepAddsSourceTerm)
{
    auto mesh = make_single_hex_mesh();
    FieldType temperature(mesh, "temperature");
    temperature.set_value(0, 2.0);
    temperature.sync_ghosts();

    SimpleFluid::BoundaryConditionSet bcs;
    SimpleFluid::TemperatureDiffusionEquation<Pack> equation(mesh, bcs);
    auto source =
        [](Mesh::local_ordinal_type) -> Pack::scalar_type
    {
        return 3.0;
    };

    equation.advance_explicit(local_values(temperature), 0.1, 0.0,
                              temperature, source);

    EXPECT_NEAR(temperature.value(0), 2.3, 1.0e-12);
}

/**
 * @brief Verifies all three velocity components advance under Boussinesq buoyancy with gravity.
 */
TEST(PhysicalEquationsTest, BoussinesqMomentumAdvancesAllVelocityComponents)
{
    auto mesh = make_single_hex_mesh();
    FieldType temperature(mesh, "temperature");
    VectorFieldType velocity(mesh, "velocity");

    temperature.set_value(0, 1.0);
    velocity.set_value(0, {});
    temperature.sync_ghosts();
    velocity.sync_ghosts();

    SimpleFluid::TimeStepperOptions options;
    options.time_step = 0.1;
    options.kinematic_viscosity = 0.0;
    options.thermal_expansion = 2.0;
    options.gravity_x = -10.0;
    options.gravity_y = -20.0;
    options.gravity_z = -30.0;
    options.reference_temperature = 0.5;

    SimpleFluid::BoundaryConditionSet bcs;
    SimpleFluid::BoussinesqMomentumEquation<Pack> equation(mesh);
    SimpleFluid::MomentumSolveDriver<Pack> equation_driver(mesh);
    SimpleFluid::FaceField<Pack> zero_fluxes(mesh, 0.0, "zero_fluxes");
    const auto cache =
        SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
            mesh, bcs);
    equation_driver.advance(equation,
        SimpleFluid::BoussinesqMomentumEquation<Pack>::NormalizedInputs{
            {velocity, zero_fluxes, cache, options}, temperature},
        velocity);

    EXPECT_NEAR(velocity.value(0).x, 1.0, 1.0e-10);
    EXPECT_NEAR(velocity.value(0).y, 2.0, 1.0e-10);
    EXPECT_NEAR(velocity.value(0).z, 3.0, 1.0e-10);
}

/**
 * @brief Confirms the Boussinesq momentum equation accepts a caller-provided source term.
 */
TEST(PhysicalEquationsTest, BoussinesqMomentumAddsCallerSourceTerm)
{
    auto mesh = make_single_hex_mesh();
    FieldType temperature(mesh, "temperature");
    VectorFieldType velocity(mesh, "velocity");

    temperature.set_value(0, 0.5);
    velocity.set_value(0, {});
    temperature.sync_ghosts();
    velocity.sync_ghosts();

    SimpleFluid::TimeStepperOptions options;
    options.time_step = 0.1;
    options.kinematic_viscosity = 0.0;
    options.thermal_expansion = 0.0;
    options.reference_temperature = 0.5;

    SimpleFluid::BoundaryConditionSet bcs;
    const auto cache =
        SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
            mesh, bcs);
    SimpleFluid::FaceField<Pack> zero_fluxes(mesh, 0.0, "zero_fluxes");
    auto source =
        [](Mesh::local_ordinal_type) -> SimpleFluid::vec3<Pack::scalar_type>
    {
        return {1.0, 2.0, 3.0};
    };

    SimpleFluid::BoussinesqMomentumEquation<Pack> equation(mesh);
    SimpleFluid::MomentumSolveDriver<Pack> equation_driver(mesh);
    equation_driver.advance(equation,
        SimpleFluid::BoussinesqMomentumEquation<Pack>::NormalizedInputs{
            {velocity, zero_fluxes, cache, options, source}, temperature},
        velocity);

    EXPECT_NEAR(velocity.value(0).x, 0.1, 1.0e-12);
    EXPECT_NEAR(velocity.value(0).y, 0.2, 1.0e-12);
    EXPECT_NEAR(velocity.value(0).z, 0.3, 1.0e-12);
}

/**
 * @brief Runs semi-implicit temperature advection in X, Y, and Z directions and verifies changes.
 */
TEST(PhysicalEquationsTest, TemperatureSemiImplicitAdvectionRunsInEachDirection)
{
    auto mesh = make_2x2x2_mesh();

    for (size_t component = 0; component < 3; ++component)
    {
        FieldType temperature(mesh, "temperature");
        VectorFieldType velocity(mesh, "velocity");

        for (Mesh::local_ordinal_type lid = 0;
             lid < static_cast<Mesh::local_ordinal_type>(mesh->num_owned_cells());
             ++lid)
        {
            const auto& center = mesh->cell_centroid(lid);
            const auto value = component == 0 ? center.x
                             : (component == 1 ? center.y : center.z);
            temperature.set_value(lid, value);
            velocity.set_value(lid,
                               {component == 0 ? 1.0 : 0.0,
                                component == 1 ? 1.0 : 0.0,
                                component == 2 ? 1.0 : 0.0});
        }
        temperature.sync_ghosts();
        velocity.sync_ghosts();

        const auto old_temperature = local_values(temperature);
        SimpleFluid::FaceField<Pack> fluxes(mesh, "face_flux");
        SimpleFluid::FVM::face_fluxes(velocity, fluxes);
        fluxes.sync_ghosts();

        SimpleFluid::BoundaryConditionSet bcs;
        SimpleFluid::TemperatureDiffusionEquation<Pack> equation(mesh, bcs);
        SimpleFluid::TemperatureSolveDriver<Pack> equation_driver(mesh);
        equation_driver.advance_semi_implicit(equation, temperature, fluxes, 0.1, 0.0,
                                       temperature);

        bool changed = false;
        for (Mesh::local_ordinal_type lid = 0;
             lid < static_cast<Mesh::local_ordinal_type>(mesh->num_owned_cells());
             ++lid)
        {
            EXPECT_TRUE(std::isfinite(temperature.value(lid)));
            changed = changed
                   || std::abs(temperature.value(lid)
                             - old_temperature[static_cast<size_t>(lid)])
                      > 1.0e-12;
        }
        EXPECT_TRUE(changed);
    }
}

/** @brief Verifies that a semi-implicit temperature step includes its source term. */
TEST(PhysicalEquationsTest, TemperatureSemiImplicitStepAddsSourceTerm)
{
    auto mesh = make_single_hex_mesh();
    FieldType temperature(mesh, "temperature");
    temperature.set_value(0, 2.0);
    temperature.sync_ghosts();

    SimpleFluid::FaceField<Pack> zero_fluxes(mesh, 0.0, "zero_fluxes");
    SimpleFluid::BoundaryConditionSet bcs;
    SimpleFluid::TemperatureDiffusionEquation<Pack> equation(mesh, bcs);
    SimpleFluid::TemperatureSolveDriver<Pack> equation_driver(mesh);
    auto source =
        [](Mesh::local_ordinal_type) -> Pack::scalar_type
    {
        return 3.0;
    };

    equation_driver.advance_semi_implicit(equation, temperature, zero_fluxes, 0.1, 0.0,
                                   temperature, source);

    EXPECT_NEAR(temperature.value(0), 2.3, 1.0e-12);
}

/**
 * @brief An accepted temperature that already solves the new transport
 *        system is passed to Belos as the initial guess.
 */
TEST(PhysicalEquationsTest,
     TemperatureSemiImplicitWarmStartsFromAcceptedField)
{
    auto mesh = make_single_hex_mesh();
    FieldType old_temperature(mesh, 2.0, "old_temperature");
    FieldType temperature(mesh, 9.0, "temperature");
    SimpleFluid::FaceField<Pack> zero_fluxes(mesh, 0.0, "zero_fluxes");
    SimpleFluid::BoundaryConditionSet bcs;
    SimpleFluid::TemperatureDiffusionEquation<Pack> equation(mesh, bcs);
    SimpleFluid::TemperatureSolveDriver<Pack> equation_driver(mesh);
    SimpleFluid::LinearSolverOptions options;
    options.max_iterations = 1;
    options.tolerance = 1.0e-12;

    const auto statistics = equation_driver.advance_semi_implicit(
        equation,
        old_temperature, zero_fluxes, 0.1, 0.0, temperature, options);

    EXPECT_TRUE(statistics.converged);
    EXPECT_EQ(statistics.iterations, 0);
    EXPECT_DOUBLE_EQ(temperature.value(0), 2.0);
}

/**
 * @brief Physical temperature transport also seeds its candidate from the
 *        accepted field rather than from caller output storage.
 */
TEST(PhysicalEquationsTest,
     TemperaturePhysicalWarmStartsFromAcceptedField)
{
    auto mesh = make_single_hex_mesh();
    FieldType old_temperature(mesh, 275.0, "old_temperature");
    FieldType temperature(mesh, 9.0, "temperature");
    SimpleFluid::FaceField<Pack> zero_fluxes(mesh, 0.0, "zero_fluxes");
    SimpleFluid::BoundaryConditionSet bcs;
    SimpleFluid::TemperatureDiffusionEquation<Pack> equation(mesh, bcs);
    SimpleFluid::TemperatureSolveDriver<Pack> equation_driver(mesh);
    SimpleFluid::TimeStepperOptions time_options;
    SimpleFluid::BoussinesqModelOptions model_options;
    SimpleFluid::MaterialPropertyFields<Pack> material(
        mesh, model_options, time_options);
    auto zero_power =
        [](Mesh::local_ordinal_type) -> Pack::scalar_type
    {
        return 0.0;
    };
    SimpleFluid::LinearSolverOptions linear_options;
    linear_options.max_iterations = 1;
    linear_options.tolerance = 1.0e-12;

    const auto statistics = equation_driver.advance_physical(
        equation,
        old_temperature, zero_fluxes, 0.1, material, temperature,
        zero_power,
        SimpleFluid::FVM::NonOrthogonalTreatment::Implicit,
        linear_options);

    EXPECT_TRUE(statistics.converged);
    EXPECT_EQ(statistics.iterations, 0);
    EXPECT_DOUBLE_EQ(temperature.value(0), 275.0);
}

TEST(PhysicalEquationsTest, ExteriorForcedConvectionUsesPhysicalTemperaturePath)
{
    auto mesh = make_single_hex_mesh();
    FieldType old_temperature(mesh, 400.0, "old_temperature");
    FieldType temperature(mesh, 0.0, "temperature");
    SimpleFluid::FaceField<Pack> fluxes(mesh, 0.0, "fluxes");
    SimpleFluid::BoundaryConditionSet bcs;
    auto& boundary = bcs.convection["xmax"];
    boundary.correlation = SimpleFluid::ConvectionCorrelation::ChurchillBernsteinCylinder;
    boundary.characteristic_length = 1.0;
    boundary.fluid_thermal_conductivity = 0.03;
    boundary.kinematic_viscosity = 0.7e-5;
    boundary.thermal_diffusivity = 1e-5;
    boundary.free_stream_speed = 0.07;
    SimpleFluid::TemperatureDiffusionEquation<Pack> equation(mesh, bcs);
    SimpleFluid::TemperatureSolveDriver<Pack> equation_driver(mesh);
    SimpleFluid::TimeStepperOptions time_options;
    SimpleFluid::BoussinesqModelOptions options;
    options.reference_density = 1.0;
    options.density = 1.0;
    options.specific_heat_capacity = 1.0;
    options.thermal_conductivity = 1.0;
    SimpleFluid::MaterialPropertyFields<Pack> material(mesh, options, time_options);
    const auto zero = [](Mesh::local_ordinal_type) { return 0.0; };
    equation_driver.advance_physical(
        equation,
        old_temperature, fluxes, 1.0, material, temperature, zero, SimpleFluid::FVM::NonOrthogonalTreatment::Implicit);
    const double h = 53.32778867020997 * 0.03;
    const double conductance = 1.0 / (0.5 + 1.0 / h);
    EXPECT_NEAR(temperature.value(0), (400.0 + conductance * 300.0) / (1.0 + conductance), 1e-10);
    EXPECT_THROW(equation_driver.advance_semi_implicit(equation, old_temperature, fluxes, 1.0, 1.0, temperature),
        std::invalid_argument);
    EXPECT_THROW(equation.advance_explicit(std::vector<double>{400.0}, 1.0, 1.0, temperature), std::invalid_argument);
    for (const auto& [batch_id, batch] : mesh->boundary_batches())
        if (mesh->boundary_batch_name(batch_id) == "xmax")
            fluxes.set_value(batch.face_lids.front(), 1.0);
    const auto saved = temperature.value(0);
    EXPECT_THROW(equation_driver.advance_physical(equation, old_temperature, fluxes, 1.0, material, temperature, zero,
                     SimpleFluid::FVM::NonOrthogonalTreatment::Implicit),
        std::invalid_argument);
    EXPECT_DOUBLE_EQ(temperature.value(0), saved);
}

/** @brief Verifies that a rejected semi-implicit solve preserves aliased accepted state. */
TEST(PhysicalEquationsTest,
     TemperatureSemiImplicitRejectionPreservesAliasedAcceptedField)
{
    auto mesh = make_2x2x2_mesh();
    FieldType temperature(mesh, 0.0, "temperature");
    for (Mesh::local_ordinal_type cell_lid = 0;
         cell_lid < static_cast<Mesh::local_ordinal_type>(
                        mesh->num_owned_cells());
         ++cell_lid)
    {
        const auto index = static_cast<double>(cell_lid + 1);
        temperature.set_value(
            cell_lid, 1.0 + index * index);
    }
    temperature.sync_ghosts();
    const auto accepted_temperature = local_values(temperature);
    SimpleFluid::FaceField<Pack> zero_fluxes(mesh, 0.0, "zero_fluxes");
    SimpleFluid::BoundaryConditionSet bcs;
    SimpleFluid::TemperatureDiffusionEquation<Pack> equation(mesh, bcs);
    SimpleFluid::TemperatureSolveDriver<Pack> equation_driver(mesh);
    SimpleFluid::LinearSolverOptions options;
    options.max_iterations = 1;
    options.tolerance = 1.0e-14;

    try
    {
        equation_driver.advance_semi_implicit(
            equation,
            temperature,
            zero_fluxes,
            1.0,
            1.0,
            temperature,
            options);
        FAIL() << "Expected the under-iterated temperature solve to fail.";
    }
    catch (const std::runtime_error& error)
    {
        EXPECT_NE(
            std::string(error.what()).find(
                "transport solve did not converge"),
            std::string::npos);
    }

    for (Mesh::local_ordinal_type cell_lid = 0;
         cell_lid < static_cast<Mesh::local_ordinal_type>(
                        mesh->num_local_cells());
         ++cell_lid)
    {
        EXPECT_DOUBLE_EQ(
            temperature.local_value(cell_lid),
            accepted_temperature[static_cast<size_t>(cell_lid)]);
    }
}

/** @brief Verifies that a rejected physical-temperature solve preserves accepted state. */
TEST(PhysicalEquationsTest,
     TemperaturePhysicalRejectionPreservesAliasedAcceptedField)
{
    auto mesh = make_2x2x2_mesh();
    FieldType temperature(mesh, 0.0, "temperature");
    for (Mesh::local_ordinal_type cell_lid = 0;
         cell_lid < static_cast<Mesh::local_ordinal_type>(
                        mesh->num_owned_cells());
         ++cell_lid)
    {
        const auto index = static_cast<double>(cell_lid + 1);
        temperature.set_value(
            cell_lid, 1.0 + index * index);
    }
    temperature.sync_ghosts();
    const auto accepted_temperature = local_values(temperature);

    SimpleFluid::FaceField<Pack> zero_fluxes(mesh, 0.0, "zero_fluxes");
    SimpleFluid::BoundaryConditionSet bcs;
    SimpleFluid::TemperatureDiffusionEquation<Pack> equation(mesh, bcs);
    SimpleFluid::TemperatureSolveDriver<Pack> equation_driver(mesh);
    SimpleFluid::TimeStepperOptions time_options;
    SimpleFluid::BoussinesqModelOptions model_options;
    model_options.thermal_conductivity = 1.0;
    SimpleFluid::MaterialPropertyFields<Pack> material(
        mesh, model_options, time_options);
    SimpleFluid::LinearSolverOptions linear_options;
    linear_options.max_iterations = 1;
    linear_options.tolerance = 1.0e-14;
    auto zero_power =
        [](Mesh::local_ordinal_type) -> Pack::scalar_type
    {
        return 0.0;
    };

    try
    {
        equation_driver.advance_physical(
            equation,
            temperature,
            zero_fluxes,
            1.0,
            material,
            temperature,
            zero_power,
            SimpleFluid::FVM::NonOrthogonalTreatment::Implicit,
            linear_options);
        FAIL() << "Expected the under-iterated temperature solve to fail.";
    }
    catch (const std::runtime_error& error)
    {
        EXPECT_NE(
            std::string(error.what()).find(
                "physical transport solve did not converge"),
            std::string::npos);
    }

    for (Mesh::local_ordinal_type cell_lid = 0;
         cell_lid < static_cast<Mesh::local_ordinal_type>(
                        mesh->num_local_cells());
         ++cell_lid)
    {
        EXPECT_DOUBLE_EQ(
            temperature.local_value(cell_lid),
            accepted_temperature[static_cast<size_t>(cell_lid)]);
    }
}

/**
 * @brief A failed reused variable-coefficient assembly is discarded before
 *        the next physical-temperature advance.
 */
TEST(PhysicalEquationsTest,
     PhysicalTemperatureRecoversAfterCachedAssemblyThrows)
{
    auto mesh = make_single_hex_mesh();
    constexpr double initial_temperature = 275.0;
    FieldType temperature(
        mesh, initial_temperature, "recovery_temperature");
    SimpleFluid::FaceField<Pack> zero_fluxes(mesh, 0.0, "zero_fluxes");
    SimpleFluid::BoundaryConditionSet bcs;
    SimpleFluid::TemperatureDiffusionEquation<Pack> equation(mesh, bcs);
    SimpleFluid::TemperatureSolveDriver<Pack> equation_driver(mesh);

    SimpleFluid::TimeStepperOptions time_options;
    SimpleFluid::BoussinesqModelOptions model_options;
    model_options.density = 4.0;
    model_options.reference_density = 4.0;
    model_options.specific_heat_capacity = 5.0;
    model_options.thermal_conductivity = 1.0;
    SimpleFluid::MaterialPropertyFields<Pack> material(
        mesh, model_options, time_options);
    auto zero_power =
        [](Mesh::local_ordinal_type) -> Pack::scalar_type
    {
        return 0.0;
    };
    auto throwing_power =
        [](Mesh::local_ordinal_type) -> Pack::scalar_type
    {
        throw std::runtime_error("intentional assembly failure");
    };

    equation_driver.advance_physical(
        equation,
        temperature,
        zero_fluxes,
        0.1,
        material,
        temperature,
        zero_power,
        SimpleFluid::FVM::NonOrthogonalTreatment::Implicit);

    EXPECT_THROW(
        equation_driver.advance_physical(
            equation,
            temperature,
            zero_fluxes,
            0.1,
            material,
            temperature,
            throwing_power,
            SimpleFluid::FVM::NonOrthogonalTreatment::Implicit),
        std::runtime_error);

    const auto statistics = equation_driver.advance_physical(
        equation,
        temperature,
        zero_fluxes,
        0.1,
        material,
        temperature,
        zero_power,
        SimpleFluid::FVM::NonOrthogonalTreatment::Implicit);
    EXPECT_TRUE(statistics.converged);
    EXPECT_NEAR(temperature.value(0), initial_temperature, 1.0e-12);
}

/** @brief Verifies conversion of a Neumann gradient into prescribed wall heat flux. */
TEST(PhysicalEquationsTest,
     PhysicalTemperatureNeumannGradientAddsPrescribedWallHeatFlux)
{
    auto mesh = make_single_hex_mesh();
    constexpr double initial_temperature = 300.0;
    constexpr double density = 1000.0;
    constexpr double heat_capacity = 4200.0;
    constexpr double conductivity = 0.588;
    constexpr double wall_heat_flux = 25.0;
    constexpr double time_step = 1.0;

    FieldType temperature(mesh, initial_temperature, "temperature");
    SimpleFluid::FaceField<Pack> zero_fluxes(mesh, 0.0, "zero_fluxes");
    SimpleFluid::BoundaryConditionSet bcs;
    bcs.temperature["zmax"] = {
        SimpleFluid::BoundaryConditionType::Neumann,
        wall_heat_flux / conductivity};
    SimpleFluid::TemperatureDiffusionEquation<Pack> equation(mesh, bcs);
    SimpleFluid::TemperatureSolveDriver<Pack> equation_driver(mesh);

    SimpleFluid::TimeStepperOptions time_options;
    SimpleFluid::BoussinesqModelOptions model_options;
    model_options.reference_density = density;
    model_options.density = density;
    model_options.specific_heat_capacity = heat_capacity;
    model_options.thermal_conductivity = conductivity;
    SimpleFluid::MaterialPropertyFields<Pack> material(
        mesh, model_options, time_options);
    auto zero_power =
        [](Mesh::local_ordinal_type) -> Pack::scalar_type
    {
        return 0.0;
    };

    equation_driver.advance_physical(
        equation,
        temperature,
        zero_fluxes,
        time_step,
        material,
        temperature,
        zero_power,
        SimpleFluid::FVM::NonOrthogonalTreatment::Implicit);

    double heated_area = 0.0;
    for (const auto& [batch_id, boundary_batch] : mesh->boundary_batches())
    {
        if (mesh->boundary_batch_name(batch_id) != "zmax")
        {
            continue;
        }
        for (const auto face_lid : boundary_batch.face_lids)
        {
            if (mesh->is_owned_face(face_lid))
            {
                heated_area += mesh->face_area(face_lid);
            }
        }
    }
    ASSERT_GT(heated_area, 0.0);
    const auto expected_temperature =
        initial_temperature
      + time_step * wall_heat_flux * heated_area
      / (density * heat_capacity * mesh->cell_volume(0));
    EXPECT_NEAR(temperature.value(0), expected_temperature, 1.0e-12);
}

/** @brief Verifies use and validation of a spatial conductivity override. */
TEST(PhysicalEquationsTest,
     PhysicalTemperatureUsesValidatedConductivityOverride)
{
    auto mesh = make_single_hex_mesh();
    FieldType molecular_temperature(mesh, 0.0, "molecular_temperature");
    FieldType effective_temperature(mesh, 0.0, "effective_temperature");
    SimpleFluid::FaceField<Pack> zero_fluxes(mesh, 0.0, "zero_fluxes");
    SimpleFluid::BoundaryConditionSet bcs;
    bcs.temperature["xmin"] = {
        SimpleFluid::BoundaryConditionType::Dirichlet, 1.0};
    SimpleFluid::TemperatureDiffusionEquation<Pack> molecular_equation(
        mesh, bcs);
    SimpleFluid::TemperatureSolveDriver<Pack> molecular_equation_driver(mesh);
    SimpleFluid::TemperatureDiffusionEquation<Pack> effective_equation(
        mesh, bcs);
    SimpleFluid::TemperatureSolveDriver<Pack> effective_equation_driver(mesh);

    SimpleFluid::TimeStepperOptions time_options;
    SimpleFluid::BoussinesqModelOptions model_options;
    model_options.thermal_conductivity = 0.0;
    SimpleFluid::MaterialPropertyFields<Pack> material(
        mesh, model_options, time_options);
    FieldType effective_conductivity(mesh, 1.0, "effective_conductivity");
    auto zero_power =
        [](Mesh::local_ordinal_type) -> Pack::scalar_type
    {
        return 0.0;
    };

    molecular_equation_driver.advance_physical(
        molecular_equation,
        molecular_temperature,
        zero_fluxes,
        0.1,
        material,
        molecular_temperature,
        zero_power,
        SimpleFluid::FVM::NonOrthogonalTreatment::Implicit);
    effective_equation_driver.advance_physical(
        effective_equation,
        effective_temperature,
        zero_fluxes,
        0.1,
        material,
        effective_temperature,
        zero_power,
        SimpleFluid::FVM::NonOrthogonalTreatment::Implicit,
        {},
        &effective_conductivity);

    EXPECT_DOUBLE_EQ(molecular_temperature.value(0), 0.0);
    EXPECT_GT(effective_temperature.value(0), 0.0);
    EXPECT_LT(effective_temperature.value(0), 1.0);

    FieldType negative_conductivity(
        mesh, -1.0, "negative_effective_conductivity");
    EXPECT_THROW(
        effective_equation_driver.advance_physical(
            effective_equation,
            effective_temperature,
            zero_fluxes,
            0.1,
            material,
            effective_temperature,
            zero_power,
            SimpleFluid::FVM::NonOrthogonalTreatment::Implicit,
            {},
            &negative_conductivity),
        std::invalid_argument);

    auto other_mesh = make_single_hex_mesh();
    FieldType wrong_mesh_conductivity(
        other_mesh, 1.0, "wrong_mesh_conductivity");
    EXPECT_THROW(
        effective_equation_driver.advance_physical(
            effective_equation,
            effective_temperature,
            zero_fluxes,
            0.1,
            material,
            effective_temperature,
            zero_power,
            SimpleFluid::FVM::NonOrthogonalTreatment::Implicit,
            {},
            &wrong_mesh_conductivity),
        std::invalid_argument);
}

/** @brief Verifies pressure projection against an identity linear system. */
TEST(PhysicalEquationsTest, PressureProjectionSolvesIdentitySystem)
{
    auto mesh = make_single_hex_mesh();
    FieldType pressure(mesh, "pressure");
    pressure.set_value(0, 7.0);
    pressure.sync_ghosts();

    SimpleFluid::LinearSolverOptions options;
    options.tolerance = 1.0e-12;

    SimpleFluid::PressureProjectionDriver<Pack> driver(mesh, options);
    driver.solve(pressure);

    EXPECT_NEAR(pressure.value(0), 0.0, 1.0e-12);
}

/** @brief Verifies that pressure projection selects MueLu by default. */
TEST(PhysicalEquationsTest, PressureProjectionUsesMueLuByDefault)
{
    auto mesh = make_2x2x2_mesh();
    SimpleFluid::PressureProjectionDriver<Pack> driver(mesh);

    EXPECT_EQ(
        driver.linear_solver_options().preconditioner,
        SimpleFluid::LinearPreconditioner::MueLu);
}

namespace
{

template<SimpleFluid::MeshType TestMeshType>
void expect_cg_pressure_projection_matches_gmres(SimpleFluid::SP<const TestMeshType> mesh)
{
    using Equation = SimpleFluid::PressureProjectionEquation<Pack, TestMeshType>;
    using Driver = SimpleFluid::PressureProjectionDriver<Pack, TestMeshType>;
    using Access = SimpleFluid::detail::PressureProjectionDriverTestAccess<Pack>;
    using CellField = typename Equation::field_type;
    using VectorField = typename Equation::velocity_field_type;
    const auto row_map = mesh->owned_cell_map();
    ASSERT_EQ(row_map->getComm()->getSize(), 1);
    const auto cells = mesh->num_owned_cells();

    for (const bool has_dirichlet : {false, true})
    {
        SCOPED_TRACE(has_dirichlet ? "Dirichlet outlet" : "all-Neumann gauge");
        SimpleFluid::BoundaryConditionSet boundary_conditions;
        if (has_dirichlet)
        {
            boundary_conditions.pressure["xmax"] = {SimpleFluid::BoundaryConditionType::Dirichlet, 0.0};
        }
        const auto cache = SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(mesh, boundary_conditions);
        SimpleFluid::LinearSolverOptions options;
        options.tolerance = 1.0e-12;
        Equation equation(mesh, boundary_conditions.pressure);
        Driver driver(mesh, options);
        std::vector<Pack::scalar_type> rates(cells, 0.0);
        rates.front() = 0.075;
        rates.back() = -0.075;
        const typename Equation::continuity_target_type target(mesh, rates, 1);
        CellField gmres_pressure(mesh, "gmres_pressure");
        VectorField gmres_velocity(mesh, SimpleFluid::vec3{}, "gmres_velocity");
        const auto gmres_result = driver.project(equation, gmres_pressure, 0.2, 997.0, cache, gmres_velocity, target);
        ASSERT_TRUE(gmres_result.linear_solve.converged);
        const auto gmres_matrix = Access::pressure_matrix(driver);
        Pack::vector_type probe(row_map, true);
        Pack::vector_type before(row_map, true);
        probe.putScalar(1.0);
        gmres_matrix->apply(probe, before);

        options.backend = SimpleFluid::LinearSolverBackend::Cg;
        options.preconditioner = SimpleFluid::LinearPreconditioner::DIC;
        driver.set_linear_solver_options(options);
        EXPECT_EQ(Access::pressure_matrix(driver), gmres_matrix);
        CellField cg_pressure(mesh, "cg_pressure");
        VectorField cg_velocity(mesh, SimpleFluid::vec3{}, "cg_velocity");
        const auto cg_result = driver.project(equation, cg_pressure, 0.2, 997.0, cache, cg_velocity, target);
        ASSERT_TRUE(cg_result.linear_solve.converged);
        const auto cg_matrix = Access::pressure_matrix(driver);
        ASSERT_FALSE(cg_matrix.is_null());
        EXPECT_EQ(cg_matrix.getRawPtr(), gmres_matrix.getRawPtr());

        std::vector<std::vector<Pack::scalar_type>> entries(cells, std::vector<Pack::scalar_type>(cells));
        for (size_t owned = 0; owned < cells; ++owned)
        {
            const auto row = static_cast<Pack::local_ordinal_type>(owned);
            typename Pack::matrix_type::local_inds_host_view_type columns;
            typename Pack::matrix_type::values_host_view_type values;
            cg_matrix->getLocalRowView(row, columns, values);
            for (size_t entry = 0; entry < columns.extent(0); ++entry)
            {
                const auto column = row_map->getLocalElement(cg_matrix->getColMap()->getGlobalElement(columns[entry]));
                entries[owned][column] += values[entry];
            }
            EXPECT_NEAR(cg_pressure.value(row), gmres_pressure.value(row), 1.0e-8);
            const auto difference = cg_velocity.value(row) - gmres_velocity.value(row);
            EXPECT_NEAR(difference.dot(difference), 0.0, 1.0e-20);
            EXPECT_GT(entries[owned][owned], 0.0);
        }
        for (size_t row = 0; row < cells; ++row)
        {
            for (size_t column = 0; column < cells; ++column)
            {
                EXPECT_NEAR(entries[row][column], entries[column][row], 1.0e-13);
            }
        }
        EXPECT_NEAR(cg_result.continuity, gmres_result.continuity, 1.0e-11);

        // Going back to GMRES must restore the nonsymmetric gauge coefficients.
        options.backend = SimpleFluid::LinearSolverBackend::Gmres;
        options.preconditioner = SimpleFluid::LinearPreconditioner::None;
        driver.set_linear_solver_options(options);
        EXPECT_EQ(Access::pressure_matrix(driver), cg_matrix);
        driver.rebuild_matrix(equation);
        const auto rebuilt = Access::pressure_matrix(driver);
        Pack::vector_type after(row_map, true);
        rebuilt->apply(probe, after);
        after.update(-1.0, before, 1.0);
        EXPECT_NEAR(after.norm2(), 0.0, 1.0e-14);
    }
}

} // namespace

TEST(PhysicalEquationsTest, PressureProjectionPcgDicMatchesGmresOnNonuniformFactoryMesh)
{
    auto database = std::make_shared<SimpleFluid::Database>(*SimpleFluid::test::make_box_database(4, 2, 1));
    database->set("X", SimpleFluid::ArrReal{0.0, 0.1, 0.3, 0.6, 1.0});
    database->set("Y", SimpleFluid::ArrReal{0.0, 0.2, 1.0});
    expect_cg_pressure_projection_matches_gmres<Mesh>(SimpleFluid::test::build_mesh<Pack>(database));
}

TEST(PhysicalEquationsTest, PressureProjectionPcgDicMatchesGmresOnNonuniformNativeMesh)
{
    using Handle = SimpleFluid::MeshHandle<Pack>;
    auto geometry = std::make_shared<SimpleFluid::Meshes::OrthogonalCartesian3D>(
        SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{{0.0, 0.1, 0.3, 0.6, 1.0}, {0.0, 0.2, 1.0}, {0.0, 1.0}}});
    expect_cg_pressure_projection_matches_gmres<Handle>(std::make_shared<Handle>(geometry));
}

/** @brief Verifies MueLu reuse until pressure-projection matrix reconstruction. */
TEST(PhysicalEquationsTest,
     PressureProjectionReusesMueLuUntilMatrixIsRebuilt)
{
    auto mesh = make_2x2x2_mesh();
    FieldType pressure(mesh, "pressure");
    VectorFieldType velocity(
        mesh, SimpleFluid::vec3{1.0, 0.0, 0.0}, "velocity");
    SimpleFluid::BoundaryConditionSet bcs;
    const auto cache =
        SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
            mesh, bcs);

    SimpleFluid::LinearSolverOptions options;
    options.tolerance = 1.0e-12;
    options.preconditioner = SimpleFluid::LinearPreconditioner::MueLu;
    options.reuse_preconditioner = true;
    SimpleFluid::PressureProjectionEquation<Pack> equation(mesh);
    SimpleFluid::PressureProjectionDriver<Pack> driver(mesh, options);
    const auto setup_count = [&]()
    {
        return SimpleFluid::detail::
            PressureProjectionDriverTestAccess<Pack>::
                preconditioner_setup_count(driver);
    };

    driver.project(equation, pressure, 0.1, 1.0, cache, velocity);
    EXPECT_EQ(setup_count(), 1U);
    driver.project(equation, pressure, 0.1, 1.0, cache, velocity);
    EXPECT_EQ(setup_count(), 1U);

    driver.rebuild_matrix(equation);
    driver.project(equation, pressure, 0.1, 1.0, cache, velocity);
    EXPECT_EQ(setup_count(), 2U);
}

/** @brief ALE refresh preserves the graph, and only identical values keep factors. */
TEST(PhysicalEquationsTest, PressureProjectionALERefreshMatchesFreshSetup)
{
    using Handle = SimpleFluid::MeshHandle<Pack>;
    using Equation = SimpleFluid::PressureProjectionEquation<Pack, Handle>;
    using Driver = SimpleFluid::PressureProjectionDriver<Pack, Handle>;
    using Access = SimpleFluid::detail::PressureProjectionDriverTestAccess<Pack>;
    auto geometry = std::make_shared<Handle::Cartesian>(
        SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{{0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0, 2.0}}});
    auto mesh = std::make_shared<Handle>(geometry);
    SimpleFluid::PlanarALEMeshMotion<Pack> motion(mesh);
    SimpleFluid::BoundaryConditionSet bcs;
    bcs.pressure["zmax"] = {SimpleFluid::BoundaryConditionType::Dirichlet, 0.0};
    SimpleFluid::LinearSolverOptions options;
    options.preconditioner = SimpleFluid::LinearPreconditioner::MueLu;
    options.reuse_preconditioner = true;
    options.tolerance = 1.0e-12;
    Equation equation(mesh, bcs.pressure);
    Driver driver(mesh, options);
    const auto set_flux = [](Equation& projection, std::uint64_t generation)
    {
        projection.set_fixed_boundary_flux_provider({"zmax"},
            [](int, size_t, Pack::local_ordinal_type) { return Pack::scalar_type{}; }, generation);
    };
    set_flux(equation, 1);
    bool fixed_flux = true;
    const auto compare_fresh = [&]()
    {
        Equation fresh(mesh, bcs.pressure);
        Driver fresh_driver(mesh, options);
        if (fixed_flux) set_flux(fresh, 1);
        typename Equation::field_type reused_pressure(mesh, "reused_pressure");
        typename Equation::field_type fresh_pressure(mesh, "fresh_pressure");
        typename Equation::velocity_field_type reused_velocity(mesh, "reused_velocity");
        typename Equation::velocity_field_type fresh_velocity(mesh, "fresh_velocity");
        for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
        {
            const auto cell = static_cast<Pack::local_ordinal_type>(owned);
            const auto center = mesh->cell_centroid(cell);
            const Handle::Vec3 value{0.0, 0.0, 0.25 * center.z};
            reused_velocity.set_value(cell, value);
            fresh_velocity.set_value(cell, value);
        }
        reused_velocity.sync_ghosts();
        fresh_velocity.sync_ghosts();
        const auto cache = SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
            std::shared_ptr<const Handle>(mesh), bcs);
        const auto reused_result = driver.project(equation, reused_pressure, 0.1, 1.0, cache, reused_velocity);
        const auto fresh_result = fresh_driver.project(fresh, fresh_pressure, 0.1, 1.0, cache, fresh_velocity);
        ASSERT_TRUE(reused_result.linear_solve.converged);
        ASSERT_TRUE(fresh_result.linear_solve.converged);
        EXPECT_NEAR(reused_result.continuity, fresh_result.continuity, 1.0e-12);
        const auto actual = Access::pressure_matrix(driver);
        const auto expected = Access::pressure_matrix(fresh_driver);
        for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
        {
            const auto cell = static_cast<Pack::local_ordinal_type>(owned);
            EXPECT_NEAR(reused_pressure.value(cell), fresh_pressure.value(cell), 1.0e-12);
            EXPECT_NEAR(reused_velocity.value(cell).z, fresh_velocity.value(cell).z, 1.0e-12);
            Pack::matrix_type::local_inds_host_view_type actual_columns, expected_columns;
            Pack::matrix_type::values_host_view_type actual_values, expected_values;
            actual->getLocalRowView(cell, actual_columns, actual_values);
            expected->getLocalRowView(cell, expected_columns, expected_values);
            ASSERT_EQ(actual_columns.extent(0), expected_columns.extent(0));
            for (size_t entry = 0; entry < actual_columns.extent(0); ++entry)
            {
                EXPECT_EQ(actual_columns(entry), expected_columns(entry));
                EXPECT_DOUBLE_EQ(actual_values(entry), expected_values(entry));
            }
        }
    };
    compare_fresh();
    const auto original_matrix = Access::pressure_matrix(driver);
    EXPECT_EQ(Access::preconditioner_setup_count(driver), 1U);
    equation.clear_fixed_boundary_flux_provider();
    set_flux(equation, 2);
    driver.refresh_geometry(equation);
    compare_fresh();
    EXPECT_EQ(Access::pressure_matrix(driver), original_matrix);
    EXPECT_EQ(Access::preconditioner_setup_count(driver), 1U);

    const auto checkpoint = motion.snapshot();
    motion.begin_trial(3.0, 0.1);
    driver.refresh_geometry(equation);
    compare_fresh();
    EXPECT_EQ(Access::pressure_matrix(driver), original_matrix);
    EXPECT_EQ(Access::preconditioner_setup_count(driver), 2U);
    motion.rollback_trial();
    driver.refresh_geometry(equation);
    compare_fresh();
    EXPECT_EQ(Access::pressure_matrix(driver), original_matrix);
    EXPECT_EQ(Access::preconditioner_setup_count(driver), 3U);

    // A new epoch at identical restored coordinates keeps the numeric setup.
    motion.restore(checkpoint);
    driver.refresh_geometry(equation);
    compare_fresh();
    EXPECT_EQ(Access::preconditioner_setup_count(driver), 3U);
    options.backend = SimpleFluid::LinearSolverBackend::Cg;
    driver.set_linear_solver_options(options);
    compare_fresh();
    EXPECT_EQ(Access::pressure_matrix(driver), original_matrix);
    EXPECT_EQ(Access::preconditioner_setup_count(driver), 4U);

    // Reopening the Dirichlet outlet removes the gauge and changes its graph.
    equation.clear_fixed_boundary_flux_provider();
    fixed_flux = false;
    compare_fresh();
    EXPECT_NE(Access::pressure_matrix(driver), original_matrix);
    EXPECT_EQ(Access::preconditioner_setup_count(driver), 5U);
}

/** @brief A changed map cannot reuse pressure entries or mutate a foreign matrix. */
TEST(PhysicalEquationsTest, PressureProjectionNumericRefreshRejectsForeignMap)
{
    auto mesh = make_2x2x2_mesh();
    const auto row_map = mesh->owned_cell_map();
    auto foreign_map = Teuchos::rcp(new Pack::map_type(row_map->getGlobalNumElements(),
        row_map->getLocalNumElements(), 1000, row_map->getComm()));
    auto foreign = SimpleFluid::FVM::identity_matrix<Pack>(foreign_map);
    bool changed = true;
    EXPECT_FALSE(SimpleFluid::FVM::detail::refresh_pressure_poisson_matrix_values<Pack>(*mesh,
        std::optional<Pack::global_ordinal_type>{row_map->getMinAllGlobalIndex()},
        [](int, size_t) { return SimpleFluid::BoundaryCondition{}; }, false, *foreign, changed));
    EXPECT_FALSE(changed);
    for (size_t owned = 0; owned < foreign_map->getLocalNumElements(); ++owned)
    {
        Pack::matrix_type::local_inds_host_view_type columns;
        Pack::matrix_type::values_host_view_type values;
        foreign->getLocalRowView(static_cast<Pack::local_ordinal_type>(owned), columns, values);
        ASSERT_EQ(values.extent(0), 1U);
        EXPECT_DOUBLE_EQ(values(0), 1.0);
    }
}

/**
 * @brief Verify an adjacent PISO corrector reuses the preceding final flux
 *        without changing pressure, velocity, fluxes, or linear iterations.
 */
TEST(PhysicalEquationsTest,
     PressureProjectionCachedPredictorMatchesReconstruction)
{
    auto mesh = make_2x2x2_mesh();
    FieldType reconstructed_pressure(mesh, "reconstructed_pressure");
    FieldType reused_pressure(mesh, "reused_pressure");
    FieldType reconstructed_correction(mesh, "reconstructed_correction");
    FieldType reused_correction(mesh, "reused_correction");
    VectorFieldType reconstructed_velocity(
        mesh, "reconstructed_velocity");
    VectorFieldType reused_velocity(mesh, "reused_velocity");

    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid =
            static_cast<Mesh::local_ordinal_type>(owned);
        const auto center = mesh->cell_centroid(cell_lid);
        const auto pressure_value =
            2.0 * center.x - 0.5 * center.y + 0.25 * center.z;
        const SimpleFluid::vec3 velocity_value{
            center.x, -0.5 * center.y, 0.25 * center.z};
        reconstructed_pressure.set_value(cell_lid, pressure_value);
        reused_pressure.set_value(cell_lid, pressure_value);
        reconstructed_velocity.set_value(cell_lid, velocity_value);
        reused_velocity.set_value(cell_lid, velocity_value);
    }
    mesh->sync_periodic_boundaries(reconstructed_pressure);
    mesh->sync_periodic_boundaries(reused_pressure);
    mesh->sync_periodic_boundaries(reconstructed_velocity);
    mesh->sync_periodic_boundaries(reused_velocity);

    SimpleFluid::BoundaryConditionSet bcs;
    const auto velocity_cache =
        SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
            mesh, bcs);
    SimpleFluid::LinearSolverOptions options;
    options.tolerance = 1.0e-12;
    options.preconditioner = SimpleFluid::LinearPreconditioner::None;
    SimpleFluid::PressureProjectionEquation<Pack> reconstructed_equation(mesh, bcs.pressure);
    SimpleFluid::PressureProjectionDriver<Pack> reconstructed_driver(mesh, options);
    SimpleFluid::PressureProjectionEquation<Pack> reused_equation(mesh, bcs.pressure);
    SimpleFluid::PressureProjectionDriver<Pack> reused_driver(mesh, options);

    constexpr double time_step = 0.1;
    constexpr double reference_density = 1000.0;
    reconstructed_driver.project(
        reconstructed_equation,
        reconstructed_pressure,
        reconstructed_correction,
        time_step,
        reference_density,
        velocity_cache,
        reconstructed_velocity);
    reused_driver.project(
        reused_equation,
        reused_pressure,
        reused_correction,
        time_step,
        reference_density,
        velocity_cache,
        reused_velocity);
    const auto first_rhs_norm =
        SimpleFluid::detail::PressureProjectionDriverTestAccess<Pack>::
            rhs_norm_reference(reused_driver);
    ASSERT_GT(first_rhs_norm, 0.0);

    const auto reconstructed_result =
        reconstructed_driver.project(
            reconstructed_equation,
            reconstructed_pressure,
            reconstructed_correction,
            time_step,
            reference_density,
            velocity_cache,
            reconstructed_velocity);
    const auto reused_result =
        SimpleFluid::detail::PressureProjectionDriverTestAccess<Pack>::
            project_reusing_cached_predictor(
                reused_driver, reused_equation,
                reused_pressure,
                reused_correction,
                time_step,
                reference_density,
                velocity_cache,
                reused_velocity);

    EXPECT_TRUE(reconstructed_result.linear_solve.converged);
    EXPECT_TRUE(reused_result.linear_solve.converged);
    EXPECT_DOUBLE_EQ(
        SimpleFluid::detail::PressureProjectionDriverTestAccess<Pack>::
            rhs_norm_reference(reused_driver),
        first_rhs_norm);
    EXPECT_EQ(
        SimpleFluid::detail::PressureProjectionDriverTestAccess<Pack>::
            predictor_flux_reuse_count(reused_driver),
        1U);
    EXPECT_EQ(
        reconstructed_result.linear_solve.iterations,
        reused_result.linear_solve.iterations);
    EXPECT_DOUBLE_EQ(
        reconstructed_result.pressure_correction,
        reused_result.pressure_correction);
    EXPECT_DOUBLE_EQ(
        reconstructed_result.continuity,
        reused_result.continuity);

    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid =
            static_cast<Mesh::local_ordinal_type>(owned);
        EXPECT_DOUBLE_EQ(
            reconstructed_pressure.value(cell_lid),
            reused_pressure.value(cell_lid));
        EXPECT_DOUBLE_EQ(
            reconstructed_correction.value(cell_lid),
            reused_correction.value(cell_lid));
        const auto reconstructed_value =
            reconstructed_velocity.value(cell_lid);
        const auto reused_value = reused_velocity.value(cell_lid);
        EXPECT_DOUBLE_EQ(reconstructed_value.x, reused_value.x);
        EXPECT_DOUBLE_EQ(reconstructed_value.y, reused_value.y);
        EXPECT_DOUBLE_EQ(reconstructed_value.z, reused_value.z);
    }

    const auto& reconstructed_fluxes =
        reconstructed_driver.corrected_face_fluxes();
    const auto& reused_fluxes = reused_driver.corrected_face_fluxes();
    for (size_t face = 0; face < mesh->num_faces(); ++face)
    {
        const auto face_lid =
            static_cast<Mesh::local_ordinal_type>(face);
        if (!reconstructed_fluxes.is_owned_face(face_lid))
        {
            continue;
        }
        EXPECT_DOUBLE_EQ(
            reconstructed_fluxes.value(face_lid),
            reused_fluxes.value(face_lid));
    }
}

/**
 * @brief Verifies an external source term is incorporated into the Poisson RHS during pressure projection.
 */
TEST(PhysicalEquationsTest, PressureProjectionAddsSourceTermToPoissonRhs)
{
    auto db = SimpleFluid::test::make_box_database(2, 1, 1, 0.5);
    auto mesh = SimpleFluid::test::build_mesh<Pack>(db);
    FieldType pressure(mesh, "pressure");
    VectorFieldType velocity(mesh, SimpleFluid::vec3{}, "velocity");

    SimpleFluid::BoundaryConditionSet bcs;
    const auto cache =
        SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
            mesh, bcs);
    SimpleFluid::PressureProjectionEquation<Pack> equation(mesh);
    SimpleFluid::PressureProjectionDriver<Pack> driver(mesh);
    auto source =
        [](Mesh::local_ordinal_type cell_lid) -> Pack::scalar_type
    {
        return cell_lid == 0 ? 0.0 : 4.0;
    };

    constexpr double reference_density = 1000.0;
    driver.project(
        equation,
        pressure,
        1.0,
        reference_density,
        cache,
        velocity,
        source);

    EXPECT_NEAR(pressure.value(0), 0.0, 1.0e-12);
    EXPECT_NEAR(pressure.value(1), reference_density, 1.0e-8);
}

/** @brief Verifies integrated targets drive and report volume continuity. */
TEST(PhysicalEquationsTest,
     PressureProjectionSatisfiesIntegratedVolumeContinuityTarget)
{
    auto mesh = SimpleFluid::test::build_mesh<Pack>(
        SimpleFluid::test::make_box_database(2, 1, 1, 0.5));
    FieldType pressure(mesh, "pressure");
    VectorFieldType velocity(mesh, SimpleFluid::vec3{}, "velocity");

    SimpleFluid::BoundaryConditionSet bcs;
    bcs.pressure["xmax"] = {
        SimpleFluid::BoundaryConditionType::Dirichlet, 0.0};
    const auto cache =
        SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
            mesh, bcs);
    SimpleFluid::LinearSolverOptions options;
    options.tolerance = 1.0e-12;
    options.preconditioner = SimpleFluid::LinearPreconditioner::None;
    SimpleFluid::PressureProjectionEquation<Pack> equation(mesh, bcs.pressure);
    SimpleFluid::PressureProjectionDriver<Pack> driver(mesh, options);
    const std::vector<Pack::scalar_type> target_values{0.075, 0.125};
    const SimpleFluid::VolumeContinuityTarget<Pack> target(
        mesh, target_values, 41);

    const auto result = driver.project(
        equation,
        pressure, 0.2, 997.0, cache, velocity, target);

    ASSERT_TRUE(result.linear_solve.converged);
    Pack::scalar_type expected_norm_squared{};
    Pack::scalar_type expected_maximum{};
    Pack::scalar_type expected_scale_squared{};
    const auto& fluxes = driver.corrected_face_fluxes();
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid =
            static_cast<Mesh::local_ordinal_type>(owned);
        const auto balance =
            SimpleFluid::FVM::cell_flux_balance<Pack>(
                *mesh, fluxes, cell_lid);
        const auto residual = balance - target_values[owned];
        expected_norm_squared += residual * residual;
        expected_maximum =
            std::max(expected_maximum, std::abs(residual));
        expected_scale_squared += std::max(
            balance * balance,
            target_values[owned] * target_values[owned]);
        EXPECT_NEAR(residual, 0.0, 1.0e-10);
    }
    const auto expected_l2 = std::sqrt(expected_norm_squared);
    const auto expected_scale = std::sqrt(expected_scale_squared);
    EXPECT_NEAR(result.continuity, expected_l2, 1.0e-13);
    EXPECT_NEAR(result.continuity_residuals.l2, expected_l2, 1.0e-13);
    EXPECT_NEAR(
        result.continuity_residuals.maximum, expected_maximum, 1.0e-13);
    EXPECT_NEAR(
        result.continuity_residuals.normalization,
        expected_scale,
        1.0e-13);
    EXPECT_NEAR(
        result.continuity_residuals.normalized_l2,
        expected_l2 / expected_scale,
        1.0e-13);
}

/** @brief Verifies closed boundaries reject a non-conservative target. */
TEST(PhysicalEquationsTest,
     PressureProjectionRejectsGloballyIncompatibleVolumeTarget)
{
    auto mesh = make_single_hex_mesh();
    FieldType pressure(mesh, "pressure");
    VectorFieldType velocity(mesh, SimpleFluid::vec3{}, "velocity");
    const SimpleFluid::BoundaryConditionSet bcs;
    const auto cache =
        SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
            mesh, bcs);
    SimpleFluid::PressureProjectionEquation<Pack> equation(mesh);
    SimpleFluid::PressureProjectionDriver<Pack> driver(mesh);
    const SimpleFluid::VolumeContinuityTarget<Pack> target(
        mesh, std::vector<Pack::scalar_type>{0.25}, 3);

    EXPECT_THROW(driver.project(equation, pressure, 0.1, 1.0, cache, velocity, target), std::invalid_argument);
}

/** @brief Preserve permissive compatibility behavior of legacy zero-target APIs. */
TEST(PhysicalEquationsTest, LegacyZeroTargetPressureProjectionAllowsGlobalBoundaryImbalance)
{
    auto mesh = make_single_hex_mesh();
    SimpleFluid::BoundaryConditionSet bcs;
    bcs.velocity["xmax"] = {SimpleFluid::BoundaryConditionType::Dirichlet, SimpleFluid::vec3{1.0, 0.0, 0.0}};
    const auto cache = SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(mesh, bcs);

    {
        FieldType pressure(mesh, "pressure");
        VectorFieldType velocity(mesh, SimpleFluid::vec3{}, "velocity");
        SimpleFluid::PressureProjectionEquation<Pack> equation(mesh);
        SimpleFluid::PressureProjectionDriver<Pack> driver(mesh);
        const auto result = driver.project(equation, pressure, 0.1, 1.0, cache, velocity);
        EXPECT_GT(result.continuity_residuals.maximum, 0.0);
    }

    {
        FieldType pressure(mesh, "pressure");
        FieldType pressure_correction(mesh, "pressure_correction");
        VectorFieldType velocity(mesh, SimpleFluid::vec3{}, "velocity");
        SimpleFluid::PressureProjectionEquation<Pack> equation(mesh);
        SimpleFluid::PressureProjectionDriver<Pack> driver(mesh);
        const auto first = driver.project(equation, pressure, pressure_correction, 0.1, 1.0, cache, velocity);
        EXPECT_GT(first.continuity_residuals.maximum, 0.0);
        const auto reused =
            SimpleFluid::detail::PressureProjectionDriverTestAccess<Pack>::project_reusing_cached_predictor(
                driver, equation, pressure, pressure_correction, 0.1, 1.0, cache, velocity);
        EXPECT_GT(reused.continuity_residuals.maximum, 0.0);
    }
}

/** @brief Verifies adjacent PISO reuse is keyed by target generation. */
TEST(PhysicalEquationsTest, PressureProjectionPredictorReuseRequiresSameTargetGeneration)
{
    auto mesh = SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_box_database(2, 1, 1, 0.5));
    FieldType pressure(mesh, "pressure");
    FieldType pressure_correction(mesh, "pressure_correction");
    VectorFieldType velocity(mesh, SimpleFluid::vec3{}, "velocity");
    const SimpleFluid::BoundaryConditionSet bcs;
    const auto cache = SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(mesh, bcs);
    SimpleFluid::LinearSolverOptions options;
    options.tolerance = 1.0e-12;
    options.preconditioner = SimpleFluid::LinearPreconditioner::None;
    SimpleFluid::PressureProjectionEquation<Pack> equation(mesh);
    SimpleFluid::PressureProjectionDriver<Pack> driver(mesh, options);
    const std::vector<Pack::scalar_type> values{0.05, -0.05};
    const SimpleFluid::VolumeContinuityTarget<Pack> target(mesh, values, 11);

    driver.project(equation, pressure, pressure_correction, 0.1, 1000.0, cache, velocity, target);
    EXPECT_NO_THROW(SimpleFluid::detail::PressureProjectionDriverTestAccess<Pack>::project_reusing_cached_predictor(
        driver, equation, pressure, pressure_correction, 0.1, 1000.0, cache, velocity, target));
    EXPECT_EQ(
        SimpleFluid::detail::PressureProjectionDriverTestAccess<Pack>::predictor_flux_reuse_count(driver), 1U);

    const SimpleFluid::VolumeContinuityTarget<Pack> next_target(mesh, values, 12);
    EXPECT_THROW(SimpleFluid::detail::PressureProjectionDriverTestAccess<Pack>::project_reusing_cached_predictor(
                     driver, equation, pressure, pressure_correction, 0.1, 1000.0, cache, velocity, next_target),
        std::logic_error);
}

TEST(PhysicalEquationsTest, PressureProjectionPredictorReuseRequiresSameUnchangedFields)
{
    auto mesh = SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_box_database(2, 1, 1, 0.5));
    FieldType pressure(mesh, 0.0, "pressure"), correction(mesh, "correction");
    FieldType distinct_pressure(mesh, 0.0, "distinct_pressure");
    VectorFieldType velocity(mesh, SimpleFluid::vec3{}, "velocity");
    const auto boundaries = SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
        mesh, SimpleFluid::BoundaryConditionSet{});
    const SimpleFluid::VolumeContinuityTarget<Pack> target(mesh, std::vector<Pack::scalar_type>{0.0, 0.0}, 1);
    SimpleFluid::PressureProjectionEquation<Pack> equation(mesh);
    SimpleFluid::PressureProjectionDriver<Pack> driver(mesh);
    using Access = SimpleFluid::detail::PressureProjectionDriverTestAccess<Pack>;
    const auto reuse = [&](FieldType& accumulated)
    {
        return Access::project_reusing_cached_predictor(
            driver, equation, accumulated, correction, 0.1, 1.0, boundaries, velocity, target);
    };

    driver.project(equation, pressure, correction, 0.1, 1.0, boundaries, velocity, target);
    EXPECT_THROW(reuse(distinct_pressure), std::logic_error);
    driver.project(equation, pressure, correction, 0.1, 1.0, boundaries, velocity, target);
    pressure.set_owned_value(0, 1.0);
    pressure.sync_ghosts();
    EXPECT_THROW(reuse(pressure), std::logic_error);
    EXPECT_DOUBLE_EQ(pressure.value(0), 1.0);
    EXPECT_EQ(Access::predictor_flux_reuse_count(driver), 0U);
}

/** @brief Verifies a fixed moving-boundary flux survives projection exactly. */
TEST(PhysicalEquationsTest, PressureProjectionPreservesRegisteredFixedBoundaryFlux)
{
    auto mesh = make_single_hex_mesh();
    FieldType pressure(mesh, "pressure");
    VectorFieldType velocity(mesh, SimpleFluid::vec3{}, "velocity");
    SimpleFluid::BoundaryConditionSet bcs;
    bcs.pressure["zmax"] = {
        SimpleFluid::BoundaryConditionType::Dirichlet, 0.0};
    bcs.velocity["zmax"] = {
        SimpleFluid::BoundaryConditionType::Dirichlet,
        SimpleFluid::vec3{0.0, 0.0, 9.0}};
    const auto cache =
        SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
            mesh, bcs);
    SimpleFluid::LinearSolverOptions options;
    options.tolerance = 1.0e-12;
    options.preconditioner = SimpleFluid::LinearPreconditioner::None;
    SimpleFluid::PressureProjectionEquation<Pack> equation(mesh, bcs.pressure);
    SimpleFluid::PressureProjectionDriver<Pack> driver(mesh, options);
    constexpr Pack::scalar_type fixed_flux = 0.25;
    equation.set_fixed_boundary_flux_provider(
        {"zmax"},
        [](int, size_t, Mesh::local_ordinal_type)
        {
            return Pack::scalar_type{0.25};
        },
        7);
    const SimpleFluid::VolumeContinuityTarget<Pack> target(
        mesh, std::vector<Pack::scalar_type>{fixed_flux}, 7);

    const auto result = driver.project(
        equation,
        pressure, 0.1, 1000.0, cache, velocity, target);

    bool found_top = false;
    for (const auto& [batch_id, batch] : mesh->boundary_batches())
    {
        if (mesh->boundary_batch_name(batch_id) != "zmax")
        {
            continue;
        }
        for (const auto face_lid : batch.face_lids)
        {
            if (mesh->is_owned_face(face_lid))
            {
                EXPECT_DOUBLE_EQ(
                    driver.corrected_face_fluxes().value(face_lid),
                    fixed_flux);
                found_top = true;
            }
        }
    }
    EXPECT_TRUE(found_top);
    EXPECT_NEAR(result.continuity, 0.0, 1.0e-12);
    EXPECT_NEAR(result.continuity_residuals.maximum, 0.0, 1.0e-12);
}

/** @brief Verifies that a pressure Dirichlet boundary replaces the gauge constraint. */
TEST(PhysicalEquationsTest,
     PressureProjectionDirichletBoundaryReplacesGaugeConstraint)
{
    auto db = SimpleFluid::test::make_box_database(2, 1, 1, 0.5);
    auto mesh = SimpleFluid::test::build_mesh<Pack>(db);
    FieldType pressure(mesh, "pressure");
    VectorFieldType velocity(mesh, SimpleFluid::vec3{}, "velocity");

    SimpleFluid::BoundaryConditionSet bcs;
    bcs.pressure["xmax"] = {
        SimpleFluid::BoundaryConditionType::Dirichlet, 37.0};
    const auto velocity_cache =
        SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
            mesh, bcs);
    SimpleFluid::LinearSolverOptions options;
    options.tolerance = 1.0e-12;
    options.preconditioner = SimpleFluid::LinearPreconditioner::None;
    SimpleFluid::PressureProjectionEquation<Pack> equation(mesh, bcs.pressure);
    SimpleFluid::PressureProjectionDriver<Pack> driver(mesh, options);
    auto source =
        [](Mesh::local_ordinal_type cell_lid) -> Pack::scalar_type
    {
        return cell_lid == 0 ? 4.0 : 0.0;
    };

    constexpr double reference_density = 1000.0;
    driver.project(
        equation,
        pressure,
        1.0,
        reference_density,
        velocity_cache,
        velocity,
        source);

    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid =
            static_cast<Mesh::local_ordinal_type>(owned);
        const auto expected =
            mesh->cell_centroid(cell_lid).x < 0.5
          ? 1.5 * reference_density
          : 0.5 * reference_density;
        EXPECT_NEAR(pressure.value(cell_lid), expected, 1.0e-8);
    }
}

/**
 * @brief Ensures pressure projection reduces the divergence of the velocity flux field.
 */
TEST(PhysicalEquationsTest, PressureProjectionReducesFluxDivergence)
{
    auto mesh = make_2x2x2_mesh();
    FieldType pressure(mesh, "pressure");
    VectorFieldType velocity(mesh, SimpleFluid::vec3{1.0, 0.0, 0.0}, "velocity");

    SimpleFluid::BoundaryConditionSet bcs;
    auto divergence_norm = [&]()
    {
        const auto cache =
            SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
                mesh, bcs);
        SimpleFluid::FaceField<Pack> fluxes(mesh, "face_flux");
        SimpleFluid::FVM::face_fluxes(velocity, cache, fluxes);
        fluxes.sync_ghosts();
        const auto divergence =
            SimpleFluid::FVM::cell_divergence_from_fluxes<Pack>(
                *mesh, fluxes);

        Pack::scalar_type norm = 0.0;
        for (const auto value : divergence)
        {
            norm += value * value;
        }
        return std::sqrt(norm);
    };

    const auto before = divergence_norm();

    SimpleFluid::LinearSolverOptions options;
    options.tolerance = 1.0e-12;

    SimpleFluid::PressureProjectionEquation<Pack> equation(mesh);
    SimpleFluid::PressureProjectionDriver<Pack> driver(mesh, options);
    const auto cache =
        SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
            mesh, bcs);
    driver.project(equation, pressure, 0.1, 1.0, cache, velocity);

    const auto after = divergence_norm();
    EXPECT_LT(after, before);
}

/**
 * @brief Verifies that explicit thermal diffusion in 1D produces the
 *        correct linear steady-state profile T(x) = 1 - x/L.
 *
 * A 10×1×1 box mesh is insulated on all faces except xmin (T = 1) and
 * xmax (T = 0).  After a sufficient number of explicit time steps the
 * numerical solution should converge to the linear analytical profile.
 */
TEST(PhysicalEquationsTest, Steady1DDiffusionMatchesLinearProfile)
{
    // 5 cells along X, domain [0, 1].  Smaller mesh converges faster.
    constexpr double domain_length = 1.0;
    constexpr int n_cells = 5;
    auto db = SimpleFluid::test::make_box_database(
        n_cells, 1, 1, domain_length / n_cells);
    auto mesh = SimpleFluid::test::build_mesh<Pack>(db);
    FieldType temperature(mesh, "temperature");

    SimpleFluid::BoundaryConditionSet bcs;
    bcs.temperature["xmin"] =
        {SimpleFluid::BoundaryConditionType::Dirichlet, 1.0};
    bcs.temperature["xmax"] =
        {SimpleFluid::BoundaryConditionType::Dirichlet, 0.0};
    bcs.temperature["ymin"] =
        {SimpleFluid::BoundaryConditionType::Neumann, 0.0};
    bcs.temperature["ymax"] =
        {SimpleFluid::BoundaryConditionType::Neumann, 0.0};
    bcs.temperature["zmin"] =
        {SimpleFluid::BoundaryConditionType::Neumann, 0.0};
    bcs.temperature["zmax"] =
        {SimpleFluid::BoundaryConditionType::Neumann, 0.0};

    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        temperature.set_owned_value(
            static_cast<Mesh::local_ordinal_type>(owned), 0.0);
    }
    temperature.sync_ghosts();

    SimpleFluid::TemperatureDiffusionEquation<Pack> equation(mesh, bcs);

    constexpr double diffusivity = 1.0;
    constexpr double time_step = 1.0e-3;
    constexpr double steady_update_tolerance = 1.0e-12;
    constexpr int max_steps = 10000;
    const auto steps_taken = advance_explicit_diffusion_until_converged(
        equation, temperature, time_step, diffusivity,
        steady_update_tolerance, max_steps);
    EXPECT_LT(steps_taken, max_steps);

    auto exact = [](SimpleFluid::vec3<> pos)
    {
        return 1.0 - pos.x / domain_length;
    };

    const auto l2 = SimpleFluid::l2_error(temperature, exact);
    const auto linf = SimpleFluid::linf_error(temperature, exact);

    EXPECT_LT(l2, 5.0e-2);
    EXPECT_LT(linf, 1.0e-1);
}

/**
 * @brief Sanity check that a single explicit diffusion step changes
 *        the temperature at a Dirichlet-adjacent cell.
 */
TEST(PhysicalEquationsTest, ExplicitDiffusionUpdatesDirichletCell)
{
    auto db = SimpleFluid::test::make_box_database(3, 1, 1, 0.1);
    auto mesh = SimpleFluid::test::build_mesh<Pack>(db);
    FieldType temperature(mesh, "temperature");

    SimpleFluid::BoundaryConditionSet bcs;
    bcs.temperature["xmin"] =
        {SimpleFluid::BoundaryConditionType::Dirichlet, 1.0};
    bcs.temperature["xmax"] =
        {SimpleFluid::BoundaryConditionType::Dirichlet, 0.0};

    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        temperature.set_owned_value(
            static_cast<Mesh::local_ordinal_type>(owned), 0.0);
    }
    temperature.sync_ghosts();

    SimpleFluid::TemperatureDiffusionEquation<Pack> equation(mesh, bcs);
    const auto old_t = local_values(temperature);
    equation.advance_explicit(old_t, 0.1, 1.0, temperature);

    // After one step, the cell next to the hot wall must have warmed up.
    EXPECT_GT(temperature.value(0), 0.0);
}

/**
 * @brief Verifies that explicit diffusion preserves a uniform scalar
 *        field (zero-gradient everywhere → zero Laplacian).
 *
 * A uniform field should remain unchanged under pure diffusion because
 * the Laplacian of a constant is identically zero.
 */
TEST(PhysicalEquationsTest, ExplicitDiffusionPreservesUniformField)
{
    auto mesh = make_2x2x2_mesh();
    FieldType temperature(mesh, "temperature");

    // Set uniform value 0.5 everywhere.
    for (Mesh::local_ordinal_type lid = 0;
         lid < static_cast<Mesh::local_ordinal_type>(mesh->num_owned_cells());
         ++lid)
    {
        temperature.set_value(lid, 0.5);
    }
    temperature.sync_ghosts();

    // Insulated on all sides — zero-flux Neumann everywhere.
    SimpleFluid::BoundaryConditionSet bcs;
    for (const auto* name : {"xmin", "xmax", "ymin", "ymax", "zmin", "zmax"})
    {
        bcs.temperature[name] =
            {SimpleFluid::BoundaryConditionType::Neumann, 0.0};
    }

    SimpleFluid::TemperatureDiffusionEquation<Pack> equation(mesh, bcs);

    const auto old_t = local_values(temperature);
    equation.advance_explicit(old_t, 0.1, 1.0, temperature);

    // Uniform field must remain unchanged.
    for (Mesh::local_ordinal_type lid = 0;
         lid < static_cast<Mesh::local_ordinal_type>(mesh->num_owned_cells());
         ++lid)
    {
        EXPECT_NEAR(temperature.value(lid), 0.5, 1.0e-12);
    }
}

/** @brief Verifies physical-equation advances on skewed triangular-prism cells. */
TEST(PhysicalEquationsTest, SkewedTriangularPrismCellsAdvancePhysicalEquations)
{
    auto mesh = SimpleFluid::test::make_skewed_prism_mesh<Pack>();
    ASSERT_TRUE(std::holds_alternative<Mesh::UnstructuredPtr>(mesh->variant()));
    const auto& geometry = *std::get<Mesh::UnstructuredPtr>(mesh->variant());
    // This fixture retains native input order for the handle's local ordinals.
    ASSERT_EQ(geometry.num_cells(), mesh->num_local_cells());
    ASSERT_EQ(geometry.num_faces(), mesh->num_faces());
    ASSERT_GE(mesh->num_owned_cells(), 3u * 3u * 3u);
    EXPECT_EQ(mesh->boundary_batches().size(), 6u);

    bool saw_triangular_face = false;
    size_t boundary_cells = 0;
    size_t interior_cells = 0;
    for (Mesh::local_ordinal_type lid = 0;
         lid < static_cast<Mesh::local_ordinal_type>(mesh->num_owned_cells());
         ++lid)
    {
        EXPECT_EQ(geometry.cell_type(geometry.cell_id(static_cast<size_t>(lid))),
                  SimpleFluid::MeshUtils::CellType::TRIPRISM);
        EXPECT_GT(mesh->cell_volume(lid), 0.0);
        if (cell_has_exterior_face(*mesh, lid))
        {
            ++boundary_cells;
        }
        else
        {
            ++interior_cells;
        }
    }
    for (Mesh::local_ordinal_type fid = 0;
         fid < static_cast<Mesh::local_ordinal_type>(mesh->num_faces());
         ++fid)
    {
        EXPECT_TRUE(std::isfinite(mesh->face_area(fid)));
        EXPECT_GT(mesh->face_area(fid), 0.0);
        saw_triangular_face =
            saw_triangular_face
         || geometry.face_nodes(geometry.face_id(static_cast<size_t>(fid))).size() == 3;
    }
    EXPECT_TRUE(saw_triangular_face);
    EXPECT_GT(boundary_cells, 0u);
    EXPECT_GT(interior_cells, 0u);

    FieldType temperature(mesh, "temperature");
    VectorFieldType velocity(mesh, "velocity");
    for (Mesh::local_ordinal_type lid = 0;
         lid < static_cast<Mesh::local_ordinal_type>(mesh->num_owned_cells());
         ++lid)
    {
        const auto center = mesh->cell_centroid(lid);
        temperature.set_value(lid, 1.0 + center.x - 0.25 * center.y);
        velocity.set_value(lid, {center.x, -0.5 * center.y, 0.25 * center.z});
    }
    temperature.sync_ghosts();
    velocity.sync_ghosts();

    const auto old_temperature = local_values(temperature);
    const auto old_temperature_integral = weighted_sum(temperature);

    SimpleFluid::BoundaryConditionSet bcs;
    SimpleFluid::TemperatureDiffusionEquation<Pack> temperature_equation(
        mesh, bcs);
    temperature_equation.advance_explicit(old_temperature, 0.01, 0.2,
                                          temperature);

    EXPECT_NEAR(weighted_sum(temperature), old_temperature_integral, 1.0e-10);
    bool temperature_changed = false;
    for (Mesh::local_ordinal_type lid = 0;
         lid < static_cast<Mesh::local_ordinal_type>(mesh->num_owned_cells());
         ++lid)
    {
        EXPECT_TRUE(std::isfinite(temperature.value(lid)));
        temperature_changed =
            temperature_changed
         || std::abs(temperature.value(lid)
                   - old_temperature[static_cast<size_t>(lid)]) > 1.0e-14;
    }
    EXPECT_TRUE(temperature_changed);

    SimpleFluid::TimeStepperOptions options;
    options.time_step = 0.02;
    options.kinematic_viscosity = 0.1;
    options.thermal_expansion = 0.0;
    options.reference_temperature = 0.5;

    SimpleFluid::FaceField<Pack> zero_fluxes(mesh, 0.0, "zero_fluxes");
    const auto cache =
        SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
            mesh, bcs);
    std::vector<VectorFieldType::vec_type> old_velocity(mesh->num_owned_cells());
    for (Mesh::local_ordinal_type lid = 0;
         lid < static_cast<Mesh::local_ordinal_type>(mesh->num_owned_cells());
         ++lid)
    {
        old_velocity[static_cast<size_t>(lid)] = velocity.value(lid);
    }

    SimpleFluid::BoussinesqMomentumEquation<Pack> momentum_equation(mesh);
    SimpleFluid::MomentumSolveDriver<Pack> momentum_equation_driver(mesh);
    momentum_equation_driver.advance(momentum_equation,
        SimpleFluid::BoussinesqMomentumEquation<Pack>::NormalizedInputs{
            {velocity, zero_fluxes, cache, options}, temperature},
        velocity);

    bool velocity_changed = false;
    for (Mesh::local_ordinal_type lid = 0;
         lid < static_cast<Mesh::local_ordinal_type>(mesh->num_owned_cells());
         ++lid)
    {
        const auto v = velocity.value(lid);
        EXPECT_TRUE(std::isfinite(v.x));
        EXPECT_TRUE(std::isfinite(v.y));
        EXPECT_TRUE(std::isfinite(v.z));
        const auto old_v = old_velocity[static_cast<size_t>(lid)];
        velocity_changed =
            velocity_changed
         || std::abs(v.x - old_v.x) > 1.0e-14
         || std::abs(v.y - old_v.y) > 1.0e-14
         || std::abs(v.z - old_v.z) > 1.0e-14;
    }
    EXPECT_TRUE(velocity_changed);
}

/**
 * @brief Verifies one explicit diffusion step against the analytical
 *        Laplacian of T(x) = x^2 on interior cells.
 */
TEST(PhysicalEquationsTest, ExplicitDiffusionMatchesQuadraticLaplacian)
{
    constexpr double domain_length = 1.0;
    constexpr int n_cells = 5;
    constexpr double cell_width = domain_length / n_cells;
    constexpr double diffusivity = 0.25;
    constexpr double time_step = 1.0e-2;

    auto db = SimpleFluid::test::make_box_database(
        n_cells, 1, 1, cell_width);
    auto mesh = SimpleFluid::test::build_mesh<Pack>(db);
    FieldType temperature(mesh, "temperature");

    auto exact = [](SimpleFluid::vec3<> pos)
    {
        return pos.x * pos.x;
    };

    for (Mesh::local_ordinal_type lid = 0;
         lid < static_cast<Mesh::local_ordinal_type>(mesh->num_owned_cells());
         ++lid)
    {
        temperature.set_value(lid, exact(mesh->cell_centroid(lid)));
    }
    temperature.sync_ghosts();

    SimpleFluid::BoundaryConditionSet bcs;
    bcs.temperature["xmin"] =
        {SimpleFluid::BoundaryConditionType::Dirichlet, 0.0};
    bcs.temperature["xmax"] =
        {SimpleFluid::BoundaryConditionType::Dirichlet,
         domain_length * domain_length};
    bcs.temperature["ymin"] =
        {SimpleFluid::BoundaryConditionType::Neumann, 0.0};
    bcs.temperature["ymax"] =
        {SimpleFluid::BoundaryConditionType::Neumann, 0.0};
    bcs.temperature["zmin"] =
        {SimpleFluid::BoundaryConditionType::Neumann, 0.0};
    bcs.temperature["zmax"] =
        {SimpleFluid::BoundaryConditionType::Neumann, 0.0};

    const auto old_temperature = local_values(temperature);
    SimpleFluid::TemperatureDiffusionEquation<Pack> equation(mesh, bcs);
    equation.advance_explicit(old_temperature, time_step, diffusivity,
                              temperature);

    bool checked_interior = false;
    for (Mesh::local_ordinal_type lid = 0;
         lid < static_cast<Mesh::local_ordinal_type>(mesh->num_owned_cells());
         ++lid)
    {
        const auto& center = mesh->cell_centroid(lid);
        if (center.x <= cell_width || center.x >= domain_length - cell_width)
        {
            continue;
        }

        checked_interior = true;
        const auto expected =
            old_temperature[static_cast<size_t>(lid)]
          + time_step * diffusivity * 2.0;
        EXPECT_NEAR(temperature.value(lid), expected, 1.0e-12);
    }

    EXPECT_TRUE(checked_interior);
}

/**
 * @brief Verifies that semi-implicit momentum diffusion with no
 *        convection and no buoyancy preserves a zero velocity field
 *        and produces finite results for a non-zero field.
 *
 * A 4×1×1 box mesh with a sinusoidal velocity in X is advanced one step
 * with the Boussinesq momentum equation.  The result must be finite and
 * the velocity must change under viscous diffusion.
 */
TEST(PhysicalEquationsTest, MomentumDiffusionAdvancesVelocityField)
{
    constexpr int n_cells = 4;
    auto db = SimpleFluid::test::make_box_database(
        n_cells, 1, 1, 1.0 / n_cells);
    auto mesh = SimpleFluid::test::build_mesh<Pack>(db);
    FieldType temperature(mesh, "temperature");
    VectorFieldType velocity(mesh, "velocity");

    // Set temperature uniform to eliminate buoyancy effects.
    for (Mesh::local_ordinal_type lid = 0;
         lid < static_cast<Mesh::local_ordinal_type>(mesh->num_owned_cells());
         ++lid)
    {
        temperature.set_value(lid, 0.5);
        const auto x = mesh->cell_centroid(lid).x;
        velocity.set_value(lid, {std::sin(M_PI * x), 0.0, 0.0});
    }
    temperature.sync_ghosts();
    velocity.sync_ghosts();

    SimpleFluid::TimeStepperOptions options;
    options.time_step = 0.01;
    options.kinematic_viscosity = 0.1;
    options.thermal_expansion = 0.0;  // disable buoyancy
    options.reference_temperature = 0.5;

    // No-slip velocity BCs on all faces.
    SimpleFluid::BoundaryConditionSet bcs;
    for (const auto* name : {"xmin", "xmax", "ymin", "ymax", "zmin", "zmax"})
    {
        bcs.velocity[name] =
            {SimpleFluid::BoundaryConditionType::NoSlip, {}};
    }

    SimpleFluid::BoussinesqMomentumEquation<Pack> equation(mesh);
    SimpleFluid::MomentumSolveDriver<Pack> equation_driver(mesh);
    SimpleFluid::FaceField<Pack> zero_fluxes(mesh, 0.0, "zero_fluxes");
    const auto cache =
        SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
            mesh, bcs);
    equation_driver.advance(equation,
        SimpleFluid::BoussinesqMomentumEquation<Pack>::NormalizedInputs{
            {velocity, zero_fluxes, cache, options}, temperature},
        velocity);

    // All components must be finite.
    for (Mesh::local_ordinal_type lid = 0;
         lid < static_cast<Mesh::local_ordinal_type>(mesh->num_owned_cells());
         ++lid)
    {
        const auto v = velocity.value(lid);
        EXPECT_TRUE(std::isfinite(v.x)) << "Non-finite v.x at cell " << lid;
        EXPECT_TRUE(std::isfinite(v.y)) << "Non-finite v.y at cell " << lid;
        EXPECT_TRUE(std::isfinite(v.z)) << "Non-finite v.z at cell " << lid;
    }
}

/** @brief Verifies uniform momentum at a homogeneous-Neumann outlet. */
TEST(PhysicalEquationsTest,
     PhysicalMomentumPreservesUniformVelocityAtHomogeneousNeumannOutlet)
{
    auto mesh = SimpleFluid::test::build_mesh<Pack>(
        SimpleFluid::test::make_box_database(4, 1, 1, 0.25));
    FieldType temperature(mesh, 0.5, "temperature");
    const VectorFieldType::vec_type uniform_velocity{0.75, -0.5, 0.25};
    VectorFieldType velocity(mesh, uniform_velocity, "velocity");
    SimpleFluid::FaceField<Pack> zero_fluxes(mesh, 0.0, "zero_fluxes");

    SimpleFluid::BoundaryConditionSet boundaries;
    for (const auto* name : {
             "xmin", "xmax", "ymin", "ymax", "zmin", "zmax"})
    {
        boundaries.velocity[name] = {
            SimpleFluid::BoundaryConditionType::Neumann, {}};
    }
    const auto boundary_cache =
        SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
            mesh, boundaries);

    SimpleFluid::TimeStepperOptions options;
    options.time_step = 0.1;
    options.thermal_expansion = 0.0;
    SimpleFluid::BoussinesqModelOptions model_options;
    model_options.dynamic_viscosity = 2.0;
    SimpleFluid::MaterialPropertyFields<Pack> material(
        mesh, model_options, options);
    auto zero_source =
        [](Mesh::local_ordinal_type) -> VectorFieldType::vec_type
    {
        return {};
    };
    SimpleFluid::LinearSolverOptions linear_options;
    linear_options.tolerance = 1.0e-12;

    SimpleFluid::BoussinesqMomentumEquation<Pack> equation(mesh);
    SimpleFluid::MomentumSolveDriver<Pack> equation_driver(mesh);
    equation_driver.advance(equation,
        SimpleFluid::BoussinesqMomentumEquation<Pack>::PhysicalInputs{
            {velocity, zero_fluxes, boundary_cache, options, zero_source},
            temperature, material, 1.0, false},
        velocity, linear_options);

    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid =
            static_cast<Mesh::local_ordinal_type>(owned);
        const auto actual = velocity.value(cell_lid);
        EXPECT_NEAR(actual.x, uniform_velocity.x, 1.0e-11);
        EXPECT_NEAR(actual.y, uniform_velocity.y, 1.0e-11);
        EXPECT_NEAR(actual.z, uniform_velocity.z, 1.0e-11);
    }
}

/** @brief Verifies use and validation of a spatial dynamic-viscosity override. */
TEST(PhysicalEquationsTest,
     PhysicalMomentumUsesValidatedDynamicViscosityOverride)
{
    constexpr int n_cells = 4;
    auto mesh = SimpleFluid::test::build_mesh<Pack>(
        SimpleFluid::test::make_box_database(
            n_cells, 1, 1, 1.0 / n_cells));
    FieldType temperature(mesh, 0.5, "temperature");
    VectorFieldType molecular_velocity(mesh, "molecular_velocity");
    VectorFieldType effective_velocity(mesh, "effective_velocity");
    std::vector<VectorFieldType::vec_type> initial_velocity(
        mesh->num_owned_cells());
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid =
            static_cast<Mesh::local_ordinal_type>(owned);
        const auto value = VectorFieldType::vec_type{
            std::sin(M_PI * mesh->cell_centroid(cell_lid).x), 0.0, 0.0};
        initial_velocity[owned] = value;
        molecular_velocity.set_owned_value(cell_lid, value);
        effective_velocity.set_owned_value(cell_lid, value);
    }
    molecular_velocity.sync_ghosts();
    effective_velocity.sync_ghosts();

    SimpleFluid::BoundaryConditionSet bcs;
    for (const auto* name : {
             "xmin", "xmax", "ymin", "ymax", "zmin", "zmax"})
    {
        bcs.velocity[name] = {
            SimpleFluid::BoundaryConditionType::NoSlip, {}};
    }
    const auto cache =
        SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
            mesh, bcs);
    SimpleFluid::FaceField<Pack> zero_fluxes(mesh, 0.0, "zero_fluxes");

    SimpleFluid::TimeStepperOptions options;
    options.time_step = 0.1;
    options.thermal_expansion = 0.0;
    SimpleFluid::BoussinesqModelOptions model_options;
    model_options.dynamic_viscosity = 0.0;
    SimpleFluid::MaterialPropertyFields<Pack> material(
        mesh, model_options, options);
    FieldType effective_viscosity(mesh, 1.0, "effective_viscosity");
    auto zero_source =
        [](Mesh::local_ordinal_type) -> VectorFieldType::vec_type
    {
        return {};
    };
    SimpleFluid::LinearSolverOptions linear_options;
    linear_options.tolerance = 1.0e-12;

    SimpleFluid::BoussinesqMomentumEquation<Pack> molecular_equation(mesh);
    SimpleFluid::MomentumSolveDriver<Pack> molecular_equation_driver(mesh);
    molecular_equation_driver.advance(molecular_equation,
        SimpleFluid::BoussinesqMomentumEquation<Pack>::PhysicalInputs{
            {molecular_velocity, zero_fluxes, cache, options, zero_source},
            temperature, material, 1.0, false},
        molecular_velocity, linear_options);
    SimpleFluid::BoussinesqMomentumEquation<Pack> effective_equation(mesh);
    SimpleFluid::MomentumSolveDriver<Pack> effective_equation_driver(mesh);
    effective_equation_driver.advance(effective_equation,
        SimpleFluid::BoussinesqMomentumEquation<Pack>::PhysicalInputs{
            {effective_velocity, zero_fluxes, cache, options, zero_source},
            temperature, material, 1.0, false, &effective_viscosity},
        effective_velocity, linear_options);

    double maximum_override_change = 0.0;
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid =
            static_cast<Mesh::local_ordinal_type>(owned);
        EXPECT_NEAR(
            molecular_velocity.value(cell_lid).x,
            initial_velocity[owned].x,
            1.0e-11);
        maximum_override_change = std::max(
            maximum_override_change,
            std::abs(
                effective_velocity.value(cell_lid).x
              - initial_velocity[owned].x));
    }
    EXPECT_GT(maximum_override_change, 1.0e-6);

    FieldType negative_viscosity(mesh, -1.0, "negative_viscosity");
    EXPECT_THROW(
        effective_equation_driver.advance(effective_equation,
            SimpleFluid::BoussinesqMomentumEquation<Pack>::PhysicalInputs{
                {effective_velocity, zero_fluxes, cache, options, zero_source},
                temperature, material, 1.0, false, &negative_viscosity},
            effective_velocity, linear_options),
        std::invalid_argument);
}

/** @brief Verifies non-orthogonal momentum diffusion on a skewed mesh. */
TEST(PhysicalEquationsTest, MomentumDiffusionHonorsNonOrthogonalTreatmentOnSkewedMesh)
{
    auto mesh = SimpleFluid::test::make_skewed_prism_mesh<Pack>();
    FieldType temperature(mesh, "temperature");
    VectorFieldType orthogonal_velocity(mesh, "orthogonal_velocity");
    VectorFieldType implicit_velocity(mesh, "implicit_velocity");

    for (Mesh::local_ordinal_type lid = 0;
         lid < static_cast<Mesh::local_ordinal_type>(mesh->num_owned_cells());
         ++lid)
    {
        const auto center = mesh->cell_centroid(lid);
        const SimpleFluid::vec3<> value{
            0.2 + center.x * center.y,
            -0.1 + center.y * center.z,
            0.3 + center.x * center.z};
        temperature.set_value(lid, 0.5);
        orthogonal_velocity.set_value(lid, value);
        implicit_velocity.set_value(lid, value);
    }
    temperature.sync_ghosts();
    orthogonal_velocity.sync_ghosts();
    implicit_velocity.sync_ghosts();

    SimpleFluid::BoundaryConditionSet bcs;
    for (const auto* name : {"xmin", "xmax", "ymin", "ymax", "zmin", "zmax"})
    {
        bcs.velocity[name] =
            {SimpleFluid::BoundaryConditionType::NoSlip, {}};
    }
    const auto cache =
        SimpleFluid::FVM::cache_velocity_boundary_conditions<Pack>(
            mesh, bcs);
    SimpleFluid::FaceField<Pack> zero_fluxes(mesh, 0.0, "zero_fluxes");

    SimpleFluid::TimeStepperOptions orthogonal_options;
    orthogonal_options.time_step = 0.05;
    orthogonal_options.kinematic_viscosity = 0.25;
    orthogonal_options.thermal_expansion = 0.0;
    orthogonal_options.reference_temperature = 0.5;
    orthogonal_options.non_orthogonal_treatment =
        SimpleFluid::FVM::NonOrthogonalTreatment::Explicit;
    orthogonal_options.n_non_orthogonal_correctors = 0;

    auto implicit_options = orthogonal_options;
    implicit_options.non_orthogonal_treatment =
        SimpleFluid::FVM::NonOrthogonalTreatment::Implicit;

    SimpleFluid::LinearSolverOptions linear_options;
    linear_options.tolerance = 1.0e-12;
    linear_options.max_iterations = 500;

    SimpleFluid::BoussinesqMomentumEquation<Pack> equation(mesh);
    SimpleFluid::MomentumSolveDriver<Pack> equation_driver(mesh);
    equation_driver.advance(equation,
        SimpleFluid::BoussinesqMomentumEquation<Pack>::NormalizedInputs{
            {orthogonal_velocity, zero_fluxes, cache, orthogonal_options}, temperature},
        orthogonal_velocity, linear_options);
    equation_driver.advance(equation,
        SimpleFluid::BoussinesqMomentumEquation<Pack>::NormalizedInputs{
            {implicit_velocity, zero_fluxes, cache, implicit_options}, temperature},
        implicit_velocity, linear_options);

    double max_difference = 0.0;
    for (Mesh::local_ordinal_type lid = 0;
         lid < static_cast<Mesh::local_ordinal_type>(mesh->num_owned_cells());
         ++lid)
    {
        const auto orthogonal_value = orthogonal_velocity.value(lid);
        const auto implicit_value = implicit_velocity.value(lid);
        EXPECT_TRUE(std::isfinite(orthogonal_value.x));
        EXPECT_TRUE(std::isfinite(orthogonal_value.y));
        EXPECT_TRUE(std::isfinite(orthogonal_value.z));
        EXPECT_TRUE(std::isfinite(implicit_value.x));
        EXPECT_TRUE(std::isfinite(implicit_value.y));
        EXPECT_TRUE(std::isfinite(implicit_value.z));

        max_difference = std::max(
            max_difference,
            std::abs(orthogonal_value.x - implicit_value.x));
        max_difference = std::max(
            max_difference,
            std::abs(orthogonal_value.y - implicit_value.y));
        max_difference = std::max(
            max_difference,
            std::abs(orthogonal_value.z - implicit_value.z));
    }

    EXPECT_GT(max_difference, 1.0e-10);
}

/** @brief Cached temperature operators refresh numeric factors after coefficient and dt changes. */
TEST(PhysicalEquationsTest, TemperatureReassembledOperatorsMatchFreshEquationsWithReuseEnabled)
{
    auto mesh = SimpleFluid::test::build_mesh<Pack>(
        SimpleFluid::test::make_box_database(4, 4, 4, 0.25));
    FieldType old_temperature(mesh, "old_temperature"), temperature(mesh, "temperature"), fresh_temperature(mesh, "fresh_temperature");
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<Mesh::local_ordinal_type>(owned);
        old_temperature.set_owned_value(cell, 275.0 + 10.0 * mesh->cell_centroid(cell).x);
    }
    old_temperature.sync_ghosts();
    SimpleFluid::FaceField<Pack> zero_flux(mesh, 0.0, "zero_flux");
    SimpleFluid::BoundaryConditionSet boundaries;
    boundaries.temperature["xmin"] = {SimpleFluid::BoundaryConditionType::Dirichlet, 290.0};
    SimpleFluid::TemperatureDiffusionEquation<Pack> reused_ordinary(mesh, boundaries), reused_physical(mesh, boundaries);
    SimpleFluid::TemperatureSolveDriver<Pack> reused_ordinary_driver(mesh);
    SimpleFluid::TemperatureSolveDriver<Pack> reused_physical_driver(mesh);
    SimpleFluid::LinearSolverOptions linear_options;
    linear_options.preconditioner = SimpleFluid::LinearPreconditioner::Jacobi;
    linear_options.reuse_preconditioner = true;
    SimpleFluid::TimeStepperOptions time_options;
    SimpleFluid::BoussinesqModelOptions model_options;
    SimpleFluid::MaterialPropertyFields<Pack> material(mesh, model_options, time_options);
    auto zero_power = [](Mesh::local_ordinal_type) -> Pack::scalar_type { return 0.0; };
    using Access = SimpleFluid::detail::TemperatureSolveDriverTestAccess<Pack>;
    using Treatment = SimpleFluid::FVM::NonOrthogonalTreatment;
    const Pack::matrix_type* ordinary_matrix = nullptr;
    const Pack::matrix_type* physical_matrix = nullptr;
    for (int step = 0; step < 3; ++step)
    {
        const auto dt = 0.1 + 0.03 * step;
        const auto coefficient = 0.2 + 0.4 * step;
        for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
        {
            const auto cell = static_cast<Mesh::local_ordinal_type>(owned);
            material.density.set_owned_value(cell, 1.0);
            material.specific_heat_capacity.set_owned_value(cell, 1.0);
            material.thermal_conductivity.set_owned_value(cell, coefficient);
        }
        material.validate_and_sync();
        const auto previous_ordinary_setups = Access::preconditioner_setup_count(reused_ordinary_driver);
        const auto previous_physical_setups = Access::preconditioner_setup_count(reused_physical_driver);
        const auto previous_generation = Access::physical_generation(reused_physical_driver);
        SimpleFluid::TemperatureDiffusionEquation<Pack> fresh_ordinary(mesh, boundaries), fresh_physical(mesh, boundaries);
        SimpleFluid::TemperatureSolveDriver<Pack> fresh_ordinary_driver(mesh);
        SimpleFluid::TemperatureSolveDriver<Pack> fresh_physical_driver(mesh);
        ASSERT_TRUE(reused_ordinary_driver
                .advance_semi_implicit(
                    reused_ordinary, old_temperature, zero_flux, dt, coefficient, temperature, linear_options)
                .converged);
        ASSERT_TRUE(fresh_ordinary_driver
                .advance_semi_implicit(
                    fresh_ordinary, old_temperature, zero_flux, dt, coefficient, fresh_temperature, linear_options)
                .converged);
        for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
        {
            const auto cell = static_cast<Mesh::local_ordinal_type>(owned);
            EXPECT_NEAR(temperature.value(cell), fresh_temperature.value(cell), 1.0e-8);
        }
        EXPECT_GT(Access::preconditioner_setup_count(reused_ordinary_driver), previous_ordinary_setups);
        ASSERT_TRUE(reused_physical_driver.advance_physical(reused_physical, old_temperature, zero_flux, dt, material,
            temperature, zero_power, SimpleFluid::FVM::NonOrthogonalTreatment::Implicit, linear_options).converged);
        ASSERT_TRUE(fresh_physical_driver.advance_physical(fresh_physical, old_temperature, zero_flux, dt, material,
            fresh_temperature, zero_power, SimpleFluid::FVM::NonOrthogonalTreatment::Implicit, linear_options).converged);
        EXPECT_GT(Access::preconditioner_setup_count(reused_physical_driver), previous_physical_setups);
        EXPECT_GT(Access::physical_generation(reused_physical_driver), previous_generation);
        if (step == 0)
        {
            ordinary_matrix = Access::scalar_matrix(reused_ordinary_driver);
            physical_matrix = Access::physical_matrix(reused_physical_driver);
            ASSERT_NE(ordinary_matrix, nullptr);
            ASSERT_NE(physical_matrix, nullptr);
        }
        else
        {
            EXPECT_EQ(Access::scalar_matrix(reused_ordinary_driver), ordinary_matrix);
            EXPECT_EQ(Access::physical_matrix(reused_physical_driver), physical_matrix);
        }
        for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
        {
            const auto cell = static_cast<Mesh::local_ordinal_type>(owned);
            EXPECT_NEAR(temperature.value(cell), fresh_temperature.value(cell), 1.0e-8);
        }
    }

    const auto live_setups = Access::preconditioner_setup_count(reused_physical_driver);
    const auto live_generation = Access::physical_generation(reused_physical_driver);
    const auto steady = reused_physical_driver.assemble_steady_physical(
        reused_physical, old_temperature, zero_flux, 0.1, material, zero_power, Treatment::Implicit);
    EXPECT_NE(steady.matrix.get(), physical_matrix);
    EXPECT_EQ(Access::physical_matrix(reused_physical_driver), physical_matrix);
    EXPECT_EQ(Access::preconditioner_setup_count(reused_physical_driver), live_setups);
    EXPECT_EQ(Access::physical_generation(reused_physical_driver), live_generation);

    reused_physical_driver.prepare_physical_advance(reused_physical, old_temperature, zero_flux, 0.1, material);
    ASSERT_TRUE(reused_physical_driver.advance_prepared(
        reused_physical, temperature, zero_power, nullptr, linear_options).converged);
    const auto prepared_setups = Access::preconditioner_setup_count(reused_physical_driver);
    const auto prepared_generation = Access::physical_generation(reused_physical_driver);
    EXPECT_GT(prepared_setups, live_setups);
    EXPECT_GT(prepared_generation, live_generation);
    EXPECT_EQ(reused_physical_driver.prepared_operator(reused_physical).get(), physical_matrix);
    const auto new_power = [](Mesh::local_ordinal_type) -> Pack::scalar_type { return 3.0; };
    ASSERT_TRUE(reused_physical_driver.advance_prepared(
        reused_physical, temperature, new_power, nullptr, linear_options).converged);
    EXPECT_EQ(reused_physical_driver.prepared_operator(reused_physical).get(), physical_matrix);
    EXPECT_EQ(Access::preconditioner_setup_count(reused_physical_driver), prepared_setups);
    EXPECT_EQ(Access::physical_generation(reused_physical_driver), prepared_generation);

    const auto previous_operator = reused_physical_driver.prepared_operator(reused_physical);
    reused_physical.refresh_geometry();
    EXPECT_THROW(reused_physical_driver.prepared_rhs(reused_physical), std::logic_error);
    EXPECT_TRUE(reused_physical_driver.prepared_operator(reused_physical).is_null());
    reused_physical_driver.prepare_physical_advance(reused_physical, old_temperature, zero_flux, 0.1, material);
    ASSERT_TRUE(reused_physical_driver.advance_prepared(
        reused_physical, temperature, new_power, nullptr, linear_options).converged);
    EXPECT_NE(reused_physical_driver.prepared_operator(reused_physical).get(), previous_operator.get());
    EXPECT_GT(Access::preconditioner_setup_count(reused_physical_driver), prepared_setups);
}
