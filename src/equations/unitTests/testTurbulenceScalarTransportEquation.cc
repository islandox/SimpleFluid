/**
 * @file testTurbulenceScalarTransportEquation.cc
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Tests for positive semi-implicit turbulence scalar transport.
 * @version 0.1
 * @date 2026-07-21
 *
 * @copyright Copyright (c) 2026
 *
 */

#include <gtest/gtest.h>

#include "fields/FaceField.hh"
#include "geometry/unitTests/test_mesh_helpers.hh"
#include "solvers/TurbulenceScalarSolveDriver.hh"
#include "utils/testing_environment.hh"

#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace SimpleFluid::detail
{
/** @brief Test-only access to the linear solver's numeric setup counter. */
template<TpetraTypePack Pack>
struct BelosLinearSolverTestAccess
{
    static std::size_t preconditioner_setup_count(const BelosLinearSolver<Pack>& solver) noexcept
    {
        return solver.d_preconditioner_setup_count;
    }
};
/** @brief Test-only access to solve storage and numeric preconditioner setup counts. */
template<TpetraTypePack Pack>
struct TurbulenceScalarSolveDriverTestAccess
{
    static std::size_t preconditioner_setup_count(const TurbulenceScalarSolveDriver<Pack>& driver) noexcept
    {
        return BelosLinearSolverTestAccess<Pack>::preconditioner_setup_count(driver.d_linear_solver);
    }

    static Teuchos::RCP<const typename Pack::matrix_type> matrix(const TurbulenceScalarSolveDriver<Pack>& driver)
    {
        return driver.d_cached_transport_matrix;
    }
};
}

namespace
{

using Pack = SimpleFluid::TpetraTypes<>;
using Mesh = SimpleFluid::MeshHandle<Pack>;
using FieldType = SimpleFluid::CellField<Pack>;
using Equation = SimpleFluid::TurbulenceScalarTransportEquation<Pack>;
using Driver = SimpleFluid::TurbulenceScalarSolveDriver<Pack>;
using DriverAccess = SimpleFluid::detail::TurbulenceScalarSolveDriverTestAccess<Pack>;

using utils_test::KokkosEnvironment;

testing::Environment* const kokkos_environment =
    testing::AddGlobalTestEnvironment(new KokkosEnvironment);

SimpleFluid::SP<Mesh> make_single_cell_mesh()
{
    return SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_single_hex_database());
}

SimpleFluid::SP<Mesh> make_two_cell_mesh()
{
    return SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_two_hex_database());
}

SimpleFluid::SP<Mesh> make_2x2x2_mesh()
{
    return SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_2x2x2_database());
}

Equation::scalar_provider_type zero_provider()
{
    return [](Mesh::local_ordinal_type) -> Pack::scalar_type { return 0.0; };
}

/** @brief Verifies accepted-state advance with an explicit source and implicit sink. */
TEST(TurbulenceScalarTransportEquationTest, AdvancesAcceptedStateWithExplicitSourceAndImplicitSink)
{
    auto mesh = make_single_cell_mesh();
    FieldType state(mesh, 2.0, "state");
    FieldType diffusivity(mesh, 0.0, "diffusivity");
    SimpleFluid::FaceField<Pack> zero_flux(mesh, 0.0, "face_flux");
    Equation equation(mesh);
    Driver driver(mesh);

    const Equation::scalar_provider_type source = [](Mesh::local_ordinal_type) { return 3.0; };
    const Equation::scalar_provider_type sink = [](Mesh::local_ordinal_type) { return 4.0; };
    SimpleFluid::LinearSolverOptions linear_options;
    linear_options.tolerance = 1.0e-13;

    const auto statistics =
        driver.advance(equation, state, zero_flux, 0.5, diffusivity, state, source, sink, 1.0e-12,
                         SimpleFluid::FVM::NonOrthogonalTreatment::Explicit, linear_options);

    EXPECT_TRUE(statistics.converged);
    // Backward Euler: (2 / dt + source) / (1 / dt + sink).
    EXPECT_NEAR(state.value(0), 7.0 / 6.0, 1.0e-12);
}

/**
 * @brief An accepted scalar state that already solves the new transport
 *        system is passed to Belos as the initial guess.
 */
TEST(TurbulenceScalarTransportEquationTest,
     WarmStartsFromAcceptedState)
{
    auto mesh = make_single_cell_mesh();
    FieldType old_state(mesh, 2.0, "old_state");
    FieldType state(mesh, 9.0, "state");
    FieldType diffusivity(mesh, 0.0, "diffusivity");
    SimpleFluid::FaceField<Pack> zero_flux(mesh, 0.0, "face_flux");
    Equation equation(mesh);
    Driver driver(mesh);
    SimpleFluid::LinearSolverOptions linear_options;
    linear_options.max_iterations = 1;
    linear_options.tolerance = 1.0e-12;

    const auto statistics = driver.advance(equation,
        old_state, zero_flux, 0.5, diffusivity, state,
        zero_provider(), zero_provider(), 1.0e-12,
        SimpleFluid::FVM::NonOrthogonalTreatment::Explicit,
        linear_options);

    EXPECT_TRUE(statistics.converged);
    EXPECT_EQ(statistics.iterations, 0);
    EXPECT_DOUBLE_EQ(state.value(0), 2.0);
}

/** @brief Verifies variable diffusion and conservation under zero-flux boundaries. */
TEST(TurbulenceScalarTransportEquationTest,
     UsesVariableDiffusivityAndConservesWithZeroFluxBoundaries)
{
    auto mesh = make_two_cell_mesh();
    FieldType state(mesh, "state");
    state.set_owned_value(0, 1.0);
    state.set_owned_value(1, 3.0);
    state.sync_ghosts();
    FieldType diffusivity(mesh, "diffusivity");
    diffusivity.set_owned_value(0, 0.1);
    diffusivity.set_owned_value(1, 0.3);
    diffusivity.sync_ghosts();
    SimpleFluid::FaceField<Pack> zero_flux(mesh, 0.0, "face_flux");
    Equation equation(mesh);
    Driver driver(mesh);

    const auto statistics = driver.advance(equation, state, zero_flux, 0.25, diffusivity, state,
                                             zero_provider(), zero_provider(), 1.0e-12);

    ASSERT_TRUE(statistics.converged);
    const auto harmonic_diffusivity = 0.15;
    const auto transient = 4.0;
    const auto expected_difference = 2.0 * transient / (transient + 2.0 * harmonic_diffusivity);
    EXPECT_NEAR(state.value(0), 2.0 - 0.5 * expected_difference, 1.0e-10);
    EXPECT_NEAR(state.value(1), 2.0 + 0.5 * expected_difference, 1.0e-10);
    EXPECT_NEAR(state.value(0) + state.value(1), 4.0, 1.0e-12);
}

/** @brief Verifies positive flooring after strong implicit destruction. */
TEST(TurbulenceScalarTransportEquationTest, AppliesPositiveFloorAfterStrongImplicitDestruction)
{
    auto mesh = make_single_cell_mesh();
    FieldType state(mesh, 1.0e-4, "state");
    FieldType diffusivity(mesh, 0.0, "diffusivity");
    SimpleFluid::FaceField<Pack> zero_flux(mesh, 0.0, "face_flux");
    Equation equation(mesh);
    Driver driver(mesh);
    const Equation::scalar_provider_type sink = [](Mesh::local_ordinal_type) { return 1.0e9; };

    const auto statistics =
        driver.advance(equation, state, zero_flux, 1.0, diffusivity, state, zero_provider(), sink, 1.0e-6);

    EXPECT_TRUE(statistics.converged);
    EXPECT_DOUBLE_EQ(state.value(0), 1.0e-6);
}

/** @brief Verifies invalid-input rejection without overwriting accepted state. */
TEST(TurbulenceScalarTransportEquationTest, RejectsInvalidInputsWithoutPublishingOverAcceptedState)
{
    auto mesh = make_single_cell_mesh();
    FieldType old_state(mesh, 2.0, "old_state");
    FieldType accepted_state(mesh, 7.0, "accepted_state");
    FieldType diffusivity(mesh, 0.1, "diffusivity");
    SimpleFluid::FaceField<Pack> zero_flux(mesh, 0.0, "face_flux");
    Equation equation(mesh);
    Driver driver(mesh);
    const Equation::scalar_provider_type negative_source = [](Mesh::local_ordinal_type)
    { return -1.0; };
    const Equation::scalar_provider_type negative_sink = [](Mesh::local_ordinal_type)
    { return -1.0; };
    const Equation::scalar_provider_type infinite_source = [](Mesh::local_ordinal_type)
    { return std::numeric_limits<double>::infinity(); };

    EXPECT_THROW(driver.advance(equation, old_state, zero_flux, 0.1, diffusivity, accepted_state,
                                  negative_source, zero_provider(), 1.0e-6),
                 std::invalid_argument);
    EXPECT_DOUBLE_EQ(accepted_state.value(0), 7.0);

    EXPECT_THROW(driver.advance(equation, old_state, zero_flux, 0.1, diffusivity, accepted_state,
                                  zero_provider(), negative_sink, 1.0e-6),
                 std::invalid_argument);
    EXPECT_DOUBLE_EQ(accepted_state.value(0), 7.0);

    EXPECT_THROW(driver.advance(equation, old_state, zero_flux, 0.1, diffusivity, accepted_state,
                                  infinite_source, zero_provider(), 1.0e-6),
                 std::invalid_argument);
    EXPECT_DOUBLE_EQ(accepted_state.value(0), 7.0);

    diffusivity.put_scalar(-0.1);
    EXPECT_THROW(driver.advance(equation, old_state, zero_flux, 0.1, diffusivity, accepted_state,
                                  zero_provider(), zero_provider(), 1.0e-6),
                 std::invalid_argument);
    EXPECT_DOUBLE_EQ(accepted_state.value(0), 7.0);

    diffusivity.put_scalar(0.1);
    EXPECT_THROW(driver.advance(equation, old_state, zero_flux, 0.1, diffusivity, accepted_state,
                                  zero_provider(), zero_provider(), 0.0),
                 std::invalid_argument);
    EXPECT_DOUBLE_EQ(accepted_state.value(0), 7.0);
}

/** @brief Verifies aliased accepted-state preservation after linear-solve rejection. */
TEST(TurbulenceScalarTransportEquationTest, LinearSolveRejectionPreservesAliasedAcceptedState)
{
    auto mesh = make_2x2x2_mesh();
    FieldType state(mesh, "state");
    std::vector<Pack::scalar_type> accepted(mesh->num_local_cells());
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid = static_cast<Mesh::local_ordinal_type>(owned);
        const auto value = 1.0 + static_cast<double>(owned * owned);
        state.set_owned_value(cell_lid, value);
    }
    state.sync_ghosts();
    for (size_t local = 0; local < mesh->num_local_cells(); ++local)
    {
        accepted[local] = state.local_value(static_cast<Mesh::local_ordinal_type>(local));
    }

    FieldType diffusivity(mesh, 1.0, "diffusivity");
    SimpleFluid::FaceField<Pack> zero_flux(mesh, 0.0, "face_flux");
    Equation equation(mesh);
    Driver driver(mesh);
    SimpleFluid::LinearSolverOptions linear_options;
    linear_options.max_iterations = 1;
    linear_options.tolerance = 1.0e-14;

    try
    {
        driver.advance(equation, state, zero_flux, 1.0, diffusivity, state, zero_provider(),
                         zero_provider(), 1.0e-12,
                         SimpleFluid::FVM::NonOrthogonalTreatment::Implicit, linear_options);
        FAIL() << "Expected the under-iterated turbulence solve to fail.";
    }
    catch (const std::runtime_error& error)
    {
        EXPECT_NE(std::string(error.what()).find("did not converge"), std::string::npos);
    }

    for (size_t local = 0; local < mesh->num_local_cells(); ++local)
    {
        EXPECT_DOUBLE_EQ(state.local_value(static_cast<Mesh::local_ordinal_type>(local)),
                         accepted[local]);
    }
}

/** @brief Verifies graph-cache rebuilding when the non-orthogonal stencil expands. */
TEST(TurbulenceScalarTransportEquationTest, RebuildsCachedGraphWhenNonOrthogonalStencilExpands)
{
    auto mesh = make_2x2x2_mesh();
    FieldType state(mesh, "state");
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        state.set_owned_value(static_cast<Mesh::local_ordinal_type>(owned),
                              1.0 + static_cast<double>(owned));
    }
    state.sync_ghosts();
    FieldType diffusivity(mesh, 0.2, "diffusivity");
    SimpleFluid::FaceField<Pack> zero_flux(mesh, 0.0, "face_flux");
    Equation equation(mesh);
    Driver driver(mesh);

    const auto explicit_statistics = driver.advance(equation,
        state, zero_flux, 0.1, diffusivity, state, zero_provider(), zero_provider(), 1.0e-12,
        SimpleFluid::FVM::NonOrthogonalTreatment::Explicit);
    ASSERT_TRUE(explicit_statistics.converged);
    const auto explicit_matrix = DriverAccess::matrix(driver);

    const auto implicit_statistics = driver.advance(equation,
        state, zero_flux, 0.1, diffusivity, state, zero_provider(), zero_provider(), 1.0e-12,
        SimpleFluid::FVM::NonOrthogonalTreatment::Implicit);
    EXPECT_TRUE(implicit_statistics.converged);
    EXPECT_NE(DriverAccess::matrix(driver).getRawPtr(), explicit_matrix.getRawPtr());
}

/** @brief Verifies enforcement of the configured Dirichlet boundary value. */
TEST(TurbulenceScalarTransportEquationTest, HonorsConfiguredDirichletBoundaryValue)
{
    auto mesh = make_single_cell_mesh();
    FieldType state(mesh, 1.0, "state");
    FieldType diffusivity(mesh, 1.0, "diffusivity");
    SimpleFluid::FaceField<Pack> zero_flux(mesh, 0.0, "face_flux");
    SimpleFluid::BoundaryConditionMap boundaries;
    boundaries["xmin"] = {SimpleFluid::BoundaryConditionType::Dirichlet, 4.0};
    Equation equation(mesh, boundaries);
    Driver driver(mesh);

    const auto statistics = driver.advance(equation, state, zero_flux, 1.0, diffusivity, state,
                                             zero_provider(), zero_provider(), 1.0e-12);

    EXPECT_TRUE(statistics.converged);
    // Unit transient plus a boundary diffusion coefficient of two.
    EXPECT_NEAR(state.value(0), 3.0, 1.0e-10);
}

/** @brief Verifies Neumann-data extrapolation for advective boundary inflow. */
TEST(TurbulenceScalarTransportEquationTest, ExtrapolatesNeumannDataForAdvectiveBoundaryInflow)
{
    auto mesh = make_single_cell_mesh();
    FieldType state(mesh, 1.0, "state");
    FieldType diffusivity(mesh, 0.0, "diffusivity");
    SimpleFluid::FaceField<Pack> face_flux(mesh, 0.0, "face_flux");
    Mesh::local_ordinal_type xmin_face = -1;
    Mesh::local_ordinal_type xmax_face = -1;
    for (const auto& [batch_id, batch] : mesh->boundary_batches())
    {
        const auto& name = mesh->boundary_batch_name(batch_id);
        if (name == "xmin")
            xmin_face = batch.face_lids.front();
        if (name == "xmax")
            xmax_face = batch.face_lids.front();
    }
    ASSERT_GE(xmin_face, 0);
    ASSERT_GE(xmax_face, 0);
    face_flux.set_value(xmin_face, -1.0);
    face_flux.set_value(xmax_face, 1.0);

    SimpleFluid::BoundaryConditionMap boundaries;
    boundaries["xmin"] = {SimpleFluid::BoundaryConditionType::Neumann, 2.0};
    Equation equation(mesh, boundaries);
    Driver driver(mesh);

    const auto statistics = driver.advance(equation, state, face_flux, 1.0, diffusivity, state,
                                             zero_provider(), zero_provider(), 1.0e-12);

    ASSERT_TRUE(statistics.converged);
    // The unit cell has a 0.5 normal distance, so phi_face = 1 + 2*0.5.
    EXPECT_NEAR(state.value(0), 1.5, 1.0e-10);
}

/** @brief Verifies dynamic zero-wall values together with a fixed-cell constraint. */
TEST(TurbulenceScalarTransportEquationTest,
     AppliesDynamicZeroWallValueAndFixedCellConstraint)
{
    auto mesh = make_single_cell_mesh();
    FieldType state(mesh, 1.0, "state");
    FieldType diffusivity(mesh, 1.0, "diffusivity");
    SimpleFluid::FaceField<Pack> zero_flux(mesh, 0.0, "face_flux");
    Equation equation(mesh);
    Driver driver(mesh);

    Equation::boundary_overrides_type wall;
    wall.boundary_condition =
        [&](int batch_id, size_t)
            -> std::optional<SimpleFluid::BoundaryCondition>
    {
        if (mesh->boundary_batch_name(batch_id) == "xmin")
        {
            return SimpleFluid::BoundaryCondition{
                SimpleFluid::BoundaryConditionType::Dirichlet, 0.0};
        }
        return std::nullopt;
    };
    wall.boundary_value =
        [&](int batch_id, size_t) -> std::optional<Pack::scalar_type>
    {
        return mesh->boundary_batch_name(batch_id) == "xmin"
             ? std::optional<Pack::scalar_type>{0.0}
             : std::nullopt;
    };
    EXPECT_THROW(
        driver.advance(equation,
            state, zero_flux, 1.0, diffusivity, state, zero_provider(),
            zero_provider(), 1.0e-12,
            SimpleFluid::FVM::NonOrthogonalTreatment::Explicit, {}, &wall),
        std::invalid_argument);

    wall.allow_zero_dirichlet = true;
    wall.fixed_cell_value = [](Mesh::local_ordinal_type)
        -> std::optional<Pack::scalar_type>
    {
        return 2.5;
    };
    const auto statistics = driver.advance(equation,
        state, zero_flux, 1.0, diffusivity, state, zero_provider(),
        zero_provider(), 1.0e-12,
        SimpleFluid::FVM::NonOrthogonalTreatment::Explicit, {}, &wall);

    EXPECT_TRUE(statistics.converged);
    EXPECT_NEAR(state.value(0), 2.5, 1.0e-12);
}

/** @brief Verifies that dynamic providers preserve configuration on unselected faces. */
TEST(TurbulenceScalarTransportEquationTest,
     DynamicBoundaryProvidersLeaveUnselectedFacesConfigured)
{
    auto mesh = make_single_cell_mesh();
    FieldType state(mesh, 1.0, "state");
    FieldType diffusivity(mesh, 1.0, "diffusivity");
    SimpleFluid::FaceField<Pack> zero_flux(mesh, 0.0, "face_flux");
    SimpleFluid::BoundaryConditionMap boundaries;
    boundaries["xmax"] = {
        SimpleFluid::BoundaryConditionType::Dirichlet, 4.0};
    Equation equation(mesh, boundaries);
    Driver driver(mesh);

    Equation::boundary_overrides_type wall;
    wall.boundary_condition =
        [&](int batch_id, size_t)
            -> std::optional<SimpleFluid::BoundaryCondition>
    {
        if (mesh->boundary_batch_name(batch_id) == "xmin")
        {
            return SimpleFluid::BoundaryCondition{
                SimpleFluid::BoundaryConditionType::Dirichlet, 2.0};
        }
        return std::nullopt;
    };
    wall.boundary_value =
        [&](int batch_id, size_t) -> std::optional<Pack::scalar_type>
    {
        return mesh->boundary_batch_name(batch_id) == "xmin"
             ? std::optional<Pack::scalar_type>{2.0}
             : std::nullopt;
    };
    SimpleFluid::FVM::BoundaryCache<Pack> wall_diffusivity{{}, mesh};
    for (const auto& [batch_id, batch] : mesh->boundary_batches())
    {
        if (mesh->boundary_batch_name(batch_id) == "xmin")
        {
            wall_diffusivity.value[batch_id] =
                SimpleFluid::Arr<Pack::scalar_type>(batch.face_lids.size(), 0.5);
        }
    }
    wall.boundary_diffusivity = &wall_diffusivity;

    const auto statistics = driver.advance(equation,
        state, zero_flux, 1.0, diffusivity, state, zero_provider(),
        zero_provider(), 1.0e-12,
        SimpleFluid::FVM::NonOrthogonalTreatment::Implicit, {}, &wall);

    ASSERT_TRUE(statistics.converged);
    // Transient 1, overridden xmin coefficient 1, and fallback xmax
    // coefficient 2: (1 + 1*2 + 2*4) / (1 + 1 + 2) = 11/4.
    EXPECT_NEAR(state.value(0), 11.0 / 4.0, 1.0e-10);
}

/** @brief Repeated implicit assembly uses one collective graph policy and fresh factors. */
TEST(TurbulenceScalarTransportEquationTest, MixedRankDiffusivityAndChangedCoefficientsMatchFreshEquation)
{
    auto mesh = SimpleFluid::test::build_mesh<Pack>(
        SimpleFluid::test::make_box_database(4, 4, 4, 0.25));
    FieldType old_state(mesh, "old_state");
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
        old_state.set_owned_value(static_cast<Mesh::local_ordinal_type>(owned),
            1.0 + 0.01 * static_cast<double>(mesh->owned_cell_map()->getGlobalElement(owned)));
    old_state.sync_ghosts();
    FieldType diffusivity(mesh, 0.2, "diffusivity");
    if (mesh->owned_cell_map()->getComm()->getRank() == 0 && mesh->num_owned_cells() > 0)
        diffusivity.set_owned_value(0, 0.0);
    diffusivity.sync_ghosts();
    FieldType state(mesh, 1.0, "state"), fresh_state(mesh, 1.0, "fresh_state");
    SimpleFluid::FaceField<Pack> zero_flux(mesh, 0.0, "face_flux");
    SimpleFluid::LinearSolverOptions linear_options;
    linear_options.preconditioner = SimpleFluid::LinearPreconditioner::Jacobi;
    linear_options.reuse_preconditioner = true;
    Equation reused(mesh);
    Driver reused_driver(mesh);
    for (int step = 0; step < 4; ++step)
    {
        SCOPED_TRACE(step);
        if (step == 2)
        {
            for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
                diffusivity.set_owned_value(static_cast<Mesh::local_ordinal_type>(owned), 0.7);
            diffusivity.sync_ghosts();
        }
        const auto previous_setups = DriverAccess::preconditioner_setup_count(reused_driver);
        const auto previous_matrix = DriverAccess::matrix(reused_driver);
        Equation fresh(mesh);
        Driver fresh_driver(mesh);
        const auto dt = 0.1 + 0.03 * step;
        ASSERT_TRUE(reused_driver.advance(reused, old_state, zero_flux, dt, diffusivity, state,
            zero_provider(), zero_provider(), 1.0e-12,
            SimpleFluid::FVM::NonOrthogonalTreatment::Implicit, linear_options).converged);
        ASSERT_TRUE(fresh_driver.advance(fresh, old_state, zero_flux, dt, diffusivity, fresh_state,
            zero_provider(), zero_provider(), 1.0e-12,
            SimpleFluid::FVM::NonOrthogonalTreatment::Implicit, linear_options).converged);
        EXPECT_GT(DriverAccess::preconditioner_setup_count(reused_driver), previous_setups);
        const auto current_matrix = DriverAccess::matrix(reused_driver);
        if (step == 3)
        {
            EXPECT_EQ(current_matrix.getRawPtr(), previous_matrix.getRawPtr());
        }
        else
        {
            EXPECT_NE(current_matrix.getRawPtr(), previous_matrix.getRawPtr());
        }
        for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
            EXPECT_NEAR(state.value(static_cast<Mesh::local_ordinal_type>(owned)),
                fresh_state.value(static_cast<Mesh::local_ordinal_type>(owned)), 1.0e-9);
    }
}

/** @brief Empty ranks retain the neutral local positivity flag across graph expansion. */
TEST(TurbulenceScalarTransportEquationTest, EmptyOwnedRanksParticipateInImplicitCoefficientTransition)
{
    auto mesh = SimpleFluid::test::build_mesh<Pack>(
        SimpleFluid::test::make_box_database(1, 1, 1, 1.0));
    FieldType old_state(mesh, 1.0, "old_state"), state(mesh, 1.0, "state"), diffusivity(mesh, 0.0, "diffusivity");
    SimpleFluid::FaceField<Pack> flux(mesh, 0.0, "flux");
    Equation equation(mesh);
    Driver driver(mesh);
    for (int step = 0; step < 3; ++step)
    {
        if (step == 2)
        {
            for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
                diffusivity.set_owned_value(static_cast<Mesh::local_ordinal_type>(owned), 0.2);
            diffusivity.sync_ghosts();
        }
        EXPECT_TRUE(driver.advance(equation, old_state, flux, 0.1, diffusivity, state,
            zero_provider(), zero_provider(), 1.0e-12,
            SimpleFluid::FVM::NonOrthogonalTreatment::Implicit).converged);
        for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
            EXPECT_NEAR(state.value(static_cast<Mesh::local_ordinal_type>(owned)), 1.0, 1.0e-12);
    }
}


TEST(TurbulenceScalarTransportEquationTest, SteadyDiagnosticsExcludeStorageAndPreserveSolveCache)
{
    auto mesh = make_single_cell_mesh();
    FieldType state(mesh, 2.0, "state");
    FieldType diffusivity(mesh, 0.0, "diffusivity");
    SimpleFluid::FaceField<Pack> flux(mesh, 0.0, "flux");
    Equation equation(mesh);
    Driver driver(mesh);
    const Equation::scalar_provider_type source = [](auto) { return 8.0; };
    const Equation::scalar_provider_type sink = [](auto) { return 4.0; };
    ASSERT_TRUE(driver.advance(equation, state, flux, 0.1, diffusivity, state, source, sink, 1e-12).converged);
    const auto setups = DriverAccess::preconditioner_setup_count(driver);
    const auto matrix = DriverAccess::matrix(driver);
    ASSERT_FALSE(matrix.is_null());
    Pack::vector_type diagonal(mesh->owned_cell_map());
    matrix->getLocalDiagCopy(diagonal);
    const auto transient_diagonal = diagonal.getData(0)[0];
    auto report = driver.evaluate_diagnostics(equation, state, flux, diffusivity, source, sink,
        1e-12, SimpleFluid::FVM::NonOrthogonalTreatment::Explicit, nullptr,
        SimpleFluid::FVM::FaceCoefficientInterpolation::Harmonic, true);
    EXPECT_NEAR(report.pde.max_density, 0, 1e-11);
    EXPECT_EQ(DriverAccess::preconditioner_setup_count(driver), setups);
    EXPECT_EQ(DriverAccess::matrix(driver).getRawPtr(), matrix.getRawPtr());
    EXPECT_DOUBLE_EQ(state.value(0), 2.0);
    state.set_value(0, 3.0);
    state.sync_ghosts();
    report = driver.evaluate_diagnostics(equation, state, flux, diffusivity, source, sink,
        1e-12, SimpleFluid::FVM::NonOrthogonalTreatment::Explicit);
    EXPECT_NEAR(report.pde.max_density, 4, 1e-11);
    Equation::boundary_overrides_type overrides;
    overrides.fixed_cell_value = [](auto) { return std::optional<Pack::scalar_type>{2}; };
    report = driver.evaluate_diagnostics(equation, state, flux, diffusivity, source, sink,
        1e-12, SimpleFluid::FVM::NonOrthogonalTreatment::Explicit, &overrides);
    EXPECT_EQ(report.pde.included_count, 0);
    EXPECT_EQ(report.constraints.included_count, 1);
    EXPECT_NEAR(report.constraints.max_density, 1.0, 1e-12);
    EXPECT_NEAR(report.constraints.volume_rms, 1.0, 1e-12);
    EXPECT_NEAR(report.constraints.scale, 5.0, 1e-12);
    matrix->getLocalDiagCopy(diagonal);
    EXPECT_DOUBLE_EQ(diagonal.getData(0)[0], transient_diagonal);
}

TEST(TurbulenceScalarTransportEquationTest, ReportsAcceptedPositivityCorrection)
{
    auto mesh = make_single_cell_mesh();
    FieldType state(mesh, 1.0, "state");
    FieldType diffusivity(mesh, 0.0, "diffusivity");
    SimpleFluid::FaceField<Pack> flux(mesh, 0.0, "flux");
    Equation equation(mesh);
    Driver driver(mesh);
    driver.advance(equation, state, flux, 1.0, diffusivity, state, zero_provider(),
        [](auto) { return 9.0; }, 0.5);
    EXPECT_DOUBLE_EQ(state.value(0), 0.5);
    EXPECT_EQ(equation.clipping_statistics().count, 1);
    EXPECT_NEAR(equation.clipping_statistics().max_correction, 0.4, 1e-12);
    EXPECT_GT(equation.clipping_statistics().volume_integral, 0);
}

} // namespace
