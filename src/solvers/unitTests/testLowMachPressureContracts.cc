/** @file testLowMachPressureContracts.cc
 * @brief Independent material-volume projection, anchoring and collective transaction contracts.
 */
#include "FVM/ALEControlVolumeState.hh"
#include "geometry/PlanarALEMeshMotion.hh"
#include "geometry/mesh/MultiRegionMesh.hh"
#include "geometry/mesh/OrthogonalCartesian3D.hh"
#include "geometry/unitTests/region_mesh_helpers.hh"
#include "solvers/LowMachPressureDriver.hh"
#include "utils/testing_environment.hh"
#include <BelosTypes.hpp>
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <numbers>
#include <vector>

namespace
{
namespace S = SimpleFluid;
using Driver = S::Reacting::LowMachPressureDriver;
using Pressure = Driver::Equation;
using Mesh = Pressure::Mesh;
using LO = Pressure::Pack::local_ordinal_type;
using Vector = Pressure::VectorField::vec_type;
testing::Environment* const environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);

struct Published
{
    std::vector<double> pressure, carrier;
    std::vector<Vector> velocity;
};

struct Fixture
{
    std::shared_ptr<Mesh> grid;
    Pressure equation;
    Driver driver;
    Pressure::ScalarField rho, mechanical;
    Pressure::VectorField velocity;
    Pressure::FaceField theta, slip, predictor, corrected;
    std::vector<double> target, chi;
    int bad_rank = 0;
    bool gauge_lower = false;

    static std::shared_ptr<Mesh> mesh()
    {
        Mesh::DistributionOptions distribution;
        distribution.allow_empty_partitions = true;
        // Two cells of volume 2 m3, unit face area, and center separation 2 m.
        return std::make_shared<Mesh>(std::make_shared<S::Meshes::OrthogonalCartesian3D>(S::Vec3D<S::ArrReal>{
                                          S::ArrReal{0., 1.}, S::ArrReal{0., 1.}, S::ArrReal{0., 2., 4.}}),
            distribution);
    }
    Fixture()
        : grid(mesh()), equation(grid), driver(grid), rho(grid, 2.0, "rho"), mechanical(grid, 0.0, "mechanical"),
          velocity(grid, Vector{}, "velocity"), theta(grid, 0.0, "theta"), slip(grid, 0.0, "slip_material"),
          predictor(grid, 0.0, "predictor_carrier"), corrected(grid, 7.0, "corrected_carrier"),
          target(grid->num_owned_cells()), chi(grid->num_owned_cells(), 0.0)
    {
        const auto comm = grid->owned_cell_map()->getComm();
        const int local_empty = grid->num_owned_cells() == 0 ? 1 : 0;
        int empty = 0;
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_SUM, 1, &local_empty, &empty);
        EXPECT_EQ(empty, std::max(0, comm->getSize() - 2));
        const int local_cells = static_cast<int>(grid->num_owned_cells());
        int global_cells = 0;
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_SUM, 1, &local_cells, &global_cells);
        EXPECT_EQ(global_cells, 2);
        const int empty_candidate = local_empty ? comm->getRank() : -1;
        int empty_rank = -1;
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &empty_candidate, &empty_rank);
        bad_rank = empty_rank >= 0 ? empty_rank : comm->getSize() - 1;
        if (comm->getSize() == 4)
        {
            EXPECT_EQ(empty, 2);
            if (comm->getRank() == bad_rank)
                EXPECT_EQ(grid->num_owned_cells(), 0U);
        }
        // The gauge is selected by the algebraic map; physical expectations use its centroid.
        const auto gauge = grid->owned_cell_map()->getMinAllGlobalIndex();
        int local_gauge_lower = 0, local_gauge_count = 0, global_gauge_lower = 0, global_gauge_count = 0;
        for (std::size_t c = 0; c < target.size(); ++c)
        {
            const auto cell = static_cast<LO>(c);
            EXPECT_DOUBLE_EQ(grid->cell_volume(cell), 2.);
            if (grid->cell_global_id(cell) == gauge)
            {
                local_gauge_lower = lower(cell) ? 1 : 0;
                local_gauge_count++;
            }
        }
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_SUM, 1, &local_gauge_lower, &global_gauge_lower);
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_SUM, 1, &local_gauge_count, &global_gauge_count);
        EXPECT_EQ(global_gauge_count, 1);
        gauge_lower = global_gauge_lower != 0;
        rho.sync_ghosts();
        configure(.5, .2, .1);
        reset_outputs();
    }
    bool lower(LO cell) const { return grid->cell_centroid(cell).z < 2.; }
    double orientation(LO face) const
    {
        const auto owner = grid->owner_cell(face), neighbor = grid->neighbor_cell(face);
        EXPECT_GT(
            grid->face_area_vector(face).z * (grid->cell_centroid(neighbor).z - grid->cell_centroid(owner).z), 0.);
        return lower(owner) ? 1. : -1.;
    }
    S::LinearSolverOptions linear() const
    {
        S::LinearSolverOptions result;
        result.tolerance = 1e-13;
        result.verbosity = 0;
        result.preconditioner = S::LinearPreconditioner::None;
        return result;
    }
    void configure(double fraction, double slip_z, double carrier_z)
    {
        for (std::size_t c = 0; c < target.size(); ++c)
            target[c] = lower(static_cast<LO>(c)) ? 1. : -1.;
        for (const auto face : theta.owned_face_ids())
        {
            const bool interior = !grid->is_geometry_exterior_face(face);
            const double sign = interior ? orientation(face) : 0.;
            theta.set_owned_value(face, interior ? fraction : 0.);
            slip.set_owned_value(face, slip_z * sign);
            predictor.set_owned_value(face, carrier_z * sign);
            if (interior)
            {
                EXPECT_DOUBLE_EQ(grid->face_area(face), 1.);
                EXPECT_DOUBLE_EQ(grid->face_cell_center_distance(face), 2.);
            }
        }
        theta.sync_ghosts();
        slip.sync_ghosts();
        predictor.sync_ghosts();
    }
    void reset_outputs(bool sentinels = false)
    {
        for (std::size_t c = 0; c < target.size(); ++c)
        {
            const auto cell = static_cast<LO>(c);
            mechanical.set_owned_value(cell, sentinels ? 11. : 0.);
            velocity.set_owned_value(cell, sentinels ? Vector{7., 8., 9.} : Vector{});
        }
        corrected.owned_data().putScalar(sentinels ? 13. : 7.);
        mechanical.sync_ghosts();
        velocity.sync_ghosts();
        corrected.sync_ghosts();
    }
    Published snapshot() const
    {
        Published result;
        for (std::size_t c = 0; c < target.size(); ++c)
        {
            result.pressure.push_back(mechanical.value(static_cast<LO>(c)));
            result.velocity.push_back(velocity.value(static_cast<LO>(c)));
        }
        for (const auto face : corrected.owned_face_ids())
            result.carrier.push_back(corrected.value(face));
        return result;
    }
    void unchanged(const Published& saved) const
    {
        for (std::size_t c = 0; c < target.size(); ++c)
        {
            EXPECT_DOUBLE_EQ(mechanical.value(static_cast<LO>(c)), saved.pressure[c]);
            for (std::size_t axis = 0; axis < 3; ++axis)
                EXPECT_DOUBLE_EQ(velocity.value(static_cast<LO>(c)).component(axis), saved.velocity[c].component(axis));
        }
        std::size_t row = 0;
        for (const auto face : corrected.owned_face_ids())
            EXPECT_DOUBLE_EQ(corrected.value(face), saved.carrier[row++]);
    }
    Driver::Result project(const Pressure::Mode& mode, const S::LinearSolverOptions& controls, double tolerance,
        Pressure::CellPressureGradient gradient = Pressure::CellPressureGradient::HomogeneousNeumann)
    {
        return driver.project(equation, {rho, 1., target, predictor, gradient}, mode, {corrected, mechanical, velocity},
            controls, tolerance);
    }
    Driver::Result project(const S::LinearSolverOptions& controls)
    {
        return project(Pressure::Material{chi, theta, slip}, controls, 1e-11);
    }
    void nonunit_oracle(const Driver::Result& result, double fraction) const
    {
        // Independently: q_material=1 m3/s, q_carrier=(1-.2)/theta.
        // Bare pressure mobility is .25 m3/(Pa*s), so p_lower-p_upper=4*(q_carrier-.1).
        const double carrier = fraction == .5 ? 1.6 : .4;
        const double pressure_difference = fraction == .5 ? 6. : 1.2;
        EXPECT_TRUE(result.linear.converged);
        EXPECT_NEAR(result.thermodynamic_pressure_increment, 0., 1e-12);
        EXPECT_LE(result.maximum_continuity_residual, 1e-11);
        EXPECT_LE(result.maximum_linearized_continuity_residual, 1e-11);
        const double gauge_value = gauge_lower ? pressure_difference : 0.;
        for (std::size_t c = 0; c < target.size(); ++c)
            EXPECT_NEAR(mechanical.value(static_cast<LO>(c)),
                (lower(static_cast<LO>(c)) ? pressure_difference : 0.) - gauge_value, 2e-11);
        for (const auto face : corrected.owned_face_ids())
        {
            if (grid->is_geometry_exterior_face(face))
                EXPECT_DOUBLE_EQ(corrected.value(face), 0.);
            else
            {
                const double sign = orientation(face);
                EXPECT_NEAR(corrected.value(face), sign * carrier, 2e-12);
                EXPECT_NEAR(fraction * corrected.value(face) + slip.value(face), sign, 2e-12);
            }
        }
        // The adjacent cell must see the new rate on its ghost face too,
        // including after changing the fraction or rejecting an earlier solve.
        for (std::size_t i = 0; i < corrected.num_local_entries(); ++i)
        {
            const auto face = static_cast<LO>(i);
            const double expected = grid->is_geometry_exterior_face(face) ? 0. : orientation(face) * carrier;
            EXPECT_NEAR(corrected.local_value(face), expected, 2e-12);
        }
    }
    void zero_theta_oracle(const Driver::Result& result) const
    {
        // Each isolated row solves chi_i*dp_i/dt=target_i: dp_lower=2 Pa, dp_upper=-4 Pa.
        // The material flux cannot respond, but bare carrier mobility yields .1+.25*(2-(-4))=1.6.
        const double gauge_increment = gauge_lower ? 2. : -4.;
        EXPECT_TRUE(result.linear.converged);
        EXPECT_NEAR(result.thermodynamic_pressure_increment, gauge_increment, 2e-11);
        EXPECT_NEAR(result.maximum_continuity_residual, 1., 2e-12);
        EXPECT_LE(result.maximum_linearized_continuity_residual, 1e-11);
        double local_velocity_change = 0.;
        for (std::size_t c = 0; c < target.size(); ++c)
        {
            const auto cell = static_cast<LO>(c);
            EXPECT_NEAR(
                mechanical.value(cell) + result.thermodynamic_pressure_increment, lower(cell) ? 2. : -4., 2e-11);
            const auto u = velocity.value(cell);
            EXPECT_TRUE(std::isfinite(u.z));
            // Closed-Neumann boundary-aware least squares has Nzz=2^2+1^2=5
            // and rhs_z=2*(-6)=-12, hence grad_z=-2.4 and delta_u_z=+1.2.
            EXPECT_NEAR(u.z, 1.2, 2e-11);
            EXPECT_NEAR(u.x, 0., 1e-12);
            EXPECT_NEAR(u.y, 0., 1e-12);
            local_velocity_change += std::abs(u.z);
        }
        double global_velocity_change = 0.;
        Teuchos::reduceAll(*grid->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_velocity_change,
            &global_velocity_change);
        EXPECT_GT(global_velocity_change, 0.); // No theta multiplier is allowed in the momentum correction.
        for (const auto face : corrected.owned_face_ids())
        {
            if (grid->is_geometry_exterior_face(face))
                EXPECT_DOUBLE_EQ(corrected.value(face), 0.);
            else
            {
                EXPECT_NEAR(corrected.value(face), orientation(face) * 1.6, 2e-12);
                EXPECT_DOUBLE_EQ(theta.value(face) * corrected.value(face) + slip.value(face), 0.);
            }
        }
    }
};

TEST(LowMachPressureContractsTest, NonunitMaterialFractionsPreserveCarrierFluxAndPhysicalGaugeOracle)
{
    Fixture fixture;
    for (const double fraction : {.5, 2.})
    {
        SCOPED_TRACE(fraction);
        fixture.configure(fraction, .2, .1);
        fixture.reset_outputs();
        fixture.nonunit_oracle(fixture.project(fixture.linear()), fraction);
    }
}

TEST(LowMachPressureContractsTest, RepeatedTwoPointProjectionRefreshesGroundingAndFaceCoefficients)
{
    Fixture fixture;
    auto linear = fixture.linear();
    linear.preconditioner = S::LinearPreconditioner::Jacobi;
    linear.reuse_preconditioner = true;
    fixture.nonunit_oracle(fixture.project(linear), .5);

    const auto set_chi = [&](double lower, double upper)
    {
        for (size_t c = 0; c < fixture.chi.size(); ++c)
            fixture.chi[c] = fixture.lower(static_cast<LO>(c)) ? lower : upper;
    };
    set_chi(.5, .25);
    fixture.reset_outputs();
    const auto reactive = fixture.project(linear);
    // Material mobility is 1/8 and the two RHS entries are +/-3/4.
    // Solving the coupled rows gives lower and upper corrections 6/7 and -12/7 Pa.
    EXPECT_TRUE(reactive.linear.converged);
    EXPECT_LE(reactive.maximum_linearized_continuity_residual, 1e-11);
    EXPECT_NEAR(reactive.thermodynamic_pressure_increment, fixture.gauge_lower ? 6. / 7. : -12. / 7., 2e-11);
    for (size_t c = 0; c < fixture.chi.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        EXPECT_NEAR(fixture.mechanical.value(cell) + reactive.thermodynamic_pressure_increment,
            fixture.lower(cell) ? 6. / 7. : -12. / 7., 2e-11);
    }

    fixture.configure(0., 0., .1);
    fixture.reset_outputs();
    const auto isolated = fixture.project(linear);
    EXPECT_EQ(isolated.linear.preconditioner_builds, 1u);
    fixture.zero_theta_oracle(isolated);

    // A finite face coefficient and finite susceptibility overflow the lower
    // row diagonal. Fail collectively and keep the last published fields.
    constexpr double maximum = std::numeric_limits<double>::max();
    fixture.rho.owned_data().putScalar(.25);
    fixture.rho.sync_ghosts();
    fixture.configure(.375 * maximum, 0., 0.);
    set_chi(.625 * maximum, 0.);
    const auto published = fixture.snapshot();
    EXPECT_THROW((void) fixture.project(linear), std::exception);
    fixture.unchanged(published);

    fixture.rho.owned_data().putScalar(2.);
    fixture.rho.sync_ghosts();
    fixture.configure(0., 0., .1);
    set_chi(.5, .25);
    fixture.reset_outputs();
    fixture.zero_theta_oracle(fixture.project(linear));

    fixture.configure(2., .2, .1);
    set_chi(0., 0.);
    fixture.reset_outputs();
    fixture.nonunit_oracle(fixture.project(linear), 2.);
}

TEST(LowMachPressureContractsTest, MaterialRatesAreFreshAfterIncompatibleAndBareCarrierProjections)
{
    Fixture f;
    f.nonunit_oracle(f.project(f.linear()), .5);
    f.configure(2., -.25, .5);
    const auto saved = f.snapshot();
    // The predictor has already written all material faces when the
    // closed solve discovers that both cells have a positive target.
    std::ranges::fill(f.target, 1.);
    EXPECT_THROW((void) f.project(f.linear()), std::runtime_error);
    f.unchanged(saved);

    f.configure(2., .2, .1);
    f.reset_outputs();
    const auto bare = f.project(Pressure::Closed{}, f.linear(), 1.e-11);
    EXPECT_LE(bare.maximum_continuity_residual, 1.e-11);
    for (const auto face : f.corrected.owned_face_ids())
        if (!f.grid->is_geometry_exterior_face(face))
            EXPECT_NEAR(f.corrected.value(face), f.orientation(face), 1.e-11);

    f.reset_outputs();
    f.nonunit_oracle(f.project(f.linear()), 2.);
}

TEST(LowMachPressureContractsTest, TwoPointProjectionAgreesOnRebuildWithDifferentDriverHistories)
{
    Fixture f;
    Driver cold(f.grid);
    for (size_t c = 0; c < f.chi.size(); ++c)
        f.chi[c] = f.lower(static_cast<LO>(c)) ? .5 : .25;
    // Keep both off-rank columns in the graph even at zero mobility.
    f.configure(0., 0., .1);
    f.zero_theta_oracle(f.project(f.linear()));
    f.configure(.5, .2, .1);
    f.reset_outputs();
    // At four ranks the empty owner alone has no graph for this projection.
    auto& driver = f.grid->owned_cell_map()->getComm()->getRank() == f.bad_rank ? cold : f.driver;
    const auto projected = driver.project(f.equation, {f.rho, 1., f.target, f.predictor},
        Pressure::Material{f.chi, f.theta, f.slip}, {f.corrected, f.mechanical, f.velocity}, f.linear(), 1e-11);
    EXPECT_TRUE(projected.linear.converged);
    for (size_t c = 0; c < f.chi.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        EXPECT_NEAR(f.mechanical.value(cell) + projected.thermodynamic_pressure_increment,
            f.lower(cell) ? 6. / 7. : -12. / 7., 2e-11);
    }
}

TEST(LowMachPressureContractsTest, KineticProjectionPreservesTheDirectlyTransportedAnchor)
{
    Fixture f;
    constexpr double anchored = 0x1p-104;
    f.configure(.5, anchored, 1.);
    for (size_t c = 0; c < f.target.size(); ++c)
        f.target[c] = f.lower(static_cast<LO>(c)) ? anchored : -anchored;
    const auto result = f.project(Pressure::KineticMaterial{f.chi, f.theta, f.slip, f.predictor}, f.linear(), 0x1p-150);
    // A conventional slip offset would round the anchored perturbation out of
    // .5*phi0 + S. No pressure response is required when W0 meets the target.
    EXPECT_TRUE(result.linear.converged);
    EXPECT_EQ(result.maximum_continuity_residual, 0.);
    EXPECT_EQ(result.maximum_linearized_continuity_residual, 0.);
    for (const auto face : f.corrected.owned_face_ids())
        EXPECT_EQ(f.corrected.value(face), f.predictor.value(face));
    for (size_t c = 0; c < f.target.size(); ++c)
        EXPECT_EQ(f.mechanical.value(static_cast<LO>(c)), 0.);
}

TEST(LowMachPressureContractsTest, KineticProjectionCorrectsTheReferenceDifferenceWithNonunitMobility)
{
    Fixture f;
    f.configure(.75, .125, .5);
    Pressure::FaceField reference(f.grid, 0., "kinetic_reference_carrier");
    for (const auto face : reference.owned_face_ids())
        if (!f.grid->is_geometry_exterior_face(face))
            reference.set_owned_value(face, .25 * f.orientation(face));
    reference.sync_ghosts();
    for (size_t c = 0; c < f.target.size(); ++c)
        f.target[c] = f.lower(static_cast<LO>(c)) ? .875 : -.875;
    using Gradient = Pressure::CellPressureGradient;
    for (const auto gradient : {Gradient::HomogeneousNeumann, Gradient::Interior})
    {
        const bool interior = gradient == Gradient::Interior;
        SCOPED_TRACE(interior);
        f.reset_outputs();
        const auto result =
            f.project(Pressure::KineticMaterial{f.chi, f.theta, f.slip, reference}, f.linear(), 1e-12, gradient);
        // W0=.125 at phi0=.25, so the .875 target requires phi=1.25.
        // Bare mobility .25 and predictor .5 give p_lower-p_upper=3.
        EXPECT_TRUE(result.linear.converged);
        EXPECT_LE(result.maximum_continuity_residual, 1e-12);
        EXPECT_LE(result.maximum_linearized_continuity_residual, 1e-12);
        for (const auto face : f.corrected.owned_face_ids())
            if (f.grid->is_geometry_exterior_face(face))
                EXPECT_DOUBLE_EQ(f.corrected.value(face), 0.);
            else
                EXPECT_NEAR(f.corrected.value(face), 1.25 * f.orientation(face), 1e-12);
        for (size_t c = 0; c < f.target.size(); ++c)
        {
            const auto cell = static_cast<LO>(c);
            EXPECT_NEAR(f.mechanical.value(cell), 3. * (f.lower(cell) - f.gauge_lower), 1e-12);
            // The interior gradient is -3/2. The homogeneous Neumann wall sample increases Nzz from 4 to 5.
            const auto u = f.velocity.value(cell);
            EXPECT_NEAR(u.z, interior ? .75 : .6, 1e-12);
            EXPECT_NEAR(u.x, 0., 1e-12);
            EXPECT_NEAR(u.y, 0., 1e-12);
        }
    }
}

TEST(LowMachPressureContractsTest, AnchoredRecoveryUsesFrozenInputsAndRejectsAliasedScratch)
{
    Fixture f;
    f.configure(.75, .125, .5);
    Pressure::FaceField reference(f.grid, 0., "frozen_carrier_reference");
    for (const auto face : reference.owned_face_ids())
        if (!f.grid->is_geometry_exterior_face(face))
            reference.set_owned_value(face, .25 * f.orientation(face));
    reference.sync_ghosts();
    for (size_t c = 0; c < f.target.size(); ++c)
        f.target[c] = f.lower(static_cast<LO>(c)) ? .875 : -.875;
    const auto closed = f.equation.close(
        {f.rho, 1., f.target, f.predictor}, Pressure::KineticMaterial{f.chi, f.theta, f.slip, reference}, 1e-12);

    // W0=.125 at phi0=.25 requires corrected phi=1.25. The frozen carrier mobility
    // is .25, so the pressure difference must be 3 when the predictor is .5.
    Pressure::ScalarField correction(f.grid, 0., "analytic_pressure_correction");
    for (size_t c = 0; c < f.target.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        correction.set_owned_value(cell, 3. * (f.lower(cell) - f.gauge_lower));
    }
    correction.sync_ghosts();
    f.configure(.25, .5, .75);
    f.rho.put_value(8.);
    reference.put_value(7.);
    std::ranges::fill(f.chi, 10.);

    Pressure::FaceField flux(f.grid, 0., "recovered_carrier");
    Pressure::VectorField gradient(f.grid, "recovered_gradient");
    const Pressure::State state{f.corrected, f.mechanical, f.velocity};
    const auto before = f.snapshot();
    EXPECT_THROW(
        (void) f.equation.recover_candidate(closed, correction, state, {f.corrected, gradient}), std::exception);
    f.unchanged(before);
    const auto candidate = f.equation.recover_candidate(closed, correction, state, {flux, gradient});
    EXPECT_DOUBLE_EQ(candidate.residuals.maximum_continuity_residual, 0.);
    EXPECT_DOUBLE_EQ(candidate.residuals.maximum_linearized_continuity_residual, 0.);
    // Standalone recovery publishes its scratch overlap even for a
    // two-point face law. The cell correction is -dt/rho times this gradient.
    for (size_t c = 0; c < f.grid->num_local_cells(); ++c)
        EXPECT_NEAR(gradient.local_value(static_cast<LO>(c)).z, -1.2, 2.e-12);
    for (size_t c = 0; c < f.target.size(); ++c)
    {
        EXPECT_DOUBLE_EQ(candidate.mechanical_pressure[c], correction.owned_value(static_cast<LO>(c)));
        EXPECT_NEAR(candidate.velocity[c].z, .6, 1e-12);
    }
    for (const auto face : flux.owned_face_ids())
        EXPECT_DOUBLE_EQ(
            flux.owned_value(face), f.grid->is_geometry_exterior_face(face) ? 0. : 1.25 * f.orientation(face));
    f.unchanged(before);
}

TEST(LowMachPressureContractsTest, DrivenAnnularProjectionUsesPhysicalAreasAndInteriorCellGradients)
{
    // Manufacture a pressure correction linear in Cartesian coordinates. Its flux through
    // each interior sector face follows from the physical scalar area and midpoint normal.
    using Cylinder = Mesh::Cylindrical;
    constexpr double dt = .25, density = 2., fraction = .625;
    const Vector gradient{.75, -.5, .25};
    const S::ArrReal radius{1., 1.5, 2.5}, height{0., .5, 1.5};
    for (const unsigned sectors : {3u, 8u})
    {
        const double angle = std::numbers::pi / 4;
        S::ArrReal azimuth;
        for (unsigned j = 0; j <= sectors; ++j)
            azimuth.push_back(j * angle);
        const auto native = std::make_shared<Cylinder>(S::Vec3D<S::ArrReal>{radius, azimuth, height});
        const auto mesh = std::make_shared<Mesh>(native);
        Pressure equation(mesh);
        Driver driver(mesh);
        Pressure::ScalarField rho(mesh, density, "density"), pressure(mesh, 0., "mechanical");
        Pressure::VectorField velocity(mesh, Vector{}, "velocity");
        Pressure::FaceField theta(mesh, fraction, "theta"), zero(mesh, 0., "anchor"), flux(mesh, 0., "carrier");
        const auto physical_flux = [&](LO face)
        {
            if (mesh->is_geometry_exterior_face(face))
                return 0.;
            const auto id = native->face_id(mesh->face_geometry_global_id(face));
            const double r = radius[id.i], a = azimuth[id.j];
            Vector area;
            if (id.orientation == Cylinder::R_FACE)
            {
                const double magnitude = r * angle * (height[id.k + 1] - height[id.k]);
                area = Vector{std::cos(a + angle / 2), std::sin(a + angle / 2), 0.} * magnitude;
            }
            else if (id.orientation == Cylinder::THETA_FACE)
                area = Vector{-std::sin(a), std::cos(a), 0.} *
                       ((radius[id.i + 1] - r) * (height[id.k + 1] - height[id.k]));
            else
                area = Vector{0., 0., .5 * (radius[id.i + 1] * radius[id.i + 1] - r * r) * angle};
            EXPECT_LT((mesh->face_area_vector(face) - area).norm(), 1e-14);
            return -dt / density * gradient.dot(area);
        };

        std::vector<double> target(mesh->num_owned_cells()), chi(target.size(), 0.);
        for (size_t c = 0; c < target.size(); ++c)
        {
            const auto cell = static_cast<LO>(c);
            for (const auto face : mesh->faces(cell))
                target[c] += (mesh->owner_cell(face) == cell ? fraction : -fraction) * physical_flux(face);
        }
        S::LinearSolverOptions controls;
        controls.preconditioner = S::LinearPreconditioner::None;
        controls.tolerance = 1e-13;
        const auto result = driver.project(equation, {rho, dt, target, zero, Pressure::CellPressureGradient::Interior},
            Pressure::KineticMaterial{chi, theta, zero, zero}, {flux, pressure, velocity}, controls, 1e-12);
        EXPECT_TRUE(result.linear.converged);
        EXPECT_LE(result.maximum_continuity_residual, 1e-12);
        for (const auto face : flux.owned_face_ids())
        {
            EXPECT_NEAR(flux.owned_value(face), physical_flux(face), 2e-12);
            if (mesh->is_geometry_exterior_face(face))
                continue;
            const auto left = mesh->owner_cell(face), right = mesh->neighbor_cell(face);
            const auto displacement = mesh->cell_centroid(right) - mesh->cell_centroid(left);
            EXPECT_NEAR(pressure.local_value(right) - pressure.local_value(left), gradient.dot(displacement), 2e-12);
        }
        for (size_t c = 0; c < target.size(); ++c)
            EXPECT_LT((velocity.owned_value(static_cast<LO>(c)) + gradient * (dt / density)).norm(), 2e-12);
    }
}

TEST(LowMachPressureContractsTest, CompositeTwoPointRowAcceptsEightInteriorNeighborsAndTheEosDiagonal)
{
    // Each triangular neighbor is centered on the perpendicular bisector
    // of an octagon side. The axial faces are both closed. With chi > 0
    // the center row is never replaced by a pressure datum.
    using Composite = Mesh::MultiRegion;
    S::Arr<Vector> nodes{{-1., -2., 0.}, {1., -2., 0.}, {2., -1., 0.}, {2., 1., 0.}, {1., 2., 0.}, {-1., 2., 0.},
        {-2., 1., 0.}, {-2., -1., 0.}};
    S::Arr<S::Arr<unsigned>> cells{{0, 1, 2, 3, 4, 5, 6, 7}};
    for (unsigned a = 0; a < 8; ++a)
    {
        const auto b = (a + 1) % 8;
        nodes.push_back((nodes[a] + nodes[b]) * .75);
        cells.push_back({b, a, a + 8});
    }
    const auto layer = std::make_shared<Mesh::SemiStructured>(nodes, cells, S::ArrReal{0., 1.});
    const auto geometry =
        std::make_shared<Composite>(std::vector<Composite::Region>{S::Meshes::native_region("wide extrusion", layer)},
            std::vector<Composite::Interface>{});
    const auto grid = std::make_shared<Mesh>(geometry, Mesh::DistributionOptions{.allow_empty_partitions = true});
    constexpr double dt = .125, density = 2.;
    constexpr Vector gradient{.75, -.5, 0.};
    Pressure equation(grid);
    Driver driver(grid);
    Pressure::ScalarField rho(grid, density, "density"), pressure(grid, 0., "mechanical");
    Pressure::VectorField velocity(grid, Vector{}, "velocity");
    Pressure::FaceField predictor(grid, 0., "predictor"), flux(grid, 0., "carrier"), theta(grid, 1., "fraction"),
        slip(grid, 0., "slip");
    const auto exact = [&](LO face)
    { return grid->is_geometry_exterior_face(face) ? 0. : -dt * gradient.dot(grid->face_area_vector(face)) / density; };
    std::vector<double> target(grid->num_owned_cells()), chi(target.size());
    for (size_t c = 0; c < target.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        chi[c] = .03125 * grid->cell_volume(cell);
        target[c] = chi[c] * gradient.dot(grid->cell_centroid(cell)) / dt;
        size_t adjacent = 0;
        for (const auto face : grid->faces(cell))
        {
            if (grid->is_geometry_exterior_face(face))
                continue;
            ++adjacent;
            const auto d = grid->cell_center_vector(face, cell);
            EXPECT_EQ(grid->face_area_vector(face).cross(d), Vector{});
            target[c] += (grid->owner_cell(face) == cell ? 1. : -1.) * exact(face);
        }
        EXPECT_EQ(adjacent, grid->cell_geometry_global_id(cell) == 0 ? 8u : 1u);
    }
    S::LinearSolverOptions linear;
    linear.preconditioner = S::LinearPreconditioner::None;
    linear.tolerance = 1.e-13;
    const auto result = driver.project(equation, {rho, dt, target, predictor, Pressure::CellPressureGradient::Interior},
        Pressure::Material{chi, theta, slip}, {flux, pressure, velocity}, linear, 1.e-12);
    EXPECT_TRUE(result.linear.converged);
    EXPECT_LE(result.maximum_linearized_continuity_residual, 1.e-12);
    for (const auto face : flux.owned_face_ids())
        EXPECT_NEAR(
            flux.owned_value(face), exact(face), 2.e-12 * dt * gradient.norm() * grid->face_area(face) / density);
}

std::shared_ptr<Mesh> skew_composite(unsigned n, bool strip = false)
{
    S::Arr<Vector> nodes;
    S::Arr<S::Arr<unsigned>> cells;
    const unsigned ny = strip ? 1 : n;
    for (unsigned j = 0; j <= ny; ++j)
        for (unsigned i = 0; i <= n; ++i)
        {
            const double y = double(j) / ny;
            nodes.push_back({double(i) / n + .375 * y, y, 0.});
            if (i < n && j < ny)
            {
                const auto p = j * (n + 1) + i;
                cells.push_back({p, p + 1, p + n + 2, p + n + 1});
            }
        }
    const auto z = strip ? S::ArrReal{0., 1.} : S::ArrReal{0., .25, .5, 1.};
    const auto child = std::make_shared<Mesh::SemiStructured>(nodes, cells, z);
    auto geometry = std::make_shared<Mesh::MultiRegion>(
        std::vector<Mesh::MultiRegion::Region>{S::Meshes::native_region("sheared", child)},
        std::vector<Mesh::MultiRegion::Interface>{});
    return std::make_shared<Mesh>(geometry, Mesh::DistributionOptions{.allow_empty_partitions = true});
}

void check_composite_cap(const std::shared_ptr<Mesh>& grid, Vector gradient, double cap_center_x, double area,
    Driver* retained = nullptr, double height = 1.125)
{
    constexpr double dt = .125, defect = .03125;
    const auto comm = grid->owned_cell_map()->getComm();
    const int local_empty = grid->num_owned_cells() == 0;
    int empty = 0;
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_SUM, 1, &local_empty, &empty);
    EXPECT_EQ(empty, std::max(0, comm->getSize() - static_cast<int>(grid->owned_cell_map()->getGlobalNumElements())));
    S::PlanarALEMeshMotion<Pressure::Pack> motion(grid);
    motion.begin_trial(height, dt);
    const auto ale = S::FVM::make_validated_planar_ale_control_volume_state(*grid, motion);
    Pressure equation(grid);
    Driver fresh(grid);
    auto* driver = retained ? retained : &fresh;
    auto policy = Pressure::CellPressureGradient::Interior;
    Pressure::ScalarField rho(grid, 0., "density"), pressure(grid, 0., "mechanical_pressure");
    Pressure::VectorField velocity(grid, Vector{}, "velocity");
    Pressure::FaceField theta(grid, 0., "material_fraction"), material(grid, 0., "relative_anchor"),
        predictor(grid, 0., "predictor_carrier"), corrected(grid, 7., "corrected_carrier");
    std::vector<unsigned char> cap(grid->num_owned_faces());
    const auto density = [&](LO cell) { return 2. + grid->cell_centroid(cell).x; };
    const auto fraction = [&](LO face) { return .5 + .125 * grid->face_centroid(face).y; };
    const auto is_cap = [&](LO face)
    { return grid->is_geometry_exterior_face(face) && grid->face_normal(face).z > 0.; };
    const auto relative = [&](LO face)
    {
        if (grid->is_geometry_exterior_face(face))
            return 0.;
        const double rho_face = .5 * (density(grid->owner_cell(face)) + density(grid->neighbor_cell(face)));
        return -dt * gradient.dot(grid->face_area_vector(face)) / rho_face;
    };
    for (const auto face : predictor.owned_face_ids())
    {
        cap[face] = is_cap(face);
        theta.set_owned_value(face, fraction(face));
        predictor.set_owned_value(face, ale.face_mesh_fluxes()[face]);
        if (cap[face])
            material.set_owned_value(face, .025 * grid->face_area(face));
    }
    material.sync_ghosts();
    theta.sync_ghosts();
    predictor.sync_ghosts();
    // The cap-area-weighted cell centroid fixes the pressure datum independently of the gauge ID.
    const auto correction = [&](LO cell)
    { return gradient.dot(grid->cell_centroid(cell) - Vector{cap_center_x, .5, .75 * height}); };
    std::vector<double> target(grid->num_owned_cells()), chi(target.size());
    for (size_t c = 0; c < target.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        rho.set_owned_value(cell, density(cell));
        chi[c] = .0625 * grid->cell_volume(cell);
        target[c] = chi[c] * correction(cell) / dt + defect * grid->cell_volume(cell) / (area * height);
        for (const auto face : grid->faces(cell))
            target[c] += is_cap(face) ? .025 * grid->face_area(face)
                                      : (grid->owner_cell(face) == cell ? 1. : -1.) * fraction(face) * relative(face);
    }
    rho.sync_ghosts();
    S::LinearSolverOptions linear;
    linear.tolerance = 1.e-13;
    linear.verbosity = 0;
    const auto project = [&]
    {
        return driver->project(equation, {rho, dt, target, predictor, policy, Pressure::VentedCap{cap}},
            Pressure::AnchoredMaterialALE{{chi, theta, material, predictor}, ale}, {corrected, pressure, velocity},
            linear, 1.e-12);
    };
    linear.backend = S::LinearSolverBackend::Cg;
    EXPECT_THROW((void) project(), std::invalid_argument);
    linear.backend = S::LinearSolverBackend::Gmres;
    for (const auto preconditioner : {S::LinearPreconditioner::DIC, S::LinearPreconditioner::MueLuSymmetric})
    {
        linear.preconditioner = preconditioner;
        EXPECT_THROW((void) project(), std::invalid_argument);
    }
    linear.preconditioner = S::LinearPreconditioner::None;
    // A deliberately inexact inner solve must still fail the full face residual.
    linear.tolerance = 2.;
    EXPECT_THROW((void) project(), std::runtime_error);
    for (const auto face : corrected.owned_face_ids())
        EXPECT_EQ(corrected.owned_value(face), 7.);
    for (size_t c = 0; c < target.size(); ++c)
    {
        EXPECT_EQ(pressure.owned_value(static_cast<LO>(c)), 0.);
        EXPECT_EQ(velocity.owned_value(static_cast<LO>(c)), Vector{});
    }
    linear.tolerance = 1.e-13;
    const auto result = project();
    EXPECT_TRUE(result.linear.converged);
    EXPECT_NEAR(result.vented_volume_rate_defect, defect, 2.e-10 * defect);
    EXPECT_LE(result.maximum_linearized_continuity_residual, 1.e-12);
    for (size_t c = 0; c < target.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        EXPECT_NEAR(pressure.owned_value(cell), correction(cell), 2.e-10 * gradient.norm());
        EXPECT_LE((velocity.owned_value(cell) + gradient * (dt / density(cell))).norm(),
            2.e-10 * dt * gradient.norm() / density(cell));
    }
    for (const auto face : corrected.owned_face_ids())
    {
        const auto swept = ale.face_mesh_fluxes()[face];
        if (grid->is_geometry_exterior_face(face))
            EXPECT_EQ(corrected.owned_value(face), swept);
        else
            EXPECT_NEAR(corrected.owned_value(face), swept + relative(face),
                2.e-10 * dt * gradient.norm() * grid->face_area(face));
    }
    if (retained)
    {
        // Change the gradient operator on the same geometry. A fresh driver
        // supplies the reference for this different boundary treatment.
        const auto reset = [&]
        {
            pressure.put_value(0.);
            velocity.put_value(Vector{});
            corrected.put_value(7.);
        };
        reset();
        policy = Pressure::CellPressureGradient::HomogeneousNeumann;
        driver = &fresh;
        const auto reference = project();
        std::vector<double> expected;
        for (const auto face : corrected.owned_face_ids())
            expected.push_back(corrected.value(face));
        reset();
        driver = retained;
        const auto repeated = project();
        EXPECT_NEAR(repeated.vented_volume_rate_defect, reference.vented_volume_rate_defect, 2.e-10 * defect);
        for (const auto face : corrected.owned_face_ids())
            EXPECT_NEAR(corrected.value(face), expected[corrected.owned_row(face)], 2.e-10 * gradient.norm());

        // The last rank alone has a cold driver, even if it owns no cells.
        reset();
        Driver cold(grid);
        if (comm->getRank() == comm->getSize() - 1)
            driver = &cold;
        const auto mixed = project();
        EXPECT_NEAR(mixed.vented_volume_rate_defect, reference.vented_volume_rate_defect, 2.e-10 * defect);
        for (const auto face : corrected.owned_face_ids())
            EXPECT_NEAR(corrected.value(face), expected[corrected.owned_row(face)], 2.e-10 * gradient.norm());
        reset();
        policy = Pressure::CellPressureGradient::Interior;
        driver = retained;
        EXPECT_TRUE(project().linear.converged);
    }
    motion.rollback_trial();
}

TEST(LowMachPressureContractsTest, CompositeMovingCapUsesBothSkewGradientsAndTheNonsymmetricGaugeRow)
{
    const auto mesh = skew_composite(3);
    Driver retained(mesh);
    for (const double height : {1.125, 1.375})
        check_composite_cap(mesh, {1.25, -.75, .375}, .6875, 1., &retained, height);
}

TEST(LowMachPressureContractsTest, CompositePressureProductAndBorderIncludeEmptyOwners)
{
    const auto mesh = skew_composite(2, true);
    Driver retained(mesh);
    check_composite_cap(mesh, {1.25, 0., 0.}, .6875, 1., &retained);
}

TEST(LowMachPressureContractsTest, CompositeCapRecoversLinearPressureAcrossCoarseFineFaces)
{
    // The upper cap covers x in [0, 2]. Each half has area one,
    // although the refined side contributes twice as many faces.
    check_composite_cap(std::make_shared<Mesh>(S::test::coarse_fine_regions()), {1.25, -.75, .375}, 1., 2.);
}

TEST(LowMachPressureContractsTest, CompositeQuadraticPressureRefinesAgainstAnalyticFaceFlux)
{
    // Manufacture interior material flux from grad(x^2 + xy + 2y^2)
    // evaluated at the physical face. Wall rates remain exactly prescribed.
    const auto gradient = [](Vector point) { return Vector{2. * point.x + point.y, point.x + 4. * point.y, 0.}; };
    const auto errors = [&](unsigned n)
    {
        const auto grid = skew_composite(n);
        Pressure equation(grid);
        Driver driver(grid);
        constexpr double dt = .25, density = 2., fraction = .625;
        Pressure::ScalarField rho(grid, density, "density"), pressure(grid, 0., "mechanical_pressure");
        Pressure::VectorField velocity(grid, Vector{}, "velocity");
        Pressure::FaceField theta(grid, fraction, "material_fraction"), zero(grid, 0., "zero"),
            corrected(grid, 0., "corrected_carrier");
        const auto flux = [&](LO face)
        {
            return grid->is_geometry_exterior_face(face)
                       ? 0.
                       : -dt / density * gradient(grid->face_centroid(face)).dot(grid->face_area_vector(face));
        };
        std::vector<double> target(grid->num_owned_cells()), chi(target.size(), 0.);
        for (size_t c = 0; c < target.size(); ++c)
        {
            const auto cell = static_cast<LO>(c);
            for (const auto face : grid->faces(cell))
                target[c] += (grid->owner_cell(face) == cell ? fraction : -fraction) * flux(face);
        }
        S::LinearSolverOptions linear;
        linear.preconditioner = S::LinearPreconditioner::ILU0;
        linear.verbosity = 0;
        linear.tolerance = 1.e-13;
        const auto result = driver.project(equation, {rho, dt, target, zero, Pressure::CellPressureGradient::Interior},
            Pressure::Material{chi, theta, zero}, {corrected, pressure, velocity}, linear, 1.e-12);
        EXPECT_TRUE(result.linear.converged);
        EXPECT_LE(result.maximum_continuity_residual, 1.e-12 * std::max(1., result.continuity_scale));
        std::array<double, 4> local{}, global{};
        for (size_t c = 0; c < target.size(); ++c)
        {
            const auto cell = static_cast<LO>(c);
            const auto exact = gradient(grid->cell_centroid(cell)) * (-dt / density);
            const auto error = velocity.local_value(cell) - exact;
            local[0] += grid->cell_volume(cell) * error.dot(error);
            local[1] += grid->cell_volume(cell) * exact.dot(exact);
        }
        for (const auto face : corrected.owned_face_ids())
        {
            const double exact = flux(face), error = corrected.owned_value(face) - exact;
            local[2] += error * error;
            local[3] += exact * exact;
        }
        Teuchos::reduceAll(*grid->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 4, local.data(), global.data());
        return std::array{std::sqrt(global[0] / global[1]), std::sqrt(global[2] / global[3])};
    };
    const auto coarse = errors(4), fine = errors(8);
    EXPECT_LT(fine[0], coarse[0]);
    EXPECT_LT(fine[1], coarse[1]);
    RecordProperty("coarse_relative_velocity", std::to_string(coarse[0]));
    RecordProperty("fine_relative_velocity", std::to_string(fine[0]));
    RecordProperty("coarse_relative_flux", std::to_string(coarse[1]));
    RecordProperty("fine_relative_flux", std::to_string(fine[1]));
}

TEST(LowMachPressureContractsTest, KineticZeroDerivativeRequiresEOSAnchoringAndRetainsTheDirectPacket)
{
    Fixture f;
    f.configure(0., .125, .5);
    for (size_t c = 0; c < f.target.size(); ++c)
        f.target[c] = f.lower(static_cast<LO>(c)) ? .125 : -.125;
    const auto project = [&]
    {
        return f.project(Pressure::KineticMaterial{f.chi, f.theta, f.slip, f.predictor}, f.linear(), 1e-12,
            Pressure::CellPressureGradient::Interior);
    };
    const auto before = f.snapshot();
    EXPECT_THROW((void) project(), std::invalid_argument);
    f.unchanged(before);
    std::ranges::fill(f.chi, .5);
    const auto result = project();
    EXPECT_TRUE(result.linear.converged);
    EXPECT_EQ(result.maximum_continuity_residual, 0.);
    EXPECT_EQ(result.maximum_linearized_continuity_residual, 0.);
    for (const auto face : f.corrected.owned_face_ids())
        EXPECT_EQ(f.corrected.value(face), f.predictor.value(face));
}

TEST(LowMachPressureContractsTest, AnchoredMaterialRetainsCarrierDifferenceAfterCancellation)
{
    Fixture f;
    constexpr double residual = 0x1p-53;
    f.configure(1., -1., 1.);
    Pressure::FaceField reference(f.grid, 0., "anchored_reference_carrier");
    for (const auto face : reference.owned_face_ids())
        if (!f.grid->is_geometry_exterior_face(face))
            reference.set_owned_value(face, -residual * f.orientation(face));
    reference.sync_ghosts();
    for (size_t c = 0; c < f.target.size(); ++c)
        f.target[c] = f.lower(static_cast<LO>(c)) ? residual : -residual;

    // The predictor already gives J = 1*(1 + residual) - 1 = residual.
    // Rounding the carrier difference before applying the anchor would give zero.
    const auto result =
        f.project(Pressure::KineticMaterial{f.chi, f.theta, f.slip, reference}, f.linear(), residual / 4.);
    EXPECT_EQ(result.maximum_continuity_residual, 0.);
    for (const auto face : f.corrected.owned_face_ids())
        EXPECT_EQ(f.corrected.owned_value(face), f.predictor.owned_value(face));
}

TEST(LowMachPressureContractsTest, MovingAnchorProjectsRelativeMaterialAndKeepsAbsoluteWallRates)
{
    Fixture f;
    f.nonunit_oracle(f.project(f.linear()), .5);
    f.reset_outputs();
    S::PlanarALEMeshMotion<Pressure::Pack> motion(f.grid);
    motion.begin_trial(5., 1.);
    const auto ale = S::FVM::make_validated_planar_ale_control_volume_state(*f.grid, motion);
    Pressure equation(f.grid);
    auto& driver = f.driver;
    Pressure::FaceField reference(f.grid, 0., "moving_reference_carrier");
    const auto configure = [&](double derivative, double anchor, double pred, double target)
    {
        for (const auto face : f.theta.owned_face_ids())
        {
            const bool wall = f.grid->is_geometry_exterior_face(face);
            const double swept = ale.face_mesh_fluxes()[face];
            const double sign = wall ? 0. : f.orientation(face);
            f.theta.set_owned_value(face, derivative);
            f.slip.set_owned_value(face, sign * anchor);
            reference.set_owned_value(face, wall ? swept : sign * .25);
            f.predictor.set_owned_value(face, wall ? swept : sign * pred);
        }
        f.theta.sync_ghosts();
        f.slip.sync_ghosts();
        reference.sync_ghosts();
        f.predictor.sync_ghosts();
        for (size_t c = 0; c < f.target.size(); ++c)
            f.target[c] = f.lower(static_cast<LO>(c)) ? target : -target;
    };
    const auto project = [&]
    {
        return driver.project(equation, {f.rho, 1., f.target, f.predictor},
            Pressure::AnchoredMaterialALE{{f.chi, f.theta, f.slip, reference}, ale},
            {f.corrected, f.mechanical, f.velocity}, f.linear(), 1e-12);
    };
    // J(phi) = .125 + .75*(phi - .25). J=.875 gives phi=1.25.
    // Trial center distance is 2.5 m, giving mobility 1/(2*2.5) = .2.
    configure(.75, .125, .5, .875);
    const auto result = project();
    EXPECT_TRUE(result.linear.converged);
    EXPECT_LE(result.maximum_continuity_residual, 1e-12);
    for (const auto face : f.corrected.owned_face_ids())
        if (f.grid->is_geometry_exterior_face(face))
            EXPECT_EQ(f.corrected.value(face), ale.face_mesh_fluxes()[face]);
        else
            EXPECT_NEAR(f.corrected.value(face), 1.25 * f.orientation(face), 2e-12);

    f.reset_outputs();
    const auto interior =
        driver.project(equation, {f.rho, 1., f.target, f.predictor, Pressure::CellPressureGradient::Interior},
            Pressure::AnchoredMaterialALE{{f.chi, f.theta, f.slip, reference}, ale},
            {f.corrected, f.mechanical, f.velocity}, f.linear(), 1e-12);
    EXPECT_TRUE(interior.linear.converged);
    EXPECT_LE(interior.maximum_continuity_residual, 1e-12);
    for (const auto face : f.corrected.owned_face_ids())
        if (f.grid->is_geometry_exterior_face(face))
            EXPECT_EQ(f.corrected.value(face), ale.face_mesh_fluxes()[face]);
        else
            EXPECT_NEAR(f.corrected.value(face), 1.25 * f.orientation(face), 2e-12);
    for (size_t c = 0; c < f.target.size(); ++c)
        EXPECT_LT((f.velocity.owned_value(static_cast<LO>(c)) - Vector{0., 0., .75}).norm(), 2e-12);

    constexpr double tiny_anchor = 0x1p-104;
    configure(0., tiny_anchor, .25, tiny_anchor);
    f.reset_outputs();
    const auto before = f.snapshot();
    EXPECT_THROW((void) project(), std::exception);
    f.unchanged(before);
    std::ranges::fill(f.chi, .5);
    const auto immobile = project();
    EXPECT_EQ(immobile.maximum_continuity_residual, 0.);
    for (const auto face : f.corrected.owned_face_ids())
        EXPECT_EQ(f.corrected.value(face), f.predictor.value(face));
    motion.rollback_trial();

    Pressure restored(f.grid);
    std::ranges::fill(f.chi, 0.);
    f.configure(.5, .2, .1);
    f.reset_outputs();
    f.nonunit_oracle(
        driver.project(restored, {f.rho, 1., f.target, f.predictor}, Pressure::Material{f.chi, f.theta, f.slip},
            {f.corrected, f.mechanical, f.velocity}, f.linear(), 1e-11),
        .5);
}

TEST(LowMachPressureContractsTest, VentedCapKeepsAmbientGaugeAndReturnsIncompatibleVolume)
{
    Fixture f;
    S::PlanarALEMeshMotion<Pressure::Pack> motion(f.grid);
    motion.begin_trial(5., 1.);
    const auto ale = S::FVM::make_validated_planar_ale_control_volume_state(*f.grid, motion);
    Pressure equation(f.grid);
    Driver driver(f.grid);
    Pressure::FaceField reference(f.grid, 0., "vented_reference_carrier");
    std::vector<unsigned char> cap(f.grid->num_owned_faces());
    for (const auto face : f.theta.owned_face_ids())
    {
        const bool wall = f.grid->is_geometry_exterior_face(face);
        cap[face] = wall && f.grid->face_centroid(face).z == 5.;
        const double sweep = ale.face_mesh_fluxes()[face];
        const double sign = wall ? 0. : f.orientation(face);
        f.theta.set_owned_value(face, .75);
        f.slip.set_owned_value(face, cap[face] ? .125 : sign * .125);
        reference.set_owned_value(face, wall ? sweep : sign * .25);
        f.predictor.set_owned_value(face, wall ? sweep : sign * .5);
    }
    f.theta.sync_ghosts();
    f.slip.sync_ghosts();
    reference.sync_ghosts();
    f.predictor.sync_ghosts();
    const Pressure::Input vented_input{
        f.rho, 1., f.target, f.predictor, Pressure::CellPressureGradient::HomogeneousNeumann, Pressure::VentedCap{cap}};
    auto controls = f.linear();
    const auto project = [&]
    {
        return driver.project(equation, vented_input,
            Pressure::AnchoredMaterialALE{{f.chi, f.theta, f.slip, reference}, ale},
            {f.corrected, f.mechanical, f.velocity}, controls, 1e-12);
    };
    constexpr double escape_rate = .125, volume_defect = .4;
    // The cap correction is zero, and the lower-cell correction of 2 Pa
    // raises 0.5 m3/s carrier flow to 0.9 through a mobility of 1/(2*2.5).
    constexpr double material_rate = .125 + .75 * (.9 - .25);
    for (const double susceptibility : {0., 1e-28, .05})
    {
        SCOPED_TRACE(susceptibility);
        f.reset_outputs();
        std::ranges::fill(f.chi, susceptibility);
        for (size_t c = 0; c < f.target.size(); ++c)
        {
            const bool lower = f.lower(static_cast<LO>(c));
            f.target[c] =
                (lower ? material_rate + 2. * susceptibility : escape_rate - material_rate) + .5 * volume_defect;
        }
        const auto comm = f.grid->owned_cell_map()->getComm();
        if (comm->getSize() > 1)
        {
            // Exercise both the single-column solve and the reactive cap.
            for (const bool change_width : {true, false})
            {
                SCOPED_TRACE(change_width);
                if (comm->getRank() == f.bad_rank)
                {
                    if (change_width)
                        controls.max_batch_width = 1;
                    else
                        controls.multi_rhs_policy = S::MultiRhsExecutionPolicy::ColumnSerial;
                }
                const auto saved = f.snapshot();
                EXPECT_THROW((void) project(), std::invalid_argument);
                f.unchanged(saved);
                controls = f.linear();
            }
        }
        const auto projected = project();
        // For this one-cell cap the pressure datum directly fixes the upper row.
        if (susceptibility > 0.)
            EXPECT_EQ(projected.linear.column_statistics.size(), 2u);
        EXPECT_TRUE(projected.linear.converged);
        EXPECT_DOUBLE_EQ(projected.thermodynamic_pressure_increment, 0.);
        EXPECT_NEAR(projected.global_compatibility_residual, volume_defect + 2. * susceptibility, 2e-12);
        EXPECT_NEAR(projected.vented_volume_rate_defect, volume_defect, 2e-12);
        EXPECT_NEAR(projected.maximum_continuity_residual, .5 * volume_defect + 2. * susceptibility, 2e-12);
        EXPECT_NEAR(projected.maximum_compatible_continuity_residual, 2. * susceptibility, 2e-12);
        EXPECT_LE(projected.maximum_linearized_continuity_residual, 1e-12);
        for (const auto face : f.corrected.owned_face_ids())
            if (f.grid->is_geometry_exterior_face(face))
                EXPECT_DOUBLE_EQ(f.corrected.value(face), ale.face_mesh_fluxes()[face]);
            else
                EXPECT_NEAR(f.corrected.value(face), .9 * f.orientation(face), 2e-12);
        for (size_t c = 0; c < f.target.size(); ++c)
        {
            const auto cell = static_cast<LO>(c);
            EXPECT_NEAR(f.mechanical.value(cell), f.lower(cell) ? 2. : 0., 2e-12);
        }
    }

    const auto before = f.snapshot();
    EXPECT_THROW((void) driver.project(equation, {f.rho, 1., f.target, f.predictor},
                     Pressure::AnchoredMaterialALE{{f.chi, f.theta, f.slip, reference}, ale},
                     {f.corrected, f.mechanical, f.velocity}, f.linear(), 1e-12),
        std::exception);
    f.unchanged(before);
    EXPECT_THROW((void) driver.project(equation, vented_input, Pressure::MaterialALE{{f.chi, f.theta, f.slip}, ale},
                     {f.corrected, f.mechanical, f.velocity}, f.linear(), 1e-12),
        std::exception);
    f.unchanged(before);
    for (const auto face : f.slip.owned_face_ids())
        if (cap[face])
            f.slip.set_owned_value(face, -escape_rate);
    f.slip.sync_ghosts();
    EXPECT_THROW((void) project(), std::exception);
    f.unchanged(before);
    motion.rollback_trial();
}

TEST(LowMachPressureContractsTest, VentedCapConstrainsTheAreaWeightedDatumAcrossOwners)
{
    constexpr double dt = .125, density = 2., fraction = .8, defect = .05;
    auto grid = std::make_shared<Mesh>(std::make_shared<S::Meshes::OrthogonalCartesian3D>(
        S::Vec3D<S::ArrReal>{S::ArrReal{0., 1., 3.}, S::ArrReal{0., 1.}, S::ArrReal{0., 2., 4.}}));
    S::PlanarALEMeshMotion<Pressure::Pack> motion(grid);
    motion.begin_trial(5., dt);
    const auto ale = S::FVM::make_validated_planar_ale_control_volume_state(*grid, motion);
    Pressure equation(grid);
    Driver driver(grid);
    Pressure::ScalarField rho(grid, density, "density"), pressure(grid, 0., "mechanical_pressure");
    Pressure::VectorField velocity(grid, Vector{}, "velocity");
    Pressure::FaceField theta(grid, fraction, "material_fraction"), material(grid, 0., "relative_anchor"),
        predictor(grid, 0., "predictor_carrier"), corrected(grid, 0., "corrected_carrier");
    const auto is_cap = [&](LO face)
    { return grid->is_geometry_exterior_face(face) && grid->face_centroid(face).z == 5.; };
    const auto correction = [&](LO cell)
    {
        const auto center = grid->cell_centroid(cell);
        if (center.z < 2.5)
            return center.x < 1. ? .75 : -.5;
        // Two distinct cap cells with face areas 1 and 2 m2, respectively.
        return center.x < 1. ? 2. : -1.;
    };
    const auto corrected_carrier = [&](LO face)
    {
        if (grid->is_geometry_exterior_face(face))
            return ale.face_mesh_fluxes()[face];
        const LO owner = grid->owner_cell(face), neighbor = grid->neighbor_cell(face);
        const auto distance = (grid->cell_centroid(owner) - grid->cell_centroid(neighbor)).norm();
        return (dt / density) * grid->face_area(face) * (correction(owner) - correction(neighbor)) / distance;
    };
    std::vector<unsigned char> cap(grid->num_owned_faces());
    for (const auto face : predictor.owned_face_ids())
    {
        cap[face] = is_cap(face);
        if (cap[face])
            material.set_owned_value(face, .025 * grid->face_area(face));
        if (grid->is_geometry_exterior_face(face))
            predictor.set_owned_value(face, ale.face_mesh_fluxes()[face]);
    }
    material.sync_ghosts();
    predictor.sync_ghosts();
    std::vector<double> target(grid->num_owned_cells()), chi(target.size());
    for (size_t c = 0; c < target.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        chi[c] = .0625 * grid->cell_volume(cell);
        target[c] = chi[c] * correction(cell) / dt + defect * grid->cell_volume(cell) / 15.;
        for (const LO face : grid->faces(cell))
        {
            const double outward = grid->owner_cell(face) == cell ? 1. : -1.;
            if (is_cap(face))
                target[c] += outward * .025 * grid->face_area(face);
            else if (!grid->is_geometry_exterior_face(face))
                target[c] += outward * fraction * corrected_carrier(face);
        }
    }
    S::LinearSolverOptions linear;
    linear.tolerance = 1e-13;
    linear.verbosity = 0;
    const auto result = driver.project(equation,
        {rho, dt, target, predictor, Pressure::CellPressureGradient::HomogeneousNeumann, Pressure::VentedCap{cap}},
        Pressure::AnchoredMaterialALE{{chi, theta, material, predictor}, ale}, {corrected, pressure, velocity}, linear,
        1e-12);
    // With two cap cells the area constraint still needs the gauge response.
    EXPECT_EQ(result.linear.column_statistics.size(), 3u);
    EXPECT_TRUE(result.linear.converged);
    EXPECT_DOUBLE_EQ(result.thermodynamic_pressure_increment, 0.);
    EXPECT_NEAR(result.vented_volume_rate_defect, defect, 2e-12);
    EXPECT_LE(result.maximum_linearized_continuity_residual, 2e-12);
    for (size_t c = 0; c < target.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        EXPECT_NEAR(pressure.owned_value(cell), correction(cell), 2e-12);
    }
    for (const auto face : corrected.owned_face_ids())
        EXPECT_NEAR(corrected.owned_value(face), corrected_carrier(face), 2e-12);
    motion.rollback_trial();
}

TEST(LowMachPressureContractsTest, VentedDriverReplacesColumnsAcrossCapWidthsAndGauges)
{
    auto grid = std::make_shared<Mesh>(std::make_shared<S::Meshes::OrthogonalCartesian3D>(
        S::Vec3D<S::ArrReal>{S::ArrReal{0., 1., 3.}, S::ArrReal{0., 1.}, S::ArrReal{0., 1., 2.}}));
    S::PlanarALEMeshMotion<Pressure::Pack> motion(grid);
    motion.begin_trial(2., 1.);
    const auto ale = S::FVM::make_validated_planar_ale_control_volume_state(*grid, motion);
    Pressure equation(grid);
    Driver driver(grid);
    Pressure::ScalarField rho(grid, 2., "density"), pressure(grid, 0., "mechanical_pressure");
    Pressure::VectorField velocity(grid, Vector{}, "velocity");
    Pressure::FaceField theta(grid, 1., "material_fraction"), material(grid, 0., "relative_anchor"),
        predictor(grid, 0., "predictor_carrier"), corrected(grid, 0., "corrected_carrier");
    std::vector<unsigned char> cap(grid->num_owned_faces());
    std::vector<double> target(grid->num_owned_cells()), chi(target.size(), .125);
    // A 3 Pa drop across 1.5 m drives 1 m^3/s in each layer. The
    // area-weighted mean of (2, -1) is zero on the two-face cap.
    // Switch to either face alone, reversing flow at unchanged width.
    for (const int side : {0, -1, 1, 0})
    {
        SCOPED_TRACE(side);
        const double scale = side == 1 ? -2. : 1.;
        const double datum = side == 0 ? 0. : side < 0 ? 2. : -1.;
        const auto left = [&](size_t c) { return grid->cell_centroid(static_cast<LO>(c)).x < 1.; };
        const auto increment = [&](size_t c) { return scale * ((left(c) ? 2. : -1.) - datum); };
        for (const auto face : predictor.owned_face_ids())
        {
            const auto center = grid->face_centroid(face);
            cap[face] = grid->is_geometry_exterior_face(face) && center.z == 2. &&
                        (side == 0 || ((center.x < 1.) == (side < 0)));
        }
        for (size_t c = 0; c < target.size(); ++c)
            target[c] = (left(c) ? scale : -scale) + chi[c] * increment(c);
        pressure.put_value(0.);
        velocity.put_value(Vector{});
        S::LinearSolverOptions linear;
        linear.tolerance = 1e-13;
        linear.verbosity = 0;
        if (side == 1)
            linear.max_batch_width = 1;
        const auto projected = driver.project(equation,
            {rho, 1., target, predictor, Pressure::CellPressureGradient::HomogeneousNeumann, Pressure::VentedCap{cap}},
            Pressure::AnchoredMaterialALE{{chi, theta, material, predictor}, ale}, {corrected, pressure, velocity},
            linear, 1e-12);
        EXPECT_EQ(projected.linear.column_statistics.size(), side == 0 ? 3u : 2u);
        EXPECT_TRUE(projected.linear.converged);
        EXPECT_NEAR(projected.vented_volume_rate_defect, 0., 2.e-12);
        EXPECT_LE(projected.maximum_linearized_continuity_residual, 2.e-12);
        for (size_t c = 0; c < target.size(); ++c)
            EXPECT_NEAR(pressure.owned_value(static_cast<LO>(c)), increment(c), 2.e-12);
    }
    motion.rollback_trial();
}

TEST(LowMachPressureContractsTest, MovingAbsoluteMaterialUsesInteriorGradientAndSweptWallTarget)
{
    Fixture f;
    S::PlanarALEMeshMotion<Pressure::Pack> motion(f.grid);
    motion.begin_trial(5., 1.);
    const auto ale = S::FVM::make_validated_planar_ale_control_volume_state(*f.grid, motion);
    Pressure equation(f.grid);
    Driver driver(f.grid);
    constexpr double theta = .75;
    const auto expected_flux = [&](LO face)
    { return f.grid->is_geometry_exterior_face(face) ? ale.face_mesh_fluxes()[face] : 1.25 * f.orientation(face); };
    for (const auto face : f.theta.owned_face_ids())
    {
        f.theta.set_owned_value(face, theta);
        f.slip.set_owned_value(face, 0.);
        f.predictor.set_owned_value(
            face, f.grid->is_geometry_exterior_face(face) ? ale.face_mesh_fluxes()[face] : .5 * f.orientation(face));
    }
    f.theta.sync_ghosts();
    f.slip.sync_ghosts();
    f.predictor.sync_ghosts();
    for (size_t c = 0; c < f.target.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        f.target[c] = 0.;
        for (const auto face : f.grid->faces(cell))
            f.target[c] += (f.grid->owner_cell(face) == cell ? theta : -theta) * expected_flux(face);
    }
    const auto result =
        driver.project(equation, {f.rho, 1., f.target, f.predictor, Pressure::CellPressureGradient::Interior},
            Pressure::MaterialALE{{f.chi, f.theta, f.slip}, ale}, {f.corrected, f.mechanical, f.velocity}, f.linear(),
            1e-12);
    EXPECT_TRUE(result.linear.converged);
    EXPECT_LE(result.maximum_continuity_residual, 1e-12);
    for (const auto face : f.corrected.owned_face_ids())
        if (f.grid->is_geometry_exterior_face(face))
            EXPECT_EQ(f.corrected.owned_value(face), expected_flux(face));
        else
            EXPECT_NEAR(f.corrected.owned_value(face), expected_flux(face), 2e-12);
    // Correction flux 0.75 at density 2 and unit area gives gradient -1.5 Pa/m.
    // Both cells use the full difference across their interior edge.
    for (size_t c = 0; c < f.target.size(); ++c)
        EXPECT_LT((f.velocity.owned_value(static_cast<LO>(c)) - Vector{0., 0., .75}).norm(), 2e-12);
    motion.rollback_trial();
}

TEST(LowMachPressureContractsTest, ZeroThetaWithPositiveSusceptibilityKeepsBareCarrierAndPressureResponse)
{
    Fixture fixture;
    fixture.configure(0., 0., .1);
    for (std::size_t c = 0; c < fixture.chi.size(); ++c)
        fixture.chi[c] = fixture.lower(static_cast<LO>(c)) ? .5 : .25;
    fixture.zero_theta_oracle(fixture.project(fixture.linear()));
}

TEST(LowMachPressureContractsTest, ZeroThetaAndAnyUnanchoredCellRejectAtomicallyAndValidStateReplays)
{
    Fixture fixture;
    fixture.configure(0., 0., .1);
    for (int pattern = 0; pattern < 3; ++pattern)
        for (const bool incompatible_components : {false, true})
        {
            SCOPED_TRACE(pattern);
            SCOPED_TRACE(incompatible_components);
            for (std::size_t c = 0; c < fixture.chi.size(); ++c)
            {
                const bool lower = fixture.lower(static_cast<LO>(c));
                fixture.chi[c] = pattern == 0 || (pattern == 1 ? lower : !lower) ? 0. : .5;
                // Global compatibility can be zero while both disconnected components are incompatible.
                fixture.target[c] = incompatible_components ? (lower ? 1. : -1.) : 0.;
            }
            fixture.reset_outputs(true);
            const auto saved = fixture.snapshot();
            EXPECT_THROW((void) fixture.project(fixture.linear()), std::exception);
            fixture.unchanged(saved);
        }
    fixture.configure(0., 0., .1);
    for (std::size_t c = 0; c < fixture.chi.size(); ++c)
        fixture.chi[c] = fixture.lower(static_cast<LO>(c)) ? .5 : .25;
    fixture.reset_outputs();
    fixture.zero_theta_oracle(fixture.project(fixture.linear()));
}

TEST(LowMachPressureContractsTest, SmallRightHandSideUsesOnlyABoundedPhysicalResidualAllowance)
{
    Fixture fixture;
    fixture.configure(.5, 0., 0.);
    for (auto& value : fixture.target)
        value *= 1e-18;
    const auto controls = fixture.linear();
    const auto result = fixture.project(controls);
    EXPECT_TRUE(result.linear.converged);
    EXPECT_GT(result.linear_rhs_norm_floor, result.linear.rhs_norm);
    EXPECT_NEAR(controls.tolerance * result.linear_rhs_norm_floor, 1e-11 / 8, 1e-26);
    EXPECT_LE(result.maximum_linearized_continuity_residual, 1e-11);
    EXPECT_LE(result.maximum_continuity_residual, 1e-11);
}

TEST(LowMachPressureContractsTest, LooseInnerSolveCannotBypassPhysicalContinuityOrPublishFields)
{
    Fixture fixture;
    fixture.reset_outputs(true);
    const auto saved = fixture.snapshot();
    auto controls = fixture.linear();
    // A valid tolerance above the initial relative residual permits an
    // inaccurate linear answer; the independent physical gate must reject it.
    controls.tolerance = 2.;
    EXPECT_THROW((void) fixture.project(controls), std::exception);
    fixture.unchanged(saved);
    fixture.reset_outputs();
    fixture.nonunit_oracle(fixture.project(fixture.linear()), .5);
}

TEST(LowMachPressureContractsTest, OneRankMalformedLinearPoliciesPreserveAllFieldsAndAllowValidReplay)
{
    Fixture fixture;
    const auto comm = fixture.grid->owned_cell_map()->getComm();
    for (int choice = 0; choice < 4; ++choice)
    {
        SCOPED_TRACE(choice);
        auto selected = fixture.linear();
        if (comm->getRank() == fixture.bad_rank)
        {
            if (choice == 0)
                selected.max_iterations = 0;
            if (choice == 1)
                selected.tolerance = std::numeric_limits<double>::quiet_NaN();
            if (choice == 2)
                selected.backend = static_cast<S::LinearSolverBackend>(-1);
            if (choice == 3)
                selected.preconditioner = static_cast<S::LinearPreconditioner>(-1);
        }
        fixture.reset_outputs(true);
        const auto saved = fixture.snapshot();
        EXPECT_THROW((void) fixture.project(selected), std::exception);
        fixture.unchanged(saved);
        fixture.reset_outputs();
        fixture.nonunit_oracle(fixture.project(fixture.linear()), .5);
    }
}

TEST(LowMachPressureContractsTest, DivergentLinearControlsRejectIncludingAnEmptyOwnerAndReplay)
{
    Fixture fixture;
    const auto comm = fixture.grid->owned_cell_map()->getComm();
    if (comm->getSize() == 1)
        GTEST_SKIP() << "Rank-divergent controls require MPI; malformed controls execute in serial.";
    for (int choice = 0; choice < 7; ++choice)
    {
        SCOPED_TRACE(choice);
        auto selected = fixture.linear();
        if (comm->getRank() == fixture.bad_rank)
        {
            if (choice == 0)
                ++selected.max_iterations;
            if (choice == 1)
                selected.tolerance *= 10.;
            if (choice == 2)
                selected.backend = S::LinearSolverBackend::BiCGStab;
            if (choice == 3)
                selected.preconditioner = S::LinearPreconditioner::Jacobi;
            if (choice == 4)
            {
                selected.verbosity = Belos::Warnings; // Errors is zero, identical to the fixture baseline.
                EXPECT_NE(selected.verbosity, fixture.linear().verbosity);
            }
            if (choice == 5)
                selected.reuse_preconditioner = true;
            if (choice == 6)
                selected.absolute_tolerance = 1e-10;
        }
        fixture.reset_outputs(true);
        const auto saved = fixture.snapshot();
        EXPECT_THROW((void) fixture.project(selected), std::exception);
        fixture.unchanged(saved);
        fixture.reset_outputs();
        fixture.nonunit_oracle(fixture.project(fixture.linear()), .5);
    }
    // The driver packs these controls with the linear policy. The
    // standalone equation must also reject each mismatch independently.
    const bool last = comm->getRank() == fixture.bad_rank;
    for (int choice = 0; choice < 5; ++choice)
    {
        SCOPED_TRACE(choice);
        Pressure::Input input{fixture.rho, 1., fixture.target, fixture.predictor};
        double tolerance = 1.e-11;
        if (last && choice == 0)
            input.time_step = std::nextafter(input.time_step, 2.);
        if (last && choice == 1)
            tolerance = std::nextafter(tolerance, 1.);
        if (last && choice == 2)
            input.cell_gradient = Pressure::CellPressureGradient::Interior;
        if (last && choice == 3)
            input.vented_cap.emplace();
        const Pressure::Mode mode = last && choice == 4
                                        ? Pressure::Mode{Pressure::Closed{}}
                                        : Pressure::Mode{Pressure::Material{fixture.chi, fixture.theta, fixture.slip}};
        fixture.reset_outputs(true);
        const auto saved = fixture.snapshot();
        EXPECT_THROW((void) fixture.equation.close(input, mode, tolerance), std::invalid_argument);
        EXPECT_THROW((void) fixture.driver.project(fixture.equation, input, mode,
                         {fixture.corrected, fixture.mechanical, fixture.velocity}, fixture.linear(), tolerance),
            std::invalid_argument);
        fixture.unchanged(saved);
    }
    fixture.reset_outputs();
    fixture.nonunit_oracle(fixture.project(fixture.linear()), .5);
}
} // namespace
