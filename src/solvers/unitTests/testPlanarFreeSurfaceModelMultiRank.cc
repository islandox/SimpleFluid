/**
 * @file testPlanarFreeSurfaceModelMultiRank.cc
 * @brief Distributed invariance tests for the planar free-surface core.
 */

#include <gtest/gtest.h>

#include "geometry/unitTests/test_mesh_helpers.hh"
#include "solvers/LiquidMassInventory.hh"
#include "solvers/PlanarFreeSurfaceModel.hh"
#include "utils/testing_environment.hh"

#include <Teuchos_CommHelpers.hpp>

#include <cmath>
#include <memory>
#include <limits>

namespace
{

using Pack = SimpleFluid::TpetraTypes<>;
using Mesh = SimpleFluid::MeshHandle<Pack>;

using utils_test::KokkosEnvironment;

testing::Environment* const kokkos_environment = testing::AddGlobalTestEnvironment(new KokkosEnvironment);

double global_sum(const Teuchos::Comm<int>& communicator, double local)
{
    double global = 0.0;
    Teuchos::reduceAll(communicator, Teuchos::REDUCE_SUM, 1, &local, &global);
    return global;
}

void expect_replicated(const Teuchos::Comm<int>& communicator, double value)
{
    double minimum = 0.0;
    double maximum = 0.0;
    Teuchos::reduceAll(communicator, Teuchos::REDUCE_MIN, 1, &value, &minimum);
    Teuchos::reduceAll(communicator, Teuchos::REDUCE_MAX, 1, &value, &maximum);
    EXPECT_DOUBLE_EQ(minimum, maximum);
}

} // namespace

TEST(LiquidMassInventoryMultiRankTest, NonuniformDensityIsPartitionIndependent)
{
    auto mesh = SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_box_database(4, 1, 1));
    const auto communicator = mesh->owned_cell_map()->getComm();
    ASSERT_EQ(communicator->getSize(), 2);

    auto initial_density = [&mesh](Pack::local_ordinal_type cell)
    { return 950.0 + 100.0 * mesh->cell_centroid(cell).x; };
    auto updated_density = [&mesh](Pack::local_ordinal_type cell)
    { return 775.0 + 50.0 * mesh->cell_centroid(cell).x; };

    SimpleFluid::LiquidMassInventory<Pack> inventory(mesh);
    inventory.initialize(4.0, initial_density);
    inventory.updatePureLiquidDensity(updated_density);

    double local_expected_volume = 0.0;
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(owned);
        local_expected_volume += initial_density(cell) / updated_density(cell) * mesh->cell_volume(cell);
    }
    const auto expected_volume = global_sum(*communicator, local_expected_volume);
    EXPECT_NEAR(inventory.liquidVolume(), expected_volume, 1.0e-13);
    expect_replicated(*communicator, inventory.totalMass());
    expect_replicated(*communicator, inventory.liquidVolume());
    expect_replicated(*communicator, inventory.diagnostics().mass_balance_residual);
}

TEST(LiquidMassInventoryMultiRankTest, CollectivelyValidatesInitializationAndPreviewCommit)
{
    auto mesh = SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_box_database(4, 1, 1));
    const auto communicator = mesh->owned_cell_map()->getComm();
    ASSERT_EQ(communicator->getSize(), 2);

    {
        SimpleFluid::LiquidMassInventory<Pack> divergent(mesh);
        const auto initial_volume = communicator->getRank() == 0 ? 4.0 : 3.0;
        EXPECT_THROW(divergent.initialize(initial_volume, [](Pack::local_ordinal_type) { return 1000.0; }),
            std::invalid_argument);
    }

    SimpleFluid::LiquidMassInventory<Pack> inventory(mesh);
    inventory.initialize(4.0, [](Pack::local_ordinal_type) { return 1000.0; });
    const auto preview = inventory.previewPhaseChange(100.0, 25.0);
    EXPECT_DOUBLE_EQ(inventory.totalMass(), 4000.0);
    EXPECT_DOUBLE_EQ(preview.diagnostics().total_mass, 3925.0);
    inventory.commitPhaseChange(preview);
    expect_replicated(*communicator, inventory.totalMass());
    EXPECT_DOUBLE_EQ(inventory.totalMass(), 3925.0);
    EXPECT_THROW(inventory.commitPhaseChange(preview), std::logic_error);
}

TEST(LiquidMassInventoryMultiRankTest, CellwiseTransportAndPhaseSourcesArePartitionIndependent)
{
    using NativeMesh = SimpleFluid::MeshHandle<Pack>;
    using Inventory = SimpleFluid::LiquidMassInventory<Pack, NativeMesh>;
    auto cartesian = std::make_shared<SimpleFluid::Meshes::OrthogonalCartesian3D>(
        SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{{0.0, 1.0, 2.0, 3.0, 4.0}, {0.0, 1.0}, {0.0, 1.0}}});
    auto mesh = std::make_shared<NativeMesh>(std::move(cartesian));
    const auto communicator = mesh->owned_cell_map()->getComm();
    ASSERT_EQ(communicator->getSize(), 2);

    SimpleFluid::LiquidMassInventoryOptions options;
    options.mode = SimpleFluid::LiquidVolumeMode::CellMassInventory;
    Inventory inventory(mesh, options);
    inventory.initialize(
        4.0, [&mesh](Pack::local_ordinal_type cell) { return 100.0 + 25.0 * mesh->cell_centroid(cell).x; });
    inventory.updatePureLiquidDensity([](Pack::local_ordinal_type) { return 100.0; });
    const auto mass_before = inventory.totalMass();

    Inventory::face_flux_field_type flux(mesh, 0.0, "liquidMassFlux");
    int local_partition_fluxes = 0;
    for (size_t face = 0; face < mesh->num_faces(); ++face)
    {
        const auto face_lid = static_cast<Pack::local_ordinal_type>(face);
        if (!mesh->is_interior_face(face_lid) || !flux.is_owned_face(face_lid))
        {
            continue;
        }
        const auto owner = mesh->owner_cell(face_lid);
        const auto neighbor = mesh->neighbor_cell(face_lid);
        if (!mesh->is_owned_cell(owner) || !mesh->is_owned_cell(neighbor))
        {
            flux.set_value(face_lid, 0.05);
            ++local_partition_fluxes;
        }
    }
    flux.sync_ghosts();
    const auto partition_fluxes = global_sum(*communicator, static_cast<double>(local_partition_fluxes));
    ASSERT_GT(partition_fluxes, 0.0);

    const auto transport_preview = inventory.previewCellwiseAdvance(0.1, flux);
    ASSERT_TRUE(transport_preview.transportStatistics().has_value());
    EXPECT_TRUE(transport_preview.transportStatistics()->converged);
    expect_replicated(*communicator, transport_preview.diagnostics().total_mass);
    EXPECT_NEAR(transport_preview.diagnostics().total_mass, mass_before, mass_before * 1.0e-9);
    EXPECT_NEAR(transport_preview.diagnostics().step_mass_balance_residual, 0.0, mass_before * 1.0e-9);
    inventory.commitPhaseChange(transport_preview);

    Inventory::field_type evaporation(mesh, 0.0, "evaporationMassRate");
    Inventory::field_type condensation(mesh, 0.0, "condensationMassRate");
    double local_evaporation = 0.0;
    double local_condensation = 0.0;
    constexpr double time_step = 0.2;
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(owned);
        const auto x = mesh->cell_centroid(cell).x;
        const auto evaporation_rate = x < 2.0 ? 1.0 : 0.0;
        const auto condensation_rate = x >= 2.0 ? 0.25 : 0.0;
        evaporation.set_owned_value(cell, evaporation_rate);
        condensation.set_owned_value(cell, condensation_rate);
        local_evaporation += evaporation_rate * mesh->cell_volume(cell) * time_step;
        local_condensation += condensation_rate * mesh->cell_volume(cell) * time_step;
    }
    evaporation.sync_ghosts();
    condensation.sync_ghosts();
    flux.put_scalar(0.0);
    flux.sync_ghosts();
    const auto expected_evaporation = global_sum(*communicator, local_evaporation);
    const auto expected_condensation = global_sum(*communicator, local_condensation);
    const auto phase_preview = inventory.previewCellwiseAdvance(time_step, flux, &evaporation, &condensation);
    EXPECT_NEAR(phase_preview.diagnostics().cumulative_evaporated_mass, expected_evaporation, 1.0e-11);
    EXPECT_NEAR(phase_preview.diagnostics().cumulative_condensed_mass, expected_condensation, 1.0e-11);
    EXPECT_NEAR(phase_preview.diagnostics().total_mass, mass_before - expected_evaporation + expected_condensation,
        mass_before * 1.0e-9);
    expect_replicated(*communicator, phase_preview.diagnostics().liquid_volume);
    inventory.commitPhaseChange(phase_preview);
}

TEST(LiquidMassInventoryMultiRankTest, CellwiseBiCGStabGaussSeidelConservesMass)
{
    using NativeMesh = SimpleFluid::MeshHandle<Pack>;
    using Inventory = SimpleFluid::LiquidMassInventory<Pack, NativeMesh>;
    auto cartesian = std::make_shared<SimpleFluid::Meshes::OrthogonalCartesian3D>(
        SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{{0.0, 1.0, 2.0, 3.0, 4.0}, {0.0, 1.0}, {0.0, 1.0}}});
    auto mesh = std::make_shared<NativeMesh>(std::move(cartesian));
    const auto communicator = mesh->owned_cell_map()->getComm();
    ASSERT_EQ(communicator->getSize(), 2);
    SimpleFluid::LiquidMassInventoryOptions options;
    options.mode = SimpleFluid::LiquidVolumeMode::CellMassInventory;
    Inventory::face_flux_field_type flux(mesh, 0.0, "liquidMassFlux");
    int local_partition_fluxes = 0;
    for (const auto face : flux.owned_face_ids())
    {
        if (mesh->is_interior_face(face))
        {
            flux.set_value(face, 0.05);
            local_partition_fluxes += !mesh->is_owned_cell(mesh->owner_cell(face)) ||
                                      !mesh->is_owned_cell(mesh->neighbor_cell(face));
        }
    }
    flux.sync_ghosts();
    ASSERT_GT(global_sum(*communicator, local_partition_fluxes), 0.0);
    for (const auto preconditioner : {SimpleFluid::LinearPreconditioner::GaussSeidel,
             SimpleFluid::LinearPreconditioner::SymmetricGaussSeidel})
    {
        Inventory inventory(mesh, options);
        inventory.initialize(
            4.0, [&mesh](Pack::local_ordinal_type cell) { return 100.0 + 25.0 * mesh->cell_centroid(cell).x; });
        const auto mass_before = inventory.totalMass();
        SimpleFluid::LinearSolverOptions linear;
        linear.backend = SimpleFluid::LinearSolverBackend::BiCGStab;
        linear.preconditioner = preconditioner;
        auto invalid = linear;
        invalid.preconditioner = SimpleFluid::LinearPreconditioner::DIC;
        EXPECT_THROW(static_cast<void>(inventory.previewCellwiseAdvance(0.1, flux, nullptr, nullptr, invalid)),
            std::invalid_argument);
        invalid.preconditioner = static_cast<SimpleFluid::LinearPreconditioner>(100);
        EXPECT_THROW(static_cast<void>(inventory.previewCellwiseAdvance(0.1, flux, nullptr, nullptr, invalid)),
            std::invalid_argument);
        invalid = linear;
        if (communicator->getRank() == 0)
            invalid.preconditioner = SimpleFluid::LinearPreconditioner::DIC;
        EXPECT_THROW(static_cast<void>(inventory.previewCellwiseAdvance(0.1, flux, nullptr, nullptr, invalid)),
            std::invalid_argument);
        EXPECT_DOUBLE_EQ(inventory.totalMass(), mass_before);

        const auto preview = inventory.previewCellwiseAdvance(0.1, flux, nullptr, nullptr, linear);
        ASSERT_TRUE(preview.transportStatistics().has_value());
        EXPECT_TRUE(preview.transportStatistics()->converged);
        EXPECT_GT(preview.transportStatistics()->iterations, 0);
        EXPECT_LE(preview.transportStatistics()->achieved_tolerance, linear.tolerance);
        EXPECT_NEAR(preview.diagnostics().total_mass, mass_before, mass_before * 1.0e-9);
        EXPECT_NEAR(preview.diagnostics().step_mass_balance_residual, 0.0, mass_before * 1.0e-9);
        expect_replicated(*communicator, preview.diagnostics().total_mass);
        inventory.commitPhaseChange(preview);
        EXPECT_NEAR(inventory.totalMass(), mass_before, mass_before * 1.0e-9);
    }
}

TEST(LiquidMassInventoryMultiRankTest, CellwiseAdvanceCollectivelyRejectsDivergentSourceSelection)
{
    using NativeMesh = SimpleFluid::MeshHandle<Pack>;
    using Inventory = SimpleFluid::LiquidMassInventory<Pack, NativeMesh>;
    auto cartesian = std::make_shared<SimpleFluid::Meshes::OrthogonalCartesian3D>(
        SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{{0.0, 1.0, 2.0, 3.0, 4.0}, {0.0, 1.0}, {0.0, 1.0}}});
    auto mesh = std::make_shared<NativeMesh>(std::move(cartesian));
    const auto communicator = mesh->owned_cell_map()->getComm();
    ASSERT_EQ(communicator->getSize(), 2);

    SimpleFluid::LiquidMassInventoryOptions options;
    options.mode = SimpleFluid::LiquidVolumeMode::CellMassInventory;
    Inventory inventory(mesh, options);
    inventory.initialize(4.0, [](Pack::local_ordinal_type) { return 1000.0; });
    Inventory::face_flux_field_type flux(mesh, 0.0, "liquidMassFlux");
    Inventory::field_type evaporation(mesh, 0.0, "evaporationMassRate");
    const auto* selected_evaporation = communicator->getRank() == 0 ? &evaporation : nullptr;

    EXPECT_THROW(
        static_cast<void>(inventory.previewCellwiseAdvance(0.1, flux, selected_evaporation)), std::invalid_argument);
    EXPECT_DOUBLE_EQ(inventory.totalMass(), 4000.0);
}

TEST(LiquidMassInventoryMultiRankTest, EmptyRankLinearOptionsRejectCollectivelyAndPreserveLivePreview)
{
    using Inventory = SimpleFluid::LiquidMassInventory<Pack>;
    auto geometry = std::make_shared<SimpleFluid::Meshes::OrthogonalCartesian3D>(
        SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{{0., 1.}, {0., 1.}, {0., 1.}}});
    Mesh::DistributionOptions distribution;
    distribution.allow_empty_partitions = true;
    auto mesh = std::make_shared<Mesh>(std::move(geometry), distribution);
    const auto comm = mesh->owned_cell_map()->getComm();
    ASSERT_EQ(comm->getSize(), 2);
    const bool empty = mesh->num_owned_cells() == 0;
    ASSERT_EQ(global_sum(*comm, empty), 1.);

    SimpleFluid::LiquidMassInventoryOptions options;
    options.mode = SimpleFluid::LiquidVolumeMode::CellMassInventory;
    Inventory inventory(mesh, options);
    inventory.initialize(1., [](Pack::local_ordinal_type) { return 1000.; });
    Inventory::face_flux_field_type flux(mesh, 0., "liquidMassFlux");
    Inventory::field_type evaporation(mesh, 4., "evaporationMassRate");
    const auto retained = inventory.previewCellwiseAdvance(.5, flux, &evaporation);
    const auto reject = [&](const char* control, auto change)
    {
        SCOPED_TRACE(control);
        SimpleFluid::LinearSolverOptions linear;
        if (empty)
            change(linear);
        EXPECT_THROW(static_cast<void>(inventory.previewCellwiseAdvance(.5, flux, nullptr, nullptr, linear)),
            std::invalid_argument);
        EXPECT_DOUBLE_EQ(inventory.totalMass(), 1000.);
        const auto& trial = inventory.trialCellMassInventory(retained);
        if (!empty)
        {
            EXPECT_DOUBLE_EQ(inventory.cellMassInventory().value(0), 1000.);
            EXPECT_NEAR(trial.value(0), 998., 1.e-10);
        }
    };
    reject("negative batch width", [](auto& linear) { linear.max_batch_width = -1; });
    reject("nonfinite tolerance",
        [](auto& linear) { linear.absolute_tolerance = std::numeric_limits<double>::quiet_NaN(); });
    reject("unknown policy",
        [](auto& linear) { linear.multi_rhs_policy = static_cast<SimpleFluid::MultiRhsExecutionPolicy>(-1); });
    reject("incompatible policy and width",
        [](auto& linear)
        {
            linear.multi_rhs_policy = SimpleFluid::MultiRhsExecutionPolicy::BatchedKrylov;
            linear.max_batch_width = 1;
        });
    reject("different absolute tolerance", [](auto& linear) { linear.absolute_tolerance = 1.e-10; });
    reject("different batch width", [](auto& linear) { linear.max_batch_width = 2; });
    reject("different policy",
        [](auto& linear) { linear.multi_rhs_policy = SimpleFluid::MultiRhsExecutionPolicy::ColumnSerial; });

    inventory.commitPhaseChange(retained);
    EXPECT_NEAR(inventory.totalMass(), 998., 1.e-10);
    const auto replay = inventory.previewCellwiseAdvance(.5, flux, &evaporation);
    inventory.commitPhaseChange(replay);
    EXPECT_NEAR(inventory.totalMass(), 996., 1.e-10);
}

TEST(LiquidMassInventoryMultiRankTest, DensityChangeCollectivelyInvalidatesCellwisePreview)
{
    using NativeMesh = SimpleFluid::MeshHandle<Pack>;
    using Inventory = SimpleFluid::LiquidMassInventory<Pack, NativeMesh>;
    auto cartesian = std::make_shared<SimpleFluid::Meshes::OrthogonalCartesian3D>(
        SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{{0.0, 1.0, 2.0, 3.0, 4.0}, {0.0, 1.0}, {0.0, 1.0}}});
    auto mesh = std::make_shared<NativeMesh>(std::move(cartesian));
    const auto communicator = mesh->owned_cell_map()->getComm();
    ASSERT_EQ(communicator->getSize(), 2);

    SimpleFluid::LiquidMassInventoryOptions options;
    options.mode = SimpleFluid::LiquidVolumeMode::CellMassInventory;
    Inventory inventory(mesh, options);
    inventory.initialize(4.0, [](Pack::local_ordinal_type) { return 1000.0; });
    Inventory::face_flux_field_type flux(mesh, 0.0, "liquidMassFlux");

    const auto stale = inventory.previewCellwiseAdvance(0.1, flux);
    inventory.updatePureLiquidDensity(
        [&mesh](Pack::local_ordinal_type cell) { return mesh->cell_centroid(cell).x < 1.0 ? 500.0 : 1000.0; });

    EXPECT_THROW(inventory.commitPhaseChange(stale), std::logic_error);
    expect_replicated(*communicator, inventory.totalMass());
    expect_replicated(*communicator, inventory.liquidVolume());
    EXPECT_DOUBLE_EQ(inventory.totalMass(), 4000.0);
    EXPECT_NEAR(inventory.liquidVolume(), 5.0, 1.0e-12);

    const auto current = inventory.previewCellwiseAdvance(0.1, flux);
    EXPECT_NO_THROW(inventory.commitPhaseChange(current));
    EXPECT_NEAR(inventory.liquidVolume(), 5.0, 1.0e-10);
}

TEST(LiquidMassInventoryMultiRankTest, DensityRefreshMatchesTransportAndRejectsRankLocalStaleTokens)
{
    using Native = SimpleFluid::MeshHandle<Pack>;
    using Inventory = SimpleFluid::LiquidMassInventory<Pack, Native>;
    auto comm = Tpetra::getDefaultComm();
    ASSERT_EQ(comm->getSize(), 2);
    for (int cells : {1, 4})
    {
        SCOPED_TRACE(cells);
        SimpleFluid::ArrReal edges;
        for (int i = 0; i <= cells; ++i) edges.push_back(i);
        auto geometry = std::make_shared<SimpleFluid::Meshes::OrthogonalCartesian3D>(
            SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{edges, {0., 1.}, {0., 1.}}});
        Native::DistributionOptions distribution;
        distribution.allow_empty_partitions = true;
        auto mesh = std::make_shared<Native>(std::move(geometry), distribution);
        const int local_empty = mesh->num_owned_cells() == 0;
        int empty_ranks = 0;
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_SUM, 1, &local_empty, &empty_ranks);
        EXPECT_EQ(empty_ranks, cells == 1 ? 1 : 0);
        SimpleFluid::LiquidMassInventoryOptions options;
        options.mode = SimpleFluid::LiquidVolumeMode::CellMassInventory;
        Inventory cached(mesh, options), reference(mesh, options);
        const auto initial = [](Pack::local_ordinal_type) { return 1000.; };
        const auto updated = [&](Pack::local_ordinal_type cell) {
            return mesh->cell_centroid(cell).x < 1. ? 500. : 900.;
        };
        cached.initialize(cells, initial);
        reference.initialize(cells, initial);
        Inventory::face_flux_field_type flux(mesh, 0., "densityRefreshFlux");
        for (const auto face : flux.owned_face_ids())
            if (mesh->is_interior_face(face)) flux.set_owned_value(face, .05);
        flux.sync_ghosts();
        const auto first = cached.previewCellwiseAdvance(.1, flux);
        static_cast<void>(reference.previewCellwiseAdvance(.1, flux));
        reference.updatePureLiquidDensity(updated);
        const auto full = reference.previewCellwiseAdvance(.1, flux);
        const auto refreshed = cached.refreshCellwiseDensity(first, updated);
        EXPECT_FALSE(refreshed.transportStatistics());
        EXPECT_NEAR(refreshed.diagnostics().liquid_volume, full.diagnostics().liquid_volume, 1.e-11);
        EXPECT_NEAR(refreshed.diagnostics().total_mass, full.diagnostics().total_mass, 1.e-10);
        const auto& actual = cached.trialCellMassInventory(refreshed);
        const auto& expected = reference.trialCellMassInventory(full);
        for (size_t i = 0; i < mesh->num_owned_cells(); ++i)
            EXPECT_NEAR(actual.value(i), expected.value(i), 1.e-10);
        const auto& selected = comm->getRank() == 0 ? first : refreshed;
        EXPECT_THROW(static_cast<void>(cached.refreshCellwiseDensity(selected, updated)), std::logic_error);
        EXPECT_NO_THROW(cached.commitPhaseChange(refreshed));
        EXPECT_THROW(static_cast<void>(cached.refreshCellwiseDensity(refreshed, updated)), std::logic_error);
        const auto retry = cached.previewCellwiseAdvance(.1, flux);
        const auto invalid_density = [&](Pack::local_ordinal_type) {
            return comm->getRank() == 0 ? std::numeric_limits<double>::quiet_NaN() : 1000.;
        };
        EXPECT_THROW(static_cast<void>(cached.refreshCellwiseDensity(retry, invalid_density)), std::invalid_argument);
    }
}

TEST(PlanarFreeSurfaceModelMultiRankTest, ReducedInputsProduceReplicatedDiagnostics)
{
    const auto communicator = Tpetra::getDefaultComm();
    ASSERT_EQ(communicator->getSize(), 2);
    const auto rank = communicator->getRank();

    const auto initial_liquid = global_sum(*communicator, 0.5 + 0.25 * static_cast<double>(rank));
    const auto initial_bubble = global_sum(*communicator, 0.05 + 0.025 * static_cast<double>(rank));
    const auto initial_submerged = global_sum(*communicator, 0.5);

    auto map = std::make_shared<SimpleFluid::ConstantAreaVesselVolumeMap>(0.0, 10.0, 1.0);
    SimpleFluid::HeadspaceOptions headspace_options;
    headspace_options.mode = SimpleFluid::HeadspaceMode::Vented;
    headspace_options.total_internal_volume = 10.0;
    auto headspace = std::make_unique<SimpleFluid::VentedHeadspaceModel>(headspace_options);
    SimpleFluid::PlanarFreeSurfaceModel model(map, std::move(headspace));

    SimpleFluid::FreeSurfaceUpdate initial;
    initial.liquid_volume_at_pressure = [initial_liquid](double) { return initial_liquid; };
    initial.bubble_volume_at_pressure = [initial_bubble](double) { return initial_bubble; };
    initial.gas.submerged_moles = {{"H2", initial_submerged}};
    model.initialize(initial);

    const auto escaped = global_sum(*communicator, 0.1);
    SimpleFluid::FreeSurfaceUpdate next;
    next.time = 1.0;
    next.time_step = 1.0;
    next.liquid_volume_at_pressure = [initial_liquid](double) { return initial_liquid + 0.2; };
    next.bubble_volume_at_pressure = [initial_bubble](double) { return initial_bubble - 0.05; };
    next.gas.submerged_moles = {{"H2", initial_submerged - escaped}};
    next.gas.escaped_moles_this_step = {{"H2", escaped}};
    model.update(next);

    const auto diagnostics = model.diagnostics();
    expect_replicated(*communicator, diagnostics.liquid_volume);
    expect_replicated(*communicator, diagnostics.pool_volume);
    expect_replicated(*communicator, diagnostics.pool_level);
    expect_replicated(*communicator, diagnostics.pool_level_rate);
    expect_replicated(*communicator, diagnostics.gas_closure_residual);
    EXPECT_NEAR(diagnostics.gas_closure_residual, 0.0, 1.0e-14);
    EXPECT_DOUBLE_EQ(diagnostics.vented_gas_moles.at("H2"), escaped);
}
