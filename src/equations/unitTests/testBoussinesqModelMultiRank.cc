/**
 * @file testBoussinesqModelMultiRank.cc
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief MPI regressions for rank-coherent Boussinesq callback validation.
 * @version 0.1
 * @date 2026-07-22
 *
 * @copyright Copyright (c) 2026
 *
 */

#include <gtest/gtest.h>

#include "equations/BoussinesqModel.hh"
#include "equations/MaterialFieldUpdater.hh"
#include "geometry/mesh/OrthogonalCartesian3D.hh"
#include "geometry/unitTests/test_mesh_helpers.hh"
#include "solvers/MultiphysicsSolverCoupler.hh"
#include "utils/testing_environment.hh"

#include <Teuchos_CommHelpers.hpp>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{

using Pack = SimpleFluid::TpetraTypes<>;
using Mesh = SimpleFluid::MeshHandle<Pack>;
using FieldType = SimpleFluid::CellField<Pack>;
using VelocityFieldType = SimpleFluid::VectorCellField<Pack>;
using Material = SimpleFluid::MaterialPropertyFields<Pack>;
using Solver = SimpleFluid::BoussinesqSolver<Pack>;
using Coupler = SimpleFluid::MultiphysicsSolverCoupler<Pack>;
using LO = Pack::local_ordinal_type;

using utils_test::KokkosEnvironment;

testing::Environment* const kokkos_environment =
    testing::AddGlobalTestEnvironment(new KokkosEnvironment);

SimpleFluid::SP<Mesh> make_distributed_mesh()
{
    return SimpleFluid::test::build_mesh<Pack>(
        SimpleFluid::test::make_box_database(4, 4, 4, 0.25));
}

SimpleFluid::MaterialPropertyFields<Pack> make_material(
    SimpleFluid::SP<const Mesh> mesh)
{
    const SimpleFluid::TimeStepperOptions time_options;
    const auto options =
        SimpleFluid::BoussinesqModelOptions::legacy_defaults(
            time_options);
    return {std::move(mesh), options, time_options};
}

TEST(BoussinesqModelMultiRankTest, SourceRegistrationRejectsOnEmptyOwnersAndCanRetry)
{
    SKIP_SINGLE_RANK(SourceRegistrationRejectsOnEmptyOwnersAndCanRetry);
    using namespace SimpleFluid;
    auto geometry = std::make_shared<Mesh::Cartesian>(Vec3D<ArrReal>{{{0, 1}, {0, 1}, {0, 1}}});
    const auto mesh = std::make_shared<Mesh>(geometry, Mesh::DistributionOptions{.allow_empty_partitions = true});
    const auto comm = mesh->owned_cell_map()->getComm();
    const int local_empty = mesh->num_owned_cells() == 0;
    int empty = 0;
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_SUM, 1, &local_empty, &empty);
    ASSERT_EQ(empty, comm->getSize() - 1);

    TemperatureSourceRegistry<Pack> registry(mesh);
    auto& existing = registry.add("existing", 2.0);
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(registry.add("heat", nan), std::invalid_argument);
    EXPECT_EQ(registry.find("heat"), nullptr);
    EXPECT_ANY_THROW(registry.add("heat", local_empty ? nan : 3.0));
    EXPECT_EQ(registry.find("heat"), nullptr);
    EXPECT_ANY_THROW(registry.add(local_empty ? "existing" : "heat", 3.0));
    EXPECT_EQ(registry.find("heat"), nullptr);
    EXPECT_EQ(registry.entries().size(), 1U);
    EXPECT_EQ(registry.find("existing"), &existing);

    auto& heat = registry.add("heat", 3.0);
    EXPECT_EQ(registry.find("heat"), &heat);
    EXPECT_EQ(heat.field().num_owned_cells(), mesh->num_owned_cells());
    if (!local_empty)
    {
        EXPECT_DOUBLE_EQ(heat.field().value(0), 3.0);
        EXPECT_DOUBLE_EQ(registry.total_power_density(0), 5.0);
    }
}

TEST(BoussinesqModelMultiRankTest, ConfiguredSourceRegistrationValidatesOnEveryRank)
{
    SKIP_SINGLE_RANK(ConfiguredSourceRegistrationValidatesOnEveryRank);
    using namespace SimpleFluid;
    const auto mesh = make_distributed_mesh();
    const auto rank = mesh->owned_cell_map()->getComm()->getRank();
    const TimeStepperOptions time;
    auto options = BoussinesqModelOptions::legacy_defaults(time);
    options.temperature_source_names = {"heat"};
    options.temperature_source_power_densities = {rank == 0 ? std::numeric_limits<double>::quiet_NaN() : 3.0};
    EXPECT_ANY_THROW((Solver{mesh, {}, time, {}, options}));

    options.temperature_source_power_densities = {3.0};
    if (rank == 0)
    {
        options.temperature_source_names.clear();
        options.temperature_source_power_densities.clear();
    }
    EXPECT_THROW((Solver{mesh, {}, time, {}, options}), std::invalid_argument);

    options.temperature_source_names = {"heat"};
    options.temperature_source_power_densities = {3.0};
    const Solver solver(mesh, {}, time, {}, options);
    const auto* heat = solver.find_temperature_source("heat");
    ASSERT_NE(heat, nullptr);
    EXPECT_DOUBLE_EQ(heat->field().value(0), 3.0);
}

TEST(BoussinesqModelMultiRankTest, RejectedSourceRegistrationLeavesLegacyTransportActive)
{
    using namespace SimpleFluid;
    const auto mesh = make_distributed_mesh();
    const auto solver = std::make_shared<Solver>(mesh, BoundaryConditionSet{});
    Coupler coupling(solver);
    solver->temperature().put_scalar(300.0);
    const auto nan = std::numeric_limits<double>::quiet_NaN();

    EXPECT_THROW(solver->add_temperature_source("heat", nan), std::invalid_argument);
    EXPECT_EQ(solver->find_temperature_source("heat"), nullptr);
    EXPECT_EQ(solver->evaluate_diagnostics().temperature_residual_units, "K/s");
    EXPECT_THROW(coupling.add_temperature_source("heat", nan), std::invalid_argument);
    EXPECT_EQ(coupling.find_temperature_source("heat"), nullptr);
    EXPECT_EQ(solver->evaluate_diagnostics().temperature_residual_units, "K/s");

    auto& heat = coupling.add_temperature_source("heat", 3.0);
    EXPECT_EQ(solver->find_temperature_source("heat"), &heat);
    EXPECT_EQ(solver->evaluate_diagnostics().temperature_residual_units, "W/m^3");
}

/** @brief Verifies a rank-local initializer failure is reduced before import. */
TEST(BoussinesqModelMultiRankTest, RankLocalInitializerFailureThrowsCoherently)
{
    SKIP_SINGLE_RANK(RankLocalInitializerFailureThrowsCoherently);
    auto mesh = make_distributed_mesh();
    ASSERT_GT(mesh->num_owned_cells(), 0U);
    const auto rank = mesh->owned_cell_map()->getComm()->getRank();
    SimpleFluid::TemperatureSourceRegistry<Pack> registry(mesh);
    auto& source = registry.add("heat");

    EXPECT_ANY_THROW(
        source.initialize(
            [rank](const auto& centroid)
            {
                if (rank == 0)
                {
                    throw std::runtime_error(
                        "rank-local initializer failure");
                }
                return centroid.x;
            }));
}

/** @brief Verifies a rank-local source callback failure is reduced before import. */
TEST(BoussinesqModelMultiRankTest, RankLocalSourceCallbackFailureThrowsCoherently)
{
    SKIP_SINGLE_RANK(RankLocalSourceCallbackFailureThrowsCoherently);
    auto mesh = make_distributed_mesh();
    ASSERT_GT(mesh->num_owned_cells(), 0U);
    const auto rank = mesh->owned_cell_map()->getComm()->getRank();
    SimpleFluid::TemperatureSourceRegistry<Pack> registry(mesh);
    auto& source = registry.add("heat");
    source.set_updater(
        [rank](const auto&, auto& field)
        {
            if (rank == 0)
            {
                throw std::runtime_error(
                    "rank-local source callback failure");
            }
            field.set_owned_value(0, 1.0);
        });

    FieldType temperature(mesh, 300.0, "temperature");
    FieldType pressure(mesh, 0.0, "pressure");
    VelocityFieldType velocity(mesh, "velocity");
    const SimpleFluid::BoussinesqUpdateContext<Pack> context{
        1.0, 2, *mesh, temperature, pressure, velocity};

    EXPECT_ANY_THROW(source.update(context));
}

/** @brief Verifies rank-local invalid source output is reduced before import. */
TEST(BoussinesqModelMultiRankTest, RankLocalInvalidSourceOutputThrowsCoherently)
{
    SKIP_SINGLE_RANK(RankLocalInvalidSourceOutputThrowsCoherently);
    auto mesh = make_distributed_mesh();
    ASSERT_GT(mesh->num_owned_cells(), 0U);
    const auto rank = mesh->owned_cell_map()->getComm()->getRank();
    SimpleFluid::TemperatureSourceRegistry<Pack> registry(mesh);
    auto& source = registry.add("heat");
    source.set_updater(
        [rank](const auto&, auto& field)
        {
            const auto value =
                rank == 0
                    ? std::numeric_limits<double>::quiet_NaN()
                    : 1.0;
            field.set_owned_value(0, value);
        });

    FieldType temperature(mesh, 300.0, "temperature");
    FieldType pressure(mesh, 0.0, "pressure");
    VelocityFieldType velocity(mesh, "velocity");
    const SimpleFluid::BoussinesqUpdateContext<Pack> context{
        1.0, 2, *mesh, temperature, pressure, velocity};

    EXPECT_ANY_THROW(source.update(context));
}

/** @brief Verifies multiple dynamic source failures share one coherent batch. */
TEST(BoussinesqModelMultiRankTest, RegistryBatchPropagatesRankLocalFailure)
{
    SKIP_SINGLE_RANK(RegistryBatchPropagatesRankLocalFailure);
    auto mesh = make_distributed_mesh();
    ASSERT_GT(mesh->num_owned_cells(), 0U);
    const auto rank = mesh->owned_cell_map()->getComm()->getRank();
    SimpleFluid::TemperatureSourceRegistry<Pack> registry(mesh);
    auto& first = registry.add("first");
    auto& second = registry.add("second");
    first.set_updater(
        [](const auto&, auto& field)
        {
            field.set_owned_value(0, 1.0);
        });
    second.set_updater(
        [rank](const auto&, auto& field)
        {
            if (rank == 0)
            {
                throw std::runtime_error(
                    "rank-local batched source failure");
            }
            field.set_owned_value(0, 2.0);
        });

    FieldType temperature(mesh, 300.0, "temperature");
    FieldType pressure(mesh, 0.0, "pressure");
    VelocityFieldType velocity(mesh, "velocity");
    const SimpleFluid::BoussinesqUpdateContext<Pack> context{
        1.0, 2, *mesh, temperature, pressure, velocity};

    EXPECT_ANY_THROW(registry.update(context));
}

/** @brief Verifies rank-varying activation fails before any source import. */
TEST(BoussinesqModelMultiRankTest, RegistryRejectsRankVaryingActivation)
{
    SKIP_SINGLE_RANK(RegistryRejectsRankVaryingActivation);
    auto mesh = make_distributed_mesh();
    const auto rank = mesh->owned_cell_map()->getComm()->getRank();
    SimpleFluid::TemperatureSourceRegistry<Pack> registry(mesh);
    auto& source = registry.add("heat");
    source.set_updater(
        [](const auto&, auto&) {});
    source.set_enabled(rank != 0);

    FieldType temperature(mesh, 300.0, "temperature");
    FieldType pressure(mesh, 0.0, "pressure");
    VelocityFieldType velocity(mesh, "velocity");
    const SimpleFluid::BoussinesqUpdateContext<Pack> context{
        1.0, 2, *mesh, temperature, pressure, velocity};

    EXPECT_ANY_THROW(registry.update(context));
}

/** @brief Verifies empty/nonempty registries fail before a sized reduction. */
TEST(BoussinesqModelMultiRankTest,
     RegistryRejectsRankVaryingEmptyStateCoherently)
{
    SKIP_SINGLE_RANK(RegistryRejectsRankVaryingEmptyStateCoherently);
    auto mesh = make_distributed_mesh();
    const auto rank = mesh->owned_cell_map()->getComm()->getRank();
    SimpleFluid::TemperatureSourceRegistry<Pack> registry(mesh);
    registry.add("heat");
    if (rank == 0)
    {
        ASSERT_TRUE(registry.remove("heat"));
    }

    FieldType temperature(mesh, 300.0, "temperature");
    FieldType pressure(mesh, 0.0, "pressure");
    VelocityFieldType velocity(mesh, "velocity");
    const SimpleFluid::BoussinesqUpdateContext<Pack> context{
        1.0, 2, *mesh, temperature, pressure, velocity};

    EXPECT_THROW(registry.update(context), std::invalid_argument);
}

/** @brief Verifies unequal nonzero source counts fail collectively. */
TEST(BoussinesqModelMultiRankTest,
     RegistryRejectsDifferentSourceCountsCoherently)
{
    SKIP_SINGLE_RANK(RegistryRejectsDifferentSourceCountsCoherently);
    auto mesh = make_distributed_mesh();
    const auto rank = mesh->owned_cell_map()->getComm()->getRank();
    SimpleFluid::TemperatureSourceRegistry<Pack> registry(mesh);
    registry.add("first");
    registry.add("second");

    FieldType temperature(mesh, 300.0, "temperature");
    FieldType pressure(mesh, 0.0, "pressure");
    VelocityFieldType velocity(mesh, "velocity");
    const SimpleFluid::BoussinesqUpdateContext<Pack> context{
        1.0, 2, *mesh, temperature, pressure, velocity};

    EXPECT_NO_THROW(registry.update(context));
    if (rank == 0)
    {
        ASSERT_TRUE(registry.remove("second"));
    }
    EXPECT_THROW(registry.update(context), std::invalid_argument);
}

/** @brief Verifies equal-sized but differently named schemas fail collectively. */
TEST(BoussinesqModelMultiRankTest,
     RegistryRejectsDifferentSourceNamesCoherently)
{
    SKIP_SINGLE_RANK(RegistryRejectsDifferentSourceNamesCoherently);
    auto mesh = make_distributed_mesh();
    const auto rank = mesh->owned_cell_map()->getComm()->getRank();
    SimpleFluid::TemperatureSourceRegistry<Pack> registry(mesh);
    registry.add("first");
    registry.add("other");
    ASSERT_TRUE(registry.remove(rank == 0 ? "other" : "first"));

    FieldType temperature(mesh, 300.0, "temperature");
    FieldType pressure(mesh, 0.0, "pressure");
    VelocityFieldType velocity(mesh, "velocity");
    const SimpleFluid::BoussinesqUpdateContext<Pack> context{
        1.0, 2, *mesh, temperature, pressure, velocity};

    EXPECT_THROW(registry.update(context), std::invalid_argument);
}

/** @brief Verifies a rank-local material callback failure is reduced before imports. */
TEST(BoussinesqModelMultiRankTest, RankLocalMaterialCallbackFailureThrowsCoherently)
{
    SKIP_SINGLE_RANK(RankLocalMaterialCallbackFailureThrowsCoherently);
    auto mesh = make_distributed_mesh();
    ASSERT_GT(mesh->num_owned_cells(), 0U);
    const auto rank = mesh->owned_cell_map()->getComm()->getRank();
    auto material = make_material(mesh);
    material.set_updater(
        [rank](const auto&, auto& fields)
        {
            if (rank == 0)
            {
                throw std::runtime_error(
                    "rank-local material callback failure");
            }
            fields.density.set_owned_value(0, 2.0);
        });

    FieldType temperature(mesh, 300.0, "temperature");
    FieldType pressure(mesh, 0.0, "pressure");
    VelocityFieldType velocity(mesh, "velocity");
    const SimpleFluid::BoussinesqUpdateContext<Pack> context{
        1.0, 2, *mesh, temperature, pressure, velocity};

    EXPECT_ANY_THROW(material.update(context));
}

/** @brief Verifies rank-local invalid material output is reduced before imports. */
TEST(BoussinesqModelMultiRankTest, RankLocalInvalidMaterialOutputThrowsCoherently)
{
    SKIP_SINGLE_RANK(RankLocalInvalidMaterialOutputThrowsCoherently);
    auto mesh = make_distributed_mesh();
    ASSERT_GT(mesh->num_owned_cells(), 0U);
    const auto rank = mesh->owned_cell_map()->getComm()->getRank();
    auto material = make_material(mesh);
    material.set_updater(
        [rank](const auto&, auto& fields)
        {
            fields.density.set_owned_value(
                0, rank == 0 ? -1.0 : 2.0);
        });

    FieldType temperature(mesh, 300.0, "temperature");
    FieldType pressure(mesh, 0.0, "pressure");
    VelocityFieldType velocity(mesh, "velocity");
    const SimpleFluid::BoussinesqUpdateContext<Pack> context{
        1.0, 2, *mesh, temperature, pressure, velocity};

    EXPECT_ANY_THROW(material.update(context));
}

/** @brief Rank-local updater presence still participates in validation and imports. */
TEST(BoussinesqModelMultiRankTest, AsymmetricMaterialUpdaterSynchronizesAndRejectsFailures)
{
    SKIP_SINGLE_RANK(AsymmetricMaterialUpdaterSynchronizesAndRejectsFailures);
    auto mesh = make_distributed_mesh();
    const auto rank = mesh->owned_cell_map()->getComm()->getRank();
    auto material = make_material(mesh);
    FieldType temperature(mesh, 300.0, "temperature");
    FieldType pressure(mesh, 0.0, "pressure");
    VelocityFieldType velocity(mesh, "velocity");
    const SimpleFluid::BoussinesqUpdateContext<Pack> context{
        1.0, 2, *mesh, temperature, pressure, velocity};
    ASSERT_GT(mesh->num_owned_cells(), 0U);
    FieldType expected(mesh, material.density.value(0), "expected_density");
    if (rank == 0)
        for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
            expected.set_owned_value(static_cast<Mesh::local_ordinal_type>(owned), 2.0);
    expected.sync_ghosts();
    if (rank == 0)
        material.set_updater([](const auto&, auto& fields)
        {
            for (size_t owned = 0; owned < fields.density.mesh().num_owned_cells(); ++owned)
                fields.density.set_owned_value(static_cast<Mesh::local_ordinal_type>(owned), 2.0);
        });
    EXPECT_NO_THROW(material.update(context));
    for (size_t local = 0; local < mesh->num_local_cells(); ++local)
    {
        const auto cell = static_cast<Mesh::local_ordinal_type>(local);
        EXPECT_DOUBLE_EQ(material.density.local_value(cell), expected.local_value(cell));
    }
    if (rank == 0)
        material.set_updater([](const auto&, auto&) { throw std::runtime_error("local callback failure"); });
    EXPECT_ANY_THROW(material.update(context));
    if (rank == 0)
        material.set_updater([](const auto&, auto& fields) { fields.density.set_owned_value(0, -1.0); });
    EXPECT_ANY_THROW(material.update(context));
}

struct MaterialEvaluation
{
    size_t call_count = 0;
    std::uintptr_t inputs = 0;
    std::uintptr_t staged = 0;
};

sf_material_properties material_at_temperature(double temperature)
{
    const double change = temperature - 300.0;
    return {1000.0 - 0.25 * change, 4000.0 + 2.0 * change, 0.001 + 1e-6 * change, 0.5 + 0.01 * change, -0.25};
}

struct TemperatureMaterialProvider
{
    using properties_type = sf_material_properties;
    MaterialEvaluation& evaluation;

    size_t composition_count() const { return 0; }

    void evaluate_staged(std::span<const sf_material_input> inputs, std::span<properties_type> outputs) const
    {
        ++evaluation.call_count;
        evaluation.inputs = reinterpret_cast<std::uintptr_t>(inputs.data());
        evaluation.staged = reinterpret_cast<std::uintptr_t>(outputs.data());
        for (size_t i = 0; i < inputs.size(); ++i)
        {
            const double temperature = inputs[i].temperature_kelvin;
            if (temperature >= 450.0)
                throw std::runtime_error("Material provider temperature exceeds the test domain");
            outputs[i] = material_at_temperature(temperature);
        }
    }
};

auto make_temperature_material_updater(SimpleFluid::SP<const Mesh> mesh, MaterialEvaluation& evaluation)
{
    return SimpleFluid::make_material_field_updater<Pack, Mesh>(
        std::move(mesh), TemperatureMaterialProvider{evaluation}, SimpleFluid::IsobaricMaterialState{101325.0, {}});
}

std::array<const FieldType*, 4> material_fields(const Material& material)
{
    return {&material.density, &material.specific_heat_capacity, &material.dynamic_viscosity,
        &material.thermal_conductivity};
}

struct MaterialPublication
{
    explicit MaterialPublication(const Material& material)
    {
        const auto fields = material_fields(material);
        for (size_t property = 0; property < fields.size(); ++property)
        {
            const auto& field = *fields[property];
            for (size_t i = 0; i < field.num_owned_entries(); ++i)
                owned[property].push_back(field.owned_value(static_cast<LO>(i)));
            for (size_t i = 0; i < field.num_local_entries(); ++i)
                overlap[property].push_back(field.local_value(static_cast<LO>(i)));
        }
    }

    std::array<std::vector<double>, 4> owned;
    std::array<std::vector<double>, 4> overlap;
};

std::array<double, 4> material_coefficients(double temperature)
{
    const auto properties = material_at_temperature(temperature);
    return {properties.density, properties.specific_heat_capacity, properties.dynamic_viscosity,
        properties.thermal_conductivity};
}

void expect_material_at_temperature(const Material& material, const FieldType& temperature)
{
    const MaterialPublication publication(material);
    for (size_t i = 0; i < temperature.num_owned_entries(); ++i)
    {
        const auto expected = material_coefficients(temperature.owned_value(static_cast<LO>(i)));
        for (size_t property = 0; property < expected.size(); ++property)
            EXPECT_DOUBLE_EQ(publication.owned[property][i], expected[property]) << "owned cell " << i;
    }
    for (size_t i = 0; i < temperature.num_local_entries(); ++i)
    {
        const auto expected = material_coefficients(temperature.local_value(static_cast<LO>(i)));
        for (size_t property = 0; property < expected.size(); ++property)
            EXPECT_DOUBLE_EQ(publication.overlap[property][i], expected[property]) << "overlap cell " << i;
    }
}

TEST(BoussinesqModelMultiRankTest, MaterialProviderCollectiveFailureRestoresAndRetries)
{
    SKIP_SINGLE_RANK(MaterialProviderCollectiveFailureRestoresAndRetries);
    const auto mesh = make_distributed_mesh();
    const auto rank = mesh->owned_cell_map()->getComm()->getRank();
    EXPECT_GT(mesh->num_owned_cells(), 1U);
    EXPECT_GT(mesh->num_local_cells(), mesh->num_owned_cells());

    FieldType temperature(mesh, 300.0 + 5.0 * rank, "temperature");
    temperature.sync_ghosts();
    FieldType pressure(mesh, 0.0, "pressure");
    VelocityFieldType velocity(mesh, "velocity");
    auto material = make_material(mesh);
    MaterialEvaluation evaluation;
    material.set_updater(make_temperature_material_updater(mesh, evaluation));
    const SimpleFluid::BoussinesqUpdateContext<Pack> context{1.0, 2, *mesh, temperature, pressure, velocity};
    EXPECT_NO_THROW(material.update(context));
    expect_material_at_temperature(material, temperature);
    const auto saved = material.snapshot();
    const MaterialPublication accepted(material);

    const double candidate_temperature = 325.0 + 5.0 * rank;
    temperature.put_scalar(candidate_temperature);
    if (rank == 1 && mesh->num_owned_cells() > 0)
        temperature.set_owned_value(static_cast<LO>(mesh->num_owned_cells() - 1), 450.0);
    EXPECT_THROW(material.update(context), std::runtime_error);

    const MaterialPublication rejected(material);
    const auto expected_candidate = material_coefficients(candidate_temperature);
    for (size_t property = 0; property < expected_candidate.size(); ++property)
    {
        if (rank == 1)
            EXPECT_EQ(rejected.owned[property], accepted.owned[property]);
        else
            for (const auto value : rejected.owned[property])
                EXPECT_DOUBLE_EQ(value, expected_candidate[property]);
    }
    EXPECT_EQ(rejected.overlap, accepted.overlap);
    EXPECT_EQ(evaluation.call_count, 2U);

    EXPECT_NO_THROW(material.restore(saved));
    const MaterialPublication restored(material);
    EXPECT_EQ(restored.owned, accepted.owned);
    EXPECT_EQ(restored.overlap, accepted.overlap);

    temperature.put_scalar(340.0 + 5.0 * rank);
    temperature.sync_ghosts();
    auto reference = make_material(mesh);
    MaterialEvaluation reference_evaluation;
    reference.set_updater(make_temperature_material_updater(mesh, reference_evaluation));
    EXPECT_NO_THROW(reference.update(context));
    EXPECT_NO_THROW(material.update(context));
    const MaterialPublication retried(material);
    const MaterialPublication fresh(reference);
    EXPECT_EQ(retried.owned, fresh.owned);
    EXPECT_EQ(retried.overlap, fresh.overlap);
    expect_material_at_temperature(material, temperature);
    EXPECT_EQ(evaluation.call_count, 3U);
}

TEST(BoussinesqModelMultiRankTest, MaterialProviderSkipsEmptyOwner)
{
    SKIP_SINGLE_RANK(MaterialProviderSkipsEmptyOwner);
    using namespace SimpleFluid;
    auto geometry = std::make_shared<Mesh::Cartesian>(Vec3D<ArrReal>{{{0, 1}, {0, 1}, {0, 1}}});
    const auto mesh = std::make_shared<Mesh>(geometry, Mesh::DistributionOptions{.allow_empty_partitions = true});
    const auto comm = mesh->owned_cell_map()->getComm();
    const int local_empty = mesh->num_owned_cells() == 0;
    int empty = 0;
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_SUM, 1, &local_empty, &empty);
    EXPECT_EQ(empty, comm->getSize() - 1);

    FieldType temperature(mesh, 310.0, "temperature");
    FieldType pressure(mesh, 0.0, "pressure");
    VelocityFieldType velocity(mesh, "velocity");
    auto material = make_material(mesh);
    MaterialEvaluation evaluation;
    material.set_updater(make_temperature_material_updater(mesh, evaluation));
    const BoussinesqUpdateContext<Pack> context{1.0, 2, *mesh, temperature, pressure, velocity};
    EXPECT_NO_THROW(material.update(context));
    EXPECT_EQ(evaluation.call_count, local_empty ? 0U : 1U);
    expect_material_at_temperature(material, temperature);
}

SimpleFluid::SP<Solver> make_fixed_grid_solver(SimpleFluid::SP<const Mesh> mesh)
{
    using namespace SimpleFluid;
    BoundaryConditionSet boundaries;
    for (const auto& [batch, faces] : mesh->boundary_batches())
        boundaries.velocity[mesh->boundary_batch_name(batch)] = {BoundaryConditionType::NoSlip, {}};

    TimeStepperOptions time;
    time.time_step = 1e-3;
    time.thermal_expansion = 0.0;
    time.gravity_z = 0.0;
    LinearSolverOptions linear;
    linear.preconditioner = LinearPreconditioner::None;
    linear.tolerance = 1e-12;
    auto material = BoussinesqModelOptions::legacy_defaults(time);
    material.reference_density = 1000.0;
    material.density = 1000.0;
    material.specific_heat_capacity = 4000.0;
    material.dynamic_viscosity = 0.001;
    material.thermal_conductivity = 0.5;
    auto solver = std::make_shared<Solver>(mesh, boundaries, time, linear, material);

    // Active SAS selects the fixed-grid transaction for coupled steps.
    TurbulenceModelOptions turbulence;
    turbulence.model = TurbulenceModelType::SSTKOmegaSAS;
    turbulence.initial_turbulent_kinetic_energy = 0.2;
    turbulence.initial_specific_dissipation_rate = 2.0;
    turbulence.initial_wall_distance = 0.25;
    solver->configure_turbulence(turbulence);
    return solver;
}

TEST(BoussinesqModelMultiRankTest, FixedGridCouplerRestoresAndReplaysMaterialProvider)
{
    SKIP_SINGLE_RANK(FixedGridCouplerRestoresAndReplaysMaterialProvider);
    const auto mesh = make_distributed_mesh();
    const auto rank = mesh->owned_cell_map()->getComm()->getRank();
    MaterialEvaluation evaluation;
    auto solver = make_fixed_grid_solver(mesh);
    Coupler coupling(solver);
    coupling.set_material_updater(make_temperature_material_updater(mesh, evaluation));
    coupling.initialize_heated_box(300.0, 300.0);
    const auto& material = std::as_const(*solver).material_properties();

    constexpr double power_density = 4e8;
    bool reject = false;
    int downstream_checks = 0;
    auto& heat = solver->add_temperature_source("heat", power_density);
    heat.set_updater([&](const auto& context, auto& field)
    {
        field.put_scalar(power_density);
        if (reject)
        {
            ++downstream_checks;
            expect_material_at_temperature(material, context.temperature);
            if (rank == 1)
                throw std::runtime_error("Reject a fixed-grid step after material publication");
        }
    });
    EXPECT_NO_THROW(coupling.step());
    EXPECT_EQ(solver->step_index(), 1);
    EXPECT_GT(solver->temperature().owned_value(0), 300.0);
    const MaterialPublication accepted(material);
    const auto time = solver->time();
    const auto warm = evaluation;
    EXPECT_EQ(warm.call_count, 1U);

    reject = true;
    EXPECT_THROW(coupling.step(), std::runtime_error);
    EXPECT_EQ(downstream_checks, 1);
    EXPECT_EQ(evaluation.call_count, warm.call_count + 1);
    EXPECT_EQ(evaluation.inputs, warm.inputs);
    EXPECT_EQ(evaluation.staged, warm.staged);
    const MaterialPublication restored(material);
    EXPECT_EQ(restored.owned, accepted.owned);
    EXPECT_EQ(restored.overlap, accepted.overlap);
    EXPECT_DOUBLE_EQ(solver->time(), time);
    EXPECT_EQ(solver->step_index(), 1);

    reject = false;
    EXPECT_NO_THROW(coupling.step());
    EXPECT_EQ(evaluation.call_count, warm.call_count + 2);
    EXPECT_EQ(evaluation.inputs, warm.inputs);
    EXPECT_EQ(evaluation.staged, warm.staged);
    EXPECT_EQ(solver->step_index(), 2);
    const MaterialPublication retried(material);
    for (size_t property = 0; property < retried.owned.size(); ++property)
        EXPECT_NE(retried.owned[property], accepted.owned[property]);

    MaterialEvaluation reference_evaluation;
    auto reference = make_fixed_grid_solver(mesh);
    Coupler reference_coupling(reference);
    reference_coupling.set_material_updater(make_temperature_material_updater(mesh, reference_evaluation));
    reference_coupling.initialize_heated_box(300.0, 300.0);
    reference->add_temperature_source("heat", power_density);
    EXPECT_NO_THROW(reference_coupling.step());
    EXPECT_NO_THROW(reference_coupling.step());
    const MaterialPublication fresh(std::as_const(*reference).material_properties());
    EXPECT_EQ(retried.owned, fresh.owned);
    EXPECT_EQ(retried.overlap, fresh.overlap);
    EXPECT_EQ(solver->step_index(), reference->step_index());
    EXPECT_DOUBLE_EQ(solver->time(), reference->time());
}

} // namespace
