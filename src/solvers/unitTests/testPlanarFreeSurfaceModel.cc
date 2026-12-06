/**
 * @file testPlanarFreeSurfaceModel.cc
 * @brief Serial tests for the fixed-grid planar free-surface core.
 */

#include <gtest/gtest.h>

#include "geometry/MeshHandle.hh"
#include "geometry/mesh/OrthogonalCartesian3D.hh"
#include "geometry/unitTests/test_mesh_helpers.hh"
#include "solvers/LiquidMassInventory.hh"
#include "solvers/PlanarFreeSurfaceModel.hh"
#include "geometry/PlanarALEMeshMotion.hh"
#include "utils/testing_environment.hh"

#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace
{

using Pack = SimpleFluid::TpetraTypes<>;
using Mesh = SimpleFluid::MeshHandle<Pack>;

using utils_test::KokkosEnvironment;

testing::Environment* const kokkos_environment = testing::AddGlobalTestEnvironment(new KokkosEnvironment);

SimpleFluid::HeadspaceOptions vented_options(double total_volume)
{
    SimpleFluid::HeadspaceOptions options;
    options.mode = SimpleFluid::HeadspaceMode::Vented;
    options.total_internal_volume = total_volume;
    return options;
}

SimpleFluid::HeadspaceOptions closed_options(double total_volume)
{
    auto options = vented_options(total_volume);
    options.mode = SimpleFluid::HeadspaceMode::Closed;
    options.initial_pressure = 1.0e5;
    options.initial_temperature = 300.0;
    return options;
}

SimpleFluid::FreeSurfaceUpdate constant_update(double liquid_volume, double bubble_volume)
{
    SimpleFluid::FreeSurfaceUpdate update;
    update.liquid_volume_at_pressure = [liquid_volume](double) { return liquid_volume; };
    update.bubble_volume_at_pressure = [bubble_volume](double) { return bubble_volume; };
    return update;
}

SimpleFluid::FreeSurfaceOptions enabled_constant_area_options()
{
    SimpleFluid::FreeSurfaceOptions options;
    options.enabled = true;
    options.mode = SimpleFluid::FreeSurfaceMode::PlanarVolumeBudget;
    options.initial_liquid_volume = 1.0;
    options.vessel.mode = SimpleFluid::VesselVolumeMapMode::ConstantArea;
    options.vessel.bottom_elevation = 0.0;
    options.vessel.top_elevation = 2.0;
    options.vessel.cross_section_area = 1.0;
    options.vessel.total_internal_volume = 2.0;
    return options;
}

} // namespace

TEST(ConstantAreaVesselVolumeMapTest, MatchesAnalyticForwardAndInverse)
{
    SimpleFluid::ConstantAreaVesselVolumeMap map(-1.0, 3.0, 2.5);

    EXPECT_DOUBLE_EQ(map.bottomElevation(), -1.0);
    EXPECT_DOUBLE_EQ(map.topElevation(), 3.0);
    EXPECT_DOUBLE_EQ(map.totalUsableVolume(), 10.0);
    EXPECT_DOUBLE_EQ(map.volumeBelow(-1.0), 0.0);
    EXPECT_DOUBLE_EQ(map.volumeBelow(3.0), 10.0);
    EXPECT_DOUBLE_EQ(map.volumeBelow(1.0), 5.0);
    EXPECT_DOUBLE_EQ(map.levelForVolume(5.0), 1.0);
    EXPECT_DOUBLE_EQ(map.areaAt(2.0), 2.5);
}

TEST(ConstantAreaVesselVolumeMapTest, RejectsMalformedAndNonFiniteData)
{
    EXPECT_THROW(SimpleFluid::ConstantAreaVesselVolumeMap(0.0, 0.0, 1.0), std::invalid_argument);
    EXPECT_THROW(SimpleFluid::ConstantAreaVesselVolumeMap(0.0, 1.0, 0.0), std::invalid_argument);
    EXPECT_THROW(SimpleFluid::ConstantAreaVesselVolumeMap(0.0, std::numeric_limits<double>::infinity(), 1.0),
        std::invalid_argument);
}

TEST(VesselVolumeMapRangeTest, ErrorPolicyRejectsEveryOutOfRangeRequest)
{
    SimpleFluid::ConstantAreaVesselVolumeMap map(0.0, 2.0, 1.0);
    EXPECT_THROW(static_cast<void>(map.volumeBelow(-0.1)), std::out_of_range);
    EXPECT_THROW(static_cast<void>(map.areaAt(2.1)), std::out_of_range);
    EXPECT_THROW(static_cast<void>(map.levelForVolume(-0.1)), std::out_of_range);
    EXPECT_THROW(static_cast<void>(map.levelForVolume(2.1)), std::out_of_range);
    EXPECT_THROW(
        static_cast<void>(map.levelForVolume(std::numeric_limits<double>::quiet_NaN())), std::invalid_argument);
}

TEST(VesselVolumeMapRangeTest, ClampPolicyReturnsAnExplicitReport)
{
    SimpleFluid::ConstantAreaVesselVolumeMap map(0.0, 2.0, 1.0, SimpleFluid::FreeSurfaceRangePolicy::ClampAndReport);

    const auto overflow = map.evaluateLevelForVolume(2.25);
    EXPECT_TRUE(overflow.clamped());
    EXPECT_DOUBLE_EQ(overflow.accepted, 2.0);
    EXPECT_DOUBLE_EQ(overflow.value, 2.0);
    EXPECT_DOUBLE_EQ(overflow.overflow, 0.25);

    EXPECT_DOUBLE_EQ(map.volumeBelow(-1.0), 0.0);
    EXPECT_DOUBLE_EQ(map.lastRangeEvaluation().underflow, 1.0);
}

TEST(TabulatedVesselVolumeMapTest, BracketedInterpolationIsMonotoneAndConsistent)
{
    SimpleFluid::TabulatedVesselVolumeMap map({0.0, 1.0, 3.0}, {0.0, 2.0, 8.0});

    EXPECT_DOUBLE_EQ(map.areaAt(0.5), 2.0);
    EXPECT_DOUBLE_EQ(map.areaAt(2.0), 3.0);
    EXPECT_DOUBLE_EQ(map.volumeBelow(2.0), 5.0);
    EXPECT_DOUBLE_EQ(map.levelForVolume(5.0), 2.0);
    for (const auto height : {0.0, 0.25, 1.0, 1.75, 3.0})
    {
        EXPECT_NEAR(map.levelForVolume(map.volumeBelow(height)), height, 1.0e-14);
    }
}

TEST(TabulatedVesselVolumeMapTest, RecoversAnalyticConicalProfileKnots)
{
    const auto pi = std::acos(-1.0);
    // Unit-height similar cones with r(h)=h have V(h)=pi*h^3/3.
    SimpleFluid::TabulatedVesselVolumeMap map({0.0, 0.5, 1.0, 2.0}, {0.0, pi / 24.0, pi / 3.0, 8.0 * pi / 3.0});

    for (const auto height : {0.0, 0.5, 1.0, 2.0})
    {
        const auto analytic_volume = pi * height * height * height / 3.0;
        EXPECT_NEAR(map.volumeBelow(height), analytic_volume, 1.0e-14);
        EXPECT_NEAR(map.levelForVolume(analytic_volume), height, 1.0e-14);
    }
}

TEST(TabulatedVesselVolumeMapTest, ValidatesTablesAndReportsZeroArea)
{
    EXPECT_THROW(SimpleFluid::TabulatedVesselVolumeMap({0.0}, {0.0}), std::invalid_argument);
    EXPECT_THROW(SimpleFluid::TabulatedVesselVolumeMap({0.0, 0.0}, {0.0, 1.0}), std::invalid_argument);
    EXPECT_THROW(SimpleFluid::TabulatedVesselVolumeMap({0.0, 1.0}, {0.0, -1.0}), std::invalid_argument);
    EXPECT_THROW(SimpleFluid::TabulatedVesselVolumeMap({0.0, 1.0}, {1.0, 2.0}), std::invalid_argument);

    SimpleFluid::TabulatedVesselVolumeMap plateau({0.0, 1.0, 2.0, 3.0}, {0.0, 1.0, 1.0, 3.0});
    EXPECT_THROW(static_cast<void>(plateau.areaAt(1.5)), std::domain_error);
    EXPECT_THROW(static_cast<void>(plateau.levelForVolume(1.0)), std::domain_error);

    SimpleFluid::TabulatedVesselVolumeMap bottom_plateau({0.0, 1.0, 2.0}, {0.0, 0.0, 1.0});
    SimpleFluid::TabulatedVesselVolumeMap top_plateau({0.0, 1.0, 2.0}, {0.0, 1.0, 1.0});
    EXPECT_THROW(static_cast<void>(bottom_plateau.levelForVolume(0.0)), std::domain_error);
    EXPECT_THROW(static_cast<void>(top_plateau.levelForVolume(1.0)), std::domain_error);
}

TEST(FreeSurfaceOptionsTest, DefaultIsDisabledAndFactoryReturnsNull)
{
    SimpleFluid::Database database;
    const auto options = SimpleFluid::free_surface_options_from_database(database);
    EXPECT_FALSE(options.enabled);
    EXPECT_EQ(options.mode, SimpleFluid::FreeSurfaceMode::Fixed);
    EXPECT_EQ(SimpleFluid::make_planar_free_surface_model(options), nullptr);
}

TEST(FreeSurfaceOptionsTest, DisabledPlanarAleSelectionAllocatesNoModel)
{
    SimpleFluid::Database database;
    database.set("free_surface_model", std::string("planarALE"));
    const auto options = SimpleFluid::free_surface_options_from_database(database);
    EXPECT_FALSE(options.enabled);
    EXPECT_EQ(options.mode, SimpleFluid::FreeSurfaceMode::PlanarALE);
    EXPECT_EQ(SimpleFluid::make_planar_free_surface_model(options), nullptr);
}

TEST(FreeSurfaceOptionsTest, ParsesAndValidatesPlanarAleControls)
{
    SimpleFluid::Database database;
    database.set("free_surface_enabled", true);
    database.set("free_surface_model", std::string("planarALE"));
    database.set("free_surface_vessel_model", std::string("constantArea"));
    database.set("free_surface_bottom_elevation", 0.0);
    database.set("free_surface_top_elevation", 2.0);
    database.set("free_surface_cross_section_area", 1.0);
    database.set("free_surface_initial_liquid_volume", 1.0);
    database.set("free_surface_liquid_volume_model", std::string("cellMassInventory"));
    database.set("free_surface_ale_top_boundary", std::string("zmax"));
    database.set("free_surface_ale_deformation_start_elevation", 0.25);
    database.set("free_surface_ale_maximum_level_change", 0.2);
    database.set("free_surface_ale_gcl_absolute_tolerance", 2.0e-12);
    database.set("free_surface_ale_gcl_relative_tolerance", 3.0e-10);
    database.set("free_surface_ale_maximum_correctors", 9);
    database.set("free_surface_ale_level_absolute_tolerance", 4.0e-10);
    database.set("free_surface_ale_level_relative_tolerance", 5.0e-10);
    database.set("free_surface_ale_relaxation", 0.4);
    database.set("free_surface_ale_aitken", true);
    database.set("free_surface_ale_initial_relaxation", 0.8);
    database.set("free_surface_ale_minimum_relaxation", 0.2);
    database.set("free_surface_ale_maximum_relaxation", 0.9);

    const auto options = SimpleFluid::free_surface_options_from_database(database);
    EXPECT_EQ(options.ale.top_boundary, "zmax");
    ASSERT_TRUE(options.ale.deformation_start_elevation);
    ASSERT_TRUE(options.ale.maximum_level_change);
    EXPECT_DOUBLE_EQ(*options.ale.deformation_start_elevation, 0.25);
    EXPECT_DOUBLE_EQ(*options.ale.maximum_level_change, 0.2);
    EXPECT_DOUBLE_EQ(options.ale.gcl_absolute_tolerance, 2.0e-12);
    EXPECT_DOUBLE_EQ(options.ale.gcl_relative_tolerance, 3.0e-10);
    EXPECT_EQ(options.ale.maximum_correctors, 9);
    EXPECT_DOUBLE_EQ(options.ale.level_absolute_tolerance, 4.0e-10);
    EXPECT_DOUBLE_EQ(options.ale.level_relative_tolerance, 5.0e-10);
    EXPECT_DOUBLE_EQ(options.ale.relaxation, 0.4);
    EXPECT_TRUE(options.ale.aitken);
    EXPECT_DOUBLE_EQ(options.ale.initial_relaxation, 0.8);
    EXPECT_DOUBLE_EQ(options.ale.minimum_relaxation, 0.2);
    EXPECT_DOUBLE_EQ(options.ale.maximum_relaxation, 0.9);
    EXPECT_FALSE(SimpleFluid::FreeSurfaceALEOptions{}.aitken);
    EXPECT_DOUBLE_EQ(SimpleFluid::FreeSurfaceALEOptions{}.relaxation, 0.5);
    EXPECT_NE(SimpleFluid::make_planar_free_surface_model(options), nullptr);

    auto invalid = options;
    invalid.vessel.mode = SimpleFluid::VesselVolumeMapMode::Tabulated;
    invalid.vessel.height_table = {0.0, 2.0};
    invalid.vessel.volume_table = {0.0, 2.0};
    EXPECT_THROW(SimpleFluid::validate_free_surface_options(invalid), std::invalid_argument);
    invalid = options;
    invalid.ale.relaxation = 0.0;
    EXPECT_THROW(SimpleFluid::validate_free_surface_options(invalid), std::invalid_argument);
    for (double minimum : {0.0, 0.85, std::numeric_limits<double>::infinity()})
    {
        invalid = options;
        invalid.ale.minimum_relaxation = minimum;
        EXPECT_THROW(SimpleFluid::validate_free_surface_options(invalid), std::invalid_argument);
    }
    invalid = options;
    invalid.ale.maximum_relaxation = 1.1;
    EXPECT_THROW(SimpleFluid::validate_free_surface_options(invalid), std::invalid_argument);
    invalid = options;
    invalid.ale.initial_relaxation = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(SimpleFluid::validate_free_surface_options(invalid), std::invalid_argument);
}

TEST(FreeSurfaceOptionsTest, ParsesFlatKeysAndInitialClearLevel)
{
    SimpleFluid::Database database;
    database.set("free_surface_enabled", true);
    database.set("free_surface_model", std::string("planarVolumeBudget"));
    database.set("free_surface_vessel_model", std::string("constantArea"));
    database.set("free_surface_bottom_elevation", 1.0);
    database.set("free_surface_top_elevation", 3.0);
    database.set("free_surface_cross_section_area", 2.0);
    database.set("free_surface_total_internal_volume", 5.0);
    database.set("free_surface_initial_clear_level", 1.5);
    database.set("free_surface_overflow_policy", std::string("clampAndReport"));

    const auto options = SimpleFluid::free_surface_options_from_database(database);
    ASSERT_TRUE(options.initial_clear_level);
    EXPECT_DOUBLE_EQ(*options.initial_clear_level, 1.5);
    EXPECT_EQ(options.range_policy, SimpleFluid::FreeSurfaceRangePolicy::ClampAndReport);
    const auto initial_volume = SimpleFluid::configured_initial_liquid_volume(options);
    ASSERT_TRUE(initial_volume);
    EXPECT_DOUBLE_EQ(*initial_volume, 1.0);
    EXPECT_NE(SimpleFluid::make_planar_free_surface_model(options), nullptr);
}

TEST(FreeSurfaceOptionsTest, RequiresAnExplicitInitialLiquidInventory)
{
    auto options = enabled_constant_area_options();
    options.initial_liquid_volume.reset();
    EXPECT_THROW(SimpleFluid::validate_free_surface_options(options), std::invalid_argument);
}

TEST(FreeSurfaceOptionsTest, AcceptsCellMassInventoryOnlyWithErrorDepletion)
{
    auto options = enabled_constant_area_options();
    options.liquid_mass.mode = SimpleFluid::LiquidVolumeMode::CellMassInventory;
    EXPECT_NO_THROW(SimpleFluid::validate_free_surface_options(options));

    options.range_policy = SimpleFluid::FreeSurfaceRangePolicy::ClampAndReport;
    options.liquid_mass.depletion_policy = options.range_policy;
    EXPECT_THROW(SimpleFluid::validate_free_surface_options(options), std::invalid_argument);

    SimpleFluid::Database database;
    database.set("free_surface_enabled", true);
    database.set("free_surface_model", std::string("planarVolumeBudget"));
    database.set("free_surface_vessel_model", std::string("constantArea"));
    database.set("free_surface_bottom_elevation", 0.0);
    database.set("free_surface_top_elevation", 2.0);
    database.set("free_surface_cross_section_area", 1.0);
    database.set("free_surface_initial_liquid_volume", 1.0);
    database.set("free_surface_liquid_volume_model", std::string("cellMassInventory"));
    const auto parsed = SimpleFluid::free_surface_options_from_database(database);
    EXPECT_EQ(parsed.liquid_mass.mode, SimpleFluid::LiquidVolumeMode::CellMassInventory);
}

TEST(FreeSurfaceOptionsTest, ClampPolicyRetainsConfiguredInitialLevelRangeReport)
{
    auto options = enabled_constant_area_options();
    options.range_policy = SimpleFluid::FreeSurfaceRangePolicy::ClampAndReport;
    options.liquid_mass.depletion_policy = options.range_policy;
    options.initial_liquid_volume.reset();
    options.initial_clear_level = 2.25;
    auto model = SimpleFluid::make_planar_free_surface_model(options);
    ASSERT_NE(model, nullptr);
    const auto initial_volume = SimpleFluid::configured_initial_liquid_volume(options);
    ASSERT_TRUE(initial_volume);
    model->initialize(constant_update(*initial_volume, 0.0));

    EXPECT_DOUBLE_EQ(model->diagnostics().configured_level_overflow, 0.25);
    EXPECT_DOUBLE_EQ(model->diagnostics().configured_level_underflow, 0.0);
}

TEST(FreeSurfaceOptionsTest, RejectsAmbiguousHeadspaceInventoriesAndCapacities)
{
    {
        auto options = enabled_constant_area_options();
        options.headspace.initial_moles = {{"air", 1.0}};
        options.headspace.infer_initial_moles = false;
        EXPECT_THROW(SimpleFluid::validate_free_surface_options(options), std::invalid_argument);
    }
    {
        auto options = enabled_constant_area_options();
        options.headspace.mode = SimpleFluid::HeadspaceMode::Closed;
        options.headspace.initial_moles = {{"air", 1.0}};
        EXPECT_THROW(SimpleFluid::validate_free_surface_options(options), std::invalid_argument);
    }
    {
        auto options = enabled_constant_area_options();
        options.headspace.total_internal_volume = 3.0;
        EXPECT_THROW(SimpleFluid::validate_free_surface_options(options), std::invalid_argument);
    }
}

TEST(HeadspaceTemperatureTest, PrescribedHistoryInterpolatesAndValidates)
{
    auto options = vented_options(2.0);
    options.temperature_mode = SimpleFluid::HeadspaceTemperatureMode::Prescribed;
    options.prescribed_temperature_times = {0.0, 2.0, 5.0};
    options.prescribed_temperature_values = {300.0, 320.0, 350.0};

    EXPECT_DOUBLE_EQ(SimpleFluid::prescribed_headspace_temperature(options, 1.0), 310.0);
    EXPECT_DOUBLE_EQ(SimpleFluid::prescribed_headspace_temperature(options, 5.0), 350.0);
    EXPECT_THROW(SimpleFluid::prescribed_headspace_temperature(options, 6.0), std::out_of_range);

    options.prescribed_temperature_times = {0.0, 0.0};
    options.prescribed_temperature_values = {300.0, 310.0};
    EXPECT_THROW(SimpleFluid::prescribed_headspace_temperature(options, 0.0), std::invalid_argument);
}

TEST(VentedHeadspaceModelTest, HoldsPressureAndAccumulatesEscapedSpecies)
{
    SimpleFluid::VentedHeadspaceModel model(vented_options(4.0));
    model.initialize(1.0, 999.0);
    const auto trial = model.trialState(1.5, 999.0, {{"H2", 0.25}, {"steam", 0.5}});
    EXPECT_DOUBLE_EQ(trial.pressure, 101325.0);
    EXPECT_DOUBLE_EQ(trial.volume, 2.5);
    EXPECT_DOUBLE_EQ(trial.temperature, 293.15);
    model.commit(trial, {{"H2", 0.25}, {"steam", 0.5}});
    EXPECT_DOUBLE_EQ(model.ventedMoles().at("H2"), 0.25);
    EXPECT_DOUBLE_EQ(model.ventedMoles().at("steam"), 0.5);
    EXPECT_TRUE(model.headspaceMoles().empty());
}

TEST(ClosedIdealGasHeadspaceModelTest, MatchesAnalyticPressureAndTransfer)
{
    auto options = closed_options(3.0);
    SimpleFluid::ClosedIdealGasHeadspaceModel model(options);
    model.initialize(1.0, 300.0);
    EXPECT_NEAR(model.state().pressure, 1.0e5, 1.0e-10);
    const auto initial_moles = model.state().total_moles;

    const auto trial = model.trialState(1.5, 300.0, {{"H2", 1.0}});
    const auto expected = (initial_moles + 1.0) * options.gas_constant * 300.0 / 1.5;
    EXPECT_NEAR(trial.pressure, expected, 1.0e-10 * expected);
    model.commit(trial, {{"H2", 1.0}});
    EXPECT_DOUBLE_EQ(model.headspaceMoles().at("H2"), 1.0);
}

TEST(ClosedIdealGasHeadspaceModelTest, ExplicitInventoryMustMatchInitialThermodynamicState)
{
    auto options = closed_options(3.0);
    options.infer_initial_moles = false;
    options.initial_moles = {
        {"air", options.initial_pressure * 2.0 / (options.gas_constant * options.initial_temperature)}};
    SimpleFluid::ClosedIdealGasHeadspaceModel consistent(options);
    EXPECT_NO_THROW(consistent.initialize(1.0, options.initial_temperature));

    options.initial_moles.at("air") *= 1.1;
    SimpleFluid::ClosedIdealGasHeadspaceModel inconsistent(options);
    const auto before = inconsistent.state();
    EXPECT_THROW(inconsistent.initialize(1.0, options.initial_temperature), std::invalid_argument);
    EXPECT_TRUE(inconsistent.headspaceMoles().empty());
    EXPECT_DOUBLE_EQ(inconsistent.state().pressure, before.pressure);
    EXPECT_DOUBLE_EQ(inconsistent.state().volume, before.volume);
}

TEST(ClosedIdealGasHeadspaceModelTest, RejectsZeroHeadspace)
{
    SimpleFluid::ClosedIdealGasHeadspaceModel model(closed_options(1.0));
    EXPECT_THROW(model.initialize(1.0, 300.0), std::domain_error);
}

TEST(PlanarFreeSurfaceModelTest, VentedUpdateTracksLevelsEscapeAndGasClosure)
{
    auto map = std::make_shared<SimpleFluid::ConstantAreaVesselVolumeMap>(1.0, 3.0, 2.0);
    auto headspace = std::make_unique<SimpleFluid::VentedHeadspaceModel>(vented_options(4.0));
    SimpleFluid::PlanarFreeSurfaceModel model(map, std::move(headspace), {}, 0.01);

    auto initial = constant_update(1.0, 0.5);
    initial.gas.submerged_moles = {{"H2", 0.2}};
    initial.gas.submerged_population_moles = {{"microbubble", {{"H2", 0.15}}}, {"largeBubble", {{"H2", 0.05}}}};
    model.initialize(initial);
    auto first = model.diagnostics();
    EXPECT_DOUBLE_EQ(first.clear_level, 1.5);
    EXPECT_DOUBLE_EQ(first.pool_level, 1.75);
    EXPECT_DOUBLE_EQ(first.gas_closure_residual, 0.0);

    auto next = constant_update(1.2, 0.6);
    next.time = 0.5;
    next.time_step = 0.5;
    next.gas.submerged_moles = {{"H2", 0.1}};
    next.gas.submerged_population_moles = {{"microbubble", {{"H2", 0.075}}}, {"largeBubble", {{"H2", 0.025}}}};
    next.gas.escaped_moles_this_step = {{"H2", 0.1}};
    model.update(next);
    const auto diagnostics = model.diagnostics();
    EXPECT_DOUBLE_EQ(diagnostics.old_pool_level, 1.75);
    EXPECT_DOUBLE_EQ(diagnostics.clear_level, 1.6);
    EXPECT_DOUBLE_EQ(diagnostics.pool_level, 1.9);
    EXPECT_DOUBLE_EQ(diagnostics.time, 0.5);
    EXPECT_DOUBLE_EQ(diagnostics.time_step, 0.5);
    EXPECT_NEAR(diagnostics.clear_level_rate, 0.2, 1.0e-14);
    EXPECT_NEAR(diagnostics.pool_level_rate, 0.3, 1.0e-14);
    EXPECT_DOUBLE_EQ(diagnostics.vented_gas_moles.at("H2"), 0.1);
    EXPECT_DOUBLE_EQ(diagnostics.submerged_population_gas_moles.at("microbubble").at("H2"), 0.075);
    EXPECT_DOUBLE_EQ(model.committedEscapedMoles().at("H2"), 0.1);
    EXPECT_DOUBLE_EQ(diagnostics.gas_closure_residual, 0.0);
    EXPECT_TRUE(diagnostics.validity_warning);
    EXPECT_DOUBLE_EQ(model.headspacePressure(), 101325.0);
}

TEST(PlanarFreeSurfaceModelTest, PreviewKeepsHeadspaceAndEscapeUncommittedUntilAccepted)
{
    auto map = std::make_shared<SimpleFluid::ConstantAreaVesselVolumeMap>(0.0, 2.0, 1.0);
    auto headspace = std::make_unique<SimpleFluid::VentedHeadspaceModel>(vented_options(2.0));
    SimpleFluid::PlanarFreeSurfaceModel model(map, std::move(headspace));
    auto initial = constant_update(1.0, 0.1);
    initial.gas.submerged_moles = {{"H2", 0.2}};
    model.initialize(initial);

    auto next = constant_update(1.0, 0.05);
    next.gas.submerged_moles = {{"H2", 0.15}};
    next.gas.escaped_moles_this_step = {{"H2", 0.05}};
    const auto preview = model.previewUpdate(next);
    EXPECT_DOUBLE_EQ(preview.diagnostics().pool_volume, 1.05);
    EXPECT_TRUE(model.headspace().ventedMoles().empty());
    EXPECT_TRUE(model.committedEscapedMoles().empty());
    EXPECT_DOUBLE_EQ(model.diagnostics().pool_volume, 1.1);

    model.commitUpdate(preview);
    EXPECT_DOUBLE_EQ(model.headspace().ventedMoles().at("H2"), 0.05);
    EXPECT_DOUBLE_EQ(model.committedEscapedMoles().at("H2"), 0.05);
    EXPECT_THROW(model.commitUpdate(preview), std::logic_error);
}

TEST(PlanarFreeSurfaceModelTest, SnapshotRollbackRestoresAcceptedLedgersAndInvalidatesEveryPreview)
{
    auto map = std::make_shared<SimpleFluid::ConstantAreaVesselVolumeMap>(0.0, 2.0, 1.0);
    auto headspace = std::make_unique<SimpleFluid::VentedHeadspaceModel>(vented_options(2.0));
    SimpleFluid::PlanarFreeSurfaceModel model(map, std::move(headspace));
    auto initial = constant_update(1.0, 0.1);
    initial.gas.submerged_moles = {{"H2", 0.2}};
    model.initialize(initial);
    const auto accepted = model.snapshot();

    auto changed = constant_update(0.9, 0.05);
    changed.time = 0.5;
    changed.time_step = 0.5;
    changed.gas.submerged_moles = {{"H2", 0.15}};
    changed.gas.escaped_moles_this_step = {{"H2", 0.05}};
    const auto before_rollback = model.previewUpdate(changed);
    model.commitUpdate(before_rollback);
    EXPECT_DOUBLE_EQ(model.diagnostics().pool_volume, 0.95);
    EXPECT_DOUBLE_EQ(model.headspace().ventedMoles().at("H2"), 0.05);

    auto rejected = constant_update(0.8, 0.05);
    rejected.time = 1.0;
    rejected.time_step = 0.5;
    rejected.gas.submerged_moles = {{"H2", 0.15}};
    const auto during_rollback = model.previewUpdate(rejected);
    model.restore(accepted);

    const auto restored = model.diagnostics();
    EXPECT_DOUBLE_EQ(restored.liquid_volume, 1.0);
    EXPECT_DOUBLE_EQ(restored.submerged_bubble_volume, 0.1);
    EXPECT_DOUBLE_EQ(restored.pool_volume, 1.1);
    EXPECT_DOUBLE_EQ(restored.old_pool_level, 1.1);
    EXPECT_DOUBLE_EQ(restored.pool_level, 1.1);
    EXPECT_DOUBLE_EQ(restored.time, 0.0);
    EXPECT_TRUE(model.headspace().ventedMoles().empty());
    EXPECT_TRUE(model.committedEscapedMoles().empty());
    EXPECT_THROW(model.commitUpdate(before_rollback), std::logic_error);
    EXPECT_THROW(model.commitUpdate(during_rollback), std::logic_error);

    const auto retry = model.previewUpdate(changed);
    EXPECT_NO_THROW(model.commitUpdate(retry));
    EXPECT_DOUBLE_EQ(model.committedEscapedMoles().at("H2"), 0.05);

    auto other_headspace = std::make_unique<SimpleFluid::VentedHeadspaceModel>(vented_options(2.0));
    SimpleFluid::PlanarFreeSurfaceModel other(map, std::move(other_headspace));
    EXPECT_THROW(other.restore(accepted), std::invalid_argument);
}

TEST(PlanarFreeSurfaceModelTest, SnapshotCanRestoreUninitializedStateWithoutRevivingTokensAfterReinitialize)
{
    auto map = std::make_shared<SimpleFluid::ConstantAreaVesselVolumeMap>(0.0, 2.0, 1.0);
    auto headspace = std::make_unique<SimpleFluid::VentedHeadspaceModel>(vented_options(2.0));
    SimpleFluid::PlanarFreeSurfaceModel model(map, std::move(headspace));
    const auto uninitialized = model.snapshot();

    model.initialize(constant_update(1.0, 0.0));
    const auto stale = model.previewUpdate(constant_update(0.9, 0.0));
    model.restore(uninitialized);
    EXPECT_FALSE(model.initialized());
    EXPECT_THROW(model.commitUpdate(stale), std::logic_error);
    EXPECT_THROW(static_cast<void>(model.diagnostics()), std::logic_error);

    model.initialize(constant_update(1.0, 0.0));
    EXPECT_THROW(model.commitUpdate(stale), std::logic_error);
    const auto current = model.previewUpdate(constant_update(0.9, 0.0));
    EXPECT_NO_THROW(model.commitUpdate(current));
}

TEST(PlanarFreeSurfaceModelTest, ClampPolicyReportsOverflowWithoutHidingResidual)
{
    auto map = std::make_shared<SimpleFluid::ConstantAreaVesselVolumeMap>(
        0.0, 2.0, 1.0, SimpleFluid::FreeSurfaceRangePolicy::ClampAndReport);
    auto headspace = std::make_unique<SimpleFluid::VentedHeadspaceModel>(vented_options(2.0));
    SimpleFluid::PlanarFreeSurfaceModel model(map, std::move(headspace));
    model.initialize(constant_update(1.8, 0.5));

    const auto diagnostics = model.diagnostics();
    EXPECT_DOUBLE_EQ(diagnostics.pool_level, 2.0);
    EXPECT_NEAR(diagnostics.overflow_volume, 0.3, 1.0e-14);
    EXPECT_NEAR(diagnostics.volume_closure_residual, -0.3, 1.0e-14);
}

TEST(PlanarFreeSurfaceModelTest, ClampPolicyReportsDryoutDeficit)
{
    auto map = std::make_shared<SimpleFluid::ConstantAreaVesselVolumeMap>(
        0.0, 2.0, 1.0, SimpleFluid::FreeSurfaceRangePolicy::ClampAndReport);
    auto headspace = std::make_unique<SimpleFluid::VentedHeadspaceModel>(vented_options(2.0));
    SimpleFluid::PlanarFreeSurfaceModel model(map, std::move(headspace));
    model.initialize(constant_update(0.5, 0.0));
    model.update(constant_update(-0.2, 0.0));

    const auto diagnostics = model.diagnostics();
    EXPECT_DOUBLE_EQ(diagnostics.liquid_volume, 0.0);
    EXPECT_DOUBLE_EQ(diagnostics.pool_level, 0.0);
    EXPECT_DOUBLE_EQ(diagnostics.dryout_deficit, 0.2);
}

TEST(PlanarFreeSurfaceModelTest, ClosedClosureRaisesPressureAsPoolFalls)
{
    auto map = std::make_shared<SimpleFluid::ConstantAreaVesselVolumeMap>(0.0, 5.0, 1.0);
    auto headspace = std::make_unique<SimpleFluid::ClosedIdealGasHeadspaceModel>(closed_options(10.0));
    SimpleFluid::PlanarFreeSurfaceModel model(map, std::move(headspace));

    SimpleFluid::FreeSurfaceUpdate initial;
    initial.liquid_volume_at_pressure = [](double) { return 1.8; };
    initial.bubble_volume_at_pressure = [](double pressure) { return 2.0e4 / pressure; };
    initial.gas.submerged_moles = {{"H2", 20.0}};
    model.initialize(initial);
    const auto old = model.diagnostics();
    EXPECT_NEAR(old.headspace.pressure, 1.0e5, 1.0e-4);

    SimpleFluid::FreeSurfaceUpdate next;
    next.liquid_volume_at_pressure = [](double) { return 1.8; };
    next.bubble_volume_at_pressure = [](double pressure) { return 1.0e4 / pressure; };
    next.gas.submerged_moles = {{"H2", 10.0}};
    next.gas.escaped_moles_this_step = {{"H2", 10.0}};
    model.update(next);
    const auto diagnostics = model.diagnostics();
    EXPECT_GT(diagnostics.headspace.pressure, old.headspace.pressure);
    EXPECT_LT(diagnostics.pool_level, old.pool_level);
    EXPECT_GT(diagnostics.nonlinear_iterations, 0);
    EXPECT_LE(std::abs(diagnostics.nonlinear_residual), 1.0e-6);
    EXPECT_NEAR(diagnostics.gas_closure_residual, 0.0, 1.0e-12);
}

TEST(PlanarFreeSurfaceModelTest, ClosedClosureAcceptsRootAtPressureBound)
{
    auto map = std::make_shared<SimpleFluid::ConstantAreaVesselVolumeMap>(0.0, 2.0, 1.0);
    auto headspace = std::make_unique<SimpleFluid::ClosedIdealGasHeadspaceModel>(closed_options(3.0));
    SimpleFluid::FreeSurfaceCouplingOptions coupling;
    coupling.minimum_absolute_pressure = 1.0e5;
    coupling.maximum_absolute_pressure = 2.0e5;
    SimpleFluid::PlanarFreeSurfaceModel model(map, std::move(headspace), coupling);

    model.initialize(constant_update(1.0, 0.0));
    EXPECT_NEAR(model.diagnostics().headspace.pressure, 1.0e5, 1.0e-10);
    EXPECT_EQ(model.diagnostics().nonlinear_iterations, 0);
}

TEST(PlanarFreeSurfaceModelTest, ClosedClosureHonorsCallbackPressureDomain)
{
    auto map = std::make_shared<SimpleFluid::ConstantAreaVesselVolumeMap>(0.0, 2.0, 1.0);
    auto headspace = std::make_unique<SimpleFluid::ClosedIdealGasHeadspaceModel>(closed_options(3.0));
    SimpleFluid::PlanarFreeSurfaceModel model(map, std::move(headspace));
    auto update = constant_update(1.0, 0.0);
    update.minimum_valid_absolute_pressure = 9.0e4;
    update.bubble_volume_at_pressure = [](double pressure)
    {
        if (pressure < 9.0e4)
        {
            throw std::domain_error("pressure below callback domain");
        }
        return 0.0;
    };

    EXPECT_NO_THROW(model.initialize(update));
    EXPECT_NEAR(model.diagnostics().headspace.pressure, 1.0e5, 1.0e-10);
}

TEST(PlanarFreeSurfaceModelTest, ClosedClosureKeepsAcceptedPressureConsistentWithVolumeCallbacks)
{
    auto map = std::make_shared<SimpleFluid::ConstantAreaVesselVolumeMap>(0.0, 3.0, 1.0);
    auto headspace = std::make_unique<SimpleFluid::ClosedIdealGasHeadspaceModel>(closed_options(4.0));
    SimpleFluid::FreeSurfaceCouplingOptions coupling;
    coupling.absolute_tolerance = 1.0e6; // Deliberately looser than the EOS consistency gate.
    coupling.relative_tolerance = 0.0;
    SimpleFluid::PlanarFreeSurfaceModel model(map, std::move(headspace), coupling);
    double bubble_evaluation_pressure = 0.0;
    SimpleFluid::FreeSurfaceUpdate update;
    update.liquid_volume_at_pressure = [](double) { return 1.0; };
    update.bubble_volume_at_pressure = [&bubble_evaluation_pressure](double pressure)
    {
        bubble_evaluation_pressure = pressure;
        return 2.0e4 / pressure;
    };

    model.initialize(update);
    const auto diagnostics = model.diagnostics();
    EXPECT_NEAR(diagnostics.headspace.pressure, bubble_evaluation_pressure, 2.0e-5);
    EXPECT_LE(std::abs(diagnostics.nonlinear_residual), 2.0e-5);
}

TEST(PlanarFreeSurfaceModelTest, GasClosureMismatchRejectsAcceptedUpdate)
{
    auto map = std::make_shared<SimpleFluid::ConstantAreaVesselVolumeMap>(0.0, 2.0, 1.0);
    auto headspace = std::make_unique<SimpleFluid::VentedHeadspaceModel>(vented_options(2.0));
    SimpleFluid::PlanarFreeSurfaceModel model(map, std::move(headspace));
    auto initial = constant_update(1.0, 0.0);
    initial.gas.submerged_moles = {{"H2", 1.0}};
    model.initialize(initial);

    auto inconsistent = constant_update(1.0, 0.0);
    inconsistent.gas.submerged_moles = {{"H2", 0.5}};
    EXPECT_THROW(model.update(inconsistent), std::runtime_error);
    EXPECT_TRUE(model.headspace().ventedMoles().empty());
    EXPECT_TRUE(model.committedEscapedMoles().empty());
}

TEST(PlanarFreeSurfaceModelTest, FailedInitializationRestoresHeadspaceState)
{
    auto map = std::make_shared<SimpleFluid::ConstantAreaVesselVolumeMap>(0.0, 2.0, 1.0);
    auto headspace = std::make_unique<SimpleFluid::VentedHeadspaceModel>(vented_options(2.0));
    SimpleFluid::PlanarFreeSurfaceModel model(map, std::move(headspace));
    const auto before = model.headspace().state();
    auto inconsistent = constant_update(1.0, 0.0);
    inconsistent.gas.initial_moles = {{"H2", 1.0}};
    inconsistent.gas.submerged_moles = {{"H2", 0.5}};

    EXPECT_THROW(model.initialize(inconsistent), std::runtime_error);
    EXPECT_FALSE(model.initialized());
    EXPECT_TRUE(model.headspace().ventedMoles().empty());
    EXPECT_DOUBLE_EQ(model.headspace().state().pressure, before.pressure);
    EXPECT_DOUBLE_EQ(model.headspace().state().volume, before.volume);
}

TEST(PlanarFreeSurfaceModelTest, ReportsClosedNonlinearConvergenceFailure)
{
    auto map = std::make_shared<SimpleFluid::ConstantAreaVesselVolumeMap>(0.0, 2.0, 1.0);
    auto headspace = std::make_unique<SimpleFluid::ClosedIdealGasHeadspaceModel>(closed_options(3.0));
    SimpleFluid::FreeSurfaceCouplingOptions coupling;
    coupling.maximum_correctors = 1;
    coupling.absolute_tolerance = 1.0e-30;
    coupling.relative_tolerance = 0.0;
    SimpleFluid::PlanarFreeSurfaceModel model(map, std::move(headspace), coupling);

    try
    {
        model.initialize(constant_update(1.0, 0.0));
        FAIL() << "Expected the one-corrector closed solve to fail.";
    }
    catch (const std::runtime_error& error)
    {
        EXPECT_NE(std::string(error.what()).find("failed to converge after 1 correctors"), std::string::npos);
    }
}

TEST(LiquidMassInventoryTest, LargeCartesianReferenceDoesNotInventVolumeSource)
{
    using NativeMesh = SimpleFluid::MeshHandle<Pack>;
    SimpleFluid::ArrReal x, y, z;
    for (int i = 0; i <= 10; ++i)
    {
        x.push_back(i);
        y.push_back(i);
    }
    for (int i = 0; i <= 80; ++i)
        z.push_back(i / 8.0);
    auto native = std::make_shared<NativeMesh::Cartesian>(SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{x, y, z}});
    auto mesh = std::make_shared<NativeMesh>(std::move(native));
    SimpleFluid::LiquidMassInventoryOptions options;
    options.mode = SimpleFluid::LiquidVolumeMode::CellMassInventory;
    SimpleFluid::LiquidMassInventory<Pack, NativeMesh> inventory(mesh, options);
    constexpr double density = 996.558076096375;
    inventory.initialize(1000.0, [density](auto) { return density; });
    EXPECT_NEAR(inventory.totalMass(), density * 1000, 1e-9);
    EXPECT_NEAR(inventory.liquidVolume(), 1000, 2e-12);
    const double warm_density = density / 1.000026;
    inventory.updatePureLiquidDensity([&](auto) { return warm_density; });
    EXPECT_NEAR(inventory.liquidVolume(), 1000 * density / warm_density, 2e-12);
    typename decltype(inventory)::face_flux_field_type flux(mesh, 0.0, "stationary");
    const auto preview = inventory.previewCellwiseAdvance(1.0, flux);
    EXPECT_NEAR(preview.diagnostics().liquid_volume, inventory.liquidVolume(), 2e-12);
    EXPECT_NEAR(preview.diagnostics().step_mass_balance_residual, 0, 1e-9);
}

TEST(LiquidMassInventoryTest, PureDensityControlsVolumeAndPhaseChangeOnce)
{
    auto mesh = SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_single_hex_database());
    SimpleFluid::LiquidMassInventory<Pack> inventory(mesh);
    inventory.initialize(1.0, [](Pack::local_ordinal_type) { return 1000.0; });
    EXPECT_DOUBLE_EQ(inventory.totalMass(), 1000.0);
    EXPECT_DOUBLE_EQ(inventory.liquidVolume(), 1.0);
    EXPECT_EQ(inventory.rhoLiquid().name(), "rhoLiquid");

    inventory.updatePureLiquidDensity([](Pack::local_ordinal_type) { return 800.0; });
    EXPECT_DOUBLE_EQ(inventory.liquidVolume(), 1.25);
    inventory.updatePhaseChange(100.0);
    const auto diagnostics = inventory.diagnostics();
    EXPECT_DOUBLE_EQ(diagnostics.total_mass, 900.0);
    EXPECT_DOUBLE_EQ(diagnostics.cumulative_evaporated_mass, 100.0);
    EXPECT_DOUBLE_EQ(diagnostics.liquid_volume, 1.125);
    EXPECT_DOUBLE_EQ(diagnostics.mass_balance_residual, 0.0);
}

TEST(LiquidMassInventoryTest, CompiledDensityOperationsBorrowMoveOnlyCallbacks)
{
    auto mesh = SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_single_hex_database());
    SimpleFluid::LiquidMassInventory<Pack> inventory(mesh);
    auto density = [value = std::make_unique<double>(1000.0)](Pack::local_ordinal_type) mutable
    {
        const auto result = *value;
        *value -= 200.0;
        return result;
    };
    inventory.initialize(1.0, density);
    EXPECT_DOUBLE_EQ(inventory.totalMass(), 1000.0);
    inventory.updatePureLiquidDensity(density);
    EXPECT_DOUBLE_EQ(inventory.liquidVolume(), 1.25);
    EXPECT_DOUBLE_EQ(density(0), 600.0);
}

TEST(LiquidMassInventoryTest, PhaseChangePreviewDoesNotMutateUntilCommitted)
{
    auto mesh = SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_single_hex_database());
    SimpleFluid::LiquidMassInventory<Pack> inventory(mesh);
    inventory.initialize(1.0, [](Pack::local_ordinal_type) { return 1000.0; });

    const auto preview = inventory.previewPhaseChange(125.0, 25.0);
    const auto& diagnostics = preview.diagnostics();
    EXPECT_DOUBLE_EQ(inventory.totalMass(), 1000.0);
    EXPECT_DOUBLE_EQ(diagnostics.total_mass, 900.0);
    EXPECT_DOUBLE_EQ(diagnostics.liquid_volume, 0.9);
    inventory.commitPhaseChange(preview);
    EXPECT_DOUBLE_EQ(inventory.totalMass(), 900.0);
    EXPECT_DOUBLE_EQ(inventory.diagnostics().mass_balance_residual, 0.0);
    EXPECT_THROW(inventory.commitPhaseChange(preview), std::logic_error);
}

TEST(LiquidMassInventoryTest, DensityChangeInvalidatesGlobalPhaseChangePreview)
{
    auto mesh = SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_single_hex_database());
    SimpleFluid::LiquidMassInventory<Pack> inventory(mesh);
    inventory.initialize(1.0, [](Pack::local_ordinal_type) { return 1000.0; });

    const auto stale = inventory.previewPhaseChange(100.0);
    inventory.updatePureLiquidDensity([](Pack::local_ordinal_type) { return 500.0; });

    EXPECT_THROW(inventory.commitPhaseChange(stale), std::logic_error);
    EXPECT_DOUBLE_EQ(inventory.totalMass(), 1000.0);
    EXPECT_DOUBLE_EQ(inventory.liquidVolume(), 2.0);

    const auto current = inventory.previewPhaseChange(100.0);
    EXPECT_NO_THROW(inventory.commitPhaseChange(current));
    EXPECT_DOUBLE_EQ(inventory.totalMass(), 900.0);
    EXPECT_DOUBLE_EQ(inventory.liquidVolume(), 1.8);
}

TEST(LiquidMassInventoryTest, SnapshotRestoresDensityInventoryDiagnosticsAndGeneration)
{
    auto mesh = SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_single_hex_database());
    SimpleFluid::LiquidMassInventory<Pack> inventory(mesh);
    inventory.initialize(1.0, [](Pack::local_ordinal_type) { return 1000.0; });
    const auto accepted = inventory.snapshot();

    inventory.updatePureLiquidDensity([](Pack::local_ordinal_type) { return 500.0; });
    const auto changed = inventory.previewPhaseChange(100.0);
    inventory.commitPhaseChange(changed);
    ASSERT_NE(inventory.totalMass(), 1000.0);
    ASSERT_NE(inventory.liquidVolume(), 1.0);
    const auto rejected = inventory.previewPhaseChange(50.0);

    inventory.restore(accepted);
    EXPECT_DOUBLE_EQ(inventory.totalMass(), 1000.0);
    EXPECT_DOUBLE_EQ(inventory.liquidVolume(), 1.0);
    EXPECT_DOUBLE_EQ(inventory.rhoLiquid().value(0), 1000.0);
    EXPECT_DOUBLE_EQ(inventory.cellMassInventory().value(0), 1000.0);
    EXPECT_THROW(inventory.commitPhaseChange(rejected), std::logic_error);
    const auto retry = inventory.previewPhaseChange(100.0);
    EXPECT_NO_THROW(inventory.commitPhaseChange(retry));
    EXPECT_DOUBLE_EQ(inventory.totalMass(), 900.0);
}

TEST(LiquidMassInventoryTest, NonuniformDensityUsesFixedMassWeights)
{
    auto mesh = SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_two_hex_database());
    SimpleFluid::LiquidMassInventory<Pack> inventory(mesh);
    inventory.initialize(2.0, [](Pack::local_ordinal_type cell) { return cell == 0 ? 1000.0 : 500.0; });
    EXPECT_DOUBLE_EQ(inventory.totalMass(), 1500.0);
    EXPECT_DOUBLE_EQ(inventory.liquidVolume(), 2.0);

    inventory.updatePureLiquidDensity([](Pack::local_ordinal_type cell) { return cell == 0 ? 800.0 : 400.0; });
    EXPECT_NEAR(inventory.liquidVolume(), 2.5, 1.0e-14);
}

TEST(LiquidMassInventoryTest, VoidOnlyChangeCannotAlterLiquidMaterialVolume)
{
    auto mesh = SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_single_hex_database());
    SimpleFluid::LiquidMassInventory<Pack> inventory(mesh);
    inventory.initialize(1.0, [](Pack::local_ordinal_type) { return 1000.0; });
    const auto before = inventory.liquidVolume();
    double unrelated_void_fraction = 0.0;
    unrelated_void_fraction = 0.75;
    inventory.updatePureLiquidDensity(
        [unrelated_void_fraction](Pack::local_ordinal_type)
        {
            static_cast<void>(unrelated_void_fraction);
            return 1000.0;
        });
    EXPECT_DOUBLE_EQ(inventory.liquidVolume(), before);
}

TEST(LiquidMassInventoryTest, ClampPolicyReportsMassDryout)
{
    auto mesh = SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_single_hex_database());
    SimpleFluid::LiquidMassInventoryOptions options;
    options.initial_liquid_mass = 10.0;
    options.depletion_policy = SimpleFluid::FreeSurfaceRangePolicy::ClampAndReport;
    SimpleFluid::LiquidMassInventory<Pack> inventory(mesh, options);
    inventory.initialize(0.01, [](Pack::local_ordinal_type) { return 1000.0; });
    inventory.updatePhaseChange(12.0);
    const auto diagnostics = inventory.diagnostics();
    EXPECT_DOUBLE_EQ(diagnostics.total_mass, 0.0);
    EXPECT_DOUBLE_EQ(diagnostics.cumulative_evaporated_mass, 10.0);
    EXPECT_DOUBLE_EQ(diagnostics.dryout_mass_deficit, 2.0);
    EXPECT_DOUBLE_EQ(diagnostics.mass_balance_residual, 0.0);
}

TEST(LiquidMassInventoryTest, CellwisePhaseChangeIsTransactionalAndSpatiallyResolved)
{
    using Inventory = SimpleFluid::LiquidMassInventory<Pack>;
    auto mesh = SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_two_hex_database());
    SimpleFluid::LiquidMassInventoryOptions options;
    options.mode = SimpleFluid::LiquidVolumeMode::CellMassInventory;
    Inventory inventory(mesh, options);
    inventory.initialize(2.0, [](Pack::local_ordinal_type) { return 100.0; });
    EXPECT_EQ(inventory.mode(), SimpleFluid::LiquidVolumeMode::CellMassInventory);
    EXPECT_EQ(inventory.cellMassInventory().name(), "liquidMassInventory");

    Inventory::face_flux_field_type flux(mesh, 0.0, "liquidMassFlux");
    Inventory::field_type evaporation(mesh, 0.0, "evaporationMassRate");
    Inventory::field_type condensation(mesh, 0.0, "condensationMassRate");
    evaporation.set_owned_value(0, 10.0);
    condensation.set_owned_value(1, 4.0);
    evaporation.sync_ghosts();
    condensation.sync_ghosts();

    const auto before_0 = inventory.cellMassInventory().value(0);
    const auto before_1 = inventory.cellMassInventory().value(1);
    const auto preview = inventory.previewCellwiseAdvance(0.5, flux, &evaporation, &condensation);
    ASSERT_TRUE(preview.transportStatistics().has_value());
    EXPECT_TRUE(preview.transportStatistics()->converged);
    EXPECT_DOUBLE_EQ(inventory.cellMassInventory().value(0), before_0);
    EXPECT_DOUBLE_EQ(inventory.cellMassInventory().value(1), before_1);
    EXPECT_NEAR(preview.diagnostics().total_mass, 197.0, 1.0e-10);
    EXPECT_NEAR(preview.diagnostics().cumulative_evaporated_mass, 5.0, 1.0e-12);
    EXPECT_NEAR(preview.diagnostics().cumulative_condensed_mass, 2.0, 1.0e-12);
    EXPECT_NEAR(preview.diagnostics().liquid_volume, 1.97, 1.0e-12);
    EXPECT_NEAR(preview.diagnostics().step_mass_balance_residual, 0.0, 1.0e-10);

    inventory.commitPhaseChange(preview);
    EXPECT_NEAR(inventory.cellMassInventory().value(0), 95.0, 1.0e-10);
    EXPECT_NEAR(inventory.cellMassInventory().value(1), 102.0, 1.0e-10);
    EXPECT_NEAR(inventory.totalMass(), 197.0, 1.0e-10);
    EXPECT_THROW(inventory.commitPhaseChange(preview), std::logic_error);
}

TEST(LiquidMassInventoryTest, LiveCellwisePreviewExposesTrialFieldAndRollbackInvalidatesIt)
{
    using Inventory = SimpleFluid::LiquidMassInventory<Pack>;
    auto mesh = SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_single_hex_database());
    SimpleFluid::LiquidMassInventoryOptions options;
    options.mode = SimpleFluid::LiquidVolumeMode::CellMassInventory;
    Inventory inventory(mesh, options);
    inventory.initialize(1.0, [](Pack::local_ordinal_type) { return 1000.0; });
    const auto accepted = inventory.snapshot();

    Inventory::face_flux_field_type flux(mesh, 0.0, "liquidMassFlux");
    Inventory::field_type evaporation(mesh, 10.0, "evaporationMassRate");
    const auto rejected = inventory.previewCellwiseAdvance(0.1, flux, &evaporation);
    EXPECT_DOUBLE_EQ(inventory.cellMassInventory().value(0), 1000.0);
    EXPECT_NEAR(inventory.trialCellMassInventory(rejected).value(0), 999.0, 1.0e-10);

    inventory.restore(accepted);
    EXPECT_DOUBLE_EQ(inventory.cellMassInventory().value(0), 1000.0);
    EXPECT_THROW(static_cast<void>(inventory.trialCellMassInventory(rejected)), std::logic_error);
    EXPECT_THROW(inventory.commitPhaseChange(rejected), std::logic_error);

    const auto current = inventory.previewCellwiseAdvance(0.1, flux, &evaporation);
    EXPECT_NEAR(inventory.trialCellMassInventory(current).value(0), 999.0, 1.0e-10);

    Inventory other(mesh, options);
    other.initialize(1.0, [](Pack::local_ordinal_type) { return 1000.0; });
    EXPECT_THROW(static_cast<void>(other.trialCellMassInventory(current)), std::logic_error);

    inventory.commitPhaseChange(current);
    EXPECT_THROW(static_cast<void>(inventory.trialCellMassInventory(current)), std::logic_error);
    EXPECT_NEAR(inventory.cellMassInventory().value(0), 999.0, 1.0e-10);
}

TEST(LiquidMassInventoryTest, TrialFieldAccessorRejectsGlobalInventoryPreview)
{
    using Inventory = SimpleFluid::LiquidMassInventory<Pack>;
    auto mesh = SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_single_hex_database());
    Inventory inventory(mesh);
    inventory.initialize(1.0, [](Pack::local_ordinal_type) { return 1000.0; });
    const auto global_preview = inventory.previewPhaseChange(1.0);
    EXPECT_THROW(static_cast<void>(inventory.trialCellMassInventory(global_preview)), std::logic_error);
}

TEST(LiquidMassInventoryTest, CellwiseInternalAdvectionRedistributesButConservesMass)
{
    using Inventory = SimpleFluid::LiquidMassInventory<Pack>;
    auto mesh = SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_two_hex_database());
    SimpleFluid::LiquidMassInventoryOptions options;
    options.mode = SimpleFluid::LiquidVolumeMode::CellMassInventory;
    Inventory inventory(mesh, options);
    inventory.initialize(2.0, [](Pack::local_ordinal_type cell) { return cell == 0 ? 200.0 : 100.0; });
    inventory.updatePureLiquidDensity([](Pack::local_ordinal_type) { return 100.0; });

    Inventory::face_flux_field_type flux(mesh, 0.0, "liquidMassFlux");
    Pack::local_ordinal_type interior_face = -1;
    for (size_t face = 0; face < mesh->num_faces(); ++face)
    {
        const auto face_lid = static_cast<Pack::local_ordinal_type>(face);
        if (mesh->is_interior_face(face_lid) && flux.is_owned_face(face_lid))
        {
            interior_face = face_lid;
            break;
        }
    }
    ASSERT_GE(interior_face, 0);
    flux.set_value(interior_face, 0.2);
    const auto old_owner = inventory.cellMassInventory().value(mesh->owner_cell(interior_face));
    const auto old_neighbor = inventory.cellMassInventory().value(mesh->neighbor_cell(interior_face));

    const auto preview = inventory.previewCellwiseAdvance(0.5, flux);
    EXPECT_NEAR(preview.diagnostics().total_mass, 300.0, 1.0e-8);
    EXPECT_NEAR(preview.diagnostics().liquid_volume, 3.0, 1.0e-10);
    inventory.commitPhaseChange(preview);
    EXPECT_LT(inventory.cellMassInventory().value(mesh->owner_cell(interior_face)), old_owner);
    EXPECT_GT(inventory.cellMassInventory().value(mesh->neighbor_cell(interior_face)), old_neighbor);
    EXPECT_NEAR(inventory.totalMass(), 300.0, 1.0e-8);
}

TEST(LiquidMassInventoryTest, CellwiseBiCGStabGaussSeidelConservesMass)
{
    using Inventory = SimpleFluid::LiquidMassInventory<Pack>;
    auto mesh = SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_two_hex_database());
    SimpleFluid::LiquidMassInventoryOptions options;
    options.mode = SimpleFluid::LiquidVolumeMode::CellMassInventory;
    Inventory::face_flux_field_type flux(mesh, 0.0, "liquidMassFlux");
    Pack::local_ordinal_type interior_face = -1;
    for (const auto face : flux.owned_face_ids())
    {
        if (mesh->is_interior_face(face))
        {
            interior_face = face;
            flux.set_value(face, 0.2);
        }
    }
    ASSERT_GE(interior_face, 0);
    for (const auto preconditioner : {SimpleFluid::LinearPreconditioner::GaussSeidel,
             SimpleFluid::LinearPreconditioner::SymmetricGaussSeidel})
    {
        Inventory inventory(mesh, options);
        inventory.initialize(2.0, [](Pack::local_ordinal_type cell) { return cell == 0 ? 200.0 : 100.0; });
        inventory.updatePureLiquidDensity([](Pack::local_ordinal_type) { return 100.0; });
        const auto owner = mesh->owner_cell(interior_face);
        const auto neighbor = mesh->neighbor_cell(interior_face);
        const auto old_owner = inventory.cellMassInventory().value(owner);
        const auto old_neighbor = inventory.cellMassInventory().value(neighbor);
        SimpleFluid::LinearSolverOptions linear;
        linear.backend = SimpleFluid::LinearSolverBackend::BiCGStab;
        linear.preconditioner = preconditioner;
        const auto preview = inventory.previewCellwiseAdvance(0.5, flux, nullptr, nullptr, linear);
        ASSERT_TRUE(preview.transportStatistics().has_value());
        EXPECT_TRUE(preview.transportStatistics()->converged);
        EXPECT_GT(preview.transportStatistics()->iterations, 0);
        EXPECT_LE(preview.transportStatistics()->achieved_tolerance, linear.tolerance);
        EXPECT_NEAR(preview.diagnostics().total_mass, 300.0, 1.0e-8);
        EXPECT_DOUBLE_EQ(inventory.cellMassInventory().value(owner), old_owner);
        inventory.commitPhaseChange(preview);
        EXPECT_LT(inventory.cellMassInventory().value(owner), old_owner);
        EXPECT_GT(inventory.cellMassInventory().value(neighbor), old_neighbor);
        EXPECT_NEAR(inventory.totalMass(), 300.0, 1.0e-8);
    }
}

TEST(LiquidMassInventoryTest, CellwiseDryoutAndBoundaryFluxRejectWithoutCommit)
{
    using Inventory = SimpleFluid::LiquidMassInventory<Pack>;
    auto mesh = SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_single_hex_database());
    SimpleFluid::LiquidMassInventoryOptions options;
    options.mode = SimpleFluid::LiquidVolumeMode::CellMassInventory;
    Inventory inventory(mesh, options);
    inventory.initialize(1.0, [](Pack::local_ordinal_type) { return 10.0; });
    Inventory::face_flux_field_type flux(mesh, 0.0, "liquidMassFlux");
    Inventory::field_type evaporation(mesh, 20.0, "evaporationMassRate");
    const auto mass_before = inventory.totalMass();
    EXPECT_THROW(static_cast<void>(inventory.previewCellwiseAdvance(1.0, flux, &evaporation)), std::out_of_range);
    EXPECT_DOUBLE_EQ(inventory.totalMass(), mass_before);
    EXPECT_DOUBLE_EQ(inventory.cellMassInventory().value(0), 10.0);

    ASSERT_FALSE(flux.owned_face_ids().empty());
    flux.set_value(flux.owned_face_ids().front(), 1.0e-3);
    EXPECT_THROW(static_cast<void>(inventory.previewCellwiseAdvance(0.1, flux)), std::invalid_argument);
    EXPECT_DOUBLE_EQ(inventory.totalMass(), mass_before);

    flux.put_scalar(0.0);
    SimpleFluid::LinearSolverOptions cg_options;
    cg_options.backend = SimpleFluid::LinearSolverBackend::Cg;
    EXPECT_THROW(static_cast<void>(inventory.previewCellwiseAdvance(0.1, flux, nullptr, nullptr, cg_options)),
        std::invalid_argument);
    for (const auto preconditioner : {SimpleFluid::LinearPreconditioner::DIC,
             static_cast<SimpleFluid::LinearPreconditioner>(-1),
             static_cast<SimpleFluid::LinearPreconditioner>(100)})
    {
        SimpleFluid::LinearSolverOptions invalid;
        invalid.preconditioner = preconditioner;
        EXPECT_THROW(static_cast<void>(inventory.previewCellwiseAdvance(0.1, flux, nullptr, nullptr, invalid)),
            std::invalid_argument);
        EXPECT_DOUBLE_EQ(inventory.totalMass(), mass_before);
    }
}

TEST(LiquidMassInventoryTest, NewCellwisePreviewInvalidatesOlderTrialToken)
{
    using Inventory = SimpleFluid::LiquidMassInventory<Pack>;
    auto mesh = SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_single_hex_database());
    SimpleFluid::LiquidMassInventoryOptions options;
    options.mode = SimpleFluid::LiquidVolumeMode::CellMassInventory;
    Inventory inventory(mesh, options);
    inventory.initialize(1.0, [](Pack::local_ordinal_type) { return 1000.0; });
    Inventory::face_flux_field_type flux(mesh, 0.0, "liquidMassFlux");

    const auto first = inventory.previewCellwiseAdvance(0.1, flux);
    const auto second = inventory.previewCellwiseAdvance(0.1, flux);
    EXPECT_THROW(static_cast<void>(inventory.trialCellMassInventory(first)), std::logic_error);
    EXPECT_NO_THROW(static_cast<void>(inventory.trialCellMassInventory(second)));
    EXPECT_THROW(inventory.commitPhaseChange(first), std::logic_error);
    EXPECT_NO_THROW(inventory.commitPhaseChange(second));
}

TEST(LiquidMassInventoryTest, DensityChangeInvalidatesCellwiseTransportPreview)
{
    using Inventory = SimpleFluid::LiquidMassInventory<Pack>;
    auto mesh = SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_two_hex_database());
    SimpleFluid::LiquidMassInventoryOptions options;
    options.mode = SimpleFluid::LiquidVolumeMode::CellMassInventory;
    Inventory inventory(mesh, options);
    inventory.initialize(2.0, [](Pack::local_ordinal_type) { return 100.0; });
    Inventory::face_flux_field_type flux(mesh, 0.0, "liquidMassFlux");

    const auto stale = inventory.previewCellwiseAdvance(0.1, flux);
    inventory.updatePureLiquidDensity([](Pack::local_ordinal_type) { return 50.0; });

    EXPECT_THROW(inventory.commitPhaseChange(stale), std::logic_error);
    EXPECT_DOUBLE_EQ(inventory.totalMass(), 200.0);
    EXPECT_DOUBLE_EQ(inventory.liquidVolume(), 4.0);
    EXPECT_DOUBLE_EQ(inventory.cellMassInventory().value(0), 100.0);
    EXPECT_DOUBLE_EQ(inventory.cellMassInventory().value(1), 100.0);

    const auto current = inventory.previewCellwiseAdvance(0.1, flux);
    EXPECT_NO_THROW(inventory.commitPhaseChange(current));
    EXPECT_NEAR(inventory.liquidVolume(), 4.0, 1.0e-12);
}

TEST(LiquidMassInventoryTest, DensityRefreshMatchesARepeatedTransportSolveWithSources)
{
    using Inventory = SimpleFluid::LiquidMassInventory<Pack>;
    auto mesh = SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_two_hex_database());
    SimpleFluid::LiquidMassInventoryOptions options;
    options.mode = SimpleFluid::LiquidVolumeMode::CellMassInventory;
    Inventory cached(mesh, options), reference(mesh, options);
    const auto initial = [](Pack::local_ordinal_type cell) { return cell == 0 ? 200.0 : 100.0; };
    const auto updated = [](Pack::local_ordinal_type cell) { return cell == 0 ? 75.0 : 125.0; };
    cached.initialize(2.0, initial);
    reference.initialize(2.0, initial);
    const auto snapshot = cached.snapshot();
    Inventory::face_flux_field_type flux(mesh, 0.0, "densityRefreshFlux");
    for (const auto face : flux.owned_face_ids())
        if (mesh->is_interior_face(face)) flux.set_value(face, .2);
    Inventory::field_type evaporation(mesh, 2.0, "densityRefreshEvaporation");
    Inventory::field_type condensation(mesh, .5, "densityRefreshCondensation");
    const auto first = cached.previewCellwiseAdvance(.1, flux, &evaporation, &condensation);
    static_cast<void>(reference.previewCellwiseAdvance(.1, flux, &evaporation, &condensation));
    reference.updatePureLiquidDensity(updated);
    const auto full = reference.previewCellwiseAdvance(.1, flux, &evaporation, &condensation);
    const auto refreshed = cached.refreshCellwiseDensity(first, updated);
    EXPECT_FALSE(refreshed.transportStatistics().has_value());
    EXPECT_DOUBLE_EQ(cached.totalMass(), 300.0);
    EXPECT_NEAR(refreshed.diagnostics().total_mass, full.diagnostics().total_mass, 1.e-12);
    EXPECT_NEAR(refreshed.diagnostics().liquid_volume, full.diagnostics().liquid_volume, 1.e-12);
    EXPECT_DOUBLE_EQ(refreshed.diagnostics().cumulative_evaporated_mass, full.diagnostics().cumulative_evaporated_mass);
    EXPECT_DOUBLE_EQ(refreshed.diagnostics().cumulative_condensed_mass, full.diagnostics().cumulative_condensed_mass);
    for (size_t i = 0; i < mesh->num_owned_cells(); ++i)
        EXPECT_NEAR(cached.trialCellMassInventory(refreshed).value(i), reference.trialCellMassInventory(full).value(i), 1.e-12);
    EXPECT_THROW(cached.commitPhaseChange(first), std::logic_error);
    EXPECT_THROW(static_cast<void>(cached.refreshCellwiseDensity(first, updated)), std::logic_error);
    EXPECT_THROW(static_cast<void>(reference.refreshCellwiseDensity(refreshed, updated)), std::logic_error);
    cached.commitPhaseChange(refreshed);
    EXPECT_THROW(static_cast<void>(cached.refreshCellwiseDensity(refreshed, updated)), std::logic_error);
    cached.restore(snapshot);
    EXPECT_THROW(static_cast<void>(cached.refreshCellwiseDensity(refreshed, updated)), std::logic_error);
    const auto next = cached.previewCellwiseAdvance(.1, flux);
    cached.updatePureLiquidDensity(updated);
    EXPECT_THROW(static_cast<void>(cached.refreshCellwiseDensity(next, updated)), std::logic_error);
}

TEST(LiquidMassInventoryTest, DensityRefreshPreservesAleVolumesAndRejectsEndedOrChangedGeometry)
{
    using Handle = SimpleFluid::MeshHandle<Pack>;
    using Inventory = SimpleFluid::LiquidMassInventory<Pack, Handle>;
    auto geometry = std::make_shared<SimpleFluid::Meshes::OrthogonalCartesian3D>(
        SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{{0., 1.}, {0., 1.}, {0., .5, 1.}}});
    auto mesh = std::make_shared<Handle>(std::move(geometry));
    SimpleFluid::LiquidMassInventoryOptions options;
    options.mode = SimpleFluid::LiquidVolumeMode::CellMassInventory;
    Inventory cached(mesh, options), reference(mesh, options);
    const auto rho = [](Pack::local_ordinal_type) { return 1000.; };
    cached.initialize(1., rho);
    reference.initialize(1., rho);
    Inventory::face_flux_field_type flux(mesh, 0., "aleDensityRefreshFlux");
    const auto fixed = cached.previewCellwiseAdvance(.1, flux);
    SimpleFluid::PlanarALEMeshMotion<Pack> motion(mesh);
    motion.begin_trial(1.2, .1);
    EXPECT_THROW(static_cast<void>(cached.refreshCellwiseDensity(fixed, rho)), std::logic_error);
    const auto ale = SimpleFluid::FVM::make_ale_control_volume_state(*mesh, motion);
    const auto first = cached.previewCellwiseAdvance(.1, flux, nullptr, nullptr, {}, &ale);
    const auto updated = [](Pack::local_ordinal_type) { return 800.; };
    reference.updatePureLiquidDensity(updated);
    const auto full = reference.previewCellwiseAdvance(.1, flux, nullptr, nullptr, {}, &ale);
    const auto refreshed = cached.refreshCellwiseDensity(first, updated);
    EXPECT_NEAR(refreshed.diagnostics().liquid_volume, 1.25, 1.e-12);
    EXPECT_NEAR(refreshed.diagnostics().liquid_volume, full.diagnostics().liquid_volume, 1.e-12);
    motion.accept_trial();
    EXPECT_THROW(static_cast<void>(cached.refreshCellwiseDensity(refreshed, updated)), std::exception);
}

TEST(LiquidMassInventoryTest, LooseLinearToleranceCannotRelaxPhysicalMassClosure)
{
    using Inventory = SimpleFluid::LiquidMassInventory<Pack>;
    auto mesh = SimpleFluid::test::build_mesh<Pack>(SimpleFluid::test::make_two_hex_database());
    SimpleFluid::LiquidMassInventoryOptions options;
    options.mode = SimpleFluid::LiquidVolumeMode::CellMassInventory;
    Inventory inventory(mesh, options);
    inventory.initialize(2.0, [](Pack::local_ordinal_type) { return 100.0; });
    Inventory::face_flux_field_type flux(mesh, 0.0, "liquidMassFlux");
    Inventory::field_type evaporation(mesh, 0.0, "evaporationMassRate");
    evaporation.set_owned_value(0, 50.0);
    evaporation.sync_ghosts();

    SimpleFluid::LinearSolverOptions loose;
    loose.max_iterations = 1;
    loose.tolerance = 2.0;
    try
    {
        static_cast<void>(inventory.previewCellwiseAdvance(1.0, flux, &evaporation, nullptr, loose));
        FAIL() << "Expected strict physical mass closure to reject the loose transport solve.";
    }
    catch (const std::runtime_error& error)
    {
        EXPECT_NE(std::string(error.what()).find("strict physical tolerance"), std::string::npos);
    }
    EXPECT_DOUBLE_EQ(inventory.totalMass(), 200.0);
    EXPECT_DOUBLE_EQ(inventory.cellMassInventory().value(0), 100.0);
    EXPECT_DOUBLE_EQ(inventory.cellMassInventory().value(1), 100.0);
}
