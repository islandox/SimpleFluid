# Unit tests for equation classes

file(GLOB TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/test*.cc")
# Check standalone public headers without a PCH.
set_source_files_properties(testFrameworkConcepts.cc testQbmmCapillaryThermodynamics.cc
    testEqmomSchemaAndInversion.cc testEqmomPopulationEvents.cc testEqmomCapillaryThermodynamics.cc
    PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
list(FILTER TEST_SOURCES EXCLUDE REGEX
     ".*/testBoussinesqModelMultiRank\\.cc$")
list(FILTER TEST_SOURCES EXCLUDE REGEX
     ".*/testPrescribedHeatSourceMultiRank\\.cc$")
list(FILTER TEST_SOURCES EXCLUDE REGEX
     ".*/testPressureProjectionMultiRank\\.cc$")
list(FILTER TEST_SOURCES EXCLUDE REGEX
     ".*/testSolidHeatConductionMultiRank\\.cc$")
list(FILTER TEST_SOURCES EXCLUDE REGEX
     ".*/testTurbulenceModelMultiRank\\.cc$")
# Exercise the private coordinate-aware source pipeline without exporting
# its entry points or duplicating the public v1 definitions in the tests.
add_library(SimpleFluidEqmomSourceTestProvider STATIC
  ../EqmomPopulationSchema.cc ../EqmomInversion.cc ../EqmomQuadrature.cc
  ../EqmomCharacteristics.cc ../EqmomSourceMeasure.cc ../EqmomPopulationEvents.cc
  ../EqmomCapillaryThermodynamics.cc ../EqmomThermalReplay.cc)
target_link_libraries(SimpleFluidEqmomSourceTestProvider PRIVATE SimpleFluid::Equations)
target_compile_definitions(SimpleFluidEqmomSourceTestProvider PRIVATE SIMPLEFLUID_EQMOM_TEST_PROVIDER)
simplefluid_debug_symbols_target(SimpleFluidEqmomSourceTestProvider TESTS)

foreach(TEST_SRC IN LISTS TEST_SOURCES)
  get_filename_component(TEST_NAME "${TEST_SRC}" NAME_WE)
  add_executable(${TEST_NAME} "${TEST_SRC}")
  target_link_libraries(${TEST_NAME} SimpleFluid::Equations GTest::gtest_main)
  if(TEST_NAME STREQUAL "testEqmomSchemaAndInversion")
    # Compile the hidden Phase 2 providers for the private seam. Public v1
    # declarations continue to link to the production DSO.
    target_sources(${TEST_NAME} PRIVATE ../EqmomPopulationSchema.cc ../EqmomInversion.cc ../EqmomQuadrature.cc)
    target_compile_definitions(${TEST_NAME} PRIVATE SIMPLEFLUID_EQMOM_TEST_PROVIDER)
  endif()
  if(TEST_NAME MATCHES "^testEqmom(PopulationEvents|CapillaryThermodynamics)$")
    target_link_libraries(${TEST_NAME} SimpleFluidEqmomSourceTestProvider)
  endif()
  if(TEST_NAME STREQUAL "testNativeMeshFactory")
    target_link_libraries(${TEST_NAME} SimpleFluid::Solvers)
  endif()
  simplefluid_configure_test_executable(${TEST_NAME})
  if(TEST_NAME STREQUAL "testAnalyticalConvergence")
    simplefluid_discover_tests(
      ${TEST_NAME}
      PROPERTIES LABELS "slow\\;analytical")
  elseif(TEST_NAME STREQUAL "testBubblePopulationKinetics" OR
         TEST_NAME STREQUAL "testSpeciesBubbleProcesses")
    simplefluid_discover_tests(${TEST_NAME}
      PROPERTIES LABELS "reacting_gas\\;kinetics\\;conservation")
  elseif(TEST_NAME MATCHES "^test(Qbmm|Eqmom)")
    simplefluid_discover_tests(${TEST_NAME}
      PROPERTIES LABELS "qbmm\\;reacting_gas\\;conservation")
  else()
    simplefluid_discover_tests(${TEST_NAME})
  endif()
endforeach()

add_executable(
  testBoussinesqModelMultiRank
  testBoussinesqModelMultiRank.cc)
target_link_libraries(
  testBoussinesqModelMultiRank
  SimpleFluid::Equations
  GTest::gtest_main)
simplefluid_configure_test_executable(testBoussinesqModelMultiRank)

add_executable(
  testPrescribedHeatSourceMultiRank
  testPrescribedHeatSourceMultiRank.cc)
target_link_libraries(
  testPrescribedHeatSourceMultiRank
  SimpleFluid::Equations
  GTest::gtest_main)
simplefluid_configure_test_executable(testPrescribedHeatSourceMultiRank)

add_executable(
  testPressureProjectionMultiRank
  testPressureProjectionMultiRank.cc)
target_link_libraries(
  testPressureProjectionMultiRank
  SimpleFluid::Equations
  GTest::gtest_main)
simplefluid_configure_test_executable(testPressureProjectionMultiRank)
add_test(NAME PressureProjection_skew_flux_balance COMMAND testPressureProjectionMultiRank
    --gtest_filter=PressureProjectionMultiRankTest.SkewProjectionMatchesReconstructedFluxAndContinuity:PressureProjectionMultiRankTest.NonAffineCorrectionMatchesFluxAndFullPressureDefect:PressureProjectionMultiRankTest.AccumulatedPressureFixedFluxMatchesPhysicalReconstruction:PressureProjectionMultiRankTest.FullOperatorApplyMatchesIndependentMatrix:PressureProjectionMultiRankTest.FullOperatorSelectionValidatesCollectively:PressureProjectionMultiRankTest.FullOperatorAcceptsZeroCorrectionAndDefersInvalidOptions)

add_executable(
  testSolidHeatConductionMultiRank
  testSolidHeatConductionMultiRank.cc)
target_link_libraries(
  testSolidHeatConductionMultiRank
  SimpleFluid::Equations
  GTest::gtest_main)
simplefluid_configure_test_executable(testSolidHeatConductionMultiRank)

add_executable(
  testTurbulenceModelMultiRank
  testTurbulenceModelMultiRank.cc)
target_link_libraries(
  testTurbulenceModelMultiRank
  SimpleFluid::Equations
  GTest::gtest_main)
simplefluid_configure_test_executable(testTurbulenceModelMultiRank)

simplefluid_add_mpi_test(
    NAME BoussinesqModel_2procs
    TARGET testBoussinesqModelMultiRank
    PROCS 2
    LABELS "mpi;boussinesq"
    TIMEOUT 120)

simplefluid_add_mpi_test(
    NAME PrescribedHeatSource_2procs
    TARGET testPrescribedHeatSourceMultiRank
    PROCS 2
    LABELS "mpi"
    TIMEOUT 120)

simplefluid_add_mpi_test(
    NAME ALEEquations_2procs
    TARGET testALEEquations
    PROCS 2
    LABELS "mpi;ale;equations;conservation"
    TIMEOUT 120)

foreach(_coefficient_equation IN ITEMS IncompressibleMomentumEquation TurbulenceScalarTransportEquation)
  simplefluid_add_mpi_test(
      NAME ${_coefficient_equation}Cache_2procs
      TARGET test${_coefficient_equation}
      PROCS 2
      ARGS "--gtest_filter=*MixedRank*:*EmptyOwnedRanksParticipateInImplicitCoefficientTransition"
      LABELS "mpi;equations;cache"
      TIMEOUT 60)
endforeach()

simplefluid_add_mpi_test(
    NAME PressureProjection_2procs
    TARGET testPressureProjectionMultiRank
    PROCS 2
    LABELS "mpi;pressure_projection"
    TIMEOUT 120)

simplefluid_add_mpi_test(
    NAME AssembledPressureProjection_2procs
    TARGET testAssembledPressureProjection
    PROCS 2
    LABELS "mpi;pressure_projection"
    TIMEOUT 120)

simplefluid_add_mpi_test(
    NAME SolidHeatConduction_2procs
    TARGET testSolidHeatConductionMultiRank
    PROCS 2
    LABELS "mpi;solid_conduction"
    TIMEOUT 120)

simplefluid_add_mpi_test(
    NAME LumpedInnerCavityCoupling_2procs
    TARGET testLumpedInnerCavityCoupling
    PROCS 2
    LABELS "mpi;cavity;conservation"
    TIMEOUT 120)

simplefluid_add_mpi_test(
    NAME TurbulenceModel_2procs
    TARGET testTurbulenceModelMultiRank
    PROCS 2
    LABELS "mpi;turbulence"
    TIMEOUT 120)

simplefluid_add_mpi_test(
    NAME WallDistanceEquation_2procs
    TARGET testWallDistanceEquation
    PROCS 2
    LABELS "mpi;turbulence;wall_distance"
    TIMEOUT 120)

simplefluid_add_mpi_test(
    NAME TurbulenceBuoyancy_2procs
    TARGET testTurbulenceBuoyancy
    PROCS 2
    LABELS "mpi;turbulence;buoyancy"
    TIMEOUT 120)

simplefluid_add_mpi_test(
    NAME SSTSAS_2procs
    TARGET testSSTSASModel
    PROCS 2
    LABELS "mpi;turbulence;sas;small_fixture"
    TIMEOUT 120)

simplefluid_add_mpi_test(
    NAME SolidHeatConduction_PreparedSkewed_2procs
    TARGET testSolidHeatConductionEquation
    PROCS 2
    ARGS "--gtest_filter=SolidHeatConductionEquationTest.PreparedSkewedRHSMatchesFullReassembly"
    LABELS "mpi;solid_conduction;cache"
    TIMEOUT 120)

simplefluid_add_mpi_test(
    NAME SolidHeatConduction_PreparedBoundaryResponse_2procs
    TARGET testSolidHeatConductionEquation
    PROCS 2
    ARGS "--gtest_filter=SolidHeatConductionEquationTest.PreparedBoundaryResponseMatchesHomogeneousFullAssembly:SolidHeatConductionEquationTest.PreparedBoundaryResponseRejectsNonzeroFluxAtZeroConductivity:SolidHeatConductionEquationTest.PreparedBoundaryResponseSupportsEmptySolidRanks"
    LABELS "mpi;solid_conduction;cache;empty_rank"
    TIMEOUT 120)

foreach(_momentum_ranks IN ITEMS 2 4)
    simplefluid_add_mpi_test(NAME VariableDensityMomentum_${_momentum_ranks}procs
        TARGET testVariableDensityMomentumEquation PROCS ${_momentum_ranks}
        ARGS "--gtest_filter=-*FactoryStorage*"
        LABELS "mpi;low_mach;momentum;conservation;empty_rank" TIMEOUT 120)
endforeach()

simplefluid_add_mpi_test(
    NAME TemperaturePreparedResponse_2procs
    TARGET testTemperaturePreparedResponse
    PROCS 2
    LABELS "mpi;temperature;cache;non_orthogonal"
    TIMEOUT 120)

foreach(_factory_ranks IN ITEMS 2 4)
    simplefluid_add_mpi_test(NAME NativeMeshFactory_${_factory_ranks}procs
        TARGET testNativeMeshFactory PROCS ${_factory_ranks}
        LABELS "mpi;factory;native;equations;empty_rank" TIMEOUT 120)
endforeach()
