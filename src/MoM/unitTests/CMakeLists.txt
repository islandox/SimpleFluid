# Use the independent exact-rational moment oracle.
find_package(Boost CONFIG REQUIRED)
find_package(Threads REQUIRED)

file(GLOB TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/test*.cc")
set_source_files_properties(
  testQbmmCapillaryThermodynamics.cc
  testEqmomSchemaAndInversion.cc
  testEqmomPopulationEvents.cc
  testEqmomCapillaryThermodynamics.cc
  EqmomFilmCoefficientReuseTests.cc
  EqmomFilmRuleReuseTests.cc
  EqmomKernelFilmTests.cc
  EqmomOverlapBalanceTests.cc
  EqmomOverlapCycleTests.cc
  EqmomOverlapScalingTests.cc
  PROPERTIES SKIP_PRECOMPILE_HEADERS ON)

foreach(TEST_SRC IN LISTS TEST_SOURCES)
  get_filename_component(TEST_NAME "${TEST_SRC}" NAME_WE)
  add_executable(${TEST_NAME} "${TEST_SRC}")
  target_link_libraries(${TEST_NAME} PRIVATE SimpleFluid::MoM GTest::gtest_main)
  if(TEST_NAME STREQUAL "testEqmomSchemaAndInversion" OR TEST_NAME STREQUAL "testEqmomPopulationEvents")
    target_link_libraries(${TEST_NAME} PRIVATE Boost::headers)
  endif()
  if(TEST_NAME STREQUAL "testEqmomPopulationEvents")
    target_link_libraries(${TEST_NAME} PRIVATE Threads::Threads)
    # Exercise the production stepper, source rule, and preview task in the test image.
    target_sources(${TEST_NAME} PRIVATE
      EqmomFilmCoefficientReuseTests.cc
      EqmomFilmRuleReuseTests.cc
      EqmomKernelFilmTests.cc
      EqmomOverlapBalanceTests.cc
      EqmomOverlapCycleTests.cc
      EqmomOverlapScalingTests.cc
      ${SIMPLEFLUID_EQMOM_EVENT_SOURCES}
      ../quadratures/EqmomSourceMeasure.cc
      ../quadratures/details/EqmomKernelPanel.cc
      ../EqmomCharacteristics.cc
      ../EqmomPopulationSchema.cc
      ../quadratures/EqmomBetaReduction.cc
      ../quadratures/EqmomInversion.cc
      ../../equations/details/EqmomPreviewTask.cc
      ../quadratures/details/EqmomCenteredInversion.cc
      ../quadratures/details/EqmomCubicBeta1.cc
      ../quadratures/details/EqmomSegmentCoordinate.cc)
  endif()
  simplefluid_configure_test_executable(${TEST_NAME})
  simplefluid_discover_tests(${TEST_NAME}
    PROPERTIES LABELS "qbmm\\;reacting_gas\\;conservation")
endforeach()

# Isolate the allocation counter from the population and replay executables.
add_executable(testEqmomKernelPanels
  EqmomKernelPanelTests.cc
  EqmomKernelPanelOracleTests.cc
  ../quadratures/EqmomSourceMeasure.cc
  ../quadratures/details/EqmomKernelPanel.cc
  ../quadratures/details/EqmomSegmentCoordinate.cc)
set_source_files_properties(EqmomKernelPanelTests.cc EqmomKernelPanelOracleTests.cc
  PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
target_link_libraries(testEqmomKernelPanels PRIVATE Threads::Threads SimpleFluid::MoM GTest::gtest_main Boost::headers)
simplefluid_configure_test_executable(testEqmomKernelPanels)
simplefluid_discover_tests(testEqmomKernelPanels PROPERTIES LABELS "qbmm\;eqmom\;conservation")
