# Direct transport tests compile the same private implementation as the solver.
set(SIMPLEFLUID_QBMM_LINEAR_SOURCES
    details/LowMachQbmmLinearTransport.cc
    details/LowMachQbmmLinearStencils.cc
    details/LowMachQbmmLinearLimiter.cc
    details/LowMachQbmmLinearStages.cc
)
simplefluid_absolute_sources(SIMPLEFLUID_QBMM_LINEAR_SOURCES)
set(SIMPLEFLUID_QBMM_LINEAR_SOURCES "${SIMPLEFLUID_QBMM_LINEAR_SOURCES}" PARENT_SCOPE)

set(SIMPLEFLUID_SOLVER_SOURCES
    LowMachMixtureSolver.cc
    details/LowMachHydrostatic.cc
    details/LowMachPreview.cc
    details/LowMachPreviewTransport.cc
    details/LowMachPreviewSources.cc
    details/LowMachPreviewMomentum.cc
    details/LowMachGasResponse.cc
    details/LowMachGasInventory.cc
    details/LowMachFilmResponse.cc
    details/LowMachPreviewProjection.cc
    details/LowMachCaloricRecovery.cc
    details/LowMachConservation.cc
    details/LowMachPressureClosure.cc
    details/LowMachCarrierTransport.cc
    details/LowMachConfiguration.cc
    LowMachPressureDriver.cc
    LowMachEqmom.cc
    LowMachQbmmCelata2007Slip.cc
    LowMachQbmmAlgebraicSlip.cc
    details/LowMachQbmmCelata2007Eqmom.cc
    details/LowMachQbmmAlgebraicEqmom.cc
    details/LowMachQbmmAlgebraicQmom.cc
    details/LowMachEqmomFacade.cc
    details/LowMachEqmomReport.cc
    details/LowMachEqmomRestart.cc
    LowMachQbmmInitialization.cc
    ReactingMixtureCoupler.cc
    details/ReactingMixtureController.cc
    details/ReactingMixtureTransactions.cc
    details/ReactingMixtureSources.cc
    details/ReactingMixtureChemistry.cc
    details/ReactingMixtureInterphase.cc
    details/ReactingMixtureQbmmStep.cc
    details/ReactingMixtureQbmmSubcycling.cc
    details/ReactingEqmomSources.cc
    details/LowMachFaceTransportAdapter.cc
    details/LowMachEqmomState.cc
    details/LowMachEqmomNative.cc
    details/LowMachEqmomNativeThermal.cc
    details/LowMachEqmomMass.cc
    details/LowMachEqmomImplicitTransport.cc
    details/LowMachEqmomKineticTransport.cc
    details/LowMachEqmomLinearTransport.cc
    details/LowMachPlanarALE.cc
    details/LowMachViscousMomentum.cc
    details/LowMachVentedSurface.cc
    details/LowMachHeightPredictor.cc
    details/ReactingVentedSurface.cc
    details/LowMachVesselThermal.cc
    details/ReactingVesselThermal.cc
    details/LowMachTurbulence.cc
    details/LowMachTurbulenceWalls.cc
    details/LowMachTurbulenceTransport.cc
    details/LowMachTurbulenceFourier.cc
    details/LowMachCoupledRestart.cc
    details/LowMachCoupledRestartConfig.cc
    details/LowMachCoupledRestartDiagnostics.cc
    details/LowMachCoupledRestartShard.cc
    details/ReactingCoupledRestart.cc
    details/LowMachQbmmConfiguration.cc
    details/LowMachQbmmExplicitTransport.cc
    details/LowMachQbmmKineticTransport.cc
    ${SIMPLEFLUID_QBMM_LINEAR_SOURCES}
    details/LowMachQbmmReport.cc
    details/LowMachQbmmRestart.cc
    details/qbmm_restart/Archive.cc
    details/qbmm_restart/Configuration.cc
    details/qbmm_restart/Validation.cc
    details/qbmm_restart/Write.cc
    explicit_instantiation/LiquidMassInventory.cc
    explicit_instantiation/MomentumSolveDriver.cc
    explicit_instantiation/VariableDensityMomentumDriver.cc
    explicit_instantiation/TemperatureSolveDriver.cc
    explicit_instantiation/SolidHeatSolveDriver.cc
    explicit_instantiation/PressureProjectionDriver.cc
    explicit_instantiation/ScalarSourceDecayDriver.cc
    explicit_instantiation/ScalarVoidFractionDriver.cc
    explicit_instantiation/ReactingGasTransportDriver.cc
    explicit_instantiation/WallDistanceSolveDriver.cc
    explicit_instantiation/TurbulenceScalarSolveDriver.cc
    explicit_instantiation/TurbulenceSolveDriver.cc
    explicit_instantiation/CoupledBlockOperator.cc
    explicit_instantiation/BelosLinearSolver.cc
    explicit_instantiation/ScaledLinearOperator.cc
    explicit_instantiation/DICPreconditioner.cc
    explicit_instantiation/BoussinesqSolver.cc
    details/coupling/Configuration.cc
    explicit_instantiation/MultiphysicsSolverCoupler.cc
    explicit_instantiation/CoupledPressureVelocitySolver.cc
    CoupledNonlinearProblem.cc
    NoxNonlinearSolver.cc
    explicit_instantiation/FluidSolver.cc
    explicit_instantiation/DiagnosticPressureFaceFlux.cc
    explicit_instantiation/IncompressibleIsothermalSolver.cc
    PlanarFreeSurfaceModel.cc
    ClosedMixtureHeadspaceModel.cc
    GrayDiffuseEnclosureDriver.cc
    LumpedInnerCavityDriver.cc
    VentedLumpedCavityDriver.cc
    LumpedInnerCavityCouplingDriver.cc
    SteadyStateSearch.cc
)

# Keep MoM, equations, and solvers in one physical DSO to preserve cross-layer
# type identity. The FVM DSO below it supplies the canonical Kokkos runtime
# bridge on ELF when Trilinos is static; the version map localizes the other
# embedded vendor implementations.
add_library(SimpleFluidSolvers SHARED
    ${SIMPLEFLUID_MATERIALS_SOURCES}
    ${SIMPLEFLUID_EQUATION_SOURCES}
    ${SIMPLEFLUID_MOM_SOURCES}
    ${SIMPLEFLUID_SOLVER_SOURCES}
)
add_library(SimpleFluid::Solvers ALIAS SimpleFluidSolvers)
add_library(SimpleFluidMaterialEOS INTERFACE)
add_library(SimpleFluid::MaterialEOS ALIAS SimpleFluidMaterialEOS)
target_link_libraries(SimpleFluidMaterialEOS INTERFACE SimpleFluidMaterials SimpleFluidSolvers)

simplefluid_configure_component(SimpleFluidSolvers)
target_include_directories(SimpleFluidSolvers INTERFACE "${PROJECT_SOURCE_DIR}/src/equations/compat/include")
simplefluid_debug_symbols_target(SimpleFluidSolvers SOLVERS)
simplefluid_debug_symbols_sources("NOX;SOLVERS" NoxNonlinearSolver.cc)
target_compile_definitions(SimpleFluidSolvers PRIVATE
    SimpleFluidEquations_EXPORTS)
find_package(Threads REQUIRED)
target_link_libraries(SimpleFluidSolvers PUBLIC SimpleFluidFVM PRIVATE Threads::Threads)
if(SIMPLEFLUID_ENABLE_NOX)
    target_compile_definitions(SimpleFluidSolvers PUBLIC SIMPLEFLUID_ENABLE_NOX=1)
endif()

simplefluid_add_equations_linker_alias()

# SimpleFluid does not expose ELF symbol interposition as an extension API.
# Let optimized shared-library builds bind their own definitions locally when
# the compiler supports that model.
if(SIMPLEFLUID_CXX_HAS_FNO_SEMANTIC_INTERPOSITION)
    target_compile_options(SimpleFluidSolvers PRIVATE
        "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release,RelWithDebInfo,MinSizeRel>>:-fno-semantic-interposition>")
endif()

# CMake 4.2 added per-source Ninja pools. Keep temperature providers bounded
# without serializing unrelated solver compilation or changing their ownership.
if(CMAKE_VERSION VERSION_GREATER_EQUAL "4.2")
    set_property(GLOBAL APPEND PROPERTY JOB_POOLS simplefluid_temperature_compile=1)
    foreach(temperature_source IN LISTS SIMPLEFLUID_EQUATION_SOURCES SIMPLEFLUID_SOLVER_SOURCES)
        if(temperature_source MATCHES "(^|/)explicit_instantiation/((Mapped)?Temperature[^/]*|SolidHeat[^/]*)[.]cc$")
            set_property(SOURCE "${temperature_source}" PROPERTY JOB_POOL_COMPILE simplefluid_temperature_compile)
        endif()
    endforeach()
endif()
