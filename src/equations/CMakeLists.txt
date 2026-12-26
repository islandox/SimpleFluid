set(SIMPLEFLUID_EQUATION_SOURCES
    ReactionMechanism.cc
    SpeciesDiffusion.cc
    ReactingThermodynamics.cc
    PressureConditionedThermal.cc
    details/PressureConditionedThermalReplay.cc
    details/PressureConditionedThermalCaloric.cc
    details/PressureConditionedThermalMaterial.cc
    LowMachPressureEquation.cc
    explicit_instantiation/PressureProjectionEquation.cc
    explicit_instantiation/VariableDensityMomentumEquation.cc
    explicit_instantiation/BoilingSourceModel.cc
    explicit_instantiation/ScalarSourceDecayTransport.cc
    explicit_instantiation/PrescribedHeatSource.cc
    explicit_instantiation/ScalarVoidFractionModel.cc
    details/ReactingSpeciesArithmetic.cc
    explicit_instantiation/ReactingGasModel.cc
    explicit_instantiation/BoussinesqMomentumEquation.cc
    explicit_instantiation/IncompressibleMomentumEquation.cc
    LumpedInnerCavityModel.cc
    GrayDiffuseEnclosure.cc
    VentedLumpedCavityModel.cc
    LumpedInnerCavityCoupling.cc
    PlanarFreeSurfaceClosure.cc
    details/PlanarFreeSurfaceDiagnostics.cc
    details/PlanarFreeSurfaceOptions.cc
    details/PlanarHeadspaceModel.cc
    details/PlanarVesselVolumeMap.cc
    ClosedMixtureHeadspaceClosure.cc
    Celata2007Slip.cc
    EqmomBubbleInteractions.cc
    AlgebraicPopulationSlip.cc
    explicit_instantiation/VolumeContinuityModel.cc
    explicit_instantiation/PlanarALEBoundary.cc
    BubbleGasPhysics.cc
    BubbleAlgebraicSlip.cc
    BoussFiniteVapor.cc
    ReactingGasProperties.cc
    BubblePopulationKinetics.cc
    SpeciesBubbleProcesses.cc
    details/EqmomPreviewTask.cc
    details/PreparedEqmomEvents.cc
    explicit_instantiation/SolidHeatConductionEquation.cc
    explicit_instantiation/MappedTemperatureDiffusionEquation.cc
    explicit_instantiation/TemperatureFluxResponse.cc
    turbulence/TurbulenceModel.cc
    explicit_instantiation/TurbulenceScalarTransportEquation.cc
    turbulence/TurbulenceWallTreatment.cc
    turbulence/WallDistanceEquation.cc
    explicit_instantiation/PoissonWallDistanceEquation.cc
)
simplefluid_absolute_sources(SIMPLEFLUID_EQUATION_SOURCES)
simplefluid_debug_symbols_sources("EQUATIONS;SOLVERS" ${SIMPLEFLUID_EQUATION_SOURCES})
set(SIMPLEFLUID_EQUATION_SOURCES "${SIMPLEFLUID_EQUATION_SOURCES}" PARENT_SCOPE)

# Equations and solvers share one physical DSO; retain the logical facade.
add_library(SimpleFluidEquations INTERFACE)
add_library(SimpleFluid::Equations ALIAS SimpleFluidEquations)
target_link_libraries(SimpleFluidEquations INTERFACE SimpleFluidSolvers)
target_include_directories(SimpleFluidEquations INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/compat/include")
