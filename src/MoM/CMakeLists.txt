set(SIMPLEFLUID_EQMOM_EVENT_SOURCES
    EqmomPopulationEvents.cc
    details/EqmomPopulationDonors.cc
    details/EqmomPopulationBirths.cc
    details/EqmomPopulationCohorts.cc
    details/EqmomPopulationFilm.cc
    details/EqmomPopulationContinuousFilm.cc
    details/EqmomPopulationEndpoint.cc
    details/EqmomPopulationSubsteps.cc
)
simplefluid_absolute_sources(SIMPLEFLUID_EQMOM_EVENT_SOURCES)
set(SIMPLEFLUID_EQMOM_EVENT_SOURCES "${SIMPLEFLUID_EQMOM_EVENT_SOURCES}" PARENT_SCOPE)

set(SIMPLEFLUID_MOM_SOURCES
    EqmomPopulationSchema.cc
    EqmomCharacteristics.cc
    ${SIMPLEFLUID_EQMOM_EVENT_SOURCES}
    EqmomCapillaryThermodynamics.cc
    EqmomThermalReplay.cc
    QbmmPopulationSchema.cc
    QbmmCapillaryThermodynamics.cc
    QbmmPopulationEvents.cc
    details/EqmomNodePreview.cc
    quadratures/EqmomInversion.cc
    quadratures/EqmomBetaReduction.cc
    quadratures/EqmomQuadrature.cc
    quadratures/EqmomSourceMeasure.cc
    quadratures/QbmmInversion.cc
    quadratures/details/EqmomCenteredInversion.cc
    quadratures/details/EqmomCubicBeta1.cc
    quadratures/details/EqmomKernelPanel.cc
    quadratures/details/EqmomSegmentCoordinate.cc
)
simplefluid_absolute_sources(SIMPLEFLUID_MOM_SOURCES)
simplefluid_debug_symbols_sources("MOM;EQUATIONS;SOLVERS" ${SIMPLEFLUID_MOM_SOURCES})
set(SIMPLEFLUID_MOM_SOURCES "${SIMPLEFLUID_MOM_SOURCES}" PARENT_SCOPE)

# MoM shares the physical DSO that owns its equation exports.
add_library(SimpleFluidMoM INTERFACE)
add_library(SimpleFluid::MoM ALIAS SimpleFluidMoM)
target_link_libraries(SimpleFluidMoM INTERFACE SimpleFluidSolvers)
