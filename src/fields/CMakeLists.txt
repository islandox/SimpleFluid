add_library(SimpleFluidFields STATIC
    details/MeshTransferCoverage.cc
    explicit_instantiation/MeshToMeshTransfer.cc
    explicit_instantiation/FieldStored.cc
    explicit_instantiation/FieldStoredPartitionedCartesian.cc
    explicit_instantiation/FieldStoredSolidSubdomain.cc
)
add_library(SimpleFluid::Fields ALIAS SimpleFluidFields)
simplefluid_configure_component(SimpleFluidFields)
simplefluid_debug_symbols_target(SimpleFluidFields FIELDS)
target_link_libraries(SimpleFluidFields PUBLIC SimpleFluidMesh)
simplefluid_exclude_from_pgo_sources(
    "${CMAKE_CURRENT_SOURCE_DIR}/details/MeshTransferCoverage.cc"
    "${CMAKE_CURRENT_SOURCE_DIR}/explicit_instantiation/MeshToMeshTransfer.cc")
