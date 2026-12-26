if(NOT DEFINED SIMPLEFLUID_LIBRARY
   OR NOT EXISTS "${SIMPLEFLUID_LIBRARY}")
    message(FATAL_ERROR
        "SIMPLEFLUID_LIBRARY must name an existing shared library")
endif()

if(NOT DEFINED SIMPLEFLUID_NM
   OR NOT EXISTS "${SIMPLEFLUID_NM}")
    message(FATAL_ERROR
        "SIMPLEFLUID_NM must name the configured symbol inspection tool")
endif()
if(NOT DEFINED SIMPLEFLUID_CXXFILT
   OR NOT EXISTS "${SIMPLEFLUID_CXXFILT}")
    message(FATAL_ERROR
        "SIMPLEFLUID_CXXFILT must name a configured C++ demangler")
endif()
if(NOT DEFINED SIMPLEFLUID_READELF
   OR NOT EXISTS "${SIMPLEFLUID_READELF}")
    message(FATAL_ERROR
        "SIMPLEFLUID_READELF must name the configured ELF inspection tool")
endif()
if(NOT DEFINED SIMPLEFLUID_KOKKOS_BRIDGE_SYMBOL_CEILING
   OR NOT SIMPLEFLUID_KOKKOS_BRIDGE_SYMBOL_CEILING MATCHES "^[0-9]+$")
    message(FATAL_ERROR
        "SIMPLEFLUID_KOKKOS_BRIDGE_SYMBOL_CEILING must be a non-negative integer")
endif()
if(NOT DEFINED SIMPLEFLUID_TPETRA_RTTI_SYMBOL_CEILING
   OR NOT SIMPLEFLUID_TPETRA_RTTI_SYMBOL_CEILING MATCHES "^[0-9]+$")
    message(FATAL_ERROR
        "SIMPLEFLUID_TPETRA_RTTI_SYMBOL_CEILING must be a non-negative integer")
endif()
if(NOT DEFINED SIMPLEFLUID_REQUIRE_STATIC_LIBCXX_RTTI_BRIDGES)
    message(FATAL_ERROR
        "SIMPLEFLUID_REQUIRE_STATIC_LIBCXX_RTTI_BRIDGES must be defined")
endif()

execute_process(
    COMMAND "${SIMPLEFLUID_NM}" -D --defined-only -j
            "${SIMPLEFLUID_LIBRARY}"
    RESULT_VARIABLE simplefluid_nm_result
    OUTPUT_VARIABLE simplefluid_dynamic_symbols
    ERROR_VARIABLE simplefluid_nm_error
    OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT simplefluid_nm_result EQUAL 0)
    message(FATAL_ERROR
        "${SIMPLEFLUID_NM} failed for ${SIMPLEFLUID_LIBRARY}: "
        "${simplefluid_nm_error}")
endif()

execute_process(
    COMMAND "${SIMPLEFLUID_READELF}" --wide --syms
            "${SIMPLEFLUID_LIBRARY}"
    RESULT_VARIABLE simplefluid_readelf_result
    OUTPUT_VARIABLE simplefluid_elf_symbols
    ERROR_VARIABLE simplefluid_readelf_error)
if(NOT simplefluid_readelf_result EQUAL 0)
    message(FATAL_ERROR
        "${SIMPLEFLUID_READELF} failed for ${SIMPLEFLUID_LIBRARY}: "
        "${simplefluid_readelf_error}")
endif()
string(REPLACE "\r\n" "\n"
       simplefluid_elf_symbols "${simplefluid_elf_symbols}")
string(REPLACE "\n" ";"
       simplefluid_elf_symbols "${simplefluid_elf_symbols}")
set(simplefluid_hidden_undefined_symbols)
set(simplefluid_missing_local_definition_symbols
    "_ZTTN5MueLu14TpetraOperatorIdixN6Tpetra12KokkosCompat23KokkosDeviceWrapperNodeIN6Kokkos6SerialENS4_9HostSpaceEEEEE"
    "_ZTCN5MueLu14TpetraOperatorIdixN6Tpetra12KokkosCompat23KokkosDeviceWrapperNodeIN6Kokkos6SerialENS4_9HostSpaceEEEEE0_NS1_8OperatorIdixS7_EE"
    "_ZTCN5MueLu14TpetraOperatorIdixN6Tpetra12KokkosCompat23KokkosDeviceWrapperNodeIN6Kokkos6SerialENS4_9HostSpaceEEEEE0_N7Teuchos11DescribableE")
foreach(simplefluid_elf_symbol_line IN LISTS simplefluid_elf_symbols)
    if(simplefluid_elf_symbol_line MATCHES
       "[A-Z]+[ \t]+HIDDEN[ \t]+UND[ \t]+([^ \t]+)$")
        set(simplefluid_hidden_undefined_symbol "${CMAKE_MATCH_1}")
        if(NOT simplefluid_hidden_undefined_symbol MATCHES
           "^(__((start|stop)___llvm_|llvm_)(prf|cov))")
            list(APPEND simplefluid_hidden_undefined_symbols
                 "${simplefluid_hidden_undefined_symbol}")
        endif()
    endif()
    if(simplefluid_elf_symbol_line MATCHES
       "[ \t]+([^ \t]+)[ \t]+([^ \t]+)$")
        set(simplefluid_elf_symbol_index "${CMAKE_MATCH_1}")
        set(simplefluid_elf_symbol_name "${CMAKE_MATCH_2}")
        if(NOT simplefluid_elf_symbol_index STREQUAL "UND"
           AND simplefluid_elf_symbol_name IN_LIST
               simplefluid_missing_local_definition_symbols)
            list(REMOVE_ITEM simplefluid_missing_local_definition_symbols
                 "${simplefluid_elf_symbol_name}")
        endif()
    endif()
endforeach()
list(REMOVE_DUPLICATES simplefluid_hidden_undefined_symbols)

string(REPLACE "\r\n" "\n"
       simplefluid_dynamic_symbols "${simplefluid_dynamic_symbols}")
string(REPLACE "\n" ";"
       simplefluid_dynamic_symbols "${simplefluid_dynamic_symbols}")

set(simplefluid_found_api FALSE)
set(simplefluid_api_symbol_count 0)
set(simplefluid_kokkos_bridge_symbol_count 0)
set(simplefluid_required_teuchos_comm_bridge_symbols
    "_ZTIN7Teuchos4CommIiEE"
    "_ZTSN7Teuchos4CommIiEE"
    "_ZTIN7Teuchos7MpiCommIiEE"
    "_ZTSN7Teuchos7MpiCommIiEE"
    "_ZTIN7Teuchos10SerialCommIiEE"
    "_ZTSN7Teuchos10SerialCommIiEE"
    "_ZTIN7Teuchos10CommStatusIiEE"
    "_ZTSN7Teuchos10CommStatusIiEE"
    "_ZTIN7Teuchos11CommRequestIiEE"
    "_ZTSN7Teuchos11CommRequestIiEE"
    "_ZTIN7Teuchos13MpiCommStatusIiEE"
    "_ZTSN7Teuchos13MpiCommStatusIiEE"
    "_ZTIN7Teuchos14MpiCommRequestIiEE"
    "_ZTSN7Teuchos14MpiCommRequestIiEE"
    "_ZTIN7Teuchos18MpiCommRequestBaseIiEE"
    "_ZTSN7Teuchos18MpiCommRequestBaseIiEE")
set(simplefluid_missing_teuchos_comm_bridge_symbols
    ${simplefluid_required_teuchos_comm_bridge_symbols})
set(simplefluid_tpetra_rtti_symbol_count 0)
set(simplefluid_required_tpetra_rtti_patterns
    "^_ZTIN6Tpetra13SrcDistObjectE$"
    "^_ZTSN6Tpetra13SrcDistObjectE$"
    "^_ZTIN6Tpetra10DistObjectIdix"
    "^_ZTSN6Tpetra10DistObjectIdix"
    "^_ZTIN6Tpetra11MultiVectorIdix"
    "^_ZTSN6Tpetra11MultiVectorIdix"
    "^_ZTIN6Tpetra6VectorIdix"
    "^_ZTSN6Tpetra6VectorIdix")
set(simplefluid_missing_tpetra_rtti_patterns
    ${simplefluid_required_tpetra_rtti_patterns})
set(simplefluid_kokkos_anchor_symbol_pattern
    "^(_ZN6Kokkos10initializeERKNS_22InitializationSettingsE|_ZN6Kokkos8finalizeEv|_ZN6Kokkos14is_initializedEv|_ZN6Kokkos4Impl16ExecSpaceManager12get_instanceEv)$")
set(simplefluid_symbols_to_demangle)
set(simplefluid_shared_trilinos_rtti_symbols)
set(simplefluid_unexpected_symbols)
foreach(simplefluid_symbol IN LISTS simplefluid_dynamic_symbols)
    string(REGEX REPLACE "@.*$" ""
           simplefluid_unversioned_symbol "${simplefluid_symbol}")
    if(simplefluid_symbol MATCHES "@@SIMPLEFLUID_TRILINOS_RTTI_1[.]0$"
       AND NOT simplefluid_unversioned_symbol STREQUAL "SIMPLEFLUID_TRILINOS_RTTI_1.0")
        list(APPEND simplefluid_shared_trilinos_rtti_symbols "${simplefluid_unversioned_symbol}")
    elseif(simplefluid_symbol MATCHES
       "^(_ZN11SimpleFluid|_ZNK11SimpleFluid|_ZNV11SimpleFluid|_ZNKV11SimpleFluid|_ZTIN11SimpleFluid|_ZTSN11SimpleFluid|_ZTVN11SimpleFluid|_ZTTN11SimpleFluid)")
        list(APPEND simplefluid_symbols_to_demangle
             "${simplefluid_unversioned_symbol}")
        set(simplefluid_found_api TRUE)
        math(EXPR simplefluid_api_symbol_count
             "${simplefluid_api_symbol_count} + 1")
        if(NOT simplefluid_symbol MATCHES
           "@@SIMPLEFLUID_1[.]0$")
            list(APPEND simplefluid_unexpected_symbols
                 "${simplefluid_symbol} (wrong API version)")
        endif()
    elseif(simplefluid_symbol MATCHES
           "^(_ZN6Kokkos|_ZNK6Kokkos|_ZNV6Kokkos|_ZNKV6Kokkos|_ZTIN6Kokkos|_ZTSN6Kokkos|_ZTVN6Kokkos|_ZTTN6Kokkos|Kokkos_|kokkosp_)")
        if(simplefluid_unversioned_symbol MATCHES
           "${simplefluid_kokkos_anchor_symbol_pattern}")
            list(APPEND simplefluid_symbols_to_demangle
                 "${simplefluid_unversioned_symbol}")
        endif()
        math(EXPR simplefluid_kokkos_bridge_symbol_count
             "${simplefluid_kokkos_bridge_symbol_count} + 1")
        if(NOT simplefluid_symbol MATCHES
           "@@SIMPLEFLUID_KOKKOS_RUNTIME_1[.]0$")
            list(APPEND simplefluid_unexpected_symbols
                 "${simplefluid_symbol} (wrong Kokkos runtime version)")
        endif()
    elseif(simplefluid_unversioned_symbol IN_LIST
           simplefluid_required_teuchos_comm_bridge_symbols)
        list(REMOVE_ITEM simplefluid_missing_teuchos_comm_bridge_symbols
             "${simplefluid_unversioned_symbol}")
        if(NOT simplefluid_symbol MATCHES
           "@@SIMPLEFLUID_TEUCHOS_COMM_RUNTIME_1[.]0$")
            list(APPEND simplefluid_unexpected_symbols
                 "${simplefluid_symbol} (wrong Teuchos Comm runtime version)")
        endif()
    elseif(simplefluid_unversioned_symbol MATCHES
           "^_ZT[IS]N6Tpetra(13SrcDistObjectE$|10DistObject|11MultiVector|6Vector)")
        math(EXPR simplefluid_tpetra_rtti_symbol_count
             "${simplefluid_tpetra_rtti_symbol_count} + 1")
        foreach(simplefluid_required_tpetra_rtti_pattern
                IN LISTS simplefluid_missing_tpetra_rtti_patterns)
            if(simplefluid_unversioned_symbol MATCHES
               "${simplefluid_required_tpetra_rtti_pattern}")
                list(REMOVE_ITEM simplefluid_missing_tpetra_rtti_patterns
                     "${simplefluid_required_tpetra_rtti_pattern}")
            endif()
        endforeach()
        if(NOT simplefluid_symbol MATCHES
           "@@SIMPLEFLUID_TPETRA_RTTI_1[.]0$")
            list(APPEND simplefluid_unexpected_symbols
                 "${simplefluid_symbol} (wrong Tpetra RTTI version)")
        endif()
    elseif(NOT simplefluid_unversioned_symbol MATCHES
           "^SIMPLEFLUID_(1[.]0|KOKKOS_RUNTIME_1[.]0|TEUCHOS_COMM_RUNTIME_1[.]0|TRILINOS_RTTI_1[.]0|TPETRA_RTTI_1[.]0)$")
        list(APPEND simplefluid_unexpected_symbols "${simplefluid_symbol}")
    endif()
endforeach()

include("${CMAKE_CURRENT_LIST_DIR}/CheckSharedTrilinosRtti.cmake")
simplefluid_check_shared_trilinos_rtti("${simplefluid_shared_trilinos_rtti_symbols}"
    "${SIMPLEFLUID_REQUIRE_SHARED_LIBCXX_RTTI_BRIDGES}")

execute_process(
    COMMAND "${SIMPLEFLUID_CXXFILT}" ${simplefluid_symbols_to_demangle}
    RESULT_VARIABLE simplefluid_cxxfilt_result
    OUTPUT_VARIABLE simplefluid_demangled_symbols
    ERROR_VARIABLE simplefluid_cxxfilt_error
    OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT simplefluid_cxxfilt_result EQUAL 0)
    message(FATAL_ERROR
        "${SIMPLEFLUID_CXXFILT} failed: ${simplefluid_cxxfilt_error}")
endif()
string(REPLACE "\n" ";"
       simplefluid_demangled_symbols "${simplefluid_demangled_symbols}")

set(simplefluid_forbidden_api_patterns
    # Native aliases have FieldStored signatures; the old mesh/storage classes
    # and STK adapter must not survive as public definitions or argument types.
    "(^|[ ,<(])SimpleFluid::(Mesh|CellField|VectorCellField|TensorCellField|FaceField|VectorFaceField|BoundaryFaceField)<"
    "SimpleFluid::Meshes::STKMeshAdapter<"
    "^SimpleFluid::MeshHandle<.*>[ ]*::(legacy_mesh|is_stk)[(]"
    "SimpleFluid::PrescribedHeatSource<.*>[ ]*::require_finite[(]"
    # Removed source-specific APIs have no compatibility/export aliases.
    "^SimpleFluid::(FissionPowerSource|RadiolyticGasModel|RadiolyticBubbleKinetics|DelayedNeutronPrecursorModel)(<|::)"
    "^SimpleFluid::BubbleGasPhysics::(nucleation_radius|hydrogen_diffusivity|ideal_gas_alpha_source)[(]"
    "^SimpleFluid::ReactingGasModel<.*>[ ]*::(synchronize_void_fraction|set_skip_zero_auxiliary_transport|enable_donor_hydrogen_deficit_tracking|dissolved_hydrogen|donor_hydrogen_deficit|bubble_slip_volume_flux|cumulative_hydrogen_produced|dissolved_hydrogen_inventory|global_dissolved_hydrogen_moles|global_submerged_hydrogen_moles|global_microbubble_hydrogen_moles|global_large_bubble_hydrogen_moles|cumulative_dissolved_hydrogen_outflow|global_submerged_bubble_hydrogen_moles|donor_hydrogen_deficit_tracking_enabled|cumulative_submerged_bubble_hydrogen_escaped)[(]"
    "^SimpleFluid::NOXNonlinearSolver::Impl::"
    "SimpleFluid::LiquidMassInventory<.*>[ ]*::speciesMassClosureTolerance[(]"
    "^SimpleFluid::Reacting::(LowMachMixtureSolver|LowMachPressureEquation|LowMachPressureDriver|ReactingMixtureCoupler)::Implementation::"
    "^SimpleFluid::Reacting::ReactingMixtureCoupler::Trial::Data::"
    "^SimpleFluid::Reacting::LowMachMixtureSolver::(require_controller|release_controller|preview_impl|preview_planar_impl|preview_ale_with_qbmm_sources|capture_accepted_geometry|restore_accepted_after_motion|rollback_failed_planar_restore|checkpoint_state|prepare_qbmm_publication|serialize_qbmm_restart_impl|restore_qbmm_restart_impl)[(]"
    "^SimpleFluid::Reacting::LowMachMixtureSolver::SourceCorrectorExhausted::SourceCorrectorExhausted[(]"
    "^SimpleFluid::Reacting::LowMachPressureEquation::project[^ (]*[(]"
    "^SimpleFluid::Reacting::source_stage_detail::"
    "^SimpleFluid::Reacting::history_detail::"
    "^SimpleFluid::Reacting::low_mach_faces::"
    # Explicit QBMM reconstruction, stage exchange and packet arithmetic are solver implementation details.
    "^SimpleFluid::Reacting::qbmm_(linear|explicit|kinetic)_detail::"
    "^SimpleFluid::Reacting::population_source_detail::"
    "^SimpleFluid::detail::surface_species::"
    "^SimpleFluid::ClosedMixtureHeadspaceModel::(prospective|recover)[(]"
    "^SimpleFluid::ClosedMixtureHeadspaceModel::InventoryCandidate::"
    "^SimpleFluid::GrayDiffuseEnclosure::(evaluate|make_rhs|evaluate_radiosity)[(]"
    "^SimpleFluid::LumpedInnerCavityModel::(evaluate|preview|advance|evaluate_samples|preview_samples|prepare_surfaces|prepare_radiation|evaluate_trial|validate_trial_balance|vapor_mass_residual)[(]"
    "^SimpleFluid::VentedLumpedCavityModel::(preview|advance|prepare_step|energy_residual|evaluate_step)[(]"
    "^SimpleFluid::InnerCavityFieldInput::(evaluate|preview|advance|configure|rebuild_plan|sample|attach|validate_model|validate_result)[(]"
    "^SimpleFluid::LumpedInnerCavityDriver::(prepare|implicit_mass|evaluate_samples|preview_samples)[(]"
    "^SimpleFluid::PlanarFreeSurfaceModel::(install_collective_guards|local_stage|replicated_update|replicated_headspace|checked_callback_volume)[(]"
    "^SimpleFluid::ReactingGasModel<.*>[ ]*::(species_compartment_index|publish_species_history|validate_species_pressure_metadata|validate_species_candidate_pressure|set_species_absolute_pressure_offset)[(]"
    "^SimpleFluid::Reacting::LowMachMixtureSolver::ControllerLease::ControllerLease[(]SimpleFluid::Reacting::LowMachMixtureSolver[*], (unsigned long|unsigned long long)[)]$"
    "SimpleFluid::MultiphysicsSolverCoupler<.*>[ ]*::MultiphysicsSolverCoupler[(].*BoussinesqSolver<.*>&[)]$"
    "SimpleFluid::MultiphysicsSolverCoupler<.*>[ ]*::PlanarALEStep::"
    "SimpleFluid::MultiphysicsSolverCoupler<.*>[ ]*::BoussWallTrial::"
    "SimpleFluid::MultiphysicsSolverCoupler<.*>[ ]*::(prepare_bouss_wall_heat|validate_bouss_wall_heat|restore_bouss_wall_heat)[(]"
    "SimpleFluid::BoilingSourceModel<.*>[ ]*::(validate_void_inputs|limit_to_available_void|add_bulk_boiling|add_wall_boiling)[(]"
    "SimpleFluid::ScalarSourceDecayTransport<.*>[ ]*::(advance|validate_collective_configuration|validate_collective_advance_selection|validate_liquid_fraction_field|reconstruct_concentrations|transport|update_inventory_diagnostics|close_group_transport)[(]"
    "SimpleFluid::PrescribedHeatSource<.*>[ ]*::(require_uniform_value|require_uniform_configuration|copy_scaled_field|integrate|apply_base_profile|apply_time_multiplier)[(]"
    "SimpleFluid::ScalarVoidFractionModel<.*>[ ]*::(update_explicit|refresh_geometry|diffuse|restore_for_ale_replay|restore_state)[(]"
    "SimpleFluid::ReactingGasModel<.*>[ ]*::(advance|advance_species_fields|transport_scalar|transport_operator_group|transport_linear_solver_options|set_transport_linear_solver_options|restore_for_ale_replay|restore_state|restore_for_initialization_rollback|allocate_species_generation|invalidate_transport_values|prepare_scalar_transport|evaluate_transport_candidate|accept_transport_candidate|commit_step)[(]"
    "SimpleFluid::ReactingGasTransportDriver<.*>[ ]*::(TransportWorkspace::|synchronize_configuration[(]|observe_numeric_invalidation[(]|begin_stage[(]|begin_scalar_population[(]|transport_scalar[(]|transport_grouped[(]|transport_operator_group[(])"
    "SimpleFluid::LiquidMassInventory<.*>[ ]*::(updateVolumeFromStoredDensity)[(]"
    "SimpleFluid::PlanarALEBoundary<.*>[ ]*::(validate|validate_collective_controls)[(]"
    "^SimpleFluid::detail::"
    "^SimpleFluid::Meshes::DecomposedSemiStructuredTopology::(view|source_entity|position_in_view|lookup|band_for_local)[(]"
    "^SimpleFluid::Meshes::DecomposedOrthogonalTopology::(subtract|insert|count|finalize|flatten|expand|owned_face_local_id|owned_source_face|lookup|select|add_wrapped|shape)[(]"
    "^SimpleFluid::Meshes::DecomposedSemiStructuredTopology::(View|Group)::"
    "SimpleFluid::FluidSolver<.*>[ ]*::(run_momentum_predictor|global_sum|write_step_progress|run_pressure_correction|solve_coupled_krylov)[(]"
    "SimpleFluid::FluidSolver<.*>[ ]*::FluidSolver[(].*bool[)]$"
    "SimpleFluid::BoussinesqSolver<.*>[ ]*::(temperature_equation|stored_material_properties|stored_turbulence_model|physical_transport_enabled|solution_writer|solve_flow|momentum_transport_flux|advance_temperature_transport|stored_temperature_sources|refresh_physical_models|refresh_material_feedback|initialize_reacting_gas_state|update_void_fraction_models|active_alpha_g_field|active_alpha_l_field|ensure_scalar_void_fraction_model)[(]"
    "SimpleFluid::MultiphysicsSolverCoupler<.*>[ ]*::(momentum_transport_flux|temperature_transport_flux|temperature_transport_state|initialize_primary_state|refresh_geometry_dependent_models|append_material_feedback_fields|append_solution_fields|refresh_physical_models|refresh_material_feedback|initialize_reacting_gas_state|update_void_fraction_models|active_alpha_g_field|active_alpha_l_field|ensure_scalar_void_fraction_model|step_planar_ale|validate_step_coupling|validate_coupling_checkpoint|coupling_configuration_signature)[(]"
    "SimpleFluid::IncompressibleIsothermalSolver<.*>[ ]*::(isothermal_momentum_equation|isothermal_velocity_boundary_cache|isothermal_pressure_face_flux_workspace|isothermal_coupled_pressure_velocity_solver|stored_material_properties|stored_turbulence_model|solution_writer)[(]"
    "PhysicalModelTag"
    "SimpleFluid::PlanarALEMeshMotion<.*>[ ]*::(detect_family|current_axis_edges|geometry_edge_coordinates|geometry_edges_match|geometry_motion_available|geometry_motion_owned|claim_geometry_motion|release_geometry_motion|replace_axis_edges|candidate_axis_edges|candidate_geometry_edges|capture_cell_volumes|capture_face_centroids|validate_collective_construction|validate_collective_trial|validate_collective_transaction|stage_restart_geometry|swap_restart_axis_update|begin_trial_impl|compute_trial_state|rollback_impl|reset_stationary_state|reset_stationary_diagnostics)[(]"
    "^SimpleFluid::MeshHandle<.*>[ ]*::(require_mesh|checked_local|checked_global_ids|local_output_filename|add_geometry_cell_data|collect_vtu_points|write_vtu|legacy_vtu_topology|orthogonal_vtu_topology|semi_structured_vtu_topology|unstructured_vtu_topology|geometry_cell_lid|geometry_face_lid|visit_geometry_cell|visit_geometry_face|adjacent_cell|cell_local_id|face_local_id|initialize_orthogonal|initialize_semi_structured|initialize_contiguous_native_maps|initialize_unstructured|initialize_stk|initialize_serial|initialize_cells|initialize_faces|initialize_indexer|initialize_cell_faces|materialize_legacy_indexer|initialize_boundary_batches|make_map|create_maps|check_cell|check_face|visit_indexed_cell|visit_indexed_face|geometry_to_local_cell|geometry_to_local_face)[(]"
    "SimpleFluid::VesselVolumeMap::boundAndEvaluate[(]"
    "SimpleFluid::(ConstantAreaVesselVolumeMap|TabulatedVesselVolumeMap)::(volumeBelowInRange|areaAtInRange|levelForVolumeInRange|heightSegment|volumeSegment)[(]"
    "SimpleFluid::PlanarFreeSurfaceModel::(solveClosure|solveVented|solveClosed|evaluateClosedTrial|makeDiagnostics|validateUpdate)[(]"
    "SimpleFluid::BoussinesqMomentumEquation<.*>[ ]*::select_dynamic_viscosity[(]"
    "SimpleFluid::IncompressibleMomentumEquation<.*>[ ]*::validate_transport_inputs[(]"
    "^SimpleFluid::(IncompressibleMomentumEquation|BoussinesqMomentumEquation|VariableDensityMomentumEquation)<.*>[ ]*::advance[^ (]*[(]"
    "^SimpleFluid::(IncompressibleMomentumEquation|BoussinesqMomentumEquation)<.*>[ ]*::assemble(_physical)?_system[(]"
    "^SimpleFluid::TemperatureDiffusionEquation<.*>[ ]*::(advance_semi_implicit[^ (]*|advance_physical|advance_prepared|prepare_physical_advance|prepared_[^ (]*|assemble_steady_physical)[(]"
    "^SimpleFluid::SolidHeatConductionEquation<.*>[ ]*::(advance[^ (]*|prepare_advance|prepared_[^ (]*)[(]"
    "SimpleFluid::FVM::detail::PrescribedFluxResponsePlan<"
    "^SimpleFluid::CoupledPressureVelocitySolver<.*>[ ]*::prepare_numeric_generation[(]"
    "^SimpleFluid::PressureProjectionEquation<.*>[ ]*::(require_owned_cell_map|project[^ (]*|solve|rebuild_matrix)[(]"
    "^SimpleFluid::PressureProjectionDriver<.*>[ ]*::(require_owned_cell_map|project_impl)[(]"
    "SimpleFluid::TurbulenceModel<.*>[ ]*::(State|PreparedConfiguration|PreparedStep)::"
    "SimpleFluid::TurbulenceModel<.*>[ ]*::(advance|advance_impl|configure|evaluate_diagnostics|prepare_configuration|accept_configuration|prepare_step|make_diagnostic_model|require_state|stage_effective_properties|stage_menter_eddy_viscosity|commit_effective_properties)[(]"
    "SimpleFluid::TurbulenceScalarTransportEquation<.*>[ ]*::(advance[^ (]*|evaluate_diagnostics|run|validate_and_floor)[(]"
    "SimpleFluid::PoissonWallDistanceEquation<.*>[ ]*::(solve|close|validate_potential|recover_distance)[(]"
    "SimpleFluid::TurbulenceWallTreatment<.*>[ ]*::Evaluation::(Evaluation|check_owned_cell)[(]"
    "SimpleFluid::TurbulenceWallTreatment<.*>[ ]*::(initialize|validate_velocity_cache)[(]"
    "SimpleFluid::AdaptiveSteadyStateController::adapted_time_step[(]"
    "SimpleFluid::SteadyStateFieldMonitor<.*>[ ]*::(require_mesh|require_field_mesh|capture_current_state)[(]")

set(simplefluid_forbidden_api_symbols)
foreach(simplefluid_demangled_symbol IN LISTS simplefluid_demangled_symbols)
    foreach(simplefluid_forbidden_api_pattern
            IN LISTS simplefluid_forbidden_api_patterns)
        if(simplefluid_demangled_symbol MATCHES
           "${simplefluid_forbidden_api_pattern}")
            list(APPEND simplefluid_forbidden_api_symbols
                 "${simplefluid_demangled_symbol}")
            break()
        endif()
    endforeach()
endforeach()

# DIC's public interface is shared by solver and header-defined Belos users.
# Its private helpers remain subject to the detail-namespace prohibition.
list(FILTER simplefluid_forbidden_api_symbols EXCLUDE REGEX
    "^SimpleFluid::detail::DICPreconditioner<.*>[ ]*::(DICPreconditioner|~DICPreconditioner|apply|getDomainMap|getRangeMap)[(]")
# ScaledLinearOperator crosses the executable/DSO boundary through a
# header-visible wrapper, so its explicit DSO instantiation exports the key
# function, vtable and type information that consumers reference.
list(FILTER simplefluid_forbidden_api_symbols EXCLUDE REGEX
    "^SimpleFluid::detail::ScaledLinearOperator<.*>[ ]*::(ScaledLinearOperator|~ScaledLinearOperator|apply|getDomainMap|getRangeMap|hasTransposeApply|scaled_crs_matrix|crs_scale)[(]")

set(simplefluid_required_api_patterns
    "^SimpleFluid::detail::DICPreconditioner<.*>[ ]*::DICPreconditioner[(]"
    "^SimpleFluid::detail::DICPreconditioner<.*>[ ]*::apply[(]"
    # Cross-DSO unwrapping compares the vtable/typeinfo owned by this DSO.
    "^typeinfo for SimpleFluid::detail::ScaledLinearOperator<"
    "^vtable for SimpleFluid::detail::ScaledLinearOperator<"
    "^SimpleFluid::BubbleGasPhysics::advance_microbubble_substep[(]"
    "^SimpleFluid::BubbleGasPhysics::advance_upper_bubble_population[(]"
    "^SimpleFluid::BoilingSourceModel<.*>[ ]*::update[(]"
    "^SimpleFluid::ScalarSourceDecayDriver<.*>[ ]*::advance[(]"
    "^SimpleFluid::ScalarVoidFractionDriver<.*>[ ]*::advance[(]"
    "^SimpleFluid::PrescribedHeatSource<.*>[ ]*::initialize_gaussian[(]"
    "^SimpleFluid::ReactingGasTransportDriver<.*>[ ]*::advance[(]"
    "^SimpleFluid::LiquidMassInventory<.*>[ ]*::previewCellwiseAdvance[(]"
    "^SimpleFluid::VolumeContinuityModel<.*>[ ]*::preview[(]"
    "^SimpleFluid::PlanarALEBoundary<.*>[ ]*::apply_kinematic_velocity[(]"
    "^SimpleFluid::CoupledBlockOperator<.*>[ ]*::CoupledBlockOperator[(]"
    "^SimpleFluid::CoupledBlockOperator<.*>[ ]*::apply[(]"
    "^SimpleFluid::FluidSolver<.*>[ ]*::step[(][)]$"
    "^SimpleFluid::FluidSolver<.*>[ ]*::run[(]int[)]$"
    "^SimpleFluid::FluidSolver<.*>[ ]*::pressure[(][)]$"
    "^SimpleFluid::FluidSolver<.*>[ ]*::pressure_corrected_face_fluxes[(][)] const$"
    "^SimpleFluid::BoussinesqSolver<.*>[ ]*::step[(][)]$"
    "^SimpleFluid::BoussinesqSolver<.*>[ ]*::temperature[(][)]$"
    # libc++ names shared_ptr inside its versioned inline ABI namespace.
    "^SimpleFluid::MultiphysicsSolverCoupler<.*>[ ]*::MultiphysicsSolverCoupler[(]std::(__[0-9]+::)?shared_ptr<SimpleFluid::BoussinesqSolver<.*>[ ]*>[)]$"
    "^SimpleFluid::MultiphysicsSolverCoupler<.*>[ ]*::step[(][)]$"
    "^SimpleFluid::MultiphysicsSolverCoupler<.*>[ ]*::configure_reacting_gas[(]"
    "^SimpleFluid::MultiphysicsSolverCoupler<.*>[ ]*::configure_free_surface[(]"
    "^SimpleFluid::MultiphysicsSolverCoupler<.*>[ ]*::create_coupling_checkpoint[(][)]$"
    "^SimpleFluid::MultiphysicsSolverCoupler<.*>[ ]*::restore_coupling_checkpoint[(]"
    "^SimpleFluid::MultiphysicsSolverCoupler<.*>[ ]*::accept_coupling_checkpoint[(]"
    "^SimpleFluid::MultiphysicsSolverCoupler<.*>[ ]*::validate_coupling_checkpoint_acceptance[(]"
    "^SimpleFluid::MultiphysicsSolverCoupler<.*>[ ]*::set_thermal_step_participant[(]"
    "^SimpleFluid::IncompressibleIsothermalSolver<.*>[ ]*::step[(][)]$"
    "^SimpleFluid::WallDistanceSolveDriver<.*>[ ]*::solve[(]"
    "^SimpleFluid::TurbulenceScalarSolveDriver<.*>[ ]*::advance[(]"
    "^SimpleFluid::TurbulenceScalarSolveDriver<.*>[ ]*::evaluate_diagnostics[(]"
    "^SimpleFluid::TurbulenceSolveDriver<.*>[ ]*::evaluate_diagnostics[(]"
    "^SimpleFluid::CoupledPressureVelocitySolver<.*>[ ]*::solve[(]"
    "^SimpleFluid::CoupledPressureVelocitySolver<.*SimpleFluid::MeshHandle<.*>[ ]*::solve[(]"
    "^SimpleFluid::TurbulenceSolveDriver<.*SimpleFluid::MeshHandle<.*>[ ]*::advance[(]"
    "^SimpleFluid::AdaptiveSteadyStateController::observe[(]"
    "^SimpleFluid::AdaptiveSteadyStateController::observe[(].*, bool, bool[)]$"
    "^SimpleFluid::AdaptiveLinearToleranceController::observe[(]"
    "^SimpleFluid::AdaptiveLinearToleranceController::current_linear_tolerance[(]"
    "^SimpleFluid::AdaptiveLinearToleranceController::full_accuracy_requested[(]")
set(simplefluid_missing_api_patterns)
foreach(simplefluid_required_api_pattern
        IN LISTS simplefluid_required_api_patterns)
    set(simplefluid_found_required_api FALSE)
    foreach(simplefluid_demangled_symbol IN LISTS simplefluid_demangled_symbols)
        if(simplefluid_demangled_symbol MATCHES
           "${simplefluid_required_api_pattern}")
            set(simplefluid_found_required_api TRUE)
            break()
        endif()
    endforeach()
    if(NOT simplefluid_found_required_api)
        list(APPEND simplefluid_missing_api_patterns
             "${simplefluid_required_api_pattern}")
    endif()
endforeach()

# Exact-count anchors distinguish overload families that a broad method-name
# match cannot. Constructor counts are two because the Itanium ABI emits both
# complete-object and base-object constructor entry points for concrete classes.
# Counts may list alternatives for compiler-dependent abstract/inline-only entries.
set(simplefluid_required_exact_api_patterns)
set(simplefluid_required_exact_api_counts)
macro(simplefluid_require_exact_api simplefluid_pattern simplefluid_count)
    list(APPEND simplefluid_required_exact_api_patterns
         "${simplefluid_pattern}")
    list(APPEND simplefluid_required_exact_api_counts
         "${simplefluid_count}")
endmacro()

# Cavity solves now enter through the solver drivers. Match the full
# signatures across standard libraries and size_t spellings.
set(simplefluid_dynamic_extent "18446744073709551615u(l|ll)")
set(simplefluid_cavity_factors "std::(__[0-9]+::)?span<double const, ${simplefluid_dynamic_extent}>")
set(simplefluid_cavity_surfaces "std::(__[0-9]+::)?span<SimpleFluid::InnerCavitySurface const, ${simplefluid_dynamic_extent}>")
set(simplefluid_radiosity_vector "std::(__[0-9]+::)?vector<double, std::(__[0-9]+::)?allocator<double>[ ]*>")
simplefluid_require_exact_api(
    "^SimpleFluid::GrayDiffuseEnclosureDriver::GrayDiffuseEnclosureDriver[(]${simplefluid_radiosity_vector}, ${simplefluid_radiosity_vector}, ${simplefluid_radiosity_vector}[)]$" 2)
simplefluid_require_exact_api(
    "^SimpleFluid::GrayDiffuseEnclosureDriver::evaluate[(]${simplefluid_cavity_factors}, double[)] const$" 1)
foreach(simplefluid_cavity_operation IN ITEMS evaluate preview advance)
    if(simplefluid_cavity_operation STREQUAL "advance")
        set(simplefluid_cavity_model "SimpleFluid::LumpedInnerCavityModel&")
    else()
        set(simplefluid_cavity_model "SimpleFluid::LumpedInnerCavityModel const&")
    endif()
    if(simplefluid_cavity_operation STREQUAL "evaluate")
        set(simplefluid_cavity_time "")
    else()
        set(simplefluid_cavity_time "double, ")
    endif()
    simplefluid_require_exact_api(
        "^SimpleFluid::LumpedInnerCavityDriver::${simplefluid_cavity_operation}[(]${simplefluid_cavity_model}, ${simplefluid_cavity_time}${simplefluid_cavity_surfaces}, ${simplefluid_cavity_factors}[)] const$" 1)
    simplefluid_require_exact_api(
        "^SimpleFluid::LumpedInnerCavityCouplingDriver::${simplefluid_cavity_operation}[(]${simplefluid_cavity_model}, ${simplefluid_cavity_time}SimpleFluid::InnerCavityFieldInput const&, ${simplefluid_cavity_factors}[)] const$" 1)
endforeach()
simplefluid_require_exact_api(
    "^SimpleFluid::VentedLumpedCavityDriver::preview[(]SimpleFluid::VentedLumpedCavityModel const&, double, double, ${simplefluid_cavity_surfaces}[)] const$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::VentedLumpedCavityDriver::advance[(]SimpleFluid::VentedLumpedCavityModel&, double, double, ${simplefluid_cavity_surfaces}[)] const$" 1)

# must contain no solver/controller/caloric exports from that path; reusable FVM
# geometry and transport kernels are audited separately in their owning library.

# The standalone reacting schema adds exactly 21 reviewed definitions across
# 18 signatures: SpeciesCatalog (7), ReactionMechanism (6), CellSpeciesState
# (6), SpeciesSourceLedger::thermal_energy (1), and advance_reactions (1).
# Constructors contribute both complete-object and base-object ABI entries.
# Match their complete argument lists, including libc++ inline namespaces.
set(simplefluid_reacting_schema_public_symbol_budget 21)
set(simplefluid_reviewed_reacting_api_patterns)
macro(simplefluid_require_reacting_api simplefluid_pattern simplefluid_count)
    list(APPEND simplefluid_reviewed_reacting_api_patterns "${simplefluid_pattern}")
    simplefluid_require_exact_api("${simplefluid_pattern}" "${simplefluid_count}")
endmacro()
set(simplefluid_reacting_catalog_vector_pattern
    "std::(__[0-9]+::)?vector<SimpleFluid::Reacting::SpeciesDefinition, std::(__[0-9]+::)?allocator<SimpleFluid::Reacting::SpeciesDefinition>[ ]*>")
set(simplefluid_reacting_reaction_vector_pattern
    "std::(__[0-9]+::)?vector<SimpleFluid::Reacting::ReactionDefinition, std::(__[0-9]+::)?allocator<SimpleFluid::Reacting::ReactionDefinition>[ ]*>")
set(simplefluid_reacting_catalog_pointer_pattern
    "std::(__[0-9]+::)?shared_ptr<SimpleFluid::Reacting::SpeciesCatalog const>")
set(simplefluid_reacting_string_view_pattern
    "std::(__[0-9]+::)?basic_string_view<char, std::(__[0-9]+::)?char_traits<char>[ ]*>")
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::SpeciesCatalog::SpeciesCatalog[(]${simplefluid_reacting_catalog_vector_pattern}, (unsigned long|unsigned long long)[)]$" 2)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::SpeciesCatalog::species[(][)] const$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::SpeciesCatalog::index[(]unsigned int[)] const$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::SpeciesCatalog::revision[(][)] const$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::SpeciesCatalog::fingerprint[(][)] const$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::SpeciesCatalog::allows[(]unsigned int, SimpleFluid::Reacting::SpeciesPhase[)] const$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::ReactionMechanism::ReactionMechanism[(]${simplefluid_reacting_catalog_pointer_pattern}, ${simplefluid_reacting_reaction_vector_pattern}, SimpleFluid::Reacting::EnergyConvention[)]$" 2)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::ReactionMechanism::catalog[(][)] const$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::ReactionMechanism::reactions[(][)] const$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::ReactionMechanism::index[(]unsigned int[)] const$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::ReactionMechanism::energy_convention[(][)] const$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::CellSpeciesState::CellSpeciesState[(]SimpleFluid::Reacting::SpeciesCatalog const&[)]$" 2)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::CellSpeciesState::amount[(]SimpleFluid::Reacting::SpeciesCatalog const&, unsigned int, SimpleFluid::Reacting::SpeciesPhase, ${simplefluid_reacting_string_view_pattern}[)] const$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::CellSpeciesState::phase_amount[(]SimpleFluid::Reacting::SpeciesCatalog const&, unsigned int, SimpleFluid::Reacting::SpeciesPhase[)] const$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::CellSpeciesState::set_amount[(]SimpleFluid::Reacting::SpeciesCatalog const&, unsigned int, SimpleFluid::Reacting::SpeciesPhase, double, ${simplefluid_reacting_string_view_pattern}[)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::CellSpeciesState::validate[(]SimpleFluid::Reacting::SpeciesCatalog const&[)] const$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::SpeciesSourceLedger::thermal_energy[(][)] const$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::advance_reactions[(]SimpleFluid::Reacting::ReactionMechanism const&, SimpleFluid::Reacting::CellSpeciesState const&, SimpleFluid::Reacting::ReactionEnvironment const&, double, SimpleFluid::Reacting::ReactionSourceInput const&, SimpleFluid::Reacting::ReactionAdvanceOptions const&[)]$" 1)

# Composition-aware caloric providers replace the five scalar-liquid definitions.
# Q8b adds the immutable built-in ideal-gas parameter query used in forced restart binding.
set(simplefluid_reacting_thermodynamic_public_symbol_budget 14)
set(simplefluid_reacting_const_double_span
    "std::(__[0-9]+::)?span<double const, [0-9]+u?l*>")
set(simplefluid_reacting_phase_span
    "std::(__[0-9]+::)?span<SimpleFluid::Reacting::PhaseThermalState const, [0-9]+u?l*>")
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::MixtureThermodynamics::MixtureThermodynamics[(]${simplefluid_reacting_catalog_pointer_pattern}, SimpleFluid::Reacting::ThermodynamicBounds, SimpleFluid::Reacting::EOSKind, std::(__[0-9]+::)?function<SimpleFluid::Reacting::MixtureThermodynamicPoint [(]double, double, ${simplefluid_reacting_const_double_span}[)]>, SimpleFluid::Reacting::EnergyConvention, std::(__[0-9]+::)?function<.* [(]double, double, ${simplefluid_reacting_const_double_span}[)]>[)]$" 2)
foreach(simplefluid_thermodynamic_query IN ITEMS bounds catalog kind energy_convention builtin_ideal_gas_identity)
    simplefluid_require_reacting_api(
        "^SimpleFluid::Reacting::MixtureThermodynamics::${simplefluid_thermodynamic_query}[(][)] const$" 1)
endforeach()
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::MixtureThermodynamics::evaluate[(]double, double, ${simplefluid_reacting_const_double_span}[)] const$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::make_ideal_gas_mixture[(]${simplefluid_reacting_catalog_pointer_pattern}, std::(__[0-9]+::)?vector<SimpleFluid::Reacting::IdealGasCaloricSpecies, .*>, SimpleFluid::Reacting::ThermodynamicBounds, SimpleFluid::Reacting::EnergyConvention, double, std::(__[0-9]+::)?function<.* [(]double, double, ${simplefluid_reacting_const_double_span}[)]>[)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::make_linear_compressible_mixture_liquid[(]${simplefluid_reacting_catalog_pointer_pattern}, SimpleFluid::Reacting::ThermodynamicBounds, std::(__[0-9]+::)?function<SimpleFluid::Reacting::LinearCompressibleMixtureLiquid [(]${simplefluid_reacting_const_double_span}[)]>, SimpleFluid::Reacting::EnergyConvention[)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::recover_phase_temperatures[(]${simplefluid_reacting_phase_span}, double, SimpleFluid::Reacting::PhaseThermalMode[)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::solve_phase_pressure[(]${simplefluid_reacting_phase_span}, double, double, double, double, SimpleFluid::Reacting::PhaseThermalMode[)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::solve_bubble_radius[(]SimpleFluid::Reacting::MixtureThermodynamics const&, ${simplefluid_reacting_const_double_span}, double, double, double, double, double, double[)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::preview_interphase_exchange[(]${simplefluid_reacting_phase_span}, (unsigned long|unsigned long long), (unsigned long|unsigned long long), std::(__[0-9]+::)?function<SimpleFluid::Reacting::InterphaseExchange [(]SimpleFluid::Reacting::PhaseThermalState const&, SimpleFluid::Reacting::MixtureThermodynamicPoint const&, SimpleFluid::Reacting::PhaseThermalState const&, SimpleFluid::Reacting::MixtureThermodynamicPoint const&[)]> const&, SimpleFluid::Reacting::PhaseThermalMode[)]$" 1)

# Caloric feasibility adds five functions (including two constructor entries)
# and up to three RTTI/vtable definitions of its typed unresolved error.
# The original EOS constructor and every earlier thermodynamic anchor remain.
set(simplefluid_caloric_domain_public_symbol_budget 8)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::MixtureThermodynamics::MixtureThermodynamics[(]${simplefluid_reacting_catalog_pointer_pattern}, SimpleFluid::Reacting::ThermodynamicBounds, SimpleFluid::Reacting::EOSKind, SimpleFluid::Reacting::EnthalpyPressureDependence, std::(__[0-9]+::)?function<SimpleFluid::Reacting::MixtureThermodynamicPoint [(]double, double, ${simplefluid_reacting_const_double_span}[)]>, SimpleFluid::Reacting::EnergyConvention, std::(__[0-9]+::)?function<.* [(]double, double, ${simplefluid_reacting_const_double_span}[)]>[)]$" 2)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::MixtureThermodynamics::enthalpy_pressure_dependence[(][)] const$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::exact_caloric_pressure_domain[(]SimpleFluid::Reacting::CaloricPressureQuery const&[)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::evaluate_caloric_pressure_margins[(]SimpleFluid::Reacting::CaloricPressureQuery const&, double[)]$" 1)
foreach(simplefluid_caloric_rtti IN ITEMS "typeinfo for" "typeinfo name for" "vtable for")
    set(simplefluid_caloric_rtti_count 1)
    if(simplefluid_caloric_rtti STREQUAL "vtable for")
        # An inline-only exception has no key function; Clang can omit its
        # unused vtable in Release while retaining the cross-DSO catch RTTI.
        set(simplefluid_caloric_rtti_count "0|1")
    endif()
    simplefluid_require_exact_api(
        "^${simplefluid_caloric_rtti} SimpleFluid::Reacting::CaloricDomainUnresolved$" "${simplefluid_caloric_rtti_count}")
endforeach()

# The distributed face adapter stays private. Its pure finite-counter packet
# kernel adds exactly one public function; raw reaction receipts are aggregates.
set(simplefluid_species_diffusion_public_symbol_budget 2)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::preview_species_diffusion[(]SimpleFluid::Reacting::SpeciesCatalog const&, std::(__[0-9]+::)?span<SimpleFluid::Reacting::CellSpeciesState const, [0-9]+u?l*>, SimpleFluid::Reacting::SpeciesDiffusionBinding const&, std::(__[0-9]+::)?span<SimpleFluid::Reacting::CanonicalDiffusionFace const, [0-9]+u?l*>[)]$" 1)

# The explicit local-predecessor overload retains the original represented-state API.
set(simplefluid_raw_amount_array
    "std::(__[0-9]+::)?array<long double, 2u?l*>")
set(simplefluid_raw_amount_vector
    "std::(__[0-9]+::)?vector<${simplefluid_raw_amount_array}, std::(__[0-9]+::)?allocator<${simplefluid_raw_amount_array}[ ]*>[ ]*>")
set(simplefluid_raw_amount_span
    "std::(__[0-9]+::)?span<${simplefluid_raw_amount_vector} const, [0-9]+u?l*>")
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::preview_species_diffusion[(]SimpleFluid::Reacting::SpeciesCatalog const&, std::(__[0-9]+::)?span<SimpleFluid::Reacting::CellSpeciesState const, [0-9]+u?l*>, SimpleFluid::Reacting::SpeciesDiffusionBinding const&, std::(__[0-9]+::)?span<SimpleFluid::Reacting::CanonicalDiffusionFace const, [0-9]+u?l*>, ${simplefluid_raw_amount_span}[)]$" 1)

# Sixteen native field-model operations, three native inventory-follower
# operations and one pure multispecies population kernel: exactly 20 definitions.
set(simplefluid_species_adapters_public_symbol_budget 20)
foreach(simplefluid_model_query IN ITEMS species_enabled source_ledgers population_ledgers escape_ledgers
        thermal_source material_volume_source liquid_mass_density pure_liquid_density)
    simplefluid_require_exact_api(
        "^SimpleFluid::ReactingGasModel<.*SimpleFluid::MeshHandle<.*>[ ]*::${simplefluid_model_query}[(][)] const$" 1)
endforeach()
simplefluid_require_exact_api(
    "^SimpleFluid::ReactingGasModel<.*SimpleFluid::MeshHandle<.*>[ ]*::initialize_species[(]std::(__[0-9]+::)?span<SimpleFluid::Reacting::CellSpeciesState const, [0-9]+u?l*>, std::(__[0-9]+::)?span<std::(__[0-9]+::)?vector<double, .* const, [0-9]+u?l*>[)]$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::ReactingGasModel<.*SimpleFluid::MeshHandle<.*>[ ]*::species_field[(]unsigned int, SimpleFluid::Reacting::SpeciesPhase, ${simplefluid_reacting_string_view_pattern}[)] const$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::ReactingGasModel<.*SimpleFluid::MeshHandle<.*>[ ]*::cell_species_state[(]int[)] const$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::ReactingGasModel<.*SimpleFluid::MeshHandle<.*>[ ]*::cell_species_state[(]int, double[)] const$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::ReactingGasModel<.*SimpleFluid::MeshHandle<.*>[ ]*::population_number_field[(]${simplefluid_reacting_string_view_pattern}[)] const$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::ReactingGasModel<.*SimpleFluid::MeshHandle<.*>[ ]*::global_species_moles[(]unsigned int[)] const$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::ReactingGasModel<.*SimpleFluid::MeshHandle<.*>[ ]*::refresh_species_thermodynamics[(]double, .* const&, .* const&, .* const&, SimpleFluid::MaterialPropertyFields<.*>[ ]*const&[)]$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::ReactingGasModel<.*SimpleFluid::MeshHandle<.*>[ ]*::liquid_volume[(]int[)] const$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::LiquidMassInventory<.*SimpleFluid::MeshHandle<.*>[ ]*::speciesBound[(][)] const$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::LiquidMassInventory<.*SimpleFluid::MeshHandle<.*>[ ]*::initializeFromSpecies[(].* const&, .* const&[)]$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::LiquidMassInventory<.*SimpleFluid::MeshHandle<.*>[ ]*::previewSpeciesMass[(].* const&, .* const&, double, double, SimpleFluid::FVM::ALEControlVolumeState const[*][)]$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::BubbleGasPhysics::advance_multispecies_population_exchange[(]SimpleFluid::Reacting::SpeciesCatalog const&, SimpleFluid::Reacting::CellSpeciesState const&, std::(__[0-9]+::)?vector<SimpleFluid::BubbleGasPhysics::PopulationNumberState, .* const&, SimpleFluid::Reacting::ReactionEnvironment const&, SimpleFluid::BubbleGasPhysics::MultispeciesPopulationPacket const&[)]$" 1)

set(simplefluid_stage3_std "std::(__[0-9]+::)?")
set(simplefluid_surface_string
    "std::(__[0-9]+::|__cxx11::)?basic_string<char, ${simplefluid_stage3_std}char_traits<char>, ${simplefluid_stage3_std}allocator<char>[ ]*>")
set(simplefluid_population_process_public_symbol_budget 6)
set(simplefluid_bubble_ns "SimpleFluid::BubbleGasPhysics::")
set(simplefluid_bubble_context "${simplefluid_bubble_ns}MultispeciesPopulationContext const&")
set(simplefluid_bubble_rate "${simplefluid_stage3_std}function<double [(]${simplefluid_bubble_context}[)]>")
set(simplefluid_bubble_process "${simplefluid_stage3_std}function<${simplefluid_bubble_ns}MultispeciesPopulationPacket [(]${simplefluid_bubble_context}, double[)]>")
set(simplefluid_bubble_molar_rate "${simplefluid_bubble_ns}SpeciesMolarRate")
set(simplefluid_bubble_film_law "${simplefluid_bubble_ns}SpeciesFilmLaw")
foreach(element IN ITEMS process molar_rate film_law)
    set(element_pattern "${simplefluid_bubble_${element}}")
    set(simplefluid_bubble_${element}_vector
        "${simplefluid_stage3_std}vector<${element_pattern}, ${simplefluid_stage3_std}allocator<${element_pattern}[ ]*>[ ]*>")
endforeach()
macro(simplefluid_require_population_process name parameters)
    simplefluid_require_exact_api("^${simplefluid_bubble_ns}${name}[(]" 1)
    simplefluid_require_exact_api("^${simplefluid_bubble_ns}${name}[(]${parameters}[)]$" 1)
endmacro()
simplefluid_require_population_process(compose_population_processes "${simplefluid_bubble_process_vector}")
simplefluid_require_population_process(make_nucleation_process
    "${simplefluid_surface_string}, ${simplefluid_bubble_molar_rate_vector}, ${simplefluid_bubble_rate}")
simplefluid_require_population_process(make_population_number_process
    "${simplefluid_surface_string}, ${simplefluid_bubble_rate}, ${simplefluid_bubble_rate}")
simplefluid_require_population_process(make_population_dissolution_process
    "${simplefluid_surface_string}, ${simplefluid_bubble_rate}")
simplefluid_require_population_process(make_population_conversion_process
    "${simplefluid_surface_string}, ${simplefluid_surface_string}, ${simplefluid_bubble_rate}")
simplefluid_require_population_process(make_film_transfer_process
    "${simplefluid_surface_string}, ${simplefluid_bubble_film_law_vector}")

# Keep the fixed reviewed low-Mach allowance, including its original five
# variable-density momentum definitions. The phase 2A closure and driver
# entry points are checked individually against the existing image ceiling.
set(simplefluid_low_mach_public_symbol_budget 48)
set(simplefluid_stage3_size "(unsigned long|unsigned long long)")
set(simplefluid_stage3_native_mesh
    "SimpleFluid::MeshHandle<SimpleFluid::TpetraTypes<.*>[ ]*>")
set(simplefluid_stage3_eos_pointer
    "${simplefluid_stage3_std}shared_ptr<SimpleFluid::Reacting::MixtureThermodynamics const>")
set(simplefluid_stage3_eos_vector
    "${simplefluid_stage3_std}vector<${simplefluid_stage3_eos_pointer}, ${simplefluid_stage3_std}allocator<${simplefluid_stage3_eos_pointer}[ ]*>[ ]*>")
set(simplefluid_stage3_sources_vector
    "${simplefluid_stage3_std}vector<SimpleFluid::Reacting::LowMachMixtureSolver::CellSources, ${simplefluid_stage3_std}allocator<SimpleFluid::Reacting::LowMachMixtureSolver::CellSources>[ ]*>")
set(simplefluid_stage3_controller_pointer
    "SimpleFluid::Reacting::LowMachMixtureSolver::ControllerLease const[*]")
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::LowMachMixtureSolver::LowMachMixtureSolver[(]${simplefluid_stage3_std}shared_ptr<${simplefluid_stage3_native_mesh} const>, ${simplefluid_stage3_eos_vector}, SimpleFluid::Reacting::LowMachMixtureSolver::Options[)]$" 2)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::LowMachMixtureSolver::~LowMachMixtureSolver[(][)]$" 2)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::LowMachMixtureSolver::ControllerLease::ControllerLease[(]SimpleFluid::Reacting::LowMachMixtureSolver::ControllerLease&&[)]$" 2)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::LowMachMixtureSolver::ControllerLease::operator=[(]SimpleFluid::Reacting::LowMachMixtureSolver::ControllerLease&&[)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::LowMachMixtureSolver::ControllerLease::~ControllerLease[(][)]$" 2)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::LowMachMixtureSolver::acquire_controller[(][)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::LowMachMixtureSolver::initialize[(]SimpleFluid::Reacting::LowMachMixtureSolver::State, ${simplefluid_stage3_controller_pointer}[)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::LowMachMixtureSolver::preview[(]double, ${simplefluid_stage3_sources_vector} const&, ${simplefluid_stage3_controller_pointer}[)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::LowMachMixtureSolver::commit[(]SimpleFluid::Reacting::LowMachMixtureSolver::Trial const&, ${simplefluid_stage3_controller_pointer}[)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::LowMachMixtureSolver::advance[(]double, ${simplefluid_stage3_sources_vector} const&[)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::LowMachMixtureSolver::restore[(]SimpleFluid::Reacting::LowMachMixtureSolver::Checkpoint const&, ${simplefluid_stage3_controller_pointer}[)]$" 1)
foreach(simplefluid_stage3_solver_query IN ITEMS
        initialized mesh options state diagnostics checkpoint volume_flux density velocity)
    simplefluid_require_reacting_api(
        "^SimpleFluid::Reacting::LowMachMixtureSolver::${simplefluid_stage3_solver_query}[(][)] const$" 1)
endforeach()

# Pressure correction uses native scalar-cell, scalar-face and vector-cell fields;
# retain the complete field order rather than accepting arbitrary project overloads.
set(simplefluid_stage3_scalar_cell
    "SimpleFluid::FieldStored<SimpleFluid::Field<double, SimpleFluid::CellLocation>, SimpleFluid::TpetraTypes<.*>, ${simplefluid_stage3_native_mesh}[ ]*>")
set(simplefluid_stage3_scalar_face
    "SimpleFluid::FieldStored<SimpleFluid::Field<double, SimpleFluid::FaceLocation>, SimpleFluid::TpetraTypes<.*>, ${simplefluid_stage3_native_mesh}[ ]*>")
set(simplefluid_stage3_vector_cell
    "SimpleFluid::FieldStored<SimpleFluid::Field<SimpleFluid::vec3<double>, SimpleFluid::CellLocation>, SimpleFluid::TpetraTypes<.*>, ${simplefluid_stage3_native_mesh}[ ]*>")
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::LowMachPressureEquation::LowMachPressureEquation[(]${simplefluid_stage3_std}shared_ptr<${simplefluid_stage3_native_mesh} const>[)]$" 2)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::LowMachPressureEquation::~LowMachPressureEquation[(][)]$" 2)
set(simplefluid_low_mach_pressure_equation "SimpleFluid::Reacting::LowMachPressureEquation")
set(simplefluid_low_mach_pressure_driver "SimpleFluid::Reacting::LowMachPressureDriver")
set(simplefluid_low_mach_pressure_modes)
foreach(simplefluid_low_mach_mode IN ITEMS Closed ClosedWithEos Material KineticMaterial MaterialALE AnchoredMaterialALE)
    list(APPEND simplefluid_low_mach_pressure_modes "${simplefluid_low_mach_pressure_equation}::${simplefluid_low_mach_mode}")
endforeach()
list(JOIN simplefluid_low_mach_pressure_modes ", " simplefluid_low_mach_pressure_mode_list)
set(simplefluid_low_mach_pressure_mode
    "${simplefluid_stage3_std}variant<${simplefluid_low_mach_pressure_mode_list}>")
set(simplefluid_low_mach_pressure_input
    "${simplefluid_low_mach_pressure_equation}::Input const&, ${simplefluid_low_mach_pressure_mode} const&")
simplefluid_require_reacting_api(
    "^${simplefluid_low_mach_pressure_equation}::close[(]${simplefluid_low_mach_pressure_input}, double[)] const$" 1)
simplefluid_require_reacting_api(
    "^${simplefluid_low_mach_pressure_equation}::recover_candidate[(]${simplefluid_low_mach_pressure_equation}::Closure const&, ${simplefluid_stage3_scalar_cell} const&, ${simplefluid_low_mach_pressure_equation}::State const&, ${simplefluid_low_mach_pressure_equation}::RecoveryScratch const&[)] const$" 1)
simplefluid_require_reacting_api(
    "^${simplefluid_low_mach_pressure_driver}::LowMachPressureDriver[(]${simplefluid_stage3_std}shared_ptr<${simplefluid_stage3_native_mesh} const>[)]$" 2)
simplefluid_require_reacting_api(
    "^${simplefluid_low_mach_pressure_driver}::~LowMachPressureDriver[(][)]$" 2)
simplefluid_require_reacting_api(
    "^${simplefluid_low_mach_pressure_driver}::project[(]${simplefluid_low_mach_pressure_equation} const&, ${simplefluid_low_mach_pressure_input}, ${simplefluid_low_mach_pressure_equation}::State const&, SimpleFluid::LinearSolverOptions const&, double[)]$" 1)

simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::ReactingMixtureCoupler::ReactingMixtureCoupler[(]${simplefluid_stage3_std}shared_ptr<SimpleFluid::Reacting::LowMachMixtureSolver>, SimpleFluid::Reacting::ReactingMixtureOptions[)]$" 2)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::ReactingMixtureCoupler::~ReactingMixtureCoupler[(][)]$" 2)
foreach(simplefluid_stage3_coupler_operation IN ITEMS preview advance)
    simplefluid_require_reacting_api(
        "^SimpleFluid::Reacting::ReactingMixtureCoupler::${simplefluid_stage3_coupler_operation}[(]double[)]$" 1)
endforeach()
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::ReactingMixtureCoupler::commit[(]SimpleFluid::Reacting::ReactingMixtureCoupler::Trial const&[)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::ReactingMixtureCoupler::restore[(]SimpleFluid::Reacting::ReactingMixtureCoupler::Checkpoint const&[)]$" 1)
foreach(simplefluid_stage3_coupler_query IN ITEMS checkpoint diagnostics solver)
    simplefluid_require_reacting_api(
        "^SimpleFluid::Reacting::ReactingMixtureCoupler::${simplefluid_stage3_coupler_query}[(][)] const$" 1)
endforeach()
foreach(simplefluid_stage3_trial_query IN ITEMS state diagnostics local_sources)
    simplefluid_require_reacting_api(
        "^SimpleFluid::Reacting::ReactingMixtureCoupler::Trial::${simplefluid_stage3_trial_query}[(][)] const$" 1)
endforeach()

# Review both variable-density momentum owners independently of the reacting
# namespace. Keep the scratch implementation out of the dynamic interface.
set(simplefluid_reviewed_variable_density_api_patterns)
macro(simplefluid_require_variable_density_api simplefluid_pattern simplefluid_count)
    list(APPEND simplefluid_reviewed_variable_density_api_patterns "${simplefluid_pattern}")
    simplefluid_require_exact_api("${simplefluid_pattern}" "${simplefluid_count}")
endmacro()
foreach(simplefluid_stage3_mesh_kind IN ITEMS native)
    set(simplefluid_stage3_momentum_mesh "${simplefluid_stage3_native_mesh}")
    set(simplefluid_stage3_momentum_vector "${simplefluid_stage3_vector_cell}")
    set(simplefluid_stage3_momentum_class
        "SimpleFluid::VariableDensityMomentumEquation<SimpleFluid::TpetraTypes<.*>, ${simplefluid_stage3_momentum_mesh}[ ]*>")
    set(simplefluid_stage3_momentum_driver
        "SimpleFluid::VariableDensityMomentumDriver<SimpleFluid::TpetraTypes<.*>, ${simplefluid_stage3_momentum_mesh}[ ]*>")
    simplefluid_require_variable_density_api(
        "^${simplefluid_stage3_momentum_class}::VariableDensityMomentumEquation[(]${simplefluid_stage3_std}shared_ptr<${simplefluid_stage3_momentum_mesh} const>[)]$" 2)
    simplefluid_require_variable_density_api(
        "^${simplefluid_stage3_momentum_class}::prepare_step[(]${simplefluid_stage3_momentum_class}::StepInputs const&, ${simplefluid_stage3_momentum_class}::ComponentScratch&[)] const$" 1)
    simplefluid_require_variable_density_api(
        "^${simplefluid_stage3_momentum_class}::close_component[(]${simplefluid_stage3_size}, ${simplefluid_stage3_momentum_class}::StepInputs const&, ${simplefluid_stage3_momentum_class}::ComponentScratch&[)] const$" 1)
    simplefluid_require_variable_density_api(
        "^${simplefluid_stage3_momentum_driver}::VariableDensityMomentumDriver[(]${simplefluid_stage3_std}shared_ptr<${simplefluid_stage3_momentum_mesh} const>[)]$" 2)
    simplefluid_require_variable_density_api(
        "^${simplefluid_stage3_momentum_driver}::refresh_geometry[(][)]$" 1)
    simplefluid_require_variable_density_api(
        "^${simplefluid_stage3_momentum_driver}::advance[(]${simplefluid_stage3_momentum_class} const&, ${simplefluid_stage3_momentum_class}::StepInputs const&, ${simplefluid_stage3_momentum_vector}&, SimpleFluid::LinearSolverOptions const&[)]$" 1)
endforeach()

# Transport-first source evaluation and accepted species-history reporting add
# exactly eight definitions: four concrete trial/provider/pressure methods and
# four queries for the native field model.
# Explicit dispersed-count ownership adds only its accepted event receipt query.
set(simplefluid_population_events_public_symbol_budget 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::ReactingMixtureCoupler::Trial::local_population_events[(][)] const$" 1)

set(simplefluid_source_history_public_symbol_budget 8)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::LowMachMixtureSolver::preview_with_sources[(]double, ${simplefluid_stage3_std}shared_ptr<SimpleFluid::Reacting::LowMachMixtureSolver::SourceStageProvider const>, ${simplefluid_stage3_controller_pointer}[)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::ReactingMixtureCoupler::Trial::transport_snapshot[(][)] const$" 1)
foreach(simplefluid_stage4_mesh_kind IN ITEMS native)
    set(simplefluid_stage4_model
        "SimpleFluid::ReactingGasModel<SimpleFluid::TpetraTypes<.*>, ${simplefluid_stage3_${simplefluid_stage4_mesh_kind}_mesh}[ ]*>")
    foreach(simplefluid_stage4_query IN ITEMS species_histories species_step_events physical_escape_events)
        simplefluid_require_exact_api(
            "^${simplefluid_stage4_model}::${simplefluid_stage4_query}[(][)] const$" 1)
    endforeach()
    simplefluid_require_exact_api(
        "^${simplefluid_stage4_model}::evaluate_liquid_volume[(]double[)] const$" 1)
endforeach()

# The source-corrector failure owns its destructor and cross-DSO catch RTTI.
# The three Itanium destructor entries are deleting, complete and base.
set(simplefluid_source_corrector_error "SimpleFluid::Reacting::LowMachMixtureSolver::SourceCorrectorExhausted")
set(simplefluid_source_corrector_public_symbol_budget 6)
simplefluid_require_reacting_api(
    "^${simplefluid_source_corrector_error}::~SourceCorrectorExhausted[(][)]$" 3)
foreach(simplefluid_source_corrector_rtti IN ITEMS "typeinfo for" "typeinfo name for" "vtable for")
    simplefluid_require_exact_api(
        "^${simplefluid_source_corrector_rtti} ${simplefluid_source_corrector_error}$" 1)
endforeach()

# Inline QBMM resize adapters can throw in a consumer and be caught in the
# source integrator. Review the cross-DSO RTTI without exposing other internals.
set(simplefluid_qbmm_step_size_error "SimpleFluid::Reacting::qbmm_law_detail::StepSizeError")
set(simplefluid_qbmm_step_size_rtti_budget 3)
foreach(simplefluid_step_rtti IN ITEMS "typeinfo for" "typeinfo name for" "vtable for")
    set(simplefluid_step_rtti_count 1)
    if(simplefluid_step_rtti STREQUAL "vtable for")
        set(simplefluid_step_rtti_count "0|1")
    endif()
    simplefluid_require_exact_api(
        "^${simplefluid_step_rtti} ${simplefluid_qbmm_step_size_error}$" "${simplefluid_step_rtti_count}")
endforeach()

# The driver owns the single schema-only transport step. The physical model
# retains the accepted number-escape query.
set(simplefluid_final_species_native_cell "${simplefluid_stage3_scalar_cell}")
set(simplefluid_final_species_native_face "${simplefluid_stage3_scalar_face}")
set(simplefluid_final_species_native_velocity "${simplefluid_stage3_vector_cell}")
foreach(simplefluid_final_mesh_kind IN ITEMS native)
    set(simplefluid_final_model
        "SimpleFluid::ReactingGasModel<SimpleFluid::TpetraTypes<.*>, ${simplefluid_stage3_${simplefluid_final_mesh_kind}_mesh}[ ]*>")
    set(simplefluid_final_driver
        "SimpleFluid::ReactingGasTransportDriver<SimpleFluid::TpetraTypes<.*>, ${simplefluid_stage3_${simplefluid_final_mesh_kind}_mesh}[ ]*>")
    set(simplefluid_final_cell "${simplefluid_final_species_${simplefluid_final_mesh_kind}_cell}")
    set(simplefluid_final_face "${simplefluid_final_species_${simplefluid_final_mesh_kind}_face}")
    set(simplefluid_final_velocity "${simplefluid_final_species_${simplefluid_final_mesh_kind}_velocity}")
    set(simplefluid_final_material
        "SimpleFluid::MaterialPropertyFields<SimpleFluid::TpetraTypes<.*>, ${simplefluid_stage3_${simplefluid_final_mesh_kind}_mesh}[ ]*>")
    simplefluid_require_exact_api(
        "^${simplefluid_final_driver}::advance[(]double, double, ${simplefluid_final_cell} const&, ${simplefluid_final_cell} const&, ${simplefluid_final_velocity} const&, ${simplefluid_final_face} const&, ${simplefluid_final_material} const&, SimpleFluid::FVM::ALEControlVolumeState const[*], SimpleFluid::Dimension[)]$" 1)
    simplefluid_require_exact_api(
        "^${simplefluid_final_driver}::ReactingGasTransportDriver[(]${simplefluid_final_model}&[)]$" 2)
    simplefluid_require_exact_api(
        "^${simplefluid_final_driver}::set_transport_linear_solver_options[(]SimpleFluid::LinearSolverOptions[)]$" 1)
    simplefluid_require_exact_api(
        "^${simplefluid_final_driver}::transport_linear_solver_options[(][)] const$" 1)
    simplefluid_require_exact_api(
        "^${simplefluid_final_model}::population_escape_receipt[(][)] const$" 1)
endforeach()
simplefluid_require_exact_api("^SimpleFluid::ReactingGasTransportDriver<.*>[ ]*::advance[(].*[)]$" 1)

# This preexisting facade has the same eleven definitions in NOX-OFF stubs and
# NOX-ON implementations. Configuration alone grants no additional API budget.
set(simplefluid_nox_vector
    "Tpetra::Vector<double, int, long long, Tpetra::KokkosCompat::KokkosDeviceWrapperNode<.*>[ ]*>")
simplefluid_require_exact_api(
    "^SimpleFluid::NOXNonlinearSolver::NOXNonlinearSolver[(]SimpleFluid::NonlinearCallbacks[)]$" 2)
simplefluid_require_exact_api(
    "^SimpleFluid::NOXNonlinearSolver::NOXNonlinearSolver[(]SimpleFluid::NOXNonlinearSolver&&[)]$" 2)
simplefluid_require_exact_api("^SimpleFluid::NOXNonlinearSolver::~NOXNonlinearSolver[(][)]$" 2)
simplefluid_require_exact_api(
    "^SimpleFluid::NOXNonlinearSolver::operator=[(]SimpleFluid::NOXNonlinearSolver&&[)]$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::NOXNonlinearSolver::set_callbacks[(]SimpleFluid::NonlinearCallbacks[)]$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::NOXNonlinearSolver::solve[(]${simplefluid_nox_vector}&, SimpleFluid::NonlinearSolverOptions const&, SimpleFluid::LinearSolverOptions const&[)]$" 1)
simplefluid_require_exact_api("^SimpleFluid::NOXNonlinearSolver::cache_statistics[(][)] const$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::solve_nox[(]SimpleFluid::NonlinearCallbacks const&, ${simplefluid_nox_vector}&, SimpleFluid::NonlinearSolverOptions const&, SimpleFluid::LinearSolverOptions const&[)]$" 1)

# Native prescribed closed planar ALE adds exactly six public entry points.
# Trial geometry certificates and replay helpers remain private implementation.
set(simplefluid_native_ale_public_symbol_budget 7)
set(simplefluid_native_ale_motion
    "SimpleFluid::PlanarALEMeshMotion<SimpleFluid::TpetraTypes<.*>[ ]*>")
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::LowMachMixtureSolver::preview_ale[(]double, ${simplefluid_native_ale_motion}&, double, ${simplefluid_stage3_sources_vector} const&, ${simplefluid_stage3_controller_pointer}[)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::LowMachMixtureSolver::preview_ale_with_sources[(]double, ${simplefluid_native_ale_motion}&, double, ${simplefluid_stage3_std}shared_ptr<SimpleFluid::Reacting::LowMachMixtureSolver::SourceStageProvider const>, ${simplefluid_stage3_controller_pointer}[)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::LowMachMixtureSolver::commit_ale[(]SimpleFluid::Reacting::LowMachMixtureSolver::Trial const&, ${simplefluid_native_ale_motion}&, ${simplefluid_stage3_controller_pointer}[)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::LowMachMixtureSolver::checkpoint[(]${simplefluid_native_ale_motion} const&[)] const$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::LowMachMixtureSolver::restore[(]SimpleFluid::Reacting::LowMachMixtureSolver::Checkpoint const&, ${simplefluid_native_ale_motion}&, ${simplefluid_stage3_controller_pointer}[)]$" 1)

# Pressure-conditioned local thermal transfer: four pure kernels, two receipt
# queries and the three definitions of the typed caloric-range error.
set(simplefluid_conditioned_thermal_public_symbol_budget 10)
set(simplefluid_thermal_double_vector
    "${simplefluid_stage3_std}vector<double, ${simplefluid_stage3_std}allocator<double>[ ]*>")
set(simplefluid_thermal_long_vector
    "${simplefluid_stage3_std}vector<long double, ${simplefluid_stage3_std}allocator<long double>[ ]*>")
set(simplefluid_thermal_double_vectors
    "${simplefluid_stage3_std}vector<${simplefluid_thermal_double_vector}, ${simplefluid_stage3_std}allocator<${simplefluid_thermal_double_vector}[ ]*>[ ]*>")
set(simplefluid_thermal_long_vectors
    "${simplefluid_stage3_std}vector<${simplefluid_thermal_long_vector}, ${simplefluid_stage3_std}allocator<${simplefluid_thermal_long_vector}[ ]*>[ ]*>")
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::validate_interphase_configuration[(]SimpleFluid::Reacting::InterphaseConfiguration const&, ${simplefluid_reacting_phase_span}[)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::compile_interphase_plan[(]${simplefluid_stage3_std}shared_ptr<SimpleFluid::Reacting::InterphaseConfiguration const>, ${simplefluid_reacting_phase_span}, ${simplefluid_thermal_double_vectors}, ${simplefluid_thermal_long_vectors}, ${simplefluid_thermal_long_vector}[)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::compile_interphase_plan[(]${simplefluid_stage3_std}shared_ptr<SimpleFluid::Reacting::InterphaseConfiguration const>, ${simplefluid_reacting_phase_span}, ${simplefluid_thermal_double_vectors}, ${simplefluid_thermal_long_vectors}, ${simplefluid_thermal_long_vector}, ${simplefluid_raw_amount_span}[)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::evaluate_pressure_conditioned_thermal[(]SimpleFluid::Reacting::FrozenInterphasePlan const&, ${simplefluid_reacting_phase_span}, ${simplefluid_reacting_const_double_span}, ${simplefluid_reacting_const_double_span}, double, SimpleFluid::Reacting::PhaseThermalMode, SimpleFluid::Reacting::ThermalEvaluationControls[)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::interphase_pressure_bounds[(]SimpleFluid::Reacting::FrozenInterphasePlan const&, ${simplefluid_reacting_phase_span}[)]$" 1)
foreach(simplefluid_thermal_query IN ITEMS interphase_receipt final_thermal_evaluations)
    simplefluid_require_reacting_api(
        "^SimpleFluid::Reacting::ReactingMixtureCoupler::Trial::${simplefluid_thermal_query}[(][)] const$" 1)
endforeach()
foreach(simplefluid_thermal_rtti IN ITEMS "typeinfo for" "typeinfo name for" "vtable for")
    set(simplefluid_thermal_rtti_count 1)
    if(simplefluid_thermal_rtti STREQUAL "vtable for")
        set(simplefluid_thermal_rtti_count "0|1")
    endif()
    simplefluid_require_exact_api(
        "^${simplefluid_thermal_rtti} SimpleFluid::Reacting::ThermalCaloricRangeError$" "${simplefluid_thermal_rtti_count}")
endforeach()

# Fixed-reference finite vapor: seven pure functions, one controller entry point,
# and one accepted-receipt query for the native field mesh. No private wall
# certificate or orchestration helper is part of the dynamic API.
set(simplefluid_bouss_vapor_public_symbol_budget 9)
set(simplefluid_bouss_number_span
    "${simplefluid_stage3_std}span<SimpleFluid::BubbleGasPhysics::PopulationNumberState const, [0-9]+u?l*>")
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::bouss_configuration_signature[(]SimpleFluid::Reacting::BoussReferenceVolume const&, SimpleFluid::Reacting::BoussCoordinatedSources const&[)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::validate_bouss_reference[(]SimpleFluid::Reacting::ReactionMechanism const&, SimpleFluid::Reacting::BoussReferenceVolume const&[)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::validate_bouss_sources[(]SimpleFluid::Reacting::ReactionMechanism const&, SimpleFluid::Reacting::BoussReferenceVolume const&, SimpleFluid::Reacting::BoussCoordinatedSources const&[)]$" 1)
foreach(simplefluid_bouss_volume IN ITEMS gas liquid)
    simplefluid_require_reacting_api(
        "^SimpleFluid::Reacting::bouss_${simplefluid_bouss_volume}_volume[(]SimpleFluid::Reacting::SpeciesCatalog const&, SimpleFluid::Reacting::BoussReferenceVolume const&, SimpleFluid::Reacting::CellSpeciesState const&[)]$" 1)
endforeach()
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::advance_bouss_sources[(]SimpleFluid::Reacting::ReactionMechanism const&, SimpleFluid::Reacting::BoussReferenceVolume const&, SimpleFluid::Reacting::BoussCoordinatedSources const&, SimpleFluid::Reacting::CellSpeciesState const&, ${simplefluid_bouss_number_span}, SimpleFluid::Reacting::ReactionEnvironment const&, double, double, SimpleFluid::Reacting::ReactionSourceInput const&, SimpleFluid::Reacting::ReactionAdvanceOptions const&, SimpleFluid::Reacting::BoussWallHeatBudget const[*][)]$" 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::Reacting::advance_bouss_population_exchange[(]SimpleFluid::Reacting::SpeciesCatalog const&, SimpleFluid::Reacting::BoussReferenceVolume const&, SimpleFluid::Reacting::CellSpeciesState const&, ${simplefluid_bouss_number_span}, SimpleFluid::Reacting::ReactionEnvironment const&, double, SimpleFluid::BubbleGasPhysics::MultispeciesPopulationPacket const&[)]$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::MultiphysicsSolverCoupler<SimpleFluid::TpetraTypes<.*>[ ]*>::configure_bouss_sources[(]${simplefluid_stage3_std}shared_ptr<SimpleFluid::Reacting::BoussCoordinatedSources const>[)]$" 1)
foreach(simplefluid_bouss_mesh_kind IN ITEMS native)
    simplefluid_require_exact_api(
        "^SimpleFluid::ReactingGasModel<SimpleFluid::TpetraTypes<.*>, ${simplefluid_stage3_${simplefluid_bouss_mesh_kind}_mesh}[ ]*>::bouss_receipts[(][)] const$" 1)
endforeach()

# Typed native surface receipts (4), supplied headspace configuration (1), base metadata
# constructor/query (3), and closed-mixture headspace methods/RTTI (13): exactly 21.
set(simplefluid_species_surface_public_symbol_budget 21)
foreach(simplefluid_surface_mesh_kind IN ITEMS native)
    set(simplefluid_surface_model
        "SimpleFluid::ReactingGasModel<SimpleFluid::TpetraTypes<.*>, ${simplefluid_stage3_${simplefluid_surface_mesh_kind}_mesh}[ ]*>")
    foreach(simplefluid_surface_query IN ITEMS species_event_receipt species_subset_source_changes
            liquid_transport_volume_receipt transported_liquid_material_volume_flux)
        simplefluid_require_exact_api(
            "^${simplefluid_surface_model}::${simplefluid_surface_query}[(][)] const$" 1)
    endforeach()
endforeach()
simplefluid_require_exact_api(
    "^SimpleFluid::MultiphysicsSolverCoupler<SimpleFluid::TpetraTypes<.*>[ ]*>::configure_free_surface[(]SimpleFluid::FreeSurfaceOptions const&, ${simplefluid_stage3_std}unique_ptr<SimpleFluid::HeadspaceModel, ${simplefluid_stage3_std}default_delete<SimpleFluid::HeadspaceModel>[ ]*>[)]$" 1)
# Keep both base-object constructors. Clang omits complete-object constructors
# for abstract classes; GCC can also export those otherwise unused C1 entries.
foreach(simplefluid_headspace_ctor IN ITEMS
        "_ZN11SimpleFluid14HeadspaceModelC2ENS_16HeadspaceOptionsE"
        "_ZN11SimpleFluid14HeadspaceModelC2ENS_16HeadspaceOptionsENS_17HeadspaceMetadataE")
    set(simplefluid_found_headspace_ctor FALSE)
    foreach(simplefluid_symbol IN LISTS simplefluid_dynamic_symbols)
        if(simplefluid_symbol MATCHES "^${simplefluid_headspace_ctor}(@@SIMPLEFLUID_[0-9.]+)?$")
            set(simplefluid_found_headspace_ctor TRUE)
        endif()
    endforeach()
    if(NOT simplefluid_found_headspace_ctor)
        message(FATAL_ERROR "Missing abstract base-object constructor: ${simplefluid_headspace_ctor}")
    endif()
endforeach()
simplefluid_require_exact_api(
    "^SimpleFluid::HeadspaceModel::HeadspaceModel[(]SimpleFluid::HeadspaceOptions[)]$" "1|2")
simplefluid_require_exact_api(
    "^SimpleFluid::HeadspaceModel::HeadspaceModel[(]SimpleFluid::HeadspaceOptions, SimpleFluid::HeadspaceMetadata[)]$" "1|2")
simplefluid_require_exact_api("^SimpleFluid::HeadspaceModel::metadata[(][)] const$" 1)
set(simplefluid_surface_moles
    "${simplefluid_stage3_std}map<${simplefluid_surface_string}, double, ${simplefluid_stage3_std}less<${simplefluid_surface_string}[ ]*>[ ]*, ${simplefluid_stage3_std}allocator<${simplefluid_stage3_std}pair<${simplefluid_surface_string} const, double>[ ]*>[ ]*>")
simplefluid_require_exact_api(
    "^SimpleFluid::ClosedMixtureHeadspaceModel::ClosedMixtureHeadspaceModel[(]SimpleFluid::HeadspaceOptions, ${simplefluid_stage3_eos_pointer}, ${simplefluid_surface_string}, (unsigned long|unsigned long long)[)]$" 2)
simplefluid_require_exact_api(
    "^SimpleFluid::ClosedMixtureHeadspaceModel::initialize[(]double, double[)]$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::ClosedMixtureHeadspaceModel::commit[(]SimpleFluid::HeadspaceState const&, ${simplefluid_surface_moles} const&[)]$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::ClosedMixtureHeadspaceModel::trialState[(]double, double, ${simplefluid_surface_moles} const&[)] const$" 1)
foreach(simplefluid_surface_query IN ITEMS mode clone)
    simplefluid_require_exact_api("^SimpleFluid::ClosedMixtureHeadspaceModel::${simplefluid_surface_query}[(][)] const$" 1)
endforeach()
foreach(simplefluid_surface_query IN ITEMS ventedMoles headspaceMoles accumulatedEscapedMoles)
    simplefluid_require_exact_api(
        "^SimpleFluid::ClosedMixtureHeadspaceModel::${simplefluid_surface_query}([[]abi:cxx11[]])?[(][)] const$" 1)
endforeach()
foreach(simplefluid_surface_rtti IN ITEMS "typeinfo for" "typeinfo name for" "vtable for")
    simplefluid_require_exact_api("^${simplefluid_surface_rtti} SimpleFluid::ClosedMixtureHeadspaceModel$" 1)
endforeach()

# QBMM Q1, Q9a, and the C1 capillary kernel. Both public constructors have two
# compiled ABI entries. Keep the Reacting namespace exact audit.
set(simplefluid_qbmm_public_symbol_budget 25)
set(qbmm_ns "SimpleFluid::Reacting::")
set(qbmm_schema "${qbmm_ns}QbmmPopulationSchema")
set(qbmm_block "${simplefluid_stage3_std}array<double, 4u?l*>")
set(qbmm_fractions
    "${simplefluid_stage3_std}vector<${qbmm_ns}QbmmMassFraction, ${simplefluid_stage3_std}allocator<${qbmm_ns}QbmmMassFraction>[ ]*>")
set(qbmm_atom_span "${simplefluid_stage3_std}span<${qbmm_ns}QbmmAtom const, [0-9]+u?l*>")
set(qbmm_molar_span "${simplefluid_stage3_std}span<${qbmm_ns}QbmmMolarPivot const, [0-9]+u?l*>")
set(qbmm_stock "${qbmm_schema} const&, double, ${simplefluid_reacting_const_double_span}")
simplefluid_require_reacting_api(
    "^${qbmm_schema}::QbmmPopulationSchema[(]${simplefluid_reacting_catalog_pointer_pattern}, ${simplefluid_stage3_size}, ${simplefluid_surface_string}, ${simplefluid_reacting_string_view_pattern}, bool, double, ${qbmm_fractions}, ${qbmm_ns}QbmmClosureVersions[)]$" 2)
foreach(query IN ITEMS scaled_mass scaled_mass_change)
    simplefluid_require_reacting_api("^${qbmm_schema}::${query}[(]${simplefluid_reacting_const_double_span}[)] const$" 1)
endforeach()
simplefluid_require_reacting_api("^${qbmm_schema}::species_moles[(]double[)] const$" 1)
simplefluid_require_reacting_api("^${qbmm_ns}qbmm_initialize_monodisperse[(]${qbmm_stock}[)]$" 1)
simplefluid_require_reacting_api("^${qbmm_ns}qbmm_migrate_mass_pivots[(]${qbmm_stock}, ${qbmm_atom_span}[)]$" 1)
simplefluid_require_reacting_api("^${qbmm_ns}qbmm_migrate_molar_pivots[(]${qbmm_stock}, ${qbmm_molar_span}[)]$" 1)
simplefluid_require_reacting_api("^${qbmm_ns}qbmm_convert_molar_moments[(]${qbmm_stock}, ${qbmm_block}[)]$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_ns}qbmm_rescale_moments[(]${qbmm_schema} const&, ${qbmm_schema} const&, ${qbmm_block}[)]$" 1)
simplefluid_require_reacting_api("^${qbmm_ns}qbmm_atom_moments[(]${qbmm_atom_span}[)]$" 1)
simplefluid_require_reacting_api("^${qbmm_ns}qbmm_cell_moments[(]${qbmm_schema} const&, ${qbmm_ns}QbmmCellView[)]$" 1)
simplefluid_require_reacting_api("^${qbmm_ns}invert_qbmm_moments[(]${qbmm_block}[)]$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_ns}qbmm_geometry[(]${qbmm_schema} const&, ${qbmm_ns}QbmmCellView, double, ${simplefluid_stage3_std}optional<double>[)]$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_ns}advance_qbmm_population[(]${qbmm_schema} const&, ${qbmm_ns}CellSpeciesState const&, ${qbmm_ns}QbmmCellView, ${qbmm_ns}QbmmEventBatch const&[)]$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_ns}advance_qbmm_populations[(]${qbmm_ns}CellSpeciesState const&, ${simplefluid_stage3_std}span<${qbmm_ns}QbmmFamilyEventInput const, [0-9]+u?l*>, ${qbmm_ns}QbmmBulkGasPoolBinding const[*][)]$" 1)

set(qbmm_surface_law "${qbmm_ns}SurfaceTensionLaw")
set(qbmm_surface_evaluator "${simplefluid_stage3_std}function<${qbmm_ns}SurfaceTensionPoint [(]double[)]>")
set(qbmm_capillary_basis "${qbmm_ns}QbmmCapillaryEnergyBasis")
set(qbmm_capillary_branch "${qbmm_ns}QbmmCapillaryBranchOptions")
set(qbmm_capillary_branches "${simplefluid_stage3_std}array<${qbmm_capillary_branch}, 2u?l*>")
simplefluid_require_reacting_api(
    "^${qbmm_surface_law}::SurfaceTensionLaw[(]${simplefluid_surface_string}, ${simplefluid_stage3_size}, double, double, bool, ${qbmm_surface_evaluator}, ${simplefluid_surface_string}[)]$" 2)
simplefluid_require_reacting_api("^${qbmm_surface_law}::evaluate[(]double[)] const$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_ns}surface_tension_law_signature([[]abi:cxx11[]])?[(]${qbmm_surface_law} const&[)]$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_ns}make_constant_surface_tension_law[(]double, ${simplefluid_surface_string}, ${simplefluid_stage3_size}, double, double[)]$" 1)
simplefluid_require_reacting_api("^${qbmm_ns}validate_qbmm_capillary_energy_basis[(]${qbmm_capillary_basis}[)]$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_ns}solve_qbmm_capillary_node[(]${qbmm_ns}MixtureThermodynamics const&, ${simplefluid_reacting_const_double_span}, ${qbmm_surface_law} const&, double, double, double, double, ${qbmm_capillary_branch}, ${qbmm_capillary_basis}[)]$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_ns}solve_qbmm_capillary_family[(]${qbmm_schema} const&, ${qbmm_ns}QbmmCellView, ${qbmm_ns}MixtureThermodynamics const&, ${qbmm_surface_law} const&, double, double, ${qbmm_capillary_branches}, ${qbmm_capillary_basis}[)]$" 1)
simplefluid_require_reacting_api("^${qbmm_ns}qbmm_geometry[(]${qbmm_ns}QbmmCapillaryFamilyState const&, double[)]$" 1)

# The configurable EQMOM facade has its own symbol budget.
set(simplefluid_eqmom_public_symbol_budget 14)
set(eqmom_ns "SimpleFluid::Reacting::")
set(eqmom_schema "${eqmom_ns}EqmomPopulationSchema")
set(eqmom_expanded "${eqmom_ns}EqmomExpandedMoments")
set(eqmom_stock "${eqmom_schema} const&, double, ${simplefluid_reacting_const_double_span}")
set(eqmom_fractions
    "${simplefluid_stage3_std}vector<${eqmom_ns}EqmomMassFraction, ${simplefluid_stage3_std}allocator<${eqmom_ns}EqmomMassFraction>[ ]*>")
set(eqmom_segments
    "${simplefluid_stage3_std}vector<${eqmom_ns}EqmomSegmentSpec, ${simplefluid_stage3_std}allocator<${eqmom_ns}EqmomSegmentSpec>[ ]*>")
simplefluid_require_reacting_api(
    "^${eqmom_schema}::EqmomPopulationSchema[(]${simplefluid_reacting_catalog_pointer_pattern}, ${simplefluid_stage3_size}, ${simplefluid_surface_string}, ${simplefluid_reacting_string_view_pattern}, bool, double, ${eqmom_fractions}, ${eqmom_segments}, ${eqmom_ns}EqmomLowerBoundaryPolicy, ${eqmom_ns}EqmomUpperBoundaryPolicy, ${eqmom_ns}EqmomClosureVersions[)]$" 2)
foreach(query IN ITEMS scaled_mass scaled_mass_change)
    simplefluid_require_reacting_api(
        "^${eqmom_schema}::${query}[(]${simplefluid_reacting_const_double_span}[)] const$" 1)
endforeach()
foreach(query IN ITEMS species_moles owning_segment)
    simplefluid_require_reacting_api("^${eqmom_schema}::${query}[(]double[)] const$" 1)
endforeach()
simplefluid_require_reacting_api("^${eqmom_ns}eqmom_initialize_monodisperse[(]${eqmom_stock}[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}eqmom_migrate_mass_pivots[(]${eqmom_stock}, ${qbmm_atom_span}[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}eqmom_pack_moments[(]${eqmom_stock}, ${eqmom_expanded} const&[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}eqmom_unpack_moments[(]${eqmom_stock}, ${eqmom_ns}EqmomCompactShapeState const&[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}invert_eqmom_segment[(]${eqmom_schema} const&, ${simplefluid_stage3_size}, ${simplefluid_reacting_const_double_span}[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}invert_eqmom_moments[(]${eqmom_schema} const&, ${eqmom_expanded} const&[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}build_eqmom_quadrature[(]${eqmom_schema} const&, ${eqmom_expanded} const&, ${eqmom_ns}EqmomFamilyInversion const&[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}propose_eqmom_mass_preserving_beta1[(]${eqmom_stock}, ${eqmom_expanded} const&, ${simplefluid_stage3_size}, ${eqmom_ns}EqmomBetaReductionPolicy const&[)]$" 1)

# Constructive EQMOM equation sources and restricted component measures.
set(simplefluid_eqmom_sources_public_symbol_budget 4)
simplefluid_require_reacting_api(
    "^${eqmom_ns}eqmom_restricted_moments[(]${eqmom_ns}EqmomKernelKind, ${eqmom_ns}EqmomPrimaryComponent const&, double, double[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}make_eqmom_beta_birth_for_mean_mass[(]${eqmom_schema} const&, double, double, ${eqmom_ns}EqmomBetaBirthWidth, ${simplefluid_stage3_std}variant<${eqmom_ns}EqmomPhaseExchange, ${eqmom_ns}EqmomReservoirExchange>[)]$" 1)
set(eqmom_source_predecessor "${eqmom_schema} const&, ${eqmom_ns}CellSpeciesState const&, ${eqmom_ns}EqmomPopulationState const&, ${eqmom_ns}EqmomEventBatch const&")
simplefluid_require_reacting_api(
    "^${eqmom_ns}advance_eqmom_population[(]${eqmom_source_predecessor}, ${eqmom_ns}EqmomSourceControls const&[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}advance_eqmom_population_substepped[(]${eqmom_source_predecessor}, ${eqmom_ns}EqmomSubstepControls const&[)]$" 1)

# Physical bubble interactions fit within the existing overall export ceiling.
simplefluid_require_reacting_api(
    "^${eqmom_ns}evaluate_eqmom_coalescence[(]${eqmom_ns}EqmomBubbleProperties const&, double, double, ${eqmom_ns}EqmomCoalescenceOptions[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}make_eqmom_coalescence_law[(]${eqmom_schema} const&, ${simplefluid_reacting_const_double_span}, ${eqmom_ns}EqmomBubbleProperties, ${eqmom_ns}EqmomCoalescenceOptions[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}make_eqmom_breakup_law[(]${eqmom_schema} const&, ${eqmom_ns}EqmomBubbleProperties, ${eqmom_ns}EqmomBreakupOptions[)]$" 1)

# Sectional capillary family, equilibrium, and pressure-conditioned replay.
set(simplefluid_eqmom_capillary_public_symbol_budget 4)
simplefluid_require_reacting_api(
    "^${eqmom_ns}solve_eqmom_capillary_family[(]${eqmom_stock}, ${eqmom_expanded} const&, ${eqmom_ns}EqmomQuadratureRule const&, ${eqmom_ns}MixtureThermodynamics const&, ${eqmom_ns}SurfaceTensionLaw const&, double, double, ${eqmom_ns}QbmmCapillaryBranchOptions, ${eqmom_ns}EqmomCapillaryDomainPolicy, ${eqmom_ns}QbmmCapillaryEnergyBasis[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}eqmom_capillary_geometry[(]${eqmom_schema} const&, ${eqmom_ns}EqmomCapillaryFamilyState const&, double[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}solve_eqmom_capillary_equilibrium[(]${eqmom_ns}EqmomCapillaryEquilibriumInput const&, double[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}evaluate_eqmom_thermal_replay[(]${eqmom_ns}EqmomThermalReplayConfig const&, ${eqmom_ns}EqmomCellThermalInput const&, double[)]$" 1)

# Fixed and prescribed-planar EQMOM solver facade and v13 archive.
# Revision 2 changes aggregate layouts. Segment coordinate queries are inline,
# so the exact exported EQMOM signatures and budgets remain the same.
set(simplefluid_eqmom_solver_public_symbol_budget 7)
set(simplefluid_bouss_eqmom_public_symbol_budget 1)
simplefluid_require_reacting_api(
    "^SimpleFluid::ReactingGasModel<.*>[ ]*::eqmom_shapes[(][)] const$" 1)
# Solvers constructs and identifies both prepared callback targets in its own DSO.
set(eqmom_event_callback
    "${simplefluid_stage3_std}function<${eqmom_ns}EqmomEventBatch [(]${eqmom_ns}ReactionContext const&, double, double, double[)]>")
simplefluid_require_reacting_api(
    "^${eqmom_ns}eqmom_source_detail::bind_prepared_eqmom_callbacks[(]SimpleFluid::ReactingGasOptions&, ${eqmom_ns}BoussinesqEqmomOptions&, ${simplefluid_stage3_std}function<${eqmom_event_callback}[ ]*[(]${eqmom_ns}ReactionContext const&[)]>, ${simplefluid_stage3_std}function<void [(](unsigned int|unsigned long|unsigned long long)[)]>[)]$" 1)
set(eqmom_solver_state "${eqmom_ns}EqmomSolverState")
set(eqmom_solver_options "${eqmom_ns}EqmomSolverOptions")
set(eqmom_restart_binding "${eqmom_ns}EqmomRestartBinding")
set(eqmom_archive_span "${simplefluid_stage3_std}span<${simplefluid_stage3_std}byte const, [0-9]+u?l*>")
set(eqmom_legacy_span "${simplefluid_stage3_std}span<${eqmom_ns}EqmomLegacyCell const, [0-9]+u?l*>")
simplefluid_require_reacting_api(
    "^${eqmom_ns}advance_eqmom_fixed[(]${simplefluid_stage3_scalar_face} const&, ${eqmom_solver_state} const&, double, ${eqmom_solver_options} const&[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}advance_eqmom_planar_ale[(]${simplefluid_stage3_scalar_face} const&, ${eqmom_solver_state} const&, ${simplefluid_native_ale_motion}&, double, double, ${eqmom_solver_options} const&[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}advance_eqmom_planar_ale_with_escape[(]${simplefluid_stage3_scalar_face} const&, ${eqmom_solver_state} const&, ${simplefluid_native_ale_motion}&, double, double, ${simplefluid_reacting_string_view_pattern}, ${eqmom_solver_options} const&[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}serialize_eqmom_restart[(]${simplefluid_stage3_native_mesh} const&, ${eqmom_solver_state} const&, ${eqmom_restart_binding} const&, ${simplefluid_native_ale_motion} const[*][)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}restore_eqmom_restart[(]${simplefluid_stage3_native_mesh} const&, ${eqmom_archive_span}, ${eqmom_solver_state}&, ${eqmom_restart_binding} const&, ${simplefluid_native_ale_motion}[*][)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}migrate_qbmm_to_eqmom[(]${simplefluid_stage3_native_mesh} const&, ${qbmm_schema} const&, ${eqmom_legacy_span}, ${eqmom_ns}EqmomSolverBinding const&[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}report_eqmom_state[(]${simplefluid_stage3_native_mesh} const&, ${eqmom_solver_state} const&[)]$" 1)

# Q2 initialization, migration and fixed-mesh restart, plus four Q7a restart entry points.
set(simplefluid_qbmm_state_public_symbol_budget 9)
set(qbmm_flow "${qbmm_ns}LowMachMixtureSolver")
set(simplefluid_celata_slip_public_symbol_budget 9)
set(celata_options "${qbmm_ns}Celata2007SlipOptions const&")
set(celata_qmom_liquid "${qbmm_ns}Celata2007QbmmLiquidProperties")
set(celata_eqmom_liquid "${eqmom_ns}Celata2007EqmomLiquidProperties")
set(celata_radius "${qbmm_ns}Celata2007FamilyRadiusMode")
set(celata_wall "${qbmm_ns}Celata2007WallPolicy")
simplefluid_require_reacting_api(
    "^${qbmm_ns}evaluate_celata2007_slip[(]double, double, double, double, double, ${celata_options}[)]$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_ns}evaluate_celata2007_qbmm_node_slip[(]${qbmm_ns}QbmmNodeSlipInput const&, ${qbmm_ns}SpeciesCatalog const&, ${celata_qmom_liquid} const&, ${celata_options}[)]$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_ns}make_celata2007_qbmm_node_slip_law[(]${simplefluid_reacting_catalog_pointer_pattern}, ${celata_qmom_liquid}, ${qbmm_ns}Celata2007SlipOptions, ${simplefluid_surface_string}, ${simplefluid_stage3_size}, bool[)]$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_ns}evaluate_celata2007_qbmm_family_slip[(]${qbmm_flow}::CellState const&, ${simplefluid_stage3_size}, ${qbmm_flow}::Options const&, double, ${celata_qmom_liquid} const&, ${celata_options}, ${celata_radius}[)]$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_ns}populate_celata2007_qbmm_family_drift[(]${simplefluid_stage3_native_mesh} const&, ${qbmm_flow}::State&, ${simplefluid_stage3_size}, ${qbmm_flow}::Options const&, ${celata_qmom_liquid} const&, ${celata_options}, ${celata_radius}, ${celata_wall}[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}evaluate_celata2007_eqmom_sample_slip[(]${eqmom_ns}EqmomSlipSample const&, ${eqmom_ns}EqmomSolverCell const&, ${eqmom_ns}EqmomSolverBinding const&, ${celata_eqmom_liquid} const&, ${celata_options}[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}make_celata2007_eqmom_sample_slip[(]${eqmom_ns}EqmomSolverBinding, ${celata_eqmom_liquid}, ${eqmom_ns}Celata2007SlipOptions[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}evaluate_celata2007_eqmom_family_slip[(]${eqmom_ns}EqmomSolverCell const&, ${eqmom_ns}EqmomSolverBinding const&, ${celata_eqmom_liquid} const&, ${celata_options}, ${celata_radius}[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}populate_celata2007_eqmom_family_drift[(]${simplefluid_stage3_native_mesh} const&, ${eqmom_solver_state}&, ${celata_eqmom_liquid} const&, ${celata_options}, ${celata_radius}, ${celata_wall}, ${simplefluid_reacting_string_view_pattern}[)]$" 1)

set(simplefluid_algebraic_slip_public_symbol_budget 12)
set(algebraic_model "${qbmm_ns}AlgebraicBubbleSlipModel")
set(algebraic_options "${qbmm_ns}AlgebraicSlipOptions")
set(algebraic_qmom_liquid "${qbmm_ns}AlgebraicQbmmLiquidProperties")
set(algebraic_sigma "${simplefluid_stage3_std}optional<double>")
simplefluid_require_reacting_api(
    "^${qbmm_ns}algebraic_bubble_drag_coefficient[(]${algebraic_model}, double, double[)]$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_ns}solve_algebraic_bubble_terminal_velocity[(]${algebraic_model}, double, double, double, double, ${algebraic_sigma}, double, int, double[)]$" 1)
simplefluid_require_reacting_api("^${qbmm_ns}richardson_zaki_exponent[(]double[)]$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_ns}evaluate_algebraic_bubble_slip[(]double, double, double, double, ${algebraic_sigma}, double, ${algebraic_options} const&[)]$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_ns}evaluate_algebraic_qbmm_node_slip[(]${qbmm_ns}QbmmNodeSlipInput const&, ${qbmm_ns}SpeciesCatalog const&, ${algebraic_qmom_liquid} const&, ${algebraic_options} const&[)]$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_ns}make_algebraic_qbmm_node_slip_law[(]${simplefluid_reacting_catalog_pointer_pattern}, ${algebraic_qmom_liquid}, ${algebraic_options}, ${simplefluid_surface_string}, ${simplefluid_stage3_size}, bool[)]$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_ns}evaluate_algebraic_qbmm_family_slip[(]${qbmm_flow}::CellState const&, ${simplefluid_stage3_size}, ${qbmm_flow}::Options const&, double, ${algebraic_qmom_liquid} const&, ${algebraic_options} const&, ${celata_radius}[)]$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_ns}populate_algebraic_qbmm_family_drift[(]${simplefluid_stage3_native_mesh} const&, ${qbmm_flow}::State&, ${simplefluid_stage3_size}, ${qbmm_flow}::Options const&, ${algebraic_qmom_liquid} const&, ${algebraic_options} const&, ${celata_radius}, ${celata_wall}[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}evaluate_algebraic_eqmom_sample_slip[(]${eqmom_ns}EqmomSlipSample const&, ${eqmom_ns}EqmomSolverCell const&, ${eqmom_ns}EqmomSolverBinding const&, ${celata_eqmom_liquid} const&, ${algebraic_options} const&[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}make_algebraic_eqmom_sample_slip[(]${eqmom_ns}EqmomSolverBinding, ${celata_eqmom_liquid}, ${algebraic_options}[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}evaluate_algebraic_eqmom_family_slip[(]${eqmom_ns}EqmomSolverCell const&, ${eqmom_ns}EqmomSolverBinding const&, double, ${celata_eqmom_liquid} const&, ${algebraic_options} const&, ${celata_radius}[)]$" 1)
simplefluid_require_reacting_api(
    "^${eqmom_ns}populate_algebraic_eqmom_family_drift[(]${simplefluid_stage3_native_mesh} const&, ${eqmom_solver_state}&, ${celata_eqmom_liquid} const&, ${algebraic_options} const&, ${celata_radius}, ${celata_wall}, ${simplefluid_reacting_string_view_pattern}[)]$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_flow}::initialize_qbmm[(]${qbmm_flow}::State, ${qbmm_flow}::QbmmInitialization const&, ${simplefluid_stage3_controller_pointer}[)]$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_flow}::restore_qbmm_checkpoint[(]${qbmm_flow} const&, ${qbmm_flow}::Checkpoint const&, ${qbmm_flow}::QbmmInitialization const&, ${simplefluid_stage3_controller_pointer}[)]$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_ns}ReactingMixtureCoupler::restore_qbmm_checkpoint[(]${qbmm_flow} const&, ${qbmm_flow}::Checkpoint const&, ${qbmm_flow}::QbmmInitialization const&[)]$" 1)
simplefluid_require_reacting_api("^${qbmm_flow}::serialize_qbmm_restart[(][)] const$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_flow}::restore_qbmm_restart[(]${simplefluid_stage3_std}span<${simplefluid_stage3_std}byte const, [0-9]+u?l*>, ${simplefluid_stage3_controller_pointer}[)]$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_flow}::serialize_qbmm_restart[(]${simplefluid_native_ale_motion} const&, ${simplefluid_reacting_string_view_pattern}, ${simplefluid_stage3_size}[)] const$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_flow}::restore_qbmm_restart[(]${simplefluid_stage3_std}span<${simplefluid_stage3_std}byte const, [0-9]+u?l*>, ${simplefluid_native_ale_motion}&, ${simplefluid_reacting_string_view_pattern}, ${simplefluid_stage3_size}, ${simplefluid_stage3_controller_pointer}[)]$" 1)
simplefluid_require_reacting_api("^${qbmm_ns}ReactingMixtureCoupler::serialize_qbmm_restart[(][)] const$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_ns}ReactingMixtureCoupler::restore_qbmm_restart[(]${simplefluid_stage3_std}span<${simplefluid_stage3_std}byte const, [0-9]+u?l*>[)]$" 1)
set(simplefluid_coupled_restart_public_symbol_budget 2)
simplefluid_require_reacting_api("^${qbmm_ns}ReactingMixtureCoupler::serialize_coupled_restart[(][)] const$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_ns}ReactingMixtureCoupler::restore_coupled_restart[(]${simplefluid_stage3_std}span<${simplefluid_stage3_std}byte const, [0-9]+u?l*>[)]$" 1)

# Q3 retains the raw accepted atom receipts and compiles their final thermal allocations.
set(simplefluid_qbmm_source_public_symbol_budget 2)
simplefluid_require_reacting_api("^${qbmm_ns}ReactingMixtureCoupler::Trial::local_qbmm_sources[(][)] const$" 1)
simplefluid_require_reacting_api(
    "^${qbmm_ns}compile_interphase_plan[(]${simplefluid_stage3_std}shared_ptr<${qbmm_ns}InterphaseConfiguration const>, ${simplefluid_reacting_phase_span}, ${simplefluid_thermal_double_vectors}, ${simplefluid_thermal_long_vectors}, ${simplefluid_thermal_long_vector}, ${simplefluid_raw_amount_span}, ${qbmm_ns}FrozenMaterialSourceTail[)]$" 1)

# Q4 exposes the native phase-face rates retained by a coupled trial.
set(simplefluid_qbmm_transport_public_symbol_budget 1)
simplefluid_require_reacting_api("^${qbmm_ns}ReactingMixtureCoupler::Trial::owned_phase_transport[(][)] const$" 1)
simplefluid_require_reacting_api("^${qbmm_ns}ReactingMixtureCoupler::Trial::eqmom_source_receipt[(][)] const$" 1)

# Keep the fixed allowance for the five historical QBMM projection
# signatures. Phase 2B checks the typed alternatives at the driver seam.
math(EXPR simplefluid_qbmm_transport_public_symbol_budget "${simplefluid_qbmm_transport_public_symbol_budget} + 5")

# Q5 accepted and trial reporting entry points on the native flow and its controller.
set(simplefluid_qbmm_report_public_symbol_budget 4)
foreach(owner IN ITEMS LowMachMixtureSolver ReactingMixtureCoupler)
    simplefluid_require_reacting_api("^${qbmm_ns}${owner}::qbmm_report[(][)] const$" 1)
    simplefluid_require_reacting_api("^${qbmm_ns}${owner}::qbmm_report[(]${qbmm_ns}${owner}::Trial const&[)] const$" 1)
endforeach()

# Isothermal NOX adds one public context constructor (two Itanium entries) and
# two virtual hooks. Even private overrides must remain exported: downstream
# derived-driver vtables refer to them. The custom-driver link test covers this.
simplefluid_require_exact_api(
    "^SimpleFluid::CoupledNonlinearProblem::CoupledNonlinearProblem[(].*SimpleFluid::CoupledNonlinearProblem::FrozenIsothermalInput const&, SimpleFluid::CoupledNonlinearWorkspace[*][)]$" 2)
simplefluid_require_exact_api(
    "^SimpleFluid::IncompressibleIsothermalSolver<.*>[ ]*::supports_coupled_nonlinear[(][)] const$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::IncompressibleIsothermalSolver<.*>[ ]*::make_coupled_nonlinear_problem[(][)]$" 1)

# Preserve all four const-MeshHandle and four mutable-MeshHandle solver
# constructor signatures, including deferred and physical-model overloads.
simplefluid_require_exact_api(
    "^SimpleFluid::FluidSolver<.*>[ ]*::FluidSolver[(].*shared_ptr<SimpleFluid::MeshHandle<.*> const>, SimpleFluid::BoundaryConditionSet, SimpleFluid::TimeStepperOptions, SimpleFluid::LinearSolverOptions[)]$"
    2)
simplefluid_require_exact_api(
    "^SimpleFluid::FluidSolver<.*>[ ]*::FluidSolver[(].*shared_ptr<SimpleFluid::MeshHandle<.*> const>, SimpleFluid::BoundaryConditionSet, SimpleFluid::TimeStepperOptions, SimpleFluid::LinearSolverOptions, SimpleFluid::FluidSolver<.*>::DeferredMomentumEquationTag[)]$"
    2)
simplefluid_require_exact_api(
    "^SimpleFluid::BoussinesqSolver<.*>[ ]*::BoussinesqSolver[(].*shared_ptr<SimpleFluid::MeshHandle<.*> const>, SimpleFluid::BoundaryConditionSet, SimpleFluid::TimeStepperOptions, SimpleFluid::LinearSolverOptions[)]$"
    2)
simplefluid_require_exact_api(
    "^SimpleFluid::BoussinesqSolver<.*>[ ]*::BoussinesqSolver[(].*shared_ptr<SimpleFluid::MeshHandle<.*> const>, SimpleFluid::BoundaryConditionSet, SimpleFluid::TimeStepperOptions, SimpleFluid::LinearSolverOptions, SimpleFluid::BoussinesqModelOptions[)]$"
    2)
simplefluid_require_exact_api(
    "^SimpleFluid::FluidSolver<.*>[ ]*::FluidSolver[(].*shared_ptr<SimpleFluid::MeshHandle<.*> >, SimpleFluid::BoundaryConditionSet, SimpleFluid::TimeStepperOptions, SimpleFluid::LinearSolverOptions[)]$"
    2)
simplefluid_require_exact_api(
    "^SimpleFluid::FluidSolver<.*>[ ]*::FluidSolver[(].*shared_ptr<SimpleFluid::MeshHandle<.*> >, SimpleFluid::BoundaryConditionSet, SimpleFluid::TimeStepperOptions, SimpleFluid::LinearSolverOptions, SimpleFluid::FluidSolver<.*>::DeferredMomentumEquationTag[)]$"
    2)
simplefluid_require_exact_api(
    "^SimpleFluid::BoussinesqSolver<.*>[ ]*::BoussinesqSolver[(].*shared_ptr<SimpleFluid::MeshHandle<.*> >, SimpleFluid::BoundaryConditionSet, SimpleFluid::TimeStepperOptions, SimpleFluid::LinearSolverOptions[)]$"
    2)
simplefluid_require_exact_api(
    "^SimpleFluid::BoussinesqSolver<.*>[ ]*::BoussinesqSolver[(].*shared_ptr<SimpleFluid::MeshHandle<.*> >, SimpleFluid::BoundaryConditionSet, SimpleFluid::TimeStepperOptions, SimpleFluid::LinearSolverOptions, SimpleFluid::BoussinesqModelOptions[)]$"
    2)
simplefluid_require_exact_api(
    "^SimpleFluid::RetryableMomentumNonconvergence::RetryableMomentumNonconvergence[(]char const[*][)]$" 2)
simplefluid_require_exact_api(
    "^SimpleFluid::RetryableMomentumNonconvergence::~RetryableMomentumNonconvergence[(][)]$" 3)
foreach(simplefluid_momentum_exception_entry IN ITEMS "typeinfo" "typeinfo name" "vtable")
    simplefluid_require_exact_api(
        "^${simplefluid_momentum_exception_entry} for SimpleFluid::RetryableMomentumNonconvergence$" 1)
endforeach()

set(simplefluid_solid_heat_driver
    "SimpleFluid::SolidHeatSolveDriver<.*SimpleFluid::SolidSubdomain<.*>[ ]*>")
set(simplefluid_solid_heat_equation
    "SimpleFluid::SolidHeatConductionEquation<.*SimpleFluid::SolidSubdomain<.*>[ ]*>")
simplefluid_require_exact_api(
    "^${simplefluid_solid_heat_driver}::advance[(]${simplefluid_solid_heat_equation} const&, .*SimpleFluid::FVM::FaceCoefficientInterpolation[)] const$" 2)
simplefluid_require_exact_api(
    "^${simplefluid_solid_heat_driver}::prepare_advance[(]${simplefluid_solid_heat_equation} const&, .*SimpleFluid::FVM::FaceCoefficientInterpolation[)]$" 1)
foreach(simplefluid_heat_query IN ITEMS advance_prepared prepared_rhs prepared_boundary_response)
    simplefluid_require_exact_api(
        "^${simplefluid_solid_heat_driver}::${simplefluid_heat_query}[(]${simplefluid_solid_heat_equation} const&, .*[)] const$" 1)
endforeach()
simplefluid_require_exact_api(
    "^${simplefluid_solid_heat_driver}::prepared_operator[(]${simplefluid_solid_heat_equation} const&[)] const$" 1)

# The migrated momentum and heat APIs accept both fixed-grid and ALE
# inputs. Anchor their native driver methods and physical closure types.
set(simplefluid_exact_mesh_specialization_patterns
    "SimpleFluid::MeshHandle<.*>")
foreach(simplefluid_exact_mesh_specialization_pattern
        IN LISTS simplefluid_exact_mesh_specialization_patterns)
    foreach(simplefluid_momentum_equation
            IN ITEMS IncompressibleMomentumEquation BoussinesqMomentumEquation)
        set(simplefluid_momentum_type
            "SimpleFluid::${simplefluid_momentum_equation}<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*>")
        foreach(simplefluid_momentum_input IN ITEMS Normalized Physical)
            string(TOLOWER "${simplefluid_momentum_input}" simplefluid_momentum_closure)
            simplefluid_require_exact_api(
                "^${simplefluid_momentum_type}::close_${simplefluid_momentum_closure}[(]${simplefluid_momentum_type}::${simplefluid_momentum_input}Inputs const&[)] const$" 1)
            simplefluid_require_exact_api(
                "^SimpleFluid::MomentumSolveDriver<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*>::advance[(]${simplefluid_momentum_type} const&, ${simplefluid_momentum_type}::${simplefluid_momentum_input}Inputs const&, ${simplefluid_stage3_vector_cell}&, SimpleFluid::LinearSolverOptions const&[)]$" 1)
        endforeach()
    endforeach()
    foreach(simplefluid_momentum_input IN ITEMS Normalized Physical)
        simplefluid_require_exact_api(
            "^SimpleFluid::MomentumAssemblyWorkspace<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*>::assemble[(]SimpleFluid::IncompressibleMomentumEquation<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*>::Closed${simplefluid_momentum_input}Step const&, ${simplefluid_stage3_vector_cell} const[*][)]$" 1)
    endforeach()

    simplefluid_require_exact_api(
        "^SimpleFluid::TemperatureSolveDriver<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*>::advance_physical[(]SimpleFluid::TemperatureDiffusionEquation<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*> const&, .*SimpleFluid::FVM::FaceCoefficientInterpolation[)] const$"
        1)
    simplefluid_require_exact_api(
        "^SimpleFluid::TemperatureSolveDriver<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*>::advance_physical[(]SimpleFluid::TemperatureDiffusionEquation<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*> const&, .*SimpleFluid::FVM::FaceCoefficientInterpolation, SimpleFluid::FVM::ALEControlVolumeState const[*], .* const[*], .* const[*], .* const[*][)] const$"
        1)
    set(simplefluid_heat_equation "SimpleFluid::TemperatureDiffusionEquation<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*>")
    set(simplefluid_heat_driver "SimpleFluid::TemperatureSolveDriver<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*>")
    simplefluid_require_exact_api(
        "^${simplefluid_heat_equation}::close_scalar[(]${simplefluid_heat_equation}::ScalarInput const&[)] const$" 1)
    simplefluid_require_exact_api(
        "^${simplefluid_heat_equation}::close_physical[(]${simplefluid_heat_equation}::PhysicalInput const&, SimpleFluid::FVM::AssemblyMode[)] const$" 1)
    simplefluid_require_exact_api(
        "^${simplefluid_heat_equation}::prepare_physical[(].*SimpleFluid::FVM::FaceCoefficientInterpolation[)] const$" 1)
    simplefluid_require_exact_api(
        "^${simplefluid_heat_driver}::advance[(]${simplefluid_heat_equation} const&, ${simplefluid_heat_equation}::PhysicalInput const&, ${simplefluid_stage3_scalar_cell}&, SimpleFluid::LinearSolverOptions const&[)] const$" 1)
    simplefluid_require_exact_api(
        "^${simplefluid_heat_driver}::prepare[(]${simplefluid_heat_equation} const&, ${simplefluid_heat_equation}::PreparedPhysicalStep[)]$" 1)
    foreach(simplefluid_heat_query IN ITEMS advance_prepared prepared_rhs prepared_boundary_response)
        simplefluid_require_exact_api(
            "^${simplefluid_heat_driver}::${simplefluid_heat_query}[(]${simplefluid_heat_equation} const&, .*[)] const$" 1)
    endforeach()
    simplefluid_require_exact_api(
        "^${simplefluid_heat_driver}::prepared_operator[(]${simplefluid_heat_equation} const&[)] const$" 1)

    set(simplefluid_scalar_source_equation "SimpleFluid::ScalarSourceDecayTransport<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*>")
    set(simplefluid_scalar_void_equation "SimpleFluid::ScalarVoidFractionModel<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*>")
    set(simplefluid_wall_distance_equation "SimpleFluid::PoissonWallDistanceEquation<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*>")
    set(simplefluid_turbulence_scalar_equation "SimpleFluid::TurbulenceScalarTransportEquation<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*>")
    set(simplefluid_turbulence_model "SimpleFluid::TurbulenceModel<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*>")
    simplefluid_require_exact_api(
        "^SimpleFluid::ScalarSourceDecayDriver<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*>::advance[(]${simplefluid_scalar_source_equation}&, double, ${simplefluid_stage3_scalar_cell} const&, ${simplefluid_stage3_scalar_cell} const[*], ${simplefluid_stage3_scalar_face} const[*][)]$" 1)
    simplefluid_require_exact_api(
        "^SimpleFluid::ScalarVoidFractionDriver<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*>::advance[(]${simplefluid_scalar_void_equation}&, double, ${simplefluid_stage3_scalar_cell} const[*], ${simplefluid_stage3_scalar_cell} const[*][)]$" 1)
    simplefluid_require_exact_api(
        "^SimpleFluid::WallDistanceSolveDriver<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*>::solve[(]${simplefluid_wall_distance_equation} const&, .* const&, ${simplefluid_stage3_scalar_cell}&, SimpleFluid::WallDistanceEquationOptions const&[)] const$" 1)
    simplefluid_require_exact_api(
        "^SimpleFluid::TurbulenceScalarSolveDriver<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*>::advance[(]${simplefluid_turbulence_scalar_equation} const&, .*SimpleFluid::LinearSolverOptions const&, .*SimpleFluid::FVM::FaceCoefficientInterpolation[)] const$" 1)
    simplefluid_require_exact_api(
        "^SimpleFluid::TurbulenceScalarSolveDriver<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*>::evaluate_diagnostics[(]${simplefluid_turbulence_scalar_equation} const&, .*SimpleFluid::FVM::FaceCoefficientInterpolation, bool[)]$" 1)
    simplefluid_require_exact_api(
        "^SimpleFluid::TurbulenceSolveDriver<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*>::advance[(]${simplefluid_turbulence_model}&, .*SimpleFluid::LinearSolverOptions const&, .*SimpleFluid::TurbulenceBuoyancyContext<.*> const[*], bool[)]$" 1)
    simplefluid_require_exact_api(
        "^SimpleFluid::TurbulenceSolveDriver<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*>::evaluate_diagnostics[(]${simplefluid_turbulence_model} const&, .*SimpleFluid::TurbulenceBuoyancyContext<.*> const[*], bool, bool[)] const$" 1)
    foreach(simplefluid_turbulence_options IN ITEMS TurbulenceModelOptions Database)
        simplefluid_require_exact_api(
            "^SimpleFluid::TurbulenceSolveDriver<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*>::configure[(]${simplefluid_turbulence_model}&, SimpleFluid::${simplefluid_turbulence_options} const&, .*MaterialPropertyFields<.*> const&, double[)]$" 1)
    endforeach()

    # Geometry refresh, continuity-target projection/assembly, and fixed-flux
    # control remain public for the native mesh specialization.
    foreach(simplefluid_geometry_equation
            IN ITEMS IncompressibleMomentumEquation TemperatureDiffusionEquation
                     ReactingGasModel ScalarVoidFractionDriver)
        simplefluid_require_exact_api(
            "^SimpleFluid::${simplefluid_geometry_equation}<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*::refresh_geometry[(][)]$"
            1)
    endforeach()
    # Shared-cache overloads must coexist with the no-argument entry points.
    # A default argument preserves call syntax, but replaces the exported symbol.
    foreach(simplefluid_geometry_equation
            IN ITEMS IncompressibleMomentumEquation TemperatureDiffusionEquation
                     ReactingGasModel ScalarVoidFractionDriver)
        simplefluid_require_exact_api(
            "^SimpleFluid::${simplefluid_geometry_equation}<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*::refresh_geometry[(].*shared_ptr<SimpleFluid::FVM::TransportGeometryCache<${simplefluid_exact_mesh_specialization_pattern}[ ]*::SharedGeometry const>[)]$"
            1)
    endforeach()
    simplefluid_require_exact_api(
        "^SimpleFluid::CoupledPressureVelocitySolver<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*::assemble[(].*SimpleFluid::VolumeContinuityTarget<.*> const&.*SimpleFluid::FVM::ALEControlVolumeState const[*][)] const$"
        3)
    # Keep the historical target overloads above independently anchored. The
    # explicit-purpose overloads add residual-only assembly without replacing
    # those exported entry points.
    simplefluid_require_exact_api(
        "^SimpleFluid::CoupledPressureVelocitySolver<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*::assemble[(].*SimpleFluid::VolumeContinuityTarget<.*> const&.*SimpleFluid::CoupledAssemblyPurpose[)] const$"
        3)
    foreach(simplefluid_fixed_flux_owner
            IN ITEMS PressureProjectionEquation CoupledPressureVelocitySolver)
        simplefluid_require_exact_api(
            "^SimpleFluid::${simplefluid_fixed_flux_owner}<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*::set_fixed_boundary_flux_provider[(].*[)]$"
            1)
        simplefluid_require_exact_api(
            "^SimpleFluid::${simplefluid_fixed_flux_owner}<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*::clear_fixed_boundary_flux_provider[(][)]$"
            1)
        simplefluid_require_exact_api(
            "^SimpleFluid::${simplefluid_fixed_flux_owner}<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*::pressure_flux_boundary_cache[(].*[)] const$"
            1)
        simplefluid_require_exact_api(
            "^SimpleFluid::${simplefluid_fixed_flux_owner}<.*${simplefluid_exact_mesh_specialization_pattern}[ ]*::apply_fixed_boundary_fluxes[(].*[)] const$"
            1)
    endforeach()
endforeach()

# The protected solver seam owns target installation and geometry invalidation.
simplefluid_require_exact_api(
    "^SimpleFluid::FluidSolver<.*>[ ]*::refine_volume_continuity[(].*[)]$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::FluidSolver<.*>[ ]*::refresh_geometry_dependent_state[(][)]$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::FluidSolver<.*>[ ]*::refresh_pressure_velocity_geometry_state[(][)]$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::FluidSolver<.*>[ ]*::set_volume_continuity_target[(].*[)]$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::FluidSolver<.*>[ ]*::clear_volume_continuity_target[(][)]$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::FluidSolver<.*>[ ]*::courant_transport_face_fluxes[(][)] const$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::BoussinesqSolver<.*>[ ]*::refresh_geometry_dependent_state[(][)]$" 1)

# Anchor the out-of-line planar-motion lifecycle and solver observer. Inline
# getters remain consumer-instantiable and are not stable per-configuration
# dynamic-symbol anchors.
simplefluid_require_exact_api(
    "^SimpleFluid::PlanarALEMeshMotion<.*>[ ]*::PlanarALEMeshMotion[(].*[)]$" 2)
simplefluid_require_exact_api(
    "^SimpleFluid::PlanarALEMeshMotion<.*>[ ]*::~PlanarALEMeshMotion[(][)]$" 3)
simplefluid_require_exact_api(
    "^SimpleFluid::PlanarALEMeshMotion<.*>[ ]*::begin_trial[(].*[)]$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::PlanarALEMeshMotion<.*>[ ]*::accept_trial[(][)]$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::PlanarALEMeshMotion<.*>[ ]*::rollback_trial[(][)]$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::MultiphysicsSolverCoupler<.*>[ ]*::mesh_relative_face_fluxes[(][)] const$" 1)

# The fixed-grid closure exposes an explicit preview/commit transaction and an
# accepted-state snapshot/restore transaction.
simplefluid_require_exact_api(
    "^SimpleFluid::PlanarFreeSurfaceModel::previewUpdate[(]SimpleFluid::FreeSurfaceUpdate const&[)] const$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::PlanarFreeSurfaceModel::commitUpdate[(]SimpleFluid::PlanarFreeSurfaceModel::UpdatePreview const&[)]$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::PlanarFreeSurfaceModel::snapshot[(][)] const$" 1)
simplefluid_require_exact_api(
    "^SimpleFluid::PlanarFreeSurfaceModel::restore[(]SimpleFluid::PlanarFreeSurfaceModel::StateSnapshot const&[)]$" 1)

# Native projection keeps the accumulated and correction-only endpoints
# distinct. Anchor both explicit-target signatures and both historical
# zero-target signatures. The source overload remains separately callable.
# Pack and mesh patterns stop at argument references so the one-pressure
# anchors cannot also match the two-pressure overloads.
set(simplefluid_projection_pack "SimpleFluid::TpetraTypes<[^()&]*>")
set(simplefluid_projection_mesh "SimpleFluid::MeshHandle<${simplefluid_projection_pack}[ ]*>")
set(simplefluid_projection_equation
    "SimpleFluid::PressureProjectionEquation<${simplefluid_projection_pack}, ${simplefluid_projection_mesh}[ ]*>")
set(simplefluid_projection_driver
    "SimpleFluid::PressureProjectionDriver<${simplefluid_projection_pack}, ${simplefluid_projection_mesh}[ ]*>")
set(simplefluid_projection_bc
    "SimpleFluid::FVM::FieldStoredVelocityBoundaryCache<${simplefluid_projection_pack}, ${simplefluid_projection_mesh}[ ]*>")
set(simplefluid_projection_target
    "SimpleFluid::VolumeContinuityTarget<${simplefluid_projection_pack}, ${simplefluid_projection_mesh}[ ]*>")
set(simplefluid_projection_scalar_cell
    "SimpleFluid::FieldStored<SimpleFluid::Field<double, SimpleFluid::CellLocation>, ${simplefluid_projection_pack}, ${simplefluid_projection_mesh}[ ]*>")
set(simplefluid_projection_vector_cell
    "SimpleFluid::FieldStored<SimpleFluid::Field<SimpleFluid::vec3<double>, SimpleFluid::CellLocation>, ${simplefluid_projection_pack}, ${simplefluid_projection_mesh}[ ]*>")
set(simplefluid_projection_scalar_face
    "SimpleFluid::FieldStored<SimpleFluid::Field<double, SimpleFluid::FaceLocation>, ${simplefluid_projection_pack}, ${simplefluid_projection_mesh}[ ]*>")
set(simplefluid_prepared_projection "${simplefluid_projection_equation}::PreparedProjection")
set(simplefluid_projection_vector "Tpetra::Vector<double, int, long long, [^()&]*>")
set(simplefluid_projection_operator "Tpetra::Operator<double, int, long long, [^()&]*>")
simplefluid_require_exact_api(
    "^${simplefluid_projection_equation}::prepare_projection[(]double, double, ${simplefluid_projection_bc} const&, ${simplefluid_projection_target} const&, bool, bool, ${simplefluid_stage3_std}optional<long long>[)] const$" 1)
simplefluid_require_exact_api(
    "^${simplefluid_projection_equation}::apply_non_orthogonal_correction[(]${simplefluid_prepared_projection} const&, ${simplefluid_projection_scalar_cell}&, ${simplefluid_projection_vector}&[)] const$" 1)
simplefluid_require_exact_api(
    "^${simplefluid_projection_equation}::evaluate_full_defect[(]${simplefluid_prepared_projection} const&, ${simplefluid_projection_operator} const&, ${simplefluid_projection_vector} const&, ${simplefluid_projection_scalar_cell}&, ${simplefluid_projection_vector}&, ${simplefluid_projection_vector}&[)] const$" 1)
simplefluid_require_exact_api(
    "^${simplefluid_projection_equation}::recover_candidate[(]${simplefluid_prepared_projection} const&, ${simplefluid_projection_scalar_cell}&, ${simplefluid_projection_vector_cell}&, ${simplefluid_projection_scalar_cell}[*], ${simplefluid_projection_scalar_face}&[)] const$" 1)
set(simplefluid_projection_inputs
    "double, double, ${simplefluid_projection_bc} const&, ${simplefluid_projection_vector_cell}&")
set(simplefluid_projection_single "${simplefluid_projection_equation} const&, ${simplefluid_projection_scalar_cell}&")
set(simplefluid_projection_accumulated "${simplefluid_projection_single}, ${simplefluid_projection_scalar_cell}&")
simplefluid_require_exact_api("^${simplefluid_projection_driver}::project[(]" 5)
foreach(simplefluid_projection_fields IN ITEMS "${simplefluid_projection_single}" "${simplefluid_projection_accumulated}")
    simplefluid_require_exact_api(
        "^${simplefluid_projection_driver}::project[(]${simplefluid_projection_fields}, ${simplefluid_projection_inputs}[)]$" 1)
    simplefluid_require_exact_api(
        "^${simplefluid_projection_driver}::project[(]${simplefluid_projection_fields}, ${simplefluid_projection_inputs}, ${simplefluid_projection_target} const&[)]$" 1)
endforeach()
simplefluid_require_exact_api(
    "^${simplefluid_projection_driver}::project[(]${simplefluid_projection_single}, ${simplefluid_projection_inputs}, ${simplefluid_stage3_std}function<double [(]int[)]> const&[)]$" 1)

# The two private replay methods remain linkable to the test-only accessor.
simplefluid_require_exact_api(
    "^${simplefluid_projection_driver}::project_reusing_cached_predictor[(]${simplefluid_projection_accumulated}, ${simplefluid_projection_inputs}[)]$" 1)
simplefluid_require_exact_api(
    "^${simplefluid_projection_driver}::project_reusing_cached_predictor[(]${simplefluid_projection_accumulated}, ${simplefluid_projection_inputs}, ${simplefluid_projection_target} const&[)]$" 1)
simplefluid_require_exact_api(
    "^${simplefluid_projection_driver}::PressureProjectionDriver[(]${simplefluid_stage3_std}shared_ptr<${simplefluid_projection_mesh} const>, SimpleFluid::LinearSolverOptions[)]$" 2)
simplefluid_require_exact_api(
    "^${simplefluid_projection_driver}::set_projection_method[(]${simplefluid_projection_equation} const&, SimpleFluid::PressureProjectionMethod[)]$" 1)
simplefluid_require_exact_api(
    "^${simplefluid_projection_driver}::set_linear_solver_options[(]SimpleFluid::LinearSolverOptions[)]$" 1)
simplefluid_require_exact_api(
    "^${simplefluid_projection_driver}::refresh_geometry[(]${simplefluid_projection_equation} const&[)]$" 1)
simplefluid_require_exact_api(
    "^${simplefluid_projection_driver}::rebuild_matrix[(]${simplefluid_projection_equation} const&[)] const$" 1)
simplefluid_require_exact_api(
    "^${simplefluid_projection_driver}::solve[(]${simplefluid_projection_scalar_cell}&[)]$" 1)

set(simplefluid_missing_exact_api_patterns)
list(LENGTH simplefluid_required_exact_api_patterns
     simplefluid_required_exact_api_pattern_count)
math(EXPR simplefluid_required_exact_api_last
     "${simplefluid_required_exact_api_pattern_count} - 1")
foreach(simplefluid_required_exact_api_index
        RANGE 0 ${simplefluid_required_exact_api_last})
    list(GET simplefluid_required_exact_api_patterns
         ${simplefluid_required_exact_api_index}
         simplefluid_required_exact_api_pattern)
    list(GET simplefluid_required_exact_api_counts
         ${simplefluid_required_exact_api_index}
         simplefluid_required_exact_api_count)
    set(simplefluid_found_exact_api_count 0)
    foreach(simplefluid_demangled_symbol IN LISTS simplefluid_demangled_symbols)
        if(simplefluid_demangled_symbol MATCHES
           "${simplefluid_required_exact_api_pattern}")
            math(EXPR simplefluid_found_exact_api_count
                 "${simplefluid_found_exact_api_count} + 1")
        endif()
    endforeach()
    if(NOT "${simplefluid_found_exact_api_count}" MATCHES
       "^(${simplefluid_required_exact_api_count})$")
        list(APPEND simplefluid_missing_exact_api_patterns
             "${simplefluid_required_exact_api_pattern} (expected ${simplefluid_required_exact_api_count}, found ${simplefluid_found_exact_api_count})")
    endif()
endforeach()

# Verify the runtime provider: shared Kokkos, or FVM's versioned bridge when
# Trilinos is static. The solver's own API and export checks remain separate.
set(simplefluid_runtime_demangled_symbols "${simplefluid_demangled_symbols}")
set(simplefluid_runtime_has_kokkos_bridge ${simplefluid_kokkos_bridge_symbol_count})
if(DEFINED SIMPLEFLUID_RUNTIME_LIBRARY)
    if(NOT EXISTS "${SIMPLEFLUID_RUNTIME_LIBRARY}")
        message(FATAL_ERROR "SIMPLEFLUID_RUNTIME_LIBRARY must exist")
    endif()
    execute_process(
        COMMAND "${SIMPLEFLUID_NM}" -D --defined-only -j
                "${SIMPLEFLUID_RUNTIME_LIBRARY}"
        RESULT_VARIABLE runtime_nm_result
        OUTPUT_VARIABLE simplefluid_runtime_symbols)
    execute_process(
        COMMAND "${SIMPLEFLUID_READELF}" --dynamic "${SIMPLEFLUID_LIBRARY}"
        RESULT_VARIABLE runtime_readelf_result
        OUTPUT_VARIABLE runtime_dependencies)
    get_filename_component(runtime_name "${SIMPLEFLUID_RUNTIME_LIBRARY}" NAME)
    if(DEFINED SIMPLEFLUID_RUNTIME_SONAME)
        set(runtime_name "${SIMPLEFLUID_RUNTIME_SONAME}")
    endif()
    string(FIND "${runtime_dependencies}" "[${runtime_name}]" runtime_dependency)
    if(NOT runtime_nm_result EQUAL 0 OR NOT runtime_readelf_result EQUAL 0
       OR runtime_dependency EQUAL -1)
        message(FATAL_ERROR "Cannot verify the solver's runtime dependency: ${runtime_name}")
    endif()
    set(simplefluid_runtime_demangled_symbols)
    set(simplefluid_runtime_symbols_to_demangle)
    set(simplefluid_runtime_has_kokkos_bridge FALSE)
    if(SIMPLEFLUID_TRILINOS_SHARED OR SIMPLEFLUID_EXTERNAL_TRILINOS_RUNTIME
       OR simplefluid_runtime_symbols MATCHES "@@SIMPLEFLUID_KOKKOS_RUNTIME_1[.]0")
        set(simplefluid_runtime_has_kokkos_bridge TRUE)
    endif()
    string(REPLACE "\r\n" "\n" simplefluid_runtime_symbols "${simplefluid_runtime_symbols}")
    string(REPLACE "\n" ";" simplefluid_runtime_symbols "${simplefluid_runtime_symbols}")
    # The bundled backend exports the complete selected dependency closure.
    # Keep its potentially large symbol table out of the per-symbol CMake loop.
    string(REGEX REPLACE "\\$$" "" runtime_anchor_pattern "${simplefluid_kokkos_anchor_symbol_pattern}")
    list(FILTER simplefluid_runtime_symbols INCLUDE REGEX "${runtime_anchor_pattern}(@.*)?$")
    foreach(simplefluid_runtime_symbol IN LISTS simplefluid_runtime_symbols)
        if(SIMPLEFLUID_TRILINOS_SHARED OR SIMPLEFLUID_EXTERNAL_TRILINOS_RUNTIME)
            string(REGEX REPLACE "@.*$" "" simplefluid_unversioned_symbol "${simplefluid_runtime_symbol}")
            if(simplefluid_unversioned_symbol MATCHES "${simplefluid_kokkos_anchor_symbol_pattern}")
                list(APPEND simplefluid_runtime_symbols_to_demangle "${simplefluid_unversioned_symbol}")
            endif()
        elseif(simplefluid_runtime_symbol MATCHES "^(.+)@@SIMPLEFLUID_KOKKOS_RUNTIME_1[.]0$")
            set(simplefluid_unversioned_symbol "${CMAKE_MATCH_1}")
            set(simplefluid_runtime_has_kokkos_bridge TRUE)
            if(simplefluid_unversioned_symbol MATCHES "${simplefluid_kokkos_anchor_symbol_pattern}")
                list(APPEND simplefluid_runtime_symbols_to_demangle "${simplefluid_unversioned_symbol}")
            endif()
        endif()
    endforeach()
    # Reuse the solver's anchor filter rather than demangling thousands of
    # unrelated Kokkos template exports from the runtime provider.
    if(simplefluid_runtime_symbols_to_demangle)
        execute_process(
            COMMAND "${SIMPLEFLUID_CXXFILT}" ${simplefluid_runtime_symbols_to_demangle}
            RESULT_VARIABLE runtime_cxxfilt_result
            OUTPUT_VARIABLE simplefluid_runtime_demangled_symbols
            ERROR_VARIABLE runtime_cxxfilt_error
            OUTPUT_STRIP_TRAILING_WHITESPACE)
        if(NOT runtime_cxxfilt_result EQUAL 0)
            message(FATAL_ERROR "Cannot demangle Kokkos runtime exports: ${runtime_cxxfilt_error}")
        endif()
        string(REPLACE "\n" ";" simplefluid_runtime_demangled_symbols
               "${simplefluid_runtime_demangled_symbols}")
    endif()
endif()
set(simplefluid_required_kokkos_patterns
    "^Kokkos::initialize[(]Kokkos::InitializationSettings const&[)]$"
    "^Kokkos::finalize[(][)]$"
    "^Kokkos::is_initialized[(][)]$"
    "^Kokkos::Impl::ExecSpaceManager::get_instance[(][)]$")
set(simplefluid_missing_kokkos_patterns)
if(simplefluid_runtime_has_kokkos_bridge)
    foreach(simplefluid_required_kokkos_pattern IN LISTS simplefluid_required_kokkos_patterns)
        set(simplefluid_found_required_kokkos FALSE)
        foreach(simplefluid_demangled_symbol IN LISTS simplefluid_runtime_demangled_symbols)
            if(simplefluid_demangled_symbol MATCHES "${simplefluid_required_kokkos_pattern}")
                set(simplefluid_found_required_kokkos TRUE)
                break()
            endif()
        endforeach()
        if(NOT simplefluid_found_required_kokkos)
            list(APPEND simplefluid_missing_kokkos_patterns
                 "${simplefluid_required_kokkos_pattern}")
        endif()
    endforeach()
endif()

if(NOT simplefluid_found_api)
    message(FATAL_ERROR
        "${SIMPLEFLUID_LIBRARY} exports no versioned SimpleFluid API")
endif()
if(simplefluid_hidden_undefined_symbols)
    list(JOIN simplefluid_hidden_undefined_symbols "\n  "
         simplefluid_hidden_undefined_symbols)
    message(FATAL_ERROR
        "${SIMPLEFLUID_LIBRARY} contains local hidden undefined symbols; "
        "the linker discarded required archive definitions:\n  "
        "${simplefluid_hidden_undefined_symbols}")
endif()
if(NOT SIMPLEFLUID_TRILINOS_SHARED AND NOT SIMPLEFLUID_EXTERNAL_TRILINOS_RUNTIME
   AND simplefluid_missing_local_definition_symbols)
    list(JOIN simplefluid_missing_local_definition_symbols "\n  "
         simplefluid_missing_local_definition_symbols)
    message(FATAL_ERROR
        "${SIMPLEFLUID_LIBRARY} is missing required local MueLu COMDAT "
        "definitions:\n  ${simplefluid_missing_local_definition_symbols}")
endif()
if(simplefluid_missing_api_patterns)
    list(JOIN simplefluid_missing_api_patterns "\n  "
         simplefluid_missing_api_patterns)
    message(FATAL_ERROR
        "${SIMPLEFLUID_LIBRARY} is missing required public API anchors:\n  "
        "${simplefluid_missing_api_patterns}")
endif()

# Native steady-diffusion solve wrappers are inline in
# NonOrthogonalDiffusionSolve.hh/.ipp. The six retired Mesh-only compiled
# endpoints have no native declared/compiled export counterpart. Their native
# assembly providers remain checked by the FVM export audit; DIC's compiled
# public interface remains anchored above.

if(simplefluid_missing_exact_api_patterns)
    list(JOIN simplefluid_missing_exact_api_patterns "\n  "
         simplefluid_missing_exact_api_patterns)
    message(FATAL_ERROR
        "${SIMPLEFLUID_LIBRARY} has missing or duplicated exact API anchors:\n  "
        "${simplefluid_missing_exact_api_patterns}")
endif()
if(simplefluid_missing_kokkos_patterns)
    list(JOIN simplefluid_missing_kokkos_patterns "\n  "
         simplefluid_missing_kokkos_patterns)
    message(FATAL_ERROR
        "${SIMPLEFLUID_LIBRARY} has an incomplete Kokkos runtime dependency:\n  "
        "${simplefluid_missing_kokkos_patterns}")
endif()
if(SIMPLEFLUID_REQUIRE_STATIC_LIBCXX_RTTI_BRIDGES
   AND simplefluid_missing_teuchos_comm_bridge_symbols)
    list(JOIN simplefluid_missing_teuchos_comm_bridge_symbols "\n  "
         simplefluid_missing_teuchos_comm_bridge_symbols)
    message(FATAL_ERROR
        "${SIMPLEFLUID_LIBRARY} has an incomplete Teuchos Comm RTTI bridge:\n  "
        "${simplefluid_missing_teuchos_comm_bridge_symbols}")
endif()
if(SIMPLEFLUID_REQUIRE_STATIC_LIBCXX_RTTI_BRIDGES
   AND simplefluid_missing_tpetra_rtti_patterns)
    list(JOIN simplefluid_missing_tpetra_rtti_patterns "\n  "
         simplefluid_missing_tpetra_rtti_patterns)
    message(FATAL_ERROR
        "${SIMPLEFLUID_LIBRARY} has an incomplete Tpetra RTTI bridge:\n  "
        "${simplefluid_missing_tpetra_rtti_patterns}")
endif()
if(simplefluid_forbidden_api_symbols)
    list(LENGTH simplefluid_forbidden_api_symbols
         simplefluid_forbidden_api_symbol_count)
    list(SUBLIST simplefluid_forbidden_api_symbols 0 20
         simplefluid_forbidden_api_symbol_sample)
    list(JOIN simplefluid_forbidden_api_symbol_sample "\n  "
         simplefluid_forbidden_api_symbol_sample)
    message(FATAL_ERROR
        "${SIMPLEFLUID_LIBRARY} exports "
        "${simplefluid_forbidden_api_symbol_count} library-internal "
        "SimpleFluid definitions:\n  "
        "${simplefluid_forbidden_api_symbol_sample}")
endif()
# Reject any extra reacting definition, including implementation helpers;
# the namespace itself is not an export allowlist.
foreach(simplefluid_demangled_symbol IN LISTS simplefluid_demangled_symbols)
    if(simplefluid_demangled_symbol MATCHES "^SimpleFluid::Reacting::")
        set(simplefluid_reviewed_reacting_api FALSE)
        foreach(simplefluid_reacting_api_pattern IN LISTS simplefluid_reviewed_reacting_api_patterns)
            if(simplefluid_demangled_symbol MATCHES "${simplefluid_reacting_api_pattern}")
                set(simplefluid_reviewed_reacting_api TRUE)
                break()
            endif()
        endforeach()
        if(NOT simplefluid_reviewed_reacting_api)
            message(FATAL_ERROR
                "Unreviewed reacting dynamic definition: ${simplefluid_demangled_symbol}")
        endif()
    endif()

    if(simplefluid_demangled_symbol MATCHES "^(typeinfo( name)? for|vtable for) SimpleFluid::Reacting::"
       AND NOT simplefluid_demangled_symbol MATCHES "^(typeinfo( name)? for|vtable for) SimpleFluid::Reacting::(CaloricDomainUnresolved|ThermalCaloricRangeError)$"
       AND NOT simplefluid_demangled_symbol MATCHES "^(typeinfo( name)? for|vtable for) ${simplefluid_qbmm_step_size_error}$"
       AND NOT simplefluid_demangled_symbol MATCHES "^(typeinfo( name)? for|vtable for) ${simplefluid_source_corrector_error}$")
        message(FATAL_ERROR
            "Unreviewed reacting RTTI definition: ${simplefluid_demangled_symbol}")
    endif()

    if(simplefluid_demangled_symbol MATCHES "^SimpleFluid::VariableDensityMomentum(Equation|Driver)<")
        set(simplefluid_reviewed_variable_density_api FALSE)
        foreach(simplefluid_variable_density_api_pattern
                IN LISTS simplefluid_reviewed_variable_density_api_patterns)
            if(simplefluid_demangled_symbol MATCHES "${simplefluid_variable_density_api_pattern}")
                set(simplefluid_reviewed_variable_density_api TRUE)
                break()
            endif()
        endforeach()
        if(NOT simplefluid_reviewed_variable_density_api)
            message(FATAL_ERROR
                "Unreviewed variable-density momentum dynamic definition: ${simplefluid_demangled_symbol}")
        endif()
    endif()
endforeach()

# The isothermal/adaptive, solid-conduction, and fixed-grid planar free-surface
# APIs extend the reviewed library shape without widening the export map to
# vendor or implementation-detail namespaces.
# Fixed reviewed reacting API budgets retain develop's ten-percent headroom.
# The preexisting substrate excludes the 142 definitions maintained on the
# separate VoF branch. Exact API anchors and private-family guards above remain
# authoritative; the ceiling never depends on the inspected library.
set(simplefluid_pre_retirement_api_symbol_lower_bound 1250)
set(simplefluid_final_species_cleanup_symbol_delta -35)
set(simplefluid_preexisting_api_symbol_upper_bound 1408)
# The compiled DIC preconditioner retains nine reviewed definitions: two
# constructors, apply, getDomainMap/getRangeMap, RTTI and its vtable/VTT.
# The six former Mesh-only steady-solve exports retired with that mesh class.
set(simplefluid_relocated_fvm_solve_symbol_budget 9)
# Independently reviewed retirements outside the reacting budgets above:
# 51 Mesh-specific ALE/equation definitions, six old solver constructor entries,
# two private predictor seams, and two final species advance/receipt definitions.
set(simplefluid_retired_mesh_exact_symbol_budget 61)
# Carry the former mixed-backend floor forward by the independently reviewed
# retirements: 19 adapters, 4 variable-density, 4 source-history, 1 vapor,
# 4 surface receipts, the 61 exact entries above, and 6 Mesh-only steady solves.
# This fixed policy delta is independent of the inspected library's count.
math(EXPR simplefluid_retired_mesh_total_symbol_budget
    "19 + 4 + 4 + 1 + 4 + ${simplefluid_retired_mesh_exact_symbol_budget} + 6")
math(EXPR simplefluid_api_symbol_lower_bound
    "${simplefluid_pre_retirement_api_symbol_lower_bound} - ${simplefluid_retired_mesh_total_symbol_budget}")
math(EXPR simplefluid_api_symbol_upper_bound
    "${simplefluid_preexisting_api_symbol_upper_bound} + ${simplefluid_coupled_restart_public_symbol_budget} + ${simplefluid_qbmm_report_public_symbol_budget} + ${simplefluid_qbmm_transport_public_symbol_budget} + ${simplefluid_qbmm_source_public_symbol_budget} + ${simplefluid_qbmm_state_public_symbol_budget} + ${simplefluid_qbmm_public_symbol_budget} + ${simplefluid_eqmom_public_symbol_budget} + ${simplefluid_eqmom_sources_public_symbol_budget} + ${simplefluid_eqmom_capillary_public_symbol_budget} + ${simplefluid_eqmom_solver_public_symbol_budget} + ${simplefluid_reacting_schema_public_symbol_budget} + ${simplefluid_reacting_thermodynamic_public_symbol_budget} + ${simplefluid_species_adapters_public_symbol_budget} + ${simplefluid_low_mach_public_symbol_budget} + ${simplefluid_source_history_public_symbol_budget} + ${simplefluid_source_corrector_public_symbol_budget} + ${simplefluid_qbmm_step_size_rtti_budget} + ${simplefluid_caloric_domain_public_symbol_budget} + ${simplefluid_species_diffusion_public_symbol_budget} + ${simplefluid_population_events_public_symbol_budget} + ${simplefluid_population_process_public_symbol_budget} + ${simplefluid_species_surface_public_symbol_budget} + ${simplefluid_native_ale_public_symbol_budget} + ${simplefluid_conditioned_thermal_public_symbol_budget} + ${simplefluid_bouss_vapor_public_symbol_budget} + ${simplefluid_final_species_cleanup_symbol_delta} + ${simplefluid_relocated_fvm_solve_symbol_budget} - ${simplefluid_retired_mesh_exact_symbol_budget}")
math(EXPR simplefluid_api_symbol_reviewed_maximum
    "${simplefluid_api_symbol_upper_bound} + ${simplefluid_celata_slip_public_symbol_budget} + ${simplefluid_algebraic_slip_public_symbol_budget} + ${simplefluid_bouss_eqmom_public_symbol_budget} - 3")
math(EXPR simplefluid_api_symbol_upper_bound
    "(${simplefluid_api_symbol_reviewed_maximum} * 110 + 99) / 100")
if(simplefluid_api_symbol_count LESS simplefluid_api_symbol_lower_bound
   OR simplefluid_api_symbol_count GREATER simplefluid_api_symbol_upper_bound)
    message(FATAL_ERROR
        "${SIMPLEFLUID_LIBRARY} exports ${simplefluid_api_symbol_count} "
        "SimpleFluid symbols; the reviewed public-API range is "
        "${simplefluid_api_symbol_lower_bound} to ${simplefluid_api_symbol_upper_bound}")
endif()
if(simplefluid_kokkos_bridge_symbol_count GREATER
   SIMPLEFLUID_KOKKOS_BRIDGE_SYMBOL_CEILING)
    message(FATAL_ERROR
        "${SIMPLEFLUID_LIBRARY} exports "
        "${simplefluid_kokkos_bridge_symbol_count} Kokkos runtime symbols; "
        "the validated static-Trilinos compatibility ceiling is "
        "${SIMPLEFLUID_KOKKOS_BRIDGE_SYMBOL_CEILING}")
endif()
if(simplefluid_tpetra_rtti_symbol_count GREATER
   SIMPLEFLUID_TPETRA_RTTI_SYMBOL_CEILING)
    message(FATAL_ERROR
        "${SIMPLEFLUID_LIBRARY} exports "
        "${simplefluid_tpetra_rtti_symbol_count} Tpetra RTTI symbols; "
        "the reviewed transfer-RTTI ceiling is "
        "${SIMPLEFLUID_TPETRA_RTTI_SYMBOL_CEILING}")
endif()
if(simplefluid_unexpected_symbols)
    list(LENGTH simplefluid_unexpected_symbols
         simplefluid_unexpected_symbol_count)
    list(SUBLIST simplefluid_unexpected_symbols 0 20
         simplefluid_unexpected_symbol_sample)
    list(JOIN simplefluid_unexpected_symbol_sample "\n  "
         simplefluid_unexpected_symbol_sample)
    message(FATAL_ERROR
        "${SIMPLEFLUID_LIBRARY} has ${simplefluid_unexpected_symbol_count} "
        "unexpected dynamic definitions:\n  "
        "${simplefluid_unexpected_symbol_sample}")
endif()
message(STATUS
    "ELF exports verified: ${simplefluid_api_symbol_count} SimpleFluid API "
    "symbols (reviewed range ${simplefluid_api_symbol_lower_bound} to "
    "${simplefluid_api_symbol_upper_bound})")
