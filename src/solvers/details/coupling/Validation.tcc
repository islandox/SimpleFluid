/**
 * @file Validation.tcc
 * @brief Collective model compatibility and boundary support checks.
 */

#include "equations/BoussFiniteVapor.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/MultiphysicsSolverCoupler.hh"
#include "solvers/details/coupling/Configuration.hh"

#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace SimpleFluid
{

/** @brief Reject rank-divergent optional-model ownership before conditional collectives. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::validate_collective_model_state() const
{
    const auto communicator = d_solver->d_mesh->owned_cell_map()->getComm();
    constexpr int absent = -1;
    const std::array<int, 26> local_model_state{static_cast<int>(d_free_surface_model != nullptr),
        d_free_surface_model ? static_cast<int>(d_free_surface_model->initialized()) : absent,
        d_free_surface_model ? static_cast<int>(d_free_surface_options.enabled) : absent,
        d_free_surface_model ? static_cast<int>(d_free_surface_options.mode) : absent,
        d_free_surface_model ? static_cast<int>(d_free_surface_options.headspace.mode) : absent,
        static_cast<int>(d_liquid_mass_inventory != nullptr),
        d_liquid_mass_inventory ? static_cast<int>(d_liquid_mass_inventory->initialized()) : absent,
        static_cast<int>(d_clear_level != nullptr), static_cast<int>(d_pool_level != nullptr),
        static_cast<int>(d_headspace_pressure != nullptr), static_cast<int>(d_pool_occupancy != nullptr),
        static_cast<int>(d_reacting_gas_model != nullptr),
        d_reacting_gas_model ? static_cast<int>(d_reacting_gas_model->mode()) : absent,
        d_reacting_gas_model ? static_cast<int>(d_reacting_gas_model->options().pressure_mode) : absent,
        d_reacting_gas_model ? static_cast<int>(d_reacting_gas_model->initial_state_initialized()) : absent,
        static_cast<int>(d_boiling_source_model != nullptr),
        d_boiling_source_model ? static_cast<int>(d_boiling_source_model->enabled()) : absent,
        d_boiling_source_model ? static_cast<int>(d_boiling_source_model->phase_change_completion_pending()) : absent,
        static_cast<int>(d_scalar_void_fraction_model != nullptr),
        static_cast<int>(d_material_feedback_model != nullptr),
        d_material_feedback_model ? static_cast<int>(d_material_feedback_model->options().density_mode) : absent,
        static_cast<int>(d_prescribed_heat_source != nullptr),
        static_cast<int>(d_solver->stored_turbulence_model().enabled()),
        static_cast<int>(d_solver->d_physical_model_enabled), static_cast<int>(d_solver->d_primary_fields_initialized),
        static_cast<int>(d_free_surface_step_failed)};
    std::array<int, 26> minimum_model_state{};
    std::array<int, 26> maximum_model_state{};
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, static_cast<int>(local_model_state.size()),
        local_model_state.data(), minimum_model_state.data());
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, static_cast<int>(local_model_state.size()),
        local_model_state.data(), maximum_model_state.data());
    if (minimum_model_state != maximum_model_state)
    {
        throw std::invalid_argument(
            "Boussinesq optional-model presence, enabled state, modes, and dependent ownership must match on every "
            "mesh rank.");
    }
    collective_detail::require_uniform_value(*d_solver->d_mesh,
        static_cast<int>(d_reacting_gas_model && bool(d_reacting_gas_model->options().bouss_reference)),
        "Bouss reference thermal owner presence");
}

/**
 * @brief Validate free-surface ownership and pressure-coupling seams.
 *
 * Scalar void is accepted only when a conservative model owns it.  The
 * schema-owned reacting gas model owns its bounded mirror; standalone boiling owns only
 * the globally tracked submerged-steam volume.
 */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::validate_free_surface_configuration(
    const FreeSurfaceOptions& options, const HeadspaceModel* proposed_headspace) const
{
    if (d_reacting_gas_model && d_reacting_gas_model->options().bouss_reference)
        throw std::invalid_argument("Reference-volume Bouss vapor has no supplied-EOS free-surface/ALE contract.");

    validate_free_surface_options(options);
    if (d_reacting_gas_model && d_reacting_gas_model->options().eqmom &&
        (!options.enabled || options.mode != FreeSurfaceMode::PlanarALE ||
            options.headspace.mode != HeadspaceMode::Vented ||
            d_reacting_gas_model->options().free_surface_patches.front() != options.ale.top_boundary))
        throw std::invalid_argument("Boussinesq EQMOM requires vented planar ALE with a single matching top cap.");
    if (!options.enabled)
    {
        return;
    }
    if (d_reacting_gas_model && d_reacting_gas_model->enabled() && d_reacting_gas_model->species_enabled())
    {
        if (d_reacting_gas_model->options().source_schedule ==
            ReactingSourceSchedule::PrescribedCarrierAfterTemperature)
            throw std::invalid_argument("Post-temperature gas references cannot configure a free-surface owner.");
        if (options.liquid_mass.mode != LiquidVolumeMode::CellMassInventory ||
            options.liquid_mass.depletion_policy != FreeSurfaceRangePolicy::Error ||
            (d_boiling_source_model && d_boiling_source_model->enabled()))
            throw std::invalid_argument(
                "Typed species surface requires a cellMassInventory/error follower and no independent boiling owner.");
        if (options.headspace.mode == HeadspaceMode::Closed)
        {
            const auto* closure = proposed_headspace
                                      ? proposed_headspace
                                      : (d_free_surface_model ? &d_free_surface_model->headspace() : nullptr);
            if (!closure || options.headspace.infer_initial_moles)
                throw std::invalid_argument("Typed closed headspace requires an explicit catalog-bound closure.");
            const auto& metadata = closure->metadata();
            const auto& bounds = metadata.validity_bounds;
            if (metadata.catalog_fingerprint !=
                    d_reacting_gas_model->options().reaction_mechanism->catalog().fingerprint() ||
                metadata.provider_identity.empty() || metadata.provider_revision == 0 ||
                !metadata.prescribed_temperature_only ||
                !std::ranges::all_of(bounds, [](auto value) { return std::isfinite(value); }) ||
                !(bounds[0] > 0 && bounds[1] > bounds[0] && bounds[2] > 0 && bounds[3] > bounds[2]))
                throw std::invalid_argument("Supplied closed-mixture metadata/schema/bounds are invalid.");
        }
    }
    if (options.headspace.temperature_mode == HeadspaceTemperatureMode::External &&
        (options.mode != FreeSurfaceMode::PlanarALE || !d_thermal_participant))
        throw std::invalid_argument("External headspace temperature requires a typed planar ALE thermal participant.");
    if (options.mode == FreeSurfaceMode::PlanarALE)
    {
        validate_planar_ale_support(options);
    }

    if (d_reacting_gas_model && d_reacting_gas_model->mode() == ReactingGasMode::Species &&
        d_reacting_gas_model->options().pressure_mode != ReactingPressureMode::Constant &&
        d_reacting_gas_model->options().pressure_mode != ReactingPressureMode::Reconstructed)
    {
        throw std::invalid_argument("Planar free-surface coupling requires constant or reconstructed "
                                    "reacting absolute pressure.");
    }
    if (options.headspace.mode == HeadspaceMode::Closed && d_boiling_source_model && d_boiling_source_model->enabled())
    {
        throw std::invalid_argument(
            "Closed free-surface coupling cannot use the fixed-temperature boiling model; pressure-dependent "
            "saturation from absolute headspace pressure is not implemented.");
    }

    if (!d_scalar_void_fraction_model || (d_reacting_gas_model && d_reacting_gas_model->enabled() &&
                                             d_reacting_gas_model->supplies_void_fraction()))
    {
        return;
    }

    const auto represented_void = scalar_void_volume();
    const auto owned_steam_volume = d_boiling_source_model && d_boiling_source_model->enabled()
                                        ? d_boiling_source_model->global_submerged_steam_volume()
                                        : scalar_type{};
    const auto scale = std::max(scalar_type{1}, std::max(std::abs(represented_void), std::abs(owned_steam_volume)));
    const auto tolerance = std::max(scalar_type{128} * std::numeric_limits<scalar_type>::epsilon() * scale,
        static_cast<scalar_type>(
            options.coupling.volume_absolute_tolerance + options.coupling.volume_relative_tolerance * scale));
    if (std::abs(represented_void - owned_steam_volume) > tolerance)
    {
        throw std::invalid_argument("The planar free-surface budget rejects nonzero scalar void "
                                    "that is not owned by a conservative submerged-gas inventory.");
    }
}

/** @brief Require every rank-global ALE runtime choice to match exactly. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::validate_planar_ale_runtime_parity() const
{
    const auto* feedback_options = d_material_feedback_model ? &d_material_feedback_model->options() : nullptr;
    const auto* gas_options = d_reacting_gas_model ? &d_reacting_gas_model->options() : nullptr;
    std::vector<std::pair<std::string, bool>> temperature_sources;
    temperature_sources.reserve(d_solver->stored_temperature_sources().entries().size());
    for (const auto& [name, source] : d_solver->stored_temperature_sources().entries())
    {
        temperature_sources.emplace_back(name, source->enabled());
    }
    const auto local_encoding = coupling_detail::encode_planar_ale_runtime_options(d_solver->d_problem.time_options(),
        d_solver->d_problem.linear_options(), d_solver->pressure_linear_solver_options(),
        d_solver->momentum_linear_solver_options(), d_solver->d_model_options, feedback_options, gas_options,
        d_solver->d_problem.boundary_conditions(), temperature_sources, d_solver->has_mutable_mesh_handle(),
        d_solver->physical_transport_enabled(),
        d_solver->stored_turbulence_model().enabled(), d_boiling_source_model && d_boiling_source_model->enabled(),
        d_scalar_void_fraction_explicitly_configured,
        d_solver->stored_material_properties().has_updater(),
        d_solver->stored_temperature_sources().has_dynamic_updates());

    const auto communicator = d_solver->d_mesh->owned_cell_map()->getComm();
    const auto rank = communicator->getRank();
    long long root_size = rank == 0 ? static_cast<long long>(local_encoding.size()) : 0LL;
    Teuchos::broadcast(*communicator, 0, 1, &root_size);
    if (root_size < 0 || root_size > std::numeric_limits<int>::max())
    {
        throw std::invalid_argument("planarALE runtime-option encoding is too large for MPI broadcast.");
    }
    std::string root_encoding(static_cast<size_t>(root_size), '\0');
    if (rank == 0)
    {
        root_encoding = local_encoding;
    }
    if (!root_encoding.empty())
    {
        Teuchos::broadcast(*communicator, 0, static_cast<int>(root_encoding.size()), root_encoding.data());
    }
    const int local_mismatch = local_encoding == root_encoding ? 0 : 1;
    int any_mismatch = 0;
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_mismatch, &any_mismatch);
    if (any_mismatch != 0)
    {
        throw std::invalid_argument(
            "planarALE time, linear, material, gas, boundary, and active-model options must match on every rank.");
    }
}

/** @brief Fail closed unless every active equation belongs to the tested ALE matrix. */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::validate_planar_ale_support(const FreeSurfaceOptions& options) const
{
    validate_planar_ale_runtime_parity();
    if (!d_solver->has_mutable_mesh_handle())
    {
        throw std::invalid_argument(
            std::string(planar_ale_unavailable_diagnostic) + " A const-only solver mesh cannot be moved.");
    }
    if (!d_solver->physical_transport_enabled())
    {
        throw std::invalid_argument("planarALE requires dimensional physical Boussinesq temperature transport.");
    }
    if (options.vessel.mode != VesselVolumeMapMode::ConstantArea ||
        options.liquid_mass.mode != LiquidVolumeMode::CellMassInventory ||
        options.range_policy != FreeSurfaceRangePolicy::Error ||
        options.liquid_mass.depletion_policy != FreeSurfaceRangePolicy::Error ||
        options.headspace.mode != HeadspaceMode::Vented ||
        (options.headspace.temperature_mode != HeadspaceTemperatureMode::Fixed &&
            !(options.headspace.temperature_mode == HeadspaceTemperatureMode::External && d_thermal_participant)))
    {
        throw std::invalid_argument("planarALE initially requires constantArea, cellMassInventory, fixed or typed "
                                    "external-temperature vented headspace, "
                                    "and error range/depletion policies.");
    }
    if (d_solver->stored_turbulence_model().enabled())
    {
        throw std::invalid_argument("planarALE does not yet support RANS transports, wall distance, or wall laws.");
    }
    if (d_boiling_source_model && d_boiling_source_model->enabled())
    {
        throw std::invalid_argument(
            "planarALE initially rejects boiling/steam transport.");
    }
    if (d_scalar_void_fraction_explicitly_configured &&
        (!d_reacting_gas_model || !d_reacting_gas_model->supplies_void_fraction()))
    {
        throw std::invalid_argument(
            "planarALE rejects scalar-void-only evolution; a conservative gas owner is required.");
    }
    if (!d_material_feedback_model ||
        d_material_feedback_model->options().density_mode != DensityFeedbackMode::BoussinesqTemperatureOnly ||
        d_material_feedback_model->options().thermal_expansion == scalar_type{})
    {
        throw std::invalid_argument("planarALE requires pure-liquid BoussinesqTemperatureOnly density feedback with "
                                    "nonzero thermal expansion.");
    }
    const auto gravity = d_solver->d_problem.time_options().gravity_vector();
    const auto axis = static_cast<size_t>(options.gravity_axis);
    const std::array<scalar_type, 3> gravity_components{
        static_cast<scalar_type>(gravity.x), static_cast<scalar_type>(gravity.y), static_cast<scalar_type>(gravity.z)};
    bool transverse_gravity = false;
    for (size_t component = 0; component < gravity_components.size(); ++component)
    {
        transverse_gravity =
            transverse_gravity || (component != axis && gravity_components[component] != scalar_type{});
    }
    if (transverse_gravity || gravity_components[axis] > scalar_type{})
    {
        throw std::invalid_argument("planarALE gravity must be zero or point inward along the selected moving-top "
                                    "axis, with no transverse component.");
    }
    if (d_solver->stored_material_properties().has_updater() ||
        d_solver->stored_temperature_sources().has_dynamic_updates())
    {
        throw std::invalid_argument(
            "planarALE rejects dynamic user material/source callbacks because they are not rollback-safe.");
    }

    // A spatially anchored prescribed_heat profile would retain stale cell values after
    // the mesh moves.  Until that source owns an epoch-aware refresh contract,
    // every ALE heat/reacting_gas use must be geometry-invariant.
    if (d_prescribed_heat_source && !d_prescribed_heat_source->has_interval_energy())
    {
        scalar_type local_minimum_prescribed_heat = std::numeric_limits<scalar_type>::infinity();
        scalar_type local_maximum_prescribed_heat = -std::numeric_limits<scalar_type>::infinity();
        for (size_t owned = 0; owned < d_solver->d_mesh->num_owned_cells(); ++owned)
        {
            const auto value = d_prescribed_heat_source->field().value(static_cast<local_ordinal_type>(owned));
            local_minimum_prescribed_heat = std::min(local_minimum_prescribed_heat, value);
            local_maximum_prescribed_heat = std::max(local_maximum_prescribed_heat, value);
        }
        scalar_type global_minimum_prescribed_heat{};
        scalar_type global_maximum_prescribed_heat{};
        Teuchos::reduceAll(*d_solver->d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MIN, 1,
            &local_minimum_prescribed_heat, &global_minimum_prescribed_heat);
        Teuchos::reduceAll(*d_solver->d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1,
            &local_maximum_prescribed_heat, &global_maximum_prescribed_heat);
        if (global_minimum_prescribed_heat != global_maximum_prescribed_heat)
        {
            throw std::invalid_argument(
                "planarALE currently requires a uniform geometry-invariant prescribed_heat-power "
                "field; Gaussian and other spatial profiles are not epoch-aware.");
        }
    }

    if (d_reacting_gas_model && d_reacting_gas_model->enabled())
    {
        if (!d_reacting_gas_model->species_enabled() && !d_prescribed_heat_source)
        {
            throw std::invalid_argument("planarALE Schema-owned reacting gas requires an authoritative "
                                        "prescribed_heat-power source before setup.");
        }
        if (options.ale.maximum_correctors < 2)
        {
            throw std::invalid_argument("planarALE Schema-owned reacting gas requires at least two outer correctors to "
                                        "couple gas state and geometry.");
        }
        const auto& gas = d_reacting_gas_model->options();
        if (gas.mode != ReactingGasMode::Species || gas.solution_transport != ReactingTransportMode::Advective ||
            gas.bubble_transport != BubbleTransportMode::General ||
            (gas.pressure_mode != ReactingPressureMode::Constant &&
                gas.pressure_mode != ReactingPressureMode::Reconstructed) ||
            gas.free_surface_patches != std::vector<std::string>{options.ale.top_boundary})
        {
            throw std::invalid_argument(
                "planarALE reacting_gas requires Species, advective solution, general bubble "
                "transport, constant/reconstructed pressure, and exactly the configured moving-top escape patch.");
        }
    }

    validate_planar_ale_boundaries(options);
}

template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::validate_planar_ale_boundaries(const FreeSurfaceOptions& options) const
{
    const auto& boundaries = d_solver->d_problem.boundary_conditions();
    const auto pressure = boundaries.pressure.find(options.ale.top_boundary);
    if (pressure == boundaries.pressure.end() || pressure->second.type != BoundaryConditionType::Dirichlet ||
        pressure->second.value != scalar_type{})
    {
        throw std::invalid_argument("planarALE moving top requires a zero-gauge Dirichlet physical-pressure boundary.");
    }
    const auto velocity_boundary = boundaries.velocity.find(options.ale.top_boundary);
    if (velocity_boundary == boundaries.velocity.end() ||
        (velocity_boundary->second.type != BoundaryConditionType::Slip &&
            velocity_boundary->second.type != BoundaryConditionType::Dirichlet) ||
        (velocity_boundary->second.type == BoundaryConditionType::Dirichlet &&
            (velocity_boundary->second.value.x != scalar_type{} || velocity_boundary->second.value.y != scalar_type{} ||
                velocity_boundary->second.value.z != scalar_type{})))
    {
        throw std::invalid_argument(
            "planarALE moving top requires a configured slip or Dirichlet liquid-velocity boundary.");
    }
    int local_open_nonmoving_boundary = 0;
    for (const auto& [batch_id, batch] : d_solver->d_mesh->boundary_batches())
    {
        (void) batch;
        const auto name = d_solver->d_mesh->boundary_batch_name(batch_id);
        if (name == options.ale.top_boundary)
        {
            continue;
        }
        const auto velocity = boundaries.velocity.find(name);
        const auto pressure_condition = boundaries.pressure.find(name);
        const bool closed_velocity =
            velocity != boundaries.velocity.end() &&
            (velocity->second.type == BoundaryConditionType::NoSlip ||
                velocity->second.type == BoundaryConditionType::Slip ||
                (velocity->second.type == BoundaryConditionType::Dirichlet &&
                    velocity->second.value.x == scalar_type{} && velocity->second.value.y == scalar_type{} &&
                    velocity->second.value.z == scalar_type{}));
        const bool neutral_pressure = pressure_condition == boundaries.pressure.end() ||
                                      (pressure_condition->second.type == BoundaryConditionType::Neumann &&
                                          pressure_condition->second.value == scalar_type{});
        if (!closed_velocity || !neutral_pressure)
        {
            local_open_nonmoving_boundary = 1;
        }
    }
    int any_open_nonmoving_boundary = 0;
    Teuchos::reduceAll(*d_solver->d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1,
        &local_open_nonmoving_boundary, &any_open_nonmoving_boundary);
    if (any_open_nonmoving_boundary != 0)
    {
        throw std::invalid_argument(
            "planarALE initially rejects physical liquid inlets/outlets; every nonmoving boundary must be "
            "closed with homogeneous Neumann pressure.");
    }
    for (const auto& [name, condition] : boundaries.temperature)
    {
        (void) name;
        if (condition.type != BoundaryConditionType::Neumann || condition.value != scalar_type{})
        {
            throw std::invalid_argument(
                "planarALE initially supports adiabatic temperature boundaries only; use volumetric heating.");
        }
    }
}

/**
 * @brief Reject incompatible cross-model selections before a step starts.
 *
 * Field availability remains a phase-local validation because authoritative
 * fraction fields may be initialized or updated earlier in the same step.
 *
 * @tparam Pack Tpetra type pack.
 */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::validate_step_coupling() const
{
    validate_collective_model_state();
    collective_detail::collective_local_validation(*d_solver->d_mesh, "Post-temperature reference support",
        [&]
        {
            if (d_reacting_gas_model && d_reacting_gas_model->species_enabled() &&
                d_reacting_gas_model->options().source_schedule ==
                    ReactingSourceSchedule::PrescribedCarrierAfterTemperature &&
                ((d_boiling_source_model && d_boiling_source_model->enabled()) || d_free_surface_model ||
                    planar_ale_enabled() || d_thermal_participant))
                throw std::invalid_argument(
                    "Post-temperature gas references require fixed-grid carrier storage without boiling "
                    "or surface ownership.");
        });
    collective_detail::collective_local_validation(*d_solver->d_mesh, "Coupled nonlinear model support",
        [&]
        {
            if (d_solver->d_problem.time_options().pressure_velocity_coupling ==
                    PressureVelocityCoupling::CoupledNonlinear &&
                (d_free_surface_model || d_boiling_source_model))
                throw std::invalid_argument("coupledNonlinear does not support free surface or boiling.");
        });
    if (d_thermal_participant)
        collective_detail::collective_local_validation(*d_solver->d_mesh, "Thermal participant step support",
            [&]
            {
                if (d_thermal_participant && !planar_ale_enabled())
                    throw std::invalid_argument("Thermal participant is supported only by planar ALE advances.");
            });
    if (d_free_surface_step_failed)
    {
        throw std::logic_error(
            "A prior step failed after upstream multiphysics state advanced; reconstruct the solver from its last "
            "accepted state before retrying.");
    }
    d_solver->validate_step_state();
    if (d_reacting_gas_model && d_reacting_gas_model->options().bouss_reference)
    {
        collective_detail::collective_local_validation(*d_solver->d_mesh, "Coordinated Bouss scalar storage",
            [&]
            {
                const auto& reference = *d_reacting_gas_model->options().bouss_reference;
                if (d_free_surface_model || d_active_ale || d_thermal_participant ||
                    (d_boiling_source_model && d_boiling_source_model->enabled()) ||
                    d_solver->d_problem.time_options().pressure_velocity_coupling ==
                        PressureVelocityCoupling::CoupledNonlinear ||
                    !d_bouss_temperature_density || !d_solver->physical_transport_enabled() ||
                    d_solver->stored_material_properties().has_updater() ||
                    reference.thermalDensity != d_solver->d_model_options.reference_density)
                    throw std::invalid_argument("Coordinated Bouss vapor supports fixed-grid sensible storage only; "
                                                "independent boiling, coupled nonlinear flow, free surface/ALE and "
                                                "phase-U owners are not combined.");
                const auto& cp = d_solver->stored_material_properties().specific_heat_capacity;
                for (std::size_t owned = 0; owned < d_solver->d_mesh->num_owned_cells(); ++owned)
                    if (cp.value(static_cast<local_ordinal_type>(owned)) != reference.heatCapacity)
                        throw std::invalid_argument(
                            "Coordinated Bouss vapor requires its declared constant cp; "
                            "variable-cp storage schedules are not implemented by this adapter.");
            });
    }

    if (d_reacting_gas_model && d_reacting_gas_model->enabled() &&
        d_reacting_gas_model->supplies_void_fraction() && d_boiling_source_model && d_boiling_source_model->enabled())
    {
        throw std::logic_error("Schema-owned reacting gas cannot advance with boiling "
                               "until vapor mass is coupled to bubble inventories.");
    }
    if (d_reacting_gas_model && d_reacting_gas_model->enabled() &&
        d_reacting_gas_model->supplies_void_fraction() && d_scalar_void_fraction_model &&
        (d_scalar_void_fraction_model->options().alpha_min != d_reacting_gas_model->options().alpha_min ||
            d_scalar_void_fraction_model->options().alpha_max != d_reacting_gas_model->options().alpha_max))
    {
        throw std::logic_error("Schema-owned reacting gas cannot advance with mismatched scalar mirror "
                               "void-fraction bounds.");
    }
    if (d_reacting_gas_model && d_reacting_gas_model->enabled() &&
        d_reacting_gas_model->supplies_void_fraction() && d_scalar_void_fraction_model &&
        std::isfinite(d_scalar_void_fraction_model->options().alpha_collapse_time))
    {
        throw std::logic_error("Schema-owned reacting gas cannot advance with scalar void collapse "
                               "until bubble inventory removal is coupled conservatively.");
    }
    if (d_free_surface_model)
    {
        validate_free_surface_configuration(d_free_surface_options);
    }
}

} // namespace SimpleFluid
