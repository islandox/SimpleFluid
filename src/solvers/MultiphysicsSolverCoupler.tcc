/**
 * @file MultiphysicsSolverCoupler.tcc
 * @brief Solver lease, model registration, initialization and lifecycle.
 */

#include "equations/BoussFiniteVapor.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/MultiphysicsSolverCoupler.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>

namespace SimpleFluid
{

/** @brief Retain the solver and acquire one external-controller lease. */
template<TpetraTypePack Pack>
MultiphysicsSolverCoupler<Pack>::MultiphysicsSolverCoupler(solver_pointer solver) : d_solver(std::move(solver))
{
    if (!d_solver)
        throw std::invalid_argument("MultiphysicsSolverCoupler requires non-null shared solver ownership.");

    collective_detail::collective_local_validation(*d_solver->d_mesh, "External multiphysics controller",
        [&]
        {
            if (!d_solver->d_external_step_controller.expired() || d_solver->d_step_failed)
                throw std::logic_error("A timestep controller is already bound to this Boussinesq solver.");
            d_controller_lease = std::make_shared<const int>(0);
        });
    d_solver->d_external_step_controller = d_controller_lease;
}

/** @brief Initialize fields through the referenced solver, then dependent inventories. */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::initialize_linear_temperature(
    const vec_type& direction, scalar_type hot_at_min, scalar_type cold_at_max, scalar_type initial_pressure)
{
    d_solver->initialize_linear_temperature(direction, hot_at_min, cold_at_max, initial_pressure);
    initialize_primary_state();
}
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::initialize_heated_box(scalar_type hot, scalar_type cold, scalar_type pressure)
{
    initialize_linear_temperature({1, 0, 0}, hot, cold, pressure);
}
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::initialize_bottom_hot_top_cold(
    scalar_type hot, scalar_type cold, scalar_type pressure)
{
    initialize_linear_temperature({0, 0, 1}, hot, cold, pressure);
}
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::set_material_updater(typename material_type::updater_type updater)
{
    if (d_liquid_mass_inventory && d_liquid_mass_inventory->initialized())
        throw std::logic_error(
            "Configure material updates before initializing the free-surface liquid-mass reference state.");
    d_solver->set_material_updater(std::move(updater));
}

/** @brief Refresh equation geometry, then the optional model caches owned here. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::refresh_geometry_dependent_state()
{
    d_solver->refresh_geometry_dependent_state();
    refresh_geometry_dependent_models();
}

/** @brief Refresh optional-model geometry after the bound equations refresh. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::refresh_geometry_dependent_models()
{
    const auto& geometry = d_solver->d_shared_transport_geometry->shared_geometry();
    if (d_reacting_gas_model)
    {
        d_reacting_gas_model->refresh_geometry(geometry);
    }
    if (d_scalar_void_fraction_driver)
    {
        d_scalar_void_fraction_driver->refresh_geometry(geometry);
    }
    if (d_liquid_mass_inventory)
    {
        d_liquid_mass_inventory->refresh_geometry();
    }
}

/** @brief Initialize gas and free-surface dependencies after primary fields publish. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::initialize_primary_state()
{
    const bool pending_free_surface = d_free_surface_model && !d_free_surface_model->initialized();
    if (!pending_free_surface)
    {
        if (d_free_surface_model && d_material_feedback_model)
        {
            refresh_material_feedback(d_solver->d_time);
        }
        initialize_reacting_gas_state(true);
    }
    initialize_free_surface_if_needed();
}

/**
 * @brief Enable physical transport and return mutable temperature sources.
 *
 * @tparam Pack Tpetra type pack.
 * @return Problem-owned source registry.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::temperature_sources() -> temperature_source_registry_type&
{
    d_solver->d_physical_model_enabled = true;
    return d_solver->stored_temperature_sources();
}

/**
 * @brief Return the immutable temperature-source registry.
 *
 * @tparam Pack Tpetra type pack.
 * @return Problem-owned source registry.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::temperature_sources() const -> const temperature_source_registry_type&
{
    return d_solver->stored_temperature_sources();
}

/**
 * @brief Add a named volumetric temperature source.
 *
 * @tparam Pack Tpetra type pack.
 * @param name Unique source name.
 * @param initial_power_density Initial source power density.
 * @return Newly registered source.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::add_temperature_source(std::string name, scalar_type initial_power_density)
    -> volumetric_source_type&
{
    return d_solver->add_temperature_source(std::move(name), initial_power_density);
}

/**
 * @brief Create the reserved prescribed_heat power source.
 *
 * @tparam Pack Tpetra type pack.
 * @return Newly created prescribed_heat source.
 * @throws std::invalid_argument if a prescribed_heat source already exists.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::add_prescribed_heat_source() -> prescribed_heat_source_type&
{
    collective_detail::collective_local_validation(*d_solver->d_mesh, "Prescribed heat source registration",
        [&]
        {
            if (d_prescribed_heat_source)
            {
                throw std::invalid_argument("BoussinesqSolver already has a prescribed_heat power source.");
            }
        });
    d_prescribed_heat_source =
        std::make_unique<prescribed_heat_source_type>(d_solver->d_mesh, d_solver->stored_temperature_sources());
    d_solver->d_physical_model_enabled = true;
    return *d_prescribed_heat_source;
}

/**
 * @brief Configure or disable the reserved prescribed_heat power source.
 *
 * @tparam Pack Tpetra type pack.
 * @param options Prescribed heat source profile and normalization options.
 */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::configure_prescribed_heat_source(const PrescribedHeatSourceOptions& options)
{
    detail::validate_prescribed_heat_options(options);
    if (options.profile == PrescribedHeatProfile::Disabled)
    {
        remove_prescribed_heat_source();
        return;
    }

    auto& source = d_prescribed_heat_source ? *d_prescribed_heat_source : add_prescribed_heat_source();
    source.configure(options);
}

/**
 * @brief Remove the reserved prescribed_heat power source.
 *
 * @tparam Pack Tpetra type pack.
 * @return true if a source was removed.
 */
template<TpetraTypePack Pack> bool MultiphysicsSolverCoupler<Pack>::remove_prescribed_heat_source() noexcept
{
    if (!d_prescribed_heat_source)
    {
        return false;
    }
    d_prescribed_heat_source.reset();
    return true;
}

/**
 * @brief Find the mutable prescribed_heat power source.
 *
 * @tparam Pack Tpetra type pack.
 * @return Configured source, or nullptr when absent.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::find_prescribed_heat_source() noexcept -> prescribed_heat_source_type*
{
    return d_prescribed_heat_source.get();
}

/**
 * @brief Find the immutable prescribed_heat power source.
 *
 * @tparam Pack Tpetra type pack.
 * @return Configured source, or nullptr when absent.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::find_prescribed_heat_source() const noexcept -> const prescribed_heat_source_type*
{
    return d_prescribed_heat_source.get();
}

/**
 * @brief Remove a named volumetric temperature source.
 *
 * @tparam Pack Tpetra type pack.
 * @param name Registered source name.
 * @return true if a source was removed.
 */
template<TpetraTypePack Pack> bool MultiphysicsSolverCoupler<Pack>::remove_temperature_source(const std::string& name)
{
    return d_solver->stored_temperature_sources().remove(name);
}

/**
 * @brief Find a mutable named temperature source.
 *
 * @tparam Pack Tpetra type pack.
 * @param name Registered source name.
 * @return Source pointer, or nullptr when absent.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::find_temperature_source(const std::string& name) noexcept
    -> volumetric_source_type*
{
    return d_solver->stored_temperature_sources().find(name);
}

/**
 * @brief Find an immutable named temperature source.
 *
 * @tparam Pack Tpetra type pack.
 * @param name Registered source name.
 * @return Source pointer, or nullptr when absent.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::find_temperature_source(const std::string& name) const noexcept
    -> const volumetric_source_type*
{
    return d_solver->stored_temperature_sources().find(name);
}

/**
 * @brief Configure the optional reacting-gas model from explicit options.
 *
 * @tparam Pack Tpetra type pack.
 * @param options ReactingGas mode, kinetics, and void-fraction bounds.
 * @return Configured reacting-gas model.
 * @throws std::invalid_argument if options or coupled-model combinations are invalid.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::configure_reacting_gas(const ReactingGasOptions& supplied_options)
    -> reacting_gas_model_type&
{
    validate_collective_model_state();
    std::optional<ReactingGasOptions> staged_options;
    collective_detail::collective_local_validation(
        *d_solver->d_mesh, "Reacting options copy", [&] { staged_options.emplace(supplied_options); });
    // Even default population-vector construction belongs inside the local
    // allocation fence. The private preflight receives only the staged move.
    auto options = reacting_gas_model_type::require_options(d_solver->d_mesh, std::move(*staged_options));
    const bool replace_mirror = options.mode != ReactingGasMode::Disabled &&
                                (!d_scalar_void_fraction_model ||
                                    (!d_scalar_void_fraction_explicitly_configured && d_solver->d_step_index == 0));
    collective_detail::require_uniform_value(
        *d_solver->d_mesh, static_cast<int>(replace_mirror), "Reacting scalar mirror setup branch");
    collective_detail::collective_local_validation(*d_solver->d_mesh, "Reacting coupled support preflight",
        [&]
        {
            if (options.source_schedule == ReactingSourceSchedule::PrescribedCarrierAfterTemperature &&
                ((d_boiling_source_model && d_boiling_source_model->enabled()) || d_free_surface_model ||
                    d_thermal_participant || options.bouss_reference || options.bouss_sources))
                throw std::invalid_argument(
                    "Post-temperature reference setup cannot own boiling, surface geometry or thermal participation.");
            if (d_bouss_wall_trial)
                throw std::logic_error("Cannot replace a reacting model during certified wall admission.");
            if (d_free_surface_model && d_free_surface_model->initialized())
                throw std::logic_error("Remove the initialized free-surface model before reconfiguring reacting gas.");
            if (options.reaction_mechanism && options.mode != ReactingGasMode::Disabled &&
                options.reaction_mechanism->energy_convention() != Reacting::EnergyConvention::SensibleEnergy)
                throw std::invalid_argument("Boussinesq temperature storage requires sensible-energy chemistry.");
            if (d_free_surface_model && options.mode == ReactingGasMode::Species &&
                options.pressure_mode != ReactingPressureMode::Constant &&
                options.pressure_mode != ReactingPressureMode::Reconstructed)
                throw std::invalid_argument("Planar surface closure requires constant or reconstructed gas pressure.");
            if (options.mode == ReactingGasMode::Species && d_boiling_source_model && d_boiling_source_model->enabled())
                throw std::invalid_argument("Independent boiling cannot also own coupled gas/vapor inventory.");
            if (options.bouss_reference &&
                (d_free_surface_model || d_thermal_participant || d_active_ale ||
                    d_solver->stored_material_properties().has_updater() ||
                    options.bouss_reference->heatCapacity != d_solver->d_model_options.specific_heat_capacity ||
                    options.bouss_reference->thermalDensity != d_solver->d_model_options.reference_density))
                throw std::invalid_argument("Finite Bouss sources require fixed reference-density/cp temperature "
                                            "storage without surface/ALE/native thermal participation.");
            if (options.mode == ReactingGasMode::Species && !replace_mirror)
            {
                const auto& mirror = d_scalar_void_fraction_model->options();
                if (mirror.alpha_min != options.alpha_min || mirror.alpha_max != options.alpha_max)
                    throw std::invalid_argument(
                        "Reacting inventories and retained scalar mirror need identical bounds.");
                if (std::isfinite(mirror.alpha_collapse_time))
                    throw std::invalid_argument("Scalar collapse has no conservative bubble inventory owner.");
            }
        });
    if (options.bouss_reference)
    {
        if (!d_bouss_temperature_density)
            d_bouss_temperature_density =
                std::make_unique<field_type>(d_solver->d_mesh, "boussReferenceThermalDensity");
        d_bouss_temperature_density->put_scalar(options.bouss_reference->thermalDensity);
    }
    else
        d_bouss_temperature_density.reset();
    d_solver->d_physical_model_enabled = true;
    if (replace_mirror)
    {
        ScalarVoidFractionOptions mirror;
        mirror.alpha_min = options.alpha_min;
        mirror.alpha_max = options.alpha_max;
        mirror.initial_alpha = options.alpha_min;
        if (!d_scalar_void_fraction_model)
            d_scalar_void_fraction_model = std::make_unique<scalar_void_fraction_model_type>(d_solver->d_mesh, mirror);
        else
            d_scalar_void_fraction_model->configure(mirror);
    }
    else
        ensure_scalar_void_fraction_model();
    if (!d_reacting_gas_model)
    {
        auto model = std::make_unique<reacting_gas_model_type>(d_solver->d_mesh, options);
        d_reacting_gas_transport_driver.emplace(*model);
        d_reacting_gas_model = std::move(model);
    }
    else
        d_reacting_gas_model->configure(options);
    if (options.mode == ReactingGasMode::Species && d_solver->d_primary_fields_initialized)
        initialize_reacting_gas_state();
    return *d_reacting_gas_model;
}

template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::configure_bouss_sources(
    std::shared_ptr<const Reacting::BoussCoordinatedSources> sources)
{
    collective_detail::collective_local_validation(*d_solver->d_mesh, "Bouss source replacement",
        [&]
        {
            if (d_bouss_wall_trial || !d_reacting_gas_model || !d_reacting_gas_model->options().bouss_reference ||
                !sources || d_free_surface_model || d_thermal_participant || d_active_ale ||
                d_reacting_gas_model->d_source_configuration_generation == std::numeric_limits<std::uint64_t>::max())
                throw std::invalid_argument("Bouss source replacement needs an existing fixed-grid canonical "
                                            "reference binding and immutable supplied laws.");
            auto options = d_reacting_gas_model->options();
            options.bouss_sources = sources;
            validate_reacting_gas_options(options);
        });
    const auto& reference = *d_reacting_gas_model->options().bouss_reference;
    collective_detail::require_uniform_value(*d_solver->d_mesh,
        static_cast<unsigned long long>(Reacting::bouss_configuration_signature(reference, *sources)),
        "Bouss replacement source metadata");
    d_reacting_gas_model->d_options.bouss_sources = std::move(sources);
    ++d_reacting_gas_model->d_source_configuration_generation;
}

/**
 * @brief Configure the optional reacting-gas model from database keys.
 *
 * @tparam Pack Tpetra type pack.
 * @param database Database containing reacting_gas options.
 * @return Configured reacting-gas model.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::configure_reacting_gas(const Database& database) -> reacting_gas_model_type&
{
    ReactingGasOptions options;
    collective_detail::collective_local_validation(*d_solver->d_mesh, "Reacting gas database options", [&]
        { options = reacting_gas_options_from_database(database); });
    return configure_reacting_gas(options);
}

/**
 * @brief Remove the optional reacting-gas model.
 *
 * @tparam Pack Tpetra type pack.
 * @return true if a model was removed.
 */
template<TpetraTypePack Pack> bool MultiphysicsSolverCoupler<Pack>::remove_reacting_gas_model()
{
    if (!d_reacting_gas_model)
        return false;
    if (d_free_surface_model)
    {
        remove_free_surface_model();
    }
    d_reacting_gas_transport_driver.reset();
    d_reacting_gas_model.reset();
    return true;
}

/**
 * @brief Find the mutable reacting-gas model.
 *
 * @tparam Pack Tpetra type pack.
 * @return Configured model, or nullptr when absent.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::find_reacting_gas_model() noexcept -> reacting_gas_model_type*
{
    return d_reacting_gas_model.get();
}

/**
 * @brief Find the immutable reacting-gas model.
 *
 * @tparam Pack Tpetra type pack.
 * @return Configured model, or nullptr when absent.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::find_reacting_gas_model() const noexcept -> const reacting_gas_model_type*
{
    return d_reacting_gas_model.get();
}

template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::find_reacting_gas_transport_driver() noexcept
    -> reacting_gas_transport_driver_type*
{
    return d_reacting_gas_transport_driver ? &*d_reacting_gas_transport_driver : nullptr;
}

template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::find_reacting_gas_transport_driver() const noexcept
    -> const reacting_gas_transport_driver_type*
{
    return d_reacting_gas_transport_driver ? &*d_reacting_gas_transport_driver : nullptr;
}

/**
 * @brief Configure the optional boiling source from explicit options.
 *
 * @tparam Pack Tpetra type pack.
 * @param options Bulk and wall boiling configuration.
 * @return Configured boiling source model.
 * @throws std::invalid_argument if options conflict with active reacting_gas.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::configure_boiling_source(const BoilingSourceOptions& options)
    -> boiling_source_model_type&
{
    if (d_free_surface_model && d_free_surface_model->initialized())
    {
        throw std::logic_error("Remove the initialized free-surface model before reconfiguring "
                               "boiling, then configure free surface last.");
    }
    validate_boiling_source_options(options);
    if (d_free_surface_model && d_free_surface_options.headspace.mode == HeadspaceMode::Closed &&
        (options.enable_bulk_boiling || options.enable_wall_boiling))
    {
        throw std::invalid_argument(
            "Closed free-surface coupling cannot use the fixed-temperature boiling model; pressure-dependent "
            "saturation from absolute headspace pressure is not implemented.");
    }
    if ((options.enable_bulk_boiling || options.enable_wall_boiling) && d_reacting_gas_model &&
        d_reacting_gas_model->supplies_void_fraction())
    {
        throw std::invalid_argument("Independent boiling cannot be combined with schema-owned "
                                    "reacting_gas until vapor mass is coupled to bubble inventories.");
    }
    d_solver->d_physical_model_enabled = true;
    ensure_scalar_void_fraction_model();
    if (!d_boiling_source_model)
    {
        d_boiling_source_model = std::make_unique<boiling_source_model_type>(d_solver->d_mesh, options);
    }
    else
    {
        d_boiling_source_model->configure(options);
    }
    return *d_boiling_source_model;
}

/**
 * @brief Configure the optional boiling source from database keys.
 *
 * @tparam Pack Tpetra type pack.
 * @param database Database containing boiling options.
 * @return Configured boiling source model.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::configure_boiling_source(const Database& database) -> boiling_source_model_type&
{
    return configure_boiling_source(boiling_source_options_from_database(database));
}

/**
 * @brief Remove the optional boiling source model.
 *
 * @tparam Pack Tpetra type pack.
 * @return true if a model was removed.
 */
template<TpetraTypePack Pack> bool MultiphysicsSolverCoupler<Pack>::remove_boiling_source_model()
{
    if (!d_boiling_source_model)
        return false;
    if (d_free_surface_model)
    {
        remove_free_surface_model();
    }
    d_boiling_source_model.reset();
    return true;
}

/**
 * @brief Find the mutable boiling source model.
 *
 * @tparam Pack Tpetra type pack.
 * @return Configured model, or nullptr when absent.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::find_boiling_source_model() noexcept -> boiling_source_model_type*
{
    return d_boiling_source_model.get();
}

/**
 * @brief Find the immutable boiling source model.
 *
 * @tparam Pack Tpetra type pack.
 * @return Configured model, or nullptr when absent.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::find_boiling_source_model() const noexcept -> const boiling_source_model_type*
{
    return d_boiling_source_model.get();
}

/**
 * @brief Configure the authoritative scalar void-fraction model.
 *
 * @tparam Pack Tpetra type pack.
 * @param options Void bounds, initial value, and collapse options.
 * @return Configured scalar void-fraction model.
 * @throws std::invalid_argument if options conflict with Schema-owned reacting gas.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::configure_scalar_void_fraction(const ScalarVoidFractionOptions& options)
    -> scalar_void_fraction_model_type&
{
    if (d_free_surface_model && d_free_surface_model->initialized())
    {
        throw std::logic_error("Remove the initialized free-surface model before reconfiguring "
                               "scalar void, then configure free surface last.");
    }
    validate_scalar_void_fraction_options(options);
    if (d_free_surface_model && options.initial_alpha != scalar_type{} &&
        !(d_reacting_gas_model && d_reacting_gas_model->supplies_void_fraction()))
    {
        throw std::invalid_argument("The planar free-surface budget rejects nonzero scalar void "
                                    "without a conservative gas-inventory owner.");
    }
    if (d_reacting_gas_model && d_reacting_gas_model->supplies_void_fraction() &&
        (options.alpha_min != d_reacting_gas_model->options().alpha_min ||
            options.alpha_max != d_reacting_gas_model->options().alpha_max))
    {
        throw std::invalid_argument("A Schema-owned reacting gas mirror requires its scalar void bounds.");
    }
    if (d_reacting_gas_model && d_reacting_gas_model->supplies_void_fraction() &&
        std::isfinite(options.alpha_collapse_time))
    {
        throw std::invalid_argument("Schema-owned reacting gas cannot use scalar void collapse until "
                                    "bubble inventory removal is coupled conservatively.");
    }
    d_solver->d_physical_model_enabled = true;
    if (!d_scalar_void_fraction_model)
    {
        d_scalar_void_fraction_model = std::make_unique<scalar_void_fraction_model_type>(d_solver->d_mesh, options);
    }
    else
    {
        d_scalar_void_fraction_model->configure(options);
    }
    d_scalar_void_fraction_explicitly_configured = true;
    if (d_reacting_gas_model && d_reacting_gas_model->supplies_void_fraction() &&
        d_reacting_gas_model->initial_state_initialized())
    {
        d_scalar_void_fraction_model->initialize_from(d_reacting_gas_model->alpha_g());
    }
    return *d_scalar_void_fraction_model;
}

/**
 * @brief Configure the scalar void-fraction model from database keys.
 *
 * @tparam Pack Tpetra type pack.
 * @param database Database containing void-fraction options.
 * @return Configured scalar void-fraction model.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::configure_scalar_void_fraction(const Database& database)
    -> scalar_void_fraction_model_type&
{
    return configure_scalar_void_fraction(scalar_void_fraction_options_from_database(database));
}

/**
 * @brief Find the mutable scalar void-fraction model.
 *
 * @tparam Pack Tpetra type pack.
 * @return Configured model, or nullptr when absent.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::find_scalar_void_fraction_model() noexcept -> scalar_void_fraction_model_type*
{
    return d_scalar_void_fraction_model.get();
}

/**
 * @brief Find the immutable scalar void-fraction model.
 *
 * @tparam Pack Tpetra type pack.
 * @return Configured model, or nullptr when absent.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::find_scalar_void_fraction_model() const noexcept
    -> const scalar_void_fraction_model_type*
{
    return d_scalar_void_fraction_model.get();
}

/**
 * @brief Configure material-property feedback from explicit options.
 *
 * @tparam Pack Tpetra type pack.
 * @param options Density and viscosity feedback configuration.
 * @return Configured feedback model.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::configure_material_feedback(const MaterialFeedbackOptions& options)
    -> material_feedback_model_type&
{
    if (d_free_surface_model && d_free_surface_model->initialized())
    {
        throw std::logic_error("Remove the initialized free-surface model before reconfiguring "
                               "material feedback, then configure free surface last.");
    }
    validate_material_feedback_options(options);
    d_solver->d_physical_model_enabled = true;
    if (!d_material_feedback_model)
    {
        d_material_feedback_model = std::make_unique<material_feedback_model_type>(d_solver->d_mesh, options);
    }
    else
    {
        d_material_feedback_model->configure(options);
    }
    d_solver->d_model_options.density_feedback_enabled = d_material_feedback_model->density_feedback_enabled();
    return *d_material_feedback_model;
}

/**
 * @brief Configure material-property feedback from database keys.
 *
 * @tparam Pack Tpetra type pack.
 * @param database Database containing feedback options.
 * @return Configured feedback model.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::configure_material_feedback(const Database& database)
    -> material_feedback_model_type&
{
    return configure_material_feedback(material_feedback_options_from_database(
        database, d_solver->d_model_options, d_solver->d_problem.time_options()));
}

/**
 * @brief Remove the optional material-feedback model.
 *
 * @tparam Pack Tpetra type pack.
 * @return true if a model was removed.
 */
template<TpetraTypePack Pack> bool MultiphysicsSolverCoupler<Pack>::remove_material_feedback_model()
{
    if (!d_material_feedback_model)
        return false;
    if (d_free_surface_model)
    {
        remove_free_surface_model();
    }
    d_material_feedback_model.reset();
    d_solver->d_model_options.density_feedback_enabled = false;
    return true;
}

/**
 * @brief Find the mutable material-feedback model.
 *
 * @tparam Pack Tpetra type pack.
 * @return Configured model, or nullptr when absent.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::find_material_feedback_model() noexcept -> material_feedback_model_type*
{
    return d_material_feedback_model.get();
}

/**
 * @brief Find the immutable material-feedback model.
 *
 * @tparam Pack Tpetra type pack.
 * @return Configured model, or nullptr when absent.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::find_material_feedback_model() const noexcept
    -> const material_feedback_model_type*
{
    return d_material_feedback_model.get();
}

/**
 * @brief Refresh material properties, feedback, and registered heat sources.
 *
 * @tparam Pack Tpetra type pack.
 */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::refresh_physical_models()
{
    const auto phase_timing = d_solver->d_solver_timings.scope(SolverPhase::PhysicalModels);
    update_context_type context{d_solver->d_time, d_solver->d_step_index, *d_solver->d_mesh, d_solver->temperature(),
        d_solver->pressure(), d_solver->velocity()};
    d_solver->stored_material_properties().update(context);
    if (d_free_surface_model && !d_free_surface_model->initialized() && d_material_feedback_model)
    {
        // Lazy free-surface initialization needs the same accepted material
        // state as explicit primary-field initialization before reacting
        // bubble radii and liquid reference mass are reconstructed.
        refresh_material_feedback(d_solver->d_time);
    }
    // Explicit primary-field initialization owns typed finite inventories. A
    // first-step material refresh must not reset them or invalidate the snapshot
    // already captured for rollback. The no-gas refresh behavior is retained.
    initialize_reacting_gas_state(d_solver->d_step_index == 0 &&
        !(d_free_surface_model && d_free_surface_model->initialized()) &&
        !(d_reacting_gas_model && d_reacting_gas_model->species_enabled()));
    refresh_material_feedback(d_solver->d_time);
    d_solver->stored_temperature_sources().update(context);
}

/**
 * @brief Initialize Schema-owned reacting gas inventories and dependent liquid fractions.
 *
 * @tparam Pack Tpetra type pack.
 * @param force Whether to reinitialize an already initialized model.
 */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::initialize_reacting_gas_state(bool force)
{
    if (!d_reacting_gas_model || !d_reacting_gas_model->supplies_void_fraction() ||
        (!force && d_reacting_gas_model->initial_state_initialized()))
    {
        return;
    }

    d_reacting_gas_model->initialize_state(d_solver->d_time, d_solver->temperature(), d_solver->pressure(),
        d_solver->velocity(), d_solver->stored_material_properties(), force);
    if (d_scalar_void_fraction_model)
    {
        d_scalar_void_fraction_model->initialize_from(d_reacting_gas_model->alpha_g());
    }
}

/**
 * @brief Apply material feedback for the supplied physical time.
 *
 * @tparam Pack Tpetra type pack.
 * @param time Physical time passed to feedback callbacks.
 */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::refresh_material_feedback(scalar_type time)
{
    if (!d_material_feedback_model)
    {
        return;
    }
    update_context_type context{time, d_solver->d_step_index, *d_solver->d_mesh, d_solver->temperature(),
        d_solver->pressure(), d_solver->velocity()};
    d_material_feedback_model->apply(context, active_alpha_g_field(), d_solver->stored_material_properties());
}

/**
 * @brief Create the default scalar void-fraction model when absent.
 *
 * @tparam Pack Tpetra type pack.
 */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::ensure_scalar_void_fraction_model()
{
    if (!d_scalar_void_fraction_model)
    {
        d_scalar_void_fraction_model =
            std::make_unique<scalar_void_fraction_model_type>(d_solver->d_mesh, ScalarVoidFractionOptions{});
    }
}

/**
 * @brief Select the authoritative gas void-fraction field.
 *
 * @tparam Pack Tpetra type pack.
 * @return Active gas fraction field, or nullptr when no model supplies one.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::active_alpha_g_field() const noexcept -> const field_type*
{
    if (d_scalar_void_fraction_model)
    {
        return &d_scalar_void_fraction_model->alpha_g();
    }
    if (d_reacting_gas_model)
    {
        return &d_reacting_gas_model->alpha_g();
    }
    return nullptr;
}

/**
 * @brief Select the authoritative liquid fraction field.
 *
 * @tparam Pack Tpetra type pack.
 * @return Active liquid fraction field, or nullptr when no model supplies one.
 */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::active_alpha_l_field() const noexcept -> const field_type*
{
    if (d_scalar_void_fraction_model)
    {
        return &d_scalar_void_fraction_model->alpha_l();
    }
    if (d_reacting_gas_model)
    {
        return &d_reacting_gas_model->alpha_l();
    }
    return nullptr;
}

} // namespace SimpleFluid
