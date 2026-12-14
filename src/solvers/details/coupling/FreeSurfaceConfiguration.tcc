/**
 * @file FreeSurfaceConfiguration.tcc
 * @brief Headspace agreement, motion preflight and free-surface ownership.
 */

#include "equations/CollectiveValidation.hh"
#include "solvers/MultiphysicsSolverCoupler.hh"
#include "solvers/details/coupling/Configuration.hh"

#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <utility>

namespace SimpleFluid
{

template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::validate_surface_agreement(
    const FreeSurfaceOptions& options, const HeadspaceModel* supplied_headspace) const
{
    const auto& mesh = *d_solver->d_mesh;
    collective_detail::require_uniform_value(
        mesh, static_cast<int>(bool(supplied_headspace)), "Supplied headspace selection");
    std::string supplied_signature;
    collective_detail::collective_local_validation(mesh, "Supplied headspace metadata",
        [&]
        {
            const bool typed =
                d_reacting_gas_model && d_reacting_gas_model->enabled() && d_reacting_gas_model->species_enabled();
            if (supplied_headspace)
            {
                auto bound_options = options;
                bound_options.headspace = supplied_headspace->options();
                if (supplied_headspace->mode() != options.headspace.mode ||
                    coupling_detail::encode_free_surface_options(bound_options) !=
                        coupling_detail::encode_free_surface_options(options))
                    throw std::invalid_argument("Supplied headspace options do not match the configured surface.");
                const auto& metadata = supplied_headspace->metadata();
                if (supplied_headspace->state().volume != real_t{} || !supplied_headspace->headspaceMoles().empty() ||
                    !supplied_headspace->ventedMoles().empty())
                    throw std::invalid_argument("Inject a fresh uninitialized headspace closure.");
                supplied_signature = coupling_detail::encode_headspace_metadata(metadata);
                if (supplied_signature.size() > std::size_t(std::numeric_limits<int>::max()))
                    throw std::invalid_argument("Supplied headspace metadata exceeds MPI ordinal range.");
                if (typed && options.headspace.mode == HeadspaceMode::Closed)
                {
                    const auto& catalog = d_reacting_gas_model->options().reaction_mechanism->catalog();
                    if (options.headspace.infer_initial_moles ||
                        metadata.catalog_fingerprint != catalog.fingerprint() || metadata.provider_identity.empty() ||
                        metadata.provider_revision == 0 || !metadata.prescribed_temperature_only)
                        throw std::invalid_argument(
                            "Typed closed headspace requires an explicit catalog-bound prescribed-T EOS.");
                    for (const auto& [name, amount] : options.headspace.initial_moles)
                    {
                        const auto found =
                            std::ranges::find(catalog.species(), name, &Reacting::SpeciesDefinition::name);
                        if (found == catalog.species().end() || !std::isfinite(amount) || amount < 0 ||
                            (amount > 0 && !catalog.allows(found->id, Reacting::SpeciesPhase::Resolved) &&
                                !catalog.allows(found->id, Reacting::SpeciesPhase::Dispersed)))
                            throw std::invalid_argument(
                                "Initial headspace gas must name actual allowed catalog species.");
                    }
                }
            }
            else if (options.enabled && typed && options.headspace.mode == HeadspaceMode::Closed)
                throw std::invalid_argument(
                    "Typed closed coupling requires explicit supplied HeadspaceModel ownership.");
        });
    collective_detail::require_uniform_value(mesh, supplied_signature.size(), "Headspace signature size");
    std::string root_signature = supplied_signature;
    if (!root_signature.empty())
        Teuchos::broadcast(
            *mesh.owned_cell_map()->getComm(), 0, static_cast<int>(root_signature.size()), root_signature.data());
    collective_detail::collective_local_validation(mesh, "Collective headspace metadata",
        [&]
        {
            if (root_signature != supplied_signature)
                throw std::invalid_argument("Headspace provider metadata differs across ranks.");
        });
    const auto communicator = d_solver->d_mesh->owned_cell_map()->getComm();
    const auto rank = communicator->getRank();
    const auto local_encoding = coupling_detail::encode_free_surface_options(options);
    long long root_size = rank == 0 ? static_cast<long long>(local_encoding.size()) : 0LL;
    Teuchos::broadcast(*communicator, 0, 1, &root_size);
    if (root_size < 0 || root_size > std::numeric_limits<int>::max())
    {
        throw std::invalid_argument("Free-surface option encoding is too large for MPI broadcast.");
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
        throw std::invalid_argument("Free-surface options must match on every mesh rank.");
    }
}

template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::preflight_planar_ale_geometry(const FreeSurfaceOptions& options)
{
    PlanarALEMeshMotionOptions motion_options;
    motion_options.axis = options.gravity_axis;
    motion_options.deformation_start_elevation = options.ale.deformation_start_elevation;
    motion_options.maximum_level_change = options.ale.maximum_level_change;
    motion_options.quality_limits = options.ale.quality_limits;
    motion_options.gcl_absolute_tolerance = options.ale.gcl_absolute_tolerance;
    motion_options.gcl_relative_tolerance = options.ale.gcl_relative_tolerance;
    const auto volume_map = make_vessel_volume_map(options);
    if (d_ale_motion)
    {
        if (!d_ale_boundary || d_ale_boundary->axis() != options.gravity_axis ||
            d_ale_boundary->name() != options.ale.top_boundary)
        {
            throw std::invalid_argument(
                "Remove the active planarALE model before changing its motion axis or top boundary.");
        }
        ale_boundary_type geometry_preflight(d_solver->d_mesh, options.ale.top_boundary, options.gravity_axis,
            *volume_map, options.coupling.volume_absolute_tolerance, options.coupling.volume_relative_tolerance);
    }
    else
    {
        // Constructor/destructor acquire and release the motion lease
        // without changing geometry; the boundary check proves current
        // patch planarity, area, and vessel/mesh-volume consistency.
        ale_motion_type motion_preflight(d_solver->mutable_mesh_handle(), std::move(motion_options));
        ale_boundary_type geometry_preflight(d_solver->d_mesh, options.ale.top_boundary, options.gravity_axis,
            *volume_map, options.coupling.volume_absolute_tolerance, options.coupling.volume_relative_tolerance);
    }
}

/** @brief Configure optional fixed-grid or solver-integrated planar free-surface coupling. */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::configure_free_surface(const FreeSurfaceOptions& options)
    -> free_surface_model_type*
{
    return configure_free_surface(options, nullptr);
}

template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::configure_free_surface(
    const FreeSurfaceOptions& options, std::unique_ptr<HeadspaceModel> supplied_headspace) -> free_surface_model_type*
{
    validate_surface_agreement(options, supplied_headspace.get());
    validate_collective_model_state();
    if (d_free_surface_step_failed)
    {
        throw std::logic_error(
            "A prior step failed after upstream multiphysics state advanced; reconstruct the solver from an accepted "
            "state before configuring or advancing the free surface.");
    }
    validate_free_surface_configuration(options, supplied_headspace.get());
    if (options.enabled && options.mode == FreeSurfaceMode::PlanarALE)
        preflight_planar_ale_geometry(options);
    if (!options.enabled)
    {
        remove_free_surface_model();
        d_free_surface_options = options;
        return nullptr;
    }
    if (!d_solver->physical_transport_enabled())
    {
        throw std::invalid_argument(
            "The planar free-surface budget requires the dimensional physical-model Boussinesq constructor or an "
            "already configured physical model.");
    }

    auto model = [&]()
    {
        if (!supplied_headspace)
            return make_planar_free_surface_model(options);
        auto volume_map = make_vessel_volume_map(options);
        real_t underflow{}, overflow{};
        if (options.initial_clear_level)
        {
            const auto range = volume_map->evaluateVolumeBelow(*options.initial_clear_level);
            underflow = range.underflow;
            overflow = range.overflow;
        }
        return std::make_unique<free_surface_model_type>(std::move(volume_map), std::move(supplied_headspace),
            options.coupling, options.validity_warning_relative_level_change, underflow, overflow);
    }();
    if (d_reacting_gas_model && d_reacting_gas_model->enabled() && d_reacting_gas_model->species_enabled())
    {
        const auto mesh = d_solver->d_mesh;
        collective_detail::collective_local_validation(*mesh, "Surface collective guard installation",
            [&]
            {
                model->install_collective_guards([mesh](std::string_view label, const std::function<void()>& operation)
                    { collective_detail::collective_local_validation(*mesh, label, operation); },
                    [mesh](std::string_view label, const std::string& local)
                    {
                        collective_detail::collective_local_validation(*mesh,
                            [&] { return std::string(label) + " size"; },
                            [&]
                            {
                                if (local.size() > std::size_t(std::numeric_limits<int>::max()))
                                    throw std::invalid_argument("Replicated surface result exceeds MPI ordinal range.");
                            });
                        collective_detail::require_uniform_value(*mesh, static_cast<int>(local.size()), label);
                        std::string root;
                        collective_detail::collective_local_validation(
                            *mesh, [&] { return std::string(label) + " buffer"; }, [&] { root = local; });
                        if (!root.empty())
                            Teuchos::broadcast(
                                *mesh->owned_cell_map()->getComm(), 0, static_cast<int>(root.size()), root.data());
                        collective_detail::collective_local_validation(*mesh, label,
                            [&]
                            {
                                if (root != local)
                                    throw std::invalid_argument("Headspace/volume result differs across ranks.");
                            });
                    });
            });
    }
    auto inventory = std::make_unique<liquid_mass_inventory_type>(d_solver->d_mesh, options.liquid_mass);
    auto clear_level = std::make_unique<field_type>(d_solver->d_mesh, "clearLevel");
    auto pool_level = std::make_unique<field_type>(d_solver->d_mesh, "poolLevel");
    auto headspace_pressure = std::make_unique<field_type>(d_solver->d_mesh, "headspacePressure");
    auto pool_occupancy = std::make_unique<field_type>(d_solver->d_mesh, "poolOccupancy");

    remove_free_surface_model();
    d_free_surface_options = options;
    d_free_surface_model = std::move(model);
    d_liquid_mass_inventory = std::move(inventory);
    d_clear_level = std::move(clear_level);
    d_pool_level = std::move(pool_level);
    d_headspace_pressure = std::move(headspace_pressure);
    d_pool_occupancy = std::move(pool_occupancy);
    d_pool_occupancy_volume_error = {};

    try
    {
        initialize_free_surface_if_needed();
        initialize_planar_ale_if_needed();
    }
    catch (...)
    {
        remove_free_surface_model();
        throw;
    }
    return d_free_surface_model.get();
}

/** @brief Configure planar free-surface coupling from a Database. */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::configure_free_surface(const Database& database) -> free_surface_model_type*
{
    FreeSurfaceOptions options;
    int local_parse_failed = 0;
    std::string local_error;
    try
    {
        options = free_surface_options_from_database(database);
    }
    catch (const std::exception& error)
    {
        local_parse_failed = 1;
        local_error = error.what();
    }
    int any_parse_failed = 0;
    const auto communicator = d_solver->d_mesh->owned_cell_map()->getComm();
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_parse_failed, &any_parse_failed);
    if (any_parse_failed != 0)
    {
        if (communicator->getSize() == 1 && !local_error.empty())
        {
            throw std::invalid_argument(local_error);
        }
        throw std::invalid_argument("Free-surface database options must be valid on every rank.");
    }
    return configure_free_surface(options);
}

/** @brief Remove all optional free-surface state. */
template<TpetraTypePack Pack> bool MultiphysicsSolverCoupler<Pack>::remove_free_surface_model()
{
    const auto removed = static_cast<bool>(d_free_surface_model) || static_cast<bool>(d_liquid_mass_inventory);
    const bool removed_planar_ale = static_cast<bool>(d_ale_motion);
    if (removed && d_boiling_source_model)
    {
        const auto local_steam_mass = d_boiling_source_model->global_submerged_steam_mass();
        const int local_invalid_mass = !std::isfinite(local_steam_mass) || local_steam_mass < scalar_type{} ? 1 : 0;
        int any_invalid_mass = 0;
        const auto communicator = d_solver->d_mesh->owned_cell_map()->getComm();
        Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_invalid_mass, &any_invalid_mass);
        if (any_invalid_mass != 0)
        {
            throw std::logic_error(
                "Cannot remove the planar free-surface model while the boiling steam inventory is invalid.");
        }

        scalar_type minimum_steam_mass{};
        scalar_type maximum_steam_mass{};
        Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, 1, &local_steam_mass, &minimum_steam_mass);
        Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_steam_mass, &maximum_steam_mass);
        if (minimum_steam_mass != maximum_steam_mass)
        {
            throw std::logic_error(
                "Cannot remove the planar free-surface model because the boiling steam inventory does not match on "
                "every mesh rank.");
        }
        if (maximum_steam_mass > scalar_type{})
        {
            throw std::logic_error(
                "Cannot remove the planar free-surface model while boiling owns nonzero submerged steam; retain the "
                "free-surface owner or reconstruct the solver from a state with zero submerged steam.");
        }
    }
    if (removed_planar_ale)
    {
        d_solver->boussinesq_velocity_boundary_cache() =
            FVM::cache_velocity_boundary_conditions<Pack>(d_solver->d_mesh, d_solver->d_problem.boundary_conditions());
    }
    d_solver->clear_volume_continuity_target();
    clear_ale_pressure_boundary();
    d_ale_temperature_density = nullptr;
    d_active_ale.reset();
    d_ale_boundary.reset();
    d_volume_continuity_model.reset();
    d_mesh_relative_face_flux.reset();
    d_bubble_slip_volume_flux.reset();
    d_mesh_volume_rate.reset();
    d_continuity_residual.reset();
    d_ale_old_density.reset();
    d_ale_old_heat_capacity.reset();
    d_ale_motion.reset();
    d_free_surface_model.reset();
    d_liquid_mass_inventory.reset();
    d_clear_level.reset();
    d_pool_level.reset();
    d_headspace_pressure.reset();
    d_pool_occupancy.reset();
    d_free_surface_options = {};
    d_species_surface_accounting = {};
    d_pool_occupancy_volume_error = {};
    d_free_surface_history.clear();
    d_planar_ale_diagnostics = {};
    d_ale_target_generation = 0;
    return removed;
}

/** @brief Find mutable configured free-surface state. */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::find_free_surface_model() noexcept -> free_surface_model_type*
{
    return d_free_surface_model.get();
}

/** @brief Find immutable configured free-surface state. */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::find_free_surface_model() const noexcept -> const free_surface_model_type*
{
    return d_free_surface_model.get();
}

} // namespace SimpleFluid
