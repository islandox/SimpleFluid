/**
 * @file PlanarGeometry.tcc
 * @brief Planar motion, mesh-relative fluxes, storage and pressure constraints.
 */

#include "solvers/MultiphysicsSolverCoupler.hh"

#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <cmath>
#include <limits>

namespace SimpleFluid
{

/** @brief Lazily create the sole motion controller after accepted state exists. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::initialize_planar_ale_if_needed()
{
    if (!d_free_surface_model || d_free_surface_options.mode != FreeSurfaceMode::PlanarALE || d_ale_motion)
    {
        return;
    }
    if (!d_free_surface_model->initialized() || !d_liquid_mass_inventory || !d_liquid_mass_inventory->initialized())
    {
        return;
    }
    validate_planar_ale_support(d_free_surface_options);

    PlanarALEMeshMotionOptions motion_options;
    motion_options.axis = d_free_surface_options.gravity_axis;
    motion_options.deformation_start_elevation = d_free_surface_options.ale.deformation_start_elevation;
    motion_options.maximum_level_change = d_free_surface_options.ale.maximum_level_change;
    motion_options.quality_limits = d_free_surface_options.ale.quality_limits;
    motion_options.gcl_absolute_tolerance = d_free_surface_options.ale.gcl_absolute_tolerance;
    motion_options.gcl_relative_tolerance = d_free_surface_options.ale.gcl_relative_tolerance;

    auto motion = std::make_unique<ale_motion_type>(d_solver->mutable_mesh_handle(), std::move(motion_options));
    auto boundary = std::make_unique<ale_boundary_type>(d_solver->d_mesh, d_free_surface_options.ale.top_boundary,
        d_free_surface_options.gravity_axis, d_free_surface_model->volumeMap(),
        d_free_surface_options.coupling.volume_absolute_tolerance,
        d_free_surface_options.coupling.volume_relative_tolerance);
    const auto surface = d_free_surface_model->diagnostics();
    const auto level_scale =
        std::max({scalar_type{1}, std::abs(surface.pool_level), std::abs(boundary->diagnostics().surface_elevation)});
    const auto volume_scale =
        std::max({scalar_type{1}, std::abs(surface.pool_volume), std::abs(boundary->diagnostics().global_mesh_volume)});
    const auto volume_tolerance =
        static_cast<scalar_type>(d_free_surface_options.coupling.volume_absolute_tolerance) +
        static_cast<scalar_type>(d_free_surface_options.coupling.volume_relative_tolerance) * volume_scale;
    const auto level_tolerance =
        d_free_surface_options.ale.level_tolerance_from_volume
            ? volume_tolerance / boundary->diagnostics().global_area
            : static_cast<scalar_type>(d_free_surface_options.ale.level_absolute_tolerance) +
                  static_cast<scalar_type>(d_free_surface_options.ale.level_relative_tolerance) * level_scale;
    if (std::abs(surface.pool_level - boundary->diagnostics().surface_elevation) > level_tolerance)
    {
        throw std::invalid_argument("planarALE initial pool level must coincide with the selected mesh-top elevation.");
    }
    if (std::abs(surface.pool_volume - boundary->diagnostics().global_mesh_volume) > volume_tolerance)
    {
        throw std::invalid_argument(
            "planarALE initial liquid-plus-bubble pool volume must equal the moving fluid-mesh volume.");
    }

    d_ale_boundary = std::move(boundary);
    d_ale_motion = std::move(motion);
    d_volume_continuity_model = std::make_unique<volume_continuity_model_type>(d_solver->d_mesh,
        d_free_surface_options.coupling.volume_absolute_tolerance,
        d_free_surface_options.coupling.volume_relative_tolerance);
    d_mesh_relative_face_flux = std::make_unique<face_flux_field_type>(d_solver->d_mesh, "meshRelativeFaceFlux");
    // Before the first motion trial the accepted mesh is stationary, so its
    // relative transport flux is the already accepted absolute flux. Preserve
    // that state when ALE is configured after earlier fixed-grid work.
    for (const auto face_lid : d_mesh_relative_face_flux->owned_face_ids())
    {
        d_mesh_relative_face_flux->set_owned_value(face_lid, d_solver->projected_face_fluxes().value(face_lid));
    }
    d_mesh_relative_face_flux->sync_ghosts();
    d_bubble_slip_volume_flux = std::make_unique<face_flux_field_type>(d_solver->d_mesh, "bubbleSlipVolumeFlux");
    d_mesh_volume_rate = std::make_unique<field_type>(d_solver->d_mesh, "meshVolumeRate");
    d_continuity_residual = std::make_unique<field_type>(d_solver->d_mesh, "continuityResidual");
    d_ale_old_density = std::make_unique<field_type>(d_solver->d_mesh, "aleAcceptedOldDensity");
    d_ale_old_heat_capacity = std::make_unique<field_type>(d_solver->d_mesh, "aleAcceptedOldHeatCapacity");
    d_planar_ale_diagnostics.initialized = true;
    d_planar_ale_diagnostics.old_geometry_epoch = d_solver->d_mesh->geometry_epoch();
    d_planar_ale_diagnostics.new_geometry_epoch = d_solver->d_mesh->geometry_epoch();
    d_planar_ale_diagnostics.old_mesh_volume = d_ale_boundary->diagnostics().global_mesh_volume;
    d_planar_ale_diagnostics.new_mesh_volume = d_ale_boundary->diagnostics().global_mesh_volume;
}

/** @brief Enforce top kinematics and derive a distinct carrier-relative flux. */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::form_mesh_relative_flux(face_flux_field_type& absolute_flux)
{
    if (!d_active_ale || !d_ale_boundary || !d_mesh_relative_face_flux)
    {
        throw std::logic_error("planarALE relative flux requires one active geometry trial.");
    }
    // Pressure and coupled solvers also own this exact override. Reapplying it
    // here makes the transport boundary invariant explicit at every consumer.
    d_ale_boundary->enforce_kinematic_flux(*d_active_ale, absolute_flux);
    FVM::mesh_relative_face_fluxes(absolute_flux, *d_active_ale, *d_mesh_relative_face_flux);
}

/** @brief Build extensive liquid-plus-raw-bubble material volume per local cell. */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::material_volumes(const field_type& liquid_mass_density,
    const field_type& pure_liquid_density_field, std::span<const real_t> cell_volumes) const -> std::vector<scalar_type>
{
    if (cell_volumes.size() != d_solver->d_mesh->num_local_cells())
    {
        throw std::invalid_argument("planarALE material-volume assembly requires mesh-local cell-volume order.");
    }
    std::vector<scalar_type> result(cell_volumes.size());
    const field_type* raw_bubble = d_reacting_gas_model && d_reacting_gas_model->enabled()
                                       ? &d_reacting_gas_model->raw_bubble_volume_fraction()
                                       : nullptr;
    int local_invalid = 0;
    {
        // Owned storage is authoritative; overlap supplies only ghost cells.
        const auto density_owned = pure_liquid_density_field.owned_read_view();
        const auto density_local = pure_liquid_density_field.local_read_view();
        const auto mass_owned = liquid_mass_density.owned_read_view();
        const auto mass_local = liquid_mass_density.local_read_view();
        const auto bubble_owned = raw_bubble ? raw_bubble->owned_read_view() : decltype(mass_owned){};
        const auto bubble_local = raw_bubble ? raw_bubble->local_read_view() : decltype(mass_local){};
        for (size_t local = 0; local < result.size(); ++local)
        {
            const bool owned = local < d_solver->d_mesh->num_owned_cells();
            const auto density = owned ? density_owned(local, 0) : density_local(local, 0);
            const auto mass_density = owned ? mass_owned(local, 0) : mass_local(local, 0);
            const auto volume = static_cast<scalar_type>(cell_volumes[local]);
            const auto bubble_fraction =
                raw_bubble ? (owned ? bubble_owned(local, 0) : bubble_local(local, 0)) : scalar_type{};
            result[local] = volume * (mass_density / density + bubble_fraction);
            local_invalid = local_invalid || !std::isfinite(density) || density <= scalar_type{} ||
                            !std::isfinite(mass_density) || mass_density < scalar_type{} ||
                            !std::isfinite(bubble_fraction) || bubble_fraction < scalar_type{} ||
                            !std::isfinite(result[local]) || result[local] < scalar_type{};
        }
    }
    int any_invalid = 0;
    Teuchos::reduceAll(
        *d_solver->d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_invalid, &any_invalid);
    if (any_invalid != 0)
    {
        throw std::runtime_error("planarALE material-volume state is non-finite or physically invalid.");
    }
    return result;
}

/** @brief Volume-weighted mean of the dynamic/gauge pressure field. */
template<TpetraTypePack Pack> auto MultiphysicsSolverCoupler<Pack>::volume_weighted_mean_pressure() const -> scalar_type
{
    scalar_type local_pressure_volume{};
    scalar_type local_volume{};
    {
        const auto values = d_solver->pressure().owned_read_view();
        for (size_t owned = 0; owned < d_solver->d_mesh->num_owned_cells(); ++owned)
        {
            const auto cell = static_cast<local_ordinal_type>(owned);
            const auto volume = static_cast<scalar_type>(d_solver->d_mesh->cell_volume(cell));
            local_pressure_volume += values(owned, 0) * volume;
            local_volume += volume;
        }
    }
    std::array<scalar_type, 2> local{local_pressure_volume, local_volume};
    std::array<scalar_type, 2> global{};
    Teuchos::reduceAll(*d_solver->d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM,
        static_cast<int>(local.size()), local.data(), global.data());
    return global[1] > scalar_type{} ? global[0] / global[1] : scalar_type{};
}

/** @brief Integrate carrier-density*cp*T on supplied owned-cell geometry. */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::total_sensible_energy(const field_type& density, const field_type& heat_capacity,
    std::span<const real_t> cell_volumes) const -> scalar_type
{
    if (cell_volumes.size() != d_solver->d_mesh->num_local_cells())
    {
        throw std::invalid_argument("planarALE energy accounting requires mesh-local cell-volume order.");
    }
    scalar_type local_energy{};
    {
        const auto density_values = density.owned_read_view();
        const auto heat_capacity_values = heat_capacity.owned_read_view();
        const auto temperature_values = d_solver->temperature().owned_read_view();
        for (size_t owned = 0; owned < d_solver->d_mesh->num_owned_cells(); ++owned)
        {
            local_energy += static_cast<scalar_type>(cell_volumes[owned]) * density_values(owned, 0) *
                            heat_capacity_values(owned, 0) * temperature_values(owned, 0);
        }
    }
    scalar_type global_energy{};
    Teuchos::reduceAll(
        *d_solver->d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_energy, &global_energy);
    return global_energy;
}

/** @brief Prescribe the exact swept-volume rate on the dynamic-pressure top. */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::configure_ale_pressure_boundary(std::uint64_t generation)
{
    if (!d_active_ale || !d_ale_boundary)
    {
        throw std::logic_error("planarALE pressure boundary requires an active motion trial.");
    }
    d_solver->native_pressure_projection().set_fixed_boundary_flux_provider(
        {d_ale_boundary->name()},
        [this](int, size_t, local_ordinal_type face_lid)
        {
            if (!d_active_ale || !d_ale_boundary || !d_ale_boundary->contains(face_lid))
            {
                throw std::logic_error("planarALE fixed-flux provider was used outside its active moving patch.");
            }
            return static_cast<scalar_type>(d_active_ale->face_mesh_fluxes()[static_cast<size_t>(face_lid)]);
        },
        generation);
    d_solver->boussinesq_coupled_pressure_velocity_solver().set_fixed_boundary_flux_provider(
        {d_ale_boundary->name()},
        [this](int, size_t, local_ordinal_type face_lid)
        {
            if (!d_active_ale || !d_ale_boundary || !d_ale_boundary->contains(face_lid))
            {
                throw std::logic_error("planarALE coupled fixed-flux provider was used outside its active patch.");
            }
            return static_cast<scalar_type>(d_active_ale->face_mesh_fluxes()[static_cast<size_t>(face_lid)]);
        },
        generation);
}

/** @brief Restore ordinary physical-pressure boundary behavior. */
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::clear_ale_pressure_boundary() noexcept
{

    try
    {
        d_solver->native_pressure_projection().clear_fixed_boundary_flux_provider();
        d_solver->boussinesq_coupled_pressure_velocity_solver().clear_fixed_boundary_flux_provider();
    }
    catch (...)
    {
    }
}

} // namespace SimpleFluid
