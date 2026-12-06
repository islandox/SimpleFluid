/**
 * @file TemperatureDiffusionEquation.tcc
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Out-of-line template method implementations for TemperatureDiffusionEquation.
 * @version 0.1
 * @date 2026-06-01
 *
 * @copyright Copyright (c) 2026
 *
 */
#include "utils/export_helper.hh"

#include "geometry/MeshConcepts.hh"
#include "TemperatureDiffusionEquation.hh"
#include "FVM/details/OperatorDetails.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/ConvectionBoundary.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>

namespace SimpleFluid
{

/**
 * @brief Construct a TemperatureDiffusionEquation on the given mesh.
 *
 * @tparam Pack Tpetra type pack.
 * @param mesh Shared pointer to the computational mesh.
 * @param boundary_conditions Boundary-condition set for temperature.
 * @throws std::invalid_argument if @p mesh is null.
 */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
TemperatureDiffusionEquation<Pack, MeshType>::TemperatureDiffusionEquation(
    SP<const mesh_type> mesh, const BoundaryConditionSet& boundary_conditions)
    : d_mesh(EquationValidation::require_non_null_mesh(std::move(mesh), "TemperatureDiffusionEquation")),
      d_transport_geometry_cache(*d_mesh),
      d_face_boundary_temperature{{}, d_mesh},
      d_boundary_condition(std::make_shared<BoundaryConditionMap>(boundary_conditions.temperature)),
      d_convection_boundaries(boundary_conditions.convection),
      d_boundary_heat_flux(std::make_shared<const boundary_cache_type>(boundary_cache_type{{}, d_mesh}))
{
    collective_detail::collective_local_validation(*d_mesh, "Exterior convection configuration",
        [&]
        {
            for (const auto& [name, boundary] : d_convection_boundaries)
            {
                if (d_boundary_condition->contains(name))
                    throw std::invalid_argument("A patch cannot specify both temperature and convection: " + name);
                evaluate_convection(boundary, boundary.ambient_temperature);
            }
            for (const auto& [name, boundary] : *d_boundary_condition)
                if (boundary.type == BoundaryConditionType::Robin &&
                    (!std::isfinite(boundary.value) || !std::isfinite(boundary.robin_coefficient) ||
                        boundary.robin_coefficient < 0))
                    throw std::invalid_argument("Invalid normalized Robin temperature boundary: " + name);
        });
    const auto signature = convection_detail::configuration_signature(d_convection_boundaries);
    int root_size = static_cast<int>(signature.size());
    const auto comm = d_mesh->owned_cell_map()->getComm();
    Teuchos::broadcast(*comm, 0, 1, &root_size);
    std::string root_signature = comm->getRank() == 0 ? signature : std::string(root_size, '\0');
    if (root_size > 0)
        Teuchos::broadcast(*comm, 0, root_size, root_signature.data());
    collective_detail::collective_local_validation(*d_mesh, "Exterior convection rank agreement",
        [&]
        {
            if (signature != root_signature)
                throw std::invalid_argument("Exterior convection configuration must agree on every rank.");
        });
    std::vector<std::string> convection_names;
    for (const auto& [name, boundary] : d_convection_boundaries)
        convection_names.push_back(name);
    std::sort(convection_names.begin(), convection_names.end());
    for (const auto& name : convection_names)
    {
        int local_faces = 0, global_faces = 0;
        for (const auto& [batch_id, batch] : d_mesh->boundary_batches())
            if (d_mesh->boundary_batch_name(batch_id) == name && !batch.face_lids.empty())
                local_faces = 1;
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &local_faces, &global_faces);
        if (global_faces == 0)
            throw std::invalid_argument("Unknown exterior convection patch: " + name);
    }
    refresh_boundary_cache();
}

/**
 * @brief Refresh the cached Dirichlet boundary temperature values.
 *
 * Scans all boundary batches and stores the prescribed Dirichlet
 * temperature for each owned boundary face. Neumann and NoSlip conditions
 * are applied directly by the advance routines and are not cached here.
 *
 * @tparam Pack Tpetra type pack.
 */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TemperatureDiffusionEquation<Pack, MeshType>::refresh_boundary_cache()
{
    d_face_boundary_temperature.value.clear();
    for (const auto& [batch_id, boundary_batch] : d_mesh->boundary_batches())
    {
        const auto iter = d_boundary_condition->find(d_mesh->boundary_batch_name(batch_id));
        if (iter == d_boundary_condition->end() || iter->second.type != BoundaryConditionType::Dirichlet)
        {
            continue;
        }

        if (std::any_of(boundary_batch.face_lids.begin(), boundary_batch.face_lids.end(),
                [&](auto face_lid) { return d_mesh->is_owned_face(face_lid); }))
        {
            d_face_boundary_temperature.value[batch_id] =
                Arr<typename Pack::scalar_type>(boundary_batch.face_lids.size(), iter->second.value);
        }
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TemperatureDiffusionEquation<Pack, MeshType>::set_boundary_heat_flux(const boundary_cache_type& heat_flux)
{
    SP<const boundary_cache_type> candidate;
    collective_detail::collective_local_validation(*d_mesh, "Temperature heat-flux snapshot",
        [&] { candidate = std::make_shared<const boundary_cache_type>(heat_flux); });
    set_boundary_heat_flux_snapshot(std::move(candidate));
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TemperatureDiffusionEquation<Pack, MeshType>::set_boundary_heat_flux_snapshot(
    SP<const boundary_cache_type> heat_flux)
{
    int local_flags[2]{}, global_flags[2]{};
    collective_detail::collective_local_validation(*d_mesh, "Temperature boundary heat-flux update",
        [&]
        {
            if (!heat_flux || heat_flux->mesh.get() != d_mesh.get())
                throw std::invalid_argument("Boundary heat-flux snapshot is null or belongs to another mesh.");
            const auto& old_values = d_boundary_heat_flux->value;
            local_flags[0] = !heat_flux->value.empty();
            local_flags[1] = heat_flux->value.size() != old_values.size();
            for (const auto& [id, values] : heat_flux->value)
            {
                const auto found = d_mesh->boundary_batches().find(id);
                if (found == d_mesh->boundary_batches().end() || values.size() != found->second.face_lids.size())
                    throw std::invalid_argument("Boundary heat-flux cache has an unknown batch or incorrect size.");
                for (std::size_t i = 0; i < values.size(); ++i)
                    if (!std::isfinite(values[i]) || !d_mesh->is_boundary_face(found->second.face_lids[i]))
                        throw std::invalid_argument("Boundary heat flux requires finite values on physical faces.");
                const auto old = old_values.find(id);
                local_flags[1] |= old == old_values.end() || old->second.size() != values.size();
            }
        });
    Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 2, local_flags, global_flags);
    d_boundary_heat_flux = std::move(heat_flux);
    d_has_boundary_heat_flux = global_flags[0] != 0;
    // Numeric flux changes affect only the RHS. Changing boundary support can
    // replace Dirichlet/Robin stencils, so all ranks invalidate together.
    if (global_flags[1])
        d_boundary_support_epoch = std::make_shared<const CacheEpoch>();
}

/** Refresh geometry-dependent transport data after fixed-topology motion. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TemperatureDiffusionEquation<Pack, MeshType>::refresh_geometry()
{
    refresh_geometry({});
}

/** Refresh transport data using an optional shared geometry snapshot. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TemperatureDiffusionEquation<Pack, MeshType>::refresh_geometry(
    typename FVM::TransportGeometryCache<mesh_type>::shared_geometry_type geometry)
{
    d_geometry_epoch = std::make_shared<const CacheEpoch>();
    d_transport_geometry_cache.refresh(std::move(geometry));
}

/**
 * @brief Advance the temperature field explicitly with a zero source term.
 *
 * @tparam Pack Tpetra type pack.
 * @param old_temperature Temperature values from the previous time step.
 * @param time_step Time-step size.
 * @param thermal_diffusivity Thermal diffusivity coefficient.
 * @param[out] temperature Updated temperature field on return.
 */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TemperatureDiffusionEquation<Pack, MeshType>::advance_explicit(const std::vector<scalar_type>& old_temperature,
    scalar_type time_step, scalar_type thermal_diffusivity, field_type& temperature) const
{
    auto zero_source = [](local_ordinal_type) -> scalar_type { return scalar_type{}; };

    advance_explicit(old_temperature, time_step, thermal_diffusivity, temperature, zero_source);
}

/**
 * @brief Advance the temperature field explicitly with a right-hand source
 *        term.
 *
 * Uses a forward-Euler update with a two-point flux approximation for
 * diffusion and handles Dirichlet, Neumann, and NoSlip boundary
 * conditions. Periodic boundaries are synchronised after the update.
 *
 * @tparam Pack Tpetra type pack.
 * @param old_temperature Temperature values from the previous time step.
 * @param time_step Time-step size.
 * @param thermal_diffusivity Thermal diffusivity coefficient.
 * @param[out] temperature Updated temperature field on return.
 * @param right_hand_source Per-cell scalar source provider.
 * @throws std::invalid_argument on mesh mismatch, negative time step, or
 *         negative diffusivity.
 * @throws std::runtime_error if a Robin boundary condition is encountered.
 */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TemperatureDiffusionEquation<Pack, MeshType>::advance_explicit(const std::vector<scalar_type>& old_temperature,
    scalar_type time_step, scalar_type thermal_diffusivity, field_type& temperature,
    const source_type& right_hand_source) const
{
    if (!d_convection_boundaries.empty() || d_has_boundary_heat_flux)
        throw std::invalid_argument(
            "Thermal exchange boundaries require advance_physical with conductivity and rho cp.");
    EquationValidation::require_mesh_match(*d_mesh, temperature, "TemperatureDiffusionEquation");
    EquationValidation::require_non_negative(time_step, "time step", "TemperatureDiffusionEquation");
    EquationValidation::require_non_negative(thermal_diffusivity, "diffusivity", "TemperatureDiffusionEquation");
    EquationValidation::assert_sufficient_cache_size(old_temperature.size(), d_mesh->num_local_cells());

    for (size_t cell = 0; cell < d_mesh->num_owned_cells(); ++cell)
    {
        const auto cell_lid = static_cast<local_ordinal_type>(cell);
        const auto temp_p = old_temperature[cell];
        scalar_type laplacian = 0.0;

        const auto& faces = d_mesh->faces(cell_lid);

        for (size_t face_index = 0; face_index < faces.size(); ++face_index)
        {
            const auto face_lid = faces[face_index];

            if (d_mesh->is_interior_face(face_lid))
            {
                const auto other = d_mesh->opposite_or_periodic_neighbor_cell(face_lid, cell_lid);
                const auto distance = d_mesh->face_cell_center_distance(face_lid);
                if (distance > 0.0)
                {
                    laplacian +=
                        (old_temperature[static_cast<size_t>(other)] - temp_p) * d_mesh->face_area(face_lid) / distance;
                }
            }
        }

        laplacian /= d_mesh->cell_volume(cell_lid);
        temperature.set_owned_value(
            cell_lid, temp_p + time_step * (thermal_diffusivity * laplacian + right_hand_source(cell_lid)));
    }

    // Apply Dirichlet boundary contributions on top of the interior-face
    // laplacian already computed above.
    for (const auto& [batch_id, boundary_batch] : d_mesh->boundary_batches())
    {
        auto boundary_name = d_mesh->boundary_batch_name(batch_id);
        if (!d_boundary_condition->contains(boundary_name))
            continue;

        auto BC = d_boundary_condition->at(d_mesh->boundary_batch_name(batch_id));
        if (BC.type == BoundaryConditionType::Dirichlet)
        {
            for (size_t in_batch_id = 0; in_batch_id < boundary_batch.face_lids.size(); ++in_batch_id)
            {
                const auto boundary_face_lid = boundary_batch.face_lids[in_batch_id];
                if (d_mesh->is_owned_face(boundary_face_lid))
                {
                    const auto boundary_temperature = d_face_boundary_temperature.value.at(batch_id)[in_batch_id];
                    const auto owner = d_mesh->owner_cell(boundary_face_lid);
                    const auto temp_p = old_temperature[owner];
                    const auto distance_to_face = d_mesh->cell_to_face_distance(boundary_face_lid, owner);

                    if (distance_to_face > 0.0)
                    {
                        const auto boundary_contrib =
                            (boundary_temperature - temp_p) * d_mesh->face_area(boundary_face_lid) / distance_to_face;

                        temperature.sum_into_value(
                            owner, time_step * thermal_diffusivity * boundary_contrib / d_mesh->cell_volume(owner));
                    }
                }
            }
        }
        else if (BC.type == BoundaryConditionType::Neumann)
        {
            for (const auto boundary_face_lid : boundary_batch.face_lids)
            {
                if (!d_mesh->is_owned_face(boundary_face_lid))
                {
                    continue;
                }

                const auto owner = d_mesh->owner_cell(boundary_face_lid);
                const auto boundary_contribution =
                    static_cast<scalar_type>(BC.value) * d_mesh->face_area(boundary_face_lid);
                temperature.sum_into_value(
                    owner, time_step * thermal_diffusivity * boundary_contribution / d_mesh->cell_volume(owner));
            }
        }
        else if (BC.type == BoundaryConditionType::NoSlip)
        {
            continue; // No contribution for no-slip velocity boundary.
        }
        else if (BC.type == BoundaryConditionType::Robin)
        {
            throw std::runtime_error(
                "Robin boundary conditions are not yet implemented in TemperatureDiffusionEquation.");
        }
    }

    d_mesh->sync_periodic_boundaries(temperature);
}

/**
 * @brief Advance the temperature field semi-implicitly with a zero source
 *        term.
 *
 * @tparam Pack Tpetra type pack.
 * @param old_temperature Temperature field from the previous time step.
 * @param face_fluxes Pre-computed volumetric face fluxes.
 * @param time_step Time-step size.
 * @param thermal_diffusivity Thermal diffusivity coefficient.
 * @param[out] temperature Updated temperature field on return.
 * @param linear_options Linear solver configuration.
 */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TemperatureDiffusionEquation<Pack, MeshType>::close_scalar(const ScalarInput& input) const -> ClosedScalarStep
{
    const auto& [old_temperature, face_fluxes, time_step, thermal_diffusivity, source, treatment] = input;
    if (!d_convection_boundaries.empty() || d_has_boundary_heat_flux)
        throw std::invalid_argument(
            "Thermal exchange boundaries require advance_physical with conductivity and rho cp.");
    EquationValidation::require_mesh_match(*d_mesh, old_temperature, "TemperatureDiffusionEquation");
    EquationValidation::require_non_negative(time_step, "time step", "TemperatureDiffusionEquation");
    EquationValidation::require_non_negative(thermal_diffusivity, "diffusivity", "TemperatureDiffusionEquation");

    const auto old_temperature_values = old_temperature.local_read_view();
    auto boundary_condition = [this](int batch_id, size_t)
    {
        const auto name = d_mesh->boundary_batch_name(batch_id);
        const auto iter = d_boundary_condition->find(name);
        return iter == d_boundary_condition->end() ? BoundaryCondition{} : iter->second;
    };

    auto boundary_value = [this, old_temperature_values](int batch_id, size_t in_batch_id) -> typename Pack::scalar_type
    {
        const auto cache_it = d_face_boundary_temperature.value.find(batch_id);
        if (cache_it != d_face_boundary_temperature.value.end())
        {
            return cache_it->second[in_batch_id];
        }

        const auto face_lid = d_mesh->boundary_face_batch(batch_id).face_lids[in_batch_id];
        const auto owner = d_mesh->owner_cell(face_lid);
        return old_temperature_values(owner, 0);
    };

    const auto options = treatment ? FVM::ScalarAssemblyOptions<Pack, mesh_type>{
        FVM::TransportCorrection<field_type>{*treatment,
            *treatment == FVM::NonOrthogonalTreatment::Implicit ? nullptr : &old_temperature}}
        : FVM::ScalarAssemblyOptions<Pack, mesh_type>{};
    return {{{old_temperature, time_step}, face_fluxes, {thermal_diffusivity}, source},
        {std::move(boundary_condition), std::move(boundary_value)}, options};
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TemperatureDiffusionEquation<Pack, MeshType>::close_physical(
    const PhysicalInput& input, FVM::AssemblyMode mode) const -> ClosedPhysicalStep
{
    const auto& [old_temperature, face_fluxes, time_step, material, power_density, treatment,
        thermal_conductivity_override, boundary_thermal_conductivity, coefficient_interpolation,
        ale, old_density, old_specific_heat_capacity, transport_density_override] = input;
    collective_detail::collective_local_validation(*d_mesh, "TemperatureDiffusionEquation physical input validation",
        [&]
        {
            EquationValidation::require_mesh_match(*d_mesh, old_temperature, "TemperatureDiffusionEquation");
            EquationValidation::require_mesh_match(*d_mesh, face_fluxes, "TemperatureDiffusionEquation");
            EquationValidation::require_mesh_match(*d_mesh, material.density, "TemperatureDiffusionEquation");
            EquationValidation::require_mesh_match(
                *d_mesh, material.specific_heat_capacity, "TemperatureDiffusionEquation");
            EquationValidation::require_mesh_match(
                *d_mesh, material.thermal_conductivity, "TemperatureDiffusionEquation");
            if (old_density != nullptr)
            {
                EquationValidation::require_mesh_match(
                    *d_mesh, *old_density, "TemperatureDiffusionEquation");
            }
            if (old_specific_heat_capacity != nullptr)
            {
                EquationValidation::require_mesh_match(
                    *d_mesh, *old_specific_heat_capacity,
                    "TemperatureDiffusionEquation");
            }
            if (transport_density_override != nullptr)
            {
                EquationValidation::require_mesh_match(
                    *d_mesh, *transport_density_override, "TemperatureDiffusionEquation");
            }

            if (!std::isfinite(time_step) || time_step <= scalar_type{})
            {
                throw std::invalid_argument("TemperatureDiffusionEquation requires a finite positive time step.");
            }
            if (!power_density)
            {
                throw std::invalid_argument("TemperatureDiffusionEquation requires a power-density provider.");
            }
            if (thermal_conductivity_override != nullptr)
            {
                EquationValidation::require_mesh_match(
                    *d_mesh, *thermal_conductivity_override, "TemperatureDiffusionEquation");
                for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
                {
                    const auto value = thermal_conductivity_override->value(static_cast<local_ordinal_type>(owned));
                    if (!std::isfinite(value) || value < scalar_type{})
                    {
                        throw std::invalid_argument("TemperatureDiffusionEquation thermal-conductivity "
                                                    "override must contain finite non-negative values.");
                    }
                }
            }
            FVM::validate_boundary_coefficient_cache<Pack>(
                *d_mesh, boundary_thermal_conductivity, "TemperatureDiffusionEquation");
        });

    collective_detail::require_uniform_value(*d_mesh, thermal_conductivity_override == nullptr ? 0 : 1,
        "TemperatureDiffusionEquation conductivity-override selection");
    collective_detail::require_uniform_value(*d_mesh, boundary_thermal_conductivity == nullptr ? 0 : 1,
        "TemperatureDiffusionEquation boundary-conductivity-cache selection");
    collective_detail::require_uniform_value(*d_mesh, ale == nullptr ? 0 : 1,
        "TemperatureDiffusionEquation ALE-state selection");
    collective_detail::require_uniform_value(*d_mesh, old_density == nullptr ? 0 : 1,
        "TemperatureDiffusionEquation accepted-old-density selection");
    collective_detail::require_uniform_value(*d_mesh, old_specific_heat_capacity == nullptr ? 0 : 1,
        "TemperatureDiffusionEquation accepted-old-heat-capacity selection");
    collective_detail::require_uniform_value(*d_mesh, transport_density_override == nullptr ? 0 : 1,
        "TemperatureDiffusionEquation transport-density-override selection");

    const auto& thermal_conductivity =
        thermal_conductivity_override == nullptr ? material.thermal_conductivity : *thermal_conductivity_override;
    const auto& transport_density =
        transport_density_override == nullptr ? material.density : *transport_density_override;
    const auto conductivity_values = thermal_conductivity.local_read_view();

    const auto old_temperature_values = old_temperature.local_read_view();
    using Conditions = std::unordered_map<int, std::vector<BoundaryCondition>>;
    auto convection_conditions = std::make_shared<Conditions>();
    if (!d_convection_boundaries.empty() || d_has_boundary_heat_flux)
        collective_detail::collective_local_validation(*d_mesh, "Exterior convection face evaluation",
            [&]
            {
                const auto flux_values = face_fluxes.owned_read_view();
                for (const auto& [batch_id, batch] : d_mesh->boundary_batches())
                {
                    const auto iter = d_convection_boundaries.find(d_mesh->boundary_batch_name(batch_id));
                    const auto prescribed = d_boundary_heat_flux->value.find(batch_id);
                    if (iter == d_convection_boundaries.end() && prescribed == d_boundary_heat_flux->value.end())
                        continue;
                    if (prescribed != d_boundary_heat_flux->value.end() &&
                        prescribed->second.size() != batch.face_lids.size())
                        throw std::invalid_argument("Boundary heat-flux cache is stale after a topology change.");
                    auto& conditions = (*convection_conditions)[batch_id];
                    conditions.resize(batch.face_lids.size());
                    for (size_t index = 0; index < batch.face_lids.size(); ++index)
                    {
                        const auto face = batch.face_lids[index];
                        const auto owner = d_mesh->owner_cell(face);
                        if (!d_mesh->is_owned_cell(owner))
                            continue;
                        if (!d_mesh->is_boundary_face(face))
                            throw std::invalid_argument("Exterior convection requires a physical boundary face.");
                        if (!std::isfinite(flux_values(face, 0)) || flux_values(face, 0) != 0.0)
                            throw std::invalid_argument(
                                "Exterior convection requires zero carrier flux through the wall.");
                        const auto conductivity = FVM::boundary_coefficient<Pack>(
                            boundary_thermal_conductivity, batch_id, index, conductivity_values(owner, 0));
                        if (prescribed != d_boundary_heat_flux->value.end())
                        {
                            const auto heat_flux = prescribed->second[index];
                            if (!std::isfinite(conductivity) || conductivity < 0.0 ||
                                (conductivity == 0.0 && heat_flux != 0.0))
                                throw std::invalid_argument(
                                    "Nonzero boundary heat flux requires positive conductivity.");
                            const auto gradient = conductivity > 0.0 ? -heat_flux / conductivity : 0.0;
                            if (!std::isfinite(gradient))
                                throw std::overflow_error("Boundary heat-flux normalization overflow.");
                            conditions[index] = {BoundaryConditionType::Neumann, gradient};
                            continue;
                        }
                        const auto conductance =
                            FVM::detail::boundary_diffusion_coefficient(*d_mesh, face, owner, conductivity) /
                            d_mesh->face_area(face);
                        if (!std::isfinite(conductivity) || conductivity < 0.0 || !std::isfinite(conductance) ||
                            conductance < 0.0)
                            throw std::invalid_argument(
                                "Exterior convection requires finite non-negative wall conductivity.");
                        const auto evaluated =
                            evaluate_convection_at_cell(iter->second, old_temperature_values(owner, 0), conductance);
                        const auto coefficient =
                            conductivity > 0.0 ? evaluated.heat_transfer_coefficient / conductivity : 0.0;
                        if (!std::isfinite(coefficient))
                            throw std::overflow_error("Exterior convection normalized coefficient overflow.");
                        conditions[index] = {
                            BoundaryConditionType::Robin, iter->second.ambient_temperature, coefficient};
                    }
                }
            });
    scalar_type local_prescribed_power{};
    for (const auto& [batch_id, values] : d_boundary_heat_flux->value)
    {
        const auto& faces = d_mesh->boundary_face_batch(batch_id).face_lids;
        for (size_t index = 0; index < faces.size(); ++index)
            if (d_mesh->is_owned_cell(d_mesh->owner_cell(faces[index])))
                local_prescribed_power += values[index] * d_mesh->face_area(faces[index]);
    }
    scalar_type prescribed_boundary_power{};
    if (d_has_boundary_heat_flux)
        Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM,
            1, &local_prescribed_power, &prescribed_boundary_power);
    auto boundary_condition = [this, convection_conditions](int batch_id, size_t in_batch_id)
    {
        const auto convection = convection_conditions->find(batch_id);
        if (convection != convection_conditions->end())
            return convection->second.at(in_batch_id);
        const auto name = d_mesh->boundary_batch_name(batch_id);
        const auto iter = d_boundary_condition->find(name);
        return iter == d_boundary_condition->end() ? BoundaryCondition{} : iter->second;
    };
    auto boundary_value = [this, old_temperature_values, boundary_condition](
                              int batch_id, size_t in_batch_id) -> scalar_type
    {
        const auto condition = boundary_condition(batch_id, in_batch_id);
        if (condition.type == BoundaryConditionType::Robin)
            return condition.value;
        const auto iter = d_face_boundary_temperature.value.find(batch_id);
        if (iter != d_face_boundary_temperature.value.end())
        {
            return iter->second[in_batch_id];
        }

        const auto face_lid = d_mesh->boundary_face_batch(batch_id).face_lids[in_batch_id];
        const auto owner = d_mesh->owner_cell(face_lid);
        return old_temperature_values(owner, 0);
    };

    const auto* correction_field = treatment == FVM::NonOrthogonalTreatment::Implicit ? nullptr : &old_temperature;
    return {{{old_temperature, time_step}, face_fluxes,
                {transport_density, material.specific_heat_capacity, thermal_conductivity, old_density,
                    old_specific_heat_capacity},
                power_density},
        {std::move(boundary_condition), std::move(boundary_value), boundary_thermal_conductivity},
        {{.mode = mode}, {treatment, correction_field}, coefficient_interpolation},
        prescribed_boundary_power};
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TemperatureDiffusionEquation<Pack, MeshType>::prepare_physical(
    const field_type& old_temperature, const face_flux_field_type& face_fluxes, scalar_type time_step,
    const material_type& material, FVM::NonOrthogonalTreatment treatment,
    const field_type* conductivity_override, const boundary_cache_type* boundary_conductivity,
    FVM::FaceCoefficientInterpolation interpolation) const -> PreparedPhysicalStep
{
    collective_detail::collective_local_validation(*d_mesh, "Prepare physical conduction inputs", [&]
    {
        EquationValidation::require_mesh_match(*d_mesh, old_temperature, "Prepared conduction");
        EquationValidation::require_mesh_match(*d_mesh, face_fluxes, "Prepared conduction");
        EquationValidation::require_mesh_match(*d_mesh, material.density, "Prepared conduction");
        EquationValidation::require_mesh_match(*d_mesh, material.specific_heat_capacity, "Prepared conduction");
        EquationValidation::require_mesh_match(*d_mesh, material.thermal_conductivity, "Prepared conduction");
        if (conductivity_override != nullptr)
            EquationValidation::require_mesh_match(*d_mesh, *conductivity_override, "Prepared conduction");
        if (!std::isfinite(time_step) || time_step <= scalar_type{})
            throw std::invalid_argument("Prepared conduction requires a finite positive time step.");
        FVM::validate_boundary_coefficient_cache<Pack>(*d_mesh, boundary_conductivity, "Prepared conduction");
    });
    auto baseline = std::make_shared<field_type>(d_mesh, "prepared_old_temperature", false);
    baseline->owned_data().update(scalar_type{1}, old_temperature.owned_data(), scalar_type{0});
    baseline->sync_ghosts();
    auto coefficients = std::make_shared<material_type>(d_mesh, BoussinesqModelOptions{}, TimeStepperOptions{});
    coefficients->density.owned_data().update(scalar_type{1}, material.density.owned_data(), scalar_type{0});
    coefficients->specific_heat_capacity.owned_data().update(scalar_type{1}, material.specific_heat_capacity.owned_data(), scalar_type{0});
    coefficients->thermal_conductivity.owned_data().update(scalar_type{1},
        (conductivity_override == nullptr ? material.thermal_conductivity : *conductivity_override).owned_data(), scalar_type{0});
    coefficients->density.sync_ghosts();
    coefficients->specific_heat_capacity.sync_ghosts();
    coefficients->thermal_conductivity.sync_ghosts();
    auto fluxes = std::make_shared<face_flux_field_type>(d_mesh, scalar_type{}, "prepared_face_flux");
    fluxes->data().update(scalar_type{1}, face_fluxes.data(), scalar_type{0});
    auto boundary_k = boundary_conductivity == nullptr ? std::shared_ptr<boundary_cache_type>{}
        : std::make_shared<boundary_cache_type>(*boundary_conductivity);
    return {*this, std::move(baseline), std::move(fluxes),
        std::move(coefficients), std::move(boundary_k), time_step, treatment, interpolation};
}

} // namespace SimpleFluid
