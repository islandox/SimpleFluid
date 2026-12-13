/** @file EffectiveProperties.tcc
 * @brief Stage effective transport coefficients and restore transported and wall-distance fields.
 */

#include "equations/turbulence/details/TurbulenceState.hh"
#include "equations/CollectiveValidation.hh"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace SimpleFluid
{

/**
 * @brief Stage effective viscosity and conductivity from molecular fields.
 * @tparam Pack Tpetra type pack used by the model.
 * @param[in,out] state State receiving candidate effective properties.
 * @param turbulent_kinematic_viscosity Eddy-viscosity field to apply.
 * @param material Molecular material-property fields.
 * @param reference_density Positive momentum reference density.
 * @param turbulent_prandtl_number Positive turbulent Prandtl number.
 * @throws std::invalid_argument if fields or physical inputs are invalid.
 * @throws std::overflow_error if a derived property is invalid.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TurbulenceModel<Pack, MeshType>::stage_effective_properties(
    State& state, const field_type& turbulent_kinematic_viscosity, const material_type& material,
    scalar_type reference_density, scalar_type turbulent_prandtl_number) const
{
    collective_detail::collective_local_validation(
        *d_mesh, "Turbulence effective-property validation",
        [&]
        {
            if (!std::isfinite(reference_density) || reference_density <= scalar_type{})
            {
                throw std::invalid_argument("TurbulenceModel requires a positive finite reference "
                                            "density.");
            }
            if (!std::isfinite(turbulent_prandtl_number) ||
                turbulent_prandtl_number <= scalar_type{})
            {
                throw std::invalid_argument("TurbulenceModel requires a positive finite turbulent "
                                            "Prandtl number.");
            }
            const field_type* fields[] = {
                &material.density, &material.specific_heat_capacity, &material.dynamic_viscosity,
                &material.thermal_conductivity, &turbulent_kinematic_viscosity};
            for (const auto* field : fields)
            {
                if (&field->mesh() != d_mesh.get())
                {
                    throw std::invalid_argument("TurbulenceModel material field mesh mismatch.");
                }
            }

            const auto density_values =
                material.density.owned_read_view();
            const auto heat_capacity_values =
                material.specific_heat_capacity.owned_read_view();
            const auto molecular_viscosity_values =
                material.dynamic_viscosity.owned_read_view();
            const auto molecular_conductivity_values =
                material.thermal_conductivity.owned_read_view();
            const auto turbulent_viscosity_values =
                turbulent_kinematic_viscosity.owned_read_view();
            auto effective_viscosity_values =
                state.candidate_effective_dynamic_viscosity
                    .owned_write_view();
            auto effective_conductivity_values =
                state.candidate_effective_thermal_conductivity
                    .owned_write_view();
            for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
            {
                const auto cell_lid = static_cast<local_ordinal_type>(owned);
                const auto density = density_values(cell_lid, 0);
                const auto heat_capacity =
                    heat_capacity_values(cell_lid, 0);
                const auto molecular_viscosity =
                    molecular_viscosity_values(cell_lid, 0);
                const auto molecular_conductivity =
                    molecular_conductivity_values(cell_lid, 0);
                const auto nu_t =
                    turbulent_viscosity_values(cell_lid, 0);
                const scalar_type values[] = {density, heat_capacity, molecular_viscosity,
                                              molecular_conductivity, nu_t};
                for (const auto value : values)
                {
                    if (!std::isfinite(value) || value < scalar_type{})
                    {
                        throw std::invalid_argument(
                            "TurbulenceModel effective-property inputs must "
                            "be finite and non-negative.");
                    }
                }
                const auto effective_viscosity = molecular_viscosity + reference_density * nu_t;
                const auto effective_conductivity =
                    molecular_conductivity +
                    density * heat_capacity * nu_t / turbulent_prandtl_number;
                if (!std::isfinite(effective_viscosity) || effective_viscosity < scalar_type{} ||
                    !std::isfinite(effective_conductivity) ||
                    effective_conductivity < scalar_type{})
                {
                    throw std::overflow_error("TurbulenceModel effective-property calculation "
                                              "produced a non-finite or negative result.");
                }
                effective_viscosity_values(cell_lid, 0) =
                    effective_viscosity;
                effective_conductivity_values(cell_lid, 0) =
                    effective_conductivity;
            }
        });
    state.candidate_effective_dynamic_viscosity.sync_ghosts();
    state.candidate_effective_thermal_conductivity.sync_ghosts();
}

/**
 * @brief Publish staged effective properties to accepted fields.
 * @tparam Pack Tpetra type pack used by the model.
 * @param[in,out] state State whose candidate properties are committed.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TurbulenceModel<Pack, MeshType>::commit_effective_properties(State& state) const
{
    State::publish_synced_field(
        state.effective_dynamic_viscosity,
        state.candidate_effective_dynamic_viscosity);
    State::publish_synced_field(
        state.effective_thermal_conductivity,
        state.candidate_effective_thermal_conductivity);
}

/**
 * @brief Stage accepted-state BSL/SST eddy viscosity for new molecular data.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TurbulenceModel<Pack, MeshType>::stage_menter_eddy_viscosity(
    State& state, const field_type& wall_distance,
    const material_type& material, scalar_type reference_density,
    std::string_view context) const
{
    collective_detail::collective_local_validation(
        *d_mesh, context,
        [&]
        {
            if (!state.menter_family)
            {
                throw std::logic_error(
                    "TurbulenceModel wall distance is available only for "
                    "BSL or SST k-omega closures.");
            }
            if (&wall_distance.mesh() != d_mesh.get()
                || &material.dynamic_viscosity.mesh() != d_mesh.get())
            {
                throw std::invalid_argument(
                    "TurbulenceModel Menter refresh field mesh mismatch.");
            }
            if (!std::isfinite(reference_density)
                || reference_density <= scalar_type{})
            {
                throw std::invalid_argument(
                    "TurbulenceModel Menter refresh requires a positive "
                    "finite reference density.");
            }

            const auto molecular_viscosity_values =
                material.dynamic_viscosity.owned_read_view();
            const auto velocity_gradient_values =
                state.velocity_gradient.owned_read_view();
            const auto k_values = state.k.owned_read_view();
            const auto secondary_values =
                state.secondary.owned_read_view();
            const auto k_gradient_values =
                state.k_gradient.owned_read_view();
            const auto secondary_gradient_values =
                state.secondary_gradient.owned_read_view();
            const auto wall_distance_values =
                wall_distance.owned_read_view();
            auto turbulent_viscosity_values =
                state.candidate_nu_t.owned_write_view();
            for (size_t owned = 0;
                 owned < d_mesh->num_owned_cells(); ++owned)
            {
                const auto cell_lid =
                    static_cast<local_ordinal_type>(owned);
                const auto molecular_viscosity =
                    static_cast<real_t>(
                        molecular_viscosity_values(cell_lid, 0));
                if (!std::isfinite(molecular_viscosity)
                    || molecular_viscosity < 0.0)
                {
                    throw std::invalid_argument(
                        "TurbulenceModel Menter refresh requires finite "
                        "non-negative molecular viscosity.");
                }

                real_t rotation_squared{};
                for (size_t row = 0; row < 3; ++row)
                {
                    for (size_t column = 0; column < 3; ++column)
                    {
                        const auto gij = static_cast<real_t>(
                            velocity_gradient_values(
                                cell_lid, row * 3 + column));
                        const auto gji = static_cast<real_t>(
                            velocity_gradient_values(
                                cell_lid, column * 3 + row));
                        const auto wij = 0.5 * (gij - gji);
                        rotation_squared += wij * wij;
                    }
                }
                const KOmegaState local{
                    static_cast<real_t>(k_values(cell_lid, 0)),
                    static_cast<real_t>(
                        secondary_values(cell_lid, 0))};
                const typename velocity_field_type::vec_type
                    k_gradient{k_gradient_values(cell_lid, 0),
                               k_gradient_values(cell_lid, 1),
                               k_gradient_values(cell_lid, 2)};
                const typename velocity_field_type::vec_type
                    omega_gradient{
                        secondary_gradient_values(cell_lid, 0),
                        secondary_gradient_values(cell_lid, 1),
                        secondary_gradient_values(cell_lid, 2)};
                const MenterKOmegaInvariants invariants{
                    molecular_viscosity
                        / static_cast<real_t>(reference_density),
                    static_cast<real_t>(
                        wall_distance_values(cell_lid, 0)),
                    static_cast<real_t>(
                        k_gradient.dot(omega_gradient)),
                    std::sqrt(2.0 * rotation_squared)};

                real_t nu_t{};
                if (d_options.model == TurbulenceModelType::BSLKOmega)
                {
                    nu_t = std::get<BSLKOmegaEquation>(
                               state.closure)
                               .turbulent_kinematic_viscosity(local);
                }
                else if (is_sst_model(d_options.model))
                {
                    nu_t = std::get<SSTKOmegaEquation>(
                               state.closure)
                               .turbulent_kinematic_viscosity(
                                   local, invariants);
                }
                else
                {
                    throw std::logic_error(
                        "TurbulenceModel lost its active Menter closure.");
                }
                if (!std::isfinite(nu_t) || nu_t < 0.0)
                {
                    throw std::runtime_error(
                        "TurbulenceModel Menter refresh produced an "
                        "invalid eddy viscosity.");
                }
                turbulent_viscosity_values(cell_lid, 0) =
                    static_cast<scalar_type>(nu_t);
            }
        });
    state.candidate_nu_t.sync_ghosts();
}

/**
 * @brief Rebuild accepted effective properties without advancing turbulence.
 * @tparam Pack Tpetra type pack used by the model.
 * @param material Current molecular material-property fields.
 * @param reference_density Positive momentum reference density.
 * @throws std::logic_error if the model is disabled.
 * @throws std::invalid_argument if material or wall inputs are invalid.
 * @throws std::overflow_error if a derived property is invalid.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TurbulenceModel<Pack, MeshType>::refresh_effective_properties(const material_type& material,
                                                         scalar_type reference_density)
{
    collective_detail::require_uniform_value(*d_mesh, enabled() ? 1 : 0,
                                                "Turbulence enabled state");
    auto& state = require_state();
    collective_detail::require_uniform_value(*d_mesh, static_cast<real_t>(reference_density),
                                            "Turbulence reference density");
    auto wall_evaluation = state.evaluate_wall(
        state.k, state.wall_velocity, d_wall_velocity_boundary_cache,
        material, reference_density,
        static_cast<scalar_type>(d_options.turbulent_prandtl_number),
        &state.wall_evaluation);
    auto wall_publication =
        state.stage_wall_publication(std::move(wall_evaluation));
    const field_type* effective_nu_t = &state.nu_t;
    if (state.menter_family)
    {
        stage_menter_eddy_viscosity(
            state, state.wall_distance, material, reference_density,
            "Turbulence Menter effective-property refresh");
        effective_nu_t = &state.candidate_nu_t;
    }
    stage_effective_properties(state, *effective_nu_t, material,
                               reference_density,
                               static_cast<scalar_type>(d_options.turbulent_prandtl_number));
    if (state.menter_family)
    {
        State::publish_synced_field(state.nu_t, state.candidate_nu_t);
    }
    commit_effective_properties(state);
    state.publish_wall_publication(std::move(wall_publication));
}

/**
 * @brief Restore accepted turbulence fields and all directly dependent data.
 * @tparam Pack Tpetra type pack used by the model.
 * @param turbulent_kinetic_energy Positive restart k field.
 * @param secondary Positive restart epsilon or omega field.
 * @param turbulent_kinematic_viscosity Non-negative restart nu_t field.
 * @param velocity Accepted restart velocity used by wall functions.
 * @param material Current molecular material-property fields.
 * @param reference_density Positive momentum reference density.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TurbulenceModel<Pack, MeshType>::restore_transported_state(
    const field_type& turbulent_kinetic_energy,
    const field_type& secondary,
    const field_type& turbulent_kinematic_viscosity,
    const velocity_field_type& velocity,
    const material_type& material,
    scalar_type reference_density)
{
    collective_detail::require_uniform_value(
        *d_mesh, enabled() ? 1 : 0,
        "Turbulence enabled state");
    collective_detail::require_uniform_value(
        *d_mesh, static_cast<real_t>(reference_density),
        "Turbulence reference density");
    auto& state = require_state();

    collective_detail::collective_local_validation(
        *d_mesh, "Turbulence restart-state validation",
        [&]
        {
            const field_type* scalar_fields[] = {
                &turbulent_kinetic_energy,
                &secondary,
                &turbulent_kinematic_viscosity};
            for (const auto* field : scalar_fields)
            {
                if (&field->mesh() != d_mesh.get())
                {
                    throw std::invalid_argument(
                        "Turbulence restart field mesh mismatch.");
                }
            }
            if (&velocity.mesh() != d_mesh.get()
                || &material.density.mesh() != d_mesh.get()
                || &material.specific_heat_capacity.mesh() != d_mesh.get()
                || &material.dynamic_viscosity.mesh() != d_mesh.get()
                || &material.thermal_conductivity.mesh() != d_mesh.get())
            {
                throw std::invalid_argument(
                    "Turbulence restart velocity or material mesh mismatch.");
            }
            if (!std::isfinite(reference_density)
                || reference_density <= scalar_type{})
            {
                throw std::invalid_argument(
                    "Turbulence restart requires a positive finite "
                    "reference density.");
            }

            const auto k_values =
                turbulent_kinetic_energy.owned_read_view();
            const auto secondary_values =
                secondary.owned_read_view();
            const auto nu_t_values =
                turbulent_kinematic_viscosity.owned_read_view();
            const auto k_floor = static_cast<scalar_type>(
                d_options.min_turbulent_kinetic_energy);
            const auto secondary_floor = static_cast<scalar_type>(
                state.epsilon_family
                    ? d_options.min_dissipation_rate
                    : d_options.min_specific_dissipation_rate);
            for (size_t owned = 0;
                 owned < d_mesh->num_owned_cells(); ++owned)
            {
                const auto cell_lid =
                    static_cast<local_ordinal_type>(owned);
                const auto k = k_values(cell_lid, 0);
                const auto secondary_value =
                    secondary_values(cell_lid, 0);
                const auto nu_t = nu_t_values(cell_lid, 0);
                if (!std::isfinite(k) || k < k_floor
                    || !std::isfinite(secondary_value)
                    || secondary_value < secondary_floor
                    || !std::isfinite(nu_t) || nu_t < scalar_type{})
                {
                    throw std::invalid_argument(
                        "Turbulence restart fields must be finite and "
                        "respect their configured lower bounds.");
                }
            }
        });

    state.candidate_k.owned_data().update(
        scalar_type{1},
        turbulent_kinetic_energy.owned_data(),
        scalar_type{0});
    state.candidate_secondary.owned_data().update(
        scalar_type{1}, secondary.owned_data(), scalar_type{0});
    state.candidate_nu_t.owned_data().update(
        scalar_type{1},
        turbulent_kinematic_viscosity.owned_data(),
        scalar_type{0});
    state.candidate_k.sync_ghosts();
    state.candidate_secondary.sync_ghosts();
    state.candidate_nu_t.sync_ghosts();

    BoundaryConditionSet configured_boundaries;
    configured_boundaries.velocity =
        d_velocity_boundary_conditions;
    auto velocity_boundary_cache =
        FVM::cache_velocity_boundary_conditions<Pack>(
            d_mesh, configured_boundaries);
    auto wall_evaluation = state.evaluate_wall(
        state.candidate_k, velocity, velocity_boundary_cache,
        material, reference_density,
        static_cast<scalar_type>(
            d_options.turbulent_prandtl_number),
        &state.wall_evaluation);
    auto wall_publication =
        state.stage_wall_publication(std::move(wall_evaluation));

    collective_detail::collective_local_validation(
        *d_mesh, "Turbulence restart-gradient reconstruction",
        [&]
        {
            auto k_condition =
                [&](int batch_id, size_t in_batch_id)
            {
                const auto wall =
                    State::wall_boundary_condition(
                        wall_publication.evaluation,
                        batch_id, in_batch_id, true);
                if (wall)
                    return *wall;
                const auto& name =
                    d_mesh->boundary_batch_name(batch_id);
                const auto iter =
                    d_boundary_conditions
                        .turbulent_kinetic_energy.find(name);
                return iter
                        == d_boundary_conditions
                               .turbulent_kinetic_energy.end()
                    ? BoundaryCondition{}
                    : iter->second;
            };
            auto k_value =
                [&](int batch_id, size_t in_batch_id)
            {
                return static_cast<scalar_type>(
                    k_condition(batch_id, in_batch_id).value);
            };
            turbulence_detail::reconstruct_gradient(
                d_options.gradient_scheme,
                state.candidate_k, k_condition, k_value,
                state.candidate_k_gradient,
                state.gradient_cache, state.sas ? &state.sas->geometry : nullptr);

            if (state.menter_family)
            {
                auto secondary_condition =
                    [&](int batch_id, size_t in_batch_id)
                {
                    const auto wall =
                        State::wall_boundary_condition(
                            wall_publication.evaluation,
                            batch_id, in_batch_id, false);
                    if (wall)
                        return *wall;
                    const auto& name =
                        d_mesh->boundary_batch_name(batch_id);
                    const auto iter =
                        d_boundary_conditions
                            .specific_dissipation_rate.find(name);
                    return iter
                            == d_boundary_conditions
                                   .specific_dissipation_rate.end()
                        ? BoundaryCondition{}
                        : iter->second;
                };
                auto secondary_value =
                    [&](int batch_id, size_t in_batch_id)
                {
                    return static_cast<scalar_type>(
                        secondary_condition(
                            batch_id, in_batch_id).value);
                };
                turbulence_detail::reconstruct_gradient(
                    d_options.gradient_scheme,
                    state.candidate_secondary,
                    secondary_condition, secondary_value,
                    state.candidate_secondary_gradient,
                    state.gradient_cache, state.sas ? &state.sas->geometry : nullptr);
            }
        });
    state.candidate_k_gradient.sync_ghosts();
    if (state.menter_family)
    {
        state.candidate_secondary_gradient.sync_ghosts();
    }

    stage_effective_properties(
        state, state.candidate_nu_t, material,
        reference_density,
        static_cast<scalar_type>(
            d_options.turbulent_prandtl_number));
    state.candidate_wall_velocity.owned_data().update(
        scalar_type{1}, velocity.owned_data(), scalar_type{0});
    state.candidate_wall_velocity.overlap_data().update(
        scalar_type{1}, velocity.overlap_data(), scalar_type{0});

    State::publish_synced_field(
        state.k, state.candidate_k);
    State::publish_synced_field(
        state.secondary, state.candidate_secondary);
    State::publish_synced_field(
        state.nu_t, state.candidate_nu_t);
    State::publish_synced_field(
        state.k_gradient, state.candidate_k_gradient);
    if (state.menter_family)
    {
        State::publish_synced_field(
            state.secondary_gradient,
            state.candidate_secondary_gradient);
    }
    commit_effective_properties(state);
    State::publish_synced_field(
        state.wall_velocity, state.candidate_wall_velocity);
    state.publish_wall_publication(
        std::move(wall_publication));
    d_wall_velocity_boundary_cache =
        std::move(velocity_boundary_cache);
    if (state.sas)
    {
        state.sas->statistics = {};
        for (auto& field : state.sas->fields)
            if (field) field->put_scalar(scalar_type{});
    }

}

/**
 * @brief Transactionally replace the wall distance and its dependent properties.
 * @tparam Pack Tpetra type pack used by the model.
 * @param wall_distance Positive distance-to-wall field.
 * @param material Current molecular material-property fields.
 * @param reference_density Positive momentum reference density.
 * @throws std::logic_error if the model is disabled.
 * @throws std::logic_error if the active closure is not BSL or SST k-omega.
 * @throws std::invalid_argument if a field mesh or physical value is invalid.
 * @throws std::overflow_error if an effective-property calculation is invalid.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TurbulenceModel<Pack, MeshType>::set_wall_distance(
    const field_type& wall_distance, const material_type& material,
    scalar_type reference_density)
{
    collective_detail::require_uniform_value(*d_mesh, enabled() ? 1 : 0,
                                                "Turbulence enabled state");
    auto& state = require_state();
    collective_detail::require_uniform_value(
        *d_mesh, static_cast<int>(d_options.model),
        "Active turbulence model type");
    collective_detail::require_uniform_value(
        *d_mesh, static_cast<real_t>(reference_density),
        "Turbulence reference density");
    collective_detail::collective_local_validation(
        *d_mesh, "Turbulence wall-distance validation",
        [&]
        {
            if (!state.menter_family)
            {
                throw std::logic_error(
                    "TurbulenceModel wall distance is available only for "
                    "BSL or SST k-omega closures.");
            }
            if (&wall_distance.mesh() != d_mesh.get())
            {
                throw std::invalid_argument("TurbulenceModel wall-distance mesh mismatch.");
            }
            const field_type* material_fields[] = {
                &material.density,
                &material.specific_heat_capacity,
                &material.dynamic_viscosity,
                &material.thermal_conductivity};
            for (const auto* field : material_fields)
            {
                if (&field->mesh() != d_mesh.get())
                {
                    throw std::invalid_argument(
                        "TurbulenceModel wall-distance material mesh mismatch.");
                }
            }
            if (!std::isfinite(reference_density)
                || reference_density <= scalar_type{})
            {
                throw std::invalid_argument(
                    "TurbulenceModel wall-distance refresh requires a "
                    "positive finite reference density.");
            }
            for (size_t owned = 0;
                 owned < d_mesh->num_owned_cells(); ++owned)
            {
                const auto cell_lid =
                    static_cast<local_ordinal_type>(owned);
                const auto value = wall_distance.value(cell_lid);
                if (!std::isfinite(value) || value <= scalar_type{})
                {
                    throw std::invalid_argument("TurbulenceModel wall distance must be finite and "
                                                "positive.");
                }
            }
        });

    field_type candidate_wall_distance(
        d_mesh, "wall_distance_candidate");
    candidate_wall_distance.owned_data().update(
        scalar_type{1}, wall_distance.owned_data(), scalar_type{0});
    candidate_wall_distance.sync_ghosts();

    collective_detail::collective_local_validation(
        *d_mesh, "Synchronized turbulence wall-distance validation",
        [&]
        {
            for (size_t local = 0;
                 local < d_mesh->num_local_cells(); ++local)
            {
                const auto cell_lid =
                    static_cast<local_ordinal_type>(local);
                const auto value =
                    candidate_wall_distance.local_value(cell_lid);
                if (!std::isfinite(value)
                    || value <= scalar_type{})
                {
                    throw std::invalid_argument(
                        "TurbulenceModel synchronized wall distance must "
                        "be finite and positive.");
                }
            }
        });
    stage_menter_eddy_viscosity(
        state, candidate_wall_distance, material, reference_density,
        "Turbulence wall-distance closure evaluation");
    stage_effective_properties(
        state, state.candidate_nu_t, material, reference_density,
        static_cast<scalar_type>(
            d_options.turbulent_prandtl_number));

    // Publish only after the replacement and every dependent field validate.
    State::publish_synced_field(
        state.wall_distance, candidate_wall_distance);
    State::publish_synced_field(state.nu_t, state.candidate_nu_t);
    commit_effective_properties(state);
}

} // namespace SimpleFluid
