/** @file TurbulenceConfiguration.tcc
 * @brief Prepare and accept validated model, wall and reconstruction settings.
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

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::prepare_configuration(
    const TurbulenceModelOptions& options, scalar_type reference_density) const -> PreparedConfiguration
{
    collective_detail::collective_local_validation(*d_mesh, "Turbulence model option validation",
                                                   [&]
                                                   { validate_turbulence_model_options(options); });
    collective_detail::require_uniform_value(*d_mesh, options.sas.enabled ? 1 : 0, "SAS enabled");
    collective_detail::require_uniform_value(*d_mesh, options.sas.diagnostics ? 1 : 0, "SAS diagnostics");
    collective_detail::require_uniform_value(*d_mesh, options.sas.time_limiter ? 1 : 0, "SAS time limiter");
    for (const auto value : {options.sas.zeta2, options.sas.sigma_phi, options.sas.c,
            options.sas.cs, options.sas.delta_multiplier, options.sas.cap_time_fraction})
        collective_detail::require_uniform_value(*d_mesh, value, "SAS coefficient");
    collective_detail::require_uniform_value(*d_mesh, static_cast<int>(options.model),
                                                "Turbulence model type");
    collective_detail::require_uniform_value(
        *d_mesh, static_cast<int>(options.wall_treatment),
        "Turbulence wall-treatment type");
    collective_detail::require_uniform_value(
        *d_mesh, static_cast<int>(options.buoyancy_model),
        "Turbulence buoyancy model");
    collective_detail::require_uniform_value(
        *d_mesh, static_cast<int>(options.gradient_scheme),
        "Turbulence cell-gradient scheme");
    collective_detail::require_uniform_value(
        *d_mesh, static_cast<int>(options.coefficient_interpolation),
        "Turbulence face-coefficient interpolation");
    collective_detail::require_uniform_value(
        *d_mesh, options.buoyancy_coefficient,
        "Turbulence buoyancy coefficient");
    collective_detail::require_uniform_value(
        *d_mesh,
        static_cast<int>(
            options.wall_distance_equation
                .non_orthogonal_treatment),
        "Turbulence wall-distance non-orthogonal treatment");
    collective_detail::require_uniform_value(
        *d_mesh,
        options.wall_distance_equation.non_orthogonal_correctors,
        "Turbulence wall-distance correctors");
    collective_detail::require_uniform_value(
        *d_mesh,
        options.wall_distance_equation.linear_solver.max_iterations,
        "Turbulence wall-distance maximum iterations");
    collective_detail::require_uniform_value(
        *d_mesh,
        options.wall_distance_equation.linear_solver.tolerance,
        "Turbulence wall-distance linear tolerance");
    collective_detail::require_uniform_value(
        *d_mesh,
        options.wall_distance_equation.linear_solver.verbosity,
        "Turbulence wall-distance linear verbosity");
    collective_detail::require_uniform_value(
        *d_mesh,
        static_cast<int>(
            options.wall_distance_equation.linear_solver.preconditioner),
        "Turbulence wall-distance preconditioner");
    collective_detail::require_uniform_value(
        *d_mesh,
        options.wall_distance_equation.linear_solver
                .reuse_preconditioner
            ? 1
            : 0,
        "Turbulence wall-distance preconditioner reuse");
    const real_t wall_scalar_options[] = {
        options.wall_options.c_mu,
        options.wall_options.kappa,
        options.wall_options.log_layer_e,
        options.wall_options.sst_beta_1,
        options.wall_options.sst_omega_wall_coefficient};
    for (const auto value : wall_scalar_options)
    {
        collective_detail::require_uniform_value(
            *d_mesh, value, "Turbulence wall scalar options");
    }
    collective_detail::require_uniform_value(
        *d_mesh, options.wall_options.epsilon_low_re_correction ? 1 : 0,
        "Turbulence wall epsilon low-Re correction");
    const std::array<real_t, 7> scalar_options{options.initial_turbulent_kinetic_energy,
                                               options.initial_dissipation_rate,
                                               options.initial_specific_dissipation_rate,
                                               options.min_turbulent_kinetic_energy,
                                               options.min_dissipation_rate,
                                               options.min_specific_dissipation_rate,
                                               options.turbulent_prandtl_number};
    for (const auto value : scalar_options)
    {
        collective_detail::require_uniform_value(*d_mesh, value, "Turbulence scalar options");
    }
    collective_detail::require_uniform_value(*d_mesh,
                                                options.initial_wall_distance.has_value() ? 1 : 0,
                                                "Turbulence wall-distance presence");
    if (options.initial_wall_distance)
    {
        collective_detail::require_uniform_value(*d_mesh, *options.initial_wall_distance,
                                                "Turbulence wall distance");
    }
    if (options.model == TurbulenceModelType::Laminar)
    {
        return {};
    }
    collective_detail::collective_local_validation(
        *d_mesh, "Active turbulence boundary-condition validation",
        [&]
        {
            for (const auto& name : options.wall_distance_boundaries)
            {
                const auto velocity_condition =
                    d_velocity_boundary_conditions.find(name);
                if (velocity_condition
                        == d_velocity_boundary_conditions.end()
                    || velocity_condition->second.type
                        != BoundaryConditionType::NoSlip)
                {
                    throw std::invalid_argument(
                        "Wall-distance boundary '" + name
                        + "' must be a no-slip velocity patch.");
                }
            }

            auto validate_scalar_boundaries =
                [&](const BoundaryConditionMap& conditions, real_t floor,
                    std::string_view field_name)
            {
                for (const auto& [name, condition] : conditions)
                {
                    if (condition.type != BoundaryConditionType::Dirichlet &&
                        condition.type != BoundaryConditionType::Neumann)
                    {
                        throw std::invalid_argument(
                            std::string(field_name) + " boundary '" + name +
                            "' must be Dirichlet or Neumann.");
                    }
                    if (!std::isfinite(condition.value) ||
                        !std::isfinite(condition.robin_coefficient))
                    {
                        throw std::invalid_argument(
                            std::string(field_name) + " boundary '" + name +
                            "' contains non-finite data.");
                    }
                    const auto wall_owned =
                        std::find(options.wall_options.boundary_names.begin(),
                                  options.wall_options.boundary_names.end(), name) !=
                        options.wall_options.boundary_names.end();
                    if (condition.type == BoundaryConditionType::Dirichlet &&
                        condition.value < floor && !wall_owned)
                    {
                        throw std::invalid_argument(
                            std::string(field_name) + " Dirichlet boundary '" + name +
                            "' lies below its positive floor.");
                    }
                }
            };

            validate_scalar_boundaries(
                d_boundary_conditions.turbulent_kinetic_energy,
                options.min_turbulent_kinetic_energy,
                "Turbulent kinetic energy");
            const auto epsilon_family =
                options.model == TurbulenceModelType::StandardKEpsilon ||
                options.model == TurbulenceModelType::RNGKEpsilon ||
                options.model == TurbulenceModelType::RealizableKEpsilon;
            validate_scalar_boundaries(
                epsilon_family ? d_boundary_conditions.dissipation_rate
                               : d_boundary_conditions.specific_dissipation_rate,
                epsilon_family ? options.min_dissipation_rate
                               : options.min_specific_dissipation_rate,
                epsilon_family ? "Dissipation rate" : "Specific dissipation rate");
        });
    collective_detail::collective_local_validation(
        *d_mesh, "Turbulence reference-density validation",
        [&]
        {
            if (!std::isfinite(reference_density) || reference_density <= scalar_type{})
            {
                throw std::invalid_argument("TurbulenceModel requires a positive finite reference "
                                            "density.");
            }
        });
    collective_detail::require_uniform_value(*d_mesh, static_cast<real_t>(reference_density),
                                            "Turbulence reference density");

    BoundaryConditionSet configured_boundaries;
    configured_boundaries.velocity = d_velocity_boundary_conditions;
    auto configured_velocity_boundary_cache =
        FVM::cache_velocity_boundary_conditions<Pack>(
            d_mesh, configured_boundaries);
    if (options.model == TurbulenceModelType::SSTKOmegaSAS && options.sas.enabled)
        collective_detail::collective_local_validation(*d_mesh, "SAS supported geometry and boundaries", [&]
        {
            for (const auto& [name, condition] : d_velocity_boundary_conditions)
                if (condition.type == BoundaryConditionType::Periodic)
                    for (const auto& [batch, faces] : d_mesh->boundary_batches())
                        if (d_mesh->boundary_batch_name(batch) == name)
                            for (const auto face : faces.face_lids)
                                if (!d_mesh->is_interior_face(face))
                                    throw std::invalid_argument("SAS periodic patches require paired/connected mesh topology before configuration.");
        });
    auto candidate = std::make_unique<State>(d_mesh, d_boundary_conditions,
                                             d_velocity_boundary_conditions, options);
    std::optional<ArrString> distance_wall_names;
    if (candidate->menter_family && !options.initial_wall_distance)
    {
        auto& wall_names = distance_wall_names.emplace(options.wall_distance_boundaries);
        wall_names.insert(
            wall_names.end(),
            options.wall_options.boundary_names.begin(),
            options.wall_options.boundary_names.end());
        for (const auto& [name, condition] :
             d_velocity_boundary_conditions)
        {
            if (condition.type == BoundaryConditionType::NoSlip)
            {
                wall_names.push_back(name);
            }
        }
        std::sort(wall_names.begin(), wall_names.end());
        wall_names.erase(
            std::unique(wall_names.begin(), wall_names.end()),
            wall_names.end());
    }
    return {std::move(candidate), std::move(configured_velocity_boundary_cache), std::move(distance_wall_names)};
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TurbulenceModel<Pack, MeshType>::accept_configuration(
    PreparedConfiguration prepared, const TurbulenceModelOptions& options,
    const material_type& material, scalar_type reference_density)
{
    auto& candidate = prepared.state;
    if (!candidate)
    {
        d_options = options;
        d_state.reset();
        return;
    }
    auto& configured_velocity_boundary_cache = *prepared.velocity_boundary_cache;
    auto initial_wall_evaluation = candidate->evaluate_wall(
        candidate->k, candidate->wall_velocity,
        configured_velocity_boundary_cache, material, reference_density,
        static_cast<scalar_type>(options.turbulent_prandtl_number));
    collective_detail::collective_local_validation(
        *d_mesh, "Initial turbulence-gradient reconstruction",
        [&]
        {
            auto k_condition = [&](int batch_id, size_t in_batch_id)
            {
                const auto wall = State::wall_boundary_condition(
                    initial_wall_evaluation, batch_id, in_batch_id, true);
                if (wall)
                    return *wall;
                const auto& name = d_mesh->boundary_batch_name(batch_id);
                const auto iter = d_boundary_conditions.turbulent_kinetic_energy.find(name);
                return iter == d_boundary_conditions.turbulent_kinetic_energy.end()
                     ? BoundaryCondition{}
                     : iter->second;
            };
            auto k_value = [&](int batch_id, size_t in_batch_id)
            { return static_cast<scalar_type>(k_condition(batch_id, in_batch_id).value); };
            turbulence_detail::reconstruct_gradient(
                options.gradient_scheme,
                candidate->k, k_condition, k_value,
                candidate->k_gradient, candidate->gradient_cache, candidate->sas ? &candidate->sas->geometry : nullptr);
            if (candidate->menter_family)
            {
                auto secondary_condition = [&](int batch_id, size_t in_batch_id)
                {
                    const auto wall = State::wall_boundary_condition(
                        initial_wall_evaluation, batch_id, in_batch_id, false);
                    if (wall)
                        return *wall;
                    const auto& name = d_mesh->boundary_batch_name(batch_id);
                    const auto iter =
                        d_boundary_conditions.specific_dissipation_rate.find(name);
                    return iter == d_boundary_conditions.specific_dissipation_rate.end()
                         ? BoundaryCondition{}
                         : iter->second;
                };
                auto secondary_value = [&](int batch_id, size_t in_batch_id)
                {
                    return static_cast<scalar_type>(
                        secondary_condition(batch_id, in_batch_id).value);
                };
                turbulence_detail::reconstruct_gradient(
                    options.gradient_scheme,
                    candidate->secondary, secondary_condition,
                    secondary_value,
                    candidate->secondary_gradient,
                    candidate->gradient_cache, candidate->sas ? &candidate->sas->geometry : nullptr);
            }
        });
    candidate->k_gradient.sync_ghosts();
    if (candidate->menter_family)
    {
        candidate->secondary_gradient.sync_ghosts();
    }

    if (is_sst_model(options.model))
    {
        const auto wall_velocity_values =
            candidate->wall_velocity.local_read_view();
        auto initial_boundary_velocity =
            [&](int batch_id, size_t in_batch_id) ->
            typename velocity_field_type::vec_type
        {
            const auto& batch =
                d_mesh->boundary_batches().at(batch_id);
            const auto face_lid =
                batch.face_lids.at(in_batch_id);
            const auto type =
                configured_velocity_boundary_cache.type.at(batch_id);
            if (type == BoundaryConditionType::Slip)
            {
                return turbulence_detail::slip_face_velocity(
                    candidate->wall_velocity, face_lid);
            }
            if (type == BoundaryConditionType::Periodic)
            {
                const auto owner = d_mesh->owner_cell(face_lid);
                return {wall_velocity_values(owner, 0),
                        wall_velocity_values(owner, 1),
                        wall_velocity_values(owner, 2)};
            }
            if (type == BoundaryConditionType::Neumann)
            {
                const auto owner = d_mesh->owner_cell(face_lid);
                return {wall_velocity_values(owner, 0),
                        wall_velocity_values(owner, 1),
                        wall_velocity_values(owner, 2)};
            }
            return configured_velocity_boundary_cache.value
                .at(batch_id)
                .at(in_batch_id);
        };
        collective_detail::collective_local_validation(
            *d_mesh, "Initial SST eddy-viscosity evaluation",
            [&]
            {
                if (&material.dynamic_viscosity.mesh() != d_mesh.get())
                {
                    throw std::invalid_argument(
                        "TurbulenceModel material field mesh mismatch.");
                }
                turbulence_detail::reconstruct_gradient(
                    options.gradient_scheme,
                    candidate->wall_velocity,
                    initial_boundary_velocity,
                    candidate->velocity_gradient,
                    candidate->sas && candidate->sas->slip_gradient ? *candidate->sas->slip_gradient : candidate->gradient_cache,
                    candidate->sas ? &candidate->sas->geometry : nullptr,
                    [&](int batch,size_t){return configured_velocity_boundary_cache.type.at(batch);});
                const auto& closure =
                    std::get<SSTKOmegaEquation>(
                        candidate->closure);
                const auto molecular_viscosity_values =
                    material.dynamic_viscosity.owned_read_view();
                const auto velocity_gradient_values =
                    candidate->velocity_gradient.owned_read_view();
                const auto k_gradient_values =
                    candidate->k_gradient.owned_read_view();
                const auto omega_gradient_values =
                    candidate->secondary_gradient.owned_read_view();
                const auto wall_distance_values =
                    candidate->wall_distance.owned_read_view();
                const auto k_values =
                    candidate->k.owned_read_view();
                const auto omega_values =
                    candidate->secondary.owned_read_view();
                auto turbulent_viscosity_values =
                    candidate->candidate_nu_t.owned_write_view();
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
                            "TurbulenceModel requires finite "
                            "non-negative molecular viscosity.");
                    }

                    real_t rotation_squared{};
                    for (size_t row = 0; row < 3; ++row)
                    {
                        for (size_t column = 0; column < 3;
                             ++column)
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
                    const typename velocity_field_type::vec_type
                        k_gradient{k_gradient_values(cell_lid, 0),
                                   k_gradient_values(cell_lid, 1),
                                   k_gradient_values(cell_lid, 2)};
                    const typename velocity_field_type::vec_type
                        omega_gradient{
                            omega_gradient_values(cell_lid, 0),
                            omega_gradient_values(cell_lid, 1),
                            omega_gradient_values(cell_lid, 2)};
                    const MenterKOmegaInvariants invariants{
                        molecular_viscosity
                            / static_cast<real_t>(reference_density),
                        static_cast<real_t>(
                            wall_distance_values(cell_lid, 0)),
                        static_cast<real_t>(
                            k_gradient.dot(omega_gradient)),
                        std::sqrt(2.0 * rotation_squared)};
                    const auto nu_t =
                        closure.turbulent_kinematic_viscosity(
                            {static_cast<real_t>(
                                 k_values(cell_lid, 0)),
                             static_cast<real_t>(
                                 omega_values(cell_lid, 0))},
                            invariants);
                    if (!std::isfinite(nu_t) || nu_t < 0.0)
                    {
                        throw std::runtime_error(
                            "Initial SST evaluation produced an "
                            "invalid eddy viscosity.");
                    }
                    turbulent_viscosity_values(cell_lid, 0) =
                        static_cast<scalar_type>(nu_t);
                }
            });
        candidate->velocity_gradient.sync_ghosts();
        candidate->candidate_nu_t.sync_ghosts();
    }

    stage_effective_properties(*candidate, candidate->candidate_nu_t, material,
                               reference_density,
                               static_cast<scalar_type>(options.turbulent_prandtl_number));
    auto initial_wall_publication =
        candidate->stage_wall_publication(
            std::move(initial_wall_evaluation));
    State::publish_synced_field(
        candidate->nu_t, candidate->candidate_nu_t);
    commit_effective_properties(*candidate);
    candidate->publish_wall_publication(
        std::move(initial_wall_publication));
    d_wall_velocity_boundary_cache =
        std::move(configured_velocity_boundary_cache);
    d_options = options;
    d_state = std::move(candidate);
}

} // namespace SimpleFluid
