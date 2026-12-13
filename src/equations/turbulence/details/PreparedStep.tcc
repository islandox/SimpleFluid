/** @file PreparedStep.tcc
 * @brief Validate the projected flow, prepare scalar transports and publish accepted turbulence fields.
 */

#include "FVM/VectorLaplacian.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/turbulence/details/TurbulenceState.hh"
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
auto TurbulenceModel<Pack, MeshType>::StepInputs::validate(TurbulenceModel& model) const -> State&
{
    collective_detail::require_uniform_value(*model.d_mesh, model.enabled() ? 1 : 0, "Turbulence enabled state");
    auto& state = model.require_state();
    model.validate_time_mode(physical_time);
    collective_detail::require_uniform_value(
        *model.d_mesh, static_cast<int>(model.d_options.model), "Active turbulence model type");
    collective_detail::require_uniform_value(
        *model.d_mesh, static_cast<int>(treatment), "Turbulence non-orthogonal treatment");
    collective_detail::require_uniform_value(*model.d_mesh, static_cast<real_t>(time_step), "Turbulence time step");
    collective_detail::require_uniform_value(
        *model.d_mesh, static_cast<real_t>(reference_density), "Turbulence reference density");
    if (state.sas)
        collective_detail::collective_local_validation(*model.d_mesh, "SAS fixed geometry and physical timestep",
            [&]
            {
                state.sas->geometry.require_mesh(*model.d_mesh);
                turbulence_detail::require_positive(time_step, "SAS physical timestep");
            });
    const auto direct_buoyancy = model.d_options.buoyancy_model == TurbulenceBuoyancyModel::OpenFOAMBoussinesq;
    collective_detail::require_uniform_value(
        *model.d_mesh, buoyancy_context != nullptr ? 1 : 0, "Turbulence buoyancy-context presence");
    if (direct_buoyancy && buoyancy_context != nullptr)
    {
        collective_detail::require_uniform_value(
            *model.d_mesh, static_cast<real_t>(buoyancy_context->thermal_expansion), "Turbulence thermal expansion");
        collective_detail::require_uniform_value(
            *model.d_mesh, static_cast<real_t>(buoyancy_context->gravity.x), "Turbulence gravity x");
        collective_detail::require_uniform_value(
            *model.d_mesh, static_cast<real_t>(buoyancy_context->gravity.y), "Turbulence gravity y");
        collective_detail::require_uniform_value(
            *model.d_mesh, static_cast<real_t>(buoyancy_context->gravity.z), "Turbulence gravity z");
        collective_detail::require_uniform_value(
            *model.d_mesh, buoyancy_context->density_feedback_enabled ? 1 : 0, "Turbulence density-feedback mode");
    }
    collective_detail::collective_local_validation(*model.d_mesh, "Turbulence advance input validation",
        [&]
        {
            if (state.sas)
                for (const auto& [batch, faces] : model.d_mesh->boundary_batches())
                {
                    const auto configured =
                        model.d_velocity_boundary_conditions.find(model.d_mesh->boundary_batch_name(batch));
                    const bool slip = configured != model.d_velocity_boundary_conditions.end() &&
                                      configured->second.type == BoundaryConditionType::Slip;
                    if (slip != (velocity_boundary_cache.type.at(batch) == BoundaryConditionType::Slip))
                        throw std::invalid_argument("Changing SAS slip boundary membership requires reconfiguration.");
                }
            if (&velocity.mesh() != model.d_mesh.get() || &projected_face_fluxes.mesh() != model.d_mesh.get() ||
                velocity_boundary_cache.mesh.get() != model.d_mesh.get())
            {
                throw std::invalid_argument("TurbulenceModel advance inputs must use the model mesh.");
            }
            if (!std::isfinite(reference_density) || reference_density <= scalar_type{})
            {
                throw std::invalid_argument("TurbulenceModel requires a positive finite reference "
                                            "density.");
            }
            if (&material.dynamic_viscosity.mesh() != model.d_mesh.get())
            {
                throw std::invalid_argument("TurbulenceModel material field mesh mismatch.");
            }
            if (direct_buoyancy)
            {
                if (buoyancy_context == nullptr)
                {
                    throw std::invalid_argument("OpenFOAMBoussinesq turbulence production requires "
                                                "a buoyancy context.");
                }
                const auto& context = *buoyancy_context;
                const auto finite_vector = std::isfinite(context.gravity.x) && std::isfinite(context.gravity.y) &&
                                           std::isfinite(context.gravity.z);
                if (!finite_vector || !std::isfinite(context.thermal_expansion) ||
                    context.thermal_expansion < scalar_type{})
                {
                    throw std::invalid_argument("Turbulence buoyancy requires finite gravity and a "
                                                "finite non-negative thermal expansion.");
                }
                if (context.density_feedback_enabled)
                {
                    if (&material.density.mesh() != model.d_mesh.get())
                    {
                        throw std::invalid_argument("Turbulence buoyancy density field mesh "
                                                    "mismatch.");
                    }
                }
                else if (context.temperature == nullptr || context.temperature_boundary_conditions == nullptr ||
                         &context.temperature->mesh() != model.d_mesh.get())
                {
                    throw std::invalid_argument("Temperature-based turbulence buoyancy requires a "
                                                "temperature field and boundary map on the model "
                                                "mesh.");
                }
            }
        });
    return state;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::prepare_step(StepInputs inputs) -> PreparedStep
{
    const auto& [velocity, projected_face_fluxes, velocity_boundary_cache, time_step, material, reference_density,
        treatment, buoyancy_context, physical_time] = inputs;
    auto& state = inputs.validate(*this);
    const auto direct_buoyancy = d_options.buoyancy_model == TurbulenceBuoyancyModel::OpenFOAMBoussinesq;

    // The additional stencil imports current owned velocity into existing candidate storage.
    // Ordinary SST retains its established caller-owned synchronization contract.
    if (state.sas)
    {
        state.candidate_wall_velocity.owned_data().update(scalar_type{1}, velocity.owned_data(), scalar_type{});
        state.candidate_wall_velocity.sync_ghosts();
    }
    const auto& derivative_velocity = state.sas ? state.candidate_wall_velocity : velocity;
    const auto velocity_local_values = derivative_velocity.local_read_view();
    auto boundary_velocity = [&](int batch_id, size_t in_batch_id) -> typename velocity_field_type::vec_type
    {
        const auto& batch = d_mesh->boundary_batches().at(batch_id);
        const auto face_lid = batch.face_lids.at(in_batch_id);
        const auto type = velocity_boundary_cache.type.at(batch_id);
        if (type == BoundaryConditionType::Slip)
        {
            return turbulence_detail::slip_face_velocity(velocity, face_lid);
        }
        if (type == BoundaryConditionType::Periodic)
        {
            const auto owner = d_mesh->owner_cell(face_lid);
            return {velocity_local_values(owner, 0), velocity_local_values(owner, 1), velocity_local_values(owner, 2)};
        }
        if (type == BoundaryConditionType::Neumann)
        {
            const auto owner = d_mesh->owner_cell(face_lid);
            const typename velocity_field_type::vec_type owner_value{
                velocity_local_values(owner, 0), velocity_local_values(owner, 1), velocity_local_values(owner, 2)};
            const auto name = d_mesh->boundary_batch_name(batch_id);
            const auto condition = d_velocity_boundary_conditions.find(name);
            if (condition == d_velocity_boundary_conditions.end())
            {
                return owner_value;
            }
            const auto distance = FVM::detail::boundary_normal_distance(*d_mesh, face_lid, owner);
            const typename velocity_field_type::vec_type derivative{static_cast<scalar_type>(condition->second.value.x),
                static_cast<scalar_type>(condition->second.value.y),
                static_cast<scalar_type>(condition->second.value.z)};
            return owner_value + derivative * static_cast<scalar_type>(distance);
        }
        return velocity_boundary_cache.value.at(batch_id).at(in_batch_id);
    };
    PreparedStep step{*this, inputs, velocity_boundary_cache,
        state.evaluate_wall(state.k, velocity, velocity_boundary_cache, material, reference_density,
            static_cast<scalar_type>(d_options.turbulent_prandtl_number), &state.wall_evaluation)};
    collective_detail::collective_local_validation(*d_mesh, "Turbulence gradient reconstruction",
        [&]
        {
            turbulence_detail::reconstruct_gradient(d_options.gradient_scheme, derivative_velocity, boundary_velocity,
                state.candidate_velocity_gradient,
                state.sas && state.sas->slip_gradient ? *state.sas->slip_gradient : state.gradient_cache,
                state.sas ? &state.sas->geometry : nullptr,
                [&](int batch, size_t) { return velocity_boundary_cache.type.at(batch); });
            step.reconstruct_scalar_gradients(state.k, state.secondary, state.candidate_k_gradient,
                state.candidate_secondary_gradient, step.wall_evaluation);
            if (direct_buoyancy)
            {
                if (buoyancy_context->density_feedback_enabled)
                {
                    turbulence_detail::reconstruct_gradient(d_options.gradient_scheme, material.density,
                        state.buoyancy_gradient, state.gradient_cache, state.sas ? &state.sas->geometry : nullptr);
                }
                else
                {
                    turbulence_detail::reconstruct_gradient(d_options.gradient_scheme, *buoyancy_context->temperature,
                        *buoyancy_context->temperature_boundary_conditions, state.buoyancy_gradient,
                        state.gradient_cache, state.sas ? &state.sas->geometry : nullptr);
                }
            }
        });
    state.candidate_velocity_gradient.sync_ghosts();
    step.sync_scalar_gradients(state.candidate_k_gradient, state.candidate_secondary_gradient);
    if (direct_buoyancy)
    {
        state.buoyancy_gradient.sync_ghosts();
    }

    if (state.sas)
        collective_detail::collective_local_validation(*d_mesh, "SAS vector Laplacian",
            [&]
            {
                FVM::unit_vector_laplacian(derivative_velocity, state.candidate_velocity_gradient, state.sas->laplacian,
                    state.sas->geometry, boundary_velocity,
                    [&](int batch, size_t) { return velocity_boundary_cache.type.at(batch); });
            });
    step.evaluate_closure(state.k, state.secondary, state.candidate_k_gradient, state.candidate_secondary_gradient,
        step.wall_evaluation, true);
    return step;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TurbulenceModel<Pack, MeshType>::PreparedStep::reconstruct_scalar_gradients(const field_type& k_field,
    const field_type& secondary_field, velocity_field_type& k_gradient, velocity_field_type& secondary_gradient,
    const typename State::wall_evaluation_type& wall_evaluation) const
{
    const auto& d_mesh = model.d_mesh;
    const auto& d_options = model.d_options;
    const auto& d_boundary_conditions = model.d_boundary_conditions;
    auto& state = model.require_state();
    auto k_condition = [&](int batch_id, size_t in_batch_id)
    {
        const auto wall = State::wall_boundary_condition(wall_evaluation, batch_id, in_batch_id, true);
        if (wall)
            return *wall;
        const auto& name = d_mesh->boundary_batch_name(batch_id);
        const auto iter = d_boundary_conditions.turbulent_kinetic_energy.find(name);
        return iter == d_boundary_conditions.turbulent_kinetic_energy.end() ? BoundaryCondition{} : iter->second;
    };
    auto k_value = [&](int batch_id, size_t in_batch_id)
    { return static_cast<scalar_type>(k_condition(batch_id, in_batch_id).value); };
    turbulence_detail::reconstruct_gradient(d_options.gradient_scheme, k_field, k_condition, k_value, k_gradient,
        state.gradient_cache, state.sas ? &state.sas->geometry : nullptr);
    if (state.menter_family)
    {
        auto secondary_condition = [&](int batch_id, size_t in_batch_id)
        {
            const auto wall = State::wall_boundary_condition(wall_evaluation, batch_id, in_batch_id, false);
            if (wall)
                return *wall;
            const auto& name = d_mesh->boundary_batch_name(batch_id);
            const auto iter = d_boundary_conditions.specific_dissipation_rate.find(name);
            return iter == d_boundary_conditions.specific_dissipation_rate.end() ? BoundaryCondition{} : iter->second;
        };
        auto secondary_value = [&](int batch_id, size_t in_batch_id)
        { return static_cast<scalar_type>(secondary_condition(batch_id, in_batch_id).value); };
        turbulence_detail::reconstruct_gradient(d_options.gradient_scheme, secondary_field, secondary_condition,
            secondary_value, secondary_gradient, state.gradient_cache, state.sas ? &state.sas->geometry : nullptr);
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TurbulenceModel<Pack, MeshType>::PreparedStep::sync_scalar_gradients(
    velocity_field_type& k_gradient, velocity_field_type& secondary_gradient) const
{
    const auto& state = model.require_state();
    k_gradient.sync_ghosts();
    if (state.menter_family)
    {
        secondary_gradient.sync_ghosts();
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::PreparedStep::scalar_transport(bool kinetic_energy) -> ScalarTransport
{
    auto& state = model.require_state();
    const auto& options = model.d_options;
    const auto floor = static_cast<scalar_type>(kinetic_energy         ? options.min_turbulent_kinetic_energy
                                                : state.epsilon_family ? options.min_dissipation_rate
                                                                       : options.min_specific_dissipation_rate);
    const auto source =
        (kinetic_energy ? state.candidate_k_source : state.candidate_secondary_source).owned_read_view();
    const auto sink = (kinetic_energy ? state.candidate_k_sink : state.candidate_secondary_sink).owned_read_view();
    typename equation_type::boundary_overrides_type wall;
    wall.boundary_condition = [this, kinetic_energy](int batch, size_t in_batch)
    { return State::wall_boundary_condition(wall_evaluation, batch, in_batch, kinetic_energy); };
    wall.boundary_value = [condition = wall.boundary_condition](
                              int batch, size_t in_batch) -> std::optional<scalar_type>
    {
        const auto value = condition(batch, in_batch);
        if (value && value->type == BoundaryConditionType::Dirichlet)
            return static_cast<scalar_type>(value->value);
        return std::nullopt;
    };
    wall.boundary_diffusivity = State::boundary_scalar_diffusivity(wall_evaluation);
    wall.allow_zero_dirichlet =
        kinetic_energy && (options.wall_treatment == TurbulenceWallTreatmentType::ResolvedLowReSST ||
                              options.wall_treatment == TurbulenceWallTreatmentType::ResolvedLowReKEpsilon);
    if (!kinetic_energy)
        wall.fixed_cell_value = [this, floor](local_ordinal_type cell)
        {
            auto value = State::wall_secondary_constraint(wall_evaluation, cell);
            if (value)
                *value = std::max(*value, floor);
            return value;
        };

    return {kinetic_energy ? state.k_equation : state.secondary_equation, kinetic_energy ? state.k : state.secondary,
        kinetic_energy ? state.k_diffusivity : state.secondary_diffusivity,
        kinetic_energy ? state.candidate_k : state.candidate_secondary, [source](local_ordinal_type cell)
        { return source(cell, 0); }, [sink](local_ordinal_type cell) { return sink(cell, 0); }, floor, std::move(wall)};
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TurbulenceModel<Pack, MeshType>::PreparedStep::publish_diagnostics()
{
    auto& state = model.require_state();
    const auto& d_options = model.d_options;
    const auto& material = inputs.material;
    const auto reference_density = inputs.reference_density;
    if (state.sas)
    {
        state.sas->statistics = state.sas->candidate_statistics;
        for (size_t i = 0; i < state.sas->fields.size(); ++i)
            if (state.sas->fields[i])
                State::publish_synced_field(*state.sas->fields[i], *state.sas->candidate_fields[i]);
    }
    State::publish_synced_field(state.nu_t, state.candidate_nu_t);
    State::publish_synced_field(state.k_gradient, state.candidate_k_gradient);
    State::publish_synced_field(state.secondary_gradient, state.candidate_secondary_gradient);
    State::publish_synced_field(state.velocity_gradient, state.candidate_velocity_gradient);
    State::publish_synced_field(state.buoyancy_production, state.candidate_buoyancy_production);
    model.stage_effective_properties(
        state, state.nu_t, material, reference_density, static_cast<scalar_type>(d_options.turbulent_prandtl_number));
    model.commit_effective_properties(state);
    state.publish_sources();
    auto wall = state.stage_wall_publication(std::move(wall_evaluation));
    state.publish_wall_publication(std::move(wall));
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TurbulenceModel<Pack, MeshType>::PreparedStep::accept()
{
    auto& state = model.require_state();
    const auto& d_mesh = model.d_mesh;
    const auto& d_options = model.d_options;
    const auto& velocity = inputs.velocity;
    const auto& velocity_boundary_cache = inputs.velocity_boundary_cache;
    const auto& material = inputs.material;
    const auto reference_density = inputs.reference_density;
    const auto& derivative_velocity = state.sas ? state.candidate_wall_velocity : velocity;
    auto candidate_wall_evaluation = state.evaluate_wall(state.candidate_k, velocity, velocity_boundary_cache, material,
        reference_density, static_cast<scalar_type>(d_options.turbulent_prandtl_number), &state.wall_evaluation);
    auto candidate_wall_publication = state.stage_wall_publication(std::move(candidate_wall_evaluation));

    collective_detail::collective_local_validation(*d_mesh, "Turbulence candidate-gradient reconstruction",
        [&]
        {
            reconstruct_scalar_gradients(state.candidate_k, state.candidate_secondary, state.candidate_k_gradient,
                state.candidate_secondary_gradient, candidate_wall_publication.evaluation);
        });
    sync_scalar_gradients(state.candidate_k_gradient, state.candidate_secondary_gradient);
    evaluate_closure(state.candidate_k, state.candidate_secondary, state.candidate_k_gradient,
        state.candidate_secondary_gradient, candidate_wall_publication.evaluation, false);
    model.stage_effective_properties(state, state.candidate_nu_t, material, reference_density,
        static_cast<scalar_type>(d_options.turbulent_prandtl_number));
    state.candidate_wall_velocity.owned_data().update(scalar_type{1}, velocity.owned_data(), scalar_type{0});
    state.candidate_wall_velocity.overlap_data().update(
        scalar_type{1}, derivative_velocity.overlap_data(), scalar_type{0});

    const auto& k_clipping = state.k_equation.local_clipping_statistics();
    const auto& secondary_clipping = state.secondary_equation.local_clipping_statistics();
    state.clipping_by_field = {k_clipping, secondary_clipping};
    state.clipping = {k_clipping.count + secondary_clipping.count,
        std::max(k_clipping.max_correction, secondary_clipping.max_correction),
        k_clipping.volume_integral + secondary_clipping.volume_integral};
    // Publish only after both solves and all derived-field validation pass.
    if (state.sas)
    {
        for (size_t i = 0; i < state.sas->fields.size(); ++i)
            if (state.sas->fields[i])
                State::publish_synced_field(*state.sas->fields[i], *state.sas->candidate_fields[i]);
        state.sas->statistics = state.sas->candidate_statistics;
    }
    State::publish_synced_field(state.k, state.candidate_k);
    State::publish_synced_field(state.secondary, state.candidate_secondary);
    State::publish_synced_field(state.nu_t, state.candidate_nu_t);
    State::publish_synced_field(state.buoyancy_production, state.candidate_buoyancy_production);
    State::publish_synced_field(state.k_gradient, state.candidate_k_gradient);
    if (state.menter_family)
    {
        State::publish_synced_field(state.secondary_gradient, state.candidate_secondary_gradient);
    }
    State::publish_synced_field(state.velocity_gradient, state.candidate_velocity_gradient);
    model.commit_effective_properties(state);
    state.publish_sources();
    State::publish_synced_field(state.wall_velocity, state.candidate_wall_velocity);
    state.publish_wall_publication(std::move(candidate_wall_publication));
    model.d_wall_velocity_boundary_cache = std::move(accepted_velocity_boundary_cache);
}

} // namespace SimpleFluid
