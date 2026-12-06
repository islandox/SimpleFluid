/** @file VariableDensityMomentumEquation.tcc
 * @brief Compiled conservative variable-density momentum closure.
 */
#pragma once

#include "equations/VariableDensityMomentumEquation.hh"

#include "equations/CollectiveValidation.hh"
#include "equations/EquationValidation.hh"

#include <cmath>
#include <stdexcept>

namespace SimpleFluid
{
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
VariableDensityMomentumEquation<Pack, MeshType>::VariableDensityMomentumEquation(SP<const MeshType> mesh)
    : d_mesh(EquationValidation::require_non_null_mesh(std::move(mesh), "VariableDensityMomentumEquation"))
{
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void VariableDensityMomentumEquation<Pack, MeshType>::prepare_step(
    const StepInputs& input, ComponentScratch& scratch) const
{
    collective_detail::collective_local_validation(*d_mesh, "Variable-density momentum inputs",
        [&]
        {
            if (!std::isfinite(input.time_step) || input.time_step <= 0)
                throw std::invalid_argument("Variable-density momentum requires a positive finite timestep.");

            const auto same_mesh = [&](const auto& field)
            { EquationValidation::require_mesh_match(*d_mesh, field, "VariableDensityMomentumEquation"); };
            same_mesh(input.old_velocity);
            same_mesh(input.old_density);
            same_mesh(input.density);
            same_mesh(input.mass_flux);
            same_mesh(input.dynamic_viscosity);
            same_mesh(scratch.old_component);
            same_mesh(scratch.unit_advection_weight);
            same_mesh(scratch.force_density);
            for (const auto face : input.mass_flux.owned_face_ids())
                if (!std::isfinite(input.mass_flux.value(face)))
                    throw std::invalid_argument("Momentum mass flux must be finite.");
            if (input.bidirectional_mass_flux)
            {
                const auto& counterflow = *input.bidirectional_mass_flux;
                same_mesh(counterflow);
                for (const auto face : counterflow.owned_face_ids())
                {
                    const auto rate = counterflow.value(face);
                    if (!std::isfinite(rate) || rate < 0 || (rate != 0 && !d_mesh->is_interior_face(face)))
                        throw std::invalid_argument(
                            "Momentum counterflow requires a finite nonnegative interior rate.");
                }
            }
            for (size_t c = 0; c < d_mesh->num_owned_cells(); ++c)
            {
                const auto cell = static_cast<local_ordinal_type>(c);
                if (!std::isfinite(input.old_density.value(cell)) || input.old_density.value(cell) <= 0 ||
                    !std::isfinite(input.density.value(cell)) || input.density.value(cell) <= 0 ||
                    !std::isfinite(input.dynamic_viscosity.value(cell)) || input.dynamic_viscosity.value(cell) < 0)
                    throw std::invalid_argument("Momentum density must be positive and viscosity nonnegative.");
                const auto velocity = input.old_velocity.value(cell);
                const auto force = input.force ? input.force(cell) : vector_type{};
                for (size_t axis = 0; axis < 3; ++axis)
                    if (!std::isfinite(velocity.component(axis)) || !std::isfinite(force.component(axis)))
                        throw std::invalid_argument("Momentum velocity and force must be finite.");
                scratch.force_density.set_owned_value(cell, force);
            }
        });
    collective_detail::require_uniform_value(*d_mesh, input.time_step, "Variable-density momentum timestep");
    collective_detail::require_uniform_value(*d_mesh,
        int(input.ale != nullptr) | (int(input.bidirectional_mass_flux != nullptr) << 1),
        "Variable-density momentum ALE and counterflow selection");
    collective_detail::require_uniform_value(
        *d_mesh, int(input.treatment), "Variable-density momentum correction policy");
    scratch.force_density.sync_ghosts();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto VariableDensityMomentumEquation<Pack, MeshType>::close_component(
    size_t axis, const StepInputs& input, ComponentScratch& scratch) const -> ClosedComponent
{
    collective_detail::require_uniform_value(*d_mesh, axis, "Variable-density momentum component");
    if (axis >= 3)
        throw std::out_of_range("Variable-density momentum component must be in [0, 2].");

    for (size_t c = 0; c < d_mesh->num_owned_cells(); ++c)
    {
        const auto cell = static_cast<local_ordinal_type>(c);
        scratch.old_component.set_owned_value(cell, input.old_velocity.value(cell).component(axis));
    }
    scratch.old_component.sync_ghosts();
    return {
        .terms = {.history = {scratch.old_component, input.time_step},
            .face_fluxes = input.mass_flux,
            .coefficients = {input.density, scratch.unit_advection_weight, input.dynamic_viscosity, &input.old_density},
            .sources = {.source = [&force = scratch.force_density, axis](local_ordinal_type cell)
                        { return force.local_value(cell).component(axis); }}},
        .boundary = {.condition = [&boundary = input.boundary, axis](int patch, size_t face)
            {
                return boundary ? boundary(patch, face, axis) : BoundaryCondition{BoundaryConditionType::Neumann, 0};
            },
            .value = [&value = input.boundary_value, axis](int patch, size_t face)
            { return value ? value(patch, face, axis) : scalar_type{}; }},
        .options = {.correction = {input.treatment, &scratch.old_component}},
        .ale = input.ale,
        .bidirectional_mass_flux = input.bidirectional_mass_flux};
}
} // namespace SimpleFluid
