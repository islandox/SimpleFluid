/** @file VariableDensityMomentumEquation.tcc
 * @brief Compiled conservative variable-density momentum closure.
 */
#pragma once

#include "equations/VariableDensityMomentumEquation.hh"

#include "equations/CollectiveValidation.hh"
#include "equations/EquationValidation.hh"
#include "parallel/CollectiveAgreement.hh"
#include "utils/DEBUG_MACROS.h"

#include <Teuchos_CommHelpers.hpp>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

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
    prepare_owned_inputs(input, scratch);
    scratch.force_density.sync_ghosts();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void VariableDensityMomentumEquation<Pack, MeshType>::prepare_owned_inputs(
    const StepInputs& input, ComponentScratch& scratch) const
{
    const auto error = detail::capture_local_failure(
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
            {
                const auto mass_rates = input.mass_flux.owned_read_view();
                for (const auto face : input.mass_flux.owned_face_ids())
                    if (!std::isfinite(mass_rates(input.mass_flux.owned_row(face), 0)))
                        throw std::invalid_argument("Momentum mass flux must be finite.");
            }
            if (input.bidirectional_mass_flux)
            {
                const auto& counterflow = *input.bidirectional_mass_flux;
                same_mesh(counterflow);
                const auto rates = counterflow.owned_read_view();
                for (const auto face : counterflow.owned_face_ids())
                {
                    const auto rate = rates(counterflow.owned_row(face), 0);
                    if (!std::isfinite(rate) || rate < 0 || (rate != 0 && !d_mesh->is_interior_face(face)))
                        throw std::invalid_argument(
                            "Momentum counterflow requires a finite nonnegative interior rate.");
                }
            }
            const auto old_density = input.old_density.owned_read_view();
            const auto density = input.density.owned_read_view();
            const auto viscosity = input.dynamic_viscosity.owned_read_view();
            const auto old_velocity = input.old_velocity.owned_read_view();
            const auto force_density = scratch.force_density.owned_write_view();
            for (size_t c = 0; c < d_mesh->num_owned_cells(); ++c)
            {
                const auto cell = static_cast<local_ordinal_type>(c);
                const auto rho_old = old_density(c, 0), rho = density(c, 0), mu = viscosity(c, 0);
                if (!std::isfinite(rho_old) || rho_old <= 0 || !std::isfinite(rho) || rho <= 0 || !std::isfinite(mu) ||
                    mu < 0)
                    throw std::invalid_argument("Momentum density must be positive and viscosity nonnegative.");
                const vector_type velocity{old_velocity(c, 0), old_velocity(c, 1), old_velocity(c, 2)};
                const auto force = input.force ? input.force(cell) : vector_type{};
                for (size_t axis = 0; axis < 3; ++axis)
                    if (!std::isfinite(velocity.component(axis)) || !std::isfinite(force.component(axis)))
                        throw std::invalid_argument("Momentum velocity and force must be finite.");
                for (size_t axis = 0; axis < 3; ++axis)
                    force_density(c, axis) = force.component(axis);
            }
        });
    // The input checks are local. Agree failures and the extrema of
    // every step control before any rank starts exchanging fields.
    using Control = std::common_type_t<double, scalar_type>;
    const Control dt = error ? 0 : input.time_step;
    const Control selection = int(input.ale != nullptr) | (int(input.bidirectional_mass_flux != nullptr) << 1);
    const Control treatment = static_cast<int>(input.treatment);
    const std::array<Control, 7> local{error ? 1. : 0., dt, -dt, selection, -selection, treatment, -treatment};
    std::array<Control, 7> global{};
    Teuchos::reduceAll(
        *d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, int(local.size()), local.data(), global.data());
    if (global[0])
        detail::throw_collective_failure(
            error, [] { return std::runtime_error("Variable-density momentum inputs failed on another rank."); });
    if (global[1] != -global[2])
        throw std::invalid_argument("Variable-density momentum timestep must agree on every rank.");
    if (global[3] != -global[4])
        throw std::invalid_argument(
            "Variable-density momentum ALE and counterflow selection must agree on every rank.");
    if (global[5] != -global[6])
        throw std::invalid_argument("Variable-density momentum correction policy must agree on every rank.");
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto VariableDensityMomentumEquation<Pack, MeshType>::close_component(
    size_t axis, const StepInputs& input, ComponentScratch& scratch) const -> ClosedComponent
{
    collective_detail::require_uniform_value(*d_mesh, axis, "Variable-density momentum component");
    if (axis >= 3)
        throw std::out_of_range("Variable-density momentum component must be in [0, 2].");

    return close_axis(axis, input, scratch, ComponentMode::Standalone);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto VariableDensityMomentumEquation<Pack, MeshType>::close_axis(
    size_t axis, const StepInputs& input, ComponentScratch& scratch, ComponentMode mode) const -> ClosedComponent
{
    auto closed = detail::collective_stage(
        *d_mesh->owned_cell_map()->getComm(),
        [] { return std::runtime_error("Variable-density momentum component preparation failed on another rank."); },
        [&]
        {
            const auto old_velocity = input.old_velocity.owned_read_view();
            const auto old_component = scratch.old_component.owned_write_view();
            for (size_t c = 0; c < d_mesh->num_owned_cells(); ++c)
                old_component(c, 0) = old_velocity(c, axis);

            if (mode == ComponentMode::SynchronizedSequence)
            {
                // Identical mesh and overlap maps. Copy the caller's
                // current halo without another scalar import per axis.
                const auto history = input.old_velocity.local_read_view();
                const auto local = scratch.old_component.local_write_view();
                for (size_t c = 0; c < local.extent(0); ++c)
                    local(c, 0) = history(c, axis);
            }
            const auto force = mode == ComponentMode::Standalone ? scratch.force_density.local_read_view()
                                                                 : scratch.force_density.owned_read_view();
            return ClosedComponent{.terms = {.history = {scratch.old_component, input.time_step},
                                       .face_fluxes = input.mass_flux,
                                       .coefficients = {input.density, scratch.unit_advection_weight,
                                           input.dynamic_viscosity, &input.old_density},
                                       .sources = {.source =
                                                       [force, axis](local_ordinal_type cell)
                                                   {
                                                       CHECK_BOUNDS(
                                                           cell, 0, static_cast<std::ptrdiff_t>(force.extent(0)));
                                                       return force(cell, axis);
                                                   }}},
                .boundary = {.condition =
                                 [&boundary = input.boundary, axis](int patch, size_t face)
                             {
                                 return boundary ? boundary(patch, face, axis)
                                                 : BoundaryCondition{BoundaryConditionType::Neumann, 0};
                             },
                    .value = [&value = input.boundary_value, axis](int patch, size_t face)
                    { return value ? value(patch, face, axis) : scalar_type{}; }},
                .options = {.correction = {input.treatment, &scratch.old_component}},
                .ale = input.ale,
                .bidirectional_mass_flux = input.bidirectional_mass_flux};
        });
    if (mode != ComponentMode::SynchronizedSequence)
        scratch.old_component.sync_ghosts();
    return closed;
}
} // namespace SimpleFluid
