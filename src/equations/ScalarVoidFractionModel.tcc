/**
 * @file ScalarVoidFractionModel.tcc
 * @brief  Compiled template implementations.
 */
#pragma once

#include "geometry/MeshConcepts.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/ScalarVoidFractionModel.hh"

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto ScalarVoidFractionModel<Pack, MeshType>::bounded_collapse_rate(
    local_ordinal_type cell_lid,
    scalar_type time_step) const -> scalar_type
{
    if (!std::isfinite(time_step) || time_step <= scalar_type{})
    {
        throw std::invalid_argument(
            "Scalar void collapse requires a positive finite timestep.");
    }
    if (!std::isfinite(d_options.alpha_collapse_time))
    {
        return scalar_type{};
    }
    const auto alpha = d_alpha_g.value(cell_lid);
    const auto available_alpha = std::max(
        alpha - d_options.alpha_min, scalar_type{});
    return std::min(
        alpha / d_options.alpha_collapse_time,
        available_alpha / time_step);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto ScalarVoidFractionModel<Pack, MeshType>::snapshot() const -> StateSnapshot
{
    StateSnapshot result;
    result.d_owner = this;
    result.d_alpha_g.resize(d_mesh->num_owned_cells());
    result.d_alpha_l.resize(d_mesh->num_owned_cells());
    result.d_source.resize(d_mesh->num_owned_cells());
    for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<local_ordinal_type>(owned);
        result.d_alpha_g[owned] = d_alpha_g.value(cell);
        result.d_alpha_l[owned] = d_alpha_l.value(cell);
        result.d_source[owned] = d_source_alpha_total.value(cell);
    }
    return result;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ScalarVoidFractionModel<Pack, MeshType>::restore(const StateSnapshot& snapshot)
{
    const int local_invalid = snapshot.d_owner != this ||
                              snapshot.d_alpha_g.size() != d_mesh->num_owned_cells() ||
                              snapshot.d_alpha_l.size() != d_mesh->num_owned_cells() ||
                              snapshot.d_source.size() != d_mesh->num_owned_cells();
    if (global_max(local_invalid) != 0)
    {
        throw std::invalid_argument("ScalarVoidFractionModel snapshot is foreign or incompatible.");
    }
    for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<local_ordinal_type>(owned);
        d_alpha_g.set_owned_value(cell, snapshot.d_alpha_g[owned]);
        d_alpha_l.set_owned_value(cell, snapshot.d_alpha_l[owned]);
        d_source_alpha_total.set_owned_value(cell, snapshot.d_source[owned]);
    }
    sync_fields();
    ++d_restore_generation;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ScalarVoidFractionModel<Pack, MeshType>::initialize_from(const field_type& alpha_g)
{
    check_source(&alpha_g, "alpha_g");
    for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid =
            static_cast<local_ordinal_type>(owned);
        const auto alpha = std::clamp(
            alpha_g.value(cell_lid),
            d_options.alpha_min,
            d_options.alpha_max);
        d_alpha_g.set_owned_value(cell_lid, alpha);
        d_alpha_l.set_owned_value(cell_lid, scalar_type{1} - alpha);
        d_source_alpha_total.set_owned_value(
            cell_lid, scalar_type{});
    }
    sync_fields();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
ScalarVoidFractionModel<Pack, MeshType>::ExplicitCandidate::ExplicitCandidate(const SP<const mesh_type>& mesh)
    : alpha_g(mesh, "alpha_g_trial"), alpha_l(mesh, "alpha_l_trial"), realized_source(mesh, "S_alpha_total_trial")
{
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ScalarVoidFractionModel<Pack, MeshType>::close_explicit(scalar_type time_step,
    const field_type* source_alpha_reaction, const field_type* source_alpha_boil, ExplicitCandidate& candidate) const
{
    if (global_max(!std::isfinite(time_step) || time_step <= scalar_type{}) != 0)
        throw std::invalid_argument("Scalar void update requires a positive finite time step.");

    collective_detail::require_uniform_value(*d_mesh, time_step, "Scalar void time step");
    collective_detail::require_uniform_value(*d_mesh,
        static_cast<int>(source_alpha_reaction != nullptr) + 2 * static_cast<int>(source_alpha_boil != nullptr),
        "Scalar void source selection");
    collective_detail::require_uniform_value(*d_mesh, d_options.alpha_diffusivity, "Scalar void diffusivity");
    check_source(source_alpha_reaction, "reacting alpha source");
    check_source(source_alpha_boil, "boiling alpha source");
    const auto aliases_output = [&](const field_type* source)
    {
        return source == &d_alpha_g || source == &d_alpha_l || source == &d_source_alpha_total;
    };
    if (global_max(aliases_output(source_alpha_reaction) || aliases_output(source_alpha_boil)) != 0)
        throw std::invalid_argument("Scalar void sources cannot alias accepted outputs.");

    int local_nonfinite = 0;
    for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<local_ordinal_type>(owned);
        const auto old_alpha = d_alpha_g.value(cell);
        scalar_type raw_rate{};
        if (source_alpha_reaction)
        {
            const auto rate = source_alpha_reaction->value(cell);
            local_nonfinite |= !std::isfinite(rate);
            raw_rate += rate;
        }
        if (source_alpha_boil)
        {
            const auto rate = source_alpha_boil->value(cell);
            local_nonfinite |= !std::isfinite(rate);
            raw_rate += rate;
        }
        raw_rate -= bounded_collapse_rate(cell, time_step);
        const auto new_alpha = std::clamp(old_alpha + time_step * raw_rate, d_options.alpha_min, d_options.alpha_max);
        const auto realized_source = (new_alpha - old_alpha) / time_step;
        local_nonfinite |= !std::isfinite(new_alpha) || !std::isfinite(realized_source);
        candidate.alpha_g.set_owned_value(cell, new_alpha);
        candidate.alpha_l.set_owned_value(cell, scalar_type{1} - new_alpha);
        candidate.realized_source.set_owned_value(cell, realized_source);
    }
    if (global_max(local_nonfinite) != 0)
        throw std::runtime_error("Scalar void update produced a non-finite candidate or source.");
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ScalarVoidFractionModel<Pack, MeshType>::mirror(
    const field_type& alpha_g,
    scalar_type time_step)
{
    if (!std::isfinite(time_step) || time_step <= scalar_type{})
    {
        throw std::invalid_argument(
            "Scalar void mirror requires a positive finite timestep.");
    }
    check_source(&alpha_g, "alpha_g");
    for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid =
            static_cast<local_ordinal_type>(owned);
        const auto old_alpha = d_alpha_g.value(cell_lid);
        const auto alpha = std::clamp(
            alpha_g.value(cell_lid),
            d_options.alpha_min,
            d_options.alpha_max);
        d_alpha_g.set_owned_value(cell_lid, alpha);
        d_alpha_l.set_owned_value(cell_lid, scalar_type{1} - alpha);
        d_source_alpha_total.set_owned_value(
            cell_lid, (alpha - old_alpha) / time_step);
    }
    sync_fields();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto ScalarVoidFractionModel<Pack, MeshType>::close_diffusion(scalar_type time_step, const ExplicitCandidate& candidate,
    const face_flux_field_type& zero_flux, const field_type& unit_weight, field_type& diffusivity) const
    -> DiffusionRequest
{
    diffusivity.put_scalar(static_cast<scalar_type>(d_options.alpha_diffusivity));
    return {
        .terms = {.history = {candidate.alpha_g, time_step},
            .face_fluxes = zero_flux,
            .coefficients = {unit_weight, unit_weight, diffusivity},
            .sources = {.source = [](local_ordinal_type) { return scalar_type{}; }}},
        .boundary = {.condition = [](int, size_t) { return BoundaryCondition{BoundaryConditionType::Neumann, 0.0}; },
            .value = [](int, size_t) { return scalar_type{}; }},
        .options = {.correction = {FVM::NonOrthogonalTreatment::Explicit, nullptr}}
    };
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ScalarVoidFractionModel<Pack, MeshType>::accept_diffusion(const field_type& solution,
    scalar_type bound_tolerance, ExplicitCandidate& candidate) const
{
    int local_nonfinite = 0;
    int local_bounds_violation = 0;
    const auto minimum = static_cast<scalar_type>(d_options.alpha_min);
    const auto maximum = static_cast<scalar_type>(d_options.alpha_max);
    for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<local_ordinal_type>(owned);
        const auto solved_alpha = solution.value(cell);
        local_nonfinite |= !std::isfinite(solved_alpha);
        local_bounds_violation |= solved_alpha < minimum - bound_tolerance || solved_alpha > maximum + bound_tolerance;
        const auto alpha = std::clamp(solved_alpha, minimum, maximum);
        candidate.alpha_g.set_owned_value(cell, alpha);
        candidate.alpha_l.set_owned_value(cell, scalar_type{1} - alpha);
    }
    if (global_max(local_nonfinite) != 0)
        throw std::runtime_error("Scalar void diffusion produced a non-finite value.");
    if (global_max(local_bounds_violation) != 0)
        throw std::runtime_error("Scalar void diffusion violated configured bounds.");
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ScalarVoidFractionModel<Pack, MeshType>::commit_step(ExplicitCandidate& candidate)
{
    candidate.alpha_g.sync_ghosts();
    candidate.alpha_l.sync_ghosts();
    candidate.realized_source.sync_ghosts();
    const auto publish = [](field_type& target, const field_type& trial)
    {
        target.owned_data().update(scalar_type{1}, trial.owned_data(), scalar_type{});
        target.overlap_data().update(scalar_type{1}, trial.overlap_data(), scalar_type{});
    };
    publish(d_alpha_g, candidate.alpha_g);
    publish(d_alpha_l, candidate.alpha_l);
    publish(d_source_alpha_total, candidate.realized_source);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
int ScalarVoidFractionModel<Pack, MeshType>::global_max(int local_value) const
{
    int maximum = 0;
    Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_value, &maximum);
    return maximum;
}

} // namespace SimpleFluid
