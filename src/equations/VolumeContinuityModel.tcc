/**
 * @file VolumeContinuityModel.tcc
 * @brief  Compiled template implementations.
 */
#pragma once

#include "geometry/MeshConcepts.hh"
#include "equations/VolumeContinuityModel.hh"
#include "geometry/GeometryExecutionGuard.hh"

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto VolumeContinuityModel<Pack, MeshType>::preview(const Inputs& inputs, std::uint64_t generation) const -> Trial
{
    inputs.ale.validate(*d_mesh);
    collective_detail::collective_local_validation(*d_mesh, "VolumeContinuityModel input validation",
        [&]
        {
            if (inputs.carrier_relative_flux.mesh_ptr().get() != d_mesh.get() ||
                (inputs.carrier_material_volume_flux != nullptr &&
                    inputs.carrier_material_volume_flux->mesh_ptr().get() != d_mesh.get()) ||
                (inputs.bubble_slip_volume_flux != nullptr &&
                    inputs.bubble_slip_volume_flux->mesh_ptr().get() != d_mesh.get()))
            {
                throw std::invalid_argument("VolumeContinuityModel flux fields must use its exact mesh handle.");
            }
            if (inputs.old_material_volume.size() != d_mesh->num_local_cells() ||
                inputs.new_material_volume.size() != d_mesh->num_local_cells() ||
                (!inputs.carrier_material_fraction.empty() &&
                    inputs.carrier_material_fraction.size() != d_mesh->num_local_cells()) ||
                (!inputs.previous_target.empty() && inputs.previous_target.size() != d_mesh->num_owned_cells()))
            {
                throw std::invalid_argument("VolumeContinuityModel material volumes must use local-cell order and "
                                            "previous targets owned order.");
            }
            for (const auto value : inputs.previous_target)
            {
                if (!std::isfinite(value))
                    throw std::invalid_argument("VolumeContinuityModel previous targets must be finite.");
            }
            const scalar_type scalar_inputs[]{inputs.old_pool_volume, inputs.new_pool_volume,
                inputs.bubble_escape_volume_rate, inputs.other_outflow_volume_rate};
            for (const auto value : scalar_inputs)
            {
                if (!std::isfinite(value) || value < scalar_type{})
                {
                    throw std::invalid_argument(
                        "VolumeContinuityModel requires finite non-negative pool volumes and outflow rates.");
                }
            }
            if (!std::isfinite(inputs.mesh_volume_correction_rate))
            {
                throw std::invalid_argument("VolumeContinuityModel mesh-volume correction must be finite.");
            }
        });

    // Empty ranks have no span entries with which to express optional presence.
    // Only ranks with applicable rows select the mode; empty ranks are neutral.
    const auto communicator = d_mesh->owned_cell_map()->getComm();
    const bool local_has_carrier_fraction = !inputs.carrier_material_fraction.empty();
    const bool local_has_previous_target = !inputs.previous_target.empty();
    const std::array<int, 4> local_modes{
        d_mesh->num_local_cells() != 0 && local_has_carrier_fraction ? 1 : 0,
        d_mesh->num_local_cells() != 0 && !local_has_carrier_fraction ? 1 : 0,
        d_mesh->num_owned_cells() != 0 && local_has_previous_target ? 1 : 0,
        d_mesh->num_owned_cells() != 0 && !local_has_previous_target ? 1 : 0};
    std::array<int, 4> global_modes{};
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, static_cast<int>(local_modes.size()),
        local_modes.data(), global_modes.data());
    const std::array<unsigned long long, 3> local_ull{
        static_cast<unsigned long long>(inputs.carrier_material_volume_flux != nullptr),
        static_cast<unsigned long long>(inputs.bubble_slip_volume_flux != nullptr),
        static_cast<unsigned long long>(generation)};
    std::array<unsigned long long, 3> min_ull{}, max_ull{};
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, static_cast<int>(local_ull.size()),
        local_ull.data(), min_ull.data());
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, static_cast<int>(local_ull.size()),
        local_ull.data(), max_ull.data());
    const std::array<scalar_type, 7> local_uniform_scalars{inputs.old_pool_volume, inputs.new_pool_volume,
        inputs.bubble_escape_volume_rate, inputs.other_outflow_volume_rate, inputs.mesh_volume_correction_rate,
        d_volume_absolute_tolerance, d_relative_tolerance};
    std::array<scalar_type, 7> min_uniform_scalars{}, max_uniform_scalars{};
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, static_cast<int>(local_uniform_scalars.size()),
        local_uniform_scalars.data(), min_uniform_scalars.data());
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, static_cast<int>(local_uniform_scalars.size()),
        local_uniform_scalars.data(), max_uniform_scalars.data());
    if (global_modes[0] != 0 && global_modes[1] != 0)
        throw std::invalid_argument(
            "VolumeContinuityModel carrier-material-fraction selection must agree on ranks with applicable cell rows.");
    const bool has_carrier_material_fraction = global_modes[0] != 0;
    if (min_ull[0] != max_ull[0])
        throw std::invalid_argument("VolumeContinuityModel exact carrier-flux selection must agree on every rank.");
    if (min_ull[1] != max_ull[1])
        throw std::invalid_argument("VolumeContinuityModel bubble-slip-flux selection must agree on every rank.");
    if (global_modes[2] != 0 && global_modes[3] != 0)
        throw std::invalid_argument(
            "VolumeContinuityModel previous-target selection must agree on ranks with applicable cell rows.");
    const bool has_previous_target = global_modes[2] != 0;
    constexpr std::array<const char*, 7> uniform_scalar_names{
        "VolumeContinuityModel old pool volume",
        "VolumeContinuityModel new pool volume",
        "VolumeContinuityModel bubble escape volume rate",
        "VolumeContinuityModel other outflow volume rate",
        "VolumeContinuityModel mesh-volume correction rate",
        "VolumeContinuityModel absolute volume-closure tolerance",
        "VolumeContinuityModel relative closure tolerance"};
    for (size_t i = 0; i < uniform_scalar_names.size(); ++i)
    {
        if (min_uniform_scalars[i] != max_uniform_scalars[i])
            throw std::invalid_argument(std::string(uniform_scalar_names[i]) + " must agree on every rank.");
    }
    if (min_ull[2] != max_ull[2])
        throw std::invalid_argument("VolumeContinuityModel target generation must agree on every rank.");
    const auto old_volumes = inputs.ale.old_cell_volumes();
    const auto new_volumes = inputs.ale.new_cell_volumes();
    const auto time_step = static_cast<scalar_type>(inputs.ale.time_step());
    std::vector<scalar_type> material_source(d_mesh->num_owned_cells());
    std::vector<scalar_type> slip_contribution(d_mesh->num_owned_cells());
    std::vector<scalar_type> target_values(d_mesh->num_owned_cells());

    int local_invalid = 0;
    scalar_type local_old_material{};
    scalar_type local_new_material{};
    scalar_type local_material_source{};
    scalar_type local_carrier_transport{};
    scalar_type local_slip_divergence{};
    scalar_type local_old_mesh_volume{};
    // The preview traversal has no callbacks, communication or geometry mutation.
    // Validate composite constituents once while pinning them for these reads;
    // release before reductions, including on every local failure path.
    collective_detail::collective_local_validation(*d_mesh, "VolumeContinuityModel geometry traversal", [&]
        {
            const auto execution = acquire_mesh_execution(*d_mesh);
            for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
            {
                const auto cell_lid = static_cast<local_ordinal_type>(owned);
                const auto old_material = inputs.old_material_volume[owned];
                const auto new_material = inputs.new_material_volume[owned];
                local_invalid = local_invalid || !std::isfinite(old_material) || old_material < scalar_type{} ||
                                !std::isfinite(new_material) || new_material < scalar_type{};
                scalar_type carrier_divergence{};
                scalar_type slip_divergence{};
                for (const auto face_lid : d_mesh->faces(cell_lid))
                {
                    const auto owner_flux = inputs.carrier_relative_flux.local_value(face_lid);
                    const auto outward_flux = d_mesh->owner_cell(face_lid) == cell_lid ? owner_flux : -owner_flux;
                    if (inputs.carrier_material_volume_flux != nullptr)
                    {
                        const auto owner_material_flux = inputs.carrier_material_volume_flux->local_value(face_lid);
                        carrier_divergence +=
                            d_mesh->owner_cell(face_lid) == cell_lid ? owner_material_flux : -owner_material_flux;
                    }
                    else
                    {
                        auto upwind = cell_lid;
                        if (outward_flux < scalar_type{} && d_mesh->is_interior_face(face_lid))
                        {
                            upwind = d_mesh->opposite_or_periodic_neighbor_cell(face_lid, cell_lid);
                        }
                        // The supported transports are backward-Euler implicit
                        // in their advected state. Remove that same trial-new
                        // carrier transport here; accepted-old W/V fabricates a
                        // source whenever a nonuniform inventory advects.
                        const auto concentration =
                            !has_carrier_material_fraction
                                ? inputs.new_material_volume[static_cast<size_t>(upwind)] /
                                      static_cast<scalar_type>(new_volumes[static_cast<size_t>(upwind)])
                                : inputs.carrier_material_fraction[static_cast<size_t>(upwind)];
                        carrier_divergence += outward_flux * concentration;
                    }
                    if (inputs.bubble_slip_volume_flux != nullptr)
                    {
                        const auto owner_slip = inputs.bubble_slip_volume_flux->local_value(face_lid);
                        slip_divergence += d_mesh->owner_cell(face_lid) == cell_lid ? owner_slip : -owner_slip;
                    }
                }
                const auto volume_rate = (new_material - old_material) / time_step;
                material_source[owned] = volume_rate + carrier_divergence + slip_divergence;
                slip_contribution[owned] = -slip_divergence;
                target_values[owned] = material_source[owned] + slip_contribution[owned];
                local_invalid =
                    local_invalid || !std::isfinite(material_source[owned]) || !std::isfinite(target_values[owned]);
                local_old_material += old_material;
                local_new_material += new_material;
                local_material_source += material_source[owned];
                local_carrier_transport += carrier_divergence;
                local_slip_divergence += slip_divergence;
                local_old_mesh_volume += static_cast<scalar_type>(old_volumes[owned]);
            }
            for (size_t local = 0; local < d_mesh->num_local_cells(); ++local)
            {
                const auto carrier_fraction =
                    !has_carrier_material_fraction
                        ? inputs.new_material_volume[local] / static_cast<scalar_type>(new_volumes[local])
                        : inputs.carrier_material_fraction[local];
                local_invalid = local_invalid || !std::isfinite(carrier_fraction) || carrier_fraction < scalar_type{};
            }
        });

    int any_invalid = 0;
    Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_invalid, &any_invalid);
    if (any_invalid != 0)
    {
        throw std::invalid_argument(
            "VolumeContinuityModel requires finite non-negative volumes and finite flux/source values.");
    }

    const scalar_type local_totals[]{local_old_material, local_new_material, local_material_source,
        local_carrier_transport, local_slip_divergence, local_old_mesh_volume};
    scalar_type global_totals[6]{};
    Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 6, local_totals, global_totals);

    diagnostics_type diagnostics;
    diagnostics.old_material_volume = global_totals[0];
    diagnostics.new_material_volume = global_totals[1];
    diagnostics.global_material_source = global_totals[2];
    diagnostics.global_carrier_transport = global_totals[3];
    diagnostics.global_bubble_slip_divergence = global_totals[4];
    diagnostics.bubble_escape_volume_rate = inputs.bubble_escape_volume_rate;
    diagnostics.other_outflow_volume_rate = inputs.other_outflow_volume_rate;
    diagnostics.source_pool_closure_residual =
        diagnostics.global_material_source -
        ((inputs.new_pool_volume - inputs.old_pool_volume) / time_step + inputs.bubble_escape_volume_rate +
            inputs.other_outflow_volume_rate);
    const auto scale = std::max({scalar_type{1}, std::abs(diagnostics.global_material_source),
        std::abs((inputs.new_pool_volume - inputs.old_pool_volume) / time_step),
        std::abs(inputs.bubble_escape_volume_rate), std::abs(inputs.other_outflow_volume_rate)});
    diagnostics.normalized_source_pool_closure_residual = diagnostics.source_pool_closure_residual / scale;
    diagnostics.global_mesh_volume_correction = inputs.mesh_volume_correction_rate;
    const auto tolerance = d_volume_absolute_tolerance / time_step + d_relative_tolerance * scale;
    if (std::abs(diagnostics.source_pool_closure_residual) > tolerance)
    {
        std::ostringstream message;
        message << std::scientific << std::setprecision(std::numeric_limits<scalar_type>::max_digits10)
                << "Volume-source to pool-volume closure exceeded its physical tolerance: residual="
                << diagnostics.source_pool_closure_residual << " m^3/s, tolerance=" << tolerance
                << " m^3/s, old material=" << diagnostics.old_material_volume
                << " m^3, new material=" << diagnostics.new_material_volume
                << " m^3, carrier transport=" << diagnostics.global_carrier_transport
                << " m^3/s, bubble slip divergence=" << diagnostics.global_bubble_slip_divergence
                << " m^3/s, old pool=" << inputs.old_pool_volume << " m^3, new pool=" << inputs.new_pool_volume
                << " m^3.";
        throw std::runtime_error(message.str());
    }

    // Close the accepted geometric defect through the pressure constraint,
    // without counting it as material production or altering the pool ledger.
    // Owned volumes alone provide partition-independent normalized weights.
    if (inputs.mesh_volume_correction_rate != scalar_type{} &&
        (!std::isfinite(global_totals[5]) || global_totals[5] <= scalar_type{}))
    {
        throw std::invalid_argument("VolumeContinuityModel mesh-volume correction requires positive mesh volume.");
    }
    scalar_type local_maximum_target_change{};
    for (size_t owned = 0; owned < target_values.size(); ++owned)
    {
        if (inputs.mesh_volume_correction_rate != scalar_type{})
            target_values[owned] += inputs.mesh_volume_correction_rate *
                (static_cast<scalar_type>(old_volumes[owned]) / global_totals[5]);
        if (has_previous_target)
            local_maximum_target_change = std::max(local_maximum_target_change,
                std::abs(target_values[owned] - inputs.previous_target[owned]));
    }
    Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_maximum_target_change,
        &diagnostics.maximum_target_change);
    auto target = target_type(d_mesh, std::move(target_values), generation);
    target.validate(*d_mesh, "Volume continuity model target");
    const auto trial_nonce = invalidated_counter(d_trial_nonce, d_trial_nonce, "trial nonce");
    d_trial_nonce = trial_nonce;
    return Trial(this, trial_nonce, std::move(target), std::move(material_source), std::move(slip_contribution),
        diagnostics);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void VolumeContinuityModel<Pack, MeshType>::commit(const Trial& trial)
{
    const int local_foreign = trial.d_owner != this ? 1 : 0;
    int any_foreign = 0;
    Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_foreign, &any_foreign);
    if (any_foreign != 0)
    {
        throw std::invalid_argument("VolumeContinuityModel trial belongs to another model.");
    }
    const int local_stale = trial.d_nonce != d_trial_nonce ? 1 : 0;
    int any_stale = 0;
    Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_stale, &any_stale);
    if (any_stale != 0)
    {
        throw std::logic_error("VolumeContinuityModel trial is stale or already committed.");
    }
    trial.d_target.validate(*d_mesh, "Volume continuity model trial");
    const auto next_trial_nonce = invalidated_counter(d_trial_nonce, d_trial_nonce, "trial nonce");
    for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<local_ordinal_type>(owned);
        d_material_source.set_owned_value(cell, trial.d_material_source[owned]);
        d_slip_contribution.set_owned_value(cell, trial.d_slip_contribution[owned]);
        d_continuity_target.set_owned_value(cell, trial.d_target.integrated_rate(cell));
    }
    d_material_source.sync_ghosts();
    d_slip_contribution.sync_ghosts();
    d_continuity_target.sync_ghosts();
    d_diagnostics = trial.d_diagnostics;
    d_generation = trial.d_target.generation();
    d_trial_nonce = next_trial_nonce;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto VolumeContinuityModel<Pack, MeshType>::snapshot() const -> StateSnapshot
{
    StateSnapshot result;
    result.d_owner = this;
    result.d_material_source.resize(d_mesh->num_owned_cells());
    result.d_slip_contribution.resize(d_mesh->num_owned_cells());
    result.d_continuity_target.resize(d_mesh->num_owned_cells());
    for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<local_ordinal_type>(owned);
        result.d_material_source[owned] = d_material_source.value(cell);
        result.d_slip_contribution[owned] = d_slip_contribution.value(cell);
        result.d_continuity_target[owned] = d_continuity_target.value(cell);
    }
    result.d_diagnostics = d_diagnostics;
    result.d_generation = d_generation;
    result.d_trial_nonce = d_trial_nonce;
    return result;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void VolumeContinuityModel<Pack, MeshType>::restore(const StateSnapshot& snapshot)
{
    const int local_foreign = snapshot.d_owner != this ? 1 : 0;
    int any_foreign = 0;
    Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_foreign, &any_foreign);
    if (any_foreign != 0)
    {
        throw std::invalid_argument("VolumeContinuityModel snapshot belongs to another model.");
    }
    const int local_incompatible = snapshot.d_material_source.size() != d_mesh->num_owned_cells() ||
                                           snapshot.d_slip_contribution.size() != d_mesh->num_owned_cells() ||
                                           snapshot.d_continuity_target.size() != d_mesh->num_owned_cells()
                                       ? 1
                                       : 0;
    int any_incompatible = 0;
    Teuchos::reduceAll(
        *d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_incompatible, &any_incompatible);
    if (any_incompatible != 0)
    {
        throw std::invalid_argument("VolumeContinuityModel snapshot has incompatible field "
                                    "storage.");
    }

    const std::array<unsigned long long, 2> saved_counters{
        static_cast<unsigned long long>(snapshot.d_generation),
        static_cast<unsigned long long>(snapshot.d_trial_nonce)};
    std::array<unsigned long long, 2> minimum_counters{}, maximum_counters{};
    Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MIN,
        static_cast<int>(saved_counters.size()), saved_counters.data(), minimum_counters.data());
    Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX,
        static_cast<int>(saved_counters.size()), saved_counters.data(), maximum_counters.data());
    if (minimum_counters != maximum_counters)
    {
        throw std::invalid_argument("VolumeContinuityModel snapshot generation must agree on "
                                    "every rank.");
    }

    const auto next_trial_nonce = invalidated_counter(d_trial_nonce, snapshot.d_trial_nonce, "trial nonce");
    for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<local_ordinal_type>(owned);
        d_material_source.set_owned_value(cell, snapshot.d_material_source[owned]);
        d_slip_contribution.set_owned_value(cell, snapshot.d_slip_contribution[owned]);
        d_continuity_target.set_owned_value(cell, snapshot.d_continuity_target[owned]);
    }
    d_material_source.sync_ghosts();
    d_slip_contribution.sync_ghosts();
    d_continuity_target.sync_ghosts();
    d_diagnostics = snapshot.d_diagnostics;
    d_generation = snapshot.d_generation;
    d_trial_nonce = next_trial_nonce;
}

} // namespace SimpleFluid
