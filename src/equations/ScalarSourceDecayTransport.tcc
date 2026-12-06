/**
 * @file ScalarSourceDecayTransport.tcc
 * @brief  Compiled template implementations.
 */
#pragma once

#include "geometry/MeshConcepts.hh"
#include "equations/ScalarSourceDecayTransport.hh"

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
ScalarSourceDecayTransport<Pack, MeshType>::ScalarSourceDecayTransport(
    SP<const mesh_type> mesh, ScalarSourceDecayOptions options)
    : d_mesh(std::move(mesh))
{
    if (!d_mesh)
        throw std::invalid_argument("ScalarSourceDecayTransport requires a non-null mesh.");
    configure(options);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto ScalarSourceDecayTransport<Pack, MeshType>::snapshot() const -> StateSnapshot
{
    StateSnapshot saved;
    saved.owner = this;
    saved.configuration = d_snapshot_configuration;
    saved.epoch = mesh_geometry_epoch(*d_mesh);
    const std::array groups{&d_fields, &d_inventories, &d_sources};
    for (size_t kind = 0; kind < groups.size(); ++kind)
    {
        for (const auto& field : *groups[kind])
        {
            auto& values = saved.values[kind].emplace_back();
            values.reserve(d_mesh->num_owned_cells());
            for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
                values.push_back(field->value(static_cast<local_ordinal_type>(owned)));
        }
    }
    saved.diagnostics = d_last_inventory_diagnostics;
    saved.inventory_initialized = d_inventory_initialized;
    return saved;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ScalarSourceDecayTransport<Pack, MeshType>::restore(const StateSnapshot& saved)
{
    if (global_max(saved.owner != this || saved.configuration != d_snapshot_configuration ||
                   saved.epoch != mesh_geometry_epoch(*d_mesh)) != 0)
        throw std::invalid_argument("Scalar group snapshot is foreign or stale.");

    const std::array groups{&d_fields, &d_inventories, &d_sources};
    for (size_t kind = 0; kind < groups.size(); ++kind)
    {
        for (size_t group = 0; group < groups[kind]->size(); ++group)
        {
            auto& field = *groups[kind]->at(group);
            for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
                field.set_owned_value(static_cast<local_ordinal_type>(owned), saved.values[kind][group][owned]);
            field.sync_ghosts();
        }
    }
    d_last_inventory_diagnostics = saved.diagnostics;
    d_inventory_initialized = saved.inventory_initialized;
    ++d_restore_generation;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
ScalarSourceDecayTransport<Pack, MeshType>::GroupCandidate::GroupCandidate(const SP<const mesh_type>& mesh)
    : concentration(mesh, "scalar_group_trial_concentration"), inventory(mesh, "scalar_group_trial_inventory"),
      source(mesh, "scalar_group_trial_source")
{
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
ScalarSourceDecayTransport<Pack, MeshType>::TransportWeights::TransportWeights(const SP<const mesh_type>& mesh)
    : liquid_fraction(mesh, "scalar_group_liquid_weight"), diffusivity(mesh, "scalar_group_diffusion_weight")
{
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ScalarSourceDecayTransport<Pack, MeshType>::configure(const ScalarSourceDecayOptions& options)
{
    validate_collective_configuration(options);
    validate_scalar_source_decay_options(options);
    d_snapshot_configuration = std::make_shared<const int>(0);
    d_options = options;
    d_fields.clear();
    d_inventories.clear();
    d_sources.clear();
    d_last_inventory_diagnostics.clear();
    d_output_fields.clear();
    d_inventory_initialized = false;
    const auto count = static_cast<size_t>(d_options.group_count);
    d_decay_constants = complete_vector(
        d_options.decay_constants, count, 0.0);
    d_source_terms = complete_vector(
        d_options.source_terms, count, 0.0);
    d_initial_concentrations = complete_vector(
        d_options.initial_concentrations, count, 0.0);

    for (size_t group = 0; group < count; ++group)
    {
        const auto suffix = std::to_string(group + 1);
        auto field = std::make_unique<field_type>(
            d_mesh, d_initial_concentrations[group], "scalar_" + suffix);
        auto inventory = std::make_unique<field_type>(
            d_mesh, 0.0, "alpha_l_scalar_" + suffix);
        auto source = std::make_unique<field_type>(
            d_mesh, 0.0, "S_scalar_" + suffix);
        d_output_fields.emplace(field->name(), field.get());
        d_output_fields.emplace(source->name(), source.get());
        d_fields.push_back(std::move(field));
        d_inventories.push_back(std::move(inventory));
        d_sources.push_back(std::move(source));
        d_last_inventory_diagnostics.emplace_back();
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ScalarSourceDecayTransport<Pack, MeshType>::initialize_inventory(const field_type& alpha_l)
{
    validate_liquid_fraction_field(alpha_l);
    for (size_t group = 0; group < d_fields.size(); ++group)
    {
        auto& field = *d_fields[group];
        auto& inventory = *d_inventories[group];
        for (size_t owned = 0;
             owned < d_mesh->num_owned_cells();
             ++owned)
        {
            const auto cell_lid =
                static_cast<local_ordinal_type>(owned);
            const auto liquid_fraction =
                checked_liquid_fraction(alpha_l.value(cell_lid));
            inventory.set_owned_value(
                cell_lid,
                liquid_fraction * field.value(cell_lid));
        }
        inventory.sync_ghosts();
    }
    d_inventory_initialized = true;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
bool ScalarSourceDecayTransport<Pack, MeshType>::prepare_step(
    scalar_type time_step,
    const field_type& alpha_l,
    const field_type* additional_source,
    const face_flux_field_type* liquid_face_flux) const
{
    validate_collective_advance_selection(
        time_step, additional_source, liquid_face_flux);
    if (!enabled())
    {
        return false;
    }
    int local_invalid_input =
        !std::isfinite(time_step) || time_step <= scalar_type{}
        || &alpha_l.mesh() != d_mesh.get()
        || (additional_source != nullptr
            && &additional_source->mesh() != d_mesh.get())
        || (liquid_face_flux != nullptr
            && &liquid_face_flux->mesh() != d_mesh.get());
    const auto invalid_input = global_max(local_invalid_input);
    if (invalid_input != 0)
    {
        throw std::invalid_argument(
            "Scalar group update requires a positive finite time step and "
            "fields on the model mesh.");
    }
    const auto aliases_output = [&](const field_type* input)
    {
        const auto is_input = [input](const auto& output) { return output.get() == input; };
        return input != nullptr &&
               (std::ranges::any_of(d_fields, is_input) || std::ranges::any_of(d_inventories, is_input) ||
                   std::ranges::any_of(d_sources, is_input));
    };
    if (global_max(aliases_output(&alpha_l) || aliases_output(additional_source)) != 0)
        throw std::invalid_argument("Scalar group inputs cannot alias accepted outputs.");
    validate_liquid_fraction_field(alpha_l);
    int local_invalid_source = 0;
    if (additional_source != nullptr)
    {
        for (size_t owned = 0;
             owned < d_mesh->num_owned_cells();
             ++owned)
        {
            const auto value = additional_source->value(
                static_cast<local_ordinal_type>(owned));
            if (!std::isfinite(value) || value < scalar_type{})
            {
                local_invalid_source = 1;
            }
        }
    }
    for (size_t group = 0; group < d_fields.size(); ++group)
    {
        const auto& inventory = *d_inventories[group];
        for (size_t owned = 0;
             owned < d_mesh->num_owned_cells();
             ++owned)
        {
            const auto cell_lid =
                static_cast<local_ordinal_type>(owned);
            const auto source =
                d_source_terms[group]
              + (additional_source ? additional_source->value(cell_lid) : scalar_type{});
            const auto old_inventory = inventory.value(cell_lid);
            if (!std::isfinite(source) || source < scalar_type{}
                || !std::isfinite(old_inventory)
                || old_inventory < scalar_type{})
            {
                local_invalid_source = 1;
            }
        }
    }
    if (liquid_face_flux != nullptr)
    {
        for (const auto face_lid : liquid_face_flux->owned_face_ids())
        {
            if (!std::isfinite(liquid_face_flux->value(face_lid)))
            {
                local_invalid_source = 1;
            }
        }
    }
    if (global_max(local_invalid_source) != 0)
    {
        throw std::invalid_argument(
            "Scalar group inventories, sources, additional source, and liquid "
            "fluxes must be finite and non-negative where applicable.");
    }
    return true;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ScalarSourceDecayTransport<Pack, MeshType>::evaluate_reaction(size_t group, scalar_type time_step,
    const field_type& alpha_l, const field_type* additional_source, GroupCandidate& candidate) const
{
    auto& diagnostics = candidate.diagnostics;
    diagnostics = {};
    const auto lambda = d_decay_constants[group];
    scalar_type local_inventory_before{};
    scalar_type local_source_added{};
    scalar_type local_decay_removed{};
    scalar_type local_reaction_inventory_reference{};
    scalar_type local_positivity_adjustment{};
    for (size_t owned = 0;
         owned < d_mesh->num_owned_cells();
         ++owned)
    {
        const auto cell_lid =
            static_cast<local_ordinal_type>(owned);
        const auto source =
            d_source_terms[group]
          + (additional_source ? additional_source->value(cell_lid) : scalar_type{});
        const auto old_inventory = d_inventory_initialized
            ? d_inventories[group]->value(cell_lid)
            : checked_liquid_fraction(alpha_l.value(cell_lid)) * d_fields[group]->value(cell_lid);
        const auto volume = d_mesh->cell_volume(cell_lid);
        scalar_type new_inventory{};
        scalar_type source_added{};
        scalar_type decay_removed{};
        if (lambda > scalar_type{})
        {
            const auto decay_exponent = lambda * time_step;
            const auto decay = std::exp(-decay_exponent);
            const auto reacted_fraction = -std::expm1(-decay_exponent);
            // Exact source integral dt * phi_1(-decay_exponent).
            auto source_response = time_step;
            if (decay_exponent > scalar_type{})
            {
                source_response = std::isfinite(decay_exponent)
                                      ? time_step * (reacted_fraction / decay_exponent)
                                      : reacted_fraction / lambda;
            }
            const auto surviving_source = source * source_response;
            source_added = time_step * source;
            decay_removed =
                old_inventory * reacted_fraction
              + (source_added - surviving_source);
            new_inventory = std::fma(old_inventory, decay, surviving_source);
        }
        else
        {
            source_added = time_step * source;
            new_inventory = old_inventory + source_added;
        }
        const auto unclipped_inventory = new_inventory;
        new_inventory = std::max(new_inventory, scalar_type{});
        local_inventory_before += old_inventory * volume;
        local_source_added += source_added * volume;
        local_decay_removed += decay_removed * volume;
        local_reaction_inventory_reference +=
            unclipped_inventory * volume;
        local_positivity_adjustment +=
            (new_inventory - unclipped_inventory) * volume;
        candidate.inventory.set_owned_value(cell_lid, new_inventory);
        candidate.source.set_owned_value(cell_lid, source);
    }
    candidate.source.sync_ghosts();
    diagnostics.inventory_before = global_sum(local_inventory_before);
    diagnostics.source_added = global_sum(local_source_added);
    diagnostics.decay_removed = global_sum(local_decay_removed);
    candidate.reaction_inventory_reference =
        global_sum(local_reaction_inventory_reference);
    diagnostics.positivity_adjustment =
        global_sum(local_positivity_adjustment);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ScalarSourceDecayTransport<Pack, MeshType>::validate_collective_configuration(
    const ScalarSourceDecayOptions& options) const
{
    const auto communicator = d_mesh->owned_cell_map()->getComm();
    int local_options_are_valid = 1;
    std::string local_error;
    try
    {
        validate_scalar_source_decay_options(options);
    }
    catch (const std::invalid_argument& error)
    {
        local_options_are_valid = 0;
        local_error = error.what();
    }

    int all_options_are_valid = 0;
    Teuchos::reduceAll(
        *communicator,
        Teuchos::REDUCE_MIN,
        1,
        &local_options_are_valid,
        &all_options_are_valid);
    if (all_options_are_valid == 0)
    {
        if (communicator->getSize() == 1 && !local_error.empty())
        {
            throw std::invalid_argument(local_error);
        }
        throw std::invalid_argument(
            "Scalar group options must be valid on every rank.");
    }

    const auto local_group_count = options.group_count;
    int minimum_group_count = 0;
    int maximum_group_count = 0;
    Teuchos::reduceAll(
        *communicator,
        Teuchos::REDUCE_MIN,
        1,
        &local_group_count,
        &minimum_group_count);
    Teuchos::reduceAll(
        *communicator,
        Teuchos::REDUCE_MAX,
        1,
        &local_group_count,
        &maximum_group_count);
    if (minimum_group_count != maximum_group_count)
    {
        throw std::invalid_argument(
            "Scalar group count must match on every rank.");
    }

    const auto count = static_cast<size_t>(minimum_group_count);
    const auto decay_constants = complete_vector(
        options.decay_constants, count, 0.0);
    const auto initial_concentrations = complete_vector(
        options.initial_concentrations, count, 0.0);
    const auto source_terms = complete_vector(
        options.source_terms, count, 0.0);
    std::vector<real_t> local_configuration;
    local_configuration.reserve(1 + 3 * count);
    local_configuration.push_back(options.effective_diffusivity);
    for (size_t group = 0; group < count; ++group)
    {
        local_configuration.push_back(decay_constants[group]);
        local_configuration.push_back(initial_concentrations[group]);
        local_configuration.push_back(source_terms[group]);
    }

    std::vector<real_t> minimum_configuration(
        local_configuration.size());
    std::vector<real_t> maximum_configuration(
        local_configuration.size());
    Teuchos::reduceAll(
        *communicator,
        Teuchos::REDUCE_MIN,
        static_cast<int>(local_configuration.size()),
        local_configuration.data(),
        minimum_configuration.data());
    Teuchos::reduceAll(
        *communicator,
        Teuchos::REDUCE_MAX,
        static_cast<int>(local_configuration.size()),
        local_configuration.data(),
        maximum_configuration.data());
    if (minimum_configuration != maximum_configuration)
    {
        throw std::invalid_argument(
            "Scalar group decay, initial concentration, source and "
            "diffusivity options must match on every rank.");
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ScalarSourceDecayTransport<Pack, MeshType>::validate_collective_advance_selection(
    scalar_type time_step,
    const field_type* additional_source,
    const face_flux_field_type* liquid_face_flux) const
{
    const auto communicator = d_mesh->owned_cell_map()->getComm();
    const std::array<int, 7> local_state{{
        enabled() ? 1 : 0,
        static_cast<int>(d_fields.size()),
        additional_source != nullptr ? 1 : 0,
        liquid_face_flux != nullptr ? 1 : 0,
        d_inventory_initialized ? 1 : 0,
        d_options.effective_diffusivity > scalar_type{} ? 1 : 0,
        std::isfinite(time_step) && time_step > scalar_type{} ? 1 : 0}};
    std::array<int, 7> minimum_state{};
    std::array<int, 7> maximum_state{};
    Teuchos::reduceAll(
        *communicator,
        Teuchos::REDUCE_MIN,
        static_cast<int>(local_state.size()),
        local_state.data(),
        minimum_state.data());
    Teuchos::reduceAll(
        *communicator,
        Teuchos::REDUCE_MAX,
        static_cast<int>(local_state.size()),
        local_state.data(),
        maximum_state.data());
    if (minimum_state != maximum_state)
    {
        throw std::invalid_argument(
            "Scalar group enabled state, group count, optional fields, and "
            "valid timestep selection must agree on every rank.");
    }

    std::vector<scalar_type> local_configuration;
    local_configuration.reserve(2 + 3 * d_fields.size());
    local_configuration.push_back(d_options.effective_diffusivity);
    if (minimum_state.back() != 0)
    {
        local_configuration.push_back(time_step);
    }
    for (size_t group = 0; group < d_fields.size(); ++group)
    {
        local_configuration.push_back(d_decay_constants[group]);
        local_configuration.push_back(
            d_initial_concentrations[group]);
        local_configuration.push_back(d_source_terms[group]);
    }
    std::vector<scalar_type> minimum_configuration(
        local_configuration.size());
    std::vector<scalar_type> maximum_configuration(
        local_configuration.size());
    Teuchos::reduceAll(
        *communicator,
        Teuchos::REDUCE_MIN,
        static_cast<int>(local_configuration.size()),
        local_configuration.data(),
        minimum_configuration.data());
    Teuchos::reduceAll(
        *communicator,
        Teuchos::REDUCE_MAX,
        static_cast<int>(local_configuration.size()),
        local_configuration.data(),
        maximum_configuration.data());
    if (minimum_configuration != maximum_configuration)
    {
        throw std::invalid_argument(
            "Scalar group timestep, decay, initial concentration, source, "
            "and diffusivity options must agree on every rank.");
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ScalarSourceDecayTransport<Pack, MeshType>::validate_liquid_fraction_field(const field_type& alpha_l) const
{
    int local_invalid = &alpha_l.mesh() != d_mesh.get();
    if (local_invalid == 0)
    {
        for (size_t owned = 0;
             owned < d_mesh->num_owned_cells();
             ++owned)
        {
            const auto value = alpha_l.value(
                static_cast<local_ordinal_type>(owned));
            if (!std::isfinite(value) || value <= scalar_type{}
                || value > scalar_type{1})
            {
                local_invalid = 1;
            }
        }
    }
    if (global_max(local_invalid) != 0)
    {
        throw std::invalid_argument(
            "Scalar group liquid fractions must be on the model mesh, "
            "finite, and in (0, 1].");
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ScalarSourceDecayTransport<Pack, MeshType>::reconstruct_concentrations(
    const field_type& alpha_l, GroupCandidate& candidate) const
{
    int local_nonfinite = 0;
    for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<local_ordinal_type>(owned);
        const auto concentration = candidate.inventory.value(cell) / checked_liquid_fraction(alpha_l.value(cell));
        local_nonfinite |= !std::isfinite(concentration);
        candidate.concentration.set_owned_value(cell, concentration);
    }
    if (global_max(local_nonfinite) != 0)
        throw std::runtime_error("Scalar group reaction produced a non-finite concentration.");
    candidate.concentration.sync_ghosts();
    candidate.inventory.sync_ghosts();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ScalarSourceDecayTransport<Pack, MeshType>::prepare_transport_weights(
    const field_type& alpha_l, TransportWeights& weights) const
{
    for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<local_ordinal_type>(owned);
        const auto liquid_fraction = checked_liquid_fraction(alpha_l.value(cell));
        weights.liquid_fraction.set_owned_value(cell, liquid_fraction);
        weights.diffusivity.set_owned_value(cell, liquid_fraction * d_options.effective_diffusivity);
    }
    weights.liquid_fraction.sync_ghosts();
    weights.diffusivity.sync_ghosts();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto ScalarSourceDecayTransport<Pack, MeshType>::close_group_transport(scalar_type time_step,
    const GroupCandidate& candidate, const TransportWeights& weights, const face_flux_field_type& face_flux,
    field_type& old_concentration) const
    -> GroupTransportRequest
{
    int local_nonfinite = 0;
    for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<local_ordinal_type>(owned);
        const auto concentration = candidate.inventory.value(cell) / weights.liquid_fraction.value(cell);
        local_nonfinite |= !std::isfinite(concentration);
        old_concentration.set_owned_value(cell, concentration);
    }
    if (global_max(local_nonfinite) != 0)
        throw std::runtime_error("Scalar group reaction produced a non-finite concentration.");
    old_concentration.sync_ghosts();
    return {
        .terms = {.history = {old_concentration, time_step},
            .face_fluxes = face_flux,
            .coefficients = {weights.liquid_fraction, weights.liquid_fraction, weights.diffusivity},
            .sources = {.source = [](local_ordinal_type) { return scalar_type{}; }}},
        .boundary = {.condition = [](int, size_t) { return BoundaryCondition{BoundaryConditionType::Neumann, 0.0}; },
            .value = [](int, size_t) { return scalar_type{}; }},
        .options = {.correction = {FVM::NonOrthogonalTreatment::Explicit, &old_concentration}}
    };
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ScalarSourceDecayTransport<Pack, MeshType>::accept_transport_candidate(const field_type& old_concentration,
    const TransportWeights& weights, GroupCandidate& candidate) const
{
    scalar_type local_scale{};
    for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<local_ordinal_type>(owned);
        local_scale = std::max(local_scale, std::abs(old_concentration.value(cell)));
    }
    const auto concentration_scale = global_maximum(local_scale);
    const auto negative_tolerance = scalar_type{100} * std::numeric_limits<scalar_type>::epsilon() *
                                    std::max(concentration_scale, scalar_type{1});
    int local_nonfinite = 0;
    int local_too_negative = 0;
    for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<local_ordinal_type>(owned);
        const auto concentration = candidate.concentration.value(cell);
        local_nonfinite |= !std::isfinite(concentration);
        local_too_negative |= concentration < -negative_tolerance;
    }
    if (global_max(local_nonfinite) != 0)
        throw std::runtime_error("Scalar group transport produced a non-finite value.");
    if (global_max(local_too_negative) != 0)
        throw std::runtime_error("Scalar group transport produced a negative value.");

    scalar_type local_positivity_adjustment{};
    for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<local_ordinal_type>(owned);
        auto concentration = candidate.concentration.value(cell);
        const auto liquid_fraction = weights.liquid_fraction.value(cell);
        if (concentration < scalar_type{})
        {
            local_positivity_adjustment += -concentration * liquid_fraction * d_mesh->cell_volume(cell);
            concentration = scalar_type{};
        }
        candidate.concentration.set_owned_value(cell, concentration);
        candidate.inventory.set_owned_value(cell, liquid_fraction * concentration);
    }
    candidate.diagnostics.positivity_adjustment += global_sum(local_positivity_adjustment);
    candidate.concentration.sync_ghosts();
    candidate.inventory.sync_ghosts();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ScalarSourceDecayTransport<Pack, MeshType>::update_inventory_diagnostics(
    scalar_type time_step,
    const field_type& alpha_l,
    const face_flux_field_type* liquid_face_flux,
    GroupCandidate& candidate) const
{
    scalar_type local_inventory_after{};
    scalar_type local_boundary_outflow_rate{};
    for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid = static_cast<local_ordinal_type>(owned);
        local_inventory_after += candidate.inventory.value(cell_lid)
                                 * d_mesh->cell_volume(cell_lid);
    }

    if (liquid_face_flux != nullptr)
    {
        for (const auto& [batch_id, boundary_batch] :
             d_mesh->boundary_batches())
        {
            static_cast<void>(batch_id);
            for (const auto face_lid : boundary_batch.face_lids)
            {
                if (!d_mesh->is_boundary_face(face_lid)
                    || !liquid_face_flux->is_owned_face(face_lid))
                {
                    continue;
                }
                const auto out_flux = liquid_face_flux->value(face_lid);
                if (out_flux <= scalar_type{})
                {
                    continue;
                }
                const auto owner = d_mesh->owner_cell(face_lid);
                local_boundary_outflow_rate +=
                    out_flux * alpha_l.value(owner)
                    * candidate.concentration.value(owner);
            }
        }
    }

    auto& diagnostics = candidate.diagnostics;
    diagnostics.inventory_after = global_sum(local_inventory_after);
    diagnostics.boundary_outflow =
        time_step * global_sum(local_boundary_outflow_rate);
    // Gross production and decay can be nearly equal and cannot
    // reliably reconstruct a small surviving inventory. Use the
    // directly integrated reaction state for balance closure.
    const auto expected_inventory =
        candidate.reaction_inventory_reference
        + diagnostics.positivity_adjustment
        - diagnostics.boundary_outflow;
    diagnostics.balance_error =
        diagnostics.inventory_after - expected_inventory;
    if (!std::isfinite(diagnostics.inventory_before) || !std::isfinite(diagnostics.source_added) ||
        !std::isfinite(diagnostics.decay_removed) || !std::isfinite(diagnostics.positivity_adjustment) ||
        !std::isfinite(diagnostics.boundary_outflow) || !std::isfinite(diagnostics.inventory_after) ||
        !std::isfinite(diagnostics.balance_error))
        throw std::runtime_error("Scalar group transport produced a non-finite inventory balance.");
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ScalarSourceDecayTransport<Pack, MeshType>::commit_step(const std::vector<GroupCandidate>& candidates)
{
    const auto publish = [](field_type& target, const field_type& candidate)
    {
        target.owned_data().update(scalar_type{1}, candidate.owned_data(), scalar_type{});
        target.overlap_data().update(scalar_type{1}, candidate.overlap_data(), scalar_type{});
    };
    for (size_t group = 0; group < candidates.size(); ++group)
    {
        const auto& candidate = candidates[group];
        publish(*d_fields[group], candidate.concentration);
        publish(*d_inventories[group], candidate.inventory);
        publish(*d_sources[group], candidate.source);
        d_last_inventory_diagnostics[group] = candidate.diagnostics;
    }
    d_inventory_initialized = true;
}

} // namespace SimpleFluid
