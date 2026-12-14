/** @file ReactingTransportAcceptance.tcc
 * @brief Acceptance and publication of conservative transport columns.
 */
#include "equations/details/ReactingSpeciesArithmetic.hh"

#include "FVM/ALEControlVolumeState.hh"
#include "equations/CollectiveValidation.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace SimpleFluid
{
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
bool ReactingGasModel<Pack, MeshType>::transport_free_surface(local_ordinal_type face_lid) const
{
    if (!d_mesh->is_boundary_face(face_lid))
    {
        return false;
    }
    const auto& name = d_mesh->boundary_batch_name(d_mesh->boundary_id(face_lid));
    return std::ranges::find(d_options.free_surface_patches, name) != d_options.free_surface_patches.end();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto ReactingGasModel<Pack, MeshType>::evaluate_transport_candidate(
    const BatchedTransportCandidate& candidate, const std::vector<bool>& eval_mask) const
    -> BatchedTransportBalanceEvaluation
{
    const auto columns = candidate.columns;
    const auto& group_flux = candidate.group_flux;
    const auto& storage_weight = candidate.storage_weight;
    const auto* ale = candidate.ale;
    const std::size_t ncols = columns.size();
    const std::size_t owned_cells = d_mesh->num_owned_cells();
    const auto comm = d_mesh->owned_cell_map()->getComm();
    BatchedTransportBalanceEvaluation result{
        .balances = std::vector<BatchedTransportBalance>(ncols),
        .first_bad_col = ncols,
        .first_bad_row = owned_cells};
    std::vector<scalar_type> local_stats(4 * ncols, scalar_type{});
    std::vector<scalar_type> global_stats(4 * ncols, scalar_type{});
    {
        const auto storage = storage_weight.owned_read_view();
        const auto advection = storage_weight.local_read_view();
        const auto flux = group_flux.owned_read_view();
        for (std::size_t k = 0; k < ncols; ++k)
        {
            if (!eval_mask[k])
            {
                continue;
            }
            const auto& [target, allow_negative] = columns[k];
            const auto previous = target.field->owned_read_view();
            const auto candidate_values = candidate.values.getData(k);

            std::array<detail::binary64::Sum, 3> accumulated;
            int invalid_candidate = 0;
            const auto published_value = [&](std::size_t owned)
            {
                auto value = candidate_values[owned];
                if (candidate.liquid_weighted)
                {
                    value *= storage(owned, 0);
                }
                if (!std::isfinite(value) || (!allow_negative && value < scalar_type{}))
                {
                    invalid_candidate = 1;
                    if (result.first_bad_col == ncols)
                    {
                        result.first_bad_col = k;
                        result.first_bad_row = owned;
                    }
                    return scalar_type{};
                }
                return value;
            };
            for (std::size_t owned = 0; owned < owned_cells; ++owned)
            {
                const auto cell = static_cast<local_ordinal_type>(owned);
                const auto new_volume = ale == nullptr
                    ? static_cast<scalar_type>(d_mesh->cell_volume(cell))
                    : static_cast<scalar_type>(ale->new_cell_volumes()[owned]);
                const auto old_volume = ale == nullptr
                    ? new_volume
                    : static_cast<scalar_type>(ale->old_cell_volumes()[owned]);
                invalid_candidate |= !reacting_species_detail::add_transport_inventory(
                    accumulated[0], previous(owned, 0), old_volume);
                invalid_candidate |= !reacting_species_detail::add_transport_inventory(
                    accumulated[1], published_value(owned), new_volume);
            }
            for (const auto face : group_flux.owned_face_ids())
            {
                if (!transport_free_surface(face))
                {
                    continue;
                }
                const auto owner = d_mesh->owner_cell(face);
                const auto value = published_value(static_cast<std::size_t>(owner));
                const auto primary = candidate.liquid_weighted ? value / storage(owner, 0) : value;
                const auto boundary_rate =
                    std::max(flux(group_flux.owned_row(face), 0), scalar_type{}) *
                    advection(owner, 0) * primary;
                invalid_candidate |= !reacting_species_detail::add_transport_inventory(
                    accumulated[2], boundary_rate, candidate.time_step);
            }
            local_stats[4 * k + 0] = static_cast<scalar_type>(accumulated[0].value());
            local_stats[4 * k + 1] = static_cast<scalar_type>(accumulated[1].value());
            local_stats[4 * k + 2] = static_cast<scalar_type>(accumulated[2].value());
            local_stats[4 * k + 3] = static_cast<scalar_type>(invalid_candidate);
        }
    }
    Teuchos::reduceAll(
        *comm, Teuchos::REDUCE_SUM, static_cast<int>(local_stats.size()), local_stats.data(), global_stats.data());

    for (std::size_t k = 0; k < ncols; ++k)
    {
        if (!eval_mask[k])
        {
            continue;
        }
        const auto b0 = global_stats[4 * k + 0];
        const auto b1 = global_stats[4 * k + 1];
        const auto b2 = global_stats[4 * k + 2];
        const auto bad = global_stats[4 * k + 3];
        if (bad != scalar_type{} || !std::isfinite(b0) || !std::isfinite(b1) || !std::isfinite(b2))
        {
            result.invalid = true;
            return result;
        }
        result.balances[k] = BatchedTransportBalance{
            b0, b1, b2, (b1 - b0) + b2,
            scalar_type{64} * std::max(
                std::numeric_limits<scalar_type>::epsilon() * std::max(std::abs(b0), std::abs(b1)),
                std::numeric_limits<scalar_type>::denorm_min())};
    }
    return result;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::accept_transport_candidate(
    const BatchedTransportCandidate& candidate, const std::vector<bool>& active_mask)
{
    const std::size_t owned_cells = d_mesh->num_owned_cells();
    const auto storage = candidate.storage_weight.owned_read_view();
    for (std::size_t k = 0; k < candidate.columns.size(); ++k)
    {
        const auto& [target, allow_negative] = candidate.columns[k];
        if (!active_mask[k])
        {
            target.field->put_scalar(scalar_type{});
            ++d_last_statistics.transport_work.at(target.work_lane).skipped;
            continue;
        }
        const auto src = candidate.values.getData(k);
        const auto dst = target.field->owned_write_view();
        for (std::size_t owned = 0; owned < owned_cells; ++owned)
        {
            auto transported = src[owned];
            if (candidate.liquid_weighted)
            {
                transported *= storage(owned, 0);
            }
            if (!std::isfinite(transported) || (!allow_negative && transported < scalar_type{}))
            {
                throw std::runtime_error("Reacting transport cannot publish a negative or nonfinite inventory.");
            }
            dst(owned, 0) = transported;
        }
        target.field->sync_ghosts();
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::accumulate_transport_molar_packets(
    const BatchedTransportCandidate& candidate, const std::vector<bool>& active_mask,
    const typename Pack::multi_vector_type& overlap_solution,
    std::vector<std::vector<detail::CompensatedSum<double>>>& liquid_molar_packets) const
{
    const auto& group_flux = candidate.group_flux;
    const auto& storage_weight = candidate.storage_weight;
    collective_detail::collective_local_validation(*d_mesh, "Canonical transported molar face packet",
        [&]
        {
            const auto& owned_faces = group_flux.owned_face_ids();
            for (std::size_t k = 0; k < candidate.columns.size(); ++k)
            {
                const auto& target = candidate.columns[k].target;
                if (!active_mask[k] || !target.accumulate_liquid_packet)
                {
                    continue;
                }
                const auto primary_overlap = overlap_solution.getData(k);
                auto& packet_accum = liquid_molar_packets[target.species_index];
                for (const auto face : owned_faces)
                {
                    const auto flux = group_flux.value(face);
                    const auto owner = d_mesh->owner_cell(face);
                    const auto donor = flux >= scalar_type{} || d_mesh->is_boundary_face(face)
                        ? owner
                        : d_mesh->opposite_or_periodic_neighbor_cell(face, owner);
                    const auto primary = primary_overlap[static_cast<std::size_t>(donor)];
                    const auto weight = storage_weight.local_value(donor);
                    const auto stored = flux * weight * primary;
                    if (!std::isfinite(stored) || (flux != 0 && weight != 0 && primary != 0 && stored == 0) ||
                        primary < 0 || weight < 0)
                    {
                        throw std::runtime_error("Canonical transported molar packet is invalid.");
                    }
                    packet_accum[group_flux.owned_row(face)] += stored;
                }
            }
        });
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::record_transport_escape(
    const BatchedTransportCandidate& candidate, const std::vector<bool>& active_mask,
    std::span<const std::unique_ptr<field_type>> escape_fields,
    const std::function<void(const BatchedColumnTarget&, const field_type&)>& escape_recorder) const
{
    const auto& group_flux = candidate.group_flux;
    const auto& storage_weight = candidate.storage_weight;
    const auto* ale = candidate.ale;
    const std::size_t owned_cells = d_mesh->num_owned_cells();
    const auto flux_values = group_flux.owned_read_view();
    const auto storage_values = storage_weight.owned_read_view();
    const auto advection_values = storage_weight.local_read_view();
    for (std::size_t k = 0; k < candidate.columns.size(); ++k)
    {
        const auto& target = candidate.columns[k].target;
        if (active_mask[k])
        {
            const auto field_values = target.field->owned_read_view();
            const auto escape_values = escape_fields[k]->owned_write_view();
            for (const auto face_lid : group_flux.owned_face_ids())
            {
                if (!transport_free_surface(face_lid))
                {
                    continue;
                }
                const auto flux = std::max(flux_values(group_flux.owned_row(face_lid), 0), scalar_type{});
                const auto owner = d_mesh->owner_cell(face_lid);
                const auto primary_value = candidate.liquid_weighted
                    ? field_values(owner, 0) / storage_values(owner, 0)
                    : field_values(owner, 0);
                const auto boundary_rate = flux * advection_values(owner, 0) * primary_value;
                const auto volume = ale == nullptr
                    ? static_cast<scalar_type>(d_mesh->cell_volume(owner))
                    : static_cast<scalar_type>(ale->new_cell_volumes()[static_cast<size_t>(owner)]);
                escape_values(owner, 0) += boundary_rate / volume;
            }
            const auto escape_src = escape_fields[k]->owned_read_view();
            const auto escape_dst = target.escape_target->owned_write_view();
            for (std::size_t owned = 0; owned < owned_cells; ++owned)
            {
                escape_dst(owned, 0) = escape_src(owned, 0);
            }
        }
        if (escape_recorder)
        {
            escape_recorder(target, *escape_fields[k]);
        }
    }
}
} // namespace SimpleFluid
