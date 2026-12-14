/** @file ReactingSpeciesPublication.tcc
 * @brief Candidate fields, global species closure, and accepted interval publication.
 */
#include "equations/details/ReactingSpeciesAdvanceState.hh"

#include "equations/details/BoussinesqEqmomReduction.hh"
#include "equations/details/ReactingSpeciesArithmetic.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace SimpleFluid
{
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::publish_species_candidates(const SpeciesAdvanceState& step_data)
{
    const auto dt = step_data.input.dt;
    const auto& temperature = step_data.input.temperature;
    auto& volumes = step_data.volumes;
    const auto eqmom = step_data.eqmom;
    auto& candidates = step_data.candidates;
    auto& candidateNumbers = step_data.candidateNumbers;
    auto& transportedGas = step_data.transportedGas;
    auto& transportedMaterial = step_data.transportedMaterial;

    collective_detail::collective_local_validation(*d_mesh, "Reacting species field publication",
        [&]
        {
            publish_species_states(candidates, volumes);
            for (std::size_t owned = 0; owned < volumes.size(); ++owned)
            {
                for (std::size_t p = 0; p < d_options.population_ids.size(); ++p)
                    mutable_population_number(d_options.population_ids[p]).owned_write_view()(owned, 0) =
                        candidateNumbers[owned][p].number / volumes[owned];
                if (eqmom && d_options.eqmom->beta_reduction && candidateNumbers[owned].front().number > 0)
                {
                    const auto cell = static_cast<local_ordinal_type>(owned);
                    const auto stored = cell_species_state(cell, volumes[owned]);
                    const double number = cell_population_numbers(cell, volumes[owned]).front().number;
                    Reacting::boussinesq_eqmom_detail::apply_beta_reduction(
                        *d_options.eqmom, number, stored.dispersedPopulations.front().amounts, d_eqmom_shapes[owned]);
                }
            }
        });
    reconstruct_species_derived(temperature);
    d_last_statistics.void_volume = global_integral(d_alpha_g);
    for (std::size_t owned = 0; owned < volumes.size(); ++owned)
    {
        const auto cell = static_cast<local_ordinal_type>(owned);
        d_source_alpha_reaction.owned_write_view()(owned, 0) = (d_alpha_g.value(cell) - transportedGas[owned]) / dt;
        d_species_material_source.owned_write_view()(owned, 0) =
            (d_alpha_l.value(cell) + d_alpha_g.value(cell) - transportedMaterial[owned]) / dt;
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::check_species_closure(const SpeciesAdvanceState& step_data)
{
    using reacting_species_detail::narrow;
    using reacting_species_detail::require;
    using P = Reacting::SpeciesPhase;
    const auto& catalog = d_options.reaction_mechanism->catalog();
    auto& volumes = step_data.volumes;
    auto& before = step_data.before;
    auto& candidates = step_data.candidates;

    // Independent species closure includes internal stoichiometry and physical boundary withdrawals.
    for (const auto& species : catalog.species())
    {
        std::array<double, 3> local{}, global{};
        collective_detail::collective_local_validation(*d_mesh, "Reacting species closure input",
            [&]
            {
                std::array<detail::CompensatedSum<double>, 3> sums;
                for (std::size_t owned = 0; owned < volumes.size(); ++owned)
                {
                    const auto& after = candidates[owned];
                    for (std::size_t p = 0; p < 4; ++p)
                    {
                        const auto phase = static_cast<P>(p);
                        sums[0] += before[owned].phase_amount(catalog, species.id, phase);
                        sums[1] += after.phase_amount(catalog, species.id, phase);
                        sums[2] +=
                            d_species_source_ledgers[owned].chemicalChange.phase_amount(catalog, species.id, phase);
                        sums[2] +=
                            d_species_source_ledgers[owned].externalChange.phase_amount(catalog, species.id, phase);
                        sums[2] +=
                            d_species_escape_ledgers[owned].externalChange.phase_amount(catalog, species.id, phase);
                    }
                }
                for (std::size_t i = 0; i < local.size(); ++i)
                    local[i] = narrow(sums[i].value());
            });
        Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 3, local.data(), global.data());
        const double scale = std::max({std::abs(global[0]), std::abs(global[1]), std::abs(global[2])});
        require(std::abs((global[1] - global[0]) - global[2]) <= 4096 * std::numeric_limits<double>::epsilon() * scale,
            "Accepted multispecies source/transport/escape ledger does not close.");
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::accept_species_advance(SpeciesAdvanceState& step_data)
{
    const auto time = step_data.input.time;
    const auto dt = step_data.input.dt;
    auto& number_escape = step_data.number_escape;
    auto& interphase_step = step_data.interphase_step;
    auto& candidates = step_data.candidates;
    auto& chemical_receipts = step_data.chemical_receipts;
    auto& jobs = step_data.jobs;

    commit_step(time, dt, candidates, std::move(interphase_step), chemical_receipts, std::move(number_escape));
    for (auto& job : jobs)
        if (job.task.schedule)
            d_eqmom_source_schedule[job.owned].leaves.swap(job.task.schedule->leaves);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::commit_step(scalar_type time, scalar_type dt,
    std::span<const Reacting::CellSpeciesState> candidates, species_step_sums interphase_step,
    std::span<const Reacting::ReactionLocalReceipt> chemical_receipts,
    Reacting::PopulationNumberEscapeReceipt number_escape)
{
    using reacting_species_detail::require;
    const auto& catalog = d_options.reaction_mechanism->catalog();
    publish_species_history(candidates, std::move(interphase_step), false, chemical_receipts);
    d_history_initialized = true;
    sync_all_fields();
    if constexpr (requires { d_transport_bubble_slip_volume_flux.sync_ghosts(); })
    {
        d_transport_bubble_slip_volume_flux.sync_ghosts();
        d_transport_bubble_carrier_volume_flux.sync_ghosts();
        d_transport_liquid_material_volume_flux.sync_ghosts();
    }
    collective_detail::collective_local_validation(*d_mesh, "Reacting accepted interval receipt",
        [&]
        {
            require(d_species_event_receipt.schema_fingerprint == catalog.fingerprint() &&
                        d_species_event_receipt.initialization_generation == d_species_generation &&
                        d_species_event_receipt.revision != std::numeric_limits<std::uint64_t>::max() &&
                        d_species_publication_nonce != std::numeric_limits<std::uint64_t>::max() &&
                        std::isfinite(time - dt) && time > time - dt,
                "Reacting accepted interval receipt is invalid or exhausted.");
        });
    collective_detail::require_uniform_value(
        *d_mesh, d_species_event_receipt.revision, "Reacting accepted event revision");
    collective_detail::require_uniform_value(
        *d_mesh, d_species_publication_nonce, "Reacting publication nonce allocator");
    collective_detail::require_uniform_value(*d_mesh, time, "Reacting accepted interval end");
    collective_detail::require_uniform_value(*d_mesh, dt, "Reacting accepted interval duration");
    d_species_event_receipt = {true, d_species_event_receipt.revision + 1, d_species_generation, catalog.fingerprint(),
        time, dt, ++d_species_publication_nonce};
    d_liquid_transport_volume_receipt.event = d_species_event_receipt;
    number_escape.event = d_species_event_receipt;
    d_population_escape_receipt = std::move(number_escape);
}

} // namespace SimpleFluid
