/** @file ReactingSpeciesSource.tcc
 * @brief Cell chemistry, exact source endpoints, and accepted local histories.
 */
#include "equations/details/ReactingSpeciesAdvanceState.hh"

#include "equations/details/ReactingSpeciesArithmetic.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <ranges>
#include <utility>

namespace SimpleFluid
{
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::prepare_species_candidates(SpeciesAdvanceState& step_data)
{
    const auto& catalog = d_options.reaction_mechanism->catalog();
    auto& volumes = step_data.volumes;
    auto& interphase_step = step_data.interphase_step;
    auto& chemical_receipts = step_data.chemical_receipts;
    auto& transportedGas = step_data.transportedGas;
    auto& transportedMaterial = step_data.transportedMaterial;

    collective_detail::collective_local_validation(*d_mesh, "Reacting history scratch",
        [&]
        {
            interphase_step.resize(catalog.species().size() * (4 + d_options.population_ids.size()));
            chemical_receipts.resize(volumes.size());
            transportedGas.resize(volumes.size());
            transportedMaterial.resize(volumes.size());
            d_species_source_ledgers.resize(volumes.size());
            d_species_population_ledgers.resize(volumes.size());
            if (d_options.bouss_reference)
                d_bouss_receipts.resize(volumes.size());
        });
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::record_interphase(
    SpeciesAdvanceState& step_data, const BubbleGasPhysics::MultispeciesPopulationPacket& packet)
{
    using P = Reacting::SpeciesPhase;
    const auto& catalog = d_options.reaction_mechanism->catalog();
    auto& interphase_step = step_data.interphase_step;

    // Only accepted packets enter gross interphase histories. Rejected retries
    // cannot debit donors or increment diagnostic events.
    for (const auto& transfer : packet.transfers)
    {
        const auto donor = species_compartment_index(transfer.species, transfer.donor, transfer.donorPopulation);
        const auto receiver =
            species_compartment_index(transfer.species, transfer.receiver, transfer.receiverPopulation);
        interphase_step[donor].source_change += -transfer.moles;
        interphase_step[receiver].source_change += transfer.moles;
        const auto s = catalog.index(transfer.species);
        const bool donor_gas = transfer.donor != P::Liquid;
        const bool receiver_gas = transfer.receiver != P::Liquid;
        const bool donor_solution = transfer.donor == P::Liquid || transfer.donor == P::Dissolved;
        const bool receiver_solution = transfer.receiver == P::Liquid || transfer.receiver == P::Dissolved;
        if (donor_gas != receiver_gas)
            interphase_step[s].gas_subset_source += receiver_gas ? transfer.moles : -transfer.moles;
        if (donor_solution != receiver_solution)
            interphase_step[s].solution_subset_source += receiver_solution ? transfer.moles : -transfer.moles;
        interphase_step[donor].amount[Reacting::history_detail::InterphaseOutflow] += transfer.moles;
        interphase_step[receiver].amount[Reacting::history_detail::InterphaseInflow] += transfer.moles;
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::finalize_species_cell(
    SpeciesAdvanceState& step_data, std::size_t owned, SpeciesCellAdvance& cell_data, bool detached)
{
    using reacting_species_detail::narrow;
    using reacting_species_detail::require;
    using P = Reacting::SpeciesPhase;
    const auto& catalog = d_options.reaction_mechanism->catalog();
    auto& escapedEnergy = step_data.escapedEnergy;
    auto& escapedMass = step_data.escapedMass;
    auto& candidates = step_data.candidates;
    auto& candidateNumbers = step_data.candidateNumbers;
    auto& state = cell_data.state;
    auto& numbers = cell_data.numbers;
    auto& bouss = cell_data.bouss;
    auto& populationLedger = cell_data.populationLedger;
    auto& changes = cell_data.changes;
    auto& substeps = cell_data.substeps;

    std::size_t i = 0;
    for (auto& value : populationLedger.chemicalChange.amounts)
        value = narrow(changes[i++].value());
    for (auto& population : populationLedger.chemicalChange.dispersedPopulations)
        for (auto& value : population.amounts)
            value = narrow(changes[i++].value());
    if (bouss)
        for (const auto& transfer : bouss->transfers)
        {
            const auto add = [&](P phase, std::string_view population, double change)
            {
                const auto species = catalog.index(transfer.species);
                double* target = nullptr;
                if (population.empty())
                    target = &populationLedger.chemicalChange
                                  .amounts[static_cast<std::size_t>(phase) * catalog.species().size() + species];
                else
                {
                    const auto p = std::ranges::find(populationLedger.chemicalChange.dispersedPopulations, population,
                        &Reacting::SpeciesPopulationState::id);
                    require(p != populationLedger.chemicalChange.dispersedPopulations.end(),
                        "Vapor phase receipt names an absent population.");
                    target = &p->amounts[species];
                }
                detail::CompensatedSum<double> amount;
                amount += *target;
                amount += change;
                *target = narrow(amount.value());
            };
            add(transfer.donor, transfer.donorPopulation, -transfer.moles);
            add(transfer.receiver, transfer.receiverPopulation, transfer.moles);
        }
    populationLedger.substeps = substeps;
    d_species_population_ledgers[owned] = std::move(populationLedger);
    if (detached)
    {
        candidates[owned] = std::move(state);
        candidateNumbers[owned] = std::move(numbers);
    }
    else
    {
        candidates.push_back(std::move(state));
        candidateNumbers.push_back(std::move(numbers));
    }
    d_species_escape_ledgers[owned].externalMass = narrow(escapedMass[owned].value());
    d_species_escape_ledgers[owned].transferEnergy = narrow(escapedEnergy[owned].value());
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::visit_species_candidates(SpeciesAdvanceState& step_data, bool detached)
{
    const auto time = step_data.input.time;
    const auto dt = step_data.input.dt;
    const auto& temperature = step_data.input.temperature;
    auto& volumes = step_data.volumes;
    auto& candidates = step_data.candidates;
    auto& candidateNumbers = step_data.candidateNumbers;
    auto& transportedGas = step_data.transportedGas;
    auto& transportedMaterial = step_data.transportedMaterial;
    auto& visiting = step_data.visiting;
    const auto& catalog = d_options.reaction_mechanism->catalog();

    if (detached)
    {
        candidates.resize(volumes.size());
        candidateNumbers.resize(volumes.size());
    }
    const reacting_species_detail::OwnedSpeciesReadView species_view(*this, volumes.size());
    const reacting_species_detail::OwnedPopulationNumberReadView number_view(*this, volumes.size());
    for (std::size_t owned = 0; owned < volumes.size(); ++owned)
    {
        visiting = owned;
        const auto cell = static_cast<local_ordinal_type>(owned);
        SpeciesCellAdvance cell_data;
        cell_data.state = species_view.state(owned, volumes[owned]);
        cell_data.numbers = number_view.numbers(owned, volumes[owned]);
        const auto transportedNumbers = cell_data.numbers;
        cell_data.environment = species_environment(cell, time - dt, temperature.value(cell), volumes[owned]);
        transportedGas[owned] = d_alpha_g.value(cell);
        transportedMaterial[owned] = d_alpha_l.value(cell) + d_alpha_g.value(cell);
        const Reacting::ReactionContext context{catalog, cell_data.state, cell_data.environment};
        const auto source =
            d_options.species_source ? d_options.species_source(context, dt) : Reacting::ReactionSourceInput{};
        const auto chemistry = advance_species_chemistry(step_data.input, owned, cell_data, source);
        record_chemistry_receipt(step_data, owned, cell_data, chemistry);
        initialize_population_endpoints(cell_data, transportedNumbers, chemistry.localReceipt);
        if (step_data.eqmom)
        {
            if (advance_eqmom_cell(step_data, owned, cell_data, detached))
                continue;
        }
        else
            advance_ordinary_population(step_data, owned, cell_data);
        finalize_species_cell(step_data, owned, cell_data, detached);
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
Reacting::ReactionAdvance ReactingGasModel<Pack, MeshType>::advance_species_chemistry(const SpeciesAdvanceInput& input,
    std::size_t owned, SpeciesCellAdvance& cell_data, const Reacting::ReactionSourceInput& source)
{
    using reacting_species_detail::require;
    using P = Reacting::SpeciesPhase;
    const auto& catalog = d_options.reaction_mechanism->catalog();
    const auto dt = input.dt;
    const auto wall_heat = input.wall_heat;
    auto& state = cell_data.state;
    auto& numbers = cell_data.numbers;
    auto& environment = cell_data.environment;
    auto& bouss = cell_data.bouss;

    Reacting::ReactionAdvance chemistry;
    if (d_options.bouss_reference)
    {
        bouss = Reacting::advance_bouss_sources(*d_options.reaction_mechanism, *d_options.bouss_reference,
            *d_options.bouss_sources, state, numbers, environment, dt, d_options.alpha_max, source,
            d_options.reaction_advance, wall_heat ? &(*wall_heat)[owned] : nullptr);
        chemistry = bouss->chemistry;
        state = bouss->state;
        numbers = bouss->numbers;
        d_bouss_receipts[owned] = {bouss->admissions, bouss->vapor, bouss->numberEvents,
            Reacting::bouss_configuration_signature(*d_options.bouss_reference, *d_options.bouss_sources),
            bouss->thermalContributions};
    }
    else
    {
        chemistry = Reacting::advance_reactions(
            *d_options.reaction_mechanism, state, environment, dt, source, d_options.reaction_advance);
        state = chemistry.state;
    }
    if (d_options.source_schedule == ReactingSourceSchedule::PrescribedCarrierAfterTemperature)
        for (const auto& species : catalog.species())
            require(state.amount(catalog, species.id, P::Liquid) == 0.0 &&
                        state.amount(catalog, species.id, P::Dissolved) == 0.0,
                "Post-temperature chemistry cannot create finite Liquid or Dissolved stock.");
    return chemistry;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::record_chemistry_receipt(SpeciesAdvanceState& step_data, std::size_t owned,
    const SpeciesCellAdvance& cell_data, const Reacting::ReactionAdvance& chemistry)
{
    using reacting_species_detail::narrow;
    using reacting_species_detail::require;
    using P = Reacting::SpeciesPhase;
    const auto& catalog = d_options.reaction_mechanism->catalog();
    const auto dt = step_data.input.dt;
    const auto& bouss = cell_data.bouss;
    auto& interphase_step = step_data.interphase_step;
    auto& chemical_receipts = step_data.chemical_receipts;

    d_species_source_ledgers[owned] = chemistry.ledger;
    // Reporting ledgers may round away a channel before a later physical cancellation.
    // Accumulate the accepted local receipt and each original reservoir packet before one division.
    const auto& raw = chemistry.localReceipt;
    chemical_receipts[owned] = raw; // Transient exact keyed chemistry input to accepted history.
    require(raw.schemaFingerprint == catalog.fingerprint() &&
                raw.reactionHeatContributions.size() == d_options.reaction_mechanism->reactions().size(),
        "Field thermal receipt does not match its mechanism/schema.");
    if (d_options.source_schedule == ReactingSourceSchedule::PrescribedCarrierAfterTemperature)
    {
        require(detail::binary64::storage_sum(raw.externalHeat).value() == 0 &&
                    std::ranges::all_of(raw.reactionHeatContributions,
                        [](const auto& heat) { return detail::binary64::storage_sum(heat).value() == 0; }) &&
                    std::ranges::all_of(chemistry.ledger.externalTransfers,
                        [](const auto& transfer) { return transfer.energy == 0.0; }),
            "Post-temperature gas references require exactly zero applied source heat "
            "in every channel.");
    }
    detail::CompensatedSum<double> thermalEnergy;
    if (bouss)
    {
        for (const auto contribution : bouss->thermalContributions)
            for (const double term : detail::binary64::split_storage(contribution))
                thermalEnergy += term;
    }
    else
    {
        thermalEnergy.append(detail::binary64::storage_sum(raw.externalHeat));
        for (const auto& heat : raw.reactionHeatContributions)
            thermalEnergy.append(detail::binary64::storage_sum(heat));
        for (const auto& transfer : chemistry.ledger.externalTransfers)
            thermalEnergy += transfer.energy;
    }
    const double volume = step_data.volumes[owned];
    require(std::isfinite(dt) && dt > 0 && std::isfinite(volume) && volume > 0,
        "Field thermal source needs finite positive time and volume.");
    const auto rate = [&](double amount, double factor = 1)
    { return detail::binary64::product({amount, factor}, dt, detail::binary64::default_tolerance, volume); };
    d_species_thermal_source.owned_write_view()(owned, 0) = rate(thermalEnergy.value());
    if (bouss)
    {
        const auto& vapor = bouss->vapor;
        const double molarVolume =
            d_options.bouss_sources->vapor
                ? d_options.bouss_reference->gasMolarVolumes[catalog.index(d_options.bouss_sources->vapor->solvent)]
                : 0;
        const std::array values{rate(vapor.evaporation), rate(vapor.condensation), rate(vapor.latentEnergy),
            rate(vapor.sensibleEnergy), rate(vapor.evaporation - vapor.condensation, molarVolume)};
        for (std::size_t field = 0; field < values.size(); ++field)
            d_bouss_diagnostics[field]->owned_write_view()(owned, 0) = narrow(values[field]);
    }
    if (bouss)
        for (const auto& transfer : bouss->transfers)
        {
            const auto donor = species_compartment_index(transfer.species, transfer.donor, transfer.donorPopulation);
            const auto receiver =
                species_compartment_index(transfer.species, transfer.receiver, transfer.receiverPopulation);
            interphase_step[donor].source_change += -transfer.moles;
            interphase_step[receiver].source_change += transfer.moles;
            const auto species = catalog.index(transfer.species);
            const double intoGas = transfer.receiver == P::Liquid ? -transfer.moles : transfer.moles;
            interphase_step[species].gas_subset_source += intoGas;
            interphase_step[species].solution_subset_source += -intoGas;
            interphase_step[donor].amount[Reacting::history_detail::InterphaseOutflow] += transfer.moles;
            interphase_step[receiver].amount[Reacting::history_detail::InterphaseInflow] += transfer.moles;
        }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::initialize_population_endpoints(SpeciesCellAdvance& cell_data,
    const std::vector<BubbleGasPhysics::PopulationNumberState>& transportedNumbers,
    const Reacting::ReactionLocalReceipt& raw)
{
    using reacting_species_detail::narrow;
    using reacting_species_detail::require;
    const auto& catalog = d_options.reaction_mechanism->catalog();
    auto& state = cell_data.state;
    auto& numbers = cell_data.numbers;
    auto& bouss = cell_data.bouss;
    auto& populationLedger = cell_data.populationLedger;
    auto& populationInitial = cell_data.populationInitial;
    auto& initialNumbers = cell_data.initialNumbers;
    auto& countEndpoints = cell_data.countEndpoints;
    auto& changes = cell_data.changes;
    auto& materialEndpoints = cell_data.materialEndpoints;

    populationLedger.chemicalChange = reacting_species_detail::zero_like(state);
    populationLedger.externalChange = reacting_species_detail::zero_like(state);
    populationInitial = state;
    initialNumbers = numbers;
    countEndpoints.resize(numbers.size());
    require(transportedNumbers.size() == numbers.size(), "Bouss source changed population count shape.");
    for (std::size_t p = 0; p < numbers.size(); ++p)
    {
        require(transportedNumbers[p].population == numbers[p].population,
            "Bouss source changed population count identity.");
        countEndpoints[p] += transportedNumbers[p].number;
    }
    if (bouss)
        for (const auto& event : bouss->numberEvents)
        {
            const auto found =
                std::ranges::find(numbers, event.population, &BubbleGasPhysics::PopulationNumberState::population);
            require(found != numbers.end(), "Bouss count source names an unknown population.");
            auto& endpoint = countEndpoints[static_cast<std::size_t>(found - numbers.begin())];
            endpoint += -event.deaths;
            endpoint += event.births;
        }
    for (std::size_t p = 0; p < numbers.size(); ++p)
        require(countEndpoints[p].value() >= 0 && narrow(countEndpoints[p].value()) == numbers[p].number,
            "Bouss raw source count does not project to its actual count state.");
    changes.resize(state.amounts.size() + state.dispersedPopulations.size() * catalog.species().size());
    materialEndpoints = changes;
    require(raw.postSourceAmounts.size() == materialEndpoints.size(),
        "Raw source endpoint has the wrong compartment schema.");
    for (std::size_t slot = 0; slot < materialEndpoints.size(); ++slot)
    {
        const auto& parts = raw.postSourceAmounts[slot];
        require(std::isfinite(parts[0]) && std::isfinite(parts[1]), "Raw source endpoint contains a nonfinite part.");
        materialEndpoints[slot] = detail::binary64::storage_sum(parts);
    }
    // Chemistry receipt excludes paired vapor. Append each
    // actual source transfer once, before population donors.
    if (bouss)
        for (const auto& transfer : bouss->transfers)
        {
            materialEndpoints[species_compartment_index(transfer.species, transfer.donor, transfer.donorPopulation)] +=
                -transfer.moles;
            materialEndpoints[species_compartment_index(
                transfer.species, transfer.receiver, transfer.receiverPopulation)] += transfer.moles;
        }
    std::size_t initialSlot = 0;
    const auto validateMaterial = [&](double represented)
    {
        const auto amount = materialEndpoints[initialSlot++].value();
        require(std::isfinite(amount) && amount >= 0 && narrow(amount) == represented,
            "Raw source/vapor endpoint does not project to its actual state.");
    };
    for (const auto value : state.amounts)
        validateMaterial(value);
    for (const auto& population : state.dispersedPopulations)
        for (const auto value : population.amounts)
            validateMaterial(value);
}

} // namespace SimpleFluid
