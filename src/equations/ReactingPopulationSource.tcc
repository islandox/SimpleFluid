/** @file ReactingPopulationSource.tcc
 * @brief Ordinary population proposals, donor reservation, raw replay, and source retries.
 */
#include "equations/details/ReactingSpeciesAdvanceState.hh"

#include "equations/details/ReactingSpeciesArithmetic.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace SimpleFluid
{
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
std::pair<Reacting::ReactionEnvironment, BubbleGasPhysics::MultispeciesPopulationPacket>
ReactingGasModel<Pack, MeshType>::propose_population_stage(const SpeciesAdvanceInput& input, local_ordinal_type cell,
    const Reacting::ReactionEnvironment& environment, const Reacting::CellSpeciesState& stageState,
    const std::vector<BubbleGasPhysics::PopulationNumberState>& stageNumbers, double elapsed, double step,
    bool provisional)
{
    using reacting_species_detail::require;
    using P = Reacting::SpeciesPhase;
    const auto& catalog = d_options.reaction_mechanism->catalog();

    try
    {
        auto stageEnvironment = environment;
        stageEnvironment.time = environment.time + elapsed;
        require(stageEnvironment.time + step > stageEnvironment.time,
            "Population callback interval cannot advance representable absolute time.");
        std::vector<double> stageLiquid(catalog.species().size());
        for (std::size_t s = 0; s < stageLiquid.size(); ++s)
            stageLiquid[s] = stageState.amount(catalog, catalog.species()[s].id, P::Liquid) +
                             stageState.amount(catalog, catalog.species()[s].id, P::Dissolved);
        stageEnvironment.liquidVolume =
            reacting_species_detail::total(stageLiquid) > 0.0
                ? reacting_species_detail::mass(catalog, stageLiquid) /
                      reacting_species_detail::liquid_density(
                          d_options, stageEnvironment.temperature, stageEnvironment.absolutePressure, stageLiquid)
                : 0.0;
        const auto conditions = population_conditions(stageState, stageNumbers, stageEnvironment);
        const Reacting::ReactionContext stageContext{catalog, stageState, stageEnvironment};
        // Recompute drift from this source stage's bubble state, using the same
        // configured carrier properties as transport rather than a frozen old slip.
        auto packet = population_packet(stageContext, conditions, step, input.material.density.value(cell),
            input.material.dynamic_viscosity.value(cell));
        if (d_options.bouss_reference && d_options.bouss_sources->vapor)
            for (const auto& transfer : packet.transfers)
            {
                const auto solution = [](P phase) { return phase == P::Liquid || phase == P::Dissolved; };
                require(transfer.species != d_options.bouss_sources->vapor->solvent ||
                            solution(transfer.donor) == solution(transfer.receiver),
                    "Bound solvent phase change must use its coordinated latent owner, "
                    "not a population packet with no thermal channel.");
            }
        return std::pair{std::move(stageEnvironment), std::move(packet)};
    }
    catch (const std::domain_error& error)
    {
        if (!provisional)
            throw;
        // The input state must satisfy the constitutive domain. A state
        // produced on a provisional grid can be retried on a finer grid.
        throw std::runtime_error(std::string("Provisional population stage: ") + error.what());
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
BubbleGasPhysics::MultispeciesPopulationResult ReactingGasModel<Pack, MeshType>::solve_population_stage(
    const Reacting::CellSpeciesState& stageState,
    const std::vector<BubbleGasPhysics::PopulationNumberState>& stageNumbers,
    const Reacting::ReactionEnvironment& stageEnvironment, const BubbleGasPhysics::MultispeciesPopulationPacket& packet)
{
    const auto& catalog = d_options.reaction_mechanism->catalog();

    return d_options.bouss_reference ? Reacting::advance_bouss_population_exchange(catalog, *d_options.bouss_reference,
                                           stageState, stageNumbers, stageEnvironment, d_options.alpha_max, packet)
                                     : BubbleGasPhysics::advance_multispecies_population_exchange(
                                           catalog, stageState, stageNumbers, stageEnvironment, packet);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::reserve_population_counts(
    const SpeciesCellAdvance& cell_data, const BubbleGasPhysics::MultispeciesPopulationPacket& packet)
{
    using reacting_species_detail::require;
    auto& numbers = cell_data.numbers;
    auto& countEndpoints = cell_data.countEndpoints;

    // Reserve this packet's gross deaths from
    // current raw stock before any incoming birth.
    auto countDonors = countEndpoints;
    for (const auto& event : packet.numberEvents)
    {
        const auto found =
            std::ranges::find(numbers, event.population, &BubbleGasPhysics::PopulationNumberState::population);
        require(found != numbers.end() && std::isfinite(event.deaths) && event.deaths >= 0,
            "Population count donor event is invalid.");
        countDonors[static_cast<std::size_t>(found - numbers.begin())] += -event.deaths;
    }
    for (const auto& donor : countDonors)
        if (!std::isfinite(donor.value()) || donor.value() < 0)
            throw std::runtime_error("Population deaths overdraw raw pre-packet count stock.");
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::check_population_stage_accuracy(const SpeciesAdvanceInput& input,
    local_ordinal_type cell, const SpeciesCellAdvance& cell_data, double elapsed, double step, double accuracy,
    const BubbleGasPhysics::MultispeciesPopulationPacket& packet,
    const BubbleGasPhysics::MultispeciesPopulationResult& result)
{
    const auto& catalog = d_options.reaction_mechanism->catalog();
    auto& state = cell_data.state;
    auto& numbers = cell_data.numbers;

    const auto hasEvents = [](const auto& packet) { return !packet.transfers.empty() || !packet.numberEvents.empty(); };
    const auto half = step * 0.5;
    const auto [firstEnvironment, firstPacket] =
        propose_population_stage(input, cell, cell_data.environment, state, numbers, elapsed, half, true);
    std::optional<BubbleGasPhysics::MultispeciesPopulationResult> midpoint;
    if (hasEvents(firstPacket))
        midpoint = solve_population_stage(state, numbers, firstEnvironment, firstPacket);
    const auto& midState = midpoint ? midpoint->state : state;
    const auto& midNumbers = midpoint ? midpoint->numbers : numbers;
    const auto [secondEnvironment, secondPacket] =
        propose_population_stage(input, cell, cell_data.environment, midState, midNumbers, elapsed + half, half, true);
    if (hasEvents(packet) || midpoint || hasEvents(secondPacket))
    {
        const auto fine = solve_population_stage(midState, midNumbers, secondEnvironment, secondPacket);
        if (!reacting_species_detail::population_stage_accurate(
                catalog, state, numbers, result, fine, accuracy, step / input.dt))
            throw std::runtime_error("Population source stage exceeds its local error tolerance.");
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::replay_population_stage(SpeciesCellAdvance& cell_data, double volume,
    const BubbleGasPhysics::MultispeciesPopulationPacket& packet,
    const BubbleGasPhysics::MultispeciesPopulationResult& result)
{
    using reacting_species_detail::narrow;
    using reacting_species_detail::require;
    auto& state = cell_data.state;
    auto& numbers = cell_data.numbers;
    auto& populationInitial = cell_data.populationInitial;
    auto& initialNumbers = cell_data.initialNumbers;
    auto& countEndpoints = cell_data.countEndpoints;
    auto& changes = cell_data.changes;
    auto& materialEndpoints = cell_data.materialEndpoints;

    auto acceptedChanges = changes;
    auto acceptedMaterial = materialEndpoints;
    auto donorMargins = materialEndpoints;
    auto acceptedCounts = countEndpoints;
    // The pure kernel creates one reaction per original transfer slot,
    // with no admission/scaling. Reporting net chemicalChange is NOT a receipt.
    require(result.ledger.reactionExtents.size() == packet.transfers.size(),
        "Population material receipt changed its original transfer dimensions.");
    for (std::size_t event = 0; event < packet.transfers.size(); ++event)
    {
        const auto& transfer = packet.transfers[event];
        require(std::isfinite(transfer.moles) && transfer.moles >= 0 &&
                    result.ledger.reactionExtents[event] == transfer.moles,
            "Population material receipt changed an accepted original transfer.");
        const auto donor = species_compartment_index(transfer.species, transfer.donor, transfer.donorPopulation);
        const auto receiver =
            species_compartment_index(transfer.species, transfer.receiver, transfer.receiverPopulation);
        const auto amount = transfer.moles;
        donorMargins[donor] += -amount; // Never credit incoming material to a gross donor.
        acceptedMaterial[donor] += -amount;
        acceptedMaterial[receiver] += amount;
        acceptedChanges[donor] += -amount;
        acceptedChanges[receiver] += amount;
    }
    for (const auto& margin : donorMargins)
        if (!std::isfinite(margin.value()) || margin.value() < 0)
            throw std::runtime_error("Raw population transfers overdraw an original material donor.");
    auto acceptedState = populationInitial;
    require(result.state.amounts.size() == acceptedState.amounts.size() &&
                result.state.dispersedPopulations.size() == acceptedState.dispersedPopulations.size(),
        "Population sequential material state changed its compartment schema.");
    std::size_t i = 0;
    const auto endpoint = [&](std::size_t index, double sequential)
    {
        const auto wide = acceptedMaterial[index].value();
        if (!std::isfinite(wide) || wide < 0)
            throw std::runtime_error("Raw population material endpoint is negative or nonfinite.");
        const auto value = narrow(wide);
        const auto density = static_cast<double>(wide / volume);
        if (value < 0 || (wide > 0 && (value == 0 || density == 0 || !std::isfinite(density))))
            throw std::runtime_error("Raw population material endpoint cannot be "
                                     "represented by its stored field.");
        require(std::isfinite(sequential) && sequential >= 0 && ((value == 0) == (sequential == 0)),
            "Raw population material replay changed an empty/nonempty sequential state.");
        require(detail::binary64::close(wide, sequential, 64 * detail::binary64::epsilon),
            "Raw population material replay differs from its actual sequential state.");
        return value;
    };
    for (auto& value : acceptedState.amounts)
    {
        value = endpoint(i, result.state.amounts[i]);
        ++i;
    }
    for (std::size_t population = 0; population < acceptedState.dispersedPopulations.size(); ++population)
    {
        auto& output = acceptedState.dispersedPopulations[population];
        const auto& sequential = result.state.dispersedPopulations[population];
        require(output.id == sequential.id && output.amounts.size() == sequential.amounts.size(),
            "Population sequential material state changed a configured bin.");
        for (std::size_t species = 0; species < output.amounts.size(); ++species)
            output.amounts[species] = endpoint(i++, sequential.amounts[species]);
    }
    auto acceptedNumbers = initialNumbers;
    require(
        result.localNumberChanges.size() == acceptedNumbers.size() && result.numbers.size() == acceptedNumbers.size(),
        "Population raw number receipt has the wrong dimensions.");
    for (std::size_t p = 0; p < acceptedNumbers.size(); ++p)
    {
        const auto& raw = result.localNumberChanges[p];
        require(
            std::isfinite(raw.high) && std::isfinite(raw.correction), "Population raw number receipt is nonfinite.");
        acceptedCounts[p].append(detail::binary64::storage_sum(std::array{raw.high, raw.correction}));
        const auto wide = acceptedCounts[p].value();
        acceptedNumbers[p].number = narrow(wide);
        if (acceptedNumbers[p].number < 0 || (wide > 0 && acceptedNumbers[p].number == 0))
            throw std::runtime_error("Accumulated population count endpoint is invalid or unrepresentable.");
        const double sequential = result.numbers[p].number;
        require(result.numbers[p].population == acceptedNumbers[p].population,
            "Population raw number receipt changed its configured identity.");
        require(std::isfinite(sequential) && sequential >= 0 && ((acceptedNumbers[p].number == 0) == (sequential == 0)),
            "Population raw count replay changed an empty/nonempty sequential state.");
        require(detail::binary64::close(wide, sequential, 64 * detail::binary64::epsilon),
            "Population raw count replay differs from its actual sequential state.");
    }
    changes = std::move(acceptedChanges);
    materialEndpoints = std::move(acceptedMaterial);
    countEndpoints = std::move(acceptedCounts);
    state = std::move(acceptedState);
    numbers = std::move(acceptedNumbers);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
BubbleGasPhysics::MultispeciesPopulationPacket ReactingGasModel<Pack, MeshType>::advance_population_stage(
    const SpeciesAdvanceState& step_data, std::size_t owned, SpeciesCellAdvance& cell_data, double elapsed, double step,
    double accuracy)
{
    using reacting_species_detail::require;

    require(step > 0.0 && elapsed + step > elapsed, "Population step cannot advance representable time.");
    const auto cell = static_cast<local_ordinal_type>(owned);
    auto [stageEnvironment, packet] = propose_population_stage(step_data.input, cell, cell_data.environment,
        cell_data.state, cell_data.numbers, elapsed, step, accuracy > 0 && elapsed > 0.0);
    reserve_population_counts(cell_data, packet);
    const auto result = solve_population_stage(cell_data.state, cell_data.numbers, stageEnvironment, packet);
    if (accuracy > 0)
        check_population_stage_accuracy(step_data.input, cell, cell_data, elapsed, step, accuracy, packet, result);
    replay_population_stage(cell_data, step_data.volumes[owned], packet, result);
    return packet;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::advance_ordinary_population(
    SpeciesAdvanceState& step_data, std::size_t owned, SpeciesCellAdvance& cell_data)
{
    using reacting_species_detail::require;
    const auto dt = step_data.input.dt;
    auto& state = cell_data.state;
    auto& numbers = cell_data.numbers;
    auto& populationLedger = cell_data.populationLedger;
    auto& populationInitial = cell_data.populationInitial;
    auto& initialNumbers = cell_data.initialNumbers;
    auto& countEndpoints = cell_data.countEndpoints;
    auto& changes = cell_data.changes;
    auto& materialEndpoints = cell_data.materialEndpoints;
    auto& substeps = cell_data.substeps;

    const auto accuracy = d_options.population_substep_relative_tolerance;
    if (accuracy > 0)
    {
        // Refine the whole local grid so all packets in this cell use one schedule.
        // Only a completed grid can publish events to the shared step ledger.
        const auto initialMaterial = materialEndpoints;
        const auto initialCounts = countEndpoints;
        const auto initialChanges = changes;
        auto stages = d_population_substep_schedule.empty() ? std::size_t{1} : d_population_substep_schedule[owned];
        for (;;)
        {
            std::vector<BubbleGasPhysics::MultispeciesPopulationPacket> packets;
            try
            {
                double elapsed = 0.0;
                for (std::size_t stage = 1; stage <= stages; ++stage)
                {
                    const auto end = dt * (static_cast<double>(stage) / static_cast<double>(stages));
                    auto packet =
                        advance_population_stage(step_data, owned, cell_data, elapsed, end - elapsed, accuracy);
                    if (!packet.transfers.empty())
                        packets.push_back(std::move(packet));
                    elapsed = end;
                }
            }
            catch (const std::runtime_error&)
            {
                if (populationLedger.retries >= d_options.reaction_advance.maximumRetries ||
                    stages > static_cast<std::size_t>(d_options.max_subcycles) / 2)
                    throw;
                ++populationLedger.retries;
                stages *= 2;
                changes = initialChanges;
                materialEndpoints = initialMaterial;
                countEndpoints = initialCounts;
                state = populationInitial;
                numbers = initialNumbers;
                continue;
            }
            for (const auto& packet : packets)
                record_interphase(step_data, packet);
            substeps = stages;
            if (!d_population_substep_schedule.empty())
                d_population_substep_schedule[owned] = stages;
            break;
        }
    }
    else
    {
        double elapsed = 0.0, next = dt;
        while (elapsed < dt)
        {
            require(substeps < static_cast<std::size_t>(d_options.max_subcycles),
                "Population local subcycle limit exceeded.");
            double step = std::min(next, dt - elapsed);
            std::size_t retries = 0;
            for (;;)
            {
                try
                {
                    record_interphase(
                        step_data, advance_population_stage(step_data, owned, cell_data, elapsed, step, accuracy));
                    ++substeps;
                    elapsed = step == dt - elapsed ? dt : elapsed + step;
                    next = std::min(dt, 2 * step);
                    break;
                }
                catch (const std::runtime_error&)
                {
                    if (retries++ >= d_options.reaction_advance.maximumRetries)
                        throw;
                    ++populationLedger.retries;
                    step *= 0.5;
                }
            }
        }
    }
}

} // namespace SimpleFluid
