/** @file ReactingEqmomSource.tcc
 * @brief EQMOM source admission, detached evaluation, and owner-side ordered fold.
 */
#include "equations/details/ReactingSpeciesAdvanceState.hh"

#include "MoM/details/EqmomNodePreview.hh"
#include "equations/details/EqmomPanelTrace.hh"
#include "equations/details/EqmomReplay.hh"
#include "equations/details/ReactingSpeciesArithmetic.hh"

#include <algorithm>
#include <atomic>
#include <concepts>
#include <exception>
#include <new>
#include <stdexcept>
#include <utility>

namespace SimpleFluid
{
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::apply_eqmom_cell(SpeciesAdvanceState& step_data, std::size_t owned,
    SpeciesCellAdvance& cell_data, const Reacting::eqmom_source_detail::BoussinesqSourceReceipts& receipts,
    Reacting::EqmomPopulationAdvance& result)
{
    using reacting_species_detail::require;
    using P = Reacting::SpeciesPhase;
    const auto& catalog = d_options.reaction_mechanism->catalog();
    auto& state = cell_data.state;
    auto& numbers = cell_data.numbers;
    auto& populationLedger = cell_data.populationLedger;
    auto& changes = cell_data.changes;
    auto& substeps = cell_data.substeps;

    BubbleGasPhysics::MultispeciesPopulationPacket packet;
    const std::string& population = d_options.population_ids.front();
    const auto book_exchange = [&](std::size_t s, double amount)
    {
        if (amount == 0.)
            return;
        const auto id = catalog.species()[s].id;
        changes[species_compartment_index(id, P::Dissolved, {})] += -amount;
        changes[species_compartment_index(id, P::Dispersed, population)] += amount;
        packet.transfers.push_back(
            amount > 0.
                ? BubbleGasPhysics::SpeciesPhaseTransfer{id, P::Dissolved, P::Dispersed, {}, population, amount}
                : BubbleGasPhysics::SpeciesPhaseTransfer{id, P::Dispersed, P::Dissolved, population, {}, -amount});
    };
    require(receipts.dissolved_counterparts, "Boussinesq EQMOM source transfers require a dissolved counterpart.");
    for (const auto& exchange : receipts.exchanges)
        book_exchange(exchange.species, exchange.family_moles);
    populationLedger.eqmom_reduced_substeps += receipts.reduced_substeps;
    populationLedger.eqmom_lower_exit_count = receipts.lower_exit_count;
    record_interphase(step_data, packet);
    state = std::move(result.endpoint->species);
    numbers.front().number = result.endpoint->population.number;
    d_eqmom_shapes[owned] = std::move(result.endpoint->population.shape);
    substeps = receipts.substeps;
    populationLedger.retries = result.refinements;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
bool ReactingGasModel<Pack, MeshType>::advance_eqmom_cell(
    SpeciesAdvanceState& step_data, std::size_t owned, SpeciesCellAdvance& cell_data, bool detached)
{
    using P = Reacting::SpeciesPhase;
    namespace Eqmom = Reacting::eqmom_source_detail;
    const auto& catalog = d_options.reaction_mechanism->catalog();
    const auto dt = step_data.input.dt;
    const auto& material = step_data.input.material;
    auto& volumes = step_data.volumes;
    auto& event_capability = step_data.event_capability;
    auto& jobs = step_data.jobs;
    auto& weights = step_data.weights;
    auto& state = cell_data.state;
    auto& numbers = cell_data.numbers;
    auto& environment = cell_data.environment;
    auto& populationLedger = cell_data.populationLedger;
    auto& changes = cell_data.changes;

    const auto cell = static_cast<local_ordinal_type>(owned);
    const auto volume = volumes[owned];
    const auto accuracy = d_options.population_substep_relative_tolerance;
    const auto& model = *d_options.eqmom;
    const auto stage_events = [&](const Reacting::CellSpeciesState& stocks, double start, double step)
    {
        auto stage_environment = environment;
        stage_environment.time = start;
        std::vector<double> liquid(catalog.species().size());
        for (std::size_t s = 0; s < liquid.size(); ++s)
        {
            const auto id = catalog.species()[s].id;
            liquid[s] = stocks.amount(catalog, id, P::Liquid) + stocks.amount(catalog, id, P::Dissolved);
        }
        const double liquid_mass = reacting_species_detail::mass(catalog, liquid);
        const double liquid_density = liquid_mass > 0
                                          ? reacting_species_detail::liquid_density(d_options, environment.temperature,
                                                environment.absolutePressure, liquid)
                                          : 0.;
        stage_environment.liquidVolume = liquid_mass > 0 ? liquid_mass / liquid_density : 0.;
        return model.events(
            {catalog, stocks, stage_environment}, step, liquid_density, material.dynamic_viscosity.value(cell));
    };
    Eqmom::StageEvents stages;
    if (detached)
        stages = Eqmom::prepare_eqmom_stages(event_capability->liquid, environment,
            material.dynamic_viscosity.value(cell), event_capability->prepare({catalog, state, environment}));
    auto batch = detached ? stages(state, environment.time, dt) : stage_events(state, environment.time, dt);
    batch.family_fingerprint = model.schema->fingerprint();
    batch.step_id = d_species_event_receipt.revision;
    batch.start_time_s = environment.time;
    batch.duration_s = dt;
    batch.bulk_volume_m3 = volume;
    if (Eqmom::active_eqmom_source(numbers.front().number, batch))
    {
        const Reacting::EqmomPopulationState start{numbers.front().number, d_eqmom_shapes[owned]};
        auto* schedule = d_eqmom_source_schedule.empty() ? nullptr : &d_eqmom_source_schedule[owned];
        auto* replay = step_data.replay_batch ? step_data.replay_batch->prepare(owned, environment.temperature,
                                                    environment.absolutePressure, environment.liquidVolume)
                                              : nullptr;
        const Reacting::EqmomSubstepControls controls{
            .source = {.minimum_overlap_transfer_mass_kg = model.minimum_overlap_transfer_mass_kg},
            .relative_tolerance = accuracy,
            .absolute_moment_tolerance = 0.,
            .beta_reduction = model.beta_reduction,
            .absolute_mass_tolerance_kg = model.absolute_mass_tolerance_kg};
        if (detached)
        {
            const auto count = schedule ? schedule->leaves.size() : 0;
            weights.push_back(std::max<std::size_t>(1, count));
            try
            {
                jobs.push_back({owned,
                    {model.schema, std::move(state), start, std::move(batch), std::move(stages),
                        schedule ? std::optional{*schedule} : std::nullopt, controls, replay},
                    std::move(numbers), std::move(populationLedger), std::move(changes), {}, {}});
            }
            catch (...)
            {
                weights.pop_back();
                throw;
            }
            return true;
        }
        const auto* beta_reduction = model.beta_reduction ? &*model.beta_reduction : nullptr;
        Reacting::eqmom_source_detail::BoussinesqSourceReceipts receipts;
        auto* stats = step_data.serial_panel_stats ? &*step_data.serial_panel_stats : nullptr;
        auto result = accuracy > 0 ? Reacting::eqmom_source_detail::advance_window_substepped(*model.schema, state,
                                         start, batch, controls, stage_events, schedule, beta_reduction, false,
                                         &receipts, nullptr, Eqmom::PositiveRulePolicy::KernelAdapted, stats, replay)
                                   : Reacting::eqmom_source_detail::advance_once(*model.schema, state, start, batch,
                                         controls.source, beta_reduction, false, &receipts, nullptr,
                                         Eqmom::PositiveRulePolicy::KernelAdapted, stats);
        if (!result.accepted())
            throw std::runtime_error("Boussinesq EQMOM population source rejected: " + result.diagnostic +
                                     " owned=" + std::to_string(owned));
        apply_eqmom_cell(step_data, owned, cell_data, receipts, result);
    }
    return false;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::report_species_source_failure(const SpeciesAdvanceState& step_data) noexcept
{
    auto& volumes = step_data.volumes;
    auto& event_capability = step_data.event_capability;
    auto& visiting = step_data.visiting;

    // Report only the certified retry's first failure to the host.
    if (step_data.replay_batch && step_data.replay_batch->provisional)
    {
        step_data.replay_batch->source_failed = true;
        return;
    }
    if (event_capability && event_capability->report_failure && visiting < volumes.size())
        try
        {
            event_capability->report_failure(visiting);
        }
        catch (...)
        {
        }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::preview_species_sources(SpeciesAdvanceState& step_data)
{
    namespace Eqmom = Reacting::eqmom_source_detail;

    const auto [event_capability, admits_prepared] = Eqmom::inspect_prepared_eqmom(d_options);
    step_data.event_capability = event_capability;
    step_data.replay_batch = Eqmom::ReplayScope::current(this);
    Eqmom::EqmomNodePreview* node = nullptr;
    if constexpr (std::same_as<Pack, DefaultTpetraTypes> && std::same_as<MeshType, MeshHandle<Pack>>)
        node = Eqmom::EqmomNodePreview::current(this);
    const bool prepared = node && node->permits(admits_prepared);
    step_data.visiting = step_data.volumes.size();
    if (prepared)
        evaluate_eqmom_jobs(step_data, *node);
    else
    {
        if (step_data.eqmom && Eqmom::panel_trace_enabled())
            step_data.serial_panel_stats.emplace();
        collective_detail::collective_local_validation(*d_mesh, "Reacting joint species and population preview",
            [&]
            {
                try
                {
                    visit_species_candidates(step_data, false);
                }
                catch (...)
                {
                    report_species_source_failure(step_data);
                    throw;
                }
            });
        if (step_data.serial_panel_stats)
            Eqmom::trace_panels(d_mesh->owned_cell_map()->getComm()->getRank(), step_data.input.time,
                step_data.input.dt, false, {&*step_data.serial_panel_stats, 1});
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::evaluate_eqmom_jobs(
    SpeciesAdvanceState& step_data, Reacting::eqmom_source_detail::EqmomNodePreview& node)
{
    namespace Eqmom = Reacting::eqmom_source_detail;
    auto& visiting = step_data.visiting;
    auto& jobs = step_data.jobs;
    auto& weights = step_data.weights;

    std::exception_ptr failure;
    try
    {
        visit_species_candidates(step_data, true);
    }
    catch (...)
    {
        failure = std::current_exception();
    }

    const bool trace = Eqmom::panel_trace_enabled();
    std::unique_ptr<Eqmom::PanelStatistics[]> counters;
    if (trace && !jobs.empty())
        counters.reset(new (std::nothrow) Eqmom::PanelStatistics[jobs.size()]);
    std::atomic<std::size_t> cutoff{jobs.size()};
    node.run(weights,
        [&](std::size_t index) noexcept
        {
            if (index >= cutoff.load(std::memory_order_relaxed))
                return;
            auto& job = jobs[index];
            try
            {
                job.result = Eqmom::evaluate_eqmom_preview(job.task, job.owned, counters ? &counters[index] : nullptr);
            }
            catch (...)
            {
                job.failure = std::current_exception();
                auto limit = cutoff.load(std::memory_order_relaxed);
                while (index < limit && !cutoff.compare_exchange_weak(limit, index, std::memory_order_relaxed))
                {
                }
            }
        });

    // Preparation can fail after a lower ordinal was admitted. Fold
    // those jobs first, including owner-side post-source validation.
    const auto prepared_ordinal = visiting;
    bool job_failed = false;
    for (auto& job : jobs)
    {
        visiting = job.owned;
        try
        {
            if (job.failure)
                std::rethrow_exception(job.failure);
            SpeciesCellAdvance cell_data;
            cell_data.state = std::move(job.task.stocks);
            cell_data.numbers = std::move(job.numbers);
            cell_data.populationLedger = std::move(job.ledger);
            cell_data.changes = std::move(job.changes);
            apply_eqmom_cell(step_data, job.owned, cell_data, job.result.receipts, job.result.advance);
            finalize_species_cell(step_data, job.owned, cell_data, true);
        }
        catch (...)
        {
            failure = std::current_exception();
            job_failed = true;
            break;
        }
    }
    if (!job_failed)
        visiting = prepared_ordinal;
    if (failure)
        report_species_source_failure(step_data);
    node.finish(failure);
    if (trace && (counters || jobs.empty()))
        Eqmom::trace_panels(d_mesh->owned_cell_map()->getComm()->getRank(), step_data.input.time, step_data.input.dt,
            true, {counters.get(), jobs.size()});
}

} // namespace SimpleFluid
