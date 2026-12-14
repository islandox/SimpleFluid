/** @file ReactingMixtureQbmmStep.cc
 * @brief QBMM law evaluation, simultaneous donor reservation, and event receipts.
 */
#include "MoM/QbmmPopulationLawAdapters.hh"
#include "solvers/details/LowMachQbmmConfiguration.hh"
#include "solvers/details/LowMachQbmmLawInputs.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "solvers/details/ReactingMixtureSourceEngine.hh"
#include "utils/Require.hh"
#include "utils/details/Binary64Arithmetic.hh"
#include <algorithm>
#include <utility>

namespace SimpleFluid::Reacting::reacting_mixture_detail
{
struct SourceEngine::FamilyBatch
{
    size_t phase;
    QbmmCellView predecessor;
    QbmmEventBatch batch;
    bool pool_law_evaluated = false;
    std::vector<bool> pool_event_authority;
};

struct SourceEngine::JointEventRow
{
    size_t phase;
    std::vector<QbmmEventOperation> operations;
    bool pool_law_evaluated;
};

using qbmm_configuration_detail::compartment;

using detail::binary64::split_storage;

QbmmCellView SourceEngine::qbmm_predecessor(const QbmmPopulationSchema& family, const CellSpeciesState& material,
    const Solver::TransportPhaseInventory& before, const Faces::RawAmounts& raw_material) const
{
    const auto& catalog = options.mechanism->catalog();
    const auto pre = qbmm_view(family, material, before);
    require(std::ranges::equal(pre.species_moles, before.moles),
        "An upstream material stage changed a QBMM family without a paired allocation.");
    for (size_t s = 0; s < before.moles.size(); ++s)
    {
        const auto slot = Faces::raw_amount_slot(
            catalog, material, catalog.species()[s].id, {SpeciesPhase::Dispersed, family.population()});
        const auto& parts = raw_material.at(slot);
        qbmm_detail::SourceReceiptSum change;
        for (const double part : split_qbmm_stock(parts))
            change += part;
        change += -before.moles[s];
        require(change.value() == 0, "An upstream raw material stage changed a QBMM family.");
    }
    return pre;
}

SourceEngine::QbmmRateState SourceEngine::qbmm_rate_state(const Solver::SourceStageContext& context, size_t c,
    const Solver::CellState& caloric_guess, const Solver::TransportCellInventory& predecessor,
    const CellSpeciesState& material) const
{
    auto guess = material_guess(caloric_guess, predecessor, material);
    std::vector<std::optional<QbmmCapillaryFamilyState>> capillary;
    auto phase_volumes = qbmm_phase_volumes(guess, capillary);
    const double bulk_volume = context.transport.new_control_volumes.at(c);
    const auto location = source_location(context, c);
    if (uses_qbmm_kinetic_transport(flow->options().qbmm_model))
        qbmm_native_law_detail::evaluate_kinetic_closure(
            flow->options(), *flow->mesh(), guess, bulk_volume, phase_volumes, location, capillary);
    const bool joint = options.qbmm_population && options.qbmm_population->evaluate_joint;
    double gas_fraction;
    if (joint || flow->options().qbmm_bulk_gas_pool || !capillary.empty())
    {
        // The frozen gas fraction must not depend on physical phase slots.
        gas_fraction = qbmm_native_law_detail::kinetic_gas_fraction(guess, phase_volumes, bulk_volume);
    }
    else
    {
        double gas_volume = 0;
        for (size_t p = 0; p < phase_volumes.size(); ++p)
            if (guess.phases[p].thermodynamics->kind() == EOSKind::Gas)
                gas_volume += phase_volumes[p];
        gas_fraction = gas_volume / bulk_volume;
    }
    std::optional<std::vector<double>> dissolved;
    if (phase_volumes[options.liquid_phase] > 0)
    {
        const auto& catalog = options.mechanism->catalog();
        dissolved.emplace(catalog.species().size());
        for (size_t s = 0; s < dissolved->size(); ++s)
        {
            const auto species = catalog.species()[s].id;
            if (catalog.allows(species, SpeciesPhase::Dissolved))
                (*dissolved)[s] = material.amount(catalog, species, SpeciesPhase::Dissolved);
        }
    }
    std::optional<QbmmBulkGasPoolState> pool;
    if (const auto& binding = flow->options().qbmm_bulk_gas_pool)
    {
        const auto p = binding->phase_index();
        const double volume = phase_volumes[p];
        pool.emplace(make_qbmm_bulk_gas_pool_state(
            *binding, material, volume, volume > 0 ? std::optional{guess.phases[p].temperature} : std::nullopt));
    }
    return {std::move(guess), std::move(phase_volumes), std::move(capillary), bulk_volume, gas_fraction, location,
        std::move(dissolved), std::move(pool)};
}

QbmmLawInputs SourceEngine::qbmm_source_inputs(const QbmmPopulationSchema& family, size_t p, const QbmmCellView& pre,
    const QbmmQuadrature& quadrature, const QbmmRateState& rate, double dt) const
{
    std::optional<double> specific_volume, temperature, liquid_volume, liquid_temperature;
    const auto* capillary = !rate.capillary.empty() && rate.capillary[p] ? &*rate.capillary[p] : nullptr;
    if (quadrature.status != InversionStatus::Absent)
    {
        if (!capillary)
        {
            specific_volume = qbmm_detail::product({rate.phase_volumes[p]}, family.scaled_mass(pre.species_moles),
                qbmm_reconstruction_tolerance, family.mass_scale_kg());
        }
        temperature = rate.guess.phases[p].temperature;
    }
    const auto& liquid = rate.guess.phases[options.liquid_phase];
    const double physical_liquid_volume = rate.phase_volumes[options.liquid_phase];
    if (physical_liquid_volume > 0)
    {
        liquid_volume = physical_liquid_volume;
        liquid_temperature = liquid.temperature;
    }
    else if (rate.pool)
        liquid_volume = 0;
    const auto drift = qbmm_native_law_detail::mean_drift_velocity(rate.guess, p);
    QbmmFrozenLawState frozen{quadrature,
        capillary ? QbmmGeometryView{} : qbmm_geometry(family, pre, rate.bulk_volume, specific_volume),
        pre.species_moles, rate.bulk_volume, rate.phase_volumes[p], rate.guess.phases[p].absolute_pressure, temperature,
        dt, rate.gas_fraction, qbmm_phase_concentrations(liquid.moles, physical_liquid_volume), liquid_temperature,
        {drift.component(0), drift.component(1), drift.component(2)}, rate.location, liquid_volume,
        rate.carrier_liquid_dissolved_moles};
    frozen.capillary = capillary;
    return rate.pool ? make_qbmm_law_inputs(family, std::move(frozen), *rate.pool)
                     : make_qbmm_law_inputs(family, std::move(frozen));
}

QbmmLawInputs SourceEngine::checked_qbmm_source_inputs(const QbmmPopulationSchema& family, size_t p,
    const QbmmCellView& pre, const QbmmQuadrature& quadrature, const QbmmRateState& rate,
    const QbmmSourceStep& step) const
{
    try
    {
        return qbmm_source_inputs(family, p, pre, quadrature, rate, step.duration);
    }
    catch (const std::invalid_argument& error)
    {
        if (step.provisional)
            throw QbmmSourceRetry(error.what());
        throw;
    }
}

void SourceEngine::validate_qbmm_gate(
    const QbmmPopulationSchema& family, const QbmmApplicabilityEvaluation& evaluation, bool provisional)
{
    if (evaluation.gate_passed)
        return;
    const auto message = "QBMM family '" + family.population() + "' law '" + evaluation.metadata.identity +
                         "' is outside its declared applicability or lacks a required input.";
    if (provisional)
        throw QbmmSourceRetry(message);
    throw std::invalid_argument(message);
}

std::vector<SourceEngine::JointEventRow> SourceEngine::evaluate_joint_qbmm(const Solver::SourceStageContext& context,
    size_t c, const QbmmSourceStep& step, const Solver::TransportCellInventory& predecessor, const QbmmRateState& rate,
    const CellSpeciesState& material, const Faces::RawAmounts& raw_material,
    std::span<const std::optional<QbmmQuadrature>> quadratures) const
{
    const auto& transport = context.transport;
    const auto& families = flow->options().qbmm_families;
    std::vector<size_t> phases;
    phases.reserve(families.size());
    for (size_t p = 0; p < families.size(); ++p)
        if (families[p])
            phases.push_back(p);
    std::ranges::sort(phases, {}, [&](size_t p) -> const std::string& { return families[p]->population(); });
    std::vector<QbmmLawInputs> inputs;
    std::vector<std::vector<QbmmApplicabilityEvaluation>> applicability(families.size());
    std::vector<MixtureQbmmFamilyInput> rows;
    inputs.reserve(phases.size());
    rows.reserve(phases.size());
    std::vector<bool> active_pool_laws;
    bool any_dryout = false;
    for (const size_t p : phases)
    {
        const auto& family = *families[p];
        const auto& before = predecessor.phases[p];
        const auto pre = step.provisional ? qbmm_view(family, material, before)
                                          : qbmm_predecessor(family, material, before, raw_material);
        const auto& quadrature = *quadratures[p];
        const auto& input = inputs.emplace_back(checked_qbmm_source_inputs(family, p, pre, quadrature, rate, step));
        const bool occupied = quadrature.status != InversionStatus::Absent;
        bool scoped = false, active = false, pool_active = false;
        for (const auto& law : family.closure_versions().laws)
            if (!qbmm_is_transport_law(law))
            {
                scoped = true;
                const bool dryout = input.carrier_liquid_volume_m3 == 0.0 && qbmm_uses_carrier_liquid(law);
                any_dryout = any_dryout || dryout;
                const bool ready = !dryout && (occupied || !law.requires_population);
                active = active || ready;
                pool_active = pool_active || (ready && law.kind == QbmmLawKind::BulkGasConversion);
                auto& observed = applicability[p].emplace_back(evaluate_qbmm_applicability(law, input));
                validate_qbmm_gate(family, observed, step.provisional);
            }
        rows.push_back({family, p, input, applicability[p], !scoped || active});
        active_pool_laws.push_back(pool_active);
    }
    if (step.validate_only)
        return {};
    const bool invoke = !any_dryout || std::ranges::any_of(rows, &MixtureQbmmFamilyInput::events_allowed);
    auto operations =
        invoke ? options.qbmm_population->evaluate_joint({rows, material, c, transport.stage, step.duration, step.time})
               : std::vector<std::vector<QbmmEventOperation>>(rows.size());
    require(operations.size() == rows.size(), "Joint QBMM evaluation must return one event row per bound family.");
    std::vector<JointEventRow> events;
    events.reserve(rows.size());
    for (size_t i = 0; i < rows.size(); ++i)
    {
        require(rows[i].events_allowed || operations[i].empty(),
            "Joint QBMM events require an active population law when the family or carrier is absent.");
        events.push_back({rows[i].phase, std::move(operations[i]), invoke && active_pool_laws[i]});
    }
    return events;
}

// Split the solver's existing wide predecessor storage at the equation boundary.
// Rounding a component alone could erase a donor deficit or a retained credit.
qbmm_event_detail::RawSpeciesRow SourceEngine::split_qbmm_stock(const qbmm_event_detail::RawSpeciesStorage& stock)
{
    qbmm_event_detail::RawSpeciesRow result;
    for (size_t i = 0; i < stock.size(); ++i)
    {
        const auto [high, low] = split_storage(stock[i]);
        result[2 * i] = high;
        result[2 * i + 1] = low;
    }
    return result;
}

SourceEngine::QbmmSourceStepResult SourceEngine::apply_qbmm_step(const Solver::SourceStageContext& context, size_t c,
    const QbmmSourceStep& step, const Solver::CellState& caloric_guess,
    const Solver::TransportCellInventory& predecessor, std::span<const std::optional<QbmmQuadrature>> quadratures,
    CellSpeciesState& material, Faces::RawAmounts& raw_material, std::span<double> number_changes) const
{
    const auto& families = flow->options().qbmm_families;
    Faces::validate_raw_inventory(options.mechanism->catalog(), material, raw_material);
    QbmmSourceStepResult result;
    result.cells.resize(families.size());
    if (step.adaptive && !step.validate_only)
        result.moment_changes.resize(families.size());
    const auto* slots = prepare_qbmm_transfer_slots(step, result);
    std::optional<QbmmRateState> rate;
    const auto batches =
        evaluate_qbmm_batches(context, c, step, caloric_guess, predecessor, quadratures, material, raw_material, rate);
    if (step.validate_only)
        return result;

    advance_qbmm_batches(step, predecessor, batches, slots, material, raw_material, number_changes, result);
    return result;
}

const std::vector<MaterialTransferSlot>* SourceEngine::prepare_qbmm_transfer_slots(
    const QbmmSourceStep& step, QbmmSourceStepResult& result) const
{
    auto& tail = result.tail;
    const std::vector<MaterialTransferSlot>* slots = nullptr;
    if (options.qbmm_population && options.qbmm_population->transfers)
    {
        require(thermal_configuration && !thermal_configuration->stages.empty(),
            "QBMM paired material is missing its frozen thermal configuration.");
        tail.paired_stage = thermal_configuration->stages.size() - 1;
        slots = &thermal_configuration->stages.back().material;
        tail.paired_amounts.resize(slots->size());
    }
    if (step.freeze_capillarity)
    {
        result.capillary.emplace();
        result.capillary->stage = tail.paired_stage.value_or(thermal_configuration->stages.size());
        if (step.adaptive)
            result.capillary->substep = step.index;
    }
    return slots;
}

std::vector<SourceEngine::FamilyBatch> SourceEngine::evaluate_qbmm_batches(const Solver::SourceStageContext& context,
    size_t c, const QbmmSourceStep& step, const Solver::CellState& caloric_guess,
    const Solver::TransportCellInventory& predecessor, std::span<const std::optional<QbmmQuadrature>> quadratures,
    const CellSpeciesState& material, const Faces::RawAmounts& raw_material, std::optional<QbmmRateState>& rate) const
{
    const auto& transport = context.transport;
    const auto& catalog = options.mechanism->catalog();
    const auto& families = flow->options().qbmm_families;
    const bool joint = options.qbmm_population && options.qbmm_population->evaluate_joint;
    std::vector<JointEventRow> joint_events;
    if (joint)
    {
        const auto joint_rate = checked_qbmm_rate_state(context, c, step, caloric_guess, predecessor, material);
        joint_events =
            evaluate_joint_qbmm(context, c, step, predecessor, joint_rate, material, raw_material, quadratures);
        if (step.validate_only)
            return {};
    }
    const auto& pool = flow->options().qbmm_bulk_gas_pool;
    const size_t phase_count = joint ? joint_events.size() : families.size();
    std::vector<FamilyBatch> batches;
    batches.reserve(phase_count);
    const auto liquid_end = material.amounts.begin() + 2 * catalog.species().size();
    const bool dryout =
        pool && std::ranges::none_of(material.amounts.begin(), liquid_end, [](double n) { return n > 0; });
    for (size_t i = 0; i < phase_count; ++i)
    {
        const size_t p = joint ? joint_events[i].phase : i;
        if (!families[p])
            continue;
        const auto& family = *families[p];
        const auto& before = predecessor.phases[p];
        const auto pre = joint || step.provisional ? qbmm_view(family, material, before)
                                                   : qbmm_predecessor(family, material, before, raw_material);
        auto& row =
            batches.emplace_back(FamilyBatch{p, pre, {family.fingerprint(), step.index, step.duration, {}}, false, {}});
        auto& pool_active = row.pool_law_evaluated;
        const auto append_events = [&](const auto& metadata, auto operations, bool authorizes_pool)
        {
            for (auto& operation : operations)
            {
                row.batch.events.push_back({metadata.identity, metadata.revision, std::move(operation)});
                if (pool)
                    row.pool_event_authority.push_back(authorizes_pool);
            }
        };
        if (joint)
        {
            const auto& metadata = options.qbmm_population->metadata;
            pool_active = joint_events[i].pool_law_evaluated;
            append_events(metadata, std::move(joint_events[i].operations), pool_active);
        }
        else if (options.qbmm_population)
        {
            const auto& provider = *options.qbmm_population;
            const auto& quadrature = *quadratures[p];
            const bool occupied = quadrature.status != InversionStatus::Absent;
            const auto in_scope = [&](const QbmmLawMetadata& law)
            {
                return !qbmm_is_transport_law(law) && (occupied || !law.requires_population) &&
                       (!dryout || !qbmm_uses_carrier_liquid(law));
            };
            const auto& declared = family.closure_versions().laws;
            const bool scoped =
                std::ranges::any_of(declared, [](const auto& law) { return !qbmm_is_transport_law(law); });
            const bool integrated = provider.evaluate && (!scoped || std::ranges::any_of(declared, in_scope));
            const auto selected = [&](const auto& law)
            { return in_scope(law->metadata) && family.declares_law(law->metadata); };
            if (integrated || std::ranges::any_of(provider.laws, selected))
            {
                if (!rate)
                    rate.emplace(checked_qbmm_rate_state(context, c, step, caloric_guess, predecessor, material));
                const auto inputs = checked_qbmm_source_inputs(family, p, pre, quadrature, *rate, step);
                for (const auto& metadata : declared)
                    if (in_scope(metadata) && metadata.gate == QbmmApplicabilityGate::RejectOutside)
                        validate_qbmm_gate(family, evaluate_qbmm_applicability(metadata, inputs), step.provisional);
                if (step.validate_only)
                    continue;
                if (integrated)
                {
                    pool_active = std::ranges::any_of(declared,
                        [&](const auto& law) { return in_scope(law) && law.kind == QbmmLawKind::BulkGasConversion; });
                    auto operations = provider.evaluate({family, p, c, quadrature, material, rate->phase_volumes,
                        rate->guess.phases, transport.stage, step.duration, step.time, &inputs});
                    append_events(provider.metadata, std::move(operations), pool_active);
                }
                for (const auto& law : provider.laws)
                {
                    if (!selected(law))
                        continue;
                    const bool converts_pool = law->metadata.kind == QbmmLawKind::BulkGasConversion;
                    pool_active = pool_active || converts_pool;
                    append_events(law->metadata, law->evaluate(inputs), converts_pool);
                }
            }
        }
    }
    return batches;
}

SourceEngine::QbmmRateState SourceEngine::checked_qbmm_rate_state(const Solver::SourceStageContext& context, size_t c,
    const QbmmSourceStep& step, const Solver::CellState& caloric_guess,
    const Solver::TransportCellInventory& predecessor, const CellSpeciesState& material) const
{
    try
    {
        return qbmm_rate_state(context, c, caloric_guess, predecessor, material);
    }
    catch (const std::invalid_argument& error)
    {
        if (step.provisional)
            throw QbmmSourceRetry(error.what());
        throw;
    }
}

void SourceEngine::advance_qbmm_batches(const QbmmSourceStep& step, const Solver::TransportCellInventory& predecessor,
    const std::vector<FamilyBatch>& batches, const std::vector<MaterialTransferSlot>* slots, CellSpeciesState& material,
    Faces::RawAmounts& raw_material, std::span<double> number_changes, QbmmSourceStepResult& result) const
{
    const auto& families = flow->options().qbmm_families;
    const auto& pool = flow->options().qbmm_bulk_gas_pool;
    std::optional<QbmmJointPopulationEndpoint> joint_endpoint;
    const qbmm_event_detail::RawSpeciesView equation_stocks{raw_material, &split_qbmm_stock};
    qbmm_event_detail::RawSpeciesStocks joint_stocks;
    std::vector<QbmmEventMoments> joint_moments;
    if (pool)
    {
        std::vector<QbmmFamilyEventInput> inputs;
        inputs.reserve(batches.size());
        std::vector<qbmm_event_detail::StageMomentChanges> adaptive_moments(step.adaptive ? batches.size() : 0);
        joint_moments.resize(batches.size());
        for (const auto& row : batches)
            inputs.push_back({*families[row.phase], row.predecessor, row.batch});
        auto advance = qbmm_event_detail::advance_joint_with_raw_species(
            material, inputs, *pool, equation_stocks, joint_stocks, adaptive_moments, joint_moments);
        if (!advance.endpoint)
            reject_qbmm_advance(step,
                advance.failed_family ? inputs[*advance.failed_family].schema.population() : "joint stage",
                advance.status, advance.failed_event, advance.diagnostic);
        joint_endpoint = std::move(advance.endpoint);
        for (size_t i = 0; i < adaptive_moments.size(); ++i)
            result.moment_changes[batches[i].phase] = std::move(adaptive_moments[i]);
    }
    for (size_t i = 0; i < batches.size(); ++i)
    {
        const auto& row = batches[i];
        const auto p = row.phase;
        const auto& family = *families[p];
        QbmmPopulationAdvance advance;
        if (!joint_endpoint)
        {
            advance = qbmm_event_detail::advance_with_raw_species(family, material, row.predecessor, row.batch,
                equation_stocks, step.adaptive ? &result.moment_changes[p] : nullptr);
            if (!advance.endpoint)
                reject_qbmm_advance(
                    step, family.population(), advance.status, advance.failed_event, advance.diagnostic);
        }
        auto& events = joint_endpoint ? joint_endpoint->families[i].receipts : advance.endpoint->receipts;
        const auto count = joint_endpoint ? joint_endpoint->families[i].count : advance.endpoint->count;
        const auto shape = joint_endpoint ? joint_endpoint->families[i].shape : advance.endpoint->shape;
        const auto& moments = joint_endpoint ? joint_moments[i] : advance.endpoint->moment_change;
        auto& endpoint_species = joint_endpoint ? joint_endpoint->species : advance.endpoint->species;
        auto* capillary =
            result.capillary && qbmm_detail::active_capillary_family(flow->options(), p) ? &*result.capillary : nullptr;
        book_qbmm_transfers(row, slots, capillary, events, result);
        if (capillary)
            capillary->endpoints.push_back({p, count, shape, events});
        if (!number_changes.empty())
            number_changes[p] = qbmm_detail::source_receipt_number(moments[0]);
        const auto final =
            std::ranges::find(endpoint_species.dispersedPopulations, family.population(), &SpeciesPopulationState::id);
        require(final != endpoint_species.dispersedPopulations.end(), "Missing constructive QBMM family endpoint.");
        result.cells[p] = Solver::QbmmSourceReceipt{std::move(events), count, final->amounts, shape,
            family.fingerprint(), {moments[2], moments[3]}, {}, row.pool_law_evaluated};
    }
    if (joint_endpoint)
    {
        // Keep the compensated joint stock in the same raw inventory used by every source step.
        require(joint_stocks.size() == raw_material.size(), "Joint QBMM raw stock layout differs.");
        for (size_t i = 0; i < raw_material.size(); ++i)
        {
            const auto [high, correction] = joint_stocks[i].components();
            raw_material[i] = {high, correction};
        }
        material = std::move(joint_endpoint->species);
        return;
    }
    replay_qbmm_material(step, predecessor, material, raw_material, result);
}

void SourceEngine::book_qbmm_transfers(const FamilyBatch& row, const std::vector<MaterialTransferSlot>* slots,
    FrozenCapillaryStep* capillary, const std::vector<QbmmEventReceipt>& events, QbmmSourceStepResult& result) const
{
    const auto p = row.phase;
    const auto& catalog = options.mechanism->catalog();
    const auto& pool = flow->options().qbmm_bulk_gas_pool;
    auto& tail = result.tail;
    const auto material_term = [&](size_t p, size_t s, double amount)
    {
        const auto& binding = options.phases[p];
        result.terms.push_back({catalog.species()[s].id, {compartment(binding, s), binding.population}, amount});
        result.term_phases.push_back(p);
    };
    for (size_t e = 0; e < events.size(); ++e)
        for (size_t t = 0; t < events[e].transfers.size(); ++t)
        {
            const auto& receipt = events[e].transfers[t];
            const auto& transfer = receipt.transfer;
            const auto* counterpart = std::get_if<QbmmPhaseExchange>(&transfer.counterpart);
            std::vector<double> external;
            if (!counterpart)
                external.resize(transfer.moles.size());
            for (size_t s = 0; s < transfer.moles.size(); ++s)
            {
                const auto amount = transfer.moles[s];
                if (amount == 0)
                    continue;
                const double family_amount = receipt.into_family ? amount : -amount;
                material_term(p, s, family_amount);
                if (!counterpart)
                {
                    external[s] = family_amount;
                    continue;
                }
                require(slots, "QBMM paired material requires configured partial enthalpy transfer slots.");
                const auto id = catalog.species()[s].id;
                const auto other = phase_for(id, counterpart->phase, {});
                if (counterpart->resolved_pool)
                    require(pool && other == pool->phase_index() && row.pool_event_authority[e],
                        "QBMM gas conversion requires a declared active pool law and the designated slot.");
                require(!qbmm_bound(other), "QBMM material counterparts must be unnamed physical compartments.");
                const MaterialTransferSlot key{id, receipt.into_family ? other : p, receipt.into_family ? p : other};
                const auto i = std::ranges::find(*slots, key);
                require(i != slots->end(), "QBMM paired material does not match a configured transfer slot.");
                const auto slot = static_cast<size_t>(i - slots->begin());
                auto& packets = tail.paired_amounts[slot];
                if (capillary)
                    capillary->allocations.push_back({slot, packets.size(), capillary->endpoints.size(), e, t});
                packets.push_back(amount);
                material_term(other, s, -family_amount);
            }
            if (!counterpart)
            {
                const auto& reservoir = std::get<QbmmReservoirExchange>(transfer.counterpart);
                tail.reservoirs.push_back({p, std::move(external), reservoir.energy_j});
                result.reservoir_impulses.push_back(reservoir.momentum);
            }
        }
}

void SourceEngine::reject_qbmm_advance(const QbmmSourceStep& step, std::string_view population, QbmmEventStatus status,
    std::optional<size_t> failed_event, const std::string& diagnostic)
{
    const auto message = "QBMM population event rejected for " + std::string(population) + ". " + diagnostic;
    using Status = QbmmEventStatus;
    if (step.adaptive &&
        (status == Status::SpeciesDonorOverdraw || status == Status::CountDonorOverdraw ||
            status == Status::UnrepresentableEndpoint || (status == Status::InconsistentEndpoint && !failed_event)))
        throw QbmmSourceRetry(message);
    throw std::invalid_argument(message);
}

void SourceEngine::replay_qbmm_material(const QbmmSourceStep& step, const Solver::TransportCellInventory& predecessor,
    CellSpeciesState& material, Faces::RawAmounts& raw_material, QbmmSourceStepResult& result) const
{
    const auto& catalog = options.mechanism->catalog();
    const auto& families = flow->options().qbmm_families;
    // Replay all legacy families together against one uncollapsed predecessor.
    try
    {
        material = Faces::apply_raw_material(catalog, material, raw_material, result.terms);
        for (size_t p = 0; p < families.size(); ++p)
            if (auto& receipt = result.cells[p])
            {
                const auto pre = qbmm_view(*families[p], material, predecessor.phases[p]);
                const auto& expected = receipt->final_moles;
                for (size_t s = 0; s < expected.size(); ++s)
                    Faces::validate_source_endpoint(0, pre.species_moles[s], expected[s]);
                if (step.adaptive)
                    receipt->final_moles.assign(pre.species_moles.begin(), pre.species_moles.end());
            }
    }
    catch (const std::runtime_error& error)
    {
        if (step.adaptive)
            throw QbmmSourceRetry(error.what());
        throw;
    }
    catch (const std::invalid_argument& error)
    {
        if (step.adaptive)
            throw QbmmSourceRetry(error.what());
        throw;
    }
}

void SourceEngine::book_qbmm_step(
    size_t c, const QbmmSourceStepResult& result, Faces::LocalSourceAccumulator& sums) const
{
    const auto& catalog = options.mechanism->catalog();
    for (size_t i = 0; i < result.terms.size(); ++i)
    {
        const auto& term = result.terms[i];
        sums.add_material(c, result.term_phases[i], catalog.index(term.species), term.moles);
    }
    // Material and impulse use independent sums. Preserve the order in which reservoirs were collected,
    // including the population-name order of a joint provider.
    for (size_t i = 0; i < result.tail.reservoirs.size(); ++i)
    {
        const auto& exchange = result.tail.reservoirs[i];
        sums.add_energy(c, exchange.phase, exchange.energy);
        for (size_t axis = 0; axis < 3; ++axis)
            sums.add_momentum(c, axis, result.reservoir_impulses[i][axis]);
    }
}
} // namespace SimpleFluid::Reacting::reacting_mixture_detail
