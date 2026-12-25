/** @file ReactingMixtureSources.cc
 * @brief Compose and verify chemistry, face, thermal, and population source receipts.
 */
#include "MoM/details/EqmomNodePreview.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/details/LowMachHeightTiming.hh"
#include "solvers/details/LowMachPopulationSource.hh"
#include "solvers/details/LowMachQbmmConfiguration.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "solvers/details/ReactingMixtureSourceEngine.hh"
#include "utils/Require.hh"
#include "utils/details/Binary64Arithmetic.hh"
#include <algorithm>
#include <cmath>
#include <utility>

namespace SimpleFluid::Reacting::reacting_mixture_detail
{
using Sum = detail::CompensatedSum<double>;
using detail::binary64::append_product;

using qbmm_configuration_detail::compartment;
using qbmm_configuration_detail::passive_bulk_gas;

using qbmm_configuration_detail::capillary_transport_only;

SourceEngine::Prepared SourceEngine::prepare_capillary(
    const Solver::SourceStageContext& context, std::span<size_t> schedule) const
{
    Prepared prepared;
    collective_detail::collective_local_validation(context.mesh, "Capillary QBMM transport-only source receipt",
        [&] { prepare_capillary_receipt(context, schedule, prepared); });
    return prepared;
}

void SourceEngine::prepare_capillary_receipt(
    const Solver::SourceStageContext& context, std::span<size_t> schedule, Prepared& prepared) const
{
    const auto& catalog = options.mechanism->catalog();
    const auto& families = flow->options().qbmm_families;
    const auto& transport = context.transport;
    const auto nc = transport.cells.size(), np = families.size(), ns = catalog.species().size();
    require(schedule.empty() && nc == context.mesh.num_owned_cells() && nc == context.thermodynamic_trial.cells.size(),
        "Capillary QBMM source receipts require the actual owned transport layout.");

    Faces::LocalSourceAccumulator sums;
    sums.reset(nc, np, ns);
    auto& result = prepared.result;
    result.gross_channel_metadata = gross_event_channels();
    const auto width = result.gross_channel_metadata.size();
    result.gross_events.resize(nc);
    result.qbmm_cells.resize(nc);
    prepared.ledgers.resize(nc);
    prepared.population_events.resize(nc);
    prepared.post_faces.reserve(nc);
    for (size_t c = 0; c < nc; ++c)
    {
        auto cell = context.thermodynamic_trial.cells[c];
        const auto& transported = transport.cells[c].phases;
        require(transported.size() == np && cell.phases.size() == np,
            "Capillary QBMM source receipt phase layout differs from transport.");
        auto& receipts = result.qbmm_cells[c];
        receipts.resize(np);
        auto& numbers = prepared.population_events[c];
        numbers.transported_numbers.resize(np);
        numbers.births.resize(np);
        numbers.deaths.resize(np);
        numbers.changes.resize(np);
        numbers.source_stage = transport.stage;
        numbers.schema_fingerprint = catalog.fingerprint();
        for (size_t p = 0; p < np; ++p)
        {
            const auto& phase = transported[p];
            cell.phases[p].moles = phase.moles;
            numbers.transported_numbers[p] = phase.population_number;
            if (families[p])
            {
                require(phase.population_number && phase.qbmm_shape,
                    "Capillary QBMM transport must retain family count and shape.");
                auto& receipt = receipts[p].emplace(Solver::QbmmSourceReceipt{});
                receipt.final_moles = phase.moles;
                receipt.final_count = *phase.population_number;
                receipt.final_shape = *phase.qbmm_shape;
                receipt.family_fingerprint = families[p]->fingerprint();
            }
        }
        numbers.final_numbers = numbers.transported_numbers;
        const auto& stock = prepared.post_faces.emplace_back(species(cell));
        auto& ledger = prepared.ledgers[c];
        ledger.chemicalChange = CellSpeciesState(catalog);
        for (const auto& family : stock.dispersedPopulations)
            ledger.chemicalChange.dispersedPopulations.push_back({family.id, std::vector<double>(ns)});
        ledger.externalChange = ledger.chemicalChange;
        result.gross_events[c] = gross_events(ledger);
    }
    if (options.body_acceleration)
        add_body_impulse(transport, prepared.post_faces, sums, result.gross_events);
    result.sources = sums.finalize();
    for (size_t c = 0; c < nc; ++c)
    {
        result.gross_events[c].resize(width);
        auto& source = result.sources[c];
        source.population_number_changes.resize(np);
        source.qbmm_shape_changes.resize(np);
        for (size_t p = 0; p < np; ++p)
            if (families[p])
                source.qbmm_shape_changes[p].emplace();
    }
}

SourceEngine::Prepared SourceEngine::prepare(const Solver::SourceStageContext& context, std::span<size_t> schedule,
    eqmom_native_detail::SourceSchedules& eqmom_schedules) const
{
    if (!options.eqmom_population && capillary_transport_only(*flow, options))
        return prepare_capillary(context, schedule);
    std::vector<const Faces::LowMachFaceTransportAdapter*> ordered;
    std::function<void(const Solver::SourceStageContext&, Faces::LocalChemistryStage&)> local_prepare;
    Faces::PostFaceStage interphase_stage;
    std::shared_ptr<PressureConditionedThermalBatch> thermal_batch;
    std::shared_ptr<eqmom_native_detail::SourceBatch> eqmom_batch;
    QbmmStage qbmm;
    size_t substep_retries = 0;
    auto* node = eqmom_source_detail::EqmomNodePreview::current(this);
    std::size_t node_phase = 0;
    if (node)
    {
        const auto& families = flow->options().eqmom_families;
        const auto bound = [](const auto& family) { return bool(family); };
        node_phase = static_cast<std::size_t>(std::ranges::find_if(families, bound) - families.begin());
        const bool detached =
            options.eqmom_population->event_execution == MixtureEqmomProvider::EventExecution::DetachedThreadSafe;
        // Families may depend on the material changes of earlier families in the cell.
        if (!node->permits(detached && std::ranges::count_if(families, bound) == 1))
            node = nullptr;
    }
    collective_detail::collective_local_validation(context.mesh, "Ordered face-stage views",
        [&]
        {
            const auto np = flow->options().qbmm_families.size(), nc = context.transport.cells.size();
            require(schedule.size() == (options.qbmm_source_substep_relative_tolerance > 0 ? nc : 0),
                "QBMM source schedule must match the owned-cell layout.");
            if (np)
            {
                qbmm.pre_material.resize(nc, std::vector<std::optional<QbmmQuadrature>>(np));
                qbmm.cells.resize(nc, std::vector<std::optional<Solver::QbmmSourceReceipt>>(np));
                qbmm.number_changes.resize(nc, std::vector<double>(np));
            }
            local_prepare = [this, &qbmm](const Solver::SourceStageContext& current, Faces::LocalChemistryStage& local)
            { prepare_chemistry(current, local, qbmm); };
            if (thermal_configuration)
            {
                thermal_batch = std::make_shared<PressureConditionedThermalBatch>();
                thermal_batch->configuration = thermal_configuration;
                thermal_batch->source = conditioned_thermal_detail::identity(context.transport);
                thermal_batch->cells.reserve(nc);
            }
            if (options.eqmom_population)
                eqmom_batch = eqmom_native_detail::make_source_batch(options, context);
            if (thermal_batch || np || eqmom_batch || options.body_acceleration)
                interphase_stage = [this, thermal = thermal_batch.get(), sectional = eqmom_batch.get(), np, &qbmm,
                                       schedule, &substep_retries, &eqmom_schedules, node, node_phase](
                                       const Solver::SourceStageContext& current, std::vector<CellSpeciesState>& donors,
                                       std::vector<Faces::RawAmounts>& raw_donors, Faces::LocalSourceAccumulator& sums,
                                       std::vector<std::vector<double>>& gross,
                                       std::span<const Solver::CellState> guesses)
                {
                    const auto material = [&]
                    {
                        if (thermal || np)
                            prepare_material_stages(current, donors, raw_donors, sums, gross, guesses, thermal, qbmm,
                                schedule, substep_retries);
                    };
                    const auto eqmom = [&]
                    {
                        if (sectional)
                        {
                            height_timing_detail::Timer timer(&LowMachHeightTiming::eqmom_source_seconds);
                            prepare_sectional_sources(current, donors, raw_donors, sums, gross, guesses, qbmm,
                                *sectional, eqmom_schedules, node, node_phase);
                        }
                    };
                    const auto impulse = [&]
                    {
                        if (options.body_acceleration)
                            add_body_impulse(current.transport, donors, sums, gross);
                    };
                    if (node)
                    {
                        if (thermal || np)
                            collective_detail::collective_local_validation(
                                current.mesh, "Frozen post-face interphase material stage", material);
                        eqmom(); // Collective worker wave and source-candidate agreement.
                        if (options.body_acceleration)
                            collective_detail::collective_local_validation(
                                current.mesh, "Post-source body impulse", impulse);
                    }
                    else
                        collective_detail::collective_local_validation(current.mesh,
                            "Frozen post-face interphase material stage",
                            [&]
                            {
                                material();
                                eqmom();
                                impulse();
                            });
                };
            ordered.reserve(face_stages.size());
            for (const auto& stage : face_stages)
            {
                require(bool(stage), "Null immutable face-stage adapter.");
                ordered.push_back(stage.get());
            }
        });
    auto composed = Faces::compose_post_chemistry_faces(
        context, options.mechanism->catalog(), ordered, local_prepare, interphase_stage);
    Prepared result;
    collective_detail::collective_local_validation(context.mesh, "Immutable composed source receipt",
        [&]
        {
            finalize_source_receipt(
                context, composed, thermal_batch, eqmom_batch, qbmm, schedule, substep_retries, result);
        });
    return result;
}

void SourceEngine::finalize_source_receipt(const Solver::SourceStageContext& context,
    Faces::ComposedSourceStage& composed, std::shared_ptr<PressureConditionedThermalBatch>& thermal_batch,
    std::shared_ptr<eqmom_native_detail::SourceBatch>& eqmom_batch, QbmmStage& qbmm, std::span<const size_t> schedule,
    size_t substep_retries, Prepared& result) const
{
    result.result = std::move(composed.result);
    result.result.gross_channel_metadata = gross_event_channels(eqmom_batch.get());
    result.result.thermal_receipt = std::move(thermal_batch);
    result.result.eqmom_sources = std::move(eqmom_batch);
    result.result.qbmm_cells = std::move(qbmm.cells);
    result.ledgers = std::move(composed.chemistry_ledgers);
    result.face_receipts = std::move(composed.faces);
    for (const auto& face : result.face_receipts)
        if (face->fourier_thermal)
            result.result.fourier_thermal_stages.push_back(face);
    result.post_faces = std::move(composed.post_faces);
    result.population_events.reserve(result.post_faces.size());
    const bool has_qbmm = !flow->options().qbmm_families.empty();
    result.maximum_qbmm_source_substeps = !schedule.empty()
                                              ? *std::ranges::max_element(schedule)
                                              : static_cast<size_t>(has_qbmm && !result.post_faces.empty());
    result.qbmm_source_substep_retries = substep_retries;
    for (size_t c = 0; c < result.post_faces.size(); ++c)
        finalize_population_sources(context, c, has_qbmm, qbmm, result);
    validate_material_endpoints(context, result);
}

void SourceEngine::finalize_population_sources(
    const Solver::SourceStageContext& context, size_t c, bool has_qbmm, const QbmmStage& qbmm, Prepared& result) const
{
    const auto& roles = flow->options().phase_roles;
    const auto validate_packet = flow->options().qbmm_bulk_gas_pool ? source_stage_detail::validate_source_projection
                                                                    : Faces::validate_source_endpoint;
    const auto& population_catalog = options.mechanism->catalog();
    const auto& transported = context.transport.cells[c];
    auto guess = material_guess(context.thermodynamic_trial.cells.at(c), transported, result.post_faces[c]);
    std::vector<int> occupied(roles.size(), 0);
    auto& source = result.result.sources.at(c);
    if (has_qbmm)
        source.qbmm_shape_changes.resize(roles.size());
    for (size_t p = 0; p < roles.size(); ++p)
    {
        occupied[p] = std::ranges::any_of(guess.phases[p].moles, [](double n) { return n > 0; });
        if (qbmm_bound(p))
        {
            const auto& receipt = *result.result.qbmm_cells[c][p];
            const auto& before = *transported.phases[p].qbmm_shape;
            // Canonical endpoint differences include the Q1 reconstruction residual. Raw event
            // deltas stay with the original receipts for the native replay and convergence checks.
            const QbmmShapeState delta{receipt.final_shape.H2 - before.H2, receipt.final_shape.H3 - before.H3};
            validate_packet(before.H2, delta.H2, receipt.final_shape.H2);
            validate_packet(before.H3, delta.H3, receipt.final_shape.H3);
            source.qbmm_shape_changes[p] = delta;
            guess.phase_numbers[p] = receipt.final_count;
            guess.qbmm_shape[p] = receipt.final_shape;
        }
        if (eqmom_bound(p) && result.result.eqmom_sources)
        {
            const auto& receipt = *result.result.eqmom_sources->cells[c][p];
            guess.phase_numbers[p] = receipt.successor.population.number;
            guess.eqmom_shape[p] = receipt.successor.population.shape;
        }
    }
    // The legacy count law sees final material and the actual count inventory at this stage.
    std::vector<BubbleGasPhysics::PopulationNumberEvent> events;
    if (options.population_events)
    {
        refresh_source_thermodynamics(context, c, guess);
        events = options.population_events->evaluate({population_catalog, result.post_faces[c], transported, guess,
            context.transport.stage, c, context.transport.time_step});
        const auto& declared = options.population_events->populations;
        for (const auto& event : events)
        {
            require(declared.empty() || std::ranges::find(declared, event.population) != declared.end(),
                "Count-only population event is outside its immutable declared scope.");
            const auto phase = std::ranges::find(roles, event.population, &Solver::PhaseRoleDescriptor::identity);
            require(phase == roles.end() || (!qbmm_bound(phase - roles.begin()) && !eqmom_bound(phase - roles.begin())),
                "Count-only event cannot change a constructive population family.");
        }
    }
    auto number = population_source_detail::apply(roles, guess.phase_numbers, occupied, std::move(events));
    number.source_stage = context.transport.stage;
    number.schema_fingerprint = population_catalog.fingerprint();
    if (options.population_events)
    {
        number.provider_identity = options.population_events->identity;
        number.provider_revision = options.population_events->revision;
    }
    source.population_number_changes = number.changes;
    for (size_t p = 0; p < roles.size(); ++p)
    {
        if (eqmom_bound(p) && result.result.eqmom_sources)
        {
            const auto& receipt = *result.result.eqmom_sources->cells[c][p];
            const double before = *transported.phases[p].population_number;
            const double after = receipt.successor.population.number;
            source.population_number_changes[p] = receipt.count_change;
            source_stage_detail::validate_source_projection(before, receipt.count_change, after);
        }
        result.result.gross_events.at(c).push_back(number.births[p]);
        result.result.gross_events.at(c).push_back(number.deaths[p]);
        if (!qbmm_bound(p))
            continue;
        const auto& receipt = *result.result.qbmm_cells[c][p];
        source.population_number_changes[p] = qbmm.number_changes[c][p];
        validate_packet(
            *transported.phases[p].population_number, source.population_number_changes[p], receipt.final_count);
    }
    result.population_events.push_back(std::move(number));
}

void SourceEngine::validate_material_endpoints(const Solver::SourceStageContext& context, const Prepared& result) const
{
    // A frozen material plan retains the actual chemistry/face endpoint. Without an authoritative
    // plan, a single signed packet must reproduce it without erasing any later incoming credit.
    const auto& catalog = options.mechanism->catalog();
    const auto& flow_options = flow->options();
    const bool capillary_plan = result.result.thermal_receipt && qbmm_detail::active_capillarity(flow_options);
    require(result.post_faces.size() == context.transport.cells.size() &&
                result.result.sources.size() == result.post_faces.size(),
        "Final source endpoint row mismatch.");
    for (size_t c = 0; c < result.post_faces.size(); ++c)
        for (size_t p = 0; p < options.phases.size(); ++p)
            for (size_t s = 0; s < catalog.species().size(); ++s)
            {
                const auto actual = physical_material_amount(result.post_faces[c], context.transport.cells[c], p, s);
                const auto validate_material =
                    (result.result.eqmom_sources ||
                        (flow_options.qbmm_bulk_gas_pool && (qbmm_bound(p) || result.result.thermal_receipt)) ||
                        (capillary_plan && !qbmm_bound(p)))
                        ? source_stage_detail::validate_source_projection
                        : Faces::validate_source_endpoint;
                validate_material(context.transport.cells[c].phases[p].moles.at(s),
                    result.result.sources[c].species_moles.at(p).at(s), actual);
            }
}

void SourceEngine::add_body_impulse(const Solver::TransportSnapshot& transport,
    const std::vector<CellSpeciesState>& endpoints, Faces::LocalSourceAccumulator& sums,
    std::vector<std::vector<double>>& gross) const
{
    const auto& catalog = options.mechanism->catalog();
    for (size_t cell = 0; cell < endpoints.size(); ++cell)
    {
        Sum mass;
        for (size_t p = 0; p < options.phases.size(); ++p)
        {
            const auto& phase = options.phases[p];
            const bool passive = passive_bulk_gas(*flow, p);
            for (size_t species = 0; species < catalog.species().size(); ++species)
            {
                const auto& descriptor = catalog.species()[species];
                const auto moles = passive ? transport.cells[cell].phases[p].moles[species]
                                           : endpoints[cell].amount(
                                                 catalog, descriptor.id, compartment(phase, species), phase.population);
                append_product(mass, moles, descriptor.molarMass);
            }
        }
        for (size_t axis = 0; axis < 3; ++axis)
        {
            const auto impulse = detail::binary64::product(
                {mass.value(), options.body_acceleration->component(axis), transport.time_step});
            sums.add_body_momentum(cell, axis, impulse);
            gross[cell].push_back(population_source_detail::narrow(std::abs(impulse)));
        }
    }
}

void SourceEngine::validate_face_receipts(const Prepared& prepared, const Solver::SourceStageContext& context) const
{
    collective_detail::collective_local_validation(context.mesh, "Ordered face receipt count",
        [&]
        {
            require(prepared.face_receipts.size() == face_stages.size(), "Face receipt stage count changed.");
            for (const auto& face : prepared.face_receipts)
                require(bool(face), "Missing immutable face receipt.");
        });
    for (size_t stage = 0; stage < face_stages.size(); ++stage)
        face_stages[stage]->validate_receipt(*prepared.face_receipts[stage], context);
}

std::vector<Solver::GrossChannelMetadata> SourceEngine::gross_event_channels(
    eqmom_native_detail::SourceBatch* sectional) const
{
    using Stage = Solver::GrossResidualStage;
    const auto np = options.phases.size(), ns = options.mechanism->catalog().species().size();
    const auto nr = options.mechanism->reactions().size();
    std::vector<Solver::GrossChannelMetadata> channels;
    const auto add_pairs = [&](Stage stage, size_t index, size_t count)
    {
        for (size_t i = 0; i < count; ++i)
        {
            channels.push_back({stage, index, 1});
            channels.push_back({stage, index, -1});
        }
    };
    channels.insert(channels.end(), nr, {Stage::Chemistry, 0, 1});  // Forward extents.
    channels.insert(channels.end(), nr, {Stage::Chemistry, 0, -1}); // Reverse extents.
    add_pairs(Stage::Chemistry, 0, np * ns + 4 * np + 2);
    for (size_t i = 0; i < face_stages.size(); ++i)
        add_pairs(Stage::FaceTransport, i, ns + 3);
    if (options.interphase)
    {
        const auto& stages = options.interphase->configuration->stages;
        for (size_t i = 0; i < stages.size(); ++i)
        {
            const auto& stage = stages[i];
            if (stage.kind == InterphaseStageKind::Material)
                channels.insert(channels.end(), stage.material.size(), {Stage::Interphase, i, 1});
            else
                add_pairs(Stage::Interphase, i, stage.heat.size());
        }
    }
    if (options.eqmom_population)
        for (size_t p = 0; p < flow->options().eqmom_families.size(); ++p)
            if (const auto& family = flow->options().eqmom_families[p])
            {
                const auto first = channels.size();
                add_pairs(Stage::EqmomPopulation, p, eqmom_native_detail::source_gross_pairs(*family));
                if (sectional && options.eqmom_substep_controls &&
                    options.eqmom_substep_controls->absolute_mass_tolerance_kg > 0.)
                {
                    sectional->gross_references.resize(channels.size());
                    eqmom_native_detail::set_gross_references(*family,
                        options.eqmom_substep_controls->absolute_mass_tolerance_kg, first, sectional->gross_references);
                }
            }
    if (options.body_acceleration)
        for (size_t axis = 0; axis < 3; ++axis)
        {
            const double value = options.body_acceleration->component(axis);
            channels.push_back({Stage::BodyImpulse, 0, (value > 0) - (value < 0)});
        }
    add_pairs(Stage::PopulationNumbers, 0, np);
    if (sectional && !sectional->gross_references.empty())
        sectional->gross_references.resize(channels.size());
    return channels;
}
} // namespace SimpleFluid::Reacting::reacting_mixture_detail
