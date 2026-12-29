/** @file ReactingMixtureTransactions.cc
 * @brief Immutable reacting previews, collective commit, and rollback.
 */
#include "MoM/details/EqmomNodePreview.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/details/LowMachPopulationSource.hh"
#include "solvers/details/LowMachQbmmControllerRestart.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "solvers/details/LowMachVentedSurface.hh"
#include "solvers/details/ReactingMixtureController.hh"
#include "solvers/details/ReactingMixtureSourceEngine.hh"
#include "utils/Require.hh"
#include "utils/details/Binary64Arithmetic.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace SimpleFluid::Reacting
{
using reacting_mixture_detail::Solver;
using reacting_mixture_detail::SourceReceipt;

namespace reacting_mixture_detail
{
struct SIMPLEFLUID_SOLVERS_LOCAL SourceReceipt
{
    std::vector<size_t> qbmm_source_schedule;
    eqmom_native_detail::SourceSchedules eqmom_source_schedules;
    Solver::TransportSnapshot transport;
    SourceEngine::Prepared prepared;
};
} // namespace reacting_mixture_detail

namespace
{
bool identical_sources(std::span<const Solver::CellSources> a, std::span<const Solver::CellSources> b)
{
    if (a.size() != b.size())
        return false;
    for (size_t c = 0; c < a.size(); ++c)
    {
        if (a[c].species_moles != b[c].species_moles || a[c].internal_energy != b[c].internal_energy ||
            a[c].population_number_changes != b[c].population_number_changes ||
            a[c].qbmm_shape_changes != b[c].qbmm_shape_changes || a[c].impulse_parts != b[c].impulse_parts)
            return false;
        for (size_t axis = 0; axis < 3; ++axis)
            if (a[c].momentum.component(axis) != b[c].momentum.component(axis))
                return false;
    }
    return true;
}
} // namespace

using Sum = detail::CompensatedSum<double>;
using detail::binary64::append_product;

double ReactingMixtureCoupler::Implementation::prescribed_target(double dt) const
{
    const auto& mesh = *flow->mesh();
    double target_surface = 0;
    if (options.planar_motion)
    {
        collective_detail::collective_local_validation(mesh, "Prescribed planar target law",
            [&]
            {
                target_surface = options.planar_motion->target_surface(flow->state().time, dt);
                require(std::isfinite(target_surface), "Prescribed planar target must be finite.");
            });
        collective_detail::require_uniform_value(mesh, target_surface, "Prescribed planar target");
    }
    return target_surface;
}

std::shared_ptr<const Solver::SourceStageProvider> ReactingMixtureCoupler::Implementation::make_source_provider(
    std::shared_ptr<SourceReceipt>& receipt) const
{
    const auto& mesh = *flow->mesh();
    std::shared_ptr<const Solver::SourceStageProvider> provider;
    collective_detail::collective_local_validation(mesh, "Allocate immutable source provider",
        [&]
        {
            receipt = std::make_shared<SourceReceipt>();
            if (options.qbmm_source_substep_relative_tolerance > 0)
                receipt->qbmm_source_schedule.assign(mesh.num_owned_cells(), 1);
            if (options.eqmom_substep_controls && options.eqmom_retain_substep_schedule)
                receipt->eqmom_source_schedules.resize(
                    mesh.num_owned_cells(), std::vector<eqmom_source_detail::SubstepSchedule>(options.phases.size()));
            provider = std::make_shared<const Solver::SourceStageProvider>(Solver::SourceStageProvider{
                source_provider_identity(), options.source_revision, options.mechanism->catalog().fingerprint(),
                [engine = source_engine, receipt](const Solver::SourceStageContext& context)
                {
                    // This is a communicating stage. Its local chemistry and each face stage own their fences.
                    // The next evaluation replaces this candidate. The preview
                    // has already saved the comparison channels and schedules.
                    receipt->prepared.result.eqmom_sources.reset();
                    auto prepared =
                        engine->prepare(context, receipt->qbmm_source_schedule, receipt->eqmom_source_schedules);
                    engine->validate_face_receipts(prepared, context);
                    Solver::SourceStageResult result;
                    collective_detail::collective_local_validation(context.mesh, "Retain composed source receipt",
                        [&]
                        {
                            receipt->transport = context.transport;
                            receipt->prepared = std::move(prepared);
                            result = receipt->prepared.result;
                        });
                    return result;
                },
                options.source_relative_tolerance, options.maximum_correctors, options.body_acceleration});
        });
    return provider;
}

std::string ReactingMixtureCoupler::Implementation::source_provider_identity() const
{
    return "ReactingMixtureCoupler:" + options.source_identity +
           (options.population_events ? (":population:" + std::to_string(options.population_events->identity.size()) +
                                            ":" + options.population_events->identity + ":" +
                                            std::to_string(options.population_events->revision))
                                      : std::string{}) +
           (options.qbmm_population ? (":qbmm:" + std::to_string(options.qbmm_population->metadata.identity.size()) +
                                          ":" + options.qbmm_population->metadata.identity + ":" +
                                          std::to_string(options.qbmm_population->metadata.revision))
                                    : std::string{}) +
           (options.eqmom_population ? (":eqmom:" + std::to_string(options.eqmom_population->metadata.identity.size()) +
                                           ":" + options.eqmom_population->metadata.identity + ":" +
                                           std::to_string(options.eqmom_population->metadata.revision))
                                     : std::string{}) +
           (flow->options().qbmm_bulk_gas_pool
                   ? (":qbmm-pool:" + std::to_string(flow->options().qbmm_bulk_gas_pool->fingerprint()))
                   : std::string{}) +
           (options.planar_motion
                   ? (":motion:" + std::to_string(options.planar_motion->identity.size()) + ":" +
                         options.planar_motion->identity + ":" + std::to_string(options.planar_motion->revision))
                   : std::string{}) +
           (options.interphase ? (":interphase:" + std::to_string(options.interphase->metadata.identity.size()) + ":" +
                                     options.interphase->metadata.identity + ":" +
                                     std::to_string(options.interphase->metadata.revision))
                               : std::string{});
}

Solver::Trial ReactingMixtureCoupler::Implementation::run_flow_preview(double dt, double target_surface, bool has_qbmm,
    std::shared_ptr<SourceReceipt>& receipt, std::optional<reacting_surface_detail::Preview>& vented_preview,
    vessel_thermal_detail::Transaction* vessel_tx) const
{
    const auto& mesh = *flow->mesh();
    if (vented_surface)
    {
        const auto& controls = *options.vented_surface;
        vented_detail::AcceptedSnapshot snapshot;
        vented_detail::HeightHistory heights;
        heights.axis = static_cast<size_t>(motion->options().axis);
        heights.bottom = motion->reference_geometry_edges()[heights.axis].front();
        heights.full_height = motion->options().deformation_start_elevation.value_or(heights.bottom) == heights.bottom;
        vented_detail::Boundary boundary{controls.ambient_pressure, vented_surface->cap_faces(), controls.escape_eqmom,
            controls.eqmom_escape_policy,
            controls.warm_start_height_iterations ||
                    controls.height_coupling == MixtureVentedSurfaceOptions::HeightCoupling::CoupledPicard
                ? &heights
                : nullptr};
        boundary.snapshot = &snapshot;
        reacting_surface_detail::ReactingVentedSurface::StageFlow stage_flow;
        collective_detail::collective_local_validation(mesh, "Prepare vented flow preview callback",
            [&]
            {
                stage_flow = [&](double elevation, vented_detail::CoupledStep* coupled)
                {
                    boundary.coupled = coupled;
                    heights.previous = heights.target;
                    heights.target = elevation;
                    return flow->preview_vented(
                        dt, *motion, elevation, make_source_provider(receipt), &*lease, boundary, vessel_tx);
                };
            });
        vented_preview.emplace(vented_surface->preview(*flow, options, *motion, dt, stage_flow));
        return std::move(vented_preview->flow);
    }
    auto provider = make_source_provider(receipt);
    if (motion)
    {
        if (vessel_tx)
            return flow
                ->preview_planar_impl(
                    dt, *motion, target_surface, {}, std::move(provider), &*lease, has_qbmm, nullptr, vessel_tx)
                .value();
        return has_qbmm ? flow->preview_ale_with_qbmm_sources(dt, *motion, target_surface, std::move(provider), &*lease)
                        : flow->preview_ale_with_sources(dt, *motion, target_surface, std::move(provider), &*lease);
    }
    if (vessel_tx)
        return flow
            ->preview_impl(dt, {}, std::move(provider), &*lease, nullptr, has_qbmm, nullptr, {}, nullptr, vessel_tx)
            .value();
    return has_qbmm ? flow->preview_with_qbmm_sources(dt, std::move(provider), &*lease)
                    : flow->preview_with_sources(dt, std::move(provider), &*lease);
}

void ReactingMixtureCoupler::Implementation::validate_preview_receipt(
    const SourceReceipt& receipt, const Solver::Trial& flow_trial) const
{
    const auto& mesh = *flow->mesh();
    collective_detail::collective_local_validation(mesh, "Reacting mixture immutable source receipt",
        [&]
        {
            require(receipt.transport == flow_trial.transport_snapshot(),
                "Reaction receipt does not match the accepted transport trial.");
            require(identical_sources(receipt.prepared.result.sources, flow_trial.integrated_sources()),
                "Reaction receipt does not match the exact applied source packets.");
            require(receipt.prepared.result.thermal_receipt.get() == flow_trial.conditioned_thermal_receipt().get(),
                "Interphase receipt does not match the exact frozen flow thermal plan.");
            require(receipt.prepared.result.eqmom_sources.get() == flow_trial.eqmom_source_receipt().get(),
                "EQMOM source receipt does not match the exact frozen flow source stage.");
            if (flow_trial.conditioned_thermal_receipt())
            {
                const auto evaluations = flow_trial.final_thermal_evaluations();
                require(evaluations.size() == flow_trial.state().cells.size(), "Final thermal receipt layout differs.");
                for (size_t c = 0; c < evaluations.size(); ++c)
                    for (size_t a = 0; a < evaluations[c].phases.size(); ++a)
                    {
                        const auto& x = evaluations[c].phases[a];
                        const auto& y = flow_trial.state().cells[c].phases[a];
                        require(x.thermodynamics.get() == y.thermodynamics.get() && x.moles == y.moles &&
                                    x.internal_energy == y.internal_energy && x.temperature == y.temperature &&
                                    x.absolute_pressure == y.absolute_pressure,
                            "Final thermal evaluation does not match the exact accepted phase state.");
                    }
            }
            const auto events = flow_trial.integrated_gross_events();
            const auto& supplied = receipt.prepared.result.gross_events;
            require(events.size() == supplied.size(), "Reaction receipt gross cell layout differs.");
            const auto enabled =
                std::ranges::count_if(flow->options().qbmm_families, [](const auto& family) { return bool(family); });
            const auto pool_width = flow->options().qbmm_bulk_gas_pool
                                        ? Solver::qbmm_pool_gross_width(options.mechanism->catalog().species().size())
                                        : 0;
            const auto native_width =
                Solver::QbmmSourceReceipt::gross_channels * static_cast<size_t>(enabled) + pool_width;
            for (size_t c = 0; c < events.size(); ++c)
                require(events[c].size() == supplied[c].size() + native_width &&
                            std::ranges::equal(std::span(events[c]).first(supplied[c].size()), supplied[c]),
                    "Reaction receipt does not match the exact provider-supplied gross channels.");
        });
    const Solver::SourceStageContext final_context{flow_trial.transport_snapshot(), flow_trial.state(), mesh};
    // ALE receipts were producer/phase/epoch validated inside the active source callback.
    // The exact immutable transport/source/gross equality above binds that proof to the retained trial.
    // Its live geometry is now rolled back, so only fixed-grid previews repeat live-epoch validation.
    if (!motion)
        source_engine->validate_face_receipts(receipt.prepared, final_context);
}

void ReactingMixtureCoupler::Implementation::retain_preview(const ReactingMixtureCoupler* owner,
    Solver::Trial& flow_trial, SourceReceipt& receipt, std::optional<reacting_surface_detail::Preview>& vented_preview,
    bool has_qbmm, std::shared_ptr<Trial::Data>& data) const
{
    const auto& mesh = *flow->mesh();
    if (has_qbmm)
        flow->finalize_qbmm_balances(flow_trial, std::span<const SpeciesSourceLedger>(receipt.prepared.ledgers));
    auto statistics = totals(receipt.prepared.ledgers, flow_trial.integrated_sources(),
        receipt.prepared.population_events, flow_trial.qbmm_source_cells(), flow_trial.eqmom_source_receipt().get(),
        flow_trial.final_thermal_evaluations(), flow_trial.diagnostics().source_evaluations, flow_trial.diagnostics());
    if (has_qbmm)
    {
        const auto comm = mesh.owned_cell_map()->getComm();
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &receipt.prepared.maximum_qbmm_source_substeps,
            &statistics.maximum_qbmm_source_substeps);
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_SUM, 1, &receipt.prepared.qbmm_source_substep_retries,
            &statistics.qbmm_source_substep_retries);
    }
    std::optional<MixtureVesselThermalDiagnostics> vessel_summary;
    if (vessel_thermal)
    {
        collective_detail::collective_local_validation(mesh, "Retained vessel thermal receipt presence",
            [&]
            {
                require(
                    flow_trial.diagnostics().vessel_thermal.has_value() && bool(flow_trial.vessel_thermal_candidate),
                    "Vessel thermal flow trial is missing its retained receipt or participant candidate.");
            });
        vessel_summary = vessel_thermal->summarize_diagnostics(mesh, *flow_trial.diagnostics().vessel_thermal);
    }
    collective_detail::collective_local_validation(mesh, "Retain immutable reacting trial",
        [&]
        {
            data = std::make_shared<Trial::Data>();
            data->owner = owner;
            data->revision = generation;
            data->diagnostics = std::move(statistics);
            data->vessel_thermal = flow_trial.vessel_thermal_candidate;
            data->flow = std::move(flow_trial);
            data->ledgers = std::move(receipt.prepared.ledgers);
            data->face_receipts = std::move(receipt.prepared.face_receipts);
            data->population_events = std::move(receipt.prepared.population_events);
            if (vented_preview)
            {
                data->vented_surface.emplace(std::move(vented_preview->surface));
                data->diagnostics.vented_surface.emplace(std::move(vented_preview->diagnostics));
            }
            if (vessel_summary)
                data->diagnostics.vessel_thermal = std::move(*vessel_summary);
        });
}

ReactingMixtureCoupler::Diagnostics ReactingMixtureCoupler::Implementation::totals(
    const std::vector<SpeciesSourceLedger>& ledgers, std::span<const Solver::CellSources> applied,
    std::span<const MixturePopulationEventReceipt> populations, const Solver::QbmmSourceCells& qbmm,
    const eqmom_native_detail::SourceBatch* sectional, std::span<const PressureConditionedThermalEvaluation> thermal,
    int correctors, const Solver::Diagnostics& flow_statistics) const
{
    const auto nr = options.mechanism->reactions().size();
    std::vector<double> local, global;
    collective_detail::collective_local_validation(*flow->mesh(), "Reacting source reduction input",
        [&]
        {
            require(ledgers.size() == applied.size(), "Reaction diagnostics must match applied owned packets.");
            require(nr <= (size_t(std::numeric_limits<int>::max()) - 5) / 3, "Too many reaction diagnostic entries.");
            std::vector<Sum> sums(3 * nr + 5);
            for (const auto& ledger : ledgers)
            {
                for (size_t r = 0; r < nr; ++r)
                {
                    sums[r] += ledger.reactionExtents.at(r);
                    sums[nr + r] += ledger.forwardReactionExtents.at(r);
                    sums[2 * nr + r] += ledger.reverseReactionExtents.at(r);
                }
                sums[3 * nr] += ledger.reactionHeat;
                sums[3 * nr + 1] += ledger.externalHeat;
                sums[3 * nr + 2] += ledger.transferEnergy;
                sums[3 * nr + 3] += ledger.externalMass;
            }
            for (const auto& cell : qbmm)
                for (const auto& family : cell)
                    if (family)
                        for (const auto& event : family->events)
                            for (const auto& raw : event.transfers)
                                if (const auto* reservoir =
                                        std::get_if<QbmmReservoirExchange>(&raw.transfer.counterpart))
                                {
                                    sums[3 * nr + 2] += reservoir->energy_j;
                                    const auto& species = options.mechanism->catalog().species();
                                    for (size_t i = 0; i < species.size(); ++i)
                                    {
                                        const double moles = raw.transfer.moles.at(i);
                                        sums[3 * nr + 3] += (raw.into_family ? moles : -moles) * species[i].molarMass;
                                    }
                                }
            if (sectional)
                for (const auto& cell : sectional->cells)
                    for (const auto& family : cell)
                        if (family)
                            for (size_t s = 0; s < family->external_moles.size(); ++s)
                                append_product(sums[3 * nr + 3], family->external_moles[s],
                                    options.mechanism->catalog().species()[s].molarMass);
            // These are the final applied physical packets, after every raw face/source cancellation.
            // Keep one rank-local sum across all cells and phases rather than first rounding cell totals.
            require(!source_engine->thermal_configuration || thermal.size() == applied.size(),
                "Final thermal diagnostic receipt row mismatch.");
            for (size_t c = 0; c < applied.size(); ++c)
            {
                const auto& energies =
                    source_engine->thermal_configuration ? thermal[c].applied_phase_energy : applied[c].internal_energy;
                for (const auto value : energies)
                    sums[3 * nr + 4] += value;
            }
            local.resize(sums.size());
            global.resize(sums.size());
            for (size_t i = 0; i < local.size(); ++i)
            {
                const auto value = sums[i].value();
                local[i] = static_cast<double>(value);
                require(std::isfinite(value) && std::isfinite(local[i]) && (value == 0 || local[i] != 0),
                    "Reaction diagnostic overflow or underflow.");
            }
        });
    Teuchos::reduceAll(*flow->mesh()->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, static_cast<int>(local.size()),
        local.data(), global.data());
    Diagnostics result;
    collective_detail::collective_local_validation(*flow->mesh(), "Reacting source reduction report",
        [&]
        {
            for (const auto value : global)
                require(std::isfinite(value), "Global reaction diagnostic overflow.");
            result.correctors = correctors;
            result.reaction_extents.assign(global.begin(), global.begin() + nr);
            result.forward_reaction_extents.assign(global.begin() + nr, global.begin() + 2 * nr);
            result.reverse_reaction_extents.assign(global.begin() + 2 * nr, global.begin() + 3 * nr);
            result.chemical_heat = global[3 * nr];
            result.external_heat = global[3 * nr + 1];
            const double sectional_reservoir_energy = flow_statistics.eqmom_reservoir_energy;
            result.transfer_energy = global[3 * nr + 2] + sectional_reservoir_energy;
            result.external_mass = global[3 * nr + 3];
            result.net_thermal_energy =
                global[3 * nr + 4] + (source_engine->thermal_configuration ? 0. : sectional_reservoir_energy);
            require(std::isfinite(result.transfer_energy) && std::isfinite(result.net_thermal_energy),
                "Global reaction thermal energy overflow.");
            result.flow = flow_statistics;
        });
    // All ranks, including empty owners, reduce the same immutable physical-role layout.
    std::vector<double> local_numbers, global_numbers;
    const size_t np = options.phases.size();
    collective_detail::collective_local_validation(*flow->mesh(), "Population event diagnostics",
        [&]
        {
            require(populations.size() == applied.size() && np <= size_t(std::numeric_limits<int>::max()) / 3,
                "Population diagnostics row/phase layout differs.");
            std::vector<Sum> totals(3 * np);
            for (size_t c = 0; c < populations.size(); ++c)
            {
                const auto& receipt = populations[c];
                require(receipt.births.size() == np && receipt.deaths.size() == np && receipt.changes.size() == np,
                    "Population receipt diagnostic shape differs.");
                for (size_t p = 0; p < np; ++p)
                {
                    totals[p] += receipt.births[p];
                    totals[np + p] += receipt.deaths[p];
                    totals[2 * np + p] += applied[c].population_number_changes.at(p);
                    if (sectional)
                        if (const auto& family = sectional->cells[c][p])
                        {
                            totals[p] += family->births;
                            totals[np + p] += family->deaths;
                        }
                    if (!qbmm.empty() && qbmm[c][p])
                        for (const auto& event : qbmm[c][p]->events)
                        {
                            if (event.kind == QbmmEventKind::Birth)
                                totals[p] += qbmm_detail::source_receipt_number(event.gross_created[0]);
                            if (event.kind == QbmmEventKind::Disappearance)
                                totals[np + p] += qbmm_detail::source_receipt_number(event.gross_consumed[0]);
                        }
                }
            }
            local_numbers.resize(totals.size());
            global_numbers.resize(totals.size());
            for (size_t i = 0; i < totals.size(); ++i)
                local_numbers[i] = population_source_detail::narrow(totals[i].value());
        });
    Teuchos::reduceAll(*flow->mesh()->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM,
        static_cast<int>(local_numbers.size()), local_numbers.data(), global_numbers.data());
    collective_detail::collective_local_validation(*flow->mesh(), "Population event global diagnostic report",
        [&]
        {
            for (double n : global_numbers)
                require(std::isfinite(n), "Population global diagnostics overflow.");
            result.population_births.assign(global_numbers.begin(), global_numbers.begin() + np);
            result.population_deaths.assign(global_numbers.begin() + np, global_numbers.begin() + 2 * np);
            result.population_number_changes.assign(global_numbers.begin() + 2 * np, global_numbers.end());
        });
    return result;
}

ReactingMixtureCoupler::Trial ReactingMixtureCoupler::preview(double dt)
{
    const auto& mesh = *d->flow->mesh();
    Solver::require_uniform_advancement(mesh, Solver::AdvancementOperation::ControllerPreview);
    collective_detail::collective_local_validation(mesh, "Reacting mixture timestep",
        [&] { require(std::isfinite(dt) && dt > 0, "Reacting mixture timestep must be positive and finite."); });
    collective_detail::require_uniform_value(mesh, dt, "Reacting mixture timestep");
    const double target_surface = d->prescribed_target(dt);
    std::shared_ptr<SourceReceipt> receipt;
    const bool has_qbmm = !d->flow->options().qbmm_families.empty();
    std::optional<reacting_vessel_thermal_detail::ReactingVesselThermal::PreviewSession> vessel_session;
    if (d->vessel_thermal)
        vessel_session.emplace(d->vessel_thermal->begin_preview(*d->flow, d->flow->state().time, dt));
    auto* vessel_tx = vessel_session ? &vessel_session->transaction() : nullptr;

    std::optional<reacting_surface_detail::Preview> vented_preview;
    std::shared_ptr<Trial::Data> data;
    std::optional<eqmom_source_detail::EqmomNodePreview> node;
    try
    {
        if (d->options.eqmom_population)
            node.emplace(mesh.owned_cell_map()->getComm(), d->source_engine.get());
        auto flow_trial = d->run_flow_preview(dt, target_surface, has_qbmm, receipt, vented_preview, vessel_tx);
        d->validate_preview_receipt(*receipt, flow_trial);
        d->retain_preview(this, flow_trial, *receipt, vented_preview, has_qbmm, data);
        // The flow trial retains the immutable provider lifetime. Release this
        // temporary duplicate after exact verification and candidate retention.
        *receipt = {};
        if (vessel_session)
            vessel_session->restore_accepted(mesh);
    }
    catch (...)
    {
        if (node)
            node->close_collectively();
        if (vessel_session)
            vessel_session->restore_accepted(mesh);
        throw;
    }
    if (node)
        node->close_collectively();
    Trial result;
    result.d = std::move(data);
    return result;
}

void ReactingMixtureCoupler::commit(const Trial& trial)
{
    const auto& mesh = *d->flow->mesh();
    Solver::require_uniform_advancement(mesh, Solver::AdvancementOperation::ControllerCommit);
    Diagnostics candidate;
    std::optional<reacting_surface_detail::Checkpoint> surface;
    collective_detail::collective_local_validation(mesh, "Reacting mixture commit preflight",
        [&]
        {
            require(trial.d && trial.d->owner == this && trial.d->revision == d->generation,
                "Reacting mixture trial is foreign, stale or already committed.");
            require(d->generation != std::numeric_limits<std::uint64_t>::max(),
                "Reacting mixture controller generation exhausted.");
            candidate = trial.d->diagnostics;
            if (d->vented_surface)
            {
                require(
                    trial.d->vented_surface.has_value(), "Vented surface trial has no retained receiver candidate.");
                surface.emplace(d->vented_surface->prepare_commit(*trial.d->vented_surface));
            }
        });
    if (!d->motion)
        d->flow->require_fixed_trial_selection(trial.d->flow);
    const Solver::ControllerRestartDiagnostics diagnostics{d->options.mechanism->reactions().size(), &candidate};
    std::optional<reacting_vessel_thermal_detail::ReactingVesselThermal::CommitStaging> vessel_commit;
    if (d->vessel_thermal)
        vessel_commit.emplace(d->vessel_thermal->prepare_commit(mesh, trial.d->vessel_thermal));
    try
    {
        if (d->motion)
            d->flow->commit_planar_impl(trial.d->flow, *d->motion, &*d->lease, &diagnostics);
        else
            d->flow->commit_fixed(trial.d->flow, &*d->lease, &diagnostics);
    }
    catch (...)
    {
        if (vessel_commit)
            vessel_commit->rollback(mesh);
        throw;
    }
    if (surface)
        d->vented_surface->publish(std::move(*surface));
    if (vessel_commit)
        vessel_commit->publish();
    if (d->motion && candidate.flow.turbulence)
    {
        const auto& accepted = *d->flow->diagnostics().turbulence;
        candidate.flow.turbulence->geometry_epoch = accepted.geometry_epoch;
        candidate.flow.turbulence->wall_distance_epoch = accepted.wall_distance_epoch;
    }
    d->diagnostics = std::move(candidate);
    ++d->generation;
}
ReactingMixtureCoupler::Diagnostics ReactingMixtureCoupler::advance(double dt)
{
    const auto trial = preview(dt);
    commit(trial);
    return d->diagnostics;
}
ReactingMixtureCoupler::Checkpoint ReactingMixtureCoupler::checkpoint() const
{
    Checkpoint result;
    result.owner = this;
    result.flow = d->motion ? d->flow->checkpoint(*d->motion) : d->flow->checkpoint();
    collective_detail::collective_local_validation(*d->flow->mesh(), "Reacting mixture checkpoint capture",
        [&]
        {
            result.diagnostics = d->diagnostics;
            result.diagnostics.flow.body_acceleration_m_per_s2 = result.flow.diagnostics.body_acceleration_m_per_s2;
            if (d->vented_surface)
                result.vented_surface =
                    std::make_shared<const reacting_surface_detail::Checkpoint>(d->vented_surface->checkpoint());
        });
    if (d->vessel_thermal)
        result.vessel_thermal = d->vessel_thermal->checkpoint(*d->flow->mesh());
    return result;
}
void ReactingMixtureCoupler::restore(const Checkpoint& checkpoint)
{
    collective_detail::require_uniform_value(*d->flow->mesh(), d->generation, "Reacting mixture restore generation");
    Diagnostics restored;
    std::optional<reacting_surface_detail::Checkpoint> surface;
    collective_detail::collective_local_validation(*d->flow->mesh(), "Reacting mixture checkpoint owner",
        [&]
        {
            require(checkpoint.owner == this, "Reacting mixture checkpoint belongs to another controller.");
            require(d->generation != std::numeric_limits<std::uint64_t>::max(),
                "Reacting mixture controller generation exhausted.");
            restored = checkpoint.diagnostics;
            if (d->vented_surface)
            {
                require(bool(checkpoint.vented_surface), "Vented surface checkpoint has no receiver state.");
                surface.emplace(d->vented_surface->prepare_restore(*checkpoint.vented_surface));
            }
        });
    if (!d->motion)
        d->flow->require_fixed_checkpoint_selection(checkpoint.flow);
    std::optional<reacting_vessel_thermal_detail::ReactingVesselThermal::CommitStaging> vessel_restore;
    if (d->vessel_thermal)
        vessel_restore.emplace(d->vessel_thermal->prepare_restore(*d->flow->mesh(), checkpoint.vessel_thermal));
    try
    {
        if (d->motion)
            d->flow->restore(checkpoint.flow, *d->motion, &*d->lease);
        else
            d->flow->restore(checkpoint.flow, &*d->lease);
    }
    catch (...)
    {
        if (vessel_restore)
            vessel_restore->rollback(*d->flow->mesh());
        throw;
    }
    if (surface)
        d->vented_surface->publish(std::move(*surface));
    if (vessel_restore)
        vessel_restore->disarm();
    if (d->motion && restored.flow.turbulence)
    {
        const auto& accepted = *d->flow->diagnostics().turbulence;
        restored.flow.turbulence->geometry_epoch = accepted.geometry_epoch;
        restored.flow.turbulence->wall_distance_epoch = accepted.wall_distance_epoch;
    }
    d->diagnostics = std::move(restored);
    ++d->generation;
}
} // namespace SimpleFluid::Reacting
