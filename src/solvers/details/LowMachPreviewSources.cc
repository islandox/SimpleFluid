/** @file LowMachPreviewSources.cc
 * @brief Compare consecutive source receipts, gross events and signed Fourier contacts.
 */
#include "FVM/ALEControlVolumeState.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/details/LowMachConditionedThermal.hh"
#include "solvers/details/LowMachEqmomNativeSources.hh"
#include "solvers/details/LowMachPreview.hh"
#include "solvers/details/LowMachQbmmPoolGross.hh"
#include "solvers/details/LowMachSourceStage.hh"
#include "solvers/details/LowMachTurbulence.hh"
#include "solvers/details/LowMachVesselThermal.hh"
#include <Teuchos_CommHelpers.hpp>
#include <array>
#include <cmath>
#include <exception>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

namespace SimpleFluid::Reacting
{
using low_mach_detail::check;

namespace
{
using low_mach_detail::GO;
using low_mach_detail::Solver;

std::optional<Solver::GrossResidualWitness> select_residual_winner(const Teuchos::Comm<int>& comm,
    const std::optional<Solver::GrossResidualWitness>& local, double local_residual, double maximum_residual)
{
    if (comm.getSize() == 1)
        return local;
    // Select among exactly those operands which attain the reduced maximum.
    // Geometry cell IDs are unique among owners, and each owner already
    // resolved its ties by stage, channel and canonical face.
    const bool eligible = local && local_residual == maximum_residual;
    const GO local_cell = eligible ? local->geometry_cell : std::numeric_limits<GO>::max();
    GO cell;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, 1, &local_cell, &cell);
    const int absent = comm.getSize();
    const int local_owner = eligible && local_cell == cell ? comm.getRank() : absent;
    int owner;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, 1, &local_owner, &owner);
    if (owner == absent)
        return std::nullopt;

    // Keep the full native ID and stage-index widths. Encoded directions
    // 0, 1, 2 and 3 represent -1, 0, 1 and an absent direction, respectively.
    using WireIndex = std::make_unsigned_t<GO>;
    static_assert(std::numeric_limits<size_t>::digits <= std::numeric_limits<WireIndex>::digits);
    const auto encode_direction = [](std::optional<int> direction)
    { return static_cast<WireIndex>(direction.value_or(2) + 1); };
    std::array<WireIndex, 8> ids{};
    std::array<double, 9> operands{};
    if (comm.getRank() == owner)
    {
        const auto& w = *local;
        ids = {static_cast<WireIndex>(w.geometry_face.value_or(0)), w.channel,
            static_cast<WireIndex>(w.channel_metadata.stage), w.channel_metadata.stage_index,
            w.geometry_face.has_value(), encode_direction(w.channel_metadata.direction),
            encode_direction(w.current_direction), encode_direction(w.previous_direction)};
        operands = {w.current_packet, w.previous_packet, w.scale, w.relative_tolerance, w.current_decrease,
            w.current_increase, w.previous_decrease, w.previous_increase, double(w.scale_exponent)};
    }
    Teuchos::broadcast(comm, owner, int(ids.size()), ids.data());
    Teuchos::broadcast(comm, owner, int(operands.size()), operands.data());
    const auto direction = [](WireIndex encoded) -> std::optional<int>
    { return encoded == 3 ? std::nullopt : std::optional<int>(static_cast<int>(encoded) - 1); };
    const auto [face, channel, stage, stage_index, face_present, slot_direction, now_direction, old_direction] = ids;
    const auto [now, old, scale, tolerance, now_decrease, now_increase, old_decrease, old_increase, exponent] =
        operands;
    return Solver::GrossResidualWitness{.geometry_cell = cell,
        .geometry_face = face_present ? std::optional<GO>(static_cast<GO>(face)) : std::nullopt,
        .fourier_stage = face_present ? std::optional<size_t>(static_cast<size_t>(stage_index)) : std::nullopt,
        .channel_metadata = {static_cast<Solver::GrossResidualStage>(stage), static_cast<size_t>(stage_index),
            direction(slot_direction)},
        .channel = static_cast<size_t>(channel),
        .current_direction = direction(now_direction),
        .previous_direction = direction(old_direction),
        .current_packet = now,
        .previous_packet = old,
        .scale = scale,
        .relative_tolerance = tolerance,
        .current_decrease = now_decrease,
        .current_increase = now_increase,
        .previous_decrease = old_decrease,
        .previous_increase = old_increase,
        .scale_exponent = static_cast<int>(exponent)};
}
} // namespace

void LowMachMixtureSolver::Implementation::LowMachPreview::evaluate_sources(CorrectorState& current)
{
    SourceStageResult evaluated;
    std::exception_ptr callback_error;
    try
    {
        evaluated = provider->evaluate(SourceStageContext{
            last_transport, history.thermodynamic_guess, mesh, history.temperature_resolution.guess()});
    }
    catch (...)
    {
        callback_error = std::current_exception();
    }

    validate_source_packets(evaluated, callback_error);
    bind_thermal_receipt(evaluated);
    const bool global_events = validate_event_channels(evaluated);
    sources = std::move(evaluated.sources);
    gross_events = std::move(evaluated.gross_events);
    current.fourier_thermal_stages = std::move(evaluated.fourier_thermal_stages);

    compare_sources(current, evaluated, global_events);
}

void LowMachMixtureSolver::Implementation::LowMachPreview::validate_source_packets(
    SourceStageResult& evaluated, const std::exception_ptr& callback_error)
{
    collective_detail::collective_local_validation(mesh, "Source-stage returned packets",
        [&]
        {
            if (callback_error)
                std::rethrow_exception(callback_error);
            source_stage_detail::validate_packets(evaluated.sources, nc, np, ns);
            source_stage_detail::validate_events(evaluated.gross_events, nc);
            check(evaluated.fourier_gross_resolution.empty() || (controller && controller->reacting_source_authority),
                "Fourier gross resolution requires the private reacting-controller lease.");
            source_stage_detail::validate_fourier_resolution(
                evaluated.fourier_gross_resolution, evaluated.gross_events);
            check(evaluated.fourier_thermal_stages.empty() || (controller && controller->reacting_source_authority),
                "Fourier thermal stages require the private reacting-controller lease.");
            source_stage_detail::validate_number_packets(evaluated.sources, nc, d->options.phase_roles);
            if (evaluated.eqmom_sources)
            {
                check(has_eqmom && controller && controller->reacting_source_authority,
                    "Sectional EQMOM replay receipts require the reacting source controller.");
                eqmom_native_detail::validate_sources(
                    d->options, last_transport, evaluated.sources, *evaluated.eqmom_sources);
            }
            qbmm_detail::validate_sources(d->options, evaluated.sources, coherent_qbmm);
            if (coherent_qbmm)
                qbmm_detail::validate_source_receipts(d->options, last_transport, evaluated);
            else
                check(evaluated.qbmm_cells.empty(), "QBMM source receipts require the coherent controller.");
        });
    collective_detail::require_uniform_value(
        mesh, int(bool(evaluated.eqmom_sources)), "Sectional EQMOM source receipt presence");
    check(!history.eqmom_source_channel || *history.eqmom_source_channel == bool(evaluated.eqmom_sources),
        "Sectional EQMOM source ownership changed within one preview.");
    history.eqmom_source_channel = bool(evaluated.eqmom_sources);
    eqmom_sources = std::move(evaluated.eqmom_sources);
}

void LowMachMixtureSolver::Implementation::LowMachPreview::bind_thermal_receipt(SourceStageResult& evaluated)
{
    collective_detail::require_uniform_value(
        mesh, int(bool(evaluated.thermal_receipt)), "Conditioned thermal batch presence");
    std::string thermal_signature;
    collective_detail::collective_local_validation(mesh, "Conditioned thermal source receipt",
        [&]
        {
            check(!history.conditioned_channel || *history.conditioned_channel == bool(evaluated.thermal_receipt),
                "Source changed conditioned thermal ownership within one preview.");
            if (evaluated.thermal_receipt)
            {
                check(!thermal_batch ||
                          thermal_batch->configuration.get() == evaluated.thermal_receipt->configuration.get(),
                    "Conditioned source replaced its configured law object within one preview.");
                conditioned_thermal_detail::validate_batch(*evaluated.thermal_receipt,
                    SourceStageContext{last_transport, history.thermodynamic_guess, mesh}, evaluated.sources,
                    d->options, evaluated.qbmm_cells, eqmom_sources.get());
                thermal_signature = conditioned_thermal_detail::signature(*evaluated.thermal_receipt->configuration);
                check(thermal_signature.size() <= size_t(std::numeric_limits<int>::max()),
                    "Conditioned law schema is too large.");
                check(!history.conditioned_signature || *history.conditioned_signature == thermal_signature,
                    "Conditioned law/slot metadata changed within one preview.");
                last_thermal_evaluations.resize(nc);
            }
        });
    if (evaluated.thermal_receipt)
    {
        collective_detail::require_uniform_value(mesh, thermal_signature.size(), "Conditioned law signature length");
        std::string rank_zero_signature;
        collective_detail::collective_local_validation(
            mesh, "Conditioned law signature buffer", [&] { rank_zero_signature = thermal_signature; });
        Teuchos::broadcast(*mesh.owned_cell_map()->getComm(), 0, static_cast<int>(rank_zero_signature.size()),
            rank_zero_signature.data());
        collective_detail::collective_local_validation(mesh, "Conditioned law signature equality",
            [&]
            {
                check(
                    rank_zero_signature == thermal_signature, "Conditioned configured laws/slots differ across ranks.");
                history.conditioned_signature = thermal_signature;
            });
    }
    history.conditioned_channel = bool(evaluated.thermal_receipt);
    thermal_batch = std::move(evaluated.thermal_receipt);
}

bool LowMachMixtureSolver::Implementation::LowMachPreview::validate_event_channels(SourceStageResult& evaluated)
{
    int local_events = !evaluated.gross_events.empty(), global_events = 0;
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_events, &global_events);
    size_t qbmm_event_width = 0;
    if (coherent_qbmm)
    {
        const size_t local_width = local_events ? evaluated.gross_events.front().size() : 0;
        Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_width, &qbmm_event_width);
    }
    collective_detail::collective_local_validation(mesh, "Source-stage event schema",
        [&]
        {
            check(!global_events || evaluated.gross_events.size() == nc,
                "Enabled gross-event channel requires one event vector per owned cell.");
            check(!history.event_channel || *history.event_channel == bool(global_events),
                "Source stage changed its gross-event channel between correctors.");
            if (coherent_qbmm)
                for (const auto& row : evaluated.gross_events)
                    check(row.size() == qbmm_event_width, "QBMM gross-event schema differs across owners.");
            if (!evaluated.gross_channel_metadata.empty())
                for (const auto& row : evaluated.gross_events)
                    check(row.size() == evaluated.gross_channel_metadata.size(),
                        "Gross-event diagnostic metadata does not match the channel layout.");
            for (const auto& channel : evaluated.gross_channel_metadata)
            {
                check((channel.stage >= GrossResidualStage::Provider &&
                          channel.stage <= GrossResidualStage::QbmmPopulation) ||
                          (eqmom_sources && channel.stage == GrossResidualStage::EqmomPopulation),
                    "Gross-event diagnostic metadata has an invalid stage.");
                check(!channel.direction || (*channel.direction >= -1 && *channel.direction <= 1),
                    "Gross-event diagnostic metadata has an invalid direction.");
            }
            if (history.previous_transport)
            {
                source_stage_detail::validate_event_shape(evaluated.gross_events, history.previous_events);
                check(evaluated.gross_channel_metadata == history.previous_gross_metadata,
                    "Gross-event diagnostic metadata changed between correctors.");
            }
        });
    history.event_channel = bool(global_events);
    return global_events != 0;
}

void LowMachMixtureSolver::Implementation::LowMachPreview::compare_sources(
    const CorrectorState& current, SourceStageResult& evaluated, bool global_events)
{
    source_stage_detail::ResidualMaximum comparison;
    source_stage_detail::FourierComparison fourier;
    comparison.residual = global_events ? std::numeric_limits<double>::infinity() : 0;
    const bool local_fourier = !evaluated.fourier_gross_resolution.empty();
    fourier.residual = local_fourier ? std::numeric_limits<double>::infinity() : 0;
    double source_residual = std::numeric_limits<double>::infinity();
    double transport_residual = std::numeric_limits<double>::infinity();
    double shape_residual = coherent_qbmm ? std::numeric_limits<double>::infinity() : 0;
    if (history.previous_transport)
    {
        collective_detail::collective_local_validation(mesh, "Source/transport convergence",
            [&]
            {
                std::span<const eqmom_native_detail::GrossReference> references;
                source_stage_detail::EqmomEventMasses event_masses;
                if (eqmom_sources)
                {
                    references = eqmom_sources->gross_references;
                    event_masses = eqmom_sources->gross_event_masses;
                }
                comparison = source_stage_detail::event_error(gross_events, history.previous_events,
                    source_options->source_relative_tolerance, evaluated.fourier_gross_resolution, mesh,
                    evaluated.gross_channel_metadata, references, event_masses, history.previous_gross_event_masses);
                fourier = source_stage_detail::fourier_error(evaluated.fourier_gross_resolution,
                    history.previous_fourier_resolution, d->options.thermal_relative_tolerance, mesh);
                source_residual = source_stage_detail::source_error(sources, history.previous_sources, last_transport,
                    history.thermodynamic_guess, accepted, *source_options, new_caloric_scales, snapshot.caloric_scales,
                    event_masses, history.previous_gross_event_masses,
                    eqmom_sources ? eqmom_sources->event_mass_tolerance_kg : 0.);
                transport_residual = source_stage_detail::transport_error(last_transport, *history.previous_transport,
                    history.thermodynamic_guess, accepted, d->options, new_caloric_scales, snapshot.caloric_scales);
                if (coherent_qbmm)
                    shape_residual = source_stage_detail::shape_source_error(sources, history.previous_sources,
                        evaluated.qbmm_cells, qbmm_cells, last_transport, source_options->source_relative_tolerance);
            });
    }
    qbmm_cells = std::move(evaluated.qbmm_cells);
    result.source_evaluations = current.iteration + 1;
    // Empty owners have no resolution rows. Decide participation in the
    // two independent witness elections from communicator-wide information.
    const std::array local{comparison.residual, fourier.residual, fourier.fourier_uncertainty, double(local_fourier),
        source_residual, transport_residual, shape_residual};
    std::array<double, local.size()> global;
    const auto comm = mesh.owned_cell_map()->getComm();
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, int(local.size()), local.data(), global.data());
    const auto [gross_maximum, fourier_maximum, uncertainty, has_fourier, source, transport, shape] = global;
    result.maximum_event_residual = gross_maximum;
    if (has_fourier)
        result.maximum_fourier_residual = fourier_maximum;
    if (history.previous_transport)
        result.maximum_fourier_gross_comparison_uncertainty_j = uncertainty;
    auto winner = global_events && history.previous_transport
                      ? select_residual_winner(*comm, comparison.winner, comparison.residual, gross_maximum)
                      : std::nullopt;
    auto fourier_winner = has_fourier && history.previous_transport
                              ? select_residual_winner(*comm, fourier.winner, fourier.residual, fourier_maximum)
                              : std::nullopt;
    result.maximum_source_residual = source;
    result.maximum_transport_residual = transport;
    if (coherent_qbmm)
        result.maximum_shape_source_residual = shape;
    collective_detail::collective_local_validation(mesh, "Retained source corrector receipt",
        [&]
        {
            // Pool conversion appends its own channels after this comparison.
            if (d->options.qbmm_bulk_gas_pool)
                history.previous_events = gross_events;
            history.previous_fourier_resolution = std::move(evaluated.fourier_gross_resolution);
            history.previous_gross_metadata = std::move(evaluated.gross_channel_metadata);
            gross_residual_evaluations.push_back(
                {result.source_evaluations, result.maximum_event_residual, 0, std::move(winner)});
            if (has_fourier)
                fourier_residual_evaluations.push_back(
                    {result.source_evaluations, fourier_maximum, 0, std::move(fourier_winner)});
        });
}

void LowMachMixtureSolver::Implementation::LowMachPreview::apply_sources(const CorrectorState& current)
{
    collective_detail::collective_local_validation(mesh, "Low-Mach integrated local sources",
        [&]
        {
            for (size_t c = 0; c < nc; ++c)
                for (size_t a = 0; a < np; ++a)
                {
                    const bool qbmm_bound = !qbmm_families.empty() && qbmm_families[a];
                    const bool sectional = eqmom_native_detail::bound(d->options, a);
                    auto& cell = trial.cells[c];
                    auto& phase = cell.phases[a];
                    const bool material_plan_owns_stock =
                        eqmom_sources || ((d->options.qbmm_bulk_gas_pool || capillary) && thermal_batch);
                    if (coherent_qbmm && qbmm_bound)
                    {
                        const auto& endpoint = *qbmm_cells[c][a];
                        phase.moles = endpoint.final_moles;
                        cell.phase_numbers[a] = endpoint.final_count;
                        cell.qbmm_shape[a] = endpoint.final_shape;
                    }
                    if (eqmom_sources)
                    {
                        phase.moles = eqmom_sources->final_moles[c][a];
                        if (sectional)
                        {
                            if (const auto& receipt = eqmom_sources->cells[c][a])
                            {
                                cell.eqmom_shape[a] = receipt->successor.population.shape;
                                cell.phase_numbers[a] = receipt->successor.population.number;
                            }
                        }
                    }
                    else if (!(coherent_qbmm && qbmm_bound) && material_plan_owns_stock)
                        phase.moles = thermal_batch->cells[c].final_moles[a];
                    for (size_t s = 0; s < ns; ++s)
                    {
                        if (!qbmm_bound && !material_plan_owns_stock && !sources.empty() &&
                            !sources[c].species_moles.empty())
                        {
                            check(!sectional || sources[c].species_moles[a][s] == 0.,
                                "Sectional phase material changes require constructive source receipts.");
                            phase.moles[s] += sources[c].species_moles[a][s];
                        }
                        check(std::isfinite(phase.moles[s]) && phase.moles[s] >= 0,
                            "Low-Mach source/transport overdraws phase species.");
                    }
                    if (!qbmm_bound && !sources.empty() && !sources[c].population_number_changes.empty() &&
                        cell.phase_numbers[a])
                    {
                        check(!sectional || eqmom_sources || sources[c].population_number_changes[a] == 0.,
                            "Sectional population changes require constructive source receipts.");
                        if (!sectional)
                            *cell.phase_numbers[a] += sources[c].population_number_changes[a];
                    }
                    if (!sources.empty() && !sources[c].internal_energy.empty())
                        phase.internal_energy += sources[c].internal_energy[a];
                }
        });
    collective_detail::collective_local_validation(mesh, "Joint phase mole/number source admissibility",
        [&]
        {
            for (const auto& cell : trial.cells)
                source_stage_detail::validate_phase_numbers(cell, d->options.phase_roles);
            if (coherent_qbmm)
                qbmm_detail::validate_state(d->options, trial);
        });

    apply_participant_heat(current);
}

void LowMachMixtureSolver::Implementation::LowMachPreview::apply_participant_heat(const CorrectorState& current)
{
    if (vessel_thermal)
    {
        vessel_thermal->evaluate_trial_flux(
            d->mesh, d->options, history.thermodynamic_guess, trial, current.adv_volumes, wall_energy);
        collective_detail::collective_local_validation(mesh, "Apply vessel thermal boundary heat",
            [&]
            {
                for (size_t c = 0; c < nc; ++c)
                    if (wall_energy[c] != 0.0)
                    {
                        trial.cells[c].phases[*wall_recipient].internal_energy += wall_energy[c];
                        caloric_energy_target[c][*wall_recipient] += wall_energy[c];
                    }
            });
    }
    if (d->turbulence)
    {
        d->turbulence->prepare_turbulent_fourier(d->options, history.thermodynamic_guess, trial, dt, turb_energy,
            turb_recipient, turb_fourier_stage, turb_fourier_exchange_j);
        collective_detail::collective_local_validation(mesh, "Apply turbulent Fourier interior heat",
            [&]
            {
                for (size_t c = 0; c < nc; ++c)
                    if (turb_energy[c] != 0.0)
                    {
                        trial.cells[c].phases[turb_recipient[c]].internal_energy += turb_energy[c];
                        caloric_energy_target[c][turb_recipient[c]] += turb_energy[c];
                    }
            });
    }
}

void LowMachMixtureSolver::Implementation::LowMachPreview::compare_conditioned_receipts()
{
    if (thermal_batch)
    {
        double local_conditioned = std::numeric_limits<double>::infinity();
        collective_detail::collective_local_validation(mesh, "Actual conditioned energy/plan convergence",
            [&]
            {
                if (history.previous_thermal_batch && history.previous_transport)
                    local_conditioned = conditioned_thermal_detail::convergence(*thermal_batch,
                        *history.previous_thermal_batch, last_thermal_evaluations, history.previous_thermal_evaluations,
                        last_transport, *history.previous_transport, source_options->source_relative_tolerance);
                history.previous_thermal_batch = thermal_batch;
            });
        result.maximum_conditioned_thermal_residual = d->maximum(local_conditioned);
        result.maximum_source_residual =
            std::max(result.maximum_source_residual, result.maximum_conditioned_thermal_residual);
    }
}

void LowMachMixtureSolver::Implementation::LowMachPreview::compare_pool_events(int iteration)
{
    if (const auto& pool = d->options.qbmm_bulk_gas_pool)
    {
        auto conversion =
            qbmm_detail::pool_gross(*pool, mesh, qbmm_cells, thermal_batch.get(), last_thermal_evaluations);
        source_stage_detail::ResidualMaximum comparison;
        collective_detail::collective_local_validation(mesh, "QBMM pool gross convergence",
            [&]
            {
                if (iteration > 0)
                {
                    comparison = source_stage_detail::event_error(conversion.rows, history.previous_pool_events,
                        source_options->source_relative_tolerance, {}, mesh, conversion.metadata);
                    if (comparison.winner)
                        comparison.winner->channel += gross_events.front().size();
                }
                for (size_t c = 0; c < nc; ++c)
                    gross_events[c].insert(gross_events[c].end(), conversion.rows[c].begin(), conversion.rows[c].end());
            });
        const double residual = d->maximum(comparison.residual);
        if (residual > result.maximum_event_residual)
        {
            gross_residual_evaluations.back().winner = select_residual_winner(
                *mesh.owned_cell_map()->getComm(), comparison.winner, comparison.residual, residual);
            result.maximum_event_residual = residual;
            gross_residual_evaluations.back().normalized_residual = residual;
        }
        history.previous_pool_events = std::move(conversion.rows);
        result.pool_conversion = std::move(conversion.totals);
    }
}
} // namespace SimpleFluid::Reacting
