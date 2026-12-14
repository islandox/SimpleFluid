/** @file ReactingMixtureCoupler.cc
 * @brief Reacting mixture controller queries and portable restart.
 */
#include "equations/CollectiveValidation.hh"
#include "solvers/details/LowMachQbmmControllerRestart.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "solvers/details/ReactingCoupledRestart.hh"
#include "solvers/details/ReactingMixtureController.hh"
#include "solvers/details/ReactingMixtureSourceEngine.hh"
#include "utils/Require.hh"
#include <limits>
#include <utility>

namespace SimpleFluid::Reacting
{
using reacting_mixture_detail::Solver;
using reacting_mixture_detail::SourceEngine;

ReactingMixtureCoupler::ReactingMixtureCoupler(std::shared_ptr<Solver> solver, ReactingMixtureOptions options)
{
    require(bool(solver), "Reacting mixture controller requires shared solver ownership.");
    d = std::make_unique<Implementation>(std::move(solver), std::move(options));
}
ReactingMixtureCoupler::~ReactingMixtureCoupler() = default;
const std::shared_ptr<Solver>& ReactingMixtureCoupler::solver() const noexcept
{
    return d->flow;
}
const ReactingMixtureCoupler::Diagnostics& ReactingMixtureCoupler::diagnostics() const noexcept
{
    return d->diagnostics;
}

Solver::QbmmReport ReactingMixtureCoupler::qbmm_report() const
{
    return qbmm_report_impl(nullptr);
}

Solver::QbmmReport ReactingMixtureCoupler::qbmm_report(const Trial& trial) const
{
    return qbmm_report_impl(&trial);
}

Solver::QbmmReport ReactingMixtureCoupler::qbmm_report_impl(const Trial* trial) const
{
    collective_detail::collective_local_validation(*d->flow->mesh(), "Reacting QBMM report selection",
        [&]
        {
            require(!trial || (trial->d && trial->d->owner == this && trial->d->revision == d->generation),
                "Reacting QBMM report trial is empty, foreign or stale.");
        });
    return trial ? d->flow->qbmm_report(trial->d->flow) : d->flow->qbmm_report();
}

const Solver::State& ReactingMixtureCoupler::Trial::state() const
{
    require(bool(d), "Empty reacting mixture trial.");
    return d->flow.state();
}
const ReactingMixtureCoupler::Diagnostics& ReactingMixtureCoupler::Trial::diagnostics() const
{
    require(bool(d), "Empty reacting mixture trial.");
    return d->diagnostics;
}
const std::vector<SpeciesSourceLedger>& ReactingMixtureCoupler::Trial::local_sources() const
{
    require(bool(d), "Empty reacting mixture trial.");
    return d->ledgers;
}

const Solver::QbmmSourceCells& ReactingMixtureCoupler::Trial::local_qbmm_sources() const
{
    require(bool(d), "Empty reacting mixture trial.");
    return d->flow.qbmm_source_cells();
}
const std::vector<MixturePopulationEventReceipt>& ReactingMixtureCoupler::Trial::local_population_events() const
{
    require(bool(d), "Empty reacting mixture trial.");
    return d->population_events;
}

const std::shared_ptr<const eqmom_native_detail::SourceBatch>&
ReactingMixtureCoupler::Trial::eqmom_source_receipt() const
{
    require(bool(d), "Empty reacting mixture trial.");
    return d->flow.eqmom_source_receipt();
}

const std::shared_ptr<const PressureConditionedThermalBatch>& ReactingMixtureCoupler::Trial::interphase_receipt() const
{
    require(bool(d), "Empty reacting mixture trial.");
    return d->flow.conditioned_thermal_receipt();
}
std::span<const PressureConditionedThermalEvaluation> ReactingMixtureCoupler::Trial::final_thermal_evaluations() const
{
    require(bool(d), "Empty reacting mixture trial.");
    return d->flow.final_thermal_evaluations();
}

const Solver::TransportSnapshot& ReactingMixtureCoupler::Trial::transport_snapshot() const
{
    require(bool(d), "Empty reacting mixture trial.");
    return d->flow.transport_snapshot();
}

std::span<const Solver::PhaseFaceTransport> ReactingMixtureCoupler::Trial::owned_phase_transport() const
{
    require(bool(d), "Empty reacting mixture trial.");
    return d->flow.owned_phase_transport();
}

std::vector<std::byte> ReactingMixtureCoupler::serialize_qbmm_restart() const
{
    if (!d->motion && !d->flow->options().qbmm_model.bulk_gas_conversion &&
        !d->flow->options().qbmm_model.capillarity && !uses_qbmm_explicit_transport(d->flow->options().qbmm_model))
        return d->flow->serialize_qbmm_restart();
    const auto* target = d->options.planar_motion.get();
    const Solver::ControllerRestartDiagnostics diagnostics{d->options.mechanism->reactions().size(), &d->diagnostics};
    return d->flow->serialize_qbmm_restart_impl(
        d->motion.get(), target ? std::string_view(target->identity) : "", target ? target->revision : 0, &diagnostics);
}

void ReactingMixtureCoupler::restore_qbmm_restart(std::span<const std::byte> payload)
{
    const auto& mesh = *d->flow->mesh();
    collective_detail::require_uniform_value(mesh, d->generation, "Reacting mixture restart generation");
    require(d->generation != std::numeric_limits<std::uint64_t>::max(),
        "Reacting mixture controller generation exhausted.");
    Diagnostics restored;
    const auto* target = d->options.planar_motion.get();
    const Solver::ControllerRestartDiagnostics diagnostics{d->options.mechanism->reactions().size(), nullptr, &restored,
        d->source_engine.get(), [](const void* context, const Solver::State& candidate)
        {
            const auto& engine = *static_cast<const SourceEngine*>(context);
            for (const auto& cell : candidate.cells)
                (void) engine.species(cell);
        }};
    d->flow->restore_qbmm_restart_impl(payload, d->motion.get(), target ? std::string_view(target->identity) : "",
        target ? target->revision : 0, &*d->lease, &diagnostics);
    d->diagnostics = std::move(restored);
    ++d->generation;
}

std::vector<std::byte> ReactingMixtureCoupler::serialize_coupled_restart() const
{
    const reacting_coupled_restart_detail::CouplerView view{*d->flow, d->options, d->motion.get(), &*d->lease,
        d->vented_surface ? &*d->vented_surface : nullptr, d->vessel_thermal ? &*d->vessel_thermal : nullptr,
        d->diagnostics, d->generation, d->configuration_signature, {}};
    return reacting_coupled_restart_detail::Access::serialize(view);
}

void ReactingMixtureCoupler::restore_coupled_restart(std::span<const std::byte> payload)
{
    const reacting_coupled_restart_detail::CouplerView view{*d->flow, d->options, d->motion.get(), &*d->lease,
        d->vented_surface ? &*d->vented_surface : nullptr, d->vessel_thermal ? &*d->vessel_thermal : nullptr,
        d->diagnostics, d->generation, d->configuration_signature,
        [engine = d->source_engine.get()](const Solver::State& candidate)
        {
            for (const auto& cell : candidate.cells)
                (void) engine->species(cell);
        }};
    reacting_coupled_restart_detail::Access::restore(view, payload);
}

void ReactingMixtureCoupler::restore_qbmm_checkpoint(
    const Solver& previous, const Solver::Checkpoint& saved, const Solver::QbmmInitialization& initialization)
{
    const auto& mesh = *d->flow->mesh();
    collective_detail::require_uniform_value(mesh, d->generation, "Reacting mixture migration generation");
    Diagnostics restored;
    collective_detail::collective_local_validation(mesh, "Reacting mixture checkpoint migration",
        [&]
        {
            require(!d->motion && d->generation != std::numeric_limits<std::uint64_t>::max(),
                "Reacting mixture checkpoint migration requires fixed geometry and a live generation.");
            restored.flow = saved.diagnostics;
        });
    d->flow->restore_qbmm_checkpoint(previous, saved, initialization, &*d->lease);
    const auto& migrated = d->flow->diagnostics();
    restored.flow.family_transport = migrated.family_transport;
    restored.flow.body_acceleration_m_per_s2 = migrated.body_acceleration_m_per_s2;
    restored.flow.impulse_parts = migrated.impulse_parts;
    d->diagnostics = std::move(restored);
    ++d->generation;
}
} // namespace SimpleFluid::Reacting
