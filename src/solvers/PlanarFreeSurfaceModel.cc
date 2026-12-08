/**
 * @file PlanarFreeSurfaceModel.cc
 * @brief Transactional planar free-surface model and pressure iteration.
 */
#include "solvers/PlanarFreeSurfaceModel.hh"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace SimpleFluid
{
namespace
{

using detail::planar_free_surface::add_compensated_moles;
using detail::planar_free_surface::add_moles;
using detail::planar_free_surface::sum_moles;
using detail::planar_free_surface::validate_coupling_options;

[[nodiscard]] bool finite_positive(real_t value) noexcept
{
    return std::isfinite(value) && value > 0.0;
}

[[nodiscard]] std::size_t invalidated_generation(std::size_t current, std::size_t saved, std::string_view owner)
{
    const auto newest = std::max(current, saved);
    if (newest == std::numeric_limits<std::size_t>::max())
    {
        throw std::overflow_error(std::string(owner) + " preview generation exhausted.");
    }
    return newest + 1;
}

} // namespace

PlanarFreeSurfaceModel::PlanarFreeSurfaceModel(std::shared_ptr<const VesselVolumeMap> volume_map,
    std::unique_ptr<HeadspaceModel> headspace, FreeSurfaceCouplingOptions coupling,
    real_t validity_warning_relative_level_change, real_t configured_level_underflow, real_t configured_level_overflow)
    : d_volume_map(std::move(volume_map)), d_headspace(std::move(headspace)), d_coupling(coupling),
      d_validity_warning_relative_level_change(validity_warning_relative_level_change),
      d_configured_level_underflow(configured_level_underflow), d_configured_level_overflow(configured_level_overflow)
{
    if (!d_volume_map || !d_headspace)
    {
        throw std::invalid_argument("PlanarFreeSurfaceModel requires a volume map and headspace model.");
    }
    validate_coupling_options(d_coupling);
    if (!std::isfinite(d_validity_warning_relative_level_change) || d_validity_warning_relative_level_change < 0.0)
    {
        throw std::invalid_argument("Free-surface validity warning threshold must be finite and non-negative.");
    }
    if (!std::isfinite(d_configured_level_underflow) || d_configured_level_underflow < 0.0 ||
        !std::isfinite(d_configured_level_overflow) || d_configured_level_overflow < 0.0)
    {
        throw std::invalid_argument("Configured initial level range diagnostics must be finite and non-negative [m].");
    }
}

void PlanarFreeSurfaceModel::install_collective_guards(local_failure_fence_type fence, replicated_check_type replicated)
{
    if (d_initialized || d_local_failure_fence || d_replicated_check || !fence || !replicated)
        throw std::logic_error("Install both surface collective guards once, before initialization.");
    d_local_failure_fence = std::move(fence);
    d_replicated_check = std::move(replicated);
}
void PlanarFreeSurfaceModel::local_stage(std::string_view label, const std::function<void()>& operation) const
{
    if (d_local_failure_fence)
        d_local_failure_fence(label, operation);
    else
        operation();
}
void PlanarFreeSurfaceModel::replicated_update(const FreeSurfaceUpdate& update) const
{
    if (!d_replicated_check)
        return;
    std::string encoded;
    local_stage("Headspace replicated input encoding",
        [&]
        {
            std::ostringstream out;
            out.imbue(std::locale::classic());
            out << std::hexfloat << int(d_headspace->mode()) << ':' << update.time << ':' << update.time_step << ':'
                << update.minimum_valid_absolute_pressure << ':' << update.liquid_volume_deficit << ':'
                << update.headspace_temperature;
            const auto& accepted = d_headspace->state();
            const auto& controls = d_headspace->options();
            if (!finite_positive(accepted.pressure) || !finite_positive(accepted.temperature) ||
                !std::isfinite(accepted.volume) || accepted.volume < 0 || !std::isfinite(accepted.total_moles) ||
                accepted.total_moles < 0)
                throw std::invalid_argument("Accepted headspace state is invalid before closure.");
            out << ':' << accepted.pressure << ':' << accepted.volume << ':' << accepted.temperature << ':'
                << accepted.total_moles << ':' << int(controls.mode) << ':' << controls.ambient_pressure << ':'
                << controls.total_internal_volume;
            const auto append = [&](const GasMolesBySpecies& values)
            {
                out << ':' << values.size();
                for (const auto& [name, value] : values)
                    out << ':' << name.size() << ':' << name << ':' << value;
            };
            append(d_headspace->headspaceMoles());
            append(d_headspace->ventedMoles());
            append(update.gas.initial_moles);
            append(update.gas.generated_moles);
            append(update.gas.consumed_moles);
            out << ':' << bool(update.gas.net_source_moles);
            if (update.gas.net_source_moles)
                append(*update.gas.net_source_moles);
            append(update.gas.dissolved_moles);
            append(update.gas.submerged_moles);
            append(update.gas.escaped_moles_this_step);
            append(update.gas.other_sink_moles);
            out << ':' << update.gas.submerged_population_moles.size();
            for (const auto& [population, values] : update.gas.submerged_population_moles)
            {
                out << ':' << population.size() << ':' << population;
                append(values);
            }
            if (d_headspace->mode() != d_headspace->options().mode)
                throw std::invalid_argument("Headspace mode changed after immutable configuration.");
            encoded = out.str();
        });
    d_replicated_check("Headspace replicated input", encoded);
}
void PlanarFreeSurfaceModel::replicated_headspace(const HeadspaceState& state) const
{
    std::string encoded;
    local_stage("Headspace returned state",
        [&]
        {
            if (!finite_positive(state.pressure) || !finite_positive(state.temperature) ||
                !std::isfinite(state.volume) || state.volume < 0 || !std::isfinite(state.total_moles) ||
                state.total_moles < 0 || (d_headspace->mode() == HeadspaceMode::Closed && state.volume <= 0))
                throw std::invalid_argument("Headspace returned an invalid physical state.");
            if (d_replicated_check)
            {
                std::ostringstream out;
                out.imbue(std::locale::classic());
                out << std::hexfloat << state.pressure << ':' << state.volume << ':' << state.temperature << ':'
                    << state.total_moles << ':' << int(d_headspace->mode()) << ':' << int(d_headspace->options().mode)
                    << ':' << d_headspace->options().ambient_pressure << ':'
                    << d_headspace->options().total_internal_volume;
                if (d_headspace->mode() != d_headspace->options().mode)
                    throw std::invalid_argument("Headspace mode changed during a local trial.");
                const auto append = [&](const GasMolesBySpecies& values)
                {
                    static_cast<void>(sum_moles(values));
                    out << ':' << values.size();
                    for (const auto& [name, amount] : values)
                        out << ':' << name.size() << ':' << name << ':' << amount;
                };
                append(d_headspace->headspaceMoles());
                append(d_headspace->ventedMoles());
                encoded = out.str();
            }
        });
    if (d_replicated_check)
        d_replicated_check("Headspace returned replicated state", encoded);
}
real_t PlanarFreeSurfaceModel::checked_callback_volume(
    const std::function<real_t(real_t)>& callback, real_t pressure, const char* label, bool allow_negative) const
{
    // The internal collective callback fences its EOS work before returning.
    // Never enclose its mesh communication in a local-only error fence.
    const auto raw = callback(pressure);
    real_t value{};
    std::string encoded;
    local_stage(label,
        [&]
        {
            if (!std::isfinite(raw) || (!allow_negative && raw < 0.0))
            {
                throw std::invalid_argument(
                    std::string(label) + " callback must return a finite non-negative volume [m^3].");
            }
            value = raw;
            if (d_replicated_check)
            {
                std::ostringstream out;
                out.imbue(std::locale::classic());
                out << std::hexfloat << pressure << ':' << value;
                encoded = out.str();
            }
        });
    if (d_replicated_check)
        d_replicated_check(label, encoded);
    return value;
}

void PlanarFreeSurfaceModel::validateUpdate(const FreeSurfaceUpdate& update, bool initializing) const
{
    detail::planar_free_surface::validate_update(update, initializing, d_initial_gas_moles);
}

void PlanarFreeSurfaceModel::initialize(const FreeSurfaceUpdate& update)
{
    if (d_initialized)
    {
        throw std::logic_error("PlanarFreeSurfaceModel is already initialized.");
    }
    local_stage("Surface initial input validation", [&] { validateUpdate(update, true); });
    replicated_update(update);
    const auto next_generation =
        invalidated_generation(d_update_generation, d_update_generation, "PlanarFreeSurfaceModel");
    std::unique_ptr<HeadspaceModel> rollback_headspace;
    local_stage("Initial headspace rollback clone", [&] { rollback_headspace = d_headspace->clone(); });
    try
    {
        const auto initial_pressure = d_headspace->state().pressure;
        const auto raw_liquid = checked_callback_volume(update.liquid_volume_at_pressure, initial_pressure,
            "Liquid volume", d_volume_map->rangePolicy() == FreeSurfaceRangePolicy::ClampAndReport);
        const auto liquid_range = d_volume_map->evaluateLevelForVolume(raw_liquid);
        const auto liquid = raw_liquid < 0.0 ? liquid_range.accepted : raw_liquid;
        const auto bubble = checked_callback_volume(
            update.bubble_volume_at_pressure, initial_pressure, "Submerged bubble volume", false);
        local_stage(
            "Headspace initialize", [&] { d_headspace->initialize(liquid + bubble, update.headspace_temperature); });
        replicated_headspace(d_headspace->state());

        const auto closure = solveClosure(update);
        local_stage("Headspace initial commit", [&] { d_headspace->commit(closure.headspace, {}); });
        replicated_headspace(d_headspace->state());

        if (!update.gas.initial_moles.empty())
        {
            d_initial_gas_moles = update.gas.initial_moles;
        }
        else
        {
            d_initial_gas_moles = update.gas.dissolved_moles;
            add_moles(d_initial_gas_moles, update.gas.submerged_moles);
            add_moles(d_initial_gas_moles, d_headspace->headspaceMoles());
            add_moles(d_initial_gas_moles, d_headspace->ventedMoles());
        }
        local_stage("Surface initial diagnostics", [&] { d_diagnostics = makeDiagnostics(closure, update, true); });
        d_initial_pool_level = d_diagnostics.pool_level;
        d_diagnostics.old_pool_level = d_diagnostics.pool_level;
        d_diagnostics.old_clear_level = d_diagnostics.clear_level;
        d_initialized = true;
        d_update_generation = next_generation;
    }
    catch (...)
    {
        d_headspace = std::move(rollback_headspace);
        d_initial_gas_moles.clear();
        d_committed_escaped_moles.clear();
        d_committed_escape_sums.clear();
        d_diagnostics = {};
        d_initial_pool_level = 0.0;
        d_initialized = false;
        throw;
    }
}

PlanarFreeSurfaceModel::UpdatePreview PlanarFreeSurfaceModel::previewUpdate(const FreeSurfaceUpdate& update) const
{
    if (!d_initialized)
    {
        throw std::logic_error("PlanarFreeSurfaceModel must be initialized before previewUpdate.");
    }
    local_stage("Surface input validation", [&] { validateUpdate(update, false); });
    replicated_update(update);
    const auto closure = solveClosure(update);
    FreeSurfaceDiagnostics diagnostics;
    local_stage("Surface preview diagnostics", [&] { diagnostics = makeDiagnostics(closure, update, false); });
    return UpdatePreview(
        this, d_update_generation, closure.headspace, update.gas.escaped_moles_this_step, std::move(diagnostics));
}

void PlanarFreeSurfaceModel::commitUpdate(const UpdatePreview& preview)
{
    std::size_t next_generation{};
    GasMolesBySpecies committed_escape;
    GasMoleSums committed_sums;
    FreeSurfaceDiagnostics diagnostics;
    std::unique_ptr<HeadspaceModel> prior;
    local_stage("Surface commit preflight",
        [&]
        {
            if (preview.d_owner != this || preview.d_generation != d_update_generation)
                throw std::logic_error("PlanarFreeSurfaceModel update preview is stale or belongs to another model.");
            next_generation =
                invalidated_generation(d_update_generation, d_update_generation, "PlanarFreeSurfaceModel");
            prior = d_headspace->clone();
            committed_escape = d_committed_escaped_moles;
            committed_sums = d_committed_escape_sums;
            add_compensated_moles(committed_escape, committed_sums, preview.d_escaped_moles);
            diagnostics = preview.d_diagnostics;
        });
    try
    {
        local_stage("Headspace commit", [&] { d_headspace->commit(preview.d_headspace, preview.d_escaped_moles); });
        replicated_headspace(d_headspace->state());
    }
    catch (...)
    {
        d_headspace = std::move(prior);
        throw;
    }
    d_committed_escaped_moles = std::move(committed_escape);
    d_committed_escape_sums = std::move(committed_sums);
    d_diagnostics = std::move(diagnostics);
    d_update_generation = next_generation;
}

void PlanarFreeSurfaceModel::update(const FreeSurfaceUpdate& update)
{
    const auto preview = previewUpdate(update);
    commitUpdate(preview);
}

PlanarFreeSurfaceModel::StateSnapshot PlanarFreeSurfaceModel::snapshot() const
{
    StateSnapshot result;
    local_stage("Surface snapshot preparation",
        [&]
        {
            result.d_owner = this;
            result.d_headspace = d_headspace->clone();
            result.d_initialized = d_initialized;
            result.d_initial_pool_level = d_initial_pool_level;
            result.d_initial_gas_moles = d_initial_gas_moles;
            result.d_committed_escaped_moles = d_committed_escaped_moles;
            result.d_committed_escape_sums = d_committed_escape_sums;
            result.d_diagnostics = d_diagnostics;
            result.d_update_generation = d_update_generation;
        });
    return result;
}

void PlanarFreeSurfaceModel::restore(const StateSnapshot& snapshot)
{
    publish_state(prepare_restore(snapshot));
}

PlanarFreeSurfaceModel::StateSnapshot PlanarFreeSurfaceModel::prepare_vented_update(const UpdatePreview& preview) const
{
    if (d_headspace->mode() != HeadspaceMode::Vented || d_local_failure_fence || preview.d_owner != this ||
        preview.d_generation != d_update_generation)
        throw std::logic_error("Vented surface transaction requires a current MPI-free preview.");
    auto candidate = snapshot();
    candidate.d_update_generation =
        invalidated_generation(d_update_generation, d_update_generation, "PlanarFreeSurfaceModel");
    candidate.d_headspace->commit(preview.d_headspace, preview.d_escaped_moles);
    add_compensated_moles(
        candidate.d_committed_escaped_moles, candidate.d_committed_escape_sums, preview.d_escaped_moles);
    candidate.d_diagnostics = preview.d_diagnostics;
    candidate.d_diagnostics.vented_gas_moles = candidate.d_headspace->ventedMoles();
    return candidate;
}

PlanarFreeSurfaceModel::StateSnapshot PlanarFreeSurfaceModel::prepare_restore(const StateSnapshot& snapshot) const
{
    StateSnapshot candidate;
    local_stage("Surface restore preparation",
        [&]
        {
            if (snapshot.d_owner != this || !snapshot.d_headspace)
                throw std::invalid_argument("PlanarFreeSurfaceModel snapshot is foreign or incomplete.");
            candidate.d_owner = this;
            candidate.d_headspace = snapshot.d_headspace->clone();
            candidate.d_initialized = snapshot.d_initialized;
            candidate.d_initial_pool_level = snapshot.d_initial_pool_level;
            candidate.d_initial_gas_moles = snapshot.d_initial_gas_moles;
            candidate.d_committed_escaped_moles = snapshot.d_committed_escaped_moles;
            candidate.d_committed_escape_sums = snapshot.d_committed_escape_sums;
            candidate.d_diagnostics = snapshot.d_diagnostics;
            candidate.d_update_generation =
                invalidated_generation(d_update_generation, snapshot.d_update_generation, "PlanarFreeSurfaceModel");
        });
    return candidate;
}

void PlanarFreeSurfaceModel::publish_state(StateSnapshot&& candidate) noexcept
{
    d_headspace = std::move(candidate.d_headspace);
    d_initialized = candidate.d_initialized;
    d_initial_pool_level = candidate.d_initial_pool_level;
    d_initial_gas_moles = std::move(candidate.d_initial_gas_moles);
    d_committed_escaped_moles = std::move(candidate.d_committed_escaped_moles);
    d_committed_escape_sums = std::move(candidate.d_committed_escape_sums);
    d_diagnostics = std::move(candidate.d_diagnostics);
    d_update_generation = candidate.d_update_generation;
}

PlanarFreeSurfaceModel::ClosureResult PlanarFreeSurfaceModel::solveClosure(const FreeSurfaceUpdate& update) const
{
    return d_headspace->mode() == HeadspaceMode::Vented ? evaluateTrial(update, std::nullopt) : solveClosed(update);
}

PlanarFreeSurfaceModel::ClosureResult PlanarFreeSurfaceModel::evaluateTrial(
    const FreeSurfaceUpdate& update, std::optional<real_t> closed_pressure) const
{
    const auto evaluate_volume = [this](const FreeSurfaceUpdate::VolumeAtPressure& callback, real_t pressure,
                                     const char* label, bool allow_negative)
    {
        return checked_callback_volume(callback, pressure, label, allow_negative);
    };
    const auto evaluate_headspace = [this, &update](std::string_view label, real_t pool_volume)
    {
        HeadspaceState trial;
        local_stage(label,
            [&]
            {
                trial = d_headspace->trialState(
                    pool_volume, update.headspace_temperature, update.gas.escaped_moles_this_step);
            });
        replicated_headspace(trial);
        return trial;
    };
    using detail::planar_free_surface::evaluate_closed_trial;
    using detail::planar_free_surface::evaluate_vented;
    if (closed_pressure)
    {
        return evaluate_closed_trial(*d_volume_map, *d_headspace, update, *closed_pressure,
            std::cref(evaluate_volume), std::cref(evaluate_headspace));
    }
    return evaluate_vented(
        *d_volume_map, *d_headspace, update, std::cref(evaluate_volume), std::cref(evaluate_headspace));
}

PlanarFreeSurfaceModel::ClosureResult PlanarFreeSurfaceModel::solveClosed(const FreeSurfaceUpdate& update) const
{
    auto lower_pressure = std::max(d_coupling.minimum_absolute_pressure, update.minimum_valid_absolute_pressure);
    auto upper_pressure = d_coupling.maximum_absolute_pressure;
    if (!(lower_pressure < upper_pressure))
    {
        throw std::runtime_error(
            "Closed free-surface closure has no pressure interval shared by its configured bounds and callbacks.");
    }
    auto lower = evaluateTrial(update, lower_pressure);
    auto upper = evaluateTrial(update, upper_pressure);

    auto converged_at = [this](ClosureResult result, real_t pressure)
    {
        const auto scale = std::max(1.0, std::max(std::abs(pressure), std::abs(pressure - result.residual)));
        const auto configured_tolerance = d_coupling.absolute_tolerance + d_coupling.relative_tolerance * scale;
        const auto thermodynamic_tolerance = 0.5 * (1.0e-8 + 1.0e-10 * scale);
        const auto tolerance = std::min(configured_tolerance, thermodynamic_tolerance);
        if (std::isfinite(result.residual) && std::abs(result.residual) <= tolerance)
        {
            return std::optional<ClosureResult>{std::move(result)};
        }
        return std::optional<ClosureResult>{};
    };
    if (auto result = converged_at(lower, lower_pressure))
    {
        return *result;
    }
    if (auto result = converged_at(upper, upper_pressure))
    {
        return *result;
    }

    if (lower.residual > 0.0)
    {
        throw std::runtime_error("Closed free-surface closure root is below the configured minimum absolute pressure.");
    }
    if (!(upper.residual >= 0.0))
    {
        throw std::runtime_error("Closed free-surface closure root is above the configured maximum absolute pressure, "
                                 "or no positive headspace volume exists at that bound.");
    }

    ClosureResult best = std::abs(upper.residual) < std::abs(lower.residual) ? upper : lower;
    for (int iteration = 1; iteration <= d_coupling.maximum_correctors; ++iteration)
    {
        real_t proposed = 0.5 * (lower_pressure + upper_pressure);
        if (std::isfinite(lower.residual) && std::isfinite(upper.residual) && upper.residual != lower.residual)
        {
            const auto secant =
                (lower_pressure * upper.residual - upper_pressure * lower.residual) / (upper.residual - lower.residual);
            const auto margin = 0.1 * (upper_pressure - lower_pressure);
            if (secant > lower_pressure + margin && secant < upper_pressure - margin)
            {
                proposed = secant;
            }
        }
        const auto midpoint = 0.5 * (lower_pressure + upper_pressure);
        const auto pressure = d_coupling.relaxation * proposed + (1.0 - d_coupling.relaxation) * midpoint;
        auto current = evaluateTrial(update, pressure);
        current.iterations = iteration;
        const auto scale = std::max(1.0, std::max(std::abs(pressure), std::abs(pressure - current.residual)));
        const auto configured_tolerance = d_coupling.absolute_tolerance + d_coupling.relative_tolerance * scale;
        const auto thermodynamic_tolerance = 0.5 * (1.0e-8 + 1.0e-10 * scale);
        const auto tolerance = std::min(configured_tolerance, thermodynamic_tolerance);
        if (std::isfinite(current.residual) && std::abs(current.residual) <= tolerance)
        {
            return current;
        }
        if (std::abs(current.residual) < std::abs(best.residual))
        {
            best = current;
        }
        if (current.residual < 0.0)
        {
            lower_pressure = pressure;
            lower = current;
        }
        else
        {
            upper_pressure = pressure;
            upper = current;
        }
    }

    std::ostringstream message;
    message << "Closed free-surface closure failed to converge after " << d_coupling.maximum_correctors
            << " correctors; pressure bracket [" << lower_pressure << ", " << upper_pressure << "] Pa, best residual "
            << best.residual << " Pa.";
    throw std::runtime_error(message.str());
}

FreeSurfaceDiagnostics PlanarFreeSurfaceModel::makeDiagnostics(
    const ClosureResult& closure, const FreeSurfaceUpdate& update, bool initializing) const
{
    return detail::planar_free_surface::make_diagnostics(closure, update, initializing,
        {*d_volume_map, *d_headspace, d_coupling, d_diagnostics, d_initial_gas_moles, d_initial_pool_level,
            d_validity_warning_relative_level_change, d_configured_level_underflow, d_configured_level_overflow});
}

bool PlanarFreeSurfaceModel::initialized() const noexcept
{
    return d_initialized;
}

FreeSurfaceDiagnostics PlanarFreeSurfaceModel::diagnostics() const
{
    if (!d_initialized)
    {
        throw std::logic_error("PlanarFreeSurfaceModel diagnostics require initialization.");
    }
    return d_diagnostics;
}

real_t PlanarFreeSurfaceModel::headspacePressure() const noexcept
{
    return d_headspace->state().pressure;
}

const VesselVolumeMap& PlanarFreeSurfaceModel::volumeMap() const noexcept
{
    return *d_volume_map;
}

const HeadspaceModel& PlanarFreeSurfaceModel::headspace() const noexcept
{
    return *d_headspace;
}

const GasMolesBySpecies& PlanarFreeSurfaceModel::committedEscapedMoles() const noexcept
{
    return d_committed_escaped_moles;
}

std::unique_ptr<PlanarFreeSurfaceModel> make_planar_free_surface_model(const FreeSurfaceOptions& options)
{
    validate_free_surface_options(options);
    if (!options.enabled)
    {
        return nullptr;
    }
    auto volume_map = make_vessel_volume_map(options);
    real_t configured_level_underflow = 0.0;
    real_t configured_level_overflow = 0.0;
    if (options.initial_clear_level)
    {
        const auto range = volume_map->evaluateVolumeBelow(*options.initial_clear_level);
        configured_level_underflow = range.underflow;
        configured_level_overflow = range.overflow;
    }
    return std::make_unique<PlanarFreeSurfaceModel>(std::move(volume_map), make_headspace_model(options),
        options.coupling, options.validity_warning_relative_level_change, configured_level_underflow,
        configured_level_overflow);
}

} // namespace SimpleFluid
