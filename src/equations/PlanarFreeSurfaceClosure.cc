/**
 * @file PlanarFreeSurfaceClosure.cc
 * @brief Vented and closed planar free-surface trial evaluation.
 */
#include "equations/PlanarFreeSurfaceClosure.hh"
#include "utils/details/Binary64Arithmetic.hh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace SimpleFluid::detail::planar_free_surface
{
namespace
{
void validate_gas_inventory(const FreeSurfaceGasInventory& gas)
{
    static_cast<void>(sum_moles(gas.initial_moles));
    static_cast<void>(sum_moles(gas.generated_moles));
    static_cast<void>(sum_moles(gas.consumed_moles));
    if (gas.net_source_moles)
    {
        std::set<std::string> names;
        for (const auto& [name, amount] : gas.generated_moles)
            names.insert(name);
        for (const auto& [name, amount] : gas.consumed_moles)
            names.insert(name);
        for (const auto& [name, amount] : *gas.net_source_moles)
            names.insert(name);
        const auto value = [](const auto& values, const auto& name)
        {
            const auto found = values.find(name);
            return found == values.end() ? real_t{} : found->second;
        };
        for (const auto& name : names)
        {
            const double produced = value(gas.generated_moles, name), consumed = value(gas.consumed_moles, name);
            const double net = value(*gas.net_source_moles, name);
            // Only representation consistency of rounded gross reports uses this
            // operand bound; physical closure below uses the authoritative net.
            const auto scale = std::max({produced, consumed, std::abs(net)});
            const auto normalizer = scale > 0 && std::isfinite(scale) ? std::ilogb(scale) : 0;
            const auto scaled = [=](double term) { return std::scalbn(term, -normalizer); };
            detail::binary64::Sum defect;
            defect += scaled(net);
            defect += -scaled(produced);
            defect += scaled(consumed);
            const auto representation = 8 * std::numeric_limits<real_t>::epsilon() *
                                        (scaled(produced) + scaled(consumed) + std::abs(scaled(net)));
            if (name.empty() || !std::isfinite(net) || std::abs(defect.value()) > representation)
                throw std::invalid_argument("Signed gas source disagrees with its rounded gross event reports.");
        }
    }
    static_cast<void>(sum_moles(gas.dissolved_moles));
    static_cast<void>(sum_moles(gas.submerged_moles));
    for (const auto& [population, moles] : gas.submerged_population_moles)
    {
        if (population.empty())
        {
            throw std::invalid_argument("Submerged gas population names must be non-empty.");
        }
        static_cast<void>(sum_moles(moles));
    }
    static_cast<void>(sum_moles(gas.escaped_moles_this_step));
    static_cast<void>(sum_moles(gas.other_sink_moles));
}
} // namespace

void validate_update(const FreeSurfaceUpdate& update, bool initializing, const GasMolesBySpecies& initial_gas_moles)
{
    if (!update.liquid_volume_at_pressure || !update.bubble_volume_at_pressure)
    {
        throw std::invalid_argument("Free-surface liquid- and bubble-volume callbacks are required.");
    }
    validate_gas_inventory(update.gas);
    if (!std::isfinite(update.time) || update.time < 0.0 || !std::isfinite(update.time_step) || update.time_step < 0.0)
    {
        throw std::invalid_argument("Free-surface accepted time and time step must be finite and non-negative [s].");
    }
    if (!std::isfinite(update.minimum_valid_absolute_pressure) || update.minimum_valid_absolute_pressure < 0.0)
    {
        throw std::invalid_argument(
            "Free-surface callback minimum valid absolute pressure must be finite and non-negative [Pa].");
    }
    if (!std::isfinite(update.liquid_volume_deficit) || update.liquid_volume_deficit < 0.0)
    {
        throw std::invalid_argument("Free-surface liquid-volume deficit must be finite and non-negative [m^3].");
    }
    if (initializing && sum_moles(update.gas.escaped_moles_this_step) != 0.0)
    {
        throw std::invalid_argument("Initial free-surface state cannot contain escaped-moles-this-step; initialize "
                                    "current compartments first.");
    }
    if (!initializing && !update.gas.initial_moles.empty() && update.gas.initial_moles != initial_gas_moles)
    {
        throw std::invalid_argument("Free-surface initial gas inventory is immutable after initialization.");
    }
}

Trial evaluate_vented(const VesselVolumeMap& volume_map, const HeadspaceModel& headspace,
    const FreeSurfaceUpdate& update, const VolumeEvaluation& evaluate_volume,
    const HeadspaceEvaluation& evaluate_headspace)
{
    Trial result;
    const auto pressure = headspace.options().ambient_pressure;
    if (pressure < update.minimum_valid_absolute_pressure)
    {
        throw std::runtime_error(
            "Vented free-surface pressure is below the valid domain of a coupled volume callback.");
    }
    result.liquid_volume = evaluate_volume(update.liquid_volume_at_pressure, pressure, "Liquid volume",
        volume_map.rangePolicy() == FreeSurfaceRangePolicy::ClampAndReport);
    const auto liquid_evaluation = volume_map.evaluateLevelForVolume(result.liquid_volume);
    if (result.liquid_volume < 0.0)
    {
        result.liquid_volume = liquid_evaluation.accepted;
        result.dryout_deficit = liquid_evaluation.underflow;
    }
    result.bubble_volume =
        evaluate_volume(update.bubble_volume_at_pressure, pressure, "Submerged bubble volume", false);
    result.headspace = evaluate_headspace("Vented headspace trial", result.liquid_volume + result.bubble_volume);
    result.iterations = 1;
    return result;
}

Trial evaluate_closed_trial(const VesselVolumeMap& volume_map, const HeadspaceModel& headspace,
    const FreeSurfaceUpdate& update, real_t pressure, const VolumeEvaluation& evaluate_volume,
    const HeadspaceEvaluation& evaluate_headspace)
{
    Trial result;
    result.liquid_volume = evaluate_volume(update.liquid_volume_at_pressure, pressure, "Liquid volume",
        volume_map.rangePolicy() == FreeSurfaceRangePolicy::ClampAndReport);
    if (result.liquid_volume < 0.0)
    {
        result.dryout_deficit = -result.liquid_volume;
        result.liquid_volume = 0.0;
    }
    result.bubble_volume =
        evaluate_volume(update.bubble_volume_at_pressure, pressure, "Submerged bubble volume", false);
    const auto pool_volume = result.liquid_volume + result.bubble_volume;
    const auto available = headspace.options().total_internal_volume - pool_volume;
    if (!(available > 0.0))
    {
        result.headspace = {.pressure = pressure,
            .volume = available,
            .temperature = headspace.state().temperature,
            .total_moles = 0.0};
        result.residual = -std::numeric_limits<real_t>::infinity();
        return result;
    }
    const auto equilibrium = evaluate_headspace("Closed headspace trial", pool_volume);
    result.residual = pressure - equilibrium.pressure;
    result.headspace = equilibrium;
    result.headspace.pressure = pressure;
    return result;
}
} // namespace SimpleFluid::detail::planar_free_surface
