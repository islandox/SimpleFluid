/**
 * @file PlanarFreeSurfaceDiagnostics.cc
 * @brief Candidate volume, chronology, and species balance diagnostics.
 */
#include "equations/PlanarFreeSurfaceClosure.hh"
#include "utils/details/Binary64Arithmetic.hh"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <set>
#include <stdexcept>

namespace SimpleFluid::detail::planar_free_surface
{
namespace
{
[[nodiscard]] real_t species_value(const GasMolesBySpecies& values, const std::string& species)
{
    const auto iterator = values.find(species);
    return iterator == values.end() ? 0.0 : iterator->second;
}

[[nodiscard]] GasMolesBySpecies gas_closure(const GasMolesBySpecies& initial, const FreeSurfaceGasInventory& gas,
    const GasMolesBySpecies& headspace, const GasMolesBySpecies& vented)
{
    std::set<std::string> species;
    auto insert_species = [&species](const GasMolesBySpecies& values)
    {
        for (const auto& [name, value] : values)
        {
            static_cast<void>(value);
            species.insert(name);
        }
    };
    insert_species(initial);
    insert_species(gas.generated_moles);
    insert_species(gas.consumed_moles);
    if (gas.net_source_moles)
        insert_species(*gas.net_source_moles);
    insert_species(gas.dissolved_moles);
    insert_species(gas.submerged_moles);
    insert_species(headspace);
    insert_species(vented);
    insert_species(gas.other_sink_moles);

    GasMolesBySpecies closure;
    for (const auto& name : species)
    {
        const std::array operands{species_value(initial, name),
            gas.net_source_moles ? species_value(*gas.net_source_moles, name)
                                 : species_value(gas.generated_moles, name),
            gas.net_source_moles ? 0. : -species_value(gas.consumed_moles, name),
            -species_value(gas.dissolved_moles, name), -species_value(gas.submerged_moles, name),
            -species_value(headspace, name), -species_value(vented, name), -species_value(gas.other_sink_moles, name)};
        detail::binary64::Sum balance;
        for (const double term : operands)
            balance += term;
        double amount = balance.value();
        if (!std::isfinite(amount))
        {
            // Individual inventories are finite, but a signed prefix can
            // overflow before the matching sink arrives.
            double maximum = 0;
            for (const double term : operands)
                maximum = std::max(maximum, std::abs(term));
            const int exponent = std::ilogb(maximum);
            balance = {};
            for (const double term : operands)
                balance += std::scalbn(term, -exponent);
            amount = std::scalbn(balance.value(), exponent);
        }
        closure[name] = static_cast<real_t>(amount);
        if (!std::isfinite(closure[name]))
            throw std::overflow_error("Gas closure overflow.");
    }
    return closure;
}

void report_volume_closure(FreeSurfaceDiagnostics& diagnostics, const Trial& closure, const FreeSurfaceUpdate& update,
    const DiagnosticsContext& context)
{
    diagnostics.liquid_volume = closure.liquid_volume;
    diagnostics.submerged_bubble_volume = closure.bubble_volume;
    diagnostics.pool_volume = closure.liquid_volume + closure.bubble_volume;

    const auto clear = context.volume_map.evaluateLevelForVolume(diagnostics.liquid_volume);
    const auto pool = context.volume_map.evaluateLevelForVolume(diagnostics.pool_volume);
    diagnostics.clear_level = clear.value;
    diagnostics.pool_level = pool.value;
    diagnostics.dryout_deficit = std::max(closure.dryout_deficit, clear.underflow);
    diagnostics.dryout_deficit = std::max(diagnostics.dryout_deficit, update.liquid_volume_deficit);
    diagnostics.overflow_volume = std::max(clear.overflow, pool.overflow);
    diagnostics.configured_level_underflow = context.configured_level_underflow;
    diagnostics.configured_level_overflow = context.configured_level_overflow;
    if (context.headspace.mode() == HeadspaceMode::Closed && diagnostics.overflow_volume > 0.0)
    {
        throw std::domain_error("Closed free-surface closure cannot accept vessel-map overfill; positive headspace and "
                                "an in-range pool level are required.");
    }
    diagnostics.surface_area = context.volume_map.areaAt(diagnostics.pool_level);
    diagnostics.volume_closure_residual =
        context.volume_map.volumeBelow(diagnostics.pool_level) - diagnostics.pool_volume;
    const auto volume_scale =
        std::max(std::abs(diagnostics.pool_volume), std::abs(context.volume_map.volumeBelow(diagnostics.pool_level)));
    diagnostics.normalized_volume_closure_residual = diagnostics.volume_closure_residual / std::max(1.0, volume_scale);
    if (diagnostics.overflow_volume == 0.0 && diagnostics.dryout_deficit == 0.0)
    {
        const auto volume_tolerance =
            context.coupling.volume_absolute_tolerance + context.coupling.volume_relative_tolerance * volume_scale;
        if (std::abs(diagnostics.volume_closure_residual) > volume_tolerance)
        {
            throw std::runtime_error("Planar free-surface volume closure exceeded its configured tolerance.");
        }
    }
}

void validate_submerged_populations(const FreeSurfaceGasInventory& gas, const FreeSurfaceCouplingOptions& coupling)
{
    if (!gas.submerged_population_moles.empty())
    {
        GasMolesBySpecies population_totals;
        for (const auto& [population, moles] : gas.submerged_population_moles)
        {
            static_cast<void>(population);
            add_moles(population_totals, moles);
        }
        std::set<std::string> population_species;
        for (const auto& [species, value] : population_totals)
        {
            static_cast<void>(value);
            population_species.insert(species);
        }
        for (const auto& [species, value] : gas.submerged_moles)
        {
            static_cast<void>(value);
            population_species.insert(species);
        }
        for (const auto& species : population_species)
        {
            const auto aggregate = species_value(gas.submerged_moles, species);
            const auto populations = species_value(population_totals, species);
            const auto scale = std::max({1.0, std::abs(aggregate), std::abs(populations)});
            const auto tolerance = coupling.gas_absolute_tolerance + coupling.gas_relative_tolerance * scale;
            if (std::abs(aggregate - populations) > tolerance)
            {
                throw std::runtime_error("Free-surface submerged population moles do not sum to the species total.");
            }
        }
    }
}

void normalize_gas_closure(
    FreeSurfaceDiagnostics& diagnostics, const FreeSurfaceGasInventory& gas, const DiagnosticsContext& context)
{
    for (const auto& [species, residual] : diagnostics.gas_closure_by_species)
    {
        const auto inventory_scale =
            species_value(context.initial_gas_moles, species) +
            (gas.net_source_moles
                    ? std::abs(species_value(*gas.net_source_moles, species))
                    : species_value(gas.generated_moles, species) + species_value(gas.consumed_moles, species)) +
            species_value(gas.dissolved_moles, species) + species_value(gas.submerged_moles, species) +
            species_value(diagnostics.headspace_gas_moles, species) +
            species_value(diagnostics.vented_gas_moles, species) + species_value(gas.other_sink_moles, species);
        const auto gas_tolerance =
            context.coupling.gas_absolute_tolerance + context.coupling.gas_relative_tolerance * inventory_scale;
        diagnostics.normalized_gas_closure_by_species[species] = residual / std::max(1.0, inventory_scale);
        if (std::abs(residual) > gas_tolerance)
        {
            throw std::runtime_error(
                "Free-surface gas-inventory closure for species '" + species + "' exceeded its configured tolerance.");
        }
    }
    diagnostics.gas_closure_residual =
        std::accumulate(diagnostics.gas_closure_by_species.begin(), diagnostics.gas_closure_by_species.end(), 0.0,
            [](real_t sum, const auto& entry) { return sum + entry.second; });
    diagnostics.normalized_gas_closure_residual = std::accumulate(diagnostics.normalized_gas_closure_by_species.begin(),
        diagnostics.normalized_gas_closure_by_species.end(), 0.0,
        [](real_t maximum, const auto& entry) { return std::max(maximum, std::abs(entry.second)); });
}

void report_gas_closure(
    FreeSurfaceDiagnostics& diagnostics, const FreeSurfaceGasInventory& gas, const DiagnosticsContext& context)
{
    diagnostics.generated_gas_moles = gas.generated_moles;
    diagnostics.consumed_gas_moles = gas.consumed_moles;
    diagnostics.net_source_gas_moles = gas.net_source_moles;
    diagnostics.dissolved_gas_moles = gas.dissolved_moles;
    diagnostics.submerged_gas_moles = gas.submerged_moles;
    diagnostics.submerged_population_gas_moles = gas.submerged_population_moles;
    diagnostics.escaped_gas_moles_this_step = gas.escaped_moles_this_step;
    diagnostics.other_sink_gas_moles = gas.other_sink_moles;
    diagnostics.headspace_gas_moles = context.headspace.headspaceMoles();
    diagnostics.vented_gas_moles = context.headspace.ventedMoles();
    if (context.headspace.mode() == HeadspaceMode::Closed)
    {
        add_moles(diagnostics.headspace_gas_moles, gas.escaped_moles_this_step);
    }
    else
    {
        add_moles(diagnostics.vented_gas_moles, gas.escaped_moles_this_step);
    }
    diagnostics.gas_closure_by_species =
        gas_closure(context.initial_gas_moles, gas, diagnostics.headspace_gas_moles, diagnostics.vented_gas_moles);
    validate_submerged_populations(gas, context.coupling);
    normalize_gas_closure(diagnostics, gas, context);
}
} // namespace

FreeSurfaceDiagnostics make_diagnostics(
    const Trial& closure, const FreeSurfaceUpdate& update, bool initializing, const DiagnosticsContext& context)
{
    FreeSurfaceDiagnostics diagnostics;
    diagnostics.time = update.time;
    diagnostics.time_step = update.time_step;
    report_volume_closure(diagnostics, closure, update, context);
    diagnostics.headspace = closure.headspace;
    diagnostics.nonlinear_iterations = closure.iterations;
    diagnostics.nonlinear_residual = closure.residual;

    if (initializing)
    {
        diagnostics.old_clear_level = diagnostics.clear_level;
        diagnostics.old_pool_level = diagnostics.pool_level;
    }
    else
    {
        diagnostics.old_clear_level = context.accepted.clear_level;
        diagnostics.old_pool_level = context.accepted.pool_level;
        if (update.time_step > 0.0)
        {
            diagnostics.clear_level_rate = (diagnostics.clear_level - diagnostics.old_clear_level) / update.time_step;
            diagnostics.pool_level_rate = (diagnostics.pool_level - diagnostics.old_pool_level) / update.time_step;
        }
        const auto vessel_height = context.volume_map.topElevation() - context.volume_map.bottomElevation();
        diagnostics.relative_level_change =
            std::abs(diagnostics.pool_level - context.initial_pool_level) / vessel_height;
        diagnostics.validity_warning =
            diagnostics.relative_level_change > context.validity_warning_relative_level_change;
    }

    report_gas_closure(diagnostics, update.gas, context);
    return diagnostics;
}
} // namespace SimpleFluid::detail::planar_free_surface
