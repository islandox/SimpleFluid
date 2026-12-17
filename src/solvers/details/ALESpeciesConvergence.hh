/** @file ALESpeciesConvergence.hh
 * @brief Private signed-net and bounded EQMOM comparisons for planar ALE.
 */
#pragma once

#include "equations/SpeciesInventoryHistory.hh"
#include "utils/export_helper.hh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>

namespace SimpleFluid::detail::ale_species
{
struct ConvergenceEntry
{
    double value = 0;
    double cancellation_allowance = 0;

    ConvergenceEntry(double raw_value = 0, double allowance = 0) : value(raw_value), cancellation_allowance(allowance)
    {
    }
};

/** Only the six source operands contribute. Physical escape is a separate event.
 * A binary64 rounded nonnegative operand has relative representation uncertainty
 * at most u/(1-u), u=epsilon/2. One epsilon per reported operand conservatively
 * encloses that uncertainty; compensated binary64 sums retain its scale.
 * Both signs must be present: an uncancelled tiny source gets no allowance.
 * This is an arithmetic comparison allowance, never an inventory/source edit.
 */
inline double source_cancellation_allowance(const Reacting::SpeciesCompartmentEvents& event)
{
    CompensatedSum<double> allowance;
    bool positive = false, negative = false;
    const auto add = [&](double value, bool& present)
    {
        if (!std::isfinite(value) || value < 0)
            throw std::runtime_error("ALE source convergence operands must be finite and nonnegative.");
        present = present || value > 0;
        // Scale each operand before summing to keep a finite gross bound.
        allowance += std::numeric_limits<double>::epsilon() * value;
    };
    for (const auto value : {event.chemical_production, event.external_supply, event.interphase_inflow})
        add(value, positive);
    for (const auto value : {event.chemical_consumption, event.external_withdrawal, event.interphase_outflow})
        add(value, negative);
    return positive && negative ? allowance.value() : 0;
}

/** A solution subset has exactly the same source net as its sole allowed
 * Liquid/Dissolved compartment. Only this structural identity permits inheriting
 * the matching species/phase operand bound. With both phases allowed, internal
 * subset transfers must not inflate uncertainty for unrelated tiny source nets.
 * Gas subsets and missing exact provenance retain zero allowance.
 */
inline double solution_subset_cancellation_allowance(const Reacting::SpeciesCatalog& catalog,
    Reacting::SpeciesId species, std::span<const Reacting::SpeciesCompartmentEvents> events)
{
    using Phase = Reacting::SpeciesPhase;
    const bool liquid = catalog.allows(species, Phase::Liquid);
    const bool dissolved = catalog.allows(species, Phase::Dissolved);
    if (liquid == dissolved)
        return 0;
    const auto phase = liquid ? Phase::Liquid : Phase::Dissolved;
    const Reacting::SpeciesCompartmentEvents* match = nullptr;
    for (const auto& event : events)
        if (event.species == species && event.phase == phase && event.population.empty())
        {
            if (match)
                throw std::logic_error("ALE solution-subset source provenance has duplicate compartments.");
            match = &event;
        }
    return match ? source_cancellation_allowance(*match) : 0;
}

inline double relative_change(const ConvergenceEntry& before, const ConvergenceEntry& after)
{
    if (!std::isfinite(before.value) || !std::isfinite(after.value) ||
        !std::isfinite(before.cancellation_allowance) || !std::isfinite(after.cancellation_allowance) ||
        before.cancellation_allowance < 0 || after.cancellation_allowance < 0)
        throw std::runtime_error("ALE species/event convergence state or allowance is invalid.");
    if (before.cancellation_allowance == 0 && after.cancellation_allowance == 0)
    {
        // Preserve the existing binary64 gate exactly for every stock, count,
        // gross event and uncancelled net; only bounded cancellation uses scaled arithmetic.
        const auto scale = std::max(std::abs(before.value), std::abs(after.value));
        return scale == 0 ? 0 : std::abs(after.value - before.value) / scale;
    }
    const double scale = std::max(std::abs(before.value), std::abs(after.value));
    if (scale == 0 || .5 * before.cancellation_allowance > scale || .5 * after.cancellation_allowance > scale)
        return 0;
    const int shift = -std::ilogb(scale);
    const double sign = after.value < before.value ? -1. : 1.;
    CompensatedSum<double> excess;
    excess += std::scalbn(sign * after.value, shift);
    excess += std::scalbn(-sign * before.value, shift);
    excess += -std::scalbn(before.cancellation_allowance, shift);
    excess += -std::scalbn(after.cancellation_allowance, shift);
    return std::max(0., excess.value()) / std::scalbn(scale, shift);
}

struct SIMPLEFLUID_SOLVERS_LOCAL SegmentScale
{
    std::size_t offset{}, width{};
    bool beta{};
    double upper_kg{}, count_scale{};

    bool operator==(const SegmentScale&) const = default;
};

SIMPLEFLUID_SOLVERS_LOCAL inline double segment_residual(double x, double y, double count_scale, bool certified)
{
    const double raw = relative_change({x}, {y});
    if (!certified)
        return raw;
    return std::abs(y - x) / std::max({std::abs(x), std::abs(y), count_scale});
}
} // namespace SimpleFluid::detail::ale_species
