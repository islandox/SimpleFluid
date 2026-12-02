#pragma once

#include "equations/EqmomPopulationEvents.hh"

#include <cstdint>
#include <functional>
#include <vector>

namespace SimpleFluid::Reacting::eqmom_source_detail
{
using StageEvents = std::function<EqmomEventBatch(const CellSpeciesState&, double start_time_s, double duration_s)>;

struct SubstepSchedule
{
    // Chronological accuracy-test intervals in the dyadic tree rooted at 1.
    // An empty list represents the unsplit root. Each leaf produces two replay records.
    std::vector<std::uint32_t> leaves;

    bool operator==(const SubstepSchedule&) const = default;
};

/**
 * Build state-dependent laws from each full or half-step predecessor. A nonempty schedule supplies the minimum
 * partition of the same input interval. Replace it with the accepted partition only on success.
 */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomPopulationAdvance advance_substepped(
    const EqmomPopulationSchema& schema, const CellSpeciesState& species, const EqmomPopulationState& population,
    const EqmomEventBatch& interval, const EqmomSubstepControls& controls, const StageEvents& stage_events,
    SubstepSchedule* schedule = nullptr);
} // namespace SimpleFluid::Reacting::eqmom_source_detail
