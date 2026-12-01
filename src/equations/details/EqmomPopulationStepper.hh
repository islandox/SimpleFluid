#pragma once

#include "equations/EqmomPopulationEvents.hh"

namespace SimpleFluid::Reacting::eqmom_source_detail
{
using StageEvents = std::function<EqmomEventBatch(const CellSpeciesState&, double start_time_s, double duration_s)>;

/** Build state-dependent laws from each full or half-step predecessor. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomPopulationAdvance advance_substepped(
    const EqmomPopulationSchema& schema, const CellSpeciesState& species, const EqmomPopulationState& population,
    const EqmomEventBatch& interval, const EqmomSubstepControls& controls, const StageEvents& stage_events);
} // namespace SimpleFluid::Reacting::eqmom_source_detail
