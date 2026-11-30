#pragma once

#include "equations/QbmmPopulationEvents.hh"
#include "utils/CompensatedSum.hh"

#include <ranges>

namespace SimpleFluid::Reacting::qbmm_event_detail
{
struct StageMomentChanges
{
    detail::CompensatedSum<double> count;
    std::array<detail::CompensatedSum<double>, 2> shape;
};

// Two binary64 parts for each incoming high and correction component.
using RawSpeciesRow = std::array<double, 4>;
using RawSpeciesStorage = std::array<long double, 2>;
using RawSpeciesView =
    std::ranges::transform_view<std::span<const RawSpeciesStorage>, RawSpeciesRow (*)(const RawSpeciesStorage&)>;

/** Validated owner-local predecessor in CellSpeciesState order: unnamed compartments, then named populations.
 * The caller validates the input inventory projection before splitting its components.
 * Supplying adaptive_changes retains the signed substep sums with their corrections and permits duration retries.
 */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL QbmmPopulationAdvance advance_with_raw_species(
    const QbmmPopulationSchema& schema, const CellSpeciesState& initial, QbmmCellView pre_cell,
    const QbmmEventBatch& batch, RawSpeciesView raw_species, StageMomentChanges* adaptive_changes);
using RawSpeciesStocks = std::vector<detail::CompensatedSum<double>>;

/** Seed from the owner's raw high/correction rows and return the accepted stocks in the same order.
 * The stock and moment outputs are unchanged on rejection.
 */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL QbmmJointPopulationAdvance advance_joint_with_raw_species(
    const CellSpeciesState& initial, std::span<const QbmmFamilyEventInput> families, const QbmmBulkGasPoolBinding& pool,
    RawSpeciesView raw_species, RawSpeciesStocks& accepted_stocks, std::span<StageMomentChanges> adaptive_changes,
    std::span<QbmmEventMoments> moment_changes);
} // namespace SimpleFluid::Reacting::qbmm_event_detail
