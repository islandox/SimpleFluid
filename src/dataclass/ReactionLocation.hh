/** @file ReactionLocation.hh
 * @brief Geometry identity and position of a local source donor.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace SimpleFluid::Reacting
{
/** Immutable position of one local source-donor frame.
 * Canonical geometry identity is distinct from algebraic map GIDs and owned rows.
 * The centroid/epoch belong to the actual donor stage (trial-new geometry on ALE).
 * An owned row is supplied only by a mesh executor; it is an ephemeral callback index,
 * not a persistent identity or permission to retain a view across mesh/owner changes.
 */
struct ReactionLocation
{
    std::uint64_t geometryCellId = 0;
    std::uint64_t geometryEpoch = 0;
    std::array<double, 3> centroid{}; ///< m, in the actual source frame.
    std::optional<std::size_t> ownedCell;
    bool operator==(const ReactionLocation&) const = default;
};
} // namespace SimpleFluid::Reacting
