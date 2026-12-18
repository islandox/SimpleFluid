/** @file ALEGasLeaderTrace.hh
 * @brief Owner-side diagnostics for the full-schema ALE gas convergence check.
 */
#pragma once

#include "solvers/details/ALESpeciesSnapshot.hh"

#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace SimpleFluid::detail::ale_species
{
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL inline bool gas_leader_trace_enabled() noexcept
{
    const char* flag = std::getenv("SIMPLEFLUID_ALE_GAS_LEADER_TRACE");
    return flag && std::string_view(flag) == "1";
}

// Compare to the existing global max. Exact ties report every winning rank,
// without a trace-dependent collective or an MPI call on a worker.
SIMPLEFLUID_SOLVERS_LOCAL inline void trace_gas_leaders(
    int rank, long long step, std::size_t corrector, double global, const SnapshotLeaders& leaders) noexcept
{
    const auto& winner = leaders.effective;
    const auto index = [](std::size_t i) { return i == SnapshotLocation::absent ? -1LL : static_cast<long long>(i); };
    // An atomically scaled block can lead the raw comparison on another
    // channel. Retain the unmodified relative change of the effective winner too.
    const double winner_raw = winner.location.segment == SnapshotLocation::absent
                                  ? winner.maximum.residual
                                  : relative_change(winner.maximum.before, winner.maximum.after);
    std::fprintf(stderr,
        "ALE_GAS_LEADER rank=%d step=%lld corrector=%zu winner=%d global=%.17g effective=%.17g ordinal=%lld "
        "cell=%lld segment=%lld channel=%lld before=%.17g after=%.17g before_count=%.17g after_count=%.17g "
        "count_scale=%.17g winner_raw=%.17g raw=%.17g raw_ordinal=%lld unscaled=%.17g unscaled_ordinal=%lld\n",
        rank, step, corrector, int(global > 0 && winner.maximum.residual == global), global, winner.maximum.residual,
        index(winner.maximum.index), index(winner.location.cell), index(winner.location.segment),
        index(winner.location.coordinate), winner.maximum.before.value, winner.maximum.after.value,
        winner.location.before_count, winner.location.after_count, winner.location.count_scale, winner_raw,
        leaders.raw.maximum.residual, index(leaders.raw.maximum.index), leaders.unscaled.maximum.residual,
        index(leaders.unscaled.maximum.index));
}
} // namespace SimpleFluid::detail::ale_species
