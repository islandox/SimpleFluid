/** @file EqmomPanelTrace.hh
 * @brief Ordered rank-local aggregation of optional EQMOM source statistics.
 */
#pragma once

#include "MoM/quadratures/EqmomSourceMeasure.hh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string_view>

namespace SimpleFluid::Reacting::eqmom_source_detail
{
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL inline bool panel_trace_enabled() noexcept
{
    const char* flag = std::getenv("SIMPLEFLUID_EQMOM_PANEL_TRACE");
    return flag && std::string_view(flag) == "1";
}

// The owner folds disjoint per-job counters only after worker completion.
// A serial batch writes directly to one cumulative counter.
SIMPLEFLUID_EQUATIONS_LOCAL inline void trace_panels(
    int rank, double time, double dt, bool detached, std::span<const PanelStatistics> records) noexcept
{
    PanelStatistics total;
    for (const auto& job : records)
    {
        const auto add = [](auto& dst, const auto& src)
        {
            for (std::size_t i = 0; i < dst.size(); ++i)
                dst[i] += src[i];
        };
        add(total.terminal, job.terminal);
        const auto cache = [](auto& a, const auto& b)
        {
            a.lookups += b.lookups;
            a.hits += b.hits;
            a.cold += b.cold;
            a.shift += b.shift;
            a.decisions += b.decisions;
        };
        cache(total.retention_cache, job.retention_cache);
        cache(total.routed_cache, job.routed_cache);
        add(total.methods, job.methods);
        add(total.orders, job.orders);
        add(total.routed_legacy, job.routed_legacy);
        total.nonempty_rules += job.nonempty_rules;
        total.retained_nodes += job.retained_nodes;
        total.retention_rules += job.retention_rules;
        total.retention_nodes += job.retention_nodes;
        total.routed_rules += job.routed_rules;
        total.routed_nodes += job.routed_nodes;
        total.density_evaluations += job.density_evaluations;
        total.fallbacks += job.fallbacks;
        total.cache_hits += job.cache_hits;
        total.reused_nodes += job.reused_nodes;
        total.rule_evictions += job.rule_evictions;
        total.stable_hits += job.stable_hits;
        total.stable_evictions += job.stable_evictions;
        total.peak_entries = std::max(total.peak_entries, job.peak_entries);
        total.peak_nodes = std::max(total.peak_nodes, job.peak_nodes);
        total.cdf_hits += job.cdf_hits;
        total.cdf_misses += job.cdf_misses;
        total.kg_failures += job.kg_failures;
        total.wheeler_attempts += job.wheeler_attempts;
        total.wheeler_certified += job.wheeler_certified;
        total.wheeler_fallbacks += job.wheeler_fallbacks;
        total.wheeler_unwinds += job.wheeler_unwinds;
        total.retention_total += job.retention_total;
        total.retention_eligible += job.retention_eligible;
        total.retention_adapted_used += job.retention_adapted_used;
        total.retention_adapted_fallback += job.retention_adapted_fallback;
        total.retention_shadow_decision_flips += job.retention_shadow_decision_flips;
        total.retention_legacy_nodes += job.retention_legacy_nodes;
        total.retention_adapted_nodes += job.retention_adapted_nodes;
    }
    const auto& t = total.terminal;
    const auto& a = total.retention_cache;
    const auto& b = total.routed_cache;
    const auto& m = total.methods;
    const auto& o = total.orders;
    const auto& l = total.routed_legacy;
    std::fprintf(stderr,
        "EQMOM_PANEL rank=%d time=%.17g dt=%.17g detached=%d rules=%zu nodes=%zu retention_rules=%zu "
        "retention_nodes=%zu "
        "routed_rules=%zu routed_nodes=%zu density=%zu fallbacks=%zu cache_hits=%zu reused_nodes=%zu evictions=%zu "
        "stable_hits=%zu stable_evictions=%zu peak_entries=%zu peak_nodes=%zu cdf_hits=%zu cdf_misses=%zu "
        "orders_4_5_6_8_16=%zu,%zu,%zu,%zu,%zu methods=%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu "
        "routed_legacy=%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu kg_failures=%zu "
        "selector=%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu raw=%zu,%zu,%zu,%zu,%zu matching=%zu,%zu,%zu,%zu subnormal=%zu "
        "exception=%zu retention_cache=%zu,%zu,%zu,%zu,%zu routed_cache=%zu,%zu,%zu,%zu,%zu retention_total=%zu "
        "retention_eligible=%zu retention_adapted_used=%zu retention_adapted_fallback=%zu "
        "retention_shadow_decision_flips=%zu retention_legacy_nodes=%zu retention_adapted_nodes=%zu "
        "orders_10_12=%zu,%zu beta_laguerre=%zu raw_10_12=%zu,%zu peak_wheeler=%zu,%zu,%zu,%zu order15=%zu\n",
        rank, time, dt, int(detached), total.nonempty_rules, total.retained_nodes, total.retention_rules,
        total.retention_nodes, total.routed_rules, total.routed_nodes, total.density_evaluations, total.fallbacks,
        total.cache_hits, total.reused_nodes, total.rule_evictions, total.stable_hits, total.stable_evictions,
        total.peak_entries, total.peak_nodes, total.cdf_hits, total.cdf_misses, o[4], o[5], o[6], o[8], o[16], m[0],
        m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], l[0], l[1], l[2], l[3], l[4], l[5], l[6], l[7], l[8],
        l[9], total.kg_failures, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10], t[11], t[12], t[15],
        t[16], t[17], t[18], t[19], t[20], a.lookups, a.hits, a.cold, a.shift, a.decisions, b.lookups, b.hits, b.cold,
        b.shift, b.decisions, total.retention_total, total.retention_eligible, total.retention_adapted_used,
        total.retention_adapted_fallback, total.retention_shadow_decision_flips, total.retention_legacy_nodes,
        total.retention_adapted_nodes, o[10], o[12], m[10], t[13], t[14], total.wheeler_attempts,
        total.wheeler_certified, total.wheeler_fallbacks, total.wheeler_unwinds, o[15]);
}
} // namespace SimpleFluid::Reacting::eqmom_source_detail
