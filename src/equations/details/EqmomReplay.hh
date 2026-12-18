/** @file EqmomReplay.hh
 * @brief Owner-scoped EQMOM replay control and collective retained-tree diagnostics.
 */
#pragma once

#include "MoM/details/EqmomPopulationStepper.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <map>
#include <span>
#include <vector>

namespace SimpleFluid::Reacting::eqmom_source_detail
{
/** One corrector's disjoint cell records. Only the owner aggregates them, after worker completion. */
class SIMPLEFLUID_EQUATIONS_LOCAL ReplayBatch
{
    struct Cell
    {
        ReplayControl control;
        double temperature = 0., pressure = 0.;
    };

    struct WatchedCell
    {
        ReplayControl control;
        LeafWatch watch;
    };
    std::map<std::size_t, WatchedCell> watched;
    std::vector<Cell> cells;
    std::vector<std::uint8_t>* previous_active = nullptr;
    std::vector<std::uint8_t> active;

public:
    bool provisional, trace;
    bool source_failed = false;
    ReplayBatch(bool provisional, bool trace) : provisional(provisional), trace(trace) {}
    void configure_watch(const std::map<std::size_t, std::vector<std::uint32_t>>& requests) noexcept
    {
        try
        {
            for (const auto& [owned, nodes] : requests)
                watched[owned].watch.nodes = nodes;
        }
        catch (...)
        {
            watched.clear();
        }
    }

    void flush_watch(int step, int corrector, int rank) const noexcept
    {
        for (const auto& [owned, cell] : watched)
            for (const auto& line : cell.watch.records)
                std::fprintf(stderr, "ALE_LEAF_WATCH step=%d corrector=%d rank=%d cell=%zu %s\n", step, corrector, rank,
                    owned, line.c_str());
    }

    void resize(std::size_t size, std::vector<std::uint8_t>* previous = nullptr)
    {
        previous_active = previous;
        if (previous_active)
            active.assign(size, 0);
        if (provisional || trace)
            cells.resize(size);
    }

    // Publish the active mask only on successful advancement. A failed
    // provisional batch must leave the preceding certified pass intact.
    void complete() noexcept
    {
        if (previous_active)
            previous_active->swap(active);
    }

    ReplayControl* prepare(std::size_t owned, double temperature, double pressure, double liquid_volume = 0.)
    {
        if (previous_active)
            active.at(owned) = 1;
        LeafWatch* watch = nullptr;
        if (!watched.empty())
        {
            if (auto it = watched.find(owned); it != watched.end())
            {
                watch = &it->second.watch;
                watch->temperature = temperature;
                watch->pressure = pressure;
                watch->liquid_volume = liquid_volume;
                if (!provisional && !trace)
                {
                    it->second.control.watch = watch;
                    return &it->second.control;
                }
            }
        }
        if (!provisional && !trace)
            return nullptr;
        // An inactive cell can retain an old nonempty tree. Require a
        // fresh certified execution when it becomes active again.
        const bool eligible =
            provisional && previous_active && owned < previous_active->size() && (*previous_active)[owned];
        auto& cell = cells.at(owned);
        cell.control = {.provisional = eligible, .trace = trace, .watch = watch};
        if (trace)
        {
            cell.temperature = temperature;
            cell.pressure = pressure;
        }
        return &cell.control;
    }

    unsigned long long skipped() const noexcept
    {
        unsigned long long total = 0;
        for (const auto& cell : cells)
            total += cell.control.skipped;
        return total;
    }

    // All ranks enter this only for a globally changed EQMOM partition.
    // The nonallocating local census includes empty owners and implicit root leaves.
    void trace_changes(const Teuchos::Comm<int>& comm, long long step, std::size_t corrector,
        std::span<const SubstepSchedule> previous, std::span<const SubstepSchedule> current) const
    {
        if (!trace)
            return;
        constexpr std::size_t depths = 32, limit = 8;
        using Counts = std::array<unsigned long long, 1 + 2 * depths>;
        Counts local{}, global{};
        struct Change
        {
            std::size_t owned, old_count, new_count;
            unsigned old_depth, new_depth;
        };
        std::array<Change, limit> top{};
        std::size_t used = 0;
        const auto summarize = [&](const SubstepSchedule& schedule, std::size_t offset)
        {
            unsigned maximum = 0;
            if (schedule.leaves.empty())
                ++local[offset];
            for (const auto id : schedule.leaves)
            {
                const auto depth = std::bit_width(id | 1u) - 1u;
                maximum = std::max(maximum, depth);
                ++local[offset + depth];
            }
            return maximum;
        };
        for (std::size_t i = 0; i < current.size(); ++i)
        {
            if (previous[i] == current[i])
                continue;
            ++local[0];
            const Change change{i, std::max<std::size_t>(1, previous[i].leaves.size()),
                std::max<std::size_t>(1, current[i].leaves.size()), summarize(previous[i], 1),
                summarize(current[i], 1 + depths)};
            // Rank by added work, then by failure ratio. Keep owned order for ties.
            std::size_t pos = 0;
            for (; pos < used; ++pos)
            {
                const auto& x = top[pos];
                if (change.new_count + x.old_count > x.new_count + change.old_count ||
                    (change.new_count + x.old_count == x.new_count + change.old_count &&
                        cells[i].control.ratio > cells[x.owned].control.ratio))
                    break;
            }
            if (pos == limit)
                continue;
            used = std::min(limit, used + 1);
            for (auto k = used - 1; k > pos; --k)
                top[k] = top[k - 1];
            top[pos] = change;
        }
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, static_cast<int>(global.size()), local.data(), global.data());
        if (comm.getRank() == 0)
        {
            // One write per histogram to avoid mixing fields from concurrent ranks.
            std::array<char, 2048> histogram{};
            std::size_t end = 0;
            long long delta = 0;
            for (std::size_t depth = 0; depth < depths; ++depth)
            {
                auto old = global[1 + depth], next = global[1 + depths + depth];
                if (!old && !next)
                    continue;
                delta += static_cast<long long>(next) - static_cast<long long>(old);
                const int length = std::snprintf(histogram.data() + end, histogram.size() - end, "%s%zu:%llu:%llu",
                    end ? "," : "", depth, old, next);
                if (length <= 0 || static_cast<std::size_t>(length) >= histogram.size() - end)
                    break;
                end += length;
            }
            std::fprintf(stderr,
                "ALE_SCHEDULE_DIFF step=%lld corrector=%zu changed_cells=%llu delta_leaves=%lld depth_old_new=%s\n",
                step, corrector, global[0], delta, histogram.data());
        }
        for (const auto& change : std::span{top}.first(used))
        {
            const auto& cell = cells[change.owned];
            const auto& why = cell.control;
            std::fprintf(stderr,
                "ALE_SCHEDULE_CELL step=%lld corrector=%zu rank=%d cell=%zu old_leaves=%zu new_leaves=%zu old_depth=%u "
                "new_depth=%u leaf=%u segment=%zu slot=%zu reason=%s status=%d err_over_rtol=%.17g T=%.17g P=%.17g "
                "diagnostic=\"%s\"%s\n",
                step, corrector, comm.getRank(), change.owned, change.old_count, change.new_count, change.old_depth,
                change.new_depth, why.leaf, why.segment, why.slot, why.reason, static_cast<int>(why.status), why.ratio,
                cell.temperature, cell.pressure, why.diagnostic.c_str(), why.children.c_str());
        }
    }
};

/** Owner-only bridge across the existing public transport call. Worker jobs receive explicit cell pointers. */
class SIMPLEFLUID_EQUATIONS_LOCAL ReplayScope
{
    static inline thread_local ReplayScope* active = nullptr;
    ReplayScope* previous = active;
    const void* owner;
    ReplayBatch& batch;

public:
    ReplayScope(const void* model, ReplayBatch& state) noexcept : owner(model), batch(state) { active = this; }
    ReplayScope(const ReplayScope&) = delete;
    ReplayScope& operator=(const ReplayScope&) = delete;
    ~ReplayScope() { active = previous; }

    static ReplayBatch* current(const void* model) noexcept
    {
        return active && active->owner == model ? &active->batch : nullptr;
    }
};
} // namespace SimpleFluid::Reacting::eqmom_source_detail
