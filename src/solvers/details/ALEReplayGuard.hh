/** @file ALEReplayGuard.hh
 * @brief Per-step certification state for retained EQMOM partitions.
 */
#pragma once
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string_view>
#include <vector>

namespace SimpleFluid::detail::ale_species
{
struct ReplayGuard
{
    bool enabled = false, trace = false, diff = false;
    bool retained = false, provisional = false;
    // A settled grid survives speculative passes. Only a certified
    // immediate predecessor can serve as an acceptance reference.
    bool grid_settled = false, prev_certified = false, provisional_converged = false;
    int corrector = 0;
    unsigned long long skipped = 0;
    unsigned retries = 0;
    std::vector<std::uint8_t> previous_active;

    std::map<std::size_t, std::vector<std::uint32_t>> watched;

    void read_watch(int step) noexcept
    {
        const char* env = std::getenv("SIMPLEFLUID_ALE_LEAF_WATCH");
        if (!env || !*env)
            return;
        try
        {
            std::string_view list(env);
            while (!list.empty())
            {
                const auto comma = list.find(',');
                const auto tuple = list.substr(0, comma);
                list.remove_prefix(tuple.size() + (comma != list.npos));
                const auto* end = tuple.data() + tuple.size();
                const auto* next = tuple.data();
                auto read = [&](auto& value, bool last = false)
                {
                    const auto [p, ec] = std::from_chars(next, end, value);
                    if (ec != std::errc{})
                        return false;
                    if (last)
                        return p == end;
                    if (p == end || *p != ':')
                        return false;
                    next = p + 1;
                    return true;
                };
                int requested;
                std::size_t owned;
                std::uint32_t node;
                if (read(requested) && requested == step && read(owned) && read(node, true) && node)
                    watched[owned].push_back(node);
            }
        }
        catch (...)
        {
            watched.clear();
        }
    }

    static bool flag(const char* name)
    {
        const char* value = std::getenv(name);
        return value && std::string_view(value) == "1";
    }

    void begin(int index, int limit, double previous_gas)
    {
        corrector = index;
        skipped = 0;
        // Four decades above the gas gate. Leave at least two iterations
        // available for verification even after unexpectedly fast contraction.
        provisional =
            enabled && retained && grid_settled && !provisional_converged && previous_gas > 1e-6 && index <= limit - 2;
    }

    void retry()
    {
        ++retries;
        skipped = 0;
        provisional = false;
        grid_settled = prev_certified = provisional_converged = false;
    }

    void changed()
    {
        retained = true;
        // A certified split supplies the reference on the new grid,
        // but its first unchanged verification cannot be skipped.
        grid_settled = false;
        prev_certified = true;
        provisional_converged = false;
    }

    bool accept(bool converged)
    {
        const bool certified_pair = prev_certified && !provisional;
        if (!provisional)
        {
            grid_settled = true;
            prev_certified = true;
            provisional_converged = false;
        }
        else
        {
            prev_certified = false;
            provisional_converged = converged;
        }
        return converged && (!enabled || certified_pair);
    }
};
} // namespace SimpleFluid::detail::ale_species
