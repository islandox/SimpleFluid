/** @file ALEReplayGuard.hh
 * @brief Per-step certification state for retained EQMOM partitions.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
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
