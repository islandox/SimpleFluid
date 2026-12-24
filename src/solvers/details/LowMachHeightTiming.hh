/** @file LowMachHeightTiming.hh
 * @brief Stack-scoped timers for the synchronous owner thread of a vented height trial.
 */
#pragma once

#include "solvers/LowMachHeightTiming.hh"
#include "utils/export_helper.hh"
#include <chrono>
#include <utility>

namespace SimpleFluid::Reacting::height_timing_detail
{
using Record = LowMachHeightTiming;
// Local to the solver image. Source callbacks execute synchronously on the owner.
SIMPLEFLUID_SOLVERS_LOCAL inline thread_local Record* current = nullptr;

class SIMPLEFLUID_SOLVERS_LOCAL Scope
{
    Record* previous;

public:
    explicit Scope(Record* record) noexcept : previous(std::exchange(current, record)) {}
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() { current = previous; }
};

class SIMPLEFLUID_SOLVERS_LOCAL Timer
{
    using Clock = std::chrono::steady_clock;
    double* target;
    Clock::time_point start;

public:
    explicit Timer(double Record::* field, bool enabled = true) noexcept
        : target(current && enabled ? &(current->*field) : nullptr), start(target ? Clock::now() : Clock::time_point{})
    {
    }
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;
    ~Timer() { stop(); }

    void stop() noexcept
    {
        if (target)
        {
            *target += std::chrono::duration<double>(Clock::now() - start).count();
            target = nullptr;
        }
    }
};
} // namespace SimpleFluid::Reacting::height_timing_detail
