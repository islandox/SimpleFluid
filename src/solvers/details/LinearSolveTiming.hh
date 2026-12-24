/** @file LinearSolveTiming.hh
 * @brief Private collection scope for solver-stage linear work.
 */
#pragma once

#include "solvers/LinearSolveWork.hh"
#include "utils/export_helper.hh"

namespace SimpleFluid::linear_timing_detail
{

using Totals = LinearSolveWork;

class SIMPLEFLUID_SOLVERS_LOCAL Scope
{
public:
    explicit Scope(Totals* totals) noexcept : d_previous(s_active) { s_active = totals; }
    explicit Scope(Totals& totals) noexcept : Scope(&totals) {}
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() { s_active = d_previous; }

    static Totals* current() noexcept { return s_active; }

    static void record_krylov_pass(double seconds, int iterations, const LinearSolverOptions& options) noexcept
    {
        if (auto* totals = current())
        {
            totals->krylov_seconds += seconds;
            ++totals->krylov_passes;
            totals->iterations += static_cast<std::size_t>(iterations);
            totals->backend = options.backend;
            totals->preconditioner = options.preconditioner;
        }
    }

private:
    // The preview and the default Belos instantiation live in SimpleFluidSolvers.
    // Keep the slot local to that image, including in builds with default visibility.
    static inline thread_local Totals* s_active = nullptr;
    Totals* d_previous;
};

} // namespace SimpleFluid::linear_timing_detail
