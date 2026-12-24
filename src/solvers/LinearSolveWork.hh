/** @file LinearSolveWork.hh
 * @brief Opt-in timing and work counts for linear solves within a solver stage.
 */
#pragma once

#include "dataclass/LinearSolverOptions.hh"

#include <cstddef>
#include <optional>

namespace SimpleFluid
{

/** @brief Rank-local wall time and work for executed linear solves. */
struct LinearSolveWork
{
    /** Time constructing or updating numeric preconditioners. */
    double setup_seconds = 0.0;
    /** Time in Krylov passes, including defect corrections. */
    double krylov_seconds = 0.0;
    std::size_t preconditioner_builds = 0;
    /** In-place numeric updates of retained preconditioners. */
    std::size_t preconditioner_updates = 0;
    std::size_t krylov_passes = 0;
    /** Sum of batch-wide or individual column-serial iteration counts. */
    std::size_t iterations = 0;
    /** Algorithm and preconditioner of the latest Krylov pass, if any. */
    std::optional<LinearSolverBackend> backend;
    std::optional<LinearPreconditioner> preconditioner;
};

} // namespace SimpleFluid
