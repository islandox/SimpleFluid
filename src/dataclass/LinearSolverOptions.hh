/**
 * @file LinearSolverOptions.hh
 * @brief Linear solve configuration, policies, and statistics.
 */
#pragma once

#include "dataclass/typedefs.hh"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace SimpleFluid
{

/** @brief Krylov algorithms available through the Belos wrapper. */
enum class LinearSolverBackend
{
    Gmres,
    Cg,
    BiCGStab
};

/**
 * @brief Convert a linear-solver backend to its stable configuration name.
 */
inline std::string_view to_string(LinearSolverBackend backend)
{
    switch (backend)
    {
        case LinearSolverBackend::Gmres:     return "gmres";
        case LinearSolverBackend::Cg:        return "cg";
        case LinearSolverBackend::BiCGStab:  return "bicgstab";
    }

    throw std::invalid_argument("Unknown LinearSolverBackend value.");
}

/**
 * @brief Parse a supported linear-solver backend name.
 * @throws std::invalid_argument if @p value is unknown.
 */
inline LinearSolverBackend parse_linear_solver_backend(
    std::string_view value)
{
    if (value == "gmres" || value == "GMRES"
        || value == "pseudoBlockGMRES")
    {
        return LinearSolverBackend::Gmres;
    }
    if (value == "cg" || value == "CG" || value == "pcg" || value == "PCG"
        || value == "pseudoBlockCG")
    {
        return LinearSolverBackend::Cg;
    }
    if (value == "bicgstab" || value == "BiCGStab"
        || value == "BICGSTAB")
    {
        return LinearSolverBackend::BiCGStab;
    }
    throw std::invalid_argument(
        "Unknown linear-solver backend '" + std::string(value) + "'.");
}

/** @brief Available inverse preconditioners for Belos solves. */
enum class LinearPreconditioner
{
    None,
    MueLu,
    Jacobi,
    ILU0,
    ILUT,
    DIC,
    GaussSeidel,
    SymmetricGaussSeidel,
    /** Symmetric smoothed aggregation with SGS smoothing and an exact coarse solve. */
    MueLuSymmetric
};

/**
 * @brief Convert a preconditioner selection to its configuration name.
 *
 * @param preconditioner Preconditioner selection to convert.
 * @return Stable human-readable name.
 * @throws std::invalid_argument if @p preconditioner is not recognized.
 */
inline std::string_view to_string(LinearPreconditioner preconditioner)
{
    switch (preconditioner)
    {
        case LinearPreconditioner::None:    return "none";
        case LinearPreconditioner::MueLu:   return "MueLu";
        case LinearPreconditioner::MueLuSymmetric: return "MueLuSymmetric";
        case LinearPreconditioner::Jacobi:  return "jacobi";
        case LinearPreconditioner::ILU0:    return "ilu0";
        case LinearPreconditioner::ILUT:    return "ilut";
        case LinearPreconditioner::DIC:     return "dic";
        case LinearPreconditioner::GaussSeidel: return "gaussSeidel";
        case LinearPreconditioner::SymmetricGaussSeidel:
            return "symmetricGaussSeidel";
    }

    throw std::invalid_argument("Unknown LinearPreconditioner value.");
}

/**
 * @brief Parse a supported preconditioner name.
 * @throws std::invalid_argument if @p value is unknown.
 */
inline LinearPreconditioner parse_linear_preconditioner(
    std::string_view value)
{
    if (value == "none" || value == "off")
        return LinearPreconditioner::None;
    if (value == "MueLu" || value == "muelu")
        return LinearPreconditioner::MueLu;
    if (value == "MueLuSymmetric")
        return LinearPreconditioner::MueLuSymmetric;
    if (value == "jacobi" || value == "Jacobi")
        return LinearPreconditioner::Jacobi;
    if (value == "ilu0" || value == "ILU0"
        || value == "riluk" || value == "RILUK")
    {
        return LinearPreconditioner::ILU0;
    }
    if (value == "ilut" || value == "ILUT")
        return LinearPreconditioner::ILUT;
    if (value == "dic" || value == "DIC")
        return LinearPreconditioner::DIC;
    if (value == "gaussSeidel" || value == "GaussSeidel"
        || value == "gs" || value == "GS")
        return LinearPreconditioner::GaussSeidel;
    if (value == "symmetricGaussSeidel" || value == "SymmetricGaussSeidel"
        || value == "symGaussSeidel" || value == "sgs" || value == "SGS")
        return LinearPreconditioner::SymmetricGaussSeidel;
    throw std::invalid_argument(
        "Unknown linear preconditioner '" + std::string(value) + "'.");
}

/** @brief Execution strategy actually used for a linear solve. */
enum class MultiRhsExecutionMode
{
    SingleRhs,
    BatchedKrylov,
    ColumnSerial
};

/** @brief Convert a multi-RHS execution mode to its stable diagnostic name. */
inline std::string_view to_string(MultiRhsExecutionMode mode)
{
    switch (mode)
    {
        case MultiRhsExecutionMode::SingleRhs:     return "single_rhs";
        case MultiRhsExecutionMode::BatchedKrylov: return "batched_krylov";
        case MultiRhsExecutionMode::ColumnSerial:  return "column_serial";
    }

    throw std::invalid_argument("Unknown MultiRhsExecutionMode value.");
}

/** @brief Caller policy controlling multi-RHS execution strategy. */
enum class MultiRhsExecutionPolicy
{
    Auto,
    BatchedKrylov,
    ColumnSerial
};

/** @brief Convert a multi-RHS execution policy to its stable diagnostic name. */
inline std::string_view to_string(MultiRhsExecutionPolicy policy)
{
    switch (policy)
    {
        case MultiRhsExecutionPolicy::Auto:          return "auto";
        case MultiRhsExecutionPolicy::BatchedKrylov: return "batched_krylov";
        case MultiRhsExecutionPolicy::ColumnSerial:  return "column_serial";
    }

    throw std::invalid_argument("Unknown MultiRhsExecutionPolicy value.");
}

/**
 * @brief Optional explicit-residual scaling for one linear solve.
 *
 * The true residual is divided by the larger of the current RHS norm and
 * @p rhs_norm_floor.  A zero floor preserves the usual RHS-relative metric.
 */
struct LinearResidualScaling
{
    real_t rhs_norm_floor = {};
};

/** @brief Timing breakdown for one linear solve invocation. */
struct LinearSolveTimings
{
    double preconditioner_setup_seconds = 0.0;
    double solve_seconds = 0.0;
    double residual_check_seconds = 0.0;
    double pack_unpack_seconds = 0.0;
};

/** @brief Per-column convergence and residual metrics on the original (A, B). */
struct ColumnLinearSolveStatistics
{
    bool converged = false;
    bool skipped_zero = false;
    real_t achieved_tolerance = {};
    real_t true_residual_norm = {};
    real_t rhs_norm = {};
    int refinement_passes = 0;
    /**
     * @brief Krylov iterations attributable to this column.
     *
     * Sums each pass's scalar-equivalent work: for a batched pass this is the
     * iteration at which the column first met that pass's acceptance bound,
     * not the manager-wide iteration count that also serves slower columns.
     * Initial passes and GMRES defect-correction passes are recorded and
     * accumulated separately, so a column is never charged another column's
     * iterations.
     */
    int iterations = 0;
};

/** @brief Convergence statistics for one linear solve. */
struct LinearSolveStatistics
{
    bool converged = false;
    /** Includes refinement; column-serial CG/BiCGStab sum independent columns. */
    int iterations = 0;
    real_t achieved_tolerance = {};
    real_t rhs_norm = {};
    MultiRhsExecutionMode execution_mode = MultiRhsExecutionMode::SingleRhs;
    int batch_krylov_iterations = 0;
    int column_serial_iterations = 0;
    std::size_t preconditioner_builds = 0;
    std::size_t operator_apply_calls = 0;
    std::size_t operator_column_applies = 0;
    std::size_t max_batch_width = 0;
    LinearSolveTimings timings = {};
    std::vector<ColumnLinearSolveStatistics> column_statistics = {};
};

/** @brief Per-column residual acceptance override for multi-RHS solves. */
struct ColumnResidualPolicy
{
    std::optional<real_t> tolerance = {};
    std::optional<real_t> absolute_tolerance = {};
    std::optional<real_t> rhs_norm_floor = {};
};

/** @brief Aggregate convergence statistics across several linear solves. */
struct LinearSolveSummary
{
    bool converged = true;
    int solves = 0;
    int iterations = 0;
    real_t achieved_tolerance = {};

    void add(const LinearSolveStatistics& statistics);
};

inline constexpr int default_linear_solver_verbosity = 1;

/**
 * @brief Configuration options for the Belos linear solver.
 */
struct LinearSolverOptions
{
    int max_iterations = 200;
    real_t tolerance = 1.0e-10;
    /**
     * @brief Absolute residual acceptance bound for the true residual norm.
     *
     * Zero (the default) keeps the pure RHS-relative stopping test. When
     * positive, the solve also accepts ||b - A*x|| <= absolute_tolerance
     * and a zero initial guess with ||b|| <= absolute_tolerance returns
     * the zero solution immediately without entering Krylov. This gives
     * cold-start and compatibility-projected systems a safe short-circuit
     * that never overwrites a warm solution: the zero-guess contract is
     * the incremental/correction form only.
     */
    real_t absolute_tolerance = {};
    int verbosity = default_linear_solver_verbosity;
    /**
     * CG is intended only when both the operator and configured
     * preconditioner preserve a symmetric positive-definite system. ILU0,
     * ILUT, and forward Gauss-Seidel are rejected with CG. GMRES and BiCGStab
     * support the nonsymmetric transport and gauge-fixed pressure operators
     * assembled by the general FVM path.
     */
    LinearSolverBackend backend = LinearSolverBackend::Gmres;
    /**
     * DIC requires a symmetric matrix with positive incomplete pivots; its
     * distributed factor retains cross-rank couplings using halo exchanges.
     * Gauss-Seidel variants use one unit-damped sweep from a zero guess;
     * under MPI they relax within each rank, with Jacobi between ranks.
     */
    LinearPreconditioner preconditioner = LinearPreconditioner::None;
    /**
     * @brief Reuse a preconditioner for consecutive solves with the exact
     *        same preconditioning matrix object.
     *
     * This is opt-in because a matrix may be updated in place without its
     * identity changing. Enable reuse only when the preconditioning matrix's
     * numerical values remain unchanged between solves. A different matrix
     * object always triggers a rebuild.
     */
    bool reuse_preconditioner = false;
    /**
     * @brief Maximum active RHS columns solved together per Krylov batch.
     *
     * Zero (default) solves all active columns in a single batch for GMRES, CG,
     * and BiCGStab when @p multi_rhs_policy allows batching. Positive values
     * chunk active columns into contiguous batches of at most
     * @p max_batch_width (1 forces column-serial execution).
     */
    int max_batch_width = 0;
    /**
     * @brief Multi-RHS execution policy for multi-column solves.
     *
     * Auto (default) runs batched multi-column Krylov whenever an active
     * chunk has width > 1. ColumnSerial forces the 1-column serial path.
     */
    MultiRhsExecutionPolicy multi_rhs_policy = MultiRhsExecutionPolicy::Auto;
};

/** @brief Options for multi-RHS solves with per-column policies and active masks. */
struct MultiRhsSolveOptions
{
    LinearSolverOptions solver = {};
    LinearResidualScaling default_residual_scaling = {};
    std::vector<ColumnResidualPolicy> column_policies = {};
    /**
     * @brief Globally consistent active-column mask (empty = all columns active).
     *
     * Inactive columns are collectively skipped without entering Krylov and
     * their solution columns are explicitly zeroed.
     */
    std::vector<bool> active_columns = {};
};

inline void LinearSolveSummary::add(const LinearSolveStatistics& statistics)
{
    converged = converged && statistics.converged;
    ++solves;
    iterations += statistics.iterations;
    achieved_tolerance =
        std::max(achieved_tolerance, statistics.achieved_tolerance);
}

} // namespace SimpleFluid
