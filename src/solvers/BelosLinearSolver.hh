/**
 * @file BelosLinearSolver.hh
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Small Belos/Tpetra linear-solver wrapper.
 * @version 0.1
 * @date 2026-05-28
 *
 * @copyright Copyright (c) 2026
 *
 */
#pragma once

#include "dataclass/LinearSolverOptions.hh"
#include "dataclass/TpetraTypes.hh"

#include <BelosLinearProblem.hpp>
#include <BelosSolverManager.hpp>
#include <BelosTpetraAdapter.hpp>
#include <BelosTypes.hpp>
#include <Ifpack2_Preconditioner.hpp>
#include <MueLu_ParameterListInterpreter.hpp>
#include <Teuchos_ParameterList.hpp>
#include <Teuchos_RCP.hpp>
#include <Teuchos_ScalarTraits.hpp>

#include <cstddef>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace SimpleFluid
{

static_assert(default_linear_solver_verbosity == Belos::Errors + Belos::Warnings);

namespace detail
{

/**
 * @brief Test-only access to retained Belos solver state.
 *
 * @tparam Pack Tpetra type pack used by the solver under test.
 */
template<TpetraTypePack Pack>
struct BelosLinearSolverTestAccess;

} // namespace detail

/**
 * @brief Reusable Belos solver for systems with stable maps.
 *
 * The selected solver manager and its Krylov workspace are retained between
 * compatible solves. A new manager is created when maps or the selected
 * backend change. Convergence is scaled by the RHS norm so a good transient
 * initial guess does not make the requested absolute residual unattainable.
 *
 * @tparam Pack Tpetra type pack defining vectors, maps, and operators.
 */
template<TpetraTypePack Pack = DefaultTpetraTypes>
class SIMPLEFLUID_SOLVERS_EXPORT BelosLinearSolver
{
public:
    using scalar_type = typename Pack::scalar_type;
    using magnitude_type =
        typename Teuchos::ScalarTraits<scalar_type>::magnitudeType;
    using multi_vector_type = typename Pack::multi_vector_type;
    using vector_type = typename Pack::vector_type;
    using operator_type = typename Pack::operator_type;
    using matrix_type = typename Pack::matrix_type;
    using problem_type =
        Belos::LinearProblem<scalar_type, multi_vector_type, operator_type>;
    using solver_type =
        Belos::SolverManager<
            scalar_type, multi_vector_type, operator_type>;
    using ifpack2_preconditioner_type =
        Ifpack2::Preconditioner<
            scalar_type,
            typename Pack::local_ordinal_type,
            typename Pack::global_ordinal_type,
            typename Pack::node_type>;

    /**
     * @brief Invalidate numeric factors after changing the current operator in place.
     *
     * Operator identity alone cannot detect changed coefficients. Call collectively
     * before the next solve whenever any rank changes values; compatible Krylov
     * storage remains available, but the preconditioner is rebuilt from new values.
     * The cumulative preconditioner setup count is retained.
     */
    void notify_operator_values_changed()
    {
        invalidate_preconditioner();
    }

    /** @brief Release all operator-dependent state, including compatible Krylov storage. */
    void reset();

    bool solve(
        const Teuchos::RCP<const operator_type>& matrix,
        const multi_vector_type& rhs,
        multi_vector_type& solution,
        const LinearSolverOptions& options = {})
    {
        return solve_with_statistics(
            matrix, rhs, solution, options).converged;
    }

    /**
     * @param matrix Linear operator to solve with.
     * @param rhs Right-hand-side multivector.
     * @param solution Initial guesses replaced by computed solutions.
     * @param options Linear solver and preconditioner controls.
     * @param residual_scaling Optional component scaling for residual checks.
     * @param preconditioning_matrix Optional CRS matrix used to build the preconditioner.
     * @return Convergence flag, iteration count, and achieved tolerance.
     */
    LinearSolveStatistics solve_with_statistics(
        const Teuchos::RCP<const operator_type>& matrix,
        const multi_vector_type& rhs,
        multi_vector_type& solution,
        const LinearSolverOptions& options = {},
        LinearResidualScaling residual_scaling = {},
        const Teuchos::RCP<const matrix_type>& preconditioning_matrix = Teuchos::null)
    {
        return solve_impl(matrix, rhs, solution, options, residual_scaling, false,
            preconditioning_matrix);
    }

    /**
     * @brief Solve after explicitly replacing every initial-guess column by zero.
     *
     * Establishing the zero guess here makes r0=b exact without an operator
     * application or the warm-start screening norms. The final true-residual
     * check and bounded refinement use the same contract as ordinary solves.
     */
    LinearSolveStatistics solve_from_zero_with_statistics(
        const Teuchos::RCP<const operator_type>& matrix,
        const multi_vector_type& rhs,
        multi_vector_type& solution,
        const LinearSolverOptions& options = {},
        LinearResidualScaling residual_scaling = {},
        const Teuchos::RCP<const matrix_type>& preconditioning_matrix = Teuchos::null)
    {
        return solve_impl(matrix, rhs, solution, options, residual_scaling, true,
            preconditioning_matrix);
    }

    /**
     * @brief Solve a multi-RHS system with optional per-column policies,
     *        active-column masking, and batch-width chunking.
     */
    LinearSolveStatistics solve_multi_rhs_with_statistics(
        const Teuchos::RCP<const operator_type>& matrix,
        const multi_vector_type& rhs,
        multi_vector_type& solution,
        const MultiRhsSolveOptions& options = {},
        const Teuchos::RCP<const matrix_type>& preconditioning_matrix = Teuchos::null)
    {
        return solve_multi_rhs_impl(
            matrix, rhs, solution, options, false, preconditioning_matrix);
    }

    /**
     * @brief Solve a multi-RHS system from an explicit zero initial guess.
     */
    LinearSolveStatistics solve_multi_rhs_from_zero_with_statistics(
        const Teuchos::RCP<const operator_type>& matrix,
        const multi_vector_type& rhs,
        multi_vector_type& solution,
        const MultiRhsSolveOptions& options = {},
        const Teuchos::RCP<const matrix_type>& preconditioning_matrix = Teuchos::null)
    {
        return solve_multi_rhs_impl(
            matrix, rhs, solution, options, true, preconditioning_matrix);
    }

    bool solve(
        const Teuchos::RCP<const operator_type>& matrix,
        const vector_type& rhs,
        vector_type& solution,
        const LinearSolverOptions& options = {})
    {
        return solve_with_statistics(
            matrix, rhs, solution, options).converged;
    }

    /**
     * @param matrix Linear operator to solve with.
     * @param rhs Right-hand-side vector.
     * @param solution Initial guess replaced by the computed solution.
     * @param options Linear solver and preconditioner controls.
     * @param residual_scaling Optional component scaling for residual checks.
     * @param preconditioning_matrix Optional CRS matrix used to build the preconditioner.
     * @return Convergence flag, iteration count, and achieved tolerance.
     */
    LinearSolveStatistics solve_with_statistics(
        const Teuchos::RCP<const operator_type>& matrix,
        const vector_type& rhs,
        vector_type& solution,
        const LinearSolverOptions& options = {},
        LinearResidualScaling residual_scaling = {},
        const Teuchos::RCP<const matrix_type>& preconditioning_matrix = Teuchos::null);

    /** @brief Validate local option values before callers agree across ranks. */
    static inline void validate_options(const LinearSolverOptions& options);

private:
    LinearSolveStatistics solve_impl(
        const Teuchos::RCP<const operator_type>& matrix,
        const multi_vector_type& rhs,
        multi_vector_type& solution,
        const LinearSolverOptions& options,
        LinearResidualScaling residual_scaling,
        bool zero_initial_guess,
        const Teuchos::RCP<const matrix_type>& preconditioning_matrix);

    LinearSolveStatistics solve_multi_rhs_impl(
        const Teuchos::RCP<const operator_type>& matrix,
        const multi_vector_type& rhs,
        multi_vector_type& solution,
        const MultiRhsSolveOptions& options,
        bool zero_initial_guess,
        const Teuchos::RCP<const matrix_type>& preconditioning_matrix);

    LinearSolveStatistics solve_contiguous_batch(
        const Teuchos::RCP<const operator_type>& matrix,
        const multi_vector_type& rhs,
        multi_vector_type& solution,
        const LinearSolverOptions& options,
        LinearResidualScaling residual_scaling,
        const std::vector<ColumnResidualPolicy>& column_policies,
        bool zero_initial_guess,
        const Teuchos::RCP<const matrix_type>& preconditioning_matrix);

    SIMPLEFLUID_SOLVERS_LOCAL LinearSolveStatistics solve_batched_native_impl(
        const Teuchos::RCP<const operator_type>& matrix,
        const multi_vector_type& rhs,
        multi_vector_type& solution,
        const LinearSolverOptions& options,
        LinearResidualScaling residual_scaling,
        const std::vector<ColumnResidualPolicy>& column_policies,
        bool zero_initial_guess,
        const Teuchos::RCP<const matrix_type>& preconditioning_matrix);

    /**
     * @brief Solve active columns in independent owned storage.
     *
     * Trilinos 17.2 Tpetra single-column subviews of a nonconstant-stride
     * multivector use whichVectors[0] + index rather than whichVectors[index].
     * BiCGStab's per-column axpy reaches that path after RHS deflation; e.g.
     * surviving columns [0,2] cause an update intended for 2 to overwrite 1.
     * Independent owning columns avoid nested deflated views entirely.
     *
     * PseudoBlockCG uses this path as an explicit interim because its installed
     * manager exposes no per-iteration status hook. Column-serial execution
     * keeps each column's Krylov work and repair budget independent; the
     * reported execution mode is ColumnSerial, not BatchedKrylov.
     *
     * Each RHS retains its tolerance and iteration limit. A preconditioner
     * can safely be reused within this call because its matrix is unchanged.
     */
    LinearSolveStatistics solve_column_serial(
        const Teuchos::RCP<const operator_type>& matrix,
        const multi_vector_type& rhs, multi_vector_type& solution,
        const LinearSolverOptions& options,
        LinearResidualScaling residual_scaling,
        const std::vector<ColumnResidualPolicy>& column_policies,
        const std::vector<std::size_t>& active_indices,
        bool zero_initial_guess,
        const Teuchos::RCP<const matrix_type>& preconditioning_matrix);

    /**
     * Hand off the residual already prepared for the current RHS and guess.
     * Belos stores this owning RCP without copying its multivector. The scratch
     * storage remains alive for the complete solve; only after solve() returns
     * does the true-residual check overwrite it. Each solve and refinement
     * refreshes both residual pointers before setProblem(), including after a
     * RHS/map/column-count change. Refinement reuses the just-checked b-A*x.
     */
    bool set_problem_with_prepared_residual();

    /** @brief Report the true residual per RHS after an unsuccessful solve. */
    void report_failed_solve(
        const multi_vector_type& rhs,
        const LinearSolverOptions& options,
        LinearResidualScaling residual_scaling,
        Belos::ReturnType return_status,
        int iterations) const;

    static void validate_residual_scaling(
        const LinearResidualScaling& residual_scaling);

    Teuchos::RCP<solver_type> create_solver(LinearSolverBackend backend) const;

    bool has_compatible_maps(
        const Teuchos::RCP<const operator_type>& matrix) const;

    void configure(const LinearSolverOptions& options, std::size_t batch_columns);

    void invalidate_preconditioner();

    /**
     * @brief Build, reuse, or remove the configured right preconditioner.
     * @throws std::invalid_argument If the selection is unknown or a
     *         matrix-based preconditioner is requested for a non-CRS operator.
     */
    void configure_preconditioner(
        const Teuchos::RCP<const operator_type>& matrix,
        const LinearSolverOptions& options,
        const Teuchos::RCP<const matrix_type>& preconditioning_matrix);

    template<class Configure>
    Teuchos::RCP<const operator_type> create_ifpack2_preconditioner(
        const Teuchos::RCP<const matrix_type>& matrix,
        const std::string& factory_name,
        Configure&& configure_parameters) const;

    /** @brief Recompute the stored real CRS operator with extended accumulation.
     * This does not replace the diagonal, reconstruct fluxes, or change scaling.
     * Other operators/map layouts retain their existing apply-based residual.
     */
    bool accurate_crs_residual(
        const Teuchos::RCP<const operator_type>& matrix,
        const multi_vector_type& rhs,
        const multi_vector_type& solution) const;

    real_t true_relative_residual(
        const Teuchos::RCP<const operator_type>& matrix,
        const multi_vector_type& rhs,
        const multi_vector_type& solution,
        LinearResidualScaling residual_scaling = {},
        real_t* maximum_rhs_norm = nullptr) const;

    real_t residual_relative_norm(
        const multi_vector_type& rhs,
        LinearResidualScaling residual_scaling = {},
        real_t* maximum_rhs_norm = nullptr) const;

    /**
     * @brief Retain only initial-guess columns whose residual is no worse
     *        than the corresponding zero guess.
     *
     * A previous transient state is normally helpful, but a discontinuous
     * coefficient or source change can make it catastrophically worse than
     * zero.  Comparing global residual norms prevents that pathological case
     * without weakening RHS-scaled convergence.
     */
    void prepare_initial_guess(
        const Teuchos::RCP<const operator_type>& matrix,
        const multi_vector_type& rhs,
        multi_vector_type& solution) const;

    /**
     * @brief Return retained scratch storage for residual checks.
     *
     * Initial-residual preparation and the final true-residual check execute
     * around every solve. This owned multivector also supplies Belos' initial
     * residual, avoiding its duplicate operator application. Storage is rebuilt
     * when the map or column count changes.
     */
    multi_vector_type& residual_workspace(
        const multi_vector_type& rhs) const;

    friend struct detail::BelosLinearSolverTestAccess<Pack>;

    Teuchos::RCP<const operator_type> d_raw_operator;
    Teuchos::RCP<problem_type> d_problem;
    Teuchos::RCP<Teuchos::ParameterList> d_parameters;
    Teuchos::RCP<solver_type> d_solver;
    std::optional<LinearSolverBackend> d_backend;
    mutable Teuchos::RCP<multi_vector_type> d_residual_workspace;
    bool d_reported_accurate_residual = false;
    // Retained across solver reuse: a Belos manager keeps the debug status test
    // installed at its first solve, so the recorder must outlive that solve and
    // keep pointing at valid per-pass scratch.
    std::vector<int> d_column_convergence_iterations;
    std::vector<magnitude_type> d_column_convergence_bounds;
    // Local column -> caller column for the current pass. Initial solves are the
    // identity; packed defect-correction solves map their narrow block back to
    // the original batch columns.
    std::vector<int> d_column_convergence_columns;
    Teuchos::RCP<multi_vector_type> d_bicgstab_rhs_workspace;
    Teuchos::RCP<multi_vector_type> d_bicgstab_solution_workspace;
    Teuchos::RCP<const operator_type> d_preconditioner;
    Teuchos::RCP<const operator_type> d_preconditioner_operator;
    std::optional<LinearPreconditioner> d_preconditioner_kind;
    std::size_t d_preconditioner_setup_count = 0;
    using muelu_factory_type = MueLu::ParameterListInterpreter<scalar_type,
        typename Pack::local_ordinal_type, typename Pack::global_ordinal_type,
        typename Pack::node_type>;
    Teuchos::RCP<muelu_factory_type> d_muelu_factory;
    Teuchos::RCP<const typename Pack::map_type> d_muelu_map;
    std::optional<LinearPreconditioner> d_muelu_kind;
    std::size_t d_muelu_configuration_count = 0;
    std::function<void(multi_vector_type&, std::size_t)> d_batched_post_solve_hook;
};

/**
 * @brief Solve a linear system using the selected Belos backend.
 *
 * @tparam Pack Tpetra type pack.
 * @param matrix Tpetra operator representing the system matrix.
 * @param rhs Right-hand side vector.
 * @param solution On input, initial guess; on output, the solution.
 * @param options Solver convergence and verbosity options.
 * @return true if the solver converged, false otherwise.
 */
template<TpetraTypePack Pack = DefaultTpetraTypes>
bool solve_linear_system(const Teuchos::RCP<const typename Pack::operator_type>& matrix,
                         const typename Pack::multi_vector_type& rhs,
                         typename Pack::multi_vector_type& solution,
                         const LinearSolverOptions& options = {})
{
    BelosLinearSolver<Pack> solver;
    return solver.solve(matrix, rhs, solution, options);
}

/**
 * @brief Solve a linear system using the selected Belos backend.
 *
 * @tparam Pack Tpetra type pack.
 * @param matrix Tpetra operator representing the system matrix.
 * @param rhs Right-hand side vector.
 * @param solution On input, initial guess; on output, the solution.
 * @param options Solver convergence and verbosity options.
 * @return true if the solver converged, false otherwise.
 */
template<TpetraTypePack Pack = DefaultTpetraTypes>
bool solve_linear_system(const Teuchos::RCP<const typename Pack::operator_type>& matrix,
                         const typename Pack::vector_type& rhs,
                         typename Pack::vector_type& solution,
                         const LinearSolverOptions& options = {})
{
    using multi_vector_type = typename Pack::multi_vector_type;

    auto x = Teuchos::rcp_implicit_cast<multi_vector_type>(
        Teuchos::rcpFromRef(solution));
    auto b = Teuchos::rcp_implicit_cast<const multi_vector_type>(
        Teuchos::rcpFromRef(rhs));

    return solve_linear_system<Pack>(matrix, *b, *x, options);
}

/**
 * @brief Solve a linear system using the selected Belos backend.
 *
 * This overload wraps the matrix in an operator and delegates to the
 * operator-based solve.
 *
 * @tparam Pack Tpetra type pack.
 * @param matrix Tpetra CRS matrix.
 * @param rhs Right-hand side vector.
 * @param solution On input, initial guess; on output, the solution.
 * @param options Solver convergence and verbosity options.
 * @return true if the solver converged, false otherwise.
 */
template<TpetraTypePack Pack = DefaultTpetraTypes>
bool solve_linear_system(const Teuchos::RCP<const typename Pack::matrix_type>& matrix,
                         const typename Pack::multi_vector_type& rhs,
                         typename Pack::multi_vector_type& solution,
                         const LinearSolverOptions& options = {})
{
    auto op = Teuchos::rcp_implicit_cast<const typename Pack::operator_type>(matrix);
    return solve_linear_system<Pack>(op, rhs, solution, options);
}

/**
 * @brief Solve a linear system using the selected Belos backend.
 *
 * This overload wraps the matrix in an operator and delegates to the
 * operator-based solve.
 *
 * @tparam Pack Tpetra type pack.
 * @param matrix Tpetra CRS matrix.
 * @param rhs Right-hand side vector.
 * @param solution On input, initial guess; on output, the solution.
 * @param options Solver convergence and verbosity options.
 * @return true if the solver converged, false otherwise.
 */
template<TpetraTypePack Pack = DefaultTpetraTypes>
bool solve_linear_system(const Teuchos::RCP<const typename Pack::matrix_type>& matrix,
                         const typename Pack::vector_type& rhs,
                         typename Pack::vector_type& solution,
                         const LinearSolverOptions& options = {})
{
    auto op = Teuchos::rcp_implicit_cast<const typename Pack::operator_type>(matrix);
    return solve_linear_system<Pack>(op, rhs, solution, options);
}

// Compiled for the default pack. A non-default pack must include
// "solvers/BelosLinearSolver.tcc" in the translation unit that instantiates it.
extern template class BelosLinearSolver<DefaultTpetraTypes>;

} // namespace SimpleFluid

#include "solvers/BelosLinearSolver.ipp"
