/**
 * @file BelosLinearSolver.tcc
 * @brief Out-of-line template implementations for BelosLinearSolver.
 */
#include "solvers/BelosLinearSolver.hh"
#include "solvers/details/belos/BatchWork.hh"

#include <BelosBiCGStabSolMgr.hpp>
#include <BelosPseudoBlockCGSolMgr.hpp>
#include <BelosPseudoBlockGmresSolMgr.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace SimpleFluid
{

namespace
{

template<TpetraTypePack Pack>
CountingLinearOperator<Pack>::CountingLinearOperator(Teuchos::RCP<const operator_type> target)
    : d_target(std::move(target))
{
}

template<TpetraTypePack Pack>
void CountingLinearOperator<Pack>::set_target(Teuchos::RCP<const operator_type> target)
{
    d_target = std::move(target);
}

template<TpetraTypePack Pack>
Teuchos::RCP<const typename CountingLinearOperator<Pack>::map_type>
CountingLinearOperator<Pack>::getDomainMap() const
{
    return d_target->getDomainMap();
}

template<TpetraTypePack Pack>
Teuchos::RCP<const typename CountingLinearOperator<Pack>::map_type>
CountingLinearOperator<Pack>::getRangeMap() const
{
    return d_target->getRangeMap();
}

template<TpetraTypePack Pack>
bool CountingLinearOperator<Pack>::hasTransposeApply() const
{
    return d_target->hasTransposeApply();
}

template<TpetraTypePack Pack>
void CountingLinearOperator<Pack>::apply(
    const multi_vector_type& input,
    multi_vector_type& output,
    Teuchos::ETransp mode,
    scalar_type alpha,
    scalar_type beta) const
{
    ++d_calls;
    const auto width = static_cast<std::size_t>(input.getNumVectors());
    d_column_applies += width;
    d_max_batch_width = std::max(d_max_batch_width, width);
    d_target->apply(input, output, mode, alpha, beta);
}

double elapsed_seconds(const std::chrono::steady_clock::time_point start) noexcept
{
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
}

} // namespace

template <TpetraTypePack Pack>
Teuchos::RCP<typename BelosLinearSolver<Pack>::solver_type>
BelosLinearSolver<Pack>::create_solver(
    LinearSolverBackend backend) const
{
    switch (backend)
    {
        case LinearSolverBackend::Gmres:
            return Teuchos::rcp(
                new Belos::PseudoBlockGmresSolMgr<
                    scalar_type, multi_vector_type, operator_type>(
                        d_problem, d_parameters));
        case LinearSolverBackend::Cg:
            return Teuchos::rcp(
                new Belos::PseudoBlockCGSolMgr<
                    scalar_type, multi_vector_type, operator_type>(
                        d_problem, d_parameters));
        case LinearSolverBackend::BiCGStab:
            return Teuchos::rcp(
                new Belos::BiCGStabSolMgr<
                    scalar_type, multi_vector_type, operator_type>(
                        d_problem, d_parameters));
    }

    throw std::invalid_argument(
        "BelosLinearSolver received an unknown backend.");
}

template <TpetraTypePack Pack>
void BelosLinearSolver<Pack>::reset()
{
    if (!d_problem.is_null())
    {
        d_problem->setRightPrec(Teuchos::null);
    }
    d_raw_operator = Teuchos::null;
    d_problem = Teuchos::null;
    d_parameters = Teuchos::null;
    d_solver = Teuchos::null;
    d_backend.reset();
    d_residual_workspace = Teuchos::null;
    d_bicgstab_rhs_workspace = Teuchos::null;
    d_bicgstab_solution_workspace = Teuchos::null;
    d_column_convergence_iterations.clear();
    d_column_convergence_bounds.clear();
    d_column_convergence_columns.clear();
    d_preconditioner = Teuchos::null;
    d_preconditioner_operator = Teuchos::null;
    d_preconditioner_kind.reset();
    d_muelu_factory = Teuchos::null;
    d_muelu_map = Teuchos::null;
    d_muelu_kind.reset();
}

template <TpetraTypePack Pack>
bool BelosLinearSolver<Pack>::set_problem_with_prepared_residual()
{
    d_problem->setInitResVec(d_residual_workspace);
    d_problem->setInitPrecResVec(Teuchos::null);
    return d_problem->setProblem();
}

template <TpetraTypePack Pack>
bool BelosLinearSolver<Pack>::has_compatible_maps(
    const Teuchos::RCP<const operator_type>& matrix) const
{
    if (matrix.is_null() || d_problem.is_null()
        || d_problem->getOperator().is_null()
        || d_solver.is_null())
    {
        return false;
    }

    const auto previous = d_raw_operator.is_null()
        ? d_problem->getOperator()
        : d_raw_operator;
    return previous->getDomainMap()->isSameAs(*matrix->getDomainMap())
        && previous->getRangeMap()->isSameAs(*matrix->getRangeMap());
}

template <TpetraTypePack Pack>
void BelosLinearSolver<Pack>::configure(
    const LinearSolverOptions& options,
    std::size_t batch_columns)
{
    d_parameters = Teuchos::rcp(new Teuchos::ParameterList());
    d_parameters->set(
        "Maximum Iterations", options.max_iterations);
    d_parameters->set(
        "Convergence Tolerance", options.tolerance);
    d_parameters->set("Verbosity", options.verbosity);
    d_parameters->set(
        "Implicit Residual Scaling", "Norm of RHS");
    if (options.backend == LinearSolverBackend::Gmres)
    {
        d_parameters->set(
            "Explicit Residual Scaling", "Norm of RHS");
        // Always explicitly set Block Size on every solve and refinement call:
        // Trilinos 17.2 PseudoBlockGmresSolMgr defaults Block Size to 1 and
        // mutates blockSize_ during deflated/smaller solves.
        d_parameters->set(
            "Block Size",
            static_cast<int>(std::max<std::size_t>(1, batch_columns)));
    }
}

} // namespace SimpleFluid
