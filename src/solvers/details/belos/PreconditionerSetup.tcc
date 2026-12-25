/** @file PreconditionerSetup.tcc
 * @brief Build and refresh preconditioners for the selected linear solver.
 */
#include "solvers/BelosLinearSolver.hh"
#include "solvers/DICPreconditioner.hh"
#include "solvers/details/LinearSolveTiming.hh"

#include <Ifpack2_Factory.hpp>
#include <MueLu_CreateTpetraPreconditioner.hpp>
#include <Teuchos_ParameterList.hpp>
#include <Teuchos_RCP.hpp>

#include <chrono>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace SimpleFluid
{
namespace
{

// Ifpack2's local triangular solves require constant-stride operands. Belos
// can pass noncontiguous column views after deflating converged right-hand sides.
template<TpetraTypePack Pack> class Ifpack2TriangularSolveOperator final : public Pack::operator_type
{
public:
    using operator_type = typename Pack::operator_type;
    using map_type = typename Pack::map_type;
    using multi_vector_type = typename Pack::multi_vector_type;
    using scalar_type = typename Pack::scalar_type;

    explicit Ifpack2TriangularSolveOperator(Teuchos::RCP<const operator_type> target) : d_target(std::move(target)) {}

    Teuchos::RCP<const map_type> getDomainMap() const override { return d_target->getDomainMap(); }
    Teuchos::RCP<const map_type> getRangeMap() const override { return d_target->getRangeMap(); }
    bool hasTransposeApply() const override { return d_target->hasTransposeApply(); }

    void apply(const multi_vector_type& input, multi_vector_type& output, Teuchos::ETransp mode, scalar_type alpha,
        scalar_type beta) const override
    {
        if (input.isConstantStride() && output.isConstantStride())
            return d_target->apply(input, output, mode, alpha, beta);

        std::optional<multi_vector_type> packed_input, packed_output;
        if (!input.isConstantStride())
            packed_input.emplace(input, Teuchos::Copy);
        if (!output.isConstantStride())
        {
            packed_output.emplace(output.getMap(), output.getNumVectors(), false);
            if (beta != scalar_type{})
                packed_output->assign(output);
        }

        d_target->apply(
            packed_input ? *packed_input : input, packed_output ? *packed_output : output, mode, alpha, beta);
        if (packed_output)
            output.assign(*packed_output);
    }

private:
    Teuchos::RCP<const operator_type> d_target;
};

} // namespace

/**
 * @brief Build, reuse, or remove the configured right preconditioner.
 * @throws std::invalid_argument If the selection is unknown or a
 *         matrix-based preconditioner is requested for a non-CRS operator.
 */
template<TpetraTypePack Pack>
void BelosLinearSolver<Pack>::configure_preconditioner(const Teuchos::RCP<const operator_type>& matrix,
    const LinearSolverOptions& options, const Teuchos::RCP<const matrix_type>& preconditioning_matrix)
{
    if (options.preconditioner == LinearPreconditioner::None)
    {
        invalidate_preconditioner();
        return;
    }

    const auto crs_matrix = preconditioning_matrix.is_null()
                                ? Teuchos::rcp_dynamic_cast<const matrix_type>(matrix, false)
                                : preconditioning_matrix;
    if (crs_matrix.is_null())
    {
        throw std::invalid_argument(
            std::string(to_string(options.preconditioner)) + " preconditioning requires a Tpetra::CrsMatrix operator.");
    }

    const auto can_reuse = options.reuse_preconditioner && !d_preconditioner.is_null() &&
                           !d_preconditioner_operator.is_null() &&
                           d_preconditioner_operator.getRawPtr() == crs_matrix.getRawPtr() &&
                           d_preconditioner_kind.has_value() && *d_preconditioner_kind == options.preconditioner;
    if (can_reuse)
    {
        if (!d_problem.is_null())
        {
            d_problem->setRightPrec(d_preconditioner);
        }
        return;
    }

    auto* timing = linear_timing_detail::Scope::current();
    const auto setup_start = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    switch (options.preconditioner)
    {
        case LinearPreconditioner::DIC:
            d_preconditioner = Teuchos::rcp(new detail::DICPreconditioner<Pack>(*crs_matrix));
            break;
        case LinearPreconditioner::GaussSeidel:
        case LinearPreconditioner::SymmetricGaussSeidel:
            d_preconditioner = create_ifpack2_preconditioner(crs_matrix, "RELAXATION",
                [&options](Teuchos::ParameterList& parameters)
                {
                    parameters.set("relaxation: type", options.preconditioner == LinearPreconditioner::GaussSeidel
                                                           ? "Gauss-Seidel"
                                                           : "Symmetric Gauss-Seidel");
                    parameters.set("relaxation: sweeps", 1);
                    parameters.set("relaxation: damping factor", scalar_type{1});
                    parameters.set("relaxation: zero starting solution", true);
                });
            break;
        case LinearPreconditioner::Jacobi:
            d_preconditioner = create_ifpack2_preconditioner(crs_matrix, "RELAXATION",
                [](Teuchos::ParameterList& parameters)
                {
                    parameters.set("relaxation: type", "Jacobi");
                    parameters.set("relaxation: sweeps", 1);
                    parameters.set("relaxation: damping factor", scalar_type{1});
                    parameters.set("relaxation: zero starting solution", true);
                });
            break;
        case LinearPreconditioner::ILU0:
            d_preconditioner = create_ifpack2_preconditioner(crs_matrix, "RILUK",
                [](Teuchos::ParameterList& parameters) { parameters.set("fact: iluk level-of-fill", 0); });
            break;
        case LinearPreconditioner::ILUT:
            d_preconditioner = create_ifpack2_preconditioner(crs_matrix, "ILUT",
                [](Teuchos::ParameterList& parameters)
                {
                    parameters.set("fact: ilut level-of-fill", 1.0);
                    parameters.set("fact: drop tolerance", magnitude_type{1.0e-4});
                });
            break;
        case LinearPreconditioner::MueLu:
        case LinearPreconditioner::MueLuSymmetric: {
            // The policy is fixed, but parsing it builds a sizeable factory
            // tree. Retain that configuration for the exact same map/comm;
            // every numeric setup still gets a fresh hierarchy and factors.
            if (d_muelu_factory.is_null() || d_muelu_map.get() != crs_matrix->getDomainMap().get() ||
                d_muelu_kind != options.preconditioner)
            {
                Teuchos::ParameterList parameters;
                parameters.set("verbosity", "none");
                parameters.set("coarse: max size", 64);
                parameters.set("smoother: type", "RELAXATION");
                parameters.sublist("smoother: params").set("relaxation: type", "Jacobi");
                parameters.set("coarse: type", "RELAXATION");
                parameters.sublist("coarse: params").set("relaxation: type", "Jacobi");
                parameters.sublist("coarse: params").set("relaxation: sweeps", 4);
                if (options.preconditioner == LinearPreconditioner::MueLuSymmetric)
                {
                    parameters.set("multigrid algorithm", "sa");
                    parameters.set("problem: symmetric", true);
                    parameters.set("transpose: use implicit", true);
                    parameters.set("smoother: pre or post", "both");
                    parameters.sublist("smoother: params").set("relaxation: type", "Symmetric Gauss-Seidel");
                    parameters.sublist("smoother: params").set("relaxation: sweeps", 1);
                    parameters.sublist("smoother: params").set("relaxation: damping factor", scalar_type{1});
                    parameters.set("coarse: type", "KLU2");
                    parameters.remove("coarse: params");
                }
                d_muelu_factory =
                    Teuchos::rcp(new muelu_factory_type(parameters, crs_matrix->getDomainMap()->getComm()));
                d_muelu_map = crs_matrix->getDomainMap();
                d_muelu_kind = options.preconditioner;
                ++d_muelu_configuration_count;
            }

            auto mutable_matrix = Teuchos::rcp_const_cast<matrix_type>(crs_matrix);
            auto xpetra_matrix = Xpetra::toXpetra(mutable_matrix);
            auto hierarchy = d_muelu_factory->CreateHierarchy(xpetra_matrix->getObjectLabel());
            hierarchy->setlib(xpetra_matrix->getDomainMap()->lib());
            hierarchy->GetLevel(0)->Set("A", xpetra_matrix);
            hierarchy->SetProcRankVerbose(xpetra_matrix->getDomainMap()->getComm()->getRank());
            // SetupHierarchy records the depth reached for reuse of that
            // hierarchy. Here each operator gets a fresh hierarchy, so an
            // earlier shallow graph must not cap a later one on the same map.
            struct RestoreLevelLimit
            {
                muelu_factory_type& factory;
                int limit;
                ~RestoreLevelLimit() { factory.SetNumDesiredLevel(limit); }
            } restore{*d_muelu_factory, d_muelu_factory->GetNumDesiredLevel()};
            d_muelu_factory->SetupHierarchy(*hierarchy);
            d_preconditioner = Teuchos::rcp(new MueLu::TpetraOperator<scalar_type, typename Pack::local_ordinal_type,
                typename Pack::global_ordinal_type, typename Pack::node_type>(hierarchy));
            break;
        }
        case LinearPreconditioner::None:
            throw std::logic_error("BelosLinearSolver reached disabled preconditioner setup.");
        default:
            throw std::invalid_argument("BelosLinearSolver received an unknown preconditioner.");
    }

    d_preconditioner_operator = crs_matrix;
    d_preconditioner_kind = options.preconditioner;
    ++d_preconditioner_setup_count;
    if (timing)
    {
        timing->setup_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - setup_start).count();
        ++timing->preconditioner_builds;
    }
    // Belos CG applies this inverse to the residual in its PCG recurrence
    // and applies the original A to search directions. BiCGStab requires
    // right attachment; retaining it also avoids preconditioned norm scaling.
    if (!d_problem.is_null())
    {
        d_problem->setRightPrec(d_preconditioner);
    }
}

/**
 * @brief Creates an IFPACK2 preconditioner.
 *
 * @tparam Pack
 * @tparam Configure
 * @param matrix
 * @param factory_name
 * @param configure_parameters
 * @return Teuchos::RCP<const typename BelosLinearSolver<Pack>::operator_type>
 */
template<TpetraTypePack Pack>
template<class Configure>
Teuchos::RCP<const typename BelosLinearSolver<Pack>::operator_type>
BelosLinearSolver<Pack>::create_ifpack2_preconditioner(const Teuchos::RCP<const matrix_type>& matrix,
    const std::string& factory_name, Configure&& configure_parameters) const
{
    Teuchos::ParameterList parameters;
    std::forward<Configure>(configure_parameters)(parameters);
    auto preconditioner = Ifpack2::Factory::create(factory_name, matrix);
    preconditioner->setParameters(parameters);
    preconditioner->initialize();
    preconditioner->compute();
    if (factory_name == "RILUK" || factory_name == "ILUT")
        return Teuchos::rcp(new Ifpack2TriangularSolveOperator<Pack>(preconditioner));
    return Teuchos::rcp_implicit_cast<const operator_type>(preconditioner);
}

template<TpetraTypePack Pack> void BelosLinearSolver<Pack>::invalidate_preconditioner()
{
    d_preconditioner = Teuchos::null;
    d_preconditioner_operator = Teuchos::null;
    d_preconditioner_kind.reset();
    if (!d_problem.is_null())
    {
        d_problem->setRightPrec(Teuchos::null);
    }
}

} // namespace SimpleFluid
