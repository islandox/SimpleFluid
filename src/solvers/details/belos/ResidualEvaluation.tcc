/** @file ResidualEvaluation.tcc
 * @brief Compute original-operator residuals with optional compensated CRS evaluation.
 */
#include "solvers/BelosLinearSolver.hh"
#include "solvers/ScaledLinearOperator.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <Teuchos_Array.hpp>
#include <Teuchos_BLAS_types.hpp>
#include <Teuchos_CommHelpers.hpp>
#include <Teuchos_RCP.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <type_traits>

namespace SimpleFluid
{

namespace
{
template<class Visit> double accurate_crs_row(double rhs, double operator_scale, Visit visit)
{
    using detail::binary64::Sum;
    bool finite = std::isfinite(rhs) && std::isfinite(operator_scale);
    bool needs_scaling = false;
    Sum residual;
    residual += rhs;
    visit(
        [&](double coefficient, double unknown)
        {
            finite &= std::isfinite(coefficient) && std::isfinite(unknown);
            if (coefficient == 0 || unknown == 0 || operator_scale == 0)
                return;
            const double ax = coefficient * unknown;
            const double scaled_ax = operator_scale * ax;
            if (!std::isnormal(ax) || !std::isnormal(scaled_ax) || std::abs(scaled_ax) < 0x1p-968)
            {
                needs_scaling = true;
                return;
            }
            detail::binary64::append_product(residual, -operator_scale, ax);
            detail::binary64::append_product(residual, -operator_scale, std::fma(coefficient, unknown, -ax));
        });
    if (!finite)
        return std::numeric_limits<double>::quiet_NaN();
    if (!needs_scaling && std::isfinite(residual.value()))
        return residual.value();

    // Keep the triple product in a common binary unit if A*x or its scaled
    // term leaves range. A separate lower range keeps a small b (or small
    // matrix term) available after very large products cancel.
    const auto exponent_of = [](double x) { return x == 0 ? -4096 : std::ilogb(x) + 1; };
    const int scale_exponent = exponent_of(operator_scale);
    int exponent = exponent_of(rhs);
    visit(
        [&](double coefficient, double unknown)
        {
            if (coefficient != 0 && unknown != 0 && operator_scale != 0)
                exponent = std::max(exponent, scale_exponent + exponent_of(coefficient) + exponent_of(unknown));
        });
    residual = {};
    Sum lower;
    const double rhs_scaled = std::scalbn(rhs, -exponent);
    if (std::isnormal(rhs_scaled))
        residual += rhs_scaled;
    else
        lower += rhs;
    visit(
        [&](double coefficient, double unknown)
        {
            if (coefficient == 0 || unknown == 0 || operator_scale == 0)
                return;
            int term_exponent;
            const auto term =
                detail::binary64::normalized_ratio({-operator_scale, coefficient, unknown}, {}, term_exponent);
            const bool separated = term_exponent - exponent < std::numeric_limits<double>::min_exponent;
            for (const double part : term.components())
                if (separated)
                    lower += std::scalbn(part, term_exponent);
                else
                    residual += std::scalbn(part, term_exponent - exponent);
        });
    const auto [high, correction] = residual.components();
    const double raw_high = std::scalbn(high, exponent), raw_correction = std::scalbn(correction, exponent);
    if (std::isfinite(raw_high) && std::isfinite(raw_correction))
    {
        lower += raw_high;
        lower += raw_correction;
    }
    else
        lower += std::scalbn(residual.value(), exponent);
    return lower.value();
}
} // namespace

template<TpetraTypePack Pack>
void BelosLinearSolver<Pack>::report_failed_solve(const multi_vector_type& rhs, const LinearSolverOptions& options,
    LinearResidualScaling residual_scaling, Belos::ReturnType return_status, int iterations) const
{
    Teuchos::Array<magnitude_type> rhs_norms(rhs.getNumVectors());
    Teuchos::Array<magnitude_type> residual_norms(rhs.getNumVectors());
    rhs.norm2(rhs_norms());
    residual_workspace(rhs).norm2(residual_norms());
    if (rhs.getMap()->getComm()->getRank() != 0)
        return;

    std::ostringstream message;
    message.precision(std::numeric_limits<real_t>::max_digits10);
    message << "BelosLinearSolver " << to_string(options.backend) << '/' << to_string(options.preconditioner)
            << " failed explicit residual check: Belos="
            << (return_status == Belos::Converged ? "converged" : "unconverged") << " iterations=" << iterations
            << " tolerance=" << options.tolerance << '\n';
    for (std::size_t column = 0; column < rhs.getNumVectors(); ++column)
    {
        const auto denominator =
            std::max(rhs_norms[column], static_cast<magnitude_type>(residual_scaling.rhs_norm_floor));
        const auto scaled =
            denominator > magnitude_type{} ? residual_norms[column] / denominator : residual_norms[column];
        message << "  RHS " << column << ": norm=" << rhs_norms[column] << " residual=" << residual_norms[column]
                << " scaled=" << scaled << '\n';
    }
    std::cerr << message.str();
}

template<TpetraTypePack Pack>
void BelosLinearSolver<Pack>::validate_residual_scaling(const LinearResidualScaling& residual_scaling)
{
    if (!std::isfinite(residual_scaling.rhs_norm_floor) || residual_scaling.rhs_norm_floor < real_t{})
    {
        throw std::invalid_argument("BelosLinearSolver requires a finite non-negative RHS "
                                    "norm floor.");
    }
}

template<TpetraTypePack Pack>
bool BelosLinearSolver<Pack>::accurate_crs_residual(const Teuchos::RCP<const operator_type>& matrix,
    const multi_vector_type& rhs, const multi_vector_type& solution) const
{
    if constexpr (!std::is_floating_point_v<scalar_type>)
        return false;
    else
    {
        // A scaled CRS wrapper defeats the plain matrix dynamic cast, so
        // unwrap it explicitly: the compensated row loop then runs on the
        // wrapped matrix with the scale applied once per term, matching
        // Tpetra's alpha*(A*x) convention.
        const auto scaled = Teuchos::rcp_dynamic_cast<const detail::ScaledLinearOperator<Pack>>(matrix, false);
        const auto crs =
            scaled.is_null() ? Teuchos::rcp_dynamic_cast<const matrix_type>(matrix) : scaled->scaled_crs_matrix();
        const scalar_type crs_scale = scaled.is_null() ? scalar_type{1} : scaled->crs_scale();
        const auto comm = rhs.getMap()->getComm();
        int local_supported = !crs.is_null() && crs->isFillComplete();
        int supported = 0;
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, 1, &local_supported, &supported);
        if (!supported)
            return false;
        if (!crs->getRowMap()->isSameAs(*rhs.getMap()) || !crs->getRangeMap()->isSameAs(*rhs.getMap()) ||
            !crs->getDomainMap()->isSameAs(*solution.getMap()))
            return false;
        const auto importer = crs->getCrsGraph()->getImporter();
        const int has_importer = !importer.is_null();
        int minimum_importer = 0, maximum_importer = 0;
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, 1, &has_importer, &minimum_importer);
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &has_importer, &maximum_importer);
        if (minimum_importer != maximum_importer)
            return false;
        Teuchos::RCP<multi_vector_type> imported;
        const multi_vector_type* column_solution = &solution;
        if (has_importer)
        {
            imported = Teuchos::rcp(new multi_vector_type(crs->getColMap(), solution.getNumVectors()));
            imported->doImport(solution, *importer, Tpetra::INSERT);
            column_solution = imported.get();
        }
        else if (!crs->getColMap()->isSameAs(*solution.getMap()))
            return false;
        auto& residual = residual_workspace(rhs);
        const auto local = crs->getLocalMatrixHost();
        for (size_t column = 0; column < rhs.getNumVectors(); ++column)
        {
            // Logical-column access also handles nonconstant-stride views.
            const auto x_values = column_solution->getData(column);
            const auto b_values = rhs.getData(column);
            auto r_values = residual.getDataNonConst(column);
            for (size_t row = 0; row < rhs.getLocalLength(); ++row)
            {
                r_values[row] = static_cast<scalar_type>(accurate_crs_row(b_values[row], crs_scale,
                    [&](const auto& add)
                    {
                        for (auto entry = local.graph.row_map(row); entry < local.graph.row_map(row + 1); ++entry)
                            add(local.values(entry), x_values[local.graph.entries(entry)]);
                    }));
            }
        }
        return true;
    }
}

template<TpetraTypePack Pack>
real_t BelosLinearSolver<Pack>::true_relative_residual(const Teuchos::RCP<const operator_type>& matrix,
    const multi_vector_type& rhs, const multi_vector_type& solution, LinearResidualScaling residual_scaling,
    real_t* maximum_rhs_norm) const
{
    validate_residual_scaling(residual_scaling);
    auto& residual = residual_workspace(rhs);
    residual.update(scalar_type{1}, rhs, scalar_type{0});
    matrix->apply(solution, residual, Teuchos::NO_TRANS, scalar_type{-1}, scalar_type{1});

    return residual_relative_norm(rhs, residual_scaling, maximum_rhs_norm);
}

template<TpetraTypePack Pack>
real_t BelosLinearSolver<Pack>::residual_relative_norm(
    const multi_vector_type& rhs, LinearResidualScaling residual_scaling, real_t* maximum_rhs_norm) const
{
    validate_residual_scaling(residual_scaling);
    const auto& residual = residual_workspace(rhs);

    Teuchos::Array<magnitude_type> rhs_norms(rhs.getNumVectors());
    Teuchos::Array<magnitude_type> residual_norms(residual.getNumVectors());
    rhs.norm2(rhs_norms());
    residual.norm2(residual_norms());

    magnitude_type maximum{};
    magnitude_type largest_rhs_norm{};
    for (std::size_t column = 0; column < rhs.getNumVectors(); ++column)
    {
        const auto rhs_norm = rhs_norms[column];
        const auto residual_norm = residual_norms[column];
        if (!std::isfinite(rhs_norm) || !std::isfinite(residual_norm))
        {
            if (maximum_rhs_norm != nullptr)
            {
                *maximum_rhs_norm = std::numeric_limits<real_t>::infinity();
            }
            return std::numeric_limits<real_t>::infinity();
        }
        largest_rhs_norm = std::max(largest_rhs_norm, rhs_norm);
        const auto denominator = std::max(rhs_norm, static_cast<magnitude_type>(residual_scaling.rhs_norm_floor));
        const auto scaled = denominator > magnitude_type{} ? residual_norm / denominator : residual_norm;
        if (!std::isfinite(scaled))
        {
            return std::numeric_limits<real_t>::infinity();
        }
        maximum = std::max(maximum, scaled);
    }
    if (maximum_rhs_norm != nullptr)
    {
        *maximum_rhs_norm = static_cast<real_t>(largest_rhs_norm);
    }
    return static_cast<real_t>(maximum);
}

template<TpetraTypePack Pack>
void BelosLinearSolver<Pack>::prepare_initial_guess(
    const Teuchos::RCP<const operator_type>& matrix, const multi_vector_type& rhs, multi_vector_type& solution) const
{
    auto& residual = residual_workspace(rhs);
    residual.update(scalar_type{1}, rhs, scalar_type{0});
    matrix->apply(solution, residual, Teuchos::NO_TRANS, scalar_type{-1}, scalar_type{1});

    Teuchos::Array<magnitude_type> rhs_norms(rhs.getNumVectors());
    Teuchos::Array<magnitude_type> residual_norms(residual.getNumVectors());
    rhs.norm2(rhs_norms());
    residual.norm2(residual_norms());

    for (std::size_t column = 0; column < rhs.getNumVectors(); ++column)
    {
        if (std::isfinite(residual_norms[column]) && residual_norms[column] <= rhs_norms[column])
        {
            continue;
        }
        auto values = solution.getDataNonConst(column);
        std::fill(values.begin(), values.end(), scalar_type{});
        // The rejected column now has a zero guess, so its residual is b.
        const auto source = rhs.getData(column);
        auto destination = residual.getDataNonConst(column);
        std::copy(source.begin(), source.end(), destination.begin());
    }
}

template<TpetraTypePack Pack>
typename BelosLinearSolver<Pack>::multi_vector_type& BelosLinearSolver<Pack>::residual_workspace(
    const multi_vector_type& rhs) const
{
    if (d_residual_workspace.is_null() || d_residual_workspace->getNumVectors() != rhs.getNumVectors() ||
        !d_residual_workspace->getMap()->isSameAs(*rhs.getMap()))
    {
        d_residual_workspace = Teuchos::rcp(new multi_vector_type(rhs.getMap(), rhs.getNumVectors(), false));
    }
    return *d_residual_workspace;
}

} // namespace SimpleFluid
