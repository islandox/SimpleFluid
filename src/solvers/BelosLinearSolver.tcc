/**
 * @file BelosLinearSolver.tcc
 * @brief Out-of-line template implementations for BelosLinearSolver.
 */
#pragma once

#include "solvers/BelosLinearSolver.hh"
#include "parallel/MapCompatibility.hh"
#include "solvers/DICPreconditioner.hh"
#include "solvers/ScaledLinearOperator.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <BelosBiCGStabSolMgr.hpp>
#include <BelosPseudoBlockCGSolMgr.hpp>
#include <BelosPseudoBlockGmresSolMgr.hpp>
#include <BelosStatusTest.hpp>
#include <Ifpack2_Factory.hpp>
#include <MueLu_CreateTpetraPreconditioner.hpp>
#include <Teuchos_Array.hpp>
#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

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

template<TpetraTypePack Pack>
class CountingLinearOperator final : public Pack::operator_type
{
public:
    using scalar_type = typename Pack::scalar_type;
    using multi_vector_type = typename Pack::multi_vector_type;
    using operator_type = typename Pack::operator_type;
    using map_type = typename Pack::map_type;

    explicit CountingLinearOperator(Teuchos::RCP<const operator_type> target)
        : d_target(std::move(target))
    {
    }

    void set_target(Teuchos::RCP<const operator_type> target)
    {
        d_target = std::move(target);
    }

    Teuchos::RCP<const map_type> getDomainMap() const override
    {
        return d_target->getDomainMap();
    }

    Teuchos::RCP<const map_type> getRangeMap() const override
    {
        return d_target->getRangeMap();
    }

    bool hasTransposeApply() const override
    {
        return d_target->hasTransposeApply();
    }

    void apply(
        const multi_vector_type& input,
        multi_vector_type& output,
        Teuchos::ETransp mode = Teuchos::NO_TRANS,
        scalar_type alpha = Teuchos::ScalarTraits<scalar_type>::one(),
        scalar_type beta = Teuchos::ScalarTraits<scalar_type>::zero()) const override
    {
        ++d_calls;
        const auto width = static_cast<std::size_t>(input.getNumVectors());
        d_column_applies += width;
        d_max_batch_width = std::max(d_max_batch_width, width);
        d_target->apply(input, output, mode, alpha, beta);
    }

    std::size_t calls() const noexcept { return d_calls; }
    std::size_t column_applies() const noexcept { return d_column_applies; }
    std::size_t max_batch_width() const noexcept { return d_max_batch_width; }

private:
    Teuchos::RCP<const operator_type> d_target;
    mutable std::size_t d_calls = 0;
    mutable std::size_t d_column_applies = 0;
    mutable std::size_t d_max_batch_width = 0;
};

double elapsed_seconds(const std::chrono::steady_clock::time_point start) noexcept
{
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
}

/**
 * @brief Observe the first block-Krylov iteration meeting each column's bound.
 *
 * Belos exposes only a manager-wide iteration count. A column that converges
 * early therefore cannot be charged the iterations another column needed.
 * PseudoBlockGMRES has a debug status-test hook that is called once per block
 * iteration; the native residual norms, current linear-system indices, and the
 * pass's local-to-original column map give the scalar-equivalent convergence
 * iteration for every still-active column. The mapped target and bounds are
 * reset for each solve pass, including packed defect-correction passes.
 */
template<TpetraTypePack Pack>
class ColumnIterationRecorder final
    : public Belos::StatusTest<typename Pack::scalar_type,
          typename Pack::multi_vector_type, typename Pack::operator_type>
{
public:
    using scalar_type = typename Pack::scalar_type;
    using multi_vector_type = typename Pack::multi_vector_type;
    using operator_type = typename Pack::operator_type;
    using magnitude_type = typename Teuchos::ScalarTraits<scalar_type>::magnitudeType;
    using iteration_type = Belos::Iteration<scalar_type, multi_vector_type, operator_type>;

    ColumnIterationRecorder(
        std::vector<int>& first_iterations,
        const std::vector<magnitude_type>& convergence_bounds,
        const std::vector<int>& local_to_original_columns)
        : d_first_iterations(first_iterations), d_convergence_bounds(convergence_bounds),
          d_local_to_original_columns(local_to_original_columns)
    {
    }

    Belos::StatusType checkStatus(iteration_type* iteration) override
    {
        if (iteration != nullptr)
        {
            std::vector<magnitude_type> residual_norms;
            (void)iteration->getNativeResiduals(&residual_norms);
            const auto& active = iteration->getProblem().getLSIndex();
            const int iteration_count = iteration->getNumIters();
            const std::size_t count = std::min(residual_norms.size(), active.size());
            for (std::size_t index = 0; index < count; ++index)
            {
                const int local_column = active[index];
                if (local_column < 0
                    || static_cast<std::size_t>(local_column) >= d_local_to_original_columns.size())
                {
                    continue;
                }
                const int column = d_local_to_original_columns[local_column];
                if (column < 0
                    || static_cast<std::size_t>(column) >= d_first_iterations.size()
                    || static_cast<std::size_t>(column) >= d_convergence_bounds.size()
                    || d_first_iterations[column] >= 0)
                {
                    continue;
                }
                const auto norm = residual_norms[index];
                if (std::isfinite(norm) && norm <= d_convergence_bounds[column])
                {
                    d_first_iterations[column] = iteration_count;
                }
            }
        }
        d_status = Belos::Undefined;
        return d_status;
    }

    Belos::StatusType getStatus() const override { return d_status; }

    void reset() override { d_status = Belos::Undefined; }

    void print(std::ostream& os, int = 0) const override
    {
        os << "ColumnIterationRecorder";
    }

private:
    std::vector<int>& d_first_iterations;
    const std::vector<magnitude_type>& d_convergence_bounds;
    const std::vector<int>& d_local_to_original_columns;
    Belos::StatusType d_status = Belos::Undefined;
};

template<TpetraTypePack Pack>
struct BatchedPassResult
{
    std::vector<int> column_iterations;
    std::vector<bool> column_converged;
    std::vector<bool> column_broken_down;
    int batch_iterations = 0;
};

template<TpetraTypePack Pack>
void add_scaled_column(
    typename Pack::multi_vector_type& dst,
    std::size_t dst_col,
    const typename Pack::multi_vector_type& src,
    std::size_t src_col,
    typename Teuchos::ScalarTraits<typename Pack::scalar_type>::magnitudeType scale)
{
    using scalar_type = typename Pack::scalar_type;
    const auto dst_vals = dst.getDataNonConst(dst_col);
    const auto src_vals = src.getData(src_col);
    const auto factor = static_cast<scalar_type>(scale);
    for (std::size_t row = 0; row < dst_vals.size(); ++row)
    {
        dst_vals[row] += factor * src_vals[row];
    }
}

template<TpetraTypePack Pack>
void copy_column(
    typename Pack::multi_vector_type& dst,
    std::size_t dst_col,
    const typename Pack::multi_vector_type& src,
    std::size_t src_col)
{
    const auto src_vals = src.getData(src_col);
    auto dst_vals = dst.getDataNonConst(dst_col);
    std::copy(src_vals.begin(), src_vals.end(), dst_vals.begin());
}

template<TpetraTypePack Pack>
Teuchos::RCP<typename Pack::multi_vector_type> contiguous_active_view(
    const Teuchos::RCP<typename Pack::multi_vector_type>& storage,
    std::size_t active_count)
{
    if (active_count == storage->getNumVectors())
    {
        return storage;
    }
    return storage->subViewNonConst(
        Teuchos::Range1D(0, static_cast<int>(active_count) - 1));
}

template<TpetraTypePack Pack>
BatchedPassResult<Pack> run_batched_pcg_pass(
    const Teuchos::RCP<const typename Pack::operator_type>& op,
    const Teuchos::RCP<const typename Pack::operator_type>& preconditioner,
    const typename Pack::multi_vector_type& pass_r0,
    typename Pack::multi_vector_type& pass_sol,
    const std::vector<typename Teuchos::ScalarTraits<typename Pack::scalar_type>::magnitudeType>& bounds,
    int max_iters)
{
    using scalar_type = typename Pack::scalar_type;
    using multi_vector_type = typename Pack::multi_vector_type;
    using traits = Teuchos::ScalarTraits<scalar_type>;
    using magnitude_type = typename traits::magnitudeType;

    const std::size_t width = pass_r0.getNumVectors();
    BatchedPassResult<Pack> out;
    out.column_iterations.assign(width, 0);
    out.column_converged.assign(width, false);
    out.column_broken_down.assign(width, false);

    if (width == 0 || max_iters <= 0)
    {
        return out;
    }

    const magnitude_type sfmin = std::numeric_limits<magnitude_type>::min();
    Teuchos::Array<magnitude_type> r0_norms(width);
    pass_r0.norm2(r0_norms());

    std::vector<std::size_t> active_orig;
    std::vector<magnitude_type> active_scale;
    std::vector<magnitude_type> active_bound;
    active_orig.reserve(width);
    active_scale.reserve(width);
    active_bound.reserve(width);

    for (std::size_t col = 0; col < width; ++col)
    {
        if (!std::isfinite(r0_norms[col]))
        {
            out.column_broken_down[col] = true;
            continue;
        }
        if (r0_norms[col] <= bounds[col])
        {
            out.column_converged[col] = true;
            continue;
        }
        int exp = 0;
        if constexpr (std::is_floating_point_v<magnitude_type>)
        {
            (void)std::frexp(r0_norms[col], &exp);
        }
        const magnitude_type scale = (std::abs(exp) > 30)
            ? std::ldexp(magnitude_type{1}, exp)
            : magnitude_type{1};
        active_orig.push_back(col);
        active_scale.push_back(scale);
        active_bound.push_back(bounds[col] / scale);
    }

    std::size_t active_count = active_orig.size();
    if (active_count == 0)
    {
        return out;
    }

    const auto map = pass_r0.getMap();
    const std::size_t local_len = pass_r0.getLocalLength();
    const bool has_prec = !preconditioner.is_null();

    auto x_work = Teuchos::rcp(new multi_vector_type(map, active_count, true));
    auto r_work = Teuchos::rcp(new multi_vector_type(map, active_count, false));
    auto p_work = Teuchos::rcp(new multi_vector_type(map, active_count, false));
    auto ap_work = Teuchos::rcp(new multi_vector_type(map, active_count, false));
    Teuchos::RCP<multi_vector_type> z_work = has_prec
        ? Teuchos::rcp(new multi_vector_type(map, active_count, false))
        : r_work;

    for (std::size_t a = 0; a < active_count; ++a)
    {
        const auto src = pass_r0.getData(active_orig[a]);
        auto dst = r_work->getDataNonConst(a);
        const auto inv_scale = scalar_type{1} / static_cast<scalar_type>(active_scale[a]);
        for (std::size_t row = 0; row < local_len; ++row)
        {
            dst[row] = inv_scale * src[row];
        }
    }

    std::vector<scalar_type> rz_old(active_count, scalar_type{});

    auto compact = [&](const std::vector<bool>& keep)
    {
        std::size_t dst = 0;
        for (std::size_t src = 0; src < active_count; ++src)
        {
            if (!keep[src])
            {
                continue;
            }
            if (dst != src)
            {
                copy_column<Pack>(*x_work, dst, *x_work, src);
                copy_column<Pack>(*r_work, dst, *r_work, src);
                copy_column<Pack>(*p_work, dst, *p_work, src);
                active_orig[dst] = active_orig[src];
                active_scale[dst] = active_scale[src];
                active_bound[dst] = active_bound[src];
                rz_old[dst] = rz_old[src];
            }
            ++dst;
        }
        active_count = dst;
    };

    // Initial preconditioned residual z_0 = M^{-1} r_0, p_0 = z_0.
    {
        auto r_act = contiguous_active_view<Pack>(r_work, active_count);
        if (has_prec)
        {
            auto z_act = contiguous_active_view<Pack>(z_work, active_count);
            preconditioner->apply(*r_act, *z_act);
            p_work->assign(*z_act);
            r_act->dot(*z_act, Teuchos::arrayView(rz_old.data(), active_count));
        }
        else
        {
            p_work->assign(*r_act);
            r_act->dot(*r_act, Teuchos::arrayView(rz_old.data(), active_count));
        }

        std::vector<bool> keep(active_count, true);
        bool any_retired = false;
        for (std::size_t a = 0; a < active_count; ++a)
        {
            const auto rz_real = traits::real(rz_old[a]);
            if (!std::isfinite(traits::magnitude(rz_old[a])) || rz_real <= sfmin)
            {
                out.column_broken_down[active_orig[a]] = true;
                keep[a] = false;
                any_retired = true;
            }
        }
        if (any_retired)
        {
            compact(keep);
        }
    }

    int iter = 0;
    std::vector<scalar_type> pAp;
    std::vector<scalar_type> rz_new;
    Teuchos::Array<magnitude_type> r_norms;
    std::vector<scalar_type> alpha_vec;

    while (active_count > 0 && iter < max_iters)
    {
        ++iter;
        auto p_act = contiguous_active_view<Pack>(p_work, active_count);
        auto ap_act = contiguous_active_view<Pack>(ap_work, active_count);
        op->apply(*p_act, *ap_act);

        pAp.resize(active_count);
        p_act->dot(*ap_act, Teuchos::arrayView(pAp.data(), active_count));

        alpha_vec.resize(active_count);
        std::vector<bool> keep(active_count, true);
        bool any_retired = false;
        for (std::size_t a = 0; a < active_count; ++a)
        {
            const auto pAp_real = traits::real(pAp[a]);
            if (!std::isfinite(traits::magnitude(pAp[a])) || pAp_real <= sfmin)
            {
                add_scaled_column<Pack>(pass_sol, active_orig[a], *x_work, a, active_scale[a]);
                out.column_iterations[active_orig[a]] = iter;
                out.column_broken_down[active_orig[a]] = true;
                keep[a] = false;
                any_retired = true;
                continue;
            }
            const scalar_type alpha = rz_old[a] / pAp[a];
            if (!std::isfinite(traits::magnitude(alpha)))
            {
                add_scaled_column<Pack>(pass_sol, active_orig[a], *x_work, a, active_scale[a]);
                out.column_iterations[active_orig[a]] = iter;
                out.column_broken_down[active_orig[a]] = true;
                keep[a] = false;
                any_retired = true;
                continue;
            }
            alpha_vec[a] = alpha;
        }
        if (any_retired)
        {
            // Keep alpha_vec aligned with compacted columns when partial breakdown occurs.
            std::size_t dst = 0;
            for (std::size_t src = 0; src < active_count; ++src)
            {
                if (!keep[src])
                {
                    continue;
                }
                if (dst != src)
                {
                    copy_column<Pack>(*x_work, dst, *x_work, src);
                    copy_column<Pack>(*r_work, dst, *r_work, src);
                    copy_column<Pack>(*p_work, dst, *p_work, src);
                    copy_column<Pack>(*ap_work, dst, *ap_work, src);
                    active_orig[dst] = active_orig[src];
                    active_scale[dst] = active_scale[src];
                    active_bound[dst] = active_bound[src];
                    rz_old[dst] = rz_old[src];
                    alpha_vec[dst] = alpha_vec[src];
                }
                ++dst;
            }
            active_count = dst;
            if (active_count == 0)
            {
                break;
            }
        }

        for (std::size_t a = 0; a < active_count; ++a)
        {
            const scalar_type alpha = alpha_vec[a];
            auto x_vals = x_work->getDataNonConst(a);
            const auto p_vals = p_work->getData(a);
            auto r_vals = r_work->getDataNonConst(a);
            const auto ap_vals = ap_work->getData(a);
            for (std::size_t row = 0; row < local_len; ++row)
            {
                x_vals[row] += alpha * p_vals[row];
                r_vals[row] -= alpha * ap_vals[row];
            }
        }

        // Check residual norms immediately before preconditioning and <r, z>
        // so exact/converged columns and the final iteration do no wasted work.
        auto r_act = contiguous_active_view<Pack>(r_work, active_count);
        r_norms.resize(active_count);
        r_act->norm2(r_norms());

        keep.assign(active_count, true);
        any_retired = false;
        for (std::size_t a = 0; a < active_count; ++a)
        {
            if (!std::isfinite(r_norms[a]))
            {
                add_scaled_column<Pack>(pass_sol, active_orig[a], *x_work, a, active_scale[a]);
                out.column_iterations[active_orig[a]] = iter;
                out.column_broken_down[active_orig[a]] = true;
                keep[a] = false;
                any_retired = true;
            }
            else if (r_norms[a] <= active_bound[a])
            {
                add_scaled_column<Pack>(pass_sol, active_orig[a], *x_work, a, active_scale[a]);
                out.column_iterations[active_orig[a]] = iter;
                out.column_converged[active_orig[a]] = true;
                keep[a] = false;
                any_retired = true;
            }
        }
        if (any_retired)
        {
            compact(keep);
            if (active_count == 0)
            {
                break;
            }
        }

        if (iter >= max_iters)
        {
            for (std::size_t a = 0; a < active_count; ++a)
            {
                add_scaled_column<Pack>(pass_sol, active_orig[a], *x_work, a, active_scale[a]);
                out.column_iterations[active_orig[a]] = iter;
            }
            active_count = 0;
            break;
        }

        auto r_next = contiguous_active_view<Pack>(r_work, active_count);
        rz_new.resize(active_count);
        if (has_prec)
        {
            auto z_act = contiguous_active_view<Pack>(z_work, active_count);
            preconditioner->apply(*r_next, *z_act);
            r_next->dot(*z_act, Teuchos::arrayView(rz_new.data(), active_count));
        }
        else
        {
            r_next->dot(*r_next, Teuchos::arrayView(rz_new.data(), active_count));
        }

        keep.assign(active_count, true);
        any_retired = false;
        for (std::size_t a = 0; a < active_count; ++a)
        {
            const auto rz_real = traits::real(rz_new[a]);
            if (!std::isfinite(traits::magnitude(rz_new[a])) || rz_real < magnitude_type{})
            {
                add_scaled_column<Pack>(pass_sol, active_orig[a], *x_work, a, active_scale[a]);
                out.column_iterations[active_orig[a]] = iter;
                out.column_broken_down[active_orig[a]] = true;
                keep[a] = false;
                any_retired = true;
                continue;
            }
            if (rz_real <= sfmin)
            {
                add_scaled_column<Pack>(pass_sol, active_orig[a], *x_work, a, active_scale[a]);
                out.column_iterations[active_orig[a]] = iter;
                out.column_broken_down[active_orig[a]] = true;
                keep[a] = false;
                any_retired = true;
                continue;
            }
            const scalar_type beta = rz_new[a] / rz_old[a];
            if (!std::isfinite(traits::magnitude(beta)))
            {
                add_scaled_column<Pack>(pass_sol, active_orig[a], *x_work, a, active_scale[a]);
                out.column_iterations[active_orig[a]] = iter;
                out.column_broken_down[active_orig[a]] = true;
                keep[a] = false;
                any_retired = true;
                continue;
            }
            const auto z_vals = z_work->getData(a);
            auto p_vals = p_work->getDataNonConst(a);
            for (std::size_t row = 0; row < local_len; ++row)
            {
                p_vals[row] = z_vals[row] + beta * p_vals[row];
            }
            rz_old[a] = rz_new[a];
        }
        if (any_retired)
        {
            compact(keep);
        }
    }

    out.batch_iterations = iter;
    return out;
}

template<TpetraTypePack Pack>
BatchedPassResult<Pack> run_batched_bicgstab_pass(
    const Teuchos::RCP<const typename Pack::operator_type>& op,
    const Teuchos::RCP<const typename Pack::operator_type>& preconditioner,
    const typename Pack::multi_vector_type& pass_r0,
    typename Pack::multi_vector_type& pass_sol,
    const std::vector<typename Teuchos::ScalarTraits<typename Pack::scalar_type>::magnitudeType>& bounds,
    int max_iters)
{
    using scalar_type = typename Pack::scalar_type;
    using multi_vector_type = typename Pack::multi_vector_type;
    using traits = Teuchos::ScalarTraits<scalar_type>;
    using magnitude_type = typename traits::magnitudeType;

    const std::size_t width = pass_r0.getNumVectors();
    BatchedPassResult<Pack> out;
    out.column_iterations.assign(width, 0);
    out.column_converged.assign(width, false);
    out.column_broken_down.assign(width, false);

    if (width == 0 || max_iters <= 0)
    {
        return out;
    }

    const magnitude_type sfmin = std::numeric_limits<magnitude_type>::min();
    const magnitude_type eps = std::numeric_limits<magnitude_type>::epsilon();
    Teuchos::Array<magnitude_type> r0_norms(width);
    pass_r0.norm2(r0_norms());

    std::vector<std::size_t> active_orig;
    std::vector<magnitude_type> active_scale;
    std::vector<magnitude_type> active_bound;
    std::vector<magnitude_type> r_norms_cur;
    active_orig.reserve(width);
    active_scale.reserve(width);
    active_bound.reserve(width);
    r_norms_cur.reserve(width);

    for (std::size_t col = 0; col < width; ++col)
    {
        if (!std::isfinite(r0_norms[col]))
        {
            out.column_broken_down[col] = true;
            continue;
        }
        if (r0_norms[col] <= bounds[col])
        {
            out.column_converged[col] = true;
            continue;
        }
        int exp = 0;
        if constexpr (std::is_floating_point_v<magnitude_type>)
        {
            (void)std::frexp(r0_norms[col], &exp);
        }
        const magnitude_type scale = (std::abs(exp) > 30)
            ? std::ldexp(magnitude_type{1}, exp)
            : magnitude_type{1};
        active_orig.push_back(col);
        active_scale.push_back(scale);
        active_bound.push_back(bounds[col] / scale);
        r_norms_cur.push_back(r0_norms[col] / scale);
    }

    std::size_t active_count = active_orig.size();
    if (active_count == 0)
    {
        return out;
    }

    const auto map = pass_r0.getMap();
    const std::size_t local_len = pass_r0.getLocalLength();
    const bool has_prec = !preconditioner.is_null();

    auto x_work = Teuchos::rcp(new multi_vector_type(map, active_count, true));
    auto r_work = Teuchos::rcp(new multi_vector_type(map, active_count, false));
    auto rhat_work = Teuchos::rcp(new multi_vector_type(map, active_count, false));
    auto p_work = Teuchos::rcp(new multi_vector_type(map, active_count, true));
    auto v_work = Teuchos::rcp(new multi_vector_type(map, active_count, true));
    auto s_work = Teuchos::rcp(new multi_vector_type(map, active_count, false));
    auto t_work = Teuchos::rcp(new multi_vector_type(map, active_count, false));
    Teuchos::RCP<multi_vector_type> y_work = has_prec
        ? Teuchos::rcp(new multi_vector_type(map, active_count, false))
        : p_work;
    Teuchos::RCP<multi_vector_type> z_work = has_prec
        ? Teuchos::rcp(new multi_vector_type(map, active_count, false))
        : s_work;

    for (std::size_t a = 0; a < active_count; ++a)
    {
        const auto src = pass_r0.getData(active_orig[a]);
        auto r_dst = r_work->getDataNonConst(a);
        auto rhat_dst = rhat_work->getDataNonConst(a);
        const scalar_type inv_scale = scalar_type{1} / static_cast<scalar_type>(active_scale[a]);
        const scalar_type inv_rhat = scalar_type{1} / static_cast<scalar_type>(r_norms_cur[a]);
        for (std::size_t row = 0; row < local_len; ++row)
        {
            const scalar_type r_scaled = inv_scale * src[row];
            r_dst[row] = r_scaled;
            rhat_dst[row] = inv_rhat * r_scaled;
        }
    }

    std::vector<scalar_type> rho_old(active_count, scalar_type{1});
    std::vector<scalar_type> alpha_vec(active_count, scalar_type{1});
    std::vector<scalar_type> omega_vec(active_count, scalar_type{1});

    auto compact_full = [&](
        const std::vector<bool>& keep,
        std::vector<scalar_type>* extra1 = nullptr,
        std::vector<scalar_type>* extra2 = nullptr,
        bool carry_y = false,
        bool carry_s = false)
    {
        std::size_t dst = 0;
        for (std::size_t src = 0; src < active_count; ++src)
        {
            if (!keep[src])
            {
                continue;
            }
            if (dst != src)
            {
                copy_column<Pack>(*x_work, dst, *x_work, src);
                copy_column<Pack>(*r_work, dst, *r_work, src);
                copy_column<Pack>(*rhat_work, dst, *rhat_work, src);
                copy_column<Pack>(*p_work, dst, *p_work, src);
                copy_column<Pack>(*v_work, dst, *v_work, src);
                if (carry_y && has_prec)
                {
                    copy_column<Pack>(*y_work, dst, *y_work, src);
                }
                if (carry_s)
                {
                    copy_column<Pack>(*s_work, dst, *s_work, src);
                }
                active_orig[dst] = active_orig[src];
                active_scale[dst] = active_scale[src];
                active_bound[dst] = active_bound[src];
                r_norms_cur[dst] = r_norms_cur[src];
                rho_old[dst] = rho_old[src];
                alpha_vec[dst] = alpha_vec[src];
                omega_vec[dst] = omega_vec[src];
                if (extra1 != nullptr)
                {
                    (*extra1)[dst] = (*extra1)[src];
                }
                if (extra2 != nullptr)
                {
                    (*extra2)[dst] = (*extra2)[src];
                }
            }
            ++dst;
        }
        active_count = dst;
    };

    int iter = 0;
    std::vector<scalar_type> rho_new;
    std::vector<scalar_type> beta_vec;
    std::vector<scalar_type> rhatV;
    std::vector<scalar_type> tT;
    std::vector<scalar_type> tS;
    Teuchos::Array<magnitude_type> v_norms;
    Teuchos::Array<magnitude_type> s_norms;
    Teuchos::Array<magnitude_type> next_r_norms;
    std::vector<bool> omega_stagnated;

    while (active_count > 0 && iter < max_iters)
    {
        ++iter;
        auto r_act = contiguous_active_view<Pack>(r_work, active_count);
        auto rhat_act = contiguous_active_view<Pack>(rhat_work, active_count);

        rho_new.resize(active_count);
        r_act->dot(*rhat_act, Teuchos::arrayView(rho_new.data(), active_count));

        beta_vec.resize(active_count);
        std::vector<bool> keep(active_count, true);
        bool any_retired = false;
        for (std::size_t a = 0; a < active_count; ++a)
        {
            const auto rho_mag = traits::magnitude(rho_new[a]);
            const auto rho_floor = std::max(sfmin, eps * eps * r_norms_cur[a]);
            if (!std::isfinite(rho_mag) || rho_mag <= rho_floor
                || !std::isfinite(traits::magnitude(rho_old[a]))
                || traits::magnitude(rho_old[a]) <= sfmin
                || !std::isfinite(traits::magnitude(omega_vec[a]))
                || traits::magnitude(omega_vec[a]) <= sfmin)
            {
                add_scaled_column<Pack>(pass_sol, active_orig[a], *x_work, a, active_scale[a]);
                out.column_iterations[active_orig[a]] = iter;
                out.column_broken_down[active_orig[a]] = true;
                keep[a] = false;
                any_retired = true;
                continue;
            }
            const scalar_type beta = (rho_new[a] / rho_old[a]) * (alpha_vec[a] / omega_vec[a]);
            if (!std::isfinite(traits::magnitude(beta)))
            {
                add_scaled_column<Pack>(pass_sol, active_orig[a], *x_work, a, active_scale[a]);
                out.column_iterations[active_orig[a]] = iter;
                out.column_broken_down[active_orig[a]] = true;
                keep[a] = false;
                any_retired = true;
                continue;
            }
            beta_vec[a] = beta;
        }
        if (any_retired)
        {
            compact_full(keep, &rho_new, &beta_vec, false, false);
            if (active_count == 0)
            {
                break;
            }
        }

        for (std::size_t a = 0; a < active_count; ++a)
        {
            const scalar_type beta = beta_vec[a];
            const scalar_type omega = omega_vec[a];
            const auto r_vals = r_work->getData(a);
            auto p_vals = p_work->getDataNonConst(a);
            const auto v_vals = v_work->getData(a);
            for (std::size_t row = 0; row < local_len; ++row)
            {
                p_vals[row] = r_vals[row] + beta * (p_vals[row] - omega * v_vals[row]);
            }
        }

        auto p_act = contiguous_active_view<Pack>(p_work, active_count);
        auto v_act = contiguous_active_view<Pack>(v_work, active_count);
        if (has_prec)
        {
            auto y_act = contiguous_active_view<Pack>(y_work, active_count);
            preconditioner->apply(*p_act, *y_act);
            op->apply(*y_act, *v_act);
        }
        else
        {
            op->apply(*p_act, *v_act);
        }

        auto rhat_after_p = contiguous_active_view<Pack>(rhat_work, active_count);
        rhatV.resize(active_count);
        v_norms.resize(active_count);
        v_act->dot(*rhat_after_p, Teuchos::arrayView(rhatV.data(), active_count));
        v_act->norm2(v_norms());

        keep.assign(active_count, true);
        any_retired = false;
        for (std::size_t a = 0; a < active_count; ++a)
        {
            const auto rv_mag = traits::magnitude(rhatV[a]);
            const auto rv_floor = std::max(sfmin, eps * eps * v_norms[a]);
            if (!std::isfinite(rv_mag) || !std::isfinite(v_norms[a]) || rv_mag <= rv_floor)
            {
                add_scaled_column<Pack>(pass_sol, active_orig[a], *x_work, a, active_scale[a]);
                out.column_iterations[active_orig[a]] = iter;
                out.column_broken_down[active_orig[a]] = true;
                keep[a] = false;
                any_retired = true;
                continue;
            }
            const scalar_type alpha = rho_new[a] / rhatV[a];
            if (!std::isfinite(traits::magnitude(alpha)))
            {
                add_scaled_column<Pack>(pass_sol, active_orig[a], *x_work, a, active_scale[a]);
                out.column_iterations[active_orig[a]] = iter;
                out.column_broken_down[active_orig[a]] = true;
                keep[a] = false;
                any_retired = true;
                continue;
            }
            alpha_vec[a] = alpha;
        }
        if (any_retired)
        {
            compact_full(keep, &rho_new, nullptr, true, false);
            if (active_count == 0)
            {
                break;
            }
        }

        for (std::size_t a = 0; a < active_count; ++a)
        {
            const scalar_type alpha = alpha_vec[a];
            const auto r_vals = r_work->getData(a);
            const auto v_vals = v_work->getData(a);
            auto s_vals = s_work->getDataNonConst(a);
            for (std::size_t row = 0; row < local_len; ++row)
            {
                s_vals[row] = r_vals[row] - alpha * v_vals[row];
            }
        }

        // Half-step convergence check before applying preconditioner / A to s.
        auto s_act = contiguous_active_view<Pack>(s_work, active_count);
        s_norms.resize(active_count);
        s_act->norm2(s_norms());

        keep.assign(active_count, true);
        any_retired = false;
        for (std::size_t a = 0; a < active_count; ++a)
        {
            if (!std::isfinite(s_norms[a]))
            {
                add_scaled_column<Pack>(pass_sol, active_orig[a], *x_work, a, active_scale[a]);
                out.column_iterations[active_orig[a]] = iter;
                out.column_broken_down[active_orig[a]] = true;
                keep[a] = false;
                any_retired = true;
            }
            else if (s_norms[a] <= active_bound[a])
            {
                const scalar_type alpha = alpha_vec[a];
                auto x_vals = x_work->getDataNonConst(a);
                const auto y_vals = y_work->getData(a);
                for (std::size_t row = 0; row < local_len; ++row)
                {
                    x_vals[row] += alpha * y_vals[row];
                }
                add_scaled_column<Pack>(pass_sol, active_orig[a], *x_work, a, active_scale[a]);
                out.column_iterations[active_orig[a]] = iter;
                out.column_converged[active_orig[a]] = true;
                keep[a] = false;
                any_retired = true;
            }
        }
        if (any_retired)
        {
            std::size_t dst = 0;
            for (std::size_t src = 0; src < active_count; ++src)
            {
                if (keep[src])
                {
                    s_norms[dst++] = s_norms[src];
                }
            }
            compact_full(keep, &rho_new, nullptr, true, true);
            if (active_count == 0)
            {
                break;
            }
        }

        auto s_surv = contiguous_active_view<Pack>(s_work, active_count);
        auto t_act = contiguous_active_view<Pack>(t_work, active_count);
        if (has_prec)
        {
            auto z_act = contiguous_active_view<Pack>(z_work, active_count);
            preconditioner->apply(*s_surv, *z_act);
            op->apply(*z_act, *t_act);
        }
        else
        {
            op->apply(*s_surv, *t_act);
        }

        tT.resize(active_count);
        tS.resize(active_count);
        t_act->dot(*t_act, Teuchos::arrayView(tT.data(), active_count));
        s_surv->dot(*t_act, Teuchos::arrayView(tS.data(), active_count));

        keep.assign(active_count, true);
        any_retired = false;
        next_r_norms.resize(active_count);
        omega_stagnated.assign(active_count, false);
        for (std::size_t a = 0; a < active_count; ++a)
        {
            const auto tT_mag = traits::magnitude(tT[a]);
            const auto tS_mag = traits::magnitude(tS[a]);
            // (t,t) is the omega denominator, not an absolute scale: a tiny but
            // well-resolved t is valid for a correspondingly tiny operator.
            // Only underflow or non-finite values are true breakdowns; relative
            // stagnation is handled below via tS_floor/omega checks.
            if (!std::isfinite(tT_mag) || !std::isfinite(tS_mag) || tT_mag <= sfmin)
            {
                add_scaled_column<Pack>(pass_sol, active_orig[a], *x_work, a, active_scale[a]);
                out.column_iterations[active_orig[a]] = iter;
                out.column_broken_down[active_orig[a]] = true;
                keep[a] = false;
                any_retired = true;
                continue;
            }
            const scalar_type omega = tS[a] / tT[a];
            const auto omega_mag = traits::magnitude(omega);
            if (!std::isfinite(omega_mag))
            {
                add_scaled_column<Pack>(pass_sol, active_orig[a], *x_work, a, active_scale[a]);
                out.column_iterations[active_orig[a]] = iter;
                out.column_broken_down[active_orig[a]] = true;
                keep[a] = false;
                any_retired = true;
                continue;
            }
            const auto tS_floor = std::max(sfmin, eps * eps * s_norms[a] * std::sqrt(tT_mag));
            omega_stagnated[a] = (omega_mag <= sfmin) || (tS_mag <= tS_floor);
            omega_vec[a] = omega;
            const scalar_type alpha = alpha_vec[a];
            auto x_vals = x_work->getDataNonConst(a);
            const auto y_vals = y_work->getData(a);
            const auto z_vals = z_work->getData(a);
            const auto s_vals = s_work->getData(a);
            const auto t_vals = t_work->getData(a);
            auto r_vals = r_work->getDataNonConst(a);
            for (std::size_t row = 0; row < local_len; ++row)
            {
                x_vals[row] += alpha * y_vals[row] + omega * z_vals[row];
                r_vals[row] = s_vals[row] - omega * t_vals[row];
            }
            rho_old[a] = rho_new[a];
        }
        if (any_retired)
        {
            std::size_t dst = 0;
            for (std::size_t src = 0; src < active_count; ++src)
            {
                if (keep[src])
                {
                    omega_stagnated[dst++] = omega_stagnated[src];
                }
            }
            compact_full(keep, nullptr, nullptr, false, false);
            if (active_count == 0)
            {
                break;
            }
        }

        auto r_end = contiguous_active_view<Pack>(r_work, active_count);
        next_r_norms.resize(active_count);
        r_end->norm2(next_r_norms());

        keep.assign(active_count, true);
        any_retired = false;
        for (std::size_t a = 0; a < active_count; ++a)
        {
            r_norms_cur[a] = next_r_norms[a];
            if (!std::isfinite(next_r_norms[a]))
            {
                add_scaled_column<Pack>(pass_sol, active_orig[a], *x_work, a, active_scale[a]);
                out.column_iterations[active_orig[a]] = iter;
                out.column_broken_down[active_orig[a]] = true;
                keep[a] = false;
                any_retired = true;
            }
            else if (next_r_norms[a] <= active_bound[a])
            {
                add_scaled_column<Pack>(pass_sol, active_orig[a], *x_work, a, active_scale[a]);
                out.column_iterations[active_orig[a]] = iter;
                out.column_converged[active_orig[a]] = true;
                keep[a] = false;
                any_retired = true;
            }
            else if (omega_stagnated[a])
            {
                // Stagnation (omega ~ 0 relative to column scale): solution was updated cleanly, cannot divide next beta by omega.
                add_scaled_column<Pack>(pass_sol, active_orig[a], *x_work, a, active_scale[a]);
                out.column_iterations[active_orig[a]] = iter;
                out.column_broken_down[active_orig[a]] = true;
                keep[a] = false;
                any_retired = true;
            }
            else if (iter >= max_iters)
            {
                add_scaled_column<Pack>(pass_sol, active_orig[a], *x_work, a, active_scale[a]);
                out.column_iterations[active_orig[a]] = iter;
                keep[a] = false;
                any_retired = true;
            }
        }
        if (any_retired)
        {
            compact_full(keep, nullptr, nullptr, false, false);
        }
    }

    out.batch_iterations = iter;
    return out;
}

// Complete local validation and scratch allocation before checking rank agreement.
// No caller may zero a column, invalidate a preconditioner or start Krylov until this returns.
template<class Prepare>
void prepare_collective_solve(const Teuchos::Comm<int>& comm, std::size_t columns, const MultiRhsSolveOptions& options,
    bool zero_initial_guess, bool separate_preconditioner, Prepare prepare)
{
    if (comm.getSize() == 1)
    {
        prepare();
        return;
    }

    std::vector<real_t> local, global;
    std::exception_ptr error;
    try
    {
        prepare();
        const auto& solver = options.solver;
        const auto floor = options.default_residual_scaling.rhs_norm_floor;
        // Pair each finite control with its negative to obtain both extrema in one reduction.
        // Integer controls are exactly representable in real_t.
        const auto record = [&](real_t value)
        {
            local.push_back(value);
            local.push_back(-value);
        };
        constexpr std::size_t header_size = 12, column_size = 4;
        if (columns > (std::numeric_limits<int>::max() / 2 - header_size) / column_size)
            throw std::invalid_argument("BelosLinearSolver column controls exceed the collective count range.");
        local.reserve(2 * (header_size + column_size * columns));
        record(solver.max_iterations);
        record(solver.tolerance);
        record(solver.absolute_tolerance);
        record(floor);
        record(static_cast<int>(solver.backend));
        record(static_cast<int>(solver.preconditioner));
        record(solver.reuse_preconditioner);
        record(separate_preconditioner);
        record(zero_initial_guess);
        record(solver.max_batch_width);
        record(static_cast<int>(solver.multi_rhs_policy));
        record(!options.active_columns.empty());
        for (std::size_t c = 0; c < columns; ++c)
        {
            const auto policy = options.column_policies.empty() ? ColumnResidualPolicy{} : options.column_policies[c];
            record(options.active_columns.empty() || options.active_columns[c]);
            record(policy.tolerance.value_or(solver.tolerance));
            record(policy.absolute_tolerance.value_or(solver.absolute_tolerance));
            record(policy.rhs_norm_floor.value_or(floor));
        }
        global.resize(local.size());
    }
    catch (...)
    {
        error = std::current_exception();
    }

    // Each column contributes the same number of entries. Zero indicates a local failure.
    const int count = error ? 0 : static_cast<int>(local.size());
    const std::array<int, 2> size_bounds{count, -count};
    std::array<int, 2> agreed{};
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 2, size_bounds.data(), agreed.data());
    if (error)
        std::rethrow_exception(error);
    if (agreed[1] == 0)
        throw std::invalid_argument("BelosLinearSolver input validation failed on another rank.");
    if (agreed[0] != -agreed[1])
        throw std::invalid_argument("BelosLinearSolver requires the same RHS count on every rank.");

    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, count, local.data(), global.data());
    for (std::size_t i = 0; i < global.size(); i += 2)
        if (global[i] != -global[i + 1])
            throw std::invalid_argument(
                "BelosLinearSolver requires matching solve controls, masks and column residual policies across ranks.");
}

} // namespace

/**
* @brief  Solve a linear system with the configured Belos solver and preconditioner.
* @param matrix Tpetra operator for the linear system.
* @param rhs Right-hand side vector.
* @param solution On input, initial guess; on output, the computed solution.
* @param options Linear solver and preconditioner controls.
* @param residual_scaling Optional component scaling for residual checks.
* @param zero_initial_guess If true, replace the initial guess with zero before solving.
* @param preconditioning_matrix Optional CRS matrix used to build the preconditioner.
* @return Convergence flag, iteration count, and achieved tolerance.
* @throws std::invalid_argument If solver options are invalid or a matrix-based
*  preconditioner is requested for a non-CRS operator.
*/
template <TpetraTypePack Pack>
LinearSolveStatistics BelosLinearSolver<Pack>::solve_impl(
        const Teuchos::RCP<const operator_type>& matrix,
        const multi_vector_type& rhs,
        multi_vector_type& solution,
        const LinearSolverOptions& options,
        LinearResidualScaling residual_scaling,
        bool zero_initial_guess,
        const Teuchos::RCP<const matrix_type>& preconditioning_matrix)
{
    return solve_multi_rhs_impl(
        matrix,
        rhs,
        solution,
        MultiRhsSolveOptions{options, residual_scaling, {}, {}},
        zero_initial_guess,
        preconditioning_matrix);
}

template <TpetraTypePack Pack>
LinearSolveStatistics BelosLinearSolver<Pack>::solve_multi_rhs_impl(
        const Teuchos::RCP<const operator_type>& matrix,
        const multi_vector_type& rhs,
        multi_vector_type& solution,
        const MultiRhsSolveOptions& options,
        bool zero_initial_guess,
        const Teuchos::RCP<const matrix_type>& preconditioning_matrix)
{
    const auto comm = rhs.getMap()->getComm();
    const std::size_t num_cols = rhs.getNumVectors();
    const auto& controls = options.solver;
    const bool separate_preconditioner =
        !preconditioning_matrix.is_null() && controls.preconditioner != LinearPreconditioner::None;
    std::vector<std::size_t> active_indices;
    std::vector<ColumnLinearSolveStatistics> all_column_stats;
    const auto prepare = [&]
    {
        validate_options(controls);
        validate_residual_scaling(options.default_residual_scaling);
        if (matrix.is_null())
            throw std::invalid_argument("BelosLinearSolver requires a non-null operator.");
        if (num_cols == 0)
            throw std::invalid_argument("BelosLinearSolver requires at least one RHS column.");
        // Map::isSameAs can communicate, even when a peer has already found a local error.
        const auto domain = matrix->getDomainMap();
        const auto range = matrix->getRangeMap();
        if (num_cols != solution.getNumVectors() || !detail::locally_same_maps(domain, solution.getMap()) ||
            !detail::locally_same_maps(range, rhs.getMap()))
            throw std::invalid_argument(
                "BelosLinearSolver requires matching operator maps and RHS/solution vector counts.");
        if (separate_preconditioner &&
            (!detail::locally_same_maps(preconditioning_matrix->getDomainMap(), domain) ||
                !detail::locally_same_maps(preconditioning_matrix->getRangeMap(), range)))
            throw std::invalid_argument("BelosLinearSolver requires matching operator and preconditioning maps.");
        if (!options.active_columns.empty() && options.active_columns.size() != num_cols)
            throw std::invalid_argument(
                "BelosLinearSolver requires active_columns to be empty or match RHS column count.");
        if (!options.column_policies.empty() && options.column_policies.size() != num_cols)
            throw std::invalid_argument(
                "BelosLinearSolver requires column_policies to be empty or match RHS column count.");
        for (const auto& policy : options.column_policies)
        {
            if (policy.tolerance && (!std::isfinite(*policy.tolerance) || *policy.tolerance <= real_t{}))
                throw std::invalid_argument("BelosLinearSolver requires positive finite per-column tolerance.");
            if (policy.absolute_tolerance &&
                (!std::isfinite(*policy.absolute_tolerance) || *policy.absolute_tolerance < real_t{}))
                throw std::invalid_argument(
                    "BelosLinearSolver requires non-negative finite per-column absolute tolerance.");
            if (policy.rhs_norm_floor && (!std::isfinite(*policy.rhs_norm_floor) || *policy.rhs_norm_floor < real_t{}))
                throw std::invalid_argument(
                    "BelosLinearSolver requires non-negative finite per-column RHS norm floor.");
        }

        active_indices.reserve(num_cols);
        all_column_stats.resize(num_cols);
    };
    prepare_collective_solve(*comm, num_cols, options, zero_initial_guess, separate_preconditioner, prepare);

    for (std::size_t c = 0; c < num_cols; ++c)
    {
        const bool active = options.active_columns.empty() || options.active_columns[c];
        if (active)
        {
            active_indices.push_back(c);
        }
        else
        {
            auto sol_col = solution.getDataNonConst(c);
            std::fill(sol_col.begin(), sol_col.end(), scalar_type{});
            all_column_stats[c] = ColumnLinearSolveStatistics{
                true, true, real_t{}, real_t{}, real_t{}, 0};
        }
    }

    if (!options.solver.reuse_preconditioner)
    {
        invalidate_preconditioner();
    }

    if (active_indices.empty())
    {
        LinearSolveStatistics skipped;
        skipped.converged = true;
        const bool forced_serial =
            num_cols > 1
            && (options.solver.multi_rhs_policy == MultiRhsExecutionPolicy::ColumnSerial
                || options.solver.max_batch_width == 1);
        skipped.execution_mode = forced_serial
            ? MultiRhsExecutionMode::ColumnSerial
            : MultiRhsExecutionMode::SingleRhs;
        skipped.column_statistics = std::move(all_column_stats);
        return skipped;
    }

    if (num_cols > 1
        && options.solver.multi_rhs_policy == MultiRhsExecutionPolicy::ColumnSerial)
    {
        return solve_column_serial(
            matrix, rhs, solution, options.solver, options.default_residual_scaling,
            options.column_policies, active_indices, zero_initial_guess,
            preconditioning_matrix);
    }

    const std::size_t active_count = active_indices.size();
    const std::size_t chunk_width = options.solver.max_batch_width > 0
        ? std::min(active_count, static_cast<std::size_t>(options.solver.max_batch_width))
        : active_count;

    const bool use_native_batched =
        num_cols > 1
        && (options.solver.backend == LinearSolverBackend::Cg
            || options.solver.backend == LinearSolverBackend::BiCGStab)
        && options.solver.max_batch_width != 1;

    auto dispatch_contiguous_chunk = [&](
        const multi_vector_type& chunk_rhs,
        multi_vector_type& chunk_sol,
        const LinearSolverOptions& chunk_opts,
        const std::vector<ColumnResidualPolicy>& chunk_pols)
    {
        if (use_native_batched)
        {
            return solve_batched_native_impl(
                matrix, chunk_rhs, chunk_sol, chunk_opts,
                options.default_residual_scaling, chunk_pols,
                zero_initial_guess, preconditioning_matrix);
        }
        return solve_contiguous_batch(
            matrix, chunk_rhs, chunk_sol, chunk_opts,
            options.default_residual_scaling, chunk_pols,
            zero_initial_guess, preconditioning_matrix);
    };

    if (active_count == num_cols && chunk_width == num_cols)
    {
        auto stats = dispatch_contiguous_chunk(
            rhs, solution, options.solver, options.column_policies);
        if (num_cols == 1)
        {
            stats.execution_mode = MultiRhsExecutionMode::SingleRhs;
        }
        else
        {
            stats.execution_mode = MultiRhsExecutionMode::BatchedKrylov;
            stats.batch_krylov_iterations = stats.iterations;
            stats.column_serial_iterations = 0;
        }
        return stats;
    }

    LinearSolveStatistics combined;
    combined.converged = true;
    combined.execution_mode = num_cols == 1
        ? MultiRhsExecutionMode::SingleRhs
        : (chunk_width > 1 ? MultiRhsExecutionMode::BatchedKrylov
                           : MultiRhsExecutionMode::ColumnSerial);

    auto chunk_options = options.solver;
    Teuchos::RCP<multi_vector_type> rhs_chunk;
    Teuchos::RCP<multi_vector_type> sol_chunk;
    for (std::size_t offset = 0; offset < active_count; offset += chunk_width)
    {
        const std::size_t this_width = std::min(chunk_width, active_count - offset);
        const auto pack_start = std::chrono::steady_clock::now();
        if (rhs_chunk.is_null() || rhs_chunk->getNumVectors() != this_width)
        {
            rhs_chunk = Teuchos::rcp(new multi_vector_type(rhs.getMap(), this_width, false));
            sol_chunk = Teuchos::rcp(new multi_vector_type(solution.getMap(), this_width, false));
        }
        std::vector<ColumnResidualPolicy> chunk_policies;
        if (!options.column_policies.empty())
        {
            chunk_policies.reserve(this_width);
        }
        for (std::size_t local_col = 0; local_col < this_width; ++local_col)
        {
            const std::size_t global_col = active_indices[offset + local_col];
            const auto rhs_src = rhs.getData(global_col);
            auto rhs_dst = rhs_chunk->getDataNonConst(local_col);
            std::copy(rhs_src.begin(), rhs_src.end(), rhs_dst.begin());
            if (!zero_initial_guess)
            {
                const auto sol_src = solution.getData(global_col);
                auto sol_dst = sol_chunk->getDataNonConst(local_col);
                std::copy(sol_src.begin(), sol_src.end(), sol_dst.begin());
            }
            if (!options.column_policies.empty())
            {
                chunk_policies.push_back(options.column_policies[global_col]);
            }
        }
        combined.timings.pack_unpack_seconds += elapsed_seconds(pack_start);

        const auto chunk_stats = dispatch_contiguous_chunk(
            *rhs_chunk, *sol_chunk, chunk_options, chunk_policies);

        const auto unpack_start = std::chrono::steady_clock::now();
        for (std::size_t local_col = 0; local_col < this_width; ++local_col)
        {
            const std::size_t global_col = active_indices[offset + local_col];
            const auto sol_src = sol_chunk->getData(local_col);
            auto sol_dst = solution.getDataNonConst(global_col);
            std::copy(sol_src.begin(), sol_src.end(), sol_dst.begin());
            if (local_col < chunk_stats.column_statistics.size())
            {
                all_column_stats[global_col] = chunk_stats.column_statistics[local_col];
            }
        }
        combined.timings.pack_unpack_seconds += elapsed_seconds(unpack_start);

        combined.converged = combined.converged && chunk_stats.converged;
        combined.iterations += chunk_stats.iterations;
        if (combined.execution_mode == MultiRhsExecutionMode::BatchedKrylov)
        {
            combined.batch_krylov_iterations += chunk_stats.iterations;
        }
        else if (combined.execution_mode == MultiRhsExecutionMode::ColumnSerial)
        {
            combined.column_serial_iterations += chunk_stats.iterations;
        }
        combined.achieved_tolerance = std::max(
            combined.achieved_tolerance, chunk_stats.achieved_tolerance);
        combined.rhs_norm = std::max(combined.rhs_norm, chunk_stats.rhs_norm);
        combined.preconditioner_builds += chunk_stats.preconditioner_builds;
        combined.operator_apply_calls += chunk_stats.operator_apply_calls;
        combined.operator_column_applies += chunk_stats.operator_column_applies;
        combined.max_batch_width = std::max(
            combined.max_batch_width, chunk_stats.max_batch_width);
        combined.timings.preconditioner_setup_seconds +=
            chunk_stats.timings.preconditioner_setup_seconds;
        combined.timings.solve_seconds += chunk_stats.timings.solve_seconds;
        combined.timings.residual_check_seconds +=
            chunk_stats.timings.residual_check_seconds;
        if (options.solver.preconditioner == LinearPreconditioner::None
            || !d_preconditioner.is_null())
        {
            chunk_options.reuse_preconditioner = true;
        }
    }

    combined.column_statistics = std::move(all_column_stats);
    return combined;
}

template <TpetraTypePack Pack>
LinearSolveStatistics BelosLinearSolver<Pack>::solve_contiguous_batch(
        const Teuchos::RCP<const operator_type>& matrix,
        const multi_vector_type& rhs,
        multi_vector_type& solution,
        const LinearSolverOptions& options,
        LinearResidualScaling residual_scaling,
        const std::vector<ColumnResidualPolicy>& column_policies,
        bool zero_initial_guess,
        const Teuchos::RCP<const matrix_type>& preconditioning_matrix)
{
    const std::size_t batch_cols = rhs.getNumVectors();
    auto effective_tol = [&](std::size_t col) -> real_t
    {
        return (!column_policies.empty() && column_policies[col].tolerance.has_value())
            ? *column_policies[col].tolerance
            : options.tolerance;
    };
    auto effective_abs_tol = [&](std::size_t col) -> magnitude_type
    {
        return static_cast<magnitude_type>(
            (!column_policies.empty() && column_policies[col].absolute_tolerance.has_value())
                ? *column_policies[col].absolute_tolerance
                : options.absolute_tolerance);
    };
    auto effective_floor = [&](std::size_t col) -> magnitude_type
    {
        return static_cast<magnitude_type>(
            (!column_policies.empty() && column_policies[col].rhs_norm_floor.has_value())
                ? *column_policies[col].rhs_norm_floor
                : residual_scaling.rhs_norm_floor);
    };

    real_t manager_tolerance = options.tolerance;
    for (std::size_t col = 0; col < batch_cols; ++col)
    {
        manager_tolerance = std::min(manager_tolerance, effective_tol(col));
    }

    // Combined per-column acceptance: every RHS column must independently
    // satisfy its own absolute bound or RHS-relative criterion on (A_g, B_g),
    // and any nonfinite column norm rejects the solve.
    const auto columns_accept_combined =
        [&](const Teuchos::ArrayView<const magnitude_type> rhs_norms,
            const Teuchos::ArrayView<const magnitude_type> residual_norms)
    {
        bool converged = true;
        for (std::size_t column = 0; column < rhs_norms.size(); ++column)
        {
            if (!std::isfinite(rhs_norms[column])
                || !std::isfinite(residual_norms[column]))
            {
                return false;
            }
            const auto bound = std::max(
                effective_abs_tol(column),
                static_cast<magnitude_type>(effective_tol(column))
                    * std::max(rhs_norms[column], effective_floor(column)));
            converged = converged && residual_norms[column] <= bound;
        }
        return converged;
    };

    auto counting_op = Teuchos::rcp(new CountingLinearOperator<Pack>(matrix));
    auto counting_op_base = Teuchos::rcp_implicit_cast<const operator_type>(counting_op);
    LinearSolveTimings timings;

    if (zero_initial_guess)
    {
        solution.putScalar(scalar_type{});
        residual_workspace(rhs).update(scalar_type{1}, rhs, scalar_type{});
        bool all_have_abs_tol = true;
        for (std::size_t col = 0; col < batch_cols; ++col)
        {
            if (effective_abs_tol(col) <= magnitude_type{})
            {
                all_have_abs_tol = false;
                break;
            }
        }
        if (all_have_abs_tol)
        {
            const auto check_start = std::chrono::steady_clock::now();
            Teuchos::Array<magnitude_type> zero_rhs_norms(batch_cols);
            rhs.norm2(zero_rhs_norms());
            magnitude_type zero_rhs_norm{};
            bool all_zero_accepted = true;
            for (std::size_t column = 0; column < batch_cols; ++column)
            {
                if (!std::isfinite(zero_rhs_norms[column])
                    || zero_rhs_norms[column] > effective_abs_tol(column))
                {
                    all_zero_accepted = false;
                    break;
                }
                zero_rhs_norm = std::max(zero_rhs_norm, zero_rhs_norms[column]);
            }
            timings.residual_check_seconds += elapsed_seconds(check_start);
            if (all_zero_accepted)
            {
                LinearSolveStatistics short_circuit;
                short_circuit.converged = true;
                short_circuit.iterations = 0;
                short_circuit.achieved_tolerance = real_t{};
                short_circuit.rhs_norm = static_cast<real_t>(zero_rhs_norm);
                short_circuit.timings = timings;
                short_circuit.column_statistics.reserve(batch_cols);
                for (std::size_t col = 0; col < batch_cols; ++col)
                {
                    short_circuit.column_statistics.push_back(ColumnLinearSolveStatistics{
                        true,
                        true,
                        real_t{},
                        static_cast<real_t>(zero_rhs_norms[col]),
                        static_cast<real_t>(zero_rhs_norms[col]),
                        0});
                }
                return short_circuit;
            }
        }
    }
    else
    {
        const auto prep_start = std::chrono::steady_clock::now();
        prepare_initial_guess(counting_op_base, rhs, solution);
        timings.residual_check_seconds += elapsed_seconds(prep_start);
    }

    auto x = Teuchos::rcpFromRef(solution);
    auto b = Teuchos::rcpFromRef(rhs);

    std::vector<int> column_iterations(batch_cols, 0);

    // Prepare records for one solve pass. The bound uses that pass's RHS and
    // tolerance, and the local-to-original map preserves column identity after
    // packing or Belos deflation.
    const auto begin_pass = [&](const std::vector<int>& original_columns,
                                const multi_vector_type* pass_rhs,
                                bool use_input_policy,
                                real_t common_tolerance)
    {
        d_column_convergence_iterations.assign(batch_cols, -1);
        d_column_convergence_bounds.resize(batch_cols);
        d_column_convergence_columns = original_columns;
        if (pass_rhs == nullptr || original_columns.empty())
        {
            return;
        }
        Teuchos::Array<magnitude_type> pass_rhs_norms(original_columns.size());
        pass_rhs->norm2(pass_rhs_norms());
        for (std::size_t packed = 0; packed < original_columns.size(); ++packed)
        {
            const std::size_t col = static_cast<std::size_t>(original_columns[packed]);
            if (use_input_policy)
            {
                const auto denom = std::max(pass_rhs_norms[packed], effective_floor(col));
                d_column_convergence_bounds[col] = std::max(
                    effective_abs_tol(col),
                    static_cast<magnitude_type>(effective_tol(col)) * denom);
            }
            else
            {
                // Defect-correction solvers are configured with only the
                // correction tolerance and RHS-scaled stopping test. Original
                // floors/absolute tolerances govern final acceptance, not the
                // inner solve, so they must not shorten its recorded work.
                d_column_convergence_bounds[col] =
                    static_cast<magnitude_type>(common_tolerance) * pass_rhs_norms[packed];
            }
        }
    };

    const auto install_recorder = [&]
    {
        if (options.backend != LinearSolverBackend::Gmres)
        {
            return;
        }
        auto gmres_manager = Teuchos::rcp_dynamic_cast<Belos::PseudoBlockGmresSolMgr<
            scalar_type, multi_vector_type, operator_type>>(d_solver, false);
        if (!gmres_manager.is_null())
        {
            // Install on every pass. If Belos keeps the previous status-test
            // object, it references these same per-pass member records.
            gmres_manager->setDebugStatusTest(Teuchos::rcp(
                new ColumnIterationRecorder<Pack>(
                    d_column_convergence_iterations, d_column_convergence_bounds,
                    d_column_convergence_columns)));
        }
    };

    const auto accumulate_pass = [&](const std::vector<int>& original_columns, int pass_iterations)
    {
        for (const int col : original_columns)
        {
            const int observed = d_column_convergence_iterations[col];
            column_iterations[col] += observed >= 0 ? observed : pass_iterations;
        }
    };

    std::vector<int> initial_columns(batch_cols);
    for (std::size_t col = 0; col < batch_cols; ++col)
    {
        initial_columns[col] = static_cast<int>(col);
    }
    begin_pass(initial_columns, &rhs, true, real_t{});

    auto belos_options = options;
    belos_options.tolerance = manager_tolerance;

    const std::size_t setup_before = d_preconditioner_setup_count;
    const bool rebuild_solver =
        !has_compatible_maps(matrix)
        || !d_backend.has_value()
        || *d_backend != options.backend;
    if (rebuild_solver)
    {
        invalidate_preconditioner();
        d_solver = Teuchos::null;
        d_backend.reset();
        d_raw_operator = matrix;
        d_problem = Teuchos::rcp(
            new problem_type(counting_op_base, x, b));
        configure(belos_options, batch_cols);
        const auto prec_start = std::chrono::steady_clock::now();
        configure_preconditioner(matrix, options, preconditioning_matrix);
        timings.preconditioner_setup_seconds += elapsed_seconds(prec_start);
        if (!set_problem_with_prepared_residual())
        {
            return {};
        }
        d_solver = create_solver(options.backend);
        d_backend = options.backend;
    }
    else
    {
        d_raw_operator = matrix;
        d_problem->setOperator(counting_op_base);
        d_problem->setLHS(x);
        d_problem->setRHS(b);
        configure(belos_options, batch_cols);
        d_solver->setParameters(d_parameters);
        const auto prec_start = std::chrono::steady_clock::now();
        configure_preconditioner(matrix, options, preconditioning_matrix);
        timings.preconditioner_setup_seconds += elapsed_seconds(prec_start);
        if (!set_problem_with_prepared_residual())
        {
            return {};
        }
    }

    install_recorder();

    const auto solve_start = std::chrono::steady_clock::now();
    auto return_status = d_solver->solve();
    timings.solve_seconds += elapsed_seconds(solve_start);
    int iterations = d_solver->getNumIters();
    accumulate_pass(initial_columns, iterations);
    const bool initial_retry_eligible = return_status == Belos::Converged
        || (options.backend == LinearSolverBackend::Gmres && d_solver->isLOADetected());
    std::vector<bool> column_retry_eligible(batch_cols, initial_retry_eligible);
    real_t rhs_norm{};
    bool accurate_residual = false;
    const auto evaluate_column_norms = [&](
        Teuchos::Array<magnitude_type>& b_norms,
        Teuchos::Array<magnitude_type>& r_norms,
        real_t* out_max_rhs,
        real_t* out_max_rel,
        real_t* out_unaccepted_ratio,
        bool* out_unaccepted_within_gap,
        bool* out_all_accepted)
    {
        rhs.norm2(b_norms());
        residual_workspace(rhs).norm2(r_norms());
        magnitude_type max_b{};
        magnitude_type max_rel{};
        magnitude_type worst_ratio{};
        bool all_accepted = true;
        bool within_gap = true;
        bool any_nonfinite = false;
        for (std::size_t col = 0; col < batch_cols; ++col)
        {
            if (!std::isfinite(b_norms[col]) || !std::isfinite(r_norms[col]))
            {
                any_nonfinite = true;
                all_accepted = false;
                within_gap = false;
                continue;
            }
            max_b = std::max(max_b, b_norms[col]);
            const auto denom = std::max(b_norms[col], effective_floor(col));
            const auto rel = denom > magnitude_type{} ? r_norms[col] / denom : r_norms[col];
            if (!std::isfinite(rel))
            {
                any_nonfinite = true;
                all_accepted = false;
                within_gap = false;
                continue;
            }
            max_rel = std::max(max_rel, rel);
            const auto bound = std::max(
                effective_abs_tol(col),
                static_cast<magnitude_type>(effective_tol(col)) * denom);
            const bool accepted = r_norms[col] <= bound;
            if (!accepted)
            {
                all_accepted = false;
                const auto col_tol = static_cast<magnitude_type>(effective_tol(col));
                const auto ratio = rel / col_tol;
                worst_ratio = std::max(worst_ratio, ratio);
                const auto col_gap = options.backend == LinearSolverBackend::Gmres
                    ? std::max(magnitude_type{8} * col_tol,
                        static_cast<magnitude_type>(
                            std::sqrt(std::numeric_limits<magnitude_type>::epsilon())))
                    : magnitude_type{2} * col_tol;
                if (rel > col_gap)
                {
                    within_gap = false;
                }
            }
        }
        if (out_max_rhs != nullptr)
        {
            *out_max_rhs = any_nonfinite
                ? std::numeric_limits<real_t>::infinity()
                : static_cast<real_t>(max_b);
        }
        if (out_max_rel != nullptr)
        {
            *out_max_rel = any_nonfinite
                ? std::numeric_limits<real_t>::infinity()
                : static_cast<real_t>(max_rel);
        }
        if (out_unaccepted_ratio != nullptr)
        {
            *out_unaccepted_ratio = any_nonfinite
                ? std::numeric_limits<real_t>::infinity()
                : static_cast<real_t>(worst_ratio);
        }
        if (out_unaccepted_within_gap != nullptr)
        {
            *out_unaccepted_within_gap = !any_nonfinite && within_gap;
        }
        if (out_all_accepted != nullptr)
        {
            *out_all_accepted = !any_nonfinite && all_accepted;
        }
    };

    Teuchos::Array<magnitude_type> precheck_rhs_norms(batch_cols);
    Teuchos::Array<magnitude_type> precheck_residual_norms(batch_cols);
    real_t unaccepted_ratio{};
    bool unaccepted_within_gap = false;
    bool per_column_accepted = false;

    const auto checked_residual = [&] {
        const auto check_start = std::chrono::steady_clock::now();
        real_t max_rel{};
        if (accurate_residual && accurate_crs_residual(matrix, rhs, solution))
        {
            evaluate_column_norms(
                precheck_rhs_norms, precheck_residual_norms,
                &rhs_norm, &max_rel, &unaccepted_ratio,
                &unaccepted_within_gap, &per_column_accepted);
            timings.residual_check_seconds += elapsed_seconds(check_start);
            return max_rel;
        }
        (void)true_relative_residual(
            counting_op_base, rhs, solution, residual_scaling, &rhs_norm);
        evaluate_column_norms(
            precheck_rhs_norms, precheck_residual_norms,
            &rhs_norm, &max_rel, &unaccepted_ratio,
            &unaccepted_within_gap, &per_column_accepted);
        if (options.backend == LinearSolverBackend::Gmres
            && !per_column_accepted && unaccepted_within_gap
            && unaccepted_ratio > real_t{1}
            && accurate_crs_residual(matrix, rhs, solution))
        {
            accurate_residual = true;
            const auto standard = max_rel;
            evaluate_column_norms(
                precheck_rhs_norms, precheck_residual_norms,
                &rhs_norm, &max_rel, &unaccepted_ratio,
                &unaccepted_within_gap, &per_column_accepted);
            if (!d_reported_accurate_residual)
            {
                if (rhs.getMap()->getComm()->getRank() == 0 && (options.verbosity & Belos::Warnings))
                {
                    std::ostringstream message;
                    message.precision(std::numeric_limits<real_t>::max_digits10);
                    message << "BelosLinearSolver CRS residual precision check: standard=" << standard
                            << " compensated=" << max_rel << " tolerance=" << manager_tolerance << '\n';
                    std::cerr << message.str();
                }
                d_reported_accurate_residual = true;
            }
            timings.residual_check_seconds += elapsed_seconds(check_start);
            return max_rel;
        }
        timings.residual_check_seconds += elapsed_seconds(check_start);
        return max_rel;
    };

    auto achieved_tolerance = checked_residual();
    bool residual_workspace_current = true;

    auto refinement_options = belos_options;
    const int maximum_refinements = options.backend == LinearSolverBackend::Gmres ? 4 : 2;
    std::array<real_t, 5> refinement_residuals{achieved_tolerance};
    size_t refinement_count = 1;
    std::vector<int> column_refinements(batch_cols, 0);

    auto column_needs_refinement = [&](std::size_t col)
    {
        const auto bound = std::max(
            effective_abs_tol(col),
            static_cast<magnitude_type>(effective_tol(col))
                * std::max(precheck_rhs_norms[col], effective_floor(col)));
        return !std::isfinite(precheck_rhs_norms[col])
            || !std::isfinite(precheck_residual_norms[col])
            || precheck_residual_norms[col] > bound;
    };

    const auto remaining_budget = [&](std::size_t col) -> int
    {
        return std::max(0, options.max_iterations - column_iterations[col]);
    };

    for (int refinement = 0;
            refinement < maximum_refinements
                && !per_column_accepted
                && std::isfinite(unaccepted_ratio)
                && unaccepted_ratio > real_t{1}
                && unaccepted_within_gap;
            ++refinement)
    {
        std::vector<int> pending;
        for (std::size_t col = 0; col < batch_cols; ++col)
        {
            if (column_retry_eligible[col] && column_needs_refinement(col)
                && remaining_budget(col) > 0)
            {
                pending.push_back(static_cast<int>(col));
            }
        }
        if (pending.empty())
        {
            break;
        }

        std::vector<real_t> column_correction_tolerance(batch_cols, real_t{});
        if (options.backend == LinearSolverBackend::Gmres)
        {
            for (const int col : pending)
            {
                const auto denom = std::max(precheck_rhs_norms[col], effective_floor(col));
                const auto relative = denom > magnitude_type{}
                    ? precheck_residual_norms[col] / denom
                    : precheck_residual_norms[col];
                const auto ratio = relative / static_cast<magnitude_type>(effective_tol(col));
                // Each column gets the correction tolerance its own scalar
                // solve would request; a stricter neighbor must not spend this
                // column's budget.
                column_correction_tolerance[col] = std::min(
                    real_t{0.1}, real_t{0.5} / std::max(static_cast<real_t>(ratio), real_t{1}));
            }
        }
        else
        {
            // CG/BiCGStab defect correction historically tightens the request
            // geometrically; keep that behavior on their column-serial path.
            refinement_options.tolerance *= real_t{0.1};
            if (!(refinement_options.tolerance > real_t{}))
            {
                break;
            }
        }

        // Group only columns with the same remaining allowance and compatible
        // correction tolerance. No column may consume another's budget or be
        // forced through another column's stricter correction policy.
        std::stable_sort(pending.begin(), pending.end(),
            [&](int left, int right)
            {
                const int left_budget = remaining_budget(left);
                const int right_budget = remaining_budget(right);
                if (left_budget != right_budget)
                {
                    return left_budget < right_budget;
                }
                if (options.backend == LinearSolverBackend::Gmres
                    && column_correction_tolerance[left] != column_correction_tolerance[right])
                {
                    return column_correction_tolerance[left] < column_correction_tolerance[right];
                }
                return left < right;
            });
        std::vector<std::vector<int>> groups;
        for (const int col : pending)
        {
            const bool same_budget = !groups.empty()
                && remaining_budget(groups.back().front()) == remaining_budget(col);
            const bool same_tolerance = options.backend != LinearSolverBackend::Gmres
                || (!groups.empty()
                    && column_correction_tolerance[groups.back().front()]
                        == column_correction_tolerance[col]);
            if (same_budget && same_tolerance)
            {
                groups.back().push_back(col);
            }
            else
            {
                groups.push_back({col});
            }
        }

        const auto restore_original_vectors = [&] {
            d_problem->setLHS(x);
            d_problem->setRHS(b);
            d_problem->setInitResVec(d_residual_workspace);
            d_problem->setInitPrecResVec(Teuchos::null);
            (void)d_problem->setProblem();
        };

        bool pass_ok = true;
        bool pass_converged = true;
        int pass_iterations = 0;
        if (options.backend == LinearSolverBackend::Gmres)
        {
            for (const auto& group : groups)
            {
                const std::size_t width = group.size();
                const int group_budget = remaining_budget(group.front());
                if (group_budget <= 0 || width == 0)
                {
                    continue;
                }

                // Solve only the correction for columns that still need one.
                // The bounds use the defect RHS and this pass's correction
                // tolerance, never the original RHS bounds.
                auto defect = Teuchos::rcp(new multi_vector_type(rhs.getMap(), width));
                auto correction = Teuchos::rcp(new multi_vector_type(solution.getMap(), width));
                correction->putScalar(scalar_type{});
                for (std::size_t local = 0; local < width; ++local)
                {
                    const auto source = residual_workspace(rhs).getData(group[local]);
                    auto destination = defect->getDataNonConst(local);
                    std::copy(source.begin(), source.end(), destination.begin());
                }

                const real_t group_tolerance = options.backend == LinearSolverBackend::Gmres
                    ? column_correction_tolerance[group.front()]
                    : refinement_options.tolerance;
                begin_pass(group, defect.get(), false, group_tolerance);
                refinement_options.tolerance = group_tolerance;
                refinement_options.max_iterations = group_budget;
                configure(refinement_options, width);
                install_recorder();
                d_solver->setParameters(d_parameters);

                try
                {
                    d_problem->setLHS(correction);
                    d_problem->setRHS(defect);
                    d_problem->setInitResVec(defect);
                    d_problem->setInitPrecResVec(Teuchos::null);
                    if (!d_problem->setProblem())
                    {
                        restore_original_vectors();
                        residual_workspace_current = false;
                        pass_ok = false;
                        break;
                    }
                    const auto ref_solve_start = std::chrono::steady_clock::now();
                    const auto group_status = d_solver->solve();
                    timings.solve_seconds += elapsed_seconds(ref_solve_start);
                    // isLOADetected() describes only the most recent solve, so
                    // capture retry eligibility before the next group can
                    // overwrite it.
                    const bool group_retry_eligible =
                        group_status == Belos::Converged
                        || (options.backend == LinearSolverBackend::Gmres
                            && d_solver->isLOADetected());
                    const int group_iterations = d_solver->getNumIters();
                    pass_iterations += group_iterations;
                    accumulate_pass(group, group_iterations);
                    for (const int col : group)
                    {
                        ++column_refinements[col];
                        column_retry_eligible[col] = group_retry_eligible;
                    }
                    for (std::size_t local = 0; local < width; ++local)
                    {
                        const auto source = correction->getData(local);
                        auto destination = solution.getDataNonConst(group[local]);
                        for (std::size_t row = 0; row < source.size(); ++row)
                        {
                            destination[row] += source[row];
                        }
                    }
                    pass_converged = pass_converged && group_status == Belos::Converged;
                }
                catch (...)
                {
                    restore_original_vectors();
                    throw;
                }
                restore_original_vectors();
            }
        }
        else
        {
            // solve_multi_rhs_impl routes CG/BiCGStab through the column-serial
            // path, so every refinement batch here is exactly one column. Keep
            // the original LHS so warm-start and residual-gap semantics remain
            // scalar, and enforce this column's own remaining allowance.
            if (batch_cols != 1)
            {
                throw std::logic_error(
                    "Non-GMRES refinement requires column-serial execution.");
            }
            const std::vector<int> column_scope{0};
            begin_pass(column_scope, &rhs, false, refinement_options.tolerance);
            refinement_options.max_iterations = remaining_budget(0);
            configure(refinement_options, batch_cols);
            install_recorder();
            d_solver->setParameters(d_parameters);
            if (!set_problem_with_prepared_residual())
            {
                residual_workspace_current = false;
                pass_ok = false;
            }
            else
            {
                const auto ref_solve_start = std::chrono::steady_clock::now();
                const auto single_status = d_solver->solve();
                timings.solve_seconds += elapsed_seconds(ref_solve_start);
                pass_iterations = d_solver->getNumIters();
                accumulate_pass(column_scope, pass_iterations);
                ++column_refinements[0];
                column_retry_eligible[0] = single_status == Belos::Converged;
                pass_converged = single_status == Belos::Converged;
            }
        }
        if (!pass_ok)
        {
            break;
        }
        iterations += pass_iterations;
        return_status = pass_converged ? Belos::Converged : Belos::Unconverged;
        achieved_tolerance = checked_residual();
        residual_workspace_current = true;
        refinement_residuals[refinement_count++] = achieved_tolerance;
    }

    if (!residual_workspace_current)
    {
        const auto check_start = std::chrono::steady_clock::now();
        (void)true_relative_residual(
            counting_op_base, rhs, solution, residual_scaling, &rhs_norm);
        rhs.norm2(precheck_rhs_norms());
        residual_workspace(rhs).norm2(precheck_residual_norms());
        timings.residual_check_seconds += elapsed_seconds(check_start);
    }

    std::vector<ColumnLinearSolveStatistics> col_stats(batch_cols);
    bool converged = true;
    real_t max_col_achieved{};
    real_t max_col_rhs{};
    for (std::size_t col = 0; col < batch_cols; ++col)
    {
        const auto b_norm = precheck_rhs_norms[col];
        const auto r_norm = precheck_residual_norms[col];
        const bool finite = std::isfinite(b_norm) && std::isfinite(r_norm);
        const auto denom = std::max(b_norm, effective_floor(col));
        const auto col_achieved = !finite
            ? std::numeric_limits<real_t>::infinity()
            : static_cast<real_t>(denom > magnitude_type{} ? r_norm / denom : r_norm);
        const auto bound = std::max(
            effective_abs_tol(col),
            static_cast<magnitude_type>(effective_tol(col)) * denom);
        const bool col_conv = finite && std::isfinite(col_achieved) && r_norm <= bound;
        converged = converged && col_conv;
        if (!std::isfinite(col_achieved))
        {
            max_col_achieved = std::numeric_limits<real_t>::infinity();
        }
        else if (std::isfinite(max_col_achieved))
        {
            max_col_achieved = std::max(max_col_achieved, col_achieved);
        }
        if (finite)
        {
            max_col_rhs = std::max(max_col_rhs, static_cast<real_t>(b_norm));
        }
        else
        {
            max_col_rhs = std::numeric_limits<real_t>::infinity();
        }
        col_stats[col] = ColumnLinearSolveStatistics{
            col_conv,
            false,
            col_achieved,
            static_cast<real_t>(r_norm),
            static_cast<real_t>(b_norm),
            column_refinements[col],
            column_iterations[col]};
    }
    achieved_tolerance = column_policies.empty() ? achieved_tolerance : max_col_achieved;
    if (column_policies.empty())
    {
        // Ensure per-column floor/relative policy still governs achieved_tolerance
        // if any column had nonfinite residual.
        if (!std::isfinite(max_col_achieved))
        {
            achieved_tolerance = std::numeric_limits<real_t>::infinity();
        }
        rhs_norm = std::isfinite(max_col_rhs) ? max_col_rhs : rhs_norm;
    }
    else
    {
        rhs_norm = max_col_rhs;
    }

    // Belos::Errors is zero and denotes diagnostics that are always printed.
    if (!converged)
    {
        if (options.backend == LinearSolverBackend::Gmres && refinement_count > 1
            && rhs.getMap()->getComm()->getRank() == 0 && (options.verbosity & Belos::Warnings))
        {
            std::ostringstream message;
            message.precision(std::numeric_limits<real_t>::max_digits10);
            message << "GMRES defect residuals at original RHS scaling:";
            for (size_t i = 0; i < refinement_count; ++i) message << ' ' << refinement_residuals[i];
            std::cerr << message.str() << '\n';
        }
        report_failed_solve(
            rhs, belos_options, residual_scaling, return_status, iterations);
    }
    LinearSolveStatistics result;
    result.converged = converged;
    result.iterations = iterations;
    result.achieved_tolerance = achieved_tolerance;
    result.rhs_norm = rhs_norm;
    result.execution_mode = batch_cols > 1
        ? MultiRhsExecutionMode::BatchedKrylov
        : MultiRhsExecutionMode::SingleRhs;
    result.batch_krylov_iterations = batch_cols > 1 ? iterations : 0;
    result.column_serial_iterations = 0;
    result.preconditioner_builds = d_preconditioner_setup_count - setup_before;
    result.operator_apply_calls = counting_op->calls();
    result.operator_column_applies = counting_op->column_applies();
    result.max_batch_width = counting_op->max_batch_width();
    result.timings = timings;
    result.column_statistics = std::move(col_stats);
    return result;
}

template <TpetraTypePack Pack>
LinearSolveStatistics BelosLinearSolver<Pack>::solve_batched_native_impl(
        const Teuchos::RCP<const operator_type>& matrix,
        const multi_vector_type& rhs,
        multi_vector_type& solution,
        const LinearSolverOptions& options,
        LinearResidualScaling residual_scaling,
        const std::vector<ColumnResidualPolicy>& column_policies,
        bool zero_initial_guess,
        const Teuchos::RCP<const matrix_type>& preconditioning_matrix)
{
    const std::size_t batch_cols = rhs.getNumVectors();
    auto effective_tol = [&](std::size_t col) -> real_t
    {
        return (!column_policies.empty() && column_policies[col].tolerance.has_value())
            ? *column_policies[col].tolerance
            : options.tolerance;
    };
    auto effective_abs_tol = [&](std::size_t col) -> magnitude_type
    {
        return static_cast<magnitude_type>(
            (!column_policies.empty() && column_policies[col].absolute_tolerance.has_value())
                ? *column_policies[col].absolute_tolerance
                : options.absolute_tolerance);
    };
    auto effective_floor = [&](std::size_t col) -> magnitude_type
    {
        return static_cast<magnitude_type>(
            (!column_policies.empty() && column_policies[col].rhs_norm_floor.has_value())
                ? *column_policies[col].rhs_norm_floor
                : residual_scaling.rhs_norm_floor);
    };

    real_t manager_tolerance = options.tolerance;
    for (std::size_t col = 0; col < batch_cols; ++col)
    {
        manager_tolerance = std::min(manager_tolerance, effective_tol(col));
    }

    auto counting_op = Teuchos::rcp(new CountingLinearOperator<Pack>(matrix));
    auto counting_op_base = Teuchos::rcp_implicit_cast<const operator_type>(counting_op);
    LinearSolveTimings timings;

    if (zero_initial_guess)
    {
        solution.putScalar(scalar_type{});
        residual_workspace(rhs).update(scalar_type{1}, rhs, scalar_type{});
        bool all_have_abs_tol = true;
        for (std::size_t col = 0; col < batch_cols; ++col)
        {
            if (effective_abs_tol(col) <= magnitude_type{})
            {
                all_have_abs_tol = false;
                break;
            }
        }
        if (all_have_abs_tol)
        {
            const auto check_start = std::chrono::steady_clock::now();
            Teuchos::Array<magnitude_type> zero_rhs_norms(batch_cols);
            rhs.norm2(zero_rhs_norms());
            magnitude_type zero_rhs_norm{};
            bool all_zero_accepted = true;
            for (std::size_t column = 0; column < batch_cols; ++column)
            {
                if (!std::isfinite(zero_rhs_norms[column])
                    || zero_rhs_norms[column] > effective_abs_tol(column))
                {
                    all_zero_accepted = false;
                    break;
                }
                zero_rhs_norm = std::max(zero_rhs_norm, zero_rhs_norms[column]);
            }
            timings.residual_check_seconds += elapsed_seconds(check_start);
            if (all_zero_accepted)
            {
                LinearSolveStatistics short_circuit;
                short_circuit.converged = true;
                short_circuit.iterations = 0;
                short_circuit.achieved_tolerance = real_t{};
                short_circuit.rhs_norm = static_cast<real_t>(zero_rhs_norm);
                short_circuit.timings = timings;
                short_circuit.column_statistics.reserve(batch_cols);
                for (std::size_t col = 0; col < batch_cols; ++col)
                {
                    short_circuit.column_statistics.push_back(ColumnLinearSolveStatistics{
                        true,
                        true,
                        real_t{},
                        static_cast<real_t>(zero_rhs_norms[col]),
                        static_cast<real_t>(zero_rhs_norms[col]),
                        0});
                }
                return short_circuit;
            }
        }
    }
    else
    {
        const auto prep_start = std::chrono::steady_clock::now();
        prepare_initial_guess(counting_op_base, rhs, solution);
        timings.residual_check_seconds += elapsed_seconds(prep_start);
    }

    const std::size_t setup_before = d_preconditioner_setup_count;
    {
        const auto prec_start = std::chrono::steady_clock::now();
        configure_preconditioner(matrix, options, preconditioning_matrix);
        timings.preconditioner_setup_seconds += elapsed_seconds(prec_start);
    }
    const auto active_prec = options.preconditioner == LinearPreconditioner::None
        ? Teuchos::RCP<const operator_type>{}
        : d_preconditioner;

    auto run_pass = [&](
        const multi_vector_type& pass_r0,
        multi_vector_type& pass_sol,
        const std::vector<magnitude_type>& bounds,
        int max_iters) -> BatchedPassResult<Pack>
    {
        if (options.backend == LinearSolverBackend::Cg)
        {
            return run_batched_pcg_pass<Pack>(
                counting_op_base, active_prec, pass_r0, pass_sol, bounds, max_iters);
        }
        return run_batched_bicgstab_pass<Pack>(
            counting_op_base, active_prec, pass_r0, pass_sol, bounds, max_iters);
    };

    std::vector<magnitude_type> initial_bounds(batch_cols);
    {
        Teuchos::Array<magnitude_type> initial_rhs_norms(batch_cols);
        rhs.norm2(initial_rhs_norms());
        for (std::size_t col = 0; col < batch_cols; ++col)
        {
            const auto denom = std::max(initial_rhs_norms[col], effective_floor(col));
            initial_bounds[col] = std::max(
                effective_abs_tol(col),
                static_cast<magnitude_type>(effective_tol(col)) * denom);
        }
    }

    std::size_t hook_pass_index = 0;
    const auto solve_start = std::chrono::steady_clock::now();
    const auto pass0 = run_pass(
        residual_workspace(rhs), solution, initial_bounds, options.max_iterations);
    timings.solve_seconds += elapsed_seconds(solve_start);
    if (d_batched_post_solve_hook)
    {
        d_batched_post_solve_hook(solution, hook_pass_index++);
    }

    int iterations = pass0.batch_iterations;
    std::vector<int> column_iterations = pass0.column_iterations;
    std::vector<bool> column_retry_eligible(batch_cols, false);
    for (std::size_t col = 0; col < batch_cols; ++col)
    {
        column_retry_eligible[col] = pass0.column_converged[col] && !pass0.column_broken_down[col];
    }

    real_t rhs_norm{};
    const auto evaluate_column_norms = [&](
        Teuchos::Array<magnitude_type>& b_norms,
        Teuchos::Array<magnitude_type>& r_norms,
        real_t* out_max_rhs,
        real_t* out_max_rel,
        real_t* out_unaccepted_ratio,
        bool* out_unaccepted_within_gap,
        bool* out_any_column_within_gap,
        bool* out_all_accepted)
    {
        rhs.norm2(b_norms());
        residual_workspace(rhs).norm2(r_norms());
        magnitude_type max_b{};
        magnitude_type max_rel{};
        magnitude_type worst_ratio{};
        bool all_accepted = true;
        bool within_gap = true;
        bool any_column_within_gap = false;
        bool any_nonfinite = false;
        for (std::size_t col = 0; col < batch_cols; ++col)
        {
            if (!std::isfinite(b_norms[col]) || !std::isfinite(r_norms[col]))
            {
                any_nonfinite = true;
                all_accepted = false;
                within_gap = false;
                continue;
            }
            max_b = std::max(max_b, b_norms[col]);
            const auto denom = std::max(b_norms[col], effective_floor(col));
            const auto rel = denom > magnitude_type{} ? r_norms[col] / denom : r_norms[col];
            if (!std::isfinite(rel))
            {
                any_nonfinite = true;
                all_accepted = false;
                within_gap = false;
                continue;
            }
            max_rel = std::max(max_rel, rel);
            const auto bound = std::max(
                effective_abs_tol(col),
                static_cast<magnitude_type>(effective_tol(col)) * denom);
            if (r_norms[col] > bound)
            {
                all_accepted = false;
                const auto col_tol = static_cast<magnitude_type>(effective_tol(col));
                worst_ratio = std::max(worst_ratio, rel / col_tol);
                const auto col_gap = magnitude_type{2} * col_tol;
                if (rel > col_gap)
                {
                    within_gap = false;
                }
                else
                {
                    any_column_within_gap = true;
                }
            }
        }
        *out_max_rhs = any_nonfinite ? std::numeric_limits<real_t>::infinity() : static_cast<real_t>(max_b);
        *out_max_rel = any_nonfinite ? std::numeric_limits<real_t>::infinity() : static_cast<real_t>(max_rel);
        *out_unaccepted_ratio = any_nonfinite ? std::numeric_limits<real_t>::infinity() : static_cast<real_t>(worst_ratio);
        *out_unaccepted_within_gap = !any_nonfinite && within_gap;
        *out_any_column_within_gap = any_column_within_gap;
        *out_all_accepted = !any_nonfinite && all_accepted;
    };

    Teuchos::Array<magnitude_type> precheck_rhs_norms(batch_cols);
    Teuchos::Array<magnitude_type> precheck_residual_norms(batch_cols);
    real_t unaccepted_ratio{};
    bool unaccepted_within_gap = false;
    bool any_column_within_gap = false;
    bool per_column_accepted = false;
    bool accurate_residual = false;

    const auto checked_residual = [&] {
        const auto check_start = std::chrono::steady_clock::now();
        real_t max_rel{};
        if (accurate_residual && accurate_crs_residual(matrix, rhs, solution))
        {
            evaluate_column_norms(
                precheck_rhs_norms, precheck_residual_norms,
                &rhs_norm, &max_rel, &unaccepted_ratio,
                &unaccepted_within_gap, &any_column_within_gap,
                &per_column_accepted);
            timings.residual_check_seconds += elapsed_seconds(check_start);
            return max_rel;
        }
        (void)true_relative_residual(
            counting_op_base, rhs, solution, residual_scaling, &rhs_norm);
        evaluate_column_norms(
            precheck_rhs_norms, precheck_residual_norms,
            &rhs_norm, &max_rel, &unaccepted_ratio,
            &unaccepted_within_gap, &any_column_within_gap,
            &per_column_accepted);
        if (!per_column_accepted && any_column_within_gap
            && unaccepted_ratio > real_t{1}
            && accurate_crs_residual(matrix, rhs, solution))
        {
            accurate_residual = true;
            const auto standard = max_rel;
            evaluate_column_norms(
                precheck_rhs_norms, precheck_residual_norms,
                &rhs_norm, &max_rel, &unaccepted_ratio,
                &unaccepted_within_gap, &any_column_within_gap,
                &per_column_accepted);
            if (!d_reported_accurate_residual)
            {
                if (rhs.getMap()->getComm()->getRank() == 0 && (options.verbosity & Belos::Warnings))
                {
                    std::ostringstream message;
                    message.precision(std::numeric_limits<real_t>::max_digits10);
                    message << "BelosLinearSolver CRS residual precision check: standard=" << standard
                            << " compensated=" << max_rel << " tolerance=" << manager_tolerance << '\n';
                    std::cerr << message.str();
                }
                d_reported_accurate_residual = true;
            }
            timings.residual_check_seconds += elapsed_seconds(check_start);
            return max_rel;
        }
        timings.residual_check_seconds += elapsed_seconds(check_start);
        return max_rel;
    };

    auto achieved_tolerance = checked_residual();
    const int maximum_refinements = 2;
    std::vector<int> column_refinements(batch_cols, 0);

    auto column_needs_refinement = [&](std::size_t col)
    {
        const auto bound = std::max(
            effective_abs_tol(col),
            static_cast<magnitude_type>(effective_tol(col))
                * std::max(precheck_rhs_norms[col], effective_floor(col)));
        return !std::isfinite(precheck_rhs_norms[col])
            || !std::isfinite(precheck_residual_norms[col])
            || precheck_residual_norms[col] > bound;
    };
    const auto remaining_budget = [&](std::size_t col) -> int
    {
        return std::max(0, options.max_iterations - column_iterations[col]);
    };

    for (int refinement = 0;
            refinement < maximum_refinements
                && !per_column_accepted;
            ++refinement)
    {
        std::vector<int> pending;
        for (std::size_t col = 0; col < batch_cols; ++col)
        {
            const auto denom = std::max(precheck_rhs_norms[col], effective_floor(col));
            const auto relative = denom > magnitude_type{}
                ? precheck_residual_norms[col] / denom
                : precheck_residual_norms[col];
            const auto col_tol = static_cast<magnitude_type>(effective_tol(col));
            const bool recoverable_gap =
                std::isfinite(precheck_rhs_norms[col])
                && std::isfinite(precheck_residual_norms[col])
                && std::isfinite(relative)
                && relative <= magnitude_type{2} * col_tol;
            if (column_retry_eligible[col] && column_needs_refinement(col)
                && remaining_budget(col) > 0 && recoverable_gap)
            {
                pending.push_back(static_cast<int>(col));
            }
        }
        if (pending.empty())
        {
            break;
        }

        std::vector<real_t> column_correction_tolerance(batch_cols, real_t{});
        for (const int col : pending)
        {
            const auto denom = std::max(precheck_rhs_norms[col], effective_floor(col));
            const auto relative = denom > magnitude_type{}
                ? precheck_residual_norms[col] / denom
                : precheck_residual_norms[col];
            const auto ratio = relative / static_cast<magnitude_type>(effective_tol(col));
            column_correction_tolerance[col] = std::min(
                real_t{0.1}, real_t{0.5} / std::max(static_cast<real_t>(ratio), real_t{1}));
        }

        std::stable_sort(pending.begin(), pending.end(),
            [&](int left, int right)
            {
                const int left_budget = remaining_budget(static_cast<std::size_t>(left));
                const int right_budget = remaining_budget(static_cast<std::size_t>(right));
                if (left_budget != right_budget)
                {
                    return left_budget < right_budget;
                }
                if (column_correction_tolerance[left] != column_correction_tolerance[right])
                {
                    return column_correction_tolerance[left] < column_correction_tolerance[right];
                }
                return left < right;
            });
        std::vector<std::vector<int>> groups;
        for (const int col : pending)
        {
            const bool same_budget = !groups.empty()
                && remaining_budget(static_cast<std::size_t>(groups.back().front()))
                    == remaining_budget(static_cast<std::size_t>(col));
            const bool same_tolerance = !groups.empty()
                && column_correction_tolerance[groups.back().front()]
                    == column_correction_tolerance[col];
            if (same_budget && same_tolerance)
            {
                groups.back().push_back(col);
            }
            else
            {
                groups.push_back({col});
            }
        }

        int pass_iterations = 0;
        for (const auto& group : groups)
        {
            const std::size_t width = group.size();
            const int group_budget = remaining_budget(static_cast<std::size_t>(group.front()));
            if (group_budget <= 0 || width == 0)
            {
                continue;
            }
            const real_t group_tolerance = column_correction_tolerance[group.front()];
            const auto pack_start = std::chrono::steady_clock::now();
            auto defect = Teuchos::rcp(new multi_vector_type(rhs.getMap(), width, false));
            auto correction = Teuchos::rcp(new multi_vector_type(solution.getMap(), width, true));
            for (std::size_t local = 0; local < width; ++local)
            {
                copy_column<Pack>(*defect, local, residual_workspace(rhs), static_cast<std::size_t>(group[local]));
            }
            Teuchos::Array<magnitude_type> defect_norms(width);
            defect->norm2(defect_norms());
            std::vector<magnitude_type> group_bounds(width);
            for (std::size_t local = 0; local < width; ++local)
            {
                group_bounds[local] =
                    static_cast<magnitude_type>(group_tolerance) * defect_norms[local];
            }
            timings.pack_unpack_seconds += elapsed_seconds(pack_start);

            const auto ref_solve_start = std::chrono::steady_clock::now();
            const auto group_pass = run_pass(*defect, *correction, group_bounds, group_budget);
            timings.solve_seconds += elapsed_seconds(ref_solve_start);
            if (d_batched_post_solve_hook)
            {
                d_batched_post_solve_hook(*correction, hook_pass_index++);
            }

            pass_iterations += group_pass.batch_iterations;
            const auto unpack_start = std::chrono::steady_clock::now();
            for (std::size_t local = 0; local < width; ++local)
            {
                const int orig = group[local];
                ++column_refinements[orig];
                column_iterations[orig] += group_pass.column_iterations[local];
                column_retry_eligible[orig] =
                    group_pass.column_converged[local] && !group_pass.column_broken_down[local];
                add_scaled_column<Pack>(solution, static_cast<std::size_t>(orig), *correction, local, magnitude_type{1});
            }
            timings.pack_unpack_seconds += elapsed_seconds(unpack_start);
        }

        iterations += pass_iterations;
        achieved_tolerance = checked_residual();
    }

    std::vector<ColumnLinearSolveStatistics> col_stats(batch_cols);
    bool converged = true;
    real_t max_col_achieved{};
    real_t max_col_rhs{};
    for (std::size_t col = 0; col < batch_cols; ++col)
    {
        const auto b_norm = precheck_rhs_norms[col];
        const auto r_norm = precheck_residual_norms[col];
        const bool finite = std::isfinite(b_norm) && std::isfinite(r_norm);
        const auto denom = std::max(b_norm, effective_floor(col));
        const auto col_achieved = !finite
            ? std::numeric_limits<real_t>::infinity()
            : static_cast<real_t>(denom > magnitude_type{} ? r_norm / denom : r_norm);
        const auto bound = std::max(
            effective_abs_tol(col),
            static_cast<magnitude_type>(effective_tol(col)) * denom);
        const bool col_conv = finite && std::isfinite(col_achieved) && r_norm <= bound;
        converged = converged && col_conv;
        if (!std::isfinite(col_achieved))
        {
            max_col_achieved = std::numeric_limits<real_t>::infinity();
        }
        else if (std::isfinite(max_col_achieved))
        {
            max_col_achieved = std::max(max_col_achieved, col_achieved);
        }
        if (finite)
        {
            max_col_rhs = std::max(max_col_rhs, static_cast<real_t>(b_norm));
        }
        else
        {
            max_col_rhs = std::numeric_limits<real_t>::infinity();
        }
        col_stats[col] = ColumnLinearSolveStatistics{
            col_conv,
            false,
            col_achieved,
            static_cast<real_t>(r_norm),
            static_cast<real_t>(b_norm),
            column_refinements[col],
            column_iterations[col]};
    }
    achieved_tolerance = column_policies.empty() ? achieved_tolerance : max_col_achieved;
    if (!std::isfinite(max_col_achieved))
    {
        achieved_tolerance = std::numeric_limits<real_t>::infinity();
    }
    rhs_norm = std::isfinite(max_col_rhs) ? max_col_rhs : rhs_norm;

    if (!converged)
    {
        report_failed_solve(
            rhs, options, residual_scaling, Belos::Unconverged, iterations);
    }
    LinearSolveStatistics result;
    result.converged = converged;
    result.iterations = iterations;
    result.achieved_tolerance = achieved_tolerance;
    result.rhs_norm = rhs_norm;
    result.execution_mode = batch_cols > 1
        ? MultiRhsExecutionMode::BatchedKrylov
        : MultiRhsExecutionMode::SingleRhs;
    result.batch_krylov_iterations = batch_cols > 1 ? iterations : 0;
    result.column_serial_iterations = 0;
    result.preconditioner_builds = d_preconditioner_setup_count - setup_before;
    result.operator_apply_calls = counting_op->calls();
    result.operator_column_applies = counting_op->column_applies();
    result.max_batch_width = counting_op->max_batch_width();
    result.timings = timings;
    result.column_statistics = std::move(col_stats);
    return result;
}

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
    * reported execution mode is ColumnSerial.
    *
    * Each RHS retains its tolerance and iteration limit. A preconditioner
    * can safely be reused within this call because its matrix is unchanged.
    */
template <TpetraTypePack Pack>
LinearSolveStatistics BelosLinearSolver<Pack>::solve_column_serial(
    const Teuchos::RCP<const operator_type>& matrix,
    const multi_vector_type& rhs, multi_vector_type& solution,
    const LinearSolverOptions& options,
    LinearResidualScaling residual_scaling,
    const std::vector<ColumnResidualPolicy>& column_policies,
    const std::vector<std::size_t>& active_indices,
    bool zero_initial_guess,
    const Teuchos::RCP<const matrix_type>& preconditioning_matrix)
{
    if (rhs.getNumVectors() != solution.getNumVectors())
    {
        throw std::invalid_argument(
            "Column-serial solve requires matching RHS and solution vector counts.");
    }
    if (d_bicgstab_rhs_workspace.is_null()
        || !d_bicgstab_rhs_workspace->getMap()->isSameAs(*rhs.getMap()))
    {
        d_bicgstab_rhs_workspace = Teuchos::rcp(
            new multi_vector_type(rhs.getMap(), 1, false));
    }
    if (d_bicgstab_solution_workspace.is_null()
        || !d_bicgstab_solution_workspace->getMap()->isSameAs(*solution.getMap()))
    {
        d_bicgstab_solution_workspace = Teuchos::rcp(
            new multi_vector_type(solution.getMap(), 1, false));
    }

    const std::size_t num_cols = rhs.getNumVectors();
    LinearSolveStatistics combined;
    combined.converged = true;
    combined.execution_mode = MultiRhsExecutionMode::ColumnSerial;
    combined.column_statistics.assign(
        num_cols, ColumnLinearSolveStatistics{true, true, real_t{}, real_t{}, real_t{}, 0});

    auto column_options = options;
    for (const std::size_t column : active_indices)
    {
        const auto pack_start = std::chrono::steady_clock::now();
        {
            const auto source = rhs.getData(column);
            auto destination = d_bicgstab_rhs_workspace->getDataNonConst(0);
            std::copy(source.begin(), source.end(), destination.begin());
        }
        if (!zero_initial_guess)
        {
            const auto source = solution.getData(column);
            auto destination = d_bicgstab_solution_workspace->getDataNonConst(0);
            std::copy(source.begin(), source.end(), destination.begin());
        }
        combined.timings.pack_unpack_seconds += elapsed_seconds(pack_start);

        std::vector<ColumnResidualPolicy> single_policy;
        if (!column_policies.empty())
        {
            single_policy.push_back(column_policies[column]);
        }
        const auto statistics = solve_contiguous_batch(
            matrix, *d_bicgstab_rhs_workspace, *d_bicgstab_solution_workspace,
            column_options, residual_scaling, single_policy, zero_initial_guess,
            preconditioning_matrix);

        const auto unpack_start = std::chrono::steady_clock::now();
        {
            const auto source = d_bicgstab_solution_workspace->getData(0);
            auto destination = solution.getDataNonConst(column);
            std::copy(source.begin(), source.end(), destination.begin());
        }
        combined.timings.pack_unpack_seconds += elapsed_seconds(unpack_start);

        combined.converged = combined.converged && statistics.converged;
        combined.iterations += statistics.iterations;
        combined.column_serial_iterations += statistics.iterations;
        combined.achieved_tolerance = std::max(
            combined.achieved_tolerance, statistics.achieved_tolerance);
        combined.rhs_norm = std::max(combined.rhs_norm, statistics.rhs_norm);
        combined.preconditioner_builds += statistics.preconditioner_builds;
        combined.operator_apply_calls += statistics.operator_apply_calls;
        combined.operator_column_applies += statistics.operator_column_applies;
        combined.max_batch_width = std::max(combined.max_batch_width, statistics.max_batch_width);
        combined.timings.preconditioner_setup_seconds +=
            statistics.timings.preconditioner_setup_seconds;
        combined.timings.solve_seconds += statistics.timings.solve_seconds;
        combined.timings.residual_check_seconds +=
            statistics.timings.residual_check_seconds;
        if (!statistics.column_statistics.empty())
        {
            combined.column_statistics[column] = statistics.column_statistics[0];
        }
        if (options.preconditioner == LinearPreconditioner::None
            || !d_preconditioner.is_null())
        {
            column_options.reuse_preconditioner = true;
        }
    }
    return combined;
}


/**
* @brief Build, reuse, or remove the configured right preconditioner.
* @throws std::invalid_argument If the selection is unknown or a
*         matrix-based preconditioner is requested for a non-CRS operator.
*/
template <TpetraTypePack Pack>
void BelosLinearSolver<Pack>::configure_preconditioner(
    const Teuchos::RCP<const operator_type>& matrix,
    const LinearSolverOptions& options,
    const Teuchos::RCP<const matrix_type>& preconditioning_matrix)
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
            std::string(to_string(options.preconditioner))
            + " preconditioning requires a Tpetra::CrsMatrix operator.");
    }

    const auto can_reuse =
        options.reuse_preconditioner
        && !d_preconditioner.is_null()
        && !d_preconditioner_operator.is_null()
        && d_preconditioner_operator.getRawPtr() == crs_matrix.getRawPtr()
        && d_preconditioner_kind.has_value()
        && *d_preconditioner_kind == options.preconditioner;
    if (can_reuse)
    {
        if (!d_problem.is_null())
        {
            d_problem->setRightPrec(d_preconditioner);
        }
        return;
    }

    switch (options.preconditioner)
    {
        case LinearPreconditioner::DIC:
            d_preconditioner = Teuchos::rcp(
                new detail::DICPreconditioner<Pack>(*crs_matrix));
            break;
        case LinearPreconditioner::GaussSeidel:
        case LinearPreconditioner::SymmetricGaussSeidel:
            d_preconditioner = create_ifpack2_preconditioner(
                crs_matrix, "RELAXATION",
                [&options](Teuchos::ParameterList& parameters)
                {
                    parameters.set("relaxation: type",
                        options.preconditioner
                                == LinearPreconditioner::GaussSeidel
                            ? "Gauss-Seidel" : "Symmetric Gauss-Seidel");
                    parameters.set("relaxation: sweeps", 1);
                    parameters.set("relaxation: damping factor", scalar_type{1});
                    parameters.set("relaxation: zero starting solution", true);
                });
            break;
        case LinearPreconditioner::Jacobi:
            d_preconditioner =
                create_ifpack2_preconditioner(
                    crs_matrix, "RELAXATION",
                    [](Teuchos::ParameterList& parameters)
                    {
                        parameters.set(
                            "relaxation: type", "Jacobi");
                        parameters.set(
                            "relaxation: sweeps", 1);
                        parameters.set(
                            "relaxation: damping factor",
                            scalar_type{1});
                        parameters.set(
                            "relaxation: zero starting solution",
                            true);
                    });
            break;
        case LinearPreconditioner::ILU0:
            d_preconditioner =
                create_ifpack2_preconditioner(
                    crs_matrix, "RILUK",
                    [](Teuchos::ParameterList& parameters)
                    {
                        parameters.set(
                            "fact: iluk level-of-fill", 0);
                    });
            break;
        case LinearPreconditioner::ILUT:
            d_preconditioner =
                create_ifpack2_preconditioner(
                    crs_matrix, "ILUT",
                    [](Teuchos::ParameterList& parameters)
                    {
                        parameters.set(
                            "fact: ilut level-of-fill", 1.0);
                        parameters.set(
                            "fact: drop tolerance",
                            magnitude_type{1.0e-4});
                    });
            break;
        case LinearPreconditioner::MueLu:
        case LinearPreconditioner::MueLuSymmetric:
        {
            // The policy is fixed, but parsing it builds a sizeable factory
            // tree. Retain that configuration for the exact same map/comm;
            // every numeric setup still gets a fresh hierarchy and factors.
            if (d_muelu_factory.is_null() ||
                d_muelu_map.get() != crs_matrix->getDomainMap().get() ||
                d_muelu_kind != options.preconditioner)
            {
                Teuchos::ParameterList parameters;
                parameters.set("verbosity", "none");
                parameters.set("coarse: max size", 64);
                parameters.set("smoother: type", "RELAXATION");
                parameters.sublist("smoother: params").set(
                    "relaxation: type", "Jacobi");
                parameters.set("coarse: type", "RELAXATION");
                parameters.sublist("coarse: params").set(
                    "relaxation: type", "Jacobi");
                parameters.sublist("coarse: params").set(
                    "relaxation: sweeps", 4);
                if (options.preconditioner == LinearPreconditioner::MueLuSymmetric)
                {
                    parameters.set("multigrid algorithm", "sa");
                    parameters.set("problem: symmetric", true);
                    parameters.set("transpose: use implicit", true);
                    parameters.set("smoother: pre or post", "both");
                    parameters.sublist("smoother: params").set(
                        "relaxation: type", "Symmetric Gauss-Seidel");
                    parameters.sublist("smoother: params").set("relaxation: sweeps", 1);
                    parameters.sublist("smoother: params").set("relaxation: damping factor", scalar_type{1});
                    parameters.set("coarse: type", "KLU2");
                    parameters.remove("coarse: params");
                }
                d_muelu_factory = Teuchos::rcp(new muelu_factory_type(
                    parameters, crs_matrix->getDomainMap()->getComm()));
                d_muelu_map = crs_matrix->getDomainMap();
                d_muelu_kind = options.preconditioner;
                ++d_muelu_configuration_count;
            }

            auto mutable_matrix =
                Teuchos::rcp_const_cast<matrix_type>(crs_matrix);
            auto xpetra_matrix = Xpetra::toXpetra(mutable_matrix);
            auto hierarchy = d_muelu_factory->CreateHierarchy(xpetra_matrix->getObjectLabel());
            hierarchy->setlib(xpetra_matrix->getDomainMap()->lib());
            hierarchy->GetLevel(0)->Set("A", xpetra_matrix);
            hierarchy->SetProcRankVerbose(xpetra_matrix->getDomainMap()->getComm()->getRank());
            d_muelu_factory->SetupHierarchy(*hierarchy);
            d_preconditioner = Teuchos::rcp(new MueLu::TpetraOperator<scalar_type,
                typename Pack::local_ordinal_type, typename Pack::global_ordinal_type,
                typename Pack::node_type>(hierarchy));
            break;
        }
        case LinearPreconditioner::None:
            throw std::logic_error(
                "BelosLinearSolver reached disabled preconditioner setup.");
        default:
            throw std::invalid_argument(
                "BelosLinearSolver received an unknown preconditioner.");
    }

    d_preconditioner_operator = crs_matrix;
    d_preconditioner_kind = options.preconditioner;
    ++d_preconditioner_setup_count;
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
template <TpetraTypePack Pack>
template<class Configure>
Teuchos::RCP<const typename BelosLinearSolver<Pack>::operator_type>
BelosLinearSolver<Pack>::create_ifpack2_preconditioner(
    const Teuchos::RCP<const matrix_type>& matrix,
    const std::string& factory_name,
    Configure&& configure_parameters) const
{
    Teuchos::ParameterList parameters;
    std::forward<Configure>(configure_parameters)(parameters);
    auto preconditioner =
        Ifpack2::Factory::create(factory_name, matrix);
    preconditioner->setParameters(parameters);
    preconditioner->initialize();
    preconditioner->compute();
    return Teuchos::rcp_implicit_cast<const operator_type>(
        preconditioner);
}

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
void BelosLinearSolver<Pack>::report_failed_solve(
    const multi_vector_type& rhs,
    const LinearSolverOptions& options,
    LinearResidualScaling residual_scaling,
    Belos::ReturnType return_status,
    int iterations) const
{
    Teuchos::Array<magnitude_type> rhs_norms(rhs.getNumVectors());
    Teuchos::Array<magnitude_type> residual_norms(rhs.getNumVectors());
    rhs.norm2(rhs_norms());
    residual_workspace(rhs).norm2(residual_norms());
    if (rhs.getMap()->getComm()->getRank() != 0)
        return;

    std::ostringstream message;
    message.precision(std::numeric_limits<real_t>::max_digits10);
    message << "BelosLinearSolver " << to_string(options.backend) << '/'
            << to_string(options.preconditioner)
            << " failed explicit residual check: Belos="
            << (return_status == Belos::Converged ? "converged" : "unconverged")
            << " iterations=" << iterations
            << " tolerance=" << options.tolerance << '\n';
    for (std::size_t column = 0; column < rhs.getNumVectors(); ++column)
    {
        const auto denominator = std::max(rhs_norms[column],
            static_cast<magnitude_type>(residual_scaling.rhs_norm_floor));
        const auto scaled = denominator > magnitude_type{}
            ? residual_norms[column] / denominator : residual_norms[column];
        message << "  RHS " << column << ": norm=" << rhs_norms[column]
                << " residual=" << residual_norms[column]
                << " scaled=" << scaled << '\n';
    }
    std::cerr << message.str();
}

template <TpetraTypePack Pack>
void BelosLinearSolver<Pack>::validate_residual_scaling(
    const LinearResidualScaling& residual_scaling)
{
    if (!std::isfinite(residual_scaling.rhs_norm_floor)
        || residual_scaling.rhs_norm_floor < real_t{})
    {
        throw std::invalid_argument(
            "BelosLinearSolver requires a finite non-negative RHS "
            "norm floor.");
    }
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

template <TpetraTypePack Pack>
void BelosLinearSolver<Pack>::invalidate_preconditioner()
{
    d_preconditioner = Teuchos::null;
    d_preconditioner_operator = Teuchos::null;
    d_preconditioner_kind.reset();
    if (!d_problem.is_null())
    {
        d_problem->setRightPrec(Teuchos::null);
    }
}

template <TpetraTypePack Pack>
bool BelosLinearSolver<Pack>::accurate_crs_residual(const Teuchos::RCP<const operator_type>& matrix,
    const multi_vector_type& rhs, const multi_vector_type& solution) const
{
    if constexpr (!std::is_floating_point_v<scalar_type>) return false;
    else
    {
        // A scaled CRS wrapper defeats the plain matrix dynamic cast, so
        // unwrap it explicitly: the compensated row loop then runs on the
        // wrapped matrix with the scale applied once per term, matching
        // Tpetra's alpha*(A*x) convention.
        const auto scaled = Teuchos::rcp_dynamic_cast<
            const detail::ScaledLinearOperator<Pack>>(matrix, false);
        const auto crs = scaled.is_null()
            ? Teuchos::rcp_dynamic_cast<const matrix_type>(matrix)
            : scaled->scaled_crs_matrix();
        const scalar_type crs_scale = scaled.is_null()
            ? scalar_type{1} : scaled->crs_scale();
        const auto comm = rhs.getMap()->getComm();
        int local_supported = !crs.is_null() && crs->isFillComplete();
        int supported = 0;
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, 1, &local_supported, &supported);
        if (!supported) return false;
        if (!crs->getRowMap()->isSameAs(*rhs.getMap())
            || !crs->getRangeMap()->isSameAs(*rhs.getMap())
            || !crs->getDomainMap()->isSameAs(*solution.getMap())) return false;
        const auto importer = crs->getCrsGraph()->getImporter();
        const int has_importer = !importer.is_null();
        int minimum_importer = 0, maximum_importer = 0;
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, 1, &has_importer, &minimum_importer);
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &has_importer, &maximum_importer);
        if (minimum_importer != maximum_importer) return false;
        Teuchos::RCP<multi_vector_type> imported;
        const multi_vector_type* column_solution = &solution;
        if (has_importer)
        {
            imported = Teuchos::rcp(new multi_vector_type(crs->getColMap(), solution.getNumVectors()));
            imported->doImport(solution, *importer, Tpetra::INSERT);
            column_solution = imported.get();
        }
        else if (!crs->getColMap()->isSameAs(*solution.getMap())) return false;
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

template <TpetraTypePack Pack>
real_t BelosLinearSolver<Pack>::true_relative_residual(
    const Teuchos::RCP<const operator_type>& matrix,
    const multi_vector_type& rhs,
    const multi_vector_type& solution,
    LinearResidualScaling residual_scaling,
    real_t* maximum_rhs_norm) const
{
    validate_residual_scaling(residual_scaling);
    auto& residual = residual_workspace(rhs);
    residual.update(
        scalar_type{1}, rhs, scalar_type{0});
    matrix->apply(
        solution, residual, Teuchos::NO_TRANS,
        scalar_type{-1}, scalar_type{1});

    return residual_relative_norm(rhs, residual_scaling, maximum_rhs_norm);
}

template <TpetraTypePack Pack>
real_t BelosLinearSolver<Pack>::residual_relative_norm(const multi_vector_type& rhs,
    LinearResidualScaling residual_scaling, real_t* maximum_rhs_norm) const
{
    validate_residual_scaling(residual_scaling);
    const auto& residual = residual_workspace(rhs);

    Teuchos::Array<magnitude_type> rhs_norms(
        rhs.getNumVectors());
    Teuchos::Array<magnitude_type> residual_norms(
        residual.getNumVectors());
    rhs.norm2(rhs_norms());
    residual.norm2(residual_norms());

    magnitude_type maximum{};
    magnitude_type largest_rhs_norm{};
    for (std::size_t column = 0;
         column < rhs.getNumVectors();
         ++column)
    {
        const auto rhs_norm = rhs_norms[column];
        const auto residual_norm = residual_norms[column];
        if (!std::isfinite(rhs_norm)
            || !std::isfinite(residual_norm))
        {
            if (maximum_rhs_norm != nullptr)
            {
                *maximum_rhs_norm =
                    std::numeric_limits<real_t>::infinity();
            }
            return std::numeric_limits<real_t>::infinity();
        }
        largest_rhs_norm =
            std::max(largest_rhs_norm, rhs_norm);
        const auto denominator = std::max(
            rhs_norm,
            static_cast<magnitude_type>(
                residual_scaling.rhs_norm_floor));
        const auto scaled =
            denominator > magnitude_type{}
                ? residual_norm / denominator
                : residual_norm;
        if (!std::isfinite(scaled))
        {
            return std::numeric_limits<real_t>::infinity();
        }
        maximum = std::max(maximum, scaled);
    }
    if (maximum_rhs_norm != nullptr)
    {
        *maximum_rhs_norm =
            static_cast<real_t>(largest_rhs_norm);
    }
    return static_cast<real_t>(maximum);
}

template <TpetraTypePack Pack>
void BelosLinearSolver<Pack>::prepare_initial_guess(
    const Teuchos::RCP<const operator_type>& matrix,
    const multi_vector_type& rhs,
    multi_vector_type& solution) const
{
    auto& residual = residual_workspace(rhs);
    residual.update(
        scalar_type{1}, rhs, scalar_type{0});
    matrix->apply(
        solution, residual, Teuchos::NO_TRANS,
        scalar_type{-1}, scalar_type{1});

    Teuchos::Array<magnitude_type> rhs_norms(
        rhs.getNumVectors());
    Teuchos::Array<magnitude_type> residual_norms(
        residual.getNumVectors());
    rhs.norm2(rhs_norms());
    residual.norm2(residual_norms());

    for (std::size_t column = 0;
         column < rhs.getNumVectors();
         ++column)
    {
        if (std::isfinite(residual_norms[column])
            && residual_norms[column] <= rhs_norms[column])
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

template <TpetraTypePack Pack>
typename BelosLinearSolver<Pack>::multi_vector_type& BelosLinearSolver<Pack>::residual_workspace(
    const multi_vector_type& rhs) const
{
    if (d_residual_workspace.is_null()
        || d_residual_workspace->getNumVectors()
               != rhs.getNumVectors()
        || !d_residual_workspace->getMap()->isSameAs(
               *rhs.getMap()))
    {
        d_residual_workspace = Teuchos::rcp(
            new multi_vector_type(
                rhs.getMap(), rhs.getNumVectors(), false));
    }
    return *d_residual_workspace;
}
} // namespace SimpleFluid
