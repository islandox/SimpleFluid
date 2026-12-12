/** @file BatchedPCG.tcc
 * @brief Run a preconditioned conjugate gradient pass over active columns.
 */
#include "solvers/details/belos/BatchedKrylov.hh"

#include <Teuchos_Array.hpp>
#include <Teuchos_ArrayView.hpp>
#include <Teuchos_RCP.hpp>
#include <Teuchos_ScalarTraits.hpp>

#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace SimpleFluid
{

namespace
{

template<TpetraTypePack Pack> class BatchedPcgPass
{
    using scalar_type = typename Pack::scalar_type;
    using multi_vector_type = typename Pack::multi_vector_type;
    using operator_type = typename Pack::operator_type;
    using traits = Teuchos::ScalarTraits<scalar_type>;
    using magnitude_type = typename traits::magnitudeType;
    static constexpr magnitude_type sfmin = std::numeric_limits<magnitude_type>::min();

public:
    BatchedPcgPass(const Teuchos::RCP<const operator_type>& op, const Teuchos::RCP<const operator_type>& preconditioner,
        const multi_vector_type& pass_r0, BatchedKrylovColumns<Pack>& columns)
        : d_op(op), d_preconditioner(preconditioner), d_columns(columns), d_local_len(pass_r0.getLocalLength()),
          d_has_prec(!preconditioner.is_null())
    {
        const auto map = pass_r0.getMap();
        const auto count = d_columns.count;
        d_x = Teuchos::rcp(new multi_vector_type(map, count, true));
        d_r = Teuchos::rcp(new multi_vector_type(map, count, false));
        d_p = Teuchos::rcp(new multi_vector_type(map, count, false));
        d_ap = Teuchos::rcp(new multi_vector_type(map, count, false));
        d_z = d_has_prec ? Teuchos::rcp(new multi_vector_type(map, count, false)) : d_r;

        pack_initial_residual(pass_r0);
        d_rz_old.assign(count, scalar_type{});
    }

    int run(int max_iters)
    {
        initialize_direction();
        int iter = 0;
        while (d_columns.count > 0 && iter < max_iters)
        {
            ++iter;
            std::vector<bool> keep;
            advance_residual(iter, keep);
            if (d_columns.count == 0)
            {
                break;
            }
            check_residual(iter, keep);
            if (d_columns.count == 0)
            {
                break;
            }
            if (iter >= max_iters)
            {
                for (std::size_t a = 0; a < d_columns.count; ++a)
                {
                    d_columns.publish(a, *d_x, iter);
                }
                d_columns.count = 0;
                break;
            }
            update_direction(iter, keep);
        }
        return iter;
    }

private:
    void pack_initial_residual(const multi_vector_type& pass_r0)
    {
        for (std::size_t a = 0; a < d_columns.count; ++a)
        {
            const auto src = pass_r0.getData(d_columns.original[a]);
            auto dst = d_r->getDataNonConst(a);
            const auto inv_scale = scalar_type{1} / static_cast<scalar_type>(d_columns.scales[a]);
            for (std::size_t row = 0; row < d_local_len; ++row)
            {
                dst[row] = inv_scale * src[row];
            }
        }
    }

    void compact(const std::vector<bool>& keep, bool carry_step = false)
    {
        d_columns.count = compact_batched_columns(d_columns.count, keep,
            [&](std::size_t dst, std::size_t src)
            {
                copy_column<Pack>(*d_x, dst, *d_x, src);
                copy_column<Pack>(*d_r, dst, *d_r, src);
                copy_column<Pack>(*d_p, dst, *d_p, src);
                if (carry_step)
                {
                    copy_column<Pack>(*d_ap, dst, *d_ap, src);
                }
                d_columns.copy(dst, src);
                d_rz_old[dst] = d_rz_old[src];
                if (carry_step)
                {
                    d_alpha[dst] = d_alpha[src];
                }
            });
    }

    // Initial preconditioned residual z_0 = M^{-1} r_0, p_0 = z_0.
    void initialize_direction()
    {
        const auto count = d_columns.count;
        auto r_act = contiguous_active_view<Pack>(d_r, count);
        if (d_has_prec)
        {
            auto z_act = contiguous_active_view<Pack>(d_z, count);
            d_preconditioner->apply(*r_act, *z_act);
            d_p->assign(*z_act);
            r_act->dot(*z_act, Teuchos::arrayView(d_rz_old.data(), count));
        }
        else
        {
            d_p->assign(*r_act);
            r_act->dot(*r_act, Teuchos::arrayView(d_rz_old.data(), count));
        }

        std::vector<bool> keep(count, true);
        bool any_retired = false;
        for (std::size_t a = 0; a < count; ++a)
        {
            const auto rz_real = traits::real(d_rz_old[a]);
            if (!std::isfinite(traits::magnitude(d_rz_old[a])) || rz_real <= sfmin)
            {
                d_columns.result.column_broken_down[d_columns.original[a]] = true;
                keep[a] = false;
                any_retired = true;
            }
        }
        if (any_retired)
        {
            compact(keep);
        }
    }

    void advance_residual(int iter, std::vector<bool>& keep)
    {
        const auto count = d_columns.count;
        auto p_act = contiguous_active_view<Pack>(d_p, count);
        auto ap_act = contiguous_active_view<Pack>(d_ap, count);
        d_op->apply(*p_act, *ap_act);

        d_pAp.resize(count);
        p_act->dot(*ap_act, Teuchos::arrayView(d_pAp.data(), count));

        d_alpha.resize(count);
        keep.assign(count, true);
        bool any_retired = false;
        for (std::size_t a = 0; a < count; ++a)
        {
            const auto pAp_real = traits::real(d_pAp[a]);
            if (!std::isfinite(traits::magnitude(d_pAp[a])) || pAp_real <= sfmin)
            {
                d_columns.publish_breakdown(a, *d_x, iter);
                keep[a] = false;
                any_retired = true;
                continue;
            }
            const scalar_type alpha = d_rz_old[a] / d_pAp[a];
            if (!std::isfinite(traits::magnitude(alpha)))
            {
                d_columns.publish_breakdown(a, *d_x, iter);
                keep[a] = false;
                any_retired = true;
                continue;
            }
            d_alpha[a] = alpha;
        }
        if (any_retired)
        {
            // Both alpha and A*p are used by the survivors immediately below.
            compact(keep, /*carry_step=*/true);
        }

        for (std::size_t a = 0; a < d_columns.count; ++a)
        {
            const scalar_type alpha = d_alpha[a];
            auto x_vals = d_x->getDataNonConst(a);
            const auto p_vals = d_p->getData(a);
            auto r_vals = d_r->getDataNonConst(a);
            const auto ap_vals = d_ap->getData(a);
            for (std::size_t row = 0; row < d_local_len; ++row)
            {
                x_vals[row] += alpha * p_vals[row];
                r_vals[row] -= alpha * ap_vals[row];
            }
        }
    }

    // Check residual norms before preconditioning so retired columns and the
    // final iteration omit the direction update.
    void check_residual(int iter, std::vector<bool>& keep)
    {
        const auto count = d_columns.count;
        auto r_act = contiguous_active_view<Pack>(d_r, count);
        d_r_norms.resize(count);
        r_act->norm2(d_r_norms());

        keep.assign(count, true);
        bool any_retired = false;
        for (std::size_t a = 0; a < count; ++a)
        {
            if (!std::isfinite(d_r_norms[a]))
            {
                d_columns.publish_breakdown(a, *d_x, iter);
                keep[a] = false;
                any_retired = true;
            }
            else if (d_r_norms[a] <= d_columns.bounds[a])
            {
                d_columns.publish_converged(a, *d_x, iter);
                keep[a] = false;
                any_retired = true;
            }
        }
        if (any_retired)
        {
            compact(keep);
        }
    }

    void update_direction(int iter, std::vector<bool>& keep)
    {
        const auto count = d_columns.count;
        auto r_next = contiguous_active_view<Pack>(d_r, count);
        d_rz_new.resize(count);
        if (d_has_prec)
        {
            auto z_act = contiguous_active_view<Pack>(d_z, count);
            d_preconditioner->apply(*r_next, *z_act);
            r_next->dot(*z_act, Teuchos::arrayView(d_rz_new.data(), count));
        }
        else
        {
            r_next->dot(*r_next, Teuchos::arrayView(d_rz_new.data(), count));
        }

        keep.assign(count, true);
        bool any_retired = false;
        for (std::size_t a = 0; a < count; ++a)
        {
            const auto rz_real = traits::real(d_rz_new[a]);
            if (!std::isfinite(traits::magnitude(d_rz_new[a])) || rz_real < magnitude_type{} || rz_real <= sfmin)
            {
                d_columns.publish_breakdown(a, *d_x, iter);
                keep[a] = false;
                any_retired = true;
                continue;
            }
            const scalar_type beta = d_rz_new[a] / d_rz_old[a];
            if (!std::isfinite(traits::magnitude(beta)))
            {
                d_columns.publish_breakdown(a, *d_x, iter);
                keep[a] = false;
                any_retired = true;
                continue;
            }
            const auto z_vals = d_z->getData(a);
            auto p_vals = d_p->getDataNonConst(a);
            for (std::size_t row = 0; row < d_local_len; ++row)
            {
                p_vals[row] = z_vals[row] + beta * p_vals[row];
            }
            d_rz_old[a] = d_rz_new[a];
        }
        if (any_retired)
        {
            compact(keep);
        }
    }

    const Teuchos::RCP<const operator_type>& d_op;
    const Teuchos::RCP<const operator_type>& d_preconditioner;
    BatchedKrylovColumns<Pack>& d_columns;
    const std::size_t d_local_len;
    const bool d_has_prec;
    Teuchos::RCP<multi_vector_type> d_x;
    Teuchos::RCP<multi_vector_type> d_r;
    Teuchos::RCP<multi_vector_type> d_p;
    Teuchos::RCP<multi_vector_type> d_ap;
    Teuchos::RCP<multi_vector_type> d_z;
    std::vector<scalar_type> d_rz_old;
    std::vector<scalar_type> d_pAp;
    std::vector<scalar_type> d_rz_new;
    Teuchos::Array<magnitude_type> d_r_norms;
    std::vector<scalar_type> d_alpha;
};

template<TpetraTypePack Pack>
BatchedPassResult<Pack> run_batched_pcg_pass(const Teuchos::RCP<const typename Pack::operator_type>& op,
    const Teuchos::RCP<const typename Pack::operator_type>& preconditioner,
    const typename Pack::multi_vector_type& pass_r0, typename Pack::multi_vector_type& pass_sol,
    const std::vector<typename Teuchos::ScalarTraits<typename Pack::scalar_type>::magnitudeType>& bounds, int max_iters)
{
    using magnitude_type = typename Teuchos::ScalarTraits<typename Pack::scalar_type>::magnitudeType;
    const auto width = pass_r0.getNumVectors();
    auto out = make_batched_pass_result<Pack>(width);
    if (width == 0 || max_iters <= 0)
    {
        return out;
    }

    Teuchos::Array<magnitude_type> r0_norms(width);
    pass_r0.norm2(r0_norms());
    BatchedKrylovColumns<Pack> columns(pass_sol, out);
    columns.select(r0_norms, bounds);
    if (columns.count > 0)
    {
        BatchedPcgPass<Pack> pass(op, preconditioner, pass_r0, columns);
        out.batch_iterations = pass.run(max_iters);
    }
    return out;
}

} // namespace

} // namespace SimpleFluid
