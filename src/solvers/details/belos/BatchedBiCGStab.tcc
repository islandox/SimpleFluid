/** @file BatchedBiCGStab.tcc
 * @brief Run a BiCGStab pass with independent convergence and breakdown checks per column.
 */
#include "solvers/details/belos/BatchedKrylov.hh"

#include <Teuchos_Array.hpp>
#include <Teuchos_ArrayView.hpp>
#include <Teuchos_RCP.hpp>
#include <Teuchos_ScalarTraits.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace SimpleFluid
{

namespace
{

template<TpetraTypePack Pack> class BatchedBiCGStabPass
{
    using scalar_type = typename Pack::scalar_type;
    using multi_vector_type = typename Pack::multi_vector_type;
    using operator_type = typename Pack::operator_type;
    using traits = Teuchos::ScalarTraits<scalar_type>;
    using magnitude_type = typename traits::magnitudeType;
    static constexpr magnitude_type sfmin = std::numeric_limits<magnitude_type>::min();
    static constexpr magnitude_type eps = std::numeric_limits<magnitude_type>::epsilon();

public:
    BatchedBiCGStabPass(const Teuchos::RCP<const operator_type>& op,
        const Teuchos::RCP<const operator_type>& preconditioner, const multi_vector_type& pass_r0,
        BatchedKrylovColumns<Pack>& columns, std::vector<magnitude_type>&& scaled_norms)
        : d_op(op), d_preconditioner(preconditioner), d_columns(columns), d_local_len(pass_r0.getLocalLength()),
          d_has_prec(!preconditioner.is_null()), d_r_norms(std::move(scaled_norms))
    {
        const auto map = pass_r0.getMap();
        const auto count = d_columns.count;
        d_x = Teuchos::rcp(new multi_vector_type(map, count, true));
        d_r = Teuchos::rcp(new multi_vector_type(map, count, false));
        d_rhat = Teuchos::rcp(new multi_vector_type(map, count, false));
        d_p = Teuchos::rcp(new multi_vector_type(map, count, true));
        d_v = Teuchos::rcp(new multi_vector_type(map, count, true));
        d_s = Teuchos::rcp(new multi_vector_type(map, count, false));
        d_t = Teuchos::rcp(new multi_vector_type(map, count, false));
        d_y = d_has_prec ? Teuchos::rcp(new multi_vector_type(map, count, false)) : d_p;
        d_z = d_has_prec ? Teuchos::rcp(new multi_vector_type(map, count, false)) : d_s;

        pack_initial_residuals(pass_r0);
        d_rho_old.assign(count, scalar_type{1});
        d_alpha.assign(count, scalar_type{1});
        d_omega.assign(count, scalar_type{1});
    }

    int run(int max_iters)
    {
        int iter = 0;
        while (d_columns.count > 0 && iter < max_iters)
        {
            ++iter;
            std::vector<bool> keep;
            update_direction(iter, keep);
            if (d_columns.count == 0)
            {
                break;
            }
            update_intermediate_residual(iter, keep);
            if (d_columns.count == 0)
            {
                break;
            }
            check_half_step(iter, keep);
            if (d_columns.count == 0)
            {
                break;
            }
            stabilize_residual(iter, keep);
            if (d_columns.count == 0)
            {
                break;
            }
            check_residual(iter, max_iters, keep);
        }
        return iter;
    }

private:
    enum class Compaction
    {
        Recurrence,
        BeforeDirectionUpdate,
        AfterDirectionApply,
        AfterHalfStep,
    };

    void pack_initial_residuals(const multi_vector_type& pass_r0)
    {
        for (std::size_t a = 0; a < d_columns.count; ++a)
        {
            const auto src = pass_r0.getData(d_columns.original[a]);
            auto r_dst = d_r->getDataNonConst(a);
            auto rhat_dst = d_rhat->getDataNonConst(a);
            const scalar_type inv_scale = scalar_type{1} / static_cast<scalar_type>(d_columns.scales[a]);
            const scalar_type inv_rhat = scalar_type{1} / static_cast<scalar_type>(d_r_norms[a]);
            for (std::size_t row = 0; row < d_local_len; ++row)
            {
                const scalar_type r_scaled = inv_scale * src[row];
                r_dst[row] = r_scaled;
                rhat_dst[row] = inv_rhat * r_scaled;
            }
        }
    }

    void compact(const std::vector<bool>& keep, Compaction stage = Compaction::Recurrence)
    {
        const bool carry_y = (stage == Compaction::AfterDirectionApply || stage == Compaction::AfterHalfStep);
        const bool carry_s = (stage == Compaction::AfterHalfStep);
        d_columns.count = compact_batched_columns(d_columns.count, keep,
            [&](std::size_t dst, std::size_t src)
            {
                copy_column<Pack>(*d_x, dst, *d_x, src);
                copy_column<Pack>(*d_r, dst, *d_r, src);
                copy_column<Pack>(*d_rhat, dst, *d_rhat, src);
                copy_column<Pack>(*d_p, dst, *d_p, src);
                copy_column<Pack>(*d_v, dst, *d_v, src);
                if (carry_y && d_has_prec)
                {
                    copy_column<Pack>(*d_y, dst, *d_y, src);
                }
                if (carry_s)
                {
                    copy_column<Pack>(*d_s, dst, *d_s, src);
                }
                d_columns.copy(dst, src);
                d_r_norms[dst] = d_r_norms[src];
                d_rho_old[dst] = d_rho_old[src];
                d_alpha[dst] = d_alpha[src];
                d_omega[dst] = d_omega[src];
                if (stage != Compaction::Recurrence)
                {
                    d_rho_new[dst] = d_rho_new[src];
                }
                if (stage == Compaction::BeforeDirectionUpdate)
                {
                    d_beta[dst] = d_beta[src];
                }
            });
    }

    void update_direction(int iter, std::vector<bool>& keep)
    {
        const auto count = d_columns.count;
        auto r_act = contiguous_active_view<Pack>(d_r, count);
        auto rhat_act = contiguous_active_view<Pack>(d_rhat, count);
        d_rho_new.resize(count);
        r_act->dot(*rhat_act, Teuchos::arrayView(d_rho_new.data(), count));

        d_beta.resize(count);
        keep.assign(count, true);
        bool any_retired = false;
        for (std::size_t a = 0; a < count; ++a)
        {
            const auto rho_mag = traits::magnitude(d_rho_new[a]);
            const auto rho_floor = std::max(sfmin, eps * eps * d_r_norms[a]);
            if (!std::isfinite(rho_mag) || rho_mag <= rho_floor || !std::isfinite(traits::magnitude(d_rho_old[a])) ||
                traits::magnitude(d_rho_old[a]) <= sfmin || !std::isfinite(traits::magnitude(d_omega[a])) ||
                traits::magnitude(d_omega[a]) <= sfmin)
            {
                d_columns.publish_breakdown(a, *d_x, iter);
                keep[a] = false;
                any_retired = true;
                continue;
            }
            const scalar_type beta = (d_rho_new[a] / d_rho_old[a]) * (d_alpha[a] / d_omega[a]);
            if (!std::isfinite(traits::magnitude(beta)))
            {
                d_columns.publish_breakdown(a, *d_x, iter);
                keep[a] = false;
                any_retired = true;
                continue;
            }
            d_beta[a] = beta;
        }
        if (any_retired)
        {
            compact(keep, Compaction::BeforeDirectionUpdate);
        }

        for (std::size_t a = 0; a < d_columns.count; ++a)
        {
            const scalar_type beta = d_beta[a];
            const scalar_type omega = d_omega[a];
            const auto r_vals = d_r->getData(a);
            auto p_vals = d_p->getDataNonConst(a);
            const auto v_vals = d_v->getData(a);
            for (std::size_t row = 0; row < d_local_len; ++row)
            {
                p_vals[row] = r_vals[row] + beta * (p_vals[row] - omega * v_vals[row]);
            }
        }
    }

    void update_intermediate_residual(int iter, std::vector<bool>& keep)
    {
        const auto count = d_columns.count;
        auto p_act = contiguous_active_view<Pack>(d_p, count);
        auto v_act = contiguous_active_view<Pack>(d_v, count);
        if (d_has_prec)
        {
            auto y_act = contiguous_active_view<Pack>(d_y, count);
            d_preconditioner->apply(*p_act, *y_act);
            d_op->apply(*y_act, *v_act);
        }
        else
        {
            d_op->apply(*p_act, *v_act);
        }

        auto rhat_after_p = contiguous_active_view<Pack>(d_rhat, count);
        d_rhat_v.resize(count);
        d_v_norms.resize(count);
        v_act->dot(*rhat_after_p, Teuchos::arrayView(d_rhat_v.data(), count));
        v_act->norm2(d_v_norms());

        keep.assign(count, true);
        bool any_retired = false;
        for (std::size_t a = 0; a < count; ++a)
        {
            const auto rv_mag = traits::magnitude(d_rhat_v[a]);
            const auto rv_floor = std::max(sfmin, eps * eps * d_v_norms[a]);
            if (!std::isfinite(rv_mag) || !std::isfinite(d_v_norms[a]) || rv_mag <= rv_floor)
            {
                d_columns.publish_breakdown(a, *d_x, iter);
                keep[a] = false;
                any_retired = true;
                continue;
            }
            const scalar_type alpha = d_rho_new[a] / d_rhat_v[a];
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
            compact(keep, Compaction::AfterDirectionApply);
        }

        for (std::size_t a = 0; a < d_columns.count; ++a)
        {
            const scalar_type alpha = d_alpha[a];
            const auto r_vals = d_r->getData(a);
            const auto v_vals = d_v->getData(a);
            auto s_vals = d_s->getDataNonConst(a);
            for (std::size_t row = 0; row < d_local_len; ++row)
            {
                s_vals[row] = r_vals[row] - alpha * v_vals[row];
            }
        }
    }

    // Retire converged half-steps before applying the preconditioner or A to s.
    void check_half_step(int iter, std::vector<bool>& keep)
    {
        const auto count = d_columns.count;
        auto s_act = contiguous_active_view<Pack>(d_s, count);
        d_s_norms.resize(count);
        s_act->norm2(d_s_norms());

        keep.assign(count, true);
        bool any_retired = false;
        for (std::size_t a = 0; a < count; ++a)
        {
            if (!std::isfinite(d_s_norms[a]))
            {
                d_columns.publish_breakdown(a, *d_x, iter);
                keep[a] = false;
                any_retired = true;
            }
            else if (d_s_norms[a] <= d_columns.bounds[a])
            {
                const scalar_type alpha = d_alpha[a];
                auto x_vals = d_x->getDataNonConst(a);
                const auto y_vals = d_y->getData(a);
                for (std::size_t row = 0; row < d_local_len; ++row)
                {
                    x_vals[row] += alpha * y_vals[row];
                }
                d_columns.publish_converged(a, *d_x, iter);
                keep[a] = false;
                any_retired = true;
            }
        }
        if (any_retired)
        {
            std::size_t dst = 0;
            for (std::size_t src = 0; src < count; ++src)
            {
                if (keep[src])
                {
                    d_s_norms[dst++] = d_s_norms[src];
                }
            }
            compact(keep, Compaction::AfterHalfStep);
        }
    }

    void stabilize_residual(int iter, std::vector<bool>& keep)
    {
        const auto count = d_columns.count;
        auto s_surv = contiguous_active_view<Pack>(d_s, count);
        auto t_act = contiguous_active_view<Pack>(d_t, count);
        if (d_has_prec)
        {
            auto z_act = contiguous_active_view<Pack>(d_z, count);
            d_preconditioner->apply(*s_surv, *z_act);
            d_op->apply(*z_act, *t_act);
        }
        else
        {
            d_op->apply(*s_surv, *t_act);
        }

        d_tT.resize(count);
        d_tS.resize(count);
        t_act->dot(*t_act, Teuchos::arrayView(d_tT.data(), count));
        s_surv->dot(*t_act, Teuchos::arrayView(d_tS.data(), count));

        keep.assign(count, true);
        bool any_retired = false;
        d_next_r_norms.resize(count);
        d_omega_stagnated.assign(count, false);
        for (std::size_t a = 0; a < count; ++a)
        {
            const auto tT_mag = traits::magnitude(d_tT[a]);
            const auto tS_mag = traits::magnitude(d_tS[a]);
            // A tiny operator can give a resolvable (t,t). Use a relative
            // scale for stagnation and reserve breakdown for an unusable dot product.
            if (!std::isfinite(tT_mag) || !std::isfinite(tS_mag) || tT_mag <= sfmin)
            {
                d_columns.publish_breakdown(a, *d_x, iter);
                keep[a] = false;
                any_retired = true;
                continue;
            }
            const scalar_type omega = d_tS[a] / d_tT[a];
            const auto omega_mag = traits::magnitude(omega);
            if (!std::isfinite(omega_mag))
            {
                d_columns.publish_breakdown(a, *d_x, iter);
                keep[a] = false;
                any_retired = true;
                continue;
            }
            const auto tS_floor = std::max(sfmin, eps * eps * d_s_norms[a] * std::sqrt(tT_mag));
            d_omega_stagnated[a] = (omega_mag <= sfmin) || (tS_mag <= tS_floor);
            d_omega[a] = omega;
            const scalar_type alpha = d_alpha[a];
            auto x_vals = d_x->getDataNonConst(a);
            const auto y_vals = d_y->getData(a);
            const auto z_vals = d_z->getData(a);
            const auto s_vals = d_s->getData(a);
            const auto t_vals = d_t->getData(a);
            auto r_vals = d_r->getDataNonConst(a);
            for (std::size_t row = 0; row < d_local_len; ++row)
            {
                x_vals[row] += alpha * y_vals[row] + omega * z_vals[row];
                r_vals[row] = s_vals[row] - omega * t_vals[row];
            }
            d_rho_old[a] = d_rho_new[a];
        }
        if (any_retired)
        {
            std::size_t dst = 0;
            for (std::size_t src = 0; src < count; ++src)
            {
                if (keep[src])
                {
                    d_omega_stagnated[dst++] = d_omega_stagnated[src];
                }
            }
            compact(keep);
        }
    }

    void check_residual(int iter, int max_iters, std::vector<bool>& keep)
    {
        const auto count = d_columns.count;
        auto r_end = contiguous_active_view<Pack>(d_r, count);
        d_next_r_norms.resize(count);
        r_end->norm2(d_next_r_norms());

        keep.assign(count, true);
        bool any_retired = false;
        for (std::size_t a = 0; a < count; ++a)
        {
            d_r_norms[a] = d_next_r_norms[a];
            if (!std::isfinite(d_next_r_norms[a]))
            {
                d_columns.publish_breakdown(a, *d_x, iter);
                keep[a] = false;
                any_retired = true;
            }
            else if (d_next_r_norms[a] <= d_columns.bounds[a])
            {
                d_columns.publish_converged(a, *d_x, iter);
                keep[a] = false;
                any_retired = true;
            }
            else if (d_omega_stagnated[a])
            {
                // The next direction update would divide by the stagnated omega.
                d_columns.publish_breakdown(a, *d_x, iter);
                keep[a] = false;
                any_retired = true;
            }
            else if (iter >= max_iters)
            {
                d_columns.publish(a, *d_x, iter);
                keep[a] = false;
                any_retired = true;
            }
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
    Teuchos::RCP<multi_vector_type> d_rhat;
    Teuchos::RCP<multi_vector_type> d_p;
    Teuchos::RCP<multi_vector_type> d_v;
    Teuchos::RCP<multi_vector_type> d_s;
    Teuchos::RCP<multi_vector_type> d_t;
    Teuchos::RCP<multi_vector_type> d_y;
    Teuchos::RCP<multi_vector_type> d_z;
    std::vector<magnitude_type> d_r_norms;
    std::vector<scalar_type> d_rho_old;
    std::vector<scalar_type> d_alpha;
    std::vector<scalar_type> d_omega;
    std::vector<scalar_type> d_rho_new;
    std::vector<scalar_type> d_beta;
    std::vector<scalar_type> d_rhat_v;
    std::vector<scalar_type> d_tT;
    std::vector<scalar_type> d_tS;
    Teuchos::Array<magnitude_type> d_v_norms;
    Teuchos::Array<magnitude_type> d_s_norms;
    Teuchos::Array<magnitude_type> d_next_r_norms;
    std::vector<bool> d_omega_stagnated;
};

template<TpetraTypePack Pack>
BatchedPassResult<Pack> run_batched_bicgstab_pass(const Teuchos::RCP<const typename Pack::operator_type>& op,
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
    std::vector<magnitude_type> scaled_norms;
    columns.select(r0_norms, bounds, &scaled_norms);
    if (columns.count > 0)
    {
        BatchedBiCGStabPass<Pack> pass(op, preconditioner, pass_r0, columns, std::move(scaled_norms));
        out.batch_iterations = pass.run(max_iters);
    }
    return out;
}

} // namespace

} // namespace SimpleFluid
