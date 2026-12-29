/** @file LowMachPressurePredictor.hh
 * @brief Bounded semismooth Newton iteration on a frozen pressure graph.
 */
#pragma once

#include "parallel/CollectiveAgreement.hh"
#include "solvers/details/LowMachGasResponse.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <vector>

namespace SimpleFluid::Reacting::vented_detail
{
struct SIMPLEFLUID_SOLVERS_LOCAL PressurePredictor
{
    std::span<const GasResponse> response;
    std::span<const double> fixed;
    size_t phase_count;
    double dt;
    std::span<const PressureInterval> intervals{};
    double tolerance = 0.; ///< Dimensionless volume error. Zero selects exact piecewise-linear verification.

    // The volume mode of the first grounded solve is held along its
    // chord from zero, including the eliminated gauge row.
    std::span<const double> rhs{}, weights{};
    double volume_defect = 0.;

    [[nodiscard]] std::span<const GasResponse> phases(size_t row) const
    {
        return response.subspan(row * phase_count, phase_count);
    }

    struct Solution
    {
        int solves = 1, attempted = 1;
        bool converged = true;
        std::vector<double> pressure;
    };

    [[nodiscard]] Compression evaluate(size_t c, double dp) const
    {
        if (!std::isfinite(dp) || (!intervals.empty() && !(intervals[c].lower < dp && dp < intervals[c].upper)))
            return {.valid = false};
        return gas_response(phases(c), fixed[c], dp);
    }

    [[nodiscard]] bool crossed(size_t c, double from, double to) const
    {
        return std::ranges::any_of(phases(c), [&](const auto& phase) { return phase.crossed(from, to); });
    }

    // With H=L+diag(Q'(x)/dt), solve H s=-F(x) directly for x+s.
    // The face and border terms cancel in H x-F(x). Only the diagonal
    // and the shift (Q'(x)x-Q(x))/dt change between grounded solves.
    template<class Solve>
    [[nodiscard]] Solution refine(const Teuchos::Comm<int>& comm, std::span<const double> first, Solve&& solve) const
    {
        constexpr int limit = 8;
        constexpr double infinity = std::numeric_limits<double>::infinity();
        Solution result;
        const auto scale = [&](size_t c) { return intervals.empty() ? 1. : intervals[c].volume; };
        double local = 0., global = 0.;
        for (size_t c = 0; c < first.size(); ++c)
        {
            const auto q = evaluate(c, first[c]);
            if (!q.valid || crossed(c, 0., first[c]))
            {
                local = infinity;
                break;
            }
            if (tolerance > 0.)
                local = std::max(
                    local, std::abs(std::fma(-gas_slope(phases(c), fixed[c], 0.), first[c], q.change)) / scale(c));
        }
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &local, &global);
        if (global <= tolerance)
            return result;

        // Only the nonlinear path needs scratch. Allocate once, before
        // the loop, including on ranks without a local branch crossing.
        struct Row
        {
            Compression anchor, trial;
            double residual = 0., next_residual = 0.;
        };
        std::vector<Row> rows;
        std::vector<double> diagonal, shift, next;
        const auto allocation = SimpleFluid::detail::capture_local_failure(
            [&]
            {
                const auto n = first.size();
                rows.resize(n);
                result.pressure.resize(n);
                diagonal.resize(n);
                shift.resize(n);
                next.resize(n);
                for (size_t c = 0; c < n; ++c)
                {
                    rows[c].anchor = gas_response(phases(c), fixed[c], 0.);
                    if (!rhs.empty())
                        rows[c].residual = dt * std::fma(volume_defect, weights.empty() ? 0. : weights[c], -rhs[c]);
                }
            });
        result.converged = false;
        if (SimpleFluid::detail::any_rank_failed(comm, allocation))
            return result;
        std::span<const double> candidate = first;
        double merit = infinity;
        for (;;)
        {
            double alpha = 1.;
            bool accepted = false;
            for (int cut = 0; cut < 24; ++cut, alpha *= .5)
            {
                // A full linear solution has only the local Taylor remainder
                // as nonlinear defect (up to the certified linear error).
                // Along its chord the old residual also contributes (1-alpha)F.
                std::array<double, 3> here{}, all{};
                for (size_t c = 0; c < rows.size(); ++c)
                {
                    auto& row = rows[c];
                    const double x = result.pressure[c];
                    const double y = std::lerp(x, candidate[c], alpha);
                    row.trial = evaluate(c, y);
                    if (!row.trial.valid)
                    {
                        here[0] = infinity;
                        break;
                    }
                    const double remainder = std::fma(-row.anchor.tangent, y - x, row.trial.change - row.anchor.change);
                    row.next_residual = std::fma(1. - alpha, row.residual, remainder);
                    here[0] = std::max(here[0], std::abs(row.next_residual) / scale(c));
                    here[1] = std::max(here[1], double(crossed(c, x, y)));
                    // A constant tangent on the active interval is exact in
                    // one solve. Smooth terms also require a resolved step.
                    if (row.trial.tangent != row.anchor.tangent)
                        here[2] = std::max(here[2], std::abs(y - x) * row.trial.tangent / scale(c));
                }
                Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 3, here.data(), all.data());
                if (!std::isfinite(all[0]) || (tolerance > 0. && all[0] > tolerance && all[0] >= merit))
                    continue;
                if (cut == 0 && all[1] == 0. && (tolerance == 0. || (all[0] <= tolerance && all[2] <= tolerance)))
                {
                    result.converged = true;
                    result.solves = result.attempted;
                    result.pressure.swap(next);
                    return result;
                }
                merit = all[0];
                for (size_t c = 0; c < rows.size(); ++c)
                {
                    auto& row = rows[c];
                    const double x = std::lerp(result.pressure[c], candidate[c], alpha);
                    result.pressure[c] = x;
                    row.anchor = row.trial;
                    row.residual = row.next_residual;
                    diagonal[c] = row.anchor.tangent / dt;
                    double intercept = std::fma(row.anchor.tangent, x, -row.anchor.change);
                    if (tolerance == 0.)
                    {
                        // Exact affine limit, avoiding subtraction of two
                        // nearly equal values away from the switch.
                        intercept = 0.;
                        for (const auto& phase : phases(c))
                        {
                            const auto& h = phase.hinge;
                            intercept = std::fma(h.slope(x) - h.slope(0.), h.switch_delta, intercept);
                        }
                    }
                    shift[c] = intercept / dt;
                }
                accepted = true;
                break;
            }
            if (!accepted || result.attempted == limit)
                break;
            ++result.attempted;
            bool solved = false;
            const auto failure = SimpleFluid::detail::capture_local_failure(
                [&]
                {
                    solved = solve(
                        std::span<const double>(diagonal), std::span<const double>(shift), std::span<double>(next));
                });
            const int failed = !solved || failure;
            int any = 0;
            Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &failed, &any);
            if (any)
                break;
            candidate = next;
        }
        result.pressure.clear();
        return result;
    }
};
} // namespace SimpleFluid::Reacting::vented_detail
