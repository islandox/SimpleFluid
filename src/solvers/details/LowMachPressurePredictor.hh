/** @file LowMachPressurePredictor.hh
 * @brief Bounded semismooth Newton iteration on a frozen pressure graph.
 */
#pragma once

#include "parallel/CollectiveAgreement.hh"
#include "solvers/details/LowMachGasResponse.hh"
#include "utils/CompensatedSum.hh"
#include "utils/details/FloatingPointMode.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace SimpleFluid::Reacting::vented_detail
{
/** Check the zero increment against the raw continuity rows and the
 * compatible L2 norm, including the row eliminated by grounding.
 */
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL inline std::optional<double> stationary_pressure_norm(
    const Teuchos::Comm<int>& comm, std::span<const double> rhs, std::span<const double> weights, double defect,
    double physical_limit, double linear_limit)
{
    const double limit = std::min(linear_limit, physical_limit / 8.);
    // Scale individual rows before squaring. A sequence of local hypot
    // updates can round a whole set of subnormal rows down to one.
    double largest = 0.;
    for (size_t c = 0; c < rhs.size(); ++c)
    {
        const double residual = std::fma(-defect, weights[c], rhs[c]);
        if (!(std::abs(rhs[c]) <= physical_limit) || !std::isfinite(residual))
        {
            largest = std::numeric_limits<double>::infinity();
            break;
        }
        largest = std::max(largest, std::abs(residual));
    }
    const std::array local{largest, limit > 0. && std::isfinite(limit) ? -limit : 0.};
    std::array<double, 2> global{};
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 2, local.data(), global.data());
    if (global[1] == 0. || global[0] > -global[1])
        return std::nullopt;
    if (global[0] == 0.)
        return 0.;
    SimpleFluid::detail::CompensatedSum<double> squares;
    for (size_t c = 0; c < rhs.size(); ++c)
    {
        const double scaled = std::fma(-defect, weights[c], rhs[c]) / global[0];
        squares += scaled * scaled;
    }
    const double local_sum = squares.value();
    double sum = 0.;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &local_sum, &sum);
    const double norm = std::sqrt(sum);
    if (norm <= -global[1] / global[0] && norm * global[0] <= -global[1])
        return norm * global[0];
    return std::nullopt;
}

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

    /** Check the combined frozen pressure proposal at the ideal cap rate and
     * the rate implied by the represented elevation. Each rank tests its own
     * cells before all ranks choose the same response or tangent refresh.
     */
    [[nodiscard]] bool resolves_cap_move(const Teuchos::Comm<int>& comm, std::span<const double> first,
        std::span<const double> pressure_per_rate, double ideal, double represented, double linear_tolerance) const
    {
        const double limit = std::min(linear_tolerance, tolerance);
        const auto n = first.size();
        int invalid = SimpleFluid::detail::floating_point_mode() != FE_TONEAREST || intervals.size() != n ||
                      fixed.size() != n || pressure_per_rate.size() != n ||
                      !(limit > 0. && std::isfinite(limit) && std::isfinite(ideal) && std::isfinite(represented)) ||
                      ideal == 0. || represented == 0. || std::signbit(ideal) != std::signbit(represented);
        for (size_t c = 0; !invalid && c < n; ++c)
        {
            const double tangent = gas_slope(phases(c), fixed[c], 0.);
            const auto resolved = [&](double dp)
            {
                const auto q = evaluate(c, dp);
                return q.valid && !crossed(c, 0., dp) &&
                       std::abs(std::fma(-tangent, dp, q.change)) / intervals[c].volume <= limit;
            };
            const auto resolved_rate = [&](double rate)
            {
                // A separate multiply and add can land on a kink or an
                // interval endpoint even if the fused update is interior.
                const double fused = std::fma(rate, pressure_per_rate[c], first[c]);
                const volatile double product = rate * pressure_per_rate[c];
                const double separate = first[c] + product;
                return resolved(fused) && (separate == fused || resolved(separate));
            };
            invalid = !resolved_rate(ideal) || (represented != ideal && !resolved_rate(represented));
        }
        int rejected = 0;
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &invalid, &rejected);
        return rejected == 0;
    }

    // With H=L+diag(Q'(x)/dt), solve H s=-F(x) directly for x+s.
    // The face and border terms cancel in H x-F(x). Only the diagonal
    // and the shift (Q'(x)x-Q(x))/dt change between grounded solves.
    template<class Solve>
    [[nodiscard]] Solution refine(const Teuchos::Comm<int>& comm, std::span<const double> first, Solve&& solve) const
    {
        const int limit = tolerance == 0. ? 8 : 20;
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
            double point = 0., projected = 0.;
        };
        std::vector<Row> rows;
        std::vector<double> diagonal, shift, next;
        std::array<double, 2> initial{}, start{};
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
                    rows[c].anchor = evaluate(c, 0.);
                    if (!rows[c].anchor.valid || !std::isfinite(first[c]))
                        initial[0] = infinity;
                    else if (!intervals.empty())
                    {
                        const auto& bounds = intervals[c];
                        if (first[c] <= bounds.lower || first[c] >= bounds.upper)
                        {
                            const double bound = first[c] < 0. ? bounds.lower : bounds.upper;
                            initial[0] = std::max(initial[0], first[c] / bound);
                        }
                    }
                    if (!rhs.empty())
                        rows[c].residual = dt * std::fma(volume_defect, weights.empty() ? 0. : weights[c], -rhs[c]);
                    initial[1] = std::max(initial[1], std::abs(rows[c].residual) / scale(c));
                }
            });
        result.converged = false;
        if (SimpleFluid::detail::any_rank_failed(comm, allocation))
            return result;
        std::span<const double> candidate = first;
        // Start inside the tightest open interval and compare the first
        // trial against the zero-increment residual. A short nonmonotone
        // window lets different rows switch on successive Newton steps.
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 2, initial.data(), start.data());
        double alpha = start[0] > 0. ? .99 / start[0] : 1.;
        std::array<double, 4> merit;
        merit.fill(start[1] > 0. ? start[1] : infinity);
        while (alpha > 0.)
        {
            bool accepted = false;
            for (int cut = 0; cut < std::numeric_limits<double>::digits; ++cut, alpha *= .5)
            {
                std::array<double, 6> here{}, all{};
                for (size_t c = 0; c < rows.size(); ++c)
                {
                    auto& row = rows[c];
                    const double y = std::lerp(result.pressure[c], candidate[c], alpha);
                    // A single blocked row must not stall all the others at
                    // a bound. Use its nearest interior tangent to choose
                    // the next policy. Only an unprojected solve may finish.
                    double z = y;
                    if (!intervals.empty())
                    {
                        const auto& bounds = intervals[c];
                        if (y <= bounds.lower || y >= bounds.upper)
                        {
                            z = std::nextafter(y < 0. ? bounds.lower : bounds.upper, 0.);
                            here[3] = 1.;
                        }
                    }
                    row.projected = z;
                    row.trial = evaluate(c, z);
                    if (!std::isfinite(y) || !row.trial.valid)
                    {
                        here[0] = infinity;
                        break;
                    }
                    // Along the chord, the linear face and border terms
                    // leave (1-alpha)F plus the local Taylor remainder.
                    // A projected row contributes the affine continuation
                    // of its tangent for the merit calculation alone.
                    const double x = row.point;
                    const double dx = z - x;
                    const bool adjacent = std::nextafter(x, z) == z;
                    const double slope_change = row.trial.tangent - row.anchor.tangent;
                    // At adjacent representable pressures with identical
                    // tangents, integrate the common slope directly to
                    // avoid subtracting two independently rounded volumes.
                    const double remainder = adjacent && slope_change == 0. ? 0.
                                                                            : std::fma(-row.anchor.tangent, dx,
                                                                                  row.trial.change - row.anchor.change);
                    row.next_residual = std::fma(1. - alpha, row.residual, std::fma(slope_change, y - z, remainder));
                    if (!std::isfinite(row.next_residual))
                    {
                        here[0] = infinity;
                        break;
                    }
                    here[0] = std::max(here[0], std::abs(row.next_residual) / scale(c));
                    if (!adjacent && crossed(c, x, z))
                        here[1] = 1.;
                    if (slope_change != 0.)
                        here[2] = std::max(here[2], std::abs(dx) * row.trial.tangent / scale(c));
                    here[4] = std::max(here[4], std::abs(dx));
                    here[5] = std::max(here[5], std::abs(z));
                }
                Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 6, here.data(), all.data());
                if (!std::isfinite(all[0]) ||
                    (tolerance > 0. && all[0] > tolerance && all[0] >= std::ranges::max(merit)))
                    continue;
                // The pressure norm gives a scale even on rows where the
                // local correction is almost zero. Always require the full
                // volume test, including at an adjacent-ULP kink.
                const bool small =
                    all[2] <= tolerance || all[4] <= std::sqrt(std::numeric_limits<double>::epsilon()) * all[5];
                if (alpha == 1. && all[1] == 0. && (tolerance == 0. || (all[0] <= tolerance && small)))
                {
                    if (all[3] != 0.)
                        break;
                    result.converged = true;
                    result.solves = result.attempted;
                    if (result.solves > 1)
                        result.pressure.swap(next);
                    else
                        result.pressure.clear();
                    return result;
                }
                merit[(result.attempted - 1) % merit.size()] = all[0];
                for (size_t c = 0; c < rows.size(); ++c)
                {
                    auto& row = rows[c];
                    result.pressure[c] = std::lerp(result.pressure[c], candidate[c], alpha);
                    const double x = row.projected;
                    row.point = x;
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
            alpha = 1.;
            candidate = next;
        }
        result.pressure.clear();
        return result;
    }
};
} // namespace SimpleFluid::Reacting::vented_detail
