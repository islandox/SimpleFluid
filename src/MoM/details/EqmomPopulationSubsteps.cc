/** @file EqmomPopulationSubsteps.cc
 * @brief Chronological step doubling, schedule replay, and accepted receipt aggregation.
 */
#include "MoM/details/EqmomPopulationFilmSolve.hh"

#include <algorithm>
#include <bit>
#include <cmath>
#include <iterator>
#include <numeric>
#include <sstream>
#include <utility>

namespace SimpleFluid::Reacting
{
namespace
{
using namespace eqmom_event_detail;
using enum EqmomEventStatus;

bool refineable(EqmomEventStatus status)
{
    return status == Accepted || status == CountDonorOverdraw || status == SpeciesDonorOverdraw ||
           status == IntegrationFailure || status == UnrepresentableEndpoint || status == InconsistentEndpoint;
}

struct StepAgreement
{
    bool moments, crossings;
};

EqmomPopulationAdvance exhausted_trial(const char* stage, const EqmomPopulationAdvance& failed)
{
    const char* status = "";
    switch (failed.status)
    {
    case CountDonorOverdraw:
        status = "CountDonorOverdraw";
        break;
    case SpeciesDonorOverdraw:
        status = "SpeciesDonorOverdraw";
        break;
    case IntegrationFailure:
        status = "IntegrationFailure";
        break;
    case UnrepresentableEndpoint:
        status = "UnrepresentableEndpoint";
        break;
    case InconsistentEndpoint:
        status = "InconsistentEndpoint";
        break;
    default:
        break;
    }
    std::ostringstream message;
    message.precision(std::numeric_limits<double>::max_digits10);
    message << "EQMOM step doubling exhausted the configured refinements. " << stage << " rejected with " << status
            << ": " << failed.diagnostic;
    if (failed.shortfall)
        message << " Requested " << failed.shortfall->requested << ", available " << failed.shortfall->available << '.';
    return rejected(StepSizeExhausted, std::move(message).str(), failed.shortfall);
}

// Both the acceptance gate and its diagnostics compare gross directional
// channels. Net traffic could hide an empty receiver or a reversal.
template<class Visit>
void compare_join(const EqmomInterfaceReceipt& full, const EqmomInterfaceReceipt& first,
    const EqmomInterfaceReceipt& second, Visit visit)
{
    Sum forward, backward;
    forward += first.forward_count;
    forward += second.forward_count;
    backward += first.backward_count;
    backward += second.backward_count;
    visit("forward count", full.forward_count, forward.value());
    visit("backward count", full.backward_count, backward.value());
    if (full.boundary_mass_kg == 0)
    {
        visit("forward kg", full.left_incidence.front(), first.left_incidence.front() + second.left_incidence.front());
        visit("backward kg", full.right_incidence.front(),
            first.right_incidence.front() + second.right_incidence.front());
    }
}

EqmomPopulationAdvance exhausted_comparison(const EqmomPopulationSchema& schema, const EqmomPopulationAdvance& full,
    const EqmomPopulationAdvance& first, const EqmomPopulationAdvance& second, const StepAgreement& agreement)
{
    const auto& full_moments = full.endpoint->moments.moments;
    const auto& refined_moments = second.endpoint->moments.moments;
    double max_relative_error = 0;
    std::size_t max_error_index = 0;
    for (std::size_t i = 0; i < full_moments.size(); ++i)
    {
        const double scale = std::max(std::abs(full_moments[i]), std::abs(refined_moments[i]));
        if (scale == 0)
            continue;
        const double relative_error = std::abs(full_moments[i] - refined_moments[i]) / scale;
        if (relative_error > max_relative_error)
        {
            max_relative_error = relative_error;
            max_error_index = i;
        }
    }
    std::ostringstream message;
    message.precision(std::numeric_limits<double>::max_digits10);
    message << "EQMOM step doubling exhausted the configured refinements. Comparison failed";
    if (!agreement.moments)
        message << " the moment tolerance";
    if (!agreement.crossings)
        message << (agreement.moments ? " the gross crossing tolerance" : " and the gross crossing tolerance");
    message << "; max relative moment error " << max_relative_error << " at moment index " << max_error_index << '.';
    if (schema.closure_versions().packing != EqmomPackingVersion::NativeCubicBeta1)
        return rejected(StepSizeExhausted, std::move(message).str());
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
    {
        const auto offset = schema.moment_offset(r);
        if (offset <= max_error_index && max_error_index < offset + schema.moment_width(r))
        {
            const auto slot = max_error_index - offset;
            message << " Segment " << r << " slot " << slot;
            if (schema.segment_is_cubic_beta1(r) && slot == 2)
                message << " (Z)";
            message << " full=" << full_moments[max_error_index] << " halves=" << refined_moments[max_error_index];
        }
        if (full_moments[offset] == 0 && refined_moments[offset] > 0)
            message << " first occupation in halves for segment " << r;
        if (r >= full.crossings.size())
            continue;
        double maximum = 0;
        const char* channel = nullptr;
        double coarse = 0, fine = 0;
        compare_join(full.crossings[r], first.crossings[r], second.crossings[r],
            [&](const char* name, double a, double b)
            {
                const double scale = std::max(std::abs(a), std::abs(b));
                const double error = scale > 0 ? std::abs(a - b) / scale : 0;
                if (error > maximum)
                {
                    maximum = error;
                    channel = name;
                    coarse = a;
                    fine = b;
                }
            });
        if (channel)
            message << " join " << r << " max relative error " << maximum << " (" << channel << " full=" << coarse
                    << " halves=" << fine << ')';
    }
    return rejected(StepSizeExhausted, std::move(message).str());
}

StepAgreement compare_steps(const EqmomPopulationAdvance& full, const EqmomPopulationAdvance& first,
    const EqmomPopulationAdvance& second, const EqmomSubstepControls& controls)
{
    const auto close = [&](double a, double b)
    {
        return std::abs(a - b) <=
               controls.absolute_moment_tolerance + controls.relative_tolerance * std::max(std::abs(a), std::abs(b));
    };
    const bool moments = std::ranges::equal(full.endpoint->moments.moments, second.endpoint->moments.moments, close);
    for (std::size_t r = 0; r < full.crossings.size(); ++r)
    {
        bool agrees = true;
        compare_join(full.crossings[r], first.crossings[r], second.crossings[r],
            [&](const char*, double a, double b) { agrees &= close(a, b); });
        if (!agrees)
            return {moments, false};
    }
    return {moments, true};
}

EqmomPopulationAdvance join(
    const EqmomPopulationSchema& schema, EqmomPopulationAdvance first, EqmomPopulationAdvance second)
{
    for (std::size_t i = 0; i < first.crossings.size(); ++i)
    {
        Sum forward, backward;
        forward += first.crossings[i].forward_count;
        forward += second.crossings[i].forward_count;
        backward += first.crossings[i].backward_count;
        backward += second.crossings[i].backward_count;
        if (schema.has_overlap())
        {
            Sum forward_kg, backward_kg;
            forward_kg += first.crossings[i].left_incidence.front();
            forward_kg += second.crossings[i].left_incidence.front();
            backward_kg += first.crossings[i].right_incidence.front();
            backward_kg += second.crossings[i].right_incidence.front();
            first.crossings[i] = overlap_crossing(i, forward.value(), backward.value(),
                first.crossings[i].net_count + second.crossings[i].net_count, forward_kg.value(), backward_kg.value(),
                first.crossings[i].scaled_moments[1] + second.crossings[i].scaled_moments[1]);
        }
        else
            first.crossings[i] = crossing(schema, i, forward, backward);
    }
    first.endpoint = std::move(second.endpoint);
    first.replay.insert(first.replay.end(), std::make_move_iterator(second.replay.begin()),
        std::make_move_iterator(second.replay.end()));
    return first;
}
} // namespace

EqmomPopulationAdvance eqmom_source_detail::advance_substepped(const EqmomPopulationSchema& schema,
    const CellSpeciesState& species, const EqmomPopulationState& population, const EqmomEventBatch& batch,
    const EqmomSubstepControls& controls, const eqmom_source_detail::StageEvents& stage_events,
    eqmom_source_detail::SubstepSchedule* schedule, const EqmomBetaReductionPolicy* beta_reduction,
    bool reduce_resolved, BoussinesqSourceReceipts* receipts, NativeMaterialSteps* material)
{
    using namespace eqmom_event_detail;
    using enum EqmomEventStatus;

    using eqmom_source_detail::SubstepSchedule;
    if (!(controls.relative_tolerance > 0 && controls.relative_tolerance < 1 &&
            nonnegative(controls.absolute_moment_tolerance) && controls.max_halvings <= 20))
        return rejected(InvalidInput, "Invalid EQMOM step-doubling controls.");

    SubstepSchedule accepted_schedule;
    BoussinesqSourceReceipts accepted_receipts;
    NativeMaterialSteps accepted_material;
    Sum lower_exits;
    std::size_t next_leaf = 0, attempts = 0, refinements = 0, crossing_refinements = 0;
    const auto run = [&](const CellSpeciesState& stocks, const EqmomPopulationState& state, EqmomEventBatch trial,
                         const TrialStorage& storage)
    {
        if (attempts > std::numeric_limits<std::uint64_t>::max() - batch.substep_id)
            return rejected(InvalidInput, "Overflowed EQMOM substep sequence.");
        if (stage_events)
        {
            auto events = stage_events(stocks, trial.start_time_s, trial.duration_s);
            events.family_fingerprint = trial.family_fingerprint;
            events.step_id = trial.step_id;
            events.start_time_s = trial.start_time_s;
            events.duration_s = trial.duration_s;
            events.bulk_volume_m3 = trial.bulk_volume_m3;
            trial = std::move(events);
        }
        trial.substep_id = batch.substep_id + attempts++;
        return advance_trial(schema, stocks, state, trial, controls.source, beta_reduction, reduce_resolved, storage);
    };
    const auto solve = [&](auto&& self, const CellSpeciesState& stocks, const EqmomPopulationState& state,
                           const EqmomEventBatch& interval, unsigned depth, std::uint32_t node,
                           bool retain_partition) -> EqmomPopulationAdvance
    {
        const bool exhausted = depth == controls.max_halvings;
        if (retain_partition)
        {
            require(next_leaf < schedule->leaves.size(), InvalidInput, "Incomplete EQMOM substep schedule.");
            const auto leaf = schedule->leaves[next_leaf];
            const int leaf_depth = std::bit_width(leaf) - 1;
            require(leaf_depth >= static_cast<int>(depth) && leaf_depth <= static_cast<int>(controls.max_halvings) &&
                    (leaf >> (leaf_depth - depth)) == node,
                InvalidInput, "Invalid EQMOM substep schedule.");
            if (leaf == node)
            {
                ++next_leaf;
                retain_partition = false;
            }
        }
        EqmomPopulationAdvance full;
        std::optional<ClosureStorage> shared;
        std::optional<FilmCoefficientReuse> film_reuse;
        if (!retain_partition)
        {
            film_reuse.emplace();
            full = run(stocks, state, interval, {.replay = false, .shared = &shared, .film_reuse = &*film_reuse});
            if (!refineable(full.status))
                return full;
        }
        const double end = interval.start_time_s + interval.duration_s;
        const double mid = std::midpoint(interval.start_time_s, end);
        if (!(mid > interval.start_time_s && mid < end))
            return rejected(StepSizeExhausted, "EQMOM cannot represent two distinct half-steps.");
        auto left = interval;
        auto right = interval;
        left.duration_s = mid - interval.start_time_s;
        right.start_time_s = mid;
        right.duration_s = end - mid;
        if (!retain_partition)
        {
            CompactStepReceipts first_compact;
            NativeMaterialStep first_material;
            ClosureProof successor;
            auto first = run(stocks, state, left,
                {.replay = !receipts,
                    .compact = receipts ? &first_compact : nullptr,
                    .shared = &shared,
                    .successor = &successor,
                    .film_reuse = &*film_reuse,
                    .material = material ? &first_material : nullptr});
            film_reuse.reset();
            shared.reset();
            if (!refineable(first.status))
                return first;
            if (first.accepted())
            {
                CompactStepReceipts second_compact;
                NativeMaterialStep second_material;
                auto second = run(first.endpoint->species, first.endpoint->population, right,
                    {.replay = !receipts,
                        .compact = receipts ? &second_compact : nullptr,
                        .borrowed = {&successor, &first.endpoint->moments, &first.endpoint->quadrature},
                        .material = material ? &second_material : nullptr});
                if (!refineable(second.status))
                    return second;
                if (full.accepted() && second.accepted())
                {
                    const auto agreement = compare_steps(full, first, second, controls);
                    if (agreement.moments && agreement.crossings)
                    {
                        if (schedule && node != 1)
                            accepted_schedule.leaves.push_back(node);
                        if (receipts)
                        {
                            first_compact.append_to(accepted_receipts, lower_exits);
                            second_compact.append_to(accepted_receipts, lower_exits);
                        }
                        if (material)
                        {
                            accepted_material.push_back(std::move(first_material));
                            accepted_material.push_back(std::move(second_material));
                        }
                        return join(schema, std::move(first), std::move(second));
                    }
                    if (exhausted)
                        return exhausted_comparison(schema, full, first, second, agreement);
                    if (!agreement.crossings)
                        ++crossing_refinements;
                }
                if (exhausted && full.accepted())
                    return exhausted_trial("Second half-step", second);
            }
            if (exhausted)
            {
                if (!full.accepted())
                    return exhausted_trial("Full step", full);
                return exhausted_trial("First half-step", first);
            }
            ++refinements;
        }
        auto first = self(self, stocks, state, left, depth + 1, 2 * node, retain_partition);
        if (!first.accepted())
            return first;
        auto second =
            self(self, first.endpoint->species, first.endpoint->population, right, depth + 1, 2 * node + 1,
                retain_partition);
        if (!second.accepted())
            return second;
        return join(schema, std::move(first), std::move(second));
    };

    try
    {
        auto result = solve(solve, species, population, batch, 0, 1, schedule && !schedule->leaves.empty());
        if (result.accepted() && schedule)
        {
            require(next_leaf == schedule->leaves.size(), InvalidInput, "Extra leaves in EQMOM substep schedule.");
            *schedule = std::move(accepted_schedule);
        }
        if (result.accepted() && receipts)
        {
            accepted_receipts.lower_exit_count = lower_exits.value();
            *receipts = std::move(accepted_receipts);
        }
        if (result.accepted() && material)
            *material = std::move(accepted_material);
        result.attempted_steps = attempts;
        result.refinements = refinements;
        result.crossing_refinements = crossing_refinements;
        return result;
    }
    catch (const Failure& failure)
    {
        return rejected(failure.status, failure.message, failure.shortfall);
    }
}

EqmomPopulationAdvance advance_eqmom_population_substepped(const EqmomPopulationSchema& schema,
    const CellSpeciesState& species, const EqmomPopulationState& population, const EqmomEventBatch& batch,
    const EqmomSubstepControls& controls)
{
    return eqmom_source_detail::advance_substepped(schema, species, population, batch, controls, {}, nullptr,
        controls.beta_reduction ? &*controls.beta_reduction : nullptr, true);
}
} // namespace SimpleFluid::Reacting
