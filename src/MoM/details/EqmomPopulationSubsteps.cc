/** @file EqmomPopulationSubsteps.cc
 * @brief Chronological step doubling, schedule replay, and accepted receipt aggregation.
 */
#include "MoM/details/EqmomPopulationFilmSolve.hh"
#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"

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

constexpr double family_relative_floor = 1e-8;

struct FamilyScale
{
    double count, kg;
};

FamilyScale family_totals(const EqmomPopulationSchema& schema, const EqmomExpandedMoments& moments)
{
    Sum count, kg;
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
    {
        const auto block = moments.segment(schema, r);
        count += block.front();
        kg += eqmom_coordinate_detail::EqmomSegmentCoordinate{schema, r}.native_segment_mass_kg(block);
    }
    return {count.value(), kg.value()};
}

// Retain only failing active channels so exhaustion cannot blame a trace
// receiver or a large relative error already covered by the caller's atol.
struct Mismatch
{
    std::size_t index;
    double full, halves, relative_error;
    const char* channel;
};

struct StepErrors
{
    std::optional<Mismatch> moment, crossing;
};

StepErrors compare_steps(const EqmomPopulationSchema& schema, const EqmomPopulationAdvance& full,
    const EqmomPopulationAdvance& first, const EqmomPopulationAdvance& second, const EqmomSubstepControls& controls)
{
    const auto& coarse = full.endpoint->moments;
    const auto& fine = second.endpoint->moments;
    const auto coarse_total = family_totals(schema, coarse);
    const auto fine_total = family_totals(schema, fine);
    const double trace_fraction = std::min(family_relative_floor, 1e-6 * controls.relative_tolerance);
    const double family_count = std::max(coarse_total.count, fine_total.count);
    const double family_kg = std::max(coarse_total.kg, fine_total.kg);
    const auto trace_count = [&](double x, double y)
    { return family_count > 0 && std::max(std::abs(x), std::abs(y)) <= trace_fraction * family_count; };
    const auto trace_mass = [&](double x, double y)
    { return family_kg > 0 && std::max(std::abs(x), std::abs(y)) <= trace_fraction * family_kg; };
    const auto below_mass_floor = [&](double x, double y)
    {
        return controls.absolute_mass_tolerance_kg > 0 &&
               std::max(std::abs(x), std::abs(y)) <= controls.absolute_mass_tolerance_kg;
    };
    const auto compare =
        [&](std::optional<Mismatch>& worst, std::size_t index, double x, double y, const char* channel = nullptr)
    {
        const double scale = std::max(std::abs(x), std::abs(y));
        const double error = std::abs(x - y);
        if (error <= controls.absolute_moment_tolerance + controls.relative_tolerance * scale)
            return;
        const double relative_error = error / scale;
        if (!worst || relative_error > worst->relative_error)
            worst = Mismatch{index, x, y, relative_error, channel};
    };

    StepErrors result;
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
    {
        const auto x = coarse.segment(schema, r);
        const auto y = fine.segment(schema, r);
        const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, r};
        const double mass = coordinate.native_segment_mass_kg(x);
        const double refined_mass = coordinate.native_segment_mass_kg(y);
        if (below_mass_floor(mass, refined_mass) ||
            (trace_count(x.front(), y.front()) && trace_mass(mass, refined_mass)))
            continue;
        for (std::size_t k = 0; k < x.size(); ++k)
            compare(result.moment, schema.moment_offset(r) + k, x[k], y[k]);
    }
    // Net traffic could hide a reversal. Classify each gross direction
    // independently of the opposite direction and of either endpoint block.
    for (std::size_t j = 0; j < full.crossings.size(); ++j)
    {
        const auto& whole = full.crossings[j];
        const auto& left = first.crossings[j];
        const auto& right = second.crossings[j];
        for (const bool forward : {true, false})
        {
            const auto count = [forward](const EqmomInterfaceReceipt& receipt)
            { return forward ? receipt.forward_count : receipt.backward_count; };
            const auto kg = [forward](const EqmomInterfaceReceipt& receipt)
            { return forward ? receipt.left_incidence.front() : receipt.right_incidence.front(); };
            const double n = count(whole), refined_n = count(left) + count(right);
            const double cut = whole.boundary_mass_kg;
            const double mass = cut == 0 ? kg(whole) : cut * n;
            const double refined_mass = cut == 0 ? kg(left) + kg(right) : cut * refined_n;
            if (below_mass_floor(mass, refined_mass) || (trace_count(n, refined_n) && trace_mass(mass, refined_mass)))
                continue;
            compare(result.crossing, j, n, refined_n, forward ? "forward count" : "backward count");
            compare(result.crossing, j, mass, refined_mass, forward ? "forward kg" : "backward kg");
        }
    }
    return result;
}

EqmomPopulationAdvance exhausted_comparison(const EqmomPopulationSchema& schema, const StepErrors& errors)
{
    std::ostringstream message;
    message.precision(std::numeric_limits<double>::max_digits10);
    message << "EQMOM step doubling exhausted the configured refinements. Comparison failed";
    if (errors.moment)
        message << " the moment tolerance";
    if (errors.crossing)
        message << (errors.moment ? " and the gross crossing tolerance" : " the gross crossing tolerance");
    if (errors.moment)
    {
        const auto& error = *errors.moment;
        message << "; max relative moment error " << error.relative_error << " at moment index " << error.index << '.';
        if (schema.closure_versions().packing == EqmomPackingVersion::NativeCubicBeta1)
        {
            for (std::size_t r = 0; r < schema.segments().size(); ++r)
            {
                const auto offset = schema.moment_offset(r);
                if (error.index >= offset + schema.moment_width(r))
                    continue;
                const auto slot = error.index - offset;
                message << " Segment " << r << " slot " << slot;
                if (schema.segment_is_cubic_beta1(r) && slot == 2)
                    message << " (Z)";
                message << " full=" << error.full << " halves=" << error.halves;
                if (slot == 0 && error.full == 0 && error.halves > 0)
                    message << " first occupation in halves for segment " << r;
                break;
            }
        }
    }
    if (errors.crossing)
    {
        const auto& error = *errors.crossing;
        message << " join " << error.index << " max relative error " << error.relative_error << " (" << error.channel
                << " full=" << error.full << " halves=" << error.halves << ')';
    }
    return rejected(StepSizeExhausted, std::move(message).str());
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
    bool reduce_resolved, BoussinesqSourceReceipts* receipts, NativeMaterialSteps* material,
    PositiveRulePolicy routed_policy, PanelStatistics* panel_stats)
{
    using namespace eqmom_event_detail;
    using enum EqmomEventStatus;

    using eqmom_source_detail::SubstepSchedule;
    if (!(controls.relative_tolerance > 0 && controls.relative_tolerance < 1 &&
            nonnegative(controls.absolute_moment_tolerance) && nonnegative(controls.absolute_mass_tolerance_kg) &&
            controls.max_halvings <= 20))
        return rejected(InvalidInput, "Invalid EQMOM step-doubling controls.");

    SubstepSchedule accepted_schedule;
    BoussinesqSourceReceipts accepted_receipts;
    NativeMaterialSteps accepted_material;
    Sum lower_exits;
    std::size_t next_leaf = 0, attempts = 0, refinements = 0, crossing_refinements = 0;
    const auto run = [&](const CellSpeciesState& stocks, const EqmomPopulationState& state, EqmomEventBatch trial,
                         TrialStorage storage)
    {
        storage.routed_policy = routed_policy;
        storage.panel_stats = panel_stats;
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
        // The closure owns certified restrictions for full and half1. Drop
        // both before borrowing the first endpoint for the second half.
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
                    const auto errors = compare_steps(schema, full, first, second, controls);
                    if (!errors.moment && !errors.crossing)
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
                        return exhausted_comparison(schema, errors);
                    if (errors.crossing)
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
        auto second = self(self, first.endpoint->species, first.endpoint->population, right, depth + 1, 2 * node + 1,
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
