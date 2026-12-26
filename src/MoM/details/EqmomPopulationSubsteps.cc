/** @file EqmomPopulationSubsteps.cc
 * @brief Chronological step doubling, schedule replay, and accepted receipt aggregation.
 */
#include "MoM/details/EqmomPopulationFilmSolve.hh"
#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iterator>
#include <numeric>
#include <sstream>
#include <string_view>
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

template<bool measure = false>
StepErrors compare_steps(const EqmomPopulationSchema& schema, const EqmomPopulationAdvance& full,
    const EqmomPopulationAdvance& first, const EqmomPopulationAdvance& second, const EqmomSubstepControls& controls,
    double* peak = nullptr)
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
        if constexpr (measure)
            if (scale > 0)
                *peak = std::max(*peak, error / scale);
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

std::string single_line(std::string text)
{
    for (char& c : text)
        if (static_cast<unsigned char>(c) < 32 || c == 127)
            c = ' ';
    return text;
}

// Diagnostic only. Never refresh a callback or borrow a moved endpoint.
void record_leaf(eqmom_source_detail::LeafWatch& watch, std::uint32_t node, std::size_t leaves,
    const EqmomPopulationSchema& schema, const EqmomSubstepControls& controls, const CellSpeciesState& stocks,
    const EqmomPopulationState& state, const WindowMeasure& start, const EqmomEventBatch& interval,
    const EqmomEventBatch& left, const EqmomEventBatch& right, const WindowMeasure& midpoint,
    const EqmomPopulationAdvance* full, const EqmomPopulationAdvance* first,
    const EqmomPopulationAdvance* second) noexcept
try
{
    if (std::find(watch.nodes.begin(), watch.nodes.end(), node) == watch.nodes.end() &&
        std::find(watch.nodes.begin(), watch.nodes.end(), node / 2) == watch.nodes.end())
        return;
    std::ostringstream out;
    out << "node=" << node << " incoming_leaves=" << leaves;
    const auto value = [&](const char* name, double x)
    {
        char bits[96];
        std::snprintf(bits, sizeof bits, "%.17g(%a)", x, x);
        out << ' ' << name << '=' << bits;
    };
    const auto end = interval.start_time_s + interval.duration_s;
    value("t_start", interval.start_time_s);
    value("t_mid", std::midpoint(interval.start_time_s, end));
    value("t_end", end);
    value("dt", interval.duration_s);
    value("T", watch.temperature);
    value("P", watch.pressure);
    value("bulk_m3", interval.bulk_volume_m3);
    value("liquid_m3", left.film ? left.film->liquid_volume_m3 : watch.liquid_volume);
    const auto leg = [&](const char* label, const EqmomPopulationAdvance* result)
    {
        out << ' ' << label << '=' << (result ? static_cast<int>(result->status) : -1);
        if (result && !result->accepted())
            out << ' ' << label << "_diagnostic=" << std::quoted(single_line(result->diagnostic));
    };
    leg("full", full);
    leg("half1", first);
    leg("half2", second);
    if (full && second && full->accepted() && second->accepted())
    {
        double peak = 0.;
        compare_steps<true>(schema, *full, *first, *second, controls, &peak);
        value("err_over_rtol", peak / controls.relative_tolerance);
    }
    const auto snapshot = [&](const char* label, const CellSpeciesState& species, const EqmomExpandedMoments& moments,
                              const WindowMeasure& history)
    {
        out << ' ' << label << "{atoms=" << history.atoms.size();
        for (const auto& item : schema.catalog().species())
            if (schema.mass_fractions()[schema.catalog().index(item.id)] > 0)
            {
                out << " species=" << item.id;
                value("phase_mol",
                    species.amount(schema.catalog(), item.id, SpeciesPhase::Dispersed, schema.population()));
                value("dissolved_mol", species.amount(schema.catalog(), item.id, SpeciesPhase::Dissolved));
            }
        for (std::size_t r = 0; r < schema.segments().size(); ++r)
        {
            out << " segment=" << r;
            const auto block = moments.segment(schema, r);
            for (std::size_t k = 0; k < block.size(); ++k)
                value(k == 0                                         ? "N"
                      : k == 1                                       ? "M1"
                      : k == 2 && schema.segments()[r].cubic_beta1() ? "Z"
                                                                     : "M",
                    block[k]);
        }
        out << '}';
    };
    std::vector<double> moles;
    for (const auto& item : schema.catalog().species())
        moles.push_back(stocks.amount(schema.catalog(), item.id, SpeciesPhase::Dispersed, schema.population()));
    snapshot("start", stocks, eqmom_unpack_moments(schema, state.number, moles, state.shape), start);
    if (second)
    {
        if (right.film)
            value("mid_liquid_m3", right.film->liquid_volume_m3);
        snapshot("midpoint", first->endpoint->species, first->endpoint->moments, midpoint);
    }
    watch.records.push_back(std::move(out).str());
}
catch (...)
{ /* A diagnostic must never supersede a trial result. */
}

void note_child(eqmom_source_detail::ReplayControl& trace, std::uint32_t node, const char* reason,
    EqmomEventStatus status, double ratio, const std::string& diagnostic) noexcept
try
{
    std::ostringstream out;
    out << " child={node=" << node << " reason=" << reason << " status=" << static_cast<int>(status)
        << " err_over_rtol=" << std::setprecision(17) << ratio << " diagnostic=" << std::quoted(single_line(diagnostic))
        << '}';
    trace.children += out.str();
}
catch (...)
{
}

// The comparison already selected the worst active slot in each family.
// Keep tie breaking chronological, and never run another stage to diagnose it.
void note_comparison(eqmom_source_detail::ReplayControl& trace, const EqmomPopulationSchema& schema, std::uint32_t leaf,
    const StepErrors& errors, double tolerance)
{
    const bool crossing =
        errors.crossing && (!errors.moment || errors.crossing->relative_error > errors.moment->relative_error);
    const auto& failure = crossing ? *errors.crossing : *errors.moment;
    const double ratio = failure.relative_error / tolerance;
    if (trace.leaf && (trace.status != Accepted || ratio <= trace.ratio))
        return;
    trace.leaf = leaf;
    trace.ratio = ratio;
    if (crossing)
    {
        const std::string_view channel(failure.channel);
        trace.segment = failure.index;
        trace.slot = channel.ends_with("kg") ? 1 : 0;
        trace.reason = channel.starts_with("forward") ? (trace.slot ? "forward_kg" : "forward_count")
                                                      : (trace.slot ? "backward_kg" : "backward_count");
        return;
    }
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
    {
        const auto offset = schema.moment_offset(r);
        if (failure.index < offset + schema.moment_width(r))
        {
            trace.segment = r;
            trace.slot = failure.index - offset;
            trace.reason = "moment";
            break;
        }
    }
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
// Constructed only on exhaustion. No diagnostic data or additional
// allocations are collected on an accepted path.
struct LeafWitness
{
    const EqmomPopulationSchema& schema;
    const EqmomSubstepControls& controls;
    std::ostringstream out;

    void state(const char* tag, const CellSpeciesState& stocks, const EqmomExpandedMoments& aggregate,
        const WindowMeasure& history)
    {
        const auto& base = history.atoms.empty() ? aggregate : history.base;
        out << ' ' << tag << "{aggregate=";
        for (const auto value : aggregate.moments)
            out << value << ',';
        out << "base=";
        for (const auto value : base.moments)
            out << value << ',';
        const auto inversion = invert_eqmom_moments(schema, base);
        for (const auto& segment : inversion.segments)
        {
            out << "closure=" << static_cast<int>(segment.status);
            for (const auto& c : std::span{segment.components}.first(segment.active_components))
                if (c.width > 0)
                    out << ",alpha=" << c.local_mean / c.width << ",beta=" << (1 - c.local_mean) / c.width;
            out << ',';
        }
        for (const auto& species : schema.catalog().species())
            if (schema.mass_fractions()[schema.catalog().index(species.id)] > 0)
                out << "gas[" << species.id
                    << "]=" << stocks.amount(schema.catalog(), species.id, SpeciesPhase::Dispersed, schema.population())
                    << ",D=" << stocks.amount(schema.catalog(), species.id, SpeciesPhase::Dissolved) << ',';
        Sum count, kg;
        std::uint64_t hash = 14695981039346656037ULL;
        for (const auto& atom : history.atoms)
        {
            count += atom.weight;
            add_product(kg, atom.weight, atom.mass_kg);
            for (const auto word : {std::uint64_t(atom.segment), std::bit_cast<std::uint64_t>(atom.mass_kg),
                     std::bit_cast<std::uint64_t>(atom.weight)})
                hash = (hash ^ word) * 1099511628211ULL;
        }
        out << "atoms=" << history.atoms.size() << ",N=" << count.value() << ",kg=" << kg.value() << ",digest=" << hash
            << '}';
    }

    void leg(const char* tag, const EqmomEventBatch& batch, const EqmomPopulationAdvance& result,
        const CellSpeciesState& before, const EqmomPopulationState& population, const TrialMeasure& measure,
        const EqmomBetaReductionPolicy* reduction, bool reduce_resolved, eqmom_source_detail::PositiveRulePolicy policy)
    {
        out << ' ' << tag << "{id=" << batch.substep_id << ",status=" << static_cast<int>(result.status);
        if (batch.film)
        {
            const auto id = batch.film->species;
            const auto dissolved = [&](const CellSpeciesState& s)
            { return s.amount(schema.catalog(), id, SpeciesPhase::Dissolved); };
            const auto d = dissolved(before);
            out << ",V=" << batch.film->liquid_volume_m3 << ",C*=" << batch.birth_equilibrium_mol_per_m3.value_or(-1)
                << ",D_before=" << d;
            if (result.endpoint)
            {
                const auto after = dissolved(result.endpoint->species);
                out << ",D_after=" << after << ",deltaD=" << after - d;
            }
        }
        for (const auto& join : result.crossings)
            out << ",gross=" << join.forward_count << '/' << join.backward_count << '/'
                << (join.boundary_mass_kg ? join.boundary_mass_kg * join.forward_count : join.left_incidence.front())
                << '/'
                << (join.boundary_mass_kg ? join.boundary_mass_kg * join.backward_count : join.right_incidence.front());

        // Full and compact trials omit allocations. Only a frozen mass law
        // can be evaluated again without invoking an opaque callback.
        EqmomPopulationAdvance replay;
        const auto* source = &result;
        if (result.accepted() && result.replay.empty() && batch.film && !batch.breakup &&
            !has_coalescence(batch.coalescence) && batch.film->values.target<eqmom_source_detail::FrozenMassFilmLaw>())
        {
            WindowMeasure scratch;
            CohortCache cache;
            replay = advance_trial(schema, before, population, batch, controls.source, reduction, reduce_resolved,
                {.routed_policy = policy,
                    .measure = measure.end ? TrialMeasure{measure.start, &scratch, &cache, measure.fixed_law,
                                                 measure.subdivided}
                                           : TrialMeasure{}});
            const auto same = [](double a, double b)
            { return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b); };
            const auto equal = [&](const auto& a, const auto& b) { return std::ranges::equal(a, b, same); };
            if (replay.accepted() && same(replay.endpoint->population.number, result.endpoint->population.number) &&
                equal(replay.endpoint->moments.moments, result.endpoint->moments.moments) &&
                equal(replay.endpoint->species.amounts, result.endpoint->species.amounts) &&
                std::ranges::equal(replay.endpoint->species.dispersedPopulations,
                    result.endpoint->species.dispersedPopulations,
                    [&](const auto& a, const auto& b) { return a.id == b.id && equal(a.amounts, b.amounts); }) &&
                std::ranges::equal(result.crossings, replay.crossings,
                    [&](const auto& a, const auto& b)
                    {
                        return same(a.forward_count, b.forward_count) && same(a.backward_count, b.backward_count) &&
                               equal(a.left_incidence, b.left_incidence) && equal(a.right_incidence, b.right_incidence);
                    }))
                source = &replay;
        }
        if (source->replay.empty())
        {
            out << ",detail=unavailable}";
            return;
        }
        const auto& record = *source->replay[source->replay.front()->stage == EqmomReplayStage::FirstCollision ? 1 : 0];
        Sum births, debit, lower, lower_kg, upper, upper_kg;
        for (const auto& allocation : record.allocations)
        {
            if (allocation.kind == EqmomAllocationKind::Birth)
            {
                births += allocation.count;
                for (double amount : allocation.family_mole_change)
                    debit += amount;
            }
            if (allocation.kind == EqmomAllocationKind::LowerOutlet ||
                allocation.kind == EqmomAllocationKind::UpperOutlet)
            {
                const bool low = allocation.kind == EqmomAllocationKind::LowerOutlet;
                (low ? lower : upper) += allocation.count;
                add_product(low ? lower_kg : upper_kg, allocation.count, allocation.donor_mass_kg);
            }
        }
        out << ",births=" << births.value() << ",debit=" << debit.value() << ",lower=" << lower.value() << '/'
            << lower_kg.value() << ",upper=" << upper.value() << '/' << upper_kg.value();
        if (batch.birth_equilibrium_mol_per_m3)
        {
            const auto& catalog = schema.catalog();
            const auto s = catalog.index(batch.film->species);
            out << ",maximum=" << maximum_birth_debit(schema, batch, catalog.species()[s].molarMass);
        }
        if (const auto& film = record.dissolved_film)
        {
            out << ",retention=";
            for (auto flags : film->retention)
                out << flags.forward << flags.backward;
            if (film->grouped_material)
            {
                out << ",groups=";
                for (const auto& group : *film->grouped_material)
                    out << group.family_moles << '/';
            }
        }
        out << '}';
    }
};

using namespace eqmom_source_detail;

EqmomPopulationAdvance advance_impl(const EqmomPopulationSchema& schema, const CellSpeciesState& species,
    const EqmomPopulationState& population, const EqmomEventBatch& batch, const EqmomSubstepControls& controls,
    const eqmom_source_detail::StageEvents& stage_events, eqmom_source_detail::SubstepSchedule* schedule,
    const EqmomBetaReductionPolicy* beta_reduction, bool reduce_resolved, BoussinesqSourceReceipts* receipts,
    NativeMaterialSteps* material, PositiveRulePolicy routed_policy, PanelStatistics* panel_stats, CohortCache* cache,
    ReplayControl* replay, const AcceptedStage& accepted)
{
    using namespace eqmom_event_detail;
    using enum EqmomEventStatus;

    using eqmom_source_detail::SubstepSchedule;
    if (replay)
        *replay = {.provisional = replay->provisional, .trace = replay->trace, .watch = replay->watch};
    auto* watch = replay ? replay->watch : nullptr;
    const bool provisional = replay && replay->provisional && schedule && !schedule->leaves.empty();
    auto* trace = replay && replay->trace ? replay : nullptr;
    if (!(controls.relative_tolerance > 0 && controls.relative_tolerance < 1 &&
            nonnegative(controls.absolute_moment_tolerance) && nonnegative(controls.absolute_mass_tolerance_kg) &&
            controls.max_halvings <= 20))
        return rejected(InvalidInput, "Invalid EQMOM step-doubling controls.");

    // The overlap window may revisit the same exact masses after subdivision.
    // Revalidate the law on every trial. The coefficient table owns no probes,
    // material, dissolved roots, closure or duration-dependent quantities.
    FilmCoefficientReuse window_coefficients(true);
    SubstepSchedule accepted_schedule;
    BoussinesqSourceReceipts accepted_receipts;
    NativeMaterialSteps accepted_material;
    Sum lower_exits;
    std::size_t next_leaf = 0, attempts = 0, refinements = 0, crossing_refinements = 0;
    std::size_t sequence = 0;
    const auto run = [&](const CellSpeciesState& stocks, const EqmomPopulationState& state, EqmomEventBatch& trial,
                         TrialStorage storage)
    {
        if (schema.has_overlap())
            storage.film_reuse = &window_coefficients;
        storage.routed_policy = routed_policy;
        storage.panel_stats = panel_stats;
        if (sequence > std::numeric_limits<std::uint64_t>::max() - batch.substep_id)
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
        trial.substep_id = batch.substep_id + sequence++;
        ++attempts;
        auto advance =
            advance_trial(schema, stocks, state, trial, controls.source, beta_reduction, reduce_resolved, storage);
        // A recovered shape is admissible only on the certified path.
        // Discard all provisional state and let the owner retry collectively.
        if (provisional && advance.accepted() &&
            (storage.compact ? storage.compact->reduced || storage.compact->reduced_collisions
                             : std::ranges::any_of(
                                   advance.replay, [](const auto& step) { return step->beta_reduction.has_value(); })))
            return rejected(IntegrationFailure, "EQMOM provisional replay requires certified Beta reduction.");
        return advance;
    };
    // Dispatch once per job. The ordinary recursion has no watcher checks.
    const auto solve = [&](auto watching, auto&& self, const CellSpeciesState& stocks,
                           const EqmomPopulationState& state, const EqmomEventBatch& interval, unsigned depth,
                           std::uint32_t node, bool retain_partition, const WindowMeasure& start,
                           WindowMeasure& finish) -> EqmomPopulationAdvance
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
        WindowMeasure coarse, midpoint;
        const auto path = [&](const WindowMeasure& from, WindowMeasure& to)
        { return cache ? TrialMeasure{&from, &to, cache, !stage_events, depth > 0} : TrialMeasure{}; };
        // Keep the actual refreshed batches in the ordinary trial slots.
        // Diagnostics never repeat stage callbacks or collect extra receipts.
        EqmomEventBatch whole;
        EqmomPopulationAdvance full;
        // The closure owns certified restrictions for full and half1. Drop
        // both before borrowing the first endpoint for the second half.
        std::optional<ClosureStorage> shared;
        std::optional<FilmCoefficientReuse> film_reuse;
        if (!retain_partition && provisional)
        {
            // Reserve the full trial's ID so half-step receipts have exactly
            // the same identity as certified replay on this partition.
            ++sequence;
            ++replay->skipped;
        }
        else if (!retain_partition)
        {
            film_reuse.emplace();
            whole = interval;
            full = run(stocks, state, whole,
                {.replay = false, .shared = &shared, .film_reuse = &*film_reuse, .measure = path(start, coarse)});
            if (!exhausted)
                coarse = {};
            if (!refineable(full.status))
            {
                if constexpr (watching)
                    record_leaf(*watch, node, schedule ? std::max<std::size_t>(1, schedule->leaves.size()) : 1, schema,
                        controls, stocks, state, start, interval, whole, interval, midpoint, &full, nullptr, nullptr);
                return full;
            }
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
            const auto material_start = accepted_material.size();
            ClosureProof successor;
            auto first = run(stocks, state, left,
                {.replay = !receipts,
                    .compact = receipts ? &first_compact : nullptr,
                    .shared = &shared,
                    .successor = &successor,
                    .film_reuse = film_reuse ? &*film_reuse : nullptr,
                    .material = material ? &accepted_material : nullptr,
                    .measure = path(start, midpoint)});
            film_reuse.reset();
            shared.reset();
            const auto observe = [&](const EqmomPopulationAdvance* second)
            {
                record_leaf(*watch, node, schedule ? std::max<std::size_t>(1, schedule->leaves.size()) : 1, schema,
                    controls, stocks, state, start, interval, left, right, midpoint, provisional ? nullptr : &full,
                    &first, second);
            };
            if constexpr (watching)
            {
                if (!first.accepted())
                    observe(nullptr);
            }
            if ((provisional && !first.accepted()) || !refineable(first.status))
                return first;
            EqmomPopulationAdvance second;
            const auto witness = [&](EqmomPopulationAdvance failure, const char* stage)
            {
                try
                {
                    LeafWitness leaf{schema, controls, {}};
                    auto& out = leaf.out;
                    out.precision(std::numeric_limits<double>::max_digits10);
                    out << " leaf_v1 fingerprint=" << schema.fingerprint() << " step=" << interval.step_id
                        << " node=" << node << " depth=" << depth << " t=" << interval.start_time_s
                        << " h=" << interval.duration_s << " mid=" << mid << " failed=" << stage
                        << " rtol=" << controls.relative_tolerance << " atol=" << controls.absolute_moment_tolerance
                        << " mass_atol=" << controls.absolute_mass_tolerance_kg
                        << " floor=" << controls.source.minimum_overlap_transfer_mass_kg;
                    std::vector<double> moles;
                    for (const auto& item : schema.catalog().species())
                        moles.push_back(
                            stocks.amount(schema.catalog(), item.id, SpeciesPhase::Dispersed, schema.population()));
                    leaf.state("start", stocks, eqmom_unpack_moments(schema, state.number, moles, state.shape), start);
                    const auto describe = [&](const EqmomEventBatch& events, const char* name, const char* endpoint,
                                              const EqmomPopulationAdvance& result, const CellSpeciesState& initial,
                                              const EqmomPopulationState& input, const WindowMeasure& from,
                                              WindowMeasure& to)
                    {
                        leaf.leg(name, events, result, initial, input, path(from, to), beta_reduction, reduce_resolved,
                            routed_policy);
                        if (result.endpoint)
                            leaf.state(endpoint, result.endpoint->species, result.endpoint->moments, to);
                        else
                            out << ' ' << endpoint << "=missing";
                    };
                    describe(whole, "full", "coarse", full, stocks, state, start, coarse);
                    describe(left, "left", "midpoint", first, stocks, state, start, midpoint);
                    if (first.accepted())
                        describe(right, "right", "end", second, first.endpoint->species, first.endpoint->population,
                            midpoint, finish);
                    else
                        out << " right=missing end=missing";
                    failure.diagnostic += std::move(out).str();
                }
                catch (...)
                {
                    // A failed diagnostic must never replace the original rejection.
                    failure.diagnostic += " leaf_v1 detail=unavailable";
                }
                return failure;
            };
            if (first.accepted())
            {
                CompactStepReceipts second_compact;
                second = run(first.endpoint->species, first.endpoint->population, right,
                    {.replay = !receipts,
                        .compact = receipts ? &second_compact : nullptr,
                        .borrowed = {&successor, &first.endpoint->moments, &first.endpoint->quadrature},
                        .material = material ? &accepted_material : nullptr,
                        .measure = path(midpoint, finish)});
                if constexpr (watching)
                    observe(&second);
                if ((provisional && !second.accepted()) || !refineable(second.status))
                    return second;
                if (provisional || (full.accepted() && second.accepted()))
                {
                    const auto errors =
                        provisional ? StepErrors{} : compare_steps(schema, full, first, second, controls);
                    if (!errors.moment && !errors.crossing)
                    {
                        if (schedule && node != 1)
                            accepted_schedule.leaves.push_back(node);
                        if (receipts)
                        {
                            first_compact.append_to(accepted_receipts, lower_exits);
                            second_compact.append_to(accepted_receipts, lower_exits);
                        }
                        // Process each accepted stage once, in chronological
                        // order, before either branch can accumulate more leaves.
                        if (accepted)
                            for (auto* half : {&first, &second})
                                for (auto& stage : half->replay)
                                    accepted(stage);
                        return join(schema, std::move(first), std::move(second));
                    }
                    if (trace)
                    {
                        if (trace->status != Accepted && node / 2 == trace->leaf)
                        {
                            ReplayControl child;
                            note_comparison(child, schema, node, errors, controls.relative_tolerance);
                            note_child(*trace, node, child.reason, Accepted, child.ratio, {});
                        }
                        else
                            note_comparison(*trace, schema, node, errors, controls.relative_tolerance);
                    }
                    if (exhausted)
                        return witness(exhausted_comparison(schema, errors), "comparison");
                    if (errors.crossing)
                        ++crossing_refinements;
                }
                if (exhausted && full.accepted())
                    return witness(exhausted_trial("Second half-step", second), "right");
            }
            if (exhausted)
            {
                if (!full.accepted())
                    return witness(exhausted_trial("Full step", full), "full");
                return witness(exhausted_trial("First half-step", first), "left");
            }
            if (trace && (!full.accepted() || !first.accepted() || !second.accepted()))
            {
                // A failed trial has no finite error ratio. Preserve the first
                // such event in preference to any subsequent numeric mismatch.
                const auto* reason = !full.accepted() ? "full" : !first.accepted() ? "half1" : "half2";
                auto& failed = !full.accepted() ? full : !first.accepted() ? first : second;
                if (trace->status != Accepted)
                {
                    if (node / 2 == trace->leaf)
                        note_child(*trace, node, reason, failed.status, 0., failed.diagnostic);
                }
                else
                {
                    trace->reason = reason;
                    trace->status = failed.status;
                    trace->diagnostic = single_line(std::move(failed.diagnostic));
                    trace->leaf = node;
                    trace->segment = trace->slot = 0;
                    trace->ratio = 0.;
                }
            }
            if (material)
                accepted_material.resize(material_start);
            ++refinements;
        }
        full = {};
        midpoint = {};
        finish = {};
        auto first = self(watching, self, stocks, state, left, depth + 1, 2 * node, retain_partition, start, midpoint);
        if (!first.accepted())
            return first;
        auto second = self(watching, self, first.endpoint->species, first.endpoint->population, right, depth + 1,
            2 * node + 1, retain_partition, midpoint, finish);
        if (!second.accepted())
            return second;
        return join(schema, std::move(first), std::move(second));
    };

    try
    {
        WindowMeasure finish;
        const auto run_tree = [&](auto watching)
        {
            return solve(
                watching, solve, species, population, batch, 0, 1, schedule && !schedule->leaves.empty(), {}, finish);
        };
        auto result = watch ? run_tree(std::true_type{}) : run_tree(std::false_type{});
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
    catch (const std::bad_alloc&)
    {
        return rejected(IntegrationFailure, "EQMOM window allocation failed.");
    }
    catch (const std::length_error&)
    {
        return rejected(IntegrationFailure, "EQMOM window capacity exceeded.");
    }
}
} // namespace

EqmomPopulationAdvance eqmom_source_detail::advance_substepped(const EqmomPopulationSchema& schema,
    const CellSpeciesState& species, const EqmomPopulationState& population, const EqmomEventBatch& batch,
    const EqmomSubstepControls& controls, const eqmom_source_detail::StageEvents& stage_events,
    eqmom_source_detail::SubstepSchedule* schedule, const EqmomBetaReductionPolicy* beta_reduction,
    bool reduce_resolved, BoussinesqSourceReceipts* receipts, NativeMaterialSteps* material,
    PositiveRulePolicy routed_policy, PanelStatistics* panel_stats)
{
    return advance_impl(schema, species, population, batch, controls, stage_events, schedule, beta_reduction,
        reduce_resolved, receipts, material, routed_policy, panel_stats, nullptr, nullptr, {});
}

EqmomPopulationAdvance eqmom_source_detail::advance_window_substepped(const EqmomPopulationSchema& schema,
    const CellSpeciesState& species, const EqmomPopulationState& population, const EqmomEventBatch& batch,
    const EqmomSubstepControls& controls, const eqmom_source_detail::StageEvents& stage_events,
    eqmom_source_detail::SubstepSchedule* schedule, const EqmomBetaReductionPolicy* beta_reduction,
    bool reduce_resolved, BoussinesqSourceReceipts* receipts, NativeMaterialSteps* material,
    PositiveRulePolicy routed_policy, PanelStatistics* panel_stats, ReplayControl* replay,
    const AcceptedStage& accepted)
{
    eqmom_event_detail::CohortCache cache;
    const bool eligible =
        schema.has_overlap() && schema.closure_versions().packing == EqmomPackingVersion::NativeCubicBeta1;
    return advance_impl(schema, species, population, batch, controls, stage_events, schedule, beta_reduction,
        reduce_resolved, receipts, material, routed_policy, panel_stats, eligible ? &cache : nullptr, replay, accepted);
}

EqmomPopulationAdvance advance_eqmom_population_substepped(const EqmomPopulationSchema& schema,
    const CellSpeciesState& species, const EqmomPopulationState& population, const EqmomEventBatch& batch,
    const EqmomSubstepControls& controls)
{
    return eqmom_source_detail::advance_window_substepped(schema, species, population, batch, controls, {}, nullptr,
        controls.beta_reduction ? &*controls.beta_reduction : nullptr, true);
}
} // namespace SimpleFluid::Reacting
