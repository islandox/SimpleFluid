#include "solvers/details/ALESpeciesConvergence.hh"
#include "solvers/details/ALESpeciesSnapshot.hh"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <type_traits>
#include <vector>

namespace
{
namespace A = SimpleFluid::detail::ale_species;
using Event = SimpleFluid::Reacting::SpeciesCompartmentEvents;

Event cancelling_event(double scale = 1)
{
    Event event;
    event.chemical_production = 1e-5 * scale;
    event.interphase_outflow = 1e-5 * scale;
    return event;
}

A::ConvergenceEntry entry(double raw, const Event& event)
{
    return {raw, A::source_cancellation_allowance(event)};
}

TEST(ALESpeciesConvergenceTest, OpposingGrossOperandsBoundObservedNetCancellationWithoutEditingReceipt)
{
    const auto event = cancelling_event();
    const double before = 1.08526096366957231e-21, after = -2.27309232329572005e-21;
    const auto old_entry = entry(before, event), new_entry = entry(after, event);
    const double expected = std::scalbn(event.chemical_production, -51);
    EXPECT_NEAR(static_cast<double>(old_entry.cancellation_allowance / expected), 1, 1e-15);
    EXPECT_DOUBLE_EQ(A::relative_change(old_entry, new_entry), 0);
    EXPECT_DOUBLE_EQ(old_entry.value, before);
    EXPECT_DOUBLE_EQ(new_entry.value, after);
}

TEST(ALESpeciesConvergenceTest, ResolvedNetVariationStillFailsTheRelativeGate)
{
    const auto event = cancelling_event();
    const auto before = entry(0, event);
    const auto after = entry(1e-14, event);
    const auto residual = A::relative_change(before, after);
    EXPECT_GT(residual, .999999);
    EXPECT_GT(residual, 1e-10);
    const double twice_combined_bounds = static_cast<double>(4 * before.cancellation_allowance);
    EXPECT_NEAR(A::relative_change(before, entry(twice_combined_bounds, event)), .5, 1e-15);
}

TEST(ALESpeciesConvergenceTest, UncancelledTinySourcesWithdrawalsAndStocksRetainPureRelativeComparison)
{
    Event production;
    production.chemical_production = 1e-21;
    Event withdrawal;
    withdrawal.external_withdrawal = 1e-21;
    for (const auto& event : {production, withdrawal, Event{}})
    {
        EXPECT_EQ(A::source_cancellation_allowance(event), 0);
        EXPECT_DOUBLE_EQ(A::relative_change(entry(1e-21, event), entry(2e-21, event)), .5);
    }
    // All material, number, heat, gross-event and subset-net entries use this zero-allowance constructor.
    const A::ConvergenceEntry inventory(1e-21), changed_inventory(2e-21);
    EXPECT_EQ(inventory.cancellation_allowance, 0);
    EXPECT_DOUBLE_EQ(A::relative_change(inventory, changed_inventory), .5);
    EXPECT_DOUBLE_EQ(A::relative_change(A::ConvergenceEntry(0), A::ConvergenceEntry(1e-300)), 1);
}

TEST(ALESpeciesConvergenceTest, OnlyMatchingSourceSignsContributeAndEscapeHasNoAllowance)
{
    Event event;
    event.chemical_production = 1;
    event.external_supply = 2;
    event.interphase_inflow = 4;
    event.chemical_consumption = 8;
    event.external_withdrawal = 16;
    event.interphase_outflow = 32;
    const auto expected = 63. * std::numeric_limits<double>::epsilon();
    EXPECT_EQ(A::source_cancellation_allowance(event), expected);
    event.physical_outflow = 1e100;
    EXPECT_EQ(A::source_cancellation_allowance(event), expected);
    Event escape;
    escape.physical_outflow = 1e100;
    EXPECT_EQ(A::source_cancellation_allowance(escape), 0);
}

TEST(ALESpeciesConvergenceTest, DecisionsAreInvariantUnderSmallAndLargeUnitScaling)
{
    for (const auto scale : {1e-200, 1., 1e200})
    {
        const auto event = cancelling_event(scale);
        EXPECT_DOUBLE_EQ(A::relative_change(entry(1.08526096366957231e-21 * scale, event),
                             entry(-2.27309232329572005e-21 * scale, event)), 0);
        EXPECT_GT(A::relative_change(entry(0, event), entry(1e-14 * scale, event)), .999999);
        EXPECT_DOUBLE_EQ(A::relative_change(A::ConvergenceEntry(1e-21 * scale),
                             A::ConvergenceEntry(2e-21 * scale)), .5);
    }
}

TEST(ALESpeciesConvergenceTest, SoleSolutionPhaseInheritsOnlyItsExactSpeciesCompartmentBound)
{
    using Phase = SimpleFluid::Reacting::SpeciesPhase;
    const SimpleFluid::Reacting::SpeciesCatalog catalog{{
        {17, "dissolved-only gas", .020, {{"A", 1}}, {Phase::Dissolved, Phase::Dispersed}},
        {91, "both solution phases", .040, {{"B", 1}}, {Phase::Liquid, Phase::Dissolved, Phase::Dispersed}},
        {4, "liquid-only reactant", .018, {{"C", 1}}, {Phase::Liquid}},
        {5, "liquid-only cancelling species", .010, {{"D", 1}}, {Phase::Liquid}}}};
    auto dissolved = cancelling_event();
    dissolved.species = 17;
    dissolved.phase = Phase::Dissolved;
    auto unrelated = cancelling_event(1e100);
    unrelated.species = 91;
    unrelated.phase = Phase::Dissolved;
    auto internal_liquid = unrelated;
    internal_liquid.phase = Phase::Liquid;
    Event reactant;
    reactant.species = 4;
    reactant.phase = Phase::Liquid;
    reactant.chemical_consumption = 1e-4;
    auto liquid_only = cancelling_event();
    liquid_only.species = 5;
    liquid_only.phase = Phase::Liquid;
    auto gas_population = cancelling_event(1e100);
    gas_population.species = 17;
    gas_population.phase = Phase::Dispersed;
    gas_population.population = "upper";
    const std::vector<Event> events{unrelated, internal_liquid, reactant, dissolved, liquid_only, gas_population};
    EXPECT_EQ(A::solution_subset_cancellation_allowance(catalog, 17, events),
        A::source_cancellation_allowance(dissolved));
    EXPECT_EQ(A::solution_subset_cancellation_allowance(catalog, 91, events), 0);
    EXPECT_EQ(A::solution_subset_cancellation_allowance(catalog, 4, events), 0);
    EXPECT_EQ(A::solution_subset_cancellation_allowance(catalog, 5, events),
        A::source_cancellation_allowance(liquid_only));
    auto duplicates = events;
    duplicates.push_back(dissolved);
    EXPECT_THROW((void) A::solution_subset_cancellation_allowance(catalog, 17, duplicates), std::logic_error);
    EXPECT_EQ(A::solution_subset_cancellation_allowance(catalog, 17, std::span<const Event>{}), 0);
    // A two-phase solution subset must still reject its unrelated tiny net variation.
    EXPECT_DOUBLE_EQ(A::relative_change(
                         A::ConvergenceEntry(1e-21, A::solution_subset_cancellation_allowance(catalog, 91, events)),
                         A::ConvergenceEntry(2e-21, A::solution_subset_cancellation_allowance(catalog, 91, events))), .5);
}

TEST(ALESpeciesConvergenceTest, ZeroAllowancePreservesTheOriginalBinary64GateAtItsAcceptanceBoundary)
{
    constexpr double tolerance = 1e-10;
    for (const auto before : {1e-200, .125, 1., 3.141592653589793, 1e200})
        for (const auto candidate : {before * (1 - tolerance), before * (1 + tolerance)})
            for (const auto after : {std::nextafter(candidate, 0.), candidate,
                     std::nextafter(candidate, std::numeric_limits<double>::infinity())})
            {
                const double original = std::abs(after - before) / std::max(std::abs(before), std::abs(after));
                const auto observed = A::relative_change(A::ConvergenceEntry(before), A::ConvergenceEntry(after));
                EXPECT_DOUBLE_EQ(observed, original);
                EXPECT_EQ(observed <= tolerance, original <= tolerance);
            }
}

TEST(ALESpeciesConvergenceTest, InvalidOperandsAndEntriesRejectWithoutAnInfiniteAllowance)
{
    for (const auto value : {-1., std::numeric_limits<double>::infinity(),
             std::numeric_limits<double>::quiet_NaN()})
    {
        auto event = cancelling_event();
        event.external_supply = value;
        EXPECT_THROW((void) A::source_cancellation_allowance(event), std::runtime_error);
        EXPECT_THROW((void) A::relative_change(A::ConvergenceEntry(0), A::ConvergenceEntry(0, value)),
            std::runtime_error);
    }
    EXPECT_THROW((void) A::relative_change(A::ConvergenceEntry(0),
                     A::ConvergenceEntry(std::numeric_limits<double>::infinity())), std::runtime_error);
    auto large = cancelling_event();
    large.chemical_production = large.interphase_outflow = std::numeric_limits<double>::max();
    const auto allowance = A::source_cancellation_allowance(large);
    EXPECT_TRUE(std::isfinite(allowance));
    EXPECT_GT(A::relative_change(entry(std::numeric_limits<double>::max(), large),
                  entry(-std::numeric_limits<double>::max(), large)), 1.99);
}

using DenseState = std::vector<A::ConvergenceEntry>;

auto visit_fixture(const DenseState& entries)
{
    return [&entries](auto& sink) {
        for (std::size_t index = 0; index < entries.size(); ++index)
            if (index == 109 || index == 117 || index == 119)
                sink.signed_net(entries[index].value, entries[index].cancellation_allowance);
            else
                sink.ordinary(entries[index].value);
    };
}

A::SnapshotMaximum dense_oracle(const DenseState& previous, const DenseState& current)
{
    A::SnapshotMaximum maximum;
    for (std::size_t index = 0; index < previous.size(); ++index)
    {
        const auto& before = previous[index];
        const auto& after = current[index];
        const double scale = std::max(std::abs(before.value), std::abs(after.value));
        double residual = 0;
        if (scale != 0 && !before.cancellation_allowance && !after.cancellation_allowance)
            residual = std::abs(after.value - before.value) / scale;
        else if (scale != 0)
        {
            const double difference = std::signbit(before.value) == std::signbit(after.value)
                                          ? std::abs(after.value - before.value) / scale
                                          : std::abs(before.value / scale) + std::abs(after.value / scale);
            residual = std::max(
                0., (difference - before.cancellation_allowance / scale) - after.cancellation_allowance / scale);
        }
        if (residual > maximum.residual)
            maximum = {residual, index, before, after};
    }
    return maximum;
}

void check_maximum(const A::SnapshotMaximum& actual, const A::SnapshotMaximum& expected)
{
    EXPECT_EQ(actual.residual, expected.residual);
    EXPECT_EQ(actual.index, expected.index);
    EXPECT_EQ(actual.before.value, expected.before.value);
    EXPECT_EQ(actual.after.value, expected.after.value);
    EXPECT_EQ(actual.before.cancellation_allowance, expected.before.cancellation_allowance);
    EXPECT_EQ(actual.after.cancellation_allowance, expected.after.cancellation_allowance);
    EXPECT_EQ(actual.residual <= 1e-10, expected.residual <= 1e-10);
}

TEST(ALESpeciesConvergenceTest, StreamingMatchesDenseMaximaAndFirstTieAcrossCorrectors)
{
    const auto layout = A::SnapshotLayout::typed(1, 1, 0, 2, 1);
    ASSERT_EQ(layout.cell_values, 102U);
    ASSERT_EQ(layout.values, 120U);
    ASSERT_EQ(layout.allowances, 3U);
    DenseState previous(120);
    previous[4] = 1.0;
    previous[109] = {0x1p-39, 0x1p-43};
    previous[119] = {1e-24, 1e-22};
    auto reference = A::SnapshotReference::capture(layout, visit_fixture(previous));
    auto current = previous;
    const auto compare = [&] {
        A::SnapshotMaximum maximum;
        reference = A::SnapshotReference::stage(std::move(reference), layout, visit_fixture(current), maximum);
        check_maximum(maximum, dense_oracle(previous, current));
        previous = current;
        return maximum;
    };
    EXPECT_EQ(compare().residual, 0);
    current[5] = 1e-300;
    current[6] = -1e-300;
    EXPECT_EQ(compare().index, 5U);
    current[5] = current[6] = 0.0;
    EXPECT_EQ(compare().index, 5U);
    current[109] = {0x1p-38, 0x1p-42};
    current[119] = {-1e-24, 1e-22};
    EXPECT_EQ(compare().index, 109U);
    for (const auto after : {1.0 - 1e-10, std::nextafter(1.0 - 1e-10, 1.0)})
    {
        current[4] = after;
        compare();
        current[4] = 1.0;
        compare();
    }
    for (const auto equal : {std::size_t{4}, std::size_t{119}})
    {
        current[equal] = 1e10;
        compare();
        current[equal] = 1e10 - 1;
        EXPECT_EQ(compare().residual, 1e-10);
        current[equal] = 1e10;
        compare();
        current[equal] = std::nextafter(1e10 - 1, 0.);
        EXPECT_GT(compare().residual, 1e-10);
    }
}

TEST(ALESpeciesConvergenceTest, IncompleteOrInvalidStreamCannotPublishACandidate)
{
    const auto layout = A::SnapshotLayout::typed(1, 1, 0, 2, 1);
    const DenseState accepted(120, 1.0);
    A::SnapshotMaximum maximum{.residual = .25, .index = 31};
    const auto capture = [&] { return A::SnapshotReference::capture(layout, visit_fixture(accepted)); };
    auto reference = capture();
    const auto interrupted = [](auto& sink) { sink.ordinary(17.); throw std::runtime_error("interrupted"); };
    EXPECT_THROW(reference = A::SnapshotReference::stage(std::move(reference), layout, interrupted, maximum),
        std::runtime_error);
    EXPECT_TRUE(reference.empty());
    EXPECT_EQ(maximum.index, 31U);
    EXPECT_EQ(maximum.residual, .25);
    EXPECT_THROW(A::SnapshotReference::stage(capture(), layout, [](auto& sink) { sink.ordinary(4.); }, maximum),
        std::logic_error);
    EXPECT_THROW(A::SnapshotReference::stage(
                     capture(), layout, [](auto& sink) { sink.signed_net(1., 0.); }, maximum),
        std::logic_error);
    auto retry = capture();
    auto trial = accepted;
    trial.back() = 0.;
    retry = A::SnapshotReference::stage(std::move(retry), layout, visit_fixture(trial), maximum);
    check_maximum(maximum, dense_oracle(accepted, trial));
    EXPECT_THROW(A::SnapshotLayout::typed(std::numeric_limits<std::size_t>::max(), 1, 0, 0, 0), std::length_error);
}

TEST(ALESpeciesConvergenceTest, SnapshotSizesCountRankEventsOnceEvenWithoutOwnedCells)
{
    static_assert(!std::is_copy_constructible_v<A::SnapshotReference>);
    const auto populated = A::SnapshotLayout::typed(153458, 7, 2, 42, 7);
    EXPECT_EQ(populated.cell_values, 153458U * 402U);
    EXPECT_EQ(populated.values, populated.cell_values + 350);
    EXPECT_EQ(populated.allowances, 49U);

    const auto empty_rank = A::SnapshotLayout::typed(0, 7, 2, 42, 7);
    ASSERT_EQ(empty_rank.cell_values, 0U);
    ASSERT_EQ(empty_rank.values, 350U);
    ASSERT_EQ(empty_rank.allowances, 49U);
    const auto emit = [](auto& sink, double last_net) {
        for (size_t event = 0; event < 42; ++event)
        {
            for (size_t field = 0; field < 7; ++field) sink.ordinary(0.);
            sink.signed_net(0., 0.);
        }
        for (size_t subset = 0; subset < 7; ++subset)
        {
            sink.ordinary(0.);
            sink.signed_net(subset == 6 ? last_net : 0., 0.);
        }
    };
    auto ref = A::SnapshotReference::capture(empty_rank, [&](auto& sink) { emit(sink, 0.); });
    A::SnapshotMaximum maximum;
    ref = A::SnapshotReference::stage(std::move(ref), empty_rank, [&](auto& sink) { emit(sink, 1e-290); }, maximum);
    EXPECT_EQ(maximum.index, 349U);
    EXPECT_EQ(maximum.residual, 1.);
}

TEST(ALESpeciesConvergenceTest, MixedSnapshotRetainsFourthMomentAtFixedNumberAndKg)
{
    const auto stock = A::SnapshotLayout::typed(1, 1, 1, 0, 0);
    const auto mixed = A::SnapshotLayout::typed(1, 1, 1, 0, 0, {}, 8, 17);
    const auto different_basis = A::SnapshotLayout::typed(1, 1, 1, 0, 0, {}, 8, 18);
    ASSERT_EQ(mixed.cell_values, stock.cell_values + 8);
    EXPECT_NE(mixed, different_basis);
    const auto emit = [&](auto& sink, double fourth)
    {
        for (std::size_t k = 0; k < stock.values; ++k)
            sink.ordinary(0.);
        for (const double moment : std::array{1., .5, .3333333333333333, .25, fourth, 1., .5, .25})
            sink.ordinary(moment);
    };
    auto reference = A::SnapshotReference::capture(mixed, [&](auto& sink) { emit(sink, .2); });
    A::SnapshotMaximum maximum;
    reference = A::SnapshotReference::stage(std::move(reference), mixed, [&](auto& sink) { emit(sink, .21); }, maximum);
    EXPECT_EQ(maximum.index, stock.values + 4);
    EXPECT_GT(maximum.residual, 0.);
}

TEST(ALESpeciesConvergenceTest, LiquidOnlyOmissionsReduceStorageButKeepDenseEventOrdinals)
{
    const auto sized = A::SnapshotLayout::typed(153458, 7, 2, 42, 7, {6, 30, 6});
    EXPECT_EQ(sized.cell_values, 153458U * 192U);
    EXPECT_EQ(sized.values, sized.cell_values + 104);
    EXPECT_EQ(sized.allowances, 19U);
    EXPECT_EQ(sized.logical_cell_values, 153458U * 402U);
    EXPECT_THROW(A::SnapshotLayout::typed(1, 2, 1, 10, 2, {3, 4, 1}), std::logic_error);

    const auto layout = A::SnapshotLayout::typed(0, 2, 1, 10, 2, {1, 4, 1});
    ASSERT_EQ(layout.values, 51U);
    ASSERT_EQ(layout.allowances, 8U);
    const auto emit = [](auto& sink, double solution_net) {
        for (std::size_t event = 0; event < 10; ++event)
        {
            if (event >= 2 && event % 2 == 0)
                sink.skip(8);
            else
            {
                for (std::size_t field = 0; field < 7; ++field) sink.ordinary(0.);
                sink.signed_net(0., 0.);
            }
        }
        sink.skip(1);
        sink.signed_net(solution_net, .125);
        sink.ordinary(0.);
        sink.signed_net(solution_net, .125);
    };
    auto ref = A::SnapshotReference::capture(layout, [&](auto& sink) { emit(sink, 0.); });
    A::SnapshotMaximum maximum;
    ref = A::SnapshotReference::stage(std::move(ref), layout, [&](auto& sink) { emit(sink, 1.); }, maximum);
    EXPECT_EQ(maximum.index, 81U);
    EXPECT_EQ(maximum.residual, .75);
    EXPECT_EQ(maximum.before.cancellation_allowance, .125);
    EXPECT_EQ(maximum.after.cancellation_allowance, .125);
}

struct GasCell
{
    std::vector<std::vector<double>> blocks;
    double stock = 1., total_number = 1.;
};

constexpr std::size_t first_segment_slot = 11, non_eqmom_cell_slots = 161;
constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr A::SegmentScale cubic_beta{0, 3, true, 1.};

A::SnapshotLayout gas_layout(
    std::span<const A::SegmentScale> segments, double mass = 1., std::size_t owned = 1, std::uint64_t fingerprint = 17)
{
    const auto width = std::accumulate(segments.begin(), segments.end(), std::size_t{0},
        [](std::size_t total, const auto& segment) { return total + segment.width; });
    return A::SnapshotLayout::typed(owned, 2, 1, 2, 1, {1, 1, 1}, width, fingerprint, mass, segments);
}

template<bool Flat = false> auto visit_gas_cells(std::span<const GasCell> cells, A::ConvergenceEntry net = {})
{
    return [cells, net](auto& sink)
    {
        for (std::size_t owned = 0; owned < cells.size(); ++owned)
        {
            const auto& cell = cells[owned];
            sink.ordinary(0.);
            sink.ordinary(cell.stock);
            for (int phase = 0; phase < 4; ++phase)
            {
                sink.skip(1);
                sink.ordinary(0.);
            }
            sink.ordinary(cell.total_number);
            for (std::size_t r = 0; r < cell.blocks.size(); ++r)
            {
                if constexpr (Flat)
                    for (const double value : cell.blocks[r])
                        sink.ordinary(value);
                else
                    sink.eqmom_segment(owned, r, cell.blocks[r]);
            }
            // Remaining feedback and ledger slots. Omit the liquid-only stock in
            // four compartments for each of the six source/delta packets.
            sink.skip(24);
            for (int slot = 0; slot < 126; ++slot)
                sink.ordinary(0.);
        }
        sink.skip(8);
        for (int slot = 0; slot < 7; ++slot)
            sink.ordinary(0.);
        sink.signed_net(net.value, net.cancellation_allowance);
        sink.skip(1);
        sink.signed_net(0., 0.);
    };
}

std::vector<double> cubic_dirac(double count, double x = .5)
{
    return {count, count * x, count * x * x * x};
}

A::SnapshotLeaders stage_gas(const A::SnapshotLayout& layout, const GasCell& before, const GasCell& after,
    A::ConvergenceEntry before_net = {}, A::ConvergenceEntry after_net = {})
{
    auto reference = A::SnapshotReference::capture(layout, visit_gas_cells(std::span{&before, 1}, before_net));
    A::SnapshotMaximum maximum;
    A::SnapshotLeaders leaders;
    reference = A::SnapshotReference::stage(
        std::move(reference), layout, visit_gas_cells(std::span{&after, 1}, after_net), maximum, &leaders);
    check_maximum(maximum, leaders.effective.maximum);
    return leaders;
}

TEST(ALESpeciesConvergenceTest, SubatomicBlocks)
{
    const auto layout = gas_layout(std::span{&cubic_beta, 1});
    const GasCell vacuum{{cubic_dirac(0.)}};
    for (const double count : {0x1p-40, 0x1p-30})
    {
        const auto leaders = stage_gas(layout, vacuum, {{cubic_dirac(count)}});
        check_maximum(leaders.raw.maximum, {1., first_segment_slot, 0., count});
        check_maximum(leaders.effective.maximum, {count, first_segment_slot, 0., count});
        EXPECT_EQ(leaders.effective.maximum.residual <= 1e-10, count == 0x1p-40);
        EXPECT_EQ(leaders.unscaled.maximum.residual, 0.);
        const auto& location = leaders.effective.location;
        EXPECT_EQ(location.cell, 0U);
        EXPECT_EQ(location.segment, 0U);
        EXPECT_EQ(location.coordinate, 0U);
        EXPECT_EQ(location.before_count, 0.);
        EXPECT_EQ(location.after_count, count);
        EXPECT_EQ(location.count_scale, 1.);
    }

    const double below = std::nextafter(1., 0.);
    for (const double count : {below, 1., std::nextafter(1., infinity)})
    {
        const GasCell left{{cubic_dirac(below, .25)}}, right{{cubic_dirac(count, .5)}};
        for (const bool reverse : {false, true})
        {
            const auto& x = reverse ? right : left;
            const auto& y = reverse ? left : right;
            const auto leaders = stage_gas(layout, x, y);
            // The shape change leads the raw gate on Z. With unit count scale
            // the larger absolute change in the first moment leads instead.
            const auto check_coordinate = [&](std::size_t k, double denominator)
            {
                const double before = x.blocks[0][k], after = y.blocks[0][k];
                return A::SnapshotMaximum{
                    std::abs(before - after) / denominator, first_segment_slot + k, before, after};
            };
            const auto raw = check_coordinate(2, count / 8.);
            check_maximum(leaders.raw.maximum, raw);
            if (count == below)
            {
                check_maximum(leaders.effective.maximum, check_coordinate(1, 1.));
                EXPECT_EQ(leaders.unscaled.maximum.residual, 0.);
            }
            else
            {
                check_maximum(leaders.effective.maximum, raw);
                check_maximum(leaders.unscaled.maximum, raw);
            }
        }
    }

    constexpr A::SegmentScale final_segment{0, 3, true, 4.4078864455278984e-14};
    constexpr double atom_kg = 1.6605390671738466e-27;
    constexpr double old_z = 1.0063844188169556e-59, new_z = 1.0062359030962656e-59;
    // For a fixed mean of 1/4, each normalized Z is strictly between
    // E[x]^3 and E[x], so it is attained by a positive Beta kernel.
    constexpr double count = 16. * old_z;
    const auto logged = stage_gas(gas_layout(std::span{&final_segment, 1}, atom_kg), {{{count, count / 4., old_z}}},
        {{{count, count / 4., new_z}}});
    EXPECT_EQ(logged.effective.maximum.index, first_segment_slot + 2);
    EXPECT_EQ(logged.effective.location.before_count, count);
    EXPECT_EQ(logged.effective.location.after_count, count);
    EXPECT_NEAR(logged.raw.maximum.residual / 1.47573549e-4, 1., 1e-8);
    EXPECT_NEAR(logged.effective.maximum.residual / 3.94234e-50, 1., 1e-6);
}

template<std::size_t Size>
std::vector<double> positive_block(const std::array<int, Size>& weight_shift, const std::array<int, Size>& orders)
{
    std::vector<double> block;
    for (const int order : orders)
    {
        double moment = 0;
        for (std::size_t point = 0; point < Size; ++point)
        {
            const double x = static_cast<double>(point + 1) / 8.;
            double term = std::scalbn(512. + weight_shift[point], -13);
            for (int k = 0; k < order; ++k)
                term *= x;
            moment += term;
        }
        block.push_back(moment);
    }
    return block;
}

template<std::size_t Size>
void check_beta_coordinates(const std::array<int, Size>& orders, const std::array<std::array<int, Size>, Size>& shifts)
{
    const A::SegmentScale segment{0, Size, true, 1.};
    const auto layout = gas_layout(std::span{&segment, 1});
    const auto before = positive_block(std::array<int, Size>{}, orders);
    for (std::size_t k = 0; k < Size; ++k)
    {
        SCOPED_TRACE(k);
        const auto after = positive_block(shifts[k], orders);
        for (std::size_t j = 0; j < Size; ++j)
            if (j != k)
                EXPECT_EQ(before[j], after[j]);
        const double difference = std::abs(before[k] - after[k]);
        ASSERT_GT(difference, 0.);
        const auto leaders = stage_gas(layout, {{before}}, {{after}});
        check_maximum(leaders.effective.maximum, {difference, first_segment_slot + k, before[k], after[k]});
        EXPECT_EQ(leaders.effective.location.coordinate, k);
    }
}

TEST(ALESpeciesConvergenceTest, SubatomicBlocksCompareEveryBetaCoordinate)
{
    // At interior points i/8 these integer shifts preserve the other tested
    // polynomial orders exactly, with every shifted weight still positive.
    check_beta_coordinates(
        std::array{0, 1, 3}, std::array{std::array{5, -4, 1}, std::array{-19, 26, -7}, std::array{1, -2, 1}});
    check_beta_coordinates(std::array{0, 1, 2, 3, 4},
        std::array{std::array{5, -10, 10, -5, 1}, std::array{-77, 214, -234, 122, -25},
            std::array{71, -236, 294, -164, 35}, std::array{-7, 26, -36, 22, -5}, std::array{1, -4, 6, -4, 1}});
}

TEST(ALESpeciesConvergenceTest, SubatomicBlocksKeepOrdinaryAndSignedLeaders)
{
    constexpr std::array segments{cubic_beta, A::SegmentScale{3, 3, false, infinity}};
    const auto layout = gas_layout(segments);
    const GasCell before{{cubic_dirac(0.), {.125, .25, .5}}};
    GasCell after{{cubic_dirac(0x1p-40), {.125, .5, 2.}}};
    const auto gamma = stage_gas(layout, before, after);
    check_maximum(gamma.effective.maximum, {.75, first_segment_slot + 5, .5, 2.});
    check_maximum(gamma.effective.maximum, gamma.unscaled.maximum);
    EXPECT_EQ(gamma.effective.location.segment, 1U);
    EXPECT_EQ(gamma.effective.location.coordinate, 2U);
    EXPECT_EQ(gamma.effective.location.count_scale, 0.);
    EXPECT_EQ(gamma.raw.maximum.index, first_segment_slot);

    after.blocks[1] = before.blocks[1];
    after.stock = 2.;
    const auto stocks = stage_gas(layout, before, after);
    check_maximum(stocks.effective.maximum, {.5, 1, 1., 2.});
    check_maximum(stocks.effective.maximum, stocks.unscaled.maximum);
    EXPECT_EQ(stocks.effective.location.cell, 0U);
    EXPECT_EQ(stocks.effective.location.segment, A::SnapshotLocation::absent);
    after.stock = before.stock;
    after.total_number = 2.;
    const auto counts = stage_gas(layout, before, after);
    check_maximum(counts.effective.maximum, {.5, first_segment_slot - 1, 1., 2.});
    check_maximum(counts.effective.maximum, counts.unscaled.maximum);

    after.total_number = before.total_number;
    const auto cancelled = stage_gas(layout, before, after, {-.125, .25}, {.125, .25});
    EXPECT_EQ(cancelled.effective.maximum.index, first_segment_slot);
    EXPECT_EQ(cancelled.unscaled.maximum.residual, 0.);
    const auto signed_change = stage_gas(layout, before, after, {-.125, .0625}, {.125, .0625});
    check_maximum(signed_change.effective.maximum, {1., non_eqmom_cell_slots + 6 + 15, {-.125, .0625}, {.125, .0625}});
    check_maximum(signed_change.effective.maximum, signed_change.unscaled.maximum);

    const auto disabled = gas_layout(segments, 0.);
    const auto legacy = A::SnapshotLayout::typed(1, 2, 1, 2, 1, {1, 1, 1}, 6, 17);
    auto flat = A::SnapshotReference::capture(legacy, visit_gas_cells<true>(std::span{&before, 1}));
    A::SnapshotMaximum flat_maximum;
    flat =
        A::SnapshotReference::stage(std::move(flat), legacy, visit_gas_cells<true>(std::span{&after, 1}), flat_maximum);
    const auto zero = stage_gas(disabled, before, after);
    check_maximum(zero.effective.maximum, flat_maximum);
    check_maximum(zero.raw.maximum, flat_maximum);
    check_maximum(zero.unscaled.maximum, flat_maximum);
    EXPECT_EQ(std::bit_cast<std::uint64_t>(zero.effective.maximum.residual),
        std::bit_cast<std::uint64_t>(flat_maximum.residual));
}

TEST(ALESpeciesConvergenceTest, SubatomicBlocksRejectInvalidLayoutsOnEmptyOwners)
{
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    const auto valid_segments = std::span{&cubic_beta, 1};
    for (const double mass : {-1., infinity, nan})
        EXPECT_THROW(gas_layout(valid_segments, mass, 0), std::invalid_argument);
    EXPECT_THROW(gas_layout({}, 1., 0), std::invalid_argument);
    for (const auto& invalid : {A::SegmentScale{1, 3, true, 1.}, A::SegmentScale{0, 4, true, 1.},
             A::SegmentScale{0, 3, true, 0.}, A::SegmentScale{0, 3, true, -1.}, A::SegmentScale{0, 3, true, nan},
             A::SegmentScale{0, 3, true, infinity}, A::SegmentScale{0, 3, false, 1.}})
        EXPECT_THROW(gas_layout(std::span{&invalid, 1}, 1., 0), std::invalid_argument);
    const std::array misplaced_tail{A::SegmentScale{0, 3, false, infinity}, A::SegmentScale{3, 3, true, 1.}};
    EXPECT_THROW(gas_layout(misplaced_tail, 1., 0), std::invalid_argument);
    EXPECT_THROW(A::SnapshotLayout::typed(0, 2, 1, 0, 0, {}, 2, 17, 1., valid_segments), std::invalid_argument);
    EXPECT_THROW(A::SnapshotLayout::typed(0, 2, 1, 0, 0, {}, 4, 17, 1., valid_segments), std::invalid_argument);
    const A::SegmentScale tiny_upper{0, 3, true, std::numeric_limits<double>::denorm_min()};
    EXPECT_THROW(gas_layout(std::span{&tiny_upper, 1}, 1., 0), std::invalid_argument);
    EXPECT_NO_THROW(gas_layout(std::span{&tiny_upper, 1}, 0., 0));
    const A::SegmentScale huge_upper{0, 3, true, std::numeric_limits<double>::max()};
    EXPECT_THROW(
        gas_layout(std::span{&huge_upper, 1}, std::numeric_limits<double>::denorm_min(), 0), std::invalid_argument);
    EXPECT_THROW(gas_layout(valid_segments, 1., std::numeric_limits<std::size_t>::max()), std::length_error);

    // The descriptors are owned and the derived scale ignores caller scratch.
    auto scratch = std::array{cubic_beta};
    scratch[0].count_scale = nan;
    const auto layout = gas_layout(scratch, 1., 0);
    scratch[0].upper_kg = 2.;
    EXPECT_EQ(layout, gas_layout(valid_segments, 1., 0));
    const auto capture = [&] { return A::SnapshotReference::capture(layout, visit_gas_cells({})); };
    A::SnapshotMaximum maximum;
    A::SnapshotLeaders leaders;
    auto accepted = A::SnapshotReference::stage(capture(), layout, visit_gas_cells({}, {0x1p-50}), maximum, &leaders);
    check_maximum(maximum, {1., 15, 0., 0x1p-50});
    check_maximum(maximum, leaders.unscaled.maximum);
    EXPECT_EQ(leaders.effective.location.cell, A::SnapshotLocation::absent);
    for (const auto& drift :
        {gas_layout(scratch, 1., 0), gas_layout(valid_segments, 2., 0), gas_layout(valid_segments, 1., 0, 18)})
        EXPECT_THROW(A::SnapshotReference::stage(capture(), drift, visit_gas_cells({}), maximum), std::logic_error);
}

TEST(ALESpeciesConvergenceTest, SubatomicBlocksRejectInvalidCoordinatesAndIncompleteStages)
{
    constexpr std::array segments{cubic_beta, A::SegmentScale{3, 3, true, 2.}};
    const auto layout = gas_layout(segments);
    const GasCell vacuum{{cubic_dirac(0.), cubic_dirac(0.)}};
    const auto capture = [&] { return A::SnapshotReference::capture(layout, visit_gas_cells(std::span{&vacuum, 1})); };
    A::SnapshotMaximum maximum{.25, 41, 2., 3.};
    A::SnapshotLeaders leaders;
    leaders.raw.maximum.index = 42;
    leaders.effective.maximum.index = 43;
    leaders.unscaled.maximum.index = 44;
    for (const auto& invalid : {std::vector{0., 0x1p-50, 0x1p-60}, std::vector{0x1p-50, 0x1p-49, 0x1p-60},
             std::vector{0x1p-50, 0x1p-51, 0.}, std::vector{0x1p-50, 0x1p-51, -0x1p-60},
             std::vector{0x1p-50, 0x1p-51, std::numeric_limits<double>::quiet_NaN()},
             std::vector{0x1p-50, 0x1p-51, infinity}})
    {
        const GasCell cell{{cubic_dirac(0x1p-40), invalid}};
        const auto visit = visit_gas_cells(std::span{&cell, 1});
        EXPECT_THROW(A::SnapshotReference::capture(layout, visit), std::runtime_error);
        EXPECT_THROW(A::SnapshotReference::stage(capture(), layout, visit, maximum, &leaders), std::runtime_error);
    }

    EXPECT_THROW(A::SnapshotReference::capture(layout, visit_gas_cells<true>(std::span{&vacuum, 1})), std::logic_error);
    for (const auto& bad : {std::array{0U, 0U, 3U, 10U}, std::array{1U, 0U, 3U, 11U}, std::array{0U, 1U, 3U, 11U},
             std::array{0U, 0U, 2U, 11U}})
    {
        const auto invalid_stream = [&](auto& sink)
        {
            sink.skip(4);
            for (unsigned k = 4; k < bad[3]; ++k)
                sink.ordinary(0.);
            const std::array block{0., 0., 0.};
            sink.eqmom_segment(bad[0], bad[1], std::span{block}.first(bad[2]));
        };
        EXPECT_THROW(
            A::SnapshotReference::stage(capture(), layout, invalid_stream, maximum, &leaders), std::logic_error);
    }

    const GasCell trial{{cubic_dirac(0x1p-40), cubic_dirac(0.)}};
    const auto visit = visit_gas_cells(std::span{&trial, 1});
    const auto interrupted = [&](auto& sink)
    {
        visit(sink);
        throw std::runtime_error("interrupted after visiting the candidate");
    };
    auto reference = capture();
    EXPECT_THROW(reference = A::SnapshotReference::stage(std::move(reference), layout, interrupted, maximum, &leaders),
        std::runtime_error);
    EXPECT_TRUE(reference.empty());
    check_maximum(maximum, {.25, 41, 2., 3.});
    EXPECT_EQ(leaders.raw.maximum.index, 42U);
    EXPECT_EQ(leaders.effective.maximum.index, 43U);
    EXPECT_EQ(leaders.unscaled.maximum.index, 44U);

    const auto layout_two_cells = gas_layout(segments, 1., 2);
    const std::array old_cells{vacuum, vacuum}, new_cells{vacuum, trial};
    reference = A::SnapshotReference::capture(layout_two_cells, visit_gas_cells(old_cells));
    reference = A::SnapshotReference::stage(
        std::move(reference), layout_two_cells, visit_gas_cells(new_cells), maximum, &leaders);
    check_maximum(maximum, {0x1p-40, non_eqmom_cell_slots + 6 + first_segment_slot, 0., 0x1p-40});
    EXPECT_EQ(leaders.effective.location.cell, 1U);
    reference = A::SnapshotReference::stage(
        std::move(reference), layout_two_cells, visit_gas_cells(new_cells), maximum, &leaders);
    check_maximum(maximum, {});
}
} // namespace
