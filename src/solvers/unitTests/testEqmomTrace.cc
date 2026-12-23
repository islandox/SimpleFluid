/** @file testEqmomTrace.cc
 * @brief Opt-in leader attribution and owner-side aggregation of per-job panel diagnostics.
 */
#include "equations/details/EqmomPanelTrace.hh"
#include "equations/details/EqmomReplay.hh"
#include "solvers/details/ALEGasLeaderTrace.hh"
#include "solvers/details/ALEReplayGuard.hh"
#include <Teuchos_DefaultSerialComm.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstdlib>
#include <optional>
#include <string>

namespace
{
namespace Gas = SimpleFluid::detail::ale_species;
namespace Panel = SimpleFluid::Reacting::eqmom_source_detail;

struct Flag
{
    const char* name;
    std::optional<std::string> saved;

    explicit Flag(const char* key) : name(key)
    {
        if (const char* previous = std::getenv(name))
            saved = previous;
        unsetenv(name);
    }
    ~Flag()
    {
        if (saved)
            setenv(name, saved->c_str(), 1);
        else
            unsetenv(name);
    }
};

TEST(EqmomTrace, EffectiveLeaderUsesTheGasGateAndExistingGlobalReduction)
{
    const Flag flag("SIMPLEFLUID_ALE_GAS_LEADER_TRACE");
    const std::array segments{Gas::SegmentScale{0, 3, true, 1.}};
    const auto layout = Gas::SnapshotLayout::typed(1, 0, 0, 0, 0, {}, 3, 1, 1., segments);
    const auto visit = [&](bool after)
    {
        return [&, after](auto& sink)
        {
            const std::array moments{.5, after ? .25 : .125, after ? .015625 : .0625};
            sink.eqmom_segment(0, 0, moments);
            sink.ordinary(after ? 1. : .9375);
            for (std::size_t i = 4; i < layout.values; ++i)
                sink.ordinary(0.);
        };
    };
    const auto emit = [&](double global)
    {
        auto ref = Gas::SnapshotReference::capture(layout, visit(false));
        Gas::SnapshotLeaders leaders;
        Gas::SnapshotMaximum best;
        const bool trace = Gas::gas_leader_trace_enabled();
        ref = Gas::SnapshotReference::stage(std::move(ref), layout, visit(true), best, trace ? &leaders : nullptr);
        EXPECT_EQ(best.residual, .125);
        testing::internal::CaptureStderr();
        if (trace)
            Gas::trace_gas_leaders(2, 14, 3, global, leaders);
        return testing::internal::GetCapturedStderr();
    };
    EXPECT_TRUE(emit(.125).empty());
    ASSERT_EQ(setenv(flag.name, "1", 1), 0);
    const auto message = emit(.125);
    EXPECT_NE(message.find("ALE_GAS_LEADER rank=2 step=14 corrector=3 winner=1 global=0.125 effective=0.125 ordinal=1 "
                           "cell=0 segment=0 channel=1"),
        std::string::npos);
    EXPECT_NE(message.find("count_scale=1 winner_raw=0.5 raw=0.75 raw_ordinal=2 unscaled=0.0625 unscaled_ordinal=3"),
        std::string::npos);
    EXPECT_NE(emit(.25).find("winner=0"), std::string::npos);
}

TEST(EqmomTrace, DetachedCountersFoldOnceWithPerJobHighWaterMarks)
{
    const Flag flag("SIMPLEFLUID_EQMOM_PANEL_TRACE");
    std::array<Panel::PanelStatistics, 2> jobs{};
    jobs[0].terminal[static_cast<std::size_t>(Panel::PanelFailure::FiveOrders)] = 2;
    jobs[1].terminal[static_cast<std::size_t>(Panel::PanelFailure::FiveOrders)] = 1;
    jobs[0].retention_cache = {2, 1, 1, 0, 0};
    jobs[1].retention_cache = {2, 0, 0, 1, 1};
    jobs[0].cache_hits = 3;
    jobs[1].cache_hits = 4;
    jobs[0].peak_nodes = 8;
    jobs[1].peak_nodes = 6;
    jobs[0].orders[4] = 1;
    jobs[0].orders[15] = 9;
    jobs[0].orders[10] = 3;
    jobs[1].orders[12] = 4;
    jobs[1].methods[static_cast<std::size_t>(Panel::PanelMethod::BetaLaguerre)] = 2;
    jobs[1].orders[4] = 2;
    jobs[0].routed_legacy[9] = 2;
    jobs[1].routed_legacy[9] = 3;
    jobs[0].wheeler_attempts = 2;
    jobs[0].wheeler_certified = 2;
    jobs[1].wheeler_attempts = 3;
    jobs[1].wheeler_certified = 2;
    jobs[1].wheeler_fallbacks = 1;
    jobs[1].wheeler_unwinds = 2;
    jobs[0].retention_total = 8;
    jobs[1].retention_total = 7;
    jobs[1].retention_eligible = 3;
    jobs[1].retention_adapted_used = 2;
    jobs[1].retention_adapted_fallback = 1;
    jobs[0].retention_nodes = 16;
    jobs[1].routed_nodes = 8;
    const auto emit = [&]
    {
        testing::internal::CaptureStderr();
        if (Panel::panel_trace_enabled())
            Panel::trace_panels(1, .25, .125, true, jobs);
        return testing::internal::GetCapturedStderr();
    };
    EXPECT_TRUE(emit().empty());
    ASSERT_EQ(setenv(flag.name, "0", 1), 0);
    EXPECT_TRUE(emit().empty());
    ASSERT_EQ(setenv(flag.name, "1", 1), 0);
    const auto message = emit();
    EXPECT_NE(message.find("peak_wheeler=5,4,1,2 order15=9\n"), std::string::npos);
    EXPECT_NE(message.find("orders_10_12=3,4 beta_laguerre=2 "), std::string::npos);
    EXPECT_NE(message.find("EQMOM_PANEL rank=1 time=0.25 dt=0.125 detached=1"), std::string::npos);
    for (const auto field : {"retention_total=15 retention_eligible=3 retention_adapted_used=2 "
                             "retention_adapted_fallback=1 retention_shadow_decision_flips=0 ",
             "matching=3,0,0,0 ", "retention_cache=4,1,1,1,1 ", "cache_hits=7 ", "peak_nodes=8 ", "retention_nodes=16 ",
             "routed_nodes=8 ", "orders_4_5_6_8_16=3,0,0,0,0 ", "routed_legacy=0,0,0,0,0,0,0,0,0,5 "})
        EXPECT_NE(message.find(field), std::string::npos) << field;
    EXPECT_EQ(std::count(message.begin(), message.end(), '\n'), 1);
}
TEST(EqmomTrace, ScheduleChangesIncludeImplicitRootAndWorstLeaf)
{
    const Teuchos::SerialComm<int> comm;
    std::array<Panel::SubstepSchedule, 3> old{}, next{};
    old[1].leaves = {2, 3};
    next[0].leaves = {2, 3};
    next[1].leaves = {4, 5, 6, 7};
    const auto emit = [&](bool enabled)
    {
        Panel::ReplayBatch batch(false, enabled);
        batch.resize(old.size());
        if (auto* cell = batch.prepare(1, 300., 101325.))
        {
            cell->leaf = 2;
            cell->segment = 1;
            cell->slot = 2;
            cell->reason = "moment";
            cell->ratio = 1.25;
        }
        testing::internal::CaptureStderr();
        batch.trace_changes(comm, 11, 8, old, next);
        return testing::internal::GetCapturedStderr();
    };
    EXPECT_TRUE(emit(false).empty());
    const auto text = emit(true);
    EXPECT_NE(
        text.find(
            "ALE_SCHEDULE_DIFF step=11 corrector=8 changed_cells=2 delta_leaves=3 depth_old_new=0:1:0,1:2:2,2:0:4"),
        std::string::npos);
    EXPECT_NE(
        text.find(
            "rank=0 cell=1 old_leaves=2 new_leaves=4 old_depth=1 new_depth=2 leaf=2 segment=1 slot=2 reason=moment"),
        std::string::npos);
    EXPECT_NE(text.find("err_over_rtol=1.25 T=300 P=101325"), std::string::npos);
    EXPECT_EQ(std::count(text.begin(), text.end(), '\n'), 3);
}

TEST(EqmomTrace, ReappearingCellsAndAbortedBatchesKeepCertification)
{
    std::vector<std::uint8_t> active;
    Panel::ReplayBatch discovery(false, false);
    discovery.resize(2, &active);
    EXPECT_EQ(discovery.prepare(0, 300, 1), nullptr);
    discovery.complete();
    EXPECT_EQ(active, (std::vector<std::uint8_t>{1, 0}));
    {
        Panel::ReplayBatch abandoned(true, false);
        abandoned.resize(2, &active);
        EXPECT_FALSE(abandoned.prepare(1, 300, 1)->provisional);
    }
    EXPECT_EQ(active, (std::vector<std::uint8_t>{1, 0}));
    Panel::ReplayBatch next(true, false);
    next.resize(2, &active);
    EXPECT_TRUE(next.prepare(0, 300, 1)->provisional);
    EXPECT_FALSE(next.prepare(1, 300, 1)->provisional);
    next.complete();
    EXPECT_EQ(active, (std::vector<std::uint8_t>{1, 1}));
}

TEST(EqmomTrace, LeafWatchFiltersByStepAndFlushesEveryCorrectorInOwnerOrder)
{
    const Flag flag("SIMPLEFLUID_ALE_LEAF_WATCH");
    const auto capture = []
    {
        Gas::ReplayGuard guard;
        guard.read_watch(11);
        testing::internal::CaptureStderr();
        for (int corrector : {7, 8})
        {
            Panel::ReplayBatch batch(false, false);
            batch.configure_watch(guard.watched);
            for (auto cell : {8319, 8117, 5})
                if (auto* control = batch.prepare(cell, 300, 1))
                    for (auto node : control->watch->nodes)
                        control->watch->records.push_back("node=" + std::to_string(node));
            batch.flush_watch(11, corrector, 2);
        }
        return testing::internal::GetCapturedStderr();
    };
    EXPECT_TRUE(capture().empty());
    setenv(flag.name, "10:5:2,11:8319:31,bad,11:8117:26", 1);
    EXPECT_EQ(capture(), "ALE_LEAF_WATCH step=11 corrector=7 rank=2 cell=8117 node=26\n"
                         "ALE_LEAF_WATCH step=11 corrector=7 rank=2 cell=8319 node=31\n"
                         "ALE_LEAF_WATCH step=11 corrector=8 rank=2 cell=8117 node=26\n"
                         "ALE_LEAF_WATCH step=11 corrector=8 rank=2 cell=8319 node=31\n");
}

TEST(EqmomTrace, ReplayControlIsScopedToIssuingModel)
{
    Panel::ReplayBatch first(true, false), other(false, true);
    std::vector<std::uint8_t> previous{1, 1};
    first.resize(2, &previous);
    ASSERT_EQ(Panel::ReplayScope::current(&first), nullptr);
    {
        Panel::ReplayScope outer(&first, first);
        ASSERT_EQ(Panel::ReplayScope::current(&first), &first);
        EXPECT_EQ(Panel::ReplayScope::current(&other), nullptr);
        auto* a = first.prepare(0, 300, 1);
        auto* b = first.prepare(1, 300, 1);
        ASSERT_TRUE(a && b && a != b && a->provisional && b->provisional);
        a->skipped = 4;
        b->skipped = 2;
        EXPECT_EQ(first.skipped(), 6u);
        {
            Panel::ReplayScope nested(&other, other);
            EXPECT_EQ(Panel::ReplayScope::current(&other), &other);
            EXPECT_EQ(Panel::ReplayScope::current(&first), nullptr);
        }
        EXPECT_EQ(Panel::ReplayScope::current(&first), &first);
    }
    EXPECT_EQ(Panel::ReplayScope::current(&first), nullptr);
}
} // namespace

TEST(EqmomReplayGuard, SteadyContractionSkipsConsecutiveEstimatorsAndAcceptsWithoutDelay)
{
    using SimpleFluid::detail::ale_species::ReplayGuard;
    ReplayGuard guard, control;
    guard.enabled = true;
    guard.changed();
    control.changed();
    constexpr std::array residuals{1., 7.9e-4, 1.4e-5, 7.5e-8, 1.2e-9, 8e-12};
    for (int c = 4; c <= 8; ++c)
    {
        SCOPED_TRACE(c);
        guard.begin(c, 10, residuals[c - 4]);
        control.begin(c, 10, residuals[c - 4]);
        EXPECT_EQ(guard.provisional, c == 5 || c == 6);
        EXPECT_FALSE(control.provisional);
        const bool converged = residuals[c - 3] <= 1e-10;
        const bool accepted = guard.accept(converged);
        EXPECT_EQ(accepted, control.accept(converged));
        EXPECT_EQ(accepted, c == 8);
    }
}

TEST(EqmomReplayGuard, ProvisionalConvergenceNeedsANewReferenceAndCandidate)
{
    SimpleFluid::detail::ale_species::ReplayGuard guard;
    guard.enabled = true;
    guard.begin(1, 20, 1.);
    EXPECT_FALSE(guard.provisional);
    guard.changed();
    guard.begin(2, 20, 1.);
    EXPECT_FALSE(guard.provisional);
    EXPECT_FALSE(guard.accept(false));
    guard.begin(3, 20, 1e-5);
    ASSERT_TRUE(guard.provisional);
    EXPECT_FALSE(guard.accept(true));
    EXPECT_TRUE(guard.provisional_converged);
    EXPECT_FALSE(guard.prev_certified);
    guard.begin(4, 20, 1.);
    EXPECT_FALSE(guard.provisional);
    EXPECT_FALSE(guard.accept(true));
    guard.begin(5, 20, 0.);
    EXPECT_FALSE(guard.provisional);
    EXPECT_TRUE(guard.accept(true));
}

TEST(EqmomReplayGuard, SplitSuppliesReferenceButRetryDiscardsIt)
{
    SimpleFluid::detail::ale_species::ReplayGuard guard;
    guard.enabled = true;
    guard.changed();
    guard.begin(2, 20, 1.);
    EXPECT_FALSE(guard.provisional);
    EXPECT_TRUE(guard.accept(true));
    guard.retry();
    EXPECT_FALSE(guard.accept(false));
    guard.begin(3, 20, 1e-6);
    EXPECT_FALSE(guard.provisional);
    EXPECT_FALSE(guard.accept(false));
    guard.begin(4, 20, 1.);
    ASSERT_TRUE(guard.provisional);
    guard.skipped = 2;
    guard.retry();
    EXPECT_EQ(guard.skipped, 0u);
    EXPECT_FALSE(guard.grid_settled);
    EXPECT_FALSE(guard.provisional);
    EXPECT_FALSE(guard.accept(true));
}
