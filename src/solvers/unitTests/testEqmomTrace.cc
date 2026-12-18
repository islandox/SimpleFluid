/** @file testEqmomTrace.cc
 * @brief Opt-in leader attribution and owner-side aggregation of per-job panel diagnostics.
 */
#include "equations/details/EqmomPanelTrace.hh"
#include "solvers/details/ALEGasLeaderTrace.hh"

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
    jobs[0].cache_hits = 3;
    jobs[1].cache_hits = 4;
    jobs[0].peak_nodes = 8;
    jobs[1].peak_nodes = 6;
    jobs[0].orders[4] = 1;
    jobs[1].orders[4] = 2;
    jobs[0].routed_legacy[9] = 2;
    jobs[1].routed_legacy[9] = 3;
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
    EXPECT_NE(message.find("EQMOM_PANEL rank=1 time=0.25 dt=0.125 detached=1"), std::string::npos);
    for (const auto field : {"cache_hits=7 ", "peak_nodes=8 ", "retention_nodes=16 ", "routed_nodes=8 ",
             "orders_4_5_6_8_16=3,0,0,0,0 ", "routed_legacy=0,0,0,0,0,0,0,0,0,5 "})
        EXPECT_NE(message.find(field), std::string::npos) << field;
    EXPECT_EQ(std::count(message.begin(), message.end(), '\n'), 1);
}
} // namespace
