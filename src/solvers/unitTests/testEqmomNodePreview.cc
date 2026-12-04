#include "equations/details/EqmomNodePreview.hh"

#include <Teuchos_DefaultMpiComm.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cfenv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

namespace
{
using SimpleFluid::Reacting::eqmom_source_detail::EqmomNodePreview;
using namespace std::chrono_literals;

int rank = 0, ranks = 0, provided = 0;
auto parent()
{
    return Teuchos::rcp(new Teuchos::MpiComm<int>(Teuchos::opaqueWrapper(MPI_COMM_WORLD)));
}

TEST(EqmomNodePreviewTest, StaticPlansRestoreAffinityAndVisitEachOwnerExactlyOnce)
{
    const auto comm = parent();
    constexpr int model = 0;
    setenv("SIMPLEFLUID_EQMOM_NODE_MODE", "threads", 1);
    setenv("SIMPLEFLUID_EQMOM_NODE_CORE_CAP", std::to_string(ranks).c_str(), 1);
    unsetenv("SIMPLEFLUID_EQMOM_NODE_CPUS");
    int in_main = 0;
    MPI_Is_thread_main(&in_main);
    ASSERT_NE(in_main, 0);
    ASSERT_GE(provided, MPI_THREAD_FUNNELED);
#ifdef __linux__
    cpu_set_t original{};
    ASSERT_EQ(sched_getaffinity(0, sizeof(original), &original), 0);
#endif
    const auto owner = std::this_thread::get_id();
    std::vector<std::uint64_t> weights(48, 1 + rank);
    const int original_round = std::fegetround();
    ASSERT_EQ(std::fesetround(FE_DOWNWARD), 0);
    for (int active = 0; active <= ranks; ++active)
    {
        const bool works = (rank + active) % ranks < active;
        const auto jobs = works ? std::span<const std::uint64_t>(weights) : std::span<const std::uint64_t>{};
        std::vector<int> visited(jobs.size(), 0);
        std::atomic<int> helpers = 0, incorrect_rounding = 0;
        EqmomNodePreview preview(comm, &model);
        EXPECT_EQ(EqmomNodePreview::current(&model), &preview);
        EXPECT_TRUE(preview.permits(true));
        preview.run(jobs, [&](std::size_t ordinal) noexcept
        {
            if (std::this_thread::get_id() != owner)
                ++helpers;
            if (std::fegetround() != FE_DOWNWARD)
                ++incorrect_rounding;
            ++visited[ordinal];
            std::this_thread::sleep_for(200us);
        });
        preview.finish({});
        preview.close_collectively();
        EXPECT_TRUE(std::ranges::all_of(visited, [](int visits) { return visits == 1; }));
        EXPECT_EQ(incorrect_rounding.load(), 0);
#ifdef __linux__
        cpu_set_t restored{};
        EXPECT_EQ(sched_getaffinity(0, sizeof(restored), &restored), 0);
        EXPECT_TRUE(CPU_EQUAL(&original, &restored));
        if (works && active == 1 && std::getenv("SIMPLEFLUID_EQMOM_TEST_REQUIRE_HELPERS"))
            EXPECT_GT(helpers.load(), 0);
#endif
    }
    EXPECT_EQ(EqmomNodePreview::current(&model), nullptr);
    EXPECT_EQ(std::fesetround(original_round), 0);
}

TEST(EqmomNodePreviewTest, DrainsErrorsOnSplitCommunicatorAndRemainsReusable)
{
    MPI_Comm split = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, rank % 2, rank, &split);
    {
        const auto comm = Teuchos::rcp(new Teuchos::MpiComm<int>(Teuchos::opaqueWrapper(split)));
        constexpr int model = 0;
        setenv("SIMPLEFLUID_EQMOM_NODE_MODE", "sleep", 1);
        for (const bool portable : {false, true})
        {
            if (portable) setenv("SIMPLEFLUID_EQMOM_NODE_DISABLE_FUTEX", "1", 1);
            else unsetenv("SIMPLEFLUID_EQMOM_NODE_DISABLE_FUTEX");
            EqmomNodePreview preview(comm, &model);
            EXPECT_TRUE(preview.permits(true));
            EXPECT_FALSE(preview.permits(comm->getRank() != 0));
            for (const bool reject : {true, false})
            {
                std::vector<std::uint64_t> jobs(comm->getRank() == 0 ? 1 : 0, 1);
                std::exception_ptr failure;
                preview.run(jobs, [&](std::size_t) noexcept
                {
                    std::this_thread::sleep_for(120ms);
                    if (reject)
                        failure = std::make_exception_ptr(std::domain_error("owner source failure"));
                });
                try
                {
                    preview.finish(failure);
                    EXPECT_FALSE(reject);
                }
                catch (const std::domain_error& error)
                {
                    EXPECT_TRUE(reject);
                    EXPECT_EQ(comm->getRank(), 0);
                    EXPECT_STREQ(error.what(), "owner source failure");
                }
                catch (const std::runtime_error& error)
                {
                    EXPECT_TRUE(reject);
                    EXPECT_NE(comm->getRank(), 0);
                    EXPECT_STREQ(error.what(), "Reacting joint species and population preview failed on another rank.");
                }
            }
            preview.close_collectively();
        }
    }
    MPI_Comm_free(&split);
}

TEST(EqmomNodePreviewTest, UnavailableGrantFallsBackBeforeDispatch)
{
    const auto comm = parent();
    constexpr int model = 0;
    setenv("SIMPLEFLUID_EQMOM_NODE_MODE", "threads", 1);
    setenv("SIMPLEFLUID_EQMOM_NODE_CPUS", "1048575", 1);
    const auto owner = std::this_thread::get_id();
    EqmomNodePreview preview(comm, &model);
    std::vector<std::uint64_t> weights(8, 1);
    int count = 0;
    preview.run(weights, [&](std::size_t) noexcept
    {
        EXPECT_EQ(std::this_thread::get_id(), owner);
        ++count;
    });
    preview.finish({});
    preview.close_collectively();
    EXPECT_EQ(count, 8);
    unsetenv("SIMPLEFLUID_EQMOM_NODE_CPUS");
}

TEST(EqmomNodePreviewTest, IdleFenceLatency)
{
    ASSERT_EQ(ranks, 4);
    const auto comm = parent();
    constexpr int model = 0;
    setenv("SIMPLEFLUID_EQMOM_NODE_MODE", "sleep", 1);
    using Clock = std::chrono::steady_clock;
    for (const bool portable : {false, true})
    {
        if (portable) setenv("SIMPLEFLUID_EQMOM_NODE_DISABLE_FUTEX", "1", 1);
        else unsetenv("SIMPLEFLUID_EQMOM_NODE_DISABLE_FUTEX");
        EqmomNodePreview preview(comm, &model);
        std::vector<double> release;
        for (int iteration = 0; iteration < 6; ++iteration)
        {
            const int active = iteration % ranks;
            const std::vector<std::uint64_t> work(rank == active ? 1 : 0, 1);
            std::exception_ptr failure;
            preview.run(work, [&](std::size_t) noexcept
            {
                const auto end = Clock::now() + 120ms;
                volatile double checksum = .5;
                do
                    for (unsigned i = 0; i < 4096; ++i)
                        checksum = std::fma(checksum, .999, .000125);
                while (Clock::now() < end);
                if (iteration % 2)
                    failure = std::make_exception_ptr(std::runtime_error("idle fence negative control"));
            });
            const double entry = std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
            if (iteration % 2)
                EXPECT_THROW(preview.finish(failure), std::runtime_error);
            else
                EXPECT_NO_THROW(preview.finish(failure));
            const std::array local{entry, std::chrono::duration<double>(Clock::now().time_since_epoch()).count()};
            std::array<double, 2> latest{};
            MPI_Allreduce(local.data(), latest.data(), 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            release.push_back(latest[1] - latest[0]);
        }
        preview.close_collectively();
        std::ranges::sort(release);
        if (rank == 0)
            std::printf("EQMOM_IDLE_LATENCY portable=%d samples=%zu median_s=%.9g max_s=%.9g\n",
                portable, release.size(), release[release.size() / 2], release.back());
    }
}

TEST(EqmomNodePreviewTest, SingleThreadLevelSelectsWholeParentFallback)
{
    ASSERT_LT(provided, MPI_THREAD_FUNNELED);
    setenv("SIMPLEFLUID_EQMOM_NODE_MODE", "threads", 1);
    constexpr int model = 0;
    EqmomNodePreview preview(parent(), &model);
    EXPECT_EQ(EqmomNodePreview::current(&model), nullptr);
    EXPECT_FALSE(preview.permits(true));
    preview.close_collectively();
}
} // namespace

int main(int argc, char** argv)
{
    const bool single = argc > 1 && std::strcmp(argv[1], "--single") == 0;
    const bool idle = argc > 1 && std::strcmp(argv[1], "--idle") == 0;
    const int requested = single ? MPI_THREAD_SINGLE : MPI_THREAD_FUNNELED;
    if (MPI_Init_thread(&argc, &argv, requested, &provided) != MPI_SUCCESS)
        return 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    testing::InitGoogleTest(&argc, argv);
    testing::GTEST_FLAG(filter) = single ? "*SingleThreadLevel*" :
        idle ? "*IdleFenceLatency*" : "-*SingleThreadLevel*:*IdleFenceLatency*";
    const int local = RUN_ALL_TESTS();
    int result = 0;
    MPI_Allreduce(&local, &result, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Finalize();
    return result;
}
