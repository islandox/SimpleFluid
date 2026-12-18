#include "MoM/details/EqmomNodePreview.hh"
#include "solvers/unitTests/EqmomNodeTestSupport.hh"

#include <Teuchos_DefaultMpiComm.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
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

#if defined(__linux__) && (defined(__x86_64__) || defined(__i386__))
using Clock = std::chrono::steady_clock;
constexpr int max_ranks = 4;
constexpr std::size_t busy_cells = 96;

bool has_cpu_budget(int count)
{
    std::ifstream groups("/proc/self/cgroup");
    std::string membership;
    while (std::getline(groups, membership) && !membership.starts_with("0::/"))
    {
    }
    if (!membership.starts_with("0::/") || membership.find("..") != std::string::npos)
        return false;
    const std::filesystem::path root = "/sys/fs/cgroup";
    auto path = root;
    if (membership.size() > 4)
        path /= membership.substr(4);
    for (;; path = path.parent_path())
    {
        std::ifstream cpu_max(path / "cpu.max");
        std::string quota;
        std::uint64_t period = 0;
        if (!(cpu_max >> quota >> period) || !period ||
            (quota != "max" && std::strtoull(quota.c_str(), nullptr, 10) / period < static_cast<unsigned>(count)))
            return false;
        if (path == root)
            return true;
    }
}

void record_peak(int& peak, int active)
{
    std::atomic_ref value(peak);
    auto previous = value.load();
    while (previous < active && !value.compare_exchange_weak(previous, active))
    {
    }
}

struct CallbackOccupancy
{
    static_assert(std::atomic_ref<int>::is_always_lock_free);
    int active = 0, peak = 0, invalid = 0;
    std::array<int, max_ranks> core_active{}, owner_active{}, owner_peak{};

    int enter(const std::array<int, CPU_SETSIZE>& core_slot)
    {
        cpu_set_t affinity{};
        const int cpu = sched_getcpu();
        const int slot = cpu >= 0 && cpu < CPU_SETSIZE ? core_slot[cpu] : -1;
        if (slot < 0 || sched_getaffinity(0, sizeof(affinity), &affinity) != 0 || CPU_COUNT(&affinity) != 1 ||
            !CPU_ISSET(cpu, &affinity))
            ++std::atomic_ref(invalid);
        if (slot >= 0 && ++std::atomic_ref(core_active[slot]) != 1)
            ++std::atomic_ref(invalid);
        record_peak(peak, ++std::atomic_ref(active));
        record_peak(owner_peak[rank], ++std::atomic_ref(owner_active[rank]));
        return slot;
    }

    void leave(int slot)
    {
        --std::atomic_ref(owner_active[rank]);
        --std::atomic_ref(active);
        if (slot >= 0)
            --std::atomic_ref(core_active[slot]);
    }
};

struct OccupancyWindow
{
    MPI_Comm node = MPI_COMM_NULL;
    MPI_Win window = MPI_WIN_NULL;
    CallbackOccupancy* occupancy = nullptr;
    bool locked = false;

    bool open()
    {
        MPI_Comm_set_errhandler(node, MPI_ERRORS_RETURN);
        void* base = nullptr;
        const MPI_Aint capacity = sizeof(CallbackOccupancy);
        if (MPI_Win_allocate_shared(rank == 0 ? capacity : 0, 1, MPI_INFO_NULL, node, &base, &window) != MPI_SUCCESS)
            return false;
        MPI_Win_set_errhandler(window, MPI_ERRORS_RETURN);
        MPI_Aint bytes = 0;
        int disp = 0, present = 0;
        int* model = nullptr;
        if (MPI_Win_shared_query(window, 0, &bytes, &disp, &base) != MPI_SUCCESS || bytes != capacity || !base ||
            MPI_Win_get_attr(window, MPI_WIN_MODEL, &model, &present) != MPI_SUCCESS || !present ||
            *model != MPI_WIN_UNIFIED)
            return false;
        locked = MPI_Win_lock_all(0, window) == MPI_SUCCESS;
        occupancy = static_cast<CallbackOccupancy*>(base);
        return locked;
    }

    void reset() const
    {
        MPI_Barrier(node);
        if (rank == 0)
            std::construct_at(occupancy);
        EXPECT_EQ(MPI_Win_sync(window), MPI_SUCCESS);
        MPI_Barrier(node);
        EXPECT_EQ(MPI_Win_sync(window), MPI_SUCCESS);
    }

    void close()
    {
        if (locked)
            MPI_Win_unlock_all(window);
        if (window != MPI_WIN_NULL)
            MPI_Win_free(&window);
        if (node != MPI_COMM_NULL)
            MPI_Comm_free(&node);
    }
};

bool all_ranks(bool local)
{
    const int value = local;
    int global = 0;
    MPI_Allreduce(&value, &global, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    return global != 0;
}
#endif

TEST(EqmomNodePreviewTest, AllActiveOwnersReuseCoresAndDrainFailures)
{
    const bool required = std::getenv("SIMPLEFLUID_EQMOM_TEST_REQUIRE_HELPERS") != nullptr;
#if defined(__linux__) && (defined(__x86_64__) || defined(__i386__))
    ASSERT_TRUE(ranks == 2 || ranks == max_ranks);
    ASSERT_GE(provided, MPI_THREAD_FUNNELED);
    RecordProperty("actual_mpi_ranks", ranks);
    std::fenv_t original_fp{};
    ASSERT_TRUE(all_ranks(std::fegetenv(&original_fp) == 0));
    OccupancyWindow probe;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &probe.node);
    int local_ranks = 0;
    MPI_Comm_size(probe.node, &local_ranks);
    cpu_set_t original{};
    const bool has_node_budget = all_ranks(
        local_ranks == ranks && has_cpu_budget(ranks) && sched_getaffinity(0, sizeof(original), &original) == 0);
    std::array<int, CPU_SETSIZE> allowed{};
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
        allowed[cpu] = CPU_ISSET(cpu, &original);
    MPI_Allreduce(MPI_IN_PLACE, allowed.data(), CPU_SETSIZE, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    // Pick one OS CPU per physical core, using only CPUs in the launcher masks.
    std::array<int, CPU_SETSIZE> core_slot;
    core_slot.fill(-1);
    std::vector<int> siblings;
    std::string cpus;
    for (int cpu = 0; cpu < CPU_SETSIZE && static_cast<int>(siblings.size()) < ranks; ++cpu)
    {
        if (!allowed[cpu])
            continue;
        std::ifstream topology("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
        int first_sibling = -1;
        if (!(topology >> first_sibling) || std::ranges::find(siblings, first_sibling) != siblings.end())
            continue;
        core_slot[cpu] = static_cast<int>(siblings.size());
        siblings.push_back(first_sibling);
        if (!cpus.empty())
            cpus += ',';
        cpus += std::to_string(cpu);
    }
    const char* unavailable = nullptr;
    if (!has_node_budget)
        unavailable = "The launch did not provide one Linux cgroup v2 node with a CPU budget for all ranks.";
    else if (!all_ranks(siblings.size() == static_cast<std::size_t>(ranks)))
        unavailable = "The launch masks do not include a distinct physical core for every rank.";
    else if (!all_ranks(probe.open()))
        unavailable = "The MPI window does not support unified shared memory.";
    if (unavailable)
    {
        probe.close();
        if (!required)
            GTEST_SKIP() << unavailable;
        FAIL() << unavailable;
    }
    auto& occupancy = *probe.occupancy;

    using SimpleFluid::Reacting::eqmom_node_test::ScopedSetting;
    const auto comm = parent();
    constexpr int model = 0;
    const auto job_bits = [](std::size_t ordinal)
    { return std::bit_cast<std::uint64_t>(std::fma(static_cast<double>(ordinal + 1), .01, -.25 * (rank + 1))); };
    constexpr std::array rounding_modes{FE_DOWNWARD, FE_UPWARD};
    std::array<std::array<std::uint64_t, busy_cells>, rounding_modes.size()> reference{};
    {
        const ScopedSetting off("SIMPLEFLUID_EQMOM_NODE_MODE", "off");
        EqmomNodePreview preview(comm, &model);
        EXPECT_EQ(EqmomNodePreview::current(&model), nullptr);
        EXPECT_FALSE(preview.permits(true));
        for (std::size_t rounding = 0; rounding < rounding_modes.size(); ++rounding)
        {
            EXPECT_EQ(std::fesetround(rounding_modes[rounding]), 0);
            for (std::size_t ordinal = 0; ordinal < busy_cells; ++ordinal)
                reference[rounding][ordinal] = job_bits(ordinal);
        }
        preview.close_collectively();
    }

    const ScopedSetting mode("SIMPLEFLUID_EQMOM_NODE_MODE", "threads");
    const ScopedSetting cap("SIMPLEFLUID_EQMOM_NODE_CORE_CAP", std::to_string(ranks).c_str());
    const ScopedSetting grant("SIMPLEFLUID_EQMOM_NODE_CPUS", cpus.c_str());
    const ScopedSetting trace("SIMPLEFLUID_EQMOM_NODE_TRACE", "1");
    constexpr auto disable_futex = "SIMPLEFLUID_EQMOM_NODE_DISABLE_FUTEX";
    const ScopedSetting futex(disable_futex, "1");
    const auto owner = std::this_thread::get_id();
    for (const bool portable : {false, true})
    {
        SCOPED_TRACE(portable);
        EXPECT_EQ(portable ? setenv(disable_futex, "1", 1) : unsetenv(disable_futex), 0);
        EqmomNodePreview preview(comm, &model);
        for (int iteration = 0; iteration < (portable ? 2 : 11); ++iteration)
        {
            SCOPED_TRACE(iteration);
            const bool skew = iteration % 2;
            const int heavy = (2 + iteration / 2) % ranks;
            const bool busy = skew && rank == heavy;
            const bool reject = !portable && iteration == 9;
            const std::size_t rounding = (iteration + iteration / 2) % rounding_modes.size();
            EXPECT_EQ(std::fesetround(rounding_modes[rounding]), 0);
            // Start with no helpers, then grow and reuse each rank's pool.
            const auto cells_this_wave = busy ? busy_cells : (skew || iteration == 0 ? 1u : 8u);
            const std::vector<std::uint64_t> weights(cells_this_wave, busy ? 13 : 1);
            std::vector<std::atomic<int>> visits(weights.size());
            std::vector<std::uint64_t> bits(weights.size());
            std::atomic<bool> injected = false;
            std::atomic<int> incorrect_rounding = 0;
            std::exception_ptr failure;
            probe.reset();
            const auto deadline = Clock::now() + 500ms;
            const auto wait_for_peak = [&](int& peak)
            {
                while (std::atomic_ref(peak).load() < ranks && Clock::now() < deadline)
                    std::this_thread::sleep_for(250us);
            };

            testing::internal::CaptureStderr();
            preview.run(weights,
                [&](std::size_t ordinal) noexcept
                {
                    const int slot = occupancy.enter(core_slot);
                    const bool helper = std::this_thread::get_id() != owner;
                    // Keep one callback from each initial lane live together. On the busy rank,
                    // hold reclaimed helpers briefly while the owner continues advancing jobs.
                    if (ordinal == 0)
                        wait_for_peak(occupancy.peak);
                    if (busy && helper && !portable)
                        wait_for_peak(occupancy.owner_peak[rank]);
                    const auto end = Clock::now() + (busy ? 4ms : 1ms);
                    while (Clock::now() < end)
                    {
                    }
                    if (std::fegetround() != rounding_modes[rounding])
                        ++incorrect_rounding;
                    if (++visits[ordinal] == 1)
                        bits[ordinal] = job_bits(ordinal);
                    if (reject && busy && helper && std::atomic_ref(occupancy.owner_peak[rank]).load() == ranks &&
                        !injected.exchange(true))
                    {
                        try
                        {
                            throw std::domain_error("reclaimed helper source failure");
                        }
                        catch (...)
                        {
                            failure = std::current_exception();
                        }
                    }
                    occupancy.leave(slot);
                });
            cpu_set_t restored{};
            EXPECT_EQ(sched_getaffinity(0, sizeof(restored), &restored), 0);
            EXPECT_TRUE(CPU_EQUAL(&original, &restored));
            try
            {
                preview.finish(failure);
                EXPECT_FALSE(reject);
            }
            catch (const std::domain_error& error)
            {
                EXPECT_TRUE(reject && busy);
                EXPECT_STREQ(error.what(), "reclaimed helper source failure");
            }
            catch (const std::runtime_error& error)
            {
                EXPECT_TRUE(reject && !busy);
                EXPECT_STREQ(error.what(), "Reacting joint species and population preview failed on another rank.");
            }
            catch (...)
            {
                ADD_FAILURE() << "Unexpected preview failure type.";
            }
            const auto log = testing::internal::GetCapturedStderr();
            std::fputs(log.c_str(), stderr);

            EXPECT_EQ(injected.load(), reject && busy);
            EXPECT_EQ(incorrect_rounding.load(), 0);
            EXPECT_EQ(std::fegetround(), rounding_modes[rounding]);
            EXPECT_EQ(std::atomic_ref(occupancy.active).load(), 0);
            EXPECT_EQ(std::atomic_ref(occupancy.invalid).load(), 0);
            EXPECT_EQ(std::atomic_ref(occupancy.peak).load(), ranks);
            const auto expected_peak = busy && !portable ? ranks : 1;
            if (skew || portable)
                EXPECT_EQ(std::atomic_ref(occupancy.owner_peak[rank]).load(), expected_peak);
            for (std::size_t ordinal = 0; ordinal < weights.size(); ++ordinal)
            {
                EXPECT_EQ(visits[ordinal].load(), 1);
                EXPECT_EQ(bits[ordinal], reference[rounding][ordinal]);
            }

            int trace_rank = -1, used_futex = -1, idle = -1;
            double wall = 0., cpu = 0.;
            std::size_t cells = 0, lanes = 0, peak = 0;
            auto pos = log.find("EQMOM_NODE_WORK");
            EXPECT_EQ(pos == std::string::npos
                          ? 0
                          : std::sscanf(log.c_str() + pos, "EQMOM_NODE_WORK rank=%d cells=%zu lanes=%zu", &trace_rank,
                                &cells, &lanes),
                3);
            EXPECT_EQ(trace_rank, rank);
            EXPECT_EQ(cells, weights.size());
            EXPECT_EQ(lanes, 1u);
            pos = log.find("EQMOM_NODE_FENCE");
            EXPECT_EQ(pos == std::string::npos
                          ? 0
                          : std::sscanf(log.c_str() + pos,
                                "EQMOM_NODE_FENCE rank=%d futex=%d idle=%d wall=%lf cpu=%lf peak_lanes=%zu",
                                &trace_rank, &used_futex, &idle, &wall, &cpu, &peak),
                6);
            EXPECT_EQ(trace_rank, rank);
            EXPECT_EQ(used_futex, portable ? 0 : 1);
            EXPECT_EQ(idle, 0);
            if (skew || portable)
                EXPECT_EQ(peak, static_cast<std::size_t>(expected_peak));
            if (skew && !busy && !portable)
            {
                EXPECT_GT(wall, .02);
                EXPECT_LT(cpu, .001 + .01 * wall);
            }
        }
        preview.close_collectively();
    }
    probe.close();
    EXPECT_EQ(std::fesetenv(&original_fp), 0);
#else
    if (!required)
        GTEST_SKIP() << "The reclaim fixture requires Linux x86 affinity and floating-point controls.";
    FAIL() << "The requested reclaim fixture requires Linux x86.";
#endif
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
