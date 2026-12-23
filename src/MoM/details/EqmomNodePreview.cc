#include "MoM/details/EqmomNodePreview.hh"

#include <Teuchos_DefaultMpiComm.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#ifdef __linux__
#include <cerrno>
#include <cfenv>
#include <fcntl.h>
#include <linux/futex.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#endif
#endif

namespace SimpleFluid::Reacting::eqmom_source_detail
{
namespace
{
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
thread_local EqmomNodePreview* current_preview = nullptr;
constexpr auto peer_failure = "Reacting joint species and population preview failed on another rank.";

#ifdef HAVE_TEUCHOS_MPI
// Preserve the ordering used by the MPI maximum vote, including invalid input.
enum class NodeMode : int
{
    Off = 0,
    Sleep = 1,
    Threads = 2,
    Invalid = 3
};

void checked(int result, MPI_Comm comm) noexcept
{
    if (result != MPI_SUCCESS)
    {
        MPI_Abort(comm, result);
        std::terminate();
    }
}

int max_vote(MPI_Comm comm, int local)
{
    int global = 0;
    checked(MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MAX, comm), comm);
    return global;
}

NodeMode requested_mode()
{
    // SIMPLEFLUID_EQMOM_NODE_MODE=off|sleep|threads (default off).
    const char* value = std::getenv("SIMPLEFLUID_EQMOM_NODE_MODE");
    const std::string_view mode = value ? value : "off";
    if (mode == "off")
        return NodeMode::Off;
    if (mode == "sleep")
        return NodeMode::Sleep;
    if (mode == "threads")
        return NodeMode::Threads;
    return NodeMode::Invalid;
}

#ifdef __linux__
double thread_cpu()
{
    timespec value{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value);
    return static_cast<double>(value.tv_sec) + static_cast<double>(value.tv_nsec) * 1e-9;
}

int nonnegative_int(std::string_view value)
{
    int parsed = 0;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (error != std::errc{} || end != value.data() + value.size() || parsed < 0)
        throw std::invalid_argument("Invalid EQMOM CPU grant or Linux CPU list.");
    return parsed;
}

std::vector<int> cpu_list(std::string_view spec)
{
    std::vector<int> result;
    while (!spec.empty())
    {
        const auto comma = spec.find(',');
        const auto piece = spec.substr(0, comma);
        const auto dash = piece.find('-');
        const auto first = nonnegative_int(piece.substr(0, dash));
        const auto last = dash == piece.npos ? first : nonnegative_int(piece.substr(dash + 1));
        if (first > last || last > 1048575)
            throw std::invalid_argument("Unrepresentable EQMOM CPU range.");
        for (int cpu = first; cpu <= last; ++cpu)
            result.push_back(cpu);
        if (comma == spec.npos)
            break;
        spec.remove_prefix(comma + 1);
    }
    std::ranges::sort(result);
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

std::string read_line(const std::filesystem::path& path)
{
    std::ifstream file(path);
    std::string data;
    if (!std::getline(file, data))
        throw std::runtime_error("Cannot inspect EQMOM CPU allocation.");
    return data;
}

struct Mask
{
    std::vector<unsigned long> bits;

    std::size_t bytes() const noexcept { return bits.size() * sizeof(unsigned long); }
    cpu_set_t* ptr() noexcept { return reinterpret_cast<cpu_set_t*>(bits.data()); }
    const cpu_set_t* ptr() const noexcept { return reinterpret_cast<const cpu_set_t*>(bits.data()); }

    static Mask current()
    {
        Mask mask;
        for (unsigned words = 16; words <= 16384; words *= 2)
        {
            mask.bits.assign(words, 0);
            if (sched_getaffinity(0, mask.bytes(), mask.ptr()) == 0)
                return mask;
            if (errno != EINVAL)
                break;
        }
        throw std::runtime_error("Cannot read EQMOM thread affinity.");
    }
};

// Reuse scratch on pinned paths so restoring the original mask never allocates.
bool bind(const Mask& mask, Mask& scratch) noexcept
{
    return sched_setaffinity(0, mask.bytes(), mask.ptr()) == 0 &&
           sched_getaffinity(0, scratch.bytes(), scratch.ptr()) == 0 && scratch.bits == mask.bits;
}

struct CpuGrant
{
    Mask original;
    std::vector<int> initial, allowed, explicit_grant;
    std::string group;
    int cap = INT_MAX;

    static CpuGrant discover()
    {
        CpuGrant grant;
        grant.original = Mask::current();
        for (std::size_t cpu = 0; cpu < grant.original.bytes() * CHAR_BIT; ++cpu)
            if (CPU_ISSET_S(cpu, grant.original.bytes(), grant.original.ptr()))
                grant.initial.push_back(static_cast<int>(cpu));
        // An unknown cgroup hierarchy selects sleep-only. On cgroup v2, use
        // the actual namespace path and check every inherited quota.
        std::string relative;
        std::ifstream cgroups("/proc/self/cgroup");
        for (std::string line; std::getline(cgroups, line);)
            if (line.starts_with("0::"))
                relative = line.substr(3);
        if (relative.empty() || relative.front() != '/' || relative.find("..") != relative.npos)
            throw std::runtime_error("Unknown EQMOM cgroup membership.");
        std::filesystem::path mount;
        std::ifstream mounts("/proc/self/mountinfo");
        for (std::string line; std::getline(mounts, line);)
        {
            if (line.find(" - cgroup2 ") == line.npos)
                continue;
            std::istringstream fields(line);
            std::string ignored, root, point;
            if (fields >> ignored >> ignored >> ignored >> root >> point && root == "/" && point.find('\\') == point.npos)
            {
                mount = point;
                break;
            }
        }
        if (mount.empty())
            throw std::runtime_error("Unknown EQMOM cgroup mount.");
        auto path = mount / std::filesystem::path(relative).relative_path();
        grant.group = path.string();
        for (auto ancestor = path;; ancestor = ancestor.parent_path())
        {
            if (std::filesystem::exists(ancestor / "cpuset.cpus.effective"))
            {
                grant.allowed = cpu_list(read_line(ancestor / "cpuset.cpus.effective"));
                break;
            }
            if (ancestor == mount)
                throw std::runtime_error("Cannot determine the inherited EQMOM cpuset.");
        }
        for (;;)
        {
            std::istringstream values(read_line(path / "cpu.max"));
            std::string quota;
            std::uint64_t period = 0;
            if (!(values >> quota >> period) || period == 0)
                throw std::runtime_error("Invalid EQMOM cgroup CPU quota.");
            if (quota != "max")
            {
                std::uint64_t amount = 0;
                auto [end, error] = std::from_chars(quota.data(), quota.data() + quota.size(), amount);
                if (error != std::errc{} || end != quota.data() + quota.size())
                    throw std::runtime_error("Invalid EQMOM cgroup CPU quota.");
                grant.cap = std::min(grant.cap, static_cast<int>(std::min<std::uint64_t>(INT_MAX, amount / period)));
            }
            if (path == mount)
                break;
            path = path.parent_path();
        }
        // These opt-in variables describe the authorized physical budget
        // and (optionally) the launcher-independent OS PU grant.
        if (const auto* cap = std::getenv("SIMPLEFLUID_EQMOM_NODE_CORE_CAP"))
            grant.cap = std::min(grant.cap, nonnegative_int(cap));
        if (const auto* cpus = std::getenv("SIMPLEFLUID_EQMOM_NODE_CPUS"))
            grant.explicit_grant = cpu_list(cpus);
        return grant;
    }
};

std::uint64_t signature(const CpuGrant& grant)
{
    std::uint64_t hash = 14695981039346656037ULL;
    const auto add = [&](std::uint64_t value) { hash = (hash ^ value) * 1099511628211ULL; };
    for (const unsigned char byte : grant.group) add(byte);
    add(grant.cap);
    for (const int cpu : grant.allowed) add(cpu);
    add(UINT64_MAX);
    for (const int cpu : grant.explicit_grant) add(cpu);
    add(grant.original.bytes());
    return hash;
}

int core_identity(int cpu)
{
    const auto fields = cpu_list(read_line("/sys/devices/system/cpu/cpu" +
        std::to_string(cpu) + "/topology/thread_siblings_list"));
    if (fields.empty())
        throw std::runtime_error("Missing EQMOM physical core identity.");
    return fields.front();
}

struct FpControl
{
    std::fenv_t environment{};
    int rounding = FE_TONEAREST;
#if defined(__x86_64__) || defined(__i386__)
    unsigned mxcsr = 0;
#endif
    bool capture() noexcept
    {
        rounding = std::fegetround();
#if defined(__x86_64__) || defined(__i386__)
        mxcsr = _mm_getcsr();
        return rounding != -1 && std::fegetenv(&environment) == 0;
#else
        return false;
#endif
    }

    bool install() const noexcept
    {
        if (std::fesetenv(&environment) != 0)
            return false;
#if defined(__x86_64__) || defined(__i386__)
        _mm_setcsr(mxcsr);
        if (_mm_getcsr() != mxcsr)
            return false;
#endif
        return std::fegetround() == rounding;
    }
};

// POSIX shared memory is zero-filled on creation. Only lock-free operations
// may touch these words across processes. Neither futex sequence is reset.
struct NodeShared
{
    std::uint32_t wake, core_wake;
    std::array<std::uint64_t, 16> free_cores;

    void notify() noexcept
    {
        __atomic_add_fetch(&core_wake, 1u, __ATOMIC_ACQ_REL);
        syscall(SYS_futex, &core_wake, FUTEX_WAKE, INT_MAX, nullptr, nullptr, 0);
    }

    void release(std::size_t core) noexcept
    {
        __atomic_fetch_or(&free_cores[core / 64], std::uint64_t{1} << (core % 64), __ATOMIC_RELEASE);
        notify();
    }

    std::optional<std::size_t> claim(std::size_t cores) noexcept
    {
        for (std::size_t i = 0; i < (cores + 63) / 64; ++i)
        {
            auto& word = free_cores[i];
            auto available = __atomic_load_n(&word, __ATOMIC_ACQUIRE);
            while (available)
            {
                const auto remaining = available & (available - 1);
                if (__atomic_compare_exchange_n(
                        &word, &available, remaining, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
                    return i * 64 + std::countr_zero(available);
            }
        }
        return {};
    }
};

struct CoreRange
{
    std::size_t first = 0, count = 0;
};

// One synchronous dispatch. All masks and job storage outlive the last
// helper's restoration, including when the parent vetoes threaded execution.
struct Wave
{
    const Mask& original;
    const std::vector<Mask>& cores;
    CoreRange initial;
    NodeShared* shared;
    const FpControl& fp;
    std::size_t count;
    void* payload;
    void (*job)(void*, std::size_t) noexcept;
    std::atomic<std::size_t> next{0}, active{initial.count}, peak{initial.count};
    std::atomic<bool> local_done{false};

    std::size_t lanes() const noexcept { return shared ? std::min(cores.size(), count) : initial.count; }

    std::optional<std::size_t> await_core() noexcept
    {
        for (;;)
        {
            // Sample before scanning so a concurrent release either supplies a
            // bit or changes the expected value and prevents a lost wakeup.
            const auto seen = __atomic_load_n(&shared->core_wake, __ATOMIC_ACQUIRE);
            if (local_done.load(std::memory_order_acquire) || next.load(std::memory_order_relaxed) >= count)
                return {};
            if (const auto core = shared->claim(cores.size()))
                return core;
            if (local_done.load(std::memory_order_acquire) || next.load(std::memory_order_relaxed) >= count)
                return {};
            const timespec watchdog{0, 50000000};
            if (syscall(SYS_futex, &shared->core_wake, FUTEX_WAIT, seen, &watchdog, nullptr, 0) < 0 &&
                errno != EAGAIN && errno != EINTR && errno != ETIMEDOUT)
                return {};
        }
    }

    void compute() noexcept
    {
        for (;;)
        {
            const auto index = next.fetch_add(1, std::memory_order_relaxed);
            if (index >= count)
                return;
            if (shared && index + 1 == count)
            {
                local_done.store(true, std::memory_order_release);
                shared->notify();
            }
            job(payload, index);
        }
    }

    bool execute(std::size_t index, bool work, Mask& scratch) noexcept
    {
        auto core = initial.first + index;
        if (index >= initial.count)
        {
            if (!work)
                return true;
            const auto claimed = await_core();
            if (!claimed)
                return true;
            core = *claimed;
            if (!fp.install() || !bind(cores[core], scratch))
            {
                // A failed bind may already have changed the affinity.
                if (!bind(original, scratch))
                    return false;
                shared->release(core);
                return true;
            }
            const auto current = active.fetch_add(1, std::memory_order_relaxed) + 1;
            auto high = peak.load(std::memory_order_relaxed);
            while (high < current && !peak.compare_exchange_weak(high, current, std::memory_order_relaxed))
            {
            }
        }
        if (work)
            compute();
        const bool restored = bind(original, scratch);
        if (!restored || (work && !fp.install()))
            return false;
        if (shared && work)
        {
            active.fetch_sub(1, std::memory_order_relaxed);
            shared->release(core);
        }
        return true;
    }
};

class WorkerPool
{
public:
    void grow(const Wave& wave)
    {
        while (helpers_.size() + 1 < wave.lanes())
        {
            const auto index = helpers_.size() + 1;
            helpers_.emplace_back([this, index, mask = wave.original]() mutable { worker(index, mask); });
        }
    }

    // No more allocations once the helpers can see the wave.
    bool prepare(Wave& wave, Mask& scratch) noexcept
    {
        {
            std::lock_guard guard(lock_);
            wave_ = &wave;
            ready_ = finished_ = 0;
            bad_ = restore_failed_ = released_ = compute_ = false;
            ++generation_;
        }
        signal_.notify_all();
        const bool owner_ready = wave.fp.install() && bind(wave.cores[wave.initial.first], scratch);
        std::unique_lock guard(lock_);
        signal_.wait(guard, [&] { return ready_ + 1 == wave.lanes(); });
        return owner_ready && !bad_;
    }

    bool run(bool work, Mask& scratch)
    {
        {
            std::lock_guard guard(lock_);
            compute_ = work;
            released_ = true;
        }
        signal_.notify_all();
        // Return the owner's core as soon as it drains, before joining helpers.
        const bool restored = wave_->execute(0, work, scratch);
        std::unique_lock guard(lock_);
        signal_.wait(guard, [&] { return finished_ + 1 == wave_->lanes(); });
        wave_ = nullptr;
        return restored && !restore_failed_;
    }

    ~WorkerPool()
    {
        {
            std::lock_guard guard(lock_);
            stopping_ = true;
        }
        signal_.notify_all();
        helpers_.clear();
    }

private:
    std::mutex lock_;
    std::condition_variable signal_;
    std::vector<std::jthread> helpers_;
    Wave* wave_ = nullptr;
    std::size_t generation_ = 0, ready_ = 0, finished_ = 0;
    bool bad_ = false, restore_failed_ = false, released_ = false, compute_ = false, stopping_ = false;

    void worker(std::size_t index, Mask& scratch)
    {
        std::unique_lock guard(lock_);
        std::size_t seen = 0;
        for (;;)
        {
            signal_.wait(guard, [&] { return stopping_ || (generation_ != seen && wave_); });
            if (stopping_)
                return;
            seen = generation_;
            auto& wave = *wave_;
            if (index >= wave.lanes())
                continue;
            guard.unlock();
            const bool ready = index >= wave.initial.count ||
                               (wave.fp.install() && bind(wave.cores[wave.initial.first + index], scratch));
            guard.lock();
            bad_ |= !ready;
            ++ready_;
            signal_.notify_all();
            signal_.wait(guard, [&] { return released_; });
            const bool work = compute_;
            guard.unlock();
            const bool restored = wave.execute(index, work, scratch);
            guard.lock();
            restore_failed_ |= !restored;
            ++finished_;
            signal_.notify_all();
        }
    }
};
#endif
#endif
} // namespace

struct EqmomNodePreview::State
{
    Teuchos::RCP<const Teuchos::Comm<int>> owner;
    const void* model = nullptr;
#ifdef HAVE_TEUCHOS_MPI
    MPI_Comm parent = MPI_COMM_NULL, node = MPI_COMM_NULL;
    NodeMode mode = NodeMode::Off;
    int rank = 0, local_rank = 0, local_size = 0;
    bool hint = false, trace = false, idle = false;
    std::vector<std::array<std::uint64_t, 2>> work;
#ifdef __linux__
    std::optional<CpuGrant> grant;
    std::vector<Mask> cores;
    std::unique_ptr<WorkerPool> pool;
    NodeShared* shared = nullptr;
    std::size_t peak_lanes = 0;
    std::uint32_t target = 0;

    void open_wake()
    {
        if (local_size < 2 || !__atomic_always_lock_free(sizeof(std::uint32_t), nullptr) ||
            !__atomic_always_lock_free(sizeof(std::uint64_t), nullptr))
            return;
        // A common veto is handled by the caller before entering this method.
        std::array<char, 96> name{};
        int fd = -1;
        if (local_rank == 0)
        {
            std::snprintf(name.data(), name.size(), "/sf-eqmom-%ld-%lld", static_cast<long>(getpid()),
                static_cast<long long>(Clock::now().time_since_epoch().count()));
            fd = shm_open(name.data(), O_CREAT | O_EXCL | O_RDWR, 0600);
            // Touch the backing store before mapping. A sparse tmpfs file can
            // otherwise fault with SIGBUS when /dev/shm has no pages left.
            const NodeShared empty{};
            if (fd < 0 || ftruncate(fd, sizeof(NodeShared)) != 0 ||
                syscall(SYS_write, fd, &empty, sizeof(empty)) != sizeof(empty))
            {
                if (fd >= 0)
                {
                    close(fd);
                    shm_unlink(name.data());
                    fd = -1;
                }
                name.front() = '\0';
            }
        }
        checked(MPI_Bcast(name.data(), static_cast<int>(name.size()), MPI_CHAR, 0, node), parent);
        if (name.front() == '\0')
            return;
        if (local_rank != 0)
            fd = shm_open(name.data(), O_RDWR, 0);
        if (fd >= 0)
        {
            auto* address = mmap(nullptr, sizeof(NodeShared), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            close(fd);
            if (address != MAP_FAILED)
                shared = static_cast<NodeShared*>(address);
        }
        const int failed = max_vote(node, shared == nullptr);
        if (local_rank == 0)
            shm_unlink(name.data());
        if (failed && shared)
        {
            munmap(shared, sizeof(NodeShared));
            shared = nullptr;
        }
    }

    void discover_cores()
    {
        bool failed = false;
        std::vector<std::uint64_t> signatures;
        try
        {
            grant = CpuGrant::discover();
            signatures.resize(local_size);
        }
        catch (...) { failed = true; }
        if (max_vote(node, failed))
        {
            grant.reset();
            return;
        }
        const auto local = signature(*grant);
        checked(MPI_Allgather(&local, 1, MPI_UINT64_T, signatures.data(), 1, MPI_UINT64_T, node), parent);
        if (!std::ranges::all_of(signatures, [&](auto value) { return value == local; }))
        {
            grant.reset();
            return;
        }

        std::vector<unsigned long> all_masks;
        try { all_masks.resize(grant->original.bits.size() * local_size); }
        catch (...) { failed = true; }
        if (max_vote(node, failed))
        {
            grant.reset();
            return;
        }
        const auto count = static_cast<int>(grant->original.bits.size());
        checked(MPI_Allgather(grant->original.bits.data(), count, MPI_UNSIGNED_LONG, all_masks.data(), count,
                    MPI_UNSIGNED_LONG, node), parent);
        std::vector<int> ids;
        try
        {
            const auto online = cpu_list(read_line("/sys/devices/system/cpu/online"));
            std::set<int> physical;
            const auto add = [&](int cpu)
            {
                if (static_cast<std::size_t>(cpu) < grant->original.bytes() * CHAR_BIT &&
                    std::ranges::binary_search(grant->allowed, cpu) && std::ranges::binary_search(online, cpu) &&
                    physical.insert(core_identity(cpu)).second && static_cast<int>(cores.size()) < grant->cap)
                {
                    ids.push_back(cpu);
                    auto& mask = cores.emplace_back(Mask{std::vector<unsigned long>(grant->original.bits.size())});
                    CPU_SET_S(cpu, mask.bytes(), mask.ptr());
                }
            };
            if (!grant->explicit_grant.empty())
                for (const int cpu : grant->explicit_grant) add(cpu);
            else
            {
                // Implicit lending requires distinct single-core launch masks.
                std::set<int> bound_cores;
                for (int r = 0; r < local_size; ++r)
                {
                    const auto* mask = reinterpret_cast<const cpu_set_t*>(all_masks.data() + r * count);
                    int first = -1, core = -1;
                    for (std::size_t cpu = 0; cpu < grant->original.bytes() * CHAR_BIT; ++cpu)
                        if (CPU_ISSET_S(cpu, grant->original.bytes(), mask))
                        {
                            const int id = core_identity(static_cast<int>(cpu));
                            if (core >= 0 && core != id)
                                throw std::runtime_error("Wide EQMOM bindings require an explicit CPU grant.");
                            if (first == -1) first = static_cast<int>(cpu);
                            core = id;
                        }
                    if (first == -1 || !bound_cores.insert(core).second)
                        throw std::runtime_error("EQMOM ranks share an implicit physical core.");
                    add(first);
                }
            }
        }
        catch (...) { failed = true; }
        // Every shared bit must denote the same PU on every participant,
        // even if topology changed during discovery.
        const int n = max_vote(node, failed ? INT_MAX : static_cast<int>(ids.size()));
        if (n == INT_MAX || max_vote(node, std::cmp_not_equal(n, ids.size())))
        {
            cores.clear();
            return;
        }
        checked(MPI_Bcast(ids.data(), n, MPI_INT, 0, node), parent);
        for (std::size_t i = 0; i < ids.size(); ++i)
            if (!CPU_ISSET_S(ids[i], cores[i].bytes(), cores[i].ptr()))
                failed = true;
        if (max_vote(node, failed))
            cores.clear();
    }

    CoreRange assign() const
    {
        std::vector<std::size_t> allocations(local_size, 0);
        for (int r = 0; r < local_size; ++r)
            allocations[r] = work[r][0] > 0;
        std::size_t used = std::accumulate(allocations.begin(), allocations.end(), std::size_t{0});
        if (used == 0 || used > cores.size())
            return {};
        while (used < cores.size())
        {
            int selected = -1;
            // Compare weight / lanes exactly, independent of rank-local
            // rounding modes. Denominators are bounded by the Linux CPU list.
            std::uint64_t largest = 0, divisor = 1;
            for (int r = 0; r < local_size; ++r)
                if (allocations[r] && allocations[r] < work[r][0])
                {
                    const std::uint64_t weight = work[r][1], lanes = allocations[r];
                    if (selected < 0 || weight / lanes > largest / divisor ||
                        (weight / lanes == largest / divisor &&
                            (weight % lanes) * divisor > (largest % divisor) * lanes))
                    {
                        largest = weight;
                        divisor = lanes;
                        selected = r;
                    }
                }
            if (selected < 0)
                break;
            ++allocations[selected];
            ++used;
        }
        const auto offset = std::accumulate(allocations.begin(), allocations.begin() + local_rank, std::size_t{0});
        return {offset, allocations[local_rank]};
    }
#endif

    bool open()
    {
        if (node != MPI_COMM_NULL)
            return !work.empty();
        checked(MPI_Comm_split_type(parent, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node), parent);
        checked(MPI_Comm_size(node, &local_size), parent);
        checked(MPI_Comm_rank(node, &local_rank), parent);
        bool allocated = true;
        try { work.resize(local_size); }
        catch (...) { allocated = false; }
        if (max_vote(parent, !allocated))
        {
            work.clear();
            return false;
        }
#ifdef __linux__
        if (mode == NodeMode::Threads)
            discover_cores();
        if (!max_vote(node, std::getenv("SIMPLEFLUID_EQMOM_NODE_DISABLE_FUTEX") != nullptr))
            open_wake();
#endif
        return true;
    }
#endif
};

EqmomNodePreview::EqmomNodePreview(const Teuchos::RCP<const Teuchos::Comm<int>>& comm, const void* model)
{
#ifdef HAVE_TEUCHOS_MPI
    const auto* mpi = dynamic_cast<const Teuchos::MpiComm<int>*>(comm.get());
    if (!model || !mpi || mpi->getRawMpiComm().is_null())
        return;
    const MPI_Comm parent = *mpi->getRawMpiComm();
    if (parent == MPI_COMM_NULL)
        return;
    int inter = 0, thread = MPI_THREAD_SINGLE, main = 0;
    checked(MPI_Comm_test_inter(parent, &inter), parent);
    if (inter)
        return;
    checked(MPI_Query_thread(&thread), parent);
    checked(MPI_Is_thread_main(&main), parent);
    const auto requested = requested_mode();
    const auto greatest = static_cast<NodeMode>(max_vote(parent, std::to_underlying(requested)));
    if (greatest == NodeMode::Off)
        return;
    const int mismatch = max_vote(parent, requested != greatest);
    if (mismatch || greatest == NodeMode::Invalid)
        throw std::invalid_argument("SIMPLEFLUID_EQMOM_NODE_MODE must be off, sleep, or threads and agree across ranks.");
    if (max_vote(parent, !main || thread < MPI_THREAD_FUNNELED || current_preview != nullptr))
        return;
    try { state_ = std::make_unique<State>(); }
    catch (...) {}
    if (max_vote(parent, !state_))
    {
        state_.reset();
        return;
    }
    state_->owner = comm;
    state_->model = model;
    state_->parent = parent;
    state_->mode = greatest;
    state_->trace = std::getenv("SIMPLEFLUID_EQMOM_NODE_TRACE") != nullptr;
    checked(MPI_Comm_rank(parent, &state_->rank), parent);
    previous_ = current_preview;
    current_preview = this;
#else
    (void)comm;
    (void)model;
#endif
}

EqmomNodePreview::~EqmomNodePreview()
{
    if (current_preview == this)
        current_preview = previous_;
}

EqmomNodePreview* EqmomNodePreview::current(const void* model) noexcept
{
    if (current_preview && current_preview->state_->model == model)
        return current_preview;
    return nullptr;
}

bool EqmomNodePreview::permits(bool capable) const
{
#ifdef HAVE_TEUCHOS_MPI
    return state_ && !max_vote(state_->parent, !capable);
#else
    (void)capable;
    return false;
#endif
}

void EqmomNodePreview::run_jobs(
    std::span<const std::uint64_t> weights, void* payload, void (*job)(void*, std::size_t) noexcept)
{
#ifdef HAVE_TEUCHOS_MPI
    auto& state = *state_;
    state.hint = false;
    state.idle = weights.empty();
#ifdef __linux__
    state.peak_lanes = !state.idle;
#endif
    if (!max_vote(state.parent, !weights.empty()))
        return;

    const auto serial = [&]
    {
        for (std::size_t job_index = 0; job_index < weights.size(); ++job_index)
            job(payload, job_index);
    };
    if (!state.open())
    {
        serial();
        return;
    }
    const std::array<std::uint64_t, 2> local{weights.size(),
        std::accumulate(weights.begin(), weights.end(), std::uint64_t{0})};
    checked(MPI_Allgather(local.data(), 2, MPI_UINT64_T, state.work.data(), 2, MPI_UINT64_T, state.node), state.parent);

#ifdef __linux__
    state.hint =
        state.shared && state.local_size > 1 && state.target <= UINT32_MAX - static_cast<unsigned>(state.local_size);
    if (state.mode == NodeMode::Threads)
    {
        // Allgather requires every previous pool to have drained. The parent
        // fallback vote below orders this reset before any new claim or return.
        if (state.shared && state.local_rank == 0)
            for (auto& word : state.shared->free_cores)
                __atomic_store_n(&word, std::uint64_t{0}, __ATOMIC_RELEASE);
        const auto owners = std::ranges::count_if(state.work, [](const auto& info) { return info[0] != 0; });
        const bool dynamic = state.shared && owners >= 2 && state.cores.size() <= 64 * state.shared->free_cores.size();
        std::optional<Wave> wave;
        Mask scratch;
        FpControl fp;
        bool bad = false;
        try
        {
            const auto initial = state.cores.empty() ? CoreRange{} : state.assign();
            if (initial.count)
            {
                scratch = state.grant->original;
                if (!fp.capture())
                    throw std::runtime_error("Cannot establish EQMOM worker floating-point controls.");
                if (!state.pool)
                    state.pool = std::make_unique<WorkerPool>();
                wave.emplace(state.grant->original, state.cores, initial, dynamic ? state.shared : nullptr, fp,
                    weights.size(), payload, job);
                state.pool->grow(*wave);
            }
        }
        catch (...)
        {
            wave.reset();
            bad = true;
        }
        if (wave)
            bad = !state.pool->prepare(*wave, scratch);
        const bool fallback = max_vote(state.parent, bad || std::cmp_greater(owners, state.cores.size()));
        if (state.trace)
            std::fprintf(stderr, "EQMOM_NODE_WORK rank=%d cells=%zu lanes=%zu\n", state.rank, weights.size(),
                fallback || !wave ? std::size_t(!weights.empty()) : wave->initial.count);
        if (wave)
        {
            if (!state.pool->run(!fallback, scratch))
            {
                MPI_Abort(state.parent, 1);
                std::terminate();
            }
            if (!fallback)
            {
                state.peak_lanes = wave->peak.load(std::memory_order_relaxed);
                return;
            }
        }
    }
#else
    if (state.mode == NodeMode::Threads)
        (void)max_vote(state.parent, !weights.empty());
#endif
    serial();
#else
    for (std::size_t i = 0; i < weights.size(); ++i)
        job(payload, i);
#endif
}

void EqmomNodePreview::finish(std::exception_ptr failure)
{
#ifdef HAVE_TEUCHOS_MPI
    auto& state = *state_;
    const auto begin = Clock::now();
#ifdef __linux__
    const double cpu = state.trace ? thread_cpu() : 0.;
#endif
    const int local = failure ? 1 : 0;
    int global = 0, done = 0;
    MPI_Request request = MPI_REQUEST_NULL;
    checked(MPI_Iallreduce(&local, &global, 1, MPI_INT, MPI_MAX, state.parent, &request), state.parent);
#ifdef __linux__
    if (state.hint)
    {
        state.target += static_cast<unsigned>(state.local_size);
        const auto ticket = __atomic_add_fetch(&state.shared->wake, 1u, __ATOMIC_ACQ_REL);
        if (ticket == state.target)
            syscall(SYS_futex, &state.shared->wake, FUTEX_WAKE, INT_MAX, nullptr, nullptr, 0);
        else
        {
            while (true)
            {
                const auto seen = __atomic_load_n(&state.shared->wake, __ATOMIC_ACQUIRE);
                if (seen >= state.target)
                    break;
                const timespec watchdog{0, 100000000};
                if (syscall(SYS_futex, &state.shared->wake, FUTEX_WAIT, seen, &watchdog, nullptr, 0) == 0)
                    continue;
                if (errno == ETIMEDOUT)
                {
                    checked(MPI_Test(&request, &done, MPI_STATUS_IGNORE), state.parent);
                    if (done) break;
                }
                else if (errno != EAGAIN && errno != EINTR)
                    break;
            }
        }
    }
#endif
    const auto burst_end = Clock::now() + (state.hint ? 100us : 0us);
    auto delay = 8us;
    unsigned polls = 0;
    while (!done)
    {
        checked(MPI_Test(&request, &done, MPI_STATUS_IGNORE), state.parent);
        if (!done && ++polls >= 8 && Clock::now() >= burst_end)
        {
            std::this_thread::sleep_for(delay);
            delay = std::min(delay * 2, 50us);
        }
    }
#ifdef __linux__
    if (state.trace)
        std::fprintf(stderr, "EQMOM_NODE_FENCE rank=%d futex=%d idle=%d wall=%.9g cpu=%.9g peak_lanes=%zu\n",
            state.rank, state.hint, state.idle, std::chrono::duration<double>(Clock::now() - begin).count(),
            thread_cpu() - cpu, state.peak_lanes);
#else
    (void)begin;
#endif
    if (!global) return;
#endif
    if (failure) std::rethrow_exception(failure);
    throw std::runtime_error(peer_failure);
}

void EqmomNodePreview::close_collectively() noexcept
{
#ifdef HAVE_TEUCHOS_MPI
    if (!state_)
        return;
#ifdef __linux__
    state_->pool.reset();
    if (state_->shared)
        munmap(state_->shared, sizeof(NodeShared));
    state_->shared = nullptr;
#endif
    if (state_->node != MPI_COMM_NULL)
        checked(MPI_Comm_free(&state_->node), state_->parent);
#endif
}
} // namespace SimpleFluid::Reacting::eqmom_source_detail
