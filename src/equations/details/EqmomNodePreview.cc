#include "equations/details/EqmomNodePreview.hh"

#include <Teuchos_DefaultMpiComm.hpp>
#include <algorithm>
#include <array>
#include <atomic>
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

int requested_mode()
{
    // SIMPLEFLUID_EQMOM_NODE_MODE=off|sleep|threads (default off).
    const char* value = std::getenv("SIMPLEFLUID_EQMOM_NODE_MODE");
    const std::string_view mode = value ? value : "off";
    if (mode == "off") return 0;
    if (mode == "sleep") return 1;
    if (mode == "threads") return 2;
    return 3;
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

class WorkerPool
{
public:
    void prepare(const Mask& original, const std::vector<Mask>& lanes, const FpControl& fp)
    {
        const auto wanted = lanes.size() - 1;
        while (helpers_.size() < wanted)
        {
            const auto index = helpers_.size() + 1;
            helpers_.emplace_back([this, index, original, scratch = original]() mutable
            {
                worker(index, original, scratch);
            });
        }
        {
            std::lock_guard guard(lock_);
            lanes_ = &lanes;
            fp_ = &fp;
            ready_ = finished_ = 0;
            bad_ = restore_failed_ = released_ = compute_ = false;
            ++generation_;
        }
        signal_.notify_all();
    }

    bool ready()
    {
        std::unique_lock guard(lock_);
        signal_.wait(guard, [&] { return ready_ + 1 == lanes_->size(); });
        return !bad_;
    }

    bool run(bool work, std::size_t count, void* payload, void (*job)(void*, std::size_t) noexcept)
    {
        {
            std::lock_guard guard(lock_);
            compute_ = work;
            count_ = count;
            payload_ = payload;
            job_ = job;
            next_.store(0, std::memory_order_relaxed);
            released_ = true;
        }
        signal_.notify_all();
        if (work)
            compute();
        std::unique_lock guard(lock_);
        signal_.wait(guard, [&] { return finished_ + 1 == lanes_->size(); });
        const bool restored = !restore_failed_;
        lanes_ = nullptr;
        return restored;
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
    const std::vector<Mask>* lanes_ = nullptr;
    const FpControl* fp_ = nullptr;
    std::size_t generation_ = 0, ready_ = 0, finished_ = 0, count_ = 0;
    bool bad_ = false, restore_failed_ = false, released_ = false, compute_ = false, stopping_ = false;
    void* payload_ = nullptr;
    void (*job_)(void*, std::size_t) noexcept = nullptr;
    std::atomic<std::size_t> next_{0};

    void compute() noexcept
    {
        for (;;)
        {
            const auto index = next_.fetch_add(1, std::memory_order_relaxed);
            if (index >= count_)
                return;
            job_(payload_, index);
        }
    }

    void worker(std::size_t index, const Mask& original, Mask& scratch)
    {
        std::unique_lock guard(lock_);
        std::size_t seen = 0;
        for (;;)
        {
            signal_.wait(guard, [&] { return stopping_ || (generation_ != seen && lanes_); });
            if (stopping_)
                return;
            seen = generation_;
            if (index >= lanes_->size())
                continue;
            const auto& lane = (*lanes_)[index];
            guard.unlock();
            const bool ready = fp_->install() && bind(lane, scratch);
            guard.lock();
            bad_ |= !ready;
            ++ready_;
            signal_.notify_all();
            signal_.wait(guard, [&] { return released_; });
            const bool work = compute_;
            guard.unlock();
            if (work)
                compute();
            const bool restored = bind(original, scratch);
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
    int mode = 0, rank = 0, local_rank = 0, local_size = 0;
    bool hint = false, trace = false, idle = false;
    std::vector<std::array<std::uint64_t, 2>> work;
#ifdef __linux__
    std::optional<CpuGrant> grant;
    std::vector<int> cores;
    std::unique_ptr<WorkerPool> pool;
    std::uint32_t* wake = nullptr;
    std::uint32_t target = 0;

    void open_wake()
    {
        if (std::getenv("SIMPLEFLUID_EQMOM_NODE_DISABLE_FUTEX") || local_size < 2 ||
            !__atomic_always_lock_free(sizeof(std::uint32_t), nullptr))
            return;
        // A common veto is handled by the caller before entering this method.
        std::array<char, 96> name{};
        int fd = -1;
        if (local_rank == 0)
        {
            std::snprintf(name.data(), name.size(), "/sf-eqmom-%ld-%lld", static_cast<long>(getpid()),
                static_cast<long long>(Clock::now().time_since_epoch().count()));
            fd = shm_open(name.data(), O_CREAT | O_EXCL | O_RDWR, 0600);
            if (fd < 0 || ftruncate(fd, sizeof(std::uint32_t)) != 0)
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
            auto* address = mmap(nullptr, sizeof(std::uint32_t), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            close(fd);
            if (address != MAP_FAILED)
                wake = static_cast<std::uint32_t*>(address);
        }
        const int failed = max_vote(node, wake == nullptr);
        if (local_rank == 0)
            shm_unlink(name.data());
        if (failed && wake)
        {
            munmap(wake, sizeof(*wake));
            wake = nullptr;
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
        try
        {
            const auto online = cpu_list(read_line("/sys/devices/system/cpu/online"));
            std::set<int> physical;
            const auto add = [&](int cpu)
            {
                if (static_cast<std::size_t>(cpu) < grant->original.bytes() * CHAR_BIT &&
                    std::ranges::binary_search(grant->allowed, cpu) && std::ranges::binary_search(online, cpu) &&
                    physical.insert(core_identity(cpu)).second && static_cast<int>(cores.size()) < grant->cap)
                    cores.push_back(cpu);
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
        if (max_vote(node, failed))
            cores.clear();
    }

    std::vector<Mask> assign() const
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
            double largest = 0.;
            for (int r = 0; r < local_size; ++r)
                if (allocations[r] && allocations[r] < work[r][0])
                {
                    const double cost = static_cast<double>(work[r][1]) / static_cast<double>(allocations[r]);
                    if (cost > largest)
                    {
                        largest = cost;
                        selected = r;
                    }
                }
            if (selected < 0)
                break;
            ++allocations[selected];
            ++used;
        }
        std::vector<Mask> lanes;
        const auto offset = std::accumulate(allocations.begin(), allocations.begin() + local_rank, std::size_t{0});
        for (std::size_t i = 0; i < allocations[local_rank]; ++i)
        {
            auto& mask = lanes.emplace_back(Mask{std::vector<unsigned long>(grant->original.bits.size())});
            CPU_SET_S(cores[offset + i], mask.bytes(), mask.ptr());
        }
        return lanes;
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
        if (mode == 2)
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
    const int requested = requested_mode();
    const int greatest = max_vote(parent, requested);
    if (greatest == 0)
        return;
    const int mismatch = max_vote(parent, requested != greatest);
    if (mismatch || greatest > 2)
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
    const auto idle = std::ranges::count_if(state.work, [](const auto& info) { return info[0] == 0; });
    state.hint = state.wake && idle > 0 && idle < state.local_size &&
        state.target <= UINT32_MAX - static_cast<unsigned>(state.local_size);
    if (state.mode == 2)
    {
        std::vector<Mask> lanes;
        std::optional<Mask> scratch;
        FpControl fp;
        bool bad = false, owner_bind_attempted = false, helpers_prepared = false;
        try
        {
            if (!state.cores.empty())
                lanes = state.assign();
            if (!lanes.empty())
            {
                scratch = state.grant->original;
                if (!fp.capture())
                    throw std::runtime_error("Cannot establish EQMOM worker floating-point controls.");
                if (!state.pool)
                    state.pool = std::make_unique<WorkerPool>();
                state.pool->prepare(state.grant->original, lanes, fp);
                helpers_prepared = true;
                owner_bind_attempted = true;
                bad = !bind(lanes.front(), *scratch);
                bad |= !state.pool->ready();
            }
        }
        catch (...) { bad = true; }
        const auto active_owners = static_cast<std::size_t>(state.local_size - idle);
        const bool fallback = max_vote(state.parent, bad || active_owners > state.cores.size());
        if (state.trace)
            std::fprintf(stderr, "EQMOM_NODE_WORK rank=%d cells=%zu lanes=%zu\n",
                state.rank, weights.size(), fallback || lanes.empty() ? std::size_t(!weights.empty()) : lanes.size());
        const bool helpers_restored =
            !helpers_prepared || state.pool->run(!fallback, weights.size(), payload, job);
        const bool owner_restored = !owner_bind_attempted || bind(state.grant->original, *scratch);
        if (!helpers_restored || !owner_restored)
            MPI_Abort(state.parent, 1);
        if (!fallback && !lanes.empty())
            return;
    }
#else
    if (state.mode == 2)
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
        const auto ticket = __atomic_add_fetch(state.wake, 1u, __ATOMIC_ACQ_REL);
        if (ticket == state.target)
            syscall(SYS_futex, state.wake, FUTEX_WAKE, INT_MAX, nullptr, nullptr, 0);
        else
        {
            while (true)
            {
                const auto seen = __atomic_load_n(state.wake, __ATOMIC_ACQUIRE);
                if (seen >= state.target)
                    break;
                const timespec watchdog{0, 100000000};
                if (syscall(SYS_futex, state.wake, FUTEX_WAIT, seen, &watchdog, nullptr, 0) == 0)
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
        std::fprintf(stderr, "EQMOM_NODE_FENCE rank=%d futex=%d idle=%d wall=%.9g cpu=%.9g\n",
            state.rank, state.hint, state.idle,
            std::chrono::duration<double>(Clock::now() - begin).count(), thread_cpu() - cpu);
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
    if (state_->wake)
        munmap(state_->wake, sizeof(*state_->wake));
    state_->wake = nullptr;
#endif
    if (state_->node != MPI_COMM_NULL)
        checked(MPI_Comm_free(&state_->node), state_->parent);
#endif
}
} // namespace SimpleFluid::Reacting::eqmom_source_detail
