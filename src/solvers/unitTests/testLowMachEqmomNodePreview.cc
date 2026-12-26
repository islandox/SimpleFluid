/** @file testLowMachEqmomNodePreview.cc
 * @brief Native source execution, thermal replay and rollback with active and empty owners.
 */
#include "solvers/details/LowMachEqmomNativeSources.hh"
#include "solvers/unitTests/EqmomNodeTestSupport.hh"
#include "solvers/unitTests/LowMachEqmomNativeFixtures.hh"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <variant>

namespace SimpleFluid::Reacting
{
namespace
{
using namespace native_eqmom_test;
using Execution = MixtureEqmomProvider::EventExecution;

using namespace eqmom_node_test;
const auto environment = testing::AddGlobalTestEnvironment(new NodeEnvironment);

class LowMachEqmomNodePreview : public testing::Test
{
    void SetUp() override
    {
        if (const auto* expected = std::getenv("SIMPLEFLUID_NATIVE_EQMOM_RANKS"))
            ASSERT_EQ(ranks(), std::stoi(expected));
        RecordProperty("actual_mpi_ranks", ranks());
    }
};

constexpr double decay = .5 / dt;

Seed seed(Vector position)
{
    // The same gas mass in distinct populations makes an out-of-order publication observable.
    const QbmmAtom atom = position.x < 1. ? QbmmAtom{1., .25} : QbmmAtom{.5, .5};
    return Seed{{atom}, {}, {}, .5, .25};
}

struct Probe
{
    enum class Failure
    {
        None,
        Prepare,
        Integrate
    };
    const std::thread::id owner = std::this_thread::get_id();
    std::atomic<int> preparations{}, misplaced{}, evaluations{}, helpers{}, failures{};
    std::atomic<bool> delay_pending{};
    Failure failure = Failure::None;
    std::optional<std::size_t> target;

    ReactingMixtureOptions controls(const Problem& problem, Execution execution)
    {
        for (std::size_t c = 0; c < problem.mesh->num_owned_cells(); ++c)
        {
            const auto point = problem.mesh->cell_centroid(static_cast<LO>(c));
            if (point.x < 1. && point.z < 1.)
                target = c;
        }
        auto options = problem.reacting(
            [this](const MixtureEqmomContext& ctx)
            {
                ++preparations;
                if (std::this_thread::get_id() != owner)
                    ++misplaced;
                const auto fault = ctx.stage.corrector && target == ctx.owned_cell ? failure : Failure::None;
                if (fault == Failure::Prepare)
                {
                    ++failures;
                    throw std::domain_error("Injected owner preparation failure");
                }
                EqmomEventBatch batch;
                batch.disappearance = EqmomDisappearanceLaw{[this, fault](double, std::uint32_t)
                    {
                        ++evaluations;
                        if (std::this_thread::get_id() != owner)
                            ++helpers;
                        // Delay exactly one detached evaluation, after all ranks have dispatched.
                        if (delay_pending.load() && delay_pending.exchange(false))
                            std::this_thread::sleep_for(std::chrono::milliseconds(120));
                        if (fault == Failure::Integrate)
                        {
                            ++failures;
                            throw std::domain_error("Injected detached event failure");
                        }
                        return decay;
                    },
                    {decay, decay}, EqmomPhaseExchange::Dissolved};
                return batch;
            },
            execution);
        options.eqmom_substep_controls.emplace().relative_tolerance = .01;
        return options;
    }
};

void same_bits(double actual, double expected)
{
    EXPECT_EQ(std::bit_cast<std::uint64_t>(actual), std::bit_cast<std::uint64_t>(expected))
        << actual << " vs " << expected;
}

template<class T> void same_bits(const std::vector<T>& actual, const std::vector<T>& expected)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i)
        same_bits(actual[i], expected[i]);
}

void same_state(const Flow::State& actual, const Flow::State& expected)
{
    same_bits(actual.thermodynamic_pressure, expected.thermodynamic_pressure);
    same_bits(actual.time, expected.time);
    ASSERT_EQ(actual.cells.size(), expected.cells.size());
    for (std::size_t c = 0; c < actual.cells.size(); ++c)
    {
        SCOPED_TRACE(c);
        const auto& a = actual.cells[c];
        const auto& e = expected.cells[c];
        same_bits(a.mechanical_pressure, e.mechanical_pressure);
        for (int j = 0; j < 3; ++j)
            same_bits(a.velocity.component(j), e.velocity.component(j));
        ASSERT_TRUE(a.phase_numbers.at(bubble_phase) && e.phase_numbers.at(bubble_phase));
        same_bits(*a.phase_numbers[bubble_phase], *e.phase_numbers[bubble_phase]);
        ASSERT_TRUE(a.eqmom_shape.at(bubble_phase) && e.eqmom_shape.at(bubble_phase));
        EXPECT_EQ(a.eqmom_shape, e.eqmom_shape);
        same_bits(
            a.eqmom_shape.at(bubble_phase).value().extra_scalars, e.eqmom_shape.at(bubble_phase).value().extra_scalars);
        ASSERT_EQ(a.phases.size(), e.phases.size());
        for (std::size_t p = 0; p < a.phases.size(); ++p)
        {
            same_bits(a.phases[p].moles, e.phases[p].moles);
            same_bits(a.phases[p].internal_energy, e.phases[p].internal_energy);
            same_bits(a.phases[p].temperature, e.phases[p].temperature);
            same_bits(a.phases[p].absolute_pressure, e.phases[p].absolute_pressure);
        }
    }
}

void same_diagnostics(const Coupler::Diagnostics& a, const Coupler::Diagnostics& e)
{
    EXPECT_EQ(a.correctors, e.correctors);
    EXPECT_EQ(a.flow.source_evaluations, e.flow.source_evaluations);
    same_bits(a.population_number_changes, e.population_number_changes);
    same_bits(a.population_deaths, e.population_deaths);
    same_bits(a.net_thermal_energy, e.net_thermal_energy);
    same_bits(a.flow.maximum_event_residual, e.flow.maximum_event_residual);
    same_bits(a.flow.maximum_source_residual, e.flow.maximum_source_residual);
    same_bits(a.flow.maximum_thermal_residual, e.flow.maximum_thermal_residual);
    same_bits(a.flow.species_errors, e.flow.species_errors);
    same_bits(a.flow.population_number_errors, e.flow.population_number_errors);
    same_bits(a.flow.pressure_work, e.flow.pressure_work);
    same_bits(a.flow.internal_energy_error, e.flow.internal_energy_error);
    same_bits(a.flow.mass_error, e.flow.mass_error);
}

void same_trial(const Coupler::Trial& actual, const Coupler::Trial& expected)
{
    same_state(actual.state(), expected.state());
    same_diagnostics(actual.diagnostics(), expected.diagnostics());
    EXPECT_EQ(actual.transport_snapshot().cells, expected.transport_snapshot().cells);
    EXPECT_TRUE(std::ranges::equal(actual.owned_phase_transport(), expected.owned_phase_transport()));
    ASSERT_TRUE(actual.eqmom_source_receipt());
    ASSERT_TRUE(expected.eqmom_source_receipt());
    const auto& batch = *actual.eqmom_source_receipt();
    const auto& reference = *expected.eqmom_source_receipt();
    same_bits(batch.pre_eqmom_moles, reference.pre_eqmom_moles);
    same_bits(batch.final_moles, reference.final_moles);
    ASSERT_EQ(batch.cells.size(), actual.state().cells.size());
    ASSERT_EQ(batch.cells.size(), reference.cells.size());
    for (std::size_t c = 0; c < batch.cells.size(); ++c)
    {
        SCOPED_TRACE(c);
        ASSERT_TRUE(batch.cells[c].at(bubble_phase) && reference.cells[c].at(bubble_phase));
        const auto& a = *batch.cells[c][bubble_phase];
        const auto& e = *reference.cells[c][bubble_phase];
        same_bits(a.count_change, e.count_change);
        same_bits(a.deaths, e.deaths);
        same_bits(a.predecessor.moments.moments, e.predecessor.moments.moments);
        same_bits(a.successor.moments.moments, e.successor.moments.moments);
        EXPECT_EQ(a.refinements, e.refinements);
        EXPECT_TRUE(a.reused_substep_schedule);
        EXPECT_TRUE(e.reused_substep_schedule);
        ASSERT_EQ(a.replay.size(), e.replay.size());
        EXPECT_GT(a.replay.size(), 2u);
        double number = a.predecessor.population.number;
        double clock = 0.;
        for (std::size_t j = 0; j < a.replay.size(); ++j)
        {
            SCOPED_TRACE(j);
            const auto& step = *a.replay[j];
            const auto& ref = *e.replay[j];
            same_bits(step.start_time_s, ref.start_time_s);
            same_bits(step.duration_s, ref.duration_s);
            same_bits(step.predecessor_moments.moments, ref.predecessor_moments.moments);
            same_bits(step.successor_moments.moments, ref.successor_moments.moments);
            same_bits(step.signed_moment_change.moments, ref.signed_moment_change.moments);
            EXPECT_EQ(step.start_time_s, clock);
            EXPECT_GT(step.duration_s, 0.);
            clock += step.duration_s;
            number *= 1. - decay * step.duration_s;
            ASSERT_EQ(step.allocations.size(), ref.allocations.size());
            EXPECT_FALSE(step.allocations.empty());
            for (std::size_t i = 0; i < step.allocations.size(); ++i)
            {
                const auto& allocation = step.allocations[i];
                const auto& other = ref.allocations[i];
                EXPECT_EQ(allocation.kind, EqmomAllocationKind::Disappearance);
                EXPECT_EQ(allocation.kind, other.kind);
                EXPECT_EQ(allocation.donor_segment, other.donor_segment);
                ASSERT_TRUE(allocation.counterpart && other.counterpart);
                ASSERT_TRUE(std::holds_alternative<EqmomPhaseExchange>(*allocation.counterpart));
                ASSERT_TRUE(std::holds_alternative<EqmomPhaseExchange>(*other.counterpart));
                EXPECT_EQ(std::get<EqmomPhaseExchange>(*allocation.counterpart), EqmomPhaseExchange::Dissolved);
                EXPECT_EQ(std::get<EqmomPhaseExchange>(*other.counterpart), EqmomPhaseExchange::Dissolved);
                same_bits(allocation.count, other.count);
                same_bits(allocation.donor_mass_kg, other.donor_mass_kg);
                same_bits(allocation.family_mole_change, other.family_mole_change);
            }
        }
        EXPECT_EQ(clock, dt);
        const auto& cell = actual.state().cells[c];
        EXPECT_NEAR(*cell.phase_numbers[bubble_phase], number, 1e-12 * number);
        const double dissolved = batch.pre_eqmom_moles[c][liquid_phase][1] +
                                 a.predecessor.moles[1] * (1. - number / a.predecessor.population.number);
        EXPECT_NEAR(cell.phases[liquid_phase].moles[1], dissolved, 1e-12 * dissolved);
    }
}

TEST_F(LowMachEqmomNodePreview, OrderedSubstepsMatchOffWithOneActiveOwner)
{
    // Partition in z only. The active owner has four independent cells even on four ranks.
    Problem problem(grid({0., 1.}, {0., 1., 2., 3., 4.}), seed);
    problem.initialize();
    const auto& mesh = *problem.mesh;
    const int cells = static_cast<int>(mesh.num_owned_cells());
    EXPECT_EQ(sum(mesh, cells), 4);
    EXPECT_EQ(sum(mesh, int(!cells)), ranks() - 1);
    ScopedSetting reference_mode(mode, "off");
    Probe probe;
    Coupler coupling(problem.flow, probe.controls(problem, Execution::DetachedThreadSafe));
    const auto preview = [&](const char* policy)
    {
        std::optional<ScopedSetting> trace;
        const auto& comm = *mesh.owned_cell_map()->getComm();
        if (ranks() > 1)
        {
            trace.emplace("SIMPLEFLUID_EQMOM_NODE_TRACE", "1");
            if (cells)
            {
                probe.delay_pending = true;
                std::fprintf(stderr, "EQMOM_NODE_DELAY mode=%s delay_ms=120\n", policy);
            }
            comm.barrier();
        }
        // The same delayed job in all modes allows an idle-process comparison even
        // when off has no node fence. No timing value enters the numerical oracle.
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        const auto cpu = std::clock();
        auto trial = coupling.preview(dt);
        const auto stop = std::clock();
        const double wall = std::chrono::duration<double>(Clock::now() - start).count();
        if (!cells && cpu != std::clock_t(-1) && stop != std::clock_t(-1))
            std::fprintf(stderr, "EQMOM_IDLE_PREVIEW mode=%s rank=%d wall=%.9g process_cpu=%.9g\n", policy,
                comm.getRank(), wall, static_cast<double>(stop - cpu) / CLOCKS_PER_SEC);
        EXPECT_FALSE(probe.delay_pending.load());
        return trial;
    };
    const auto reference = preview("off");
    EXPECT_GT(reference.diagnostics().flow.source_evaluations, 1);
    EXPECT_EQ(probe.helpers.load(), 0);
    for (const auto* policy : {"sleep", "threads"})
    {
        SCOPED_TRACE(policy);
        ScopedSetting execution(mode, policy);
        probe.preparations = probe.evaluations = probe.helpers = 0;
        const auto candidate = preview(policy);
        same_trial(candidate, reference);
        EXPECT_EQ(probe.preparations.load(), cells * candidate.diagnostics().flow.source_evaluations);
        EXPECT_EQ(probe.misplaced.load(), 0);
        EXPECT_EQ(probe.evaluations.load() > 0, cells > 0);
        const int helper_calls = sum(mesh, probe.helpers.load());
        if (std::string_view(policy) == "sleep")
            EXPECT_EQ(helper_calls, 0);
        else
        {
            RecordProperty("helper_event_calls", helper_calls);
            if (std::getenv("SIMPLEFLUID_EQMOM_TEST_REQUIRE_HELPERS"))
                EXPECT_GT(helper_calls, 0);
            const auto evaluations = probe.evaluations.load();
            coupling.commit(candidate);
            EXPECT_EQ(probe.evaluations.load(), evaluations);
            same_state(problem.flow->state(), reference.state());
            same_diagnostics(coupling.diagnostics(), reference.diagnostics());
        }
    }
}

TEST_F(LowMachEqmomNodePreview, CombinedCapillaryReplayMatchesOwnerAndRollsBack)
{
    auto problem = combined_capillary_problem(grid({0., 1.}, {0., 1., 2., 3., 4.}));
    problem.initialize();
    const auto& mesh = *problem.mesh;
    EXPECT_EQ(sum(mesh, int(mesh.num_owned_cells() == 0)), ranks() - 1);
    const auto owner = std::this_thread::get_id();
    std::atomic<int> evaluations{}, helpers{}, failures{};
    std::atomic<bool> delay_pending{};
    bool fault = false;
    const auto options = problem.reacting(
        [&](const MixtureEqmomContext& ctx)
        {
            EXPECT_EQ(std::this_thread::get_id(), owner);
            EXPECT_NE(ctx.capillary, nullptr);
            auto events = combined_capillary_events(ctx);
            const bool reject = fault && ctx.owned_cell == 0 && ctx.stage.corrector > 0;
            events.film->values = [&, reject, values = std::move(events.film->values)](
                                      const EqmomSecondaryPoint& point, std::uint32_t tag)
            {
                ++evaluations;
                if (std::this_thread::get_id() != owner)
                    ++helpers;
                if (delay_pending.load() && delay_pending.exchange(false))
                    std::this_thread::sleep_for(std::chrono::milliseconds(120));
                if (reject)
                {
                    ++failures;
                    throw std::domain_error("Injected film failure after the first collision stage");
                }
                return values(point, tag);
            };
            return events;
        },
        Execution::DetachedThreadSafe);
    ScopedSetting reference_mode(mode, "off");
    Coupler coupling(problem.flow, options);
    const auto original = problem.flow->state();
    const auto diagnostics = coupling.diagnostics();
    const auto checkpoint = coupling.checkpoint();
    const auto reference = coupling.preview(dt);
    EXPECT_GT(reference.diagnostics().flow.source_evaluations, 1);
    EXPECT_EQ(helpers.load(), 0);

    const auto check_trial = [&](const Coupler::Trial& actual)
    {
        same_state(actual.state(), reference.state());
        same_diagnostics(actual.diagnostics(), reference.diagnostics());
        ASSERT_TRUE(actual.eqmom_source_receipt());
        ASSERT_TRUE(reference.eqmom_source_receipt());
        const auto& a = *actual.eqmom_source_receipt();
        const auto& e = *reference.eqmom_source_receipt();
        same_bits(a.pre_eqmom_moles, e.pre_eqmom_moles);
        same_bits(a.final_moles, e.final_moles);
        ASSERT_EQ(a.cells.size(), e.cells.size());
        for (std::size_t c = 0; c < a.cells.size(); ++c)
        {
            const auto& stages = a.cells[c][bubble_phase].value().replay;
            const auto& expected = e.cells[c][bubble_phase].value().replay;
            ASSERT_EQ(stages.size(), 3u);
            ASSERT_EQ(stages.size(), expected.size());
            for (std::size_t j = 0; j < stages.size(); ++j)
            {
                const auto& s = *stages[j];
                const auto& r = *expected[j];
                EXPECT_EQ(s.stage, r.stage);
                EXPECT_EQ(s.substep_id, r.substep_id);
                same_bits(s.coalescence_count, r.coalescence_count);
                same_bits(s.breakup_count, r.breakup_count);
                same_bits(s.predecessor_moments.moments, r.predecessor_moments.moments);
                same_bits(s.successor_moments.moments, r.successor_moments.moments);
                ASSERT_EQ(s.allocations.size(), r.allocations.size());
                for (std::size_t i = 0; i < s.allocations.size(); ++i)
                {
                    const auto& item = s.allocations[i];
                    const auto& other = r.allocations[i];
                    EXPECT_EQ(item.kind, other.kind);
                    same_bits(item.count, other.count);
                    same_bits(item.donor_mass_kg, other.donor_mass_kg);
                    same_bits(item.second_donor_mass_kg, other.second_donor_mass_kg);
                    same_bits(item.product_mass_kg, other.product_mass_kg);
                    same_bits(item.second_product_mass_kg, other.second_product_mass_kg);
                    same_bits(item.family_mole_change, other.family_mole_change);
                }
            }
        }
    };
    ScopedSetting threads(mode, "threads");
    delay_pending = mesh.num_owned_cells() > 0 && ranks() > 1;
    mesh.owned_cell_map()->getComm()->barrier();
    const auto retained = coupling.preview(dt);
    EXPECT_FALSE(delay_pending.load());
    check_trial(retained);
    const int helper_calls = sum(mesh, helpers.load());
    if (std::getenv("SIMPLEFLUID_EQMOM_TEST_REQUIRE_HELPERS"))
        EXPECT_GT(helper_calls, 0);

    fault = true;
    EXPECT_THROW((void) coupling.preview(dt), std::exception);
    EXPECT_EQ(sum(mesh, int(failures.load() > 0)), 1);
    same_state(problem.flow->state(), original);
    EXPECT_EQ(problem.flow->state().revision, original.revision);
    same_diagnostics(coupling.diagnostics(), diagnostics);
    check_trial(retained);
    const auto event_calls = evaluations.load();
    coupling.commit(retained);
    same_state(problem.flow->state(), reference.state());
    same_diagnostics(coupling.diagnostics(), reference.diagnostics());
    coupling.restore(checkpoint);
    same_state(problem.flow->state(), original);
    EXPECT_EQ(evaluations.load(), event_calls);

    fault = false;
    check_trial(coupling.preview(dt));
}

TEST_F(LowMachEqmomNodePreview, AllActiveOwnersPreserveNativeTrialDuringReclamation)
{
    Problem problem(grid({0., 1., 2., 3., 4.}, {0., 1., 2., 3., 4.}), seed);
    problem.initialize();
    const auto& mesh = *problem.mesh;
    EXPECT_EQ(sum(mesh, int(mesh.num_owned_cells() > 0)), ranks());
    ScopedSetting reference_mode(mode, "off");
    Probe probe;
    Coupler coupling(problem.flow, probe.controls(problem, Execution::DetachedThreadSafe));
    const auto reference = coupling.preview(dt);
    EXPECT_EQ(probe.helpers.load(), 0);

    // At one initial lane per rank, a helper evaluation requires a returned core.
    const bool delayed = mesh.owned_cell_map()->getComm()->getRank() == std::min(2, ranks() - 1);
    ScopedSetting cap("SIMPLEFLUID_EQMOM_NODE_CORE_CAP", std::to_string(ranks()).c_str());
    for (const auto* policy : {"sleep", "threads"})
    {
        SCOPED_TRACE(policy);
        ScopedSetting execution(mode, policy);
        probe.helpers = 0;
        probe.delay_pending = delayed && ranks() > 1;
        const auto candidate = coupling.preview(dt);
        same_trial(candidate, reference);
        EXPECT_FALSE(probe.delay_pending.load());
        EXPECT_EQ(probe.misplaced.load(), 0);
        if (std::string_view(policy) == "sleep" || ranks() == 1)
            EXPECT_EQ(probe.helpers.load(), 0);
        else if (delayed && std::getenv("SIMPLEFLUID_EQMOM_TEST_REQUIRE_HELPERS") &&
                 !std::getenv("SIMPLEFLUID_EQMOM_NODE_DISABLE_FUTEX"))
            EXPECT_GT(probe.helpers.load(), 0);
    }
}

TEST_F(LowMachEqmomNodePreview, OwnerOnlyEventsAndUnavailableGrantsStayOnOwner)
{
    for (const auto execution : {Execution::OwnerOnly, Execution::DetachedThreadSafe})
    {
        SCOPED_TRACE(static_cast<int>(execution));
        Problem problem(grid({0., 1.}, {0., 1., 2.}), seed);
        problem.initialize();
        ScopedSetting reference_mode(mode, "off");
        Probe probe;
        // In MPI the active owner opts in. Empty owners must still veto detached execution.
        const auto local = ranks() > 1 && problem.mesh->num_owned_cells() ? Execution::DetachedThreadSafe : execution;
        Coupler coupling(problem.flow, probe.controls(problem, local));
        const auto reference = coupling.preview(dt);
        ScopedSetting threads(mode, "threads");
        std::optional<ScopedSetting> unavailable;
        if (execution == Execution::DetachedThreadSafe)
            unavailable.emplace("SIMPLEFLUID_EQMOM_NODE_CPUS", "1048575");
        probe.evaluations = 0;
        const auto candidate = coupling.preview(dt);
        EXPECT_GT(sum(*problem.mesh, probe.evaluations.load()), 0);
        EXPECT_EQ(probe.helpers.load(), 0);
        EXPECT_EQ(probe.misplaced.load(), 0);
        same_trial(candidate, reference);
    }
}

TEST_F(LowMachEqmomNodePreview, VacantFamiliesKeepValidationAndAdmitBirths)
{
    Problem problem(
        grid({0., 1.}, {0., 1., 2.}), [](Vector) { return Seed{.liquid_moles = .5, .dissolved_moles = .25}; });
    problem.initialize();
    const auto original = problem.flow->state();
    bool invalid = false, birth = false;
    std::optional<double> equilibrium;
    Coupler coupling(problem.flow,
        problem.reacting(
            [&](const MixtureEqmomContext& ctx)
            {
                EqmomEventBatch batch;
                if (invalid && ctx.owned_cell == 1)
                    batch.disappearance.emplace(); // No rate or support bounds, even an empty donor must reject.
                else if (birth)
                {
                    batch.birth_atoms.push_back({2., .5, EqmomPhaseExchange::Dissolved});
                    if (equilibrium)
                    {
                        batch.birth_equilibrium_mol_per_m3 = equilibrium;
                        batch.lower_outlet = EqmomPhaseExchange::Dissolved;
                        // The adapter must replace this volume with the rate-state liquid volume, .75/16.
                        batch.film = EqmomImplicitFilm{dissolved_species, 1.,
                            [](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{0., 0., 0.}; }};
                    }
                }
                return batch;
            },
            Execution::DetachedThreadSafe));
    ScopedSetting threads(mode, "threads");
    invalid = true;
    EXPECT_THROW((void) coupling.preview(dt), std::exception);
    same_state(problem.flow->state(), original);
    invalid = false;
    struct BirthCase
    {
        bool offered;
        std::optional<double> threshold;
        double count;
    };
    const std::array cases{BirthCase{false, std::nullopt, 0.}, BirthCase{true, std::nullopt, .25},
        BirthCase{true, 4., .125}, BirthCase{true, 8., 0.}};
    for (const auto& test : cases)
    {
        birth = test.offered;
        equilibrium = test.threshold;
        const auto candidate = coupling.preview(dt);
        ScopedSetting off(mode, "off");
        const auto reference = coupling.preview(dt);
        same_state(candidate.state(), reference.state());
        same_diagnostics(candidate.diagnostics(), reference.diagnostics());
        const auto& receipt = *candidate.eqmom_source_receipt();
        const auto& expected = *reference.eqmom_source_receipt();
        same_bits(receipt.final_moles, expected.final_moles);
        for (std::size_t c = 0; c < receipt.cells.size(); ++c)
        {
            const auto& source = receipt.cells[c].at(bubble_phase).value();
            EXPECT_EQ(source.predecessor.population.number, 0.);
            // All masses, volumes and rate products in this fixture are dyadic.
            EXPECT_EQ(source.successor.population.number, test.count);
            EXPECT_EQ(source.successor.moles[1], .5 * test.count);
            EXPECT_EQ(receipt.final_moles[c][liquid_phase][1], .25 - .5 * test.count);
            ASSERT_EQ(source.replay.size(), 1u);
            const auto& allocations = source.replay.front()->allocations;
            if (test.count == 0.)
                EXPECT_TRUE(allocations.empty());
            else
            {
                ASSERT_EQ(allocations.size(), 1u);
                const auto& expected_allocations = expected.cells[c].at(bubble_phase)->replay.front()->allocations;
                ASSERT_EQ(expected_allocations.size(), 1u);
                EXPECT_EQ(allocations.front().kind, EqmomAllocationKind::Birth);
                same_bits(allocations.front().count, expected_allocations.front().count);
            }
        }
    }
}

TEST_F(LowMachEqmomNodePreview, CollectiveFailuresPreserveRetainedTrialAndPermitRetry)
{
    Problem problem(grid({0., 1., 2.}, {0., 1., 2.}), seed);
    problem.initialize();
    const auto& mesh = *problem.mesh;
    EXPECT_EQ(sum(mesh, int(!mesh.num_owned_cells())), std::max(0, ranks() - 2));
    ScopedSetting reference_mode(mode, "off");
    Probe probe;
    Coupler coupling(problem.flow, probe.controls(problem, Execution::DetachedThreadSafe));
    const auto original = problem.flow->state();
    const auto diagnostics = coupling.diagnostics();
    const auto checkpoint = coupling.checkpoint();
    const auto reference = coupling.preview(dt);
    ScopedSetting portable("SIMPLEFLUID_EQMOM_NODE_DISABLE_FUTEX", "1");
    ScopedSetting threads(mode, "threads");
    const auto retained = coupling.preview(dt);
    same_trial(retained, reference);

#ifdef HAVE_TEUCHOS_MPI
    {
        const bool root = Tpetra::getDefaultComm()->getRank() == 0;
        ScopedSetting inconsistent(mode, ranks() == 1 ? "invalid" : root ? "off" : "threads");
        EXPECT_THROW((void) coupling.preview(dt), std::exception);
    }
#endif
    for (const auto fault : {Probe::Failure::Prepare, Probe::Failure::Integrate})
    {
        SCOPED_TRACE(static_cast<int>(fault));
        probe.failure = fault;
        probe.failures = 0;
        EXPECT_THROW((void) coupling.preview(dt), std::exception);
        EXPECT_EQ(sum(mesh, int(probe.failures.load() > 0)), 1);
        same_state(problem.flow->state(), original);
        EXPECT_EQ(problem.flow->state().revision, original.revision);
        same_diagnostics(coupling.diagnostics(), diagnostics);
        same_trial(retained, reference);
    }
    const auto preparations = probe.preparations.load(), evaluations = probe.evaluations.load();
    coupling.commit(retained);
    same_state(problem.flow->state(), reference.state());
    same_diagnostics(coupling.diagnostics(), reference.diagnostics());
    coupling.restore(checkpoint);
    same_state(problem.flow->state(), original);
    EXPECT_EQ(probe.preparations.load(), preparations);
    EXPECT_EQ(probe.evaluations.load(), evaluations);
    probe.failure = Probe::Failure::None;
    same_trial(coupling.preview(dt), reference);
    EXPECT_EQ(probe.misplaced.load(), 0);
}

TEST_F(LowMachEqmomNodePreview, LowestOwnedCellWinsAcrossPreparationIntegrationAndPublication)
{
    // One owner with a successful prefix, two competing failures and a trailing cell.
    Problem problem(grid({0., 1.}, {0., 1., 2., 3., 4.}), [](Vector) { return Seed{{{.5, .5}}, {}, {}, .5, .25}; });
    problem.initialize();
    const auto original = problem.flow->state();
    const auto owns_cells = !original.cells.empty();
    EXPECT_EQ(sum(*problem.mesh, int(owns_cells)), 1);

    enum Fault
    {
        None,
        Prepare,
        Integrate,
        Publish
    };
    Fault earlier = None, later = None;
    std::atomic<int> event_failures{};
    auto controls = problem.reacting(
        [&](const MixtureEqmomContext& ctx)
        {
            const auto cell = ctx.owned_cell;
            const auto fault = cell == 1 ? earlier : cell == 2 ? later : None;
            if (fault == Prepare)
                throw std::domain_error("prepare cell " + std::to_string(cell));
            EqmomEventBatch batch;
            if (fault == Publish)
                batch.birth_atoms.push_back({.5 / dt, .5, EqmomPhaseExchange::Dissolved});
            else
                batch.disappearance = EqmomDisappearanceLaw{[cell, fault, &event_failures](double, std::uint32_t)
                    {
                        if (fault == Integrate)
                        {
                            ++event_failures;
                            if (cell == 1)
                                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                            throw std::domain_error("integrate cell " + std::to_string(cell));
                        }
                        return decay;
                    },
                    {decay, decay}, EqmomPhaseExchange::Dissolved};
            return batch;
        },
        Execution::DetachedThreadSafe);
    controls.source_identity = "tiny dissolved withdrawal";
    controls.source = [&](const CoupledReactionContext& ctx, double)
    {
        ReactionSourceInput input;
        if (earlier == Publish && ctx.owned_cell == 1)
        {
            // The .25 mol stock still rounds to .25 after this withdrawal. Only publication checks
            // the full .25 mol birth against the compensated post-chemistry donor.
            constexpr double amount = -0x1p-60;
            input.externalTransfers.push_back({"withdrawal", dissolved_species, SpeciesPhase::Dissolved, amount, amount,
                amount * reference_energy, {}, {}});
        }
        return input;
    };
    ScopedSetting baseline(mode, "off");
    Coupler coupling(problem.flow, controls);
    const auto reference = coupling.preview(dt);
    ScopedSetting threads(mode, "threads");
    const auto retained = coupling.preview(dt);
    for (const auto [first, second] : {std::pair{Prepare, Prepare}, std::pair{Integrate, Integrate},
             std::pair{Integrate, Prepare}, std::pair{Publish, Integrate}, std::pair{Publish, Prepare}})
    {
        earlier = first;
        later = second;
        SCOPED_TRACE(testing::Message() << "first=" << first << " second=" << second);
        std::string serial;
        for (const auto* policy : {"off", "sleep", "threads"})
        {
            SCOPED_TRACE(policy);
            ScopedSetting execution(mode, policy);
            event_failures = 0;
            std::string error;
            try
            {
                (void) coupling.preview(dt);
            }
            catch (const std::exception& failure)
            {
                error = failure.what();
            }
            EXPECT_FALSE(error.empty());
            if (owns_cells)
            {
                if (std::string_view(policy) == "off")
                {
                    serial = error;
                    const auto* expected = earlier == Prepare ? "prepare cell 1"
                                           : earlier == Integrate
                                               ? "integrate cell 1"
                                               : "EQMOM source overdraws its actual raw material donor.";
                    EXPECT_NE(serial.find(expected), std::string::npos) << serial;
                }
                else
                {
                    EXPECT_EQ(error, serial);
#ifdef HAVE_TEUCHOS_MPI
                    if (first == Integrate && second == Integrate)
                        EXPECT_EQ(event_failures.load(), 2);
#endif
                }
            }
            same_state(problem.flow->state(), original);
            EXPECT_EQ(problem.flow->state().revision, original.revision);
            same_state(retained.state(), reference.state());
            same_diagnostics(retained.diagnostics(), reference.diagnostics());
        }
    }
    coupling.commit(retained);
    same_state(problem.flow->state(), reference.state());
    same_diagnostics(coupling.diagnostics(), reference.diagnostics());
}
} // namespace
} // namespace SimpleFluid::Reacting
