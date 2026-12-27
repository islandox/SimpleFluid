/** @file EqmomPopulationEventWork.hh
 * @brief Private EQMOM source work, frozen closures, and stage interfaces.
 */
#pragma once

#include "MoM/EqmomCharacteristics.hh"
#include "MoM/EqmomJoinTransfers.hh"
#include "MoM/EqmomPopulationEvents.hh"
#include "MoM/details/EqmomOverlap.hh"
#include "MoM/details/EqmomPopulationStepper.hh"
#include "MoM/quadratures/EqmomSourceMeasure.hh"
#include "utils/CompensatedSum.hh"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace SimpleFluid::Reacting::eqmom_source_detail
{
// Copied out of a certified routed signature. The schema owns a unique
// spec for each label. The cache is local to the corresponding film trial.
struct FilmReceiver
{
    const EqmomSegmentSpec* spec = nullptr;
    double mass = 0., local = 0.;

    double coordinate(const EqmomSegmentCoordinate& mapping, const EqmomMassAbscissa& finish) const
    {
        if (spec == &mapping.specification() &&
            std::bit_cast<std::uint64_t>(mass) == std::bit_cast<std::uint64_t>(finish.kg()))
            return local;
        return mapping.physical_mass_kg_to_local(finish);
    }
};

// One donor displacement within a single dissolved trial. Geometry is
// independent of the lifted count and the frozen retention decision.
struct FilmGeometry
{
    EqmomMassAbscissa start, finish;
    mutable const EqmomSegmentSpec* receiver = nullptr;
    mutable double local = 0.;
    FilmGeometry(double before, double after) : start(before), finish(std::max(0., after)) {}

    FilmReceiver certified_receiver() const { return {receiver, finish.kg(), local}; }

    double coordinate(const EqmomSegmentCoordinate& mapping) const
    {
        // The immutable schema owns one distinct spec per segment. Preserve
        // the first (retention) receiver even when the donor is visited first.
        if (receiver == &mapping.specification())
            return local;
        const double y = mapping.physical_mass_kg_to_local(finish);
        if (!receiver)
        {
            local = y;
            receiver = &mapping.specification();
        }
        return y;
    }
};

// One smooth join, one donor direction, across all continuous and atomic primaries.
struct SIMPLEFLUID_EQUATIONS_LOCAL FilmTransfer
{
    eqmom_join_detail::TransferSum mass_bound;
    std::array<eqmom_join_detail::TransferSum, 5> moments;
    std::size_t width = 0;
    bool occupied_exit = false;

    void add(const EqmomPopulationSchema& schema, const EqmomOverlap& overlap, std::size_t donor, double before,
        double after, double weight, bool atom = false);
    void add(const EqmomPopulationSchema& schema, const EqmomOverlap& overlap, std::size_t donor,
        const FilmGeometry& geometry, double weight, bool atom = false);
    [[nodiscard]] bool retain(double floor = 0.) const;
};
} // namespace SimpleFluid::Reacting::eqmom_source_detail

namespace SimpleFluid::Reacting::eqmom_event_detail
{
using eqmom_source_detail::BoussinesqSourceReceipts;
using Sum = detail::CompensatedSum<double>;
// Restrictions and affine polynomials are in raw powers, even for a three-slot cubic segment.
using RawMoments = std::array<double, 5>;
inline std::size_t raw_width(const EqmomPopulationSchema& schema, std::size_t r)
{
    return schema.segment_is_cubic_beta1(r) ? 4 : schema.moment_width(r);
}

// Family-sized accumulators use each recipient's native basis at its schema offset.
using MomentSums = std::vector<Sum>;
using Measure = eqmom_source_detail::MeasureNode;
using Cuts = std::vector<double>;

inline constexpr double roundoff = 4096 * std::numeric_limits<double>::epsilon();

struct SIMPLEFLUID_EQUATIONS_LOCAL Failure
{
    EqmomEventStatus status;
    std::string message;
    std::optional<EqmomDonorShortfall> shortfall{};
};

struct Frozen
{
    const std::vector<double>& moles;
    const EqmomExpandedMoments& moments;
    const EqmomFamilyInversion& inversion;
    const EqmomQuadratureRule& rule;
    double scaled_mass, number;
};

struct SIMPLEFLUID_EQUATIONS_LOCAL ClosureProof
{
    std::uint64_t fingerprint = 0;
    EqmomPopulationState population;
    std::vector<double> moles;
    double scaled_mass = 0;
    EqmomFamilyInversion inversion;
    std::optional<EqmomQuadratureRule> thermal_anchor = std::nullopt;

    [[nodiscard]] bool matches(
        const EqmomPopulationSchema& schema, const EqmomPopulationState& state, std::span<const double> stocks) const;
};

struct SIMPLEFLUID_EQUATIONS_LOCAL ClosureView
{
    const ClosureProof* proof = nullptr;
    const EqmomExpandedMoments* moments = nullptr;
    const EqmomQuadratureRule* rule = nullptr;

    [[nodiscard]] Frozen frozen() const;
};

// Owned by one immutable predecessor. Component identity binds all primary
// parameters, and the schema and segment bind the kernel and kg transform.
// Only final positive rules are shared. Raw adaptive decisions stay solve-local.
struct SIMPLEFLUID_EQUATIONS_LOCAL FilmRules
{
    enum class Role
    {
        Standard,
        Speculative,
        AdaptedRetention
    };
    struct Key
    {
        const EqmomPopulationSchema* schema;
        const EqmomPrimaryComponent* component;
        std::size_t segment;
        std::uint64_t lo, hi, support_lo, support_hi, tolerance, floor;
        unsigned depth, remaining;
        int rounding;
        bool mapped_lower, mapped_upper;
        eqmom_source_detail::PositiveRulePolicy policy;
        eqmom_source_detail::WheelerMode wheeler = eqmom_source_detail::WheelerMode::Off;
        std::uint16_t rule_version = 5;
        bool k15 = false;
        Role role = Role::Standard;

        bool operator==(const Key&) const = default;

        // A Wheeler probe may reuse either outcome of that exact request.
        // Ordinary replay must never see a speculative result.
        bool matches(const Key& request) const
        {
            if (role != Role::Speculative)
                return *this == request;
            if (request.role != Role::Standard || request.wheeler == eqmom_source_detail::WheelerMode::Off)
                return false;
            auto probe = request;
            probe.role = Role::Speculative;
            return *this == probe;
        }
    };
    struct Entry
    {
        Key key;
        std::vector<Measure> nodes;
        std::size_t solve, revision;
    };
    static constexpr std::size_t max_entries = 96, max_nodes = 4096;
    std::vector<Entry> entries;
    // Separate, bounded pool. Speculation must not evict or promote standard entries.
    struct Parent
    {
        Key key;
        std::vector<Measure> nodes;
    };
    static constexpr std::size_t max_parents = 64;
    std::vector<Parent> parents;
    std::size_t next_parent = 0;
    std::size_t nodes = 0, hits = 0, solves = 0;
    // Reserve at most a quarter of each budget for immutable restrictions
    // with demonstrated reuse. The remaining entries rotate as cuts move.
    std::size_t protected_entries = 0, protected_nodes = 0;

    std::span<const Measure> reuse(Entry& entry)
    {
        if (!entry.solve &&
            (entry.key.lo == entry.key.support_lo || entry.key.hi == entry.key.support_hi ||
                entry.key.policy == eqmom_source_detail::PositiveRulePolicy::Legacy) &&
            &entry >= entries.data() + protected_entries && protected_entries < max_entries / 4 &&
            entry.nodes.capacity() <= max_nodes / 4 - protected_nodes)
        {
            protected_nodes += entry.nodes.capacity();
            auto& slot = entries[protected_entries++];
            if (&entry != &slot)
                std::swap(entry, slot);
            return slot.nodes;
        }
        return entry.nodes;
    }
};

struct SIMPLEFLUID_EQUATIONS_LOCAL CohortAtom
{
    std::size_t segment;
    double mass_kg, weight;
    bool operator==(const CohortAtom&) const = default;
};

struct SIMPLEFLUID_EQUATIONS_LOCAL WindowMeasure
{
    EqmomExpandedMoments base;
    std::vector<CohortAtom> atoms;
    // A fresh kernel with directly represented band probability needs
    // continuous preimage certification on its first moving film stage.
    struct BandBirth
    {
        std::size_t first, size;
        EqmomPrimaryComponent component;
    };
    std::vector<BandBirth> bands{};
};

struct SIMPLEFLUID_EQUATIONS_LOCAL CohortCache
{
    struct Key
    {
        std::uint64_t fingerprint;
        std::size_t segment;
        std::uint64_t mean, width;
        bool operator==(const Key&) const = default;
    };
    struct Entry
    {
        Key key;
        std::vector<Measure> nodes;
    };
    std::vector<Entry> entries;
    std::vector<std::size_t> order, links;
    std::vector<CohortAtom> scratch;
};

struct SIMPLEFLUID_EQUATIONS_LOCAL TrialMeasure
{
    const WindowMeasure* start = nullptr;
    WindowMeasure* end = nullptr;
    CohortCache* cache = nullptr;
    bool fixed_law = false;
    bool subdivided = false;
};

struct SIMPLEFLUID_EQUATIONS_LOCAL BaseClosure
{
    const WindowMeasure* owner;
    EqmomFamilyInversion inversion;
    EqmomQuadratureRule rule;
    FilmRules rules{};
};

struct SIMPLEFLUID_EQUATIONS_LOCAL ClosureStorage
{
    ClosureProof proof;
    EqmomExpandedMoments moments;
    EqmomQuadratureRule rule;
    FilmRules film_rules{};
    std::optional<BaseClosure> base{};

    [[nodiscard]] ClosureView view() const;
};

struct SIMPLEFLUID_EQUATIONS_LOCAL Stocks
{
    MomentSums debit, credit, reserved_debit;

    explicit Stocks(std::size_t n);

    void add(std::size_t s, double amount, bool reserve = true);
};

struct SIMPLEFLUID_EQUATIONS_LOCAL CompactStepReceipts
{
    std::array<BoussinesqSourceReceipts::Exchange, 3> grouped_exchanges{};
    std::vector<BoussinesqSourceReceipts::Exchange> exchanges;
    std::vector<double> lower_exits;
    bool reduced = false, dissolved_counterparts = true;
    std::size_t collision_steps = 0, reduced_collisions = 0;

    void append_to(BoussinesqSourceReceipts& result, Sum& lower_exits_total) const;
};

// Integrated moles in one trial. A zero maximum leaves the film solver unchanged.
struct SIMPLEFLUID_EQUATIONS_LOCAL BirthBudget
{
    double maximum = 0, threshold_increment = 0, debit = 0, endpoint = 0;

    // True only when the threshold evaluation itself solves the inclusion.
    bool select(double available_at_threshold);
};

struct SIMPLEFLUID_EQUATIONS_LOCAL SourceWork
{
    const EqmomPopulationSchema& schema;
    const EqmomEventBatch& batch;
    const EqmomSourceControls& controls;
    const Frozen& pre;
    FilmRules* predecessor_rules = nullptr;
    eqmom_source_detail::PositiveRulePolicy routed_policy = eqmom_source_detail::PositiveRulePolicy::KernelAdapted;
    eqmom_source_detail::PanelStatistics* panel_stats = nullptr;
    std::optional<eqmom_source_detail::EqmomOverlap> overlap;
    const int overlap_rounding;
    MomentSums endpoint, consumed, created, expected_pairs, actual_pairs;
    Stocks family, dissolved, bulk;
    MomentSums external;
    MomentSums forward, backward;
    std::vector<eqmom_join_detail::TransferSum> forward_kg, backward_kg, net_kg;
    BirthBudget budget;
    Sum born, coalesced, broken, disappeared, outlet;
    bool retain_replay, exact_film_identity = false;
    CompactStepReceipts* compact;
    double coalescence_bound = 0.;
    std::vector<std::vector<double>> coalescence_pair_bounds;
    std::vector<Sum> coalescence_pair_fractions;
    // Upper triangle in secondary point order, local to one frozen Euler evaluation.
    mutable std::vector<double> secondary_rates;
    int rate_rounding = -1;
    EqmomSubstepReplayRecord record;
    std::vector<double> material_packet;
    TrialMeasure measure{};
    const BaseClosure* base = nullptr;
    std::size_t base_points = 0;
    bool reduced = false;
    // Only a fixed secondary collision carrying newborns needs the
    // stationary fractions for a positive decomposition of its endpoint.
    std::optional<std::vector<double>> stationary_fractions;

    SourceWork(const EqmomPopulationSchema& s, const EqmomEventBatch& b, const EqmomSourceControls& c, const Frozen& f,
        bool replay, CompactStepReceipts* receipts, const std::optional<EqmomQuadratureRule>& thermal_anchor);
    void exchange(
        std::span<const double> packet, const EqmomTransferCounterpart& counterpart, bool reserve_family = true);
    void receipt(EqmomFrozenAllocationReceipt allocation, const EqmomTransferCounterpart* counterpart = nullptr,
        std::span<const double> packet = {}, bool grouped = false);
    void material(EqmomFrozenAllocationReceipt allocation, const EqmomTransferCounterpart& counterpart,
        double scaled_mass_change, std::span<const double> supplied = {}, bool reserve_family = true);
    void reserve_original_material(double scaled_mass);
    void retain(std::size_t segment, double local, double count);
    void debit(std::size_t segment, double local, double count);
    void add_pair_donor(MomentSums& stock, std::size_t segment, double local, double count);
    void produce(std::size_t segment, double local, double count);
    void product_destination(std::size_t segment, double mass, double count);
    void terminal(EqmomCharacteristicDetail::Terminal terminal, double mass, double count,
        std::optional<std::size_t> donor, bool reserve_family = true);
    void product(double mass, double count, std::size_t donor, bool reserve_family = true);
    EqmomCharacteristicDetail::Characteristic trace(std::size_t r, double mass) const;
};

class SIMPLEFLUID_EQUATIONS_LOCAL FilmCoefficientReuse;

struct SIMPLEFLUID_EQUATIONS_LOCAL TrialStorage
{
    bool replay = true;
    CompactStepReceipts* compact = nullptr;
    std::optional<ClosureStorage>* shared = nullptr;
    ClosureView borrowed{};
    ClosureProof* successor = nullptr;
    FilmCoefficientReuse* film_reuse = nullptr;
    eqmom_source_detail::NativeMaterialSteps* material = nullptr;
    eqmom_source_detail::PositiveRulePolicy routed_policy = eqmom_source_detail::PositiveRulePolicy::KernelAdapted;
    eqmom_source_detail::PanelStatistics* panel_stats = nullptr;
    TrialMeasure measure{};
};

SIMPLEFLUID_EQUATIONS_LOCAL bool cohort_stage(
    const EqmomPopulationSchema& schema, const EqmomEventBatch& batch, bool occupied);
SIMPLEFLUID_EQUATIONS_LOCAL void emit_cohort(
    SourceWork& work, std::size_t r, const EqmomPrimaryComponent& component, const RawMoments& exact, double target);
SIMPLEFLUID_EQUATIONS_LOCAL void coalesce_cohorts(WindowMeasure& measure, CohortCache& cache);

SIMPLEFLUID_EQUATIONS_LOCAL void require(bool condition, EqmomEventStatus status, const char* message);
SIMPLEFLUID_EQUATIONS_LOCAL bool nonnegative(double value);
SIMPLEFLUID_EQUATIONS_LOCAL bool agrees(double a, double b, double tolerance, double scale = 0);
SIMPLEFLUID_EQUATIONS_LOCAL void add_product(Sum& sum, double a, double b);
SIMPLEFLUID_EQUATIONS_LOCAL void values(const MomentSums& sums, std::vector<double>& result);
SIMPLEFLUID_EQUATIONS_LOCAL std::vector<double> values(const MomentSums& sums);
SIMPLEFLUID_EQUATIONS_LOCAL double local_upper(const EqmomSegmentSpec& segment);
SIMPLEFLUID_EQUATIONS_LOCAL void add_atom(const eqmom_coordinate_detail::EqmomSegmentCoordinate& coordinate,
    std::span<Sum> block, double local, double count);
SIMPLEFLUID_EQUATIONS_LOCAL void add_atom(
    const EqmomPopulationSchema& schema, std::span<Sum> sums, std::size_t r, double y, double count);
SIMPLEFLUID_EQUATIONS_LOCAL void add_raw_moments(
    const EqmomPopulationSchema& schema, MomentSums& sums, std::size_t r, const RawMoments& block);
SIMPLEFLUID_EQUATIONS_LOCAL void sort_cuts(Cuts& cuts);
SIMPLEFLUID_EQUATIONS_LOCAL void cut(Cuts& cuts, double lower, double upper, double candidate);
SIMPLEFLUID_EQUATIONS_LOCAL std::vector<Measure> panel_rule(const EqmomPopulationSchema& schema, std::size_t r,
    const EqmomPrimaryComponent& component, double lower, double upper, bool atom, unsigned refinement = 0,
    bool cluster_upper = false);
SIMPLEFLUID_EQUATIONS_LOCAL bool same_signature(
    std::span<const double> old, std::span<const double> newer, double tolerance);
SIMPLEFLUID_EQUATIONS_LOCAL bool same_routed_signature(std::span<const double> coarse, std::span<const double> fine,
    double tolerance, std::size_t orders, double number, double mass_kg, int shift);
SIMPLEFLUID_EQUATIONS_LOCAL bool has_coalescence(const EqmomCoalescenceLaw& law);

SIMPLEFLUID_EQUATIONS_LOCAL void certify_support(SourceWork& work);
SIMPLEFLUID_EQUATIONS_LOCAL void integrate_donors(SourceWork& work);
SIMPLEFLUID_EQUATIONS_LOCAL void integrate_pairs(SourceWork& work);
SIMPLEFLUID_EQUATIONS_LOCAL double maximum_birth_debit(
    const EqmomPopulationSchema& schema, const EqmomEventBatch& batch, double molar_mass);
SIMPLEFLUID_EQUATIONS_LOCAL std::optional<EqmomPrimaryComponent> births(SourceWork& work, bool handoff);
SIMPLEFLUID_EQUATIONS_LOCAL void film(SourceWork& work, const CellSpeciesState& initial, FilmCoefficientReuse* reuse);

SIMPLEFLUID_EQUATIONS_LOCAL EqmomInterfaceReceipt crossing(
    const EqmomPopulationSchema& schema, std::size_t index, const Sum& f, const Sum& b);
SIMPLEFLUID_EQUATIONS_LOCAL EqmomInterfaceReceipt overlap_crossing(std::size_t index, double forward, double backward,
    double net, double forward_kg, double backward_kg, double net_scaled_kg);
SIMPLEFLUID_EQUATIONS_LOCAL EqmomPopulationAdvance finish(SourceWork& work, const CellSpeciesState& initial,
    const EqmomPopulationState& original, const EqmomBetaReductionPolicy* beta_reduction, bool reduce_resolved,
    ClosureProof* successor, const std::optional<EqmomPrimaryComponent>& newborn);
SIMPLEFLUID_EQUATIONS_LOCAL EqmomPopulationAdvance rejected(
    EqmomEventStatus status, std::string message, std::optional<EqmomDonorShortfall> shortfall = {});
SIMPLEFLUID_EQUATIONS_LOCAL EqmomPopulationAdvance advance_trial(const EqmomPopulationSchema& schema,
    const CellSpeciesState& species, const EqmomPopulationState& population, const EqmomEventBatch& batch,
    const EqmomSourceControls& controls, const EqmomBetaReductionPolicy* beta_reduction, bool reduce_resolved,
    const TrialStorage& trial);
} // namespace SimpleFluid::Reacting::eqmom_event_detail
