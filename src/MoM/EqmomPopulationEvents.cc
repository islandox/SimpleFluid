#include "MoM/EqmomPopulationEvents.hh"

#include "MoM/EqmomCharacteristics.hh"
#include "MoM/EqmomJoinTransfers.hh"
#include "MoM/quadratures/EqmomSourceMeasure.hh"
#include "MoM/quadratures/details/EqmomBetaReductionApply.hh"
#include "MoM/quadratures/details/EqmomCenteredInversion.hh"
#include "MoM/details/EqmomOverlap.hh"
#include "MoM/quadratures/details/EqmomPopulationPacking.hh"
#include "MoM/details/EqmomPopulationStepper.hh"
#include "MoM/details/EqmomSourceReceipts.hh"
#include "utils/CompensatedSum.hh"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <memory_resource>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace SimpleFluid::Reacting
{
namespace
{
using eqmom_coordinate_detail::EqmomSegmentCoordinate;
using eqmom_coordinate_detail::ScaledMass;
using eqmom_source_detail::BoussinesqSourceReceipts;
using eqmom_source_detail::EqmomOverlap;
using eqmom_source_detail::film_node_moles;
using eqmom_source_detail::FilmMaterial;
using eqmom_source_detail::OverlapOutlet;
using eqmom_source_detail::scaled_material;
namespace binary64 = detail::binary64;
using Sum = detail::CompensatedSum<double>;
using Block = std::array<double, 5>;
using MomentSums = std::vector<Sum>;
using Measure = eqmom_source_detail::MeasureNode;
using EqmomCharacteristicDetail::Characteristic;
using EqmomCharacteristicDetail::Terminal;
using enum EqmomEventStatus;

constexpr double roundoff = 4096 * std::numeric_limits<double>::epsilon();
constexpr double target_roundoff = 64 * std::numeric_limits<double>::epsilon();
constexpr unsigned max_admitted_panel_refinements = 8;

struct Failure
{
    EqmomEventStatus status;
    std::string message;
    std::optional<EqmomDonorShortfall> shortfall{};
};

void require(bool condition, EqmomEventStatus status, const char* message)
{
    if (!condition)
        throw Failure{status, message};
}

bool nonnegative(double value)
{
    return std::isfinite(value) && value >= 0;
}

bool agrees(double a, double b, double tolerance, double scale = 0)
{
    return std::isfinite(a) && std::isfinite(b) &&
           std::abs(a - b) <= tolerance * std::max({std::abs(a), std::abs(b), scale});
}

void add_product(Sum& sum, double a, double b)
{
    const double product = a * b;
    require(std::isfinite(product), IntegrationFailure, "Nonfinite EQMOM source product.");
    sum += product;
    sum += std::fma(a, b, -product);
}

std::vector<double> values(const MomentSums& sums)
{
    std::vector<double> result;
    result.reserve(sums.size());
    for (const auto& sum : sums)
    {
        require(std::isfinite(sum.value()), IntegrationFailure, "Nonfinite EQMOM source total.");
        result.push_back(sum.value());
    }
    return result;
}

double local_upper(const EqmomSegmentSpec& segment)
{
    return segment.kernel == EqmomKernelKind::Beta ? 1 : std::numeric_limits<double>::infinity();
}

void add_atom(const EqmomPopulationSchema& schema, std::span<Sum> sums, std::size_t r, double y, double count)
{
    auto block = sums.subspan(schema.moment_offset(r), schema.moment_width(r));
    auto term = ScaledMass::product({count});
    for (auto& moment : block)
    {
        const double amount = term.in_units(0);
        require(std::isfinite(amount), IntegrationFailure, "Nonfinite EQMOM source moment product.");
        term.append_to(moment, 0);
        term = term.times(y);
    }
}

void add_block(const EqmomPopulationSchema& schema, MomentSums& sums, std::size_t r, const Block& block)
{
    for (std::size_t k = 0; k < schema.moment_width(r); ++k)
        sums[schema.moment_offset(r) + k] += block[k];
}

SpeciesPhase exchange_phase(EqmomPhaseExchange phase)
{
    switch (phase)
    {
        case EqmomPhaseExchange::Dissolved:
            return SpeciesPhase::Dissolved;
        case EqmomPhaseExchange::BulkGas:
            return SpeciesPhase::Resolved;
    }
    throw Failure{InvalidInput, "Invalid EQMOM phase counterpart."};
}

struct Frozen
{
    const std::vector<double>& moles;
    const EqmomExpandedMoments& moments;
    const EqmomFamilyInversion& inversion;
    const EqmomQuadratureRule& rule;
    double scaled_mass, number;
};

struct ClosureProof
{
    std::uint64_t fingerprint = 0;
    EqmomPopulationState population;
    std::vector<double> moles;
    double scaled_mass = 0;
    EqmomFamilyInversion inversion;
    std::optional<EqmomQuadratureRule> thermal_anchor = std::nullopt;

    [[nodiscard]] bool matches(const EqmomPopulationSchema& schema, const EqmomPopulationState& state,
        std::span<const double> stocks) const
    {
        const auto same_bits = [](double a, double b)
        { return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b); };
        return fingerprint == schema.fingerprint() && same_bits(population.number, state.number) &&
               population.shape.omitted_count_segment == state.shape.omitted_count_segment &&
               population.shape.omitted_mass_moment_segment == state.shape.omitted_mass_moment_segment &&
               std::ranges::equal(population.shape.extra_scalars, state.shape.extra_scalars, same_bits) &&
               std::ranges::equal(moles, stocks, same_bits);
    }
};

struct ClosureView
{
    const ClosureProof* proof = nullptr;
    const EqmomExpandedMoments* moments = nullptr;
    const EqmomQuadratureRule* rule = nullptr;

    [[nodiscard]] Frozen frozen() const
    {
        return {proof->moles, *moments, proof->inversion, *rule, proof->scaled_mass, proof->population.number};
    }
};

struct ClosureStorage
{
    ClosureProof proof;
    EqmomExpandedMoments moments;
    EqmomQuadratureRule rule;

    [[nodiscard]] ClosureView view() const { return {&proof, &moments, &rule}; }
};

std::vector<double> native_stock(const EqmomPopulationSchema& schema, const CellSpeciesState& species)
{
    species.validate(schema.catalog());
    std::vector<double> moles;
    moles.reserve(schema.catalog().species().size());
    for (const auto& s : schema.catalog().species())
        moles.push_back(species.amount(schema.catalog(), s.id, SpeciesPhase::Dispersed, schema.population()));
    return moles;
}

ClosureStorage freeze(
    const EqmomPopulationSchema& schema, const EqmomPopulationState& state, std::vector<double> moles)
{
    const double scaled_mass = schema.scaled_mass(moles);
    auto moments = eqmom_unpack_moments(schema, state.number, moles, state.shape);
    auto inversion = invert_eqmom_moments(schema, moments);
    require(inversion.valid(), InvalidState, "EQMOM source predecessor inversion is inadmissible.");
    auto rule = build_eqmom_quadrature(schema, moments, inversion);
    return {{schema.fingerprint(), state, std::move(moles), scaled_mass, std::move(inversion)},
        std::move(moments), std::move(rule)};
}

struct Stocks
{
    MomentSums debit, credit, reserved_debit;

    explicit Stocks(std::size_t n) : debit(n), credit(n), reserved_debit(n) {}

    void add(std::size_t s, double amount, bool reserve = true)
    {
        if (amount > 0)
            credit[s] += amount;
        else
        {
            debit[s] += -amount;
            if (reserve)
                reserved_debit[s] += -amount;
        }
    }
};

struct CompactStepReceipts
{
    std::array<BoussinesqSourceReceipts::Exchange, 3> grouped_exchanges{};
    std::vector<BoussinesqSourceReceipts::Exchange> exchanges;
    std::vector<double> lower_exits;
    bool reduced = false, dissolved_counterparts = true;

    void append_to(BoussinesqSourceReceipts& result, Sum& lower_exits_total) const
    {
        for (const auto& exchange : grouped_exchanges)
            if (exchange.family_moles != 0)
                result.exchanges.push_back(exchange);
        result.exchanges.insert(result.exchanges.end(), exchanges.begin(), exchanges.end());
        for (const double count : lower_exits)
            lower_exits_total += count;
        ++result.substeps;
        result.reduced_substeps += reduced;
        result.dissolved_counterparts &= dissolved_counterparts;
    }
};

struct SourceWork
{
    const EqmomPopulationSchema& schema;
    const EqmomEventBatch& batch;
    const EqmomSourceControls& controls;
    const Frozen& pre;
    std::optional<EqmomOverlap> overlap;
    MomentSums endpoint, consumed, created, expected_pairs, actual_pairs;
    Stocks family, dissolved, bulk;
    MomentSums external;
    MomentSums forward, backward;
    std::vector<eqmom_join_detail::TransferSum> forward_kg, backward_kg, net_kg;
    Sum born, coalesced, broken, disappeared, outlet;
    bool retain_replay, exact_film_identity = false;
    CompactStepReceipts* compact;
    EqmomSubstepReplayRecord record;
    std::vector<double> material_packet;

    SourceWork(const EqmomPopulationSchema& s, const EqmomEventBatch& b, const EqmomSourceControls& c, const Frozen& f,
        bool replay, CompactStepReceipts* receipts, const std::optional<EqmomQuadratureRule>& thermal_anchor)
        : schema(s), batch(b), controls(c), pre(f),
          overlap(s.has_overlap() ? std::optional<EqmomOverlap>{std::in_place, s} : std::nullopt),
          endpoint(schema.total_moment_width()), consumed(endpoint.size()), created(endpoint.size()),
          expected_pairs(endpoint.size()), actual_pairs(endpoint.size()), family(f.moles.size()),
          dissolved(f.moles.size()), bulk(f.moles.size()), external(f.moles.size()),
          forward(schema.segments().size() - 1), backward(forward.size()), forward_kg(overlap ? forward.size() : 0),
          backward_kg(forward_kg.size()), net_kg(forward_kg.size()), retain_replay(replay), compact(receipts),
          material_packet(f.moles.size())
    {
        if (!retain_replay)
            return;
        record.family_fingerprint = schema.fingerprint();
        record.step_id = b.step_id;
        record.substep_id = b.substep_id;
        record.start_time_s = b.start_time_s;
        record.duration_s = b.duration_s;
        record.predecessor_samples = thermal_anchor ? thermal_anchor->points : f.rule.points;
        record.predecessor_moments = f.moments;
    }

    void exchange(
        std::span<const double> packet, const EqmomTransferCounterpart& counterpart, bool reserve_family = true)
    {
        Stocks* paired = nullptr;
        if (const auto* phase = std::get_if<EqmomPhaseExchange>(&counterpart))
            paired = exchange_phase(*phase) == SpeciesPhase::Dissolved ? &dissolved : &bulk;
        else
            require(!std::get<EqmomReservoirExchange>(counterpart).identity.empty(), InvalidInput,
                "EQMOM material exchange requires a named reservoir.");
        for (std::size_t i = 0; i < family.debit.size(); ++i)
        {
            const double moles = packet[i];
            family.add(i, moles, reserve_family);
            if (paired)
                paired->add(i, -moles);
            else
                external[i] += moles;
        }
    }

    void receipt(EqmomFrozenAllocationReceipt allocation, const EqmomTransferCounterpart* counterpart = nullptr,
        std::span<const double> packet = {}, bool grouped = false)
    {
        if (retain_replay)
        {
            if (counterpart)
                allocation.counterpart = *counterpart;
            if (!packet.empty())
                allocation.family_mole_change.assign(packet.begin(), packet.end());
            record.allocations.push_back(std::move(allocation));
            return;
        }
        if (!compact)
            return;
        if (allocation.kind == EqmomAllocationKind::LowerOutlet)
            compact->lower_exits.push_back(allocation.count);
        if (grouped)
            return;
        const auto* phase = counterpart ? std::get_if<EqmomPhaseExchange>(counterpart) : nullptr;
        for (std::size_t s = 0; s < packet.size(); ++s)
        {
            if (packet[s] == 0)
                continue;
            compact->dissolved_counterparts &= phase && *phase == EqmomPhaseExchange::Dissolved;
            compact->exchanges.push_back({s, packet[s]});
        }
    }

    void material(EqmomFrozenAllocationReceipt allocation, const EqmomTransferCounterpart& counterpart,
        double scaled_mass_change, std::span<const double> supplied = {}, bool reserve_family = true)
    {
        if (supplied.empty())
        {
            eqmom_coordinate_detail::species_moles(schema, scaled_mass_change, material_packet);
            supplied = material_packet;
        }
        exchange(supplied, counterpart, reserve_family);
        receipt(std::move(allocation), &counterpart, supplied);
    }

    void reserve_original_material(double scaled_mass)
    {
        eqmom_coordinate_detail::species_moles(schema, scaled_mass, material_packet);
        for (std::size_t i = 0; i < material_packet.size(); ++i)
            family.reserved_debit[i] += material_packet[i];
    }

    void retain(std::size_t segment, double local, double count) { add_atom(schema, endpoint, segment, local, count); }

    void debit(std::size_t segment, double local, double count) { add_atom(schema, consumed, segment, local, count); }

    void produce(std::size_t segment, double local, double count)
    {
        add_atom(schema, endpoint, segment, local, count);
        add_atom(schema, created, segment, local, count);
    }

    void product_destination(std::size_t segment, double mass, double count)
    {
        if (overlap && retain_replay)
            receipt({EqmomAllocationKind::ProductDestination, count, {}, segment, 0, 0, mass});
    }

    void terminal(
        Terminal terminal, double mass, double count, std::optional<std::size_t> donor, bool reserve_family = true)
    {
        outlet += count;
        const bool lower = terminal == Terminal::Lower;
        EqmomFrozenAllocationReceipt allocation{
            lower ? EqmomAllocationKind::LowerOutlet : EqmomAllocationKind::UpperOutlet, count, donor, {}, mass};
        if (lower && !(mass > 0))
        {
            receipt(std::move(allocation));
            return;
        }
        const auto& handler = lower ? batch.lower_outlet : batch.upper_outlet;
        require(handler.has_value(), MissingBoundaryOutlet, "EQMOM terminal material has no declared counterpart.");
        material(std::move(allocation), *handler, -scaled_material(schema, count, mass), {}, reserve_family);
    }

    void product(double mass, double count, std::size_t donor, bool reserve_family = true)
    {
        require(std::isfinite(mass) && mass > 0, SupportViolation,
            "EQMOM source product mass must be positive and finite.");
        if (overlap)
        {
            const auto route = overlap->product(mass, count);
            route.for_each(
                [&](std::size_t target, double weight)
                {
                    produce(target, EqmomSegmentCoordinate{schema, target}.physical_mass_kg_to_local(mass), weight);
                    product_destination(target, mass, weight);
                });
            if (route.outlet != OverlapOutlet::None)
                terminal(route.outlet == OverlapOutlet::Lower ? Terminal::Lower : Terminal::Upper, mass, count, donor,
                    reserve_family);
        }
        else if (const auto r = schema.owning_segment(mass))
            produce(*r, EqmomSegmentCoordinate{schema, *r}.physical_mass_kg_to_local(mass), count);
        else
            terminal(mass < schema.segments().front().lower_mass_kg ? Terminal::Lower : Terminal::Upper, mass, count,
                donor, reserve_family);
    }

    Characteristic trace(std::size_t r, double mass) const
    {
        return EqmomCharacteristicDetail::trace(schema, *batch.growth, r, mass, batch.start_time_s, batch.duration_s,
            controls.integration_relative_tolerance / 16);
    }
};

using Cuts = std::vector<double>;

template<class Action> void for_each_join(std::size_t donor, std::size_t recipient, Action action)
{
    for (std::size_t join = std::min(donor, recipient); join < std::max(donor, recipient); ++join)
        action(join, donor < recipient);
}

template<class Action> void for_each_support_edge(const EqmomPopulationSchema& schema, Action action)
{
    const auto segments = schema.segments();
    for (const auto& s : segments)
        action(s.lower_mass_kg);
    if (schema.has_overlap())
        for (const auto& s : segments.first(segments.size() - 1))
            action(s.upper_mass_kg);
    action(segments.back().upper_mass_kg);
}

void sort_cuts(Cuts& cuts)
{
    std::ranges::sort(cuts);
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
}

void cut(Cuts& cuts, double lower, double upper, double candidate)
{
    if (lower < candidate && candidate < upper)
        cuts.push_back(candidate);
}

constexpr std::uint64_t film_boundary_snap_ulps = 32;

bool within_boundary_ulps(double candidate, double boundary) noexcept
{
    if (!(std::isfinite(candidate) && std::isfinite(boundary) && candidate >= 0 && boundary >= 0))
        return false;
    const auto a = std::bit_cast<std::uint64_t>(candidate + 0.);
    const auto b = std::bit_cast<std::uint64_t>(boundary + 0.);
    return (a > b ? a - b : b - a) < film_boundary_snap_ulps;
}

double snap_film_boundary(double lower, double upper, double candidate) noexcept
{
    if (within_boundary_ulps(candidate, lower))
        return lower;
    if (within_boundary_ulps(candidate, upper))
        return upper;
    return candidate;
}

void film_cut(Cuts& cuts, double lower, double upper, double candidate)
{
    cut(cuts, lower, upper, snap_film_boundary(lower, upper, candidate));
}

template<class Action>
void panels(EqmomKernelKind kind, const EqmomPrimaryComponent& component, Cuts cuts, Action action)
{
    if (!(component.width > 0))
    {
        action(component.local_mean, component.local_mean, true);
        return;
    }
    cuts.push_back(0);
    cuts.push_back(kind == EqmomKernelKind::Beta ? 1 : std::numeric_limits<double>::infinity());
    sort_cuts(cuts);
    for (std::size_t k = 1; k < cuts.size(); ++k)
        action(cuts[k - 1], cuts[k], false);
}

std::vector<Measure> panel_rule(const EqmomPopulationSchema& schema, std::size_t r,
    const EqmomPrimaryComponent& component, double lower, double upper, bool atom, unsigned refinement = 0,
    bool cluster_upper = false)
{
    if (atom)
        return {{component.local_mean, component.weight}};
    try
    {
        const auto coordinate = EqmomSegmentCoordinate{schema, r};
        return eqmom_source_detail::positive_rule(
            schema.segments()[r].kernel, component, lower, upper, coordinate, refinement, cluster_upper);
    }
    catch (const std::invalid_argument& error)
    {
        throw Failure{IntegrationFailure, error.what()};
    }
}

double bounded_value(double evaluated, double bound)
{
    require(nonnegative(evaluated) && evaluated <= bound, InvalidInput,
        "EQMOM law evaluation exceeds its declared nonnegative support bound.");
    return evaluated;
}

bool has_coalescence(const EqmomCoalescenceLaw& law)
{
    return law.kernel || law.constant > 0 || law.additive > 0;
}

double kernel_value(const EqmomCoalescenceLaw& law, double x, double y)
{
    if (!law.kernel)
        return std::fma(law.additive, x + y, law.constant);
    const double forward = bounded_value(law.kernel(x, y), law.support_bound);
    const double backward = bounded_value(law.kernel(y, x), law.support_bound);
    require(agrees(forward, backward, roundoff), InvalidInput, "EQMOM coalescence kernel must be symmetric.");
    return forward;
}

double coalescence_fraction(const SourceWork& work, double x)
{
    const auto& law = work.batch.coalescence;
    const double dt_volume = work.batch.duration_s / work.batch.bulk_volume_m3;
    const double count = work.pre.number;
    if (!law.kernel)
    {
        if (!(law.additive > 0))
            return dt_volume * law.constant * count;
        const double physical_mass_sum = work.pre.scaled_mass * work.schema.mass_scale_kg();
        return dt_volume * std::fma(law.additive, std::fma(x, count, physical_mass_sum), law.constant * count);
    }
    Sum marginal;
    for (const auto& p : work.pre.rule.points)
        add_product(marginal, kernel_value(law, x, p.physical_mass_kg), p.weight);
    return dt_volume * marginal.value();
}

struct Fractions
{
    double coalescence = 0, breakup = 0, disappearance = 0, growth = 0, stationary = 0;
};

double reserve_fraction(double original, std::initializer_list<double> withdrawals, std::size_t segment,
    std::optional<std::size_t> sample = {})
{
    Sum remaining, requested;
    remaining += original;
    for (const double withdrawal : withdrawals)
    {
        require(nonnegative(withdrawal), InvalidInput, "Invalid EQMOM withdrawal fraction.");
        requested += withdrawal;
        remaining += -withdrawal;
    }
    if (remaining.value() < 0)
        throw Failure{CountDonorOverdraw, "Joint EQMOM withdrawals exceed the frozen donor count.",
            EqmomDonorShortfall{segment, sample, {}, {}, requested.value(), original}};
    return remaining.value();
}

void certify_support(const SourceWork& work)
{
    const auto& b = work.batch;
    for (std::size_t r = 0; r < work.schema.segments().size(); ++r)
    {
        const auto& inversion = work.pre.inversion.segments[r];
        if (inversion.active_components == 0)
            continue;
        double maximum = 0;
        const auto& s = work.schema.segments()[r];
        for (const auto& c : std::span{inversion.components}.first(inversion.active_components))
            maximum = std::max(maximum, c.width > 0 ? s.upper_mass_kg : c.physical_mean_kg);
        double pair = 0;
        if (has_coalescence(b.coalescence))
        {
            if (!b.coalescence.kernel && b.coalescence.additive > 0 && !std::isfinite(maximum))
                throw Failure{CountDonorOverdraw, "Additive coalescence has unbounded removal on the occupied tail.",
                    EqmomDonorShortfall{r, {}, {}, {}, maximum, 1}};
            if (b.coalescence.kernel)
            {
                pair = (b.duration_s / b.bulk_volume_m3) * work.pre.number * b.coalescence.support_bound;
            }
            else
                pair = coalescence_fraction(work, maximum);
        }
        const double split = b.breakup ? b.duration_s * b.breakup->support_bounds[r] : 0;
        const double loss = b.disappearance ? b.duration_s * b.disappearance->support_bounds[r] : 0;
        const double grow = b.film ? 1 : b.growth ? b.growth->reserved_fraction.value_or(0) : 0;
        if (!std::isfinite(pair) || !std::isfinite(split) || !std::isfinite(loss))
            throw Failure{CountDonorOverdraw, "EQMOM removal bound is unbounded.",
                EqmomDonorShortfall{r, {}, {}, {}, std::numeric_limits<double>::infinity(), 1}};
        reserve_fraction(1, {grow, pair, split, loss}, r);
    }
}

Fractions fractions(const SourceWork& work, std::size_t r, double x)
{
    const auto& b = work.batch;
    const auto tag = work.schema.segments()[r].law_regime_tag;
    Fractions f;
    f.coalescence = coalescence_fraction(work, x);
    if (b.breakup)
        f.breakup = b.duration_s * bounded_value(b.breakup->frequency(x, tag), b.breakup->support_bounds[r]);
    if (b.disappearance)
        f.disappearance =
            b.duration_s * bounded_value(b.disappearance->frequency(x, tag), b.disappearance->support_bounds[r]);
    const auto fixed = b.growth ? b.growth->reserved_fraction : std::nullopt;
    f.growth = fixed.value_or(0);
    f.stationary = reserve_fraction(1, {f.coalescence, f.breakup, f.disappearance, f.growth}, r);
    if (b.growth && !fixed)
    {
        f.growth = f.stationary;
        f.stationary = 0;
    }
    return f;
}

constexpr std::array gauss_points{0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363};
constexpr std::array gauss_weights{0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763};

struct Outcome
{
    double fraction, probability;
};

// Local destination orders followed by lower/upper escaped count and kg.
void add_product_signature(const SourceWork& work, std::span<Sum> signature, double mass, double count)
{
    require(std::isfinite(mass) && mass >= 0, SupportViolation, "Invalid EQMOM mapped product mass.");
    if (count == 0)
        return;
    const auto add = [&](std::size_t r, double weight)
    {
        add_atom(
            work.schema, signature, r, EqmomSegmentCoordinate{work.schema, r}.physical_mass_kg_to_local(mass), weight);
    };
    if (work.overlap)
    {
        const auto route = work.overlap->product(mass, count);
        route.for_each(add);
        if (route.outlet == OverlapOutlet::None)
            return;
    }
    else if (const auto owner = work.schema.owning_segment(mass))
    {
        add(*owner, count);
        return;
    }
    const auto width = work.schema.total_moment_width();
    const auto slot = mass < work.schema.segments().front().lower_mass_kg || mass == 0 ? width : width + 2;
    signature[slot] += count;
    signature[slot + 1] += scaled_material(work.schema, count, mass);
}

bool same_signature(std::span<const double> old, std::span<const double> newer, double tolerance)
{
    return std::ranges::equal(old, newer, [=](double a, double b) { return agrees(a, b, tolerance); });
}

std::vector<Outcome> daughter_rule(const SourceWork& work, double mass, std::size_t r)
{
    const auto& law = *work.batch.breakup;
    std::vector<Outcome> outcomes;
    if (law.daughter_density)
    {
        const auto destination_width = work.schema.total_moment_width() + 4;
        Cuts cuts{0, 1};
        cuts.push_back(.5);
        const auto add_boundary = [&](double boundary)
        {
            const double eta = boundary / mass;
            cut(cuts, 0, 1, eta);
            cut(cuts, 0, 1, 1 - eta);
        };
        for_each_support_edge(work.schema, add_boundary);
        sort_cuts(cuts);

        // Compare the weight and the daughter powers on each side of every output cut.
        const auto tag = work.schema.segments()[r].law_regime_tag;
        const auto integrate = [&](double lo, double hi, double start, double end, std::vector<Outcome>& rule)
        {
            const double mid = std::midpoint(start, end);
            const double half = (end - start) / 2;
            MomentSums sums(9 + 2 * destination_width);
            for (std::size_t i = 0; i < gauss_points.size(); ++i)
                for (const double sign : {-1., 1.})
                {
                    const double u = std::fma(sign * half, gauss_points[i], mid);
                    double eta = u, jacobian = 1;
                    // The cube-root destination has an integrable endpoint
                    // singularity at zero daughter kg. Integrate in its root.
                    if (lo == 0)
                    {
                        eta = hi * u * u * u;
                        jacobian = 3 * hi * u * u;
                    }
                    else if (hi == 1)
                    {
                        eta = std::fma(-(1 - lo) * u * u, u, 1.);
                        jacobian = 3 * (1 - lo) * u * u;
                    }
                    const double value = law.daughter_density(eta, mass, tag);
                    require(nonnegative(value), InvalidInput, "Invalid EQMOM daughter density.");
                    const double probability = (half * gauss_weights[i] * value) * jacobian;
                    if (probability > 0)
                    {
                        rule.push_back({eta, probability});
                        sums[0] += probability;
                        double first = probability, second = probability;
                        for (std::size_t k = 1; k <= 4; ++k)
                        {
                            first *= eta;
                            second *= 1 - eta;
                            sums[k] += first;
                            sums[k + 4] += second;
                        }
                        const double first_mass = eta * mass;
                        const auto mapped_moments = std::span{sums}.subspan(9);
                        add_product_signature(work, mapped_moments.first(destination_width), first_mass, probability);
                        add_product_signature(
                            work, mapped_moments.subspan(destination_width), mass - first_mass, probability);
                    }
                }
            return sums;
        };
        const auto append = [&](auto&& self, double lo, double hi, double start, double end, unsigned remaining) -> void
        {
            std::vector<Outcome> coarse, fine;
            const auto old = integrate(lo, hi, start, end, coarse);
            const double mid = std::midpoint(start, end);
            auto newer = integrate(lo, hi, start, mid, fine);
            const auto right = integrate(lo, hi, mid, end, fine);
            bool resolved = true;
            for (std::size_t k = 0; k < old.size(); ++k)
            {
                newer[k].append(right[k]);
                resolved &= agrees(old[k].value(), newer[k].value(), work.controls.integration_relative_tolerance);
            }
            if (resolved)
                outcomes.insert(outcomes.end(), fine.begin(), fine.end());
            else
            {
                require(remaining > 0, IntegrationFailure, "EQMOM daughter density did not converge.");
                self(self, lo, hi, start, mid, remaining - 1);
                self(self, lo, hi, mid, end, remaining - 1);
            }
        };
        for (std::size_t i = 1; i < cuts.size(); ++i)
        {
            const double lo = cuts[i - 1], hi = cuts[i];
            const bool root_map = lo == 0 || hi == 1;
            append(append, lo, hi, root_map ? 0. : lo, root_map ? 1. : hi, work.controls.max_panel_refinements);
        }
    }
    else
    {
        for (const auto& d : law.daughters)
        {
            require(d.fraction > 0 && d.fraction < 1 && nonnegative(d.probability), InvalidInput,
                "Invalid discrete EQMOM daughter fraction or probability.");
            if (d.probability > 0)
                outcomes.push_back({d.fraction, d.probability});
        }
    }
    Sum weight;
    for (const auto& outcome : outcomes)
        weight += outcome.probability;
    require(agrees(weight.value(), 1, roundoff), InvalidInput, "EQMOM daughter probabilities must integrate to one.");
    for (auto& outcome : outcomes)
        outcome.probability /= weight.value();
    return outcomes;
}

void breakup(SourceWork& work, std::size_t r, double y, double x, double count, std::span<const Outcome> planned)
{
    if (!(count > 0))
        return;
    work.debit(r, y, count);
    work.broken += count;
    for (const auto& [eta, probability] : planned)
    {
        const double events = count * probability;
        require(events > 0 && std::isfinite(events), IntegrationFailure, "Unrepresentable EQMOM breakup allocation.");
        const double first = eta * x;
        const double second = x - first;
        work.receipt({EqmomAllocationKind::Breakup, events, r, {}, x, 0, first, second});
        work.product(first, events, r);
        work.product(second, events, r);
    }
}

bool stationary_growth_endpoint(std::size_t segment, double mass, const Characteristic& end)
{
    return end.segment == segment && end.mass == mass && end.crossings.empty();
}

void grow(SourceWork& work, std::size_t r, double y, double x, double count, const Characteristic& end, bool projected)
{
    if (!(count > 0))
        return;
    require(std::isfinite(end.mass) && end.mass >= 0, SupportViolation, "Invalid EQMOM characteristic endpoint.");
    if (!projected)
    {
        if (stationary_growth_endpoint(r, x, end))
            work.retain(r, y, count);
        else
        {
            work.debit(r, y, count);
            if (end.segment)
                work.produce(*end.segment,
                    EqmomSegmentCoordinate{work.schema, *end.segment}.physical_mass_kg_to_local(end.mass), count);
            else
                work.terminal(end.terminal, end.mass, count, r, false);
        }
        for (const auto& crossing : end.crossings)
        {
            auto& counts = crossing.forward ? work.forward : work.backward;
            counts.at(crossing.boundary_index - 1) += count;
        }
    }
    double before = x, minimum = x;
    const auto allocate_leg = [&](double after)
    {
        if (after != before)
            work.material({EqmomAllocationKind::Growth, count, r, {}, before, 0, after}, work.batch.growth->counterpart,
                scaled_material(work.schema, count, after - before), {}, false);
        before = after;
        minimum = std::min(minimum, after);
    };
    for (const double turning_mass : end.turning_masses)
        allocate_leg(turning_mass);
    allocate_leg(end.mass);
    // A chained terminal releases the material owned by this very trajectory,
    // including any earlier gain along it. Other events still see only original stocks.
    work.reserve_original_material(scaled_material(work.schema, count, end.segment ? x - minimum : x));
    if (end.mass == x && end.turning_masses.empty() && (!end.crossings.empty() || !end.segment))
        work.receipt({EqmomAllocationKind::Growth, count, r, {}, x, 0, end.mass});
}

double weighted_count(double weight, double fraction)
{
    return detail::binary64::product({weight, fraction});
}

struct DonorPoint
{
    double local, mass, weight;
    Fractions fraction;
    std::optional<Characteristic> route;
    std::vector<Outcome> daughters;
};

std::vector<DonorPoint> plan_donor_panel(const SourceWork& work, std::size_t r, const EqmomPrimaryComponent& component,
    double lo, double hi, bool atom, unsigned refinement, const Characteristic* affine_route, double anchor)
{
    std::vector<DonorPoint> rule;
    const auto& spec = work.schema.segments()[r];
    const auto coordinate = EqmomSegmentCoordinate{work.schema, r};
    for (const auto& point : panel_rule(work.schema, r, component, lo, hi, atom, refinement))
    {
        const double x = coordinate.local_to_physical_mass_kg(point.local);
        require(work.schema.segment_supports_mass(r, x), SupportViolation, "EQMOM donor quadrature left its segment.");
        auto fraction = fractions(work, r, x);
        DonorPoint donor{point.local, x, point.weight, fraction, {}};
        if (fraction.growth > 0)
        {
            if (affine_route)
            {
                donor.route = *affine_route;
                if (donor.route->segment)
                {
                    donor.route->mass = std::fma(*affine_route->affine_slope, x - anchor, affine_route->mass);
                    // A rounded point within an extremely narrow cut is traced individually.
                    if (work.schema.owning_segment(donor.route->mass) != donor.route->segment)
                        donor.route = work.trace(r, x);
                }
            }
            else
                donor.route = work.trace(r, x);
        }
        if (fraction.breakup > 0)
            donor.daughters = daughter_rule(work, x, r);
        rule.push_back(std::move(donor));
    }
    return rule;
}

std::vector<double> route_signature(const SourceWork& work, std::size_t segment, const std::vector<DonorPoint>& points)
{
    const auto width = work.schema.total_moment_width();
    const auto interfaces = work.forward.size();
    const auto extra = width + 2 * interfaces;
    const auto material = extra + 22;
    const auto daughter_offset = material + 4;
    const auto product_width = width + 4;
    MomentSums values_by_route(daughter_offset + 2 * product_width);
    for (const auto& point : points)
    {
        const std::array fractions{point.fraction.coalescence, point.fraction.breakup, point.fraction.disappearance,
            point.fraction.stationary};
        double weighted_power = point.weight;
        for (std::size_t k = 0; k < 5; ++k)
        {
            for (std::size_t operation = 0; operation < fractions.size(); ++operation)
                values_by_route[extra + 4 * k + operation] += weighted_power * fractions[operation];
            weighted_power *= point.local;
        }
        if (point.fraction.breakup > 0)
            for (const auto& outcome : point.daughters)
            {
                const double count =
                    detail::binary64::product({point.weight, point.fraction.breakup, outcome.probability});
                const double first = outcome.fraction * point.mass;
                const auto products = std::span{values_by_route}.subspan(daughter_offset);
                add_product_signature(work, products.first(product_width), first, count);
                add_product_signature(work, products.subspan(product_width), point.mass - first, count);
            }
        if (!point.route)
            continue;
        const auto& route = *point.route;
        const double count = weighted_count(point.weight, point.fraction.growth);
        for (const auto& crossing : route.crossings)
            values_by_route[width + (crossing.forward ? 0 : interfaces) + crossing.boundary_index - 1] += count;
        if (route.segment)
        {
            const auto local =
                stationary_growth_endpoint(segment, point.mass, route)
                    ? point.local
                    : EqmomSegmentCoordinate{work.schema, *route.segment}.physical_mass_kg_to_local(route.mass);
            add_atom(work.schema, values_by_route, *route.segment, local, count);
        }
        else
            values_by_route[extra + (route.terminal == Terminal::Lower ? 20 : 21)] += count;
        double before = point.mass;
        const auto transfer = [&](double after)
        {
            const double diff = after - before;
            values_by_route[material + (diff < 0)] += scaled_material(work.schema, count, std::abs(diff));
            before = after;
        };
        for (const double turn : route.turning_masses)
            transfer(turn);
        transfer(route.mass);
        if (!route.segment)
            values_by_route[material + (route.terminal == Terminal::Lower ? 2 : 3)] +=
                scaled_material(work.schema, count, route.mass);
    }
    return values(values_by_route);
}

struct AffineProjection
{
    Block before{}, after{};
};

std::optional<AffineProjection> affine_projection(const SourceWork& work, std::size_t source, double anchor,
    const Characteristic& route, const Block& restricted, std::span<const DonorPoint> points)
{
    if (!route.segment || points.empty() || !(points.front().fraction.growth > 0))
        return {};
    const auto target = *route.segment;
    const auto& schema = work.schema;
    const double fraction = points.front().fraction.growth;
    const auto source_coordinate = EqmomSegmentCoordinate{work.schema, source};
    const auto target_coordinate = EqmomSegmentCoordinate{work.schema, target};
    const auto local_slope =
        source_coordinate.affine_local_slope_to(target_coordinate, *route.affine_slope, route.pure_dilation);
    if (!local_slope)
        return {};
    const double derivative = *local_slope;
    const double intercept = std::fma(-derivative, source_coordinate.physical_mass_kg_to_local(anchor),
        target_coordinate.physical_mass_kg_to_local(route.mass));
    std::array<Sum, 5> replay_before, replay_after;
    bool stationary = true;
    for (const auto& p : points)
    {
        if (!p.route || p.route->segment != route.segment || p.fraction.growth != fraction)
            return {};
        double before = p.weight * fraction, after = before;
        const bool unchanged = stationary_growth_endpoint(source, p.mass, *p.route);
        stationary &= unchanged;
        const double y = unchanged ? p.local : target_coordinate.physical_mass_kg_to_local(p.route->mass);
        for (std::size_t k = 0; k < replay_before.size(); ++k)
        {
            replay_before[k] += before;
            replay_after[k] += after;
            before *= p.local;
            after *= y;
        }
    }

    AffineProjection result;
    constexpr double tolerance = 64 * std::numeric_limits<double>::epsilon();
    for (std::size_t k = 0; k < schema.moment_width(source); ++k)
    {
        result.before[k] = fraction * restricted[k];
        if (!agrees(result.before[k], replay_before[k].value(), tolerance))
            return {};
    }
    if (stationary)
    {
        result.after = result.before;
        return result;
    }
    // Integrate (intercept + derivative*y)^k analytically. When the
    // subtraction of local powers cannot resolve the mapped moment, the
    // already checked positive replay rule integrates the shifted powers directly.
    Block power{1};
    for (std::size_t k = 0; k < schema.moment_width(target); ++k)
    {
        Sum value, magnitude;
        for (std::size_t j = 0; j <= k; ++j)
        {
            const double term = power[j] * restricted[j];
            if (!std::isfinite(term))
                return {};
            add_product(value, power[j], restricted[j]);
            magnitude += std::abs(term);
        }
        result.after[k] = fraction * value.value();
        if (!nonnegative(result.after[k]) ||
            16 * std::numeric_limits<double>::epsilon() * magnitude.value() > tolerance * std::abs(value.value()) ||
            !agrees(result.after[k], replay_after[k].value(), tolerance))
            return {};
        for (std::size_t j = std::min(k + 1, power.size() - 1); j > 0; --j)
            power[j] = std::fma(derivative, power[j - 1], intercept * power[j]);
        power[0] *= intercept;
    }
    return result;
}

void donor_panel(
    SourceWork& work, std::size_t r, const EqmomPrimaryComponent& component, double lo, double hi, bool atom)
{
    const auto& spec = work.schema.segments()[r];
    ++work.record.donor_panels;
    const double center = atom                ? component.local_mean
                          : std::isfinite(hi) ? std::midpoint(lo, hi)
                                              : lo + component.width;
    const double anchor = EqmomSegmentCoordinate{work.schema, r}.local_to_physical_mass_kg(center);
    std::optional<Characteristic> affine;
    if (work.batch.growth && !work.batch.growth->rate && !atom)
    {
        const auto at_center = work.trace(r, anchor);
        if (at_center.affine_slope && at_center.segment && at_center.turning_masses.empty() &&
            EqmomSegmentCoordinate{work.schema, r}.affine_local_slope_to(
                EqmomSegmentCoordinate{work.schema, *at_center.segment}, *at_center.affine_slope,
                at_center.pure_dilation))
            affine = at_center;
    }
    auto points = plan_donor_panel(work, r, component, lo, hi, atom, 0, affine ? &*affine : nullptr, anchor);
    work.record.donor_evaluations += points.size();
    const bool constant_removals = !work.batch.breakup && !work.batch.disappearance && !work.batch.coalescence.kernel &&
                                   !(work.batch.coalescence.additive > 0);
    if (!atom && (!constant_removals || (work.batch.growth && !affine)))
    {
        auto old = route_signature(work, r, points);
        bool resolved = false;
        for (unsigned j = 1; j <= work.controls.max_panel_refinements; ++j)
        {
            points = plan_donor_panel(work, r, component, lo, hi, atom, j, affine ? &*affine : nullptr, anchor);
            work.record.donor_evaluations += points.size();
            auto newer = route_signature(work, r, points);
            resolved = same_signature(old, newer, work.controls.integration_relative_tolerance);
            if (resolved)
                break;
            old = std::move(newer);
        }
        require(resolved, IntegrationFailure, "EQMOM source panel did not converge.");
    }

    // Affine maps preserve polynomial degree on a preimage panel. Certify the
    // positive allocations against the independently restricted donor moments.
    std::optional<AffineProjection> projection;
    if (affine)
    {
        std::array<Sum, 5> donor;
        for (const auto& point : points)
        {
            double term = point.weight;
            for (auto& order : donor)
            {
                order += term;
                term *= point.local;
            }
        }
        const auto exact = eqmom_restricted_moments(spec.kernel, component, lo, hi);
        for (std::size_t k = 0; k < donor.size(); ++k)
            require(agrees(donor[k].value(), exact[k], work.controls.integration_relative_tolerance),
                IntegrationFailure, "Affine EQMOM allocations failed restricted moment reproduction.");
        if (constant_removals)
            projection = affine_projection(work, r, anchor, *affine, exact, points);
        if (projection)
        {
            add_block(work.schema, work.consumed, r, projection->before);
            add_block(work.schema, work.endpoint, *affine->segment, projection->after);
            add_block(work.schema, work.created, *affine->segment, projection->after);
            for (const auto& crossing : affine->crossings)
            {
                auto& counts = crossing.forward ? work.forward : work.backward;
                counts.at(crossing.boundary_index - 1) += projection->before[0];
            }
        }
    }

    for (const auto& point : points)
    {
        const auto& f = point.fraction;
        if (f.stationary > 0)
            work.retain(r, point.local, weighted_count(point.weight, f.stationary));
        if (point.route)
            grow(work, r, point.local, point.mass, weighted_count(point.weight, f.growth), *point.route,
                projection.has_value());
        if (f.coalescence > 0)
            add_atom(work.schema, work.expected_pairs, r, point.local, weighted_count(point.weight, f.coalescence));
        if (f.disappearance > 0)
        {
            const double count = weighted_count(point.weight, f.disappearance);
            work.debit(r, point.local, count);
            work.disappeared += count;
            work.material({EqmomAllocationKind::Disappearance, count, r, {}, point.mass},
                work.batch.disappearance->counterpart, -scaled_material(work.schema, count, point.mass));
        }
        breakup(work, r, point.local, point.mass, weighted_count(point.weight, f.breakup), point.daughters);
    }
}

void integrate_donors(SourceWork& work)
{
    const auto& b = work.batch;
    if (!b.growth && !b.breakup && !b.disappearance && !has_coalescence(b.coalescence))
    {
        for (std::size_t i = 0; i < work.endpoint.size(); ++i)
            work.endpoint[i] += work.pre.moments.moments[i];
        return;
    }
    for (std::size_t r = 0; r < work.schema.segments().size(); ++r)
    {
        const auto& spec = work.schema.segments()[r];
        const auto& segment = work.pre.inversion.segments[r];
        if (segment.active_components == 0)
            continue;
        Cuts cuts;
        if (b.growth)
            cuts = EqmomCharacteristicDetail::preimage_cuts(work.schema, *b.growth, r, b.start_time_s, b.duration_s,
                work.controls.integration_relative_tolerance / 16);
        if (b.breakup)
        {
            const auto coordinate = EqmomSegmentCoordinate{work.schema, r};
            const auto split_parent = [&](double boundary)
            {
                const auto split = [&](double mass)
                { cut(cuts, 0, local_upper(spec), coordinate.physical_mass_kg_to_local(mass)); };
                split(boundary);
                for (const auto& daughter : b.breakup->daughters)
                {
                    split(boundary / daughter.fraction);
                    split(boundary / (1 - daughter.fraction));
                }
            };
            for_each_support_edge(work.schema, split_parent);
        }
        for (const auto& component : std::span{segment.components}.first(segment.active_components))
            panels(spec.kernel, component, cuts,
                [&](double lo, double hi, bool atom) { donor_panel(work, r, component, lo, hi, atom); });
    }
}

template<class Action>
void relevant_boundaries(const EqmomPopulationSchema& schema, double lower_mass, double upper_mass, Action action)
{
    const auto segments = schema.segments();
    for (auto next = std::ranges::upper_bound(segments, lower_mass, {}, &EqmomSegmentSpec::lower_mass_kg);
        next != segments.end() && next->lower_mass_kg < upper_mass; ++next)
        action(next->lower_mass_kg);
    if (schema.has_overlap())
        for (auto next = std::ranges::upper_bound(segments, lower_mass, {}, &EqmomSegmentSpec::upper_mass_kg);
            next < segments.end() - 1 && next->upper_mass_kg < upper_mass; ++next)
            action(next->upper_mass_kg);
    const auto upper = segments.back().upper_mass_kg;
    if (upper > lower_mass && upper < upper_mass)
        action(upper);
}

void integrate_pairs(SourceWork& work)
{
    const auto& law = work.batch.coalescence;
    if (!has_coalescence(law))
        return;
    const auto segments = work.schema.segments();
    const auto local_cut = [&](Cuts& cuts, std::size_t segment, double kg)
    {
        const auto& spec = segments[segment];
        if (kg > spec.lower_mass_kg && kg < spec.upper_mass_kg)
            cut(cuts, 0, local_upper(spec), EqmomSegmentCoordinate{work.schema, segment}.physical_mass_kg_to_local(kg));
    };
    const auto publish =
        [&](std::size_t r, std::size_t s, double x, double y, double x_local, double y_local, double count)
    {
        work.debit(r, x_local, count);
        work.debit(s, y_local, count);
        add_atom(work.schema, work.actual_pairs, r, x_local, count);
        add_atom(work.schema, work.actual_pairs, s, y_local, count);
        work.coalesced += count;
        work.receipt({EqmomAllocationKind::Coalescence, count, r, s, x, y, x + y});
        work.product(x + y, count, r);
    };
    struct Pair
    {
        double x, y, x_local, y_local, count;
    };
    const auto width = work.schema.total_moment_width();
    for (std::size_t r = 0; r < segments.size(); ++r)
    {
        const auto& left = work.pre.inversion.segments[r];
        const auto left_coordinate = EqmomSegmentCoordinate{work.schema, r};
        for (std::size_t s = r; s < segments.size(); ++s)
        {
            const auto& right = work.pre.inversion.segments[s];
            const auto right_coordinate = EqmomSegmentCoordinate{work.schema, s};
            for (const auto& a : std::span{left.components}.first(left.active_components))
                for (const auto& b : std::span{right.components}.first(right.active_components))
                {
                    const double lower_y = b.width > 0 ? segments[s].lower_mass_kg : b.physical_mean_kg;
                    const double upper_y = b.width > 0 ? segments[s].upper_mass_kg : b.physical_mean_kg;
                    Cuts outer, cubic_edges;
                    if (a.width > 0)
                        relevant_boundaries(work.schema, segments[r].lower_mass_kg + lower_y,
                            segments[r].upper_mass_kg + upper_y,
                            [&](double boundary)
                            {
                                const double onset = boundary - lower_y;
                                local_cut(outer, r, onset);
                                local_cut(outer, r, boundary - upper_y);
                                if (b.width > 0 && right_coordinate.cubic() && lower_y == 0 &&
                                    onset > segments[r].lower_mass_kg && onset <= segments[r].upper_mass_kg)
                                    cubic_edges.push_back(left_coordinate.physical_mass_kg_to_local(onset));
                            });
                    const auto integrate = [&](unsigned refinement, auto emit)
                    {
                        panels(segments[r].kernel, a, outer,
                            [&](double al, double au, bool atom_a)
                            {
                                const bool cluster = std::ranges::find(cubic_edges, au) != cubic_edges.end();
                                for (const auto& p : panel_rule(work.schema, r, a, al, au, atom_a, refinement, cluster))
                                {
                                    const double x = left_coordinate.local_to_physical_mass_kg(p.local);
                                    Cuts inner;
                                    if (b.width > 0)
                                        relevant_boundaries(work.schema, x + lower_y, x + upper_y,
                                            [&](double boundary) { local_cut(inner, s, boundary - x); });
                                    panels(segments[s].kernel, b, std::move(inner),
                                        [&](double bl, double bu, bool atom_b)
                                        {
                                            for (const auto& q :
                                                panel_rule(work.schema, s, b, bl, bu, atom_b, refinement))
                                            {
                                                const double y = right_coordinate.local_to_physical_mass_kg(q.local);
                                                const double rate = kernel_value(law, x, y);
                                                const double count = detail::binary64::product(
                                                    {p.weight, q.weight, rate, work.batch.duration_s, r == s ? .5 : 1.},
                                                    work.batch.bulk_volume_m3);
                                                require(nonnegative(count) && (count > 0 || rate == 0),
                                                    IntegrationFailure, "Invalid or unresolved EQMOM pair count.");
                                                if (count > 0)
                                                    emit(Pair{x, y, p.local, q.local, count});
                                            }
                                        });
                                }
                            });
                    };
                    if (a.width == 0 && b.width == 0)
                    {
                        integrate(0, [&](const Pair& p) { publish(r, s, p.x, p.y, p.x_local, p.y_local, p.count); });
                        continue;
                    }
                    const auto trial = [&](unsigned refinement, std::vector<Pair>& pairs)
                    {
                        MomentSums sums(3 * width + 4);
                        auto channels = std::span{sums};
                        integrate(refinement,
                            [&](const Pair& p)
                            {
                                add_atom(work.schema, channels.first(width), r, p.x_local, p.count);
                                add_atom(work.schema, channels.subspan(width, width), s, p.y_local, p.count);
                                add_product_signature(work, channels.subspan(2 * width), p.x + p.y, p.count);
                                pairs.push_back(p);
                            });
                        return values(sums);
                    };
                    std::vector<Pair> pairs;
                    auto previous = trial(0, pairs);
                    bool converged = false;
                    for (unsigned refinement = 1; refinement <= work.controls.max_panel_refinements; ++refinement)
                    {
                        pairs.clear();
                        auto next = trial(refinement, pairs);
                        converged = same_signature(previous, next, work.controls.integration_relative_tolerance);
                        if (converged)
                            break;
                        previous = std::move(next);
                    }
                    require(converged, IntegrationFailure,
                        "EQMOM pair cubature did not converge for destination moments and both donor marginals.");
                    for (const auto& pair : pairs)
                        publish(r, s, pair.x, pair.y, pair.x_local, pair.y_local, pair.count);
                }
        }
    }
    for (std::size_t k = 0; k < work.actual_pairs.size(); ++k)
        require(agrees(work.actual_pairs[k].value(), work.expected_pairs[k].value(),
                    work.controls.integration_relative_tolerance),
            IntegrationFailure, "EQMOM split pair cubature did not reproduce both reserved donor marginals.");
}

double beta_birth_width(EqmomBetaBirthWidth width, double mean)
{
    return width.basis == EqmomBetaBirthWidthBasis::AbsoluteLocal ? width.value
                                                                  : width.value * std::min(mean, 1 - mean);
}

ScaledMass next_beta_birth_moment(ScaledMass moment, double mean, double width, std::size_t k)
{
    if (k == 0 || width == 0)
        return moment.times(mean);
    // Carry the factor's division residual through the scaled extensive
    // recurrence. Rounding each raw power in turn can move a compact birth
    // off its strict one-kernel branch after recovering the cubic order.
    const double order = static_cast<double>(k);
    Sum numerator, denominator;
    if (width > 1)
    {
        const double inverse = 1 / width;
        numerator += order;
        binary64::append_product(numerator, mean, inverse);
        denominator += order;
        denominator += inverse;
    }
    else
    {
        numerator += mean;
        binary64::append_product(numerator, order, width);
        denominator += 1;
        binary64::append_product(denominator, order, width);
    }
    const double factor = numerator.value() / denominator.value();
    auto next = moment.times(factor);
    if (factor > 0)
    {
        Sum residual = numerator;
        for (const double part : denominator.components())
            binary64::append_product(residual, -factor, part);
        const double error = residual.value() / denominator.value();
        binary64::append_product(
            next.mantissa, moment.mantissa.value(), std::scalbn(error, moment.exponent - next.exponent));
    }
    return next;
}

Block beta_birth_moments(const EqmomPrimaryComponent& component)
{
    Block moments{};
    auto order = ScaledMass::product({component.weight});
    for (std::size_t k = 0; k < moments.size(); ++k)
    {
        moments[k] = order.in_units(0);
        if (k + 1 < moments.size())
            order = next_beta_birth_moment(order, component.local_mean, component.width, k);
    }
    return moments;
}

struct BetaBirthMass
{
    const EqmomSegmentCoordinate& coordinate;
    ScaledMass target_gap;
    bool upper;

    // Use the exact cuts to measure the distance, with the difference
    // between the stored polynomial's upper limit and the exact upper cut
    // retained in the upper deficit.
    BetaBirthMass(const EqmomSegmentCoordinate& mapping, const EqmomSegmentSpec& spec, double target)
        : coordinate(mapping), upper(target > std::midpoint(spec.lower_mass_kg, spec.upper_mass_kg))
    {
        const double cut = upper ? spec.upper_mass_kg : spec.lower_mass_kg;
        target_gap.exponent = std::ilogb(std::abs(target - cut));
        auto& gap = target_gap.mantissa;
        gap += std::scalbn(upper ? cut : target, -target_gap.exponent);
        gap += -std::scalbn(upper ? target : cut, -target_gap.exponent);
        if (upper)
        {
            const int units = std::ilogb(spec.upper_mass_kg - spec.lower_mass_kg);
            Sum correction;
            correction += std::scalbn(spec.lower_mass_kg, -units);
            correction += -std::scalbn(spec.upper_mass_kg, -units);
            for (std::size_t k = 1; k <= coordinate.mass_order(); ++k)
                coordinate.mass_term(k, 1).append_to(correction, units);
            ScaledMass{correction, units}.append_to(gap, target_gap.exponent);
        }
        if (!(gap.value() > 0 && std::isfinite(gap.value())))
            throw std::invalid_argument("EQMOM Beta birth target has an unresolved cut distance.");
    }

    // Signed mass residual relative to the larger distance from the cut.
    [[nodiscard]] double residual(double mean, double width) const
    {
        std::array<ScaledMass, 3> terms;
        auto moment = ScaledMass::product({1});
        Sum deficit;
        int units = target_gap.exponent;
        for (std::size_t k = 0; k < coordinate.mass_order(); ++k)
        {
            const double order = static_cast<double>(k);
            const double inv_denom = k == 0      ? 1.
                                     : width > 1 ? (1 / width) / (order + 1 / width)
                                                 : 1 / std::fma(order, width, 1.);
            if (upper)
                binary64::append_product(deficit, moment.in_units(0), inv_denom);
            moment = next_beta_birth_moment(moment, mean, width, k);
            auto& term = terms[k];
            if (upper)
                term = coordinate.mass_term(k + 1, deficit.value()).times(1 - mean);
            else
            {
                term = coordinate.mass_term(k + 1, moment.mantissa.value());
                term.exponent += moment.exponent;
            }
            if (term.mantissa.value() > 0)
                units = std::max(units, term.exponent);
        }

        Sum computed, difference;
        for (const auto& term : terms)
            term.append_to(computed, units);
        difference.append(computed);
        target_gap.times(-1).append_to(difference, units);
        return (upper ? -1 : 1) * difference.value() / std::max(computed.value(), target_gap.in_units(units));
    }
};

double solve_beta_birth_mean(const BetaBirthMass& mass, EqmomBetaBirthWidth width)
{
    double lo = 0, hi = 1;
    double lower_sign = mass.residual(lo, beta_birth_width(width, lo));
    double upper_sign = mass.residual(hi, beta_birth_width(width, hi));
    constexpr double sign_roundoff = target_roundoff / 4;
    if (!(lower_sign < -sign_roundoff && upper_sign > sign_roundoff))
        throw std::invalid_argument("EQMOM Beta birth mass has no certified sign bracket.");
    bool interior_lower = false, interior_upper = false;
    while (true)
    {
        const double mid = std::midpoint(lo, hi);
        if (!(lo < mid && mid < hi))
            break;
        const double error = mass.residual(mid, beta_birth_width(width, mid));
        if (!std::isfinite(error))
            throw std::invalid_argument("Unrepresentable EQMOM Beta birth mass residual.");
        interior_lower |= error < -sign_roundoff;
        interior_upper |= error > sign_roundoff;
        if (error < 0)
        {
            lo = mid;
            lower_sign = error;
        }
        else
        {
            hi = mid;
            upper_sign = error;
        }
    }

    const double mean = -lower_sign <= upper_sign ? lo : hi;
    interior_lower |= mass.residual(mean / 2, beta_birth_width(width, mean / 2)) < -sign_roundoff && mean / 2 > 0;
    const double above = std::midpoint(mean, 1.);
    interior_upper |= above < 1 && mass.residual(above, beta_birth_width(width, above)) > sign_roundoff;
    if (!interior_lower || !interior_upper || !(mean > 0 && mean < 1))
        throw std::invalid_argument("EQMOM Beta birth mean cannot be resolved inside its cut interval.");
    return mean;
}

bool positive_beta_moments(std::span<const double> moments)
{
    return std::ranges::all_of(moments, [](double m) { return std::isfinite(m) && m > 0; }) &&
           std::adjacent_find(moments.begin(), moments.end(), std::less_equal{}) == moments.end();
}

bool agrees_with_birth_target(double actual, double expected)
{
    return expected > 0 && std::isfinite(expected) && std::isfinite(actual) &&
           std::abs(actual - expected) / expected <= target_roundoff;
}

void targeted_birth_material(SourceWork& work, const EqmomBirthKernel& birth, double count, int units,
    const Sum& analytic_mass, const Sum& replay_mass, std::span<const Measure> samples, std::span<double> native_packets)
{
    const double target = *birth.target_mean_mass_kg;
    const double target_kg = ScaledMass::product({count, target}).in_units(units);
    require(agrees_with_birth_target(analytic_mass.value(), target_kg) &&
                agrees_with_birth_target(replay_mass.value(), target_kg),
        IntegrationFailure, "EQMOM targeted birth analytic or frozen replay kg differs from the target.");

    std::vector<double> packet;
    const auto& schema = work.schema;
    const auto& species = schema.catalog().species();
    const auto fractions = schema.mass_fractions();
    packet.reserve(species.size());
    for (std::size_t s = 0; s < species.size(); ++s)
        packet.push_back(binary64::product({count, target, fractions[s]}, species[s].molarMass, target_roundoff));

    const auto packet_at = [&](std::size_t i)
    { return native_packets.subspan(i * species.size(), species.size()); };
    MomentSums moles(species.size());
    for (std::size_t i = 0; i < samples.size(); ++i)
        for (std::size_t s = 0; s < species.size(); ++s)
            moles[s] += packet_at(i)[s];

    const auto check_moles = [&]
    {
        for (std::size_t s = 0; s < species.size(); ++s)
            require(
                (fractions[s] == 0 && moles[s].value() == 0) || agrees_with_birth_target(moles[s].value(), packet[s]),
                IntegrationFailure, "EQMOM targeted birth replay species differs from the target.");
    };
    check_moles();

    // The target packet owns donor reservation. Keep the sampled replay
    // on its available side as well, so an exactly sufficient donor
    // cannot overdraw during chronological thermal replay.
    double factor = 1;
    for (std::size_t s = 0; s < species.size(); ++s)
        if (packet[s] > 0)
            factor = std::min(factor, packet[s] / moles[s].value());
    const auto within_target = [&]
    {
        for (std::size_t s = 0; s < species.size(); ++s)
        {
            auto overdraw = moles[s];
            overdraw += -packet[s];
            if (overdraw.value() > 0)
                return false;
        }
        return true;
    };
    const auto coordinate = EqmomSegmentCoordinate{schema, birth.segment};
    if (!within_target())
    {
        // A common scale preserves fixed composition on every sample.
        // The small downward margin covers rounding of the scaled packets.
        factor *= 1 - 4 * binary64::epsilon;
        std::ranges::fill(moles, Sum{});
        for (std::size_t i = 0; i < samples.size(); ++i)
        {
            auto sampled_packet = packet_at(i);
            for (std::size_t s = 0; s < species.size(); ++s)
            {
                auto& amount = sampled_packet[s];
                const double scaled = factor * amount;
                require(amount == 0 || scaled > 0, IntegrationFailure,
                    "EQMOM targeted birth replay lost a positive material sample.");
                amount = scaled;
                moles[s] += amount;
            }
            const double mass = coordinate.local_to_physical_mass_kg(samples[i].local);
            const double material = scaled_material(schema, samples[i].weight, mass);
            require(binary64::close(schema.scaled_mass(sampled_packet), material, roundoff),
                IntegrationFailure, "EQMOM targeted birth adjusted packet differs from its physical sample.");
        }
        check_moles();
        require(within_target(), IntegrationFailure,
            "EQMOM targeted birth replay cannot fit its exact target donor packet.");
    }
    work.exchange(packet, birth.counterpart);
    if (work.retain_replay || work.compact)
        for (std::size_t i = 0; i < samples.size(); ++i)
        {
            const double mass = coordinate.local_to_physical_mass_kg(samples[i].local);
            work.receipt({EqmomAllocationKind::Birth, samples[i].weight, {}, {}, 0, 0, mass},
                &birth.counterpart, packet_at(i));
            work.product_destination(birth.segment, mass, samples[i].weight);
        }
}

std::vector<Measure> gaussian_birth_replay(const EqmomPopulationSchema& schema, std::size_t segment,
    const EqmomPrimaryComponent& component, const Block& moments)
{
    EqmomExpandedMoments expanded{std::vector<double>(schema.total_moment_width())};
    auto block = expanded.segment(schema, segment);
    std::ranges::copy(std::span{moments}.first(block.size()), block.begin());
    EqmomFamilyInversion inversion{std::vector<EqmomSegmentInversion>(schema.segments().size())};
    for (auto& fit : inversion.segments)
        fit.status = EqmomInversionStatus::Empty;
    auto& fit = inversion.segments[segment];
    fit.status = EqmomInversionStatus::OneKernel;
    fit.active_components = 1;
    fit.components[0] = component;
    const auto rule = build_eqmom_quadrature(schema, expanded, inversion);
    constexpr double replay_roundoff = 16 * binary64::epsilon;
    require(rule.relative_moment_errors[segment][0] <= replay_roundoff &&
                rule.relative_mass_errors[segment] <= replay_roundoff,
        IntegrationFailure, "EQMOM Gaussian birth replay failed the source count or kg certificate.");
    std::vector<Measure> samples;
    for (const auto& point : rule.segment(segment))
        samples.push_back({point.local_coordinate, point.weight});
    return samples;
}

std::optional<EqmomPrimaryComponent> births(SourceWork& work, bool handoff)
{
    const auto& schema = work.schema;
    for (const auto& birth : work.batch.birth_atoms)
    {
        const auto r = schema.owning_segment(birth.mass_kg);
        require(r.has_value() && nonnegative(birth.number_per_s), InvalidInput, "Invalid EQMOM atomic birth.");
        if (!(birth.number_per_s > 0))
            continue;
        const double count = work.batch.duration_s * birth.number_per_s;
        require(count > 0 && std::isfinite(count), IntegrationFailure, "Unrepresentable EQMOM birth count.");
        work.born += count;
        if (work.overlap)
            work.product(birth.mass_kg, count, *r);
        else
            work.produce(*r, EqmomSegmentCoordinate{work.schema, *r}.physical_mass_kg_to_local(birth.mass_kg), count);
        work.material({EqmomAllocationKind::Birth, count, {}, {}, 0, 0, birth.mass_kg}, birth.counterpart,
            scaled_material(work.schema, count, birth.mass_kg));
    }
    // All other events act on the frozen predecessor. Only a single positive
    // Beta birth can populate an exactly empty predecessor with this measure.
    bool first_from_vacuum = handoff && work.pre.number == 0 && work.born.value() == 0 &&
                             std::ranges::all_of(work.pre.moles, [](double moles) { return moles == 0; });
    std::optional<EqmomPrimaryComponent> singleton;
    for (const auto& birth : work.batch.birth_kernels)
    {
        require(birth.segment < schema.segments().size() && nonnegative(birth.rate.weight), InvalidInput,
            "Invalid EQMOM continuous birth.");
        if (!(birth.rate.weight > 0))
            continue;
        const auto r = birth.segment;
        const auto& spec = schema.segments()[r];
        auto component = birth.rate;
        component.weight *= work.batch.duration_s;
        require(component.weight > 0 && std::isfinite(component.weight), IntegrationFailure,
            "Unrepresentable EQMOM birth count.");
        const bool atomic = !(component.width > 0);
        if (std::exchange(first_from_vacuum, false) && r == 0 && spec.kernel == EqmomKernelKind::Beta && !atomic)
            singleton = component;
        else
            singleton.reset();
        if (birth.target_mean_mass_kg)
            require(spec.kernel == EqmomKernelKind::Beta && !atomic &&
                        *birth.target_mean_mass_kg > spec.lower_mass_kg &&
                        *birth.target_mean_mass_kg < spec.upper_mass_kg,
                InvalidInput, "EQMOM targeted birth requires an interior finite Beta mass.");
        const auto coordinate = EqmomSegmentCoordinate{work.schema, r};
        const double representative = coordinate.local_to_physical_mass_kg(component.local_mean);
        require(schema.segment_supports_mass(r, representative), SupportViolation,
            "EQMOM birth mean is outside its declared segment.");
        const auto exact = birth.target_mean_mass_kg
                               ? beta_birth_moments(component)
                               : eqmom_restricted_moments(spec.kernel, component, 0, local_upper(spec));
        if (birth.target_mean_mass_kg)
            require(positive_beta_moments(std::span{exact}.first(schema.moment_width(r))), IntegrationFailure,
                "EQMOM targeted birth integrated moments cannot be resolved.");
        add_block(schema, work.endpoint, r, exact);
        add_block(schema, work.created, r, exact);
        work.born += exact[0];
        const int units = coordinate.contraction_exponent(exact);
        Sum extensive_mass, replay_mass;
        coordinate.append_mass_to(extensive_mass, exact, units);
        std::vector<Measure> samples;
        std::vector<double> native_packets;
        try
        {
            samples = panel_rule(work.schema, r, component, 0, local_upper(spec), atomic);
        }
        catch (Failure& failure)
        {
            if (birth.target_mean_mass_kg)
            {
                std::ostringstream diagnostic;
                diagnostic << "EQMOM targeted Beta birth segment " << r << " with shapes "
                           << component.local_mean / component.width << " and "
                           << (1 - component.local_mean) / component.width << " on [0, 1]: " << failure.message;
                failure.message = diagnostic.str();
            }
            throw;
        }
        const auto record_samples = [&]
        {
            const std::size_t width = work.pre.moles.size();
            if (birth.target_mean_mass_kg)
                native_packets.resize(samples.size() * width);
            for (std::size_t i = 0; i < samples.size(); ++i)
            {
                const auto& p = samples[i];
                const double mass = coordinate.local_to_physical_mass_kg(p.local);
                require(schema.segment_supports_mass(r, mass), SupportViolation, "EQMOM birth sample left its segment.");
                if (birth.target_mean_mass_kg)
                    require(mass > spec.lower_mass_kg && mass < spec.upper_mass_kg, SupportViolation,
                        "EQMOM targeted birth sample rounded onto a physical cut.");
                ScaledMass::product({p.weight, mass}).append_to(replay_mass, units);
                const double material = scaled_material(work.schema, p.weight, mass);
                if (birth.target_mean_mass_kg)
                    eqmom_coordinate_detail::species_moles(schema, material,
                        std::span{native_packets}.subspan(i * width, width));
                else
                {
                    work.material({EqmomAllocationKind::Birth, p.weight, {}, {}, 0, 0, mass},
                        birth.counterpart, material);
                    work.product_destination(r, mass, p.weight);
                }
            }
        };
        try
        {
            record_samples();
        }
        catch (const std::invalid_argument&)
        {
            if (!birth.target_mean_mass_kg)
                throw;
            // Full support has a Gaussian rule for the same kernel. Use it
            // if individual adaptive tail packets cannot represent moles.
            // A source-rule support failure is handled before this retry.
            replay_mass = {};
            try
            {
                samples = gaussian_birth_replay(schema, r, component, exact);
                record_samples();
            }
            catch (const std::invalid_argument& error)
            {
                throw Failure{
                    IntegrationFailure, "EQMOM targeted Beta birth cannot represent full-support replay packets: " +
                                            std::string(error.what())};
            }
        }
        require(agrees(replay_mass.value(), extensive_mass.value(), roundoff), IntegrationFailure,
            "EQMOM birth replay did not reproduce the integrated material.");
        if (birth.target_mean_mass_kg)
            targeted_birth_material(work, birth, component.weight, units, extensive_mass, replay_mass,
                samples, native_packets);
    }
    return singleton;
}

struct FilmSample
{
    double alpha, equilibrium;
    double amount = 0., mass = 0.;
    bool exhausted = false;
    double per_bubble_amount = 0.;
};

// This table belongs to one full/first-half comparison within one cell.
// Stage-dependent film alpha, root and terminal decisions stay in each attempt.
class FilmCoefficientReuse
{
public:
    bool begin(const EqmomImplicitFilm& film)
    {
        // A library that cannot recognize hidden RTTI across images simply uses
        // the supplied callback with its ordinary evaluation semantics.
        const auto* law = film.values.target<eqmom_source_detail::FrozenMassFilmLaw>();
        if (std::exchange(first_, false))
        {
            if (!law)
                return false;
            law_ = *law;
            species_ = film.species;
            return true;
        }
        collect_ = false;
        return table_ && law && species_ == film.species && law_->matches(*law);
    }

    template<class Evaluate>
    EqmomFilmValues values(double mass, std::uint32_t regime, Evaluate&& evaluate)
    {
        if (!table_)
            table_ = std::make_unique<Table>();
        auto& table = *table_;
        const auto bits = std::bit_cast<std::uint64_t>(mass);
        constexpr auto mask = max_entries * 2 - 1;
        // Mix the significand and exponent before indexing the power-of-two table.
        auto hash = bits ^ (static_cast<std::uint64_t>(regime) << 32);
        hash ^= hash >> 33;
        hash *= 0xff51afd7ed558ccdULL;
        hash ^= hash >> 33;
        auto slot = static_cast<std::size_t>(hash) & mask;
        while (const auto index = table.index[slot])
        {
            const auto& entry = table.entries[index - 1];
            if (entry.mass_bits == bits && entry.regime == regime)
                return entry.values;
            slot = (slot + 1) & mask;
        }
        const auto values = evaluate();
        if (collect_ && table.size < max_entries)
        {
            table.entries[table.size++] = {bits, regime, values};
            table.index[slot] = static_cast<std::uint16_t>(table.size);
        }
        return values;
    }

private:
    static constexpr std::size_t max_entries = 512;
    struct Entry
    {
        std::uint64_t mass_bits;
        std::uint32_t regime;
        EqmomFilmValues values;
    };
    struct Table
    {
        // A nonzero index is installed only after storing its corresponding entry.
        Table() {}
        std::array<std::uint16_t, 2 * max_entries> index{};
        std::array<Entry, max_entries> entries;
        std::size_t size = 0;
    };
    std::unique_ptr<Table> table_;
    std::optional<eqmom_source_detail::FrozenMassFilmLaw> law_;
    SpeciesId species_{};
    bool first_ = true, collect_ = true;
};

EqmomFilmValues film_values(const SourceWork& work, const EqmomSecondaryPoint& point, FilmCoefficientReuse* reuse)
{
    const auto regime = work.schema.segments()[point.segment_index].law_regime_tag;
    const auto evaluate = [&]
    {
        const auto values = work.batch.film->values(point, regime);
        require(nonnegative(values.coefficient_m_per_s) && nonnegative(values.transfer_area_m2) &&
                    nonnegative(values.equilibrium_mol_per_m3),
            InvalidInput, "Invalid EQMOM frozen film properties.");
        return values;
    };
    return reuse ? reuse->values(point.physical_mass_kg, regime, evaluate) : evaluate();
}

struct FilmProbe
{
    double local, mass, alpha, equilibrium;
    Sum initial_drive;
};

struct FilmComponent
{
    struct Node
    {
        const FilmProbe* probe;
        double weight;
    };
    struct Panel
    {
        double lo, hi;
        std::vector<Node> nodes;
    };

    std::size_t segment, index, probe_index;
    const EqmomPrimaryComponent* component;
    std::vector<FilmProbe> probes;
    std::vector<Panel> panels;
    eqmom_source_detail::PositiveRuleCache positive_rules;
};

// A typical active attempt inserts about 350 probe nodes. Bound the pooled
// storage itself; a larger map keeps its ordinary allocation and lifetime.
class FilmProbeStorage final : public std::pmr::memory_resource
{
    alignas(std::max_align_t) std::array<std::byte, 24 * 1024> buffer;
    std::size_t used = 0;

    void* do_allocate(std::size_t bytes, std::size_t alignment) override
    {
        const auto size = std::max(bytes, std::size_t{1});
        auto space = buffer.size() - used;
        void* next = buffer.data() + used;
        if (std::align(alignment, size, next, space))
        {
            used = buffer.size() - space + size;
            return next;
        }
        return std::pmr::new_delete_resource()->allocate(bytes, alignment);
    }

    void do_deallocate(void* address, std::size_t bytes, std::size_t alignment) override
    {
        const std::less<const void*> before;
        if (before(address, buffer.data()) || !before(address, buffer.data() + buffer.size()))
            std::pmr::new_delete_resource()->deallocate(address, bytes, alignment);
    }

    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override { return this == &other; }

public:
    FilmProbeStorage() = default;
    FilmProbeStorage(const FilmProbeStorage&) = delete;
    FilmProbeStorage& operator=(const FilmProbeStorage&) = delete;
};

// The canonical predecessor quadrature remains the thermal state anchor.
// These positive restricted rules are donor atoms for the film allocations only.
class ContinuousFilm
{
    struct Partition
    {
        Cuts cuts;
        bool has_lower_cut = false;
    };
    struct RoutedNode
    {
        const FilmProbe* probe;
        double weight, mass;
    };

public:
    ContinuousFilm(const SourceWork& w, std::size_t s, double old_moles, FilmCoefficientReuse* reuse)
        : work(w), law(*w.batch.film), coefficient_reuse(reuse), available(old_moles),
          molar_mass(w.schema.catalog().species()[s].molarMass), lower(w.schema.segments().front().lower_mass_kg),
          limit(w.overlap ? w.pre.moles[s] : old_moles + w.pre.moles[s]), species(s)
    {
        const std::size_t donors = work.overlap ? work.schema.segments().size() : 1;
        if (work.overlap)
        {
            allow_acceleration = false;
            for_each_support_edge(work.schema,
                [&](double kg)
                {
                    if (std::isfinite(kg))
                        edges.push_back(kg);
                });
            sort_cuts(edges);
        }
        for (std::size_t r = 0; r < donors; ++r)
        {
            const auto coordinate = EqmomSegmentCoordinate{work.schema, r};
            const auto& spec = work.schema.segments()[r];
            const auto& inverted = work.pre.inversion.segments[r];
            const auto primary = std::span{inverted.components}.first(inverted.active_components);
            for (std::size_t i = 0; i < primary.size(); ++i)
            {
                const auto& kernel = primary[i];
                if (!(kernel.width > 0))
                    continue;
                const auto [lower_local, upper_local] = represented_support(spec.kernel, kernel);
                FilmComponent entry{r, i, rates.size(), &kernel, {}, {}, {lower_local, upper_local, {}}};
                rates.emplace_back(&probe_storage);
                Cuts knots{lower_local, kernel.local_mean, upper_local};
                for (const auto& p : work.pre.rule.segment(r))
                    if (p.primary_component_index == i)
                        cut(knots, lower_local, upper_local, p.local_coordinate);
                for (const double kg : edges)
                    if (spec.lower_mass_kg < kg && kg < spec.upper_mass_kg)
                        cut(knots, lower_local, upper_local, coordinate.physical_mass_kg_to_local(kg));
                sort_cuts(knots);
                for (std::size_t j = 0; j < knots.size(); ++j)
                {
                    if (j)
                        entry.probes.push_back(probe(entry, std::midpoint(knots[j - 1], knots[j])));
                    entry.probes.push_back(probe(entry, knots[j]));
                }
                components.push_back(std::move(entry));
            }
        }
        if (work.overlap)
            for (const auto& point : work.pre.rule.points)
                if (point.is_dirac)
                    atoms.emplace_back(&point, freeze_probe(point));
    }

    bool crosses_lower(double dissolved, std::span<const FilmSample> frozen)
    {
        for (const auto& component : components)
        {
            const auto below = [&](const auto& p) { return endpoint(p, dissolved) < lower; };
            if (!std::ranges::any_of(component.probes, below) ||
                !std::ranges::any_of(component.probes, [&](const auto& p) { return !below(p); }))
                continue;
            Cuts cuts;
            const auto mass_at = [&](const FilmProbe& p) { return endpoint(p, dissolved); };
            const auto masses = probe_values(component, mass_at);
            if (allow_acceleration && std::ranges::is_sorted(masses))
            {
                try
                {
                    allow_acceleration = preimages(component, masses, mass_at, lower, cuts, true);
                }
                catch (const Failure&)
                {
                    allow_acceleration = false;
                }
                catch (const std::invalid_argument&)
                {
                    allow_acceleration = false;
                }
                catch (const std::out_of_range&)
                {
                    allow_acceleration = false;
                }
            }
            else
                allow_acceleration = false;
            if (!allow_acceleration)
            {
                cuts.clear();
                preimages(component, masses, mass_at, lower, cuts, false);
            }
            if (cuts.size() != 1)
                return true;
            const auto& kernel = *component.component;
            const auto full = eqmom_restricted_moments(EqmomKernelKind::Beta, kernel, 0., 1.);
            const bool left_exits = below(component.probes.front());
            const auto left = eqmom_restricted_moments(EqmomKernelKind::Beta, kernel, 0., cuts.front());
            const auto right = eqmom_restricted_moments(EqmomKernelKind::Beta, kernel, cuts.front(), 1.);
            if (left != full && right != full)
                return true;
            const bool represented_exit = left == full ? left_exits : !left_exits;
            // Keep the frozen rule when the cut is in a tail that contributes
            // no represented raw moment and the existing samples agree.
            for (std::size_t i = 0; i < frozen.size(); ++i)
            {
                const auto& p = work.pre.rule.points[i];
                const double mass = frozen[i].alpha > 0 ? frozen[i].mass : p.physical_mass_kg;
                if (p.segment_index == 0 && p.primary_component_index == component.index &&
                    ((mass < lower) != represented_exit))
                    return true;
            }
        }
        return false;
    }

    double solve(double initial, std::vector<EqmomSecondaryPoint>& points, std::vector<FilmSample>& samples)
    {
        // The bracket contains the entire original native species inventory.
        // Atomic jumps are retained. If one skips zero, no continuous root
        // can certify that substep and the source integrator can refine it.
        require(nonnegative(limit), IntegrationFailure, "Unrepresentable EQMOM continuous film inventory.");
        if (allow_acceleration)
        {
            try
            {
                if (const auto solved = solve_bracketed(initial, points, samples, true))
                    return *solved;
            }
            catch (const Failure&)
            {
                // The original discrete solve remains authoritative on an
                // unrepresentable trial or a failed panel certificate.
            }
            catch (const std::invalid_argument&)
            {
                // An analytic restriction or an extra probe can be unresolved.
            }
            catch (const std::out_of_range&)
            {
                // A tabulated law can also reject a speculative abscissa.
            }
        }
        if (const auto solved = solve_bracketed(initial, points, samples, false))
        {
            const double stock = work.overlap ? available + *solved : *solved;
            require(nonnegative(stock), IntegrationFailure, "Unrepresentable EQMOM continuous film dissolved stock.");
            return stock;
        }
        throw Failure{IntegrationFailure, "EQMOM continuous film has no certified dissolved root."};
    }

private:
    const SourceWork& work;
    const EqmomImplicitFilm& law;
    FilmCoefficientReuse* coefficient_reuse;
    double available, molar_mass, lower, limit;
    std::size_t species;
    bool allow_acceleration = true;
    Cuts edges;
    std::vector<FilmComponent> components;
    std::vector<std::pair<const EqmomSecondaryPoint*, FilmProbe>> atoms;
    // Probes live through both root methods. A map rehash preserves references to
    // them, and the attempt releases all node storage together after the solve.
    FilmProbeStorage probe_storage;
    mutable std::vector<std::pmr::unordered_map<double, FilmProbe>> rates;

    bool converged(double residual, double dissolved) const
    {
        constexpr double epsilon = std::numeric_limits<double>::epsilon();
        const double scale =
            work.overlap ? std::max(work.pre.moles[species], std::abs(dissolved)) : std::max(available, dissolved);
        return std::abs(residual) <= 8 * epsilon * scale;
    }

    std::optional<double> solve_bracketed(
        double initial, std::vector<EqmomSecondaryPoint>& points, std::vector<FilmSample>& samples, bool accelerated)
    {
        // An overlap trial is the change in dissolved moles. Keep the increment on its
        // own binary64 scale even if the published liquid stock rounds to its old value.
        double lo = work.overlap ? -available : 0., hi = limit;
        double dissolved = std::clamp(initial, lo, hi);
        double last = dissolved, last_residual = 0.;
        std::vector<Partition> partitions(components.size());
        for (unsigned iteration = 0; iteration < 80; ++iteration)
        {
            if (!locate_panels(dissolved, partitions, accelerated))
                return {};
            const auto [residual, slope] = evaluate(dissolved, partitions, points, samples, accelerated);
            if (converged(residual, dissolved))
            {
                if (accelerated && !converged(evaluate(dissolved, partitions, points, samples, false).first, dissolved))
                    return {};
                certify_predecessor(points);
                return dissolved;
            }
            if (residual < 0)
                lo = dissolved;
            else
                hi = dissolved;
            const double secant = iteration && residual != last_residual
                ? dissolved - residual * ((dissolved - last) / (residual - last_residual))
                : dissolved - residual / slope;
            last = dissolved;
            last_residual = residual;
            if (std::nextafter(lo, hi) >= hi)
                break;
            dissolved = lo < secant && secant < hi ? secant : std::midpoint(lo, hi);
        }
        return {};
    }

    static std::pair<double, double> represented_support(EqmomKernelKind kind, const EqmomPrimaryComponent& kernel)
    {
        const double mean = kernel.local_mean, width = kernel.width;
        if (kind == EqmomKernelKind::ShiftedGamma)
        {
            const double tail = std::numeric_limits<double>::infinity();
            const auto full = eqmom_restricted_moments(kind, kernel, 0., tail);
            for (double extent = 16 * std::max(width, std::sqrt(mean) * std::sqrt(width));
                std::isfinite(mean + extent) && extent > 0; extent *= 2)
            {
                const double hi = mean + extent;
                if (hi > mean && eqmom_restricted_moments(kind, kernel, 0., hi) == full)
                    return {0., hi};
            }
            throw Failure{IntegrationFailure, "EQMOM film could not bound the represented Gamma tail."};
        }
        const double deviation = std::sqrt(mean * (1 - mean)) * std::sqrt(width / (1 + width));
        const auto full = eqmom_restricted_moments(EqmomKernelKind::Beta, kernel, 0., 1.);
        for (double radius = 8 * deviation; radius > 0 && radius < 1.; radius *= 1.5)
        {
            const double lo = std::max(0., mean - radius);
            const double hi = std::min(1., mean + radius);
            // Omit only tails whose removal leaves every represented
            // raw order exactly unchanged, including count and cubic mass.
            if (eqmom_restricted_moments(EqmomKernelKind::Beta, kernel, lo, hi) == full)
                return {lo, hi};
        }
        return {0., 1.};
    }

    const FilmProbe& probe(const FilmComponent& component, double local) const
    {
        auto& values_at = rates[component.probe_index];
        if (const auto found = values_at.find(local); found != values_at.end())
            return found->second;
        const auto coordinate = EqmomSegmentCoordinate{work.schema, component.segment};
        const double mass = coordinate.local_to_physical_mass_kg(local);
        require(nonnegative(mass), IntegrationFailure, "EQMOM continuous film has an unresolved physical abscissa.");
        // A probe at the excluded zero endpoint uses the first positive kg for the law.
        const double law_mass = mass == 0 ? std::numeric_limits<double>::denorm_min() : mass;
        const double law_local = mass == 0 ? coordinate.physical_mass_kg_to_local(law_mass) : local;
        auto p = freeze_probe({component.segment, component.index, law_mass, law_local, 1., false});
        p.local = local;
        p.mass = mass;
        return values_at.emplace(local, p).first->second;
    }

    FilmProbe freeze_probe(const EqmomSecondaryPoint& point) const
    {
        const auto values = film_values(work, point, coefficient_reuse);
        const double alpha = (work.batch.duration_s / law.liquid_volume_m3) * values.coefficient_m_per_s *
                             values.transfer_area_m2;
        require(nonnegative(alpha), IntegrationFailure, "Unrepresentable EQMOM continuous film coefficient.");
        FilmProbe probe{point.local_coordinate, point.physical_mass_kg, alpha, values.equilibrium_mol_per_m3, {}};
        if (work.overlap && alpha > 0)
        {
            const double equilibrium_moles = law.liquid_volume_m3 * probe.equilibrium;
            if (std::isfinite(equilibrium_moles))
            {
                probe.initial_drive += available;
                probe.initial_drive += -equilibrium_moles;
                probe.initial_drive += std::fma(-law.liquid_volume_m3, probe.equilibrium, equilibrium_moles);
            }
            else
                probe.initial_drive += std::fma(-law.liquid_volume_m3, probe.equilibrium, available);
        }
        return probe;
    }

    double driving_force(const FilmProbe& p, double dissolved) const
    {
        if (!work.overlap)
            return std::fma(-law.liquid_volume_m3, p.equilibrium, dissolved);
        if (p.alpha == 0)
            return 0.;
        Sum drive = p.initial_drive;
        drive += dissolved;
        return drive.value();
    }

    double endpoint(const FilmProbe& p, double dissolved) const
    {
        const double mass = std::fma(p.alpha * driving_force(p, dissolved), molar_mass, p.mass);
        require(std::isfinite(mass), IntegrationFailure, "EQMOM continuous film resize is nonfinite.");
        return mass;
    }

    bool has_zero_origin_cubic_destination() const
    {
        return work.overlap && lower == 0 &&
               work.schema.segment_coordinate(0) == EqmomCoordinateKind::CubeRootPhysicalMass;
    }

    template<class ValueAt>
    static std::vector<double> probe_values(const FilmComponent& component, ValueAt value_at)
    {
        std::vector<double> values;
        values.reserve(component.probes.size());
        for (const auto& point : component.probes)
            values.push_back(value_at(point));
        return values;
    }

    template<class ValueAt>
    bool preimages(const FilmComponent& component, std::span<const double> values, ValueAt value_at, double boundary,
        Cuts& cuts, bool accelerated, std::span<const FilmProbe> brackets = {},
        double panel_lo = std::numeric_limits<double>::quiet_NaN(),
        double panel_hi = std::numeric_limits<double>::quiet_NaN()) const
    {
        if (brackets.empty())
            brackets = component.probes;
        const double lower_bound = std::isfinite(panel_lo) ? panel_lo : brackets.front().local;
        const double upper_bound = std::isfinite(panel_hi) ? panel_hi : brackets.back().local;
        for (std::size_t j = 1; j < brackets.size(); ++j)
        {
            auto left = brackets[j - 1].local;
            auto right = brackets[j].local;
            double left_value = values[j - 1], right_value = values[j];
            const bool below = left_value < boundary;
            if (below == (right_value < boundary))
                continue;
            double f_left = left_value - boundary, f_right = right_value - boundary;
            int last_side = 0;
            unsigned interpolation_attempts = 0;
            while (std::nextafter(left, right) < right)
            {
                double mid = std::midpoint(left, right);
                if (accelerated && interpolation_attempts++ < 16)
                {
                    const double scale = std::max(std::abs(f_left), std::abs(f_right));
                    const double fraction = (f_left / scale) / ((f_left / scale) - (f_right / scale));
                    double secant = std::lerp(left, right, fraction);
                    // A rounded secant can land on the endpoint of a flat
                    // residual. Test its interior neighbor before bisecting.
                    if (secant == right && last_side != 1)
                        secant = std::nextafter(right, left);
                    if (left < secant && secant < right)
                        mid = secant;
                }
                const double value = value_at(probe(component, mid));
                const auto [min, max] = std::minmax(left_value, right_value);
                if (accelerated && !(min <= value && value <= max))
                    return false;
                if ((value < boundary) == below)
                {
                    left = mid;
                    left_value = value;
                    f_left = value - boundary;
                    f_right *= last_side == -1 ? .5 : 1.;
                    last_side = -1;
                }
                else
                {
                    right = mid;
                    right_value = value;
                    f_right = value - boundary;
                    f_left *= last_side == 1 ? .5 : 1.;
                    last_side = 1;
                }
            }
            film_cut(cuts, lower_bound, upper_bound, std::midpoint(left, right));
        }
        return true;
    }

    bool locate_panels(double dissolved, std::span<Partition> partitions, bool accelerated) const
    {
        const auto mass_at = [&](const FilmProbe& p) { return endpoint(p, dissolved); };
        const auto drive_at = [&](const FilmProbe& p) { return driving_force(p, dissolved); };
        for (std::size_t i = 0; i < components.size(); ++i)
        {
            const auto& component = components[i];
            const auto masses = probe_values(component, mass_at);
            if (accelerated && !std::ranges::is_sorted(masses))
                return false;
            auto& [cuts, has_lower_cut] = partitions[i];
            cuts.assign({component.probes.front().local, component.probes.back().local});
            if (!preimages(component, masses, mass_at, lower, cuts, accelerated))
                return false;
            const auto lower_partitions = cuts.size();
            has_lower_cut = lower_partitions == 3;
            if (work.overlap)
            {
                const auto mapping = EqmomSegmentCoordinate{work.schema, component.segment};
                for (const double kg : edges)
                {
                    if (component.probes.front().mass < kg && kg < component.probes.back().mass)
                        film_cut(cuts, component.probes.front().local, component.probes.back().local,
                            mapping.physical_mass_kg_to_local(kg));
                    if (kg != lower && !preimages(component, masses, mass_at, kg, cuts, accelerated))
                        return false;
                }
            }
            else
            {
                for (const auto& segment : work.schema.segments().subspan(1))
                    if (!preimages(component, masses, mass_at, segment.lower_mass_kg, cuts, accelerated))
                        return false;
                const double upper = work.schema.segments().back().upper_mass_kg;
                if (std::isfinite(upper) && !preimages(component, masses, mass_at, upper, cuts, accelerated))
                    return false;
            }
            if (accelerated && (lower_partitions > 3 || cuts.size() != lower_partitions))
                return false;

            // The gross legs have a kink at zero transfer even when the
            // signed balance and physical moments remain smooth.
            double min_drive = 0., max_drive = 0.;
            for (const auto& point : component.probes)
                if (point.alpha > 0)
                {
                    const double drive = drive_at(point);
                    min_drive = std::min(min_drive, drive);
                    max_drive = std::max(max_drive, drive);
                }
            if (min_drive < 0 && max_drive > 0)
            {
                const auto drives = probe_values(component, drive_at);
                const auto mass_partitions = cuts.size();
                if (!preimages(component, drives, drive_at, 0., cuts, accelerated))
                {
                    cuts.resize(mass_partitions);
                    preimages(component, drives, drive_at, 0., cuts, false);
                }
            }
            sort_cuts(cuts);
        }
        return true;
    }

    std::vector<Measure> restricted_rule(FilmComponent& component, double lo, double hi, unsigned retries,
        bool at_zero_lower = false, bool at_zero_upper = false) const
    {
        const auto kind = work.schema.segments()[component.segment].kernel;
        const auto coordinate = EqmomSegmentCoordinate{work.schema, component.segment};
        try
        {
            if (at_zero_lower || at_zero_upper)
                return eqmom_source_detail::mapped_zero_positive_rule(
                    kind, *component.component, lo, hi, coordinate, at_zero_lower, at_zero_upper);
            return eqmom_source_detail::cached_positive_rule(
                kind, *component.component, lo, hi, coordinate, component.positive_rules);
        }
        catch (const std::invalid_argument& failure)
        {
            // A cut just above zero can leave a steep density on an
            // interior panel. Resolve its small-scale variation separately
            // using the same positive-rule and native-moment certificates.
            const double mid = lo > 0 && lo < hi / 16 ? std::sqrt(lo) * std::sqrt(hi) : std::midpoint(lo, hi);
            if (retries > 0 && lo < mid && mid < hi)
            {
                auto left = restricted_rule(component, lo, mid, retries - 1, at_zero_lower, false);
                auto right = restricted_rule(component, mid, hi, retries - 1, false, at_zero_upper);
                left.insert(left.end(), right.begin(), right.end());
                return left;
            }
            std::ostringstream diagnostic;
            diagnostic.precision(17);
            diagnostic << failure.what() << " Film panel [" << lo << ',' << hi << "] with weight="
                       << component.component->weight << " mean=" << component.component->local_mean
                       << " width=" << component.component->width
                       << " start_s=" << work.batch.start_time_s << " dt_s=" << work.batch.duration_s;
            throw Failure{IntegrationFailure, std::move(diagnostic).str()};
        }
    }

    std::vector<RoutedNode> routed_nodes(
        FilmComponent& component, double lo, double hi, double dissolved, unsigned remaining) const
    {
        // At a simple zero of the mapped kg, the new cubic coordinate varies
        // as the cube root of distance from the donor cut. Cluster also when
        // a zero just outside the panel makes the mapped coordinate steep.
        bool at_lower = false, at_upper = false;
        if (has_zero_origin_cubic_destination())
        {
            const double middle = endpoint(probe(component, std::midpoint(lo, hi)), dissolved);
            if (middle > 0)
            {
                at_lower = endpoint(probe(component, lo), dissolved) < middle / 4;
                at_upper = endpoint(probe(component, hi), dissolved) < middle / 4;
            }
        }
        const auto nodes = restricted_rule(component, lo, hi, remaining, at_lower, at_upper);
        std::vector<RoutedNode> points;
        points.reserve(nodes.size());
        for (const auto& node : nodes)
        {
            const auto& p = probe(component, node.local);
            points.push_back({&p, node.weight, endpoint(p, dissolved)});
        }
        return points;
    }

    std::vector<double> routed_signature(const FilmComponent& component, std::span<const RoutedNode> nodes) const
    {
        const auto orders = work.schema.total_moment_width();
        const auto joins = work.forward.size();
        MomentSums sums(orders + 4 * joins + 5);
        for (const auto& node : nodes)
        {
            const auto& p = *node.probe;
            const double mass = std::max(0., node.mass);
            const auto route = work.overlap->route(component.segment, p.mass, mass, node.weight);
            const auto traffic = [&](std::size_t recipient, double weight)
            {
                for_each_join(component.segment, recipient,
                    [&](std::size_t join, bool forward)
                    {
                        const auto offset = orders + 4 * join + (forward ? 0 : 2);
                        sums[offset] += weight;
                        add_product(sums[offset + 1], weight, work.overlap->crossing_mass_kg(join, p.mass, mass));
                    });
            };
            route.for_each(
                [&](std::size_t r, double weight)
                {
                    const auto local = mass == p.mass
                                           ? p.local
                                           : EqmomSegmentCoordinate{work.schema, r}.physical_mass_kg_to_local(mass);
                    add_atom(work.schema, sums, r, local, weight);
                    traffic(r, weight);
                });
            const auto material = orders + 4 * joins;
            if (route.outlet == OverlapOutlet::Lower)
            {
                sums[material + 2] += node.weight;
                add_product(sums[material + 3], node.weight, p.mass);
            }
            else
            {
                const double change = mass - p.mass;
                add_product(sums[material + (change < 0)], node.weight, std::abs(change));
                if (route.outlet == OverlapOutlet::Upper)
                {
                    sums[material + 4] += node.weight;
                    traffic(work.schema.segments().size() - 1, node.weight);
                }
            }
        }
        return values(sums);
    }

    Cuts resolve_interior_breaks(const FilmComponent& component, std::span<const RoutedNode> fine, double lo,
        double hi, double dissolved) const
    {
        Cuts cuts;
        if (fine.size() < 2)
            return cuts;
        const auto [least, greatest] = std::ranges::minmax_element(fine, {}, &RoutedNode::mass);
        const auto mass_at = [&](const FilmProbe& p) { return endpoint(p, dissolved); };
        const auto drive_at = [&](const FilmProbe& p) { return driving_force(p, dissolved); };
        std::vector<FilmProbe> brackets;
        std::vector<double> masses, drives;
        brackets.reserve(fine.size());
        masses.reserve(fine.size());
        drives.reserve(fine.size());
        for (const auto& node : fine)
        {
            brackets.push_back(*node.probe);
            masses.push_back(node.mass);
            drives.push_back(drive_at(*node.probe));
        }
        for (const double kg : edges)
            if (least->mass < kg && kg <= greatest->mass)
                preimages(component, masses, mass_at, kg, cuts, false, brackets, lo, hi);
        const auto [min_drive, max_drive] = std::ranges::minmax(drives);
        if (min_drive < 0 && max_drive > 0)
            preimages(component, drives, drive_at, 0., cuts, false, brackets, lo, hi);
        sort_cuts(cuts);
        return cuts;
    }

    std::vector<RoutedNode> routed_rule(FilmComponent& component, double lo, double hi, double dissolved,
        unsigned remaining, std::vector<RoutedNode> coarse) const
    {
        if (coarse.empty())
            return coarse;
        const double mid = std::midpoint(lo, hi);
        if (!(remaining > 0 && lo < mid && mid < hi))
        {
            std::ostringstream diagnostic;
            diagnostic.precision(std::numeric_limits<double>::max_digits10);
            diagnostic << "EQMOM film quadrature did not resolve destination moments and gross join transfers on donor "
                       << component.segment << ", primary " << component.index << ", panel [" << lo << ", " << hi
                       << "] at dissolved increment " << dissolved << '.';
            throw Failure{IntegrationFailure, std::move(diagnostic).str()};
        }
        auto left = routed_nodes(component, lo, mid, dissolved, remaining - 1);
        auto right = routed_nodes(component, mid, hi, dissolved, remaining - 1);
        std::vector<RoutedNode> fine;
        fine.reserve(left.size() + right.size());
        fine.insert(fine.end(), left.begin(), left.end());
        fine.insert(fine.end(), right.begin(), right.end());
        auto breaks = resolve_interior_breaks(component, fine, lo, hi, dissolved);
        if (!breaks.empty())
        {
            fine.clear();
            breaks.push_back(hi);
            for (const double end : breaks)
            {
                auto rule = routed_rule(component, lo, end, dissolved, remaining - 1,
                    routed_nodes(component, lo, end, dissolved, remaining - 1));
                fine.insert(fine.end(), rule.begin(), rule.end());
                lo = end;
            }
            return fine;
        }
        if (same_signature(routed_signature(component, coarse), routed_signature(component, fine),
                work.controls.integration_relative_tolerance))
            return fine;
        left = routed_rule(component, lo, mid, dissolved, remaining - 1, std::move(left));
        right = routed_rule(component, mid, hi, dissolved, remaining - 1, std::move(right));
        left.insert(left.end(), right.begin(), right.end());
        return left;
    }

    std::pair<double, double> evaluate(double dissolved, std::span<const Partition> partitions,
        std::vector<EqmomSecondaryPoint>& points, std::vector<FilmSample>& samples, bool trial)
    {
        points.clear();
        samples.clear();
        Sum balance, slope;
        FilmMaterial material;
        balance += dissolved;
        if (!work.overlap)
            balance += -available;
        slope += 1.;
        const auto add = [&](const EqmomSecondaryPoint& point, const FilmProbe& p, double mass)
        {
            const bool exhausted = mass <= 0 && p.alpha > 0;
            if (!trial)
            {
                const double exchange = p.alpha * driving_force(p, dissolved);
                const double per_bubble = exhausted ? -(point.physical_mass_kg / molar_mass) : exchange;
                const double amount = point.weight * per_bubble;
                points.push_back(point);
                samples.push_back({p.alpha, p.equilibrium, amount, exhausted ? 0. : mass, exhausted, per_bubble});
            }
            material.add(point.weight, point.physical_mass_kg, exhausted ? 0. : mass, lower, work.overlap.has_value());
            if (mass >= lower && !(work.overlap && mass == lower && mass < point.physical_mass_kg))
                slope += point.weight * p.alpha;
            return mass;
        };
        for (std::size_t i = 0; i < components.size(); ++i)
        {
            auto& component = components[i];
            const auto coordinate = EqmomSegmentCoordinate{work.schema, component.segment};
            const auto kind = work.schema.segments()[component.segment].kernel;
            const auto& [cuts, has_lower_cut] = partitions[i];
            std::vector<FilmComponent::Panel> panels;
            panels.reserve(cuts.size() - 1);
            for (std::size_t j = 1; j < cuts.size(); ++j)
            {
                const double lo = cuts[j - 1], hi = cuts[j];
                if (work.overlap)
                {
                    const auto depth = work.controls.max_panel_refinements;
                    auto coarse = routed_nodes(component, lo, hi, dissolved, depth);
                    for (const auto& node : routed_rule(component, lo, hi, dissolved, depth, std::move(coarse)))
                    {
                        const auto& p = *node.probe;
                        add({component.segment, component.index, p.mass, p.local, node.weight, false}, p, node.mass);
                    }
                    continue;
                }
                const double representative = endpoint(probe(component, std::midpoint(lo, hi)), dissolved);
                // A monotone map with one lower cut has no surviving mass or
                // fixed-route slope on its left panel. Debit the original kg.
                if (trial && has_lower_cut && representative < lower)
                {
                    const auto moments = eqmom_restricted_moments(kind, *component.component, lo, hi);
                    if (moments[0] == 0 && std::ranges::any_of(moments, [](double m) { return m > 0; }))
                        throw Failure{IntegrationFailure, "EQMOM lower-exit count underflowed."};
                    material.subtract_lower_exit_mass(coordinate, moments);
                    continue;
                }
                auto& panel = panels.emplace_back(lo, hi);
                const auto previous = std::ranges::find_if(component.panels, [=](const auto& saved)
                    { return saved.lo == lo && saved.hi == hi; });
                if (previous != component.panels.end())
                {
                    panel.nodes = std::move(previous->nodes);
                    component.panels.erase(previous);
                }
                else
                {
                    // Native weight matching applies to the entire restriction.
                    // The unchanged abscissae can still retain their film probes.
                    std::span<const FilmComponent::Node> cached;
                    const auto previous_survivors = std::ranges::find(component.panels, hi, &FilmComponent::Panel::hi);
                    if (previous_survivors != component.panels.end())
                        cached = previous_survivors->nodes;
                    for (const auto& node : restricted_rule(component, lo, hi, work.controls.max_panel_refinements))
                    {
                        while (!cached.empty() && cached.front().probe->local < node.local)
                            cached = cached.subspan(1);
                        const auto* p = !cached.empty() && cached.front().probe->local == node.local
                                            ? cached.front().probe
                                            : &probe(component, node.local);
                        panel.nodes.push_back({p, node.weight});
                    }
                }
                for (const auto& node : panel.nodes)
                {
                    const auto& p = *node.probe;
                    const EqmomSecondaryPoint point{
                        component.segment, component.index, p.mass, p.local, node.weight, false};
                    const double mass = add(point, p, endpoint(p, dissolved));
                    require((mass < lower) == (representative < lower), IntegrationFailure,
                        "EQMOM continuous film panel straddles the lower boundary.");
                    require(work.schema.owning_segment(mass) == work.schema.owning_segment(representative),
                        IntegrationFailure, "EQMOM continuous film panel straddles a segment boundary.");
                }
            }
            component.panels = std::move(panels);
        }
        if (work.overlap)
            for (const auto& [point, node] : atoms)
                add(*point, node, endpoint(node, dissolved));
        else
            for (const auto& p : work.pre.rule.points)
            {
                if (p.segment_index == 0 &&
                    work.pre.inversion.segments[0].components[p.primary_component_index].width > 0)
                    continue;
                const auto node = freeze_probe(p);
                add(p, node, endpoint(node, dissolved));
            }
        for (const auto& group : material.groups(work.schema, species))
            balance += group.family_moles;
        return {balance.value(), slope.value()};
    }

    void certify_predecessor(std::span<const EqmomSecondaryPoint> points) const
    {
        MomentSums reconstructed(work.schema.total_moment_width());
        for (const auto& point : points)
            add_atom(work.schema, reconstructed, point.segment_index, point.local_coordinate, point.weight);
        for (std::size_t k = 0; k < reconstructed.size(); ++k)
            require(agrees(reconstructed[k].value(), work.pre.moments.moments[k], roundoff), IntegrationFailure,
                "EQMOM continuous film panels do not reproduce the predecessor moments.");
    }
};

void film(SourceWork& work, const CellSpeciesState& initial, FilmCoefficientReuse* reuse)
{
    work.exact_film_identity = work.overlap.has_value();
    const auto& law = *work.batch.film;
    const auto& schema = work.schema;
    const auto& catalog = schema.catalog();
    const std::size_t species = catalog.index(law.species);
    for (std::size_t s = 0; s < schema.mass_fractions().size(); ++s)
        require((schema.mass_fractions()[s] > 0) == (s == species), InvalidInput,
            "EQMOM implicit film requires a pure transferred species.");
    require(catalog.allows(law.species, SpeciesPhase::Dissolved), InvalidInput,
        "The EQMOM film species must be allowed in Dissolved.");
    const double available = initial.amount(catalog, law.species, SpeciesPhase::Dissolved);
    const double molar_mass = catalog.species()[species].molarMass;
    const auto* lower_outlet = work.batch.lower_outlet
        ? std::get_if<EqmomPhaseExchange>(&*work.batch.lower_outlet) : nullptr;
    const bool complete_dissolution = lower_outlet && *lower_outlet == EqmomPhaseExchange::Dissolved;
    if (reuse && !reuse->begin(law))
        reuse = nullptr;
    std::vector<FilmSample> samples;
    std::size_t active = 0;
    if (!work.overlap)
        for (const auto& point : work.pre.rule.points)
        {
            const auto values = film_values(work, point, reuse);
            const double alpha = ((work.batch.duration_s / law.liquid_volume_m3) * point.weight) *
                                 values.coefficient_m_per_s * values.transfer_area_m2;
            require(nonnegative(alpha), IntegrationFailure, "Unrepresentable EQMOM film coefficient.");
            samples.push_back({alpha, values.equilibrium_mol_per_m3});
            active += alpha > 0;
        }

    if (active == 0 && (!work.overlap || work.pre.number == 0))
    {
        for (std::size_t k = 0; k < work.endpoint.size(); ++k)
            work.endpoint[k] += work.pre.moments.moments[k];
        return;
    }

    if ((complete_dissolution || work.overlap) && work.retain_replay)
        work.record.dissolved_film = EqmomDissolvedFilmReceipt{law.species};
    Sum released;
    double solved = available;
    while (active > 0 && !work.overlap)
    {
        double largest_alpha = 1;
        for (const auto& sample : samples)
            if (!sample.exhausted)
                largest_alpha = std::max(largest_alpha, sample.alpha);
        Sum denominator, dissolved_endpoint;
        denominator += 1 / largest_alpha;
        dissolved_endpoint += available / largest_alpha;
        for (const double part : released.components())
            dissolved_endpoint += part / largest_alpha;
        for (const auto& sample : samples)
            if (!sample.exhausted)
            {
                const double coefficient = sample.alpha / largest_alpha;
                denominator += coefficient;
                add_product(dissolved_endpoint, coefficient * law.liquid_volume_m3, sample.equilibrium);
            }
        solved = dissolved_endpoint.value() / denominator.value();
        require(nonnegative(solved), IntegrationFailure, "Unrepresentable EQMOM implicit dissolved endpoint.");

        for (std::size_t i = 0; i < samples.size(); ++i)
        {
            auto& local = samples[i];
            if (local.exhausted || !(local.alpha > 0))
                continue;
            const auto& p = work.pre.rule.points[i];
            // Recenter at this sample's equilibrium to retain the transfer even
            // when the rounded dissolved endpoint is indistinguishable from equilibrium.
            const double response = (local.alpha / largest_alpha) / denominator.value();
            Sum transfer;
            transfer += response * std::fma(-law.liquid_volume_m3, local.equilibrium, available);
            for (const double part : released.components())
                add_product(transfer, response, part);
            for (const auto& other : samples)
                if (!other.exhausted)
                {
                    const double difference = (other.equilibrium - local.equilibrium) * law.liquid_volume_m3;
                    add_product(transfer, response * other.alpha, difference);
                }
            local.amount = transfer.value();
            local.mass = std::fma(local.amount / p.weight, molar_mass, p.physical_mass_kg);
            require(std::isfinite(local.mass), IntegrationFailure, "EQMOM implicit film resize is nonfinite.");
            if (!complete_dissolution && local.mass < 0)
                throw Failure{SpeciesDonorOverdraw, "EQMOM implicit film exceeds the original bubble mass.",
                    EqmomDonorShortfall{p.segment_index, i, law.species, SpeciesPhase::Dispersed, -local.amount,
                        p.weight * (p.physical_mass_kg / molar_mass)}};
        }

        const auto prior_active = active;
        if (complete_dissolution)
            for (std::size_t i = 0; i < samples.size(); ++i)
            {
                auto& sample = samples[i];
                if (sample.exhausted || !(sample.alpha > 0))
                    continue;
                const auto& p = work.pre.rule.points[i];
                const double inventory = p.weight * (p.physical_mass_kg / molar_mass);
                if (sample.mass <= 0 || sample.amount <= -inventory)
                {
                    sample.exhausted = true;
                    sample.mass = 0.;
                    sample.amount = -inventory;
                    released += inventory;
                    --active;
                }
            }
        // Replacing an unlimited withdrawal with the available inventory
        // lowers the dissolved solution, so exhausted samples remain exhausted.
        if (active == prior_active)
            break;
        if (active == 0)
        {
            Sum endpoint = released;
            endpoint += available;
            solved = endpoint.value();
            require(nonnegative(solved), IntegrationFailure, "Unrepresentable EQMOM implicit dissolved endpoint.");
        }
    }
    std::vector<EqmomSecondaryPoint> continuous_points;
    std::span<const EqmomSecondaryPoint> points = work.pre.rule.points;
    if (work.overlap)
    {
        ContinuousFilm continuous(work, species, available, reuse);
        solved = continuous.solve(0., continuous_points, samples);
        points = continuous_points;
        if (work.retain_replay)
            work.record.dissolved_film->includes_lower_outlet = true;
    }
    else if (complete_dissolution &&
             schema.lower_boundary_policy() == EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum &&
             schema.segments().front().kernel == EqmomKernelKind::Beta)
    {
        ContinuousFilm continuous(work, species, available, reuse);
        if (continuous.crosses_lower(solved, samples))
        {
            solved = continuous.solve(solved, continuous_points, samples);
            points = continuous_points;
            if (work.retain_replay)
                work.record.dissolved_film->includes_lower_outlet = true;
        }
    }
    const bool grouped = !continuous_points.empty();
    FilmMaterial material;
    Sum net;
    const EqmomTransferCounterpart dissolved_counterpart = EqmomPhaseExchange::Dissolved;
    std::vector<double> packet(work.pre.moles.size());
    const double lower_mass = schema.segments().front().lower_mass_kg;
    bool all_exit_lower = work.overlap.has_value() || complete_dissolution ||
                          schema.lower_boundary_policy() == EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum;
    for (std::size_t i = 0; i < samples.size(); ++i)
    {
        const auto& p = points[i];
        const auto& local = samples[i];
        if (!(local.alpha > 0))
        {
            all_exit_lower = false;
            work.retain(p.segment_index, p.local_coordinate, p.weight);
            continue;
        }
        const double amount = local.amount;
        const double mass = local.mass;
        if (work.overlap && mass == p.physical_mass_kg)
        {
            all_exit_lower = false;
            work.retain(p.segment_index, p.local_coordinate, p.weight);
            continue;
        }
        work.exact_film_identity = false;
        // In a continuous panel, dividing a rounded native tail packet by
        // its tiny weight can lose the accuracy of the per-bubble solve.
        const double per_bubble = continuous_points.empty() ? amount / p.weight : local.per_bubble_amount;
        if (!agrees((mass - p.physical_mass_kg) / molar_mass, per_bubble, roundoff,
                std::abs(p.physical_mass_kg / molar_mass)))
        {
            if (continuous_points.empty())
                throw Failure{IntegrationFailure, "EQMOM film resize does not represent the solved material exchange."};
            std::ostringstream diagnostic;
            diagnostic.precision(17);
            diagnostic << "EQMOM film resize does not represent the solved material exchange. "
                       << "count=" << p.weight << " old_kg=" << p.physical_mass_kg << " new_kg=" << mass
                       << " native_moles=" << amount << " moles_per_bubble=" << per_bubble
                       << " start_s=" << work.batch.start_time_s << " dt_s=" << work.batch.duration_s;
            throw Failure{IntegrationFailure, std::move(diagnostic).str()};
        }
        work.debit(p.segment_index, p.local_coordinate, p.weight);
        const auto route = work.overlap
                               ? std::optional{work.overlap->route(p.segment_index, p.physical_mass_kg, mass, p.weight)}
                               : std::nullopt;
        const bool lower_exit = route ? route->outlet == OverlapOutlet::Lower : mass < lower_mass;
        const bool upper_exit = route && route->outlet == OverlapOutlet::Upper;
        if (route && lower_exit && mass > 0)
            require(complete_dissolution, MissingBoundaryOutlet,
                "EQMOM overlap film lower exit requires a dissolved outlet.");
        const auto destination = schema.owning_segment(mass);
        all_exit_lower &= lower_exit || (complete_dissolution && mass == 0);
        EqmomFrozenAllocationReceipt resize{
            EqmomAllocationKind::Film, p.weight, p.segment_index, {}, p.physical_mass_kg, 0, mass};
        if (grouped)
        {
            material.add(p.weight, p.physical_mass_kg, mass, lower_mass, route.has_value());
            if (work.retain_replay)
            {
                packet[species] = film_node_moles(schema, species, p.weight, mass - p.physical_mass_kg);
                work.receipt(std::move(resize), &dissolved_counterpart, packet);
            }
        }
        else
        {
            packet[species] = amount;
            work.material(std::move(resize), dissolved_counterpart, 0, packet, false);
            net += amount;
        }

        if (grouped && mass > 0 && lower_exit)
        {
            work.outlet += p.weight;
            EqmomFrozenAllocationReceipt terminal{EqmomAllocationKind::LowerOutlet, p.weight, p.segment_index, {}, mass};
            if (work.retain_replay)
                packet[species] = film_node_moles(schema, species, p.weight, -mass);
            work.receipt(std::move(terminal), &dissolved_counterpart, packet, true);
        }
        else if (route && !lower_exit)
        {
            const auto record_route = [&](std::optional<std::size_t> target, double weight)
            {
                for_each_join(p.segment_index, target.value_or(schema.segments().size() - 1),
                    [&](std::size_t join, bool forward)
                    {
                        const double crossing_mass = work.overlap->crossing_mass_kg(join, p.physical_mass_kg, mass);
                        (forward ? work.forward : work.backward)[join] += weight;
                        (forward ? work.forward_kg : work.backward_kg)[join].add({weight, crossing_mass});
                        work.net_kg[join].add({forward ? weight : -weight, crossing_mass});
                    });
                if (work.retain_replay)
                    work.receipt({EqmomAllocationKind::FilmDestination, weight, p.segment_index, target,
                        p.physical_mass_kg, 0, mass});
            };
            if (upper_exit)
            {
                if (p.segment_index + 1 < schema.segments().size())
                    record_route(std::nullopt, p.weight);
                work.terminal(Terminal::Upper, mass, p.weight, p.segment_index, false);
            }
            else
                route->for_each(
                    [&](std::size_t target, double weight)
                    {
                        const auto local = EqmomSegmentCoordinate{schema, target}.physical_mass_kg_to_local(mass);
                        work.produce(target, local, weight);
                        record_route(target, weight);
                    });
        }
        else if (mass > 0)
            work.product(mass, p.weight, p.segment_index, false);
        else
            work.terminal(Terminal::Lower, mass, p.weight, p.segment_index, false);

        // With grouped film, only an upper exit reserves original inventory outside the shared dissolved route.
        if (!grouped || (route ? upper_exit : !destination && mass >= lower_mass))
        {
            const double from_original = destination ? std::max(0., p.physical_mass_kg - mass) : p.physical_mass_kg;
            if (local.exhausted)
                work.family.reserved_debit[species] += -amount;
            else
                work.reserve_original_material(scaled_material(work.schema, p.weight, from_original));
        }
        if (route)
            continue;
        if (mass > p.physical_mass_kg)
            for (std::size_t r = p.segment_index + 1; r < schema.segments().size(); ++r)
            {
                if (mass < schema.segments()[r].lower_mass_kg)
                    break;
                work.forward[r - 1] += p.weight;
            }
        else if (destination != p.segment_index)
            for (std::size_t r = p.segment_index; r > 0 && mass < schema.segments()[r].lower_mass_kg; --r)
                work.backward[r - 1] += p.weight;
    }
    if (grouped)
    {
        auto groups = material.groups(schema, species);
        for (std::size_t i = 0; i < groups.size(); ++i)
        {
            packet[species] = groups[i].family_moles;
            work.exchange(packet, dissolved_counterpart);
            net += packet[species];
            if (work.compact)
                work.compact->grouped_exchanges[i] = {species, packet[species]};
        }
        if (work.retain_replay)
            work.record.dissolved_film->grouped_material = groups;
    }
    Sum audited;
    audited += available;
    for (const double part : net.components())
        audited += -part;
    require(agrees(audited.value(), solved, roundoff, available), InconsistentEndpoint,
        "EQMOM film exchange disagrees with the shared dissolved solve.");
    if (complete_dissolution || work.overlap)
    {
        // Only net uptake from the jointly solved film exchange is an
        // original dissolved donor reservation. Later births reserve separately.
        auto& reserved = work.dissolved.reserved_debit[species];
        reserved = {};
        if (net.value() > 0)
            reserved.append(net);
    }

    if (all_exit_lower)
    {
        // Each frozen donor has exited. The film and outlet packets partition
        // its sampled inventory, while the native stock owns the exact debit.
        const double original = work.pre.moles[species];
        Sum partition;
        partition.append(work.family.debit[species]);
        for (const double part : work.family.credit[species].components())
            partition += -part;
        require(agrees(work.family.reserved_debit[species].value(), original, roundoff) &&
                    agrees(partition.value(), original, roundoff),
            InconsistentEndpoint, "EQMOM film and outlet packets do not account for the exhausted original stock.");
        work.family.credit[species] = Sum{};
        work.family.debit[species] = Sum{};
        work.family.debit[species] += original;
        work.family.reserved_debit[species] = work.family.debit[species];
        if (complete_dissolution || work.overlap)
        {
            work.dissolved.credit[species] = work.family.debit[species];
            if (work.retain_replay)
                work.record.dissolved_film->exhausted_original_stock = true;
        }
    }
}

EqmomInterfaceReceipt crossing(const EqmomPopulationSchema& schema, std::size_t index, const Sum& f, const Sum& b)
{
    EqmomInterfaceReceipt receipt;
    const auto r = index + 1;
    receipt.right_segment = r;
    receipt.boundary_mass_kg = schema.segments()[r].lower_mass_kg;
    receipt.forward_count = f.value();
    receipt.backward_count = b.value();
    Sum net = f;
    for (const double part : b.components())
        net += -part;
    receipt.net_count = net.value();
    const double y = receipt.boundary_mass_kg / schema.mass_scale_kg();
    double moment = receipt.net_count;
    for (double& value : receipt.scaled_moments)
    {
        require(std::isfinite(moment), IntegrationFailure, "Unrepresentable EQMOM crossing moment.");
        value = moment;
        moment *= y;
    }
    receipt.left_incidence.assign(schema.moment_width(r - 1), -receipt.net_count);
    receipt.right_incidence.assign(schema.moment_width(r), 0);
    receipt.right_incidence.front() = receipt.net_count;
    require(eqmom_source_detail::crossing_mass_balances(schema, receipt), InconsistentEndpoint,
        "EQMOM crossing local incidences do not cancel in physical kg.");
    return receipt;
}

EqmomInterfaceReceipt overlap_crossing(std::size_t index, double forward, double backward, double net,
    double forward_kg, double backward_kg, double net_scaled_kg)
{
    EqmomInterfaceReceipt receipt;
    receipt.right_segment = index + 1;
    receipt.forward_count = forward;
    receipt.backward_count = backward;
    receipt.net_count = net;
    receipt.left_incidence = {forward_kg};
    receipt.right_incidence = {backward_kg};
    receipt.scaled_moments = {net, net_scaled_kg};
    require(nonnegative(forward) && nonnegative(backward) && nonnegative(forward_kg) && nonnegative(backward_kg) &&
                std::isfinite(net) && std::isfinite(net_scaled_kg),
        IntegrationFailure, "Unrepresentable EQMOM overlap join traffic.");
    return receipt;
}

double finish_stock(const Stocks& stocks, std::size_t i, double original, SpeciesId species, SpeciesPhase phase)
{
    Sum available;
    available += original;
    for (const double part : stocks.reserved_debit[i].components())
        available += -part;
    if (available.value() < 0)
        throw Failure{SpeciesDonorOverdraw, "Joint EQMOM material debits exceed the original species stock.",
            EqmomDonorShortfall{{}, {}, species, phase, stocks.reserved_debit[i].value(), original}};

    Sum remaining;
    remaining += original;
    remaining.append(stocks.credit[i]);
    for (const double part : stocks.debit[i].components())
        remaining += -part;
    require(nonnegative(remaining.value()), InconsistentEndpoint, "Unrepresentable EQMOM endpoint species stock.");
    return remaining.value();
}

std::string endpoint_witness(const SourceWork& work, const EqmomPopulationEndpoint& endpoint,
    std::span<const double> moles)
{
    std::ostringstream diagnostic;
    diagnostic.precision(std::numeric_limits<double>::max_digits10);
    Sum mass;
    for (std::size_t s = 0; s < moles.size(); ++s)
        mass += moles[s] * work.schema.catalog().species()[s].molarMass;
    diagnostic << " start_s=" << work.batch.start_time_s << " duration_s=" << work.batch.duration_s
               << " before_count=" << work.pre.number << " after_count=" << endpoint.population.number
               << " after_mass_kg=" << mass.value()
               << " born=" << work.born.value() << " terminal_count=" << work.outlet.value() << " after_moments=";
    for (const auto value : endpoint.moments.moments)
        diagnostic << value << ',';
    return std::move(diagnostic).str();
}

bool certify_newborn(const EqmomPopulationSchema& schema, const EqmomExpandedMoments& moments,
    const EqmomPrimaryComponent& birth, EqmomFamilyInversion& inversion, EqmomQuadratureRule& quadrature)
{
    const auto block = moments.segment(schema, 0);
    if (block[0] != birth.weight ||
        !std::ranges::all_of(std::span{moments.moments}.subspan(block.size()), [](double m) { return m == 0; }))
        return false;
    const auto fit = eqmom_inversion_detail::certify_centered(schema, 0, block,
        {{birth.local_mean}, {1.}, 1, birth.width}, EqmomInversionStatus::OneKernel);
    if (!fit.valid())
        return false;

    EqmomFamilyInversion candidate{std::vector<EqmomSegmentInversion>(schema.segments().size())};
    for (auto& segment : candidate.segments)
        segment.status = EqmomInversionStatus::Empty;
    candidate.segments.front() = fit;
    try
    {
        quadrature = build_eqmom_quadrature(schema, moments, candidate);
    }
    catch (const std::invalid_argument&)
    {
        return false;
    }
    inversion = std::move(candidate);
    return true;
}

// A compact pivot can preserve a stationary block only if another recoverable
// encoding also passes the native inversion and secondary-rule certificates.
std::optional<std::pair<EqmomFamilyInversion, EqmomQuadratureRule>> pack_stationary_film_segments(
    const EqmomPopulationSchema& schema, std::span<const double> moles, std::span<const std::size_t> stationary,
    EqmomPopulationEndpoint& endpoint)
{
    try
    {
        auto shape = eqmom_packing_detail::pack_preserving_segments(
            schema, endpoint.population.number, moles, endpoint.moments, stationary);
        auto expanded = eqmom_unpack_moments(schema, endpoint.population.number, moles, shape);
        auto inversion = invert_eqmom_moments(schema, expanded);
        if (!inversion.valid())
            return std::nullopt;
        auto quadrature = build_eqmom_quadrature(schema, expanded, inversion);
        endpoint.population.shape = std::move(shape);
        endpoint.moments = std::move(expanded);
        return std::pair{std::move(inversion), std::move(quadrature)};
    }
    catch (const std::invalid_argument&)
    {
        return std::nullopt;
    }
}

EqmomPopulationAdvance finish(SourceWork& work, const CellSpeciesState& initial, const EqmomPopulationState& original,
    const EqmomBetaReductionPolicy* beta_reduction, bool reduce_resolved, ClosureProof* successor,
    const std::optional<EqmomPrimaryComponent>& newborn)
{
    const auto& schema = work.schema;
    const auto& catalog = schema.catalog();
    EqmomPopulationEndpoint endpoint;
    endpoint.species = initial;
    std::vector<double> moles;
    for (std::size_t s = 0; s < work.pre.moles.size(); ++s)
    {
        const auto id = catalog.species()[s].id;
        const auto phase = SpeciesPhase::Dispersed;
        const double m = finish_stock(work.family, s, work.pre.moles[s], id, phase);
        moles.push_back(m);
        endpoint.species.set_amount(catalog, id, phase, m, schema.population());
        Sum balance;
        balance += m;
        balance += -work.pre.moles[s];
        double inventory_scale = std::max(m, work.pre.moles[s]);
        for (const auto& [other, stock] :
            {std::pair{SpeciesPhase::Dissolved, &work.dissolved}, std::pair{SpeciesPhase::Resolved, &work.bulk}})
        {
            const double before = initial.amount(catalog, id, other);
            const double after = finish_stock(*stock, s, before, id, other);
            endpoint.species.set_amount(catalog, id, other, after);
            balance += after;
            balance += -before;
            inventory_scale = std::max({inventory_scale, before, after});
        }
        for (const double part : work.external[s].components())
            balance += -part;
        require(agrees(balance.value(), 0, roundoff, inventory_scale), InconsistentEndpoint,
            "EQMOM source material counterpart receipts do not balance.");
    }

    endpoint.moments.moments = values(work.endpoint);
    const bool identity = work.exact_film_identity && work.born.value() == 0;
    std::vector<std::size_t> stationary;
    if (!identity && work.overlap && work.batch.film)
        for (std::size_t r = 0; r < schema.segments().size(); ++r)
        {
            const auto offset = schema.moment_offset(r);
            const auto before = work.pre.moments.segment(schema, r);
            if (!(before[0] > 0) || work.consumed[offset].value() != 0 || work.created[offset].value() != 0)
                continue;
            // An uncertified sampled rule still rejects before copying its exact predecessor.
            auto after = endpoint.moments.segment(schema, r);
            require(std::ranges::equal(after, before, [](double a, double b) { return agrees(a, b, roundoff); }),
                IntegrationFailure, "EQMOM stationary film samples do not reproduce their predecessor.");
            std::ranges::copy(before, after.begin());
            stationary.push_back(r);
        }
    Sum positive_count;
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
        positive_count += endpoint.moments.segment(schema, r)[0];
    endpoint.population.number = positive_count.value();
    Sum stoichiometry;
    stoichiometry += work.pre.number;
    stoichiometry.append(work.born);
    stoichiometry.append(work.broken);
    for (const auto* loss : {&work.coalesced, &work.disappeared, &work.outlet})
        for (const double part : loss->components())
            stoichiometry += -part;
    const double count_scale = std::max({work.pre.number, work.born.value(), work.broken.value()});
    require(agrees(endpoint.population.number, stoichiometry.value(), work.controls.integration_relative_tolerance,
                count_scale),
        InconsistentEndpoint, "EQMOM event counts do not reproduce the constructive endpoint.");

    auto& signed_change = work.record.signed_moment_change.moments;
    if (work.retain_replay)
        signed_change.reserve(work.endpoint.size());
    for (std::size_t k = 0; k < work.endpoint.size(); ++k)
    {
        Sum change = work.created[k];
        for (const double part : work.consumed[k].components())
            change += -part;
        if (work.retain_replay)
            signed_change.push_back(change.value());
        change += work.pre.moments.moments[k];
        const double scale = std::max(work.consumed[k].value(), work.created[k].value());
        require(
            agrees(change.value(), endpoint.moments.moments[k], work.controls.integration_relative_tolerance, scale),
            InconsistentEndpoint, "EQMOM signed local source moments do not balance the positive endpoint.");
    }

    try
    {
        auto preserved =
            stationary.empty() ? std::nullopt : pack_stationary_film_segments(schema, moles, stationary, endpoint);
        if (identity)
        {
            endpoint.population = original;
            endpoint.moments = work.pre.moments;
        }
        else if (!preserved)
        {
            endpoint.population.shape =
                eqmom_pack_moments(work.schema, endpoint.population.number, moles, endpoint.moments);
            endpoint.moments =
                eqmom_unpack_moments(work.schema, endpoint.population.number, moles, endpoint.population.shape);
        }
        auto inversion = identity    ? work.pre.inversion
                         : preserved ? std::move(preserved->first)
                                     : invert_eqmom_moments(schema, endpoint.moments);
        const bool resolved = inversion.valid();
        std::optional<EqmomQuadratureRule> thermal_anchor;
        // Keep the native admissibility decision. The birth proof only
        // chooses among certified closures of the same packed endpoint.
        if (resolved)
        {
            auto canonical = identity    ? work.pre.rule
                             : preserved ? std::move(preserved->second)
                                         : build_eqmom_quadrature(schema, endpoint.moments, inversion);
            if (!newborn || !certify_newborn(schema, endpoint.moments, *newborn, inversion, endpoint.quadrature))
                endpoint.quadrature = std::move(canonical);
            else if (work.retain_replay)
                // Replay anchors capillary equilibrium to the canonical E1 rule.
                thermal_anchor = std::move(canonical);
        }
        if (beta_reduction && endpoint.population.number > 0 && (!resolved || reduce_resolved))
        {
            auto physical_successor = work.retain_replay ? endpoint.moments : EqmomExpandedMoments{};
            if (eqmom_reduction_detail::apply(schema, endpoint.population.number, moles, *beta_reduction,
                    endpoint.moments, endpoint.population.shape, resolved ? nullptr : &inversion))
            {
                inversion = invert_eqmom_moments(schema, endpoint.moments);
                endpoint.quadrature = build_eqmom_quadrature(schema, endpoint.moments, inversion);
                thermal_anchor.reset();
                if (work.retain_replay)
                    work.record.beta_reduction = EqmomBetaReductionReplay{
                        *beta_reduction, std::move(physical_successor), moles};
                if (work.compact)
                    work.compact->reduced = true;
            }
        }
        for (std::size_t r = 0; r < inversion.segments.size(); ++r)
            if (!inversion.segments[r].valid())
                throw Failure{UnrepresentableEndpoint,
                    "EQMOM endpoint inversion rejected segment " + std::to_string(r) + " with status " +
                        std::to_string(static_cast<int>(inversion.segments[r].status)) + "." +
                        endpoint_witness(work, endpoint, moles)};
        if (successor)
        {
            // This proof describes only the reconciled compact endpoint, including any shape reduction.
            const double scaled_mass = schema.scaled_mass(moles);
            *successor = {schema.fingerprint(), endpoint.population, std::move(moles), scaled_mass,
                std::move(inversion), std::move(thermal_anchor)};
        }
    }
    catch (const std::invalid_argument& error)
    {
        EqmomPopulationAdvance failed;
        failed.status = UnrepresentableEndpoint;
        failed.diagnostic = std::string(error.what()) + endpoint_witness(work, endpoint, moles);
        return failed;
    }
    EqmomPopulationAdvance result;
    result.status = Accepted;
    for (std::size_t k = 0; k < work.forward.size(); ++k)
    {
        if (work.overlap)
        {
            Sum net = work.forward[k];
            for (const double part : work.backward[k].components())
                net += -part;
            result.crossings.push_back(overlap_crossing(k, work.forward[k].value(), work.backward[k].value(),
                net.value(), work.forward_kg[k].value(), work.backward_kg[k].value(),
                work.net_kg[k].value(1., schema.mass_scale_kg())));
        }
        else
            result.crossings.push_back(crossing(schema, k, work.forward[k], work.backward[k]));
    }
    if (work.retain_replay)
    {
        work.record.successor_moments = endpoint.moments;
        work.record.coalescence_count = work.coalesced.value();
        work.record.breakup_count = work.broken.value();
        work.record.crossings = result.crossings;
        result.replay.push_back(std::make_shared<const EqmomSubstepReplayRecord>(std::move(work.record)));
    }
    result.endpoint = std::move(endpoint);
    return result;
}

void validate_batch(
    const EqmomPopulationSchema& schema, const EqmomEventBatch& batch, const EqmomSourceControls& controls)
{
    const double end = batch.start_time_s + batch.duration_s;
    require(batch.family_fingerprint == schema.fingerprint() && std::isfinite(batch.start_time_s) &&
                batch.duration_s > 0 && std::isfinite(end) && end > batch.start_time_s &&
                std::isfinite(batch.bulk_volume_m3) && batch.bulk_volume_m3 > 0,
        InvalidInput, "Invalid EQMOM event batch provenance, time or volume.");
    require(controls.integration_relative_tolerance >= roundoff && controls.integration_relative_tolerance < 1 &&
                controls.max_panel_refinements <= max_admitted_panel_refinements,
        InvalidInput, "Invalid EQMOM panel integration controls.");
    require(!schema.has_overlap() || !batch.growth, InvalidInput,
        "EQMOM overlap uses implicit film; characteristic growth requires hard cuts.");
    if (batch.film)
    {
        require(!batch.growth && !has_coalescence(batch.coalescence) && !batch.breakup && !batch.disappearance,
            InvalidInput, "EQMOM implicit film is incompatible with growth, coalescence, breakup or disappearance.");
        require(batch.film->values && std::isfinite(batch.film->liquid_volume_m3) && batch.film->liquid_volume_m3 > 0,
            InvalidInput, "Invalid EQMOM frozen film law or liquid volume.");
    }
    const auto valid_bounds = [&](std::span<const double> bounds)
    { return bounds.size() == schema.segments().size() && std::ranges::all_of(bounds, nonnegative); };
    const auto& c = batch.coalescence;
    require(nonnegative(c.constant) && nonnegative(c.additive) && nonnegative(c.support_bound) &&
                (!c.kernel || (!(c.constant > 0) && !(c.additive > 0))),
        InvalidInput, "Invalid EQMOM coalescence kernel configuration.");
    if (batch.breakup)
    {
        const auto& b = *batch.breakup;
        require(b.frequency && valid_bounds(b.support_bounds) &&
                    (static_cast<bool>(b.daughter_density) == b.daughters.empty()) &&
                    std::ranges::all_of(b.daughters,
                        [](const auto& d) { return d.fraction > 0 && d.fraction < 1 && nonnegative(d.probability); }),
            InvalidInput, "Invalid EQMOM breakup law or support certificate.");
    }
    if (batch.disappearance)
        require(batch.disappearance->frequency && valid_bounds(batch.disappearance->support_bounds), InvalidInput,
            "Invalid EQMOM disappearance law or support certificate.");
    if (batch.growth)
    {
        const auto& g = *batch.growth;
        require(static_cast<bool>(g.rate) == g.affine.empty() &&
                    (!g.reserved_fraction || (*g.reserved_fraction >= 0 && *g.reserved_fraction <= 1)) &&
                    std::ranges::all_of(g.time_breaks_s, [](double t) { return std::isfinite(t); }) &&
                    std::ranges::all_of(g.turning_masses_kg, nonnegative),
            InvalidInput, "Invalid EQMOM growth law or participation fraction.");
        for (std::size_t i = 0; i < g.affine.size(); ++i)
        {
            const auto& law = g.affine[i];
            const auto previous = std::span{g.affine}.first(i);
            require(nonnegative(law.reference_mass_kg) && std::isfinite(law.speed_kg_per_s) &&
                        std::isfinite(law.slope_per_s) &&
                        std::ranges::find(previous, law.law_regime_tag, &EqmomAffineGrowth::law_regime_tag) ==
                            previous.end(),
                InvalidInput, "Invalid or duplicate EQMOM affine growth regime.");
        }
        if (!g.affine.empty())
            for (const auto& s : schema.segments())
                require(
                    std::ranges::find(g.affine, s.law_regime_tag, &EqmomAffineGrowth::law_regime_tag) != g.affine.end(),
                    InvalidInput, "An EQMOM segment is missing its affine growth regime.");
    }
}

EqmomPopulationAdvance rejected(
    EqmomEventStatus status, std::string message, std::optional<EqmomDonorShortfall> shortfall = {})
{
    EqmomPopulationAdvance result;
    result.status = status;
    result.diagnostic = std::move(message);
    result.shortfall = std::move(shortfall);
    return result;
}

bool refineable(EqmomEventStatus status)
{
    return status == Accepted || status == CountDonorOverdraw || status == SpeciesDonorOverdraw ||
           status == IntegrationFailure || status == UnrepresentableEndpoint || status == InconsistentEndpoint;
}

struct StepAgreement
{
    bool moments, crossings;
};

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

EqmomPopulationAdvance exhausted_comparison(
    const EqmomPopulationAdvance& full, const EqmomPopulationAdvance& second, const StepAgreement& agreement)
{
    const auto& full_moments = full.endpoint->moments.moments;
    const auto& refined_moments = second.endpoint->moments.moments;
    double max_relative_error = 0;
    std::size_t max_error_index = 0;
    for (std::size_t i = 0; i < full_moments.size(); ++i)
    {
        const double scale = std::max(std::abs(full_moments[i]), std::abs(refined_moments[i]));
        if (scale == 0)
            continue;
        const double relative_error = std::abs(full_moments[i] - refined_moments[i]) / scale;
        if (relative_error > max_relative_error)
        {
            max_relative_error = relative_error;
            max_error_index = i;
        }
    }
    std::ostringstream message;
    message.precision(std::numeric_limits<double>::max_digits10);
    message << "EQMOM step doubling exhausted the configured refinements. Comparison failed";
    if (!agreement.moments)
        message << " the moment tolerance";
    if (!agreement.crossings)
        message << (agreement.moments ? " the gross crossing tolerance" : " and the gross crossing tolerance");
    message << "; max relative moment error " << max_relative_error << " at moment index " << max_error_index << '.';
    return rejected(StepSizeExhausted, std::move(message).str());
}

StepAgreement compare_steps(const EqmomPopulationAdvance& full, const EqmomPopulationAdvance& first,
    const EqmomPopulationAdvance& second, const EqmomSubstepControls& controls)
{
    const auto close = [&](double a, double b)
    {
        return std::abs(a - b) <=
               controls.absolute_moment_tolerance + controls.relative_tolerance * std::max(std::abs(a), std::abs(b));
    };
    const bool moments = std::ranges::equal(full.endpoint->moments.moments, second.endpoint->moments.moments, close);
    for (std::size_t r = 0; r < full.crossings.size(); ++r)
    {
        const auto& a = first.crossings[r];
        const auto& b = second.crossings[r];
        const auto& f = full.crossings[r];
        Sum forward, backward;
        forward += a.forward_count;
        forward += b.forward_count;
        backward += a.backward_count;
        backward += b.backward_count;
        if (!close(f.forward_count, forward.value()) || !close(f.backward_count, backward.value()))
            return {moments, false};
        if (f.boundary_mass_kg == 0 &&
            (!close(f.left_incidence.front(), a.left_incidence.front() + b.left_incidence.front()) ||
                !close(f.right_incidence.front(), a.right_incidence.front() + b.right_incidence.front())))
            return {moments, false};
    }
    return {moments, true};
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
} // namespace

EqmomBirthKernel make_eqmom_beta_birth_for_mean_mass(const EqmomPopulationSchema& schema, double number_per_s,
    double target_mean_mass_kg, EqmomBetaBirthWidth width, EqmomTransferCounterpart counterpart)
{
    if (!nonnegative(number_per_s) || !(std::isfinite(width.value) && width.value > 0) ||
        (width.basis != EqmomBetaBirthWidthBasis::AbsoluteLocal &&
            width.basis != EqmomBetaBirthWidthBasis::FractionOfNearestEndpointDistance))
        throw std::invalid_argument("Invalid EQMOM targeted Beta birth rate or width.");
    const auto r = schema.owning_segment(target_mean_mass_kg);
    if (!r)
        throw std::invalid_argument("EQMOM Beta birth target has no physical segment owner.");
    const auto& spec = schema.segments()[*r];
    if (spec.kernel != EqmomKernelKind::Beta ||
        !(target_mean_mass_kg > spec.lower_mass_kg && target_mean_mass_kg < spec.upper_mass_kg))
        throw std::invalid_argument("EQMOM Beta birth target must be strictly inside a finite Beta segment.");
    EqmomBirthKernel birth{
        *r, {number_per_s, 0., target_mean_mass_kg, 0.}, std::move(counterpart), target_mean_mass_kg};
    if (number_per_s == 0)
        return birth;
    if (std::nextafter(target_mean_mass_kg, spec.lower_mass_kg) == spec.lower_mass_kg ||
        std::nextafter(target_mean_mass_kg, spec.upper_mass_kg) == spec.upper_mass_kg)
        throw std::invalid_argument("EQMOM Beta birth target is unresolved adjacent to a cut.");

    const auto coordinate = EqmomSegmentCoordinate{schema, *r};
    auto& rate = birth.rate;
    rate.local_mean = coordinate.cubic()
                          ? solve_beta_birth_mean(BetaBirthMass{coordinate, spec, target_mean_mass_kg}, width)
                          : coordinate.physical_mass_kg_to_local(target_mean_mass_kg);
    rate.width = beta_birth_width(width, rate.local_mean);
    const double representative = coordinate.local_to_physical_mass_kg(rate.local_mean);
    if (!(rate.local_mean > 0 && rate.local_mean < 1 && std::isfinite(rate.width) && rate.width > 0 &&
            representative > spec.lower_mass_kg && representative < spec.upper_mass_kg))
        throw std::invalid_argument("EQMOM Beta birth mean, width or physical abscissa is unrepresentable.");

    auto unit = rate;
    unit.weight = 1;
    const auto moments = beta_birth_moments(unit);
    const auto rate_moments = beta_birth_moments(rate);
    const auto orders = schema.moment_width(*r);
    if (!positive_beta_moments(std::span{moments}.first(orders)) ||
        !positive_beta_moments(std::span{rate_moments}.first(orders)) ||
        !agrees_with_birth_target(coordinate.segment_mass_kg(moments), target_mean_mass_kg))
        throw std::invalid_argument("EQMOM Beta birth moments do not certify the physical mass target.");
    return birth;
}

namespace
{
struct TrialStorage
{
    bool replay = true;
    CompactStepReceipts* compact = nullptr;
    std::optional<ClosureStorage>* shared = nullptr;
    ClosureView borrowed{};
    ClosureProof* successor = nullptr;
    FilmCoefficientReuse* film_reuse = nullptr;
    eqmom_source_detail::NativeMaterialStep* material = nullptr;
};

eqmom_source_detail::NativeMaterialStep material_step(const SourceWork& work)
{
    const auto inventory = [](const Stocks& stocks, std::size_t s)
    {
        auto change = stocks.credit[s];
        for (const double debit : stocks.debit[s].components())
            change += -debit;
        return eqmom_source_detail::NativeMaterialStep::Inventory{
            change.components(), stocks.reserved_debit[s].components()};
    };
    eqmom_source_detail::NativeMaterialStep result;
    const auto species = work.external.size();
    result.family.reserve(species);
    result.dissolved.reserve(species);
    result.bulk_gas.reserve(species);
    result.external.reserve(species);
    for (std::size_t s = 0; s < species; ++s)
    {
        result.family.push_back(inventory(work.family, s));
        result.dissolved.push_back(inventory(work.dissolved, s));
        result.bulk_gas.push_back(inventory(work.bulk, s));
        result.external.push_back(work.external[s].components());
    }
    return result;
}

EqmomPopulationAdvance advance_trial(const EqmomPopulationSchema& schema, const CellSpeciesState& species,
    const EqmomPopulationState& population, const EqmomEventBatch& batch, const EqmomSourceControls& controls,
    const EqmomBetaReductionPolicy* beta_reduction, bool reduce_resolved, const TrialStorage& trial)
{
    EqmomEventStatus exception_status = InvalidInput;
    try
    {
        validate_batch(schema, batch, controls);
        exception_status = InvalidState;
        std::optional<ClosureStorage> local;
        auto& storage = trial.shared ? *trial.shared : local;
        auto closure = storage ? storage->view() : trial.borrowed;
        auto stocks = native_stock(schema, species);
        if (!closure.proof || !closure.proof->matches(schema, population, stocks))
        {
            storage = freeze(schema, population, std::move(stocks));
            closure = storage->view();
        }
        const auto frozen = closure.frozen();
        exception_status = InvalidInput;
        SourceWork work(schema, batch, controls, frozen, trial.replay, trial.compact, closure.proof->thermal_anchor);
        certify_support(work);
        if (batch.film)
            film(work, species, trial.film_reuse);
        else
        {
            integrate_donors(work);
            integrate_pairs(work);
        }
        const auto newborn = births(work, trial.successor != nullptr);
        auto result = finish(work, species, population, beta_reduction, reduce_resolved, trial.successor, newborn);
        if (result.accepted() && trial.material)
            *trial.material = material_step(work);
        result.attempted_steps = 1;
        return result;
    }
    catch (const Failure& failure)
    {
        return rejected(failure.status, failure.message, failure.shortfall);
    }
    catch (const EqmomCharacteristicDetail::Rejection& failure)
    {
        return rejected(failure.status, failure.message);
    }
    catch (const std::invalid_argument& error)
    {
        return rejected(exception_status, error.what());
    }
    catch (const std::out_of_range& error)
    {
        return rejected(exception_status, error.what());
    }
}
} // namespace

EqmomPopulationAdvance eqmom_source_detail::advance_once(const EqmomPopulationSchema& schema,
    const CellSpeciesState& species, const EqmomPopulationState& population, const EqmomEventBatch& batch,
    const EqmomSourceControls& controls, const EqmomBetaReductionPolicy* beta_reduction, bool reduce_resolved,
    BoussinesqSourceReceipts* receipts, NativeMaterialSteps* material)
{
    CompactStepReceipts compact;
    NativeMaterialStep native;
    auto result = advance_trial(schema, species, population, batch, controls, beta_reduction, reduce_resolved,
        {.replay = !receipts, .compact = receipts ? &compact : nullptr, .material = material ? &native : nullptr});
    if (result.accepted() && receipts)
    {
        BoussinesqSourceReceipts accepted;
        Sum lower_exits;
        compact.append_to(accepted, lower_exits);
        accepted.lower_exit_count = lower_exits.value();
        *receipts = std::move(accepted);
    }
    if (result.accepted() && material)
    {
        NativeMaterialSteps accepted;
        accepted.push_back(std::move(native));
        *material = std::move(accepted);
    }
    return result;
}

EqmomPopulationAdvance advance_eqmom_population(const EqmomPopulationSchema& schema, const CellSpeciesState& species,
    const EqmomPopulationState& population, const EqmomEventBatch& batch, const EqmomSourceControls& controls)
{
    return eqmom_source_detail::advance_once(schema, species, population, batch, controls);
}

EqmomPopulationAdvance eqmom_source_detail::advance_substepped(const EqmomPopulationSchema& schema,
    const CellSpeciesState& species, const EqmomPopulationState& population, const EqmomEventBatch& batch,
    const EqmomSubstepControls& controls, const eqmom_source_detail::StageEvents& stage_events,
    eqmom_source_detail::SubstepSchedule* schedule, const EqmomBetaReductionPolicy* beta_reduction,
    bool reduce_resolved, BoussinesqSourceReceipts* receipts, NativeMaterialSteps* material)
{
    using eqmom_source_detail::SubstepSchedule;
    if (!(controls.relative_tolerance > 0 && controls.relative_tolerance < 1 &&
            nonnegative(controls.absolute_moment_tolerance) && controls.max_halvings <= 20))
        return rejected(InvalidInput, "Invalid EQMOM step-doubling controls.");

    SubstepSchedule accepted_schedule;
    BoussinesqSourceReceipts accepted_receipts;
    NativeMaterialSteps accepted_material;
    Sum lower_exits;
    std::size_t next_leaf = 0, attempts = 0, refinements = 0, crossing_refinements = 0;
    const auto run = [&](const CellSpeciesState& stocks, const EqmomPopulationState& state, EqmomEventBatch trial,
                         const TrialStorage& storage)
    {
        if (attempts > std::numeric_limits<std::uint64_t>::max() - batch.substep_id)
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
        trial.substep_id = batch.substep_id + attempts++;
        return advance_trial(schema, stocks, state, trial, controls.source, beta_reduction, reduce_resolved, storage);
    };
    const auto solve = [&](auto&& self, const CellSpeciesState& stocks, const EqmomPopulationState& state,
                           const EqmomEventBatch& interval, unsigned depth, std::uint32_t node,
                           bool retain_partition) -> EqmomPopulationAdvance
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
        EqmomPopulationAdvance full;
        std::optional<ClosureStorage> shared;
        std::optional<FilmCoefficientReuse> film_reuse;
        if (!retain_partition)
        {
            film_reuse.emplace();
            full = run(stocks, state, interval, {.replay = false, .shared = &shared, .film_reuse = &*film_reuse});
            if (!refineable(full.status))
                return full;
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
            NativeMaterialStep first_material;
            ClosureProof successor;
            auto first = run(stocks, state, left,
                {.replay = !receipts,
                    .compact = receipts ? &first_compact : nullptr,
                    .shared = &shared,
                    .successor = &successor,
                    .film_reuse = &*film_reuse,
                    .material = material ? &first_material : nullptr});
            film_reuse.reset();
            shared.reset();
            if (!refineable(first.status))
                return first;
            if (first.accepted())
            {
                CompactStepReceipts second_compact;
                NativeMaterialStep second_material;
                auto second = run(first.endpoint->species, first.endpoint->population, right,
                    {.replay = !receipts,
                        .compact = receipts ? &second_compact : nullptr,
                        .borrowed = {&successor, &first.endpoint->moments, &first.endpoint->quadrature},
                        .material = material ? &second_material : nullptr});
                if (!refineable(second.status))
                    return second;
                if (full.accepted() && second.accepted())
                {
                    const auto agreement = compare_steps(full, first, second, controls);
                    if (agreement.moments && agreement.crossings)
                    {
                        if (schedule && node != 1)
                            accepted_schedule.leaves.push_back(node);
                        if (receipts)
                        {
                            first_compact.append_to(accepted_receipts, lower_exits);
                            second_compact.append_to(accepted_receipts, lower_exits);
                        }
                        if (material)
                        {
                            accepted_material.push_back(std::move(first_material));
                            accepted_material.push_back(std::move(second_material));
                        }
                        return join(schema, std::move(first), std::move(second));
                    }
                    if (exhausted)
                        return exhausted_comparison(full, second, agreement);
                    if (!agreement.crossings)
                        ++crossing_refinements;
                }
                if (exhausted && full.accepted())
                    return exhausted_trial("Second half-step", second);
            }
            if (exhausted)
            {
                if (!full.accepted())
                    return exhausted_trial("Full step", full);
                return exhausted_trial("First half-step", first);
            }
            ++refinements;
        }
        auto first = self(self, stocks, state, left, depth + 1, 2 * node, retain_partition);
        if (!first.accepted())
            return first;
        auto second =
            self(self, first.endpoint->species, first.endpoint->population, right, depth + 1, 2 * node + 1,
                retain_partition);
        if (!second.accepted())
            return second;
        return join(schema, std::move(first), std::move(second));
    };

    try
    {
        auto result = solve(solve, species, population, batch, 0, 1, schedule && !schedule->leaves.empty());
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
}

EqmomPopulationAdvance advance_eqmom_population_substepped(const EqmomPopulationSchema& schema,
    const CellSpeciesState& species, const EqmomPopulationState& population, const EqmomEventBatch& batch,
    const EqmomSubstepControls& controls)
{
    return eqmom_source_detail::advance_substepped(schema, species, population, batch, controls, {}, nullptr,
        controls.beta_reduction ? &*controls.beta_reduction : nullptr, true);
}
} // namespace SimpleFluid::Reacting
