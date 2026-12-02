#include "equations/EqmomPopulationEvents.hh"

#include "equations/EqmomCharacteristics.hh"
#include "equations/EqmomSourceMeasure.hh"
#include "equations/details/EqmomSourceKernel.hh"
#include "utils/CompensatedSum.hh"

#include <bit>
#include <cmath>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace SimpleFluid::Reacting
{
namespace
{
using eqmom_coordinate_detail::ScaledMass;
using eqmom_kernel_detail::KernelSchema;
using eqmom_kernel_detail::scaled_material;
using Sum = detail::CompensatedSum<double>;
using Block = std::array<double, 5>;
using MomentSums = std::vector<Sum>;
using Measure = eqmom_source_detail::MeasureNode;
using EqmomCharacteristicDetail::Characteristic;
using EqmomCharacteristicDetail::Terminal;
using enum EqmomEventStatus;

constexpr double roundoff = 4096 * std::numeric_limits<double>::epsilon();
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

void add_atom(const KernelSchema& kernel, std::span<Sum> sums, std::size_t r, double y, double count)
{
    const auto& schema = kernel.population();
    auto block = sums.subspan(schema.moment_offset(r), schema.moment_width(r));
    if (!kernel.legacy_encoding())
    {
        auto term = ScaledMass::product({count});
        for (auto& moment : block)
        {
            const double amount = term.in_units(0);
            require(std::isfinite(amount) && (amount != 0 || count == 0 || y == 0), IntegrationFailure,
                "Unrepresentable EQMOM source moment product.");
            term.append_to(moment, 0);
            term = term.times(y);
        }
        return;
    }
    for (auto& sum : block)
    {
        require(std::isfinite(count), IntegrationFailure, "Nonfinite EQMOM source moment.");
        sum += count;
        count *= y;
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
    std::vector<double> moles;
    EqmomExpandedMoments moments;
    EqmomFamilyInversion inversion;
    EqmomQuadratureRule rule;
    double scaled_mass = 0, number = 0;
};

Frozen freeze(const KernelSchema& kernel, const CellSpeciesState& species, const EqmomPopulationState& state)
{
    const auto& schema = kernel.population();
    species.validate(schema.catalog());
    Frozen frozen;
    for (const auto& s : schema.catalog().species())
        frozen.moles.push_back(species.amount(schema.catalog(), s.id, SpeciesPhase::Dispersed, schema.population()));
    frozen.scaled_mass = schema.scaled_mass(frozen.moles);
    frozen.number = state.number;
    frozen.moments = unpack_moments(kernel, state.number, frozen.moles, state.shape);
    frozen.inversion = invert_moments(kernel, frozen.moments);
    require(frozen.inversion.valid(), InvalidState, "EQMOM source predecessor inversion is inadmissible.");
    frozen.rule = build_quadrature(kernel, frozen.moments, frozen.inversion);
    return frozen;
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

struct SourceWork
{
    const KernelSchema& kernel;
    const EqmomPopulationSchema& schema;
    const EqmomEventBatch& batch;
    const EqmomSourceControls& controls;
    const Frozen& pre;
    MomentSums endpoint, consumed, created, expected_pairs, actual_pairs;
    Stocks family, dissolved, bulk;
    MomentSums external;
    std::vector<Sum> forward, backward;
    Sum born, coalesced, broken, disappeared, outlet;
    EqmomSubstepReplayRecord record;

    SourceWork(const KernelSchema& k, const EqmomEventBatch& b, const EqmomSourceControls& c, const Frozen& f)
        : kernel(k), schema(k.population()), batch(b), controls(c), pre(f), endpoint(schema.total_moment_width()),
          consumed(endpoint.size()), created(endpoint.size()), expected_pairs(endpoint.size()),
          actual_pairs(endpoint.size()), family(f.moles.size()), dissolved(f.moles.size()), bulk(f.moles.size()),
          external(f.moles.size()), forward(schema.segments().size() - 1), backward(forward.size())
    {
        record.family_fingerprint = kernel.fingerprint();
        record.step_id = b.step_id;
        record.substep_id = b.substep_id;
        record.start_time_s = b.start_time_s;
        record.duration_s = b.duration_s;
        record.predecessor_samples = f.rule.points;
        record.predecessor_moments = f.moments;
    }

    void material(EqmomFrozenAllocationReceipt allocation, const EqmomTransferCounterpart& counterpart,
        double scaled_mass_change, std::span<const double> supplied = {}, bool reserve_family = true)
    {
        allocation.counterpart = counterpart;
        allocation.family_mole_change = supplied.empty() ? schema.species_moles(scaled_mass_change)
                                                         : std::vector<double>(supplied.begin(), supplied.end());
        Stocks* paired = nullptr;
        if (const auto* phase = std::get_if<EqmomPhaseExchange>(&counterpart))
            paired = exchange_phase(*phase) == SpeciesPhase::Dissolved ? &dissolved : &bulk;
        else
            require(!std::get<EqmomReservoirExchange>(counterpart).identity.empty(), InvalidInput,
                "EQMOM material exchange requires a named reservoir.");
        for (std::size_t i = 0; i < family.debit.size(); ++i)
        {
            const double moles = allocation.family_mole_change[i];
            family.add(i, moles, reserve_family);
            if (paired)
                paired->add(i, -moles);
            else
                external[i] += moles;
        }
        record.allocations.push_back(std::move(allocation));
    }

    void reserve_original_material(double scaled_mass)
    {
        const auto packet = schema.species_moles(scaled_mass);
        for (std::size_t i = 0; i < packet.size(); ++i)
            family.reserved_debit[i] += packet[i];
    }

    void retain(std::size_t segment, double local, double count) { add_atom(kernel, endpoint, segment, local, count); }

    void debit(std::size_t segment, double local, double count) { add_atom(kernel, consumed, segment, local, count); }

    void produce(std::size_t segment, double local, double count)
    {
        add_atom(kernel, endpoint, segment, local, count);
        add_atom(kernel, created, segment, local, count);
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
            record.allocations.push_back(std::move(allocation));
            return;
        }
        const auto& handler = lower ? batch.lower_outlet : batch.upper_outlet;
        require(handler.has_value(), MissingBoundaryOutlet, "EQMOM terminal material has no declared counterpart.");
        material(std::move(allocation), *handler, -scaled_material(kernel, count, mass), {}, reserve_family);
    }

    void product(double mass, double count, std::size_t donor, bool reserve_family = true)
    {
        require(std::isfinite(mass) && mass > 0, SupportViolation,
            "EQMOM source product mass must be positive and finite.");
        if (const auto r = schema.owning_segment(mass))
            produce(*r, kernel.coordinate(*r).physical_mass_kg_to_local(mass), count);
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

std::vector<Measure> panel_rule(const KernelSchema& kernel, std::size_t r, const EqmomPrimaryComponent& component,
    double lower, double upper, bool atom, unsigned refinement = 0, bool cluster_upper = false)
{
    if (atom)
        return {{component.local_mean, component.weight}};
    try
    {
        const auto coordinate = kernel.coordinate(r);
        return eqmom_source_detail::positive_rule(kernel.population().segments()[r].kernel, component, lower, upper,
            refinement, kernel.legacy_encoding() ? nullptr : &coordinate, cluster_upper);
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
    if (const auto owner = work.schema.owning_segment(mass))
        add_atom(work.kernel, signature, *owner, work.kernel.coordinate(*owner).physical_mass_kg_to_local(mass), count);
    else
    {
        const auto width = work.schema.total_moment_width();
        const auto slot = mass < work.schema.segments().front().lower_mass_kg || mass == 0 ? width : width + 2;
        signature[slot] += count;
        signature[slot + 1] += scaled_material(work.kernel, count, mass);
    }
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
        const bool mapped = !work.kernel.legacy_encoding();
        const auto destination_width = work.schema.total_moment_width() + 4;
        Cuts cuts{0, 1};
        if (mapped)
            cuts.push_back(.5);
        const auto add_boundary = [&](double boundary)
        {
            const double eta = boundary / mass;
            cut(cuts, 0, 1, eta);
            cut(cuts, 0, 1, 1 - eta);
        };
        for (const auto& s : work.schema.segments())
            add_boundary(s.lower_mass_kg);
        add_boundary(work.schema.segments().back().upper_mass_kg);
        sort_cuts(cuts);

        // Compare the weight and the daughter powers on each side of every output cut.
        const auto tag = work.schema.segments()[r].law_regime_tag;
        const auto integrate = [&](double lo, double hi, double start, double end, std::vector<Outcome>& rule)
        {
            const double mid = std::midpoint(start, end);
            const double half = (end - start) / 2;
            MomentSums sums(9 + (mapped ? 2 * destination_width : 0));
            for (std::size_t i = 0; i < gauss_points.size(); ++i)
                for (const double sign : {-1., 1.})
                {
                    const double u = std::fma(sign * half, gauss_points[i], mid);
                    double eta = u, jacobian = 1;
                    // The cube-root destination has an integrable endpoint
                    // singularity at zero daughter kg. Integrate in its root.
                    if (mapped && lo == 0)
                    {
                        eta = hi * u * u * u;
                        jacobian = 3 * hi * u * u;
                    }
                    else if (mapped && hi == 1)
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
                        if (mapped)
                        {
                            const double first_mass = eta * mass;
                            const auto mapped_moments = std::span{sums}.subspan(9);
                            add_product_signature(
                                work, mapped_moments.first(destination_width), first_mass, probability);
                            add_product_signature(
                                work, mapped_moments.subspan(destination_width), mass - first_mass, probability);
                        }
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
            const bool root_map = mapped && (lo == 0 || hi == 1);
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
    const auto outcomes = work.kernel.legacy_encoding() ? daughter_rule(work, x, r) : std::vector<Outcome>{};
    const auto daughters = work.kernel.legacy_encoding() ? std::span<const Outcome>{outcomes} : planned;
    work.debit(r, y, count);
    work.broken += count;
    for (const auto& [eta, probability] : daughters)
    {
        const double events = count * probability;
        require(events > 0 && std::isfinite(events), IntegrationFailure, "Unrepresentable EQMOM breakup allocation.");
        const double first = eta * x;
        const double second = x - first;
        work.record.allocations.push_back({EqmomAllocationKind::Breakup, events, r, {}, x, 0, first, second});
        work.product(first, events, r);
        work.product(second, events, r);
    }
}

void grow(SourceWork& work, std::size_t r, double y, double x, double count, const Characteristic& end, bool projected)
{
    if (!(count > 0))
        return;
    require(std::isfinite(end.mass) && end.mass >= 0, SupportViolation, "Invalid EQMOM characteristic endpoint.");
    if (!projected)
    {
        work.debit(r, y, count);
        if (end.segment)
            work.produce(*end.segment, work.kernel.coordinate(*end.segment).physical_mass_kg_to_local(end.mass), count);
        else
            work.terminal(end.terminal, end.mass, count, r, false);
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
                scaled_material(work.kernel, count, after - before), {}, false);
        before = after;
        minimum = std::min(minimum, after);
    };
    for (const double turning_mass : end.turning_masses)
        allocate_leg(turning_mass);
    allocate_leg(end.mass);
    // A chained terminal releases the material owned by this very trajectory,
    // including any earlier gain along it. Other events still see only original stocks.
    work.reserve_original_material(scaled_material(work.kernel, count, end.segment ? x - minimum : x));
    if (end.mass == x && end.turning_masses.empty() && (!end.crossings.empty() || !end.segment))
        work.record.allocations.push_back({EqmomAllocationKind::Growth, count, r, {}, x, 0, end.mass});
}

double weighted_count(const SourceWork& work, double weight, double fraction)
{
    if (work.kernel.legacy_encoding())
        return weight * fraction;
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
    const auto coordinate = work.kernel.coordinate(r);
    for (const auto& point : panel_rule(work.kernel, r, component, lo, hi, atom, refinement))
    {
        const double x = coordinate.local_to_physical_mass_kg(point.local);
        require(work.schema.owning_segment(x) == r, SupportViolation, "EQMOM donor quadrature left its segment.");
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
        if (!work.kernel.legacy_encoding() && fraction.breakup > 0)
            donor.daughters = daughter_rule(work, x, r);
        rule.push_back(std::move(donor));
    }
    return rule;
}

std::vector<double> route_signature(const SourceWork& work, const std::vector<DonorPoint>& points)
{
    const auto width = work.schema.total_moment_width();
    const auto interfaces = work.forward.size();
    const auto extra = width + 2 * interfaces;
    const bool mapped = !work.kernel.legacy_encoding();
    const auto material = extra + 22;
    const auto daughter_offset = material + 4;
    const auto product_width = width + 4;
    MomentSums values_by_route(mapped ? daughter_offset + 2 * product_width : material);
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
        if (mapped && point.fraction.breakup > 0)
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
        const double count = weighted_count(work, point.weight, point.fraction.growth);
        for (const auto& crossing : route.crossings)
            values_by_route[width + (crossing.forward ? 0 : interfaces) + crossing.boundary_index - 1] += count;
        if (route.segment)
            add_atom(work.kernel, values_by_route, *route.segment,
                work.kernel.coordinate(*route.segment).physical_mass_kg_to_local(route.mass), count);
        else
            values_by_route[extra + (route.terminal == Terminal::Lower ? 20 : 21)] += count;
        if (mapped)
        {
            double before = point.mass;
            const auto transfer = [&](double after)
            {
                const double diff = after - before;
                values_by_route[material + (diff < 0)] += scaled_material(work.kernel, count, std::abs(diff));
                before = after;
            };
            for (const double turn : route.turning_masses)
                transfer(turn);
            transfer(route.mass);
            if (!route.segment)
                values_by_route[material + (route.terminal == Terminal::Lower ? 2 : 3)] +=
                    scaled_material(work.kernel, count, route.mass);
        }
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
    const auto source_coordinate = work.kernel.coordinate(source);
    const auto target_coordinate = work.kernel.coordinate(target);
    const auto local_slope =
        source_coordinate.affine_local_slope_to(target_coordinate, *route.affine_slope, route.pure_dilation);
    if (!local_slope)
        return {};
    const double derivative = *local_slope;
    const double intercept = std::fma(-derivative, source_coordinate.physical_mass_kg_to_local(anchor),
        target_coordinate.physical_mass_kg_to_local(route.mass));
    std::array<Sum, 5> replay_before, replay_after;
    for (const auto& p : points)
    {
        if (!p.route || p.route->segment != route.segment || p.fraction.growth != fraction)
            return {};
        double before = p.weight * fraction, after = before;
        const double y = target_coordinate.physical_mass_kg_to_local(p.route->mass);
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
    const double anchor = work.kernel.coordinate(r).local_to_physical_mass_kg(center);
    std::optional<Characteristic> affine;
    if (work.batch.growth && !work.batch.growth->rate && !atom)
    {
        const auto at_center = work.trace(r, anchor);
        if (at_center.affine_slope &&
            (work.kernel.legacy_encoding() ||
                (at_center.segment && at_center.turning_masses.empty() &&
                    work.kernel.coordinate(r).affine_local_slope_to(
                        work.kernel.coordinate(*at_center.segment), *at_center.affine_slope, at_center.pure_dilation))))
            affine = at_center;
    }
    auto points = plan_donor_panel(work, r, component, lo, hi, atom, 0, affine ? &*affine : nullptr, anchor);
    work.record.donor_evaluations += points.size();
    const bool constant_removals = !work.batch.breakup && !work.batch.disappearance && !work.batch.coalescence.kernel &&
                                   !(work.batch.coalescence.additive > 0);
    if (!atom && (!constant_removals || (work.batch.growth && !affine)))
    {
        auto old = route_signature(work, points);
        bool resolved = false;
        for (unsigned j = 1; j <= work.controls.max_panel_refinements; ++j)
        {
            points = plan_donor_panel(work, r, component, lo, hi, atom, j, affine ? &*affine : nullptr, anchor);
            work.record.donor_evaluations += points.size();
            auto newer = route_signature(work, points);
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
            work.retain(r, point.local, weighted_count(work, point.weight, f.stationary));
        if (point.route)
            grow(work, r, point.local, point.mass, weighted_count(work, point.weight, f.growth), *point.route,
                projection.has_value());
        if (f.coalescence > 0)
            add_atom(
                work.kernel, work.expected_pairs, r, point.local, weighted_count(work, point.weight, f.coalescence));
        if (f.disappearance > 0)
        {
            const double count = weighted_count(work, point.weight, f.disappearance);
            work.debit(r, point.local, count);
            work.disappeared += count;
            work.material({EqmomAllocationKind::Disappearance, count, r, {}, point.mass},
                work.batch.disappearance->counterpart, -scaled_material(work.kernel, count, point.mass));
        }
        breakup(work, r, point.local, point.mass, weighted_count(work, point.weight, f.breakup), point.daughters);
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
            cuts = EqmomCharacteristicDetail::preimage_cuts(work.kernel, *b.growth, r, b.start_time_s, b.duration_s,
                work.controls.integration_relative_tolerance / 16);
        if (b.breakup)
        {
            const auto coordinate = work.kernel.coordinate(r);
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
            for (const auto& s : work.schema.segments())
                split_parent(s.lower_mass_kg);
            split_parent(work.schema.segments().back().upper_mass_kg);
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
            cut(cuts, 0, local_upper(spec), work.kernel.coordinate(segment).physical_mass_kg_to_local(kg));
    };
    const auto publish =
        [&](std::size_t r, std::size_t s, double x, double y, double x_local, double y_local, double count)
    {
        work.debit(r, x_local, count);
        work.debit(s, y_local, count);
        add_atom(work.kernel, work.actual_pairs, r, x_local, count);
        add_atom(work.kernel, work.actual_pairs, s, y_local, count);
        work.coalesced += count;
        work.record.allocations.push_back({EqmomAllocationKind::Coalescence, count, r, s, x, y, x + y});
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
        const auto left_coordinate = work.kernel.coordinate(r);
        for (std::size_t s = r; s < segments.size(); ++s)
        {
            const auto& right = work.pre.inversion.segments[s];
            const auto right_coordinate = work.kernel.coordinate(s);
            const double rate_scale = (r == s ? 0.5 : 1) * (work.batch.duration_s / work.batch.bulk_volume_m3);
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
                                for (const auto& p : panel_rule(work.kernel, r, a, al, au, atom_a, refinement, cluster))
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
                                                panel_rule(work.kernel, s, b, bl, bu, atom_b, refinement))
                                            {
                                                const double y = right_coordinate.local_to_physical_mass_kg(q.local);
                                                const double rate = kernel_value(law, x, y);
                                                const double count =
                                                    work.kernel.legacy_encoding()
                                                        ? (p.weight * rate_scale) * q.weight * rate
                                                        : detail::binary64::product(
                                                              {p.weight, q.weight, rate, work.batch.duration_s,
                                                                  r == s ? .5 : 1.},
                                                              work.batch.bulk_volume_m3);
                                                require(nonnegative(count) &&
                                                            (work.kernel.legacy_encoding() || count > 0 || rate == 0),
                                                    IntegrationFailure, "Invalid or unresolved EQMOM pair count.");
                                                if (count > 0)
                                                    emit(Pair{x, y, p.local, q.local, count});
                                            }
                                        });
                                }
                            });
                    };
                    if (work.kernel.legacy_encoding() || (a.width == 0 && b.width == 0))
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
                                add_atom(work.kernel, channels.first(width), r, p.x_local, p.count);
                                add_atom(work.kernel, channels.subspan(width, width), s, p.y_local, p.count);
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

void births(SourceWork& work)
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
        work.produce(*r, work.kernel.coordinate(*r).physical_mass_kg_to_local(birth.mass_kg), count);
        work.material({EqmomAllocationKind::Birth, count, {}, {}, 0, 0, birth.mass_kg}, birth.counterpart,
            scaled_material(work.kernel, count, birth.mass_kg));
    }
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
        const auto coordinate = work.kernel.coordinate(r);
        const double representative = coordinate.local_to_physical_mass_kg(component.local_mean);
        require(schema.owning_segment(representative) == r, SupportViolation,
            "EQMOM birth mean has no owner in its declared segment.");
        const auto exact = eqmom_restricted_moments(spec.kernel, component, 0, local_upper(spec));
        add_block(schema, work.endpoint, r, exact);
        add_block(schema, work.created, r, exact);
        work.born += exact[0];
        const bool legacy = work.kernel.legacy_encoding();
        const int units = legacy ? 0 : coordinate.contraction_exponent(exact);
        Sum extensive_mass, replay_mass;
        if (legacy)
            extensive_mass += coordinate.segment_mass_kg(exact);
        else
            for (std::size_t k = 0; k <= coordinate.mass_order(); ++k)
                coordinate.mass_term(k, exact[k]).append_to(extensive_mass, units);
        // Freeze positive samples for thermal replay of the birth packet.
        for (const auto& p : panel_rule(work.kernel, r, component, 0, local_upper(spec), atomic))
        {
            const double mass = coordinate.local_to_physical_mass_kg(p.local);
            require(schema.owning_segment(mass) == r, SupportViolation, "EQMOM birth sample left its segment.");
            if (legacy)
                add_product(replay_mass, p.weight, mass);
            else
                ScaledMass::product({p.weight, mass}).append_to(replay_mass, units);
            work.material({EqmomAllocationKind::Birth, p.weight, {}, {}, 0, 0, mass}, birth.counterpart,
                scaled_material(work.kernel, p.weight, mass));
        }
        require(agrees(replay_mass.value(), extensive_mass.value(), roundoff), IntegrationFailure,
            "EQMOM birth replay did not reproduce the integrated material.");
    }
}

void film(SourceWork& work, const CellSpeciesState& initial)
{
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
    struct FilmSample
    {
        double alpha, equilibrium;
    };
    std::vector<FilmSample> samples;
    double largest_alpha = 1;
    for (const auto& point : work.pre.rule.points)
    {
        const auto values = law.values(point, schema.segments()[point.segment_index].law_regime_tag);
        require(nonnegative(values.coefficient_m_per_s) && nonnegative(values.transfer_area_m2) &&
                    nonnegative(values.equilibrium_mol_per_m3),
            InvalidInput, "Invalid EQMOM frozen film properties.");
        const double alpha = ((work.batch.duration_s / law.liquid_volume_m3) * point.weight) *
                             values.coefficient_m_per_s * values.transfer_area_m2;
        require(nonnegative(alpha), IntegrationFailure, "Unrepresentable EQMOM film coefficient.");
        samples.push_back({alpha, values.equilibrium_mol_per_m3});
        largest_alpha = std::max(largest_alpha, alpha);
    }

    if (std::ranges::none_of(samples, [](const auto& sample) { return sample.alpha > 0; }))
    {
        for (std::size_t k = 0; k < work.endpoint.size(); ++k)
            work.endpoint[k] += work.pre.moments.moments[k];
        return;
    }

    Sum denominator, dissolved_endpoint;
    denominator += 1 / largest_alpha;
    dissolved_endpoint += available / largest_alpha;
    for (const auto& sample : samples)
    {
        const double coefficient = sample.alpha / largest_alpha;
        denominator += coefficient;
        add_product(dissolved_endpoint, coefficient * law.liquid_volume_m3, sample.equilibrium);
    }
    const double solved = dissolved_endpoint.value() / denominator.value();
    require(nonnegative(solved), IntegrationFailure, "Unrepresentable EQMOM implicit dissolved endpoint.");
    Sum net;
    const double lower_mass = schema.segments().front().lower_mass_kg;
    bool all_exit_lower = schema.lower_boundary_policy() == EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum;
    for (std::size_t i = 0; i < samples.size(); ++i)
    {
        const auto& p = work.pre.rule.points[i];
        const auto& local = samples[i];
        if (!(local.alpha > 0))
        {
            all_exit_lower = false;
            work.retain(p.segment_index, p.local_coordinate, p.weight);
            continue;
        }
        // Recenter near the individual equilibrium so a stiff coefficient
        // can recover the transfer when the rounded dissolved endpoint equals equilibrium.
        const double response = (local.alpha / largest_alpha) / denominator.value();
        Sum transfer;
        transfer += response * std::fma(-law.liquid_volume_m3, local.equilibrium, available);
        for (const auto& other : samples)
        {
            const double difference = (other.equilibrium - local.equilibrium) * law.liquid_volume_m3;
            add_product(transfer, response * other.alpha, difference);
        }
        const double amount = transfer.value();
        const double mass = std::fma(amount / p.weight, molar_mass, p.physical_mass_kg);
        require(std::isfinite(mass), IntegrationFailure, "EQMOM implicit film resize is nonfinite.");
        if (mass < 0)
            throw Failure{SpeciesDonorOverdraw, "EQMOM implicit film exceeds the original bubble mass.",
                EqmomDonorShortfall{p.segment_index, i, law.species, SpeciesPhase::Dispersed, -amount,
                    p.weight * (p.physical_mass_kg / molar_mass)}};
        require(agrees((mass - p.physical_mass_kg) / molar_mass, amount / p.weight, roundoff,
                    std::abs(p.physical_mass_kg / molar_mass)),
            IntegrationFailure, "EQMOM film resize does not represent the solved material exchange.");
        work.debit(p.segment_index, p.local_coordinate, p.weight);
        const auto destination = schema.owning_segment(mass);
        all_exit_lower &= mass < lower_mass;
        const auto record_resize = [&]
        {
            std::vector<double> packet(work.pre.moles.size());
            packet[species] = amount;
            work.material({EqmomAllocationKind::Film, p.weight, p.segment_index, {}, p.physical_mass_kg, 0, mass},
                EqmomPhaseExchange::Dissolved, 0, packet, false);
        };
        if (!work.kernel.legacy_encoding())
            record_resize();
        if (mass > 0)
            work.product(mass, p.weight, p.segment_index, false);
        else
            work.terminal(Terminal::Lower, mass, p.weight, p.segment_index, false);
        const double from_original = destination ? std::max(0., p.physical_mass_kg - mass) : p.physical_mass_kg;
        work.reserve_original_material(scaled_material(work.kernel, p.weight, from_original));
        net += amount;
        if (work.kernel.legacy_encoding())
            record_resize();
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
    Sum audited;
    audited += available;
    for (const double part : net.components())
        audited += -part;
    require(agrees(audited.value(), solved, roundoff, available), InconsistentEndpoint,
        "EQMOM film exchange disagrees with the shared dissolved solve.");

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
    }
}

EqmomInterfaceReceipt crossing(const KernelSchema& kernel, std::size_t index, const Sum& f, const Sum& b)
{
    const auto& schema = kernel.population();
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
    require(eqmom_kernel_detail::crossing_mass_balances(kernel, receipt), InconsistentEndpoint,
        "EQMOM crossing local incidences do not cancel in physical kg.");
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

EqmomPopulationAdvance finish(SourceWork& work, const CellSpeciesState& initial)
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
    signed_change.reserve(work.endpoint.size());
    for (std::size_t k = 0; k < work.endpoint.size(); ++k)
    {
        Sum change = work.created[k];
        for (const double part : work.consumed[k].components())
            change += -part;
        signed_change.push_back(change.value());
        change += work.pre.moments.moments[k];
        const double scale = std::max(work.consumed[k].value(), work.created[k].value());
        require(
            agrees(change.value(), endpoint.moments.moments[k], work.controls.integration_relative_tolerance, scale),
            InconsistentEndpoint, "EQMOM signed local source moments do not balance the positive endpoint.");
    }

    try
    {
        endpoint.population.shape = pack_moments(work.kernel, endpoint.population.number, moles, endpoint.moments);
        endpoint.moments = unpack_moments(work.kernel, endpoint.population.number, moles, endpoint.population.shape);
        const auto inversion = invert_moments(work.kernel, endpoint.moments);
        for (std::size_t r = 0; r < inversion.segments.size(); ++r)
            if (!inversion.segments[r].valid())
                throw Failure{UnrepresentableEndpoint,
                    "EQMOM endpoint inversion rejected segment " + std::to_string(r) + " with status " +
                        std::to_string(static_cast<int>(inversion.segments[r].status)) + "."};
        endpoint.quadrature = build_quadrature(work.kernel, endpoint.moments, inversion);
    }
    catch (const std::invalid_argument& error)
    {
        EqmomPopulationAdvance failed;
        failed.status = UnrepresentableEndpoint;
        failed.diagnostic = error.what();
        return failed;
    }
    work.record.successor_moments = endpoint.moments;
    work.record.coalescence_count = work.coalesced.value();
    work.record.breakup_count = work.broken.value();
    for (std::size_t k = 0; k < work.forward.size(); ++k)
        work.record.crossings.push_back(crossing(work.kernel, k, work.forward[k], work.backward[k]));
    EqmomPopulationAdvance result;
    result.status = Accepted;
    result.endpoint = std::move(endpoint);
    result.crossings = work.record.crossings;
    result.replay.push_back(std::make_shared<const EqmomSubstepReplayRecord>(std::move(work.record)));
    return result;
}

void validate_batch(const KernelSchema& kernel, const EqmomEventBatch& batch, const EqmomSourceControls& controls)
{
    const auto& schema = kernel.population();
    const double end = batch.start_time_s + batch.duration_s;
    require(batch.family_fingerprint == kernel.fingerprint() && std::isfinite(batch.start_time_s) &&
                batch.duration_s > 0 && std::isfinite(end) && end > batch.start_time_s &&
                std::isfinite(batch.bulk_volume_m3) && batch.bulk_volume_m3 > 0,
        InvalidInput, "Invalid EQMOM event batch provenance, time or volume.");
    require(controls.integration_relative_tolerance >= roundoff && controls.integration_relative_tolerance < 1 &&
                controls.max_panel_refinements <= max_admitted_panel_refinements,
        InvalidInput, "Invalid EQMOM panel integration controls.");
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
    }
    return {moments, true};
}

EqmomPopulationAdvance join(const KernelSchema& kernel, EqmomPopulationAdvance first, EqmomPopulationAdvance second)
{
    for (std::size_t i = 0; i < first.crossings.size(); ++i)
    {
        Sum forward, backward;
        forward += first.crossings[i].forward_count;
        forward += second.crossings[i].forward_count;
        backward += first.crossings[i].backward_count;
        backward += second.crossings[i].backward_count;
        first.crossings[i] = crossing(kernel, i, forward, backward);
    }
    first.endpoint = std::move(second.endpoint);
    first.replay.insert(first.replay.end(), std::make_move_iterator(second.replay.begin()),
        std::make_move_iterator(second.replay.end()));
    return first;
}
} // namespace

EqmomPopulationAdvance eqmom_kernel_detail::advance_population(const KernelSchema& kernel,
    const CellSpeciesState& species, const EqmomPopulationState& population, const EqmomEventBatch& batch,
    const EqmomSourceControls& controls)
{
    EqmomEventStatus exception_status = InvalidInput;
    try
    {
        validate_batch(kernel, batch, controls);
        exception_status = InvalidState;
        const auto frozen = freeze(kernel, species, population);
        exception_status = InvalidInput;
        SourceWork work(kernel, batch, controls, frozen);
        certify_support(work);
        if (batch.film)
            film(work, species);
        else
        {
            integrate_donors(work);
            integrate_pairs(work);
        }
        births(work);
        auto result = finish(work, species);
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

EqmomPopulationAdvance eqmom_kernel_detail::advance_substepped(const KernelSchema& kernel,
    const CellSpeciesState& species, const EqmomPopulationState& population, const EqmomEventBatch& batch,
    const EqmomSubstepControls& controls, const eqmom_source_detail::StageEvents& stage_events,
    eqmom_source_detail::SubstepSchedule* schedule)
{
    using eqmom_source_detail::SubstepSchedule;
    const auto& schema = kernel.population();
    if (!(controls.relative_tolerance > 0 && controls.relative_tolerance < 1 &&
            nonnegative(controls.absolute_moment_tolerance) && controls.max_halvings <= 20))
        return rejected(InvalidInput, "Invalid EQMOM step-doubling controls.");

    SubstepSchedule accepted_schedule;
    std::size_t next_leaf = 0, attempts = 0, refinements = 0, crossing_refinements = 0;
    const auto run = [&](const CellSpeciesState& stocks, const EqmomPopulationState& state, EqmomEventBatch trial)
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
        return advance_population(kernel, stocks, state, trial, controls.source);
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
        if (!retain_partition)
        {
            full = run(stocks, state, interval);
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
            auto first = run(stocks, state, left);
            if (!refineable(first.status))
                return first;
            if (first.accepted())
            {
                auto second = run(first.endpoint->species, first.endpoint->population, right);
                if (!refineable(second.status))
                    return second;
                if (full.accepted() && second.accepted())
                {
                    const auto agreement = compare_steps(full, first, second, controls);
                    if (agreement.moments && agreement.crossings)
                    {
                        if (schedule && node != 1)
                            accepted_schedule.leaves.push_back(node);
                        return join(kernel, std::move(first), std::move(second));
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
        return join(kernel, std::move(first), std::move(second));
    };

    try
    {
        auto result = solve(solve, species, population, batch, 0, 1, schedule && !schedule->leaves.empty());
        if (result.accepted() && schedule)
        {
            require(next_leaf == schedule->leaves.size(), InvalidInput, "Extra leaves in EQMOM substep schedule.");
            *schedule = std::move(accepted_schedule);
        }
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

#ifndef SIMPLEFLUID_EQMOM_TEST_PROVIDER
EqmomPopulationAdvance advance_eqmom_population(const EqmomPopulationSchema& schema, const CellSpeciesState& species,
    const EqmomPopulationState& population, const EqmomEventBatch& batch, const EqmomSourceControls& controls)
{
    return advance_population(KernelSchema{schema}, species, population, batch, controls);
}

EqmomPopulationAdvance eqmom_source_detail::advance_substepped(const EqmomPopulationSchema& schema,
    const CellSpeciesState& species, const EqmomPopulationState& population, const EqmomEventBatch& batch,
    const EqmomSubstepControls& controls, const StageEvents& stage_events, SubstepSchedule* schedule)
{
    return eqmom_kernel_detail::advance_substepped(
        KernelSchema{schema}, species, population, batch, controls, stage_events, schedule);
}
EqmomPopulationAdvance advance_eqmom_population_substepped(const EqmomPopulationSchema& schema,
    const CellSpeciesState& species, const EqmomPopulationState& population, const EqmomEventBatch& batch,
    const EqmomSubstepControls& controls)
{
    return eqmom_source_detail::advance_substepped(schema, species, population, batch, controls, {});
}
#endif
} // namespace SimpleFluid::Reacting
