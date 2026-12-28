/** @file EqmomPopulationDonors.cc
 * @brief Frozen donor reservation and growth, breakup, and coalescence cubature.
 */
#include "MoM/details/EqmomPopulationEventWork.hh"

#include "MoM/details/EqmomSourceReceipts.hh"
#include "MoM/details/EqmomSymmetricKernel.hh"

#include <boost/math/quadrature/gauss.hpp>

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <initializer_list>
#include <numeric>
#include <optional>
#include <utility>

namespace SimpleFluid::Reacting::eqmom_event_detail
{
using eqmom_coordinate_detail::EqmomSegmentCoordinate;
using eqmom_source_detail::OverlapOutlet;
using eqmom_source_detail::scaled_material;
using EqmomCharacteristicDetail::Characteristic;
using EqmomCharacteristicDetail::Terminal;
using enum EqmomEventStatus;

bool has_coalescence(const EqmomCoalescenceLaw& law)
{
    return law.kernel || law.constant > 0 || law.additive > 0;
}

namespace
{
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

double bounded_value(double evaluated, double bound)
{
    require(nonnegative(evaluated) && evaluated <= bound, InvalidInput,
        "EQMOM law evaluation exceeds its declared nonnegative support bound.");
    return evaluated;
}

double pair_bound(const SourceWork& work, std::size_t r, std::size_t s)
{
    return work.coalescence_pair_bounds.empty() ? work.coalescence_bound : work.coalescence_pair_bounds[r][s];
}

double kernel_value(const SourceWork& work, std::size_t r, std::size_t s, double x, double y, bool secondary = false)
{
    const auto& law = work.batch.coalescence;
    if (!law.kernel)
    {
        const double value =
            secondary && law.additive == 0. ? law.constant : std::fma(law.additive, x + y, law.constant);
        if (secondary)
            require(nonnegative(value), InvalidInput, "Invalid EQMOM secondary coalescence rate.");
        return value;
    }
    const double bound = pair_bound(work, r, s);
    const double forward = bounded_value(law.kernel(x, y), bound);
    const double backward = bounded_value(law.kernel(y, x), bound);
    require(secondary ? forward == backward : agrees(forward, backward, roundoff), InvalidInput,
        "EQMOM coalescence kernel must be symmetric.");
    return forward;
}

double secondary_rate(const SourceWork& work, std::size_t i, std::size_t j)
{
    const auto& a = work.pre.rule.points[i];
    const auto& b = work.pre.rule.points[j];
    const auto evaluate = [&]
    { return kernel_value(work, a.segment_index, b.segment_index, a.physical_mass_kg, b.physical_mass_kg, true); };
    if (work.secondary_rates.empty() || work.rate_rounding != std::fegetround())
        return evaluate();
    const auto [first, second] = std::minmax(i, j);
    auto& rate = work.secondary_rates[second * (second + 1) / 2 + first];
    if (rate >= 0.)
        return rate;
    // Certify both directions against the pair bound before publishing anything for reuse.
    const double value = evaluate();
    if (work.rate_rounding == std::fegetround())
        rate = value;
    return value;
}

bool reserve_envelope(const EqmomEventBatch& batch)
{
    return (batch.coalescence.segment_pair_bound || batch.coalescence.occupied_bound) && !batch.growth &&
           batch.collision_measure == EqmomCollisionMeasure::Continuous;
}

double coalescence_fraction(const SourceWork& work, std::size_t r, double x)
{
    const auto& law = work.batch.coalescence;
    if (law.segment_pair_bound)
    {
        if (reserve_envelope(work.batch))
            return work.coalescence_pair_fractions[r].value();
        Sum fraction;
        for (const auto& p : work.pre.rule.points)
        {
            const double rate = kernel_value(work, r, p.segment_index, x, p.physical_mass_kg);
            fraction.append(
                detail::binary64::product_terms({work.batch.duration_s, rate, p.weight}, work.batch.bulk_volume_m3));
        }
        return fraction.value();
    }
    const double dt_volume = work.batch.duration_s / work.batch.bulk_volume_m3;
    const double count = work.pre.number;
    if (!law.kernel)
    {
        if (!(law.additive > 0))
            return dt_volume * law.constant * count;
        const double physical_mass_sum = work.pre.scaled_mass * work.schema.mass_scale_kg();
        return dt_volume * std::fma(law.additive, std::fma(x, count, physical_mass_sum), law.constant * count);
    }
    // A nonlinear partner integral on the secondary nodes need not match
    // the cut-resolved product cubature. Reserve the certified envelope
    // instead and return the noncolliding fraction on that same cubature.
    if (reserve_envelope(work.batch))
        return dt_volume * count * work.coalescence_bound;
    Sum marginal;
    for (const auto& p : work.pre.rule.points)
        add_product(marginal, kernel_value(work, r, p.segment_index, x, p.physical_mass_kg), p.weight);
    return dt_volume * marginal.value();
}

struct Fractions
{
    double coalescence = 0, breakup = 0, disappearance = 0, growth = 0, stationary = 0;
};

double reserve_fraction(double original, std::initializer_list<double> withdrawals, std::size_t segment,
    const Sum* strict_pair_bound = nullptr)
{
    Sum remaining, requested;
    remaining += original;
    for (const double withdrawal : withdrawals)
    {
        require(nonnegative(withdrawal), InvalidInput, "Invalid EQMOM withdrawal fraction.");
        requested += withdrawal;
        remaining += -withdrawal;
    }
    if (strict_pair_bound)
        for (const double part : strict_pair_bound->components())
        {
            requested += part;
            remaining += -part;
        }
    // Division can leave a sub-ulp positive remainder even for a full
    // reservation. The represented request must also be strictly below one.
    if (remaining.value() < 0 || (strict_pair_bound && !(remaining.value() > 0 && requested.value() < original)))
        throw Failure{CountDonorOverdraw,
            strict_pair_bound ? "Joint EQMOM withdrawal bounds must be below the frozen donor count."
                              : "Joint EQMOM withdrawals exceed the frozen donor count.",
            EqmomDonorShortfall{segment, {}, {}, {}, requested.value(), original}};
    return remaining.value();
}

void certify_coalescence_pairs(SourceWork& work)
{
    const auto& b = work.batch;
    const auto size = work.schema.segments().size();
    auto& bounds = work.coalescence_pair_bounds;
    auto& fractions = work.coalescence_pair_fractions;
    bounds.resize(size);
    const bool secondary = b.collision_measure == EqmomCollisionMeasure::Secondary;
    if (!secondary)
        fractions.resize(size);
    std::vector<std::size_t> occupied;
    for (std::size_t r = 0; r < size; ++r)
        if (work.pre.inversion.segments[r].active_components)
        {
            occupied.push_back(r);
            bounds[r].resize(size);
        }

    const auto add_fraction = [&](std::size_t donor, std::size_t partner, double bound)
    {
        const double count = work.pre.moments.segment(work.schema, partner).front();
        // The fractional product can be finite even when K*N or dt/V overflows.
        int exponent;
        const auto term =
            detail::binary64::normalized_ratio({b.duration_s, bound, count}, {b.bulk_volume_m3}, exponent);
        require(bound == 0. || std::scalbn(term.value(), exponent) > 0., IntegrationFailure,
            "Unrepresentable positive collision reservation.");
        for (const double part : term.components())
            fractions[donor] += std::scalbn(part, exponent);
    };
    const bool secondary_bound = secondary && b.coalescence.mass_pair_bound;
    // Only a missing support certificate needs the maxima. Each Euler evaluation
    // owns a different frozen rule, including the corrector after a new tail appears.
    std::vector<double> max_mass;
    const auto certificate = [&](std::size_t r, std::size_t s)
    {
        const auto bound = b.coalescence.segment_pair_bound(work.schema, r, s);
        require(bound ? nonnegative(*bound) : secondary_bound, SupportViolation,
            "EQMOM coalescence has no finite nonnegative certificate for an occupied segment pair.");
        return bound;
    };
    const auto node_certificate = [&](std::size_t r, std::size_t s)
    {
        if (max_mass.empty())
        {
            max_mass.resize(size);
            for (const auto& point : work.pre.rule.points)
            {
                const double mass = point.physical_mass_kg;
                require(point.segment_index < size && std::isfinite(mass) && mass > 0., SupportViolation,
                    "Invalid EQMOM secondary collision donor mass or segment.");
                auto& maximum = max_mass[point.segment_index];
                maximum = std::max(maximum, mass);
            }
            for (const auto k : occupied)
                require(max_mass[k] > 0., SupportViolation, "Occupied EQMOM collision segment has no secondary donor.");
        }
        const double pair = b.coalescence.mass_pair_bound(max_mass[r], max_mass[s]);
        require(nonnegative(pair), SupportViolation,
            "EQMOM coalescence has no finite nonnegative certificate for a secondary mass pair.");
        require(r == s || pair == b.coalescence.mass_pair_bound(max_mass[s], max_mass[r]), InvalidInput,
            "EQMOM coalescence mass pair certificates must be symmetric.");
        return pair;
    };
    for (std::size_t i = 0; i < occupied.size(); ++i)
    {
        const auto s = occupied[i];
        // A provider may tighten the prefix using a model-specific drag
        // certificate. The prefix ending at s covers every pair r <= s.
        double prefix = std::numeric_limits<double>::infinity();
        if (b.coalescence.occupied_bound)
        {
            const auto value = b.coalescence.occupied_bound(work.schema, s);
            require(value ? nonnegative(*value) : secondary_bound, SupportViolation,
                "EQMOM coalescence has no finite certificate for an occupied prefix.");
            if (value)
                prefix = *value;
        }
        for (const auto r : std::span{occupied}.first(i + 1))
        {
            const auto support = certificate(r, s);
            require(r == s || support == certificate(s, r), InvalidInput,
                "EQMOM coalescence segment pair certificates must be symmetric.");
            const double pair = support ? *support : node_certificate(r, s);
            const double bound = std::min(pair, prefix);
            bounds[r][s] = bounds[s][r] = bound;
            if (!secondary)
            {
                add_fraction(r, s, bound);
                if (r != s)
                    add_fraction(s, r, bound);
            }
        }
    }
}
} // namespace

void certify_support(SourceWork& work)
{
    const auto& b = work.batch;
    work.coalescence_bound = b.coalescence.support_bound;
    if (b.coalescence.segment_pair_bound)
        certify_coalescence_pairs(work);
    else if (b.coalescence.occupied_bound)
    {
        require(bool(b.coalescence.kernel), InvalidInput, "A dynamic EQMOM bound requires a custom kernel.");
        const auto& segments = work.pre.inversion.segments;
        for (std::size_t r = segments.size(); r-- > 0;)
            if (segments[r].active_components)
            {
                const auto bound = b.coalescence.occupied_bound(work.schema, r);
                require(bound && nonnegative(*bound), SupportViolation,
                    "EQMOM coalescence has no finite certificate for the occupied support.");
                work.coalescence_bound = *bound;
                break;
            }
    }
    if (b.collision_measure == EqmomCollisionMeasure::Secondary)
        return;
    for (std::size_t r = 0; r < work.schema.segments().size(); ++r)
    {
        const auto& inversion = work.pre.inversion.segments[r];
        if (inversion.active_components == 0)
            continue;
        double maximum = 0;
        const auto& s = work.schema.segments()[r];
        for (const auto& c : std::span{inversion.components}.first(inversion.active_components))
            maximum = std::max(maximum, c.width > 0 ? s.upper_mass_kg : c.physical_mean_kg);
        const Sum* pair_bound = b.coalescence.segment_pair_bound ? &work.coalescence_pair_fractions[r] : nullptr;
        double pair = pair_bound ? pair_bound->value() : 0.;
        if (!pair_bound && has_coalescence(b.coalescence))
        {
            if (!b.coalescence.kernel && b.coalescence.additive > 0 && !std::isfinite(maximum))
                throw Failure{CountDonorOverdraw, "Additive coalescence has unbounded removal on the occupied tail.",
                    EqmomDonorShortfall{r, {}, {}, {}, maximum, 1}};
            if (b.coalescence.kernel)
            {
                pair = (b.duration_s / b.bulk_volume_m3) * work.pre.number * work.coalescence_bound;
            }
            else
                pair = coalescence_fraction(work, r, maximum);
        }
        const double split = b.breakup ? b.duration_s * b.breakup->support_bounds[r] : 0;
        const double loss = b.disappearance ? b.duration_s * b.disappearance->support_bounds[r] : 0;
        const double grow = b.film ? 1 : b.growth ? b.growth->reserved_fraction.value_or(0) : 0;
        if (!std::isfinite(pair) || !std::isfinite(split) || !std::isfinite(loss))
            throw Failure{CountDonorOverdraw, "EQMOM removal bound is unbounded.",
                EqmomDonorShortfall{r, {}, {}, {}, std::numeric_limits<double>::infinity(), 1}};
        reserve_fraction(1, {grow, pair_bound ? 0. : pair, split, loss}, r, pair_bound);
    }
}

namespace
{
Fractions fractions(const SourceWork& work, std::size_t r, double x)
{
    const auto& b = work.batch;
    const auto tag = work.schema.segments()[r].law_regime_tag;
    const Sum* envelope =
        b.coalescence.segment_pair_bound && reserve_envelope(b) ? &work.coalescence_pair_fractions[r] : nullptr;
    Fractions f;
    f.coalescence = envelope ? envelope->value() : coalescence_fraction(work, r, x);
    if (b.breakup)
        f.breakup = b.duration_s * bounded_value(b.breakup->frequency(x, tag), b.breakup->support_bounds[r]);
    if (b.disappearance)
        f.disappearance =
            b.duration_s * bounded_value(b.disappearance->frequency(x, tag), b.disappearance->support_bounds[r]);
    const auto fixed = b.growth ? b.growth->reserved_fraction : std::nullopt;
    f.growth = fixed.value_or(0);
    f.stationary =
        reserve_fraction(1, {envelope ? 0. : f.coalescence, f.breakup, f.disappearance, f.growth}, r, envelope);
    if (b.growth && !fixed)
    {
        f.growth = f.stationary;
        f.stationary = 0;
    }
    return f;
}

Fractions secondary_fractions(const SourceWork& work, std::size_t i)
{
    const auto& batch = work.batch;
    const auto& points = work.pre.rule.points;
    const auto& donor = points[i];
    Sum requested;
    int scale = 0;
    const auto reserve = [&](std::initializer_list<double> factors, double divisor, bool check_subnormal)
    {
        int exponent;
        const auto term = detail::binary64::normalized_ratio(factors, {divisor}, exponent);
        // Verify the representability of tiny reservations before scaling.
        if (check_subnormal && exponent < std::numeric_limits<double>::min_exponent + 4)
        {
            const double fraction = detail::binary64::checked_scale(term.value(), exponent);
            if (!std::isnormal(fraction))
            {
                requested += std::scalbn(fraction, -scale);
                return;
            }
        }
        // An excessive fraction can exceed the binary64 range even when its
        // requested count is finite. Keep the sum scaled for the shortfall.
        constexpr int headroom = std::numeric_limits<double>::max_exponent / 2;
        const int next_scale = std::max(scale, exponent - headroom);
        if (next_scale != scale)
        {
            const auto [high, low] = requested.components();
            requested =
                Sum::from_components(std::scalbn(high, scale - next_scale), std::scalbn(low, scale - next_scale));
            scale = next_scale;
        }
        for (const double part : term.components())
            requested += std::scalbn(part, exponent - scale);
    };

    if (has_coalescence(batch.coalescence))
        for (std::size_t j = 0; j < points.size(); ++j)
            reserve({batch.duration_s, secondary_rate(work, i, j), points[j].weight}, batch.bulk_volume_m3, true);
    Fractions result;
    result.coalescence = requested.value();
    if (batch.breakup)
    {
        const auto r = donor.segment_index;
        const auto tag = work.schema.segments()[r].law_regime_tag;
        const double frequency =
            bounded_value(batch.breakup->frequency(donor.physical_mass_kg, tag), batch.breakup->support_bounds[r]);
        reserve({batch.duration_s, frequency}, 1., false);
        result.breakup = batch.duration_s * frequency;
    }
    const double available = std::scalbn(1., -scale);
    Sum remaining;
    remaining += available;
    for (const double part : requested.components())
        remaining += -part;
    if (!(requested.value() < available && remaining.value() > 0.))
    {
        int weight_exponent;
        const double weight = std::frexp(donor.weight, &weight_exponent);
        throw Failure{CountDonorOverdraw, "Joint EQMOM withdrawals must be below the frozen donor count.",
            EqmomDonorShortfall{donor.segment_index, i, {}, {},
                std::scalbn(weight * requested.value(), scale + weight_exponent), donor.weight}};
    }
    // The admitted fractions have unit scale. Keep the published complement
    // consistent with the rounded event marginals when they leave a remainder.
    Sum stationary;
    stationary += 1.;
    stationary += -result.coalescence;
    stationary += -result.breakup;
    result.stationary = stationary.value() > 0. ? stationary.value() : remaining.value();
    return result;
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
        const auto integrate =
            [&](double lo, double hi, double start, double end, std::vector<Outcome>& rule, bool higher)
        {
            using HigherRule = boost::math::quadrature::gauss<double, 20>;
            const std::span<const double> nodes =
                higher ? std::span<const double>{HigherRule::abscissa()} : std::span<const double>{gauss_points};
            const std::span<const double> weights =
                higher ? std::span<const double>{HigherRule::weights()} : std::span<const double>{gauss_weights};
            const double mid = std::midpoint(start, end);
            const double half = (end - start) / 2;
            MomentSums sums(9 + 2 * destination_width);
            for (std::size_t i = 0; i < nodes.size(); ++i)
                for (const double sign : {-1., 1.})
                {
                    const double u = std::fma(sign * half, nodes[i], mid);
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
                    const double probability = (half * weights[i] * value) * jacobian;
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
            std::vector<Outcome> fine;
            const double mid = std::midpoint(start, end);
            const auto compare = [&](bool higher)
            {
                std::vector<Outcome> coarse;
                fine.clear();
                const auto old = integrate(lo, hi, start, end, coarse, higher);
                auto newer = integrate(lo, hi, start, mid, fine, higher);
                const auto right = integrate(lo, hi, mid, end, fine, higher);
                for (std::size_t k = 0; k < old.size(); ++k)
                {
                    newer[k].append(right[k]);
                    if (!agrees(old[k].value(), newer[k].value(), work.controls.integration_relative_tolerance))
                        return false;
                }
                return true;
            };
            // Under eta ~ u^3, the Beta(2,2) fourth-moment integrand has
            // degree 20. Bisecting the touching child alone cannot improve
            // a scale-invariant relative error. Retest both rules at GL20.
            const bool resolved = compare(false) || ((lo == 0. || hi == 1.) && compare(true));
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

std::vector<Measure> donor_rule(const SourceWork& work, std::size_t r, const EqmomPrimaryComponent& component,
    double lo, double hi, bool atom, unsigned refinement, bool cluster = false)
{
    if (atom || work.record.stage == EqmomReplayStage::Unsplit)
        return panel_rule(work.schema, r, component, lo, hi, atom, refinement, cluster);
    try
    {
        return eqmom_source_detail::positive_rule(work.schema.segments()[r].kernel, component, lo, hi,
            EqmomSegmentCoordinate{work.schema, r}, refinement, cluster,
            eqmom_source_detail::PositiveRulePolicy::Collision, work.panel_stats);
    }
    catch (const std::invalid_argument& error)
    {
        throw Failure{IntegrationFailure, error.what()};
    }
}

std::vector<DonorPoint> plan_donor_panel(const SourceWork& work, std::size_t r, const EqmomPrimaryComponent& component,
    double lo, double hi, bool atom, unsigned refinement, const Characteristic* affine_route, double anchor)
{
    std::vector<DonorPoint> rule;
    const auto& spec = work.schema.segments()[r];
    const auto coordinate = EqmomSegmentCoordinate{work.schema, r};
    for (const auto& point : donor_rule(work, r, component, lo, hi, atom, refinement))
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
                    // For a dilation the intercept in kg is exactly zero.
                    // Subtracting a distant panel anchor can erase small donors.
                    const double slope = *affine_route->affine_slope;
                    donor.route->mass =
                        affine_route->pure_dilation ? slope * x : std::fma(slope, x - anchor, affine_route->mass);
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

// Keep one count unit across successive refinements, including the
// breakup products and both pair marginals. Only lift small weights so
// large counts cannot force representable smaller packets down to zero.
template<class Point> int signature_shift(const std::vector<Point>& points, double Point::* count)
{
    double peak = 0.;
    for (const auto& point : points)
        peak = std::max(peak, point.*count);
    return peak > 0 ? std::max(0, -std::ilogb(peak)) : 0;
}

std::vector<double> route_signature(
    const SourceWork& work, std::size_t segment, const std::vector<DonorPoint>& points, int shift)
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
        const double weight = std::scalbn(point.weight, shift);
        double weighted_power = weight;
        for (std::size_t k = 0; k < 5; ++k)
        {
            for (std::size_t operation = 0; operation < fractions.size(); ++operation)
                values_by_route[extra + 4 * k + operation] += weighted_power * fractions[operation];
            weighted_power *= point.local;
        }
        if (point.fraction.breakup > 0)
            for (const auto& outcome : point.daughters)
            {
                const double count = detail::binary64::product({weight, point.fraction.breakup, outcome.probability});
                const double first = outcome.fraction * point.mass;
                const auto products = std::span{values_by_route}.subspan(daughter_offset);
                add_product_signature(work, products.first(product_width), first, count);
                add_product_signature(work, products.subspan(product_width), point.mass - first, count);
            }
        if (!point.route)
            continue;
        const auto& route = *point.route;
        const double count = weighted_count(weight, point.fraction.growth);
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
    RawMoments before{}, after{};
};

std::optional<AffineProjection> affine_projection(const SourceWork& work, std::size_t source, double anchor,
    const Characteristic& route, const RawMoments& restricted, std::span<const DonorPoint> points)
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
    for (std::size_t k = 0; k < raw_width(schema, source); ++k)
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
    RawMoments power{1};
    for (std::size_t k = 0; k < raw_width(schema, target); ++k)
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
        const int shift = signature_shift(points, &DonorPoint::weight);
        auto old = route_signature(work, r, points, shift);
        bool resolved = false;
        for (unsigned j = 1; j <= work.controls.max_panel_refinements; ++j)
        {
            points = plan_donor_panel(work, r, component, lo, hi, atom, j, affine ? &*affine : nullptr, anchor);
            work.record.donor_evaluations += points.size();
            auto newer = route_signature(work, r, points, shift);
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
            add_raw_moments(work.schema, work.consumed, r, projection->before);
            add_raw_moments(work.schema, work.endpoint, *affine->segment, projection->after);
            add_raw_moments(work.schema, work.created, *affine->segment, projection->after);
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
} // namespace

void integrate_donors(SourceWork& work)
{
    const auto& b = work.batch;
    if (!b.growth && !b.breakup && !b.disappearance && !has_coalescence(b.coalescence))
    {
        for (std::size_t i = 0; i < work.endpoint.size(); ++i)
            work.endpoint[i] += work.pre.moments.moments[i];
        return;
    }
    if (b.collision_measure == EqmomCollisionMeasure::Secondary)
    {
        const auto size = work.pre.rule.points.size();
        // Bound scratch to 16,640 bytes. Larger rules use the original direct evaluation.
        if (size <= 64 && b.coalescence.segment_pair_bound &&
            b.coalescence.kernel.target<eqmom_source_detail::SymmetricKernel>())
        {
            work.rate_rounding = std::fegetround();
            if (work.rate_rounding >= 0)
                work.secondary_rates.assign(size * (size + 1) / 2, -1.);
        }
        std::vector<Fractions> reservations;
        reservations.reserve(size);
        for (std::size_t i = 0; i < size; ++i)
            reservations.push_back(secondary_fractions(work, i));
        for (std::size_t i = 0; i < size; ++i)
        {
            const auto& p = work.pre.rule.points[i];
            const std::size_t r = p.segment_index;
            const auto& f = reservations[i];
            if (work.stationary_fractions)
                work.stationary_fractions->push_back(f.stationary);
            ++work.record.donor_evaluations;
            if (f.stationary > 0.)
                work.retain(r, p.local_coordinate, weighted_count(p.weight, f.stationary));
            if (f.coalescence > 0.)
                add_atom(
                    work.schema, work.expected_pairs, r, p.local_coordinate, weighted_count(p.weight, f.coalescence));
            if (f.breakup > 0.)
                breakup(work, r, p.local_coordinate, p.physical_mass_kg, weighted_count(p.weight, f.breakup),
                    daughter_rule(work, p.physical_mass_kg, r));
        }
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

namespace
{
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
} // namespace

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
    struct Pair
    {
        double x, y, x_local, y_local, count, unused;
    };
    const bool envelope = reserve_envelope(work.batch);
    const auto publish = [&](std::size_t r, std::size_t s, const Pair& pair)
    {
        const auto [x, y, x_local, y_local, count, unused] = pair;
        // The complement is stationary stock, never an event or a birth.
        if (unused > 0.)
        {
            work.add_pair_donor(work.endpoint, r, x_local, unused);
            work.add_pair_donor(work.endpoint, s, y_local, unused);
        }
        if (count == 0.)
            return;
        work.add_pair_donor(work.consumed, r, x_local, count);
        work.add_pair_donor(work.consumed, s, y_local, count);
        work.coalesced += count;
        work.receipt({EqmomAllocationKind::Coalescence, count, r, s, x, y, x + y});
        work.product(x + y, count, r);
    };
    const auto certify_marginals = [&]
    {
        for (std::size_t k = 0; k < work.actual_pairs.size(); ++k)
            require(agrees(work.actual_pairs[k].value(), work.expected_pairs[k].value(),
                        work.controls.integration_relative_tolerance),
                IntegrationFailure, "EQMOM split pair cubature did not reproduce both reserved donor marginals.");
    };
    if (work.batch.collision_measure == EqmomCollisionMeasure::Secondary)
    {
        const auto points = std::span{work.pre.rule.points};
        for (std::size_t i = 0; i < points.size(); ++i)
        {
            const auto& a = points[i];
            for (std::size_t j = i; j < points.size(); ++j)
            {
                const auto& b = points[j];
                const double rate = secondary_rate(work, i, j);
                if (rate == 0.)
                    continue;
                const double count = detail::binary64::product(
                    {a.weight, b.weight, rate, work.batch.duration_s, i == j ? .5 : 1.}, work.batch.bulk_volume_m3);
                require(
                    count > 0. && std::isfinite(count), IntegrationFailure, "Unresolved EQMOM secondary pair count.");
                publish(a.segment_index, b.segment_index,
                    {a.physical_mass_kg, b.physical_mass_kg, a.local_coordinate, b.local_coordinate, count, 0.});
            }
        }
        certify_marginals();
        return;
    }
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
                                for (const auto& p : donor_rule(work, r, a, al, au, atom_a, refinement, cluster))
                                {
                                    const double x = left_coordinate.local_to_physical_mass_kg(p.local);
                                    Cuts inner;
                                    if (b.width > 0)
                                        relevant_boundaries(work.schema, x + lower_y, x + upper_y,
                                            [&](double boundary) { local_cut(inner, s, boundary - x); });
                                    panels(segments[s].kernel, b, std::move(inner),
                                        [&](double bl, double bu, bool atom_b)
                                        {
                                            for (const auto& q : donor_rule(work, s, b, bl, bu, atom_b, refinement))
                                            {
                                                const double y = right_coordinate.local_to_physical_mass_kg(q.local);
                                                const double rate = kernel_value(work, r, s, x, y);
                                                const double count = detail::binary64::product(
                                                    {p.weight, q.weight, rate, work.batch.duration_s, r == s ? .5 : 1.},
                                                    work.batch.bulk_volume_m3);
                                                require(nonnegative(count) && (count > 0 || rate == 0),
                                                    IntegrationFailure, "Invalid or unresolved EQMOM pair count.");
                                                const double unused =
                                                    envelope ? detail::binary64::product(
                                                                   {p.weight, q.weight, pair_bound(work, r, s) - rate,
                                                                       work.batch.duration_s, r == s ? .5 : 1.},
                                                                   work.batch.bulk_volume_m3)
                                                             : 0.;
                                                if (count > 0 || unused > 0)
                                                    emit(Pair{x, y, p.local, q.local, count, unused});
                                            }
                                        });
                                }
                            });
                    };
                    if (a.width == 0 && b.width == 0)
                    {
                        integrate(0, [&](const Pair& p) { publish(r, s, p); });
                        continue;
                    }
                    std::vector<Pair> pairs;
                    int shift = 0;
                    const auto trial = [&](unsigned refinement)
                    {
                        pairs.clear();
                        integrate(refinement, [&](const Pair& p) { pairs.push_back(p); });
                        if (refinement == 0)
                            shift = signature_shift(pairs, &Pair::count);
                        MomentSums sums(3 * width + 4);
                        auto channels = std::span{sums};
                        for (const auto& p : pairs)
                        {
                            if (p.count == 0.)
                                continue;
                            const double count = std::scalbn(p.count, shift);
                            add_atom(work.schema, channels.first(width), r, p.x_local, count);
                            add_atom(work.schema, channels.subspan(width, width), s, p.y_local, count);
                            add_product_signature(work, channels.subspan(2 * width), p.x + p.y, count);
                        }
                        return values(sums);
                    };
                    auto previous = trial(0);
                    bool converged = false;
                    for (unsigned refinement = 1; refinement <= work.controls.max_panel_refinements; ++refinement)
                    {
                        auto next = trial(refinement);
                        converged = same_signature(previous, next, work.controls.integration_relative_tolerance);
                        if (converged)
                            break;
                        previous = std::move(next);
                    }
                    require(converged, IntegrationFailure,
                        "EQMOM pair cubature did not converge for destination moments and both donor marginals.");
                    for (const auto& pair : pairs)
                        publish(r, s, pair);
                }
        }
    }
    certify_marginals();
}
} // namespace SimpleFluid::Reacting::eqmom_event_detail
