#pragma once

#include "MoM/EqmomPopulationEvents.hh"
#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"

#include <array>
#include <numeric>
#include <optional>
#include <vector>

namespace SimpleFluid::Reacting::eqmom_source_detail
{
using eqmom_coordinate_detail::EqmomMassAbscissa;
using eqmom_coordinate_detail::EqmomSegmentCoordinate;

/** A positive packet or an exact donor remainder, emitted as positive binary64 packets. */
struct OverlapPacketWeight
{
    double stock = 0, debit = 0;

    template<class Emit> void for_each(Emit&& emit) const
    {
        double remaining = stock;
        double subtract = debit;
        while (remaining > subtract)
        {
            eqmom_coordinate_detail::Sum difference;
            difference += remaining;
            difference += -subtract;
            const auto [rounded, correction] = difference.components();
            if (correction >= 0)
            {
                emit(rounded);
                if (correction > 0)
                    emit(correction);
                return;
            }

            // Round the leading packet down. The unresolved debit now fits in the gap to its successor.
            const double leading = std::nextafter(rounded, 0.);
            emit(leading);
            remaining = rounded - leading;
            subtract = -correction;
        }
    }
};

struct OverlapPacketSplit
{
    OverlapPacketWeight staying, transferred;
    double dissolved = 0;
};

inline OverlapPacketSplit split_overlap_weight(double weight, double smaller_weight, bool smaller_transfers)
{
    const double smaller = std::clamp(smaller_weight, 0., weight);
    const OverlapPacketWeight part{smaller}, rest{weight, smaller};
    return smaller_transfers ? OverlapPacketSplit{rest, part} : OverlapPacketSplit{part, rest};
}

/** The two-segment displacement rule for one smooth join. */
class OverlapBand
{
public:
    OverlapBand(double lower_mass, double upper_mass, double lower_root, double upper_root)
        : d_lower_mass(lower_mass), d_upper_mass(upper_mass), d_lower_root(lower_root), d_upper_root(upper_root),
          d_width(eqmom_coordinate_detail::difference_of_cubes_ratio(upper_mass - lower_mass, upper_root, lower_root))
    {
    }

    [[nodiscard]] OverlapPacketSplit split_interior(
        bool forward, const EqmomMassAbscissa& before, const EqmomMassAbscissa& after, double weight) const
    {
        using eqmom_coordinate_detail::difference_of_cubes_ratio;
        // Reflect shrinkage so both directions advance toward progress = 1.
        const double end_root = after.root();
        const auto end = position(after.kg(), end_root, forward);
        const double end_factor = 1 + 2 * end.progress;
        if (forward ? before.kg() <= d_lower_mass : before.kg() >= d_upper_mass)
        {
            const double transfer_factor = 1 + 2 * end.remaining;
            if (end.progress <= end.remaining)
                return split_overlap_weight(
                    weight, weight_ratio({weight, end.progress, end.progress, transfer_factor}), true);
            return split_overlap_weight(
                weight, weight_ratio({weight, end.remaining, end.remaining, end_factor}), false);
        }

        const double start_root = before.root();
        const auto start = position(before.kg(), start_root, forward);
        const double start_factor = 1 + 2 * start.progress;
        const double ratio = end.remaining / start.remaining;
        if (ratio * ratio * end_factor / start_factor < 0.5)
            return split_overlap_weight(
                weight, weight_ratio({weight, ratio, ratio, end_factor}, {start_factor}), false);

        // Compute displacement from the two kg values. Rounded local abscissas can coincide.
        const double displacement = difference_of_cubes_ratio(std::abs(after.kg() - before.kg()), start_root, end_root);
        const double mid_progress = std::midpoint(start.progress, end.progress);
        const double mid_remaining = std::midpoint(start.remaining, end.remaining);
        const double density =
            start.progress * start.remaining + 4 * mid_progress * mid_remaining + end.progress * end.remaining;
        return split_overlap_weight(weight,
            weight_ratio({weight, displacement, density}, {d_width, start.remaining, start.remaining, start_factor}),
            true);
    }

    [[nodiscard]] OverlapPacketSplit product(double mass, double weight) const
    {
        return split_interior(true, EqmomMassAbscissa(d_lower_mass), EqmomMassAbscissa(mass), weight);
    }

    /** Conditional mass of a crossing, averaged over the traversed part of the band. */
    [[nodiscard]] double crossing_mass_kg(const EqmomMassAbscissa& before, const EqmomMassAbscissa& after) const
    {
        using eqmom_coordinate_detail::Sum;
        const auto& smaller = after.kg() < before.kg() ? after : before;
        const auto& larger = before.kg() < after.kg() ? after : before;
        const double lo = std::clamp(smaller.kg(), d_lower_mass, d_upper_mass);
        const double hi = std::clamp(larger.kg(), d_lower_mass, d_upper_mass);
        if (!(lo < hi))
            return hi;

        const double a = lo == d_lower_mass ? d_lower_root : smaller.root();
        const double b = hi == d_upper_mass ? d_upper_root : larger.root();
        const auto start = position(lo, a, true);
        const auto end = position(hi, b, true);
        // Three-point Gauss-Legendre is exact through degree five. The
        // interval width and common weight factor cancel from the quotient.
        constexpr std::array points{.11270166537925831, .5, .88729833462074169};
        constexpr std::array weights{5., 8., 5.};
        std::array<double, points.size()> density{};
        for (std::size_t q = 0; q < points.size(); ++q)
            density[q] = std::lerp(start.progress, end.progress, points[q]) *
                         std::lerp(start.remaining, end.remaining, points[q]);
        const double scale = *std::ranges::max_element(density);
        if (!(scale > 0))
            return hi;

        // Factor the ratio (u^3-a^3)/(b^3-a^3) in scaled root units. The
        // root span cancels, so the mass increment still resolves when
        // the two cube roots round to the same binary64 value.
        const double relative_lower_root = a / b;
        const double root_square = relative_lower_root * relative_lower_root;
        const double full_increment = root_square + relative_lower_root + 1.;
        Sum numerator, denominator;
        for (std::size_t q = 0; q < points.size(); ++q)
        {
            const double weight = (density[q] / scale) * weights[q];
            const double u = std::lerp(relative_lower_root, 1., points[q]);
            const double fraction = points[q] * (root_square + relative_lower_root * u + u * u) / full_increment;
            numerator += weight * fraction;
            denominator += weight;
        }
        return std::clamp(std::fma(hi - lo, numerator.value() / denominator.value(), lo), lo, hi);
    }

private:
    struct Position
    {
        double progress, remaining;
    };

    [[nodiscard]] Position position(double mass, double root, bool forward) const
    {
        using eqmom_coordinate_detail::difference_of_cubes_ratio;
        const bool nearer_lower = root - d_lower_root <= d_upper_root - root;
        const double distance = nearer_lower ? difference_of_cubes_ratio(mass - d_lower_mass, root, d_lower_root)
                                             : difference_of_cubes_ratio(d_upper_mass - mass, d_upper_root, root);
        const double near = distance / d_width;
        return nearer_lower == forward ? Position{near, 1 - near} : Position{1 - near, near};
    }

    static double weight_ratio(std::initializer_list<double> factors, std::initializer_list<double> divisors = {})
    {
        int exponent;
        const auto mantissa = eqmom_coordinate_detail::binary64::normalized_ratio(factors, divisors, exponent);
        return std::scalbn(mantissa.value(), exponent);
    }

    double d_lower_mass, d_upper_mass, d_lower_root, d_upper_root, d_width;
};

enum class OverlapOutlet
{
    None,
    Lower,
    Upper
};

struct OverlapRoute
{
    std::size_t first_segment = 0;
    std::array<OverlapPacketWeight, 2> weights{};
    OverlapOutlet outlet = OverlapOutlet::None;

    template<class Emit> void for_each_segment(Emit&& emit) const
    {
        for (std::size_t i = 0; i < weights.size(); ++i)
            if (weights[i].stock > weights[i].debit)
                emit(first_segment + i, weights[i]);
    }

    template<class Emit> void for_each(Emit&& emit) const
    {
        for (std::size_t i = 0; i < weights.size(); ++i)
            weights[i].for_each([&](double weight) { emit(first_segment + i, weight); });
    }
};

/** Displacement and product rules on an ordered chain of EQMOM joins. */
class EqmomOverlap
{
public:
    explicit EqmomOverlap(const EqmomPopulationSchema& schema) : d_schema(schema), d_segments(schema.segments().size())
    {
        const auto segments = schema.segments();
        for (std::size_t left = 0; left < segments.size(); ++left)
        {
            const EqmomSegmentCoordinate mapping{schema, left};
            d_segments[left].constants = mapping.mass_constants();
            if (schema.join_has_overlap(left))
                d_segments[left].band.emplace(segments[left + 1].lower_mass_kg, segments[left].upper_mass_kg,
                    schema.segment_coordinate_origin(left + 1), mapping.upper_root());
        }
    }

    [[nodiscard]] EqmomSegmentCoordinate coordinate(std::size_t r) const
    {
        return {d_schema, r, &d_segments.at(r).constants};
    }

    [[nodiscard]] double crossing_mass_kg(std::size_t join, double before, double after) const
    {
        return crossing_mass_kg(join, EqmomMassAbscissa(before), EqmomMassAbscissa(after));
    }

    [[nodiscard]] double crossing_mass_kg(
        std::size_t join, const EqmomMassAbscissa& before, const EqmomMassAbscissa& after) const
    {
        // The last segment has no following join.
        if (join >= d_segments.size() - 1)
            throw std::out_of_range("Invalid EQMOM join index.");
        const auto& band = d_segments[join].band;
        return band ? band->crossing_mass_kg(before, after) : d_schema.segments()[join + 1].lower_mass_kg;
    }

    // One decision per original donor and direction, shared by all quadrature rules and replay.
    std::vector<EqmomDissolvedFilmReceipt::Retention> retention;

    [[nodiscard]] OverlapRoute route(std::size_t donor, double before, double after, double weight) const
    {
        return route(donor, EqmomMassAbscissa(before), EqmomMassAbscissa(after), weight);
    }

    [[nodiscard]] OverlapRoute route(
        std::size_t donor, const EqmomMassAbscissa& start, const EqmomMassAbscissa& finish, double weight) const
    {
        const double before = start.kg(), after = finish.kg();
        if (!d_schema.segment_supports_mass(donor, before) || !std::isfinite(after) ||
            !(weight > 0 && std::isfinite(weight)))
            throw std::invalid_argument("Invalid EQMOM overlap donor, post-step mass or packet weight.");

        const auto segments = d_schema.segments();
        if (!retention.empty() && segments[donor].lower_mass_kg < after && after < segments[donor].upper_mass_kg)
        {
            const auto& decision = retention.at(donor);
            if (after > before ? decision.forward : decision.backward)
                return {donor, {OverlapPacketWeight{weight}, {}}};
        }
        std::size_t current = donor;
        if (after > before)
        {
            if (after >= segments.back().upper_mass_kg)
                return {.outlet = OverlapOutlet::Upper};
            while (after >= segments[current].upper_mass_kg)
                ++current;
            const auto& band = d_segments[current].band;
            if (band && after > segments[current + 1].lower_mass_kg)
            {
                const auto split = band->split_interior(true, start, finish, weight);
                return {current, {split.staying, split.transferred}};
            }
        }
        else if (after < before)
        {
            if (after <= segments.front().lower_mass_kg)
                return {.outlet = OverlapOutlet::Lower};
            while (current > 0)
            {
                const auto& band = d_segments[current - 1].band;
                const double lower = segments[current].lower_mass_kg;
                if (after < lower || (band && after == lower))
                    --current;
                else if (band && after < segments[current - 1].upper_mass_kg)
                {
                    const auto split = band->split_interior(false, start, finish, weight);
                    return {current - 1, {split.transferred, split.staying}};
                }
                else
                    break;
            }
        }
        return {current, {OverlapPacketWeight{weight}, {}}};
    }

    [[nodiscard]] OverlapRoute product(double mass, double weight) const
    {
        if (!(std::isfinite(mass) && mass >= 0 && weight > 0 && std::isfinite(weight)))
            throw std::invalid_argument("Invalid EQMOM product mass or packet weight.");
        const auto recipient = d_schema.owning_segment(mass);
        if (!recipient)
            return {.outlet = mass <= d_schema.segments().front().lower_mass_kg ? OverlapOutlet::Lower
                                                                                : OverlapOutlet::Upper};
        const auto left = *recipient;
        const auto& band = d_segments[left].band;
        if (band && mass > d_schema.segments()[left + 1].lower_mass_kg)
        {
            const auto split = band->product(mass, weight);
            return {left, {split.staying, split.transferred}};
        }
        return {left, {OverlapPacketWeight{weight}, {}}};
    }

    /** Two-segment view of the chain rule. */
    [[nodiscard]] OverlapPacketSplit split(std::size_t donor, double before, double after, double weight) const
    {
        if (d_segments.size() != 2 || !d_segments.front().band)
            throw std::invalid_argument("The EQMOM two-segment split requires one smooth join.");
        const auto routed = route(donor, before, after, weight);
        if (routed.outlet == OverlapOutlet::Lower)
            return {{}, {}, weight};
        if (routed.outlet == OverlapOutlet::Upper)
            throw std::invalid_argument("The EQMOM two-segment split requires an unbounded destination.");
        auto weights = routed.weights;
        if (routed.first_segment == 1)
            weights = {OverlapPacketWeight{}, weights.front()};
        return {weights[donor], weights[1 - donor]};
    }

private:
    struct Segment
    {
        EqmomSegmentCoordinate::MassConstants constants;
        std::optional<OverlapBand> band;
    };

    const EqmomPopulationSchema& d_schema;
    std::vector<Segment> d_segments;
};
} // namespace SimpleFluid::Reacting::eqmom_source_detail
