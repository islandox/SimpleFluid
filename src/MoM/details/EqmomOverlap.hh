#pragma once

#include "MoM/EqmomPopulationEvents.hh"
#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"

#include <array>
#include <numeric>
#include <optional>
#include <vector>

namespace SimpleFluid::Reacting::eqmom_event_detail
{
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL bool retain_film_packet(
    const eqmom_coordinate_detail::EqmomSegmentCoordinate& coordinate, std::size_t width, double y, double count);
}

namespace SimpleFluid::Reacting::eqmom_source_detail
{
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
    OverlapBand(double lower_mass, double upper_mass, double lower_root)
        : d_lower_mass(lower_mass), d_upper_mass(upper_mass), d_lower_root(lower_root),
          d_upper_root(eqmom_coordinate_detail::bracketed_cubic_root(upper_mass)),
          d_width(eqmom_coordinate_detail::difference_of_cubes_ratio(upper_mass - lower_mass, d_upper_root, lower_root))
    {
    }

    [[nodiscard]] OverlapPacketSplit split_interior(bool forward, double before, double after, double weight) const
    {
        using eqmom_coordinate_detail::bracketed_cubic_root;
        using eqmom_coordinate_detail::difference_of_cubes_ratio;
        // Reflect shrinkage so both directions advance toward progress = 1.
        const double end_root = bracketed_cubic_root(after);
        const auto end = position(after, end_root, forward);
        const double end_factor = 1 + 2 * end.progress;
        if (forward ? before <= d_lower_mass : before >= d_upper_mass)
        {
            const double transfer_factor = 1 + 2 * end.remaining;
            if (end.progress <= end.remaining)
                return split_overlap_weight(
                    weight, weight_ratio({weight, end.progress, end.progress, transfer_factor}), true);
            return split_overlap_weight(
                weight, weight_ratio({weight, end.remaining, end.remaining, end_factor}), false);
        }

        const double start_root = bracketed_cubic_root(before);
        const auto start = position(before, start_root, forward);
        const double start_factor = 1 + 2 * start.progress;
        const double ratio = end.remaining / start.remaining;
        if (ratio * ratio * end_factor / start_factor < 0.5)
            return split_overlap_weight(
                weight, weight_ratio({weight, ratio, ratio, end_factor}, {start_factor}), false);

        // Compute displacement from the two kg values. Rounded local abscissas can coincide.
        const double displacement = difference_of_cubes_ratio(std::abs(after - before), start_root, end_root);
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
        return split_interior(true, d_lower_mass, mass, weight);
    }

    /** Conditional mass of a crossing, averaged over the traversed part of the band. */
    [[nodiscard]] double crossing_mass_kg(double before, double after) const
    {
        using eqmom_coordinate_detail::bracketed_cubic_root;
        using eqmom_coordinate_detail::Sum;
        const double lo = std::clamp(std::min(before, after), d_lower_mass, d_upper_mass);
        const double hi = std::clamp(std::max(before, after), d_lower_mass, d_upper_mass);
        if (!(lo < hi))
            return hi;

        const double a = lo == d_lower_mass ? d_lower_root : bracketed_cubic_root(lo);
        const double b = hi == d_upper_mass ? d_upper_root : bracketed_cubic_root(hi);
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
    explicit EqmomOverlap(const EqmomPopulationSchema& schema) : d_schema(schema), d_bands(schema.segments().size() - 1)
    {
        const auto segments = schema.segments();
        for (std::size_t left = 0; left < d_bands.size(); ++left)
            if (schema.join_has_overlap(left))
                d_bands[left].emplace(segments[left + 1].lower_mass_kg, segments[left].upper_mass_kg,
                    schema.segment_coordinate_origin(left + 1));
    }

    [[nodiscard]] double crossing_mass_kg(std::size_t join, double before, double after) const
    {
        const auto& band = d_bands.at(join);
        return band ? band->crossing_mass_kg(before, after) : d_schema.segments()[join + 1].lower_mass_kg;
    }

    // One decision per original donor and direction, shared by all quadrature rules and replay.
    std::vector<EqmomDissolvedFilmReceipt::Retention> retention;

    [[nodiscard]] OverlapRoute route(std::size_t donor, double before, double after, double weight) const
    {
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
            if (current < d_bands.size() && d_bands[current] && after > segments[current + 1].lower_mass_kg)
            {
                const auto split = d_bands[current]->split_interior(true, before, after, weight);
                return {current, {split.staying, split.transferred}};
            }
        }
        else if (after < before)
        {
            if (after <= segments.front().lower_mass_kg)
                return {.outlet = OverlapOutlet::Lower};
            while (current > 0)
            {
                const auto& band = d_bands[current - 1];
                const double lower = segments[current].lower_mass_kg;
                if (after < lower || (band && after == lower))
                    --current;
                else if (band && after < segments[current - 1].upper_mass_kg)
                {
                    const auto split = band->split_interior(false, before, after, weight);
                    return {current - 1, {split.transferred, split.staying}};
                }
                else
                    break;
            }
        }
        return {current, {OverlapPacketWeight{weight}, {}}};
    }

    /** Resolve labels at native weight, including the positive parts of an exact remainder.
     * Only comparison signatures supply a nonzero binary shift.
     */
    template<class Emit>
    void for_each_film_destination(const OverlapRoute& native, std::size_t donor, double before, double after,
        double weight, Emit&& emit, int shift = 0) const
    {
        using eqmom_coordinate_detail::EqmomSegmentCoordinate;
        const auto& source = d_schema.segments()[donor];
        if (source.lower_mass_kg < after && after < source.upper_mass_kg)
        {
            const auto other = native.first_segment == donor ? 1u : 0u;
            const auto& transfer = native.weights[other];
            if (transfer.stock == 0)
            {
                emit(donor, std::scalbn(weight, shift));
                return;
            }
            const auto target = native.first_segment + other;
            const EqmomSegmentCoordinate receiver{d_schema, target};
            const double y = receiver.physical_mass_kg_to_local(after);
            const auto retain = [&](double count)
            { return eqmom_event_detail::retain_film_packet(receiver, d_schema.moment_width(target), y, count); };
            if (transfer.debit != 0)
            {
                // Test each positive part at its original count, including tiny corrections.
                native.for_each([&](std::size_t r, double count)
                    { emit(r != donor && retain(count) ? donor : r, std::scalbn(count, shift)); });
                return;
            }
            if (retain(transfer.stock))
            {
                emit(donor, std::scalbn(weight, shift));
                return;
            }
        }
        // Lift before splitting to resolve small but representable gross transfers.
        if (shift)
            route(donor, before, after, std::scalbn(weight, shift)).for_each(emit);
        else
            native.for_each(emit);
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
        if (left < d_bands.size() && d_bands[left] && mass > d_schema.segments()[left + 1].lower_mass_kg)
        {
            const auto split = d_bands[left]->product(mass, weight);
            return {left, {split.staying, split.transferred}};
        }
        return {left, {OverlapPacketWeight{weight}, {}}};
    }

    /** Two-segment view of the chain rule. */
    [[nodiscard]] OverlapPacketSplit split(std::size_t donor, double before, double after, double weight) const
    {
        if (d_bands.size() != 1 || !d_bands.front())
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
    const EqmomPopulationSchema& d_schema;
    std::vector<std::optional<OverlapBand>> d_bands;
};
} // namespace SimpleFluid::Reacting::eqmom_source_detail
