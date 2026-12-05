#pragma once

#include "equations/details/EqmomSegmentCoordinate.hh"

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

/** The two-segment displacement rule, using physical kg for source and destination masses. */
class EqmomOverlap
{
public:
    explicit EqmomOverlap(const EqmomPopulationSchema& schema) : d_schema(schema)
    {
        if (!schema.has_overlap())
            throw std::invalid_argument("EQMOM packet overlap requires distinct overlap cuts.");
        d_lower_mass = schema.segments().back().lower_mass_kg;
        d_upper_mass = schema.segments().front().upper_mass_kg;
        d_lower_root = schema.segment_coordinate_origin(1);
        d_upper_root = eqmom_coordinate_detail::bracketed_cubic_root(d_upper_mass);
        d_width =
            eqmom_coordinate_detail::difference_of_cubes_ratio(d_upper_mass - d_lower_mass, d_upper_root, d_lower_root);
    }

    [[nodiscard]] OverlapPacketSplit split(std::size_t donor, double before, double after, double weight) const
    {
        using eqmom_coordinate_detail::bracketed_cubic_root;
        using eqmom_coordinate_detail::difference_of_cubes_ratio;
        if (!d_schema.segment_supports_mass(donor, before) || !std::isfinite(after) ||
            !(weight > 0 && std::isfinite(weight)))
            throw std::invalid_argument("Invalid EQMOM overlap donor, post-step mass or packet weight.");
        if (after < before && after <= d_schema.segments().front().lower_mass_kg)
            return {{}, {}, weight};

        const bool beta = donor == 0;
        const bool toward_other = beta ? after > before : after < before;
        if (!toward_other || (beta ? after <= d_lower_mass : after >= d_upper_mass))
            return {{weight}, {}};
        if (beta ? after >= d_upper_mass : after <= d_lower_mass)
            return {{}, {weight}};

        // Reflect Gamma shrinkage so both directions advance toward progress = 1.
        const double end_root = bracketed_cubic_root(after);
        const auto end = position(after, end_root, beta);
        const double end_factor = 1 + 2 * end.progress;
        if (beta ? before <= d_lower_mass : before >= d_upper_mass)
        {
            const double transfer_factor = 1 + 2 * end.remaining;
            if (end.progress <= end.remaining)
                return split_overlap_weight(
                    weight, weight_ratio({weight, end.progress, end.progress, transfer_factor}), true);
            return split_overlap_weight(
                weight, weight_ratio({weight, end.remaining, end.remaining, end_factor}), false);
        }

        const double start_root = bracketed_cubic_root(before);
        const auto start = position(before, start_root, beta);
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

private:
    struct Position
    {
        double progress, remaining;
    };

    [[nodiscard]] Position position(double mass, double root, bool beta) const
    {
        using eqmom_coordinate_detail::difference_of_cubes_ratio;
        const bool nearer_lower = root - d_lower_root <= d_upper_root - root;
        const double distance = nearer_lower ? difference_of_cubes_ratio(mass - d_lower_mass, root, d_lower_root)
                                             : difference_of_cubes_ratio(d_upper_mass - mass, d_upper_root, root);
        const double near = distance / d_width;
        return nearer_lower == beta ? Position{near, 1 - near} : Position{1 - near, near};
    }

    static double weight_ratio(std::initializer_list<double> factors, std::initializer_list<double> divisors = {})
    {
        int exponent;
        const auto mantissa = eqmom_coordinate_detail::binary64::normalized_ratio(factors, divisors, exponent);
        return std::scalbn(mantissa.value(), exponent);
    }

    const EqmomPopulationSchema& d_schema;
    double d_lower_mass, d_upper_mass, d_lower_root, d_upper_root, d_width;
};
} // namespace SimpleFluid::Reacting::eqmom_source_detail
