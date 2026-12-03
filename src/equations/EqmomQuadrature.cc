#include "equations/EqmomQuadrature.hh"

#include "equations/EqmomPopulationSchema.hh"
#include "equations/details/EqmomCenteredInversion.hh"
#include "equations/details/EqmomSegmentCoordinate.hh"
#include "utils/CompensatedSum.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace SimpleFluid::Reacting
{
namespace
{
constexpr double epsilon = std::numeric_limits<double>::epsilon();
constexpr double moment_tolerance = 4096 * epsilon;

struct JacobiMatrix
{
    std::vector<double> diagonal;
    std::vector<double> off_diagonal;
    double scale;
};

JacobiMatrix jacobi_matrix(const EqmomSegmentSpec& spec, const EqmomPrimaryComponent& component)
{
    const auto order = spec.quadrature_order;
    JacobiMatrix matrix{std::vector<double>(order), std::vector<double>(order), 1.0};
    const double mean = component.local_mean;
    const double width = component.width;
    if (spec.kernel == EqmomKernelKind::Beta)
    {
        // Use the shifted Jacobi recurrence in y, with alpha = mean / width and
        // beta = (1 - mean) / width. Each ratio uses the same scale on both
        // sides, so neither shape parameter nor the beta normalizer is needed.
        // At n = 0, cancel alpha + beta - 1 analytically. At n = 1,
        // cancel alpha + beta in C_1; both cancellations also cover precision 1.
        const double precision = width > 1 ? 1 / width : 1;
        const double index_scale = std::min(width, 1.0);
        const double alpha = mean * precision;
        const double beta = (1 - mean) * precision;
        double previous_a = mean;
        matrix.diagonal[0] = mean;
        for (std::size_t n = 1; n < order; ++n)
        {
            const double index = static_cast<double>(n);
            const double denominator = std::fma(2 * index, index_scale, precision);
            const double middle = std::fma(2 * index - 1, index_scale, precision);
            const double a = (std::fma(index, index_scale, alpha) / denominator) *
                             (std::fma(index - 1, index_scale, precision) / middle);
            const double c_first = (index * index_scale) / middle;
            const double c_second =
                n == 1 ? 1 - mean
                       : std::fma(index - 1, index_scale, beta) / std::fma(2 * index - 2, index_scale, precision);
            matrix.diagonal[n] = std::fma(c_first, c_second, a);
            matrix.off_diagonal[n - 1] = std::sqrt(previous_a) * std::sqrt(c_first) * std::sqrt(c_second);
            previous_a = a;
        }
    }
    else
    {
        // The shifted Gamma recurrence in y has diagonal mean + 2*n*width
        // and squared off-diagonal n*width*(mean + (n-1)*width). Keep both
        // terms scaled for QL, without forming alpha, Gamma(alpha), or a
        // potentially overflowing or underflowing squared off-diagonal.
        matrix.scale = std::max(mean, width);
        const double scaled_mean = mean / matrix.scale;
        const double scaled_width = width / matrix.scale;
        matrix.diagonal[0] = scaled_mean;
        for (std::size_t n = 1; n < order; ++n)
        {
            const double index = static_cast<double>(n);
            matrix.diagonal[n] = std::fma(2 * index, scaled_width, scaled_mean);
            matrix.off_diagonal[n - 1] =
                std::sqrt(index * scaled_width) * std::sqrt(std::fma(index - 1, scaled_width, scaled_mean));
        }
    }
    return matrix;
}

/** Implicit QL on the symmetric tridiagonal, applying each rotation to e_0. */
std::vector<double> first_eigenvector_components(JacobiMatrix& matrix)
{
    auto& d = matrix.diagonal;
    auto& e = matrix.off_diagonal;
    const auto size = d.size();
    std::vector<double> first(size, 0.0);
    first[0] = 1.0;
    for (std::size_t lo = 0; lo < size; ++lo)
    {
        std::size_t iterations = 0;
        for (;;)
        {
            auto hi = lo;
            // A geometric-mean split test preserves couplings between very
            // differently scaled diagonal entries, as when Gamma shape is tiny.
            while (hi + 1 < size &&
                   std::abs(e[hi]) > epsilon * std::sqrt(std::abs(d[hi])) * std::sqrt(std::abs(d[hi + 1])))
                ++hi;
            if (hi == lo)
                break;
            if (++iterations > 64)
                throw std::invalid_argument("EQMOM secondary quadrature did not converge.");

            const double half_difference = 0.5 * (d[lo + 1] - d[lo]);
            const double norm = std::hypot(half_difference, e[lo]);
            double shift = d[hi] - d[lo] + e[lo] * (e[lo] / (half_difference + std::copysign(norm, half_difference)));
            double sine = 1.0;
            double cosine = 1.0;
            double correction = 0.0;
            for (std::size_t i = hi; i-- > lo;)
            {
                const double f = sine * e[i];
                const double b = cosine * e[i];
                const double rotation = std::hypot(f, shift);
                e[i + 1] = rotation;
                if (rotation == 0)
                {
                    sine = 0;
                    cosine = 1;
                }
                else
                {
                    sine = f / rotation;
                    cosine = shift / rotation;
                }
                shift = d[i + 1] - correction;
                const double step = std::fma(2 * cosine, b, (d[i] - shift) * sine);
                correction = sine * step;
                d[i + 1] = shift + correction;
                shift = std::fma(cosine, step, -b);
                const double previous = first[i + 1];
                first[i + 1] = std::fma(sine, first[i], cosine * previous);
                first[i] = std::fma(cosine, first[i], -sine * previous);
            }
            d[lo] -= correction;
            e[lo] = shift;
            e[hi] = 0;
        }
    }
    return first;
}

void verify_segment(EqmomQuadratureRule& rule, std::size_t segment, std::span<const double> moments)
{
    // Sum weighted local powers by order. Mantissa and exponent are advanced
    // separately so a temporarily subnormal or overflowing power cannot lose
    // a contribution whose final weighted value is representable.
    std::array<detail::CompensatedSum<double>, 5> sums;
    for (const auto& point : rule.segment(segment))
    {
        int weight_exponent = 0;
        int coordinate_exponent = 0;
        double mantissa = std::frexp(point.weight, &weight_exponent);
        const double coordinate = std::frexp(point.local_coordinate, &coordinate_exponent);
        for (auto& sum : std::span{sums}.first(moments.size()))
        {
            sum += std::scalbn(mantissa, weight_exponent);
            int product_exponent = 0;
            mantissa = std::frexp(mantissa * coordinate, &product_exponent);
            weight_exponent += coordinate_exponent + product_exponent;
        }
    }
    for (std::size_t k = 0; k < moments.size(); ++k)
    {
        const auto actual = sums[k].value();
        const auto expected = moments[k];
        if (!std::isfinite(actual) || !std::isfinite(expected) || expected < 0)
            throw std::invalid_argument("EQMOM quadrature requires finite nonnegative moments.");
        const double relative_error = expected > 0 ? std::abs(actual - expected) / expected
                                                   : (actual > 0 ? std::numeric_limits<double>::infinity() : 0);
        if (!(relative_error <= moment_tolerance))
            throw std::invalid_argument("EQMOM secondary quadrature cannot reconstruct segment " +
                                        std::to_string(segment) + " moment " + std::to_string(k) + ".");
        rule.relative_moment_errors[segment][k] = relative_error;
        if (relative_error > rule.max_relative_moment_error)
        {
            rule.max_relative_moment_error = relative_error;
            rule.max_moment_error_segment = segment;
            rule.max_moment_error_order = k;
        }
    }
}

} // namespace

EqmomQuadratureRule build_eqmom_quadrature(
    const EqmomPopulationSchema& schema, const EqmomExpandedMoments& moments, const EqmomFamilyInversion& inversion)
{
    const auto segments = schema.segments();
    if (moments.moments.size() != schema.total_moment_width())
        throw std::invalid_argument("EQMOM secondary quadrature has an incompatible moment layout.");
    if (!inversion.valid() || inversion.segments.size() != segments.size())
        throw std::invalid_argument("EQMOM secondary quadrature requires a valid family inversion.");

    EqmomQuadratureRule rule;
    rule.points.reserve(schema.max_quadrature_points());
    rule.segment_offsets.reserve(segments.size() + 1);
    rule.relative_moment_errors.resize(segments.size());
    rule.relative_mass_errors.resize(segments.size());
    rule.segment_offsets.push_back(0);
    for (std::size_t segment = 0; segment < segments.size(); ++segment)
    {
        const auto& spec = segments[segment];
        const auto& inverted = inversion.segments[segment];
        const bool bounded = spec.kernel == EqmomKernelKind::Beta;
        const eqmom_coordinate_detail::EqmomSegmentCoordinate mapping{schema, segment};
        const bool three = inverted.status == EqmomInversionStatus::ThreeKernels;
        if (inverted.active_components > inverted.components.size() ||
            (three ? inverted.active_components != 3 ||
                         !eqmom_inversion_detail::supports_center_pinned_beta(spec, schema.closure_versions().inversion)
                   : inverted.active_components > spec.primary_nodes))
            throw std::invalid_argument("EQMOM secondary quadrature has an invalid active component count.");
        const bool owns_lower = schema.segment_owns_lower(segment);
        std::array<std::size_t, std::tuple_size_v<decltype(inverted.components)> + 1> component_offsets{};
        for (std::size_t primary = 0; primary < inverted.active_components; ++primary)
        {
            const auto& component = inverted.components[primary];
            const bool is_dirac = component.width == 0;
            const auto begin = rule.points.size();
            component_offsets[primary] = begin;
            const auto append_point = [&](double coordinate, double weight)
            {
                const auto mass = mapping.local_to_physical_mass_kg(coordinate);
                const bool valid_local = std::isfinite(coordinate) &&
                                         (coordinate > 0 || (is_dirac && owns_lower && coordinate == 0)) &&
                                         (!bounded || coordinate < 1);
                const bool valid_mass = std::isfinite(mass) && mass > 0 &&
                                        (mass > spec.lower_mass_kg || (is_dirac && owns_lower && coordinate == 0)) &&
                                        mass < spec.upper_mass_kg;
                if (!valid_local || !valid_mass)
                    throw std::invalid_argument(
                        "EQMOM secondary quadrature point is outside its representable support.");
                if (!std::isfinite(weight) || weight <= 0)
                    throw std::invalid_argument("EQMOM secondary quadrature weight must be finite and positive.");
                rule.points.push_back({segment, primary, mass, coordinate, weight, is_dirac});
            };

            if (is_dirac)
                append_point(component.local_mean, component.weight);
            else
            {
                if (!std::isfinite(component.width) || component.width <= 0 || !std::isfinite(component.local_mean) ||
                    component.local_mean <= 0 || (bounded && component.local_mean >= 1) || spec.quadrature_order == 0)
                    throw std::invalid_argument("EQMOM secondary quadrature has invalid kernel parameters.");
                auto matrix = jacobi_matrix(spec, component);
                const auto first = first_eigenvector_components(matrix);
                for (std::size_t i = 0; i < first.size(); ++i)
                {
                    const double amplitude = std::abs(first[i]);
                    append_point(matrix.diagonal[i] * matrix.scale, (component.weight * amplitude) * amplitude);
                }
                auto component_points = std::span(rule.points).subspan(begin);
                std::ranges::sort(component_points, {}, &EqmomSecondaryPoint::local_coordinate);
                for (std::size_t i = 1; i < component_points.size(); ++i)
                    if (component_points[i - 1].physical_mass_kg >= component_points[i].physical_mass_kg)
                        throw std::invalid_argument("EQMOM secondary quadrature physical nodes have collapsed.");
            }
        }
        component_offsets[inverted.active_components] = rule.points.size();
        // Coincident local nodes can share a mass. Different local nodes
        // must remain distinct across every pair of primary components.
        for (std::size_t i = 0; i < inverted.active_components; ++i)
            for (std::size_t j = i + 1; j < inverted.active_components; ++j)
            {
                auto left = component_offsets[i], right = component_offsets[j];
                while (left < component_offsets[i + 1] && right < component_offsets[j + 1])
                {
                    const auto& a = rule.points[left];
                    const auto& b = rule.points[right];
                    if (a.physical_mass_kg == b.physical_mass_kg && a.local_coordinate != b.local_coordinate)
                        throw std::invalid_argument("EQMOM secondary quadrature physical nodes have collapsed.");
                    if (a.physical_mass_kg <= b.physical_mass_kg)
                        ++left;
                    else
                        ++right;
                }
            }
        rule.segment_offsets.push_back(rule.points.size());
        const auto block = moments.segment(schema, segment);
        verify_segment(rule, segment, block);
        const int units = mapping.contraction_exponent(block);
        detail::binary64::Sum expected, measured;
        for (std::size_t k = 0; k <= mapping.mass_order(); ++k)
            mapping.mass_term(k, block[k]).append_to(expected, units);
        for (const auto& node : rule.segment(segment))
            eqmom_coordinate_detail::ScaledMass::product({node.weight, node.physical_mass_kg})
                .append_to(measured, units);
        const double kg = expected.value(), sample_kg = measured.value();
        const double error =
            kg > 0 ? std::abs(sample_kg - kg) / kg : (sample_kg == 0 ? 0. : std::numeric_limits<double>::infinity());
        if (!std::isfinite(kg) || !std::isfinite(sample_kg) || !(error <= moment_tolerance))
            throw std::invalid_argument("EQMOM secondary quadrature cannot reconstruct physical kg mass of segment " +
                                        std::to_string(segment) + ".");
        rule.relative_mass_errors[segment] = error;
    }
    return rule;
}


} // namespace SimpleFluid::Reacting
