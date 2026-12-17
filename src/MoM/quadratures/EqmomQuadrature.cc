#include "MoM/quadratures/EqmomQuadrature.hh"

#include "MoM/EqmomPopulationSchema.hh"
#include "MoM/quadratures/details/EqmomCenteredInversion.hh"
#include "MoM/quadratures/details/EqmomGaussianRule.hh"
#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"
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

using eqmom_quadrature_detail::first_eigenvector_components;
using eqmom_quadrature_detail::JacobiMatrix;

JacobiMatrix jacobi_matrix(const EqmomSegmentSpec& spec, const EqmomPrimaryComponent& component)
{
    const auto order = spec.quadrature_order;
    const double mean = component.local_mean;
    const double width = component.width;
    if (spec.kernel == EqmomKernelKind::Beta)
        return eqmom_quadrature_detail::shifted_beta_jacobi(order, mean, width);

    JacobiMatrix matrix{std::vector<double>(order), std::vector<double>(order), 1.0};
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
    return matrix;
}

void verify_blended_group(std::span<const EqmomPrimaryComponent> components)
{
    const double width = components.front().width;
    for (std::size_t i = 1; i < components.size(); ++i)
        if (!(components[i - 1].local_mean < components[i].local_mean) || components[i].width != width)
            throw std::invalid_argument("EQMOM blended components must be ordered within each common-width group.");
}

bool matches_cubic_beta1_rank(const EqmomSegmentInversion& inverted)
{
    using enum EqmomInversionStatus;
    if (inverted.status == Empty)
        return inverted.active_components == 0;
    if (inverted.active_components != 1)
        return false;
    const auto& component = inverted.components.front();
    switch (inverted.status)
    {
        case OneKernel:
            return component.width > 0;
        case Dirac:
            return component.width == 0 && component.local_mean > 0;
        case EndpointDirac:
            return component.width == 0 && component.local_mean == 0;
        default:
            return false;
    }
}

void verify_segment(EqmomQuadratureRule& rule, std::size_t segment, std::span<const double> moments,
    const eqmom_coordinate_detail::EqmomSegmentCoordinate& mapping)
{
    std::array<detail::CompensatedSum<double>, 5> sums;
    for (const auto& point : rule.segment(segment))
    {
        if (mapping.cubic_beta1())
        {
            const auto packet = mapping.native_packet(point.local_coordinate, point.weight);
            for (std::size_t k = 0; k < moments.size(); ++k)
                sums[k] += packet[k];
            continue;
        }
        // Advance mantissa and exponent separately so a raw power outside
        // binary64 range cannot lose a representable weighted contribution.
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
        if (mapping.cubic_beta1() && !matches_cubic_beta1_rank(inverted))
            throw std::invalid_argument("EQMOM secondary quadrature has an inconsistent cubic Beta1 inversion.");
        const bool blended = inverted.status == EqmomInversionStatus::BlendedKernels;
        const bool extended = blended || inverted.status == EqmomInversionStatus::ThreeKernels;
        const std::size_t extended_count = blended ? inverted.components.size() : 3;
        const bool valid_count = extended ? inverted.active_components == extended_count &&
                                                eqmom_inversion_detail::supports_center_pinned_beta(
                                                    spec, schema.closure_versions().inversion)
                                          : inverted.active_components <= spec.primary_nodes;
        if (!valid_count)
            throw std::invalid_argument("EQMOM secondary quadrature has an invalid active component count.");
        if (blended)
        {
            const std::span components{inverted.components};
            verify_blended_group(components.first(2));
            verify_blended_group(components.last(3));
        }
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
                const bool valid_mass = schema.segment_supports_mass(segment, mass) &&
                                        (mass > spec.lower_mass_kg || (is_dirac && coordinate == 0));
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
                if (!std::isfinite(component.weight) || component.weight <= 0 || !std::isfinite(component.width) ||
                    component.width <= 0 || !std::isfinite(component.local_mean) || component.local_mean <= 0 ||
                    (bounded && component.local_mean >= 1) || spec.quadrature_order == 0)
                    throw std::invalid_argument("EQMOM secondary quadrature has invalid kernel parameters.");
                auto matrix = jacobi_matrix(spec, component);
                const auto first = first_eigenvector_components(matrix);
                int weight_exponent = 0;
                const double weight_mantissa = std::frexp(component.weight, &weight_exponent);
                for (std::size_t i = 0; i < first.size(); ++i)
                {
                    if (!std::isfinite(first[i]))
                        throw std::invalid_argument("EQMOM secondary quadrature has a nonfinite amplitude.");
                    // Keep both products in the normal range before rounding a subnormal weight.
                    int amplitude_exponent = 0;
                    const double amplitude_mantissa = std::frexp(std::abs(first[i]), &amplitude_exponent);
                    const double weight = std::scalbn(weight_mantissa * amplitude_mantissa * amplitude_mantissa,
                        weight_exponent + 2 * amplitude_exponent);
                    append_point(matrix.diagonal[i] * matrix.scale, weight);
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
        verify_segment(rule, segment, block, mapping);
        const int units = mapping.native_contraction_exponent(block);
        detail::binary64::Sum expected, measured;
        mapping.append_native_mass_to(expected, block, units);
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
