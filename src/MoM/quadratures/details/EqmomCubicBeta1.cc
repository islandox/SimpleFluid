#include "MoM/quadratures/details/EqmomCubicBeta1.hh"

#include "MoM/quadratures/details/EqmomScaledQuadratic.hh"
#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"

#include <cmath>
#include <optional>

namespace SimpleFluid::Reacting::eqmom_inversion_detail
{
namespace
{
using eqmom_coordinate_detail::EqmomSegmentCoordinate;
using eqmom_coordinate_detail::ScaledMass;
using namespace scaled_quadratic;
using enum EqmomInversionStatus;
constexpr double certificate_tolerance = 512 * epsilon;

EqmomSegmentInversion reject(EqmomInversionStatus status)
{
    EqmomSegmentInversion result;
    result.status = status;
    return result;
}

Sum in_units(const ScaledMass& coefficient, int exponent)
{
    Sum sum;
    coefficient.append_to(sum, exponent);
    return sum;
}

Estimate coefficient_bound(const Sum& coefficient, double radius_in_eps)
{
    const double value = coefficient.value();
    return rounded(value, radius_in_eps * epsilon * std::abs(value));
}

struct WidthEquation
{
    Estimate gap, deficit, mean, complement, scaled_mean, quadratic, cubic, curvature_ratio;
    int exponent;
};

WidthEquation characterize(std::span<const double> input, const EqmomSegmentCoordinate& coordinate)
{
    const double count = input[0], first = input[1], curvature = input[2];
    const int count_exponent = std::ilogb(count);
    // Z can scale as x^3 for a zero-origin interval. This coordinate unit
    // keeps both the mean and the curvature quotient bounded before division.
    const int e =
        std::min(0, std::max(std::ilogb(first) - count_exponent, (std::ilogb(curvature) - count_exponent) / 3));
    const auto quadratic = coordinate.mass_term(2, 1);
    const auto cubic = coordinate.mass_term(3, 1);
    const auto curvature_coefficient = coordinate.native_mass_term(2, 1);
    const int coefficient_exponent =
        quadratic.mantissa.value() == 0 ? cubic.exponent + e : std::max(quadratic.exponent, cubic.exponent + e);
    const int curvature_exponent = 2 * e + coefficient_exponent - curvature_coefficient.exponent;

    // L = 2^e and C = 2^coefficient_exponent. Use c2/C and c3*L/C
    // to evaluate J/(C*L^2), including both quotient residuals.
    const auto c2 = in_units(quadratic, coefficient_exponent);
    const auto c3 = in_units(cubic, coefficient_exponent - e);
    const auto coefficient = curvature_coefficient.mantissa;
    const auto p = quotient(first, count, e);
    const auto z = quotient(curvature, count, curvature_exponent);
    const auto p2 = multiply(p, p);
    auto atomic = c2;
    atomic.append(multiply(c3, p));
    auto gap = multiply(coefficient, z);
    for (const double part : multiply(p2, atomic).components())
        gap += -part;

    const auto mean = normalized_moment(first, count, e);
    const auto storage = normalized_moment(curvature, count, curvature_exponent);
    // The bracketed origin, difference-of-cubes width, and product have
    // the same coefficient bounds as compact mass recovery. The positive
    // sum for S adds one rounding to the larger bound.
    const auto c2_bound = coefficient_bound(c2, 12), c3_bound = coefficient_bound(c3, 16);
    const auto coefficient_estimate = coefficient_bound(coefficient, 17);
    const auto gap_bound = coefficient_estimate * storage - mean * mean * (c2_bound + c3_bound * mean);
    const auto ratio = rounded(1 / coefficient_estimate.value,
        coefficient_estimate.error / (coefficient_estimate.value * coefficient_estimate.lower()));

    return {with_compensated_value(gap_bound, gap), normalized_difference(first, curvature, count, e),
        scale_binary(mean, e), normalized_difference(count, first, count), mean, c2_bound, c3_bound,
        scale_binary(ratio, coefficient_exponent - curvature_coefficient.exponent), e};
}

std::optional<double> solve_width(const WidthEquation& stock)
{
    const auto v = stock.scaled_mean * stock.complement;
    const auto a = stock.quadratic + Estimate{3} * stock.scaled_mean * stock.cubic;
    const auto jensen = scale_binary(stock.gap, stock.exponent);
    const auto chord_units = jensen * stock.curvature_ratio;
    const bool reciprocal = stock.deficit.value < chord_units.value;

    // In the lower branch solve for t/L, with t = width/(1+width).
    // In the upper branch solve for 1/width directly. Both preserve the
    // positive small coefficient that would disappear in a subtraction.
    const auto root = reciprocal
                          ? enclose_positive_root(chord_units,
                                Estimate{3} * chord_units - v * a * stock.curvature_ratio, Estimate{2} * stock.deficit)
                          : enclose_positive_root(v * (scale_binary(stock.quadratic, stock.exponent) +
                                                          (Estimate{1} + stock.complement) * stock.cubic),
                                v * a - jensen, stock.gap);
    if (!root.resolved() || (!reciprocal && !(std::scalbn(root.upper, stock.exponent) < 1)))
        return {};
    const auto width = [reciprocal, e = stock.exponent](double value)
    {
        if (reciprocal)
            return 1 / value;
        const double t = std::scalbn(value, e);
        return t / (1 - t);
    };
    const double nominal = width(root.value);
    const double lower = width(reciprocal ? root.upper : root.lower);
    const double upper = width(reciprocal ? root.lower : root.upper);
    if (!(lower > 0 && lower <= nominal && nominal <= upper && std::isfinite(upper)))
        return {};
    return nominal;
}

ScaledMass product(const ScaledMass& lhs, const ScaledMass& rhs)
{
    return {multiply(lhs.mantissa, rhs.mantissa), lhs.exponent + rhs.exponent};
}

int nonzero_exponent(const ScaledMass& term)
{
    return term.mantissa.value() == 0 ? std::numeric_limits<int>::min() : term.exponent;
}

double relative_error(const Sum& expected, const Sum& actual)
{
    auto residual = actual;
    for (const double part : expected.components())
        residual += -part;
    const double scale = std::max(expected.value(), actual.value());
    return scale == 0 ? 0 : std::abs(residual.value()) / scale;
}

EqmomSegmentInversion certify(const EqmomPopulationSchema& schema, std::size_t r,
    const EqmomSegmentCoordinate& coordinate, std::span<const double> input, double mean, double width,
    EqmomInversionStatus status)
{
    const double abscissa = coordinate.local_to_physical_mass_kg(mean);
    const auto& spec = schema.segments()[r];
    if (!(abscissa > 0 && abscissa < spec.upper_mass_kg) ||
        !(mean > 0 ? mean < 1 && abscissa > spec.lower_mass_kg : schema.segment_owns_lower(r)))
        return reject(SupportViolation);

    // Independently evaluate the raw Beta recurrence from the published
    // mean and width. Preserve the extensive binary exponents through the
    // curvature projection, even if a normalized raw order underflows.
    const double count = input[0];
    const auto first = ScaledMass::product({count, mean});
    const double precision = width > 1 ? 1 / width : 1;
    const double dispersion = width > 1 ? 1 : width;
    const auto factor = [&](double order)
    { return std::fma(order, dispersion, mean * precision) / std::fma(order, dispersion, precision); };
    const auto raw_second = first.times(factor(1));
    const auto second = product(coordinate.mass_term(2, 1), raw_second);
    const auto third = product(coordinate.mass_term(3, 1), raw_second.times(factor(2)));
    const auto stored = coordinate.native_mass_term(2, input[2]);
    const int curvature_units =
        input[2] == 0 ? 0 : std::max({stored.exponent, nonzero_exponent(second), nonzero_exponent(third)});
    auto curvature = in_units(second, curvature_units);
    third.append_to(curvature, curvature_units);

    const auto expected_first = ScaledMass::product({input[1]});
    const int first_units = input[1] == 0 ? 0 : expected_first.exponent;
    EqmomSegmentInversion result;
    result.relative_moment_errors[1] =
        relative_error(in_units(expected_first, first_units), in_units(first, first_units));
    result.relative_moment_errors[2] = relative_error(in_units(stored, curvature_units), curvature);
    // M0 is the published component weight itself.
    const auto linear_mass = product(coordinate.mass_term(1, 1), first);
    const int mass_units = std::max({coordinate.native_contraction_exponent(input), nonzero_exponent(linear_mass),
        nonzero_exponent(second), nonzero_exponent(third)});
    auto actual_mass = in_units(coordinate.mass_term(0, count), mass_units);
    linear_mass.append_to(actual_mass, mass_units);
    second.append_to(actual_mass, mass_units);
    third.append_to(actual_mass, mass_units);
    Sum expected_mass;
    coordinate.append_native_mass_to(expected_mass, input, mass_units);
    const double mean_kg = width == 0 ? abscissa : mass_product_ratio(actual_mass.value(), 1, 1, count, mass_units);
    if (!(mean_kg >= spec.lower_mass_kg && mean_kg < spec.upper_mass_kg && (mean == 0 || mean_kg > spec.lower_mass_kg)))
        return reject(SupportViolation);
    Sum published_mass;
    binary64::append_scaled_product(published_mass, count, mean_kg, -mass_units);
    result.relative_mass_error =
        std::max(relative_error(expected_mass, actual_mass), relative_error(expected_mass, published_mass));
    if (!std::ranges::all_of(
            result.relative_moment_errors, [](double error) { return error <= certificate_tolerance; }) ||
        !(result.relative_mass_error <= certificate_tolerance))
        return reject(ReconstructionFailure);

    result.status = status;
    result.components[0] = {count, mean, mean_kg, width};
    result.active_components = 1;
    return result;
}

EqmomSegmentInversion certify_atom(const EqmomPopulationSchema& schema, std::size_t r,
    const EqmomSegmentCoordinate& coordinate, std::span<const double> input, double mean)
{
    // Uncertainty containing zero does not itself certify an atom. Require
    // an actual interior mean whose rounded packet has these stored slots.
    // Neighbors cover the rounding of the quotient of two stored invariants.
    for (const double candidate : {mean, std::nextafter(mean, 0.), std::nextafter(mean, 1.)})
    {
        if (!(candidate > 0 && candidate < 1))
            continue;
        const auto packet = coordinate.native_packet(candidate, input[0]);
        if (std::equal(input.begin(), input.end(), packet.begin()))
            return certify(schema, r, coordinate, input, candidate, 0, Dirac);
    }
    return reject(IllConditioned);
}
} // namespace

EqmomSegmentInversion invert_cubic_beta1(
    const EqmomPopulationSchema& schema, std::size_t r, std::span<const double> input)
{
    if (input.size() != 3 || !std::ranges::all_of(input, [](double x) { return std::isfinite(x) && x >= 0; }))
        return reject(InvalidInput);
    const double count = input[0], first = input[1], curvature = input[2];
    if (!(count > 0))
        return reject(first == 0 && curvature == 0 ? Empty : InconsistentRank);
    const auto coordinate = EqmomSegmentCoordinate{schema, r};
    if (!(first > 0))
        return curvature == 0 ? certify(schema, r, coordinate, input, 0, 0, EndpointDirac) : reject(InconsistentRank);
    if (first >= count || curvature >= first)
        return reject(SupportViolation);
    if (!(curvature > 0))
        return reject(InconsistentRank);

    const auto stock = characterize(input, coordinate);
    if (stock.gap.upper() < 0)
        return reject(InconsistentRank);
    if (!(stock.mean.positive() && stock.mean.value < 1 && stock.complement.positive() && stock.deficit.positive()))
        return reject(IllConditioned);
    if (!stock.gap.positive())
        return certify_atom(schema, r, coordinate, input, stock.mean.value);
    const auto width = solve_width(stock);
    return width ? certify(schema, r, coordinate, input, stock.mean.value, *width, OneKernel) : reject(IllConditioned);
}
} // namespace SimpleFluid::Reacting::eqmom_inversion_detail
