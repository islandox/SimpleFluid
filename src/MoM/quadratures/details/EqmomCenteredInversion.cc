#include "MoM/quadratures/details/EqmomCenteredInversion.hh"

#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"
#include "utils/CompensatedSum.hh"

#include <cmath>
#include <limits>
#include <numeric>
#include <optional>

namespace SimpleFluid::Reacting::eqmom_inversion_detail
{
namespace
{
using eqmom_coordinate_detail::EqmomSegmentCoordinate;
using enum EqmomInversionStatus;
using Sum = detail::CompensatedSum<double>;
constexpr double roundoff = std::numeric_limits<double>::epsilon();
constexpr double perturbed_atom_tolerance = 128 * roundoff;
constexpr double quantum = std::numeric_limits<double>::denorm_min();
constexpr std::array<std::array<int, 5>, 5> binomial{{{1}, {1, 1}, {1, 2, 1}, {1, 3, 3, 1}, {1, 4, 6, 4, 1}}};

EqmomSegmentInversion reject(EqmomInversionStatus status)
{
    EqmomSegmentInversion result;
    result.status = status;
    return result;
}

Sum multiply(const Sum& a, const Sum& b)
{
    const auto [ah, al] = a.components();
    const auto [bh, bl] = b.components();
    const double product = ah * bh;
    Sum result;
    result += product;
    result += std::fma(ah, bh, -product);
    result += ah * bl;
    result += al * bh;
    result += al * bl;
    return result;
}

struct Value
{
    double value = 0;
    double input_error = 0;
    double arithmetic_error = 0;

    [[nodiscard]] double error() const { return (input_error + arithmetic_error) * (1 + 8 * roundoff); }
    [[nodiscard]] bool finite() const { return std::isfinite(value) && std::isfinite(error()); }
    [[nodiscard]] int sign() const
    {
        const double radius = error();
        if (!std::isfinite(value) || !std::isfinite(radius))
            return 0;
        return value > radius ? 1 : value < -radius ? -1 : 0;
    }
};

Value rounded(double value, double input_error, double arithmetic_error)
{
    return {value, input_error * (1 + 8 * roundoff),
        (arithmetic_error + roundoff * std::abs(value) + quantum) * (1 + 8 * roundoff)};
}

Value operator-(Value a)
{
    return {-a.value, a.input_error, a.arithmetic_error};
}

Value operator+(Value a, Value b)
{
    return rounded(a.value + b.value, a.input_error + b.input_error, a.arithmetic_error + b.arithmetic_error);
}

Value operator-(Value a, Value b)
{
    return a + -b;
}

Value operator*(Value a, Value b)
{
    const double arithmetic = std::abs(a.value) * b.arithmetic_error + std::abs(b.value) * a.arithmetic_error +
                              a.arithmetic_error * b.arithmetic_error;
    const double input = (std::abs(a.value) + a.arithmetic_error) * b.input_error +
                         (std::abs(b.value) + b.arithmetic_error) * a.input_error + a.input_error * b.input_error;
    return rounded(a.value * b.value, input, arithmetic);
}

Value operator/(Value a, Value b)
{
    const double value = a.value / b.value;
    const double distance = std::abs(b.value) - b.error();
    if (!(distance > 0))
        return {value, std::numeric_limits<double>::infinity(), 0};
    return rounded(value, (a.input_error + std::abs(value) * b.input_error) / distance,
        (a.arithmetic_error + std::abs(value) * b.arithmetic_error) / distance);
}

Value scale_binary(Value a, int exponent)
{
    // The exponent itself can lie outside the binary64 range. Apply it to
    // each term directly and cover any rounding into the subnormal lattice.
    const double value = std::scalbn(a.value, exponent);
    const double input = std::scalbn(a.input_error, exponent);
    const double arithmetic = std::scalbn(a.arithmetic_error, exponent);
    const auto subnormal_rounding = [](double original, double scaled)
    { return original != 0 && std::abs(scaled) <= std::numeric_limits<double>::min() ? quantum : 0.; };
    return {value, input + subnormal_rounding(a.input_error, input),
        arithmetic + subnormal_rounding(a.arithmetic_error, arithmetic) + subnormal_rounding(a.value, value)};
}

// Scale the extensive inputs before dividing by the count. Keep the quotient
// residual so the binomial transform uses the same mean as the identity y1=0.
Sum scaled_quotient(double x, double count_mantissa, int shift)
{
    int exponent;
    const double mantissa = std::frexp(x, &exponent);
    const double high = mantissa / count_mantissa;
    const double low = std::fma(-high, count_mantissa, mantissa) / count_mantissa;
    return Sum::from_components(std::scalbn(high, exponent - shift), std::scalbn(low, exponent - shift));
}

double rounding_cell(double x, double count_mantissa, int shift)
{
    const double above = std::nextafter(x, std::numeric_limits<double>::infinity());
    const double below = std::nextafter(x, 0.);
    const double spacing = std::isfinite(above) ? above - x : x - below;
    // Halve after scaling the quantum. A binary64 subnormal still has a
    // nonzero input rounding cell in the working units.
    return std::abs(scaled_quotient(spacing, count_mantissa, shift + 1).value()) * (1 + 8 * roundoff) + quantum;
}

struct Centered
{
    std::array<Value, 5> y{};
    Sum mean_parts;
    Value mean, complement, beta_denominator;
    double scale = 1; // L, in units of the initial raw binary scale.
    int raw_exponent = 0;
};

std::optional<double> mass_anchor(const EqmomSegmentCoordinate& mapping, std::span<const Sum> raw,
    std::span<const double> cells, const Centered& c, double alpha)
{
    if (!mapping.cubic())
        return {};
    std::array<double, 4> lo{1}, hi{1};
    for (std::size_t k = 1; k < lo.size(); ++k)
    {
        lo[k] = (raw[k].value() - cells[k]) / (1 + cells[0]);
        hi[k] = (raw[k].value() + cells[k]) / (1 - cells[0]);
    }
    // The contraction is a positive sum, including the exact lower kg
    // offset. Enlarge its interval before passing it through the cut-aware map.
    const double mass_lo = mapping.segment_mass_kg(lo, c.raw_exponent) * (1 - 32 * roundoff);
    const double mass_hi = mapping.segment_mass_kg(hi, c.raw_exponent) * (1 + 32 * roundoff);
    if (!(mass_lo > mapping.lower_mass_kg() && std::isnormal(mass_lo) && std::isfinite(mass_hi)))
        return {};
    try
    {
        const double e_lo = std::scalbn(mapping.physical_mass_kg_to_local(mass_lo), -c.raw_exponent);
        const double e_hi = std::scalbn(mapping.physical_mass_kg_to_local(mass_hi), -c.raw_exponent);
        if (e_lo > 0 && e_hi >= e_lo && e_hi - e_lo <= e_lo / 8)
        {
            const double e = std::midpoint(e_lo, e_hi);
            // Estimate the gap above the coordinate-mean Dirac without
            // subtracting nearby roots. Use it only within the kg interval.
            const double origin = std::scalbn(alpha, -c.raw_exponent);
            const auto left = Value{origin} + c.mean;
            const auto gap = Value{3} * left * c.y[2] + c.y[3];
            const double right = origin + e;
            const double denominator = std::fma(right, right, std::fma(right, left.value, left.value * left.value));
            const double refined = c.mean.value + gap.value / denominator;
            return gap.sign() > 0 && refined >= e_lo && refined <= e_hi ? refined : e;
        }
    }
    catch (const std::invalid_argument&)
    {
        // In particular, a kg interval can touch a cut even for interior raw data.
    }
    return {};
}

Centered center(
    const EqmomPopulationSchema& schema, std::size_t r, std::span<const double> input, int exponent, bool beta)
{
    Centered c;
    c.raw_exponent = exponent;
    std::array<Sum, 5> raw, powers;
    std::array<double, 5> cells{}, fixed_error{};
    int count_exponent;
    const double count = std::frexp(input[0], &count_exponent);
    for (std::size_t k = 0; k < input.size(); ++k)
    {
        const int shift = count_exponent + static_cast<int>(k) * exponent;
        raw[k] = scaled_quotient(input[k], count, shift);
        cells[k] = rounding_cell(input[k], count, shift);
    }
    c.mean_parts = raw[1];
    const auto [mean_hi, mean_lo] = raw[1].components();
    const double p = raw[1].value();
    const double count_lower = 1 - cells[0];
    const double mean_error = (cells[1] + std::abs(p) * cells[0]) / count_lower;
    c.mean = rounded(p, mean_error, 4 * roundoff * roundoff * std::abs(p));
    if (beta)
    {
        Sum complement;
        complement += 1;
        complement += -std::scalbn(mean_hi, exponent);
        complement += -std::scalbn(mean_lo, exponent);
        c.complement = rounded(complement.value(), std::scalbn(mean_error, exponent), 8 * roundoff * roundoff);

        // Form (M1-M2)/(N S) directly, where S is the raw binary scale.
        // Above half the leading stock the binary64 difference is exact.
        Sum difference = raw[1];
        const auto [second_hi, second_lo] = raw[2].components();
        difference += -std::scalbn(second_hi, exponent);
        difference += -std::scalbn(second_lo, exponent);
        c.beta_denominator = rounded(difference.value(),
            (cells[1] + std::scalbn(cells[2], exponent) + std::abs(difference.value()) * cells[0]) / count_lower,
            16 * roundoff * roundoff * std::abs(p));
    }

    powers[0] += 1;
    const auto negative_mean = Sum::from_components(-mean_hi, -mean_lo);
    for (std::size_t k = 1; k < input.size(); ++k)
        powers[k] = multiply(powers[k - 1], negative_mean);
    c.y[0] = {1};
    for (std::size_t k = 0; k < input.size(); ++k)
    {
        Sum moment, magnitude, error;
        for (std::size_t j = 0; j <= k; ++j)
        {
            const double take = binomial[k][j];
            const auto term = multiply(multiply(powers[k - j], raw[j]), Sum::from_components(take, 0));
            moment.append(term);
            magnitude += std::abs(term.value());
            error += take * std::abs(powers[k - j].value()) * cells[j];
        }
        fixed_error[k] = error.value() * (1 + 32 * roundoff);
        if (k < 2)
            continue;
        const double nominal = moment.value();
        const auto previous = c.y[k - 1];
        const double slope = static_cast<double>(k) * previous.value;
        // Differentiate the central transform in the extensive inputs. M0
        // and M1 also move the center, so combine their shared first-order
        // terms before taking absolute values. Bound the remaining orders
        // of the shift by the binomial expansion at |delta p|.
        error = {};
        error += (std::abs(powers[k].value() - nominal + slope * p) + previous.arithmetic_error * k * std::abs(p)) *
                 cells[0];
        error += (std::abs(static_cast<double>(k) * powers[k - 1].value() - slope) + previous.arithmetic_error * k) *
                 cells[1];
        for (std::size_t j = 2; j <= k; ++j)
            error += binomial[k][j] * std::abs(powers[k - j].value()) * cells[j];
        error += (std::abs(slope) * cells[0] + k * fixed_error[k - 1]) * mean_error;
        double shift_power = mean_error;
        for (std::size_t j = k - 1; j-- > 0;)
        {
            shift_power *= mean_error;
            error += binomial[k][j] * shift_power * (std::abs(c.y[j].value) + c.y[j].arithmetic_error + fixed_error[j]);
        }
        c.y[k] = rounded(nominal, (error.value() + 128 * roundoff * fixed_error[k]) / count_lower,
            128 * roundoff * roundoff * magnitude.value() + 128 * quantum);
    }
    const int order = static_cast<int>(input.size()) - 1;
    if (c.y[order].sign() > 0)
    {
        int spread_exponent;
        const double mantissa = std::frexp(c.y[order].value, &spread_exponent);
        const int log_upper = mantissa == 0.5 ? spread_exponent - 1 : spread_exponent;
        const int ceiling = log_upper / order + (log_upper % order > 0);
        c.scale = std::scalbn(double{1}, ceiling);
    }
    else if (input.size() == 5)
    {
        const double alpha = schema.segment_coordinate_origin(r) / schema.segment_coordinate_width(r);
        if (const auto anchor = mass_anchor(EqmomSegmentCoordinate{schema, r}, raw, cells, c, alpha))
            c.scale = *anchor;
    }
    Value scale_power{1};
    for (std::size_t k = 2; k < input.size(); ++k)
    {
        if (k == 2)
            scale_power = Value{c.scale} * Value{c.scale};
        else
            scale_power = scale_power * Value{c.scale};
        c.y[k] = c.y[k] / scale_power;
    }
    return c;
}

using Polynomial = std::array<Value, 5>;
using Primary = std::array<Polynomial, 5>;

Polynomial operator+(const Polynomial& a, const Polynomial& b)
{
    Polynomial result;
    for (std::size_t k = 0; k < result.size(); ++k)
        result[k] = a[k] + b[k];
    return result;
}

Polynomial operator-(const Polynomial& a, const Polynomial& b)
{
    Polynomial result;
    for (std::size_t k = 0; k < result.size(); ++k)
        result[k] = a[k] - b[k];
    return result;
}

Polynomial operator*(const Polynomial& a, const Polynomial& b)
{
    Polynomial result{};
    for (std::size_t k = 0; k < result.size(); ++k)
    {
        Sum nominal;
        Value enclosure;
        for (std::size_t j = 0; j <= k; ++j)
        {
            const auto term = a[j] * b[k - j];
            nominal += term.value;
            nominal += std::fma(a[j].value, b[k - j].value, -term.value);
            enclosure = enclosure + term;
        }
        result[k] = rounded(nominal.value(), enclosure.input_error,
            enclosure.arithmetic_error + std::abs(nominal.value() - enclosure.value));
    }
    return result;
}

Primary deconvolve(const Centered& c, Value limit, bool beta)
{
    const Value variance = c.y[2];
    const Value local_width = beta ? scale_binary(limit, c.raw_exponent) : Value{};
    const Value scaled_width = limit / Value{c.scale};
    const Value asymmetry = beta ? c.complement - scale_binary(c.mean, c.raw_exponent) : Value{1};
    // sigma_max * p(1-p)/L^2 = y2 * (1 + sigma_max) for Beta.
    // Use this identity (or y2 for Gamma) to retain the endpoint dependence.
    const Value constant = variance * (Value{1} + local_width);
    Primary primary{}, previous{}, current{};
    primary[0][0] = {1};
    previous[0][0] = {1}; // Q0
    current[1][0] = {1};  // Q1 = z
    Polynomial denominator{Value{1}};
    for (std::size_t k = 1; k < 4; ++k)
    {
        const Value order{static_cast<double>(k)};
        const Polynomial a{Value{}, order * scaled_width * asymmetry};
        const Polynomial b = Polynomial{Value{}, order * constant} *
                             Polynomial{Value{1}, Value{static_cast<double>(k - 1)} * local_width};
        Primary next{};
        for (std::size_t j = 0; j <= k; ++j)
        {
            next[j + 1] = next[j + 1] + current[j];
            next[j] = next[j] + a * current[j] + b * previous[j];
        }
        denominator = denominator * Polynomial{Value{1}, order * local_width};
        auto& row = primary[k + 1];
        row = Polynomial{c.y[k + 1]} * denominator;
        for (std::size_t j = 0; j <= k; ++j)
            row = row - next[j] * primary[j];
        if (k == 1)
            row = {variance, -variance}; // Exactly y2(1-u).
        previous = current;
        current = next;
    }
    return primary;
}

Polynomial derivative(const Polynomial& p)
{
    return {p[1], Value{2} * p[2], Value{3} * p[3], Value{4} * p[4], Value{}};
}

Value evaluate(const Polynomial& p, double x)
{
    Value result = p.back();
    for (std::size_t k = p.size() - 1; k-- > 0;)
    {
        const auto step = result * Value{x} + p[k];
        const double value = std::fma(x, result.value, p[k].value);
        result = rounded(value, step.input_error, step.arithmetic_error + std::abs(value - step.value));
    }
    return result;
}

Polynomial complement_width(const Polynomial& polynomial, Value at_limit)
{
    Polynomial reversed{at_limit};
    for (std::size_t k = 1; k < reversed.size(); ++k)
    {
        for (std::size_t j = k; j < polynomial.size(); ++j)
            reversed[k] = reversed[k] + Value{static_cast<double>(binomial[j][k])} * polynomial[j];
        if (k % 2)
            reversed[k] = -reversed[k];
    }
    return reversed;
}

double evaluate_nominal(const Polynomial& p, double x)
{
    return std::fma(
        x, std::fma(x, std::fma(x, std::fma(x, p[4].value, p[3].value), p[2].value), p[1].value), p[0].value);
}

struct Interval
{
    double lo, hi;
};

Value evaluate_over(const Polynomial& p, double x, Interval interval)
{
    auto bound = derivative(p);
    for (auto& term : bound)
        term = {std::abs(term.value) + term.error()};
    auto result = evaluate(p, x);
    const double radius = std::max(std::abs(x - interval.lo), std::abs(interval.hi - x));
    const auto slope = evaluate(bound, interval.hi);
    // Includes the variation of uncertain coefficients over the interval.
    return rounded(result.value, result.input_error,
        result.arithmetic_error + radius * (slope.value + slope.error()) * (1 + 8 * roundoff));
}

double crossing(const Polynomial& p, const Polynomial& slope, Interval range)
{
    const bool positive_left = evaluate_nominal(p, range.lo) > 0;
    double x = std::midpoint(range.lo, range.hi);
    for (int i = 0; i < 192; ++i)
    {
        const double residual = evaluate_nominal(p, x);
        if (residual == 0)
            return x;
        ((residual > 0) == positive_left ? range.lo : range.hi) = x;
        const double middle = std::midpoint(range.lo, range.hi);
        if (!(middle > range.lo && middle < range.hi))
            return middle;
        const double gradient = evaluate_nominal(slope, x);
        const double trial = gradient != 0 ? x - residual / gradient : x;
        const double guard = (range.hi - range.lo) / 16;
        x = trial > range.lo + guard && trial < range.hi - guard ? trial : middle;
    }
    return x;
}

// Successive derivative roots partition the nominal polynomial into monotone
// pieces. Tangencies and changes to this partition are covered by the
// enclosure checks over the complement of the certified crossing intervals.
struct Roots
{
    std::array<double, 4> values{};
    std::size_t size = 0;
};

Roots isolate(const Polynomial& p, std::size_t degree)
{
    while (degree && p[degree].value == 0)
        --degree;
    Roots result;
    if (!degree)
        return result;
    if (degree == 1)
    {
        const double x = -p[0].value / p[1].value;
        if (x > 0 && x < 1)
            result.values[result.size++] = x;
        return result;
    }
    const auto slope = derivative(p);
    const auto extrema = isolate(slope, degree - 1);
    double left = 0;
    for (std::size_t i = 0; i <= extrema.size; ++i)
    {
        const double right = i < extrema.size ? extrema.values[i] : 1;
        const double at_left = evaluate_nominal(p, left), at_right = evaluate_nominal(p, right);
        if ((at_left < 0 && at_right > 0) || (at_left > 0 && at_right < 0))
            result.values[result.size++] = crossing(p, slope, {left, right});
        left = right;
    }
    return result;
}

std::optional<Interval> enclose_root(const Polynomial& p, const Polynomial& slope, double x)
{
    const auto at_root = evaluate(p, x);
    const auto gradient = evaluate(slope, x);
    if (!gradient.sign())
        return {};
    double radius = 2 * (std::abs(at_root.value) + at_root.error()) / std::abs(gradient.value);
    for (int i = 0; i < 8; ++i, radius *= 2)
    {
        const Interval interval{std::nextafter(x - radius, double{0}), std::nextafter(x + radius, double{1})};
        if (!(interval.lo > 0 && interval.hi < 1) || !evaluate_over(slope, x, interval).sign())
            return {};
        if (evaluate(p, interval.lo).sign() * evaluate(p, interval.hi).sign() == -1)
            return interval;
    }
    return {};
}

// Certify the entire complement of the root brackets. Subdivision only
// supplies tighter derivative and value bounds. An unresolved extremum,
// endpoint or nearly tangent pair cannot be omitted as a nominal non-root.
bool excludes_roots(const Polynomial& p, const Polynomial& slope, Interval interval, int sign, int& budget)
{
    if (!sign || evaluate(p, interval.lo).sign() != sign || evaluate(p, interval.hi).sign() != sign || --budget < 0)
        return false;
    const double middle = std::midpoint(interval.lo, interval.hi);
    if (evaluate_over(p, middle, interval).sign() == sign || evaluate_over(slope, middle, interval).sign())
        return true;
    if (!(middle > interval.lo && middle < interval.hi))
        return false;
    return excludes_roots(p, slope, {interval.lo, middle}, sign, budget) &&
           excludes_roots(p, slope, {middle, interval.hi}, sign, budget);
}

enum class Rank
{
    Excluded,
    Boundary,
    Positive,
    Unresolved
};

Rank localizer(Value a, Value b, Value d)
{
    const auto determinant = a * d - b * b;
    if (!a.finite() || !d.finite() || !determinant.finite())
        return Rank::Unresolved;
    if (a.sign() < 0 || d.sign() < 0 || determinant.sign() < 0)
        return Rank::Excluded;
    return a.sign() > 0 && d.sign() > 0 && determinant.sign() > 0 ? Rank::Positive : Rank::Boundary;
}

Rank linear_localizer(Value endpoint, Value slope, Value variance, Value third)
{
    return localizer(endpoint, slope * variance, endpoint * variance + slope * third);
}

Rank primary_support(const Centered& c, Value variance, Value third, bool beta)
{
    const auto lower = linear_localizer(c.mean, Value{c.scale}, variance, third);
    if (!beta)
        return lower;
    const auto upper = linear_localizer(c.complement, scale_binary(Value{-c.scale}, c.raw_exponent), variance, third);
    if (lower == Rank::Excluded || upper == Rank::Excluded)
        return Rank::Excluded;
    return lower == Rank::Positive && upper == Rank::Positive ? Rank::Positive : Rank::Boundary;
}

Rank beta_joint_support(const Centered& c)
{
    const auto& y = c.y;
    const Value L{c.scale};
    const Value dx = scale_binary(L, c.raw_exponent);
    const Value asymmetry = c.complement - scale_binary(c.mean, c.raw_exponent);
    return localizer(c.beta_denominator, L * (asymmetry * y[2] - dx * y[3]),
        c.mean * c.complement * y[2] + L * (asymmetry * y[3] - dx * y[4]));
}

double local_mean(const Centered& c, double z)
{
    auto sum = c.mean_parts;
    const double increment = c.scale * z;
    sum += increment;
    sum += std::fma(c.scale, z, -increment);
    return std::scalbn(sum.value(), c.raw_exponent);
}

PrimaryFit jacobi(const Centered& c, double variance, double third, double width, bool beta)
{
    if (!(variance > 0))
        return {};
    const double diagonal = third / variance;
    const double half = diagonal / 2;
    const double large = half + std::copysign(std::hypot(half, std::sqrt(variance)), half);
    const double small = -variance / large;
    const double low = std::min(large, small), high = std::max(large, small);
    if (!(low < 0 && high > 0 && std::isfinite(high - low)))
        return {};
    double x_low = local_mean(c, low), x_high = local_mean(c, high);

    // Evaluate the determinant of the independently shifted Jacobi matrix
    // and divide by the other eigenvalue when addition loses endpoint digits.
    const auto endpoint_distance = [&](Sum endpoint, double slope, double other)
    {
        auto shifted_diagonal = endpoint;
        shifted_diagonal += slope * diagonal;
        shifted_diagonal += std::fma(slope, diagonal, -(slope * diagonal));
        auto determinant = multiply(endpoint, shifted_diagonal);
        auto off_diagonal_squared = multiply(multiply(Sum::from_components(-slope, 0), Sum::from_components(slope, 0)),
            Sum::from_components(variance, 0));
        determinant.append(off_diagonal_squared);
        return determinant.value() / std::fma(slope, other, endpoint.value());
    };
    if (std::scalbn(x_low, -c.raw_exponent) < c.mean.value / 16)
        x_low = std::scalbn(endpoint_distance(c.mean_parts, c.scale, high), c.raw_exponent);
    if (beta && 1 - x_high < c.complement.value / 16)
    {
        const auto [hi, lo] = c.mean_parts.components();
        Sum endpoint;
        endpoint += 1;
        endpoint += -std::scalbn(hi, c.raw_exponent);
        endpoint += -std::scalbn(lo, c.raw_exponent);
        x_high = 1 - endpoint_distance(endpoint, -std::scalbn(c.scale, c.raw_exponent), low);
    }
    return {{x_low, x_high}, {high / (high - low), -low / (high - low)}, 2, width};
}

PrimaryFit center_pinned(const Centered& c, double mean, Value d2, Value d3, Value d4, double width)
{
    if (d2.sign() <= 0 || localizer(d2, d3, d4 - d2 * d2) != Rank::Positive)
        return {};

    const auto variance = Sum::from_components(d2.value, 0);
    const auto third = Sum::from_components(d3.value, 0);
    const auto negative_third = Sum::from_components(-d3.value, 0);
    auto cross = multiply(variance, Sum::from_components(d4.value, 0));
    cross.append(multiply(third, negative_third));
    auto determinant = cross;
    determinant.append(multiply(multiply(variance, variance), Sum::from_components(-d2.value, 0)));
    const double q = (cross.value() / d2.value) / d2.value;
    if (!(q > 0 && determinant.value() > 0))
        return {};

    const double half = (d3.value / d2.value) / 2;
    const double far = half + std::copysign(std::hypot(half, std::sqrt(q)), half);
    const double near = -q / far;
    const double left = std::min(far, near), right = std::max(far, near), span = right - left;
    if (!(left < 0 && right > 0 && std::isfinite(span)))
        return {};
    return {{local_mean(c, left), mean, local_mean(c, right)},
        {(d2.value / -left) / span, determinant.value() / cross.value(), (d2.value / right) / span}, 3, width};
}

bool interior_shoulders(const PrimaryFit& fit, double margin)
{
    const auto& x = fit.means;
    return fit.size == 3 && x[0] > margin && x[0] < x[1] && x[1] < x[2] && x[2] < 1 - margin;
}

double first_nonpositive_width(const Polynomial& constraint)
{
    if (!(constraint[0].value > 0))
        return 0;
    const auto slope = derivative(constraint);
    const auto extrema = isolate(slope, 3);
    double lo = 0;
    // Bracket the first exit from the admissible interval containing u=0.
    // The extrema also detect a loss of admissibility that recovers before u=1.
    for (std::size_t i = 0; i <= extrema.size; ++i)
    {
        const double hi = i < extrema.size ? extrema.values[i] : 1;
        const double value = evaluate_nominal(constraint, hi);
        if (value <= 0)
            return value == 0 ? hi : crossing(constraint, slope, {lo, hi});
        lo = hi;
    }
    return 1;
}

EqmomSegmentInversion try_center_pinned(const EqmomPopulationSchema& schema, std::size_t r,
    std::span<const double> input, const Centered& c, const Primary& d, Value limit, Value local_limit)
{
    const double mean = input[1] / input[0];
    const auto atomic = center_pinned(c, mean, c.y[2], c.y[3], c.y[4], 0);
    if (!interior_shoulders(atomic, 0))
        return reject(NoAdmissibleWidth);

    const auto cross = d[2] * d[4] - d[3] * d[3];
    const double hankel_end = first_nonpositive_width(cross - d[2] * d[2] * d[2]);
    const auto shoulder_end = [&](Value endpoint, Value slope, Value scale)
    {
        // The endpoint lies beyond the shoulder when the quadratic in
        // its centered coordinate is positive, on the corresponding side
        // of the pinned center. Multiply by d2^2 to avoid dividing by
        // the primary variance as u tends to 1.
        const double units = std::max({std::abs(endpoint.value), std::abs(slope.value), scale.value});
        const Value unit{units};
        const Polynomial distance = Polynomial{endpoint / unit, slope / unit} * d[2];
        const Polynomial offset{scale / unit};
        return first_nonpositive_width(distance * (distance - d[3] * offset) - cross * offset * offset);
    };
    const Value L{c.scale}, dx = scale_binary(L, c.raw_exponent);
    for (const bool unimodal : {true, false})
    {
        const auto lo_slope = unimodal ? limit : Value{};
        const auto hi_slope = unimodal ? -local_limit : Value{};
        const double end = std::min({hankel_end, shoulder_end(-c.mean, lo_slope, L),
            shoulder_end(c.complement, hi_slope, dx)});
        const double u = end * .5;
        const double width = u * local_limit.value;
        if (!(width > 0))
            continue;
        const auto fit = center_pinned(c, mean, c.y[2] * Value{1 - u}, evaluate(d[3], u), evaluate(d[4], u), width);
        if (interior_shoulders(fit, unimodal ? width : 0))
        {
            const auto candidate = certify_centered(schema, r, input, fit, ThreeKernels);
            if (candidate.valid())
                return candidate;
        }
    }
    return certify_centered(schema, r, input, atomic, ThreeKernels);
}

bool has_phantom_node(const EqmomSegmentInversion& result, double mean, double spread)
{
    const auto& a = result.components[0];
    const auto& b = result.components[1];
    const double ratio = std::min(a.weight, b.weight) / std::max(a.weight, b.weight);
    const double distance = std::max(std::abs(a.local_mean - mean), std::abs(b.local_mean - mean));
    return ratio / (1 + ratio) < 1e-6 && distance > 20 * spread;
}

EqmomSegmentInversion invert_positive(
    const EqmomPopulationSchema& schema, std::size_t r, std::span<const double> input, const Centered& c, bool beta)
{
    const auto certificate = [&](const PrimaryFit& fit, EqmomInversionStatus status)
    { return certify_centered(schema, r, input, fit, status); };
    const auto& y = c.y;
    const Value L{c.scale};
    const Value denominator = beta ? c.beta_denominator : c.mean;
    if (denominator.sign() < 0 || (beta && c.complement.sign() < 0))
        return reject(SupportViolation);
    if (!denominator.sign() || (beta && !c.complement.sign()))
        return reject(IllConditioned);
    // This is sigma_max / S, with S the raw binary unit. Beta's
    // denominator is (M1-M2)/(M0 S), Gamma's is M1/(M0 S).
    const Value limit = L * L * y[2] / denominator;
    const Value local_limit = scale_binary(limit, c.raw_exponent);
    const PrimaryFit single{{local_mean(c, 0), 0}, {1, 0}, 1, local_limit.value};
    if (input.size() == 3)
        return limit.sign() > 0 && local_limit.finite() && single.width > 0 && std::isfinite(single.width)
                   ? certificate(single, OneKernel)
                   : reject(IllConditioned);

    const auto hankel = localizer(y[2], y[3], y[4] - y[2] * y[2]);
    if (hankel == Rank::Excluded)
        return reject(InconsistentRank);
    const Rank lower = linear_localizer(c.mean, L, y[2], y[3]);
    if (hankel == Rank::Unresolved || lower == Rank::Unresolved)
        return reject(IllConditioned);
    if (beta)
    {
        if (lower == Rank::Excluded)
            return reject(SupportViolation);
        const auto support = beta_joint_support(c);
        if (support == Rank::Excluded)
            return reject(SupportViolation);
        if (support == Rank::Unresolved || (support == Rank::Boundary && hankel == Rank::Positive))
            return reject(IllConditioned);
    }
    else if (lower != Rank::Positive)
    {
        // The X-weighted column of degree two must share the singular
        // range. In the (1,v) basis this includes E[X v^3].
        const Value b = L * y[2], d = c.mean * y[2] + L * y[3], e = c.mean * y[3] + L * y[4];
        const auto appended = c.mean * e - b * d;
        if (lower == Rank::Excluded || appended.sign())
            return reject(InconsistentRank);
        if (!appended.finite() || hankel == Rank::Positive)
            return reject(IllConditioned);
    }

    if (hankel == Rank::Boundary && y[4].sign() > 0)
    {
        if (beta && linear_localizer(c.complement, scale_binary(-L, c.raw_exponent), y[2], y[3]) != Rank::Positive)
            return reject(SupportViolation);
        if (lower == Rank::Positive)
        {
            const auto fit = jacobi(c, y[2].value, y[3].value, 0, beta);
            if (fit.size && fit.means[0] > 0)
            {
                const auto atomic = certificate(fit, AtomicPair);
                if (atomic.valid() || atomic.status == SupportViolation)
                    return atomic;
            }
        }
        if (lower == Rank::Boundary)
        {
            const double high = input[2] / input[1];
            const double fraction = std::scalbn(c.mean.value, c.raw_exponent) / high;
            if (fraction > 0 && fraction < 1)
            {
                const auto atomic = certificate({{0, high}, {1 - fraction, fraction}, 2, 0}, AtomicPair);
                if (atomic.valid() || atomic.status == SupportViolation)
                    return atomic;
            }
        }
    }

    if (limit.sign() <= 0 || !local_limit.finite())
        return reject(IllConditioned);
    const auto primary = deconvolve(c, limit, beta);
    const auto third_at_one = evaluate(primary[3], 1), fourth_at_one = evaluate(primary[4], 1);
    // A resolved variance by itself cannot distinguish a narrow kernel
    // from merged primary atoms when the fourth order has lost its spread.
    const bool single_supported =
        y[4].sign() > 0 && single.width > 0 && std::isfinite(single.width) && lower == Rank::Positive;
    if (single_supported && third_at_one.finite() && fourth_at_one.finite() && !third_at_one.sign() &&
        !fourth_at_one.sign())
    {
        const auto result = certificate(single, OneKernel);
        if (result.valid())
            return result;
    }
    if (hankel != Rank::Positive || lower != Rank::Positive || y[4].sign() <= 0)
        return reject(IllConditioned);

    const auto solve_width = [&](const Polynomial& d2, const Polynomial& d3, const Polynomial& d4,
                                 bool from_variance_limit) -> EqmomSegmentInversion
    {
        const auto closure = d2 * (d4 - d2 * d2) - d3 * d3;
        if (!std::ranges::all_of(closure, &Value::finite))
            return reject(IllConditioned);
        const auto slope = derivative(closure);
        const auto roots = isolate(closure, 4);
        auto accepted = reject(NoAdmissibleWidth);
        bool unresolved = false;
        int budget = 1024;
        double left = 0;
        for (std::size_t i = 0; i < roots.size; ++i)
        {
            const double u = roots.values[i];
            const auto interval = enclose_root(closure, slope, u);
            if (!interval || interval->lo <= left)
            {
                unresolved = true;
                continue;
            }
            unresolved |= !excludes_roots(closure, slope, {left, interval->lo}, evaluate(closure, left).sign(), budget);
            left = interval->hi;
            auto variance = y[2] * Value{from_variance_limit ? u : 1 - u};
            variance.arithmetic_error += (interval->hi - interval->lo) * (y[2].value + y[2].error());
            const auto third = evaluate_over(d3, u, *interval);
            const auto support = primary_support(c, variance, third, beta);
            if (support == Rank::Excluded)
                continue;
            if (support != Rank::Positive || variance.sign() <= 0)
            {
                unresolved = true;
                continue;
            }
            const double width = (from_variance_limit ? 1 - u : u) * local_limit.value;
            const auto fit = jacobi(c, variance.value, third.value, width, beta);
            if (!fit.size || !(fit.width > 0))
            {
                unresolved = true;
                continue;
            }
            const auto candidate = certificate(fit, TwoKernels);
            if (!candidate.valid())
            {
                unresolved = true;
                continue;
            }
            if (accepted.valid())
                return reject(AmbiguousWidth);
            accepted = candidate;
        }
        unresolved |= !excludes_roots(closure, slope, {left, 1}, evaluate(closure, left).sign(), budget);
        return unresolved ? reject(IllConditioned) : accepted;
    };

    // In v = 1 - u the primary variance is exactly y2*v. Form the closure
    // in this basis before multiplying its factors. Evaluating the expanded
    // closure in u near 1 loses that small factor and obscures resolved roots.
    auto result = solve_width(primary[2], primary[3], primary[4], false);
    if (result.status == IllConditioned && beta &&
        schema.segments()[r].coordinate == EqmomCoordinateKind::CubeRootPhysicalMass)
        result = solve_width(Polynomial{Value{}, y[2]}, complement_width(primary[3], third_at_one),
            complement_width(primary[4], fourth_at_one), true);

    // Near the variance limit, a rounded raw block can reproduce a single
    // kernel even when the deconvolved width cannot certify a two-kernel fit.
    if (single_supported && (result.status == IllConditioned || result.status == NoAdmissibleWidth))
    {
        const auto candidate = certificate(single, OneKernel);
        if (candidate.valid())
            return candidate;
    }
    if (supports_center_pinned_beta(schema.segments()[r], schema.closure_versions().inversion))
    {
        const bool phantom = result.status == TwoKernels && has_phantom_node(result, input[1] / input[0],
            std::scalbn(c.scale * std::sqrt(y[2].value), c.raw_exponent));
        if ((phantom || result.status == NoAdmissibleWidth) && primary_support(c, y[2], y[3], true) == Rank::Positive)
        {
            const auto candidate = try_center_pinned(schema, r, input, c, primary, limit, local_limit);
            if (candidate.valid() &&
                (!phantom || candidate.components[2].local_mean - candidate.components[0].local_mean <
                                 result.components[1].local_mean - result.components[0].local_mean))
                return candidate;
        }
    }
    return result;
}
} // namespace

bool is_center_pinned_beta_support_failure(
    const EqmomPopulationSchema& schema, std::size_t r, std::span<const double> input)
{
    if (r >= schema.segments().size() ||
        !supports_center_pinned_beta(schema.segments()[r], schema.closure_versions().inversion) || input.size() != 5 ||
        !std::ranges::all_of(input, [](double x) { return std::isfinite(x) && x > 0; }))
        return false;
    const int count_exponent = std::ilogb(input[0]);
    int exponent = std::ilogb(input[1]) - count_exponent;
    for (std::size_t k = 2; k < input.size(); ++k)
        exponent = std::max(exponent, (std::ilogb(input[k]) - count_exponent) / static_cast<int>(k));
    const auto c = center(schema, r, input, exponent, true);
    if (primary_support(c, c.y[2], c.y[3], true) != Rank::Positive || beta_joint_support(c) != Rank::Positive)
        return false;
    const auto atomic = center_pinned(c, input[1] / input[0], c.y[2], c.y[3], c.y[4], 0);
    return atomic.size == 3 && (atomic.means[0] <= 0 || atomic.means[2] >= 1);
}

std::optional<double> beta_between_primary_bound(
    const EqmomPopulationSchema& schema, std::size_t r, std::span<const double> input)
{
    if (input.size() != 5 || !(input[0] > 0) || !(input[1] > 0))
        return {};
    const int count_exponent = std::ilogb(input[0]);
    int exponent = (std::ilogb(input[1]) - count_exponent);
    for (std::size_t k = 2; k < input.size(); ++k)
        if (input[k] > 0)
            exponent = std::max(exponent, (std::ilogb(input[k]) - count_exponent) / static_cast<int>(k));
    const auto c = center(schema, r, input, exponent, true);
    const auto& y = c.y;
    const Value L{c.scale};

    // The degree-four Hausdorff moment test requires both the 3x3 moment
    // matrix and the 2x2 X(1-X) localizer. In the centered basis the former
    // reduces to this Schur complement of its leading unit entry.
    if (localizer(y[2], y[3], y[4] - y[2] * y[2]) != Rank::Positive || beta_joint_support(c) != Rank::Positive)
        return {};
    const Value limit = L * L * y[2] / c.beta_denominator;
    if (limit.sign() <= 0)
        return {};

    // A common-width Beta mixture has primary variance y2*v with
    // v = 1 - width/variance_limit, and its rank-two Hankel determinant
    // vanishes. Exclude all such roots on [bound, 1] using the same
    // roundoff enclosures as inversion. A small one-kernel defect alone
    // cannot bound the primary variance of a competing width.
    const auto primary = deconvolve(c, limit, true);
    const Polynomial d2{Value{}, y[2]};
    const auto d3 = complement_width(primary[3], evaluate(primary[3], 1));
    const auto d4 = complement_width(primary[4], evaluate(primary[4], 1));
    const auto closure = d2 * (d4 - d2 * d2) - d3 * d3;
    const auto slope = derivative(closure);
    double bound = 1.;
    for (int i = 0; i < 52; ++i)
    {
        const double trial = .5 * bound;
        int budget = 1024;
        if (!excludes_roots(closure, slope, {trial, 1}, evaluate(closure, 1).sign(), budget))
            break;
        bound = trial;
    }
    return bound;
}

EqmomSegmentInversion invert_centered(
    const EqmomPopulationSchema& schema, std::size_t r, std::span<const double> input, int raw_exponent)
{
    if (input[1] == 0)
        return certify_centered(schema, r, input, {{0, 0}, {1, 0}, 1, 0}, EndpointDirac);
    const bool beta = schema.segments()[r].kernel == EqmomKernelKind::Beta;
    const auto c = center(schema, r, input, raw_exponent, beta);
    if (!(c.scale > 0) || !std::isfinite(c.scale) || !c.mean.finite() || !c.complement.finite() ||
        !c.beta_denominator.finite() || !std::ranges::all_of(c.y, &Value::finite))
        return reject(IllConditioned);
    const int variance_sign = c.y[2].sign();
    if (variance_sign < 0)
        return reject(InconsistentRank);
    auto result = reject(IllConditioned);
    if (variance_sign > 0)
    {
        result = invert_positive(schema, r, input, c, beta);
        if (result.status != IllConditioned && result.status != InconsistentRank)
            return result;
        // Transport can push a Dirac just outside the single-rounding variance
        // interval. Allow one more input radius here, after the strict solve.
        // Variance resolved beyond that allowance can indicate real spread
        // even when the raw orders pass the perturbed-atom tolerance.
        auto variance = c.y[2];
        variance.input_error *= 2;
        if (!variance.finite() || variance.sign() != 0)
            return result;
    }

    const double mean = local_mean(c, 0);
    const auto atom = certify_centered(schema, r, input, {{mean, 0}, {1, 0}, 1, 0}, Dirac);
    if (variance_sign == 0 && !c.y[3].sign() && !c.y[4].sign())
        return atom.status == ReconstructionFailure ? reject(IllConditioned) : atom;
    const auto within_atom_tolerance = [](double error) { return error <= perturbed_atom_tolerance; };
    return mean > 0 && atom.valid() && std::ranges::all_of(atom.relative_moment_errors, within_atom_tolerance)
               ? atom
               : result;
}
} // namespace SimpleFluid::Reacting::eqmom_inversion_detail
