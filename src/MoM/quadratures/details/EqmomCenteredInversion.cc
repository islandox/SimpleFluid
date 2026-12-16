#include "MoM/quadratures/details/EqmomCenteredInversion.hh"

#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"
#include "utils/CompensatedSum.hh"

#include <boost/math/special_functions/beta.hpp>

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

template<std::size_t N> std::array<Value, N> operator-(const std::array<Value, N>& a, const std::array<Value, N>& b)
{
    std::array<Value, N> result;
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

template<std::size_t N> std::array<Value, N> derivative(const std::array<Value, N>& p)
{
    std::array<Value, N> result{};
    result[0] = p[1];
    for (std::size_t k = 2; k < N; ++k)
        result[k - 1] = Value{static_cast<double>(k)} * p[k];
    return result;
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

template<std::size_t N> double evaluate_nominal(const std::array<Value, N>& p, double x)
{
    double result = p.back().value;
    for (std::size_t k = N - 1; k-- > 0;)
        result = std::fma(x, result, p[k].value);
    return result;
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

template<std::size_t N>
double crossing(const std::array<Value, N>& p, const std::array<Value, N>& slope, Interval range)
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

template<std::size_t N> Roots isolate(const std::array<Value, N>& p, std::size_t degree)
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

double local_mean(const Centered& c, double z, bool complement = false)
{
    auto sum = c.mean_parts;
    const double increment = c.scale * z;
    sum += increment;
    sum += std::fma(c.scale, z, -increment);
    if (!complement)
        return std::scalbn(sum.value(), c.raw_exponent);
    Sum distance;
    distance += 1;
    for (double part : sum.components())
        distance += -std::scalbn(part, c.raw_exponent);
    return distance.value();
}

struct JacobiDistances
{
    double farthest = 0, clearance = 0;
};

PrimaryFit jacobi(
    const Centered& c, double variance, double third, double width, bool beta, JacobiDistances* distances = nullptr)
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
    double upper = 1 - x_high;
    if (beta && upper < c.complement.value / 16)
    {
        const auto [hi, lo] = c.mean_parts.components();
        Sum endpoint;
        endpoint += 1;
        endpoint += -std::scalbn(hi, c.raw_exponent);
        endpoint += -std::scalbn(lo, c.raw_exponent);
        upper = endpoint_distance(endpoint, -std::scalbn(c.scale, c.raw_exponent), low);
        x_high = 1 - upper;
    }
    else if (distances && upper <= 2 * width)
        upper = local_mean(c, high, true);
    if (distances)
        *distances = {std::abs(large), std::min(x_low, upper)};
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

template<std::size_t N> double first_nonpositive_width(const std::array<Value, N>& constraint)
{
    if (!(constraint[0].value > 0))
        return 0;
    const auto slope = derivative(constraint);
    const auto extrema = isolate(slope, N - 2);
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

// Keep L/A or U/B in spread units. Squaring the distance to the
// opposite cut can overflow for a narrow distribution near zero.
// Reflection interchanges the sides and negates only the skew term.
struct JacobiSide
{
    Value distance, minor_over_distance;

    JacobiSide(Value endpoint, Value skew, Value variance)
        : distance(endpoint), minor_over_distance(endpoint + skew - variance / endpoint)
    {
    }

    [[nodiscard]] bool positive() const { return distance.sign() > 0 && minor_over_distance.sign() > 0; }
    [[nodiscard]] Value clearance(Value b2) const { return distance - b2 / minor_over_distance; }
};

PrimaryFit left_pinned(const Centered& c, const JacobiSide& side, double b1, double b2, double margin, double width)
{
    // Multiplication by the distance to the pin leaves a two-node measure.
    // Use its product for the small root and the off-diagonal square for
    // the small weight, so neither requires a difference of nearby terms.
    const double a = side.distance.value, L = a * side.minor_over_distance.value;
    const double h0 = a + b1 / a, h1 = L / a + a * (b2 / L);
    const double off = b1 * (L / a) / a;
    const double product = L + (b2 / L) * std::fma(a, a, b1);
    const double delta = (h0 - h1) / 2;
    const double radius = std::hypot(delta, std::sqrt(off));
    const double far = (h0 + h1) / 2 + radius;
    const double near = product / far;
    const double sum = radius + std::abs(delta);
    const double large = sum / (2 * radius), small = (off / sum) / (2 * radius);
    const double w2 = delta >= 0 ? small : large, w3 = delta >= 0 ? large : small;
    const auto node = [&](double y) { return margin + std::scalbn(c.scale * y, c.raw_exponent); };
    return {{margin, node(near), node(far)}, {(b1 / L) * (b2 / product), a * w2 / near, a * w3 / far}, 3, width};
}

PrimaryFit right_pinned(const Centered& c, const JacobiSide& side, double b1, double b2, double margin, double width)
{
    const auto mirrored = left_pinned(c, side, b1, b2, margin, width);
    const auto& x = mirrored.means;
    const auto& w = mirrored.fractions;
    return {{1 - x[2], 1 - x[1], 1 - x[0]}, {w[2], w[1], w[0]}, 3, width};
}

PrimaryFit clamped_three_kernels(const Centered& c, double mean, Value v, Value third, Value fourth, double width,
    double left_margin, double right_margin)
{
    const auto hankel = v * (fourth - v * v) - third * third;
    if (v.sign() <= 0 || hankel.sign() <= 0)
        return {};
    const auto b2 = hankel / (v * v);
    const auto skew = third / v;
    const Value scale{c.scale}, dx = scale_binary(scale, c.raw_exponent);
    const JacobiSide left{(c.mean - scale_binary(Value{left_margin}, -c.raw_exponent)) / scale, skew, v};
    const JacobiSide right{(c.complement - Value{right_margin}) / dx, -skew, v};
    if (!left.positive() || !right.positive())
        return {};

    // Relative to the mean the allowed diagonal interval is
    // [A*(b2/L-1), B*(1-b2/U)]. Comparing minors avoids subtracting
    // either shifted bound from a mean close to a segment endpoint.
    const auto needs_pin = [&](const JacobiSide& side)
    {
        const double bound = b2.value / side.minor_over_distance.value;
        return left_margin > 0 ? bound > side.distance.value : bound >= side.distance.value;
    };
    const bool pin_left = needs_pin(left);
    const bool pin_right = needs_pin(right);
    if (!pin_left && !pin_right)
        return center_pinned(c, mean, v, third, fourth, width);

    const auto& side = pin_left ? left : right;
    const auto& opposite = pin_left ? right : left;
    const auto pin = pin_left ? left_pinned : right_pinned;
    const auto bound = opposite.clearance(b2);
    if (left_margin > 0)
    {
        if ((bound + side.clearance(b2)).sign() <= 0)
            return {};
        return pin(c, side, v.value, b2.value, pin_left ? left_margin : right_margin, width);
    }

    // Atomic limit. Tighten only the pinned end, starting halfway to
    // the closest two-node abscissa (minor divided by the farther root).
    const auto slope = pin_left ? skew : -skew;
    const double half = slope.value / 2;
    const double far = side.distance.value + half + std::hypot(half, std::sqrt(v.value));
    for (double shift = .5 * (side.distance.value / far) * side.minor_over_distance.value; shift > 0; shift *= .5)
    {
        const JacobiSide moved{side.distance - Value{shift}, slope, v};
        if (!moved.positive() || (bound + moved.clearance(b2)).sign() <= 0)
            continue;
        return pin(c, moved, v.value, b2.value, std::scalbn(c.scale * shift, c.raw_exponent), 0);
    }
    return {};
}

double smoothstep(double t)
{
    if (t <= 0)
        return 0;
    if (t >= 1)
        return 1;
    return t * t * (3 - 2 * t);
}

constexpr double theta = .75;

struct Margins
{
    double left, right;
};

// Work in spread units for both localizers. The eigenvalue nearest
// each cut is the determinant of the shifted minor divided by the
// farther eigenvalue. This also avoids subtracting the upper root from 1.
Margins margins(const Centered& c, double v, double third)
{
    const double half = .5 * third / v;
    const double radius = std::hypot(half, std::sqrt(v));
    const double dx = std::scalbn(c.scale, c.raw_exponent);
    const auto margin = [&](double endpoint, double skew)
    {
        const double distance = endpoint / dx;
        const double minor = distance + 2 * skew - v / distance;
        return theta * endpoint * (minor / (distance + skew + radius));
    };
    return {margin(local_mean(c, 0), half), margin(c.complement.value, -half)};
}

struct CompactPath
{
    const Centered& c;
    const Primary& d;
    double limit;
    Margins initial_margins = margins(c, c.y[2].value, c.y[3].value);

    [[nodiscard]] PrimaryFit fit(double u) const
    {
        const auto v = c.y[2] * Value{1 - u}, third = evaluate(d[3], u);
        const auto m = margins(c, v.value, third.value);
        if (!(m.left > 0 && m.right > 0))
            return {};
        // Intersect the moving and initial margins before choosing the
        // diagonal. If a pin moves outward, the initial cut remains active.
        return clamped_three_kernels(c, local_mean(c, 0), v, third, evaluate(d[4], u), u * limit,
            std::max(m.left, initial_margins.left), std::max(m.right, initial_margins.right));
    }

    [[nodiscard]] double compact_width() const
    {
        const auto initial = fit(0);
        if (!interior_shoulders(initial, 0))
            return 0;

        const auto& v = d[2];
        const auto& third = d[3];
        const auto hankel = v * (d[4] - v * v) - third * third;
        const Polynomial s{Value{c.scale}}, t{scale_binary(Value{c.scale}, c.raw_exponent)};
        const auto linear_exit = [&](Value cut)
        {
            const Polynomial A{c.mean, -scale_binary(cut, -c.raw_exponent)}, B{c.complement, -cut};
            const auto lower = A * (A * v + s * third) - (s * v) * (s * v);
            const auto upper = B * (B * v - t * third) - (t * v) * (t * v);
            return std::min({first_nonpositive_width(A), first_nonpositive_width(B), first_nonpositive_width(lower),
                first_nonpositive_width(upper)});
        };
        // Require both margins themselves to clear one width, including
        // on the center branch. Testing the active shoulder alone can
        // create a disappearing infeasible pocket at a diagonal clamp.
        const double end =
            std::min({.85, first_nonpositive_width(hankel), linear_exit(Value{}), linear_exit(Value{limit / theta})});

        const double dx = t[0].value, mean = local_mean(c, 0);
        const double left = mean / dx, right = c.complement.value / dx;
        const double left_ceiling = (mean - initial_margins.left) / dx;
        const double right_ceiling = (c.complement.value - initial_margins.right) / dx;
        const auto cap = [&](double ceiling, double shoulder)
        { return std::min(ceiling, std::max(15 * std::sqrt(c.y[2].value), 2.5 * shoulder)); };
        const double left_cap = cap(left_ceiling, (mean - initial.means[0]) / dx);
        const double right_cap = cap(right_ceiling, (initial.means[2] - mean) / dx);

        // Enclose the moving margins, diagonal gap and both shoulder caps
        // on a whole interval. An endpoint-only bisection can skip a dip.
        // Search the nominal polynomials here. The selected rule must still
        // pass the propagated input-error and published binary64 checks.
        const auto inside = [&](double lo, double hi)
        {
            const double mid = std::midpoint(lo, hi);
            const Value u{mid, std::max(mid - lo, hi - mid)};
            const auto over = [&](const Polynomial& p)
            {
                Value result{p.back().value};
                for (std::size_t i = p.size() - 1; i-- > 0;)
                    result = result * u + Value{p[i].value};
                return result;
            };
            const auto variance = over(v), skew = over(third) / variance;
            const auto b2 = over(hankel) / (variance * variance);
            const auto half = Value{.5} * skew;
            const auto square = half * half + variance;
            if (square.sign() <= 0)
                return false;
            const double root = std::sqrt(square.value);
            const auto radius = rounded(root, square.error() / (root + std::sqrt(square.value - square.error())), 0);
            const auto side = [&](double distance, double ceiling, Value shift)
            {
                const auto a = Value{(1 - theta) * distance} + Value{theta} * (radius - shift);
                // min is 1-Lipschitz. Retain the full enclosure at a change of pin.
                return JacobiSide{
                    {std::min(a.value, ceiling), a.input_error, a.arithmetic_error}, Value{2} * shift, variance};
            };
            const auto l = side(left, left_ceiling, half), r = side(right, right_ceiling, -half);
            if (!l.positive() || !r.positive())
                return false;
            const auto lc = l.clearance(b2), rc = r.clearance(b2);
            if ((lc + rc).sign() <= 0)
                return false;

            // The diagonal is clamp(0, -lc, rc). The margin includes
            // equality, even when its own clearance is negative (pinned).
            // For a strictly tighter cut the Schur complement requires
            // c(D) >= max(0,-opposite). Certify strict interior there.
            const auto admissible =
                [&](double distance, double ceiling, Value slope, const JacobiSide& pin, Value opposite)
            {
                if (distance == ceiling || (Value{distance} - pin.distance).sign() > 0)
                    return true;
                const JacobiSide bound{Value{distance}, slope, variance};
                const auto clearance = bound.clearance(b2);
                return bound.positive() && clearance.sign() > 0 && (clearance + opposite).sign() > 0;
            };
            return admissible(left_cap, left_ceiling, skew, l, rc) &&
                   admissible(right_cap, right_ceiling, -skew, r, lc);
        };

        int budget = 4096;
        const auto first_exit = [&](auto& self, double lo, double hi) -> double
        {
            if (--budget < 0)
                return lo;
            if (inside(lo, hi))
                return hi;
            if (hi - lo <= 64 * roundoff * end)
                return lo;
            const double mid = std::midpoint(lo, hi);
            const double safe = self(self, lo, mid);
            return safe == mid ? self(self, mid, hi) : safe;
        };
        return first_exit(first_exit, 0., end);
    }

    [[nodiscard]] double tail_target(double floor, double compact, bool reflect) const
    {
        const double margin = reflect ? initial_margins.right : initial_margins.left;
        const double mean = reflect ? c.complement.value : local_mean(c, 0);
        const double fallback = std::clamp(.8 * margin / mean, floor, compact);
        const auto tail = [&](double x, double width)
        {
            using namespace boost::math::policies;
            using Binary64 = policy<promote_double<false>, overflow_error<ignore_error>, evaluation_error<ignore_error>,
                domain_error<ignore_error>>;
            return boost::math::ibeta(x / width, (1 - x) / width, .25 * margin, Binary64{});
        };
        const double reference = tail(mean, limit);
        // Fade to the shape-based target before binary64 CDF underflow.
        if (!(reference > 1e-290))
            return fallback;
        const auto probability = [&](double u)
        {
            const auto rule = fit(u);
            if (rule.size != 3 || !(rule.width > 0))
                return std::numeric_limits<double>::infinity();
            Sum sum;
            for (std::size_t j = 0; j < rule.size; ++j)
            {
                const double x = reflect ? 1 - rule.means[j] : rule.means[j];
                sum += rule.fractions[j] * tail(x, rule.width);
            }
            return sum.value();
        };
        double lo = floor, hi = compact;
        if (probability(hi) <= reference)
            lo = hi;
        else if (probability(lo) >= reference)
            hi = lo;
        for (int step = 0; step < 52 && lo < hi; ++step)
        {
            const double u = std::midpoint(lo, hi);
            const double value = probability(u);
            if (std::isnan(value))
                return fallback;
            (value < reference ? lo : hi) = u;
        }
        return std::lerp(fallback, std::midpoint(lo, hi), smoothstep((std::log10(reference) + 290) / 30));
    }

    [[nodiscard]] double anchored_width() const
    {
        const double compact = compact_width();
        const double floor = .001 * compact;
        if (!(floor * limit > 0))
            return {};
        // Exchange the two tail objectives smoothly near the midpoint.
        const double right = smoothstep((local_mean(c, 0) - .45) / .1);
        const double target = (right < 1 ? (1 - right) * tail_target(floor, compact, false) : 0) +
                              (right > 0 ? right * tail_target(floor, compact, true) : 0);
        const double cap = .85 * compact;
        return softmin_8(target, cap);
    }
};

EqmomSegmentInversion try_center_pinned(const EqmomPopulationSchema& schema, std::size_t r,
    std::span<const double> input, const Centered& c, const Primary& d, double limit)
{
    if (primary_support(c, c.y[2], c.y[3], true) != Rank::Positive || beta_joint_support(c) != Rank::Positive)
        return reject(NoAdmissibleWidth);

    // The search follows the nominal moment path. Input rounding cells
    // differ after reflection and must not move the target. Reapply their
    // full propagated bounds at the selected width before publication.
    auto nominal = c;
    nominal.mean = {c.mean.value};
    nominal.complement = {c.complement.value};
    nominal.y[2] = {c.y[2].value};
    auto polynomials = d;
    for (auto& row : polynomials)
        for (auto& term : row)
            term = {term.value};
    const double u = CompactPath{nominal, polynomials, limit}.anchored_width();
    const auto fit = CompactPath{c, d, limit}.fit(u);
    if (fit.width > 0 && interior_shoulders(fit, fit.width))
    {
        const auto candidate = certify_centered(schema, r, input, fit, ThreeKernels);
        if (candidate.valid())
            return candidate;
    }
    const auto atomic = clamped_three_kernels(c, input[1] / input[0], c.y[2], c.y[3], c.y[4], 0, 0, 0);
    return interior_shoulders(atomic, 0) ? certify_centered(schema, r, input, atomic, ThreeKernels)
                                         : reject(NoAdmissibleWidth);
}

struct Activation
{
    double phantom, edge;

    [[nodiscard]] double weight(double span_gain) const
    {
        // Measure the span advantage in standard deviations. Taper the
        // phantom contribution to zero at equal spans inside the safe
        // zone. An edge activation is independent of span. As P -> 1
        // the taper must vanish to exclude all unsafe partial mixtures.
        if (phantom == 1)
            return span_gain > 0 || edge > 0 ? 1 : 0;
        const double gain = std::hypot(std::max(0., span_gain), edge);
        const double guarded = phantom * smoothstep(gain / (1 - phantom));
        return 1 - (1 - guarded) * (1 - edge);
    }
};

Activation blend_weight(const EqmomSegmentInversion& result, JacobiDistances distances, double spread)
{
    const auto& a = result.components[0];
    const auto& b = result.components[1];
    const double ratio = std::min(a.weight, b.weight) / std::max(a.weight, b.weight);
    const double fraction = ratio / (1 + ratio);
    const double distance = distances.farthest / spread;
    const double eta = distances.clearance / a.width;
    const double far = smoothstep((distance - 6) / 6);
    const double rare = fraction <= 1e-4 ? 1 : fraction >= 1e-3 ? 0 : smoothstep(-3 - std::log10(fraction));
    // A smooth union saturates on either signal, including far primaries
    // whose count fraction is still in the interior of the rarity ramp.
    return {1 - (1 - far) * (1 - rare), smoothstep((2 - eta) / .5)};
}

PrimaryFit blend(const EqmomSegmentInversion& two, const EqmomSegmentInversion& three, double chi, double count)
{
    PrimaryFit fit{{}, {}, 5, two.components[0].width, three.components[0].width};
    for (std::size_t i = 0; i < fit.size; ++i)
    {
        const auto& component = i < 2 ? two.components[i] : three.components[i - 2];
        fit.means[i] = component.local_mean;
        fit.fractions[i] = (i < 2 ? 1 - chi : chi) * (component.weight / count);
    }
    return fit;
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

    const bool extended = supports_center_pinned_beta(schema.segments()[r], schema.closure_versions().inversion);
    JacobiDistances distances;
    bool saturated_boundary = false;
    const auto solve_width = [&](const Polynomial& d2, const Polynomial& d3, const Polynomial& d4,
                                 bool from_variance_limit) -> EqmomSegmentInversion
    {
        const auto closure = d2 * (d4 - d2 * d2) - d3 * d3;
        if (!std::ranges::all_of(closure, &Value::finite))
            return reject(IllConditioned);
        const auto slope = derivative(closure);
        const auto roots = isolate(closure, 4);
        auto accepted = reject(NoAdmissibleWidth);
        bool unresolved = false, touches_cut = false;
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
            if (extended && support == Rank::Boundary && variance.sign() > 0 && !touches_cut)
            {
                // A root bracket can straddle the cut itself. Only route
                // it to the saturated edge if the whole bracket excludes
                // support even one width inside both cuts. Never publish
                // this uncertain two-node fit or ignore competing roots.
                const Value minimum{from_variance_limit ? 1 - interval->hi : interval->lo};
                const auto left = linear_localizer(c.mean - minimum * limit, L, variance, third);
                const auto right = linear_localizer(
                    c.complement - minimum * local_limit, scale_binary(-L, c.raw_exponent), variance, third);
                if (left == Rank::Excluded || right == Rank::Excluded)
                {
                    touches_cut = true;
                    continue;
                }
            }
            if (support != Rank::Positive || variance.sign() <= 0)
            {
                unresolved = true;
                continue;
            }
            const double width = (from_variance_limit ? 1 - u : u) * local_limit.value;
            const auto fit = jacobi(c, variance.value, third.value, width, beta, extended ? &distances : nullptr);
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
        saturated_boundary = touches_cut && !unresolved && !accepted.valid();
        return unresolved || touches_cut ? reject(IllConditioned) : accepted;
    };

    // In v = 1 - u the primary variance is exactly y2*v. Form the closure
    // in this basis before multiplying its factors. Evaluating the expanded
    // closure in u near 1 loses that small factor and obscures resolved roots.
    auto result = solve_width(primary[2], primary[3], primary[4], false);
    if (result.status == IllConditioned && !saturated_boundary && beta &&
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
    if (extended && (result.status == TwoKernels || result.status == NoAdmissibleWidth || saturated_boundary))
    {
        const double spread = std::sqrt(y[2].value);
        const auto activation =
            result.status == TwoKernels ? blend_weight(result, distances, spread) : Activation{0, 1};
        if (activation.phantom > 0 || activation.edge > 0)
        {
            const auto three = try_center_pinned(schema, r, input, c, primary, local_limit.value);
            if (!three.valid())
                return result;
            if (activation.edge == 1)
                return three;
            const double two_span = result.components[1].local_mean - result.components[0].local_mean;
            const double three_span = three.components[2].local_mean - three.components[0].local_mean;
            const double chi =
                activation.weight((two_span - three_span) / std::scalbn(c.scale * spread, c.raw_exponent));
            if (chi > 0)
                return chi == 1 ? three : certificate(blend(result, three, chi, input[0]), BlendedKernels);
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
    if (r >= schema.segments().size() || schema.segment_is_cubic_beta1(r) || input.size() != 5 || !(input[0] > 0) ||
        !(input[1] > 0))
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
    if (schema.segment_is_cubic_beta1(r))
        return reject(InvalidInput);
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
    return mean > 0 && atom.valid() && std::ranges::all_of(atom.relative_moment_errors, within_atom_tolerance) ? atom
                                                                                                               : result;
}
} // namespace SimpleFluid::Reacting::eqmom_inversion_detail
