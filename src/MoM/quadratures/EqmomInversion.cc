#include "MoM/quadratures/EqmomMoments.hh"

#include "MoM/quadratures/details/EqmomCenteredInversion.hh"
#include "MoM/quadratures/details/EqmomCoordinateArithmetic.hh"
#include "MoM/quadratures/details/EqmomCubicBeta1.hh"
#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"
#include "utils/CompensatedSum.hh"

#include <cmath>
#include <functional>
#include <numeric>
#include <optional>

namespace SimpleFluid::Reacting
{
namespace
{
using eqmom_coordinate_detail::dyadic_fraction;
using eqmom_coordinate_detail::dyadic_scale;
using eqmom_coordinate_detail::EqmomSegmentCoordinate;
using enum EqmomInversionStatus;
using Block = std::array<double, 5>;
using Sum = detail::CompensatedSum<double>;
constexpr double epsilon = std::numeric_limits<double>::epsilon();
constexpr double rank_tolerance = 64 * epsilon;
constexpr double reconstruction_tolerance = 512 * epsilon;

struct Coordinates
{
    Block normalized{}, uncertainty{};
    int exponent = 0;
    double count = 0;
    std::array<double, 3> beta_localizer{};
};

using Fit = eqmom_inversion_detail::PrimaryFit;

[[nodiscard]] EqmomSegmentInversion rejected(EqmomInversionStatus status)
{
    EqmomSegmentInversion result;
    result.status = status;
    return result;
}

// Difference of products with the rounding error in the second product retained.
double difference_of_products(double a, double b, double c, double d)
{
    const double cd = c * d;
    return std::fma(a, b, -cd) + std::fma(-c, d, cd);
}

double scaled_ratio(double numerator, double denominator, int shift)
{
    int n_exp, d_exp;
    const double n = dyadic_fraction(numerator, &n_exp), d = dyadic_fraction(denominator, &d_exp);
    return dyadic_scale(n / d, n_exp - d_exp - shift);
}

Coordinates coordinates(std::span<const double> input)
{
    Coordinates result;
    result.count = input[0];
    // Choose the coordinate scale before dividing by the count. For large or
    // small masses, J_k/J_0 in the physical local basis can overflow or underflow.
    int exponent = std::numeric_limits<int>::min();
    const int count_exp = std::ilogb(input[0]);
    for (std::size_t k = 1; k < input.size(); ++k)
        if (input[k] > 0)
            exponent = std::max(exponent, (std::ilogb(input[k]) - count_exp) / static_cast<int>(k));
    if (exponent != std::numeric_limits<int>::min())
        result.exponent = exponent;
    result.normalized[0] = 1;
    const auto relative_input_roundoff = [](double value)
    { return std::isnormal(value) ? epsilon / 2 : (std::numeric_limits<double>::denorm_min() / value) / 2; };
    for (std::size_t k = 1; k < input.size(); ++k)
    {
        result.normalized[k] = scaled_ratio(input[k], input[0], static_cast<int>(k) * result.exponent);
        if (input[k] > 0)
            result.uncertainty[k] = result.normalized[k] *
                                    (epsilon + relative_input_roundoff(input[k]) + relative_input_roundoff(input[0]));
    }
    for (std::size_t k = 0; k + 2 < input.size(); ++k)
        result.beta_localizer[k] =
            scaled_ratio(input[k + 1] - input[k + 2], input[0], static_cast<int>(k + 1) * result.exponent);
    return result;
}

bool in_support(const EqmomPopulationSchema& schema, std::size_t r, double local, double mass, bool atomic)
{
    const auto& spec = schema.segments()[r];
    if (!std::isfinite(local) || !(mass > 0 && mass < spec.upper_mass_kg))
        return false;
    if (local > 0)
        return mass > spec.lower_mass_kg && (spec.kernel != EqmomKernelKind::Beta || local < 1);
    return atomic && local >= 0 && schema.segment_owns_lower(r) && mass == spec.lower_mass_kg;
}

template<EqmomKernelKind Kernel>
EqmomSegmentInversion certify(const EqmomPopulationSchema& schema, std::size_t r, const Coordinates& c,
    std::size_t orders, const Fit& fit, EqmomInversionStatus status)
{
    EqmomSegmentInversion result;
    const bool blended = status == BlendedKernels;
    if (blended && (fit.size != 5 || orders != 5 || !(fit.width > 0) ||
                       !eqmom_inversion_detail::supports_center_pinned_beta(
                           schema.segments()[r], schema.closure_versions().inversion)))
        return rejected(InvalidInput);

    const auto mapping = EqmomSegmentCoordinate{schema, r};
    const double expected_mass = mapping.segment_mass_kg(c.normalized, c.exponent);
    const int mass_units = expected_mass > 0 && std::isfinite(expected_mass) ? std::ilogb(expected_mass) : 0;
    double previous_abscissa = 0;
    Sum physical_mass;
    std::array<Sum, 5> sums;
    for (std::size_t i = 0; i < fit.size; ++i)
    {
        const double scaled_width = blended && i >= 2 ? fit.three_width : fit.width;
        const double width = dyadic_scale(scaled_width, c.exponent);
        if (!(width >= 0) || !std::isfinite(width) || (scaled_width > 0 && !(width > 0)))
            return rejected(IllConditioned);
        const double weight = c.count * fit.fractions[i];
        const double local = dyadic_scale(fit.means[i], c.exponent);
        if (!(weight > 0) || !std::isfinite(weight) || (fit.means[i] > 0 && !(local > 0)))
            return rejected(IllConditioned);
        const double abscissa = mapping.local_to_physical_mass_kg(local);
        if (!in_support(schema, r, local, abscissa, !(width > 0)))
            return rejected(SupportViolation);
        // Each Jacobi rule is ordered separately. Their supports may interlace.
        if (i > 0 && !(blended && i == 2) && !(abscissa > previous_abscissa))
            return rejected(IllConditioned);
        previous_abscissa = abscissa;

        const double fraction = weight / c.count;
        double contribution = fraction;
        double conditional = 1;
        Block conditional_moments{};
        const double z = dyadic_scale(local, -c.exponent), s = dyadic_scale(width, -c.exponent);
        for (std::size_t k = 0; k < orders; ++k)
        {
            sums[k] += contribution;
            conditional_moments[k] = conditional;
            const double order = static_cast<double>(k);
            double factor = std::fma(order, s, z);
            if constexpr (Kernel == EqmomKernelKind::Beta)
                factor /= std::fma(order, width, 1.0);
            contribution *= factor;
            conditional *= factor;
        }
        const double mean_kg =
            mapping.cubic() && width > 0 ? mapping.segment_mass_kg(conditional_moments, c.exponent) : abscissa;
        if (!std::isfinite(mean_kg) || !(mean_kg > 0))
            return rejected(ReconstructionFailure);
        result.components[i] = {weight, local, mean_kg, width};
        detail::binary64::append_scaled_product(physical_mass, fraction, mean_kg, -mass_units);
    }
    const double kg = dyadic_scale(expected_mass, -mass_units);
    if (!(std::isfinite(kg) && kg > 0) || !std::isfinite(physical_mass.value()))
        return rejected(ReconstructionFailure);
    result.relative_mass_error = std::abs(physical_mass.value() - kg) / kg;
    if (!(result.relative_mass_error <= reconstruction_tolerance))
        return rejected(ReconstructionFailure);

    for (std::size_t k = 0; k < orders; ++k)
    {
        const double actual = sums[k].value(), expected = c.normalized[k];
        const double scale = std::max(actual, expected);
        const double error = scale > 0 ? std::abs(actual - expected) / scale : 0;
        if (!std::isfinite(actual) || !(error <= reconstruction_tolerance))
            return rejected(ReconstructionFailure);
        result.relative_moment_errors[k] = error;
    }
    result.status = status;
    result.active_components = fit.size;
    return result;
}

enum class MatrixRank
{
    Invalid,
    Singular,
    Positive
};

MatrixRank psd_two(double diagonal0, double off_diagonal, double diagonal1)
{
    if (!std::isfinite(diagonal0) || !std::isfinite(diagonal1) || !std::isfinite(off_diagonal) || diagonal0 < 0 ||
        diagonal1 < 0)
        return MatrixRank::Invalid;
    if (!(diagonal0 > 0 && diagonal1 > 0))
        return std::abs(off_diagonal) > 0 ? MatrixRank::Invalid : MatrixRank::Singular;
    const double correlation = (std::abs(off_diagonal) / std::sqrt(std::max(diagonal0, diagonal1))) /
                               std::sqrt(std::min(diagonal0, diagonal1));
    if (correlation > 1 + rank_tolerance)
        return MatrixRank::Invalid;
    return correlation >= 1 - rank_tolerance ? MatrixRank::Singular : MatrixRank::Positive;
}

MatrixRank hankel_rank(const Block& m)
{
    const double d2 = std::sqrt(m[2]), d4 = std::sqrt(m[4]);
    const double a = m[1] / d2, b = m[2] / d4, c = (m[3] / std::max(d2, d4)) / std::min(d2, d4);
    const double v = std::fma(-a, a, 1.0), w = std::fma(-b, b, 1.0), cross = std::fma(-a, b, c);
    if (!std::isfinite(cross) || v < -rank_tolerance || w < -rank_tolerance)
        return MatrixRank::Invalid;
    // A null direction must also annihilate the cross term. In the roundoff
    // band the specific low-rank representation must pass the full forward check.
    if (v <= rank_tolerance || w <= rank_tolerance)
    {
        const double bound = std::sqrt((std::abs(v) + rank_tolerance) * (std::abs(w) + rank_tolerance));
        return std::abs(cross) <= bound ? MatrixRank::Singular : MatrixRank::Invalid;
    }
    return psd_two(v, cross, w);
}

double variance(const Block& m)
{
    return std::fma(-m[1], m[1], m[2]);
}

template<EqmomKernelKind Kernel>
EqmomSegmentInversion invert_one(
    const EqmomPopulationSchema& schema, std::size_t r, const Coordinates& c, std::size_t orders)
{
    const auto& m = c.normalized;
    if (!(m[1] > 0))
        return certify<Kernel>(schema, r, c, orders, {{0, 0}, {1, 0}, 1, 0}, EndpointDirac);
    const double v = variance(m);
    if (v < -rank_tolerance * m[2])
        return rejected(InconsistentRank);
    if (v <= rank_tolerance * m[2])
        return certify<Kernel>(schema, r, c, orders, {{m[1], 0}, {1, 0}, 1, 0}, Dirac);
    const double denominator = Kernel == EqmomKernelKind::Beta ? c.beta_localizer[0] : m[1];
    if (!(denominator > 0))
        return rejected(SupportViolation);
    const double width = v / denominator;
    if (!(width > 0) || !std::isfinite(width))
        return rejected(IllConditioned);
    return certify<Kernel>(schema, r, c, orders, {{m[1], 0}, {1, 0}, 1, width}, OneKernel);
}

// Recover the eigenvalues of the two-point symmetric Jacobi matrix. The
// determinant gives the small eigenvalue without subtracting the spectral gap.
Fit wheeler(const Block& m, double width)
{
    const double v = variance(m);
    if (!(v > rank_tolerance * m[2]))
        return {};
    const double mean = m[1];
    const double diagonal = (std::fma(-mean, std::fma(-mean, m[1], 2 * m[2]), m[3])) / v;
    const double half_difference = 0.5 * (diagonal - mean);
    const double high = 0.5 * (diagonal + mean) + std::hypot(half_difference, std::sqrt(v));
    const double determinant = difference_of_products(mean, m[3], m[2], m[2]) / v;
    const double low = determinant / high;
    if (!(high > mean && mean > low && std::isfinite(high) && std::isfinite(low)))
        return {};
    const double gap = high - low;
    // Positive weights from the first row of the normalized eigenvectors.
    const double right = (mean - low) / gap;
    const double left = (high - mean) / gap;
    return {{low, high}, {left, right}, 2, width};
}

template<EqmomKernelKind Kernel>
EqmomSegmentInversion certify_atomic(const EqmomPopulationSchema& schema, std::size_t r, const Coordinates& c)
{
    const auto& m = c.normalized;
    const double scale = dyadic_scale(1.0, c.exponent);
    if constexpr (Kernel == EqmomKernelKind::Beta)
    {
        // A two-atom measure with a node at y=1 has a singular (1-y)
        // localizer. Exclude an unresolved upper node as well.
        const auto rank =
            psd_two(std::fma(-scale, m[1], 1.0), std::fma(-scale, m[2], m[1]), std::fma(-scale, m[3], m[2]));
        if (rank != MatrixRank::Positive)
            return rejected(SupportViolation);
    }
    const auto fit = wheeler(m, 0);
    if (fit.size && fit.means[0] > 0)
    {
        const auto interior = certify<Kernel>(schema, r, c, 5, fit, AtomicPair);
        if (interior.valid())
            return interior;
    }
    if (psd_two(m[1], m[2], m[3]) == MatrixRank::Singular)
    {
        const double high = m[2] / m[1];
        const double right = m[1] / high;
        if (high > m[1] && right > 0 && right < 1)
        {
            const auto endpoint = certify<Kernel>(schema, r, c, 5, {{0, high}, {1 - right, right}, 2, 0}, AtomicPair);
            if (endpoint.valid() || endpoint.status == SupportViolation)
                return endpoint;
        }
    }
    return rejected(IllConditioned);
}

// Degree at most four in u=s/s_max. Isolating derivatives partitions [0,1]
// into monotone intervals, exposing both multiple crossings and tangencies.
using Polynomial = std::array<double, 5>;

Polynomial linear_combination(const Polynomial& a, double factor, const Polynomial& b)
{
    Polynomial result;
    for (std::size_t k = 0; k < result.size(); ++k)
        result[k] = std::fma(factor, b[k], a[k]);
    return result;
}

Polynomial times(const Polynomial& a, const Polynomial& b)
{
    Polynomial result;
    for (std::size_t k = 0; k < result.size(); ++k)
    {
        Sum convolution;
        for (std::size_t j = 0; j <= k; ++j)
        {
            const double term = a[j] * b[k - j];
            convolution += term;
            convolution += std::fma(a[j], b[k - j], -term);
        }
        result[k] = convolution.value();
    }
    return result;
}

double evaluate(const Polynomial& p, double u)
{
    return std::fma(u, std::fma(u, std::fma(u, std::fma(u, p[4], p[3]), p[2]), p[1]), p[0]);
}

Polynomial derivative(const Polynomial& p)
{
    return {p[1], 2 * p[2], 3 * p[3], 4 * p[4], 0};
}

double refine(const Polynomial& p, const Polynomial& dp, double a, double b)
{
    bool positive_left = evaluate(p, a) > 0;
    double x = std::midpoint(a, b);
    for (int iteration = 0; iteration < 160; ++iteration)
    {
        const double residual = evaluate(p, x);
        if (!(std::abs(residual) > 0))
            return x;
        if ((residual > 0) == positive_left)
            a = x;
        else
            b = x;
        const double mid = std::midpoint(a, b);
        if (!(mid > a && mid < b))
            return std::abs(evaluate(p, a)) < std::abs(evaluate(p, b)) ? a : b;
        const double gradient = evaluate(dp, x);
        const double trial = std::abs(gradient) > 0 ? x - residual / gradient : mid;
        const double guard = (b - a) / 16;
        x = trial > a + guard && trial < b - guard ? trial : mid;
    }
    return x;
}

struct Roots
{
    std::array<double, 15> values{};
    std::size_t size = 0;
};

Roots isolate(const Polynomial& p, std::size_t degree, Roots* extrema = nullptr)
{
    while (degree > 0 && !(std::abs(p[degree]) > 0))
        --degree;
    Roots roots;
    if (extrema && degree <= 1)
        *extrema = {};
    if (degree == 0)
        return roots;
    if (degree == 1)
    {
        const double root = -p[0] / p[1];
        if (root > 0 && root < 1)
            roots.values[roots.size++] = root;
        return roots;
    }
    const auto dp = derivative(p);
    const auto critical = isolate(dp, degree - 1);
    if (extrema)
        *extrema = critical;
    double left = 0;
    for (std::size_t i = 0; i <= critical.size; ++i)
    {
        const double right = i < critical.size ? critical.values[i] : 1;
        const double f_left = evaluate(p, left), f_right = evaluate(p, right);
        if ((f_left > 0 && f_right < 0) || (f_left < 0 && f_right > 0))
            roots.values[roots.size++] = refine(p, dp, left, right);
        if (i < critical.size)
        {
            Sum magnitude;
            double power = 1;
            for (double coefficient : p)
            {
                magnitude += std::abs(coefficient) * power;
                power *= right;
            }
            if (std::abs(f_right) <= 16 * epsilon * magnitude.value())
                roots.values[roots.size++] = right;
        }
        left = right;
    }
    return roots;
}

// Propagate input and arithmetic uncertainty through the coefficient
// construction. The nominal polynomial still uses FMA and compensated sums.
struct Enclosure
{
    double value = 0, error = 0;
};

Enclosure rounded(double value, double error)
{
    return {value, (error + epsilon * std::abs(value) + std::numeric_limits<double>::denorm_min()) * (1 + 8 * epsilon)};
}

Enclosure operator+(Enclosure a, Enclosure b)
{
    return rounded(a.value + b.value, a.error + b.error);
}

Enclosure operator*(Enclosure a, Enclosure b)
{
    return rounded(a.value * b.value, std::abs(a.value) * b.error + std::abs(b.value) * a.error + a.error * b.error);
}

Enclosure quotient(Enclosure a, Enclosure b)
{
    const double value = a.value / b.value;
    const double distance = std::abs(b.value) - b.error;
    return rounded(value,
        distance > 0 ? (a.error + std::abs(value) * b.error) / distance : std::numeric_limits<double>::infinity());
}

using EnclosedPolynomial = std::array<Enclosure, 5>;

EnclosedPolynomial linear_combination(const EnclosedPolynomial& a, Enclosure factor, const EnclosedPolynomial& b)
{
    EnclosedPolynomial result;
    for (std::size_t k = 0; k < result.size(); ++k)
        result[k] = a[k] + factor * b[k];
    return result;
}

EnclosedPolynomial times(const EnclosedPolynomial& a, const EnclosedPolynomial& b)
{
    EnclosedPolynomial result{};
    for (std::size_t k = 0; k < result.size(); ++k)
        for (std::size_t j = 0; j <= k; ++j)
            result[k] = result[k] + a[j] * b[k - j];
    return result;
}

template<class Scalar> using Coefficients = std::array<Scalar, 5>;

template<class Scalar>
std::array<Coefficients<Scalar>, 5> deconvolution(const Coefficients<Scalar>& m, Scalar width_limit, Scalar local_limit)
{
    using Poly = Coefficients<Scalar>;
    std::array<Poly, 5> b{};
    Poly denominator{Scalar{1}};
    const Poly s{Scalar{}, width_limit};
    const auto s2 = times(s, s);
    const auto s3 = times(s2, s);
    b[0][0] = Scalar{1};
    b[1][0] = m[1];
    denominator = times(denominator, Poly{Scalar{1}, local_limit});
    b[2] = linear_combination(linear_combination(Poly{}, m[2], denominator), Scalar{-1}, times(s, b[1]));
    denominator = times(denominator, Poly{Scalar{1}, Scalar{2} * local_limit});
    b[3] = linear_combination(
        linear_combination(linear_combination(Poly{}, m[3], denominator), Scalar{-3}, times(s, b[2])), Scalar{-2},
        times(s2, b[1]));
    denominator = times(denominator, Poly{Scalar{1}, Scalar{3} * local_limit});
    b[4] = linear_combination(linear_combination(linear_combination(linear_combination(Poly{}, m[4], denominator),
                                                     Scalar{-6}, times(s, b[3])),
                                  Scalar{-11}, times(s2, b[2])),
        Scalar{-6}, times(s3, b[1]));
    return b;
}

struct WidthErrors
{
    Polynomial closure;
    std::array<Polynomial, 5> primary;
};

template<EqmomKernelKind Kernel>
WidthErrors closure_coefficient_errors(const Coordinates& c, double nominal_width,
    const std::array<Polynomial, 5>& nominal_primary, const Polynomial& closure)
{
    EnclosedPolynomial m;
    for (std::size_t k = 0; k < m.size(); ++k)
        m[k] = {c.normalized[k], c.uncertainty[k]};
    const auto v0 = m[2] + Enclosure{-1} * (m[1] * m[1]);
    const double scale = dyadic_scale(1., c.exponent);
    Enclosure denominator = m[1];
    if constexpr (Kernel == EqmomKernelKind::Beta)
    {
        denominator = m[1] + Enclosure{-scale} * m[2];
        denominator.error += std::abs(denominator.value - c.beta_localizer[0]);
        denominator.value = c.beta_localizer[0];
    }
    auto width = quotient(v0, denominator);
    width.error += std::abs(width.value - nominal_width);
    width.value = nominal_width;
    const auto b = deconvolution(m, width, Kernel == EqmomKernelKind::Beta ? Enclosure{scale} * width : Enclosure{});
    const EnclosedPolynomial v{v0, Enclosure{-1} * v0};
    const auto cross = linear_combination(b[3], Enclosure{-1} * m[1], b[2]);
    const auto tail = linear_combination(b[4], Enclosure{-1}, times(b[2], b[2]));
    const auto enclosure = linear_combination(times(v, tail), Enclosure{-1}, times(cross, cross));
    WidthErrors errors{};
    for (std::size_t k = 0; k < closure.size(); ++k)
    {
        errors.closure[k] = enclosure[k].error + std::abs(enclosure[k].value - closure[k]);
        for (std::size_t order = 2; order < b.size(); ++order)
            errors.primary[order][k] = b[order][k].error + std::abs(b[order][k].value - nominal_primary[order][k]);
    }
    return errors;
}

double evaluation_error(const Polynomial& p, const Polynomial& errors, double u)
{
    Polynomial magnitude;
    std::ranges::transform(p, magnitude.begin(), [](double x) { return std::abs(x); });
    return evaluate(errors, u) + 8 * epsilon * evaluate(magnitude, u);
}

struct WidthInterval
{
    double lower, upper;
};

std::optional<WidthInterval> enclose_width_root(const Polynomial& p, const Polynomial& errors, double u)
{
    const auto slope = derivative(p);
    const double gradient = std::abs(evaluate(slope, u));
    if (!(gradient > 0))
        return {};
    const double radius = 2 * (evaluation_error(p, errors, u) + std::abs(evaluate(p, u))) / gradient;
    const double lo = std::nextafter(u - radius, 0.);
    const double hi = std::nextafter(u + radius, 1.);
    if (!(lo > 0 && hi < 1))
        return {};

    // A uniform Lipschitz bound on p' over [0,1] certifies a single
    // crossing in the interval even after perturbing the coefficients.
    const auto curvature = derivative(slope);
    Sum curvature_bound;
    for (double coefficient : curvature)
        curvature_bound += std::abs(coefficient);
    if (!(gradient > evaluation_error(slope, derivative(errors), hi) + radius * curvature_bound.value()))
        return {};
    const double left = evaluate(p, lo), right = evaluate(p, hi);
    if (!(std::abs(left) > evaluation_error(p, errors, lo) && std::abs(right) > evaluation_error(p, errors, hi) &&
            std::signbit(left) != std::signbit(right)))
        return {};
    return WidthInterval{lo, hi};
}

Enclosure evaluate_over_width(const Polynomial& p, const Polynomial& errors, double u, WidthInterval interval)
{
    auto slope_bound = derivative(p);
    for (double& value : slope_bound)
        value = std::abs(value);
    const double radius = std::max(u - interval.lower, interval.upper - u);
    return rounded(
        evaluate(p, u), evaluation_error(p, errors, interval.upper) + radius * evaluate(slope_bound, interval.upper));
}

enum class RootSupport
{
    Admissible,
    Excluded,
    Unresolved
};

RootSupport positive_localizer(Enclosure diagonal0, Enclosure off_diagonal, Enclosure diagonal1)
{
    const auto determinant = diagonal0 * diagonal1 + Enclosure{-1} * (off_diagonal * off_diagonal);
    if (diagonal0.value < -diagonal0.error || diagonal1.value < -diagonal1.error ||
        determinant.value < -determinant.error)
        return RootSupport::Excluded;
    if (diagonal0.value > diagonal0.error && diagonal1.value > diagonal1.error && determinant.value > determinant.error)
        return RootSupport::Admissible;
    return RootSupport::Unresolved;
}

template<EqmomKernelKind Kernel>
RootSupport support_over_width(const Coordinates& c, const std::array<Polynomial, 5>& primary,
    const WidthErrors& errors, double u, WidthInterval interval)
{
    const Enclosure m1{c.normalized[1], c.uncertainty[1]};
    const auto m2 = evaluate_over_width(primary[2], errors.primary[2], u, interval);
    const auto m3 = evaluate_over_width(primary[3], errors.primary[3], u, interval);
    const auto lower = positive_localizer(m1, m2, m3);
    if constexpr (Kernel == EqmomKernelKind::Beta)
    {
        const Enclosure scale{-dyadic_scale(1., c.exponent)};
        const auto upper = positive_localizer(Enclosure{1} + scale * m1, m1 + scale * m2, m2 + scale * m3);
        if (lower == RootSupport::Excluded || upper == RootSupport::Excluded)
            return RootSupport::Excluded;
        if (upper == RootSupport::Unresolved)
            return RootSupport::Unresolved;
    }
    return lower;
}

MatrixRank raw_hankel_rank(const Coordinates& c)
{
    const auto rank = hankel_rank(c.normalized);
    if (rank == MatrixRank::Singular)
        return rank;
    // The correlations in the raw Hankel test divide by Schur pivots.
    // For a close atomic pair this can amplify input rounding. Enclose the
    // determinant in the original normalized moments before classifying
    // the rank boundary. The candidate still needs the full forward test.
    std::array<Enclosure, 5> m;
    for (std::size_t k = 0; k < m.size(); ++k)
        m[k] = {c.normalized[k], c.uncertainty[k]};
    const auto v = m[2] + Enclosure{-1} * (m[1] * m[1]);
    const auto w = m[4] + Enclosure{-1} * (m[2] * m[2]);
    const auto xy = m[3] + Enclosure{-1} * (m[1] * m[2]);
    const auto det = v * w + Enclosure{-1} * (xy * xy);
    if (v.value > v.error && w.value > w.error && std::abs(det.value) <= det.error)
        return MatrixRank::Singular;
    return rank;
}

template<EqmomKernelKind Kernel>
EqmomSegmentInversion invert_two(const EqmomPopulationSchema& schema, std::size_t r, const Coordinates& c)
{
    const auto& m = c.normalized;
    const double input_variance = variance(m);
    if (!(m[1] > 0) || input_variance <= rank_tolerance * m[2])
    {
        if (m[1] > 0)
        {
            const auto first = Enclosure{m[1], c.uncertainty[1]};
            const auto second = Enclosure{m[2], c.uncertainty[2]};
            const auto bound = second + Enclosure{-1} * (first * first);
            if (input_variance > bound.error + std::abs(input_variance - bound.value))
                return rejected(IllConditioned);
        }
        return invert_one<Kernel>(schema, r, c, 5);
    }

    const auto hankel = raw_hankel_rank(c);
    if (hankel == MatrixRank::Invalid)
        return rejected(InconsistentRank);

    if constexpr (Kernel == EqmomKernelKind::Beta)
    {
        const auto& l = c.beta_localizer;
        const auto localizer = psd_two(l[0], l[1], l[2]);
        if (localizer == MatrixRank::Invalid || !(c.beta_localizer[0] > 0))
            return rejected(SupportViolation);
        if (localizer == MatrixRank::Singular && hankel != MatrixRank::Singular)
            return rejected(SupportViolation);
    }
    else
    {
        const auto shifted = psd_two(m[1], m[2], m[3]);
        if (shifted == MatrixRank::Invalid)
            return rejected(InconsistentRank);
        if (shifted == MatrixRank::Singular)
        {
            // When L_x is singular, its second row is m2/m1 times its
            // first row. The appended (m3,m4) column must share that range.
            const double predicted = eqmom_coordinate_detail::mass_product_ratio(m[2], m[3], 1., m[1]);
            if (!detail::binary64::close(m[4], predicted, rank_tolerance))
                return rejected(InconsistentRank);
            if (hankel != MatrixRank::Singular)
                return rejected(IllConditioned);
        }
    }
    if (hankel == MatrixRank::Singular)
    {
        const auto atomic = certify_atomic<Kernel>(schema, r, c);
        return atomic.valid() || atomic.status == SupportViolation ? atomic : rejected(IllConditioned);
    }

    // Prefer the certified lower-rank density. In particular, a Beta kernel
    // itself admits an equivalent mixture of two Betas with incremented
    // shape parameters. Width uniqueness applies at full component rank.
    const auto single = invert_one<Kernel>(schema, r, c, 5);
    if (single.valid())
        return single;
    const double width_limit = variance(m) / (Kernel == EqmomKernelKind::Beta ? c.beta_localizer[0] : m[1]);
    if (!std::isfinite(width_limit) || !(width_limit > 0))
        return rejected(IllConditioned);

    const double local_limit = Kernel == EqmomKernelKind::Beta ? dyadic_scale(width_limit, c.exponent) : 0;
    const auto b = deconvolution(m, width_limit, local_limit);
    const double variance_at_zero = variance(m);
    const Polynomial v{variance_at_zero, -variance_at_zero};
    auto cross = linear_combination(b[3], -m[1], b[2]);
    auto tail = linear_combination(b[4], -1, times(b[2], b[2]));
    // Evaluate the constant Schur-complement terms directly with FMA.
    cross[0] = std::fma(-m[1], m[2], m[3]);
    tail[0] = std::fma(-m[2], m[2], m[4]);
    auto closure = linear_combination(times(v, tail), -1, times(cross, cross));
    closure[0] = difference_of_products(v[0], tail[0], cross[0], cross[0]);
    if (!std::ranges::all_of(closure, [](double value) { return std::isfinite(value); }))
        return rejected(IllConditioned);

    // The unresolved-sign check uses the same stationary points that partition the width search.
    Roots extrema;
    const auto roots = isolate(closure, 4, &extrema);
    auto accepted = rejected(NoAdmissibleWidth);
    const auto errors = closure_coefficient_errors<Kernel>(c, width_limit, b, closure);
    if (!std::ranges::all_of(errors.closure, [](double value) { return std::isfinite(value); }))
        return rejected(IllConditioned);

    bool unresolved = false;
    std::optional<WidthInterval> accepted_interval;
    const auto unresolved_sign = [&](double u)
    { return std::abs(evaluate(closure, u)) <= evaluation_error(closure, errors.closure, u); };
    for (std::size_t i = 0; i < extrema.size; ++i)
        unresolved |= unresolved_sign(extrema.values[i]);
    // The rank-one and atomic endpoints have already had a forward test.
    unresolved |= unresolved_sign(0) || unresolved_sign(1);
    for (std::size_t i = 0; i < roots.size; ++i)
    {
        const double u = roots.values[i];
        if (!(u > 0 && u < 1))
            continue;
        const auto interval = enclose_width_root(closure, errors.closure, u);
        if (!interval)
        {
            unresolved = true;
            continue;
        }
        const auto support = support_over_width<Kernel>(c, b, errors, u, *interval);
        if (support != RootSupport::Admissible)
        {
            unresolved |= support == RootSupport::Unresolved;
            continue;
        }
        const Block moments{1, m[1], evaluate(b[2], u), evaluate(b[3], u), evaluate(b[4], u)};
        const auto fit = wheeler(moments, u * width_limit);
        if (!fit.size || !(fit.width > 0))
        {
            unresolved = true;
            continue;
        }
        const auto candidate = certify<Kernel>(schema, r, c, 5, fit, TwoKernels);
        if (!candidate.valid())
        {
            unresolved = true;
            continue;
        }
        if (accepted_interval)
        {
            if (accepted_interval->upper < interval->lower || interval->upper < accepted_interval->lower)
                return rejected(AmbiguousWidth);
            unresolved = true;
            continue;
        }
        accepted = candidate;
        accepted_interval = interval;
    }
    return unresolved ? rejected(IllConditioned) : accepted;
}

template<EqmomKernelKind Kernel, std::size_t Nodes>
EqmomSegmentInversion invert(const EqmomPopulationSchema& schema, std::size_t r, std::span<const double> input)
{
    if (input.size() != 2 * Nodes + 1 ||
        !std::ranges::all_of(input, [](double m) { return std::isfinite(m) && m >= 0; }))
        return rejected(InvalidInput);
    const bool occupied = input[0] > 0;
    const bool shifted = input[1] > 0;
    if (!occupied || !shifted)
    {
        if (std::ranges::any_of(input.subspan(1), [](double m) { return m > 0; }))
            return rejected(InconsistentRank);
        if (!occupied)
            return rejected(Empty);
    }
    if (shifted && std::ranges::any_of(input.subspan(2), [](double m) { return !(m > 0); }))
        return rejected(InconsistentRank);
    if constexpr (Kernel == EqmomKernelKind::Beta)
    {
        // A zero J_k-J_{k+1} with positive J_k implies excluded
        // upper-end weight, even in the rank-one roundoff band.
        if (shifted && std::adjacent_find(input.begin(), input.end(), std::less_equal{}) != input.end())
            return rejected(SupportViolation);
    }

    const auto c = coordinates(input);
    for (std::size_t k = 1; k < input.size(); ++k)
        if (!std::isfinite(c.normalized[k]) || (input[k] > 0 && !(c.normalized[k] > 0)))
            return rejected(IllConditioned);
    if (schema.closure_versions().inversion == EqmomInversionVersion::StrictCentered)
        return eqmom_inversion_detail::invert_centered(schema, r, input, c.exponent);
    if constexpr (Nodes == 1)
        return invert_one<Kernel>(schema, r, c, input.size());
    else
        return invert_two<Kernel>(schema, r, c);
}
} // namespace

EqmomSegmentInversion eqmom_inversion_detail::certify_centered(const EqmomPopulationSchema& schema, std::size_t r,
    std::span<const double> input, const PrimaryFit& fit, EqmomInversionStatus status)
{
    if (schema.segment_is_cubic_beta1(r))
        return rejected(InvalidInput);
    const auto c = coordinates(input);
    Fit scaled{
        {}, fit.fractions, fit.size, dyadic_scale(fit.width, -c.exponent), dyadic_scale(fit.three_width, -c.exponent)};
    if ((fit.width > 0 && !(scaled.width > 0)) || (fit.three_width > 0 && !(scaled.three_width > 0)))
        return rejected(IllConditioned);
    for (std::size_t i = 0; i < fit.size; ++i)
    {
        scaled.means[i] = dyadic_scale(fit.means[i], -c.exponent);
        if (fit.means[i] != 0 && scaled.means[i] == 0)
            return rejected(IllConditioned);
    }
    return schema.segments()[r].kernel == EqmomKernelKind::Beta
               ? certify<EqmomKernelKind::Beta>(schema, r, c, input.size(), scaled, status)
               : certify<EqmomKernelKind::ShiftedGamma>(schema, r, c, input.size(), scaled, status);
}

EqmomSegmentInversion invert_eqmom_segment(
    const EqmomPopulationSchema& schema, std::size_t r, std::span<const double> moments)
{
    if (r >= schema.segments().size())
        return rejected(InvalidInput);
    if (schema.segment_is_cubic_beta1(r))
        return eqmom_inversion_detail::invert_cubic_beta1(schema, r, moments);
    const auto& spec = schema.segments()[r];
    if (spec.kernel == EqmomKernelKind::Beta)
        return spec.primary_nodes == 1 ? invert<EqmomKernelKind::Beta, 1>(schema, r, moments)
                                       : invert<EqmomKernelKind::Beta, 2>(schema, r, moments);
    return spec.primary_nodes == 1 ? invert<EqmomKernelKind::ShiftedGamma, 1>(schema, r, moments)
                                   : invert<EqmomKernelKind::ShiftedGamma, 2>(schema, r, moments);
}

EqmomFamilyInversion invert_eqmom_moments(const EqmomPopulationSchema& schema, const EqmomExpandedMoments& expanded)
{
    EqmomFamilyInversion result;
    result.segments.reserve(schema.segments().size());
    const bool valid_width = expanded.moments.size() == schema.total_moment_width();
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
        result.segments.push_back(
            valid_width ? invert_eqmom_segment(schema, r, expanded.segment(schema, r)) : rejected(InvalidInput));
    return result;
}

} // namespace SimpleFluid::Reacting
