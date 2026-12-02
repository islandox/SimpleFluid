#include "equations/EqmomMoments.hh"

#include "equations/details/EqmomSegmentCoordinate.hh"
#include "utils/CompensatedSum.hh"

#include <cmath>
#include <functional>
#include <numeric>

namespace SimpleFluid::Reacting
{
namespace
{
using enum EqmomInversionStatus;
using Block = std::array<double, 5>;
using eqmom_coordinate_detail::EqmomSegmentCoordinate;
using Sum = detail::CompensatedSum<double>;
constexpr double epsilon = std::numeric_limits<double>::epsilon();
constexpr double rank_tolerance = 64 * epsilon;
constexpr double reconstruction_tolerance = 512 * epsilon;
// Relative root resolution and separation in the computed closure polynomial.
// Rounding in the input moments can further limit the recovered width's accuracy.
constexpr double width_resolution = 1e-7;

struct Coordinates
{
    Block normalized{};
    int exponent = 0;
    double count = 0;
    std::array<double, 3> beta_localizer{};
};

struct Fit
{
    std::array<double, 2> means{}, fractions{};
    std::size_t size = 0;
    double width = 0; // Same binary exponent as the normalized means.
};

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
    const double n = std::frexp(numerator, &n_exp), d = std::frexp(denominator, &d_exp);
    return std::scalbn(n / d, n_exp - d_exp - shift);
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
    for (std::size_t k = 1; k < input.size(); ++k)
        result.normalized[k] = scaled_ratio(input[k], input[0], static_cast<int>(k) * result.exponent);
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
    const double width = std::scalbn(fit.width, c.exponent);
    if (!std::isfinite(width) || (fit.width > 0 && !(width > 0)))
        return rejected(IllConditioned);

    std::array<Sum, 5> sums;
    for (std::size_t i = 0; i < fit.size; ++i)
    {
        const double weight = c.count * fit.fractions[i];
        const double local = std::scalbn(fit.means[i], c.exponent);
        if (!(weight > 0) || !std::isfinite(weight) || (fit.means[i] > 0 && !(local > 0)))
            return rejected(IllConditioned);
        const double mass = EqmomSegmentCoordinate{schema, r}.local_to_physical_mass_kg(local);
        if (!in_support(schema, r, local, mass, !(width > 0)))
            return rejected(SupportViolation);
        if (i > 0 && !(mass > result.components[i - 1].physical_mean_kg))
            return rejected(IllConditioned);
        result.components[i] = {weight, local, mass, width};

        double contribution = weight / c.count;
        const double z = std::scalbn(local, -c.exponent), s = std::scalbn(width, -c.exponent);
        for (std::size_t k = 0; k < orders; ++k)
        {
            sums[k] += contribution;
            const double order = static_cast<double>(k);
            double factor = std::fma(order, s, z);
            if constexpr (Kernel == EqmomKernelKind::Beta)
                factor /= std::fma(order, width, 1.0);
            contribution *= factor;
        }
    }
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
    const double scale = std::scalbn(1.0, c.exponent);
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

Roots isolate(const Polynomial& p, std::size_t degree)
{
    while (degree > 0 && !(std::abs(p[degree]) > 0))
        --degree;
    Roots roots;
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

template<EqmomKernelKind Kernel> std::array<Polynomial, 5> deconvolution(const Coordinates& c, double width_limit)
{
    std::array<Polynomial, 5> b{};
    Polynomial denominator{1};
    const double local_limit = Kernel == EqmomKernelKind::Beta ? std::scalbn(width_limit, c.exponent) : 0;
    const Polynomial s{0, width_limit};
    const Polynomial s2 = times(s, s);
    const Polynomial s3 = times(s2, s);
    b[0][0] = 1;
    b[1][0] = c.normalized[1];
    denominator = times(denominator, {1, local_limit});
    b[2] = linear_combination(linear_combination({}, c.normalized[2], denominator), -1, times(s, b[1]));
    denominator = times(denominator, {1, 2 * local_limit});
    b[3] =
        linear_combination(linear_combination(linear_combination({}, c.normalized[3], denominator), -3, times(s, b[2])),
            -2, times(s2, b[1]));
    denominator = times(denominator, {1, 3 * local_limit});
    b[4] = linear_combination(
        linear_combination(linear_combination(linear_combination({}, c.normalized[4], denominator), -6, times(s, b[3])),
            -11, times(s2, b[2])),
        -6, times(s3, b[1]));
    return b;
}

template<EqmomKernelKind Kernel>
EqmomSegmentInversion invert_two(const EqmomPopulationSchema& schema, std::size_t r, const Coordinates& c)
{
    const auto& m = c.normalized;
    if (!(m[1] > 0) || variance(m) <= rank_tolerance * m[2])
        return invert_one<Kernel>(schema, r, c, 5);

    const auto hankel = hankel_rank(m);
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
        if (shifted == MatrixRank::Invalid || (shifted == MatrixRank::Singular && hankel != MatrixRank::Singular))
            return rejected(InconsistentRank);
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

    const auto b = deconvolution<Kernel>(c, width_limit);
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

    const auto roots = isolate(closure, 4);
    auto accepted = rejected(NoAdmissibleWidth);
    double accepted_u = 1;
    const auto slope = derivative(closure);
    bool unresolved = false;
    for (std::size_t i = 0; i < roots.size; ++i)
    {
        const double u = roots.values[i];
        if (!(u > 0 && u < 1))
            continue;
        Block moments{1, m[1], evaluate(b[2], u), evaluate(b[3], u), evaluate(b[4], u)};
        const auto fit = wheeler(moments, u * width_limit);
        if (!fit.size || !(fit.width > 0))
            continue;
        const auto candidate = certify<Kernel>(schema, r, c, 5, fit, TwoKernels);
        if (!candidate.valid())
            continue;
        Sum magnitude;
        double power = 1;
        for (const double coefficient : closure)
        {
            magnitude += std::abs(coefficient) * power;
            power *= u;
        }
        const double derivative_at_root = std::abs(evaluate(slope, u));
        if (!(derivative_at_root > 0) || 32 * epsilon * magnitude.value() > width_resolution * (derivative_at_root * u))
        {
            unresolved = true;
            continue;
        }
        if (accepted.valid() && std::abs(u - accepted_u) > width_resolution * std::max(u, accepted_u))
            return rejected(AmbiguousWidth);
        accepted = candidate;
        accepted_u = u;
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
    if constexpr (Nodes == 1)
        return invert_one<Kernel>(schema, r, c, input.size());
    else
        return invert_two<Kernel>(schema, r, c);
}
} // namespace

EqmomSegmentInversion invert_eqmom_segment(
    const EqmomPopulationSchema& schema, std::size_t r, std::span<const double> moments)
{
    if (r >= schema.segments().size())
        return rejected(InvalidInput);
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
