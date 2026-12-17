/** @file EqmomGaussianRule.hh
 * @brief Private binary64 recurrence and eigensolver for EQMOM Gaussian rules.
 */
#pragma once

#include "utils/export_helper.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace SimpleFluid::Reacting::eqmom_quadrature_detail
{
/** Symmetric tridiagonal in scaled coordinates, with one spare off-diagonal slot for QL. */
struct JacobiMatrix
{
    std::vector<double> diagonal;
    std::vector<double> off_diagonal;
    double scale;
};

/** Form the shifted Jacobi recurrence using both represented mean fractions. */
SIMPLEFLUID_EQUATIONS_LOCAL inline void shifted_jacobi(
    std::span<double> diagonal, std::span<double> off_diagonal, double mean, double complement, double width) noexcept
{
    // Use the shifted Jacobi recurrence in y, with alpha = mean / width and
    // beta = complement / width. Each ratio uses the same scale on both
    // sides, so neither shape parameter nor the beta normalizer is needed.
    // At n = 0, cancel alpha + beta - 1 analytically. At n = 1,
    // cancel alpha + beta in C_1; both cancellations also cover precision 1.
    const double precision = width > 1 ? 1 / width : 1;
    const double index_scale = std::min(width, 1.0);
    const double alpha = mean * precision;
    const double beta = complement * precision;
    double previous_a = mean;
    diagonal[0] = mean;
    for (std::size_t n = 1; n < diagonal.size(); ++n)
    {
        const double index = static_cast<double>(n);
        const double denominator = std::fma(2 * index, index_scale, precision);
        const double middle = std::fma(2 * index - 1, index_scale, precision);
        const double a = (std::fma(index, index_scale, alpha) / denominator) *
                         (std::fma(index - 1, index_scale, precision) / middle);
        const double c_first = (index * index_scale) / middle;
        const double c_second =
            n == 1 ? complement
                   : std::fma(index - 1, index_scale, beta) / std::fma(2 * index - 2, index_scale, precision);
        diagonal[n] = std::fma(c_first, c_second, a);
        off_diagonal[n - 1] = std::sqrt(previous_a) * std::sqrt(c_first) * std::sqrt(c_second);
        previous_a = a;
    }
}

/** Form the shifted Jacobi recurrence for a Beta law parameterized by mean and inverse precision. */
SIMPLEFLUID_EQUATIONS_LOCAL inline JacobiMatrix shifted_beta_jacobi(std::size_t order, double mean, double width)
{
    JacobiMatrix matrix{std::vector<double>(order), std::vector<double>(order), 1.0};
    shifted_jacobi(matrix.diagonal, matrix.off_diagonal, mean, 1 - mean, width);
    return matrix;
}

/** Form the generalized Laguerre recurrence and return the local-coordinate scale. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL inline double scaled_laguerre(
    std::span<double> diagonal, std::span<double> off_diagonal, double mean, double width) noexcept
{
    // Scale the diagonal mean + 2*n*width and squared off-diagonal
    // n*width*(mean + (n-1)*width) without forming the Gamma shape or
    // rounding the potentially overflowing or underflowing square.
    const double scale = std::max(mean, width);
    const double scaled_mean = mean / scale;
    const double scaled_width = width / scale;
    diagonal[0] = scaled_mean;
    for (std::size_t n = 1; n < diagonal.size(); ++n)
    {
        const double index = static_cast<double>(n);
        diagonal[n] = std::fma(2 * index, scaled_width, scaled_mean);
        off_diagonal[n - 1] =
            std::sqrt(index * scaled_width) * std::sqrt(std::fma(index - 1, scaled_width, scaled_mean));
    }
    return scale;
}

/** Implicit QL on the symmetric tridiagonal, applying each rotation to e_0.
 * All spans have the rule order, with a spare entry at the end of e.
 */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL inline bool first_eigenvector_components(
    std::span<double> d, std::span<double> e, std::span<double> first) noexcept
{
    constexpr double epsilon = std::numeric_limits<double>::epsilon();
    const auto size = d.size();
    std::ranges::fill(first, 0.0);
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
                return false;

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
    return true;
}

SIMPLEFLUID_EQUATIONS_LOCAL inline std::vector<double> first_eigenvector_components(JacobiMatrix& matrix)
{
    std::vector<double> first(matrix.diagonal.size());
    if (!first_eigenvector_components(matrix.diagonal, matrix.off_diagonal, first))
        throw std::invalid_argument("EQMOM secondary quadrature did not converge.");
    return first;
}

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL inline double gaussian_weight(
    double amplitude, double weight_mantissa, int weight_exponent) noexcept
{
    // Keep both products in the normal range before rounding a subnormal weight.
    int amplitude_exponent = 0;
    const double amplitude_mantissa = std::frexp(std::abs(amplitude), &amplitude_exponent);
    return std::scalbn(
        weight_mantissa * amplitude_mantissa * amplitude_mantissa, weight_exponent + 2 * amplitude_exponent);
}

} // namespace SimpleFluid::Reacting::eqmom_quadrature_detail
