/** @file EqmomGaussianRule.hh
 * @brief Private binary64 recurrence and eigensolver for EQMOM Gaussian rules.
 */
#pragma once

#include "utils/export_helper.hh"

#include <algorithm>
#include <cmath>
#include <limits>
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

/** Form the shifted Jacobi recurrence for a Beta law parameterized by mean and inverse precision. */
SIMPLEFLUID_EQUATIONS_LOCAL inline JacobiMatrix shifted_beta_jacobi(std::size_t order, double mean, double width)
{
    JacobiMatrix matrix{std::vector<double>(order), std::vector<double>(order), 1.0};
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
    return matrix;
}

/** Implicit QL on the symmetric tridiagonal, applying each rotation to e_0. */
SIMPLEFLUID_EQUATIONS_LOCAL inline std::vector<double> first_eigenvector_components(JacobiMatrix& matrix)
{
    constexpr double epsilon = std::numeric_limits<double>::epsilon();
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

} // namespace SimpleFluid::Reacting::eqmom_quadrature_detail
