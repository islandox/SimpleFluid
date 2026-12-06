#include "solvers/GrayDiffuseEnclosureDriver.hh"
#include "utils/CompensatedSum.hh"

#include <Teuchos_LAPACK.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace SimpleFluid
{
namespace
{
real_t checked(real_t value)
{
    if (!std::isfinite(value))
        throw std::overflow_error("Gray diffuse enclosure produced a non-finite value.");
    return value;
}
} // namespace

GrayDiffuseEnclosureDriver::GrayDiffuseEnclosureDriver(std::vector<real_t> areas,
    std::vector<real_t> exchange_areas, std::vector<real_t> emissivities)
    : equation_(std::move(areas), std::move(exchange_areas), std::move(emissivities))
{
    const auto count = size();
    const auto matrix = equation_.matrix();
    real_t norm = 0.0;
    for (std::size_t j = 0; j < count; ++j)
    {
        detail::CompensatedSum<double> column;
        for (std::size_t i = 0; i < count; ++i)
            column += std::abs(matrix[j * count + i]);
        norm = std::max(norm, column.value());
    }
    lu_.assign(matrix.begin(), matrix.end());
    pivots_.resize(count);
    const int n = static_cast<int>(count);
    const Teuchos::LAPACK<int, real_t> lapack;
    int info = 0;
    lapack.GETRF(n, n, lu_.data(), n, pivots_.data(), &info);
    if (info != 0)
        throw std::domain_error("Gray diffuse enclosure LAPACK factorization failed or is singular.");
    // Strict row diagonal dominance bounds ||A^-1||inf by 1/min(delta).
    // Therefore ||A^-1||1 <= n/min(delta). Use a conservative roundoff
    // allowance before screening; uncertain/reflective cases retain the
    // previous inverse-column metric and its unchanged rejection threshold.
    const auto epsilon = std::numeric_limits<real_t>::epsilon();
    const double roundoff = 64.0 * epsilon * count * count;
    double minimum_delta = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < count; ++i)
    {
        detail::CompensatedSum<double> dominance, magnitude;
        const double diagonal = std::abs(matrix[i * count + i]);
        dominance += diagonal;
        magnitude += diagonal;
        for (std::size_t j = 0; j < count; ++j)
            if (i != j)
            {
                const double off_diagonal = std::abs(matrix[j * count + i]);
                dominance += -off_diagonal;
                magnitude += off_diagonal;
            }
        dominance += -roundoff * magnitude.value();
        minimum_delta = std::min(minimum_delta, dominance.value());
    }
    const double norm_upper = norm * (1 + roundoff);
    const auto threshold = 64.0 * epsilon;
    bool condition_is_estimate = false;
    const auto reciprocal_lower_bound = minimum_delta / (count * norm_upper);
    if (minimum_delta > 0. && std::isfinite(reciprocal_lower_bound) && reciprocal_lower_bound > threshold)
    {
        std::vector<real_t> work(4 * count);
        std::vector<int> integer_work(count);
        lapack.GECON('1', n, lu_.data(), n, norm, &reciprocal_condition_, work.data(), integer_work.data(), &info);
        condition_is_estimate = info == 0 && std::isfinite(reciprocal_condition_) && reciprocal_condition_ > threshold;
    }
    if (!condition_is_estimate)
    {
        std::vector<real_t> column(count);
        real_t inverse_norm = 0.0;
        for (std::size_t j = 0; j < count; ++j)
        {
            std::fill(column.begin(), column.end(), 0.0);
            column[j] = 1.0;
            lapack.GETRS('N', n, 1, lu_.data(), n, pivots_.data(), column.data(), n, &info);
            if (info != 0)
                throw std::runtime_error("Gray diffuse enclosure LAPACK condition solve failed.");
            detail::CompensatedSum<double> sum;
            for (const auto value : column)
                sum += std::abs(checked(value));
            inverse_norm = std::max(inverse_norm, checked(sum.value()));
        }
        reciprocal_condition_ = 1.0 / (norm * inverse_norm);
    }
    if (!std::isfinite(reciprocal_condition_) || reciprocal_condition_ <= threshold)
        throw std::domain_error("Gray diffuse enclosure is numerically singular.");
}

GrayDiffuseEnclosureResult GrayDiffuseEnclosureDriver::evaluate(std::span<const real_t> emission,
    real_t reference_blackbody) const
{
    const auto rhs = equation_.make_rhs(emission, reference_blackbody);
    auto radiosity_delta = rhs;
    const auto count = size();
    const int n = static_cast<int>(count);
    const Teuchos::LAPACK<int, real_t> lapack;
    int info = 0;
    lapack.GETRS('N', n, 1, lu_.data(), n, pivots_.data(), radiosity_delta.data(), n, &info);
    if (info != 0)
        throw std::runtime_error("Gray diffuse enclosure LAPACK radiosity solve failed.");
    return equation_.evaluate_radiosity(rhs, std::move(radiosity_delta), reference_blackbody);
}
} // namespace SimpleFluid
