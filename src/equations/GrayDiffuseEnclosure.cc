#include "equations/GrayDiffuseEnclosure.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <Teuchos_LAPACK.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace SimpleFluid
{
namespace
{
constexpr real_t sigma = 5.670374419e-8;
constexpr real_t tolerance = 1.0e-10;
real_t checked(real_t value)
{
    if (!std::isfinite(value))
        throw std::overflow_error("Gray diffuse enclosure produced a non-finite value.");
    return value;
}
void positive(real_t value)
{
    if (!std::isfinite(value) || value <= 0.0)
        throw std::invalid_argument("Gray diffuse enclosure requires positive finite areas and emissivities.");
}
} // namespace

GrayDiffuseEnclosure::GrayDiffuseEnclosure(std::vector<real_t> areas,
    std::vector<real_t> exchange_areas, std::vector<real_t> emissivities)
    : areas_(std::move(areas)), exchange_(std::move(exchange_areas)), emissivities_(std::move(emissivities))
{
    const auto count = size();
    if (count == 0 || count > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        count > std::numeric_limits<std::size_t>::max() / count ||
        exchange_.size() != count * count || emissivities_.size() != count)
        throw std::invalid_argument("Gray diffuse enclosure requires nonempty, matching patch and matrix sizes.");
    for (std::size_t i = 0; i < count; ++i)
    {
        positive(areas_[i]);
        positive(emissivities_[i]);
        if (emissivities_[i] > 1.0)
            throw std::invalid_argument("Gray diffuse enclosure emissivity exceeds one.");
    }
    for (std::size_t i = 0; i < count; ++i)
        for (std::size_t j = i; j < count; ++j)
        {
            const auto a = exchange_[i * count + j], b = exchange_[j * count + i];
            if (!std::isfinite(a) || !std::isfinite(b) || a < 0.0 || b < 0.0)
                throw std::invalid_argument("Gray diffuse enclosure exchange areas must be finite and nonnegative.");
            // Relative to the exchange itself: zero entries cannot hide a finite asymmetric entry.
            if (std::abs(a - b) > tolerance * std::max(a, b))
                throw std::invalid_argument("Gray diffuse enclosure exchange areas violate reciprocity.");
            exchange_[i * count + j] = exchange_[j * count + i] = std::midpoint(a, b);
        }
    matrix_.resize(count * count);
    real_t norm = 0.0;
    for (std::size_t i = 0; i < count; ++i)
    {
        detail::CompensatedSum<double> row;
        const int scale = -std::ilogb(areas_[i]);
        for (std::size_t j = 0; j < count; ++j)
        {
            row += std::scalbn(exchange_[i * count + j], scale);
            matrix_[j * count + i] =
                std::fma(emissivities_[i] - 1, exchange_[i * count + j] / areas_[i], i == j ? 1. : 0.);
        }
        const double scaled_area = std::scalbn(areas_[i], scale);
        row += -scaled_area;
        if (!std::isfinite(row.value()) || std::abs(row.value()) > tolerance * scaled_area)
            throw std::invalid_argument("Gray diffuse enclosure exchange areas do not close each row.");
    }
    for (std::size_t j = 0; j < count; ++j)
    {
        detail::CompensatedSum<double> column;
        for (std::size_t i = 0; i < count; ++i)
            column += std::abs(matrix_[j * count + i]);
        norm = std::max(norm, column.value());
    }
    lu_ = matrix_;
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
        const double diagonal = std::abs(matrix_[i * count + i]);
        dominance += diagonal;
        magnitude += diagonal;
        for (std::size_t j = 0; j < count; ++j)
            if (i != j)
            {
                const double off_diagonal = std::abs(matrix_[j * count + i]);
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
    if (!std::isfinite(reciprocal_condition_) ||
        reciprocal_condition_ <= threshold)
        throw std::domain_error("Gray diffuse enclosure is numerically singular.");
}

real_t GrayDiffuseEnclosure::blackbody_delta(real_t temperature, real_t reference_temperature)
{
    positive(temperature);
    positive(reference_temperature);
    return checked(sigma * (temperature - reference_temperature) * (temperature + reference_temperature) *
        (temperature * temperature + reference_temperature * reference_temperature));
}

GrayDiffuseEnclosureResult GrayDiffuseEnclosure::evaluate(std::span<const real_t> emission,
    real_t reference_blackbody) const
{
    if (emission.size() != size() || !std::isfinite(reference_blackbody) || reference_blackbody < 0.0)
        throw std::invalid_argument("Gray diffuse enclosure requires matching emission size and finite nonnegative reference.");
    const auto count = size();
    GrayDiffuseEnclosureResult result;
    result.radiosity_delta.resize(count);
    std::vector<real_t> rhs(count);
    for (std::size_t i = 0; i < count; ++i)
    {
        if (!std::isfinite(emission[i]) || checked(reference_blackbody + emission[i]) < 0.0)
            throw std::invalid_argument("Gray diffuse enclosure requires finite nonnegative absolute emission.");
        rhs[i] = checked(emissivities_[i] * emission[i]);
    }
    result.radiosity_delta = rhs;
    const int n = static_cast<int>(count);
    const Teuchos::LAPACK<int, real_t> lapack;
    int info = 0;
    lapack.GETRS('N', n, 1, lu_.data(), n, pivots_.data(), result.radiosity_delta.data(), n, &info);
    if (info != 0)
        throw std::runtime_error("Gray diffuse enclosure LAPACK radiosity solve failed.");
    result.irradiation_delta.assign(count, 0.0);
    result.outward_heat_rate.assign(count, 0.0);
    result.radiosity.resize(count);
    result.irradiation.resize(count);
    real_t scale = 0.0;
    for (std::size_t i = 0; i < count; ++i)
    {
        detail::CompensatedSum<double> residual, irradiation, row_scale;
        residual += -rhs[i];
        row_scale += std::abs(rhs[i]);
        for (std::size_t j = 0; j < count; ++j)
        {
            const auto radiosity = checked(result.radiosity_delta[j]);
            const auto coefficient = matrix_[j * count + i];
            detail::binary64::append_product(irradiation, exchange_[i * count + j] / areas_[i], radiosity);
            detail::binary64::append_product(residual, coefficient, radiosity);
            detail::binary64::append_product(row_scale, std::abs(coefficient), std::abs(radiosity));
        }
        result.irradiation_delta[i] = checked(irradiation.value());
        result.radiosity[i] = checked(reference_blackbody + result.radiosity_delta[i]);
        result.irradiation[i] = checked(reference_blackbody + result.irradiation_delta[i]);
        result.equation_residual = std::max(result.equation_residual, checked(std::abs(residual.value())));
        scale = std::max(scale, checked(row_scale.value()));
    }
    if (result.equation_residual > 256.0 * std::numeric_limits<real_t>::epsilon() * scale)
        throw std::runtime_error("Gray diffuse enclosure radiosity equation residual is too large.");
    std::vector<detail::CompensatedSum<double>> heat_rate(count);
    for (std::size_t i = 0; i < count; ++i)
        for (auto j = i + 1; j < count; ++j)
        {
            const double area = exchange_[i * count + j];
            const double difference = result.radiosity_delta[i] - result.radiosity_delta[j];
            detail::binary64::append_product(heat_rate[i], area, difference);
            detail::binary64::append_product(heat_rate[j], -area, difference);
        }
    for (std::size_t i = 0; i < count; ++i)
        result.outward_heat_rate[i] = checked(heat_rate[i].value());
    return result;
}
} // namespace SimpleFluid
