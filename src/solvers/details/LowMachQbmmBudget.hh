#pragma once

#include "utils/CompensatedSum.hh"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace SimpleFluid::Reacting::qbmm_detail
{
inline double budget_error(double difference, double scale, double tolerance = 1.)
{
    if (difference == 0 && std::isfinite(scale))
        return 0;
    if (!(scale > 0) || !std::isfinite(scale) || !std::isfinite(difference))
        return std::numeric_limits<double>::infinity();
    return std::abs(difference) / scale / tolerance;
}

// Each channel may have a subnormal stock or an overflowing gross sum. Keep
// both local operands in the same binary unit and use the largest unit across
// owners before reduction. Terms are signed contributions to the imbalance.
struct StockBudget
{
    detail::CompensatedSum<double> change, magnitude;
    double unit = 0;

    void add(std::initializer_list<double> terms)
    {
        double largest = 0;
        for (const double value : terms)
        {
            if (!std::isfinite(value))
                throw std::invalid_argument("QBMM budget operand is nonfinite.");
            largest = std::max(largest, std::abs(value));
        }
        if (largest == 0)
            return;
        if (largest >= unit * 2 || unit == 0)
        {
            const double next = std::scalbn(1., std::ilogb(largest));
            if (unit != 0)
                for (auto* sum : {&change, &magnitude})
                {
                    const auto parts = sum->components();
                    *sum = {};
                    for (const double part : parts)
                        *sum += part * (unit / next);
                }
            unit = next;
        }
        for (const double value : terms)
        {
            const double scaled = value / unit;
            change += scaled;
            magnitude += std::abs(scaled);
        }
    }
};
} // namespace SimpleFluid::Reacting::qbmm_detail
