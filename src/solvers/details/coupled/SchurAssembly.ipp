/** @file SchurAssembly.ipp
 * @brief Account for each streamed product until its component has been accumulated.
 */
#pragma once

#include <algorithm>

namespace SimpleFluid::detail
{

inline ScopedCoupledProduct::ScopedCoupledProduct(CoupledPressureVelocityCacheStatistics* statistics)
    : d_statistics(statistics)
{
    if (d_statistics)
    {
        ++d_statistics->streamed_products_live;
        d_statistics->streamed_product_peak =
            std::max(d_statistics->streamed_product_peak, d_statistics->streamed_products_live);
    }
}

inline ScopedCoupledProduct::~ScopedCoupledProduct()
{
    if (d_statistics)
        --d_statistics->streamed_products_live;
}

} // namespace SimpleFluid::detail
