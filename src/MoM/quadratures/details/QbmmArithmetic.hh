#pragma once

#include "MoM/quadratures/QbmmMoments.hh"
#include "utils/details/Binary64Arithmetic.hh"

namespace SimpleFluid::Reacting::qbmm_detail
{
using detail::binary64::checked_scale;
using detail::binary64::close;
using detail::binary64::multiply;
using detail::binary64::product;
using detail::binary64::product_terms;
using detail::binary64::Sum;
static_assert(qbmm_reconstruction_tolerance == detail::binary64::default_tolerance);

inline std::array<Sum, 4> atom_terms(double count, double mass)
{
    std::array<Sum, 4> result{};
    result[0] += count;
    bool normal = true;
    for (std::size_t k = 1; k < result.size(); ++k)
    {
        result[k] = result[k - 1];
        normal = normal && multiply(result[k], mass);
        if (!normal)
            result[k] = k == 1
                            ? product_terms({count, mass})
                            : (k == 2 ? product_terms({count, mass, mass}) : product_terms({count, mass, mass, mass}));
    }
    return result;
}
} // namespace SimpleFluid::Reacting::qbmm_detail
