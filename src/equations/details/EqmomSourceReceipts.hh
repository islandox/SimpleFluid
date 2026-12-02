#pragma once

#include "equations/EqmomPopulationEvents.hh"
#include "equations/details/EqmomSegmentCoordinate.hh"

namespace SimpleFluid::Reacting::eqmom_source_detail
{
using eqmom_coordinate_detail::EqmomSegmentCoordinate;

[[nodiscard]] inline double scaled_material(const EqmomPopulationSchema& schema, double count, double kg)
{
    const double reference = schema.mass_scale_kg();
    if (!std::isfinite(count) || !std::isfinite(kg))
        throw std::invalid_argument("Nonfinite EQMOM material packet.");
    const double amount = eqmom_coordinate_detail::mass_product_ratio(count, kg, 1., reference);
    if (!std::isfinite(amount) || (amount == 0 && count != 0 && kg != 0))
        throw std::invalid_argument("Unrepresentable EQMOM scaled material packet.");
    return amount;
}

[[nodiscard]] inline bool crossing_mass_balances(
    const EqmomPopulationSchema& schema, const EqmomInterfaceReceipt& receipt)
{
    const auto left = EqmomSegmentCoordinate{schema, receipt.right_segment - 1};
    const auto right = EqmomSegmentCoordinate{schema, receipt.right_segment};
    const double mass = receipt.boundary_mass_kg;
    if (left.local_to_physical_mass_kg(1.) != mass || right.local_to_physical_mass_kg(0.) != mass)
        return false;
    const auto& l = receipt.left_incidence;
    const auto& r = receipt.right_incidence;
    if (!std::ranges::all_of(l, [&](double value) { return value == -receipt.net_count; }) ||
        r.front() != receipt.net_count ||
        !std::ranges::all_of(std::span{r}.subspan(1), [](double value) { return value == 0.; }))
        return false;
    const int units = std::max(left.contraction_exponent(l), right.contraction_exponent(r));
    eqmom_coordinate_detail::Sum lhs, rhs;
    for (std::size_t k = 0; k <= left.mass_order(); ++k)
        left.mass_term(k, l[k]).append_to(lhs, units);
    for (std::size_t k = 0; k <= right.mass_order(); ++k)
        right.mass_term(k, r[k]).append_to(rhs, units);
    return detail::binary64::close(-lhs.value(), rhs.value(), 4096 * detail::binary64::epsilon);
}
} // namespace SimpleFluid::Reacting::eqmom_source_detail
