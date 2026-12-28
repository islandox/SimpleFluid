#pragma once

#include "MoM/EqmomPopulationEvents.hh"
#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"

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

inline double film_node_moles(
    const EqmomPopulationSchema& schema, std::size_t species, double count, double signed_per_bubble_kg)
{
    return eqmom_coordinate_detail::mass_product_ratio(
        count, signed_per_bubble_kg, 1., schema.catalog().species()[species].molarMass);
}

/// Each route has one sign. Keep the compensated sum in the largest product's
/// binary units so values below the kg and native-mole lattices can be booked.
class FilmMaterial
{
public:
    void add(double count, double donor_kg, double product_kg, double lower_cut_kg, bool inclusive_lower = false)
    {
        const bool exits =
            product_kg < lower_cut_kg || (inclusive_lower && product_kg == lower_cut_kg && product_kg < donor_kg);
        if (exits)
            return add_lower_exit(count, donor_kg);
        const double change = product_kg - donor_kg;
        if (change == 0)
            return;
        append(d_routes[change < 0 ? 1 : 0], eqmom_coordinate_detail::ScaledMass::product({count, change}));
    }

    void add_lower_exit(double count, double donor_kg)
    {
        append(d_routes[2], eqmom_coordinate_detail::ScaledMass::product({count, -donor_kg}));
    }

    void subtract_lower_exit_mass(const EqmomSegmentCoordinate& coordinate, std::span<const double> moments)
    {
        for (std::size_t k = 0; k <= coordinate.mass_order(); ++k)
            if (moments[k] > 0)
                append(d_routes[2], coordinate.mass_term(k, -moments[k]));
    }

    [[nodiscard]] std::array<EqmomFilmMaterialGroup, 3> groups(
        const EqmomPopulationSchema& schema, std::size_t species) const
    {
        std::array<EqmomFilmMaterialGroup, 3> result{};
        const double molar_mass = schema.catalog().species()[species].molarMass;
        for (std::size_t i = 0; i < result.size(); ++i)
        {
            const auto& route = d_routes[i];
            const double mantissa = route.mantissa.value();
            using eqmom_coordinate_detail::mass_product_ratio;
            const double native = mass_product_ratio(mantissa, 1., 1., molar_mass, route.exponent);
            if (!std::isfinite(native))
                throw std::invalid_argument("Unrepresentable EQMOM grouped film moles.");
            const double scaled = mass_product_ratio(mantissa, 1., 1., schema.mass_scale_kg(), route.exponent);
            // Use the ordinary composition certificate where both lattices resolve the packet.
            // For a smaller packet its paired scaled balance retains the part lost at native rounding.
            const double moles =
                std::isnormal(scaled) && std::isnormal(native) ? schema.species_moles(scaled)[species] : native;
            result[i] = {moles, route.mantissa.components(), route.exponent};
        }
        return result;
    }

private:
    static void append(eqmom_coordinate_detail::ScaledMass& route, const eqmom_coordinate_detail::ScaledMass& term)
    {
        if (route.mantissa.value() == 0)
            route.exponent = term.exponent;
        if (term.exponent > route.exponent)
        {
            const auto [high, low] = route.mantissa.components();
            const int shift = route.exponent - term.exponent;
            route.mantissa =
                eqmom_coordinate_detail::Sum::from_components(std::scalbn(high, shift), std::scalbn(low, shift));
            route.exponent = term.exponent;
        }
        term.append_to(route.mantissa, route.exponent);
    }

    std::array<eqmom_coordinate_detail::ScaledMass, 3> d_routes{};
};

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
    const int units = std::max(left.native_contraction_exponent(l), right.native_contraction_exponent(r));
    eqmom_coordinate_detail::Sum lhs, rhs;
    left.append_native_mass_to(lhs, l, units);
    right.append_native_mass_to(rhs, r, units);
    return detail::binary64::close(-lhs.value(), rhs.value(), 4096 * detail::binary64::epsilon);
}
} // namespace SimpleFluid::Reacting::eqmom_source_detail
