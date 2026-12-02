#pragma once

#include "equations/EqmomPopulationSchema.hh"
#include "utils/details/Binary64Arithmetic.hh"

namespace SimpleFluid::Reacting::eqmom_coordinate_detail
{
namespace binary64 = SimpleFluid::detail::binary64;
using binary64::Sum;

// A dyadic mass unit near the schema's reference kg scale. Native products
// can overflow or underflow in kg even when the scaled stocks are usable.
inline int mass_unit_exponent(const EqmomPopulationSchema& schema)
{
    int exponent;
    const double mantissa = std::frexp(schema.mass_scale_kg(), &exponent);
    return mantissa == 0.5 ? exponent - 1 : exponent;
}

inline double mass_product_ratio(double a, double b, double c, double divisor, int exponent = 0)
{
    int a_exp, b_exp, c_exp, divisor_exp;
    const double mantissa =
        std::frexp(a, &a_exp) * std::frexp(b, &b_exp) * std::frexp(c, &c_exp) / std::frexp(divisor, &divisor_exp);
    return std::scalbn(mantissa, exponent + a_exp + b_exp + c_exp - divisor_exp);
}

inline void append_native_mass_product(Sum& sum, double a, double b, int unit_exponent)
{
    int a_exp, b_exp;
    const double a_mantissa = std::frexp(a, &a_exp), b_mantissa = std::frexp(b, &b_exp);
    const int exponent = a_exp + b_exp - unit_exponent;
    const double product = a_mantissa * b_mantissa;
    const double leading = std::scalbn(product, exponent);
    if (!std::isfinite(leading) || (leading == 0 && a != 0 && b != 0))
        throw std::invalid_argument("Unrepresentable EQMOM mass product.");
    sum += leading;
    sum += std::scalbn(std::fma(a_mantissa, b_mantissa, -product), exponent);
}

inline void append_species_mass(
    Sum& sum, const EqmomPopulationSchema& schema, std::span<const double> moles, int unit_exponent)
{
    const auto& species = schema.catalog().species();
    for (std::size_t s = 0; s < moles.size(); ++s)
        append_native_mass_product(sum, moles[s], species[s].molarMass, unit_exponent);
}

inline Sum native_mass_above_reference(const EqmomPopulationSchema& schema, std::span<const double> moles,
    double number, double reference_kg, int unit_exponent)
{
    // Start from native mole products and keep their correction through the subtraction.
    Sum residual;
    append_species_mass(residual, schema, moles, unit_exponent);
    append_native_mass_product(residual, -reference_kg, number, unit_exponent);
    return residual;
}

// The v1 local coordinate is affine in kg. The mapping and the polynomial
// used to contract local moments are kept together for each segment.
class EqmomSegmentCoordinate
{
public:
    EqmomSegmentCoordinate(const EqmomPopulationSchema& schema, std::size_t r)
        : d_spec(schema.segments()[r]), d_mass_coefficients{d_spec.lower_mass_kg, schema.segment_width_kg(r)}
    {
    }

    static double physical_mass_width_kg(const EqmomSegmentSpec& spec, double mass_scale_kg)
    {
        return spec.kernel == EqmomKernelKind::Beta ? spec.upper_mass_kg - spec.lower_mass_kg : mass_scale_kg;
    }

    [[nodiscard]] double local_to_physical_mass_kg(double local) const
    {
        if (local == 0)
            return d_spec.lower_mass_kg;
        if (local == 1 && d_spec.kernel == EqmomKernelKind::Beta)
            return d_spec.upper_mass_kg;
        return std::fma(d_mass_coefficients[1], local, d_spec.lower_mass_kg);
    }

    [[nodiscard]] double physical_mass_kg_to_local(double mass_kg) const
    {
        // Both incidences of a physical cut use their exact endpoint coordinate.
        // Source cut searches also use this map on masses outside the segment.
        if (mass_kg == d_spec.lower_mass_kg)
            return 0;
        if (d_spec.kernel == EqmomKernelKind::Beta && mass_kg == d_spec.upper_mass_kg)
            return 1;
        return mass_increment_to_local(mass_kg - d_spec.lower_mass_kg);
    }

    [[nodiscard]] double mass_increment_to_local(double increment, int unit_exponent = 0) const
    {
        if (!std::isfinite(increment) || increment == 0)
            return increment;
        return mass_product_ratio(increment, 1, 1, d_mass_coefficients[1], unit_exponent);
    }

    [[nodiscard]] double affine_local_slope_to(const EqmomSegmentCoordinate& target, double mass_slope) const
    {
        return mass_slope * d_mass_coefficients[1] / target.d_mass_coefficients[1];
    }

    [[nodiscard]] double scaled_pivot_to_local(double mass_over_scale, double mass_scale_kg, double mass_kg) const
    {
        // Preserve the rounding residual of the original discrete pivot at a cut.
        const double shifted = std::fma(mass_over_scale, mass_scale_kg, -d_spec.lower_mass_kg);
        const double local = mass_increment_to_local(shifted);
        if (!std::isfinite(local) || local < 0 || (shifted > 0 && !(local > 0)) ||
            (mass_kg == d_spec.lower_mass_kg && shifted != 0) ||
            (d_spec.kernel == EqmomKernelKind::Beta && !(local < 1)))
            throw std::invalid_argument("EQMOM pivot has an ambiguous boundary or unrepresentable local coordinate.");
        return local;
    }

    void subtract_lower_offset(Sum& residual, double reference_kg, double count, int unit_exponent) const
    {
        const double lower = d_spec.lower_mass_kg;
        const double difference = lower - reference_kg;
        const double negative_reference = difference - lower;
        const double correction = (lower - (difference - negative_reference)) - (reference_kg + negative_reference);
        append_native_mass_product(residual, -difference, count, unit_exponent);
        // The correction is already a roundoff term.
        residual += mass_product_ratio(-correction, count, 1, 1, -unit_exponent);
    }

    void append_mass_to(Sum& sum, std::span<const double> moments, int unit_exponent) const
    {
        for_each_mass_term(moments, [&](double coefficient, double moment)
            { append_native_mass_product(sum, coefficient, moment, unit_exponent); });
    }

    [[nodiscard]] double segment_mass_kg(std::span<const double> moments) const
    {
        // Sum in a unit near the largest term, then round once to kg. A term
        // below the common subnormal unit is below roundoff of the dominant term.
        int units = std::numeric_limits<int>::min();
        for_each_mass_term(moments,
            [&](double coefficient, double moment)
            {
                if (coefficient == 0 || moment == 0)
                    return;
                int coefficient_exponent, moment_exponent;
                std::frexp(coefficient, &coefficient_exponent);
                std::frexp(moment, &moment_exponent);
                units = std::max(units, coefficient_exponent + moment_exponent);
            });
        if (units == std::numeric_limits<int>::min())
            return 0;
        Sum sum;
        for_each_mass_term(moments, [&](double coefficient, double moment)
            { binary64::append_scaled_product(sum, coefficient, moment, -units); });
        return std::scalbn(sum.value(), units);
    }

private:
    template<class Append> void for_each_mass_term(std::span<const double> moments, Append append) const
    {
        for (std::size_t k = 0; k < d_mass_coefficients.size(); ++k)
            append(d_mass_coefficients[k], moments[k]);
    }

    const EqmomSegmentSpec& d_spec;
    std::array<double, 2> d_mass_coefficients;
};
} // namespace SimpleFluid::Reacting::eqmom_coordinate_detail
