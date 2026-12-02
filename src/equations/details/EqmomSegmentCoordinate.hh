#pragma once

#include "equations/EqmomPopulationSchema.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <numeric>
#include <optional>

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

inline void append_native_mass_product(Sum& sum, double a, double b, int unit_exponent, bool check_term_range = true)
{
    int a_exp, b_exp;
    const double a_mantissa = std::frexp(a, &a_exp), b_mantissa = std::frexp(b, &b_exp);
    const int exponent = a_exp + b_exp - unit_exponent;
    const double product = a_mantissa * b_mantissa;
    const double leading = std::scalbn(product, exponent);
    if (!std::isfinite(leading) || (check_term_range && leading == 0 && a != 0 && b != 0))
        throw std::invalid_argument("Unrepresentable EQMOM mass product.");
    sum += leading;
    sum += std::scalbn(std::fma(a_mantissa, b_mantissa, -product), exponent);
}

inline void append_species_mass(Sum& sum, const EqmomPopulationSchema& schema, std::span<const double> moles,
    int unit_exponent, bool check_term_range = true)
{
    const auto& species = schema.catalog().species();
    for (std::size_t s = 0; s < moles.size(); ++s)
        append_native_mass_product(sum, moles[s], species[s].molarMass, unit_exponent, check_term_range);
}

inline Sum native_mass_above_reference(const EqmomPopulationSchema& schema, std::span<const double> moles,
    double number, double reference_kg, int unit_exponent, bool check_term_range = true)
{
    // Start from native mole products and keep their correction through the subtraction.
    Sum residual;
    append_species_mass(residual, schema, moles, unit_exponent, check_term_range);
    append_native_mass_product(residual, -reference_kg, number, unit_exponent, check_term_range);
    return residual;
}

enum class EqmomCoordinateKind
{
    PhysicalMass,
    CubeRootPhysicalMass
};

// A binary-scaled value whose exponent may be outside the kg storage range.
struct ScaledMass
{
    Sum mantissa;
    int exponent = 0;

    [[nodiscard]] static ScaledMass product(std::initializer_list<double> factors)
    {
        ScaledMass result;
        result.mantissa = binary64::normalized_ratio(factors, {}, result.exponent);
        return result;
    }

    [[nodiscard]] ScaledMass times(double factor) const
    {
        auto result = *this;
        int shift = 0;
        const double fraction = std::frexp(factor, &shift);
        if (factor == 0 || mantissa.value() == 0)
            return {};
        binary64::multiply(result.mantissa, fraction);
        result.exponent += shift;
        return result;
    }

    void append_to(Sum& sum, int units) const
    {
        for (const double part : mantissa.components())
            sum += std::scalbn(part, exponent - units);
    }

    [[nodiscard]] double in_units(int units) const { return std::scalbn(mantissa.value(), exponent - units); }
};

inline double cube_residual(double root, double mass)
{
    const double square = root * root;
    return std::fma(root, std::fma(root, root, -square), std::fma(root, square, -mass));
}

inline double bracketed_cubic_root(double mass)
{
    if (mass == 0)
        return 0;
    int exponent;
    std::frexp(mass, &exponent);
    const int units = exponent / 3;
    const double scaled = std::scalbn(mass, -3 * units);
    double seed = std::cbrt(scaled);
    seed -= cube_residual(seed, scaled) / (3 * seed * seed);
    const double lower = std::nextafter(seed, 0.);
    const double upper = std::nextafter(seed, std::numeric_limits<double>::infinity());
    if (!(cube_residual(lower, scaled) <= 0 && cube_residual(upper, scaled) >= 0))
        throw std::invalid_argument("EQMOM cube root failed its binary-scaled residual bracket.");
    return std::scalbn(seed, units);
}

// The inversion evaluates this denominator in root-mass units. Scaling also
// covers a near-cut difference whose numerator is subnormal in kg.
inline double difference_of_cubes_ratio(double difference, double left, double right)
{
    int units;
    std::frexp(std::max(std::abs(left), std::abs(right)), &units);
    const double a = std::scalbn(left, -units);
    const double b = std::scalbn(right, -units);
    const double denominator = std::fma(a, a, std::fma(a, b, b * b));
    return mass_product_ratio(difference, 1, 1, denominator, -2 * units);
}

class EqmomSegmentCoordinate
{
public:
    EqmomSegmentCoordinate(const EqmomPopulationSchema& schema, std::size_t r,
        EqmomCoordinateKind kind = EqmomCoordinateKind::PhysicalMass)
        : d_spec(schema.segments()[r]), d_kind(kind), d_width(schema.segment_width_kg(r))
    {
        if (!cubic())
            return;
        if (d_spec.primary_nodes != 2 || d_spec.quadrature_order < 3)
            throw std::invalid_argument("EQMOM cube-root mass requires two primary nodes and quadrature order >= 3.");
        d_origin = bracketed_cubic_root(d_spec.lower_mass_kg);
        if (d_spec.kernel == EqmomKernelKind::Beta)
        {
            d_upper_root = bracketed_cubic_root(d_spec.upper_mass_kg);
            if (std::nextafter(d_spec.lower_mass_kg, d_spec.upper_mass_kg) == d_spec.upper_mass_kg)
                throw std::invalid_argument("EQMOM cube-root segment has no representable interior kg mass.");
            d_width = difference_of_cubes_ratio(d_width, d_upper_root, d_origin);
        }
        else
            d_width = bracketed_cubic_root(schema.mass_scale_kg());
        if (!std::isfinite(d_width) || d_width <= 0 || !(d_origin + d_width > d_origin))
            throw std::invalid_argument("Unresolvable EQMOM cube-root coordinate width.");
        d_cubic_coefficients = {ScaledMass::product({3., d_origin, d_origin, d_width}),
            ScaledMass::product({3., d_origin, d_width, d_width}), ScaledMass::product({d_width, d_width, d_width})};
    }

    static double physical_mass_width_kg(const EqmomSegmentSpec& spec, double mass_scale_kg)
    {
        return spec.kernel == EqmomKernelKind::Beta ? spec.upper_mass_kg - spec.lower_mass_kg : mass_scale_kg;
    }

    [[nodiscard]] bool cubic() const { return d_kind == EqmomCoordinateKind::CubeRootPhysicalMass; }
    [[nodiscard]] std::size_t mass_order() const { return cubic() ? 3 : 1; }
    [[nodiscard]] double lower_mass_kg() const { return d_spec.lower_mass_kg; }

    [[nodiscard]] double local_to_physical_mass_kg(double local) const
    {
        if (local == 0)
            return d_spec.lower_mass_kg;
        if (local == 1 && d_spec.kernel == EqmomKernelKind::Beta)
            return d_spec.upper_mass_kg;
        if (!cubic())
            return std::fma(d_width, local, d_spec.lower_mass_kg);
        if (!std::isfinite(local) || local < 0)
            return std::numeric_limits<double>::quiet_NaN();
        // Expand the increment ax [3b² + ax (3b + ax)] about the exact
        // lower endpoint. Each power combines its exponent with the coefficient.
        auto linear = d_cubic_coefficients[0].times(local);
        auto quadratic = d_cubic_coefficients[1].times(local).times(local);
        auto cubic_term = d_cubic_coefficients[2].times(local).times(local).times(local);
        const std::array terms{ScaledMass::product({d_spec.lower_mass_kg}), linear, quadratic, cubic_term};
        const double mass = sum_mass_kg(terms);
        if (d_spec.kernel != EqmomKernelKind::Beta || local < 1)
            if (!(mass > d_spec.lower_mass_kg && mass < d_spec.upper_mass_kg))
                return std::numeric_limits<double>::quiet_NaN();
        return mass;
    }

    [[nodiscard]] double physical_mass_kg_to_local(double mass_kg) const
    {
        if (mass_kg == d_spec.lower_mass_kg)
            return 0;
        if (d_spec.kernel == EqmomKernelKind::Beta && mass_kg == d_spec.upper_mass_kg)
            return 1;
        const bool interior = mass_kg > d_spec.lower_mass_kg && mass_kg < d_spec.upper_mass_kg;
        double local;
        if (cubic() && interior && d_spec.kernel == EqmomKernelKind::Beta &&
            mass_kg > std::midpoint(d_spec.lower_mass_kg, d_spec.upper_mass_kg))
        {
            const double root = bracketed_cubic_root(mass_kg);
            const double distance = difference_of_cubes_ratio(d_spec.upper_mass_kg - mass_kg, d_upper_root, root);
            local = 1 - mass_increment_to_local(distance);
        }
        else
            local = mass_difference_to_local(mass_kg - d_spec.lower_mass_kg, mass_kg);
        if (cubic() && interior &&
            (!(local > 0) || (d_spec.kernel == EqmomKernelKind::Beta && !(local < 1)) ||
                !binary64::close(local_to_physical_mass_kg(local), mass_kg, 512 * binary64::epsilon)))
            throw std::invalid_argument("EQMOM interior kg mass has an unresolvable cube-root coordinate.");
        return local;
    }

    [[nodiscard]] double mass_increment_to_local(double increment, int unit_exponent = 0) const
    {
        if (!std::isfinite(increment) || increment == 0)
            return increment;
        return mass_product_ratio(increment, 1, 1, d_width, unit_exponent);
    }

    [[nodiscard]] std::optional<double> affine_local_slope_to(
        const EqmomSegmentCoordinate& target, double mass_slope, bool pure_dilation) const
    {
        if (cubic() != target.cubic() || (cubic() && !pure_dilation))
            return {};
        const double slope = cubic() ? bracketed_cubic_root(mass_slope) : mass_slope;
        const double local =
            cubic() ? mass_product_ratio(slope, d_width, 1., target.d_width) : slope * d_width / target.d_width;
        return local;
    }

    [[nodiscard]] double scaled_pivot_to_local(double mass_over_scale, double mass_scale_kg, double mass_kg) const
    {
        const double shifted = std::fma(mass_over_scale, mass_scale_kg, -d_spec.lower_mass_kg);
        const double local = mass_difference_to_local(shifted, mass_kg);
        if (!std::isfinite(local) || local < 0 || (shifted > 0 && !(local > 0)) ||
            (mass_kg == d_spec.lower_mass_kg && shifted != 0) ||
            (d_spec.kernel == EqmomKernelKind::Beta && !(local < 1)))
            throw std::invalid_argument("EQMOM pivot has an ambiguous boundary or unrepresentable local coordinate.");
        return local;
    }

    void subtract_lower_offset(
        Sum& residual, double reference_kg, double count, int unit_exponent, bool check_term_range = true) const
    {
        const double lower = d_spec.lower_mass_kg;
        const double difference = lower - reference_kg;
        const double negative_reference = difference - lower;
        const double correction = (lower - (difference - negative_reference)) - (reference_kg + negative_reference);
        append_native_mass_product(residual, -difference, count, unit_exponent, check_term_range);
        residual += mass_product_ratio(-correction, count, 1, 1, -unit_exponent);
    }

    [[nodiscard]] ScaledMass mass_term(std::size_t order, double moment) const
    {
        if (order == 0)
            return ScaledMass::product({d_spec.lower_mass_kg, moment});
        if (!cubic())
            return ScaledMass::product({d_width, moment});
        return d_cubic_coefficients[order - 1].times(moment);
    }

    [[nodiscard]] double recover_mass_moment(double residual, int units) const
    {
        if (!cubic())
            return mass_increment_to_local(residual, units);
        const auto& leading = d_cubic_coefficients.back();
        return mass_product_ratio(residual, 1, 1, leading.mantissa.value(), units - leading.exponent);
    }

    void append_mass_to(Sum& sum, std::span<const double> moments, int unit_exponent) const
    {
        if (!cubic())
        {
            append_native_mass_product(sum, d_spec.lower_mass_kg, moments[0], unit_exponent);
            append_native_mass_product(sum, d_width, moments[1], unit_exponent);
            return;
        }
        for (std::size_t k = 0; k <= mass_order(); ++k)
            mass_term(k, moments[k]).append_to(sum, unit_exponent);
    }

    [[nodiscard]] double segment_mass_kg(std::span<const double> moments, int coordinate_exponent = 0) const
    {
        std::array<ScaledMass, 4> terms;
        for (std::size_t k = 0; k <= mass_order(); ++k)
        {
            terms[k] = mass_term(k, moments[k]);
            terms[k].exponent += static_cast<int>(k) * coordinate_exponent;
        }
        return sum_mass_kg(std::span{terms}.first(mass_order() + 1));
    }

    [[nodiscard]] int contraction_exponent(std::span<const double> moments) const
    {
        int units = std::numeric_limits<int>::min();
        for (std::size_t k = 0; k <= mass_order(); ++k)
        {
            const auto term = mass_term(k, moments[k]);
            if (term.mantissa.value() != 0)
                units = std::max(units, term.exponent);
        }
        return units == std::numeric_limits<int>::min() ? 0 : units;
    }

private:
    [[nodiscard]] double mass_difference_to_local(double difference, double mass_kg) const
    {
        if (!cubic())
            return mass_increment_to_local(difference);
        if (difference == 0)
            return 0;
        if (!std::isfinite(mass_kg))
            return mass_kg;
        const double root = std::copysign(bracketed_cubic_root(std::abs(mass_kg)), mass_kg);
        const double increment = difference_of_cubes_ratio(difference, root, d_origin);
        return mass_increment_to_local(increment);
    }

    static double sum_mass_kg(std::span<const ScaledMass> terms)
    {
        int units = std::numeric_limits<int>::min();
        for (const auto& term : terms)
            if (term.mantissa.value() != 0)
                units = std::max(units, term.exponent);
        if (units == std::numeric_limits<int>::min())
            return 0;
        Sum sum;
        for (const auto& term : terms)
            term.append_to(sum, units);
        return std::scalbn(sum.value(), units);
    }

    const EqmomSegmentSpec& d_spec;
    EqmomCoordinateKind d_kind;
    double d_width;
    double d_origin = 0, d_upper_root = 0;
    std::array<ScaledMass, 3> d_cubic_coefficients{};
};
} // namespace SimpleFluid::Reacting::eqmom_coordinate_detail
