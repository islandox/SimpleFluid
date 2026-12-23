#pragma once

#include "MoM/EqmomPopulationSchema.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <cfenv>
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
    const double mantissa = dyadic_fraction(schema.mass_scale_kg(), &exponent);
    return mantissa == 0.5 ? exponent - 1 : exponent;
}

// The caller provides one entry per catalog species.
SIMPLEFLUID_EQUATIONS_LOCAL void species_moles(
    const EqmomPopulationSchema& schema, double scaled_mass, std::span<double> moles);

inline void append_native_mass_product(Sum& sum, double a, double b, int unit_exponent, bool check_term_range = true)
{
    int a_exp, b_exp;
    const double a_mantissa = dyadic_fraction(a, &a_exp), b_mantissa = dyadic_fraction(b, &b_exp);
    const int exponent = a_exp + b_exp - unit_exponent;
    const double product = a_mantissa * b_mantissa;
    const double leading = dyadic_scale(product, exponent);
    if (!std::isfinite(leading) || (check_term_range && leading == 0 && a != 0 && b != 0))
        throw std::invalid_argument("Unrepresentable EQMOM mass product.");
    sum += leading;
    sum += dyadic_scale(std::fma(a_mantissa, b_mantissa, -product), exponent);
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

// A binary-scaled value whose exponent may be outside the kg storage range.
struct ScaledMass
{
    struct Factor
    {
        explicit Factor(double value) { fraction = dyadic_fraction(value, &exponent); }

        double fraction;
        int exponent = 0;
    };

    Sum mantissa;
    int exponent = 0;

    [[nodiscard]] static ScaledMass product(std::initializer_list<double> factors)
    {
        ScaledMass result;
        result.mantissa = binary64::normalized_ratio(factors, {}, result.exponent);
        return result;
    }

    // Preserve both Neumaier components. Under round-to-nearest a
    // normal product dominates its FMA residual. The trailing product
    // still needs a separately rounded multiply and a magnitude test.
    [[gnu::always_inline]] void multiply_by(Factor factor, bool nearest)
    {
        if (factor.fraction == 0 || mantissa.value() == 0)
        {
            *this = {};
            return;
        }
        exponent += factor.exponent;
        if (!nearest) [[unlikely]]
        {
            binary64::multiply(mantissa, factor.fraction);
            return;
        }
        const auto [high, correction] = mantissa.components();
        const double p = high * factor.fraction;
        if (!std::isnormal(p))
            return;
        const double residual = std::fma(high, factor.fraction, -p);
        const double next = p + residual;
        const double low = 0. + ((p - next) + residual);
        // Keep the multiply separate from all three compensated additions,
        // even when the compiler contracts across statements.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 10
        const double tail = __builtin_assoc_barrier(correction * factor.fraction);
#else
        const volatile double rounded = correction * factor.fraction;
        const double tail = rounded;
#endif
        const double total = next + tail;
        const double error = std::abs(next) >= std::abs(tail) ? (next - total) + tail : (tail - total) + next;
        mantissa = Sum::from_components(total, low + error);
    }

    [[nodiscard, gnu::always_inline]] ScaledMass times(Factor factor) const
    {
        auto result = *this;
        result.multiply_by(factor, std::fegetround() == FE_TONEAREST);
        return result;
    }

    [[nodiscard]] static ScaledMass positive_product(double kg, double weight)
    {
        if (!(kg > 0 && weight > 0 && std::isfinite(kg) && std::isfinite(weight)) || std::fegetround() != FE_TONEAREST)
            return product({kg, weight});
        const Factor first(kg);
        ScaledMass result{Sum::from_components(first.fraction, 0.), first.exponent};
        result.multiply_by(Factor(weight), true);
        return result;
    }

    [[nodiscard]] ScaledMass times(double factor) const { return times(Factor(factor)); }

    void append_to(Sum& sum, int units) const
    {
        for (const double part : mantissa.components())
            sum += dyadic_scale(part, exponent - units);
    }

    [[nodiscard]] double in_units(int units) const { return dyadic_scale(mantissa.value(), exponent - units); }
};

// Reuse the bracketed root only for the original kg abscissa. Delay its
// evaluation until a cubic interior calculation needs it.
class EqmomMassAbscissa
{
public:
    explicit EqmomMassAbscissa(double kg) : d_kg(kg) {}

    [[nodiscard]] double kg() const { return d_kg; }

    [[nodiscard]] double root() const
    {
        if (!d_root)
            d_root = std::copysign(bracketed_cubic_root(std::abs(d_kg)), d_kg);
        return *d_root;
    }

private:
    double d_kg;
    mutable std::optional<double> d_root;
};

class EqmomSegmentCoordinate
{
public:
    struct MassConstants
    {
        ScaledMass lower, curvature;
    };

    EqmomSegmentCoordinate(const EqmomPopulationSchema& schema, std::size_t r, const MassConstants* constants = nullptr)
        : d_spec(schema.d_segments.at(r)), d_layout(schema.d_layout.at(r)), d_constants(constants)
    {
    }

    [[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL static EqmomPopulationSchema::SegmentLayout make_layout(
        const EqmomSegmentSpec& spec, double mass_scale_kg, std::size_t moment_offset, std::size_t sample_offset);

    [[nodiscard]] MassConstants mass_constants() const
    {
        return {ScaledMass::product({d_spec.lower_mass_kg}), cubic_beta1() ? curvature_coefficient() : ScaledMass{}};
    }

    [[nodiscard]] bool cubic() const { return d_spec.coordinate == EqmomCoordinateKind::CubeRootPhysicalMass; }
    [[nodiscard]] bool cubic_beta1() const { return d_spec.cubic_beta1(); }
    [[nodiscard]] std::size_t native_mass_slot() const { return d_spec.native_mass_slot(); }
    // Degree of the raw polynomial, including for a three-invariant cubic Beta.
    [[nodiscard]] std::size_t mass_order() const { return cubic() ? 3 : 1; }
    [[nodiscard]] const EqmomSegmentSpec& specification() const { return d_spec; }
    [[nodiscard]] double lower_mass_kg() const { return d_spec.lower_mass_kg; }
    [[nodiscard]] double upper_root() const { return d_layout.upper_root; }

    [[nodiscard]] double local_to_physical_mass_kg(double local) const
    {
        if (local == 0)
            return d_spec.lower_mass_kg;
        if (local == 1 && d_spec.kernel == EqmomKernelKind::Beta)
            return d_spec.upper_mass_kg;
        if (!cubic())
            return std::fma(d_layout.coordinate_width, local, d_spec.lower_mass_kg);
        if (!std::isfinite(local) || local < 0)
            return std::numeric_limits<double>::quiet_NaN();
        // Expand the increment ax [3b² + ax (3b + ax)] about the exact
        // lower endpoint. Each power combines its exponent with the coefficient.
        const ScaledMass::Factor factor(local);
        const bool nearest = std::fegetround() == FE_TONEAREST;
        auto linear = coefficient(1), quadratic = coefficient(2), cubic_term = coefficient(3);
        linear.multiply_by(factor, nearest);
        quadratic.multiply_by(factor, nearest);
        quadratic.multiply_by(factor, nearest);
        cubic_term.multiply_by(factor, nearest);
        cubic_term.multiply_by(factor, nearest);
        cubic_term.multiply_by(factor, nearest);
        const auto lower = d_constants ? d_constants->lower : ScaledMass::product({d_spec.lower_mass_kg});
        const std::array terms{lower, linear, quadratic, cubic_term};
        const double mass = sum_mass_kg(terms);
        if (d_spec.kernel != EqmomKernelKind::Beta || local < 1)
            if (!(mass > d_spec.lower_mass_kg && mass < d_spec.upper_mass_kg))
                return std::numeric_limits<double>::quiet_NaN();
        return mass;
    }

    [[nodiscard]] double physical_mass_kg_to_local(double mass_kg) const
    {
        return physical_mass_kg_to_local(EqmomMassAbscissa(mass_kg));
    }

    [[nodiscard]] double physical_mass_kg_to_local(const EqmomMassAbscissa& mass) const
    {
        const double mass_kg = mass.kg();
        if (mass_kg == d_spec.lower_mass_kg)
            return 0;
        if (d_spec.kernel == EqmomKernelKind::Beta && mass_kg == d_spec.upper_mass_kg)
            return 1;
        const bool interior = mass_kg > d_spec.lower_mass_kg && mass_kg < d_spec.upper_mass_kg;
        double local;
        if (cubic() && interior && d_spec.kernel == EqmomKernelKind::Beta &&
            mass_kg > std::midpoint(d_spec.lower_mass_kg, d_spec.upper_mass_kg))
        {
            const double distance =
                difference_of_cubes_ratio(d_spec.upper_mass_kg - mass_kg, d_layout.upper_root, mass.root());
            local = 1 - mass_increment_to_local(distance);
        }
        else
            local = mass_difference_to_local(mass_kg - d_spec.lower_mass_kg, mass);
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
        return mass_product_ratio(increment, 1, 1, d_layout.coordinate_width, unit_exponent);
    }

    [[nodiscard]] std::optional<double> affine_local_slope_to(
        const EqmomSegmentCoordinate& target, double mass_slope, bool pure_dilation) const
    {
        if (cubic() != target.cubic() || (cubic() && !pure_dilation))
            return {};
        const double slope = cubic() ? bracketed_cubic_root(mass_slope) : mass_slope;
        const double local =
            cubic() ? mass_product_ratio(slope, d_layout.coordinate_width, 1., target.d_layout.coordinate_width)
                    : slope * d_layout.coordinate_width / target.d_layout.coordinate_width;
        return local;
    }

    [[nodiscard]] double scaled_pivot_to_local(double mass_over_scale, double mass_scale_kg, double mass_kg) const
    {
        const double shifted = std::fma(mass_over_scale, mass_scale_kg, -d_spec.lower_mass_kg);
        const double local = mass_difference_to_local(shifted, EqmomMassAbscissa(mass_kg));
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
            return ScaledMass::product({d_layout.coordinate_width, moment});
        return coefficient(order).times(moment);
    }

    /** Direct positive projection, without forming a difference of kg stocks.
     * Only the first 2 * primary_nodes + 1 entries of a packet are stored.
     */
    [[nodiscard]] std::array<double, 5> native_packet(double local, double count) const
    {
        std::array<double, 5> packet{count, count * local};
        if (cubic_beta1())
        {
            if (local == 1)
                return {count, count, count};
            // Combine powers with the count before rounding, even if x^3 underflows.
            const ScaledMass::Factor stock(count), factor(local);
            const bool nearest = std::fegetround() == FE_TONEAREST;
            auto quadratic = coefficient(2), cubic_term = coefficient(3);
            quadratic.multiply_by(stock, nearest);
            quadratic.multiply_by(factor, nearest);
            quadratic.multiply_by(factor, nearest);
            cubic_term.multiply_by(stock, nearest);
            cubic_term.multiply_by(factor, nearest);
            cubic_term.multiply_by(factor, nearest);
            cubic_term.multiply_by(factor, nearest);
            packet[2] = curvature_ratio(quadratic, cubic_term);
        }
        else
            for (std::size_t k = 2; k <= 2 * d_spec.primary_nodes; ++k)
                packet[k] = packet[k - 1] * local;
        return packet;
    }

    [[nodiscard]] std::array<double, 5> project_raw_moments(std::span<const double> raw) const
    {
        const auto width = 2 * d_spec.primary_nodes + 1;
        if (raw.size() < (cubic_beta1() ? 4 : width))
            throw std::invalid_argument("Incomplete EQMOM raw moment projection.");
        std::array<double, 5> result{};
        std::copy_n(raw.begin(), width, result.begin());
        if (cubic_beta1())
            result[2] = lower_mass_kg() == 0
                            ? raw[3]
                            : curvature_ratio(coefficient(2).times(raw[2]), coefficient(3).times(raw[3]));
        return result;
    }

    [[nodiscard]] ScaledMass native_mass_term(std::size_t slot, double moment) const
    {
        if (slot == 2 && cubic_beta1())
            return curvature_coefficient().times(moment);
        return mass_term(slot, moment);
    }

    [[nodiscard]] double recover_native_mass_slot(double residual, int units) const
    {
        if (!cubic())
            return mass_increment_to_local(residual, units);
        const auto leading = cubic_beta1() ? curvature_coefficient() : coefficient(3);
        return mass_product_ratio(residual, 1, 1, leading.mantissa.value(), units - leading.exponent);
    }

    void append_native_mass_to(Sum& sum, std::span<const double> block, int units) const
    {
        for (std::size_t k = 0; k <= native_mass_slot(); ++k)
            native_mass_term(k, block[k]).append_to(sum, units);
    }

    [[nodiscard]] double native_segment_mass_kg(std::span<const double> block) const
    {
        if (!cubic_beta1())
            return segment_mass_kg(block);
        const std::array terms{mass_term(0, block[0]), mass_term(1, block[1]), native_mass_term(2, block[2])};
        return sum_mass_kg(terms);
    }

    [[nodiscard]] int native_contraction_exponent(std::span<const double> block) const
    {
        return contraction_exponent_impl(block, true);
    }

    // Raw integration helpers operate on powers through the physical polynomial degree.
    void append_mass_to(Sum& sum, std::span<const double> moments, int unit_exponent) const
    {
        require_raw_mass_orders(moments);
        for (std::size_t k = 0; k <= mass_order(); ++k)
            mass_term(k, moments[k]).append_to(sum, unit_exponent);
    }

    [[nodiscard]] double segment_mass_kg(std::span<const double> moments, int coordinate_exponent = 0) const
    {
        require_raw_mass_orders(moments);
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
        require_raw_mass_orders(moments);
        return contraction_exponent_impl(moments, false);
    }

private:
    void require_raw_mass_orders(std::span<const double> moments) const
    {
        if (moments.size() <= mass_order())
            throw std::invalid_argument("Incomplete raw polynomial for EQMOM mass contraction.");
    }

    [[nodiscard]] int contraction_exponent_impl(std::span<const double> moments, bool native) const
    {
        int units = std::numeric_limits<int>::min();
        const auto last = native ? native_mass_slot() : mass_order();
        for (std::size_t k = 0; k <= last; ++k)
        {
            const auto term = native ? native_mass_term(k, moments[k]) : mass_term(k, moments[k]);
            if (term.mantissa.value() != 0)
                units = std::max(units, term.exponent);
        }
        return units == std::numeric_limits<int>::min() ? 0 : units;
    }

    [[nodiscard]] static ScaledMass add_scaled(const ScaledMass& a, const ScaledMass& b)
    {
        if (a.mantissa.value() == 0)
            return b;
        if (b.mantissa.value() == 0)
            return a;
        ScaledMass result{{}, std::max(a.exponent, b.exponent)};
        a.append_to(result.mantissa, result.exponent);
        b.append_to(result.mantissa, result.exponent);
        return result;
    }

    [[nodiscard]] ScaledMass curvature_coefficient() const
    {
        return d_constants ? d_constants->curvature : add_scaled(coefficient(2), coefficient(3));
    }

    [[nodiscard]] double curvature_ratio(const ScaledMass& quadratic, const ScaledMass& cubic_term) const
    {
        const auto numerator = add_scaled(quadratic, cubic_term);
        const auto denominator = curvature_coefficient();
        // Keep both product corrections through division. Rounding the
        // numerator first can move an atom to an adjacent curvature slot.
        const auto [n, dn] = numerator.mantissa.components();
        const auto [d, dd] = denominator.mantissa.components();
        const double ratio = n / d;
        Sum residual;
        residual += std::fma(-ratio, d, n);
        residual += dn;
        residual += -ratio * dd;
        const double correction = residual.value() / d;
        const double rounded = ratio + correction;
        const int shift = numerator.exponent - denominator.exponent;
        // An intermediate rounding exactly halfway between two subnormal
        // stocks still needs the sign of the quotient's trailing part.
        constexpr int quantum = std::numeric_limits<double>::min_exponent - std::numeric_limits<double>::digits;
        const double result = dyadic_scale(rounded, shift);
        if (std::abs(result) <= std::numeric_limits<double>::min() && rounded != 0)
        {
            const double units = dyadic_scale(rounded, shift - quantum);
            const double tail = (ratio - rounded) + correction;
            if (std::abs(units - std::trunc(units)) == .5 && tail != 0)
                return dyadic_scale(tail < 0 ? std::floor(units) : std::ceil(units), quantum);
        }
        return result;
    }

    [[nodiscard]] double mass_difference_to_local(double difference, const EqmomMassAbscissa& mass) const
    {
        if (!cubic())
            return mass_increment_to_local(difference);
        if (difference == 0)
            return 0;
        if (!std::isfinite(mass.kg()))
            return mass.kg();
        const double increment = difference_of_cubes_ratio(difference, mass.root(), d_layout.coordinate_origin);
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
        return dyadic_scale(sum.value(), units);
    }

    [[nodiscard]] ScaledMass coefficient(std::size_t order) const
    {
        const auto& stored = d_layout.cubic_coefficients[order - 1];
        return {Sum::from_components(stored.mantissa[0], stored.mantissa[1]), stored.exponent};
    }

    const EqmomSegmentSpec& d_spec;
    const EqmomPopulationSchema::SegmentLayout& d_layout;
    const MassConstants* d_constants;
};
} // namespace SimpleFluid::Reacting::eqmom_coordinate_detail
