#include "MoM/quadratures/details/EqmomBetaReductionApply.hh"

#include "MoM/quadratures/EqmomQuadrature.hh"
#include "MoM/quadratures/details/EqmomCenteredInversion.hh"
#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"

#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace SimpleFluid::Reacting
{
namespace
{
using eqmom_coordinate_detail::EqmomSegmentCoordinate;
using eqmom_coordinate_detail::mass_product_ratio;
using eqmom_coordinate_detail::ScaledMass;
namespace binary64 = detail::binary64;
using binary64::Sum;
using Reason = EqmomBetaReductionReason;
using Status = EqmomInversionStatus;
using Block = std::array<double, 5>;
constexpr double epsilon = binary64::epsilon;
constexpr double quantum = std::numeric_limits<double>::denorm_min();
constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr double mass_tolerance = 512 * epsilon;

struct Estimate
{
    double value = 0, error = 0;

    [[nodiscard]] double lower() const { return std::nextafter(value - error, -infinity); }
    [[nodiscard]] double upper() const { return std::nextafter(value + error, infinity); }
    [[nodiscard]] double absolute_upper() const { return std::max(-lower(), upper()); }
    [[nodiscard]] bool positive() const { return std::isfinite(upper()) && lower() > 0; }
};

Estimate rounded(double value, double error)
{
    return {value, (error + epsilon * std::abs(value) + quantum) * (1 + 8 * epsilon)};
}

Estimate operator+(Estimate a, Estimate b)
{
    return rounded(a.value + b.value, a.error + b.error);
}

Estimate operator-(Estimate a, Estimate b)
{
    return a + Estimate{-b.value, b.error};
}

Estimate operator*(Estimate a, Estimate b)
{
    return rounded(a.value * b.value, std::abs(a.value) * b.error + std::abs(b.value) * a.error + a.error * b.error);
}

Estimate scale_binary(Estimate estimate, int exponent)
{
    if (exponent == 0)
        return estimate;
    return rounded(std::scalbn(estimate.value, exponent), std::scalbn(estimate.error, exponent) + quantum);
}

Estimate with_compensated_value(Estimate approximate, const Sum& exact_terms)
{
    const double value = exact_terms.value();
    return rounded(value, approximate.error + std::abs(value - approximate.value));
}

Sum multiply(const Sum& a, const Sum& b)
{
    Sum product;
    const auto [ah, al] = a.components();
    const auto [bh, bl] = b.components();
    binary64::append_product(product, ah, bh);
    product += ah * bl;
    product += al * bh;
    product += al * bl;
    return product;
}

Sum quotient(double numerator, double divisor, int shift)
{
    int exponent;
    const auto parts = binary64::normalized_ratio({numerator}, {divisor}, exponent);
    const auto [hi, lo] = parts.components();
    return Sum::from_components(std::scalbn(hi, exponent - shift), std::scalbn(lo, exponent - shift));
}

double cell_radius(double x, double divisor, int shift = 0)
{
    const double above = std::nextafter(x, infinity);
    const double spacing = std::isfinite(above) ? above - x : x - std::nextafter(x, 0.);
    // Divide by count before materializing the half-quantum.
    return mass_product_ratio(spacing, 1, 1, divisor, -1 - shift) * (1 + 4 * epsilon) + quantum;
}

Estimate normalized_difference(double after, double before, double count, int shift = 0)
{
    Sum difference;
    difference += after;
    difference += -before;
    Sum normalized;
    for (const double component : difference.components())
        normalized.append(quotient(component, count, shift));
    const double value = normalized.value();
    const double count_error = cell_radius(count, count);
    return rounded(
        value, (cell_radius(after, count, shift) + cell_radius(before, count, shift) + std::abs(value) * count_error) /
                   (1 - count_error));
}

Estimate normalized_moment(double moment, double count, int shift = 0)
{
    const double value = quotient(moment, count, shift).value();
    const double count_error = cell_radius(count, count);
    return rounded(value, (cell_radius(moment, count, shift) + std::abs(value) * count_error) / (1 - count_error));
}

struct Stock
{
    int exponent = 0;
    Estimate scaled_mean, complement, variance, fourth, gap, upper_deficit, ratio;

    [[nodiscard]] Estimate mean() const { return scale_binary(scaled_mean, exponent); }
};

Stock characterize(const Block& m, const EqmomSegmentCoordinate& coordinate)
{
    Stock stock;
    // Form the centered polynomials in units of S=2^exponent. The
    // normalized fourth order can underflow in local units even though
    // the extensive fourth order and the dimensional kg are representable.
    const int count_exponent = std::ilogb(m[0]);
    int exponent = std::numeric_limits<int>::min();
    for (std::size_t k = 1; k < m.size(); ++k)
        if (m[k] > 0)
            exponent = std::max(exponent, (std::ilogb(m[k]) - count_exponent) / static_cast<int>(k));
    if (exponent != std::numeric_limits<int>::min())
        stock.exponent = std::min(exponent, 0);
    const int e = stock.exponent;
    stock.scaled_mean = normalized_moment(m[1], m[0], e);
    stock.complement = normalized_difference(m[0], m[1], m[0]);
    const auto p = stock.scaled_mean;
    const auto h2 = normalized_moment(m[2], m[0], 2 * e);
    const auto h3 = normalized_moment(m[3], m[0], 3 * e);
    const auto h4 = normalized_moment(m[4], m[0], 4 * e);

    const auto mean = quotient(m[1], m[0], e);
    const auto mean2 = multiply(mean, mean);
    const auto mean3 = multiply(mean2, mean);
    const auto mean4 = multiply(mean2, mean2);
    const auto second = quotient(m[2], m[0], 2 * e), third = quotient(m[3], m[0], 3 * e);
    auto variance = second;
    for (double part : mean2.components())
        variance += -part;
    stock.variance = with_compensated_value(h2 - p * p, variance);

    // E[X(X-p)^2] = h3 - 2 p h2 + p^3. Retain the mean quotient
    // residual through the products and the signed reduction.
    auto shifted_lower = third;
    for (double part : multiply(mean, second).components())
        shifted_lower += -2 * part;
    shifted_lower.append(mean3);
    const auto lower = with_compensated_value(h3 - Estimate{2} * p * h2 + p * p * p, shifted_lower);

    // E[(X-p)^4] = h4 - 4 p h3 + 6 p^2 h2 - 3 p^4.
    auto fourth = quotient(m[4], m[0], 4 * e);
    for (double part : multiply(mean, third).components())
        fourth += -4 * part;
    for (double part : multiply(mean2, second).components())
        binary64::append_product(fourth, 6, part);
    for (double part : mean4.components())
        binary64::append_product(fourth, -3, part);
    const auto p2 = p * p;
    stock.fourth =
        with_compensated_value(h4 - Estimate{4} * p * h3 + Estimate{6} * p2 * h2 - Estimate{3} * p2 * p2, fourth);

    // The stored coefficient ratio is 3 b/a. Form it without materializing
    // either coefficient in kg, where one could underflow.
    const auto cubic = coordinate.mass_term(3, 1), quadratic = coordinate.mass_term(2, 1);
    const double ratio = mass_product_ratio(
        quadratic.mantissa.value(), 1, 1, cubic.mantissa.value(), quadratic.exponent - cubic.exponent);
    stock.ratio = rounded(ratio, 4 * epsilon * std::abs(ratio));
    // Store the Jensen gap in S^3 units and the upper deficit in S units.
    stock.gap = (scale_binary(stock.ratio, -e) + Estimate{2} * p) * stock.variance + lower;
    stock.upper_deficit =
        stock.ratio * normalized_difference(m[1], m[2], m[0], e) + normalized_difference(m[1], m[3], m[0], e);
    return stock;
}

double positive_root(double a, double b, double c)
{
    // Solve a x^2 + b x - c = 0 using a common binary unit.
    if (!(a > 0 && c > 0 && std::isfinite(a) && std::isfinite(b) && std::isfinite(c)))
        return std::numeric_limits<double>::quiet_NaN();
    const int exponent = std::ilogb(std::max({a, std::abs(b), c}));
    a = std::scalbn(a, -exponent);
    b = std::scalbn(b, -exponent);
    c = std::scalbn(c, -exponent);
    const double disc = std::hypot(b, 2 * std::sqrt(a) * std::sqrt(c));
    return b >= 0 ? (2 * c) / (b + disc) : (disc - b) / (2 * a);
}

struct Width
{
    double value, upper;
};

std::optional<Width> solve_width(const Stock& stock)
{
    if (!stock.gap.positive() || !stock.upper_deficit.positive())
        return {};
    const int e = stock.exponent;
    const auto d = stock.scaled_mean * stock.complement;
    const auto p = stock.mean();
    const auto gap_over_scale = scale_binary(stock.gap, 2 * e);
    // The reciprocal polynomial stays resolved as the upper chord is
    // approached. It avoids computing a nearly zero complement of t.
    const bool reciprocal = stock.upper_deficit.value < gap_over_scale.value;
    // Solve for t/S in the lower branch so that the tiny coordinate never
    // appears cubed in a binary64 polynomial coefficient.
    const auto a = reciprocal ? gap_over_scale : d * (stock.ratio + Estimate{2} - p);
    const auto b =
        reciprocal ? Estimate{3} * gap_over_scale - d * (stock.ratio + Estimate{3} * p)
                   : d * (scale_binary(stock.ratio, -e) + Estimate{3} * stock.scaled_mean) - scale_binary(stock.gap, e);
    const auto c = reciprocal ? Estimate{2} * stock.upper_deficit : stock.gap;
    const double root = positive_root(a.value, b.value, c.value);
    // The positive root decreases with a and b and increases with c.
    const double lo = std::nextafter(positive_root(a.upper(), b.upper(), c.lower()) * (1 - 16 * epsilon), 0.);
    const double hi = std::nextafter(positive_root(a.lower(), b.lower(), c.upper()) * (1 + 16 * epsilon), infinity);
    if (!(lo > 0 && lo <= root && root <= hi && std::isfinite(hi) && (reciprocal || std::scalbn(hi, e) < 1)))
        return {};
    const auto width = [reciprocal, e](double x)
    {
        if (reciprocal)
            return 1 / x;
        const double t = std::scalbn(x, e);
        return t / (1 - t);
    };
    const double nominal = width(root);
    const double lower = std::nextafter(width(reciprocal ? hi : lo) * (1 - 4 * epsilon), 0.);
    const double upper = std::nextafter(width(reciprocal ? lo : hi) * (1 + 4 * epsilon), infinity);
    if (!(lower > 0 && lower <= nominal && nominal <= upper && std::isfinite(upper)))
        return {};
    return Width{nominal, upper};
}

Block beta_block(const Block& before, double mean, double width)
{
    Block after = before;
    for (std::size_t k = 2; k < after.size(); ++k)
    {
        const double order = static_cast<double>(k - 1);
        after[k] = after[k - 1] * (std::fma(order, width, mean) / std::fma(order, width, 1.));
    }
    return after;
}

double upper_ratio(double numerator, double denominator)
{
    if (!(numerator >= 0 && std::isfinite(numerator) && denominator > 0 && std::isfinite(denominator)))
        return infinity;
    return std::nextafter(numerator / denominator, infinity);
}

double between_primary_fraction(const EqmomSegmentInversion& fit, const Stock& stock, double count)
{
    Estimate between;
    for (const auto& component : std::span{fit.components}.first(fit.active_components))
    {
        const auto delta = scale_binary(Estimate{component.local_mean}, -stock.exponent) - stock.scaled_mean;
        between = between + normalized_moment(component.weight, count) * delta * delta;
    }
    return upper_ratio(between.absolute_upper(), stock.variance.lower());
}

void measure_defects(EqmomBetaReductionReceipt& receipt, const Stock& stock)
{
    const auto& before = receipt.old_moments;
    const auto& after = receipt.new_moments;
    std::array<Estimate, 3> delta;
    for (std::size_t k = 2; k < before.size(); ++k)
    {
        const int exponent = static_cast<int>(k) * stock.exponent;
        delta[k - 2] = normalized_difference(after[k], before[k], before[0], exponent);
        const double scale = normalized_moment(std::max(after[k], before[k]), before[0], exponent).lower();
        receipt.raw_defect = std::max(receipt.raw_defect, upper_ratio(delta[k - 2].absolute_upper(), scale));
    }
    const auto [d2, d3, d4] = delta;
    const auto p = stock.scaled_mean;
    const double variance = stock.variance.lower(), fourth = stock.fourth.lower();
    const double cross = std::nextafter(std::sqrt(variance) * std::sqrt(fourth) * (1 - 4 * epsilon), 0.);
    receipt.central_defect = std::max({receipt.central_defect, upper_ratio(d2.absolute_upper(), variance),
        upper_ratio((d3 - Estimate{3} * p * d2).absolute_upper(), cross),
        upper_ratio((d4 - Estimate{4} * p * d3 + Estimate{6} * p * p * d2).absolute_upper(), fourth)});
}

Reason defect_reason(const EqmomBetaReductionReceipt& receipt, const EqmomBetaReductionPolicy& policy)
{
    if (receipt.between_primary_fraction > policy.maximum_between_primary_fraction)
        return Reason::BetweenPrimaryFraction;
    if (receipt.raw_defect > policy.maximum_raw_defect)
        return Reason::RawDefect;
    if (receipt.central_defect > policy.maximum_central_defect)
        return Reason::CentralDefect;
    return Reason::Accepted;
}

bool same_bits(double a, double b)
{
    return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
}

double relative_error(double a, double b)
{
    const double scale = std::max(std::abs(a), std::abs(b));
    return scale == 0 ? 0 : std::abs(a - b) / scale;
}

bool certify_mass(EqmomBetaReductionReceipt& receipt, const EqmomSegmentCoordinate& coordinate)
{
    const auto& before = receipt.old_moments;
    const auto& after = receipt.new_moments;
    receipt.relative_count_error = relative_error(after[0], before[0]);
    receipt.relative_first_moment_error = relative_error(after[1], before[1]);
    for (std::size_t k = 2; k < before.size(); ++k)
        receipt.moment_changes[k - 2] = after[k] - before[k];
    const int kg_units = std::max(coordinate.contraction_exponent(before), coordinate.contraction_exponent(after));
    Sum old_kg, new_kg;
    coordinate.append_mass_to(old_kg, before, kg_units);
    coordinate.append_mass_to(new_kg, after, kg_units);
    receipt.relative_mass_error = relative_error(old_kg.value(), new_kg.value());

    // Use shape kg units for the signed identity, independently of the
    // lower offset and unchanged linear contribution.
    const auto old2 = coordinate.mass_term(2, before[2]), old3 = coordinate.mass_term(3, before[3]);
    const auto new2 = coordinate.mass_term(2, after[2]), new3 = coordinate.mass_term(3, after[3]);
    int units = std::max(old3.exponent, new3.exponent);
    for (const auto& term : {old2, new2})
        if (term.mantissa.value() != 0)
            units = std::max(units, term.exponent);
    Sum prior, proposed, residual;
    old2.append_to(prior, units);
    old3.append_to(prior, units);
    new2.append_to(proposed, units);
    new3.append_to(proposed, units);
    residual.append(proposed);
    for (double part : prior.components())
        residual += -part;
    const double denominator = std::max(prior.value(), proposed.value());
    receipt.signed_mass_identity_error = residual.value() / denominator;
    return receipt.relative_mass_error <= mass_tolerance &&
           std::abs(receipt.signed_mass_identity_error) <= mass_tolerance;
}

Reason reconcile_native_gap(const EqmomPopulationSchema& schema, std::span<const double> moles,
    const EqmomExpandedMoments& expanded, std::size_t segment, const Stock& stock, bool require_positive = false)
{
    const auto block = expanded.segment(schema, segment);
    const auto mapping = EqmomSegmentCoordinate{schema, segment};
    int units = mapping.contraction_exponent(block);
    for (std::size_t i = 0; i < moles.size(); ++i)
        if (moles[i] > 0)
            units = std::max(units, ScaledMass::product({moles[i], schema.catalog().species()[i].molarMass}).exponent);
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
    {
        const auto raw = expanded.segment(schema, r);
        if (raw[0] > 0)
            units = std::max(units, EqmomSegmentCoordinate{schema, r}.contraction_exponent(raw));
    }

    Sum gap, uncertainty, magnitudes;
    const auto subtract = [&](const EqmomSegmentCoordinate& coordinate, std::size_t k, double raw)
    {
        const auto term = coordinate.mass_term(k, raw);
        term.times(-1).append_to(gap, units);
        term.append_to(magnitudes, units);
        if (raw > 0 && !std::isnormal(raw))
            coordinate.mass_term(k, quantum).append_to(uncertainty, units);
    };
    for (std::size_t i = 0; i < moles.size(); ++i)
    {
        const double molar_mass = schema.catalog().species()[i].molarMass;
        const auto term = ScaledMass::product({moles[i], molar_mass});
        term.append_to(gap, units);
        term.append_to(magnitudes, units);
        if (moles[i] > 0 && !std::isnormal(moles[i]))
            ScaledMass::product({quantum, molar_mass}).append_to(uncertainty, units);
    }
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
    {
        const auto coordinate = EqmomSegmentCoordinate{schema, r};
        const auto raw = expanded.segment(schema, r);
        const std::size_t last = r == segment ? 1 : coordinate.mass_order();
        for (std::size_t k = 0; k <= last; ++k)
            subtract(coordinate, k, raw[k]);
    }
    // Subtract the higher moments of the fixed-p Dirac reference with the
    // stored dimensional coefficients. Order zero above used the exact cut.
    auto power = stock.scaled_mean;
    for (std::size_t k = 2; k <= 3; ++k)
    {
        power = power * stock.scaled_mean;
        auto coefficient = mapping.mass_term(k, block[0]);
        coefficient.exponent += static_cast<int>(k) * stock.exponent;
        const auto term = coefficient.times(power.value);
        term.times(-1).append_to(gap, units);
        term.append_to(magnitudes, units);
        coefficient.times(power.error).append_to(uncertainty, units);
    }

    const auto cubic = mapping.mass_term(3, block[0]);
    const auto in_kg_units = [&](Estimate x, int shift)
    {
        return rounded(
            cubic.times(x.value).in_units(units - shift), cubic.times(x.error).in_units(units - shift) + quantum);
    };
    const auto shape_gap = in_kg_units(stock.gap, 3 * stock.exponent);
    const auto chord = shape_gap + in_kg_units(stock.upper_deficit, stock.exponent);
    const auto native = rounded(gap.value(), uncertainty.value() + 16 * epsilon * magnitudes.value());
    if (native.upper() < 0 || (chord - native).upper() < 0)
        return Reason::InfeasibleMass;
    if (!std::isfinite(native.error) || !std::isfinite(shape_gap.error) || (native - shape_gap).lower() > 0 ||
        (native - shape_gap).upper() < 0)
        return Reason::NativeMassMismatch;
    if (require_positive && !native.positive())
        return Reason::UnresolvedMass;
    return Reason::Accepted;
}

Reason certify_rule(const EqmomPopulationSchema& schema, const EqmomExpandedMoments& state, std::size_t segment,
    bool require_unimodal)
{
    const auto inversion = invert_eqmom_moments(schema, state);
    if (!inversion.valid() || inversion.segments[segment].status != Status::OneKernel)
        return Reason::InversionFailure;
    const auto& component = inversion.segments[segment].components.front();
    if (require_unimodal && !(component.local_mean > component.width && 1 - component.local_mean > component.width))
        return Reason::NonUnimodal;
    try
    {
        (void) build_eqmom_quadrature(schema, state, inversion);
    }
    catch (const std::invalid_argument&)
    {
        return Reason::QuadratureFailure;
    }
    return Reason::Accepted;
}

Reason certify_candidate(const EqmomPopulationSchema& schema, double number, std::span<const double> moles,
    const EqmomExpandedMoments& before, const Stock& stock, const EqmomBetaReductionPolicy* policy,
    EqmomBetaReductionProposal& proposal)
{
    auto& receipt = proposal.receipt;
    const std::size_t r = receipt.segment;
    const auto coordinate = EqmomSegmentCoordinate{schema, r};
    auto expanded = before;
    std::ranges::copy(receipt.new_moments, expanded.segment(schema, r).begin());
    EqmomCompactShapeState compact;
    EqmomExpandedMoments recovered;
    try
    {
        (void) eqmom_pack_moments(schema, number, moles, before);
        compact = eqmom_pack_moments(schema, number, moles, expanded);
        recovered = eqmom_unpack_moments(schema, number, moles, compact);
    }
    catch (const std::invalid_argument&)
    {
        return Reason::PackingFailure;
    }
    std::ranges::copy(recovered.segment(schema, r), receipt.new_moments.begin());
    const bool mass_conserved = certify_mass(receipt, coordinate);
    const auto offset = schema.moment_offset(r);
    for (std::size_t k = 0; k < before.moments.size(); ++k)
        if ((k < offset + 2 || k >= offset + 5) && !same_bits(before.moments[k], recovered.moments[k]))
            return Reason::InvariantChanged;
    if (!mass_conserved)
        return Reason::MassConservation;
    if (policy)
    {
        measure_defects(receipt, stock);
        if (const auto reason = defect_reason(receipt, *policy); reason != Reason::Accepted)
            return reason;
    }
    const bool require_unimodal = policy != nullptr;
    if (const auto reason = certify_rule(schema, recovered, r, require_unimodal); reason != Reason::Accepted)
        return reason;
    if (expanded.moments != recovered.moments)
        if (const auto reason = certify_rule(schema, expanded, r, require_unimodal); reason != Reason::Accepted)
            return reason;
    proposal.candidate.emplace(EqmomBetaReductionCandidate{std::move(recovered), std::move(compact)});
    return Reason::Accepted;
}

bool valid_policy(const EqmomBetaReductionPolicy& policy)
{
    const std::array limits{
        policy.maximum_between_primary_fraction, policy.maximum_raw_defect, policy.maximum_central_defect};
    return std::ranges::all_of(limits, [](double value) { return std::isfinite(value) && value >= 0; });
}

Reason reduce(const EqmomPopulationSchema& schema, double number, std::span<const double> moles,
    const EqmomExpandedMoments& expanded, const EqmomBetaReductionPolicy& policy, EqmomBetaReductionProposal& proposal,
    bool recover_extreme_spike = false)
{
    auto& receipt = proposal.receipt;
    const auto r = receipt.segment;
    if (!valid_policy(policy) || r >= schema.segments().size() || !std::isfinite(number) || number < 0 ||
        expanded.moments.size() != schema.total_moment_width())
        return Reason::InvalidInput;
    const auto& spec = schema.segments()[r];
    if (spec.coordinate != EqmomCoordinateKind::CubeRootPhysicalMass)
        return Reason::UnsupportedCoordinate;
    if (spec.kernel != EqmomKernelKind::Beta)
        return Reason::UnsupportedKernel;
    if (!std::ranges::all_of(expanded.moments, [](double m) { return std::isfinite(m) && m >= 0; }))
        return Reason::InvalidInput;
    try
    {
        (void) schema.scaled_mass(moles);
    }
    catch (const std::invalid_argument&)
    {
        return Reason::InvalidInput;
    }
    std::ranges::copy(expanded.segment(schema, r), receipt.old_moments.begin());
    receipt.new_moments = receipt.old_moments;
    const auto& before = receipt.old_moments;
    const auto fit = invert_eqmom_segment(schema, r, before);
    receipt.predecessor_status = fit.status;
    if (fit.status == Status::Empty)
        return Reason::Empty;
    if (!(before[0] > 0) || (before[1] == 0 && fit.status != Status::EndpointDirac))
        return Reason::InvalidPredecessor;
    if (before[1] > before[0])
        return Reason::InfeasibleMass;

    const auto coordinate = EqmomSegmentCoordinate{schema, r};
    const auto stock = characterize(before, coordinate);
    if (stock.gap.upper() < 0 || stock.upper_deficit.upper() < 0)
        return Reason::InfeasibleMass;
    if (!stock.upper_deficit.positive() && (stock.gap.positive() || before[1] == before[0]))
        return Reason::UpperBernoulliLimit;
    if (fit.status == Status::Dirac || fit.status == Status::EndpointDirac)
    {
        const auto& component = fit.components.front();
        const double first = component.weight * component.local_mean;
        receipt.relative_first_moment_error = relative_error(first, before[1]);
        if (!same_bits(first, before[1]))
            return Reason::DiracFirstMomentChanged;
        if (stock.variance.positive() || stock.gap.positive())
            return Reason::UnresolvedMass;
        if (const auto native = reconcile_native_gap(schema, moles, expanded, r, stock); native != Reason::Accepted)
            return native;
        try
        {
            const auto compact = eqmom_pack_moments(schema, number, moles, expanded);
            const auto recovered = eqmom_unpack_moments(schema, number, moles, compact);
            const auto block = recovered.segment(schema, r);
            if (!same_bits(block[1], before[1]))
                return Reason::DiracFirstMomentChanged;
            return same_bits(block[0], before[0]) ? Reason::LowerJensenBoundary : Reason::InvariantChanged;
        }
        catch (const std::invalid_argument&)
        {
            return Reason::PackingFailure;
        }
    }
    if (fit.status == Status::AtomicPair)
        return Reason::AtomicPair;
    const auto width = solve_width(stock);
    if (width)
    {
        receipt.width = width->value;
        receipt.lambda = stock.mean().value / width->value;
        receipt.nu = stock.complement.value / width->value;
    }
    if (fit.status == Status::OneKernel)
        return Reason::AlreadyOneKernel;
    const bool extreme_spike = recover_extreme_spike && fit.status == Status::NoAdmissibleWidth &&
        eqmom_inversion_detail::is_center_pinned_beta_support_failure(schema, r, before);
    if (!extreme_spike && fit.status != Status::TwoKernels)
    {
        if (fit.status != Status::IllConditioned && fit.status != Status::AmbiguousWidth)
            return Reason::InvalidPredecessor;
        const auto bound = eqmom_inversion_detail::beta_between_primary_bound(schema, r, before);
        if (!bound || *bound > policy.maximum_between_primary_fraction)
            return Reason::InvalidPredecessor;
        receipt.between_primary_fraction = *bound;
    }
    if (!width || !stock.variance.positive() || (!extreme_spike && !stock.fourth.positive()))
        return Reason::UnresolvedMass;
    if (const auto native = reconcile_native_gap(schema, moles, expanded, r, stock, extreme_spike);
        native != Reason::Accepted)
        return native;
    if (!(receipt.lambda > 0 && receipt.nu > 0 && std::isfinite(receipt.lambda) && std::isfinite(receipt.nu)))
        return Reason::NonUnimodal;
    if (!extreme_spike && !(stock.mean().lower() > width->upper && stock.complement.lower() > width->upper))
        return Reason::NonUnimodal;

    if (fit.status == Status::TwoKernels)
        receipt.between_primary_fraction = between_primary_fraction(fit, stock, before[0]);
    receipt.new_moments = beta_block(before, stock.mean().value, receipt.width);
    if (!certify_mass(receipt, coordinate))
        return Reason::MassConservation;
    // The opt-in recovery preserves the native stock even when the computed
    // atomic shoulders leave the segment and the ordinary defect gates cannot apply.
    if (!extreme_spike)
    {
        measure_defects(receipt, stock);
        if (const auto reason = defect_reason(receipt, policy); reason != Reason::Accepted)
            return reason;
    }
    return certify_candidate(schema, number, moles, expanded, stock, extreme_spike ? nullptr : &policy, proposal);
}
} // namespace

EqmomBetaReductionProposal propose_eqmom_mass_preserving_beta1(const EqmomPopulationSchema& schema, double number,
    std::span<const double> species_moles, const EqmomExpandedMoments& expanded, std::size_t segment,
    const EqmomBetaReductionPolicy& policy)
{
    EqmomBetaReductionProposal result;
    result.receipt.segment = segment;
    result.receipt.reason = reduce(schema, number, species_moles, expanded, policy, result);
    return result;
}

bool eqmom_reduction_detail::apply(const EqmomPopulationSchema& schema, double number, std::span<const double> moles,
    const EqmomBetaReductionPolicy& policy, EqmomExpandedMoments& expanded, EqmomCompactShapeState& compact,
    const EqmomFamilyInversion* unresolved)
{
    bool reduced = false;
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
    {
        const auto& spec = schema.segments()[r];
        if (spec.kernel != EqmomKernelKind::Beta || spec.coordinate != EqmomCoordinateKind::CubeRootPhysicalMass ||
            !std::isfinite(spec.upper_mass_kg))
            continue;
        const auto status = unresolved ? unresolved->segments[r].status : Status::InvalidInput;
        if (unresolved && status != Status::IllConditioned && status != Status::AmbiguousWidth &&
            status != Status::NoAdmissibleWidth)
            continue;

        EqmomBetaReductionProposal result;
        result.receipt.segment = r;
        result.receipt.reason =
            reduce(schema, number, moles, expanded, policy, result, status == Status::NoAdmissibleWidth);
        if (result.candidate)
        {
            compact = std::move(result.candidate->compact);
            expanded = std::move(result.candidate->expanded);
            reduced = true;
        }
    }
    return reduced;
}
} // namespace SimpleFluid::Reacting
