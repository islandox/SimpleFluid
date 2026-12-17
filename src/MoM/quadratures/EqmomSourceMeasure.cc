#include "MoM/quadratures/EqmomSourceMeasure.hh"

#include "MoM/quadratures/details/EqmomGaussianRule.hh"
#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"
#include "utils/CompensatedSum.hh"

#include <boost/math/special_functions/beta.hpp>
#include <boost/math/special_functions/gamma.hpp>
#include <boost/math/tools/fraction.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>

namespace SimpleFluid::Reacting
{
namespace
{
using Binary64 = boost::math::policies::policy<boost::math::policies::promote_double<false>>;
using eqmom_source_detail::MeasureNode;
using eqmom_source_detail::PositiveRuleCache;
using Moments = std::array<double, 5>;
using MomentRatios = std::array<double, 4>; // E[X^(k+1)] / E[X^k] on full support.
using Sums = std::array<detail::CompensatedSum<double>, 5>;

constexpr double deep_tail = 0x1p-850;

// DiDonato and Morris's continued fraction for x (1-x) f(x) / I_x(a,b).
// The fraction has no tiny probability prefactor. In particular, it never
// steps through a fractional second shape whose tail can underflow before
// the recurrence restores the requested shape.
struct ScaledBetaFraction
{
    using result_type = std::pair<double, double>;
    double a, b, x, offset;
    double n = 0;

    result_type operator()()
    {
        const double m = n++;
        if (m == 0)
            return {0., (a / (a + 1)) * (offset + 1)};
        const double d = a + 2 * m - 1;
        const double r = m * ((b - m) * x / d);
        const double numerator = r * ((a + m - 1) / d) * ((a + b + m - 1) * x);
        const double denominator = m + r + ((a + m) / (d + 2)) * (offset + 1 + m * (2 - x));
        return {numerator, denominator};
    }
};

struct Kernel
{
    bool beta;
    double a, b, scale;

    [[nodiscard]] double weighted_pdf(double x, double jacobian) const
    {
        if (beta)
            return boost::math::ibeta_derivative(a, b, x, Binary64{}) * jacobian;
        const double scaled_x = x / scale;
        if (!std::isfinite(scaled_x))
            return 0;
        return boost::math::gamma_p_derivative(a, scaled_x, Binary64{}) * (jacobian / scale);
    }

    [[nodiscard]] double tail(double x, bool upper) const
    {
        if (x == 0)
            return upper ? 1 : 0;
        if (x == (beta ? 1 : std::numeric_limits<double>::infinity()))
            return upper ? 0 : 1;
        if (beta)
        {
            const double probability =
                upper ? boost::math::ibetac(a, b, x, Binary64{}) : boost::math::ibeta(a, b, x, Binary64{});
            if (probability >= deep_tail)
                return probability;

            // Reflect the upper tail, retaining the small coordinate on
            // either side. A zero CDF can still have a normal density.
            const double p = upper ? b : a, q = upper ? a : b;
            const double u = upper ? 1 - x : x, v = upper ? x : 1 - x;
            const double offset = p * v - q * u;
            if (p <= 1 || offset <= 0)
                return probability;
            const double pdf = weighted_pdf(x, 1.);
            if (pdf == 0)
                return probability;
            ScaledBetaFraction fraction{p, q, u, offset};
            constexpr std::uintmax_t limit = 256;
            auto terms = limit;
            const double ratio =
                boost::math::tools::continued_fraction_b(fraction, std::numeric_limits<double>::epsilon(), terms);
            if (terms == limit || !(ratio > 0 && std::isfinite(ratio)))
                throw std::invalid_argument("Unresolved EQMOM deep Beta tail.");
            return pdf * (u * v) / ratio;
        }
        const double scaled_x = x / scale;
        if (!std::isfinite(scaled_x))
            return upper ? 0 : 1;
        return upper ? boost::math::gamma_q(a, scaled_x, Binary64{}) : boost::math::gamma_p(a, scaled_x, Binary64{});
    }
};

void validate(EqmomKernelKind kind, const EqmomPrimaryComponent& component, double lo, double hi)
{
    const bool beta = kind == EqmomKernelKind::Beta;
    if ((!beta && kind != EqmomKernelKind::ShiftedGamma) || !std::isfinite(component.weight) || component.weight < 0 ||
        !std::isfinite(component.local_mean) || component.local_mean < 0 || !std::isfinite(component.width) ||
        component.width < 0 || !std::isfinite(lo) || lo < 0 || !(hi >= lo) ||
        (beta && (hi > 1 || component.local_mean > 1)) ||
        (component.width > 0 && (component.local_mean == 0 || (beta && component.local_mean == 1))))
        throw std::invalid_argument("Invalid EQMOM component or restriction bounds.");
}

Kernel kernel_parameters(EqmomKernelKind kind, const EqmomPrimaryComponent& component)
{
    const bool beta = kind == EqmomKernelKind::Beta;
    const double a = component.local_mean / component.width;
    const double b = beta ? (1 - component.local_mean) / component.width : 1;
    if (!(a > 0 && b > 0) || !std::isfinite(a) || !std::isfinite(b) || (beta && !std::isfinite(a + b)))
        throw std::invalid_argument("Unrepresentable EQMOM kernel shape.");
    return {beta, a, b, component.width};
}

void add_moments(Sums& sums, double x, double weight)
{
    for (auto& sum : sums)
    {
        if (!std::isfinite(weight))
            throw std::invalid_argument("Unrepresentable EQMOM restricted moment.");
        sum += weight;
        weight *= x;
    }
}

Moments moments(const Sums& sums)
{
    Moments answer{};
    for (std::size_t k = 0; k < answer.size(); ++k)
    {
        answer[k] = sums[k].value();
        if (!std::isfinite(answer[k]) || answer[k] < 0)
            throw std::invalid_argument("Unrepresentable EQMOM restricted moment.");
    }
    return answer;
}

// Positive half of the 16-point Gauss-Legendre rule on [-1, 1].
constexpr std::array gauss_x{0.095012509837637440, 0.28160355077925891, 0.45801677765722739, 0.61787624440264375,
    0.75540440835500303, 0.86563120238783174, 0.94457502307323258, 0.98940093499164993};
constexpr std::array gauss_w{0.18945061045506850, 0.18260341504492359, 0.16915651939500254, 0.14959598881657673,
    0.12462897125553387, 0.095158511682492785, 0.062253523938647893, 0.027152459411754095};

// Integer powers already resolve with Gauss-Legendre in the linear coordinate.
bool needs_endpoint_rule(double shape)
{
    const double integer = std::round(shape);
    return shape < 4 &&
           !(integer >= 1 && std::abs(shape - integer) <= 8 * std::numeric_limits<double>::epsilon() * shape);
}

// log(Gamma(other + shape) / Gamma(other)), for shape in (0, 4).
double log_beta_ratio(double shape, double other)
{
    // Raise a small denominator shape before evaluating the ratio, so a
    // subnormal denominator never requires an unrepresentable inverse.
    if (other < 1)
        return std::log(other) - std::log(other + shape) -
               std::log(boost::math::tgamma_delta_ratio(1 + other, shape, Binary64{}));
    return -std::log(boost::math::tgamma_delta_ratio(other, shape, Binary64{}));
}

/** Normalized Beta(shape, 1) rule and the smooth kernel remainder at one endpoint. */
class EndpointRule
{
public:
    EndpointRule(const Kernel& kernel, bool right, bool cubic = false)
        : shape(right ? kernel.b : kernel.a), other(right ? kernel.a : kernel.b), scale(kernel.scale),
          beta(kernel.beta), reflect(right), large_other(beta && other > 0x1p52),
          log_normalizer(
              (beta && !large_other ? log_beta_ratio(shape, other) : 0.) - boost::math::lgamma(shape + 1, Binary64{}))
    {
        const double power = cubic ? 3 * shape : shape;
        const double width = 1 / (1 + power);
        auto matrix = eqmom_quadrature_detail::shifted_beta_jacobi(nodes.size(), power * width, width);
        const auto first = eqmom_quadrature_detail::first_eigenvector_components(matrix);
        for (std::size_t i = 0; i < nodes.size(); ++i)
        {
            const double u = matrix.diagonal[i];
            const double weight = first[i] * first[i];
            if (!(u > 0 && u < 1 && std::isfinite(weight) && weight > 0))
                throw std::invalid_argument("Unrepresentable EQMOM endpoint quadrature rule.");
            nodes[i] = {u, weight};
        }
    }

    [[nodiscard]] double log_amplitude(double length) const
    {
        if (beta)
        {
            // Beyond this precision the scaled Gamma ratio is other^shape
            // to binary64 accuracy. Combine the scales before taking logs.
            const double scaled = large_other ? length * other : length;
            return std::fma(shape, std::log(scaled), log_normalizer);
        }
        const double ratio = length / scale;
        const double log_ratio = std::isnormal(ratio) ? std::log(ratio) : std::log(length) - std::log(scale);
        return std::fma(shape, log_ratio, log_normalizer);
    }

    [[nodiscard]] double coordinate(double distance) const { return reflect ? 1 - distance : distance; }

    [[nodiscard]] double log_remainder(double distance) const
    {
        return beta ? (other - 1) * std::log1p(-distance) : -distance / scale;
    }

    [[nodiscard]] double weighted_pdf(const Kernel& kernel, double distance, double jacobian) const
    {
        return reflect ? boost::math::ibeta_derivative(shape, other, distance, Binary64{}) * jacobian
                       : kernel.weighted_pdf(distance, jacobian);
    }

    [[nodiscard]] double length(double lo, double hi) const { return reflect ? 1 - lo : hi; }

    std::array<MeasureNode, 6> nodes;

private:
    double shape, other, scale;
    bool beta, reflect, large_other;
    double log_normalizer;
};

struct Panel
{
    Kernel kernel;
    double lo, hi, tail_scale;
    bool cluster_upper;
    const EndpointRule* endpoint;
    bool cluster_lower = false, cubic_endpoint = false;

    [[nodiscard]] double end() const { return endpoint && !cubic_endpoint ? endpoint->length(lo, hi) : 1.; }

    [[nodiscard]] double endpoint_distance(double t) const
    {
        return cubic_endpoint ? endpoint->length(lo, hi) * t * t * t : t;
    }

    [[nodiscard]] MeasureNode evaluate(double t) const
    {
        if (endpoint)
        {
            const double distance = endpoint_distance(t);
            const double jacobian = cubic_endpoint ? (3 * t * t) * endpoint->length(lo, hi) : 1.;
            return {endpoint->coordinate(distance), endpoint->weighted_pdf(kernel, distance, jacobian)};
        }
        double jacobian = 1.;
        double distance = 0., distance_squared = 0.;
        if (cluster_upper)
        {
            // A sliding cut through a zero-origin cubic right donor opens
            // as (hi-x)^(1/3).
            distance = 1 - t;
            distance_squared = distance * distance;
            t = std::fma(-distance_squared, distance, 1.);
            jacobian = 3 * distance * distance;
        }
        else if (cluster_lower)
        {
            jacobian = 3 * t * t;
            t = t * t * t;
        }
        if (!std::isfinite(hi))
        {
            const double remaining = 1 - t;
            const double x = std::fma(t / remaining, tail_scale, lo);
            if (!std::isfinite(x))
                throw std::invalid_argument("Unrepresentable EQMOM tail quadrature node.");
            return {x, kernel.weighted_pdf(x, tail_scale / (remaining * remaining)) * jacobian};
        }
        const double length = hi - lo;
        const double x = std::fma(length, t, lo);
        if (kernel.beta && lo >= .5)
        {
            // Both endpoint complements are exact here. Form the small
            // distance before rounding the abscissa back to the x coordinate.
            const double u =
                cluster_upper ? std::fma(length, distance_squared * distance, 1 - hi) : std::fma(-length, t, 1 - lo);
            return {x, boost::math::ibeta_derivative(kernel.b, kernel.a, u, Binary64{}) * length * jacobian};
        }
        return {x, kernel.weighted_pdf(x, length) * jacobian};
    }
};

/** Cache the endpoint rules across subdivisions and any retry with more interior cuts. */
struct EndpointRules
{
    std::optional<EndpointRule> lower, upper, cubic_lower, cubic_upper;

    template<class Integrate>
    void panels(const Kernel& kernel, double lo, double hi, double tail_scale, bool cluster_upper, Integrate integrate,
        bool mapped_at_lower = false, bool mapped_at_upper = false)
    {
        const bool left = lo == 0 && std::isfinite(hi) && needs_endpoint_rule(kernel.a);
        const bool right = kernel.beta && hi == 1 && needs_endpoint_rule(kernel.b);
        if ((left && (right || cluster_upper || mapped_at_upper)) || (mapped_at_lower && (right || mapped_at_upper)))
        {
            const double mid = std::midpoint(lo, hi);
            if (!(lo < mid && mid < hi))
                throw std::invalid_argument("EQMOM endpoint panel has no representable subdivision.");
            panels(kernel, lo, mid, tail_scale, false, integrate, mapped_at_lower, false);
            panels(kernel, mid, hi, tail_scale, cluster_upper, integrate, false, mapped_at_upper);
            return;
        }
        const bool cubic = (left && mapped_at_lower) || (right && mapped_at_upper);
        auto& lower_rule = cubic ? cubic_lower : lower;
        auto& upper_rule = cubic ? cubic_upper : upper;
        if (left && !lower_rule)
            lower_rule.emplace(kernel, false, cubic);
        if (right && !upper_rule)
            upper_rule.emplace(kernel, true, cubic);
        integrate(Panel{kernel, lo, hi, tail_scale, (cluster_upper || mapped_at_upper) && !right,
            left    ? &*lower_rule
            : right ? &*upper_rule
                    : nullptr,
            mapped_at_lower && !left, cubic});
    }
};

struct PanelNodes
{
    std::array<MeasureNode, 2 * gauss_x.size()> values;
    std::size_t used = 0;
};

Moments evaluate_panel(const Panel& panel, double left, double right, double count, PanelNodes* nodes,
    const MomentRatios* ratios = nullptr)
{
    Sums sums;
    const auto add = [&](MeasureNode node)
    {
        if (node.weight == 0)
            return;
        if (!(node.weight > 0) || !(node.local >= panel.lo && node.local <= panel.hi))
            throw std::invalid_argument("Unrepresentable EQMOM measure quadrature.");
        if (nodes != nullptr)
            nodes->values[nodes->used++] = node;
        if (!ratios)
        {
            add_moments(sums, node.local, node.weight);
            return;
        }

        // x^k f(x) / E[X^k] is the density with first shape a+k.
        // Normalize each power before summing so even a tiny mean has
        // representable probabilities. All orders share the same f(x).
        sums[0] += node.weight;
        for (std::size_t k = 0; k < ratios->size(); ++k)
        {
            node.weight = eqmom_coordinate_detail::mass_product_ratio(node.weight, node.local, 1., (*ratios)[k]);
            sums[k + 1] += node.weight;
        }
    };

    if (panel.endpoint && left == 0)
    {
        const auto& rule = *panel.endpoint;
        const double length = panel.endpoint_distance(right);
        const double log_amplitude = rule.log_amplitude(length) + std::log(count);
        for (const auto& base : rule.nodes)
        {
            const double u = base.local;
            const double distance = length * (panel.cubic_endpoint ? u * u * u : u);
            add({rule.coordinate(distance),
                std::exp(log_amplitude + rule.log_remainder(distance) + std::log(base.weight))});
        }
    }
    else
    {
        const double half = (right - left) / 2;
        const double center = std::midpoint(left, right);
        for (std::size_t i = 0; i < gauss_x.size(); ++i)
        {
            for (const double sign : {-1.0, 1.0})
            {
                const double t = std::fma(sign * half, gauss_x[i], center);
                auto node = panel.evaluate(t);
                node.weight *= (gauss_w[i] * half) * count;
                add(node);
            }
        }
    }
    return moments(sums);
}

bool converged(const Moments& got, const Moments& expected, const Moments& reference, double tolerance,
    double evaluation_roundoff = 8 * std::numeric_limits<double>::epsilon())
{
    for (std::size_t k = 0; k < got.size(); ++k)
    {
        const double rounding = evaluation_roundoff * std::max(got[k], expected[k]);
        if (std::abs(got[k] - expected[k]) > std::fma(tolerance, reference[k], rounding))
            return false;
    }
    return true;
}

bool below_normal(double order)
{
    return order < std::numeric_limits<double>::min();
}

struct SubnormalRestrictionFailure : std::invalid_argument
{
    using std::invalid_argument::invalid_argument;
};

// Keep the shifted one-sided bounds for omission proofs, even when one
// ill-conditioned CDF difference sends the entire restriction to quadrature.
double interval_probability(const Kernel& kernel, double lo, double hi, double& leading, bool& integrate)
{
    const double lower_hi = kernel.tail(hi, false);
    const double upper_lo = kernel.tail(lo, true);
    leading = std::min(lower_hi, upper_lo);
    const double trailing = lower_hi <= upper_lo ? kernel.tail(lo, false) : kernel.tail(hi, true);
    const double difference = leading - trailing;
    // A steep, short interval can pass the usual 1% subtraction test
    // while shape-dependent CDF errors still dominate its mass increment.
    const bool narrow = hi - lo <= 0.01 * lo;
    const double fraction = std::isnormal(leading) && (narrow || (kernel.beta && leading < deep_tail)) ? 0.5 : 0.01;
    if (trailing == 0 || difference > fraction * leading)
        return difference;
    integrate = true;
    return difference;
}

Moments narrow_probabilities(const Kernel& kernel, double lo, double hi, const MomentRatios& ratios,
    const Moments& scales, const Moments& bounds)
{
    EndpointRules rules;
    Sums sums;
    rules.panels(kernel, lo, hi, kernel.scale, false,
        [&](const Panel& panel)
        {
            const double end = panel.end();
            const auto whole = evaluate_panel(panel, 0, end, 1., nullptr, &ratios);
            const auto left = evaluate_panel(panel, 0, end / 2, 1., nullptr, &ratios);
            const auto right = evaluate_panel(panel, end / 2, end, 1., nullptr, &ratios);
            for (std::size_t k = 0; k < sums.size(); ++k)
            {
                const double split = left[k] + right[k];
                if (std::abs(whole[k] - split) > 1e-11 * split)
                {
                    constexpr auto message = "Unresolved EQMOM narrow restriction.";
                    if (below_normal(whole[k]) && below_normal(split) && below_normal(scales[k] * bounds[k]))
                        throw SubnormalRestrictionFailure(message);
                    throw std::invalid_argument(message);
                }
                sums[k] += split;
            }
        });
    return moments(sums);
}

constexpr unsigned maximum_panel_depth = 24;

// Only numerical failures of an otherwise valid panel can omit a proven
// negligible tail. Invalid inputs and unresolved physical support still reject.
struct PanelRuleFailure : std::invalid_argument
{
    using std::invalid_argument::invalid_argument;
};

void append_panel(const Panel& panel, double left, double right, double count, const Moments& whole,
    const PanelNodes& candidates, const Moments& reference, double tolerance, double coordinate_roundoff,
    unsigned depth, std::vector<MeasureNode>& nodes, std::vector<PositiveRuleCache::Decision>* decisions,
    unsigned* negligible_splits_left)
{
    const double middle = std::midpoint(left, right);
    if (!(left < middle && middle < right))
        throw PanelRuleFailure("EQMOM positive quadrature panel has no representable subdivision.");
    PanelNodes left_nodes, right_nodes;
    const auto first = evaluate_panel(panel, left, middle, count, &left_nodes);
    const auto second = evaluate_panel(panel, middle, right, count, &right_nodes);
    Moments split{};
    for (std::size_t k = 0; k < split.size(); ++k)
        split[k] = first[k] + second[k];
    const bool accepted = converged(split, whole, reference, tolerance, coordinate_roundoff);
    if (decisions)
        decisions->push_back({whole, split, maximum_panel_depth - depth, accepted});
    if (accepted)
    {
        // A coarse candidate may round to a support boundary and still subdivide successfully.
        for (std::size_t i = 0; i < candidates.used; ++i)
        {
            const auto& node = candidates.values[i];
            if ((panel.lo == 0 && node.local == 0) || (panel.kernel.beta && panel.hi == 1 && node.local == 1))
                throw std::invalid_argument("EQMOM continuous quadrature rounded to a support boundary.");
            nodes.push_back(node);
        }
        return;
    }
    if (depth == 0)
        throw PanelRuleFailure("EQMOM positive quadrature did not converge.");
    if (negligible_splits_left)
    {
        if (*negligible_splits_left == 0)
            throw PanelRuleFailure("EQMOM negligible tail exhausted its subdivision budget.");
        --*negligible_splits_left;
    }
    append_panel(panel, left, middle, count, first, left_nodes, reference, tolerance / 2, coordinate_roundoff,
        depth - 1, nodes, decisions, negligible_splits_left);
    append_panel(panel, middle, right, count, second, right_nodes, reference, tolerance / 2, coordinate_roundoff,
        depth - 1, nodes, decisions, negligible_splits_left);
}
using eqmom_coordinate_detail::EqmomSegmentCoordinate;
using eqmom_coordinate_detail::ScaledMass;
using eqmom_coordinate_detail::Sum;

void match_native_moments(std::vector<MeasureNode>& nodes, const Moments& target, const Moments& raw,
    const EqmomSegmentCoordinate& coordinate)
{
    if (!(raw[0] > 0) || nodes.empty())
        throw std::invalid_argument("EQMOM restricted quadrature has no representable weight.");
    const int units = coordinate.contraction_exponent(target);
    Sum exact, raw_mass;
    for (std::size_t k = 0; k <= coordinate.mass_order(); ++k)
        coordinate.mass_term(k, target[k]).append_to(exact, units);

    for (auto& node : nodes)
    {
        const double kg = coordinate.local_to_physical_mass_kg(node.local);
        if (!(std::isfinite(kg) && kg > 0))
            throw std::invalid_argument("EQMOM source quadrature has an unresolved physical abscissa.");
        node.mass_kg = kg;
        ScaledMass::product({kg, node.weight}).append_to(raw_mass, units);
    }
    const auto [lo, hi] = std::ranges::minmax_element(nodes, {}, &MeasureNode::mass_kg);
    const double origin = std::midpoint(lo->mass_kg, hi->mass_kg), scale = hi->mass_kg - lo->mass_kg;
    if (!(scale > 0))
        throw std::invalid_argument("EQMOM continuous source panel has no resolved physical mass variance.");

    Sum first, second;
    for (std::size_t i = 0; i < nodes.size(); ++i)
        detail::binary64::append_product(first, nodes[i].weight / raw[0], (nodes[i].mass_kg - origin) / scale);
    const double center = first.value();
    for (std::size_t i = 0; i < nodes.size(); ++i)
    {
        const double z = (nodes[i].mass_kg - origin) / scale - center;
        detail::binary64::append_product(second, nodes[i].weight / raw[0], z * z);
    }
    const double variance = second.value();
    if (!(std::isfinite(variance) && variance > 0))
        throw std::invalid_argument("EQMOM continuous source panel has unresolved centered mass variance.");

    const double normalizer = target[0] / raw[0];
    constexpr double mass_tolerance = 16 * std::numeric_limits<double>::epsilon();
    double tilt = 0;
    if (!detail::binary64::close(raw_mass.value() * normalizer, exact.value(), mass_tolerance))
    {
        Sum residual = exact;
        if (scale <= origin && std::ranges::none_of(target, below_normal))
        {
            // Subtraction of the midpoint is exact across this span.
            // Give both measures the same count before comparing their
            // centered masses, so normalizer roundoff cannot tilt the rule.
            ScaledMass::product({-origin, target[0]}).append_to(residual, units);
            ScaledMass::product({-center, scale, target[0]}).append_to(residual, units);
        }
        else
        {
            // Preserve the extensive subtotal on wide and subnormal panels.
            for (double part : raw_mass.components())
                detail::binary64::append_product(residual, -normalizer, part);
        }
        const double desired = eqmom_coordinate_detail::mass_product_ratio(residual.value(), 1., 1., scale, units);
        tilt = (desired / target[0]) / variance;
    }

    Sum verified;
    for (std::size_t i = 0; i < nodes.size(); ++i)
    {
        auto& node = nodes[i];
        node.weight *= normalizer * std::fma(tilt, (node.mass_kg - origin) / scale - center, 1.);
        if (!(std::isfinite(node.weight) && node.weight > 0))
            throw PanelRuleFailure("EQMOM physical mass matching cannot certify positive quadrature weights.");
        ScaledMass::product({node.mass_kg, node.weight}).append_to(verified, units);
    }
    if (!detail::binary64::close(verified.value(), exact.value(), mass_tolerance))
        throw PanelRuleFailure("EQMOM restricted rule does not reproduce the physical kg integral.");
}

Moments restricted_moments(
    EqmomKernelKind kind, const EqmomPrimaryComponent& component, double lo, double hi, Moments& bounds)
{
    validate(kind, component, lo, hi);
    if (lo == hi || component.weight == 0)
        return {};
    if (component.width == 0)
    {
        Sums sums;
        if (component.local_mean >= lo && component.local_mean < hi)
            add_moments(sums, component.local_mean, component.weight);
        return moments(sums);
    }

    try
    {
        const auto base = kernel_parameters(kind, component);
        auto kernel = base;
        Moments answer{}, scales{};
        MomentRatios ratios{};
        bool integrate = false;
        scales[0] = component.weight;
        const double mean = component.local_mean, width = component.width;
        for (std::size_t k = 0; k < answer.size(); ++k)
        {
            const double index = static_cast<double>(k);
            kernel.a = base.a + index;
            answer[k] = interval_probability(kernel, lo, hi, bounds[k], integrate);
            if (k == ratios.size())
                break;
            if (kernel.beta)
                ratios[k] = k == 0       ? mean
                            : width <= 1 ? std::fma(index, width, mean) / std::fma(index, width, 1.0)
                                         : (index + mean / width) / (index + 1 / width);
            else
                ratios[k] = std::fma(index, width, mean);
            scales[k + 1] = scales[k] * ratios[k];
        }
        if (integrate)
            answer = narrow_probabilities(base, lo, hi, ratios, scales, bounds);
        for (std::size_t k = 0; k < answer.size(); ++k)
        {
            if (!(answer[k] >= 0 && answer[k] <= 1))
                throw std::invalid_argument("Invalid EQMOM restricted probability.");
            answer[k] *= scales[k];
            if (!std::isfinite(answer[k]))
                throw std::invalid_argument("Unrepresentable EQMOM restricted moment.");
        }
        return answer;
    }
    catch (const std::runtime_error& error)
    {
        throw std::invalid_argument(error.what());
    }
}
} // namespace

std::array<double, 5> eqmom_restricted_moments(
    EqmomKernelKind kind, const EqmomPrimaryComponent& component, double lo, double hi)
{
    Moments bounds{};
    return restricted_moments(kind, component, lo, hi, bounds);
}
} // namespace SimpleFluid::Reacting

namespace SimpleFluid::Reacting::eqmom_source_detail
{
double density(EqmomKernelKind kind, const EqmomPrimaryComponent& component, double local)
{
    validate(kind, component, local, local);
    if (!(component.width > 0 && local > 0) || (kind == EqmomKernelKind::Beta && local == 1))
        throw std::invalid_argument("EQMOM density requires a continuous kernel interior point.");
    if (component.weight == 0)
        return 0;
    try
    {
        const double value = component.weight * kernel_parameters(kind, component).weighted_pdf(local, 1);
        if (!(value >= 0) || !std::isfinite(value))
            throw std::invalid_argument("Unrepresentable EQMOM density.");
        return value;
    }
    catch (const std::runtime_error& error)
    {
        throw std::invalid_argument(error.what());
    }
}

namespace
{
bool negligible_tail(const EqmomPrimaryComponent& component, const Moments& bounds)
{
    // Each bound encloses the panel under the kernel with its first shape
    // increased by the order. The positive kg contraction inherits the
    // same relative bound, below 2^-147 of a parent ulp.
    return !below_normal(component.weight) &&
           std::ranges::all_of(bounds, [](double bound) { return bound >= 0 && bound <= 0x1p-200; });
}

bool negligible_subnormal_tail(const EqmomPrimaryComponent& component, const Moments& restricted, const Moments& bounds)
{
    // A large parent can mask near-underflow in the dimensionless tails.
    return negligible_tail(component, bounds) &&
           (std::ranges::any_of(restricted, below_normal) ||
               std::ranges::any_of(bounds, [](double bound) { return bound < deep_tail; }));
}

std::vector<MeasureNode> integrate_positive_rule(EqmomKernelKind kind, const EqmomPrimaryComponent& component,
    double lo, double hi, const EqmomSegmentCoordinate& coordinate, unsigned refinement, bool cluster_upper,
    PositiveRuleCache* cache, bool mapped_at_lower = false, bool mapped_at_upper = false)
{
    bool negligible = false;
    Moments bounds{};
    try
    {
        auto reference = restricted_moments(kind, component, lo, hi, bounds);
        if (!(reference[0] > 0))
        {
            if (std::ranges::any_of(reference, [](double moment) { return moment > 0; }) &&
                !negligible_subnormal_tail(component, reference, bounds))
                throw std::invalid_argument("EQMOM restricted count underflowed while higher moments remain positive.");
            return {};
        }
        if (component.width == 0)
            return {{component.local_mean, component.weight}};
        if (refinement > 8)
            throw std::invalid_argument("EQMOM measure quadrature refinement exceeds its bound.");

        if (below_normal(reference[0]) && negligible_tail(component, bounds))
        {
            // A continuous rule needs two distinct physical masses. Interior
            // cubic nodes cannot use the segment cuts to supply that span.
            double lower_kg = coordinate.local_to_physical_mass_kg(lo);
            double upper_kg = std::isfinite(hi) ? coordinate.local_to_physical_mass_kg(hi) : hi;
            if (lower_kg == 0 || (coordinate.cubic() && lo == 0))
                lower_kg = std::nextafter(lower_kg, std::numeric_limits<double>::infinity());
            if (coordinate.cubic() && kind == EqmomKernelKind::Beta && hi == 1)
                upper_kg = std::nextafter(upper_kg, 0.);
            if (!(lower_kg >= 0 && upper_kg > lower_kg) || (std::isfinite(hi) && !std::isfinite(upper_kg)))
                throw std::invalid_argument("EQMOM continuous source panel has unresolved physical mass bounds.");
            // Decide before quadrature so rounding of subnormal node weights
            // cannot retain one negligible panel while omitting another.
            return {};
        }

        const auto kernel = kernel_parameters(kind, component);
        negligible = negligible_subnormal_tail(component, reference, bounds);
        // Recover even orders that rounded to zero by recomputing the
        // restriction in binary count units, including for eligible tails.
        // Beta moments cannot exceed the parent count. Leave half the
        // positive exponent range for intermediate products.
        double count = component.weight;
        const bool mixed_beta =
            kernel.beta && std::isnormal(reference[0]) && std::ranges::any_of(reference, below_normal);
        const int shift =
            mixed_beta ? std::max(0, std::numeric_limits<double>::max_exponent / 2 - std::ilogb(count)) : 0;
        if (shift)
        {
            auto scaled = component;
            scaled.weight = std::scalbn(count, shift);
            count = scaled.weight;
            reference = eqmom_restricted_moments(kind, scaled, lo, hi);
            // Neighboring restrictions may use different count units.
            cache = nullptr;
        }
        // If a tolerance rounds to zero in this tail, the represented coarse
        // and split moments still need to agree. Bound the subdivision work
        // without changing those comparisons or bypassing successful rules.
        unsigned negligible_splits_left = 64;
        const double mean = component.local_mean;
        const double width = component.width;
        const double deviation = kernel.beta ? std::sqrt(mean * (1 - mean)) * std::sqrt(width / (1 + width))
                                             : std::sqrt(mean) * std::sqrt(width);
        std::vector<double> cuts{lo, hi};
        const auto insert_cut = [&](double offset)
        {
            const double cut = std::fma(offset, deviation, mean);
            if (lo < cut && cut < hi)
                cuts.push_back(cut);
        };
        for (const double offset : {-8.0, -2.0, 0.0, 2.0, 8.0})
            insert_cut(offset);
        if (!kernel.beta && lo < width && width < hi)
            cuts.push_back(width);

        constexpr double epsilon = std::numeric_limits<double>::epsilon();
        const double tolerance = std::ldexp(4e-12, -static_cast<int>(refinement));
        // The density varies on the deviation scale, while a rounded
        // abscissa carries error on the mean scale. This floor prevents
        // recursively resolving differences in density evaluation below the
        // coordinate resolution. The final analytic certificate stays tight.
        const double coordinate_roundoff = deviation > 0 ? 8 * epsilon * std::max(1., mean / deviation) : 8 * epsilon;
        const unsigned subdivisions = 1u << refinement;
        std::vector<MeasureNode> nodes;
        nodes.reserve(2 * gauss_x.size());
        EndpointRules rules;
        const auto integrate = [&]
        {
            std::ranges::sort(cuts);
            cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
            nodes.clear();
            for (std::size_t i = 1; i < cuts.size(); ++i)
            {
                const double left_cut = cuts[i - 1], right_cut = cuts[i];
                const double panel_tolerance = tolerance / (static_cast<double>(cuts.size()) * subdivisions);
                const auto integrate_panel =
                    [&](std::vector<MeasureNode>& output, std::vector<PositiveRuleCache::Decision>* decisions)
                {
                    rules.panels(
                        kernel, left_cut, right_cut, std::max(width, deviation), cluster_upper && i + 1 == cuts.size(),
                        [&](const Panel& panel)
                        {
                            const double end = panel.end();
                            for (unsigned j = 0; j < subdivisions; ++j)
                            {
                                const double left = (static_cast<double>(j) / subdivisions) * end;
                                const double right = (static_cast<double>(j + 1) / subdivisions) * end;
                                PanelNodes candidates;
                                const auto whole = evaluate_panel(panel, left, right, count, &candidates);
                                append_panel(panel, left, right, count, whole, candidates, reference, panel_tolerance,
                                    coordinate_roundoff, maximum_panel_depth, output, decisions,
                                    negligible ? &negligible_splits_left : nullptr);
                            }
                        },
                        mapped_at_lower && i == 1, mapped_at_upper && i + 1 == cuts.size());
                };
                if (!cache || (left_cut == lo && lo != cache->support_lo) ||
                    (right_cut == hi && hi != cache->support_hi))
                {
                    integrate_panel(nodes, nullptr);
                    continue;
                }
                cache->consulted = true;
                auto previous = std::ranges::find_if(
                    cache->panels, [&](const auto& panel) { return panel.lo == left_cut && panel.hi == right_cut; });
                if (previous == cache->panels.end() ||
                    !std::ranges::all_of(previous->decisions,
                        [&](const auto& decision)
                        {
                            return decision.accepted ==
                                   converged(decision.split, decision.whole, reference,
                                       std::ldexp(panel_tolerance, -static_cast<int>(decision.depth)),
                                       coordinate_roundoff);
                        }))
                {
                    PositiveRuleCache::Panel panel{left_cut, right_cut, {}, {}};
                    integrate_panel(panel.nodes, &panel.decisions);
                    ++cache->revision;
                    if (previous == cache->panels.end())
                    {
                        cache->panels.push_back(std::move(panel));
                        previous = std::prev(cache->panels.end());
                    }
                    else
                        *previous = std::move(panel);
                }
                nodes.insert(nodes.end(), previous->nodes.begin(), previous->nodes.end());
            }
            Sums sums;
            for (const auto& node : nodes)
                add_moments(sums, node.local, node.weight);
            return moments(sums);
        };
        auto raw = integrate();
        if (kernel.beta && kernel.a >= 1 && kernel.b >= 1 && !converged(raw, reference, reference, tolerance * 8))
        {
            // For a narrow skewed Beta, both rules on a long outer panel
            // can miss the same tail just beyond eight deviations. Resolve
            // that tail before retrying the unchanged analytic certificate.
            const auto original_cuts = cuts.size();
            for (const double offset : {-32., -16., 16., 32.})
                insert_cut(offset);
            if (cuts.size() > original_cuts)
                raw = integrate();
        }
        if (!converged(raw, reference, reference, tolerance * 8))
            throw PanelRuleFailure("EQMOM positive rule failed restricted-moment reproduction.");
        match_native_moments(nodes, reference, raw, coordinate);
        // Every order is positive on a continuous Beta interval.
        // Coincident underflows cannot certify a normal-count rule.
        if (mixed_beta && reference.back() == 0)
            throw PanelRuleFailure("EQMOM rescaled fourth moment underflowed.");
        Sums matched;
        Sum mass;
        const int units = shift ? coordinate.contraction_exponent(reference) : 0;
        for (auto& node : nodes)
        {
            if (shift)
            {
                node.weight = std::scalbn(node.weight, -shift);
                if (!(node.weight > 0))
                    throw PanelRuleFailure("EQMOM restricted node lost its positive count.");
                ScaledMass::product({node.mass_kg, node.weight}).append_to(mass, units - shift);
            }
            add_moments(matched, node.local, shift ? std::scalbn(node.weight, shift) : node.weight);
        }
        if (shift)
        {
            Sum exact;
            for (std::size_t k = 0; k <= coordinate.mass_order(); ++k)
                coordinate.mass_term(k, reference[k]).append_to(exact, units);
            if (!detail::binary64::close(mass.value(), exact.value(), 16 * epsilon))
                throw PanelRuleFailure("EQMOM rescaled positive rule failed its physical kg certificate.");
        }
        const auto certified = moments(matched);
        if (std::abs(certified[0] - reference[0]) > 16 * epsilon * reference[0] ||
            !converged(certified, reference, reference, tolerance * 8))
            throw PanelRuleFailure("EQMOM positive rule failed its moment-matched certificate.");
        std::ranges::sort(nodes, {}, &MeasureNode::local);
        return nodes;
    }
    catch (const SubnormalRestrictionFailure&)
    {
        if (negligible_tail(component, bounds))
            return {};
        throw;
    }
    catch (const PanelRuleFailure&)
    {
        // Matching can round a subnormal sum off its certificate even
        // after raw convergence. Keep every rule that certifies in full.
        if (negligible)
            return {};
        throw;
    }
    catch (const std::runtime_error& error)
    {
        throw std::invalid_argument(error.what());
    }
}
} // namespace

bool negligible_subnormal_count(EqmomKernelKind kind, const EqmomPrimaryComponent& component, double lo, double hi)
{
    Moments bounds{};
    const auto restricted = restricted_moments(kind, component, lo, hi, bounds);
    return component.width > 0 && below_normal(restricted[0]) && negligible_tail(component, bounds);
}

std::vector<MeasureNode> positive_rule(EqmomKernelKind kind, const EqmomPrimaryComponent& component, double lo,
    double hi, const EqmomSegmentCoordinate& coordinate, unsigned refinement, bool cluster_upper)
{
    return integrate_positive_rule(kind, component, lo, hi, coordinate, refinement, cluster_upper, nullptr);
}

std::vector<MeasureNode> mapped_zero_positive_rule(EqmomKernelKind kind, const EqmomPrimaryComponent& component,
    double lo, double hi, const EqmomSegmentCoordinate& coordinate, bool at_lower, bool at_upper)
{
    return integrate_positive_rule(kind, component, lo, hi, coordinate, 0, false, nullptr, at_lower, at_upper);
}

std::vector<MeasureNode> cached_positive_rule(EqmomKernelKind kind, const EqmomPrimaryComponent& component, double lo,
    double hi, const EqmomSegmentCoordinate& coordinate, PositiveRuleCache& cache)
{
    return integrate_positive_rule(kind, component, lo, hi, coordinate, 0, false, &cache);
}
} // namespace SimpleFluid::Reacting::eqmom_source_detail
