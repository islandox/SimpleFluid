#include "equations/EqmomSourceMeasure.hh"

#include "equations/details/EqmomSegmentCoordinate.hh"
#include "utils/CompensatedSum.hh"

#include <boost/math/special_functions/beta.hpp>
#include <boost/math/special_functions/gamma.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace SimpleFluid::Reacting
{
namespace
{
using Binary64 = boost::math::policies::policy<boost::math::policies::promote_double<false>>;
using eqmom_source_detail::MeasureNode;
using Moments = std::array<double, 5>;
using Sums = std::array<detail::CompensatedSum<double>, 5>;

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
            return upper ? boost::math::ibetac(a, b, x, Binary64{}) : boost::math::ibeta(a, b, x, Binary64{});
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

// An integer leading exponent leaves only the smooth factor of the density
// in the endpoint correction after taking the power substitution.
double endpoint_power(double shape)
{
    // Near-integer shapes already resolve on the linear coordinate. A high
    // power on a thin cut can map interior Gaussian nodes to its endpoint.
    const double integer = std::round(shape);
    if (integer >= 1 && std::abs(shape - integer) <= 8 * std::numeric_limits<double>::epsilon() * shape)
        return 1;
    if (shape < 1)
        return 1 / shape;
    if (shape < 4)
        return std::ceil(4 * shape) / shape;
    return 1;
}

struct Panel
{
    Kernel kernel;
    double lo, hi, tail_scale;
    double power = 1, leading_exponent = 0, amplitude = 0;
    bool lower_power = false, cluster_upper = false;

    Panel(Kernel measure, double left, double right, double infinite_scale, bool cluster = false)
        : kernel(measure), lo(left), hi(right), tail_scale(infinite_scale), cluster_upper(cluster)
    {
        const bool upper_power = kernel.beta && hi == 1 && endpoint_power(kernel.b) > 1;
        lower_power = lo == 0 && std::isfinite(hi) && endpoint_power(kernel.a) > 1;
        if (lower_power && upper_power)
            throw std::invalid_argument("EQMOM endpoint regularization requires a split panel.");
        if (lower_power || upper_power)
        {
            const double shape = lower_power ? kernel.a : kernel.b;
            power = endpoint_power(shape);
            leading_exponent = shape < 1 ? 0 : std::ceil(4 * shape) - 1;
            amplitude = kernel.weighted_pdf(lower_power ? hi : lo, hi - lo) * power;
        }
    }

    [[nodiscard]] MeasureNode evaluate(double t) const
    {
        if (!cluster_upper)
            return evaluate_parameter(t);
        // A sliding cut through a zero-origin cubic right donor opens
        // as (hi-x)^(1/3). Pull back the outer rule to a cubic parameter.
        const double distance = 1 - t;
        auto node = evaluate_parameter(std::fma(-distance * distance, distance, 1.));
        node.weight *= 3 * distance * distance;
        return node;
    }

    [[nodiscard]] MeasureNode evaluate_parameter(double t) const
    {
        if (!std::isfinite(hi))
        {
            const double remaining = 1 - t;
            const double x = std::fma(t / remaining, tail_scale, lo);
            if (!std::isfinite(x))
                throw std::invalid_argument("Unrepresentable EQMOM tail quadrature node.");
            return {x, kernel.weighted_pdf(x, tail_scale / (remaining * remaining))};
        }
        if (lower_power)
        {
            const double x = hi * std::pow(t, power);
            const double correction =
                kernel.beta ? (kernel.b - 1) * (std::log1p(-x) - std::log1p(-hi)) : (hi - x) / kernel.scale;
            return {x, amplitude * std::exp(std::fma(leading_exponent, std::log(t), correction))};
        }
        if (power != 1)
        {
            const double x = std::fma(-(1 - lo), std::pow(1 - t, power), 1.0);
            const double correction = (kernel.a - 1) * (std::log(x) - std::log(lo));
            return {x, amplitude * std::exp(std::fma(leading_exponent, std::log1p(-t), correction))};
        }
        const double x = std::fma(hi - lo, t, lo);
        return {x, kernel.weighted_pdf(x, hi - lo)};
    }
};

Moments evaluate_panel(const Panel& panel, double left, double right, double count, std::vector<MeasureNode>* nodes)
{
    Sums sums;
    const double half = (right - left) / 2;
    const double center = std::midpoint(left, right);
    for (std::size_t i = 0; i < gauss_x.size(); ++i)
    {
        for (const double sign : {-1.0, 1.0})
        {
            auto node = panel.evaluate(std::fma(sign * half, gauss_x[i], center));
            node.weight *= (gauss_w[i] * half) * count;
            if (node.weight == 0)
                continue;
            if (!(node.weight > 0) || !(node.local >= panel.lo && node.local <= panel.hi))
                throw std::invalid_argument("Unrepresentable EQMOM measure quadrature.");
            if (nodes != nullptr)
            {
                if ((panel.lo == 0 && node.local == 0) || (panel.kernel.beta && panel.hi == 1 && node.local == 1))
                    throw std::invalid_argument("EQMOM continuous quadrature rounded to a support boundary.");
                nodes->push_back(node);
            }
            add_moments(sums, node.local, node.weight);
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

double interval_probability(const Kernel& kernel, double lo, double hi)
{
    const double lower_hi = kernel.tail(hi, false);
    const double upper_lo = kernel.tail(lo, true);
    const double leading = std::min(lower_hi, upper_lo);
    const double trailing = lower_hi <= upper_lo ? kernel.tail(lo, false) : kernel.tail(hi, true);
    const double difference = leading - trailing;
    if (trailing == 0 || difference > 0.01 * leading)
        return difference;

    // In a narrow interval, subtraction of nearly equal CDF values loses
    // relative accuracy even if both CDF evaluations are individually accurate.
    const Panel panel{kernel, lo, hi, kernel.scale};
    const auto whole = evaluate_panel(panel, 0, 1, 1, nullptr);
    const double left = evaluate_panel(panel, 0, 0.5, 1, nullptr)[0];
    const double right = evaluate_panel(panel, 0.5, 1, 1, nullptr)[0];
    const double split = left + right;
    if (std::abs(whole[0] - split) > 1e-11 * split)
        throw std::invalid_argument("Unresolved EQMOM narrow restriction.");
    return split;
}

void append_panel(const Panel& panel, double left, double right, double count, Moments whole, const Moments& reference,
    double tolerance, double coordinate_roundoff, unsigned depth, std::vector<MeasureNode>& nodes)
{
    const double middle = std::midpoint(left, right);
    const auto first = evaluate_panel(panel, left, middle, count, nullptr);
    const auto second = evaluate_panel(panel, middle, right, count, nullptr);
    Moments split{};
    for (std::size_t k = 0; k < split.size(); ++k)
        split[k] = first[k] + second[k];
    if (converged(split, whole, reference, tolerance, coordinate_roundoff))
    {
        evaluate_panel(panel, left, right, count, &nodes);
        return;
    }
    if (depth == 0)
        throw std::invalid_argument("EQMOM positive quadrature did not converge.");
    append_panel(panel, left, middle, count, first, reference, tolerance / 2, coordinate_roundoff, depth - 1, nodes);
    append_panel(panel, middle, right, count, second, reference, tolerance / 2, coordinate_roundoff, depth - 1, nodes);
}
// Match the independently integrated count and first moment with a
// positive affine tilt of the Gaussian weights. These two orders feed
// the native stock reconstruction. Certify every order after the tilt.
void match_v1_moments(std::vector<MeasureNode>& nodes, const Moments& target, const Moments& raw)
{
    if (!(raw[0] > 0))
        throw std::invalid_argument("EQMOM restricted quadrature has no representable weight.");
    const double mean = raw[1] / raw[0];
    double scale = 0;
    for (const auto& node : nodes)
        scale = std::max(scale, std::abs(node.local - mean));
    const double normalizer = target[0] / raw[0];
    double tilt = 0, center = 0;
    if (scale > 0)
    {
        detail::CompensatedSum<double> first, second;
        for (const auto& node : nodes)
        {
            const double z = (node.local - mean) / scale;
            const double count = node.weight / raw[0];
            first += count * z;
            second += count * z * z;
        }
        center = first.value();
        const double variance = std::fma(-center, center, second.value());
        const double desired = (std::fma(-mean, target[0], target[1]) / target[0]) / scale;
        if (variance > 0)
            tilt = (desired - center) / variance;
    }
    for (auto& node : nodes)
    {
        const double z = scale > 0 ? (node.local - mean) / scale - center : 0;
        const double factor = std::fma(tilt, z, 1.0);
        node.weight *= normalizer * factor;
        if (!(node.weight > 0) || !std::isfinite(node.weight))
            throw std::invalid_argument("EQMOM restricted moment matching cannot preserve positive weights.");
    }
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

    std::vector<double> masses;
    masses.reserve(nodes.size());
    for (const auto& node : nodes)
    {
        const double kg = coordinate.local_to_physical_mass_kg(node.local);
        if (!(std::isfinite(kg) && kg > 0))
            throw std::invalid_argument("EQMOM source quadrature has an unresolved physical abscissa.");
        masses.push_back(kg);
        ScaledMass::product({kg, node.weight}).append_to(raw_mass, units);
    }
    const auto [lo, hi] = std::ranges::minmax_element(masses);
    const double origin = std::midpoint(*lo, *hi), scale = *hi - *lo;
    if (!(scale > 0))
        throw std::invalid_argument("EQMOM continuous source panel has no resolved physical mass variance.");

    for (double& mass : masses)
        mass = (mass - origin) / scale;
    Sum first, second;
    for (std::size_t i = 0; i < nodes.size(); ++i)
        detail::binary64::append_product(first, nodes[i].weight / raw[0], masses[i]);
    const double center = first.value();
    for (std::size_t i = 0; i < nodes.size(); ++i)
    {
        const double z = masses[i] - center;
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
        // Carry the subtotal correction across the subtraction of two
        // independently integrated extensive physical masses.
        Sum residual = exact;
        for (double part : raw_mass.components())
            detail::binary64::append_product(residual, -normalizer, part);
        const double desired = eqmom_coordinate_detail::mass_product_ratio(residual.value(), 1., 1., scale, units);
        tilt = (desired / target[0]) / variance;
    }

    Sum verified;
    for (std::size_t i = 0; i < nodes.size(); ++i)
    {
        auto& node = nodes[i];
        node.weight *= normalizer * std::fma(tilt, masses[i] - center, 1.);
        if (!(std::isfinite(node.weight) && node.weight > 0))
            throw std::invalid_argument("EQMOM physical mass matching cannot certify positive quadrature weights.");
        ScaledMass::product({coordinate.local_to_physical_mass_kg(node.local), node.weight}).append_to(verified, units);
    }
    if (!detail::binary64::close(verified.value(), exact.value(), mass_tolerance))
        throw std::invalid_argument("EQMOM restricted rule does not reproduce the physical kg integral.");
}
} // namespace

#ifndef SIMPLEFLUID_EQMOM_TEST_PROVIDER
std::array<double, 5> eqmom_restricted_moments(
    EqmomKernelKind kind, const EqmomPrimaryComponent& component, double lo, double hi)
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
        auto kernel = kernel_parameters(kind, component);
        const double shape = kernel.a;
        Moments answer{};
        double scale = component.weight;
        for (std::size_t k = 0; k < answer.size(); ++k)
        {
            const double probability = interval_probability(kernel, lo, hi);
            const double index = static_cast<double>(k);
            if (!(probability >= 0 && probability <= 1))
                throw std::invalid_argument("Invalid EQMOM restricted probability.");
            answer[k] = scale * probability;
            if (!std::isfinite(answer[k]))
                throw std::invalid_argument("Unrepresentable EQMOM restricted moment.");
            if (k + 1 < answer.size())
            {
                const double mean = component.local_mean;
                const double width = component.width;
                if (kernel.beta)
                {
                    const double ratio = k == 0       ? mean
                                         : width <= 1 ? std::fma(index, width, mean) / std::fma(index, width, 1.0)
                                                      : (index + mean / width) / (index + 1 / width);
                    scale *= ratio;
                }
                else
                    scale *= std::fma(index, width, mean);
                kernel.a = shape + (index + 1);
            }
        }
        return answer;
    }
    catch (const std::runtime_error& error)
    {
        throw std::invalid_argument(error.what());
    }
}
#endif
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

std::vector<MeasureNode> positive_rule(EqmomKernelKind kind, const EqmomPrimaryComponent& component, double lo,
    double hi, unsigned refinement, const EqmomSegmentCoordinate* coordinate, bool cluster_upper)
{
    const auto reference = eqmom_restricted_moments(kind, component, lo, hi);
    if (!(reference[0] > 0))
    {
        if (std::ranges::any_of(reference, [](double moment) { return moment > 0; }))
            throw std::invalid_argument("EQMOM restricted count underflowed while higher moments remain positive.");
        return {};
    }
    if (component.width == 0)
        return {{component.local_mean, component.weight}};
    if (refinement > 8)
        throw std::invalid_argument("EQMOM measure quadrature refinement exceeds its bound.");

    try
    {
        const auto kernel = kernel_parameters(kind, component);
        const double mean = component.local_mean;
        const double width = component.width;
        const double deviation = kernel.beta ? std::sqrt(mean * (1 - mean)) * std::sqrt(width / (1 + width))
                                             : std::sqrt(mean) * std::sqrt(width);
        std::vector<double> cuts{lo, hi};
        for (const double offset : {-8.0, -2.0, 0.0, 2.0, 8.0})
        {
            const double cut = std::fma(offset, deviation, mean);
            if (lo < cut && cut < hi)
                cuts.push_back(cut);
        }
        if (!kernel.beta && lo < width && width < hi)
            cuts.push_back(width);
        std::ranges::sort(cuts);
        cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());

        constexpr double epsilon = std::numeric_limits<double>::epsilon();
        const double tolerance = std::ldexp(4e-12, -static_cast<int>(refinement));
        // The density varies on the deviation scale, while a rounded
        // abscissa carries error on the mean scale. This floor prevents
        // recursively resolving differences in density evaluation below the
        // coordinate resolution. The final analytic certificate stays tight.
        const double coordinate_roundoff = deviation > 0 ? 8 * epsilon * std::max(1., mean / deviation) : 8 * epsilon;
        const unsigned subdivisions = 1u << refinement;
        std::vector<MeasureNode> nodes;
        for (std::size_t i = 1; i < cuts.size(); ++i)
        {
            const Panel panel{
                kernel, cuts[i - 1], cuts[i], std::max(width, deviation), cluster_upper && i + 1 == cuts.size()};
            for (unsigned j = 0; j < subdivisions; ++j)
            {
                const double left = static_cast<double>(j) / subdivisions;
                const double right = static_cast<double>(j + 1) / subdivisions;
                const auto whole = evaluate_panel(panel, left, right, component.weight, nullptr);
                append_panel(panel, left, right, component.weight, whole, reference,
                    tolerance / (static_cast<double>(cuts.size()) * subdivisions), coordinate_roundoff, 24, nodes);
            }
        }
        Sums sums;
        for (const auto& node : nodes)
            add_moments(sums, node.local, node.weight);
        const auto raw = moments(sums);
        if (!converged(raw, reference, reference, tolerance * 8))
            throw std::invalid_argument("EQMOM positive rule failed restricted-moment reproduction.");
        if (coordinate)
            match_native_moments(nodes, reference, raw, *coordinate);
        else
            match_v1_moments(nodes, reference, raw);
        Sums matched;
        for (const auto& node : nodes)
            add_moments(matched, node.local, node.weight);
        const auto certified = moments(matched);
        if (std::abs(certified[0] - reference[0]) > 16 * epsilon * reference[0] ||
            (!coordinate && std::abs(certified[1] - reference[1]) > 16 * epsilon * reference[1]) ||
            !converged(certified, reference, reference, tolerance * 8))
            throw std::invalid_argument("EQMOM positive rule failed its moment-matched certificate.");
        std::ranges::sort(nodes, {}, &MeasureNode::local);
        return nodes;
    }
    catch (const std::runtime_error& error)
    {
        throw std::invalid_argument(error.what());
    }
}
} // namespace SimpleFluid::Reacting::eqmom_source_detail
