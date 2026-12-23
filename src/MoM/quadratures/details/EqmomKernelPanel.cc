/** @file EqmomKernelPanel.cc
 * @brief Single-panel EQMOM rule selection and stable extensive weights.
 */
#include "MoM/quadratures/details/EqmomKernelPanel.hh"

#include <boost/math/special_functions/beta.hpp>
#include <boost/math/special_functions/gamma.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>

namespace SimpleFluid::Reacting::eqmom_source_detail
{
namespace
{
using Binary64 = boost::math::policies::policy<boost::math::policies::promote_double<false>,
    boost::math::policies::domain_error<boost::math::policies::ignore_error>,
    boost::math::policies::pole_error<boost::math::policies::ignore_error>,
    boost::math::policies::overflow_error<boost::math::policies::ignore_error>,
    boost::math::policies::evaluation_error<boost::math::policies::ignore_error>>;

constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr double unavailable = std::numeric_limits<double>::quiet_NaN();

struct Shape
{
    bool beta;
    double a, b, scale;

    [[nodiscard]] bool interior_peak() const { return a > 1 && (!beta || b > 1); }

    [[nodiscard]] double stationary() const
    {
        if (!beta)
            return a > 1 ? (a - 1) * scale : unavailable;
        if (!((a > 1 && b > 1) || (a < 1 && b < 1)))
            return unavailable;
        const double left = a - 1, right = b - 1;
        return left / (left + right);
    }

    [[nodiscard]] double deviation(double mean) const
    {
        if (!beta)
            return std::sqrt(mean) * std::sqrt(scale);
        return std::sqrt(mean) * std::sqrt(1 - mean) * std::sqrt(scale / (1 + scale));
    }
};

std::optional<Shape> parameters(const PanelRequest& request)
{
    const bool beta = request.kernel == EqmomKernelKind::Beta;
    const auto [count, mean, physical_mean, width] = request.component;
    if ((!beta && request.kernel != EqmomKernelKind::ShiftedGamma) || !(count > 0 && std::isfinite(count)) ||
        !(mean > 0 && std::isfinite(mean)) || !(width > 0 && std::isfinite(width)) ||
        !(request.hi > request.lo && request.lo >= 0 && std::isfinite(request.lo)) ||
        (beta && !(mean < 1 && request.hi <= 1)))
        return {};
    const double a = mean / width, b = beta ? (1 - mean) / width : 1.;
    if (!(a > 0 && b > 0 && std::isfinite(a + b)))
        return {};
    return Shape{beta, a, b, width};
}

struct Point
{
    double local, complement;
};

Point point(double local)
{
    return {local, 1 - local};
}

Point map_point(const PanelRequest& request, double t, bool reflect, bool beta)
{
    const double h = request.hi - request.lo;
    if (!beta)
        return {reflect ? std::fma(-h, t, request.hi) : std::fma(h, t, request.lo), 0.};
    if (reflect)
        return {std::fma(-h, t, request.hi), std::fma(h, t, 1 - request.hi)};
    return {std::fma(h, t, request.lo), std::fma(-h, t, 1 - request.lo)};
}

double log_ratio(double x, double y)
{
    const double t = (x - y) / y;
    if (t > -.75 && std::abs(t) <= 1)
        return std::log1p(t);
    return std::log(x) - std::log(y);
}

double log1pmx(double t)
{
    if (std::abs(t) > .125)
        return std::log1p(t) - t;
    // log(1+t) = 2 atanh(r). Remove the linear term analytically.
    const double r = t / (2 + t), rr = r * r;
    double series = std::fma(rr, 1. / 13, 1. / 11);
    series = std::fma(rr, series, 1. / 9);
    series = std::fma(rr, series, 1. / 7);
    series = std::fma(rr, series, 1. / 5);
    series = std::fma(rr, series, 1. / 3);
    return r * std::fma(2 * rr, series, -t);
}

struct RelativeDensity
{
    RelativeDensity(Shape shape, Point origin) : shape(shape), origin(origin)
    {
        if (shape.beta)
        {
            const double right = (shape.b - 1) * origin.local;
            slope = std::fma(shape.a - 1, origin.complement, -right) - std::fma(shape.b - 1, origin.local, -right);
        }
        else
            slope = std::fma(shape.a - 1, shape.scale, -origin.local);
    }

    [[nodiscard]] double operator()(Point x) const
    {
        if (!shape.beta)
        {
            const double delta = x.local - origin.local;
            const double t = delta / origin.local;
            if (std::abs(t) <= .5)
                return std::fma(shape.a - 1, log1pmx(t), (slope * t) / shape.scale);
            return std::fma(shape.a - 1, log_ratio(x.local, origin.local), -delta / shape.scale);
        }

        const double delta = origin.local > .5 ? origin.complement - x.complement : x.local - origin.local;
        const double left = delta / origin.local, right = -delta / origin.complement;
        if (std::abs(left) <= .5 && std::abs(right) <= .5)
        {
            const double linear = (slope * (delta / std::max(origin.local, origin.complement))) /
                                  std::min(origin.local, origin.complement);
            return std::fma(shape.a - 1, log1pmx(left), std::fma(shape.b - 1, log1pmx(right), linear));
        }
        return std::fma(
            shape.a - 1, log_ratio(x.local, origin.local), (shape.b - 1) * log_ratio(x.complement, origin.complement));
    }

    Shape shape;
    Point origin;
    double slope;
};

Point density_anchor(Shape shape, const PanelRequest& request)
{
    const double mode = shape.stationary();
    if (shape.interior_peak() && mode > request.lo && mode < request.hi)
        return point(mode);
    return {std::midpoint(request.lo, request.hi), std::midpoint(1 - request.hi, 1 - request.lo)};
}

std::optional<PanelPeak> peak_window(Shape shape, const PanelRequest& request)
{
    if (!(shape.interior_peak() && std::isfinite(request.hi)))
        return {};
    const double mode = shape.stationary();
    const double s = shape.deviation(request.component.local_mean);
    if (!(s > 0 && std::isfinite(s) && std::isfinite(mode)) || (request.hi - request.lo) / s < 8 ||
        (mode - request.lo) / s < -2 || (request.hi - mode) / s < -2)
        return {};
    const double lo = std::max(request.lo, std::fma(-6., s, mode));
    const double hi = std::min(request.hi, std::fma(6., s, mode));
    if (!(hi > lo))
        return {};
    return PanelPeak{mode, s, lo, hi};
}

unsigned smooth_order(double variation, double ratio)
{
    if (variation <= 1. / 64 && ratio <= 1. / 8)
        return 4;
    if (variation <= 1. / 4 && ratio <= 1. / 2)
        return 5;
    return variation <= 1 && ratio <= 2 ? 6 : 0;
}

unsigned polynomial_order(double power)
{
    if (power < 1 || power > 8 || std::trunc(power) != power)
        return 0;
    // Degree 4 + power - 1 must be at most 2 * order - 1.
    return std::max(4U, (4U + static_cast<unsigned>(power) + 1U) / 2U);
}

PanelChoice split_panel(const PanelRequest& request, double split)
{
    if (split > request.lo && split < request.hi && std::isfinite(split))
        return {PanelMethod::Reference, 0, split};
    return {};
}

PanelChoice finite_split(Shape shape, const PanelRequest& request)
{
    const double lo = request.lo, hi = request.hi;
    const double stationary = shape.stationary();
    if (stationary > lo && stationary < hi)
        return split_panel(request, stationary);

    if (shape.beta && lo == 0 && hi > .5)
        return split_panel(request, -std::expm1(.5 * std::log1p(-hi)));
    if (shape.beta && hi == 1 && lo < .5)
        return split_panel(request, std::sqrt(lo));
    if (lo > 0 && lo < hi / 16)
        return split_panel(request, std::sqrt(lo) * std::sqrt(hi));
    if (shape.beta && hi < 1 && 1 - hi < (1 - lo) / 16)
        return split_panel(request, 1 - std::sqrt(1 - hi) * std::sqrt(1 - lo));
    if (!shape.beta && lo == 0 && shape.a <= 1)
        return split_panel(request, std::min(shape.scale, std::midpoint(lo, hi)));
    return split_panel(request, std::midpoint(lo, hi));
}

PanelChoice gamma_tail(Shape shape, const PanelRequest& request)
{
    const double a = request.lo / shape.scale;
    const double mode = std::max(shape.a - 1, 0.);
    if (!request.mapped_lower && !request.mapped_upper)
    {
        if (request.lo == 0)
            return {PanelMethod::FullGammaLaguerre, 4};
        if (a >= mode)
        {
            if (const unsigned exact_order = polynomial_order(shape.a))
                return {PanelMethod::ShiftedLaguerre, exact_order};
            // The largest Laguerre abscissa grows with order. A higher
            // order can exceed the variation limit even when a lower one
            // is eligible. Keep the last admissible candidate in that case.
            PanelChoice eligible;
            for (unsigned order : {4U, 5U, 6U})
            {
                SmallRule rule;
                if (!small_laguerre(order, rule))
                    return {};
                const double variation = std::abs(shape.a - 1) * std::log1p(rule.active().back().local / a);
                const auto preferred = smooth_order(variation, 0);
                if (!preferred)
                    break;
                eligible = {PanelMethod::ShiftedLaguerre, order};
                if (preferred <= order)
                    break;
            }
            return eligible;
        }
    }
    return split_panel(request, std::max(std::fma(8., shape.scale, request.lo),
                                    std::fma(8., shape.deviation(request.component.local_mean), mode * shape.scale)));
}

PanelChoice finite_panel(Shape shape, const PanelRequest& request)
{
    const double lo = request.lo, hi = request.hi, h = hi - lo;
    const bool left = lo == 0, right = shape.beta && hi == 1;
    const bool mapped = request.mapped_lower || request.mapped_upper;
    if ((request.mapped_lower && request.mapped_upper) || (request.mapped_lower && right) ||
        (request.mapped_upper && left))
        return split_panel(request, std::midpoint(lo, hi));

    if (shape.beta && left && right)
        return {PanelMethod::FullBetaJacobi, 4};
    if (!mapped && !request.peak && peak_window(shape, request))
        return {PanelMethod::PeakLegendre, 8};

    if (left || right)
    {
        const PanelMethod method = mapped ? PanelMethod::MappedJacobi
                                   : left ? PanelMethod::LeftJacobi
                                          : PanelMethod::RightJacobi;
        if (shape.beta)
        {
            const double remainder_power = right ? shape.a : shape.b;
            if (!mapped)
                if (const unsigned exact_order = polynomial_order(remainder_power))
                    return {method, exact_order};
            if (remainder_power == 1)
                return {method, mapped ? 6U : 4U};
            const double distance = right ? lo : 1 - hi;
            const double variation = std::abs(remainder_power - 1) * (h <= .5 ? -std::log1p(-h) : -std::log(distance));
            if (const unsigned order = smooth_order(variation, h / distance))
                return {method, mapped ? 6U : order};
        }
        else if (const unsigned order = smooth_order(h / shape.scale, 0))
            return {method, mapped ? 6U : order};
        return finite_split(shape, request);
    }

    if (request.peak && !mapped)
        return {PanelMethod::PeakLegendre, 8};
    const auto method = mapped ? PanelMethod::MappedJacobi : PanelMethod::Legendre;
    if (shape.beta && shape.a == 1 && shape.b == 1)
        return {method, mapped ? 6U : 4U};
    const double ratio = shape.beta ? std::max(h / lo, h / (1 - hi)) : h / lo;
    if (ratio <= 2)
    {
        const RelativeDensity relative(shape, density_anchor(shape, request));
        const double lower = relative(point(lo)), upper = relative(point(hi));
        double minimum = std::min(lower, upper), maximum = std::max(lower, upper);
        const double stationary = shape.stationary();
        if (stationary > lo && stationary < hi)
        {
            const double at_stationary = relative(point(stationary));
            minimum = std::min(minimum, at_stationary);
            maximum = std::max(maximum, at_stationary);
        }
        if (const unsigned order = smooth_order(maximum - minimum, ratio))
            return {method, mapped ? 6U : order};
    }
    return finite_split(shape, request);
}

struct BinaryScale
{
    explicit BinaryScale(double value) { fraction = std::frexp(value, &exponent); }

    void multiply(double value)
    {
        int shift = 0;
        fraction *= std::frexp(value, &shift);
        exponent += shift;
    }

    void divide(double value)
    {
        int shift = 0;
        fraction /= std::frexp(value, &shift);
        exponent -= shift;
    }

    [[nodiscard]] double weight(double q, double log_factor) const
    {
        // The remaining binary exponents come from a fixed number of finite
        // doubles. Beyond this range even their product cannot restore a weight.
        if (!(std::abs(log_factor) <= 8192))
            return unavailable;
        int q_exponent = 0;
        const double unit_weight = fraction * std::frexp(q, &q_exponent);
        if (log_factor == 0)
            return std::scalbn(unit_weight, exponent + q_exponent);

        constexpr double ln2 = 0x1.62e42fefa39efp-1, ln2_tail = 0x1.abc9e3b39803fp-56;
        const int shift = static_cast<int>(std::floor(log_factor / ln2));
        const double remainder = std::fma(-shift, ln2_tail, std::fma(-shift, ln2, log_factor));
        return std::scalbn(unit_weight * std::exp(remainder), exponent + q_exponent + shift);
    }

    double fraction;
    int exponent = 0;
};

void density_evaluation(PanelStatistics* stats)
{
    if (stats)
        ++stats->density_evaluations;
}

double beta_pdf(Shape shape, Point x)
{
    return x.local <= x.complement ? boost::math::ibeta_derivative(shape.a, shape.b, x.local, Binary64{})
                                   : boost::math::ibeta_derivative(shape.b, shape.a, x.complement, Binary64{});
}

double log_beta(Shape shape)
{
    return boost::math::lgamma(shape.a, Binary64{}) + boost::math::lgamma(shape.b, Binary64{}) -
           boost::math::lgamma(shape.a + shape.b, Binary64{});
}

double standardized_pdf(Shape shape, Point x, PanelStatistics* stats)
{
    density_evaluation(stats);
    return shape.beta ? beta_pdf(shape, x)
                      : boost::math::gamma_p_derivative(shape.a, x.local / shape.scale, Binary64{});
}

Point alternate_anchor(Shape shape)
{
    if (shape.beta)
    {
        const double shift = shape.interior_peak() ? 1. : 0.;
        const double a = shape.a - shift, b = shape.b - shift, sum = a + b;
        return {a / sum, b / sum};
    }
    return {(shape.interior_peak() ? shape.a - 1 : shape.a) * shape.scale, 0.};
}

double anchor_density(Shape shape, Point x, BinaryScale& base, PanelStatistics* stats)
{
    if (shape.beta && shape.a == 1 && shape.b == 1)
        return 0.;
    const double p = standardized_pdf(shape, x, stats);
    if (std::isnormal(p) && p > 0)
    {
        base.multiply(p);
        return 0.;
    }

    // A normalized tail density can underflow while its extensive weight
    // remains normal. Reference a resolved mode or mean before subtracting
    // large log-Gamma normalizers.
    const Point reference = alternate_anchor(shape);
    if (reference.local > 0 && std::isfinite(reference.local) && (!shape.beta || reference.complement > 0) &&
        (reference.local != x.local || (shape.beta && reference.complement != x.complement)))
    {
        const double q = standardized_pdf(shape, reference, stats);
        if (std::isnormal(q) && q > 0)
        {
            const double relative = RelativeDensity(shape, reference)(x);
            if (std::isfinite(relative))
            {
                base.multiply(q);
                return relative;
            }
        }
    }
    density_evaluation(stats);
    if (shape.beta)
        return std::fma(shape.a - 1, std::log(x.local), (shape.b - 1) * std::log(x.complement)) - log_beta(shape);
    return std::fma(shape.a - 1, log_ratio(x.local, shape.scale), -x.local / shape.scale) -
           boost::math::lgamma(shape.a, Binary64{});
}

bool build_endpoint(Shape shape, const PanelRequest& request, unsigned order, bool reflect, bool mapped,
    GaussianScratch& scratch, SmallRule& rule, PanelStatistics* stats)
{
    if (reflect)
        std::swap(shape.a, shape.b);
    const double h = request.hi - request.lo;
    if (!small_power(order, mapped ? 3 * shape.a : shape.a, scratch, rule))
        return false;
    BinaryScale base(request.component.weight);
    const double rest = reflect ? request.lo : 1 - request.hi;
    double log_base;
    if (shape.beta && shape.b == 1)
        log_base = shape.a * (h <= .5 ? std::log(h) : std::log1p(-rest));
    else
    {
        log_base = anchor_density(shape, {h, rest}, base, stats);
        base.multiply(h);
        base.divide(shape.a);
        if (!shape.beta)
            base.divide(shape.scale);
    }

    if (stats)
        stats->density_evaluations += rule.size;
    for (auto& node : rule.active())
    {
        const double u = node.local, t = mapped ? u * u * u : u;
        const Point x = map_point(request, t, reflect, shape.beta);
        double remainder = 0.;
        if (shape.beta && shape.b != 1)
        {
            const double distance = reflect ? x.local : x.complement;
            remainder = (shape.b - 1) * log_ratio(distance, rest);
        }
        else if (!shape.beta)
            remainder = ((1 - t) * h) / shape.scale;
        node = {x.local, base.weight(node.weight, log_base + remainder)};
    }
    if (reflect)
        std::ranges::reverse(rule.active());
    return true;
}

bool build_finite(Shape shape, const PanelRequest& request, unsigned order, bool mapped, GaussianScratch& scratch,
    SmallRule& rule, PanelStatistics* stats)
{
    if (mapped ? !small_power(order, 3., scratch, rule) : !small_legendre(order, rule))
        return false;

    const bool reflect = mapped ? request.mapped_upper : shape.beta && request.lo >= .5;
    const Point anchor = density_anchor(shape, request);
    const RelativeDensity relative(shape, anchor);
    BinaryScale base(request.component.weight);
    base.multiply(request.hi - request.lo);
    if (!shape.beta)
        base.divide(shape.scale);
    const double log_base = anchor_density(shape, anchor, base, stats);

    if (stats)
        stats->density_evaluations += rule.size;
    for (auto& node : rule.active())
    {
        const double u = node.local, t = mapped ? u * u * u : u;
        const Point x = map_point(request, t, reflect, shape.beta);
        node = {x.local, base.weight(node.weight, log_base + relative(x))};
    }
    if (reflect)
        std::ranges::reverse(rule.active());
    return true;
}

// On a monotone shoulder concentrate nodes at the near end without
// changing the far bound. For distance d from the peak-facing end and
// u = 1 - d/h, u^(p-1) matches the log slope there. Divide out that
// weight in log space. The resulting rule still spans the whole tail.
bool build_shoulder(Shape shape, const PanelRequest& request, unsigned order, GaussianScratch& scratch, SmallRule& rule,
    PanelStatistics* stats)
{
    const double mode = shape.stationary();
    const bool left = request.hi < mode;
    const double edge = left ? request.hi : request.lo;
    const double h = request.hi - request.lo;
    const double slope =
        shape.beta ? (shape.a - 1) / edge - (shape.b - 1) / (1 - edge) : (shape.a - 1) / edge - 1 / shape.scale;
    const double power = std::fma(h, std::abs(slope), 1.);
    if (!(left || request.lo > mode) || !small_power(order, power, scratch, rule))
        return false;
    const Point anchor = point(edge);
    const RelativeDensity relative(shape, anchor);
    BinaryScale base(request.component.weight);
    base.multiply(h);
    base.divide(power);
    if (!shape.beta)
        base.divide(shape.scale);
    const double log_base = anchor_density(shape, anchor, base, stats);
    if (stats)
        stats->density_evaluations += rule.size;
    for (auto& node : rule.active())
    {
        const double t = 1 - node.local;
        const Point x = map_point(request, t, left, shape.beta);
        const double log_factor = std::fma(1 - power, std::log1p(-t), relative(x));
        node = {x.local, base.weight(node.weight, log_base + log_factor)};
    }
    if (!left)
        std::ranges::reverse(rule.active());
    return true;
}

bool build_tail(Shape shape, const PanelRequest& request, unsigned order, SmallRule& rule, PanelStatistics* stats)
{
    if (!small_laguerre(order, rule))
        return false;
    BinaryScale base(request.component.weight);
    const Point anchor{request.lo, 0.};
    const double log_base = anchor_density(shape, anchor, base, stats);
    if (stats)
        stats->density_evaluations += rule.size;
    for (auto& node : rule.active())
    {
        const double t = node.local, y = std::fma(shape.scale, t, request.lo);
        const double remainder = (shape.a - 1) * log_ratio(y, request.lo);
        node = {y, base.weight(node.weight, log_base + remainder)};
    }
    return true;
}
} // namespace

double lifted_beta_weight(double a, double b, double x, double length, int shift)
{
    if (a == 1. && b == 1.)
        return std::scalbn(length, shift);
    BinaryScale scale(length);
    scale.exponent += shift;
    // Preserve the ordinary derivative when it retains its significand.
    const double pdf = boost::math::ibeta_derivative(a, b, x, Binary64{});
    if (std::isnormal(pdf))
        return scale.weight(pdf, 0.);

    // Half powers recover the density in the subnormal range. Keep the
    // Jacobian, normalizer and both squares in separate binary units.
    const double normalizer = boost::math::beta(a, b, Binary64{});
    if (std::isnormal(normalizer))
    {
        const double left = std::pow(x, .5 * (a - 1));
        const double right = std::exp((.5 * (b - 1)) * std::log1p(-x));
        if (std::isnormal(left) && std::isnormal(right))
        {
            scale.multiply(left);
            scale.multiply(left);
            scale.multiply(right);
            scale.multiply(right);
            scale.divide(normalizer);
            return scale.weight(1., 0.);
        }
    }
    // A concentrated kernel can also lose its normalizer. Use the same
    // resolved anchor and relative log density as the adapted panels.
    const double log_factor = anchor_density({true, a, b, 1.}, point(x), scale, nullptr);
    return scale.weight(1., log_factor);
}

std::optional<PanelPeak> kernel_panel_peak(const PanelRequest& request)
{
    if (const auto shape = parameters(request))
        return peak_window(*shape, request);
    return {};
}

PanelChoice choose_kernel_panel(const PanelRequest& request)
{
    const auto shape = parameters(request);
    if (!shape)
        return {};
    return std::isfinite(request.hi) ? finite_panel(*shape, request) : gamma_tail(*shape, request);
}

namespace
{
struct Shoulder
{
    double edge, variation, curvature;
    bool left;
};

std::optional<Shoulder> beta_shoulder(const PanelRequest& r, Shape shape)
{
    if (!shape.beta || !shape.interior_peak() || r.refinement || r.mapped_lower || r.mapped_upper || r.peak)
        return {};
    const double mode = shape.stationary(), h = r.hi - r.lo;
    const bool left = r.hi < mode;
    if (!(left || r.lo > mode))
        return {};
    const double edge = left ? r.hi : r.lo;
    const double a = (shape.a - 1) / edge, b = (shape.b - 1) / (1 - edge);
    const double v = h * std::abs(a - b), q = .5 * h * h * (a / edge + b / (1 - edge));
    if (!(v > 3 && std::isfinite(v) && std::isfinite(q)))
        return {};
    return Shoulder{edge, v, q, left};
}

// The finite panel remains the authority. All tabulated nodes must fit,
// and all five orders must pass against the original two-sided target.
bool beta_laguerre(Shape shape, const PanelRequest& r, unsigned order, SmallRule& rule, PanelStatistics* stats)
{
    const auto side = beta_shoulder(r, shape);
    if (!side || side->variation < 36 || (order != 8 && order != 10) || !small_laguerre(order, rule))
        return false;
    const Point anchor = point(side->edge);
    const RelativeDensity relative(shape, anchor);
    BinaryScale base(r.component.weight);
    base.multiply(r.hi - r.lo);
    base.divide(side->variation);
    const double log_base = anchor_density(shape, anchor, base, stats);
    if (stats)
        stats->density_evaluations += rule.size;
    for (auto& node : rule.active())
    {
        const double t = node.local;
        if (!(t < side->variation))
            return false;
        const auto x = map_point(r, t / side->variation, side->left, true);
        node = {x.local, base.weight(node.weight, log_base + (relative(x) + t))};
    }
    if (side->left)
        std::ranges::reverse(rule.active());
    return true;
}
} // namespace

namespace
{
// Boundary term W x (1-x) f(x) for the integration-by-parts recurrence.
// beta_pdf uses the smaller argument and swaps shapes on reflection.
bool boundary_flux(Shape shape, double count, double x, double& flux, PanelStatistics* stats)
{
    if (x == 0 || x == 1)
    {
        flux = 0;
        return true;
    }
    density_evaluation(stats);
    const double pdf = beta_pdf(shape, point(x));
    if (!(pdf > 0 && std::isnormal(pdf)))
        return false;
    BinaryScale scale(count);
    scale.multiply(pdf);
    scale.multiply(x);
    scale.multiply(1 - x);
    flux = scale.weight(1., 0.);
    return std::isnormal(flux);
}

bool advance_flux(double& flux, double x)
{
    if (flux == 0)
        return true;
    flux *= x;
    return std::isnormal(flux);
}
} // namespace

bool build_peak_wheeler(const PanelRequest& r, unsigned order, const std::array<double, 5>& target, SmallRule& output,
    PanelStatistics* stats)
{
    output.size = 0;
    if ((order != 4 && order != 6) || r.kernel != EqmomKernelKind::Beta || r.refinement || r.mapped_lower ||
        r.mapped_upper || r.peak)
        return false;
    const auto shape = parameters(r);
    if (!shape || !shape->interior_peak() ||
        !std::ranges::all_of(target, [](double x) { return x > 0 && std::isnormal(x); }))
        return false;
    const double c = target[1] / target[0];
    if (!(std::isnormal(c) && r.lo < c && c < r.hi))
        return false;
    double left, right;
    if (!boundary_flux(*shape, r.component.weight, r.lo, left, stats) ||
        !boundary_flux(*shape, r.component.weight, r.hi, right, stats))
        return false;
    constexpr double eps = std::numeric_limits<double>::epsilon();
    constexpr double guard = 4096 * eps;
    using Row = std::array<double, 12>;
    Row moments{};
    std::ranges::copy(target, moments.begin());
    for (unsigned j = 0; j < 2 * order - 1; ++j)
    {
        if (j >= 4)
        {
            const double a = shape->a + j;
            const double subtotal = std::fma(a, moments[j], left);
            const double numerator = subtotal - right;
            if (!std::isnormal(a * moments[j]) || !std::isnormal(numerator) || !(numerator > guard * subtotal))
                return false;
            moments[j + 1] = numerator / (shape->a + shape->b + j);
            if (!std::isnormal(moments[j + 1]))
                return false;
        }
        if (j + 2 < 2 * order && (!advance_flux(left, r.lo) || !advance_flux(right, r.hi)))
            return false;
    }

    // Monomial Wheeler in y=x/c. Reject small pivots relative to the
    // original even moment, including cancellation accumulated in earlier rows.
    std::array<Row, 3> rows{};
    std::array<double, 6> even{};
    double power = 1;
    for (unsigned j = 0; j < 2 * order; ++j)
    {
        const double ratio = moments[j] / target[0];
        if (!std::isnormal(ratio))
            return false;
        const double normalized = ratio / power;
        if (!std::isnormal(normalized))
            return false;
        rows[0][j] = normalized;
        if (j % 2 == 0)
            even[j / 2] = normalized;
        if (j + 1 < 2 * order)
        {
            power *= c;
            if (!std::isnormal(power))
                return false;
        }
    }
    GaussianScratch scratch;
    for (unsigned i = 0; i < order; ++i)
    {
        const auto& previous = rows[(i + 2) % 3];
        const auto& row = rows[i % 3];
        auto& next = rows[(i + 1) % 3];
        if (!(row[i] > guard * even[i] && std::isnormal(row[i])))
            return false;
        const double b = i ? row[i] / previous[i - 1] : 0.;
        const double a = row[i + 1] / row[i] - (i ? previous[i] / previous[i - 1] : 0.);
        if (!(a > 0 && std::isnormal(a)) || (i && !(b > 0 && std::isnormal(b))))
            return false;
        scratch.diagonal[i] = a;
        if (i)
            scratch.off_diagonal[i - 1] = std::sqrt(b);
        for (unsigned j = i + 1; j < 2 * order - i - 1; ++j)
        {
            next[j] = row[j + 1] - a * row[j] - (i ? b * previous[j] : 0.);
            if (!std::isfinite(next[j]))
                return false;
        }
    }
    SmallRule rule;
    if (!small_gaussian_detail::solve_rule(std::span{scratch.diagonal}.first(order),
            std::span{scratch.off_diagonal}.first(order), std::span{scratch.first}.first(order), c, r.hi, target[0],
            rule))
        return false;
    // This checks the solve, not the independence of the higher moments.
    Row actual{};
    double last = r.lo;
    for (const auto& node : rule.active())
    {
        if (!(node.local > last && node.local < r.hi && node.weight > 0 && std::isnormal(node.weight)))
            return false;
        last = node.local;
        double term = node.weight;
        for (unsigned j = 0; j < 2 * order; ++j)
        {
            if (!std::isnormal(term))
                return false;
            actual[j] += term;
            if (j + 1 < 2 * order)
                term *= node.local;
        }
    }
    for (unsigned j = 0; j < 2 * order; ++j)
        if (!(std::abs(actual[j] - moments[j]) <= 256 * eps * moments[j]))
            return false;
    output = rule;
    return true;
}

PanelChoice static_beta_panel(const PanelRequest& r)
{
    const auto shape = parameters(r);
    if (!shape)
        return {};
    const auto side = beta_shoulder(r, *shape);
    if (!side)
        return {};
    const double v = side->variation, q = side->curvature;
    // Work screens only. The relative density varies on the scale h/V.
    if (v >= 36 && q <= .013 * v * v)
        return {PanelMethod::BetaLaguerre, !side->left && q <= .005 * v * v ? 8u : 10u};
    if (r.lo > 0 && r.hi < 1 && q <= 8 && (v <= 15 || (v <= 17 && q >= 3)))
        return {PanelMethod::Legendre, v <= 7 ? 10u : 12u};
    return {};
}

PanelChoice routed_rescue(const PanelRequest& r)
{
    using enum PanelMethod;
    if (r.refinement || r.mapped_lower || r.mapped_upper || !std::isfinite(r.hi))
        return {};
    const auto shape = parameters(r);
    if (!shape)
        return {};
    const double h = r.hi - r.lo;
    const auto first = choose_kernel_panel(r);
    if (first.method == Legendre)
        return {Legendre, 8};
    if (first.method != Reference || !std::isfinite(first.split))
        return {};
    const double mode = shape->stationary(), s = shape->deviation(r.component.local_mean);
    const bool left = r.hi < mode - 4 * s;
    if (shape->interior_peak() && (left || r.lo > mode + 4 * s))
    {
        const double edge = left ? r.hi : r.lo;
        const double slope = (shape->a - 1) / edge - (shape->beta ? (shape->b - 1) / (1 - edge) : 1 / shape->scale);
        const double variation = h * std::abs(slope);
        // A power rule pays for a second eigensolve only on very steep
        // shoulders. For a short interior use the tabulated rule instead.
        if (variation >= 60)
            return {ShoulderJacobi, 8};
        if (variation <= 3 && r.lo > 0 && (!shape->beta || r.hi < 1))
            return {Legendre, 8};
        return {};
    }
    if (h > 4 * s)
        return {};
    return {Legendre, 8, first.split};
}

CandidateStatus build_kernel_panel(const PanelRequest& request, const PanelChoice& choice, GaussianScratch& scratch,
    SmallRule& output, PanelStatistics* stats)
{
    using enum PanelMethod;
    output.size = 0;
    const auto shape = parameters(request);
    if (!shape)
        return CandidateStatus::Unrepresentable;
    if (std::isfinite(choice.split))
        return request.lo < choice.split && choice.split < request.hi ? CandidateStatus::Subdivide
                                                                      : CandidateStatus::Unrepresentable;

    const bool finite = std::isfinite(request.hi);
    const bool left = request.lo == 0, right = shape->beta && request.hi == 1;
    const bool mapped = request.mapped_lower || request.mapped_upper;
    SmallRule rule;
    bool built = false;
    switch (choice.method)
    {
        case FullBetaJacobi:
            if (left && right && !mapped)
                built = small_beta(choice.order, request.component.local_mean, request.component.width, scratch, rule,
                    request.component.weight);
            break;
        case FullGammaLaguerre:
            if (left && !finite && !mapped)
                built = small_gamma(choice.order, request.component.local_mean, request.component.width, scratch, rule,
                    request.component.weight);
            break;
        case LeftJacobi:
        case RightJacobi:
            if (finite && !mapped && (choice.method == LeftJacobi ? left && !right : right && !left))
                built = build_endpoint(
                    *shape, request, choice.order, choice.method == RightJacobi, false, scratch, rule, stats);
            break;
        case Legendre:
        case PeakLegendre:
            if (finite && !left && !right && !mapped &&
                (choice.method == Legendre
                        ? (choice.order <= 6 || choice.order == 8 || choice.order == 10 || choice.order == 12)
                        : request.peak && shape->interior_peak() && choice.order == 8))
                built = build_finite(*shape, request, choice.order, false, scratch, rule, stats);
            break;
        case BetaLaguerre:
            built = beta_laguerre(*shape, request, choice.order, rule, stats);
            break;
        case ShoulderJacobi:
            if (finite && !mapped && shape->interior_peak())
                built = build_shoulder(*shape, request, choice.order, scratch, rule, stats);
            break;
        case ShiftedLaguerre:
            if (choice.order <= 6 && !finite && !left && !mapped &&
                request.lo / shape->scale >= std::max(shape->a - 1, 0.))
                built = build_tail(*shape, request, choice.order, rule, stats);
            break;
        case MappedJacobi:
            if (finite && request.mapped_lower != request.mapped_upper && !(request.mapped_lower && right) &&
                !(request.mapped_upper && left))
            {
                if (left || right)
                    built = build_endpoint(*shape, request, choice.order, right, true, scratch, rule, stats);
                else
                    built = build_finite(*shape, request, choice.order, true, scratch, rule, stats);
            }
            break;
        case Reference:
        case Count:
            return CandidateStatus::UseReference;
    }

    if (!built)
        return CandidateStatus::UseReference;
    double previous = request.lo;
    for (const auto& node : rule.active())
    {
        if (!(node.local > previous && node.local < request.hi && std::isfinite(node.local) && node.weight > 0 &&
                std::isfinite(node.weight)))
            return CandidateStatus::Unrepresentable;
        previous = node.local;
    }
    output = rule;
    return CandidateStatus::Built;
}
} // namespace SimpleFluid::Reacting::eqmom_source_detail
