#include "MoM/quadratures/EqmomSourceMeasure.hh"

#include "MoM/quadratures/details/EqmomGaussianRule.hh"
#include "MoM/quadratures/details/EqmomKernelPanel.hh"
#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"
#include "utils/CompensatedSum.hh"

#include <boost/math/special_functions/beta.hpp>
#include <boost/math/special_functions/gamma.hpp>
#include <boost/math/tools/fraction.hpp>

#include <algorithm>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#endif

namespace SimpleFluid::Reacting
{
namespace
{
using Binary64 = boost::math::policies::policy<boost::math::policies::promote_double<false>>;
using eqmom_source_detail::EndpointTailCache;
using eqmom_source_detail::MeasureNode;
using eqmom_source_detail::PanelStatistics;
using eqmom_source_detail::PositiveRuleCache;
using Moments = std::array<double, 5>;
using MomentRatios = std::array<double, 4>; // E[X^(k+1)] / E[X^k] on full support.
using Sums = std::array<detail::CompensatedSum<double>, 5>;

constexpr double deep_tail = 0x1p-850;
// Only the CDF algorithm changes here. Omission and narrow differencing
// continue to use deep_tail.
constexpr double beta_recurrence_tail = 0x1p-700;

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

    [[nodiscard]] double tail(
        double x, bool upper, std::size_t order, EndpointTailCache::Entry* entry, PanelStatistics* stats) const
    {
        if (x == 0)
            return upper ? 1 : 0;
        if (x == (beta ? 1 : std::numeric_limits<double>::infinity()))
            return upper ? 0 : 1;
        const auto index = order * 2 + upper;
        const unsigned bit = 1u << index;
        if (entry && (entry->valid & bit))
        {
            if (stats)
                ++stats->cdf_hits;
            return entry->values[index];
        }
        if (stats)
            ++stats->cdf_misses;
        const double value = evaluate_tail(x, upper, stats);
        if (entry && value >= 0 && value <= 1)
        {
            entry->values[index] = value;
            entry->valid |= bit;
        }
        return value;
    }

    [[nodiscard]] double evaluate_tail(double x, bool upper, PanelStatistics* stats) const
    {
        if (beta)
        {
            const double probability =
                upper ? boost::math::ibetac(a, b, x, Binary64{}) : boost::math::ibeta(a, b, x, Binary64{});
            if (probability >= beta_recurrence_tail)
                return probability;

            // Reflect the upper tail, retaining the small coordinate on
            // either side. A zero CDF can still have a normal density.
            const double p = upper ? b : a, q = upper ? a : b;
            const double u = upper ? 1 - x : x, v = upper ? x : 1 - x;
            // Boost's small-second-shape recurrence can lose bits in the
            // fractional prefix before summing back to a normal tail.
            // Include its integer shortcut, which also starts with a power.
            const bool small_shape_step = p > 15 && q > 1 && q < 40 && q * u > .7;
            if (probability >= deep_tail && !small_shape_step)
                return probability;
            const double offset = p * v - q * u;
            if (p <= 1 || offset <= 0)
                return probability;
            if (stats)
            {
                ++stats->density_evaluations;
                ++stats->target_evaluations;
            }
            // An extreme reflected shape can overflow the derivative's
            // intermediate 1/(u*v) times sqrt(p). For
            // z = p*v < 1024 and q < 40 the log correction to the scaled
            // Gamma density is bounded by (z*z + q*q)/p < 2^-491.
            const double pdf = small_shape_step && p > 0x1p512 && p * v < 1024
                                   ? p * boost::math::gamma_p_derivative(q, p * v, Binary64{})
                                   : weighted_pdf(x, 1.);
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

[[gnu::flatten]] void add_moments(Sums& sums, double x, double weight)
{
    const auto append = [&](auto& sum)
    {
        if (!std::isfinite(weight))
            throw std::invalid_argument("Unrepresentable EQMOM restricted moment.");
        sum += weight;
    };
    append(sums[0]);
    weight *= x;
    append(sums[1]);
    weight *= x;
    append(sums[2]);
    weight *= x;
    append(sums[3]);
    weight *= x;
    append(sums[4]);
    // The original loop also evaluated this final product (FP exceptions).
    [[maybe_unused]] const volatile double last = weight * x;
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

struct KronrodNode
{
    double x, gauss, kronrod;
};

// G7 is embedded at the odd indices of the symmetric K15 rule.
constexpr std::array<KronrodNode, 15> kronrod_nodes{{
    {-0.9914553711208126, 0., 0.022935322010529224},
    {-0.9491079123427585, 0.1294849661688697, 0.06309209262997856},
    {-0.8648644233597691, 0., 0.10479001032225019},
    {-0.7415311855993945, 0.27970539148927664, 0.14065325971552592},
    {-0.5860872354676911, 0., 0.1690047266392679},
    {-0.4058451513773972, 0.3818300505051189, 0.19035057806478542},
    {-0.20778495500789848, 0., 0.20443294007529889},
    {0., 0.4179591836734694, 0.20948214108472782},
    {0.20778495500789848, 0., 0.20443294007529889},
    {0.4058451513773972, 0.3818300505051189, 0.19035057806478542},
    {0.5860872354676911, 0., 0.1690047266392679},
    {0.7415311855993945, 0.27970539148927664, 0.14065325971552592},
    {0.8648644233597691, 0., 0.10479001032225019},
    {0.9491079123427585, 0.1294849661688697, 0.06309209262997856},
    {0.9914553711208126, 0., 0.022935322010529224},
}};

static_assert(
    []
    {
        std::array<double, 14> gauss{};
        std::array<double, 24> kronrod{};
        double previous = -1.;
        for (std::size_t i = 0; i < kronrod_nodes.size(); ++i)
        {
            const auto [x, g, k] = kronrod_nodes[i];
            const auto mirror = kronrod_nodes[kronrod_nodes.size() - 1 - i];
            if (!(previous < x && x < 1. && k > 0. && (i % 2 ? g > 0. : g == 0.) && x == -mirror.x &&
                    g == mirror.gauss && k == mirror.kronrod))
                return false;
            previous = x;
            double power = 1.;
            for (std::size_t order = 0; order < kronrod.size(); ++order)
            {
                kronrod[order] += k * power;
                if (order < gauss.size())
                    gauss[order] += g * power;
                power *= x;
            }
        }
        constexpr double tolerance = 8 * std::numeric_limits<double>::epsilon();
        for (std::size_t order = 0; order < kronrod.size(); ++order)
        {
            const double exact = order % 2 ? 0. : 2. / static_cast<double>(order + 1);
            if (const double residual = kronrod[order] - exact; residual < -tolerance || residual > tolerance)
                return false;
            if (order < gauss.size())
                if (const double residual = gauss[order] - exact; residual < -tolerance || residual > tolerance)
                    return false;
        }
        return true;
    }());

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
    int density_shift = 0;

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
            if (density_shift)
                return {x,
                    eqmom_source_detail::lifted_beta_weight(kernel.b, kernel.a, u, length, density_shift) * jacobian};
            return {x, boost::math::ibeta_derivative(kernel.b, kernel.a, u, Binary64{}) * length * jacobian};
        }
        if (density_shift)
        {
            if (kernel.beta)
                return {x,
                    eqmom_source_detail::lifted_beta_weight(kernel.a, kernel.b, x, length, density_shift) * jacobian};
            const auto density = boost::math::gamma_p_derivative(kernel.a, x / kernel.scale, Binary64{});
            return {x, eqmom_coordinate_detail::mass_product_ratio(density, length, 1., kernel.scale, density_shift) *
                           jacobian};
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
    const MomentRatios* ratios = nullptr, PanelStatistics* stats = nullptr)
{
    if (stats)
    {
        const auto order = panel.endpoint && left == 0 ? panel.endpoint->nodes.size() : 2 * gauss_x.size();
        ++stats->orders[order];
        stats->density_evaluations += order;
        if (ratios)
            stats->target_evaluations += order;
    }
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
                if (panel.density_shift && !ratios)
                    node.weight = eqmom_coordinate_detail::mass_product_ratio(
                        gauss_w[i] * half, count, node.weight, 1., -panel.density_shift);
                else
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

bool evaluate_kronrod(
    const Panel& panel, double count, PanelNodes& nodes, Moments& gauss, Moments& kronrod, PanelStatistics* stats)
{
    if (stats)
        ++stats->orders[kronrod_nodes.size()];
    Sums gs, ks;
    double previous = panel.lo;
    for (const auto [x, g, k] : kronrod_nodes)
    {
        if (stats)
            ++stats->density_evaluations;
        auto node = panel.evaluate(std::fma(.5, x, .5));
        if (!(previous < node.local && node.local < panel.hi))
            return false;
        previous = node.local;
        if (g > 0.)
        {
            const double weight = node.weight * ((g * .5) * count);
            if (!(weight > 0. && std::isfinite(weight)))
                return false;
            add_moments(gs, node.local, weight);
        }
        node.weight *= (k * .5) * count;
        if (!(node.weight > 0. && std::isfinite(node.weight)))
            return false;
        add_moments(ks, node.local, node.weight);
        nodes.values[nodes.used++] = node;
    }
    gauss = moments(gs);
    kronrod = moments(ks);
    const auto finite = [](double value) { return std::isfinite(value); };
    return std::ranges::all_of(gauss, finite) && std::ranges::all_of(kronrod, finite);
}

bool below_normal(double order)
{
    return order < std::numeric_limits<double>::min();
}

struct SubnormalRestrictionFailure : std::invalid_argument
{
    using std::invalid_argument::invalid_argument;
};

// Bind both endpoints before the order loop. A colliding upper endpoint
// must not replace the lower endpoint while the restriction is in flight.
EndpointTailCache::Entry* bind_endpoint(EndpointTailCache& cache, const Kernel& base, double x, int rounding,
    const EndpointTailCache::Entry* pinned = nullptr)
{
    if (x == 0 || (base.beta && x == 1) || !std::isfinite(x))
        return nullptr;
    const auto bits = [](double v) { return std::bit_cast<std::uint64_t>(v); };
    const EndpointTailCache::Key key{bits(base.a), bits(base.b), bits(base.scale), bits(x), rounding,
        base.beta ? EndpointTailCache::Guard::FractionalBeta : EndpointTailCache::Guard::Gamma};
    const auto hash = (key.x ^ std::rotl(key.a, 17) ^ std::rotl(key.b, 39)) * 0x9e3779b97f4a7c15ULL;
    auto& set = cache.sets[hash >> 60];
    for (auto& entry : set)
        if (entry.valid && entry.key == key)
            return &entry;
    const unsigned preferred = !set[0].valid ? 0 : !set[1].valid ? 1 : (hash >> 59) & 1;
    auto& victim = set[&set[preferred] == pinned ? 1 - preferred : preferred];
    victim.valid = 0;
    victim.key = key;
    return &victim;
}

// Keep the shifted one-sided bounds for omission proofs, even when one
// ill-conditioned CDF difference sends the entire restriction to quadrature.
double interval_probability(const Kernel& kernel, double lo, double hi, double& leading, bool& integrate,
    PanelStatistics* stats, std::size_t order, EndpointTailCache::Entry* lower, EndpointTailCache::Entry* upper)
{
    const double lower_hi = kernel.tail(hi, false, order, upper, stats);
    const double upper_lo = kernel.tail(lo, true, order, lower, stats);
    leading = std::min(lower_hi, upper_lo);
    const double trailing =
        lower_hi <= upper_lo ? kernel.tail(lo, false, order, lower, stats) : kernel.tail(hi, true, order, upper, stats);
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

// Only interior panels can have a nonzero trailing CDF. Keep the direct
// Gamma test when its enclosing tail is already subnormal: lifting the
// Jacobian cannot restore precision in the standardized derivative.
int narrow_shift(const Kernel& kernel, const Moments& bounds, double count)
{
    if (bounds.front() >= 0x1p-900 || (!kernel.beta && below_normal(bounds.front())))
        return 0;
    // The five normalized integrals are bounded by one. A large parent
    // can recover an otherwise invisible higher order, so include its
    // exponent in the common lift (at most 1023 for a finite count).
    return std::max(std::numeric_limits<double>::max_exponent / 2, std::ilogb(count));
}

Moments narrow_probabilities(const Kernel& kernel, double lo, double hi, const MomentRatios& ratios,
    const Moments& scales, const Moments& bounds, int shift, PanelStatistics* stats)
{
    EndpointRules rules;
    Sums sums;
    rules.panels(kernel, lo, hi, kernel.scale, false,
        [&](Panel panel)
        {
            panel.density_shift = shift;
            const double end = panel.end();
            const auto whole = evaluate_panel(panel, 0, end, 1., nullptr, &ratios, stats);
            const auto left = evaluate_panel(panel, 0, end / 2, 1., nullptr, &ratios, stats);
            const auto right = evaluate_panel(panel, end / 2, end, 1., nullptr, &ratios, stats);
            for (std::size_t k = 0; k < sums.size(); ++k)
            {
                const double split = left[k] + right[k];
                if (std::abs(whole[k] - split) > 1e-11 * split)
                {
                    constexpr auto message = "Unresolved EQMOM narrow restriction.";
                    const double minimum = std::scalbn(std::numeric_limits<double>::min(), shift);
                    if (whole[k] < minimum && split < minimum && below_normal(scales[k] * bounds[k]))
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
    unsigned* negligible_splits_left, PanelStatistics* stats)
{
    const double middle = std::midpoint(left, right);
    if (!(left < middle && middle < right))
        throw PanelRuleFailure("EQMOM positive quadrature panel has no representable subdivision.");
    PanelNodes left_nodes, right_nodes;
    const auto first = evaluate_panel(panel, left, middle, count, &left_nodes, nullptr, stats);
    const auto second = evaluate_panel(panel, middle, right, count, &right_nodes, nullptr, stats);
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
        depth - 1, nodes, decisions, negligible_splits_left, stats);
    append_panel(panel, middle, right, count, second, right_nodes, reference, tolerance / 2, coordinate_roundoff,
        depth - 1, nodes, decisions, negligible_splits_left, stats);
}

void append_kronrod_root(const Panel& panel, double count, const Moments& reference, double tolerance,
    double coordinate_roundoff, std::vector<MeasureNode>& output, std::vector<PositiveRuleCache::Decision>* decisions,
    PanelStatistics* stats)
{
    PanelNodes nodes;
    Moments gauss, kronrod;
    const bool valid = evaluate_kronrod(panel, count, nodes, gauss, kronrod, stats);
    if (valid)
    {
        const bool accepted = converged(kronrod, gauss, reference, tolerance, coordinate_roundoff);
        if (decisions)
            decisions->push_back({gauss, kronrod, 0, accepted});
        if (accepted)
        {
            output.insert(output.end(), nodes.values.begin(), nodes.values.begin() + nodes.used);
            return;
        }
    }

    nodes.used = 0;
    const auto whole = evaluate_panel(panel, 0., 1., count, &nodes, nullptr, stats);
    if (valid && nodes.used == nodes.values.size() &&
        std::ranges::all_of(
            nodes.values, [&](const auto& node) { return panel.lo < node.local && node.local < panel.hi; }) &&
        std::ranges::all_of(whole, [](double value) { return std::isfinite(value); }))
    {
        const bool accepted = converged(whole, kronrod, reference, tolerance, coordinate_roundoff);
        if (decisions)
            decisions->push_back({kronrod, whole, 0, accepted});
        if (accepted)
        {
            output.insert(output.end(), nodes.values.begin(), nodes.values.end());
            return;
        }
    }
    append_panel(panel, 0., 1., count, whole, nodes, reference, tolerance, coordinate_roundoff, maximum_panel_depth,
        output, decisions, nullptr, stats);
}

using eqmom_coordinate_detail::EqmomSegmentCoordinate;
using eqmom_coordinate_detail::ScaledMass;
using eqmom_coordinate_detail::Sum;

struct PhysicalRuleFailure : PanelRuleFailure
{
    using PanelRuleFailure::PanelRuleFailure;
};

void match_native_moments(std::span<MeasureNode> nodes, const Moments& target, const Moments& raw,
    const EqmomSegmentCoordinate& coordinate, PanelStatistics* stats)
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
        ScaledMass::positive_product(kg, node.weight).append_to(raw_mass, units);
    }
    const auto [lo, hi] = std::ranges::minmax_element(nodes, {}, &MeasureNode::mass_kg);
    const double origin = std::midpoint(lo->mass_kg, hi->mass_kg), scale = hi->mass_kg - lo->mass_kg;
    if (!(scale > 0))
        throw std::invalid_argument("EQMOM continuous source panel has no resolved physical mass variance.");

    struct Quotients
    {
        double weight, offset;
    };
    std::array<Quotients, 16> rounded;
    const bool small = nodes.size() <= rounded.size();
    Sum first, second;
    for (std::size_t i = 0; i < nodes.size(); ++i)
    {
        const double weight = nodes[i].weight / raw[0], offset = (nodes[i].mass_kg - origin) / scale;
        if (small)
            rounded[i] = {weight, offset};
        detail::binary64::append_product(first, weight, offset);
    }
    const double center = first.value();
    const auto centered = [&](std::size_t i)
    { return (small ? rounded[i].offset : (nodes[i].mass_kg - origin) / scale) - center; };
    for (std::size_t i = 0; i < nodes.size(); ++i)
    {
        const double z = centered(i);
        detail::binary64::append_product(second, small ? rounded[i].weight : nodes[i].weight / raw[0], z * z);
    }
    const double variance = second.value();
    if (!(std::isfinite(variance) && variance > 0))
        throw std::invalid_argument("EQMOM continuous source panel has unresolved centered mass variance.");

    const double normalizer = target[0] / raw[0];
    constexpr double mass_tolerance = 16 * std::numeric_limits<double>::epsilon();
    const auto accumulate = [units](Sum& sum, double kg, double weight)
    {
        if (!(std::isfinite(weight) && weight > 0))
            throw PanelRuleFailure("EQMOM physical mass matching cannot certify positive quadrature weights.");
        ScaledMass::positive_product(kg, weight).append_to(sum, units);
    };
    if (detail::binary64::close(raw_mass.value() * normalizer, exact.value(), mass_tolerance))
    {
        // Rounding each normalized weight can move the sum across the kg gate.
        // Keep the originals for the same centered correction used below.
        Sum verified;
        for (const auto& node : nodes)
            accumulate(verified, node.mass_kg, node.weight * normalizer);
        if (detail::binary64::close(verified.value(), exact.value(), mass_tolerance))
        {
            for (auto& node : nodes)
                node.weight *= normalizer;
            return;
        }
    }

    const double tilt = [&]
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
        return (desired / target[0]) / variance;
    }();

    if (stats)
        stats->max_relative_tilt = std::max(
            stats->max_relative_tilt, std::abs(tilt) * std::max(std::abs((lo->mass_kg - origin) / scale - center),
                                                           std::abs((hi->mass_kg - origin) / scale - center)));
    Sum verified;
    for (std::size_t i = 0; i < nodes.size(); ++i)
    {
        auto& node = nodes[i];
        node.weight *= normalizer * std::fma(tilt, centered(i), 1.);
        accumulate(verified, node.mass_kg, node.weight);
    }
    if (!detail::binary64::close(verified.value(), exact.value(), mass_tolerance))
        throw PhysicalRuleFailure("EQMOM restricted rule does not reproduce the physical kg integral.");
}

Moments restricted_moments(EqmomKernelKind kind, const EqmomPrimaryComponent& component, double lo, double hi,
    Moments& bounds, bool* narrow = nullptr, PanelStatistics* stats = nullptr, EndpointTailCache* tails = nullptr)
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
        EndpointTailCache::Entry *lower = nullptr, *upper = nullptr;
        if (tails)
        {
            int rounding = std::fegetround();
#if defined(__x86_64__) || defined(__i386__)
            // Include the lane's SSE rounding, DAZ and FTZ controls, excluding sticky exceptions.
            rounding |= static_cast<int>((_mm_getcsr() & 0xe040u) << 12);
#endif
            lower = bind_endpoint(*tails, base, lo, rounding);
            upper = bind_endpoint(*tails, base, hi, rounding, lower);
        }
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
            answer[k] = interval_probability(kernel, lo, hi, bounds[k], integrate, stats, k, lower, upper);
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
        const int shift = integrate ? narrow_shift(base, bounds, component.weight) : 0;
        if (integrate)
        {
            if (narrow)
                *narrow = true;
            if (stats)
                ++stats->narrow_targets;
            answer = narrow_probabilities(base, lo, hi, ratios, scales, bounds, shift, stats);
        }
        const double unit = shift ? std::scalbn(1., shift) : 1.;
        for (std::size_t k = 0; k < answer.size(); ++k)
        {
            if (!(answer[k] >= 0 && answer[k] <= unit))
                throw std::invalid_argument("Invalid EQMOM restricted probability.");
            // Apply the extensive scale before restoring the final exponent.
            answer[k] = shift ? eqmom_coordinate_detail::mass_product_ratio(answer[k], scales[k], 1., 1., -shift)
                              : answer[k] * scales[k];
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
bool k15_enabled()
{
    const auto* flag = std::getenv("SIMPLEFLUID_EQMOM_K15");
    return flag && flag[0] == '1' && flag[1] == '\0';
}

Moments cached_restricted_moments(EqmomKernelKind kind, const EqmomPrimaryComponent& component, double lo, double hi,
    EndpointTailCache& tails, PanelStatistics* stats)
{
    Moments bounds{};
    return restricted_moments(kind, component, lo, hi, bounds, nullptr, stats, &tails);
}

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

// Both policies share the same correction order, physical kg certificate,
// restoration of raised weights and post-match five-order checks.
bool match_and_certify(std::span<MeasureNode> nodes, const Moments& reference, const Moments& raw,
    const EqmomSegmentCoordinate& coordinate, double tolerance, int shift, bool mixed_beta, PanelStatistics* stats,
    PanelFailure* failure = nullptr)
{
    constexpr double epsilon = std::numeric_limits<double>::epsilon();
    match_native_moments(nodes, reference, raw, coordinate, stats);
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
            ScaledMass::positive_product(node.mass_kg, node.weight).append_to(mass, units - shift);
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
    if (std::abs(certified[0] - reference[0]) > 16 * epsilon * reference[0])
    {
        if (failure)
            *failure = PanelFailure::CountMismatch;
        return false;
    }
    if (!converged(certified, reference, reference, tolerance * 8))
    {
        if (failure)
            *failure = PanelFailure::FiveOrders;
        return false;
    }
    std::ranges::sort(nodes, {}, &MeasureNode::local);
    return true;
}

std::vector<MeasureNode> integrate_positive_rule(EqmomKernelKind kind, const EqmomPrimaryComponent& component,
    double lo, double hi, const EqmomSegmentCoordinate& coordinate, unsigned refinement, bool cluster_upper,
    PositiveRuleCache* cache, bool mapped_at_lower, bool mapped_at_upper, PositiveRulePolicy policy,
    PanelStatistics* stats, bool routed = false, EndpointTailCache* tails = nullptr,
    LegacyReason reason = LegacyReason::Count, bool retention = false, WheelerTrial* trial = nullptr);

// All temporary panels belong to one restriction. Only the final, globally
// matched vector can leave the builder. In particular no child is normalized
// against a rounded fraction of the parent.
class AdaptedRestriction
{
    EndpointTailCache* tails;
    GaussianScratch scratch{};
    SmallRule single{};
    Moments single_raw{};
    std::vector<MeasureNode> nodes;
    PanelStatistics* stats;
    const EqmomSegmentCoordinate& coordinate;
    const Moments& reference;
    double tolerance;
    // Stop speculative subdivision before a very steep shoulder can build
    // a large tree. The reference integrator retains its own original limits.
    unsigned splits_left;
    bool routed;
    bool collision = false;
    bool static_trial = false; // A static miss goes straight to the certified reference.
    PanelFailure failure = PanelFailure::Budget;

    bool reject(PanelFailure why)
    {
        failure = why;
        return false;
    }

    static PanelRequest child(const PanelRequest& parent, double lo, double hi, bool peak)
    {
        return {parent.kernel, parent.component, lo, hi, parent.refinement, parent.mapped_lower && lo == parent.lo,
            parent.mapped_upper && hi == parent.hi, peak};
    }

    bool build(const PanelRequest& r, const PanelChoice& choice, SmallRule& rule)
    {
        if (stats)
        {
            ++stats->attempts;
            ++stats->methods[static_cast<std::size_t>(choice.method)];
            ++stats->orders[choice.order];
        }
        return build_kernel_panel(r, choice, scratch, rule, stats) == CandidateStatus::Built ||
               reject(PanelFailure::Build);
    }

    // A narrow target already uses its own GL16 whole/split check. Also
    // compare the adapted candidate to two half panels, never to itself.
    bool split_check(const PanelRequest& r, unsigned order, const Moments& raw, const Moments& target)
    {
        const double mid = std::midpoint(r.lo, r.hi);
        if (!(r.lo < mid && mid < r.hi))
            return reject(PanelFailure::ChildUnavailable);
        Sums split;
        for (const auto& part : {child(r, r.lo, mid, r.peak), child(r, mid, r.hi, r.peak)})
        {
            auto choice = choose_kernel_panel(part);
            if (choice.method == PanelMethod::Reference || std::isfinite(choice.split))
                return reject(PanelFailure::ChildUnavailable);
            if (order <= 6)
                choice.order = std::max(choice.order, order);
            SmallRule half;
            if (!build(part, choice, half))
                return reject(PanelFailure::ChildUnavailable);
            for (const auto& node : half.active())
                add_moments(split, node.local, node.weight);
        }
        return converged(raw, moments(split), target, tolerance) || reject(PanelFailure::ChildDisagreement);
    }

    bool subdivide(const PanelRequest& r, double mid, unsigned depth)
    {
        if (!(depth && splits_left && r.lo < mid && mid < r.hi))
            return false;
        --splits_left;
        if (stats)
            ++stats->subdivisions;
        return append(child(r, r.lo, mid, r.peak), depth - 1) && append(child(r, mid, r.hi, r.peak), depth - 1);
    }

    void reference_tail(const PanelRequest& r)
    {
        // A steep infinite tail may require the original rational map or
        // its omission proof. Keep every surviving packet in the global fit.
        if (stats)
        {
            ++stats->reference_tails;
            ++stats->methods[static_cast<std::size_t>(PanelMethod::Reference)];
        }
        const auto tail = integrate_positive_rule(r.kernel, r.component, r.lo, r.hi, coordinate, r.refinement, false,
            nullptr, r.mapped_lower, r.mapped_upper, PositiveRulePolicy::Legacy, stats, false, tails,
            routed ? LegacyReason::Tail : LegacyReason::Count);
        nodes.insert(nodes.end(), tail.begin(), tail.end());
    }

    bool peak_window(const PanelRequest& r, const PanelPeak& peak, unsigned depth, bool local_checks)
    {
        // Test the composite rule as a unit against the independent target.
        // A separate relative tolerance on every tiny shoulder can require
        // hundreds of panels even when the assembled rule is accurate.
        double left = r.lo;
        for (int i = -3; i <= 4; ++i)
        {
            const double right = i == 4 ? r.hi : std::clamp(std::fma(2. * i, peak.width, peak.mode), peak.lo, peak.hi);
            if (left == right)
                continue;
            if (!depth || !splits_left)
                return false;
            --splits_left;
            if (stats)
                ++stats->subdivisions;
            const bool shoulder = i == -3 || i == 4;
            const auto part = child(r, left, right, !shoulder);
            if (local_checks || (!shoulder && (left == 0 || (right == 1 && r.kernel == EqmomKernelKind::Beta))))
            {
                if (!append(part, depth - 1))
                    return false;
            }
            else
            {
                SmallRule rule;
                const PanelChoice choice =
                    shoulder ? PanelChoice{PanelMethod::ShoulderJacobi, 6} : PanelChoice{PanelMethod::PeakLegendre, 8};
                if (!build(part, choice, rule))
                    return false;
                nodes.insert(nodes.end(), rule.active().begin(), rule.active().end());
            }
            left = right;
        }
        return true;
    }

    bool append(const PanelRequest& r, unsigned depth, const Moments* whole = nullptr, bool narrow = false)
    {
        // Explicit refinement also changes the sampling grid for donor
        // comparisons. Retain the rational map on refined unbounded panels.
        // A sharply localized collision donor can span the full support
        // while a remote half has no representable event packets. Compare
        // independent Gaussian orders 4 and 6 with the same five raw,
        // count, mass and mapped-output certificates before subdividing.
        const bool raise_order = collision && whole && r.refinement == 1 && r.lo == 0 && !r.mapped_lower &&
                                 !r.mapped_upper &&
                                 (r.kernel == EqmomKernelKind::Beta ? r.hi == 1 : !std::isfinite(r.hi));
        if (!raise_order && maximum_panel_depth - depth < r.refinement)
            return !routed && std::isfinite(r.hi) && subdivide(r, std::midpoint(r.lo, r.hi), depth);
        auto choice = choose_kernel_panel(r);
        if (raise_order)
            choice.order = 6;
        if (routed && whole && !narrow && choice.method == PanelMethod::Reference && r.kernel == EqmomKernelKind::Beta)
        {
            const auto proposal = static_beta_panel(r);
            if (proposal.method != PanelMethod::Reference)
            {
                choice = proposal;
                static_trial = true;
            }
        }
        if (routed && choice.method == PanelMethod::Reference)
        {
            // A routed comparison already partitions this interval. Avoid a
            // second adaptive tree on steep shoulders. A monotone candidate
            // is cheap to try, but must pass the original raw certificate.
            const double mean = r.component.local_mean, width = r.component.width;
            const double deviation = r.kernel == EqmomKernelKind::Beta
                                         ? std::sqrt(mean * (1 - mean)) * std::sqrt(width / (1 + width))
                                         : std::sqrt(mean) * std::sqrt(width);
            if (r.mapped_lower || r.mapped_upper || !(r.lo > mean + 4 * deviation) || !std::isfinite(r.hi))
                return reject(!std::isfinite(choice.split)  ? PanelFailure::Shoulder
                              : r.hi < mean - 4 * deviation ? PanelFailure::LeftShoulder
                                                            : PanelFailure::Split);
            choice = {PanelMethod::ShoulderJacobi, 6};
        }
        if (!r.peak && choice.method == PanelMethod::PeakLegendre)
        {
            const auto peak = kernel_panel_peak(r);
            if (routed && peak && (peak->mode - r.lo < 6 * peak->width || r.hi - peak->mode < 6 * peak->width))
                return reject(PanelFailure::PeakClearance);
            if (narrow || !peak)
                return reject(narrow ? PanelFailure::PeakNarrow : PanelFailure::PeakClearance);
            return peak_window(r, *peak, depth, !whole);
        }
        if (std::isfinite(choice.split))
            return subdivide(r, choice.split, depth);
        if (choice.method == PanelMethod::Reference)
        {
            if (whole || std::isfinite(r.hi))
                return false;
            reference_tail(r);
            return true;
        }
        Moments local{}, bounds{};
        if (!whole)
        {
            local = restricted_moments(r.kernel, r.component, r.lo, r.hi, bounds, &narrow, stats, tails);
            if (std::ranges::any_of(local, below_normal))
                return false;
            whole = &local;
        }

        // For a mapped endpoint the fourth moment is degree twelve in u.
        // Its relative truncation error need not decrease on the touching
        // child. Apportion the whole restriction's absolute error budget
        // dyadically and still enforce the original final five-order test.
        const bool mapped = r.mapped_lower || r.mapped_upper;
        const auto& scale = mapped ? reference : *whole;
        const double tau =
            mapped ? std::ldexp(tolerance, static_cast<int>(depth) - static_cast<int>(maximum_panel_depth)) : tolerance;
        for (;;)
        {
            SmallRule rule;
            if (!build(r, choice, rule))
                return false;
            Sums sums;
            for (const auto& node : rule.active())
                add_moments(sums, node.local, node.weight);
            const auto raw = moments(sums);
            const bool accurate = converged(raw, *whole, scale, tau * 8);
            if (accurate && (!narrow || split_check(r, choice.order, raw, *whole)))
            {
                // A single candidate needs no temporary vector. Allocate
                // its durable cache storage only after matching succeeds.
                if (depth == maximum_panel_depth)
                {
                    single = rule;
                    single_raw = raw;
                }
                else
                    nodes.insert(nodes.end(), rule.active().begin(), rule.active().end());
                return true;
            }
            if (stats)
                ++stats->raw_failures;
            if (!accurate)
                failure = choice.order == 12   ? PanelFailure::OrderTwelve
                          : choice.order == 10 ? PanelFailure::OrderTen
                          : choice.order == 8  ? PanelFailure::OrderEight
                                               : PanelFailure::OrderSix;
            if (choice.order >= 6)
                break;
            ++choice.order;
            if (stats)
                ++stats->escalations;
        }
        return !routed && std::isfinite(r.hi) && subdivide(r, std::midpoint(r.lo, r.hi), depth);
    }

public:
    PanelFailure terminal() const { return failure; }

    AdaptedRestriction(PanelStatistics* diagnostics, const EqmomSegmentCoordinate& mapping, const Moments& target,
        double tau, bool negligible, bool film, EndpointTailCache* endpoints)
        : tails(endpoints), stats(diagnostics), coordinate(mapping), reference(target), tolerance(tau),
          splits_left(negligible ? 64 : 256), routed(film)
    {
    }

    std::vector<MeasureNode> integrate(const PanelRequest& request, bool narrow, bool collision_donor = false)
    {
        collision = collision_donor;
        if (!append(request, maximum_panel_depth, &reference, narrow))
            return {};
        auto output = single.size ? single.active() : std::span{nodes};
        if (certify(request, output, single.size ? &single_raw : nullptr))
        {
            if (single.size)
                return {output.begin(), output.end()};
            return std::move(nodes);
        }
        return {};
    }

    std::vector<MeasureNode> wheeler(const PanelRequest& r, WheelerTrial& trial)
    {
        if (!trial.order() || r.kernel != EqmomKernelKind::Beta || r.mapped_lower || r.mapped_upper || r.refinement)
            return {};
        const auto terminal = failure;
        unsigned order = trial.order();
        if (terminal != PanelFailure::PeakClearance)
        {
            // Only rescue unresolved low-probability intervals after the
            // static rules. Exclude narrow conditional distributions where
            // the monomial pivots lose rank. This is a dispatch screen only.
            if (trial.mode != WheelerMode::R6Tail5 ||
                (terminal != PanelFailure::OrderSix && terminal != PanelFailure::FiveOrders) ||
                reference[0] > r.component.weight / 64 ||
                reference[2] / reference[1] <= (1. + 0x1p-10) * (reference[1] / reference[0]))
                return {};
            order = 5;
        }
        if (stats)
            ++stats->wheeler_attempts;
        SmallRule rule;
        if (build_peak_wheeler(r, order, reference, rule, stats) && certify(r, rule.active()) &&
            std::ranges::all_of(rule.active(), [](const auto& n) { return std::isnormal(n.weight); }))
        {
            std::vector<MeasureNode> result(rule.active().begin(), rule.active().end());
            trial.speculative = true;
            if (stats)
                ++stats->wheeler_certified;
            return result;
        }
        if (stats)
            ++stats->wheeler_fallbacks;
        failure = terminal;
        return {};
    }

    std::vector<MeasureNode> recover(const PanelRequest& r)
    {
        if (static_trial)
            return {};
        if (failure != PanelFailure::Split && failure != PanelFailure::LeftShoulder &&
            failure != PanelFailure::OrderSix && failure != PanelFailure::FiveOrders)
            return {};
        auto choice = routed_rescue(r);
        if (choice.method == PanelMethod::Reference)
            return {};
        if (stats)
            ++stats->escalations;
        // Rebuild from the original request. A failed fit may have mutated
        // every weight. Never normalize the two pieces independently.
        std::array<MeasureNode, 16> storage;
        std::size_t used = 0;
        const auto piece = [&](const PanelRequest& part)
        {
            auto method = choice.method;
            if (method == PanelMethod::Legendre && part.lo == 0)
                method = PanelMethod::LeftJacobi;
            if (method == PanelMethod::Legendre && part.kernel == EqmomKernelKind::Beta && part.hi == 1)
                method = PanelMethod::RightJacobi;
            SmallRule rule;
            if (!build(part, {method, choice.order}, rule))
                return false;
            std::ranges::copy(rule.active(), storage.begin() + used);
            used += rule.size;
            return true;
        };
        if (std::isfinite(choice.split))
        {
            if (!piece(child(r, r.lo, choice.split, false)) || !piece(child(r, choice.split, r.hi, false)))
                return {};
        }
        else if (!piece(r))
            return {};
        auto output = std::span{storage}.first(used);
        if (!certify(r, output))
            return {};
        return {output.begin(), output.end()};
    }

private:
    bool certify(const PanelRequest& request, std::span<MeasureNode> output, const Moments* single_sums = nullptr)
    {
        // Only a single unchanged rule has exactly this encounter order.
        // Concatenated and recovered rules must accumulate from their nodes.
        Moments raw;
        if (single_sums)
            raw = *single_sums;
        else
        {
            Sums sums;
            for (const auto& node : output)
                add_moments(sums, node.local, node.weight);
            raw = moments(sums);
        }
        if (!converged(raw, reference, reference, tolerance * 8))
        {
            if (stats)
                ++stats->raw_failures;
            failure = output.size() == 8 ? PanelFailure::OrderEight : PanelFailure::Composite;
            return false;
        }
        try
        {
            // The destination ledger must independently reproduce the frozen
            // predecessor at 4096 epsilon. Leave room for summation and the
            // inversion residual when approving individual film panels.
            const double gate = routed ? std::min(tolerance, 64 * std::numeric_limits<double>::epsilon()) : tolerance;
            if (!match_and_certify(output, reference, raw, coordinate, gate, 0, false, stats, &failure))
            {
                if (stats)
                    ++stats->matching_failures;
                return false;
            }
        }
        catch (const PhysicalRuleFailure&)
        {
            failure = PanelFailure::Mass;
            if (stats)
            {
                ++stats->matching_failures;
                if (routed)
                    ++stats->kg_failures;
            }
            return false;
        }
        catch (const std::invalid_argument&)
        {
            if (stats)
                ++stats->matching_failures;
            failure = PanelFailure::Positive;
            return false;
        }
        const double upper = request.kernel == EqmomKernelKind::Beta ? coordinate.local_to_physical_mass_kg(1.)
                                                                     : std::numeric_limits<double>::infinity();
        for (const auto& node : output)
            if (!(node.local > request.lo && node.local < request.hi && node.mass_kg > coordinate.lower_mass_kg() &&
                    node.mass_kg < upper))
            {
                failure = PanelFailure::Support;
                return false;
            }
        return true;
    }
};

std::vector<MeasureNode> integrate_positive_rule(EqmomKernelKind kind, const EqmomPrimaryComponent& component,
    double lo, double hi, const EqmomSegmentCoordinate& coordinate, unsigned refinement, bool cluster_upper,
    PositiveRuleCache* cache, bool mapped_at_lower, bool mapped_at_upper, PositiveRulePolicy policy,
    PanelStatistics* stats, bool routed, EndpointTailCache* tails, LegacyReason reason, bool retention,
    WheelerTrial* trial)
{
    bool negligible = false;
    Moments bounds{};
    try
    {
        bool narrow = false;
        auto reference = restricted_moments(kind, component, lo, hi, bounds, &narrow, stats, tails);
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
        const int density_shift = narrow ? narrow_shift(kernel, bounds, component.weight) : 0;
        if (policy != PositiveRulePolicy::Legacy)
        {
            if (stats && routed)
                reason = LegacyReason::Subnormal;
            // The stationary decisions in PositiveRuleCache belong only to
            // Legacy. An adapted fallback cannot mutate that cache either.
            cache = nullptr;
            // Preserve the legacy omission, raised-count and restoration
            // certificates for mixed-scale orders and underflowed probabilities.
            if (!std::ranges::any_of(bounds, below_normal) && !std::ranges::any_of(reference, below_normal))
            {
                const PanelRequest request{
                    kind, component, lo, hi, refinement, mapped_at_lower, mapped_at_upper || cluster_upper};
                try
                {
                    AdaptedRestriction adapted(stats, coordinate, reference,
                        std::ldexp(4e-12, -static_cast<int>(refinement)), negligible, routed, tails);
                    auto candidate = adapted.integrate(request, narrow, policy == PositiveRulePolicy::Collision);
                    if (candidate.empty() && routed && !narrow)
                    {
                        const bool peak = adapted.terminal() == PanelFailure::PeakClearance;
                        if (!peak)
                            candidate = adapted.recover(request);
                        if (candidate.empty() && trial && (peak || trial->mode == WheelerMode::R6Tail5) &&
                            !negligible && std::ranges::all_of(reference, [](double x) { return std::isnormal(x); }) &&
                            std::ranges::all_of(bounds, [](double x) { return std::isnormal(x); }))
                            candidate = adapted.wheeler(request, *trial);
                    }
                    if (stats && routed && candidate.empty())
                    {
                        const auto terminal = adapted.terminal();
                        ++stats->terminal[static_cast<std::size_t>(terminal)];
                        reason = terminal >= PanelFailure::FiveOrders ? LegacyReason::Matching
                                 : terminal >= PanelFailure::OrderSix ? LegacyReason::Raw
                                                                      : LegacyReason::Selector;
                    }
                    if (!candidate.empty())
                        return candidate;
                }
                catch (const std::invalid_argument&)
                {
                    // A speculative panel cannot reject or omit a restriction.
                    if (stats)
                    {
                        ++stats->candidate_exceptions;
                        if (routed)
                        {
                            reason = LegacyReason::Exception;
                            ++stats->terminal[static_cast<std::size_t>(PanelFailure::Exception)];
                        }
                    }
                }
            }
            if (stats)
            {
                if (routed && reason == LegacyReason::Subnormal)
                    ++stats->terminal[static_cast<std::size_t>(PanelFailure::Subnormal)];
                ++stats->fallbacks;
                ++stats->methods[static_cast<std::size_t>(PanelMethod::Reference)];
            }
        }
        if (stats && reason != LegacyReason::Count)
            ++stats->routed_legacy[static_cast<std::size_t>(reason)];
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
            Moments scaled_bounds{};
            reference = restricted_moments(kind, scaled, lo, hi, scaled_bounds, nullptr, stats, tails);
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
        const auto normal = [](double value) { return std::isnormal(value); };
        bool k15 = (retention || routed) && k15_enabled() && std::isfinite(hi) && !mapped_at_lower &&
                   !mapped_at_upper && !cluster_upper && !refinement && !narrow && !shift && !density_shift &&
                   !mixed_beta && !negligible && reason != LegacyReason::NearMinimum &&
                   reason != LegacyReason::Cancellation && reason != LegacyReason::FinalDepth &&
                   reason != LegacyReason::Explicit && std::ranges::all_of(reference, normal) &&
                   std::ranges::all_of(bounds, normal);
        std::vector<double> cuts{lo, hi};
        const auto insert_cut = [&](double offset)
        {
            const double cut = std::fma(offset, deviation, mean);
            if (lo < cut && cut < hi)
                cuts.push_back(cut);
        };
        const auto reset_cuts = [&]
        {
            cuts.assign({lo, hi});
            for (const double offset : {-8.0, -2.0, 0.0, 2.0, 8.0})
                insert_cut(offset);
            if (!kernel.beta && lo < width && width < hi)
                cuts.push_back(width);
        };
        reset_cuts();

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
        struct PendingPanels
        {
            // Six initial Beta intervals and at most two new intervals for each retry cut.
            std::array<PositiveRuleCache::Panel, 14> entries;
            std::size_t size = 0;
            bool consulted = false;
        };
        std::optional<PendingPanels> pending;
        if (k15 && cache)
            pending.emplace();
        const auto find_panel = [](auto& panels, double left, double right, bool embedded)
        {
            return std::ranges::find_if(panels,
                [&](const auto& panel) { return panel.lo == left && panel.hi == right && panel.k15 == embedded; });
        };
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
                        [&](Panel panel)
                        {
                            panel.density_shift = density_shift;
                            if (k15 && !panel.endpoint && !panel.cluster_lower && !panel.cluster_upper)
                            {
                                append_kronrod_root(panel, count, reference, panel_tolerance, coordinate_roundoff,
                                    output, decisions, stats);
                                return;
                            }
                            const double end = panel.end();
                            for (unsigned j = 0; j < subdivisions; ++j)
                            {
                                const double left = (static_cast<double>(j) / subdivisions) * end;
                                const double right = (static_cast<double>(j + 1) / subdivisions) * end;
                                PanelNodes candidates;
                                const auto whole =
                                    evaluate_panel(panel, left, right, count, &candidates, nullptr, stats);
                                append_panel(panel, left, right, count, whole, candidates, reference, panel_tolerance,
                                    coordinate_roundoff, maximum_panel_depth, output, decisions,
                                    negligible ? &negligible_splits_left : nullptr, stats);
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
                // Count eligible stationary subpanels, not whole-rule cache hits.
                auto* telemetry = stats ? (retention                          ? &stats->retention_cache
                                              : reason != LegacyReason::Count ? &stats->routed_cache
                                                                              : &stats->other_cache)
                                        : nullptr;
                if (telemetry)
                    ++telemetry->lookups;
                auto previous = find_panel(cache->panels, left_cut, right_cut, k15);
                auto* reusable = previous == cache->panels.end() ? nullptr : &*previous;
                PositiveRuleCache::Panel* staged_panel = nullptr;
                if (pending)
                {
                    pending->consulted = true;
                    auto staged = std::span(pending->entries).first(pending->size);
                    const auto found = find_panel(staged, left_cut, right_cut, true);
                    if (found != staged.end())
                        reusable = staged_panel = &*found;
                }
                else
                    cache->consulted = true;
                if (!reusable || reusable->density_shift != density_shift ||
                    !std::ranges::all_of(reusable->decisions,
                        [&](const auto& decision)
                        {
                            return decision.accepted ==
                                   converged(decision.split, decision.whole, reference,
                                       std::ldexp(panel_tolerance, -static_cast<int>(decision.depth)),
                                       coordinate_roundoff);
                        }))
                {
                    if (telemetry)
                        ++(!reusable                                   ? telemetry->cold
                            : reusable->density_shift != density_shift ? telemetry->shift
                                                                       : telemetry->decisions);
                    PositiveRuleCache::Panel panel{left_cut, right_cut, {}, {}, density_shift, k15};
                    integrate_panel(panel.nodes, &panel.decisions);
                    if (pending)
                    {
                        if (!staged_panel)
                        {
                            if (pending->size == pending->entries.size())
                                throw PanelRuleFailure("EQMOM embedded rule exceeded stationary cache staging.");
                            staged_panel = &pending->entries[pending->size++];
                        }
                        *staged_panel = std::move(panel);
                        reusable = staged_panel;
                    }
                    else if (previous == cache->panels.end())
                    {
                        cache->panels.push_back(std::move(panel));
                        reusable = &cache->panels.back();
                        ++cache->revision;
                    }
                    else
                    {
                        *previous = std::move(panel);
                        ++cache->revision;
                    }
                }
                else if (telemetry)
                    ++telemetry->hits;
                nodes.insert(nodes.end(), reusable->nodes.begin(), reusable->nodes.end());
            }
            Sums sums;
            for (const auto& node : nodes)
                add_moments(sums, node.local, node.weight);
            return moments(sums);
        };
        const auto certify = [&]
        {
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
            if (!match_and_certify(nodes, reference, raw, coordinate, tolerance, shift, mixed_beta, stats))
                throw PanelRuleFailure("EQMOM positive rule failed its moment-matched certificate.");
        };
        if (k15)
        {
            bool certified = false;
            try
            {
                certify();
                certified = true;
            }
            catch (const PhysicalRuleFailure&)
            {
                if (stats)
                    ++stats->kg_failures;
            }
            catch (const std::invalid_argument&)
            {
                if (stats)
                    ++stats->candidate_exceptions;
            }
            catch (const std::runtime_error&)
            {
                if (stats)
                    ++stats->candidate_exceptions;
            }
            if (certified)
            {
                if (pending)
                {
                    cache->consulted |= pending->consulted;
                    for (auto& panel : std::span(pending->entries).first(pending->size))
                    {
                        const auto left = std::ranges::lower_bound(cuts, panel.lo);
                        if (left == cuts.end() || *left != panel.lo || std::next(left) == cuts.end() ||
                            *std::next(left) != panel.hi)
                            continue;
                        auto previous = find_panel(cache->panels, panel.lo, panel.hi, true);
                        if (previous == cache->panels.end())
                            cache->panels.push_back(std::move(panel));
                        else
                            *previous = std::move(panel);
                        ++cache->revision;
                    }
                }
                return nodes;
            }
            pending.reset();
            k15 = false;
            reset_cuts();
        }
        certify();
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

// A zero PDF can drop a Legacy node even on an interior interval. Count
// only a base panel whose entire GL16 tree is clear of underflow. For
// log-concave Beta, f(mode)>=1 and log(u)>=1-1/u gives the lower bound
// log f(x) >= -(a+b-2)(x-mode)^2/(x(1-x)). The minimum is at an end.
static bool full_legacy_panel(const PanelRequest& r)
{
    const auto& c = r.component;
    const double a = c.local_mean / c.width, b = (1 - c.local_mean) / c.width;
    if (!(a >= 1 && b >= 1 && a + b < 0x1p48 && c.weight > 0x1p-300))
        return false;
    const double mode = a == 1 && b == 1 ? .5 : (a - 1) / ((a - 1) + (b - 1));
    const auto safe = [&](double x)
    {
        const double delta = x - mode;
        return (a + b - 2) * delta * delta < 350 * x * (1 - x);
    };
    const double deviation = std::sqrt(c.local_mean * (1 - c.local_mean)) * std::sqrt(c.width / (1 + c.width));
    double left = r.lo;
    for (double offset : {-8., -2., 0., 2., 8., std::numeric_limits<double>::infinity()})
    {
        const double right = std::min(r.hi, std::fma(offset, deviation, c.local_mean));
        if (right <= left)
            continue;
        // Additional tail cuts can split this base interval into at most
        // five parts. The longest retains at least a fifth of its length.
        // Length > 2^-100, density > exp(-350), count > 2^-300 and
        // min GL weight times half-width > 2^-32 even at depth 24.
        if (left > 0x1p-48 && right < 1 - 0x1p-48 && right - left > 0x1p-100 && safe(left) && safe(right))
            return true;
        if (right == r.hi)
            break;
        left = right;
    }
    return false;
}

std::optional<std::vector<MeasureNode>> try_retention_rule(
    const PanelRequest& r, const EqmomSegmentCoordinate& coordinate, PanelStatistics* stats, EndpointTailCache* tails)
{
    const auto& c = r.component;
    if (!coordinate.cubic_beta1() || r.kernel != EqmomKernelKind::Beta || r.mapped_lower || r.mapped_upper ||
        r.refinement || !(0 < r.lo && r.lo < r.hi && r.hi < 1) || !std::isnormal(c.weight) ||
        !std::isnormal(c.local_mean) || !std::isnormal(c.width) || !full_legacy_panel(r))
        return {};
    Moments bounds{};
    bool narrow = false;
    auto target = restricted_moments(r.kernel, c, r.lo, r.hi, bounds, &narrow, stats, tails);
    const auto normal = [](double x) { return x > 0 && std::isnormal(x); };
    if (narrow || negligible_tail(c, bounds) || !std::ranges::all_of(bounds, normal) ||
        !std::ranges::all_of(target, normal))
        return {};
    // Avoid composite peak windows. A single small candidate and its bounded
    // retry use at most sixteen retained nodes and the routed matching gate.
    if (kernel_panel_peak(r))
        return std::vector<MeasureNode>{};
    AdaptedRestriction adapted(stats, coordinate, target, 4e-12, false, true, tails);
    auto result = adapted.integrate(r, false);
    if (result.empty())
        result = adapted.recover(r);
    const double lower = coordinate.local_to_physical_mass_kg(r.lo), upper = coordinate.local_to_physical_mass_kg(r.hi);
    if (result.size() > 16 || !std::ranges::all_of(result, [&](const auto& node)
                                  { return normal(node.weight) && lower < node.mass_kg && node.mass_kg < upper; }))
        result.clear();
    return result;
}

std::vector<MeasureNode> routed_positive_rule(const PanelRequest& request, const EqmomSegmentCoordinate& coordinate,
    PanelStatistics* stats, EndpointTailCache* tails, WheelerTrial* trial)
{
    if (trial)
        trial->speculative = false;
    auto result = integrate_positive_rule(request.kernel, request.component, request.lo, request.hi, coordinate,
        request.refinement, false, nullptr, request.mapped_lower, request.mapped_upper,
        PositiveRulePolicy::KernelAdapted, stats, true, tails, LegacyReason::Count, false, trial);
    if (stats && !result.empty())
    {
        ++stats->nonempty_rules;
        stats->retained_nodes += result.size();
    }
    return result;
}

bool negligible_subnormal_count(EqmomKernelKind kind, const EqmomPrimaryComponent& component, double lo, double hi)
{
    Moments bounds{};
    const auto restricted = restricted_moments(kind, component, lo, hi, bounds);
    return component.width > 0 && below_normal(restricted[0]) && negligible_tail(component, bounds);
}

std::vector<MeasureNode> positive_rule(EqmomKernelKind kind, const EqmomPrimaryComponent& component, double lo,
    double hi, const EqmomSegmentCoordinate& coordinate, unsigned refinement, bool cluster_upper,
    PositiveRulePolicy policy, PanelStatistics* stats, EndpointTailCache* tails)
{
    auto result = integrate_positive_rule(kind, component, lo, hi, coordinate, refinement, cluster_upper, nullptr,
        false, false, policy, stats, false, tails);
    if (stats && !result.empty())
    {
        ++stats->nonempty_rules;
        stats->retained_nodes += result.size();
    }
    return result;
}

std::vector<MeasureNode> mapped_zero_positive_rule(EqmomKernelKind kind, const EqmomPrimaryComponent& component,
    double lo, double hi, const EqmomSegmentCoordinate& coordinate, bool at_lower, bool at_upper,
    PositiveRulePolicy policy, PanelStatistics* stats, EndpointTailCache* tails, LegacyReason reason)
{
    auto result = integrate_positive_rule(kind, component, lo, hi, coordinate, 0, false, nullptr, at_lower, at_upper,
        policy, stats, false, tails, reason);
    if (stats && !result.empty())
    {
        ++stats->nonempty_rules;
        stats->retained_nodes += result.size();
    }
    return result;
}

std::vector<MeasureNode> cached_positive_rule(EqmomKernelKind kind, const EqmomPrimaryComponent& component, double lo,
    double hi, const EqmomSegmentCoordinate& coordinate, PositiveRuleCache& cache, PositiveRulePolicy policy,
    PanelStatistics* stats, EndpointTailCache* tails, LegacyReason reason, bool retention)
{
    auto result = integrate_positive_rule(kind, component, lo, hi, coordinate, 0, false, &cache, false, false, policy,
        stats, false, tails, reason, retention);
    if (stats && !result.empty())
    {
        ++stats->nonempty_rules;
        stats->retained_nodes += result.size();
    }
    return result;
}
} // namespace SimpleFluid::Reacting::eqmom_source_detail
