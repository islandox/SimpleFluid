/** @file LowMachGasInventory.cc
 * @brief Isothermal compression on the frozen capillary quadrature.
 */
#include "solvers/details/LowMachGasInventory.hh"
#include "utils/CompensatedSum.hh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace SimpleFluid::Reacting::vented_detail
{
namespace
{
using Sum = SimpleFluid::detail::CompensatedSum<double>;
using Node = GasInventory::Node;
constexpr double invalid = std::numeric_limits<double>::quiet_NaN();

// At fixed T let y = R0/R. Freezing d(rho)/dq at the anchor gives
// dp = B (y^3-1) - L (y-1), B = rho/(d rho/dq), L = 2 sigma/R0.
// This is exact for the built-in ideal gas and affine isothermal density.
// For opaque EOS it retains their local tangent without calling a provider
// (gas evaluation can allocate fugacity vectors) during pressure iteration.
struct VolumeRatio
{
    double compression, compliance, integral;
};

template<bool integrate> VolumeRatio ratio(const Node& n, double dp) noexcept
{
    const double b = n.bulk, l = n.laplace;
    if (b == std::numeric_limits<double>::infinity())
        return {0., 0., dp};
    if (l == 0.)
    {
        const double next = b + dp;
        if (!(next > 0.))
            return {invalid, invalid, invalid};
        return {dp / next, (b / next) / next, integrate ? b * std::log1p(dp / b) : 0.};
    }
    // Solve for t=y-1 to retain small corrections exactly at zero. The
    // stable branch is increasing and convex, so the tangent at zero
    // gives an upper bound from which Newton descends to the root.
    double t = dp / (3. * b - l);
    if (t > 1.)
        t = std::cbrt(dp / b);
    for (int i = 0; i < 24; ++i)
    {
        const double y = 1. + t;
        const double slope = 3. * b * y * y - l;
        if (!(slope > 0.))
            break;
        const double defect = std::fma(t, b * (3. + t * (3. + t)) - l, -dp);
        const double step = defect / slope;
        if (std::abs(step) <= 4. * std::numeric_limits<double>::epsilon() * std::abs(t))
        {
            const double inverse = 1. / (y * y * y);
            const double compression = t * (3. + t * (3. + t)) * inverse;
            const double integral = integrate ? 3. * b * std::log1p(t) - .5 * l * t * (2. + t) / (y * y) : 0.;
            return {compression, 3. * inverse / (slope * y), integral};
        }
        t -= step;
    }
    return {invalid, invalid, invalid};
}
} // namespace

GasInventory GasInventory::capture(const EqmomPopulationSchema& schema, const EqmomCapillaryFamilyState& state,
    const MixtureThermodynamics& gas, double pressure, double temperature, QbmmCapillaryBranchOptions branch,
    EqmomCapillaryDomainPolicy domain)
{
    GasInventory result;
    result.pressure = pressure;
    result.tension = state.surface_tension_N_per_m;
    result.lower = gas.bounds().minimum_pressure;
    result.upper = gas.bounds().maximum_pressure;
    if (branch.internal_pressure_interval)
    {
        result.lower = std::max(result.lower, branch.internal_pressure_interval->lower);
        result.upper = std::min(result.upper, branch.internal_pressure_interval->upper);
    }
    const auto ideal = gas.builtin_ideal_gas_identity();
    if (ideal)
        result.ideal_pv = ideal->gas_constant * temperature / schema.mixture_molar_mass_kg_per_mol();
    result.segments.resize(schema.segments().size());
    for (std::size_t r = 0; r < std::min(state.segments.size(), result.segments.size()); ++r)
    {
        const auto& stock = state.segments[r];
        if (!stock.occupied)
            continue;
        auto& segment = result.segments[r];
        segment.mass = stock.total_mass_kg;
        segment.volume = stock.total_volume_m3;
        segment.nodes.reserve(stock.sample_count);
        for (const auto& point : state.segment_points(r))
        {
            const auto& n = point.node;
            const double b = n.point.density_pressure == 0. ? std::numeric_limits<double>::infinity()
                                                            : n.point.density / n.point.density_pressure;
            const double l = n.laplace_pressure_pa;
            segment.nodes.push_back({n.count * n.volume_m3, b, l});
            // Convert the internal EOS interval to a carrier interval, stopping at a fold.
            const double fold = std::sqrt(l / (3. * b));
            const double y_min = std::max(fold, std::cbrt(1. + (result.lower - n.absolute_pressure_pa) / b));
            const double y_max = std::cbrt(1. + (result.upper - n.absolute_pressure_pa) / b);
            const double low = y_min == fold ? pressure - b + l - (2. / 3.) * l * fold : result.lower - l * y_min;
            result.minimum_pressure = std::max(result.minimum_pressure, low);
            result.maximum_pressure = std::min(result.maximum_pressure, result.upper - l * y_max);
        }
        if (ideal && stock.continuous && result.tension > 0.)
        {
            const auto bound = [&](double q, double mass)
            {
                return q - 2. * result.tension * std::cbrt((4. * std::numbers::pi / 3.) * q / (result.ideal_pv * mass));
            };
            if (!domain.small_size_continuation_certified && stock.support_lower_mass_kg > 0.)
                result.maximum_pressure =
                    std::min(result.maximum_pressure, bound(result.upper, stock.support_lower_mass_kg));
            result.minimum_pressure =
                std::max(result.minimum_pressure, bound(result.lower, stock.support_upper_mass_kg));
        }
    }
    return result;
}

void GasInventory::inherit_empty_temperature(const GasInventory& previous) noexcept
{
    // Preserve no mass or volume across disappearance. A receiving mass
    // can still be valued at the new pressure using the last observed
    // temperature and tension, without invoking an absent-phase provider.
    if (!std::isfinite(tension) && previous.ideal_pv > 0. && std::isfinite(previous.tension))
    {
        tension = previous.tension;
        ideal_pv = previous.ideal_pv;
    }
}

bool GasInventory::admissible(double dp) const noexcept
{
    return dp == 0. || (pressure + dp > minimum_pressure && pressure + dp < maximum_pressure);
}

GasInventory::Response GasInventory::evaluate(double dp) const noexcept
{
    if (segments.empty())
        return {0., 0., true};
    if (!admissible(dp))
        return {};
    Sum compression, tangent;
    for (const auto& s : segments)
        for (const auto& n : s.nodes)
        {
            const auto v = ratio<false>(n, dp);
            compression += n.volume * v.compression;
            tangent += n.volume * v.compliance;
        }
    const double q = compression.value(), c = tangent.value();
    return {q, c, std::isfinite(q) && std::isfinite(c) && c >= 0.};
}

bool GasInventory::receiving_node(double mass, double dp, Node& node) const noexcept
{
    if (!(mass > 0. && ideal_pv > 0. && pressure > 0.) || !std::isfinite(tension))
        return false;
    // For a newly receiving mass, solve y^3 - k y = 1 with y=(q/p)^(1/3).
    const double k = 2. * tension / pressure * std::cbrt((4. * std::numbers::pi / 3.) * pressure / (ideal_pv * mass));
    double y = 1. + std::sqrt(k);
    for (int i = 0; i < 16; ++i)
    {
        const double step = (y * (y * y - k) - 1.) / (3. * y * y - k);
        if (std::abs(step) <= 4. * std::numeric_limits<double>::epsilon() * y)
        {
            const double l = pressure * k * y, q = pressure + l;
            node = {ideal_pv / q, q, l};
            return q >= lower && q <= upper && pressure + dp > lower - l * std::cbrt(lower / q) &&
                   pressure + dp < upper - l * std::cbrt(upper / q);
        }
        y -= step;
    }
    return false;
}

GasInventory::Specific GasInventory::specific(std::size_t r, double dp, double fallback_mass) const noexcept
{
    if (r >= segments.size() || !admissible(dp))
        return {};
    const auto& s = segments[r];
    Node fallback;
    if (s.nodes.empty() && !receiving_node(fallback_mass, dp, fallback))
        return {};
    const auto nodes = s.nodes.empty() ? std::span<const Node>(&fallback, 1) : std::span<const Node>(s.nodes);
    const double mass = s.nodes.empty() ? 1. : s.mass;
    Sum volume, derivative;
    for (const auto& n : nodes)
    {
        const auto v = ratio<false>(n, dp);
        volume += n.volume * (1. - v.compression);
        derivative += -n.volume * v.compliance;
    }
    const double v = volume.value() / mass, dv = derivative.value() / mass;
    return {v, dv, std::isfinite(v) && v > 0. && std::isfinite(dv) && dv <= 0.};
}

double GasInventory::integral(std::size_t r, double dp, double fallback_mass) const noexcept
{
    if (r >= segments.size() || !admissible(dp))
        return invalid;
    const auto& s = segments[r];
    if (s.nodes.empty())
    {
        Node fallback;
        return receiving_node(fallback_mass, dp, fallback) ? fallback.volume * ratio<true>(fallback, dp).integral
                                                           : invalid;
    }
    Sum sum;
    for (const auto& n : s.nodes)
        sum += n.volume * ratio<true>(n, dp).integral;
    return sum.value() / s.mass;
}
} // namespace SimpleFluid::Reacting::vented_detail
