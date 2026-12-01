/** @file RZAngularOverlap.hh
 * @brief Computes angular overlap measures for swept RZ mesh cells.
 */
#pragma once

#include "fields/details/MeshTransferPolygon.hh"

#include <stdexcept>

namespace SimpleFluid::mesh_transfer_detail
{
namespace rz_overlap_detail
{
// Coordinates are apothem a and physical z. A physical point at angle psi
// from the cell bisector is (a, a*tan(psi), z), with Jacobian a*sec(psi)^2.
inline std::vector<PolygonPoint> clip_z(std::span<const PolygonPoint> polygon, double bound, bool lower)
{
    std::vector<PolygonPoint> result;
    if (polygon.empty()) return result;
    const auto append = [&](PolygonPoint point)
    {
        if (result.empty() || result.back() != point)
            result.push_back(point);
    };
    auto previous = polygon.back();
    auto distance = [&](PolygonPoint point) { return lower ? point[1] - bound : bound - point[1]; };
    auto da = distance(previous);
    for (const auto current : polygon)
    {
        const auto db = distance(current);
        if ((da < 0) != (db < 0))
        {
            const auto fraction = da / (da - db);
            append({std::lerp(previous[0], current[0], fraction), bound});
        }
        if (db >= 0) append(current);
        previous = current;
        da = db;
    }
    if (result.size() > 1 && result.front() == result.back()) result.pop_back();
    return result;
}

struct Section
{
    double lower, upper;
    double height, slope, moment;
};

struct Profile
{
    std::vector<double> vertices;
    std::vector<Section> sections;
    double moment = 0.;
};

inline Profile profile(std::span<const PolygonPoint> polygon)
{
    Profile result;
    if (polygon.size() < 3) return result;
    for (const auto p : polygon) result.vertices.push_back(p[0]);
    std::sort(result.vertices.begin(), result.vertices.end());
    result.vertices.erase(std::unique(result.vertices.begin(), result.vertices.end()), result.vertices.end());
    Sum total;
    const double origin = polygon.front()[1];
    for (size_t interval = 1; interval < result.vertices.size(); ++interval)
    {
        const double lo = result.vertices[interval - 1], hi = result.vertices[interval];
        std::array<double, 2> bottom{}, top{};
        bool has_bottom = false, has_top = false;
        // Select sides by their span. Consecutive represented abscissae
        // need not have a represented point strictly between them.
        for (size_t i = 0; i < polygon.size(); ++i)
        {
            const auto a = polygon[i], b = polygon[(i + 1) % polygon.size()];
            if (std::min(a[0], b[0]) > lo || std::max(a[0], b[0]) < hi)
                continue;
            auto& heights = a[0] < b[0] ? bottom : top;
            (a[0] < b[0] ? has_bottom : has_top) = true;
            heights[0] = std::lerp(a[1] - origin, b[1] - origin, (lo - a[0]) / (b[0] - a[0]));
            heights[1] = std::lerp(a[1] - origin, b[1] - origin, (hi - a[0]) / (b[0] - a[0]));
        }
        if (!has_bottom || !has_top)
            continue;
        const double h0 = top[0] - bottom[0], h1 = top[1] - bottom[1], width = hi - lo;
        if (!(h0 > 0. || h1 > 0.))
            continue;
        // Integral of (lo+x)*height(x) on this strip. This uses positive
        // endpoint weights and keeps its width even at a large apothem.
        const double moment = width * (h0 * (lo / 2. + width / 6.) + h1 * (lo / 2. + width / 3.));
        result.sections.push_back({lo, hi, h0, (h1 - h0) / width, moment});
        total += moment;
    }
    result.moment = total.value();
    return result;
}

inline double crossing(double vertex, double radius)
{
    // atan2 preserves near-tangent angles when vertex/radius rounds to one.
    return std::atan2(std::sqrt((radius - vertex) * (radius + vertex)), vertex);
}

/** sin(x)/x - 1 without cancellation at zero. */
inline double sinc_offset(double x)
{
    if (std::abs(x) > .125)
        return std::sin(x) / x - 1.;
    const double x2 = x * x;
    return x2 * (-1. / 6. + x2 * (1. / 120. + x2 * (-1. / 5040. + x2 * (1. / 362880. - x2 / 39916800.))));
}

/** (2*sin(x)+tan(x))/3-x starts at x^5. */
inline double fifth_order_angle(double x)
{
    if (std::abs(x) > .125)
        return (2. * std::sin(x) + std::tan(x)) / 3. - x;
    const double x2 = x * x;
    return x * x2 * x2 *
           (1. / 20. + x2 * (1. / 56. + x2 * (7. / 960. +
                                                 x2 * (3931. / 1330560. +
                                                          x2 * (37657. / 31449600. +
                                                                   x2 * (11069. / 22809600. +
                                                                            x2 * (11659185721. / 59281238016000.)))))));
}

struct AngularInterval
{
    double a, b;
    double width, middle, cosine, half_sine, cosine_product, tangent_difference;

    AngularInterval(double lower, double upper)
        : a(lower), b(upper), width(b - a), middle(std::abs(std::midpoint(a, b))), cosine(std::cos(middle)),
          half_sine(std::sin(width / 2.)), cosine_product(std::cos(a) * std::cos(b)),
          tangent_difference(std::sin(width) / cosine_product)
    {
    }

    double offset(double radius, double vertex) const
    {
        const double direct = std::fma(radius, cosine, -vertex);
        if (std::abs(direct) > .125 * vertex || radius <= vertex)
            return direct;
        const double edge_angle = crossing(vertex, radius);
        return 2. * radius * std::sin((edge_angle + middle) / 2.) * std::sin((edge_angle - middle) / 2.);
    }
};

enum class Coverage
{
    Empty,
    Partial,
    Full
};

inline Coverage coverage(const Section& section, double radius, const AngularInterval& interval)
{
    const double nearer = std::min(std::abs(interval.a), std::abs(interval.b));
    const double farther = std::max(std::abs(interval.a), std::abs(interval.b));
    if (radius <= section.lower || nearer >= crossing(section.lower, radius))
        return Coverage::Empty;
    if (radius >= section.upper && farther <= crossing(section.upper, radius))
        return Coverage::Full;
    return Coverage::Partial;
}

inline void add_primitive(const Section& section, double radius, Coverage coverage, const AngularInterval& interval,
    double sign, Sum& total, Sum& magnitude)
{
    const auto add = [&](double term)
    {
        total += sign * term;
        magnitude += std::abs(term);
    };
    if (coverage == Coverage::Empty)
        return;
    if (coverage == Coverage::Full)
    {
        add(section.moment * interval.tangent_difference);
        return;
    }
    // Use the apothem at the angular midpoint as a reference. The angular
    // corrections are differences of analytically integrated cosine powers.
    // Express those differences with sin(width/2)^2 and sinc(width)-1 so
    // their small values do not come from subtracting the global primitives.
    const double lo = section.lower, x = interval.offset(radius, lo), c = interval.cosine;
    const double apothem = lo + x, w = interval.width;
    const double sin2 = interval.half_sine * interval.half_sine;
    const double quarter_sine = std::sin(w / 4.);
    const double cosine2_delta = w * (-c * c * sinc_offset(w) - sin2) / interval.cosine_product;
    const double h = w / 2.;
    const double sin_middle = std::sin(interval.middle), cos_h = std::cos(h);
    const double third_order = h * (2. * sinc_offset(h) + sinc_offset(w)) / 3.;
    // In the slope term the O(width^3) corrections also cancel near
    // the turning angle zero. Keep the remaining fifth-order term.
    const double centered_cube =
        ((2. / 3.) * x * interval.half_sine * (2. * c * c * quarter_sine * quarter_sine - sin2) +
            lo * (cos_h * cos_h * fifth_order_angle(h) - sin_middle * sin_middle * third_order)) /
        interval.cosine_product;
    add(x * (section.height * (apothem + lo) / 2. + section.slope * x * (2. * apothem + lo) / 6.) *
        interval.tangent_difference);
    const double radius2 = radius * radius;
    add(radius2 * (section.height * cosine2_delta / 2. + section.slope * centered_cube));
}

inline double integrate(const Profile& profile, double lo, double hi, double inner, double outer)
{
    std::vector<double> cuts{lo, hi};
    if (lo < 0. && hi > 0.)
        cuts.push_back(0.);
    for (const double radius : {inner, outer})
        for (const double vertex : profile.vertices)
            if (radius >= vertex)
                for (const double cut : {-crossing(vertex, radius), crossing(vertex, radius)})
                    if (cut > lo && cut < hi)
                        cuts.push_back(cut);
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    Sum total, magnitude;
    for (size_t i = 1; i < cuts.size(); ++i)
    {
        const AngularInterval interval(cuts[i - 1], cuts[i]);
        for (const auto& section : profile.sections)
        {
            const auto outside = coverage(section, outer, interval), inside = coverage(section, inner, interval);
            if (outside == inside && outside != Coverage::Partial)
                continue;
            if (outside == Coverage::Partial && inside == Coverage::Partial)
            {
                // The primitive's common reference cancels. Factor the
                // radius difference before rounding either radially clipped area.
                const double c = interval.cosine, w = interval.width;
                const double a = interval.offset(outer, section.lower), b = interval.offset(inner, section.lower);
                const double moment = (section.lower * (a + b) / 2. + (a * a + a * b + b * b) / 3.) / c +
                                      (outer * outer + outer * inner + inner * inner) * c * sinc_offset(w / 2.) / 3.;
                const double term =
                    (outer - inner) * w * (section.height * (outer + inner) / 2. + section.slope * moment);
                total += term;
                magnitude += std::abs(term);
            }
            else
            {
                add_primitive(section, outer, outside, interval, 1., total, magnitude);
                add_primitive(section, inner, inside, interval, -1., total, magnitude);
            }
        }
    }
    // The signed closed forms have at most a few dozen rounded operations
    // per term. Bound cancellation by their actual angular/radial terms.
    const double volume = total.value();
    const double roundoff = 64. * std::numeric_limits<double>::epsilon() * magnitude.value();
    return volume < 0. && volume >= -roundoff ? 0. : volume;
}

inline void validate(std::span<const PolygonPoint> polygon, double theta_lower, double theta_upper)
{
    if (!std::isfinite(theta_lower) || !std::isfinite(theta_upper)
        || !(theta_upper > theta_lower) || theta_upper - theta_lower >= std::numbers::pi_v<double>
        || !convex_polygon(polygon))
        throw std::invalid_argument("RZ angular overlap requires a convex CCW polygon and an angular span in (0,pi).");
    for (const auto p : polygon)
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !(p[0] > 0))
            throw std::invalid_argument("RZ angular overlap requires finite coordinates and positive apothems.");
}
} // namespace rz_overlap_detail

/** Internal kernel: polygon and angular span passed validate and remain unchanged. */
inline double rz_angular_volume_validated(std::span<const PolygonPoint> polygon, double theta_lower, double theta_upper)
{
    return 2 * std::tan((theta_upper - theta_lower) / 2) * rz_overlap_detail::profile(polygon).moment;
}

inline double rz_angular_volume(std::span<const PolygonPoint> polygon, double theta_lower, double theta_upper)
{
    rz_overlap_detail::validate(polygon, theta_lower, theta_upper);
    return rz_angular_volume_validated(polygon, theta_lower, theta_upper);
}

/**
 * Exact overlap with a coaxial cylindrical sector and Z interval.
 * The cell polygon uses apothem along its angular bisector, not cylindrical
 * radius. Angular and circular boundaries are integrated analytically; no
 * angular quadrature, polygonal circle approximation or volume rescaling is used.
 */
// Internal kernel for geometry validated at extraction or after MPI exchange.
// Bounds supplied for this candidate remain checked below.
inline double rz_angular_sector_volume_validated(std::span<const PolygonPoint> polygon,
    double theta_lower, double theta_upper, double inner_radius, double outer_radius,
    double sector_lower, double sector_upper, double z_lower, double z_upper)
{
    for (const auto value : {inner_radius, outer_radius, sector_lower, sector_upper, z_lower, z_upper})
        if (!std::isfinite(value)) throw std::invalid_argument("RZ overlap bounds must be finite.");
    if (inner_radius < 0) throw std::invalid_argument("RZ overlap inner radius must be nonnegative.");
    if (!(outer_radius > inner_radius) || !(sector_upper > sector_lower) || !(z_upper > z_lower)) return 0;
    constexpr double period = 2 * std::numbers::pi_v<double>;
    const auto sector_width = sector_upper - sector_lower;
    if (sector_width > period + 64 * std::numeric_limits<double>::epsilon() * period)
        throw std::invalid_argument("RZ overlap cylindrical sector exceeds one revolution.");
    auto points = rz_overlap_detail::clip_z(polygon, z_lower, true);
    points = rz_overlap_detail::clip_z(points, z_upper, false);
    const auto profile = rz_overlap_detail::profile(points);
    if (!(profile.moment > 0)) return 0;
    const auto half_width = (theta_upper - theta_lower) / 2;
    const double lower =
        std::remainder(std::remainder(sector_lower, period) - std::remainder(theta_lower, period) - half_width, period);
    const double width = std::min(sector_width, period);
    Sum volume;
    for (const int image : {-1, 0, 1})
    {
        Sum start, end;
        start += lower;
        start += image * period;
        end = start;
        end += width;
        const double lo = std::max(-half_width, start.value());
        const double hi = std::min(half_width, end.value());
        if (hi > lo) volume += rz_overlap_detail::integrate(profile, lo, hi, inner_radius, outer_radius);
    }
    return volume.value();
}

inline double rz_angular_sector_volume(std::span<const PolygonPoint> polygon,
    double theta_lower, double theta_upper, double inner_radius, double outer_radius,
    double sector_lower, double sector_upper, double z_lower, double z_upper)
{
    rz_overlap_detail::validate(polygon, theta_lower, theta_upper);
    return rz_angular_sector_volume_validated(polygon, theta_lower, theta_upper,
        inner_radius, outer_radius, sector_lower, sector_upper, z_lower, z_upper);
}
} // namespace SimpleFluid::mesh_transfer_detail
