/** @file MeshTransferPolygon.hh
 * @brief Provides polygon clipping and area operations for mesh overlap.
 */
#pragma once

#include "utils/details/Binary64Arithmetic.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <span>
#include <vector>

namespace SimpleFluid::mesh_transfer_detail
{

using PolygonPoint = std::array<double, 2>;
namespace binary64 = SimpleFluid::detail::binary64;
using Sum = SimpleFluid::detail::CompensatedSum<double>;

inline double cross(PolygonPoint a, PolygonPoint b)
{
    Sum result;
    binary64::append_product(result, a[0], b[1]);
    binary64::append_product(result, -a[1], b[0]);
    return result.value();
}

inline double dot(PolygonPoint a, PolygonPoint b)
{
    return a[0] * b[0] + a[1] * b[1];
}

// Translate the shoelace sum to the first vertex to avoid cancellation for
// small cells far from the origin. This is geometry, never a volume correction.
inline double polygon_area(std::span<const PolygonPoint> polygon)
{
    if (polygon.size() < 3) return 0;
    Sum twice;
    for (size_t i = 1; i + 1 < polygon.size(); ++i)
    {
        const PolygonPoint a{polygon[i][0] - polygon[0][0], polygon[i][1] - polygon[0][1]};
        const PolygonPoint b{polygon[i + 1][0] - polygon[0][0], polygon[i + 1][1] - polygon[0][1]};
        binary64::append_product(twice, a[0], b[1]);
        binary64::append_product(twice, -a[1], b[0]);
    }
    return twice.value() / 2;
}

inline bool convex_polygon(std::span<const PolygonPoint> polygon)
{
    if (polygon.size() < 3 || !(polygon_area(polygon) > 0)) return false;
    // Every other point must lie on the interior side of every directed edge.
    // Checking all points also rejects self-intersecting positive-area loops.
    for (size_t i = 0; i < polygon.size(); ++i)
    {
        for (size_t j = 0; j < i; ++j)
            if (polygon[i] == polygon[j]) return false;
        const auto a = polygon[i], b = polygon[(i + 1) % polygon.size()];
        const PolygonPoint edge{b[0] - a[0], b[1] - a[1]};
        if (!(dot(edge, edge) > 0)) return false;
        for (size_t j = 0; j < polygon.size(); ++j)
        {
            // The edge's endpoints are on its supporting line by construction.
            // Fused multiply-subtract can round cross(edge, edge) below zero.
            if (j == i || j == (i + 1) % polygon.size()) continue;
            const auto vertex = polygon[j];
            const PolygonPoint displacement{vertex[0] - a[0], vertex[1] - a[1]};
            if (cross(edge, displacement) < 0) return false;
        }
    }
    return true;
}

inline std::array<double, 2> polygon_radial_bounds(std::span<const PolygonPoint> polygon)
{
    double lower = std::numeric_limits<double>::infinity(), upper = 0;
    bool contains_origin = true;
    for (size_t i = 0; i < polygon.size(); ++i)
    {
        const auto a = polygon[i], b = polygon[(i + 1) % polygon.size()];
        const PolygonPoint edge{b[0] - a[0], b[1] - a[1]};
        const double t = std::clamp(-dot(a, edge) / dot(edge, edge), 0.0, 1.0);
        const double nearest =
            t <= 0. ? std::hypot(a[0], a[1])
                    : (t >= 1. ? std::hypot(b[0], b[1]) : std::abs(cross(a, b)) / std::hypot(edge[0], edge[1]));
        lower = std::min(lower, nearest);
        upper = std::max(upper, std::hypot(a[0], a[1]));
        contains_origin = contains_origin && cross(a, b) >= 0;
    }
    // Search bounds must enclose the represented polygon despite narrowing.
    if (contains_origin)
        lower = 0.;
    return {std::max(0.0, std::nextafter(lower, -std::numeric_limits<double>::infinity())),
            std::nextafter(upper, std::numeric_limits<double>::infinity())};
}

// Intersect a convex polygon with the half-plane cross(ray,p)*side >= 0.
inline std::vector<PolygonPoint> clip_ray(std::span<const PolygonPoint> polygon, PolygonPoint ray, double side)
{
    std::vector<PolygonPoint> result;
    if (polygon.empty()) return result;
    result.reserve(polygon.size() + 1);
    auto a = polygon.back();
    auto da = side * cross(ray, a);
    for (const auto b : polygon)
    {
        const auto db = side * cross(ray, b);
        if ((da < 0) != (db < 0))
        {
            const auto fraction = da / (da - db);
            // The crossing lies on the represented ray. Retain that
            // constraint explicitly, especially for a very narrow wedge.
            const double along = std::lerp(dot(ray, a), dot(ray, b), fraction);
            result.push_back({along * ray[0], along * ray[1]});
        }
        if (db >= 0) result.push_back(b);
        a = b;
        da = db;
    }
    return result;
}

// Intersect an origin-edge triangle with both disks on the same line
// intervals. Subtract the signed contributions before summing any polygon.
// In particular, an interval outside both disks has one common arc angle.
inline void annular_edge_area(
    PolygonPoint a, PolygonPoint b, double inner, double outer, Sum& area, Sum& uncertain_magnitude)
{
    const PolygonPoint delta{b[0] - a[0], b[1] - a[1]};
    const double aa = dot(delta, delta);
    if (!(aa > 0))
        return;
    const double ab = dot(a, delta), edge_cross = cross(a, b);
    std::array<double, 6> cuts{0., 1.};
    size_t count = 2;
    const auto append_roots = [&](double radius)
    {
        if (radius == 0.)
            return;
        const double rr = radius * radius;
        Sum discriminant;
        binary64::append_product(discriminant, aa, rr);
        binary64::append_product(discriminant, -edge_cross, edge_cross);
        if (discriminant.value() <= 0.)
            return;
        const double root = std::sqrt(discriminant.value());
        const double q = -ab - std::copysign(root, ab);
        const double norm_a = std::hypot(a[0], a[1]);
        const double c = (norm_a - radius) * (norm_a + radius);
        for (const double t : {q / aa, q == 0. ? -ab / aa : c / q})
            if (t > 0. && t < 1.)
                cuts[count++] = t;
    };
    append_roots(inner);
    append_roots(outer);
    std::sort(cuts.begin(), cuts.begin() + count);
    const double annulus = (outer - inner) * (outer + inner);
    for (size_t i = 1; i < count; ++i)
    {
        const double t0 = cuts[i - 1], t1 = cuts[i], width = t1 - t0;
        if (!(width > 0))
            continue;
        const double middle = std::midpoint(t0, t1);
        const PolygonPoint m{std::lerp(a[0], b[0], middle), std::lerp(a[1], b[1], middle)};
        const double radius = std::hypot(m[0], m[1]);
        if (radius < inner)
            continue;
        const PolygonPoint p{std::lerp(a[0], b[0], t0), std::lerp(a[1], b[1], t0)};
        const PolygonPoint q{std::lerp(a[0], b[0], t1), std::lerp(a[1], b[1], t1)};
        const double chord = width * edge_cross;
        const double angle = std::atan2(chord, dot(p, q));
        if (radius >= outer)
        {
            binary64::append_product(area, .5 * annulus, angle);
            uncertain_magnitude += .5 * annulus * std::abs(angle);
        }
        else
        {
            binary64::append_product(area, .5 * width, edge_cross);
            binary64::append_product(area, -.5 * inner * inner, angle);
            uncertain_magnitude += .5 * (std::abs(chord) + inner * inner * std::abs(angle));
        }
    }
}

inline double polygon_sector_area(std::span<const PolygonPoint> polygon,
                                  double inner, double outer,
                                  double angle, double width)
{
    if (!(outer > inner) || !(width > 0)) return 0;
    Sum result, magnitude;
    const auto add_polygon = [&](std::span<const PolygonPoint> clipped)
    {
        for (size_t i = 0; i < clipped.size(); ++i)
            annular_edge_area(clipped[i], clipped[(i + 1) % clipped.size()], inner, outer, result, magnitude);
    };
    constexpr double pi = std::numbers::pi_v<double>;
    if (width == 2 * pi)
        add_polygon(polygon);
    else
    {
        double lower = angle, remaining = width;
        // Wider sectors are the union of disjoint convex wedges.
        while (remaining > 0)
        {
            const double span = std::min(remaining, pi);
            const double cosine = std::cos(lower), sine = std::sin(lower);
            std::vector<PolygonPoint> local;
            local.reserve(polygon.size());
            for (const auto point : polygon)
            {
                Sum radial, transverse;
                binary64::append_product(radial, cosine, point[0]);
                binary64::append_product(radial, sine, point[1]);
                binary64::append_product(transverse, cosine, point[1]);
                binary64::append_product(transverse, -sine, point[0]);
                local.push_back({radial.value(), transverse.value()});
            }
            // Rotate into the starting ray's frame so the closing ray is
            // formed from the width itself. Lower+span can round to lower.
            auto clipped = clip_ray(local, {1., 0.}, 1.);
            const PolygonPoint closing =
                span == pi ? PolygonPoint{-1., 0.} : PolygonPoint{std::cos(span), std::sin(span)};
            clipped = clip_ray(clipped, closing, -1.);
            add_polygon(clipped);
            remaining -= span;
            lower += span;
        }
    }
    // Bound signed cancellation from rounded intersections, chord products
    // and arc angles against their actual operands. Shared arcs contribute
    // only the factored annular area to this magnitude.
    const double roundoff = 32 * std::numeric_limits<double>::epsilon() * magnitude.value();
    const double area = result.value();
    return area < 0. && area >= -roundoff ? 0. : area;
}

} // namespace SimpleFluid::mesh_transfer_detail
