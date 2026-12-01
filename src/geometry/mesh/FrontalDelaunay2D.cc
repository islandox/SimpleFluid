/**
 * @file FrontalDelaunay2D.cc
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Frontal-Delaunay XY mesh generation implementation.
 * @version 0.1
 * @date 2026-07-21
 *
 * @copyright Copyright (c) 2026
 *
 */

#include "geometry/mesh/FrontalDelaunay2D.hh"
#include "geometry/details/GeometryArithmetic.hh"
#include "geometry/mesh/PredicateSigns2D.hh"

#include <algorithm>
#include <cmath>
#include <compare>
#include <limits>
#include <map>
#include <numbers>
#include <queue>
#include <set>
#include <stdexcept>
#include <utility>

namespace SimpleFluid::Meshes
{
namespace
{

using Vec3 = FrontalDelaunay2D::Vec3;
using Triangle = FrontalDelaunay2D::Triangle;
using detail::PredicateSign;
using detail::orient2d_sign;
using detail::incircle_sign;
namespace Arithmetic = SimpleFluid::detail::geometry_arithmetic;

/** @brief Canonically ordered node pair used as an undirected edge key. */
struct Edge
{
    unsigned node0{};
    unsigned node1{};

    friend auto operator<=>(const Edge&, const Edge&) = default;
};

/**
 * @brief Order two node IDs into a canonical undirected edge.
 * @param node0 First node ID.
 * @param node1 Second node ID.
 * @return Edge with its smaller node ID first.
 */
Edge normalized_edge(unsigned node0, unsigned node1)
{
    return node0 < node1 ? Edge{node0, node1} : Edge{node1, node0};
}

/**
 * @brief Compute squared XY distance between two points.
 * @param a First point.
 * @param b Second point.
 * @return Squared planar distance.
 */
real_t squared_distance(const Vec3& a, const Vec3& b)
{
    const auto dx = a.x - b.x;
    const auto dy = a.y - b.y;
    return dx * dx + dy * dy;
}

/**
 * @brief Test whether both planar coordinates are finite.
 * @param point Point to inspect.
 * @return True when x and y are finite.
 */
bool finite_xy(const Vec3& point)
{
    return std::isfinite(point.x) && std::isfinite(point.y);
}

bool same_xy(const Vec3& a, const Vec3& b)
{
    return a.x == b.x && a.y == b.y;
}

/**
 * @brief Test whether a point lies inside or on a convex CCW polygon.
 * @param polygon Convex counter-clockwise boundary vertices.
 * @param point Point to classify.
 * @return True when the point lies inside or on the boundary.
 */
bool inside_convex_polygon(const Arr<Vec3>& polygon, const Vec3& point)
{
    for (size_t edge = 0; edge < polygon.size(); ++edge)
    {
        if (orient2d_sign(polygon[edge],
                          polygon[(edge + 1) % polygon.size()], point)
            == PredicateSign::Negative)
        {
            return false;
        }
    }
    return true;
}

/**
 * @brief Return true when p is strictly inside a CCW triangle circumcircle.
 * @param a First triangle vertex.
 * @param b Second triangle vertex.
 * @param c Third triangle vertex.
 * @param point Point to classify.
 * @return True when @p point is strictly inside the circumcircle.
 */
bool in_circumcircle(const Vec3& a,
                     const Vec3& b,
                     const Vec3& c,
                     const Vec3& point)
{
    // Every active triangle is constructed CCW and nondegenerate. Exact ties
    // keep the existing diagonal and do not enter a Bowyer-Watson cavity.
    return incircle_sign(a, b, c, point) == PredicateSign::Positive;
}

/**
 * @brief Test whether a point lies inside or on a counter-clockwise triangle.
 * @param a First triangle vertex.
 * @param b Second triangle vertex.
 * @param c Third triangle vertex.
 * @param point Point to classify.
 * @return True when @p point is inside or on the triangle.
 */
bool in_triangle(const Vec3& a,
                 const Vec3& b,
                 const Vec3& c,
                 const Vec3& point)
{
    return orient2d_sign(a, b, point) != PredicateSign::Negative
        && orient2d_sign(b, c, point) != PredicateSign::Negative
        && orient2d_sign(c, a, point) != PredicateSign::Negative;
}

/**
 * @brief Bowyer-Watson triangulation of a unique planar point set.
 * @param input_nodes Unique planar points to triangulate.
 * @return Counter-clockwise triangle connectivity over @p input_nodes.
 * @throws std::invalid_argument If fewer than three points are supplied or
 *         their planar extent is not positive and finite.
 * @throws std::overflow_error If node IDs exceed the connectivity type.
 * @throws std::runtime_error If a point cannot be inserted or no triangle is
 *         produced.
 */
Arr<Triangle> delaunay_triangulate(const Arr<Vec3>& input_nodes)
{
    if (input_nodes.size() < 3)
    {
        throw std::invalid_argument(
            "FrontalDelaunay2D requires at least three distinct points.");
    }
    if (input_nodes.size()
        > static_cast<size_t>(std::numeric_limits<unsigned>::max() - 3U))
    {
        throw std::overflow_error(
            "FrontalDelaunay2D node count exceeds its connectivity type.");
    }

    std::set<std::pair<real_t, real_t>> coordinates;
    for (const auto& point : input_nodes)
    {
        if (!finite_xy(point))
            throw std::invalid_argument("FrontalDelaunay2D has a non-finite point.");
        if (!coordinates.emplace(point.x, point.y).second)
            throw std::invalid_argument("FrontalDelaunay2D has duplicate XY coordinates.");
    }

    real_t xmin = input_nodes.front().x;
    real_t xmax = xmin;
    real_t ymin = input_nodes.front().y;
    real_t ymax = ymin;
    for (const auto& point : input_nodes)
    {
        xmin = std::min(xmin, point.x);
        xmax = std::max(xmax, point.x);
        ymin = std::min(ymin, point.y);
        ymax = std::max(ymax, point.y);
    }

    const auto extent = std::max(xmax - xmin, ymax - ymin);
    if (!(extent > 0.0) || !std::isfinite(extent))
    {
        throw std::invalid_argument(
            "FrontalDelaunay2D point extent must be positive and finite.");
    }

    Arr<Vec3> nodes = input_nodes;
    const auto center_x = 0.5 * (xmin + xmax);
    const auto center_y = 0.5 * (ymin + ymax);
    const auto super0 = static_cast<unsigned>(nodes.size());
    nodes.push_back({center_x - 32.0 * extent,
                     center_y - 16.0 * extent, 0.0});
    const auto super1 = static_cast<unsigned>(nodes.size());
    nodes.push_back({center_x + 32.0 * extent,
                     center_y - 16.0 * extent, 0.0});
    const auto super2 = static_cast<unsigned>(nodes.size());
    nodes.push_back({center_x, center_y + 32.0 * extent, 0.0});
    if (!finite_xy(nodes[super0]) || !finite_xy(nodes[super1])
        || !finite_xy(nodes[super2])
        || orient2d_sign(nodes[super0], nodes[super1], nodes[super2])
               != PredicateSign::Positive)
        throw std::invalid_argument("FrontalDelaunay2D cannot construct a finite supertriangle for this coordinate range.");
    for (const auto& point : input_nodes)
        if (!in_triangle(nodes[super0], nodes[super1], nodes[super2], point))
            throw std::invalid_argument("FrontalDelaunay2D supertriangle does not contain the input coordinates.");

    Arr<Triangle> triangles{{super0, super1, super2}};
    for (unsigned point_id = 0; point_id < input_nodes.size(); ++point_id)
    {
        Arr<bool> remove(triangles.size(), false);
        std::map<Edge, unsigned> cavity_edges;
        for (size_t triangle_id = 0;
             triangle_id < triangles.size(); ++triangle_id)
        {
            const auto& triangle = triangles[triangle_id];
            if (!in_circumcircle(nodes[triangle[0]], nodes[triangle[1]],
                                 nodes[triangle[2]], nodes[point_id]))
            {
                continue;
            }

            remove[triangle_id] = true;
            ++cavity_edges[normalized_edge(triangle[0], triangle[1])];
            ++cavity_edges[normalized_edge(triangle[1], triangle[2])];
            ++cavity_edges[normalized_edge(triangle[2], triangle[0])];
        }

        // A point can lie exactly on an existing edge when circular fronts
        // are co-circular.  Include every containing triangle even when the
        // circumcircle test selected only one side of that edge; otherwise a
        // hanging node and an untriangulated half-edge can remain.
        for (size_t triangle_id = 0;
             triangle_id < triangles.size(); ++triangle_id)
        {
            if (remove[triangle_id])
            {
                continue;
            }
            const auto& triangle = triangles[triangle_id];
            if (!in_triangle(nodes[triangle[0]], nodes[triangle[1]],
                             nodes[triangle[2]], nodes[point_id]))
            {
                continue;
            }
            remove[triangle_id] = true;
            ++cavity_edges[normalized_edge(triangle[0], triangle[1])];
            ++cavity_edges[normalized_edge(triangle[1], triangle[2])];
            ++cavity_edges[normalized_edge(triangle[2], triangle[0])];
        }
        if (cavity_edges.empty())
        {
            throw std::runtime_error(
                "FrontalDelaunay2D could not insert a generated point.");
        }

        Arr<Triangle> next;
        next.reserve(triangles.size() + cavity_edges.size());
        for (size_t triangle_id = 0;
             triangle_id < triangles.size(); ++triangle_id)
        {
            if (!remove[triangle_id])
            {
                next.push_back(triangles[triangle_id]);
            }
        }
        bool inserted = false;
        for (const auto& [edge, count] : cavity_edges)
        {
            if (count != 1)
            {
                continue;
            }
            Triangle triangle{edge.node0, edge.node1, point_id};
            const auto sign = orient2d_sign(nodes[triangle[0]],
                                            nodes[triangle[1]], nodes[triangle[2]]);
            if (sign == PredicateSign::Negative)
            {
                std::swap(triangle[0], triangle[1]);
            }
            if (sign != PredicateSign::Zero)
            {
                next.push_back(triangle);
                inserted = true;
            }
        }
        if (!inserted)
            throw std::runtime_error("FrontalDelaunay2D could not conformingly split an on-edge point.");
        triangles = std::move(next);
    }

    Arr<Triangle> result;
    result.reserve(triangles.size());
    for (auto triangle : triangles)
    {
        if (triangle[0] >= input_nodes.size()
            || triangle[1] >= input_nodes.size()
            || triangle[2] >= input_nodes.size())
        {
            continue;
        }
        if (orient2d_sign(nodes[triangle[0]], nodes[triangle[1]],
                          nodes[triangle[2]]) != PredicateSign::Positive)
        {
            continue;
        }
        result.push_back(triangle);
    }
    if (result.empty())
    {
        throw std::runtime_error(
            "FrontalDelaunay2D failed to construct any triangles.");
    }
    return result;
}

/**
 * @brief Require a non-empty boundary batch name.
 * @param boundary_name Name to validate.
 * @throws std::invalid_argument If @p boundary_name is empty.
 */
void validate_boundary_name(const std::string& boundary_name)
{
    if (boundary_name.empty())
    {
        throw std::invalid_argument(
            "FrontalDelaunay2D boundary name cannot be empty.");
    }
}

/**
 * @brief Require a positive finite target edge length.
 * @param target_edge_length Requested spacing to validate.
 * @throws std::invalid_argument If the spacing is not positive and finite.
 */
void validate_target_length(real_t target_edge_length)
{
    if (!(target_edge_length > 0.0)
        || !std::isfinite(target_edge_length))
    {
        throw std::invalid_argument(
            "FrontalDelaunay2D target edge length must be positive and finite.");
    }
}

/**
 * @brief Validate boundary preservation and edge-manifold invariants.
 * @param mesh Generated mesh to inspect.
 * @throws std::runtime_error If nodes are orphaned, boundary edges are lost,
 *         or the triangulation contains holes or non-manifold edges.
 */
void verify_boundary_edges(const FrontalDelaunay2D::Result& mesh)
{
    std::map<Edge, unsigned> mesh_edges;
    ArrBool used_nodes(mesh.nodes.size(), false);
    for (const auto& triangle : mesh.triangles)
    {
        used_nodes[triangle[0]] = true;
        used_nodes[triangle[1]] = true;
        used_nodes[triangle[2]] = true;
        ++mesh_edges[normalized_edge(triangle[0], triangle[1])];
        ++mesh_edges[normalized_edge(triangle[1], triangle[2])];
        ++mesh_edges[normalized_edge(triangle[2], triangle[0])];
    }

    if (std::find(used_nodes.begin(), used_nodes.end(), false)
        != used_nodes.end())
    {
        throw std::runtime_error(
            "FrontalDelaunay2D generated an orphan node.");
    }

    std::map<Edge, bool> declared_boundary_edges;
    for (const auto& boundary : mesh.boundary_edges)
    {
        const auto edge = normalized_edge(boundary.node0, boundary.node1);
        declared_boundary_edges.emplace(edge, true);
        const auto iter = mesh_edges.find(edge);
        if (iter == mesh_edges.end() || iter->second != 1)
        {
            throw std::runtime_error(
                "FrontalDelaunay2D failed to preserve a boundary edge.");
        }
    }

    for (const auto& [edge, count] : mesh_edges)
    {
        if (count > 2)
        {
            throw std::runtime_error(
                "FrontalDelaunay2D generated a non-manifold edge.");
        }
        if (count == 1 && !declared_boundary_edges.contains(edge))
        {
            throw std::runtime_error(
                "FrontalDelaunay2D generated an interior hole or hanging edge.");
        }
    }
}

/** @brief Validate a fixed strictly convex CCW loop and append its signed fan. */
void append_fixed_loop(const Arr<Vec3>& loop, Arithmetic::Sum& net, double orientation)
{
    if (loop.size() < 3)
    {
        throw std::invalid_argument(
            "FrontalDelaunay2D fixed loops require at least three vertices.");
    }
    for (const auto& point : loop)
    {
        if (!finite_xy(point))
        {
            throw std::invalid_argument(
                "FrontalDelaunay2D fixed loop has a non-finite coordinate.");
        }
    }
    Arithmetic::Sum area;
    for (size_t edge = 0; edge < loop.size(); ++edge)
    {
        const auto& a = loop[edge];
        const auto& b = loop[(edge + 1) % loop.size()];
        if (same_xy(a, b))
        {
            throw std::invalid_argument(
                "FrontalDelaunay2D fixed loop has a repeated vertex.");
        }
        // Checking every vertex also rejects multiply wound star polygons.
        for (size_t vertex = 0; vertex < loop.size(); ++vertex)
        {
            if (vertex != edge && vertex != (edge + 1) % loop.size()
                && orient2d_sign(a, b, loop[vertex]) != PredicateSign::Positive)
            {
                throw std::invalid_argument(
                    "FrontalDelaunay2D fixed loops must be strictly convex and CCW.");
            }
        }
        const auto triangle = Arithmetic::signed_xy_area_twice(loop.front(), a, b);
        area.append(triangle);
        Arithmetic::append_scaled(net, triangle, orientation);
    }
    if (!(area.value() > 0) || !std::isfinite(area.value()))
    {
        throw std::invalid_argument(
            "FrontalDelaunay2D fixed loop area must be positive and finite.");
    }
}

/** @brief Whether two open segments cross away from their endpoints. */
bool proper_segment_crossing(const Vec3& a, const Vec3& b,
                             const Vec3& c, const Vec3& d)
{
    const auto abc = orient2d_sign(a, b, c);
    const auto abd = orient2d_sign(a, b, d);
    const auto cda = orient2d_sign(c, d, a);
    const auto cdb = orient2d_sign(c, d, b);
    return ((abc == PredicateSign::Positive && abd == PredicateSign::Negative)
            || (abc == PredicateSign::Negative && abd == PredicateSign::Positive))
        && ((cda == PredicateSign::Positive && cdb == PredicateSign::Negative)
            || (cda == PredicateSign::Negative && cdb == PredicateSign::Positive));
}

/** @brief Triangulate one simple constraint-cavity side by removing ears. */
Arr<Triangle> triangulate_cavity(Arr<unsigned> polygon, const Arr<Vec3>& nodes)
{
    Arr<Triangle> result;
    if (polygon.size() < 3) return result;
    Arr<Vec3> polygon_points;
    polygon_points.reserve(polygon.size());
    for (const auto node : polygon) polygon_points.push_back(nodes[node]);
    const auto winding = detail::polygon_area_sign(polygon_points);
    if (winding == PredicateSign::Zero)
        throw std::runtime_error("FrontalDelaunay2D fixed-segment cavity has zero winding.");
    if (winding == PredicateSign::Negative)
        std::reverse(polygon.begin(), polygon.end());
    while (polygon.size() > 3)
    {
        bool removed = false;
        for (size_t i = 0; i < polygon.size(); ++i)
        {
            const auto a = polygon[(i + polygon.size() - 1) % polygon.size()];
            const auto b = polygon[i];
            const auto c = polygon[(i + 1) % polygon.size()];
            if (orient2d_sign(nodes[a], nodes[b], nodes[c]) != PredicateSign::Positive) continue;
            bool contains_node = false;
            for (const auto node : polygon)
            {
                if (node != a && node != b && node != c
                    && in_triangle(nodes[a], nodes[b], nodes[c], nodes[node]))
                {
                    contains_node = true;
                    break;
                }
            }
            if (contains_node) continue;
            result.push_back({a, b, c});
            polygon.erase(polygon.begin() + static_cast<ptrdiff_t>(i));
            removed = true;
            break;
        }
        if (!removed)
        {
            throw std::runtime_error(
                "FrontalDelaunay2D could not triangulate a fixed-segment cavity.");
        }
    }
    if (orient2d_sign(nodes[polygon[0]], nodes[polygon[1]], nodes[polygon[2]])
        != PredicateSign::Positive)
    {
        throw std::runtime_error(
            "FrontalDelaunay2D fixed-segment cavity is degenerate.");
    }
    result.push_back({polygon[0], polygon[1], polygon[2]});
    return result;
}

/** @brief Insert a missing fixed edge by retriangulating its crossed cavity. */
void recover_fixed_edge(Arr<Triangle>& triangles, const Arr<Vec3>& nodes,
                        const Edge& fixed)
{
    ArrBool remove(triangles.size(), false);
    bool crossed = false;
    for (size_t t = 0; t < triangles.size(); ++t)
    {
        for (unsigned side = 0; side < 3; ++side)
        {
            const auto edge = normalized_edge(
                triangles[t][side], triangles[t][(side + 1U) % 3U]);
            if (edge == fixed) return;
            if (proper_segment_crossing(nodes[fixed.node0], nodes[fixed.node1],
                                         nodes[edge.node0], nodes[edge.node1]))
            {
                remove[t] = true;
                crossed = true;
            }
        }
    }
    if (!crossed)
    {
        throw std::runtime_error(
            "FrontalDelaunay2D cannot recover a fixed boundary segment.");
    }

    std::map<Edge, unsigned> cavity_edges;
    Arr<Triangle> retained;
    for (size_t t = 0; t < triangles.size(); ++t)
    {
        if (!remove[t])
        {
            retained.push_back(triangles[t]);
            continue;
        }
        for (unsigned side = 0; side < 3; ++side)
        {
            ++cavity_edges[normalized_edge(
                triangles[t][side], triangles[t][(side + 1U) % 3U])];
        }
    }
    std::map<unsigned, Arr<unsigned>> neighbors;
    for (const auto& [edge, count] : cavity_edges)
    {
        if (count == 1)
        {
            neighbors[edge.node0].push_back(edge.node1);
            neighbors[edge.node1].push_back(edge.node0);
        }
    }
    for (const auto& [node, adjacent] : neighbors)
    {
        (void)node;
        if (adjacent.size() != 2)
        {
            throw std::runtime_error(
                "FrontalDelaunay2D fixed-segment cavity is not a simple loop.");
        }
    }
    if (!neighbors.contains(fixed.node0) || !neighbors.contains(fixed.node1))
    {
        throw std::runtime_error(
            "FrontalDelaunay2D fixed-segment endpoint is missing from its cavity.");
    }
    for (const auto first : neighbors.at(fixed.node0))
    {
        Arr<unsigned> polygon{fixed.node0};
        auto previous = fixed.node0;
        auto current = first;
        while (current != fixed.node1)
        {
            if (polygon.size() >= neighbors.size())
            {
                throw std::runtime_error(
                    "FrontalDelaunay2D fixed-segment cavity traversal failed.");
            }
            polygon.push_back(current);
            const auto& adjacent = neighbors.at(current);
            const auto next = adjacent[0] == previous ? adjacent[1] : adjacent[0];
            previous = current;
            current = next;
        }
        polygon.push_back(fixed.node1);
        const auto replacement = triangulate_cavity(std::move(polygon), nodes);
        retained.insert(retained.end(), replacement.begin(), replacement.end());
    }
    triangles = std::move(retained);
}

/** @brief Restore the Delaunay criterion without flipping fixed segments. */
void legalize_free_edges(Arr<Triangle>& triangles, const Arr<Vec3>& nodes,
                        const std::set<Edge>& fixed_edges)
{
    // Only edges affected by segment recovery can need legalization. Rebuild
    // adjacency after each flip to keep stale triangle references impossible.
    const auto count = triangles.size();
    const auto maximum = std::numeric_limits<size_t>::max();
    const auto flip_limit = count != 0 && count > maximum / count / 16 ? maximum : 16 * count * count;
    size_t flips = 0;
    while (true)
    {
        std::map<Edge, Arr<size_t>> adjacency;
        for (size_t t = 0; t < triangles.size(); ++t)
        {
            for (unsigned side = 0; side < 3; ++side)
            {
                adjacency[normalized_edge(triangles[t][side],
                           triangles[t][(side + 1U) % 3U])].push_back(t);
            }
        }
        bool flipped = false;
        for (const auto& [edge, adjacent] : adjacency)
        {
            if (adjacent.size() != 2 || fixed_edges.contains(edge)) continue;
            const auto& first = triangles[adjacent[0]];
            const auto& second = triangles[adjacent[1]];
            const auto opposite = [&](const Triangle& triangle)
            {
                for (const auto node : triangle)
                {
                    if (node != edge.node0 && node != edge.node1) return node;
                }
                throw std::runtime_error("FrontalDelaunay2D has a degenerate edge.");
            };
            const auto c = opposite(first);
            const auto d = opposite(second);
            if (!proper_segment_crossing(nodes[edge.node0], nodes[edge.node1],
                                          nodes[c], nodes[d])
                || !in_circumcircle(nodes[first[0]], nodes[first[1]],
                                    nodes[first[2]], nodes[d])) continue;
            Triangle replacement0{c, d, edge.node0};
            Triangle replacement1{d, c, edge.node1};
            for (auto* triangle : {&replacement0, &replacement1})
            {
                if (orient2d_sign(nodes[(*triangle)[0]], nodes[(*triangle)[1]],
                                  nodes[(*triangle)[2]]) == PredicateSign::Negative)
                {
                    std::swap((*triangle)[0], (*triangle)[1]);
                }
            }
            triangles[adjacent[0]] = replacement0;
            triangles[adjacent[1]] = replacement1;
            flipped = true;
            if (++flips > flip_limit)
            {
                throw std::runtime_error(
                    "FrontalDelaunay2D fixed-edge legalization did not terminate.");
            }
            break;
        }
        if (!flipped) return;
    }
}

/** Clip regions on the right of directed boundary segments by adjacency. */
void remove_outside_triangles(Arr<Triangle>& triangles, const Arr<Vec3>& nodes,
                              const Arr<FrontalDelaunay2D::BoundaryEdge>& boundary_edges,
                              const std::set<Edge>& fixed_edges)
{
    std::map<Edge, Arr<size_t>> adjacency;
    for (size_t t = 0; t < triangles.size(); ++t)
        for (unsigned side = 0; side < 3; ++side)
            adjacency[normalized_edge(triangles[t][side],
                triangles[t][(side + 1U) % 3U])].push_back(t);

    ArrBool outside(triangles.size(), false);
    std::queue<size_t> pending;
    for (const auto& boundary : boundary_edges)
    {
        const auto a = boundary.node0;
        const auto b = boundary.node1;
        const auto iter = adjacency.find(normalized_edge(a, b));
        if (iter == adjacency.end())
            throw std::runtime_error("FrontalDelaunay2D lost a fixed boundary edge before clipping.");
        for (const auto t : iter->second)
        {
            for (const auto v : triangles[t])
            {
                if (v == a || v == b) continue;
                if (orient2d_sign(nodes[a], nodes[b], nodes[v])
                    == PredicateSign::Negative && !outside[t])
                {
                    outside[t] = true;
                    pending.push(t);
                }
            }
        }
    }
    while (!pending.empty())
    {
        const auto t = pending.front();
        pending.pop();
        for (unsigned side = 0; side < 3; ++side)
        {
            const auto edge = normalized_edge(triangles[t][side],
                triangles[t][(side + 1U) % 3U]);
            if (fixed_edges.contains(edge)) continue;
            for (const auto other : adjacency.at(edge))
            {
                if (!outside[other])
                {
                    outside[other] = true;
                    pending.push(other);
                }
            }
        }
    }
    Arr<Triangle> retained;
    retained.reserve(triangles.size());
    for (size_t t = 0; t < triangles.size(); ++t)
        if (!outside[t]) retained.push_back(triangles[t]);
    triangles = std::move(retained);
}

} // namespace

FrontalDelaunay2D::Result FrontalDelaunay2D::triangulate(
    const Arr<Vec3>& supplied_boundary,
    real_t target_edge_length,
    const std::string& boundary_name)
{
    validate_target_length(target_edge_length);
    validate_boundary_name(boundary_name);

    Arr<Vec3> boundary = supplied_boundary;
    if (boundary.size() > 1 && same_xy(boundary.front(), boundary.back()))
    {
        boundary.pop_back();
    }
    if (boundary.size() < 3)
    {
        throw std::invalid_argument(
            "FrontalDelaunay2D polygon requires at least three vertices.");
    }
    for (auto& point : boundary)
    {
        if (!finite_xy(point))
        {
            throw std::invalid_argument(
                "FrontalDelaunay2D polygon contains a non-finite coordinate.");
        }
        point.z = 0.0;
    }

    Arithmetic::Sum area_sum;
    bool saw_strict_corner = false;
    for (size_t vertex = 0; vertex < boundary.size(); ++vertex)
    {
        const auto& current = boundary[vertex];
        const auto& next = boundary[(vertex + 1) % boundary.size()];
        if (same_xy(current, next))
        {
            throw std::invalid_argument(
                "FrontalDelaunay2D polygon contains a zero-length edge.");
        }
        area_sum.append(Arithmetic::signed_xy_area_twice(boundary.front(), current, next));

        const auto turn = orient2d_sign(
            current, next, boundary[(vertex + 2) % boundary.size()]);
        if (turn == PredicateSign::Negative)
        {
            throw std::invalid_argument(
                "FrontalDelaunay2D currently requires a convex polygon.");
        }
        saw_strict_corner = saw_strict_corner || turn == PredicateSign::Positive;
    }
    for (size_t edge = 0; edge < boundary.size(); ++edge)
    {
        for (const auto& point : boundary)
        {
            if (orient2d_sign(boundary[edge],
                              boundary[(edge + 1) % boundary.size()], point)
                == PredicateSign::Negative)
            {
                throw std::invalid_argument(
                    "FrontalDelaunay2D currently requires a convex polygon.");
            }
        }
    }
    if (detail::polygon_area_sign(boundary) != PredicateSign::Positive
        || !saw_strict_corner || !std::isfinite(area_sum.value()))
    {
        throw std::invalid_argument(
            "FrontalDelaunay2D polygon must be counter-clockwise and non-degenerate.");
    }

    Result result;
    for (size_t edge = 0; edge < boundary.size(); ++edge)
    {
        const auto& point0 = boundary[edge];
        const auto& point1 = boundary[(edge + 1) % boundary.size()];
        const auto length = std::sqrt(squared_distance(point0, point1));
        const auto segments = std::max<size_t>(
            1, static_cast<size_t>(std::ceil(length / target_edge_length)));
        for (size_t segment = 0; segment < segments; ++segment)
        {
            const auto fraction = static_cast<real_t>(segment)
                                / static_cast<real_t>(segments);
            result.nodes.push_back({
                point0.x + fraction * (point1.x - point0.x),
                point0.y + fraction * (point1.y - point0.y), 0.0});
        }
    }

    const auto boundary_node_count = static_cast<unsigned>(result.nodes.size());
    result.boundary_edges.reserve(boundary_node_count);
    for (unsigned node = 0; node < boundary_node_count; ++node)
    {
        result.boundary_edges.push_back(
            {node, (node + 1U) % boundary_node_count, boundary_name});
    }

    // Seed one inward equilateral point per boundary segment, then advance
    // accepted points in approximately hexagonal fronts.
    std::queue<unsigned> active_front;
    const auto minimum_spacing = 0.58 * target_edge_length;
    const auto minimum_spacing_squared = minimum_spacing * minimum_spacing;
    auto try_insert = [&](const Vec3& candidate) -> bool
    {
        if (!inside_convex_polygon(boundary, candidate))
        {
            return false;
        }
        for (const auto& node : result.nodes)
        {
            if (squared_distance(candidate, node)
                < minimum_spacing_squared)
            {
                return false;
            }
        }
        result.nodes.push_back(candidate);
        active_front.push(static_cast<unsigned>(result.nodes.size() - 1));
        return true;
    };

    for (unsigned node = 0; node < boundary_node_count; ++node)
    {
        const auto& point0 = result.nodes[node];
        const auto& point1 = result.nodes[(node + 1U) % boundary_node_count];
        const auto dx = point1.x - point0.x;
        const auto dy = point1.y - point0.y;
        try_insert({0.5 * (point0.x + point1.x)
                        - 0.5 * std::sqrt(3.0) * dy,
                    0.5 * (point0.y + point1.y)
                        + 0.5 * std::sqrt(3.0) * dx,
                    0.0});
    }

    const auto maximum_nodes = std::max<size_t>(
        boundary_node_count + 1U,
        boundary_node_count
            + 16U * static_cast<size_t>(
                std::ceil(static_cast<double>(area_sum.value())
                        / (target_edge_length * target_edge_length))));
    while (!active_front.empty() && result.nodes.size() < maximum_nodes)
    {
        const auto point = result.nodes[active_front.front()];
        active_front.pop();
        for (unsigned direction = 0; direction < 6; ++direction)
        {
            const auto angle = std::numbers::pi_v<real_t>
                             * static_cast<real_t>(direction) / 3.0;
            try_insert({point.x + target_edge_length * std::cos(angle),
                        point.y + target_edge_length * std::sin(angle),
                        0.0});
        }
    }

    result.triangles = delaunay_triangulate(result.nodes);
    std::set<Edge> fixed_edges;
    for (const auto& boundary_edge : result.boundary_edges)
    {
        const auto edge = normalized_edge(boundary_edge.node0, boundary_edge.node1);
        recover_fixed_edge(result.triangles, result.nodes, edge);
        fixed_edges.insert(edge);
    }
    remove_outside_triangles(result.triangles, result.nodes,
                             result.boundary_edges, fixed_edges);
    legalize_free_edges(result.triangles, result.nodes, fixed_edges);
    verify_boundary_edges(result);
    return result;
}

FrontalDelaunay2D::Result FrontalDelaunay2D::triangulate_annulus(
    const Arr<Vec3>& outer_boundary,
    const Arr<Vec3>& inner_boundary,
    real_t target_edge_length,
    const std::string& outer_name,
    const std::string& inner_name)
{
    validate_target_length(target_edge_length);
    validate_boundary_name(outer_name);
    validate_boundary_name(inner_name);
    Arithmetic::Sum annular_area;
    append_fixed_loop(outer_boundary, annular_area, 1);
    append_fixed_loop(inner_boundary, annular_area, -1);
    for (const auto& point : inner_boundary)
    {
        for (size_t edge = 0; edge < outer_boundary.size(); ++edge)
        {
            if (orient2d_sign(outer_boundary[edge],
                                  outer_boundary[(edge + 1) % outer_boundary.size()],
                                  point) != PredicateSign::Positive)
            {
                throw std::invalid_argument(
                    "FrontalDelaunay2D inner loop must lie strictly inside the outer loop.");
            }
        }
    }
    const double twice_area = annular_area.value();
    const auto boundary_count = outer_boundary.size() + inner_boundary.size();
    constexpr auto node_limit = std::numeric_limits<unsigned>::max() - 3U;
    constexpr auto spacing_error = "FrontalDelaunay2D requested annular spacing exceeds its node ID range.";
    if (boundary_count > node_limit)
        throw std::overflow_error(spacing_error);
    const int shift = Arithmetic::coordinate_shift(target_edge_length);
    const double spacing = std::scalbn(target_edge_length, shift);
    Arithmetic::Sum area_in_spacing_unit;
    for (const double part : annular_area.components())
        area_in_spacing_unit += std::scalbn(part, 2 * shift);
    Arithmetic::Sum spacing_squared;
    SimpleFluid::detail::binary64::append_product(spacing_squared, spacing, spacing);
    const auto block_limit = (node_limit - boundary_count) / 16;
    const auto blocks = std::max(
        size_t{1}, Arithmetic::interval_ceiling(area_in_spacing_unit, spacing_squared, block_limit, spacing_error));
    if (blocks > block_limit)
        throw std::overflow_error(spacing_error);
    const auto maximum_nodes = boundary_count + 16 * blocks;
    Result result;
    result.nodes.reserve(boundary_count);
    result.boundary_edges.reserve(boundary_count);
    for (const auto* loop : {&outer_boundary, &inner_boundary})
    {
        const auto offset = static_cast<unsigned>(result.nodes.size());
        const auto count = static_cast<unsigned>(loop->size());
        const bool inner = loop == &inner_boundary;
        for (unsigned node = 0; node < count; ++node)
        {
            result.nodes.push_back({(*loop)[node].x, (*loop)[node].y, 0.0});
            const auto a = offset + node;
            const auto b = offset + (node + 1U) % count;
            result.boundary_edges.push_back(
                inner ? BoundaryEdge{b, a, inner_name}
                      : BoundaryEdge{a, b, outer_name});
        }
    }

    std::queue<unsigned> active_front;
    const auto minimum_spacing_squared = std::pow(0.58 * target_edge_length, 2);
    const auto try_insert = [&](const Vec3& candidate)
    {
        if (!finite_xy(candidate)
            || !inside_convex_polygon(outer_boundary, candidate)
            || inside_convex_polygon(inner_boundary, candidate)) return false;
        // Interior points cannot subdivide a caller-owned interface segment.
        // A small clearance also avoids sliver triangles along long segments.
        for (const auto& edge : result.boundary_edges)
        {
            const auto& a = result.nodes[edge.node0];
            const auto& b = result.nodes[edge.node1];
            const auto dx = b.x - a.x;
            const auto dy = b.y - a.y;
            const auto length_squared = dx * dx + dy * dy;
            const auto fraction = std::clamp(
                ((candidate.x - a.x) * dx + (candidate.y - a.y) * dy)
                / length_squared, 0.0, 1.0);
            const Vec3 nearest{a.x + fraction * dx, a.y + fraction * dy, 0.0};
            const auto clearance = 0.2 * std::min(
                target_edge_length, std::sqrt(length_squared));
            if (squared_distance(candidate, nearest) <= clearance * clearance)
                return false;
        }
        for (const auto& node : result.nodes)
        {
            if (squared_distance(candidate, node) < minimum_spacing_squared)
                return false;
        }
        if (result.nodes.size() >= maximum_nodes)
        {
            throw std::runtime_error(
                "FrontalDelaunay2D annular front exceeded its point-placement bound.");
        }
        result.nodes.push_back(candidate);
        active_front.push(static_cast<unsigned>(result.nodes.size() - 1));
        return true;
    };
    for (const auto& edge : result.boundary_edges)
    {
        // Copy coordinates: accepting this point may reallocate result.nodes.
        const auto a = result.nodes[edge.node0];
        const auto b = result.nodes[edge.node1];
        const auto dx = b.x - a.x;
        const auto dy = b.y - a.y;
        const auto length = std::hypot(dx, dy);
        const auto offset = std::max(0.5 * std::sqrt(3.0) * length,
                                     0.65 * target_edge_length);
        try_insert({0.5 * (a.x + b.x) - offset * dy / length,
                    0.5 * (a.y + b.y) + offset * dx / length, 0.0});
    }
    while (!active_front.empty())
    {
        const auto point = result.nodes[active_front.front()];
        active_front.pop();
        for (unsigned direction = 0; direction < 6; ++direction)
        {
            const auto angle = std::numbers::pi_v<real_t> * direction / 3.0;
            try_insert({point.x + target_edge_length * std::cos(angle),
                        point.y + target_edge_length * std::sin(angle), 0.0});
        }
    }

    result.triangles = delaunay_triangulate(result.nodes);
    std::set<Edge> fixed_edges;
    for (const auto& boundary : result.boundary_edges)
    {
        const auto edge = normalized_edge(boundary.node0, boundary.node1);
        recover_fixed_edge(result.triangles, result.nodes, edge);
        fixed_edges.insert(edge);
    }
    remove_outside_triangles(result.triangles, result.nodes,
                             result.boundary_edges, fixed_edges);
    legalize_free_edges(result.triangles, result.nodes, fixed_edges);
    verify_boundary_edges(result);
    Arithmetic::Sum area_discrepancy = annular_area;
    for (const auto& triangle : result.triangles)
    {
        const auto area = Arithmetic::signed_xy_area_twice(
            result.nodes[triangle[0]], result.nodes[triangle[1]], result.nodes[triangle[2]]);
        if (orient2d_sign(result.nodes[triangle[0]], result.nodes[triangle[1]],
                          result.nodes[triangle[2]]) != PredicateSign::Positive)
        {
            throw std::runtime_error(
                "FrontalDelaunay2D annular triangle has non-positive area.");
        }
        Arithmetic::append_scaled(area_discrepancy, area, -1);
    }
    if (!(twice_area > 0) ||
        std::abs(area_discrepancy.value()) / twice_area > 4096 * std::numeric_limits<real_t>::epsilon() ||
        result.triangles.size() != 2U * result.nodes.size() - boundary_count)
    {
        throw std::runtime_error(
            "FrontalDelaunay2D annular triangulation does not cover its polygon domain.");
    }
    return result;
}

FrontalDelaunay2D::Result FrontalDelaunay2D::triangulate_disk(
    const ArrReal& radial_edges,
    real_t target_edge_length,
    const std::string& boundary_name)
{
    validate_target_length(target_edge_length);
    validate_boundary_name(boundary_name);
    if (radial_edges.size() < 2 || radial_edges.front() != 0.0)
    {
        throw std::invalid_argument(
            "FrontalDelaunay2D disk radii must start at zero and contain a positive radius.");
    }
    for (size_t radius_id = 0; radius_id < radial_edges.size(); ++radius_id)
    {
        if (!std::isfinite(radial_edges[radius_id])
            || (radius_id > 0
                && radial_edges[radius_id] <= radial_edges[radius_id - 1]))
        {
            throw std::invalid_argument(
                "FrontalDelaunay2D disk radii must be finite and strictly increasing.");
        }
    }

    Result result;
    result.nodes.push_back({0.0, 0.0, 0.0});
    unsigned outer_node_count = 0;
    unsigned outer_node_offset = 0;
    // Insert circular fronts from the center outward.  This ordering keeps
    // the center as an explicit vertex instead of placing it later on an
    // arbitrary diameter edge in a co-circular intermediate triangulation.
    // Alternating phase avoids aligned spokes between adjacent fronts.
    for (size_t ring = 1; ring < radial_edges.size(); ++ring)
    {
        const auto radius = radial_edges[ring];
        const auto node_count = std::max<size_t>(
            6, static_cast<size_t>(std::ceil(
                2.0 * std::numbers::pi_v<real_t> * radius
              / target_edge_length)));
        if (ring + 1 == radial_edges.size())
        {
            outer_node_count = static_cast<unsigned>(node_count);
            outer_node_offset = static_cast<unsigned>(result.nodes.size());
        }
        const auto phase = (ring % 2U)
                         * std::numbers::pi_v<real_t>
                         / static_cast<real_t>(node_count);
        for (size_t node = 0; node < node_count; ++node)
        {
            const auto angle = phase
                             + 2.0 * std::numbers::pi_v<real_t>
                             * static_cast<real_t>(node)
                             / static_cast<real_t>(node_count);
            result.nodes.push_back(
                {radius * std::cos(angle), radius * std::sin(angle), 0.0});
        }
    }

    result.boundary_edges.reserve(outer_node_count);
    for (unsigned node = 0; node < outer_node_count; ++node)
    {
        result.boundary_edges.push_back(
            {outer_node_offset + node,
             outer_node_offset + (node + 1U) % outer_node_count,
             boundary_name});
    }
    result.triangles = delaunay_triangulate(result.nodes);
    verify_boundary_edges(result);
    return result;
}

} // namespace SimpleFluid::Meshes
