/** @file OrthogonalMeshDecomposition.cc */
#include "geometry/mesh/OrthogonalMeshDecomposition.hh"
#include "geometry/details/GeometryArithmetic.hh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace SimpleFluid::Meshes
{
namespace
{
namespace Arithmetic = SimpleFluid::detail::geometry_arithmetic;
using Arithmetic::Sum;

std::vector<size_t> balanced_cuts(const std::vector<double>& edges, size_t parts)
{
    const size_t cells = edges.size() - 1, base = cells / parts, remainder = cells % parts;
    std::vector<size_t> result(parts + 1);
    // Empty intervals trail the unit-width nonempty intervals, retaining
    // the established leading-owner convention without changing geometry.
    if (parts > cells)
    {
        for (size_t cut = 0; cut <= parts; ++cut)
            result[cut] = std::min(cut, cells);
        return result;
    }
    const int shift = Arithmetic::coordinate_shift(std::max(std::abs(edges.front()), std::abs(edges.back())));
    const double origin = std::scalbn(edges.front(), shift);
    const auto width = [&](size_t edge) { return Arithmetic::difference(std::scalbn(edges[edge], shift), origin); };
    size_t used = 0;
    for (size_t block = 0; block < parts; ++block)
    {
        const size_t remaining = parts - block - 1;
        const bool small = remainder - used <= remaining;
        const bool large = used < remainder;
        const size_t lower = result[block] + base, upper = lower + 1;
        bool choose_large = large;
        if (large && small)
        {
            // Compare the uniform-width target with the midpoint of the two
            // admissible cuts using their exact scaled differences. Ties take
            // the smaller cut as in the original decomposition.
            Sum margin;
            Arithmetic::append_scaled(margin, width(cells), 2 * static_cast<double>(block + 1));
            Arithmetic::append_scaled(margin, width(lower), -static_cast<double>(parts));
            Arithmetic::append_scaled(margin, width(upper), -static_cast<double>(parts));
            choose_large = margin.value() > 0;
        }
        result[block + 1] = choose_large ? upper : lower;
        used += choose_large;
    }
    return result;
}

using Ratio = std::array<Sum, 2>;

double ratio_difference(const Ratio& lhs, const Ratio& rhs)
{
    // Cross-multiply the widths, retaining the product errors and the
    // coordinate difference residuals. Normalize only if a product could
    // leave normal range, since only its sign is needed for ordering.
    const auto compare = [](const Sum& a, const Sum& b, const Sum& c, const Sum& d)
    {
        Sum difference;
        Arithmetic::append_product(difference, a, b);
        Arithmetic::append_product(difference, c, d, -1);
        return difference.value();
    };
    const bool left_zero = lhs[0].value() == 0 || rhs[1].value() == 0;
    const bool right_zero = rhs[0].value() == 0 || lhs[1].value() == 0;
    if (left_zero || right_zero)
        return static_cast<int>(right_zero) - static_cast<int>(left_zero);
    const double left = lhs[0].value() * rhs[1].value(), right = rhs[0].value() * lhs[1].value();
    if (std::isnormal(left) && std::isnormal(right) && std::min(left, right) > 0x1p-900 &&
        std::max(left, right) < 0x1p900)
        return compare(lhs[0], rhs[1], rhs[0], lhs[1]);
    const auto scale = [](const Sum& value, int exponent)
    {
        const auto [high, low] = value.components();
        return Sum::from_components(std::scalbn(high, exponent), std::scalbn(low, exponent));
    };
    const int a = std::ilogb(lhs[0].value()), b = std::ilogb(rhs[1].value());
    const int c = std::ilogb(rhs[0].value()), d = std::ilogb(lhs[1].value());
    const int gap = a + b - c - d;
    if (std::abs(gap) > 1)
        return gap;
    return compare(scale(lhs[0], -a + gap), scale(rhs[1], -b), scale(rhs[0], -c), scale(lhs[1], -d));
}
} // namespace

OrthogonalMeshDecomposition::OrthogonalMeshDecomposition(const OrthogonalIndexer& indexer, const Edges& physical_edges,
    size_t partitions, bool allow_empty, std::optional<Shape> factors)
    : d_partitions(partitions)
{
    if (partitions == 0)
        throw std::invalid_argument("Orthogonal partition count must be positive.");
    for (size_t axis = 0; axis < 3; ++axis)
    {
        d_dimensions[axis] = indexer.num_cells_per_dim[axis];
        const auto& edges = physical_edges[axis];
        if (d_dimensions[axis] == 0 || edges.size() != d_dimensions[axis] + 1)
            throw std::invalid_argument("Orthogonal physical edges do not match cell counts.");
        for (size_t edge = 0; edge < edges.size(); ++edge)
            if (!std::isfinite(edges[edge]) || (edge && !(edges[edge] > edges[edge - 1])))
                throw std::invalid_argument("Orthogonal physical edges must be finite and increasing.");
    }
    if (factors && ((*factors)[0] == 0 || (*factors)[1] == 0 || (*factors)[2] == 0 || partitions % (*factors)[0] != 0 ||
                       partitions / (*factors)[0] % (*factors)[1] != 0 ||
                       partitions / (*factors)[0] / (*factors)[1] != (*factors)[2]))
        throw std::invalid_argument("Orthogonal partition factors must multiply to the partition count.");

    using CountScore = std::tuple<size_t, size_t, size_t>;
    struct Score
    {
        CountScore counts;
        Ratio aspect;
        Sum surface;
    };
    std::optional<Score> best;
    double magnitude = 0;
    for (const auto& edges : physical_edges)
        magnitude = std::max({magnitude, std::abs(edges.front()), std::abs(edges.back())});
    // Cross-products for ordering can use their own common unit. Shift the
    // coordinate intervals only if subtracting opposite endpoints can overflow.
    const int shift = magnitude > 0x1p1022 ? -2 : 0;
    std::array<Sum, 3> widths;
    std::array<int, 3> exponents;
    for (size_t axis = 0; axis < 3; ++axis)
    {
        widths[axis] = Arithmetic::difference(
            std::scalbn(physical_edges[axis].back(), shift), std::scalbn(physical_edges[axis].front(), shift));
        exponents[axis] =
            widths[axis].value() > 0 ? std::ilogb(widths[axis].value()) : std::numeric_limits<int>::min() / 4;
    }
    const int surface_exponent =
        std::max({exponents[0] + exponents[1], exponents[1] + exponents[2], exponents[2] + exponents[0]});
    const int surface_shift = surface_exponent > 900 || surface_exponent < -900 ? -surface_exponent : 0;
    const auto consider = [&](Shape shape)
    {
        Shape active{}, smallest{}, largest{};
        std::array<std::vector<size_t>, 3> cuts;
        std::array<Sum, 3> minimum_width{}, maximum_width{};
        for (size_t axis = 0; axis < 3; ++axis)
        {
            if (!allow_empty && shape[axis] > d_dimensions[axis])
                return;
            active[axis] = std::min(shape[axis], d_dimensions[axis]);
            smallest[axis] = std::max(size_t{1}, d_dimensions[axis] / shape[axis]);
            largest[axis] = d_dimensions[axis] / shape[axis] + (d_dimensions[axis] % shape[axis] != 0);
            cuts[axis] = balanced_cuts(physical_edges[axis], shape[axis]);
            const auto width = [&](size_t begin, size_t end)
            {
                return Arithmetic::difference(
                    std::scalbn(physical_edges[axis][end], shift), std::scalbn(physical_edges[axis][begin], shift));
            };
            minimum_width[axis] = widths[axis];
            for (size_t block = 0; block < shape[axis]; ++block)
            {
                const auto begin = cuts[axis][block], end = cuts[axis][block + 1];
                if (begin == end)
                    continue;
                const auto span = width(begin, end);
                const auto less = [](const Sum& a, const Sum& b)
                {
                    auto difference = a;
                    for (double part : b.components())
                        difference += -part;
                    return difference.value() < 0;
                };
                if (less(span, minimum_width[axis]))
                    minimum_width[axis] = span;
                if (less(maximum_width[axis], span))
                    maximum_width[axis] = span;
            }
        }
        const size_t owners = active[0] * active[1] * active[2];
        const size_t maximum = largest[0] * largest[1] * largest[2];
        const size_t minimum = smallest[0] * smallest[1] * smallest[2];
        const auto one = Sum::from_components(1, 0);
        Ratio aspect{one, one};
        Sum surface;
        for (size_t axis = 0; axis < 3; ++axis)
        {
            for (size_t other = 0; other < 3; ++other)
                if (axis != other)
                {
                    const Ratio candidate{maximum_width[axis], minimum_width[other]};
                    if (ratio_difference(candidate, aspect) > 0)
                        aspect = candidate;
                }
            const size_t interfaces = active[axis] > 1 ? active[axis] - (indexer.periodic_dimensions[axis] ? 0 : 1) : 0;
            Sum face;
            if (interfaces == 0)
                continue;
            for (const double first : widths[(axis + 1) % 3].components())
                for (const double second : widths[(axis + 2) % 3].components())
                    SimpleFluid::detail::binary64::append_scaled_product(face, first, second, surface_shift);
            Arithmetic::append_scaled(surface, face, static_cast<double>(interfaces));
        }
        const Score score{{partitions - owners, maximum, maximum - minimum}, aspect, surface};
        auto wins_tie = [&]
        {
            const double aspect_order = ratio_difference(score.aspect, best->aspect);
            if (aspect_order != 0)
                return aspect_order < 0;
            auto difference = score.surface;
            for (const double part : best->surface.components())
                difference += -part;
            return difference.value() == 0 ? shape < d_factors : difference.value() < 0;
        };
        if (!best || score.counts < best->counts || (score.counts == best->counts && wins_tie()))
        {
            best = score;
            d_factors = shape;
            d_cuts = std::move(cuts);
        }
    };
    if (factors)
        consider(*factors);
    else
        for (size_t i = 1; i <= partitions; ++i)
            if (partitions % i == 0)
                for (size_t j = 1; j <= partitions / i; ++j)
                    if (partitions / i % j == 0)
                        consider({i, j, partitions / i / j});
    if (!best)
        throw std::invalid_argument("No nonempty orthogonal tensor factorization exists for these ranks.");
}

OrthogonalMeshDecomposition::Shape OrthogonalMeshDecomposition::owned_begin(size_t rank) const
{
    if (rank >= d_partitions)
        throw std::out_of_range("Orthogonal partition rank is out of range.");
    const Shape position{rank % d_factors[0], rank / d_factors[0] % d_factors[1], rank / d_factors[0] / d_factors[1]};
    return {d_cuts[0][position[0]], d_cuts[1][position[1]], d_cuts[2][position[2]]};
}

OrthogonalMeshDecomposition::Shape OrthogonalMeshDecomposition::owned_end(size_t rank) const
{
    if (rank >= d_partitions)
        throw std::out_of_range("Orthogonal partition rank is out of range.");
    const Shape position{rank % d_factors[0], rank / d_factors[0] % d_factors[1], rank / d_factors[0] / d_factors[1]};
    return {d_cuts[0][position[0] + 1], d_cuts[1][position[1] + 1], d_cuts[2][position[2] + 1]};
}

size_t OrthogonalMeshDecomposition::num_owned_cells(size_t rank) const
{
    const auto begin = owned_begin(rank), end = owned_end(rank);
    return (end[0] - begin[0]) * (end[1] - begin[1]) * (end[2] - begin[2]);
}

size_t OrthogonalMeshDecomposition::owner(OrthogonalIndexer::CellID cell) const
{
    const Shape coordinates{cell.i, cell.j, cell.k};
    Shape position{};
    for (size_t axis = 0; axis < 3; ++axis)
    {
        if (coordinates[axis] >= d_dimensions[axis])
            throw std::out_of_range("Orthogonal owner cell is out of range.");
        position[axis] = static_cast<size_t>(
            std::upper_bound(d_cuts[axis].begin(), d_cuts[axis].end(), coordinates[axis]) - d_cuts[axis].begin() - 1);
    }
    return position[0] + d_factors[0] * (position[1] + d_factors[1] * position[2]);
}

size_t OrthogonalMeshDecomposition::storage_bytes() const noexcept
{
    size_t bytes = sizeof(*this);
    for (const auto& cuts : d_cuts)
        bytes += cuts.capacity() * sizeof(size_t);
    return bytes;
}
} // namespace SimpleFluid::Meshes
