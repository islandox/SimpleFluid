/** @file LowMachHydrostatic.cc
 * @brief Certify stored hydrostatic columns and reconstruct the balanced cell pressure gradient.
 */
#include "solvers/details/LowMachHydrostatic.hh"
#include "FVM/CellOperators.hh"
#include "equations/CollectiveValidation.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <variant>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace low_mach_detail
{
std::optional<size_t> axial_column(const Solver::Mesh& mesh, const Solver::Vector& gravity)
{
    const auto* cartesian = std::get_if<Solver::Mesh::CartesianPtr>(&mesh.variant());
    if (!cartesian)
    {
        if (gravity.z == 0. || gravity.x != 0. || gravity.y != 0.)
            return std::nullopt;
        // A hydrostatic column does not close across a periodic seam in the force direction.
        if (const auto* cylinder = std::get_if<Solver::Mesh::CylindricalPtr>(&mesh.variant()))
            if (!(*cylinder)->indexer().periodic_dimensions[Solver::Mesh::Cylindrical::AXIAL])
                return 2;
        if (const auto* layered = std::get_if<Solver::Mesh::SemiStructuredPtr>(&mesh.variant()))
            if (!(*layered)->indexer().axial_periodic)
                return 2;
        return std::nullopt;
    }
    const auto& dimensions = (*cartesian)->num_cells_per_dimension();
    std::optional<size_t> axis;
    for (size_t k = 0; k < dimensions.size(); ++k)
    {
        if (dimensions[k] > 1)
        {
            if (axis || gravity.component(k) == 0. || (*cartesian)->indexer().periodic_dimensions[k])
                return std::nullopt;
            axis = k;
        }
        else if (gravity.component(k) != 0.)
            return std::nullopt;
    }
    return axis;
}

namespace
{
// Columns contain triples of projected coordinate, density and absolute pressure, in native axial order.
// Intersect the stored pressures' rounding bins in offsets from one pressure.
bool common_column_pressure_datum(
    std::span<const double> minimum_column, double g, std::span<const double> maximum_column = {})
{
    if (minimum_column.empty() && maximum_column.empty())
        return true;
    const double anchor = (minimum_column.empty() ? maximum_column : minimum_column)[2];
    constexpr double infinity = std::numeric_limits<double>::infinity();
    double lower = -infinity, upper = infinity;
    for (const auto column : {minimum_column, maximum_column})
    {
        if (column.empty())
            continue;
        NativeSum center;
        center += column[2] - anchor;
        for (size_t j = 0; j < column.size(); j += 3)
        {
            const double pressure = column[j + 2];
            if (j)
            {
                const double dx = column[j] - column[j - 3];
                const double prior_pressure = column[j - 1];
                if (!(dx > 0.) || !std::isfinite(dx) ||
                    (pressure != prior_pressure && (pressure > prior_pressure) != (g > 0.)))
                    return false;
                // A rounded plateau can be hydrostatic. The common datum interval
                // below still rejects any resolved head that a plateau would conceal.
                // Work in pressure offsets so an absolute datum cannot swallow the midpoint width.
                center += pressure - prior_pressure;
                const double half_acceleration = -.5 * g;
                const double path = half_acceleration * dx;
                const double path_roundoff = fused(half_acceleration, dx, -path);
                for (double density : {column[j - 2], column[j + 1]})
                {
                    add_product(center, path, density);
                    center += path_roundoff * density;
                }
            }
            const double previous = std::nextafter(pressure, -infinity);
            const double next = std::nextafter(pressure, infinity);
            if (!std::isfinite(previous) || !std::isfinite(next) || !std::isfinite(center.value()))
                return false;
            auto lo = center, hi = center;
            const double lo_offset = .5 * (previous - pressure), hi_offset = .5 * (next - pressure);
            lo += lo_offset;
            hi += hi_offset;
            // At a tie, use native rounding to decide whether the stored pressure owns the endpoint.
            if (pressure + lo_offset != pressure)
                lower = std::max(lower, std::nextafter(lo.value(), infinity));
            else
                lower = std::max(lower, lo.value());
            if (pressure + hi_offset != pressure)
                upper = std::min(upper, std::nextafter(hi.value(), -infinity));
            else
                upper = std::min(upper, hi.value());
            if (lower > upper)
                return false;
        }
    }
    return true;
}

// Intersect pressure-datum intervals for both limiting hydrostatic profiles. Every vertical path
// through the mesh has an integrated head between these two, since all edge heights are positive.
bool cylindrical_layers_at_stored_pressure(
    const Solver::Mesh& mesh, double acceleration, double p0, const ScalarField& rho, const ScalarField& pi)
{
    const std::span<const double> edges = mesh.visit(
        [](const auto& native) -> std::span<const double>
        {
            using Native = std::remove_cvref_t<decltype(native)>;
            if constexpr (std::is_same_v<Native, Solver::Mesh::Cylindrical>)
                return native.cell_edges()[Native::AXIAL];
            else if constexpr (std::is_same_v<Native, Solver::Mesh::SemiStructured>)
                return native.z_edges();
            else
                return {};
        });
    const size_t layers = edges.size() - 1;
    collective_detail::require_uniform_value(
        mesh, static_cast<unsigned long long>(layers), "Axial pressure layer count");
    std::vector<double> minimum, maximum, local_min, local_max;
    collective_detail::collective_local_validation(mesh, "Cylindrical hydrostatic profiles",
        [&]
        {
            check(layers > 0 && layers <= local_min.max_size() / 3, "Invalid axial pressure layer count.");
            local_min.assign(3 * layers, std::numeric_limits<double>::infinity());
            local_max.assign(3 * layers, -std::numeric_limits<double>::infinity());
            minimum.resize(local_min.size());
            maximum.resize(local_max.size());
            for (size_t c = 0; c < mesh.num_owned_cells(); ++c)
            {
                const auto cell = static_cast<LO>(c);
                const double z = mesh.cell_centroid(cell).z;
                const auto end = std::upper_bound(edges.begin(), edges.end(), z);
                check(end != edges.begin() && end != edges.end(), "Cell center outside cylindrical pressure layers.");
                const auto row = 3 * static_cast<size_t>(end - edges.begin() - 1);
                const std::array sample{z, rho.owned_value(cell), p0 + pi.owned_value(cell)};
                for (size_t k = 0; k < sample.size(); ++k)
                {
                    local_min[row + k] = std::min(local_min[row + k], sample[k]);
                    local_max[row + k] = std::max(local_max[row + k], sample[k]);
                }
            }
        });
    const auto comm = mesh.owned_cell_map()->getComm();
    for (size_t off = 0; off < minimum.size();)
    {
        const auto n = static_cast<int>(std::min(minimum.size() - off, size_t(std::numeric_limits<int>::max())));
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, n, local_min.data() + off, minimum.data() + off);
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, n, local_max.data() + off, maximum.data() + off);
        off += n;
    }
    for (size_t k = 0; k < minimum.size(); k += 3)
        if (minimum[k] != maximum[k] || minimum[k + 2] != maximum[k + 2])
            return false; // A resolved lateral pressure difference must drive the ordinary predictor.
    int compatible = 0;
    collective_detail::collective_local_validation(mesh, "Common cylindrical hydrostatic pressure datum",
        [&]
        {
            if (comm->getRank() == 0)
                compatible = common_column_pressure_datum(minimum, acceleration, maximum);
        });
    Teuchos::broadcast(*comm, 0, 1, &compatible);
    return compatible != 0;
}

} // namespace

bool column_at_stored_pressure(const Solver::Mesh& mesh, size_t axis, double acceleration, double p0,
    const ScalarField& rho, const ScalarField& pi)
{
    if (!std::holds_alternative<Solver::Mesh::CartesianPtr>(mesh.variant()))
        return cylindrical_layers_at_stored_pressure(mesh, acceleration, p0, rho, pi);
    const auto comm = mesh.owned_cell_map()->getComm();
    const size_t cells = mesh.owned_cell_map()->getGlobalNumElements();
    std::vector<double> local, column;
    collective_detail::collective_local_validation(mesh, "Stationary Cartesian pressure column",
        [&]
        {
            check(cells <= local.max_size() / 3, "Cartesian hydrostatic column storage is unrepresentable.");
            local.assign(3 * cells, 0.);
            if (comm->getRank() == 0)
                column.resize(local.size());
            for (size_t c = 0; c < mesh.num_owned_cells(); ++c)
            {
                const auto id = static_cast<LO>(c);
                // In a single Cartesian column the native geometry ordinal is its axial row on every partition.
                const auto row = static_cast<size_t>(mesh.cell_geometry_global_id(id));
                check(row < cells, "Cartesian hydrostatic column geometry index is out of range.");
                local[3 * row] = mesh.cell_centroid(id).component(axis);
                local[3 * row + 1] = rho.owned_value(id);
                local[3 * row + 2] = p0 + pi.owned_value(id);
            }
        });
    for (size_t offset = 0; offset < local.size();)
    {
        const auto n =
            static_cast<int>(std::min(local.size() - offset, static_cast<size_t>(std::numeric_limits<int>::max())));
        Teuchos::reduce(local.data() + offset, comm->getRank() == 0 ? column.data() + offset : nullptr, n,
            Teuchos::REDUCE_SUM, 0, *comm);
        offset += n;
    }
    int compatible = 0;
    collective_detail::collective_local_validation(mesh, "Common Cartesian hydrostatic pressure datum",
        [&]
        {
            if (comm->getRank() == 0)
                compatible = common_column_pressure_datum(column, acceleration);
        });
    Teuchos::broadcast(*comm, 0, 1, &compatible);
    return compatible != 0;
}

bool stationary_phase_velocities(const Solver::CellState& cell)
{
    if (cell.velocity != Solver::Vector{} ||
        !std::ranges::all_of(cell.drift_velocity, [](const auto& slip) { return slip == Solver::Vector{}; }))
        return false;
    for (const auto& closure : cell.qbmm_kinetic_closure)
        if (closure)
            for (size_t i = 0; i < closure->active_atoms; ++i)
                if (closure->node_velocities[i] != Solver::Vector{})
                    return false;
    return true;
}

double balanced_pressure_residual(double pressure_difference, double mean_density, const Solver::Vector& acceleration,
    const Solver::Vector& direction)
{
    return pressure_difference - mean_density * acceleration.dot(direction);
}

} // namespace low_mach_detail

using low_mach_detail::balanced_pressure_residual;
using low_mach_detail::check;
using low_mach_detail::LO;

void LowMachMixtureSolver::Implementation::balanced_pressure_gradient(
    const Vector& acceleration, bool reconstruct_residual)
{
    collective_detail::collective_local_validation(*mesh, "Balanced native body-force pressure gradient",
        [&]
        {
            for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
            {
                const LO cell = static_cast<LO>(c);
                const double density = rho.owned_value(cell), pressure = mechanical_pressure.owned_value(cell);
                std::array<std::array<real_t, 3>, 3> normal{};
                Vector rhs{};
                // Use the same unweighted interior LS geometry and periodic image vectors as native gradients.
                FVM::detail::visit_gradient_geometry_samples(
                    *mesh, cell,
                    [&](const auto& sample)
                    {
                        const auto& displacement = sample.direction;
                        const double mean_density = .5 * density + .5 * rho.local_value(sample.other_lid);
                        const double residual =
                            balanced_pressure_residual(mechanical_pressure.local_value(sample.other_lid) - pressure,
                                mean_density, acceleration, displacement);
                        check(std::isfinite(residual), "Balanced native pressure edge residual is nonfinite.");
                        rhs = rhs + displacement * residual;
                        for (size_t row = 0; row < 3; ++row)
                            for (size_t column = 0; column < 3; ++column)
                                normal[row][column] += displacement.component(row) * displacement.component(column);
                    },
                    false);
                auto gradient = FVM::detail::solve_3x3(normal, rhs);
                if (!reconstruct_residual)
                    gradient = acceleration * density + gradient;
                for (size_t axis = 0; axis < 3; ++axis)
                    check(std::isfinite(gradient.component(axis)), "Balanced native pressure gradient is nonfinite.");
                pressure_gradient.set_owned_value(cell, gradient);
            }
        });
}
} // namespace SimpleFluid::Reacting
