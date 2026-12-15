/** @file LowMachPressureFace.hh
 * @brief Owner-oriented pressure response shared by the predictor and projection.
 */
#pragma once
#include "FVM/details/operators/MeshFaceGeometry.hh"
#include "equations/LowMachPressureEquation.hh"
#include <cmath>
#include <stdexcept>
#include <variant>

namespace SimpleFluid::Reacting::low_mach_pressure_detail
{
using Mesh = LowMachPressureEquation::Mesh;
using LO = LowMachPressureEquation::Pack::local_ordinal_type;

struct PressureResponse
{
    double normal = 0;    ///< m3/(s Pa) multiplying the neighbor minus owner pressure.
    Mesh::Vec3 tangent{}; ///< m4/(s Pa) dotted with the interpolated pressure gradient.
};

[[nodiscard]] inline PressureResponse pressure_response(const Mesh& mesh, LO face, LO owner, double dt_over_density)
{
    if (std::holds_alternative<Mesh::MultiRegionPtr>(mesh.variant()))
    {
        const auto area = mesh.face_area_vector(face);
        const auto direction = mesh.cell_center_vector(face, owner);
        const double projection = area.dot(direction);
        const double square = direction.dot(direction);
        if (!std::isfinite(square) || square <= 0. || !std::isfinite(projection) || projection <= 0.)
            throw std::invalid_argument("Composite pressure requires positive oriented face separation.");
        if (area.cross(direction) != Mesh::Vec3{})
            return {dt_over_density * (projection / square),
                FVM::detail::non_orthogonal_area_vector(area, direction) * dt_over_density};
    }
    const double distance = mesh.face_cell_center_distance(face), area = mesh.face_area(face);
    if (!std::isfinite(distance) || distance <= 0 || !std::isfinite(area) || area <= 0)
        throw std::invalid_argument("Projection face geometry is invalid.");
    return {dt_over_density * area / distance, {}};
}
} // namespace SimpleFluid::Reacting::low_mach_pressure_detail
