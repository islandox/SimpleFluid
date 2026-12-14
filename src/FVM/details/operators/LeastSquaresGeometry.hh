/** @file LeastSquaresGeometry.hh
 * @brief Gradient incidence traversal and mesh-only least-squares bases.
 */
#pragma once

#include "FVM/details/operators/MeshFaceGeometry.hh"
#include "FVM/details/operators/SmallLinearSystems.hh"
#include "geometry/GeometryExecutionGuard.hh"
#include "geometry/MeshTraverse.hh"
#include <array>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace SimpleFluid::FVM::detail
{
/**
 * @brief Entry in a least-squares gradient reconstruction stencil.
 *
 * @tparam MeshType The mesh type.
 */
template<class MeshType> struct LeastSquaresGradientStencilEntry
{
    typename MeshType::local_ordinal_type cell_lid{};
    typename MeshType::Vec3 coefficient{};
};

/**
 * @brief Stencil type for least-squares gradient reconstruction.
 *
 * @tparam MeshType The mesh type.
 */
template<class MeshType> using LeastSquaresGradientStencil = std::vector<LeastSquaresGradientStencilEntry<MeshType>>;

/**
 * @brief Accumulate a weighted direction contribution into a
 *        gradient-coefficient map.
 *
 * @tparam MeshType The mesh type.
 * @param[in,out] coefficients Map from cell LID to coefficient vector.
 * @param cell_lid Target cell LID.
 * @param coefficient Contribution to add.
 */
template<class MeshType>
void add_gradient_coefficient(
    std::unordered_map<typename MeshType::local_ordinal_type, typename MeshType::Vec3>& coefficients,
    typename MeshType::local_ordinal_type cell_lid, const typename MeshType::Vec3& coefficient)
{
    auto& value = coefficients[cell_lid];
    value = {value.x + coefficient.x, value.y + coefficient.y, value.z + coefficient.z};
}

/** @brief Visit native or field-local cell incidences without repeated range scans. */
template<class MeshType, class CellID, class Visitor>
void visit_cell_faces(const MeshType& mesh, CellID cell, Visitor&& visitor)
{
    if constexpr (requires { mesh.visit_cell_faces(cell, visitor); })
        mesh.visit_cell_faces(cell, visitor);
    else
        for (const auto face : mesh.faces(cell))
            visitor(face);
}

/** @brief One operation-local gradient sample, retaining field-local adjacency. */
template<class MeshType> struct GradientGeometrySample
{
    typename MeshType::local_ordinal_type face_lid{};
    typename MeshType::local_ordinal_type other_lid{};
    typename MeshType::Vec3 direction{};
    real_t normal_distance{};
    bool interior = false;
    bool boundary = false;
};

/** Typed samples keep category selection outside a retained incidence loop. */
template<class MeshType, bool Interior> struct TraverseGradientGeometrySample : GradientGeometrySample<MeshType>
{
    static constexpr bool is_interior = Interior;
};

/** @brief Static least-squares geometry for one boundary sample. */
template<class MeshType> struct BoundaryGradientSampleGeometry
{
    typename MeshType::local_ordinal_type face_lid{};
    BoundaryFaceLocation<MeshType> location{};
    typename MeshType::Vec3 basis{};
    real_t normal_distance{};
};

/** @brief Mesh-only part of one boundary-aware gradient reconstruction. */
template<class MeshType> struct BoundaryAwareGradientCellGeometry
{
    LeastSquaresGradientStencil<MeshType> interior_entries;
    std::vector<BoundaryGradientSampleGeometry<MeshType>> boundary_samples;
};

/**
 * @brief Resolve each gradient incidence once, using one native dispatch per cell.
 *
 * These samples expire with the operation. Geometry providers retain their
 * periodic-image displacements instead of subtracting wrapped centroids.
 * All neighbor ordinals still come from the handle's
 * owned/overlap map, including reordered and noncontiguous identifiers.
 */
template<class MeshType, class Visitor>
void visit_gradient_geometry_samples(
    const MeshType& mesh, typename MeshType::local_ordinal_type cell, Visitor&& visitor, bool include_boundary = true);

/**
 * @brief Build current gradient metrics through already classified incidence.
 * The access object borrows the enclosing cell batch's provider/geometry lease.
 * Raw boundary displacement and provider periodic interior displacement retain
 * the point-query reference's arithmetic and orientation.
 */
template<class MeshType, bool IncludeBoundary, class Faces, class Access, class Visitor>
[[gnu::always_inline]] inline void visit_traverse_gradient_samples(
    const Faces& faces, const Access& access, Visitor&& visitor);

/**
 * @brief Compute least-squares gradient reconstruction stencils for all
 *        owned cells.
 *
 * @tparam MeshType The mesh type.
 * @param mesh The computational mesh.
 * @return Per-cell list of stencil entries (neighbor LID + coefficient).
 */
template<class MeshType>
std::vector<LeastSquaresGradientStencil<MeshType>> least_squares_gradient_stencils(
    const MeshType& mesh, const MeshTraversePlan<MeshType>& plan);

template<class MeshType>
std::vector<LeastSquaresGradientStencil<MeshType>> least_squares_gradient_stencils(const MeshType& mesh);

/**
 * @brief Build reusable boundary-aware least-squares basis geometry.
 *
 * Boundary values and condition types are deliberately excluded. Both
 * Dirichlet and Neumann samples use the same normal matrix and basis; their
 * different affine contributions are materialized at assembly time.
 */
template<class MeshType>
std::vector<BoundaryAwareGradientCellGeometry<MeshType>> boundary_aware_gradient_geometry(const MeshType& mesh,
    const std::vector<BoundaryFaceLocation<MeshType>>& boundary_locations, const MeshTraversePlan<MeshType>& plan);

template<class MeshType>
std::vector<BoundaryAwareGradientCellGeometry<MeshType>> boundary_aware_gradient_geometry(
    const MeshType& mesh, const std::vector<BoundaryFaceLocation<MeshType>>& boundary_locations);
} // namespace SimpleFluid::FVM::detail

#include "FVM/details/operators/LeastSquaresGeometry.ipp"
