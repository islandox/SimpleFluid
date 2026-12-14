/** @file MeshFaceGeometry.hh
 * @brief Native face identities, boundary locations, and local face geometry.
 */
#pragma once

#include "geometry/GeometryExecutionGuard.hh"
#include "geometry/MeshUtils.hh"
#include <cstddef>
#include <ranges>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace SimpleFluid::FVM::detail
{
/**
 * @brief Decompose the face area vector into the component orthogonal to
 *        the cell-center connecting vector.
 *
 * @param area_vector The face area vector.
 * @param cell_center_vector Vector between adjacent cell centers.
 * @return The orthogonal (implicit) component of the area vector.
 * @throws std::runtime_error if the cell centers are coincident.
 */
inline MeshUtils::Vec3 orthogonal_area_vector(
    const MeshUtils::Vec3& area_vector, const MeshUtils::Vec3& cell_center_vector);

/**
 * @brief Compute the non-orthogonal (tangential) component of the face
 *        area vector.
 *
 * @param area_vector The face area vector.
 * @param cell_center_vector Vector between adjacent cell centers.
 * @return The tangential (explicit) component of the area vector.
 */
inline MeshUtils::Vec3 non_orthogonal_area_vector(
    const MeshUtils::Vec3& area_vector, const MeshUtils::Vec3& cell_center_vector)
{
    return area_vector - orthogonal_area_vector(area_vector, cell_center_vector);
}

/**
 * @brief Form a cell-to-face displacement without crossing the long side of
 *        a periodic seam.
 *
 * Most faces can use the stored centroids directly. For the cell reached
 * through a periodic pairing, however, the retained boundary-face centroid
 * can lie behind the cell relative to its outward normal. In that case the
 * mesh's wrapped cell-to-face distance and oriented normal define the local
 * displacement used for reconstruction.
 */
template<class MeshType, class FaceID, class CellID>
auto cell_to_face_displacement(const MeshType& mesh, FaceID face_id, CellID cell_id);

/**
 * @brief Convert a packed cell LID to the mesh's native cell identifier.
 * @tparam MeshType Mesh interface type.
 * @param mesh Mesh that owns the identifier mapping.
 * @param cell_lid Packed local cell identifier.
 * @return Native cell identifier when available, otherwise @p cell_lid.
 */
template<class MeshType> auto query_cell_id(const MeshType& mesh, typename MeshType::local_ordinal_type cell_lid)
{
    if constexpr (requires { mesh.cell_id(cell_lid); })
    {
        return mesh.cell_id(cell_lid);
    }
    else
    {
        return cell_lid;
    }
}

/**
 * @brief Convert a packed face LID to the mesh's native face identifier.
 * @tparam MeshType Mesh interface type.
 * @param mesh Mesh that owns the identifier mapping.
 * @param face_lid Packed local face identifier.
 * @return Native face identifier when available, otherwise @p face_lid.
 */
template<class MeshType> auto query_face_id(const MeshType& mesh, typename MeshType::local_ordinal_type face_lid)
{
    if constexpr (requires { mesh.face_id(face_lid); })
    {
        return mesh.face_id(face_lid);
    }
    else
    {
        return face_lid;
    }
}

/**
 * @brief Convert a native cell identifier to its packed local identifier.
 * @tparam MeshType Mesh interface type.
 * @tparam CellID Native cell identifier type.
 * @param mesh Mesh that owns the identifier mapping.
 * @param cell_id Native or already-packed cell identifier.
 * @return Packed local cell identifier.
 * @note PartitionedMesh topology methods already return packed ordinals;
 *       callers must not pass its underlying geometry IDs here.
 */
template<class MeshType, class CellID>
auto packed_cell_local_id(const MeshType& mesh, CellID cell_id) -> typename MeshType::local_ordinal_type
{
    if constexpr (requires { typename std::remove_cvref_t<MeshType>::partitioned_mesh_base_tag; })
    {
        return static_cast<typename MeshType::local_ordinal_type>(cell_id);
    }
    else if constexpr (requires { mesh.cell_local_id(cell_id); })
    {
        return mesh.cell_local_id(cell_id);
    }
    else
    {
        return static_cast<typename MeshType::local_ordinal_type>(cell_id);
    }
}

/**
 * @brief Convert a native face identifier to its packed local identifier.
 * @tparam MeshType Mesh interface type.
 * @tparam FaceID Native face identifier type.
 * @param mesh Mesh that owns the identifier mapping.
 * @param face_id Native or already-packed face identifier.
 * @return Packed local face identifier.
 * @note PartitionedMesh topology methods already return packed ordinals;
 *       callers must not pass its underlying geometry IDs here.
 */
template<class MeshType, class FaceID> size_t packed_face_local_id(const MeshType& mesh, FaceID face_id)
{
    if constexpr (requires { typename std::remove_cvref_t<MeshType>::partitioned_mesh_base_tag; })
    {
        return static_cast<size_t>(face_id);
    }
    else if constexpr (requires { mesh.face_local_id(face_id); })
    {
        return mesh.face_local_id(face_id);
    }
    else
    {
        return static_cast<size_t>(face_id);
    }
}

/**
 * @brief Signed distance from a cell centroid to a boundary-face plane.
 *
 * The projection uses the unit normal pointing outward from the query cell.
 * Unlike the Euclidean cell-to-face-centroid distance, this is the distance
 * appropriate for converting a prescribed outward normal derivative into a
 * cell-to-boundary value increment on a skew face.
 */
template<class MeshType>
inline auto boundary_normal_distance(const MeshType& mesh, typename MeshType::local_ordinal_type face_lid,
    typename MeshType::local_ordinal_type cell_lid) -> typename MeshType::scalar_type
{
    const auto face_id = query_face_id(mesh, face_lid);
    const auto cell_id = query_cell_id(mesh, cell_lid);
    const auto direction = mesh.face_centroid(face_id) - mesh.cell_centroid(cell_id);
    return direction.dot(mesh.face_normal_outward(face_id, cell_id));
}

/**
 * @brief Location descriptor for a boundary face.
 *
 * @tparam MeshType The mesh type.
 */
template<class MeshType> struct BoundaryFaceLocation
{
    bool active = false;
    int batch_id = MeshType::invalid_boundary_id;
    size_t in_batch_id = 0;
};

/** @brief Boundary policy that enables diffusion on every queried face. */
struct AlwaysDiffuseBoundary
{
    template<class... Args> constexpr bool operator()(Args&&...) const noexcept { return true; }
};

/**
 * @brief Compute a per-face lookup of boundary-face locations.
 *
 * Supports both the legacy Mesh API (boundary_batches() map) and the
 * new view-based MeshBase API (boundary_batch_ids() + boundary_face_batch()).
 *
 * @tparam MeshType The mesh type.
 * @param mesh The computational mesh.
 * @return Per-face boundary location (index by face LID).
 */
template<class MeshType> std::vector<BoundaryFaceLocation<MeshType>> boundary_face_locations(const MeshType& mesh);

/**
 * @brief Mark packed face ordinals that remain physical boundary faces.
 *
 * Periodic pairing can leave entries in the mesh's named boundary batches
 * after the corresponding faces become interior.  Walk the native boundary
 * identifiers so structured meshes are handled without converting packed
 * ordinals back to their native face-ID type.
 */
template<class MeshType> std::vector<bool> physical_boundary_face_mask(const MeshType& mesh);
} // namespace SimpleFluid::FVM::detail

#include "FVM/details/operators/MeshFaceGeometry.ipp"
