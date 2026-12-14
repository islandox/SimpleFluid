/** @file MeshFaceGeometry.ipp
 * @brief Inline definitions for MeshFaceGeometry.hh.
 */

namespace SimpleFluid::FVM::detail
{
inline MeshUtils::Vec3 orthogonal_area_vector(
    const MeshUtils::Vec3& area_vector, const MeshUtils::Vec3& cell_center_vector)
{
    const auto d2 = cell_center_vector.dot(cell_center_vector);
    if (d2 <= 0.0)
    {
        throw std::runtime_error("Cannot decompose face area vector across coincident points.");
    }

    return cell_center_vector * (area_vector.dot(cell_center_vector) / d2);
}

template<class MeshType, class FaceID, class CellID>
auto cell_to_face_displacement(const MeshType& mesh, FaceID face_id, CellID cell_id)
{
    const auto raw = [&]
    {
        if constexpr (requires { mesh.face_center_vector(face_id, cell_id); })
            return mesh.face_center_vector(face_id, cell_id);
        else
            return mesh.face_centroid(face_id) - mesh.cell_centroid(cell_id);
    }();
    const auto outward = mesh.face_normal_outward(face_id, cell_id);
    if (raw.dot(outward) >= real_t{})
    {
        return raw;
    }
    return outward * mesh.cell_to_face_distance(face_id, cell_id);
}

template<class MeshType> std::vector<BoundaryFaceLocation<MeshType>> boundary_face_locations(const MeshType& mesh)
{
    const auto execution = acquire_mesh_execution(mesh);
    std::vector<BoundaryFaceLocation<MeshType>> locations(mesh.num_faces());

    if constexpr (std::ranges::range<decltype(mesh.boundary_face_batch(0))>)
    {
        // New view-based API: boundary_face_batch() is directly iterable
        for (int batch_id : mesh.boundary_batch_ids())
        {
            size_t in_batch_id = 0;
            for (auto face_id : mesh.boundary_face_batch(batch_id))
            {
                locations[packed_face_local_id(mesh, face_id)] = {true, batch_id, in_batch_id};
                ++in_batch_id;
            }
        }
    }
    else
    {
        // Legacy materialized-map API
        for (const auto& [batch_id, boundary_batch] : mesh.boundary_batches())
        {
            for (size_t in_batch_id = 0; in_batch_id < boundary_batch.face_lids.size(); ++in_batch_id)
            {
                const auto face_lid = boundary_batch.face_lids[in_batch_id];
                locations[packed_face_local_id(mesh, face_lid)] = {true, batch_id, in_batch_id};
            }
        }
    }

    return locations;
}

template<class MeshType> std::vector<bool> physical_boundary_face_mask(const MeshType& mesh)
{
    std::vector<bool> physical(mesh.num_faces(), false);

    if constexpr (std::ranges::range<decltype(mesh.boundary_face_batch(0))>)
    {
        for (int batch_id : mesh.boundary_batch_ids())
        {
            for (const auto face_id : mesh.boundary_face_batch(batch_id))
            {
                if (mesh.is_boundary_face(face_id))
                {
                    physical[packed_face_local_id(mesh, face_id)] = true;
                }
            }
        }
    }
    else
    {
        for (const auto& [batch_id, boundary_batch] : mesh.boundary_batches())
        {
            static_cast<void>(batch_id);
            for (const auto face_id : boundary_batch.face_lids)
            {
                if (mesh.is_boundary_face(face_id))
                {
                    physical[packed_face_local_id(mesh, face_id)] = true;
                }
            }
        }
    }

    return physical;
}
} // namespace SimpleFluid::FVM::detail
