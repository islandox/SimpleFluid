/** @file LeastSquaresGeometry.ipp
 * @brief Inline definitions for LeastSquaresGeometry.hh.
 */

namespace SimpleFluid::FVM::detail
{
template<class MeshType, class Visitor>
void visit_gradient_geometry_samples(
    const MeshType& mesh, typename MeshType::local_ordinal_type cell, Visitor&& visitor, bool include_boundary)
{
    using sample_type = GradientGeometrySample<MeshType>;
    if constexpr (requires { mesh.visit_cell_faces(cell, [](auto) {}); })
    {
        mesh.visit_cell_faces(cell,
            [&](auto face, auto native_face, auto native_cell, const auto& native, const auto& to_local_cell)
            {
                sample_type sample;
                sample.face_lid = face;
                const auto native_neighbor = native.neighbor_cell(native_face);
                const auto neighbor = to_local_cell(native_neighbor);
                sample.interior = neighbor != MeshType::invalid_local_id();
                sample.boundary = include_boundary && !sample.interior &&
                                  native.boundary_id(native_face) != MeshType::invalid_boundary_id;
                if (!sample.interior && !sample.boundary)
                    return;
                const auto owner = native.owner_cell(native_face);
                const bool owned_orientation = owner == native_cell;
                if (sample.interior)
                {
                    sample.other_lid = owned_orientation ? neighbor : to_local_cell(owner);
                    if (sample.other_lid == MeshType::invalid_local_id())
                        throw std::invalid_argument("Exterior face does not have an opposite cell.");
                    if constexpr (requires { native.cell_center_vector(native_face, native_cell); })
                        sample.direction = native.cell_center_vector(native_face, native_cell);
                    else
                        sample.direction = native.cell_centroid(owned_orientation ? native_neighbor : owner) -
                                           native.cell_centroid(native_cell);
                }
                else
                {
                    sample.direction = native.face_centroid(native_face) - native.cell_centroid(native_cell);
                    const auto normal = native.face_normal(native_face);
                    sample.normal_distance = static_cast<typename MeshType::scalar_type>(
                        sample.direction.dot(owned_orientation ? normal : normal * -1.0));
                }
                visitor(sample);
            });
    }
    else
    {
        const auto cell_id = query_cell_id(mesh, cell);
        for (const auto face : mesh.faces(cell_id))
        {
            sample_type sample;
            sample.face_lid = static_cast<typename MeshType::local_ordinal_type>(packed_face_local_id(mesh, face));
            sample.interior = mesh.is_interior_face(face);
            sample.boundary = include_boundary && !sample.interior && mesh.is_boundary_face(face);
            if (sample.interior)
            {
                sample.other_lid = packed_cell_local_id(mesh, mesh.opposite_or_periodic_neighbor_cell(face, cell_id));
                sample.direction = mesh.cell_center_vector(face, cell_id);
            }
            else if (sample.boundary)
            {
                sample.direction = mesh.face_centroid(face) - mesh.cell_centroid(cell_id);
                sample.normal_distance = boundary_normal_distance(mesh, sample.face_lid, cell);
            }
            else
                continue;
            visitor(sample);
        }
    }
}

template<class MeshType, bool IncludeBoundary, class Faces, class Access, class Visitor>
[[gnu::always_inline]] inline void visit_traverse_gradient_samples(
    const Faces& faces, const Access& access, Visitor&& visitor)
{
    // Keep topology sampling fused with the numerical callback. Outlining this
    // small adapter prevents the compiler from folding native geometry queries
    // across the structured batch and spills the accumulation state per face.
    const auto sample_face = [&] [[gnu::always_inline]] (const auto& face)
    {
        constexpr bool interior = std::remove_cvref_t<decltype(face)>::is_interior;
        TraverseGradientGeometrySample<MeshType, interior> sample;
        sample.face_lid = face.id();
        sample.interior = interior;
        const auto cell = face.cell_id();
        if constexpr (interior)
        {
            const auto owner = face.owner(), neighbor = face.neighbor();
            if (owner == Access::invalid_local_id() || neighbor == Access::invalid_local_id())
                throw std::invalid_argument("Gradient traversal requires adjacent cells in the local cell map.");
            sample.other_lid = face.orientation() > 0 ? neighbor : owner;
            if constexpr (requires { face.cell_center_vector(); })
                sample.direction = face.cell_center_vector();
            else
                sample.direction = access.cell_center_vector(face.id(), cell);
        }
        else
        {
            if (face.boundary_id() == MeshType::invalid_boundary_id)
                return;
            sample.boundary = true;
            sample.direction = access.face_centroid(face.id()) - access.cell_centroid(cell);
            sample.normal_distance = static_cast<typename MeshType::scalar_type>(
                sample.direction.dot(access.face_normal_outward(face.id(), cell)));
        }
        visitor(sample);
    };
    if constexpr (IncludeBoundary)
        faces.all().apply(access, sample_face);
    else
        faces.interior().apply(access, sample_face);
}

template<class MeshType>
std::vector<LeastSquaresGradientStencil<MeshType>> least_squares_gradient_stencils(
    const MeshType& mesh, const MeshTraversePlan<MeshType>& plan)
{
    if (&plan.mesh() != &mesh || plan.entities() != MeshTraverseEntities::AllWithCellFaces)
        throw std::invalid_argument("Gradient traversal requires cell-face incidence for the same mesh.");
    const auto traversal = plan.acquire();
    using local_ordinal_type = typename MeshType::local_ordinal_type;

    std::vector<LeastSquaresGradientStencil<MeshType>> stencils(mesh.num_owned_cells());
    std::vector<GradientGeometrySample<MeshType>> samples;
    samples.reserve(6);

    traversal.cells().all().apply(
        [&](const auto& cell)
        {
            const auto cell_lid = cell.id();
            const auto owned = static_cast<size_t>(cell_lid);
            std::array<std::array<real_t, 3>, 3> normal{};
            samples.clear();
            visit_traverse_gradient_samples<MeshType, false>(traversal.cell_faces(cell_lid), cell.geometry(),
                [&](const auto& sample)
                {
                    const auto& d = sample.direction;
                    samples.push_back(sample);

                    normal[0][0] += d.x * d.x;
                    normal[0][1] += d.x * d.y;
                    normal[0][2] += d.x * d.z;
                    normal[1][1] += d.y * d.y;
                    normal[1][2] += d.y * d.z;
                    normal[2][2] += d.z * d.z;
                });

            normal[1][0] = normal[0][1];
            normal[2][0] = normal[0][2];
            normal[2][1] = normal[1][2];

            std::unordered_map<local_ordinal_type, typename MeshType::Vec3> coefficients;
            coefficients.reserve(samples.size() + 1);

            for (const auto& sample : samples)
            {
                auto rhs = sample.direction;
                auto local_normal = normal;
                const auto basis = solve_3x3(local_normal, rhs);

                add_gradient_coefficient<MeshType>(coefficients, sample.other_lid, basis);
                add_gradient_coefficient<MeshType>(coefficients, cell_lid, {-basis.x, -basis.y, -basis.z});
            }

            stencils[owned].reserve(coefficients.size());
            for (const auto& [entry_lid, coefficient] : coefficients)
            {
                stencils[owned].push_back({entry_lid, coefficient});
            }
        });

    return stencils;
}

template<class MeshType>
std::vector<LeastSquaresGradientStencil<MeshType>> least_squares_gradient_stencils(const MeshType& mesh)
{
    const auto plan = make_mesh_traverse_plan(mesh, MeshTraverseEntities::AllWithCellFaces);
    return least_squares_gradient_stencils(mesh, plan);
}

template<class MeshType>
std::vector<BoundaryAwareGradientCellGeometry<MeshType>> boundary_aware_gradient_geometry(const MeshType& mesh,
    const std::vector<BoundaryFaceLocation<MeshType>>& boundary_locations, const MeshTraversePlan<MeshType>& plan)
{
    if (&plan.mesh() != &mesh || plan.entities() != MeshTraverseEntities::AllWithCellFaces)
        throw std::invalid_argument("Gradient traversal requires cell-face incidence for the same mesh.");
    const auto traversal = plan.acquire();
    using local_ordinal_type = typename MeshType::local_ordinal_type;
    using vec_type = typename MeshType::Vec3;

    std::vector<BoundaryAwareGradientCellGeometry<MeshType>> geometry(mesh.num_owned_cells());
    std::vector<GradientGeometrySample<MeshType>> interior_samples, boundary_samples;
    interior_samples.reserve(6);
    boundary_samples.reserve(6);
    traversal.cells().all().apply(
        [&](const auto& cell)
        {
            const auto cell_lid = cell.id();
            std::array<std::array<real_t, 3>, 3> normal{};
            interior_samples.clear();
            boundary_samples.clear();
            visit_traverse_gradient_samples<MeshType, true>(traversal.cell_faces(cell_lid), cell.geometry(),
                [&](const auto& sample)
                {
                    if constexpr (std::remove_cvref_t<decltype(sample)>::is_interior)
                        interior_samples.push_back(sample);
                    else
                    {
                        if (!boundary_locations.at(sample.face_lid).active)
                            return;
                        boundary_samples.push_back(sample);
                    }
                    const auto& direction = sample.direction;
                    normal[0][0] += direction.x * direction.x;
                    normal[0][1] += direction.x * direction.y;
                    normal[0][2] += direction.x * direction.z;
                    normal[1][1] += direction.y * direction.y;
                    normal[1][2] += direction.y * direction.z;
                    normal[2][2] += direction.z * direction.z;
                });

            normal[1][0] = normal[0][1];
            normal[2][0] = normal[0][2];
            normal[2][1] = normal[1][2];
            std::unordered_map<local_ordinal_type, vec_type> coefficients;
            auto& cell_geometry = geometry[static_cast<size_t>(cell_lid)];
            for (const auto& sample : interior_samples)
            {
                auto direction = sample.direction;
                auto local_normal = normal;
                const auto basis = solve_3x3(local_normal, direction);
                add_gradient_coefficient<MeshType>(coefficients, sample.other_lid, basis);
                add_gradient_coefficient<MeshType>(coefficients, cell_lid, {-basis.x, -basis.y, -basis.z});
            }
            for (const auto& sample : boundary_samples)
            {
                auto direction = sample.direction;
                auto local_normal = normal;
                cell_geometry.boundary_samples.push_back({sample.face_lid, boundary_locations.at(sample.face_lid),
                    solve_3x3(local_normal, direction), sample.normal_distance});
            }
            cell_geometry.interior_entries.reserve(coefficients.size());
            for (const auto& [entry_lid, coefficient] : coefficients)
                cell_geometry.interior_entries.push_back({entry_lid, coefficient});
        });
    return geometry;
}

template<class MeshType>
std::vector<BoundaryAwareGradientCellGeometry<MeshType>> boundary_aware_gradient_geometry(
    const MeshType& mesh, const std::vector<BoundaryFaceLocation<MeshType>>& boundary_locations)
{
    const auto plan = make_mesh_traverse_plan(mesh, MeshTraverseEntities::AllWithCellFaces);
    return boundary_aware_gradient_geometry(mesh, boundary_locations, plan);
}
} // namespace SimpleFluid::FVM::detail
