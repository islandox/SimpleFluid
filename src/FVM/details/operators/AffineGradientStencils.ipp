/** @file AffineGradientStencils.ipp
 * @brief Inline definitions for AffineGradientStencils.hh.
 */

namespace SimpleFluid::FVM::detail
{
template<class MeshType, class BoundaryConditionProvider, class BoundaryValueProvider, class BoundaryObserver>
std::vector<AffineLeastSquaresGradientStencil<MeshType>> materialize_scalar_affine_gradient_stencils(
    const std::vector<BoundaryAwareGradientCellGeometry<MeshType>>& geometry,
    BoundaryConditionProvider boundary_condition, BoundaryValueProvider boundary_value,
    BoundaryObserver observe_neumann)
{
    using local_ordinal_type = typename MeshType::local_ordinal_type;

    std::vector<AffineLeastSquaresGradientStencil<MeshType>> stencils(geometry.size());
    for (size_t owned = 0; owned < geometry.size(); ++owned)
    {
        const auto cell_lid = static_cast<local_ordinal_type>(owned);
        const auto& cell_geometry = geometry[owned];
        auto& stencil = stencils[owned];
        stencil.entries = cell_geometry.interior_entries;

        for (const auto& sample : cell_geometry.boundary_samples)
        {
            const auto condition = boundary_condition(sample.location.batch_id, sample.location.in_batch_id);
            if (condition.type == BoundaryConditionType::Dirichlet)
            {
                // Dirichlet-like terms act on differences relative to the
                // owning cell's value, so constant fields with matching
                // prescribed values contribute exactly zero.
                stencil.boundary_terms.push_back({sample.basis,
                    static_cast<real_t>(boundary_value(sample.location.batch_id, sample.location.in_batch_id))});
            }
            else if (condition.type == BoundaryConditionType::Neumann)
            {
                observe_neumann(cell_lid, sample.location, sample.basis, sample.normal_distance);
                const auto boundary_increment = static_cast<real_t>(condition.value) * sample.normal_distance;
                stencil.constant.x += sample.basis.x * boundary_increment;
                stencil.constant.y += sample.basis.y * boundary_increment;
                stencil.constant.z += sample.basis.z * boundary_increment;
            }
            else
            {
                throw std::invalid_argument("Affine scalar gradients support only Dirichlet and "
                                            "Neumann boundary conditions.");
            }
        }
    }
    return stencils;
}

template<class MeshType, class BoundaryValueProvider>
std::vector<VectorAffineLeastSquaresGradientStencil<MeshType>> materialize_vector_affine_gradient_stencils(
    const std::vector<BoundaryAwareGradientCellGeometry<MeshType>>& geometry, BoundaryValueProvider boundary_value)
{
    using vec_type = typename MeshType::Vec3;

    std::vector<VectorAffineLeastSquaresGradientStencil<MeshType>> stencils(geometry.size());
    for (size_t owned = 0; owned < geometry.size(); ++owned)
    {
        const auto& cell_geometry = geometry[owned];
        auto& stencil = stencils[owned];
        stencil.entries = cell_geometry.interior_entries;
        for (const auto& sample : cell_geometry.boundary_samples)
        {
            const auto value =
                static_cast<vec_type>(boundary_value(sample.location.batch_id, sample.location.in_batch_id));
            std::array<real_t, 3> components{};
            for (size_t component_id = 0; component_id < 3; ++component_id)
            {
                components[component_id] = value.component(component_id);
            }
            // Every vector boundary sample acts like a per-component
            // Dirichlet term on differences relative to the owning cell.
            stencil.boundary_terms.push_back({sample.basis, components});
        }
    }
    return stencils;
}

// Both face passes borrow the same cell geometry and execution lease.
template<class MeshType>
void build_scalar_affine_cell_stencil(const auto& traversal, const auto& cell, const auto& boundary_locations,
    auto& stencils, auto& boundary_condition, auto& boundary_value, auto& observe_neumann)
{
    using local_ordinal_type = typename MeshType::local_ordinal_type;
    using vec_type = typename MeshType::Vec3;
    using access_type = std::remove_cvref_t<decltype(cell.geometry())>;
    const auto cell_lid = cell.id();
    const auto owned = static_cast<size_t>(cell_lid);
    const auto& access = cell.geometry();
    const auto faces = traversal.cell_faces(cell_lid).all();
    std::array<std::array<real_t, 3>, 3> normal{};

    auto add_direction = [&](const vec_type& direction)
    {
        normal[0][0] += direction.x * direction.x;
        normal[0][1] += direction.x * direction.y;
        normal[0][2] += direction.x * direction.z;
        normal[1][1] += direction.y * direction.y;
        normal[1][2] += direction.y * direction.z;
        normal[2][2] += direction.z * direction.z;
    };

    // Robin supplies (n + r*d).grad(T) = r*(T_ambient - T_cell).
    // Scale by r + 1/|d| to retain length units and a regular r=0 limit.
    const auto robin_sample = [&](auto face_lid, const auto& condition)
    {
        const auto d = access.face_centroid(face_lid) - access.cell_centroid(cell_lid);
        const auto length = d.norm();
        const auto r = condition.robin_coefficient;
        if (!std::isfinite(r) || r < 0 || length <= 0)
            throw std::invalid_argument("Invalid Robin gradient coefficient or boundary distance.");
        const auto inverse_scale = 1.0 / (r + 1.0 / length);
        const auto weight = r * inverse_scale;
        return std::pair{d * weight + access.face_normal_outward(face_lid, cell_lid) * inverse_scale, weight};
    };

    faces.apply(access,
        [&](const auto& face)
        {
            if constexpr (std::remove_cvref_t<decltype(face)>::is_interior)
            {
                if (face.owner() == access_type::invalid_local_id() ||
                    face.neighbor() == access_type::invalid_local_id())
                    throw std::invalid_argument("Gradient traversal requires adjacent cells in the local cell map.");
                add_direction(access.cell_center_vector(face.id(), cell_lid));
            }
            else
            {
                if (face.boundary_id() == MeshType::invalid_boundary_id)
                    return;
                const auto location = boundary_locations.at(static_cast<size_t>(face.id()));
                if (!location.active)
                    return;
                const auto condition = boundary_condition(location.batch_id, location.in_batch_id);
                if (condition.type != BoundaryConditionType::Dirichlet &&
                    condition.type != BoundaryConditionType::Neumann && condition.type != BoundaryConditionType::Robin)
                {
                    throw std::invalid_argument("Affine scalar gradients support only Dirichlet and "
                                                "Neumann or Robin boundary conditions.");
                }
                add_direction(condition.type == BoundaryConditionType::Robin
                                  ? robin_sample(face.id(), condition).first
                                  : access.face_centroid(face.id()) - access.cell_centroid(cell_lid));
            }
        });

    normal[1][0] = normal[0][1];
    normal[2][0] = normal[0][2];
    normal[2][1] = normal[1][2];
    std::unordered_map<local_ordinal_type, vec_type> coefficients;
    auto& stencil = stencils[owned];

    faces.apply(access,
        [&](const auto& face)
        {
            vec_type direction{};
            if constexpr (std::remove_cvref_t<decltype(face)>::is_interior)
            {
                direction = access.cell_center_vector(face.id(), cell_lid);
                auto local_normal = normal;
                const auto basis = solve_3x3(local_normal, direction);
                const auto other_lid = face.orientation() > 0 ? face.neighbor() : face.owner();
                add_gradient_coefficient<MeshType>(coefficients, other_lid, basis);
                add_gradient_coefficient<MeshType>(coefficients, cell_lid, {-basis.x, -basis.y, -basis.z});
            }
            else
            {
                if (face.boundary_id() == MeshType::invalid_boundary_id)
                    return;
                const auto location = boundary_locations.at(static_cast<size_t>(face.id()));
                if (!location.active)
                    return;
                direction = access.face_centroid(face.id()) - access.cell_centroid(cell_lid);
                const auto condition = boundary_condition(location.batch_id, location.in_batch_id);
                real_t robin_weight = 0;
                if (condition.type == BoundaryConditionType::Robin)
                {
                    const auto sample = robin_sample(face.id(), condition);
                    direction = sample.first;
                    robin_weight = sample.second;
                }
                auto local_normal = normal;
                const auto basis = solve_3x3(local_normal, direction);
                if (condition.type == BoundaryConditionType::Dirichlet)
                {
                    // Dirichlet-like terms act on differences relative to
                    // the owning cell's value, so constant fields with
                    // matching prescribed values contribute exactly zero.
                    stencil.boundary_terms.push_back(
                        {basis, static_cast<real_t>(boundary_value(location.batch_id, location.in_batch_id))});
                }
                else if (condition.type == BoundaryConditionType::Robin)
                {
                    // Robin mirrors the legacy fold: the entry carried
                    // -weight * basis against p_P while the constant carried
                    // basis * (weight * value), i.e. one shared weight times
                    // basis * (value - p_P).
                    stencil.boundary_terms.push_back(
                        {vec_type{robin_weight * basis.x, robin_weight * basis.y, robin_weight * basis.z},
                            static_cast<real_t>(condition.value)});
                }
                else
                {
                    const auto normal_direction = access.face_centroid(face.id()) - access.cell_centroid(cell_lid);
                    const auto normal_distance = static_cast<typename MeshType::scalar_type>(
                        normal_direction.dot(access.face_normal_outward(face.id(), cell_lid)));
                    observe_neumann(cell_lid, location, basis, normal_distance);
                    const auto boundary_increment = condition.value * static_cast<real_t>(normal_distance);
                    stencil.constant.x += basis.x * boundary_increment;
                    stencil.constant.y += basis.y * boundary_increment;
                    stencil.constant.z += basis.z * boundary_increment;
                }
            }
        });

    stencil.entries.reserve(coefficients.size());
    for (const auto& [entry_lid, coefficient] : coefficients)
    {
        stencil.entries.push_back({entry_lid, coefficient});
    }
}

template<class MeshType, class BoundaryConditionProvider, class BoundaryValueProvider, class BoundaryObserver>
std::vector<AffineLeastSquaresGradientStencil<MeshType>> scalar_affine_gradient_stencils(const MeshType& mesh,
    BoundaryConditionProvider boundary_condition, BoundaryValueProvider boundary_value,
    const MeshTraversePlan<MeshType>& plan, BoundaryObserver observe_neumann)
{
    if (&plan.mesh() != &mesh || plan.entities() != MeshTraverseEntities::AllWithCellFaces)
        throw std::invalid_argument("Gradient traversal requires cell-face incidence for the same mesh.");
    const auto traversal = plan.acquire();
    const auto boundary_locations = boundary_face_locations(mesh);
    std::vector<AffineLeastSquaresGradientStencil<MeshType>> stencils(mesh.num_owned_cells());

    traversal.cells().all().apply(
        [&](const auto& cell)
        {
            build_scalar_affine_cell_stencil<MeshType>(
                traversal, cell, boundary_locations, stencils, boundary_condition, boundary_value, observe_neumann);
        });
    return stencils;
}

template<class MeshType, class BoundaryConditionProvider, class BoundaryValueProvider>
std::vector<AffineLeastSquaresGradientStencil<MeshType>> scalar_affine_gradient_stencils(
    const MeshType& mesh, BoundaryConditionProvider boundary_condition, BoundaryValueProvider boundary_value)
{
    const auto plan = make_mesh_traverse_plan(mesh, MeshTraverseEntities::AllWithCellFaces);
    return scalar_affine_gradient_stencils(mesh, std::move(boundary_condition), std::move(boundary_value), plan);
}

// Both face passes borrow the same cell geometry and execution lease.
template<class MeshType>
void build_vector_affine_cell_stencil(
    const auto& traversal, const auto& cell, const auto& boundary_locations, auto& stencils, auto& boundary_value)
{
    using local_ordinal_type = typename MeshType::local_ordinal_type;
    using vec_type = typename MeshType::Vec3;
    using access_type = std::remove_cvref_t<decltype(cell.geometry())>;
    const auto cell_lid = cell.id();
    const auto owned = static_cast<size_t>(cell_lid);
    const auto& access = cell.geometry();
    const auto faces = traversal.cell_faces(cell_lid).all();
    std::array<std::array<real_t, 3>, 3> normal{};
    auto add_direction = [&](const vec_type& direction)
    {
        normal[0][0] += direction.x * direction.x;
        normal[0][1] += direction.x * direction.y;
        normal[0][2] += direction.x * direction.z;
        normal[1][1] += direction.y * direction.y;
        normal[1][2] += direction.y * direction.z;
        normal[2][2] += direction.z * direction.z;
    };

    faces.apply(access,
        [&](const auto& face)
        {
            if constexpr (std::remove_cvref_t<decltype(face)>::is_interior)
            {
                if (face.owner() == access_type::invalid_local_id() ||
                    face.neighbor() == access_type::invalid_local_id())
                    throw std::invalid_argument("Gradient traversal requires adjacent cells in the local cell map.");
                add_direction(access.cell_center_vector(face.id(), cell_lid));
            }
            else if (face.boundary_id() != MeshType::invalid_boundary_id)
            {
                const auto location = boundary_locations.at(static_cast<size_t>(face.id()));
                if (location.active)
                {
                    add_direction(access.face_centroid(face.id()) - access.cell_centroid(cell_lid));
                }
            }
        });

    normal[1][0] = normal[0][1];
    normal[2][0] = normal[0][2];
    normal[2][1] = normal[1][2];
    std::unordered_map<local_ordinal_type, vec_type> coefficients;
    auto& stencil = stencils[owned];

    faces.apply(access,
        [&](const auto& face)
        {
            vec_type direction{};
            if constexpr (std::remove_cvref_t<decltype(face)>::is_interior)
            {
                direction = access.cell_center_vector(face.id(), cell_lid);
                auto local_normal = normal;
                const auto basis = solve_3x3(local_normal, direction);
                const auto other_lid = face.orientation() > 0 ? face.neighbor() : face.owner();
                add_gradient_coefficient<MeshType>(coefficients, other_lid, basis);
                add_gradient_coefficient<MeshType>(coefficients, cell_lid, {-basis.x, -basis.y, -basis.z});
            }
            else
            {
                if (face.boundary_id() == MeshType::invalid_boundary_id)
                    return;
                const auto location = boundary_locations.at(static_cast<size_t>(face.id()));
                if (!location.active)
                    return;
                direction = access.face_centroid(face.id()) - access.cell_centroid(cell_lid);
                auto local_normal = normal;
                const auto basis = solve_3x3(local_normal, direction);
                const auto value = static_cast<vec_type>(boundary_value(location.batch_id, location.in_batch_id));
                std::array<real_t, 3> components{};
                for (size_t component_id = 0; component_id < 3; ++component_id)
                {
                    components[component_id] = value.component(component_id);
                }
                // Every vector boundary sample acts like a per-component
                // Dirichlet term on differences relative to the owning cell.
                stencil.boundary_terms.push_back({basis, components});
            }
        });

    stencil.entries.reserve(coefficients.size());
    for (const auto& [entry_lid, coefficient] : coefficients)
    {
        stencil.entries.push_back({entry_lid, coefficient});
    }
}

template<class MeshType, class BoundaryValueProvider>
std::vector<VectorAffineLeastSquaresGradientStencil<MeshType>> vector_affine_gradient_stencils(
    const MeshType& mesh, BoundaryValueProvider boundary_value, const MeshTraversePlan<MeshType>& plan)
{
    if (&plan.mesh() != &mesh || plan.entities() != MeshTraverseEntities::AllWithCellFaces)
        throw std::invalid_argument("Gradient traversal requires cell-face incidence for the same mesh.");
    const auto traversal = plan.acquire();
    const auto boundary_locations = boundary_face_locations(mesh);
    std::vector<VectorAffineLeastSquaresGradientStencil<MeshType>> stencils(mesh.num_owned_cells());

    traversal.cells().all().apply([&](const auto& cell)
        { build_vector_affine_cell_stencil<MeshType>(traversal, cell, boundary_locations, stencils, boundary_value); });
    return stencils;
}

template<class MeshType, class BoundaryValueProvider>
std::vector<VectorAffineLeastSquaresGradientStencil<MeshType>> vector_affine_gradient_stencils(
    const MeshType& mesh, BoundaryValueProvider boundary_value)
{
    const auto plan = make_mesh_traverse_plan(mesh, MeshTraverseEntities::AllWithCellFaces);
    return vector_affine_gradient_stencils(mesh, std::move(boundary_value), plan);
}
} // namespace SimpleFluid::FVM::detail
