/** @file NonOrthogonalAssembly.tcc
 * @brief Apply explicit non-orthogonal flux corrections to stored scalar and vector fields.
 */
#include "FVM/FieldViewAccess.hh"
#include "FVM/TransportSystem.hh"
#include "FVM/details/FieldStoredTransportSystem.hh"
#include "FVM/details/TransportAssemblyGeometry.hh"

#include <cstddef>
#include <type_traits>

namespace SimpleFluid::FVM::detail
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class BoundaryCondition, class Stencils,
    class BoundaryLocations>
void add_stored_scalar_explicit_non_orthogonal_correction(const ScalarCellFieldStored<Pack, MeshType>& correction_field,
    typename Pack::scalar_type diffusivity, BoundaryCondition boundary_condition, typename Pack::vector_type& rhs,
    typename Pack::scalar_type correction_weight, const Stencils& stencils, const BoundaryLocations& boundary_locations,
    const TransportAssemblyGeometry<MeshType>& assembly_geometry)
{
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    if (diffusivity <= scalar_type{} || correction_weight == scalar_type{})
    {
        return;
    }

    VectorCellFieldStored<Pack, MeshType> gradients(
        correction_field.mesh_ptr(), "stored_scalar_non_orthogonal_gradient");
    evaluate_stored_scalar_gradients(correction_field, stencils, gradients);
    const auto& mesh = correction_field.mesh();
    const auto execution = acquire_mesh_execution(mesh);

    visit_transport_assembly_rows(mesh, assembly_geometry,
        [&](local_ordinal_type cell_lid, auto, const auto& visit_faces)
        {
            visit_faces(
                [&](const auto& face, const auto& metrics)
                {
                    const auto face_lid = face.face_lid;
                    using face_type = std::remove_cvref_t<decltype(face)>;
                    auto gradient = gradients.local_value(cell_lid);
                    typename MeshType::Vec3 direction{};
                    if constexpr (face_type::interior)
                    {
                        const auto other = face.other;
                        gradient = (gradient + gradients.local_value(other)) / scalar_type{2};
                        direction = metrics.cell_center_vector(face_lid, cell_lid);
                    }
                    else if constexpr (face_type::boundary)
                    {
                        const auto index = packed_face_local_id(mesh, face_lid);
                        if (index >= boundary_locations.size() || !boundary_locations[index].active)
                        {
                            return;
                        }
                        const auto location = boundary_locations[index];
                        if (boundary_condition(location.batch_id, location.in_batch_id).type !=
                            BoundaryConditionType::Dirichlet)
                        {
                            return;
                        }
                        direction = metrics.face_centroid(face_lid) - metrics.cell_centroid(cell_lid);
                    }
                    else
                    {
                        return;
                    }

                    const auto tangential_area =
                        non_orthogonal_area_vector(metrics.face_area_vector_outward(face_lid, cell_lid), direction);
                    rhs.sumIntoLocalValue(cell_lid, correction_weight * diffusivity * gradient.dot(tangential_area));
                });
        });
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class BoundaryCondition, class DiffusivityValue,
    class BoundaryCoefficient, class Stencils, class BoundaryLocations>
void add_stored_variable_scalar_explicit_non_orthogonal_correction(
    const ScalarCellFieldStored<Pack, MeshType>& correction_field, BoundaryCondition boundary_condition,
    DiffusivityValue diffusivity_value, BoundaryCoefficient boundary_diffusivity, typename Pack::vector_type& rhs,
    typename Pack::scalar_type correction_weight, const Stencils& stencils, const BoundaryLocations& boundary_locations,
    FaceCoefficientInterpolation coefficient_interpolation,
    const TransportAssemblyGeometry<MeshType>& assembly_geometry)
{
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    if (correction_weight == scalar_type{})
    {
        return;
    }

    VectorCellFieldStored<Pack, MeshType> gradients(
        correction_field.mesh_ptr(), "stored_variable_scalar_non_orthogonal_gradient");
    evaluate_stored_scalar_gradients(correction_field, stencils, gradients);
    const auto& mesh = correction_field.mesh();
    const auto execution = acquire_mesh_execution(mesh);
    const auto gradient_values = gradients.local_read_view();
    const auto gradient_value = [&](local_ordinal_type cell_lid)
    {
        return typename MeshType::Vec3{
            gradient_values(cell_lid, 0), gradient_values(cell_lid, 1), gradient_values(cell_lid, 2)};
    };

    visit_transport_assembly_rows(mesh, assembly_geometry,
        [&](local_ordinal_type cell_lid, auto, const auto& visit_faces)
        {
            visit_faces(
                [&](const auto& face, const auto& metrics)
                {
                    const auto face_lid = face.face_lid;
                    using face_type = std::remove_cvref_t<decltype(face)>;
                    auto gradient = gradient_value(cell_lid);
                    auto face_diffusivity = diffusivity_value(cell_lid);
                    typename MeshType::Vec3 direction{};
                    if constexpr (face_type::interior)
                    {
                        const auto other = face.other;
                        gradient = (gradient + gradient_value(other)) / scalar_type{2};
                        face_diffusivity = face_coefficient_value(metrics, face_lid, cell_lid, other,
                            diffusivity_value(cell_lid), diffusivity_value(other), coefficient_interpolation);
                        direction = metrics.cell_center_vector(face_lid, cell_lid);
                    }
                    else if constexpr (face_type::boundary)
                    {
                        const auto index = packed_face_local_id(mesh, face_lid);
                        if (index >= boundary_locations.size() || !boundary_locations[index].active)
                        {
                            return;
                        }
                        const auto location = boundary_locations[index];
                        const auto condition = boundary_condition(location.batch_id, location.in_batch_id);
                        if (condition.type != BoundaryConditionType::Dirichlet &&
                            condition.type != BoundaryConditionType::Robin)
                        {
                            return;
                        }
                        face_diffusivity =
                            boundary_diffusivity(location.batch_id, location.in_batch_id, face_diffusivity);
                        if (condition.type == BoundaryConditionType::Robin)
                            face_diffusivity *=
                                robin_boundary_weight(metrics, face_lid, cell_lid, condition.robin_coefficient);
                        direction = metrics.face_centroid(face_lid) - metrics.cell_centroid(cell_lid);
                    }
                    else
                    {
                        return;
                    }

                    const auto tangential_area =
                        non_orthogonal_area_vector(metrics.face_area_vector_outward(face_lid, cell_lid), direction);
                    rhs.sumIntoLocalValue(
                        cell_lid, correction_weight * face_diffusivity * gradient.dot(tangential_area));
                });
        });
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class Stencils, class BoundaryLocations,
    class BoundaryDiffusion>
void add_stored_explicit_non_orthogonal_correction(const VectorCellFieldStored<Pack, MeshType>& correction_field,
    typename Pack::scalar_type diffusivity, typename Pack::multi_vector_type& rhs,
    typename Pack::scalar_type correction_weight, BoundaryDiffusion boundary_diffusion, const Stencils& stencils,
    const BoundaryLocations& boundary_locations, const TransportAssemblyGeometry<MeshType>& assembly_geometry)
{
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    if (diffusivity <= scalar_type{} || correction_weight == scalar_type{})
    {
        return;
    }

    TensorCellFieldStored<Pack, MeshType> gradients(
        correction_field.mesh_ptr(), "stored_vector_non_orthogonal_gradient");
    evaluate_stored_vector_gradients(correction_field, stencils, gradients);
    const auto& mesh = correction_field.mesh();
    const auto execution = acquire_mesh_execution(mesh);

    visit_transport_assembly_rows(mesh, assembly_geometry,
        [&](local_ordinal_type cell_lid, auto, const auto& visit_faces)
        {
            visit_faces(
                [&](const auto& face, const auto& metrics)
                {
                    const auto face_lid = face.face_lid;
                    using face_type = std::remove_cvref_t<decltype(face)>;
                    auto gradient = gradients.local_value(cell_lid);
                    typename MeshType::Vec3 direction{};
                    if constexpr (face_type::interior)
                    {
                        const auto other = face.other;
                        const auto other_gradient = gradients.local_value(other);
                        for (size_t component = 0; component < 3; ++component)
                        {
                            gradient[component] = (gradient[component] + other_gradient[component]) / scalar_type{2};
                        }
                        direction = metrics.cell_center_vector(face_lid, cell_lid);
                    }
                    else if constexpr (face_type::boundary)
                    {
                        const auto index = packed_face_local_id(mesh, face_lid);
                        if (index >= boundary_locations.size() || !boundary_locations[index].active)
                        {
                            return;
                        }
                        const auto location = boundary_locations[index];
                        if (!boundary_diffusion(location.batch_id, location.in_batch_id))
                        {
                            return;
                        }
                        direction = metrics.face_centroid(face_lid) - metrics.cell_centroid(cell_lid);
                    }
                    else
                    {
                        return;
                    }

                    const auto tangential_area =
                        non_orthogonal_area_vector(metrics.face_area_vector_outward(face_lid, cell_lid), direction);
                    for (size_t component = 0; component < 3; ++component)
                    {
                        rhs.sumIntoLocalValue(cell_lid, component,
                            correction_weight * diffusivity * gradient[component].dot(tangential_area));
                    }
                });
        });
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class Stencils, class BoundaryLocations,
    class BoundaryDiffusion,
    class BoundaryCoefficient>
void add_stored_variable_explicit_non_orthogonal_correction(
    const VectorCellFieldStored<Pack, MeshType>& correction_field,
    const ScalarCellFieldStored<Pack, MeshType>& dynamic_viscosity, typename Pack::multi_vector_type& rhs,
    typename Pack::scalar_type correction_weight, BoundaryDiffusion boundary_diffusion,
    BoundaryCoefficient boundary_viscosity, const Stencils& stencils, const BoundaryLocations& boundary_locations,
    FaceCoefficientInterpolation coefficient_interpolation,
    const TransportAssemblyGeometry<MeshType>& assembly_geometry)
{
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    if (correction_weight == scalar_type{})
    {
        return;
    }

    TensorCellFieldStored<Pack, MeshType> gradients(
        correction_field.mesh_ptr(), "stored_variable_vector_non_orthogonal_gradient");
    evaluate_stored_vector_gradients(correction_field, stencils, gradients);
    const auto& mesh = correction_field.mesh();
    const auto execution = acquire_mesh_execution(mesh);

    const auto gradient_values = gradients.local_read_view();
    const auto viscosity_values = dynamic_viscosity.local_read_view();
    visit_transport_assembly_rows(mesh, assembly_geometry,
        [&](local_ordinal_type cell_lid, auto, const auto& visit_faces)
        {
            visit_faces(
                [&](const auto& face, const auto& metrics)
                {
                    const auto face_lid = face.face_lid;
                    using face_type = std::remove_cvref_t<decltype(face)>;
                    auto gradient = tensor_view_value<Pack>(gradient_values, cell_lid);
                    auto face_viscosity = viscosity_values(cell_lid, 0);
                    typename MeshType::Vec3 direction{};
                    if constexpr (face_type::interior)
                    {
                        const auto other = face.other;
                        const auto other_gradient = tensor_view_value<Pack>(gradient_values, other);
                        for (size_t component = 0; component < 3; ++component)
                        {
                            gradient[component] = (gradient[component] + other_gradient[component]) / scalar_type{2};
                        }
                        face_viscosity = face_coefficient_value(metrics, face_lid, cell_lid, other,
                            viscosity_values(cell_lid, 0), viscosity_values(other, 0), coefficient_interpolation);
                        direction = metrics.cell_center_vector(face_lid, cell_lid);
                    }
                    else if constexpr (face_type::boundary)
                    {
                        const auto index = packed_face_local_id(mesh, face_lid);
                        if (index >= boundary_locations.size() || !boundary_locations[index].active)
                        {
                            return;
                        }
                        const auto location = boundary_locations[index];
                        if (!boundary_diffusion(location.batch_id, location.in_batch_id))
                        {
                            return;
                        }
                        face_viscosity = boundary_viscosity(location.batch_id, location.in_batch_id, face_viscosity);
                        direction = metrics.face_centroid(face_lid) - metrics.cell_centroid(cell_lid);
                    }
                    else
                    {
                        return;
                    }

                    const auto tangential_area =
                        non_orthogonal_area_vector(metrics.face_area_vector_outward(face_lid, cell_lid), direction);
                    for (size_t component = 0; component < 3; ++component)
                    {
                        rhs.sumIntoLocalValue(cell_lid, component,
                            correction_weight * face_viscosity * gradient[component].dot(tangential_area));
                    }
                });
        });
}

} // namespace SimpleFluid::FVM::detail
