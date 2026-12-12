/** @file MomentumStress.tcc
 * @brief Accumulate deviatoric transpose-gradient stress into stored momentum sources.
 */
#include "FVM/FieldViewAccess.hh"
#include "FVM/TransportSystem.hh"
#include "FVM/details/FieldStoredTransportSystem.hh"
#include "FVM/details/TransportAssemblyGeometry.hh"

#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace SimpleFluid::FVM::detail
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class Stencils, class BoundaryLocations,
    class BoundaryDiffusion,
    class BoundaryCoefficient>
void add_stored_deviatoric_transpose_gradient_stress(const VectorCellFieldStored<Pack, MeshType>& old_velocity,
    const ScalarCellFieldStored<Pack, MeshType>& dynamic_viscosity, typename Pack::scalar_type reference_density,
    typename Pack::multi_vector_type& rhs, BoundaryDiffusion boundary_stress, BoundaryCoefficient boundary_viscosity,
    const Stencils& stencils, const BoundaryLocations& boundary_locations,
    FaceCoefficientInterpolation coefficient_interpolation,
    const TransportAssemblyGeometry<MeshType>& assembly_geometry,
    TensorCellFieldStored<Pack, MeshType>* gradient_workspace, BoundaryFaceSelector zero_gradient_stress,
    const char* dump_prefix)
{
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using tensor_type = typename TensorCellFieldStored<Pack, MeshType>::tensor_type;
    std::unique_ptr<TensorCellFieldStored<Pack, MeshType>> local_gradients;
    if (gradient_workspace == nullptr)
    {
        local_gradients = std::make_unique<TensorCellFieldStored<Pack, MeshType>>(
            old_velocity.mesh_ptr(), "stored_transpose_gradient_stress_velocity_gradient");
        gradient_workspace = local_gradients.get();
    }
    evaluate_stored_vector_gradients(old_velocity, stencils, *gradient_workspace);
    // Acquire views after gradient synchronization and release them before reuse.
    const auto gradient_data = gradient_workspace->local_read_view();
    const auto viscosity_data = dynamic_viscosity.local_read_view();
    const auto rhs_data = rhs.getLocalViewHost(Tpetra::Access::ReadWrite);
    const auto& mesh = old_velocity.mesh();
    const auto execution = acquire_mesh_execution(mesh);
    // Opt-in isolation capture: per-cell RHS immediately before and after the
    // lagged deviatoric transpose-stress injection, plus the expanded affine
    // velocity-gradient tensor that feeds the traction. Never enabled by default.
    std::unique_ptr<std::ofstream> stress_dump;
    if (dump_prefix != nullptr && *dump_prefix != '\0')
    {
        const int rank = mesh.owned_cell_map()->getComm()->getRank();
        const int size = mesh.owned_cell_map()->getComm()->getSize();
        stress_dump = std::make_unique<std::ofstream>(
            std::string(dump_prefix) + "_np" + std::to_string(size) + "_rank" + std::to_string(rank) + ".csv",
            std::ios::trunc);
        if (stress_dump->good())
        {
            *stress_dump << std::setprecision(17)
                         << "cell_geometry_gid,rhs_x_before,rhs_y_before,rhs_z_before,"
                            "rhs_x_after,rhs_y_after,rhs_z_after,"
                            "g00,g01,g02,g10,g11,g12,g20,g21,g22\n";
        }
    }

    visit_transport_assembly_rows(mesh, assembly_geometry,
        [&](local_ordinal_type cell_lid, auto, const auto& visit_faces)
        {
            std::array<scalar_type, 3> cell_rhs{rhs_data(cell_lid, 0), rhs_data(cell_lid, 1), rhs_data(cell_lid, 2)};
            const std::array<scalar_type, 3> stress_rhs_before = cell_rhs;
            tensor_type cell_gradient{};
            for (size_t component = 0; component < 3; ++component)
            {
                cell_gradient[component] = {gradient_data(cell_lid, component * 3),
                    gradient_data(cell_lid, component * 3 + 1), gradient_data(cell_lid, component * 3 + 2)};
            }
            visit_faces(
                [&](const auto& face, const auto& metrics)
                {
                    const auto face_lid = face.face_lid;
                    using face_type = std::remove_cvref_t<decltype(face)>;
                    auto face_gradient = cell_gradient;
                    auto face_viscosity = viscosity_data(cell_lid, 0);
                    if constexpr (face_type::interior)
                    {
                        const auto other = face.other;
                        for (size_t component = 0; component < 3; ++component)
                        {
                            const typename MeshType::Vec3 other_gradient{gradient_data(other, component * 3),
                                gradient_data(other, component * 3 + 1), gradient_data(other, component * 3 + 2)};
                            face_gradient[component] = (face_gradient[component] + other_gradient) / scalar_type{2};
                        }
                        face_viscosity = face_coefficient_value(metrics, face_lid, cell_lid, other,
                            viscosity_data(cell_lid, 0), viscosity_data(other, 0), coefficient_interpolation);
                    }
                    else
                    {
                        if constexpr (!face_type::boundary)
                        {
                            return;
                        }
                        const auto index = packed_face_local_id(mesh, face_lid);
                        if (index >= boundary_locations.size() || !boundary_locations[index].active)
                        {
                            return;
                        }
                        const auto location = boundary_locations[index];
                        const bool zero_gradient =
                            zero_gradient_stress && zero_gradient_stress(location.batch_id, location.in_batch_id);
                        if (!boundary_stress(location.batch_id, location.in_batch_id) && !zero_gradient)
                        {
                            return;
                        }
                        if (zero_gradient)
                        {
                            const auto area = metrics.face_area_vector_outward(face_lid, cell_lid);
                            const auto normal = area / area.norm();
                            for (auto& gradient : face_gradient)
                            {
                                gradient = gradient - normal * gradient.dot(normal);
                            }
                        }
                        face_viscosity = boundary_viscosity(location.batch_id, location.in_batch_id, face_viscosity);
                    }

                    if (!std::isfinite(face_viscosity) || face_viscosity < scalar_type{})
                    {
                        throw std::invalid_argument("physical_momentum_transport_system requires finite "
                                                    "non-negative face viscosity.");
                    }
                    const auto area = metrics.face_area_vector_outward(face_lid, cell_lid);
                    const auto divergence = face_gradient[0].x + face_gradient[1].y + face_gradient[2].z;
                    const auto isotropic_scale = scalar_type{2.0 / 3.0} * divergence;
                    const typename MeshType::Vec3 traction{face_gradient[0].x * area.x + face_gradient[1].x * area.y +
                                                               face_gradient[2].x * area.z - isotropic_scale * area.x,
                        face_gradient[0].y * area.x + face_gradient[1].y * area.y + face_gradient[2].y * area.z -
                            isotropic_scale * area.y,
                        face_gradient[0].z * area.x + face_gradient[1].z * area.y + face_gradient[2].z * area.z -
                            isotropic_scale * area.z};
                    const auto scale = face_viscosity / reference_density;
                    for (size_t component = 0; component < 3; ++component)
                    {
                        cell_rhs[component] += scale * traction.component(component);
                    }
                });
            for (size_t component = 0; component < 3; ++component)
            {
                rhs_data(cell_lid, component) = cell_rhs[component];
            }
            if (stress_dump)
            {
                if constexpr (requires { mesh.cell_geometry_global_id(cell_lid); })
                    *stress_dump << mesh.cell_geometry_global_id(cell_lid);
                else
                    *stress_dump << mesh.owned_cell_map()->getGlobalElement(cell_lid);
                for (size_t component = 0; component < 3; ++component)
                    *stress_dump << ',' << stress_rhs_before[component];
                for (size_t component = 0; component < 3; ++component)
                    *stress_dump << ',' << cell_rhs[component];
                for (size_t row = 0; row < 3; ++row)
                    for (size_t column = 0; column < 3; ++column)
                        *stress_dump << ',' << cell_gradient[row].component(column);
                *stress_dump << '\n';
            }
        });
}

} // namespace SimpleFluid::FVM::detail
