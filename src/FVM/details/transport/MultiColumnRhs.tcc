/** @file MultiColumnRhs.tcc
 * @brief Refresh multi-column source terms and apply explicit corrections.
 */
#include "FVM/details/transport/MultiColumnAssembly.hh"

#include <chrono>
#include <cstddef>
#include <type_traits>

namespace SimpleFluid::FVM::detail
{

// Refresh keeps the matrix untouched. The source-only route avoids face traversal and row scratch.
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void MultiColumnRows<Pack, MeshType>::refresh_rhs(MultiColumnTransportTimings& timings) const
{
    const auto rhs_start = std::chrono::steady_clock::now();
    const bool cell_only =
        options.discretization.convection == ScalarConvectionScheme::Upwind &&
        (!reconstruction.needs_non_orthogonal_correction || policy.weights.implicit == scalar_type{}) &&
        !samples.has_nonzero_rhs;
    if (cell_only)
    {
        const auto rhs_view = rhs.values->getLocalViewHost(Tpetra::Access::OverwriteAll);
        for (size_t owned = 0; owned < mesh.num_owned_cells(); ++owned)
        {
            const auto cell_lid = static_cast<local_ordinal_type>(owned);
            const auto state = storage(cell_lid, static_cast<scalar_type>(mesh.cell_volume(cell_lid)));
            const auto accepted_storage = coefficients.old_storage(cell_lid, 0);
            for (size_t col = 0; col < num_columns; ++col)
                rhs_view(owned, col) = cells.fixed[owned] ? cells.fixed_values[col][owned]
                                                          : storage_rhs(cell_lid, col, state, accepted_storage);
        }
    }
    else
        visit_rows<false>(nullptr, nullptr);
    timings.rhs_assembly_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - rhs_start).count();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void MultiColumnRows<Pack, MeshType>::add_explicit_correction(MultiColumnTransportTimings& timings) const
{
    using field_type = ScalarCellFieldStored<Pack, MeshType>;
    const auto owned_cells = mesh.num_owned_cells();
    if (reconstruction.needs_non_orthogonal_correction && policy.weights.explicit_ > scalar_type{})
    {
        const auto exp_start = std::chrono::steady_clock::now();
        for (size_t col = 0; col < num_columns; ++col)
        {
            // Match the scalar path (explicit correction runs only when an explicit
            // correction field is supplied; never fall back to old_values).
            const field_type* lagged = terms.columns[col].lagged_correction_field != nullptr
                                           ? terms.columns[col].lagged_correction_field
                                           : options.correction.lagged_field;
            if (lagged == nullptr)
            {
                continue;
            }
            const auto lagged_view = lagged->owned_read_view();
            for (size_t owned = 0; owned < owned_cells; ++owned)
            {
                rhs.observe_value(col, lagged_view(owned, 0));
            }
            VectorCellFieldStored<Pack, MeshType> gradients(
                lagged->mesh_ptr(), "stored_multi_col_explicit_non_orthogonal_gradient");
            evaluate_stored_scalar_gradients(*lagged, reconstruction.column_stencils(col), gradients);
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
                            auto face_diffusivity = coefficients.diffusion(cell_lid, 0);
                            typename MeshType::Vec3 direction{};
                            if constexpr (face_type::interior)
                            {
                                const auto other = face.other;
                                gradient = (gradient + gradient_value(other)) / scalar_type{2};
                                face_diffusivity = face_coefficient_value(metrics, face_lid, cell_lid, other,
                                    coefficients.diffusion(cell_lid, 0), coefficients.diffusion(other, 0),
                                    options.coefficient_interpolation);
                                direction = metrics.cell_center_vector(face_lid, cell_lid);
                            }
                            else if constexpr (face_type::boundary)
                            {
                                const auto index = packed_face_local_id(mesh, face_lid);
                                if (index >= locations.size() || !locations[index].active)
                                {
                                    return;
                                }
                                const auto location = locations[index];
                                if (samples.conditions[index].type != BoundaryConditionType::Dirichlet)
                                {
                                    return;
                                }
                                face_diffusivity = boundary_coefficient<Pack>(
                                    boundary.coefficients, location.batch_id, location.in_batch_id, face_diffusivity);
                                direction = metrics.face_centroid(face_lid) - metrics.cell_centroid(cell_lid);
                            }
                            else
                            {
                                return;
                            }
                            const auto tangential_area = non_orthogonal_area_vector(
                                metrics.face_area_vector_outward(face_lid, cell_lid), direction);
                            rhs.add_cell_value(cell_lid, col,
                                policy.weights.explicit_ * face_diffusivity * gradient.dot(tangential_area));
                        });
                });
            for (size_t owned = 0; owned < owned_cells; ++owned)
            {
                if (cells.fixed[owned])
                {
                    rhs.set_cell_value(static_cast<local_ordinal_type>(owned), col, cells.fixed_values[col][owned]);
                }
            }
        }
        timings.rhs_assembly_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - exp_start).count();
    }
}

} // namespace SimpleFluid::FVM::detail
