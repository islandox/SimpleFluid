/** @file FieldStoredNonOrthogonalDiffusion.tcc
 * @brief Compiled stored-field implementation kernels.
 */
#pragma once

#include "geometry/MeshConcepts.hh"
#include "FVM/details/FieldStoredNonOrthogonalDiffusion.hh"

#include "FVM/AssemblyCallbacks.hh"
#include "FVM/DiffusionSystem.hh"
#include "FVM/NonOrthogonalTreatment.hh"
#include "FVM/details/NonOrthogonalSelection.hh"
#include "FVM/details/OperatorDetails.hh"
#include "FVM/details/StoredScalarGradientKernel.hh"
#include "fields/FieldStored.hh"

#include <Teuchos_Array.hpp>
#include <Teuchos_CommHelpers.hpp>
#include <Teuchos_RCP.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace SimpleFluid::FVM::detail
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
StoredDiffusionWeights<typename Pack::scalar_type> validate_stored_diffusion_selection(const MeshType& mesh,
    typename Pack::scalar_type diffusivity, NonOrthogonalTreatment treatment,
    const ScalarCellFieldStored<Pack, MeshType>* correction_field, std::string_view context)
{
    using scalar_type = typename Pack::scalar_type;
    const auto field_state = transport_field_selection(mesh, correction_field);
    const auto selection = non_orthogonal_selection_state(treatment, field_state);
    const auto state = reduce_transport_validation_state(
        mesh, std::array<int, 5>{!std::isfinite(diffusivity) || diffusivity < scalar_type{} ? 1 : 0, selection[0],
                  selection[1], selection[2], selection[3]});
    if (state[0])
        throw std::invalid_argument(std::string(context) + " requires finite non-negative diffusivity.");
    report_non_orthogonal_selection_state({state[1], state[2], state[3], state[4]}, context);
    return non_orthogonal_weights<scalar_type>(treatment);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class Stencils>
void evaluate_stored_diffusion_gradients(const ScalarCellFieldStored<Pack, MeshType>& field, const Stencils& stencils,
    VectorCellFieldStored<Pack, MeshType>& gradients)
{
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using vec_type = typename MeshType::Vec3;

    if (field.mesh_ptr().get() != gradients.mesh_ptr().get() || stencils.size() != field.mesh().num_owned_cells())
    {
        throw std::invalid_argument("Stored diffusion-gradient stencils are incompatible with the mesh.");
    }
    {
        const auto values = field.local_read_view();
        auto output = gradients.owned_write_view();
        for (size_t owned = 0; owned < stencils.size(); ++owned)
        {
            const auto row = static_cast<local_ordinal_type>(owned);
            const auto gradient = apply_stored_scalar_gradient<vec_type>(stencils[owned], values, row);
            output(row, 0) = gradient.x;
            output(row, 1) = gradient.y;
            output(row, 2) = gradient.z;
        }
    }
    gradients.sync_ghosts();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class BoundaryCondition>
void add_stored_explicit_diffusion_correction(const ScalarCellFieldStored<Pack, MeshType>& correction_field,
    typename Pack::scalar_type diffusivity, BoundaryCondition boundary_condition, typename Pack::vector_type& rhs,
    typename Pack::scalar_type correction_weight)
{
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;

    const auto& mesh = correction_field.mesh();
    const auto execution = acquire_mesh_execution(mesh);
    if (diffusivity <= scalar_type{} || correction_weight == scalar_type{})
    {
        return;
    }
    if (!rhs.getMap()->isSameAs(*mesh.owned_cell_map()))
    {
        throw std::invalid_argument("Mapped non-orthogonal correction requires an owned-cell RHS.");
    }

    const auto stencils = least_squares_gradient_stencils(mesh);
    VectorCellFieldStored<Pack, MeshType> gradients(
        correction_field.mesh_ptr(), "stored_diffusion_non_orthogonal_gradient");
    evaluate_stored_diffusion_gradients(correction_field, stencils, gradients);
    const auto boundary_locations = boundary_face_locations(mesh);

    for (size_t owned = 0; owned < mesh.num_owned_cells(); ++owned)
    {
        const auto cell_lid = static_cast<local_ordinal_type>(owned);
        for (const auto face_lid : mesh.faces(cell_lid))
        {
            auto gradient = gradients.local_value(cell_lid);
            typename MeshType::Vec3 direction{};
            if (mesh.is_interior_face(face_lid))
            {
                const auto other = mesh.opposite_or_periodic_neighbor_cell(face_lid, cell_lid);
                gradient = (gradient + gradients.local_value(other)) / scalar_type{2};
                direction = mesh.cell_center_vector(face_lid, cell_lid);
            }
            else if (mesh.is_boundary_face(face_lid))
            {
                const auto face_index = packed_face_local_id(mesh, face_lid);
                if (face_index >= boundary_locations.size() || !boundary_locations[face_index].active)
                {
                    continue;
                }
                const auto location = boundary_locations[face_index];
                if (boundary_condition(location.batch_id, location.in_batch_id).type !=
                    BoundaryConditionType::Dirichlet)
                {
                    continue;
                }
                direction = mesh.face_centroid(face_lid) - mesh.cell_centroid(cell_lid);
            }
            else
            {
                continue;
            }

            const auto tangential_area =
                non_orthogonal_area_vector(mesh.face_area_vector_outward(face_lid, cell_lid), direction);
            rhs.sumIntoLocalValue(cell_lid, correction_weight * diffusivity * gradient.dot(tangential_area));
        }
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class BoundaryCondition, class Source>
DiffusionSystem<Pack> stored_implicit_diffusion_system(const MeshType& mesh, typename Pack::scalar_type diffusivity,
    BoundaryCondition boundary_condition, Source right_hand_source, typename Pack::scalar_type implicit_weight,
    const ScalarCellFieldStored<Pack, MeshType>* partition_correction_field)
{
    using matrix_type = typename Pack::matrix_type;
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;

    const int correction_active = implicit_weight > scalar_type{} ? 1 : 0;
    const auto field_state = std::to_underlying(transport_field_selection(mesh, partition_correction_field));
    const int invalid_weight =
        !std::isfinite(implicit_weight) || implicit_weight < scalar_type{} || implicit_weight > scalar_type{1};
    const auto state = reduce_transport_validation_state(mesh,
        std::array<int, 6>{!std::isfinite(diffusivity) || diffusivity < scalar_type{} ? 1 : 0,
            invalid_weight, correction_active, -correction_active, field_state, -field_state});
    if (state[0] != 0)
    {
        throw std::invalid_argument("implicit_non_orthogonal_diffusion_system requires finite "
                                    "non-negative diffusivity.");
    }
    if (state[1] != 0)
    {
        throw std::invalid_argument("non-orthogonal implicit weight must be finite and in [0, 1].");
    }
    if (state[2] != -state[3])
    {
        throw std::invalid_argument("Ranks must agree whether implicit non-orthogonal correction "
                                    "is active.");
    }
    if (state[4] != -state[5])
    {
        throw std::invalid_argument("Ranks must supply a consistent partition correction field.");
    }
    if (static_cast<TransportFieldSelection>(state[4]) == TransportFieldSelection::Invalid)
    {
        throw std::invalid_argument("implicit_non_orthogonal_diffusion_system requires its "
                                    "partition correction field on the target mesh.");
    }
    if (state[2] != 0 && static_cast<TransportFieldSelection>(state[4]) == TransportFieldSelection::Absent)
    {
        int local_partition_face = 0;
        for (size_t owned = 0; owned < mesh.num_owned_cells() && local_partition_face == 0; ++owned)
        {
            const auto cell_lid = static_cast<local_ordinal_type>(owned);
            for (const auto face_lid : mesh.faces(cell_lid))
            {
                if (!mesh.is_interior_face(face_lid))
                {
                    continue;
                }
                const auto other = mesh.opposite_or_periodic_neighbor_cell(face_lid, cell_lid);
                if (!mesh.is_owned_cell(other))
                {
                    local_partition_face = 1;
                    break;
                }
            }
        }
        const auto partition_state =
            reduce_transport_validation_state(mesh, std::array<int, 1>{local_partition_face});
        if (partition_state[0] != 0)
        {
            throw std::invalid_argument("Distributed implicit non-orthogonal diffusion requires "
                                        "a synchronized partition correction field.");
        }
    }

    const auto gradient_stencils = least_squares_gradient_stencils(mesh);
    const auto boundary_locations = boundary_face_locations(mesh);
    std::unique_ptr<VectorCellFieldStored<Pack, MeshType>> partition_gradients;
    if (implicit_weight > scalar_type{} && partition_correction_field != nullptr)
    {
        partition_gradients = std::make_unique<VectorCellFieldStored<Pack, MeshType>>(
            partition_correction_field->mesh_ptr(), "stored_partition_diffusion_non_orthogonal_gradient");
        evaluate_stored_diffusion_gradients(*partition_correction_field, gradient_stencils, *partition_gradients);
    }

    auto matrix = Teuchos::rcp(new matrix_type(mesh.owned_cell_map(), mesh.overlap_cell_map(), 32));
    auto rhs = Teuchos::rcp(new typename Pack::vector_type(mesh.owned_cell_map(), true));
    FlatMatrixRow<local_ordinal_type, scalar_type> row_values(mesh.num_local_cells(), 64);

    for (size_t owned = 0; owned < mesh.num_owned_cells(); ++owned)
    {
        const auto cell_lid = static_cast<local_ordinal_type>(owned);
        row_values.clear();
        auto rhs_value = static_cast<scalar_type>(mesh.cell_volume(cell_lid)) * right_hand_source(cell_lid);

        auto add_non_orthogonal_stencil = [&](local_ordinal_type gradient_cell_lid, scalar_type face_gradient_weight,
                                              const typename MeshType::Vec3& tangential_area)
        {
            if (implicit_weight == scalar_type{} || face_gradient_weight == scalar_type{} ||
                !mesh.is_owned_cell(gradient_cell_lid) ||
                static_cast<size_t>(gradient_cell_lid) >= gradient_stencils.size())
            {
                return;
            }
            const auto scale = -implicit_weight * diffusivity * face_gradient_weight;
            for (const auto& entry : gradient_stencils[static_cast<size_t>(gradient_cell_lid)])
            {
                add_matrix_entry(row_values, entry.cell_lid, scale * entry.coefficient.dot(tangential_area));
            }
        };

        for (const auto face_lid : mesh.faces(cell_lid))
        {
            if (mesh.is_interior_face(face_lid))
            {
                const auto other = mesh.opposite_or_periodic_neighbor_cell(face_lid, cell_lid);
                const auto coefficient = interior_diffusion_coefficient(mesh, face_lid, cell_lid, other, diffusivity);
                add_matrix_entry(row_values, cell_lid, coefficient);
                add_matrix_entry(row_values, other, -coefficient);

                if (implicit_weight == scalar_type{})
                {
                    continue;
                }

                const auto tangential_area = non_orthogonal_area_vector(
                    mesh.face_area_vector_outward(face_lid, cell_lid), mesh.cell_center_vector(face_lid, cell_lid));
                if (mesh.is_owned_cell(other) && static_cast<size_t>(other) < gradient_stencils.size())
                {
                    add_non_orthogonal_stencil(cell_lid, scalar_type{0.5}, tangential_area);
                    add_non_orthogonal_stencil(other, scalar_type{0.5}, tangential_area);
                }
                else
                {
                    add_non_orthogonal_stencil(cell_lid, scalar_type{0.5}, tangential_area);
                    if (partition_gradients == nullptr)
                    {
                        throw std::logic_error(
                            "Mapped partition-face implicit diffusion requires synchronized gradients.");
                    }
                    rhs_value += implicit_weight * diffusivity * scalar_type{0.5} *
                                 partition_gradients->local_value(other).dot(tangential_area);
                }
                continue;
            }

            if (!mesh.is_boundary_face(face_lid))
            {
                continue;
            }
            const auto face_index = packed_face_local_id(mesh, face_lid);
            if (face_index >= boundary_locations.size() || !boundary_locations[face_index].active)
            {
                continue;
            }
            const auto location = boundary_locations[face_index];
            const auto condition = boundary_condition(location.batch_id, location.in_batch_id);
            if (condition.type == BoundaryConditionType::Dirichlet)
            {
                const auto coefficient = boundary_diffusion_coefficient(mesh, face_lid, cell_lid, diffusivity);
                if (coefficient > scalar_type{})
                {
                    add_matrix_entry(row_values, cell_lid, coefficient);
                    rhs_value += coefficient * condition.value;
                }
                const auto tangential_area =
                    non_orthogonal_area_vector(mesh.face_area_vector_outward(face_lid, cell_lid),
                        mesh.face_centroid(face_lid) - mesh.cell_centroid(cell_lid));
                add_non_orthogonal_stencil(cell_lid, scalar_type{1}, tangential_area);
            }
            else if (condition.type == BoundaryConditionType::Neumann)
            {
                rhs_value += diffusivity * condition.value * static_cast<scalar_type>(mesh.face_area(face_lid));
            }
            else if (condition.type == BoundaryConditionType::Robin)
            {
                throw std::runtime_error("Mapped non-orthogonal diffusion does not implement Robin boundaries.");
            }
        }

        row_values.ensure(cell_lid);
        const auto count = SimpleFluid::detail::checked_size_to_ordinal<Teuchos::Ordinal>(
            row_values.size(), "mapped diffusion row entry count");
        matrix->insertLocalValues(cell_lid, Teuchos::arrayView(row_values.column_data(), count),
            Teuchos::arrayView(row_values.value_data(), count));
        rhs->replaceLocalValue(cell_lid, rhs_value);
    }

    matrix->fillComplete();
    return {matrix, rhs};
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class BoundaryCondition, class Source>
DiffusionSystem<Pack> stored_non_orthogonal_diffusion_system(const MeshType& mesh,
    typename Pack::scalar_type diffusivity, BoundaryCondition boundary_condition, Source right_hand_source,
    NonOrthogonalTreatment treatment, const ScalarCellFieldStored<Pack, MeshType>* correction_field)
{
    using scalar_type = typename Pack::scalar_type;
    const auto weights = validate_stored_diffusion_selection<Pack>(
        mesh, diffusivity, treatment, correction_field, "non_orthogonal_diffusion_system");

    if (weights.implicit == scalar_type{})
    {
        auto system = diffusion_system<Pack>(mesh, diffusivity, boundary_condition, right_hand_source);
        if (correction_field != nullptr && weights.explicit_ > scalar_type{})
        {
            add_stored_explicit_diffusion_correction<Pack>(
                *correction_field, diffusivity, boundary_condition, *system.rhs, weights.explicit_);
        }
        return system;
    }

    auto system = stored_implicit_diffusion_system<Pack>(
        mesh, diffusivity, boundary_condition, right_hand_source, weights.implicit, correction_field);
    if (correction_field != nullptr && weights.explicit_ > scalar_type{})
    {
        add_stored_explicit_diffusion_correction<Pack>(
            *correction_field, diffusivity, boundary_condition, *system.rhs, weights.explicit_);
    }
    return system;
}

} // namespace SimpleFluid::FVM::detail
