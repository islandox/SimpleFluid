/**
 * @file PressureGradientStencils.tcc
 * @brief Boundary-aware affine pressure-gradient reconstruction for coupled assembly.
 */

#include "solvers/details/coupled/PressureGradientStencils.hh"

#include "FVM/details/OperatorDetails.hh"

#include <array>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace SimpleFluid::detail
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto pressure_gradient_stencils(const MeshType& mesh, const BoundaryConditionMap& boundary_conditions,
    typename Pack::scalar_type reference_density) -> std::vector<AffinePressureGradientStencil<Pack, MeshType>>
{
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using mesh_type = MeshType;

    std::vector<AffinePressureGradientStencil<Pack, mesh_type>> stencils(mesh.num_owned_cells());
    const auto boundary_locations = FVM::detail::boundary_face_locations(mesh);
    auto boundary_condition = [&](local_ordinal_type face_lid) -> std::optional<BoundaryCondition>
    {
        if (!mesh.is_boundary_face(face_lid) || static_cast<size_t>(face_lid) >= boundary_locations.size())
        {
            return std::nullopt;
        }
        const auto location = boundary_locations[static_cast<size_t>(face_lid)];
        if (!location.active)
        {
            return std::nullopt;
        }
        const auto iter = boundary_conditions.find(mesh.boundary_batch_name(location.batch_id));
        return iter == boundary_conditions.end() ? BoundaryCondition{} : iter->second;
    };

    for (size_t owned = 0; owned < mesh.num_owned_cells(); ++owned)
    {
        const auto cell_lid = static_cast<local_ordinal_type>(owned);
        std::array<std::array<real_t, 3>, 3> normal{};

        for (const auto face_lid : mesh.faces(cell_lid))
        {
            typename mesh_type::Vec3 direction{};
            if (mesh.is_interior_face(face_lid))
            {
                direction = mesh.cell_center_vector(face_lid, cell_lid);
            }
            else if (boundary_condition(face_lid))
            {
                direction = mesh.face_centroid(face_lid) - mesh.cell_centroid(cell_lid);
            }
            else
            {
                continue;
            }

            normal[0][0] += direction.x * direction.x;
            normal[0][1] += direction.x * direction.y;
            normal[0][2] += direction.x * direction.z;
            normal[1][1] += direction.y * direction.y;
            normal[1][2] += direction.y * direction.z;
            normal[2][2] += direction.z * direction.z;
        }
        normal[1][0] = normal[0][1];
        normal[2][0] = normal[0][2];
        normal[2][1] = normal[1][2];

        std::unordered_map<local_ordinal_type, typename mesh_type::Vec3> coefficients;
        typename mesh_type::Vec3 constant{};
        for (const auto face_lid : mesh.faces(cell_lid))
        {
            typename mesh_type::Vec3 direction{};
            std::optional<BoundaryCondition> condition;
            if (mesh.is_interior_face(face_lid))
            {
                direction = mesh.cell_center_vector(face_lid, cell_lid);
            }
            else
            {
                condition = boundary_condition(face_lid);
                if (!condition)
                {
                    continue;
                }
                direction = mesh.face_centroid(face_lid) - mesh.cell_centroid(cell_lid);
            }

            auto local_normal = normal;
            const auto basis = FVM::detail::solve_3x3(local_normal, direction);
            if (mesh.is_interior_face(face_lid))
            {
                const auto other = mesh.opposite_or_periodic_neighbor_cell(face_lid, cell_lid);
                FVM::detail::add_gradient_coefficient<mesh_type>(coefficients, other, basis);
                FVM::detail::add_gradient_coefficient<mesh_type>(
                    coefficients, cell_lid, {-basis.x, -basis.y, -basis.z});
                continue;
            }

            if (condition->type == BoundaryConditionType::Dirichlet)
            {
                FVM::detail::add_gradient_coefficient<mesh_type>(
                    coefficients, cell_lid, {-basis.x, -basis.y, -basis.z});
                const auto normalized_value = condition->value / reference_density;
                constant = constant + basis * normalized_value;
            }
            else if (condition->type == BoundaryConditionType::Neumann)
            {
                const auto normalized_delta = condition->value / reference_density *
                                              FVM::detail::boundary_normal_distance(mesh, face_lid, cell_lid);
                constant = constant + basis * normalized_delta;
            }
            else
            {
                throw std::invalid_argument("Coupled pressure gradient supports only Dirichlet "
                                            "and Neumann boundary conditions.");
            }
        }

        auto& stencil = stencils[owned];
        stencil.entries.reserve(coefficients.size());
        for (const auto& [entry_lid, coefficient] : coefficients)
        {
            stencil.entries.push_back({entry_lid, coefficient});
        }
        stencil.constant = constant;
    }
    return stencils;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto gauss_pressure_gradient_stencils(
    const MeshType& mesh, const BoundaryConditionMap& boundaries, typename Pack::scalar_type reference_density)
    -> std::vector<AffinePressureGradientStencil<Pack, MeshType>>
{
    using LO = typename Pack::local_ordinal_type;
    using Scalar = typename Pack::scalar_type;
    const auto locations = FVM::detail::boundary_face_locations(mesh);
    std::vector<AffinePressureGradientStencil<Pack, MeshType>> stencils(mesh.num_owned_cells());
    for (size_t owned = 0; owned < mesh.num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<LO>(owned);
        std::unordered_map<LO, typename MeshType::Vec3> coefficients;
        typename MeshType::Vec3 constant{};
        const auto inverse_volume = Scalar{1} / mesh.cell_volume(cell);
        for (const auto face : mesh.faces(cell))
        {
            const auto area = mesh.face_area_vector_outward(face, cell) * inverse_volume;
            if (mesh.is_interior_face(face))
            {
                const auto other = mesh.opposite_or_periodic_neighbor_cell(face, cell);
                // Gauss reconstruction uses cell-to-face distances, including
                // its equal-weight fallback for stored fields.
                const auto distance = mesh.cell_to_face_distance(face, cell);
                const auto other_distance = mesh.cell_to_face_distance(face, other);
                const auto total = distance + other_distance;
                const auto cell_weight = total > Scalar{} ? other_distance / total : Scalar{.5};
                const auto other_weight = total > Scalar{} ? distance / total : Scalar{.5};
                FVM::detail::add_gradient_coefficient<MeshType>(coefficients, cell, area * cell_weight);
                FVM::detail::add_gradient_coefficient<MeshType>(coefficients, other, area * other_weight);
                continue;
            }
            BoundaryCondition condition{};
            if (mesh.is_boundary_face(face))
            {
                const auto location = locations.at(static_cast<size_t>(face));
                if (location.active)
                {
                    const auto found = boundaries.find(mesh.boundary_batch_name(location.batch_id));
                    if (found != boundaries.end())
                        condition = found->second;
                }
            }
            if (condition.type == BoundaryConditionType::Dirichlet)
                constant = constant + area * (condition.value / reference_density);
            else if (condition.type == BoundaryConditionType::Neumann)
            {
                FVM::detail::add_gradient_coefficient<MeshType>(coefficients, cell, area);
                constant = constant + area * (condition.value / reference_density *
                                                 FVM::detail::boundary_normal_distance(mesh, face, cell));
            }
            else
                throw std::invalid_argument(
                    "Coupled Gauss pressure gradient requires Dirichlet or Neumann boundaries.");
        }
        for (const auto& [cell_lid, coefficient] : coefficients)
            stencils[owned].entries.push_back({cell_lid, coefficient});
        stencils[owned].constant = constant;
    }
    return stencils;
}

} // namespace SimpleFluid::detail
