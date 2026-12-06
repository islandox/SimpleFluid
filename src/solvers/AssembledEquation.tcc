/**
 * @file AssembledEquation.tcc
 * @brief Generic finite-volume matrix and right-hand side assembly.
 */
#pragma once

#include "solvers/AssembledEquation.hh"

#include "FVM/details/OperatorDetails.hh"
#include "geometry/MeshConcepts.hh"

#include <Teuchos_Array.hpp>

#include <array>
#include <cstddef>
#include <type_traits>
#include <variant>
#include <vector>

namespace SimpleFluid::detail
{

template<FieldType Field, TpetraTypePack Pack>
class EquationAssembly
{
    using equation_type = Equation<Field, Pack>;
    using value_traits = typename Field::value_traits;
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using matrix_type = typename Pack::matrix_type;
    using rhs_type = typename Field::storage_type;
    using operator_type = typename equation_type::operator_type;

public:
    static AssembledEquation<Field, Pack> assemble(
        const equation_type& equation, LinearSolverOptions options)
    {
        const auto solution = equation.unknown_ptr();
        const auto& mesh = solution->mesh();
        auto matrix = Teuchos::rcp(new matrix_type(
            mesh.owned_cell_map(), mesh.overlap_cell_map(), 16));
        auto rhs = make_rhs(mesh.owned_cell_map());

        Teuchos::Array<local_ordinal_type> columns;
        Teuchos::Array<scalar_type> values;
        columns.reserve(32);
        values.reserve(32);

        for (size_t owned = 0; owned < mesh.num_owned_cells(); ++owned)
        {
            const auto cell_lid =
                static_cast<local_ordinal_type>(owned);
            columns.clear();
            values.clear();
            scalar_type diagonal = {};
            std::array<scalar_type, value_traits::components>
                rhs_values{};

            assemble_cell_terms(
                mesh, cell_lid, equation.lhs_terms(),
                diagonal, columns, values, rhs_values, true);
            assemble_cell_terms(
                mesh, cell_lid, equation.rhs_terms(),
                diagonal, columns, values, rhs_values, false);

            columns.push_back(cell_lid);
            values.push_back(diagonal);
            matrix->insertLocalValues(
                cell_lid, columns(), values());
            replace_rhs(*rhs, cell_lid, rhs_values);
        }

        assemble_boundary_terms(equation, *solution, *matrix, *rhs);
        matrix->fillComplete();
        return AssembledEquation<Field, Pack>(solution, matrix, rhs, options);
    }

private:
    static Teuchos::RCP<rhs_type> make_rhs(
        const Teuchos::RCP<const typename Pack::map_type>& map)
    {
        if constexpr (value_traits::is_vector)
        {
            return Teuchos::rcp(new rhs_type(
                map, value_traits::components, true));
        }
        else
        {
            return Teuchos::rcp(new rhs_type(map, true));
        }
    }

    /** @brief Accumulate one matrix row from a sequence of operator terms. */
    template<SimpleFluid::MeshType MeshType>
    static void assemble_cell_terms(
        const MeshType& mesh,
        local_ordinal_type cell_lid,
        const std::vector<operator_type>& terms,
        scalar_type& diagonal,
        Teuchos::Array<local_ordinal_type>& columns,
        Teuchos::Array<scalar_type>& values,
        std::array<scalar_type, value_traits::components>& rhs_values,
        bool lhs)
    {
        for (const auto& term : terms)
        {
            std::visit(
                [&](const auto& value)
                {
                    using Term = std::decay_t<decltype(value)>;
                    if constexpr (std::is_same_v<
                                      Term,
                                      FVM::TransientOperator<Pack>>)
                    {
                        if (!lhs)
                        {
                            throw std::invalid_argument(
                                "TransientOperator belongs on the LHS.");
                        }
                        const auto coefficient =
                            mesh.cell_volume(cell_lid) / value.time_step;
                        diagonal += coefficient;
                        for (size_t component = 0;
                             component < value_traits::components;
                             ++component)
                        {
                            rhs_values[component] +=
                                coefficient
                              * value.old_value(cell_lid, component);
                        }
                    }
                    else if constexpr (std::is_same_v<
                                           Term,
                                           FVM::ConvectionOperator<Pack>>)
                    {
                        if (!lhs)
                        {
                            throw std::invalid_argument(
                                "ConvectionOperator belongs on the LHS.");
                        }
                        for (const auto face_lid : mesh.faces(cell_lid))
                        {
                            if (!mesh.is_interior_face(face_lid))
                            {
                                continue;
                            }
                            const auto owner_flux = value.face_flux(face_lid);
                            const auto outward_flux =
                                mesh.owner_cell(face_lid) == cell_lid
                              ? owner_flux
                              : -owner_flux;
                            if (outward_flux >= scalar_type{})
                            {
                                diagonal += outward_flux;
                            }
                            else if (mesh.is_interior_face(face_lid))
                            {
                                columns.push_back(
                                    mesh.opposite_or_periodic_neighbor_cell(
                                        face_lid, cell_lid));
                                values.push_back(outward_flux);
                            }
                        }
                    }
                    else if constexpr (std::is_same_v<
                                           Term,
                                           FVM::DiffusionOperator<Pack>>)
                    {
                        if (!lhs)
                        {
                            throw std::invalid_argument(
                                "DiffusionOperator belongs on the LHS.");
                        }
                        for (const auto face_lid : mesh.faces(cell_lid))
                        {
                            if (!mesh.is_interior_face(face_lid))
                            {
                                continue;
                            }
                            const auto other =
                                mesh.opposite_or_periodic_neighbor_cell(
                                    face_lid, cell_lid);
                            const auto coefficient =
                                FVM::detail::
                                    interior_diffusion_coefficient(
                                        mesh, face_lid, cell_lid,
                                        other, value.diffusivity);
                            diagonal += coefficient;
                            columns.push_back(other);
                            values.push_back(-coefficient);
                        }
                    }
                    else if constexpr (std::is_same_v<
                                           Term,
                                           FVM::SourceOperator<Pack>>)
                    {
                        if (lhs)
                        {
                            throw std::invalid_argument(
                                "SourceOperator belongs on the RHS.");
                        }
                        const auto volume = mesh.cell_volume(cell_lid);
                        for (size_t component = 0;
                             component < value_traits::components;
                             ++component)
                        {
                            rhs_values[component] +=
                                volume
                              * value.value(cell_lid, component);
                        }
                    }
                    else
                    {
                        throw std::logic_error(
                            "Gradient and divergence terms require a "
                            "coupled block assembler.");
                    }
                },
                term);
        }
    }

    /** @brief Add owned boundary-face contributions to matrix and RHS. */
    static void assemble_boundary_terms(
        const equation_type& equation, Field& solution, matrix_type& matrix, rhs_type& rhs)
    {
        const auto& mesh = solution.mesh();
        const auto& boundary_type = equation.boundary_types();
        const auto& boundary_value = equation.boundary_values();
        for (const auto& [batch_id, batch] : mesh.boundary_batches())
        {
            const auto type = boundary_type(batch_id);
            for (size_t in_batch = 0;
                 in_batch < batch.face_lids.size();
                 ++in_batch)
            {
                const auto face_lid = batch.face_lids[in_batch];
                if (!mesh.is_owned_face(face_lid)
                    || !mesh.is_boundary_face(face_lid))
                {
                    continue;
                }
                const auto owner = mesh.owner_cell(face_lid);
                std::array<scalar_type, value_traits::components>
                    additions{};

                for (const auto& term : equation.lhs_terms())
                {
                    if (const auto* diffusion =
                            std::get_if<FVM::DiffusionOperator<Pack>>(
                                &term))
                    {
                        if (type == BoundaryConditionType::Dirichlet
                            || type == BoundaryConditionType::NoSlip)
                        {
                            const auto coefficient =
                                FVM::detail::
                                    boundary_diffusion_coefficient(
                                        mesh, face_lid, owner,
                                        diffusion->diffusivity);
                            local_ordinal_type column = owner;
                            matrix.sumIntoLocalValues(
                                owner,
                                Teuchos::arrayView(&column, 1),
                                Teuchos::arrayView(&coefficient, 1));
                            for (size_t component = 0;
                                 component < value_traits::components;
                                 ++component)
                            {
                                additions[component] +=
                                    coefficient
                                  * boundary_value(
                                        batch_id, in_batch, component);
                            }
                        }
                        else if (type == BoundaryConditionType::Neumann)
                        {
                            for (size_t component = 0;
                                 component < value_traits::components;
                                 ++component)
                            {
                                additions[component] +=
                                    diffusion->diffusivity
                                  * boundary_value(
                                        batch_id, in_batch, component)
                                  * mesh.face_area(face_lid);
                            }
                        }
                        else if (type == BoundaryConditionType::Robin)
                        {
                            throw std::runtime_error(
                                "Generic Equation does not implement Robin "
                                "boundary conditions.");
                        }
                    }
                    else if (const auto* convection =
                                 std::get_if<
                                     FVM::ConvectionOperator<Pack>>(
                                         &term))
                    {
                        const auto outward_flux =
                            convection->face_flux(face_lid);
                        if (outward_flux >= scalar_type{})
                        {
                            local_ordinal_type column = owner;
                            matrix.sumIntoLocalValues(
                                owner,
                                Teuchos::arrayView(&column, 1),
                                Teuchos::arrayView(&outward_flux, 1));
                        }
                        else
                        {
                            for (size_t component = 0;
                                 component < value_traits::components;
                                 ++component)
                            {
                                additions[component] -=
                                    outward_flux
                                  * boundary_value(
                                        batch_id, in_batch, component);
                            }
                        }
                    }
                }

                sum_rhs(rhs, owner, additions);
            }
        }
    }

    static void replace_rhs(
        rhs_type& rhs,
        local_ordinal_type row,
        const std::array<scalar_type,
                         value_traits::components>& values)
    {
        apply_rhs(
            rhs, row, values,
            [](auto& target, auto... arguments)
            {
                target.replaceLocalValue(arguments...);
            });
    }

    static void sum_rhs(
        rhs_type& rhs,
        local_ordinal_type row,
        const std::array<scalar_type,
                         value_traits::components>& values)
    {
        apply_rhs(
            rhs, row, values,
            [](auto& target, auto... arguments)
            {
                target.sumIntoLocalValue(arguments...);
            });
    }

    template<class Operation>
    static void apply_rhs(
        rhs_type& rhs,
        local_ordinal_type row,
        const std::array<scalar_type,
                         value_traits::components>& values,
        Operation operation)
    {
        if constexpr (value_traits::is_vector)
        {
            for (size_t component = 0;
                 component < value_traits::components;
                 ++component)
            {
                operation(
                    rhs, row, component, values[component]);
            }
        }
        else
        {
            operation(rhs, row, values[0]);
        }
    }
};

} // namespace SimpleFluid::detail

namespace SimpleFluid
{

template<FieldType Field, TpetraTypePack Pack>
AssembledEquation<Field, Pack>
assemble_equation(const Equation<Field, Pack>& equation, LinearSolverOptions options)
{
    return detail::EquationAssembly<Field, Pack>::assemble(equation, options);
}

} // namespace SimpleFluid
