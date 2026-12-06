/** @file WallDistanceSolveDriver.tcc
 * @brief Solver execution for distributed Poisson wall distance.
 */
#pragma once

#include "solvers/WallDistanceSolveDriver.hh"

#include "FVM/CellOperators.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/EquationValidation.hh"
#include "solvers/NonOrthogonalDiffusionSolve.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace SimpleFluid
{

namespace wall_distance_detail
{

/**
 * @brief Require the sorted wall-name sequence to be identical on all ranks.
 *
 * Length and character reductions avoid relying on implementation-specific
 * string hashes and ensure every rank executes the same boundary branches.
 */
template<SimpleFluid::MeshType MeshType> void require_uniform_wall_names(const MeshType& mesh, const ArrString& names)
{
    collective_detail::require_uniform_value(
        mesh, static_cast<int>(names.size()), "Poisson wall-distance boundary count");
    const auto communicator = mesh.owned_cell_map()->getComm();
    for (size_t name_id = 0; name_id < names.size(); ++name_id)
    {
        const auto& name = names[name_id];
        const auto local_length = static_cast<int>(name.size());
        collective_detail::require_uniform_value(mesh, local_length, "Poisson wall-distance boundary-name length");
        for (const char character : name)
        {
            const int local_character = static_cast<unsigned char>(character);
            int minimum_character = 0;
            int maximum_character = 0;
            Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, 1, &local_character, &minimum_character);
            Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_character, &maximum_character);
            if (minimum_character != maximum_character)
            {
                throw std::invalid_argument("Poisson wall-distance boundary names must agree "
                                            "on every rank.");
            }
        }
    }
}

/**
 * @brief Publish a fully synchronized candidate without a throwing commit step.
 *
 * The caller validates that both fields use the mesh's exact owned and overlap
 * maps before entering the wall-distance solve. Consequently these updates
 * cannot encounter a map mismatch and require no communication or allocation.
 * Treating an unexpected backend failure as fatal preserves the solve()
 * contract: no exception can expose a partially replaced output field.
 */
template<class FieldType> void publish_synced_candidate(FieldType& output, const FieldType& candidate) noexcept
{
    using scalar_type = typename FieldType::scalar_type;
    output.owned_data().update(scalar_type{1}, candidate.owned_data(), scalar_type{0});
    output.overlap_data().update(scalar_type{1}, candidate.overlap_data(), scalar_type{0});
}

} // namespace wall_distance_detail

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void WallDistanceSolveDriver<Pack, MeshType>::solve(const equation_type& equation, const ArrString& wall_boundary_names,
    field_type& wall_distance, const WallDistanceEquationOptions& options) const
{
    using scalar_type = typename Pack::scalar_type;
    const auto& mesh = equation.mesh_ptr();
    constexpr const char* class_name = "PoissonWallDistanceEquation";
    ArrString selected_names;

    collective_detail::collective_local_validation(*mesh, "Poisson wall-distance input validation",
        [&]
        {
            EquationValidation::require_mesh_match(*mesh, wall_distance, class_name);
            if (wall_distance.owned_data().getMap().get() != mesh->owned_cell_map().get() ||
                wall_distance.overlap_data().getMap().get() != mesh->overlap_cell_map().get())
            {
                throw std::invalid_argument("PoissonWallDistanceEquation output storage maps do "
                                            "not match its mesh.");
            }
            if (wall_boundary_names.empty())
            {
                throw std::invalid_argument("PoissonWallDistanceEquation requires at least one "
                                            "wall boundary name.");
            }
            if (wall_boundary_names.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
            {
                throw std::invalid_argument("Poisson wall-distance boundary list is too large.");
            }
            for (const auto& name : wall_boundary_names)
            {
                if (name.empty())
                {
                    throw std::invalid_argument("Poisson wall-distance boundary names cannot be "
                                                "empty.");
                }
                if (name.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
                {
                    throw std::invalid_argument("Poisson wall-distance boundary name is too long.");
                }
            }
            selected_names = wall_boundary_names;
            std::sort(selected_names.begin(), selected_names.end());
            if (std::adjacent_find(selected_names.begin(), selected_names.end()) != selected_names.end())
            {
                throw std::invalid_argument("Poisson wall-distance boundary names must be unique.");
            }
            validate_wall_distance_equation_options(options);
        });

    wall_distance_detail::require_uniform_wall_names(*mesh, selected_names);
    collective_detail::require_uniform_value(
        *mesh, static_cast<int>(options.non_orthogonal_treatment), "Poisson wall-distance non-orthogonal treatment");
    collective_detail::require_uniform_value(
        *mesh, options.non_orthogonal_correctors, "Poisson wall-distance non-orthogonal correctors");
    collective_detail::require_uniform_value(
        *mesh, options.linear_solver.max_iterations, "Poisson wall-distance maximum iterations");
    collective_detail::require_uniform_value(
        *mesh, options.linear_solver.tolerance, "Poisson wall-distance linear tolerance");
    collective_detail::require_uniform_value(
        *mesh, options.linear_solver.verbosity, "Poisson wall-distance linear verbosity");
    collective_detail::require_uniform_value(
        *mesh, static_cast<int>(options.linear_solver.preconditioner), "Poisson wall-distance preconditioner");
    collective_detail::require_uniform_value(
        *mesh, options.linear_solver.reuse_preconditioner ? 1 : 0, "Poisson wall-distance preconditioner reuse");

    const auto communicator = mesh->owned_cell_map()->getComm();
    for (const auto& selected_name : selected_names)
    {
        int local_found = 0;
        for (const auto& [batch_id, batch] : mesh->boundary_batches())
        {
            if (mesh->boundary_batch_name(batch_id) != selected_name)
            {
                continue;
            }
            for (const auto face_lid : batch.face_lids)
            {
                if (mesh->is_owned_face(face_lid) && mesh->is_boundary_face(face_lid))
                {
                    local_found = 1;
                    break;
                }
            }
        }

        int globally_found = 0;
        Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_found, &globally_found);
        if (globally_found == 0)
        {
            throw std::invalid_argument("Poisson wall-distance boundary '" + selected_name +
                                        "' has no physical faces on the distributed mesh.");
        }
    }

    const auto problem = equation.close(std::move(selected_names));
    const auto boundary_condition = [&](int batch_id, size_t in_batch_id)
    { return problem.boundary_condition(batch_id, in_batch_id); };
    const auto source = [&](typename Pack::local_ordinal_type cell_lid) { return problem.source(cell_lid); };

    field_type potential(mesh, "wall_distance_potential");
    const auto converged = FVM::solve_non_orthogonal_diffusion<Pack>(*mesh, problem.diffusivity, boundary_condition,
        source, potential, options.non_orthogonal_treatment, options.non_orthogonal_correctors, options.linear_solver);

    collective_detail::collective_local_validation(*mesh, "Poisson wall-distance potential validation",
        [&]
        {
            if (!converged)
            {
                throw std::runtime_error("Poisson wall-distance solve did not converge.");
            }
            equation.validate_potential(potential);
        });

    typename equation_type::gradient_field_type potential_gradient(mesh, "wall_distance_potential_gradient");
    const auto boundary_value = [&](int batch_id, size_t in_batch_id) -> scalar_type
    { return boundary_condition(batch_id, in_batch_id).value; };
    collective_detail::collective_local_validation(*mesh, "Poisson wall-distance gradient reconstruction",
        [&] { FVM::cell_gradient(potential, boundary_condition, boundary_value, potential_gradient); });

    field_type candidate(mesh, "wall_distance_candidate");
    collective_detail::collective_local_validation(*mesh, "Poisson wall-distance reconstruction validation",
        [&] { equation.recover_distance(potential, potential_gradient, candidate); });

    candidate.sync_ghosts();
    collective_detail::collective_local_validation(*mesh, "Synchronized Poisson wall-distance validation",
        [&]
        {
            for (size_t local = 0; local < mesh->num_local_cells(); ++local)
            {
                const auto cell_lid = static_cast<typename Pack::local_ordinal_type>(local);
                const auto distance = candidate.local_value(cell_lid);
                if (!std::isfinite(distance) || distance <= scalar_type{})
                {
                    throw std::runtime_error("Synchronized Poisson wall-distance field contains "
                                             "a non-finite or non-positive distance.");
                }
            }
        });

    wall_distance_detail::publish_synced_candidate(wall_distance, candidate);
}

} // namespace SimpleFluid
