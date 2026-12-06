/** @file ScalarVoidFractionDriver.tcc
 * @brief Compiled standalone and coupled scalar void-fraction advancement.
 */
#pragma once

#include "solvers/ScalarVoidFractionDriver.hh"

#include "FVM/TransportSystemFactory.hh"

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
ScalarVoidFractionDriver<Pack, MeshType>::ScalarVoidFractionDriver(SP<const mesh_type> mesh)
    : d_mesh(std::move(mesh))
{
    if (!d_mesh)
        throw std::invalid_argument("ScalarVoidFractionDriver requires a non-null mesh.");
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
ScalarVoidFractionDriver<Pack, MeshType>::DiffusionWorkspace::DiffusionWorkspace(const SP<const mesh_type>& mesh)
    : geometry(*mesh), zero_flux(mesh, scalar_type{}, "alpha_zero_face_flux"),
      unit_weight(mesh, scalar_type{1}, "alpha_unit_weight"), diffusivity(mesh, "alpha_diffusivity"),
      solution(mesh, "alpha_diffusion_solution")
{
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ScalarVoidFractionDriver<Pack, MeshType>::refresh_geometry()
{
    refresh_geometry({});
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ScalarVoidFractionDriver<Pack, MeshType>::refresh_geometry(shared_geometry_type geometry)
{
    if (d_diffusion)
        d_diffusion->geometry.refresh(std::move(geometry));
    d_solver.reset();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ScalarVoidFractionDriver<Pack, MeshType>::advance(equation_type& equation, scalar_type time_step,
    const field_type* source_alpha_reaction, const field_type* source_alpha_boil)
{
    if (equation.global_max(equation.d_mesh.get() != d_mesh.get()) != 0)
        throw std::invalid_argument("Scalar void equation and driver must share the same mesh.");
    if (d_restore_generation != equation.d_restore_generation)
    {
        refresh_geometry();
        d_restore_generation = equation.d_restore_generation;
    }
    if (!d_candidate)
        d_candidate.emplace(d_mesh);
    auto& candidate = *d_candidate;
    equation.close_explicit(time_step, source_alpha_reaction, source_alpha_boil, candidate);

    const auto& options = equation.options();
    if (options.alpha_diffusivity > scalar_type{})
    {
        if (!d_diffusion)
            d_diffusion.emplace(d_mesh);
        auto& workspace = *d_diffusion;
        candidate.alpha_g.sync_ghosts();
        const auto request = equation.close_diffusion(
            time_step, candidate, workspace.zero_flux, workspace.unit_weight, workspace.diffusivity);
        auto system = FVM::TransportSystemFactory<Pack, mesh_type>::assemble(
            request.terms, request.boundary, request.options, {.geometry_cache = &workspace.geometry});

        const LinearSolverOptions linear_options;
        workspace.solution.put_scalar(scalar_type{});
        const auto statistics =
            d_solver.solve_with_statistics(system.matrix, *system.rhs, workspace.solution.owned_data(), linear_options);
        if (equation.global_max(statistics.converged ? 0 : 1) != 0)
            throw std::runtime_error("Scalar void diffusion solve did not converge.");

        const auto bound_scale = std::max({scalar_type{1}, std::abs(static_cast<scalar_type>(options.alpha_min)),
            std::abs(static_cast<scalar_type>(options.alpha_max))});
        const auto bound_tolerance = std::max(
            scalar_type{1000} * std::numeric_limits<scalar_type>::epsilon() * bound_scale,
            scalar_type{10} * static_cast<scalar_type>(linear_options.tolerance) * bound_scale);
        equation.accept_diffusion(workspace.solution, bound_tolerance, candidate);
    }
    equation.commit_step(candidate);
}

} // namespace SimpleFluid
