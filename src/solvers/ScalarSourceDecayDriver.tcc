/** @file ScalarSourceDecayDriver.tcc
 * @brief Compiled scalar source-decay advancement.
 */
#pragma once

#include "solvers/ScalarSourceDecayDriver.hh"

#include "FVM/TransportSystemFactory.hh"

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
ScalarSourceDecayDriver<Pack, MeshType>::ScalarSourceDecayDriver(SP<const mesh_type> mesh)
    : d_mesh(std::move(mesh))
{
    if (!d_mesh)
        throw std::invalid_argument("ScalarSourceDecayDriver requires a non-null mesh.");
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
ScalarSourceDecayDriver<Pack, MeshType>::TransportWorkspace::TransportWorkspace(const SP<const mesh_type>& mesh)
    : geometry(*mesh), weights(mesh), zero_flux(mesh, scalar_type{}, "scalar_group_zero_face_flux"),
      old_concentration(mesh, "scalar_group_old_concentration")
{
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ScalarSourceDecayDriver<Pack, MeshType>::advance(equation_type& equation, scalar_type time_step,
    const field_type& alpha_l, const field_type* additional_source, const face_flux_field_type* liquid_face_flux)
{
    if (equation.global_max(equation.d_mesh.get() != d_mesh.get()) != 0)
        throw std::invalid_argument("Scalar group equation and driver must share the same mesh.");
    if (!equation.prepare_step(time_step, alpha_l, additional_source, liquid_face_flux))
        return;

    if (d_restore_generation != equation.d_restore_generation)
    {
        d_solver.reset();
        d_restore_generation = equation.d_restore_generation;
    }
    if (d_candidates.size() != equation.group_count())
    {
        d_candidates.clear();
        d_candidates.reserve(equation.group_count());
        for (size_t group = 0; group < equation.group_count(); ++group)
            d_candidates.emplace_back(d_mesh);
    }

    for (size_t group = 0; group < d_candidates.size(); ++group)
        equation.evaluate_reaction(group, time_step, alpha_l, additional_source, d_candidates[group]);

    if (liquid_face_flux || equation.d_options.effective_diffusivity > scalar_type{})
    {
        if (!d_transport)
            d_transport.emplace(d_mesh);
        auto& workspace = *d_transport;
        equation.prepare_transport_weights(alpha_l, workspace.weights);
        const auto& face_flux = liquid_face_flux ? *liquid_face_flux : workspace.zero_flux;
        for (auto& candidate : d_candidates)
        {
            const auto request = equation.close_group_transport(
                time_step, candidate, workspace.weights, face_flux, workspace.old_concentration);
            auto system = FVM::TransportSystemFactory<Pack, mesh_type>::assemble(request.terms, request.boundary,
                request.options, {.geometry_cache = &workspace.geometry});

            candidate.concentration.put_scalar(scalar_type{});
            const auto statistics = d_solver.solve_with_statistics(
                system.matrix, *system.rhs, candidate.concentration.owned_data(), LinearSolverOptions{});
            if (equation.global_max(statistics.converged ? 0 : 1) != 0)
                throw std::runtime_error("Scalar group transport solve did not converge.");
            equation.accept_transport_candidate(workspace.old_concentration, workspace.weights, candidate);
        }
    }
    else
    {
        for (auto& candidate : d_candidates)
            equation.reconstruct_concentrations(alpha_l, candidate);
    }

    for (auto& candidate : d_candidates)
        equation.update_inventory_diagnostics(time_step, alpha_l, liquid_face_flux, candidate);
    equation.commit_step(d_candidates);
}

} // namespace SimpleFluid
