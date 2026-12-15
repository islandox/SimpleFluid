/** @file VariableDensityMomentumDriver.tcc
 * @brief Compiled solve path for conservative variable-density momentum.
 */
#pragma once

#include "solvers/VariableDensityMomentumDriver.hh"

#include "FVM/TransportSystemFactory.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/EquationValidation.hh"

#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace SimpleFluid
{
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
VariableDensityMomentumDriver<Pack, MeshType>::VariableDensityMomentumDriver(SP<const MeshType> mesh)
    : d_mesh(EquationValidation::require_non_null_mesh(std::move(mesh), "VariableDensityMomentumDriver")),
      d_scratch(d_mesh), d_component(d_mesh, "velocity_component"), d_candidate(d_mesh, "momentum_candidate"),
      d_geometry(*d_mesh)
{
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void VariableDensityMomentumDriver<Pack, MeshType>::refresh_geometry()
{
    d_geometry.refresh();
    d_solver.notify_operator_values_changed();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void VariableDensityMomentumDriver<Pack, MeshType>::assemble_counterflow(
    typename Pack::matrix_type& matrix, const typename equation_type::face_field_type& counterflow) const
{
    using local_ordinal_type = typename Pack::local_ordinal_type;
    const auto columns = matrix.getColMap();
    const auto overlap = d_mesh->overlap_cell_map();
    const auto& geometry = d_geometry.assembly_geometry();
    matrix.resumeFill();
    collective_detail::collective_local_validation(*d_mesh, "Variable-density momentum counterflow assembly",
        [&]
        {
            for (size_t c = 0; c < geometry.volumes.size(); ++c)
            {
                const auto row = static_cast<local_ordinal_type>(c);
                const auto diagonal = columns->getLocalElement(matrix.getRowMap()->getGlobalElement(row));
                for (size_t i = geometry.face_offsets[c]; i < geometry.face_offsets[c + 1]; ++i)
                {
                    const auto& face = geometry.faces[i];
                    if (!face.interior || face.other == row)
                        continue;
                    const auto rate = counterflow.local_value(face.face_lid);
                    if (!std::isfinite(rate) || rate < 0)
                        throw std::invalid_argument("Momentum counterflow requires a synchronized interior rate.");
                    if (rate == 0)
                        continue;
                    const auto other = columns->getLocalElement(overlap->getGlobalElement(face.other));
                    // The common directional rate contributes rate * (u_cell - u_other) to each row.
                    const std::array indices{diagonal, other};
                    const std::array values{rate, -rate};
                    if (matrix.sumIntoLocalValues(
                            row, Teuchos::arrayView(indices.data(), 2), Teuchos::arrayView(values.data(), 2)) != 2)
                        throw std::logic_error("Momentum counterflow requires both adjacent matrix columns.");
                }
            }
        });
    matrix.fillComplete(matrix.getDomainMap(), matrix.getRangeMap());
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
LinearSolveSummary VariableDensityMomentumDriver<Pack, MeshType>::advance(const equation_type& equation,
    const StepInputs& input, velocity_field_type& velocity, const LinearSolverOptions& linear)
{
    return advance_with_boundary_viscosity(equation, input, velocity, linear, nullptr);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
LinearSolveSummary VariableDensityMomentumDriver<Pack, MeshType>::advance_with_boundary_viscosity(
    const equation_type& equation, const StepInputs& input, velocity_field_type& velocity,
    const LinearSolverOptions& linear, const FVM::MeshBoundaryCache<Pack, MeshType>* boundary_dynamic_viscosity,
    bool diffusion_correction_in_force)
{
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using Factory = FVM::TransportSystemFactory<Pack, MeshType>;

    collective_detail::collective_local_validation(*d_mesh, "Variable-density momentum solve inputs",
        [&]
        {
            if (&equation.mesh() != d_mesh.get())
                throw std::invalid_argument("Variable-density momentum driver and equation meshes must match.");
            if (diffusion_correction_in_force && input.treatment != FVM::NonOrthogonalTreatment::Explicit)
                throw std::invalid_argument(
                    "A caller-supplied momentum diffusion correction requires Explicit treatment.");
            EquationValidation::require_mesh_match(*d_mesh, velocity, "VariableDensityMomentumDriver");
            BelosLinearSolver<Pack>::validate_options(linear);
        });
    collective_detail::require_uniform_value(*d_mesh, linear.max_iterations, "Momentum linear iteration limit");
    collective_detail::require_uniform_value(*d_mesh, linear.tolerance, "Momentum linear tolerance");
    collective_detail::require_uniform_value(*d_mesh, linear.absolute_tolerance, "Momentum absolute linear tolerance");
    collective_detail::require_uniform_value(*d_mesh, linear.verbosity, "Momentum linear verbosity");
    collective_detail::require_uniform_value(*d_mesh, int(linear.backend), "Momentum linear backend");
    collective_detail::require_uniform_value(*d_mesh, int(linear.preconditioner), "Momentum preconditioner");
    collective_detail::require_uniform_value(
        *d_mesh, int(linear.reuse_preconditioner), "Momentum preconditioner reuse");
    collective_detail::require_uniform_value(*d_mesh, linear.max_batch_width, "Momentum linear batch width");
    collective_detail::require_uniform_value(*d_mesh, int(linear.multi_rhs_policy), "Momentum multi-RHS policy");
    equation.prepare_step(input, d_scratch);
    d_geometry.refresh();
    d_candidate.owned_data().update(scalar_type{1}, input.old_velocity.owned_data(), scalar_type{});
    LinearSolveSummary summary;
    for (size_t axis = 0; axis < 3; ++axis)
    {
        auto component = equation.close_component(axis, input, d_scratch);
        component.boundary.coefficients = boundary_dynamic_viscosity;
        // Weighted scalar assembly collectively checks lagged-field presence. Explicit treatment
        // with an absent lagged field retains only the two-point diffusion in the matrix.
        if (diffusion_correction_in_force)
            component.options.correction.lagged_field = nullptr;
        d_component.owned_data().update(scalar_type{1}, component.terms.history.old_values.owned_data(), scalar_type{});
        // Component boundary types and diffusivity can change stencil columns. Assemble a fresh graph
        // for each axis and retain RHS storage and compatible Krylov workspace across solves.
        auto system = Factory::assemble(std::move(component.terms), std::move(component.boundary), component.options,
            {.geometry_cache = &d_geometry, .ale = component.ale, .cached_rhs = d_rhs});
        if (component.bidirectional_mass_flux)
            assemble_counterflow(*system.matrix, *component.bidirectional_mass_flux);

        d_rhs = system.rhs;
        d_solver.notify_operator_values_changed();
        const auto statistics =
            d_solver.solve_with_statistics(system.matrix, *system.rhs, d_component.owned_data(), linear);
        summary.add(statistics);
        if (!statistics.converged)
            throw std::runtime_error("Variable-density momentum failed its true-residual convergence gate.");
        collective_detail::collective_local_validation(*d_mesh, "Variable-density momentum candidate",
            [&]
            {
                for (size_t c = 0; c < d_mesh->num_owned_cells(); ++c)
                {
                    const auto cell = static_cast<local_ordinal_type>(c);
                    const auto value = d_component.value(cell);
                    if (!std::isfinite(value))
                        throw std::runtime_error("Variable-density momentum produced nonfinite velocity.");
                    auto u = d_candidate.value(cell);
                    u.component(axis) = value;
                    d_candidate.set_owned_value(cell, u);
                }
            });
    }
    d_candidate.sync_ghosts();
    velocity.owned_data().update(scalar_type{1}, d_candidate.owned_data(), scalar_type{});
    velocity.overlap_data().update(scalar_type{1}, d_candidate.overlap_data(), scalar_type{});
    return summary;
}
} // namespace SimpleFluid
