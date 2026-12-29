/** @file VariableDensityMomentumDriver.tcc
 * @brief Compiled solve path for conservative variable-density momentum.
 */
#pragma once

#include "solvers/VariableDensityMomentumDriver.hh"

#include "FVM/TransportSystemFactory.hh"
#include "FVM/details/FieldStoredTransportSystem.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/EquationValidation.hh"
#include "equations/details/LinearSolverOptionAgreement.hh"
#include "solvers/details/LowMachHeightTiming.hh"
#include "utils/DEBUG_MACROS.h"

#include <array>
#include <cmath>
#include <cstddef>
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
            const auto rates = counterflow.local_read_view();
            for (size_t c = 0; c < geometry.volumes.size(); ++c)
            {
                const auto row = static_cast<local_ordinal_type>(c);
                const auto diagonal = columns->getLocalElement(matrix.getRowMap()->getGlobalElement(row));
                for (size_t i = geometry.face_offsets[c]; i < geometry.face_offsets[c + 1]; ++i)
                {
                    const auto& face = geometry.faces[i];
                    if (!face.interior || face.other == row)
                        continue;
                    CHECK_BOUNDS(face.face_lid, 0, static_cast<std::ptrdiff_t>(rates.extent(0)));
                    const auto rate = rates(face.face_lid, 0);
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
    return solve_components(equation, input, velocity, linear, boundary_dynamic_viscosity,
        diffusion_correction_in_force, nullptr, 0, false);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
LinearSolveSummary VariableDensityMomentumDriver<Pack, MeshType>::solve_components(const equation_type& equation,
    const StepInputs& input, velocity_field_type& velocity, const LinearSolverOptions& linear,
    const FVM::MeshBoundaryCache<Pack, MeshType>* boundary_dynamic_viscosity, bool diffusion_correction_in_force,
    TwoPointGraph* retained, std::uint64_t layout, bool synchronized_history)
{
    using scalar_type = typename Pack::scalar_type;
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
    // Explicit correction has the same two-point graph for all axes. With
    // implicit diffusion an axis-dependent boundary can change its stencil.
    const bool common_graph =
        input.treatment == FVM::NonOrthogonalTreatment::Explicit || (!input.boundary && !input.boundary_value);
    const bool compatible = retained && !retained->matrix.is_null() && retained->layout == layout &&
                            retained->matrix->getRowMap().get() == d_mesh->owned_cell_map().get() &&
                            retained->matrix->getColMap().get() == d_mesh->overlap_cell_map().get();
    const auto controls = collective_detail::linear_controls(linear, linear.absolute_tolerance, linear.max_batch_width,
        linear.multi_rhs_policy, common_graph, compatible, synchronized_history);
    const bool uniform = collective_detail::uniform_controls(*d_mesh->owned_cell_map()->getComm(), controls);
    if (!uniform)
    {
        // Preserve the option-specific diagnostics before any force callback or solve.
        collective_detail::require_uniform_linear_options(*d_mesh, linear, "Momentum");
        collective_detail::require_uniform_batch_options(
            *d_mesh, linear, "Momentum linear batch width", "Momentum multi-RHS policy");
    }
    // All owners close x, y and z in this order. Weighted scalar
    // assembly samples the force callback only on the owning cells.
    using Mode = typename equation_type::ComponentMode;
    const auto mode = uniform && synchronized_history ? Mode::SynchronizedSequence : Mode::Sequence;
    equation.prepare_owned_inputs(input, d_scratch);
    d_geometry.refresh();
    // A boundary callback may be absent on an empty owner. Fall back
    // collectively whenever ranks differ on graph eligibility.
    const bool reuse = uniform && common_graph;
    // Move the plan out for the entire solve. An interrupted assembly
    // or counterflow update must never be reused by a retry.
    TwoPointGraph graph;
    if (retained)
    {
        if (reuse && compatible)
            graph = std::move(*retained);
        *retained = {};
    }
    LinearSolveSummary summary;
    for (size_t axis = 0; axis < 3; ++axis)
    {
        Reacting::height_timing_detail::Timer assembly(&Reacting::LowMachHeightTiming::momentum_assembly_seconds);
        auto component = equation.close_axis(axis, input, d_scratch, mode);
        component.boundary.coefficients = boundary_dynamic_viscosity;
        // Weighted scalar assembly collectively checks lagged-field presence. Explicit treatment
        // with an absent lagged field retains only the two-point diffusion in the matrix.
        if (diffusion_correction_in_force)
            component.options.correction.lagged_field = nullptr;
        d_component.owned_data().update(scalar_type{1}, component.terms.history.old_values.owned_data(), scalar_type{});
        // Every component gets a new right-hand side, current
        // coefficients and its own numeric setup.
        d_solver.notify_operator_values_changed();
        auto system = Factory::assemble(std::move(component.terms), std::move(component.boundary), component.options,
            {.cached_matrix = graph.matrix,
                .geometry_cache = &d_geometry,
                .ale = component.ale,
                .symbolic_plan = reuse ? &graph.plan : nullptr,
                .cached_rhs = d_rhs});
        if (reuse)
            graph.matrix = system.matrix;
        if (component.bidirectional_mass_flux)
            assemble_counterflow(*system.matrix, *component.bidirectional_mass_flux);

        assembly.stop();
        d_rhs = system.rhs;
        const auto statistics =
            d_solver.solve_with_statistics(system.matrix, *system.rhs, d_component.owned_data(), linear);
        summary.add(statistics);
        if (!statistics.converged)
            throw std::runtime_error("Variable-density momentum failed its true-residual convergence gate.");
        collective_detail::collective_local_validation(*d_mesh, "Variable-density momentum candidate",
            [&]
            {
                const auto component_values = d_component.owned_read_view();
                const auto candidate = d_candidate.owned_write_view();
                for (size_t c = 0; c < d_mesh->num_owned_cells(); ++c)
                {
                    const auto value = component_values(c, 0);
                    if (!std::isfinite(value))
                        throw std::runtime_error("Variable-density momentum produced nonfinite velocity.");
                    candidate(c, axis) = value;
                }
            });
    }
    d_candidate.sync_ghosts();
    velocity.owned_data().update(scalar_type{1}, d_candidate.owned_data(), scalar_type{});
    velocity.overlap_data().update(scalar_type{1}, d_candidate.overlap_data(), scalar_type{});
    if (retained && reuse)
    {
        graph.layout = layout;
        *retained = std::move(graph);
    }
    return summary;
}
} // namespace SimpleFluid
