#include "solvers/MomentumSolveDriver.hh"

#include "FVM/TransportSystemFactory.hh"
#include "equations/EquationValidation.hh"

#include <algorithm>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
MomentumAssemblyWorkspace<Pack, MeshType>::MomentumAssemblyWorkspace(SP<const MeshType> mesh)
    : d_mesh(EquationValidation::require_non_null_mesh(std::move(mesh), "MomentumAssemblyWorkspace"))
{
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void MomentumAssemblyWorkspace<Pack, MeshType>::discard_graphs()
{
    d_normalized_graph = {};
    d_physical_graph = {};
    d_coupled_numeric_lease.reset();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void MomentumAssemblyWorkspace<Pack, MeshType>::prepare_assembly(
    const typename equation_type::geometry_cache_type& geometry, const velocity_field_type* correction)
{
    geometry.require_mesh(*d_mesh);
    if (correction != nullptr)
    {
        EquationValidation::require_mesh_match(*d_mesh, *correction, "MomentumAssemblyWorkspace");
    }
    int protected_generation = 0;
    if (d_coupled_numeric_lease)
    {
        // After clearing a coupled cache, only ranks with a retained operator may still hold this lease.
        const auto lease = d_coupled_numeric_lease->lock();
        const int local_protected = lease && lease->protected_generation;
        Teuchos::reduceAll(
            *d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_protected, &protected_generation);
    }
    if (d_geometry_epoch != geometry.geometry_epoch() || protected_generation)
    {
        discard_graphs();
        d_geometry_epoch = geometry.geometry_epoch();
    }
    d_coupled_numeric_lease.reset();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto MomentumAssemblyWorkspace<Pack, MeshType>::assemble(
    const typename equation_type::ClosedNormalizedStep& step, const velocity_field_type* correction) -> system_type
{
    prepare_assembly(step.geometry, correction);
    auto options = step.assembly_options;
    options.correction.lagged_field = correction;
    const bool needs_wide_graph = options.correction.treatment != FVM::NonOrthogonalTreatment::Explicit;
    auto& graph = d_normalized_graph;
    if (needs_wide_graph && !graph.supports_non_orthogonal_correction)
    {
        graph = {};
    }

    using Factory = FVM::TransportSystemFactory<Pack, MeshType>;
    try
    {
        auto system = Factory::assemble(step.terms, step.boundary, options,
            typename Factory::VectorContext{graph.matrix, &step.geometry, step.ale});
        graph.matrix = system.matrix;
        graph.supports_non_orthogonal_correction |= needs_wide_graph && step.terms.coefficients.diffusivity > 0;
        return system;
    }
    catch (...)
    {
        // A failed resumed fill leaves the cached matrix unusable for the next assembly.
        graph = {};
        throw;
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto MomentumAssemblyWorkspace<Pack, MeshType>::assemble(
    const typename equation_type::ClosedPhysicalStep& step, const velocity_field_type* correction) -> system_type
{
    prepare_assembly(step.geometry, correction);
    auto options = step.assembly_options;
    options.correction.lagged_field = correction;
    const bool needs_wide_graph = options.correction.treatment != FVM::NonOrthogonalTreatment::Explicit;

    const auto values = step.terms.material.dynamic_viscosity.local_read_view();
    int local_positive = 1;
    for (size_t local = 0; local < d_mesh->num_local_cells(); ++local)
    {
        local_positive &= values(static_cast<typename Pack::local_ordinal_type>(local), 0) > 0;
    }
    int globally_positive = 0;
    Teuchos::reduceAll(
        *d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MIN, 1, &local_positive, &globally_positive);
    auto& graph = d_physical_graph;
    if (needs_wide_graph && !graph.supports_non_orthogonal_correction)
    {
        graph = {};
    }

    if (!d_stress_gradients)
    {
        d_stress_gradients.emplace(d_mesh, "momentum_transpose_stress_gradients");
    }
    using Factory = FVM::TransportSystemFactory<Pack, MeshType>;
    try
    {
        auto system = Factory::assemble(step.terms, step.boundary, options,
            typename Factory::MomentumContext{graph.matrix, &step.geometry, step.ale, &*d_stress_gradients});
        graph.matrix = system.matrix;
        graph.supports_non_orthogonal_correction |= needs_wide_graph && globally_positive;
        return system;
    }
    catch (...)
    {
        graph = {};
        throw;
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
MomentumSolveDriver<Pack, MeshType>::MomentumSolveDriver(SP<const MeshType> mesh)
    : d_mesh(std::move(mesh)), d_assembly(d_mesh), d_candidate_velocity(d_mesh, "momentum_velocity_candidate", false)
{
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto MomentumSolveDriver<Pack, MeshType>::advance(const equation_type& equation,
    const typename equation_type::NormalizedInputs& inputs, velocity_field_type& velocity,
    const LinearSolverOptions& options) -> LinearSolveSummary
{
    return advance_impl(equation, inputs, velocity, options);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto MomentumSolveDriver<Pack, MeshType>::advance(const equation_type& equation,
    const typename equation_type::PhysicalInputs& inputs, velocity_field_type& velocity,
    const LinearSolverOptions& options) -> LinearSolveSummary
{
    return advance_impl(equation, inputs, velocity, options);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto MomentumSolveDriver<Pack, MeshType>::advance(const boussinesq_equation_type& equation,
    const typename boussinesq_equation_type::NormalizedInputs& inputs, velocity_field_type& velocity,
    const LinearSolverOptions& options) -> LinearSolveSummary
{
    return advance_impl(equation, inputs, velocity, options);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto MomentumSolveDriver<Pack, MeshType>::advance(const boussinesq_equation_type& equation,
    const typename boussinesq_equation_type::PhysicalInputs& inputs, velocity_field_type& velocity,
    const LinearSolverOptions& options) -> LinearSolveSummary
{
    return advance_impl(equation, inputs, velocity, options);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
template<class Equation, class Inputs>
auto MomentumSolveDriver<Pack, MeshType>::advance_impl(const Equation& equation, const Inputs& inputs,
    velocity_field_type& velocity, const LinearSolverOptions& options) -> LinearSolveSummary
{
    using scalar_type = typename Pack::scalar_type;
    EquationValidation::require_mesh_match(*d_mesh, velocity, "MomentumSolveDriver");
    const auto summary = [&]
    {
        if constexpr (std::is_same_v<Inputs, typename Equation::PhysicalInputs>)
        {
            return solve_closed(equation, equation.close_physical(inputs), options);
        }
        else
        {
            return solve_closed(equation, equation.close_normalized(inputs), options);
        }
    }();
    velocity.owned_data().update(scalar_type{1}, d_candidate_velocity.owned_data(), scalar_type{0});
    d_mesh->sync_periodic_boundaries(velocity);
    return summary;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
template<class Step>
auto MomentumSolveDriver<Pack, MeshType>::solve_closed(
    const equation_type& equation, const Step& step, const LinearSolverOptions& options) -> LinearSolveSummary
{
    using scalar_type = typename Pack::scalar_type;
    step.geometry.require_mesh(*d_mesh);
    if (d_solve_geometry_epoch != step.geometry.geometry_epoch())
    {
        d_linear_solver.reset();
        d_solve_geometry_epoch = step.geometry.geometry_epoch();
    }

    // The old state is the warm start even when it aliases the output.
    auto& candidate = d_candidate_velocity;
    candidate.owned_data().update(scalar_type{1}, step.terms.history.old_values.owned_data(), scalar_type{0});

    LinearSolveSummary summary;
    const size_t sweeps = step.assembly_options.correction.treatment == FVM::NonOrthogonalTreatment::Implicit
                              ? 1
                              : 1 + static_cast<size_t>(step.non_orthogonal_correctors);
    for (size_t sweep = 0; sweep < sweeps; ++sweep)
    {
        if (sweep > 0)
        {
            d_mesh->sync_periodic_boundaries(candidate);
        }
        const auto system = d_assembly.assemble(step, sweep == 0 ? nullptr : &candidate);
        // Both assembly paths rewrite operator values even when reusing the graph.
        d_linear_solver.notify_operator_values_changed();

        if constexpr (std::is_same_v<Step, typename equation_type::ClosedNormalizedStep>)
        {
            Teuchos::Array<scalar_type> rhs_norms(velocity_field_type::num_components);
            system.rhs->norm2(rhs_norms());
            if (std::none_of(rhs_norms.begin(), rhs_norms.end(), [](scalar_type norm) { return norm > scalar_type{}; }))
            {
                candidate.owned_data().putScalar(0.0);
                continue;
            }
        }

        Teuchos::RCP<const typename Pack::matrix_type> matrix = system.matrix;
        const auto statistics =
            d_linear_solver.solve_with_statistics(matrix, *system.rhs, candidate.owned_data(), options);
        summary.add(statistics);
        if (!statistics.converged)
        {
            if constexpr (std::is_same_v<Step, typename equation_type::ClosedNormalizedStep>)
            {
                throw RetryableMomentumNonconvergence(
                    "IncompressibleMomentumEquation velocity transport solve did not converge.");
            }
            else
            {
                throw RetryableMomentumNonconvergence(
                    "IncompressibleMomentumEquation physical transport solve did not converge.");
            }
        }
        equation.validate_candidate(candidate);
    }
    return summary;
}

} // namespace SimpleFluid
