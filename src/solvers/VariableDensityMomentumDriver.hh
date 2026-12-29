/** @file VariableDensityMomentumDriver.hh
 * @brief Persistent solve state for conservative density-weighted momentum.
 */
#pragma once

#include "FVM/TransportSystem.hh"
#include "equations/VariableDensityMomentumEquation.hh"
#include "solvers/BelosLinearSolver.hh"
#include "utils/export_helper.hh"
#include <cstdint>

namespace SimpleFluid
{
namespace Reacting
{
class LowMachMixtureSolver;
}

template<TpetraTypePack Pack = DefaultTpetraTypes, SimpleFluid::MeshType MeshType = MeshHandle<Pack>>
class SIMPLEFLUID_SOLVERS_EXPORT VariableDensityMomentumDriver
{
public:
    using equation_type = VariableDensityMomentumEquation<Pack, MeshType>;
    using StepInputs = typename equation_type::StepInputs;
    using velocity_field_type = typename equation_type::velocity_field_type;

    explicit VariableDensityMomentumDriver(SP<const MeshType> mesh);
    void refresh_geometry();

    /** Solve all three components collectively and publish a synchronized velocity on success. */
    LinearSolveSummary advance(const equation_type& equation, const StepInputs& input, velocity_field_type& velocity,
        const LinearSolverOptions& linear = {});
    /** Supply dynamic viscosity on selected boundary patches with owner-cell fallback.
     * A caller supplying its own deferred diffusion through force must select Explicit treatment.
     */
    SIMPLEFLUID_SOLVERS_LOCAL LinearSolveSummary advance_with_boundary_viscosity(const equation_type& equation,
        const StepInputs& input, velocity_field_type& velocity, const LinearSolverOptions& linear,
        const FVM::MeshBoundaryCache<Pack, MeshType>* boundary_dynamic_viscosity,
        bool diffusion_correction_in_force = false);

private:
    friend class Reacting::LowMachMixtureSolver;

    // The owning solver may retain the graph only if the sparsity is
    // two-point for every call using this workspace.
    struct SIMPLEFLUID_SOLVERS_LOCAL TwoPointGraph
    {
        Teuchos::RCP<typename Pack::matrix_type> matrix;
        FVM::detail::StoredTransportSymbolicPlan<Pack> plan;
        std::uint64_t layout = 0;
    };
    SIMPLEFLUID_SOLVERS_LOCAL LinearSolveSummary solve_components(const equation_type& equation,
        const StepInputs& input, velocity_field_type& velocity, const LinearSolverOptions& linear,
        const FVM::MeshBoundaryCache<Pack, MeshType>* boundary_dynamic_viscosity, bool diffusion_correction_in_force,
        TwoPointGraph* retained, std::uint64_t layout, bool synchronized_history);

    SIMPLEFLUID_LOCAL void assemble_counterflow(
        typename Pack::matrix_type& matrix, const typename equation_type::face_field_type& counterflow) const;

    SP<const MeshType> d_mesh;
    typename equation_type::ComponentScratch d_scratch;
    typename equation_type::field_type d_component;
    velocity_field_type d_candidate;
    FVM::TransportGeometryCache<MeshType> d_geometry;
    Teuchos::RCP<typename Pack::vector_type> d_rhs;
    BelosLinearSolver<Pack> d_solver;
};
} // namespace SimpleFluid
