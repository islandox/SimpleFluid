/**
 * @file MomentumSolveDriver.hh
 * @brief Momentum assembly workspace and persistent segregated solve.
 */
#pragma once

#include "FVM/NumericAssemblyLease.hh"
#include "equations/BoussinesqMomentumEquation.hh"
#include "equations/IncompressibleMomentumEquation.hh"
#include "solvers/BelosLinearSolver.hh"
#include "solvers/MomentumSolveException.hh"

#include <cstdint>
#include <memory>
#include <optional>

namespace SimpleFluid
{

namespace detail
{
template<TpetraTypePack Pack> struct MomentumSolveDriverTestAccess;
}

/** Writable assembly storage shared by the segregated and coupled momentum paths. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType = MeshHandle<Pack>>
class SIMPLEFLUID_SOLVERS_EXPORT MomentumAssemblyWorkspace
{
public:
    using equation_type = IncompressibleMomentumEquation<Pack, MeshType>;
    using system_type = typename equation_type::system_type;
    using velocity_field_type = typename equation_type::velocity_field_type;

    explicit MomentumAssemblyWorkspace(SP<const MeshType> mesh);

    system_type assemble(
        const typename equation_type::ClosedNormalizedStep& step, const velocity_field_type* correction = nullptr);
    system_type assemble(
        const typename equation_type::ClosedPhysicalStep& step, const velocity_field_type* correction = nullptr);

    /** Keep retained coupled operators independent of the next writable generation. */
    void protect_numeric_generation(const std::shared_ptr<FVM::NumericAssemblyLease>& lease)
    {
        d_coupled_numeric_lease = lease;
    }

private:
    struct Graph
    {
        Teuchos::RCP<typename Pack::matrix_type> matrix;
        bool supports_non_orthogonal_correction = false;
    };

    SIMPLEFLUID_SOLVERS_LOCAL void prepare_assembly(
        const typename equation_type::geometry_cache_type& geometry, const velocity_field_type* correction);
    SIMPLEFLUID_SOLVERS_LOCAL void discard_graphs();

    SP<const MeshType> d_mesh;
    std::optional<std::uint64_t> d_geometry_epoch;
    std::optional<std::weak_ptr<FVM::NumericAssemblyLease>> d_coupled_numeric_lease;
    Graph d_normalized_graph;
    Graph d_physical_graph;
    std::optional<typename equation_type::field_traits::tensor_cell_type> d_stress_gradients;
};

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType = MeshHandle<Pack>>
class SIMPLEFLUID_SOLVERS_EXPORT MomentumSolveDriver
{
public:
    using equation_type = IncompressibleMomentumEquation<Pack, MeshType>;
    using boussinesq_equation_type = BoussinesqMomentumEquation<Pack, MeshType>;
    using velocity_field_type = typename equation_type::velocity_field_type;

    explicit MomentumSolveDriver(SP<const MeshType> mesh);

    MomentumAssemblyWorkspace<Pack, MeshType>& assembly_workspace() noexcept { return d_assembly; }

    LinearSolveSummary advance(const equation_type& equation, const typename equation_type::NormalizedInputs& inputs,
        velocity_field_type& velocity, const LinearSolverOptions& options = {});
    LinearSolveSummary advance(const equation_type& equation, const typename equation_type::PhysicalInputs& inputs,
        velocity_field_type& velocity, const LinearSolverOptions& options = {});
    LinearSolveSummary advance(const boussinesq_equation_type& equation,
        const typename boussinesq_equation_type::NormalizedInputs& inputs, velocity_field_type& velocity,
        const LinearSolverOptions& options = {});
    LinearSolveSummary advance(const boussinesq_equation_type& equation,
        const typename boussinesq_equation_type::PhysicalInputs& inputs, velocity_field_type& velocity,
        const LinearSolverOptions& options = {});

private:
    friend struct detail::MomentumSolveDriverTestAccess<Pack>;

    template<class Equation, class Inputs>
    SIMPLEFLUID_SOLVERS_LOCAL LinearSolveSummary advance_impl(const Equation& equation, const Inputs& inputs,
        velocity_field_type& velocity, const LinearSolverOptions& options);

    template<class Step>
    SIMPLEFLUID_SOLVERS_LOCAL LinearSolveSummary solve_closed(
        const equation_type& equation, const Step& step, const LinearSolverOptions& options);

    SP<const MeshType> d_mesh;
    MomentumAssemblyWorkspace<Pack, MeshType> d_assembly;
    velocity_field_type d_candidate_velocity;
    BelosLinearSolver<Pack> d_linear_solver;
    std::optional<std::uint64_t> d_solve_geometry_epoch;
};

extern template class MomentumAssemblyWorkspace<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;
extern template class MomentumSolveDriver<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;

} // namespace SimpleFluid
