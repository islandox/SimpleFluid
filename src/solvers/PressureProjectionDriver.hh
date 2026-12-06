/**
 * @file PressureProjectionDriver.hh
 * @brief Persistent incompressible pressure-projection solver.
 */
#pragma once

#include "equations/PressureProjectionEquation.hh"
#include "solvers/BelosLinearSolver.hh"

namespace SimpleFluid
{

enum class PressureProjectionMethod
{
    Anderson,
    FullOperator,
    AssembledFullOperator
};

namespace detail
{
template<TpetraTypePack Pack> struct PressureProjectionDriverTestAccess;
}

/** Select the default pressure MueLu preconditioner. */
inline LinearSolverOptions pressure_projection_linear_solver_options()
{
    LinearSolverOptions options;
    options.preconditioner = LinearPreconditioner::MueLu;
    return options;
}

/** Solve and publish a pressure correction with reusable linear algebra. */
template<TpetraTypePack Pack = DefaultTpetraTypes, SimpleFluid::MeshType MeshType = MeshHandle<Pack>>
class SIMPLEFLUID_SOLVERS_EXPORT PressureProjectionDriver
{
public:
    using equation_type = PressureProjectionEquation<Pack, MeshType>;
    using mesh_type = MeshType;
    using field_type = typename equation_type::field_type;
    using velocity_field_type = typename equation_type::velocity_field_type;
    using face_flux_field_type = typename equation_type::face_flux_field_type;
    using velocity_boundary_cache_type = typename equation_type::velocity_boundary_cache_type;
    using map_type = typename Pack::map_type;
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using source_type = typename equation_type::source_type;
    using continuity_target_type = typename equation_type::continuity_target_type;
    using continuity_residual_type = typename equation_type::continuity_residual_type;

    struct ProjectionResult
    {
        scalar_type pressure_correction = {}; ///< L2 norm of the Pa update.
        scalar_type continuity = {};          ///< L2 continuity residual after projection.
        LinearSolveStatistics linear_solve;
        continuity_residual_type continuity_residuals;
    };

    explicit PressureProjectionDriver(
        SP<const mesh_type> mesh, LinearSolverOptions linear_options = pressure_projection_linear_solver_options());

    /** Select pressure algebra; CG also applies a symmetry-preserving zero gauge. */
    void set_linear_solver_options(LinearSolverOptions options);

    const LinearSolverOptions& linear_solver_options() const noexcept;

    /** Select the corrected pressure solve collectively on all mesh ranks. */
    void set_projection_method(const equation_type& equation, PressureProjectionMethod method);

    PressureProjectionMethod projection_method() const noexcept { return d_projection_method; }

    void rebuild_matrix(const equation_type& equation) const;

    /** Refresh geometry, retaining compatible graphs; assembled ILUT is refactored on reassembly. */
    void refresh_geometry(const equation_type& equation);

    /** Reset a pressure field to zero and synchronize its overlap values. */
    void solve(field_type& pressure);

    ProjectionResult project(const equation_type& equation, field_type& pressure, scalar_type time_step,
        scalar_type reference_density, const velocity_boundary_cache_type& velocity_boundary_cache,
        velocity_field_type& velocity);

    /** Project to the named integrated volume-continuity target [m^3/s]. */
    ProjectionResult project(const equation_type& equation, field_type& pressure, scalar_type time_step,
        scalar_type reference_density, const velocity_boundary_cache_type& velocity_boundary_cache,
        velocity_field_type& velocity, const continuity_target_type& continuity_target);

    /**
     * @brief Project velocity while accumulating a physical pressure field.
     *
     * The predictor face flux is reconstructed from @p pressure before the
     * homogeneous correction is solved.  On return, @p pressure includes the
     * correction stored in @p pressure_correction, and
     * corrected_face_fluxes() is consistent with both updated fields.
     *
     * @param[in,out] pressure Accumulated physical gauge pressure in Pa.
     * @param[out] pressure_correction Physical pressure correction in Pa.
     * @param time_step Positive time-step size.
     * @param reference_density Positive pressure-normalization density.
     * @param velocity_boundary_cache Cached velocity boundary conditions.
     * @param[in,out] velocity Pressure-corrected cell velocity.
     * @return Correction, continuity, and linear-solve statistics.
     */
    ProjectionResult project(const equation_type& equation, field_type& pressure, field_type& pressure_correction,
        scalar_type time_step, scalar_type reference_density,
        const velocity_boundary_cache_type& velocity_boundary_cache, velocity_field_type& velocity);

    /** Accumulated-pressure projection to an integrated cell target [m^3/s]. */
    ProjectionResult project(const equation_type& equation, field_type& pressure, field_type& pressure_correction,
        scalar_type time_step, scalar_type reference_density,
        const velocity_boundary_cache_type& velocity_boundary_cache, velocity_field_type& velocity,
        const continuity_target_type& continuity_target);

    ProjectionResult project(const equation_type& equation, field_type& pressure, scalar_type time_step,
        scalar_type reference_density, const velocity_boundary_cache_type& velocity_boundary_cache,
        velocity_field_type& velocity, const source_type& right_hand_source);

    /**
     * @brief Return the total-pressure-consistent flux from the latest project().
     *
     * The reference remains valid until the next successful project() call or driver
     * destruction.
     */
    const face_flux_field_type& corrected_face_fluxes() const noexcept { return d_cached_face_fluxes; }

private:
    friend struct detail::PressureProjectionDriverTestAccess<Pack>;
    friend class FluidSolver<Pack>;

    /**
     * @brief Project using the final face flux cached by the preceding
     *        accumulated-pressure projection as this predictor.
     *
     * This is restricted to FluidSolver's adjacent PISO correctors: pressure
     * and velocity must be unchanged since the preceding project() returned.
     */
    ProjectionResult project_reusing_cached_predictor(const equation_type& equation, field_type& pressure,
        field_type& pressure_correction, scalar_type time_step, scalar_type reference_density,
        const velocity_boundary_cache_type& velocity_boundary_cache, velocity_field_type& velocity);

    /** Reuse an adjacent predictor only for the same target generation. */
    ProjectionResult project_reusing_cached_predictor(const equation_type& equation, field_type& pressure,
        field_type& pressure_correction, scalar_type time_step, scalar_type reference_density,
        const velocity_boundary_cache_type& velocity_boundary_cache, velocity_field_type& velocity,
        const continuity_target_type& continuity_target);

    SIMPLEFLUID_SOLVERS_LOCAL
    ProjectionResult project_impl(const equation_type& equation, field_type& pressure_correction, scalar_type time_step,
        scalar_type reference_density, const velocity_boundary_cache_type& velocity_boundary_cache,
        velocity_field_type& velocity, const continuity_target_type& continuity_target,
        field_type* accumulated_pressure, bool reuse_cached_predictor_flux = false,
        bool enforce_global_compatibility = true);

    SIMPLEFLUID_SOLVERS_LOCAL
    void validate_projection_policy(
        const equation_type& equation, PressureProjectionMethod method, const LinearSolverOptions& options) const;

    SIMPLEFLUID_SOLVERS_LOCAL
    void update_matrix(const equation_type& equation, bool allow_graph_reuse) const;

    SIMPLEFLUID_SOLVERS_LOCAL void invalidate_predictor() const noexcept { d_cached_predictor_flux_valid = false; }

    SP<const mesh_type> d_mesh;
    LinearSolverOptions d_linear_options;
    PressureProjectionMethod d_projection_method = PressureProjectionMethod::Anderson;
    mutable typename equation_type::gauge_type d_pressure_gauge_gid;
    face_flux_field_type d_cached_face_fluxes;
    face_flux_field_type d_flux_candidate;
    field_type d_correction_candidate;
    field_type d_pressure_candidate;
    velocity_field_type d_velocity_candidate;
    mutable Teuchos::RCP<typename Pack::matrix_type> d_cached_pressure_matrix;
    mutable Teuchos::RCP<typename Pack::matrix_type> d_symmetric_preconditioning_matrix;
    Teuchos::RCP<typename Pack::matrix_type> d_assembled_matrix;
    Teuchos::RCP<const map_type> d_pressure_channel_map;
    Teuchos::RCP<const typename Pack::import_type> d_pressure_face_import;
    std::size_t d_assembled_value_builds = 0;
    std::size_t d_assembled_graph_builds = 0;
    bool d_assembled_physical_gradient = false;
    mutable bool d_assembled_values_stale = true;
    mutable bool d_assembled_graph_stale = true;
    mutable Teuchos::RCP<typename Pack::vector_type> d_cached_rhs;
    Teuchos::RCP<typename Pack::vector_type> d_non_orthogonal_base_rhs;
    Teuchos::RCP<typename Pack::vector_type> d_non_orthogonal_residual;
    mutable bool d_matrix_values_stale = true;
    mutable std::optional<std::uint64_t> d_matrix_geometry_epoch;
    mutable BoundaryConditionMap d_matrix_boundary_conditions;
    BoundaryConditionMap d_assembled_gradient_boundary_conditions;
    real_t d_rhs_norm_reference = {};
    mutable bool d_cached_predictor_flux_valid = false;
    std::size_t d_cached_predictor_flux_reuse_count = 0;
    const equation_type* d_cached_predictor_equation = nullptr;
    const field_type* d_cached_predictor_pressure = nullptr;
    const velocity_field_type* d_cached_predictor_velocity = nullptr;
    std::optional<velocity_boundary_cache_type> d_cached_predictor_boundary_cache;
    std::uint64_t d_cached_target_generation = 0;
    std::uint64_t d_cached_target_geometry_epoch = 0;
    scalar_type d_cached_predictor_time_step = {};
    scalar_type d_cached_predictor_reference_density = {};
    FVM::CellGradientScheme d_cached_predictor_gradient_scheme = FVM::CellGradientScheme::LeastSquares;
    std::uint64_t d_cached_fixed_boundary_flux_generation = 0;
    std::uint64_t d_cached_fixed_boundary_flux_revision = 0;
    bool d_cached_explicit_target = false;
    mutable BelosLinearSolver<Pack> d_linear_solver;
};

extern template class PressureProjectionDriver<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;

} // namespace SimpleFluid
