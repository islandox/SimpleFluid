/** @file TemperatureSolveDriver.hh
 * @brief Persistent finite-volume temperature assembly and solve workspace.
 */
#pragma once

#include "equations/TemperatureDiffusionEquation.hh"
#include "solvers/BelosLinearSolver.hh"

#include <cstdint>
namespace SimpleFluid
{

namespace FVM::detail
{
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType> class SIMPLEFLUID_LOCAL PrescribedFluxResponsePlan;
}

namespace detail
{
template<TpetraTypePack Pack> struct TemperatureSolveDriverTestAccess;
}
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType> class SolidHeatSolveDriver;

/** Owns scalar and physical assembly storage, prepared execution state and the linear solver. */
template<TpetraTypePack Pack = DefaultTpetraTypes, SimpleFluid::MeshType MeshType = MeshHandle<Pack>>
class SIMPLEFLUID_SOLVERS_EXPORT TemperatureSolveDriver
{
public:
    using equation_type = TemperatureDiffusionEquation<Pack, MeshType>;
    using mesh_type = MeshType;
    using field_type = typename equation_type::field_type;
    using face_flux_field_type = typename equation_type::face_flux_field_type;
    using material_type = typename equation_type::material_type;
    using boundary_cache_type = typename equation_type::boundary_cache_type;
    using scalar_type = typename equation_type::scalar_type;
    using local_ordinal_type = typename equation_type::local_ordinal_type;
    using source_type = typename equation_type::source_type;

    explicit TemperatureSolveDriver(SP<const mesh_type> mesh);

    // Copy the frozen request while allocating independent solve state on demand.
    TemperatureSolveDriver(const TemperatureSolveDriver& other);
    TemperatureSolveDriver& operator=(const TemperatureSolveDriver&) = delete;

    LinearSolveStatistics advance(const equation_type& equation, const typename equation_type::PhysicalInput& input,
        field_type& temperature, const LinearSolverOptions& options = {}) const;

    void prepare(const equation_type& equation, typename equation_type::PreparedPhysicalStep prepared);
    FVM::TransportSystem<Pack> assemble_steady_physical(const equation_type& equation, const field_type& temperature,
        const face_flux_field_type& flux, scalar_type time_step, const material_type& material,
        const source_type& source, FVM::NonOrthogonalTreatment treatment, const field_type* conductivity = nullptr,
        const boundary_cache_type* boundary_conductivity = nullptr,
        FVM::FaceCoefficientInterpolation interpolation = FVM::FaceCoefficientInterpolation::Harmonic,
        const field_type* transport_density = nullptr) const;

    LinearSolveStatistics advance_semi_implicit(const equation_type& equation, const field_type& old_temperature,
        const face_flux_field_type& face_fluxes, scalar_type time_step, scalar_type thermal_diffusivity,
        field_type& temperature, const LinearSolverOptions& linear_options = {}) const;

    LinearSolveStatistics advance_semi_implicit(const equation_type& equation, const field_type& old_temperature,
        const face_flux_field_type& face_fluxes, scalar_type time_step, scalar_type thermal_diffusivity,
        field_type& temperature, const source_type& right_hand_source,
        const LinearSolverOptions& linear_options = {}) const;

    /** @brief Advance with an explicitly selected non-orthogonal treatment. */
    LinearSolveStatistics advance_semi_implicit(const equation_type& equation, const field_type& old_temperature,
        const face_flux_field_type& face_fluxes, scalar_type time_step, scalar_type thermal_diffusivity,
        field_type& temperature, FVM::NonOrthogonalTreatment treatment,
        const LinearSolverOptions& linear_options = {}) const;

    /** @brief Advance sourced transport with selectable non-orthogonal diffusion. */
    LinearSolveStatistics advance_semi_implicit(const equation_type& equation, const field_type& old_temperature,
        const face_flux_field_type& face_fluxes, scalar_type time_step, scalar_type thermal_diffusivity,
        field_type& temperature, const source_type& right_hand_source, FVM::NonOrthogonalTreatment treatment,
        const LinearSolverOptions& linear_options = {}) const;

    /**
     * @brief Advance conservative temperature with rho-cp storage,
     *        conductivity diffusion, and volumetric power density.
     */
    LinearSolveStatistics advance_physical(const equation_type& equation, const field_type& old_temperature,
        const face_flux_field_type& face_fluxes, scalar_type time_step, const material_type& material,
        field_type& temperature, const source_type& power_density, FVM::NonOrthogonalTreatment treatment,
        const LinearSolverOptions& linear_options = {}, const field_type* thermal_conductivity_override = nullptr,
        const boundary_cache_type* boundary_thermal_conductivity = nullptr,
        FVM::FaceCoefficientInterpolation coefficient_interpolation =
            FVM::FaceCoefficientInterpolation::Harmonic) const;

    LinearSolveStatistics advance_physical(const equation_type& equation, const field_type& old_temperature,
        const face_flux_field_type& face_fluxes, scalar_type time_step, const material_type& material,
        field_type& temperature, const source_type& power_density, FVM::NonOrthogonalTreatment treatment,
        const LinearSolverOptions& linear_options, const field_type* thermal_conductivity_override,
        const boundary_cache_type* boundary_thermal_conductivity,
        FVM::FaceCoefficientInterpolation coefficient_interpolation, const FVM::ALEControlVolumeState* ale,
        const field_type* old_density, const field_type* old_specific_heat_capacity,
        const field_type* transport_density_override) const;

    /** Freeze a fixed-grid physical conduction session. Coefficients and old-time
     * temperature are copied. Boundary affine values may change; support, types,
     * Robin coefficients and geometry must remain fixed until preparing again.
     * The first prepared evaluation assembles the operator lazily.
     */
    void prepare_physical_advance(const equation_type& equation, const field_type& old_temperature,
        const face_flux_field_type& face_fluxes, scalar_type time_step, const material_type& material,
        FVM::NonOrthogonalTreatment treatment = FVM::NonOrthogonalTreatment::Implicit,
        const field_type* thermal_conductivity_override = nullptr,
        const boundary_cache_type* boundary_thermal_conductivity = nullptr,
        FVM::FaceCoefficientInterpolation coefficient_interpolation = FVM::FaceCoefficientInterpolation::Harmonic);

    LinearSolveStatistics advance_prepared(const equation_type& equation, field_type& temperature,
        const source_type& power_density = {}, const field_type* initial_guess = nullptr,
        const LinearSolverOptions& linear_options = {}) const;

    /** Refresh the complete prepared RHS without solving; the first call
     * assembles the prepared operator. Boundary responses require that assembly.
     */
    Teuchos::RCP<const typename Pack::vector_type> prepared_rhs(
        const equation_type& equation, const source_type& power_density = {}) const;
    /** Collective homogeneous RHS response to outward heat-flux increments
     * (power per area) on existing prescribed-flux support. Geometry, material
     * coefficients and boundary types stay frozen for the prepared session.
     * Native meshes reuse a boundary response plan, including nonorthogonal
     * gradient terms; each returned vector is an independent snapshot.
     */
    Teuchos::RCP<const typename Pack::vector_type> prepared_boundary_response(
        const equation_type& equation, const boundary_cache_type& flux_increment) const;
    Teuchos::RCP<const typename Pack::matrix_type> prepared_operator(const equation_type& equation) const;

private:
    friend struct detail::TemperatureSolveDriverTestAccess<Pack>;
    friend class SolidHeatSolveDriver<Pack, MeshType>;

    struct Workspace
    {
        Teuchos::RCP<typename Pack::matrix_type> matrix;
        bool supports_non_orthogonal_correction = false;
    };
    using BoundarySignature = std::vector<std::pair<BoundaryConditionType, scalar_type>>;

    SIMPLEFLUID_SOLVERS_LOCAL void bind(const equation_type& equation) const;
    SIMPLEFLUID_SOLVERS_LOCAL void require_equation(const equation_type& equation) const;
    SIMPLEFLUID_SOLVERS_LOCAL void validate_preparation_equation(const equation_type& equation) const;
    SIMPLEFLUID_SOLVERS_LOCAL void require_prepared(const equation_type& equation) const;
    SIMPLEFLUID_SOLVERS_LOCAL void reset_prepared_operator() const;
    SIMPLEFLUID_SOLVERS_LOCAL bool prepared_operator_current() const noexcept
    {
        return d_prepared_generation == d_physical_generation && !d_physical.matrix.is_null();
    }

    SIMPLEFLUID_SOLVERS_LOCAL LinearSolveStatistics advance_semi_implicit_impl(const equation_type& equation,
        const typename equation_type::ScalarInput& input, field_type& temperature,
        const LinearSolverOptions& options) const;
    SIMPLEFLUID_SOLVERS_LOCAL FVM::TransportSystem<Pack> assemble_physical(const equation_type& equation,
        typename equation_type::ClosedPhysicalStep& step, const FVM::ALEControlVolumeState* ale,
        bool refresh_rhs_only) const;
    SIMPLEFLUID_SOLVERS_LOCAL FVM::TransportSystem<Pack> evaluate_prepared(
        const equation_type& equation, const source_type& source) const;
    SIMPLEFLUID_SOLVERS_LOCAL LinearSolveStatistics solve(const FVM::TransportSystem<Pack>& system,
        const field_type& guess, field_type& temperature, const LinearSolverOptions& options,
        const char* failure_message) const;

    SP<const mesh_type> d_mesh;
    mutable field_type d_candidate_temperature;
    mutable Workspace d_scalar;
    mutable Workspace d_physical;
    mutable BelosLinearSolver<Pack> d_linear_solver;
    mutable SP<const typename equation_type::CacheEpoch> d_geometry_epoch;
    mutable SP<const typename equation_type::CacheEpoch> d_boundary_support_epoch;
    std::optional<typename equation_type::PreparedPhysicalStep> d_prepared;
    mutable BoundarySignature d_prepared_boundary_signature;
    mutable std::uint64_t d_physical_generation = 0;
    mutable std::optional<std::uint64_t> d_prepared_generation;
    mutable bool d_rebuild_copied_response = false;
    mutable std::shared_ptr<FVM::detail::PrescribedFluxResponsePlan<Pack, mesh_type>> d_prepared_flux_response;
};

extern template class TemperatureSolveDriver<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;

} // namespace SimpleFluid
