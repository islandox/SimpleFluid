/** @file TurbulenceScalarSolveDriver.hh
 * @brief Persistent solve workspace and steady diagnostics for a turbulence scalar.
 */
#pragma once

#include "FVM/TransportSystem.hh"
#include "equations/turbulence/TurbulenceScalarTransportEquation.hh"
#include "solvers/BelosLinearSolver.hh"
#include "solvers/SteadyDiagnostics.hh"

namespace SimpleFluid
{

template<class Scalar> struct TurbulenceScalarDiagnostics
{
    FVM::SteadyResidualReport<Scalar> pde;
    /** Density/RMS units are transported scalar; signed_sum is mismatch times volume. */
    FVM::SteadyResidualReport<Scalar> constraints;
};

namespace detail
{
template<TpetraTypePack Pack> struct TurbulenceScalarSolveDriverTestAccess;
}

/** Owns the trial field, reusable transport matrix and linear solver for one scalar equation. */
template<TpetraTypePack Pack = DefaultTpetraTypes, SimpleFluid::MeshType MeshType = MeshHandle<Pack>>
class SIMPLEFLUID_SOLVERS_EXPORT TurbulenceScalarSolveDriver
{
public:
    using equation_type = TurbulenceScalarTransportEquation<Pack, MeshType>;
    using mesh_type = MeshType;
    using field_type = typename equation_type::field_type;
    using face_field_type = typename equation_type::face_field_type;
    using scalar_type = typename equation_type::scalar_type;
    using local_ordinal_type = typename equation_type::local_ordinal_type;
    using scalar_provider_type = typename equation_type::scalar_provider_type;
    using boundary_overrides_type = typename equation_type::boundary_overrides_type;

    explicit TurbulenceScalarSolveDriver(SP<const mesh_type> mesh);

    /**
     * Advance using the accepted old state as the initial guess. The explicit
     * source and implicit sink have units of scalar/time and 1/time.
     * Publication follows collective convergence and candidate validation.
     */
    LinearSolveStatistics advance(
        const equation_type& equation, const field_type& old_state, const face_field_type& face_fluxes,
        scalar_type time_step, const field_type& effective_diffusivity, field_type& state,
        const scalar_provider_type& explicit_source, const scalar_provider_type& implicit_sink,
        scalar_type positive_floor, FVM::NonOrthogonalTreatment treatment = FVM::NonOrthogonalTreatment::Explicit,
        const LinearSolverOptions& linear_options = {},
        const boundary_overrides_type* boundary_overrides = nullptr,
        FVM::FaceCoefficientInterpolation coefficient_interpolation =
            FVM::FaceCoefficientInterpolation::Harmonic) const;

    /** Assemble without transient storage and report fixed wall rows separately using scratch state. */
    static TurbulenceScalarDiagnostics<scalar_type> evaluate_diagnostics(
        const equation_type& equation, const field_type& values, const face_field_type& face_fluxes,
        const field_type& effective_diffusivity,
        const scalar_provider_type& explicit_source, const scalar_provider_type& implicit_sink,
        scalar_type positive_floor, FVM::NonOrthogonalTreatment treatment,
        const boundary_overrides_type* boundary_overrides = nullptr,
        FVM::FaceCoefficientInterpolation coefficient_interpolation = FVM::FaceCoefficientInterpolation::Harmonic,
        bool include_cells = false);

private:
    friend struct detail::TurbulenceScalarSolveDriverTestAccess<Pack>;

    SP<const mesh_type> d_mesh;
    FVM::TransportGeometryCache<mesh_type> d_transport_geometry_cache;
    mutable field_type d_candidate;
    mutable Teuchos::RCP<typename Pack::matrix_type> d_cached_transport_matrix;
    mutable bool d_cached_graph_supports_non_orthogonal_correction = false;
    mutable BelosLinearSolver<Pack> d_linear_solver;
};

extern template class TurbulenceScalarSolveDriver<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;

} // namespace SimpleFluid
