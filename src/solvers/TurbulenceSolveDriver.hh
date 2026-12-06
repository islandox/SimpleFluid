/** @file TurbulenceSolveDriver.hh
 * @brief Paired turbulence transport, wall-distance initialization, and steady diagnostics.
 */
#pragma once

#include "equations/turbulence/TurbulenceModel.hh"
#include "solvers/TurbulenceScalarSolveDriver.hh"

namespace SimpleFluid
{

/** Owns independent persistent solve workspaces for k and epsilon/omega. */
template<TpetraTypePack Pack = DefaultTpetraTypes, SimpleFluid::MeshType MeshType = MeshHandle<Pack>>
class SIMPLEFLUID_SOLVERS_EXPORT TurbulenceSolveDriver
{
public:
    using model_type = TurbulenceModel<Pack, MeshType>;
    using mesh_type = MeshType;
    using scalar_type = typename model_type::scalar_type;
    using field_type = typename model_type::field_type;
    using velocity_field_type = typename model_type::velocity_field_type;
    using face_flux_field_type = typename model_type::face_flux_field_type;
    using velocity_boundary_cache_type = typename model_type::velocity_boundary_cache_type;
    using material_type = typename model_type::material_type;
    using buoyancy_context_type = TurbulenceBuoyancyContext<Pack, mesh_type>;

    TurbulenceSolveDriver();
    ~TurbulenceSolveDriver();

    /** Collectively initialize the closure and, when requested, reconstruct wall distance. */
    void configure(model_type& model, const TurbulenceModelOptions& options,
        const material_type& material, scalar_type reference_density);
    void configure(model_type& model, const Database& database,
        const material_type& material, scalar_type reference_density);
    bool disable(model_type& model) noexcept;

    /** Advance k and then epsilon/omega using coefficients lagged at the accepted pair. */
    LinearSolveSummary advance(model_type& model, const velocity_field_type& velocity,
        const face_flux_field_type& projected_face_fluxes, const velocity_boundary_cache_type& velocity_boundary_cache,
        scalar_type time_step, const material_type& material, scalar_type reference_density,
        FVM::NonOrthogonalTreatment treatment, const LinearSolverOptions& linear_options = {},
        const buoyancy_context_type* buoyancy_context = nullptr, bool physical_time = true);

    struct Diagnostics
    {
        std::unique_ptr<model_type> model;
        TurbulenceScalarDiagnostics<scalar_type> k;
        TurbulenceScalarDiagnostics<scalar_type> secondary;
    };

    /** Assemble storage-free residuals and final-state properties using independent scratch state. */
    Diagnostics evaluate_diagnostics(const model_type& model, const velocity_field_type& velocity,
        const face_flux_field_type& projected_face_fluxes, const velocity_boundary_cache_type& velocity_boundary_cache,
        scalar_type time_step, const material_type& material, scalar_type reference_density,
        FVM::NonOrthogonalTreatment treatment, const buoyancy_context_type* buoyancy_context = nullptr,
        bool physical_time = true, bool include_cells = false) const;

private:
    struct SIMPLEFLUID_SOLVERS_LOCAL Workspaces;
    std::unique_ptr<Workspaces> d_workspaces;
};

extern template class TurbulenceSolveDriver<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;

} // namespace SimpleFluid
