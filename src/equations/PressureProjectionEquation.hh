/**
 * @file PressureProjectionEquation.hh
 * @brief Physical closure for incompressible and Boussinesq pressure projection.
 */
#pragma once

#include "FVM/CellGradientScheme.hh"
#include "FVM/FaceFlux.hh"
#include "equations/VolumeContinuityTarget.hh"
#include "fields/MeshFieldTraits.hh"
#include "utils/export_helper.hh"

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
class SIMPLEFLUID_SOLVERS_EXPORT PressureProjectionDriver;
template<TpetraTypePack Pack> class SIMPLEFLUID_SOLVERS_EXPORT FluidSolver;

/**
 * @brief Pressure boundary data, discrete pressure actions and physical recovery.
 *
 * The normalized correction is converted to Pa and used to recover velocity
 * and absolute face flux. Geometry and reconstruction scratch belong to this
 * equation. The equation and its prepared requests are used synchronously.
 */
template<TpetraTypePack Pack = DefaultTpetraTypes, SimpleFluid::MeshType MeshType = MeshHandle<Pack>>
class SIMPLEFLUID_EQUATIONS_EXPORT PressureProjectionEquation
{
public:
    using mesh_type = MeshType;
    using field_traits = MeshFieldTraits<Pack, mesh_type>;
    using field_type = typename field_traits::scalar_cell_type;
    using velocity_field_type = typename field_traits::vector_cell_type;
    using face_flux_field_type = typename field_traits::scalar_face_type;
    using velocity_boundary_cache_type = FVM::FieldStoredVelocityBoundaryCache<Pack, mesh_type>;
    using face_flux_workspace_type = FVM::FieldStoredPressureWeightedFaceFluxWorkspace<Pack, mesh_type>;
    using map_type = typename Pack::map_type;
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using source_type = std::function<scalar_type(local_ordinal_type)>;
    using fixed_boundary_flux_provider_type = std::function<scalar_type(int, size_t, local_ordinal_type)>;
    using continuity_target_type = VolumeContinuityTarget<Pack, mesh_type>;
    using continuity_residual_type = VolumeContinuityResiduals<scalar_type>;
    using vector_type = typename Pack::vector_type;
    using gauge_type = std::optional<typename Pack::global_ordinal_type>;

    explicit PressureProjectionEquation(SP<const mesh_type> mesh,
        BoundaryConditionMap pressure_boundary_conditions = {},
        FVM::CellGradientScheme gradient_scheme = FVM::CellGradientScheme::LeastSquares);

    /**
     * Prescribe exact owner-oriented boundary volume fluxes [m^3/s].
     *
     * The named physical pressure boundary remains unchanged, while its
     * pressure-correction condition becomes homogeneous Neumann. Predictor and
     * final flux reconstructions are overwritten from @p provider. Change
     * @p generation whenever any provided value changes.
     */
    void set_fixed_boundary_flux_provider(
        std::vector<std::string> boundary_names, fixed_boundary_flux_provider_type provider, std::uint64_t generation);

    /** Restore the configured physical pressure-correction boundary types. */
    void clear_fixed_boundary_flux_provider();

    /** Return a Rhie--Chow cache with fixed-flux faces validation-neutral. */
    velocity_boundary_cache_type pressure_flux_boundary_cache(const velocity_boundary_cache_type& boundary_cache) const;

    /** Overwrite registered owned boundary faces with their exact fluxes. */
    void apply_fixed_boundary_fluxes(face_flux_field_type& fluxes) const;

    /** Inputs frozen for one synchronous correction. */
    struct PreparedProjection
    {
        const continuity_target_type& target;
        scalar_type time_step;
        scalar_type reference_density;
        bool accumulates_pressure;
        bool enforce_global_compatibility;
        velocity_boundary_cache_type flux_boundary;
        BoundaryConditionMap gradient_boundary;
        gauge_type gauge;
    };

    /** Prepare the physical boundary data for predictor, operator and recovery. */
    PreparedProjection prepare_projection(scalar_type time_step, scalar_type reference_density,
        const velocity_boundary_cache_type& velocity_boundary_cache, const continuity_target_type& target,
        bool accumulates_pressure, bool enforce_global_compatibility, gauge_type gauge) const;

    /** Apply the nonorthogonal part C(p) of the full pressure operator A - C. */
    void apply_non_orthogonal_correction(
        const PreparedProjection& step, field_type& normalized_correction, vector_type& correction) const;

    /** Return the norm of dt * (A - C) p - b, refreshing the correction gradient. */
    scalar_type evaluate_full_defect(const PreparedProjection& step, const typename Pack::operator_type& compact,
        const vector_type& base_rhs, field_type& normalized_correction, vector_type& corrected_rhs,
        vector_type& residual) const;

    struct CandidateResiduals
    {
        scalar_type pressure_correction;
        continuity_residual_type continuity;
    };

    /** Recover synchronized candidate fields and evaluate their physical residuals. */
    CandidateResiduals recover_candidate(const PreparedProjection& step, field_type& pressure_correction,
        velocity_field_type& velocity, field_type* accumulated_pressure, face_flux_field_type& absolute_flux) const;

private:
    friend class PressureProjectionDriver<Pack, mesh_type>;
    friend class FluidSolver<Pack>;

    SIMPLEFLUID_EQUATIONS_LOCAL
    void validate_fixed_boundary_flux_provider() const;

    SIMPLEFLUID_EQUATIONS_LOCAL
    void refresh_geometry() const;

    SIMPLEFLUID_EQUATIONS_LOCAL
    gauge_type pressure_gauge() const;

    SIMPLEFLUID_EQUATIONS_LOCAL
    scalar_type prepare_rhs(const PreparedProjection& step, const field_type& normalized_correction,
        const velocity_field_type& velocity, const field_type* accumulated_pressure,
        const face_flux_field_type* reused_predictor, face_flux_field_type& predictor, vector_type& rhs) const;

    SP<const mesh_type> d_mesh;
    BoundaryConditionMap d_pressure_boundary_conditions;
    BoundaryConditionMap d_pressure_correction_boundary_conditions;
    FVM::CellGradientScheme d_gradient_scheme;
    mutable face_flux_workspace_type d_face_flux_workspace;
    mutable face_flux_field_type d_non_orthogonal_flux;
    FVM::CellFluxBalanceCache<Pack, mesh_type> d_flux_balance_cache;
    mutable std::shared_ptr<const FVM::detail::PressureFaceTopology<Pack, mesh_type>> d_non_orthogonal_topology;
    mutable FVM::detail::PressureFaceMetrics<Pack> d_non_orthogonal_metrics;
    mutable std::optional<std::uint64_t> d_non_orthogonal_geometry_epoch;
    std::vector<std::string> d_fixed_boundary_flux_names;
    fixed_boundary_flux_provider_type d_fixed_boundary_flux_provider;
    std::uint64_t d_fixed_boundary_flux_generation = 0;
    std::uint64_t d_fixed_boundary_flux_revision = 0;
};

extern template class PressureProjectionEquation<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;

} // namespace SimpleFluid
