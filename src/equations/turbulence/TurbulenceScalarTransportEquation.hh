/**
 * @file TurbulenceScalarTransportEquation.hh
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Positive scalar transport used by two-equation turbulence models.
 * @version 0.1
 * @date 2026-07-21
 *
 * @copyright Copyright (c) 2026
 *
 */

#pragma once
#include "utils/export_helper.hh"

#include "FVM/TransportAssemblyPacks.hh"
#include "dataclass/BoundaryConditions.hh"
#include "fields/MeshFieldTraits.hh"
#include "geometry/MeshConcepts.hh"
#include "geometry/MeshHandle.hh"

#include <functional>
#include <optional>
#include <span>

namespace SimpleFluid
{

/** Global floor corrections; volume_integral has scalar times volume units. */
struct PositivityClippingStatistics
{
    std::size_t count = 0;
    real_t max_correction = 0;
    real_t volume_integral = 0;
};

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
class SIMPLEFLUID_SOLVERS_EXPORT TurbulenceScalarSolveDriver;

/**
 * @brief Dynamic boundary and adjacent-cell data for a turbulence scalar.
 *
 * A provider returns std::nullopt when a face or cell keeps the equation's
 * configured behavior. This lets a wall treatment override only selected
 * wall batches while inlet, outlet, and symmetry data continue to come from
 * the ordinary boundary-condition map.
 * @tparam Pack Tpetra type pack used for field and boundary-cache storage.
 * @tparam MeshType Mesh and associated field-storage backend.
 */
template <TpetraTypePack Pack = DefaultTpetraTypes,
          SimpleFluid::MeshType MeshType = MeshHandle<Pack>>
struct TurbulenceScalarBoundaryOverrides
{
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using boundary_condition_provider_type =
        std::function<std::optional<BoundaryCondition>(int, size_t)>;
    using boundary_value_provider_type =
        std::function<std::optional<scalar_type>(int, size_t)>;
    using fixed_cell_value_provider_type =
        std::function<std::optional<scalar_type>(local_ordinal_type)>;

    boundary_condition_provider_type boundary_condition;
    boundary_value_provider_type boundary_value;
    fixed_cell_value_provider_type fixed_cell_value;

    /** Sparse per-face diffusivity; omitted faces use the owner-cell value. */
    const FVM::MeshBoundaryCache<Pack, MeshType>* boundary_diffusivity = nullptr;

    /** Permit an overridden Dirichlet face to be exactly zero (wall k). */
    bool allow_zero_dirichlet = false;
};

/**
 * @brief Semi-implicit transport equation for a positive turbulence scalar.
 *
 * The equation closes a density-divided scalar with unit storage and
 * advection weights, variable cell diffusivity, an explicit source, and a
 * linearized implicit sink. The accepted field is replaced only after a
 * converged candidate has been validated and floored.
 *
 * @tparam Pack Tpetra type pack used for mesh and field storage.
 * @tparam MeshType Mesh and associated field-storage backend.
 */
template <TpetraTypePack Pack = DefaultTpetraTypes,
          SimpleFluid::MeshType MeshType = MeshHandle<Pack>>
class SIMPLEFLUID_EQUATIONS_EXPORT TurbulenceScalarTransportEquation
{
public:
    using mesh_type = MeshType;
    using field_traits = MeshFieldTraits<Pack, mesh_type>;
    using field_type = typename field_traits::scalar_cell_type;
    using face_field_type = typename field_traits::scalar_face_type;
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using scalar_provider_type = std::function<scalar_type(local_ordinal_type)>;
    using boundary_overrides_type = TurbulenceScalarBoundaryOverrides<Pack, mesh_type>;

    /**
     * @brief Construct an equation on @p mesh with scalar boundary data.
     *
     * Missing boundary names use homogeneous Neumann conditions.
     */
    explicit TurbulenceScalarTransportEquation(SP<const mesh_type> mesh,
                                               BoundaryConditionMap boundary_conditions = {});

    struct TransportInput
    {
        const field_type& old_state;
        const face_field_type& face_fluxes;
        scalar_type time_step;
        const field_type& effective_diffusivity;
        const scalar_provider_type& explicit_source;
        const scalar_provider_type& implicit_sink;
        scalar_type positive_floor;
        FVM::NonOrthogonalTreatment treatment = FVM::NonOrthogonalTreatment::Explicit;
        const boundary_overrides_type* boundary_overrides = nullptr;
        FVM::FaceCoefficientInterpolation coefficient_interpolation = FVM::FaceCoefficientInterpolation::Harmonic;
        FVM::AssemblyMode mode = FVM::AssemblyMode::Transient;
    };

    /** Closed transport packs borrow mesh fields for synchronous assembly. */
    struct ClosedStep
    {
        FVM::WeightedScalarTerms<Pack, mesh_type> terms;
        FVM::CoefficientTransportBoundary<Pack, mesh_type> boundary;
        FVM::WeightedScalarAssemblyOptions<Pack, mesh_type> options;
        bool all_diffusivities_positive;
    };

    /** Validate and freeze source, sink and boundary callbacks. Steady mode omits storage. */
    ClosedStep close(const TransportInput& input, const field_type* destination = nullptr) const;

    /** Collectively reduce accepted local floor corrections only when requested. */
    PositivityClippingStatistics clipping_statistics() const;
    const PositivityClippingStatistics& local_clipping_statistics() const noexcept { return d_clipping; }

    /** @brief Return the configured scalar boundary conditions. */
    const BoundaryConditionMap& boundary_conditions() const noexcept
    {
        return d_boundary_conditions;
    }

private:
    friend class TurbulenceScalarSolveDriver<Pack, mesh_type>;

    SIMPLEFLUID_EQUATIONS_LOCAL PositivityClippingStatistics validate_and_floor(
        field_type& candidate, bool converged, scalar_type positive_floor,
        std::span<const typename mesh_type::scalar_type> volumes) const;

    SP<const mesh_type> d_mesh;
    BoundaryConditionMap d_boundary_conditions;
    field_type d_unit_weight;
    mutable PositivityClippingStatistics d_clipping;
};

extern template class TurbulenceScalarTransportEquation<
    DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;

} // namespace SimpleFluid
