/**
 * @file FVM/details/FieldStoredTransportSystem.hh
 * @brief Transport assembly for mapped meshes and FieldStored.
 */

#pragma once

#include "geometry/MeshConcepts.hh"
#include "utils/export_helper.hh"

#include "FVM/ALEControlVolumeState.hh"
#include "FVM/AssemblyCallbacks.hh"
#include "FVM/BoundaryCache.hh"
#include "FVM/NonOrthogonalTreatment.hh"
#include "FVM/ScalarTransportDiscretization.hh"
#include "FVM/TransportAssemblyPacks.hh"
#include "FVM/details/NonOrthogonalSelection.hh"
#include "FVM/details/OperatorDetails.hh"
#include "FVM/details/TransportCoefficientAccess.hh"
#include "FVM/details/TransportValidation.hh"
#include "fields/FieldStored.hh"

#include <Teuchos_Array.hpp>
#include <Teuchos_CommHelpers.hpp>
#include <Teuchos_RCP.hpp>

#include <cstddef>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace SimpleFluid::FVM
{

template<TpetraTypePack Pack> struct TransportSystem;

template<TpetraTypePack Pack> struct VectorTransportSystem;

template<TpetraTypePack Pack> struct MultiColumnTransportSystem;

namespace detail
{

template<SimpleFluid::MeshType MeshType> struct TransportAssemblyGeometry;

/** Single-matrix vector assembly with full condition/value boundary callbacks. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL VectorTransportSystem<Pack> assemble_stored_basic_vector(VectorTerms<Pack, MeshType> terms,
    BasicVectorTransportBoundary<Pack> boundary, BasicVectorAssemblyOptions options,
    BasicVectorAssemblyContext<Pack> context);

/** Typed entry points supplied by stored-field implementation providers. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL TransportSystem<Pack> assemble_stored_scalar(ScalarTerms<Pack, MeshType> terms,
    ScalarTransportBoundary<Pack> boundary, ScalarAssemblyOptions<Pack, MeshType> options,
    ScalarAssemblyContext<Pack, MeshType> resources);

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL TransportSystem<Pack> assemble_stored_corrected_scalar(ScalarTerms<Pack, MeshType> terms,
    ScalarTransportBoundary<Pack> boundary, ScalarAssemblyOptions<Pack, MeshType> options,
    ScalarAssemblyContext<Pack, MeshType> resources);

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL TransportSystem<Pack> assemble_stored_weighted(WeightedScalarTerms<Pack, MeshType> terms,
    CoefficientTransportBoundary<Pack, MeshType> boundary, WeightedScalarAssemblyOptions<Pack, MeshType> options,
    WeightedScalarAssemblyContext<Pack, MeshType> resources);

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL MultiColumnTransportSystem<Pack> assemble_stored_multi_column_weighted(
    MultiColumnWeightedScalarTerms<Pack, MeshType> terms, MultiColumnWeightedScalarBoundary<Pack, MeshType> boundary,
    WeightedScalarAssemblyOptions<Pack, MeshType> options, MultiColumnWeightedScalarContext<Pack, MeshType> resources,
    bool rhs_only);

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL TransportSystem<Pack> assemble_stored_temperature(TemperatureTerms<Pack, MeshType> terms,
    CoefficientTransportBoundary<Pack, MeshType> boundary, TemperatureAssemblyOptions<Pack, MeshType> options,
    TemperatureAssemblyContext<Pack, MeshType> resources, bool rhs_only);

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL VectorTransportSystem<Pack> assemble_stored_vector(VectorTerms<Pack, MeshType> terms,
    VelocityTransportBoundary<Pack> boundary, VectorAssemblyOptions<Pack, MeshType> options,
    VectorAssemblyContext<Pack, MeshType> resources);

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL VectorTransportSystem<Pack> assemble_stored_momentum(MomentumTerms<Pack, MeshType> terms,
    MomentumTransportBoundary<Pack, MeshType> boundary, MomentumAssemblyOptions<Pack, MeshType> options,
    MomentumAssemblyContext<Pack, MeshType> resources);

template<TpetraTypePack Pack> struct StoredPreparedTransportMatrix
{
    using host_values_type = typename Pack::matrix_type::local_matrix_host_type::values_type;
    Teuchos::RCP<typename Pack::matrix_type> matrix;
    bool reused = false;
    // Held only between collective agreement on a slot match and the local refill.
    std::optional<host_values_type> symbolic_values = std::nullopt;
};

template<TpetraTypePack Pack> using StoredTransportMatrixRow = TransportMatrixRow<Pack>;

/**
 * @brief Row slots for a matrix whose graph was created and frozen by assembly.
 *
 * Only newly assembled matrices enter this plan. Their Tpetra static graph
 * forbids insertion/removal through the matrix API. External matrices always
 * retain the full collective validation path. Required operator columns and
 * map identities are checked on every reuse; numeric values are never cached.
 */
template<TpetraTypePack Pack> class StoredTransportSymbolicPlan
{
public:
    using matrix_type = typename Pack::matrix_type;
    using row_type = StoredTransportMatrixRow<Pack>;

    template<class MeshType>
    SIMPLEFLUID_LOCAL bool matches(
        const MeshType& mesh, const Teuchos::RCP<matrix_type>& matrix, const std::vector<row_type>& rows) const;

    SIMPLEFLUID_LOCAL bool owns(const Teuchos::RCP<matrix_type>& matrix) const noexcept
    {
        return !matrix.is_null() && matrix.get() == d_matrix.get() && matrix->isStaticGraph();
    }

private:
    template<TpetraTypePack OtherPack, class MeshType>
    friend Teuchos::RCP<typename OtherPack::matrix_type> finish_stored_transport_matrix(const MeshType&,
        Teuchos::RCP<typename OtherPack::matrix_type>, size_t, const std::vector<StoredTransportMatrixRow<OtherPack>>&,
        StoredTransportSymbolicPlan<OtherPack>*);

    template<class MeshType>
    SIMPLEFLUID_LOCAL void record(
        const MeshType& mesh, Teuchos::RCP<matrix_type> matrix, const std::vector<row_type>& rows);

    SIMPLEFLUID_LOCAL void refresh_values(const std::vector<row_type>& rows,
        const typename StoredPreparedTransportMatrix<Pack>::host_values_type& values) const noexcept;

    Teuchos::RCP<matrix_type> d_matrix;
    Teuchos::RCP<const typename matrix_type::crs_graph_type> d_graph;
    const void* d_mesh = nullptr;
    std::vector<std::vector<typename Pack::local_ordinal_type>> d_columns;
    std::vector<std::vector<size_t>> d_slots;
};

template<class Scalar> using StoredNonOrthogonalWeights = NonOrthogonalWeights<Scalar>;

/** Collectively validate mapped treatment and correction-field selection. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class Field>
SIMPLEFLUID_LOCAL StoredNonOrthogonalWeights<typename Pack::scalar_type> validate_stored_non_orthogonal_selection(
    const MeshType& mesh, NonOrthogonalTreatment treatment, const Field* correction_field, std::string_view context);

/** Allocate a fresh mapped matrix or reset a collectively validated cached graph. */
template<TpetraTypePack Pack, class MeshType>
SIMPLEFLUID_LOCAL StoredPreparedTransportMatrix<Pack> prepare_stored_transport_matrix(const MeshType& mesh,
    Teuchos::RCP<typename Pack::matrix_type> cached_matrix, size_t entries_per_row,
    const std::vector<StoredTransportMatrixRow<Pack>>& rows,
    StoredTransportSymbolicPlan<Pack>* symbolic_plan = nullptr);

/** Insert an accumulated row, validating every slot of a reused graph. */
template<TpetraTypePack Pack>
SIMPLEFLUID_LOCAL void add_stored_transport_values(const StoredPreparedTransportMatrix<Pack>& prepared,
    typename Pack::local_ordinal_type row, const StoredTransportMatrixRow<Pack>& row_values);

/** Complete assembly, reusing validated immutable row slots when available. */
template<TpetraTypePack Pack>
SIMPLEFLUID_LOCAL void complete_stored_transport_matrix(const StoredPreparedTransportMatrix<Pack>& prepared);

template<TpetraTypePack Pack, class MeshType>
SIMPLEFLUID_LOCAL Teuchos::RCP<typename Pack::matrix_type> finish_stored_transport_matrix(const MeshType& mesh,
    Teuchos::RCP<typename Pack::matrix_type> cached_matrix, size_t entries_per_row,
    const std::vector<StoredTransportMatrixRow<Pack>>& rows, StoredTransportSymbolicPlan<Pack>* symbolic_plan);

/** Materialize a stored vector/tensor gradient from generic stencils. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class Stencils>
SIMPLEFLUID_LOCAL void evaluate_stored_vector_gradients(const VectorCellFieldStored<Pack, MeshType>& field,
    const Stencils& stencils, TensorCellFieldStored<Pack, MeshType>& gradients);

/** Materialize a stored scalar gradient from affine reconstruction stencils. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class Stencils>
SIMPLEFLUID_LOCAL void evaluate_stored_scalar_gradients(const ScalarCellFieldStored<Pack, MeshType>& field,
    const Stencils& stencils, VectorCellFieldStored<Pack, MeshType>& gradients);

template<SimpleFluid::MeshType MeshType, class GeometryCache>
SIMPLEFLUID_LOCAL void select_stored_interior_geometry(const MeshType& mesh, const GeometryCache* geometry_cache,
    std::vector<LeastSquaresGradientStencil<MeshType>>& local_stencils,
    std::vector<BoundaryFaceLocation<MeshType>>& local_locations,
    const std::vector<LeastSquaresGradientStencil<MeshType>>*& stencils,
    const std::vector<BoundaryFaceLocation<MeshType>>*& locations);

template<SimpleFluid::MeshType MeshType, class BoundaryValue, class GeometryCache>
SIMPLEFLUID_LOCAL void select_stored_affine_geometry(const MeshType& mesh, BoundaryValue boundary_value,
    const GeometryCache* geometry_cache, std::vector<VectorAffineLeastSquaresGradientStencil<MeshType>>& stencils,
    std::vector<BoundaryFaceLocation<MeshType>>& local_locations,
    const std::vector<BoundaryFaceLocation<MeshType>>*& locations);

template<SimpleFluid::MeshType MeshType, class BoundaryCondition, class BoundaryValue, class GeometryCache>
SIMPLEFLUID_LOCAL void select_stored_scalar_affine_geometry(const MeshType& mesh, BoundaryCondition boundary_condition,
    BoundaryValue boundary_value, const GeometryCache* geometry_cache,
    std::vector<AffineLeastSquaresGradientStencil<MeshType>>& stencils,
    std::vector<BoundaryFaceLocation<MeshType>>& local_locations,
    const std::vector<BoundaryFaceLocation<MeshType>>*& locations);

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class BoundaryCondition, class Stencils,
    class BoundaryLocations>
SIMPLEFLUID_LOCAL void add_stored_scalar_explicit_non_orthogonal_correction(
    const ScalarCellFieldStored<Pack, MeshType>& correction_field, typename Pack::scalar_type diffusivity,
    BoundaryCondition boundary_condition, typename Pack::vector_type& rhs, typename Pack::scalar_type correction_weight,
    const Stencils& stencils, const BoundaryLocations& boundary_locations,
    const TransportAssemblyGeometry<MeshType>& assembly_geometry);

/**
 * @brief Detect transport faces whose area is not parallel to the center direction.
 *
 * Exact cross products avoid imposing a numerical near-orthogonality cutoff.
 * Degenerate geometry retains the normal assembly/validation path. The result
 * is local; callers must agree collectively before skipping gradient imports.
 */
template<SimpleFluid::MeshType MeshType> bool stored_transport_has_non_orthogonal_faces(const MeshType& mesh);

/** Apply a variable-coefficient explicit scalar non-orthogonal correction. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class BoundaryCondition, class DiffusivityValue,
    class BoundaryCoefficient, class Stencils, class BoundaryLocations>
SIMPLEFLUID_LOCAL void add_stored_variable_scalar_explicit_non_orthogonal_correction(
    const ScalarCellFieldStored<Pack, MeshType>& correction_field, BoundaryCondition boundary_condition,
    DiffusivityValue diffusivity_value, BoundaryCoefficient boundary_diffusivity, typename Pack::vector_type& rhs,
    typename Pack::scalar_type correction_weight, const Stencils& stencils, const BoundaryLocations& boundary_locations,
    FaceCoefficientInterpolation coefficient_interpolation,
    const TransportAssemblyGeometry<MeshType>& assembly_geometry);

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class Stencils, class BoundaryLocations,
    class BoundaryDiffusion>
SIMPLEFLUID_LOCAL void add_stored_explicit_non_orthogonal_correction(
    const VectorCellFieldStored<Pack, MeshType>& correction_field, typename Pack::scalar_type diffusivity,
    typename Pack::multi_vector_type& rhs, typename Pack::scalar_type correction_weight,
    BoundaryDiffusion boundary_diffusion, const Stencils& stencils, const BoundaryLocations& boundary_locations,
    const TransportAssemblyGeometry<MeshType>& assembly_geometry);

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class Stencils, class BoundaryLocations,
    class BoundaryDiffusion, class BoundaryCoefficient>
SIMPLEFLUID_LOCAL void add_stored_variable_explicit_non_orthogonal_correction(
    const VectorCellFieldStored<Pack, MeshType>& correction_field,
    const ScalarCellFieldStored<Pack, MeshType>& dynamic_viscosity, typename Pack::multi_vector_type& rhs,
    typename Pack::scalar_type correction_weight, BoundaryDiffusion boundary_diffusion,
    BoundaryCoefficient boundary_viscosity, const Stencils& stencils, const BoundaryLocations& boundary_locations,
    FaceCoefficientInterpolation coefficient_interpolation,
    const TransportAssemblyGeometry<MeshType>& assembly_geometry);

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class Stencils, class BoundaryLocations,
    class BoundaryDiffusion, class BoundaryCoefficient>
SIMPLEFLUID_LOCAL void add_stored_deviatoric_transpose_gradient_stress(
    const VectorCellFieldStored<Pack, MeshType>& old_velocity,
    const ScalarCellFieldStored<Pack, MeshType>& dynamic_viscosity, typename Pack::scalar_type reference_density,
    typename Pack::multi_vector_type& rhs, BoundaryDiffusion boundary_stress, BoundaryCoefficient boundary_viscosity,
    const Stencils& stencils, const BoundaryLocations& boundary_locations,
    FaceCoefficientInterpolation coefficient_interpolation,
    const TransportAssemblyGeometry<MeshType>& assembly_geometry,
    TensorCellFieldStored<Pack, MeshType>* gradient_workspace = nullptr, BoundaryFaceSelector zero_gradient_stress = {},
    const char* dump_prefix = nullptr);

/** Coefficient views and public groups carried into the shared scalar traversal. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType> struct StoredScalarAssemblyTerms
{
    ScalarTransportHistory<ScalarCellFieldStored<Pack, MeshType>, typename Pack::scalar_type> history;
    const ScalarFaceFieldStored<Pack, MeshType>& face_fluxes;
    ScalarTransportCoefficientAccess<Pack> coefficients;
    typename WeightedScalarTerms<Pack, MeshType>::Sources sources = {};
    typename WeightedScalarTerms<Pack, MeshType>::Constraints constraints = {};
};
/** Internal validation and operation capabilities; never caller inputs. */
struct StoredScalarAssemblyMetadata
{
    bool has_distinct_old_storage = false;
    int incompatible_fields = 0;
    std::string_view diagnostic;
    bool allow_robin = false;
    bool rhs_only = false;
};

/** Shared coefficient assembly for weighted scalar and temperature providers. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL TransportSystem<Pack> assemble_stored_scalar_coefficients(
    StoredScalarAssemblyTerms<Pack, MeshType> terms, CoefficientTransportBoundary<Pack, MeshType> boundary,
    WeightedScalarAssemblyOptions<Pack, MeshType> options, WeightedScalarAssemblyContext<Pack, MeshType> resources,
    StoredScalarAssemblyMetadata metadata);

} // namespace detail
} // namespace SimpleFluid::FVM

#include "FVM/details/FieldStoredTransportSystem.ipp"
