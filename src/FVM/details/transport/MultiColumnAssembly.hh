/** @file MultiColumnAssembly.hh
 * @brief Private data and operations shared by multi-column assembly and RHS refresh.
 */
#pragma once

#include "FVM/TransportSystem.hh"
#include "FVM/details/FieldStoredTransportSystem.hh"
#include "FVM/details/TransportAssemblyGeometry.hh"
#include "FVM/details/TransportRhs.hh"

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace SimpleFluid::FVM::detail
{

template<class Scalar> struct SIMPLEFLUID_LOCAL MultiColumnPolicy
{
    int incompatible_fields;
    ScalarTransientCoefficients<Scalar> transient;
    NonOrthogonalWeights<Scalar> weights;
};

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
using MultiColumnScalarView = decltype(std::declval<const ScalarCellFieldStored<Pack, MeshType>&>().local_read_view());

template<class ScalarView> struct SIMPLEFLUID_LOCAL MultiColumnCoefficients
{
    ScalarView storage, old_storage, advection, diffusion;
    bool has_nonzero_diffusivity;
};

template<class Scalar> struct SIMPLEFLUID_LOCAL MultiColumnCellSamples
{
    std::vector<Scalar> sinks;
    std::vector<bool> fixed;
    std::vector<std::vector<Scalar>> fixed_values, sources;
};

template<class Scalar> struct SIMPLEFLUID_LOCAL MultiColumnBoundarySamples
{
    std::vector<SimpleFluid::BoundaryCondition> conditions;
    std::vector<std::vector<Scalar>> values, gradients;
    bool has_dirichlet = false;
    bool has_nonzero_rhs = false;

    MultiColumnBoundarySamples(size_t columns, size_t faces);
};

template<SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL void validate_multi_column_count(const MeshType& mesh, size_t num_columns);

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL MultiColumnPolicy<typename Pack::scalar_type> validate_multi_column_policy(
    const MultiColumnWeightedScalarTerms<Pack, MeshType>& terms,
    const WeightedScalarAssemblyOptions<Pack, MeshType>& options,
    const MultiColumnWeightedScalarContext<Pack, MeshType>& resources, bool rhs_only, const std::string& prefix);

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL auto prepare_multi_column_coefficients(const MultiColumnWeightedScalarTerms<Pack, MeshType>& terms,
    const MultiColumnWeightedScalarBoundary<Pack, MeshType>& boundary,
    const WeightedScalarAssemblyOptions<Pack, MeshType>& options,
    const MultiColumnWeightedScalarContext<Pack, MeshType>& resources, int incompatible_fields,
    const std::string& prefix) -> MultiColumnCoefficients<MultiColumnScalarView<Pack, MeshType>>;

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL MultiColumnCellSamples<typename Pack::scalar_type> sample_multi_column_cells(
    const MultiColumnWeightedScalarTerms<Pack, MeshType>& terms, const std::string& prefix);

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL void sample_multi_column_boundaries(const MultiColumnWeightedScalarTerms<Pack, MeshType>& terms,
    const MultiColumnWeightedScalarBoundary<Pack, MeshType>& boundary,
    const std::vector<BoundaryFaceLocation<MeshType>>& locations,
    const TransportAssemblyGeometry<MeshType>& assembly_geometry, const std::string& prefix,
    MultiColumnBoundarySamples<typename Pack::scalar_type>& samples);

// Reconstruct from the frozen boundary samples. Gradient fields outlive all borrowed local views.
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType> struct SIMPLEFLUID_LOCAL MultiColumnReconstruction
{
    using Stencils = std::vector<AffineLeastSquaresGradientStencil<MeshType>>;
    using Gradient = VectorCellFieldStored<Pack, MeshType>;
    bool needs_non_orthogonal_correction = false;
    Stencils base_stencils;
    std::vector<Stencils> per_column_stencils;
    std::vector<std::unique_ptr<Gradient>> partition_gradients, convection_gradients;

    const Stencils& column_stencils(size_t col) const
    {
        return per_column_stencils.empty() ? base_stencils : per_column_stencils[col];
    }

    void prepare_stencils(const MeshType& mesh, const WeightedScalarAssemblyOptions<Pack, MeshType>& options,
        const TransportGeometryCache<MeshType>* geometry_cache, const TransportAssemblyGeometry<MeshType>& geometry,
        std::vector<BoundaryFaceLocation<MeshType>>& local_locations,
        const std::vector<BoundaryFaceLocation<MeshType>>*& locations,
        const MultiColumnBoundarySamples<typename Pack::scalar_type>& samples,
        NonOrthogonalWeights<typename Pack::scalar_type> weights, bool has_diffusion, bool rhs_only,
        const std::string& prefix);

    void prepare_gradients(const MultiColumnWeightedScalarTerms<Pack, MeshType>& terms,
        const WeightedScalarAssemblyOptions<Pack, MeshType>& options,
        NonOrthogonalWeights<typename Pack::scalar_type> weights, const std::string& prefix);
};

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType> struct SIMPLEFLUID_LOCAL MultiColumnViews
{
    using ScalarView = MultiColumnScalarView<Pack, MeshType>;
    using GradientView = decltype(std::declval<const VectorCellFieldStored<Pack, MeshType>&>().local_read_view());
    std::vector<ScalarView> old, older;
    std::vector<GradientView> partition, convection;

    // Activity includes source and boundary data even if their signed RHS contributions cancel.
    MultiColumnViews(const MultiColumnWeightedScalarTerms<Pack, MeshType>& terms,
        const MultiColumnCellSamples<typename Pack::scalar_type>& cells,
        const MultiColumnBoundarySamples<typename Pack::scalar_type>& samples,
        const std::vector<BoundaryFaceLocation<MeshType>>& locations,
        const TransportAssemblyGeometry<MeshType>& geometry,
        const MultiColumnReconstruction<Pack, MeshType>& reconstruction,
        MultiColumnWeightedTransportRhs<Pack, MeshType>& rhs);
};

// A row borrows prepared samples and field views only for the duration of one factory call.
// Matrix operations are compiled out of the RHS refresh traversal.
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType> struct SIMPLEFLUID_LOCAL MultiColumnRows
{
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using Row = FlatMatrixRow<local_ordinal_type, scalar_type>;
    using Terms = MultiColumnWeightedScalarTerms<Pack, MeshType>;
    using Views = MultiColumnViews<Pack, MeshType>;
    const Terms& terms;
    const MultiColumnWeightedScalarBoundary<Pack, MeshType>& boundary;
    const WeightedScalarAssemblyOptions<Pack, MeshType>& options;
    const ALEControlVolumeState* ale;
    const MultiColumnPolicy<scalar_type>& policy;
    const MultiColumnCoefficients<typename Views::ScalarView>& coefficients;
    const MultiColumnCellSamples<scalar_type>& cells;
    const MultiColumnBoundarySamples<scalar_type>& samples;
    const TransportAssemblyGeometry<MeshType>& assembly_geometry;
    const std::vector<BoundaryFaceLocation<MeshType>>& locations;
    const MultiColumnReconstruction<Pack, MeshType>& reconstruction;
    const Views& views;
    MultiColumnWeightedTransportRhs<Pack, MeshType>& rhs;
    const MeshType& mesh = terms.face_fluxes.mesh();
    const size_t num_columns = terms.columns.size();
    const decltype(terms.face_fluxes.local_read_view()) face_flux_data = terms.face_fluxes.local_read_view();

    struct Storage
    {
        scalar_type volume, new_volume, old_volume, transient;
    };

    Storage storage(local_ordinal_type cell_lid, scalar_type volume) const;

    scalar_type storage_rhs(
        local_ordinal_type cell_lid, size_t col, const Storage& state, scalar_type accepted_storage) const;

    template<bool Assemble>
    void add_stencil(Row* row, std::vector<scalar_type>& cell_rhs, local_ordinal_type gradient_cell_lid,
        scalar_type gradient_weight, scalar_type face_diffusivity,
        const typename MeshType::Vec3& tangential_area) const;

    template<bool Assemble, class Face, class Metrics>
    void interior_diffusion(Row* row, std::vector<scalar_type>& cell_rhs, local_ordinal_type cell_lid, const Face& face,
        const Metrics& metrics) const;

    template<bool Assemble, class Face, class Metrics>
    void boundary_diffusion(Row* row, std::vector<scalar_type>& cell_rhs, local_ordinal_type cell_lid, const Face& face,
        const Metrics& metrics) const;

    template<bool Assemble, class Face, class Metrics>
    void add_face(Row* row, std::vector<scalar_type>& cell_rhs, local_ordinal_type cell_lid, scalar_type cell_advection,
        const Face& face, const Metrics& metrics) const;

    template<bool Assemble> void visit_rows(Row* row, std::vector<StoredTransportMatrixRow<Pack>>* rows) const;

    Teuchos::RCP<typename Pack::matrix_type> assemble(Teuchos::RCP<typename Pack::matrix_type> cached_matrix,
        StoredTransportSymbolicPlan<Pack>* symbolic_plan, MultiColumnTransportTimings& timings) const;

    void refresh_rhs(MultiColumnTransportTimings& timings) const;
    void add_explicit_correction(MultiColumnTransportTimings& timings) const;
};

} // namespace SimpleFluid::FVM::detail
