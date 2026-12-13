/** @file GradientReconstruction.tcc
 * @brief Reconstruct turbulence fields with the configured gradient scheme.
 */

#include "FVM/MomentCorrectedGaussGradient.hh"
#include "equations/turbulence/details/GradientReconstruction.hh"
#include "geometry/GeometryEpoch.hh"

namespace SimpleFluid::turbulence_detail
{

/** @brief Select the native stored-field slip projection. */
template<class VelocityField>
typename VelocityField::value_type slip_face_velocity(
    const VelocityField& velocity, typename VelocityField::local_ordinal_type face_lid)
{
    {
        return FVM::detail::stored_slip_face_velocity(velocity, face_lid);
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
GradientCache<Pack, MeshType> make_gradient_cache(SP<const MeshType> mesh, FVM::CellGradientScheme scheme)
{
    if (scheme == FVM::CellGradientScheme::GaussLinear)
        return GradientCache<Pack, MeshType>{std::in_place_index<1>, std::move(mesh)};
    return GradientCache<Pack, MeshType>{std::in_place_index<0>, std::move(mesh)};
}

/** @brief Refresh the State-owned Gauss cache at a reconstruction boundary.
 * Public cache evaluations still reject stale epochs; the owning turbulence
 * model preserves its former uncached behavior after motion or rollback.
 */
template<class Cache> auto& current_gauss_geometry(Cache& cache)
{
    auto& gauss = std::get<1>(cache);
    if (gauss.geometry_epoch() != mesh_geometry_epoch(*gauss.mesh_ptr()))
        gauss.refresh();
    return gauss;
}

template<ScalarReconstructionField ScalarField, class BoundaryConditionProvider, class BoundaryValueProvider,
    class VectorField, class GradientCache>
    requires std::invocable<BoundaryConditionProvider, int, size_t> &&
             std::invocable<BoundaryValueProvider, int, size_t>
void reconstruct_gradient(FVM::CellGradientScheme scheme, const ScalarField& field,
    BoundaryConditionProvider boundary_condition, BoundaryValueProvider boundary_value, VectorField& gradient,
    GradientCache& cache, const GaussGeometry<ScalarField>* geometry)
{
    if (scheme == FVM::CellGradientScheme::GaussLinear)
    {
        if (geometry)
            FVM::moment_corrected_gauss_cell_gradient<1>(
                field, boundary_condition, boundary_value, gradient, *geometry);
        else
            FVM::gauss_linear_cell_gradient(
                field, boundary_condition, boundary_value, gradient, current_gauss_geometry(cache));
        return;
    }
    FVM::cell_gradient(field, boundary_condition, boundary_value, gradient, std::get<0>(cache));
}

template<ScalarReconstructionField ScalarField, class VectorField, class GradientCache>
void reconstruct_gradient(FVM::CellGradientScheme scheme, const ScalarField& field,
    const BoundaryConditionMap& conditions, VectorField& gradient, GradientCache& cache,
    const GaussGeometry<ScalarField>* geometry)
{
    if (scheme == FVM::CellGradientScheme::GaussLinear)
    {
        if (geometry)
        {
            auto condition = [&](int batch, size_t)
            {
                auto found = conditions.find(field.mesh().boundary_batch_name(batch));
                return found == conditions.end() ? BoundaryCondition{} : found->second;
            };
            reconstruct_gradient(
                scheme, field, condition, [&](int batch, size_t index) { return condition(batch, index).value; },
                gradient, cache, geometry);
        }
        else
            FVM::gauss_linear_cell_gradient(field, conditions, gradient, current_gauss_geometry(cache));
        return;
    }
    FVM::cell_gradient(field, conditions, gradient, std::get<0>(cache));
}

template<ScalarReconstructionField ScalarField, class VectorField, class GradientCache>
void reconstruct_gradient(FVM::CellGradientScheme scheme, const ScalarField& field, VectorField& gradient,
    GradientCache& cache, const GaussGeometry<ScalarField>* geometry)
{
    if (scheme == FVM::CellGradientScheme::GaussLinear)
    {
        if (geometry)
            reconstruct_gradient(
                scheme, field, [](int, size_t) { return BoundaryCondition{}; }, [](int, size_t) { return real_t{}; },
                gradient, cache, geometry);
        else
            FVM::gauss_linear_cell_gradient(field, gradient, current_gauss_geometry(cache));
        return;
    }
    FVM::cell_gradient(field, gradient, std::get<0>(cache));
}

template<class VectorField, class BoundaryValueProvider, class TensorField, class GradientCache>
    requires(!ScalarReconstructionField<VectorField>)
void reconstruct_gradient(FVM::CellGradientScheme scheme, const VectorField& field,
    BoundaryValueProvider boundary_value, TensorField& gradient, GradientCache& cache,
    const GaussGeometry<VectorField>* geometry, std::function<BoundaryConditionType(int, size_t)> boundary_type)
{
    if (scheme == FVM::CellGradientScheme::GaussLinear)
    {
        if (geometry)
            FVM::moment_corrected_gauss_cell_gradient<3>(
                field, [&](int batch, size_t index)
                { return boundary_type ? boundary_type(batch, index) : BoundaryConditionType::Dirichlet; },
                boundary_value, gradient, *geometry);
        else
            FVM::gauss_linear_cell_gradient(field, boundary_value, gradient, current_gauss_geometry(cache));
        return;
    }
    FVM::cell_gradient(field, boundary_value, gradient, std::get<0>(cache));
}

} // namespace SimpleFluid::turbulence_detail
