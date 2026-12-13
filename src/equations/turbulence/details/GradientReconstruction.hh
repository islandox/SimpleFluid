/** @file GradientReconstruction.hh
 * @brief Private scheme selection and boundary-aware reconstruction declarations.
 */
#pragma once

#include "FVM/CellOperators.hh"
#include "equations/turbulence/TurbulenceModel.hh"
#include <concepts>
#include <functional>
#include <type_traits>
#include <utility>
#include <variant>

namespace SimpleFluid::turbulence_detail
{

/** @brief Own only the geometry required by the configured reconstruction scheme. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
using GradientCache =
    std::variant<FVM::CellGradientCache<Pack, MeshType>, FVM::GaussLinearGradientCache<Pack, MeshType>>;

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
GradientCache<Pack, MeshType> make_gradient_cache(SP<const MeshType> mesh, FVM::CellGradientScheme scheme);

template<class Field>
concept ScalarReconstructionField = std::is_arithmetic_v<
    std::remove_cvref_t<decltype(std::declval<const Field&>().value(typename Field::local_ordinal_type{}))>>;

template<class Field>
using GaussGeometry = FVM::TransportGeometryCache<std::remove_cvref_t<decltype(std::declval<const Field&>().mesh())>>;

template<class VelocityField>
typename VelocityField::value_type slip_face_velocity(
    const VelocityField& velocity, typename VelocityField::local_ordinal_type face_lid);

template<ScalarReconstructionField ScalarField, class BoundaryConditionProvider, class BoundaryValueProvider,
    class VectorField, class GradientCache>
    requires std::invocable<BoundaryConditionProvider, int, size_t> &&
             std::invocable<BoundaryValueProvider, int, size_t>
void reconstruct_gradient(FVM::CellGradientScheme scheme, const ScalarField& field,
    BoundaryConditionProvider boundary_condition, BoundaryValueProvider boundary_value, VectorField& gradient,
    GradientCache& cache, const GaussGeometry<ScalarField>* geometry = nullptr);

template<ScalarReconstructionField ScalarField, class VectorField, class GradientCache>
void reconstruct_gradient(FVM::CellGradientScheme scheme, const ScalarField& field,
    const BoundaryConditionMap& conditions, VectorField& gradient, GradientCache& cache,
    const GaussGeometry<ScalarField>* geometry = nullptr);

template<ScalarReconstructionField ScalarField, class VectorField, class GradientCache>
void reconstruct_gradient(FVM::CellGradientScheme scheme, const ScalarField& field, VectorField& gradient,
    GradientCache& cache, const GaussGeometry<ScalarField>* geometry = nullptr);

template<class VectorField, class BoundaryValueProvider, class TensorField, class GradientCache>
    requires(!ScalarReconstructionField<VectorField>)
void reconstruct_gradient(FVM::CellGradientScheme scheme, const VectorField& field,
    BoundaryValueProvider boundary_value, TensorField& gradient, GradientCache& cache,
    const GaussGeometry<VectorField>* geometry = nullptr,
    std::function<BoundaryConditionType(int, size_t)> boundary_type = {});

} // namespace SimpleFluid::turbulence_detail
