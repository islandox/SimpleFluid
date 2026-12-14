/** @file AffineGradientStencils.hh
 * @brief Materialization of scalar and vector affine stencils from boundary data.
 */
#pragma once

#include "FVM/details/operators/LeastSquaresGeometry.hh"
#include "dataclass/BoundaryConditions.hh"
#include <array>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace SimpleFluid::FVM::detail
{
/**
 * @brief Unfolded Dirichlet-like boundary term of a scalar affine gradient.
 *
 * The evaluation acts on differences relative to the owning cell's value:
 * `basis * (value - p_P)`, so a constant field with matching prescribed
 * boundary values contributes exactly zero.
 *
 * @tparam MeshType Mesh interface type.
 */
template<class MeshType> struct AffineBoundaryTerm
{
    typename MeshType::Vec3 basis{};
    real_t value{};
};

/**
 * @brief Cell coefficients plus the boundary-data constant of a gradient.
 * @tparam MeshType Mesh interface type.
 */
template<class MeshType> struct AffineLeastSquaresGradientStencil
{
    LeastSquaresGradientStencil<MeshType> entries;
    std::vector<AffineBoundaryTerm<MeshType>> boundary_terms;
    typename MeshType::Vec3 constant{};
};

/**
 * @brief Unfolded Dirichlet-like boundary term of a vector affine gradient.
 *
 * A single basis direction acts per component on the difference between the
 * component's prescribed value and the owning cell's component value.
 *
 * @tparam MeshType Mesh interface type.
 */
template<class MeshType> struct VectorAffineBoundaryTerm
{
    typename MeshType::Vec3 basis{};
    std::array<real_t, 3> value{};
};

/**
 * @brief Component-wise boundary constants for a vector gradient.
 * @tparam MeshType Mesh interface type.
 */
template<class MeshType> struct VectorAffineLeastSquaresGradientStencil
{
    LeastSquaresGradientStencil<MeshType> entries;
    std::vector<VectorAffineBoundaryTerm<MeshType>> boundary_terms;
    std::array<typename MeshType::Vec3, 3> constants{};
};

/** @brief Default observer for optional prescribed-gradient response capture. */
struct IgnoreNeumannGradientSample
{
    template<class... Values> void operator()(const Values&...) const noexcept {}
};

/** @brief Materialize scalar affine stencils from cached mesh geometry. */
template<class MeshType, class BoundaryConditionProvider, class BoundaryValueProvider,
    class BoundaryObserver = IgnoreNeumannGradientSample>
std::vector<AffineLeastSquaresGradientStencil<MeshType>> materialize_scalar_affine_gradient_stencils(
    const std::vector<BoundaryAwareGradientCellGeometry<MeshType>>& geometry,
    BoundaryConditionProvider boundary_condition, BoundaryValueProvider boundary_value,
    BoundaryObserver observe_neumann = {});

/** @brief Materialize vector affine stencils from cached mesh geometry. */
template<class MeshType, class BoundaryValueProvider>
std::vector<VectorAffineLeastSquaresGradientStencil<MeshType>> materialize_vector_affine_gradient_stencils(
    const std::vector<BoundaryAwareGradientCellGeometry<MeshType>>& geometry, BoundaryValueProvider boundary_value);

/**
 * @brief Build scalar least-squares gradient stencils including boundary data.
 *
 * The returned affine representation exactly matches the boundary-aware
 * `cell_gradient`: cell-dependent terms are stored in `entries` and act on
 * differences relative to the owning cell's value, while unfolded
 * Dirichlet-like boundary terms are stored in `boundary_terms` and Neumann
 * increments are stored in `constant` for transfer to an implicit transport
 * RHS.
 */
template<class MeshType, class BoundaryConditionProvider, class BoundaryValueProvider,
    class BoundaryObserver = IgnoreNeumannGradientSample>
std::vector<AffineLeastSquaresGradientStencil<MeshType>> scalar_affine_gradient_stencils(const MeshType& mesh,
    BoundaryConditionProvider boundary_condition, BoundaryValueProvider boundary_value,
    const MeshTraversePlan<MeshType>& plan, BoundaryObserver observe_neumann = {});

template<class MeshType, class BoundaryConditionProvider, class BoundaryValueProvider>
std::vector<AffineLeastSquaresGradientStencil<MeshType>> scalar_affine_gradient_stencils(
    const MeshType& mesh, BoundaryConditionProvider boundary_condition, BoundaryValueProvider boundary_value);

/** @brief Build component-wise affine vector gradient stencils. */
template<class MeshType, class BoundaryValueProvider>
std::vector<VectorAffineLeastSquaresGradientStencil<MeshType>> vector_affine_gradient_stencils(
    const MeshType& mesh, BoundaryValueProvider boundary_value, const MeshTraversePlan<MeshType>& plan);

template<class MeshType, class BoundaryValueProvider>
std::vector<VectorAffineLeastSquaresGradientStencil<MeshType>> vector_affine_gradient_stencils(
    const MeshType& mesh, BoundaryValueProvider boundary_value);
} // namespace SimpleFluid::FVM::detail

#include "FVM/details/operators/AffineGradientStencils.ipp"
