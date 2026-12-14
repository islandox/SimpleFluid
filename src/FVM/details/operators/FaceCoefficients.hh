/** @file FaceCoefficients.hh
 * @brief Interpolation, diffusion, and pressure coefficients on resolved face geometry.
 */
#pragma once

#include "FVM/FaceCoefficientInterpolation.hh"
#include "FVM/details/operators/MeshFaceGeometry.hh"
#include "utils/details/Binary64Arithmetic.hh"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace SimpleFluid::FVM::detail
{
/**
 * @brief Distance-weighted harmonic interpolation of a positive cell field
 *        to an interior face.
 *
 * A zero value on either side produces a zero face coefficient. Negative
 * values are invalid because they would hide a material-property bug by
 * silently removing diffusion at the face. If geometric cell-to-face distances
 * are unavailable, the ordinary harmonic mean is used.
 * @throws std::invalid_argument if either cell coefficient is negative.
 */
template<class MeshType>
inline auto harmonic_face_value(const MeshType& mesh, typename MeshType::local_ordinal_type face_lid,
    typename MeshType::local_ordinal_type cell_lid, typename MeshType::local_ordinal_type other_lid,
    typename MeshType::scalar_type cell_value, typename MeshType::scalar_type other_value) ->
    typename MeshType::scalar_type;

/**
 * @brief Field-based convenience overload for harmonic interpolation.
 *
 * Hot loops should prefer the scalar-value overload after acquiring one local
 * field view for the whole operator.
 */
template<class MeshType, class FieldType>
inline auto harmonic_face_value(const MeshType& mesh, typename MeshType::local_ordinal_type face_lid,
    typename MeshType::local_ordinal_type cell_lid, typename MeshType::local_ordinal_type other_lid,
    const FieldType& field) -> typename MeshType::scalar_type;

/**
 * @brief Distance-weighted linear interpolation of a non-negative cell field
 *        to an interior face.
 */
template<class MeshType>
inline auto linear_face_value(const MeshType& mesh, typename MeshType::local_ordinal_type face_lid,
    typename MeshType::local_ordinal_type cell_lid, typename MeshType::local_ordinal_type other_lid,
    typename MeshType::scalar_type cell_value, typename MeshType::scalar_type other_value) ->
    typename MeshType::scalar_type;

/**
 * @brief Interpolate a non-negative transport coefficient to an interior face.
 * @throws std::invalid_argument for an unknown interpolation selection or a
 *         negative coefficient.
 */
template<class MeshType>
inline auto face_coefficient_value(const MeshType& mesh, typename MeshType::local_ordinal_type face_lid,
    typename MeshType::local_ordinal_type cell_lid, typename MeshType::local_ordinal_type other_lid,
    typename MeshType::scalar_type cell_value, typename MeshType::scalar_type other_value,
    FaceCoefficientInterpolation interpolation) -> typename MeshType::scalar_type;

/**
 * @brief Compute the diffusion coefficient at an interior face for a
 *        two-point flux approximation.
 *
 * @tparam MeshType The mesh type.
 * @param mesh The computational mesh.
 * @param face_lid Local ID of the interior face.
 * @param cell_lid Local ID of the cell on one side.
 * @param other_lid Local ID of the cell on the opposite side.
 * @param diffusivity Constant scalar diffusivity.
 * @return The diffusion flux coefficient for the face.
 * @throws std::runtime_error if the two cell centers are coincident.
 */
template<class MeshType>
inline auto interior_diffusion_coefficient(const MeshType& mesh, typename MeshType::local_ordinal_type face_lid,
    typename MeshType::local_ordinal_type cell_lid, typename MeshType::local_ordinal_type other_lid,
    typename MeshType::scalar_type diffusivity) -> typename MeshType::scalar_type;

/**
 * @brief Compute the diffusion coefficient at a boundary face for a
 *        two-point flux approximation.
 *
 * @tparam MeshType The mesh type.
 * @param mesh The computational mesh.
 * @param face_lid Local ID of the boundary face.
 * @param cell_lid Local ID of the adjacent owned cell.
 * @param diffusivity Constant scalar diffusivity.
 * @return The diffusion flux coefficient, or zero if the cell and face
 *         centroids coincide.
 */
template<class MeshType>
inline auto boundary_diffusion_coefficient(const MeshType& mesh, typename MeshType::local_ordinal_type face_lid,
    typename MeshType::local_ordinal_type cell_lid, typename MeshType::scalar_type diffusivity) ->
    typename MeshType::scalar_type;

/** @brief Pressure face-area projection with a cancellation-sensitive path near tangency. */
template<class VectorType> inline auto pressure_area_projection(const VectorType& area, const VectorType& delta);

/** @brief Pressure implicit coefficient across an interior or periodic face. */
template<class MeshType>
inline auto interior_pressure_coefficient(const MeshType& mesh, typename MeshType::local_ordinal_type face_lid,
    typename MeshType::local_ordinal_type cell_lid, typename MeshType::local_ordinal_type other_lid) ->
    typename MeshType::scalar_type;

/** @brief Pressure implicit coefficient between a cell and a boundary face. */
template<class MeshType>
inline auto boundary_pressure_coefficient(const MeshType& mesh, typename MeshType::local_ordinal_type face_lid,
    typename MeshType::local_ordinal_type cell_lid) -> typename MeshType::scalar_type;

/** @brief Fraction of the Dirichlet conductance retained by a normalized Robin condition. */
template<class MeshType>
inline auto robin_boundary_weight(const MeshType& mesh, typename MeshType::local_ordinal_type face_lid,
    typename MeshType::local_ordinal_type cell_lid, typename MeshType::scalar_type coefficient) ->
    typename MeshType::scalar_type;
} // namespace SimpleFluid::FVM::detail

#include "FVM/details/operators/FaceCoefficients.ipp"
