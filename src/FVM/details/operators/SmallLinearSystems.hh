/** @file SmallLinearSystems.hh
 * @brief Inline component access and small normal-system assembly and solves.
 */
#pragma once

#include "geometry/MeshUtils.hh"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>

namespace SimpleFluid::FVM::detail
{
/**
 * @brief Return a mutable reference to a component of a 3-D vector.
 *
 * @param vector The vector to index.
 * @param index Component index (0, 1, or 2).
 * @return Mutable reference to the requested component.
 */
inline real_t& component(MeshUtils::Vec3& vector, size_t index)
{
    return vector.component(index);
}

/**
 * @brief Return a const value of a component of a 3-D vector.
 *
 * @param vector The vector to index.
 * @param index Component index (0, 1, or 2).
 * @return Value of the requested component.
 */
inline real_t component_value(const MeshUtils::Vec3& vector, size_t index)
{
    return vector.component(index);
}

/** @brief Add a direction's outer product to the upper triangle in place. */
template<class Vector>
inline void accumulate_normal_matrix(std::array<std::array<real_t, 3>, 3>& normal, const Vector& direction);

/** @brief Copy the accumulated upper triangle to the lower triangle before solving. */
inline void mirror_normal_matrix(std::array<std::array<real_t, 3>, 3>& normal);

/**
 * @brief Solve a symmetric positive-semidefinite 3x3 system with a
 *        Moore-Penrose pseudoinverse.
 *
 * Least-squares gradient normal matrices become rank deficient on
 * one-cell-thick or one-dimensional meshes. Jacobi diagonalization retains
 * the resolvable in-plane components and sets null-space components to zero.
 */
inline MeshUtils::Vec3 solve_symmetric_3x3_pseudoinverse(
    const std::array<std::array<real_t, 3>, 3>& input, const MeshUtils::Vec3& rhs);

/**
 * @brief Solve a 3×3 linear system Ax = b using Gaussian elimination with
 *        partial pivoting.
 *
 * @param[in,out] a The 3×3 coefficient matrix, modified in place.
 * @param[in,out] b The right-hand-side vector; on output contains the
 *        solution x.
 * @return The solution vector. Rank-deficient symmetric normal systems use
 *         a Moore-Penrose pseudoinverse.
 */
inline MeshUtils::Vec3 solve_3x3(std::array<std::array<real_t, 3>, 3>& a, MeshUtils::Vec3& b);
} // namespace SimpleFluid::FVM::detail

#include "FVM/details/operators/SmallLinearSystems.ipp"
