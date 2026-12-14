/**
 * @file PlanarFreeSurfaceInternal.hh
 * @brief Common validation for private planar free-surface implementations.
 */
#pragma once

#include "equations/PlanarFreeSurfaceClosure.hh"
#include <cmath>

namespace SimpleFluid::detail::planar_free_surface
{
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL inline bool finite_positive(real_t value) noexcept
{
    return std::isfinite(value) && value > 0.0;
}

SIMPLEFLUID_EQUATIONS_LOCAL void validate_headspace_options(const HeadspaceOptions& headspace);
} // namespace SimpleFluid::detail::planar_free_surface
