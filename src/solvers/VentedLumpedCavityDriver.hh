#pragma once

#include "equations/VentedLumpedCavityModel.hh"
#include "utils/export_helper.hh"

namespace SimpleFluid
{
/** Implicit sensible-heat advancement for an ambient-pressure vented cavity.
 * Preview leaves the accepted state intact, including on failure. Advance
 * commits only successful steps. Scalar inputs require caller-owned MPI reductions.
 */
class VentedLumpedCavityDriver
{
public:
    SIMPLEFLUID_SOLVERS_EXPORT VentedLumpedCavityStep preview(const VentedLumpedCavityModel& model,
        real_t time_step, real_t new_volume, std::span<const InnerCavitySurface> surfaces) const;

    SIMPLEFLUID_SOLVERS_EXPORT VentedLumpedCavityStep advance(VentedLumpedCavityModel& model,
        real_t time_step, real_t new_volume, std::span<const InnerCavitySurface> surfaces) const;
};
} // namespace SimpleFluid
