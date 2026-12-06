#pragma once

#include "equations/LumpedInnerCavityModel.hh"

namespace SimpleFluid
{

/** Backward-Euler mass and internal-energy solve with coefficients frozen at
 * the accepted air temperature. Scalar-surface operations leave MPI handling
 * to the caller. A preview leaves the model unchanged.
 */
class SIMPLEFLUID_SOLVERS_EXPORT LumpedInnerCavityDriver
{
public:
    LumpedInnerCavityExchange evaluate(const LumpedInnerCavityModel& model,
        std::span<const InnerCavitySurface> surfaces, std::span<const real_t> view_factors = {}) const;
    LumpedInnerCavityStep preview(const LumpedInnerCavityModel& model, real_t time_step,
        std::span<const InnerCavitySurface> surfaces, std::span<const real_t> view_factors = {}) const;
    LumpedInnerCavityStep advance(LumpedInnerCavityModel& model, real_t time_step,
        std::span<const InnerCavitySurface> surfaces, std::span<const real_t> view_factors = {}) const;

private:
    friend class LumpedInnerCavityCouplingDriver;

    SIMPLEFLUID_SOLVERS_LOCAL static std::vector<LumpedInnerCavityModel::PreparedSurface> prepare(
        const LumpedInnerCavityModel& model, std::span<const cavity_detail::SurfaceSample> surfaces,
        std::span<const real_t> factors);
    SIMPLEFLUID_SOLVERS_LOCAL static real_t implicit_mass(const LumpedInnerCavityOptions& options, real_t temperature,
        real_t old_mass, real_t dt, std::span<const cavity_detail::SurfaceSample> surfaces,
        std::span<const LumpedInnerCavityModel::PreparedSurface> prepared);
    SIMPLEFLUID_SOLVERS_LOCAL static LumpedInnerCavityExchange evaluate_samples(const LumpedInnerCavityModel& model,
        std::span<const cavity_detail::SurfaceSample> surfaces, std::span<const real_t> factors);
    SIMPLEFLUID_SOLVERS_LOCAL static LumpedInnerCavityStep preview_samples(const LumpedInnerCavityModel& model,
        real_t time_step, std::span<const cavity_detail::SurfaceSample> surfaces, std::span<const real_t> factors);
};

} // namespace SimpleFluid
