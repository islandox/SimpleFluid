#pragma once

#include "equations/LumpedInnerCavityCoupling.hh"

namespace SimpleFluid
{

/** Evaluate or advance a cavity driven by collectively sampled thermal fields.
 * Every rank participates, including ranks without local boundary faces.
 */
class SIMPLEFLUID_SOLVERS_EXPORT LumpedInnerCavityCouplingDriver
{
public:
    LumpedInnerCavityExchange evaluate(const LumpedInnerCavityModel& model, const InnerCavityFieldInput& input,
        std::span<const real_t> view_factors = {}) const;
    LumpedInnerCavityStep preview(const LumpedInnerCavityModel& model, real_t time_step,
        const InnerCavityFieldInput& input, std::span<const real_t> view_factors = {}) const;
    LumpedInnerCavityStep advance(LumpedInnerCavityModel& model, real_t time_step,
        const InnerCavityFieldInput& input, std::span<const real_t> view_factors = {}) const;
};

} // namespace SimpleFluid
