#pragma once

#include "equations/GrayDiffuseEnclosure.hh"

namespace SimpleFluid
{
/** Solves the shifted gray diffuse radiosity equation with reusable LU factors. */
class GrayDiffuseEnclosureDriver
{
public:
    SIMPLEFLUID_SOLVERS_EXPORT GrayDiffuseEnclosureDriver(std::vector<real_t> areas,
        std::vector<real_t> exchange_areas, std::vector<real_t> emissivities);

    /** Input is sigma*(area-weighted mean T^4 - T_reference^4), W/m2.
     * The common reference is sigma*T_reference^4. Shifted outputs preserve
     * near-equilibrium differences and heat rates use only shifted radiosities.
     */
    SIMPLEFLUID_SOLVERS_EXPORT GrayDiffuseEnclosureResult evaluate(
        std::span<const real_t> blackbody_emissive_power_delta_Wm2, real_t reference_blackbody = 0.0) const;

    /** Cached-LU 1-norm condition estimate for conservatively screened matrices.
     * Screening failures use the inverse-column metric.
     */
    real_t reciprocal_condition_number() const noexcept { return reciprocal_condition_; }
    std::size_t size() const noexcept { return equation_.size(); }

private:
    GrayDiffuseEnclosure equation_;
    std::vector<real_t> lu_;
    std::vector<int> pivots_;
    real_t reciprocal_condition_ = 0.0;
};
} // namespace SimpleFluid
