#pragma once

#include "dataclass/typedefs.hh"
#include "utils/export_helper.hh"

#include <span>
#include <vector>

namespace SimpleFluid
{
struct GrayDiffuseEnclosureResult
{
    std::vector<real_t> radiosity_delta, irradiation_delta;
    std::vector<real_t> radiosity, irradiation;
    std::vector<real_t> outward_heat_rate; ///< W; each pair contributes opposite heat rates.
    real_t equation_residual = 0.0; ///< Maximum absolute shifted radiosity residual, W/m2.
};

/** Closed diffuse-gray enclosure with transparent, nonparticipating gas.
 * Exchange areas C_ij=A_i F_ij are row-major, symmetric, nonnegative and
 * sum to A_i in every row. Emissivity is uniform within each patch.
 * The enclosure supplies the coefficients and physical balances for shifted radiosity.
 */
class GrayDiffuseEnclosure
{
public:
    SIMPLEFLUID_EQUATIONS_EXPORT GrayDiffuseEnclosure(std::vector<real_t> areas, std::vector<real_t> exchange_areas,
        std::vector<real_t> emissivities);

    SIMPLEFLUID_EQUATIONS_EXPORT static real_t blackbody_delta(real_t temperature, real_t reference_temperature);
    std::size_t size() const noexcept { return areas_.size(); }

    /// Column-major radiosity coefficients in patch order.
    std::span<const real_t> matrix() const noexcept { return matrix_; }

private:
    friend class GrayDiffuseEnclosureDriver;

    SIMPLEFLUID_EQUATIONS_LOCAL std::vector<real_t> make_rhs(std::span<const real_t> emission,
        real_t reference_blackbody) const;
    SIMPLEFLUID_EQUATIONS_LOCAL GrayDiffuseEnclosureResult evaluate_radiosity(std::span<const real_t> rhs,
        std::vector<real_t> radiosity_delta, real_t reference_blackbody) const;

    std::vector<real_t> areas_, exchange_, emissivities_, matrix_;
};
} // namespace SimpleFluid
