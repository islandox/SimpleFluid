/** @file QbmmCapillaryGasSamples.hh
 * @brief Private gas evaluation reuse at a fixed thermal replay anchor.
 */
#pragma once

#include "MoM/QbmmCapillaryThermodynamics.hh"

namespace SimpleFluid::Reacting::qbmm_capillary_detail
{
struct CapillaryPressurePoints
{
    struct Entry
    {
        double pressure = 0;
        MixtureThermodynamicPoint point;
    };
    Entry seed, lower, upper, midpoint;
};

/** One anchor's EOS, temperature and borrowed composition stay fixed through all mass trials. */
class SIMPLEFLUID_SOLVERS_LOCAL CapillaryGasSamples
{
public:
    CapillaryGasSamples(const MixtureThermodynamics& gas, std::span<const double> fractions, double temperature);

    [[nodiscard]] QbmmCapillaryNodeState solve(const SurfaceTensionLaw& surface_tension, double mass, double count,
        double carrier_pressure, const QbmmCapillaryBranchOptions& branch, QbmmCapillaryEnergyBasis basis);

private:
    const MixtureThermodynamics& d_gas;
    const std::span<const double> d_fractions;
    const double d_temperature;
    std::optional<CapillaryPressurePoints> d_points;
};
} // namespace SimpleFluid::Reacting::qbmm_capillary_detail
