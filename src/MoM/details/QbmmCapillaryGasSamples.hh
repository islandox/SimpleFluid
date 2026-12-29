/** @file QbmmCapillaryGasSamples.hh
 * @brief Private gas evaluation reuse at a fixed thermal replay anchor.
 */
#pragma once

#include "MoM/QbmmCapillaryThermodynamics.hh"
#include "materials/details/IdealGasPressure.hh"
#include "utils/details/FloatingPointMode.hh"

namespace SimpleFluid::Reacting::qbmm_capillary_detail
{
// An unknown mode or any observed transition permanently disqualifies reuse.
inline void observe_rounding(int* mode) noexcept
{
    if (mode && *mode >= 0 && detail::floating_point_mode() != *mode)
        *mode = -1;
}

struct SIMPLEFLUID_SOLVERS_LOCAL CapillaryPressurePoints
{
    struct Entry
    {
        double pressure = 0;
        MixtureThermodynamicPoint point;
    };
    explicit CapillaryPressurePoints(BuiltinIdealGasIdentity identity) : ideal(identity) {}

    BuiltinIdealGasIdentity ideal;
    std::optional<mixture_thermodynamics_detail::IdealGasCaloricPoint> prepared;
    Entry seed, lower, upper, midpoint;
};

/** One anchor's EOS, temperature and borrowed composition stay fixed through all mass trials. */
class SIMPLEFLUID_SOLVERS_LOCAL CapillaryGasSamples
{
public:
    CapillaryGasSamples(const MixtureThermodynamics& gas, std::span<const double> fractions, double temperature,
        bool reuse_pressure_points = true);

    [[nodiscard]] QbmmCapillaryNodeState solve(const SurfaceTensionLaw& surface_tension, double mass, double count,
        double carrier_pressure, const QbmmCapillaryBranchOptions& branch, QbmmCapillaryEnergyBasis basis,
        int* rounding);

private:
    const MixtureThermodynamics& d_gas;
    const std::span<const double> d_fractions;
    const double d_temperature;
    std::optional<CapillaryPressurePoints> d_points;
};
} // namespace SimpleFluid::Reacting::qbmm_capillary_detail
