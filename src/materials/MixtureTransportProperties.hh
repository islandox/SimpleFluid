/** @file MixtureTransportProperties.hh
 * @brief Mesh-free phase composition and mixture viscosity evaluation.
 */
#pragma once

#include "materials/PhaseThermodynamics.hh"
#include "utils/export_helper.hh"

#include <cmath>
#include <cstddef>
#include <functional>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace SimpleFluid::Reacting::mixture_transport_detail
{
SIMPLEFLUID_EQUATIONS_LOCAL inline std::vector<double> fractions(const PhaseThermalState& phase)
{
    const double n = std::accumulate(phase.moles.begin(), phase.moles.end(), 0.0);
    auto x = phase.moles;
    for (double& value : x)
        value = n > 0 ? value / n : 0;
    return x;
}

SIMPLEFLUID_EQUATIONS_LOCAL inline double dynamic_viscosity(std::span<const PhaseThermalState> phases,
    std::span<const double> volumes,
    const std::function<double(std::span<const PhaseThermalState>, std::span<const double>)>&
        evaluate_mixture_viscosity,
    std::span<const double> recovered_viscosities)
{
    double viscosity = 0;
    if (evaluate_mixture_viscosity)
        viscosity = evaluate_mixture_viscosity(phases, volumes);
    else
    {
        size_t populated = 0;
        for (size_t a = 0; a < phases.size(); ++a)
            if (volumes[a] > 0)
            {
                const auto& phase = phases[a];
                const double phase_viscosity =
                    recovered_viscosities.empty()
                        ? phase.thermodynamics->evaluate(phase.temperature, phase.absolute_pressure, fractions(phase))
                              .dynamic_viscosity
                        : recovered_viscosities[a];
                if (++populated == 1)
                    viscosity = phase_viscosity;
                else if (phase_viscosity != 0 || viscosity != 0)
                    throw std::invalid_argument(
                        "Multiphase viscous flow requires a supplied mixture-viscosity closure.");
            }
    }
    if (!std::isfinite(viscosity) || viscosity < 0)
        throw std::invalid_argument("Invalid supplied mixture viscosity.");
    return viscosity;
}
} // namespace SimpleFluid::Reacting::mixture_transport_detail
