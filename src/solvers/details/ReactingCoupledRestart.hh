/** @file ReactingCoupledRestart.hh
 * @brief Private coupled v14 portable restart coordinator for ReactingMixtureCoupler.
 */
#pragma once

#include "solvers/ReactingMixtureCoupler.hh"
#include "solvers/details/ReactingVentedSurface.hh"
#include "solvers/details/ReactingVesselThermal.hh"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace SimpleFluid::Reacting::reacting_coupled_restart_detail
{
struct SIMPLEFLUID_SOLVERS_LOCAL CouplerView
{
    LowMachMixtureSolver& flow;
    const ReactingMixtureOptions& options;
    LowMachMixtureSolver::PlanarMotion* motion = nullptr;
    const LowMachMixtureSolver::ControllerLease* lease = nullptr;
    reacting_surface_detail::ReactingVentedSurface* vented_surface = nullptr;
    reacting_vessel_thermal_detail::ReactingVesselThermal* vessel_thermal = nullptr;
    ReactingMixtureCoupler::Diagnostics& diagnostics;
    std::uint64_t& generation;
    const std::string& configuration_signature;
    std::function<void(const LowMachMixtureSolver::State&)> validate_cells;
};

struct SIMPLEFLUID_SOLVERS_LOCAL Access
{
    [[nodiscard]] static std::vector<std::byte> serialize(const CouplerView& view);
    static void restore(const CouplerView& view, std::span<const std::byte> payload);
};
} // namespace SimpleFluid::Reacting::reacting_coupled_restart_detail
