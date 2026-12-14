/** @file LowMachCarrierTransport.hh
 * @brief Canonical phase identity used for configuration checks and carrier grouping.
 */
#pragma once

#include "solvers/CarrierTransportPlan.hh"
#include "solvers/LowMachMixtureSolver.hh"

#include <cstddef>

namespace SimpleFluid::Reacting::low_mach_detail
{
SIMPLEFLUID_SOLVERS_LOCAL FVM::CarrierId resolved_carrier_identity(
    const LowMachMixtureSolver::PhaseRoleDescriptor& role, std::size_t phase_index);
} // namespace SimpleFluid::Reacting::low_mach_detail
