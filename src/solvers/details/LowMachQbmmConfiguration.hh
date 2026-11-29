/** @file LowMachQbmmConfiguration.hh
 * @brief Private reacting-controller configuration checks and phase-binding queries.
 */
#pragma once

#include "equations/QbmmBulkGasPool.hh"
#include "solvers/ReactingMixtureCoupler.hh"
#include "utils/export_helper.hh"
#include <cstddef>
#include <memory>

namespace SimpleFluid::Reacting::qbmm_configuration_detail
{
SIMPLEFLUID_SOLVERS_LOCAL inline SpeciesPhase compartment(const MixturePhaseBinding& binding, std::size_t species)
{
    return binding.species_phases.empty() ? binding.phase : binding.species_phases.at(species);
}
SIMPLEFLUID_SOLVERS_LOCAL inline bool passive_bulk_gas(const LowMachMixtureSolver& flow, std::size_t phase)
{
    const auto& pool = flow.options().qbmm_bulk_gas_pool;
    return pool && phase != pool->phase_index() &&
           flow.options().phase_roles.at(phase).role == LowMachMixtureSolver::PhaseRole::BulkGas;
}

SIMPLEFLUID_SOLVERS_LOCAL bool capillary_transport_only(
    const LowMachMixtureSolver& flow, const ReactingMixtureOptions& options);

SIMPLEFLUID_SOLVERS_LOCAL std::shared_ptr<const InterphaseConfiguration> configure_qbmm_sources(
    const LowMachMixtureSolver& flow, ReactingMixtureOptions& options);
} // namespace SimpleFluid::Reacting::qbmm_configuration_detail
