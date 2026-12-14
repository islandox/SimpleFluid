/** @file ReactingSpeciesArithmetic.hh
 * @brief Arithmetic shared by the compiled reacting species providers.
 */
#pragma once

#include "equations/ReactingGasModel.hh"
#include "utils/Require.hh"
#include "utils/details/Binary64Arithmetic.hh"

namespace SimpleFluid::reacting_species_detail
{
using ::SimpleFluid::require;

SIMPLEFLUID_EQUATIONS_LOCAL bool add_transport_inventory(detail::binary64::Sum& sum, double field, double measure);
SIMPLEFLUID_EQUATIONS_LOCAL double narrow(double value);
SIMPLEFLUID_EQUATIONS_LOCAL double shifted_pressure(double pressure, double offset, double prior);
SIMPLEFLUID_EQUATIONS_LOCAL std::vector<double> composition(std::span<const double> amounts);
SIMPLEFLUID_EQUATIONS_LOCAL double total(std::span<const double> amounts);
SIMPLEFLUID_EQUATIONS_LOCAL double mass(const Reacting::SpeciesCatalog& catalog, std::span<const double> amounts);
SIMPLEFLUID_EQUATIONS_LOCAL double reference_gas_volume(
    const Reacting::BoussReferenceVolume& reference, std::span<const double> moles);
SIMPLEFLUID_EQUATIONS_LOCAL double gas_volume(const ReactingGasOptions& options,
    const Reacting::SpeciesCatalog& catalog, double temperature, double pressure, std::span<const double> moles);
SIMPLEFLUID_EQUATIONS_LOCAL std::uint64_t configuration_signature(const ReactingGasOptions& options);
SIMPLEFLUID_EQUATIONS_LOCAL double liquid_density(
    const ReactingGasOptions& options, double temperature, double pressure, std::span<const double> moles);
SIMPLEFLUID_EQUATIONS_LOCAL Reacting::CellSpeciesState zero_like(const Reacting::CellSpeciesState& state);

/** Check donor-scaled material and number agreement between a full step and two half steps. */
SIMPLEFLUID_EQUATIONS_LOCAL bool population_stage_accurate(const Reacting::SpeciesCatalog& catalog,
    const Reacting::CellSpeciesState& initial, std::span<const BubbleGasPhysics::PopulationNumberState> initialNumbers,
    const BubbleGasPhysics::MultispeciesPopulationResult& coarse,
    const BubbleGasPhysics::MultispeciesPopulationResult& fine, double tolerance, double stepFraction);
} // namespace SimpleFluid::reacting_species_detail
