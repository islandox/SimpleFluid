#pragma once

#include "materials/SpeciesState.hh"

namespace SimpleFluid::Reacting::species_state_detail
{
constexpr bool valid_phase(SpeciesPhase phase)
{
    return static_cast<std::size_t>(phase) < 4;
}

[[nodiscard]] SIMPLEFLUID_LOCAL std::size_t compartment_index(const SpeciesCatalog& catalog,
    const CellSpeciesState& state, SpeciesId species, SpeciesPhase phase, std::string_view population);
} // namespace SimpleFluid::Reacting::species_state_detail
