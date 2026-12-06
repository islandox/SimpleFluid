#pragma once

#include "materials/PhaseThermodynamics.hh"
#include "utils/export_helper.hh"

#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace SimpleFluid::Reacting::phase_composition_detail
{
SIMPLEFLUID_LOCAL inline void require(bool condition, const char* message)
{
    if (!condition)
        throw std::invalid_argument(message);
}

SIMPLEFLUID_LOCAL inline bool finite(double value)
{
    return std::isfinite(value);
}

struct Composition
{
    std::vector<double> fractions;
    double mass = 0, amount = 0;
};

SIMPLEFLUID_LOCAL inline Composition composition(const SpeciesCatalog& catalog, std::span<const double> moles)
{
    require(moles.size() == catalog.species().size(), "Phase composition does not match its species catalog.");
    Composition result;
    result.fractions.resize(moles.size());
    for (std::size_t i = 0; i < moles.size(); ++i)
    {
        require(finite(moles[i]) && moles[i] >= 0, "Phase moles must be finite and nonnegative.");
        result.amount += moles[i];
        result.mass += moles[i] * catalog.species()[i].molarMass;
    }
    require(finite(result.amount) && finite(result.mass), "Phase mass/amount overflow.");
    if (result.amount > 0)
        for (std::size_t i = 0; i < moles.size(); ++i)
            result.fractions[i] = moles[i] / result.amount;
    return result;
}

SIMPLEFLUID_LOCAL inline void validate_phase(const PhaseThermalState& phase)
{
    require(static_cast<bool>(phase.thermodynamics), "Phase EOS is null.");
    require(finite(phase.internal_energy), "Phase internal energy must be finite.");
    const auto c = composition(phase.thermodynamics->catalog(), phase.moles);
    require(c.amount > 0 || (phase.internal_energy == 0 && phase.temperature == 0),
        "An empty phase must have exactly zero energy and temperature.");
    const auto& b = phase.thermodynamics->bounds();
    require(finite(phase.absolute_pressure) && phase.absolute_pressure >= b.minimum_pressure &&
                phase.absolute_pressure <= b.maximum_pressure,
        "Phase pressure is outside its EOS range.");
}
} // namespace SimpleFluid::Reacting::phase_composition_detail
