#pragma once

#include "materials/MixtureThermodynamics.hh"

#include <cstddef>
#include <span>

namespace SimpleFluid::Reacting::mixture_thermodynamics_detail
{
SIMPLEFLUID_LOCAL inline void validate_input(double temperature, double pressure, std::span<const double> x,
    const ThermodynamicBounds& bounds, std::size_t species);
SIMPLEFLUID_LOCAL inline void validate_scalars(const MixtureThermodynamicPoint& point, double temperature,
    double pressure, EOSKind kind, EnthalpyPressureDependence dependence);
SIMPLEFLUID_LOCAL inline void validate_fugacity(double fraction, double value);
SIMPLEFLUID_LOCAL inline void fill_ideal_fugacities(
    MixtureThermodynamicPoint& point, double pressure, std::span<const double> fractions);

/** Composition and temperature terms shared by the ordinary ideal EOS and capillary pressure trials. */
class SIMPLEFLUID_LOCAL IdealGasCaloricPoint
{
public:
    IdealGasCaloricPoint(const SpeciesCatalog& catalog, std::span<const IdealGasCaloricSpecies> caloric,
        double gas_constant, double temperature, std::span<const double> fractions);

    [[nodiscard]] MixtureThermodynamicPoint evaluate(double pressure) const;

private:
    const double d_temperature;
    double d_molecular_weight, d_internal_energy, d_enthalpy, d_cv, d_pressure_scale;
};
} // namespace SimpleFluid::Reacting::mixture_thermodynamics_detail

#include "materials/details/IdealGasPressure.ipp"
