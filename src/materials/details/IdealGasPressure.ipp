#include "utils/Require.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace SimpleFluid::Reacting::mixture_thermodynamics_detail
{
SIMPLEFLUID_LOCAL inline bool finite(double value)
{
    return std::isfinite(value);
}

SIMPLEFLUID_LOCAL inline bool close(double a, double b, double tolerance)
{
    return std::abs(a - b) <= tolerance * std::max({1.0, std::abs(a), std::abs(b)});
}

SIMPLEFLUID_LOCAL inline void validate_input(double temperature, double pressure, std::span<const double> x,
    const ThermodynamicBounds& bounds, std::size_t species)
{
    require(finite(temperature) && finite(pressure) && temperature >= bounds.minimum_temperature &&
                temperature <= bounds.maximum_temperature && pressure >= bounds.minimum_pressure &&
                pressure <= bounds.maximum_pressure,
        "Mixture EOS state is outside its declared T/P range.");
    require(x.size() == species, "Mixture mole fractions do not match catalog.");
    double sum = 0;
    for (double value : x)
    {
        require(finite(value) && value >= 0 && value <= 1, "Mixture mole fraction is invalid.");
        sum += value;
    }
    require(close(sum, 1.0, 2e-12), "Mixture mole fractions must sum to one.");
}

SIMPLEFLUID_LOCAL inline void validate_scalars(const MixtureThermodynamicPoint& point, double temperature,
    double pressure, EOSKind kind, EnthalpyPressureDependence dependence)
{
    const std::array values{point.density, point.internal_energy, point.enthalpy, point.internal_energy_temperature,
        point.internal_energy_pressure, point.density_temperature, point.density_pressure, point.dynamic_viscosity,
        point.thermal_conductivity};
    require(std::all_of(values.begin(), values.end(), finite) && point.density > 0 &&
                point.internal_energy_temperature > 0 && point.density_pressure >= 0 &&
                (kind == EOSKind::Liquid || point.density_pressure > 0) && point.dynamic_viscosity >= 0 &&
                point.thermal_conductivity >= 0,
        "Mixture EOS returned invalid density, caloric derivative, or compressibility.");
    const double rho2 = point.density * point.density;
    require(close(point.enthalpy, point.internal_energy + pressure / point.density, 2e-11),
        "Mixture EOS violates h=e+p/rho.");
    const double expected_ep = (temperature * point.density_temperature + pressure * point.density_pressure) / rho2;
    require(close(point.internal_energy_pressure, expected_ep, 2e-11),
        "Mixture EOS pressure/temperature derivatives violate the caloric identity.");
    require(point.internal_energy_temperature - pressure * point.density_temperature / rho2 > 0,
        "Mixture EOS has nonpositive isobaric heat capacity.");
    if (point.density_pressure == 0)
        require(kind == EOSKind::Liquid && point.density_temperature == 0 && point.internal_energy_pressure == 0,
            "An incompressible liquid requires constant material volume and pressure-independent internal energy.");
    else
        require(point.internal_energy_temperature -
                        point.internal_energy_pressure * point.density_temperature / point.density_pressure >
                    0,
            "Mixture EOS has nonpositive isochoric heat capacity.");
    if (dependence == EnthalpyPressureDependence::PressureIndependent)
    {
        const double v = 1 / point.density, thermal = temperature * point.density_temperature / rho2;
        require(
            std::abs(v + thermal) <= 256 * std::numeric_limits<double>::epsilon() * (std::abs(v) + std::abs(thermal)),
            "EOS contradicts its immutable pressure-independent enthalpy capability.");
    }
}

SIMPLEFLUID_LOCAL inline void validate_fugacity(double fraction, double value)
{
    require(finite(value) && value >= 0 && (fraction == 0 || value > 0), "Mixture fugacity is invalid.");
}

SIMPLEFLUID_LOCAL inline void fill_ideal_fugacities(
    MixtureThermodynamicPoint& point, double pressure, std::span<const double> fractions)
{
    point.fugacities.reserve(fractions.size());
    for (const double fraction : fractions)
        point.fugacities.push_back(fraction * pressure);
}

inline IdealGasCaloricPoint::IdealGasCaloricPoint(const SpeciesCatalog& catalog,
    std::span<const IdealGasCaloricSpecies> caloric, double gas_constant, double temperature,
    std::span<const double> fractions)
    : d_temperature(temperature)
{
    double molecular_weight = 0, cv = 0, reference_e = 0, sensible_e = 0;
    for (std::size_t i = 0; i < fractions.size(); ++i)
    {
        molecular_weight += fractions[i] * catalog.species()[i].molarMass;
        cv += fractions[i] * caloric[i].molar_heat_capacity_v;
        reference_e += fractions[i] * caloric[i].reference_internal_energy;
        sensible_e +=
            fractions[i] * (caloric[i].molar_heat_capacity_v * (temperature - caloric[i].reference_temperature));
    }
    const double e = reference_e + sensible_e;
    const double h = reference_e + (sensible_e + gas_constant * temperature);
    d_molecular_weight = molecular_weight;
    d_internal_energy = e / molecular_weight;
    d_enthalpy = h / molecular_weight;
    d_cv = cv / molecular_weight;
    d_pressure_scale = gas_constant * temperature;
}

inline MixtureThermodynamicPoint IdealGasCaloricPoint::evaluate(double pressure) const
{
    const double rho = pressure * d_molecular_weight / d_pressure_scale;
    return {rho, d_internal_energy, d_enthalpy, d_cv, 0, -rho / d_temperature, rho / pressure, {}, {}};
}

} // namespace SimpleFluid::Reacting::mixture_thermodynamics_detail
