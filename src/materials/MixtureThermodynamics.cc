#include "materials/MixtureThermodynamics.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace SimpleFluid::Reacting
{
namespace
{
void require(bool condition, const char* message)
{
    if (!condition)
        throw std::invalid_argument(message);
}

bool finite(double value)
{
    return std::isfinite(value);
}

struct IdealGasEvaluator
{
    std::shared_ptr<const SpeciesCatalog> catalog;
    std::vector<IdealGasCaloricSpecies> caloric;
    double gas_constant;
    MixtureTransportEvaluator transport;

    MixtureThermodynamicPoint operator()(double t, double p, std::span<const double> x) const
    {
        double molecular_weight = 0, cv = 0, reference_e = 0, sensible_e = 0;
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            molecular_weight += x[i] * catalog->species()[i].molarMass;
            cv += x[i] * caloric[i].molar_heat_capacity_v;
            reference_e += x[i] * caloric[i].reference_internal_energy;
            sensible_e += x[i] * (caloric[i].molar_heat_capacity_v * (t - caloric[i].reference_temperature));
        }
        const double e = reference_e + sensible_e;
        const double h = reference_e + (sensible_e + gas_constant * t);
        const double rho = p * molecular_weight / (gas_constant * t);
        MixtureThermodynamicPoint result{
            rho, e / molecular_weight, h / molecular_weight, cv / molecular_weight, 0, -rho / t, rho / p, {}, {}};
        if (transport)
            std::tie(result.dynamic_viscosity, result.thermal_conductivity) = transport(t, p, x);
        for (double fraction : x)
            result.fugacities.push_back(fraction * p);
        return result;
    }
};

void validate_bounds(const ThermodynamicBounds& b)
{
    require(finite(b.minimum_temperature) && finite(b.maximum_temperature) && finite(b.minimum_pressure) &&
                finite(b.maximum_pressure) && b.minimum_temperature > 0 &&
                b.maximum_temperature > b.minimum_temperature && b.minimum_pressure > 0 &&
                b.maximum_pressure > b.minimum_pressure,
        "Mixture EOS requires finite positive temperature/pressure validity intervals.");
}

bool close(double a, double b, double tolerance = 2e-10)
{
    return std::abs(a - b) <= tolerance * std::max({1.0, std::abs(a), std::abs(b)});
}
} // namespace

MixtureThermodynamics::MixtureThermodynamics(std::shared_ptr<const SpeciesCatalog> catalog, ThermodynamicBounds bounds,
    EOSKind kind, Evaluator evaluator, EnergyConvention convention, ChemicalPotentialEvaluator chemical_potentials)
    : MixtureThermodynamics(std::move(catalog), bounds, kind, EnthalpyPressureDependence::Unspecified,
          std::move(evaluator), convention, std::move(chemical_potentials))
{
}

MixtureThermodynamics::MixtureThermodynamics(std::shared_ptr<const SpeciesCatalog> catalog, ThermodynamicBounds bounds,
    EOSKind kind, EnthalpyPressureDependence dependence, Evaluator evaluator, EnergyConvention convention,
    ChemicalPotentialEvaluator chemical_potentials)
    : catalog_(std::move(catalog)), bounds_(bounds), kind_(kind), enthalpy_pressure_dependence_(dependence),
      evaluator_(std::move(evaluator)), convention_(convention), chemical_potentials_(std::move(chemical_potentials))
{
    require(static_cast<bool>(catalog_) && !catalog_->species().empty(), "Mixture EOS species catalog is empty.");
    require(kind_ == EOSKind::Liquid || kind_ == EOSKind::Gas, "Unknown mixture EOS kind.");
    require(convention_ == EnergyConvention::SensibleEnergy || convention_ == EnergyConvention::IncludesFormationEnergy,
        "Unknown mixture caloric energy convention.");
    require(enthalpy_pressure_dependence_ == EnthalpyPressureDependence::Unspecified ||
                enthalpy_pressure_dependence_ == EnthalpyPressureDependence::PressureIndependent,
        "Unknown immutable enthalpy-pressure capability.");
    validate_bounds(bounds_);
    require(static_cast<bool>(evaluator_), "Mixture EOS callback is null.");
}

EnthalpyPressureDependence MixtureThermodynamics::enthalpy_pressure_dependence() const noexcept
{
    return enthalpy_pressure_dependence_;
}

const ThermodynamicBounds& MixtureThermodynamics::bounds() const noexcept
{
    return bounds_;
}
const SpeciesCatalog& MixtureThermodynamics::catalog() const noexcept
{
    return *catalog_;
}
EOSKind MixtureThermodynamics::kind() const noexcept
{
    return kind_;
}
EnergyConvention MixtureThermodynamics::energy_convention() const noexcept
{
    return convention_;
}

std::optional<BuiltinIdealGasIdentity> MixtureThermodynamics::builtin_ideal_gas_identity() const noexcept
{
    const auto* ideal = evaluator_.target<IdealGasEvaluator>();
    if (!ideal || chemical_potentials_)
        return std::nullopt;
    return BuiltinIdealGasIdentity{ideal->caloric, ideal->gas_constant, bool(ideal->transport)};
}

MixtureThermodynamicPoint MixtureThermodynamics::evaluate(
    double temperature, double pressure, std::span<const double> x) const
{
    require(finite(temperature) && finite(pressure) && temperature >= bounds_.minimum_temperature &&
                temperature <= bounds_.maximum_temperature && pressure >= bounds_.minimum_pressure &&
                pressure <= bounds_.maximum_pressure,
        "Mixture EOS state is outside its declared T/P range.");
    require(x.size() == catalog_->species().size(), "Mixture mole fractions do not match catalog.");
    double sum = 0;
    for (double value : x)
    {
        require(finite(value) && value >= 0 && value <= 1, "Mixture mole fraction is invalid.");
        sum += value;
    }
    require(close(sum, 1.0, 2e-12), "Mixture mole fractions must sum to one.");
    auto point = evaluator_(temperature, pressure, x);
    const std::array values{point.density, point.internal_energy, point.enthalpy, point.internal_energy_temperature,
        point.internal_energy_pressure, point.density_temperature, point.density_pressure, point.dynamic_viscosity,
        point.thermal_conductivity};
    require(std::all_of(values.begin(), values.end(), finite) && point.density > 0 &&
                point.internal_energy_temperature > 0 && point.density_pressure >= 0 &&
                (kind_ == EOSKind::Liquid || point.density_pressure > 0) && point.dynamic_viscosity >= 0 &&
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
        require(kind_ == EOSKind::Liquid && point.density_temperature == 0 && point.internal_energy_pressure == 0,
            "An incompressible liquid requires constant material volume and pressure-independent internal energy.");
    else
        require(point.internal_energy_temperature -
                        point.internal_energy_pressure * point.density_temperature / point.density_pressure >
                    0,
            "Mixture EOS has nonpositive isochoric heat capacity.");
    if (enthalpy_pressure_dependence_ == EnthalpyPressureDependence::PressureIndependent)
    {
        const double v = 1 / point.density, thermal = temperature * point.density_temperature / rho2;
        require(
            std::abs(v + thermal) <= 256 * std::numeric_limits<double>::epsilon() * (std::abs(v) + std::abs(thermal)),
            "EOS contradicts its immutable pressure-independent enthalpy capability.");
    }
    if (chemical_potentials_)
        point.chemical_potentials = chemical_potentials_(temperature, pressure, x);
    if (!point.fugacities.empty())
    {
        require(point.fugacities.size() == x.size(), "Mixture fugacities do not match catalog.");
        for (std::size_t i = 0; i < x.size(); ++i)
            require(finite(point.fugacities[i]) && point.fugacities[i] >= 0 && (x[i] == 0 || point.fugacities[i] > 0),
                "Mixture fugacity is invalid.");
    }
    if (!point.chemical_potentials.empty())
        require(point.chemical_potentials.size() == x.size() &&
                    std::all_of(point.chemical_potentials.begin(), point.chemical_potentials.end(), finite),
            "Mixture chemical potentials are invalid.");
    require(kind_ != EOSKind::Gas || !point.fugacities.empty() || !point.chemical_potentials.empty(),
        "Gas EOS must supply species fugacities or an explicit chemical-potential hook.");
    return point;
}

std::shared_ptr<const MixtureThermodynamics> make_ideal_gas_mixture(std::shared_ptr<const SpeciesCatalog> catalog,
    std::vector<IdealGasCaloricSpecies> caloric, ThermodynamicBounds bounds, EnergyConvention convention,
    double gas_constant, MixtureTransportEvaluator transport)
{
    require(static_cast<bool>(catalog) && caloric.size() == catalog->species().size(),
        "Ideal gas caloric properties must match catalog.");
    require(finite(gas_constant) && gas_constant > 0, "Ideal gas constant must be positive.");
    for (const auto& species : caloric)
        require(finite(species.molar_heat_capacity_v) && species.molar_heat_capacity_v > 0 &&
                    finite(species.reference_temperature) && species.reference_temperature > 0 &&
                    finite(species.reference_internal_energy),
            "Ideal gas caloric properties are invalid.");
    auto evaluate = IdealGasEvaluator{catalog, std::move(caloric), gas_constant, std::move(transport)};
    return std::make_shared<const MixtureThermodynamics>(std::move(catalog), bounds, EOSKind::Gas,
        EnthalpyPressureDependence::PressureIndependent, std::move(evaluate), convention);
}

std::shared_ptr<const MixtureThermodynamics> make_linear_compressible_mixture_liquid(
    std::shared_ptr<const SpeciesCatalog> catalog, ThermodynamicBounds bounds,
    LiquidMixturePropertyEvaluator properties, EnergyConvention convention)
{
    require(static_cast<bool>(properties), "Liquid mixture property callback is null.");
    auto evaluate = [properties = std::move(properties)](double t, double p, std::span<const double> x)
    {
        const auto q = properties(x);
        const std::array values{q.reference_temperature, q.reference_pressure, q.reference_density,
            q.isobaric_heat_capacity, q.thermal_expansion, q.compressibility, q.reference_internal_energy,
            q.dynamic_viscosity, q.thermal_conductivity};
        require(std::all_of(values.begin(), values.end(), finite) && q.reference_temperature > 0 &&
                    q.reference_pressure > 0 && q.reference_density > 0 && q.isobaric_heat_capacity > 0 &&
                    q.compressibility >= 0 && (q.compressibility > 0 || q.thermal_expansion == 0) &&
                    q.dynamic_viscosity >= 0 && q.thermal_conductivity >= 0,
            "Liquid mixture supplied properties are invalid.");
        const double v0 = 1.0 / q.reference_density;
        const double dp = p - q.reference_pressure;
        const double v = v0 * (1 + q.thermal_expansion * (t - q.reference_temperature) - q.compressibility * dp);
        require(v > 0 && finite(v), "Linear liquid volume is outside its supplied validity domain.");
        const double h =
            q.reference_internal_energy + q.reference_pressure * v0 +
            q.isobaric_heat_capacity * (t - q.reference_temperature) +
            v0 * ((1 - q.thermal_expansion * q.reference_temperature) * dp - 0.5 * q.compressibility * dp * dp);
        return MixtureThermodynamicPoint{1 / v, h - p * v, h, q.isobaric_heat_capacity - p * v0 * q.thermal_expansion,
            -t * v0 * q.thermal_expansion + p * v0 * q.compressibility, -v0 * q.thermal_expansion / (v * v),
            v0 * q.compressibility / (v * v), {}, {}, q.dynamic_viscosity, q.thermal_conductivity};
    };
    return std::make_shared<const MixtureThermodynamics>(
        std::move(catalog), bounds, EOSKind::Liquid, std::move(evaluate), convention);
}

} // namespace SimpleFluid::Reacting
