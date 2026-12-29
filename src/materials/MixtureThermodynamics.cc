#include "materials/MixtureThermodynamics.hh"
#include "materials/details/IdealGasPressure.hh"
#include "utils/Require.hh"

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
        auto result =
            mixture_thermodynamics_detail::IdealGasCaloricPoint(*catalog, caloric, gas_constant, t, x).evaluate(p);
        if (transport)
            std::tie(result.dynamic_viscosity, result.thermal_conductivity) = transport(t, p, x);
        mixture_thermodynamics_detail::fill_ideal_fugacities(result, p, x);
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
    mixture_thermodynamics_detail::validate_input(temperature, pressure, x, bounds_, catalog_->species().size());
    auto point = evaluator_(temperature, pressure, x);
    mixture_thermodynamics_detail::validate_scalars(point, temperature, pressure, kind_, enthalpy_pressure_dependence_);
    if (chemical_potentials_)
        point.chemical_potentials = chemical_potentials_(temperature, pressure, x);
    if (!point.fugacities.empty())
    {
        require(point.fugacities.size() == x.size(), "Mixture fugacities do not match catalog.");
        for (std::size_t i = 0; i < x.size(); ++i)
            mixture_thermodynamics_detail::validate_fugacity(x[i], point.fugacities[i]);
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
        if (q.compressibility == 0.)
        {
            // Validation also requires zero expansion. Cancel the pressure
            // work analytically so a small sensible energy survives h - pv.
            require(v0 > 0 && finite(v0), "Linear liquid volume is outside its supplied validity domain.");
            const double energy =
                q.reference_internal_energy + q.isobaric_heat_capacity * (t - q.reference_temperature);
            return MixtureThermodynamicPoint{q.reference_density, energy, energy + p / q.reference_density,
                q.isobaric_heat_capacity, 0., 0., 0., {}, {}, q.dynamic_viscosity, q.thermal_conductivity};
        }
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
