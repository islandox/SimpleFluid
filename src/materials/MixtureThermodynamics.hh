/** @file MixtureThermodynamics.hh
 * @brief Composition-aware caloric EOS and supplied mixture properties.
 */
#pragma once

#include "materials/SpeciesState.hh"
#include "utils/export_helper.hh"

#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting
{

struct ThermodynamicBounds
{
    double minimum_temperature = 0, maximum_temperature = 0; ///< K.
    double minimum_pressure = 0, maximum_pressure = 0;       ///< Pa absolute.
};

enum class EOSKind
{
    Liquid,
    Gas
};

/** Explicit immutable EOS capability; Gas kind alone never implies ideality. */
enum class EnthalpyPressureDependence
{
    Unspecified,
    PressureIndependent
};

/** Mass-specific properties in one common caloric reference; derivatives hold composition fixed. */
struct MixtureThermodynamicPoint
{
    double density = 0;                       ///< kg/m3.
    double internal_energy = 0, enthalpy = 0; ///< J/kg; h=e+p/rho.
    double internal_energy_temperature = 0;   ///< (de/dT)_p, J/(kg K).
    double internal_energy_pressure = 0;      ///< (de/dp)_T, J/(kg Pa).
    double density_temperature = 0;           ///< (drho/dT)_p.
    double density_pressure = 0;    ///< (drho/dp)_T; gas positive, liquid may use the exact incompressible limit.
    std::vector<double> fugacities; ///< Species order, Pa; absent species have zero fugacity.
    std::vector<double> chemical_potentials;                ///< Species order, J/mol; optional equilibrium hook result.
    double dynamic_viscosity = 0, thermal_conductivity = 0; ///< Pa s, W/(m K); supplied transport closure.
};

struct IdealGasCaloricSpecies
{
    double molar_heat_capacity_v = 0;     ///< J/(mol K).
    double reference_temperature = 0;     ///< K.
    double reference_internal_energy = 0; ///< J/mol, including formation energy when selected.
};

/** Immutable inputs used by the built-in ideal gas. The caloric span borrows the EOS lifetime. */
struct BuiltinIdealGasIdentity
{
    std::span<const IdealGasCaloricSpecies> caloric;
    double gas_constant; ///< J/(mol K).
    bool has_supplied_transport;
};

/** Immutable shared provider. Nonideal gas requires fugacities or an explicit chemical-potential hook.
 * Captures must own immutable property data for the provider lifetime. No physical correlations are inferred.
 */
class SIMPLEFLUID_SOLVERS_EXPORT MixtureThermodynamics
{
public:
    using Evaluator = std::function<MixtureThermodynamicPoint(double, double, std::span<const double>)>;
    using ChemicalPotentialEvaluator = std::function<std::vector<double>(double, double, std::span<const double>)>;
    MixtureThermodynamics(std::shared_ptr<const SpeciesCatalog> catalog, ThermodynamicBounds bounds, EOSKind kind,
        Evaluator evaluator, EnergyConvention convention = EnergyConvention::IncludesFormationEnergy,
        ChemicalPotentialEvaluator chemical_potentials = {});
    MixtureThermodynamics(std::shared_ptr<const SpeciesCatalog> catalog, ThermodynamicBounds bounds, EOSKind kind,
        EnthalpyPressureDependence enthalpy_pressure_dependence, Evaluator evaluator,
        EnergyConvention convention = EnergyConvention::IncludesFormationEnergy,
        ChemicalPotentialEvaluator chemical_potentials = {});
    [[nodiscard]] EnthalpyPressureDependence enthalpy_pressure_dependence() const noexcept;
    [[nodiscard]] MixtureThermodynamicPoint evaluate(
        double temperature, double absolute_pressure, std::span<const double> mole_fractions) const;
    [[nodiscard]] const ThermodynamicBounds& bounds() const noexcept;
    [[nodiscard]] const SpeciesCatalog& catalog() const noexcept;
    [[nodiscard]] EOSKind kind() const noexcept;
    [[nodiscard]] EnergyConvention energy_convention() const noexcept;
    [[nodiscard]] std::optional<BuiltinIdealGasIdentity> builtin_ideal_gas_identity() const noexcept;

private:
    std::shared_ptr<const SpeciesCatalog> catalog_;
    ThermodynamicBounds bounds_;
    EOSKind kind_;
    EnthalpyPressureDependence enthalpy_pressure_dependence_;
    Evaluator evaluator_;
    EnergyConvention convention_;
    ChemicalPotentialEvaluator chemical_potentials_;
};

using MixtureTransportEvaluator = std::function<std::pair<double, double>(double, double, std::span<const double>)>;
/** An omitted transport closure means an inviscid, nonconducting gas. */
[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT std::shared_ptr<const MixtureThermodynamics> make_ideal_gas_mixture(
    std::shared_ptr<const SpeciesCatalog> catalog, std::vector<IdealGasCaloricSpecies> caloric,
    ThermodynamicBounds bounds, EnergyConvention convention = EnergyConvention::IncludesFormationEnergy,
    double gas_constant = 8.31446261815324, MixtureTransportEvaluator transport = {});

/** Supplied mixture property law; mass-specific Gibbs-consistent linear local liquid approximation.
 * The property callback sees composition; reference energy uses the same convention in every phase.
 * Zero compressibility is the exact constant-volume liquid limit and requires zero thermal expansion.
 */
struct LinearCompressibleMixtureLiquid
{
    double reference_temperature = 0, reference_pressure = 0, reference_density = 0;
    double isobaric_heat_capacity = 0, thermal_expansion = 0, compressibility = 0;
    double reference_internal_energy = 0;
    double dynamic_viscosity = 0, thermal_conductivity = 0;
};
using LiquidMixturePropertyEvaluator = std::function<LinearCompressibleMixtureLiquid(std::span<const double>)>;
[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT std::shared_ptr<const MixtureThermodynamics>
make_linear_compressible_mixture_liquid(std::shared_ptr<const SpeciesCatalog> catalog, ThermodynamicBounds bounds,
    LiquidMixturePropertyEvaluator properties, EnergyConvention convention = EnergyConvention::IncludesFormationEnergy);

} // namespace SimpleFluid::Reacting
