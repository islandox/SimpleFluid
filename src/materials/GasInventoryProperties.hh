/** @file GasInventoryProperties.hh
 * @brief Local caloric and pressure laws for cavity and headspace inventories.
 */
#pragma once

#include "dataclass/typedefs.hh"
#include "utils/CompensatedSum.hh"
#include "utils/export_helper.hh"

#include <span>

namespace SimpleFluid::Reacting
{
class MixtureThermodynamics;
} // namespace SimpleFluid::Reacting

namespace SimpleFluid::gas_inventory_detail
{

[[nodiscard]] inline real_t ideal_gas_partial_pressure(
    real_t mass, real_t gas_constant, real_t temperature, real_t volume)
{
    return mass * gas_constant * temperature / volume;
}

[[nodiscard]] inline real_t moist_air_pressure(real_t dry_mass, real_t dry_gas_constant, real_t vapor_mass,
    real_t vapor_gas_constant, real_t temperature, real_t volume)
{
    return (dry_mass * dry_gas_constant + vapor_mass * vapor_gas_constant) * temperature / volume;
}

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL real_t moist_air_vapor_enthalpy(
    real_t temperature, real_t reference_temperature, real_t reference_latent_heat, real_t vapor_cp);
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL real_t moist_air_liquid_enthalpy(
    real_t temperature, real_t reference_temperature, real_t liquid_cp);
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL real_t moist_air_internal_energy(real_t temperature,
    real_t reference_temperature, real_t reference_latent_heat, real_t dry_mass, real_t vapor_mass, real_t dry_cp,
    real_t vapor_cp, real_t dry_gas_constant, real_t vapor_gas_constant);

[[nodiscard]] inline real_t vented_dry_air_mass(real_t pressure, real_t volume, real_t gas_constant, real_t temperature)
{
    return pressure * volume / gas_constant / temperature;
}

[[nodiscard]] inline real_t vented_dry_air_enthalpy(real_t pressure, real_t volume, real_t cp, real_t gas_constant)
{
    return pressure * volume * cp / gas_constant;
}

[[nodiscard]] inline real_t constant_z_moles(
    real_t pressure, real_t volume, real_t z, real_t gas_constant, real_t temperature)
{
    return pressure * volume / (z * gas_constant * temperature);
}

[[nodiscard]] inline real_t constant_z_pressure(
    real_t moles, real_t z, real_t gas_constant, real_t temperature, real_t volume)
{
    return moles * z * gas_constant * temperature / volume;
}

struct MixtureInventoryPressure
{
    real_t pressure;
    real_t total_moles;
};

/** Recover isothermal pressure. Moles in catalog order are temporary storage
 * for the fractions. The supplied sums preserve the inventory's reduction order.
 */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL MixtureInventoryPressure recover_mixture_pressure(
    const Reacting::MixtureThermodynamics& thermodynamics, real_t volume, real_t gas_temperature,
    std::span<double> moles, const detail::CompensatedSum<double>& total, detail::CompensatedSum<double> mass);

} // namespace SimpleFluid::gas_inventory_detail
