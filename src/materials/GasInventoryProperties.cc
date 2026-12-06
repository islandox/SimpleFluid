#include "materials/GasInventoryProperties.hh"

#include "materials/MixtureThermodynamics.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace SimpleFluid::gas_inventory_detail
{
namespace
{
real_t finite_moist_air_value(real_t value)
{
    if (!std::isfinite(value))
        throw std::overflow_error("Lumped inner cavity produced a non-finite value.");
    return value;
}

void require(bool valid, const char* message)
{
    if (!valid)
        throw std::invalid_argument(message);
}
} // namespace

real_t moist_air_vapor_enthalpy(
    real_t temperature, real_t reference_temperature, real_t reference_latent_heat, real_t vapor_cp)
{
    return finite_moist_air_value(reference_latent_heat + vapor_cp * (temperature - reference_temperature));
}

real_t moist_air_liquid_enthalpy(real_t temperature, real_t reference_temperature, real_t liquid_cp)
{
    return finite_moist_air_value(liquid_cp * (temperature - reference_temperature));
}

real_t moist_air_internal_energy(real_t temperature, real_t reference_temperature, real_t reference_latent_heat,
    real_t dry_mass, real_t vapor_mass, real_t dry_cp, real_t vapor_cp, real_t dry_gas_constant,
    real_t vapor_gas_constant)
{
    return finite_moist_air_value(
        dry_mass * (dry_cp - dry_gas_constant) * (temperature - reference_temperature) +
        vapor_mass * (moist_air_vapor_enthalpy(temperature, reference_temperature, reference_latent_heat, vapor_cp) -
                         vapor_gas_constant * temperature));
}

MixtureInventoryPressure recover_mixture_pressure(const Reacting::MixtureThermodynamics& thermodynamics, real_t volume,
    real_t gas_temperature, std::span<double> moles, const detail::binary64::Sum& total, detail::binary64::Sum mass)
{
    const auto& catalog = thermodynamics.catalog();
    const double total_moles = total.value();
    require(std::isfinite(total_moles) && total_moles > 0, "Headspace molar total is not representable.");
    int mass_shift = 0;
    if (!std::isfinite(mass.value()) || mass.value() < 0x1p-968)
    {
        int exponent = -4096;
        for (std::size_t s = 0; s < moles.size(); ++s)
            if (moles[s] != 0)
                exponent = std::max(exponent, std::ilogb(moles[s]) + std::ilogb(catalog.species()[s].molarMass));
        mass_shift = -exponent;
        mass = {};
        for (std::size_t s = 0; s < moles.size(); ++s)
            detail::binary64::append_scaled_product(mass, moles[s], catalog.species()[s].molarMass, mass_shift);
    }
    require(
        std::isfinite(mass.value()) && mass.value() > 0, "A closed headspace needs a finite positive gas inventory.");
    const auto [molar_high, molar_low] = total.components();
    for (auto& amount : moles)
    {
        double fraction = amount / total_moles;
        if (std::isnormal(fraction))
        {
            detail::binary64::Sum defect;
            defect += std::fma(-fraction, molar_high, amount);
            detail::binary64::append_product(defect, -fraction, molar_low);
            fraction += defect.value() / total_moles;
        }
        require(amount == 0 || fraction > 0,
            "Headspace mole fraction is not representable; trace species cannot be dropped.");
        amount = fraction;
    }
    const auto& bounds = thermodynamics.bounds();
    const auto volume_at = [&](double pressure)
    {
        const auto point = thermodynamics.evaluate(gas_temperature, pressure, moles);
        require(std::isfinite(point.density) && point.density > 0, "Headspace EOS volume is not representable.");
        auto volume_terms = mass;
        double value;
        if (mass_shift == 0 && detail::binary64::divide(volume_terms, point.density))
            value = volume_terms.value();
        else
        {
            int mass_exponent, density_exponent;
            std::frexp(mass.value(), &mass_exponent);
            const double density = std::frexp(point.density, &density_exponent);
            volume_terms = {};
            for (const double part : mass.components())
                volume_terms += std::scalbn(part, -mass_exponent);
            (void) detail::binary64::divide(volume_terms, density);
            value = std::scalbn(volume_terms.value(), mass_exponent - density_exponent - mass_shift);
        }
        require(std::isfinite(value) && value > 0, "Headspace EOS volume is not representable.");
        return value;
    };
    double lower = bounds.minimum_pressure, upper = bounds.maximum_pressure;
    const double low_volume = volume_at(lower), high_volume = volume_at(upper);
    require(low_volume >= volume && high_volume <= volume,
        "Headspace pressure lies outside the supplied gas EOS pressure range.");
    double pressure = lower;
    // Accept exact bounds without asking an iterative root to approach an endpoint.
    bool converged = detail::binary64::close(low_volume, volume, 2e-12);
    if (!converged && detail::binary64::close(high_volume, volume, 2e-12))
    {
        pressure = upper;
        converged = true;
    }
    // Covers the finite double exponent range without introducing a pressure floor.
    for (int iteration = 0; !converged && iteration < 2048; ++iteration)
    {
        pressure = std::midpoint(lower, upper);
        const double candidate = volume_at(pressure);
        if (detail::binary64::close(candidate, volume, 2e-12))
        {
            converged = true;
            break;
        }
        if (candidate > volume)
            lower = pressure;
        else
            upper = pressure;
    }
    require(converged, "Headspace mixture pressure did not meet its physical volume closure.");
    return {.pressure = pressure, .total_moles = total_moles};
}
} // namespace SimpleFluid::gas_inventory_detail
