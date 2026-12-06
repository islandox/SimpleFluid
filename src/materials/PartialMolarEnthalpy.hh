/** @file PartialMolarEnthalpy.hh
 * @brief Supplied species partial molar enthalpies for a mixture.
 */
#pragma once

#include "materials/MixtureThermodynamics.hh"

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace SimpleFluid::Reacting
{
struct ThermalLawIdentity
{
    std::string identity;
    std::uint64_t revision = 1, schema_fingerprint = 0;
    bool operator==(const ThermalLawIdentity&) const = default;
};
struct PartialMolarEnthalpyPoint
{
    std::vector<double> value, temperature, pressure; ///< J/mol, J/(mol K), m3/mol, catalog order.
};
struct PartialMolarEnthalpyLaw
{
    const ThermalLawIdentity metadata;
    const ThermodynamicBounds bounds;
    /** TRUE dH/dn_i at fixed T,p,n_others, not the mean mixture h reused per species.
     * This is pure MPI-free property evaluation, never source/event integration.
     */
    const std::function<PartialMolarEnthalpyPoint(double, double, std::span<const double>)> evaluate;
};
} // namespace SimpleFluid::Reacting
