/** @file EqmomCapillaryFamily.hh
 * @brief Private preparation for repeated capillary trials at frozen transport stocks.
 */
#pragma once

#include "MoM/EqmomCapillaryThermodynamics.hh"

namespace SimpleFluid::Reacting::eqmom_thermal_detail
{
/** Construct a donor from the transport inversion of these exact native moments.
 * The inversion and its inputs must remain unchanged throughout the local temperature search.
 * External frozen rules and replay records must use the public certification path.
 */
class SIMPLEFLUID_SOLVERS_LOCAL PreparedEqmomCapillaryFamily
{
public:
    PreparedEqmomCapillaryFamily(const EqmomPopulationSchema& schema, double number,
        std::span<const double> species_moles, const EqmomExpandedMoments& moments,
        const EqmomFamilyInversion& inversion, const MixtureThermodynamics& gas);

    [[nodiscard]] const EqmomQuadratureRule& rule() const noexcept { return d_rule; }
    [[nodiscard]] EqmomCapillaryFamilyState evaluate(const SurfaceTensionLaw& law, double temperature_K,
        double carrier_pressure_pa, QbmmCapillaryBranchOptions branch, EqmomCapillaryDomainPolicy domain) const;

private:
    const EqmomPopulationSchema& d_schema;
    const double d_number;
    const std::span<const double> d_species_moles;
    const EqmomExpandedMoments& d_moments;
    const EqmomQuadratureRule d_rule;
    const MixtureThermodynamics& d_gas;
    const int d_rounding_mode;
    const EqmomFamilyInversion& d_inversion;
    const double d_total_mass;
    const std::vector<double> d_fractions;
};
} // namespace SimpleFluid::Reacting::eqmom_thermal_detail
