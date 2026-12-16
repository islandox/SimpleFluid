/** @file LowMachEqmomCapillaryStock.hh
 * @brief Capillary sampling from native stock without a solver-state or geometry dependency.
 */
#pragma once

#include "MoM/EqmomCapillaryThermodynamics.hh"

namespace SimpleFluid::Reacting::eqmom_native_detail
{
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL inline EqmomCapillaryFamilyState sample_capillary_stock(
    const EqmomPopulationSchema& schema, double number, std::span<const double> moles,
    const EqmomCompactShapeState& shape, const MixtureThermodynamics& gas, const SurfaceTensionLaw& law,
    double temperature, double pressure, QbmmCapillaryBranchOptions branch, EqmomCapillaryDomainPolicy domain,
    QbmmCapillaryEnergyBasis basis)
{
    const auto moments = eqmom_unpack_moments(schema, number, moles, shape);
    const auto quadrature = build_eqmom_quadrature(schema, moments, invert_eqmom_moments(schema, moments));
    return solve_eqmom_capillary_family(
        schema, number, moles, moments, quadrature, gas, law, temperature, pressure, branch, domain, basis);
}
} // namespace SimpleFluid::Reacting::eqmom_native_detail
