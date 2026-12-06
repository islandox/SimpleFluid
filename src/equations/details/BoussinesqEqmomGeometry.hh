/** @file BoussinesqEqmomGeometry.hh
 * @brief Mechanical geometry of finite EQMOM samples at prescribed carrier conditions.
 */
#pragma once

#include "MoM/quadratures/EqmomQuadrature.hh"
#include "MoM/QbmmCapillaryThermodynamics.hh"
#include "equations/ReactingGasProperties.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace SimpleFluid::Reacting::bouss_eqmom_detail
{
template<class Visitor>
void visit_capillary_samples(const EqmomQuadratureRule& rule, const MixtureThermodynamics& gas,
    std::span<const double> mole_fractions, double temperature, double pressure, double sigma, Visitor&& visit)
{
    const auto& bounds = gas.bounds();
    // The carrier supplies T and sigma(T) for this mechanical evaluation.
    // No temperature tangent or continuous support beyond the sampled rule is used.
    const auto surface = make_constant_surface_tension_law(
        sigma, "prescribed-carrier EQMOM surface tension", 1, bounds.minimum_temperature, bounds.maximum_temperature);
    const auto ideal = gas.builtin_ideal_gas_identity();
    double molar_mass = 0.;
    if (ideal)
        for (std::size_t s = 0; s < mole_fractions.size(); ++s)
            molar_mass += mole_fractions[s] * gas.catalog().species()[s].molarMass;

    for (const auto& sample : rule.points)
    {
        QbmmCapillaryBranchOptions branch;
        if (ideal && sigma > 0.)
        {
            // Seed the EOS kernel with the existing ideal-gas radius root.
            // The kernel still checks the actual EOS bounds and pressure residual.
            const double moles = sample.physical_mass_kg / molar_mass;
            const double volume_pressure =
                moles * ideal->gas_constant * temperature / (4. * std::numbers::pi / 3.);
            const double upper = std::min(
                std::cbrt(volume_pressure / pressure), std::sqrt(volume_pressure / (2. * sigma)));
            if (std::isfinite(upper) && upper > 0.)
            {
                const auto root = BubbleGasPhysics::solve_bubble_radius(moles, pressure, sigma,
                    ideal->gas_constant, temperature, .5 * upper, 2. * upper, 100,
                    8. * std::numeric_limits<double>::epsilon());
                if (root.converged)
                    branch.pressure_seed_pa = pressure + 2. * sigma / root.radius;
            }
        }
        visit(sample, solve_qbmm_capillary_node(
                          gas, mole_fractions, surface, sample.physical_mass_kg, sample.weight, temperature, pressure,
                          branch));
    }
}
} // namespace SimpleFluid::Reacting::bouss_eqmom_detail
