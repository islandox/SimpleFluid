#pragma once

#include "equations/Celata2007Slip.hh"
#include "equations/ReactingThermodynamics.hh"

namespace SimpleFluid::Reacting::celata2007_detail
{
struct PhaseGeometry
{
    double mass = 0, volume = 0;
};

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL double liquid_density(
    const QbmmNodeSlipInput& input, const SpeciesCatalog& catalog);
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL double qbmm_atom_density(const QbmmNodeSlipInput& input);
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL PhaseGeometry phase_geometry(
    const PhaseThermalState& phase, const SpeciesCatalog& catalog);
SIMPLEFLUID_EQUATIONS_LOCAL void validate_options(const Celata2007SlipOptions& options);
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL Celata2007SlipEvaluation evaluate(
    double radius, double rho_l, double rho_g, double mu_l, double sigma, const Celata2007SlipOptions& options);
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL double family_radius(
    double volume, double area, double number, Celata2007FamilyRadiusMode mode);
SIMPLEFLUID_EQUATIONS_LOCAL void validate_liquid(const Celata2007QbmmLiquidProperties& liquid);
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL Celata2007SlipEvaluation evaluate_qbmm(const QbmmNodeSlipInput& input,
    const SpeciesCatalog& catalog, const Celata2007QbmmLiquidProperties& liquid, const Celata2007SlipOptions& options,
    double rho_g);
} // namespace SimpleFluid::Reacting::celata2007_detail
