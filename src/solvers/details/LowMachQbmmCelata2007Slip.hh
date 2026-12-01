#pragma once

#include "solvers/LowMachQbmmCelata2007Slip.hh"

namespace SimpleFluid::Reacting::celata2007_detail
{
struct PhaseGeometry
{
    double mass = 0, volume = 0;
};

[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL double liquid_density(
    const QbmmNodeSlipInput& input, const SpeciesCatalog& catalog);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL double qbmm_atom_density(const QbmmNodeSlipInput& input);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL PhaseGeometry phase_geometry(
    const PhaseThermalState& phase, const SpeciesCatalog& catalog);
SIMPLEFLUID_SOLVERS_LOCAL void validate_options(const Celata2007SlipOptions& options);
SIMPLEFLUID_SOLVERS_LOCAL void validate_collective_options(
    const EqmomMesh& mesh, const Celata2007SlipOptions& options, Celata2007FamilyRadiusMode mode);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL Celata2007SlipEvaluation evaluate(
    double radius, double rho_l, double rho_g, double mu_l, double sigma, const Celata2007SlipOptions& options);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL double family_radius(
    double volume, double area, double number, Celata2007FamilyRadiusMode mode);
SIMPLEFLUID_SOLVERS_LOCAL void validate_walls(
    const EqmomMesh& mesh, Celata2007WallPolicy policy, std::string_view top_boundary);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL vec3<double> wall_drift(const EqmomMesh& mesh,
    LowMachMixtureSolver::Pack::local_ordinal_type cell, vec3<double> velocity, Celata2007WallPolicy policy,
    std::string_view top_boundary);
} // namespace SimpleFluid::Reacting::celata2007_detail
