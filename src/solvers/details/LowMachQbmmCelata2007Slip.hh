#pragma once

#include "solvers/LowMachQbmmCelata2007Slip.hh"

namespace SimpleFluid::Reacting::celata2007_detail
{
SIMPLEFLUID_SOLVERS_LOCAL void validate_collective_options(
    const EqmomMesh& mesh, const Celata2007SlipOptions& options, Celata2007FamilyRadiusMode mode);
SIMPLEFLUID_SOLVERS_LOCAL void validate_walls(
    const EqmomMesh& mesh, Celata2007WallPolicy policy, std::string_view top_boundary);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL vec3<double> wall_drift(const EqmomMesh& mesh,
    LowMachMixtureSolver::Pack::local_ordinal_type cell, vec3<double> velocity, Celata2007WallPolicy policy,
    std::string_view top_boundary);
} // namespace SimpleFluid::Reacting::celata2007_detail
