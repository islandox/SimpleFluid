#pragma once

#include "solvers/LowMachQbmmAlgebraicSlip.hh"

namespace SimpleFluid::Reacting::algebraic_slip_detail
{
SIMPLEFLUID_SOLVERS_LOCAL void validate_collective_options(
    const EqmomMesh& mesh, const AlgebraicSlipOptions& options, AlgebraicFamilyRadiusMode mode);
} // namespace SimpleFluid::Reacting::algebraic_slip_detail
