#pragma once

#include "solvers/LowMachQbmmAlgebraicSlip.hh"

namespace SimpleFluid::Reacting::algebraic_slip_detail
{
SIMPLEFLUID_SOLVERS_LOCAL void validate_options(const AlgebraicSlipOptions& options);
SIMPLEFLUID_SOLVERS_LOCAL void validate_collective_options(
    const EqmomMesh& mesh, const AlgebraicSlipOptions& options, AlgebraicFamilyRadiusMode mode);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL bool needs_surface_tension(AlgebraicBubbleSlipModel model) noexcept;
} // namespace SimpleFluid::Reacting::algebraic_slip_detail
