#pragma once

#include "equations/AlgebraicPopulationSlip.hh"

namespace SimpleFluid::Reacting::algebraic_slip_detail
{
SIMPLEFLUID_EQUATIONS_LOCAL void validate_options(const AlgebraicSlipOptions& options);
SIMPLEFLUID_EQUATIONS_LOCAL void validate_liquid(
    const AlgebraicQbmmLiquidProperties& liquid, AlgebraicBubbleSlipModel model);
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL AlgebraicSlipEvaluation evaluate_qbmm(const QbmmNodeSlipInput& input,
    const SpeciesCatalog& catalog, const AlgebraicQbmmLiquidProperties& liquid, const AlgebraicSlipOptions& options,
    double rho_g);
} // namespace SimpleFluid::Reacting::algebraic_slip_detail
