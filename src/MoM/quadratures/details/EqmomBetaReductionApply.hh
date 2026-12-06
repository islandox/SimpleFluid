#pragma once

#include "MoM/quadratures/EqmomBetaReduction.hh"

namespace SimpleFluid::Reacting::eqmom_reduction_detail
{
// Internal opt-in handoffs can recover a centered Beta with unsupported atomic shoulders.
// The explicit public reduction proposal retains its stricter predecessor and defect gates.
SIMPLEFLUID_EQUATIONS_LOCAL bool apply(const EqmomPopulationSchema& schema, double number, std::span<const double> moles,
    const EqmomBetaReductionPolicy& policy, EqmomExpandedMoments& expanded, EqmomCompactShapeState& compact,
    const EqmomFamilyInversion* unresolved = nullptr);
} // namespace SimpleFluid::Reacting::eqmom_reduction_detail
