#pragma once

#include "MoM/quadratures/EqmomMoments.hh"

namespace SimpleFluid::Reacting::eqmom_packing_detail
{
/** Pack with the same native certificates and require exact recovery of the supplied segment blocks. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomCompactShapeState pack_preserving_segments(
    const EqmomPopulationSchema& schema, double number, std::span<const double> moles,
    const EqmomExpandedMoments& expanded, std::span<const std::size_t> preserved_segments);
} // namespace SimpleFluid::Reacting::eqmom_packing_detail
