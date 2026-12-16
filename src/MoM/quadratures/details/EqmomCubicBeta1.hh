#pragma once

#include "MoM/quadratures/EqmomMoments.hh"

namespace SimpleFluid::Reacting::eqmom_inversion_detail
{
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomSegmentInversion invert_cubic_beta1(
    const EqmomPopulationSchema& schema, std::size_t segment, std::span<const double> input);
} // namespace SimpleFluid::Reacting::eqmom_inversion_detail
