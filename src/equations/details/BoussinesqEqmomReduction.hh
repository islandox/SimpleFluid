#pragma once

#include "equations/BoussinesqEqmomOptions.hh"

#include "MoM/quadratures/details/EqmomBetaReductionApply.hh"

namespace SimpleFluid::Reacting::boussinesq_eqmom_detail
{
inline void apply_beta_reduction(const BoussinesqEqmomOptions& options, double number,
    std::span<const double> moles, EqmomCompactShapeState& shape)
{
    if (!options.beta_reduction || !(number > 0))
        return;

    const auto& schema = *options.schema;
    auto expanded = eqmom_unpack_moments(schema, number, moles, shape);
    const auto inversion = invert_eqmom_moments(schema, expanded);
    if (!inversion.valid())
        eqmom_reduction_detail::apply(schema, number, moles, *options.beta_reduction, expanded, shape, &inversion);
}
} // namespace SimpleFluid::Reacting::boussinesq_eqmom_detail
