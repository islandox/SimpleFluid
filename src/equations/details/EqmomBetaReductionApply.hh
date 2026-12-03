#pragma once

#include "equations/EqmomBetaReduction.hh"

#include <cmath>
#include <utility>

namespace SimpleFluid::Reacting::eqmom_reduction_detail
{
inline bool apply(const EqmomPopulationSchema& schema, double number, std::span<const double> moles,
    const EqmomBetaReductionPolicy& policy, EqmomExpandedMoments& expanded, EqmomCompactShapeState& compact,
    const EqmomFamilyInversion* unresolved = nullptr)
{
    bool reduced = false;
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
    {
        const auto& spec = schema.segments()[r];
        if (spec.kernel != EqmomKernelKind::Beta || spec.coordinate != EqmomCoordinateKind::CubeRootPhysicalMass ||
            !std::isfinite(spec.upper_mass_kg))
            continue;
        if (unresolved)
        {
            const auto status = unresolved->segments[r].status;
            if (status != EqmomInversionStatus::IllConditioned && status != EqmomInversionStatus::AmbiguousWidth)
                continue;
        }
        auto result = propose_eqmom_mass_preserving_beta1(schema, number, moles, expanded, r, policy);
        if (result.candidate)
        {
            compact = std::move(result.candidate->compact);
            expanded = std::move(result.candidate->expanded);
            reduced = true;
        }
    }
    return reduced;
}
} // namespace SimpleFluid::Reacting::eqmom_reduction_detail
