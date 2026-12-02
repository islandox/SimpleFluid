#pragma once

#include "equations/EqmomPopulationSchema.hh"

#include <optional>
#include <stdexcept>

namespace SimpleFluid::Reacting::eqmom_test
{
inline EqmomPopulationSchema with_coordinates(const EqmomPopulationSchema& base,
    std::span<const EqmomCoordinateKind> coordinates, std::optional<EqmomClosureVersions> versions = std::nullopt)
{
    struct Phase
    {
        enum class Role
        {
            DispersedGas
        };
        Role role = Role::DispersedGas;
        std::string_view identity;
    };
    std::vector<EqmomSegmentSpec> specs(base.segments().begin(), base.segments().end());
    if (coordinates.size() != specs.size())
        throw std::invalid_argument("Fixture coordinate count differs from the segment count.");
    for (std::size_t r = 0; r < specs.size(); ++r)
        specs[r].coordinate = coordinates[r];
    std::vector<EqmomMassFraction> fractions;
    for (std::size_t s = 0; s < base.mass_fractions().size(); ++s)
        fractions.push_back({base.catalog().species()[s].id, base.mass_fractions()[s]});
    return {std::make_shared<const SpeciesCatalog>(base.catalog()), base.catalog_fingerprint(), base.population(),
        Phase{Phase::Role::DispersedGas, base.population()}, base.mass_scale_kg(), std::move(fractions),
        std::move(specs), base.lower_boundary_policy(), base.upper_boundary_policy(),
        versions.value_or(base.closure_versions())};
}
} // namespace SimpleFluid::Reacting::eqmom_test
