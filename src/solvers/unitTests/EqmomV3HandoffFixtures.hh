#pragma once

#include "equations/EqmomPopulationEvents.hh"

#include <stdexcept>

namespace SimpleFluid::Reacting::eqmom_test
{
inline constexpr EqmomClosureVersions centered_versions{.inversion = EqmomInversionVersion::StrictCentered};

inline EqmomPopulationEndpoint targeted_birth_endpoint(
    const EqmomPopulationSchema& schema, double number, double target_kg, EqmomBetaBirthWidth width)
{
    const std::vector<double> vacuum(schema.catalog().species().size());
    CellSpeciesState species(schema.catalog());
    species.dispersedPopulations.push_back({schema.population(), vacuum});
    const EqmomPopulationState empty{0., eqmom_initialize_monodisperse(schema, 0., vacuum)};
    EqmomEventBatch events;
    events.family_fingerprint = schema.fingerprint();
    events.duration_s = 1.;
    events.birth_kernels.push_back(make_eqmom_beta_birth_for_mean_mass(
        schema, number, target_kg, width, EqmomReservoirExchange{"qualification birth"}));
    auto source = advance_eqmom_population(schema, species, empty, events);
    if (!source.accepted())
        throw std::runtime_error("EQMOM qualification birth failed: " + source.diagnostic);
    return std::move(source.endpoint.value());
}
} // namespace SimpleFluid::Reacting::eqmom_test
