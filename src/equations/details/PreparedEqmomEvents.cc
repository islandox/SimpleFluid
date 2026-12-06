#include "equations/details/PreparedEqmomEvents.hh"

#include <utility>

namespace SimpleFluid::Reacting::eqmom_source_detail
{
namespace
{
using SpeciesSource = decltype(ReactingGasOptions::species_source);

struct PreparedEqmomChemistryV1
{
    std::shared_ptr<const void> identity;
    SpeciesSource source;

    ReactionSourceInput operator()(const ReactionContext& context, double dt) const
    {
        return source ? source(context, dt) : ReactionSourceInput{};
    }
};

struct PreparedEqmomEventsV1
{
    EqmomEvents legacy;
    PreparedEqmomEvents prepared;
    std::shared_ptr<const MixtureThermodynamics> gas;
    std::shared_ptr<const ReactionMechanism> mechanism;
    std::shared_ptr<const void> chemistry_identity;

    EqmomEventBatch operator()(const ReactionContext& context, double dt, double density, double viscosity) const
    {
        return legacy(context, dt, density, viscosity);
    }
};
} // namespace

void bind_prepared_eqmom_callbacks(ReactingGasOptions& options, BoussinesqEqmomOptions& eqmom,
    PrepareEqmomEvents prepare, std::function<void(std::size_t)> report_failure)
{
    // Construct both targets before publishing the matched pair.
    if (!eqmom.events)
        return;

    const auto identity = std::make_shared<const int>(0);
    SpeciesSource source = PreparedEqmomChemistryV1{identity, options.species_source};
    EqmomEvents events = PreparedEqmomEventsV1{eqmom.events,
        {std::move(prepare), options.liquid_thermodynamics, std::move(report_failure)},
        options.gas_thermodynamics, options.reaction_mechanism, identity};
    options.species_source = std::move(source);
    eqmom.events = std::move(events);
}

PreparedEqmomAdmission inspect_prepared_eqmom(const ReactingGasOptions& options)
{
    if (!options.eqmom)
        return {};
    const auto* events = options.eqmom->events.target<PreparedEqmomEventsV1>();
    if (!events)
        return {};
    const auto* chemistry = options.species_source.target<PreparedEqmomChemistryV1>();
    const auto& prepared = events->prepared;
    return {&prepared, chemistry && !options.bouss_reference &&
        events->chemistry_identity == chemistry->identity && events->mechanism == options.reaction_mechanism &&
        prepared.liquid && prepared.liquid == options.liquid_thermodynamics &&
        events->gas == options.gas_thermodynamics && prepared.prepare};
}
} // namespace SimpleFluid::Reacting::eqmom_source_detail
