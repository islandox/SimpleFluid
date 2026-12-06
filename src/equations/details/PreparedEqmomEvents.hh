#pragma once

#include "equations/BoussinesqEqmomOptions.hh"
#include "equations/ReactionMechanism.hh"
#include "equations/ReactingGasProperties.hh"
#include "materials/MixtureThermodynamics.hh"

namespace SimpleFluid::Reacting::eqmom_source_detail
{
// Host and Solvers must recognize this exact versioned target. A decorated
// callback or a replaced package member selects the ordinary execution path.
using EqmomEvents = decltype(BoussinesqEqmomOptions::events);

struct PreparedEqmomChemistryV1
{
    std::shared_ptr<const void> identity;
    std::function<ReactionSourceInput(const ReactionContext&, double)> source;

    ReactionSourceInput operator()(const ReactionContext& context, double dt) const
    {
        return source(context, dt);
    }
};

struct PreparedEqmomEventsV1
{
    EqmomEvents legacy;
    std::function<EqmomEvents(const ReactionContext&)> prepare;
    std::shared_ptr<const MixtureThermodynamics> liquid, gas;
    std::shared_ptr<const ReactionMechanism> mechanism;
    std::shared_ptr<const void> chemistry_identity;
    std::function<void(std::size_t)> report_failure;

    EqmomEventBatch operator()(const ReactionContext& context, double dt, double density, double viscosity) const
    {
        return legacy(context, dt, density, viscosity);
    }
};
inline bool admits_prepared_eqmom(
    const ReactingGasOptions& options, const PreparedEqmomEventsV1* events)
{
    const auto* chemistry = options.species_source.target<PreparedEqmomChemistryV1>();
    return events && chemistry && !options.bouss_reference && events->chemistry_identity &&
           events->chemistry_identity == chemistry->identity && events->mechanism == options.reaction_mechanism &&
           events->liquid && events->liquid == options.liquid_thermodynamics &&
           events->gas == options.gas_thermodynamics && events->prepare;
}
} // namespace SimpleFluid::Reacting::eqmom_source_detail
