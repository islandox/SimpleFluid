#pragma once

#include "equations/BoussinesqEqmomOptions.hh"
#include "equations/ReactingGasProperties.hh"
#include "utils/export_helper.hh"

namespace SimpleFluid::Reacting::eqmom_source_detail
{
using EqmomEvents = decltype(BoussinesqEqmomOptions::events);
using PrepareEqmomEvents = std::function<EqmomEvents(const ReactionContext&)>;

// Wrap the configured callbacks in Solvers so their exact target types can
// be recognized there. Replacing or decorating either callback disables admission.
SIMPLEFLUID_EQUATIONS_EXPORT void bind_prepared_eqmom_callbacks(
    ReactingGasOptions& options, BoussinesqEqmomOptions& eqmom, PrepareEqmomEvents prepare,
    std::function<void(std::size_t)> report_failure);

struct PreparedEqmomEvents
{
    PrepareEqmomEvents prepare;
    std::shared_ptr<const MixtureThermodynamics> liquid;
    std::function<void(std::size_t)> report_failure;
};

struct PreparedEqmomAdmission
{
    const PreparedEqmomEvents* events = nullptr;
    bool admitted = false;
};

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL PreparedEqmomAdmission inspect_prepared_eqmom(
    const ReactingGasOptions& options);
} // namespace SimpleFluid::Reacting::eqmom_source_detail
