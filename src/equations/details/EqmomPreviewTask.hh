#pragma once

#include "MoM/details/EqmomPopulationStepper.hh"
#include "equations/details/PreparedEqmomEvents.hh"

namespace SimpleFluid::Reacting::eqmom_source_detail
{
struct EqmomPreviewResult
{
    EqmomPopulationAdvance advance;
    BoussinesqSourceReceipts receipts;
};

struct EqmomPreviewTask
{
    std::shared_ptr<const EqmomPopulationSchema> schema;
    CellSpeciesState stocks;
    EqmomPopulationState population;
    EqmomEventBatch batch;
    StageEvents stages;
    std::optional<SubstepSchedule> schedule;
    EqmomSubstepControls controls;
    ReplayControl* replay = nullptr; ///< Borrowed from the issuing owner through the worker join.
};

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL StageEvents prepare_eqmom_stages(
    std::shared_ptr<const MixtureThermodynamics> liquid, ReactionEnvironment environment, double viscosity,
    EqmomEvents events);

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomPreviewResult evaluate_eqmom_preview(
    EqmomPreviewTask& task, std::optional<std::size_t> owned = {}, PanelStatistics* panel_stats = nullptr);

[[nodiscard]] inline bool active_eqmom_source(double number, const EqmomEventBatch& batch)
{
    return number > 0 || !batch.birth_atoms.empty() || !batch.birth_kernels.empty();
}
} // namespace SimpleFluid::Reacting::eqmom_source_detail
