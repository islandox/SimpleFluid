#include "equations/details/EqmomPreviewTask.hh"
#include "utils/details/Binary64Arithmetic.hh"

namespace SimpleFluid::Reacting::eqmom_source_detail
{
StageEvents prepare_eqmom_stages(std::shared_ptr<const MixtureThermodynamics> liquid, ReactionEnvironment environment,
    double viscosity, EqmomEvents events)
{
    return [liquid = std::move(liquid), environment, viscosity, events = std::move(events)](
               const CellSpeciesState& stocks, double start, double step)
    {
        namespace B64 = detail::binary64;
        const auto& catalog = liquid->catalog();
        auto stage_environment = environment;
        stage_environment.time = start;
        std::vector<double> moles(catalog.species().size());
        B64::Sum mass, total;
        for (std::size_t s = 0; s < moles.size(); ++s)
        {
            const auto id = catalog.species()[s].id;
            moles[s] =
                stocks.amount(catalog, id, SpeciesPhase::Liquid) + stocks.amount(catalog, id, SpeciesPhase::Dissolved);
            mass.append(B64::product_terms({moles[s], catalog.species()[s].molarMass}));
        }
        const double liquid_mass = mass.value();
        if (!std::isfinite(liquid_mass))
            throw std::invalid_argument("Species field conversion overflows its physical amount.");
        double density = 0.;
        if (liquid_mass > 0)
        {
            for (const double amount : moles)
                total += amount;
            if (total.value() > 0)
                for (double& amount : moles)
                    amount = B64::product({amount}, total.value());
            density = liquid->evaluate(environment.temperature, environment.absolutePressure, moles).density;
        }
        stage_environment.liquidVolume = liquid_mass > 0 ? liquid_mass / density : 0.;
        return events({catalog, stocks, stage_environment}, step, density, viscosity);
    };
}

EqmomPreviewResult evaluate_eqmom_preview(
    EqmomPreviewTask& task, std::optional<std::size_t> owned, PanelStatistics* panel_stats)
{
    EqmomPreviewResult result;
    const auto& controls = task.controls;
    const auto* reduction = controls.beta_reduction ? &*controls.beta_reduction : nullptr;
    result.advance =
        controls.relative_tolerance > 0
            ? advance_window_substepped(*task.schema, task.stocks, task.population, task.batch, controls, task.stages,
                  task.schedule ? &*task.schedule : nullptr, reduction, false, &result.receipts, nullptr,
                  PositiveRulePolicy::KernelAdapted, panel_stats, task.replay)
            : advance_once(*task.schema, task.stocks, task.population, task.batch, controls.source, reduction, false,
                  &result.receipts, nullptr, PositiveRulePolicy::KernelAdapted, panel_stats);
    if (!result.advance.accepted())
        throw std::runtime_error("Boussinesq EQMOM population source rejected: " + result.advance.diagnostic +
                                 (owned ? " owned=" + std::to_string(*owned) : ""));
    return result;
}
} // namespace SimpleFluid::Reacting::eqmom_source_detail
