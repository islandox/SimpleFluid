/** @file ReactingEqmomSources.hh
 * @brief Local constructive EQMOM source execution for the reacting controller.
 */
#pragma once

#include "MoM/details/EqmomPopulationStepper.hh"
#include "solvers/ReactingMixtureCoupler.hh"
#include "solvers/details/LowMachEqmomNativeSources.hh"
#include "solvers/details/LowMachFaceSourceComposition.hh"
#include <functional>

namespace SimpleFluid::Reacting::eqmom_source_detail
{
class EqmomNodePreview;
}

namespace SimpleFluid::Reacting::eqmom_native_detail
{
using Solver = LowMachMixtureSolver;
using SourceSchedules = std::vector<std::vector<eqmom_source_detail::SubstepSchedule>>;

SIMPLEFLUID_SOLVERS_LOCAL void validate_configuration(const Solver& flow, const ReactingMixtureOptions& options);
SIMPLEFLUID_SOLVERS_LOCAL void append_configuration_signature(
    std::ostream& signature, const ReactingMixtureOptions& options);

[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL std::shared_ptr<SourceBatch> make_source_batch(
    const ReactingMixtureOptions& options, const Solver::SourceStageContext& context);

SIMPLEFLUID_SOLVERS_LOCAL void apply_sources(const Solver::Options& flow, const ReactingMixtureOptions& options,
    const Solver::SourceStageContext& context, std::size_t cell, Solver::CellState guess, CellSpeciesState& donor,
    low_mach_faces::RawAmounts& raw, low_mach_faces::LocalSourceAccumulator& sums, std::vector<double>& gross,
    SourceBatch& receipt, SourceSchedules& schedules);

SIMPLEFLUID_SOLVERS_LOCAL void apply_source_wave(const Solver::Options& flow, const ReactingMixtureOptions& options,
    const Solver::SourceStageContext& context, std::size_t phase,
    const std::function<Solver::CellState(std::size_t)>& make_guess, std::vector<CellSpeciesState>& donors,
    std::vector<low_mach_faces::RawAmounts>& raw, low_mach_faces::LocalSourceAccumulator& sums,
    std::vector<std::vector<double>>& gross, SourceBatch& receipt, SourceSchedules& schedules,
    eqmom_source_detail::EqmomNodePreview& node);

SIMPLEFLUID_SOLVERS_LOCAL std::vector<double> refresh_rate_volumes(
    const Solver::Options& flow, Solver::CellState& guess);

SIMPLEFLUID_SOLVERS_LOCAL void set_gross_references(
    const EqmomPopulationSchema& family, double kg, std::size_t first, std::span<GrossReference> references);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL std::size_t source_gross_pairs(const EqmomPopulationSchema& family);
} // namespace SimpleFluid::Reacting::eqmom_native_detail
