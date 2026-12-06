/** @file LowMachQbmmCelata2007Slip.hh
 * @brief Opt-in Celata terminal slip closures for native QMOM and EQMOM.
 */
#pragma once

#include "equations/Celata2007Slip.hh"
#include "solvers/LowMachEqmom.hh"

#include <functional>
#include <optional>
#include <variant>

namespace SimpleFluid::Reacting
{
enum class Celata2007WallPolicy
{
    RawTerminalVelocity,
    ZeroNormalAtImpermeableWalls
};

struct Celata2007EqmomLiquidProperties
{
    // When the selected properties omit sigma, use the binding's surface-tension law.
    std::variant<Celata2007LiquidProperties, std::function<Celata2007LiquidProperties(const EqmomSolverCell&, double)>>
        source; ///< An immutable constant or deterministic MPI-free evaluator at recovered gas temperature in K.
};

/** Evaluate an owned cell with established phase thermodynamics and QMOM stocks. */
[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT Celata2007SlipEvaluation evaluate_celata2007_qbmm_family_slip(
    const LowMachMixtureSolver::CellState& cell, std::size_t phase, const LowMachMixtureSolver::Options& flow_options,
    double bulk_volume_m3, const Celata2007QbmmLiquidProperties& liquid, const Celata2007SlipOptions& options,
    Celata2007FamilyRadiusMode radius_mode = Celata2007FamilyRadiusMode::VolumeMean);

/** Collective, atomic update of a caller-owned SuppliedPhaseSlip state. Returns raw terminal diagnostics. */
[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT std::vector<Celata2007SlipEvaluation> populate_celata2007_qbmm_family_drift(
    const LowMachMixtureSolver::Mesh& mesh, LowMachMixtureSolver::State& state, std::size_t phase,
    const LowMachMixtureSolver::Options& flow_options, const Celata2007QbmmLiquidProperties& liquid,
    const Celata2007SlipOptions& options,
    Celata2007FamilyRadiusMode radius_mode = Celata2007FamilyRadiusMode::VolumeMean,
    Celata2007WallPolicy wall_policy = Celata2007WallPolicy::RawTerminalVelocity);

using Celata2007EqmomSampleSlip = decltype(EqmomSolverOptions::slip);

[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT Celata2007SlipEvaluation evaluate_celata2007_eqmom_sample_slip(
    const EqmomSlipSample& sample, const EqmomSolverCell& cell, const EqmomSolverBinding& binding,
    const Celata2007EqmomLiquidProperties& liquid, const Celata2007SlipOptions& options);

[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT Celata2007EqmomSampleSlip make_celata2007_eqmom_sample_slip(
    EqmomSolverBinding binding, Celata2007EqmomLiquidProperties liquid, Celata2007SlipOptions options);

[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT Celata2007SlipEvaluation evaluate_celata2007_eqmom_family_slip(
    const EqmomSolverCell& cell, const EqmomSolverBinding& binding, const Celata2007EqmomLiquidProperties& liquid,
    const Celata2007SlipOptions& options,
    Celata2007FamilyRadiusMode radius_mode = Celata2007FamilyRadiusMode::VolumeMean);

/** Collective, atomic update of caller-owned drift. A named escape cap is exempt from the wall projection.
 * Returns raw terminal diagnostics. The planar outlet independently certifies the cap against its motion authority.
 */
[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT std::vector<Celata2007SlipEvaluation> populate_celata2007_eqmom_family_drift(
    const EqmomMesh& mesh, EqmomSolverState& state, const Celata2007EqmomLiquidProperties& liquid,
    const Celata2007SlipOptions& options,
    Celata2007FamilyRadiusMode radius_mode = Celata2007FamilyRadiusMode::VolumeMean,
    Celata2007WallPolicy wall_policy = Celata2007WallPolicy::RawTerminalVelocity, std::string_view top_boundary = {});
} // namespace SimpleFluid::Reacting
