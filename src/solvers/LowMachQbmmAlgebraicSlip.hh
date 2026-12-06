/** @file LowMachQbmmAlgebraicSlip.hh
 * @brief Algebraic terminal slip providers for native QMOM and EQMOM.
 */
#pragma once

#include "equations/AlgebraicPopulationSlip.hh"
#include "solvers/LowMachQbmmCelata2007Slip.hh"

namespace SimpleFluid::Reacting
{
using AlgebraicWallPolicy = Celata2007WallPolicy;
using AlgebraicEqmomLiquidProperties = Celata2007EqmomLiquidProperties;
using AlgebraicEqmomSampleSlip = decltype(EqmomSolverOptions::slip);

[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT AlgebraicSlipEvaluation evaluate_algebraic_qbmm_family_slip(
    const LowMachMixtureSolver::CellState& cell, std::size_t phase, const LowMachMixtureSolver::Options& flow_options,
    double bulk_volume_m3, const AlgebraicQbmmLiquidProperties& liquid, const AlgebraicSlipOptions& options,
    AlgebraicFamilyRadiusMode radius_mode = AlgebraicFamilyRadiusMode::VolumeMean);

/** Collective, atomic update of one supplied-drift family. Returns the unprojected slip diagnostics. */
[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT std::vector<AlgebraicSlipEvaluation> populate_algebraic_qbmm_family_drift(
    const LowMachMixtureSolver::Mesh& mesh, LowMachMixtureSolver::State& state, std::size_t phase,
    const LowMachMixtureSolver::Options& flow_options, const AlgebraicQbmmLiquidProperties& liquid,
    const AlgebraicSlipOptions& options, AlgebraicFamilyRadiusMode radius_mode = AlgebraicFamilyRadiusMode::VolumeMean,
    AlgebraicWallPolicy wall_policy = AlgebraicWallPolicy::RawTerminalVelocity);

[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT AlgebraicSlipEvaluation evaluate_algebraic_eqmom_sample_slip(
    const EqmomSlipSample& sample, const EqmomSolverCell& cell, const EqmomSolverBinding& binding,
    const AlgebraicEqmomLiquidProperties& liquid, const AlgebraicSlipOptions& options);

[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT AlgebraicEqmomSampleSlip make_algebraic_eqmom_sample_slip(
    EqmomSolverBinding binding, AlgebraicEqmomLiquidProperties liquid, AlgebraicSlipOptions options);

[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT AlgebraicSlipEvaluation evaluate_algebraic_eqmom_family_slip(
    const EqmomSolverCell& cell, const EqmomSolverBinding& binding, double bulk_volume_m3,
    const AlgebraicEqmomLiquidProperties& liquid, const AlgebraicSlipOptions& options,
    AlgebraicFamilyRadiusMode radius_mode = AlgebraicFamilyRadiusMode::VolumeMean);

/** Collective, atomic update of caller-owned drift. Returns the unprojected slip diagnostics.
 * The optional named escape cap is exempt from wall projection and is certified separately by motion.
 */
[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT std::vector<AlgebraicSlipEvaluation> populate_algebraic_eqmom_family_drift(
    const EqmomMesh& mesh, EqmomSolverState& state, const AlgebraicEqmomLiquidProperties& liquid,
    const AlgebraicSlipOptions& options, AlgebraicFamilyRadiusMode radius_mode = AlgebraicFamilyRadiusMode::VolumeMean,
    AlgebraicWallPolicy wall_policy = AlgebraicWallPolicy::RawTerminalVelocity, std::string_view top_boundary = {});
} // namespace SimpleFluid::Reacting
