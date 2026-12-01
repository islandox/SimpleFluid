/** @file LowMachQbmmCelata2007Slip.hh
 * @brief Opt-in Celata terminal slip closures for native QMOM and EQMOM.
 */
#pragma once

#include "solvers/LowMachEqmom.hh"

#include <functional>
#include <optional>
#include <variant>

namespace SimpleFluid::Reacting
{
struct Celata2007SlipOptions
{
    vec3<double> gravity_m_per_s2{};
    QbmmApplicabilityGate gate = QbmmApplicabilityGate::ReportOnly;
    int max_iterations = 100;
    double relative_tolerance = 1e-10;
};

enum class Celata2007FamilyRadiusMode
{
    VolumeMean,
    SauterMean
};

enum class Celata2007WallPolicy
{
    RawTerminalVelocity,
    ZeroNormalAtImpermeableWalls
};

/** Liquid density comes from the carrier's physical concentration and catalog. */
struct Celata2007QbmmLiquidProperties
{
    std::variant<double, std::function<double(const QbmmNodeSlipInput&)>> mu_l; ///< Pa s.
    std::variant<double, std::shared_ptr<const SurfaceTensionLaw>> sigma;       ///< N/m or a law at gas temperature.
};

struct Celata2007LiquidProperties
{
    double rho_l = 0, mu_l = 0;  ///< kg/m³, Pa s.
    std::optional<double> sigma; ///< N/m. When absent, use the EQMOM binding's surface-tension law.
};

struct Celata2007EqmomLiquidProperties
{
    std::variant<Celata2007LiquidProperties, std::function<Celata2007LiquidProperties(const EqmomSolverCell&, double)>>
        source; ///< An immutable constant or deterministic MPI-free evaluator at recovered gas temperature in K.
};

struct Celata2007SlipEvaluation
{
    vec3<double> velocity{};
    double speed = 0, radius = 0, diameter = 0;
    double rho_l = 0, rho_g = 0, mu_l = 0, sigma = 0;
    double reynolds = 0, eotvos = 0, drag_coefficient = 0;
    bool within_experimental_range = false, occupied = false;
};

/** Evaluate an occupied sphere. All dimensional inputs and outputs use SI units. */
[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT Celata2007SlipEvaluation evaluate_celata2007_slip(
    double radius, double rho_l, double rho_g, double mu_l, double sigma, const Celata2007SlipOptions& options);

[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT Celata2007SlipEvaluation evaluate_celata2007_qbmm_node_slip(
    const QbmmNodeSlipInput& input, const SpeciesCatalog& catalog, const Celata2007QbmmLiquidProperties& liquid,
    const Celata2007SlipOptions& options);

/** The identity and revision describe all properties of the immutable supplied law. */
[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT std::shared_ptr<const QbmmNodeSlipLaw> make_celata2007_qbmm_node_slip_law(
    std::shared_ptr<const SpeciesCatalog> catalog, Celata2007QbmmLiquidProperties liquid, Celata2007SlipOptions options,
    std::string identity = "Celata2007", std::uint64_t revision = 1, bool bind_body_acceleration = false);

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
