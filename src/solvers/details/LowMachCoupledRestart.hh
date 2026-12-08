/** @file LowMachCoupledRestart.hh
 * @brief Private solver-level v14 coupled portable restart access for LowMachMixtureSolver.
 */
#pragma once

#include "solvers/LowMachMixtureSolver.hh"
#include "solvers/details/LowMachMixtureSolverInternal.hh"
#include "solvers/details/LowMachTurbulence.hh"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace SimpleFluid::Reacting::coupled_restart_detail
{
struct SIMPLEFLUID_SOLVERS_LOCAL Access
{
    struct SIMPLEFLUID_SOLVERS_LOCAL PreparedRestore
    {
        LowMachMixtureSolver::State state;
        LowMachMixtureSolver::Diagnostics diagnostics;
        std::vector<double> face_flux;
        std::shared_ptr<const LowMachMixtureSolver::QbmmPublication> publication;
        std::shared_ptr<const turbulence_detail::Candidate> turbulence_candidate;
        std::optional<std::uint64_t> accepted_qbmm_controller;
        std::optional<std::array<double, 3>> count_only_body_acceleration;
        bool count_only_force_provenance_recorded = false;
        bool explicit_family_force_recorded = false;
        bool qbmm_legacy_default_only = false;
        std::uint64_t saved_trial_nonce = 0;
        std::uint64_t archived_geometry = 0;
        double surface_elevation = 0;
        bool has_motion = false;
        bool motion_preserve = false;
        std::vector<double> motion_old_volumes, motion_new_volumes, motion_swept_rates;
        MeshMotionDiagnostics motion_diagnostics{};
    };

    [[nodiscard]] static std::vector<std::byte> encode_solver_config(
        const LowMachMixtureSolver& solver, const LowMachMixtureSolver::PlanarMotion* motion);

    [[nodiscard]] static std::vector<std::byte> serialize_solver_shard(
        const LowMachMixtureSolver& solver, const LowMachMixtureSolver::PlanarMotion* motion);

    [[nodiscard]] static PreparedRestore preflight_solver_shard(const LowMachMixtureSolver& solver,
        const LowMachMixtureSolver::PlanarMotion* motion, std::span<const std::byte> shard,
        const std::function<void(const LowMachMixtureSolver::State&)>& validate_cells);

    static void apply_prepared_restore(LowMachMixtureSolver& solver, LowMachMixtureSolver::PlanarMotion* motion,
        const LowMachMixtureSolver::ControllerLease* controller, PreparedRestore&& prepared,
        const std::function<void()>& on_staged_before_publish);
};
} // namespace SimpleFluid::Reacting::coupled_restart_detail
