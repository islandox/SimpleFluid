/** @file LowMachTurbulence.hh
 * @brief Hidden variable-density mixture SST and SST-SAS adapter for native low-Mach flow.
 */
#pragma once

#include "FVM/ALEControlVolumeState.hh"
#include "FVM/CellOperators.hh"
#include "FVM/TransportSystem.hh"
#include "solvers/BelosLinearSolver.hh"
#include "solvers/LowMachMixtureSolver.hh"
#include "solvers/details/LowMachFourierThermal.hh"
#include "solvers/details/LowMachVentedSurface.hh"

#include <Teuchos_RCP.hpp>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace SimpleFluid::Reacting::turbulence_detail
{
using Flow = LowMachMixtureSolver;
using Pack = Flow::Pack;
using Mesh = Flow::Mesh;
using LO = Pack::local_ordinal_type;
using GO = Pack::global_ordinal_type;
using ScalarField = Flow::Traits::scalar_cell_type;
using VectorField = Flow::Traits::vector_cell_type;
using TensorField = Flow::Traits::tensor_cell_type;
using FaceField = Flow::Traits::scalar_face_type;
using Vector = Flow::Vector;

struct SIMPLEFLUID_SOLVERS_LOCAL Candidate
{
    std::uint64_t geometry_epoch = 0;
    std::uint64_t wall_distance_epoch = 0;
    std::vector<double> k, omega, nu_t, mu_t, k_t, wall_distance;
    std::vector<double> sas_Q_applied;
    SSTSASStatistics sas_statistics{};
    Flow::TurbulenceDiagnostics diagnostics;
};

struct SIMPLEFLUID_SOLVERS_LOCAL InteriorFourierFace
{
    LO face = 0;
    LO owner = 0, neighbor = 0;
    std::optional<std::size_t> owned_owner, owned_neighbor;
    GO owner_gid = 0, neighbor_gid = 0;
    double area = 0, distance = 0;
    double conductance = 0;
    double t_guess_owner = 0, t_guess_neighbor = 0;
    double heat_owner_to_neighbor = 0;
};

class SIMPLEFLUID_SOLVERS_LOCAL State
{
public:
    static void validate_options(const Mesh& mesh, const Flow::Options& options);
    static void validate_no_drift(const Mesh& mesh, std::span<const Flow::CellState> cells);
    [[nodiscard]] static bool active(const Flow::Options& options) noexcept
    {
        return options.turbulence.model != TurbulenceModelType::Laminar;
    }

    State(SP<const Mesh> mesh, const Flow::Options& options);
    ~State();
    State(const State&) = delete;
    State& operator=(const State&) = delete;

    void initialize(const Flow::Options& options, Flow::State& accepted, const ScalarField& rho,
        std::span<const std::vector<double>> phase_volumes, std::span<const double> molecular_mu, const VectorField& u,
        const vented_detail::Boundary* vented, Flow::Diagnostics& initial_diagnostics);

    void begin_preview(const Flow::Options& options, const Flow::State& accepted, const FVM::ALEControlVolumeState* ale,
        const vented_detail::Boundary* vented, std::span<const double> conductivity_guess);
    void copy_lagged_conductivity(std::vector<double>& out) const;

    void update_lagged_properties(const Flow::Options& options, const Flow::State& state,
        std::span<const std::vector<double>> phase_volumes, const ScalarField& rho,
        std::span<const double> recovered_molecular_mu, const VectorField& lagged_u,
        const FVM::ALEControlVolumeState* ale, ScalarField& out_mu_eff);

    [[nodiscard]] const FVM::MeshBoundaryCache<Pack, Mesh>* resolved_wall_molecular_viscosity() const noexcept;

    void prepare_turbulent_fourier(const Flow::Options& options, const Flow::State& thermodynamic_guess,
        const Flow::State& trial_post_source, double dt, std::vector<double>& out_cell_heat_j,
        std::vector<std::size_t>& out_recipient_phase, fourier_thermal_detail::TurbulentStage& out_stage,
        double& out_total_abs_exchange_j);

    [[nodiscard]] double evaluate_turbulent_fourier_residual(const Flow::Options& options,
        const Flow::State& thermodynamic_guess, const Flow::State& recovered_trial, double dt) const;

    void update_reynolds_stress(const Flow::Options& options, const ScalarField& rho,
        const vented_detail::Boundary* vented, const FVM::ALEControlVolumeState* ale, Vector& out_local_impulse,
        double& out_local_impulse_scale);

    [[nodiscard]] Vector reynolds_stress_force(LO cell) const noexcept;

    void advance_post_convergence(const Flow::Options& options, const Flow::State& accepted, Flow::State& trial,
        const ScalarField& old_rho, const ScalarField& new_rho, const FaceField& mass_flux, const VectorField& trial_u,
        std::span<const std::vector<double>> trial_volumes, std::span<const double> trial_molecular_mu, double dt,
        const FVM::ALEControlVolumeState* ale, const vented_detail::Boundary* vented, Vector local_reynolds_impulse,
        double local_reynolds_scale, double total_abs_fourier_exchange_j);

    [[nodiscard]] std::shared_ptr<const Candidate> capture_candidate(const Flow::Options& options) const;
    [[nodiscard]] const std::shared_ptr<const Candidate>& accepted_candidate() const noexcept
    {
        return d_accepted_snapshot;
    }

    void restore_accepted() noexcept;
    [[nodiscard]] std::shared_ptr<const Candidate> stage_candidate(const Flow::Options& options,
        const Candidate& candidate, Flow::Diagnostics& diagnostics, const Flow::State* archived_state = nullptr);
    void publish_staged_candidate(std::shared_ptr<const Candidate> candidate) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> m;
    std::shared_ptr<const Candidate> d_accepted_snapshot;
};
} // namespace SimpleFluid::Reacting::turbulence_detail
