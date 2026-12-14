/** @file LowMachTurbulenceImpl.hh
 * @brief Private accepted fields, trial workspaces, and geometry caches for mixture turbulence.
 */
#pragma once

#include "FVM/BoundaryCache.hh"
#include "equations/turbulence/TurbulenceScalarTransportEquation.hh"
#include "solvers/details/LowMachTurbulence.hh"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace SimpleFluid::Reacting::viscous_momentum_detail
{
class SIMPLEFLUID_SOLVERS_LOCAL BoundaryVelocity;
}

namespace SimpleFluid::Reacting::turbulence_detail
{
struct SIMPLEFLUID_SOLVERS_LOCAL State::Impl
{
    Impl(SP<const Mesh> grid, const Flow::Options& options);

    SP<const Mesh> mesh;
    ScalarField k, omega, nu_t, mu_t, k_t, wall_distance;
    ScalarField trial_k, trial_omega, trial_nu_t, trial_mu_t, trial_k_t, staged_wall_distance;
    ScalarField molecular_mu, cp_mix;
    ScalarField k_diffusivity, omega_diffusivity, k_source, k_sink, omega_source, omega_sink;
    ScalarField two_thirds_rho_k, unit, scalar_scratch, t_guess_field;
    FaceField face_fourier_g, face_fourier_q;
    VectorField k_grad, omega_grad, u_comp_grad, reynolds_stress_force;
    TensorField velocity_grad;
    std::optional<VectorField> sas_laplacian;
    std::vector<double> sas_delta, sas_q_applied, staged_sas_q_applied;
    SSTSASStatistics sas_accepted_stats{}, sas_trial_stats{};

    std::unique_ptr<FVM::TransportGeometryCache<Mesh>> transport_geometry;
    FVM::CellGradientCache<Pack, Mesh> ls_gradient_cache;
    std::uint64_t cached_geometry_epoch = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t wall_distance_epoch = std::numeric_limits<std::uint64_t>::max();

    std::vector<std::string> solid_wall_names;
    std::vector<std::string> resolved_wall_treatment_names;
    std::unordered_set<std::string> resolved_wall_name_set;
    std::vector<std::uint64_t> wall_cache_order;
    std::unordered_map<std::uint64_t, std::vector<double>> wall_distance_cache;

    BelosLinearSolver<Pack> k_solver, omega_solver;
    Teuchos::RCP<Pack::matrix_type> k_matrix, omega_matrix;
    std::uint64_t matrix_geometry_epoch = std::numeric_limits<std::uint64_t>::max();
    std::vector<double> wall_normal_distance;
    FVM::MeshBoundaryCache<Pack, Mesh> wall_scalar_diffusivity;

    std::vector<InteriorFourierFace> last_fourier_faces;
    bool last_fourier_active = false;
    Flow::TurbulenceDiagnostics trial_diagnostics{};

    static void copy_scalar_values(const ScalarField& field, std::vector<double>& out);
    static void write_scalar_values(std::span<const double> values, ScalarField& field);
    static void write_and_sync_scalar_values(std::span<const double> values, ScalarField& field);

    static std::vector<std::string> resolve_solid_wall_names(const Mesh& mesh, const Flow::Options& options);
    static std::vector<std::string> resolve_sst_wall_treatment_names(
        const Mesh& mesh, const Flow::Options& options, const std::vector<std::string>& solid_walls);
    void ensure_geometry();
    void cache_wall_distance_epoch(std::uint64_t epoch, std::vector<double> values);
    void ensure_wall_distance(
        const Flow::Options& options, const vented_detail::Boundary* vented, const Candidate* accepted = nullptr);
    BoundaryCondition resolve_scalar_bc(
        const Flow::Options& options, int batch_id, size_t in_batch_id, bool is_k, const ScalarField& rho_field) const;
    void update_wall_scalar_diffusivity_cache(const Flow::Options& options);

    template<class BoundaryCondFn, class BoundaryValFn>
    void reconstruct_scalar_gradient(FVM::CellGradientScheme scheme, const ScalarField& field, BoundaryCondFn&& bc,
        BoundaryValFn&& bval, VectorField& out_grad);
    void reconstruct_velocity_grad(
        const Flow::Options& options, const VectorField& vel, const viscous_momentum_detail::BoundaryVelocity& walls);
    void reconstruct_turbulence_scalar_gradients(const Flow::Options& options, const ScalarField& k_field,
        const ScalarField& omega_field, const ScalarField& rho_field);
    void populate_molecular_and_cp(const Flow::Options& options, const Flow::State& state,
        std::span<const std::vector<double>> volumes, std::span<const double> recovered_molecular_mu);
    void evaluate_properties_from_state(const Flow::Options& options, const Flow::State& state,
        const ScalarField& k_field, const ScalarField& omega_field, const ScalarField& rho_field,
        const VectorField& vel, const viscous_momentum_detail::BoundaryVelocity& walls, ScalarField& out_nu_t,
        ScalarField& out_mu_t, ScalarField& out_k_t, ScalarField* out_mu_eff);

    void assemble_weighted_scalar_sources(const Flow::Options& options, const ScalarField& new_rho, double dt,
        std::span<const double> volumes, bool sas_active);
    PositivityClippingStatistics solve_weighted_scalar(const Flow::Options& options, bool is_k,
        const ScalarField& accepted_phi, const ScalarField& diffusivity, const ScalarField& old_rho,
        const ScalarField& new_rho, const FaceField& mass_flux, const ScalarField& expl_source,
        const ScalarField& impl_sink, double floor_value, double dt, const FVM::ALEControlVolumeState* ale,
        ScalarField& candidate_phi, LinearSolveSummary& summary);

    static double compute_cell_cp(
        const Flow::Options& options, const Flow::CellState& cell, std::span<const double> volumes, double cell_mass);
    void prepare_fourier_temperatures(const Flow::State& thermodynamic_guess, const Flow::State& trial_post_source,
        std::span<double> t_guess, std::span<std::size_t> out_recipient_phase);
    void evaluate_fourier_faces(const Flow::Options& options, double dt);
    void accumulate_fourier_heat(const Flow::Options& options, const Flow::State& thermodynamic_guess,
        const Flow::State& trial_post_source, std::span<const double> t_guess, std::span<double> out_cell_heat_j,
        fourier_thermal_detail::TurbulentStage& out_stage, double& out_total_abs_exchange_j);

    void build_diagnostics(const Flow::Options& options, bool has_sas, const SSTSASStatistics& sas_stats,
        const ScalarField& k_src, const ScalarField& w_src, const ScalarField& nut_src, const ScalarField& mut_src,
        const ScalarField& kt_src, const ScalarField& dw_src, std::span<const double> sas_q,
        const LinearSolveSummary& k_lin, const LinearSolveSummary& w_lin,
        const PositivityClippingStatistics& local_clip, Vector local_reynolds_imp, double local_reynolds_scale,
        double total_fourier_exchange_j, Flow::TurbulenceDiagnostics& out) const;
};
} // namespace SimpleFluid::Reacting::turbulence_detail
