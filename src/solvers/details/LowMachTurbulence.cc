/** @file LowMachTurbulence.cc
 * @brief Turbulence state ownership, diagnostics, and accepted-state transactions.
 */
#include "solvers/details/LowMachTurbulenceImpl.hh"

#include "equations/CollectiveValidation.hh"
#include "geometry/GeometryEpoch.hh"
#include "solvers/details/LowMachEqmomNativeThermal.hh"
#include "solvers/details/LowMachMixtureSolverInternal.hh"
#include "solvers/details/LowMachViscousMomentum.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

namespace SimpleFluid::Reacting::turbulence_detail
{
namespace
{
using low_mach_detail::check;
using low_mach_detail::phase_mass;

void check_finite_nonnegative(std::span<const double> values, const char* context)
{
    for (const double v : values)
        if (!std::isfinite(v) || v < 0.0)
            throw std::invalid_argument(context);
}
} // namespace

State::Impl::Impl(SP<const Mesh> grid, const Flow::Options& options)
    : mesh(std::move(grid)), k(mesh, options.turbulence.initial_turbulent_kinetic_energy, "turb_accepted_k"),
      omega(mesh, options.turbulence.initial_specific_dissipation_rate, "turb_accepted_omega"),
      nu_t(mesh, 0.0, "turb_accepted_nu_t"), mu_t(mesh, 0.0, "turb_accepted_mu_t"), k_t(mesh, 0.0, "turb_accepted_k_t"),
      wall_distance(mesh, 1.0, "turb_wall_distance"),
      trial_k(mesh, options.turbulence.initial_turbulent_kinetic_energy, "turb_trial_k"),
      trial_omega(mesh, options.turbulence.initial_specific_dissipation_rate, "turb_trial_omega"),
      trial_nu_t(mesh, 0.0, "turb_trial_nu_t"), trial_mu_t(mesh, 0.0, "turb_trial_mu_t"),
      trial_k_t(mesh, 0.0, "turb_trial_k_t"), staged_wall_distance(mesh, 1.0, "turb_staged_wall_distance"),
      molecular_mu(mesh, 0.0, "turb_molecular_mu"), cp_mix(mesh, 0.0, "turb_cp_mix"),
      k_diffusivity(mesh, 0.0, "turb_k_diffusivity"), omega_diffusivity(mesh, 0.0, "turb_omega_diffusivity"),
      k_source(mesh, 0.0, "turb_k_source"), k_sink(mesh, 0.0, "turb_k_sink"),
      omega_source(mesh, 0.0, "turb_omega_source"), omega_sink(mesh, 0.0, "turb_omega_sink"),
      two_thirds_rho_k(mesh, 0.0, "turb_two_thirds_rho_k"), unit(mesh, 1.0, "turb_unit_weight"),
      scalar_scratch(mesh, 0.0, "turb_scalar_scratch"), t_guess_field(mesh, 0.0, "turb_t_guess"),
      face_fourier_g(mesh, 0.0, "turb_face_fourier_g"), face_fourier_q(mesh, 0.0, "turb_face_fourier_q"),
      k_grad(mesh, "turb_k_grad"), omega_grad(mesh, "turb_omega_grad"), u_comp_grad(mesh, "turb_u_comp_grad"),
      reynolds_stress_force(mesh, "turb_reynolds_stress_force"), velocity_grad(mesh, "turb_velocity_grad"),
      ls_gradient_cache(mesh), solid_wall_names(resolve_solid_wall_names(*mesh, options)),
      resolved_wall_treatment_names(resolve_sst_wall_treatment_names(*mesh, options, solid_wall_names)),
      resolved_wall_name_set(resolved_wall_treatment_names.begin(), resolved_wall_treatment_names.end())
{
    if (options.turbulence.model == TurbulenceModelType::SSTKOmegaSAS)
    {
        sas_laplacian.emplace(mesh, "turb_sas_velocity_laplacian");
        sas_delta.resize(mesh->num_owned_cells(), 0.0);
        sas_q_applied.resize(mesh->num_owned_cells(), 0.0);
    }
    transport_geometry = std::make_unique<FVM::TransportGeometryCache<Mesh>>(*mesh);
    cached_geometry_epoch = mesh_geometry_epoch(*mesh);
    wall_scalar_diffusivity.mesh = mesh;
}

void State::Impl::copy_scalar_values(const ScalarField& field, std::vector<double>& out)
{
    const size_t nc = field.mesh().num_owned_cells();
    out.resize(nc);
    const auto view = field.owned_read_view();
    for (size_t c = 0; c < nc; ++c)
        out[c] = static_cast<double>(view(static_cast<LO>(c), 0));
}

void State::Impl::write_scalar_values(std::span<const double> values, ScalarField& field)
{
    const size_t nc = field.mesh().num_owned_cells();
    check(values.size() == nc, "Turbulence scalar snapshot size does not match owned cell count.");
    {
        auto view = field.owned_write_view();
        for (size_t c = 0; c < nc; ++c)
            view(static_cast<LO>(c), 0) = values[c];
    }
}

void State::Impl::write_and_sync_scalar_values(std::span<const double> values, ScalarField& field)
{
    write_scalar_values(values, field);
    field.sync_ghosts();
}

void State::Impl::build_diagnostics(const Flow::Options& options, bool has_sas, const SSTSASStatistics& sas_stats,
    const ScalarField& k_src, const ScalarField& w_src, const ScalarField& nut_src, const ScalarField& mut_src,
    const ScalarField& kt_src, const ScalarField& dw_src, std::span<const double> sas_q,
    const LinearSolveSummary& k_lin, const LinearSolveSummary& w_lin, const PositivityClippingStatistics& local_clip,
    Vector local_reynolds_imp, double local_reynolds_scale, double total_fourier_exchange_j,
    Flow::TurbulenceDiagnostics& out) const
{
    out = {};
    out.model = options.turbulence.model;
    out.wall_treatment = options.turbulence.wall_treatment;
    out.geometry_epoch = mesh_geometry_epoch(*mesh);
    out.wall_distance_epoch = wall_distance_epoch;
    out.sas_active = has_sas;
    out.sas = sas_stats;
    out.k_linear = k_lin;
    out.omega_linear = w_lin;
    out.integrated_turbulent_fourier_exchange_j = total_fourier_exchange_j;

    std::array<double, 7> local_min{}, global_min{};
    local_min.fill(std::numeric_limits<double>::infinity());
    std::array<double, 7> local_max{}, global_max{};
    local_max.fill(0.0);
    collective_detail::collective_local_validation(*mesh, "Stage Low-Mach turbulence diagnostics",
        [&]
        {
            copy_scalar_values(k_src, out.cells.k);
            copy_scalar_values(w_src, out.cells.omega);
            copy_scalar_values(nut_src, out.cells.nu_t);
            copy_scalar_values(mut_src, out.cells.mu_t);
            copy_scalar_values(kt_src, out.cells.k_t);
            copy_scalar_values(dw_src, out.cells.wall_distance);
            if (has_sas)
                out.cells.sas_Q_applied.assign(sas_q.begin(), sas_q.end());

            const size_t nc = mesh->num_owned_cells();
            const auto force_view = reynolds_stress_force.owned_read_view();
            for (size_t c = 0; c < nc; ++c)
            {
                const std::array<double, 6> vals{out.cells.k[c], out.cells.omega[c], out.cells.nu_t[c],
                    out.cells.mu_t[c], out.cells.k_t[c], out.cells.wall_distance[c]};
                for (size_t i = 0; i < 6; ++i)
                {
                    local_min[i] = std::min(local_min[i], vals[i]);
                    local_max[i] = std::max(local_max[i], vals[i]);
                }
                const LO cell = static_cast<LO>(c);
                const double fmag = std::hypot(force_view(cell, 0), force_view(cell, 1), force_view(cell, 2));
                local_min[6] = 0.0;
                local_max[6] = std::max(local_max[6], fmag);
            }
        });
    const auto comm = mesh->owned_cell_map()->getComm();
    Teuchos::reduceAll(
        *comm, Teuchos::REDUCE_MIN, static_cast<int>(local_min.size()), local_min.data(), global_min.data());
    Teuchos::reduceAll(
        *comm, Teuchos::REDUCE_MAX, static_cast<int>(local_max.size()), local_max.data(), global_max.data());

    out.min_k = global_min[0];
    out.max_k = global_max[0];
    out.min_omega = global_min[1];
    out.max_omega = global_max[1];
    out.min_nu_t = global_min[2];
    out.max_nu_t = global_max[2];
    out.min_mu_t = global_min[3];
    out.max_mu_t = global_max[3];
    out.min_k_t = global_min[4];
    out.max_k_t = global_max[4];
    out.min_wall_distance = global_min[5];
    out.max_wall_distance = global_max[5];
    out.maximum_reynolds_stress_force_n_per_m3 = global_max[6];

    const std::array<double, 6> local_sum{local_reynolds_imp.x, local_reynolds_imp.y, local_reynolds_imp.z,
        local_reynolds_scale, static_cast<double>(local_clip.count), local_clip.volume_integral};
    std::array<double, 6> global_sum{};
    Teuchos::reduceAll(
        *comm, Teuchos::REDUCE_SUM, static_cast<int>(local_sum.size()), local_sum.data(), global_sum.data());
    double max_clip_corr = local_clip.max_correction;
    double global_clip_corr = 0.0;
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &max_clip_corr, &global_clip_corr);
    out.reynolds_stress_impulse = {global_sum[0], global_sum[1], global_sum[2]};
    out.reynolds_stress_impulse_magnitude = global_sum[3];
    out.clipping = {static_cast<std::size_t>(std::llround(global_sum[4])), global_clip_corr, global_sum[5]};
}

State::State(SP<const Mesh> mesh, const Flow::Options& options) : m(std::make_unique<Impl>(std::move(mesh), options)) {}

State::~State() = default;

void State::initialize(const Flow::Options& options, Flow::State& accepted, const ScalarField& rho,
    std::span<const std::vector<double>> phase_volumes, std::span<const double> molecular_mu, const VectorField& u,
    const vented_detail::Boundary* vented, Flow::Diagnostics& initial_diagnostics)
{
    validate_no_drift(*m->mesh, accepted.cells);
    const size_t nc = m->mesh->num_owned_cells();
    collective_detail::collective_local_validation(*m->mesh, "Initialize Low-Mach turbulence state",
        [&]
        {
            auto kv = m->k.owned_write_view();
            auto wv = m->omega.owned_write_view();
            for (size_t c = 0; c < nc; ++c)
            {
                auto& cell = accepted.cells[c];
                const double k_val =
                    cell.turbulent_kinetic_energy.value_or(options.turbulence.initial_turbulent_kinetic_energy);
                const double w_val =
                    cell.specific_dissipation_rate.value_or(options.turbulence.initial_specific_dissipation_rate);
                check(std::isfinite(k_val) && k_val >= options.turbulence.min_turbulent_kinetic_energy &&
                          std::isfinite(w_val) && w_val >= options.turbulence.min_specific_dissipation_rate,
                    "Initial per-cell turbulence values violate finiteness or lower floors.");
                cell.turbulent_kinetic_energy = k_val;
                cell.specific_dissipation_rate = w_val;
                kv(static_cast<LO>(c), 0) = k_val;
                wv(static_cast<LO>(c), 0) = w_val;
            }
        });
    m->k.sync_ghosts();
    m->omega.sync_ghosts();

    m->ensure_wall_distance(options, vented);
    m->populate_molecular_and_cp(options, accepted, phase_volumes, molecular_mu);
    const viscous_momentum_detail::BoundaryVelocity walls(*m->mesh, options.wall_momentum, nullptr);
    m->evaluate_properties_from_state(
        options, accepted, m->k, m->omega, rho, u, walls, m->nu_t, m->mu_t, m->k_t, nullptr);

    m->sas_accepted_stats = {};
    m->sas_accepted_stats.valid = false;
    if (!m->sas_q_applied.empty())
        std::ranges::fill(m->sas_q_applied, 0.0);

    std::shared_ptr<Candidate> snap;
    collective_detail::collective_local_validation(*m->mesh, "Stage initialized Low-Mach turbulence",
        [&]
        {
            snap = std::make_shared<Candidate>();
            snap->geometry_epoch = mesh_geometry_epoch(*m->mesh);
            snap->wall_distance_epoch = m->wall_distance_epoch;
            Impl::copy_scalar_values(m->k, snap->k);
            Impl::copy_scalar_values(m->omega, snap->omega);
            Impl::copy_scalar_values(m->nu_t, snap->nu_t);
            Impl::copy_scalar_values(m->mu_t, snap->mu_t);
            Impl::copy_scalar_values(m->k_t, snap->k_t);
            Impl::copy_scalar_values(m->wall_distance, snap->wall_distance);
            check_finite_nonnegative(snap->nu_t, "Initial nu_t is invalid.");
            check_finite_nonnegative(snap->mu_t, "Initial mu_t is invalid.");
            check_finite_nonnegative(snap->k_t, "Initial k_t is invalid.");
            check_finite_nonnegative(snap->wall_distance, "Initial wall distance is invalid.");
            snap->sas_statistics = m->sas_accepted_stats;
            snap->sas_Q_applied = m->sas_q_applied;
        });

    const bool has_sas =
        options.turbulence.model == TurbulenceModelType::SSTKOmegaSAS && options.turbulence.sas.enabled;
    m->reynolds_stress_force.put_scalar(Vector{});
    m->build_diagnostics(options, has_sas, m->sas_accepted_stats, m->k, m->omega, m->nu_t, m->mu_t, m->k_t,
        m->wall_distance, m->sas_q_applied, {}, {}, {}, Vector{}, 0.0, 0.0, snap->diagnostics);
    collective_detail::collective_local_validation(*m->mesh, "Publish initialized Low-Mach turbulence diagnostics",
        [&] { initial_diagnostics.turbulence = snap->diagnostics; });
    d_accepted_snapshot = std::move(snap);
}

void State::begin_preview(const Flow::Options& options, const Flow::State& accepted,
    const FVM::ALEControlVolumeState* ale, const vented_detail::Boundary* vented,
    std::span<const double> conductivity_guess)
{
    validate_no_drift(*m->mesh, accepted.cells);
    m->ensure_wall_distance(options, vented, d_accepted_snapshot.get());
    m->last_fourier_faces.clear();
    m->last_fourier_active = false;
    m->reynolds_stress_force.put_scalar(Vector{});
    // The first Fourier exchange uses a lagged cell coefficient. Rebuild its
    // face conductances on this geometry and re-evaluate the closure before
    // the residual check. Never carry wall distances, k or omega candidates.
    m->trial_nu_t.owned_data().update(1.0, m->nu_t.owned_data(), 0.0);
    m->trial_mu_t.owned_data().update(1.0, m->mu_t.owned_data(), 0.0);
    if (conductivity_guess.empty())
        m->trial_k_t.owned_data().update(1.0, m->k_t.owned_data(), 0.0);
    else
        Impl::write_scalar_values(conductivity_guess, m->trial_k_t);
    m->trial_nu_t.sync_ghosts();
    m->trial_mu_t.sync_ghosts();
    m->trial_k_t.sync_ghosts();
    (void) ale;
}

void State::copy_lagged_conductivity(std::vector<double>& out) const
{
    Impl::copy_scalar_values(m->trial_k_t, out);
}

std::shared_ptr<const Candidate> State::capture_candidate(const Flow::Options& options) const
{
    auto cand = std::make_shared<Candidate>();
    cand->geometry_epoch = mesh_geometry_epoch(*m->mesh);
    cand->wall_distance_epoch = m->wall_distance_epoch;
    Impl::copy_scalar_values(m->trial_k, cand->k);
    Impl::copy_scalar_values(m->trial_omega, cand->omega);
    Impl::copy_scalar_values(m->trial_nu_t, cand->nu_t);
    Impl::copy_scalar_values(m->trial_mu_t, cand->mu_t);
    Impl::copy_scalar_values(m->trial_k_t, cand->k_t);
    Impl::copy_scalar_values(m->wall_distance, cand->wall_distance);
    cand->sas_statistics = m->sas_trial_stats;
    cand->sas_Q_applied = m->sas_q_applied;
    cand->diagnostics = m->trial_diagnostics;
    (void) options;
    return cand;
}

void State::restore_accepted() noexcept
{
    if (!d_accepted_snapshot)
        return;
    try
    {
        const auto& snap = *d_accepted_snapshot;
        m->ensure_geometry();
        Impl::write_and_sync_scalar_values(snap.k, m->k);
        Impl::write_and_sync_scalar_values(snap.omega, m->omega);
        Impl::write_and_sync_scalar_values(snap.nu_t, m->nu_t);
        Impl::write_and_sync_scalar_values(snap.mu_t, m->mu_t);
        Impl::write_and_sync_scalar_values(snap.k_t, m->k_t);
        Impl::write_and_sync_scalar_values(snap.wall_distance, m->wall_distance);
        m->wall_distance_epoch = snap.wall_distance_epoch;
        m->sas_accepted_stats = snap.sas_statistics;
        m->sas_q_applied = snap.sas_Q_applied;
        m->last_fourier_faces.clear();
        m->last_fourier_active = false;
        m->reynolds_stress_force.put_scalar(Vector{});
    }
    catch (...)
    {
    }
}

std::shared_ptr<const Candidate> State::stage_candidate(const Flow::Options& options, const Candidate& candidate,
    Flow::Diagnostics& diagnostics, const Flow::State* archived_state)
{
    const size_t nc = m->mesh->num_owned_cells();
    const auto epoch = mesh_geometry_epoch(*m->mesh);
    std::shared_ptr<Candidate> staged;
    collective_detail::collective_local_validation(*m->mesh, "Stage turbulence candidate state",
        [&]
        {
            check(candidate.k.size() == nc && candidate.omega.size() == nc && candidate.nu_t.size() == nc &&
                      candidate.mu_t.size() == nc && candidate.k_t.size() == nc &&
                      candidate.wall_distance.size() == nc &&
                      (candidate.sas_Q_applied.empty() || candidate.sas_Q_applied.size() == nc),
                "Turbulence candidate snapshot size does not match live owned mesh.");
            check_finite_nonnegative(candidate.k, "Candidate k is invalid.");
            check_finite_nonnegative(candidate.omega, "Candidate omega is invalid.");
            check_finite_nonnegative(candidate.nu_t, "Candidate nu_t is invalid.");
            check_finite_nonnegative(candidate.mu_t, "Candidate mu_t is invalid.");
            check_finite_nonnegative(candidate.k_t, "Candidate k_t is invalid.");
            check_finite_nonnegative(candidate.wall_distance, "Candidate wall distance is invalid.");
            check_finite_nonnegative(candidate.sas_Q_applied, "Candidate SAS source is invalid.");
            for (size_t c = 0; c < nc; ++c)
            {
                check(candidate.k[c] >= options.turbulence.min_turbulent_kinetic_energy &&
                          candidate.omega[c] >= options.turbulence.min_specific_dissipation_rate,
                    "Turbulence candidate violates the k or omega floor.");
                if (archived_state)
                {
                    const auto& cell = archived_state->cells[c];
                    check(cell.turbulent_kinetic_energy == candidate.k[c] &&
                              cell.specific_dissipation_rate == candidate.omega[c],
                        "Archived turbulence fields disagree with the flow cell state.");
                    std::vector<double> phase_volumes;
                    if (options.turbulence.mixture_specific_heat_capacity)
                    {
                        phase_volumes.resize(cell.phases.size());
                        for (size_t a = 0; a < cell.phases.size(); ++a)
                            phase_volumes[a] = eqmom_native_detail::sample_accepted_phase(cell, options, a).volume;
                    }
                    double mass = 0.0;
                    for (const auto& phase : cell.phases)
                        mass += phase_mass(phase);
                    const double cp = Impl::compute_cell_cp(options, cell, phase_volumes, mass);
                    check(std::isfinite(candidate.mu_t[c] * cp / options.turbulence.turbulent_prandtl_number),
                        "Archived turbulence conductivity closure overflows.");
                }
            }
            if (!diagnostics.turbulence)
                diagnostics.turbulence = candidate.diagnostics;
            diagnostics.turbulence->geometry_epoch = epoch;
            diagnostics.turbulence->wall_distance_epoch = epoch;

            staged = std::make_shared<Candidate>(candidate);
            staged->geometry_epoch = epoch;
            staged->wall_distance_epoch = epoch;
            staged->diagnostics.geometry_epoch = epoch;
            staged->diagnostics.wall_distance_epoch = epoch;
            m->staged_sas_q_applied = candidate.sas_Q_applied;

            Impl::write_scalar_values(candidate.k, m->trial_k);
            Impl::write_scalar_values(candidate.omega, m->trial_omega);
            Impl::write_scalar_values(candidate.nu_t, m->trial_nu_t);
            Impl::write_scalar_values(candidate.mu_t, m->trial_mu_t);
            Impl::write_scalar_values(candidate.k_t, m->trial_k_t);
            Impl::write_scalar_values(candidate.wall_distance, m->staged_wall_distance);
        });
    m->ensure_geometry();
    m->trial_k.sync_ghosts();
    m->trial_omega.sync_ghosts();
    m->trial_nu_t.sync_ghosts();
    m->trial_mu_t.sync_ghosts();
    m->trial_k_t.sync_ghosts();
    m->staged_wall_distance.sync_ghosts();
    return staged;
}

void State::publish_staged_candidate(std::shared_ptr<const Candidate> candidate) noexcept
{
    const auto swap_storage = [](ScalarField& accepted, ScalarField& staged)
    {
        accepted.owned_data().swap(staged.owned_data());
        accepted.overlap_data().swap(staged.overlap_data());
    };
    swap_storage(m->k, m->trial_k);
    swap_storage(m->omega, m->trial_omega);
    swap_storage(m->nu_t, m->trial_nu_t);
    swap_storage(m->mu_t, m->trial_mu_t);
    swap_storage(m->k_t, m->trial_k_t);
    swap_storage(m->wall_distance, m->staged_wall_distance);
    m->wall_distance_epoch = candidate->wall_distance_epoch;
    m->sas_accepted_stats = candidate->sas_statistics;
    m->sas_q_applied.swap(m->staged_sas_q_applied);
    d_accepted_snapshot.swap(candidate);
}
} // namespace SimpleFluid::Reacting::turbulence_detail
