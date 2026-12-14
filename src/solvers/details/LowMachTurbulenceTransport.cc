/** @file LowMachTurbulenceTransport.cc
 * @brief Gradient reconstruction, lagged closure, and weighted SST/SST-SAS transport.
 */
#include "solvers/details/LowMachTurbulenceImpl.hh"

#include "FVM/MomentCorrectedGaussGradient.hh"
#include "FVM/TransportSystemFactory.hh"
#include "FVM/VectorLaplacian.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/turbulence/SSTKOmegaEquation.hh"
#include "equations/turbulence/SSTSASSource.hh"
#include "materials/MixtureTransportProperties.hh"
#include "solvers/details/LowMachMixtureSolverInternal.hh"
#include "solvers/details/LowMachViscousMomentum.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <utility>

namespace SimpleFluid::Reacting::turbulence_detail
{
namespace
{
using low_mach_detail::check;
using low_mach_detail::phase_mass;

/** Local sums and extrema from this source evaluation only. */
struct SasSourceTotals
{
    std::array<double, 7> local{};
    double minimum = std::numeric_limits<double>::max();
    double maximum = 0.0;

    void record(double vol, double q_sas, bool time_limited)
    {
        const bool is_active = q_sas > 0.0;
        local[0] += 1.0;
        local[1] += is_active ? 1.0 : 0.0;
        local[2] += time_limited ? 1.0 : 0.0;
        local[3] += vol;
        local[4] += vol * q_sas;
        local[5] += is_active ? vol : 0.0;
        local[6] += time_limited ? vol : 0.0;
        minimum = std::min(minimum, q_sas);
        maximum = std::max(maximum, q_sas);
    }

    void reduce(const Mesh& mesh, SSTSASStatistics& stats) const
    {
        std::array<double, 7> sums{};
        const auto comm = mesh.owned_cell_map()->getComm();
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_SUM, 7, local.data(), sums.data());
        double min_src = 0.0, max_src = 0.0;
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, 1, &minimum, &min_src);
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &maximum, &max_src);
        check(sums[0] > 0.0 && sums[3] > 0.0 && std::ranges::all_of(sums, [](double v) { return std::isfinite(v); }),
            "Low-Mach SAS global statistics require finite positive total volume and cell count.");
        stats.valid = true;
        stats.active_cell_fraction = sums[1] / sums[0];
        stats.cap_active_cell_fraction = sums[2] / sums[0];
        stats.min_source = min_src;
        stats.max_source = max_src;
        stats.volume_integrated_source = sums[4];
        stats.volume_mean_source = sums[4] / sums[3];
        stats.active_volume_fraction = sums[5] / sums[3];
        stats.cap_active_volume_fraction = sums[6] / sums[3];
    }
};

std::pair<double, double> strain_and_rotation_squares(const auto& ugv, LO cell)
{
    double strain_squared = 0.0, rotation_squared = 0.0;
    for (size_t row = 0; row < 3; ++row)
        for (size_t col = 0; col < 3; ++col)
        {
            const double gij = ugv(cell, row * 3 + col);
            const double gji = ugv(cell, col * 3 + row);
            const double sij = 0.5 * (gij + gji);
            const double wij = 0.5 * (gij - gji);
            strain_squared += sij * sij;
            rotation_squared += wij * wij;
        }
    return {strain_squared, rotation_squared};
}
} // namespace

template<class BoundaryCondFn, class BoundaryValFn>
void State::Impl::reconstruct_scalar_gradient(FVM::CellGradientScheme scheme, const ScalarField& field,
    BoundaryCondFn&& bc, BoundaryValFn&& bval, VectorField& out_grad)
{
    if (scheme == FVM::CellGradientScheme::GaussLinear)
        FVM::moment_corrected_gauss_cell_gradient<1>(field, bc, bval, out_grad, *transport_geometry);
    else
        FVM::cell_gradient(field, bc, bval, out_grad, ls_gradient_cache);
}

void State::Impl::reconstruct_velocity_grad(
    const Flow::Options& options, const VectorField& vel, const viscous_momentum_detail::BoundaryVelocity& walls)
{
    const auto vel_view = vel.local_read_view();
    for (size_t axis = 0; axis < 3; ++axis)
    {
        {
            auto comp_view = scalar_scratch.owned_write_view();
            for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
            {
                const LO cell = static_cast<LO>(c);
                comp_view(cell, 0) = vel_view(cell, axis);
            }
        }
        scalar_scratch.sync_ghosts();
        const auto bc = [&](int batch, size_t index) { return walls.component(batch, index, axis); };
        const auto bval = [&](int batch, size_t index) { return bc(batch, index).value; };
        collective_detail::collective_local_validation(*mesh, "Turbulence velocity gradient reconstruction",
            [&]
            {
                reconstruct_scalar_gradient(options.turbulence.gradient_scheme, scalar_scratch, bc, bval, u_comp_grad);
                const auto ugrad = u_comp_grad.owned_read_view();
                auto grad_view = velocity_grad.owned_write_view();
                for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
                {
                    const LO cell = static_cast<LO>(c);
                    for (size_t col = 0; col < 3; ++col)
                        grad_view(cell, axis * 3 + col) = ugrad(cell, col);
                }
            });
    }
    velocity_grad.sync_ghosts();
}

void State::Impl::reconstruct_turbulence_scalar_gradients(const Flow::Options& options, const ScalarField& k_field,
    const ScalarField& omega_field, const ScalarField& rho_field)
{
    const auto reconstruct = [&](const ScalarField& field, VectorField& grad, bool is_k)
    {
        const auto bc = [&](int batch_id, size_t in_batch_id)
        { return resolve_scalar_bc(options, batch_id, in_batch_id, is_k, rho_field); };
        const auto bval = [&](int batch_id, size_t in_batch_id) -> double { return bc(batch_id, in_batch_id).value; };
        reconstruct_scalar_gradient(options.turbulence.gradient_scheme, field, bc, bval, grad);
    };
    collective_detail::collective_local_validation(*mesh, "Turbulence scalar gradient reconstruction",
        [&]
        {
            reconstruct(k_field, k_grad, true);
            reconstruct(omega_field, omega_grad, false);
        });
    k_grad.sync_ghosts();
    omega_grad.sync_ghosts();
}

void State::Impl::populate_molecular_and_cp(const Flow::Options& options, const Flow::State& state,
    std::span<const std::vector<double>> volumes, std::span<const double> recovered_molecular_mu)
{
    const size_t nc = mesh->num_owned_cells();
    collective_detail::collective_local_validation(*mesh, "Turbulence molecular viscosity and cp",
        [&]
        {
            auto mu_view = molecular_mu.owned_write_view();
            auto cp_view = cp_mix.owned_write_view();
            for (size_t c = 0; c < nc; ++c)
            {
                const LO cell = static_cast<LO>(c);
                double mass = 0.0;
                for (const auto& phase : state.cells[c].phases)
                    mass += phase_mass(phase);
                const double mol_mu = recovered_molecular_mu.empty()
                                          ? mixture_transport_detail::dynamic_viscosity(state.cells[c].phases,
                                                volumes[c], options.mixture_dynamic_viscosity, {})
                                          : recovered_molecular_mu[c];
                check(std::isfinite(mol_mu) && mol_mu >= 0.0,
                    "Turbulence requires finite non-negative molecular viscosity.");
                mu_view(cell, 0) = mol_mu;
                cp_view(cell, 0) = compute_cell_cp(options, state.cells[c], volumes[c], mass);
            }
        });
    molecular_mu.sync_ghosts();
    cp_mix.sync_ghosts();
}

void State::Impl::evaluate_properties_from_state(const Flow::Options& options, const Flow::State& state,
    const ScalarField& k_field, const ScalarField& omega_field, const ScalarField& rho_field, const VectorField& vel,
    const viscous_momentum_detail::BoundaryVelocity& walls, ScalarField& out_nu_t, ScalarField& out_mu_t,
    ScalarField& out_k_t, ScalarField* out_mu_eff)
{
    reconstruct_velocity_grad(options, vel, walls);
    reconstruct_turbulence_scalar_gradients(options, k_field, omega_field, rho_field);
    const SSTKOmegaEquation closure(options.turbulence.sst_coefficients);
    const double pr_t = options.turbulence.turbulent_prandtl_number;
    const size_t nc = mesh->num_owned_cells();
    collective_detail::collective_local_validation(*mesh, "Turbulence eddy property evaluation",
        [&]
        {
            const auto k_v = k_field.owned_read_view();
            const auto w_v = omega_field.owned_read_view();
            const auto r_v = rho_field.owned_read_view();
            const auto mu_v = molecular_mu.owned_read_view();
            const auto cp_v = cp_mix.owned_read_view();
            const auto d_v = wall_distance.owned_read_view();
            const auto kg_v = k_grad.owned_read_view();
            const auto wg_v = omega_grad.owned_read_view();
            const auto ug_v = velocity_grad.owned_read_view();
            auto nut_v = out_nu_t.owned_write_view();
            auto mut_v = out_mu_t.owned_write_view();
            auto kt_v = out_k_t.owned_write_view();
            std::optional<decltype(out_mu_eff->owned_write_view())> mueff_v;
            if (out_mu_eff)
                mueff_v.emplace(out_mu_eff->owned_write_view());

            for (size_t c = 0; c < nc; ++c)
            {
                const LO cell = static_cast<LO>(c);
                const double rho_c = r_v(cell, 0);
                const double mol_mu_c = mu_v(cell, 0);
                const double cp_c = cp_v(cell, 0);
                const double k_c = k_v(cell, 0);
                const double w_c = w_v(cell, 0);
                const double y_w = d_v(cell, 0);
                double mass = 0.0;
                for (const auto& phase : state.cells[c].phases)
                    mass += phase_mass(phase);
                if (mass <= 0.0 || rho_c <= 0.0)
                {
                    nut_v(cell, 0) = 0.0;
                    mut_v(cell, 0) = 0.0;
                    kt_v(cell, 0) = 0.0;
                    if (mueff_v)
                        (*mueff_v)(cell, 0) = mol_mu_c;
                    continue;
                }
                double rotation_squared = 0.0;
                for (size_t row = 0; row < 3; ++row)
                    for (size_t col = 0; col < 3; ++col)
                    {
                        const double gij = ug_v(cell, row * 3 + col);
                        const double gji = ug_v(cell, col * 3 + row);
                        const double wij = 0.5 * (gij - gji);
                        rotation_squared += wij * wij;
                    }
                const double vorticity = std::sqrt(2.0 * rotation_squared);
                const Vector kg{kg_v(cell, 0), kg_v(cell, 1), kg_v(cell, 2)};
                const Vector wg{wg_v(cell, 0), wg_v(cell, 1), wg_v(cell, 2)};
                const MenterKOmegaInvariants inv{mol_mu_c / rho_c, y_w, kg.dot(wg), vorticity};
                const double nu_t_val = closure.turbulent_kinematic_viscosity({k_c, w_c}, inv);
                const double mu_t_val = rho_c * nu_t_val;
                const double k_t_val = mu_t_val * cp_c / pr_t;
                check(std::isfinite(nu_t_val) && nu_t_val >= 0.0 && std::isfinite(mu_t_val) && std::isfinite(k_t_val),
                    "Turbulence eddy viscosity or conductivity is nonfinite.");
                nut_v(cell, 0) = nu_t_val;
                mut_v(cell, 0) = mu_t_val;
                kt_v(cell, 0) = k_t_val;
                if (mueff_v)
                    (*mueff_v)(cell, 0) = mol_mu_c + mu_t_val;
            }
        });
    out_nu_t.sync_ghosts();
    out_mu_t.sync_ghosts();
    out_k_t.sync_ghosts();
    if (out_mu_eff)
        out_mu_eff->sync_ghosts();
}

PositivityClippingStatistics State::Impl::solve_weighted_scalar(const Flow::Options& options, bool is_k,
    const ScalarField& accepted_phi, const ScalarField& diffusivity, const ScalarField& old_rho,
    const ScalarField& new_rho, const FaceField& mass_flux, const ScalarField& expl_source,
    const ScalarField& impl_sink, double floor_value, double dt, const FVM::ALEControlVolumeState* ale,
    ScalarField& candidate_phi, LinearSolveSummary& summary)
{
    using Factory = FVM::TransportSystemFactory<Pack, Mesh>;
    const auto src_view = expl_source.owned_read_view();
    const auto snk_view = impl_sink.owned_read_view();
    auto& cached_matrix = is_k ? k_matrix : omega_matrix;
    auto& solver = is_k ? k_solver : omega_solver;
    const bool resolved_wall = options.turbulence.wall_treatment == TurbulenceWallTreatmentType::ResolvedLowReSST;
    auto system = [&]
    {
        try
        {
            return Factory::assemble(typename Factory::WeightedScalarTerms{.history = {accepted_phi, dt},
                                         .face_fluxes = mass_flux,
                                         .coefficients = {new_rho, unit, diffusivity, &old_rho},
                                         .sources = {.source = [&](LO cell) { return src_view(cell, 0); },
                                             .implicit_sink = [&](LO cell) { return snk_view(cell, 0); }}},
                typename Factory::WeightedScalarBoundary{
                    .condition = [&](int b, size_t f) { return resolve_scalar_bc(options, b, f, is_k, new_rho); },
                    .value = [&](int b, size_t f) { return resolve_scalar_bc(options, b, f, is_k, new_rho).value; },
                    .coefficients = resolved_wall ? &wall_scalar_diffusivity : nullptr},
                typename Factory::WeightedScalarOptions{.discretization = {.time = FVM::ScalarTimeScheme::BackwardEuler,
                                                            .convection = FVM::ScalarConvectionScheme::Upwind},
                    .correction = {FVM::NonOrthogonalTreatment::Explicit, &accepted_phi},
                    .coefficient_interpolation = options.turbulence.coefficient_interpolation},
                typename Factory::WeightedScalarContext{
                    .cached_matrix = cached_matrix, .geometry_cache = transport_geometry.get(), .ale = ale});
        }
        catch (...)
        {
            cached_matrix = Teuchos::null;
            solver.notify_operator_values_changed();
            throw;
        }
    }();
    cached_matrix = system.matrix;
    candidate_phi.owned_data().update(1.0, accepted_phi.owned_data(), 0.0);
    solver.notify_operator_values_changed();
    Teuchos::RCP<const Pack::matrix_type> matrix = system.matrix;
    const auto stats = solver.solve_with_statistics(matrix, *system.rhs, candidate_phi.owned_data(), options.linear);
    summary.add(stats);

    PositivityClippingStatistics clipping;
    const auto& volumes = transport_geometry->assembly_geometry().volumes;
    collective_detail::collective_local_validation(*mesh, "Weighted turbulence scalar validation and floor",
        [&]
        {
            check(stats.converged, "Weighted turbulence scalar linear solve did not converge.");
            auto view = candidate_phi.owned_write_view();
            for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
            {
                const LO cell = static_cast<LO>(c);
                const double val = view(cell, 0);
                check(std::isfinite(val), "Weighted turbulence scalar solve produced nonfinite value.");
                if (val < floor_value)
                {
                    const double corr = floor_value - val;
                    ++clipping.count;
                    clipping.max_correction = std::max(clipping.max_correction, corr);
                    clipping.volume_integral += corr * volumes[c];
                    view(cell, 0) = floor_value;
                }
            }
        });
    mesh->sync_periodic_boundaries(candidate_phi);
    candidate_phi.sync_ghosts();
    return clipping;
}

void State::update_lagged_properties(const Flow::Options& options, const Flow::State& state,
    std::span<const std::vector<double>> phase_volumes, const ScalarField& rho,
    std::span<const double> recovered_molecular_mu, const VectorField& lagged_u, const FVM::ALEControlVolumeState* ale,
    ScalarField& out_mu_eff)
{
    m->populate_molecular_and_cp(options, state, phase_volumes, recovered_molecular_mu);
    const viscous_momentum_detail::BoundaryVelocity walls(*m->mesh, options.wall_momentum, ale);
    m->evaluate_properties_from_state(
        options, state, m->k, m->omega, rho, lagged_u, walls, m->trial_nu_t, m->trial_mu_t, m->trial_k_t, &out_mu_eff);
    m->update_wall_scalar_diffusivity_cache(options);
}

void State::update_reynolds_stress(const Flow::Options& options, const ScalarField& rho,
    const vented_detail::Boundary* vented, const FVM::ALEControlVolumeState* ale, Vector& out_local_impulse,
    double& out_local_impulse_scale)
{
    out_local_impulse = {};
    out_local_impulse_scale = 0.0;
    if (!options.turbulence.include_isotropic_reynolds_stress)
    {
        m->reynolds_stress_force.put_scalar(Vector{});
        return;
    }
    const auto& mesh = *m->mesh;
    const size_t nc = mesh.num_owned_cells();
    const double dt = ale ? ale->time_step() : 0.0;
    (void) dt;
    collective_detail::collective_local_validation(mesh, "Isotropic Reynolds stress scalar preparation",
        [&]
        {
            const auto r_v = rho.owned_read_view();
            const auto k_v = m->k.owned_read_view();
            auto pk_v = m->two_thirds_rho_k.owned_write_view();
            for (size_t c = 0; c < nc; ++c)
            {
                const LO cell = static_cast<LO>(c);
                const double val = (2.0 / 3.0) * r_v(cell, 0) * k_v(cell, 0);
                check(std::isfinite(val) && val >= 0.0, "Isotropic Reynolds stress energy density overflow.");
                pk_v(cell, 0) = val;
            }
        });
    m->two_thirds_rho_k.sync_ghosts();

    const bool resolved_wall = options.turbulence.wall_treatment == TurbulenceWallTreatmentType::ResolvedLowReSST;
    const auto bc = [&](int batch_id, size_t in_batch_id) -> BoundaryCondition
    {
        const auto& name = mesh.boundary_batch_name(batch_id);
        if (resolved_wall && m->resolved_wall_name_set.contains(name))
            return {BoundaryConditionType::Dirichlet, 0.0};
        const auto it = options.turbulence.k_boundary_conditions.find(name);
        if (it == options.turbulence.k_boundary_conditions.end() || it->second.type != BoundaryConditionType::Dirichlet)
            return {BoundaryConditionType::Neumann, 0.0};
        const LO face = mesh.boundary_face_batch(batch_id).face_lids.at(in_batch_id);
        const LO owner = mesh.owner_cell(face);
        return {BoundaryConditionType::Dirichlet, (2.0 / 3.0) * rho.local_value(owner) * it->second.value};
    };
    const auto bval = [&](int batch_id, size_t in_batch_id) -> double { return bc(batch_id, in_batch_id).value; };
    collective_detail::collective_local_validation(mesh, "Isotropic Reynolds stress gradient",
        [&]
        {
            m->reconstruct_scalar_gradient(
                options.turbulence.gradient_scheme, m->two_thirds_rho_k, bc, bval, m->u_comp_grad);
            const auto g_view = m->u_comp_grad.owned_read_view();
            auto f_view = m->reynolds_stress_force.owned_write_view();
            for (size_t c = 0; c < nc; ++c)
            {
                const LO cell = static_cast<LO>(c);
                for (size_t axis = 0; axis < 3; ++axis)
                {
                    const double fval = -g_view(cell, axis);
                    check(std::isfinite(fval), "Isotropic Reynolds stress gradient force is nonfinite.");
                    f_view(cell, axis) = fval;
                }
            }
        });
    m->reynolds_stress_force.sync_ghosts();
    (void) vented;
}

Vector State::reynolds_stress_force(LO cell) const noexcept
{
    return m->reynolds_stress_force.owned_value(cell);
}

void State::Impl::assemble_weighted_scalar_sources(const Flow::Options& options, const ScalarField& new_rho, double dt,
    std::span<const double> volumes, bool sas_active)
{
    const auto& mesh = *this->mesh;
    const size_t nc = mesh.num_owned_cells();
    const SSTKOmegaEquation closure(options.turbulence.sst_coefficients);
    const std::optional<SSTSASSource> sas_source =
        sas_active ? std::optional<SSTSASSource>(options.turbulence.sas) : std::nullopt;
    SasSourceTotals totals;

    collective_detail::collective_local_validation(mesh, "Low-Mach SST/SST-SAS density-weighted source assembly",
        [&]
        {
            const auto kv = k.owned_read_view();
            const auto wv = omega.owned_read_view();
            const auto rv = new_rho.owned_read_view();
            const auto muv = molecular_mu.owned_read_view();
            const auto dv = wall_distance.owned_read_view();
            const auto kgv = k_grad.owned_read_view();
            const auto wgv = omega_grad.owned_read_view();
            const auto ugv = velocity_grad.owned_read_view();

            auto kdiff = k_diffusivity.owned_write_view();
            auto wdiff = omega_diffusivity.owned_write_view();
            auto ksrc = k_source.owned_write_view();
            auto ksnk = k_sink.owned_write_view();
            auto wsrc = omega_source.owned_write_view();
            auto wsnk = omega_sink.owned_write_view();

            for (size_t c = 0; c < nc; ++c)
            {
                const LO cell = static_cast<LO>(c);
                const double rho_c = rv(cell, 0);
                const double mol_mu_c = muv(cell, 0);
                const double k_c = kv(cell, 0);
                const double w_c = wv(cell, 0);
                const double y_w = dv(cell, 0);
                const double nu_c = rho_c > 0.0 ? mol_mu_c / rho_c : 0.0;

                const auto [strain_squared, rotation_squared] = strain_and_rotation_squares(ugv, cell);
                const double strain_mag = std::sqrt(2.0 * strain_squared);
                const double vorticity_mag = std::sqrt(2.0 * rotation_squared);
                const Vector kg{kgv(cell, 0), kgv(cell, 1), kgv(cell, 2)};
                const Vector wg{wgv(cell, 0), wgv(cell, 1), wgv(cell, 2)};
                const KOmegaState state_kw{k_c, w_c};
                const MenterKOmegaInvariants inv{nu_c, y_w, kg.dot(wg), vorticity_mag};

                const double nu_t = closure.turbulent_kinematic_viscosity(state_kw, inv);
                const double mu_t = rho_c * nu_t;
                const double f1 = closure.blending_function_1(state_kw, inv);
                const auto coeff = closure.blended_coefficients(f1);
                const double cd = closure.cross_diffusion_source(state_kw, inv, f1);
                const double prod_kin = nu_t * strain_mag * strain_mag;

                kdiff(cell, 0) = mol_mu_c + coeff.sigma_k * mu_t;
                wdiff(cell, 0) = mol_mu_c + coeff.sigma_omega * mu_t;
                ksrc(cell, 0) = rho_c * closure.limited_production(state_kw, prod_kin);
                ksnk(cell, 0) = rho_c * closure.coefficients().beta_star * w_c;

                double q_sas = 0.0;
                if (sas_active)
                {
                    const auto lap = sas_laplacian->value(cell);
                    const auto res = sas_source->evaluate({.state = state_kw,
                        .strain_squared = 2.0 * strain_squared,
                        .velocity_laplacian_magnitude = std::hypot(lap.x, lap.y, lap.z),
                        .grad_k_magnitude = std::hypot(kg.x, kg.y, kg.z),
                        .grad_omega_magnitude = std::hypot(wg.x, wg.y, wg.z),
                        .delta = sas_delta[c],
                        .time_step = dt,
                        .beta_star = closure.coefficients().beta_star,
                        .beta = coeff.beta,
                        .gamma = coeff.gamma,
                        .kappa = closure.coefficients().kappa});
                    q_sas = res.Q_applied;
                    sas_q_applied[c] = q_sas;
                    totals.record(volumes[c], q_sas, res.time_limiter_active);
                }
                const double omega_prod_kin = coeff.gamma * strain_mag * strain_mag;
                wsrc(cell, 0) = rho_c * (omega_prod_kin + std::max(cd, 0.0) + q_sas);
                wsnk(cell, 0) = rho_c * (coeff.beta * w_c + std::max(-cd / w_c, 0.0));
            }
        });
    k_diffusivity.sync_ghosts();
    omega_diffusivity.sync_ghosts();

    sas_trial_stats = {};
    if (sas_active)
        totals.reduce(mesh, sas_trial_stats);
}

void State::advance_post_convergence(const Flow::Options& options, const Flow::State& accepted, Flow::State& trial,
    const ScalarField& old_rho, const ScalarField& new_rho, const FaceField& mass_flux, const VectorField& trial_u,
    std::span<const std::vector<double>> trial_volumes, std::span<const double> trial_molecular_mu, double dt,
    const FVM::ALEControlVolumeState* ale, const vented_detail::Boundary* vented, Vector local_reynolds_impulse,
    double local_reynolds_scale, double total_abs_fourier_exchange_j)
{
    const auto& mesh = *m->mesh;
    const size_t nc = mesh.num_owned_cells();
    m->ensure_wall_distance(options, vented, d_accepted_snapshot.get());
    m->populate_molecular_and_cp(options, trial, trial_volumes, trial_molecular_mu);
    m->update_wall_scalar_diffusivity_cache(options);

    const viscous_momentum_detail::BoundaryVelocity walls(mesh, options.wall_momentum, ale);
    m->reconstruct_velocity_grad(options, trial_u, walls);
    m->reconstruct_turbulence_scalar_gradients(options, m->k, m->omega, new_rho);

    const bool sas_active =
        options.turbulence.model == TurbulenceModelType::SSTKOmegaSAS && options.turbulence.sas.enabled;
    const auto& volumes = ale ? std::span<const double>(ale->new_cell_volumes())
                              : std::span<const double>(m->transport_geometry->assembly_geometry().volumes);
    if (sas_active)
    {
        const SSTSASSource sas_source(options.turbulence.sas);
        collective_detail::collective_local_validation(mesh, "Low-Mach SST-SAS filter and Laplacian",
            [&]
            {
                for (size_t c = 0; c < nc; ++c)
                    m->sas_delta[c] = sas_source.filter_width(volumes[c]);
                FVM::unit_vector_laplacian(
                    trial_u, m->velocity_grad, *m->sas_laplacian, *m->transport_geometry,
                    [&](int batch, size_t index) { return walls.value(batch, index); },
                    [&](int batch, size_t index) { return walls.type(batch, index); }, true);
            });
    }
    else if (!m->sas_q_applied.empty())
    {
        std::ranges::fill(m->sas_q_applied, 0.0);
    }

    m->assemble_weighted_scalar_sources(options, new_rho, dt, volumes, sas_active);

    LinearSolveSummary k_lin, w_lin;
    const auto clip_k = m->solve_weighted_scalar(options, true, m->k, m->k_diffusivity, old_rho, new_rho, mass_flux,
        m->k_source, m->k_sink, options.turbulence.min_turbulent_kinetic_energy, dt, ale, m->trial_k, k_lin);
    const auto clip_w = m->solve_weighted_scalar(options, false, m->omega, m->omega_diffusivity, old_rho, new_rho,
        mass_flux, m->omega_source, m->omega_sink, options.turbulence.min_specific_dissipation_rate, dt, ale,
        m->trial_omega, w_lin);
    PositivityClippingStatistics combined_clip{clip_k.count + clip_w.count,
        std::max(clip_k.max_correction, clip_w.max_correction), clip_k.volume_integral + clip_w.volume_integral};

    m->evaluate_properties_from_state(options, trial, m->trial_k, m->trial_omega, new_rho, trial_u, walls,
        m->trial_nu_t, m->trial_mu_t, m->trial_k_t, nullptr);

    {
        const auto kv = m->trial_k.owned_read_view();
        const auto wv = m->trial_omega.owned_read_view();
        for (size_t c = 0; c < nc; ++c)
        {
            const LO cell = static_cast<LO>(c);
            trial.cells[c].turbulent_kinetic_energy = kv(cell, 0);
            trial.cells[c].specific_dissipation_rate = wv(cell, 0);
        }
    }
    m->build_diagnostics(options, sas_active, m->sas_trial_stats, m->trial_k, m->trial_omega, m->trial_nu_t,
        m->trial_mu_t, m->trial_k_t, m->wall_distance, m->sas_q_applied, k_lin, w_lin, combined_clip,
        local_reynolds_impulse, local_reynolds_scale, total_abs_fourier_exchange_j, m->trial_diagnostics);
    (void) accepted;
}
} // namespace SimpleFluid::Reacting::turbulence_detail
