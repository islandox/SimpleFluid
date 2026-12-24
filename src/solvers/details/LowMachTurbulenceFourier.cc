/** @file LowMachTurbulenceFourier.cc
 * @brief Turbulent heat capacity, owner-face exchange, and Fourier convergence.
 */
#include "solvers/details/LowMachTurbulenceImpl.hh"

#include "FVM/details/OperatorDetails.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/details/LowMachEqmomNativeThermal.hh"
#include "solvers/details/LowMachFourierScale.hh"
#include "solvers/details/LowMachMixtureSolverInternal.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace SimpleFluid::Reacting::turbulence_detail
{
namespace
{
using low_mach_detail::check;
using low_mach_detail::NativeSum;
using low_mach_detail::phase_mass;

double compute_cell_caloric_capacity_and_bounds(const Flow::Options& options, const Flow::CellState& cell,
    double guess_temp, double guess_pressure, double& out_tmin, double& out_tmax)
{
    out_tmin = 0.0;
    out_tmax = std::numeric_limits<double>::infinity();
    NativeSum capacity;
    for (size_t a = 0; a < cell.phases.size(); ++a)
    {
        const auto& phase = cell.phases[a];
        const double mass = phase_mass(phase);
        if (mass <= 0.0)
            continue;
        const auto bounds = eqmom_native_detail::pressure_temperature_bounds(options, phase, a);
        out_tmin = std::max(out_tmin, bounds.minimum_temperature);
        out_tmax = std::min(out_tmax, bounds.maximum_temperature);
        const double t_eval = phase.temperature > 0.0 ? phase.temperature : guess_temp;
        const double p_eval = phase.absolute_pressure > 0.0 ? phase.absolute_pressure : guess_pressure;
        if (!(std::isfinite(t_eval) && std::isfinite(p_eval) && t_eval >= bounds.minimum_temperature &&
                t_eval <= bounds.maximum_temperature && p_eval >= bounds.minimum_pressure &&
                p_eval <= bounds.maximum_pressure))
            continue;
        const auto caloric = eqmom_native_detail::sample_phase_caloric(cell, options, a, t_eval, p_eval);
        if (!(caloric.enthalpy_temperature > 0.0 && std::isfinite(caloric.enthalpy_temperature)))
            return 0.0;
        capacity += caloric.enthalpy_temperature;
    }
    return capacity.value();
}
} // namespace

double State::Impl::compute_cell_cp(
    const Flow::Options& options, const Flow::CellState& cell, std::span<const double> volumes, double cell_mass)
{
    if (cell_mass <= 0.0)
        return 0.0;
    if (options.turbulence.mixture_specific_heat_capacity)
    {
        const double cp = options.turbulence.mixture_specific_heat_capacity(cell.phases, volumes);
        check(std::isfinite(cp) && cp > 0.0, "Declared mixture_specific_heat_capacity must be finite and positive.");
        return cp;
    }
    if (options.turbulence.declared_specific_heat_capacity)
        return *options.turbulence.declared_specific_heat_capacity;

    NativeSum heat_capacity;
    for (size_t a = 0; a < cell.phases.size(); ++a)
    {
        const auto& phase = cell.phases[a];
        const double mass = phase_mass(phase);
        if (mass <= 0.0)
            continue;
        const auto caloric = eqmom_native_detail::sample_accepted_phase(cell, options, a);
        check(std::isfinite(caloric.enthalpy_temperature) && caloric.enthalpy_temperature > 0.0,
            "Derived phase isobaric heat capacity must be finite and positive.");
        heat_capacity += caloric.enthalpy_temperature;
    }
    const double cp_mix = heat_capacity.value() / cell_mass;
    check(std::isfinite(cp_mix) && cp_mix > 0.0, "Mixture specific heat capacity must be finite and positive.");
    return cp_mix;
}

void State::Impl::prepare_fourier_temperatures(const Flow::State& thermodynamic_guess,
    const Flow::State& trial_post_source, std::span<double> t_guess, std::span<std::size_t> out_recipient_phase)
{
    const auto& mesh = *this->mesh;
    const size_t nc = t_guess.size();
    collective_detail::collective_local_validation(mesh, "Turbulent Fourier guess temperature sync",
        [&]
        {
            auto tg_view = t_guess_field.owned_write_view();
            for (size_t c = 0; c < nc; ++c)
            {
                double t = 0.0;
                double max_mass = 0.0;
                size_t best_phase = 0;
                for (size_t a = 0; a < trial_post_source.cells[c].phases.size(); ++a)
                {
                    const double mass = phase_mass(trial_post_source.cells[c].phases[a]);
                    if (mass > max_mass)
                    {
                        max_mass = mass;
                        best_phase = a;
                    }
                    if (t == 0.0 && mass > 0.0)
                        t = thermodynamic_guess.cells[c].phases[a].temperature;
                }
                t_guess[c] = t;
                out_recipient_phase[c] = best_phase;
                tg_view(static_cast<LO>(c), 0) = t;
            }
        });
    t_guess_field.sync_ghosts();
}

void State::Impl::evaluate_fourier_faces(const Flow::Options& options, double dt)
{
    const auto& mesh = *this->mesh;
    const auto coeff_interp = options.turbulence.coefficient_interpolation;
    collective_detail::collective_local_validation(mesh, "Turbulent Fourier owner face evaluation",
        [&]
        {
            auto fg_view = face_fourier_g.owned_write_view();
            auto fq_view = face_fourier_q.owned_write_view();
            const size_t nf = mesh.num_owned_faces();
            for (size_t f = 0; f < nf; ++f)
            {
                const LO face = static_cast<LO>(f);
                fg_view(face, 0) = 0.0;
                fq_view(face, 0) = 0.0;
                if (mesh.is_geometry_exterior_face(face))
                    continue;
                const LO owner = mesh.owner_cell(face);
                const LO neighbor = mesh.opposite_or_periodic_neighbor_cell(face, owner);
                check(owner != Mesh::invalid_local_id() && neighbor != Mesh::invalid_local_id(),
                    "Interior face lacks neighbor cell for turbulent thermal conduction.");
                const double kt_l = trial_k_t.local_value(owner);
                const double kt_r = trial_k_t.local_value(neighbor);
                const double kf =
                    FVM::detail::face_coefficient_value(mesh, face, owner, neighbor, kt_l, kt_r, coeff_interp);
                if (kf <= 0.0)
                    continue;
                const double g = FVM::detail::interior_diffusion_coefficient(mesh, face, owner, neighbor, kf);
                const double t_l = t_guess_field.local_value(owner);
                const double t_r = t_guess_field.local_value(neighbor);
                check(
                    g >= 0.0 && std::isfinite(g) && t_l > 0.0 && t_r > 0.0 && std::isfinite(t_l) && std::isfinite(t_r),
                    "Turbulent Fourier face conductance or temperature guess is invalid.");
                const double q = dt * g * (t_l - t_r);
                check(std::isfinite(q), "Turbulent Fourier heat flux overflow.");
                fg_view(face, 0) = g;
                fq_view(face, 0) = q;
            }
        });
    face_fourier_g.sync_ghosts();
    face_fourier_q.sync_ghosts();
}

void State::Impl::accumulate_fourier_heat(const Flow::Options& options, const Flow::State& thermodynamic_guess,
    const Flow::State& trial_post_source, std::span<const double> t_guess, std::span<double> out_cell_heat_j,
    fourier_thermal_detail::TurbulentStage& out_stage, double& out_total_abs_exchange_j)
{
    const auto& mesh = *this->mesh;
    const size_t nc = t_guess.size();
    std::vector<NativeSum> cell_heat(nc);
    NativeSum local_abs_exchange;
    std::vector<unsigned char> active_cell(nc, 0);
    std::vector<unsigned char> visited_face(mesh.num_faces(), 0);
    collective_detail::collective_local_validation(mesh, "Turbulent Fourier cell accumulation",
        [&]
        {
            for (size_t c = 0; c < nc; ++c)
                for (const LO face : mesh.faces(static_cast<LO>(c)))
                {
                    if (visited_face[face])
                        continue;
                    visited_face[face] = 1;
                    if (mesh.is_geometry_exterior_face(face))
                        continue;
                    const double g = face_fourier_g.local_value(face);
                    if (g == 0.0)
                        continue;
                    const LO owner = mesh.owner_cell(face);
                    const LO neighbor = mesh.opposite_or_periodic_neighbor_cell(face, owner);
                    const bool own_l = mesh.is_owned_cell(owner);
                    const bool own_r = mesh.is_owned_cell(neighbor);
                    if (!own_l && !own_r)
                        continue;
                    const double q = face_fourier_q.local_value(face);
                    if (own_l)
                    {
                        cell_heat[owner] += -q;
                        active_cell[owner] = 1;
                    }
                    if (own_r)
                    {
                        cell_heat[neighbor] += q;
                        active_cell[neighbor] = 1;
                    }
                    if (mesh.is_owned_face(face))
                        local_abs_exchange += std::abs(q);
                    const auto opt_l = own_l ? std::optional<std::size_t>(owner) : std::nullopt;
                    const auto opt_r = own_r ? std::optional<std::size_t>(neighbor) : std::nullopt;
                    const GO gid_l = mesh.cell_global_id(owner);
                    const GO gid_r = mesh.cell_global_id(neighbor);
                    last_fourier_faces.push_back({face, owner, neighbor, opt_l, opt_r, gid_l, gid_r,
                        mesh.face_area(face), mesh.face_cell_center_distance(face), g, t_guess_field.local_value(owner),
                        t_guess_field.local_value(neighbor), q});
                    out_stage.faces.push_back({opt_l, opt_r, g, gid_l, gid_r});
                }
            for (size_t c = 0; c < nc; ++c)
            {
                out_cell_heat_j[c] = cell_heat[c].value();
                if (active_cell[c])
                {
                    double tmin = 0.0, tmax = 0.0;
                    const double cap = compute_cell_caloric_capacity_and_bounds(options, trial_post_source.cells[c],
                        t_guess[c], thermodynamic_guess.thermodynamic_pressure, tmin, tmax);
                    out_stage.cells[c] = {cap, t_guess[c], tmin, tmax};
                }
            }
        });
    const double local_abs = local_abs_exchange.value();
    Teuchos::reduceAll(
        *mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_abs, &out_total_abs_exchange_j);
}

void State::prepare_turbulent_fourier(const Flow::Options& options, const Flow::State& thermodynamic_guess,
    const Flow::State& trial_post_source, double dt, std::vector<double>& out_cell_heat_j,
    std::vector<std::size_t>& out_recipient_phase, fourier_thermal_detail::TurbulentStage& out_stage,
    double& out_total_abs_exchange_j)
{
    const auto& mesh = *m->mesh;
    const size_t nc = mesh.num_owned_cells();
    out_cell_heat_j.assign(nc, 0.0);
    out_recipient_phase.assign(nc, 0);
    out_stage.active = false;
    out_stage.faces.clear();
    out_stage.cells.assign(nc, fourier_thermal_detail::TurbulentCellCaloric{});
    m->last_fourier_faces.clear();
    m->last_fourier_active = false;
    out_total_abs_exchange_j = 0.0;

    int local_positive_kt = 0, global_positive_kt = 0;
    const auto kt_view = m->trial_k_t.owned_read_view();
    for (size_t c = 0; c < nc; ++c)
        if (kt_view(static_cast<LO>(c), 0) > 0.0)
        {
            local_positive_kt = 1;
            break;
        }
    Teuchos::reduceAll(
        *mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_positive_kt, &global_positive_kt);
    if (global_positive_kt == 0)
        return;
    out_stage.active = true;
    m->last_fourier_active = true;

    // Synchronize trial equilibrium temperature guess so face owners evaluate canonical symmetric Q_f.
    std::vector<double> t_guess(nc, 0.0);
    m->prepare_fourier_temperatures(thermodynamic_guess, trial_post_source, t_guess, out_recipient_phase);
    m->evaluate_fourier_faces(options, dt);
    m->accumulate_fourier_heat(
        options, thermodynamic_guess, trial_post_source, t_guess, out_cell_heat_j, out_stage, out_total_abs_exchange_j);
}

double State::evaluate_turbulent_fourier_residual(const Flow::Options& options, const Flow::State& thermodynamic_guess,
    const Flow::State& recovered_trial, double dt) const
{
    if (!m->last_fourier_active)
        return 0.0;
    const auto& mesh = *m->mesh;
    const size_t nc = mesh.num_owned_cells();
    {
        auto rec_view = m->t_guess_field.owned_write_view();
        for (size_t c = 0; c < nc; ++c)
        {
            double t = 0.0;
            for (const auto& phase : recovered_trial.cells[c].phases)
                if (phase_mass(phase) > 0.0)
                {
                    t = phase.temperature;
                    break;
                }
            rec_view(static_cast<LO>(c), 0) = t;
        }
    }
    m->t_guess_field.sync_ghosts();

    double local_max = 0.0;
    const double tol = options.thermal_relative_tolerance;
    const auto coeff_interp = options.turbulence.coefficient_interpolation;
    collective_detail::collective_local_validation(mesh, "Turbulent Fourier convergence check",
        [&]
        {
            for (const auto& f : m->last_fourier_faces)
            {
                const double t_rec_l = m->t_guess_field.local_value(f.owner);
                const double t_rec_r = m->t_guess_field.local_value(f.neighbor);
                const double kf_new = FVM::detail::face_coefficient_value(mesh, f.face, f.owner, f.neighbor,
                    m->trial_k_t.local_value(f.owner), m->trial_k_t.local_value(f.neighbor), coeff_interp);
                const double g_new = kf_new > 0.0 ? FVM::detail::interior_diffusion_coefficient(
                                                        mesh, f.face, f.owner, f.neighbor, kf_new)
                                                  : 0.0;
                const double q_rec = dt * g_new * (t_rec_l - t_rec_r);
                check(std::isfinite(q_rec), "Recovered turbulent Fourier heat is nonfinite.");
                if (q_rec != f.heat_owner_to_neighbor)
                {
                    using fourier_thermal_detail::HeatScale;
                    const auto scale = std::max(HeatScale::contact(g_new, dt, t_rec_l, t_rec_r),
                        HeatScale::contact(f.conductance, dt, f.t_guess_owner, f.t_guess_neighbor));
                    // Only rescale the subtraction when opposing packets could overflow.
                    const double factor = std::max(std::abs(q_rec), std::abs(f.heat_owner_to_neighbor)) >
                                                  std::numeric_limits<double>::max() / 2.
                                              ? .5
                                              : 1.;
                    const double gap = std::abs(factor * q_rec - factor * f.heat_owner_to_neighbor);
                    local_max = std::max(local_max, scale.normalized_gap(gap, tol, factor));
                }
                if (f.owned_owner)
                {
                    const double temp = [&]
                    {
                        for (const auto& p : thermodynamic_guess.cells[*f.owned_owner].phases)
                            if (phase_mass(p) > 0.0)
                                return p.temperature;
                        return t_rec_l;
                    }();
                    local_max = std::max(local_max, std::abs(t_rec_l - temp) / (tol * std::max(t_rec_l, 1.0)));
                }
                if (f.owned_neighbor)
                {
                    const double temp = [&]
                    {
                        for (const auto& p : thermodynamic_guess.cells[*f.owned_neighbor].phases)
                            if (phase_mass(p) > 0.0)
                                return p.temperature;
                        return t_rec_r;
                    }();
                    local_max = std::max(local_max, std::abs(t_rec_r - temp) / (tol * std::max(t_rec_r, 1.0)));
                }
            }
        });
    double global_max = 0.0;
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_max, &global_max);
    return global_max;
}
} // namespace SimpleFluid::Reacting::turbulence_detail
