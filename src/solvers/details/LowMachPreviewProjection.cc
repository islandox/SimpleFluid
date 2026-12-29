/** @file LowMachPreviewProjection.cc
 * @brief Project the carrier flux and enforce convergence, exhaustion and Fourier relaxation.
 */
#include "FVM/ALEControlVolumeState.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/details/LowMachPressureFace.hh"
#include "solvers/details/LinearSolveTiming.hh"
#include "solvers/details/LowMachEqmomNativeThermal.hh"
#include "solvers/details/LowMachHeightTiming.hh"
#include "solvers/details/LowMachHydrostatic.hh"
#include "solvers/details/LowMachPreview.hh"
#include "solvers/details/LowMachSourceStage.hh"
#include "solvers/details/LowMachTurbulence.hh"
#include "solvers/details/LowMachVentedSurface.hh"
#include "solvers/details/LowMachVesselThermal.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace SimpleFluid::Reacting
{
using low_mach_detail::add_product;
using low_mach_detail::balanced_pressure_residual;
using low_mach_detail::check;

void LowMachMixtureSolver::Implementation::LowMachPreview::prepare_predictor(
    FaceField& predictor, std::vector<double>& previous_flux)
{
    collective_detail::collective_local_validation(mesh, "Low-Mach Rhie-Chow face predictor",
        [&]
        {
            const auto rates = d->trial_flux.local_read_view();
            const auto densities = d->rho.local_read_view();
            const auto velocities = d->u.local_read_view();
            const auto gradients = d->pressure_gradient.local_read_view();
            const auto pressures = d->mechanical_pressure.local_read_view();
            auto predicted = predictor.owned_write_view();
            const auto read_vector = [](const auto& values, LO cell)
            { return Vector{values(cell, 0), values(cell, 1), values(cell, 2)}; };
            previous_flux.resize(mesh.num_owned_faces());
            for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
            {
                const LO face = static_cast<LO>(f);
                previous_flux[f] = rates(f, 0);
                if (mesh.is_geometry_exterior_face(face))
                {
                    predicted(predictor.owned_row(face), 0) = ale ? ale->face_mesh_fluxes()[f] : 0.;
                    continue;
                }
                const LO owner = mesh.owner_cell(face), neighbor = mesh.neighbor_cell(face);
                const double owner_density = densities(owner, 0);
                const double neighbor_density = densities(neighbor, 0);
                const auto owner_gradient = read_vector(gradients, owner);
                const auto neighbor_gradient = read_vector(gradients, neighbor);
                auto velocity = (read_vector(velocities, owner) + read_vector(velocities, neighbor)) * 0.5;
                velocity =
                    velocity + (owner_gradient / owner_density + neighbor_gradient / neighbor_density) * (0.5 * dt);
                const double mean_density = .5 * owner_density + .5 * neighbor_density;
                double pressure_difference = pressures(neighbor, 0) - pressures(owner, 0);
                if (history.rounded_hydrostatic_rest)
                    pressure_difference = 0.;
                else if (balanced_forcing)
                    pressure_difference = balanced_pressure_residual(
                        pressure_difference, mean_density, *force, mesh.cell_center_vector(face, owner));
                const auto response = low_mach_pressure_detail::pressure_response(mesh, face, owner, dt / mean_density);
                double flux = velocity.dot(mesh.face_area_vector(face)) - response.normal * pressure_difference;
                if (d->composite_skew)
                {
                    // In the balanced form both cell gradients already have rho*g removed.
                    const auto gradient = (owner_gradient + neighbor_gradient) * .5;
                    flux -= response.tangent.dot(gradient);
                }
                check(std::isfinite(flux), "Low-Mach Rhie-Chow predictor flux is nonfinite.");
                predicted(predictor.owned_row(face), 0) = flux;
            }
        });
    predictor.sync_ghosts();
}

void LowMachMixtureSolver::Implementation::LowMachPreview::capture_predictor(std::vector<Vector>& predicted_velocity)
{
    collective_detail::collective_local_validation(mesh, "Carrier predictor pressure impulse",
        [&]
        {
            const auto velocities = d->u.local_read_view();
            const auto gradients = d->pressure_gradient.local_read_view();
            predicted_velocity.resize(nc);
            for (size_t c = 0; c < nc; ++c)
            {
                const LO cell = static_cast<LO>(c);
                predicted_velocity[c] = {velocities(c, 0), velocities(c, 1), velocities(c, 2)};
                const double volume = trial_volume(cell);
                for (size_t axis = 0; axis < pressure_debit.size(); ++axis)
                {
                    add_product(pressure_debit[axis], gradients(c, axis), dt * volume);
                    if (balanced_forcing)
                        pressure_debit[axis] += sources[c].impulse_parts.value().body.component(axis);
                }
            }
        });
}

auto LowMachMixtureSolver::Implementation::LowMachPreview::projection_mode(const MomentumState& momentum) const
    -> Pressure::Mode
{
    if (anchored_transport)
    {
        const Pressure::KineticMaterial anchored{
            momentum.volume_susceptibility, momentum.carrier_fraction, momentum.material_pressure_rate, d->trial_flux};
        if (ale)
            return Pressure::AnchoredMaterialALE{anchored, *ale};
        return anchored;
    }
    const Pressure::Material material{
        momentum.volume_susceptibility, momentum.carrier_fraction, momentum.material_pressure_rate};
    if (ale)
        return Pressure::MaterialALE{material, *ale};
    return material;
}

LowMachPressureDriver::Result LowMachMixtureSolver::Implementation::LowMachPreview::project_pressure(
    const MomentumState& momentum, CellPressureGradient cell_gradient, const FaceField& predictor)
{
    const auto pressure_mode = projection_mode(momentum);
    Pressure::Input pressure_input{d->rho, dt, momentum.target, predictor, cell_gradient};
    if (vented)
        pressure_input.vented_cap = Pressure::VentedCap{vented->cap_faces.first(mesh.num_owned_faces())};
    auto* timing = height_timing_detail::current;
    linear_timing_detail::Scope linear_work(timing ? &timing->pressure : nullptr);
    auto projected = d->project_pressure(pressure_input, pressure_mode, vented);
    trial.thermodynamic_pressure += projected.thermodynamic_pressure_increment;
    check(std::isfinite(trial.thermodynamic_pressure), "Uniform pressure gauge increment overflow.");
    result.pressure_linear = projected.linear;
    result.pressure_linear_rhs_norm_floor = projected.linear_rhs_norm_floor;
    result.maximum_continuity_residual = projected.maximum_continuity_residual;
    if (vented)
    {
        result.vented_surface->compatible_continuity_residual = projected.maximum_compatible_continuity_residual;
        result.vented_surface->physical_continuity_scale = projected.continuity_scale;
    }

    return projected;
}

double LowMachMixtureSolver::Implementation::LowMachPreview::update_projected_state(
    MomentumState& momentum, const std::vector<Vector>& predicted_velocity, const std::vector<double>& previous_flux)
{
    bool outside = false;
    const bool screened = vented && vented->coupled && vented->coupled->screening && eqmom_sources;
    double carrier_change = 0.;
    double flux_change = 0, smallest_volume = std::numeric_limits<double>::infinity();
    collective_detail::collective_local_validation(mesh, "Projected carrier velocity and pressure impulse",
        [&]
        {
            const auto velocities = d->u.local_read_view();
            const auto pressures = d->mechanical_pressure.local_read_view();
            const auto densities = d->rho.local_read_view();
            const auto rates = d->trial_flux.local_read_view();
            for (size_t c = 0; c < nc; ++c)
            {
                const LO cell = static_cast<LO>(c);
                trial.cells[c].velocity = {velocities(c, 0), velocities(c, 1), velocities(c, 2)};
                trial.cells[c].mechanical_pressure = pressures(c, 0);
                if (vented)
                {
                    // This is the pressure the next transport pass would use.
                    // A capillary phase has separate carrier and bubble domains.
                    const double p = trial.thermodynamic_pressure + trial.cells[c].mechanical_pressure;
                    check(std::isfinite(p), "Vented projected absolute pressure is nonfinite.");
                    if (screened)
                    {
                        const double dp = trial.cells[c].mechanical_pressure -
                                          history.thermodynamic_guess.cells[c].mechanical_pressure;
                        double compression = std::abs(dp) * momentum.volume_susceptibility[c];
                        const auto& step = *vented->coupled;
                        if (!step.active_compliance.empty())
                        {
                            // Keep the original roundoff check and account for
                            // any steeper branch traversed by this correction.
                            const auto phases = std::span(step.response).subspan(c * np, np);
                            compression = std::max(
                                compression, std::abs(vented_detail::gas_change(phases, step.fixed_compliance[c], dp)));
                        }
                        carrier_change = std::max(carrier_change, compression / trial_volume(cell));
                    }
                    for (size_t a = 0; a < np; ++a)
                    {
                        const auto& phase = trial.cells[c].phases[a];
                        if (phase.temperature == 0.)
                            continue;
                        const auto bounds = eqmom_native_detail::pressure_temperature_bounds(d->options, phase, a);
                        outside |= p < bounds.minimum_pressure || p > bounds.maximum_pressure;
                    }
                }
                const auto change = predicted_velocity[c] - trial.cells[c].velocity;
                const double mass = densities(c, 0) * trial_volume(cell);
                for (size_t axis = 0; axis < pressure_debit.size(); ++axis)
                    add_product(pressure_debit[axis], change.component(axis), mass);
                smallest_volume = std::min(smallest_volume, mesh.cell_volume(cell));
            }
            for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
            {
                const double change = std::abs(rates(f, 0) - previous_flux[f]);
                flux_change = std::max(flux_change, change);
                if (screened && change != 0.)
                {
                    const LO face = static_cast<LO>(f);
                    double volume = mesh.cell_volume(mesh.owner_cell(face));
                    if (!mesh.is_geometry_exterior_face(face))
                        volume = std::min(volume, mesh.cell_volume(mesh.neighbor_cell(face)));
                    carrier_change = std::max(carrier_change, change * dt / volume);
                }
            }
        });
    // Reduce the two occupancy errors independently. Negating the local
    // minimum lets empty ranks contribute minus infinity to that slot.
    const std::array local{flux_change, double(outside), -smallest_volume, momentum.occupancy,
        momentum.compatible_occupancy, carrier_change};
    std::array<double, local.size()> global{};
    Teuchos::reduceAll(
        *mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, int(local.size()), local.data(), global.data());
    const auto [change, pressure_rejected, negative_volume, occupancy, compatible, volume_change] = global;
    result.maximum_occupancy_error = occupancy;
    momentum.compatible_occupancy = compatible;
    momentum.carrier_volume_change = volume_change;
    if (pressure_rejected != 0.)
        throw vented_detail::ProjectedPressureOutsideDomain(result);
    flux_change = change * dt / -negative_volume;
    if (provider)
        gross_residual_evaluations.back().normalized_flux_change = flux_change / d->options.volume_relative_tolerance;
    if (!fourier_residual_evaluations.empty())
        fourier_residual_evaluations.back().normalized_flux_change = flux_change / d->options.volume_relative_tolerance;
    return flux_change;
}

auto LowMachMixtureSolver::Implementation::LowMachPreview::finish_corrector(const CorrectorState& current,
    const MomentumState& momentum, const LowMachPressureDriver::Result& projected,
    const std::vector<double>& previous_flux, double flux_change) -> Outcome
{
    double thermal_residual = 0;
    collective_detail::collective_local_validation(mesh, "Pressure/thermal corrector convergence",
        [&] { thermal_residual = source_stage_detail::thermal_error(trial, history.thermodynamic_guess, d->options); });
    result.maximum_thermal_residual = d->maximum(thermal_residual);
    double vessel_thermal_residual = 0.0;
    if (vessel_thermal)
        vessel_thermal_residual = vessel_thermal->evaluate_residual(d->mesh, d->options, trial);
    double turbulent_thermal_residual = 0.0;
    if (d->turbulence)
        turbulent_thermal_residual =
            d->turbulence->evaluate_turbulent_fourier_residual(d->options, history.thermodynamic_guess, trial, dt);

    compare_conditioned_receipts();
    compare_pool_events(current.iteration);
    // A repeated material input may reproduce an identical packet. Retain
    // the independently measured changes as well as the new comparisons.
    // Both per-evaluation traces continue to record each actual pair.
    if (const auto& prior = history.held_material_guess)
    {
        result.maximum_source_residual = std::max(result.maximum_source_residual, prior->source);
        result.maximum_transport_residual = std::max(result.maximum_transport_residual, prior->transport);
        result.maximum_shape_source_residual = std::max(result.maximum_shape_source_residual, prior->shape);
        result.maximum_event_residual = std::max(result.maximum_event_residual, prior->events);
        result.maximum_fourier_residual = std::max(result.maximum_fourier_residual, prior->fourier);
        result.maximum_conditioned_thermal_residual =
            std::max(result.maximum_conditioned_thermal_residual, prior->conditioned_thermal);
        result.maximum_fourier_gross_comparison_uncertainty_j =
            std::max(result.maximum_fourier_gross_comparison_uncertainty_j, prior->fourier_uncertainty);
    }
    const double continuity_limit = d->options.continuity_tolerance * std::max(1.0, projected.continuity_scale);
    const bool carrier_convergence =
        (vented ? momentum.compatible_occupancy : result.maximum_occupancy_error) <=
            d->options.volume_relative_tolerance &&
        flux_change <= d->options.volume_relative_tolerance &&
        (vented ? projected.maximum_compatible_continuity_residual : result.maximum_continuity_residual) <=
            continuity_limit &&
        (!vented || result.vented_surface->top_pressure_residual_pa <=
                        d->options.volume_relative_tolerance * vented->ambient_pressure) &&
        result.maximum_thermal_residual <= 1 && result.maximum_conditioned_thermal_residual <= 1 &&
        (!vessel_thermal || vessel_thermal_residual <= 1.0) && (!d->turbulence || turbulent_thermal_residual <= 1.0) &&
        (!provider || (current.iteration >= 1 && result.maximum_transport_residual <= 1 &&
                          result.maximum_shape_source_residual <= 1));
    const bool physical_convergence = carrier_convergence && (!provider || result.maximum_source_residual <= 1.);
    const double viscous_tolerance =
        std::min(d->options.volume_relative_tolerance, d->options.conservation_relative_tolerance);
    const auto* wall_molecular_mu =
        wall_momentum && d->turbulence ? d->turbulence->resolved_wall_molecular_viscosity() : nullptr;
    const double viscous_error =
        wall_momentum ? wall_momentum->convergence_error(d->u, d->mu, d->rho, d->frame_pressure().gradient_cache(), dt,
                            viscous_tolerance, wall_molecular_mu)
                      : 0.;
    const bool viscous_convergence = viscous_error <= viscous_tolerance;
    const bool material_convergence =
        physical_convergence && result.maximum_event_residual <= 1 && result.maximum_fourier_residual.value_or(0.) <= 1;
    const bool passed_flow_gates = vented && vented_detail::satisfies_flow_gates(d->options, result);
    // A previously incompatible elevation cannot become eligible on a held input alone.
    bool needs_full_update =
        history.held_material_guess && !history.held_material_guess->passed_flow_gates && passed_flow_gates;
    history.held_material_guess.reset();
    bool converged = material_convergence && viscous_convergence && !needs_full_update;
    if (vented && vented->coupled)
    {
        auto& step = *vented->coupled;
        const auto& volume = *result.vented_surface;
        // On a constant-area vessel, scale the level test by the larger of
        // the mesh and EOS depths, just as in the final surface model.
        const double level_scale = std::max(volume.mesh_volume_m3, volume.liquid_volume_m3 + volume.gas_volume_m3);
        const double threshold = std::min({step.volume_absolute + step.volume_relative * volume.mesh_volume_m3,
            step.level_absolute_volume + step.level_relative * level_scale,
            d->options.volume_relative_tolerance * volume.mesh_volume_m3});
        // The projection removes the compatible spatial modes. The remaining volume rate
        // includes the integrated pressure response, and is only a predictor for the next
        // height. The measured EOS volume still controls acceptance.
        const double predicted = dt * projected.vented_volume_rate_defect;
        check(std::isfinite(predicted), "Nonfinite coupled projected volume correction.");
        // The physical continuity limit is a rate. At small dt it can require a
        // much smaller volume correction than the level and EOS tolerances.
        // Once the compatible modes pass, the reverse triangle inequality
        // bounds the remaining volume mode from below on the worst cell.
        const bool unresolved_rate =
            projected.maximum_compatible_continuity_residual <= continuity_limit &&
            projected.maximum_continuity_residual - projected.maximum_compatible_continuity_residual > continuity_limit;
        const bool unresolved_volume = std::abs(volume.volume_residual_m3) > threshold;
        // Once both projected volume changes are at binary64 resolution,
        // feeding them back can toggle a near-equilibrium birth rate. Iterate
        // the thermal and source equations at the resolved carrier inputs.
        // The new projection must certify those inputs again before acceptance.
        constexpr double roundoff = 64. * std::numeric_limits<double>::epsilon();
        const bool resolved = eqmom_sources && step.screening && carrier_convergence && viscous_convergence &&
                              passed_flow_gates && !unresolved_volume && !unresolved_rate && !needs_full_update &&
                              result.maximum_fourier_residual.value_or(0.) <= 1. &&
                              result.maximum_thermal_residual <= std::sqrt(std::numeric_limits<double>::epsilon() /
                                                                           d->options.thermal_relative_tolerance) &&
                              momentum.carrier_volume_change <= roundoff;
        if (history.fixed_carrier && !resolved)
        {
            // A failed confirmation must also bypass the viscous-only repeat.
            needs_full_update = true;
            converged = false;
        }
        // Only finish small, finite changes of the sectional source in
        // this block. In particular a resolved on/off switch or a failure
        // from a different provider stage requires a full update.
        history.fixed_carrier =
            resolved && !converged && std::isfinite(result.maximum_source_residual) &&
            result.maximum_event_residual <= 1. / std::sqrt(source_options->source_relative_tolerance) &&
            gross_residual_evaluations.back().winner &&
            gross_residual_evaluations.back().winner->channel_metadata.stage == GrossResidualStage::EqmomPopulation;
        const bool volume_move = unresolved_volume && (std::abs(predicted) > threshold || converged);
        const bool rate_move = unresolved_rate && step.can_move(vented->heights->target, predicted);
        step.stable_response = false;
        if (converged && step.screening)
            step.support_changed = true; // A measured defect cannot serve as a provisional response.
        if (!converged && (step.screening || (eqmom_sources && volume.gas_volume_m3 > 0.)))
        {
            // A populated family can grow without nucleating. Feed its rate
            // law the same projected carrier pressure as transport, including
            // on a held height. Only the rejected iterate changes.
            for (auto& cell : trial.cells)
                for (auto& phase : cell.phases)
                    phase.absolute_pressure = trial.thermodynamic_pressure + cell.mechanical_pressure;
            if (step.screening && (volume_move || rate_move))
                step.update_screening(mesh, accepted, momentum.volume_susceptibility, dt);
        }
        const bool provisional = volume_move && !rate_move && !converged && eqmom_sources;
        // Decide with the endpoint sensitivity. A pending refresh alone
        // must not force a restage before we know the actual cap sweep.
        if ((volume_move || rate_move) && step.refresh_cap)
        {
            auto* timing = height_timing_detail::current;
            linear_timing_detail::Scope linear_work(timing ? &timing->pressure : nullptr);
            height_timing_detail::Timer timer(&LowMachHeightTiming::projection_seconds);
            // A frozen proposal certifies a move, not the tangent required to defer it.
            const bool may_hold = provisional && step.may_defer_sweep(current.iteration, predicted);
            const double rate = !force && !converged && current.iteration == 0 && !may_hold
                                    ? step.represented_cap_rate(vented->heights->target, predicted, dt)
                                    : 0.;
            step.refresh_cap(step, rate);
            step.refresh_cap = {};
        }
        const bool deferred = step.defer_sweep(current.iteration, predicted, threshold, provisional);
        if (!deferred && (volume_move || rate_move))
        {
            if (!provisional)
                step.previous_projection = 0.;
            // Only a real provisional move consumes the support history.
            if (!converged)
                step.support_changed = false;
            check_corrector_budget(current.iteration, projected, flux_change, viscous_error, vessel_thermal_residual,
                turbulent_thermal_residual);
            if (current.iteration > 0 && !converged && step.screening && eqmom_sources)
                step.damp_restage_pressure(trial, *eqmom_sources);
            step.residual = volume_move && converged ? volume.volume_residual_m3 : predicted;
            return Outcome::Restage;
        }
    }
    if (converged)
    {
        collective_detail::collective_local_validation(mesh, "Accepted low-Mach uniform pressure",
            [&]
            {
                check(trial.thermodynamic_pressure >= d->options.minimum_pressure &&
                          trial.thermodynamic_pressure <= d->options.maximum_pressure,
                    "Accepted uniform pressure after mechanical gauge transfer is outside its declared "
                    "bracket.");
            });
        return Outcome::Converged;
    }

    check_corrector_budget(
        current.iteration, projected, flux_change, viscous_error, vessel_thermal_residual, turbulent_thermal_residual);
    if (may_hold_material_guess && material_convergence && !viscous_convergence && !needs_full_update)
    {
        // Only the deferred stress remains unresolved. Updating converged material
        // inputs can change the EOS volume target by roundoff on each projection,
        // swamping the velocity defect in nearly stationary flow.
        // Keep that input and advance the projected velocity. The next counted
        // corrector reruns transport, sources and projection, and tests the new
        // flux against the same input. A vessel participant also repeats
        // from its substep baseline and must pass its own residual again.
        // Any failed material gate resumes the ordinary coupled update.
        collective_detail::collective_local_validation(mesh, "Viscous corrector inputs",
            [&]
            {
                for (size_t c = 0; c < nc; ++c)
                {
                    auto& guess = history.thermodynamic_guess.cells[c];
                    guess.velocity = trial.cells[c].velocity;
                    d->mechanical_pressure.set_owned_value(static_cast<LO>(c), guess.mechanical_pressure);
                }
                for (size_t f = 0; f < previous_flux.size(); ++f)
                    d->trial_flux.set_owned_value(static_cast<LO>(f), previous_flux[f]);
            });
        d->mechanical_pressure.sync_ghosts();
        d->trial_flux.sync_ghosts();
        history.held_material_guess = CorrectorHistory::MaterialChecks{.source = result.maximum_source_residual,
            .transport = result.maximum_transport_residual,
            .shape = result.maximum_shape_source_residual,
            .events = result.maximum_event_residual,
            .conditioned_thermal = result.maximum_conditioned_thermal_residual,
            .fourier = result.maximum_fourier_residual,
            .fourier_uncertainty = result.maximum_fourier_gross_comparison_uncertainty_j,
            .passed_flow_gates = passed_flow_gates};
        return Outcome::Iterate;
    }
    update_corrector_guess(current, physical_convergence, previous_flux);
    return Outcome::Iterate;
}

void LowMachMixtureSolver::Implementation::LowMachPreview::check_corrector_budget(int iteration,
    const LowMachPressureDriver::Result& projected, double flux_change, double viscous_error,
    double vessel_thermal_residual, double turbulent_thermal_residual)
{
    const int used = vented && vented->coupled ? vented->coupled->evaluations : iteration + 1;
    if (provider && used >= maximum_source_evaluations)
    {
        std::ostringstream message;
        message << "Low-Mach source corrector exhausted " << maximum_source_evaluations
                << " evaluations. Residuals relative to acceptance: occupancy="
                << result.maximum_occupancy_error / d->options.volume_relative_tolerance
                << ", flux=" << flux_change / d->options.volume_relative_tolerance << ", continuity="
                << result.maximum_continuity_residual /
                       (d->options.continuity_tolerance * std::max(1.0, projected.continuity_scale))
                << ", source=" << result.maximum_source_residual << ", transport=" << result.maximum_transport_residual
                << ", thermal=" << result.maximum_thermal_residual << ", vessel_thermal=" << vessel_thermal_residual
                << ", turbulent_thermal=" << turbulent_thermal_residual
                << ", conditioned=" << result.maximum_conditioned_thermal_residual
                << ", gross=" << result.maximum_event_residual
                << ", fourier=" << result.maximum_fourier_residual.value_or(0.)
                << ", shape=" << result.maximum_shape_source_residual << ", viscous error=" << viscous_error
                << ", Fourier operand uncertainty [J]="
                << result.maximum_fourier_gross_comparison_uncertainty_j.value_or(0.);
        throw SourceCorrectorExhausted(message.str(), std::move(stage), std::move(gross_residual_evaluations),
            std::move(fourier_residual_evaluations));
    }
    if (used >= d->options.maximum_correctors)
    {
        std::ostringstream message;
        message.precision(17);
        message << "Low-Mach material-volume/pressure correctors did not converge: occupancy="
                << result.maximum_occupancy_error << ", normalized flux change=" << flux_change
                << ", viscous error=" << viscous_error << ", vessel_thermal=" << vessel_thermal_residual
                << ", turbulent_thermal=" << turbulent_thermal_residual;
        throw std::runtime_error(message.str());
    }
}

void LowMachMixtureSolver::Implementation::LowMachPreview::update_corrector_guess(
    const CorrectorState& current, bool physical_convergence, const std::vector<double>& previous_flux)
{
    // Damp the coupled pressure and carrier guesses when signed heat still fails.
    // TVD-MC keeps the full bounded thermal update. The realizability-only method also
    // damps the thermal step to suppress a Fourier reversal.
    constexpr double relaxed_step = .25;
    const bool tvd_mc = d->options.qbmm_model.linear_slope_limiter == QbmmModelOptions::LinearSlopeLimiter::TvdMc;
    const bool late_fourier = physical_convergence && result.maximum_fourier_residual.value_or(0.) > 1.;
    const bool relax_fourier = linear && forced_explicit_family && late_fourier;
    // A converged carrier flux can still yield alternating mass and energy
    // solve errors on nearly isothermal contacts. Retain refinement for
    // this height only, using the same global comparison on every rank.
    history.refine_fourier_transport |=
        vented && d->composite_skew && has_eqmom && use_multi_rhs_transport && late_fourier;
    // Keep damping the grouped solve once late Fourier correction begins on a layered mesh.
    // Returning to the full step when a residual crosses its limit can restart the oscillation.
    history.relax_grouped_fourier_coupling |= relax_fourier && result.transport_multi_rhs.active_columns > 0 &&
                                              std::holds_alternative<Mesh::SemiStructuredPtr>(mesh.variant());
    const bool relax_coupling = relax_fourier || history.relax_grouped_fourier_coupling;
    if (vessel_thermal)
        vessel_thermal->prepare_next_guess(mesh, d->options, history.thermodynamic_guess, trial);
    std::vector<unsigned char> updated_by_fourier;
    // This candidate was rejected. Exchange the two private buffers so the prior guess stays
    // available during interpolation without allocating another state before the Fourier collectives.
    std::swap(history.thermodynamic_guess, trial);
    auto& conditioned_temperature_resolution = history.temperature_resolution.advance_guess();
    fourier_thermal_detail::correct(mesh, dt, d->options.thermal_mode, current.fourier_thermal_stages,
        history.thermodynamic_guess, relax_coupling && !tvd_mc ? relaxed_step : 1., conditioned_temperature_resolution,
        vessel_thermal ? vessel_thermal->wall_conductances() : std::span<const double>{},
        vessel_thermal ? &updated_by_fourier : nullptr, d->turbulence ? &turb_fourier_stage : nullptr);
    if (vessel_thermal)
        vessel_thermal->apply_standalone_guess_updates(
            mesh, d->options, history.thermodynamic_guess, updated_by_fourier);
    if (history.fixed_carrier)
    {
        // Only the private pressure and carrier flux guesses remain fixed.
        // Velocity, thermal inputs, caloric scales and all receipts advance.
        collective_detail::collective_local_validation(mesh, "Resolved carrier inputs",
            [&]
            {
                auto& next = history.thermodynamic_guess;
                for (size_t c = 0; c < nc; ++c)
                {
                    auto& cell = next.cells[c];
                    cell.mechanical_pressure = trial.cells[c].mechanical_pressure;
                    d->mechanical_pressure.set_owned_value(static_cast<LO>(c), cell.mechanical_pressure);
                    for (auto& phase : cell.phases)
                        phase.absolute_pressure = next.thermodynamic_pressure + cell.mechanical_pressure;
                }
                for (size_t f = 0; f < previous_flux.size(); ++f)
                    d->trial_flux.set_owned_value(static_cast<LO>(f), previous_flux[f]);
            });
        d->mechanical_pressure.sync_ghosts();
        d->trial_flux.sync_ghosts();
    }
    else if (relax_coupling)
    {
        collective_detail::collective_local_validation(mesh, "Relaxed forced linear corrector inputs",
            [&]
            {
                auto& next = history.thermodynamic_guess;
                next.thermodynamic_pressure =
                    std::lerp(trial.thermodynamic_pressure, next.thermodynamic_pressure, relaxed_step);
                for (size_t c = 0; c < nc; ++c)
                {
                    auto& cell = next.cells[c];
                    const auto& previous = trial.cells[c];
                    cell.mechanical_pressure =
                        std::lerp(previous.mechanical_pressure, cell.mechanical_pressure, relaxed_step);
                    d->mechanical_pressure.set_owned_value(static_cast<LO>(c), cell.mechanical_pressure);
                    for (size_t axis = 0; axis < 3; ++axis)
                        cell.velocity.component(axis) =
                            std::lerp(previous.velocity.component(axis), cell.velocity.component(axis), relaxed_step);
                    for (size_t a = 0; a < np; ++a)
                    {
                        auto& pressure = cell.phases[a].absolute_pressure;
                        pressure = std::lerp(previous.phases[a].absolute_pressure, pressure, relaxed_step);
                    }
                }
                for (size_t f = 0; f < previous_flux.size(); ++f)
                {
                    const auto face = static_cast<LO>(f);
                    const double flux =
                        ale && mesh.is_geometry_exterior_face(face)
                            ? ale->face_mesh_fluxes()[f]
                            : std::lerp(previous_flux[f], d->trial_flux.owned_value(face), relaxed_step);
                    d->trial_flux.set_owned_value(face, flux);
                }
            });
        d->mechanical_pressure.sync_ghosts();
        d->trial_flux.sync_ghosts();
    }
}
} // namespace SimpleFluid::Reacting
