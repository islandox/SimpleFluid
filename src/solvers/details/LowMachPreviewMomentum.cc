/** @file LowMachPreviewMomentum.cc
 * @brief Assemble directional momentum packets, recover EOS properties and advance velocity.
 */
#include "FVM/ALEControlVolumeState.hh"
#include "FVM/CellOperators.hh"
#include "FVM/FieldViewAccess.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/details/LinearSolveTiming.hh"
#include "solvers/details/LowMachConservation.hh"
#include "solvers/details/LowMachEqmomNativeSources.hh"
#include "solvers/details/LowMachHeightTiming.hh"
#include "solvers/details/LowMachHydrostatic.hh"
#include "solvers/details/LowMachPressureClosure.hh"
#include "solvers/details/LowMachPreview.hh"
#include "solvers/details/LowMachQbmmLawInputs.hh"
#include "solvers/details/LowMachSourceStage.hh"
#include "solvers/details/LowMachTurbulence.hh"
#include "solvers/details/LowMachVentedSurface.hh"
#include "utils/DEBUG_MACROS.h"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting
{
using low_mach_detail::add_product;
using low_mach_detail::check;
using low_mach_detail::column_at_stored_pressure;
using low_mach_detail::effective_mixture_viscosity;
using low_mach_detail::fused;
using low_mach_detail::phase_mass;
using low_mach_detail::stationary_phase_velocities;
using low_mach_detail::stored_drift_momentum;

namespace
{
using FaceReadView = decltype(std::declval<const low_mach_detail::FaceField&>().local_read_view());
using VectorReadView = decltype(std::declval<const low_mach_detail::VectorField&>().local_read_view());
} // namespace

LowMachMixtureSolver::Implementation::LowMachPreview::MomentumState::MomentumState(const LowMachPreview& preview)
    : target(preview.nc), volume_susceptibility(preview.nc),
      material_pressure_rate(preview.d->mesh, 0.0,
          preview.anchored_transport ? "explicit_anchored_material_rate" : "phase_slip_material_volume"),
      carrier_fraction(preview.d->mesh, 0.0, "phase_upwind_carrier_fraction")
{
    if (preview.directional_momentum)
        bidirectional.emplace(preview.d->mesh, 0.0, "opposing_carrier_mass_rates");
    for (auto& field : drift_momentum)
        field = std::make_unique<FaceField>(preview.d->mesh, 0.0, "phase_slip_momentum_flux");
}

struct LowMachMixtureSolver::Implementation::LowMachPreview::FaceBalance
{
    NativeSum slip, theta, material_volume, pressure_rounding, forward_mass, backward_mass;
    NativeSum net_mass;
    std::array<NativeSum, 3> drift_momentum_sum;

    void add_explicit(const qbmm_kinetic_detail::FaceIntegrals& packet)
    {
        // Combine phase contributions in integrated units before forming rates.
        theta += packet.theta;
        slip += packet.slip;
        material_volume += packet.material_volume;
        net_mass += packet.net_mass;
        forward_mass += packet.forward_mass;
        backward_mass += -packet.backward_mass;
        for (size_t axis = 0; axis < 3; ++axis)
            drift_momentum_sum[axis] += packet.drift[axis];
    }

    void add_sectional(const EqmomPhaseFaceFlux& family, double duration, double dt)
    {
        const double scale = duration / dt;
        add_product(net_mass, scale, family.forward.mass_kg);
        add_product(net_mass, -scale, family.backward.mass_kg);
        add_product(forward_mass, scale, family.forward.mass_kg);
        add_product(backward_mass, -scale, family.backward.mass_kg);
        add_product(theta, duration, family.theta);
        add_product(slip, duration, family.slip_volume_flux);
        add_product(pressure_rounding, duration, family.pressure_rounding_flux);
        add_product(material_volume, duration, family.material_volume_flux);
        for (size_t axis = 0; axis < 3; ++axis)
        {
            add_product(drift_momentum_sum[axis], scale, family.forward.drift_momentum[axis]);
            add_product(drift_momentum_sum[axis], -scale, family.backward.drift_momentum[axis]);
        }
    }
};

struct LowMachMixtureSolver::Implementation::LowMachPreview::MomentumPacketViews
{
    using View = decltype(std::declval<FaceField&>().owned_write_view());

    View mass, pressure_rate, fraction;
    std::array<View, 3> drift;
    std::optional<View> bidirectional;
};

void LowMachMixtureSolver::Implementation::LowMachPreview::assemble_momentum_packets(
    const CorrectorState& current, MomentumState& momentum)
{
    collective_detail::collective_local_validation(mesh, "Phase mass/material momentum packets",
        [&]
        {
            std::vector<DriftView> drifts(np);
            for (size_t a = 0; a < np; ++a)
                if (current.drift[a])
                    drifts[a] = current.drift[a]->local_read_view();
            const auto num_faces = mesh.num_owned_faces();
            if (num_faces == 0)
                return;
            const MomentumPacketViews output{.mass = d->mass_flux.owned_write_view(),
                .pressure_rate = momentum.material_pressure_rate.owned_write_view(),
                .fraction = momentum.carrier_fraction.owned_write_view(),
                .drift = {momentum.drift_momentum[0]->owned_write_view(),
                    momentum.drift_momentum[1]->owned_write_view(), momentum.drift_momentum[2]->owned_write_view()},
                .bidirectional =
                    momentum.bidirectional ? std::optional{momentum.bidirectional->owned_write_view()} : std::nullopt};
            for (size_t f = 0; f < num_faces; ++f)
            {
                const LO face = static_cast<LO>(f);
                if (mesh.is_boundary_face(face) && !ale)
                {
                    output.mass(d->mass_flux.owned_row(face), 0) = 0.;
                    continue;
                }
                const LO owner = mesh.owner_cell(face),
                         neighbor =
                             mesh.is_boundary_face(face) ? owner : mesh.opposite_or_periodic_neighbor_cell(face, owner);
                auto& receipt = last_phase_transport[f];

                FaceBalance totals;
                const double relative_carrier = receipt.carrier_volume_flux - receipt.mesh_volume_flux;
                const double duration = anchored_transport ? dt : 1.;

                if (explicit_family)
                    totals.add_explicit(current.explicit_faces[f]);
                for (size_t a = 0; a < np; ++a)
                {
                    if (eqmom_native_detail::bound(d->options, a))
                        totals.add_sectional(*receipt.eqmom_flux[a], duration, dt);
                    else
                        add_phase_momentum(
                            current, drifts[a], totals, a, f, owner, neighbor, relative_carrier, duration);
                }
                finish_face_momentum(output, totals, f, relative_carrier, duration);
            }
        });
    d->mass_flux.sync_ghosts();
    if (momentum.bidirectional)
        momentum.bidirectional->sync_ghosts();
    momentum.material_pressure_rate.sync_ghosts();
    momentum.carrier_fraction.sync_ghosts();
    for (auto& field : momentum.drift_momentum)
        field->sync_ghosts();
}

void LowMachMixtureSolver::Implementation::LowMachPreview::add_phase_momentum(const CorrectorState& current,
    const DriftView& drift, FaceBalance& totals, size_t a, size_t f, LO owner, LO neighbor, double relative_carrier,
    double duration)
{
    auto& receipt = last_phase_transport[f];
    const bool qbmm_enabled = !qbmm_families.empty();
    auto* packet = qbmm_enabled && receipt.qbmm_flux[a] ? &*receipt.qbmm_flux[a] : nullptr;
    if (packet && packet->kinetic)
        return; // The integrated explicit sums retain all bound families before rounding.
    // Use the exact phase rate and fraction already captured before source evaluation.
    const double phi = receipt.relative_phase_volume_flux[a];
    const LO donor = phi >= 0 ? owner : neighbor;
    const auto donor_drift = FVM::detail::vector_view_value<Pack>(drift, donor);
    NativeSum phase_mass;
    if (packet)
    {
        const auto& species = d->eos[a]->catalog().species();
        for (size_t s = 0; s < ns; ++s)
            phase_mass += packet->species_molar_flux[s] * species[s].molarMass;
        packet->derived_mass_flux = phase_mass.value();
        if (anchored_transport && !explicit_family)
        {
            phase_mass = {};
            add_product(phase_mass, packet->derived_mass_flux, duration);
        }
        check(std::isfinite(packet->derived_mass_flux), "QBMM derived physical face packet overflow.");
    }
    else if (phi != 0)
    {
        phase_mass += (phi * duration) * current.donor_mass_density[a].at(donor);
    }

    // Sum signed mass independently of the two published directional rates.
    totals.net_mass.append(phase_mass);
    (phi >= 0 ? totals.forward_mass : totals.backward_mass).append(phase_mass);
    if (donor_drift != Vector{})
    {
        const double mass = phase_mass.value();
        for (size_t axis = 0; axis < 3; ++axis)
        {
            const double drift_component = donor_drift.component(axis);
            if (drift_component == 0)
                continue;
            const double momentum = mass * drift_component;
            add_product(totals.drift_momentum_sum[axis], mass, drift_component);
            if (packet)
            {
                auto& component = packet->derived_drift_momentum_flux.component(axis);
                component = momentum / duration;
                check(std::isfinite(component), "QBMM drift momentum packet is not representable.");
            }
        }
    }
    const double phase_fraction = receipt.material_fraction[a];
    totals.theta += phase_fraction * duration;
    const double phase_slip = phi - relative_carrier;
    if (anchored_transport)
        totals.slip += phase_slip * phase_fraction * duration;
    else
        add_product(totals.slip, phase_slip, phase_fraction);
    double direct;
    if (std::isnormal(phase_fraction))
        direct = phi * phase_fraction;
    else
    {
        const auto& rates = current.small_fraction_volume_flux[a];
        direct = rates.empty() ? 0. : rates[f];
        if (!anchored_transport)
        {
            totals.pressure_rounding += fused(-phi, phase_fraction, direct);
        }
    }
    totals.material_volume += direct * duration;
}

void LowMachMixtureSolver::Implementation::LowMachPreview::finish_face_momentum(
    const MomentumPacketViews& output, FaceBalance& totals, size_t f, double relative_carrier, double duration)
{
    const LO face = static_cast<LO>(f);
    // All packet fields share the mesh's owned face layout.
    const auto row = d->mass_flux.owned_row(face);
    auto& receipt = last_phase_transport[f];
    const auto rate = [duration](const NativeSum& amount) { return amount.value() / duration; };
    const double mass_flux = rate(totals.net_mass);
    receipt.theta = rate(totals.theta);
    receipt.slip_volume_flux = rate(totals.slip);
    receipt.material_volume_flux = rate(totals.material_volume);
    receipt.forward_mass_flux = rate(totals.forward_mass);
    receipt.backward_mass_flux = 0. - rate(totals.backward_mass);
    if (output.bidirectional)
    {
        receipt.symmetric_mass_flux = std::min(receipt.forward_mass_flux, receipt.backward_mass_flux);
        check(std::isfinite(receipt.forward_mass_flux) && std::isfinite(receipt.backward_mass_flux) &&
                  receipt.symmetric_mass_flux >= 0,
            "Directional carrier mass rates must be finite nonnegative magnitudes.");
        (*output.bidirectional)(row, 0) = receipt.symmetric_mass_flux;
    }
    Vector drift_flux{};
    for (size_t axis = 0; axis < 3; ++axis)
        drift_flux.component(axis) = rate(totals.drift_momentum_sum[axis]);
    double pressure_input;
    if (anchored_transport)
    {
        // Pressure uses the directly accumulated material flux at this corrector's
        // frozen carrier flux. S remains the physical slip term, even near a kink.
        NativeSum representation;
        representation += receipt.material_volume_flux;
        add_product(representation, -receipt.theta, relative_carrier);
        representation += -receipt.slip_volume_flux;
        receipt.pressure_rounding_flux = representation.value();
        pressure_input = receipt.material_volume_flux;
    }
    else
    {
        receipt.pressure_rounding_flux = totals.pressure_rounding.value();
        totals.slip.append(totals.pressure_rounding);
        pressure_input = totals.slip.value();
    }
    check(std::isfinite(mass_flux) && std::isfinite(pressure_input) && std::isfinite(receipt.theta) &&
              std::isfinite(receipt.slip_volume_flux) && std::isfinite(receipt.pressure_rounding_flux) &&
              std::isfinite(receipt.material_volume_flux) && receipt.theta >= 0,
        "Phase mass/material flux packet overflow.");
    // Cap material leaves with the frozen donor momentum, assembled below as an impulse.
    output.mass(row, 0) = vented && vented->cap(face) ? 0. : mass_flux;
    receipt.momentum_mass_flux = mass_flux;
    output.pressure_rate(row, 0) = pressure_input;
    output.fraction(row, 0) = receipt.theta;
    for (size_t component = 0; component < 3; ++component)
    {
        check(std::isfinite(drift_flux.component(component)), "Phase physical drift-momentum flux overflow.");
        output.drift[component](row, 0) = vented && vented->cap(face) ? 0. : drift_flux.component(component);
    }
    receipt.drift_momentum_flux = drift_flux;
}

// Estimate the pressure response of gas appearance from two actual source
// sweeps. Use only stabilizing secants, and retain the last resolved slope
// when differencing nearby pressures would amplify roundoff.
double vented_detail::CoupledStep::GasResponse::update(
    double p, double source, double mass, double volume, double fixed_compliance, bool producing)
{
    // Keep the last occupied specific volume across phase disappearance.
    const double prior_specific_volume = specific_volume;
    if (mass > 0.)
        specific_volume = volume / mass;
    if (source == 0. && source_mass == 0.)
    {
        // Two inactive samples say nothing about the slope on the active
        // side. While pressure falls back towards activation, decay the
        // previous secant instead of removing its whole diagonal at once.
        slope = p < pressure ? .5 * slope : 0.;
    }
    else if (pressure > 0.)
    {
        const double dp = p - pressure;
        constexpr double eps = std::numeric_limits<double>::epsilon();
        const double resolution = std::sqrt(eps);
        const bool resolved_pressure = std::abs(dp) > resolution * std::max(p, pressure);
        const bool resolved_source = forming && producing && slope > fixed_compliance &&
                                     std::abs(dp) > 64. * eps * std::max(p, pressure) &&
                                     std::abs(source_mass - source) > resolution * std::max(source_mass, source);
        if (resolved_pressure || resolved_source)
        {
            // On shutoff the remaining film population can have a very
            // different volume per mass. Value the lost source on the
            // forming side of the switch, as on activation.
            const double active_volume = forming && !producing ? prior_specific_volume : specific_volume;
            double response = active_volume * ((source_mass - source) / dp);
            // For a mixed stock the mean specific volume can overestimate
            // the marginal volume of a newborn. Compare both trial volumes
            // at the same transported mass, limiting the change to a factor two.
            if (forming && producing && mass > source && response > fixed_compliance)
            {
                const double mixed =
                    response + (prior_specific_volume - specific_volume) * ((mass - source + source_mass) / dp);
                if (mixed > fixed_compliance && mixed >= response / 2. && mixed < response)
                    response = mixed;
            }
            // A film can continue to exchange material without any births.
            // If both source volumes fit inside the fixed-stock compression
            // over this pressure interval, their secant samples the inactive
            // branch. Retain the same decaying response as for a dry cell.
            const bool inactive = !forming && !producing && slope > fixed_compliance && p < pressure &&
                                  specific_volume * std::max(std::abs(source_mass), std::abs(source)) <=
                                      fixed_compliance * (pressure - p);
            if (inactive && std::isfinite(response) && std::abs(response) < slope / 2.)
                slope *= .5;
            else if (std::isfinite(response) && response >= 0. &&
                     (resolved_pressure || (response >= slope / 2. && response / 2. <= slope)))
            {
                // Two samples on a nearly flat part of a birth law can lose
                // most of a resolved response just as pressure rises towards
                // shutoff. Limit the loss only below the geometric mean of
                // the preceding dominant slope and fixed-stock compliance.
                const bool collapse = forming && producing && p > pressure && slope > fixed_compliance &&
                                      response < slope / 2. &&
                                      response < std::sqrt(slope) * std::sqrt(fixed_compliance);
                slope = collapse ? slope / 2. : response;
            }
        }
    }
    pressure = p;
    source_mass = source;
    forming = producing;
    return slope;
}

void LowMachMixtureSolver::Implementation::LowMachPreview::recover_properties(
    const CorrectorState& current, PressureClosure& closure, MomentumState& momentum)
{
    auto& thermal = closure.thermal;
    const double vented_volume_ratio = closure.vented_volume_ratio;
    FaceField theta_mesh_correction(d->mesh, 0., "theta_dependent_mesh_volume_correction");
    if (ale && !anchored_transport)
    {
        for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
            theta_mesh_correction.set_owned_value(static_cast<LO>(f),
                momentum.carrier_fraction.local_value(static_cast<LO>(f)) * ale->face_mesh_fluxes()[f]);
        theta_mesh_correction.sync_ghosts();
    }
    double local_work = 0, local_roundoff = 0, local_work_magnitude = 0, local_raw_roundoff = 0;
    NativeSum local_liquid_volume, local_gas_volume;
    NativeSum local_eqmom_reservoir_energy;
    // A newly produced population can disappear again at the very next
    // pressure iterate. Latch the response across switches on every rank.
    auto* coupled = vented ? vented->coupled : nullptr;
    if (coupled && has_eqmom && !coupled->screening)
    {
        bool produced = false;
        for (size_t c = 0; c < nc; ++c)
            for (size_t a = 0; a < np; ++a)
                produced |= source_stage_detail::number_packet(sources, c, a) > 0.;
        if (d->maximum(double(produced)) > 0.)
            coupled->screening = 0.;
    }
    collective_detail::collective_local_validation(mesh, "Low-Mach EOS transport candidate",
        [&]
        {
            if (coupled && coupled->screening)
                coupled->response.resize(nc * np);
            for (size_t c = 0; c < nc; ++c)
            {
                const LO cell = static_cast<LO>(c);
                const double volume = trial_volume(cell);
                trial.cells[c] = std::move(thermal[c].cell);
                if (sectional_thermal)
                {
                    last_eqmom_source_energy[c] = std::move(thermal[c].sectional_source_energy);
                    local_eqmom_reservoir_energy += thermal[c].sectional_reservoir_energy;
                }
                if (thermal_batch)
                {
                    check(thermal[c].conditioned.has_value(), "Missing final conditioned caloric evaluation.");
                    local_raw_roundoff += thermal[c].conditioned->raw_channel_roundoff_bound;
                    last_thermal_evaluations[c] = std::move(*thermal[c].conditioned);
                }
                const double advected_volume =
                    std::accumulate(current.adv_volumes[c].begin(), current.adv_volumes[c].end(), 0.0);
                momentum.volume_susceptibility[c] = -thermal[c].derivative;
                check(std::isfinite(momentum.volume_susceptibility[c]) && momentum.volume_susceptibility[c] >= 0,
                    "Low-Mach local EOS volume susceptibility is not stable and nonnegative.");
                momentum.target[c] = (thermal[c].volume - advected_volume) / dt;
                if (ale)
                {
                    const double old_material = std::accumulate(old_volumes[c].begin(), old_volumes[c].end(), 0.);
                    // Wadv = Wold - dt*div(J0) uses relative material flux. At
                    // the anchor, target - div(J0) is (Wfinal - Vnew)/dt.
                    const double storage = (old_material - volume) / dt;
                    if (anchored_transport)
                        momentum.target[c] += storage;
                    else
                        momentum.target[c] += storage + FVM::cell_flux_balance(mesh, theta_mesh_correction, cell);
                }
                momentum.occupancy = std::max(momentum.occupancy, std::abs(thermal[c].volume - volume) / volume);
                if (vented)
                {
                    momentum.compatible_occupancy = std::max(momentum.compatible_occupancy,
                        std::abs(std::fma(-vented_volume_ratio, volume, thermal[c].volume)) / volume);
                    for (size_t a = 0; a < np; ++a)
                    {
                        const double phase_volume = thermal[c].volumes[a];
                        if (d->options.phase_roles[a].role == PhaseRole::BulkLiquid)
                        {
                            local_liquid_volume += phase_volume;
                            continue;
                        }
                        local_gas_volume += phase_volume;
                        if (!coupled || !coupled->screening)
                            continue;
                        // Only the projection Jacobian changes. The target, measured
                        // volumes, pressure work and physical residuals remain intact.
                        const auto& phase = trial.cells[c].phases[a];
                        const auto& catalog = phase.thermodynamics->catalog();
                        const auto& species = catalog.species();
                        NativeSum source_mass;
                        for (size_t s = 0; s < species.size(); ++s)
                            source_mass += source_stage_detail::species_packet(sources, c, a, s) * species[s].molarMass;
                        const auto& guess = history.thermodynamic_guess.cells[c];
                        auto& response = coupled->response[c * np + a];
                        const double mass = phase_mass(phase);
                        const bool forming = eqmom_sources && eqmom_sources->cells[c][a] &&
                                             eqmom_sources->cells[c][a]->births > 0. && source_mass.value() > 0.;
                        coupled->support_changed |= response.occupied != (mass > 0.) || response.forming != forming ||
                                                    (response.source_mass > 0.) != (source_mass.value() > 0.) ||
                                                    (response.source_mass < 0.) != (source_mass.value() < 0.);
                        response.occupied = mass > 0.;
                        // At onset the liquid pressure seen by the birth law can
                        // still lag the projected mechanical pressure. Pair the
                        // mass sample with the rate input on that first sweep too.
                        const double p =
                            forming ? guess.phases.at(eqmom_sources->dissolved_phase).absolute_pressure
                                    : history.thermodynamic_guess.thermodynamic_pressure + guess.mechanical_pressure;
                        if (forming && response.pressure == 0. && mass > 0.)
                        {
                            // Before the first pair, use unit logarithmic pressure sensitivity
                            // of the dissolved stock at equilibrium (linear solubility scale).
                            const auto& receipt = *eqmom_sources->cells[c][a];
                            if (receipt.predecessor.population.number > 0. && !receipt.replay.empty() &&
                                receipt.replay.front()->dissolved_film)
                            {
                                const auto s = catalog.index(receipt.replay.front()->dissolved_film->species);
                                const double donor = receipt.dissolved_predecessor_moles[s] * species[s].molarMass;
                                const double seed = (phase_volume / mass) * (donor / p);
                                if (std::isfinite(seed))
                                    response.slope = seed;
                            }
                        }
                        momentum.volume_susceptibility[c] += response.update(
                            p, source_mass.value(), mass, phase_volume, -thermal[c].derivative, forming);
                    }
                }
                local_work += thermal[c].work;
                local_work_magnitude += thermal[c].work_magnitude;
                local_roundoff += thermal[c].roundoff;
                double mass = 0;
                for (const auto& phase : trial.cells[c].phases)
                    mass += phase_mass(phase);
                d->rho.set_owned_value(cell, mass / volume);
                eqmom_native_detail::recover_drift(d->options, trial.cells[c], volume);
                if (kinetic)
                    qbmm_native_law_detail::evaluate_kinetic_closure(d->options, mesh, trial.cells[c], volume,
                        thermal[c].volumes, qbmm_native_law_detail::kinetic_location(mesh, cell));
                qbmm_native_law_detail::validate_transport_gates(
                    d->options, trial.cells[c], last_transport.new_control_volumes[c], dt, thermal[c].volumes);
            }
        });

    update_viscosity(closure);
    // The conservation ledger consumes the transport scales only after
    // convergence. Reduce them alongside this corrector's EOS totals.
    const std::array local{current.local_caloric_transport, current.local_energy_transport, local_liquid_volume.value(),
        local_gas_volume.value(), local_work, local_eqmom_reservoir_energy.value(), local_work_magnitude,
        local_roundoff, local_raw_roundoff};
    std::array<double, local.size()> global{};
    Teuchos::reduceAll(
        *mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, int(local.size()), local.data(), global.data());
    const auto [caloric, energy, liquid, gas, work, reservoir, magnitude, roundoff, raw] = global;
    caloric_transport_magnitude = caloric;
    energy_transport_operand_magnitude = energy;
    if (vented)
    {
        auto& surface = *result.vented_surface;
        surface.liquid_volume_m3 = liquid;
        surface.gas_volume_m3 = gas;
        surface.top_pressure_residual_pa = std::abs(vented_detail::top_pressure_offset(
            mesh, *vented, d->rho, d->mechanical_pressure, force.value_or(Vector{})));
    }
    result.pressure_work = work;
    if (sectional_thermal)
        result.eqmom_reservoir_energy = reservoir;
    phase_work_magnitude = magnitude;
    result.empty_phase_energy_roundoff = roundoff;
    result.conditioned_raw_energy_roundoff_bound = raw;
}

void LowMachMixtureSolver::Implementation::LowMachPreview::update_viscosity(const PressureClosure& closure)
{
    const auto& thermal = closure.thermal;
    // All ranks finish checking the recovered state before any rank calls the viscosity law.
    collective_detail::collective_local_validation(mesh, "Low-Mach viscosity evaluation",
        [&]
        {
            for (size_t c = 0; c < nc; ++c)
            {
                const LO cell = static_cast<LO>(c);
                const double mol_mu = effective_mixture_viscosity(d->options, trial.cells[c].phases, thermal[c].volumes,
                    ale && !physical_walls, thermal[c].viscosities);
                if (d->turbulence)
                {
                    last_trial_volumes[c] = thermal[c].volumes;
                    last_trial_molecular_mu[c] = mol_mu;
                }
                else
                {
                    d->mu.set_owned_value(cell, mol_mu);
                }
            }
        });
    d->rho.sync_ghosts();
    if (d->turbulence)
    {
        d->turbulence->update_lagged_properties(
            d->options, trial, last_trial_volumes, d->rho, last_trial_molecular_mu, d->old_u, ale, d->mu);
        Vector reyn_imp_unused{};
        double reyn_scale_unused = 0.0;
        d->turbulence->update_reynolds_stress(d->options, d->rho, vented, ale, reyn_imp_unused, reyn_scale_unused);
    }
    else
    {
        d->mu.sync_ghosts();
    }
}

void LowMachMixtureSolver::Implementation::LowMachPreview::prepare_pressure_gradient(
    const MomentumState& momentum, bool body_forced)
{
    const double p0 = trial.thermodynamic_pressure;
    const bool reconstruct_residual = balanced_forcing;
    if (history.rounded_hydrostatic_rest)
    {
        int local_rest = 1;
        collective_detail::collective_local_validation(mesh, "Hydrostatic state at stored pressure precision",
            [&]
            {
                const auto pressures = d->mechanical_pressure.owned_read_view();
                for (size_t c = 0; c < nc; ++c)
                {
                    const auto& old = accepted.cells[c];
                    const auto& current = trial.cells[c];
                    const double pi = pressures(c, 0);
                    // Independently retained finer mechanical pressure remains authoritative.
                    if ((p0 + pi) - p0 != pi || !stationary_phase_velocities(old) ||
                        !stationary_phase_velocities(current) || momentum.target[c] != 0. ||
                        sources.at(c).impulse_parts.value().other != Vector{} ||
                        (d->turbulence && d->turbulence->reynolds_stress_force(static_cast<LO>(c)) != Vector{}))
                    {
                        local_rest = 0;
                        return;
                    }
                    for (size_t a = 0; a < np; ++a)
                        if (old.phases[a].moles != current.phases[a].moles ||
                            old.phases[a].internal_energy != current.phases[a].internal_energy ||
                            old.phases[a].absolute_pressure != current.phases[a].absolute_pressure)
                        {
                            local_rest = 0;
                            return;
                        }
                }
                const auto carrier_rates = d->trial_flux.owned_read_view();
                for (const auto face : d->trial_flux.owned_face_ids())
                {
                    const auto row = d->trial_flux.owned_row(face);
                    const auto& receipt = last_phase_transport[row];
                    if (carrier_rates(row, 0) != 0. || receipt.forward_mass_flux != 0. ||
                        receipt.backward_mass_flux != 0.)
                    {
                        local_rest = 0;
                        return;
                    }
                }
            });
        int global_rest = 0;
        Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MIN, 1, &local_rest, &global_rest);
        // After any resolved drive, the ordinary stencil applies on every face for the rest of this step.
        history.rounded_hydrostatic_rest =
            global_rest && column_at_stored_pressure(
                               mesh, *column_axis, force->component(*column_axis), p0, d->rho, d->mechanical_pressure);
    }
    if (history.rounded_hydrostatic_rest)
        d->pressure_gradient.owned_data().putScalar(0.);
    else if (body_forced)
        d->balanced_pressure_gradient(*force, reconstruct_residual);
    else if (d->composite_skew)
        FVM::cell_gradient(d->mechanical_pressure, d->pressure_gradient, d->pressure->gradient_cache());
    else
        FVM::cell_gradient(d->mechanical_pressure, BoundaryConditionMap{}, d->pressure_gradient,
            d->pressure->gradient_cache(), FVM::CellGradientScheme::LeastSquares);
    d->pressure_gradient.sync_ghosts();
}

struct LowMachMixtureSolver::Implementation::LowMachPreview::MomentumForceViews
{
    VectorReadView pressure_gradient;
    std::array<FaceReadView, 3> drift_momentum;
};

auto LowMachMixtureSolver::Implementation::LowMachPreview::momentum_force(
    const MomentumForceViews& fields, LO cell) const -> Vector
{
    std::array<NativeSum, 3> impulse;
    for (size_t a = 0; a < np; ++a)
    {
        const auto old_drift =
            stored_drift_momentum(accepted.cells[cell], a, phase_mass(accepted.cells[cell].phases[a]));
        const auto new_drift = stored_drift_momentum(trial.cells[cell], a, phase_mass(trial.cells[cell].phases[a]));
        for (size_t axis = 0; axis < impulse.size(); ++axis)
        {
            impulse[axis] += old_drift.component(axis);
            impulse[axis] += -new_drift.component(axis);
        }
    }
    if (wall_momentum)
    {
        const auto explicit_force = wall_momentum->explicit_force(cell);
        for (size_t axis = 0; axis < impulse.size(); ++axis)
            add_product(impulse[axis], explicit_force.component(axis), dt);
    }
    if (vented && vented->escape_eqmom)
        for (const auto face : mesh.faces(cell))
            if (vented->cap(face))
                vented_detail::add_escape_impulse(last_phase_transport[face], impulse);
    const double volume = trial_volume(cell);
    const double storage = volume * dt;
    if (d->turbulence)
    {
        const auto reynolds_force = d->turbulence->reynolds_stress_force(cell);
        for (size_t axis = 0; axis < impulse.size(); ++axis)
            add_product(impulse[axis], reynolds_force.component(axis), storage);
    }
    for (size_t axis = 0; axis < impulse.size(); ++axis)
    {
        // In the balanced form the local hydrostatic pressure cancels the booked body
        // impulse exactly. Keep the other sources even if their sum with gravity rounded them away.
        if (balanced_forcing)
            impulse[axis] += sources.at(cell).impulse_parts.value().other.component(axis);
        else if (!sources.empty())
            impulse[axis] += sources[cell].momentum.component(axis);
        add_product(impulse[axis], -fields.pressure_gradient(cell, axis), storage);
    }
    for (const auto face : mesh.faces(cell))
    {
        CHECK_BOUNDS(face, 0, static_cast<std::ptrdiff_t>(mesh.num_faces()));
        const double oriented_dt = mesh.owner_cell(face) == cell ? -dt : dt;
        for (size_t axis = 0; axis < impulse.size(); ++axis)
            add_product(impulse[axis], fields.drift_momentum[axis](face, 0), oriented_dt);
    }
    Vector force_density{};
    for (size_t axis = 0; axis < impulse.size(); ++axis)
        force_density.component(axis) = impulse[axis].value() / storage;
    return force_density;
}

auto LowMachMixtureSolver::Implementation::LowMachPreview::solve_momentum(MomentumState& momentum)
    -> CellPressureGradient
{
    const bool body_forced =
        balanced_forcing || forced_planar || (force && (force->x != 0 || force->y != 0 || force->z != 0));
    // Use the same hydrostatic residual at cells and faces whenever the body impulse is split.
    const auto cell_gradient =
        body_forced || d->composite_skew ? CellPressureGradient::Interior : CellPressureGradient::HomogeneousNeumann;

    prepare_pressure_gradient(momentum, body_forced);
    const auto* wall_molecular_mu =
        wall_momentum && d->turbulence ? d->turbulence->resolved_wall_molecular_viscosity() : nullptr;
    if (wall_momentum)
        wall_momentum->prepare_explicit_traction(d->u, d->mu, d->pressure->gradient_cache(), wall_molecular_mu);
    struct
    {
        const MomentumState& momentum;
        std::optional<MomentumForceViews> views;
    } force_inputs{momentum, std::nullopt};
    auto* timing = height_timing_detail::current;
    linear_timing_detail::Scope linear_work(timing ? &timing->momentum : nullptr);
    result.momentum_linear = d->momentum_driver.advance_with_boundary_viscosity(d->momentum,
        {.old_velocity = d->old_u,
            .old_density = d->old_rho,
            .density = d->rho,
            .mass_flux = d->mass_flux,
            .dynamic_viscosity = d->mu,
            .time_step = dt,
            .force =
                [this, &force_inputs](LO cell)
            {
                // The equation evaluates this callback synchronously within its local validation fence.
                if (!force_inputs.views)
                {
                    const auto& drift = force_inputs.momentum.drift_momentum;
                    force_inputs.views.emplace(MomentumForceViews{d->pressure_gradient.local_read_view(),
                        {drift[0]->local_read_view(), drift[1]->local_read_view(), drift[2]->local_read_view()}});
                }
                return momentum_force(*force_inputs.views, cell);
            },
            .boundary = wall_momentum ? wall_momentum->boundary() : decltype(d->momentum)::boundary_type{},
            .boundary_value =
                wall_momentum ? wall_momentum->boundary_value() : decltype(d->momentum)::boundary_value_type{},
            // Physical walls use the two-point matrix. WallMomentum supplies the canonical
            // deferred correction for composite faces together with the cross stress.
            .treatment = physical_walls ? FVM::NonOrthogonalTreatment::Explicit : FVM::NonOrthogonalTreatment::Implicit,
            .ale = ale,
            .bidirectional_mass_flux = momentum.bidirectional ? &*momentum.bidirectional : nullptr},
        d->u, d->momentum_linear, wall_molecular_mu, wall_momentum && wall_momentum->has_deferred_diffusion());
    if (wall_momentum)
        wall_ledger = wall_momentum->wall_ledger(d->u, d->mu, dt, wall_molecular_mu);

    if (directional_momentum)
        capture_directional_momentum();
    return cell_gradient;
}

void LowMachMixtureSolver::Implementation::LowMachPreview::capture_directional_momentum()
{
    collective_detail::collective_local_validation(mesh, "Implicit directional carrier momentum receipts",
        [&]
        {
            const auto velocities = d->u.local_read_view();
            for (size_t f = 0; f < last_phase_transport.size(); ++f)
            {
                const LO face = static_cast<LO>(f);
                if (mesh.is_geometry_exterior_face(face))
                    continue;
                auto& receipt = last_phase_transport[f];
                const LO left = mesh.owner_cell(face);
                receipt.momentum_owner_velocity = FVM::detail::vector_view_value<Pack>(velocities, left);
                receipt.momentum_neighbor_velocity = FVM::detail::vector_view_value<Pack>(
                    velocities, mesh.opposite_or_periodic_neighbor_cell(face, left));
                const auto& upwind = receipt.momentum_mass_flux >= 0 ? receipt.momentum_owner_velocity
                                                                     : receipt.momentum_neighbor_velocity;
                for (size_t axis = 0; axis < 3; ++axis)
                {
                    NativeSum rate;
                    add_product(rate, receipt.momentum_mass_flux, upwind.component(axis));
                    add_product(rate, receipt.symmetric_mass_flux, receipt.momentum_owner_velocity.component(axis));
                    add_product(rate, -receipt.symmetric_mass_flux, receipt.momentum_neighbor_velocity.component(axis));
                    receipt.implicit_carrier_momentum_flux.component(axis) = rate.value();
                    check(std::isfinite(receipt.implicit_carrier_momentum_flux.component(axis)),
                        "Implicit directional momentum receipt overflows.");
                }
            }
        });
}
} // namespace SimpleFluid::Reacting
