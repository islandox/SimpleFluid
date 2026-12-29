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
#include "solvers/details/LowMachEqmomNativeThermal.hh"
#include "solvers/details/LowMachGasResponse.hh"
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
using DriftReadView = decltype(std::declval<const LowMachMixtureSolver::Traits::vector_face_type&>().local_read_view());
using VectorReadView = decltype(std::declval<const low_mach_detail::VectorField&>().local_read_view());
} // namespace

LowMachMixtureSolver::Implementation::LowMachPreview::MomentumState::MomentumState(const LowMachPreview& preview)
    : target(preview.nc), volume_susceptibility(preview.nc),
      material_pressure_rate(preview.d->mesh, 0.0,
          preview.anchored_transport ? "explicit_anchored_material_rate" : "phase_slip_material_volume"),
      carrier_fraction(preview.d->mesh, 0.0, "phase_upwind_carrier_fraction")
{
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
                .fraction = momentum.carrier_fraction.owned_write_view()};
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
                momentum.has_counterflow |= receipt.symmetric_mass_flux != 0.;
                momentum.has_drift |= !(vented && vented->cap(face)) && receipt.drift_momentum_flux != Vector{};
            }
        });
    d->mass_flux.sync_ghosts();
    momentum.material_pressure_rate.sync_ghosts();
    momentum.carrier_fraction.sync_ghosts();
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
    if (directional_momentum)
    {
        receipt.symmetric_mass_flux = std::min(receipt.forward_mass_flux, receipt.backward_mass_flux);
        check(std::isfinite(receipt.forward_mass_flux) && std::isfinite(receipt.backward_mass_flux) &&
                  receipt.symmetric_mass_flux >= 0,
            "Directional carrier mass rates must be finite nonnegative magnitudes.");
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
        check(std::isfinite(drift_flux.component(component)), "Phase physical drift-momentum flux overflow.");
    receipt.drift_momentum_flux = drift_flux;
}

// Keep the directional receipts on every face. Only their nonzero
// contributions to the momentum operator and force require a halo.
void LowMachMixtureSolver::Implementation::LowMachPreview::prepare_directional_fields(
    MomentumState& momentum, bool counterflow, bool drift) const
{
    if (!counterflow && !drift)
        return;
    if (counterflow)
        momentum.bidirectional.emplace(d->mesh, "opposing_carrier_mass_rates", false);
    if (drift)
        momentum.drift_momentum.emplace(d->mesh, "phase_slip_momentum_flux", false);
    collective_detail::collective_local_validation(mesh, "Directional momentum fields",
        [&]
        {
            if (last_phase_transport.empty())
                return;
            using Rates = decltype(d->mass_flux.owned_write_view());
            using Drift = decltype(momentum.drift_momentum->owned_write_view());
            auto rates = counterflow ? momentum.bidirectional->owned_write_view() : Rates{};
            auto vectors = drift ? momentum.drift_momentum->owned_write_view() : Drift{};
            for (size_t f = 0; f < last_phase_transport.size(); ++f)
            {
                const auto face = static_cast<LO>(f);
                const auto row = d->mass_flux.owned_row(face);
                const auto& receipt = last_phase_transport[f];
                if (counterflow)
                    rates(row, 0) = receipt.symmetric_mass_flux;
                if (drift)
                {
                    // Escaping gas carries its own donor impulse at the cap.
                    const auto value = vented && vented->cap(face) ? Vector{} : receipt.drift_momentum_flux;
                    for (size_t axis = 0; axis < 3; ++axis)
                        vectors(row, axis) = value.component(axis);
                }
            }
        });
    if (counterflow)
        momentum.bidirectional->sync_ghosts();
    if (drift)
        momentum.drift_momentum->sync_ghosts();
}

bool LowMachMixtureSolver::Implementation::LowMachPreview::unforced_stationary_contact(
    const CorrectorState& current, const MomentumState& momentum) const
{
    const auto& guess = history.thermodynamic_guess;
    if (vented->coupled->evaluations != current.iteration + 1 || vented->coupled->screening ||
        (current.iteration && !vented->coupled->stationary_contact) || force || physical_walls || vessel_thermal ||
        d->turbulence || thermal_batch || has_qbmm || !current.fourier_thermal_stages.empty() ||
        accepted.thermodynamic_pressure != vented->ambient_pressure ||
        guess.thermodynamic_pressure != vented->ambient_pressure ||
        trial.thermodynamic_pressure != vented->ambient_pressure ||
        momentum.occupancy >
            std::min(8. * std::numeric_limits<double>::epsilon(), d->options.volume_relative_tolerance))
        return false;

    // No threshold applies to a prescribed rate, source or sweep.
    // Extensive zero-transport rows should reproduce their stocks exactly.
    const auto zero = [](const auto& values)
    { return std::ranges::all_of(values, [](const auto& value) { return value == 0.; }); };
    const auto no_source = [&](const auto& packet)
    {
        return packet.momentum == Vector{} && zero(packet.internal_energy) && zero(packet.population_number_changes) &&
               std::ranges::all_of(packet.species_moles, zero) &&
               (!packet.impulse_parts ||
                   (packet.impulse_parts->body == Vector{} && packet.impulse_parts->other == Vector{}));
    };
    const auto empty_packet = [&](const EqmomSolverPacket& packet)
    {
        return packet.mass_kg == 0. && packet.material_volume_m3 == 0. && packet.internal_energy_J == 0. &&
               zero(packet.momentum) && zero(packet.drift_momentum) && zero(packet.moments.moments) &&
               zero(packet.species_moles);
    };
    const auto no_face_transfer = [&](const auto& face)
    {
        return face.carrier_volume_flux == 0. && face.mesh_volume_flux == 0. && face.forward_mass_flux == 0. &&
               face.backward_mass_flux == 0. && face.drift_momentum_flux == Vector{} && face.slip_volume_flux == 0. &&
               zero(face.relative_phase_volume_flux) && face.material_volume_flux == 0. &&
               std::ranges::all_of(face.eqmom_flux,
                   [&](const auto& family)
                   {
                       return !family || (family->slip_volume_flux == 0. && family->material_volume_flux == 0. &&
                                             empty_packet(family->forward) && empty_packet(family->backward));
                   });
    };
    // The caloric solve may round an unchanged extensive energy
    // differently when it re-evaluates the same pressure and temperature.
    const auto unchanged_phase = [](const auto& before, const auto& after)
    {
        return before.moles == after.moles && before.temperature == after.temperature &&
               before.absolute_pressure == after.absolute_pressure &&
               std::abs(before.internal_energy - after.internal_energy) <=
                   8. * std::numeric_limits<double>::epsilon() * std::abs(before.internal_energy);
    };
    const auto at_rest = [](const CellState& cell)
    {
        return stationary_phase_velocities(cell) && std::ranges::all_of(cell.eqmom_kinetic_drift_momentum,
                                                        [](const auto& drift) { return !drift || *drift == Vector{}; });
    };
    // Every internal join has a receipt, including when no bubble crosses.
    // Check both directions since opposite crossings can have zero net count.
    const auto no_crossing = [&](const EqmomInterfaceReceipt& join)
    {
        return join.forward_count == 0. && join.backward_count == 0. && join.net_count == 0. &&
               zero(join.scaled_moments) && zero(join.left_incidence) && zero(join.right_incidence);
    };
    if (!std::ranges::all_of(last_eqmom_source_energy, zero) ||
        last_transport.old_control_volumes != last_transport.new_control_volumes ||
        !std::ranges::all_of(sources, no_source) || !std::ranges::all_of(gross_events, zero) ||
        !std::ranges::all_of(last_phase_transport, no_face_transfer))
        return false;
    for (size_t c = 0; c < nc; ++c)
    {
        const auto& old = accepted.cells[c];
        const auto& now = trial.cells[c];
        const auto& prior = guess.cells[c];
        if (old.mechanical_pressure != 0. || prior.mechanical_pressure != 0. || now.mechanical_pressure != 0. ||
            !at_rest(prior) || !at_rest(old) || !at_rest(now) || current.adv_volumes[c] != snapshot.volumes[c] ||
            prior.phase_numbers != old.phase_numbers || now.phase_numbers != old.phase_numbers ||
            prior.eqmom_shape != old.eqmom_shape || now.eqmom_shape != old.eqmom_shape)
            return false;
        for (size_t a = 0; a < np; ++a)
        {
            // Opposing events can leave the net moments unchanged.
            if (eqmom_sources && eqmom_sources->cells[c][a])
                for (const auto& record : eqmom_sources->cells[c][a]->replay)
                    if (!record || record->coalescence_count != 0. || record->breakup_count != 0. ||
                        !record->allocations.empty() || record->dissolved_film || record->beta_reduction ||
                        !zero(record->signed_moment_change.moments) ||
                        !std::ranges::all_of(record->crossings, no_crossing))
                        return false;
            const auto& phase = old.phases[a];
            const auto& advected = last_transport.cells[c].phases[a];
            if (advected.moles != phase.moles || advected.internal_energy != phase.internal_energy ||
                advected.population_number != old.phase_numbers[a] || advected.eqmom_shape != old.eqmom_shape[a] ||
                !unchanged_phase(phase, prior.phases[a]) || !unchanged_phase(phase, now.phases[a]))
                return false;
        }
    }
    return true;
}

void LowMachMixtureSolver::Implementation::LowMachPreview::recover_properties(
    const CorrectorState& current, PressureClosure& closure, MomentumState& momentum)
{
    auto& thermal = closure.thermal;
    const double vented_volume_ratio = closure.vented_volume_ratio;
    std::optional<FaceField> theta_mesh_correction;
    if (ale && !anchored_transport)
    {
        theta_mesh_correction.emplace(d->mesh, "theta_dependent_mesh_volume_correction", false);
        for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
            theta_mesh_correction->set_owned_value(static_cast<LO>(f),
                momentum.carrier_fraction.local_value(static_cast<LO>(f)) * ale->face_mesh_fluxes()[f]);
        theta_mesh_correction->sync_ghosts();
    }
    double local_work = 0, local_roundoff = 0, local_work_magnitude = 0, local_raw_roundoff = 0;
    NativeSum local_liquid_volume, local_gas_volume;
    NativeSum local_eqmom_reservoir_energy;
    // A newly produced population can disappear again at the very next
    // pressure iterate. Latch the response across switches on every rank.
    auto* coupled = vented ? vented->coupled : nullptr;
    bool moving_sample = current.moving_sample;
    const bool predict = coupled && has_eqmom;
    if (coupled)
        coupled->predict = predict;
    if (coupled && has_eqmom && !coupled->screening)
    {
        bool produced = false;
        for (size_t c = 0; c < nc; ++c)
            for (size_t a = 0; a < np; ++a)
                produced |= source_stage_detail::number_packet(sources, c, a) > 0. ||
                            (eqmom_sources && eqmom_sources->cells[c][a] && eqmom_sources->cells[c][a]->births > 0.);
        if (d->maximum(double(produced)) > 0.)
            coupled->screening = 0.;
    }
    collective_detail::collective_local_validation(mesh, "Low-Mach EOS transport candidate",
        [&]
        {
            if (predict)
            {
                coupled->intervals.resize(nc);
                coupled->pressure_tolerance = d->options.volume_relative_tolerance / 64.;
                coupled->response.resize(nc * np);
                coupled->fixed_compliance.resize(nc);
            }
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
                    const double old_material =
                        std::accumulate(snapshot.volumes[c].begin(), snapshot.volumes[c].end(), 0.);
                    // Wadv = Wold - dt*div(J0) uses relative material flux. At
                    // the anchor, target - div(J0) is (Wfinal - Vnew)/dt.
                    const double storage = (old_material - volume) / dt;
                    if (anchored_transport)
                        momentum.target[c] += storage;
                    else
                        momentum.target[c] += storage + FVM::cell_flux_balance(mesh, *theta_mesh_correction, cell);
                }
                momentum.occupancy = std::max(momentum.occupancy, std::abs(thermal[c].volume - volume) / volume);
                if (vented)
                {
                    if (predict)
                    {
                        coupled->fixed_compliance[c] = momentum.volume_susceptibility[c];
                        const double p = trial.thermodynamic_pressure + trial.cells[c].mechanical_pressure;
                        auto& bounds = coupled->intervals[c];
                        bounds = {volume, -p, std::numeric_limits<double>::max()};
                        for (size_t a = 0; a < np; ++a)
                        {
                            const auto& phase = trial.cells[c].phases[a];
                            if (phase.temperature == 0.)
                                continue;
                            const auto domain = eqmom_native_detail::pressure_temperature_bounds(d->options, phase, a);
                            bounds.lower = std::max(bounds.lower, domain.minimum_pressure - p);
                            bounds.upper = std::min(bounds.upper, domain.maximum_pressure - p);
                        }
                    }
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
                        if (!predict)
                            continue;
                        // Nonsectional stocks remain in the recovered background.
                        // Source packets supply only the pressure predictor.
                        if (!d->options.eqmom_families[a])
                            continue;
                        const auto& phase = trial.cells[c].phases[a];
                        const auto& catalog = phase.thermodynamics->catalog();
                        const auto& species = catalog.species();
                        NativeSum source_mass;
                        for (size_t s = 0; s < species.size(); ++s)
                            source_mass += source_stage_detail::species_packet(sources, c, a, s) * species[s].molarMass;
                        const auto& guess = history.thermodynamic_guess.cells[c];
                        auto& response = coupled->response[c * np + a];
                        const double mass = phase_mass(phase);
                        const auto* receipt =
                            eqmom_sources && eqmom_sources->cells[c][a] ? &*eqmom_sources->cells[c][a] : nullptr;
                        const bool was_forming = response.forming;
                        coupled->support_changed |= response.occupied != (mass > 0.) ||
                                                    (response.source_mass > 0.) != (source_mass.value() > 0.) ||
                                                    (response.source_mass < 0.) != (source_mass.value() < 0.);
                        const double carrier =
                            history.thermodynamic_guess.thermodynamic_pressure + guess.mechanical_pressure;
                        {
                            const std::span<const vented_detail::SegmentTransfer> transfers =
                                receipt ? std::span(receipt->segment_transfers)
                                        : std::span<const vented_detail::SegmentTransfer>{};
                            const double p = receipt && receipt->births > 0.
                                                 ? guess.phases.at(eqmom_sources->dissolved_phase).absolute_pressure
                                                 : carrier;
                            response.sample_segments(std::move(thermal[c].gas_inventory[a]), transfers, p,
                                -thermal[c].derivative, receipt, catalog, coupled->screening.has_value());
                            auto& bounds = coupled->intervals[c];
                            const auto& stock = response.inventory;
                            bounds.lower = std::max(bounds.lower, stock.minimum_pressure - stock.pressure);
                            bounds.upper = std::min(bounds.upper, stock.maximum_pressure - stock.pressure);
                            response.occupied = mass > 0.;
                            response.source_mass = source_mass.value();
                        }
                        coupled->support_changed |= was_forming != response.forming;
                    }
                    if (predict)
                        momentum.volume_susceptibility[c] = vented_detail::gas_slope(
                            std::span(coupled->response).subspan(c * np, np), coupled->fixed_compliance[c], 0.);
                }
                local_work += thermal[c].work;
                local_work_magnitude += thermal[c].work_magnitude;
                local_roundoff += thermal[c].roundoff;
                double mass = 0;
                for (const auto& phase : trial.cells[c].phases)
                    mass += phase_mass(phase);
                d->rho.set_owned_value(cell, mass / volume);
                moving_sample |= eqmom_native_detail::recover_drift(d->options, trial.cells[c], volume);
                if (kinetic)
                    qbmm_native_law_detail::evaluate_kinetic_closure(d->options, mesh, trial.cells[c], volume,
                        thermal[c].volumes, qbmm_native_law_detail::kinetic_location(mesh, cell));
                qbmm_native_law_detail::validate_transport_gates(
                    d->options, trial.cells[c], last_transport.new_control_volumes[c], dt, thermal[c].volumes);
            }
            if (predict)
                coupled->stationary_contact = !moving_sample && unforced_stationary_contact(current, momentum);
        });

    update_viscosity(closure);
    // The conservation ledger consumes the transport scales only after
    // convergence. Reduce them alongside this corrector's EOS totals.
    const std::array local{current.local_caloric_transport, current.local_energy_transport, local_liquid_volume.value(),
        local_gas_volume.value(), local_work, local_eqmom_reservoir_energy.value(), local_work_magnitude,
        local_roundoff, local_raw_roundoff, double(momentum.has_counterflow), double(momentum.has_drift)};
    std::array<double, local.size()> global{};
    Teuchos::reduceAll(
        *mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, int(local.size()), local.data(), global.data());
    const auto [caloric, energy, liquid, gas, work, reservoir, magnitude, roundoff, raw, counterflow, drift] = global;
    prepare_directional_fields(momentum, counterflow != 0., drift != 0.);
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
        FVM::cell_gradient(d->mechanical_pressure, d->pressure_gradient, d->frame_pressure().gradient_cache());
    else
        FVM::cell_gradient(d->mechanical_pressure, BoundaryConditionMap{}, d->pressure_gradient,
            d->frame_pressure().gradient_cache(), FVM::CellGradientScheme::LeastSquares);
    d->pressure_gradient.sync_ghosts();
}

struct LowMachMixtureSolver::Implementation::LowMachPreview::MomentumForceViews
{
    VectorReadView pressure_gradient;
    DriftReadView drift_momentum;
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
    if (fields.drift_momentum.extent(0))
        for (const auto face : mesh.faces(cell))
        {
            CHECK_BOUNDS(face, 0, static_cast<std::ptrdiff_t>(mesh.num_faces()));
            const double oriented_dt = mesh.owner_cell(face) == cell ? -dt : dt;
            for (size_t axis = 0; axis < impulse.size(); ++axis)
                add_product(impulse[axis], fields.drift_momentum(face, axis), oriented_dt);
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
        wall_momentum->prepare_explicit_traction(d->u, d->mu, d->frame_pressure().gradient_cache(), wall_molecular_mu);
    struct
    {
        const MomentumState& momentum;
        std::optional<MomentumForceViews> views;
    } force_inputs{momentum, std::nullopt};
    auto* timing = height_timing_detail::current;
    linear_timing_detail::Scope linear_work(timing ? &timing->momentum : nullptr);
    // Physical walls use explicit corrections. Laminar slip-wall ALE
    // has already required zero viscosity. Both graphs include every
    // interior neighbor and the diagonal for either flux direction.
    const bool two_point = physical_walls || (ale && !d->turbulence);
    result.momentum_linear = d->momentum_driver.solve_components(d->momentum,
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
                    force_inputs.views.emplace(MomentumForceViews{
                        d->pressure_gradient.local_read_view(), drift ? drift->local_read_view() : DriftReadView{}});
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
        d->u, d->momentum_linear, wall_molecular_mu, wall_momentum && wall_momentum->has_deferred_diffusion(),
        two_point ? &d->momentum_graph : nullptr, mesh.topology().layout_generation(), true);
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
