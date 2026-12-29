/** @file LowMachPreviewTransport.cc
 * @brief Transport phase inventories and reconstruct canonical material volumes and receipts.
 */
#include "FVM/ALEControlVolumeState.hh"
#include "FVM/CellOperators.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/details/LowMachHeightTiming.hh"
#include "solvers/details/LowMachPreview.hh"
#include "solvers/details/LowMachQbmmLinearTransport.hh"
#include "solvers/details/LowMachSourceStage.hh"
#include "solvers/details/LowMachTransportConsistency.hh"
#include "solvers/details/LowMachVentedSurface.hh"
#include "utils/DEBUG_MACROS.h"
#include "utils/details/Binary64Arithmetic.hh"
#include <Teuchos_ArrayRCP.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting
{
using low_mach_detail::check;
using low_mach_detail::fractions;
using low_mach_detail::phase_mass;

LowMachMixtureSolver::Implementation::LowMachPreview::CorrectorState::CorrectorState(
    const LowMachPreview& preview, int iteration)
    : iteration(iteration), adv_volumes(preview.nc, std::vector<double>(preview.np)),
      transported_species(preview.use_multi_rhs_transport ? 0 : preview.ns), donor_mass_density(preview.np),
      material_face_fraction(preview.np), small_fraction_volume_flux(preview.np), drift(preview.np),
      phase_flux(preview.np), qbmm_face_flux(preview.np), before(preview.nc)
{
}

void LowMachMixtureSolver::Implementation::LowMachPreview::transport_material(CorrectorState& current)
{
    if (ale)
    {
        for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
            if (mesh.is_geometry_exterior_face(static_cast<LO>(f)))
                d->trial_flux.set_owned_value(static_cast<LO>(f), ale->face_mesh_fluxes()[f]);
        d->trial_flux.sync_ghosts();
    }

    if (explicit_family)
        transport_explicit_families(current);
    height_timing_detail::Timer eqmom_timer(&LowMachHeightTiming::eqmom_transport_seconds, has_eqmom);
    current.eqmom_faces = eqmom_native_detail::transport(d->options, d->eos, accepted, trial, d->trial_flux, dt, ale,
        eqmom_old_faces, snapshot.volumes, current.adv_volumes, result, current.local_energy_transport,
        current.moving_sample, vented);

    eqmom_timer.stop();
    prepare_phase_fluxes(current);
    if (use_multi_rhs_transport)
    {
        d->transport_unbound_carriers(accepted, trial, current.phase_flux, dt, current.iteration, result,
            current.species_slots, current.local_caloric_transport, current.local_energy_transport, ale,
            history.refine_fourier_transport, snapshot.carrier_densities);
    }
    for (size_t a = 0; a < np; ++a)
    {
        const bool qbmm_bound = d->is_qbmm_bound(a);
        if ((explicit_family && qbmm_bound) || eqmom_native_detail::bound(d->options, a))
            continue;
        if (qbmm_bound || !use_multi_rhs_transport)
        {
            if (qbmm_bound)
                current.qbmm_face_flux[a] =
                    d->transport_qbmm(accepted, trial, a, *current.phase_flux[a], dt, result, ale);
            else if (d->options.phase_roles[a].role == PhaseRole::DispersedGas)
                transport_population_number(current, a);
            std::optional<ScalarField> transported_energy_density;
            if (!qbmm_bound)
                transport_species_energy(current, a, transported_energy_density);
            accumulate_transport_scales(current, a, qbmm_bound, transported_energy_density);
        }
        recover_material_volume(current, a, qbmm_bound);
    }
}

void LowMachMixtureSolver::Implementation::LowMachPreview::transport_explicit_families(CorrectorState& current)
{
    using qbmm_linear_detail::TraceLimiter;
    const auto corrector = static_cast<size_t>(current.iteration);
    auto transported =
        linear ? qbmm_linear_detail::transport(d->mesh, d->options, accepted, history.thermodynamic_guess, trial,
                     d->trial_flux, snapshot.volumes, dt, corrector,
                     forced_explicit_family ? TraceLimiter::AllIncident : TraceLimiter::Outgoing, explicit_geometry)
               : qbmm_kinetic_detail::transport(d->mesh, d->options, accepted, history.thermodynamic_guess, trial,
                     d->trial_flux, snapshot.volumes, dt, corrector, explicit_geometry);
    current.qbmm_face_flux = std::move(transported.owned_flux);
    current.explicit_faces = std::move(transported.integrated_faces);
    current.adv_volumes = std::move(transported.advected_material_volumes);
    if (linear)
    {
        result.linear_substeps = transported.substeps;
        result.linear_stages = 2 * static_cast<std::uint64_t>(transported.substeps);
        result.maximum_linear_cfl = transported.maximum_cfl;
        result.maximum_linear_stage_residual = transported.maximum_stage_residual;
        result.maximum_linear_step_residual = transported.maximum_step_residual;
        result.linear_upstream_returned_packets = transported.upstream_returned_packets;
    }
    else
    {
        last_kinetic_law_receipts = std::move(transported.law_receipts);
        result.kinetic_substeps = transported.substeps;
        result.maximum_kinetic_cfl = transported.maximum_cfl;
    }
    result.maximum_species_transport_residual = transported.maximum_species_residual;
    result.maximum_population_transport_residual = transported.maximum_population_residual;
    result.maximum_shape_transport_residual = transported.maximum_shape_residual;
    result.maximum_energy_transport_residual = transported.maximum_energy_residual;
    current.local_caloric_transport = transported.local_caloric_transport_magnitude;
    current.local_energy_transport = transported.local_energy_transport_magnitude;
}

void LowMachMixtureSolver::Implementation::LowMachPreview::prepare_phase_fluxes(CorrectorState& current)
{
    for (size_t a = 0; a < np; ++a)
    {
        if ((explicit_family && d->is_qbmm_bound(a)) || eqmom_native_detail::bound(d->options, a))
            continue;
        // Every owned entry is assigned below. Exchange each field only
        // after its complete owned values are available.
        current.drift[a] = std::make_unique<VectorField>(d->mesh, "phase_drift", false);
        current.phase_flux[a] = std::make_unique<FaceField>(d->mesh, "phase_carrier_slip_flux", false);
        {
            auto drift = current.drift[a]->owned_write_view();
            for (size_t c = 0; c < nc; ++c)
                for (size_t axis = 0; axis < 3; ++axis)
                    drift(c, axis) = accepted.cells[c].drift_velocity[a].component(axis);
        }
        current.drift[a]->sync_ghosts();
        collective_detail::collective_local_validation(mesh, "Supplied phase-slip face velocities",
            [&]
            {
                const auto drift = current.drift[a]->local_read_view();
                const auto rates = d->trial_flux.local_read_view();
                auto phase_rates = current.phase_flux[a]->owned_write_view();
                for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
                {
                    const auto face = static_cast<LO>(f);
                    if (mesh.is_boundary_face(face))
                    {
                        // Impermeable moving wall: relative phase advection is exactly zero.
                        phase_rates(current.phase_flux[a]->owned_row(face), 0) = 0.;
                        continue;
                    }
                    const auto owner = mesh.owner_cell(face),
                               neighbor = mesh.opposite_or_periodic_neighbor_cell(face, owner);
                    Vector slip;
                    for (size_t axis = 0; axis < 3; ++axis)
                        slip.component(axis) = std::midpoint(drift(owner, axis), drift(neighbor, axis));
                    const double phi = rates(face, 0) - (ale ? ale->face_mesh_fluxes()[f] : 0.) +
                                       slip.dot(mesh.face_area_vector(face));
                    check(std::isfinite(phi), "Supplied phase-slip face flux is not representable.");
                    phase_rates(current.phase_flux[a]->owned_row(face), 0) = phi;
                }
            });
        current.phase_flux[a]->sync_ghosts();
    }
}

void LowMachMixtureSolver::Implementation::LowMachPreview::transport_population_number(
    CorrectorState& current, size_t a)
{
    collective_detail::collective_local_validation(mesh, "Population transport input",
        [&]
        {
            for (size_t c = 0; c < nc; ++c)
            {
                current.before[c] = *accepted.cells[c].phase_numbers[a];
                check(std::isfinite(current.before[c] /
                                    (ale ? ale->old_cell_volumes()[c] : mesh.cell_volume(static_cast<LO>(c)))),
                    "Population number concentration is not representable.");
            }
        });
    d->transport(current.before, *current.phase_flux[a], dt, current.after, result,
        transport_consistency_detail::Quantity::Population, ale);

    ScalarField number_concentration(d->mesh, "transported_population_number", false);
    FaceField number_flux(d->mesh, 0.0, "conservative_population_number_flux");
    collective_detail::collective_local_validation(mesh, "Transported population numbers",
        [&]
        {
            for (size_t c = 0; c < nc; ++c)
            {
                check(std::isfinite(current.after[c]) && current.after[c] >= 0,
                    "Population transport produced a negative/nonfinite number.");
                trial.cells[c].phase_numbers[a] = current.after[c];
                const double volume = ale ? ale->new_cell_volumes()[c] : mesh.cell_volume(static_cast<LO>(c));
                const double concentration = current.after[c] / volume;
                check(std::isfinite(concentration), "Transported population concentration is not representable.");
                number_concentration.set_owned_value(static_cast<LO>(c), concentration);
            }
        });
    number_concentration.sync_ghosts();
    collective_detail::collective_local_validation(mesh, "Canonical population number flux",
        [&]
        {
            for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
            {
                const LO face = static_cast<LO>(f);
                if (mesh.is_geometry_exterior_face(face))
                    continue;
                const double phi = current.phase_flux[a]->local_value(face);
                const LO owner = mesh.owner_cell(face),
                         donor = phi >= 0 ? owner : mesh.opposite_or_periodic_neighbor_cell(face, owner);
                const double flux = phi * number_concentration.local_value(donor);
                check(std::isfinite(flux), "Population number face flux overflow.");
                number_flux.set_owned_value(face, flux);
            }
        });
    number_flux.sync_ghosts();

    check_population_balance(current, a, number_flux);
}

void LowMachMixtureSolver::Implementation::LowMachPreview::check_population_balance(
    const CorrectorState& current, size_t a, const FaceField& number_flux)
{
    double local_number_error = 0;
    std::optional<LO> worst_number_cell;
    std::array<double, 3> worst_number_operands{};
    collective_detail::collective_local_validation(mesh, "Physical local population balance",
        [&]
        {
            for (size_t c = 0; c < nc; ++c)
            {
                const double rate = FVM::cell_flux_balance(mesh, number_flux, static_cast<LO>(c));
                const double flux = dt * rate;
                detail::CompensatedSum<double> residual;
                residual += current.after[c];
                residual += -current.before[c];
                detail::binary64::append_product(residual, dt, rate);
                const double error = source_stage_detail::normalized(residual.value(),
                    std::abs(current.after[c]) + std::abs(current.before[c]) + std::abs(flux),
                    d->options.conservation_relative_tolerance);
                if (error > local_number_error)
                {
                    local_number_error = error;
                    worst_number_cell = static_cast<LO>(c);
                    worst_number_operands = {current.before[c], current.after[c], flux};
                }
            }
        });
    const double count_error = d->maximum(local_number_error);
    result.maximum_population_transport_residual = std::max(result.maximum_population_transport_residual, count_error);
    if (count_error > 1)
    {
        std::ostringstream message;
        message.precision(17);
        message << "Population transport fails its physical local count-balance gate: normalized=" << count_error
                << ", local=" << local_number_error;
        if (worst_number_cell)
            message << ", geometry cell=" << mesh.cell_geometry_global_id(*worst_number_cell) << ", phase=" << a
                    << ", before=" << worst_number_operands[0] << ", after=" << worst_number_operands[1]
                    << ", integrated outgoing=" << worst_number_operands[2];
        throw std::runtime_error(message.str());
    }
}

void LowMachMixtureSolver::Implementation::LowMachPreview::transport_species_energy(
    CorrectorState& current, size_t a, std::optional<ScalarField>& transported_energy_density)
{
    for (size_t s = 0; s < ns; ++s)
    {
        for (size_t c = 0; c < nc; ++c)
            current.before[c] = accepted.cells[c].phases[a].moles[s];
        d->transport(current.before, *current.phase_flux[a], dt, current.after, result,
            transport_consistency_detail::Quantity::Species, ale);
        for (size_t c = 0; c < nc; ++c)
            trial.cells[c].phases[a].moles[s] = current.after[c];
        auto field = std::make_unique<ScalarField>(d->mesh, "transported_species_concentration", false);
        for (size_t c = 0; c < nc; ++c)
            field->set_owned_value(
                static_cast<LO>(c), trial.cells[c].phases[a].moles[s] / mesh.cell_volume(static_cast<LO>(c)));
        field->sync_ghosts();
        current.transported_species[s] = std::move(field);
    }
    for (size_t c = 0; c < nc; ++c)
        current.before[c] = accepted.cells[c].phases[a].internal_energy;
    d->transport(current.before, *current.phase_flux[a], dt, current.after, result,
        transport_consistency_detail::Quantity::Energy, ale);
    for (size_t c = 0; c < nc; ++c)
        trial.cells[c].phases[a].internal_energy = current.after[c];
    transported_energy_density.emplace(d->mesh, "transported_energy_operand", false);
}

void LowMachMixtureSolver::Implementation::LowMachPreview::accumulate_transport_scales(
    CorrectorState& current, size_t a, bool qbmm_bound, std::optional<ScalarField>& transported_energy_density)
{
    ScalarField caloric_carrier_density(d->mesh, "caloric_transport_characteristic", false);
    collective_detail::collective_local_validation(mesh, "Low-Mach caloric transport scales",
        [&]
        {
            for (size_t c = 0; c < nc; ++c)
            {
                const LO cell = static_cast<LO>(c);
                if (transported_energy_density)
                    transported_energy_density->set_owned_value(cell, current.after[c] / mesh.cell_volume(cell));
                const auto& old_phase = accepted.cells[c].phases[a];
                const double mass = phase_mass(old_phase);
                double caloric = 0;
                if (capillary)
                    caloric = snapshot.caloric_scales[c][a];
                else if (mass > 0)
                    caloric = mass * old_phase.temperature *
                              old_phase.thermodynamics
                                  ->evaluate(old_phase.temperature, old_phase.absolute_pressure, fractions(old_phase))
                                  .internal_energy_temperature;
                caloric_carrier_density.set_owned_value(
                    cell, caloric / (ale ? ale->old_cell_volumes()[c] : mesh.cell_volume(cell)));
            }
        });
    if (transported_energy_density)
        transported_energy_density->sync_ghosts();
    caloric_carrier_density.sync_ghosts();
    for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
    {
        const LO face = static_cast<LO>(f);
        if (mesh.is_boundary_face(face))
            continue;
        const double phi = current.phase_flux[a]->local_value(face);
        const LO owner = mesh.owner_cell(face);
        const LO donor = phi >= 0 ? owner : mesh.opposite_or_periodic_neighbor_cell(face, owner);
        const double energy_flux = qbmm_bound ? current.qbmm_face_flux[a][f].internal_energy_flux
                                              : phi * transported_energy_density->local_value(donor);
        current.local_energy_transport += dt * std::abs(energy_flux);
        current.local_caloric_transport += dt * std::abs(phi * caloric_carrier_density.local_value(donor));
    }
}

void LowMachMixtureSolver::Implementation::LowMachPreview::recover_material_volume(
    CorrectorState& current, size_t a, bool qbmm_bound)
{
    // Reconstruct material-volume packets from the same transported species and upwind trial EOS.
    // A separately advected passive volume label would introduce a CFL-squared occupancy defect.
    const bool capillary_family = qbmm_detail::active_capillary_family(d->options, a);
    ScalarField phase_trace(
        d->mesh, capillary_family ? "phase_capillary_donor_volume" : "phase_volume_trace_temperature", false);
    std::optional<ScalarField> phase_pressure;
    if (!capillary_family)
        phase_pressure.emplace(d->mesh, "phase_volume_trace_pressure", false);
    current.material_face_fraction[a] = std::make_unique<FaceField>(d->mesh, 0.0, "phase_material_face_fraction");
    FaceField material_volume_flux(d->mesh, 0.0, "phase_material_volume_flux");
    collective_detail::collective_local_validation(mesh, "Phase material EOS traces",
        [&]
        {
            const auto trace = phase_trace.owned_write_view();
            const auto pressures = phase_pressure ? std::optional{phase_pressure->owned_write_view()} : std::nullopt;
            for (size_t c = 0; c < nc; ++c)
            {
                const auto& guess_phase = history.thermodynamic_guess.cells[c].phases[a];
                const double pressure = history.thermodynamic_guess.thermodynamic_pressure +
                                        history.thermodynamic_guess.cells[c].mechanical_pressure;
                if (capillary_family)
                {
                    // The converged positive QBMM block owns all donor stocks.
                    trace(c, 0) = qbmm_capillary_detail::recover_donor_volume(
                        trial.cells[c], a, guess_phase.temperature, pressure, d->options);
                    continue;
                }
                double temperature = guess_phase.temperature;
                if (!(temperature > 0) && phase_mass(trial.cells[c].phases[a]) > 0)
                {
                    auto arriving = trial.cells[c].phases[a];
                    arriving.absolute_pressure = pressure;
                    temperature = recover_phase_temperatures(
                        std::vector{arriving}, arriving.internal_energy, PhaseThermalMode::SeparatePhaseTemperatures)
                                      .phases[0]
                                      .temperature;
                }
                trace(c, 0) = temperature;
                (*pressures)(c, 0) = pressure;
            }
        });
    phase_trace.sync_ghosts();
    if (phase_pressure)
        phase_pressure->sync_ghosts();

    assemble_material_flux(current, a, qbmm_bound, capillary_family, phase_trace, phase_pressure, material_volume_flux);
    // Momentum now needs only the frozen mass density for each unbound donor.
    if (!qbmm_bound && !use_multi_rhs_transport)
        for (auto& field : current.transported_species)
            field.reset();
    current.material_face_fraction[a]->sync_ghosts();
    material_volume_flux.sync_ghosts();
    collective_detail::collective_local_validation(mesh, "Phase transport stock/material-volume support",
        [&]
        {
            const auto volume_rates = material_volume_flux.local_read_view();
            for (size_t c = 0; c < nc; ++c)
            {
                current.adv_volumes[c][a] =
                    snapshot.volumes[c][a] -
                    dt * FVM::cell_flux_balance(mesh, material_volume_flux, volume_rates, static_cast<LO>(c));
                if (capillary_family)
                    check(std::isfinite(current.adv_volumes[c][a]) && current.adv_volumes[c][a] >= 0,
                        "Native capillary transport left an inadmissible work volume.");
                const auto& transported = trial.cells[c].phases[a];
                check(
                    phase_mass(transported) > 0 || (transported.internal_energy == 0 && current.adv_volumes[c][a] == 0),
                    "Locally empty phase has inconsistent canonical transport energy/volume packets.");
            }
        });
}

void LowMachMixtureSolver::Implementation::LowMachPreview::assemble_material_flux(CorrectorState& current, size_t a,
    bool qbmm_bound, bool capillary_family, const ScalarField& phase_trace,
    const std::optional<ScalarField>& phase_pressure, FaceField& material_volume_flux)
{
    collective_detail::collective_local_validation(mesh, "Canonical phase material-volume packets",
        [&]
        {
            if (mesh.num_owned_faces() == 0)
                return;
            const auto trace = phase_trace.local_read_view();
            const auto pressures = phase_pressure ? std::optional{phase_pressure->local_read_view()} : std::nullopt;
            const auto phase_rates = current.phase_flux[a]->local_read_view();
            auto& fraction_field = *current.material_face_fraction[a];
            const auto face_fractions = fraction_field.owned_write_view();
            const auto volume_rates = material_volume_flux.owned_write_view();
            std::vector<double> x(ns);
            const auto& species = d->eos[a]->catalog().species();
            // During one phase sweep every outgoing face of a donor uses
            // the same synchronized composition, temperature and pressure.
            std::vector<Teuchos::ArrayRCP<const double>> concentrations;
            if (!capillary_family)
            {
                concentrations.reserve(ns);
                for (size_t s = 0; s < ns; ++s)
                {
                    if (qbmm_bound)
                        concentrations.push_back(d->qbmm_block_workspaces[a].conc_overlap->getData(s));
                    else if (use_multi_rhs_transport)
                    {
                        const auto& slot = current.species_slots[a * ns + s];
                        concentrations.push_back(
                            d->transport_workspaces[slot.group_index].conc_overlap->getData(slot.column_index));
                    }
                    else
                        concentrations.push_back(current.transported_species[s]->overlap_data().getData(0));
                }
            }
            std::vector<std::optional<double>> densities(capillary_family ? 0 : mesh.num_local_cells());
            // Bound families deliver their own mass packets to momentum.
            std::vector<double> qbmm_mass_density;
            auto& transported = qbmm_bound ? qbmm_mass_density : current.donor_mass_density[a];
            transported.resize(densities.size());
            const auto evaluate = [&](LO donor)
            {
                double amount = 0;
                NativeSum transported_mass_density;
                for (size_t s = 0; s < ns; ++s)
                {
                    x[s] = concentrations[s][donor];
                    amount += x[s];
                    transported_mass_density += x[s] * species[s].molarMass;
                }
                transported[donor] = transported_mass_density.value();
                if (amount == 0)
                    return 0.; // An evaluated EOS density must be positive.
                if (!std::isfinite(amount))
                {
                    const double scale = *std::max_element(x.begin(), x.end());
                    for (double& value : x)
                        value /= scale;
                    amount = std::accumulate(x.begin(), x.end(), 0.);
                }
                for (double& value : x)
                    value /= amount;
                const auto point = d->eos[a]->evaluate(trace(donor, 0), (*pressures)(donor, 0), x);
                return point.density;
            };
            for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
            {
                const LO face = static_cast<LO>(f);
                const bool wall = mesh.is_boundary_face(face);
                if (wall && !ale)
                    continue;
                const double phi = phase_rates(face, 0);
                const LO owner = mesh.owner_cell(face);
                // A moving wall retains its owner's fraction for the absolute pressure
                // projection. The relative phase flux at that wall is already zero.
                const LO donor = wall || phi >= 0 ? owner : mesh.opposite_or_periodic_neighbor_cell(face, owner);
                double fraction, volume_flux;
                if (capillary_family)
                {
                    CHECK_BOUNDS(donor, 0, static_cast<std::ptrdiff_t>(trace.extent(0)));
                    const double volume = trace(donor, 0);
                    const double cell_volume = trial_volume(donor);
                    fraction = volume / cell_volume;
                    volume_flux = std::isnormal(fraction) ? phi * fraction : (phi * volume) / cell_volume;
                }
                else
                {
                    auto& cached = densities.at(donor);
                    if (!cached)
                        cached = evaluate(donor);
                    const double mass_density = transported[donor], density = *cached;
                    if (density == 0.)
                        continue;
                    fraction = mass_density / density;
                    // The direct flux can be representable when the fraction rounds to zero.
                    volume_flux = std::isnormal(fraction) ? phi * fraction : (phi * mass_density) / density;
                }
                check(std::isfinite(fraction) && fraction >= 0 && std::isfinite(volume_flux),
                    "Phase material-volume packet is not representable.");
                face_fractions(fraction_field.owned_row(face), 0) = fraction;
                volume_rates(material_volume_flux.owned_row(face), 0) = volume_flux;
                if (!std::isnormal(fraction) && volume_flux != 0)
                {
                    auto& rates = current.small_fraction_volume_flux[a];
                    if (rates.empty())
                        rates.resize(mesh.num_owned_faces());
                    rates[f] = volume_flux;
                }
                if (qbmm_bound)
                    current.qbmm_face_flux[a][f].material_volume_flux = volume_flux;
            }
        });
}

void LowMachMixtureSolver::Implementation::LowMachPreview::capture_transport(CorrectorState& current)
{
    stage.corrector = static_cast<size_t>(current.iteration);
    collective_detail::collective_local_validation(mesh, "Immutable transport snapshot",
        [&]
        {
            for (const auto& cell : trial.cells)
                source_stage_detail::validate_phase_numbers(cell, d->options.phase_roles);
            last_transport = {};
            last_transport.cells.resize(nc);
            caloric_energy_target.resize(nc);
            last_transport.old_control_volumes.resize(nc);
            last_transport.new_control_volumes.resize(nc);
            last_transport.accepted_revision = accepted.revision;
            last_transport.accepted_generation = d->trial_nonce;
            last_transport.old_geometry_epoch = ale ? ale->old_geometry_epoch() : d->epoch;
            last_transport.new_geometry_epoch = ale ? ale->new_geometry_epoch() : d->epoch;
            last_transport.schema_fingerprint = d->eos.front()->catalog().fingerprint();
            last_transport.qbmm_families = accepted.qbmm_families;
            last_transport.accepted_time = accepted.time;
            last_transport.time_step = dt;
            last_transport.stage = stage;

            capture_face_receipts(current);
            for (size_t c = 0; c < nc; ++c)
            {
                last_transport.old_control_volumes[c] =
                    ale ? ale->old_cell_volumes()[c] : mesh.cell_volume(static_cast<LO>(c));
                last_transport.new_control_volumes[c] =
                    ale ? ale->new_cell_volumes()[c] : last_transport.old_control_volumes[c];
                last_transport.cells[c].phases.resize(np);
                caloric_energy_target[c].resize(np);
                for (size_t a = 0; a < np; ++a)
                {
                    auto& inventory = last_transport.cells[c].phases[a];
                    inventory.moles = trial.cells[c].phases[a].moles;
                    inventory.internal_energy = trial.cells[c].phases[a].internal_energy;
                    caloric_energy_target[c][a] = inventory.internal_energy;
                    inventory.advected_material_volume = current.adv_volumes[c][a];
                    inventory.population_number = trial.cells[c].phase_numbers[a];
                    if (!qbmm_families.empty())
                        inventory.qbmm_shape = trial.cells[c].qbmm_shape[a];
                    if (has_eqmom)
                        inventory.eqmom_shape = trial.cells[c].eqmom_shape[a];
                }
            }
        });
}

void LowMachMixtureSolver::Implementation::LowMachPreview::capture_face_receipts(CorrectorState& current)
{
    const auto rates = d->trial_flux.local_read_view();
    using FaceView = decltype(d->trial_flux.local_read_view());
    std::vector<FaceView> phase_rates(np), fractions(np);
    for (size_t a = 0; a < np; ++a)
        if (current.phase_flux[a])
        {
            phase_rates[a] = current.phase_flux[a]->local_read_view();
            fractions[a] = current.material_face_fraction[a]->local_read_view();
        }
    last_phase_transport.assign(mesh.num_owned_faces(), {});
    for (size_t f = 0; f < last_phase_transport.size(); ++f)
    {
        auto& packet = last_phase_transport[f];
        packet.carrier_volume_flux = rates(f, 0);
        packet.phase_volume_flux.resize(np);
        packet.material_fraction.resize(np);
        packet.mesh_volume_flux = ale ? ale->face_mesh_fluxes()[f] : 0.;
        packet.relative_phase_volume_flux.resize(np);
        if (!qbmm_families.empty())
            packet.qbmm_flux.resize(np);
        if (has_eqmom)
            packet.eqmom_flux.resize(np);
        check(std::isfinite(packet.carrier_volume_flux), "Nonfinite stage carrier flux receipt.");
        for (size_t a = 0; a < np; ++a)
        {
            if (eqmom_native_detail::bound(d->options, a))
            {
                packet.eqmom_flux[a] = std::move(current.eqmom_faces[a][f]);
                packet.material_fraction[a] = packet.eqmom_flux[a]->theta;
                continue;
            }
            if (!qbmm_families.empty() && qbmm_families[a])
                packet.qbmm_flux[a] = current.qbmm_face_flux[a][f];
            if (explicit_family && qbmm_families[a])
            {
                check(packet.qbmm_flux[a]->kinetic.has_value(),
                    "Explicit QBMM requires a directional packet on each owned face.");
                packet.material_fraction[a] = packet.qbmm_flux[a]->kinetic->theta;
                // Explicit-family transfers are represented by their directional packets.
                continue;
            }
            packet.relative_phase_volume_flux[a] = phase_rates[a](f, 0);
            packet.phase_volume_flux[a] = packet.relative_phase_volume_flux[a] + packet.mesh_volume_flux;
            packet.material_fraction[a] = fractions[a](f, 0);
            check(std::isfinite(packet.phase_volume_flux[a]) && std::isfinite(packet.material_fraction[a]) &&
                      packet.material_fraction[a] >= 0,
                "Invalid exact phase-face transport receipt.");
        }
    }
}
} // namespace SimpleFluid::Reacting
