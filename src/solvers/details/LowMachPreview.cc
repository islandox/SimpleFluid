/** @file LowMachPreview.cc
 * @brief Own one preview transaction, order correctors and retain the final trial or roll back.
 */
#include "solvers/details/LowMachPreview.hh"
#include "FVM/ALEControlVolumeState.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/details/LinearSolverOptionAgreement.hh"
#include "solvers/details/LowMachConservation.hh"
#include "solvers/details/LowMachEqmomNativeThermal.hh"
#include "solvers/details/LowMachHeightTiming.hh"
#include "solvers/details/LowMachHydrostatic.hh"
#include "solvers/details/LowMachPressureClosure.hh"
#include "solvers/details/LowMachQbmmLawInputs.hh"
#include "solvers/details/LowMachSourceStage.hh"
#include "solvers/details/LowMachTurbulence.hh"
#include "solvers/details/LowMachVentedSurface.hh"
#include "solvers/details/LowMachVesselThermal.hh"
#include "utils/details/FloatingPointMode.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting
{
using low_mach_detail::acceleration_components;
using low_mach_detail::axial_column;
using low_mach_detail::check;
using low_mach_detail::fractions;
using low_mach_detail::phase_mass;

std::optional<LowMachMixtureSolver::Trial> LowMachMixtureSolver::preview_impl(double dt,
    const std::vector<CellSources>& fixed_sources, std::shared_ptr<const SourceStageProvider> provider,
    const ControllerLease* controller, const FVM::ALEControlVolumeState* ale, bool coherent_qbmm,
    const qbmm_linear_detail::PlanarTransportGeometry* explicit_geometry,
    std::span<const eqmom_transport_detail::EqmomPlanarFaceGeometry> eqmom_old_faces,
    const vented_detail::Boundary* vented, vessel_thermal_detail::Transaction* vessel_thermal)
{
    Implementation::LowMachPreview preview(*this, dt, fixed_sources, std::move(provider), controller, ale,
        coherent_qbmm, explicit_geometry, eqmom_old_faces, vented, vessel_thermal);
    return preview.run();
}

LowMachMixtureSolver::Implementation::LowMachPreview::LowMachPreview(LowMachMixtureSolver& solver, double dt,
    const std::vector<CellSources>& fixed_sources, std::shared_ptr<const SourceStageProvider> provider,
    const ControllerLease* controller, const FVM::ALEControlVolumeState* ale, bool coherent_qbmm,
    const qbmm_linear_detail::PlanarTransportGeometry* explicit_geometry,
    std::span<const eqmom_transport_detail::EqmomPlanarFaceGeometry> eqmom_old_faces,
    const vented_detail::Boundary* vented, vessel_thermal_detail::Transaction* vessel_thermal)
    : solver(solver), d(solver.d.get()), dt(dt), fixed_sources(fixed_sources), provider(std::move(provider)),
      controller(controller), ale(ale), coherent_qbmm(coherent_qbmm), explicit_geometry(explicit_geometry),
      eqmom_old_faces(eqmom_old_faces), vented(vented), vessel_thermal(vessel_thermal)
{
}

auto LowMachMixtureSolver::Implementation::LowMachPreview::run() -> std::optional<Trial>
{
    std::optional<Mesh::MultiRegion::ExecutionView> geometry;
    if (const auto* composite = std::get_if<Mesh::MultiRegionPtr>(&mesh.variant()))
        collective_detail::collective_local_validation(
            mesh, "Low-Mach composite execution geometry", [&] { geometry.emplace(composite->get()); });
    validate_inputs();
    prepare_source_stage();
    try
    {
        prepare_accepted_state();
        for (int iteration = 0;; ++iteration)
        {
            const auto outcome = correct(iteration);
            if (outcome == Outcome::Converged)
            {
                verify_conservation();
                return finish_preview();
            }
            if (outcome == Outcome::Restage)
            {
                // Keep only numerical guesses. No Trial, receiver, turbulence update
                // or converged vessel receipt can be built from a provisional iterate.
                collective_detail::collective_local_validation(
                    mesh, "Coupled height iterate", [&] { capture_height_seed(std::move(trial.cells)); });
                break;
            }
        }
    }
    catch (...)
    {
        rollback();
        throw;
    }
    // Finish rollback before asking the controller to move the mesh.
    rollback();
    return std::nullopt;
}

void LowMachMixtureSolver::Implementation::LowMachPreview::validate_inputs()
{
    solver.require_controller(controller);
    const std::array controls{dt, double(ale != nullptr), double(has_qbmm && coherent_qbmm)};
    if (!collective_detail::uniform_controls(*mesh.owned_cell_map()->getComm(), controls))
    {
        collective_detail::require_uniform_value(mesh, dt, "Low-Mach mixture timestep");
        collective_detail::require_uniform_value(mesh, int(ale != nullptr), "Low-Mach ALE transport selection");
        if (has_qbmm)
            collective_detail::require_uniform_value(mesh, int(coherent_qbmm), "Native QBMM source authority");
    }
    if (ale)
        ale->validate(mesh, dt);
    else
    {
        viscous_momentum_detail::validate_fixed(mesh, d->options);
        if (has_eqmom)
            eqmom_native_detail::validate_geometry(mesh, false);
    }
    collective_detail::collective_local_validation(mesh, "Low-Mach mixture step inputs",
        [&]
        {
            qbmm_detail::validate_capability(d->options, mesh, ale != nullptr, force);
            check(bool(explicit_geometry) == (ale && explicit_family),
                "Moving explicit QBMM requires accepted and trial geometry for its stages.");
            check(!forced_explicit_family || (coherent_qbmm && d->active_qbmm_controller),
                "Explicit QBMM body acceleration requires the matching reacting controller.");
            check((!coherent_qbmm && !balanced_planar) || acceleration_components(force) == d->active_body_acceleration,
                "QBMM source provider body acceleration differs from its reacting controller.");
            check(!d->explicit_family_force_recorded || force == d->diagnostics.body_acceleration_m_per_s2,
                "Explicit QBMM preview requires the accepted body acceleration configuration.");
            check(!coherent_qbmm || (has_qbmm && controller && controller->reacting_source_authority && provider),
                "Coherent QBMM sources require the reacting controller and an immutable source provider.");
            check(!d->options.qbmm_bulk_gas_pool || coherent_qbmm,
                "QBMM BulkGas conversion advancement requires its reacting controller.");
            check(!has_qbmm || !provider || coherent_qbmm,
                "Native QBMM source providers require the coherent reacting controller.");
            check(!has_qbmm || ale || !d->accepted_planar_motion,
                "Accepted moving QBMM state requires a planar preview with live motion authority.");
            check(d->preview_sequence != std::numeric_limits<std::uint64_t>::max(),
                "Low-Mach preview identity exhausted.");
            check(!d->requires_matching_qbmm_controller() ||
                      ((coherent_qbmm || balanced_planar) && d->active_qbmm_controller &&
                          d->active_qbmm_controller == d->accepted_qbmm_controller),
                "Accepted QBMM provenance requires its matching reacting controller before advancement.");
            sources = fixed_sources;
            check(d->initialized && d->epoch == mesh_geometry_epoch(mesh) && std::isfinite(dt) && dt > 0,
                "Low-Mach step requires initialized current geometry and a positive timestep.");
            check(d->accepted.revision != std::numeric_limits<std::uint64_t>::max() &&
                      std::isfinite(d->accepted.time + dt) && d->accepted.time + dt > d->accepted.time,
                "Low-Mach next clock/revision cannot be represented without overflow or lost advancement.");
            check(sources.empty() || sources.size() == mesh.num_owned_cells(), "Low-Mach source map differs.");
            source_stage_detail::validate_number_packets(sources, mesh.num_owned_cells(), d->options.phase_roles);
            for (const auto& source : sources)
            {
                check((source.species_moles.empty() || source.species_moles.size() == d->eos.size()) &&
                          (source.internal_energy.empty() || source.internal_energy.size() == d->eos.size()),
                    "Low-Mach source phase topology differs.");
                for (const auto& species : source.species_moles)
                {
                    check(species.size() == d->eos.front()->catalog().species().size(),
                        "Low-Mach source species topology differs.");
                    for (double value : species)
                        check(std::isfinite(value), "Nonfinite integrated species source.");
                }
                for (double value : source.internal_energy)
                    check(std::isfinite(value), "Nonfinite phase energy source.");
                for (size_t component = 0; component < 3; ++component)
                    check(
                        std::isfinite(source.momentum.component(component)), "Nonfinite integrated physical momentum.");
            }
            qbmm_detail::validate_sources(d->options, sources);
            // Check the actual interval inputs before transport imports or source callbacks.
            // Initialization and restore have no trial duration and only validate physical state and schema.
            for (size_t c = 0; c < d->accepted.cells.size(); ++c)
            {
                qbmm_native_law_detail::validate_drift(d->accepted.cells[c]);
                const double volume = ale ? ale->old_cell_volumes()[c] : mesh.cell_volume(static_cast<LO>(c));
                qbmm_native_law_detail::validate_transport_gates(d->options, d->accepted.cells[c], volume, dt);
            }
            // A user functor copy can throw even on an empty owner. Take a fresh
            // copy for each frame before provider agreement or field changes.
            source_options.emplace(d->options);
            if (!snapshot.generation)
            {
                snapshot.state = d->accepted;
                snapshot.generation = d->trial_nonce;
            }
            else
                check(*snapshot.generation == d->trial_nonce && accepted.revision == d->accepted.revision &&
                          accepted.time == d->accepted.time,
                    "Accepted low-Mach inventory changed during a height search.");
        });
    collective_detail::require_uniform_value(mesh, int(bool(provider)), "Collective source-stage selection");
}

void LowMachMixtureSolver::Implementation::LowMachPreview::prepare_source_stage()
{
    // Distinguish coexisting previews even if their clocks and revisions coincide.
    preview_id = ++d->preview_sequence;

    maximum_source_evaluations = d->options.maximum_correctors;
    if (provider)
    {
        collective_detail::collective_local_validation(mesh, "Immutable source-stage metadata",
            [&]
            {
                check(!provider->identity.empty() &&
                          provider->identity.size() <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
                          provider->revision > 0 &&
                          provider->schema_fingerprint == d->eos.front()->catalog().fingerprint() &&
                          bool(provider->evaluate) && d->options.maximum_correctors >= 2 &&
                          std::isfinite(provider->relative_tolerance) && provider->relative_tolerance >= 0 &&
                          (provider->maximum_evaluations == 0 || provider->maximum_evaluations >= 2),
                    "Source-stage identity/revision/schema/callback or corrector budget is invalid.");
                check(d->source_invocation != std::numeric_limits<std::uint64_t>::max(),
                    "Source invocation identity exhausted.");
            });
        // Keep identifiers in their native precision. The body force and
        // relative gate have already passed the local finiteness checks.
        const auto& comm = *mesh.owned_cell_map()->getComm();
        const auto acceleration = provider->body_acceleration.value_or(Vector{});
        const std::array<std::uint64_t, 6> metadata{provider->identity.size(), provider->revision,
            provider->schema_fingerprint, static_cast<std::uint64_t>(provider->maximum_evaluations),
            provider->body_acceleration.has_value(), d->source_invocation};
        const std::array controls{provider->relative_tolerance, acceleration.x, acceleration.y, acceleration.z};
        if (!collective_detail::uniform_controls(comm, metadata) ||
            !collective_detail::uniform_controls(comm, controls))
        {
            // All ranks take this path together. Retain the field-specific diagnostics.
            collective_detail::require_uniform_value(mesh, provider->identity.size(), "Source identity length");
            collective_detail::require_uniform_value(mesh, provider->revision, "Source provider revision");
            collective_detail::require_uniform_value(mesh, provider->schema_fingerprint, "Source provider schema");
            collective_detail::require_uniform_value(
                mesh, provider->relative_tolerance, "Source provider relative gate");
            collective_detail::require_uniform_value(
                mesh, provider->maximum_evaluations, "Source provider evaluation limit");
            collective_detail::require_uniform_value(
                mesh, int(provider->body_acceleration.has_value()), "Source provider body-acceleration presence");
            if (provider->body_acceleration)
                for (size_t axis = 0; axis < 3; ++axis)
                    collective_detail::require_uniform_value(
                        mesh, provider->body_acceleration->component(axis), "Source provider body acceleration");
            collective_detail::require_uniform_value(mesh, d->source_invocation, "Source invocation generation");
        }
        if (provider->relative_tolerance > 0)
            source_options->source_relative_tolerance = provider->relative_tolerance;
        if (provider->maximum_evaluations > 0)
            maximum_source_evaluations = std::min(maximum_source_evaluations, provider->maximum_evaluations);
        auto& identity = stage.provider_identity;
        collective_detail::collective_local_validation(
            mesh, "Source identity preparation", [&] { identity = provider->identity; });
        Teuchos::broadcast(comm, 0, static_cast<int>(identity.size()), identity.data());
        collective_detail::collective_local_validation(mesh, "Source identity text",
            [&] { check(identity == provider->identity, "Source provider identity differs across ranks."); });
        stage.provider_revision = provider->revision;
        // Receipt identity allocation is private. It NEVER changes the accepted
        // trial nonce, so previous same-generation Trials remain committable.
        stage.invocation = ++d->source_invocation;
    }
}

void LowMachMixtureSolver::Implementation::LowMachPreview::capture_height_seed(std::vector<CellState> cells)
{
    auto& seed = vented->heights->latest.emplace();
    seed.pressure = trial.thermodynamic_pressure;
    seed.cells = std::move(cells);
    seed.resolution = history.temperature_resolution.take_recovered();
    seed.capture_faces(mesh, d->u, d->trial_flux, ale->face_mesh_fluxes());
    if (vented->coupled && d->turbulence)
        d->turbulence->copy_lagged_conductivity(seed.lagged_conductivity);
}

void LowMachMixtureSolver::Implementation::LowMachPreview::prepare_accepted_state()
{
    column_axis =
        (kinetic || forced_pool || (balanced_planar && !linear) || forced_fixed_capillary || balanced_fixed_walls) &&
                force
            ? axial_column(mesh, *force)
            : std::nullopt;

    history.rounded_hydrostatic_rest = column_axis.has_value();
    nc = accepted.cells.size();
    np = d->eos.size();
    ns = d->eos.front()->catalog().species().size();
    if (physical_walls)
        wall_momentum.emplace(d->mesh, d->options.wall_momentum, ale, d->composite_skew);
    auto* heights = vented ? vented->heights : nullptr;
    const bool warm = heights && heights->latest &&
                      heights->prepare(mesh, d->options, accepted, *vented, *ale, dt, force.value_or(Vector{}));
    if (!warm)
    {
        d->publish_fields(accepted, false, ale ? ale->old_cell_volumes() : std::span<const double>{});
        d->old_rho.owned_data().assign(d->rho.owned_data());
        d->old_rho.overlap_data().assign(d->rho.overlap_data());
        d->trial_flux.owned_data().assign(d->flux.owned_data());
        // ALE supplies the exterior sweep and imports all rates before use.
        if (!ale)
            d->trial_flux.overlap_data().assign(d->flux.overlap_data());
    }
    d->old_u.owned_data().assign(d->published_u.owned_data());
    d->old_u.overlap_data().assign(d->published_u.overlap_data());
    if (!warm && vented && vented->coupled)
        vented->coupled->reset_pressure_response();
    prepare_accepted_caloric_state(warm);
    std::vector<double> conductivity_guess;
    if (warm)
    {
        d->old_rho.sync_ghosts();
        auto& prior = *heights->latest;
        history.temperature_resolution.seed_guess(std::move(prior.resolution));
        conductivity_guess = std::move(prior.lagged_conductivity);
        // Only the nonlinear iterate changes. Old density, velocity, EOS volumes and inventories
        // are frozen above. Transport still starts with trial = accepted on every corrector.
        d->publish_fields(history.thermodynamic_guess, false, ale->new_cell_volumes());
        for (size_t f = 0; f < prior.faces.size(); ++f)
            if (!mesh.is_geometry_exterior_face(static_cast<LO>(f)))
                d->trial_flux.set_owned_value(static_cast<LO>(f), prior.faces[f].flux);
        // transport_material overwrites exterior faces from this sweep and synchronizes every rank.
        if (auto* timing = height_timing_detail::current)
            timing->warm_started = true;
    }
    if (heights)
        heights->latest.reset();
    if (vessel_thermal)
    {
        vessel_thermal->begin_flow_preview(mesh, d->options, accepted);
        wall_recipient = vessel_thermal->recipient_phase();
    }
    if (d->turbulence)
        d->turbulence->begin_preview(d->options, accepted, ale, vented, conductivity_guess);
}

void LowMachMixtureSolver::Implementation::LowMachPreview::prepare_accepted_caloric_state(bool warm)
{
    collective_detail::collective_local_validation(mesh, "Accepted low-Mach caloric state",
        [&]
        {
            if (warm)
            {
                // The seed replaces all working cell fields and interior
                // face rates. Prepare only the old density here, before
                // the collective check that precedes its import.
                const auto density = d->old_rho.owned_write_view();
                for (size_t c = 0; c < nc; ++c)
                {
                    double mass = 0.;
                    for (const auto& phase : accepted.cells[c].phases)
                        mass += phase_mass(phase);
                    density(c, 0) = mass / ale->old_cell_volumes()[c];
                }
                auto& prior = *vented->heights->latest;
                history.thermodynamic_guess = {.cells = std::move(prior.cells),
                    .thermodynamic_pressure = prior.pressure,
                    .time = accepted.time,
                    .revision = accepted.revision,
                    .qbmm_families = accepted.qbmm_families};
            }
            else
                history.thermodynamic_guess = accepted;
            wall_energy.resize(vessel_thermal ? nc : 0, 0.0);
            turb_energy.resize(d->turbulence ? nc : 0, 0.0);
            turb_recipient.resize(d->turbulence ? nc : 0, 0);
            last_trial_volumes.resize(d->turbulence ? nc : 0);
            last_trial_molecular_mu.resize(d->turbulence ? nc : 0, 0.0);
            last_eqmom_source_energy.resize(sectional_thermal ? nc : 0);
            if (use_multi_rhs_transport)
            {
                // A different target height changes the new volumes only.
                // Recheck the actual denominators before borrowing any halo.
                const auto volumes = ale ? ale->old_cell_volumes() : std::span<const double>{};
                const auto layout = mesh.topology().layout_generation();
                if (snapshot.carrier_layout != layout || !std::ranges::equal(snapshot.carrier_control_volumes, volumes))
                {
                    snapshot.carrier_densities.clear();
                    snapshot.carrier_control_volumes.assign(volumes.begin(), volumes.end());
                    snapshot.carrier_layout = layout;
                }
                snapshot.carrier_densities.resize(np);
            }
            if (capillary || sectional_thermal)
                new_caloric_scales.resize(nc);

            // Material volumes are EOS volumes of the original accepted inventory.
            // Only pressure recovery seeds are mutable during a height trial.
            bool reusable = &snapshot != &local_snapshot && SimpleFluid::detail::floating_point_mode() == FE_TONEAREST;
            if (reusable && snapshot.reusable_sample)
            {
                if (capillary)
                    capillary_seeds = snapshot.capillary_seeds;
                return;
            }
            snapshot.reusable_sample = false;
            snapshot.volumes.resize(nc);
            if (capillary || sectional_thermal)
                snapshot.caloric_scales.assign(nc, std::vector<double>(np));
            if (capillary)
                capillary_seeds.assign(nc, std::vector<qbmm_capillary_detail::PressureSeeds>(np));
            for (size_t c = 0; c < nc; ++c)
            {
                snapshot.volumes[c].assign(np, 0.);
                for (size_t a = 0; a < np; ++a)
                {
                    const auto& phase = accepted.cells[c].phases[a];
                    if (sectional_thermal)
                    {
                        const auto physical =
                            eqmom_native_detail::sample_accepted_phase(accepted.cells[c], d->options, a);
                        snapshot.volumes[c][a] = physical.volume;
                        snapshot.caloric_scales[c][a] = physical.caloric_scale;
                    }
                    else if (capillary)
                    {
                        auto prepared = qbmm_capillary_detail::phase_data(
                            accepted.cells[c], d->options, a, phase.absolute_pressure, {});
                        const auto physical = qbmm_capillary_detail::sample_phase(
                            accepted.cells[c], d->options, a, phase.absolute_pressure, phase.temperature, prepared);
                        snapshot.volumes[c][a] = physical.volume;
                        snapshot.caloric_scales[c][a] = std::abs(phase.temperature * physical.energy_T);
                        capillary_seeds[c][a] = physical.seeds;
                    }
                    else if (const double mass = phase_mass(phase); mass > 0)
                    {
                        const auto point = phase.thermodynamics->evaluate(
                            phase.temperature, phase.absolute_pressure, fractions(phase));
                        snapshot.volumes[c][a] = mass / point.density;
                    }
                    // A supplied property law can change the rounding mode.
                    reusable = reusable && SimpleFluid::detail::floating_point_mode() == FE_TONEAREST;
                }
            }
            if (reusable && capillary)
                snapshot.capillary_seeds = capillary_seeds;
            snapshot.reusable_sample = reusable;
        });
}

double LowMachMixtureSolver::Implementation::LowMachPreview::trial_volume(LO cell) const
{
    return ale ? ale->new_cell_volumes()[cell] : mesh.cell_volume(cell);
}

auto LowMachMixtureSolver::Implementation::LowMachPreview::correct(int iteration) -> Outcome
{
    using height_timing_detail::Timer;
    Timer corrector_timer(&LowMachHeightTiming::corrector_seconds);
    std::optional<CorrectorState> storage;
    collective_detail::collective_local_validation(mesh, "Low-Mach corrector snapshot",
        [&]
        {
            if (provider && iteration > 0)
            {
                // Keep one predecessor for both source and conditioned comparisons.
                // Converged and discarded heights never need a second receipt.
                history.previous_transport = std::move(last_transport);
                history.previous_sources = std::move(sources);
                if (!d->options.qbmm_bulk_gas_pool)
                    history.previous_events = std::move(gross_events);
                if (eqmom_sources)
                {
                    history.previous_gross_event_masses = eqmom_sources->gross_event_masses;
                    eqmom_sources.reset();
                }
                if (thermal_batch)
                    history.previous_thermal_evaluations = std::move(last_thermal_evaluations);
            }
            trial = accepted;
            storage.emplace(*this, iteration);
        });
    auto& current = *storage;
    if (vented)
        vented_detail::anchor_pressure(mesh, *vented, d->rho, d->mechanical_pressure, force.value_or(Vector{}));
    result = {};
    local_reynolds_impulse = {};
    local_reynolds_scale = 0.0;
    result.family_transport = d->options.qbmm_model.family_transport;
    result.body_acceleration_m_per_s2 = provider ? provider->body_acceleration : std::nullopt;
    result.correctors = iteration + 1;
    if (vented && vented->coupled)
        ++vented->coupled->evaluations;
    pressure_debit = {};

    {
        Timer transport_timer(&LowMachHeightTiming::transport_seconds);
        transport_material(current);
        capture_transport(current);
        if (auto* timing = height_timing_detail::current)
            timing->refinements += result.transport_consistency_refinements;
    }
    {
        Timer source_timer(&LowMachHeightTiming::source_seconds);
        if (provider)
            evaluate_sources(current);
        apply_sources(current);
    }

    // Pressure trials reuse these frozen receipts, including during caloric seed discovery.
    Timer thermo_timer(&LowMachHeightTiming::thermo_seconds);
    Implementation::PressureClosure closure{.flow = *d,
        .trial = trial,
        .result = result,
        .dt = dt,
        .vented = vented,
        .thermal_batch = thermal_batch.get(),
        .eqmom_sources = eqmom_sources.get(),
        .capillary = capillary,
        .sectional_thermal = sectional_thermal,
        .forced_explicit_family = forced_explicit_family,
        .has_fourier_stages = !current.fourier_thermal_stages.empty(),
        .adv_volumes = current.adv_volumes,
        .caloric_energy_target = caloric_energy_target,
        .conditioned_temperature_resolution = history.temperature_resolution.begin_recovery(may_hold_material_guess),
        .capillary_seeds = capillary_seeds};
    closure.solve(history.thermodynamic_guess.thermodynamic_pressure);
    thermo_timer.stop();
    Timer momentum_timer(&LowMachHeightTiming::momentum_seconds);
    MomentumState momentum(*this);
    assemble_momentum_packets(current, momentum);
    recover_properties(current, closure, momentum);
    const auto cell_gradient = solve_momentum(momentum);
    momentum_timer.stop();
    Timer projection_timer(&LowMachHeightTiming::projection_seconds);
    FaceField predictor(d->mesh, "low_mach_velocity_predictor_flux", false);
    std::vector<double> previous_flux;
    prepare_predictor(predictor, previous_flux);
    std::vector<Vector> predicted_velocity;
    capture_predictor(predicted_velocity);
    const auto projected = project_pressure(momentum, cell_gradient, predictor);
    const double flux_change = update_projected_state(momentum, predicted_velocity, previous_flux);
    projection_timer.stop();
    const auto complete = finish_corrector(current, momentum, projected, previous_flux, flux_change);
    // The source comparison uses capacities belonging to the input guess.
    // Keep those scales together when only the viscous iterate advances.
    if ((capillary || sectional_thermal) && (complete == Outcome::Converged || !history.held_material_guess))
        for (size_t c = 0; c < nc; ++c)
            new_caloric_scales[c] = std::move(closure.thermal[c].caloric_scales);
    return complete;
}

void LowMachMixtureSolver::Implementation::LowMachPreview::verify_conservation()
{
    const auto escaped =
        vented ? vented_detail::accumulate_escape(mesh, d->options, *vented, last_phase_transport, result.eqmom_escape)
               : vented_detail::EscapeTotals{};
    Implementation::ConservationLedger ledger({.flow = *d,
        .accepted = accepted,
        .trial = trial,
        .result = result,
        .sources = sources,
        .escaped = escaped,
        .eqmom_sources = eqmom_sources.get(),
        .thermal_batch = thermal_batch.get(),
        .ale = ale,
        .dt = dt,
        .capillary = capillary,
        .sectional_thermal = sectional_thermal,
        .balanced_forcing = balanced_forcing,
        .split_impulse = bool(result.body_acceleration_m_per_s2 && controller && controller->reacting_source_authority),
        .old_caloric_scales = snapshot.caloric_scales,
        .new_caloric_scales = new_caloric_scales,
        .eqmom_source_energy = last_eqmom_source_energy,
        .thermal_evaluations = last_thermal_evaluations,
        .wall_energy = wall_energy,
        .turb_energy = turb_energy,
        .caloric_transport_magnitude = caloric_transport_magnitude,
        .phase_work_magnitude = phase_work_magnitude,
        .turb_fourier_exchange_j = turb_fourier_exchange_j,
        .energy_transport_operand_magnitude = energy_transport_operand_magnitude,
        .pressure_debit = pressure_debit,
        .wall_ledger = wall_ledger,
        .local_reynolds_impulse = local_reynolds_impulse,
        .local_reynolds_scale = local_reynolds_scale});
    ledger.validate();
}

auto LowMachMixtureSolver::Implementation::LowMachPreview::finish_preview() -> Trial
{
    trial.time += dt;
    ++trial.revision;
    Trial staged;
    collective_detail::collective_local_validation(mesh, "Low-Mach final trial snapshot",
        [&]
        {
            // Final physical endpoint only: no pressure-root sampling and no replay
            // of the source/force packet. A rank-local gate failure reaches all owners.
            for (size_t c = 0; c < trial.cells.size(); ++c)
            {
                qbmm_native_law_detail::validate_drift(trial.cells[c]);
                qbmm_native_law_detail::validate_transport_gates(d->options, trial.cells[c],
                    ale ? ale->new_cell_volumes()[c] : mesh.cell_volume(static_cast<LO>(c)), dt);
            }
            staged.face_flux.resize(mesh.num_owned_faces());
            for (size_t f = 0; f < staged.face_flux.size(); ++f)
                staged.face_flux[f] = d->trial_flux.local_value(static_cast<LO>(f));
            if (vented && vented->heights)
                capture_height_seed(trial.cells);
            if (!qbmm_families.empty())
            {
                qbmm_detail::validate_stamps(d->options, trial);
                staged.qbmm_validation.reserve(nc);
                for (const auto& cell : trial.cells)
                    staged.qbmm_validation.push_back(qbmm_detail::validate_cell(d->options, cell));
            }
        });
    if (d->turbulence)
    {
        const Vector local_reynolds_imp{
            local_reynolds_impulse[0].value(), local_reynolds_impulse[1].value(), local_reynolds_impulse[2].value()};
        d->turbulence->advance_post_convergence(d->options, accepted, trial, d->old_rho, d->rho, d->mass_flux, d->u,
            last_trial_volumes, last_trial_molecular_mu, dt, ale, vented, local_reynolds_imp, local_reynolds_scale,
            turb_fourier_exchange_j);
        staged.turbulence_candidate = d->turbulence->capture_candidate(d->options);
        result.turbulence = staged.turbulence_candidate->diagnostics;
        d->turbulence->restore_accepted();
    }
    staged.candidate = std::move(trial);
    staged.preview_id = preview_id;
    if (vessel_thermal)
    {
        auto [vt_candidate, vt_receipt] =
            vessel_thermal->capture_converged_result(mesh, ale ? ale->new_geometry_epoch() : d->epoch);
        result.vessel_thermal = std::move(vt_receipt);
        staged.vessel_thermal_candidate = std::move(vt_candidate);
        vessel_thermal->restore_substep_baseline(mesh);
    }
    result.gross_residual_evaluations = std::move(gross_residual_evaluations);
    result.fourier_residual_evaluations = std::move(fourier_residual_evaluations);
    if (vented && vented->coupled)
        result.correctors = result.source_evaluations = vented->coupled->evaluations;
    staged.statistics = std::move(result);
    staged.transport = std::move(last_transport);
    staged.sources = std::move(sources);
    staged.gross_events = std::move(gross_events);
    staged.qbmm_cells = std::move(qbmm_cells);
    staged.eqmom_sources = std::move(eqmom_sources);
    staged.provider = std::move(provider);
    staged.thermal_receipt = std::move(thermal_batch);
    staged.thermal_evaluations = std::move(last_thermal_evaluations);
    staged.owner = &solver;
    staged.nonce = d->trial_nonce;
    staged.base_revision = accepted.revision;
    staged.geometry_epoch = d->epoch;
    staged.logical_geometry = d->logical_geometry;
    staged.phase_transport = std::move(last_phase_transport);
    staged.kinetic_law_receipts = std::move(last_kinetic_law_receipts);
    if (!qbmm_families.empty() && !coherent_qbmm)
        solver.finalize_qbmm_balances(staged);
    return staged;
}

void LowMachMixtureSolver::Implementation::LowMachPreview::rollback()
{
    if (d->turbulence)
        d->turbulence->restore_accepted();
    // The corrector updates only private flow fields. The next
    // preview initializes them from the accepted state before use.
    if (vessel_thermal)
        vessel_thermal->restore_substep_baseline(mesh);
}
} // namespace SimpleFluid::Reacting
