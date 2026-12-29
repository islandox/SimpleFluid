/** @file LowMachMixtureSolver.cc
 * @brief Native mixture configuration lifetime, initialization, checkpoints and accepted publication.
 */
#include "FVM/CellOperators.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/CarrierTransportPlan.hh"
#include "solvers/details/LowMachEqmomNative.hh"
#include "solvers/details/LowMachEqmomNativeThermal.hh"
#include "solvers/details/LowMachMixtureSolverInternal.hh"
#include "solvers/details/LowMachQbmmCapillaryRecovery.hh"
#include "solvers/details/LowMachQbmmControllerRestart.hh"
#include "solvers/details/LowMachQbmmExplicitTransport.hh"
#include "solvers/details/LowMachQbmmLawInputs.hh"
#include "solvers/details/LowMachQbmmRestart.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "solvers/details/LowMachSourceStage.hh"
#include "solvers/details/LowMachTransportConsistency.hh"
#include "solvers/details/LowMachTurbulence.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace low_mach_detail
{
double effective_mixture_viscosity(const Solver::Options& options, std::span<const PhaseThermalState> phases,
    std::span<const double> volumes, bool inviscid_required, std::span<const double> recovered_viscosities)
{
    const double viscosity = mixture_transport_detail::dynamic_viscosity(
        phases, volumes, options.mixture_dynamic_viscosity, recovered_viscosities);
    if (inviscid_required)
        check(viscosity == 0., "Prescribed closed ALE requires an inviscid/slip wall policy.");
    return viscosity;
}
} // namespace low_mach_detail
namespace
{
using low_mach_detail::acceleration_components;
using low_mach_detail::acceleration_vector;
using low_mach_detail::check;
using low_mach_detail::effective_mixture_viscosity;
using low_mach_detail::fractions;
using low_mach_detail::LO;
using low_mach_detail::NativeSum;
using low_mach_detail::phase_mass;
using low_mach_detail::Solver;
using low_mach_detail::VectorField;

using qbmm_restart_detail::restart_forced_physical_fingerprint;
using qbmm_restart_detail::RestartHash;

double energy_sum(const Solver::CellState& cell)
{
    double energy = 0;
    for (const auto& phase : cell.phases)
        energy += phase.internal_energy;
    return energy;
}
} // namespace

LowMachMixtureSolver::SourceCorrectorExhausted::SourceCorrectorExhausted(const std::string& message,
    SourceStageMetadata stage, std::vector<GrossResidualEvaluation> evaluations,
    std::vector<FourierResidualEvaluation> fourier_evaluations)
    : std::runtime_error(message), stage_(std::move(stage)), evaluations_(std::move(evaluations)),
      fourier_evaluations_(std::move(fourier_evaluations))
{
}

LowMachMixtureSolver::SourceCorrectorExhausted::~SourceCorrectorExhausted() noexcept = default;

void LowMachMixtureSolver::require_uniform_advancement(const Mesh& mesh, AdvancementOperation operation)
{
    collective_detail::require_uniform_value(mesh, static_cast<int>(operation), "Low-Mach advancement operation");
}

void LowMachMixtureSolver::ALEGeometryCertificate::validate_maps(const Mesh& mesh) const
{
    check(geometry_identity == mesh.geometry_identity() && cell_ids.size() == mesh.num_local_cells() &&
              cell_geometry_ids.size() == cell_ids.size() && face_ids.size() == mesh.num_faces() &&
              face_geometry_ids.size() == face_ids.size(),
        "Planar geometry certificate maps differ from the live geometry.");
    for (size_t c = 0; c < cell_ids.size(); ++c)
    {
        const LO cell = static_cast<LO>(c);
        check(cell_ids[c] == mesh.cell_global_id(cell) && cell_geometry_ids[c] == mesh.cell_geometry_global_id(cell),
            "Planar cell maps changed.");
    }
    for (size_t f = 0; f < face_ids.size(); ++f)
    {
        const LO face = static_cast<LO>(f);
        check(face_ids[f] == mesh.face_global_id(face) && face_geometry_ids[f] == mesh.face_geometry_global_id(face),
            "Planar face maps changed.");
    }
}

bool LowMachMixtureSolver::Implementation::requires_matching_qbmm_controller() const noexcept
{
    return needs_restart_controller || has_forced_family_provenance() || has_tvd_mc_controller_history() ||
           (options.qbmm_model.capillarity && accepted_qbmm_controller) ||
           (options.qbmm_bulk_gas_pool && diagnostics.correctors > 0) ||
           (accepted_qbmm_controller && diagnostics.kinetic_substeps > 0 &&
               (accepted_planar_motion || qbmm_detail::uses_axial_kinetic_transport(options, *mesh)));
}

void LowMachMixtureSolver::Implementation::validate_forced_linear_geometry() const
{
    if (forced_linear_geometry_validated || !uses_qbmm_linear_transport(options.qbmm_model))
        return;
    if (const auto* layered = std::get_if<Mesh::SemiStructuredPtr>(&mesh->variant()))
        qbmm_explicit_detail::validate_cylindrical_base(**layered);
    forced_linear_geometry_validated = true;
}

void LowMachMixtureSolver::Implementation::validate_planar_controller_authority(const PlanarMotion& motion) const
{
    check((!active_controller_motion && !active_qbmm_controller) || active_controller_motion == motion.d_authority,
        "The reacting controller is bound to different geometry or motion authority.");
    check(active_qbmm_controller || !accepted_qbmm_controller || accepted_planar_motion == motion.d_authority,
        "Fixed reacting QBMM history requires a configured planar controller before moving replay.");
}

void LowMachMixtureSolver::Implementation::validate_planar_checkpoint_provenance(const PlanarMotion& motion) const
{
    const bool standalone_capillary = options.qbmm_model.capillarity && !accepted_qbmm_controller &&
                                      (!qbmm_publication || !qbmm_publication->controller_diagnostics);
    check((options.qbmm_families.empty() && !has_forced_family_provenance()) || diagnostics.correctors == 0 ||
              (accepted_planar_motion == motion.d_authority &&
                  (standalone_capillary || accepted_qbmm_controller == checkpoint_controller())),
        "Planar QBMM checkpoint requires an interval accepted by its matching motion and source authority.");
}

void LowMachMixtureSolver::Implementation::clear_initialization_provenance() noexcept
{
    accepted_qbmm_controller.reset();
    accepted_count_only_body_acceleration.reset();
    count_only_force_provenance_recorded = false;
    explicit_family_force_recorded = false;
    needs_restart_controller = false;
    qbmm_legacy_default_only = false;
}

double LowMachMixtureSolver::Implementation::sum(double local) const
{
    double global = 0;
    Teuchos::reduceAll(*mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local, &global);
    return global;
}

double LowMachMixtureSolver::Implementation::maximum(double local) const
{
    double global = 0;
    Teuchos::reduceAll(*mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local, &global);
    return global;
}

void LowMachMixtureSolver::Implementation::refresh_numeric_geometry(bool temporary)
{
    const bool skew = validate_composite_frame();
    std::uint64_t current_epoch = 0;
    // Finish all local metric and gradient construction before any rank
    // continues the preview or rolls the motion back.
    collective_detail::collective_local_validation(*mesh, "Low-Mach operator geometry",
        [&]
        {
            current_epoch = mesh_geometry_epoch(*mesh);
            momentum_driver.refresh_geometry();
            if (temporary)
                trial_pressure.emplace(mesh);
            else
            {
                trial_pressure.reset();
                pressure.emplace(mesh);
            }
        });
    pressure_driver.invalidate_numeric_setup();
    composite_skew = skew;
    epoch = current_epoch;
}

void LowMachMixtureSolver::Implementation::publish_fields(
    const State& state, bool publish, std::span<const double> control_volumes)
{
    for (size_t c = 0; c < state.cells.size(); ++c)
    {
        double mass = 0;
        for (const auto& phase : state.cells[c].phases)
            mass += phase_mass(phase);
        rho.set_owned_value(static_cast<LO>(c),
            mass / (control_volumes.empty() ? mesh->cell_volume(static_cast<LO>(c)) : control_volumes[c]));
        u.set_owned_value(static_cast<LO>(c), state.cells[c].velocity);
        mechanical_pressure.set_owned_value(static_cast<LO>(c), state.cells[c].mechanical_pressure);
    }
    rho.sync_ghosts();
    u.sync_ghosts();
    mechanical_pressure.sync_ghosts();
    if (publish)
    {
        published_rho.owned_data().assign(rho.owned_data());
        published_rho.overlap_data().assign(rho.overlap_data());
        published_u.owned_data().assign(u.owned_data());
        published_u.overlap_data().assign(u.overlap_data());
    }
}

void LowMachMixtureSolver::Implementation::publish_fixed(State&& state, Diagnostics&& statistics,
    std::span<const double> face_flux, std::uint64_t generation, std::shared_ptr<const QbmmPublication> publication)
{
    if (options.qbmm_families.empty() && !turbulence)
    {
        publish_fields(state, true);
        for (size_t f = 0; f < face_flux.size(); ++f)
            flux.set_owned_value(static_cast<LO>(f), face_flux[f]);
        flux.sync_ghosts();
    }
    else
    {
        stage_publication_fields(state, face_flux);
        publish_staged_fields();
    }
    statistics.family_transport = options.qbmm_model.family_transport;
    accepted = std::move(state);
    diagnostics = std::move(statistics);
    qbmm_publication = std::move(publication);
    accepted_qbmm_controller = active_qbmm_controller;
    needs_restart_controller = false;
    initialized = true;
    trial_nonce = generation;
}

void LowMachMixtureSolver::Implementation::stage_publication_fields(
    const State& state, std::span<const double> face_flux)
{
    // These corrector workspaces are overwritten before the next preview reads them.
    // Keep accepted fields and their public objects intact until all imports succeed.
    collective_detail::collective_local_validation(*mesh, "Low-Mach field staging",
        [&]
        {
            check(state.cells.size() == mesh->num_owned_cells() && face_flux.size() == mesh->num_owned_faces(),
                "Low-Mach publication does not match the owned cell and face maps.");
            for (size_t c = 0; c < state.cells.size(); ++c)
            {
                const auto cell = static_cast<LO>(c);
                const auto& candidate = state.cells[c];
                double mass = 0;
                for (const auto& phase : candidate.phases)
                    mass += phase_mass(phase);
                const double density = mass / mesh->cell_volume(cell);
                check(std::isfinite(density) && density > 0, "Low-Mach publication density is invalid.");
                old_rho.set_owned_value(cell, density);
                old_u.set_owned_value(cell, candidate.velocity);
                old_scalar.set_owned_value(cell, candidate.mechanical_pressure);
            }
            for (size_t f = 0; f < face_flux.size(); ++f)
            {
                check(std::isfinite(face_flux[f]), "Low-Mach publication face flux is invalid.");
                trial_flux.set_owned_value(static_cast<LO>(f), face_flux[f]);
            }
        });
    old_rho.sync_ghosts();
    old_u.sync_ghosts();
    old_scalar.sync_ghosts();
    trial_flux.sync_ghosts();
    // Stage independent copies for the public fields after the working
    // fields have received their overlap values on the very same maps.
    mu.owned_data().assign(old_rho.owned_data());
    mu.overlap_data().assign(old_rho.overlap_data());
    pressure_gradient.owned_data().assign(old_u.owned_data());
    pressure_gradient.overlap_data().assign(old_u.overlap_data());
}

void LowMachMixtureSolver::Implementation::publish_staged_fields() noexcept
{
    const auto swap_storage = [](auto& accepted_field, auto& staged_field)
    {
        accepted_field.owned_data().swap(staged_field.owned_data());
        accepted_field.overlap_data().swap(staged_field.overlap_data());
    };
    swap_storage(rho, old_rho);
    swap_storage(published_rho, mu);
    swap_storage(u, old_u);
    swap_storage(published_u, pressure_gradient);
    swap_storage(mechanical_pressure, old_scalar);
    swap_storage(flux, trial_flux);
}

LowMachMixtureSolver::Implementation::~Implementation() = default;

LowMachMixtureSolver::LowMachMixtureSolver(
    SP<const Mesh> mesh, std::vector<std::shared_ptr<const MixtureThermodynamics>> providers, Options options)
    : d(std::make_unique<Implementation>(std::move(mesh), std::move(providers), std::move(options)))
{
}
LowMachMixtureSolver::~LowMachMixtureSolver() = default;
bool LowMachMixtureSolver::initialized() const noexcept
{
    return d->initialized;
}
const SP<const LowMachMixtureSolver::Mesh>& LowMachMixtureSolver::mesh() const noexcept
{
    return d->mesh;
}
const LowMachMixtureSolver::Options& LowMachMixtureSolver::options() const noexcept
{
    return d->options;
}
const LowMachMixtureSolver::State& LowMachMixtureSolver::state() const noexcept
{
    return d->accepted;
}
const LowMachMixtureSolver::Diagnostics& LowMachMixtureSolver::diagnostics() const noexcept
{
    return d->diagnostics;
}
const LowMachMixtureSolver::Traits::scalar_face_type& LowMachMixtureSolver::volume_flux() const noexcept
{
    return d->flux;
}
const LowMachMixtureSolver::Traits::scalar_cell_type& LowMachMixtureSolver::density() const noexcept
{
    return d->published_rho;
}
const LowMachMixtureSolver::Traits::vector_cell_type& LowMachMixtureSolver::velocity() const noexcept
{
    return d->published_u;
}

void LowMachMixtureSolver::initialize(State candidate, const ControllerLease* controller)
{
    require_controller(controller);
    const auto& mesh = *d->mesh;
    collective_detail::require_uniform_value(mesh, candidate.thermodynamic_pressure, "Initial thermodynamic pressure");
    collective_detail::require_uniform_value(mesh, candidate.time, "Initial low-Mach time");
    collective_detail::require_uniform_value(mesh, candidate.revision, "Initial low-Mach revision");
    std::vector<std::vector<NativeSum>> eqmom_projection;
    Diagnostics initial_diagnostics;
    std::vector<std::vector<double>> initial_volumes(d->turbulence ? mesh.num_owned_cells() : 0);
    std::vector<double> initial_molecular_mu(d->turbulence ? mesh.num_owned_cells() : 0, 0.0);
    collective_detail::collective_local_validation(mesh, "Low-Mach initial physical state",
        [&]
        {
            check(d->epoch == mesh_geometry_epoch(mesh) && candidate.cells.size() == mesh.num_owned_cells() &&
                      std::isfinite(candidate.time) &&
                      candidate.thermodynamic_pressure >= d->options.minimum_pressure &&
                      candidate.thermodynamic_pressure <= d->options.maximum_pressure,
                "Low-Mach initial state/map/pressure is invalid.");
            qbmm_detail::validate_capability(
                d->options, mesh, false, acceleration_vector(d->active_body_acceleration), bool(controller));
            qbmm_detail::validate_stamps(d->options, candidate);
            eqmom_projection.resize(d->options.eqmom_families.size());
            for (size_t a = 0; a < eqmom_projection.size(); ++a)
                if (eqmom_native_detail::bound(d->options, a))
                    eqmom_projection[a].resize(
                        eqmom_transport_detail::EqmomExpandedLayout(*d->options.eqmom_families[a]).total_moment_width);
            for (size_t c = 0; c < candidate.cells.size(); ++c)
            {
                auto& cell = candidate.cells[c];
                check(cell.phases.size() == d->eos.size() && std::isfinite(cell.mechanical_pressure),
                    "Initial phase topology or mechanical pressure is invalid.");
                if (uses_qbmm_kinetic_transport(d->options.qbmm_model) &&
                    std::ranges::all_of(d->options.qbmm_families, [](const auto& family) { return bool(family); }))
                    check(cell.drift_velocity.empty(), "A supplied phase-drift field conflicts with a kinetic family.");
                if (cell.drift_velocity.empty())
                    cell.drift_velocity.resize(d->eos.size());
                check(cell.drift_velocity.size() == d->eos.size(), "Phase drift topology is invalid.");
                for (size_t a = 0; a < cell.phases.size(); ++a)
                {
                    const auto& supplied_eos = cell.phases[a].thermodynamics;
                    if (!d->options.qbmm_families.empty() && d->options.qbmm_families[a] && supplied_eos)
                        check(supplied_eos->catalog().fingerprint() == d->eos[a]->catalog().fingerprint(),
                            "Initial native QBMM material refers to a foreign EOS catalog.");
                    cell.phases[a].thermodynamics = d->eos[a];
                    cell.phases[a].absolute_pressure = candidate.thermodynamic_pressure + cell.mechanical_pressure;
                    for (size_t component = 0; component < 3; ++component)
                        check(std::isfinite(cell.velocity.component(component)) &&
                                  std::isfinite(cell.drift_velocity[a].component(component)),
                            "Nonfinite initial phase velocity.");
                }
                if (cell.phase_numbers.empty())
                {
                    check(std::none_of(d->options.phase_roles.begin(), d->options.phase_roles.end(),
                              [](const auto& role) { return role.role == PhaseRole::DispersedGas; }),
                        "Declared dispersed phases require explicit initialized numbers.");
                    cell.phase_numbers.resize(d->eos.size());
                }
                source_stage_detail::validate_phase_numbers(cell, d->options.phase_roles);
                eqmom_native_detail::certify_initial(d->options, cell, eqmom_projection);
                (void) qbmm_detail::validate_cell(d->options, cell);
                PhaseThermalRecovery recovered;
                recovered.phases = cell.phases;
                recovered.volumes.resize(cell.phases.size());
                bool supplied_temperatures_consistent = true;
                const bool capillary = qbmm_detail::active_capillarity(d->options);
                const bool sectional = !d->options.eqmom_families.empty();
                double common_temperature = 0;
                for (size_t a = 0; a < cell.phases.size(); ++a)
                {
                    const auto& phase = cell.phases[a];
                    check(phase.moles.size() == d->eos[a]->catalog().species().size() &&
                              std::isfinite(phase.internal_energy) &&
                              std::all_of(phase.moles.begin(), phase.moles.end(),
                                  [](double n) { return std::isfinite(n) && n >= 0; }),
                        "Invalid initial phase inventory/energy.");
                    const double mass = phase_mass(phase);
                    if (mass == 0)
                    {
                        check(phase.temperature == 0 && phase.internal_energy == 0,
                            "Empty initial phase cannot contain temperature or energy.");
                        continue;
                    }
                    if (capillary || sectional)
                        continue;
                    if (!(std::isfinite(phase.temperature) && phase.temperature > 0))
                    {
                        supplied_temperatures_consistent = false;
                        continue;
                    }
                    const auto point =
                        phase.thermodynamics->evaluate(phase.temperature, phase.absolute_pressure, fractions(phase));
                    const double expected = mass * point.internal_energy;
                    const double caloric = mass * phase.temperature * point.internal_energy_temperature;
                    const double roundoff = 64 * std::numeric_limits<double>::epsilon() *
                                            (std::abs(expected) + std::abs(phase.internal_energy) +
                                                phase.absolute_pressure * mass / point.density);
                    check(roundoff <= 0.25 * d->options.conservation_relative_tolerance * caloric,
                        "Initial energy reference is too poorly conditioned for requested caloric accuracy.");
                    supplied_temperatures_consistent =
                        supplied_temperatures_consistent && std::abs(expected - phase.internal_energy) <= roundoff;
                    if (d->options.thermal_mode == PhaseThermalMode::Equilibrium)
                    {
                        if (common_temperature == 0)
                            common_temperature = phase.temperature;
                        supplied_temperatures_consistent =
                            supplied_temperatures_consistent &&
                            std::abs(common_temperature - phase.temperature) <=
                                32 * std::numeric_limits<double>::epsilon() * common_temperature;
                    }
                    recovered.volumes[a] = mass / point.density;
                    recovered.total_volume += recovered.volumes[a];
                }
                if (sectional)
                    recovered =
                        eqmom_native_detail::recover_initial(cell, d->options, mesh.cell_volume(static_cast<LO>(c)));
                else if (capillary)
                {
                    auto initial = qbmm_capillary_detail::recover_initial(
                        cell, candidate.thermodynamic_pressure + cell.mechanical_pressure, d->options);
                    recovered.phases = std::move(initial.cell.phases);
                    recovered.volumes = std::move(initial.volumes);
                    recovered.total_volume = initial.volume;
                }
                else if (!supplied_temperatures_consistent)
                    recovered = recover_phase_temperatures(cell.phases, energy_sum(cell), d->options.thermal_mode);
                check(std::abs(recovered.total_volume - mesh.cell_volume(static_cast<LO>(c))) <=
                          d->options.volume_relative_tolerance * mesh.cell_volume(static_cast<LO>(c)),
                    "Initial phase EOS volumes do not fill the physical cell.");
                cell.phases = recovered.phases;
                eqmom_native_detail::recover_drift(d->options, cell, mesh.cell_volume(static_cast<LO>(c)));
                if (d->options.qbmm_model.velocity == QbmmModelOptions::Velocity::NodeDependentSlip)
                    qbmm_native_law_detail::evaluate_kinetic_closure(d->options, mesh, cell,
                        mesh.cell_volume(static_cast<LO>(c)), recovered.volumes,
                        qbmm_native_law_detail::kinetic_location(mesh, static_cast<LO>(c)));
                else
                    check(cell.qbmm_kinetic_closure.empty() && cell.qbmm_kinetic_eos_volumes.empty(),
                        "A kinetic endpoint requires node-dependent slip.");
                if (!d->turbulence)
                    check(!cell.turbulent_kinetic_energy.has_value() && !cell.specific_dissipation_rate.has_value(),
                        "Per-cell turbulence values require an active turbulence model.");
                else
                {
                    initial_volumes[c] = recovered.volumes;
                    std::vector<double> viscosities;
                    if (sectional || capillary)
                    {
                        viscosities.resize(cell.phases.size());
                        for (size_t a = 0; a < cell.phases.size(); ++a)
                            viscosities[a] = eqmom_native_detail::sample_accepted_phase(cell, d->options, a).viscosity;
                    }
                    initial_molecular_mu[c] =
                        effective_mixture_viscosity(d->options, cell.phases, recovered.volumes, false, viscosities);
                }
            }
        });
    const auto face_rate = [&](LO face, const VectorField& velocity)
    {
        if (mesh.is_geometry_exterior_face(face))
            return 0.0;
        const LO owner = mesh.owner_cell(face), neighbor = mesh.opposite_or_periodic_neighbor_cell(face, owner);
        const double value =
            (velocity.local_value(owner) * 0.5 + velocity.local_value(neighbor) * 0.5).dot(mesh.face_area_vector(face));
        check(std::isfinite(value), "Initial low-Mach volume flux is nonfinite.");
        return value;
    };
    if (!eqmom_projection.empty())
        eqmom_native_detail::reduce_projections(mesh, eqmom_projection, initial_diagnostics.eqmom_beta_projection);
    std::vector<double> face_flux;
    collective_detail::collective_local_validation(mesh, "Initial Low-Mach velocity and face storage",
        [&]
        {
            face_flux.resize(mesh.num_owned_faces());
            for (size_t c = 0; c < candidate.cells.size(); ++c)
                d->old_u.set_owned_value(static_cast<LO>(c), candidate.cells[c].velocity);
        });
    d->old_u.sync_ghosts();
    collective_detail::collective_local_validation(mesh, "Low-Mach initial face flux",
        [&]
        {
            for (size_t f = 0; f < face_flux.size(); ++f)
                face_flux[f] = face_rate(static_cast<LO>(f), d->old_u);
        });
    d->stage_publication_fields(candidate, face_flux);
    std::unique_ptr<turbulence_detail::State> staged_turbulence;
    if (d->turbulence)
    {
        staged_turbulence = std::make_unique<turbulence_detail::State>(d->mesh, d->options);
        staged_turbulence->initialize(d->options, candidate, d->old_rho, initial_volumes, initial_molecular_mu,
            d->old_u, nullptr, initial_diagnostics);
    }
    d->publish_staged_fields();
    d->turbulence.swap(staged_turbulence);
    ++d->trial_nonce;
    initial_diagnostics.family_transport = d->options.qbmm_model.family_transport;
    d->accepted = std::move(candidate);
    d->epoch = mesh_geometry_epoch(mesh);
    d->diagnostics = std::move(initial_diagnostics);
    d->qbmm_publication.reset();
    d->initialized = true;
    d->clear_initialization_provenance();
}
LowMachMixtureSolver::Checkpoint LowMachMixtureSolver::checkpoint() const
{
    check(!d->accepted_planar_motion && !d->active_controller_motion,
        "Moving checkpoint requires its exact live motion authority.");
    return checkpoint_state();
}

LowMachMixtureSolver::Checkpoint LowMachMixtureSolver::checkpoint_state() const
{
    check(d->initialized, "Low-Mach solver is not initialized.");
    Checkpoint saved;
    saved.state = d->accepted;
    saved.owner = this;
    saved.geometry_epoch = d->epoch;
    saved.logical_geometry = d->logical_geometry;
    saved.generation = d->trial_nonce;
    saved.diagnostics = d->diagnostics;
    saved.qbmm_publication = d->qbmm_publication;
    saved.qbmm_controller_signature = d->checkpoint_controller();
    // A fresh state uses the attached controller's configuration. Accepted and
    // restored states retain their recorded acceleration, including its absence.
    if (d->options.qbmm_families.empty())
        saved.count_only_body_acceleration = d->count_only_force_provenance_recorded
                                                 ? d->accepted_count_only_body_acceleration
                                                 : d->active_body_acceleration;
    saved.qbmm_legacy_default_only = d->qbmm_legacy_default_only;
    saved.explicit_family_force_recorded = d->explicit_family_force_recorded;
    if (!saved.explicit_family_force_recorded && d->active_qbmm_controller &&
        (uses_qbmm_explicit_transport(d->options.qbmm_model) || d->options.qbmm_bulk_gas_pool ||
            d->options.qbmm_model.capillarity ||
            (d->active_controller_motion && d->active_body_acceleration && d->diagnostics.correctors == 0)))
    {
        saved.explicit_family_force_recorded = true;
        saved.diagnostics.body_acceleration_m_per_s2 = acceleration_vector(d->active_body_acceleration);
    }
    saved.face_flux.resize(d->mesh->num_owned_faces());
    for (size_t f = 0; f < saved.face_flux.size(); ++f)
        saved.face_flux[f] = d->flux.local_value(static_cast<LO>(f));
    if (d->turbulence)
        saved.turbulence_candidate = d->turbulence->accepted_candidate();
    return saved;
}
void LowMachMixtureSolver::require_fixed_checkpoint_selection(const Checkpoint& saved) const
{
    collective_detail::require_uniform_value(*d->mesh, saved.generation, "Low-Mach checkpoint generation");
    collective_detail::require_uniform_value(
        *d->mesh, saved.state.thermodynamic_pressure, "Low-Mach checkpoint pressure");
    collective_detail::require_uniform_value(*d->mesh, saved.state.time, "Low-Mach checkpoint time");
    collective_detail::require_uniform_value(*d->mesh, saved.state.revision, "Low-Mach checkpoint revision");
}

void LowMachMixtureSolver::restore(const Checkpoint& saved, const ControllerLease* controller)
{
    require_controller(controller);
    require_fixed_checkpoint_selection(saved);
    const bool axial_kinetic = qbmm_detail::uses_axial_kinetic_transport(d->options, *d->mesh);
    const bool tvd_mc = d->options.qbmm_model.linear_slope_limiter == QbmmModelOptions::LinearSlopeLimiter::TvdMc;
    auto accepted_controller = saved.qbmm_controller_signature;
    // The saved controller stamp can authorize a lease attached after a standalone interval.
    // Coupled capillary, axial kinetic and TVD-MC intervals retain their controller diagnostics.
    const bool completed_tagged_interval = (axial_kinetic && saved.diagnostics.kinetic_substeps > 0) ||
                                           (tvd_mc && saved.diagnostics.linear_substeps > 0) ||
                                           (d->options.qbmm_model.capillarity && saved.diagnostics.correctors > 0);
    if (completed_tagged_interval && (!saved.qbmm_publication || !saved.qbmm_publication->controller_diagnostics))
        accepted_controller.reset();
    State candidate;
    Diagnostics statistics;
    std::shared_ptr<const QbmmPublication> publication;
    std::shared_ptr<const turbulence_detail::Candidate> turbulence_candidate;
    collective_detail::collective_local_validation(*d->mesh, "Low-Mach checkpoint",
        [&]
        {
            check(saved.owner == this && !saved.ale_geometry && !d->accepted_planar_motion &&
                      !d->active_controller_motion && saved.logical_geometry == d->logical_geometry &&
                      d->epoch == mesh_geometry_epoch(*d->mesh) &&
                      (d->options.qbmm_families.empty() || saved.geometry_epoch == d->epoch) &&
                      saved.state.cells.size() == d->mesh->num_owned_cells() &&
                      saved.face_flux.size() == d->mesh->num_owned_faces(),
                "Low-Mach checkpoint belongs to a foreign solver, stale geometry or different maps.");
            check(!d->controller_active || d->active_qbmm_controller == saved.qbmm_controller_signature,
                "QBMM checkpoint belongs to a different coupled source configuration.");
            check(!saved.qbmm_legacy_default_only || !d->controller_active || d->active_legacy_compatible,
                "Legacy QBMM checkpoint requires default force and constitutive-law configuration.");
            const auto force = saved.explicit_family_force_recorded ? saved.diagnostics.body_acceleration_m_per_s2
                                                                    : acceleration_vector(d->active_body_acceleration);
            qbmm_detail::validate_capability(
                d->options, *d->mesh, false, force, saved.explicit_family_force_recorded || d->controller_active);
            check(!d->controller_active || !saved.explicit_family_force_recorded ||
                      force == acceleration_vector(d->active_body_acceleration),
                "Explicit QBMM checkpoint belongs to a different body acceleration configuration.");
            qbmm_detail::validate_state(d->options, saved.state);
            for (const auto& cell : saved.state.cells)
                qbmm_native_law_detail::validate_kinetic_closure(d->options, *d->mesh, cell);
            if (d->turbulence)
            {
                check(bool(saved.turbulence_candidate), "Low-Mach checkpoint lacks saved turbulence state.");
                turbulence_candidate = saved.turbulence_candidate;
            }
            candidate = saved.state;
            statistics = saved.diagnostics;
            if (!d->options.qbmm_families.empty())
            {
                auto copy = saved.qbmm_publication ? std::make_shared<QbmmPublication>(*saved.qbmm_publication)
                                                   : std::make_shared<QbmmPublication>();
                copy->origin = QbmmStateOrigin::Checkpoint;
                publication = std::move(copy);
            }
        });
    if (!d->options.qbmm_families.empty())
    {
        collective_detail::require_uniform_value(
            *d->mesh, int(saved.qbmm_controller_signature.has_value()), "QBMM checkpoint controller presence");
        collective_detail::require_uniform_value(
            *d->mesh, saved.qbmm_controller_signature.value_or(0), "QBMM checkpoint controller signature");
        collective_detail::require_uniform_value(
            *d->mesh, int(saved.qbmm_legacy_default_only), "QBMM checkpoint legacy configuration restriction");
    }
    if (axial_kinetic)
    {
        const auto& force = saved.diagnostics.body_acceleration_m_per_s2;
        collective_detail::require_uniform_value(
            *d->mesh, int(accepted_controller.has_value()), "QBMM checkpoint accepted controller presence");
        collective_detail::require_uniform_value(
            *d->mesh, int(saved.explicit_family_force_recorded), "QBMM checkpoint acceleration provenance");
        collective_detail::require_uniform_value(
            *d->mesh, int(force.has_value()), "QBMM checkpoint acceleration presence");
        if (force)
            collective_detail::require_uniform_value(*d->mesh, force->z, "QBMM checkpoint axial acceleration");
    }
    // The physical checkpoint was accepted by this owner. Preserve its caloric state exactly.
    if (d->turbulence)
        turbulence_candidate = d->turbulence->stage_candidate(d->options, *turbulence_candidate, statistics);
    d->publish_fixed(
        std::move(candidate), std::move(statistics), saved.face_flux, d->trial_nonce + 1, std::move(publication));
    if (d->turbulence)
        d->turbulence->publish_staged_candidate(std::move(turbulence_candidate));
    d->accepted_qbmm_controller = accepted_controller;
    d->accepted_count_only_body_acceleration = saved.count_only_body_acceleration;
    d->count_only_force_provenance_recorded = d->options.qbmm_families.empty();
    d->explicit_family_force_recorded = saved.explicit_family_force_recorded;
    d->needs_restart_controller = accepted_controller.has_value();
    d->qbmm_legacy_default_only = saved.qbmm_legacy_default_only;
}

LowMachMixtureSolver::Trial LowMachMixtureSolver::preview(
    double dt, const std::vector<CellSources>& sources, const ControllerLease* controller)
{
    require_uniform_advancement(*d->mesh, AdvancementOperation::Preview);
    return preview_impl(dt, sources, nullptr, controller).value();
}

LowMachMixtureSolver::Trial LowMachMixtureSolver::preview_with_sources(
    double dt, std::shared_ptr<const SourceStageProvider> provider, const ControllerLease* controller)
{
    require_uniform_advancement(*d->mesh, AdvancementOperation::PreviewWithSources);
    collective_detail::collective_local_validation(*d->mesh, "Source provider ownership",
        [&] { check(bool(provider), "preview_with_sources requires an immutable shared provider."); });
    return preview_impl(dt, {}, std::move(provider), controller).value();
}

LowMachMixtureSolver::Trial LowMachMixtureSolver::preview_with_qbmm_sources(
    double dt, std::shared_ptr<const SourceStageProvider> provider, const ControllerLease* controller)
{
    require_uniform_advancement(*d->mesh, AdvancementOperation::PreviewWithQbmmSources);
    return preview_impl(dt, {}, std::move(provider), controller, nullptr, true).value();
}

void LowMachMixtureSolver::require_controller(const ControllerLease* controller) const
{
    collective_detail::collective_local_validation(*d->mesh, "Low-Mach controller lease",
        [&]
        {
            check(!d->controller_active ? controller == nullptr
                                        : controller && controller->owner == this && controller->id == d->controller_id,
                "Low-Mach advancement belongs exclusively to its active external controller.");
            check(d->trial_nonce != std::numeric_limits<std::uint64_t>::max(), "Low-Mach trial revision exhausted.");
        });
    collective_detail::require_uniform_value(*d->mesh, int(d->controller_active), "Low-Mach controller ownership");
    collective_detail::require_uniform_value(*d->mesh, d->controller_id, "Low-Mach controller identity");
    collective_detail::require_uniform_value(*d->mesh, d->trial_nonce, "Low-Mach accepted trial generation");
}
LowMachMixtureSolver::ControllerLease LowMachMixtureSolver::acquire_controller()
{
    return acquire_controller_for({});
}
LowMachMixtureSolver::ControllerLease LowMachMixtureSolver::acquire_controller_for(std::string_view signature,
    bool legacy_compatible, std::optional<Vector> body_acceleration, const PlanarMotion* motion,
    const ControllerRestartDiagnostics* restart, bool coupled_restart_required)
{
    std::optional<std::uint64_t> binding;
    collective_detail::collective_local_validation(*d->mesh, "Low-Mach acquire controller",
        [&]
        {
            qbmm_detail::validate_capability(d->options, *d->mesh, motion != nullptr, body_acceleration);
            const bool axial_kinetic = qbmm_detail::uses_axial_kinetic_transport(d->options, *d->mesh);
            if (d->initialized && axial_kinetic)
                for (const auto& cell : d->accepted.cells)
                    qbmm_native_law_detail::validate_kinetic_closure(d->options, *d->mesh, cell);
            if (body_acceleration)
                d->validate_forced_linear_geometry();
            const bool forced_planar = motion && body_acceleration.has_value();
            if ((!d->options.qbmm_families.empty() || forced_planar) && !signature.empty())
            {
                RestartHash hash;
                hash.string(signature);
                if (axial_kinetic || (body_acceleration && (uses_qbmm_explicit_transport(d->options.qbmm_model) ||
                                                               d->options.qbmm_bulk_gas_pool)))
                    hash.word(restart_forced_physical_fingerprint(
                        d->options, d->eos, d->options.qbmm_model.family_transport, axial_kinetic));
                binding = hash.value;
            }
            check(!d->explicit_family_force_recorded || body_acceleration == d->diagnostics.body_acceleration_m_per_s2,
                "Explicit QBMM requires the accepted body acceleration configuration.");
            check(!motion || motion->mesh_ptr().get() == d->mesh.get(),
                "Planar controller requires its exact mutable solver mesh.");
            check(signature.empty() || !d->accepted_planar_motion ||
                      (motion && d->accepted_planar_motion == motion->d_authority),
                "An accepted moving QBMM state requires its live planar controller authority.");
            const bool requires_matching_controller = d->requires_matching_qbmm_controller();
            check(!requires_matching_controller || (binding && binding == d->accepted_qbmm_controller),
                "Accepted QBMM provenance requires matching reaction, population and transfer provider metadata.");
            check(!d->qbmm_legacy_default_only || legacy_compatible,
                "Legacy QBMM restart requires default force and constitutive-law configuration.");
            check(!d->controller_active && d->controller_id != std::numeric_limits<std::uint64_t>::max() &&
                      d->trial_nonce != std::numeric_limits<std::uint64_t>::max(),
                "Low-Mach solver already has an external controller or exhausted its lease counter.");
            if (restart && restart->restored && d->qbmm_publication && d->qbmm_publication->controller_diagnostics)
            {
                const auto& retained = *d->qbmm_publication->controller_diagnostics;
                check(requires_matching_controller && binding &&
                          retained.reaction_extents.size() == restart->reaction_count,
                    "QBMM retained diagnostics differ from the attached reaction mechanism.");
                *restart->restored = retained;
            }
        });
    collective_detail::require_uniform_value(*d->mesh, int(binding.has_value()), "QBMM controller binding presence");
    collective_detail::require_uniform_value(*d->mesh, binding.value_or(0), "QBMM controller binding signature");
    collective_detail::require_uniform_value(*d->mesh, int(legacy_compatible), "QBMM controller legacy compatibility");
    collective_detail::require_uniform_value(
        *d->mesh, int(coupled_restart_required), "Low-Mach controller coupled restart requirement");
    collective_detail::require_uniform_value(
        *d->mesh, int(d->qbmm_legacy_default_only), "QBMM legacy restart configuration restriction");
    d->active_qbmm_controller = binding;
    d->active_controller_motion = motion ? motion->d_authority : PlanarMotion::Authority{};
    d->active_body_acceleration = acceleration_components(body_acceleration);
    d->active_legacy_compatible = legacy_compatible;
    d->active_coupled_restart_required = coupled_restart_required;
    d->controller_active = true;
    ++d->controller_id;
    ++d->trial_nonce;
    // Public lease acquisition passes an empty signature. The reacting
    // controller supplies its configuration signature even for count-only flow.
    return ControllerLease(this, d->controller_id, !signature.empty());
}
void LowMachMixtureSolver::release_controller(std::uint64_t id) noexcept
{
    if (d->controller_active && id == d->controller_id)
    {
        d->controller_active = false;
        d->active_qbmm_controller.reset();
        d->active_controller_motion.reset();
        d->active_body_acceleration.reset();
        d->active_coupled_restart_required = false;
        if (d->trial_nonce != std::numeric_limits<std::uint64_t>::max())
            ++d->trial_nonce;
    }
}
LowMachMixtureSolver::ControllerLease::ControllerLease(ControllerLease&& other) noexcept
    : owner(std::exchange(other.owner, nullptr)), id(other.id),
      reacting_source_authority(other.reacting_source_authority)
{
}
LowMachMixtureSolver::ControllerLease& LowMachMixtureSolver::ControllerLease::operator=(
    ControllerLease&& other) noexcept
{
    if (this != &other)
    {
        if (owner)
            owner->release_controller(id);
        owner = std::exchange(other.owner, nullptr);
        id = other.id;
        reacting_source_authority = other.reacting_source_authority;
    }
    return *this;
}
LowMachMixtureSolver::ControllerLease::~ControllerLease()
{
    if (owner)
        owner->release_controller(id);
}
void LowMachMixtureSolver::commit(const Trial& trial, const ControllerLease* controller)
{
    require_uniform_advancement(*d->mesh, AdvancementOperation::Commit);
    require_fixed_trial_selection(trial);
    commit_fixed(trial, controller);
}

void LowMachMixtureSolver::require_fixed_trial_selection(const Trial& trial) const
{
    collective_detail::collective_local_validation(*d->mesh, "Low-Mach immutable trial selection",
        [&]
        {
            check(trial.owner == this && !trial.ale_geometry && trial.nonce == d->trial_nonce &&
                      trial.base_revision == d->accepted.revision && trial.logical_geometry == d->logical_geometry &&
                      d->epoch == mesh_geometry_epoch(*d->mesh) && trial.preview_id != 0,
                "Low-Mach trial is foreign, already committed, superseded or belongs to stale geometry.");
        });
    collective_detail::require_uniform_value(*d->mesh, trial.preview_id, "Low-Mach collective trial selection");
}

void LowMachMixtureSolver::commit_fixed(
    const Trial& trial, const ControllerLease* controller, const ControllerRestartDiagnostics* controller_diagnostics)
{
    require_controller(controller);
    State candidate;
    Diagnostics statistics;
    std::shared_ptr<const QbmmPublication> publication;
    std::shared_ptr<const turbulence_detail::Candidate> turbulence_candidate;
    collective_detail::collective_local_validation(*d->mesh, "Low-Mach immutable trial commit",
        [&]
        {
            qbmm_detail::validate_state(d->options, trial.candidate);
            if (qbmm_detail::uses_axial_kinetic_transport(d->options, *d->mesh))
                for (const auto& cell : trial.candidate.cells)
                    qbmm_native_law_detail::validate_kinetic_closure(d->options, *d->mesh, cell);
            if (d->turbulence)
            {
                check(bool(trial.turbulence_candidate), "Low-Mach trial lacks its retained turbulence candidate.");
                turbulence_candidate = trial.turbulence_candidate;
            }
            candidate = trial.candidate;
            statistics = trial.statistics;
            publication = prepare_qbmm_publication(trial, controller_diagnostics);
        });
    if (d->turbulence)
        turbulence_candidate = d->turbulence->stage_candidate(d->options, *turbulence_candidate, statistics);
    d->publish_fixed(
        std::move(candidate), std::move(statistics), trial.face_flux, d->trial_nonce + 1, std::move(publication));
    if (d->turbulence)
        d->turbulence->publish_staged_candidate(std::move(turbulence_candidate));
    d->explicit_family_force_recorded = uses_qbmm_explicit_transport(d->options.qbmm_model) ||
                                        bool(d->options.qbmm_bulk_gas_pool) || d->options.qbmm_model.capillarity;
    if (d->options.qbmm_families.empty())
    {
        d->accepted_count_only_body_acceleration =
            trial.provider ? acceleration_components(trial.provider->body_acceleration) : std::nullopt;
        d->count_only_force_provenance_recorded = true;
    }
}
LowMachMixtureSolver::Diagnostics LowMachMixtureSolver::advance(double dt, const std::vector<CellSources>& sources)
{
    const auto staged = preview(dt, sources);
    commit(staged);
    return d->diagnostics;
}
} // namespace SimpleFluid::Reacting
