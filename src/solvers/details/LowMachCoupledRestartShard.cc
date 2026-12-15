/** @file LowMachCoupledRestartShard.cc
 * @brief v14 solver-shard encoding, decoding, and collective preflight.
 */
#include "solvers/details/LowMachCoupledRestart.hh"

#include "equations/CollectiveValidation.hh"
#include "geometry/GeometryEpoch.hh"
#include "geometry/GeometryExecutionGuard.hh"
#include "solvers/details/LowMachCoupledRestartDiagnostics.hh"
#include "solvers/details/LowMachCoupledRestartIo.hh"
#include "solvers/details/LowMachEqmomNative.hh"
#include "solvers/details/LowMachQbmmLawInputs.hh"
#include "solvers/details/LowMachQbmmRestart.hh"
#include "solvers/details/LowMachQbmmState.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting::coupled_restart_detail
{
namespace
{
using IoWriter = coupled_restart_io::Writer;
using IoReader = coupled_restart_io::Reader;
using coupled_restart_io::geometry_fingerprint;
using coupled_restart_io::partition_fingerprint;
using coupled_restart_io::require;
using coupled_restart_io::require_uniform_bytes;
using low_mach_detail::acceleration_components;
using low_mach_detail::LO;
using Solver = LowMachMixtureSolver;
using Vector = Solver::Vector;
using Mesh = Solver::Mesh;
using PreparedRestore = Access::PreparedRestore;

void validate_motion_frame(const Mesh& mesh, const PlanarALEMeshMotionOptions& options, double elevation,
    const MeshMotionDiagnostics& diagnostics, std::span<const double> old_volumes, std::span<const double> new_volumes,
    std::span<const double> sweeps)
{
    const auto execution = acquire_mesh_execution(mesh);
    require(old_volumes.size() == mesh.num_local_cells() && new_volumes.size() == mesh.num_local_cells() &&
                sweeps.size() == mesh.num_faces(),
        "Coupled v14 planar frame widths differ from the receiving mesh.");
    const double dt = diagnostics.time_step;
    require(!diagnostics.trial_active && diagnostics.new_surface_elevation == elevation && dt >= 0 &&
                diagnostics.maximum_absolute_gcl_residual >= 0 && diagnostics.maximum_normalized_gcl_residual >= 0,
        "Coupled v14 planar diagnostics do not describe the accepted frame.");
    for (std::size_t c = 0; c < old_volumes.size(); ++c)
        require(old_volumes[c] > 0 && new_volumes[c] > 0, "Coupled v14 planar frame has nonpositive volumes.");
    if (dt == 0)
    {
        require(diagnostics.old_surface_elevation == elevation && std::ranges::equal(old_volumes, new_volumes) &&
                    std::ranges::all_of(sweeps, [](double rate) { return rate == 0; }),
            "Coupled v14 stationary planar frame has nonzero motion.");
        return;
    }
    for (std::size_t c = 0; c < mesh.num_owned_cells(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        double swept_rate = 0;
        for (const auto face : mesh.faces(cell))
            swept_rate += mesh.owner_cell(face) == cell ? sweeps[face] : -sweeps[face];
        const double volume_rate = (new_volumes[c] - old_volumes[c]) / dt;
        const double scale = std::max(std::abs(volume_rate), std::abs(swept_rate));
        require(std::isfinite(volume_rate) && std::isfinite(swept_rate) &&
                    std::abs(volume_rate - swept_rate) <=
                        options.gcl_absolute_tolerance + options.gcl_relative_tolerance * scale,
            "Coupled v14 planar frame violates the cellwise swept-volume identity.");
    }
}

void write_solver_cell(IoWriter& w, const Solver::CellState& cell, std::size_t phases, std::size_t species)
{
    w.vector(cell.velocity);
    w.number(cell.mechanical_pressure);
    w.word(cell.drift_velocity.size());
    for (const auto& dv : cell.drift_velocity)
        w.vector(dv);
    w.word(phases);
    for (std::size_t a = 0; a < phases; ++a)
    {
        const auto& ph = cell.phases[a];
        w.number(ph.absolute_pressure);
        w.number(ph.internal_energy);
        w.number(ph.temperature);
        require(ph.moles.size() == species, "Invalid cell species width during v14 serialization.");
        for (const double mol : ph.moles)
            w.number(mol);
        const bool has_n = a < cell.phase_numbers.size() && cell.phase_numbers[a].has_value();
        w.flag(has_n);
        if (has_n)
            w.number(*cell.phase_numbers[a]);
        const bool has_q = a < cell.qbmm_shape.size() && cell.qbmm_shape[a].has_value();
        w.flag(has_q);
        if (has_q)
        {
            w.number(cell.qbmm_shape[a]->H2);
            w.number(cell.qbmm_shape[a]->H3);
        }
        const bool has_kc = a < cell.qbmm_kinetic_closure.size() && cell.qbmm_kinetic_closure[a].has_value();
        w.flag(has_kc);
        if (has_kc)
        {
            const auto& kc = *cell.qbmm_kinetic_closure[a];
            w.word(kc.active_atoms);
            w.vector(kc.node_velocities[0]);
            w.vector(kc.node_velocities[1]);
            w.vector(kc.drift_momentum);
        }
        const bool has_eq = a < cell.eqmom_shape.size() && cell.eqmom_shape[a].has_value();
        w.flag(has_eq);
        if (has_eq)
        {
            const auto& eq = *cell.eqmom_shape[a];
            w.double_vector(eq.extra_scalars);
            w.word(eq.omitted_count_segment);
            w.word(eq.omitted_mass_moment_segment);
        }
        const bool has_dm =
            a < cell.eqmom_kinetic_drift_momentum.size() && cell.eqmom_kinetic_drift_momentum[a].has_value();
        w.flag(has_dm);
        if (has_dm)
            w.vector(*cell.eqmom_kinetic_drift_momentum[a]);
    }
    w.word(cell.eqmom_kinetic_drift_momentum.size());
    w.double_vector(cell.qbmm_kinetic_eos_volumes);
    w.optional_number(cell.turbulent_kinetic_energy);
    w.optional_number(cell.specific_dissipation_rate);
}

void read_solver_cell(IoReader& r, Solver::CellState& cell, const Solver::Options& options,
    std::span<const std::shared_ptr<const MixtureThermodynamics>> providers, std::size_t species, bool has_turbulence)
{
    const auto phases = providers.size();
    cell.velocity = r.vector();
    cell.mechanical_pressure = r.number();
    const std::size_t nd = r.bounded_count(3 * coupled_restart_io::word_size);
    cell.drift_velocity.resize(nd);
    for (auto& dv : cell.drift_velocity)
        dv = r.vector();
    const std::size_t np = r.word();
    require(np == phases, "Coupled v14 cell phase count differs.");
    cell.phases.resize(phases);
    cell.phase_numbers.resize(phases);
    cell.qbmm_shape.resize(options.qbmm_families.size());
    if (uses_qbmm_kinetic_transport(options.qbmm_model))
        cell.qbmm_kinetic_closure.resize(phases);
    if (!options.eqmom_families.empty())
        cell.eqmom_shape.resize(options.eqmom_families.size());
    std::vector<std::optional<Vector>> drift_mom(phases);
    for (std::size_t a = 0; a < phases; ++a)
    {
        auto& ph = cell.phases[a];
        ph.thermodynamics = providers[a];
        ph.absolute_pressure = r.number();
        ph.internal_energy = r.number();
        ph.temperature = r.number();
        ph.moles.resize(species);
        for (double& mol : ph.moles)
        {
            mol = r.number();
            require(mol >= 0.0, "Negative species moles in coupled v14 restart.");
        }
        if (r.flag())
        {
            const double n = r.number();
            require(n >= 0.0, "Negative phase number in coupled v14 restart.");
            cell.phase_numbers[a] = n;
        }
        if (r.flag())
        {
            require(a < options.qbmm_families.size() && options.qbmm_families[a],
                "Unexpected QBMM shape in coupled v14 restart.");
            auto& qs = cell.qbmm_shape[a].emplace();
            qs.H2 = r.number();
            qs.H3 = r.number();
        }
        if (r.flag())
        {
            require(uses_qbmm_kinetic_transport(options.qbmm_model) && a < cell.qbmm_kinetic_closure.size(),
                "Unexpected kinetic closure in coupled v14 restart.");
            auto& kc = cell.qbmm_kinetic_closure[a].emplace(Solver::QbmmKineticClosure{});
            kc.active_atoms = r.word();
            require(kc.active_atoms <= kc.node_velocities.size(), "Invalid kinetic atom count.");
            kc.node_velocities[0] = r.vector();
            kc.node_velocities[1] = r.vector();
            kc.drift_momentum = r.vector();
        }
        if (r.flag())
        {
            require(a < options.eqmom_families.size() && options.eqmom_families[a],
                "Unexpected EQMOM shape in coupled v14 restart.");
            auto& eq = cell.eqmom_shape[a].emplace();
            eq.extra_scalars = r.double_vector();
            const std::uint64_t oc = r.word();
            const std::uint64_t om = r.word();
            const auto& schema = *options.eqmom_families[a];
            require(eq.extra_scalars.size() == schema.extra_scalar_count() && oc < schema.segments().size() &&
                        om < schema.segments().size(),
                "Invalid EQMOM compact shape dimensions or omission indices in v14 restart.");
            eq.omitted_count_segment = static_cast<std::uint32_t>(oc);
            eq.omitted_mass_moment_segment = static_cast<std::uint32_t>(om);
        }
        if (r.flag())
        {
            require(!options.eqmom_families.empty(), "Unexpected EQMOM drift momentum in coupled v14 restart.");
            drift_mom[a] = r.vector();
        }
    }
    const std::size_t dm_size = r.word();
    if (!options.eqmom_families.empty())
    {
        require(dm_size == phases, "Invalid EQMOM drift momentum vector width.");
        cell.eqmom_kinetic_drift_momentum = std::move(drift_mom);
    }
    else
        require(dm_size == 0, "Unexpected EQMOM drift momentum vector width.");
    cell.qbmm_kinetic_eos_volumes = r.double_vector();
    cell.turbulent_kinetic_energy = r.optional_number();
    cell.specific_dissipation_rate = r.optional_number();
    if (has_turbulence)
        require(cell.turbulent_kinetic_energy.has_value() && cell.specific_dissipation_rate.has_value() &&
                    *cell.turbulent_kinetic_energy >= options.turbulence.min_turbulent_kinetic_energy &&
                    *cell.specific_dissipation_rate >= options.turbulence.min_specific_dissipation_rate,
            "Coupled v14 restart turbulence cell state missing or below floor.");
    else
        require(!cell.turbulent_kinetic_energy.has_value() && !cell.specific_dissipation_rate.has_value(),
            "Coupled v14 laminar restart receiver rejected archived turbulence cell fields.");
}

void read_solver_frame(IoReader& r, const Mesh& mesh, const Solver::Options& options, PreparedRestore& out)
{
    const auto part_fp = r.word();
    require(part_fp == partition_fingerprint(mesh), "Coupled v14 partition or topology differs.");
    out.archived_geometry = r.word();
    out.state.time = r.number();
    out.state.revision = r.word();
    out.state.thermodynamic_pressure = r.number();
    out.saved_trial_nonce = r.word();
    (void) r.word(); // saved logical geometry
    require(out.state.time >= 0 && out.saved_trial_nonce > 0 &&
                out.saved_trial_nonce != std::numeric_limits<std::uint64_t>::max(),
        "Invalid coupled v14 solver frame.");

    const std::size_t fam_count = r.word();
    require(fam_count == options.qbmm_families.size(), "Coupled v14 QBMM family layout count differs.");
    out.state.qbmm_families.resize(fam_count);
    for (std::size_t a = 0; a < fam_count; ++a)
    {
        const bool present = r.flag();
        require(present == bool(options.qbmm_families[a]), "Coupled v14 QBMM family binding differs.");
        if (present)
        {
            auto& st = out.state.qbmm_families[a].emplace();
            st.catalog_fingerprint = r.word();
            st.family_fingerprint = r.word();
            st.mass_scale_kg = r.number();
            require(st == LowMachMixtureSolver::qbmm_family_stamp(*options.qbmm_families[a]),
                "Coupled v14 QBMM family stamp differs.");
        }
    }
}

void read_controller_provenance(IoReader& r, bool controller_active,
    const std::optional<std::array<double, 3>>& active_body_acceleration, PreparedRestore& out)
{
    if (r.flag())
    {
        const auto v = r.vector();
        require(!controller_active || active_body_acceleration == acceleration_components(v),
            "Coupled v14 body acceleration differs from active controller.");
    }
    else
        require(!controller_active || !active_body_acceleration.has_value(),
            "Coupled v14 archive lacks controller body acceleration.");
    if (r.flag())
        out.count_only_body_acceleration = acceleration_components(r.vector());
    out.explicit_family_force_recorded = r.flag();
    out.count_only_force_provenance_recorded = r.flag();
    out.qbmm_legacy_default_only = r.flag();
    if (r.flag())
        out.accepted_qbmm_controller = r.word();
}

std::span<const std::byte> read_planar_frame(
    IoReader& r, const Mesh& mesh, const Solver::PlanarMotion* motion, PreparedRestore& out)
{
    out.has_motion = r.flag();
    require(out.has_motion == (motion != nullptr), "Coupled v14 planar motion presence differs.");
    if (out.has_motion)
    {
        out.surface_elevation = r.number();
        out.motion_old_volumes = r.double_vector();
        out.motion_new_volumes = r.double_vector();
        out.motion_swept_rates = r.double_vector();
        const auto remaining = r.remaining;
        out.motion_diagnostics = read_motion_diagnostics(r);
        const auto diagnostics_bytes = remaining.first(remaining.size() - r.remaining.size());
        validate_motion_frame(mesh, motion->options(), out.surface_elevation, out.motion_diagnostics,
            out.motion_old_volumes, out.motion_new_volumes, out.motion_swept_rates);
        return diagnostics_bytes;
    }
    return {};
}

// A portable interval can retain balances, never process-local raw receipts.
void read_qbmm_history(IoReader& r, auto& publication, std::uint64_t saved_trial_nonce)
{
    publication.origin = LowMachMixtureSolver::QbmmStateOrigin::PortableRestart;
    (void) r.word(); // origin
    using History = Solver::QbmmReceiptHistory;
    publication.history = static_cast<History>(r.word());
    require(publication.history == History::NoInterval ||
                publication.history == History::UnavailableAfterPortableRestart ||
                publication.history == History::UnavailableAfterCountOnlyMigration,
        "Coupled v14 QBMM history claims unavailable raw receipts.");
    publication.archived_generation = r.flag() ? r.word() : saved_trial_nonce;
    publication.shape_diagnostics_version = r.word();
    if (r.flag())
    {
        auto& wi = publication.planar_wall_interval.emplace();
        wi.old_surface = r.number();
        wi.new_surface = r.number();
        wi.time_step = r.number();
    }
    if (r.flag())
    {
        auto& fi = publication.forced_family_interval.emplace();
        fi.old_time = r.number();
        fi.time_step = r.number();
        fi.local_body = r.vector();
        fi.local_other = r.vector();
        fi.local_external = r.vector();
    }
}

void validate_solver_shard(const Mesh& mesh, const Solver::Options& options, PreparedRestore& out,
    const std::function<void(const Solver::State&)>& validate_cells)
{
    const auto execution = acquire_mesh_execution(mesh);
    qbmm_detail::validate_state(options, out.state);
    for (const auto& cell : out.state.cells)
    {
        eqmom_native_detail::validate_accepted_stock(options, cell);
        qbmm_native_law_detail::validate_kinetic_closure(options, mesh, cell);
    }
    qbmm_restart_detail::validate_restart_cells(
        mesh, options, out.state, out.has_motion, false, out.motion_new_volumes);
    // Escape is a separate population flux. The carrier still follows the wall.
    for (std::size_t f = 0; f < out.face_flux.size(); ++f)
        if (mesh.is_geometry_exterior_face(static_cast<LO>(f)))
            require(out.face_flux[f] == (out.has_motion ? out.motion_swept_rates[f] : 0.),
                "Coupled v14 exterior carrier flux differs from the accepted wall motion.");
    if (validate_cells)
        validate_cells(out.state);
}

void require_uniform_solver_frame(const Mesh& mesh, const PreparedRestore& out,
    std::span<const std::byte> global_diag_bytes, std::span<const std::byte> motion_diag_bytes,
    std::span<const std::byte> qbmm_metadata)
{
    require_uniform_bytes(mesh, global_diag_bytes, "Coupled v14 flow diagnostics disagree across ranks");
    require_uniform_bytes(mesh, motion_diag_bytes, "Coupled v14 motion diagnostics disagree across ranks");
    require_uniform_bytes(mesh, qbmm_metadata, "Coupled v14 QBMM interval metadata disagree across ranks");
    if (out.publication)
    {
        collective_detail::require_uniform_value(
            mesh, static_cast<int>(out.publication->history), "Coupled v14 QBMM receipt history");
        collective_detail::require_uniform_value(
            mesh, *out.publication->archived_generation, "Coupled v14 QBMM archived provenance");
        collective_detail::require_uniform_value(
            mesh, out.publication->shape_diagnostics_version, "Coupled v14 QBMM shape diagnostics version");
    }
    collective_detail::require_uniform_value(mesh, out.state.time, "Coupled v14 accepted time");
    collective_detail::require_uniform_value(mesh, out.state.revision, "Coupled v14 accepted revision");
    collective_detail::require_uniform_value(
        mesh, out.state.thermodynamic_pressure, "Coupled v14 thermodynamic pressure");
    collective_detail::require_uniform_value(mesh, out.saved_trial_nonce, "Coupled v14 trial generation");
    if (out.has_motion)
        collective_detail::require_uniform_value(mesh, out.surface_elevation, "Coupled v14 surface elevation");
}
} // namespace

std::vector<std::byte> Access::serialize_solver_shard(
    const LowMachMixtureSolver& solver, const LowMachMixtureSolver::PlanarMotion* motion)
{
    const auto& d = *solver.d;
    const auto& mesh = *d.mesh;
    const auto& state = d.accepted;
    IoWriter qbmm_metadata;

    collective_detail::collective_local_validation(mesh, "Coupled v14 solver serialization state",
        [&]
        {
            require(d.initialized && d.epoch == mesh_geometry_epoch(mesh),
                "Coupled v14 restart requires an initialized solver on its current accepted geometry.");
            require(d.trial_nonce != 0 && d.trial_nonce != std::numeric_limits<std::uint64_t>::max(),
                "Coupled v14 restart generation is invalid or exhausted.");
            require(!motion || (motion->mesh_ptr().get() == d.mesh.get() && !motion->has_active_trial()),
                "Coupled v14 planar restart requires an idle motion authority on the live mesh.");
            qbmm_detail::validate_state(d.options, state);
            for (const auto& cell : state.cells)
                eqmom_native_detail::validate_accepted_stock(d.options, cell);
            if (d.turbulence)
                require(
                    bool(d.turbulence->accepted_candidate()), "Coupled v14 restart lacks accepted turbulence state.");
            if (d.qbmm_publication)
            {
                const auto& pub = *d.qbmm_publication;
                qbmm_metadata.flag(pub.balances.has_value());
                if (pub.balances)
                    write_qbmm_balances(qbmm_metadata, *pub.balances);
                qbmm_metadata.flag(bool(pub.controller_diagnostics));
                if (pub.controller_diagnostics)
                    write_qbmm_controller(qbmm_metadata, *pub.controller_diagnostics);
            }
        });
    require_uniform_bytes(mesh, qbmm_metadata.bytes, "Coupled v14 QBMM interval metadata disagree across ranks");

    double surface = 0.;
    Solver::PlanarMotionFrame frame{};
    if (motion)
    {
        surface = motion->snapshot().surface_elevation();
        frame = solver.capture_planar_motion_frame(*motion, true);
    }
    // No communicator operations inside the writer. A failed geometry query or
    // allocation must reach the same error boundary before image checksumming.
    IoWriter w;
    collective_detail::collective_local_validation(mesh, "Coupled v14 solver shard serialization",
        [&]
        {
            const auto execution = acquire_mesh_execution(mesh);
            w.word(partition_fingerprint(mesh));
            w.word(geometry_fingerprint(mesh, motion != nullptr));
            w.number(state.time);
            w.word(state.revision);
            w.number(state.thermodynamic_pressure);
            w.word(d.trial_nonce);
            w.word(d.logical_geometry);

            w.word(state.qbmm_families.size());
            for (const auto& st : state.qbmm_families)
            {
                w.flag(st.has_value());
                if (st)
                {
                    w.word(st->catalog_fingerprint);
                    w.word(st->family_fingerprint);
                    w.number(st->mass_scale_kg);
                }
            }

            w.flag(d.active_body_acceleration.has_value());
            if (d.active_body_acceleration)
                w.vector(Vector(*d.active_body_acceleration));
            w.flag(d.accepted_count_only_body_acceleration.has_value());
            if (d.accepted_count_only_body_acceleration)
                w.vector(Vector(*d.accepted_count_only_body_acceleration));
            w.flag(d.explicit_family_force_recorded);
            w.flag(d.count_only_force_provenance_recorded);
            w.flag(d.qbmm_legacy_default_only);
            w.flag(d.accepted_qbmm_controller.has_value());
            if (d.accepted_qbmm_controller)
                w.word(*d.accepted_qbmm_controller);

            w.flag(motion != nullptr);
            if (motion)
            {
                w.number(surface);
                w.double_vector(frame.old_volumes);
                w.double_vector(frame.new_volumes);
                w.double_vector(frame.swept_rates);
                write_motion_diagnostics(w, frame.diagnostics);
            }

            w.flag(bool(d.qbmm_publication));
            if (d.qbmm_publication)
            {
                const auto& pub = *d.qbmm_publication;
                w.word(static_cast<std::uint64_t>(pub.origin));
                const auto history = pub.history == Solver::QbmmReceiptHistory::Available
                                         ? Solver::QbmmReceiptHistory::UnavailableAfterPortableRestart
                                         : pub.history;
                w.word(static_cast<std::uint64_t>(history));
                w.flag(pub.archived_generation.has_value());
                if (pub.archived_generation)
                    w.word(*pub.archived_generation);
                w.word(pub.shape_diagnostics_version);
                w.flag(pub.planar_wall_interval.has_value());
                if (pub.planar_wall_interval)
                {
                    w.number(pub.planar_wall_interval->old_surface);
                    w.number(pub.planar_wall_interval->new_surface);
                    w.number(pub.planar_wall_interval->time_step);
                }
                w.flag(pub.forced_family_interval.has_value());
                if (pub.forced_family_interval)
                {
                    w.number(pub.forced_family_interval->old_time);
                    w.number(pub.forced_family_interval->time_step);
                    w.vector(pub.forced_family_interval->local_body);
                    w.vector(pub.forced_family_interval->local_other);
                    w.vector(pub.forced_family_interval->local_external);
                }
                w.blob(qbmm_metadata.bytes);
            }

            const std::size_t nc = mesh.num_owned_cells();
            const std::size_t nf = mesh.num_owned_faces();
            w.word(nc);
            w.word(nf);
            const std::size_t phases = d.eos.size();
            const std::size_t species = d.eos.front()->catalog().species().size();
            for (std::size_t c = 0; c < nc; ++c)
                write_solver_cell(w, state.cells[c], phases, species);

            for (std::size_t f = 0; f < nf; ++f)
                w.number(d.flux.owned_value(static_cast<LO>(f)));

            w.flag(bool(d.turbulence));
            if (d.turbulence)
                write_turbulence_candidate(w, *d.turbulence->accepted_candidate());

            IoWriter global_diag;
            write_global_diagnostics(global_diag, d.diagnostics);
            w.blob(global_diag.bytes);
            write_vessel_face_receipts(w, d.diagnostics);
        });
    return std::move(w.bytes);
}

Access::PreparedRestore Access::preflight_solver_shard(const LowMachMixtureSolver& solver,
    const LowMachMixtureSolver::PlanarMotion* motion, std::span<const std::byte> shard,
    const std::function<void(const LowMachMixtureSolver::State&)>& validate_cells)
{
    const auto& d = *solver.d;
    const auto& mesh = *d.mesh;
    const std::size_t phases = d.eos.size();
    const std::size_t species = d.eos.front()->catalog().species().size();

    PreparedRestore out{};
    std::span<const std::byte> global_diag_bytes, motion_diag_bytes, qbmm_metadata;
    std::shared_ptr<Solver::QbmmPublication> publication;

    // Finish local decoding and physical validation before agreeing on the replicated fields.
    collective_detail::collective_local_validation(mesh, "Coupled v14 solver shard preflight",
        [&]
        {
            require(
                d.trial_nonce != std::numeric_limits<std::uint64_t>::max(), "Coupled v14 solver generation exhausted.");
            require(d.epoch == mesh_geometry_epoch(mesh),
                "Coupled v14 restore requires solver on current accepted geometry.");
            require(!motion || (motion->mesh_ptr().get() == d.mesh.get() && !motion->has_active_trial()),
                "Coupled v14 planar restore requires its idle motion authority.");

            const auto execution = acquire_mesh_execution(mesh);
            IoReader r(shard);
            read_solver_frame(r, mesh, d.options, out);
            read_controller_provenance(r, d.controller_active, d.active_body_acceleration, out);
            motion_diag_bytes = read_planar_frame(r, mesh, motion, out);

            if (r.flag())
            {
                auto pub = std::make_shared<Solver::QbmmPublication>();
                read_qbmm_history(r, *pub, out.saved_trial_nonce);
                qbmm_metadata = r.blob();
                publication = std::move(pub);
            }

            const std::size_t nc = r.word();
            const std::size_t nf = r.word();
            require(nc == mesh.num_owned_cells() && nf == mesh.num_owned_faces(),
                "Coupled v14 cell or face count differs from receiving partition.");
            out.state.cells.resize(nc);
            for (auto& cell : out.state.cells)
                read_solver_cell(r, cell, d.options, d.eos, species, bool(d.turbulence));

            out.face_flux.resize(nf);
            for (double& fval : out.face_flux)
                fval = r.number();

            const bool has_turb = r.flag();
            require(has_turb == bool(d.turbulence), "Coupled v14 turbulence attachment differs.");
            if (has_turb)
                out.turbulence_candidate = read_turbulence_candidate(r, nc);

            global_diag_bytes = r.blob();
            IoReader diag_reader(global_diag_bytes);
            out.diagnostics = read_global_diagnostics(diag_reader, phases, species);
            require(diag_reader.remaining.empty(), "Trailing bytes in coupled v14 global diagnostics.");
            if (publication)
            {
                IoReader metadata(qbmm_metadata);
                if (metadata.flag())
                    publication->balances = read_qbmm_balances(metadata, out.diagnostics, d.eos.front()->catalog());
                if (metadata.flag())
                    publication->controller_diagnostics = read_qbmm_controller(metadata, out.diagnostics, phases);
                require(metadata.remaining.empty(), "Trailing bytes in coupled v14 QBMM interval metadata.");
                out.publication = std::move(publication);
            }
            require((out.publication && out.publication->balances.has_value()) ==
                        (!d.options.qbmm_families.empty() && out.diagnostics.correctors > 0),
                "Coupled v14 QBMM balance presence differs from the accepted interval.");
            if (out.diagnostics.turbulence && out.turbulence_candidate)
                out.diagnostics.turbulence->cells = out.turbulence_candidate->diagnostics.cells;
            read_vessel_face_receipts(r, out.diagnostics, nf);
            require(r.remaining.empty(), "Trailing bytes in coupled v14 solver shard.");
            validate_solver_shard(mesh, d.options, out, validate_cells);
        });

    require_uniform_solver_frame(mesh, out, global_diag_bytes, motion_diag_bytes, qbmm_metadata);
    return out;
}
} // namespace SimpleFluid::Reacting::coupled_restart_detail
