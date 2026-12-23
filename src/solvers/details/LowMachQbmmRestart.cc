/** @file LowMachQbmmRestart.cc
 * @brief Validate, stage and publish portable QBMM restarts and count-only migration.
 */
#include "solvers/details/qbmm_restart/Archive.hh"

#include "equations/CollectiveValidation.hh"
#include "geometry/GeometryExecutionGuard.hh"
#include "solvers/details/LowMachQbmmControllerRestart.hh"
#include "solvers/details/LowMachQbmmLawInputs.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "solvers/details/LowMachViscousMomentum.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <variant>

namespace SimpleFluid::Reacting
{
using namespace qbmm_restart_detail;
using low_mach_detail::acceleration_components;
using low_mach_detail::acceleration_vector;
using low_mach_detail::LO;
using qbmm_report_detail::qbmm_archived_native_balances;

/** Decoded fields stay private until local, cross-rank and geometric checks all pass. */
struct LowMachMixtureSolver::Implementation::QbmmDecoder : private ArchiveMode
{
    LowMachMixtureSolver& solver;
    Implementation* const d;
    const Mesh& mesh;
    PlanarMotion* motion;
    const ControllerLease* controller;
    const ControllerRestartDiagnostics* controller_diagnostics;
    State candidate;
    Diagnostics statistics;
    std::vector<double> face_flux;
    std::optional<std::uint64_t> controller_signature;
    std::shared_ptr<const QbmmPublication> publication;
    RestartModel model{};
    std::uint64_t version = 0, saved_generation = 0, checksum = 0, image_checksum = 0;
    std::uint64_t accepted_geometry = 0, motion_configuration = 0, controller_history = 0;
    std::uint64_t physical_fingerprint = 0;
    std::uint64_t controller_binding = 0, pool_configuration = 0, capillary_configuration = 0;
    double surface = 0, old_cap = 0;
    std::optional<PlanarWallInterval> wall_interval;
    std::optional<ForcedFamilyInterval> forced_interval;
    bool legacy_default_only = false;

    QbmmDecoder(LowMachMixtureSolver& owner, PlanarMotion* geometry, const ControllerLease* lease,
        const ControllerRestartDiagnostics* diagnostics)
        : ArchiveMode(
              owner.d->options, *owner.d->mesh, geometry != nullptr, owner.d->active_body_acceleration.has_value()),
          solver(owner), d(owner.d.get()), mesh(*d->mesh), motion(geometry), controller(lease),
          controller_diagnostics(diagnostics)
    {
        statistics.family_transport = d->options.qbmm_model.family_transport;
    }

    void run(std::span<const std::byte> payload, std::string_view target_identity, std::uint64_t target_revision)
    {
        collective_detail::require_uniform_value(mesh, int(motion != nullptr), "QBMM restart receiving geometry mode");
        collective_detail::collective_local_validation(
            mesh, "QBMM restart decoding", [&] { decode_shard(payload, target_identity, target_revision); });
        const auto generation = agree_on_image();
        if (motion)
            publish_planar(generation);
        else
            publish_fixed(generation);
        publish_provenance();
    }

private:
    void decode_shard(
        std::span<const std::byte> payload, std::string_view target_identity, std::uint64_t target_revision)
    {
        check(d->trial_nonce != std::numeric_limits<std::uint64_t>::max() && (!count_only || planar_forced_implicit) &&
                  (motion || (d->logical_geometry == 0 && !d->active_controller_motion)) &&
                  d->epoch == mesh_geometry_epoch(mesh),
            "QBMM restart target requires QBMM configuration on its current accepted geometry.");
        if (motion)
        {
            d->validate_planar_controller_authority(*motion);
            check(motion->mesh_ptr().get() == d->mesh.get() && !motion->has_active_trial() &&
                      (!d->accepted_planar_motion || d->accepted_planar_motion == motion->d_authority) &&
                      (!d->active_body_acceleration || planar_forced || planar_capillary) &&
                      (!explicit_family || planar_linear || planar_kinetic) &&
                      d->logical_geometry != std::numeric_limits<std::uint64_t>::max(),
                "Planar QBMM restart requires its live idle motion authority and compatible force configuration.");
            motion_configuration = restart_planar_configuration_fingerprint(*motion, target_identity, target_revision);
        }
        check(payload.size() >= 2 * restart_word_size, "Truncated QBMM restart checksum.");
        RestartReader end(payload.last(2 * restart_word_size));
        end(checksum, image_checksum);
        const auto body = payload.first(payload.size() - 2 * restart_word_size);
        check(restart_checksum(body) == checksum, "QBMM restart data checksum differs.");
        RestartReader reader(body);
        read_policy(reader);
        read_geometry(reader);
        const auto& catalog = d->eos.front()->catalog();
        const auto phases = d->eos.size(), species = catalog.species().size();
        read_binding(reader, catalog, phases, species);
        read_fields(reader, phases, species);
        read_diagnostics(reader, body, catalog, phases, species);
    }

    void read_policy(RestartReader& reader)
    {
        reader.expect(qbmm_restart_magic, "Invalid QBMM restart signature.");
        reader(version);
        check(bool(version & physical_walls_version_flag) == physical_walls,
            "QBMM restart wall momentum policy differs from its receiver.");
        version &= ~physical_walls_version_flag;
        if (physical_walls)
            reader.expect_bytes(restart_wall_momentum_binding(d->options, d->eos).bytes,
                "QBMM restart viscous wall or material-law configuration differs.");
        const auto payload_type = decode_restart_payload(version, reader);
        check((version == qbmm_capillary_restart_version || is_planar_capillary_kinetic_payload(payload_type)) ==
                  capillary,
            "QBMM restart capillary configuration requires a matching capillary payload.");
        check(!is_linear_payload(payload_type) || !linear || is_planar_linear_payload(payload_type) || planar_linear ||
                  payload_type == type,
            "QBMM restart linear slope limiter differs.");
        check(payload_type == type,
            "QBMM restart payload is incompatible with the receiving geometry or transport mode.");
        if (planar_kinetic)
        {
            const auto header = restart_planar_kinetic_configuration(d->options, d->eos);
            reader.expect_bytes(header.bytes,
                "Planar kinetic QBMM restart controls, ordered node-slip laws or physical providers differ.");
            physical_fingerprint = restart_checksum(header.bytes);
            if (planar_forced)
            {
                check(controller && controller->reacting_source_authority && d->active_qbmm_controller,
                    "Planar forced kinetic QBMM restart requires its bound reacting controller.");
                reader(statistics.body_acceleration_m_per_s2.emplace());
                restart_forced_family_impulses(reader, statistics, forced_interval, true);
            }
        }
        else if (capillary)
        {
            const auto header = restart_capillary_configuration(d->options, d->eos, planar_capillary);
            reader.expect_bytes(header.bytes, "QBMM restart capillary basis, laws or physical providers differ.");
            capillary_configuration = restart_checksum(header.bytes);
            bool has_force = false;
            reader(has_force);
            if (has_force)
                reader(statistics.body_acceleration_m_per_s2.emplace());
            restart_forced_family_impulses(reader, statistics, forced_interval, has_force);
        }
        else if (pool_conversion)
        {
            const auto header = restart_pool_configuration(d->options, d->eos, type);
            reader.expect_bytes(
                header.bytes, "QBMM restart BulkGas pool, closure laws or advancement controls differ.");
            pool_configuration = restart_checksum(header.bytes);
            if (forced_pool)
            {
                reader(statistics.body_acceleration_m_per_s2.emplace());
                restart_forced_family_impulses(reader, statistics, forced_interval, true);
            }
        }
        else if (planar_linear && !planar_forced)
        {
            reader.expect(qbmm_planar_linear_transport_revision, "QBMM restart planar linear algorithm differs.");
            reader.expect(restart_advance_controls(d->options), "QBMM restart advancement controls differ.");
        }
        else if (planar_forced)
        {
            check(controller && controller->reacting_source_authority && d->active_qbmm_controller,
                "Planar forced QBMM restart requires its bound reacting controller.");
            if (planar_linear)
                reader.expect(
                    qbmm_planar_forced_linear_restart_revision, "QBMM restart planar forced linear algorithm differs.");
            else
                reader.expect(qbmm_planar_forced_implicit_restart_revision,
                    "QBMM restart planar forced implicit algorithm differs.");
            physical_fingerprint = restart_planar_forced_fingerprint(d->options, d->eos, planar_linear);
            reader.expect(physical_fingerprint, "Planar forced QBMM restart advancement controls or providers differ.");
            reader(statistics.body_acceleration_m_per_s2.emplace());
            restart_forced_family_impulses(reader, statistics, forced_interval, true);
        }
        else if (version == qbmm_tagged_restart_version)
        {
            bool has_force = false;
            Vector force{};
            reader(has_force, force);
            check(has_force || ((axial_kinetic || fixed_tvd_mc) && force == Vector{}),
                "QBMM restart has an invalid supplied acceleration record.");
            if (has_force)
                statistics.body_acceleration_m_per_s2 = force;
            reader.expect(kinetic ? balanced_kinetic_pressure_revision : balanced_linear_pressure_revision,
                "QBMM restart pressure algorithm differs.");
            reader.expect(kinetic ? forced_kinetic_thermal_revision : forced_linear_thermal_revision,
                "QBMM restart thermal algorithm differs.");
            reader.expect(restart_advance_controls(d->options), "QBMM restart advancement controls differ.");
            if (has_force || axial_kinetic)
                physical_fingerprint = restart_forced_physical_fingerprint(
                    d->options, d->eos, d->options.qbmm_model.family_transport, axial_kinetic);
            reader.expect(physical_fingerprint, "Tagged QBMM restart physical provider binding differs.");
            restart_forced_family_impulses(reader, statistics, forced_interval, has_force);
        }
    }

    void read_geometry(RestartReader& reader)
    {
        const bool records_force = explicit_family || pool_conversion || planar_forced || capillary;
        if (records_force && d->explicit_family_force_recorded)
            check(d->diagnostics.body_acceleration_m_per_s2 == statistics.body_acceleration_m_per_s2,
                "QBMM restart body acceleration differs from the accepted configuration.");
        if (records_force && d->controller_active)
            check(d->active_body_acceleration == acceleration_components(statistics.body_acceleration_m_per_s2),
                "QBMM restart body acceleration differs from the receiving controller.");
        qbmm_detail::validate_capability(d->options, mesh, motion != nullptr,
            records_force ? statistics.body_acceleration_m_per_s2 : acceleration_vector(d->active_body_acceleration));
        if (statistics.body_acceleration_m_per_s2)
            d->validate_forced_linear_geometry();
        if (motion)
        {
            reader(accepted_geometry);
            reader.expect(motion_configuration, "QBMM restart reference geometry, options or target law differs.");
            reader.expect(restart_ordered_maps_fingerprint(mesh), "QBMM restart ordered native maps differ.");
            reader(surface);
        }
        else
            reader.expect(restart_partition_fingerprint(mesh), "QBMM restart mesh geometry or partition differs.");
        if (axial_kinetic || (capillary && !planar_capillary))
            reader.expect(restart_ordered_maps_fingerprint(mesh), "QBMM restart ordered native maps differ.");
        reader.expect(restart_schema_fingerprint(d->options, d->eos), "QBMM restart phase or EOS schema differs.");
    }

    void read_binding(RestartReader& reader, const SpeciesCatalog& catalog, size_t phases, size_t species)
    {
        reader.expect(catalog.fingerprint(), "QBMM restart ordered species catalog differs.");
        reader.expect(phases, "QBMM restart phase count differs.");
        reader.expect(species, "QBMM restart species count differs.");
        reader.expect(mesh.num_owned_cells(), "QBMM restart owned cell count differs.");
        reader.expect(mesh.num_owned_faces(), "QBMM restart owned face count differs.");
        reader(candidate.thermodynamic_pressure, candidate.time, candidate.revision, saved_generation);
        check(saved_generation != 0 && saved_generation != std::numeric_limits<std::uint64_t>::max(),
            "QBMM restart generation is invalid or exhausted.");
        if (version >= 4)
        {
            bool coupled = false;
            std::uint64_t signature = 0;
            reader(coupled, signature);
            check(coupled || signature == 0, "Invalid QBMM restart controller stamp.");
            if (coupled)
                controller_signature = signature;
        }
        const bool capillary_standalone =
            capillary && !controller_signature && !statistics.body_acceleration_m_per_s2 && controller &&
            controller->reacting_source_authority && d->active_qbmm_controller &&
            (!d->accepted_qbmm_controller || d->active_qbmm_controller == d->accepted_qbmm_controller);
        if (capillary)
        {
            check(!d->accepted_qbmm_controller || d->accepted_qbmm_controller == controller_signature ||
                      capillary_standalone,
                "QBMM capillary restart controller differs from the accepted configuration.");
            check(!statistics.body_acceleration_m_per_s2 || controller_signature,
                "Forced QBMM capillary restart lacks its controller signature.");
        }
        else if (pool_conversion)
            check(!d->accepted_qbmm_controller || controller_signature == d->accepted_qbmm_controller,
                "QBMM pool restart controller signature differs from the accepted configuration.");
        else if (planar_kinetic)
            check(!d->accepted_qbmm_controller || controller_signature == d->accepted_qbmm_controller,
                "Planar kinetic QBMM restart controller differs from the accepted configuration.");
        if (axial_kinetic || fixed_tvd_mc)
        {
            const auto& force = statistics.body_acceleration_m_per_s2;
            check(!force || controller_signature, "Forced QBMM restart lacks its controller signature.");
            // require_controller has authenticated the lease. Only the controller that owns the
            // accepted history can explicitly replace it with a compatible standalone state.
            const bool standalone_rollback = !controller_signature && !force && controller &&
                                             controller->reacting_source_authority && d->active_qbmm_controller &&
                                             d->active_qbmm_controller == d->accepted_qbmm_controller;
            check(!d->accepted_qbmm_controller || controller_signature == d->accepted_qbmm_controller ||
                      standalone_rollback,
                "QBMM restart controller signature differs from the accepted configuration.");
        }
        if (axial_kinetic || capillary || planar_kinetic)
        {
            const auto& force = statistics.body_acceleration_m_per_s2;
            check(!planar_kinetic || !force || controller_signature,
                "Forced planar kinetic QBMM restart lacks its controller signature.");
            controller_binding = restart_fixed_controller_binding(controller_signature, force,
                capillary && !planar_kinetic ? capillary_configuration : physical_fingerprint);
            reader.expect(controller_binding, "QBMM restart force and controller binding differs.");
        }
        else if (statistics.body_acceleration_m_per_s2)
        {
            check(controller_signature.has_value(), "Forced QBMM restart lacks its controller signature.");
            check(!d->has_forced_family_provenance() || controller_signature == d->accepted_qbmm_controller,
                "QBMM restart controller signature differs from the accepted forced explicit configuration.");
            reader.expect(restart_force_binding(*controller_signature, *statistics.body_acceleration_m_per_s2,
                              forced_pool ? pool_configuration : physical_fingerprint),
                "QBMM restart force and controller binding differ.");
        }
        // Old images have no model stamp. In particular, a numerically zero
        // supplied drift does not make SuppliedPhaseSlip a legacy model.
        model = restart_model_code(d->options);
        if (version >= 5)
        {
            reader.expect(static_cast<std::uint64_t>(model), "QBMM restart transport or velocity model differs.");
            reader(legacy_default_only);
        }
        else
            legacy_default_only = true;
        if (legacy_default_only)
        {
            check(!planar_forced && !capillary && !planar_kinetic,
                "Tagged QBMM restart cannot carry legacy-only provenance.");
            validate_legacy_restart_model(d->options);
        }
        if (kinetic && !planar_kinetic)
            reader.expect(restart_kinetic_policy_fingerprint(d->options),
                "QBMM restart kinetic CFL, substep cap or ordered node-slip law differs.");
        if (linear)
        {
            reader.expect(tvd_mc ? qbmm_linear_tvd_mc_revision : qbmm_linear_transport_revision,
                "QBMM restart linear transport revision differs.");
            double cfl = 0.;
            int substeps = 0;
            reader(cfl, substeps);
            const auto& linear_model = d->options.qbmm_model;
            check(cfl == linear_model.linear_cfl && substeps == linear_model.maximum_linear_substeps,
                "QBMM restart linear CFL or substep cap differs.");
            if (retains_linear_controller || capillary)
                reader.expect(static_cast<std::uint64_t>(linear_model.linear_slope_limiter),
                    "QBMM restart linear slope limiter differs.");
        }
        check(!legacy_default_only || !d->controller_active || d->active_legacy_compatible,
            "Legacy QBMM restart requires default force and constitutive-law configuration.");
        check((!motion && !d->controller_active) || capillary_standalone ||
                  ((axial_kinetic || fixed_tvd_mc) && !controller_signature) ||
                  d->active_qbmm_controller == controller_signature,
            "QBMM restart target has a different or unrecorded coupled source configuration.");
    }

    void read_fields(RestartReader& reader, size_t phases, size_t species)
    {
        candidate.qbmm_families.resize(d->options.qbmm_families.size());
        for (auto& stamp : candidate.qbmm_families)
        {
            bool present = false;
            reader(present);
            if (present)
            {
                stamp.emplace();
                reader(stamp->catalog_fingerprint, stamp->family_fingerprint, stamp->mass_scale_kg);
            }
        }
        const auto remaining_words = reader.remaining_size() / restart_word_size;
        const auto cells = mesh.num_owned_cells(), faces = mesh.num_owned_faces();
        check(faces <= remaining_words, "QBMM restart lacks face history.");
        if (cells != 0)
        {
            const auto cell_words = (remaining_words - faces) / cells;
            check(cell_words >= 4, "QBMM restart lacks cell velocity or mechanical pressure.");
            const auto phase_words = (cell_words - 4) / phases;
            check(phase_words >= 8 && phase_words - 8 >= species, "QBMM restart lacks phase inventory.");
        }
        candidate.cells.resize(cells);
        for (auto& cell : candidate.cells)
        {
            reader(cell.velocity, cell.mechanical_pressure);
            cell.phases.resize(phases);
            cell.drift_velocity.resize(phases);
            cell.phase_numbers.resize(phases);
            cell.qbmm_shape.resize(d->options.qbmm_families.size());
            if (kinetic)
            {
                cell.qbmm_kinetic_closure.resize(phases);
                cell.qbmm_kinetic_eos_volumes.resize(phases);
            }
            for (size_t a = 0; a < phases; ++a)
            {
                auto& phase = cell.phases[a];
                phase.thermodynamics = d->eos[a];
                phase.moles.resize(species);
                reader(phase.absolute_pressure, phase.internal_energy, phase.temperature, cell.drift_velocity[a]);
                if (kinetic)
                    reader(cell.qbmm_kinetic_eos_volumes[a]);
                for (double& moles : phase.moles)
                    reader(moles);
                bool present = false;
                reader(present);
                if (present)
                    reader(cell.phase_numbers[a].emplace());
                reader(present);
                if (present)
                {
                    check(!count_only, "Planar forced count-only restart has an unexpected QBMM shape.");
                    auto& shape = cell.qbmm_shape[a].emplace();
                    reader(shape.H2, shape.H3);
                    if (kinetic)
                    {
                        auto& closure =
                            cell.qbmm_kinetic_closure[a].emplace(LowMachMixtureSolver::QbmmKineticClosure{});
                        std::uint64_t active_atoms = 0;
                        reader(active_atoms, closure.node_velocities[0], closure.node_velocities[1],
                            closure.drift_momentum);
                        check(active_atoms <= closure.node_velocities.size(), "Invalid QBMM restart atom count.");
                        closure.active_atoms = static_cast<std::size_t>(active_atoms);
                    }
                }
            }
        }
        face_flux.resize(faces);
        for (double& rate : face_flux)
            reader(rate);
        if (motion)
        {
            bool has_interval = false;
            reader(has_interval);
            if (has_interval)
            {
                auto& interval = wall_interval.emplace();
                interval.new_surface = surface;
                reader(interval.old_surface, interval.time_step);
                const auto displacement = surface - interval.old_surface;
                const auto limit = motion->options().maximum_level_change;
                check(interval.time_step > 0. && std::isfinite(displacement) &&
                          (!limit || std::abs(displacement) <= *limit),
                    "QBMM restart wall interval has an invalid duration or displacement.");
                const auto edges = motion->candidate_axis_edges(interval.old_surface);
                check(!edges.empty(), "QBMM restart lacks reference edges for the last wall interval.");
                for (size_t i = 0; i < edges.size(); ++i)
                    check(std::isfinite(edges[i]) && (i == 0 || edges[i] > edges[i - 1]),
                        "QBMM restart previous wall geometry has nonfinite or unordered edges.");
                old_cap = edges.back();
            }
        }
    }

    void read_diagnostics(RestartReader& reader, std::span<const std::byte> body, const SpeciesCatalog& catalog,
        size_t phases, size_t species)
    {
        const auto summary_remaining = reader.remaining_size();
        restart_diagnostics(reader, statistics, phases, species, version, type);
        if (physical_walls)
            reader(statistics.wall_viscous_impulse, statistics.moving_wall_viscous_work_J);
        if (planar_forced || (planar_capillary && statistics.body_acceleration_m_per_s2))
            validate_planar_restart_force_interval(
                *statistics.body_acceleration_m_per_s2, statistics, candidate, forced_interval, wall_interval);
        else if (statistics.body_acceleration_m_per_s2)
            validate_forced_family_impulses(
                *statistics.body_acceleration_m_per_s2, statistics, candidate, forced_interval);
        auto metadata = std::make_shared<QbmmPublication>();
        metadata->origin = QbmmStateOrigin::PortableRestart;
        metadata->archived_generation = saved_generation;
        metadata->planar_wall_interval = wall_interval;
        metadata->forced_family_interval = forced_interval;
        check(!motion || wall_interval.has_value() == (statistics.correctors > 0),
            "QBMM restart wall interval differs from the accepted planar correctors.");
        check(!planar_linear || wall_interval.has_value() == (statistics.linear_substeps > 0),
            "QBMM restart wall interval differs from the accepted planar SSPRK2 interval.");
        check(!planar_kinetic || wall_interval.has_value() == (statistics.kinetic_substeps > 0),
            "QBMM restart wall interval differs from the accepted planar kinetic interval.");
        if (version >= 4 && !count_only)
        {
            restart_qbmm_balances(reader, metadata->balances, statistics, catalog);
            if (metadata->balances)
            {
                reader(metadata->shape_diagnostics_version);
                check(metadata->shape_diagnostics_version >= 1 && metadata->shape_diagnostics_version <= 3,
                    "Invalid QBMM restart shape diagnostic provenance.");
            }
        }
        else if (version < 4)
        {
            metadata->balances = qbmm_archived_native_balances(statistics);
            metadata->shape_diagnostics_version = version;
        }
        if (statistics.correctors > 0)
            metadata->history = QbmmReceiptHistory::UnavailableAfterPortableRestart;
        auto* restored = controller_diagnostics ? controller_diagnostics->restored : nullptr;
        std::shared_ptr<ReactingMixtureCoupler::Diagnostics> archived_controller;
        if (motion || explicit_family || pool_conversion || capillary)
        {
            const bool q9c_pool = pool_conversion && type != RestartPayload::FixedImplicitBulkGasPool;
            const auto before =
                q9c_pool || planar_forced || capillary || planar_kinetic ? summary_remaining : reader.remaining_size();
            bool has_history = false;
            reader(has_history);
            check(!statistics.body_acceleration_m_per_s2 || has_history == forced_interval.has_value(),
                "Forced QBMM restart controller history differs from its impulse interval.");
            check(
                !axial_kinetic || has_history == (controller_signature.has_value() && statistics.kinetic_substeps > 0),
                "Axial kinetic QBMM restart controller history differs from its accepted controller provenance.");
            check(
                !planar_kinetic || has_history == (controller_signature.has_value() && statistics.kinetic_substeps > 0),
                "Planar kinetic QBMM restart controller history differs from its accepted controller provenance.");
            check(!retains_linear_controller ||
                      has_history == (controller_signature.has_value() && statistics.linear_substeps > 0),
                "Tagged linear QBMM restart controller history differs from its accepted controller provenance.");
            check(!capillary || has_history == (controller_signature.has_value() && statistics.correctors > 0),
                "QBMM capillary restart controller history differs from its accepted controller provenance.");
            check(!pool_conversion || (has_history == (statistics.correctors > 0) &&
                                          (!has_history || controller_signature.has_value())),
                "QBMM pool restart controller history differs from its accepted controller provenance.");
            if (has_history)
            {
                check(controller_signature &&
                          (explicit_family || pool_conversion || planar_forced || capillary || restored),
                    "QBMM restart controller diagnostics require matching reacting authority.");
                std::optional<size_t> expected_reactions;
                if (controller_diagnostics)
                    expected_reactions = controller_diagnostics->reaction_count;
                if (explicit_family || pool_conversion || planar_forced || capillary)
                    archived_controller = std::make_shared<ReactingMixtureCoupler::Diagnostics>();
                auto& diagnostics = archived_controller ? *archived_controller : *restored;
                restart_controller_diagnostics(reader, diagnostics, phases, expected_reactions, statistics.correctors);
                if (capillary)
                    restart_capillary_source_substeps(reader, diagnostics);
            }
            if (pool_conversion)
                restart_pool_diagnostics(reader, statistics, *d->options.qbmm_bulk_gas_pool);
            controller_history = restart_checksum(body.subspan(body.size() - before, before - reader.remaining_size()));
        }
        if (version >= 5 && reader.remaining_size() == restart_word_size)
            reader(statistics.maximum_fourier_gross_comparison_uncertainty_j.emplace());
        check(reader.remaining_size() == 0, "Unexpected trailing QBMM restart data.");
        validate_restart_fourier_uncertainty(statistics);
        qbmm_detail::validate_state(d->options, candidate);
        if (pool_conversion || planar_forced)
        {
            const bool has_chemistry = controller_diagnostics && controller_diagnostics->validate_pool_state;
            check(has_chemistry || (pool_conversion && !d->controller_active && statistics.correctors == 0),
                "Coupled QBMM restart requires its receiving chemistry authority.");
            if (has_chemistry)
                controller_diagnostics->validate_pool_state(controller_diagnostics->source_context, candidate);
        }
        else if ((capillary || planar_kinetic) && controller_diagnostics && controller_diagnostics->validate_pool_state)
            controller_diagnostics->validate_pool_state(controller_diagnostics->source_context, candidate);
        if (kinetic)
        {
            validate_restart_kinetic_diagnostics(d->options, statistics);
            for (auto& cell : candidate.cells)
                canonicalize_restart_kinetic_closure(d->options, mesh, cell);
        }
        if (linear)
            validate_restart_linear_diagnostics(d->options.qbmm_model, statistics);
        if (archived_controller)
        {
            archived_controller->flow = statistics;
            if (restored)
                *restored = *archived_controller;
            metadata->controller_diagnostics = std::move(archived_controller);
        }
        else if (restored)
            restored->flow = statistics;
        publication = std::move(metadata);
    }

    std::uint64_t agree_on_image() const
    {
        require_uniform_restart_state(mesh, candidate, saved_generation);
        require_uniform_restart_configuration(
            mesh, d->options, d->eos, candidate, controller_signature, model, legacy_default_only);
        collective_detail::require_uniform_value(mesh, version, "QBMM restart archive version");
        collective_detail::require_uniform_value(mesh, static_cast<std::uint64_t>(type), "QBMM restart payload type");
        if (planar_kinetic)
        {
            collective_detail::require_uniform_value(mesh, controller_binding, "Planar kinetic QBMM restart binding");
            if (statistics.body_acceleration_m_per_s2)
                require_uniform_forced_family_history(
                    mesh, *statistics.body_acceleration_m_per_s2, statistics, forced_interval);
        }
        else if (capillary)
        {
            collective_detail::require_uniform_value(
                mesh, int(statistics.body_acceleration_m_per_s2.has_value()), "QBMM capillary acceleration presence");
            collective_detail::require_uniform_value(
                mesh, controller_binding, "QBMM capillary configuration and force");
            if (statistics.body_acceleration_m_per_s2)
                require_uniform_forced_family_history(
                    mesh, *statistics.body_acceleration_m_per_s2, statistics, forced_interval);
        }
        else if (pool_conversion)
        {
            collective_detail::require_uniform_value(
                mesh, pool_configuration, "QBMM restart BulkGas pool configuration");
            if (forced_pool)
                require_uniform_forced_family_history(
                    mesh, *statistics.body_acceleration_m_per_s2, statistics, forced_interval);
        }
        if (version == qbmm_tagged_restart_version && (!planar_linear || planar_forced))
        {
            collective_detail::require_uniform_value(
                mesh, int(statistics.body_acceleration_m_per_s2.has_value()), "Tagged QBMM acceleration presence");
            collective_detail::require_uniform_value(
                mesh, physical_fingerprint, "Tagged QBMM physical provider binding");
            if (axial_kinetic)
                collective_detail::require_uniform_value(
                    mesh, controller_binding, "Axial kinetic QBMM controller binding");
            if (statistics.body_acceleration_m_per_s2)
                require_uniform_forced_family_history(
                    mesh, *statistics.body_acceleration_m_per_s2, statistics, forced_interval);
        }
        require_uniform_restart_fourier_uncertainty(mesh, statistics);
        if (physical_walls)
            require_uniform_restart_wall_ledger(mesh, statistics);
        collective_detail::require_uniform_value(mesh, image_checksum, "QBMM restart image checksum");
        std::uint64_t actual_image_checksum = 0;
        Teuchos::reduceAll(
            *mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &checksum, &actual_image_checksum);
        check(actual_image_checksum == image_checksum, "QBMM restart ranks do not belong to the same saved image.");
        const auto generation = std::max(d->trial_nonce, saved_generation) + 1;
        if (motion || explicit_family || pool_conversion || capillary)
            collective_detail::require_uniform_value(mesh, controller_history, "QBMM restart controller diagnostics");
        if (kinetic)
            require_uniform_restart_kinetic_diagnostics(mesh, statistics);
        if (linear)
            require_uniform_restart_linear_diagnostics(mesh, statistics);
        return generation;
    }

    void publish_planar(std::uint64_t generation)
    {
        collective_detail::require_uniform_value(mesh, motion_configuration, "QBMM restart planar configuration");
        collective_detail::require_uniform_value(mesh, surface, "QBMM restart accepted surface elevation");
        require_uniform_restart_wall_interval(mesh, wall_interval);
        if (physical_walls)
            viscous_momentum_detail::validate_planar(mesh, d->options, static_cast<size_t>(motion->options().axis),
                motion->snapshot().surface_elevation(), wall_interval && wall_interval->old_surface != surface);
        auto accepted_frame = solver.capture_planar_motion_frame(*motion, planar_forced);
        try
        {
            std::optional<PlanarMotion::CompositeInterval> interval;
            if (wall_interval && std::holds_alternative<Mesh::MultiRegionPtr>(mesh.variant()))
                interval.emplace(wall_interval->old_surface, wall_interval->time_step);
            motion->stage_restart_geometry(surface, accepted_frame.preserve, interval);
            collective_detail::collective_local_validation(mesh, "Planar QBMM restart physical state",
                [&]
                {
                    const auto execution = acquire_mesh_execution(mesh);
                    check(accepted_geometry == restart_partition_fingerprint(mesh),
                        "QBMM restart accepted planar geometry or ordered partition differs.");
                    const RestartPlanarWalls walls{static_cast<size_t>(motion->options().axis), old_cap,
                        wall_interval ? wall_interval->time_step : 0.,
                        interval ? motion->face_mesh_fluxes() : std::span<const double>{}};
                    validate_restart_physics(mesh, d->options, candidate, face_flux, walls);
                });
            d->refresh_numeric_geometry();
            d->stage_publication_fields(candidate, face_flux);
            motion->accept_trial();
        }
        catch (...)
        {
            const auto failure = std::current_exception();
            solver.rollback_planar_geometry(*motion, accepted_frame);
            std::rethrow_exception(failure);
        }
        d->publish_staged_fields();
        d->accepted = std::move(candidate);
        d->diagnostics = std::move(statistics);
        d->qbmm_publication = std::move(publication);
        d->initialized = true;
        d->trial_nonce = generation;
        d->accepted_planar_motion = motion->d_authority;
        ++d->logical_geometry;
    }

    void publish_fixed(std::uint64_t generation)
    {
        viscous_momentum_detail::validate_fixed(mesh, d->options);
        collective_detail::collective_local_validation(mesh, "QBMM restart physical state",
            [&] { validate_restart_physics(mesh, d->options, candidate, face_flux); });
        d->publish_fixed(std::move(candidate), std::move(statistics), face_flux, generation, std::move(publication));
    }

    void publish_provenance()
    {
        d->explicit_family_force_recorded = explicit_family || pool_conversion || planar_forced || capillary;
        if (planar_forced_implicit && count_only)
        {
            d->count_only_force_provenance_recorded = true;
            d->accepted_count_only_body_acceleration =
                acceleration_components(d->diagnostics.body_acceleration_m_per_s2);
        }
        d->accepted_qbmm_controller = controller_signature;
        d->needs_restart_controller = controller_signature.has_value();
        d->qbmm_legacy_default_only = legacy_default_only;
    }
};

void LowMachMixtureSolver::restore_qbmm_restart(std::span<const std::byte> payload, const ControllerLease* controller)
{
    restore_qbmm_restart_impl(payload, nullptr, {}, 0, controller);
}

void LowMachMixtureSolver::restore_qbmm_restart(std::span<const std::byte> payload, PlanarMotion& motion,
    std::string_view target_identity, std::uint64_t target_revision, const ControllerLease* controller)
{
    restore_qbmm_restart_impl(payload, &motion, target_identity, target_revision, controller);
}

void LowMachMixtureSolver::restore_qbmm_restart_impl(std::span<const std::byte> payload, PlanarMotion* motion,
    std::string_view target_identity, std::uint64_t target_revision, const ControllerLease* controller,
    const ControllerRestartDiagnostics* controller_diagnostics)
{
    require_controller(controller);
    const auto& mesh = *d->mesh;
    collective_detail::collective_local_validation(mesh, "Legacy QBMM portable restart capability",
        [&]
        {
            check(d->options.eqmom_families.empty() && !d->requires_coupled_restart(),
                "Sectional EQMOM, vented surface, vessel thermal, or turbulence state requires coupled v14 restart.");
        });

    Implementation::QbmmDecoder decoder(*this, motion, controller, controller_diagnostics);
    decoder.run(payload, target_identity, target_revision);
}

void LowMachMixtureSolver::restore_qbmm_checkpoint(const LowMachMixtureSolver& previous, const Checkpoint& saved,
    const QbmmInitialization& initialization, const ControllerLease* controller)
{
    require_controller(controller);
    const auto& mesh = *d->mesh;
    const auto& prior = *previous.d;
    State candidate;
    Diagnostics statistics;
    std::shared_ptr<const QbmmPublication> publication;
    RestartModel model{};
    collective_detail::collective_local_validation(mesh, "Count-only checkpoint migration authority",
        [&]
        {
            check(!d->requires_coupled_restart() && !prior.requires_coupled_restart(),
                "Count-only QBMM migration cannot transfer vented surface, vessel thermal, or turbulence state.");
            check(d->options.eqmom_families.empty() && prior.options.eqmom_families.empty(),
                "Count-only QBMM checkpoint migration cannot bind a sectional EQMOM state.");
            check(!d->options.qbmm_model.capillarity, "Count-only QBMM migration does not support capillarity.");
            check(prior.initialized && prior.options.qbmm_families.empty() && !d->options.qbmm_families.empty() &&
                      saved.owner == &previous && !saved.ale_geometry && d->logical_geometry == 0 &&
                      prior.logical_geometry == d->logical_geometry && saved.logical_geometry == prior.logical_geometry,
                "QBMM migration requires an owner-bound, count-only fixed-mesh checkpoint.");
            check(!d->options.qbmm_model.bulk_gas_conversion,
                "QBMM pool conversion requires initialization or a v10 restart.");
            check(mesh.geometry_identity() == prior.mesh->geometry_identity() &&
                      d->epoch == mesh_geometry_epoch(mesh) && saved.geometry_epoch == d->epoch &&
                      prior.epoch == d->epoch && saved.state.cells.size() == mesh.num_owned_cells() &&
                      saved.face_flux.size() == mesh.num_owned_faces(),
                "QBMM migration requires unchanged native geometry and owned storage.");
            check(prior.mesh.get() == d->mesh.get() ||
                      restart_partition_fingerprint(mesh) == restart_partition_fingerprint(*prior.mesh),
                "QBMM migration requires the same native partition and local ordering.");
            check(d->eos.front()->catalog().fingerprint() == prior.eos.front()->catalog().fingerprint() &&
                      restart_schema_fingerprint(d->options, d->eos) ==
                          restart_schema_fingerprint(prior.options, prior.eos),
                "QBMM migration requires matching native catalogs, physical roles and EOS schemas.");
            model = restart_model_code(d->options);
            check(saved.count_only_body_acceleration == d->active_body_acceleration,
                "QBMM migration requires the same physical body acceleration, including its opt-in state.");
            const auto transport = d->options.qbmm_model.family_transport;
            const bool axial_kinetic = qbmm_detail::uses_axial_kinetic_transport(d->options, mesh);
            if (axial_kinetic ||
                (saved.count_only_body_acceleration && uses_qbmm_explicit_transport(d->options.qbmm_model)))
                check(restart_forced_physical_fingerprint(d->options, d->eos, transport, axial_kinetic) ==
                          restart_forced_physical_fingerprint(prior.options, prior.eos, transport, axial_kinetic),
                    "Explicit QBMM migration requires matching physical provider bindings.");
            qbmm_detail::validate_capability(
                d->options, mesh, false, acceleration_vector(saved.count_only_body_acceleration));
            check(saved.generation != 0 && saved.generation <= prior.trial_nonce &&
                      saved.generation != std::numeric_limits<std::uint64_t>::max() &&
                      std::isfinite(saved.state.time) &&
                      saved.state.thermodynamic_pressure >= d->options.minimum_pressure &&
                      saved.state.thermodynamic_pressure <= d->options.maximum_pressure,
                "QBMM migration checkpoint time, pressure or generation is invalid.");
            candidate = saved.state;
            statistics = saved.diagnostics;
            statistics.body_acceleration_m_per_s2 = acceleration_vector(saved.count_only_body_acceleration);
            statistics.impulse_parts.reset(); // The migrated stock has no accepted QBMM interval.
        });
    require_uniform_restart_state(mesh, candidate, saved.generation);
    collective_detail::require_uniform_value(mesh, static_cast<std::uint64_t>(model), "QBMM migration velocity model");
    supply_qbmm_shape(candidate, initialization);
    collective_detail::collective_local_validation(mesh, "Migrated QBMM checkpoint physical state",
        [&]
        {
            for (auto& cell : candidate.cells)
                for (size_t a = 0; a < d->eos.size(); ++a)
                {
                    check(cell.phases[a].thermodynamics == prior.eos[a],
                        "QBMM migration checkpoint contains a foreign EOS provider.");
                    cell.phases[a].thermodynamics = d->eos[a];
                }
            qbmm_detail::validate_state(d->options, candidate);
            // A new kinetic integrator needs its initial endpoint closure on the migrated moments.
            validate_restart_physics(
                mesh, d->options, candidate, saved.face_flux, {}, uses_qbmm_kinetic_transport(d->options.qbmm_model));
            auto metadata = std::make_shared<QbmmPublication>();
            metadata->origin = QbmmStateOrigin::CountOnlyMigration;
            metadata->balances = qbmm_archived_native_balances(statistics);
            metadata->shape_diagnostics_version = 1;
            if (metadata->balances)
                metadata->history = QbmmReceiptHistory::UnavailableAfterCountOnlyMigration;
            publication = std::move(metadata);
        });
    require_uniform_restart_configuration(mesh, d->options, d->eos, candidate, d->active_qbmm_controller, model);
    d->publish_fixed(std::move(candidate), std::move(statistics), saved.face_flux,
        std::max(d->trial_nonce, saved.generation) + 1, std::move(publication));
    d->explicit_family_force_recorded = uses_qbmm_explicit_transport(d->options.qbmm_model);
    d->qbmm_legacy_default_only = false;
}
} // namespace SimpleFluid::Reacting
