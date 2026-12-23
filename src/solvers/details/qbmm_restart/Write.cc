/** @file Write.cc
 * @brief Encode and collectively certify a portable QBMM restart image.
 */
#include "solvers/details/qbmm_restart/Archive.hh"

#include "equations/CollectiveValidation.hh"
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

namespace SimpleFluid::Reacting
{
using namespace qbmm_restart_detail;
using low_mach_detail::acceleration_vector;
using low_mach_detail::LO;

/** One read-only view of accepted solver state and one rank-local wire image. */
struct LowMachMixtureSolver::Implementation::QbmmEncoder : private ArchiveMode
{
    const Implementation* const d;
    const Mesh& mesh;
    const State& state;
    const PlanarMotion* motion;
    const std::optional<Vector> force;
    const bool tagged =
        axial_kinetic || planar_kinetic || retains_linear_controller || planar_forced || (explicit_family && force);
    const std::uint64_t version = planar_kinetic    ? qbmm_planar_kinetic_restart_version
                                  : capillary       ? qbmm_capillary_restart_version
                                  : pool_conversion ? qbmm_pool_restart_version
                                  : tagged          ? qbmm_tagged_restart_version
                                  : motion          ? qbmm_planar_restart_version
                                  : kinetic         ? qbmm_kinetic_restart_version
                                  : linear          ? qbmm_linear_restart_version
                                                    : qbmm_fixed_restart_version;
    RestartWriter writer;
    RestartModel model{};
    std::uint64_t checksum = 0, motion_configuration = 0, controller_history = 0;
    std::uint64_t physical_fingerprint = 0;
    std::uint64_t controller_binding = 0, planar_linear_controls = 0, pool_configuration = 0,
                  capillary_configuration = 0;
    double surface = 0;

    std::optional<std::uint64_t> signature;
    std::optional<PlanarWallInterval> wall_interval;
    std::optional<ForcedFamilyInterval> forced_interval;

    QbmmEncoder(const Implementation& owner, const PlanarMotion* geometry, std::optional<Vector> acceleration)
        : ArchiveMode(owner.options, *owner.mesh, geometry != nullptr, acceleration.has_value()), d(&owner),
          mesh(*owner.mesh), state(owner.accepted), motion(geometry), force(acceleration)
    {
    }

    std::vector<std::byte> run(std::string_view target_identity, std::uint64_t target_revision,
        const ControllerRestartDiagnostics* controller_diagnostics)
    {
        collective_detail::require_uniform_value(mesh, version, "QBMM restart encoding version");
        collective_detail::require_uniform_value(mesh, static_cast<std::uint64_t>(type), "QBMM restart payload type");
        const bool accepted_controller_only =
            ((axial_kinetic || planar_kinetic) && d->diagnostics.kinetic_substeps > 0) ||
            (retains_linear_controller && d->diagnostics.linear_substeps > 0) ||
            ((capillary || pool_conversion || planar_forced) && d->diagnostics.correctors > 0);
        signature = accepted_controller_only ? d->accepted_qbmm_controller : d->checkpoint_controller();
        wall_interval = d->qbmm_publication ? d->qbmm_publication->planar_wall_interval : std::nullopt;
        forced_interval = d->qbmm_publication ? d->qbmm_publication->forced_family_interval : std::nullopt;

        validate_geometry(target_identity, target_revision);
        collective_detail::collective_local_validation(
            mesh, "QBMM restart encoding", [&] { encode_shard(controller_diagnostics); });
        agree_on_image();
        // The local digest includes the rank and its maps; the collective digest
        // also rejects shards accidentally mixed between different saved images.
        std::uint64_t image_checksum = 0;
        Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &checksum, &image_checksum);
        collective_detail::collective_local_validation(
            mesh, "QBMM restart checksum encoding", [&] { writer(checksum, image_checksum); });
        return std::move(writer.bytes);
    }

private:
    void validate_geometry(std::string_view target_identity, std::uint64_t target_revision)
    {
        if (motion)
        {
            collective_detail::collective_local_validation(mesh, "QBMM restart motion authority",
                [&]
                {
                    d->validate_planar_controller_authority(*motion);
                    d->validate_planar_checkpoint_provenance(*motion);
                    check(motion->mesh_ptr().get() == d->mesh.get() && !motion->has_active_trial() &&
                              (!d->accepted_planar_motion || d->accepted_planar_motion == motion->d_authority) &&
                              (!d->active_body_acceleration || planar_forced || planar_capillary) &&
                              (!explicit_family || planar_linear || planar_kinetic),
                        "Planar QBMM restart requires its live idle motion authority and compatible force "
                        "configuration.");
                    motion_configuration =
                        restart_planar_configuration_fingerprint(*motion, target_identity, target_revision);
                });
            collective_detail::require_uniform_value(mesh, motion_configuration, "QBMM restart planar configuration");
            surface = motion->snapshot().surface_elevation();
            viscous_momentum_detail::validate_planar(mesh, d->options, static_cast<size_t>(motion->options().axis),
                surface, wall_interval && wall_interval->old_surface != surface);
        }
        else
            viscous_momentum_detail::validate_fixed(mesh, d->options);
    }

    void encode_shard(const ControllerRestartDiagnostics* controller_diagnostics)
    {
        check(d->initialized && (!count_only || planar_forced_implicit) &&
                  (motion || (d->logical_geometry == 0 && !d->active_controller_motion)) &&
                  d->epoch == mesh_geometry_epoch(mesh),
            "QBMM restart requires initialized QBMM state on its current accepted geometry.");
        check(d->trial_nonce != 0 && d->trial_nonce != std::numeric_limits<std::uint64_t>::max(),
            "QBMM restart generation is invalid or exhausted.");
        qbmm_detail::validate_state(d->options, state);
        model = restart_model_code(d->options);
        const auto& catalog = d->eos.front()->catalog();
        qbmm_detail::validate_capability(d->options, mesh, motion != nullptr, force);
        write_policy();
        write_binding(catalog);
        write_fields();
        write_diagnostics(catalog, controller_diagnostics);
        checksum = restart_checksum(writer.bytes);
    }

    void write_policy()
    {
        writer(qbmm_restart_magic, version | (physical_walls ? physical_walls_version_flag : 0));
        if (physical_walls)
        {
            const auto binding = restart_wall_momentum_binding(d->options, d->eos);
            writer.bytes.insert(writer.bytes.end(), binding.bytes.begin(), binding.bytes.end());
        }
        if (planar_kinetic)
        {
            check(!d->qbmm_legacy_default_only && (!force || signature),
                "Planar kinetic QBMM restart requires matching force and controller provenance.");
            writer(static_cast<std::uint64_t>(type));
            const auto header = restart_planar_kinetic_configuration(d->options, d->eos);
            physical_fingerprint = restart_checksum(header.bytes);
            writer.bytes.insert(writer.bytes.end(), header.bytes.begin(), header.bytes.end());
            if (force)
            {
                validate_planar_restart_force_interval(*force, d->diagnostics, state, forced_interval, wall_interval);
                writer(*force);
                restart_forced_family_impulses(writer, d->diagnostics, forced_interval, true);
            }
            else
                check(!d->diagnostics.impulse_parts && !forced_interval,
                    "Planar kinetic QBMM restart body impulse requires supplied acceleration.");
        }
        else if (capillary)
        {
            check((motion || !wall_interval) && !d->qbmm_legacy_default_only && (!force || signature),
                "QBMM capillary restart requires matching geometry and force provenance.");
            writer(static_cast<std::uint64_t>(type));
            const auto header = restart_capillary_configuration(d->options, d->eos, planar_capillary);
            capillary_configuration = restart_checksum(header.bytes);
            writer.bytes.insert(writer.bytes.end(), header.bytes.begin(), header.bytes.end());
            writer(force.has_value());
            if (force)
            {
                if (planar_capillary)
                    validate_planar_restart_force_interval(
                        *force, d->diagnostics, state, forced_interval, wall_interval);
                else
                    validate_forced_family_impulses(*force, d->diagnostics, state, forced_interval);
                writer(*force);
            }
            else
                check(!d->diagnostics.impulse_parts && !forced_interval,
                    "QBMM capillary restart body impulse requires supplied acceleration.");
            restart_forced_family_impulses(writer, d->diagnostics, forced_interval, force.has_value());
        }
        else if (pool_conversion)
        {
            check(!d->qbmm_legacy_default_only && (!wall_interval || motion) &&
                      (forced_pool ? (signature && force)
                                   : (!force && !d->diagnostics.body_acceleration_m_per_s2 &&
                                         !d->diagnostics.impulse_parts && !forced_interval)),
                "QBMM pool restart geometry, acceleration and controller provenance differ.");
            writer(static_cast<std::uint64_t>(type));
            const auto header = restart_pool_configuration(d->options, d->eos, type);
            pool_configuration = restart_checksum(header.bytes);
            writer.bytes.insert(writer.bytes.end(), header.bytes.begin(), header.bytes.end());
            if (forced_pool)
            {
                validate_forced_family_impulses(*force, d->diagnostics, state, forced_interval);
                writer(*force);
                restart_forced_family_impulses(writer, d->diagnostics, forced_interval, true);
            }
        }
        else if (planar_linear && !planar_forced)
        {
            check(!force && !d->diagnostics.impulse_parts && !forced_interval,
                "Planar linear QBMM restart requires absent body acceleration and impulse history.");
            planar_linear_controls = restart_advance_controls(d->options);
            writer(static_cast<std::uint64_t>(type), qbmm_planar_linear_transport_revision, planar_linear_controls);
        }
        else if (planar_forced)
        {
            check(signature && !d->qbmm_legacy_default_only,
                "Planar forced QBMM restart requires its bound reacting controller.");
            physical_fingerprint = restart_planar_forced_fingerprint(d->options, d->eos, planar_linear);
            validate_planar_restart_force_interval(*force, d->diagnostics, state, forced_interval, wall_interval);
            const auto revision = planar_linear ? qbmm_planar_forced_linear_restart_revision
                                                : qbmm_planar_forced_implicit_restart_revision;
            writer(static_cast<std::uint64_t>(type), revision, physical_fingerprint, *force);
            restart_forced_family_impulses(writer, d->diagnostics, forced_interval, true);
        }
        else if (tagged)
        {
            check(!force || signature, "Forced explicit QBMM restart requires a bound reacting controller.");
            if (force || axial_kinetic)
                physical_fingerprint = restart_forced_physical_fingerprint(
                    d->options, d->eos, d->options.qbmm_model.family_transport, axial_kinetic);
            if (force)
                validate_forced_family_impulses(*force, d->diagnostics, state, forced_interval);
            else
                check(!d->diagnostics.impulse_parts && !forced_interval,
                    "QBMM restart body impulse requires supplied acceleration.");
            writer(static_cast<std::uint64_t>(type), force.has_value(), force.value_or(Vector{}),
                kinetic ? balanced_kinetic_pressure_revision : balanced_linear_pressure_revision,
                kinetic ? forced_kinetic_thermal_revision : forced_linear_thermal_revision,
                restart_advance_controls(d->options), physical_fingerprint);
            restart_forced_family_impulses(writer, d->diagnostics, forced_interval, force.has_value());
        }
    }

    void write_binding(const SpeciesCatalog& catalog)
    {
        writer(restart_partition_fingerprint(mesh));
        if (axial_kinetic || (capillary && !planar_capillary))
            writer(restart_ordered_maps_fingerprint(mesh));
        if (motion)
            writer(motion_configuration, restart_ordered_maps_fingerprint(mesh), surface);
        writer(restart_schema_fingerprint(d->options, d->eos), catalog.fingerprint(),
            static_cast<std::uint64_t>(d->eos.size()), static_cast<std::uint64_t>(catalog.species().size()),
            static_cast<std::uint64_t>(mesh.num_owned_cells()), static_cast<std::uint64_t>(mesh.num_owned_faces()),
            state.thermodynamic_pressure, state.time, state.revision, d->trial_nonce);
        writer(signature.has_value(), signature.value_or(0));
        if (axial_kinetic || capillary || planar_kinetic)
        {
            controller_binding = restart_fixed_controller_binding(
                signature, force, capillary && !planar_kinetic ? capillary_configuration : physical_fingerprint);
            writer(controller_binding);
        }
        else if ((tagged || forced_pool) && force)
            writer(restart_force_binding(*signature, *force, forced_pool ? pool_configuration : physical_fingerprint));
        writer(static_cast<std::uint64_t>(model), d->qbmm_legacy_default_only);
        if (kinetic && !planar_kinetic)
            writer(restart_kinetic_policy_fingerprint(d->options));
        if (linear)
            writer(tvd_mc ? qbmm_linear_tvd_mc_revision : qbmm_linear_transport_revision,
                d->options.qbmm_model.linear_cfl, d->options.qbmm_model.maximum_linear_substeps);
        if (retains_linear_controller || (capillary && linear))
            writer(static_cast<std::uint64_t>(d->options.qbmm_model.linear_slope_limiter));
    }

    void write_fields()
    {
        for (const auto& stamp : state.qbmm_families)
        {
            writer(stamp.has_value());
            if (stamp)
                writer(stamp->catalog_fingerprint, stamp->family_fingerprint, stamp->mass_scale_kg);
        }
        for (const auto& cell : state.cells)
        {
            qbmm_native_law_detail::validate_kinetic_closure(d->options, mesh, cell);
            check(!kinetic || cell.qbmm_kinetic_eos_volumes.size() == cell.phases.size(),
                "Kinetic QBMM restart EOS traces differ from the physical phase layout.");
            writer(cell.velocity, cell.mechanical_pressure);
            for (size_t a = 0; a < d->eos.size(); ++a)
            {
                const auto& phase = cell.phases[a];
                writer(phase.absolute_pressure, phase.internal_energy, phase.temperature, cell.drift_velocity[a]);
                if (kinetic)
                    writer(cell.qbmm_kinetic_eos_volumes[a]);
                for (const double moles : phase.moles)
                    writer(moles);
                const auto& number = cell.phase_numbers[a];
                writer(number.has_value());
                if (number)
                    writer(*number);
                const bool has_shape = !count_only && cell.qbmm_shape[a].has_value();
                writer(has_shape);
                if (has_shape)
                {
                    const auto& shape = cell.qbmm_shape[a];
                    writer(shape->H2, shape->H3);
                    if (kinetic)
                    {
                        const auto& closure = *cell.qbmm_kinetic_closure[a];
                        writer(static_cast<std::uint64_t>(closure.active_atoms), closure.node_velocities[0],
                            closure.node_velocities[1], closure.drift_momentum);
                    }
                }
            }
        }
        for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
            writer(d->flux.owned_value(static_cast<LO>(f)));
        if (motion)
        {
            check(wall_interval.has_value() == (d->diagnostics.correctors > 0),
                "QBMM restart wall interval differs from the accepted planar correctors.");
            check(!planar_linear || wall_interval.has_value() == (d->diagnostics.linear_substeps > 0),
                "QBMM restart wall interval differs from the accepted planar SSPRK2 interval.");
            check(!planar_kinetic || wall_interval.has_value() == (d->diagnostics.kinetic_substeps > 0),
                "QBMM restart wall interval differs from the accepted planar kinetic interval.");
            writer(wall_interval.has_value());
            if (wall_interval)
            {
                check(wall_interval->new_surface == surface,
                    "QBMM restart last wall interval ends on different accepted geometry.");
                writer(wall_interval->old_surface, wall_interval->time_step);
            }
        }
    }

    void write_diagnostics(const SpeciesCatalog& catalog, const ControllerRestartDiagnostics* controller_diagnostics)
    {
        const auto summary_start = writer.bytes.size();
        restart_diagnostics(writer, d->diagnostics, d->eos.size(), catalog.species().size(), version, type);
        if (physical_walls)
            writer(d->diagnostics.wall_viscous_impulse, d->diagnostics.moving_wall_viscous_work_J);
        auto balances = d->qbmm_publication ? d->qbmm_publication->balances : std::nullopt;
        if (!count_only)
            restart_qbmm_balances(writer, balances, d->diagnostics, catalog);
        if (balances)
            writer(d->qbmm_publication->shape_diagnostics_version);
        if (motion || explicit_family || pool_conversion || capillary)
        {
            const bool q9c_pool = pool_conversion && type != RestartPayload::FixedImplicitBulkGasPool;
            const auto start =
                q9c_pool || planar_forced || capillary || planar_kinetic ? summary_start : writer.bytes.size();
            const auto* live = controller_diagnostics ? controller_diagnostics->saved : nullptr;
            const auto* retained =
                (explicit_family || pool_conversion || planar_forced || capillary) && d->qbmm_publication
                    ? d->qbmm_publication->controller_diagnostics.get()
                    : nullptr;
            const auto* saved = live && !tagged && !pool_conversion && !capillary ? live : retained;
            const bool has_history = saved && saved->correctors > 0;
            check(!force || !tagged || has_history == forced_interval.has_value(),
                "Forced QBMM restart controller history differs from its impulse interval.");
            check(!axial_kinetic || has_history == (signature.has_value() && d->diagnostics.kinetic_substeps > 0),
                "Axial kinetic QBMM restart controller history differs from its accepted controller provenance.");
            check(!planar_kinetic || has_history == (signature.has_value() && d->diagnostics.kinetic_substeps > 0),
                "Planar kinetic QBMM restart controller history differs from its accepted controller provenance.");
            check(!retains_linear_controller ||
                      has_history == (signature.has_value() && d->diagnostics.linear_substeps > 0),
                "Tagged linear QBMM restart controller history differs from its accepted controller provenance.");
            check(!capillary || has_history == (signature.has_value() && d->diagnostics.correctors > 0),
                "QBMM capillary restart controller history differs from its accepted controller provenance.");
            if (pool_conversion)
            {
                check(has_history == (d->diagnostics.correctors > 0) && (!has_history || signature.has_value()),
                    "QBMM pool restart controller history differs from its accepted controller provenance.");
                check(!has_history || saved->flow.pool_conversion == d->diagnostics.pool_conversion,
                    "QBMM pool restart controller and solver directional diagnostics differ.");
            }
            writer(has_history);
            if (has_history)
            {
                restart_controller_diagnostics(writer, *saved, d->eos.size(),
                    saved == live ? controller_diagnostics->reaction_count : saved->reaction_extents.size(),
                    d->diagnostics.correctors);
                if (capillary)
                    restart_capillary_source_substeps(writer, *saved);
            }
            if (pool_conversion)
                restart_pool_diagnostics(writer, d->diagnostics, *d->options.qbmm_bulk_gas_pool);
            controller_history = restart_checksum(std::span<const std::byte>{writer.bytes}.subspan(start));
        }
        if (kinetic)
            validate_restart_kinetic_diagnostics(d->options, d->diagnostics);
        if (linear)
            validate_restart_linear_diagnostics(d->options.qbmm_model, d->diagnostics);
        validate_restart_fourier_uncertainty(d->diagnostics);
        if (const auto uncertainty = d->diagnostics.maximum_fourier_gross_comparison_uncertainty_j)
            writer(*uncertainty);
    }

    void agree_on_image() const
    {
        require_uniform_restart_state(mesh, state, d->trial_nonce);
        require_uniform_restart_configuration(
            mesh, d->options, d->eos, state, signature, model, d->qbmm_legacy_default_only);
        if (motion)
            require_uniform_restart_wall_interval(mesh, wall_interval);
        if (motion || explicit_family || pool_conversion || capillary)
        {
            collective_detail::require_uniform_value(mesh, controller_history, "QBMM restart controller diagnostics");
        }
        if (planar_kinetic)
        {
            collective_detail::require_uniform_value(mesh, controller_binding, "Planar kinetic QBMM restart binding");
            if (force)
                require_uniform_forced_family_history(mesh, *force, d->diagnostics, forced_interval);
        }
        else if (capillary)
        {
            collective_detail::require_uniform_value(
                mesh, int(force.has_value()), "QBMM capillary acceleration presence");
            collective_detail::require_uniform_value(
                mesh, controller_binding, "QBMM capillary configuration and force");
            if (force)
                require_uniform_forced_family_history(mesh, *force, d->diagnostics, forced_interval);
        }
        else if (pool_conversion)
        {
            collective_detail::require_uniform_value(
                mesh, pool_configuration, "QBMM restart BulkGas pool configuration");
            if (forced_pool)
                require_uniform_forced_family_history(mesh, *force, d->diagnostics, forced_interval);
        }
        else if (planar_linear && !planar_forced)
            collective_detail::require_uniform_value(
                mesh, planar_linear_controls, "Planar linear QBMM advancement controls");
        else if (tagged)
        {
            collective_detail::require_uniform_value(mesh, int(force.has_value()), "Tagged QBMM acceleration presence");
            collective_detail::require_uniform_value(
                mesh, physical_fingerprint, "Tagged QBMM physical provider binding");
            if (axial_kinetic)
                collective_detail::require_uniform_value(
                    mesh, controller_binding, "Axial kinetic QBMM controller binding");
            if (force)
                require_uniform_forced_family_history(mesh, *force, d->diagnostics, forced_interval);
        }
        if (kinetic)
            require_uniform_restart_kinetic_diagnostics(mesh, d->diagnostics);
        if (linear)
            require_uniform_restart_linear_diagnostics(mesh, d->diagnostics);
        require_uniform_restart_fourier_uncertainty(mesh, d->diagnostics);
        if (physical_walls)
            require_uniform_restart_wall_ledger(mesh, d->diagnostics);
    }
};

std::vector<std::byte> LowMachMixtureSolver::serialize_qbmm_restart() const
{
    return serialize_qbmm_restart_impl(nullptr, {}, 0);
}

std::vector<std::byte> LowMachMixtureSolver::serialize_qbmm_restart(
    const PlanarMotion& motion, std::string_view target_identity, std::uint64_t target_revision) const
{
    return serialize_qbmm_restart_impl(&motion, target_identity, target_revision);
}

std::vector<std::byte> LowMachMixtureSolver::serialize_qbmm_restart_impl(const PlanarMotion* motion,
    std::string_view target_identity, std::uint64_t target_revision,
    const ControllerRestartDiagnostics* controller_diagnostics) const
{
    const auto& mesh = *d->mesh;
    collective_detail::collective_local_validation(mesh, "Legacy QBMM portable restart capability",
        [&]
        {
            check(d->options.eqmom_families.empty() && !d->requires_coupled_restart(),
                "Sectional EQMOM, vented surface, vessel thermal, or turbulence state requires coupled v14 restart.");
        });
    const bool pool_conversion = d->options.qbmm_model.bulk_gas_conversion;
    const bool capillary = d->options.qbmm_model.capillarity;
    const bool count_only = d->options.qbmm_families.empty();
    const auto force = d->controller_active && !d->has_forced_family_provenance() &&
                               !(capillary && d->diagnostics.correctors > 0) &&
                               !(pool_conversion && d->explicit_family_force_recorded) &&
                               !(motion && count_only && d->count_only_force_provenance_recorded)
                           ? acceleration_vector(d->active_body_acceleration)
                           : d->diagnostics.body_acceleration_m_per_s2;

    Implementation::QbmmEncoder encoder(*d, motion, force);
    return encoder.run(target_identity, target_revision, controller_diagnostics);
}

} // namespace SimpleFluid::Reacting
