/** @file ReactingCoupledRestart.cc
 * @brief Hidden v14 coupled portable restart implementation for ReactingMixtureCoupler.
 */
#include "solvers/details/ReactingCoupledRestart.hh"

#include "equations/CollectiveValidation.hh"
#include "solvers/details/LowMachCoupledRestart.hh"
#include "solvers/details/LowMachCoupledRestartIo.hh"
#include "solvers/details/LowMachEqmomState.hh"
#include "utils/CompensatedSum.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

namespace SimpleFluid::Reacting::reacting_coupled_restart_detail
{
namespace
{
using IoWriter = coupled_restart_io::Writer;
using IoReader = coupled_restart_io::Reader;
using coupled_restart_io::checksum;
using coupled_restart_io::coupled_magic;
using coupled_restart_io::coupled_schema;
using coupled_restart_io::coupled_version;
using coupled_restart_io::require;
using coupled_restart_io::require_uniform_bytes;
using coupled_restart_io::word_size;

enum CapabilityFlag : std::uint64_t
{
    FlagQbmm = 1ULL << 0,
    FlagEqmom = 1ULL << 1,
    FlagPlanarMotion = 1ULL << 2,
    FlagVentedSurface = 1ULL << 3,
    FlagVesselThermal = 1ULL << 4,
    FlagTurbulence = 1ULL << 5,
    FlagBodyAcceleration = 1ULL << 6,
    FlagPhysicalWalls = 1ULL << 7
};

std::uint64_t capability_flags(const CouplerView& view) noexcept
{
    const auto& opts = view.flow.options();
    std::uint64_t flags = 0;
    if (!opts.qbmm_families.empty())
        flags |= FlagQbmm;
    if (!opts.eqmom_families.empty())
        flags |= FlagEqmom;
    if (view.motion != nullptr)
        flags |= FlagPlanarMotion;
    if (view.vented_surface != nullptr)
        flags |= FlagVentedSurface;
    if (view.vessel_thermal != nullptr)
        flags |= FlagVesselThermal;
    if (opts.turbulence.model != TurbulenceModelType::Laminar)
        flags |= FlagTurbulence;
    if (view.options.body_acceleration.has_value())
        flags |= FlagBodyAcceleration;
    if (opts.wall_momentum.policy == LowMachMixtureSolver::WallMomentumPolicy::PhysicalViscousWalls)
        flags |= FlagPhysicalWalls;
    return flags;
}

void validate_vessel_serializer(const CouplerView& view)
{
    if (!view.vessel_thermal)
        return;
    const auto& vt = view.options.vessel_thermal;
    require(vt && vt->portable_serializer.has_value(),
        "Coupled v14 portable restart with VesselThermal requires MixtureVesselThermalOptions::portable_serializer.");
    const auto& ps = *vt->portable_serializer;
    require(!ps.identity.empty() && ps.revision > 0 && bool(ps.serialize) && bool(ps.restore),
        "VesselThermalPortableSerializer requires non-empty identity, positive revision, and serialize/restore hooks.");
}

// The global flow frame records the last interval independently of the cumulative receiver.
void validate_escape_diagnostics(const CouplerView& view, const LowMachMixtureSolver::Diagnostics& diagnostics)
{
    const auto& surface = view.options.vented_surface;
    const auto& escape = diagnostics.eqmom_escape;
    const auto& families = view.flow.options().eqmom_families;
    const bool enabled = surface && surface->escape_eqmom && diagnostics.vented_surface && diagnostics.correctors > 0;
    require(escape.size() == (enabled ? families.size() : 0), "Coupled v14 escape phase layout differs.");
    for (size_t a = 0; a < escape.size(); ++a)
    {
        require(escape[a].has_value() == bool(families[a]), "Coupled v14 escape family binding differs.");
        if (!escape[a])
            continue;
        const auto& family = *families[a];
        const auto& packet = *escape[a];
        (void) eqmom_transport_detail::certify_eqmom_mass(
            family, packet.species_moles, packet.moments.moments, packet.mass_kg);
        detail::CompensatedSum<double> count;
        for (size_t s = 0; s < family.segments().size(); ++s)
            count += packet.moments.moments[family.moment_offset(s)];
        require(packet.count == count.value() && packet.material_volume_m3 >= 0. &&
                    packet.boundary_pressure_work_J == surface->ambient_pressure * packet.material_volume_m3,
            "Coupled v14 escape count, volume or ambient work is inconsistent.");
        if (packet.count == 0.)
            require(packet.mass_kg == 0. && packet.material_volume_m3 == 0. && packet.internal_energy_J == 0. &&
                        packet.physical_momentum == LowMachMixtureSolver::Vector{} &&
                        packet.drift_momentum == LowMachMixtureSolver::Vector{} &&
                        std::ranges::all_of(packet.moments.moments, [](double m) { return m == 0.; }),
                "Coupled v14 empty escape packet contains gas or momentum.");
        const double energy = packet.internal_energy_J, work = packet.boundary_pressure_work_J;
        const double scale = std::max(std::abs(energy), work);
        require(std::abs(packet.exported_enthalpy_J - (energy + work)) <=
                    2. * std::numeric_limits<double>::epsilon() * scale,
            "Coupled v14 outlet enthalpy differs from gas energy plus ambient work.");
    }
}

std::vector<std::byte> encode_uniform_config(const CouplerView& view)
{
    IoWriter w;
    w.text(view.configuration_signature);
    w.blob(coupled_restart_detail::Access::encode_solver_config(view.flow, view.motion));
    w.flag(view.options.vented_surface != nullptr);
    if (view.options.vented_surface)
        w.flag(view.options.vented_surface->escape_eqmom);
    w.flag(view.vessel_thermal != nullptr);
    if (view.vessel_thermal)
    {
        const auto& vt = *view.options.vessel_thermal;
        w.text(view.vessel_thermal->configuration_signature());
        w.word(view.vessel_thermal->recipient_phase());
        w.number(vt.minimum_relaxation);
        const auto& ps = *vt.portable_serializer;
        w.text(ps.identity);
        w.word(ps.revision);
    }
    return std::move(w.bytes);
}

void write_coupler_diagnostics(IoWriter& w, const ReactingMixtureCoupler::Diagnostics& d)
{
    w.flag(d.vented_surface.has_value());
    if (d.vented_surface)
    {
        w.signed_int(d.vented_surface->height_iterations);
        w.number(d.vented_surface->geometry_elevation);
    }
    const bool has_interval = d.correctors > 0;
    w.flag(has_interval);
    if (!has_interval)
        return;

    w.signed_int(d.correctors);
    w.double_vector(d.reaction_extents);
    w.double_vector(d.forward_reaction_extents);
    w.double_vector(d.reverse_reaction_extents);
    w.number(d.chemical_heat);
    w.number(d.external_heat);
    w.number(d.transfer_energy);
    w.number(d.external_mass);
    w.number(d.net_thermal_energy);
    w.double_vector(d.population_births);
    w.double_vector(d.population_deaths);
    w.double_vector(d.population_number_changes);
    w.word(d.maximum_qbmm_source_substeps);
    w.word(d.qbmm_source_substep_retries);
    w.flag(d.vessel_thermal.has_value());
    if (d.vessel_thermal)
    {
        const auto& vt = *d.vessel_thermal;
        w.text(vt.configuration_signature);
        w.word(vt.recipient_phase);
        w.number(vt.interval_start_s);
        w.number(vt.time_step_s);
        w.word(0); // Geometry epochs are process-local. Restore binds to the published mesh.
        w.signed_int(vt.evaluations);
        w.number(vt.maximum_residual);
        w.number(vt.outward_energy_j);
        w.number(vt.fluid_heat_added_j);
        w.word(vt.global_active_faces);
    }
}

ReactingMixtureCoupler::Diagnostics read_coupler_diagnostics(IoReader& r, std::size_t reactions, std::size_t phases,
    std::optional<std::size_t> local_vessel_faces, std::optional<int>& out_vented_iters,
    std::optional<double>& out_vented_elev)
{
    ReactingMixtureCoupler::Diagnostics d{};
    if (r.flag())
    {
        out_vented_iters = r.signed_int();
        out_vented_elev = r.number();
    }
    if (!r.flag())
        return d;

    d.correctors = r.signed_int();
    require(d.correctors > 0, "Coupled v14 accepted interval has no controller correctors.");
    d.reaction_extents = r.double_vector();
    d.forward_reaction_extents = r.double_vector();
    d.reverse_reaction_extents = r.double_vector();
    require(d.reaction_extents.size() == reactions && d.forward_reaction_extents.size() == reactions &&
                d.reverse_reaction_extents.size() == reactions,
        "Coupled v14 restart reaction extent dimensions differ.");
    d.chemical_heat = r.number();
    d.external_heat = r.number();
    d.transfer_energy = r.number();
    d.external_mass = r.number();
    d.net_thermal_energy = r.number();
    d.population_births = r.double_vector();
    d.population_deaths = r.double_vector();
    d.population_number_changes = r.double_vector();
    require(d.population_births.size() == phases && d.population_deaths.size() == phases &&
                d.population_number_changes.size() == phases,
        "Coupled v14 restart population diagnostic dimensions differ.");
    d.maximum_qbmm_source_substeps = r.word();
    d.qbmm_source_substep_retries = r.word();
    if (r.flag())
    {
        auto& vt = d.vessel_thermal.emplace();
        vt.configuration_signature = r.text();
        vt.recipient_phase = r.word();
        vt.interval_start_s = r.number();
        vt.time_step_s = r.number();
        r.expect_word(0, "Coupled v14 vessel diagnostics carry a process-local geometry epoch.");
        vt.evaluations = r.signed_int();
        vt.maximum_residual = r.number();
        vt.outward_energy_j = r.number();
        vt.fluid_heat_added_j = r.number();
        vt.global_active_faces = r.word();
        vt.local_active_faces = local_vessel_faces.value_or(0);
    }
    return d;
}
} // namespace

std::vector<std::byte> Access::serialize(const CouplerView& view)
{
    const auto& mesh = *view.flow.mesh();
    const auto flags = capability_flags(view);
    collective_detail::require_uniform_value(mesh, flags, "Coupled v14 restart capability flags");
    collective_detail::require_uniform_value(mesh, view.generation, "Coupled v14 controller generation");

    std::vector<std::byte> config_blob, vented_blob, host_blob, solver_shard, diag_blob;
    collective_detail::collective_local_validation(mesh, "Coupled v14 pre-serialization checks",
        [&]
        {
            require(view.generation != std::numeric_limits<std::uint64_t>::max(),
                "Reacting mixture controller generation exhausted.");
            validate_vessel_serializer(view);
            config_blob = encode_uniform_config(view);
            if (view.vented_surface)
                vented_blob = view.vented_surface->serialize_state();
            if (view.vessel_thermal)
                host_blob = view.options.vessel_thermal->portable_serializer->serialize();
            IoWriter dw;
            write_coupler_diagnostics(dw, view.diagnostics);
            diag_blob = std::move(dw.bytes);
        });

    require_uniform_bytes(mesh, config_blob, "Coupled v14 configuration disagrees across ranks");
    require_uniform_bytes(mesh, diag_blob, "Coupled v14 controller diagnostics disagree across ranks");
    if (view.vented_surface)
        require_uniform_bytes(mesh, vented_blob, "Coupled v14 vented surface state disagrees across ranks");

    solver_shard = coupled_restart_detail::Access::serialize_solver_shard(view.flow, view.motion);

    IoWriter w;
    std::uint64_t local_checksum = 0;
    collective_detail::collective_local_validation(mesh, "Coupled v14 shard assembly",
        [&]
        {
            w.word(coupled_magic);
            w.word(coupled_version);
            w.word(coupled_schema);
            w.word(flags);
            w.blob(config_blob);
            w.word(view.generation);
            w.blob(diag_blob);
            w.flag(view.vented_surface != nullptr);
            if (view.vented_surface)
                w.blob(vented_blob);
            w.flag(view.vessel_thermal != nullptr);
            if (view.vessel_thermal)
                w.blob(host_blob);
            w.blob(solver_shard);
            local_checksum = checksum(w.bytes);
            w.word(local_checksum);
        });

    std::uint64_t image_checksum = 0;
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_checksum, &image_checksum);
    w.word(image_checksum);
    return std::move(w.bytes);
}

void Access::restore(const CouplerView& view, std::span<const std::byte> payload)
{
    const auto& mesh = *view.flow.mesh();
    const auto expected_flags = capability_flags(view);
    collective_detail::require_uniform_value(mesh, view.generation, "Coupled v14 restore generation");
    collective_detail::require_uniform_value(mesh, expected_flags, "Coupled v14 restore capability flags");

    std::vector<std::byte> expected_config;
    std::span<const std::byte> archived_diag, archived_vented, archived_host, solver_shard;
    std::uint64_t saved_generation = 0, local_checksum = 0, archived_image_checksum = 0;
    std::optional<reacting_surface_detail::Checkpoint> prepared_surface;

    collective_detail::collective_local_validation(mesh, "Coupled v14 archive envelope preflight",
        [&]
        {
            require(view.generation != std::numeric_limits<std::uint64_t>::max(),
                "Reacting mixture controller generation exhausted.");
            validate_vessel_serializer(view);
            expected_config = encode_uniform_config(view);

            require(payload.size() >= 7 * word_size, "Truncated coupled v14 portable restart archive.");
            IoReader trailer(payload.last(2 * word_size));
            const std::uint64_t saved_checksum = trailer.word();
            archived_image_checksum = trailer.word();
            const auto body = payload.first(payload.size() - 2 * word_size);
            local_checksum = checksum(body);
            require(local_checksum == saved_checksum, "Coupled v14 portable restart shard checksum mismatch.");

            IoReader r(body);
            r.expect_word(coupled_magic, "Wrong coupled v14 portable restart magic.");
            r.expect_word(coupled_version, "Unsupported coupled portable restart version (expected v14).");
            r.expect_word(coupled_schema, "Unsupported coupled v14 portable restart schema.");
            r.expect_word(expected_flags, "Coupled v14 restart capability flags differ from receiver.");
            r.expect_blob(expected_config, "Coupled v14 restart configuration, schema, providers, or walls differ.");
            saved_generation = r.word();
            archived_diag = r.blob();
            const bool has_vented = r.flag();
            require(has_vented == (view.vented_surface != nullptr), "Coupled v14 vented surface presence differs.");
            if (has_vented)
            {
                archived_vented = r.blob();
                prepared_surface.emplace(
                    view.vented_surface->prepare_restore_state(archived_vented, view.options.mechanism->catalog()));
            }
            const bool has_vessel = r.flag();
            require(has_vessel == (view.vessel_thermal != nullptr), "Coupled v14 vessel thermal presence differs.");
            if (has_vessel)
                archived_host = r.blob();
            solver_shard = r.blob();
            require(r.remaining.empty(), "Trailing bytes in coupled v14 portable restart archive.");
        });

    require_uniform_bytes(mesh, expected_config, "Coupled v14 receiver configuration disagrees across ranks");
    require_uniform_bytes(mesh, archived_diag, "Coupled v14 archived controller diagnostics disagree across ranks");
    if (view.vented_surface)
        require_uniform_bytes(mesh, archived_vented, "Coupled v14 archived vented surface differs across ranks");
    collective_detail::require_uniform_value(mesh, saved_generation, "Coupled v14 archived generation");
    collective_detail::require_uniform_value(mesh, archived_image_checksum, "Coupled v14 image checksum");

    std::uint64_t actual_image_checksum = 0;
    Teuchos::reduceAll(
        *mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_checksum, &actual_image_checksum);
    require(actual_image_checksum == archived_image_checksum,
        "Coupled v14 restart ranks or empty-owner shards do not belong to the same saved image.");

    auto prepared_flow = coupled_restart_detail::Access::preflight_solver_shard(
        view.flow, view.motion, solver_shard, view.validate_cells);

    ReactingMixtureCoupler::Diagnostics restored_diag{};
    std::optional<int> vented_iters;
    std::optional<double> vented_elev;
    collective_detail::collective_local_validation(mesh, "Coupled v14 diagnostics validation",
        [&]
        {
            validate_escape_diagnostics(view, prepared_flow.diagnostics);
            const std::size_t nr = view.options.mechanism->reactions().size();
            const std::size_t np = view.options.phases.size();
            const std::optional<std::size_t> local_faces =
                prepared_flow.diagnostics.vessel_thermal
                    ? std::optional<std::size_t>(prepared_flow.diagnostics.vessel_thermal->face_receipts.size())
                    : std::nullopt;
            IoReader dr(archived_diag);
            restored_diag = read_coupler_diagnostics(dr, nr, np, local_faces, vented_iters, vented_elev);
            require(dr.remaining.empty(), "Trailing bytes in coupled v14 diagnostics.");
            require(vented_iters.has_value() == (view.vented_surface != nullptr),
                "Coupled v14 vented diagnostics presence differs.");
            if (prepared_surface)
            {
                require(*vented_iters >= 0 && *vented_elev == prepared_flow.surface_elevation,
                    "Coupled v14 vented diagnostics disagree with the saved motion frame.");
                restored_diag.vented_surface = reacting_surface_detail::ReactingVentedSurface::checkpoint_diagnostics(
                    *prepared_surface, *vented_iters, *vented_elev);
            }
        });

    SP<const ThermalStepParticipant<DefaultTpetraTypes>::State> prior_vessel_state;
    if (view.vessel_thermal)
    {
        collective_detail::collective_local_validation(mesh, "Capture external thermal participant baseline",
            [&]
            {
                prior_vessel_state = view.vessel_thermal->participant()->capture_state();
                require(bool(prior_vessel_state),
                    "ThermalStepParticipant::capture_state returned null before portable restore.");
            });
    }

    bool participant_restore_started = false;
    const auto stage_controller = [&]()
    {
        collective_detail::collective_local_validation(mesh, "Stage coupled v14 controller diagnostics",
            [&]
            {
                restored_diag.flow = prepared_flow.diagnostics;
                if (restored_diag.vessel_thermal)
                    restored_diag.vessel_thermal->geometry_epoch = mesh.geometry_epoch();
            });
        if (!view.vessel_thermal)
            return;
        participant_restore_started = true;
        collective_detail::collective_local_validation(mesh, "Restore external thermal participant shard",
            [&]
            {
                const auto& vt = *view.options.vessel_thermal;
                vt.portable_serializer->restore(archived_host);
                require(view.vessel_thermal->participant()->configuration_signature() ==
                            view.vessel_thermal->configuration_signature(),
                    "Restored ThermalStepParticipant configuration signature changed.");
            });
    };
    std::function<void()> on_staged_before_publish;
    collective_detail::collective_local_validation(
        mesh, "Prepare coupled v14 controller staging callback", [&] { on_staged_before_publish = stage_controller; });

    try
    {
        coupled_restart_detail::Access::apply_prepared_restore(
            view.flow, view.motion, view.lease, std::move(prepared_flow), on_staged_before_publish);
    }
    catch (...)
    {
        if (participant_restore_started)
            collective_detail::collective_local_validation(mesh, "Restore external thermal participant baseline",
                [&] { view.vessel_thermal->participant()->restore_state(*prior_vessel_state); });
        throw;
    }

    if (prepared_surface)
        view.vented_surface->publish(std::move(*prepared_surface));
    static_assert(std::is_nothrow_move_assignable_v<ReactingMixtureCoupler::Diagnostics>);
    view.diagnostics = std::move(restored_diag);
    ++view.generation;
}
} // namespace SimpleFluid::Reacting::reacting_coupled_restart_detail
