/** @file Configuration.cc
 * @brief Archive version compatibility, ordered map and physical provider identities.
 */
#include "solvers/details/qbmm_restart/Archive.hh"

#include "equations/CollectiveValidation.hh"
#include "geometry/GeometryExecutionGuard.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "solvers/details/LowMachViscousMomentum.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <variant>

namespace SimpleFluid::Reacting::qbmm_restart_detail
{
using low_mach_detail::LO;

bool is_planar_capillary_kinetic_payload(RestartPayload payload)
{
    return payload == RestartPayload::PlanarCapillaryKinetic || payload == RestartPayload::PlanarForcedCapillaryKinetic;
}

bool is_planar_kinetic_payload(RestartPayload payload)
{
    return payload == RestartPayload::PlanarKinetic || payload == RestartPayload::PlanarForcedKinetic ||
           is_planar_capillary_kinetic_payload(payload);
}

bool is_planar_forced_payload(RestartPayload payload)
{
    return payload == RestartPayload::PlanarForcedImplicit || payload == RestartPayload::PlanarForcedLinear ||
           payload == RestartPayload::PlanarForcedKinetic || payload == RestartPayload::PlanarForcedCapillaryKinetic;
}

bool is_kinetic_payload(RestartPayload payload)
{
    return payload == RestartPayload::FixedKinetic || payload == RestartPayload::FixedAxialKinetic ||
           payload == RestartPayload::CapillaryKinetic || payload == RestartPayload::CapillaryAxialKinetic ||
           is_planar_kinetic_payload(payload);
}

bool is_tvd_mc_payload(RestartPayload payload)
{
    return payload == RestartPayload::FixedLinearTvdMc || payload == RestartPayload::CapillaryLinearTvdMc;
}

bool is_planar_linear_payload(RestartPayload payload)
{
    return payload == RestartPayload::PlanarLinear || payload == RestartPayload::PlanarForcedLinear ||
           payload == RestartPayload::PlanarCapillaryLinear || payload == RestartPayload::PlanarCapillaryLinearTvdMc;
}

bool is_linear_payload(RestartPayload payload)
{
    return payload == RestartPayload::FixedLinear || payload == RestartPayload::CapillaryLinear ||
           is_tvd_mc_payload(payload) || is_planar_linear_payload(payload);
}

// Versions through 8 imply a payload. New versions carry a wire tag before the partition stamp.
RestartPayload decode_restart_payload(std::uint64_t version, RestartReader& reader)
{
    switch (version)
    {
        case 1:
        case 2:
        case 3:
        case 4:
        case qbmm_fixed_restart_version:
            return RestartPayload::FixedImplicit;
        case qbmm_planar_restart_version:
            return RestartPayload::PlanarImplicit;
        case qbmm_kinetic_restart_version:
            return RestartPayload::FixedKinetic;
        case qbmm_linear_restart_version:
            return RestartPayload::FixedLinear;
        case qbmm_tagged_restart_version: {
            std::uint64_t tag = 0;
            reader(tag);
            check(tag == static_cast<std::uint64_t>(RestartPayload::FixedKinetic) ||
                      tag == static_cast<std::uint64_t>(RestartPayload::FixedLinear) ||
                      tag == static_cast<std::uint64_t>(RestartPayload::FixedAxialKinetic) ||
                      tag == static_cast<std::uint64_t>(RestartPayload::FixedLinearTvdMc) ||
                      tag == static_cast<std::uint64_t>(RestartPayload::PlanarLinear) ||
                      tag == static_cast<std::uint64_t>(RestartPayload::PlanarForcedImplicit) ||
                      tag == static_cast<std::uint64_t>(RestartPayload::PlanarForcedLinear),
                "Unknown v9 QBMM payload type.");
            return static_cast<RestartPayload>(tag);
        }
        case qbmm_pool_restart_version: {
            std::uint64_t tag = 0;
            reader(tag);
            check(tag >= static_cast<std::uint64_t>(RestartPayload::FixedImplicitBulkGasPool) &&
                      tag <= static_cast<std::uint64_t>(RestartPayload::FixedSlipImplicitBulkGasPool),
                "Unknown v10 QBMM payload type.");
            return static_cast<RestartPayload>(tag);
        }
        case qbmm_capillary_restart_version: {
            std::uint64_t tag = 0;
            reader(tag);
            check(tag >= static_cast<std::uint64_t>(RestartPayload::CapillaryImplicit) &&
                      tag <= static_cast<std::uint64_t>(RestartPayload::PlanarCapillaryLinearTvdMc),
                "Unknown v11 QBMM capillary payload type.");
            return static_cast<RestartPayload>(tag);
        }
        case qbmm_planar_kinetic_restart_version: {
            std::uint64_t tag = 0;
            reader(tag);
            const auto type = static_cast<RestartPayload>(tag);
            check(is_planar_kinetic_payload(type), "Unknown v12 QBMM planar kinetic payload type.");
            return type;
        }
        default:
            throw std::invalid_argument("Unknown QBMM restart version.");
    }
}

RestartPayload configured_restart_payload(
    const Solver::Options& options, const Solver::Mesh& mesh, bool motion, bool force)
{
    if (motion && uses_qbmm_kinetic_transport(options.qbmm_model))
    {
        if (options.qbmm_model.capillarity)
            return force ? RestartPayload::PlanarForcedCapillaryKinetic : RestartPayload::PlanarCapillaryKinetic;
        return force ? RestartPayload::PlanarForcedKinetic : RestartPayload::PlanarKinetic;
    }
    if (options.qbmm_model.capillarity)
    {
        if (motion)
        {
            if (uses_qbmm_linear_transport(options.qbmm_model))
                return options.qbmm_model.linear_slope_limiter == QbmmModelOptions::LinearSlopeLimiter::TvdMc
                           ? RestartPayload::PlanarCapillaryLinearTvdMc
                           : RestartPayload::PlanarCapillaryLinear;
            return options.qbmm_model.velocity == QbmmModelOptions::Velocity::SuppliedPhaseSlip
                       ? RestartPayload::PlanarCapillaryImplicitSlip
                       : RestartPayload::PlanarCapillaryImplicit;
        }
        if (qbmm_detail::uses_axial_kinetic_transport(options, mesh))
            return RestartPayload::CapillaryAxialKinetic;
        if (uses_qbmm_kinetic_transport(options.qbmm_model))
            return RestartPayload::CapillaryKinetic;
        if (uses_qbmm_linear_transport(options.qbmm_model))
            return options.qbmm_model.linear_slope_limiter == QbmmModelOptions::LinearSlopeLimiter::TvdMc
                       ? RestartPayload::CapillaryLinearTvdMc
                       : RestartPayload::CapillaryLinear;
        return options.qbmm_model.velocity == QbmmModelOptions::Velocity::SuppliedPhaseSlip
                   ? RestartPayload::CapillaryImplicitSlip
                   : RestartPayload::CapillaryImplicit;
    }
    if (options.qbmm_model.bulk_gas_conversion)
    {
        if (motion)
            return RestartPayload::PlanarImplicitBulkGasPool;
        if (force)
            return RestartPayload::ForcedImplicitBulkGasPool;
        if (options.qbmm_model.velocity == QbmmModelOptions::Velocity::SuppliedPhaseSlip)
            return RestartPayload::FixedSlipImplicitBulkGasPool;
        return RestartPayload::FixedImplicitBulkGasPool;
    }
    if (motion)
    {
        if (uses_qbmm_linear_transport(options.qbmm_model))
            return force ? RestartPayload::PlanarForcedLinear : RestartPayload::PlanarLinear;
        if (force && options.qbmm_model.family_transport == QbmmModelOptions::FamilyTransport::NativeImplicit)
            return RestartPayload::PlanarForcedImplicit;
        return RestartPayload::PlanarImplicit;
    }
    if (qbmm_detail::uses_axial_kinetic_transport(options, mesh))
        return RestartPayload::FixedAxialKinetic;
    if (uses_qbmm_kinetic_transport(options.qbmm_model))
        return RestartPayload::FixedKinetic;
    if (uses_qbmm_linear_transport(options.qbmm_model))
        return options.qbmm_model.linear_slope_limiter == QbmmModelOptions::LinearSlopeLimiter::TvdMc
                   ? RestartPayload::FixedLinearTvdMc
                   : RestartPayload::FixedLinear;
    return RestartPayload::FixedImplicit;
}

std::uint64_t restart_checksum(std::span<const std::byte> payload)
{
    RestartHash hash;
    for (const auto byte : payload)
        hash.byte(std::to_integer<unsigned char>(byte));
    return hash.value;
}

std::uint64_t restart_partition_fingerprint(const Solver::Mesh& mesh)
{
    const auto execution = acquire_mesh_execution(mesh);
    const auto lease = mesh.visit(
        [](const auto& native) -> std::optional<GeometryExecutionGuard::ReadLease>
        {
            if constexpr (requires { native.acquire_geometry_read(); })
                return native.acquire_geometry_read();
            return {};
        });
    const auto comm = mesh.owned_cell_map()->getComm();
    RestartHash hash;
    hash.word(static_cast<std::uint64_t>(comm->getSize()));
    hash.word(static_cast<std::uint64_t>(comm->getRank()));
    hash.word(mesh.owned_cell_map()->getGlobalNumElements());
    hash.word(mesh.owned_face_map()->getGlobalNumElements());
    hash.word(mesh.num_owned_cells());
    hash.word(mesh.num_local_cells());
    hash.word(mesh.num_owned_faces());
    hash.word(mesh.num_faces());
    hash.word(mesh.variant().index());
    mesh.visit(
        [&](const auto& native)
        {
            if constexpr (requires {
                              native.cell_edges()[0];
                              native.indexer().periodic_dimensions[0];
                          })
            {
                for (size_t axis = 0; axis < 3; ++axis)
                {
                    hash.word(native.indexer().periodic_dimensions[axis]);
                    const auto& edges = native.cell_edges()[axis];
                    hash.word(edges.size());
                    for (const double edge : edges)
                        hash.number(edge);
                }
            }
            else if constexpr (requires {
                                   native.xy_nodes();
                                   native.xy_cell_nodes();
                                   native.z_edges();
                               })
            {
                hash.word(native.indexer().axial_periodic);
                hash.word(native.xy_nodes().size());
                for (const auto& node : native.xy_nodes())
                    hash.vector(node);
                hash.word(native.xy_cell_nodes().size());
                for (const auto& nodes : native.xy_cell_nodes())
                {
                    hash.word(nodes.size());
                    for (const auto node : nodes)
                        hash.word(node);
                }
                hash.word(native.z_edges().size());
                for (const double edge : native.z_edges())
                    hash.number(edge);
            }
        });
    for (size_t c = 0; c < mesh.num_local_cells(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        hash.word(static_cast<std::uint64_t>(mesh.cell_global_id(cell)));
        hash.word(static_cast<std::uint64_t>(mesh.cell_geometry_global_id(cell)));
        hash.number(mesh.cell_volume(cell));
        hash.vector(mesh.cell_centroid(cell));
        mesh.visit_cell_faces(cell,
            [&](LO face, auto native_face, auto, const auto& native)
            {
                hash.word(static_cast<std::uint64_t>(face));
                if constexpr (requires { native.face_nodes(native_face); })
                {
                    const auto& nodes = native.face_nodes(native_face);
                    hash.word(nodes.size());
                    for (const auto node : nodes)
                    {
                        hash.word(static_cast<std::uint64_t>(native.node_local_id(node)));
                        hash.vector(native.node_coordinates(node));
                    }
                }
            });
        hash.word(std::numeric_limits<std::uint64_t>::max()); // End of ordered incidence row.
    }
    for (size_t f = 0; f < mesh.num_faces(); ++f)
    {
        const auto face = static_cast<LO>(f);
        const auto owner = mesh.owner_cell(face);
        hash.word(static_cast<std::uint64_t>(mesh.face_global_id(face)));
        hash.word(static_cast<std::uint64_t>(mesh.face_geometry_global_id(face)));
        hash.word(static_cast<std::uint64_t>(owner));
        // Native periodic links are represented by the mapped neighbor.
        hash.word(static_cast<std::uint64_t>(mesh.neighbor_cell(face)));
        hash.vector(mesh.face_centroid(face));
        hash.vector(mesh.face_area_vector(face));
        hash.word(mesh.is_geometry_exterior_face(face));
        hash.word(mesh.is_boundary_face(face));
        if (mesh.is_boundary_face(face))
            hash.word(static_cast<std::uint64_t>(mesh.boundary_id(face)));
    }
    return hash.value;
}

std::uint64_t restart_ordered_maps_fingerprint(const Solver::Mesh& mesh)
{
    RestartHash hash;
    const auto comm = mesh.owned_cell_map()->getComm();
    hash.word(static_cast<std::uint64_t>(comm->getSize()));
    hash.word(static_cast<std::uint64_t>(comm->getRank()));
    for (const auto& map : {mesh.owned_cell_map(), mesh.overlap_cell_map(), mesh.owned_face_map(),
             mesh.overlap_face_map(), mesh.boundary_face_map()})
    {
        hash.word(map->getGlobalNumElements());
        hash.word(static_cast<std::uint64_t>(map->getIndexBase()));
        const auto ids = map->getLocalElementList();
        hash.word(ids.size());
        for (const auto id : ids)
            hash.word(static_cast<std::uint64_t>(id));
    }
    return hash.value;
}

std::uint64_t restart_planar_configuration_fingerprint(
    const Solver::PlanarMotion& motion, std::string_view target_identity, std::uint64_t target_revision)
{
    check(!target_identity.empty() && target_revision != 0,
        "Planar QBMM restart requires an immutable target-law identity and positive revision.");
    const auto& options = motion.options();
    RestartHash hash;
    hash.string(target_identity);
    hash.word(target_revision);
    hash.string(motion.mesh_family());
    const auto& mesh = *motion.mesh_ptr();
    if (const auto* composite = std::get_if<Solver::Mesh::MultiRegionPtr>(&mesh.variant()))
    {
        const auto execution = acquire_mesh_execution(mesh);
        hash.string((*composite)->configuration_signature());
    }
    hash.word(static_cast<std::uint64_t>(options.axis));
    for (const auto& edges : motion.reference_geometry_edges())
    {
        hash.word(edges.size());
        for (const auto edge : edges)
            hash.number(edge);
    }
    for (const auto& option : {options.deformation_start_elevation, options.maximum_level_change,
             options.quality_limits.maximum_growth_ratio, options.quality_limits.maximum_non_orthogonality_degrees,
             options.quality_limits.maximum_skewness, options.quality_limits.maximum_aspect_ratio})
    {
        hash.word(option.has_value());
        if (option)
            hash.number(*option);
    }
    hash.number(options.gcl_absolute_tolerance);
    hash.number(options.gcl_relative_tolerance);
    return hash.value;
}

std::uint64_t restart_schema_fingerprint(
    const Solver::Options& options, std::span<const std::shared_ptr<const MixtureThermodynamics>> eos)
{
    RestartHash hash;
    hash.word(eos.size());
    hash.word(static_cast<std::uint64_t>(options.thermal_mode));
    for (size_t phase = 0; phase < eos.size(); ++phase)
    {
        const auto& role = options.phase_roles[phase];
        const auto& provider = *eos[phase];
        const auto& bounds = provider.bounds();
        hash.word(static_cast<std::uint64_t>(role.role));
        hash.string(role.identity);
        hash.word(static_cast<std::uint64_t>(provider.kind()));
        hash.word(static_cast<std::uint64_t>(provider.energy_convention()));
        hash.word(static_cast<std::uint64_t>(provider.enthalpy_pressure_dependence()));
        hash.number(bounds.minimum_temperature);
        hash.number(bounds.maximum_temperature);
        hash.number(bounds.minimum_pressure);
        hash.number(bounds.maximum_pressure);
    }
    return hash.value;
}

RestartModel restart_model_code(const Solver::Options& options)
{
    const auto& model = options.qbmm_model;
    check(model.transport.mode == FVM::AssemblyMode::Transient &&
              model.transport.time == FVM::ScalarTimeScheme::BackwardEuler &&
              model.transport.convection == FVM::ScalarConvectionScheme::Upwind && !model.variable_composition &&
              !model.cross_family_coalescence && !model.independent_node_temperatures,
        "QBMM restart requires the admitted fixed-composition backward-Euler upwind model.");
    check(!model.bulk_gas_conversion || (model.family_transport == QbmmModelOptions::FamilyTransport::NativeImplicit &&
                                            (model.velocity == QbmmModelOptions::Velocity::SharedCarrier ||
                                                model.velocity == QbmmModelOptions::Velocity::SuppliedPhaseSlip)),
        "QBMM pool restart requires native implicit transport with shared-carrier or supplied-slip velocity.");
    // Explicit wire codes: enum declaration order is not an archive contract.
    switch (model.velocity)
    {
        case QbmmModelOptions::Velocity::SharedCarrier:
            return uses_qbmm_linear_transport(model) ? RestartModel::LinearSharedCarrier
                                                     : RestartModel::ImplicitSharedCarrier;
        case QbmmModelOptions::Velocity::SuppliedPhaseSlip:
            return uses_qbmm_linear_transport(model) ? RestartModel::LinearPhaseSlip : RestartModel::ImplicitPhaseSlip;
        case QbmmModelOptions::Velocity::NodeDependentSlip:
            check(uses_qbmm_kinetic_transport(model), "QBMM restart node slip requires the kinetic integrator.");
            return RestartModel::KineticNodeSlip;
        default:
            throw std::invalid_argument("QBMM restart has an unsupported velocity model.");
    }
}

std::uint64_t restart_kinetic_policy_fingerprint(const Solver::Options& options)
{
    RestartHash hash;
    hash.word(1); // Kinetic Euler and exact-zero symmetric donor derivative policy.
    hash.number(options.qbmm_model.kinetic_cfl);
    hash.word(options.qbmm_model.maximum_kinetic_substeps);
    hash.word(options.qbmm_node_slip_laws.size());
    for (const auto& law : options.qbmm_node_slip_laws)
    {
        hash.word(bool(law));
        if (law)
            hash.string(qbmm_node_slip_signature(*law));
    }
    return hash.value;
}

std::uint64_t restart_advance_controls(const Solver::Options& options)
{
    // Preserve the legacy physical advancement fingerprint across scalar and
    // grouped execution. The multi-RHS policy and width tune the same operator.
    RestartHash hash;
    hash.number(options.minimum_pressure);
    hash.number(options.maximum_pressure);
    hash.number(options.volume_relative_tolerance);
    hash.number(options.conservation_relative_tolerance);
    hash.number(options.continuity_tolerance);
    hash.number(options.source_relative_tolerance);
    hash.number(options.thermal_relative_tolerance);
    hash.word(options.maximum_correctors);
    hash.word(options.maximum_pressure_iterations);
    hash.word(options.maximum_caloric_seed_evaluations);
    hash.word(bool(options.caloric_domain_provider));
    if (options.caloric_domain_provider)
    {
        hash.string(options.caloric_domain_provider->identity);
        hash.word(options.caloric_domain_provider->revision);
    }
    hash.word(bool(options.mixture_dynamic_viscosity));
    const auto append = [&](const LinearSolverOptions& policy)
    {
        hash.word(static_cast<std::uint64_t>(policy.backend));
        hash.word(static_cast<std::uint64_t>(policy.preconditioner));
        hash.word(policy.reuse_preconditioner);
        hash.word(policy.max_iterations);
        hash.number(policy.tolerance);
    };
    append(options.linear);
    const auto differs = [&](const LinearSolverOptions& policy)
    {
        return policy.backend != options.linear.backend || policy.preconditioner != options.linear.preconditioner ||
               policy.reuse_preconditioner != options.linear.reuse_preconditioner ||
               policy.max_iterations != options.linear.max_iterations || policy.tolerance != options.linear.tolerance;
    };
    const auto& momentum = options.momentum_linear ? *options.momentum_linear : options.linear;
    const auto& carrier = options.carrier_transport_linear ? *options.carrier_transport_linear : options.linear;
    if (differs(momentum) || differs(carrier))
    {
        hash.string("low-mach-linear-policies-v1");
        append(momentum);
        append(carrier);
    }
    return hash.value;
}

static std::uint64_t restart_physical_fingerprint(const Solver::Options& options,
    std::span<const std::shared_ptr<const MixtureThermodynamics>> eos, std::string_view domain, bool require_identity)
{
    RestartHash hash;
    hash.string(domain);
    hash.word(restart_schema_fingerprint(options, eos));
    hash.word(eos.front()->catalog().fingerprint());
    const std::optional<ThermalLawIdentity> no_identity;
    const auto append_identity = [&](const std::optional<ThermalLawIdentity>& identity)
    {
        hash.word(identity.has_value());
        if (identity)
        {
            hash.string(identity->identity);
            hash.word(identity->revision);
            hash.word(identity->schema_fingerprint);
        }
    };
    for (size_t phase = 0; phase < eos.size(); ++phase)
    {
        const auto ideal = eos[phase]->builtin_ideal_gas_identity();
        const auto& supplied =
            options.qbmm_eos_law_identities.empty() ? no_identity : options.qbmm_eos_law_identities[phase];
        check(!require_identity || (ideal && !ideal->has_supplied_transport) || supplied,
            "Tagged QBMM restart requires a declared identity for each supplied EOS or EOS transport law.");
        hash.word(ideal.has_value());
        if (ideal)
        {
            hash.number(ideal->gas_constant);
            hash.word(ideal->has_supplied_transport);
            hash.word(ideal->caloric.size());
            for (const auto& species : ideal->caloric)
            {
                hash.number(species.molar_heat_capacity_v);
                hash.number(species.reference_temperature);
                hash.number(species.reference_internal_energy);
            }
        }
        append_identity(supplied);
    }
    check(!require_identity || !options.mixture_dynamic_viscosity || options.qbmm_mixture_viscosity_identity,
        "Tagged QBMM restart requires a declared identity for its supplied mixture viscosity law.");
    append_identity(options.qbmm_mixture_viscosity_identity);
    return hash.value;
}

RestartWriter restart_pool_configuration(const Solver::Options& options,
    std::span<const std::shared_ptr<const MixtureThermodynamics>> eos, RestartPayload type)
{
    check(bool(options.qbmm_bulk_gas_pool), "QBMM pool restart requires its BulkGas phase binding.");
    const auto& pool = *options.qbmm_bulk_gas_pool;
    const auto species = pool.catalog().species();
    RestartWriter header;
    header(qbmm_pool_restart_policy_revision, restart_advance_controls(options),
        restart_physical_fingerprint(
            options, eos, "implicit-pool-physical-providers-v1", type == RestartPayload::ForcedImplicitBulkGasPool),
        static_cast<std::uint64_t>(pool.phase_index()), static_cast<std::uint64_t>(pool.direction()),
        pool.fingerprint());
    header.string(pool.phase_identity());
    header(static_cast<std::uint64_t>(species.size()));
    for (const auto& member : species)
        header(static_cast<std::uint64_t>(member.id), pool.permits(member.id));
    header(static_cast<std::uint64_t>(options.qbmm_families.size()));
    for (const auto& family : options.qbmm_families)
    {
        header(bool(family));
        if (!family)
            continue;
        const auto& versions = family->closure_versions();
        header(versions.inversion, versions.thermodynamics, versions.transport, versions.source);
        header.string(versions.source_identity);
        header(static_cast<std::uint64_t>(versions.laws.size()));
        for (const auto& law : versions.laws)
            header.string(qbmm_law_signature(law));
    }
    return header;
}

RestartWriter restart_capillary_configuration(
    const Solver::Options& options, std::span<const std::shared_ptr<const MixtureThermodynamics>> eos, bool planar)
{
    validate_qbmm_capillary_energy_basis(options.qbmm_capillary_energy_basis);
    RestartWriter header;
    // Mechanical gas internal energy is the sole admitted v11 basis and has wire code zero.
    header(qbmm_capillary_restart_policy_revision, std::uint64_t{0}, restart_advance_controls(options),
        restart_physical_fingerprint(options, eos, "capillary-physical-providers-v1", true),
        options.linear.absolute_tolerance, static_cast<std::uint64_t>(options.qbmm_surface_tension_laws.size()));
    for (const auto& law : options.qbmm_surface_tension_laws)
    {
        header(bool(law));
        if (law)
            header.string(surface_tension_law_signature(*law));
    }
    if (uses_qbmm_kinetic_transport(options.qbmm_model))
        header(Solver::balanced_kinetic_pressure_revision, Solver::forced_kinetic_thermal_revision);
    else if (uses_qbmm_linear_transport(options.qbmm_model))
        header(Solver::balanced_linear_pressure_revision, Solver::forced_linear_thermal_revision);
    if (planar)
    {
        if (uses_qbmm_linear_transport(options.qbmm_model))
            header(qbmm_planar_linear_transport_revision, qbmm_planar_forced_linear_restart_revision);
        else
            header(qbmm_planar_forced_implicit_restart_revision);
    }
    return header;
}

RestartWriter restart_planar_kinetic_configuration(
    const Solver::Options& options, std::span<const std::shared_ptr<const MixtureThermodynamics>> eos)
{
    RestartWriter header;
    header(qbmm_planar_kinetic_transport_revision, restart_kinetic_policy_fingerprint(options));
    if (options.qbmm_model.capillarity)
    {
        // The moving revision above identifies the ALE policy. Reuse the constitutive capillary
        // record without adding either of the legacy planar implicit or SSPRK2 revisions.
        const auto capillary = restart_capillary_configuration(options, eos, false);
        header.bytes.insert(header.bytes.end(), capillary.bytes.begin(), capillary.bytes.end());
    }
    else
        header(Solver::balanced_kinetic_pressure_revision, Solver::forced_kinetic_thermal_revision,
            restart_advance_controls(options), options.linear.absolute_tolerance,
            restart_physical_fingerprint(options, eos, "planar-kinetic-physical-providers-v1", true));
    return header;
}

std::uint64_t restart_forced_physical_fingerprint(const Solver::Options& options,
    std::span<const std::shared_ptr<const MixtureThermodynamics>> eos, QbmmModelOptions::FamilyTransport transport,
    bool axial_kinetic)
{
    const auto domain =
        axial_kinetic                                                    ? "axial-kinetic-physical-providers-v1"
        : transport == QbmmModelOptions::FamilyTransport::KineticEuler   ? "forced-kinetic-physical-providers-v1"
        : transport == QbmmModelOptions::FamilyTransport::NativeImplicit ? "implicit-pool-physical-providers-v1"
                                                                         : "forced-linear-physical-providers-v1";
    return restart_physical_fingerprint(options, eos, domain, true);
}

std::uint64_t restart_planar_forced_fingerprint(
    const Solver::Options& options, std::span<const std::shared_ptr<const MixtureThermodynamics>> eos, bool linear)
{
    RestartHash hash;
    hash.word(restart_advance_controls(options));
    // Include the absolute tolerance omitted from the legacy advancement fingerprint.
    hash.number(options.linear.absolute_tolerance);
    if (linear)
        hash.word(qbmm_planar_linear_transport_revision);
    hash.word(restart_physical_fingerprint(options, eos,
        linear ? "planar-forced-linear-physical-providers-v1" : "planar-forced-implicit-physical-providers-v1", true));
    return hash.value;
}

std::uint64_t restart_force_binding(
    std::uint64_t signature, const Solver::Vector& acceleration, std::uint64_t physical_fingerprint)
{
    RestartHash hash;
    hash.word(signature);
    hash.vector(acceleration);
    hash.word(physical_fingerprint);
    return hash.value;
}

std::uint64_t restart_fixed_controller_binding(
    std::optional<std::uint64_t> signature, std::optional<Solver::Vector> force, std::uint64_t physical_fingerprint)
{
    RestartHash hash;
    hash.word(signature.has_value());
    hash.word(signature.value_or(0));
    hash.word(force.has_value());
    if (force)
        hash.vector(*force);
    hash.word(physical_fingerprint);
    return hash.value;
}

void validate_legacy_restart_model(const Solver::Options& options)
{
    check(!options.qbmm_model.bulk_gas_conversion && !options.qbmm_model.capillarity &&
              restart_model_code(options) == RestartModel::ImplicitSharedCarrier,
        "QBMM restart versions 1-4 require the zero-slip shared-carrier model.");
    for (const auto& family : options.qbmm_families)
        check(!family || family->closure_versions().laws.empty(),
            "QBMM restart versions 1-4 have no supplied constitutive-law metadata.");
}

void require_uniform_restart_configuration(const Solver::Mesh& mesh, const Solver::Options& options,
    std::span<const std::shared_ptr<const MixtureThermodynamics>> eos, const Solver::State& state,
    std::optional<std::uint64_t> controller, RestartModel model, bool legacy_default_only)
{
    RestartHash hash;
    collective_detail::collective_local_validation(mesh, "QBMM restart fingerprint preparation",
        [&]
        {
            hash.word(restart_schema_fingerprint(options, eos));
            hash.word(eos.front()->catalog().fingerprint());
            hash.word(static_cast<std::uint64_t>(model));
            if (uses_qbmm_kinetic_transport(options.qbmm_model))
                hash.word(restart_kinetic_policy_fingerprint(options));
            if (uses_qbmm_linear_transport(options.qbmm_model))
            {
                hash.word(qbmm_linear_transport_revision);
                hash.number(options.qbmm_model.linear_cfl);
                hash.word(options.qbmm_model.maximum_linear_substeps);
                hash.word(static_cast<std::uint64_t>(options.qbmm_model.linear_slope_limiter));
            }
            hash.word(legacy_default_only);
            hash.word(state.qbmm_families.size());
            for (const auto& stamp : state.qbmm_families)
            {
                hash.word(stamp.has_value());
                if (stamp)
                {
                    hash.word(stamp->catalog_fingerprint);
                    hash.word(stamp->family_fingerprint);
                    hash.number(stamp->mass_scale_kg);
                }
            }
        });
    collective_detail::require_uniform_value(mesh, hash.value, "QBMM restart model and family schema");
    collective_detail::require_uniform_value(mesh, int(controller.has_value()), "QBMM restart controller presence");
    collective_detail::require_uniform_value(mesh, controller.value_or(0), "QBMM restart controller signature");
}

RestartWriter restart_wall_momentum_binding(
    const Solver::Options& options, std::span<const std::shared_ptr<const MixtureThermodynamics>> eos)
{
    RestartWriter writer;
    const auto& walls = options.wall_momentum;
    writer(restart_physical_fingerprint(options, eos, "QBMM physical viscous walls", true),
        static_cast<int>(walls.stress), static_cast<std::uint64_t>(walls.patches.size()));
    for (const auto& [name, patch] : walls.patches)
    {
        writer.string(name);
        writer(static_cast<int>(patch.condition), patch.tangential_velocity);
    }
    return writer;
}

} // namespace SimpleFluid::Reacting::qbmm_restart_detail
