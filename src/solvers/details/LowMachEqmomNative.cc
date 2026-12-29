/** @file LowMachEqmomNative.cc
 * @brief Sectional EQMOM state, transport, and conservative packet adapters.
 */
#include "solvers/details/LowMachEqmomNative.hh"

#include "FVM/details/FieldStoredTransportSystem.hh"
#include "MoM/quadratures/details/EqmomBetaReductionApply.hh"
#include "equations/CollectiveValidation.hh"
#include "geometry/GeometryExecutionGuard.hh"
#include "solvers/details/LowMachEqmomFacade.hh"
#include "solvers/details/LowMachEqmomNativeSources.hh"
#include "solvers/details/LowMachEqmomTransport.hh"
#include "solvers/details/LowMachPlanarGeometry.hh"
#include "solvers/details/LowMachSourceStage.hh"
#include "solvers/details/LowMachVentedSurface.hh"
#include "utils/Require.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace SimpleFluid::Reacting::eqmom_native_detail
{
namespace
{
using namespace eqmom_transport_detail;
using collective_detail::collective_local_validation;
using collective_detail::require_uniform_value;
using Sum = detail::CompensatedSum<double>;

EqmomSolverBinding binding(const Flow::Options& options, size_t a, std::shared_ptr<const MixtureThermodynamics> eos)
{
    return {options.eqmom_families[a], std::move(eos),
        options.eqmom_surface_tension_laws.empty() ? nullptr : options.eqmom_surface_tension_laws[a],
        options.eqmom_model.capillary_domain, options.eqmom_model.capillary_branch};
}

EqmomTransportFieldState transport_binding(EqmomSolverBinding gas)
{
    if (gas.surface_tension && gas.surface_tension->identically_zero)
        gas.surface_tension.reset();
    return {
        std::move(gas.schema), std::move(gas.gas), {}, std::move(gas.surface_tension), gas.domain, gas.branch, true};
}

EqmomFamilyCellState stock(const Flow::Options& options, const Flow::CellState& cell, size_t a, double volume)
{
    const auto& phase = cell.phases[a];
    return {phase.moles, cell.phase_numbers[a].value(), phase.internal_energy, cell.eqmom_shape[a].value(), volume,
        cell.velocity, options.eqmom_model.use_supplied_drift ? std::optional(cell.drift_velocity[a]) : std::nullopt,
        phase.temperature, phase.absolute_pressure};
}

const Flow::EqmomNativeSlipLaw* slip_law(const Flow::Options& options, size_t a)
{
    return options.eqmom_slip_laws.empty() ? nullptr : options.eqmom_slip_laws[a].get();
}

Vector sample_slip(
    const Flow::EqmomNativeSlipLaw& law, const EqmomTransportSample& sample, const EqmomFamilyCellState& cell)
{
    const EqmomSolverCell public_stock{cell.species_moles, cell.number, cell.internal_energy_J, cell.shape,
        cell.advected_material_volume_m3, cell.velocity, cell.drift_velocity, cell.temperature_seed_K,
        cell.carrier_pressure_pa};
    return law.evaluate({sample.point, sample.radius_m, sample.volume_m3, sample.internal_energy_J,
                            sample.absolute_pressure_pa, sample.temperature_K, sample.gas_volume_fraction},
        public_stock);
}

EqmomSolverPacket copy_packet(const EqmomDirectionalPacket& packet, const EqmomExpandedLayout& layout)
{
    const auto data = std::span(packet.channels);
    const auto species = data.first(layout.species_count);
    const auto moments = data.subspan(layout.species_count, layout.total_moment_width);
    return {{species.begin(), species.end()}, {{moments.begin(), moments.end()}}, data[layout.internal_energy],
        packet.material_volume_m3, packet.mass_kg, packet.momentum, packet.drift_momentum};
}

bool orthogonal_full_ring(const Mesh& mesh)
{
    const auto execution = acquire_mesh_execution(mesh);
    // Cartesian components of cylindrical centroids and normals carry trigonometric roundoff.
    constexpr double tolerance = 64. * std::numeric_limits<double>::epsilon();
    for (std::size_t c = 0; c < mesh.num_owned_cells(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        for (const auto face : mesh.faces(cell))
        {
            const auto direction = mesh.is_geometry_exterior_face(face) ? mesh.face_center_vector(face, cell)
                                                                        : mesh.cell_center_vector(face, cell);
            const auto normal = mesh.face_normal(face);
            const double length = direction.norm();
            const double area = mesh.face_area(face);
            if (!(std::isfinite(length) && length > 0. && std::isfinite(area) && area > 0. &&
                    (direction / length).cross(normal).norm() <= tolerance))
                return false;
        }
    }
    return true;
}
} // namespace

void validate_geometry(const Mesh& mesh, bool moving)
{
    collective_local_validation(mesh, "Native sectional EQMOM geometry",
        [&]
        {
            if (const auto* composite = std::get_if<Mesh::MultiRegionPtr>(&mesh.variant()))
            {
                require(moving && low_mach_detail::closed_affine_composite(**composite),
                    "Sectional composite ALE requires a closed affine Z map with complete planar joins.");
                (*composite)->validate_static();
                return;
            }
            const bool cartesian = std::holds_alternative<Mesh::CartesianPtr>(mesh.variant());
            const auto* cylinder = std::get_if<Mesh::CylindricalPtr>(&mesh.variant());
            const bool supported =
                cartesian || (moving && (cylinder || std::holds_alternative<Mesh::SemiStructuredPtr>(mesh.variant())));
            const bool full_ring = cylinder && (*cylinder)->is_theta_periodic();
            require(supported && (full_ring ? orthogonal_full_ring(mesh)
                                            : !FVM::detail::stored_transport_has_non_orthogonal_faces(mesh)),
                "Native sectional EQMOM requires certified orthogonal fixed or prescribed planar geometry.");
        });
}

void validate_configuration(
    const Mesh& mesh, const Flow::Options& options, std::span<const std::shared_ptr<const MixtureThermodynamics>> eos)
{
    require_uniform_value(mesh, options.eqmom_families.size(), "Native sectional EQMOM phase layout");
    const auto& model = options.eqmom_model;
    collective_local_validation(mesh, "Native sectional EQMOM options",
        [&]
        {
            if (options.eqmom_families.empty())
            {
                require(options.eqmom_slip_laws.empty() && options.eqmom_surface_tension_laws.empty(),
                    "Sectional EQMOM laws require a bound family.");
                return;
            }
            require(options.eqmom_families.size() == eos.size() &&
                        std::ranges::any_of(options.eqmom_families, [](const auto& value) { return bool(value); }) &&
                        !options.qbmm_bulk_gas_pool && options.thermal_mode == PhaseThermalMode::Equilibrium,
                "Sectional EQMOM needs an EOS-indexed family, equilibrium temperature and no BulkGas pool.");
            require((options.eqmom_slip_laws.empty() || options.eqmom_slip_laws.size() == eos.size()) &&
                        (options.eqmom_surface_tension_laws.empty() ||
                            options.eqmom_surface_tension_laws.size() == eos.size()),
                "Sectional EQMOM laws must be in EOS phase order.");
            require(model.scheme >= EqmomTransportScheme::NativeImplicit &&
                        model.scheme <= EqmomTransportScheme::TvdMc && model.kinetic_cfl > 0. &&
                        model.kinetic_cfl <= 1. && model.linear_cfl > 0. && model.linear_cfl <= .5 &&
                        model.maximum_substeps > 0,
                "Invalid native sectional EQMOM transport policy.");
            if (model.beta_reduction)
            {
                const auto& policy = *model.beta_reduction;
                require(std::isfinite(policy.maximum_between_primary_fraction) &&
                            policy.maximum_between_primary_fraction >= 0. && std::isfinite(policy.maximum_raw_defect) &&
                            policy.maximum_raw_defect >= 0. && std::isfinite(policy.maximum_central_defect) &&
                            policy.maximum_central_defect >= 0.,
                    "Native sectional EQMOM Beta recovery requires finite nonnegative defect bounds.");
            }
            for (size_t a = 0; a < eos.size(); ++a)
            {
                const auto* law = slip_law(options, a);
                if (!bound(options, a))
                {
                    require(
                        !law && (options.eqmom_surface_tension_laws.empty() || !options.eqmom_surface_tension_laws[a]),
                        "Unbound phase has a sectional EQMOM law.");
                    continue;
                }
                const auto& schema = *options.eqmom_families[a];
                require((options.qbmm_families.empty() || !options.qbmm_families[a]) &&
                            options.phase_roles[a].role == Flow::PhaseRole::DispersedGas &&
                            options.phase_roles[a].identity == schema.population() && eos[a]->kind() == EOSKind::Gas &&
                            schema.catalog_fingerprint() == eos[a]->catalog().fingerprint(),
                    "Sectional EQMOM requires an exclusive matching dispersed gas phase and EOS.");
                require(!law || (model.scheme == EqmomTransportScheme::KineticEuler && !model.use_supplied_drift &&
                                    law->evaluate && !law->identity.empty() && law->revision > 0 &&
                                    law->catalog_fingerprint == schema.catalog_fingerprint()),
                    "A sectional sample law requires kinetic transport and an immutable matching identity.");
            }
        });
    if (options.eqmom_families.empty())
        return;
    require_uniform_value(mesh, static_cast<int>(model.scheme), "Native EQMOM transport scheme");
    require_uniform_value(mesh, int(model.use_supplied_drift), "Native EQMOM supplied drift");
    require_uniform_value(mesh, model.kinetic_cfl, "Native EQMOM kinetic CFL");
    require_uniform_value(mesh, model.linear_cfl, "Native EQMOM linear CFL");
    require_uniform_value(mesh, model.maximum_substeps, "Native EQMOM substep limit");
    require_uniform_value(mesh, int(model.beta_reduction.has_value()), "Native EQMOM Beta recovery policy");
    if (model.beta_reduction)
    {
        const auto& beta = *model.beta_reduction;
        require_uniform_value(mesh, beta.maximum_between_primary_fraction, "Native EQMOM Beta between-primary bound");
        require_uniform_value(mesh, beta.maximum_raw_defect, "Native EQMOM Beta raw defect bound");
        require_uniform_value(mesh, beta.maximum_central_defect, "Native EQMOM Beta central defect bound");
    }
    for (size_t a = 0; a < eos.size(); ++a)
    {
        require_uniform_value(mesh, int(bound(options, a)), "Native EQMOM bound phase");
        if (!bound(options, a))
            continue;
        eqmom_solver_detail::require_bindings(mesh, EqmomSolverState{binding(options, a, eos[a]), {}});
        const auto* law = slip_law(options, a);
        require_uniform_value(mesh, int(law != nullptr), "Native EQMOM sample law presence");
        if (!law)
            continue;
        require_uniform_value(mesh, law->revision, "Native EQMOM sample law revision");
        require_uniform_value(mesh, law->identity.size(), "Native EQMOM sample law identity size");
        for (const unsigned char byte : law->identity)
            require_uniform_value(mesh, int(byte), "Native EQMOM sample law identity");
        require_uniform_value(mesh, int(bool(law->continuous_normal_speed_bound)), "Native EQMOM support speed bound");
    }
}

void certify_initial(const Flow::Options& options, Flow::CellState& cell, std::vector<std::vector<Sum>>& projection)
{
    require(cell.eqmom_kinetic_drift_momentum.empty(), "Sectional EQMOM drift momentum is solver-owned.");
    if (options.eqmom_families.empty())
    {
        require(cell.eqmom_shape.empty(), "Sectional shape supplied without an EQMOM binding.");
        return;
    }
    require(cell.eqmom_shape.size() == cell.phases.size(), "Sectional shape must be in EOS phase order.");
    for (size_t a = 0; a < cell.phases.size(); ++a)
    {
        require(cell.eqmom_shape[a].has_value() == bound(options, a), "Sectional shape presence differs from binding.");
        if (!bound(options, a))
            continue;
        const auto& schema = *options.eqmom_families[a];
        const auto count = cell.phase_numbers[a].value();
        const auto& moles = cell.phases[a].moles;
        auto& compact = *cell.eqmom_shape[a];
        auto raw = eqmom_unpack_moments(schema, count, moles, compact);
        (void) certify_eqmom_mass(schema, moles, raw.moments);
        auto inversion = invert_eqmom_moments(schema, raw);
        if (!inversion.valid() && options.eqmom_model.beta_reduction)
        {
            const auto supplied = raw;
            if (eqmom_reduction_detail::apply(
                    schema, count, moles, *options.eqmom_model.beta_reduction, raw, compact, &inversion))
            {
                inversion = invert_eqmom_moments(schema, raw);
                for (size_t k = 0; k < raw.moments.size(); ++k)
                {
                    projection[a][k] += raw.moments[k];
                    projection[a][k] += -supplied.moments[k];
                }
            }
        }
        require(inversion.valid(), "Initial sectional EQMOM moments are not realizable.");
        (void) build_eqmom_quadrature(schema, raw, inversion);
    }
}

bool recover_drift(const Flow::Options& options, Flow::CellState& cell, double bulk_volume)
{
    if (options.eqmom_families.empty())
        return false;
    bool moving_sample = false;
    cell.eqmom_kinetic_drift_momentum.resize(cell.phases.size());
    for (size_t a = 0; a < cell.phases.size(); ++a)
    {
        if (!bound(options, a))
            continue;
        auto& result = cell.eqmom_kinetic_drift_momentum[a];
        result = Vector{};
        const auto* law = slip_law(options, a);
        if (!law && !options.eqmom_model.use_supplied_drift)
            continue;
        auto state = stock(options, cell, a, 0.);
        const auto fields = transport_binding(binding(options, a, cell.phases[a].thermodynamics));
        const auto recovered = recover_eqmom_cell(fields, state);
        if (!law)
        {
            moving_sample |= *state.drift_velocity != Vector{};
            *result = *state.drift_velocity * recovered.mass_kg;
            continue;
        }
        state.advected_material_volume_m3 = recovered.volume_m3;
        const double gas_fraction = eqmom_gas_volume_fraction(recovered.volume_m3, bulk_volume);
        std::array<Sum, 3> components;
        for (auto sample : recovered.samples)
        {
            sample.gas_volume_fraction = gas_fraction;
            const auto drift = sample_slip(*law, sample, state);
            moving_sample |= drift != Vector{};
            for (size_t axis = 0; axis < components.size(); ++axis)
                detail::binary64::append_product(
                    components[axis], sample.point.weight * sample.point.physical_mass_kg, drift.component(axis));
        }
        for (size_t axis = 0; axis < components.size(); ++axis)
        {
            result->component(axis) = components[axis].value();
            require(std::isfinite(result->component(axis)), "Sectional EQMOM endpoint drift momentum is nonfinite.");
        }
    }
    return moving_sample;
}

void validate_accepted_stock(const Flow::Options& options, const Flow::CellState& cell)
{
    require(cell.drift_velocity.size() == cell.phases.size(), "Coupled v14 phase drift width differs from EOS.");
    if (options.turbulence.model != TurbulenceModelType::Laminar)
        require(std::ranges::all_of(cell.drift_velocity, [](const Vector& value) { return value == Vector{}; }),
            "Coupled v14 turbulence requires zero phase drift velocity.");
    if (options.eqmom_families.empty())
    {
        require(cell.eqmom_shape.empty() && cell.eqmom_kinetic_drift_momentum.empty(),
            "Coupled v14 sectional shape or drift momentum supplied without an EQMOM binding.");
        return;
    }
    require(cell.eqmom_shape.size() == cell.phases.size(), "Coupled v14 sectional shape width differs from EOS.");
    require(cell.eqmom_kinetic_drift_momentum.size() == cell.phases.size(),
        "Coupled v14 sectional drift momentum width differs from EOS.");
    for (size_t a = 0; a < cell.phases.size(); ++a)
    {
        const bool has_family = bound(options, a);
        const auto& momentum = cell.eqmom_kinetic_drift_momentum[a];
        require(cell.eqmom_shape[a].has_value() == has_family,
            "Coupled v14 sectional shape presence differs from its binding.");
        require(momentum.has_value() == has_family,
            "Coupled v14 sectional drift momentum presence differs from its binding.");
        if (!has_family)
            continue;
        const auto& supplied = cell.drift_velocity[a];
        require(options.eqmom_model.use_supplied_drift || supplied == Vector{},
            "Coupled v14 sectional phase has a drift velocity in an inactive supplied-slip slot.");
        const auto& schema = *options.eqmom_families[a];
        const auto& moles = cell.phases[a].moles;
        require(cell.phase_numbers[a].has_value(), "Coupled v14 sectional phase lacks its accepted count.");
        const auto raw = eqmom_unpack_moments(schema, *cell.phase_numbers[a], moles, *cell.eqmom_shape[a]);
        const double mass = certify_eqmom_mass(schema, moles, raw.moments).native_kg;
        const auto inversion = invert_eqmom_moments(schema, raw);
        require(inversion.valid(), "Coupled v14 accepted sectional EQMOM moments are not realizable as stored.");
        (void) build_eqmom_quadrature(schema, raw, inversion);

        for (size_t axis = 0; axis < 3; ++axis)
            require(std::isfinite(momentum->component(axis)), "Nonfinite coupled v14 sectional drift momentum.");
        if (options.eqmom_model.use_supplied_drift)
            require(*momentum == supplied * mass,
                "Coupled v14 sectional drift momentum differs from the archived stock and supplied slip.");
        else if (mass == 0. || !slip_law(options, a))
            require(*momentum == Vector{}, "Coupled v14 inactive or empty sectional phase has drift momentum.");
        // A sampled, occupied endpoint retains the momentum evaluated for the
        // step's carrier predictor. The archived carrier is the projected velocity.
    }
}

void reduce_projections(
    const Mesh& mesh, const std::vector<std::vector<Sum>>& local, std::vector<EqmomExpandedMoments>& global)
{
    collective_local_validation(mesh, "Sectional EQMOM projection ledger storage",
        [&]
        {
            global.resize(local.size());
            for (size_t a = 0; a < local.size(); ++a)
                global[a].moments.resize(local[a].size());
        });
    for (size_t a = 0; a < local.size(); ++a)
    {
        if (local[a].empty())
            continue;
        std::vector<double> values;
        collective_local_validation(mesh, "Sectional EQMOM local projection ledger",
            [&]
            {
                values.reserve(local[a].size());
                for (const auto& value : local[a])
                    values.push_back(value.value());
            });
        sum_eqmom_budget(*mesh.owned_cell_map()->getComm(), values, global[a].moments);
    }
}

void validate_sources(const Flow::Options& options, const Flow::TransportSnapshot& transport,
    std::span<const Flow::CellSources> sources, const SourceBatch& batch)
{
    const auto& stage = transport.stage;
    require(batch.source == ThermalBatchIdentity{stage.provider_identity, stage.provider_revision, stage.invocation,
                                stage.corrector, transport.schema_fingerprint, transport.accepted_generation,
                                transport.old_geometry_epoch, transport.new_geometry_epoch} &&
                batch.cells.size() == transport.cells.size() && batch.final_moles.size() == batch.cells.size() &&
                batch.pre_eqmom_moles.size() == batch.cells.size() && sources.size() == batch.cells.size(),
        "Sectional EQMOM source batch has foreign provenance or storage.");
    const size_t phases = options.eqmom_families.size();
    for (size_t c = 0; c < batch.cells.size(); ++c)
    {
        require(batch.cells[c].size() == phases && batch.final_moles[c].size() == phases &&
                    batch.pre_eqmom_moles[c].size() == phases,
            "Sectional EQMOM source batch phase layout differs.");
        for (size_t a = 0; a < phases; ++a)
        {
            const auto& before = transport.cells[c].phases[a];
            const auto& after = batch.final_moles[c][a];
            const auto& packet = sources[c];
            require(after.size() == before.moles.size(), "Sectional source species layout differs.");
            for (size_t s = 0; s < after.size(); ++s)
                source_stage_detail::validate_source_projection(
                    before.moles[s], packet.species_moles.empty() ? 0. : packet.species_moles[a][s], after[s]);
            const auto& receipt = batch.cells[c][a];
            if (receipt)
            {
                require(bound(options, a) && before.population_number && before.eqmom_shape &&
                            receipt->predecessor.population.number == *before.population_number &&
                            receipt->predecessor.population.shape == *before.eqmom_shape &&
                            receipt->predecessor.moles == before.moles && receipt->successor.moles == after,
                    "Sectional constructive receipt differs from its actual transported predecessor or successor.");
                source_stage_detail::validate_source_projection(*before.population_number,
                    packet.population_number_changes.empty() ? 0. : packet.population_number_changes[a],
                    receipt->successor.population.number);
            }
            else if (bound(options, a))
                require(before.moles == after &&
                            (packet.population_number_changes.empty() || packet.population_number_changes[a] == 0.),
                    "Sectional family changes need an immutable constructive receipt.");
        }
    }
}

void validate_moment_budget(const Mesh& mesh, const Flow::Options& options, const Flow::State& before,
    const Flow::State& after, const SourceBatch* sources, std::vector<EqmomExpandedMoments>& projection,
    std::span<const std::optional<Flow::EqmomEscapeReceipt>> escape)
{
    if (options.eqmom_families.empty())
        return;
    const auto& comm = *mesh.owned_cell_map()->getComm();
    for (size_t a = 0; a < options.eqmom_families.size(); ++a)
    {
        if (!bound(options, a))
            continue;
        const auto& schema = *options.eqmom_families[a];
        const size_t width = EqmomExpandedLayout(schema).total_moment_width;
        std::vector<double> local, global;
        collective_local_validation(mesh, "Sectional EQMOM accepted raw moment budget",
            [&]
            {
                local.resize(3 * width);
                global.resize(local.size());
                std::vector<Sum> residual(width), scale(width), source_projection(width);
                for (size_t c = 0; c < before.cells.size(); ++c)
                {
                    const auto raw = [&](const auto& cell)
                    {
                        return eqmom_unpack_moments(
                            schema, cell.phase_numbers[a].value(), cell.phases[a].moles, cell.eqmom_shape[a].value());
                    };
                    const auto old = raw(before.cells[c]), next = raw(after.cells[c]);
                    const auto* source = sources && sources->cells[c][a] ? &*sources->cells[c][a] : nullptr;
                    for (size_t k = 0; k < width; ++k)
                    {
                        residual[k] += next.moments[k];
                        residual[k] += -old.moments[k];
                        scale[k] += std::abs(next.moments[k]);
                        scale[k] += std::abs(old.moments[k]);
                        if (source)
                        {
                            const auto& beta = source->beta_reduction_moment_change.moments;
                            const double change = beta.empty() ? 0. : beta.at(k);
                            Sum constructive;
                            constructive += source->successor.moments.moments.at(k);
                            constructive += -source->predecessor.moments.moments.at(k);
                            constructive += -change;
                            for (const double part : constructive.components())
                                residual[k] += -part;
                            residual[k] += -change;
                            scale[k] += std::abs(constructive.value());
                            scale[k] += std::abs(change);
                            source_projection[k] += change;
                        }
                    }
                }
                for (size_t k = 0; k < width; ++k)
                {
                    local[k] = residual[k].value();
                    local[width + k] = scale[k].value();
                    local[2 * width + k] = source_projection[k].value();
                }
            });
        sum_eqmom_budget(comm, local, global);
        auto& changes = projection[a].moments;
        for (size_t k = 0; k < width; ++k)
        {
            const double escaped = !escape.empty() && escape[a] ? escape[a]->moments.moments[k] : 0.;
            Sum residual;
            residual += global[k];
            residual += -changes[k];
            residual += escaped;
            const double difference = residual.value();
            const double magnitude = global[width + k] + std::abs(changes[k]) + std::abs(escaped);
            require(std::isfinite(difference) && std::isfinite(magnitude) &&
                        std::abs(difference) <= options.conservation_relative_tolerance * magnitude,
                "Native sectional EQMOM physical raw moment/source/projection budget failed.");
            changes[k] += global[2 * width + k];
        }
    }
}

PhaseFaces transport(const Flow::Options& options, std::span<const std::shared_ptr<const MixtureThermodynamics>> eos,
    const Flow::State& accepted, Flow::State& trial, const Face& absolute_carrier, double dt,
    const FVM::ALEControlVolumeState* ale, std::span<const EqmomPlanarFaceGeometry> old_faces,
    const std::vector<std::vector<double>>& old_volumes, std::vector<std::vector<double>>& advected_volumes,
    Flow::Diagnostics& diagnostics, double& local_energy_transport, bool& moving_sample,
    const vented_detail::Boundary* vented)
{
    if (options.eqmom_families.empty())
        return {};
    const auto& mesh = absolute_carrier.mesh();
    const auto escape_faces = vented && vented->escape_eqmom ? std::optional(vented->cap_faces) : std::nullopt;
    PhaseFaces faces;
    std::vector<std::vector<Sum>> projections;
    std::optional<Face> relative;
    collective_local_validation(mesh, "Native sectional EQMOM carrier and receipt layout",
        [&]
        {
            faces.resize(options.eqmom_families.size());
            projections.resize(faces.size());
            if (ale)
            {
                relative.emplace(absolute_carrier.mesh_ptr(), "native_eqmom_relative_carrier", false);
                for (const LO f : absolute_carrier.owned_face_ids())
                    relative->set_owned_value(f, absolute_carrier.owned_value(f) - ale->face_mesh_fluxes()[f]);
            }
        });
    if (relative)
        relative->sync_ghosts();
    const Face& carrier = relative ? *relative : absolute_carrier;
    const auto& model = options.eqmom_model;
    for (size_t a = 0; a < faces.size(); ++a)
    {
        if (!bound(options, a))
            continue;
        EqmomTransportFieldState fields;
        std::vector<double> origins;
        std::optional<EqmomKineticOptions> kinetic;
        collective_local_validation(mesh, "Native sectional EQMOM accepted stocks and stage inputs",
            [&]
            {
                fields = transport_binding(binding(options, a, eos[a]));
                fields.cells.reserve(accepted.cells.size());
                origins.reserve(accepted.cells.size());
                for (size_t c = 0; c < accepted.cells.size(); ++c)
                {
                    fields.cells.push_back(stock(options, accepted.cells[c], a, old_volumes[c][a]));
                    origins.push_back(old_volumes[c][a]);
                }
                if (model.scheme == EqmomTransportScheme::KineticEuler)
                {
                    kinetic.emplace();
                    kinetic->cfl = model.kinetic_cfl;
                    kinetic->max_substeps = model.maximum_substeps;
                    kinetic->beta_reduction = model.beta_reduction;
                    if (const auto* law = slip_law(options, a))
                    {
                        // Opposing samples can cancel in an integrated packet.
                        // Observe the synchronous donor calls without resampling.
                        kinetic->slip = [law, &moving_sample](const auto& point, const auto& cell)
                        {
                            const auto slip = sample_slip(*law, point, cell);
                            moving_sample |= slip != Vector{};
                            return slip;
                        };
                        kinetic->continuous_normal_speed_bound = law->continuous_normal_speed_bound;
                    }
                }
            });
        std::optional<EqmomPlanarContext> planar;
        if (ale)
        {
            // PlanarALEMeshMotion admits cylindrical motion only along the Z axis.
            planar.emplace(EqmomPlanarContext{.ale = *ale,
                .old_faces = old_faces,
                .accepted_material_volumes = origins,
                .escape_faces = escape_faces,
                .absolute_carrier = &absolute_carrier,
                .allow_cylindrical_azimuthal_periodicity =
                    kinetic.has_value() && std::holds_alternative<Mesh::CylindricalPtr>(mesh.variant()),
                .escape_policy = vented ? vented->escape_policy : EqmomEscapePolicy::CapillaryFree});
        }
        EqmomTransportResult transported;
        const auto* context = planar ? &*planar : nullptr;
        if (kinetic)
            transported = transport_eqmom_kinetic(mesh, carrier, fields, dt, *kinetic, context);
        else if (model.scheme == EqmomTransportScheme::NativeImplicit)
            transported = transport_eqmom_implicit(mesh, carrier, fields, dt,
                {.use_supplied_drift = model.use_supplied_drift,
                    .beta_reduction = model.beta_reduction ? &*model.beta_reduction : nullptr},
                nullptr, context);
        else
            transported = transport_eqmom_linear(mesh, carrier, fields, dt,
                {model.linear_cfl, model.maximum_substeps,
                    model.scheme == EqmomTransportScheme::TvdMc ? EqmomLinearLimiter::TvdMc
                                                                : EqmomLinearLimiter::RealizabilityOnly,
                    model.use_supplied_drift, model.beta_reduction ? &*model.beta_reduction : nullptr},
                context);

        collective_local_validation(mesh, "Native sectional EQMOM transport receipts",
            [&]
            {
                const EqmomExpandedLayout layout(*fields.schema);
                projections[a].resize(layout.total_moment_width);
                for (size_t k = 0; k < projections[a].size() && !transported.local_reduction_changes.empty(); ++k)
                    projections[a][k] = transported.local_reduction_changes[layout.species_count + k];
                faces[a].resize(transported.owned_faces.size());
                for (const LO f : carrier.owned_face_ids())
                {
                    const auto row = carrier.owned_row(f);
                    const auto& receipt = transported.owned_faces[row];
                    auto& face = faces[a][static_cast<size_t>(f)];
                    face.forward = copy_packet(receipt.forward, layout);
                    face.backward = copy_packet(receipt.backward, layout);
                    face.theta = receipt.integrated_theta / dt;
                    face.slip_volume_flux = receipt.integrated_slip_volume_m3 / dt;
                    face.material_volume_flux =
                        (face.forward.material_volume_m3 - face.backward.material_volume_m3) / dt;
                    face.pressure_rounding_flux =
                        std::fma(-face.theta, carrier.owned_value(f), face.material_volume_flux) -
                        face.slip_volume_flux;
                    if (escape_faces && (*escape_faces)[f])
                    {
                        face.theta = 0.;
                        face.slip_volume_flux = face.material_volume_flux;
                        face.pressure_rounding_flux = 0.;
                    }
                    local_energy_transport +=
                        std::abs(face.forward.internal_energy_J) + std::abs(face.backward.internal_energy_J);
                }
                for (size_t c = 0; c < transported.state.cells.size(); ++c)
                {
                    auto& endpoint = transported.state.cells[c];
                    auto& cell = trial.cells[c];
                    cell.phases[a].moles = std::move(endpoint.species_moles);
                    cell.phases[a].internal_energy = endpoint.internal_energy_J;
                    cell.phase_numbers[a] = endpoint.number;
                    cell.eqmom_shape[a] = std::move(endpoint.shape);
                    advected_volumes[c][a] = endpoint.advected_material_volume_m3;
                }
                if (kinetic)
                {
                    diagnostics.kinetic_substeps =
                        std::max(diagnostics.kinetic_substeps, static_cast<int>(transported.euler_stages));
                    diagnostics.maximum_kinetic_cfl =
                        std::max(diagnostics.maximum_kinetic_cfl, transported.maximum_cfl);
                }
                else if (model.scheme != EqmomTransportScheme::NativeImplicit)
                {
                    diagnostics.linear_substeps =
                        std::max(diagnostics.linear_substeps, static_cast<int>(transported.substep_durations_s.size()));
                    diagnostics.linear_stages =
                        std::max(diagnostics.linear_stages, static_cast<std::uint64_t>(transported.euler_stages));
                    diagnostics.maximum_linear_cfl = std::max(diagnostics.maximum_linear_cfl, transported.maximum_cfl);
                    diagnostics.linear_upstream_returned_packets += transported.returned_packets;
                }
            });
    }
    reduce_projections(mesh, projections, diagnostics.eqmom_beta_projection);
    return faces;
}
} // namespace SimpleFluid::Reacting::eqmom_native_detail
