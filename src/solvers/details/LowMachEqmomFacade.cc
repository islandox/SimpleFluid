#include "solvers/LowMachEqmom.hh"

#include "FVM/ALEControlVolumeState.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/details/LowMachEqmomFacade.hh"
#include "solvers/details/LowMachEqmomPlanarMotion.hh"
#include "utils/CompensatedSum.hh"
#include "utils/Require.hh"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace SimpleFluid::Reacting::eqmom_solver_detail
{
namespace
{
using namespace eqmom_transport_detail;
using Sum = SimpleFluid::detail::CompensatedSum<double>;
constexpr double epsilon = std::numeric_limits<double>::epsilon();


SIMPLEFLUID_SOLVERS_LOCAL void word(std::vector<int>& bytes, std::uint64_t value)
{
    for (unsigned i = 0; i < 8; ++i)
        bytes.push_back(static_cast<int>((value >> (8 * i)) & 255));
}

SIMPLEFLUID_SOLVERS_LOCAL void scalar(std::vector<int>& bytes, double value)
{
    word(bytes, std::bit_cast<std::uint64_t>(value));
}

SIMPLEFLUID_SOLVERS_LOCAL std::vector<int> binding_bytes(const EqmomSolverBinding& binding)
{
    require(binding.schema && binding.gas && binding.gas->kind() == EOSKind::Gas &&
                binding.gas->catalog().fingerprint() == binding.schema->catalog_fingerprint(),
        "The EQMOM solver requires a family schema and matching gas EOS.");
    std::vector<int> bytes;
    const auto schema = binding.schema->canonical_bytes();
    word(bytes, schema.size());
    for (const auto byte : schema)
        bytes.push_back(std::to_integer<int>(byte));
    const auto& b = binding.gas->bounds();
    for (double bound : {b.minimum_temperature, b.maximum_temperature, b.minimum_pressure, b.maximum_pressure})
        scalar(bytes, bound);
    word(bytes, static_cast<std::uint64_t>(binding.gas->energy_convention()));
    word(bytes, static_cast<std::uint64_t>(binding.gas->enthalpy_pressure_dependence()));
    const auto ideal = binding.gas->builtin_ideal_gas_identity();
    word(bytes, ideal.has_value());
    if (ideal)
    {
        scalar(bytes, ideal->gas_constant);
        word(bytes, ideal->has_supplied_transport);
        for (const auto& c : ideal->caloric)
        {
            scalar(bytes, c.molar_heat_capacity_v);
            scalar(bytes, c.reference_temperature);
            scalar(bytes, c.reference_internal_energy);
        }
    }
    word(bytes, static_cast<bool>(binding.surface_tension));
    if (binding.surface_tension)
    {
        const auto signature = surface_tension_law_signature(*binding.surface_tension);
        word(bytes, signature.size());
        for (unsigned char byte : signature)
            bytes.push_back(byte);
    }
    word(bytes, binding.domain.small_size_continuation_certified);
    word(bytes, binding.domain.unbounded_tail_certified);
    const auto& branch = binding.branch;
    word(bytes, branch.internal_pressure_interval.has_value());
    if (branch.internal_pressure_interval)
    {
        const auto interval = *branch.internal_pressure_interval;
        require(std::isfinite(interval.lower) && std::isfinite(interval.upper) && interval.lower > 0 &&
                    interval.upper >= interval.lower,
            "Invalid EQMOM capillary branch pressure interval.");
        scalar(bytes, interval.lower);
        scalar(bytes, interval.upper);
    }
    word(bytes, branch.pressure_seed_pa.has_value());
    if (branch.pressure_seed_pa)
    {
        require(std::isfinite(*branch.pressure_seed_pa), "Invalid EQMOM capillary pressure seed.");
        scalar(bytes, *branch.pressure_seed_pa);
    }
    return bytes;
}

SIMPLEFLUID_SOLVERS_LOCAL EqmomSolverCell public_cell(EqmomFamilyCellState&& cell)
{
    return {std::move(cell.species_moles), cell.number, cell.internal_energy_J, std::move(cell.shape),
        cell.advected_material_volume_m3, cell.velocity, cell.drift_velocity, cell.temperature_seed_K,
        cell.carrier_pressure_pa};
}

SIMPLEFLUID_SOLVERS_LOCAL EqmomSolverPacket public_packet(
    const EqmomExpandedLayout& layout, const EqmomDirectionalPacket& packet)
{
    require(packet.channels.size() == layout.total_channels, "EQMOM transport returned an invalid channel layout.");
    const auto split = packet.channels.begin() + layout.species_count;
    const auto energy = packet.channels.begin() + layout.internal_energy;
    return {{packet.channels.begin(), split}, {{split, energy}}, *energy, packet.material_volume_m3, packet.mass_kg,
        packet.momentum, packet.drift_momentum};
}

SIMPLEFLUID_SOLVERS_LOCAL EqmomAdvancementResult public_result(
    const EqmomSolverState& accepted, double duration, EqmomTransportResult&& transported)
{
    EqmomAdvancementResult result;
    result.state.binding = accepted.binding;
    result.state.time_s = accepted.time_s + duration;
    result.state.step = accepted.step + 1;
    for (auto& cell : transported.state.cells)
        result.state.cells.push_back(public_cell(std::move(cell)));
    const EqmomExpandedLayout layout(*accepted.binding.schema);
    for (const auto& face : transported.owned_faces)
        result.owned_faces.push_back({public_packet(layout, face.forward), public_packet(layout, face.backward)});
    result.substep_durations_s = std::move(transported.substep_durations_s);
    result.maximum_cfl = transported.maximum_cfl;
    result.maximum_balance_residual = transported.maximum_balance_residual;
    result.maximum_stored_matrix_residual = transported.maximum_stored_matrix_residual;
    result.euler_stages = transported.euler_stages;
    result.sweeps = transported.sweeps;
    result.limited_donors = transported.limited_donors;
    result.retained_limited_donors = transported.retained_limited_donors;
    result.returned_packets = transported.returned_packets;
    return result;
}

SIMPLEFLUID_SOLVERS_LOCAL void require_advance(const EqmomMesh& mesh, const EqmomSolverState& state, double duration,
    const EqmomSolverOptions& options, bool planar)
{
    require_bindings(mesh, state);
    collective_detail::collective_local_validation(mesh, "EQMOM public advancement input",
        [&]
        {
            const double next_time = state.time_s + duration;
            using enum EqmomTransportScheme;
            require(state.cells.size() == mesh.num_owned_cells(), "EQMOM public cells must be in native owned order.");
            require(std::isfinite(state.time_s) && std::isfinite(duration) && duration > 0 &&
                        std::isfinite(next_time) && next_time > state.time_s &&
                        state.step < std::numeric_limits<std::uint64_t>::max(),
                "EQMOM advancement cannot represent its next clock.");
            require(options.scheme == NativeImplicit || options.scheme == KineticEuler ||
                        options.scheme == RealizableLinearSSPRK2 || options.scheme == TvdMc,
                "Unknown EQMOM transport scheme.");
            require(options.scheme == KineticEuler || (!options.slip && !options.continuous_normal_speed_bound),
                "Sample slip and its support bound require KineticEuler.");
            require(options.escape_policy == EqmomEscapePolicy::CapillaryFree ||
                        (planar && options.escape_policy == EqmomEscapePolicy::IntactBubbles),
                "Invalid EQMOM outlet policy for this transport geometry.");
            require(options.planar_carrier_pressures_pa.empty() ||
                        (planar && options.planar_carrier_pressures_pa.size() == state.cells.size() &&
                            std::ranges::all_of(options.planar_carrier_pressures_pa,
                                [](double p) { return std::isfinite(p) && p > 0; })),
                "EQMOM prescribed endpoint pressures require positive owned-cell planar pressures.");
            if (options.use_supplied_drift && !options.slip)
                for (const auto& cell : state.cells)
                    require(
                        cell.drift_velocity.has_value(), "EQMOM supplied family drift is missing on an owned cell.");
        });
    collective_detail::require_uniform_value(mesh, static_cast<int>(planar), "EQMOM advancement geometry mode");
    collective_detail::require_uniform_value(mesh, static_cast<int>(options.scheme), "EQMOM advancement scheme");
    collective_detail::require_uniform_value(
        mesh, static_cast<unsigned>(options.escape_policy), "EQMOM advancement outlet policy");
    collective_detail::require_uniform_value(mesh, duration, "EQMOM advancement duration");
    collective_detail::require_uniform_value(mesh, state.time_s, "EQMOM advancement time");
    collective_detail::require_uniform_value(
        mesh, static_cast<unsigned long long>(state.step), "EQMOM advancement step");
    collective_detail::require_uniform_value(
        mesh, static_cast<int>(options.use_supplied_drift), "EQMOM advancement drift mode");
    collective_detail::require_uniform_value(
        mesh, static_cast<int>(static_cast<bool>(options.slip)), "EQMOM advancement slip callback");
}

SIMPLEFLUID_SOLVERS_LOCAL EqmomTransportResult transport(const EqmomFaceField& carrier,
    const EqmomTransportFieldState& state, double duration, const EqmomSolverOptions& options,
    const EqmomPlanarContext* planar, const EqmomBetaReductionPolicy* beta_reduction = nullptr)
{
    const auto& mesh = carrier.mesh();
    EqmomKineticOptions kinetic;
    collective_detail::collective_local_validation(mesh, "EQMOM public transport adapters",
        [&]
        {
            if (options.scheme != EqmomTransportScheme::KineticEuler)
                return;
            kinetic.cfl = options.kinetic_cfl;
            kinetic.max_substeps = options.max_substeps;
            kinetic.continuous_normal_speed_bound = options.continuous_normal_speed_bound;
            if (beta_reduction)
                kinetic.beta_reduction = *beta_reduction;
            if (options.slip)
                kinetic.slip = [&](const EqmomTransportSample& sample, const EqmomFamilyCellState& cell)
                {
                    auto native = cell;
                    const auto public_state = public_cell(std::move(native));
                    return options.slip(
                        {sample.point, sample.radius_m, sample.volume_m3, sample.internal_energy_J,
                            sample.absolute_pressure_pa, sample.temperature_K, sample.gas_volume_fraction},
                        public_state);
                };
            else if (!options.use_supplied_drift)
                kinetic.slip = [](const EqmomTransportSample&, const EqmomFamilyCellState&) { return EqmomVector{}; };
        });
    switch (options.scheme)
    {
        case EqmomTransportScheme::NativeImplicit:
            return transport_eqmom_implicit(
                mesh, carrier, state, duration, {.use_supplied_drift = options.use_supplied_drift}, nullptr, planar);
        case EqmomTransportScheme::KineticEuler:
            return transport_eqmom_kinetic(mesh, carrier, state, duration, kinetic, planar);
        case EqmomTransportScheme::RealizableLinearSSPRK2:
        case EqmomTransportScheme::TvdMc:
            return transport_eqmom_linear(mesh, carrier, state, duration,
                {.cfl = options.linear_cfl,
                    .max_substeps = options.max_substeps,
                    .limiter = options.scheme == EqmomTransportScheme::TvdMc ? EqmomLinearLimiter::TvdMc
                                                                             : EqmomLinearLimiter::RealizabilityOnly,
                    .use_supplied_drift = options.use_supplied_drift},
                planar);
    }
    throw std::invalid_argument("Unknown EQMOM transport scheme.");
}

SIMPLEFLUID_SOLVERS_LOCAL std::vector<double> pressure_work(
    EqmomTransportFieldState& transported, std::span<const double> endpoint_pressure)
{
    std::vector<double> work;
    work.reserve(transported.cells.size());
    const auto& schema = *transported.schema;
    const auto& gas = *transported.gas;
    const auto& bounds = gas.bounds();
    const auto zero = make_constant_surface_tension_law(
        0., "EQMOM common carrier pressure", 1, bounds.minimum_temperature, bounds.maximum_temperature);
    const auto& surface = transported.surface_tension ? *transported.surface_tension : zero;
    // With a mass-independent common-pressure EOS every positive mass uses
    // the same admissible state. The entire Gamma tail is covered.
    const auto domain = transported.surface_tension ? transported.domain : EqmomCapillaryDomainPolicy{false, true};
    const auto branch = transported.surface_tension ? transported.branch : QbmmCapillaryBranchOptions{};
    for (std::size_t c = 0; c < transported.cells.size(); ++c)
    {
        auto& cell = transported.cells[c];
        if (!endpoint_pressure.empty())
            cell.carrier_pressure_pa = endpoint_pressure[c];
        if (!(cell.number > 0))
        {
            require(!(cell.advected_material_volume_m3 > 0),
                "A vacant planar EQMOM family has work volume with no caloric owner.");
            work.push_back(0.);
            continue;
        }
        const auto moments = eqmom_unpack_moments(schema, cell.number, cell.species_moles, cell.shape);
        const auto quadrature = build_eqmom_quadrature(schema, moments, invert_eqmom_moments(schema, moments));
        const EqmomCapillaryEquilibriumInput input{schema, cell.number, cell.species_moles, moments, quadrature, gas,
            surface, {}, cell.internal_energy_J, cell.advected_material_volume_m3, {}, branch, domain,
            QbmmCapillaryEnergyBasis::MechanicalGasInternalEnergy, {}, cell.temperature_seed_K};
        const auto equilibrium = solve_eqmom_capillary_equilibrium(input, cell.carrier_pressure_pa);
        const double w = -cell.carrier_pressure_pa * (equilibrium.total_volume_m3 - cell.advected_material_volume_m3);
        const double scale =
            std::max({std::abs(w), std::abs(cell.internal_energy_J), std::abs(equilibrium.total_internal_energy_J)});
        require(std::isfinite(w) && std::abs((equilibrium.total_internal_energy_J - cell.internal_energy_J) - w) <=
                                        256 * epsilon * scale,
            "EQMOM planar pressure work failed the extensive energy balance.");
        cell.temperature_seed_K = equilibrium.temperature_K;
        cell.internal_energy_J = equilibrium.total_internal_energy_J;
        work.push_back(w);
    }
    return work;
}

SIMPLEFLUID_SOLVERS_LOCAL std::vector<unsigned char> select_escape_cap(const EqmomFaceField& carrier,
    std::string_view boundary, std::size_t axis, double surface, std::vector<std::size_t>& owned_rows)
{
    const auto& mesh = carrier.mesh();
    std::vector<int> name;
    int name_size = 0;
    collective_detail::collective_local_validation(mesh, "EQMOM planar escape name preparation",
        [&]
        {
            require(!boundary.empty() && axis < 3 && std::isfinite(surface),
                "EQMOM planar escape needs a named cap and a finite motion surface.");
            name_size = checked_eqmom_count(boundary.size());
            name.assign(boundary.begin(), boundary.end());
        });
    collective_detail::require_uniform_value(mesh, static_cast<int>(axis), "EQMOM planar escape axis");
    collective_detail::require_uniform_value(mesh, surface, "EQMOM planar escape surface");
    collective_detail::require_uniform_value(mesh, name_size, "EQMOM planar escape boundary name size");
    const auto& comm = *mesh.owned_cell_map()->getComm();
    Teuchos::broadcast(comm, 0, name_size, name.data());

    std::vector<unsigned char> selected;
    collective_detail::collective_local_validation(mesh, "EQMOM planar escape cap",
        [&]
        {
            require(std::ranges::equal(name, boundary), "EQMOM planar escape name differs across ranks.");
            const auto execution = acquire_mesh_execution(mesh);
            selected.resize(mesh.num_faces());
            for (std::size_t f = 0; f < selected.size(); ++f)
            {
                const auto face = static_cast<LO>(f);
                const bool tagged = mesh.is_boundary_face(face);
                const bool exterior = mesh.is_geometry_exterior_face(face);
                if (!tagged && !exterior)
                    continue;
                const bool named = tagged && mesh.boundary_batch_name(mesh.boundary_id(face)) == boundary;
                const auto area = mesh.face_area_vector(face);
                const double axial = area.component(axis);
                const double tangential = std::hypot(area.component((axis + 1) % 3), area.component((axis + 2) % 3));
                const double elevation = mesh.face_centroid(face).component(axis);
                const double elevation_scale = std::max(std::abs(elevation), std::abs(surface));
                const bool upper = exterior && std::isfinite(axial) && axial > 0. &&
                                   tangential <= 64 * epsilon * axial && std::isfinite(elevation) &&
                                   std::abs(elevation - surface) <= 64 * epsilon * elevation_scale;
                require(named == upper, "EQMOM escape boundary must be the complete outward upper cap of the motion.");
                selected[f] = static_cast<unsigned char>(named);
            }
            for (const auto face : carrier.owned_face_ids())
                if (selected[face])
                    owned_rows.push_back(carrier.owned_row(face));
        });
    const auto local_count = static_cast<unsigned long long>(owned_rows.size());
    unsigned long long global_count = 0;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &local_count, &global_count);
    require(global_count > 0, "EQMOM planar escape requires at least one owned cap face globally.");
    return selected;
}

struct SIMPLEFLUID_SOLVERS_LOCAL PlanarTransportPredecessor
{
    EqmomTransportFieldState native;
    std::vector<double> material_volumes;
};

SIMPLEFLUID_SOLVERS_LOCAL PlanarTransportPredecessor prepare_planar_transport(const EqmomMesh& mesh,
    const EqmomSolverState& state, const EqmomSolverOptions& options, bool escape,
    std::span<const double> prescribed_surface_tension = {})
{
    PlanarTransportPredecessor predecessor;
    collective_detail::collective_local_validation(mesh, "EQMOM planar accepted material volume",
        [&]
        {
            const bool intact = options.escape_policy == EqmomEscapePolicy::IntactBubbles;
            require(!intact || escape, "Intact EQMOM escape requires a named planar cap.");
            if (escape)
            {
                const bool kinetic_drift = options.scheme == EqmomTransportScheme::KineticEuler &&
                                           (options.slip || options.use_supplied_drift);
                const bool linear_drift = (options.scheme == EqmomTransportScheme::RealizableLinearSSPRK2 ||
                                              options.scheme == EqmomTransportScheme::TvdMc) &&
                                          options.use_supplied_drift;
                require((kinetic_drift || linear_drift) && (!state.binding.surface_tension || intact),
                    "EQMOM escape requires kinetic slip or SSPRK2 supplied drift and a matching outlet policy.");
            }
            require(prescribed_surface_tension.empty() ||
                        (options.scheme == EqmomTransportScheme::KineticEuler && !state.binding.surface_tension &&
                            prescribed_surface_tension.size() == state.cells.size()),
                "Prescribed-carrier capillarity requires the owned kinetic transport layout.");
            predecessor.native = private_state(state);
            auto& cells = predecessor.native.cells;
            predecessor.material_volumes.reserve(cells.size());
            for (std::size_t c = 0; c < cells.size(); ++c)
            {
                auto& cell = cells[c];
                if (!prescribed_surface_tension.empty())
                    cell.prescribed_surface_tension_N_per_m = prescribed_surface_tension[c];
                const auto recovered = recover_eqmom_cell(predecessor.native, cell);
                if (cell.prescribed_surface_tension_N_per_m > 0)
                {
                    cell.internal_energy_J = recovered.prescribed_eos_internal_energy_J;
                    cell.advected_material_volume_m3 = recovered.volume_m3;
                }
                predecessor.material_volumes.push_back(recovered.volume_m3);
            }
        });
    return predecessor;
}

SIMPLEFLUID_SOLVERS_LOCAL EqmomTransportResult transport_planar(const EqmomFaceField& absolute_carrier,
    const PlanarTransportPredecessor& predecessor, const FVM::ALEControlVolumeState& ale,
    const EqmomPlanarTransportGeometry& old_geometry, double duration, const EqmomSolverOptions& options,
    bool split_carrier_material_volume = false, const EqmomBetaReductionPolicy* beta_reduction = nullptr)
{
    const auto& mesh = absolute_carrier.mesh();
    ale.validate(mesh, duration);
    std::optional<EqmomFaceField> relative;
    collective_detail::collective_local_validation(mesh, "EQMOM relative carrier field allocation",
        [&] { relative.emplace(absolute_carrier.mesh_ptr(), "eqmom_relative_carrier", false); });
    collective_detail::collective_local_validation(mesh, "EQMOM canonical mesh-relative carrier flux",
        [&]
        {
            require(old_geometry.mesh == &mesh && old_geometry.epoch == ale.old_geometry_epoch(),
                "EQMOM accepted face geometry must match the origin of the live motion trial.");
            const auto q = absolute_carrier.owned_read_view();
            const auto relative_flux = relative->owned_write_view();
            for (const auto f : absolute_carrier.owned_face_ids())
            {
                const double rate = std::fma(-1., ale.face_mesh_fluxes()[f], q(absolute_carrier.owned_row(f), 0));
                require(std::isfinite(rate), "EQMOM planar relative flux is unrepresentable.");
                relative_flux(relative->owned_row(f), 0) = rate;
            }
        });
    relative->sync_ghosts();
    std::optional<std::span<const unsigned char>> escape_faces;
    if (old_geometry.escape_faces)
        escape_faces.emplace(*old_geometry.escape_faces);
    const bool axial_kinetic = old_geometry.axis == 2 && options.scheme == EqmomTransportScheme::KineticEuler;
    const EqmomPlanarContext planar{ale, old_geometry.faces, predecessor.material_volumes, escape_faces,
        &absolute_carrier, split_carrier_material_volume, axial_kinetic, options.escape_policy};
    return transport(*relative, predecessor.native, duration, options, &planar, beta_reduction);
}
} // namespace

EqmomFamilyCellState private_cell(const EqmomSolverCell& cell)
{
    return {cell.species_moles, cell.number, cell.internal_energy_J, cell.shape, cell.advected_material_volume_m3,
        cell.velocity, cell.drift_velocity, cell.temperature_seed_K, cell.carrier_pressure_pa};
}

eqmom_transport_detail::EqmomTransportFieldState private_state(const EqmomSolverState& state)
{
    const auto& b = state.binding;
    EqmomTransportFieldState result{b.schema, b.gas, {}, b.surface_tension, b.domain, b.branch};
    result.cells.reserve(state.cells.size());
    for (const auto& cell : state.cells)
        result.cells.push_back(private_cell(cell));
    return result;
}

void require_bindings(const EqmomMesh& mesh, const EqmomSolverState& state)
{
    std::vector<int> bytes, root;
    collective_detail::collective_local_validation(mesh, "EQMOM public provider identity preparation",
        [&]
        {
            bytes = binding_bytes(state.binding);
            (void) checked_eqmom_count(bytes.size());
            root = bytes;
        });
    const auto count = checked_eqmom_count(bytes.size());
    collective_detail::require_uniform_value(mesh, count, "EQMOM public provider identity width");
    Teuchos::broadcast(*mesh.owned_cell_map()->getComm(), 0, count, root.data());
    collective_detail::collective_local_validation(mesh, "EQMOM public provider identity",
        [&] { require(root == bytes, "EQMOM provider identity differs across mesh ranks."); });
}
} // namespace SimpleFluid::Reacting::eqmom_solver_detail

namespace SimpleFluid::Reacting::eqmom_solver_detail
{
EqmomAdvancementResult advance_fixed(
    const EqmomFaceField& carrier, const EqmomSolverState& state, double duration_s, const EqmomSolverOptions& options)
{
    const auto& mesh = carrier.mesh();
    require_advance(mesh, state, duration_s, options, false);
    EqmomTransportFieldState native;
    collective_detail::collective_local_validation(
        mesh, "EQMOM public transport predecessor", [&] { native = private_state(state); });
    auto candidate = transport(carrier, native, duration_s, options, nullptr);
    EqmomAdvancementResult result;
    collective_detail::collective_local_validation(mesh, "EQMOM public fixed advancement publication",
        [&] { result = public_result(state, duration_s, std::move(candidate)); });
    return result;
}

EqmomPlanarTransportGeometry capture_planar_transport_geometry(const EqmomFaceField& face_layout, std::size_t axis,
    double accepted_surface, std::optional<std::string_view> top_boundary)
{
    const auto& mesh = face_layout.mesh();
    collective_detail::require_uniform_value(
        mesh, static_cast<int>(top_boundary.has_value()), "EQMOM planar escape mode");
    EqmomPlanarTransportGeometry old_geometry;
    collective_detail::collective_local_validation(mesh, "EQMOM accepted planar face geometry",
        [&]
        {
            old_geometry.mesh = &mesh;
            old_geometry.epoch = mesh.geometry_epoch();
            old_geometry.axis = axis;
            old_geometry.faces = capture_eqmom_planar_faces(mesh);
        });
    if (top_boundary)
    {
        old_geometry.escape_faces =
            select_escape_cap(face_layout, *top_boundary, axis, accepted_surface, old_geometry.top_face_rows);
    }
    return old_geometry;
}

EqmomPlanarTransportPreview preview_planar_transport(const EqmomFaceField& absolute_carrier,
    const EqmomSolverState& state, const FVM::ALEControlVolumeState& ale,
    const EqmomPlanarTransportGeometry& old_geometry, double duration_s, const EqmomSolverOptions& options,
    bool split_carrier_material_volume, std::span<const double> prescribed_surface_tension,
    const EqmomBetaReductionPolicy* beta_reduction)
{
    const auto& mesh = absolute_carrier.mesh();
    require_advance(mesh, state, duration_s, options, true);
    collective_detail::require_uniform_value(
        mesh, static_cast<int>(split_carrier_material_volume), "EQMOM planar carrier material-volume split");
    require(!split_carrier_material_volume || options.scheme == EqmomTransportScheme::KineticEuler,
        "The EQMOM planar carrier material-volume split requires KineticEuler.");
    const auto predecessor = prepare_planar_transport(
        mesh, state, options, old_geometry.escape_faces.has_value(), prescribed_surface_tension);
    auto candidate = transport_planar(
        absolute_carrier, predecessor, ale, old_geometry, duration_s, options, split_carrier_material_volume,
        beta_reduction);
    EqmomPlanarTransportPreview preview;
    collective_detail::collective_local_validation(mesh, "EQMOM planar transport preview publication",
        [&] { preview = {std::move(candidate), old_geometry.top_face_rows}; });
    return preview;
}

EqmomPlanarEscapeResult advance_planar(const EqmomFaceField& absolute_carrier, const EqmomSolverState& state,
    EqmomPlanarMotion& motion, double target_surface, double duration_s, const EqmomSolverOptions& options,
    std::optional<std::string_view> top_boundary)
{
    const auto& mesh = absolute_carrier.mesh();
    require_advance(mesh, state, duration_s, options, true);
    EqmomPlanarMotionAccess::Frame accepted;
    collective_detail::collective_local_validation(mesh, "EQMOM planar accepted motion",
        [&]
        {
            require(motion.mesh_ptr().get() == &mesh && !motion.has_active_trial() && std::isfinite(target_surface),
                "EQMOM planar advancement requires the carrier's idle motion authority and finite target.");
            accepted = EqmomPlanarMotionAccess::capture(motion);
        });
    const auto predecessor = prepare_planar_transport(mesh, state, options, top_boundary.has_value());
    collective_detail::require_uniform_value(mesh, target_surface, "EQMOM planar target");
    const auto axis = static_cast<std::size_t>(motion.options().axis);
    auto old_geometry = capture_planar_transport_geometry(
        absolute_carrier, axis, EqmomPlanarMotionAccess::accepted_surface(motion), top_boundary);
    EqmomPlanarEscapeResult result;
    result.top_face_rows = std::move(old_geometry.top_face_rows);
    try
    {
        EqmomPlanarMotionAccess::begin(motion, target_surface, duration_s);
        const auto ale = FVM::make_validated_planar_ale_control_volume_state(mesh, motion);
        auto candidate = transport_planar(absolute_carrier, predecessor, ale, old_geometry, duration_s, options);
        collective_detail::collective_local_validation(mesh, "EQMOM planar pressure work and publication",
            [&]
            {
                auto work = pressure_work(candidate.state, options.planar_carrier_pressures_pa);
                result.advance = public_result(state, duration_s, std::move(candidate));
                result.advance.mechanical_work_J = std::move(work);
            });
        motion.accept_trial();
        return result;
    }
    catch (...)
    {
        const auto failure = std::current_exception();
        EqmomPlanarMotionAccess::rollback(motion, accepted);
        std::rethrow_exception(failure);
    }
}

} // namespace SimpleFluid::Reacting::eqmom_solver_detail

namespace SimpleFluid::Reacting::eqmom_solver_detail
{
namespace
{
SIMPLEFLUID_SOLVERS_LOCAL bool match(double actual, double expected)
{
    return std::isfinite(actual) && std::isfinite(expected) &&
           std::abs(actual - expected) <= 512 * epsilon * std::max(std::abs(actual), std::abs(expected));
}

SIMPLEFLUID_SOLVERS_LOCAL double ratio(double value, double multiplier, double divisor)
{
    int value_exponent, mul_exponent, div_exponent;
    const double m = std::frexp(value, &value_exponent);
    const double a = std::frexp(multiplier, &mul_exponent);
    const double b = std::frexp(divisor, &div_exponent);
    return std::scalbn((m * a) / b, value_exponent + mul_exponent - div_exponent);
}

SIMPLEFLUID_SOLVERS_LOCAL std::vector<QbmmAtom> invert_legacy(const QbmmMomentBlock& h)
{
    if (!(h[0] > 0))
        return {};
    require(h[1] > 0 && h[2] > 0 && h[3] > 0, "Occupied discrete population has unresolved positive moments.");
    // Normalize by count and a common binary mass power before forming the
    // two-point Stieltjes Jacobi matrix. Certify all four original moments below.
    const int n_exp = std::ilogb(h[0]);
    const int e = std::max({std::ilogb(h[1]) - n_exp, (std::ilogb(h[2]) - n_exp) / 2, (std::ilogb(h[3]) - n_exp) / 3});
    std::array<double, 4> m{1., 0., 0., 0.};
    int ne;
    const double nn = std::frexp(h[0], &ne);
    for (int k = 1; k < 4; ++k)
    {
        int me;
        const double mm = std::frexp(h[k], &me);
        m[k] = std::scalbn(mm / nn, me - ne - k * e);
    }
    const double mu = m[1];
    const double variance = std::fma(-mu, mu, m[2]);
    require(std::isfinite(variance) && variance >= -64 * epsilon * m[2],
        "Discrete migration has a negative normalized variance.");
    if (variance <= 64 * epsilon * m[2])
        return {{h[0], std::scalbn(mu, e)}};

    const double diagonal = std::fma(-mu, std::fma(-mu, mu, 2 * m[2]), m[3]) / variance;
    const double high = std::midpoint(mu, diagonal) + std::hypot((diagonal - mu) * .5, std::sqrt(variance));
    const double low = std::fma(mu, diagonal, -variance) / high;
    require(low > 0 && low < mu && high > mu && std::isfinite(high),
        "Discrete migration cannot resolve two positive mass pivots.");
    const double width = high - low;
    return {{h[0] * ((high - mu) / width), std::scalbn(low, e)}, {h[0] * ((mu - low) / width), std::scalbn(high, e)}};
}

SIMPLEFLUID_SOLVERS_LOCAL void certify_legacy(std::span<const QbmmAtom> pivots, const QbmmMomentBlock& h)
{
    require(pivots.size() <= 2 && (pivots.empty() == !(h[0] > 0)),
        "Discrete migration needs the occupied legacy one- or two-point measure.");
    std::array<Sum, 4> reconstructed;
    for (const auto& atom : pivots)
    {
        require(std::isfinite(atom.count) && atom.count > 0 && std::isfinite(atom.mass_over_scale) &&
                    atom.mass_over_scale > 0,
            "Discrete migration needs positive finite legacy pivots.");
        double value = atom.count;
        for (std::size_t k = 0; k < reconstructed.size(); ++k)
        {
            require(std::isfinite(value), "Discrete migration pivot moment is unrepresentable.");
            reconstructed[k] += value;
            if (k + 1 < reconstructed.size())
                value *= atom.mass_over_scale;
        }
    }
    for (std::size_t k = 0; k < h.size(); ++k)
        require(
            match(reconstructed[k].value(), h[k]), "Discrete migration pivots do not reproduce the legacy moments.");
}

SIMPLEFLUID_SOLVERS_LOCAL EqmomSolverCell migrate_cell(
    const QbmmPopulationSchema& legacy, const EqmomLegacyCell& old, const EqmomSolverBinding& binding)
{
    const auto& schema = *binding.schema;
    const double target_mass = schema.scaled_mass(old.species_moles);
    const double old_mass = ratio(target_mass, schema.mass_scale_kg(), legacy.mass_scale_kg());
    const QbmmMomentBlock h{old.number, old_mass, old.shape.H2, old.shape.H3};
    require(std::ranges::all_of(h, [](double v) { return std::isfinite(v) && v >= 0; }),
        "Invalid legacy stock or shape in EQMOM migration.");
    auto pivots = old.pivots.empty() ? invert_legacy(h) : old.pivots;
    certify_legacy(pivots, h);
    const bool distinct = pivots.size() == 2 && pivots[0].mass_over_scale != pivots[1].mass_over_scale;
    std::vector<std::pair<double, double>> masses;
    masses.reserve(pivots.size());
    for (auto& atom : pivots)
    {
        const double physical = atom.mass_over_scale * legacy.mass_scale_kg();
        const auto segment = schema.owning_segment(physical);
        require(segment.has_value(), "Discrete migration pivot is outside the target family support.");
        // Multiplication rounding can erase which side of a mass boundary
        // the legacy atom occupies. Reject before converting its scale.
        const bool on_cut = physical == schema.segment_assignment_lower_mass_kg(*segment);
        require(!on_cut ||
                    !(std::abs(std::fma(atom.mass_over_scale, legacy.mass_scale_kg(), -physical)) > 0),
            "Discrete migration pivot lies ambiguously on an EQMOM segment boundary.");
        const double scaled = physical / schema.mass_scale_kg();
        require(std::isfinite(scaled) && scaled > 0 && match(scaled * schema.mass_scale_kg(), physical),
            "Discrete migration pivot is unrepresentable in the target mass scale.");
        require(!schema.has_overlap() || schema.owning_segment(scaled * schema.mass_scale_kg()) == segment,
            "Discrete migration rescaling changes the EQMOM segment assignment.");
        masses.emplace_back(physical, atom.count);
        atom.mass_over_scale = scaled;
    }
    require(!distinct || (masses[0].first != masses[1].first && pivots[0].mass_over_scale != pivots[1].mass_over_scale),
        "Discrete migration cannot merge two distinct legacy pivots in binary64.");
    auto shape = eqmom_migrate_mass_pivots(schema, old.number, old.species_moles, pivots);
    EqmomSolverCell result{old.species_moles, old.number, old.internal_energy_J, std::move(shape),
        old.advected_material_volume_m3, old.velocity, old.drift_velocity, old.temperature_seed_K,
        old.carrier_pressure_pa};
    const EqmomTransportFieldState fields{
        binding.schema, binding.gas, {}, binding.surface_tension, binding.domain, binding.branch};
    const auto recovered = recover_eqmom_cell(fields, private_cell(result));
    std::ranges::sort(masses);
    if (masses.size() == 2 && masses[0].first == masses[1].first &&
        pivots[0].mass_over_scale == pivots[1].mass_over_scale)
    {
        masses[0].second += masses[1].second;
        masses.pop_back();
    }
    std::vector<std::pair<double, double>> reconstructed;
    for (const auto& sample : recovered.samples)
    {
        require(sample.point.is_dirac, "Discrete migration must preserve zero-width mass pivots.");
        reconstructed.emplace_back(sample.point.physical_mass_kg, sample.point.weight);
    }
    std::ranges::sort(reconstructed);
    require(std::ranges::equal(reconstructed, masses,
                [](const auto& a, const auto& b) { return match(a.first, b.first) && match(a.second, b.second); }),
        "Discrete migration changes the represented atom measures.");
    result.temperature_seed_K = recovered.temperature_K;
    return result;
}
} // namespace
} // namespace SimpleFluid::Reacting::eqmom_solver_detail

namespace SimpleFluid::Reacting::eqmom_solver_detail
{
EqmomSolverState migrate(const EqmomMesh& mesh, const QbmmPopulationSchema& legacy,
    std::span<const EqmomLegacyCell> cells, const EqmomSolverBinding& target)
{
    EqmomSolverState result;
    result.binding = target;
    require_bindings(mesh, result);
    collective_detail::require_uniform_value(
        mesh, static_cast<unsigned long long>(legacy.fingerprint()), "Discrete migration schema binding");
    collective_detail::collective_local_validation(mesh, "Exact discrete-to-EQMOM cell migration",
        [&]
        {
            require(cells.size() == mesh.num_owned_cells() &&
                        legacy.catalog().fingerprint() == target.schema->catalog_fingerprint() &&
                        std::ranges::equal(legacy.mass_fractions(), target.schema->mass_fractions()),
                "Discrete migration requires the same catalog, composition and native owned-cell order.");
            result.cells.reserve(cells.size());
            for (const auto& cell : cells)
                result.cells.push_back(migrate_cell(legacy, cell, target));
        });
    return result;
}
} // namespace SimpleFluid::Reacting::eqmom_solver_detail
