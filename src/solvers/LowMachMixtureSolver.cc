/** @file LowMachMixtureSolver.cc
 * @brief Conservative native mixture transport, thermodynamic closure and immutable advancement.
 */
#include "FVM/ALEControlVolumeState.hh"
#include "FVM/CellOperators.hh"
#include "FVM/TransportSystem.hh"
#include "FVM/TransportSystemFactory.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/EquationValidation.hh"
#include "solvers/CarrierTransportPlan.hh"
#include "solvers/details/LowMachConditionedThermal.hh"
#include "solvers/details/LowMachConservation.hh"
#include "solvers/details/LowMachPressureClosure.hh"
#include "solvers/details/LowMachEqmomNative.hh"
#include "solvers/details/LowMachEqmomNativeSources.hh"
#include "solvers/details/LowMachEqmomNativeThermal.hh"
#include "solvers/details/LowMachFourierThermal.hh"
#include "solvers/details/LowMachMixtureSolverInternal.hh"
#include "solvers/details/LowMachQbmmCapillaryRecovery.hh"
#include "solvers/details/LowMachQbmmControllerRestart.hh"
#include "solvers/details/LowMachQbmmKineticTransport.hh"
#include "solvers/details/LowMachQbmmLawInputs.hh"
#include "solvers/details/LowMachQbmmLinearTransport.hh"
#include "solvers/details/LowMachQbmmPoolGross.hh"
#include "solvers/details/LowMachQbmmRestart.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "solvers/details/LowMachQbmmTransport.hh"
#include "solvers/details/LowMachSourceStage.hh"
#include "solvers/details/LowMachTransportConsistency.hh"
#include "solvers/details/LowMachTurbulence.hh"
#include "solvers/details/LowMachVentedSurface.hh"
#include "solvers/details/LowMachVesselThermal.hh"
#include "solvers/details/LowMachViscousMomentum.hh"
#include "utils/CompensatedSum.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>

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
using low_mach_detail::add_product;
using low_mach_detail::check;
using low_mach_detail::effective_mixture_viscosity;
using low_mach_detail::FaceField;
using low_mach_detail::fractions;
using low_mach_detail::fused;
using low_mach_detail::GO;
using low_mach_detail::LO;
using low_mach_detail::NativeSum;
using low_mach_detail::phase_mass;
using low_mach_detail::stored_drift_momentum;
using low_mach_detail::ScalarField;
using low_mach_detail::Solver;
using low_mach_detail::VectorField;
using qbmm_restart_detail::restart_forced_physical_fingerprint;
using qbmm_restart_detail::RestartHash;

std::optional<Solver::GrossResidualWitness> select_gross_residual_winner(const Teuchos::Comm<int>& comm,
    const std::optional<Solver::GrossResidualWitness>& local, double local_residual, double maximum_residual)
{
    if (comm.getSize() == 1)
        return local;
    // Select among exactly those operands which attain the reduced maximum.
    // Geometry cell IDs are unique among owners, and each owner already
    // resolved its ties by stage, channel and canonical face.
    const bool eligible = local && local_residual == maximum_residual;
    const GO local_cell = eligible ? local->geometry_cell : std::numeric_limits<GO>::max();
    GO cell;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, 1, &local_cell, &cell);
    const int absent = comm.getSize();
    const int local_owner = eligible && local_cell == cell ? comm.getRank() : absent;
    int owner;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, 1, &local_owner, &owner);
    if (owner == absent)
        return std::nullopt;

    // Keep the full native ID and stage-index widths. Encoded directions
    // 0, 1, 2 and 3 represent -1, 0, 1 and an absent direction, respectively.
    using WireIndex = std::make_unsigned_t<GO>;
    static_assert(std::numeric_limits<size_t>::digits <= std::numeric_limits<WireIndex>::digits);
    const auto encode_direction = [](std::optional<int> direction)
    { return static_cast<WireIndex>(direction.value_or(2) + 1); };
    std::array<WireIndex, 8> ids{};
    std::array<double, 8> operands{};
    if (comm.getRank() == owner)
    {
        const auto& w = *local;
        ids = {static_cast<WireIndex>(w.geometry_face.value_or(0)), w.channel,
            static_cast<WireIndex>(w.channel_metadata.stage), w.channel_metadata.stage_index,
            w.geometry_face.has_value(), encode_direction(w.channel_metadata.direction),
            encode_direction(w.current_direction), encode_direction(w.previous_direction)};
        operands = {w.current_packet, w.previous_packet, w.scale, w.relative_tolerance, w.current_decrease,
            w.current_increase, w.previous_decrease, w.previous_increase};
    }
    Teuchos::broadcast(comm, owner, int(ids.size()), ids.data());
    Teuchos::broadcast(comm, owner, int(operands.size()), operands.data());
    const auto direction = [](WireIndex encoded) -> std::optional<int>
    { return encoded == 3 ? std::nullopt : std::optional<int>(static_cast<int>(encoded) - 1); };
    const auto [face, channel, stage, stage_index, face_present, slot_direction, now_direction, old_direction] = ids;
    const auto [now, old, scale, tolerance, now_decrease, now_increase, old_decrease, old_increase] = operands;
    return Solver::GrossResidualWitness{.geometry_cell = cell,
        .geometry_face = face_present ? std::optional<GO>(static_cast<GO>(face)) : std::nullopt,
        .fourier_stage = face_present ? std::optional<size_t>(static_cast<size_t>(stage_index)) : std::nullopt,
        .channel_metadata = {static_cast<Solver::GrossResidualStage>(stage), static_cast<size_t>(stage_index),
            direction(slot_direction)},
        .channel = static_cast<size_t>(channel),
        .current_direction = direction(now_direction),
        .previous_direction = direction(old_direction),
        .current_packet = now,
        .previous_packet = old,
        .scale = scale,
        .relative_tolerance = tolerance,
        .current_decrease = now_decrease,
        .current_increase = now_increase,
        .previous_decrease = old_decrease,
        .previous_increase = old_increase};
}

std::optional<size_t> axial_column(const Solver::Mesh& mesh, const Solver::Vector& gravity)
{
    const auto* cartesian = std::get_if<Solver::Mesh::CartesianPtr>(&mesh.variant());
    if (!cartesian)
    {
        if (gravity.z == 0. || gravity.x != 0. || gravity.y != 0.)
            return std::nullopt;
        // A hydrostatic column does not close across a periodic seam in the force direction.
        if (const auto* cylinder = std::get_if<Solver::Mesh::CylindricalPtr>(&mesh.variant()))
            if (!(*cylinder)->indexer().periodic_dimensions[Solver::Mesh::Cylindrical::AXIAL])
                return 2;
        if (const auto* layered = std::get_if<Solver::Mesh::SemiStructuredPtr>(&mesh.variant()))
            if (!(*layered)->indexer().axial_periodic)
                return 2;
        return std::nullopt;
    }
    const auto& dimensions = (*cartesian)->num_cells_per_dimension();
    std::optional<size_t> axis;
    for (size_t k = 0; k < dimensions.size(); ++k)
    {
        if (dimensions[k] > 1)
        {
            if (axis || gravity.component(k) == 0. || (*cartesian)->indexer().periodic_dimensions[k])
                return std::nullopt;
            axis = k;
        }
        else if (gravity.component(k) != 0.)
            return std::nullopt;
    }
    return axis;
}

// Columns contain triples of projected coordinate, density and absolute pressure, in native axial order.
// Intersect the stored pressures' rounding bins in offsets from one pressure.
bool common_column_pressure_datum(
    std::span<const double> minimum_column, double g, std::span<const double> maximum_column = {})
{
    if (minimum_column.empty() && maximum_column.empty())
        return true;
    const double anchor = (minimum_column.empty() ? maximum_column : minimum_column)[2];
    constexpr double infinity = std::numeric_limits<double>::infinity();
    double lower = -infinity, upper = infinity;
    for (const auto column : {minimum_column, maximum_column})
    {
        if (column.empty())
            continue;
        NativeSum center;
        center += column[2] - anchor;
        for (size_t j = 0; j < column.size(); j += 3)
        {
            const double pressure = column[j + 2];
            if (j)
            {
                const double dx = column[j] - column[j - 3];
                const double prior_pressure = column[j - 1];
                if (!(dx > 0.) || !std::isfinite(dx) ||
                    (pressure != prior_pressure && (pressure > prior_pressure) != (g > 0.)))
                    return false;
                // A rounded plateau can be hydrostatic. The common datum interval
                // below still rejects any resolved head that a plateau would conceal.
                // Work in pressure offsets so an absolute datum cannot swallow the midpoint width.
                center += pressure - prior_pressure;
                const double half_acceleration = -.5 * g;
                const double path = half_acceleration * dx;
                const double path_roundoff = fused(half_acceleration, dx, -path);
                for (double density : {column[j - 2], column[j + 1]})
                {
                    add_product(center, path, density);
                    center += path_roundoff * density;
                }
            }
            const double previous = std::nextafter(pressure, -infinity);
            const double next = std::nextafter(pressure, infinity);
            if (!std::isfinite(previous) || !std::isfinite(next) || !std::isfinite(center.value()))
                return false;
            auto lo = center, hi = center;
            const double lo_offset = .5 * (previous - pressure), hi_offset = .5 * (next - pressure);
            lo += lo_offset;
            hi += hi_offset;
            // At a tie, use native rounding to decide whether the stored pressure owns the endpoint.
            if (pressure + lo_offset != pressure)
                lower = std::max(lower, std::nextafter(lo.value(), infinity));
            else
                lower = std::max(lower, lo.value());
            if (pressure + hi_offset != pressure)
                upper = std::min(upper, std::nextafter(hi.value(), -infinity));
            else
                upper = std::min(upper, hi.value());
            if (lower > upper)
                return false;
        }
    }
    return true;
}

// Intersect pressure-datum intervals for both limiting hydrostatic profiles. Every vertical path
// through the mesh has an integrated head between these two, since all edge heights are positive.
bool cylindrical_layers_at_stored_pressure(
    const Solver::Mesh& mesh, double acceleration, double p0, const ScalarField& rho, const ScalarField& pi)
{
    const std::span<const double> edges = mesh.visit(
        [](const auto& native) -> std::span<const double>
        {
            using Native = std::remove_cvref_t<decltype(native)>;
            if constexpr (std::is_same_v<Native, Solver::Mesh::Cylindrical>)
                return native.cell_edges()[Native::AXIAL];
            else if constexpr (std::is_same_v<Native, Solver::Mesh::SemiStructured>)
                return native.z_edges();
            else
                return {};
        });
    const size_t layers = edges.size() - 1;
    collective_detail::require_uniform_value(
        mesh, static_cast<unsigned long long>(layers), "Axial pressure layer count");
    std::vector<double> minimum, maximum, local_min, local_max;
    collective_detail::collective_local_validation(mesh, "Cylindrical hydrostatic profiles",
        [&]
        {
            check(layers > 0 && layers <= local_min.max_size() / 3, "Invalid axial pressure layer count.");
            local_min.assign(3 * layers, std::numeric_limits<double>::infinity());
            local_max.assign(3 * layers, -std::numeric_limits<double>::infinity());
            minimum.resize(local_min.size());
            maximum.resize(local_max.size());
            for (size_t c = 0; c < mesh.num_owned_cells(); ++c)
            {
                const auto cell = static_cast<LO>(c);
                const double z = mesh.cell_centroid(cell).z;
                const auto end = std::upper_bound(edges.begin(), edges.end(), z);
                check(end != edges.begin() && end != edges.end(), "Cell center outside cylindrical pressure layers.");
                const auto row = 3 * static_cast<size_t>(end - edges.begin() - 1);
                const std::array sample{z, rho.owned_value(cell), p0 + pi.owned_value(cell)};
                for (size_t k = 0; k < sample.size(); ++k)
                {
                    local_min[row + k] = std::min(local_min[row + k], sample[k]);
                    local_max[row + k] = std::max(local_max[row + k], sample[k]);
                }
            }
        });
    const auto comm = mesh.owned_cell_map()->getComm();
    for (size_t off = 0; off < minimum.size();)
    {
        const auto n = static_cast<int>(std::min(minimum.size() - off, size_t(std::numeric_limits<int>::max())));
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, n, local_min.data() + off, minimum.data() + off);
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, n, local_max.data() + off, maximum.data() + off);
        off += n;
    }
    for (size_t k = 0; k < minimum.size(); k += 3)
        if (minimum[k] != maximum[k] || minimum[k + 2] != maximum[k + 2])
            return false; // A resolved lateral pressure difference must drive the ordinary predictor.
    int compatible = 0;
    collective_detail::collective_local_validation(mesh, "Common cylindrical hydrostatic pressure datum",
        [&]
        {
            if (comm->getRank() == 0)
                compatible = common_column_pressure_datum(minimum, acceleration, maximum);
        });
    Teuchos::broadcast(*comm, 0, 1, &compatible);
    return compatible != 0;
}

bool column_at_stored_pressure(const Solver::Mesh& mesh, size_t axis, double acceleration, double p0,
    const ScalarField& rho, const ScalarField& pi)
{
    if (!std::holds_alternative<Solver::Mesh::CartesianPtr>(mesh.variant()))
        return cylindrical_layers_at_stored_pressure(mesh, acceleration, p0, rho, pi);
    const auto comm = mesh.owned_cell_map()->getComm();
    const size_t cells = mesh.owned_cell_map()->getGlobalNumElements();
    std::vector<double> local, column;
    collective_detail::collective_local_validation(mesh, "Stationary Cartesian pressure column",
        [&]
        {
            check(cells <= local.max_size() / 3, "Cartesian hydrostatic column storage is unrepresentable.");
            local.assign(3 * cells, 0.);
            if (comm->getRank() == 0)
                column.resize(local.size());
            for (size_t c = 0; c < mesh.num_owned_cells(); ++c)
            {
                const auto id = static_cast<LO>(c);
                // In a single Cartesian column the native geometry ordinal is its axial row on every partition.
                const auto row = static_cast<size_t>(mesh.cell_geometry_global_id(id));
                check(row < cells, "Cartesian hydrostatic column geometry index is out of range.");
                local[3 * row] = mesh.cell_centroid(id).component(axis);
                local[3 * row + 1] = rho.owned_value(id);
                local[3 * row + 2] = p0 + pi.owned_value(id);
            }
        });
    for (size_t offset = 0; offset < local.size();)
    {
        const auto n =
            static_cast<int>(std::min(local.size() - offset, static_cast<size_t>(std::numeric_limits<int>::max())));
        Teuchos::reduce(local.data() + offset, comm->getRank() == 0 ? column.data() + offset : nullptr, n,
            Teuchos::REDUCE_SUM, 0, *comm);
        offset += n;
    }
    int compatible = 0;
    collective_detail::collective_local_validation(mesh, "Common Cartesian hydrostatic pressure datum",
        [&]
        {
            if (comm->getRank() == 0)
                compatible = common_column_pressure_datum(column, acceleration);
        });
    Teuchos::broadcast(*comm, 0, 1, &compatible);
    return compatible != 0;
}

bool stationary_phase_velocities(const Solver::CellState& cell)
{
    if (cell.velocity != Solver::Vector{} ||
        !std::ranges::all_of(cell.drift_velocity, [](const auto& slip) { return slip == Solver::Vector{}; }))
        return false;
    for (const auto& closure : cell.qbmm_kinetic_closure)
        if (closure)
            for (size_t i = 0; i < closure->active_atoms; ++i)
                if (closure->node_velocities[i] != Solver::Vector{})
                    return false;
    return true;
}

double balanced_pressure_residual(double pressure_difference, double mean_density, const Solver::Vector& acceleration,
    const Solver::Vector& direction)
{
    return pressure_difference - mean_density * acceleration.dot(direction);
}

double energy_sum(const Solver::CellState& cell)
{
    double energy = 0;
    for (const auto& phase : cell.phases)
        energy += phase.internal_energy;
    return energy;
}
} // namespace

LowMachMixtureSolver::SourceCorrectorExhausted::SourceCorrectorExhausted(
    const std::string& message, SourceStageMetadata stage, std::vector<GrossResidualEvaluation> evaluations)
    : std::runtime_error(message), stage_(std::move(stage)), evaluations_(std::move(evaluations))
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

void LowMachMixtureSolver::Implementation::refresh_numeric_geometry()
{
    geometry.refresh();
    gradient_cache.refresh();
    momentum_driver.refresh_geometry();
    // Inline storage removes a rank-local outer allocation before the pressure
    // constructor enters its field/cache communication.
    pressure.emplace(mesh);
    pressure_driver.emplace(mesh);
    epoch = mesh_geometry_epoch(*mesh);
}

void LowMachMixtureSolver::Implementation::balanced_pressure_gradient(
    const Vector& acceleration, bool reconstruct_residual)
{
    collective_detail::collective_local_validation(*mesh, "Balanced native body-force pressure gradient",
        [&]
        {
            for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
            {
                const LO cell = static_cast<LO>(c);
                const double density = rho.owned_value(cell), pressure = mechanical_pressure.owned_value(cell);
                std::array<std::array<real_t, 3>, 3> normal{};
                Vector rhs{};
                // Use the same unweighted interior LS geometry and periodic image vectors as native gradients.
                FVM::detail::visit_gradient_geometry_samples(
                    *mesh, cell,
                    [&](const auto& sample)
                    {
                        const auto& displacement = sample.direction;
                        const double mean_density = .5 * density + .5 * rho.local_value(sample.other_lid);
                        const double residual =
                            balanced_pressure_residual(mechanical_pressure.local_value(sample.other_lid) - pressure,
                                mean_density, acceleration, displacement);
                        check(std::isfinite(residual), "Balanced native pressure edge residual is nonfinite.");
                        rhs = rhs + displacement * residual;
                        for (size_t row = 0; row < 3; ++row)
                            for (size_t column = 0; column < 3; ++column)
                                normal[row][column] += displacement.component(row) * displacement.component(column);
                    },
                    false);
                auto gradient = FVM::detail::solve_3x3(normal, rhs);
                if (!reconstruct_residual)
                    gradient = acceleration * density + gradient;
                for (size_t axis = 0; axis < 3; ++axis)
                    check(std::isfinite(gradient.component(axis)), "Balanced native pressure gradient is nonfinite.");
                pressure_gradient.set_owned_value(cell, gradient);
            }
        });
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
        published_rho.owned_data().update(1.0, rho.owned_data(), 0.0);
        published_rho.sync_ghosts();
        published_u.owned_data().update(1.0, u.owned_data(), 0.0);
        published_u.sync_ghosts();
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
                mu.set_owned_value(cell, density);
                old_u.set_owned_value(cell, candidate.velocity);
                pressure_gradient.set_owned_value(cell, candidate.velocity);
                old_scalar.set_owned_value(cell, candidate.mechanical_pressure);
            }
            for (size_t f = 0; f < face_flux.size(); ++f)
            {
                check(std::isfinite(face_flux[f]), "Low-Mach publication face flux is invalid.");
                trial_flux.set_owned_value(static_cast<LO>(f), face_flux[f]);
            }
        });
    old_rho.sync_ghosts();
    mu.sync_ghosts();
    old_u.sync_ghosts();
    pressure_gradient.sync_ghosts();
    old_scalar.sync_ghosts();
    trial_flux.sync_ghosts();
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
    return preview_impl(dt, sources, nullptr, controller);
}

LowMachMixtureSolver::Trial LowMachMixtureSolver::preview_with_sources(
    double dt, std::shared_ptr<const SourceStageProvider> provider, const ControllerLease* controller)
{
    require_uniform_advancement(*d->mesh, AdvancementOperation::PreviewWithSources);
    collective_detail::collective_local_validation(*d->mesh, "Source provider ownership",
        [&] { check(bool(provider), "preview_with_sources requires an immutable shared provider."); });
    return preview_impl(dt, {}, std::move(provider), controller);
}

LowMachMixtureSolver::Trial LowMachMixtureSolver::preview_with_qbmm_sources(
    double dt, std::shared_ptr<const SourceStageProvider> provider, const ControllerLease* controller)
{
    require_uniform_advancement(*d->mesh, AdvancementOperation::PreviewWithQbmmSources);
    return preview_impl(dt, {}, std::move(provider), controller, nullptr, true);
}

LowMachMixtureSolver::Trial LowMachMixtureSolver::preview_impl(double dt, const std::vector<CellSources>& fixed_sources,
    std::shared_ptr<const SourceStageProvider> provider, const ControllerLease* controller,
    const FVM::ALEControlVolumeState* ale, bool coherent_qbmm,
    const qbmm_linear_detail::PlanarTransportGeometry* explicit_geometry,
    std::span<const eqmom_transport_detail::EqmomPlanarFaceGeometry> eqmom_old_faces,
    const vented_detail::Boundary* vented, vessel_thermal_detail::Transaction* vessel_thermal)
{
    std::vector<CellSources> sources;
    const auto& mesh = *d->mesh;
    const bool has_qbmm = !d->options.qbmm_families.empty();
    const bool has_eqmom = !d->options.eqmom_families.empty();
    const bool capillary = qbmm_detail::active_capillarity(d->options);
    const bool kinetic = uses_qbmm_kinetic_transport(d->options.qbmm_model);
    const bool linear = uses_qbmm_linear_transport(d->options.qbmm_model);
    const bool explicit_family = kinetic || linear;
    const bool anchored_transport =
        vented || explicit_family ||
        (has_eqmom && d->options.eqmom_model.scheme != EqmomTransportScheme::NativeImplicit);
    const auto force = provider ? provider->body_acceleration : std::nullopt;
    const bool forced_explicit_family = explicit_family && force.has_value();
    const bool pool_conversion = bool(d->options.qbmm_bulk_gas_pool);
    const bool forced_pool = pool_conversion && force.has_value();
    const bool forced_planar = ale && force.has_value();
    // A reacting controller supplies separate body and other impulses. Bare
    // count-only providers can use the full conservative momentum source.
    const bool balanced_planar = forced_planar && controller && controller->reacting_source_authority;
    const bool forced_fixed_capillary = !ale && capillary && force.has_value() && coherent_qbmm;
    const bool physical_walls = viscous_momentum_detail::enabled(d->options);
    const bool balanced_fixed_walls =
        !ale && physical_walls && force && controller && controller->reacting_source_authority;
    const bool balanced_forcing =
        forced_explicit_family || forced_pool || balanced_planar || forced_fixed_capillary || balanced_fixed_walls;
    const bool directional_momentum =
        anchored_transport || ((pool_conversion || forced_planar) &&
                                  d->options.qbmm_model.velocity == QbmmModelOptions::Velocity::SuppliedPhaseSlip);
    require_controller(controller);
    collective_detail::require_uniform_value(mesh, dt, "Low-Mach mixture timestep");
    collective_detail::require_uniform_value(mesh, int(ale != nullptr), "Low-Mach ALE transport selection");
    if (has_qbmm)
        collective_detail::require_uniform_value(mesh, int(coherent_qbmm), "Native QBMM source authority");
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
        });
    collective_detail::require_uniform_value(mesh, int(bool(provider)), "Collective source-stage selection");
    // Distinguish coexisting previews even if their clocks and revisions coincide.
    const auto preview_id = ++d->preview_sequence;
    SourceStageMetadata stage;
    auto source_options = d->options;
    int maximum_source_evaluations = d->options.maximum_correctors;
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
        collective_detail::require_uniform_value(mesh, provider->identity.size(), "Source identity length");
        collective_detail::require_uniform_value(mesh, provider->revision, "Source provider revision");
        collective_detail::require_uniform_value(mesh, provider->schema_fingerprint, "Source provider schema");
        collective_detail::require_uniform_value(mesh, provider->relative_tolerance, "Source provider relative gate");
        collective_detail::require_uniform_value(
            mesh, provider->maximum_evaluations, "Source provider evaluation limit");
        collective_detail::require_uniform_value(
            mesh, int(provider->body_acceleration.has_value()), "Source provider body-acceleration presence");
        if (provider->body_acceleration)
            for (size_t axis = 0; axis < 3; ++axis)
                collective_detail::require_uniform_value(
                    mesh, provider->body_acceleration->component(axis), "Source provider body acceleration");
        if (provider->relative_tolerance > 0)
            source_options.source_relative_tolerance = provider->relative_tolerance;
        if (provider->maximum_evaluations > 0)
            maximum_source_evaluations = std::min(maximum_source_evaluations, provider->maximum_evaluations);
        collective_detail::require_uniform_value(mesh, d->source_invocation, "Source invocation generation");
        std::string identity;
        collective_detail::collective_local_validation(
            mesh, "Source identity preparation", [&] { identity = provider->identity; });
        Teuchos::broadcast(*mesh.owned_cell_map()->getComm(), 0, static_cast<int>(identity.size()), identity.data());
        collective_detail::collective_local_validation(mesh, "Source identity text",
            [&] { check(identity == provider->identity, "Source provider identity differs across ranks."); });
        collective_detail::collective_local_validation(mesh, "Source receipt metadata",
            [&]
            {
                stage.provider_identity = provider->identity;
                stage.provider_revision = provider->revision;
            });
        // Receipt identity allocation is private. It NEVER changes the accepted
        // trial nonce, so previous same-generation Trials remain committable.
        stage.invocation = ++d->source_invocation;
    }
    const auto accepted = d->accepted;
    const auto column_axis =
        (kinetic || forced_pool || (balanced_planar && !linear) || forced_fixed_capillary || balanced_fixed_walls) &&
                force
            ? axial_column(mesh, *force)
            : std::nullopt;
    const auto trial_volume = [&](LO cell) { return ale ? ale->new_cell_volumes()[cell] : mesh.cell_volume(cell); };
    bool rounded_hydrostatic_rest = column_axis.has_value();
    const size_t nc = accepted.cells.size(), np = d->eos.size(), ns = d->eos.front()->catalog().species().size();
    const auto& qbmm_families = d->options.qbmm_families;
    const bool use_multi_rhs_transport = d->options.use_multi_rhs_transport;
    TransportSnapshot last_transport;
    std::vector<PhaseFaceTransport> last_phase_transport;
    std::vector<QbmmKineticLawReceipt> last_kinetic_law_receipts;
    std::optional<TransportSnapshot> previous_transport;
    std::vector<CellSources> previous_sources;
    std::vector<std::vector<double>> gross_events, previous_events, previous_pool_events;
    FourierGrossResolutions previous_fourier_resolution;
    std::vector<GrossChannelMetadata> previous_gross_metadata;
    QbmmSourceCells qbmm_cells;
    std::shared_ptr<const eqmom_native_detail::SourceBatch> eqmom_sources;
    std::optional<bool> eqmom_source_channel;
    std::optional<bool> event_channel, conditioned_channel;
    std::shared_ptr<const PressureConditionedThermalBatch> thermal_batch, previous_thermal_batch;
    std::vector<PressureConditionedThermalEvaluation> last_thermal_evaluations, previous_thermal_evaluations;
    std::optional<TransportSnapshot> previous_conditioned_transport;
    std::optional<std::string> conditioned_signature;
    std::vector<std::vector<double>> caloric_energy_target;
    std::vector<std::vector<double>> conditioned_temperature_resolution;
    std::optional<viscous_momentum_detail::WallMomentum> wall_momentum;
    if (physical_walls)
        wall_momentum.emplace(d->mesh, d->options.wall_momentum, ale);
    d->publish_fields(accepted, false, ale ? ale->old_cell_volumes() : std::span<const double>{});
    d->old_rho.owned_data().update(1.0, d->rho.owned_data(), 0.0);
    d->old_rho.sync_ghosts();
    d->old_u.owned_data().update(1.0, d->u.owned_data(), 0.0);
    d->old_u.sync_ghosts();
    d->trial_flux.owned_data().update(1.0, d->flux.owned_data(), 0.0);
    d->trial_flux.sync_ghosts();
    std::vector<std::vector<double>> old_volumes(nc);
    std::vector<std::vector<double>> old_caloric_scales, new_caloric_scales;
    const bool sectional_thermal = !d->options.eqmom_families.empty();
    std::vector<std::vector<double>> last_eqmom_source_energy(sectional_thermal ? nc : 0);
    std::vector<std::vector<qbmm_capillary_detail::PressureSeeds>> capillary_seeds;
    collective_detail::collective_local_validation(mesh, "Accepted low-Mach caloric state",
        [&]
        {
            if (capillary || sectional_thermal)
            {
                old_caloric_scales.assign(nc, std::vector<double>(np));
                new_caloric_scales.resize(nc);
            }
            if (capillary)
                capillary_seeds.assign(nc, std::vector<qbmm_capillary_detail::PressureSeeds>(np));
            for (size_t c = 0; c < nc; ++c)
            {
                old_volumes[c].resize(np);
                for (size_t a = 0; a < np; ++a)
                {
                    const auto& phase = accepted.cells[c].phases[a];
                    if (sectional_thermal)
                    {
                        const auto physical =
                            eqmom_native_detail::sample_accepted_phase(accepted.cells[c], d->options, a);
                        old_volumes[c][a] = physical.volume;
                        old_caloric_scales[c][a] = physical.caloric_scale;
                    }
                    else if (capillary)
                    {
                        auto prepared = qbmm_capillary_detail::phase_data(
                            accepted.cells[c], d->options, a, phase.absolute_pressure, {});
                        const auto physical = qbmm_capillary_detail::sample_phase(
                            accepted.cells[c], d->options, a, phase.absolute_pressure, phase.temperature, prepared);
                        old_volumes[c][a] = physical.volume;
                        old_caloric_scales[c][a] = std::abs(phase.temperature * physical.energy_T);
                        capillary_seeds[c][a] = physical.seeds;
                    }
                    else if (const double mass = phase_mass(phase); mass > 0)
                    {
                        const auto point = phase.thermodynamics->evaluate(
                            phase.temperature, phase.absolute_pressure, fractions(phase));
                        old_volumes[c][a] = mass / point.density;
                    }
                }
            }
        });
    Diagnostics result;
    std::vector<GrossResidualEvaluation> gross_residual_evaluations;
    State trial = accepted;
    State thermodynamic_guess = accepted;
    std::array<NativeSum, 3> pressure_debit;
    viscous_momentum_detail::WallLedger wall_ledger;
    double caloric_transport_magnitude = 0, energy_transport_operand_magnitude = 0, phase_work_magnitude = 0,
           pressure_operand_magnitude = 0;
    bool relax_grouped_fourier_coupling = false;
    if (vessel_thermal)
        vessel_thermal->begin_flow_preview(mesh, d->options, accepted);
    if (d->turbulence)
        d->turbulence->begin_preview(d->options, accepted, ale, vented);
    std::vector<double> wall_energy(vessel_thermal ? nc : 0, 0.0);
    const std::optional<std::size_t> wall_recipient =
        vessel_thermal ? std::optional<std::size_t>(vessel_thermal->recipient_phase()) : std::nullopt;
    std::vector<double> turb_energy(d->turbulence ? nc : 0, 0.0);
    std::vector<std::size_t> turb_recipient(d->turbulence ? nc : 0, 0);
    fourier_thermal_detail::TurbulentStage turb_fourier_stage;
    double turb_fourier_exchange_j = 0.0;
    std::vector<std::vector<double>> last_trial_volumes(d->turbulence ? nc : 0);
    std::vector<double> last_trial_molecular_mu(d->turbulence ? nc : 0, 0.0);
    std::array<NativeSum, 3> local_reynolds_impulse{};
    double local_reynolds_scale = 0.0;
    try
    {
        for (int iteration = 0; iteration < d->options.maximum_correctors; ++iteration)
        {
            trial = accepted;
            if (vented)
                vented_detail::anchor_pressure(mesh, *vented, d->rho, d->mechanical_pressure, force.value_or(Vector{}));
            std::vector<fourier_thermal_detail::Stage> fourier_thermal_stages;
            result = {};
            local_reynolds_impulse = {};
            local_reynolds_scale = 0.0;
            result.family_transport = d->options.qbmm_model.family_transport;
            result.body_acceleration_m_per_s2 = provider ? provider->body_acceleration : std::nullopt;
            result.correctors = iteration + 1;
            pressure_debit = {};
            double local_caloric_transport = 0, local_energy_transport = 0;
            std::vector<std::vector<double>> adv_volumes(nc, std::vector<double>(np));
            std::vector<std::unique_ptr<ScalarField>> transported_species(use_multi_rhs_transport ? 0 : np * ns);
            std::vector<Implementation::CarrierSpeciesSlot> species_slots;
            const auto species_donor_concentration = [&](size_t a, size_t s, LO donor) -> double
            {
                if (d->is_qbmm_bound(a))
                    return d->qbmm_block_workspaces[a].conc_overlap->getData(s)[donor];
                if (use_multi_rhs_transport)
                {
                    const auto& slot = species_slots[a * ns + s];
                    return d->transport_workspaces[slot.group_index].conc_overlap->getData(slot.column_index)[donor];
                }
                return transported_species[a * ns + s]->local_value(donor);
            };
            std::vector<std::unique_ptr<FaceField>> material_face_fraction(np);
            std::vector<std::vector<double>> small_fraction_volume_flux(np);
            std::vector<std::unique_ptr<VectorField>> drift(np);
            std::vector<std::unique_ptr<FaceField>> phase_flux(np);
            std::vector<std::vector<QbmmFaceFlux>> qbmm_face_flux(np);
            std::vector<qbmm_kinetic_detail::FaceIntegrals> explicit_faces;
            std::vector<double> before(nc), after;
            if (ale)
            {
                for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
                    if (mesh.is_geometry_exterior_face(static_cast<LO>(f)))
                        d->trial_flux.set_owned_value(static_cast<LO>(f), ale->face_mesh_fluxes()[f]);
                d->trial_flux.sync_ghosts();
            }
            if (explicit_family)
            {
                using qbmm_linear_detail::TraceLimiter;
                const auto corrector = static_cast<size_t>(iteration);
                auto transported =
                    linear ? qbmm_linear_detail::transport(d->mesh, d->options, accepted, thermodynamic_guess, trial,
                                 d->trial_flux, old_volumes, dt, corrector,
                                 forced_explicit_family ? TraceLimiter::AllIncident : TraceLimiter::Outgoing,
                                 explicit_geometry)
                           : qbmm_kinetic_detail::transport(d->mesh, d->options, accepted, thermodynamic_guess, trial,
                                 d->trial_flux, old_volumes, dt, corrector, explicit_geometry);
                qbmm_face_flux = std::move(transported.owned_flux);
                explicit_faces = std::move(transported.integrated_faces);
                adv_volumes = std::move(transported.advected_material_volumes);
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
                local_caloric_transport = transported.local_caloric_transport_magnitude;
                local_energy_transport = transported.local_energy_transport_magnitude;
            }
            auto eqmom_faces = eqmom_native_detail::transport(d->options, d->eos, accepted, trial, d->trial_flux, dt,
                ale, eqmom_old_faces, old_volumes, adv_volumes, result, local_energy_transport,
                vented && vented->escape_eqmom ? std::optional(vented->cap_faces) : std::nullopt);
            for (size_t a = 0; a < np; ++a)
            {
                if ((explicit_family && d->is_qbmm_bound(a)) || eqmom_native_detail::bound(d->options, a))
                    continue;
                drift[a] = std::make_unique<VectorField>(d->mesh, "phase_drift");
                phase_flux[a] = std::make_unique<FaceField>(d->mesh, 0.0, "phase_carrier_slip_flux");
                for (size_t c = 0; c < nc; ++c)
                    drift[a]->set_owned_value(static_cast<LO>(c), accepted.cells[c].drift_velocity[a]);
                drift[a]->sync_ghosts();
                collective_detail::collective_local_validation(mesh, "Supplied phase-slip face velocities",
                    [&]
                    {
                        for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
                        {
                            const auto face = static_cast<LO>(f);
                            if (mesh.is_boundary_face(face))
                            {
                                // Impermeable moving wall: relative phase advection is exactly zero.
                                phase_flux[a]->set_owned_value(face, 0.);
                                continue;
                            }
                            const auto owner = mesh.owner_cell(face),
                                       neighbor = mesh.opposite_or_periodic_neighbor_cell(face, owner);
                            Vector slip;
                            for (size_t axis = 0; axis < 3; ++axis)
                                slip.component(axis) = std::midpoint(drift[a]->local_value(owner).component(axis),
                                    drift[a]->local_value(neighbor).component(axis));
                            const double phi = d->trial_flux.local_value(face) -
                                               (ale ? ale->face_mesh_fluxes()[f] : 0.) +
                                               slip.dot(mesh.face_area_vector(face));
                            check(std::isfinite(phi), "Supplied phase-slip face flux is not representable.");
                            phase_flux[a]->set_owned_value(face, phi);
                        }
                    });
                phase_flux[a]->sync_ghosts();
            }
            if (use_multi_rhs_transport)
            {
                d->transport_unbound_carriers(accepted, trial, phase_flux, dt, iteration, result, species_slots,
                    local_caloric_transport, local_energy_transport, ale);
            }
            for (size_t a = 0; a < np; ++a)
            {
                const bool qbmm_bound = d->is_qbmm_bound(a);
                if ((explicit_family && qbmm_bound) || eqmom_native_detail::bound(d->options, a))
                    continue;
                if (qbmm_bound || !use_multi_rhs_transport)
                {
                    if (qbmm_bound)
                        qbmm_face_flux[a] = d->transport_qbmm(accepted, trial, a, *phase_flux[a], dt, result, ale);
                    else if (d->options.phase_roles[a].role == PhaseRole::DispersedGas)
                    {
                        collective_detail::collective_local_validation(mesh, "Population transport input",
                            [&]
                            {
                                for (size_t c = 0; c < nc; ++c)
                                {
                                    before[c] = *accepted.cells[c].phase_numbers[a];
                                    check(std::isfinite(before[c] / (ale ? ale->old_cell_volumes()[c]
                                                                         : mesh.cell_volume(static_cast<LO>(c)))),
                                        "Population number concentration is not representable.");
                                }
                            });
                        d->transport(before, *phase_flux[a], dt, after, result,
                            transport_consistency_detail::Quantity::Population, ale);

                        ScalarField number_concentration(d->mesh, 0.0, "transported_population_number");
                        FaceField number_flux(d->mesh, 0.0, "conservative_population_number_flux");
                        collective_detail::collective_local_validation(mesh, "Transported population numbers",
                            [&]
                            {
                                for (size_t c = 0; c < nc; ++c)
                                {
                                    check(std::isfinite(after[c]) && after[c] >= 0,
                                        "Population transport produced a negative/nonfinite number.");
                                    trial.cells[c].phase_numbers[a] = after[c];
                                    const double volume =
                                        ale ? ale->new_cell_volumes()[c] : mesh.cell_volume(static_cast<LO>(c));
                                    const double concentration = after[c] / volume;
                                    check(std::isfinite(concentration),
                                        "Transported population concentration is not representable.");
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
                                    const double phi = phase_flux[a]->local_value(face);
                                    const LO owner = mesh.owner_cell(face),
                                             donor = phi >= 0 ? owner
                                                              : mesh.opposite_or_periodic_neighbor_cell(face, owner);
                                    const double flux = phi * number_concentration.local_value(donor);
                                    check(std::isfinite(flux), "Population number face flux overflow.");
                                    number_flux.set_owned_value(face, flux);
                                }
                            });
                        number_flux.sync_ghosts();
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
                                    residual += after[c];
                                    residual += -before[c];
                                    detail::binary64::append_product(residual, dt, rate);
                                    const double error = source_stage_detail::normalized(residual.value(),
                                        std::abs(after[c]) + std::abs(before[c]) + std::abs(flux),
                                        d->options.conservation_relative_tolerance);
                                    if (error > local_number_error)
                                    {
                                        local_number_error = error;
                                        worst_number_cell = static_cast<LO>(c);
                                        worst_number_operands = {before[c], after[c], flux};
                                    }
                                }
                            });
                        const double count_error = d->maximum(local_number_error);
                        result.maximum_population_transport_residual =
                            std::max(result.maximum_population_transport_residual, count_error);
                        if (count_error > 1)
                        {
                            std::ostringstream message;
                            message.precision(17);
                            message << "Population transport fails its physical local count-balance gate: normalized="
                                    << count_error << ", local=" << local_number_error;
                            if (worst_number_cell)
                                message << ", geometry cell=" << mesh.cell_geometry_global_id(*worst_number_cell)
                                        << ", phase=" << a << ", before=" << worst_number_operands[0]
                                        << ", after=" << worst_number_operands[1]
                                        << ", integrated outgoing=" << worst_number_operands[2];
                            throw std::runtime_error(message.str());
                        }
                    }
                    std::optional<ScalarField> transported_energy_density;
                    if (!qbmm_bound)
                    {
                        for (size_t s = 0; s < ns; ++s)
                        {
                            for (size_t c = 0; c < nc; ++c)
                                before[c] = accepted.cells[c].phases[a].moles[s];
                            d->transport(before, *phase_flux[a], dt, after, result,
                                transport_consistency_detail::Quantity::Species, ale);
                            for (size_t c = 0; c < nc; ++c)
                                trial.cells[c].phases[a].moles[s] = after[c];
                            auto field = std::make_unique<ScalarField>(d->mesh, "transported_species_concentration");
                            for (size_t c = 0; c < nc; ++c)
                                field->set_owned_value(static_cast<LO>(c),
                                    trial.cells[c].phases[a].moles[s] / mesh.cell_volume(static_cast<LO>(c)));
                            field->sync_ghosts();
                            transported_species[a * ns + s] = std::move(field);
                        }
                        for (size_t c = 0; c < nc; ++c)
                            before[c] = accepted.cells[c].phases[a].internal_energy;
                        d->transport(before, *phase_flux[a], dt, after, result,
                            transport_consistency_detail::Quantity::Energy, ale);
                        for (size_t c = 0; c < nc; ++c)
                            trial.cells[c].phases[a].internal_energy = after[c];
                        transported_energy_density.emplace(d->mesh, "transported_energy_operand");
                    }
                    ScalarField caloric_carrier_density(d->mesh, "caloric_transport_characteristic");
                    collective_detail::collective_local_validation(mesh, "Low-Mach caloric transport scales",
                        [&]
                        {
                            for (size_t c = 0; c < nc; ++c)
                            {
                                const LO cell = static_cast<LO>(c);
                                if (transported_energy_density)
                                    transported_energy_density->set_owned_value(
                                        cell, after[c] / mesh.cell_volume(cell));
                                const auto& old_phase = accepted.cells[c].phases[a];
                                const double mass = phase_mass(old_phase);
                                double caloric = 0;
                                if (capillary)
                                    caloric = old_caloric_scales[c][a];
                                else if (mass > 0)
                                    caloric = mass * old_phase.temperature *
                                              old_phase.thermodynamics
                                                  ->evaluate(old_phase.temperature, old_phase.absolute_pressure,
                                                      fractions(old_phase))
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
                        const double phi = phase_flux[a]->local_value(face);
                        const LO owner = mesh.owner_cell(face);
                        const LO donor = phi >= 0 ? owner : mesh.opposite_or_periodic_neighbor_cell(face, owner);
                        const double energy_flux = qbmm_bound ? qbmm_face_flux[a][f].internal_energy_flux
                                                              : phi * transported_energy_density->local_value(donor);
                        local_energy_transport += dt * std::abs(energy_flux);
                        local_caloric_transport += dt * std::abs(phi * caloric_carrier_density.local_value(donor));
                    }
                }
                // Reconstruct material-volume packets from the same transported species and upwind trial EOS.
                // A separately advected passive volume label would introduce a CFL-squared occupancy defect.
                const bool capillary_family = qbmm_detail::active_capillary_family(d->options, a);
                ScalarField phase_trace(
                    d->mesh, capillary_family ? "phase_capillary_donor_volume" : "phase_volume_trace_temperature");
                std::optional<ScalarField> phase_pressure;
                if (!capillary_family)
                    phase_pressure.emplace(d->mesh, "phase_volume_trace_pressure");
                material_face_fraction[a] = std::make_unique<FaceField>(d->mesh, 0.0, "phase_material_face_fraction");
                FaceField material_volume_flux(d->mesh, 0.0, "phase_material_volume_flux");
                collective_detail::collective_local_validation(mesh, "Phase material EOS traces",
                    [&]
                    {
                        for (size_t c = 0; c < nc; ++c)
                        {
                            const LO cell = static_cast<LO>(c);
                            const auto& guess_phase = thermodynamic_guess.cells[c].phases[a];
                            const double pressure = thermodynamic_guess.thermodynamic_pressure +
                                                    thermodynamic_guess.cells[c].mechanical_pressure;
                            if (capillary_family)
                            {
                                // The converged positive QBMM block owns all donor stocks.
                                phase_trace.set_owned_value(
                                    cell, qbmm_capillary_detail::recover_donor_volume(
                                              trial.cells[c], a, guess_phase.temperature, pressure, d->options));
                                continue;
                            }
                            double temperature = guess_phase.temperature;
                            if (!(temperature > 0) && phase_mass(trial.cells[c].phases[a]) > 0)
                            {
                                auto arriving = trial.cells[c].phases[a];
                                arriving.absolute_pressure = pressure;
                                temperature = recover_phase_temperatures(std::vector{arriving},
                                    arriving.internal_energy, PhaseThermalMode::SeparatePhaseTemperatures)
                                                  .phases[0]
                                                  .temperature;
                            }
                            phase_trace.set_owned_value(cell, temperature);
                            phase_pressure->set_owned_value(cell, pressure);
                        }
                    });
                phase_trace.sync_ghosts();
                if (phase_pressure)
                    phase_pressure->sync_ghosts();
                collective_detail::collective_local_validation(mesh, "Canonical phase material-volume packets",
                    [&]
                    {
                        std::vector<double> x(ns);
                        const auto& species = d->eos[a]->catalog().species();
                        for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
                        {
                            const LO face = static_cast<LO>(f);
                            const bool wall = mesh.is_boundary_face(face);
                            if (wall && !ale)
                                continue;
                            const double phi = phase_flux[a]->local_value(face);
                            const LO owner = mesh.owner_cell(face);
                            // A moving wall retains its owner's fraction for the absolute pressure
                            // projection. The relative phase flux at that wall is already zero.
                            const LO donor =
                                wall || phi >= 0 ? owner : mesh.opposite_or_periodic_neighbor_cell(face, owner);
                            double fraction, volume_flux;
                            if (capillary_family)
                            {
                                const double volume = phase_trace.local_value(donor);
                                const double cell_volume = trial_volume(donor);
                                fraction = volume / cell_volume;
                                volume_flux = std::isnormal(fraction) ? phi * fraction : (phi * volume) / cell_volume;
                            }
                            else
                            {
                                double amount = 0;
                                NativeSum transported_mass_density;
                                for (size_t s = 0; s < ns; ++s)
                                {
                                    x[s] = species_donor_concentration(a, s, donor);
                                    amount += x[s];
                                    transported_mass_density += x[s] * species[s].molarMass;
                                }
                                if (amount == 0)
                                    continue;
                                if (!std::isfinite(amount))
                                {
                                    const double scale = *std::max_element(x.begin(), x.end());
                                    for (double& value : x)
                                        value /= scale;
                                    amount = std::accumulate(x.begin(), x.end(), 0.);
                                }
                                for (double& value : x)
                                    value /= amount;
                                const auto point = d->eos[a]->evaluate(
                                    phase_trace.local_value(donor), phase_pressure->local_value(donor), x);
                                const double mass_density = transported_mass_density.value();
                                fraction = mass_density / point.density;
                                // The direct flux can be representable when the fraction rounds to zero.
                                volume_flux =
                                    std::isnormal(fraction) ? phi * fraction : (phi * mass_density) / point.density;
                            }
                            check(std::isfinite(fraction) && fraction >= 0 && std::isfinite(volume_flux),
                                "Phase material-volume packet is not representable.");
                            material_face_fraction[a]->set_owned_value(face, fraction);
                            material_volume_flux.set_owned_value(face, volume_flux);
                            if (!std::isnormal(fraction) && volume_flux != 0)
                            {
                                auto& rates = small_fraction_volume_flux[a];
                                if (rates.empty())
                                    rates.resize(mesh.num_owned_faces());
                                rates[f] = volume_flux;
                            }
                            if (qbmm_bound)
                                qbmm_face_flux[a][f].material_volume_flux = volume_flux;
                        }
                    });
                material_face_fraction[a]->sync_ghosts();
                material_volume_flux.sync_ghosts();
                collective_detail::collective_local_validation(mesh, "Phase transport stock/material-volume support",
                    [&]
                    {
                        for (size_t c = 0; c < nc; ++c)
                        {
                            adv_volumes[c][a] = old_volumes[c][a] - dt * FVM::cell_flux_balance(mesh,
                                                                             material_volume_flux, static_cast<LO>(c));
                            if (capillary_family)
                                check(std::isfinite(adv_volumes[c][a]) && adv_volumes[c][a] >= 0,
                                    "Native capillary transport left an inadmissible work volume.");
                            const auto& transported = trial.cells[c].phases[a];
                            check(phase_mass(transported) > 0 ||
                                      (transported.internal_energy == 0 && adv_volumes[c][a] == 0),
                                "Locally empty phase has inconsistent canonical transport energy/volume packets.");
                        }
                    });
            }
            caloric_transport_magnitude = d->sum(local_caloric_transport);
            energy_transport_operand_magnitude = d->sum(local_energy_transport);
            stage.corrector = static_cast<size_t>(iteration);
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
                    last_phase_transport.assign(mesh.num_owned_faces(), {});
                    for (size_t f = 0; f < last_phase_transport.size(); ++f)
                    {
                        const LO face = static_cast<LO>(f);
                        auto& packet = last_phase_transport[f];
                        packet.carrier_volume_flux = d->trial_flux.local_value(face);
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
                                packet.eqmom_flux[a] = std::move(eqmom_faces[a][f]);
                                packet.material_fraction[a] = packet.eqmom_flux[a]->theta;
                                continue;
                            }
                            if (!qbmm_families.empty() && qbmm_families[a])
                                packet.qbmm_flux[a] = qbmm_face_flux[a][f];
                            if (explicit_family && qbmm_families[a])
                            {
                                check(packet.qbmm_flux[a]->kinetic.has_value(),
                                    "Explicit QBMM requires a directional packet on each owned face.");
                                packet.material_fraction[a] = packet.qbmm_flux[a]->kinetic->theta;
                                // Explicit-family transfers are represented by their directional packets.
                                continue;
                            }
                            packet.relative_phase_volume_flux[a] = phase_flux[a]->local_value(face);
                            packet.phase_volume_flux[a] =
                                packet.relative_phase_volume_flux[a] + packet.mesh_volume_flux;
                            packet.material_fraction[a] = material_face_fraction[a]->local_value(face);
                            check(std::isfinite(packet.phase_volume_flux[a]) &&
                                      std::isfinite(packet.material_fraction[a]) && packet.material_fraction[a] >= 0,
                                "Invalid exact phase-face transport receipt.");
                        }
                    }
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
                            inventory.advected_material_volume = adv_volumes[c][a];
                            inventory.population_number = trial.cells[c].phase_numbers[a];
                            if (!qbmm_families.empty())
                                inventory.qbmm_shape = trial.cells[c].qbmm_shape[a];
                            if (has_eqmom)
                                inventory.eqmom_shape = trial.cells[c].eqmom_shape[a];
                        }
                    }
                });
            if (provider)
            {
                SourceStageResult evaluated;
                std::exception_ptr callback_error;
                try
                {
                    evaluated = provider->evaluate(SourceStageContext{
                        last_transport, thermodynamic_guess, mesh, conditioned_temperature_resolution});
                }
                catch (...)
                {
                    callback_error = std::current_exception();
                }
                collective_detail::collective_local_validation(mesh, "Source-stage returned packets",
                    [&]
                    {
                        if (callback_error)
                            std::rethrow_exception(callback_error);
                        source_stage_detail::validate_packets(evaluated.sources, nc, np, ns);
                        source_stage_detail::validate_events(evaluated.gross_events, nc);
                        check(evaluated.fourier_gross_resolution.empty() ||
                                  (controller && controller->reacting_source_authority),
                            "Fourier gross resolution requires the private reacting-controller lease.");
                        source_stage_detail::validate_fourier_resolution(
                            evaluated.fourier_gross_resolution, evaluated.gross_events);
                        check(evaluated.fourier_thermal_stages.empty() ||
                                  (controller && controller->reacting_source_authority),
                            "Fourier thermal stages require the private reacting-controller lease.");
                        source_stage_detail::validate_number_packets(evaluated.sources, nc, d->options.phase_roles);
                        if (evaluated.eqmom_sources)
                        {
                            check(has_eqmom && controller && controller->reacting_source_authority,
                                "Sectional EQMOM replay receipts require the reacting source controller.");
                            eqmom_native_detail::validate_sources(
                                d->options, last_transport, evaluated.sources, *evaluated.eqmom_sources);
                        }
                        qbmm_detail::validate_sources(d->options, evaluated.sources, coherent_qbmm);
                        if (coherent_qbmm)
                            qbmm_detail::validate_source_receipts(d->options, last_transport, evaluated);
                        else
                            check(
                                evaluated.qbmm_cells.empty(), "QBMM source receipts require the coherent controller.");
                    });
                collective_detail::require_uniform_value(
                    mesh, int(bool(evaluated.eqmom_sources)), "Sectional EQMOM source receipt presence");
                check(!eqmom_source_channel || *eqmom_source_channel == bool(evaluated.eqmom_sources),
                    "Sectional EQMOM source ownership changed within one preview.");
                eqmom_source_channel = bool(evaluated.eqmom_sources);
                eqmom_sources = std::move(evaluated.eqmom_sources);
                collective_detail::require_uniform_value(
                    mesh, int(bool(evaluated.thermal_receipt)), "Conditioned thermal batch presence");
                std::string thermal_signature;
                collective_detail::collective_local_validation(mesh, "Conditioned thermal source receipt",
                    [&]
                    {
                        check(!conditioned_channel || *conditioned_channel == bool(evaluated.thermal_receipt),
                            "Source changed conditioned thermal ownership within one preview.");
                        if (evaluated.thermal_receipt)
                        {
                            check(!thermal_batch || thermal_batch->configuration.get() ==
                                                        evaluated.thermal_receipt->configuration.get(),
                                "Conditioned source replaced its configured law object within one preview.");
                            conditioned_thermal_detail::validate_batch(*evaluated.thermal_receipt,
                                SourceStageContext{last_transport, thermodynamic_guess, mesh}, evaluated.sources,
                                d->options, evaluated.qbmm_cells, eqmom_sources.get());
                            thermal_signature =
                                conditioned_thermal_detail::signature(*evaluated.thermal_receipt->configuration);
                            check(thermal_signature.size() <= size_t(std::numeric_limits<int>::max()),
                                "Conditioned law schema is too large.");
                            check(!conditioned_signature || *conditioned_signature == thermal_signature,
                                "Conditioned law/slot metadata changed within one preview.");
                            last_thermal_evaluations.resize(nc);
                        }
                    });
                if (evaluated.thermal_receipt)
                {
                    collective_detail::require_uniform_value(
                        mesh, thermal_signature.size(), "Conditioned law signature length");
                    std::string rank_zero_signature;
                    collective_detail::collective_local_validation(
                        mesh, "Conditioned law signature buffer", [&] { rank_zero_signature = thermal_signature; });
                    Teuchos::broadcast(*mesh.owned_cell_map()->getComm(), 0,
                        static_cast<int>(rank_zero_signature.size()), rank_zero_signature.data());
                    collective_detail::collective_local_validation(mesh, "Conditioned law signature equality",
                        [&]
                        {
                            check(rank_zero_signature == thermal_signature,
                                "Conditioned configured laws/slots differ across ranks.");
                            conditioned_signature = thermal_signature;
                        });
                }
                conditioned_channel = bool(evaluated.thermal_receipt);
                thermal_batch = std::move(evaluated.thermal_receipt);
                int local_events = !evaluated.gross_events.empty(), global_events = 0;
                Teuchos::reduceAll(
                    *mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_events, &global_events);
                size_t qbmm_event_width = 0;
                if (coherent_qbmm)
                {
                    const size_t local_width = local_events ? evaluated.gross_events.front().size() : 0;
                    Teuchos::reduceAll(
                        *mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_width, &qbmm_event_width);
                }
                collective_detail::collective_local_validation(mesh, "Source-stage event schema",
                    [&]
                    {
                        check(!global_events || evaluated.gross_events.size() == nc,
                            "Enabled gross-event channel requires one event vector per owned cell.");
                        check(!event_channel || *event_channel == bool(global_events),
                            "Source stage changed its gross-event channel between correctors.");
                        if (coherent_qbmm)
                            for (const auto& row : evaluated.gross_events)
                                check(row.size() == qbmm_event_width, "QBMM gross-event schema differs across owners.");
                        if (!evaluated.gross_channel_metadata.empty())
                            for (const auto& row : evaluated.gross_events)
                                check(row.size() == evaluated.gross_channel_metadata.size(),
                                    "Gross-event diagnostic metadata does not match the channel layout.");
                        for (const auto& channel : evaluated.gross_channel_metadata)
                        {
                            check((channel.stage >= GrossResidualStage::Provider &&
                                      channel.stage <= GrossResidualStage::QbmmPopulation) ||
                                      (eqmom_sources && channel.stage == GrossResidualStage::EqmomPopulation),
                                "Gross-event diagnostic metadata has an invalid stage.");
                            check(!channel.direction || (*channel.direction >= -1 && *channel.direction <= 1),
                                "Gross-event diagnostic metadata has an invalid direction.");
                        }
                        if (previous_transport)
                        {
                            source_stage_detail::validate_event_shape(evaluated.gross_events, previous_events);
                            check(evaluated.gross_channel_metadata == previous_gross_metadata,
                                "Gross-event diagnostic metadata changed between correctors.");
                        }
                    });
                event_channel = bool(global_events);
                sources = std::move(evaluated.sources);
                gross_events = std::move(evaluated.gross_events);
                fourier_thermal_stages = std::move(evaluated.fourier_thermal_stages);
                source_stage_detail::GrossComparison comparison;
                comparison.residual = global_events ? std::numeric_limits<double>::infinity() : 0;
                double source_residual = std::numeric_limits<double>::infinity();
                double transport_residual = std::numeric_limits<double>::infinity();
                double shape_residual = coherent_qbmm ? std::numeric_limits<double>::infinity() : 0;
                if (previous_transport)
                {
                    collective_detail::collective_local_validation(mesh, "Source/transport convergence",
                        [&]
                        {
                            comparison = source_stage_detail::event_error(gross_events, previous_events,
                                source_options.source_relative_tolerance, evaluated.fourier_gross_resolution,
                                previous_fourier_resolution, mesh, evaluated.gross_channel_metadata);
                            source_residual = source_stage_detail::source_error(sources, previous_sources,
                                last_transport, thermodynamic_guess, accepted, source_options, new_caloric_scales,
                                old_caloric_scales);
                            transport_residual =
                                source_stage_detail::transport_error(last_transport, *previous_transport,
                                    thermodynamic_guess, accepted, d->options, new_caloric_scales, old_caloric_scales);
                            if (coherent_qbmm)
                                shape_residual = source_stage_detail::shape_source_error(sources, previous_sources,
                                    evaluated.qbmm_cells, qbmm_cells, last_transport,
                                    source_options.source_relative_tolerance);
                        });
                }
                qbmm_cells = std::move(evaluated.qbmm_cells);
                result.source_evaluations = iteration + 1;
                const std::array local_event_comparison{comparison.residual, comparison.fourier_uncertainty};
                std::array<double, 2> global_event_comparison;
                const auto comm = mesh.owned_cell_map()->getComm();
                Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, int(local_event_comparison.size()),
                    local_event_comparison.data(), global_event_comparison.data());
                result.maximum_event_residual = global_event_comparison[0];
                if (previous_transport)
                    result.maximum_fourier_gross_comparison_uncertainty_j = global_event_comparison[1];
                auto winner = global_events && previous_transport
                                  ? select_gross_residual_winner(
                                        *comm, comparison.winner, comparison.residual, result.maximum_event_residual)
                                  : std::nullopt;
                result.maximum_source_residual = d->maximum(source_residual);
                result.maximum_transport_residual = d->maximum(transport_residual);
                if (coherent_qbmm)
                    result.maximum_shape_source_residual = d->maximum(shape_residual);
                collective_detail::collective_local_validation(mesh, "Retained source corrector receipt",
                    [&]
                    {
                        previous_transport = last_transport;
                        previous_sources = sources;
                        previous_events = gross_events;
                        previous_fourier_resolution = std::move(evaluated.fourier_gross_resolution);
                        previous_gross_metadata = std::move(evaluated.gross_channel_metadata);
                        gross_residual_evaluations.push_back(
                            {result.source_evaluations, result.maximum_event_residual, 0, std::move(winner)});
                    });
            }
            collective_detail::collective_local_validation(mesh, "Low-Mach integrated local sources",
                [&]
                {
                    for (size_t c = 0; c < nc; ++c)
                        for (size_t a = 0; a < np; ++a)
                        {
                            const bool qbmm_bound = !qbmm_families.empty() && qbmm_families[a];
                            const bool sectional = eqmom_native_detail::bound(d->options, a);
                            auto& cell = trial.cells[c];
                            auto& phase = cell.phases[a];
                            const bool material_plan_owns_stock =
                                eqmom_sources || ((d->options.qbmm_bulk_gas_pool || capillary) && thermal_batch);
                            if (coherent_qbmm && qbmm_bound)
                            {
                                const auto& endpoint = *qbmm_cells[c][a];
                                phase.moles = endpoint.final_moles;
                                cell.phase_numbers[a] = endpoint.final_count;
                                cell.qbmm_shape[a] = endpoint.final_shape;
                            }
                            if (eqmom_sources)
                            {
                                phase.moles = eqmom_sources->final_moles[c][a];
                                if (sectional)
                                {
                                    if (const auto& receipt = eqmom_sources->cells[c][a])
                                    {
                                        cell.eqmom_shape[a] = receipt->successor.population.shape;
                                        cell.phase_numbers[a] = receipt->successor.population.number;
                                    }
                                }
                            }
                            else if (!(coherent_qbmm && qbmm_bound) && material_plan_owns_stock)
                                phase.moles = thermal_batch->cells[c].final_moles[a];
                            for (size_t s = 0; s < ns; ++s)
                            {
                                if (!qbmm_bound && !material_plan_owns_stock && !sources.empty() &&
                                    !sources[c].species_moles.empty())
                                {
                                    check(!sectional || sources[c].species_moles[a][s] == 0.,
                                        "Sectional phase material changes require constructive source receipts.");
                                    phase.moles[s] += sources[c].species_moles[a][s];
                                }
                                check(std::isfinite(phase.moles[s]) && phase.moles[s] >= 0,
                                    "Low-Mach source/transport overdraws phase species.");
                            }
                            if (!qbmm_bound && !sources.empty() && !sources[c].population_number_changes.empty() &&
                                cell.phase_numbers[a])
                            {
                                check(!sectional || eqmom_sources || sources[c].population_number_changes[a] == 0.,
                                    "Sectional population changes require constructive source receipts.");
                                if (!sectional)
                                    *cell.phase_numbers[a] += sources[c].population_number_changes[a];
                            }
                            if (!sources.empty() && !sources[c].internal_energy.empty())
                                phase.internal_energy += sources[c].internal_energy[a];
                        }
                });
            collective_detail::collective_local_validation(mesh, "Joint phase mole/number source admissibility",
                [&]
                {
                    for (const auto& cell : trial.cells)
                        source_stage_detail::validate_phase_numbers(cell, d->options.phase_roles);
                    if (coherent_qbmm)
                        qbmm_detail::validate_state(d->options, trial);
                });
            if (vessel_thermal)
            {
                vessel_thermal->evaluate_trial_flux(
                    d->mesh, d->options, thermodynamic_guess, trial, adv_volumes, wall_energy);
                collective_detail::collective_local_validation(mesh, "Apply vessel thermal boundary heat",
                    [&]
                    {
                        for (size_t c = 0; c < nc; ++c)
                            if (wall_energy[c] != 0.0)
                            {
                                trial.cells[c].phases[*wall_recipient].internal_energy += wall_energy[c];
                                caloric_energy_target[c][*wall_recipient] += wall_energy[c];
                            }
                    });
            }
            if (d->turbulence)
            {
                d->turbulence->prepare_turbulent_fourier(d->options, thermodynamic_guess, trial, dt, turb_energy,
                    turb_recipient, turb_fourier_stage, turb_fourier_exchange_j);
                collective_detail::collective_local_validation(mesh, "Apply turbulent Fourier interior heat",
                    [&]
                    {
                        for (size_t c = 0; c < nc; ++c)
                            if (turb_energy[c] != 0.0)
                            {
                                trial.cells[c].phases[turb_recipient[c]].internal_energy += turb_energy[c];
                                caloric_energy_target[c][turb_recipient[c]] += turb_energy[c];
                            }
                    });
            }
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
                .has_fourier_stages = !fourier_thermal_stages.empty(),
                .adv_volumes = adv_volumes,
                .caloric_energy_target = caloric_energy_target,
                .conditioned_temperature_resolution = conditioned_temperature_resolution,
                .capillary_seeds = capillary_seeds};
            closure.solve(thermodynamic_guess.thermodynamic_pressure);
            auto& thermal = closure.thermal;
            const double p0 = trial.thermodynamic_pressure;
            const double vented_volume_ratio = closure.vented_volume_ratio;
            std::vector<double> target(nc), volume_susceptibility(nc);
            FaceField material_pressure_rate(
                d->mesh, 0.0, anchored_transport ? "explicit_anchored_material_rate" : "phase_slip_material_volume");
            FaceField carrier_fraction(d->mesh, 0.0, "phase_upwind_carrier_fraction");
            std::optional<FaceField> bidirectional;
            if (directional_momentum)
                bidirectional.emplace(d->mesh, 0.0, "opposing_carrier_mass_rates");
            std::array<std::unique_ptr<FaceField>, 3> drift_momentum;
            for (auto& field : drift_momentum)
                field = std::make_unique<FaceField>(d->mesh, 0.0, "phase_slip_momentum_flux");
            const bool qbmm_enabled = !qbmm_families.empty();
            collective_detail::collective_local_validation(mesh, "Phase mass/material momentum packets",
                [&]
                {
                    for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
                    {
                        const LO face = static_cast<LO>(f);
                        if (mesh.is_boundary_face(face) && !ale)
                        {
                            d->mass_flux.set_owned_value(face, 0);
                            continue;
                        }
                        const LO owner = mesh.owner_cell(face),
                                 neighbor = mesh.is_boundary_face(face)
                                                ? owner
                                                : mesh.opposite_or_periodic_neighbor_cell(face, owner);
                        auto& receipt = last_phase_transport[f];
                        NativeSum slip, theta, material_volume, pressure_rounding, forward_mass, backward_mass;
                        NativeSum net_mass;
                        std::array<NativeSum, 3> drift_momentum_sum;
                        const double relative_carrier =
                            d->trial_flux.local_value(face) - (ale ? ale->face_mesh_fluxes()[f] : 0.);
                        const double duration = anchored_transport ? dt : 1.;
                        if (explicit_family)
                        {
                            // Combine all phase contributions in integrated units before forming rates.
                            const auto& packet = explicit_faces[f];
                            theta += packet.theta;
                            slip += packet.slip;
                            material_volume += packet.material_volume;
                            net_mass += packet.net_mass;
                            forward_mass += packet.forward_mass;
                            backward_mass += -packet.backward_mass;
                            for (size_t axis = 0; axis < 3; ++axis)
                                drift_momentum_sum[axis] += packet.drift[axis];
                        }
                        for (size_t a = 0; a < np; ++a)
                        {
                            if (eqmom_native_detail::bound(d->options, a))
                            {
                                const auto& family = *receipt.eqmom_flux[a];
                                const double scale = duration / dt;
                                add_product(net_mass, scale, family.forward.mass_kg);
                                add_product(net_mass, -scale, family.backward.mass_kg);
                                add_product(forward_mass, scale, family.forward.mass_kg);
                                add_product(backward_mass, -scale, family.backward.mass_kg);
                                add_product(theta, duration, family.theta);
                                add_product(slip, duration, family.slip_volume_flux);
                                add_product(pressure_rounding, duration, family.pressure_rounding_flux);
                                add_product(material_volume, duration, family.material_volume_flux);
                                for (size_t axis = 0; axis < 3; ++axis)
                                {
                                    add_product(drift_momentum_sum[axis], scale, family.forward.drift_momentum[axis]);
                                    add_product(drift_momentum_sum[axis], -scale, family.backward.drift_momentum[axis]);
                                }
                                continue;
                            }
                            auto* packet = qbmm_enabled && receipt.qbmm_flux[a] ? &*receipt.qbmm_flux[a] : nullptr;
                            if (packet && packet->kinetic)
                                continue; // The integrated explicit sums retain all bound families before rounding.
                            const double phi = phase_flux[a]->local_value(face);
                            const LO donor = phi >= 0 ? owner : neighbor;
                            const auto donor_drift = drift[a]->local_value(donor);
                            const auto& species = d->eos[a]->catalog().species();
                            NativeSum phase_mass;
                            if (packet)
                            {
                                for (size_t s = 0; s < ns; ++s)
                                    phase_mass += packet->species_molar_flux[s] * species[s].molarMass;
                                packet->derived_mass_flux = phase_mass.value();
                                if (anchored_transport && !explicit_family)
                                {
                                    phase_mass = {};
                                    add_product(phase_mass, packet->derived_mass_flux, duration);
                                }
                                check(std::isfinite(packet->derived_mass_flux),
                                    "QBMM derived physical face packet overflow.");
                            }
                            else if (phi != 0)
                            {
                                NativeSum mass_density;
                                for (size_t s = 0; s < ns; ++s)
                                    mass_density += species_donor_concentration(a, s, donor) * species[s].molarMass;
                                phase_mass += (phi * duration) * mass_density.value();
                            }

                            // Sum signed mass independently of the two published directional rates.
                            net_mass.append(phase_mass);
                            (phi >= 0 ? forward_mass : backward_mass).append(phase_mass);
                            if (donor_drift != Vector{})
                            {
                                const double mass = phase_mass.value();
                                for (size_t axis = 0; axis < 3; ++axis)
                                {
                                    const double drift_component = donor_drift.component(axis);
                                    if (drift_component == 0)
                                        continue;
                                    const double momentum = mass * drift_component;
                                    add_product(drift_momentum_sum[axis], mass, drift_component);
                                    if (packet)
                                    {
                                        auto& component = packet->derived_drift_momentum_flux.component(axis);
                                        component = momentum / duration;
                                        check(std::isfinite(component),
                                            "QBMM drift momentum packet is not representable.");
                                    }
                                }
                            }
                            const double phase_fraction = material_face_fraction[a]->local_value(face);
                            theta += phase_fraction * duration;
                            const double phase_slip = phi - relative_carrier;
                            if (anchored_transport)
                                slip += phase_slip * phase_fraction * duration;
                            else
                                add_product(slip, phase_slip, phase_fraction);
                            double direct;
                            if (std::isnormal(phase_fraction))
                                direct = phi * phase_fraction;
                            else
                            {
                                const auto& rates = small_fraction_volume_flux[a];
                                direct = rates.empty() ? 0. : rates[f];
                                if (!anchored_transport)
                                {
                                    pressure_rounding += fused(-phi, phase_fraction, direct);
                                }
                            }
                            material_volume += direct * duration;
                        }
                        const auto rate = [duration](const NativeSum& amount) { return amount.value() / duration; };
                        const double mass_flux = rate(net_mass);
                        receipt.theta = rate(theta);
                        receipt.slip_volume_flux = rate(slip);
                        receipt.material_volume_flux = rate(material_volume);
                        receipt.forward_mass_flux = rate(forward_mass);
                        receipt.backward_mass_flux = 0. - rate(backward_mass);
                        if (bidirectional)
                        {
                            receipt.symmetric_mass_flux =
                                std::min(receipt.forward_mass_flux, receipt.backward_mass_flux);
                            check(std::isfinite(receipt.forward_mass_flux) &&
                                      std::isfinite(receipt.backward_mass_flux) && receipt.symmetric_mass_flux >= 0,
                                "Directional carrier mass rates must be finite nonnegative magnitudes.");
                            bidirectional->set_owned_value(face, receipt.symmetric_mass_flux);
                        }
                        Vector drift_flux{};
                        for (size_t axis = 0; axis < 3; ++axis)
                            drift_flux.component(axis) = rate(drift_momentum_sum[axis]);
                        double pressure_input;
                        if (anchored_transport)
                        {
                            // Pressure uses the directly accumulated material flux at this corrector's
                            // frozen carrier flux. S remains the physical slip term, even near a kink.
                            NativeSum representation;
                            representation += receipt.material_volume_flux;
                            add_product(representation, -receipt.theta, relative_carrier);
                            representation += -receipt.slip_volume_flux;
                            receipt.pressure_rounding_flux = representation.value();
                            pressure_input = receipt.material_volume_flux;
                        }
                        else
                        {
                            receipt.pressure_rounding_flux = pressure_rounding.value();
                            slip.append(pressure_rounding);
                            pressure_input = slip.value();
                        }
                        check(std::isfinite(mass_flux) && std::isfinite(pressure_input) &&
                                  std::isfinite(receipt.theta) && std::isfinite(receipt.slip_volume_flux) &&
                                  std::isfinite(receipt.pressure_rounding_flux) &&
                                  std::isfinite(receipt.material_volume_flux) && receipt.theta >= 0,
                            "Phase mass/material flux packet overflow.");
                        // Cap material leaves with the frozen donor momentum, assembled below as an impulse.
                        d->mass_flux.set_owned_value(face, vented && vented->cap(face) ? 0. : mass_flux);
                        receipt.momentum_mass_flux = mass_flux;
                        material_pressure_rate.set_owned_value(face, pressure_input);
                        carrier_fraction.set_owned_value(face, receipt.theta);
                        for (size_t component = 0; component < 3; ++component)
                        {
                            check(std::isfinite(drift_flux.component(component)),
                                "Phase physical drift-momentum flux overflow.");
                            drift_momentum[component]->set_owned_value(
                                face, vented && vented->cap(face) ? 0. : drift_flux.component(component));
                        }
                        receipt.drift_momentum_flux = drift_flux;
                    }
                });
            d->mass_flux.sync_ghosts();
            if (bidirectional)
                bidirectional->sync_ghosts();
            material_pressure_rate.sync_ghosts();
            carrier_fraction.sync_ghosts();
            for (auto& field : drift_momentum)
                field->sync_ghosts();
            FaceField theta_mesh_correction(d->mesh, 0., "theta_dependent_mesh_volume_correction");
            if (ale && !anchored_transport)
            {
                for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
                    theta_mesh_correction.set_owned_value(static_cast<LO>(f),
                        carrier_fraction.local_value(static_cast<LO>(f)) * ale->face_mesh_fluxes()[f]);
                theta_mesh_correction.sync_ghosts();
            }
            double occupancy = 0, local_work = 0, local_roundoff = 0, local_work_magnitude = 0,
                   local_pressure_operands = 0, local_raw_roundoff = 0;
            double compatible_occupancy = 0.;
            NativeSum local_liquid_volume, local_gas_volume;
            NativeSum local_eqmom_reservoir_energy;
            collective_detail::collective_local_validation(mesh, "Low-Mach EOS transport candidate",
                [&]
                {
                    for (size_t c = 0; c < nc; ++c)
                    {
                        const LO cell = static_cast<LO>(c);
                        const double volume = trial_volume(cell);
                        trial.cells[c] = thermal[c].cell;
                        if (capillary || sectional_thermal)
                            new_caloric_scales[c] = std::move(thermal[c].caloric_scales);
                        if (sectional_thermal)
                        {
                            last_eqmom_source_energy[c] = std::move(thermal[c].sectional_source_energy);
                            local_eqmom_reservoir_energy += thermal[c].sectional_reservoir_energy;
                        }
                        if (thermal_batch)
                        {
                            check(thermal[c].conditioned.has_value(), "Missing final conditioned caloric evaluation.");
                            last_thermal_evaluations[c] = *thermal[c].conditioned;
                            local_raw_roundoff += thermal[c].conditioned->raw_channel_roundoff_bound;
                        }
                        const double advected_volume =
                            std::accumulate(adv_volumes[c].begin(), adv_volumes[c].end(), 0.0);
                        volume_susceptibility[c] = -thermal[c].derivative;
                        check(std::isfinite(volume_susceptibility[c]) && volume_susceptibility[c] >= 0,
                            "Low-Mach local EOS volume susceptibility is not stable and nonnegative.");
                        target[c] = (thermal[c].volume - advected_volume) / dt;
                        if (ale)
                        {
                            const double old_material =
                                std::accumulate(old_volumes[c].begin(), old_volumes[c].end(), 0.);
                            // Wadv = Wold - dt*div(J0) uses relative material flux. At
                            // the anchor, target - div(J0) is (Wfinal - Vnew)/dt.
                            const double storage = (old_material - volume) / dt;
                            if (anchored_transport)
                                target[c] += storage;
                            else
                                target[c] += storage + FVM::cell_flux_balance(mesh, theta_mesh_correction, cell);
                        }
                        occupancy = std::max(occupancy, std::abs(thermal[c].volume - volume) / volume);
                        if (vented)
                        {
                            compatible_occupancy = std::max(compatible_occupancy,
                                std::abs(std::fma(-vented_volume_ratio, volume, thermal[c].volume)) / volume);
                            for (size_t a = 0; a < np; ++a)
                                (d->options.phase_roles[a].role == PhaseRole::BulkLiquid ? local_liquid_volume
                                                                                         : local_gas_volume) +=
                                    thermal[c].volumes[a];
                        }
                        local_work += thermal[c].work;
                        local_work_magnitude += thermal[c].work_magnitude;
                        local_pressure_operands += thermal[c].pressure_operands;
                        local_roundoff += thermal[c].roundoff;
                        double mass = 0;
                        for (const auto& phase : trial.cells[c].phases)
                            mass += phase_mass(phase);
                        d->rho.set_owned_value(cell, mass / volume);
                        eqmom_native_detail::recover_drift(d->options, trial.cells[c], volume);
                        if (kinetic)
                            qbmm_native_law_detail::evaluate_kinetic_closure(d->options, mesh, trial.cells[c], volume,
                                thermal[c].volumes, qbmm_native_law_detail::kinetic_location(mesh, cell));
                        qbmm_native_law_detail::validate_transport_gates(
                            d->options, trial.cells[c], last_transport.new_control_volumes[c], dt, thermal[c].volumes);
                    }
                });
            // All ranks finish checking the recovered state before any rank calls the viscosity law.
            collective_detail::collective_local_validation(mesh, "Low-Mach viscosity evaluation",
                [&]
                {
                    for (size_t c = 0; c < nc; ++c)
                    {
                        const LO cell = static_cast<LO>(c);
                        const double mol_mu = effective_mixture_viscosity(d->options, trial.cells[c].phases,
                            thermal[c].volumes, ale && !physical_walls, thermal[c].viscosities);
                        if (d->turbulence)
                        {
                            last_trial_volumes[c] = thermal[c].volumes;
                            last_trial_molecular_mu[c] = mol_mu;
                        }
                        else
                        {
                            d->mu.set_owned_value(cell, mol_mu);
                        }
                    }
                });
            d->rho.sync_ghosts();
            if (d->turbulence)
            {
                d->turbulence->update_lagged_properties(
                    d->options, trial, last_trial_volumes, d->rho, last_trial_molecular_mu, d->old_u, ale, d->mu);
                Vector reyn_imp_unused{};
                double reyn_scale_unused = 0.0;
                d->turbulence->update_reynolds_stress(
                    d->options, d->rho, vented, ale, reyn_imp_unused, reyn_scale_unused);
            }
            else
            {
                d->mu.sync_ghosts();
            }
            if (vented)
            {
                auto& surface = *result.vented_surface;
                surface.liquid_volume_m3 = d->sum(local_liquid_volume.value());
                surface.gas_volume_m3 = d->sum(local_gas_volume.value());
                surface.top_pressure_residual_pa = std::abs(vented_detail::top_pressure_offset(
                    mesh, *vented, d->rho, d->mechanical_pressure, force.value_or(Vector{})));
            }
            result.pressure_work = d->sum(local_work);
            if (sectional_thermal)
                result.eqmom_reservoir_energy = d->sum(local_eqmom_reservoir_energy.value());
            phase_work_magnitude = d->sum(local_work_magnitude);
            pressure_operand_magnitude = d->sum(local_pressure_operands);
            result.empty_phase_energy_roundoff = d->sum(local_roundoff);
            result.conditioned_raw_energy_roundoff_bound = d->sum(local_raw_roundoff);
            const bool body_forced =
                balanced_forcing || forced_planar || (force && (force->x != 0 || force->y != 0 || force->z != 0));
            // Use the same hydrostatic residual at cells and faces whenever the body impulse is split.
            const bool reconstruct_residual = balanced_forcing;
            using CellPressureGradient = LowMachPressureEquation::CellPressureGradient;
            const auto cell_gradient =
                body_forced ? CellPressureGradient::Interior : CellPressureGradient::HomogeneousNeumann;
            if (rounded_hydrostatic_rest)
            {
                int local_rest = 1;
                collective_detail::collective_local_validation(mesh, "Hydrostatic state at stored pressure precision",
                    [&]
                    {
                        for (size_t c = 0; c < nc; ++c)
                        {
                            const auto& old = accepted.cells[c];
                            const auto& current = trial.cells[c];
                            const double pi = d->mechanical_pressure.owned_value(static_cast<LO>(c));
                            // Independently retained finer mechanical pressure remains authoritative.
                            if ((p0 + pi) - p0 != pi || !stationary_phase_velocities(old) ||
                                !stationary_phase_velocities(current) || target[c] != 0. ||
                                sources.at(c).impulse_parts.value().other != Vector{} ||
                                (d->turbulence && d->turbulence->reynolds_stress_force(static_cast<LO>(c)) != Vector{}))
                            {
                                local_rest = 0;
                                return;
                            }
                            for (size_t a = 0; a < np; ++a)
                                if (old.phases[a].moles != current.phases[a].moles ||
                                    old.phases[a].internal_energy != current.phases[a].internal_energy ||
                                    old.phases[a].absolute_pressure != current.phases[a].absolute_pressure)
                                {
                                    local_rest = 0;
                                    return;
                                }
                        }
                        for (const auto face : d->trial_flux.owned_face_ids())
                        {
                            const auto& receipt = last_phase_transport[d->trial_flux.owned_row(face)];
                            if (d->trial_flux.owned_value(face) != 0. || receipt.forward_mass_flux != 0. ||
                                receipt.backward_mass_flux != 0.)
                            {
                                local_rest = 0;
                                return;
                            }
                        }
                    });
                int global_rest = 0;
                Teuchos::reduceAll(
                    *mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MIN, 1, &local_rest, &global_rest);
                // After any resolved drive, the ordinary stencil applies on every face for the rest of this step.
                rounded_hydrostatic_rest =
                    global_rest && column_at_stored_pressure(mesh, *column_axis, force->component(*column_axis), p0,
                                       d->rho, d->mechanical_pressure);
            }
            if (rounded_hydrostatic_rest)
                d->pressure_gradient.owned_data().putScalar(0.);
            else if (body_forced)
                d->balanced_pressure_gradient(*force, reconstruct_residual);
            else
                FVM::cell_gradient(d->mechanical_pressure, BoundaryConditionMap{}, d->pressure_gradient,
                    d->gradient_cache, FVM::CellGradientScheme::LeastSquares);
            d->pressure_gradient.sync_ghosts();
            const auto* wall_molecular_mu =
                wall_momentum && d->turbulence ? d->turbulence->resolved_wall_molecular_viscosity() : nullptr;
            if (wall_momentum)
                wall_momentum->prepare_cross_stress(d->u, d->mu, d->gradient_cache, wall_molecular_mu);
            const auto momentum_force = [&](LO cell)
            {
                std::array<NativeSum, 3> impulse;
                for (size_t a = 0; a < np; ++a)
                {
                    const auto old_drift =
                        stored_drift_momentum(accepted.cells[cell], a, phase_mass(accepted.cells[cell].phases[a]));
                    const auto new_drift =
                        stored_drift_momentum(trial.cells[cell], a, phase_mass(trial.cells[cell].phases[a]));
                    for (size_t axis = 0; axis < impulse.size(); ++axis)
                    {
                        impulse[axis] += old_drift.component(axis);
                        impulse[axis] += -new_drift.component(axis);
                    }
                }
                if (wall_momentum)
                {
                    const auto cross_force = wall_momentum->cross_force(cell);
                    for (size_t axis = 0; axis < impulse.size(); ++axis)
                        add_product(impulse[axis], cross_force.component(axis), dt);
                }
                if (vented && vented->escape_eqmom)
                    for (const auto face : mesh.faces(cell))
                        if (vented->cap(face))
                            vented_detail::add_escape_impulse(last_phase_transport[face], impulse);
                const double volume = trial_volume(cell);
                const double storage = volume * dt;
                if (d->turbulence)
                {
                    const auto reynolds_force = d->turbulence->reynolds_stress_force(cell);
                    for (size_t axis = 0; axis < impulse.size(); ++axis)
                        add_product(impulse[axis], reynolds_force.component(axis), storage);
                }
                Vector force_density{};
                for (size_t axis = 0; axis < impulse.size(); ++axis)
                {
                    // In the balanced form the local hydrostatic pressure cancels the booked body
                    // impulse exactly. Keep the other sources even if their sum with gravity rounded them away.
                    if (reconstruct_residual)
                        impulse[axis] += sources.at(cell).impulse_parts.value().other.component(axis);
                    else if (!sources.empty())
                        impulse[axis] += sources[cell].momentum.component(axis);
                    const double gradient = d->pressure_gradient.local_value(cell).component(axis);
                    add_product(impulse[axis], -gradient, storage);
                    for (const auto face : mesh.faces(cell))
                        add_product(impulse[axis], drift_momentum[axis]->local_value(face),
                            mesh.owner_cell(face) == cell ? -dt : dt);
                    force_density.component(axis) = impulse[axis].value() / storage;
                }
                return force_density;
            };
            result.momentum_linear = d->momentum_driver.advance_with_boundary_viscosity(d->momentum,
                {.old_velocity = d->old_u,
                    .old_density = d->old_rho,
                    .density = d->rho,
                    .mass_flux = d->mass_flux,
                    .dynamic_viscosity = d->mu,
                    .time_step = dt,
                    .force = momentum_force,
                    .boundary = wall_momentum ? wall_momentum->boundary() : decltype(d->momentum)::boundary_type{},
                    .boundary_value =
                        wall_momentum ? wall_momentum->boundary_value() : decltype(d->momentum)::boundary_value_type{},
                    // The physical path certifies orthogonality. Avoid adding even roundoff-sized
                    // implicit non-orthogonal stencil entries to the two-point wall operator.
                    .treatment =
                        physical_walls ? FVM::NonOrthogonalTreatment::Explicit : FVM::NonOrthogonalTreatment::Implicit,
                    .ale = ale,
                    .bidirectional_mass_flux = bidirectional ? &*bidirectional : nullptr},
                d->u, d->options.linear, wall_molecular_mu);
            if (wall_momentum)
                wall_ledger = wall_momentum->wall_ledger(d->u, d->mu, dt, wall_molecular_mu);
            if (directional_momentum)
                collective_detail::collective_local_validation(mesh, "Implicit directional carrier momentum receipts",
                    [&]
                    {
                        for (size_t f = 0; f < last_phase_transport.size(); ++f)
                        {
                            const LO face = static_cast<LO>(f);
                            if (mesh.is_geometry_exterior_face(face))
                                continue;
                            auto& receipt = last_phase_transport[f];
                            const LO left = mesh.owner_cell(face);
                            receipt.momentum_owner_velocity = d->u.local_value(left);
                            receipt.momentum_neighbor_velocity =
                                d->u.local_value(mesh.opposite_or_periodic_neighbor_cell(face, left));
                            const auto& upwind = receipt.momentum_mass_flux >= 0 ? receipt.momentum_owner_velocity
                                                                                 : receipt.momentum_neighbor_velocity;
                            for (size_t axis = 0; axis < 3; ++axis)
                            {
                                NativeSum rate;
                                add_product(rate, receipt.momentum_mass_flux, upwind.component(axis));
                                add_product(
                                    rate, receipt.symmetric_mass_flux, receipt.momentum_owner_velocity.component(axis));
                                add_product(rate, -receipt.symmetric_mass_flux,
                                    receipt.momentum_neighbor_velocity.component(axis));
                                receipt.implicit_carrier_momentum_flux.component(axis) = rate.value();
                                check(std::isfinite(receipt.implicit_carrier_momentum_flux.component(axis)),
                                    "Implicit directional momentum receipt overflows.");
                            }
                        }
                    });
            FaceField predictor(d->mesh, 0.0, "low_mach_velocity_predictor_flux");
            std::vector<double> previous_flux;
            collective_detail::collective_local_validation(mesh, "Low-Mach Rhie-Chow face predictor",
                [&]
                {
                    previous_flux.resize(mesh.num_owned_faces());
                    for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
                    {
                        const LO face = static_cast<LO>(f);
                        previous_flux[f] = d->trial_flux.local_value(face);
                        if (mesh.is_geometry_exterior_face(face))
                        {
                            predictor.set_owned_value(face, ale ? ale->face_mesh_fluxes()[f] : 0.);
                            continue;
                        }
                        const LO owner = mesh.owner_cell(face), neighbor = mesh.neighbor_cell(face);
                        const double owner_density = d->rho.local_value(owner);
                        const double neighbor_density = d->rho.local_value(neighbor);
                        auto velocity = (d->u.local_value(owner) + d->u.local_value(neighbor)) * 0.5;
                        velocity = velocity + (d->pressure_gradient.local_value(owner) / owner_density +
                                                  d->pressure_gradient.local_value(neighbor) / neighbor_density) *
                                                  (0.5 * dt);
                        const double mean_density = .5 * owner_density + .5 * neighbor_density;
                        double pressure_difference =
                            d->mechanical_pressure.local_value(neighbor) - d->mechanical_pressure.local_value(owner);
                        if (rounded_hydrostatic_rest)
                            pressure_difference = 0.;
                        else if (reconstruct_residual)
                            pressure_difference = balanced_pressure_residual(
                                pressure_difference, mean_density, *force, mesh.cell_center_vector(face, owner));
                        const double mobility =
                            dt / mean_density * mesh.face_area(face) / mesh.face_cell_center_distance(face);
                        const double flux = velocity.dot(mesh.face_area_vector(face)) - mobility * pressure_difference;
                        check(std::isfinite(flux), "Low-Mach Rhie-Chow predictor flux is nonfinite.");
                        predictor.set_owned_value(face, flux);
                    }
                });
            predictor.sync_ghosts();
            std::vector<Vector> predicted_velocity;
            collective_detail::collective_local_validation(mesh, "Carrier predictor pressure impulse",
                [&]
                {
                    predicted_velocity.resize(nc);
                    for (size_t c = 0; c < nc; ++c)
                    {
                        const LO cell = static_cast<LO>(c);
                        predicted_velocity[c] = d->u.local_value(cell);
                        const double volume = trial_volume(cell);
                        for (size_t axis = 0; axis < pressure_debit.size(); ++axis)
                        {
                            add_product(pressure_debit[axis], d->pressure_gradient.local_value(cell).component(axis),
                                dt * volume);
                            if (reconstruct_residual)
                                pressure_debit[axis] += sources[c].impulse_parts.value().body.component(axis);
                        }
                    }
                });
            using Pressure = LowMachPressureEquation;
            const Pressure::Mode pressure_mode = [&]() -> Pressure::Mode
            {
                if (anchored_transport)
                {
                    const Pressure::KineticMaterial anchored{
                        volume_susceptibility, carrier_fraction, material_pressure_rate, d->trial_flux};
                    if (ale)
                        return Pressure::AnchoredMaterialALE{anchored, *ale};
                    return anchored;
                }
                const Pressure::Material material{volume_susceptibility, carrier_fraction, material_pressure_rate};
                if (ale)
                    return Pressure::MaterialALE{material, *ale};
                return material;
            }();
            Pressure::Input pressure_input{d->rho, dt, target, predictor, cell_gradient};
            if (vented)
                pressure_input.vented_cap = Pressure::VentedCap{vented->cap_faces.first(mesh.num_owned_faces())};
            const auto projected = d->pressure_driver->project(*d->pressure, pressure_input, pressure_mode,
                {d->trial_flux, d->mechanical_pressure, d->u}, d->options.linear, d->options.continuity_tolerance);
            trial.thermodynamic_pressure += projected.thermodynamic_pressure_increment;
            check(std::isfinite(trial.thermodynamic_pressure), "Uniform pressure gauge increment overflow.");
            result.pressure_linear = projected.linear;
            result.pressure_linear_rhs_norm_floor = projected.linear_rhs_norm_floor;
            result.maximum_continuity_residual = projected.maximum_continuity_residual;
            result.maximum_occupancy_error = d->maximum(occupancy);
            if (vented)
            {
                result.vented_surface->compatible_continuity_residual =
                    projected.maximum_compatible_continuity_residual;
                result.vented_surface->physical_continuity_scale = projected.continuity_scale;
                compatible_occupancy = d->maximum(compatible_occupancy);
            }
            double flux_change = 0, smallest_volume = std::numeric_limits<double>::infinity();
            collective_detail::collective_local_validation(mesh, "Projected carrier velocity and pressure impulse",
                [&]
                {
                    for (size_t c = 0; c < nc; ++c)
                    {
                        const LO cell = static_cast<LO>(c);
                        trial.cells[c].velocity = d->u.local_value(cell);
                        trial.cells[c].mechanical_pressure = d->mechanical_pressure.local_value(cell);
                        for (size_t axis = 0; axis < pressure_debit.size(); ++axis)
                            add_product(pressure_debit[axis],
                                (predicted_velocity[c] - d->u.local_value(cell)).component(axis),
                                d->rho.local_value(cell) * trial_volume(cell));
                        smallest_volume = std::min(smallest_volume, mesh.cell_volume(cell));
                    }
                    for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
                        flux_change = std::max(
                            flux_change, std::abs(d->trial_flux.local_value(static_cast<LO>(f)) - previous_flux[f]));
                });
            double global_smallest_volume = 0;
            Teuchos::reduceAll(
                *mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MIN, 1, &smallest_volume, &global_smallest_volume);
            flux_change = d->maximum(flux_change) * dt / global_smallest_volume;
            if (provider)
                gross_residual_evaluations.back().normalized_flux_change =
                    flux_change / d->options.volume_relative_tolerance;
            double thermal_residual = 0;
            collective_detail::collective_local_validation(mesh, "Pressure/thermal corrector convergence",
                [&] { thermal_residual = source_stage_detail::thermal_error(trial, thermodynamic_guess, d->options); });
            result.maximum_thermal_residual = d->maximum(thermal_residual);
            double vessel_thermal_residual = 0.0;
            if (vessel_thermal)
                vessel_thermal_residual = vessel_thermal->evaluate_residual(d->mesh, d->options, trial);
            double turbulent_thermal_residual = 0.0;
            if (d->turbulence)
                turbulent_thermal_residual =
                    d->turbulence->evaluate_turbulent_fourier_residual(d->options, thermodynamic_guess, trial, dt);
            if (thermal_batch)
            {
                double local_conditioned = std::numeric_limits<double>::infinity();
                collective_detail::collective_local_validation(mesh, "Actual conditioned energy/plan convergence",
                    [&]
                    {
                        if (previous_thermal_batch && previous_conditioned_transport)
                            local_conditioned =
                                conditioned_thermal_detail::convergence(*thermal_batch, *previous_thermal_batch,
                                    last_thermal_evaluations, previous_thermal_evaluations, last_transport,
                                    *previous_conditioned_transport, source_options.source_relative_tolerance);
                        previous_thermal_batch = thermal_batch;
                        previous_thermal_evaluations = last_thermal_evaluations;
                        previous_conditioned_transport = last_transport;
                    });
                result.maximum_conditioned_thermal_residual = d->maximum(local_conditioned);
                result.maximum_source_residual =
                    std::max(result.maximum_source_residual, result.maximum_conditioned_thermal_residual);
            }
            if (const auto& pool = d->options.qbmm_bulk_gas_pool)
            {
                auto conversion =
                    qbmm_detail::pool_gross(*pool, mesh, qbmm_cells, thermal_batch.get(), last_thermal_evaluations);
                source_stage_detail::GrossComparison comparison;
                collective_detail::collective_local_validation(mesh, "QBMM pool gross convergence",
                    [&]
                    {
                        if (iteration > 0)
                        {
                            comparison = source_stage_detail::event_error(conversion.rows, previous_pool_events,
                                source_options.source_relative_tolerance, {}, {}, mesh, conversion.metadata);
                            if (comparison.winner)
                                comparison.winner->channel += gross_events.front().size();
                        }
                        for (size_t c = 0; c < nc; ++c)
                            gross_events[c].insert(
                                gross_events[c].end(), conversion.rows[c].begin(), conversion.rows[c].end());
                    });
                const double residual = d->maximum(comparison.residual);
                if (residual > result.maximum_event_residual)
                {
                    gross_residual_evaluations.back().winner = select_gross_residual_winner(
                        *mesh.owned_cell_map()->getComm(), comparison.winner, comparison.residual, residual);
                    result.maximum_event_residual = residual;
                    gross_residual_evaluations.back().normalized_residual = residual;
                }
                previous_pool_events = std::move(conversion.rows);
                result.pool_conversion = std::move(conversion.totals);
            }
            const bool physical_convergence =
                (vented ? compatible_occupancy : result.maximum_occupancy_error) <=
                    d->options.volume_relative_tolerance &&
                flux_change <= d->options.volume_relative_tolerance &&
                (vented ? projected.maximum_compatible_continuity_residual : result.maximum_continuity_residual) <=
                    d->options.continuity_tolerance * std::max(1.0, projected.continuity_scale) &&
                (!vented || result.vented_surface->top_pressure_residual_pa <=
                                d->options.volume_relative_tolerance * vented->ambient_pressure) &&
                result.maximum_thermal_residual <= 1 && result.maximum_conditioned_thermal_residual <= 1 &&
                (!vessel_thermal || vessel_thermal_residual <= 1.0) &&
                (!d->turbulence || turbulent_thermal_residual <= 1.0) &&
                (!provider || (iteration >= 1 && result.maximum_source_residual <= 1 &&
                                  result.maximum_transport_residual <= 1 && result.maximum_shape_source_residual <= 1));
            const double viscous_velocity_change = wall_momentum ? wall_momentum->velocity_change(d->u) : 0.;
            const bool viscous_convergence = viscous_velocity_change <= std::min(d->options.volume_relative_tolerance,
                                                                            d->options.conservation_relative_tolerance);
            if (physical_convergence && viscous_convergence && (!provider || result.maximum_event_residual <= 1))
            {
                collective_detail::collective_local_validation(mesh, "Accepted low-Mach uniform pressure",
                    [&]
                    {
                        check(trial.thermodynamic_pressure >= d->options.minimum_pressure &&
                                  trial.thermodynamic_pressure <= d->options.maximum_pressure,
                            "Accepted uniform pressure after mechanical gauge transfer is outside its declared "
                            "bracket.");
                    });
                break;
            }
            if (provider && iteration + 1 >= maximum_source_evaluations)
            {
                std::ostringstream message;
                message << "Low-Mach source corrector exhausted " << maximum_source_evaluations
                        << " evaluations. Residuals relative to acceptance: occupancy="
                        << result.maximum_occupancy_error / d->options.volume_relative_tolerance
                        << ", flux=" << flux_change / d->options.volume_relative_tolerance << ", continuity="
                        << result.maximum_continuity_residual /
                               (d->options.continuity_tolerance * std::max(1.0, projected.continuity_scale))
                        << ", source=" << result.maximum_source_residual
                        << ", transport=" << result.maximum_transport_residual
                        << ", thermal=" << result.maximum_thermal_residual
                        << ", vessel_thermal=" << vessel_thermal_residual
                        << ", turbulent_thermal=" << turbulent_thermal_residual
                        << ", conditioned=" << result.maximum_conditioned_thermal_residual
                        << ", gross=" << result.maximum_event_residual
                        << ", shape=" << result.maximum_shape_source_residual
                        << ", viscous velocity change=" << viscous_velocity_change
                        << ", Fourier operand uncertainty [J]="
                        << result.maximum_fourier_gross_comparison_uncertainty_j.value_or(0.);
                throw SourceCorrectorExhausted(message.str(), std::move(stage), std::move(gross_residual_evaluations));
            }
            if (iteration + 1 >= d->options.maximum_correctors)
            {
                std::ostringstream message;
                message.precision(17);
                message << "Low-Mach material-volume/pressure correctors did not converge: occupancy="
                        << result.maximum_occupancy_error << ", normalized flux change=" << flux_change
                        << ", viscous velocity change=" << viscous_velocity_change
                        << ", vessel_thermal=" << vessel_thermal_residual
                        << ", turbulent_thermal=" << turbulent_thermal_residual;
                throw std::runtime_error(message.str());
            }
            // Damp the coupled pressure and carrier guesses when a late Fourier residual dominates.
            // TVD-MC keeps the full bounded thermal update. The realizability-only method also
            // damps the thermal step to suppress a Fourier reversal.
            constexpr double relaxed_step = .25;
            const bool tvd_mc =
                d->options.qbmm_model.linear_slope_limiter == QbmmModelOptions::LinearSlopeLimiter::TvdMc;
            const bool relax_fourier = linear && forced_explicit_family && physical_convergence &&
                                       gross_residual_evaluations.back().winner &&
                                       gross_residual_evaluations.back().winner->fourier_stage.has_value();
            // Keep damping the grouped solve once late Fourier correction begins on a layered mesh.
            // Returning to the full step when a residual crosses its limit can restart the oscillation.
            relax_grouped_fourier_coupling |= relax_fourier && result.transport_multi_rhs.active_columns > 0 &&
                                              std::holds_alternative<Mesh::SemiStructuredPtr>(mesh.variant());
            const bool relax_coupling = relax_fourier || relax_grouped_fourier_coupling;
            if (vessel_thermal)
                vessel_thermal->prepare_next_guess(mesh, d->options, thermodynamic_guess, trial);
            std::vector<unsigned char> updated_by_fourier;
            // This candidate was rejected. Exchange the two private buffers so the prior guess stays
            // available during interpolation without allocating another state before the Fourier collectives.
            std::swap(thermodynamic_guess, trial);
            fourier_thermal_detail::correct(mesh, dt, d->options.thermal_mode, fourier_thermal_stages,
                thermodynamic_guess, relax_coupling && !tvd_mc ? relaxed_step : 1., conditioned_temperature_resolution,
                vessel_thermal ? vessel_thermal->wall_conductances() : std::span<const double>{},
                vessel_thermal ? &updated_by_fourier : nullptr, d->turbulence ? &turb_fourier_stage : nullptr);
            if (vessel_thermal)
                vessel_thermal->apply_standalone_guess_updates(
                    mesh, d->options, thermodynamic_guess, updated_by_fourier);
            if (relax_coupling)
            {
                collective_detail::collective_local_validation(mesh, "Relaxed forced linear corrector inputs",
                    [&]
                    {
                        auto& next = thermodynamic_guess;
                        next.thermodynamic_pressure =
                            std::lerp(trial.thermodynamic_pressure, next.thermodynamic_pressure, relaxed_step);
                        for (size_t c = 0; c < nc; ++c)
                        {
                            auto& cell = next.cells[c];
                            const auto& previous = trial.cells[c];
                            cell.mechanical_pressure =
                                std::lerp(previous.mechanical_pressure, cell.mechanical_pressure, relaxed_step);
                            d->mechanical_pressure.set_owned_value(static_cast<LO>(c), cell.mechanical_pressure);
                            for (size_t axis = 0; axis < 3; ++axis)
                                cell.velocity.component(axis) = std::lerp(
                                    previous.velocity.component(axis), cell.velocity.component(axis), relaxed_step);
                            for (size_t a = 0; a < np; ++a)
                            {
                                auto& pressure = cell.phases[a].absolute_pressure;
                                pressure = std::lerp(previous.phases[a].absolute_pressure, pressure, relaxed_step);
                            }
                        }
                        for (size_t f = 0; f < previous_flux.size(); ++f)
                        {
                            const auto face = static_cast<LO>(f);
                            const double flux =
                                ale && mesh.is_geometry_exterior_face(face)
                                    ? ale->face_mesh_fluxes()[f]
                                    : std::lerp(previous_flux[f], d->trial_flux.owned_value(face), relaxed_step);
                            d->trial_flux.set_owned_value(face, flux);
                        }
                    });
                d->mechanical_pressure.sync_ghosts();
                d->trial_flux.sync_ghosts();
            }
        }
        const auto escaped = vented ? vented_detail::accumulate_escape(
                                          mesh, d->options, *vented, last_phase_transport, result.eqmom_escape)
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
            .split_impulse =
                bool(result.body_acceleration_m_per_s2 && controller && controller->reacting_source_authority),
            .old_caloric_scales = old_caloric_scales,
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
            const Vector local_reynolds_imp{local_reynolds_impulse[0].value(), local_reynolds_impulse[1].value(),
                local_reynolds_impulse[2].value()};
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
        staged.statistics = std::move(result);
        staged.transport = std::move(last_transport);
        staged.sources = std::move(sources);
        staged.gross_events = std::move(gross_events);
        staged.qbmm_cells = std::move(qbmm_cells);
        staged.eqmom_sources = std::move(eqmom_sources);
        staged.provider = std::move(provider);
        staged.thermal_receipt = std::move(thermal_batch);
        staged.thermal_evaluations = std::move(last_thermal_evaluations);
        staged.owner = this;
        staged.nonce = d->trial_nonce;
        staged.base_revision = accepted.revision;
        staged.geometry_epoch = d->epoch;
        staged.logical_geometry = d->logical_geometry;
        staged.phase_transport = std::move(last_phase_transport);
        staged.kinetic_law_receipts = std::move(last_kinetic_law_receipts);
        if (!qbmm_families.empty() && !coherent_qbmm)
            finalize_qbmm_balances(staged);
        return staged;
    }
    catch (...)
    {
        if (d->turbulence)
            d->turbulence->restore_accepted();
        if (vessel_thermal)
        {
            try
            {
                vessel_thermal->restore_substep_baseline(mesh);
            }
            catch (...)
            {
            }
        }
        d->publish_fields(accepted);
        throw;
    }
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
