/** @file ReactingVentedSurface.cc
 * @brief Vented level closure and atomic receiver accounting.
 */
#include "solvers/details/ReactingVentedSurface.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/details/LowMachEqmomFacade.hh"
#include "solvers/details/LowMachEqmomNative.hh"
#include "solvers/details/LowMachEqmomNativeThermal.hh"
#include "solvers/details/LowMachVentedSurface.hh"
#include "utils/CompensatedSum.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <locale>
#include <numeric>
#include <sstream>

namespace SimpleFluid::Reacting::reacting_surface_detail
{
namespace
{
using Solver = LowMachMixtureSolver;
using Sum = detail::CompensatedSum<double>;
using Receipt = Solver::EqmomEscapeReceipt;
using collective_detail::collective_local_validation;

void require(bool condition, const char* message)
{
    if (!condition)
        throw std::invalid_argument(message);
}

bool nonnegative(double value)
{
    return std::isfinite(value) && value >= 0.;
}

double accumulate(Sum& sum, double value)
{
    sum += value;
    const auto total = sum.value();
    require(std::isfinite(value) && std::isfinite(total), "Vented receiver inventory overflow.");
    return total;
}

struct FamilyReceiver
{
    Receipt total;
    std::vector<Sum> species, moments;
    Sum count, mass, energy, volume, pressure_work, enthalpy;
    std::array<Sum, 3> momentum, drift;

    FamilyReceiver(size_t species_count, size_t moment_width) : species(species_count), moments(moment_width)
    {
        total.species_moles.resize(species_count);
        total.moments.moments.resize(moment_width);
    }

    void add(const Receipt& step)
    {
        require(step.species_moles.size() == species.size() && step.moments.moments.size() == moments.size(),
            "Vented receiver species or moment receipt layout differs from its family schema.");
        for (size_t s = 0; s < species.size(); ++s)
            total.species_moles[s] = accumulate(species[s], step.species_moles[s]);
        for (size_t k = 0; k < moments.size(); ++k)
            total.moments.moments[k] = accumulate(moments[k], step.moments.moments[k]);
        total.count = accumulate(count, step.count);
        total.mass_kg = accumulate(mass, step.mass_kg);
        total.internal_energy_J = accumulate(energy, step.internal_energy_J);
        total.material_volume_m3 = accumulate(volume, step.material_volume_m3);
        total.boundary_pressure_work_J = accumulate(pressure_work, step.boundary_pressure_work_J);
        total.exported_enthalpy_J = accumulate(enthalpy, step.exported_enthalpy_J);
        for (size_t axis = 0; axis < 3; ++axis)
        {
            total.physical_momentum.component(axis) =
                accumulate(momentum[axis], step.physical_momentum.component(axis));
            total.drift_momentum.component(axis) = accumulate(drift[axis], step.drift_momentum.component(axis));
        }
    }
};

struct HeightPoint
{
    double elevation, residual;
};

class HeightIteration
{
public:
    HeightIteration(const MixtureVentedSurfaceOptions& options, double accepted, double deformation_start)
        : d_lower(std::nextafter(deformation_start, accepted)), d_upper(options.vessel.top_elevation),
          d_area(options.vessel.cross_section_area)
    {
        if (const auto limit = options.motion.maximum_level_change)
        {
            auto lower = accepted - *limit;
            auto upper = accepted + *limit;
            if (accepted - lower > *limit)
                lower = std::nextafter(lower, accepted);
            if (upper - accepted > *limit)
                upper = std::nextafter(upper, accepted);
            d_lower = std::max(d_lower, lower);
            d_upper = std::min(d_upper, upper);
        }
    }

    double next(HeightPoint point)
    {
        const auto use_bracket = d_positive && d_negative;
        if (point.residual > 0. && (!d_positive || point.elevation > d_positive->elevation))
            d_positive = point;
        if (point.residual < 0. && (!d_negative || point.elevation < d_negative->elevation))
            d_negative = point;

        double proposal = point.elevation + point.residual / d_area;
        if (d_positive && d_negative && d_positive->elevation < d_negative->elevation)
        {
            const auto& lo = *d_positive;
            const auto& hi = *d_negative;
            proposal = std::lerp(lo.elevation, hi.elevation, lo.residual / (lo.residual - hi.residual));
            if (++d_bracket_iterations % 3 == 0 || !(proposal > lo.elevation && proposal < hi.elevation) ||
                proposal == point.elevation)
                proposal = std::midpoint(lo.elevation, hi.elevation);
        }
        else if (!use_bracket && d_previous && point.residual != d_previous->residual)
        {
            const double secant = point.elevation - point.residual * ((point.elevation - d_previous->elevation) /
                                                                         (point.residual - d_previous->residual));
            if (std::isfinite(secant) && secant > d_lower && secant < d_upper &&
                ((secant > point.elevation) == (point.residual > 0.)))
                proposal = secant;
        }
        d_previous = point;
        return std::clamp(proposal, d_lower, d_upper);
    }

private:
    double d_lower, d_upper, d_area;
    int d_bracket_iterations = 0;
    std::optional<HeightPoint> d_previous, d_positive, d_negative;
};

// Liquid and dissolved amounts occupy a single liquid phase. Only the gas phases and dissolved
// compartments contribute to the surface model's gas accounting subset.
std::vector<double> global_gas_inventory(const Solver::Mesh& mesh, const ReactingMixtureOptions& options,
    const Solver::State& state, std::span<const Solver::CellSources> sources = {})
{
    const auto ns = options.mechanism->catalog().species().size();
    std::vector<double> local, global;
    collective_local_validation(mesh, "Vented surface gas inventory packets",
        [&]
        {
            require(ns <= static_cast<size_t>(std::numeric_limits<int>::max()) / 3 &&
                        (sources.empty() || sources.size() == state.cells.size()),
                "Vented surface gas inventory layout is invalid.");
            const auto& liquid = options.phases[options.liquid_phase];
            std::vector<Sum> sums(3 * ns);
            for (size_t c = 0; c < state.cells.size(); ++c)
                for (size_t a = 0; a < options.phases.size(); ++a)
                {
                    const bool dissolved = a == options.liquid_phase;
                    const auto offset = dissolved ? 0 : ns;
                    const auto& phase = state.cells[c].phases[a];
                    const auto* source =
                        !sources.empty() && !sources[c].species_moles.empty() ? &sources[c].species_moles[a] : nullptr;
                    for (size_t s = 0; s < ns; ++s)
                    {
                        if (dissolved &&
                            (liquid.species_phases.empty() || liquid.species_phases[s] != SpeciesPhase::Dissolved))
                            continue;
                        sums[offset + s] += phase.moles[s];
                        if (source && !source->empty())
                            sums[2 * ns + s] += (*source)[s];
                    }
                }
            local.resize(sums.size());
            global.resize(sums.size());
            for (size_t i = 0; i < sums.size(); ++i)
                local[i] = sums[i].value();
        });
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, static_cast<int>(local.size()),
        local.data(), global.data());
    return global;
}

FreeSurfaceUpdate make_update(const ReactingMixtureOptions& options, const Solver::State& state,
    std::span<const double> inventory, std::span<Sum> net_source, std::span<const Sum> escaped, double liquid,
    double gas, double dt)
{
    const auto& species = options.mechanism->catalog().species();
    const auto ns = species.size();
    FreeSurfaceUpdate update;
    update.liquid_volume_at_pressure = [liquid](double) { return liquid; };
    update.bubble_volume_at_pressure = [gas](double) { return gas; };
    update.time = state.time;
    update.time_step = dt;
    update.gas.net_source_moles.emplace();
    for (size_t s = 0; s < ns; ++s)
    {
        const auto& name = species[s].name;
        require(nonnegative(inventory[s]) && nonnegative(inventory[ns + s]) && nonnegative(escaped[s].value()),
            "Vented surface gas inventories must be finite and nonnegative.");
        if (inventory[s] > 0.)
            update.gas.dissolved_moles.emplace(name, inventory[s]);
        if (inventory[ns + s] > 0.)
            update.gas.submerged_moles.emplace(name, inventory[ns + s]);
        if (const auto net = accumulate(net_source[s], inventory[2 * ns + s]); net != 0.)
            update.gas.net_source_moles->emplace(name, net);
        if (const auto vented = escaped[s].value(); vented > 0.)
            update.gas.escaped_moles_this_step.emplace(name, vented);
    }
    return update;
}
} // namespace

struct Receiver
{
    std::vector<std::optional<FamilyReceiver>> families;
    std::vector<Sum> net_source;

    [[nodiscard]] std::vector<std::optional<Receipt>> totals() const
    {
        std::vector<std::optional<Receipt>> result(families.size());
        for (size_t a = 0; a < families.size(); ++a)
            if (families[a])
                result[a] = families[a]->total;
        return result;
    }
};

std::string ReactingVentedSurface::signature(const MixtureVentedSurfaceOptions& options)
{
    std::ostringstream out;
    out.imbue(std::locale::classic());
    const auto& vessel = options.vessel;
    const auto& coupling = options.coupling;
    out << std::hexfloat << ":vented-surface-v1:" << options.top_boundary.size() << ':' << options.top_boundary << ':'
        << options.ambient_pressure << ':' << static_cast<int>(vessel.mode) << ':' << vessel.bottom_elevation << ':'
        << vessel.top_elevation << ':' << vessel.cross_section_area << ':' << vessel.total_internal_volume << ':'
        << options.escape_eqmom << ':' << options.maximum_height_iterations << ':' << options.level_absolute_tolerance
        << ':' << options.level_relative_tolerance << ':' << coupling.absolute_tolerance << ':'
        << coupling.relative_tolerance << ':' << coupling.volume_absolute_tolerance << ':'
        << coupling.volume_relative_tolerance << ':' << coupling.gas_absolute_tolerance << ':'
        << coupling.gas_relative_tolerance << ':' << coupling.maximum_correctors << ':' << coupling.relaxation << ':'
        << coupling.minimum_absolute_pressure << ':' << coupling.maximum_absolute_pressure << ':'
        << bool(options.validate_preview);
    return out.str();
}

ReactingVentedSurface::ReactingVentedSurface(
    const Solver& flow, const ReactingMixtureOptions& options, const Solver::PlanarMotion& motion)
{
    const auto& controls = *options.vented_surface;
    const auto& mesh = *flow.mesh();
    const auto& flow_options = flow.options();
    const auto ns = options.mechanism->catalog().species().size();
    const auto axis = static_cast<size_t>(motion.options().axis);
    d_initial_elevation = motion.diagnostics().new_surface_elevation;
    std::shared_ptr<Receiver> receiver;
    collective_local_validation(mesh, "Native vented surface capability",
        [&]
        {
            require(controls.vessel.mode == VesselVolumeMapMode::ConstantArea && controls.vessel.height_table.empty() &&
                        controls.vessel.volume_table.empty() && nonnegative(controls.level_absolute_tolerance) &&
                        nonnegative(controls.level_relative_tolerance) &&
                        (controls.level_absolute_tolerance > 0. || controls.level_relative_tolerance > 0.) &&
                        controls.maximum_height_iterations > 0,
                "Native vented surface requires a constant-area vessel and valid height controls.");
            FreeSurfaceOptions model;
            model.vessel = controls.vessel;
            model.headspace.ambient_pressure = controls.ambient_pressure;
            model.headspace.initial_pressure = controls.ambient_pressure;
            d_model = std::make_unique<PlanarFreeSurfaceModel>(
                make_vessel_volume_map(model), make_headspace_model(model), controls.coupling);
            receiver = std::make_shared<Receiver>();
            receiver->net_source.resize(ns);
            if (!controls.escape_eqmom)
                return;

            const auto& families = flow_options.eqmom_families;
            require(std::ranges::any_of(families, [](const auto& family) { return bool(family); }),
                "Vented escape requires at least one bound sectional EQMOM family.");
            receiver->families.resize(families.size());
            for (size_t a = 0; a < families.size(); ++a)
                if (families[a])
                    receiver->families[a].emplace(ns, families[a]->total_moment_width());
        });
    auto geometry = eqmom_solver_detail::capture_planar_transport_geometry(
        flow.volume_flux(), axis, d_initial_elevation, controls.top_boundary);
    d_cap_faces = std::move(*geometry.escape_faces);
    eqmom_native_detail::validate_geometry(mesh, true);
    vented_detail::validate_boundary(mesh, flow_options,
        {controls.ambient_pressure, d_cap_faces, controls.escape_eqmom}, axis, options.body_acceleration);

    // Sum only owned faces and cells, including on partitions with no cap faces or no owned cells.
    std::array<double, 4> local{}, global{};
    collective_local_validation(mesh, "Vented vessel geometry and initial EOS volumes",
        [&]
        {
            const auto execution = acquire_mesh_execution(mesh);
            const auto& walls = flow_options.wall_momentum;
            std::array<Sum, 4> sums;
            for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
            {
                const auto face = static_cast<Solver::Pack::local_ordinal_type>(f);
                if (d_cap_faces[f])
                    sums[0] += mesh.face_area(face);
                if (walls.policy == Solver::WallMomentumPolicy::PhysicalViscousWalls &&
                    mesh.is_geometry_exterior_face(face))
                {
                    const auto& name = mesh.boundary_batch_name(mesh.boundary_id(face));
                    const auto patch = walls.patches.find(name);
                    require(patch != walls.patches.end(), "Vented surface wall condition is missing.");
                    using Wall = Solver::WallVelocityCondition;
                    const auto condition = patch->second.condition;
                    require(d_cap_faces[f] ? condition == Wall::MovingFreeSurfaceCap
                                           : (condition == Wall::NoSlip || condition == Wall::Slip),
                        "Vented physical walls require a stress-free moving cap and closed side/bottom walls.");
                }
            }
            for (size_t c = 0; c < flow.state().cells.size(); ++c)
            {
                sums[1] += mesh.cell_volume(static_cast<Solver::Pack::local_ordinal_type>(c));
                const auto& cell = flow.state().cells[c];
                for (size_t a = 0; a < cell.phases.size(); ++a)
                    sums[a == options.liquid_phase ? 2 : 3] +=
                        eqmom_native_detail::sample_accepted_phase(cell, flow_options, a).volume;
            }
            for (size_t i = 0; i < local.size(); ++i)
                local[i] = sums[i].value();
        });
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, static_cast<int>(local.size()),
        local.data(), global.data());
    const auto inventory = global_gas_inventory(mesh, options, flow.state());
    collective_local_validation(mesh, "Vented surface initial closure",
        [&]
        {
            const auto& map = d_model->volumeMap();
            const auto& edges = motion.reference_geometry_edges()[axis];
            const auto length = d_initial_elevation - edges.front();
            const double geometry_roundoff = 256 * std::numeric_limits<double>::epsilon();
            const auto area = map.areaAt(d_initial_elevation);
            const auto volume = map.volumeBelow(d_initial_elevation);
            const auto capacity = controls.vessel.total_internal_volume;
            require((std::isnan(capacity) || (std::isfinite(capacity) && capacity >= map.totalUsableVolume())) &&
                        std::abs(edges.front() - map.bottomElevation()) <= geometry_roundoff * length &&
                        std::abs(global[0] - area) <= geometry_roundoff * area &&
                        std::abs(global[1] - volume) <= geometry_roundoff * volume && volume > 0.,
                "Vented vessel bottom, constant cross-section, and volume must agree with the initial mesh.");
            require(std::abs((global[2] + global[3]) - global[1]) <= flow_options.volume_relative_tolerance * volume,
                "Vented initial liquid and gas EOS volume must fill the accepted mesh.");
            const std::vector<Sum> escaped(ns);
            const auto update =
                make_update(options, flow.state(), inventory, receiver->net_source, escaped, global[2], global[3], 0.);
            d_model->initialize(update);
            d_receiver = std::move(receiver);
        });
}

Preview ReactingVentedSurface::preview(const Solver& flow, const ReactingMixtureOptions& options,
    const Solver::PlanarMotion& motion, double dt, const std::function<Solver::Trial(double)>& stage_flow) const
{
    const auto& controls = *options.vented_surface;
    const auto& mesh = *flow.mesh();
    const auto axis = static_cast<size_t>(motion.options().axis);
    const double bottom = motion.reference_geometry_edges()[axis].front();
    double elevation = motion.diagnostics().new_surface_elevation;
    HeightIteration search(controls, elevation, motion.options().deformation_start_elevation.value_or(bottom));
    for (int index = 0; index < controls.maximum_height_iterations; ++index)
    {
        auto candidate = stage_flow(elevation);
        const auto& statistics = candidate.diagnostics();
        const auto& volume = statistics.vented_surface.value();
        const auto inventory = global_gas_inventory(mesh, options, candidate.state(), candidate.integrated_sources());
        std::shared_ptr<Receiver> receiver;
        std::optional<PlanarFreeSurfaceModel::UpdatePreview> model;
        collective_local_validation(mesh, "Vented surface and receiver preview",
            [&]
            {
                receiver = std::make_shared<Receiver>(*d_receiver);
                std::vector<Sum> escaped(receiver->net_source.size());
                if (controls.escape_eqmom)
                {
                    require(statistics.eqmom_escape.size() == receiver->families.size(),
                        "Vented flow escape receipt layout differs from the receiver.");
                    for (size_t a = 0; a < receiver->families.size(); ++a)
                    {
                        auto& family = receiver->families[a];
                        require(bool(family) == bool(statistics.eqmom_escape[a]),
                            "Vented flow escape receipt presence differs from the receiver.");
                        if (!family)
                            continue;
                        const auto& packet = *statistics.eqmom_escape[a];
                        family->add(packet);
                        for (size_t s = 0; s < escaped.size(); ++s)
                            escaped[s] += packet.species_moles[s];
                    }
                }
                const auto update = make_update(options, candidate.state(), inventory, receiver->net_source, escaped,
                    volume.liquid_volume_m3, volume.gas_volume_m3, dt);
                model.emplace(d_model->previewUpdate(update));
            });

        const auto& surface = model->diagnostics();
        const double volume_tolerance = std::min(flow.options().volume_relative_tolerance * volume.mesh_volume_m3,
            controls.coupling.volume_absolute_tolerance +
                controls.coupling.volume_relative_tolerance * volume.mesh_volume_m3);
        const double height_tolerance = controls.level_absolute_tolerance +
                                        controls.level_relative_tolerance * std::max(std::abs(elevation - bottom),
                                                                                std::abs(surface.pool_level - bottom));
        const double pressure_tolerance =
            controls.coupling.absolute_tolerance + controls.coupling.relative_tolerance * controls.ambient_pressure;
        if (std::abs(volume.volume_residual_m3) <= volume_tolerance &&
            std::abs(elevation - surface.pool_level) <= height_tolerance &&
            std::abs(volume.top_pressure_residual_pa) <= pressure_tolerance &&
            statistics.maximum_occupancy_error <= flow.options().volume_relative_tolerance &&
            statistics.maximum_continuity_residual <=
                flow.options().continuity_tolerance * std::max(1., volume.physical_continuity_scale))
        {
            MixtureVentedSurfaceDiagnostics diagnostics;
            collective_local_validation(mesh, "Vented surface candidate validation after receiver preview",
                [&]
                {
                    const auto model_candidate = d_model->prepare_vented_update(*model);
                    diagnostics = {model_candidate.d_diagnostics, index + 1, elevation, receiver->totals()};
                    if (controls.validate_preview)
                        controls.validate_preview(diagnostics);
                });
            return {std::move(candidate), {std::move(*model), std::move(receiver)}, std::move(diagnostics)};
        }
        const auto next = search.next({elevation, volume.volume_residual_m3});
        if (next == elevation)
            throw std::runtime_error("Vented surface has no admissible height step within its configured bounds.");
        elevation = next;
    }
    throw std::runtime_error(
        "Vented surface exceeded its maximum height iterations before closing the volume balance.");
}

MixtureVentedSurfaceDiagnostics ReactingVentedSurface::initial_diagnostics() const
{
    return {d_model->diagnostics(), 0, d_initial_elevation, d_receiver->totals()};
}

Checkpoint ReactingVentedSurface::checkpoint() const
{
    return {d_model->snapshot(), d_receiver};
}

Checkpoint ReactingVentedSurface::prepare_commit(const Candidate& preview) const
{
    return {d_model->prepare_vented_update(preview.model), preview.receiver};
}

Checkpoint ReactingVentedSurface::prepare_restore(const Checkpoint& saved) const
{
    return {d_model->prepare_restore(saved.model), saved.receiver};
}

void ReactingVentedSurface::publish(Checkpoint&& candidate) noexcept
{
    d_model->publish_state(std::move(candidate.model));
    d_receiver = std::move(candidate.receiver);
}
} // namespace SimpleFluid::Reacting::reacting_surface_detail
