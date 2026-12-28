/** @file ReactingVentedSurface.cc
 * @brief Vented level closure and atomic receiver accounting.
 */
#include "solvers/details/ReactingVentedSurface.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/details/LowMachCoupledRestartIo.hh"
#include "solvers/details/LowMachEqmomFacade.hh"
#include "solvers/details/LowMachEqmomNative.hh"
#include "solvers/details/LowMachEqmomNativeThermal.hh"
#include "solvers/details/LowMachHeightTiming.hh"
#include "solvers/details/LowMachVentedSurface.hh"
#include "utils/CompensatedSum.hh"
#include "utils/Require.hh"
#include "utils/details/Binary64Arithmetic.hh"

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

    [[nodiscard]] vented_detail::CoupledStep coupled_step(const MixtureVentedSurfaceOptions& controls) const
    {
        return {.volume_absolute = controls.coupling.volume_absolute_tolerance,
            .volume_relative = controls.coupling.volume_relative_tolerance,
            .level_absolute_volume = d_area * controls.level_absolute_tolerance,
            .level_relative = controls.level_relative_tolerance,
            .area = d_area,
            .lower = d_lower,
            .upper = d_upper};
    }

    [[nodiscard]] double initial(const MeshMotionDiagnostics& motion, double dt) const
    {
        const double accepted = motion.new_surface_elevation;
        if (motion.time_step == 0. || accepted == motion.old_surface_elevation)
            return accepted;

        // The planar cap translates uniformly. Its accepted displacement
        // gives the area-mean normal speed without a partition-dependent sum.
        const double speed = (accepted - motion.old_surface_elevation) / motion.time_step;
        const double predicted = std::fma(speed, dt, accepted);
        // Avoid a nearly collapsed mesh or a full vessel on an extrapolation.
        // The closure itself still has the entire admissible search interval.
        if (predicted < d_lower)
            return std::midpoint(d_lower, accepted);
        if (predicted > d_upper)
            return std::midpoint(accepted, d_upper);
        return predicted;
    }

    // An out-of-domain projection is never a bracket sample. Backtrack
    // toward the last feasible projection. On the first attempt only, the
    // pre-projection EOS volumes can supply a fresh geometric estimate.
    double retry(double rejected, double volume_residual, int index) const
    {
        if (d_previous)
        {
            const double next = std::midpoint(d_previous->elevation, rejected);
            return next == d_previous->elevation ? rejected : next;
        }
        if (index == 0 && std::isfinite(volume_residual))
            return std::clamp(rejected + volume_residual / d_area, d_lower, d_upper);
        return rejected;
    }

    // Provisional Picard residuals depend on the current flow guess. Use the last
    // two feasible projections for a local slope, never for a permanent bracket.
    double coupled_next(
        HeightPoint point, std::optional<double> screening = {}, bool stable_response = false, double cap_fraction = 0.)
    {
        const double displacement = point.residual / d_area;
        double proposal = point.elevation + displacement;
        if (screening && *screening > 0.)
        {
            // The uniform compressible column has volume response -A k coth(k).
            // Retain a representable area move if screening rounds it away.
            const double k = *screening;
            double increment = displacement * (cap_fraction > 0. ? cap_fraction : std::tanh(k) / k);
            if (cap_fraction == 0. && stable_response && d_previous)
                increment = vented_detail::extend_screened_step(increment, displacement, point.residual,
                    d_previous->residual, point.elevation - d_previous->elevation);
            const double next = point.elevation + increment;
            if (next != point.elevation)
                proposal = next;
        }
        else if (d_previous && point.residual != d_previous->residual)
        {
            const double slope = (point.elevation - d_previous->elevation) / (point.residual - d_previous->residual);
            const double correction = -point.residual * slope;
            if (std::isfinite(correction) && correction * displacement > 0. &&
                std::abs(correction) <= 2. * std::abs(displacement) && point.elevation + correction != point.elevation)
                proposal = point.elevation + correction;
        }
        d_previous = point;
        return std::clamp(proposal, d_lower, d_upper);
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

struct GasSource
{
    Sum net, generated, consumed;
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
            require(ns <= static_cast<size_t>(std::numeric_limits<int>::max()) / 5 &&
                        (sources.empty() || sources.size() == state.cells.size()),
                "Vented surface gas inventory layout is invalid.");
            const auto& liquid = options.phases[options.liquid_phase];
            std::vector<Sum> sums(5 * ns);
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
                        {
                            // Split before summing across cells or phases. A dissolved/gas
                            // transfer contributes to both gross reports and cancels in net.
                            const double amount = (*source)[s];
                            sums[2 * ns + s] += amount;
                            if (amount > 0.)
                                sums[3 * ns + s] += amount;
                            else
                                sums[4 * ns + s] += -amount;
                        }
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

void report_sources(FreeSurfaceGasInventory& gas, const SpeciesCatalog& catalog, std::span<const GasSource> sources)
{
    gas.net_source_moles.emplace();
    for (size_t s = 0; s < sources.size(); ++s)
    {
        const auto& name = catalog.species()[s].name;
        const auto& source = sources[s];
        require(nonnegative(source.generated.value()) && nonnegative(source.consumed.value()) &&
                    std::isfinite(source.net.value()),
            "Invalid vented gas source inventory.");
        if (const auto net = source.net.value(); net != 0.)
            gas.net_source_moles->emplace(name, net);
        if (const auto generated = source.generated.value(); generated > 0.)
            gas.generated_moles.emplace(name, generated);
        if (const auto consumed = source.consumed.value(); consumed > 0.)
            gas.consumed_moles.emplace(name, consumed);
    }
}

FreeSurfaceUpdate make_update(const ReactingMixtureOptions& options, const Solver::State& state,
    std::span<const double> inventory, std::span<GasSource> sources, std::span<const Sum> escaped, double liquid,
    double gas, double dt)
{
    const auto& species = options.mechanism->catalog().species();
    const auto ns = species.size();
    FreeSurfaceUpdate update;
    update.liquid_volume_at_pressure = [liquid](double) { return liquid; };
    update.bubble_volume_at_pressure = [gas](double) { return gas; };
    update.time = state.time;
    update.time_step = dt;
    for (size_t s = 0; s < ns; ++s)
    {
        const auto& name = species[s].name;
        require(nonnegative(inventory[s]) && nonnegative(inventory[ns + s]) && nonnegative(escaped[s].value()),
            "Vented surface gas inventories must be finite and nonnegative.");
        if (inventory[s] > 0.)
            update.gas.dissolved_moles.emplace(name, inventory[s]);
        if (inventory[ns + s] > 0.)
            update.gas.submerged_moles.emplace(name, inventory[ns + s]);
        sources[s].net += inventory[2 * ns + s];
        sources[s].generated += inventory[3 * ns + s];
        sources[s].consumed += inventory[4 * ns + s];
        if (const auto vented = escaped[s].value(); vented > 0.)
            update.gas.escaped_moles_this_step.emplace(name, vented);
    }
    report_sources(update.gas, options.mechanism->catalog(), sources);
    return update;
}
} // namespace

struct Receiver
{
    std::vector<std::optional<FamilyReceiver>> families;
    std::vector<GasSource> sources;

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
    // Keep the original identity for capillary-free v14 images.
    if (options.eqmom_escape_policy != EqmomEscapePolicy::CapillaryFree)
        out << ":eqmom-outlet-v1:" << static_cast<unsigned>(options.eqmom_escape_policy);
    if (options.height_coupling == MixtureVentedSurfaceOptions::HeightCoupling::CoupledPicard)
        out << ":coupled-picard-v1";
    else if (options.warm_start_height_iterations)
        out << ":warm-height-v2";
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
            using Mode = MixtureVentedSurfaceOptions::HeightCoupling;
            require(controls.height_coupling == Mode::Nested || controls.height_coupling == Mode::CoupledPicard,
                "Unknown vented height coupling policy.");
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
            receiver->sources.resize(ns);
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
        {controls.ambient_pressure, d_cap_faces, controls.escape_eqmom, controls.eqmom_escape_policy}, axis,
        options.body_acceleration);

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
                make_update(options, flow.state(), inventory, receiver->sources, escaped, global[2], global[3], 0.);
            d_model->initialize(update);
            d_receiver = std::move(receiver);
        });
}

Preview ReactingVentedSurface::preview(const Solver& flow, const ReactingMixtureOptions& options,
    const Solver::PlanarMotion& motion, double dt, const StageFlow& stage_flow) const
{
    const auto& controls = *options.vented_surface;
    const auto& mesh = *flow.mesh();
    const auto axis = static_cast<size_t>(motion.options().axis);
    const double bottom = motion.reference_geometry_edges()[axis].front();
    const auto& accepted = motion.diagnostics();
    HeightIteration search(
        controls, accepted.new_surface_elevation, motion.options().deformation_start_elevation.value_or(bottom));
    double elevation = search.initial(accepted, dt);
    const bool coupled = controls.height_coupling == MixtureVentedSurfaceOptions::HeightCoupling::CoupledPicard;
    const int budget = std::min(options.maximum_correctors, flow.options().maximum_correctors);
    auto step = search.coupled_step(controls);
    std::vector<LowMachHeightTiming> timings;
    for (int index = 0; index < controls.maximum_height_iterations; ++index)
    {
        LowMachHeightTiming timing{.elevation = elevation};
        const int start = step.evaluations;
        if (coupled && start >= budget)
            throw std::runtime_error("Coupled vented preview exhausted its shared corrector budget.");
        std::optional<Solver::Trial> staged;
        try
        {
            height_timing_detail::Scope scope(controls.collect_height_timings ? &timing : nullptr);
            height_timing_detail::Timer total(&LowMachHeightTiming::total_seconds);
            staged = stage_flow(elevation, coupled ? &step : nullptr);
        }
        catch (const vented_detail::ProjectedPressureOutsideDomain& failure)
        {
            // The planar transaction has already restored the accepted frame.
            step.response.clear();
            step.cap = {};
            step.screening.reset();
            const double next = search.retry(elevation, failure.volume_residual, index);
            if (next == elevation || index + 1 == controls.maximum_height_iterations)
                throw std::domain_error(failure.what());
            collective_local_validation(mesh, "Vented rejected height timing",
                [&]
                {
                    if (controls.collect_height_timings)
                    {
                        timing.correctors = failure.correctors;
                        timing.source_evaluations = failure.source_evaluations;
                        timings.push_back(timing);
                    }
                });
            elevation = next;
            continue;
        }
        if (!staged)
        {
            collective_local_validation(mesh, "Provisional vented height timing",
                [&]
                {
                    if (controls.collect_height_timings)
                    {
                        timing.correctors = timing.source_evaluations = step.evaluations - start;
                        timings.push_back(timing);
                    }
                });
            const double next = search.coupled_next(
                {elevation, step.residual}, step.screening, step.stable_response, step.cap.fraction);
            if (next == elevation)
                throw std::runtime_error("Coupled vented height correction stalled at its geometric bounds.");
            elevation = next;
            continue;
        }
        auto& candidate = *staged;
        const auto& statistics = candidate.diagnostics();
        const auto& volume = statistics.vented_surface.value();
        const auto inventory = global_gas_inventory(mesh, options, candidate.state(), candidate.integrated_sources());
        std::shared_ptr<Receiver> receiver;
        std::optional<PlanarFreeSurfaceModel::UpdatePreview> model;
        collective_local_validation(mesh, "Vented surface and receiver preview",
            [&]
            {
                if (controls.collect_height_timings)
                {
                    timing.correctors = statistics.correctors - start;
                    timing.source_evaluations = statistics.source_evaluations - start;
                    timings.push_back(timing);
                }
                receiver = std::make_shared<Receiver>(*d_receiver);
                std::vector<Sum> escaped(receiver->sources.size());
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
                const auto update = make_update(options, candidate.state(), inventory, receiver->sources, escaped,
                    volume.liquid_volume_m3, volume.gas_volume_m3, dt);
                model.emplace(d_model->previewUpdate(update));
            });

        const auto& surface = model->diagnostics();
        const double volume_tolerance = controls.coupling.volume_absolute_tolerance +
                                        controls.coupling.volume_relative_tolerance * volume.mesh_volume_m3;
        const double height_tolerance = controls.level_absolute_tolerance +
                                        controls.level_relative_tolerance * std::max(std::abs(elevation - bottom),
                                                                                std::abs(surface.pool_level - bottom));
        const double pressure_tolerance =
            controls.coupling.absolute_tolerance + controls.coupling.relative_tolerance * controls.ambient_pressure;
        if (std::abs(volume.volume_residual_m3) <= volume_tolerance &&
            std::abs(elevation - surface.pool_level) <= height_tolerance &&
            std::abs(volume.top_pressure_residual_pa) <= pressure_tolerance &&
            vented_detail::satisfies_flow_gates(flow.options(), statistics))
        {
            MixtureVentedSurfaceDiagnostics diagnostics;
            collective_local_validation(mesh, "Vented surface candidate validation after receiver preview",
                [&]
                {
                    const auto model_candidate = d_model->prepare_vented_update(*model);
                    diagnostics = {
                        model_candidate.d_diagnostics, index + 1, elevation, receiver->totals(), std::move(timings)};
                    if (controls.validate_preview)
                        controls.validate_preview(diagnostics);
                });
            return {std::move(candidate), {std::move(*model), std::move(receiver)}, std::move(diagnostics)};
        }
        const HeightPoint point{elevation, volume.volume_residual_m3};
        const auto next = coupled ? search.coupled_next(point) : search.next(point);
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

MixtureVentedSurfaceDiagnostics ReactingVentedSurface::checkpoint_diagnostics(
    const Checkpoint& checkpoint, int height_iterations, double geometry_elevation)
{
    return {checkpoint.model.d_diagnostics, height_iterations, geometry_elevation, checkpoint.receiver->totals()};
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

namespace
{
using IoWriter = coupled_restart_io::Writer;
using IoReader = coupled_restart_io::Reader;

// Distinct from any valid species count. Unmodified v14 receivers had only
// signed sums and could pass the surface gate only with zero net sources.
constexpr std::uint64_t gross_source_tag = 0x534f555243453031ULL; // SOURCE01

void write_population_map(IoWriter& w, const GasMolesByPopulation& pop)
{
    w.word(pop.size());
    for (const auto& [name, species] : pop)
    {
        w.text(name);
        w.string_double_map(species);
    }
}

GasMolesByPopulation read_population_map(IoReader& r)
{
    const std::size_t n = r.word();
    coupled_restart_io::require(
        n <= r.remaining.size() / (2 * coupled_restart_io::word_size), "Invalid vented population map.");
    GasMolesByPopulation out;
    for (std::size_t i = 0; i < n; ++i)
    {
        auto name = r.text();
        auto species = r.string_double_map();
        out.emplace(std::move(name), std::move(species));
    }
    return out;
}

void write_diagnostics(IoWriter& w, const FreeSurfaceDiagnostics& d)
{
    w.number(d.time);
    w.number(d.time_step);
    w.number(d.liquid_volume);
    w.number(d.submerged_bubble_volume);
    w.number(d.pool_volume);
    w.number(d.old_clear_level);
    w.number(d.clear_level);
    w.number(d.old_pool_level);
    w.number(d.pool_level);
    w.number(d.clear_level_rate);
    w.number(d.pool_level_rate);
    w.number(d.surface_area);
    w.number(d.overflow_volume);
    w.number(d.dryout_deficit);
    w.number(d.configured_level_underflow);
    w.number(d.configured_level_overflow);
    w.number(d.volume_closure_residual);
    w.number(d.normalized_volume_closure_residual);
    w.number(d.headspace.pressure);
    w.number(d.headspace.volume);
    w.number(d.headspace.temperature);
    w.number(d.headspace.total_moles);
    w.signed_int(d.nonlinear_iterations);
    w.number(d.nonlinear_residual);
    w.number(d.relative_level_change);
    w.flag(d.validity_warning);
    w.string_double_map(d.generated_gas_moles);
    w.string_double_map(d.consumed_gas_moles);
    w.flag(d.net_source_gas_moles.has_value());
    if (d.net_source_gas_moles)
        w.string_double_map(*d.net_source_gas_moles);
    w.string_double_map(d.dissolved_gas_moles);
    w.string_double_map(d.submerged_gas_moles);
    write_population_map(w, d.submerged_population_gas_moles);
    w.string_double_map(d.escaped_gas_moles_this_step);
    w.string_double_map(d.other_sink_gas_moles);
    w.string_double_map(d.headspace_gas_moles);
    w.string_double_map(d.vented_gas_moles);
    w.string_double_map(d.gas_closure_by_species);
    w.string_double_map(d.normalized_gas_closure_by_species);
    w.number(d.gas_closure_residual);
    w.number(d.normalized_gas_closure_residual);
}

FreeSurfaceDiagnostics read_diagnostics(IoReader& r)
{
    FreeSurfaceDiagnostics d{};
    d.time = r.number();
    d.time_step = r.number();
    d.liquid_volume = r.number();
    d.submerged_bubble_volume = r.number();
    d.pool_volume = r.number();
    d.old_clear_level = r.number();
    d.clear_level = r.number();
    d.old_pool_level = r.number();
    d.pool_level = r.number();
    d.clear_level_rate = r.number();
    d.pool_level_rate = r.number();
    d.surface_area = r.number();
    d.overflow_volume = r.number();
    d.dryout_deficit = r.number();
    d.configured_level_underflow = r.number();
    d.configured_level_overflow = r.number();
    d.volume_closure_residual = r.number();
    d.normalized_volume_closure_residual = r.number();
    d.headspace.pressure = r.number();
    d.headspace.volume = r.number();
    d.headspace.temperature = r.number();
    d.headspace.total_moles = r.number();
    d.nonlinear_iterations = r.signed_int();
    d.nonlinear_residual = r.number();
    d.relative_level_change = r.number();
    d.validity_warning = r.flag();
    d.generated_gas_moles = r.string_double_map();
    d.consumed_gas_moles = r.string_double_map();
    if (r.flag())
        d.net_source_gas_moles = r.string_double_map();
    d.dissolved_gas_moles = r.string_double_map();
    d.submerged_gas_moles = r.string_double_map();
    d.submerged_population_gas_moles = read_population_map(r);
    d.escaped_gas_moles_this_step = r.string_double_map();
    d.other_sink_gas_moles = r.string_double_map();
    d.headspace_gas_moles = r.string_double_map();
    d.vented_gas_moles = r.string_double_map();
    d.gas_closure_by_species = r.string_double_map();
    d.normalized_gas_closure_by_species = r.string_double_map();
    d.gas_closure_residual = r.number();
    d.normalized_gas_closure_residual = r.number();
    return d;
}

void write_escape_receipt(IoWriter& w, const Receipt& rec)
{
    w.number(rec.count);
    w.double_vector(rec.moments.moments);
    w.double_vector(rec.species_moles);
    w.number(rec.mass_kg);
    w.number(rec.internal_energy_J);
    w.number(rec.material_volume_m3);
    w.vector(rec.physical_momentum);
    w.vector(rec.drift_momentum);
    w.number(rec.boundary_pressure_work_J);
    w.number(rec.exported_enthalpy_J);
}

Receipt read_escape_receipt(IoReader& r, std::size_t species_count, std::size_t moment_width)
{
    Receipt rec{};
    rec.count = r.number();
    rec.moments.moments = r.double_vector();
    rec.species_moles = r.double_vector();
    require(rec.moments.moments.size() == moment_width && rec.species_moles.size() == species_count,
        "Vented receiver escape receipt dimensions disagree with family schema.");
    rec.mass_kg = r.number();
    rec.internal_energy_J = r.number();
    rec.material_volume_m3 = r.number();
    rec.physical_momentum = r.vector();
    rec.drift_momentum = r.vector();
    rec.boundary_pressure_work_J = r.number();
    rec.exported_enthalpy_J = r.number();
    return rec;
}
} // namespace

std::vector<std::byte> ReactingVentedSurface::serialize_state() const
{
    require(d_model && d_model->d_headspace && d_receiver, "Vented surface state is incomplete.");
    const auto* headspace = dynamic_cast<const VentedHeadspaceModel*>(d_model->d_headspace.get());
    require(headspace, "Vented surface portable restart requires the built-in vented headspace.");
    IoWriter w;
    w.number(d_initial_elevation);
    w.flag(d_model->d_initialized);
    w.number(d_model->d_initial_pool_level);
    w.string_double_map(d_model->d_initial_gas_moles);
    w.string_double_map(d_model->d_committed_escaped_moles);
    w.word(d_model->d_committed_escape_sums.size());
    for (const auto& [name, sum] : d_model->d_committed_escape_sums)
    {
        w.text(name);
        w.compensated_sum_long_double(sum);
    }
    write_diagnostics(w, d_model->d_diagnostics);
    const auto& hs = headspace->state();
    w.number(hs.pressure);
    w.number(hs.volume);
    w.number(hs.temperature);
    w.number(hs.total_moles);
    w.word(headspace->d_vented_sums.size());
    for (const auto& [name, sum] : headspace->d_vented_sums)
    {
        w.text(name);
        w.compensated_sum_long_double(sum);
    }

    const auto& diagnostics = d_model->d_diagnostics;
    const bool gross = !diagnostics.generated_gas_moles.empty() || !diagnostics.consumed_gas_moles.empty();
    if (gross)
        w.word(gross_source_tag);
    w.word(d_receiver->sources.size());
    for (const auto& source : d_receiver->sources)
    {
        w.compensated_sum_double(source.net);
        if (gross)
        {
            w.compensated_sum_double(source.generated);
            w.compensated_sum_double(source.consumed);
        }
    }
    w.word(d_receiver->families.size());
    for (const auto& fam : d_receiver->families)
    {
        w.flag(fam.has_value());
        if (!fam)
            continue;
        w.word(fam->species.size());
        w.word(fam->moments.size());
        write_escape_receipt(w, fam->total);
        for (const auto& s : fam->species)
            w.compensated_sum_double(s);
        for (const auto& m : fam->moments)
            w.compensated_sum_double(m);
        w.compensated_sum_double(fam->count);
        w.compensated_sum_double(fam->mass);
        w.compensated_sum_double(fam->energy);
        w.compensated_sum_double(fam->volume);
        w.compensated_sum_double(fam->pressure_work);
        w.compensated_sum_double(fam->enthalpy);
        for (const auto& m : fam->momentum)
            w.compensated_sum_double(m);
        for (const auto& d : fam->drift)
            w.compensated_sum_double(d);
    }
    return std::move(w.bytes);
}

Checkpoint ReactingVentedSurface::prepare_restore_state(
    std::span<const std::byte> payload, const SpeciesCatalog& catalog) const
{
    require(d_model && d_model->d_headspace && d_receiver, "Vented surface receiver is uninitialized.");
    require(d_model->d_headspace->mode() == HeadspaceMode::Vented,
        "Vented surface portable restore requires Vented headspace mode.");
    IoReader r(payload);
    const double init_elev = r.number();
    require(init_elev == d_initial_elevation, "Vented surface initial elevation differs from receiver.");

    PlanarFreeSurfaceModel::StateSnapshot snap;
    snap.d_owner = d_model.get();
    snap.d_initialized = r.flag();
    snap.d_initial_pool_level = r.number();
    snap.d_initial_gas_moles = r.string_double_map();
    snap.d_committed_escaped_moles = r.string_double_map();
    const std::size_t sum_count = r.word();
    require(sum_count <= r.remaining.size() / (5 * coupled_restart_io::word_size),
        "Invalid vented surface committed escape sum table.");
    for (std::size_t i = 0; i < sum_count; ++i)
    {
        auto name = r.text();
        auto s = r.compensated_sum_long_double();
        snap.d_committed_escape_sums.emplace(std::move(name), s);
    }
    snap.d_diagnostics = read_diagnostics(r);

    HeadspaceState hs{};
    hs.pressure = r.number();
    hs.volume = r.number();
    hs.temperature = r.number();
    hs.total_moles = r.number();
    require(hs.total_moles == 0., "Vented headspace state contains retained gas moles.");
    auto fresh_headspace = std::make_unique<VentedHeadspaceModel>(d_model->d_headspace->options());
    fresh_headspace->initialize(snap.d_diagnostics.pool_volume, hs.temperature);
    fresh_headspace->commit(hs, {});
    const std::size_t headspace_sum_count = r.word();
    require(headspace_sum_count <= r.remaining.size() / (5 * coupled_restart_io::word_size),
        "Invalid vented headspace escape sum table.");
    for (std::size_t i = 0; i < headspace_sum_count; ++i)
    {
        auto name = r.text();
        const auto sum = r.compensated_sum_long_double();
        const double rounded = detail::binary64::storage_sum(sum.components()).value();
        require(nonnegative(rounded), "Invalid vented headspace species inventory.");
        require(fresh_headspace->d_vented_sums.emplace(name, sum).second, "Duplicate vented headspace species.");
        fresh_headspace->d_vented_moles.emplace(std::move(name), rounded);
    }
    snap.d_headspace = std::move(fresh_headspace);
    snap.d_update_generation = d_model->d_update_generation + 1;

    auto receiver = std::make_shared<Receiver>();
    const auto tag_or_count = r.word();
    const bool gross = tag_or_count == gross_source_tag;
    const auto ns = gross ? r.word() : tag_or_count;
    require(
        ns == d_receiver->sources.size() && ns == catalog.species().size(), "Vented receiver species layout differs.");
    receiver->sources.resize(ns);
    for (auto& source : receiver->sources)
    {
        source.net = r.compensated_sum_double();
        if (gross)
        {
            source.generated = r.compensated_sum_double();
            source.consumed = r.compensated_sum_double();
        }
    }
    const auto& diagnostics = snap.d_diagnostics;
    FreeSurfaceUpdate update;
    update.liquid_volume_at_pressure = [&](double) { return diagnostics.liquid_volume; };
    update.bubble_volume_at_pressure = [&](double) { return diagnostics.submerged_bubble_volume; };
    update.time = diagnostics.time;
    update.time_step = diagnostics.time_step;
    report_sources(update.gas, catalog, receiver->sources);
    require(gross == (!diagnostics.generated_gas_moles.empty() || !diagnostics.consumed_gas_moles.empty()) &&
                update.gas.generated_moles == diagnostics.generated_gas_moles &&
                update.gas.consumed_moles == diagnostics.consumed_gas_moles &&
                update.gas.net_source_moles == diagnostics.net_source_gas_moles,
        "Vented receiver gas sources differ from archived diagnostics.");
    // Recheck the physical balance even if a resealed image changes the
    // diagnostics and accumulators together. The saved headspace already
    // contains the last escape, so this replay has no new escape packet.
    update.gas.dissolved_moles = diagnostics.dissolved_gas_moles;
    update.gas.submerged_moles = diagnostics.submerged_gas_moles;
    update.gas.other_sink_moles = diagnostics.other_sink_gas_moles;
    detail::planar_free_surface::validate_update(update, false, snap.d_initial_gas_moles);
    (void) detail::planar_free_surface::make_diagnostics(
        {diagnostics.liquid_volume, diagnostics.submerged_bubble_volume, 0., hs}, update, false,
        {*d_model->d_volume_map, *snap.d_headspace, d_model->d_coupling, diagnostics, snap.d_initial_gas_moles,
            snap.d_initial_pool_level, d_model->d_validity_warning_relative_level_change,
            d_model->d_configured_level_underflow, d_model->d_configured_level_overflow});

    const std::size_t n_fam = r.word();
    require(n_fam == d_receiver->families.size(), "Vented receiver family count differs.");
    receiver->families.resize(n_fam);
    for (std::size_t a = 0; a < n_fam; ++a)
    {
        const bool present = r.flag();
        require(present == d_receiver->families[a].has_value(), "Vented receiver family presence differs.");
        if (!present)
            continue;
        const std::size_t sp = r.word();
        const std::size_t mw = r.word();
        require(sp == d_receiver->families[a]->species.size() && mw == d_receiver->families[a]->moments.size(),
            "Vented receiver family dimensions differ.");
        auto& dst = receiver->families[a].emplace(sp, mw);
        dst.total = read_escape_receipt(r, sp, mw);
        const auto& total = dst.total;
        require(nonnegative(total.count) && nonnegative(total.mass_kg) && nonnegative(total.material_volume_m3) &&
                    nonnegative(total.boundary_pressure_work_J) &&
                    std::ranges::all_of(total.species_moles, nonnegative),
            "Invalid vented receiver count, species, mass, volume or ambient work.");
        // The diagnostic and the next increment must refer to exactly the same inventory.
        // Keep both components, including corrections below one ULP of the rounded total.
        const auto read_sum = [&](double expected)
        {
            const auto sum = r.compensated_sum_double();
            require(sum.value() == expected, "Vented receiver total differs from its compensated inventory.");
            return sum;
        };
        for (size_t s = 0; s < sp; ++s)
            dst.species[s] = read_sum(total.species_moles[s]);
        for (size_t k = 0; k < mw; ++k)
            dst.moments[k] = read_sum(total.moments.moments[k]);
        dst.count = read_sum(total.count);
        dst.mass = read_sum(total.mass_kg);
        dst.energy = read_sum(total.internal_energy_J);
        dst.volume = read_sum(total.material_volume_m3);
        dst.pressure_work = read_sum(total.boundary_pressure_work_J);
        dst.enthalpy = read_sum(total.exported_enthalpy_J);
        for (size_t axis = 0; axis < 3; ++axis)
            dst.momentum[axis] = read_sum(total.physical_momentum.component(axis));
        for (size_t axis = 0; axis < 3; ++axis)
            dst.drift[axis] = read_sum(total.drift_momentum.component(axis));
    }
    require(r.remaining.empty(), "Trailing bytes in vented surface portable restart state.");
    return {std::move(snap), std::move(receiver)};
}

void ReactingVentedSurface::publish(Checkpoint&& candidate) noexcept
{
    d_model->publish_state(std::move(candidate.model));
    d_receiver = std::move(candidate.receiver);
}
} // namespace SimpleFluid::Reacting::reacting_surface_detail
