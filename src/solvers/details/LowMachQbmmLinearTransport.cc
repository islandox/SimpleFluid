/** @file LowMachQbmmLinearTransport.cc
 *  @brief Orchestration and interval receipts for realizable linear SSPRK2 transport.
 */
#include "solvers/details/LowMachQbmmLinearTransportDetail.hh"

#include "FVM/ALEControlVolumeState.hh"
#include "solvers/details/LowMachQbmmCapillaryRecovery.hh"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace SimpleFluid::Reacting::qbmm_linear_detail
{
using namespace qbmm_explicit_detail;
using namespace implementation;

namespace
{
void setup_transport(const TransportInputs& inputs, const Flow::State& candidate,
    const std::vector<std::vector<double>>& accepted_material_volumes, TransportLayout& layout, StageWorkspace& work,
    TransportResult& result)
{
    const auto& mesh = inputs.mesh;
    const auto& options = inputs.options;
    const auto& accepted = inputs.accepted;
    const auto& thermodynamic_guess = inputs.guess;
    auto& phases = layout.phases;
    auto& columns = layout.columns;
    validate(mesh, "QBMM linear transport setup",
        [&]
        {
            require(accepted.cells.size() == inputs.nc && candidate.cells.size() == inputs.nc &&
                        thermodynamic_guess.cells.size() == inputs.nc && accepted_material_volumes.size() == inputs.nc,
                "QBMM linear owned-cell layout differs.");
            require(std::isfinite(inputs.dt) && inputs.dt > 0 && inputs.cap > 0 && inputs.cap <= .5 &&
                        inputs.max_substeps > 0,
                "Invalid QBMM linear interval or CFL policy.");
            require(inputs.tvd_mc || inputs.slope_limiter == QbmmModelOptions::LinearSlopeLimiter::RealizabilityOnly,
                "Invalid QBMM linear slope limiter.");
            require(inputs.supplied_slip || inputs.velocity == QbmmModelOptions::Velocity::SharedCarrier,
                "QBMM linear transport requires shared carrier or supplied phase slip.");
            for (size_t p = 0; p < inputs.np; ++p)
                if (options.qbmm_families[p])
                {
                    const size_t width = FirstSpecies + options.qbmm_families[p]->catalog().species().size();
                    require(phases.empty() || columns.block == width, "QBMM linear family catalog sizes differ.");
                    columns.block = width;
                    phases.push_back(p);
                }
            require(!phases.empty(), "QBMM linear mode has no bound phase.");
            if (qbmm_detail::active_capillarity(options))
            {
                auto& capillary_cell = work.trace_scratch.capillary_cell;
                capillary_cell.phases.resize(inputs.np);
                capillary_cell.phase_numbers.resize(inputs.np);
                capillary_cell.qbmm_shape.resize(inputs.np);
                for (const auto phase : phases)
                    if (qbmm_detail::active_capillary_family(options, phase))
                    {
                        capillary_cell.phases[phase].moles.resize(columns.block - FirstSpecies);
                        capillary_cell.phase_numbers[phase].emplace();
                        capillary_cell.qbmm_shape[phase].emplace();
                    }
            }
            result.owned_flux.resize(inputs.np);
            result.integrated_faces.resize(inputs.nf);
            result.advected_material_volumes = accepted_material_volumes;
            work.faces.resize(inputs.nf * phases.size());
            work.volumes.resize(inputs.nc * phases.size());
            work.before.resize(columns.block);
            work.after.resize(columns.block);
            work.second_euler.resize(columns.block);
            work.stage_transfer.resize(columns.block);
            work.step.resize(inputs.nc * phases.size() * columns.block);
            for (const auto p : phases)
                result.owned_flux[p].resize(inputs.nf);
            for (auto& face : work.faces)
                for (auto& direction : face.direction)
                    direction.resize(columns.block);
            for (size_t c = 0; c < inputs.nc; ++c)
            {
                require(
                    accepted_material_volumes[c].size() == inputs.np, "QBMM linear material-volume layout differs.");
                for (size_t a = 0; a < phases.size(); ++a)
                {
                    const double volume = accepted_material_volumes[c][phases[a]];
                    require(std::isfinite(volume) && volume >= 0, "Invalid QBMM linear accepted material volume.");
                    auto& cell = work.volumes[c * phases.size() + a];
                    cell.work_volume += volume;
                    cell.gross_volume += volume;
                }
            }
        });
}

void agree_transport_layout(const TransportInputs& inputs, size_t corrector, const TransportLayout& layout)
{
    const auto& mesh = inputs.mesh;
    const auto& options = inputs.options;
    const auto& phases = layout.phases;
    // These maps and exchange buffers are private to one corrector and its
    // fixed family/catalog order. Each stage overwrites them before use.
    collective_detail::require_uniform_value(mesh, corrector, "QBMM linear corrector index");
    collective_detail::require_uniform_value(mesh, static_cast<int>(inputs.limiter), "QBMM linear trace limiter");
    collective_detail::require_uniform_value(mesh, static_cast<int>(inputs.slope_limiter), "QBMM linear slope limiter");
    collective_detail::require_uniform_value(mesh, inputs.dt, "QBMM linear requested interval");
    collective_detail::require_uniform_value(mesh, inputs.cap, "QBMM linear CFL cap");
    collective_detail::require_uniform_value(mesh, inputs.max_substeps, "QBMM linear substep cap");
    collective_detail::require_uniform_value(mesh, phases.size(), "QBMM linear family count");
    for (const auto phase : phases)
    {
        const auto& family = *options.qbmm_families[phase];
        collective_detail::require_uniform_value(mesh, phase, "QBMM linear phase index");
        collective_detail::require_uniform_value(mesh, family.fingerprint(), "QBMM linear family fingerprint");
        collective_detail::require_uniform_value(
            mesh, family.catalog().fingerprint(), "QBMM linear catalog fingerprint");
    }
}

void allocate_stage_buffers(const TransportInputs& inputs, const TransportLayout& layout,
    const Teuchos::RCP<const Map>& owned_cells, const Teuchos::RCP<const Map>& overlap_cells,
    const Teuchos::RCP<const Map>& owned_faces, const Teuchos::RCP<const Map>& overlap_faces, ExchangeBuffers& buffers)
{
    const auto& phases = layout.phases;
    const auto& columns = layout.columns;
    validate(inputs.mesh, "QBMM linear owner/ghost buffers",
        [&]
        {
            buffers.stocks.emplace(buffers.cell_import, owned_cells, overlap_cells, phases.size() * columns.block);
            buffers.packets.emplace(
                buffers.face_import, owned_faces, overlap_faces, phases.size() * sides * columns.block);
            buffers.donor_traces.emplace(overlap_faces, phases.size() * sides * columns.width());
            buffers.canonical_traces.emplace(owned_faces, phases.size() * sides * columns.width());
            if (inputs.supplied_slip)
            {
                buffers.drifts.emplace(buffers.cell_import, owned_cells, overlap_cells, phases.size() * dimensions);
                buffers.supplied_rates[0].emplace(buffers.face_import, owned_faces, overlap_faces, phases.size() * 2);
                if (inputs.planar)
                    buffers.supplied_rates[1].emplace(
                        buffers.face_import, owned_faces, overlap_faces, phases.size() * 2);
            }
        });
}

void publish_interval(const TransportInputs& inputs, const TransportLayout& layout, const Flow::State& candidate,
    const std::vector<std::vector<double>>& accepted_material_volumes, const FaceRates& transport_flux,
    const StageWorkspace& work, TransportResult& result)
{
    const auto& mesh = inputs.mesh;
    const auto& options = inputs.options;
    const auto& accepted = inputs.accepted;
    const auto& comm = inputs.comm;
    const auto& phases = layout.phases;
    const auto& columns = layout.columns;
    validate(mesh, "QBMM linear interval receipts and work volumes",
        [&]
        {
            Accumulator interval;
            interval += inputs.dt;
            for (const auto h : result.substep_durations)
                interval += -h;
            require(interval.value() == 0., "QBMM linear substeps do not cover the requested interval exactly.");
            for (size_t c = 0; c < inputs.nc; ++c)
                for (size_t a = 0; a < phases.size(); ++a)
                {
                    const auto phase = phases[a];
                    const auto& cell = work.volumes[c * phases.size() + a];
                    const auto& state = candidate.cells[c];
                    if (*state.phase_numbers[phase] == 0)
                    {
                        const bool valid_volume = relative_difference(cell.work_volume.value(),
                                                      cell.gross_volume.value()) <= 2 * qbmm_reconstruction_tolerance;
                        require(state.phases[phase].internal_energy == 0 && valid_volume,
                            "An empty QBMM linear endpoint has inconsistent energy or work volume.");
                        result.advected_material_volumes[c][phase] = 0.;
                    }
                    else
                    {
                        require(cell.work_volume.value() > 0., "QBMM linear material work volume is nonpositive.");
                        result.advected_material_volumes[c][phase] = represented(cell.work_volume);
                    }
                }
            for (size_t f = 0; f < inputs.nf; ++f)
            {
                Accumulator forward, backward, net_mass, theta, slip, material_volume;
                std::array<Accumulator, dimensions> drift;
                for (size_t a = 0; a < phases.size(); ++a)
                {
                    const auto& interval = work.faces[f * phases.size() + a];
                    forward.append(interval.momentum[0][Mass]);
                    const auto [negative_mass, correction] = interval.momentum[1][Mass].components();
                    backward += -negative_mass;
                    backward += -correction;
                    net_mass.append(interval.momentum[0][Mass]);
                    net_mass.append(interval.momentum[1][Mass]);
                    theta.append(interval.theta);
                    slip.append(interval.slip);
                    material_volume.append(interval.direction[0][W]);
                    material_volume.append(interval.direction[1][W]);
                    if (inputs.supplied_slip)
                        for (size_t axis = 0; axis < dimensions; ++axis)
                        {
                            drift[axis].append(interval.momentum[0][DriftMomentum + axis]);
                            drift[axis].append(interval.momentum[1][DriftMomentum + axis]);
                        }
                    result.owned_flux[phases[a]][f] =
                        face_receipt(interval, inputs.dt, transport_flux.carrier(static_cast<LO>(f)));
                }
                auto& physical = result.integrated_faces[f];
                physical.forward_mass = rounded_rate(forward);
                physical.backward_mass = rounded_rate(backward);
                physical.net_mass = rounded_rate(net_mass);
                physical.theta = rounded_rate(theta);
                physical.slip = rounded_rate(slip);
                physical.material_volume = rounded_rate(material_volume);
                for (size_t axis = 0; axis < dimensions; ++axis)
                    physical.drift[axis] = rounded_rate(drift[axis]);
            }
            result.local_caloric_transport_magnitude = represented(work.caloric);
            result.local_energy_transport_magnitude = represented(work.energy);
        });
    validate_closed_balances(
        mesh, options, accepted, candidate, phases, columns.block, accepted_material_volumes, result);
    result.maximum_stage_residual = maximum(comm, result.maximum_stage_residual);
    result.maximum_step_residual = maximum(comm, result.maximum_step_residual);
    result.maximum_species_residual = maximum(comm, result.maximum_species_residual);
    result.maximum_population_residual = maximum(comm, result.maximum_population_residual);
    result.maximum_shape_residual = maximum(comm, result.maximum_shape_residual);
    result.maximum_energy_residual = maximum(comm, result.maximum_energy_residual);
    if (inputs.tvd_mc)
    {
        unsigned long long global_returned = 0;
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &work.returned_packets, &global_returned);
        result.upstream_returned_packets = global_returned;
    }
}
} // namespace

TransportResult transport(const SP<const Flow::Mesh>& grid, const Flow::Options& options, const Flow::State& accepted,
    const Flow::State& thermodynamic_guess, Flow::State& candidate, const Flow::Traits::scalar_face_type& carrier_flux,
    const std::vector<std::vector<double>>& accepted_material_volumes, double dt, size_t corrector,
    TraceLimiter limiter, const PlanarTransportGeometry* planar)
{
    const auto& mesh = *grid;
    const auto owned_cells = mesh.owned_cell_map(), overlap_cells = mesh.overlap_cell_map();
    const auto owned_faces = mesh.owned_face_map(), overlap_faces = mesh.overlap_face_map();
    const auto& comm = *owned_cells->getComm();
    const size_t nc = mesh.num_owned_cells(), nf = mesh.num_owned_faces(), np = options.qbmm_families.size();
    const double cap = options.qbmm_model.linear_cfl;
    const int max_substeps = options.qbmm_model.maximum_linear_substeps;
    const auto slope_limiter = options.qbmm_model.linear_slope_limiter;
    const bool tvd_mc = slope_limiter == QbmmModelOptions::LinearSlopeLimiter::TvdMc;
    const auto velocity = options.qbmm_model.velocity;
    const bool supplied_slip = velocity == QbmmModelOptions::Velocity::SuppliedPhaseSlip;

    collective_detail::require_uniform_value(mesh, int(planar != nullptr), "QBMM linear planar transport selection");
    collective_detail::require_uniform_value(mesh, int(velocity), "QBMM linear velocity selection");
    if (planar)
        planar->ale.validate(mesh, dt);

    const TransportInputs inputs{mesh, options, accepted, thermodynamic_guess, comm, planar, nc, nf, np, dt, cap,
        max_substeps, limiter, slope_limiter, velocity, tvd_mc, supplied_slip};
    StencilWorkspace stencils(carrier_flux);
    TransportResult result;
    TransportLayout layout{.columns = {.block = 0, .supplied_slip = supplied_slip}};
    StageWorkspace work;
    setup_transport(inputs, candidate, accepted_material_volumes, layout, work, result);
    agree_transport_layout(inputs, corrector, layout);

    ExchangeBuffers buffers(owned_cells, overlap_cells, owned_faces, overlap_faces);
    allocate_stage_buffers(inputs, layout, owned_cells, overlap_cells, owned_faces, overlap_faces, buffers);
    prepare_face_rates(inputs, layout, owned_faces, overlap_faces, buffers, stencils.flux);
    initialize_stencils(inputs, layout, buffers, stencils, work.trace_scratch);
    run_ssprk2(inputs, layout, candidate, buffers, stencils, work, result);
    publish_interval(inputs, layout, candidate, accepted_material_volumes, stencils.flux, work, result);
    return result;
}
} // namespace SimpleFluid::Reacting::qbmm_linear_detail
