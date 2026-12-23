/** @file LowMachQbmmLinearStages.cc
 *  @brief Canonical face packets, Euler endpoints, and SSPRK2 integration.
 */
#include "solvers/details/LowMachQbmmLinearTransportDetail.hh"

#include "solvers/details/LowMachQbmmCapillaryRecovery.hh"
#include "solvers/details/LowMachQbmmLawInputs.hh"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace SimpleFluid::Reacting::qbmm_linear_detail::implementation
{
using namespace qbmm_explicit_detail;

namespace
{
void cell_block(const QbmmPopulationSchema& family, const Flow::CellState& stock, size_t phase, Block& block)
{
    const auto& thermal = stock.phases[phase];
    const auto moments = qbmm_cell_moments(family, qbmm_native_law_detail::kinetic_cell_view(family, stock, phase));
    std::copy(moments.begin(), moments.end(), block.begin());
    block[U] = thermal.internal_energy;
    std::ranges::copy(thermal.moles, block.begin() + FirstSpecies);
    block[W] = 0.;
}

double material_volume(double mass, double density)
{
    return qbmm_detail::product({mass}, density);
}

template<class View>
void stage_stocks(const Flow::Options& options, const Flow::State& stage, const std::vector<size_t>& phases,
    size_t width, const View& values, Block& block)
{
    for (size_t c = 0; c < stage.cells.size(); ++c)
        for (size_t a = 0; a < phases.size(); ++a)
        {
            const auto cell = static_cast<LO>(c);
            const auto& family = *options.qbmm_families[phases[a]];
            cell_block(family, stage.cells[c], phases[a], block);
            check_realizable(family, block, "stage cell stock");
            for (size_t q = 0; q < width; ++q)
                values(cell, a * width + q) = block[q];
        }
}

template<class Traces, class Packets>
void stage_packets(const Mesh& mesh, const Flow::Options& options, const FaceRates& flux,
    const std::vector<size_t>& phases, const TraceColumns& columns, const Traces& traces, const Packets& packets,
    std::vector<FaceInterval>& intervals, Accumulator& caloric, Accumulator& energy, double h, bool tvd_mc,
    unsigned long long& returned_packets, Block& trace, Block& transfer)
{
    for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
    {
        const auto face = static_cast<LO>(f);
        const bool wall = mesh.is_geometry_exterior_face(face);
        for (size_t a = 0; a < phases.size(); ++a)
        {
            const double phi = flux.rate(face, a);
            const double normal_slip = flux.slip(face, a);
            const auto phase = phases[a];
            const auto& family = *options.qbmm_families[phase];
            const bool capillary = qbmm_detail::active_capillary_family(options, phase);
            auto& interval = intervals[f * phases.size() + a];
            for (size_t side = 0; side < sides; ++side)
            {
                const double sign = side == 0 ? 1. : -1.;
                const double outward = sign * phi;
                const bool selected = !wall && outward >= 0;
                const size_t first = (a * sides + side) * columns.width();
                const double marker = traces(face, first + columns.marker());
                const bool returned =
                    tvd_mc && selected && outward > 0 && marker == packet_marker_value(LinearPacketMarker::Returned);
                require(returned || marker == packet_marker_value(
                                                  selected ? LinearPacketMarker::Sent : LinearPacketMarker::Empty),
                    "QBMM linear face has no unique certified donor trace.");
                // The canonical owner publishes zeros for both cells and counts
                // one return, independent of which rank owns the donor.
                returned_packets += returned;
                std::ranges::fill(transfer, 0.);
                if (selected && !returned)
                {
                    read_block(traces, face, first, trace);
                    check_realizable(family, trace, "face trace");
                    if (trace[H0] != 0)
                    {
                        const auto donor_volume = traces(face, first + columns.volume());
                        // Tied relative rates supply two half-branch derivatives
                        // to the anchor without withdrawing any stock.
                        double density = 0.;
                        if (capillary)
                        {
                            const auto theta = traces(face, first + columns.capillary_theta());
                            require(
                                std::isfinite(theta) && theta > 0., "Invalid QBMM linear capillary face derivative.");
                            interval.theta += theta;
                            if (normal_slip != 0.)
                                interval.slip.append(qbmm_detail::product_terms({theta, normal_slip}));
                        }
                        else
                        {
                            density = traces(face, first + columns.density());
                            require(std::isfinite(density) && density > 0, "Invalid QBMM linear face EOS density.");
                            const auto trace_mass = material_mass(family, moles(trace));
                            const double stage_weight = outward == 0. ? .25 : .5;
                            interval.theta.append(qbmm_detail::product_terms(
                                {trace_mass, h, stage_weight}, donor_volume, qbmm_reconstruction_tolerance, density));
                            if (normal_slip != 0.)
                                interval.slip.append(
                                    qbmm_detail::product_terms({trace_mass, h, stage_weight, normal_slip}, donor_volume,
                                        qbmm_reconstruction_tolerance, density));
                        }
                        if (outward > 0.)
                        {
                            withdrawal(family, trace, h, outward, donor_volume, transfer);
                            const auto mass = material_mass(family, moles(transfer));
                            if (capillary)
                            {
                                // Use the same physical packet certified by the donor limiter.
                                transfer[W] = trace[W];
                                require(std::isfinite(transfer[W]) && transfer[W] > 0.,
                                    "Invalid QBMM linear capillary face withdrawal.");
                                caloric.append(
                                    qbmm_detail::product_terms({traces(face, first + columns.caloric()), .5}));
                            }
                            else
                            {
                                transfer[W] = represented(material_volume(mass, density));
                                caloric.append(
                                    qbmm_detail::product_terms({mass, traces(face, first + columns.caloric()), .5}));
                            }
                            interval.momentum[side][Mass].append(qbmm_detail::product_terms({mass, sign * .5}));
                            for (size_t axis = 0; axis < dimensions; ++axis)
                                interval.momentum[side][CarrierMomentum + axis].append(qbmm_detail::product_terms(
                                    {mass, traces(face, first + columns.carrier() + axis), sign * .5}));
                            if (columns.supplied_slip)
                                for (size_t axis = 0; axis < dimensions; ++axis)
                                    interval.momentum[side][DriftMomentum + axis].append(qbmm_detail::product_terms(
                                        {mass, traces(face, first + columns.drift() + axis), sign * .5}));
                            energy += .5 * std::abs(transfer[U]);
                        }
                    }
                }
                for (size_t q = 0; q < columns.block; ++q)
                {
                    packets(face, (a * sides + side) * columns.block + q) = transfer[q];
                    interval.direction[side][q].append(qbmm_detail::product_terms({sign * .5, transfer[q]}));
                }
            }
        }
    }
}

double balance(double before, double after, Accumulator defect, const Accumulator& gross, double tolerance)
{
    defect += before;
    defect += -after;
    const auto gross_value = gross.value();
    double scale = gross_value + std::abs(before) + std::abs(after);
    auto change = defect.value();
    if (std::isinf(scale) && std::isfinite(gross_value))
    {
        scale = std::scalbn(gross_value, -2) + std::scalbn(std::abs(before), -2) + std::scalbn(std::abs(after), -2);
        change = std::scalbn(change, -2);
    }
    const double normalized = relative_difference(change, scale) / tolerance;
    require(normalized <= 1., "QBMM linear transport fails its represented cell/face balance.");
    return normalized;
}

void record_residual(TransportResult& result, size_t channel, double residual)
{
    if (channel == H0)
        result.maximum_population_residual = std::max(result.maximum_population_residual, residual);
    else if (channel == H2 || channel == H3)
        result.maximum_shape_residual = std::max(result.maximum_shape_residual, residual);
    else if (channel == U)
        result.maximum_energy_residual = std::max(result.maximum_energy_residual, residual);
    else if (channel == H1 || channel >= FirstSpecies)
        result.maximum_species_residual = std::max(result.maximum_species_residual, residual);
}

template<class Packets>
void apply_stage(const Mesh& mesh, const Flow::Options& options, Flow::State& stage, const std::vector<size_t>& phases,
    size_t width, const Packets& packets, std::vector<StepTransfer>& step, TransportResult& result, Block& before,
    Block& after, std::vector<StepTransfer>& stage_transfer)
{
    const double tolerance = options.conservation_relative_tolerance;
    for (size_t c = 0; c < stage.cells.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        for (size_t a = 0; a < phases.size(); ++a)
        {
            const auto phase = phases[a];
            const auto& family = *options.qbmm_families[phase];
            cell_block(family, stage.cells[c], phase, before);
            std::ranges::fill(stage_transfer, StepTransfer{});
            for (const auto face : mesh.faces(cell))
            {
                const size_t side = mesh.owner_cell(face) == cell ? 0 : 1;
                const size_t out = (a * sides + side) * width, in = (a * sides + 1 - side) * width;
                for (size_t q = 0; q < width; ++q)
                {
                    const double incoming = packets(face, in + q), outgoing = packets(face, out + q);
                    stage_transfer[q].add(incoming, 1.);
                    stage_transfer[q].add(outgoing, -1.);
                    auto& average = step[(c * phases.size() + a) * width + q];
                    average.add(incoming, .5);
                    average.add(outgoing, -.5);
                }
            }
            if (stage_transfer[H0].gross.value() == 0.)
                continue;
            // The donor owner certified the part retained after these same
            // represented outgoing packets. Incoming packets are nonnegative
            // measures. Apply their sum in canonical extensive stock units.
            for (size_t q = 0; q < width; ++q)
            {
                if (q == H1 || q == W)
                    continue;
                auto endpoint = stage_transfer[q].net;
                endpoint += before[q];
                after[q] = represented(endpoint);
            }
            check_realizable(family, after, "forward-Euler endpoint");
            for (size_t q = 0; q < width; ++q)
                if (q != W)
                {
                    const double residual =
                        balance(before[q], after[q], stage_transfer[q].net, stage_transfer[q].gross, tolerance);
                    result.maximum_stage_residual = std::max(result.maximum_stage_residual, residual);
                    record_residual(result, q, residual);
                }
            store_block(stage.cells[c], phase, after);
        }
    }
}

void complete_substep(const Flow::Options& options, const Flow::State& start, Flow::State& stage,
    const std::vector<size_t>& phases, size_t width, const std::vector<StepTransfer>& step,
    std::vector<CellInterval>& volumes, TransportResult& result, Block& before, Block& second_euler, Block& after)
{
    const double tolerance = options.conservation_relative_tolerance;
    for (size_t c = 0; c < stage.cells.size(); ++c)
        for (size_t a = 0; a < phases.size(); ++a)
        {
            const auto phase = phases[a];
            const auto& family = *options.qbmm_families[phase];
            cell_block(family, start.cells[c], phase, before);
            cell_block(family, stage.cells[c], phase, second_euler);
            const auto base = (c * phases.size() + a) * width;
            // Evaluate the conservative form of SSPRK2 directly, rounding
            // the accepted stock once after both actual face increments.
            // The convex stage average is checked independently below.
            for (size_t q = 0; q < width; ++q)
                if (q != H1 && q != W)
                {
                    auto update = step[base + q].net;
                    update += before[q];
                    after[q] = represented(update);
                }
            check_realizable(family, after, "SSPRK2 endpoint");
            for (size_t q = 0; q < width; ++q)
                if (q != W)
                {
                    const auto& transfer = step[base + q];
                    Accumulator half_change;
                    const double first = before[q], second = second_euler[q];
                    if (std::signbit(first) == std::signbit(second))
                        half_change += .5 * (second - first);
                    else
                    {
                        half_change += -.5 * first;
                        half_change += .5 * second;
                    }
                    const double residual =
                        std::max(balance(before[q], after[q], transfer.net, transfer.gross, tolerance),
                            balance(before[q], after[q], half_change, transfer.gross, tolerance));
                    result.maximum_step_residual = std::max(result.maximum_step_residual, residual);
                    record_residual(result, q, residual);
                }
            auto& volume = volumes[c * phases.size() + a];
            volume.work_volume.append(step[base + W].net);
            if (qbmm_detail::active_capillary_family(options, phase) && after[H0] > 0)
                require(volume.work_volume.value() >= 0,
                    "QBMM linear capillary work volume is inconsistent with the transported stock.");
            volume.gross_volume.append(step[base + W].gross);
            store_block(stage.cells[c], phase, after);
        }
}

void euler_stage(const TransportInputs& inputs, const TransportLayout& layout, Flow::State& candidate,
    ExchangeBuffers& buffers, StencilWorkspace& stencils, StageWorkspace& work, TransportResult& result, double h,
    int rk_stage)
{
    const auto& mesh = inputs.mesh;
    const auto& options = inputs.options;
    const auto& phases = layout.phases;
    const auto& columns = layout.columns;
    const auto& transport_flux = stencils.flux;
    auto& trace_scratch = work.trace_scratch;
    const auto& accepted = inputs.accepted;
    const auto& thermodynamic_guess = inputs.guess;
    validate(mesh, "QBMM linear owned stage stocks",
        [&] { stage_stocks(options, candidate, phases, columns.block, buffers.stocks->write(), work.before); });
    buffers.stocks->synchronize();
    const char* trace_context = rk_stage == 0 ? "QBMM SSPRK2 stage 1 donor traces" : "QBMM SSPRK2 stage 2 donor traces";
    validate(mesh, trace_context,
        [&]
        {
            buffers.donor_traces->putScalar(0.);
            buffers.canonical_traces->putScalar(0.);
            try
            {
                stage_traces(options, accepted, thermodynamic_guess, phases, stencils.cells, transport_flux, columns,
                    buffers.stocks->read(), buffers.donor_traces->getLocalViewHost(Tpetra::Access::ReadWrite), h,
                    inputs.dt, inputs.limiter, inputs.tvd_mc, trace_scratch);
            }
            catch (const std::exception& error)
            {
                throw std::invalid_argument(std::string(trace_context) + ": " + error.what());
            }
        });
    // ADD combines the two disjoint direction slots. Each nonzero
    // slot has exactly one cell-owner writer, verified by its marker.
    buffers.canonical_traces->doExport(*buffers.donor_traces, buffers.face_import, Tpetra::ADD);
    validate(mesh, "QBMM linear canonical face packets",
        [&]
        {
            stage_packets(mesh, options, transport_flux, phases, columns,
                buffers.canonical_traces->getLocalViewHost(Tpetra::Access::ReadOnly), buffers.packets->write(),
                work.faces, work.caloric, work.energy, h, inputs.tvd_mc, work.returned_packets, trace_scratch.center,
                trace_scratch.transfer);
        });
    buffers.packets->synchronize();
    validate(mesh, "QBMM linear represented forward-Euler endpoint",
        [&]
        {
            apply_stage(mesh, options, candidate, phases, columns.block, buffers.packets->read(), work.step, result,
                work.before, work.after, work.stage_transfer);
        });
}
} // namespace

void run_ssprk2(const TransportInputs& inputs, const TransportLayout& layout, Flow::State& candidate,
    ExchangeBuffers& buffers, StencilWorkspace& stencils, StageWorkspace& work, TransportResult& result)
{
    const auto& mesh = inputs.mesh;
    const auto& options = inputs.options;
    const auto* planar = inputs.planar;
    const auto& phases = layout.phases;
    const auto& columns = layout.columns;
    const bool moving_slip = inputs.moving_slip();
    double limit = 0;
    if (!planar)
        limit = substep_limit(inputs, stencils);

    Flow::State start;
    double remaining = inputs.dt;
    while (remaining > 0)
    {
        if (result.substeps >= inputs.max_substeps)
            throw std::runtime_error("QBMM linear transport exhausted its subcycle cap.");
        if (planar)
            limit = substep_limit(inputs, stencils);

        double h = std::min(remaining, limit);
        FaceRates end_flux = stencils.flux;
        h = limit_substep(inputs, layout, buffers, stencils, end_flux, remaining, h, result);
        validate(mesh, "QBMM linear SSPRK2 substep setup",
            [&]
            {
                start = candidate;
                std::ranges::fill(work.step, StepTransfer{});
                result.substep_durations.push_back(h);
            });
        for (int rk_stage = 0; rk_stage < 2; ++rk_stage)
        {
            // The first Euler stock belongs to the end geometry. That stencil is also
            // the start geometry for the next substep after the extensive RK average.
            if (planar && rk_stage == 1)
            {
                if (moving_slip)
                {
                    stencils.cells.swap(stencils.end_cells);
                    stencils.active_rates = 1 - stencils.active_rates;
                    stencils.flux.supplied = end_flux.supplied;
                }
                else
                    rebuild_stencils(inputs, StageGeometry(mesh, planar, inputs.dt, remaining - h), stencils.flux,
                        stencils, stencils.cells);
                validate(mesh, "QBMM linear trace workspace",
                    [&] { work.trace_scratch.resize(columns.block, stencils.cells, inputs.tvd_mc); });
            }

            euler_stage(inputs, layout, candidate, buffers, stencils, work, result, h, rk_stage);
        }
        validate(mesh, "QBMM linear represented SSPRK2 endpoint",
            [&]
            {
                complete_substep(options, start, candidate, phases, columns.block, work.step, work.volumes, result,
                    work.before, work.second_euler, work.after);
            });
        ++result.substeps;
        remaining -= h;
    }
}
} // namespace SimpleFluid::Reacting::qbmm_linear_detail::implementation
