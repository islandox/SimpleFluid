#include "solvers/details/LowMachEqmomTransport.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include "FVM/ALEControlVolumeState.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/details/LowMachTransportConsistency.hh"
#include "utils/CompensatedSum.hh"
#include "utils/Require.hh"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace SimpleFluid::Reacting::eqmom_transport_detail
{
namespace
{
using Sum = SimpleFluid::detail::CompensatedSum<double>;
using Rows = std::vector<std::vector<double>>;
using Matrix = Flow::Pack::matrix_type;

struct SIMPLEFLUID_SOLVERS_LOCAL Incoming
{
    LO donor;
    double swept_volume;
};

struct SIMPLEFLUID_SOLVERS_LOCAL IncidentFace
{
    LO face;
    bool is_owner;
};

struct SIMPLEFLUID_SOLVERS_LOCAL Row
{
    double diagonal, old_volume, volume;
    std::size_t face_begin, face_count;
    std::vector<Incoming> incoming;
};


SIMPLEFLUID_SOLVERS_LOCAL void add_product(Sum& total, double a, double b)
{
    const double product = a * b;
    require(std::isfinite(product), "EQMOM implicit flux product is unrepresentable.");
    total += product;
    total += std::fma(a, b, -product);
}

SIMPLEFLUID_SOLVERS_LOCAL double normalized(double error, double scale)
{
    require(std::isfinite(error) && std::isfinite(scale), "EQMOM implicit residual is unrepresentable.");
    if (scale > 0)
        return std::abs(error) / scale;
    return std::abs(error) > 0 ? std::numeric_limits<double>::infinity() : 0.;
}

SIMPLEFLUID_SOLVERS_LOCAL std::vector<double> face_rates(const Mesh& mesh, const Face& carrier,
    const EqmomTransportFieldState& fields, const EqmomImplicitOptions& options,
    const transport_consistency_detail::BatchedWorkspace& workspace, const EqmomPlanarContext* planar)
{
    std::vector<double> rates;
    std::optional<MultiVector> owned_drift, overlap_drift, owned_rates, overlap_rates;
    collective_detail::collective_local_validation(mesh, "EQMOM implicit rate storage",
        [&]
        {
            rates.resize(mesh.num_faces());
            if (!options.use_supplied_drift)
            {
                for (std::size_t i = 0; i < rates.size(); ++i)
                    rates[i] = carrier.local_value(static_cast<LO>(i));
                return;
            }
            owned_drift.emplace(mesh.owned_cell_map(), 3);
            overlap_drift.emplace(mesh.overlap_cell_map(), 3);
            owned_rates.emplace(carrier.owned_data().getMap(), 1);
            overlap_rates.emplace(carrier.overlap_data().getMap(), 1);
            const auto write = owned_drift->getLocalViewHost(Tpetra::Access::OverwriteAll);
            for (std::size_t c = 0; c < fields.cells.size(); ++c)
            {
                const auto& cell = fields.cells[c];
                require(cell.drift_velocity.has_value(), "EQMOM supplied family drift is missing on an owned cell.");
                for (std::size_t j = 0; j < 3; ++j)
                    write(c, j) = cell.drift_velocity->component(j);
            }
        });
    if (!options.use_supplied_drift)
        return rates;

    overlap_drift->doImport(*owned_drift, *workspace.cell_import, Tpetra::REPLACE);
    collective_detail::collective_local_validation(mesh, "EQMOM canonical shared family drift rates",
        [&]
        {
            const auto drift = overlap_drift->getLocalViewHost(Tpetra::Access::ReadOnly);
            const auto write = owned_rates->getLocalViewHost(Tpetra::Access::OverwriteAll);
            const auto velocity = [&](LO cell) { return Vector{drift(cell, 0), drift(cell, 1), drift(cell, 2)}; };
            for (const LO face : carrier.owned_face_ids())
            {
                const auto row = carrier.owned_row(face);
                const auto owner = mesh.owner_cell(face);
                auto area = mesh.face_area_vector(face);
                if (planar)
                    for (std::size_t axis = 0; axis < 3; ++axis)
                        area.component(axis) =
                            std::midpoint(planar->old_faces[face].area.component(axis), area.component(axis));
                if (mesh.is_geometry_exterior_face(face))
                {
                    if (planar)
                        require(eqmom_normal_drift(area, velocity(owner)) == 0.,
                            "EQMOM implicit planar walls require zero normal family drift.");
                    write(row, 0) = 0.;
                    continue;
                }
                const auto neighbor = mesh.neighbor_cell(face);
                double d0 = mesh.cell_to_face_distance(face, owner), d1 = mesh.cell_to_face_distance(face, neighbor);
                if (planar)
                {
                    const auto& old = planar->old_faces[face];
                    const auto distance = [](const auto& offset) { return std::hypot(offset.x, offset.y, offset.z); };
                    d0 = std::midpoint(distance(old.owner_to_face), d0);
                    d1 = std::midpoint(distance(old.neighbor_to_face), d1);
                }
                write(row, 0) =
                    eqmom_family_face_rate(carrier, face, planar, area, velocity(owner), velocity(neighbor), d0, d1);
            }
        });
    overlap_rates->doImport(*owned_rates, *workspace.face_import, Tpetra::REPLACE);
    const auto read = overlap_rates->getLocalViewHost(Tpetra::Access::ReadOnly);
    for (std::size_t i = 0; i < rates.size(); ++i)
        rates[i] = read(i, 0);
    return rates;
}

SIMPLEFLUID_SOLVERS_LOCAL std::vector<Row> assemble_rows(const Mesh& mesh, std::span<const double> rates,
    double duration, const EqmomPlanarContext* planar, std::vector<IncidentFace>& incident_faces)
{
    const auto execution = mesh.acquire_execution_view();
    std::vector<Row> rows(mesh.num_owned_cells());
    // Each local face is incident on at most two owned cells. Preserve the
    // native order, including wall and zero-rate packets, for every channel.
    if (!rows.empty())
        incident_faces.reserve(2 * mesh.num_faces());
    for (std::size_t c = 0; c < rows.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        auto& row = rows[c];
        row.volume = planar ? planar->ale.new_cell_volumes()[c] : mesh.cell_volume(cell);
        row.old_volume = planar ? planar->ale.old_cell_volumes()[c] : row.volume;
        Sum outgoing;
        row.face_begin = incident_faces.size();
        mesh.visit_cell_faces(cell,
            [&](LO face)
            {
                const bool is_owner = mesh.owner_cell(face) == cell;
                incident_faces.push_back({face, is_owner});
                if (mesh.is_geometry_exterior_face(face))
                    return;
                const double outward = (is_owner ? 1. : -1.) * rates[face];
                if (outward > 0)
                    outgoing += outward;
                else if (outward < 0)
                    row.incoming.push_back({mesh.opposite_or_periodic_neighbor_cell(face, cell), -duration * outward});
            });
        row.face_count = incident_faces.size() - row.face_begin;
        row.diagonal = std::fma(duration, outgoing.value(), row.volume);
        require(std::isfinite(row.diagonal) && row.diagonal >= row.volume &&
                    std::ranges::all_of(row.incoming,
                        [](const auto& in) { return std::isfinite(in.swept_volume) && in.swept_volume > 0; }),
            "EQMOM implicit positive upwind row is unrepresentable.");
    }
    return rows;
}

SIMPLEFLUID_SOLVERS_LOCAL std::unique_ptr<Matrix> store_rows(const Mesh& mesh, const std::vector<Row>& rows)
{
    std::unique_ptr<Matrix> result;
    collective_detail::collective_local_validation(mesh, "EQMOM implicit matrix storage",
        [&]
        {
            std::size_t maximum = 1;
            for (const auto& row : rows)
                maximum = std::max(maximum, row.incoming.size() + 1);
            result = std::make_unique<Matrix>(mesh.owned_cell_map(), mesh.overlap_cell_map(), maximum);
            for (std::size_t c = 0; c < rows.size(); ++c)
            {
                const auto& row = rows[c];
                Teuchos::Array<LO> columns{static_cast<LO>(c)};
                Teuchos::Array<double> values{row.diagonal};
                for (const auto& edge : row.incoming)
                {
                    columns.push_back(edge.donor);
                    values.push_back(-edge.swept_volume);
                }
                result->insertLocalValues(static_cast<LO>(c), columns(), values());
            }
        });
    result->fillComplete(mesh.owned_cell_map(), mesh.owned_cell_map());
    return result;
}

SIMPLEFLUID_SOLVERS_LOCAL void verify_column_map(const Mesh& mesh, const Matrix& matrix)
{
    const auto stored = matrix.getColMap();
    const auto native = mesh.overlap_cell_map();
    require(stored->getLocalNumElements() == native->getLocalNumElements(),
        "EQMOM implicit stored matrix lacks the native column overlap.");
    for (std::size_t j = 0; j < stored->getLocalNumElements(); ++j)
        require(stored->getGlobalElement(static_cast<LO>(j)) == native->getGlobalElement(static_cast<LO>(j)),
            "EQMOM implicit stored matrix changed native column order.");
}

struct SIMPLEFLUID_SOLVERS_LOCAL InitialStock
{
    EqmomBudgetSnapshot budget;
    int rounding = std::fegetround();

    [[nodiscard]] bool reusable() const noexcept { return rounding >= 0 && rounding == std::fegetround(); }
};

struct SIMPLEFLUID_SOLVERS_LOCAL SolveBuffers
{
    std::vector<std::span<const double>> old;
    std::vector<Row> rows;
    std::vector<double> channel_scale;
    std::vector<IncidentFace> incident_faces;
    std::optional<EqmomImplicitSweepBudget> budget;

    [[nodiscard]] std::span<const IncidentFace> faces(const Row& row) const
    {
        return std::span<const IncidentFace>(incident_faces).subspan(row.face_begin, row.face_count);
    }
};

SIMPLEFLUID_SOLVERS_LOCAL std::array<double, 3> evaluate_sweep(const Mesh& mesh, const Face& carrier,
    std::span<const double> rates, double duration, const Matrix& matrix, SolveBuffers& buffers,
    transport_consistency_detail::BatchedWorkspace& workspace, std::size_t width)
{
    const auto concentrations = workspace.conc_overlap->getLocalViewHost(Tpetra::Access::ReadOnly);
    collective_detail::collective_local_validation(mesh, "EQMOM implicit canonical face packets",
        [&]
        {
            const auto packets = workspace.face_owned->getLocalViewHost(Tpetra::Access::OverwriteAll);
            for (const LO face : carrier.owned_face_ids())
            {
                const double phi = rates[face];
                const LO donor = phi > 0 ? mesh.owner_cell(face) : mesh.neighbor_cell(face);
                const auto row = carrier.owned_row(face);
                for (std::size_t k = 0; k < width; ++k)
                {
                    const double packet = std::abs(phi) > 0 ? (duration * phi) * concentrations(donor, k) : 0.;
                    require(std::isfinite(packet), "EQMOM implicit integrated packet is unrepresentable.");
                    packets(row, k) = packet;
                }
            }
        });
    workspace.face_overlap->doImport(*workspace.face_owned, *workspace.face_import, Tpetra::REPLACE);

    std::array<double, 2> local{};
    collective_detail::collective_local_validation(mesh, "EQMOM implicit positive sweep and residuals",
        [&]
        {
            const auto stored = matrix.getLocalMatrixHost();
            // The import has frozen this iterate in the overlap map. Write
            // the following one directly into the disjoint owned storage.
            const auto next = workspace.conc_owned->getLocalViewHost(Tpetra::Access::OverwriteAll);
            const auto packets = workspace.face_overlap->getLocalViewHost(Tpetra::Access::ReadOnly);
            const auto budget = buffers.budget->reset();
            for (std::size_t i = 0; i < buffers.rows.size(); ++i)
            {
                const auto cell = static_cast<LO>(i);
                const auto& row = buffers.rows[i];
                const auto faces = buffers.faces(row);
                for (std::size_t k = 0; k < width; ++k)
                {
                    const double old = buffers.old[i][k];
                    Sum rhs, balance, balance_scale, residual, matrix_scale;
                    rhs += old;
                    for (const auto& incoming : row.incoming)
                        add_product(rhs, incoming.swept_volume, concentrations(incoming.donor, k));
                    const double updated = rhs.value() / row.diagonal;
                    require(std::isfinite(updated) && (k + 1 == width || updated >= 0) &&
                                (std::abs(updated) > 0 || !(std::abs(rhs.value()) > 0)),
                        "EQMOM implicit sweep channel is unrepresentable.");
                    next(i, k) = updated;

                    const double amount = row.volume * concentrations(cell, k);
                    const double scale = buffers.channel_scale[k];
                    if (scale > 0)
                    {
                        const double a = old / scale, b = amount / scale;
                        budget[k] += b;
                        budget[k] += -a;
                        budget[k + width] += std::abs(a);
                        budget[k + width] += std::abs(b);
                    }
                    balance += -old;
                    add_product(balance, row.volume, concentrations(cell, k));
                    balance_scale += std::abs(old);
                    balance_scale += std::abs(amount);
                    for (const auto& [face, is_owner] : faces)
                    {
                        const double packet = packets(face, k);
                        balance += is_owner ? packet : -packet;
                        balance_scale += std::abs(packet);
                    }
                    local[0] = std::max(local[0], normalized(balance.value(), balance_scale.value()));

                    residual += -old;
                    matrix_scale += std::abs(old);
                    for (auto p = stored.graph.row_map(i); p < stored.graph.row_map(i + 1); ++p)
                    {
                        const double coefficient = stored.values(p);
                        const double donor = concentrations(stored.graph.entries(p), k);
                        add_product(residual, coefficient, donor);
                        matrix_scale += std::abs(coefficient * donor);
                    }
                    local[1] = std::max(local[1], normalized(residual.value(), matrix_scale.value()));
                }
            }
        });
    return buffers.budget->reduce(local[0], local[1]);
}

SIMPLEFLUID_SOLVERS_LOCAL EqmomBudgetSnapshot finish_implicit(const Mesh& mesh, const Face& carrier,
    const EqmomTransportFieldState& fields, const SolveBuffers& buffers, const EqmomExpandedLayout& layout,
    std::span<const double> rates, double duration, bool with_drift,
    const transport_consistency_detail::BatchedWorkspace& workspace, std::span<const double> accepted_material_volumes,
    EqmomTransportResult& result, const EqmomBetaReductionPolicy* beta_reduction, InitialStock& initial)
{
    constexpr std::size_t donor_columns = 8; // Volume and sample kg densities, carrier velocity and slip.
    std::optional<MultiVector> donor_owned, donor_overlap, volume_owned, volume_overlap;
    collective_detail::collective_local_validation(mesh, "EQMOM implicit converged donor recovery",
        [&]
        {
            donor_owned.emplace(mesh.owned_cell_map(), donor_columns);
            donor_overlap.emplace(mesh.overlap_cell_map(), donor_columns);
            volume_owned.emplace(carrier.owned_data().getMap(), 1);
            volume_overlap.emplace(carrier.overlap_data().getMap(), 1);
            if (beta_reduction)
                result.local_reduction_changes.resize(layout.total_channels);
            // The residuals certify the imported iterate, before the last Jacobi update.
            const auto accepted = workspace.conc_overlap->getLocalViewHost(Tpetra::Access::ReadOnly);
            const auto write = donor_owned->getLocalViewHost(Tpetra::Access::OverwriteAll);
            for (std::size_t i = 0; i < buffers.old.size(); ++i)
            {
                std::vector<double> amount(layout.total_channels);
                for (std::size_t k = 0; k < amount.size(); ++k)
                    amount[k] = accepted(i, k) * buffers.rows[i].volume;
                auto& candidate = result.state.cells[i];
                candidate = commit_eqmom_cell(fields, fields.cells[i], amount,
                    fields.cells[i].advected_material_volume_m3, beta_reduction, result.local_reduction_changes);
                const auto donor = recover_eqmom_cell(fields, candidate);
                write(i, 0) = donor.volume_m3 / buffers.rows[i].volume;
                Sum measured_mass;
                for (const auto& sample : donor.samples)
                    detail::binary64::append_product(measured_mass, sample.point.weight, sample.point.physical_mass_kg);
                write(i, 7) = measured_mass.value() / buffers.rows[i].volume;
                (void) certify_eqmom_channels(
                    *fields.schema, layout, amount, measured_mass.value(), eqmom_implicit_tolerance_ceiling);
                for (std::size_t j = 0; j < 3; ++j)
                {
                    write(i, 1 + j) = candidate.velocity.component(j);
                    write(i, 4 + j) = with_drift ? candidate.drift_velocity->component(j) : 0.;
                }
            }
        });
    donor_overlap->doImport(*donor_owned, *workspace.cell_import, Tpetra::REPLACE);

    collective_detail::collective_local_validation(mesh, "EQMOM implicit independent work-volume packets",
        [&]
        {
            const auto trace = donor_overlap->getLocalViewHost(Tpetra::Access::ReadOnly);
            const auto q = workspace.face_owned->getLocalViewHost(Tpetra::Access::ReadOnly);
            const auto write = volume_owned->getLocalViewHost(Tpetra::Access::OverwriteAll);
            result.owned_faces.resize(mesh.num_owned_faces());
            for (const LO face : carrier.owned_face_ids())
            {
                const auto row = carrier.owned_row(face);
                const double phi = rates[face];
                auto& receipt = result.owned_faces[row];
                receipt.forward.channels.assign(layout.total_channels, 0.);
                receipt.backward.channels.assign(layout.total_channels, 0.);
                if (fields.native_pressure_receipts && !mesh.is_geometry_exterior_face(face))
                {
                    const auto left = mesh.owner_cell(face);
                    const auto right = mesh.opposite_or_periodic_neighbor_cell(face, left);
                    const double fraction = phi > 0   ? trace(left, 0)
                                            : phi < 0 ? trace(right, 0)
                                                      : std::midpoint(trace(left, 0), trace(right, 0));
                    receipt.integrated_theta = duration * fraction;
                    receipt.integrated_slip_volume_m3 = receipt.integrated_theta * (phi - carrier.owned_value(face));
                }
                if (!(std::abs(phi) > 0))
                {
                    write(row, 0) = 0.;
                    continue;
                }
                const bool forward = phi > 0;
                auto& packet = forward ? receipt.forward : receipt.backward;
                const auto donor = forward ? mesh.owner_cell(face) : mesh.neighbor_cell(face);
                packet.material_volume_m3 = (duration * std::abs(phi)) * trace(donor, 0);
                write(row, 0) = forward ? packet.material_volume_m3 : -packet.material_volume_m3;
                for (std::size_t k = 0; k < layout.total_channels; ++k)
                    packet.channels[k] = forward ? q(row, k) : -q(row, k);
                packet.mass_kg = (duration * std::abs(phi)) * trace(donor, 7);
                (void) certify_eqmom_channels(
                    *fields.schema, layout, packet.channels, packet.mass_kg, eqmom_implicit_tolerance_ceiling);
                require(std::isfinite(packet.mass_kg) && std::isfinite(packet.material_volume_m3),
                    "EQMOM implicit physical face receipt is unrepresentable.");
                for (std::size_t j = 0; j < 3; ++j)
                {
                    packet.momentum[j] = packet.mass_kg * (trace(donor, 1 + j) + trace(donor, 4 + j));
                    packet.drift_momentum[j] = packet.mass_kg * trace(donor, 4 + j);
                    require(std::isfinite(packet.momentum[j]) && std::isfinite(packet.drift_momentum[j]),
                        "EQMOM implicit face momentum is unrepresentable.");
                }
            }
        });
    volume_overlap->doImport(*volume_owned, *workspace.face_import, Tpetra::REPLACE);
    EqmomBudgetSnapshot endpoint;
    collective_detail::collective_local_validation(mesh, "EQMOM implicit advected work volume",
        [&]
        {
            const auto read = volume_overlap->getLocalViewHost(Tpetra::Access::ReadOnly);
            for (std::size_t i = 0; i < result.state.cells.size(); ++i)
            {
                Sum remaining;
                remaining += accepted_material_volumes.empty() ? fields.cells[i].advected_material_volume_m3
                                                               : accepted_material_volumes[i];
                for (const auto& [face, is_owner] : buffers.faces(buffers.rows[i]))
                    remaining += is_owner ? -read(face, 0) : read(face, 0);
                require(std::isfinite(remaining.value()) && remaining.value() >= 0,
                    "EQMOM implicit independent work volume is negative or unrepresentable.");
                result.state.cells[i].advected_material_volume_m3 = remaining.value();
            }
            // The sweeps are complete. Recovery callbacks may have changed the rounding mode.
            if (!initial.reusable())
                initial.budget.capture(fields, accepted_material_volumes);
            endpoint.capture(result.state);
        });
    return endpoint;
}
} // namespace

EqmomImplicitSweepBudget::EqmomImplicitSweepBudget(const Teuchos::Comm<int>& comm, std::size_t channels) : d_comm(comm)
{
    require(channels > 0 && channels <= std::numeric_limits<int>::max() / 2,
        "Invalid EQMOM implicit budget channel count.");
    d_sums.resize(2 * channels);
    d_local.resize(d_sums.size());
    d_global.resize(d_sums.size());
}

std::span<Sum> EqmomImplicitSweepBudget::reset()
{
    std::ranges::fill(d_sums, Sum{});
    return d_sums;
}

std::array<double, 3> EqmomImplicitSweepBudget::reduce(double balance, double matrix)
{
    for (std::size_t k = 0; k < d_sums.size(); ++k)
        d_local[k] = d_sums[k].value();

    // Check the layout before the first sum. The communicator and the
    // private buffers keep that extent until this solve returns.
    if (!d_agreed_count)
    {
        sum_eqmom_budget(d_comm, d_local, d_global);
        d_agreed_count = checked_eqmom_count(d_local.size());
    }
    else
        Teuchos::reduceAll(d_comm, Teuchos::REDUCE_SUM, d_agreed_count, d_local.data(), d_global.data());

    // Even a common numerator and denominator can round differently
    // after rank-local caloric callbacks. Agree on all three stopping tests.
    const auto width = d_global.size() / 2;
    std::array<double, 4> local{balance, matrix, 0., 0.}, global{};
    for (std::size_t k = 0; k < width; ++k)
    {
        if (!std::isfinite(d_global[k]) || !std::isfinite(d_global[k + width]))
        {
            local[3] = 1.; // Report the failure before any rank leaves the reduction.
            break;
        }
        local[2] = std::max(local[2], normalized(d_global[k], d_global[k + width]));
    }
    Teuchos::reduceAll(d_comm, Teuchos::REDUCE_MAX, checked_eqmom_count(local.size()), local.data(), global.data());
    require(global[3] == 0., "EQMOM implicit residual is unrepresentable.");
    return {global[0], global[1], global[2]};
}

EqmomTransportResult transport_eqmom_implicit(const Mesh& mesh, const Face& carrier,
    const EqmomTransportFieldState& fields, double duration_s, const EqmomImplicitOptions& options,
    EqmomImplicitWorkspace* reuse, const EqmomPlanarContext* planar)
{
    InitialStock initial;
    validate_eqmom_transport(mesh, carrier, fields, duration_s, planar, false, &initial.budget);
    if (!initial.reusable())
        initial.rounding = -1;
    collective_detail::collective_local_validation(mesh, "EQMOM implicit options",
        [&]
        {
            require(std::isfinite(options.tolerance) && options.tolerance > 0 &&
                        options.tolerance <= eqmom_implicit_tolerance_ceiling && options.max_sweeps > 0,
                "EQMOM implicit sweep tolerance or limit is invalid.");
        });
    collective_detail::require_uniform_value(mesh, options.tolerance, "EQMOM implicit tolerance");
    collective_detail::require_uniform_value(
        mesh, static_cast<unsigned long long>(options.max_sweeps), "EQMOM implicit sweep limit");
    collective_detail::require_uniform_value(
        mesh, static_cast<int>(options.use_supplied_drift), "EQMOM implicit drift option");

    EqmomImplicitWorkspace scratch;
    auto& cache = reuse ? *reuse : scratch;
    const auto bytes = fields.schema->canonical_bytes();
    int local_refresh = !cache.buffers || !std::ranges::equal(cache.schema_bytes, bytes);
    int refresh = 0;
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_refresh, &refresh);
    std::optional<EqmomExpandedLayout> layout;
    collective_detail::collective_local_validation(mesh, "EQMOM implicit workspace schema binding",
        [&]
        {
            layout.emplace(*fields.schema);
            if (refresh)
            {
                cache.buffers = std::make_shared<transport_consistency_detail::BatchedWorkspace>();
                cache.schema_bytes.assign(bytes.begin(), bytes.end());
            }
        });
    auto& workspace = *cache.buffers;
    const auto width = layout->total_channels;
    workspace.ensure(mesh, carrier, width);
    const auto rates = face_rates(mesh, carrier, fields, options, workspace, planar);

    SolveBuffers solve;
    Rows expanded_history;
    EqmomTransportResult result;
    std::vector<double> local_scale;
    collective_detail::collective_local_validation(mesh, "EQMOM implicit row and history setup",
        [&]
        {
            result.state = fields;
            solve.rows = assemble_rows(mesh, rates, duration_s, planar, solve.incident_faces);
            solve.budget.emplace(*mesh.owned_cell_map()->getComm(), width);
            local_scale.assign(width, 0.);
            solve.channel_scale.resize(width);
            solve.old.reserve(fields.cells.size());
            const auto start = workspace.conc_owned->getLocalViewHost(Tpetra::Access::OverwriteAll);
            for (std::size_t c = 0; c < fields.cells.size(); ++c)
            {
                (void) recover_eqmom_cell(fields, fields.cells[c]);
                // Keep the expansion under the mode left by this cell's caloric callbacks.
                auto old = initial.budget.cell(c).first(width);
                if (!initial.reusable())
                    old = expanded_history.emplace_back(expand_eqmom_cell(fields, fields.cells[c]));
                solve.old.push_back(old);
                for (std::size_t k = 0; k < width; ++k)
                {
                    const double v = old[k];
                    local_scale[k] = std::max(local_scale[k], std::abs(v));
                    const double concentration = v / solve.rows[c].old_volume;
                    require(std::isfinite(concentration) && (std::abs(concentration) > 0 || !(std::abs(v) > 0)),
                        "EQMOM implicit history concentration is unrepresentable.");
                    start(c, k) = concentration;
                }
            }
        });
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, checked_eqmom_count(width),
        local_scale.data(), solve.channel_scale.data());
    const auto matrix = store_rows(mesh, solve.rows);
    collective_detail::collective_local_validation(
        mesh, "EQMOM implicit stored matrix layout", [&] { verify_column_map(mesh, *matrix); });

    for (std::size_t sweep = 0;; ++sweep)
    {
        workspace.conc_overlap->doImport(*workspace.conc_owned, *workspace.cell_import, Tpetra::REPLACE);
        const auto errors = evaluate_sweep(mesh, carrier, rates, duration_s, *matrix, solve, workspace, width);
        if (*std::ranges::max_element(errors) <= options.tolerance)
        {
            result.sweeps = sweep;
            result.maximum_balance_residual = errors[0];
            result.maximum_stored_matrix_residual = errors[1];
            break;
        }
        if (sweep >= options.max_sweeps)
            throw std::runtime_error("EQMOM common backward-Euler Jacobi sweeps failed to converge.");
    }

    const auto accepted_volume = planar ? planar->accepted_material_volumes : std::span<const double>{};
    const auto endpoint = finish_implicit(mesh, carrier, fields, solve, *layout, rates, duration_s,
        options.use_supplied_drift, workspace, accepted_volume, result, options.beta_reduction, initial);
    check_eqmom_budget(mesh, initial.budget, endpoint, {}, result.local_reduction_changes);
    result.substep_durations_s.push_back(duration_s);
    return result;
}
} // namespace SimpleFluid::Reacting::eqmom_transport_detail
