/** @file LowMachQbmmTransport.hh
 * @brief One positive backward-Euler map and stored-operator checks for a complete native QBMM family.
 */
#pragma once
#include "equations/details/QbmmArithmetic.hh"
#include "solvers/details/LowMachQbmmArithmetic.hh"
#include "solvers/details/LowMachQbmmBudget.hh"
#include "solvers/details/LowMachTransportConsistency.hh"
#include <Teuchos_DefaultMpiComm.hpp>
#include <chrono>
#include <utility>

namespace SimpleFluid::Reacting::transport_consistency_detail
{
struct BlockResult
{
    std::vector<Result> components;
    std::vector<Flow::QbmmFaceFlux> owned_flux;
    int sweeps = 0;
    std::size_t halo_cell_imports = 0;
    std::size_t halo_face_imports = 0;
    double halo_exchange_seconds = 0;
    double consistency_repair_seconds = 0;
};

using BlockSum = SimpleFluid::detail::CompensatedSum<double>;

SIMPLEFLUID_SOLVERS_LOCAL inline double transport_concentration(double amount, double volume)
{
    const double trace = amount / volume;
    if (!std::isfinite(trace) || (amount != 0 && trace == 0))
        throw std::invalid_argument("QBMM donor concentration is not representable.");
    if (std::fpclassify(trace) == FP_SUBNORMAL)
        try
        {
            return qbmm_detail::product({amount}, volume, std::numeric_limits<double>::epsilon());
        }
        catch (const std::invalid_argument&)
        {
            throw std::invalid_argument("QBMM donor concentration loses relative precision.");
        }
    return trace;
}

SIMPLEFLUID_SOLVERS_LOCAL inline double qbmm_face_packet(double flux, double trace)
{
    const double packet = flux * trace;
    if (!std::isfinite(packet) || (flux != 0 && trace != 0 && packet == 0))
        throw std::invalid_argument("Canonical transport face packet is not representable.");
    if (std::fpclassify(packet) == FP_SUBNORMAL)
        try
        {
            return qbmm_detail::product({flux, trace}, 1., std::numeric_limits<double>::epsilon());
        }
        catch (const std::invalid_argument&)
        {
            throw std::invalid_argument("QBMM canonical face packet loses relative precision.");
        }
    return packet;
}

SIMPLEFLUID_SOLVERS_LOCAL inline void append_product(BlockSum& sum, double a, double b)
{
    const double high = a * b;
    sum += high;
    sum += std::fma(a, b, -high);
}

SIMPLEFLUID_SOLVERS_LOCAL inline double qbmm_closed_budget_tolerance(int ranks)
{
    return (64. + 2. * ranks) * std::numeric_limits<double>::epsilon();
}

struct ResidualNorm
{
    BlockSum squares;
    double maximum = 0;

    void add(double residual)
    {
        const double value = std::abs(residual);
        if (value == 0)
            return;
        if (!std::isfinite(value))
            throw std::invalid_argument("QBMM true residual is unrepresentable.");
        if (value > maximum)
        {
            const auto parts = squares.components();
            const double weight = maximum / value;
            squares = {};
            for (const double part : parts)
                append_product(squares, part * weight, weight);
            maximum = value;
        }
        append_product(squares, value / maximum, value / maximum);
    }
};

/** Reduce normalized budget operands on the native mesh communicator. */
SIMPLEFLUID_SOLVERS_LOCAL inline void sum_qbmm_budget(
    const Teuchos::Comm<int>& comm, std::span<const double> local, std::span<double> global)
{
    if (comm.getSize() == 1)
    {
        std::copy(local.begin(), local.end(), global.begin());
        return;
    }
#ifdef HAVE_TEUCHOS_MPI
    if (const auto* mpi = dynamic_cast<const Teuchos::MpiComm<int>*>(&comm))
    {
        if (MPI_Allreduce(local.data(), global.data(), static_cast<int>(local.size()), MPI_DOUBLE, MPI_SUM,
                *mpi->getRawMpiComm()) != MPI_SUCCESS)
            throw std::runtime_error("QBMM native budget reduction failed.");
        return;
    }
#endif
    throw std::invalid_argument("Distributed QBMM transport requires a native MPI communicator.");
}

SIMPLEFLUID_SOLVERS_LOCAL inline void sum_qbmm_stock_budgets(const Teuchos::Comm<int>& comm,
    std::span<const qbmm_detail::StockBudget> budgets, std::span<double> local_units, std::span<double> global_units,
    std::span<double> local, std::span<double> global)
{
    std::ranges::transform(budgets, local_units.begin(), &qbmm_detail::StockBudget::unit);
    Teuchos::reduceAll(
        comm, Teuchos::REDUCE_MAX, static_cast<int>(budgets.size()), local_units.data(), global_units.data());
    for (size_t k = 0; k < budgets.size(); ++k)
    {
        const double weight = global_units[k] > 0 ? budgets[k].unit / global_units[k] : 0.;
        local[2 * k] = budgets[k].change.value() * weight;
        local[2 * k + 1] = budgets[k].magnitude.value() * weight;
    }
    sum_qbmm_budget(comm, local, global);
}

/** Channels are catalog species, H0, H2, H3 and signed U, in that order.
 * All channels start from their accepted extensive stock and take the SAME number of
 * positive Jacobi sweeps. A scalar cannot choose its own initializer or stop early.
 * In exact arithmetic every iterate is one common nonnegative linear map of the
 * accepted measures. The caller must still validate the represented combined block.
 */
SIMPLEFLUID_SOLVERS_LOCAL inline BlockResult enforce_block(const SP<const Flow::Mesh>& grid,
    const std::vector<std::vector<double>>& old_amount, const Face& phase_flux, double dt,
    std::vector<std::vector<double>>& amount, const Flow::Pack::matrix_type& matrix,
    const Flow::Pack::vector_type& count_rhs, const LinearSolverOptions& options, double physical_tolerance,
    size_t species, const FVM::ALEControlVolumeState* ale, BatchedWorkspace& ws)
{
    const auto repair_start = std::chrono::steady_clock::now();
    const auto& mesh = *grid;
    const auto comm = mesh.owned_cell_map()->getComm();
    const size_t channels = species + 4, cells = mesh.num_owned_cells();
    BlockResult result;
    std::vector<std::vector<double>> rhs;
    std::vector<std::vector<BlockSum>> incoming;
    std::vector<double> volume, local_rhs_max, rhs_max, local_error, error;
    std::vector<double> denominator, local_sums, sums, local_units, global_units;
    std::vector<qbmm_detail::StockBudget> stocks;
    std::vector<ResidualNorm> residual_norms;
    std::vector<LO> overlap_columns;
    Flow::Pack::matrix_type::local_matrix_host_type local_matrix;
    constexpr size_t sum_channels = 4; // Per family channel: two norm terms and two stock terms.
    collective_detail::collective_local_validation(mesh, "QBMM common transport allocation",
        [&]
        {
            if (old_amount.size() != channels || channels > std::numeric_limits<int>::max() / sum_channels)
                throw std::invalid_argument("QBMM common transport channel layout differs.");
            for (const auto& values : old_amount)
                if (values.size() != cells)
                    throw std::invalid_argument("QBMM common transport owned-cell layout differs.");
            amount = old_amount;
            result.components.resize(channels);
            result.owned_flux.resize(mesh.num_owned_faces());
            for (auto& packet : result.owned_flux)
                packet.species_molar_flux.resize(species);
            rhs.assign(channels, std::vector<double>(cells));
            incoming.assign(channels, std::vector<BlockSum>(cells));
            volume.resize(cells);
            denominator.resize(cells);
            local_rhs_max.resize(channels);
            rhs_max.resize(channels);
            local_error.resize(channels);
            error.resize(channels);
            local_sums.resize(sum_channels * channels);
            sums.resize(sum_channels * channels);
            local_units.resize(2 * channels);
            global_units.resize(2 * channels);
            stocks.resize(channels);
            residual_norms.resize(channels);
            local_matrix = matrix.getLocalMatrixHost();
            const auto columns = matrix.getColMap();
            const auto overlap = mesh.overlap_cell_map();
            overlap_columns.resize(columns->getLocalNumElements());
            for (size_t j = 0; j < overlap_columns.size(); ++j)
            {
                const auto gid = columns->getGlobalElement(static_cast<LO>(j));
                const LO column = overlap->getLocalElement(gid);
                if (column < 0 || static_cast<size_t>(column) >= mesh.num_local_cells())
                    throw std::invalid_argument("QBMM matrix column is absent from the native overlap.");
                overlap_columns[j] = column;
            }
            const auto native_count_rhs = count_rhs.getData(0);
            for (size_t c = 0; c < cells; ++c)
            {
                const LO cell = static_cast<LO>(c);
                volume[c] = ale ? ale->new_cell_volumes()[c] : mesh.cell_volume(cell);
                const double old_volume = ale ? ale->old_cell_volumes()[c] : volume[c];
                BlockSum outflow;
                for (const LO face : mesh.faces(cell))
                {
                    const double phi = (mesh.owner_cell(face) == cell ? 1. : -1.) * phase_flux.local_value(face);
                    if (phi > 0)
                        outflow += phi;
                }
                BlockSum row;
                row += 1;
                const auto ratio_for_row = [&](double rate)
                {
                    if (rate == 0)
                        return 0.;
                    const double ordinary = dt * rate / volume[c];
                    if (std::isnormal(ordinary) && std::isnormal(dt * rate))
                        return ordinary;
                    int step_exponent, rate_exponent, volume_exponent;
                    const double step = std::frexp(dt, &step_exponent);
                    const double flow = std::frexp(rate, &rate_exponent);
                    const double stock = std::frexp(volume[c], &volume_exponent);
                    // An underflowing contribution cannot affect the unit diagonal.
                    return std::scalbn(step * flow / stock, step_exponent + rate_exponent - volume_exponent);
                };
                for (const double rate : outflow.components())
                    row += ratio_for_row(rate);
                denominator[c] = row.value();
                if (!(denominator[c] > 0) || !std::isfinite(denominator[c]))
                    throw std::invalid_argument("QBMM common transport row is not representable.");
                const double history_coefficient = old_volume / dt;
                for (size_t q = 0; q < channels; ++q)
                {
                    const double old = old_amount[q][c];
                    if (!std::isfinite(old) || (q + 1 != channels && old < 0))
                        throw std::invalid_argument("QBMM accepted transport channel is invalid.");
                    const double trace = transport_concentration(old, old_volume);
                    // The native factory supplies the common operator and the count RHS.
                    // Other channels use that same unit-storage BE history construction.
                    const double history = history_coefficient * trace;
                    if (q == species && history != native_count_rhs[c])
                        throw std::invalid_argument("QBMM common history differs from the native stored RHS.");
                    rhs[q][c] = q == species ? native_count_rhs[c] : history;
                    if (!std::isfinite(rhs[q][c]) || (old != 0 && rhs[q][c] == 0))
                        throw std::invalid_argument("QBMM stored transport RHS is not representable.");
                    if (std::fpclassify(rhs[q][c]) == FP_SUBNORMAL)
                        try
                        {
                            (void) qbmm_detail::product(
                                {history_coefficient, trace}, 1., std::numeric_limits<double>::epsilon());
                        }
                        catch (const std::invalid_argument&)
                        {
                            throw std::invalid_argument("QBMM stored transport RHS loses relative precision.");
                        }
                    local_rhs_max[q] = std::max(local_rhs_max[q], std::abs(rhs[q][c]));
                }
            }
        });
    const auto channel_count = static_cast<int>(channels);
    const double budget_tolerance = qbmm_closed_budget_tolerance(comm->getSize());
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, channel_count, local_rhs_max.data(), rhs_max.data());
    ws.ensure(mesh, phase_flux, channels);
    for (int sweep = 0;; ++sweep)
    {
        collective_detail::collective_local_validation(mesh, "QBMM common transport concentrations",
            [&]
            {
                auto concentrations = ws.conc_owned->getLocalViewHost(Tpetra::Access::OverwriteAll);
                for (size_t c = 0; c < cells; ++c)
                    for (size_t q = 0; q < channels; ++q)
                    {
                        if (q + 1 != channels && amount[q][c] < 0)
                            throw std::invalid_argument("QBMM common transported channel is invalid.");
                        concentrations(c, q) = transport_concentration(amount[q][c], volume[c]);
                    }
            });
        const auto cell_import_start = std::chrono::steady_clock::now();
        ws.conc_overlap->doImport(*ws.conc_owned, *ws.cell_import, Tpetra::REPLACE);
        result.halo_exchange_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - cell_import_start).count();
        ++result.halo_cell_imports;
        collective_detail::collective_local_validation(mesh, "QBMM common canonical packets",
            [&]
            {
                const auto concentrations = ws.conc_overlap->getLocalViewHost(Tpetra::Access::ReadOnly);
                auto packets = ws.face_owned->getLocalViewHost(Tpetra::Access::OverwriteAll);
                const auto phase_packets = phase_flux.local_read_view();
                for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
                {
                    const LO face = static_cast<LO>(f);
                    const LO row = phase_flux.owned_row(face);
                    const double phi = phase_packets(face, 0);
                    if (mesh.is_geometry_exterior_face(face))
                    {
                        if (phi != 0)
                            throw std::invalid_argument("Closed phase transport has nonzero relative boundary flux.");
                        for (size_t q = 0; q < channels; ++q)
                            packets(row, q) = 0.;
                        continue;
                    }
                    const LO owner = mesh.owner_cell(face);
                    const LO donor = phi >= 0 ? owner : mesh.opposite_or_periodic_neighbor_cell(face, owner);
                    for (size_t q = 0; q < channels; ++q)
                        packets(row, q) = qbmm_face_packet(phi, concentrations(donor, q));
                }
            });
        const auto face_import_start = std::chrono::steady_clock::now();
        ws.face_overlap->doImport(*ws.face_owned, *ws.face_import, Tpetra::REPLACE);
        result.halo_exchange_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - face_import_start).count();
        ++result.halo_face_imports;
        collective_detail::collective_local_validation(mesh, "QBMM physical and stored-matrix balances",
            [&]
            {
                const auto concentrations = ws.conc_overlap->getLocalViewHost(Tpetra::Access::ReadOnly);
                const auto packets = ws.face_overlap->getLocalViewHost(Tpetra::Access::ReadOnly);
                const auto count_packets = Kokkos::subview(packets, Kokkos::ALL(), std::pair{species, species + 1});
                for (size_t q = 0; q < channels; ++q)
                {
                    stocks[q] = {};
                    residual_norms[q] = {};
                    BlockSum rhs_squared;
                    local_error[q] = 0;
                    const double norm_scale = rhs_max[q] > 0 ? rhs_max[q] : 1;
                    const int norm_shift = std::fpclassify(norm_scale) == FP_SUBNORMAL ? -std::ilogb(norm_scale) : 0;
                    for (size_t c = 0; c < cells; ++c)
                    {
                        const LO cell = static_cast<LO>(c);
                        incoming[q][c] = {};
                        BlockSum face_rate, magnitude_rate;
                        for (const LO face : mesh.faces(cell))
                        {
                            const double sign = mesh.owner_cell(face) == cell ? 1. : -1.;
                            const double packet = sign * packets(face, q);
                            face_rate += packet;
                            magnitude_rate += std::abs(packet);
                            if (sign * phase_flux.local_value(face) < 0)
                                incoming[q][c] += -packet;
                        }
                        const double now = amount[q][c], old = old_amount[q][c];
                        stocks[q].add({now, -old});

                        // Use a common normal unit for a face residual whose stock
                        // or time-integrated rate could be outside normal range.
                        const double largest = std::max(std::abs(now), std::abs(old));
                        const double gross_rate = magnitude_rate.value();
                        if (!std::isfinite(gross_rate))
                            throw std::invalid_argument("QBMM common face balance is unrepresentable.");
                        const int rate_exponent = gross_rate > 0 ? std::ilogb(gross_rate) + std::ilogb(dt) : -2200;
                        const int stock_exponent = largest > 0 ? std::ilogb(largest) : -2200;
                        const int exponent = std::max(stock_exponent, rate_exponent);
                        const int shift = exponent < -1000 || exponent > 1000 ? -exponent : 0;
                        const double scaled_now = std::scalbn(now, shift), scaled_old = std::scalbn(old, shift);
                        const double stock_scale = std::abs(scaled_now) + std::abs(scaled_old);
                        int dt_exponent;
                        const double dt_mantissa = std::frexp(dt, &dt_exponent);
                        const auto add_flux = [&](BlockSum& sum, double rate)
                        {
                            if (shift == 0)
                                append_product(sum, dt, rate);
                            else
                                append_product(sum, dt_mantissa, std::scalbn(rate, dt_exponent + shift));
                        };
                        BlockSum defect;
                        defect += scaled_now;
                        defect += -scaled_old;
                        for (const double rate : face_rate.components())
                            add_flux(defect, rate);
                        BlockSum face_magnitude;
                        for (const double rate : magnitude_rate.components())
                            add_flux(face_magnitude, rate);
                        double cell_error = qbmm_detail::budget_error(
                            defect.value(), stock_scale + face_magnitude.value(), physical_tolerance);
                        if (q == species)
                        {
                            // Retain the count path's independently ordered native balance check.
                            const double rate = FVM::cell_flux_balance(mesh, phase_flux, count_packets, cell);
                            BlockSum flux, count_defect;
                            add_flux(flux, rate);
                            count_defect += scaled_now;
                            count_defect += -scaled_old;
                            count_defect.append(flux);
                            cell_error =
                                std::max(cell_error, qbmm_detail::budget_error(count_defect.value(),
                                                         stock_scale + std::abs(flux.value()), physical_tolerance));
                        }
                        local_error[q] = std::max(local_error[q], cell_error);

                        BlockSum residual;
                        const double stored_rhs = std::scalbn(rhs[q][c], norm_shift);
                        residual += stored_rhs;
                        for (auto entry = local_matrix.graph.row_map(c); entry < local_matrix.graph.row_map(c + 1);
                            ++entry)
                        {
                            const LO column = overlap_columns[local_matrix.graph.entries(entry)];
                            const double coefficient = -local_matrix.values(entry);
                            const double trace = concentrations(column, q);
                            if (norm_shift == 0 || coefficient == 0 || trace == 0)
                                append_product(residual, coefficient, trace);
                            else
                            {
                                int exponent;
                                const double mantissa = std::frexp(coefficient, &exponent);
                                append_product(residual, mantissa, std::scalbn(trace, exponent + norm_shift));
                            }
                        }
                        const double scaled_norm = std::scalbn(norm_scale, norm_shift);
                        const double b = stored_rhs / scaled_norm, r = residual.value() / scaled_norm;
                        append_product(rhs_squared, b, b);
                        residual_norms[q].add(r);
                    }
                    local_sums[sum_channels * q] = rhs_squared.value();
                    if (!std::isfinite(rhs_squared.value()) || !std::isfinite(residual_norms[q].squares.value()))
                        throw std::invalid_argument("QBMM true residual or stock budget is unrepresentable.");
                }
            });
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, channel_count, local_error.data(), error.data());
        std::ranges::transform(stocks, local_units.begin(), &qbmm_detail::StockBudget::unit);
        std::ranges::transform(residual_norms, local_units.begin() + channels, &ResidualNorm::maximum);
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 2 * channel_count, local_units.data(), global_units.data());
        for (size_t q = 0; q < channels; ++q)
        {
            const double largest_residual = global_units[channels + q];
            const double residual_weight = largest_residual > 0 ? residual_norms[q].maximum / largest_residual : 0.;
            local_sums[sum_channels * q + 1] = residual_norms[q].squares.value() * residual_weight * residual_weight;
            const double weight = global_units[q] > 0 ? local_units[q] / global_units[q] : 0.;
            local_sums[sum_channels * q + 2] = stocks[q].change.value() * weight;
            local_sums[sum_channels * q + 3] = stocks[q].magnitude.value() * weight;
        }
        sum_qbmm_budget(*comm, local_sums, sums);
        bool converged = true;
        for (size_t q = 0; q < channels; ++q)
        {
            const auto* totals = sums.data() + sum_channels * q;
            auto& component = result.components[q];
            if (sweep == 0)
                component.initial_residual = error[q];
            component.final_residual = error[q];
            component.linear.iterations = 0; // All work is the explicitly reported common balance sweeps.
            component.linear.rhs_norm = static_cast<double>(rhs_max[q] * std::sqrt(totals[0]));
            component.linear.achieved_tolerance =
                global_units[channels + q] * (totals[0] > 0 ? std::sqrt(totals[1] / totals[0]) : std::sqrt(totals[1]));
            component.linear.converged = std::isfinite(component.linear.rhs_norm) &&
                                         std::isfinite(component.linear.achieved_tolerance) &&
                                         component.linear.achieved_tolerance <= options.tolerance;
            // A closed family cannot spend the configurable solve/physical tolerance on
            // artificial global loss. Continue the WHOLE map until the signed budget
            // is at the binary64 reduction/packet arithmetic scale, with no SI floor.
            const double global_error = qbmm_detail::budget_error(totals[2], totals[3], budget_tolerance);
            converged &= error[q] <= 1 && global_error <= 1 && component.linear.converged;
        }
        if (converged)
        {
            result.sweeps = sweep;
            const auto packets = ws.face_owned->getLocalViewHost(Tpetra::Access::ReadOnly);
            for (size_t f = 0; f < result.owned_flux.size(); ++f)
            {
                const LO row = phase_flux.owned_row(static_cast<LO>(f));
                auto& receipt = result.owned_flux[f];
                for (size_t s = 0; s < species; ++s)
                    receipt.species_molar_flux[s] = packets(row, s);
                receipt.population_number_flux = packets(row, species);
                receipt.shape_flux = {packets(row, species + 1), packets(row, species + 2)};
                receipt.internal_energy_flux = packets(row, species + 3);
            }
            result.consistency_repair_seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - repair_start).count();
            return result;
        }
        if (sweep >= options.max_iterations)
            throw std::runtime_error("QBMM common positive transport exhausted its original scalar iteration budget.");
        collective_detail::collective_local_validation(mesh, "QBMM common positive transport sweep",
            [&]
            {
                for (size_t q = 0; q < channels; ++q)
                    for (size_t c = 0; c < cells; ++c)
                    {
                        const double old = old_amount[q][c];
                        const auto& rates = incoming[q][c];
                        const double rate = rates.value();
                        if (!std::isfinite(rate))
                            throw std::invalid_argument("QBMM common incoming rate is unrepresentable.");
                        const double increment = dt * rate;
                        BlockSum numerator;
                        // Retain both terms through the positive update, including a
                        // tiny arrival or a finite quotient of an overflowing numerator.
                        if ((rate == 0 || std::isnormal(increment)) &&
                            std::isfinite(std::abs(old) + std::abs(increment)))
                        {
                            numerator += old;
                            for (const double part : rates.components())
                                append_product(numerator, dt, part);
                            amount[q][c] = qbmm_explicit_detail::represented(numerator, denominator[c]);
                        }
                        else
                        {
                            int step_exponent, row_exponent;
                            const double step = std::frexp(dt, &step_exponent);
                            const double row = std::frexp(denominator[c], &row_exponent);
                            const int exponent = std::max(old == 0 ? -2200 : std::ilogb(old),
                                rate == 0 ? -2200 : std::ilogb(rate) + step_exponent);
                            numerator += std::scalbn(old, -exponent);
                            for (const double part : rates.components())
                                append_product(numerator, step, std::scalbn(part, step_exponent - exponent));
                            amount[q][c] =
                                qbmm_detail::checked_scale(qbmm_explicit_detail::rounded_rate(numerator, row),
                                    exponent - row_exponent, std::numeric_limits<double>::epsilon());
                        }
                        if (q + 1 != channels && amount[q][c] < 0)
                            throw std::invalid_argument("QBMM positive transport produced a negative channel.");
                    }
            });
    }
}
} // namespace SimpleFluid::Reacting::transport_consistency_detail
