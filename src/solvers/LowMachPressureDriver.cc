/** @file LowMachPressureDriver.cc
 * @brief Native scalar assembly, solve and publication for low-Mach pressure.
 */
#include "solvers/LowMachPressureDriver.hh"
#include "FVM/CellOperators.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/EquationValidation.hh"
#include "equations/details/LinearSolverOptionAgreement.hh"
#include "parallel/CollectiveAgreement.hh"
#include "solvers/BelosLinearSolver.hh"
#include "solvers/details/AssembledPressureOperator.hh"
#include "solvers/details/LowMachMixtureSolverInternal.hh"
#include "solvers/details/LowMachPressurePredictor.hh"
#include "solvers/details/LowMachVentedSurface.hh"
#include "utils/CompensatedSum.hh"
#include "utils/details/FloatingPointMode.hh"
#include <Teuchos_Array.hpp>
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>

namespace SimpleFluid::Reacting
{
struct LowMachPressureDriver::Implementation
{
    using Pack = Equation::Pack;
    using LO = Pack::local_ordinal_type;
    using GO = Pack::global_ordinal_type;
    using Matrix = Pack::matrix_type;

    using Diagonal = vented_detail::FrozenPressureDiagonal;
    struct OrthogonalAssembly
    {
        static constexpr size_t missing = std::numeric_limits<size_t>::max();
        Teuchos::RCP<Matrix> matrix;
        std::optional<GO> gauge;
        LO gauge_row = -1;
        std::vector<size_t> diagonal;
        std::vector<std::array<size_t, 2>> neighbors;
    };

    SP<const Equation::Mesh> mesh;
    Equation::ScalarField correction;
    Equation::VectorField gradient;
    Pack::vector_type pressure_rhs;
    std::optional<Pack::multi_vector_type> border_sources, border_responses;
    Equation::FaceField candidate_flux, material_flux;
    std::optional<Equation::ScalarField> nonlinear_correction;
    BelosLinearSolver<Equation::Pack> solver;
    OrthogonalAssembly orthogonal;
    struct Reconstruction
    {
        Teuchos::RCP<Matrix> matrix;
        std::uint64_t epoch = 0;
        Equation::CellPressureGradient gradient{};
    } reconstruction;

    OrthogonalAssembly prepare_orthogonal(const Equation::Closure& closed, std::optional<GO> gauge) const;
    Teuchos::RCP<Matrix> orthogonal_matrix(
        const Equation::Closure& closed, std::vector<double>& gauge_coupling, std::vector<Diagonal>* slots);

    Teuchos::RCP<Matrix> corrected_matrix(const Equation& equation, const Equation::Closure& closed,
        std::vector<double>& gauge_column, std::vector<double>& gauge_row, std::vector<Diagonal>* slots);

    using CapResponse = vented_detail::CoupledStep::CapResponse;
    Result project(const Equation& equation, const Equation::Input& input, const Equation::Mode& mode,
        const Equation::State& state, const LinearSolverOptions& options, double tolerance, CapResponse* cap,
        vented_detail::CoupledStep* step = nullptr);

    // All grounded columns share one numeric setup. The gauge row is
    // retained even when its own source switches.
    struct Border
    {
        Equation::Closure& closed;
        const Teuchos::RCP<Matrix>& matrix;
        const Pack::vector_type& rhs;
        std::vector<double> gauge_coupling, gauge_row;
        std::span<const Diagonal> slots;
        const LinearSolverOptions& options;
        double volume_defect;
        bool single_cap_cell;
        MultiRhsSolveOptions solve_options;

        bool solve(Implementation& driver, std::span<const double> diagonal, std::span<const double> shift,
            std::span<double> pressure, double& defect, Result& result, CapResponse* cap);

        void defer_cap(Implementation& driver, vented_detail::CoupledStep& step, double dt, bool linear);
        std::optional<Equation::Candidate> refine(Implementation& driver, const Equation::State& state,
            Equation::FaceField& flux, Result& result, CapResponse* cap, vented_detail::CoupledStep& step, double dt);
    };

    explicit Implementation(SP<const Equation::Mesh> grid)
        : mesh(EquationValidation::require_non_null_mesh(std::move(grid), "LowMachPressureDriver")),
          correction(mesh, 0.0, "low_mach_pressure_correction"), gradient(mesh, "low_mach_pressure_gradient"),
          pressure_rhs(mesh->owned_cell_map(), false), candidate_flux(mesh, 0., "candidate_low_mach_flux"),
          material_flux(mesh, "low_mach_material_flux", false)
    {
    }
};

// The topology fixes the column pattern, including zero-mobility faces.
// Grounding eliminates one column and replaces its row by the identity.
auto LowMachPressureDriver::Implementation::prepare_orthogonal(
    const Equation::Closure& closed, std::optional<GO> gauge) const -> OrthogonalAssembly
{
    const auto cells = mesh->owned_cell_map();
    const auto overlap = mesh->overlap_cell_map();
    const auto nc = mesh->num_owned_cells();
    OrthogonalAssembly assembly;
    assembly.gauge = gauge;
    if (gauge)
        assembly.gauge_row = cells->getLocalElement(*gauge);
    const auto visit = [&](auto&& add)
    {
        for (size_t f = 0; f < closed.faces.size(); ++f)
        {
            const auto& law = closed.faces[f];
            if (law.owner < 0)
                continue;
            const std::array endpoints{law.owner, law.neighbor};
            for (size_t side = 0; side < endpoints.size(); ++side)
            {
                const auto row = endpoints[side];
                if (static_cast<size_t>(row) >= nc || row == assembly.gauge_row)
                    continue;
                const auto column = overlap->getGlobalElement(endpoints[1 - side]);
                if (gauge != column)
                    add(f, side, row, column);
            }
        }
    };
    collective_detail::collective_local_validation(*mesh, "Low-Mach pressure graph preparation",
        [&]
        {
            std::vector<std::vector<GO>> columns(nc);
            visit([&](size_t, size_t, LO row, GO column) { columns[row].push_back(column); });
            Teuchos::Array<size_t> widths(nc);
            for (size_t c = 0; c < nc; ++c)
                widths[c] = columns[c].size() + 1;
            assembly.matrix = Teuchos::rcp(new Matrix(cells, widths()));
            std::vector<double> zeros;
            for (size_t c = 0; c < nc; ++c)
            {
                const auto gid = cells->getGlobalElement(static_cast<LO>(c));
                columns[c].push_back(gid);
                zeros.resize(widths[c], 0.);
                assembly.matrix->insertGlobalValues(
                    gid, Teuchos::arrayViewFromVector(columns[c]), Teuchos::arrayViewFromVector(zeros));
            }
        });
    SimpleFluid::detail::collective_stage(
        *cells->getComm(), [] { return std::runtime_error("Low-Mach pressure graph failed on another rank."); },
        [&]
        {
            assembly.matrix->fillComplete();
            const auto graph = assembly.matrix->getCrsGraph()->getLocalGraphHost();
            const auto col_map = assembly.matrix->getColMap();
            const auto slot = [&](LO row, GO column)
            {
                const auto begin = graph.row_map(row), end = graph.row_map(row + 1);
                const auto lid = col_map->getLocalElement(column);
                for (size_t i = begin; i < end; ++i)
                    if (graph.entries(i) == lid)
                        return i;
                throw std::logic_error("Low-Mach pressure graph lost an assembled entry.");
            };
            assembly.diagonal.resize(nc);
            for (size_t c = 0; c < nc; ++c)
            {
                const auto row = static_cast<LO>(c);
                assembly.diagonal[c] = slot(row, cells->getGlobalElement(row));
            }
            assembly.neighbors.resize(closed.faces.size(), {OrthogonalAssembly::missing, OrthogonalAssembly::missing});
            visit([&](size_t f, size_t side, LO row, GO column) { assembly.neighbors[f][side] = slot(row, column); });
        });
    return assembly;
}

auto LowMachPressureDriver::Implementation::orthogonal_matrix(const Equation::Closure& closed,
    std::vector<double>& gauge_coupling, std::vector<Diagonal>* slots) -> Teuchos::RCP<Matrix>
{
    const auto gauge = closed.vented || !closed.reactive ? std::optional<GO>{closed.gauge} : std::nullopt;
    const auto cells = mesh->owned_cell_map();
    const int miss = orthogonal.matrix.is_null() || orthogonal.gauge != gauge ||
                     orthogonal.matrix->getRowMap().getRawPtr() != cells.getRawPtr();
    int rebuild = 0;
    Teuchos::reduceAll(*cells->getComm(), Teuchos::REDUCE_MAX, 1, &miss, &rebuild);
    if (rebuild)
        orthogonal = prepare_orthogonal(closed, gauge);

    collective_detail::collective_local_validation(*mesh, "Low-Mach pressure row assembly",
        [&]
        {
            const auto nc = mesh->num_owned_cells();
            if (closed.vented)
                gauge_coupling.resize(nc);
            if (slots)
                slots->resize(nc);
            const auto values = orthogonal.matrix->getLocalValuesHost(Tpetra::Access::OverwriteAll);
            std::fill_n(values.data(), values.extent(0), 0.);
            // Distinct faces may contribute to the same packed row/column pair.
            for (size_t f = 0; f < closed.faces.size(); ++f)
            {
                const auto& law = closed.faces[f];
                if (law.owner < 0)
                    continue;
                const double coefficient = law.material_mobility();
                const std::array endpoints{law.owner, law.neighbor};
                for (size_t side = 0; side < endpoints.size(); ++side)
                {
                    const auto row = endpoints[side];
                    if (static_cast<size_t>(row) >= nc || row == orthogonal.gauge_row)
                        continue;
                    values(orthogonal.diagonal[row]) += coefficient;
                    const auto column = orthogonal.neighbors[f][side];
                    if (column != OrthogonalAssembly::missing)
                        values(column) -= coefficient;
                    else if (closed.vented)
                        gauge_coupling[row] += coefficient;
                }
            }
            for (size_t c = 0; c < nc; ++c)
            {
                auto& diagonal = values(orthogonal.diagonal[c]);
                if (slots)
                    (*slots)[c] = {orthogonal.diagonal[c], diagonal};
                diagonal = static_cast<LO>(c) == orthogonal.gauge_row ? 1. : diagonal + closed.eos_diagonal[c];
                if (!std::isfinite(diagonal) || diagonal <= 0.)
                    throw std::invalid_argument("Pressure row is not finitely representable and positive.");
            }
        });
    return orthogonal.matrix;
}

// Factor the full pressure operator as a divergence of face responses times
// the cached pressure/gradient reconstruction. The second-ring columns are
// imported by the sparse product, so a rank cut does not lag either gradient.
auto LowMachPressureDriver::Implementation::corrected_matrix(const Equation& equation, const Equation::Closure& closed,
    std::vector<double>& gauge_column, std::vector<double>& gauge_row, std::vector<Diagonal>* slots)
    -> Teuchos::RCP<Matrix>
{
    using SimpleFluid::detail::pressure_reconstruction_matrix;
    const auto cells = mesh->owned_cell_map();
    const auto overlap = mesh->overlap_cell_map();
    const auto nc = mesh->num_owned_cells();
    // The reconstruction depends on geometry and the gradient policy.
    // Its channel map depends only on the owned cell numbering. Different
    // driver histories must agree before entering either collective build.
    const auto epoch = mesh_geometry_epoch(*mesh);
    const bool new_map =
        reconstruction.matrix.is_null() || reconstruction.matrix->getDomainMap().getRawPtr() != cells.getRawPtr();
    const bool stale = epoch != reconstruction.epoch || closed.cell_gradient != reconstruction.gradient;
    const int local = new_map ? 2 : int(stale);
    int rebuild = 0;
    Teuchos::reduceAll(*cells->getComm(), Teuchos::REDUCE_MAX, 1, &local, &rebuild);
    auto gradient_rows = reconstruction.matrix;
    if (rebuild)
    {
        Teuchos::RCP<const Pack::map_type> channel_map;
        if (rebuild == 1)
            channel_map = reconstruction.matrix->getRowMap();
        const auto& cache = equation.gradient_cache();
        gradient_rows = closed.cell_gradient == Equation::CellPressureGradient::Interior
                            ? pressure_reconstruction_matrix<Pack, false>(*mesh, cache, {}, channel_map)
                            : pressure_reconstruction_matrix<Pack, true>(*mesh, cache, {}, channel_map);
    }
    const auto channels = gradient_rows->getRowMap();
    Teuchos::RCP<Matrix> balance, matrix;
    collective_detail::collective_local_validation(*mesh, "Composite material pressure response",
        [&]
        {
            const auto lease = acquire_mesh_execution(*mesh);
            Teuchos::Array<size_t> widths(nc);
            for (size_t c = 0; c < nc; ++c)
                widths[c] = 4 * (1 + mesh->faces(static_cast<LO>(c)).size());
            balance = Teuchos::rcp(new Matrix(cells, widths()));
            std::map<GO, double> row;
            Teuchos::Array<GO> columns;
            Teuchos::Array<double> values;
            for (size_t c = 0; c < nc; ++c)
            {
                const auto cell = static_cast<LO>(c);
                const auto gid = cells->getGlobalElement(cell);
                row.clear();
                // Multiply the face operator alone when its diagonal will
                // be reused. Adding storage first can round the face term away.
                row[4 * gid] = slots ? 0. : closed.eos_diagonal[c];
                for (const auto face : mesh->faces(cell))
                {
                    const auto& law = closed.faces[face];
                    if (law.owner < 0 || law.fraction == 0.)
                        continue;
                    const auto owner = 4 * overlap->getGlobalElement(law.owner);
                    const auto neighbor = 4 * overlap->getGlobalElement(law.neighbor);
                    const double sign = law.owner == cell ? 1. : -1.;
                    row[owner] += sign * law.material_mobility();
                    row[neighbor] -= sign * law.material_mobility();
                    for (GO axis = 0; axis < 3; ++axis)
                    {
                        const double weight = -.5 * sign * law.fraction * law.gradient_mobility.component(axis);
                        if (weight == 0.)
                            continue;
                        row[owner + 1 + axis] += weight;
                        row[neighbor + 1 + axis] += weight;
                    }
                }
                columns.clear();
                values.clear();
                for (const auto& [column, value] : row)
                {
                    if (!std::isfinite(value))
                        throw std::invalid_argument("Nonfinite composite pressure response.");
                    columns.push_back(column);
                    values.push_back(value);
                }
                balance->insertGlobalValues(gid, columns(), values());
            }
        });
    balance->fillComplete(channels, cells);
    SimpleFluid::detail::multiply_pressure_factors<Pack>(*mesh, *balance, *gradient_rows, matrix);
    // The first balance fill can initialize the channel directory collectively.
    // Never retain a new map from a failed assembly before that point.
    if (rebuild)
        reconstruction = {std::move(gradient_rows), epoch, closed.cell_gradient};

    // The skew operator is nonsymmetric. The bordered solve needs both the
    // column eliminated from the grounded rows and the original gauge row.
    // A transpose apply recovers that row on the column owners, even when
    // the gauge reaches cells outside the ordinary one-layer field halo.
    const bool grounded = closed.vented || !closed.reactive;
    if (closed.vented && (closed.reactive || slots))
    {
        Pack::vector_type unit(cells), row(cells);
        unit.putScalar(0.);
        if (cells->isNodeGlobalElement(closed.gauge))
            unit.replaceGlobalValue(closed.gauge, 1.);
        matrix->apply(unit, row, Teuchos::TRANS);
        collective_detail::collective_local_validation(*mesh, "Composite vented gauge response",
            [&]
            {
                const auto value = row.getLocalViewHost(Tpetra::Access::ReadOnly);
                gauge_row.resize(nc);
                gauge_column.assign(nc, 0.);
                for (size_t c = 0; c < nc; ++c)
                    gauge_row[c] = -value(c, 0);
            });
    }
    collective_detail::collective_local_validation(*mesh, "Composite pressure coefficients and gauge",
        [&]
        {
            const auto graph = matrix->getCrsGraph()->getLocalGraphHost();
            const auto columns = matrix->getColMap();
            const auto values = matrix->getLocalValuesHost(Tpetra::Access::ReadWrite);
            if (slots)
                slots->resize(nc);
            for (size_t c = 0; c < nc; ++c)
            {
                const auto gid = cells->getGlobalElement(static_cast<LO>(c));
                double diagonal = 0.;
                for (size_t i = graph.row_map(c); i < graph.row_map(c + 1); ++i)
                {
                    const auto column = columns->getGlobalElement(graph.entries(i));
                    if (!std::isfinite(values(i)))
                        throw std::invalid_argument("Nonfinite corrected pressure coefficient.");
                    if (grounded && gid == closed.gauge)
                        values(i) = column == gid ? 1. : 0.;
                    else if (grounded && column == closed.gauge)
                    {
                        if (closed.vented && (closed.reactive || slots))
                            gauge_column[c] = -values(i);
                        values(i) = 0.;
                    }
                    if (column == gid)
                    {
                        if (slots)
                        {
                            (*slots)[c] = {i, values(i)};
                            if (gid != closed.gauge)
                                values(i) = (*slots)[c].with_storage(closed.eos_diagonal[c]);
                        }
                        diagonal = values(i);
                    }
                }
                if (!(diagonal > 0.) || !std::isfinite(diagonal))
                    throw std::invalid_argument("Corrected pressure row lacks a positive diagonal.");
            }
        });
    return matrix;
}

LowMachPressureDriver::LowMachPressureDriver(SP<const Equation::Mesh> mesh)
    : d(std::make_unique<Implementation>(std::move(mesh)))
{
}

LowMachPressureDriver::~LowMachPressureDriver() = default;

void LowMachPressureDriver::invalidate_numeric_setup()
{
    d->solver.notify_operator_values_changed();
}

LowMachPressureDriver::Result LowMachPressureDriver::project(const Equation& equation, const Equation::Input& input,
    const Equation::Mode& mode, const Equation::State& state, const LinearSolverOptions& options, double tolerance)
{
    return d->project(equation, input, mode, state, options, tolerance, nullptr);
}

LowMachPressureDriver::Result LowMachMixtureSolver::Implementation::project_pressure(
    const LowMachPressureEquation::Input& input, const LowMachPressureEquation::Mode& mode,
    const vented_detail::Boundary* vented)
{
    auto* step = vented && vented->coupled && vented->coupled->predict ? vented->coupled : nullptr;
    if (step)
        step->invalidate_sensitivity();
    auto* cap = step && step->screening && vented->heights && vented->heights->full_height ? &step->cap : nullptr;
    return pressure_driver.d->project(frame_pressure(), input, mode, {trial_flux, mechanical_pressure, u},
        options.linear, options.continuity_tolerance, cap, step);
}

bool LowMachPressureDriver::Implementation::Border::solve(Implementation& driver, std::span<const double> diagonal,
    std::span<const double> shift, std::span<double> pressure, double& defect, Result& result, CapResponse* cap)
{
    const auto& grid = *driver.mesh;
    const auto map = grid.owned_cell_map();
    const auto& comm = *map->getComm();
    const auto nc = grid.num_owned_cells();
    const auto gauged = [&](GO row) { return row == closed.gauge; };
    auto& sources = driver.border_sources;
    auto& responses = driver.border_responses;
    collective_detail::collective_local_validation(grid, "Bordered pressure columns",
        [&]
        {
            if (solve_options.column_policies.empty())
            {
                // When the entire cap belongs to the gauge cell, the datum
                // fixes its increment to zero. The gauge response is unused
                // and the cap RHS vanishes on every remaining row.
                const size_t width = single_cap_cell ? 2 : (cap ? 4 : 3);
                // Only storage survives a solve. Every RHS entry is
                // overwritten below and the solver starts from zero.
                const auto prepare = [&](auto& columns)
                {
                    if (!columns || columns->getNumVectors() != width || columns->getMap().get() != map.get())
                        columns.emplace(map, width, false);
                };
                prepare(sources);
                prepare(responses);
                solve_options.solver = options;
                solve_options.column_policies.resize(width, {options.tolerance, 0., 0.});
                solve_options.column_policies.front() = {
                    options.tolerance, options.absolute_tolerance, result.linear_rhs_norm_floor};
            }
            const auto source = rhs.getLocalViewHost(Tpetra::Access::ReadOnly);
            auto columns = sources->getLocalViewHost(Tpetra::Access::OverwriteAll);
            for (size_t c = 0; c < nc; ++c)
            {
                const bool gauge = gauged(map->getGlobalElement(static_cast<LO>(c)));
                columns(c, 0) = gauge || shift.empty() ? source(c, 0) : source(c, 0) + shift[c];
                columns(c, 1) = gauge ? 0. : closed.volume_weights[c];
                if (single_cap_cell)
                    continue;
                columns(c, 2) = gauge_coupling[c];
                if (cap)
                    columns(c, 3) = gauge ? 0. : closed.cap_weights[c];
            }
        });
    result.linear =
        driver.solver.solve_multi_rhs_from_zero_with_statistics(matrix, *sources, *responses, solve_options);
    if (!result.linear.converged)
        return false;

    // On the grounded rows write delta_p = x - y*lambda + w*alpha.
    // x and y respond to the working target and normalized cell volumes.
    // A distributed cap also needs w for the gauge coupling. At the
    // grounded cell x=y=0 and w=1. Its original continuity row and the
    // cap-area mean delta_p=0 determine the two scalar unknowns.
    enum Term : size_t
    {
        CapX,
        CapY,
        CapW,
        GaugeRhs,
        GaugeVolume,
        LinkX,
        LinkY,
        EosW,
        CapZ,
        LinkZ,
        GaugeCap,
        Count
    };
    using SimpleFluid::detail::CompensatedSum;
    std::array<CompensatedSum<double>, Count> sums;
    const auto response = responses->getLocalViewHost(Tpetra::Access::ReadOnly);
    const auto w_at = [&](size_t c, bool gauge) { return gauge ? 1. : (single_cap_cell ? 0. : response(c, 2)); };
    const auto z_at = [&](size_t c) { return single_cap_cell ? 0. : response(c, 3); };
    for (size_t c = 0; c < nc; ++c)
    {
        const bool gauge = gauged(map->getGlobalElement(static_cast<LO>(c)));
        const double x = gauge && single_cap_cell ? 0. : response(c, 0);
        const double y = gauge && single_cap_cell ? 0. : response(c, 1);
        const double w = w_at(c, gauge);
        sums[CapX] += closed.cap_weights[c] * x;
        sums[CapY] += closed.cap_weights[c] * y;
        sums[CapW] += closed.cap_weights[c] * w;
        const double link = closed.corrected ? gauge_row[c] : gauge_coupling[c];
        sums[LinkX] += link * x;
        sums[LinkY] += link * y;
        if (cap)
        {
            sums[CapZ] += closed.cap_weights[c] * z_at(c);
            sums[LinkZ] += link * z_at(c);
            if (gauge)
                sums[GaugeCap] += closed.cap_weights[c];
        }
        sums[EosW] += diagonal[c] * w;
        if (gauge)
        {
            sums[GaugeRhs] += std::fma(-volume_defect, closed.volume_weights[c], closed.continuity_rhs[c]);
            if (!shift.empty())
                sums[GaugeRhs] += shift[c];
            sums[GaugeVolume] += closed.volume_weights[c];
        }
    }
    std::array<double, Count> local{}, global{};
    for (size_t term = 0; term < Count; ++term)
        local[term] = sums[term].value();
    Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, int(cap ? Count : CapZ), local.data(), global.data());
    if (!std::isfinite(global[CapW]) || global[CapW] <= 0)
        return false;
    const double cap_x = global[CapX] / global[CapW];
    const double cap_y = global[CapY] / global[CapW];
    const double denominator = std::fma(global[EosW], cap_y, global[GaugeVolume] + global[LinkY]);
    const double lambda = std::fma(global[EosW], cap_x, global[GaugeRhs] + global[LinkX]) / denominator;
    const double alpha = std::fma(lambda, cap_y, -cap_x);
    defect = volume_defect + lambda;
    if (!std::isfinite(denominator) || denominator <= 0 || !std::isfinite(alpha) || !std::isfinite(defect))
        return false;
    // With H the frozen pressure operator, v the normalized volume
    // weights and c the cap weights, solve H q + c f = v, c^T q = 0.
    // The extra grounded column z uses the same border as y. Replacing
    // the provisional volume mode by a cap rate changes only the next
    // guess. The physical projection below still uses the original RHS.
    if (cap)
    {
        cap->fraction = 0.;
        const double cap_z = global[CapZ] / global[CapW];
        const double cap_denominator = std::fma(global[EosW], cap_z, global[GaugeCap] + global[LinkZ]);
        const double fraction = cap_denominator >= denominator ? denominator / cap_denominator : 0.;
        if (fraction > 0.)
        {
            int valid = 1;
            collective_detail::collective_local_validation(grid, "Coupled cap pressure response",
                [&]
                {
                    cap->pressure_per_rate.resize(nc);
                    for (size_t c = 0; c < nc; ++c)
                    {
                        const bool gauge = gauged(map->getGlobalElement(static_cast<LO>(c)));
                        if (single_cap_cell)
                            cap->pressure_per_rate[c] = gauge ? 0. : response(c, 1) / fraction;
                        else
                            cap->pressure_per_rate[c] =
                                (response(c, 1) - fraction * z_at(c) + w_at(c, gauge) * (fraction * cap_z - cap_y)) /
                                fraction;
                        valid &= std::isfinite(cap->pressure_per_rate[c]);
                    }
                });
            int all_valid = 0;
            Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, 1, &valid, &all_valid);
            if (all_valid)
                cap->fraction = fraction;
        }
    }

    for (size_t c = 0; c < nc; ++c)
    {
        const bool gauge = gauged(map->getGlobalElement(static_cast<LO>(c)));
        pressure[c] =
            gauge ? alpha : std::fma(alpha, w_at(c, gauge), std::fma(-lambda, response(c, 1), response(c, 0)));
    }
    return true;
}

// A pressure step may pass in one solve while moving the cap would still
// need a different tangent. Keep the same graph until the restage decision.
// A provisional move can be deferred only after checking its sensitivity.
void LowMachPressureDriver::Implementation::Border::defer_cap(
    Implementation& driver, vented_detail::CoupledStep& step, double dt, bool linear)
{
    const auto map = driver.mesh->owned_cell_map();
    const auto gauge = map->getLocalElement(closed.gauge);
    const auto failure = SimpleFluid::detail::capture_local_failure(
        [&]
        {
            std::vector<double> diagonal(step.active_compliance);
            for (auto& value : diagonal)
                value /= dt;
            // Retain only the border data. The cap columns are independent
            // of the provisional continuity RHS and its volume defect.
            Equation::Closure frozen{};
            frozen.gauge = closed.gauge;
            frozen.corrected = closed.corrected;
            frozen.cap_weights = std::move(closed.cap_weights);
            frozen.volume_weights = std::move(closed.volume_weights);
            // Recovery has succeeded. Transfer the rows into the pending
            // response and clear them only if the tangent is requested.
            frozen.continuity_rhs = std::move(closed.continuity_rhs);
            std::vector<double> scratch(diagonal.size());
            const double ideal = linear ? closed.residuals.vented_volume_rate_defect * step.cap.fraction : 0.;
            if (linear)
            {
                const auto first = driver.correction.owned_read_view();
                for (size_t c = 0; c < scratch.size(); ++c)
                    scratch[c] = first(c, 0);
            }
            step.refresh_cap = [&driver, linear, ideal, dt, matrix = matrix, gauge, diagonal = std::move(diagonal),
                                   indices = std::vector<Diagonal>(slots.begin(), slots.end()),
                                   frozen = std::move(frozen), coupling = std::move(gauge_coupling),
                                   row = std::move(gauge_row), options = options, single = single_cap_cell,
                                   scratch = std::move(scratch)](
                                   vented_detail::CoupledStep& frame, double represented) mutable
            {
                auto& cap = frame.cap;
                const auto& comm = *matrix->getRowMap()->getComm();
                if (linear)
                {
                    // x + q*d solves the frozen cap problem at the first
                    // tangent. Use the proposal directly if the nonlinear
                    // response also resolves it at both displacements.
                    const auto n = scratch.size();
                    const vented_detail::PressurePredictor predictor{frame.response, frame.fixed_compliance,
                        n ? frame.response.size() / n : 0, dt, frame.intervals, frame.pressure_tolerance};
                    if (predictor.resolves_cap_move(
                            comm, scratch, cap.pressure_per_rate, ideal, represented, options.tolerance))
                        return;
                }
                cap.fraction = 0.;
                driver.solver.notify_operator_values_changed();
                Border system{frozen, matrix, driver.pressure_rhs, std::move(coupling), std::move(row), indices,
                    options, 0., single};
                const auto error = SimpleFluid::detail::capture_local_failure(
                    [&]
                    {
                        // The sensitivity has no continuity load. Keep its
                        // column zero without an iteration-zero GMRES deflation.
                        system.solve_options.active_columns.assign(single ? 2 : 4, true);
                        system.solve_options.active_columns.front() = false;
                        // The deferred solve runs after projection and before
                        // the next corrector overwrites this private vector.
                        driver.pressure_rhs.putScalar(0.);
                        std::ranges::fill(frozen.continuity_rhs, 0.);
                        auto values = matrix->getLocalValuesHost(Tpetra::Access::ReadWrite);
                        for (size_t c = 0; c < indices.size(); ++c)
                            if (static_cast<LO>(c) != gauge)
                            {
                                auto& value = values(indices[c].slot);
                                value = indices[c].with_storage(diagonal[c]);
                                if (!std::isfinite(value) || value <= 0.)
                                    throw std::domain_error("Invalid endpoint pressure tangent.");
                            }
                    });
                if (SimpleFluid::detail::any_rank_failed(comm, error))
                    return;
                Result result;
                double defect = 0.;
                const auto failed = SimpleFluid::detail::capture_local_failure(
                    [&]
                    {
                        if (!system.solve(driver, diagonal, {}, scratch, defect, result, &cap))
                            cap.fraction = 0.;
                    });
                if (SimpleFluid::detail::any_rank_failed(comm, failed))
                    cap.fraction = 0.;
            };
        });
    if (SimpleFluid::detail::any_rank_failed(*map->getComm(), failure))
    {
        step.refresh_cap = {};
        step.cap.fraction = 0.;
    }
}

std::optional<LowMachPressureDriver::Equation::Candidate> LowMachPressureDriver::Implementation::Border::refine(
    Implementation& driver, const Equation::State& state, Equation::FaceField& flux, Result& result, CapResponse* cap,
    vented_detail::CoupledStep& step, double dt)
{
    const auto& grid = *driver.mesh;
    const auto map = grid.owned_cell_map();
    const auto& comm = *map->getComm();
    const auto nc = grid.num_owned_cells();
    const auto gauge = map->getLocalElement(closed.gauge);
    const vented_detail::PressurePredictor predictor{step.response, step.fixed_compliance,
        nc ? step.response.size() / nc : 0, dt, step.intervals, step.pressure_tolerance, closed.continuity_rhs,
        closed.volume_weights, closed.residuals.vented_volume_rate_defect};
    Result trial;
    trial.linear_rhs_norm_floor = result.linear_rhs_norm_floor;
    CapResponse sensitivity;
    double defect = 0.;
    std::vector<double> applied;
    const auto iterate =
        [&](std::span<const double> diagonal, std::span<const double> shift, std::span<double> pressure)
    {
        // Assemble every tangent from the same frozen face operator.
        driver.solver.notify_operator_values_changed();
        const auto error = SimpleFluid::detail::capture_local_failure(
            [&]
            {
                const auto values = matrix->getLocalValuesHost(Tpetra::Access::ReadWrite);
                applied.assign(diagonal.begin(), diagonal.end());
                const auto source = rhs.getLocalViewHost(Tpetra::Access::ReadOnly);
                for (size_t c = 0; c < nc; ++c)
                {
                    const bool grounded = static_cast<LO>(c) == gauge;
                    const double base =
                        grounded ? std::fma(-volume_defect, closed.volume_weights[c], closed.continuity_rhs[c])
                                 : source(c, 0);
                    if (!std::isfinite(diagonal[c]) || !std::isfinite(base + shift[c]))
                        throw std::domain_error("Nonfinite pressure tangent.");
                    if (grounded)
                        continue;
                    const double value = slots[c].with_storage(diagonal[c]);
                    if (!std::isfinite(value) || value <= 0.)
                        throw std::domain_error("Invalid pressure tangent.");
                    values(slots[c].slot) = value;
                }
            });
        if (SimpleFluid::detail::any_rank_failed(comm, error))
            return false;
        return solve(driver, diagonal, shift, pressure, defect, trial, cap ? &sensitivity : nullptr);
    };
    const auto first = driver.correction.owned_data().getLocalViewHost(Tpetra::Access::ReadOnly);
    const auto refined = predictor.refine(comm, {first.data(), nc}, iterate);
    if (!refined.converged)
        return std::nullopt;
    const bool linear = refined.solves == 1;
    if (linear)
        defect = closed.residuals.vented_volume_rate_defect;

    // Recovery multiplies the diagonal by the correction, so use the
    // integrated secant there. Height sensitivity uses the endpoint tangent.
    // Retain the original field and border until the physical gates pass.
    std::vector<double> secant;
    const auto error = SimpleFluid::detail::capture_local_failure(
        [&]
        {
            // A linear prediction already lives in the correction field.
            // Keep it intact for fallback when a nonlinear iterate is used.
            if (!linear)
            {
                if (!driver.nonlinear_correction)
                    driver.nonlinear_correction.emplace(driver.mesh, 0., "nonlinear_pressure_correction");
                auto values = driver.nonlinear_correction->owned_write_view();
                for (size_t c = 0; c < nc; ++c)
                    values(c, 0) = refined.pressure[c];
            }
            secant = closed.eos_diagonal;
            step.active_compliance.resize(nc);
            for (size_t c = 0; c < nc; ++c)
            {
                const double dp = linear ? first(c, 0) : refined.pressure[c];
                const auto phases = predictor.phases(c);
                const auto q = gas_response(phases, predictor.fixed[c], dp);
                step.active_compliance[c] = q.tangent;
                if (dp != 0.)
                    secant[c] = (q.change / dp) / dt;
                if (!q.valid || !std::isfinite(secant[c]))
                    throw std::domain_error("Nonfinite integrated gas response.");
            }
        });
    if (!SimpleFluid::detail::any_rank_failed(comm, error))
    {
        auto& candidate = linear ? driver.correction : *driver.nonlinear_correction;
        candidate.sync_ghosts();
        // A dry starting branch can have zero storage everywhere even
        // though the correction reactivates a previously observed source.
        const bool reactive = std::exchange(closed.reactive, true);
        std::swap(defect, closed.residuals.vented_volume_rate_defect);
        secant.swap(closed.eos_diagonal);
        std::optional<Equation::Candidate> recovered;
        const auto failure = SimpleFluid::detail::capture_local_failure(
            [&]
            {
                recovered.emplace(closed.equation->recover_impl(
                    closed, candidate, state, {flux, driver.gradient}, &driver.material_flux));
            });
        if (!SimpleFluid::detail::any_rank_failed(comm, failure))
        {
            if (!linear)
            {
                if (cap)
                    *cap = std::move(sensitivity);
                result = std::move(trial);
            }
            if (cap && cap->fraction > 0.)
            {
                // Check the *change* in the residual of Hq+cf=w. A small
                // pressure residual need not imply a small sensitivity error.
                int local = 0, refresh = 0;
                for (size_t c = 0; c < nc; ++c)
                {
                    const double old = linear ? secant[c] : applied[c];
                    const double delta = step.active_compliance[c] / dt - old;
                    local |= std::abs(delta * cap->pressure_per_rate[c] * cap->fraction) >
                             options.tolerance * closed.volume_weights[c];
                }
                Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &local, &refresh);
                if (refresh)
                    defer_cap(driver, step, dt, linear);
            }
            return recovered;
        }
        closed.reactive = reactive;
        std::swap(defect, closed.residuals.vented_volume_rate_defect);
        secant.swap(closed.eos_diagonal);
    }
    step.active_compliance.clear();
    return std::nullopt;
}

LowMachPressureDriver::Result LowMachPressureDriver::Implementation::project(const Equation& equation,
    const Equation::Input& input, const Equation::Mode& mode, const Equation::State& state,
    const LinearSolverOptions& options, double tolerance, CapResponse* cap, vented_detail::CoupledStep* step)
{
    if (cap)
        cap->fraction = 0.;
    const auto& grid = *mesh;
    collective_detail::collective_local_validation(grid, "Low-Mach pressure solve controls and state",
        [&]
        {
            BelosLinearSolver<Pack>::validate_options(options);
            if (&grid != &equation.mesh())
                throw std::invalid_argument("Low-Mach pressure driver and equation must share the same mesh.");
            EquationValidation::require_mesh_match(grid, state.corrected_carrier_flux, "LowMachPressureDriver");
            EquationValidation::require_mesh_match(grid, state.mechanical_pressure, "LowMachPressureDriver");
            EquationValidation::require_mesh_match(grid, state.velocity, "LowMachPressureDriver");
            const auto pressures = state.mechanical_pressure.local_read_view();
            const auto velocities = state.velocity.local_read_view();
            for (size_t c = 0; c < grid.num_owned_cells(); ++c)
            {
                if (!std::isfinite(pressures(c, 0)))
                    throw std::invalid_argument("Nonfinite mechanical pressure.");
                for (size_t axis = 0; axis < 3; ++axis)
                    if (!std::isfinite(velocities(c, axis)))
                        throw std::invalid_argument("Nonfinite projection velocity.");
            }
        });
    const auto map = grid.owned_cell_map();
    const auto& comm = *map->getComm();
    // On disagreement preserve field-specific diagnostics. The bordered path
    // checks batch controls below. Belos checks them even for a single column.
    // Agree the projection mode before any rank enters ALE validation.
    // Standalone equation users retain their own collective checks.
    const auto controls = collective_detail::linear_controls(options, options.absolute_tolerance,
        options.max_batch_width, options.multi_rhs_policy, input.time_step, tolerance, mode.index(),
        input.vented_cap.has_value(), input.cell_gradient);
    const bool uniform = collective_detail::uniform_controls(comm, controls);
    if (!uniform)
        collective_detail::require_uniform_linear_options(grid, options, "Pressure");

    // Each material pass overwrites every owned face, imports its own
    // halo and consumes the result before the next pass starts.
    auto closed =
        uniform ? equation.close_impl(input, mode, tolerance, &material_flux) : equation.close(input, mode, tolerance);
    const auto nc = grid.num_owned_cells();
    Teuchos::RCP<Pack::matrix_type> matrix;
    const double volume_defect = closed.vented ? closed.residuals.global_compatibility_residual : 0.;
    std::vector<double> gauge_coupling, gauge_row;
    std::vector<Diagonal> slots;
    // Nonzero compatible RHS, distributed cap support, and any
    // disqualification of the stationary zero increment.
    std::array<int, 3> local_flags{}, global_flags{};
    local_flags[2] = !step || !step->stationary_contact || SimpleFluid::detail::floating_point_mode() != FE_TONEAREST;
    const auto gauged = [&](GO row) { return (closed.vented || !closed.reactive) && row == closed.gauge; };
    solver.notify_operator_values_changed();
    if (closed.corrected)
    {
        if (options.backend == LinearSolverBackend::Cg || options.preconditioner == LinearPreconditioner::DIC ||
            options.preconditioner == LinearPreconditioner::MueLuSymmetric)
            throw std::invalid_argument("Composite skew pressure requires a nonsymmetric linear policy.");
        matrix = corrected_matrix(equation, closed, gauge_coupling, gauge_row, step ? &slots : nullptr);
    }
    else
        matrix = orthogonal_matrix(closed, gauge_coupling, step ? &slots : nullptr);
    collective_detail::collective_local_validation(grid, "Low-Mach pressure right-hand side",
        [&]
        {
            if (!local_flags[2])
            {
                const auto p = state.mechanical_pressure.owned_read_view();
                const auto u = state.velocity.owned_read_view();
                const auto flux = input.predictor_carrier_flux.owned_read_view();
                for (size_t f = 0; f < grid.num_owned_faces(); ++f)
                    local_flags[2] |= flux(f, 0) != 0.;
                for (size_t c = 0; c < nc; ++c)
                    local_flags[2] |= p(c, 0) != 0. || u(c, 0) != 0. || u(c, 1) != 0. || u(c, 2) != 0. ||
                                      !(step->intervals[c].lower < 0. && step->intervals[c].upper > 0.);
            }
            auto rhs_values = pressure_rhs.getLocalViewHost(Tpetra::Access::OverwriteAll);
            for (size_t c = 0; c < nc; ++c)
            {
                const GO row = map->getGlobalElement(static_cast<LO>(c));
                const double source = closed.vented
                                          ? std::fma(-volume_defect, closed.volume_weights[c], closed.continuity_rhs[c])
                                          : closed.continuity_rhs[c];
                if (!std::isfinite(source))
                    throw std::invalid_argument("Pressure right-hand side is not finitely representable.");
                local_flags[0] |= source != 0.;
                local_flags[1] |= closed.vented && row != closed.gauge && closed.cap_weights[c] != 0.;
                rhs_values(c, 0) = gauged(row) ? 0 : source;
            }
        });
    correction.owned_data().putScalar(0);
    // Use an L2 residual allowance of one eighth of the physical gate when the
    // RHS alone would demand sub-roundoff accuracy. Recovery checks the original gate.
    Result result;
    result.linear_rhs_norm_floor =
        std::min(std::numeric_limits<double>::max(), (closed.continuity_limit / 8) / options.tolerance);
    // Also agree on the cap layout for a dry branch that can reactivate
    // during Newton refinement. Every owner must choose the same width.
    if (closed.vented && (closed.reactive || step))
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, int(local_flags.size()), local_flags.data(), global_flags.data());
    std::optional<Equation::Candidate> refined;
    const bool bordered = closed.reactive && global_flags[0] != 0;
    if (!uniform && (bordered || step))
        collective_detail::require_uniform_batch_options(
            grid, options, "Pressure linear batch width", "Pressure linear batch policy");
    Border border{closed, matrix, pressure_rhs, std::move(gauge_coupling), std::move(gauge_row), slots, options,
        volume_defect, global_flags[1] == 0};
    // A roundoff-level volume mismatch can advect a trace population
    // into a vacant neighbor. Try the stationary initial guess only when
    // every rank has an unforced contact and the full residual passes.
    const auto stationary =
        step && uniform && !global_flags[2]
            ? vented_detail::stationary_pressure_norm(comm, closed.continuity_rhs, closed.volume_weights, volume_defect,
                  closed.continuity_limit,
                  std::max(options.absolute_tolerance, options.tolerance * result.linear_rhs_norm_floor))
            : std::nullopt;
    if (step && !stationary)
        step->stationary_contact = false;
    if (stationary)
    {
        closed.residuals.vented_volume_rate_defect = volume_defect;
        result.linear.converged = true;
        result.linear.rhs_norm = *stationary;
        const double scale = std::max(*stationary, result.linear_rhs_norm_floor);
        result.linear.achieved_tolerance = scale > 0. ? *stationary / scale : *stationary;
        collective_detail::collective_local_validation(grid, "Stationary pressure initial guess",
            [&]
            {
                result.linear.column_statistics.push_back(
                    {true, true, result.linear.achieved_tolerance, *stationary, *stationary});
            });
    }
    else if (bordered)
    {
        bool solved;
        {
            auto values = correction.owned_data().getLocalViewHost(Tpetra::Access::OverwriteAll);
            solved = border.solve(*this, closed.eos_diagonal, {}, {values.data(), nc},
                closed.residuals.vented_volume_rate_defect, result, cap);
        }
        if (!solved)
        {
            // An optional cap column must not veto a valid projection.
            if (cap && !border.single_cap_cell)
                return project(equation, input, mode, state, options, tolerance, nullptr, step);
            throw std::runtime_error("Vented low-Mach pressure failed its grounded true residual gate.");
        }
    }
    else
    {
        result.linear = solver.solve_with_statistics(matrix, pressure_rhs, correction.owned_data(), options,
            LinearResidualScaling{result.linear_rhs_norm_floor});
        if (closed.vented)
        {
            SimpleFluid::detail::CompensatedSum<double> cap_mean;
            auto values = correction.owned_data().getLocalViewHost(Tpetra::Access::ReadWrite);
            for (size_t c = 0; c < nc; ++c)
                cap_mean += closed.cap_weights[c] * values(c, 0);
            const double local_cap_mean = cap_mean.value();
            double global_cap_mean = 0;
            Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &local_cap_mean, &global_cap_mean);
            for (size_t c = 0; c < nc; ++c)
                values(c, 0) -= global_cap_mean;
            closed.residuals.vented_volume_rate_defect = volume_defect;
        }
    }
    if (!result.linear.converged)
        throw std::runtime_error("Low-Mach pressure failed its true residual gate.");
    if (step)
    {
        refined = border.refine(*this, state, candidate_flux, result, cap, *step, input.time_step);
        if (!refined)
        {
            // The original linear pressure still has to pass recovery.
            // Its starting tangent cannot certify a cap sweep at the endpoint.
            step->invalidate_sensitivity();
        }
    }
    if (!refined)
        correction.sync_ghosts();
    const auto candidate =
        refined ? std::move(*refined)
                : equation.recover_impl(closed, correction, state, {candidate_flux, gradient}, &material_flux);
    static_cast<Equation::PhysicalResiduals&>(result) = candidate.residuals;
    {
        auto pressures = state.mechanical_pressure.owned_write_view();
        auto velocities = state.velocity.owned_write_view();
        for (size_t c = 0; c < nc; ++c)
        {
            pressures(c, 0) = candidate.mechanical_pressure[c];
            for (size_t axis = 0; axis < 3; ++axis)
                velocities(c, axis) = candidate.velocity[c].component(axis);
        }
    }
    state.mechanical_pressure.sync_ghosts();
    state.velocity.sync_ghosts();
    state.corrected_carrier_flux.owned_data().update(1.0, candidate_flux.owned_data(), 0.0);
    // Recovery has already synchronized the entire candidate on this mesh.
    state.corrected_carrier_flux.overlap_data().update(1.0, candidate_flux.overlap_data(), 0.0);
    return result;
}
} // namespace SimpleFluid::Reacting
