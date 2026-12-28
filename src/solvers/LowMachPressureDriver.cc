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
#include "solvers/details/LowMachVentedSurface.hh"
#include "utils/CompensatedSum.hh"
#include <Teuchos_Array.hpp>
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>

namespace SimpleFluid::Reacting
{
struct LowMachPressureDriver::Implementation
{
    using Pack = Equation::Pack;
    using LO = Pack::local_ordinal_type;
    using GO = Pack::global_ordinal_type;
    using Matrix = Pack::matrix_type;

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
    BelosLinearSolver<Equation::Pack> solver;
    OrthogonalAssembly orthogonal;

    OrthogonalAssembly prepare_orthogonal(const Equation::Closure& closed, std::optional<GO> gauge) const;
    Teuchos::RCP<Matrix> orthogonal_matrix(const Equation::Closure& closed, std::vector<double>& gauge_coupling);

    Teuchos::RCP<Matrix> corrected_matrix(const Equation& equation, const Equation::Closure& closed,
        std::vector<double>& gauge_column, std::vector<double>& gauge_row) const;

    using CapResponse = vented_detail::CoupledStep::CapResponse;
    Result project(const Equation& equation, const Equation::Input& input, const Equation::Mode& mode,
        const Equation::State& state, const LinearSolverOptions& options, double tolerance, CapResponse* cap);

    explicit Implementation(SP<const Equation::Mesh> grid)
        : mesh(EquationValidation::require_non_null_mesh(std::move(grid), "LowMachPressureDriver")),
          correction(mesh, 0.0, "low_mach_pressure_correction"), gradient(mesh, "low_mach_pressure_gradient")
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

auto LowMachPressureDriver::Implementation::orthogonal_matrix(
    const Equation::Closure& closed, std::vector<double>& gauge_coupling) -> Teuchos::RCP<Matrix>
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
    std::vector<double>& gauge_column, std::vector<double>& gauge_row) const -> Teuchos::RCP<Matrix>
{
    using SimpleFluid::detail::pressure_reconstruction_matrix;
    const auto cells = mesh->owned_cell_map();
    const auto overlap = mesh->overlap_cell_map();
    const auto nc = mesh->num_owned_cells();
    Teuchos::RCP<const Pack::map_type> channels;
    const auto& cache = equation.gradient_cache();
    const auto reconstruction = closed.cell_gradient == Equation::CellPressureGradient::Interior
                                    ? pressure_reconstruction_matrix<Pack, false>(*mesh, cache, {}, channels)
                                    : pressure_reconstruction_matrix<Pack, true>(*mesh, cache, {}, channels);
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
                row[4 * gid] = closed.eos_diagonal[c];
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
    SimpleFluid::detail::multiply_pressure_factors<Pack>(*mesh, *balance, *reconstruction, matrix);

    // The skew operator is nonsymmetric. The bordered solve needs both the
    // column eliminated from the grounded rows and the original gauge row.
    // A transpose apply recovers that row on the column owners, even when
    // the gauge reaches cells outside the ordinary one-layer field halo.
    const bool grounded = closed.vented || !closed.reactive;
    if (closed.vented && closed.reactive)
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
                        if (closed.vented && closed.reactive)
                            gauge_column[c] = -values(i);
                        values(i) = 0.;
                    }
                    if (column == gid)
                        diagonal = values(i);
                }
                if (!(diagonal > 0.))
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
    auto* step = vented ? vented->coupled : nullptr;
    auto* cap = step && step->screening && vented->heights && vented->heights->full_height ? &step->cap : nullptr;
    return pressure_driver.d->project(*pressure, input, mode, {trial_flux, mechanical_pressure, u}, options.linear,
        options.continuity_tolerance, cap);
}

LowMachPressureDriver::Result LowMachPressureDriver::Implementation::project(const Equation& equation,
    const Equation::Input& input, const Equation::Mode& mode, const Equation::State& state,
    const LinearSolverOptions& options, double tolerance, CapResponse* cap)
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
    const auto controls = collective_detail::linear_controls(
        options, options.absolute_tolerance, options.max_batch_width, options.multi_rhs_policy);
    const bool uniform = collective_detail::uniform_controls(comm, controls);
    if (!uniform)
        collective_detail::require_uniform_linear_options(grid, options, "Pressure");

    auto closed = equation.close(input, mode, tolerance);
    const auto nc = grid.num_owned_cells();
    Teuchos::RCP<Pack::matrix_type> matrix;
    auto rhs = Teuchos::rcp(new Pack::vector_type(map));
    const double volume_defect = closed.vented ? closed.residuals.global_compatibility_residual : 0.;
    std::vector<double> gauge_coupling, gauge_row;
    int local_nonzero_source = 0;
    const auto gauged = [&](GO row) { return (closed.vented || !closed.reactive) && row == closed.gauge; };
    solver.notify_operator_values_changed();
    if (closed.corrected)
    {
        if (options.backend == LinearSolverBackend::Cg || options.preconditioner == LinearPreconditioner::DIC ||
            options.preconditioner == LinearPreconditioner::MueLuSymmetric)
            throw std::invalid_argument("Composite skew pressure requires a nonsymmetric linear policy.");
        matrix = corrected_matrix(equation, closed, gauge_coupling, gauge_row);
    }
    else
        matrix = orthogonal_matrix(closed, gauge_coupling);
    collective_detail::collective_local_validation(grid, "Low-Mach pressure right-hand side",
        [&]
        {
            auto rhs_values = rhs->getLocalViewHost(Tpetra::Access::OverwriteAll);
            for (size_t c = 0; c < nc; ++c)
            {
                const GO row = map->getGlobalElement(static_cast<LO>(c));
                const double source = closed.vented
                                          ? std::fma(-volume_defect, closed.volume_weights[c], closed.continuity_rhs[c])
                                          : closed.continuity_rhs[c];
                if (!std::isfinite(source))
                    throw std::invalid_argument("Pressure right-hand side is not finitely representable.");
                local_nonzero_source |= source != 0.;
                rhs_values(c, 0) = gauged(row) ? 0 : source;
            }
        });
    correction.owned_data().putScalar(0);
    // Use an L2 residual allowance of one eighth of the physical gate when the
    // RHS alone would demand sub-roundoff accuracy. Recovery checks the original gate.
    Result result;
    result.linear_rhs_norm_floor =
        std::min(std::numeric_limits<double>::max(), (closed.continuity_limit / 8) / options.tolerance);
    int nonzero_source = 0;
    if (closed.vented && closed.reactive)
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &local_nonzero_source, &nonzero_source);
    const bool bordered = nonzero_source != 0;
    if (bordered)
    {
        if (!uniform)
            collective_detail::require_uniform_batch_options(
                grid, options, "Pressure linear batch width", "Pressure linear batch policy");
        Pack::multi_vector_type sources(map, cap ? 4 : 3), responses(map, cap ? 4 : 3);
        {
            const auto source = rhs->getLocalViewHost(Tpetra::Access::ReadOnly);
            auto columns = sources.getLocalViewHost(Tpetra::Access::OverwriteAll);
            for (size_t c = 0; c < nc; ++c)
            {
                const bool gauge = gauged(map->getGlobalElement(static_cast<LO>(c)));
                columns(c, 0) = source(c, 0);
                columns(c, 1) = gauge ? 0. : closed.volume_weights[c];
                columns(c, 2) = gauge_coupling[c];
                if (cap)
                    columns(c, 3) = gauge ? 0. : closed.cap_weights[c];
            }
        }
        MultiRhsSolveOptions solve_options;
        solve_options.solver = options;
        solve_options.column_policies = {{options.tolerance, options.absolute_tolerance, result.linear_rhs_norm_floor},
            {options.tolerance, 0., 0.}, {options.tolerance, 0., 0.}};
        if (cap)
            solve_options.column_policies.push_back({options.tolerance, 0., 0.});
        result.linear = solver.solve_multi_rhs_from_zero_with_statistics(matrix, sources, responses, solve_options);
        // An optional predictor column cannot veto a valid projection.
        // No candidate state has been published. Retry from zero without it.
        if (cap && !result.linear.converged)
            return project(equation, input, mode, state, options, tolerance, nullptr);
        if (!result.linear.converged)
            throw std::runtime_error("Vented low-Mach pressure failed its grounded true residual gate.");

        // On the grounded rows write delta_p = x - y*lambda + w*alpha. The
        // three solves give the response to the working target, normalized cell
        // volumes and coupling to the grounded cell, respectively. At the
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
        const auto response = responses.getLocalViewHost(Tpetra::Access::ReadOnly);
        for (size_t c = 0; c < nc; ++c)
        {
            const bool gauge = gauged(map->getGlobalElement(static_cast<LO>(c)));
            const double x = response(c, 0), y = response(c, 1), w = gauge ? 1. : response(c, 2);
            sums[CapX] += closed.cap_weights[c] * x;
            sums[CapY] += closed.cap_weights[c] * y;
            sums[CapW] += closed.cap_weights[c] * w;
            const double link = closed.corrected ? gauge_row[c] : gauge_coupling[c];
            sums[LinkX] += link * x;
            sums[LinkY] += link * y;
            if (cap)
            {
                sums[CapZ] += closed.cap_weights[c] * response(c, 3);
                sums[LinkZ] += link * response(c, 3);
                if (gauge)
                    sums[GaugeCap] += closed.cap_weights[c];
            }
            sums[EosW] += closed.eos_diagonal[c] * w;
            if (gauge)
            {
                sums[GaugeRhs] += std::fma(-volume_defect, closed.volume_weights[c], closed.continuity_rhs[c]);
                sums[GaugeVolume] += closed.volume_weights[c];
            }
        }
        std::array<double, Count> local{}, global{};
        for (size_t term = 0; term < Count; ++term)
            local[term] = sums[term].value();
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, int(cap ? Count : CapZ), local.data(), global.data());
        if (!std::isfinite(global[CapW]) || global[CapW] <= 0)
            throw std::runtime_error("Vented pressure cap datum cannot be resolved.");
        const double cap_x = global[CapX] / global[CapW];
        const double cap_y = global[CapY] / global[CapW];
        const double denominator = std::fma(global[EosW], cap_y, global[GaugeVolume] + global[LinkY]);
        const double lambda = std::fma(global[EosW], cap_x, global[GaugeRhs] + global[LinkX]) / denominator;
        const double alpha = std::fma(lambda, cap_y, -cap_x);
        closed.residuals.vented_volume_rate_defect = volume_defect + lambda;
        if (!std::isfinite(denominator) || denominator <= 0 || !std::isfinite(alpha) ||
            !std::isfinite(closed.residuals.vented_volume_rate_defect))
            throw std::runtime_error("Vented pressure volume mode cannot be resolved.");
        // With H the frozen pressure operator, v the normalized volume
        // weights and c the cap weights, solve H q + c f = v, c^T q = 0.
        // The extra grounded column z uses the same border as y. Replacing
        // the provisional volume mode by a cap rate changes only the next
        // guess. The physical projection below still uses the original RHS.
        if (cap)
        {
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
                            const double w = gauge ? 1. : response(c, 2);
                            cap->pressure_per_rate[c] =
                                (response(c, 1) - fraction * response(c, 3) + w * (fraction * cap_z - cap_y)) /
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
        auto values = correction.owned_data().getLocalViewHost(Tpetra::Access::OverwriteAll);
        for (size_t c = 0; c < nc; ++c)
        {
            const bool gauge = gauged(map->getGlobalElement(static_cast<LO>(c)));
            values(c, 0) =
                gauge ? alpha : std::fma(alpha, response(c, 2), std::fma(-lambda, response(c, 1), response(c, 0)));
        }
    }
    else
    {
        result.linear = solver.solve_with_statistics(
            matrix, *rhs, correction.owned_data(), options, LinearResidualScaling{result.linear_rhs_norm_floor});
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
    correction.sync_ghosts();

    Equation::FaceField candidate_flux(mesh, 0.0, "candidate_low_mach_flux");
    const auto candidate = equation.recover_candidate(closed, correction, state, {candidate_flux, gradient});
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
    state.corrected_carrier_flux.sync_ghosts();
    return result;
}
} // namespace SimpleFluid::Reacting
