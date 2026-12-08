/** @file LowMachPressureDriver.cc
 * @brief Native scalar assembly, solve and publication for low-Mach pressure.
 */
#include "solvers/LowMachPressureDriver.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/EquationValidation.hh"
#include "solvers/BelosLinearSolver.hh"
#include "utils/CompensatedSum.hh"
#include <Teuchos_Array.hpp>
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace SimpleFluid::Reacting
{
struct LowMachPressureDriver::Implementation
{
    SP<const Equation::Mesh> mesh;
    Equation::ScalarField correction;
    Equation::VectorField gradient;
    BelosLinearSolver<Equation::Pack> solver;

    explicit Implementation(SP<const Equation::Mesh> grid)
        : mesh(EquationValidation::require_non_null_mesh(std::move(grid), "LowMachPressureDriver")),
          correction(mesh, 0.0, "low_mach_pressure_correction"), gradient(mesh, "low_mach_pressure_gradient")
    {
    }
};

LowMachPressureDriver::LowMachPressureDriver(SP<const Equation::Mesh> mesh)
    : d(std::make_unique<Implementation>(std::move(mesh)))
{
}

LowMachPressureDriver::~LowMachPressureDriver() = default;

LowMachPressureDriver::Result LowMachPressureDriver::project(const Equation& equation, const Equation::Input& input,
    const Equation::Mode& mode, const Equation::State& state, const LinearSolverOptions& options, double tolerance)
{
    using Pack = Equation::Pack;
    using LO = Pack::local_ordinal_type;
    using GO = Pack::global_ordinal_type;
    const auto& mesh = *d->mesh;
    collective_detail::collective_local_validation(mesh, "Low-Mach pressure solve controls and state",
        [&]
        {
            BelosLinearSolver<Pack>::validate_options(options);
            if (&mesh != &equation.mesh())
                throw std::invalid_argument("Low-Mach pressure driver and equation must share the same mesh.");
            EquationValidation::require_mesh_match(mesh, state.corrected_carrier_flux, "LowMachPressureDriver");
            EquationValidation::require_mesh_match(mesh, state.mechanical_pressure, "LowMachPressureDriver");
            EquationValidation::require_mesh_match(mesh, state.velocity, "LowMachPressureDriver");
            for (size_t c = 0; c < mesh.num_owned_cells(); ++c)
            {
                const auto cell = static_cast<LO>(c);
                if (!std::isfinite(state.mechanical_pressure.local_value(cell)))
                    throw std::invalid_argument("Nonfinite mechanical pressure.");
                for (size_t axis = 0; axis < 3; ++axis)
                    if (!std::isfinite(state.velocity.local_value(cell).component(axis)))
                        throw std::invalid_argument("Nonfinite projection velocity.");
            }
        });
    collective_detail::require_uniform_value(mesh, options.max_iterations, "Pressure linear iteration limit");
    collective_detail::require_uniform_value(mesh, options.tolerance, "Pressure linear tolerance");
    collective_detail::require_uniform_value(mesh, options.absolute_tolerance, "Pressure absolute linear tolerance");
    collective_detail::require_uniform_value(mesh, options.verbosity, "Pressure linear verbosity");
    collective_detail::require_uniform_value(mesh, int(options.backend), "Pressure linear backend");
    collective_detail::require_uniform_value(mesh, int(options.preconditioner), "Pressure preconditioner");
    collective_detail::require_uniform_value(mesh, int(options.reuse_preconditioner), "Pressure preconditioner reuse");

    auto closed = equation.close(input, mode, tolerance);
    const auto map = mesh.owned_cell_map();
    const auto& comm = *map->getComm();
    const auto overlap = mesh.overlap_cell_map();
    const auto nc = mesh.num_owned_cells();
    auto matrix = Teuchos::rcp(new Pack::matrix_type(map, 8));
    auto rhs = Teuchos::rcp(new Pack::vector_type(map));
    const double volume_defect = closed.vented ? closed.residuals.global_compatibility_residual : 0.;
    std::vector<double> gauge_coupling;
    int local_nonzero_source = 0;
    const auto gauged = [&](GO row) { return (closed.vented || !closed.reactive) && row == closed.gauge; };
    collective_detail::collective_local_validation(mesh, "Low-Mach pressure row assembly",
        [&]
        {
            std::vector<std::vector<GO>> columns(nc);
            std::vector<std::vector<double>> entries(nc);
            std::vector<double> diagonal(nc, 0.0);
            if (closed.vented)
                gauge_coupling.resize(nc);
            for (const auto& law : closed.faces)
            {
                if (law.owner < 0)
                    continue;
                const double coefficient = law.material_mobility();
                for (int side = 0; side < 2; ++side)
                {
                    const LO cell = side == 0 ? law.owner : law.neighbor;
                    const LO other = side == 0 ? law.neighbor : law.owner;
                    if (static_cast<size_t>(cell) >= nc || gauged(map->getGlobalElement(cell)))
                        continue;
                    diagonal[cell] += coefficient;
                    const GO column = overlap->getGlobalElement(other);
                    if (!gauged(column))
                    {
                        columns[cell].push_back(column);
                        entries[cell].push_back(-coefficient);
                    }
                    else if (closed.vented)
                        gauge_coupling[cell] += coefficient;
                }
            }
            auto rhs_values = rhs->getLocalViewHost(Tpetra::Access::OverwriteAll);
            for (size_t c = 0; c < nc; ++c)
            {
                const GO row = map->getGlobalElement(static_cast<LO>(c));
                const double coefficient = gauged(row) ? 1 : diagonal[c] + closed.eos_diagonal[c];
                if (!std::isfinite(coefficient) || coefficient <= 0)
                    throw std::invalid_argument("Pressure row is not finitely representable and positive.");
                const double source = closed.vented
                                          ? std::fma(-volume_defect, closed.volume_weights[c], closed.continuity_rhs[c])
                                          : closed.continuity_rhs[c];
                if (!std::isfinite(source))
                    throw std::invalid_argument("Pressure right-hand side is not finitely representable.");
                local_nonzero_source |= source != 0.;
                rhs_values(c, 0) = gauged(row) ? 0 : source;
                columns[c].push_back(row);
                entries[c].push_back(coefficient);
                matrix->insertGlobalValues(
                    row, Teuchos::arrayViewFromVector(columns[c]), Teuchos::arrayViewFromVector(entries[c]));
            }
        });
    matrix->fillComplete();
    d->correction.owned_data().putScalar(0);
    d->solver.notify_operator_values_changed();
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
        collective_detail::require_uniform_value(mesh, options.max_batch_width, "Pressure linear batch width");
        collective_detail::require_uniform_value(mesh, int(options.multi_rhs_policy), "Pressure linear batch policy");
        Pack::multi_vector_type sources(map, 3), responses(map, 3);
        {
            const auto source = rhs->getLocalViewHost(Tpetra::Access::ReadOnly);
            auto columns = sources.getLocalViewHost(Tpetra::Access::OverwriteAll);
            for (size_t c = 0; c < nc; ++c)
            {
                const bool gauge = gauged(map->getGlobalElement(static_cast<LO>(c)));
                columns(c, 0) = source(c, 0);
                columns(c, 1) = gauge ? 0. : closed.volume_weights[c];
                columns(c, 2) = gauge_coupling[c];
            }
        }
        MultiRhsSolveOptions solve_options;
        solve_options.solver = options;
        solve_options.column_policies = {{options.tolerance, options.absolute_tolerance, result.linear_rhs_norm_floor},
            {options.tolerance, 0., 0.}, {options.tolerance, 0., 0.}};
        result.linear = d->solver.solve_multi_rhs_from_zero_with_statistics(matrix, sources, responses, solve_options);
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
            sums[LinkX] += gauge_coupling[c] * x;
            sums[LinkY] += gauge_coupling[c] * y;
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
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, int(Count), local.data(), global.data());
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
        auto correction = d->correction.owned_data().getLocalViewHost(Tpetra::Access::OverwriteAll);
        for (size_t c = 0; c < nc; ++c)
        {
            const bool gauge = gauged(map->getGlobalElement(static_cast<LO>(c)));
            correction(c, 0) =
                gauge ? alpha : std::fma(alpha, response(c, 2), std::fma(-lambda, response(c, 1), response(c, 0)));
        }
    }
    else
    {
        result.linear = d->solver.solve_with_statistics(
            matrix, *rhs, d->correction.owned_data(), options, LinearResidualScaling{result.linear_rhs_norm_floor});
        if (closed.vented)
        {
            SimpleFluid::detail::CompensatedSum<double> cap_mean;
            auto correction = d->correction.owned_data().getLocalViewHost(Tpetra::Access::ReadWrite);
            for (size_t c = 0; c < nc; ++c)
                cap_mean += closed.cap_weights[c] * correction(c, 0);
            const double local_cap_mean = cap_mean.value();
            double global_cap_mean = 0;
            Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &local_cap_mean, &global_cap_mean);
            for (size_t c = 0; c < nc; ++c)
                correction(c, 0) -= global_cap_mean;
            closed.residuals.vented_volume_rate_defect = volume_defect;
        }
    }
    if (!result.linear.converged)
        throw std::runtime_error("Low-Mach pressure failed its true residual gate.");
    d->correction.sync_ghosts();

    Equation::FaceField candidate_flux(d->mesh, 0.0, "candidate_low_mach_flux");
    const auto candidate = equation.recover_candidate(closed, d->correction, state, {candidate_flux, d->gradient});
    static_cast<Equation::PhysicalResiduals&>(result) = candidate.residuals;
    for (size_t c = 0; c < nc; ++c)
    {
        state.mechanical_pressure.set_owned_value(static_cast<LO>(c), candidate.mechanical_pressure[c]);
        state.velocity.set_owned_value(static_cast<LO>(c), candidate.velocity[c]);
    }
    state.mechanical_pressure.sync_ghosts();
    state.velocity.sync_ghosts();
    state.corrected_carrier_flux.owned_data().update(1.0, candidate_flux.owned_data(), 0.0);
    state.corrected_carrier_flux.sync_ghosts();
    return result;
}
} // namespace SimpleFluid::Reacting
