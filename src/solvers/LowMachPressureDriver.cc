/** @file LowMachPressureDriver.cc
 * @brief Native scalar assembly, solve and publication for low-Mach pressure.
 */
#include "solvers/LowMachPressureDriver.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/EquationValidation.hh"
#include "solvers/BelosLinearSolver.hh"
#include <Teuchos_Array.hpp>
#include <algorithm>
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

    const auto closed = equation.close(input, mode, tolerance);
    const auto map = mesh.owned_cell_map();
    const auto overlap = mesh.overlap_cell_map();
    const auto nc = mesh.num_owned_cells();
    auto matrix = Teuchos::rcp(new Pack::matrix_type(map, 8));
    auto rhs = Teuchos::rcp(new Pack::vector_type(map));
    collective_detail::collective_local_validation(mesh, "Low-Mach pressure row assembly",
        [&]
        {
            std::vector<std::vector<GO>> columns(nc);
            std::vector<std::vector<double>> entries(nc);
            std::vector<double> diagonal(nc, 0.0);
            const auto gauged = [&](GO row) { return !closed.reactive && row == closed.gauge; };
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
                }
            }
            auto rhs_values = rhs->getLocalViewHost(Tpetra::Access::OverwriteAll);
            for (size_t c = 0; c < nc; ++c)
            {
                const GO row = map->getGlobalElement(static_cast<LO>(c));
                const double coefficient = gauged(row) ? 1 : diagonal[c] + closed.eos_diagonal[c];
                if (!std::isfinite(coefficient) || coefficient <= 0)
                    throw std::invalid_argument("Pressure row is not finitely representable and positive.");
                rhs_values(c, 0) = gauged(row) ? 0 : closed.continuity_rhs[c];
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
    result.linear = d->solver.solve_with_statistics(
        matrix, *rhs, d->correction.owned_data(), options, LinearResidualScaling{result.linear_rhs_norm_floor});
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
