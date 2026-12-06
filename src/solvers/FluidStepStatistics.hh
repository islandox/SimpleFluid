/**
 * @file FluidStepStatistics.hh
 * @brief Residual norms and convergence statistics for fluid solver steps.
 */
#pragma once

#include "dataclass/LinearSolverOptions.hh"

#include <algorithm>

namespace SimpleFluid
{

/**
 * @brief Last-step residual norms and linear statistics for pressure-velocity coupling.
 * @tparam Scalar Floating-point scalar type used for residuals.
 */
template<class Scalar>
struct PressureVelocityResiduals
{
    Scalar momentum = {};
    Scalar pressure = {};
    Scalar continuity = {};
    Scalar achieved_tolerance = {}; ///< Worst achieved linear tolerance.
    int linear_iterations = 0;
};

/**
 * @brief Aggregated physical-step diagnostics and convergence state.
 * @tparam Scalar Floating-point scalar type used for residuals.
 */
template<class Scalar>
struct FluidStepStatistics
{
    bool converged = true;
    int nonlinear_iterations = 0;
    int linear_solves = 0;
    int krylov_iterations = 0;
    Scalar achieved_tolerance = {}; ///< Worst achieved linear tolerance.
    Scalar momentum = {};
    Scalar pressure = {};
    Scalar temperature = {};
    Scalar continuity = {};

    void add(const LinearSolveStatistics& statistics)
    {
        converged = converged && statistics.converged;
        ++linear_solves;
        krylov_iterations += statistics.iterations;
        achieved_tolerance =
            std::max(achieved_tolerance, statistics.achieved_tolerance);
    }

    void add(const LinearSolveSummary& summary)
    {
        converged = converged && summary.converged;
        linear_solves += summary.solves;
        krylov_iterations += summary.iterations;
        achieved_tolerance =
            std::max(achieved_tolerance, summary.achieved_tolerance);
    }
};

template<class Scalar>
using BoussinesqStepStatistics = FluidStepStatistics<Scalar>;

} // namespace SimpleFluid
