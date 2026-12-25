/** @file LowMachPressureDriver.hh
 * @brief Native scalar solve and publication for the low-Mach pressure projection.
 */
#pragma once
#include "dataclass/LinearSolverOptions.hh"
#include "equations/LowMachPressureEquation.hh"

namespace SimpleFluid::Reacting
{
class SIMPLEFLUID_SOLVERS_EXPORT LowMachPressureDriver
{
public:
    using Equation = LowMachPressureEquation;

    struct Result : Equation::PhysicalResiduals
    {
        LinearSolveStatistics linear;
        double linear_rhs_norm_floor = 0; ///< True-residual normalization floor, integrated m3/s.
    };

    explicit LowMachPressureDriver(SP<const Equation::Mesh> mesh);
    ~LowMachPressureDriver();
    LowMachPressureDriver(const LowMachPressureDriver&) = delete;
    LowMachPressureDriver& operator=(const LowMachPressureDriver&) = delete;

    /** Assemble fresh coefficients, solve from zero and publish only validated candidates.
     * Two-point projections may reuse the graph and local slots for the same maps and gauge.
     * With EOS linearization the caller converges physical continuity and nonlinear occupancy,
     * and adds any returned thermodynamic pressure increment to its uniform pressure.
     * Vented projection holds the ambient gauge and reports the unclosed volume rate for the
     * free-surface height solve. Its linearized residual includes the reported volume mode.
     * Skew composite faces use the full least-squares gradient stencil. The resulting
     * nonsymmetric system requires GMRES or BiCGStab and a compatible preconditioner.
     * All ranks participate, including owners with empty target and susceptibility spans.
     */
    Result project(const Equation& equation, const Equation::Input& input, const Equation::Mode& mode,
        const Equation::State& state, const LinearSolverOptions& options = {}, double continuity_tolerance = 1e-10);

private:
    friend class LowMachMixtureSolver;
    SIMPLEFLUID_LOCAL void invalidate_numeric_setup();
    struct SIMPLEFLUID_SOLVERS_LOCAL Implementation;
    std::unique_ptr<Implementation> d;
};
} // namespace SimpleFluid::Reacting
