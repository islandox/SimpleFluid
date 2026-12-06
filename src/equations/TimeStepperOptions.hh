/**
 * @file TimeStepperOptions.hh
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Time-stepping and physical parameters used by transient equations.
 * @version 0.1
 * @date 2026-05-28
 *
 * @copyright Copyright (c) 2026
 *
 */
#pragma once

#include "FVM/CellGradientScheme.hh"
#include "FVM/FaceCoefficientInterpolation.hh"
#include "FVM/NonOrthogonalTreatment.hh"
#include "dataclass/CoupledOperatorBackend.hh"
#include "dataclass/NonlinearSolverOptions.hh"
#include "dataclass/PressureVelocityCoupling.hh"
#include "dataclass/typedefs.hh"
#include "dataclass/vec3.hh"

namespace SimpleFluid
{

/**
 * @brief Time stepping and physical parameters for Boussinesq-style updates.
 */
struct TimeStepperOptions
{
    real_t time_step = 1.0e-3;
    int steps = 1;
    real_t thermal_diffusivity = 1.0e-3;
    real_t kinematic_viscosity = 1.0e-3;
    real_t thermal_expansion = 3.0e-3;
    real_t gravity_x = 0.0;
    real_t gravity_y = 0.0;
    real_t gravity_z = -9.81;
    real_t reference_temperature = 0.5;
    FVM::NonOrthogonalTreatment non_orthogonal_treatment =
        FVM::NonOrthogonalTreatment::Implicit;
    FVM::CellGradientScheme pressure_gradient_scheme =
        FVM::CellGradientScheme::LeastSquares;
    FVM::FaceCoefficientInterpolation coefficient_interpolation =
        FVM::FaceCoefficientInterpolation::Harmonic;
    int n_non_orthogonal_correctors = 0;
    PressureVelocityCoupling pressure_velocity_coupling =
        PressureVelocityCoupling::PISO;
    int n_pressure_correctors = 1;
    int n_outer_correctors = 1;
    CoupledOperatorBackend coupled_operator_backend = CoupledOperatorBackend::Assembled;
    CoupledWorkspacePolicy coupled_workspace_policy = CoupledWorkspacePolicy::CachedProducts;
    NonlinearSolverOptions nonlinear;

    /** False for pseudo-transient steady searches; active SAS requires true. */
    bool physical_time = true;

    /** Isothermal RANS pressure is p_mechanical + 2*rho*k/3 when true.
     * Boundary conditions and output pressure use this same variable. The
     * explicit isotropic turbulent stress is then already in its gradient.
     * The default preserves the existing mechanical-pressure convention.
     */
    bool isothermal_modified_pressure = false;

    /** Mapped physical momentum: retain transpose stress on velocity Neumann
     * faces, projecting the face gradient to zero normal derivative, as in
     * OpenFOAM zeroGradient. False preserves traction-free legacy semantics.
     */
    bool velocity_neumann_zero_gradient_stress = false;

    vec3<real_t> gravity_vector() const noexcept
    {
        return {gravity_x, gravity_y, gravity_z};
    }
};

} // namespace SimpleFluid
