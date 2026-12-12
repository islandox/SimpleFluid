/**
 * @file MomentumAssembly.tcc
 * @brief Momentum preparation for coupled assembly entry points.
 */

#include "solvers/CoupledPressureVelocitySolver.hh"

#include "FVM/NonOrthogonalTreatment.hh"
#include "equations/BoussinesqMomentumEquation.hh"
#include "equations/EquationValidation.hh"
#include "equations/IncompressibleMomentumEquation.hh"
#include "equations/TimeStepperOptions.hh"
#include "solvers/MomentumSolveDriver.hh"

#include <stdexcept>

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
typename CoupledPressureVelocitySolver<Pack, MeshType>::system_type
CoupledPressureVelocitySolver<Pack, MeshType>::assemble(const momentum_equation_type& momentum_equation,
    const velocity_field_type& velocity, const field_type& pressure, const face_flux_field_type& face_fluxes,
    const velocity_boundary_cache_type& velocity_boundary_cache, const BoundaryConditionSet& boundary_conditions,
    const TimeStepperOptions& time_options, scalar_type reference_density) const
{
    return assemble(momentum_equation, velocity, pressure, face_fluxes, velocity_boundary_cache, boundary_conditions,
        time_options, reference_density, CoupledAssemblyPurpose::LinearSolve);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
typename CoupledPressureVelocitySolver<Pack, MeshType>::system_type
CoupledPressureVelocitySolver<Pack, MeshType>::assemble(const momentum_equation_type& momentum_equation,
    const velocity_field_type& velocity, const field_type& pressure, const face_flux_field_type& face_fluxes,
    const velocity_boundary_cache_type& velocity_boundary_cache, const BoundaryConditionSet& boundary_conditions,
    const TimeStepperOptions& time_options, const continuity_target_type& continuity_target,
    scalar_type reference_density, const FVM::ALEControlVolumeState* ale) const
{
    return assemble(momentum_equation, velocity, pressure, face_fluxes, velocity_boundary_cache, boundary_conditions,
        time_options, continuity_target, reference_density, ale, CoupledAssemblyPurpose::LinearSolve);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
typename CoupledPressureVelocitySolver<Pack, MeshType>::system_type
CoupledPressureVelocitySolver<Pack, MeshType>::assemble(const momentum_equation_type& momentum_equation,
    const velocity_field_type& velocity, const field_type& pressure, const face_flux_field_type& face_fluxes,
    const velocity_boundary_cache_type& velocity_boundary_cache, const BoundaryConditionSet& boundary_conditions,
    const TimeStepperOptions& time_options, scalar_type reference_density, const field_type* dynamic_viscosity_override,
    const velocity_field_type* turbulent_kinetic_energy_gradient,
    const boundary_cache_type* boundary_dynamic_viscosity) const
{
    return assemble(momentum_equation, velocity, pressure, face_fluxes, velocity_boundary_cache, boundary_conditions,
        time_options, reference_density, dynamic_viscosity_override, turbulent_kinetic_energy_gradient,
        boundary_dynamic_viscosity, CoupledAssemblyPurpose::LinearSolve);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
typename CoupledPressureVelocitySolver<Pack, MeshType>::system_type
CoupledPressureVelocitySolver<Pack, MeshType>::assemble(const momentum_equation_type& momentum_equation,
    const velocity_field_type& velocity, const field_type& pressure, const face_flux_field_type& face_fluxes,
    const velocity_boundary_cache_type& velocity_boundary_cache, const BoundaryConditionSet& boundary_conditions,
    const TimeStepperOptions& time_options, scalar_type reference_density, const field_type* dynamic_viscosity_override,
    const velocity_field_type* turbulent_kinetic_energy_gradient, const boundary_cache_type* boundary_dynamic_viscosity,
    const continuity_target_type& continuity_target, const FVM::ALEControlVolumeState* ale) const
{
    return assemble(momentum_equation, velocity, pressure, face_fluxes, velocity_boundary_cache, boundary_conditions,
        time_options, reference_density, dynamic_viscosity_override, turbulent_kinetic_energy_gradient,
        boundary_dynamic_viscosity, continuity_target, ale, CoupledAssemblyPurpose::LinearSolve);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
typename CoupledPressureVelocitySolver<Pack, MeshType>::system_type
CoupledPressureVelocitySolver<Pack, MeshType>::assemble(const boussinesq_momentum_equation_type& momentum_equation,
    const velocity_field_type& velocity, const field_type& pressure, const field_type& temperature,
    const face_flux_field_type& face_fluxes, const velocity_boundary_cache_type& velocity_boundary_cache,
    const BoundaryConditionSet& boundary_conditions, const TimeStepperOptions& time_options,
    const material_property_fields_type* material, scalar_type reference_density, bool density_feedback_enabled,
    const field_type* dynamic_viscosity_override, const velocity_field_type* turbulent_kinetic_energy_gradient,
    const boundary_cache_type* boundary_dynamic_viscosity) const
{
    return assemble(momentum_equation, velocity, pressure, temperature, face_fluxes, velocity_boundary_cache,
        boundary_conditions, time_options, material, reference_density, density_feedback_enabled,
        dynamic_viscosity_override, turbulent_kinetic_energy_gradient, boundary_dynamic_viscosity,
        CoupledAssemblyPurpose::LinearSolve);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
typename CoupledPressureVelocitySolver<Pack, MeshType>::system_type
CoupledPressureVelocitySolver<Pack, MeshType>::assemble(const boussinesq_momentum_equation_type& momentum_equation,
    const velocity_field_type& velocity, const field_type& pressure, const field_type& temperature,
    const face_flux_field_type& face_fluxes, const velocity_boundary_cache_type& velocity_boundary_cache,
    const BoundaryConditionSet& boundary_conditions, const TimeStepperOptions& time_options,
    const continuity_target_type& continuity_target, const material_property_fields_type* material,
    scalar_type reference_density, bool density_feedback_enabled, const field_type* dynamic_viscosity_override,
    const velocity_field_type* turbulent_kinetic_energy_gradient, const boundary_cache_type* boundary_dynamic_viscosity,
    const FVM::ALEControlVolumeState* ale) const
{
    return assemble(momentum_equation, velocity, pressure, temperature, face_fluxes, velocity_boundary_cache,
        boundary_conditions, time_options, continuity_target, material, reference_density, density_feedback_enabled,
        dynamic_viscosity_override, turbulent_kinetic_energy_gradient, boundary_dynamic_viscosity, ale,
        CoupledAssemblyPurpose::LinearSolve);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
typename CoupledPressureVelocitySolver<Pack, MeshType>::system_type
CoupledPressureVelocitySolver<Pack, MeshType>::assemble(const momentum_equation_type& momentum_equation,
    const velocity_field_type& velocity, const field_type& pressure, const face_flux_field_type& face_fluxes,
    const velocity_boundary_cache_type& velocity_boundary_cache, const BoundaryConditionSet& boundary_conditions,
    const TimeStepperOptions& time_options, scalar_type reference_density, CoupledAssemblyPurpose purpose) const
{
    return assemble(momentum_equation, velocity, pressure, face_fluxes, velocity_boundary_cache, boundary_conditions,
        time_options, reference_density, nullptr, nullptr, nullptr, purpose);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
typename CoupledPressureVelocitySolver<Pack, MeshType>::system_type
CoupledPressureVelocitySolver<Pack, MeshType>::assemble(const momentum_equation_type& momentum_equation,
    const velocity_field_type& velocity, const field_type& pressure, const face_flux_field_type& face_fluxes,
    const velocity_boundary_cache_type& velocity_boundary_cache, const BoundaryConditionSet& boundary_conditions,
    const TimeStepperOptions& time_options, const continuity_target_type& continuity_target,
    scalar_type reference_density, const FVM::ALEControlVolumeState* ale, CoupledAssemblyPurpose purpose) const
{
    return assemble(momentum_equation, velocity, pressure, face_fluxes, velocity_boundary_cache, boundary_conditions,
        time_options, reference_density, nullptr, nullptr, nullptr, continuity_target, ale, purpose);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
typename CoupledPressureVelocitySolver<Pack, MeshType>::system_type
CoupledPressureVelocitySolver<Pack, MeshType>::assemble(const momentum_equation_type& momentum_equation,
    const velocity_field_type& velocity, const field_type& pressure, const face_flux_field_type& face_fluxes,
    const velocity_boundary_cache_type& velocity_boundary_cache, const BoundaryConditionSet& boundary_conditions,
    const TimeStepperOptions& time_options, scalar_type reference_density, const field_type* dynamic_viscosity_override,
    const velocity_field_type* turbulent_kinetic_energy_gradient, const boundary_cache_type* boundary_dynamic_viscosity,
    CoupledAssemblyPurpose purpose) const
{
    const continuity_target_type zero_target(d_mesh);
    // Historical entry points retain their permissive all-Neumann gauge
    // behavior. Solver-facing target overloads enforce physical compatibility.
    EquationValidation::require_mesh_match(*d_mesh, velocity, "CoupledPressureVelocitySolver");
    EquationValidation::require_mesh_match(*d_mesh, pressure, "CoupledPressureVelocitySolver");
    if (dynamic_viscosity_override != nullptr)
    {
        EquationValidation::require_mesh_match(*d_mesh, *dynamic_viscosity_override, "CoupledPressureVelocitySolver");
    }
    if (turbulent_kinetic_energy_gradient != nullptr)
    {
        EquationValidation::require_mesh_match(
            *d_mesh, *turbulent_kinetic_energy_gradient, "CoupledPressureVelocitySolver");
    }
    if (boundary_dynamic_viscosity != nullptr && dynamic_viscosity_override == nullptr)
    {
        throw std::invalid_argument("CoupledPressureVelocitySolver requires a dynamic-viscosity "
                                    "field when boundary viscosity data is supplied.");
    }

    prepare_numeric_generation(time_options, purpose);
    const auto* correction_field =
        time_options.non_orthogonal_treatment == FVM::NonOrthogonalTreatment::Implicit ? nullptr : &velocity;
    auto turbulence_source = [&](local_ordinal_type cell_lid)
    {
        return turbulent_kinetic_energy_gradient == nullptr
                   ? typename velocity_field_type::vec_type{}
                   : turbulent_kinetic_energy_gradient->value(cell_lid) * scalar_type{-2.0 / 3.0};
    };

    const typename momentum_equation_type::NormalizedInputs transport{
        velocity, face_fluxes, velocity_boundary_cache, time_options, turbulence_source};
    const auto momentum =
        dynamic_viscosity_override != nullptr
            ? d_momentum_workspace.assemble(momentum_equation.close_physical({transport, *dynamic_viscosity_override,
                                                reference_density, boundary_dynamic_viscosity}),
                  correction_field)
            : d_momentum_workspace.assemble(momentum_equation.close_normalized(transport), correction_field);

    auto coupled = assemble_coupled_system(momentum, velocity, pressure, velocity_boundary_cache, boundary_conditions,
        time_options, reference_density, zero_target, false, purpose);
    d_momentum_workspace.protect_numeric_generation(coupled.numeric_lease);
    return coupled;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
typename CoupledPressureVelocitySolver<Pack, MeshType>::system_type
CoupledPressureVelocitySolver<Pack, MeshType>::assemble(const momentum_equation_type& momentum_equation,
    const velocity_field_type& velocity, const field_type& pressure, const face_flux_field_type& face_fluxes,
    const velocity_boundary_cache_type& velocity_boundary_cache, const BoundaryConditionSet& boundary_conditions,
    const TimeStepperOptions& time_options, scalar_type reference_density, const field_type* dynamic_viscosity_override,
    const velocity_field_type* turbulent_kinetic_energy_gradient, const boundary_cache_type* boundary_dynamic_viscosity,
    const continuity_target_type& continuity_target, const FVM::ALEControlVolumeState* ale,
    CoupledAssemblyPurpose purpose) const
{
    EquationValidation::require_mesh_match(*d_mesh, velocity, "CoupledPressureVelocitySolver");
    EquationValidation::require_mesh_match(*d_mesh, pressure, "CoupledPressureVelocitySolver");
    if (dynamic_viscosity_override != nullptr)
    {
        EquationValidation::require_mesh_match(*d_mesh, *dynamic_viscosity_override, "CoupledPressureVelocitySolver");
    }
    if (turbulent_kinetic_energy_gradient != nullptr)
    {
        EquationValidation::require_mesh_match(
            *d_mesh, *turbulent_kinetic_energy_gradient, "CoupledPressureVelocitySolver");
    }
    if (boundary_dynamic_viscosity != nullptr && dynamic_viscosity_override == nullptr)
    {
        throw std::invalid_argument("CoupledPressureVelocitySolver requires a dynamic-viscosity "
                                    "field when boundary viscosity data is supplied.");
    }

    prepare_numeric_generation(time_options, purpose);
    const auto* correction_field =
        time_options.non_orthogonal_treatment == FVM::NonOrthogonalTreatment::Implicit ? nullptr : &velocity;
    auto turbulence_source = [&](local_ordinal_type cell_lid)
    {
        return turbulent_kinetic_energy_gradient == nullptr
                   ? typename velocity_field_type::vec_type{}
                   : turbulent_kinetic_energy_gradient->value(cell_lid) * scalar_type{-2.0 / 3.0};
    };

    const typename momentum_equation_type::NormalizedInputs transport{
        velocity, face_fluxes, velocity_boundary_cache, time_options, turbulence_source, ale};
    const auto momentum =
        dynamic_viscosity_override != nullptr
            ? d_momentum_workspace.assemble(momentum_equation.close_physical({transport, *dynamic_viscosity_override,
                                                reference_density, boundary_dynamic_viscosity}),
                  correction_field)
            : d_momentum_workspace.assemble(momentum_equation.close_normalized(transport), correction_field);

    auto coupled = assemble_coupled_system(momentum, velocity, pressure, velocity_boundary_cache, boundary_conditions,
        time_options, reference_density, continuity_target, true, purpose);
    d_momentum_workspace.protect_numeric_generation(coupled.numeric_lease);
    return coupled;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
typename CoupledPressureVelocitySolver<Pack, MeshType>::system_type
CoupledPressureVelocitySolver<Pack, MeshType>::assemble(const boussinesq_momentum_equation_type& momentum_equation,
    const velocity_field_type& velocity, const field_type& pressure, const field_type& temperature,
    const face_flux_field_type& face_fluxes, const velocity_boundary_cache_type& velocity_boundary_cache,
    const BoundaryConditionSet& boundary_conditions, const TimeStepperOptions& time_options,
    const material_property_fields_type* material, scalar_type reference_density, bool density_feedback_enabled,
    const field_type* dynamic_viscosity_override, const velocity_field_type* turbulent_kinetic_energy_gradient,
    const boundary_cache_type* boundary_dynamic_viscosity, CoupledAssemblyPurpose purpose) const
{
    const continuity_target_type zero_target(d_mesh);
    EquationValidation::require_mesh_match(*d_mesh, velocity, "CoupledPressureVelocitySolver");
    EquationValidation::require_mesh_match(*d_mesh, pressure, "CoupledPressureVelocitySolver");
    EquationValidation::require_mesh_match(*d_mesh, temperature, "CoupledPressureVelocitySolver");
    if (dynamic_viscosity_override != nullptr && material == nullptr)
    {
        throw std::invalid_argument("CoupledPressureVelocitySolver requires material fields "
                                    "when a dynamic-viscosity override is supplied.");
    }
    if (turbulent_kinetic_energy_gradient != nullptr)
    {
        EquationValidation::require_mesh_match(
            *d_mesh, *turbulent_kinetic_energy_gradient, "CoupledPressureVelocitySolver");
    }

    prepare_numeric_generation(time_options, purpose);
    const auto* correction_field =
        time_options.non_orthogonal_treatment == FVM::NonOrthogonalTreatment::Implicit ? nullptr : &velocity;
    auto turbulence_source = [&](local_ordinal_type cell_lid) -> typename velocity_field_type::vec_type
    {
        return turbulent_kinetic_energy_gradient == nullptr
                   ? typename velocity_field_type::vec_type{}
                   : turbulent_kinetic_energy_gradient->value(cell_lid) * scalar_type{-2.0 / 3.0};
    };
    const typename momentum_equation_type::NormalizedInputs transport{
        velocity, face_fluxes, velocity_boundary_cache, time_options, turbulence_source};
    const auto momentum = material != nullptr
        ? d_momentum_workspace.assemble(momentum_equation.close_physical({transport, temperature, *material,
              reference_density, density_feedback_enabled, dynamic_viscosity_override, boundary_dynamic_viscosity}),
              correction_field)
        : d_momentum_workspace.assemble(momentum_equation.close_normalized({transport, temperature}), correction_field);

    auto coupled = assemble_coupled_system(momentum, velocity, pressure, velocity_boundary_cache, boundary_conditions,
        time_options, reference_density, zero_target, false, purpose);
    d_momentum_workspace.protect_numeric_generation(coupled.numeric_lease);
    return coupled;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
typename CoupledPressureVelocitySolver<Pack, MeshType>::system_type
CoupledPressureVelocitySolver<Pack, MeshType>::assemble(const boussinesq_momentum_equation_type& momentum_equation,
    const velocity_field_type& velocity, const field_type& pressure, const field_type& temperature,
    const face_flux_field_type& face_fluxes, const velocity_boundary_cache_type& velocity_boundary_cache,
    const BoundaryConditionSet& boundary_conditions, const TimeStepperOptions& time_options,
    const continuity_target_type& continuity_target, const material_property_fields_type* material,
    scalar_type reference_density, bool density_feedback_enabled, const field_type* dynamic_viscosity_override,
    const velocity_field_type* turbulent_kinetic_energy_gradient, const boundary_cache_type* boundary_dynamic_viscosity,
    const FVM::ALEControlVolumeState* ale, CoupledAssemblyPurpose purpose) const
{
    EquationValidation::require_mesh_match(*d_mesh, velocity, "CoupledPressureVelocitySolver");
    EquationValidation::require_mesh_match(*d_mesh, pressure, "CoupledPressureVelocitySolver");
    EquationValidation::require_mesh_match(*d_mesh, temperature, "CoupledPressureVelocitySolver");
    if (dynamic_viscosity_override != nullptr && material == nullptr)
    {
        throw std::invalid_argument("CoupledPressureVelocitySolver requires material fields when a "
                                    "dynamic-viscosity override is supplied.");
    }
    if (turbulent_kinetic_energy_gradient != nullptr)
    {
        EquationValidation::require_mesh_match(
            *d_mesh, *turbulent_kinetic_energy_gradient, "CoupledPressureVelocitySolver");
    }

    prepare_numeric_generation(time_options, purpose);
    const auto* correction_field =
        time_options.non_orthogonal_treatment == FVM::NonOrthogonalTreatment::Implicit ? nullptr : &velocity;
    auto turbulence_source = [&](local_ordinal_type cell_lid) -> typename velocity_field_type::vec_type
    {
        return turbulent_kinetic_energy_gradient == nullptr
                   ? typename velocity_field_type::vec_type{}
                   : turbulent_kinetic_energy_gradient->value(cell_lid) * scalar_type{-2.0 / 3.0};
    };
    const typename momentum_equation_type::NormalizedInputs transport{
        velocity, face_fluxes, velocity_boundary_cache, time_options, turbulence_source, ale};
    const auto momentum = material != nullptr
        ? d_momentum_workspace.assemble(momentum_equation.close_physical({transport, temperature, *material,
              reference_density, density_feedback_enabled, dynamic_viscosity_override, boundary_dynamic_viscosity}),
              correction_field)
        : d_momentum_workspace.assemble(momentum_equation.close_normalized({transport, temperature}), correction_field);

    auto coupled = assemble_coupled_system(momentum, velocity, pressure, velocity_boundary_cache, boundary_conditions,
        time_options, reference_density, continuity_target, true, purpose);
    d_momentum_workspace.protect_numeric_generation(coupled.numeric_lease);
    return coupled;
}

} // namespace SimpleFluid
