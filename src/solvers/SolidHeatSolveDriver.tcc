/** @file SolidHeatSolveDriver.tcc
 * @brief Execute the solid equation through the physical temperature driver.
 */
#include "solvers/SolidHeatSolveDriver.hh"

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SolidHeatSolveDriver<Pack, MeshType>::SolidHeatSolveDriver(SP<const mesh_type> mesh)
    : d_temperature_driver(std::move(mesh))
{
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto SolidHeatSolveDriver<Pack, MeshType>::advance(const equation_type& equation, const field_type& old_temperature,
    scalar_type time_step, const material_type& material, field_type& temperature,
    FVM::NonOrthogonalTreatment treatment, const LinearSolverOptions& linear_options,
    const field_type* thermal_conductivity_override, const boundary_cache_type* boundary_thermal_conductivity,
    FVM::FaceCoefficientInterpolation coefficient_interpolation) const -> LinearSolveStatistics
{
    const auto zero_power_density = [](local_ordinal_type) -> scalar_type { return scalar_type{}; };
    return advance(equation, old_temperature, time_step, material, temperature, zero_power_density, treatment,
        linear_options, thermal_conductivity_override, boundary_thermal_conductivity, coefficient_interpolation);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto SolidHeatSolveDriver<Pack, MeshType>::advance(const equation_type& equation, const field_type& old_temperature,
    scalar_type time_step, const material_type& material, field_type& temperature, const source_type& power_density,
    FVM::NonOrthogonalTreatment treatment, const LinearSolverOptions& linear_options,
    const field_type* thermal_conductivity_override, const boundary_cache_type* boundary_thermal_conductivity,
    FVM::FaceCoefficientInterpolation coefficient_interpolation) const -> LinearSolveStatistics
{
    return d_temperature_driver.advance(equation.temperature_equation(),
        equation.physical_request(old_temperature, time_step, material, power_density, treatment,
            thermal_conductivity_override, boundary_thermal_conductivity, coefficient_interpolation),
        temperature, linear_options);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void SolidHeatSolveDriver<Pack, MeshType>::prepare_advance(const equation_type& equation, const field_type& baseline,
    scalar_type dt, const material_type& material, FVM::NonOrthogonalTreatment treatment,
    const field_type* conductivity, const boundary_cache_type* boundary_conductivity,
    FVM::FaceCoefficientInterpolation interpolation)
{
    const auto& temperature_equation = equation.temperature_equation();
    d_temperature_driver.validate_preparation_equation(temperature_equation);
    d_temperature_driver.prepare(temperature_equation, equation.prepare_physical(baseline, dt, material, treatment,
                                                           conductivity, boundary_conductivity, interpolation));
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto SolidHeatSolveDriver<Pack, MeshType>::advance_prepared(const equation_type& equation, field_type& temperature,
    const source_type& source, const field_type* guess, const LinearSolverOptions& options) const
    -> LinearSolveStatistics
{
    return d_temperature_driver.advance_prepared(equation.temperature_equation(), temperature, source, guess, options);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto SolidHeatSolveDriver<Pack, MeshType>::prepared_rhs(const equation_type& equation, const source_type& source) const
    -> Teuchos::RCP<const typename Pack::vector_type>
{
    return d_temperature_driver.prepared_rhs(equation.temperature_equation(), source);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto SolidHeatSolveDriver<Pack, MeshType>::prepared_operator(const equation_type& equation) const
    -> Teuchos::RCP<const typename Pack::matrix_type>
{
    return d_temperature_driver.prepared_operator(equation.temperature_equation());
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto SolidHeatSolveDriver<Pack, MeshType>::prepared_boundary_response(const equation_type& equation,
    const boundary_cache_type& increment) const -> Teuchos::RCP<const typename Pack::vector_type>
{
    return d_temperature_driver.prepared_boundary_response(equation.temperature_equation(), increment);
}

} // namespace SimpleFluid
