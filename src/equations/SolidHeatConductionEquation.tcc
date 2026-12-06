/**
 * @file SolidHeatConductionEquation.tcc
 * @brief Template implementations for solid heat conduction.
 */

#include "geometry/MeshConcepts.hh"
#include "SolidHeatConductionEquation.hh"

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SolidHeatConductionEquation<Pack, MeshType>::SolidHeatConductionEquation(
    SP<const mesh_type> mesh, const BoundaryConditionSet& boundary_conditions)
    : d_mesh(EquationValidation::require_non_null_mesh(std::move(mesh), "SolidHeatConductionEquation")),
      d_zero_face_flux(d_mesh, scalar_type{}, "solid_zero_face_flux"),
      d_temperature_equation(
          std::make_unique<TemperatureDiffusionEquation<Pack, mesh_type>>(d_mesh, boundary_conditions))
{
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void SolidHeatConductionEquation<Pack, MeshType>::set_boundary_conditions(
    const BoundaryConditionSet& boundary_conditions)
{
    d_temperature_equation =
        std::make_unique<TemperatureDiffusionEquation<Pack, mesh_type>>(d_mesh, boundary_conditions);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void SolidHeatConductionEquation<Pack, MeshType>::set_boundary_heat_flux(const boundary_cache_type& heat_flux)
{
    d_temperature_equation->set_boundary_heat_flux(heat_flux);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void SolidHeatConductionEquation<Pack, MeshType>::set_boundary_heat_flux_snapshot(
    SP<const boundary_cache_type> heat_flux)
{
    d_temperature_equation->set_boundary_heat_flux_snapshot(std::move(heat_flux));
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto SolidHeatConductionEquation<Pack, MeshType>::boundary_heat_flux() const noexcept -> SP<const boundary_cache_type>
{
    return d_temperature_equation->boundary_heat_flux();
}


template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto SolidHeatConductionEquation<Pack, MeshType>::physical_request(const field_type& old_temperature,
    scalar_type time_step, const material_type& material, const source_type& power_density,
    FVM::NonOrthogonalTreatment treatment, const field_type* conductivity,
    const boundary_cache_type* boundary_conductivity, FVM::FaceCoefficientInterpolation interpolation) const
    -> typename temperature_equation_type::PhysicalInput
{
    return {old_temperature, d_zero_face_flux, time_step, material, power_density, treatment,
        conductivity, boundary_conductivity, interpolation};
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto SolidHeatConductionEquation<Pack, MeshType>::prepare_physical(const field_type& old_temperature,
    scalar_type time_step, const material_type& material, FVM::NonOrthogonalTreatment treatment,
    const field_type* conductivity, const boundary_cache_type* boundary_conductivity,
    FVM::FaceCoefficientInterpolation interpolation) const -> typename temperature_equation_type::PreparedPhysicalStep
{
    return d_temperature_equation->prepare_physical(old_temperature, d_zero_face_flux, time_step, material,
        treatment, conductivity, boundary_conductivity, interpolation);
}

} // namespace SimpleFluid
