/** @file SolidHeatSolveDriver.hh
 * @brief Persistent finite-volume solid conduction solve workspace.
 */
#pragma once

#include "equations/SolidHeatConductionEquation.hh"
#include "solvers/TemperatureSolveDriver.hh"

namespace SimpleFluid
{

template<TpetraTypePack Pack = DefaultTpetraTypes, SimpleFluid::MeshType MeshType = SolidSubdomain<Pack>>
class SIMPLEFLUID_SOLVERS_EXPORT SolidHeatSolveDriver
{
public:
    using mesh_type = MeshType;
    using equation_type = SolidHeatConductionEquation<Pack, mesh_type>;
    using field_type = typename equation_type::field_type;
    using material_type = typename equation_type::material_type;
    using boundary_cache_type = typename equation_type::boundary_cache_type;
    using scalar_type = typename equation_type::scalar_type;
    using local_ordinal_type = typename equation_type::local_ordinal_type;
    using source_type = typename equation_type::source_type;

    explicit SolidHeatSolveDriver(SP<const mesh_type> mesh);

    /** @brief Advance conduction without volumetric heat generation. */
    LinearSolveStatistics advance(const equation_type& equation, const field_type& old_temperature,
        scalar_type time_step, const material_type& material, field_type& temperature,
        FVM::NonOrthogonalTreatment treatment = FVM::NonOrthogonalTreatment::Implicit,
        const LinearSolverOptions& linear_options = {}, const field_type* thermal_conductivity_override = nullptr,
        const boundary_cache_type* boundary_thermal_conductivity = nullptr,
        FVM::FaceCoefficientInterpolation coefficient_interpolation =
            FVM::FaceCoefficientInterpolation::Harmonic) const;

    /** @brief Advance conduction with volumetric power density in W/m^3. */
    LinearSolveStatistics advance(const equation_type& equation, const field_type& old_temperature,
        scalar_type time_step, const material_type& material, field_type& temperature, const source_type& power_density,
        FVM::NonOrthogonalTreatment treatment = FVM::NonOrthogonalTreatment::Implicit,
        const LinearSolverOptions& linear_options = {}, const field_type* thermal_conductivity_override = nullptr,
        const boundary_cache_type* boundary_thermal_conductivity = nullptr,
        FVM::FaceCoefficientInterpolation coefficient_interpolation =
            FVM::FaceCoefficientInterpolation::Harmonic) const;

    /** Freeze baseline and physical coefficients for repeated boundary-affine solves.
     * Mesh, boundary support/types and Robin coefficients stay fixed during a session.
     */
    void prepare_advance(const equation_type& equation, const field_type& old_temperature, scalar_type time_step,
        const material_type& material, FVM::NonOrthogonalTreatment treatment = FVM::NonOrthogonalTreatment::Implicit,
        const field_type* thermal_conductivity_override = nullptr,
        const boundary_cache_type* boundary_thermal_conductivity = nullptr,
        FVM::FaceCoefficientInterpolation coefficient_interpolation = FVM::FaceCoefficientInterpolation::Harmonic);
    LinearSolveStatistics advance_prepared(const equation_type& equation, field_type& temperature,
        const source_type& power_density = {}, const field_type* initial_guess = nullptr,
        const LinearSolverOptions& linear_options = {}) const;
    Teuchos::RCP<const typename Pack::vector_type> prepared_rhs(
        const equation_type& equation, const source_type& power_density = {}) const;
    Teuchos::RCP<const typename Pack::vector_type> prepared_boundary_response(
        const equation_type& equation, const boundary_cache_type& flux_increment) const;
    Teuchos::RCP<const typename Pack::matrix_type> prepared_operator(const equation_type& equation) const;

private:
    TemperatureSolveDriver<Pack, mesh_type> d_temperature_driver;
};

extern template class SolidHeatSolveDriver<DefaultTpetraTypes, SolidSubdomain<DefaultTpetraTypes>>;

} // namespace SimpleFluid
