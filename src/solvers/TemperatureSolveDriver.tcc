/** @file TemperatureSolveDriver.tcc
 * @brief Temperature assembly and solve execution.
 */
#include "solvers/TemperatureSolveDriver.hh"

#include "FVM/TransportSystemFactory.hh"
#include "FVM/details/PrescribedFluxResponse.hh"
#include "equations/CollectiveValidation.hh"

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
TemperatureSolveDriver<Pack, MeshType>::TemperatureSolveDriver(SP<const mesh_type> mesh)
    : d_mesh(EquationValidation::require_non_null_mesh(std::move(mesh), "TemperatureSolveDriver")),
      d_candidate_temperature(d_mesh, "temperature_candidate", false)
{
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
TemperatureSolveDriver<Pack, MeshType>::TemperatureSolveDriver(const TemperatureSolveDriver& other)
    : TemperatureSolveDriver(other.d_mesh)
{
    d_prepared = other.d_prepared;
    d_rebuild_copied_response = other.prepared_operator_current() || other.d_rebuild_copied_response;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TemperatureSolveDriver<Pack, MeshType>::require_equation(const equation_type& equation) const
{
    if (equation.mesh_ptr().get() != d_mesh.get())
        throw std::invalid_argument("Temperature equation and solve driver must use the same mesh.");
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TemperatureSolveDriver<Pack, MeshType>::reset_prepared_operator() const
{
    d_prepared_generation.reset();
    d_prepared_boundary_signature.clear();
    d_prepared_flux_response.reset();
    d_rebuild_copied_response = false;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TemperatureSolveDriver<Pack, MeshType>::bind(const equation_type& equation) const
{
    if (d_geometry_epoch != equation.geometry_epoch())
    {
        d_geometry_epoch = equation.geometry_epoch();
        d_scalar = {};
        d_boundary_support_epoch.reset();
    }
    if (d_boundary_support_epoch != equation.boundary_support_epoch())
    {
        d_boundary_support_epoch = equation.boundary_support_epoch();
        d_physical = {};
        reset_prepared_operator();
        d_linear_solver.reset();
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TemperatureSolveDriver<Pack, MeshType>::advance_semi_implicit(const equation_type& equation,
    const field_type& old_temperature, const face_flux_field_type& face_fluxes, scalar_type time_step,
    scalar_type thermal_diffusivity, field_type& temperature, const LinearSolverOptions& linear_options) const
    -> LinearSolveStatistics
{
    auto zero_source = [](local_ordinal_type) -> scalar_type { return scalar_type{}; };

    return advance_semi_implicit(equation, old_temperature, face_fluxes, time_step, thermal_diffusivity, temperature,
        zero_source, linear_options);
}

/**
 * @brief Advance the temperature field semi-implicitly with a right-hand
 *        source term.
 *
 * Assembles and solves an advection-diffusion transport system for
 * temperature using the pre-computed face fluxes. The converged candidate is
 * published only after the solve succeeds, so @p old_temperature and
 * @p temperature may safely refer to the same accepted field.
 *
 * @tparam Pack Tpetra type pack.
 * @param old_temperature Temperature field from the previous time step.
 * @param face_fluxes Pre-computed volumetric face fluxes.
 * @param time_step Time-step size.
 * @param thermal_diffusivity Thermal diffusivity coefficient.
 * @param[out] temperature Updated temperature field on return.
 * @param right_hand_source Per-cell scalar source provider.
 * @param linear_options Linear solver configuration.
 * @throws std::invalid_argument on mesh mismatch, negative time step, or
 *         negative diffusivity.
 * @throws std::runtime_error if the linear transport solve does not converge.
 */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TemperatureSolveDriver<Pack, MeshType>::advance_semi_implicit(const equation_type& equation,
    const field_type& old_temperature, const face_flux_field_type& face_fluxes, scalar_type time_step,
    scalar_type thermal_diffusivity, field_type& temperature, const source_type& right_hand_source,
    const LinearSolverOptions& linear_options) const -> LinearSolveStatistics
{
    return advance_semi_implicit_impl(equation,
        {old_temperature, face_fluxes, time_step, thermal_diffusivity, right_hand_source}, temperature, linear_options);
}

/** @brief Advance zero-source transport with selected non-orthogonal diffusion. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TemperatureSolveDriver<Pack, MeshType>::advance_semi_implicit(const equation_type& equation,
    const field_type& old_temperature, const face_flux_field_type& face_fluxes, scalar_type time_step,
    scalar_type thermal_diffusivity, field_type& temperature, FVM::NonOrthogonalTreatment treatment,
    const LinearSolverOptions& linear_options) const -> LinearSolveStatistics
{
    auto zero_source = [](local_ordinal_type) -> scalar_type { return scalar_type{}; };
    return advance_semi_implicit(equation, old_temperature, face_fluxes, time_step, thermal_diffusivity, temperature,
        zero_source, treatment, linear_options);
}

/** @brief Advance sourced transport with selected non-orthogonal diffusion. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TemperatureSolveDriver<Pack, MeshType>::advance_semi_implicit(const equation_type& equation,
    const field_type& old_temperature, const face_flux_field_type& face_fluxes, scalar_type time_step,
    scalar_type thermal_diffusivity, field_type& temperature, const source_type& right_hand_source,
    FVM::NonOrthogonalTreatment treatment, const LinearSolverOptions& linear_options) const -> LinearSolveStatistics
{
    return advance_semi_implicit_impl(equation,
        {old_temperature, face_fluxes, time_step, thermal_diffusivity, right_hand_source, treatment}, temperature,
        linear_options);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TemperatureSolveDriver<Pack, MeshType>::advance_semi_implicit_impl(const equation_type& equation,
    const typename equation_type::ScalarInput& input, field_type& temperature, const LinearSolverOptions& options) const
    -> LinearSolveStatistics
{
    collective_detail::collective_local_validation(*d_mesh, "Temperature equation and candidate",
        [&]
        {
            require_equation(equation);
            EquationValidation::require_mesh_match(*d_mesh, temperature, "TemperatureSolveDriver");
        });
    bind(equation);
    auto step = equation.close_scalar(input);
    const bool requires_graph = input.treatment && *input.treatment != FVM::NonOrthogonalTreatment::Explicit;
    if (requires_graph && !d_scalar.supports_non_orthogonal_correction)
        d_scalar = {};
    using Factory = FVM::TransportSystemFactory<Pack, mesh_type>;
    FVM::TransportSystem<Pack> system;
    try
    {
        system = Factory::assemble(std::move(step.terms), std::move(step.boundary), step.options,
            {d_scalar.matrix, input.treatment ? &equation.transport_geometry() : nullptr});
    }
    catch (...)
    {
        // A failed in-place assembly may leave a matrix in resume-fill mode.
        d_scalar = {};
        d_linear_solver.notify_operator_values_changed();
        throw;
    }
    d_scalar.matrix = system.matrix;
    d_scalar.supports_non_orthogonal_correction |= requires_graph && input.thermal_diffusivity > scalar_type{};
    d_linear_solver.notify_operator_values_changed();

    if (system.rhs->norm2() == scalar_type{})
    {
        temperature.owned_data().putScalar(0.0);
        d_mesh->sync_periodic_boundaries(temperature);
        return {true, 0, 0.0};
    }
    return solve(system, input.old_temperature, temperature, options,
        "TemperatureDiffusionEquation transport solve did not converge.");
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TemperatureSolveDriver<Pack, MeshType>::advance_physical(const equation_type& equation,
    const field_type& old_temperature, const face_flux_field_type& face_fluxes, scalar_type time_step,
    const material_type& material, field_type& temperature, const source_type& power_density,
    FVM::NonOrthogonalTreatment treatment, const LinearSolverOptions& linear_options,
    const field_type* thermal_conductivity_override, const boundary_cache_type* boundary_thermal_conductivity,
    FVM::FaceCoefficientInterpolation coefficient_interpolation) const -> LinearSolveStatistics
{
    return advance_physical(equation, old_temperature, face_fluxes, time_step, material, temperature, power_density,
        treatment, linear_options, thermal_conductivity_override, boundary_thermal_conductivity,
        coefficient_interpolation, nullptr, nullptr, nullptr, nullptr);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TemperatureSolveDriver<Pack, MeshType>::advance_physical(const equation_type& equation,
    const field_type& old_temperature, const face_flux_field_type& face_fluxes, scalar_type time_step,
    const material_type& material, field_type& temperature, const source_type& power_density,
    FVM::NonOrthogonalTreatment treatment, const LinearSolverOptions& linear_options,
    const field_type* thermal_conductivity_override, const boundary_cache_type* boundary_thermal_conductivity,
    FVM::FaceCoefficientInterpolation coefficient_interpolation, const FVM::ALEControlVolumeState* ale,
    const field_type* old_density, const field_type* old_specific_heat_capacity,
    const field_type* transport_density_override) const -> LinearSolveStatistics
{
    return advance(equation,
        {old_temperature, face_fluxes, time_step, material, power_density, treatment, thermal_conductivity_override,
            boundary_thermal_conductivity, coefficient_interpolation, ale, old_density, old_specific_heat_capacity,
            transport_density_override},
        temperature, linear_options);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TemperatureSolveDriver<Pack, MeshType>::advance(const equation_type& equation,
    const typename equation_type::PhysicalInput& input, field_type& temperature,
    const LinearSolverOptions& options) const -> LinearSolveStatistics
{
    collective_detail::collective_local_validation(*d_mesh, "Temperature equation and candidate",
        [&]
        {
            require_equation(equation);
            EquationValidation::require_mesh_match(*d_mesh, temperature, "TemperatureSolveDriver");
        });
    bind(equation);
    reset_prepared_operator();
    auto step = equation.close_physical(input);
    const auto system = assemble_physical(equation, step, input.ale, false);
    equation.record_prescribed_boundary_power(step.prescribed_boundary_power);
    return solve(system, input.old_temperature, temperature, options,
        "TemperatureDiffusionEquation physical transport solve did not converge.");
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TemperatureSolveDriver<Pack, MeshType>::assemble_physical(const equation_type& equation,
    typename equation_type::ClosedPhysicalStep& step, const FVM::ALEControlVolumeState* ale,
    bool refresh_rhs_only) const -> FVM::TransportSystem<Pack>
{
    using Factory = FVM::TransportSystemFactory<Pack, mesh_type>;
    if (refresh_rhs_only)
        return Factory::refresh_temperature_rhs(
            step.terms, step.boundary, step.options, {d_physical.matrix, &equation.transport_geometry(), ale});

    const bool requires_graph = step.options.correction.treatment != FVM::NonOrthogonalTreatment::Explicit;
    if (requires_graph && !d_physical.supports_non_orthogonal_correction)
        d_physical = {};

    int all_positive = 0;
    {
        const auto conductivity = step.terms.material.thermal_conductivity.local_read_view();
        int local_positive = 1;
        for (std::size_t i = 0; i < d_mesh->num_local_cells(); ++i)
            local_positive &= conductivity(static_cast<local_ordinal_type>(i), 0) > scalar_type{};
        Teuchos::reduceAll(
            *d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MIN, 1, &local_positive, &all_positive);
    }
    FVM::TransportSystem<Pack> system;
    try
    {
        system = Factory::assemble(
            step.terms, step.boundary, step.options, {d_physical.matrix, &equation.transport_geometry(), ale});
    }
    catch (...)
    {
        d_physical = {};
        d_linear_solver.notify_operator_values_changed();
        throw;
    }
    d_physical.matrix = system.matrix;
    d_physical.supports_non_orthogonal_correction |= requires_graph && all_positive != 0;
    ++d_physical_generation;
    d_linear_solver.notify_operator_values_changed();
    return system;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TemperatureSolveDriver<Pack, MeshType>::solve(const FVM::TransportSystem<Pack>& system, const field_type& guess,
    field_type& temperature, const LinearSolverOptions& options, const char* failure_message) const
    -> LinearSolveStatistics
{
    d_candidate_temperature.owned_data().update(scalar_type{1}, guess.owned_data(), scalar_type{0});
    Teuchos::RCP<const typename Pack::matrix_type> matrix = system.matrix;
    const auto statistics =
        d_linear_solver.solve_with_statistics(matrix, *system.rhs, d_candidate_temperature.owned_data(), options);
    if (!statistics.converged)
        throw std::runtime_error(failure_message);
    temperature.owned_data().update(scalar_type{1}, d_candidate_temperature.owned_data(), scalar_type{0});
    d_mesh->sync_periodic_boundaries(temperature);
    return statistics;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TemperatureSolveDriver<Pack, MeshType>::prepare_physical_advance(const equation_type& equation,
    const field_type& old_temperature, const face_flux_field_type& face_fluxes, scalar_type time_step,
    const material_type& material, FVM::NonOrthogonalTreatment treatment, const field_type* conductivity_override,
    const boundary_cache_type* boundary_conductivity, FVM::FaceCoefficientInterpolation interpolation)
{
    validate_preparation_equation(equation);
    prepare(equation, equation.prepare_physical(old_temperature, face_fluxes, time_step, material, treatment,
                          conductivity_override, boundary_conductivity, interpolation));
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TemperatureSolveDriver<Pack, MeshType>::validate_preparation_equation(const equation_type& equation) const
{
    collective_detail::collective_local_validation(
        *d_mesh, "Temperature equation for preparation", [&] { require_equation(equation); });
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TemperatureSolveDriver<Pack, MeshType>::prepare(
    const equation_type& equation, typename equation_type::PreparedPhysicalStep prepared)
{
    collective_detail::collective_local_validation(*d_mesh, "Prepared temperature equation",
        [&]
        {
            require_equation(equation);
            if (!prepared.is_current(equation))
                throw std::logic_error("Prepared physical geometry or boundary support changed; prepare again.");
        });
    bind(equation);
    reset_prepared_operator();
    d_prepared = std::move(prepared);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TemperatureSolveDriver<Pack, MeshType>::require_prepared(const equation_type& equation) const
{
    collective_detail::collective_local_validation(*d_mesh, "Prepared physical boundary and geometry",
        [&]
        {
            require_equation(equation);
            if (!d_prepared)
                throw std::logic_error("Physical advance has not been prepared.");
            if (!d_prepared->is_current(equation))
                throw std::logic_error("Prepared physical geometry or boundary support changed; prepare again.");
            equation.transport_geometry().require_mesh(*d_mesh);
        });
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TemperatureSolveDriver<Pack, MeshType>::evaluate_prepared(
    const equation_type& equation, const source_type& source) const -> FVM::TransportSystem<Pack>
{
    auto step = equation.close_physical(d_prepared->input(source));
    // The equation's patch maps and the session's convection inputs are fixed.
    // Same-support heat-flux updates change only the affine Neumann values.
    // Compare the resolved types and Robin coefficients before refreshing the RHS.
    const bool retained_operator = prepared_operator_current();
    BoundarySignature signature;
    std::map<std::pair<int, std::size_t>, BoundaryCondition> frozen_conditions;
    collective_detail::collective_local_validation(*d_mesh, "Prepared physical boundary contract",
        [&]
        {
            for (const auto& [batch_id, batch] : d_mesh->boundary_batches())
                for (std::size_t index = 0; index < batch.face_lids.size(); ++index)
                {
                    const auto condition = step.boundary.condition(batch_id, index);
                    signature.emplace_back(condition.type, condition.robin_coefficient);
                    if (!retained_operator)
                        frozen_conditions.emplace(std::pair{batch_id, index}, condition);
                }
            if (retained_operator && signature != d_prepared_boundary_signature)
                throw std::invalid_argument(
                    "Prepared physical boundary types/support/Robin coefficients changed; prepare again.");
        });

    const auto system = assemble_physical(equation, step, nullptr, retained_operator);
    if (!retained_operator)
    {
        const auto conductivity = step.terms.material.thermal_conductivity.local_read_view();
        d_prepared_flux_response = std::make_shared<FVM::detail::PrescribedFluxResponsePlan<Pack, mesh_type>>(d_mesh,
            *equation.boundary_heat_flux(), equation.transport_geometry(),
            FVM::detail::TransportCoefficientView<Pack>{conductivity}, step.boundary.coefficients, frozen_conditions,
            step.options.correction.treatment, step.options.coefficient_interpolation);
        d_prepared_boundary_signature = std::move(signature);
        d_prepared_generation = d_physical_generation;
        d_rebuild_copied_response = false;
    }
    equation.record_prescribed_boundary_power(step.prescribed_boundary_power);
    return system;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TemperatureSolveDriver<Pack, MeshType>::advance_prepared(const equation_type& equation, field_type& temperature,
    const source_type& source, const field_type* initial_guess, const LinearSolverOptions& options) const
    -> LinearSolveStatistics
{
    require_prepared(equation);
    collective_detail::collective_local_validation(*d_mesh, "Prepared initial guess and candidate",
        [&]
        {
            EquationValidation::require_mesh_match(*d_mesh, temperature, "Prepared conduction candidate");
            if (initial_guess != nullptr)
                EquationValidation::require_mesh_match(*d_mesh, *initial_guess, "Prepared initial guess");
        });
    const bool retained_operator = prepared_operator_current();
    const auto system = evaluate_prepared(equation, source);
    auto prepared_options = options;
    if (retained_operator)
        prepared_options.reuse_preconditioner = true;
    return solve(system, initial_guess == nullptr ? d_prepared->baseline() : *initial_guess, temperature,
        prepared_options, "TemperatureDiffusionEquation physical transport solve did not converge.");
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TemperatureSolveDriver<Pack, MeshType>::prepared_rhs(
    const equation_type& equation, const source_type& source) const -> Teuchos::RCP<const typename Pack::vector_type>
{
    require_prepared(equation);
    return evaluate_prepared(equation, source).rhs;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TemperatureSolveDriver<Pack, MeshType>::prepared_operator(const equation_type& equation) const
    -> Teuchos::RCP<const typename Pack::matrix_type>
{
    require_equation(equation);
    if (!prepared_operator_current() || !d_prepared->is_current(equation))
        return Teuchos::null;
    equation.transport_geometry().require_mesh(*d_mesh);
    return d_physical.matrix;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TemperatureSolveDriver<Pack, MeshType>::prepared_boundary_response(const equation_type& equation,
    const boundary_cache_type& increment) const -> Teuchos::RCP<const typename Pack::vector_type>
{
    require_prepared(equation);
    if (d_rebuild_copied_response)
        evaluate_prepared(equation, {});
    if (!prepared_operator_current())
        throw std::logic_error("Assemble the prepared operator before its boundary response.");
    collective_detail::collective_local_validation(*d_mesh, "Prepared boundary response",
        [&]
        {
            if (increment.mesh.get() != d_mesh.get())
                throw std::invalid_argument("Boundary response requires the prepared mesh.");
            for (const auto& [batch_id, values] : increment.value)
            {
                const auto support = equation.boundary_heat_flux();
                const auto selected = support->value.find(batch_id);
                if (selected == support->value.end() || selected->second.size() != values.size())
                    throw std::invalid_argument("Boundary response requires existing prescribed-flux support.");
                for (const auto value : values)
                    if (!std::isfinite(value))
                        throw std::invalid_argument("Boundary response requires finite flux increments.");
            }
            d_prepared_flux_response->validate_increment(increment);
        });
    return d_prepared_flux_response->response();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TemperatureSolveDriver<Pack, MeshType>::assemble_steady_physical(const equation_type& equation,
    const field_type& temperature, const face_flux_field_type& flux, scalar_type time_step,
    const material_type& material, const source_type& source, FVM::NonOrthogonalTreatment treatment,
    const field_type* conductivity, const boundary_cache_type* boundary_conductivity,
    FVM::FaceCoefficientInterpolation interpolation, const field_type* transport_density) const
    -> FVM::TransportSystem<Pack>
{
    collective_detail::collective_local_validation(
        *d_mesh, "Temperature equation for steady assembly", [&] { require_equation(equation); });
    auto step =
        equation.close_physical({temperature, flux, time_step, material, source, treatment, conductivity,
                                    boundary_conductivity, interpolation, nullptr, nullptr, nullptr, transport_density},
            FVM::AssemblyMode::Steady);
    using Factory = FVM::TransportSystemFactory<Pack, mesh_type>;
    return Factory::assemble(
        std::move(step.terms), std::move(step.boundary), step.options, {Teuchos::null, &equation.transport_geometry()});
}

} // namespace SimpleFluid
