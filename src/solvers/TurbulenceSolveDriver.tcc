/** @file TurbulenceSolveDriver.tcc
 * @brief Configure the model and solve turbulence transports with separate persistent workspaces.
 */
#include "solvers/TurbulenceSolveDriver.hh"

#include "equations/CollectiveValidation.hh"
#include "equations/turbulence/details/TurbulenceState.hh"
#include "geometry/GeometryEpoch.hh"
#include "solvers/WallDistanceSolveDriver.hh"

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
struct TurbulenceSolveDriver<Pack, MeshType>::Workspaces
{
    Workspaces(SP<const mesh_type> mesh, const std::shared_ptr<const int>& identity)
        : configuration(identity), geometry_epoch(mesh_geometry_epoch(*mesh)), k(mesh), secondary(std::move(mesh))
    {}

    std::weak_ptr<const int> configuration;
    std::uint64_t geometry_epoch;
    TurbulenceScalarSolveDriver<Pack, mesh_type> k;
    TurbulenceScalarSolveDriver<Pack, mesh_type> secondary;
};

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
TurbulenceSolveDriver<Pack, MeshType>::TurbulenceSolveDriver() = default;

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
TurbulenceSolveDriver<Pack, MeshType>::~TurbulenceSolveDriver() = default;

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TurbulenceSolveDriver<Pack, MeshType>::configure(
    model_type& model, const TurbulenceModelOptions& options, const material_type& material,
    scalar_type reference_density)
{
    auto prepared = model.prepare_configuration(options, reference_density);
    if (prepared.distance_wall_names)
    {
        const PoissonWallDistanceEquation<Pack, mesh_type> equation(model.d_mesh);
        WallDistanceSolveDriver<Pack, mesh_type>{}.solve(equation, *prepared.distance_wall_names,
            prepared.state->wall_distance, options.wall_distance_equation);
    }
    model.accept_configuration(std::move(prepared), options, material, reference_density);
    d_workspaces.reset();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TurbulenceSolveDriver<Pack, MeshType>::configure(
    model_type& model, const Database& database, const material_type& material, scalar_type reference_density)
{
    TurbulenceModelOptions options;
    collective_detail::collective_local_validation(*model.d_mesh, "Turbulence database parsing",
        [&] { options = turbulence_model_options_from_database(database); });
    configure(model, options, material, reference_density);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
bool TurbulenceSolveDriver<Pack, MeshType>::disable(model_type& model) noexcept
{
    d_workspaces.reset();
    return model.disable();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
LinearSolveSummary TurbulenceSolveDriver<Pack, MeshType>::advance(
    model_type& model, const velocity_field_type& velocity,
    const face_flux_field_type& projected_face_fluxes, const velocity_boundary_cache_type& velocity_boundary_cache,
    scalar_type time_step, const material_type& material, scalar_type reference_density,
    FVM::NonOrthogonalTreatment treatment, const LinearSolverOptions& linear_options,
    const buoyancy_context_type* buoyancy_context, bool physical_time)
{
    auto step = model.prepare_step({velocity, projected_face_fluxes, velocity_boundary_cache, time_step,
        material, reference_density, treatment, buoyancy_context, physical_time});
    const auto& identity = model.require_state().configuration_identity;
    const auto epoch = mesh_geometry_epoch(*model.d_mesh);
    const int local_rebuild = !d_workspaces || d_workspaces->configuration.lock() != identity ||
        d_workspaces->geometry_epoch != epoch;
    int rebuild{};
    Teuchos::reduceAll(*model.d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_rebuild, &rebuild);
    if (rebuild)
        d_workspaces = std::make_unique<Workspaces>(model.d_mesh, identity);

    const auto solve = [&](auto& workspace, bool kinetic_energy)
    {
        const auto request = step.scalar_transport(kinetic_energy);
        return workspace.advance(request.equation, request.accepted, projected_face_fluxes, time_step,
            request.diffusivity, request.candidate, request.source, request.sink, request.floor, treatment,
            linear_options, &request.wall, model.options().coefficient_interpolation);
    };
    LinearSolveSummary summary;
    summary.add(solve(d_workspaces->k, true));
    summary.add(solve(d_workspaces->secondary, false));
    step.accept();
    return summary;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceSolveDriver<Pack, MeshType>::evaluate_diagnostics(
    const model_type& model, const velocity_field_type& velocity, const face_flux_field_type& projected_face_fluxes,
    const velocity_boundary_cache_type& velocity_boundary_cache, scalar_type time_step, const material_type& material,
    scalar_type reference_density, FVM::NonOrthogonalTreatment treatment, const buoyancy_context_type* buoyancy_context,
    bool physical_time, bool include_cells) const -> Diagnostics
{
    const auto& d_mesh = model.d_mesh;
    Diagnostics result;
    result.model = model.make_diagnostic_model(material, reference_density);
    collective_detail::collective_local_validation(*d_mesh, "Diagnostic turbulence input meshes", [&]
    {
        if (&velocity.mesh() != d_mesh.get())
            throw std::invalid_argument("Diagnostic turbulence velocity mesh mismatch.");
        if (buoyancy_context && buoyancy_context->temperature &&
            &buoyancy_context->temperature->mesh() != d_mesh.get())
            throw std::invalid_argument("Diagnostic turbulence temperature mesh mismatch.");
    });
    // Reconstruct from owned values without relying on, or touching, caller ghosts.
    velocity_field_type diagnostic_velocity(d_mesh, "diagnostic_turbulence_velocity");
    diagnostic_velocity.owned_data().update(scalar_type{1}, velocity.owned_data(), scalar_type{});
    diagnostic_velocity.sync_ghosts();
    material_type diagnostic_material(d_mesh, BoussinesqModelOptions{}, TimeStepperOptions{});
    const field_type* inputs[] = {&material.density, &material.specific_heat_capacity,
        &material.dynamic_viscosity, &material.thermal_conductivity};
    field_type* outputs[] = {&diagnostic_material.density, &diagnostic_material.specific_heat_capacity,
        &diagnostic_material.dynamic_viscosity, &diagnostic_material.thermal_conductivity};
    for (size_t i = 0; i < 4; ++i)
    {
        outputs[i]->owned_data().update(scalar_type{1}, inputs[i]->owned_data(), scalar_type{});
        outputs[i]->sync_ghosts();
    }
    collective_detail::require_uniform_value(*d_mesh, buoyancy_context ? 1 : 0,
        "Diagnostic turbulence buoyancy context");
    TurbulenceBuoyancyContext<Pack, mesh_type> diagnostic_buoyancy;
    std::optional<field_type> diagnostic_temperature;
    if (buoyancy_context)
    {
        diagnostic_buoyancy = *buoyancy_context;
        collective_detail::require_uniform_value(*d_mesh, buoyancy_context->temperature ? 1 : 0,
            "Diagnostic turbulence temperature presence");
        if (buoyancy_context->temperature)
        {
            diagnostic_temperature.emplace(d_mesh, "diagnostic_turbulence_temperature");
            diagnostic_temperature->owned_data().update(scalar_type{1},
                buoyancy_context->temperature->owned_data(), scalar_type{});
            diagnostic_temperature->sync_ghosts();
            diagnostic_buoyancy.temperature = &*diagnostic_temperature;
        }
    }
    auto step = result.model->prepare_step({diagnostic_velocity, projected_face_fluxes, velocity_boundary_cache,
        time_step, diagnostic_material, reference_density, treatment,
        buoyancy_context ? &diagnostic_buoyancy : nullptr, physical_time});
    const auto evaluate = [&](bool kinetic_energy)
    {
        const auto request = step.scalar_transport(kinetic_energy);
        return TurbulenceScalarSolveDriver<Pack, mesh_type>::evaluate_diagnostics(request.equation, request.accepted,
            projected_face_fluxes, request.diffusivity, request.source, request.sink, request.floor, treatment,
            &request.wall, model.options().coefficient_interpolation, include_cells);
    };
    result.k = evaluate(true);
    result.secondary = evaluate(false);
    step.publish_diagnostics();
    return result;
}

} // namespace SimpleFluid
