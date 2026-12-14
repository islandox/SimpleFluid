/** @file ReactingGasTransportDriver.tcc
 * @brief Native reacting transport schedule and exact carrier grouping.
 */

#include "solvers/ReactingGasTransportDriver.hh"

#include "equations/CollectiveValidation.hh"
#include "geometry/GeometryEpoch.hh"

#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
ReactingGasTransportDriver<Pack, MeshType>::TransportWorkspace::TransportWorkspace(const SP<const mesh_type>& mesh)
    : flux(mesh, 0.0, "reacting_transport_flux"), old_values(mesh, 0.0, "reacting_transport_old"),
      storage(mesh, 1.0, "reacting_storage_weight"), diffusion(mesh, 0.0, "reacting_diffusion_weight"),
      solution(mesh, 0.0, "reacting_transport_solution"), unit_weight(mesh, 1.0, "reacting_unit_weight")
{}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
ReactingGasTransportDriver<Pack, MeshType>::ReactingGasTransportDriver(model_type& model)
    : d_model(model), d_mesh(model.d_mesh), d_configuration(model.d_source_configuration_generation),
      d_observed_invalidation(model.d_transport_invalidation)
{
    d_transport_linear_options.tolerance = model.options().transport_solver_tolerance;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
ReactingGasTransportDriver<Pack, MeshType>::~ReactingGasTransportDriver() = default;

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
LinearSolverOptions ReactingGasTransportDriver<Pack, MeshType>::transport_linear_solver_options() const noexcept
{
    if (d_configuration == d_model.d_source_configuration_generation)
        return d_transport_linear_options;
    LinearSolverOptions options;
    options.tolerance = d_model.options().transport_solver_tolerance;
    return options;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasTransportDriver<Pack, MeshType>::synchronize_configuration()
{
    if (d_configuration != d_model.d_source_configuration_generation)
    {
        d_transport_linear_options = transport_linear_solver_options();
        d_configuration = d_model.d_source_configuration_generation;
        d_transport_workspace.reset();
        d_transport_solver.reset();
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasTransportDriver<Pack, MeshType>::observe_numeric_invalidation()
{
    if (d_observed_invalidation != d_model.d_transport_invalidation)
    {
        // ALE can keep compatible symbolic storage. Reassembly must refresh
        // its numeric values before the next population-number/species pair.
        d_transport_solver.notify_operator_values_changed();
        if (d_transport_workspace)
            d_transport_workspace->operator_ready.fill(false);
        d_observed_invalidation = d_model.d_transport_invalidation;
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasTransportDriver<Pack, MeshType>::set_transport_linear_solver_options(LinearSolverOptions options)
{
    constexpr auto context = "Reacting transport linear solver options";
    collective_detail::collective_local_validation(*d_mesh, context, [&]
    {
        BelosLinearSolver<Pack>::validate_options(options);
        if (options.backend == LinearSolverBackend::Cg)
        {
            throw std::invalid_argument(
                "Reacting transport requires GMRES or BiCGStab for its nonsymmetric systems.");
        }
    });
    collective_detail::require_uniform_value(
        *d_mesh, static_cast<int>(options.backend), context);
    collective_detail::require_uniform_value(
        *d_mesh, static_cast<int>(options.preconditioner), context);
    collective_detail::require_uniform_value(*d_mesh, options.max_iterations, context);
    collective_detail::require_uniform_value(*d_mesh, options.tolerance, context);
    collective_detail::require_uniform_value(*d_mesh, options.verbosity, context);
    collective_detail::require_uniform_value(
        *d_mesh, static_cast<int>(options.reuse_preconditioner), context);
    collective_detail::require_uniform_value(*d_mesh, options.max_batch_width, context);
    collective_detail::require_uniform_value(
        *d_mesh, static_cast<int>(options.multi_rhs_policy), context);
    collective_detail::require_uniform_value(*d_mesh, options.absolute_tolerance, context);

    synchronize_configuration();
    d_transport_solver.reset();
    d_transport_linear_options = std::move(options);
    d_model.d_options.transport_solver_tolerance = d_transport_linear_options.tolerance;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasTransportDriver<Pack, MeshType>::advance(scalar_type time, scalar_type time_step,
    const field_type& temperature, const field_type& gauge_pressure, const velocity_field_type& velocity,
    const face_flux_field_type& liquid_face_flux, const material_type& material, const FVM::ALEControlVolumeState* ale,
    Dimension slip_axis)
{
    synchronize_configuration();
    observe_numeric_invalidation();
    if (!d_model.enabled())
    {
        d_model.d_source_alpha_reaction.put_scalar(0);
        d_model.d_species_thermal_source.put_scalar(0);
        return;
    }
    try
    {
        d_model.advance_species_fields(*this, time, time_step, temperature, gauge_pressure, velocity, liquid_face_flux,
            material, ale, slip_axis, d_model.d_active_bouss_wall_heat);
    }
    catch (...)
    {
        observe_numeric_invalidation();
        throw;
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasTransportDriver<Pack, MeshType>::begin_stage()
{
    if (!d_transport_workspace)
        d_transport_workspace = std::make_unique<TransportWorkspace>(d_mesh);
    d_transport_workspace->operator_ready.fill(false);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasTransportDriver<Pack, MeshType>::begin_scalar_population()
{
    d_transport_workspace->operator_ready[1] = false;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasTransportDriver<Pack, MeshType>::transport_grouped(std::span<const CarrierColumnRequest> columns,
    std::uint64_t coefficient_epoch, scalar_type time_step, const FVM::ALEControlVolumeState* ale,
    LiquidMolarPackets& liquid_molar_packets, const EscapeRecorder& escape_recorder)
{
    auto& workspace = *d_transport_workspace;
    const auto& catalog = d_model.options().reaction_mechanism->catalog();
    FVM::TransportOperatorKey base_key;
    base_key.mesh_identity = d_mesh.get();
    base_key.geometry_epoch = mesh_geometry_epoch(*d_mesh);
    base_key.has_ale = ale != nullptr;
    base_key.ale_old_geometry_epoch = ale ? ale->old_geometry_epoch() : 0;
    base_key.ale_new_geometry_epoch = ale ? ale->new_geometry_epoch() : 0;
    base_key.time_step = time_step;
    base_key.discretization = {.time = FVM::ScalarTimeScheme::BackwardEuler,
        .convection = FVM::ScalarConvectionScheme::Upwind};
    base_key.non_orthogonal_treatment = FVM::NonOrthogonalTreatment::Hybrid;
    base_key.coefficient_interpolation = FVM::FaceCoefficientInterpolation::Harmonic;
    // These requests use zero bulk diffusion, no implicit sink/correction field,
    // homogeneous Neumann boundaries, and no fixed rows.
    base_key.diffusivity = {&workspace.diffusion, coefficient_epoch};

    std::vector<FVM::PlannedColumnEntry> entries;
    std::vector<BatchedColumnTarget> targets;
    entries.reserve(columns.size());
    targets.reserve(columns.size());
    for (const auto& request : columns)
    {
        using P = Reacting::SpeciesPhase;
        const auto& target = request.target;
        FVM::CarrierId carrier;
        if (target.escape_phase == P::Resolved)
            carrier = {FVM::CarrierKind::BulkGas, "resolved"};
        else if (target.escape_phase == P::Dispersed)
            carrier = {FVM::CarrierKind::Population, std::string(target.escape_population)};
        else
            carrier = {FVM::CarrierKind::Liquid, "liquid"};
        auto key = base_key;
        key.storage_weight = target.liquid_weighted ? FVM::FieldVersionKey{&d_model.d_alpha_l, coefficient_epoch}
                                                    : FVM::FieldVersionKey{&workspace.unit_weight, 1};
        key.advection_weight = key.storage_weight;
        key.advection_flux = {&request.flux, request.flux_version};
        const auto species = target.is_population_number ? std::optional<Reacting::SpeciesId>{}
                                                         : catalog.species()[target.species_index].id;
        const FVM::TransportAcceptancePolicy policy{.relative_tolerance = d_transport_linear_options.tolerance,
            .absolute_tolerance = d_transport_linear_options.absolute_tolerance,
            .allow_negative = target.allow_negative};
        entries.push_back({FVM::TransportColumn{std::move(carrier),
                               target.is_population_number ? FVM::QuantityKind::PopulationNumber
                                                           : FVM::QuantityKind::SpeciesMoles,
                               species, std::string(request.compartment), policy, targets.size()},
            key});
        targets.push_back(target);
    }

    const auto plan = FVM::build_carrier_transport_plan(entries);
    d_model.d_last_statistics.transport_multi_rhs.operator_groups += plan.operator_groups.size();
    for (std::size_t group_index = 0; group_index < plan.operator_groups.size(); ++group_index)
    {
        const auto& group = plan.operator_groups[group_index];
        const auto source_index = plan.columns[group.plan_column_indices.front()].source_index;
        transport_operator_group(group_index, group, plan.columns, targets, time_step, columns[source_index].flux,
            ale, &liquid_molar_packets, escape_recorder);
    }
}

} // namespace SimpleFluid
