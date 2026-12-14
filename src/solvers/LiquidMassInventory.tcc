/**
 * @file LiquidMassInventory.tcc
 * @brief  Compiled template implementations.
 */
#pragma once
#include "utils/export_helper.hh"

#include "FVM/TransportSystemFactory.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/details/LiquidMassBalanceModel.hh"
#include "geometry/MeshConcepts.hh"
#include "solvers/LiquidMassInventory.hh"

#include <iomanip>
#include <sstream>

namespace SimpleFluid
{
namespace
{
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
using MassBalance = liquid_mass_detail::LiquidMassBalance<Pack, MeshType>;
} // namespace

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void LiquidMassInventory<Pack, MeshType>::initializeFromSpecies(
    const field_type& mass_density, const field_type& pure_density)
{
    auto initial = MassBalance<Pack, MeshType>::measure_initial_species(
        *d_mesh, d_options, d_initialized, mass_density, pure_density);
    const auto count = d_mesh->num_owned_cells();
    const auto generation =
        invalidatedCounter(d_phase_change_generation, d_phase_change_generation, "phase-change generation");
    const auto nonce = invalidatedCounter(d_cellwise_trial_nonce, d_cellwise_trial_nonce, "cellwise trial nonce");
    for (std::size_t owned = 0; owned < count; ++owned)
    {
        const auto cell = static_cast<local_ordinal_type>(owned);
        d_cell_mass_inventory.set_owned_value(cell, initial.masses[owned]);
        d_trial_cell_mass_inventory.set_owned_value(cell, initial.masses[owned]);
        d_pure_liquid_density.set_owned_value(cell, initial.densities[owned]);
        initial.fractions[owned] =
            initial.mass > 0.0 ? initial.masses[owned] * d_mesh->cell_volume(cell) / initial.mass : 0.0;
    }
    d_cell_mass_inventory.sync_ghosts();
    d_trial_cell_mass_inventory.sync_ghosts();
    d_pure_liquid_density.sync_ghosts();
    d_reference_mass_fraction = std::move(initial.fractions);
    d_density_scratch = std::move(initial.densities);
    d_diagnostics = {};
    d_diagnostics.initial_mass = d_diagnostics.total_mass = initial.mass;
    d_diagnostics.liquid_volume = initial.volume;
    d_diagnostics.mass_weighted_specific_volume = initial.mass > 0.0 ? initial.volume / initial.mass : 0.0;
    d_species_change_sum = {};
    d_species_outflow_sum = {};
    d_species_bound = true;
    d_initialized = true;
    d_phase_change_generation = generation;
    d_cellwise_trial_nonce = nonce;
    updateMassBalance();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto LiquidMassInventory<Pack, MeshType>::previewSpeciesMass(const field_type& mass_density,
    const field_type& pure_density, scalar_type global_mass_change, scalar_type global_boundary_outflow,
    const FVM::ALEControlVolumeState* ale) -> PhaseChangePreview
{
    auto trial = MassBalance<Pack, MeshType>::measure_trial_species(*d_mesh, d_options, d_initialized, d_species_bound,
        d_cell_mass_inventory, d_diagnostics, d_species_change_sum, d_species_outflow_sum, mass_density, pure_density,
        global_mass_change, global_boundary_outflow, ale);
    const auto count = d_mesh->num_owned_cells();
    const auto nonce = invalidatedCounter(d_cellwise_trial_nonce, d_cellwise_trial_nonce, "cellwise trial nonce");
    d_cellwise_trial_nonce = nonce;
    for (std::size_t owned = 0; owned < count; ++owned)
        d_trial_cell_mass_inventory.set_owned_value(static_cast<local_ordinal_type>(owned), trial.masses[owned]);
    d_trial_cell_mass_inventory.sync_ghosts();
    auto result = PhaseChangePreview(this, d_phase_change_generation, std::move(trial.diagnostics), true, nonce);
    result.d_geometry_epoch = mesh_geometry_epoch(*d_mesh);
    if (ale)
        result.d_ale = *ale;
    result.d_from_species = true;
    result.d_species_density = std::move(trial.densities);
    result.d_species_change_sum = trial.changes;
    result.d_species_outflow_sum = trial.outflow;
    return result;
}
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto LiquidMassInventory<Pack, MeshType>::previewPhaseChange(
    scalar_type evaporated_mass, scalar_type condensed_mass) const -> PhaseChangePreview
{
    requireInitialized();
    if (d_options.mode != LiquidVolumeMode::GlobalConstantMass)
    {
        throw std::logic_error("previewPhaseChange is available only for globalConstantMass mode.");
    }
    auto preview = MassBalance<Pack, MeshType>::preview_phase_change(
        *d_mesh, d_options, d_diagnostics, d_phase_change_generation, evaporated_mass, condensed_mass);
    return PhaseChangePreview(this, d_phase_change_generation, std::move(preview), false, 0);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto LiquidMassInventory<Pack, MeshType>::previewCellwiseAdvance(scalar_type time_step,
    const face_flux_field_type& liquid_face_flux, const field_type* evaporation_mass_rate,
    const field_type* condensation_mass_rate, const LinearSolverOptions& linear_options,
    const FVM::ALEControlVolumeState* ale) -> PhaseChangePreview
{
    requireInitialized();
    const auto communicator = d_mesh->owned_cell_map()->getComm();

    const int backend = static_cast<int>(linear_options.backend);
    const int preconditioner = static_cast<int>(linear_options.preconditioner);
    const std::array<int, 14> local_control{static_cast<int>(d_options.mode),
        d_options.depletion_policy == FreeSurfaceRangePolicy::Error ? 1 : 0, evaporation_mass_rate != nullptr ? 1 : 0,
        condensation_mass_rate != nullptr ? 1 : 0, std::isfinite(time_step) && time_step > scalar_type{} ? 1 : 0,
        std::isfinite(linear_options.tolerance) && linear_options.tolerance > 0.0 ? 1 : 0,
        linear_options.max_iterations > 0 ? 1 : 0, linear_options.max_iterations, linear_options.verbosity, backend,
        preconditioner, linear_options.reuse_preconditioner ? 1 : 0, ale != nullptr ? 1 : 0, d_species_bound ? 1 : 0};
    std::array<int, 14> minimum_control{};
    std::array<int, 14> maximum_control{};
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, static_cast<int>(local_control.size()), local_control.data(),
        minimum_control.data());
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, static_cast<int>(local_control.size()), local_control.data(),
        maximum_control.data());
    if (minimum_control != maximum_control)
    {
        throw std::invalid_argument("Cellwise liquid-mass mode, optional sources, timestep validity, and linear "
                                    "solver controls must match on every rank.");
    }
    if (local_control[13] != 0)
        throw std::logic_error(
            "Species-bound liquid mass cannot run an independent mass transport; use previewSpeciesMass.");
    if (local_control[0] != static_cast<int>(LiquidVolumeMode::CellMassInventory))
    {
        throw std::logic_error("previewCellwiseAdvance requires cellMassInventory mode.");
    }
    if (local_control[1] == 0)
    {
        throw std::logic_error("cellMassInventory requires error depletion policy because source-side phase "
                               "acceptance cannot be conservatively clamped here.");
    }
    if (local_control[4] == 0 || linear_options.backend == LinearSolverBackend::Cg ||
        linear_options.preconditioner == LinearPreconditioner::DIC)
    {
        throw std::invalid_argument("Cellwise liquid-mass advance requires a positive finite timestep and "
                                    "nonsymmetric-compatible linear solver controls.");
    }
    // Enum values and numeric validity already agree across ranks above.
    // Share backend validation so newly supported transport policies work
    // here without maintaining a second list of enum limits.
    BelosLinearSolver<Pack>::validate_options(linear_options);
    const std::array<scalar_type, 2> local_scalar_control{
        time_step, static_cast<scalar_type>(linear_options.tolerance)};
    std::array<scalar_type, 2> minimum_scalar_control{};
    std::array<scalar_type, 2> maximum_scalar_control{};
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, static_cast<int>(local_scalar_control.size()),
        local_scalar_control.data(), minimum_scalar_control.data());
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, static_cast<int>(local_scalar_control.size()),
        local_scalar_control.data(), maximum_scalar_control.data());
    if (minimum_scalar_control != maximum_scalar_control)
    {
        throw std::invalid_argument(
            "Cellwise liquid-mass timestep and linear tolerance must match exactly on every rank.");
    }
    MassBalance<Pack, MeshType>::validate_cellwise_inputs(*d_mesh, time_step, liquid_face_flux, d_cell_mass_inventory,
        evaporation_mass_rate, condensation_mass_rate, ale);

    // Invalidate every older cellwise token before changing shared trial
    // storage, including when the following assembly or solve fails.
    d_cellwise_trial_nonce = invalidatedCounter(d_cellwise_trial_nonce, d_cellwise_trial_nonce, "cellwise trial nonce");
    d_trial_cell_mass_inventory.owned_data().update(scalar_type{1}, d_cell_mass_inventory.owned_data(), scalar_type{});
    d_trial_cell_mass_inventory.sync_ghosts();

    auto zero_neumann = [](int, size_t) { return BoundaryCondition{BoundaryConditionType::Neumann, scalar_type{}}; };
    auto zero_boundary_value = [](int, size_t) -> scalar_type { return scalar_type{}; };
    auto phase_change_source = [&](local_ordinal_type cell) -> scalar_type
    {
        const auto evaporation = evaporation_mass_rate == nullptr ? scalar_type{} : evaporation_mass_rate->value(cell);
        const auto condensation =
            condensation_mass_rate == nullptr ? scalar_type{} : condensation_mass_rate->value(cell);
        return condensation - evaporation;
    };
    typename FVM::TransportSystemFactory<Pack, mesh_type>::WeightedScalarContext context{
        .cached_matrix = d_transport_matrix};
    context.ale = ale;
    auto system = FVM::TransportSystemFactory<Pack, mesh_type>::assemble(
        typename FVM::TransportSystemFactory<Pack, mesh_type>::WeightedScalarTerms{
            .history = {d_cell_mass_inventory, time_step},
            .face_fluxes = liquid_face_flux,
            .coefficients = {d_unit_transport_weight, d_unit_transport_weight, d_zero_diffusivity},
            .sources = {.source = phase_change_source}},
        typename FVM::TransportSystemFactory<Pack, mesh_type>::WeightedScalarBoundary{
            .condition = zero_neumann, .value = zero_boundary_value},
        typename FVM::TransportSystemFactory<Pack, mesh_type>::WeightedScalarOptions{
            .correction = {FVM::NonOrthogonalTreatment::Explicit, nullptr}},
        context);
    d_transport_matrix = system.matrix;
    auto transport_linear_options = linear_options;
    // The cached graph is refilled with new transient/flux/source values;
    // a preconditioner prepared for its previous numeric values is stale.
    transport_linear_options.reuse_preconditioner = false;
    auto statistics = d_transport_solver.solve_with_statistics(
        system.matrix, *system.rhs, d_trial_cell_mass_inventory.owned_data(), transport_linear_options);
    const int local_solve_failure = statistics.converged ? 0 : 1;
    int any_solve_failure = 0;
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_solve_failure, &any_solve_failure);
    if (any_solve_failure != 0)
    {
        throw std::runtime_error("Cellwise liquid-mass transport solve did not converge on every rank.");
    }
    // Refine the same conservative equation before publishing a trial. A
    // per-step error below the physical gate can otherwise accumulate until
    // the fixed initial-mass gate fails over many weakly heated substeps.
    using Balance = MassBalance<Pack, MeshType>;
    const auto measure_trial = [&]
    {
        return Balance::measure_cellwise_trial(*d_mesh, time_step, d_cell_mass_inventory, d_trial_cell_mass_inventory,
            d_pure_liquid_density, evaporation_mass_rate, condensation_mass_rate, ale);
    };
    auto global_totals = measure_trial();
    if (std::abs(Balance::mass_defect(global_totals)) > Balance::roundoff_tolerance(global_totals))
    {
        typename Pack::vector_type residual(system.rhs->getMap(), false);
        typename Pack::vector_type correction(d_mesh->owned_cell_map(), false);
        const auto form_residual = [&]
        {
            residual.update(scalar_type{1}, *system.rhs, scalar_type{});
            system.matrix->apply(
                d_trial_cell_mass_inventory.owned_data(), residual, Teuchos::NO_TRANS, scalar_type{-1}, scalar_type{1});
        };
        auto refinement_options = transport_linear_options;
        refinement_options.reuse_preconditioner = true;
        constexpr int maximum_mass_refinements = 2;
        for (int refinement = 0;
            refinement < maximum_mass_refinements &&
            std::abs(Balance::mass_defect(global_totals)) > Balance::roundoff_tolerance(global_totals);
            ++refinement)
        {
            form_residual();
            const auto refined = d_transport_solver.solve_from_zero_with_statistics(
                system.matrix, residual, correction, refinement_options);
            statistics.iterations += refined.iterations;
            const int local_refinement_failure = refined.converged ? 0 : 1;
            int any_refinement_failure = 0;
            Teuchos::reduceAll(
                *communicator, Teuchos::REDUCE_MAX, 1, &local_refinement_failure, &any_refinement_failure);
            if (any_refinement_failure != 0)
                throw std::runtime_error("Cellwise liquid-mass residual correction did not converge.");
            d_trial_cell_mass_inventory.owned_data().update(scalar_type{1}, correction, scalar_type{1});
            global_totals = measure_trial();
        }
        // Report the final residual of the original equation, not the much
        // smaller correction RHS. Iterations include all bounded corrections.
        form_residual();
        const auto residual_norm = static_cast<real_t>(residual.norm2());
        statistics.achieved_tolerance =
            statistics.rhs_norm > real_t{} ? residual_norm / statistics.rhs_norm : residual_norm;
        statistics.converged = std::isfinite(statistics.achieved_tolerance) &&
                               statistics.achieved_tolerance <= transport_linear_options.tolerance;
        if (!statistics.converged)
            throw std::runtime_error(
                "Cellwise liquid-mass residual correction failed the original equation tolerance.");
    }
    Balance::require_refined_mass_closure(global_totals, statistics.achieved_tolerance);

    auto preview = Balance::preview_cellwise_balance(d_diagnostics, global_totals, statistics.achieved_tolerance);
    // Publish overlap values only after refinement and both unchanged physical
    // gates pass; accepted inventory remains untouched until commitPhaseChange.
    d_trial_cell_mass_inventory.sync_ghosts();
    auto result = PhaseChangePreview(
        this, d_phase_change_generation, std::move(preview), true, d_cellwise_trial_nonce, statistics);
    result.d_geometry_epoch = mesh_geometry_epoch(*d_mesh);
    if (ale != nullptr)
        result.d_ale = *ale;
    return result;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto LiquidMassInventory<Pack, MeshType>::refresh_cellwise_density_impl(const PhaseChangePreview& preview,
    const std::function<scalar_type(local_ordinal_type)>& density) -> PhaseChangePreview
{
    // Validate before updating density: arbitrary stale previews are never
    // revived, even though a successful density refresh invalidates this one.
    static_cast<void>(trialCellMassInventory(preview));
    if (preview.d_from_species)
    {
        auto [densities, volume] = MassBalance<Pack, MeshType>::recover_species_trial_volume(
            *d_mesh, d_trial_cell_mass_inventory, density, preview.d_ale ? &*preview.d_ale : nullptr);
        const auto nonce = invalidatedCounter(d_cellwise_trial_nonce, d_cellwise_trial_nonce, "cellwise trial nonce");
        auto result = preview;
        result.d_trial_nonce = nonce;
        result.d_species_density = std::move(densities);
        result.d_transport_statistics.reset();
        result.d_diagnostics.liquid_volume = volume;
        result.d_diagnostics.mass_weighted_specific_volume =
            result.d_diagnostics.total_mass > 0.0 ? volume / result.d_diagnostics.total_mass : 0.0;
        updateMassBalance(result.d_diagnostics);
        d_cellwise_trial_nonce = nonce;
        return result;
    }
    const auto nonce = invalidatedCounter(d_cellwise_trial_nonce, d_cellwise_trial_nonce, "cellwise trial nonce");
    d_cellwise_trial_nonce = nonce;
    update_pure_liquid_density_impl(density);

    const auto volume = MassBalance<Pack, MeshType>::recover_cellwise_trial_volume(
        *d_mesh, d_trial_cell_mass_inventory, d_pure_liquid_density, preview.d_ale ? &*preview.d_ale : nullptr);
    auto result = preview;
    result.d_generation = d_phase_change_generation;
    result.d_trial_nonce = nonce;
    result.d_transport_statistics.reset();
    result.d_diagnostics.liquid_volume = volume;
    result.d_diagnostics.mass_weighted_specific_volume =
        result.d_diagnostics.total_mass > scalar_type{} ? volume / result.d_diagnostics.total_mass : scalar_type{};
    updateMassBalance(result.d_diagnostics);
    return result;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void LiquidMassInventory<Pack, MeshType>::commitPhaseChange(const PhaseChangePreview& preview)
{
    const auto cellwise_mode = d_options.mode == LiquidVolumeMode::CellMassInventory;
    const int local_invalid =
        preview.d_owner != this || preview.d_generation != d_phase_change_generation ||
                preview.d_cellwise != cellwise_mode || preview.d_from_species != d_species_bound ||
                (cellwise_mode && preview.d_geometry_epoch != mesh_geometry_epoch(*d_mesh)) ||
                (preview.d_from_species && preview.d_species_density.size() != d_mesh->num_owned_cells()) ||
                (cellwise_mode && preview.d_trial_nonce != d_cellwise_trial_nonce)
            ? 1
            : 0;
    MassBalance<Pack, MeshType>::validate_preview(*d_mesh, preview.d_ale ? &*preview.d_ale : nullptr, local_invalid,
        "Liquid inventory commit ALE selection must agree on every rank.",
        "LiquidMassInventory phase-change preview is stale, foreign, or inconsistent across ranks.");
    const auto next_generation =
        invalidatedCounter(d_phase_change_generation, d_phase_change_generation, "phase-change generation");
    if (cellwise_mode)
    {
        d_cell_mass_inventory.owned_data().update(
            scalar_type{1}, d_trial_cell_mass_inventory.owned_data(), scalar_type{});
        d_cell_mass_inventory.sync_ghosts();
    }
    if (preview.d_from_species)
    {
        for (std::size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
            d_pure_liquid_density.set_owned_value(
                static_cast<local_ordinal_type>(owned), preview.d_species_density[owned]);
        d_pure_liquid_density.sync_ghosts();
        d_density_scratch = preview.d_species_density;
        d_species_change_sum = preview.d_species_change_sum;
        d_species_outflow_sum = preview.d_species_outflow_sum;
    }
    d_diagnostics = preview.d_diagnostics;
    if (!cellwise_mode)
    {
        updateGlobalCellMassField();
    }
    d_phase_change_generation = next_generation;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto LiquidMassInventory<Pack, MeshType>::trialCellMassInventory(const PhaseChangePreview& preview) const
    -> const field_type&
{
    const auto cellwise_mode = d_options.mode == LiquidVolumeMode::CellMassInventory;
    const int local_invalid =
        !d_initialized || preview.d_owner != this || preview.d_generation != d_phase_change_generation ||
                !preview.d_cellwise || !cellwise_mode || preview.d_trial_nonce != d_cellwise_trial_nonce ||
                preview.d_from_species != d_species_bound || preview.d_geometry_epoch != mesh_geometry_epoch(*d_mesh)
            ? 1
            : 0;
    MassBalance<Pack, MeshType>::validate_preview(*d_mesh, preview.d_ale ? &*preview.d_ale : nullptr, local_invalid,
        "Liquid inventory trial ALE selection must agree on every rank.",
        "LiquidMassInventory trial field preview is stale, foreign, non-cellwise, or inconsistent across ranks.");
    return d_trial_cell_mass_inventory;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto LiquidMassInventory<Pack, MeshType>::snapshot() const -> StateSnapshot
{
    StateSnapshot result;
    result.d_owner = this;
    result.d_pure_density.resize(d_mesh->num_owned_cells());
    result.d_cell_mass.resize(d_mesh->num_owned_cells());
    result.d_trial_cell_mass.resize(d_mesh->num_owned_cells());
    {
        const auto density = d_pure_liquid_density.owned_read_view();
        const auto mass = d_cell_mass_inventory.owned_read_view();
        const auto trial_mass = d_trial_cell_mass_inventory.owned_read_view();
        for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
        {
            result.d_pure_density[owned] = density(owned, 0);
            result.d_cell_mass[owned] = mass(owned, 0);
            result.d_trial_cell_mass[owned] = trial_mass(owned, 0);
        }
    }
    result.d_diagnostics = d_diagnostics;
    result.d_phase_change_generation = d_phase_change_generation;
    result.d_cellwise_trial_nonce = d_cellwise_trial_nonce;
    result.d_initialized = d_initialized;
    result.d_species_bound = d_species_bound;
    result.d_species_change_sum = d_species_change_sum;
    result.d_species_outflow_sum = d_species_outflow_sum;
    return result;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void LiquidMassInventory<Pack, MeshType>::restore(const StateSnapshot& snapshot)
{
    const int local_invalid = snapshot.d_owner != this || snapshot.d_pure_density.size() != d_mesh->num_owned_cells() ||
                              snapshot.d_cell_mass.size() != d_mesh->num_owned_cells() ||
                              snapshot.d_trial_cell_mass.size() != d_mesh->num_owned_cells();
    int any_invalid = 0;
    Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_invalid, &any_invalid);
    if (any_invalid != 0)
    {
        throw std::invalid_argument("LiquidMassInventory snapshot is foreign or has incompatible storage.");
    }
    const auto next_phase_change_generation =
        invalidatedCounter(d_phase_change_generation, snapshot.d_phase_change_generation, "phase-change generation");
    const auto next_cellwise_trial_nonce =
        invalidatedCounter(d_cellwise_trial_nonce, snapshot.d_cellwise_trial_nonce, "cellwise trial nonce");
    {
        auto density = d_pure_liquid_density.owned_write_view();
        auto mass = d_cell_mass_inventory.owned_write_view();
        auto trial_mass = d_trial_cell_mass_inventory.owned_write_view();
        for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
        {
            density(owned, 0) = snapshot.d_pure_density[owned];
            mass(owned, 0) = snapshot.d_cell_mass[owned];
            trial_mass(owned, 0) = snapshot.d_trial_cell_mass[owned];
        }
    }
    d_pure_liquid_density.sync_ghosts();
    d_cell_mass_inventory.sync_ghosts();
    d_trial_cell_mass_inventory.sync_ghosts();
    d_diagnostics = snapshot.d_diagnostics;
    d_phase_change_generation = next_phase_change_generation;
    d_cellwise_trial_nonce = next_cellwise_trial_nonce;
    d_initialized = snapshot.d_initialized;
    d_species_bound = snapshot.d_species_bound;
    d_species_change_sum = snapshot.d_species_change_sum;
    d_species_outflow_sum = snapshot.d_species_outflow_sum;
    invalidateGeometry();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void LiquidMassInventory<Pack, MeshType>::updateVolumeFromStoredDensity()
{
    MassBalance<Pack, MeshType>::update_volume_from_density(
        *d_mesh, d_options, d_cell_mass_inventory, d_pure_liquid_density, d_reference_mass_fraction, d_diagnostics);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void LiquidMassInventory<Pack, MeshType>::updateMassBalance(diagnostics_type& diagnostics)
{
    MassBalance<Pack, MeshType>::update_mass_balance(diagnostics);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void LiquidMassInventory<Pack, MeshType>::initialize_impl(
    scalar_type initial_liquid_volume, const std::function<scalar_type(local_ordinal_type)>& pure_liquid_density)
{
    const int local_initialized = d_initialized ? 1 : 0;
    int minimum_initialized = 0;
    int maximum_initialized = 0;
    const auto communicator = d_mesh->owned_cell_map()->getComm();
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, 1, &local_initialized, &minimum_initialized);
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_initialized, &maximum_initialized);
    if (minimum_initialized != maximum_initialized)
    {
        throw std::logic_error("LiquidMassInventory initialized state must match on every rank.");
    }
    if (maximum_initialized != 0)
    {
        throw std::logic_error("LiquidMassInventory is already initialized.");
    }
    const auto next_phase_change_generation =
        invalidatedCounter(d_phase_change_generation, d_phase_change_generation, "phase-change generation");
    const auto next_cellwise_trial_nonce =
        invalidatedCounter(d_cellwise_trial_nonce, d_cellwise_trial_nonce, "cellwise trial nonce");

    MassBalance<Pack, MeshType>::initialize_reference_inventory(*d_mesh, d_options, initial_liquid_volume,
        pure_liquid_density, d_cell_mass_inventory, d_trial_cell_mass_inventory, d_pure_liquid_density,
        d_density_scratch, d_reference_mass_fraction, d_diagnostics);
    d_initialized = true;
    d_phase_change_generation = next_phase_change_generation;
    d_cellwise_trial_nonce = next_cellwise_trial_nonce;
    updateVolumeFromStoredDensity();
    updateMassBalance();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void LiquidMassInventory<Pack, MeshType>::update_pure_liquid_density_impl(
    const std::function<scalar_type(local_ordinal_type)>& pure_liquid_density)
{
    collective_detail::require_uniform_value(
        *d_mesh, static_cast<int>(d_species_bound), "Liquid species follower ownership");
    if (d_species_bound)
        throw std::logic_error("Species-bound liquid EOS density is committed only with its species preview.");
    requireInitialized();
    const bool any_changed = MassBalance<Pack, MeshType>::refresh_density(
        *d_mesh, pure_liquid_density, d_pure_liquid_density, d_density_scratch);
    updateVolumeFromStoredDensity();
    if (any_changed)
    {
        // A preview contains a liquid volume evaluated with the density
        // accepted at its creation.  Changing that density is an accepted
        // state mutation and must make every older preview uncommittable.
        d_phase_change_generation =
            invalidatedCounter(d_phase_change_generation, d_phase_change_generation, "phase-change generation");
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto LiquidMassInventory<Pack, MeshType>::globalSum(scalar_type local_value) const -> scalar_type
{
    return MassBalance<Pack, MeshType>::global_sum(*d_mesh, local_value);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void LiquidMassInventory<Pack, MeshType>::requireCollectivelyValidDensity(int local_invalid) const
{
    MassBalance<Pack, MeshType>::require_valid_density(*d_mesh, local_invalid);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void LiquidMassInventory<Pack, MeshType>::requireReplicated(scalar_type value, std::string_view quantity) const
{
    MassBalance<Pack, MeshType>::require_replicated(*d_mesh, value, quantity);
}

} // namespace SimpleFluid
