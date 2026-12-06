/**
 * @file LiquidMassBalance.tcc
 * @brief Physical mass and volume accounting for the liquid inventory provider.
 */
#pragma once

#include "FVM/ALEControlVolumeState.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/LiquidMassBalance.hh"
#include "equations/PlanarFreeSurfaceClosure.hh"
#include "fields/MeshFieldTraits.hh"
#include "geometry/MeshConcepts.hh"
#include "utils/CompensatedSum.hh"
#include "utils/details/Binary64Arithmetic.hh"
#include "utils/export_helper.hh"

#include <Teuchos_CommHelpers.hpp>

#include <array>
#include <cmath>
#include <functional>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace SimpleFluid::liquid_mass_detail
{

// These diagnostics reach an established collective validity check even
// when one rank has an unrepresentable local extensive product.
inline void add_inventory_product(
    detail::binary64::Sum& sum, std::initializer_list<double> factors, double divisor = 1.)
{
    try
    {
        sum.append(detail::binary64::product_terms(factors, divisor, std::numeric_limits<double>::infinity()));
    }
    catch (const std::invalid_argument&)
    {
        sum += std::numeric_limits<double>::quiet_NaN();
    }
}

// Physical evaluations and collective checks use supplied mesh, fields, and
// budgets. The inventory driver retains the solver, token ownership and
// publication of accepted state.
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType> struct SIMPLEFLUID_EQUATIONS_LOCAL LiquidMassBalance
{
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using mesh_type = MeshType;
    using field_type = typename MeshFieldTraits<Pack, mesh_type>::scalar_cell_type;
    using face_flux_field_type = typename MeshFieldTraits<Pack, mesh_type>::scalar_face_type;
    using diagnostics_type = LiquidMassInventoryDiagnostics<scalar_type>;

    struct SpeciesInitialInventory
    {
        std::vector<scalar_type> masses;
        std::vector<scalar_type> densities;
        std::vector<scalar_type> fractions;
        scalar_type mass;
        scalar_type volume;
    };

    static SpeciesInitialInventory measure_initial_species(const mesh_type& mesh,
        const LiquidMassInventoryOptions& options, bool initialized, const field_type& mass_density,
        const field_type& pure_density)
    {
        const auto comm = mesh.owned_cell_map()->getComm();
        collective_detail::require_uniform_value(
            mesh, static_cast<int>(initialized), "Liquid follower initialization state");
        collective_detail::require_uniform_value(mesh, static_cast<int>(options.mode), "Liquid follower mode");
        collective_detail::require_uniform_value(
            mesh, static_cast<int>(options.depletion_policy), "Liquid follower depletion policy");
        collective_detail::require_uniform_value(mesh, static_cast<int>(options.initial_liquid_mass.has_value()),
            "Liquid follower configured initial mass selection");
        collective_detail::collective_local_validation(mesh, "Liquid species follower initialization",
            [&]
            {
                if (initialized || options.mode != LiquidVolumeMode::CellMassInventory ||
                    options.depletion_policy != FreeSurfaceRangePolicy::Error)
                    throw std::logic_error(
                        "Species liquid mass binds only an uninitialized cellMassInventory/error reporter.");
                if (&mass_density.mesh() != &mesh || &pure_density.mesh() != &mesh ||
                    (options.initial_liquid_mass &&
                        (!std::isfinite(*options.initial_liquid_mass) || *options.initial_liquid_mass < scalar_type{})))
                    throw std::invalid_argument(
                        "Species liquid mass initialization has foreign fields or invalid configured mass.");
            });
        if (options.initial_liquid_mass)
            require_replicated(mesh, *options.initial_liquid_mass, "configured initial mass");
        const auto count = mesh.num_owned_cells();
        std::vector<scalar_type> masses(count), densities(count), fractions(count);
        std::array<detail::binary64::Sum, 2> accumulated;
        collective_detail::collective_local_validation(mesh, "Liquid species initial physical fields",
            [&]
            {
                for (std::size_t owned = 0; owned < count; ++owned)
                {
                    const auto cell = static_cast<local_ordinal_type>(owned);
                    const auto volume = mesh.cell_volume(cell);
                    masses[owned] = mass_density.value(cell);
                    densities[owned] = pure_density.value(cell);
                    if (!std::isfinite(volume) || volume <= 0.0 || !std::isfinite(masses[owned]) ||
                        masses[owned] < 0.0 || !std::isfinite(densities[owned]) || densities[owned] < 0.0 ||
                        (masses[owned] > 0.0 && densities[owned] <= 0.0))
                        throw std::invalid_argument(
                            "Occupied species liquid needs positive EOS density; empty liquid may have zero density.");
                    add_inventory_product(accumulated[0], {masses[owned], volume});
                    if (masses[owned] > 0.0)
                        add_inventory_product(accumulated[1], {masses[owned], volume}, densities[owned]);
                }
                for (const auto& sum : accumulated)
                {
                    const auto value = static_cast<scalar_type>(sum.value());
                    if (!std::isfinite(value) || (sum.value() != 0. && value == 0.0))
                        throw std::invalid_argument("Species liquid initial mass/volume cannot be represented.");
                }
            });
        const std::array<scalar_type, 2> local{
            static_cast<scalar_type>(accumulated[0].value()), static_cast<scalar_type>(accumulated[1].value())};
        std::array<scalar_type, 2> global{};
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_SUM, 2, local.data(), global.data());
        if (!std::isfinite(global[0]) || !std::isfinite(global[1]))
            throw std::invalid_argument("Species liquid initial global mass/volume overflow.");
        if (options.initial_liquid_mass &&
            std::abs(*options.initial_liquid_mass - global[0]) >
                species_mass_closure_tolerance(std::max(std::abs(*options.initial_liquid_mass), global[0])))
            throw std::invalid_argument(
                "Configured initial liquid mass disagrees with authoritative chemical species mass.");
        return {std::move(masses), std::move(densities), std::move(fractions), global[0], global[1]};
    }

    struct SpeciesTrialInventory
    {
        std::vector<scalar_type> masses;
        std::vector<scalar_type> densities;
        diagnostics_type diagnostics;
        detail::CompensatedSum<long double> changes, outflow;
    };

    static SpeciesTrialInventory measure_trial_species(const mesh_type& mesh, const LiquidMassInventoryOptions& options,
        bool initialized, bool species_bound, const field_type& accepted_mass_density,
        const diagnostics_type& accepted_diagnostics, detail::CompensatedSum<long double> accepted_changes,
        detail::CompensatedSum<long double> accepted_outflow, const field_type& mass_density,
        const field_type& pure_density, scalar_type global_mass_change, scalar_type global_boundary_outflow,
        const FVM::ALEControlVolumeState* ale)
    {
        const auto communicator = mesh.owned_cell_map()->getComm();
        const std::array<int, 3> local_flags{
            static_cast<int>(initialized), static_cast<int>(species_bound), static_cast<int>(ale != nullptr)};
        std::array<int, 3> minimum_flags{}, maximum_flags{};
        Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, static_cast<int>(local_flags.size()), local_flags.data(),
            minimum_flags.data());
        Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, static_cast<int>(local_flags.size()), local_flags.data(),
            maximum_flags.data());
        if (minimum_flags[0] != maximum_flags[0])
            throw std::invalid_argument("Liquid follower initialized state must agree on every rank.");
        if (minimum_flags[1] != maximum_flags[1])
            throw std::invalid_argument("Liquid follower ownership must agree on every rank.");
        if (minimum_flags[2] != maximum_flags[2])
            throw std::invalid_argument("Liquid follower ALE selection must agree on every rank.");
        collective_detail::collective_local_validation(mesh, "Liquid species follower inputs",
            [&]
            {
                if (!initialized || !species_bound || options.mode != LiquidVolumeMode::CellMassInventory ||
                    options.depletion_policy != FreeSurfaceRangePolicy::Error)
                    throw std::logic_error(
                        "Species mass preview requires an initialized species-bound cellwise/error reporter.");
                if (&mass_density.mesh() != &mesh || &pure_density.mesh() != &mesh ||
                    !std::isfinite(global_mass_change) || !std::isfinite(global_boundary_outflow) ||
                    global_boundary_outflow < 0.0)
                    throw std::invalid_argument("Species liquid follower budgets/fields are invalid.");
            });
        const std::array<scalar_type, 2> local_budgets{global_mass_change, global_boundary_outflow};
        std::array<scalar_type, 2> minimum_budgets{}, maximum_budgets{};
        Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, static_cast<int>(local_budgets.size()),
            local_budgets.data(), minimum_budgets.data());
        Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, static_cast<int>(local_budgets.size()),
            local_budgets.data(), maximum_budgets.data());
        if (minimum_budgets[0] != maximum_budgets[0])
            throw std::invalid_argument("LiquidMassInventory species mass change must match on every rank.");
        if (minimum_budgets[1] != maximum_budgets[1])
            throw std::invalid_argument("LiquidMassInventory species physical outflow must match on every rank.");
        if (ale)
            ale->validate(mesh);
        const auto count = mesh.num_owned_cells();
        std::vector<scalar_type> masses(count), densities(count);
        std::array<detail::binary64::Sum, 3> accumulated;
        collective_detail::collective_local_validation(mesh, "Liquid species follower physical fields",
            [&]
            {
                for (std::size_t owned = 0; owned < count; ++owned)
                {
                    const auto cell = static_cast<local_ordinal_type>(owned);
                    const auto newVolume = ale ? ale->new_cell_volumes()[owned] : mesh.cell_volume(cell);
                    const auto oldVolume = ale ? ale->old_cell_volumes()[owned] : newVolume;
                    const auto accepted = accepted_mass_density.value(cell);
                    masses[owned] = mass_density.value(cell);
                    densities[owned] = pure_density.value(cell);
                    if (!std::isfinite(newVolume) || newVolume <= 0.0 || !std::isfinite(oldVolume) ||
                        oldVolume <= 0.0 || !std::isfinite(accepted) || accepted < 0.0 ||
                        !std::isfinite(masses[owned]) || masses[owned] < 0.0 || !std::isfinite(densities[owned]) ||
                        densities[owned] < 0.0 || (masses[owned] > 0.0 && densities[owned] <= 0.0))
                        throw std::invalid_argument(
                            "Species liquid follower has invalid mass, EOS density or control volumes.");
                    add_inventory_product(accumulated[0], {accepted, oldVolume});
                    add_inventory_product(accumulated[1], {masses[owned], newVolume});
                    if (masses[owned] > 0.0)
                        add_inventory_product(accumulated[2], {masses[owned], newVolume}, densities[owned]);
                }
                for (const auto& sum : accumulated)
                {
                    const auto value = static_cast<scalar_type>(sum.value());
                    if (!std::isfinite(value) || (sum.value() != 0. && value == 0.0))
                        throw std::invalid_argument("Species follower mass/volume cannot be represented.");
                }
            });
        const std::array<scalar_type, 3> local{static_cast<scalar_type>(accumulated[0].value()),
            static_cast<scalar_type>(accumulated[1].value()), static_cast<scalar_type>(accumulated[2].value())};
        std::array<scalar_type, 3> global{};
        Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 3, local.data(), global.data());
        for (const auto value : global)
            if (!std::isfinite(value) || value < 0.0)
                throw std::invalid_argument("Species follower global mass/volume is invalid.");
        const auto oldScale = std::max(global[0], accepted_diagnostics.total_mass);
        if (std::abs(global[0] - accepted_diagnostics.total_mass) > species_mass_closure_tolerance(oldScale))
            throw std::logic_error("Accepted liquid species mass disagrees with its old-volume inventory; an ALE "
                                   "descriptor is required after volume motion.");
        detail::binary64::Sum residual;
        residual += global[0];
        residual += global_mass_change;
        residual += -global_boundary_outflow;
        residual += -global[1];
        const auto scale = std::max(global[0] + std::abs(global_mass_change) + global_boundary_outflow, global[1]);
        if (!std::isfinite(scale) || std::abs(residual.value()) > species_mass_closure_tolerance(scale))
            throw std::logic_error(
                "Authoritative liquid species mass does not close its signed source and physical outflow budgets.");
        auto diagnostics = accepted_diagnostics;
        auto changes = accepted_changes, outflow = accepted_outflow;
        diagnostics.cumulative_species_mass_change =
            static_cast<scalar_type>(detail::binary64::add_to_storage_sum(changes, global_mass_change));
        diagnostics.cumulative_species_outflow =
            static_cast<scalar_type>(detail::binary64::add_to_storage_sum(outflow, global_boundary_outflow));
        diagnostics.species_step_mass_change = global_mass_change;
        diagnostics.species_step_outflow = global_boundary_outflow;
        diagnostics.total_mass = global[1];
        diagnostics.liquid_volume = global[2];
        diagnostics.mass_weighted_specific_volume = global[1] > 0.0 ? global[2] / global[1] : 0.0;
        diagnostics.step_mass_balance_residual = static_cast<scalar_type>(residual.value());
        diagnostics.normalized_step_mass_balance_residual =
            scale > 0.0 ? diagnostics.step_mass_balance_residual / scale : 0.0;
        update_mass_balance(diagnostics);
        const auto cumulativeScale = std::max({std::abs(diagnostics.initial_mass), std::abs(diagnostics.total_mass),
            std::abs(diagnostics.cumulative_species_mass_change), diagnostics.cumulative_species_outflow,
            diagnostics.cumulative_evaporated_mass, diagnostics.cumulative_condensed_mass});
        if (!std::isfinite(diagnostics.mass_balance_residual) ||
            std::abs(diagnostics.mass_balance_residual) > species_mass_closure_tolerance(cumulativeScale))
            throw std::logic_error(
                "Cumulative authoritative species liquid mass exceeds its actual-scale closure tolerance.");
        return {std::move(masses), std::move(densities), diagnostics, changes, outflow};
    }

    static diagnostics_type preview_phase_change(const mesh_type& mesh, const LiquidMassInventoryOptions& options,
        const diagnostics_type& diagnostics, std::size_t generation, scalar_type evaporated_mass,
        scalar_type condensed_mass)
    {
        const int local_invalid = !std::isfinite(evaporated_mass) || evaporated_mass < scalar_type{} ||
                                          !std::isfinite(condensed_mass) || condensed_mass < scalar_type{}
                                      ? 1
                                      : 0;
        int any_invalid = 0;
        Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_invalid, &any_invalid);
        if (any_invalid != 0)
        {
            throw std::invalid_argument("Phase-change masses must be finite and non-negative.");
        }
        require_replicated(mesh, evaporated_mass, "evaporated mass");
        require_replicated(mesh, condensed_mass, "condensed mass");
        require_replicated(mesh, static_cast<scalar_type>(generation), "phase-change generation");

        auto preview = diagnostics;
        const auto available = preview.total_mass + condensed_mass;
        auto accepted_evaporation = evaporated_mass;
        auto deficit = scalar_type{};
        if (evaporated_mass > available)
        {
            deficit = evaporated_mass - available;
            if (options.depletion_policy == FreeSurfaceRangePolicy::Error)
            {
                throw std::out_of_range("Liquid evaporation exceeds the available liquid mass.");
            }
            accepted_evaporation = available;
        }

        preview.total_mass = available - accepted_evaporation;
        preview.cumulative_evaporated_mass += accepted_evaporation;
        preview.cumulative_condensed_mass += condensed_mass;
        preview.dryout_mass_deficit += deficit;
        preview.liquid_volume = preview.total_mass * preview.mass_weighted_specific_volume;
        preview.step_mass_balance_residual =
            diagnostics.total_mass + condensed_mass - accepted_evaporation - preview.total_mass;
        preview.normalized_step_mass_balance_residual =
            preview.step_mass_balance_residual /
            std::max(scalar_type{1}, std::abs(diagnostics.total_mass) + condensed_mass);
        update_mass_balance(preview);
        return preview;
    }

    static void validate_cellwise_inputs(const mesh_type& mesh, scalar_type time_step,
        const face_flux_field_type& liquid_face_flux, const field_type& accepted_mass_density,
        const field_type* evaporation_mass_rate, const field_type* condensation_mass_rate,
        const FVM::ALEControlVolumeState* ale)
    {
        const auto communicator = mesh.owned_cell_map()->getComm();
        if (ale != nullptr)
        {
            ale->validate(mesh, static_cast<real_t>(time_step));
        }

        const int local_mesh_mismatch = &liquid_face_flux.mesh() != &mesh ||
                                        (evaporation_mass_rate != nullptr && &evaporation_mass_rate->mesh() != &mesh) ||
                                        (condensation_mass_rate != nullptr && &condensation_mass_rate->mesh() != &mesh);
        int any_mesh_mismatch = 0;
        Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_mesh_mismatch, &any_mesh_mismatch);
        if (any_mesh_mismatch != 0)
        {
            throw std::invalid_argument("Cellwise liquid-mass flux and phase-change fields must use the inventory "
                                        "mesh on every rank.");
        }

        int local_invalid_value = 0;
        int local_boundary_flux = 0;
        int local_depleted_cell = 0;
        for (const auto face_lid : liquid_face_flux.owned_face_ids())
        {
            const auto flux = liquid_face_flux.value(face_lid);
            local_invalid_value = local_invalid_value || !std::isfinite(flux);
            local_boundary_flux = local_boundary_flux || (mesh.is_boundary_face(face_lid) && flux != scalar_type{});
        }
        {
            const auto old_mass = accepted_mass_density.owned_read_view();
            const auto evaporation_values =
                evaporation_mass_rate ? evaporation_mass_rate->owned_read_view() : decltype(old_mass){};
            const auto condensation_values =
                condensation_mass_rate ? condensation_mass_rate->owned_read_view() : decltype(old_mass){};
            for (size_t owned = 0; owned < mesh.num_owned_cells(); ++owned)
            {
                const auto cell = static_cast<local_ordinal_type>(owned);
                const auto mass_density = old_mass(owned, 0);
                const auto evaporation =
                    evaporation_mass_rate == nullptr ? scalar_type{} : evaporation_values(owned, 0);
                const auto condensation =
                    condensation_mass_rate == nullptr ? scalar_type{} : condensation_values(owned, 0);
                const auto new_volume = ale == nullptr ? static_cast<scalar_type>(mesh.cell_volume(cell))
                                                       : static_cast<scalar_type>(ale->new_cell_volumes()[owned]);
                const auto old_volume =
                    ale == nullptr ? new_volume : static_cast<scalar_type>(ale->old_cell_volumes()[owned]);
                local_invalid_value =
                    local_invalid_value || !std::isfinite(mass_density) || mass_density < scalar_type{} ||
                    !std::isfinite(evaporation) || evaporation < scalar_type{} || !std::isfinite(condensation) ||
                    condensation < scalar_type{} || !std::isfinite(new_volume) || new_volume <= scalar_type{} ||
                    !std::isfinite(old_volume) || old_volume <= scalar_type{};
                local_depleted_cell =
                    local_depleted_cell ||
                    mass_density * old_volume + time_step * (condensation - evaporation) * new_volume < scalar_type{};
            }
        }
        const std::array<int, 3> local_validation{local_invalid_value, local_boundary_flux, local_depleted_cell};
        std::array<int, 3> global_validation{};
        Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, static_cast<int>(local_validation.size()),
            local_validation.data(), global_validation.data());
        if (global_validation[0] != 0)
        {
            throw std::invalid_argument("Cellwise liquid mass, phase-change rates, cell volumes, and face fluxes must "
                                        "be finite and non-negative where required.");
        }
        if (global_validation[1] != 0)
        {
            throw std::invalid_argument("cellMassInventory currently requires zero physical-boundary liquid flux; "
                                        "inlet liquid-mass composition is not configured.");
        }
        if (global_validation[2] != 0)
        {
            throw std::out_of_range("Cellwise evaporation exceeds locally available liquid mass before transport.");
        }
    }

    static std::array<scalar_type, 5> measure_cellwise_trial(const mesh_type& mesh, scalar_type time_step,
        const field_type& accepted_mass_density, const field_type& trial_mass_density,
        const field_type& pure_liquid_density, const field_type* evaporation_mass_rate,
        const field_type* condensation_mass_rate, const FVM::ALEControlVolumeState* ale)
    {
        const auto communicator = mesh.owned_cell_map()->getComm();
        detail::binary64::Sum local_mass_before{};
        detail::binary64::Sum local_evaporated{};
        detail::binary64::Sum local_condensed{};
        detail::binary64::Sum local_mass_after{};
        detail::binary64::Sum local_liquid_volume{};
        int invalid_trial_values = 0;
        {
            const auto old_mass = accepted_mass_density.owned_read_view();
            const auto trial_mass = trial_mass_density.owned_read_view();
            const auto pure_density = pure_liquid_density.owned_read_view();
            const auto evaporation_values =
                evaporation_mass_rate ? evaporation_mass_rate->owned_read_view() : decltype(old_mass){};
            const auto condensation_values =
                condensation_mass_rate ? condensation_mass_rate->owned_read_view() : decltype(old_mass){};
            for (size_t owned = 0; owned < mesh.num_owned_cells(); ++owned)
            {
                const auto cell = static_cast<local_ordinal_type>(owned);
                const auto new_volume = ale == nullptr ? static_cast<scalar_type>(mesh.cell_volume(cell))
                                                       : static_cast<scalar_type>(ale->new_cell_volumes()[owned]);
                const auto old_volume =
                    ale == nullptr ? new_volume : static_cast<scalar_type>(ale->old_cell_volumes()[owned]);
                const auto mass_before = old_mass(owned, 0);
                const auto mass_after = trial_mass(owned, 0);
                const auto density = pure_density(owned, 0);
                const auto evaporation =
                    evaporation_mass_rate == nullptr ? scalar_type{} : evaporation_values(owned, 0);
                const auto condensation =
                    condensation_mass_rate == nullptr ? scalar_type{} : condensation_values(owned, 0);
                invalid_trial_values = invalid_trial_values || !std::isfinite(mass_after) ||
                                       mass_after < scalar_type{} || !std::isfinite(density) ||
                                       density <= scalar_type{};
                add_inventory_product(local_mass_before, {mass_before, old_volume});
                add_inventory_product(local_evaporated, {evaporation, new_volume, time_step});
                add_inventory_product(local_condensed, {condensation, new_volume, time_step});
                add_inventory_product(local_mass_after, {mass_after, new_volume});
                add_inventory_product(local_liquid_volume, {mass_after, new_volume}, density);
            }
        }
        int any_invalid_trial = 0;
        Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &invalid_trial_values, &any_invalid_trial);
        if (any_invalid_trial != 0)
        {
            throw std::runtime_error("Cellwise liquid-mass transport produced a non-finite or negative inventory.");
        }
        const std::array<scalar_type, 5> local_totals{static_cast<scalar_type>(local_mass_before.value()),
            static_cast<scalar_type>(local_evaporated.value()), static_cast<scalar_type>(local_condensed.value()),
            static_cast<scalar_type>(local_mass_after.value()), static_cast<scalar_type>(local_liquid_volume.value())};
        std::array<scalar_type, 5> global_totals{};
        Teuchos::reduceAll(*communicator, Teuchos::REDUCE_SUM, static_cast<int>(local_totals.size()),
            local_totals.data(), global_totals.data());
        for (const auto value : global_totals)
        {
            if (!std::isfinite(value) || value < scalar_type{})
            {
                throw std::runtime_error("Cellwise liquid-mass global reduction is invalid.");
            }
        }
        return global_totals;
    }

    static scalar_type mass_defect(const std::array<scalar_type, 5>& totals)
    {
        detail::binary64::Sum difference;
        difference += totals[0];
        difference += totals[2];
        difference += -totals[1];
        difference += -totals[3];
        return static_cast<scalar_type>(difference.value());
    }

    static scalar_type roundoff_tolerance(const std::array<scalar_type, 5>& totals)
    {
        const auto scale = std::max(totals[0] + totals[1] + totals[2], totals[3]);
        return scalar_type{64} * std::max(std::numeric_limits<scalar_type>::epsilon() * scale,
                                     std::numeric_limits<scalar_type>::denorm_min());
    }

    static void require_refined_mass_closure(const std::array<scalar_type, 5>& totals, real_t achieved_tolerance)
    {
        if (std::abs(mass_defect(totals)) > roundoff_tolerance(totals))
        {
            std::ostringstream message;
            message
                << std::scientific << std::setprecision(std::numeric_limits<scalar_type>::max_digits10)
                << "Cellwise liquid-mass transport could not resolve its balance after residual correction: residual="
                << mass_defect(totals) << " kg, roundoff=" << roundoff_tolerance(totals)
                << " kg, strict physical tolerance=" << mass_closure_tolerance(totals[0] + totals[1] + totals[2])
                << " kg, achieved linear relative residual=" << achieved_tolerance << '.';
            throw std::runtime_error(message.str());
        }
    }

    static diagnostics_type preview_cellwise_balance(
        const diagnostics_type& diagnostics, const std::array<scalar_type, 5>& global_totals, real_t achieved_tolerance)
    {
        auto preview = diagnostics;
        preview.total_mass = global_totals[3];
        preview.cumulative_evaporated_mass += global_totals[1];
        preview.cumulative_condensed_mass += global_totals[2];
        preview.liquid_volume = global_totals[4];
        preview.mass_weighted_specific_volume =
            preview.total_mass > scalar_type{} ? preview.liquid_volume / preview.total_mass : scalar_type{};
        preview.step_mass_balance_residual = mass_defect(global_totals);
        const auto step_scale = std::max(scalar_type{1}, global_totals[0] + global_totals[1] + global_totals[2]);
        preview.normalized_step_mass_balance_residual = preview.step_mass_balance_residual / step_scale;
        const auto tolerance = mass_closure_tolerance(step_scale);
        if (std::abs(preview.step_mass_balance_residual) > tolerance)
        {
            std::ostringstream message;
            message << std::scientific << std::setprecision(std::numeric_limits<scalar_type>::max_digits10)
                    << "Cellwise liquid-mass step closure exceeded its strict physical tolerance: residual="
                    << preview.step_mass_balance_residual << " kg, tolerance=" << tolerance
                    << " kg, achieved linear relative residual=" << achieved_tolerance << '.';
            throw std::runtime_error(message.str());
        }
        update_mass_balance(preview);
        return preview;
    }

    static std::pair<std::vector<scalar_type>, scalar_type> recover_species_trial_volume(const mesh_type& mesh,
        const field_type& trial_mass_density, const std::function<scalar_type(local_ordinal_type)>& density,
        const FVM::ALEControlVolumeState* ale)
    {
        std::vector<scalar_type> densities(mesh.num_owned_cells());
        detail::binary64::Sum local_volume;
        collective_detail::collective_local_validation(mesh, "Species liquid trial EOS refresh",
            [&]
            {
                for (std::size_t owned = 0; owned < densities.size(); ++owned)
                {
                    const auto cell = static_cast<local_ordinal_type>(owned);
                    const auto mass = trial_mass_density.value(cell);
                    const auto volume = ale ? ale->new_cell_volumes()[owned] : mesh.cell_volume(cell);
                    if (!std::isfinite(mass) || mass < 0.0 || !std::isfinite(volume) || volume <= 0.0)
                        throw std::invalid_argument("Species liquid EOS refresh has invalid trial mass or volume.");
                    if (mass == 0.0)
                    {
                        densities[owned] = 0.0;
                        continue;
                    }
                    densities[owned] = density(cell);
                    if (!std::isfinite(densities[owned]) || densities[owned] <= 0.0)
                        throw std::invalid_argument(
                            "Occupied liquid trial requires a finite positive supplied EOS density.");
                    add_inventory_product(local_volume, {mass, volume}, densities[owned]);
                }
                const auto value = static_cast<scalar_type>(local_volume.value());
                if (!std::isfinite(value) || (local_volume.value() != 0. && value == 0.0))
                    throw std::invalid_argument("Refreshed species liquid volume cannot be represented.");
            });
        const auto volume = global_sum(mesh, static_cast<scalar_type>(local_volume.value()));
        if (!std::isfinite(volume) || volume < 0.0)
            throw std::invalid_argument("Refreshed global species liquid volume is invalid.");
        return {std::move(densities), volume};
    }

    static scalar_type recover_cellwise_trial_volume(const mesh_type& mesh, const field_type& trial_mass_density,
        const field_type& pure_liquid_density, const FVM::ALEControlVolumeState* ale)
    {
        detail::binary64::Sum local_volume;
        int invalid = 0;
        {
            const auto mass = trial_mass_density.owned_read_view();
            const auto rho = pure_liquid_density.owned_read_view();
            for (size_t owned = 0; owned < mesh.num_owned_cells(); ++owned)
            {
                const auto volume = static_cast<scalar_type>(
                    ale ? ale->new_cell_volumes()[owned] : mesh.cell_volume(static_cast<local_ordinal_type>(owned)));
                invalid |= !std::isfinite(mass(owned, 0)) || mass(owned, 0) < scalar_type{} ||
                           !std::isfinite(rho(owned, 0)) || rho(owned, 0) <= scalar_type{} || !std::isfinite(volume) ||
                           volume <= real_t{};
                add_inventory_product(local_volume, {mass(owned, 0), volume}, rho(owned, 0));
            }
        }
        require_valid_density(mesh, invalid);
        const auto volume = global_sum(mesh, static_cast<scalar_type>(local_volume.value()));
        if (!std::isfinite(volume) || volume < scalar_type{})
            throw std::runtime_error("Cellwise density refresh produced an invalid liquid volume.");
        return volume;
    }

    static void update_volume_from_density(const mesh_type& mesh, const LiquidMassInventoryOptions& options,
        const field_type& accepted_mass_density, const field_type& pure_liquid_density,
        const std::vector<scalar_type>& reference_mass_fraction, diagnostics_type& diagnostics)
    {
        if (options.mode == LiquidVolumeMode::CellMassInventory)
        {
            detail::binary64::Sum local_liquid_volume{};
            {
                const auto mass = accepted_mass_density.owned_read_view();
                const auto pure_density_view = pure_liquid_density.owned_read_view();
                for (size_t owned = 0; owned < reference_mass_fraction.size(); ++owned)
                {
                    const auto cell = static_cast<local_ordinal_type>(owned);
                    const auto mass_density = mass(owned, 0);
                    const auto density = pure_density_view(owned, 0);
                    const auto volume = static_cast<scalar_type>(mesh.cell_volume(cell));
                    if (mass_density > scalar_type{})
                        add_inventory_product(local_liquid_volume, {mass_density, volume}, density);
                }
            }
            diagnostics.liquid_volume = global_sum(mesh, static_cast<scalar_type>(local_liquid_volume.value()));
            diagnostics.mass_weighted_specific_volume = diagnostics.total_mass > scalar_type{}
                                                            ? diagnostics.liquid_volume / diagnostics.total_mass
                                                            : scalar_type{};
            return;
        }
        detail::binary64::Sum local_specific_volume = {};
        {
            const auto pure_density_view = pure_liquid_density.owned_read_view();
            for (size_t owned = 0; owned < reference_mass_fraction.size(); ++owned)
            {
                const auto density = pure_density_view(owned, 0);
                add_inventory_product(local_specific_volume, {reference_mass_fraction[owned]}, density);
            }
        }
        diagnostics.mass_weighted_specific_volume =
            global_sum(mesh, static_cast<scalar_type>(local_specific_volume.value()));
        diagnostics.liquid_volume = diagnostics.total_mass * diagnostics.mass_weighted_specific_volume;
    }

    static void update_mass_balance(diagnostics_type& diagnostics)
    {
        const std::array values{diagnostics.initial_mass, diagnostics.total_mass, diagnostics.cumulative_condensed_mass,
            diagnostics.cumulative_evaporated_mass, diagnostics.cumulative_species_mass_change,
            diagnostics.cumulative_species_outflow};
        for (const auto value : values)
            if (!std::isfinite(value))
                throw std::logic_error("Liquid inventory cumulative mass budget is nonfinite.");
        detail::binary64::Sum balance;
        balance += diagnostics.initial_mass;
        balance += diagnostics.cumulative_condensed_mass;
        balance += -diagnostics.cumulative_evaporated_mass;
        balance += diagnostics.cumulative_species_mass_change;
        balance += -diagnostics.cumulative_species_outflow;
        balance += -diagnostics.total_mass;
        diagnostics.mass_balance_residual = static_cast<scalar_type>(balance.value());
        const auto scale = std::max(scalar_type{1},
            std::abs(diagnostics.initial_mass) + diagnostics.cumulative_condensed_mass +
                std::abs(diagnostics.cumulative_species_mass_change) + diagnostics.cumulative_species_outflow);
        diagnostics.normalized_mass_balance_residual = diagnostics.mass_balance_residual / scale;
        const auto tolerance = mass_closure_tolerance(scale);
        if (std::abs(diagnostics.mass_balance_residual) > tolerance)
        {
            std::ostringstream message;
            message << std::scientific << std::setprecision(std::numeric_limits<scalar_type>::max_digits10)
                    << "LiquidMassInventory mass closure exceeded its accepted tolerance: residual="
                    << diagnostics.mass_balance_residual << " kg, tolerance=" << tolerance
                    << " kg, initial mass=" << diagnostics.initial_mass
                    << " kg, condensed=" << diagnostics.cumulative_condensed_mass
                    << " kg, evaporated=" << diagnostics.cumulative_evaporated_mass
                    << " kg, signed species change=" << diagnostics.cumulative_species_mass_change
                    << " kg, physical species outflow=" << diagnostics.cumulative_species_outflow
                    << " kg, current mass=" << diagnostics.total_mass << " kg.";
            throw std::logic_error(message.str());
        }
    }

    static void initialize_reference_inventory(const mesh_type& mesh, const LiquidMassInventoryOptions& options,
        scalar_type initial_liquid_volume, const std::function<scalar_type(local_ordinal_type)>& pure_liquid_density,
        field_type& accepted_mass_density, field_type& trial_mass_density, field_type& pure_density,
        std::vector<scalar_type>& density_scratch, std::vector<scalar_type>& reference_mass_fraction,
        diagnostics_type& diagnostics)
    {
        const auto communicator = mesh.owned_cell_map()->getComm();
        const int local_invalid_volume =
            !std::isfinite(initial_liquid_volume) || initial_liquid_volume < scalar_type{} ? 1 : 0;
        int any_invalid_volume = 0;
        Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_invalid_volume, &any_invalid_volume);
        if (any_invalid_volume != 0)
        {
            throw std::invalid_argument("Initial liquid volume must be finite and non-negative.");
        }
        require_replicated(mesh, initial_liquid_volume, "initial liquid volume");
        const auto valid_mode =
            options.mode == LiquidVolumeMode::GlobalConstantMass || options.mode == LiquidVolumeMode::CellMassInventory;
        const int local_invalid_options =
            !valid_mode ||
                    (options.mode == LiquidVolumeMode::CellMassInventory &&
                        options.depletion_policy != FreeSurfaceRangePolicy::Error) ||
                    (options.initial_liquid_mass &&
                        (!std::isfinite(*options.initial_liquid_mass) || *options.initial_liquid_mass < scalar_type{}))
                ? 1
                : 0;
        int any_invalid_options = 0;
        Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_invalid_options, &any_invalid_options);
        if (any_invalid_options != 0)
        {
            throw std::invalid_argument("LiquidMassInventory requires a supported mode, a finite non-negative "
                                        "initial mass, and error depletion policy for cellMassInventory.");
        }
        const std::array<scalar_type, 4> local_options{static_cast<scalar_type>(options.mode),
            static_cast<scalar_type>(options.depletion_policy),
            options.initial_liquid_mass ? scalar_type{1} : scalar_type{},
            static_cast<scalar_type>(options.initial_liquid_mass.value_or(real_t{}))};
        std::array<scalar_type, 4> minimum_options{};
        std::array<scalar_type, 4> maximum_options{};
        Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, static_cast<int>(local_options.size()),
            local_options.data(), minimum_options.data());
        Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, static_cast<int>(local_options.size()),
            local_options.data(), maximum_options.data());
        if (minimum_options != maximum_options)
        {
            throw std::invalid_argument("LiquidMassInventory options must match on every rank.");
        }

        const auto count = mesh.num_owned_cells();
        density_scratch.resize(count);
        int local_invalid = 0;
        for (size_t owned = 0; owned < count; ++owned)
        {
            const auto cell = static_cast<local_ordinal_type>(owned);
            try
            {
                density_scratch[owned] = pure_liquid_density(cell);
            }
            catch (...)
            {
                local_invalid = 1;
                density_scratch[owned] = scalar_type{};
            }
            if (!std::isfinite(density_scratch[owned]) || density_scratch[owned] <= scalar_type{})
            {
                local_invalid = 1;
            }
        }
        require_valid_density(mesh, local_invalid);

        // Compensate before narrowing to the MPI scalar to avoid a spurious
        // volume source on meshes with many cells.
        detail::binary64::Sum local_reference_mass = {};
        detail::binary64::Sum local_mesh_volume = {};
        for (size_t owned = 0; owned < count; ++owned)
        {
            const auto cell = static_cast<local_ordinal_type>(owned);
            const auto cell_volume = static_cast<scalar_type>(mesh.cell_volume(cell));
            if (!std::isfinite(cell_volume) || cell_volume <= scalar_type{})
            {
                local_invalid = 1;
                continue;
            }
            add_inventory_product(local_reference_mass, {density_scratch[owned], cell_volume});
            local_mesh_volume += cell_volume;
        }
        require_valid_density(mesh, local_invalid);
        const auto reference_mass = global_sum(mesh, static_cast<scalar_type>(local_reference_mass.value()));
        const auto mesh_volume = global_sum(mesh, static_cast<scalar_type>(local_mesh_volume.value()));
        if (!(reference_mass > scalar_type{}) || !(mesh_volume > scalar_type{}))
        {
            throw std::invalid_argument("LiquidMassInventory requires positive global mesh volume and reference mass.");
        }

        reference_mass_fraction.resize(count);
        for (size_t owned = 0; owned < count; ++owned)
        {
            const auto cell = static_cast<local_ordinal_type>(owned);
            reference_mass_fraction[owned] =
                density_scratch[owned] * static_cast<scalar_type>(mesh.cell_volume(cell)) / reference_mass;
            pure_density.set_value(cell, density_scratch[owned]);
        }
        pure_density.sync_ghosts();

        diagnostics.initial_mass = options.initial_liquid_mass ? static_cast<scalar_type>(*options.initial_liquid_mass)
                                                               : initial_liquid_volume * reference_mass / mesh_volume;
        diagnostics.total_mass = diagnostics.initial_mass;
        for (size_t owned = 0; owned < count; ++owned)
        {
            const auto cell = static_cast<local_ordinal_type>(owned);
            const auto cell_volume = static_cast<scalar_type>(mesh.cell_volume(cell));
            const auto mass_density = diagnostics.initial_mass * reference_mass_fraction[owned] / cell_volume;
            accepted_mass_density.set_owned_value(cell, mass_density);
            trial_mass_density.set_owned_value(cell, mass_density);
        }
        accepted_mass_density.sync_ghosts();
        trial_mass_density.sync_ghosts();
    }

    static bool refresh_density(const mesh_type& mesh,
        const std::function<scalar_type(local_ordinal_type)>& pure_liquid_density, field_type& pure_density,
        std::vector<scalar_type>& density_scratch)
    {
        const auto count = mesh.num_owned_cells();
        if (density_scratch.size() != count)
        {
            throw std::logic_error("LiquidMassInventory mesh ownership changed after initialization.");
        }
        int local_invalid = 0;
        int local_changed = 0;
        for (size_t owned = 0; owned < count; ++owned)
        {
            const auto cell = static_cast<local_ordinal_type>(owned);
            try
            {
                density_scratch[owned] = pure_liquid_density(cell);
            }
            catch (...)
            {
                local_invalid = 1;
                density_scratch[owned] = scalar_type{};
            }
            if (!std::isfinite(density_scratch[owned]) || density_scratch[owned] <= scalar_type{})
            {
                local_invalid = 1;
            }
            else if (density_scratch[owned] != pure_density.value(cell))
            {
                local_changed = 1;
            }
        }
        require_valid_density(mesh, local_invalid);
        int any_changed = 0;
        Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_changed, &any_changed);
        for (size_t owned = 0; owned < count; ++owned)
        {
            pure_density.set_value(static_cast<local_ordinal_type>(owned), density_scratch[owned]);
        }
        pure_density.sync_ghosts();
        return any_changed != 0;
    }

    static void validate_preview(const mesh_type& mesh, const FVM::ALEControlVolumeState* ale, int local_invalid,
        const char* ale_error, const char* preview_error)
    {
        const std::array<int, 3> local_flags{ale != nullptr ? 1 : 0, ale != nullptr ? 0 : 1, local_invalid};
        std::array<int, 3> global_flags{};
        Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, static_cast<int>(local_flags.size()),
            local_flags.data(), global_flags.data());
        if (global_flags[0] != 0 && global_flags[1] != 0)
        {
            throw std::invalid_argument(ale_error);
        }
        if (global_flags[2] != 0)
        {
            throw std::logic_error(preview_error);
        }
        if (ale)
            ale->validate(mesh);
    }

    static scalar_type global_sum(const mesh_type& mesh, scalar_type local_value)
    {
        scalar_type global_value = {};
        Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_value, &global_value);
        return global_value;
    }

    static void require_valid_density(const mesh_type& mesh, int local_invalid)
    {
        int any_invalid = 0;
        Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_invalid, &any_invalid);
        if (any_invalid != 0)
        {
            throw std::invalid_argument(
                "Pure-liquid density and cell volume must be finite and positive on every rank.");
        }
    }

    static void require_replicated(const mesh_type& mesh, scalar_type value, std::string_view quantity)
    {
        scalar_type minimum = {};
        scalar_type maximum = {};
        Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MIN, 1, &value, &minimum);
        Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &value, &maximum);
        if (minimum != maximum)
        {
            throw std::invalid_argument(
                "LiquidMassInventory global " + std::string(quantity) + " must be identical on every rank.");
        }
    }
};

} // namespace SimpleFluid::liquid_mass_detail
