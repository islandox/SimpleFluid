/**
 * @file ReactingGasModel.tcc
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Template implementations for the runtime reacting gas model.
 * @version 0.1
 * @date 2026-07-21
 *
 * @copyright Copyright (c) 2026
 *
 */

#pragma once
#include "utils/export_helper.hh"

#include "geometry/MeshConcepts.hh"
#include "equations/BoussFiniteVapor.hh"
#include "equations/BubblePopulationKinetics.hh"
#include "equations/ReactingGasModel.hh"

#include "FVM/CellOperators.hh"
#include "FVM/TransportSystem.hh"
#include "FVM/details/StoredScalarGradientKernel.hh"
#include "geometry/GeometryExecutionGuard.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>

namespace SimpleFluid
{
namespace reacting_species_detail
{
// Inventory balance failures enter the existing per-rank error slot before
// the collective. An unrepresentable product cannot throw on one rank here.
inline bool add_transport_inventory(detail::binary64::Sum& sum, double field, double measure)
{
    const double amount = field * measure;
    if (std::isnormal(amount) || (std::isfinite(amount) && (field == 0 || measure == 0)))
    {
        detail::binary64::append_product(sum, field, measure);
        return true;
    }
    try
    {
        sum.append(detail::binary64::product_terms({field, measure}));
        return true;
    }
    catch (const std::invalid_argument&)
    {
        return false;
    }
}
} // namespace reacting_species_detail

/**
 * @brief Require a mesh before constructing model-owned fields.
 * @tparam Pack Tpetra type pack used by the model.
 * @param mesh Candidate computational mesh.
 * @return The validated mesh pointer.
 * @throws std::invalid_argument if @p mesh is null.
 */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SP<const typename ReactingGasModel<Pack, MeshType>::mesh_type>
ReactingGasModel<Pack, MeshType>::require_mesh(SP<const mesh_type> mesh)
{
    if (!mesh)
    {
        throw std::invalid_argument(
            "ReactingGasModel requires a non-null mesh.");
    }
    return mesh;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
ReactingGasModel<Pack, MeshType>::ReactingGasModel(SP<const mesh_type> mesh, ReactingGasOptions options)
    : d_mesh(require_mesh(std::move(mesh))), d_transport_geometry_cache(*d_mesh),
      d_options(require_options(d_mesh, std::move(options))),
      d_species_thermal_source(d_mesh, "species_thermal_source"),
      d_species_material_source(d_mesh, "species_material_volume_source"),
      d_species_diffusivity(d_mesh, "species_diffusivity_scratch"),
      d_species_liquid_mass(d_mesh, "species_liquid_mass_density"),
      d_species_liquid_density(d_mesh, "species_pure_liquid_density"), d_alpha_g(d_mesh, "alpha_g"),
      d_alpha_l(d_mesh, "alpha_l"), d_source_alpha_reaction(d_mesh, "S_alpha_reaction"),
      d_absolute_pressure(d_mesh, "p_abs"), d_previous_temperature(d_mesh, "reacting_previous_temperature"),
      d_previous_alpha_g(d_mesh, "reacting_previous_alpha_g"), d_micro_number(d_mesh, "N_micro"),
      d_micro_moles(d_mesh, "M_micro"), d_large_number(d_mesh, "N_large"), d_large_moles(d_mesh, "M_large"),
      d_micro_radius(d_mesh, "r_micro"), d_large_radius(d_mesh, "r_large"), d_alpha_g_micro(d_mesh, "alpha_g_micro"),
      d_alpha_g_large(d_mesh, "alpha_g_large"), d_alpha_g_raw(d_mesh, "alpha_g_raw"),
      d_transport_alpha_g_raw(d_mesh, "alpha_g_transport_raw"), d_alpha_g_excess(d_mesh, "alpha_g_excess"),
      d_escape_number_rate(d_mesh, "bubble_escape_number_rate"),
      d_transport_bubble_slip_volume_flux(d_mesh, "bubble_transport_slip_volume_flux"),
      d_transport_bubble_carrier_volume_flux(d_mesh, "bubble_transport_carrier_volume_flux"),
      d_transport_liquid_material_volume_flux(d_mesh, "liquid_transport_material_volume_flux")
{
    register_output_fields();
    initialize_fields();
    configure_species_fields();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::configure(const ReactingGasOptions& options)
{
    d_options = require_options(d_mesh, options);
    d_species_transport_scratch.reset();
    invalidate_transport_values();
    initialize_fields();
    configure_species_fields();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::register_output_fields()
{
    d_output_fields = {{"alpha_g", &d_alpha_g}, {"alpha_l", &d_alpha_l}, {"S_alpha_reaction", &d_source_alpha_reaction},
        {"p_abs", &d_absolute_pressure}, {"N_micro", &d_micro_number}, {"M_micro", &d_micro_moles},
        {"N_large", &d_large_number}, {"M_large", &d_large_moles}, {"r_micro", &d_micro_radius},
        {"r_large", &d_large_radius}, {"alpha_g_micro", &d_alpha_g_micro}, {"alpha_g_large", &d_alpha_g_large},
        {"alpha_g_raw", &d_alpha_g_raw}, {"alpha_g_excess", &d_alpha_g_excess}};
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType> void ReactingGasModel<Pack, MeshType>::initialize_fields()
{
    d_history_initialized = false;
    d_initial_state_initialized = false;
    d_absolute_pressure_offset = d_options.reference_pressure;
    d_last_statistics = {};
    for (auto* field : mutable_state_fields())
        field->put_scalar(0);
    d_alpha_g.put_scalar(d_options.alpha_min);
    d_alpha_l.put_scalar(1 - d_options.alpha_min);
    d_alpha_g_raw.put_scalar(d_options.alpha_min);
    d_transport_alpha_g_raw.put_scalar(d_options.alpha_min);
    d_previous_alpha_g.put_scalar(d_options.alpha_min);
    d_absolute_pressure.put_scalar(d_absolute_pressure_offset);
    d_transport_bubble_slip_volume_flux.put_scalar(0);
    d_transport_bubble_carrier_volume_flux.put_scalar(0);
    d_transport_liquid_material_volume_flux.put_scalar(0);
    d_liquid_transport_volume_receipt = {};
    sync_all_fields();
    if constexpr (requires { d_transport_bubble_slip_volume_flux.sync_ghosts(); })
    {
        d_transport_bubble_slip_volume_flux.sync_ghosts();
        d_transport_bubble_carrier_volume_flux.sync_ghosts();
        d_transport_liquid_material_volume_flux.sync_ghosts();
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::initialize_state(scalar_type time, const field_type& temperature,
    const field_type& gauge_pressure, const velocity_field_type& velocity, const material_type& material, bool force)
{
    if (!enabled())
        return;

    StateSnapshot prior;
    collective_detail::collective_local_validation(*d_mesh, "Reacting complete initialization snapshot",
        [&] { prior = snapshot(); });
    try
    {
        reconstruct_absolute_pressure(time, gauge_pressure);
        if (!d_initial_state_initialized || (force && d_options.initial_species_state))
        {
            std::vector<Reacting::CellSpeciesState> states;
            std::vector<std::vector<double>> numbers;
            collective_detail::collective_local_validation(*d_mesh, "Reacting typed initialization callback",
                [&]
                {
                    if (!d_options.initial_species_state)
                        throw std::logic_error("Supply initial_species_state or initialize_species before deriving typed fields.");
                    const auto& catalog = d_options.reaction_mechanism->catalog();
                    for (std::size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
                    {
                        const auto cell = static_cast<local_ordinal_type>(owned);
                        auto environment =
                            species_environment(cell, time, temperature.value(cell), d_mesh->cell_volume(cell));
                        environment.liquidVolume = 0.0; // Preserve the initial callback's existing volume contract.
                        states.push_back(d_options.initial_species_state(environment,
                            static_cast<std::int64_t>(d_mesh->cell_global_id(cell))));
                        const Reacting::ReactionContext context{catalog, states.back(), environment};
                        numbers.push_back(d_options.initial_population_numbers ? d_options.initial_population_numbers(context)
                            : std::vector<double>(d_options.population_ids.size(), 0.0));
                    }
                });
            initialize_species(states, numbers);
        }
        reconstruct_species_derived(temperature);
        d_last_statistics.void_volume = global_integral(d_alpha_g);
        sync_all_fields();
        return;
    }
    catch (...)
    {
        restore_for_initialization_rollback(prior);
        throw;
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto ReactingGasModel<Pack, MeshType>::global_sum(scalar_type local_value) const -> scalar_type
{
    scalar_type global_value{};
    const auto communicator = d_mesh->owned_cell_map()->getComm();
    Teuchos::reduceAll(
        *communicator,
        Teuchos::REDUCE_SUM,
        1,
        &local_value,
        &global_value);
    return global_value;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto ReactingGasModel<Pack, MeshType>::global_min(scalar_type local_value) const -> scalar_type
{
    scalar_type global_value{};
    const auto communicator = d_mesh->owned_cell_map()->getComm();
    Teuchos::reduceAll(
        *communicator,
        Teuchos::REDUCE_MIN,
        1,
        &local_value,
        &global_value);
    return global_value;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
int ReactingGasModel<Pack, MeshType>::global_max(int local_value) const
{
    int global_value{};
    const auto communicator = d_mesh->owned_cell_map()->getComm();
    Teuchos::reduceAll(
        *communicator,
        Teuchos::REDUCE_MAX,
        1,
        &local_value,
        &global_value);
    return global_value;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto ReactingGasModel<Pack, MeshType>::global_integral(
    const field_type& field, std::span<const real_t> cell_volumes) const -> scalar_type
{
    detail::binary64::Sum local_integral;
    collective_detail::collective_local_validation(*d_mesh, "Reacting field integral",
        [&]
        {
            if (!cell_volumes.empty() && cell_volumes.size() != d_mesh->num_local_cells())
                throw std::invalid_argument("Reacting integral volume span must use mesh-local cell order.");
            const auto values = field.owned_read_view();
            for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
            {
                const auto cell_lid = static_cast<local_ordinal_type>(owned);
                const auto volume = cell_volumes.empty() ? d_mesh->cell_volume(cell_lid) : cell_volumes[owned];
                local_integral.append(detail::binary64::product_terms({values(owned, 0), volume}));
            }
            if (!std::isfinite(local_integral.value()))
                throw std::invalid_argument("Reacting local field integral exceeds binary64 range.");
        });
    return global_sum(static_cast<scalar_type>(local_integral.value()));
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto ReactingGasModel<Pack, MeshType>::global_submerged_bubble_volume() const -> scalar_type
{
    // Species reconstruction validates total Resolved + Dispersed occupancy.
    // The raw population field remains specific to the dispersed transport ledger.
    return global_integral(d_alpha_g);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto ReactingGasModel<Pack, MeshType>::global_unrepresented_bubble_volume() const -> scalar_type
{
    return global_integral(d_alpha_g_excess);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto ReactingGasModel<Pack, MeshType>::minimum_valid_absolute_pressure_offset() const -> scalar_type
{
    if (d_options.pressure_mode != ReactingPressureMode::Constant
        && d_options.pressure_mode != ReactingPressureMode::Reconstructed)
    {
        throw std::logic_error(
            "A coupled pressure-offset domain is available only for constant "
            "or reconstructed reacting pressure mode.");
    }

    auto local_minimum_gauge =
        std::numeric_limits<scalar_type>::infinity();
    int local_invalid_pressure = 0;
    for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid =
            static_cast<local_ordinal_type>(owned);
        const auto gauge_variation =
            d_absolute_pressure.value(cell_lid)
          - d_absolute_pressure_offset;
        if (!std::isfinite(gauge_variation))
        {
            local_invalid_pressure = 1;
            continue;
        }
        local_minimum_gauge =
            std::min(local_minimum_gauge, gauge_variation);
    }
    if (global_max(local_invalid_pressure) != 0)
    {
        throw std::runtime_error(
            "The accepted reacting pressure field contains a non-finite "
            "gauge variation.");
    }

    const auto minimum_gauge = global_min(local_minimum_gauge);
    if (!std::isfinite(minimum_gauge))
    {
        throw std::runtime_error(
            "The reacting pressure-offset domain requires at least one "
            "globally owned cell.");
    }
    const auto minimum_offset = std::max(
        static_cast<scalar_type>(d_options.minimum_absolute_pressure),
        static_cast<scalar_type>(d_options.minimum_absolute_pressure)
          - minimum_gauge);
    if (!std::isfinite(minimum_offset))
    {
        throw std::runtime_error(
            "The accepted gauge-pressure variation does not admit a finite "
            "absolute-pressure offset.");
    }
    return minimum_offset;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto ReactingGasModel<Pack, MeshType>::evaluate_submerged_bubble_volume(
    scalar_type candidate_absolute_pressure_offset) const -> scalar_type
{
    return evaluate_species_bubble_volume(candidate_absolute_pressure_offset);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::set_absolute_pressure_offset(scalar_type pressure_offset)
{
    if (d_options.pressure_mode != ReactingPressureMode::Constant &&
        d_options.pressure_mode != ReactingPressureMode::Reconstructed)
    {
        throw std::logic_error("External pressure offsets require constant or reconstructed "
                               "reacting pressure mode.");
    }
    const int local_invalid_candidate = !std::isfinite(pressure_offset);
    if (global_max(local_invalid_candidate) != 0)
    {
        throw std::invalid_argument("Absolute-pressure offset must be finite on every rank.");
    }
    scalar_type minimum_candidate{};
    scalar_type maximum_candidate{};
    Teuchos::reduceAll(
        *d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MIN, 1, &pressure_offset, &minimum_candidate);
    Teuchos::reduceAll(
        *d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &pressure_offset, &maximum_candidate);
    if (minimum_candidate != maximum_candidate)
    {
        throw std::invalid_argument("Absolute-pressure offset must match exactly on every rank.");
    }
    const auto minimum_offset = minimum_valid_absolute_pressure_offset();
    const int local_outside_domain = pressure_offset < minimum_offset;
    if (global_max(local_outside_domain) != 0)
    {
        throw std::invalid_argument("Absolute-pressure offset is below the collective minimum allowed "
                                    "by the configured pressure floor and accepted gauge-pressure "
                                    "variation.");
    }

    if (d_initial_state_initialized)
    {
        set_species_absolute_pressure_offset(pressure_offset);
        return;
    }
    const auto shift = pressure_offset - d_absolute_pressure_offset;
    for (std::size_t row = 0; row < d_mesh->num_owned_cells(); ++row)
    {
        const auto cell = static_cast<local_ordinal_type>(row);
        d_absolute_pressure.set_owned_value(cell, d_absolute_pressure.value(cell) + shift);
    }
    d_absolute_pressure_offset = pressure_offset;
    d_absolute_pressure.sync_ghosts();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto ReactingGasModel<Pack, MeshType>::prescribed_pressure(scalar_type time) const -> scalar_type
{
    const auto& times = d_options.pressure_history_times;
    const auto& values = d_options.pressure_history_values;
    if (times.empty())
        return d_options.reference_pressure;
    if (time <= times.front())
        return values.front();
    if (time >= times.back())
        return values.back();

    const auto upper =
        std::upper_bound(times.begin(), times.end(), time);
    const auto high =
        static_cast<size_t>(std::distance(times.begin(), upper));
    const auto low = high - 1;
    const auto fraction =
        (time - times[low]) / (times[high] - times[low]);
    return values[low]
         + fraction * (values[high] - values[low]);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::reconstruct_absolute_pressure(scalar_type time, const field_type& gauge_pressure)
{
    if (d_options.pressure_mode == ReactingPressureMode::Constant ||
        d_options.pressure_mode == ReactingPressureMode::PrescribedHistory)
    {
        d_absolute_pressure.put_scalar(
            d_options.pressure_mode
                    == ReactingPressureMode::Constant
                ? d_absolute_pressure_offset
                : prescribed_pressure(time));
        d_absolute_pressure.sync_ghosts();
        return;
    }

    scalar_type local_pressure_volume{};
    scalar_type local_volume{};
    {
        const auto gauge_values = gauge_pressure.owned_read_view();
        for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
        {
            const auto cell_lid = static_cast<local_ordinal_type>(owned);
            const auto volume = d_mesh->cell_volume(cell_lid);
            local_pressure_volume += gauge_values(owned, 0) * volume;
            local_volume += volume;
        }
    }
    const auto volume = global_sum(local_volume);
    const auto mean_pressure =
        volume > 0.0
            ? global_sum(local_pressure_volume) / volume
            : 0.0;

    {
        const auto gauge_values = gauge_pressure.owned_read_view();
        const auto pressure_values = d_absolute_pressure.owned_write_view();
        for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
        {
            auto pressure = d_absolute_pressure_offset + gauge_values(owned, 0) - mean_pressure;
            if (pressure < d_options.minimum_absolute_pressure)
            {
                ++d_last_statistics.pressure_floor_cells;
                pressure = d_options.minimum_absolute_pressure;
            }
            pressure_values(owned, 0) = pressure;
        }
    }
    d_absolute_pressure.sync_ghosts();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::prepare_scalar_transport(
    const ScalarTransportRequest& request, face_flux_field_type& transport_flux,
    field_type& old_values, field_type& storage_weight, field_type& diffusion_weight) const
{
    const auto& field = request.field;
    const auto liquid_weighted = request.liquid_weighted;
    const auto* species_diffusivity = request.diffusivity;
    const bool diffuse = species_diffusivity != nullptr;
    prepare_transport_flux(transport_flux, request.liquid_face_flux, request.slip_velocity, request.slip_axis);

    storage_weight.put_scalar(1.0);
    diffusion_weight.put_scalar(0.0);
    const auto assemble_weights = [&]
    {
        const auto liquid_values = d_alpha_l.owned_read_view();
        const auto explicit_diffusivity =
            species_diffusivity ? species_diffusivity->owned_read_view() : decltype(field.owned_read_view()){};
        const auto field_values = field.owned_read_view();
        const auto old = old_values.owned_write_view();
        const auto storage = storage_weight.owned_write_view();
        const auto diffusion = diffusion_weight.owned_write_view();
        for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
        {
            const auto raw_liquid_fraction = liquid_values(owned, 0);
            if ((!std::isfinite(raw_liquid_fraction) || raw_liquid_fraction < 0.0 ||
                    (raw_liquid_fraction == 0.0 && liquid_weighted && field_values(owned, 0) != 0.0)))
                throw std::invalid_argument("Species transport needs a finite physical liquid carrier.");
            const auto liquid_fraction = raw_liquid_fraction == 0 ? scalar_type{1} : raw_liquid_fraction;
            old(owned, 0) = liquid_weighted ? field_values(owned, 0) / liquid_fraction : field_values(owned, 0);
            if (liquid_weighted)
                storage(owned, 0) = liquid_fraction;
            const auto cell_diffusivity = diffuse ? explicit_diffusivity(owned, 0) : scalar_type{};
            diffusion(owned, 0) = diffuse ? raw_liquid_fraction * cell_diffusivity : 0.0;
        }
    };
    if (diffuse)
        collective_detail::collective_local_validation(*d_mesh, "Reacting diffusivity evaluation", assemble_weights);
    else
        assemble_weights();
    old_values.sync_ghosts();
    if (liquid_weighted)
        storage_weight.sync_ghosts();
    if (diffuse)
        diffusion_weight.sync_ghosts();

}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto ReactingGasModel<Pack, MeshType>::evaluate_transport_candidate(
    const ScalarTransportRequest& request, const field_type& solution,
    const face_flux_field_type& transport_flux, const field_type& storage_weight) const
    -> ScalarTransportBalanceEvaluation
{
    const auto& field = request.field;
    const auto* ale = request.ale;
    const auto time_step = request.time_step;
    const auto liquid_weighted = request.liquid_weighted;
    std::array<detail::binary64::Sum, 3> accumulated;
    int invalid_candidate = 0;
    size_t first_invalid_row = d_mesh->num_owned_cells();
    {
        const auto previous = field.owned_read_view();
        const auto candidate = solution.owned_read_view();
        const auto storage = storage_weight.owned_read_view();
        const auto advection = storage_weight.local_read_view();
        const auto flux = transport_flux.owned_read_view();
        // Match publication's nonnegative inventory gate. An invalid
        // candidate is rejected, never repaired for the balance sum.
        const auto published_value = [&](size_t owned)
        {
            auto value = candidate(owned, 0);
            if (liquid_weighted)
                value *= storage(owned, 0);
            if (!std::isfinite(value) || value < scalar_type{})
            {
                invalid_candidate = 1;
                if (first_invalid_row == d_mesh->num_owned_cells())
                    first_invalid_row = owned;
                return scalar_type{};
            }
            return value;
        };
        for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
        {
            const auto cell = static_cast<local_ordinal_type>(owned);
            const auto new_volume = ale == nullptr
                ? static_cast<scalar_type>(d_mesh->cell_volume(cell))
                : static_cast<scalar_type>(ale->new_cell_volumes()[owned]);
            const auto old_volume = ale == nullptr ? new_volume
                : static_cast<scalar_type>(ale->old_cell_volumes()[owned]);
            invalid_candidate |=
                !reacting_species_detail::add_transport_inventory(accumulated[0], previous(owned, 0), old_volume);
            invalid_candidate |= !reacting_species_detail::add_transport_inventory(
                accumulated[1], published_value(owned), new_volume);
        }
        for (const auto face : transport_flux.owned_face_ids())
        {
            if (!transport_free_surface(face))
                continue;
            const auto owner = d_mesh->owner_cell(face);
            const auto value = published_value(static_cast<size_t>(owner));
            const auto primary = liquid_weighted ? value / storage(owner, 0) : value;
            const auto boundary_rate = std::max(
                flux(transport_flux.owned_row(face), 0), scalar_type{})
                * advection(owner, 0) * primary;
            invalid_candidate |=
                !reacting_species_detail::add_transport_inventory(accumulated[2], boundary_rate, time_step);
        }
    }
    const std::array<scalar_type, 4> local{
        static_cast<scalar_type>(accumulated[0].value()),
        static_cast<scalar_type>(accumulated[1].value()),
        static_cast<scalar_type>(accumulated[2].value()),
        static_cast<scalar_type>(invalid_candidate)};
    std::array<scalar_type, 4> global{};
    Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM,
        static_cast<int>(local.size()), local.data(), global.data());
    // Bound refinement by 64 representable ULPs, including subnormal inventories.
    const auto tolerance = scalar_type{64} * std::max(
        std::numeric_limits<scalar_type>::epsilon() * std::max(std::abs(global[0]), std::abs(global[1])),
        std::numeric_limits<scalar_type>::denorm_min());
    return {{global[0], global[1], global[2], (global[1] - global[0]) + global[2], tolerance},
        first_invalid_row,
        global[3] != scalar_type{} || !std::isfinite(global[0]) ||
            !std::isfinite(global[1]) || !std::isfinite(global[2])};
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::accept_transport_candidate(
    const ScalarTransportRequest& request, field_type& solution,
    const face_flux_field_type& transport_flux, const field_type& storage_weight) const
{
    auto& field = request.field;
    const auto* ale = request.ale;
    const auto liquid_weighted = request.liquid_weighted;
    auto& escape_rate = request.escape_rate;
    auto* canonical_molar_packet = request.canonical_molar_packet;
    {
        const auto solution_values = solution.owned_read_view();
        const auto storage = storage_weight.owned_read_view();
        const auto field_values = field.owned_write_view();
        for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
        {
            auto transported = solution_values(owned, 0);
            if (liquid_weighted)
                transported *= storage(owned, 0);
            if (!std::isfinite(transported) || transported < 0.0)
            {
                throw std::runtime_error("Reacting transport cannot publish a negative or nonfinite inventory.");
            }
            field_values(owned, 0) = transported;
        }
    }
    field.sync_ghosts();

    if (canonical_molar_packet)
    {
        if constexpr (requires { solution.sync_ghosts(); })
            solution.sync_ghosts();
        collective_detail::collective_local_validation(*d_mesh, "Canonical transported molar face packet",
            [&]
            {
                if (&canonical_molar_packet->mesh() != d_mesh.get())
                    throw std::invalid_argument("Canonical transport packet has a foreign mesh.");
                for (const auto face : canonical_molar_packet->owned_face_ids())
                {
                    const auto flux = transport_flux.value(face); // identical boundary gating and orientation
                    const auto owner = d_mesh->owner_cell(face);
                    const auto donor = flux >= scalar_type{} || d_mesh->is_boundary_face(face)
                                           ? owner
                                           : d_mesh->opposite_or_periodic_neighbor_cell(face, owner);
                    const auto primary = solution.local_value(donor);
                    const auto weight = storage_weight.local_value(donor);
                    // Same left-associated coefficient/product as the scalar boundary
                    // ledger and upwind operator; do not reconstruct from rounded alpha*C.
                    const auto stored = flux * weight * primary;
                    if (!std::isfinite(stored) || (flux != 0 && weight != 0 && primary != 0 && stored == 0) ||
                        primary < 0 || weight < 0)
                        throw std::runtime_error("Canonical transported molar packet is invalid.");
                    canonical_molar_packet->owned_write_view()(canonical_molar_packet->owned_row(face), 0) = stored;
                }
            });
        if constexpr (requires { canonical_molar_packet->sync_ghosts(); })
            canonical_molar_packet->sync_ghosts();
    }

    const auto flux_values = transport_flux.owned_read_view();
    const auto field_values = field.owned_read_view();
    const auto storage_values = storage_weight.owned_read_view();
    const auto advection_values = storage_weight.local_read_view();
    const auto escape_values = escape_rate.owned_write_view();
    for (const auto face_lid : transport_flux.owned_face_ids())
    {
        if (!transport_free_surface(face_lid))
        {
            continue;
        }
        const auto flux =
            std::max(flux_values(transport_flux.owned_row(face_lid), 0), scalar_type{});
        const auto owner = d_mesh->owner_cell(face_lid);
        const auto primary_value = liquid_weighted
            ? field_values(owner, 0) / storage_values(owner, 0)
            : field_values(owner, 0);
        const auto boundary_rate =
            flux
          * advection_values(owner, 0)
          * primary_value;
        const auto volume = ale == nullptr
                                ? static_cast<scalar_type>(d_mesh->cell_volume(owner))
                                : static_cast<scalar_type>(
                                      ale->new_cell_volumes()[static_cast<size_t>(owner)]);
        escape_values(owner, 0) += boundary_rate / volume;
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::prepare_transport_flux(face_flux_field_type& target,
    const face_flux_field_type& liquid_face_flux, const field_type* slip_velocity, Dimension slip_axis) const
{
    const auto slip_component = static_cast<int>(slip_axis);
    if (slip_component < static_cast<int>(Dimension::X) || slip_component > static_cast<int>(Dimension::Z))
    {
        throw std::invalid_argument("Reacting bubble slip axis must be X, Y, or Z.");
    }
    {
        const auto liquid_flux_values = liquid_face_flux.owned_read_view();
        const auto slip_values = slip_velocity ? slip_velocity->local_read_view()
                                               : decltype(d_alpha_l.local_read_view()){};
        const auto flux_values = target.owned_write_view();
        for (const auto face_lid : target.owned_face_ids())
        {
            auto flux = liquid_face_flux.is_owned_face(face_lid)
                ? liquid_flux_values(liquid_face_flux.owned_row(face_lid), 0)
                : scalar_type{};
            if (slip_velocity)
            {
                const auto owner = d_mesh->owner_cell(face_lid);
                auto face_slip = slip_values(owner, 0);
                if (!d_mesh->is_boundary_face(face_lid))
                {
                    const auto neighbor = d_mesh->opposite_or_periodic_neighbor_cell(face_lid, owner);
                    face_slip = 0.5 * (face_slip + slip_values(neighbor, 0));
                }
                flux += face_slip * d_mesh->face_area_vector(face_lid).component(static_cast<size_t>(slip_component));
            }
            if (d_mesh->is_boundary_face(face_lid))
            {
                flux = transport_free_surface(face_lid) ? std::max(flux, scalar_type{}) : scalar_type{};
            }
            flux_values(target.owned_row(face_lid), 0) = flux;
        }
    }
    if constexpr (requires { target.sync_ghosts(); })
    {
        target.sync_ghosts();
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType> void ReactingGasModel<Pack, MeshType>::sync_all_fields()
{
    const auto fields = mutable_state_fields();
    if (d_state_sync_owned.is_null() || d_state_sync_owned->getNumVectors() != fields.size())
    {
        d_state_sync_owned = Teuchos::rcp(new typename Pack::multi_vector_type(
            fields.front()->owned_data().getMap(), fields.size(), false));
        d_state_sync_overlap = Teuchos::rcp(new typename Pack::multi_vector_type(
            fields.front()->overlap_data().getMap(), fields.size(), false));
        d_state_sync_import = Teuchos::rcp(new typename Pack::import_type(
            d_state_sync_owned->getMap(), d_state_sync_overlap->getMap()));
    }
    {
        const auto packed = d_state_sync_owned->getLocalViewHost(Tpetra::Access::OverwriteAll);
        for (size_t column = 0; column < fields.size(); ++column)
        {
            const auto values = fields[column]->owned_read_view();
            for (size_t row = 0; row < values.extent(0); ++row)
                packed(row, column) = values(row, 0);
        }
    }
    d_state_sync_overlap->doImport(*d_state_sync_owned, *d_state_sync_import, Tpetra::REPLACE);
    {
        const auto packed = d_state_sync_overlap->getLocalViewHost(Tpetra::Access::ReadOnly);
        for (size_t column = 0; column < fields.size(); ++column)
        {
            const auto values = fields[column]->overlap_data().getLocalViewHost(Tpetra::Access::OverwriteAll);
            for (size_t row = 0; row < values.extent(0); ++row)
                values(row, 0) = packed(row, column);
        }
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
std::vector<typename ReactingGasModel<Pack, MeshType>::field_type*>
ReactingGasModel<Pack, MeshType>::mutable_state_fields()
{
    std::vector<field_type*> result{&d_alpha_g, &d_alpha_l, &d_source_alpha_reaction, &d_absolute_pressure,
        &d_previous_temperature, &d_previous_alpha_g, &d_micro_number, &d_micro_moles, &d_large_number, &d_large_moles,
        &d_micro_radius, &d_large_radius, &d_alpha_g_micro, &d_alpha_g_large, &d_alpha_g_raw, &d_transport_alpha_g_raw,
        &d_alpha_g_excess, &d_escape_number_rate};
    append_species_fields(result);
    return result;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
std::vector<const typename ReactingGasModel<Pack, MeshType>::field_type*>
ReactingGasModel<Pack, MeshType>::state_fields() const
{
    std::vector<const field_type*> result{&d_alpha_g, &d_alpha_l, &d_source_alpha_reaction, &d_absolute_pressure,
        &d_previous_temperature, &d_previous_alpha_g, &d_micro_number, &d_micro_moles, &d_large_number, &d_large_moles,
        &d_micro_radius, &d_large_radius, &d_alpha_g_micro, &d_alpha_g_large, &d_alpha_g_raw, &d_transport_alpha_g_raw,
        &d_alpha_g_excess, &d_escape_number_rate};
    append_species_fields(result);
    return result;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
std::span<const Reacting::EqmomCompactShapeState> ReactingGasModel<Pack, MeshType>::eqmom_shapes() const noexcept
{
    return d_eqmom_shapes;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto ReactingGasModel<Pack, MeshType>::snapshot() const -> StateSnapshot
{
    StateSnapshot result;
    result.d_owner = this;
    result.d_species_generation = d_species_generation;
    result.d_source_configuration_generation = d_source_configuration_generation;
    result.d_species_fingerprint = species_enabled() ? d_options.reaction_mechanism->catalog().fingerprint() : 0;
    if constexpr (requires { d_mesh->geometry_epoch(); })
        result.d_geometry_epoch = d_mesh->geometry_epoch();
    result.d_species_sources = d_species_source_ledgers;
    result.d_species_populations = d_species_population_ledgers;
    result.d_species_escapes = d_species_escape_ledgers;
    result.d_species_history = d_species_history;
    result.d_bouss_receipts = d_bouss_receipts;
    result.d_eqmom_shapes = d_eqmom_shapes;
    result.d_species_event_receipt = d_species_event_receipt;
    result.d_population_escape_receipt = d_population_escape_receipt;
    for (const auto* field : state_fields())
    {
        auto& values = result.d_fields.emplace_back();
        values.resize(d_mesh->num_owned_cells());
        const auto field_values = field->owned_read_view();
        for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
        {
            values[owned] = field_values(owned, 0);
        }
    }
    result.d_transport_slip_face_ids =
        d_transport_bubble_slip_volume_flux.owned_face_ids();
    result.d_transport_slip_face_values.reserve(
        result.d_transport_slip_face_ids.size());
    result.d_transport_carrier_face_values.reserve(
        result.d_transport_slip_face_ids.size());
    result.d_transport_liquid_face_values.reserve(result.d_transport_slip_face_ids.size());
    for (const auto face_lid : result.d_transport_slip_face_ids)
    {
        result.d_transport_slip_face_values.push_back(
            d_transport_bubble_slip_volume_flux.value(face_lid));
        result.d_transport_carrier_face_values.push_back(
            d_transport_bubble_carrier_volume_flux.value(face_lid));
        result.d_transport_liquid_face_values.push_back(d_transport_liquid_material_volume_flux.value(face_lid));
    }
    result.d_liquid_transport_volume_receipt = d_liquid_transport_volume_receipt;
    result.d_statistics = d_last_statistics;
    result.d_history_initialized = d_history_initialized;
    result.d_initial_state_initialized = d_initial_state_initialized;
    result.d_absolute_pressure_offset = d_absolute_pressure_offset;
    return result;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::restore(const StateSnapshot& snapshot)
{
    restore_state(snapshot, true);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::restore_for_ale_replay(const StateSnapshot& snapshot)
{
    restore_state(snapshot, false);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::restore_for_initialization_rollback(const StateSnapshot& snapshot)
{
    restore_state(snapshot, true, true);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::restore_state(
    const StateSnapshot& snapshot, bool refresh_metrics, bool restore_initialization_authority)
{
    const auto fields = mutable_state_fields();
    // Public/ALE snapshots bind initialization authority. Only private failed-init/step rollback may restore it.
    int local_invalid = snapshot.d_owner != this ||
                        snapshot.d_source_configuration_generation != d_source_configuration_generation ||
                        (!restore_initialization_authority && snapshot.d_species_generation != d_species_generation) ||
                        snapshot.d_species_generation > d_species_generation_allocator ||
                        snapshot.d_species_fingerprint !=
                            (species_enabled() ? d_options.reaction_mechanism->catalog().fingerprint() : 0) ||
                        snapshot.d_fields.size() != fields.size() ||
                        snapshot.d_transport_slip_face_ids != d_transport_bubble_slip_volume_flux.owned_face_ids() ||
                        snapshot.d_transport_slip_face_values.size() != snapshot.d_transport_slip_face_ids.size() ||
                        snapshot.d_transport_carrier_face_values.size() != snapshot.d_transport_slip_face_ids.size() ||
                        snapshot.d_transport_liquid_face_values.size() != snapshot.d_transport_slip_face_ids.size();
    if (!local_invalid)
    {
        for (const auto& values : snapshot.d_fields)
        {
            local_invalid = local_invalid || values.size() != d_mesh->num_owned_cells();
        }
    }
    int any_invalid = 0;
    Teuchos::reduceAll(
        *d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_invalid, &any_invalid);
    if (any_invalid != 0)
    {
        throw std::invalid_argument("ReactingGasModel snapshot is foreign or has incompatible storage: owner=" +
            std::to_string(snapshot.d_owner == this) + ", configuration=" +
            std::to_string(snapshot.d_source_configuration_generation) + "/" +
            std::to_string(d_source_configuration_generation) + ", initialization=" +
            std::to_string(snapshot.d_species_generation) + "/" + std::to_string(d_species_generation) +
            ", fields=" + std::to_string(snapshot.d_fields.size()) + "/" + std::to_string(fields.size()) +
            ", face_layout=" +
            std::to_string(snapshot.d_transport_slip_face_ids == d_transport_bubble_slip_volume_flux.owned_face_ids()) +
            ".");
    }
    for (size_t field_index = 0; field_index < fields.size(); ++field_index)
    {
        const auto values = fields[field_index]->owned_write_view();
        for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
        {
            values(owned, 0) = snapshot.d_fields[field_index][owned];
        }
    }
    for (size_t face = 0; face < snapshot.d_transport_slip_face_ids.size(); ++face)
    {
        if constexpr (requires {
                          d_transport_bubble_slip_volume_flux.set_owned_value(
                              snapshot.d_transport_slip_face_ids[face],
                              snapshot.d_transport_slip_face_values[face]);
                      })
        {
            d_transport_bubble_slip_volume_flux.set_owned_value(
                snapshot.d_transport_slip_face_ids[face],
                snapshot.d_transport_slip_face_values[face]);
            d_transport_bubble_carrier_volume_flux.set_owned_value(
                snapshot.d_transport_slip_face_ids[face],
                snapshot.d_transport_carrier_face_values[face]);
            d_transport_liquid_material_volume_flux.set_owned_value(
                snapshot.d_transport_slip_face_ids[face], snapshot.d_transport_liquid_face_values[face]);
        }
        else
        {
            d_transport_bubble_slip_volume_flux.set_value(
                snapshot.d_transport_slip_face_ids[face],
                snapshot.d_transport_slip_face_values[face]);
            d_transport_bubble_carrier_volume_flux.set_value(
                snapshot.d_transport_slip_face_ids[face],
                snapshot.d_transport_carrier_face_values[face]);
            d_transport_liquid_material_volume_flux.set_value(
                snapshot.d_transport_slip_face_ids[face], snapshot.d_transport_liquid_face_values[face]);
        }
    }
    d_liquid_transport_volume_receipt = snapshot.d_liquid_transport_volume_receipt;
    d_last_statistics = snapshot.d_statistics;
    d_species_source_ledgers = snapshot.d_species_sources;
    d_species_population_ledgers = snapshot.d_species_populations;
    d_species_escape_ledgers = snapshot.d_species_escapes;
    d_species_history = snapshot.d_species_history;
    d_bouss_receipts = snapshot.d_bouss_receipts;
    d_eqmom_shapes = snapshot.d_eqmom_shapes;
    d_species_event_receipt = snapshot.d_species_event_receipt;
    d_population_escape_receipt = snapshot.d_population_escape_receipt;
    d_history_initialized = snapshot.d_history_initialized;
    d_initial_state_initialized = snapshot.d_initial_state_initialized;
    if (restore_initialization_authority)
        d_species_generation = snapshot.d_species_generation; // The allocator deliberately never rewinds.
    d_absolute_pressure_offset = snapshot.d_absolute_pressure_offset;
    sync_all_fields();
    if constexpr (requires { d_transport_bubble_slip_volume_flux.sync_ghosts(); })
    {
        d_transport_bubble_slip_volume_flux.sync_ghosts();
        d_transport_bubble_carrier_volume_flux.sync_ghosts();
        d_transport_liquid_material_volume_flux.sync_ghosts();
    }
    if (refresh_metrics) refresh_geometry();
    else invalidate_transport_values();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType> void ReactingGasModel<Pack, MeshType>::refresh_geometry()
{
    refresh_geometry({});
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::refresh_geometry(
    typename FVM::TransportGeometryCache<mesh_type>::shared_geometry_type geometry)
{
    d_transport_geometry_cache.refresh(std::move(geometry));
    invalidate_transport_values();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::invalidate_transport_values() noexcept
{
    ++d_transport_invalidation;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasModel<Pack, MeshType>::transport_population_explicit(std::size_t population_index,
    std::span<const ExplicitPopulationTarget> targets, scalar_type dt, const face_flux_field_type& flux,
    const FVM::ALEControlVolumeState* ale)
{
    const std::size_t ncols = targets.size();
    for (std::size_t k = 0; k < ncols; ++k)
    {
        targets[k].escape->put_scalar(scalar_type{});
    }
    if (ncols == 0 || dt <= scalar_type{})
    {
        return;
    }

    const std::size_t owned_cells = d_mesh->num_owned_cells();
    const auto comm = d_mesh->owned_cell_map()->getComm();

    if (ale != nullptr)
    {
        ale->validate(*d_mesh, static_cast<real_t>(dt));
    }
    d_transport_geometry_cache.refresh();
    const auto& geometry = d_transport_geometry_cache.assembly_geometry();

    std::vector<scalar_type> local_max_abs(ncols, scalar_type{});
    std::vector<scalar_type> global_max_abs(ncols, scalar_type{});
    collective_detail::collective_local_validation(*d_mesh, "Reacting explicit population input inventory",
        [&]
        {
            for (std::size_t k = 0; k < ncols; ++k)
            {
                const auto field_values = targets[k].field->owned_read_view();
                for (std::size_t owned = 0; owned < owned_cells; ++owned)
                {
                    const auto val = field_values(owned, 0);
                    if (!std::isfinite(val) || val < scalar_type{})
                    {
                        throw std::invalid_argument("Reacting explicit population input inventory is invalid.");
                    }
                    local_max_abs[k] = std::max(local_max_abs[k], std::abs(val));
                }
            }
        });
    Teuchos::reduceAll(
        *comm, Teuchos::REDUCE_MAX, static_cast<int>(ncols), local_max_abs.data(), global_max_abs.data());

    std::vector<std::size_t> active_cols;
    active_cols.reserve(ncols);
    for (std::size_t k = 0; k < ncols; ++k)
    {
        if (global_max_abs[k] > scalar_type{})
        {
            active_cols.push_back(k);
        }
        else
        {
            targets[k].field->put_scalar(scalar_type{});
            ++d_last_statistics.transport_work.at(targets[k].is_population_number ? 1 : 2).skipped;
        }
    }

    auto& multi_diag = d_last_statistics.transport_multi_rhs;
    multi_diag.transported_columns += ncols;
    multi_diag.active_columns += active_cols.size();

    if (active_cols.empty())
    {
        return;
    }

    const std::size_t na = active_cols.size();
    std::size_t num_active_idx = std::numeric_limits<std::size_t>::max();
    for (std::size_t a = 0; a < na; ++a)
    {
        if (targets[active_cols[a]].is_population_number)
        {
            num_active_idx = a;
            break;
        }
    }

    std::vector<double> old_vol(owned_cells);
    std::vector<double> new_vol(owned_cells);
    collective_detail::collective_local_validation(*d_mesh, "Reacting explicit population volumes",
        [&]
        {
            for (std::size_t owned = 0; owned < owned_cells; ++owned)
            {
                old_vol[owned] = ale ? static_cast<double>(ale->old_cell_volumes()[owned])
                                     : static_cast<double>(geometry.volumes[owned]);
                new_vol[owned] = ale ? static_cast<double>(ale->new_cell_volumes()[owned])
                                     : static_cast<double>(geometry.volumes[owned]);
                if (!std::isfinite(old_vol[owned]) || !(old_vol[owned] > 0.0) || !std::isfinite(new_vol[owned]) ||
                    !(new_vol[owned] > 0.0))
                {
                    throw std::invalid_argument("Reacting explicit population transport requires positive cell volumes.");
                }
            }
        });

    auto& workspace = *d_species_transport_scratch;
    if (!workspace.min_volume_field ||
        !workspace.min_volume_field->owned_data().getMap()->isSameAs(*d_mesh->owned_cell_map()))
    {
        workspace.min_volume_field = std::make_unique<field_type>(d_mesh, 0.0, "reacting_explicit_min_volume");
    }
    {
        auto vmin_write = workspace.min_volume_field->owned_write_view();
        for (std::size_t owned = 0; owned < owned_cells; ++owned)
        {
            vmin_write(owned, 0) = std::min(old_vol[owned], new_vol[owned]);
        }
    }
    workspace.min_volume_field->sync_ghosts();
    const auto vmin_view = workspace.min_volume_field->local_read_view();

    auto is_free_surface = [&](local_ordinal_type face_lid)
    {
        if (!d_mesh->is_boundary_face(face_lid))
        {
            return false;
        }
        const auto& name = d_mesh->boundary_batch_name(d_mesh->boundary_id(face_lid));
        return std::ranges::find(d_options.free_surface_patches, name) != d_options.free_surface_patches.end();
    };

    const auto flux_view = flux.local_read_view();
    double local_max_cfl = 0.0;
    collective_detail::collective_local_validation(*d_mesh, "Reacting explicit population flux and CFL",
        [&]
        {
            for (std::size_t owned = 0; owned < owned_cells; ++owned)
            {
                double outflow_sum = 0.0;
                const std::size_t begin = geometry.face_offsets[owned];
                const std::size_t end = geometry.face_offsets[owned + 1];
                for (std::size_t f_idx = begin; f_idx < end; ++f_idx)
                {
                    const auto& face = geometry.faces[f_idx];
                    if (face.interior)
                    {
                        const double raw_flux = static_cast<double>(flux_view(face.face_lid, 0));
                        if (!std::isfinite(raw_flux))
                        {
                            throw std::invalid_argument(
                                "Reacting explicit population transport received a nonfinite interior flux.");
                        }
                        const double f_out = (face.owned_orientation ? 1.0 : -1.0) * raw_flux;
                        if (f_out > 0.0)
                        {
                            outflow_sum += f_out;
                        }
                    }
                    else if (face.boundary && is_free_surface(face.face_lid))
                    {
                        const double raw_flux = static_cast<double>(flux_view(face.face_lid, 0));
                        if (!std::isfinite(raw_flux))
                        {
                            throw std::invalid_argument(
                                "Reacting explicit population transport received a nonfinite free-surface flux.");
                        }
                        if (raw_flux > 0.0)
                        {
                            outflow_sum += raw_flux;
                        }
                    }
                }
                const double vmin = std::min(old_vol[owned], new_vol[owned]);
                const double cfl = static_cast<double>(dt) * outflow_sum / vmin;
                if (!std::isfinite(cfl))
                {
                    throw std::runtime_error(
                        "Reacting explicit population transport produced a nonfinite Courant number.");
                }
                local_max_cfl = std::max(local_max_cfl, cfl);
            }
        });

    double global_max_cfl = 0.0;
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &local_max_cfl, &global_max_cfl);
    constexpr double cfl_limit = 0.45;
    if (!std::isfinite(global_max_cfl) ||
        global_max_cfl / cfl_limit > static_cast<double>(std::numeric_limits<std::size_t>::max() / 2))
    {
        throw std::runtime_error(
            "Reacting explicit population Courant number exceeds representable explicit substep count.");
    }
    const std::size_t n_sub =
        (global_max_cfl > cfl_limit) ? static_cast<std::size_t>(std::ceil(global_max_cfl / cfl_limit)) : 1u;
    const double dt_sub = static_cast<double>(dt) / static_cast<double>(n_sub);

    multi_diag.explicit_substeps += n_sub;
    multi_diag.max_cfl = std::max(multi_diag.max_cfl, global_max_cfl);

    if (workspace.explicit_populations.size() <= population_index)
    {
        workspace.explicit_populations.resize(population_index + 1);
    }
    auto& pws = workspace.explicit_populations[population_index];
    if (pws.stage_fields.size() < na)
    {
        pws.stage_fields.resize(na);
    }
    if (pws.gradients.size() < na)
    {
        pws.gradients.resize(na);
    }
    for (std::size_t a = 0; a < na; ++a)
    {
        if (!pws.stage_fields[a] || !pws.stage_fields[a]->owned_data().getMap()->isSameAs(*d_mesh->owned_cell_map()))
        {
            pws.stage_fields[a] = std::make_unique<field_type>(
                d_mesh, 0.0, "reacting_pop_stage_" + std::to_string(population_index) + "_" + std::to_string(a));
        }
        if (!pws.gradients[a] || !pws.gradients[a]->owned_data().getMap()->isSameAs(*d_mesh->owned_cell_map()))
        {
            pws.gradients[a] = std::make_unique<velocity_field_type>(
                d_mesh, "reacting_pop_grad_" + std::to_string(population_index) + "_" + std::to_string(a));
        }
    }

    std::vector<double> q_m(owned_cells * na, 0.0);
    std::vector<double> q_1(owned_cells * na, 0.0);
    std::vector<double> net_flux_1(owned_cells * na, 0.0);
    std::vector<double> net_flux_2(owned_cells * na, 0.0);
    std::vector<double> esc_1(owned_cells * na, 0.0);
    std::vector<double> esc_2(owned_cells * na, 0.0);
    std::vector<double> escaped_total(owned_cells * na, 0.0);
    std::vector<double> v_next(owned_cells, 0.0);
    std::vector<double> packet(na, 0.0);

    for (std::size_t a = 0; a < na; ++a)
    {
        const auto src = targets[active_cols[a]].field->owned_read_view();
        auto dst = pws.stage_fields[a]->owned_write_view();
        for (std::size_t owned = 0; owned < owned_cells; ++owned)
        {
            const double val = static_cast<double>(src(owned, 0));
            dst(owned, 0) = val;
            q_m[owned * na + a] = old_vol[owned] * val;
        }
    }

    std::size_t local_returned_packets = 0;

    // Conservative representability & pairing gate for a candidate face packet over dt_sub.
    constexpr double count_packet_floor = 1.0e-200;
    constexpr double total_moles_packet_floor = 1.0e-200;
    constexpr double species_packet_floor = 1.0e-220;
    const auto should_return_packet = [&](std::span<const double> pkt, double v_ref, double escape_denom) -> bool
    {
        double n_pkt = 0.0;
        double m_sum = 0.0;
        bool any_pos = false;
        for (std::size_t a = 0; a < na; ++a)
        {
            const double val = pkt[a];
            if (!(val > 0.0))
            {
                continue;
            }
            any_pos = true;
            if (a == num_active_idx)
            {
                n_pkt = val;
                if (val < count_packet_floor)
                {
                    return true;
                }
            }
            else
            {
                m_sum += val;
                if (val < species_packet_floor)
                {
                    return true;
                }
            }
            const double conc = val / v_ref;
            if (!std::isfinite(conc) || conc * v_ref == 0.0)
            {
                return true;
            }
            if (escape_denom > 0.0)
            {
                const double rate = val / escape_denom;
                if (!std::isfinite(rate) || rate == 0.0 || rate * escape_denom == 0.0)
                {
                    return true;
                }
            }
        }
        if (!any_pos)
        {
            return false;
        }
        if (num_active_idx != std::numeric_limits<std::size_t>::max())
        {
            if ((m_sum > 0.0) != (n_pkt > 0.0))
            {
                return true;
            }
        }
        if (m_sum > 0.0 && m_sum < total_moles_packet_floor)
        {
            return true;
        }
        return false;
    };

    const auto& stencils = d_transport_geometry_cache.interior_stencils();
    const auto evaluate_stage = [&](std::vector<double>& net_flux, std::vector<double>& esc_step)
    {
        for (std::size_t a = 0; a < na; ++a)
        {
            pws.stage_fields[a]->sync_ghosts();
            const auto local_values = pws.stage_fields[a]->local_read_view();
            auto grad_write = pws.gradients[a]->owned_write_view();
            for (std::size_t owned = 0; owned < stencils.size(); ++owned)
            {
                const auto cell_lid = static_cast<local_ordinal_type>(owned);
                const auto gradient =
                    FVM::detail::apply_stored_scalar_gradient<vec3<scalar_type>>(stencils[owned], local_values, cell_lid);
                grad_write(cell_lid, 0) = gradient.x;
                grad_write(cell_lid, 1) = gradient.y;
                grad_write(cell_lid, 2) = gradient.z;
            }
            pws.gradients[a]->sync_ghosts();
        }
        std::fill(net_flux.begin(), net_flux.end(), 0.0);
        std::fill(esc_step.begin(), esc_step.end(), 0.0);

        using scalar_read_view_t = decltype(pws.stage_fields[0]->local_read_view());
        using vec_read_view_t = decltype(pws.gradients[0]->local_read_view());
        std::vector<scalar_read_view_t> c_views;
        std::vector<vec_read_view_t> g_views;
        c_views.reserve(na);
        g_views.reserve(na);
        for (std::size_t a = 0; a < na; ++a)
        {
            c_views.push_back(pws.stage_fields[a]->local_read_view());
            g_views.push_back(pws.gradients[a]->local_read_view());
        }

        for (std::size_t owned = 0; owned < owned_cells; ++owned)
        {
            const auto cell = static_cast<local_ordinal_type>(owned);
            const std::size_t begin = geometry.face_offsets[owned];
            const std::size_t end = geometry.face_offsets[owned + 1];
            for (std::size_t f_idx = begin; f_idx < end; ++f_idx)
            {
                const auto& face = geometry.faces[f_idx];
                if (face.interior)
                {
                    const double f_out =
                        (face.owned_orientation ? 1.0 : -1.0) * static_cast<double>(flux_view(face.face_lid, 0));
                    if (f_out == 0.0)
                    {
                        continue;
                    }
                    const bool cell_is_upwind = (f_out > 0.0);
                    const local_ordinal_type u = cell_is_upwind ? cell : face.other;
                    const local_ordinal_type d = cell_is_upwind ? face.other : cell;
                    const auto d_vec_raw = d_mesh->cell_center_vector(face.face_lid, cell);
                    const auto d_ud = cell_is_upwind ? d_vec_raw : (d_vec_raw * scalar_type{-1});

                    double phi_pop = 2.0;
                    for (std::size_t a = 0; a < na; ++a)
                    {
                        const double c_u = static_cast<double>(c_views[a](u, 0));
                        const double c_d = static_cast<double>(c_views[a](d, 0));
                        if (c_u <= 0.0)
                        {
                            if (c_d > 0.0)
                            {
                                phi_pop = 0.0;
                                break;
                            }
                            continue;
                        }
                        const double dp = c_d - c_u;
                        if (dp == 0.0)
                        {
                            continue;
                        }
                        const double gx = static_cast<double>(g_views[a](u, 0));
                        const double gy = static_cast<double>(g_views[a](u, 1));
                        const double gz = static_cast<double>(g_views[a](u, 2));
                        const double dm = 2.0 * (gx * d_ud.x + gy * d_ud.y + gz * d_ud.z) - dp;
                        const double r = dm / dp;
                        if (r <= 0.0)
                        {
                            phi_pop = 0.0;
                            continue;
                        }
                        double phi = std::min({2.0 * r, 0.5 * (1.0 + r), 2.0});
                        if (dp > 0.0)
                        {
                            phi = std::min(phi, (2.0 * c_u) / dp);
                        }
                        phi_pop = std::min(phi_pop, std::max(0.0, phi));
                    }
                    const double theta = 0.5 * phi_pop;
                    const double scale = dt_sub * std::abs(f_out);
                    for (std::size_t a = 0; a < na; ++a)
                    {
                        const double c_u = static_cast<double>(c_views[a](u, 0));
                        const double c_d = static_cast<double>(c_views[a](d, 0));
                        const double c_face = (1.0 - theta) * c_u + theta * c_d;
                        packet[a] = scale * std::max(0.0, c_face);
                    }
                    const double v_ref = std::min(
                        static_cast<double>(vmin_view(u, 0)), static_cast<double>(vmin_view(d, 0)));
                    if (should_return_packet(packet, v_ref, 0.0))
                    {
                        if (cell_is_upwind)
                        {
                            ++local_returned_packets;
                        }
                        continue;
                    }
                    const double sign = cell_is_upwind ? -1.0 : 1.0;
                    for (std::size_t a = 0; a < na; ++a)
                    {
                        net_flux[owned * na + a] += sign * packet[a];
                    }
                }
                else if (face.boundary && is_free_surface(face.face_lid))
                {
                    const double f_out = static_cast<double>(flux_view(face.face_lid, 0));
                    if (f_out <= 0.0)
                    {
                        continue;
                    }
                    const double scale = dt_sub * f_out;
                    for (std::size_t a = 0; a < na; ++a)
                    {
                        packet[a] = scale * std::max(0.0, static_cast<double>(c_views[a](cell, 0)));
                    }
                    const double v_ref = static_cast<double>(vmin_view(cell, 0));
                    const double escape_denom = new_vol[owned] * static_cast<double>(dt);
                    if (should_return_packet(packet, v_ref, escape_denom))
                    {
                        ++local_returned_packets;
                        continue;
                    }
                    for (std::size_t a = 0; a < na; ++a)
                    {
                        net_flux[owned * na + a] -= packet[a];
                        esc_step[owned * na + a] += packet[a];
                    }
                }
            }
        }
    };

    for (std::size_t m = 0; m < n_sub; ++m)
    {
        const double tau_next =
            (m + 1 == n_sub) ? 1.0 : static_cast<double>(m + 1) / static_cast<double>(n_sub);
        for (std::size_t owned = 0; owned < owned_cells; ++owned)
        {
            v_next[owned] = std::lerp(old_vol[owned], new_vol[owned], tau_next);
        }

        evaluate_stage(net_flux_1, esc_1);
        for (std::size_t a = 0; a < na; ++a)
        {
            auto dst = pws.stage_fields[a]->owned_write_view();
            for (std::size_t owned = 0; owned < owned_cells; ++owned)
            {
                const std::size_t idx = owned * na + a;
                const double q1 = q_m[idx] + net_flux_1[idx];
                q_1[idx] = q1;
                dst(owned, 0) = q1 / v_next[owned];
            }
        }

        evaluate_stage(net_flux_2, esc_2);
        for (std::size_t a = 0; a < na; ++a)
        {
            auto dst = pws.stage_fields[a]->owned_write_view();
            for (std::size_t owned = 0; owned < owned_cells; ++owned)
            {
                const std::size_t idx = owned * na + a;
                const double q2 = q_1[idx] + net_flux_2[idx];
                const double q_next = 0.5 * q_m[idx] + 0.5 * q2;
                q_m[idx] = q_next;
                escaped_total[idx] += 0.5 * esc_1[idx] + 0.5 * esc_2[idx];
                dst(owned, 0) = q_next / v_next[owned];
            }
        }
    }

    collective_detail::collective_local_validation(*d_mesh, "Reacting explicit population state publication",
        [&]
        {
            for (std::size_t a = 0; a < na; ++a)
            {
                auto field_dst = targets[active_cols[a]].field->owned_write_view();
                auto esc_dst = targets[active_cols[a]].escape->owned_write_view();
                const double dt_double = static_cast<double>(dt);
                for (std::size_t owned = 0; owned < owned_cells; ++owned)
                {
                    const std::size_t idx = owned * na + a;
                    const double q_final = q_m[idx];
                    if (!std::isfinite(q_final) || q_final < 0.0)
                    {
                        throw std::runtime_error(
                            "Reacting explicit population transport produced a negative or nonfinite inventory.");
                    }
                    const double c_final = q_final / new_vol[owned];
                    const double e_final = escaped_total[idx] / (new_vol[owned] * dt_double);
                    if (!std::isfinite(c_final) || !std::isfinite(e_final))
                    {
                        throw std::runtime_error(
                            "Reacting explicit population transport produced a nonfinite field or escape rate.");
                    }
                    field_dst(owned, 0) = c_final;
                    esc_dst(owned, 0) = e_final;
                }
            }
        });

    for (std::size_t a = 0; a < na; ++a)
    {
        targets[active_cols[a]].field->sync_ghosts();
    }

    unsigned long long local_ret = static_cast<unsigned long long>(local_returned_packets);
    unsigned long long global_ret = 0;
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_SUM, 1, &local_ret, &global_ret);
    multi_diag.upstream_returned_packets += static_cast<std::size_t>(global_ret);
}

} // namespace SimpleFluid

#include "equations/ReactingGasSpecies.ipp"
#include "equations/ReactingTransportAcceptance.tcc"
