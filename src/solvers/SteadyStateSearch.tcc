/**
 * @file SteadyStateSearch.tcc
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Template implementations for adaptive steady-state monitoring.
 * @version 0.1
 * @date 2026-07-29
 *
 * @copyright Copyright (c) 2026
 *
 */

#pragma once

#include "geometry/MeshConcepts.hh"
#include "solvers/FluidStepStatistics.hh"
#include "solvers/SteadyStateSearch.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace SimpleFluid
{

template <TpetraTypePack Pack>
SteadyStateFieldMonitor<Pack>::SteadyStateFieldMonitor(
    SP<const stored_mesh_type> mesh,
    scalar_type reference_temperature,
    SteadyStateUpdateScales scales)
    : d_stored_mesh(require_mesh(std::move(mesh))),
      d_reference_temperature(reference_temperature), d_scales(scales)
{
    if (!std::isfinite(reference_temperature))
    {
        throw std::invalid_argument("Steady-state reference temperature must be finite.");
    }
    const SteadyStateSearchOptions validation_options{.update_scales = d_scales};
    validate_steady_state_search_options(validation_options,
                                         validation_options.minimum_time_step);
}

template <TpetraTypePack Pack>
void SteadyStateFieldMonitor<Pack>::initialize(
    const stored_velocity_field_type& velocity,
    const stored_field_type& temperature,
    std::vector<stored_additional_field_type> additional_scalar_fields)
{
    if (!d_stored_mesh)
    {
        throw std::invalid_argument(
            "Steady-state FieldStored fields require a MeshHandle monitor.");
    }
    require_field_mesh(velocity, "velocity");
    require_field_mesh(temperature, "temperature");
    for (const auto& field : additional_scalar_fields)
    {
        require_field_mesh(field, "additional scalar field");
    }

    d_stored_velocity = &velocity;
    d_stored_temperature = &temperature;
    d_stored_additional_scalar_fields =
        std::move(additional_scalar_fields);
    capture_current_state();
    d_initialized = true;
}

template <TpetraTypePack Pack>
void SteadyStateFieldMonitor<Pack>::initialize(
    const stored_velocity_field_type& velocity,
    std::vector<stored_additional_field_type> additional_scalar_fields)
{
    if (!d_stored_mesh)
    {
        throw std::invalid_argument(
            "Steady-state FieldStored fields require a MeshHandle monitor.");
    }
    require_field_mesh(velocity, "velocity");
    for (const auto& field : additional_scalar_fields)
    {
        require_field_mesh(field, "additional scalar field");
    }

    d_stored_velocity = &velocity;
    d_stored_temperature = nullptr;
    d_stored_additional_scalar_fields =
        std::move(additional_scalar_fields);
    capture_current_state();
    d_initialized = true;
}

template <TpetraTypePack Pack>
SteadyStateUpdateRates<typename Pack::scalar_type>
SteadyStateFieldMonitor<Pack>::observe(scalar_type time_step)
{
    if (!d_initialized)
    {
        throw std::logic_error("Steady-state field monitor must be initialized first.");
    }
    if (!std::isfinite(time_step) || time_step <= scalar_type{})
    {
        throw std::invalid_argument("Steady-state field monitor requires a finite positive time "
                                    "step.");
    }

    const auto rates = observe_fields(time_step, *d_stored_mesh, *d_stored_velocity,
                                      d_stored_temperature, d_stored_additional_scalar_fields);
    capture_current_state();
    return rates;
}

template <TpetraTypePack Pack>
template<SimpleFluid::MeshType MeshType, class VelocityField, class TemperatureField,
         class AdditionalFields>
SteadyStateUpdateRates<typename Pack::scalar_type>
SteadyStateFieldMonitor<Pack>::observe_fields(
    scalar_type time_step,
    const MeshType& mesh,
    const VelocityField& velocity,
    const TemperatureField* temperature,
    const AdditionalFields& additional_scalar_fields)
{
    const size_t field_count = additional_scalar_fields.size();
    std::vector<scalar_type> local_sums(5 + 2 * field_count, scalar_type{});
    const auto velocity_values = velocity.owned_read_view();

    for (size_t owned = 0; owned < mesh.num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<local_ordinal_type>(owned);
        const auto volume = static_cast<scalar_type>(mesh.cell_volume(cell));
        local_sums[0] += volume;

        scalar_type velocity_delta_squared{};
        scalar_type velocity_state_squared{};
        for (size_t component = 0; component < 3; ++component)
        {
            const auto current = velocity_values(cell, component);
            const auto previous = d_previous_velocity[3 * owned + component];
            const auto delta = current - previous;
            velocity_delta_squared += delta * delta;
            velocity_state_squared += current * current;
        }
        local_sums[1] += velocity_delta_squared * volume;
        local_sums[2] += velocity_state_squared * volume;
    }

    if (temperature != nullptr)
    {
        const auto temperature_values = temperature->owned_read_view();
        for (size_t owned = 0; owned < mesh.num_owned_cells(); ++owned)
        {
            const auto cell = static_cast<local_ordinal_type>(owned);
            const auto volume =
                static_cast<scalar_type>(mesh.cell_volume(cell));
            const auto current_temperature = temperature_values(cell, 0);
            const auto temperature_delta =
                current_temperature - d_previous_temperature[owned];
            const auto relative_temperature =
                current_temperature - d_reference_temperature;
            local_sums[3] +=
                temperature_delta * temperature_delta * volume;
            local_sums[4] +=
                relative_temperature * relative_temperature * volume;
        }
    }

    for (size_t field_id = 0; field_id < field_count; ++field_id)
    {
        const auto accumulate_field = [&](const auto* field)
        {
            const auto values = field->owned_read_view();
            for (size_t owned = 0; owned < mesh.num_owned_cells(); ++owned)
            {
                const auto cell = static_cast<local_ordinal_type>(owned);
                const auto current = values(cell, 0);
                const auto delta =
                    current - d_previous_additional_fields[field_id][owned];
                const auto volume =
                    static_cast<scalar_type>(mesh.cell_volume(cell));
                local_sums[5 + 2 * field_id] += delta * delta * volume;
                local_sums[6 + 2 * field_id] += current * current * volume;
            }
        };
        using additional_field_type =
            typename AdditionalFields::value_type;
        if constexpr (std::is_same_v<additional_field_type,
                                     stored_additional_field_type>)
        {
            std::visit(accumulate_field, additional_scalar_fields[field_id]);
        }
        else
        {
            accumulate_field(additional_scalar_fields[field_id]);
        }
    }

    std::vector<scalar_type> global_sums(local_sums.size(), scalar_type{});
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM,
                       static_cast<int>(local_sums.size()), local_sums.data(), global_sums.data());
    if (!std::isfinite(global_sums[0]) || global_sums[0] <= scalar_type{})
    {
        throw std::runtime_error("Steady-state monitor requires a finite positive global volume.");
    }
    if (std::any_of(global_sums.begin() + 1, global_sums.end(), [](scalar_type sum) {
            return !std::isfinite(sum) || sum < scalar_type{};
        }))
    {
        throw std::runtime_error("Steady-state monitor found an invalid global squared sum.");
    }

    const auto relative_rate =
        [&](scalar_type delta_squared, scalar_type state_squared, real_t scale)
    {
        using std::sqrt;
        const auto delta_rms = sqrt(delta_squared / global_sums[0]);
        const auto state_rms = sqrt(state_squared / global_sums[0]);
        const auto denominator = time_step * std::max(state_rms, static_cast<scalar_type>(scale));
        if (!std::isfinite(denominator) || denominator <= scalar_type{})
        {
            throw std::runtime_error("Steady-state monitor requires finite positive update normalization.");
        }
        const auto rate = delta_rms / denominator;
        if (!std::isfinite(rate))
        {
            throw std::runtime_error("Steady-state monitor produced a non-finite update rate.");
        }
        return rate;
    };

    SteadyStateUpdateRates<scalar_type> rates;
    rates.velocity = relative_rate(global_sums[1], global_sums[2], d_scales.velocity);
    if (temperature != nullptr)
    {
        rates.temperature = relative_rate(
            global_sums[3], global_sums[4], d_scales.temperature);
    }
    for (size_t field_id = 0; field_id < field_count; ++field_id)
    {
        rates.turbulence = std::max(rates.turbulence, relative_rate(global_sums[5 + 2 * field_id],
                                                                    global_sums[6 + 2 * field_id],
                                                                    d_scales.turbulence));
    }
    return rates;
}

template <TpetraTypePack Pack>
SP<const typename SteadyStateFieldMonitor<Pack>::stored_mesh_type>
SteadyStateFieldMonitor<Pack>::require_mesh(SP<const stored_mesh_type> mesh)
{
    if (!mesh)
    {
        throw std::invalid_argument("Steady-state field monitor requires a non-null mesh.");
    }
    return mesh;
}

template <TpetraTypePack Pack>
template <class Field>
void SteadyStateFieldMonitor<Pack>::require_field_mesh(const Field& field, const char* name) const
{
    const auto expected_mesh = static_cast<const void*>(d_stored_mesh.get());
    if (static_cast<const void*>(field.mesh_ptr().get()) != expected_mesh)
    {
        throw std::invalid_argument(std::string("Steady-state ") + name +
                                    " belongs to a different mesh.");
    }
}

template <TpetraTypePack Pack>
void SteadyStateFieldMonitor<Pack>::require_field_mesh(
    const stored_additional_field_type& field,
    const char* name) const
{
    std::visit(
        [&](const auto* field_pointer)
        {
            if (field_pointer == nullptr)
            {
                throw std::invalid_argument(
                    "Steady-state additional field cannot be null.");
            }
            require_field_mesh(*field_pointer, name);
        },
        field);
}

template <TpetraTypePack Pack>
void SteadyStateFieldMonitor<Pack>::capture_current_state()
{
    {
        capture_current_state(
            *d_stored_mesh, *d_stored_velocity, d_stored_temperature,
            d_stored_additional_scalar_fields);
        return;
    }
}

template <TpetraTypePack Pack>
template<SimpleFluid::MeshType MeshType, class VelocityField, class TemperatureField,
         class AdditionalFields>
void SteadyStateFieldMonitor<Pack>::capture_current_state(
    const MeshType& mesh,
    const VelocityField& velocity,
    const TemperatureField* temperature,
    const AdditionalFields& additional_scalar_fields)
{
    const auto owned_cells = mesh.num_owned_cells();
    d_previous_velocity.resize(3 * owned_cells);
    d_previous_temperature.resize(temperature == nullptr ? 0 : owned_cells);
    d_previous_additional_fields.resize(additional_scalar_fields.size());

    const auto velocity_values = velocity.owned_read_view();
    for (size_t owned = 0; owned < owned_cells; ++owned)
    {
        const auto cell = static_cast<local_ordinal_type>(owned);
        for (size_t component = 0; component < 3; ++component)
        {
            d_previous_velocity[3 * owned + component] = velocity_values(cell, component);
        }
    }
    if (temperature != nullptr)
    {
        const auto temperature_values = temperature->owned_read_view();
        for (size_t owned = 0; owned < owned_cells; ++owned)
        {
            d_previous_temperature[owned] = temperature_values(
                static_cast<local_ordinal_type>(owned), 0);
        }
    }
    for (size_t field_id = 0; field_id < additional_scalar_fields.size(); ++field_id)
    {
        auto& previous = d_previous_additional_fields[field_id];
        previous.resize(owned_cells);
        const auto capture_field = [&](const auto* field)
        {
            const auto values = field->owned_read_view();
            for (size_t owned = 0; owned < owned_cells; ++owned)
            {
                previous[owned] = values(static_cast<local_ordinal_type>(owned), 0);
            }
        };
        using additional_field_type =
            typename AdditionalFields::value_type;
        if constexpr (std::is_same_v<additional_field_type,
                                     stored_additional_field_type>)
        {
            std::visit(capture_field, additional_scalar_fields[field_id]);
        }
        else
        {
            capture_field(additional_scalar_fields[field_id]);
        }
    }
}

template <class Scalar>
std::string
SteadyStateProgressLineFormatter<Scalar>::format(const SteadyStateStepStatistics<Scalar>& statistics,
                                         const FluidStepStatistics<Scalar>& solver_statistics)
{
    std::ostringstream line;
    line << std::scientific << std::setprecision(6) << "steady_step=" << statistics.iteration << '/'
         << statistics.maximum_steps << " time=" << statistics.time
         << " dt=" << statistics.time_step << " next_dt=" << statistics.next_time_step
         << " max_Co=" << statistics.maximum_courant_number
         << " update_rates(U=" << statistics.update_rates.velocity
         << ",T=" << statistics.update_rates.temperature
         << ",turbulence=" << statistics.update_rates.turbulence
         << ",max=" << statistics.update_rates.maximum()
         << ") steady_window=" << statistics.consecutive_converged_steps << '/'
         << statistics.required_consecutive_steps
         << " steady=" << (statistics.steady ? "yes" : "no")
         << " linear_converged=" << (statistics.solver_converged ? "yes" : "no")
         << " krylov_iterations=" << solver_statistics.krylov_iterations
         << " linear_tolerance=" << solver_statistics.achieved_tolerance;
    return line.str();
}

template<class Scalar>
std::string SteadyStateProgressLineFormatter<Scalar>::format(const SteadyStateStepStatistics<Scalar>& statistics,
    const FluidStepStatistics<Scalar>& solver_statistics,
    std::optional<std::type_identity_t<Scalar>> requested_linear_tolerance,
    std::optional<std::type_identity_t<Scalar>> next_requested_linear_tolerance)
{
    std::ostringstream line;
    line << format(statistics, solver_statistics) << std::scientific << std::setprecision(6);
    if (requested_linear_tolerance)
    {
        line << " requested_linear_tolerance=" << *requested_linear_tolerance;
    }
    if (next_requested_linear_tolerance)
    {
        line << " next_requested_linear_tolerance=" << *next_requested_linear_tolerance;
    }
    return line.str();
}

template <class Scalar>
std::string SteadyStateProgressLineFormatter<Scalar>::format_retry(int iteration, int retry,
                                                           int maximum_retries, Scalar time,
                                                           Scalar time_step, Scalar next_time_step,
                                                           std::string_view reason)
{
    std::ostringstream line;
    line << std::scientific << std::setprecision(6) << "steady_step=" << iteration
         << " rejected=yes retry=" << retry << '/' << maximum_retries << " time=" << time
         << " dt=" << time_step << " next_dt=" << next_time_step << " reason=\"" << reason << '"';
    return line.str();
}

template <class Scalar>
void SteadyStateProgressStream::write(const SteadyStateStepStatistics<Scalar>& statistics,
                                      const FluidStepStatistics<Scalar>& solver_statistics)
{
    d_output << SteadyStateProgressLineFormatter<Scalar>::format(statistics, solver_statistics) << std::endl;
}

template<class Scalar>
void SteadyStateProgressStream::write(const SteadyStateStepStatistics<Scalar>& statistics,
    const FluidStepStatistics<Scalar>& solver_statistics,
    std::optional<std::type_identity_t<Scalar>> requested_linear_tolerance,
    std::optional<std::type_identity_t<Scalar>> next_requested_linear_tolerance)
{
    d_output << SteadyStateProgressLineFormatter<Scalar>::format(
                    statistics, solver_statistics, requested_linear_tolerance, next_requested_linear_tolerance)
             << std::endl;
}

template <class Scalar>
void SteadyStateProgressStream::write_retry(int iteration, int retry, int maximum_retries,
                                            Scalar time, Scalar time_step, Scalar next_time_step,
                                            std::string_view reason)
{
    d_output << SteadyStateProgressLineFormatter<Scalar>::format_retry
                            (iteration, retry, maximum_retries,
                             time, time_step,
                             next_time_step, reason)
             << std::endl;
}

} // namespace SimpleFluid
