/**
 * @file PlanarHeadspaceModel.cc
 * @brief Vented and ideal-gas headspace laws and accepted mole accounting.
 */
#include "equations/PlanarFreeSurfaceClosure.hh"
#include "equations/details/PlanarFreeSurfaceInternal.hh"
#include "materials/GasInventoryProperties.hh"
#include "utils/details/Binary64Arithmetic.hh"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace SimpleFluid
{
namespace detail::planar_free_surface
{
[[nodiscard]] real_t sum_moles(const GasMolesBySpecies& moles)
{
    real_t total = 0.0;
    for (const auto& [species, value] : moles)
    {
        if (species.empty())
        {
            throw std::invalid_argument("Gas species names cannot be empty.");
        }
        if (!std::isfinite(value) || value < 0.0)
        {
            throw std::invalid_argument("Gas moles for species '" + species + "' must be finite and non-negative.");
        }
        total += value;
    }
    if (!std::isfinite(total))
    {
        throw std::overflow_error("Total gas moles are not finite.");
    }
    return total;
}

void add_moles(GasMolesBySpecies& destination, const GasMolesBySpecies& source)
{
    static_cast<void>(sum_moles(source));
    for (const auto& [species, value] : source)
    {
        destination[species] += value;
        if (!std::isfinite(destination[species]))
        {
            throw std::overflow_error("Accumulated gas moles for species '" + species + "' are not finite.");
        }
    }
}

void add_compensated_moles(GasMolesBySpecies& values, GasMoleSums& sums, const GasMolesBySpecies& events)
{
    static_cast<void>(sum_moles(events));
    for (const auto& [name, amount] : events)
    {
        const auto value = detail::binary64::add_to_storage_sum(sums[name], amount);
        const real_t stored = static_cast<real_t>(value);
        if (!std::isfinite(value) || !std::isfinite(stored) || (value != 0 && stored == 0))
            throw std::overflow_error("Accepted species accumulation is not representable.");
        values[name] = stored;
    }
}

void validate_headspace_options(const HeadspaceOptions& headspace)
{
    if (!finite_positive(headspace.ambient_pressure) || !finite_positive(headspace.initial_pressure))
    {
        throw std::invalid_argument("Headspace pressures must be finite positive absolute pressures [Pa].");
    }
    if (!finite_positive(headspace.initial_temperature))
    {
        throw std::invalid_argument("Headspace initial temperature must be finite and positive [K].");
    }
    if (!finite_positive(headspace.gas_constant) || !finite_positive(headspace.compressibility_factor))
    {
        throw std::invalid_argument("Headspace gas constant and compressibility factor must be finite and positive.");
    }
    if (!finite_positive(headspace.total_internal_volume))
    {
        throw std::invalid_argument("Headspace total internal vessel volume must be finite and positive [m^3].");
    }
    const auto initial_moles = sum_moles(headspace.initial_moles);
    if (headspace.mode == HeadspaceMode::Vented)
    {
        if (!headspace.initial_moles.empty() || !headspace.infer_initial_moles)
        {
            throw std::invalid_argument(
                "Explicit initial headspace moles are supported only by the closed headspace model.");
        }
    }
    else if (headspace.infer_initial_moles && !headspace.initial_moles.empty())
    {
        throw std::invalid_argument(
            "Closed-headspace initial moles are ambiguous: either infer them from the initial state or provide an "
            "explicit inventory, but not both.");
    }
    else if (!headspace.infer_initial_moles && !(initial_moles > 0.0))
    {
        throw std::invalid_argument("A closed headspace with explicit initial moles requires a positive inventory.");
    }
    if (headspace.temperature_mode == HeadspaceTemperatureMode::Prescribed)
    {
        if (headspace.prescribed_temperature_times.empty() ||
            headspace.prescribed_temperature_times.size() != headspace.prescribed_temperature_values.size())
        {
            throw std::invalid_argument(
                "Prescribed headspace temperature times and values must have the same nonzero size.");
        }
        for (size_t index = 0; index < headspace.prescribed_temperature_times.size(); ++index)
        {
            if (!std::isfinite(headspace.prescribed_temperature_times[index]) ||
                !finite_positive(headspace.prescribed_temperature_values[index]))
            {
                throw std::invalid_argument(
                    "Prescribed headspace times must be finite and temperatures finite and positive.");
            }
            if (index > 0 &&
                !(headspace.prescribed_temperature_times[index] > headspace.prescribed_temperature_times[index - 1]))
            {
                throw std::invalid_argument("Prescribed headspace temperature times must be strictly increasing.");
            }
        }
    }
}
} // namespace detail::planar_free_surface

namespace
{
using detail::planar_free_surface::add_compensated_moles;
using detail::planar_free_surface::add_moles;
using detail::planar_free_surface::finite_positive;
using detail::planar_free_surface::sum_moles;
using detail::planar_free_surface::validate_headspace_options;

[[nodiscard]] GasMolesBySpecies added_moles(GasMolesBySpecies destination, const GasMolesBySpecies& source)
{
    add_moles(destination, source);
    return destination;
}

[[nodiscard]] real_t configured_usable_volume(const FreeSurfaceVesselOptions& vessel)
{
    if (vessel.mode == VesselVolumeMapMode::ConstantArea)
    {
        return vessel.cross_section_area * (vessel.top_elevation - vessel.bottom_elevation);
    }
    if (vessel.volume_table.empty())
    {
        return std::numeric_limits<real_t>::quiet_NaN();
    }
    return vessel.volume_table.back();
}
} // namespace

real_t prescribed_headspace_temperature(const HeadspaceOptions& options, real_t time)
{
    if (options.temperature_mode != HeadspaceTemperatureMode::Prescribed)
    {
        throw std::invalid_argument("prescribed_headspace_temperature requires the prescribed temperature model.");
    }
    validate_headspace_options(options);
    if (!std::isfinite(time))
    {
        throw std::invalid_argument("Headspace temperature interpolation time must be finite [s].");
    }
    const auto& times = options.prescribed_temperature_times;
    const auto& values = options.prescribed_temperature_values;
    if (time < times.front() || time > times.back())
    {
        throw std::out_of_range("Headspace temperature interpolation time is outside the prescribed history.");
    }
    if (time == times.front())
    {
        return values.front();
    }
    if (time == times.back())
    {
        return values.back();
    }
    const auto upper = std::upper_bound(times.begin(), times.end(), time);
    const auto upper_index = static_cast<size_t>(std::distance(times.begin(), upper));
    const auto lower_index = upper_index - 1;
    const auto fraction = (time - times[lower_index]) / (times[upper_index] - times[lower_index]);
    return values[lower_index] + fraction * (values[upper_index] - values[lower_index]);
}

HeadspaceModel::HeadspaceModel(HeadspaceOptions options) : HeadspaceModel(std::move(options), HeadspaceMetadata{}) {}

HeadspaceModel::HeadspaceModel(HeadspaceOptions options, HeadspaceMetadata metadata)
    : d_options(std::move(options)), d_metadata(std::move(metadata))
{
    validate_headspace_options(d_options);
    d_state.pressure =
        d_options.mode == HeadspaceMode::Vented ? d_options.ambient_pressure : d_options.initial_pressure;
    d_state.temperature = d_options.initial_temperature;
}

const HeadspaceOptions& HeadspaceModel::options() const noexcept
{
    return d_options;
}

const HeadspaceMetadata& HeadspaceModel::metadata() const noexcept
{
    return d_metadata;
}

const HeadspaceState& HeadspaceModel::state() const noexcept
{
    return d_state;
}

real_t HeadspaceModel::temperature(real_t supplied_temperature) const
{
    if (d_options.temperature_mode == HeadspaceTemperatureMode::Fixed)
    {
        return d_options.initial_temperature;
    }
    if (!finite_positive(supplied_temperature))
    {
        const auto source = d_options.temperature_mode == HeadspaceTemperatureMode::Prescribed ? "prescribed"
                            : d_options.temperature_mode == HeadspaceTemperatureMode::External ? "external"
                                                                                               : "bulk-liquid";
        throw std::invalid_argument(
            std::string("A finite positive ") + source + " headspace temperature [K] is required for this update.");
    }
    return supplied_temperature;
}

real_t HeadspaceModel::availableVolume(real_t pool_volume) const
{
    if (!std::isfinite(pool_volume) || pool_volume < 0.0)
    {
        throw std::invalid_argument("Pool volume must be finite and non-negative [m^3].");
    }
    return d_options.total_internal_volume - pool_volume;
}

void HeadspaceModel::setState(HeadspaceState state) noexcept
{
    d_state = state;
}

VentedHeadspaceModel::VentedHeadspaceModel(HeadspaceOptions options) : HeadspaceModel(std::move(options))
{
    if (d_options.mode != HeadspaceMode::Vented)
    {
        throw std::invalid_argument("VentedHeadspaceModel requires vented options.");
    }
}

std::unique_ptr<HeadspaceModel> VentedHeadspaceModel::clone() const
{
    return std::make_unique<VentedHeadspaceModel>(*this);
}

HeadspaceMode VentedHeadspaceModel::mode() const noexcept
{
    return HeadspaceMode::Vented;
}

void VentedHeadspaceModel::initialize(real_t pool_volume, real_t supplied_temperature)
{
    const auto initial = trialState(pool_volume, supplied_temperature, {});
    d_vented_moles.clear();
    d_vented_sums.clear();
    setState(initial);
}

HeadspaceState VentedHeadspaceModel::trialState(
    real_t pool_volume, real_t supplied_temperature, const GasMolesBySpecies& escaped_moles) const
{
    static_cast<void>(sum_moles(escaped_moles));
    return {.pressure = d_options.ambient_pressure,
        .volume = std::max(0.0, availableVolume(pool_volume)),
        .temperature = temperature(supplied_temperature),
        .total_moles = 0.0};
}

void VentedHeadspaceModel::commit(const HeadspaceState& state, const GasMolesBySpecies& escaped_moles)
{
    if (state.pressure != d_options.ambient_pressure || !std::isfinite(state.volume) || state.volume < 0.0 ||
        !finite_positive(state.temperature))
    {
        throw std::invalid_argument("Invalid thermodynamic state supplied to vented headspace.");
    }
    auto prospective = d_vented_moles;
    auto prospective_sums = d_vented_sums;
    add_compensated_moles(prospective, prospective_sums, escaped_moles);
    d_vented_moles = std::move(prospective);
    d_vented_sums = std::move(prospective_sums);
    setState(state);
}

const GasMolesBySpecies& VentedHeadspaceModel::headspaceMoles() const noexcept
{
    return d_empty_headspace;
}

const GasMolesBySpecies& VentedHeadspaceModel::ventedMoles() const noexcept
{
    return d_vented_moles;
}

ClosedIdealGasHeadspaceModel::ClosedIdealGasHeadspaceModel(HeadspaceOptions options)
    : HeadspaceModel(std::move(options))
{
    if (d_options.mode != HeadspaceMode::Closed)
    {
        throw std::invalid_argument("ClosedIdealGasHeadspaceModel requires closed options.");
    }
}

std::unique_ptr<HeadspaceModel> ClosedIdealGasHeadspaceModel::clone() const
{
    return std::make_unique<ClosedIdealGasHeadspaceModel>(*this);
}

HeadspaceMode ClosedIdealGasHeadspaceModel::mode() const noexcept
{
    return HeadspaceMode::Closed;
}

void ClosedIdealGasHeadspaceModel::initialize(real_t pool_volume, real_t supplied_temperature)
{
    const auto headspace_volume = availableVolume(pool_volume);
    const auto headspace_temperature = temperature(supplied_temperature);
    if (!(headspace_volume > 0.0))
    {
        throw std::domain_error("Closed headspace initialization requires positive headspace volume; the vessel is "
                                "overfilled or has zero headspace.");
    }
    GasMolesBySpecies initial_moles;
    if (d_options.infer_initial_moles)
    {
        initial_moles = {
            {"initialHeadspace", gas_inventory_detail::constant_z_moles(d_options.initial_pressure, headspace_volume,
                                     d_options.compressibility_factor, d_options.gas_constant, headspace_temperature)}};
    }
    else
    {
        initial_moles = d_options.initial_moles;
    }
    const auto total_moles = sum_moles(initial_moles);
    const auto pressure = gas_inventory_detail::constant_z_pressure(
        total_moles, d_options.compressibility_factor, d_options.gas_constant, headspace_temperature, headspace_volume);
    if (!finite_positive(pressure))
    {
        throw std::overflow_error("Closed-headspace initial pressure is not finite and positive.");
    }
    const HeadspaceState initialized{.pressure = pressure,
        .volume = headspace_volume,
        .temperature = headspace_temperature,
        .total_moles = total_moles};
    if (!d_options.infer_initial_moles)
    {
        const auto scale = std::max({1.0, std::abs(initialized.pressure), std::abs(d_options.initial_pressure)});
        const auto tolerance = 1.0e-8 + 1.0e-10 * scale;
        if (std::abs(initialized.pressure - d_options.initial_pressure) > tolerance)
        {
            throw std::invalid_argument(
                "Explicit closed-headspace initial moles are inconsistent with the configured initial pressure, "
                "temperature, and available volume.");
        }
    }
    d_headspace_moles = std::move(initial_moles);
    setState(initialized);
}

HeadspaceState ClosedIdealGasHeadspaceModel::trialState(
    real_t pool_volume, real_t supplied_temperature, const GasMolesBySpecies& escaped_moles) const
{
    const auto volume = availableVolume(pool_volume);
    if (!(volume > 0.0))
    {
        throw std::domain_error(
            "Closed headspace requires positive headspace volume; the vessel is overfilled or has zero headspace.");
    }
    const auto gas_temperature = temperature(supplied_temperature);
    const auto prospective_moles = added_moles(d_headspace_moles, escaped_moles);
    const auto total_moles = sum_moles(prospective_moles);
    if (!(total_moles > 0.0))
    {
        throw std::domain_error(
            "Closed headspace requires a positive gas inventory to maintain positive absolute pressure.");
    }
    const auto pressure = gas_inventory_detail::constant_z_pressure(
        total_moles, d_options.compressibility_factor, d_options.gas_constant, gas_temperature, volume);
    if (!finite_positive(pressure))
    {
        throw std::overflow_error("Closed-headspace ideal-gas pressure is not finite and positive.");
    }
    return {.pressure = pressure, .volume = volume, .temperature = gas_temperature, .total_moles = total_moles};
}

void ClosedIdealGasHeadspaceModel::commit(const HeadspaceState& state, const GasMolesBySpecies& escaped_moles)
{
    if (!finite_positive(state.pressure) || !finite_positive(state.volume) || !finite_positive(state.temperature) ||
        !finite_positive(state.total_moles))
    {
        throw std::invalid_argument("Invalid thermodynamic state supplied to closed headspace.");
    }
    auto prospective = d_headspace_moles;
    add_moles(prospective, escaped_moles);
    const auto expected_total = sum_moles(prospective);
    const auto expected_pressure = gas_inventory_detail::constant_z_pressure(
        expected_total, d_options.compressibility_factor, d_options.gas_constant, state.temperature, state.volume);
    const auto tolerance = 1.0e-8 + 1.0e-10 * std::max(expected_pressure, state.pressure);
    if (std::abs(expected_total - state.total_moles) > 1.0e-12 * std::max(1.0, expected_total) ||
        std::abs(expected_pressure - state.pressure) > tolerance)
    {
        throw std::invalid_argument("Closed headspace state does not satisfy its ideal-gas inventory closure.");
    }
    d_headspace_moles = std::move(prospective);
    setState(state);
}

const GasMolesBySpecies& ClosedIdealGasHeadspaceModel::headspaceMoles() const noexcept
{
    return d_headspace_moles;
}

const GasMolesBySpecies& ClosedIdealGasHeadspaceModel::ventedMoles() const noexcept
{
    return d_empty_vent;
}

std::unique_ptr<HeadspaceModel> make_headspace_model(const FreeSurfaceOptions& options)
{
    auto headspace = options.headspace;
    // validate_free_surface_options() requires any explicit headspace value to
    // agree with the vessel value.  Keep the vessel as the single authoritative
    // capacity used at runtime as well as during validation.
    headspace.total_internal_volume = std::isfinite(options.vessel.total_internal_volume)
                                          ? options.vessel.total_internal_volume
                                          : configured_usable_volume(options.vessel);
    if (headspace.mode == HeadspaceMode::Vented)
    {
        return std::make_unique<VentedHeadspaceModel>(std::move(headspace));
    }
    return std::make_unique<ClosedIdealGasHeadspaceModel>(std::move(headspace));
}
} // namespace SimpleFluid
