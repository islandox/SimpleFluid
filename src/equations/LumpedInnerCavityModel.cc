#include "equations/LumpedInnerCavityModel.hh"

#include "equations/GrayDiffuseEnclosure.hh"
#include "equations/ConvectionBoundary.hh"
#include "materials/GasInventoryProperties.hh"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace SimpleFluid
{
namespace
{
constexpr real_t stefan_boltzmann = 5.670374419e-8;

void positive(real_t value, const char* label)
{
    if (!std::isfinite(value) || value <= 0.0)
        throw std::invalid_argument(std::string("Lumped inner cavity requires positive finite ") + label + '.');
}

void nonnegative(real_t value, const char* label)
{
    if (!std::isfinite(value) || value < 0.0)
        throw std::invalid_argument(std::string("Lumped inner cavity requires nonnegative finite ") + label + '.');
}

real_t saturation(const LumpedInnerCavityOptions& o, real_t temperature)
{
    const auto value = o.saturation_pressure(temperature);
    positive(value, "saturation pressure");
    return value;
}

real_t vapor_enthalpy(const LumpedInnerCavityOptions& o, real_t temperature)
{
    return gas_inventory_detail::moist_air_vapor_enthalpy(
        temperature, o.reference_temperature, o.reference_latent_heat, o.vapor_cp);
}

real_t liquid_enthalpy(const LumpedInnerCavityOptions& o, real_t temperature)
{
    return gas_inventory_detail::moist_air_liquid_enthalpy(temperature, o.reference_temperature, o.liquid_cp);
}

real_t energy(const LumpedInnerCavityOptions& o, real_t temperature, real_t mass)
{
    return gas_inventory_detail::moist_air_internal_energy(temperature, o.reference_temperature,
        o.reference_latent_heat, o.dry_air_mass, mass, o.dry_air_cp, o.vapor_cp, o.dry_air_gas_constant,
        o.vapor_gas_constant);
}

} // namespace

real_t LumpedInnerCavityModel::finite(real_t value)
{
    if (!std::isfinite(value))
        throw std::overflow_error("Lumped inner cavity produced a non-finite value.");
    return value;
}

void LumpedInnerCavityModel::validate_trial_state(const LumpedInnerCavityState& state) const
{
    const auto& o = d_options;
    positive(state.temperature, "air temperature");
    nonnegative(state.humidity_ratio, "humidity ratio");
    if (state.temperature < o.minimum_temperature || state.temperature > o.maximum_temperature)
        throw std::out_of_range("Lumped inner cavity air temperature is outside its configured bracket.");
    const auto mass = finite(o.dry_air_mass * state.humidity_ratio);
    const auto vapor_pressure = finite(
        gas_inventory_detail::ideal_gas_partial_pressure(mass, o.vapor_gas_constant, state.temperature, o.volume));
    positive(gas_inventory_detail::moist_air_pressure(o.dry_air_mass, o.dry_air_gas_constant, mass,
        o.vapor_gas_constant, state.temperature, o.volume), "absolute pressure");
    finite(vapor_pressure / saturation(o, state.temperature));
    energy(o, state.temperature, mass);
}

auto LumpedInnerCavityModel::prepare_surfaces(
    std::span<const cavity_detail::SurfaceSample> surfaces, std::span<const real_t> factors) const
    -> std::vector<PreparedSurface>
{
    const auto& o = d_options;
    const auto air_temperature = d_state.temperature;
    const auto n = surfaces.size();
    if (!factors.empty() && (n == 0 || factors.size() / n != n || factors.size() % n != 0))
        throw std::invalid_argument("Lumped inner cavity requires an N by N view-factor matrix.");
    std::vector<PreparedSurface> result;
    for (const auto& sample : surfaces)
    {
        const auto& s = *sample.properties;
        positive(sample.area, "surface area");
        positive(sample.temperature, "surface temperature");
        nonnegative(s.mass_transfer_coefficient, "mass transfer coefficient");
        if (s.moisture_exchange != CavityMoistureExchange::Impermeable &&
            s.moisture_exchange != CavityMoistureExchange::LiquidSurface &&
            s.moisture_exchange != CavityMoistureExchange::CondensationOnly)
            throw std::invalid_argument("Unknown inner cavity moisture exchange mode.");
        auto boundary = s.convection;
        boundary.ambient_temperature = air_temperature;
        if (!s.convection_coefficient && boundary.correlation != ConvectionCorrelation::Constant &&
            boundary.correlation != ConvectionCorrelation::ChurchillChuVerticalPlate)
            throw std::invalid_argument("Inner cavity convection requires constant h or natural convection.");
        const auto h = s.convection_coefficient
                           ? s.convection_coefficient(sample.temperature, air_temperature)
                           : evaluate_convection(boundary, sample.temperature).heat_transfer_coefficient;
        nonnegative(h, "heat transfer coefficient");
        const bool wet = s.moisture_exchange != CavityMoistureExchange::Impermeable;
        const auto b = wet ? finite(sample.area * s.mass_transfer_coefficient /
                                    (o.vapor_gas_constant * (0.5 * sample.temperature + 0.5 * air_temperature)))
                           : 0.0;
        const auto hv = vapor_enthalpy(o, sample.temperature);
        const auto hl = liquid_enthalpy(o, sample.temperature);
        if (wet)
            positive(hv - hl, "latent heat at the surface");
        result.push_back({h, finite(sample.area * h), b, wet ? saturation(o, sample.temperature) : 0.0, hv, hl});
    }
    return result;
}

auto LumpedInnerCavityModel::prepare_radiation(
    std::span<const cavity_detail::SurfaceSample> surfaces, std::span<const real_t> factors) -> RadiationInput
{
    const auto n = surfaces.size();
    RadiationInput input;
    input.areas.resize(n);
    input.emissivities.resize(n);
    input.exchange_areas.resize(factors.size());
    input.emission.resize(n);
    const auto reference_temperature = surfaces.front().temperature;
    input.reference_blackbody = finite(stefan_boltzmann * std::pow(reference_temperature, 4));
    for (std::size_t i = 0; i < n; ++i)
    {
        input.areas[i] = surfaces[i].area;
        input.emissivities[i] = surfaces[i].properties->emissivity;
        input.emission[i] = GrayDiffuseEnclosure::blackbody_delta(surfaces[i].temperature, reference_temperature);
        for (std::size_t j = 0; j < n; ++j)
        {
            nonnegative(factors[i * n + j], "view factor");
            if (factors[i * n + j] > 1.0)
                throw std::invalid_argument("Lumped inner cavity view factors must be at most one.");
            input.exchange_areas[i * n + j] = finite(input.areas[i] * factors[i * n + j]);
        }
    }
    return input;
}

real_t LumpedInnerCavityModel::mass_rate(const InnerCavitySurface& s, const PreparedSurface& p, real_t vapor_pressure)
{
    const auto rate = finite(p.mass_conductance * (p.equilibrium_pressure - vapor_pressure));
    return s.moisture_exchange == CavityMoistureExchange::CondensationOnly ? std::min(0.0, rate) : rate;
}

real_t LumpedInnerCavityModel::vapor_mass_residual(real_t pressure_per_mass, real_t mass, real_t old_mass, real_t dt,
    std::span<const cavity_detail::SurfaceSample> surfaces, std::span<const PreparedSurface> prepared)
{
    real_t rate = 0.0;
    for (std::size_t i = 0; i < surfaces.size(); ++i)
        rate = finite(rate + mass_rate(*surfaces[i].properties, prepared[i], finite(pressure_per_mass * mass)));
    return finite(mass - old_mass - dt * rate);
}

LumpedInnerCavityExchange LumpedInnerCavityModel::exchange(real_t temperature, real_t mass,
    std::span<const cavity_detail::SurfaceSample> surfaces, std::span<const PreparedSurface> prepared) const
{
    const auto& o = d_options;
    LumpedInnerCavityExchange result;
    const auto pv =
        finite(gas_inventory_detail::ideal_gas_partial_pressure(mass, o.vapor_gas_constant, temperature, o.volume));
    for (std::size_t i = 0; i < surfaces.size(); ++i)
    {
        const auto& p = prepared[i];
        InnerCavitySurfaceExchange s;
        s.heat_transfer_coefficient = p.h;
        s.vapor_mass_rate = mass_rate(*surfaces[i].properties, p, pv);
        s.sensible_heat_rate = finite(p.heat_conductance * (surfaces[i].temperature - temperature));
        s.latent_heat_rate = finite(s.vapor_mass_rate * (p.hv - p.hl));
        s.radiation_heat_rate = p.radiation;
        s.heat_rate = finite(s.sensible_heat_rate + s.latent_heat_rate + s.radiation_heat_rate);
        s.energy_rate = finite(s.heat_rate + s.vapor_mass_rate * p.hl);
        result.vapor_mass_rate = finite(result.vapor_mass_rate + s.vapor_mass_rate);
        result.air_energy_rate = finite(result.air_energy_rate + s.sensible_heat_rate + s.vapor_mass_rate * p.hv);
        result.surfaces.push_back(s);
    }
    return result;
}

LumpedInnerCavityStep LumpedInnerCavityModel::evaluate_trial(real_t temperature, real_t mass, real_t old_mass,
    real_t old_energy, real_t dt, std::span<const cavity_detail::SurfaceSample> surfaces,
    std::span<const PreparedSurface> prepared) const
{
    LumpedInnerCavityStep step;
    step.state = {temperature, finite(mass / d_options.dry_air_mass)};
    step.exchange = exchange(temperature, mass, surfaces, prepared);
    step.mass_balance_residual = finite(mass - old_mass - dt * step.exchange.vapor_mass_rate);
    step.energy_balance_residual =
        finite(energy(d_options, temperature, mass) - old_energy - dt * step.exchange.air_energy_rate);
    return step;
}

LumpedInnerCavityModel::LumpedInnerCavityModel(LumpedInnerCavityOptions options, LumpedInnerCavityState initial_state)
    : d_options(std::move(options)), d_state(initial_state)
{
    const auto& o = d_options;
    positive(o.volume, "gas volume");
    positive(o.dry_air_mass, "dry-air mass");
    positive(o.dry_air_gas_constant, "dry-air gas constant");
    positive(o.vapor_gas_constant, "vapor gas constant");
    positive(o.dry_air_cp - o.dry_air_gas_constant, "dry-air cv");
    positive(o.vapor_cp - o.vapor_gas_constant, "vapor cv");
    positive(o.liquid_cp, "liquid cp");
    positive(o.reference_temperature, "reference temperature");
    positive(o.reference_latent_heat, "reference latent heat");
    positive(o.minimum_temperature, "minimum temperature");
    positive(o.maximum_temperature, "maximum temperature");
    if (o.minimum_temperature >= o.maximum_temperature || !o.saturation_pressure)
        throw std::invalid_argument("Lumped inner cavity requires an ordered temperature bracket and saturation law.");
    validate_trial_state(d_state);
}

void LumpedInnerCavityModel::set_state(LumpedInnerCavityState state)
{
    validate_trial_state(state);
    commit_validated_state(state);
}

real_t LumpedInnerCavityModel::vapor_mass() const
{
    return d_options.dry_air_mass * d_state.humidity_ratio;
}
real_t LumpedInnerCavityModel::vapor_pressure() const
{
    return gas_inventory_detail::ideal_gas_partial_pressure(
        vapor_mass(), d_options.vapor_gas_constant, d_state.temperature, d_options.volume);
}
real_t LumpedInnerCavityModel::pressure() const
{
    return gas_inventory_detail::moist_air_pressure(d_options.dry_air_mass, d_options.dry_air_gas_constant,
        vapor_mass(), d_options.vapor_gas_constant, d_state.temperature, d_options.volume);
}
real_t LumpedInnerCavityModel::relative_humidity() const
{
    return finite(vapor_pressure() / saturation(d_options, d_state.temperature));
}
real_t LumpedInnerCavityModel::internal_energy() const
{
    return energy(d_options, d_state.temperature, vapor_mass());
}

void LumpedInnerCavityModel::validate_trial_balance(
    const LumpedInnerCavityStep& result, real_t old_mass, real_t old_energy, real_t time_step) const
{
    validate_trial_state(result.state);
    // Reject loss of closure from overflow/cancellation rather than committing an
    // apparently successful step. Tolerances are relative to stored/transferred quantities.
    const auto mass_scale = std::max({old_mass, d_options.dry_air_mass * result.state.humidity_ratio,
        std::abs(time_step * result.exchange.vapor_mass_rate), real_t{1.0e-12}});
    const auto energy_scale = std::max({std::abs(old_energy), std::abs(time_step * result.exchange.air_energy_rate),
        d_options.dry_air_mass * (d_options.dry_air_cp - d_options.dry_air_gas_constant) * result.state.temperature});
    if (std::abs(result.mass_balance_residual) > 1.0e-10 * mass_scale ||
        std::abs(result.energy_balance_residual) > 1.0e-10 * energy_scale)
        throw std::runtime_error("Lumped inner cavity implicit balance did not converge; reduce the time step.");
}

} // namespace SimpleFluid
