#include "solvers/LumpedInnerCavityDriver.hh"

#include "solvers/GrayDiffuseEnclosureDriver.hh"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace SimpleFluid
{
namespace
{
std::vector<cavity_detail::SurfaceSample> surface_samples(std::span<const InnerCavitySurface> surfaces)
{
    std::unordered_set<std::string> names;
    std::vector<cavity_detail::SurfaceSample> samples;
    samples.reserve(surfaces.size());
    for (const auto& surface : surfaces)
    {
        if (surface.name.empty() || !names.insert(surface.name).second)
            throw std::invalid_argument("Lumped inner cavity surface names must be nonempty and unique.");
        samples.push_back({&surface, surface.area, surface.temperature});
    }
    return samples;
}
} // namespace

auto LumpedInnerCavityDriver::prepare(const LumpedInnerCavityModel& model,
    std::span<const cavity_detail::SurfaceSample> surfaces, std::span<const real_t> factors)
    -> std::vector<LumpedInnerCavityModel::PreparedSurface>
{
    auto prepared = model.prepare_surfaces(surfaces, factors);
    if (!factors.empty())
    {
        auto input = model.prepare_radiation(surfaces, factors);
        const GrayDiffuseEnclosureDriver enclosure(
            std::move(input.areas), std::move(input.exchange_areas), std::move(input.emissivities));
        const auto radiation = enclosure.evaluate(input.emission, input.reference_blackbody);
        for (std::size_t i = 0; i < prepared.size(); ++i)
            prepared[i].radiation = radiation.outward_heat_rate[i];
    }
    return prepared;
}

// The implicit mass residual is continuous and strictly increasing, including
// condensation-only switches. Bracketing makes vapor depletion impossible.
real_t LumpedInnerCavityDriver::implicit_mass(const LumpedInnerCavityOptions& options, real_t temperature, real_t old_mass,
    real_t dt, std::span<const cavity_detail::SurfaceSample> surfaces,
    std::span<const LumpedInnerCavityModel::PreparedSurface> prepared)
{
    using Model = LumpedInnerCavityModel;
    const auto pressure_per_mass = Model::finite(options.vapor_gas_constant * temperature / options.volume);
    real_t lower = 0.0, upper = old_mass;
    bool active = false;
    for (const auto& p : prepared)
        if (p.mass_conductance > 0.0)
        {
            active = true;
            upper = std::max(upper, Model::finite(p.equilibrium_pressure / pressure_per_mass));
        }
    if (!active)
        return old_mass;
    const auto residual_at = [&](real_t mass)
    {
        return Model::vapor_mass_residual(pressure_per_mass, mass, old_mass, dt, surfaces, prepared);
    };
    // An inactive condensation-only wall must not manufacture traces of vapor
    // by stopping a bisection near the exact dry endpoint.
    if (residual_at(old_mass) == 0.0)
        return old_mass;
    for (int iteration = 0; iteration < 100; ++iteration)
    {
        const auto mass = std::midpoint(lower, upper);
        if (mass == lower || mass == upper)
            break;
        const auto residual = residual_at(mass);
        if (residual == 0.0)
            return mass;
        if (residual > 0.0)
            upper = mass;
        else
            lower = mass;
    }
    return std::midpoint(lower, upper);
}

LumpedInnerCavityExchange LumpedInnerCavityDriver::evaluate(const LumpedInnerCavityModel& model,
    std::span<const InnerCavitySurface> surfaces, std::span<const real_t> factors) const
{
    return evaluate_samples(model, surface_samples(surfaces), factors);
}

LumpedInnerCavityStep LumpedInnerCavityDriver::preview(const LumpedInnerCavityModel& model, real_t dt,
    std::span<const InnerCavitySurface> surfaces, std::span<const real_t> factors) const
{
    return preview_samples(model, dt, surface_samples(surfaces), factors);
}

LumpedInnerCavityStep LumpedInnerCavityDriver::advance(LumpedInnerCavityModel& model, real_t dt,
    std::span<const InnerCavitySurface> surfaces, std::span<const real_t> factors) const
{
    auto result = preview(model, dt, surfaces, factors);
    model.commit_validated_state(result.state);
    return result;
}

LumpedInnerCavityExchange LumpedInnerCavityDriver::evaluate_samples(const LumpedInnerCavityModel& model,
    std::span<const cavity_detail::SurfaceSample> surfaces, std::span<const real_t> factors)
{
    const auto prepared = prepare(model, surfaces, factors);
    return model.exchange(model.state().temperature, model.vapor_mass(), surfaces, prepared);
}

LumpedInnerCavityStep LumpedInnerCavityDriver::preview_samples(const LumpedInnerCavityModel& model, real_t time_step,
    std::span<const cavity_detail::SurfaceSample> surfaces, std::span<const real_t> factors)
{
    if (!std::isfinite(time_step) || time_step <= 0.0)
        throw std::invalid_argument("Lumped inner cavity requires positive finite time step.");
    const auto prepared = prepare(model, surfaces, factors);
    if (surfaces.empty())
    {
        // No exchanges means exact conservation; avoid energy subtraction and
        // the humidity-to-mass round trip in the implicit solve.
        model.validate_trial_state(model.state());
        LumpedInnerCavityStep step;
        step.state = model.state();
        return step;
    }
    const auto old_mass = model.vapor_mass();
    const auto old_energy = model.internal_energy();
    const auto trial = [&](real_t temperature)
    {
        const auto mass = implicit_mass(model.options(), temperature, old_mass, time_step, surfaces, prepared);
        return model.evaluate_trial(temperature, mass, old_mass, old_energy, time_step, surfaces, prepared);
    };
    // Preserve exact equilibrium and an empty/insulated cavity without bisection drift.
    auto result = trial(model.state().temperature);
    if (result.energy_balance_residual != 0.0)
    {
        auto lower = model.options().minimum_temperature;
        auto upper = model.options().maximum_temperature;
        auto low = trial(lower), high = trial(upper);
        if (low.energy_balance_residual > 0.0 || high.energy_balance_residual < 0.0)
            throw std::out_of_range("Lumped inner cavity advance leaves the configured temperature bracket.");
        result = std::abs(low.energy_balance_residual) < std::abs(high.energy_balance_residual) ? low : high;
        for (int iteration = 0; iteration < 100; ++iteration)
        {
            const auto temperature = std::midpoint(lower, upper);
            if (temperature == lower || temperature == upper || result.energy_balance_residual == 0.0)
                break;
            auto middle = trial(temperature);
            if (std::abs(middle.energy_balance_residual) < std::abs(result.energy_balance_residual))
                result = middle;
            if (middle.energy_balance_residual > 0.0)
                upper = temperature;
            else
                lower = temperature;
        }
    }
    model.validate_trial_balance(result, old_mass, old_energy, time_step);
    return result;
}

} // namespace SimpleFluid
