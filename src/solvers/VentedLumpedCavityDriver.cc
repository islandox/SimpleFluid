#include "solvers/VentedLumpedCavityDriver.hh"

#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace SimpleFluid
{
VentedLumpedCavityStep VentedLumpedCavityDriver::preview(const VentedLumpedCavityModel& model,
    real_t dt, real_t volume, std::span<const InnerCavitySurface> surfaces) const
{
    auto step = model.prepare_step(dt, volume, surfaces);
    const auto residual = [&](real_t temperature) { return model.energy_residual(step, temperature); };
    real_t lo = model.options().minimum_temperature, hi = model.options().maximum_temperature;
    const auto flo = residual(lo), fhi = residual(hi);
    if (flo > 0.0 || fhi < 0.0)
        throw std::domain_error("Vented cavity implicit temperature has no root in the configured bracket.");
    real_t temperature = model.state().temperature;
    if (residual(temperature) != 0.0)
    {
        for (int i = 0; i < 200; ++i)
        {
            temperature = std::midpoint(lo, hi);
            const auto f = residual(temperature);
            if (f == 0.0 || hi - lo <= 8.0 * std::numeric_limits<real_t>::epsilon() * temperature) break;
            if (f < 0.0) lo = temperature;
            else hi = temperature;
        }
    }
    return model.evaluate_step(std::move(step), temperature, surfaces);
}

VentedLumpedCavityStep VentedLumpedCavityDriver::advance(VentedLumpedCavityModel& model,
    real_t dt, real_t volume, std::span<const InnerCavitySurface> surfaces) const
{
    auto result = preview(model, dt, volume, surfaces);
    model.commit_step(result.state);
    return result;
}
} // namespace SimpleFluid
