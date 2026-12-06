#include "solvers/LumpedInnerCavityCouplingDriver.hh"

#include "solvers/LumpedInnerCavityDriver.hh"

#include <optional>
#include <utility>

namespace SimpleFluid
{
LumpedInnerCavityExchange LumpedInnerCavityCouplingDriver::evaluate(
    const LumpedInnerCavityModel& model, const InnerCavityFieldInput& input,
    std::span<const real_t> factors) const
{
    input.validate_model(model, 0.0, factors);
    auto snapshot = input.sample();
    LumpedInnerCavityStep result;
    result.state = model.state();
    cavity_detail::collective_field_operation(*input.d_comm,
        [&] { result.exchange = LumpedInnerCavityDriver::evaluate_samples(model, snapshot.surfaces, factors); });
    input.validate_result(result);
    input.attach(std::move(snapshot), result.exchange);
    return result.exchange;
}

LumpedInnerCavityStep LumpedInnerCavityCouplingDriver::preview(
    const LumpedInnerCavityModel& model, real_t dt, const InnerCavityFieldInput& input,
    std::span<const real_t> factors) const
{
    input.validate_model(model, dt, factors);
    auto snapshot = input.sample();
    LumpedInnerCavityStep result;
    cavity_detail::collective_field_operation(*input.d_comm,
        [&] { result = LumpedInnerCavityDriver::preview_samples(model, dt, snapshot.surfaces, factors); });
    input.validate_result(result);
    input.attach(std::move(snapshot), result.exchange);
    return result;
}

LumpedInnerCavityStep LumpedInnerCavityCouplingDriver::advance(
    LumpedInnerCavityModel& model, real_t dt, const InnerCavityFieldInput& input,
    std::span<const real_t> factors) const
{
    auto result = preview(model, dt, input, factors);
    std::optional<LumpedInnerCavityModel> candidate;
    cavity_detail::collective_field_operation(*input.d_comm,
        [&]
        {
            candidate.emplace(model);
            candidate->set_state(result.state);
        });
    model = std::move(*candidate);
    return result;
}

} // namespace SimpleFluid
