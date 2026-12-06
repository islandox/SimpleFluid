/**
 * @file ClosedMixtureHeadspaceModel.cc
 * @brief Transactional adapter for closed mixture headspace pressure and species recovery.
 */
#include "solvers/ClosedMixtureHeadspaceModel.hh"

#include "equations/ClosedMixtureHeadspaceClosure.hh"

#include <stdexcept>
#include <utility>

namespace SimpleFluid
{
namespace closure = detail::closed_mixture_headspace;

ClosedMixtureHeadspaceModel::ClosedMixtureHeadspaceModel(HeadspaceOptions options,
    std::shared_ptr<const Reacting::MixtureThermodynamics> thermodynamics, std::string provider_identity,
    std::uint64_t provider_revision)
    : HeadspaceModel(std::move(options),
          closure::make_metadata(thermodynamics.get(), std::move(provider_identity), provider_revision)),
      d_thermodynamics(std::move(thermodynamics))
{
    closure::validate_options(d_options, metadata(), d_thermodynamics.get());
}

std::unique_ptr<HeadspaceModel> ClosedMixtureHeadspaceModel::clone() const
{
    return std::make_unique<ClosedMixtureHeadspaceModel>(*this);
}
HeadspaceMode ClosedMixtureHeadspaceModel::mode() const noexcept { return HeadspaceMode::Closed; }
const GasMolesBySpecies& ClosedMixtureHeadspaceModel::headspaceMoles() const noexcept { return d_moles; }
const GasMolesBySpecies& ClosedMixtureHeadspaceModel::ventedMoles() const noexcept { return d_empty_vent; }
const GasMolesBySpecies& ClosedMixtureHeadspaceModel::accumulatedEscapedMoles() const noexcept { return d_escaped; }

void ClosedMixtureHeadspaceModel::initialize(real_t pool_volume, real_t supplied_temperature)
{
    const auto candidate = closure::recover(
        *d_thermodynamics, availableVolume(pool_volume), temperature(supplied_temperature), d_options.initial_moles);
    closure::validate_initial_pressure(candidate, d_options.initial_pressure);
    auto amounts = d_options.initial_moles;
    auto accumulators = closure::make_amount_sums(amounts);
    d_moles.swap(amounts);
    d_amount_sums.swap(accumulators);
    d_escaped.clear();
    d_escape_sums.clear();
    setState(candidate);
    d_initialized = true;
}

HeadspaceState ClosedMixtureHeadspaceModel::trialState(real_t pool_volume, real_t supplied_temperature,
    const GasMolesBySpecies& escaped_moles) const
{
    if (!d_initialized)
        throw std::logic_error("A mixture headspace must be initialized before trial or commit.");
    const auto candidate = closure::prospective(d_moles, d_escaped, d_amount_sums, d_escape_sums, escaped_moles);
    return closure::recover(
        *d_thermodynamics, availableVolume(pool_volume), temperature(supplied_temperature), candidate.moles);
}

void ClosedMixtureHeadspaceModel::commit(const HeadspaceState& state, const GasMolesBySpecies& escaped_moles)
{
    closure::validate_commit_state(state, d_options.total_internal_volume);
    if (!d_initialized)
        throw std::logic_error("A mixture headspace must be initialized before trial or commit.");
    auto candidate = closure::prospective(d_moles, d_escaped, d_amount_sums, d_escape_sums, escaped_moles);
    const auto expected = closure::recover(*d_thermodynamics, state.volume, temperature(state.temperature), candidate.moles);
    closure::validate_receipt(expected, state);
    d_moles.swap(candidate.moles);
    d_escaped.swap(candidate.escaped);
    d_amount_sums.swap(candidate.amount_sums);
    d_escape_sums.swap(candidate.escape_sums);
    setState(expected);
}

} // namespace SimpleFluid
