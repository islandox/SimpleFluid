/**
 * @file ClosedMixtureHeadspaceClosure.cc
 * @brief Bounded pressure recovery and accepted species accounting for a supplied gas EOS.
 */
#include "equations/ClosedMixtureHeadspaceClosure.hh"

#include "materials/GasInventoryProperties.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace SimpleFluid::detail::closed_mixture_headspace
{
namespace
{
void require(bool valid, const char* message)
{
    if (!valid)
        throw std::invalid_argument(message);
}
bool close(double a, double b, double tolerance)
{
    return detail::binary64::close(a, b, tolerance);
}
} // namespace

HeadspaceMetadata make_metadata(const Reacting::MixtureThermodynamics* thermodynamics,
    std::string provider_identity, std::uint64_t provider_revision)
{
    return {thermodynamics ? thermodynamics->catalog().fingerprint() : 0, std::move(provider_identity),
        provider_revision,
        thermodynamics ? std::array<real_t, 4>{thermodynamics->bounds().minimum_temperature,
                             thermodynamics->bounds().maximum_temperature, thermodynamics->bounds().minimum_pressure,
                             thermodynamics->bounds().maximum_pressure}
                       : std::array<real_t, 4>{},
        true};
}

void validate_options(const HeadspaceOptions& options, const HeadspaceMetadata& metadata,
    const Reacting::MixtureThermodynamics* thermodynamics)
{
    require(!metadata.provider_identity.empty() && metadata.provider_revision > 0,
        "A supplied headspace EOS requires explicit immutable identity and revision.");
    require(options.mode == HeadspaceMode::Closed && !options.infer_initial_moles && !options.initial_moles.empty(),
        "A mixture headspace requires explicit initial species moles.");
    require(options.temperature_mode == HeadspaceTemperatureMode::Fixed ||
        options.temperature_mode == HeadspaceTemperatureMode::Prescribed ||
        options.temperature_mode == HeadspaceTemperatureMode::BulkLiquid ||
        options.temperature_mode == HeadspaceTemperatureMode::External,
        "Unsupported headspace temperature policy.");
    require(thermodynamics && thermodynamics->kind() == Reacting::EOSKind::Gas,
        "A mixture headspace requires a supplied gas-mixture EOS.");
}

GasMoleSums make_amount_sums(const GasMolesBySpecies& amounts)
{
    GasMoleSums accumulators;
    for (const auto& [name, amount] : amounts)
        detail::binary64::add_to_storage_sum(accumulators[name], amount);
    return accumulators;
}

InventoryCandidate prospective(const GasMolesBySpecies& moles, const GasMolesBySpecies& accumulated_escapes,
    const GasMoleSums& amount_sums, const GasMoleSums& escape_sums, const GasMolesBySpecies& escaped)
{
    InventoryCandidate result{moles, accumulated_escapes, amount_sums, escape_sums};
    const auto add = [](auto& sums, auto& amounts, const auto& name, double amount)
    {
        const double stored = detail::binary64::add_to_storage_sum(sums[name], amount);
        require(std::isfinite(stored) && stored >= 0, "Headspace species addition exceeds representable storage.");
        amounts[name] = stored;
    };
    for (const auto& [name, amount] : escaped)
    {
        require(std::isfinite(amount) && amount >= 0, "Headspace escape amounts must be finite and nonnegative.");
        add(result.amount_sums, result.moles, name, amount);
        add(result.escape_sums, result.escaped, name, amount);
    }
    return result;
}

HeadspaceState recover(const Reacting::MixtureThermodynamics& thermodynamics, real_t volume, real_t gas_temperature,
    const GasMolesBySpecies& amounts)
{
    require(std::isfinite(volume) && volume > 0 && std::isfinite(gas_temperature) && gas_temperature > 0,
        "A closed mixture headspace requires positive finite volume and temperature.");
    const auto& catalog = thermodynamics.catalog();
    std::vector<double> moles(catalog.species().size());
    detail::binary64::Sum total, mass;
    for (const auto& [name, amount] : amounts)
    {
        const auto found = std::ranges::find(catalog.species(), name, &Reacting::SpeciesDefinition::name);
        require(found != catalog.species().end() && std::isfinite(amount) && amount >= 0,
            "Headspace inventories must name catalog species with finite nonnegative amounts.");
        require(amount == 0 || catalog.allows(found->id, Reacting::SpeciesPhase::Resolved) ||
            catalog.allows(found->id, Reacting::SpeciesPhase::Dispersed),
            "A headspace species must permit a gas phase.");
        moles[catalog.index(found->id)] = amount;
        total += amount;
        detail::binary64::append_product(mass, amount, found->molarMass);
    }
    const auto recovered = gas_inventory_detail::recover_mixture_pressure(
        thermodynamics, volume, gas_temperature, moles, total, mass);
    return {.pressure = recovered.pressure, .volume = volume, .temperature = gas_temperature,
        .total_moles = recovered.total_moles};
}

void validate_initial_pressure(const HeadspaceState& candidate, real_t initial_pressure)
{
    require(close(candidate.pressure, initial_pressure, 1e-10),
        "Initial headspace species, volume, temperature and pressure disagree with the supplied mixture EOS.");
}

void validate_commit_state(const HeadspaceState& state, real_t vessel_volume)
{
    require(std::isfinite(state.pressure) && state.pressure > 0 && std::isfinite(state.total_moles) &&
        state.total_moles > 0 && state.volume <= vessel_volume,
        "Invalid headspace state or volume exceeds vessel capacity.");
}

void validate_receipt(const HeadspaceState& expected, const HeadspaceState& supplied)
{
    require(close(expected.pressure, supplied.pressure, 1e-10) &&
            close(expected.total_moles, supplied.total_moles, 1e-12) && expected.temperature == supplied.temperature,
        "Headspace state does not close the declared mixture inventory and EOS.");
}

} // namespace SimpleFluid::detail::closed_mixture_headspace
