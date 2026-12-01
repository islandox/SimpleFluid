#include "equations/BoussFiniteVapor.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace SimpleFluid::Reacting
{
namespace
{
using namespace detail::binary64;
using Key = std::tuple<SpeciesId, SpeciesPhase, std::string>;
void require(bool value, const char* message)
{
    if (!value)
        throw std::invalid_argument(message);
}
bool positive(double value)
{
    return std::isfinite(value) && value > 0;
}
bool nonnegative(double value)
{
    return std::isfinite(value) && value >= 0;
}
double narrow(double value)
{
    require(std::isfinite(value), "Bouss material/energy receipt cannot be represented.");
    return value;
}

double admitted(const Sum& bound)
{
    double result = narrow(bound.value());
    require(result >= 0, "Invalid Bouss admission bound.");
    auto margin = bound;
    margin += -result;
    if (margin.value() < 0)
        result = std::nextafter(result, 0.);
    require(bound.value() == 0 || result > 0, "Bouss admission underflows its positive physical event.");
    return result;
}

double admitted(double value)
{
    Sum bound;
    bound += value;
    return admitted(bound);
}

Sum quotient_terms(const Sum& numerator, double divisor)
{
    const double quotient = product({numerator.value()}, divisor);
    Sum result;
    result += quotient;
    if (std::isnormal(quotient))
    {
        const auto [high, correction] = numerator.components();
        Sum error;
        error += std::fma(-quotient, divisor, high);
        error += correction;
        result += error.value() / divisor;
    }
    return result;
}

double bounded_quotient(const Sum& numerator, double divisor, double bound, int shift = 0)
{
    if (bound == 0 || numerator.value() == 0)
        return 0.;
    if (shift == 0)
    {
        if (numerator.value() / divisor > bound)
            return bound;
        return std::min(bound, admitted(quotient_terms(numerator, divisor)));
    }
    // The numerator is a gas capacity in a power-of-two volume unit.
    // Estimate in normal units, then verify the actual physical debit there.
    int divisor_exponent;
    const double mantissa = std::frexp(divisor, &divisor_exponent);
    double amount = std::min(bound, std::scalbn(numerator.value() / mantissa, -shift - divisor_exponent));
    require(amount > 0, "Bouss admission underflows its positive physical event.");
    const auto fits = [&](double candidate)
    {
        auto margin = numerator;
        append_scaled_product(margin, -candidate, divisor, shift);
        return margin.value() >= 0;
    };
    while (!fits(amount))
        amount = std::nextafter(amount, 0.);
    require(amount > 0, "Bouss admission underflows its positive physical event.");
    return amount;
}

int capacity_shift(double volume, double fraction)
{
    if (fraction == 0 || volume * fraction >= 0x1p-968)
        return 0;
    // Preserve both terms of a small product before testing its strict sign.
    return -(std::ilogb(volume) + std::ilogb(fraction));
}

bool gas(SpeciesPhase phase)
{
    return phase == SpeciesPhase::Dispersed || phase == SpeciesPhase::Resolved;
}

using RawAmount = std::array<long double, 2>;

void append_storage(Sum& sum, long double storage)
{
    for (const double part : split_storage(storage))
        sum += part;
}

RawAmount stored_parts(const Sum& sum)
{
    const auto [high, correction] = sum.components();
    return {high, correction};
}

void append_heat_terms(std::vector<long double>& events, const Sum& heat)
{
    const auto [high, correction] = heat.components();
    events.push_back(high);
    if (correction != 0)
        events.push_back(correction);
}

std::vector<double> flattened(const CellSpeciesState& state)
{
    auto result = state.amounts;
    for (const auto& population : state.dispersedPopulations)
        result.insert(result.end(), population.amounts.begin(), population.amounts.end());
    return result;
}
std::size_t raw_index(const SpeciesCatalog& catalog, const CellSpeciesState& state, SpeciesId species,
    SpeciesPhase phase, std::string_view population)
{
    const auto speciesIndex = catalog.index(species), size = catalog.species().size();
    if (population.empty())
    {
        require(static_cast<std::size_t>(phase) < 4, "Raw Bouss stock has an invalid phase.");
        return static_cast<std::size_t>(phase) * size + speciesIndex;
    }
    require(phase == SpeciesPhase::Dispersed, "Only dispersed raw stocks have named population ownership.");
    const auto found = std::ranges::find(state.dispersedPopulations, population, &SpeciesPopulationState::id);
    require(found != state.dispersedPopulations.end(), "Raw Bouss stock names an unknown population.");
    return state.amounts.size() + static_cast<std::size_t>(found - state.dispersedPopulations.begin()) * size +
           speciesIndex;
}
void validate_raw_stock(const ReactionAdvance& advance)
{
    const auto represented = flattened(advance.state);
    require(advance.localReceipt.postSourceAmounts.size() == represented.size(),
        "Bouss raw post-chemistry stock has an incompatible dense schema.");
    for (std::size_t i = 0; i < represented.size(); ++i)
    {
        const auto& parts = advance.localReceipt.postSourceAmounts[i];
        const auto amount = storage_sum(parts).value();
        require(std::isfinite(parts[0]) && std::isfinite(parts[1]) && amount >= 0 && narrow(amount) == represented[i],
            "Bouss raw post-chemistry stock does not project to its actual state.");
    }
}
Sum volume_margin(const SpeciesCatalog& catalog, const BoussReferenceVolume& volumes, const CellSpeciesState& state,
    const Sum& capacity, int shift, const std::vector<RawAmount>* raw = nullptr)
{
    Sum margin = capacity;
    // A full normal-range capacity can still be crossed by a separate
    // represented species stock whose occupied-volume product loses its
    // residual below binary64. Lift such products before testing the sign.
    constexpr int subnormal_shift = std::numeric_limits<double>::max_exponent - 2;
    Sum subnormal_balance;
    bool unresolved_debit = false;
    const auto append = [&](double amount, double molarVolume)
    {
        if (shift == 0 && amount != 0 && molarVolume > 0 && std::abs(amount * molarVolume) < 0x1p-968)
        {
            Sum term;
            append_scaled_product(term, -amount, molarVolume, subnormal_shift);
            unresolved_debit |= amount > 0 && term.value() == 0;
            subnormal_balance.append(term);
        }
        else
            append_scaled_product(margin, -amount, molarVolume, shift);
    };
    const std::size_t count = catalog.species().size();
    const auto withdraw = [&](std::size_t species, std::size_t slot, double amount)
    {
        const double molarVolume = volumes.gasMolarVolumes[species];
        if (raw)
        {
            const auto stock = storage_sum(raw->at(slot));
            // Recenter before scaling so a canceled high part cannot overflow.
            const double center = stock.value();
            auto low = stock;
            low += -center;
            append(center, molarVolume);
            append(low.value(), molarVolume);
            return center > 0 && molarVolume > 0;
        }
        append(amount, molarVolume);
        return amount > 0 && molarVolume > 0;
    };
    bool occupied = false;
    for (std::size_t s = 0; s < count; ++s)
    {
        const auto id = catalog.species()[s].id;
        for (const auto phase : {SpeciesPhase::Resolved, SpeciesPhase::Dispersed})
            occupied |= withdraw(s, static_cast<std::size_t>(phase) * count + s, state.amount(catalog, id, phase));
        for (std::size_t p = 0; p < state.dispersedPopulations.size(); ++p)
            occupied |= withdraw(s, state.amounts.size() + p * count + s, state.dispersedPopulations[p].amounts[s]);
    }
    if (subnormal_balance.value() != 0 || unresolved_debit)
    {
        const double center = margin.value();
        const double scaled = std::scalbn(center, subnormal_shift);
        if (std::isfinite(scaled))
        {
            margin += -center;
            subnormal_balance += scaled;
            subnormal_balance += std::scalbn(margin.value(), subnormal_shift);
            const double checked = subnormal_balance.value();
            double amount = std::scalbn(checked, -subnormal_shift);
            if (amount == 0 && (checked < 0 || (checked == 0 && unresolved_debit)))
                amount = -std::numeric_limits<double>::denorm_min();
            else if (amount > 0 && std::scalbn(amount, subnormal_shift) > checked)
                amount = std::nextafter(amount, 0.);
            margin = {};
            if (std::isnormal(amount))
                for (const double part : subnormal_balance.components())
                    margin += std::scalbn(part, -subnormal_shift);
            else
                margin += amount;
        }
        else
            for (const double part : subnormal_balance.components())
                margin += std::scalbn(part, -subnormal_shift);
    }
    if (capacity.value() == 0 && occupied && margin.value() == 0)
        margin += -std::numeric_limits<double>::denorm_min();
    return margin;
}

Sum free_volume(const SpeciesCatalog& catalog, const BoussReferenceVolume& volumes, const CellSpeciesState& state,
    const Sum& capacity, int shift)
{
    auto margin = volume_margin(catalog, volumes, state, capacity, shift);
    require(margin.value() >= 0, "Actual Bouss gas inventory exceeds shared scalar capacity.");
    return margin;
}

Sum raw_free_volume(const SpeciesCatalog& catalog, const BoussReferenceVolume& volumes, const ReactionAdvance& advance,
    const Sum& capacity, int shift)
{
    auto margin =
        volume_margin(catalog, volumes, advance.state, capacity, shift, &advance.localReceipt.postSourceAmounts);
    require(margin.value() >= 0, "Actual source events exceed Bouss gas capacity, including sub-ULP material events.");
    return margin;
}

void append_heat(std::vector<long double>& events, const ReactionAdvance& advance)
{
    const auto append = [&](long double storage)
    {
        Sum heat;
        append_storage(heat, storage);
        append_heat_terms(events, heat);
    };
    for (const auto part : advance.localReceipt.externalHeat)
        append(part);
    for (const auto& value : advance.localReceipt.reactionHeatContributions)
        for (const auto part : value)
            append(part);
    for (const auto& transfer : advance.ledger.externalTransfers)
        events.push_back(transfer.energy);
}
void combine(ReactionAdvance& first, const ReactionAdvance& second, const SpeciesCatalog& catalog)
{
    validate_raw_stock(first);
    validate_raw_stock(second);
    const auto input = flattened(first.state); // Actual rounded stock used by the fresh admitted kernel.
    auto rawEndpoint = first.localReceipt.postSourceAmounts;
    require(rawEndpoint.size() == second.localReceipt.postSourceAmounts.size(),
        "Admitted chemistry changed the raw compartment schema.");
    for (std::size_t i = 0; i < rawEndpoint.size(); ++i)
    {
        // Keep earlier sub-ULP material while appending the next kernel's actual
        // event delta: its raw final stock minus its actual rounded input.
        auto delta = storage_sum(second.localReceipt.postSourceAmounts[i]);
        delta += -input[i];
        auto endpoint = storage_sum(rawEndpoint[i]);
        endpoint.append(delta);
        rawEndpoint[i] = stored_parts(endpoint);
    }
    first.state = second.state;
    std::size_t slot = 0;
    const auto publish = [&](double& value)
    {
        const auto amount = storage_sum(rawEndpoint[slot++]).value();
        require(std::isfinite(amount) && amount >= 0, "Admitted chemistry overdraws raw prior stock.");
        value = narrow(amount);
    };
    for (auto& value : first.state.amounts)
        publish(value);
    for (auto& population : first.state.dispersedPopulations)
        for (auto& value : population.amounts)
            publish(value);
    first.localReceipt.postSourceAmounts = std::move(rawEndpoint);
    // Retain individual raw keyed entries; do not reconstruct them from rounded extents.
    first.localReceipt.chemicalChanges.insert(first.localReceipt.chemicalChanges.end(),
        second.localReceipt.chemicalChanges.begin(), second.localReceipt.chemicalChanges.end());
    for (std::size_t r = 0; r < first.ledger.reactionExtents.size(); ++r)
    {
        const auto add = [](auto a, auto b)
        {
            Sum sum;
            sum += a;
            sum += b;
            return sum.value();
        };
        first.ledger.reactionExtents[r] =
            narrow(add(first.ledger.reactionExtents[r], second.ledger.reactionExtents[r]));
        first.ledger.forwardReactionExtents[r] =
            narrow(add(first.ledger.forwardReactionExtents[r], second.ledger.forwardReactionExtents[r]));
        first.ledger.reverseReactionExtents[r] =
            narrow(add(first.ledger.reverseReactionExtents[r], second.ledger.reverseReactionExtents[r]));
        auto heat = storage_sum(first.localReceipt.reactionHeatContributions[r]);
        heat.append(storage_sum(second.localReceipt.reactionHeatContributions[r]));
        first.localReceipt.reactionHeatContributions[r] = stored_parts(heat);
    }
    std::map<Key, Sum> changes;
    for (const auto& entry : first.localReceipt.chemicalChanges)
        append_storage(changes[{entry.species, entry.phase, entry.population}], entry.moles);
    std::fill(first.ledger.chemicalChange.amounts.begin(), first.ledger.chemicalChange.amounts.end(), 0);
    for (auto& population : first.ledger.chemicalChange.dispersedPopulations)
        std::fill(population.amounts.begin(), population.amounts.end(), 0);
    for (const auto& [key, value] : changes)
    {
        const auto species = catalog.index(std::get<0>(key));
        if (std::get<2>(key).empty())
            first.ledger.chemicalChange
                .amounts[static_cast<std::size_t>(std::get<1>(key)) * catalog.species().size() + species] =
                narrow(value.value());
        else
        {
            auto& populations = first.ledger.chemicalChange.dispersedPopulations;
            const auto found = std::ranges::find(populations, std::get<2>(key), &SpeciesPopulationState::id);
            require(found != populations.end(), "Gas request names an unknown population.");
            found->amounts[species] = narrow(value.value());
        }
    }
    Sum reactionHeat;
    for (const auto& value : first.localReceipt.reactionHeatContributions)
        for (const auto part : value)
            append_storage(reactionHeat, part);
    first.ledger.reactionHeat = narrow(reactionHeat.value());
    first.ledger.substeps += second.ledger.substeps;
    first.ledger.retries += second.ledger.retries;
}
std::vector<BubbleGasPhysics::PopulationNumberState> advance_numbers(const SpeciesCatalog& catalog,
    const CellSpeciesState& before, const CellSpeciesState& after,
    std::span<const BubbleGasPhysics::PopulationNumberState> initial,
    std::span<const BubbleGasPhysics::PopulationNumberEvent> events)
{
    require(
        initial.size() == after.dispersedPopulations.size(), "Bouss population number topology differs from material.");
    for (const auto& species : catalog.species())
        require(before.amount(catalog, species.id, SpeciesPhase::Dispersed) == 0 &&
                    after.amount(catalog, species.id, SpeciesPhase::Dispersed) == 0,
            "Bouss dispersed species must have an explicit named count owner.");
    std::vector<BubbleGasPhysics::PopulationNumberState> result(initial.begin(), initial.end());
    std::map<std::string, std::size_t> index;
    std::vector<Sum> margins(initial.size()), endpoints(initial.size());
    for (std::size_t p = 0; p < initial.size(); ++p)
    {
        require(initial[p].population == after.dispersedPopulations[p].id && nonnegative(initial[p].number) &&
                    index.emplace(initial[p].population, p).second,
            "Bouss population identity/count is invalid.");
        margins[p] += initial[p].number;
        endpoints[p] += initial[p].number;
        Sum moles;
        for (double amount : before.dispersedPopulations[p].amounts)
            moles += amount;
        require(
            (moles.value() == 0) == (initial[p].number == 0), "Transported Bouss gas/count occupancy is inconsistent.");
    }
    for (const auto& event : events)
    {
        require(index.contains(event.population) && nonnegative(event.births) && nonnegative(event.deaths),
            "Bouss population event is invalid.");
        const auto p = index.at(event.population);
        margins[p] += -event.deaths; // Never borrow births.
        endpoints[p] += -event.deaths;
        endpoints[p] += event.births;
    }
    for (std::size_t p = 0; p < initial.size(); ++p)
    {
        require(margins[p].value() >= 0 && endpoints[p].value() >= 0,
            "Bouss population deaths overdraw actual transported count.");
        result[p].number = narrow(endpoints[p].value());
        Sum moles;
        for (const double amount : after.dispersedPopulations[p].amounts)
            moles += amount;
        require((moles.value() == 0) == (result[p].number == 0),
            "Bouss gas birth/disappearance requires explicit paired population events.");
    }
    return result;
}
} // namespace

std::uint64_t bouss_configuration_signature(const BoussReferenceVolume& volumes, const BoussCoordinatedSources& sources)
{
    std::uint64_t result = 14695981039346656037ULL;
    const auto integer = [&result](std::uint64_t value)
    {
        for (unsigned int byte = 0; byte < 8; ++byte)
        {
            result ^= (value >> (byte * 8)) & 255;
            result *= 1099511628211ULL;
        }
    };
    const auto number = [&](double value) { integer(std::bit_cast<std::uint64_t>(value)); };
    const auto text = [&](std::string_view value)
    {
        integer(value.size());
        for (const unsigned char byte : value)
            integer(byte);
    };
    text(volumes.identity);
    integer(volumes.revision);
    integer(volumes.schemaFingerprint);
    number(volumes.liquidDensity);
    number(volumes.thermalDensity);
    number(volumes.heatCapacity);
    integer(volumes.gasMolarVolumes.size());
    for (const double value : volumes.gasMolarVolumes)
        number(value);
    text(sources.identity);
    integer(sources.revision);
    integer(sources.schemaFingerprint);
    integer(bool(sources.gas));
    integer(bool(sources.vapor));
    integer(bool(sources.populationEvents));
    integer(bool(sources.populationProcess));
    if (sources.gas)
    {
        text(sources.gas->identity);
        integer(sources.gas->revision);
        integer(sources.gas->schemaFingerprint);
        integer(bool(sources.gas->request));
    }
    if (sources.vapor)
    {
        integer(sources.vapor->solvent);
        integer(static_cast<std::uint64_t>(sources.vapor->vaporPhase));
        text(sources.vapor->population);
        number(sources.vapor->saturationTemperature);
        number(sources.vapor->latentHeat);
        number(sources.vapor->timeScale);
        number(sources.vapor->sensibleCorrection);
        integer(sources.vapor->bulkEnabled);
        integer(static_cast<std::uint64_t>(sources.vapor->admissionPolicy));
        integer(sources.vapor->walls.size());
        for (const auto& wall : sources.vapor->walls)
        {
            text(wall.patch);
            number(wall.inwardHeatFlux);
            number(wall.evaporationFraction);
        }
    }
    return result;
}
void validate_bouss_reference(const ReactionMechanism& mechanism, const BoussReferenceVolume& volumes)
{
    const auto& catalog = mechanism.catalog();
    require(mechanism.energy_convention() == EnergyConvention::SensibleEnergy && !volumes.identity.empty() &&
                volumes.revision > 0 && volumes.schemaFingerprint == catalog.fingerprint() &&
                positive(volumes.liquidDensity) && positive(volumes.thermalDensity) && positive(volumes.heatCapacity) &&
                volumes.gasMolarVolumes.size() == catalog.species().size(),
        "Bouss reference-volume/scalar-energy binding is invalid.");
    for (std::size_t s = 0; s < catalog.species().size(); ++s)
    {
        const auto id = catalog.species()[s].id;
        const bool allowed = catalog.allows(id, SpeciesPhase::Resolved) || catalog.allows(id, SpeciesPhase::Dispersed);
        require(allowed ? positive(volumes.gasMolarVolumes[s]) : volumes.gasMolarVolumes[s] == 0,
            "Supply an explicit positive molar volume exactly for gas-capable catalog species.");
    }
}
void validate_bouss_sources(
    const ReactionMechanism& mechanism, const BoussReferenceVolume& volumes, const BoussCoordinatedSources& sources)
{
    validate_bouss_reference(mechanism, volumes);
    require(!sources.identity.empty() && sources.revision > 0 &&
                sources.schemaFingerprint == mechanism.catalog().fingerprint(),
        "Bouss source configuration metadata is invalid.");
    if (sources.gas)
        require(!sources.gas->identity.empty() && sources.gas->revision > 0 && sources.gas->request &&
                    sources.gas->schemaFingerprint == mechanism.catalog().fingerprint(),
            "Bouss gas-request provider metadata is invalid.");
    if (sources.vapor)
    {
        const auto& vapor = *sources.vapor;
        const auto& catalog = mechanism.catalog();
        require(catalog.allows(vapor.solvent, SpeciesPhase::Liquid) && gas(vapor.vaporPhase) &&
                    catalog.allows(vapor.solvent, vapor.vaporPhase) &&
                    ((vapor.vaporPhase == SpeciesPhase::Dispersed) == !vapor.population.empty()) &&
                    positive(vapor.saturationTemperature) && positive(vapor.latentHeat) && positive(vapor.timeScale) &&
                    std::isfinite(vapor.sensibleCorrection) && vapor.latentHeat - vapor.sensibleCorrection > 0,
            "Bouss finite solvent/vapor binding is invalid.");
        require(vapor.admissionPolicy == BoussVaporAdmissionPolicy::ProportionalRequests,
            "Bouss bulk/wall proposals require an explicit supported joint admission policy.");
        std::vector<std::string> patches;
        for (const auto& wall : vapor.walls)
        {
            require(!wall.patch.empty() && std::ranges::find(patches, wall.patch) == patches.end() &&
                        nonnegative(wall.inwardHeatFlux) && nonnegative(wall.evaporationFraction) &&
                        wall.evaporationFraction <= 1,
                "Bouss wall heat binding needs unique patches, actual nonnegative heat and a fraction in [0,1].");
            patches.push_back(wall.patch);
        }
    }
}
double bouss_gas_volume(
    const SpeciesCatalog& catalog, const BoussReferenceVolume& volumes, const CellSpeciesState& state)
{
    state.validate(catalog);
    require(volumes.schemaFingerprint == catalog.fingerprint() &&
                volumes.gasMolarVolumes.size() == catalog.species().size() && positive(volumes.liquidDensity),
        "Bouss volume query uses a foreign or malformed reference binding.");
    Sum value;
    for (std::size_t s = 0; s < catalog.species().size(); ++s)
    {
        const auto id = catalog.species()[s].id;
        const double molarVolume = volumes.gasMolarVolumes[s];
        append_product(value, state.amount(catalog, id, SpeciesPhase::Resolved), molarVolume);
        // Avoid aggregating a rounded total across independently retained named bins.
        append_product(value, state.amount(catalog, id, SpeciesPhase::Dispersed), molarVolume);
        for (const auto& p : state.dispersedPopulations)
            append_product(value, p.amounts[s], molarVolume);
    }
    return narrow(value.value());
}
double bouss_liquid_volume(
    const SpeciesCatalog& catalog, const BoussReferenceVolume& volumes, const CellSpeciesState& state)
{
    state.validate(catalog);
    require(volumes.schemaFingerprint == catalog.fingerprint() &&
                volumes.gasMolarVolumes.size() == catalog.species().size() && positive(volumes.liquidDensity),
        "Bouss volume query uses a foreign or malformed reference binding.");
    Sum value;
    for (const auto& species : catalog.species())
        for (const auto phase : {SpeciesPhase::Liquid, SpeciesPhase::Dissolved})
            value.append(
                product_terms({state.amount(catalog, species.id, phase), species.molarMass}, volumes.liquidDensity));
    return narrow(value.value());
}
BubbleGasPhysics::MultispeciesPopulationResult advance_bouss_population_exchange(const SpeciesCatalog& catalog,
    const BoussReferenceVolume& volumes, const CellSpeciesState& initial,
    std::span<const BubbleGasPhysics::PopulationNumberState> numbers, const ReactionEnvironment& environment,
    double alphaMaximum, const BubbleGasPhysics::MultispeciesPopulationPacket& packet)
{
    std::vector<ReactionDefinition> definitions;
    ReactionSourceInput input;
    for (std::size_t i = 0; i < packet.transfers.size(); ++i)
    {
        const auto& transfer = packet.transfers[i];
        require(i <= std::numeric_limits<ReactionId>::max() && nonnegative(transfer.moles) &&
                    (transfer.donor != transfer.receiver || transfer.donorPopulation != transfer.receiverPopulation),
            "Bouss paired population transfer is invalid.");
        definitions.push_back({static_cast<ReactionId>(i), "supplied paired Bouss phase transfer " + std::to_string(i),
            {{transfer.species, transfer.donor, -1, transfer.donorPopulation},
                {transfer.species, transfer.receiver, 1, transfer.receiverPopulation}},
            0});
        input.integratedExtents.push_back({static_cast<ReactionId>(i), transfer.moles});
    }
    const ReactionMechanism transferMechanism(
        std::make_shared<const SpeciesCatalog>(catalog), std::move(definitions), EnergyConvention::SensibleEnergy);
    validate_bouss_reference(transferMechanism, volumes);
    require(positive(environment.bulkVolume) && nonnegative(alphaMaximum) && alphaMaximum < 1,
        "Bouss population packet requires a finite reference volume/capacity.");
    Sum capacity;
    const int volume_shift = capacity_shift(environment.bulkVolume, alphaMaximum);
    append_scaled_product(capacity, environment.bulkVolume, alphaMaximum, volume_shift);
    (void) free_volume(catalog, volumes, initial, capacity, volume_shift);
    const auto material = advance_reactions(transferMechanism, initial, environment, 0, input);
    (void) raw_free_volume(catalog, volumes, material, capacity, volume_shift);
    auto acceptedNumbers = advance_numbers(catalog, initial, material.state, numbers, packet.numberEvents);
    std::vector<Sum> changes(numbers.size());
    for (const auto& event : packet.numberEvents)
        for (std::size_t p = 0; p < numbers.size(); ++p)
            if (numbers[p].population == event.population)
            {
                changes[p] += -event.deaths;
                changes[p] += event.births;
            }
    std::vector<double> numberChanges;
    for (const auto& value : changes)
        numberChanges.push_back(narrow(value.value()));
    // Requires the separately owned field raw-count receipt API. Feed every
    // original signed event before a reporting sum can erase a small remainder.
    std::vector<BubbleGasPhysics::PopulationNumberChangeReceipt> rawChanges(numbers.size());
    for (std::size_t p = 0; p < numbers.size(); ++p)
    {
        const auto [high, correction] = changes[p].components();
        rawChanges[p] = {high, correction};
    }
    return {
        material.state, std::move(acceptedNumbers), material.ledger, std::move(numberChanges), std::move(rawChanges)};
}
BoussSourceAdvance advance_bouss_sources(const ReactionMechanism& mechanism, const BoussReferenceVolume& volumes,
    const BoussCoordinatedSources& sources, const CellSpeciesState& initial,
    std::span<const BubbleGasPhysics::PopulationNumberState> numbers, const ReactionEnvironment& environment,
    double duration, double alphaMaximum, const ReactionSourceInput& actual, const ReactionAdvanceOptions& options,
    const BoussWallHeatBudget* wallHeat)
{
    validate_bouss_sources(mechanism, volumes, sources);
    if (sources.vapor && !sources.vapor->walls.empty())
        require(wallHeat && wallHeat->producer &&
                    wallHeat->configurationSignature == bouss_configuration_signature(volumes, sources) &&
                    wallHeat->duration == duration && wallHeat->intervalEnd == environment.time + duration,
            "Wall evaporation needs its certified heat-owner packet before any source callback.");
    if (wallHeat)
    {
        require(sources.vapor && wallHeat->producer &&
                    wallHeat->configurationSignature == bouss_configuration_signature(volumes, sources) &&
                    wallHeat->duration == duration && wallHeat->intervalEnd == environment.time + duration,
            "Foreign/stale wall heat packet before source evaluation.");
        for (const auto& packet : wallHeat->packets)
            require(packet.wall < sources.vapor->walls.size() && packet.geometryFace >= 0 &&
                        std::isfinite(packet.inwardEnergy) && packet.inwardEnergy >= 0,
                "Malformed wall heat event before source evaluation.");
    }
    require(positive(duration) && positive(environment.bulkVolume) && nonnegative(alphaMaximum) && alphaMaximum < 1,
        "Bouss admission needs positive duration/reference CV and a valid scalar capacity.");
    const auto& catalog = mechanism.catalog();
    Sum capacity;
    const int volume_shift = capacity_shift(environment.bulkVolume, alphaMaximum);
    append_scaled_product(capacity, environment.bulkVolume, alphaMaximum, volume_shift);
    (void) free_volume(catalog, volumes, initial, capacity, volume_shift);
    (void) advance_numbers(catalog, initial, initial, numbers, {}); // Validate before any supplied callback.

    BoussSourceAdvance result;
    result.chemistry = advance_reactions(mechanism, initial, environment, duration, actual, options);
    append_heat(result.thermalContributions, result.chemistry);
    validate_raw_stock(result.chemistry);
    auto state = result.chemistry.state;
    auto capacityMargin = raw_free_volume(catalog, volumes, result.chemistry, capacity, volume_shift);
    // The actual source is admitted without scaling.
    (void) free_volume(catalog, volumes, state, capacity, volume_shift);
    // Chemistry is one preceding atomic stage. All constitutively admitted gas
    // requests and vapor then share one donor reservation seeded from its actual
    // accepted endpoint. No admitted request/vapor credit funds another outgoing
    // event in this admission stage, including sub-ULP debits beside huge stocks.
    std::map<Key, Sum> donorMargins;
    for (const auto& species : catalog.species())
    {
        for (std::size_t p = 0; p < 4; ++p)
        {
            const auto phase = static_cast<SpeciesPhase>(p);
            const auto& parts =
                result.chemistry.localReceipt.postSourceAmounts[raw_index(catalog, state, species.id, phase, {})];
            donorMargins[{species.id, phase, {}}] = storage_sum(parts);
        }
        for (const auto& population : state.dispersedPopulations)
        {
            const auto& parts =
                result.chemistry.localReceipt
                    .postSourceAmounts[raw_index(catalog, state, species.id, SpeciesPhase::Dispersed, population.id)];
            donorMargins[{species.id, SpeciesPhase::Dispersed, population.id}] = storage_sum(parts);
        }
    }
    auto admissionEnvironment = environment;
    admissionEnvironment.liquidVolume = bouss_liquid_volume(catalog, volumes, state);
    if (sources.gas)
    {
        const ReactionContext context{catalog, state, admissionEnvironment};
        const auto requests = sources.gas->request(context, duration);
        for (const auto& request : requests)
        {
            require(nonnegative(request.moles), "Bouss gas request must be a finite forward extent.");
            const auto& reaction = mechanism.reactions().at(mechanism.index(request.reaction));
            Sum gasGrowth;
            std::map<Key, Sum> demand;
            for (const auto& term : reaction.changes)
            {
                if (gas(term.phase))
                    append_product(gasGrowth, term.coefficient, volumes.gasMolarVolumes[catalog.index(term.species)]);
                if (term.coefficient < 0)
                    demand[{term.species, term.phase, term.population}] += -term.coefficient;
            }
            require(gasGrowth.value() > 0, "Only net gas-producing reactions may request Bouss admission.");
            double limit = bounded_quotient(capacityMargin, gasGrowth.value(), request.moles, volume_shift);
            for (const auto& [key, amount] : demand)
                limit = std::min(limit, donorMargins.at(key).value() / amount.value());
            double accepted = admitted(limit);
            if (accepted > 0)
            {
                const auto reserveDonors = [&](double extent)
                {
                    auto margins = donorMargins;
                    for (const auto& term : reaction.changes)
                        if (term.coefficient < 0)
                        {
                            auto& margin = margins.at({term.species, term.phase, term.population});
                            append_product(margin, extent, term.coefficient);
                            require(margin.value() >= 0,
                                "Admitted gas request exhausts a raw finite donor; event needs a "
                                "smaller representable extent.");
                        }
                    return margins;
                };
                // A collapsed positive bound must not hide a raw finite-donor
                // overdraw. Reject it before considering stored-volume rounding.
                (void) reserveDonors(accepted);
                struct RequestTrial
                {
                    ReactionAdvance next;
                    ReactionAdvance aggregate;
                    Sum capacity;
                };
                const auto preview = [&](double extent)
                {
                    ReactionSourceInput input;
                    input.integratedExtents.push_back({request.reaction, extent});
                    auto next = advance_reactions(mechanism, state, admissionEnvironment, duration, input, options);
                    auto aggregate = result.chemistry;
                    combine(aggregate, next, catalog);
                    auto nextCapacity = volume_margin(catalog, volumes, aggregate.state, capacity, volume_shift,
                        &aggregate.localReceipt.postSourceAmounts);
                    return RequestTrial{std::move(next), std::move(aggregate), std::move(nextCapacity)};
                };
                auto trial = preview(accepted);
                if (trial.capacity.value() < 0 ||
                    volume_margin(catalog, volumes, trial.aggregate.state, capacity, volume_shift).value() < 0)
                {
                    // Event-space admission can fit while rounding each stored
                    // product independently crosses the same strict capacity.
                    // Search only this requested extent, retaining a tested
                    // feasible endpoint. Actual chemistry is never rescaled.
                    double low = 0, high = accepted;
                    std::optional<RequestTrial> feasible;
                    for (unsigned iteration = 0; iteration < 80; ++iteration)
                    {
                        const double middle = std::midpoint(low, high);
                        if (middle == low || middle == high)
                            break;
                        auto candidate = preview(middle);
                        if (candidate.capacity.value() >= 0 &&
                            volume_margin(catalog, volumes, candidate.aggregate.state, capacity, volume_shift)
                                    .value() >= 0)
                        {
                            low = middle;
                            feasible = std::move(candidate);
                        }
                        else
                            high = middle;
                    }
                    accepted = low;
                    if (feasible)
                        trial = std::move(*feasible);
                }
                if (accepted > 0)
                {
                    // Trial evaluation has no provider callback or publication;
                    // only the final accepted event enters receipts and budgets.
                    donorMargins = reserveDonors(accepted);
                    capacityMargin = std::move(trial.capacity);
                    append_heat(result.thermalContributions, trial.next);
                    result.chemistry = std::move(trial.aggregate);
                    state = result.chemistry.state;
                    admissionEnvironment.liquidVolume = bouss_liquid_volume(catalog, volumes, state);
                    (void) free_volume(catalog, volumes, state, capacity, volume_shift);
                }
            }
            result.admissions.push_back({request.reaction, request.moles, accepted});
        }
    }
    Sum thermal;
    for (const auto event : result.thermalContributions)
        append_storage(thermal, event);
    if (sources.vapor)
    {
        const auto& vapor = *sources.vapor;
        const auto species = catalog.index(vapor.solvent);
        const double molarMass = catalog.species()[species].molarMass;
        const double delta = environment.temperature - vapor.saturationTemperature;
        const auto sensible =
            product_terms({environment.bulkVolume, volumes.thermalDensity, volumes.heatCapacity, std::abs(delta)});
        const double latentPerMole = product({vapor.latentHeat, molarMass});
        const double coolingPerMole = product({vapor.latentHeat - vapor.sensibleCorrection, molarMass});
        require(vapor.walls.empty() ||
                    (wallHeat && wallHeat->producer &&
                        wallHeat->configurationSignature == bouss_configuration_signature(volumes, sources) &&
                        wallHeat->duration == duration && wallHeat->intervalEnd == environment.time + duration),
            "Wall evaporation requires its exact host-certified heat-owner interval/configuration packet.");
        if (wallHeat)
            require(wallHeat->configurationSignature == bouss_configuration_signature(volumes, sources) &&
                        wallHeat->duration == duration && wallHeat->intervalEnd == environment.time + duration,
                "Foreign/stale Bouss wall heat packet.");
        Sum liquidStock, vaporStock, latentEnergy, sensibleEnergy, evaporationMoles;
        const auto& liquidParts =
            result.chemistry.localReceipt
                .postSourceAmounts[raw_index(catalog, state, vapor.solvent, SpeciesPhase::Liquid, {})];
        const auto& vaporParts =
            result.chemistry.localReceipt
                .postSourceAmounts[raw_index(catalog, state, vapor.solvent, vapor.vaporPhase, vapor.population)];
        liquidStock = storage_sum(liquidParts);
        vaporStock = storage_sum(vaporParts);
        auto& liquidDonor = donorMargins.at({vapor.solvent, SpeciesPhase::Liquid, {}});
        auto& vaporDonor = donorMargins.at({vapor.solvent, vapor.vaporPhase, vapor.population});
        const auto transfer = [&](bool evaporation, double amount)
        {
            if (amount == 0)
                return;
            auto& margin = evaporation ? liquidDonor : vaporDonor;
            margin += -amount;
            require(margin.value() >= 0, "Combined admitted vapor proposals overdraw the raw donor margin.");
            const double sign = evaporation ? -1. : 1.;
            liquidStock += sign * amount;
            vaporStock += -sign * amount;
            append_scaled_product(capacityMargin, sign * amount, volumes.gasMolarVolumes[species], volume_shift);
            require(liquidStock.value() >= 0 && vaporStock.value() >= 0 && capacityMargin.value() >= 0,
                "Combined vapor material/capacity endpoint is infeasible.");
            result.transfers.push_back({vapor.solvent, evaporation ? SpeciesPhase::Liquid : vapor.vaporPhase,
                evaporation ? vapor.vaporPhase : SpeciesPhase::Liquid, evaporation ? "" : vapor.population,
                evaporation ? vapor.population : "", amount});
            const auto latent = product_terms({sign, amount, molarMass, vapor.latentHeat});
            const auto correction = product_terms({-sign, amount, molarMass, vapor.sensibleCorrection});
            latentEnergy.append(latent);
            sensibleEnergy.append(correction);
            append_heat_terms(result.vapor.thermalContributions, latent);
            append_heat_terms(result.vapor.thermalContributions, correction);
            append_heat_terms(result.thermalContributions, latent);
            append_heat_terms(result.thermalContributions, correction);
            thermal.append(latent);
            thermal.append(correction);
        };
        // Condensation reserves only the actual pre-admission vapor. Its incoming
        // liquid is deliberately not credited to the shared outgoing solvent margin.
        if (vapor.bulkEnabled && delta < 0)
        {
            const auto requested = product_terms({sensible.value(), duration}, vapor.timeScale,
                std::numeric_limits<double>::epsilon() * 128, latentPerMole);
            // Accepted source heating already spends the initial subcooling.
            // Preserve raw channels so a small remaining budget survives large
            // canceling heats. Cooling cannot enlarge the constitutive request.
            auto subcooling = sensible;
            for (const auto event : result.thermalContributions)
                for (const double part : split_storage(event))
                    subcooling += -part;
            if (subcooling.value() < 0)
                subcooling = {};
            else if (subcooling.value() >= sensible.value() && thermal.value() <= 0)
                subcooling = sensible;
            const double limit = std::min({admitted(requested), vaporDonor.value(),
                state.amount(catalog, vapor.solvent, vapor.vaporPhase, vapor.population)});
            result.vapor.requestedCondensation = narrow(requested.value());
            result.vapor.condensation = bounded_quotient(subcooling, coolingPerMole, limit);
            transfer(false, result.vapor.condensation);
        }
        std::vector<BoussEvaporationAdmission> proposals;
        Sum requestedMoles, allocatedWallHeat;
        if (vapor.bulkEnabled && delta > 0)
        {
            const auto request = product_terms({sensible.value(), duration}, vapor.timeScale,
                std::numeric_limits<double>::epsilon() * 128, latentPerMole);
            // The bulk constitutive request cannot spend more than its own
            // initial sensible superheat, even when wall heat is also present.
            const double requested = bounded_quotient(sensible, coolingPerMole, admitted(request));
            proposals.push_back({false, {}, 0, requested});
            requestedMoles += requested;
        }
        if (wallHeat)
            for (const auto& packet : wallHeat->packets)
            {
                require(
                    packet.wall < vapor.walls.size() && std::isfinite(packet.inwardEnergy) && packet.inwardEnergy >= 0,
                    "Malformed certified wall heat event.");
                const auto& binding = vapor.walls[packet.wall];
                Sum allocated;
                for (const double part : split_storage(packet.inwardEnergy))
                    append_product(allocated, part, binding.evaporationFraction);
                const auto requested = admitted(quotient_terms(allocated, latentPerMole));
                proposals.push_back({true, binding.patch, packet.geometryFace, requested, 0,
                    narrow(static_cast<double>(packet.inwardEnergy)), allocated.value()});
                requestedMoles += requested;
                allocatedWallHeat.append(allocated);
            }
        double scale = 1, admittedTotal = requestedMoles.value();
        if (requestedMoles.value() > 0)
        {
            Sum available;
            if (delta > 0)
                available.append(sensible);
            if (thermal.value() < 0)
                available.append(thermal);
            // The boundary owner delivers the wall allowance once.
            available.append(allocatedWallHeat);
            if (available.value() < 0)
                available = {};
            admittedTotal = std::min({requestedMoles.value(), liquidDonor.value(),
                state.amount(catalog, vapor.solvent, SpeciesPhase::Liquid)});
            admittedTotal =
                bounded_quotient(capacityMargin, volumes.gasMolarVolumes[species], admittedTotal, volume_shift);
            admittedTotal = bounded_quotient(available, coolingPerMole, admittedTotal);
            scale = admittedTotal / requestedMoles.value();
        }
        require(std::isfinite(scale) && scale >= 0 && scale <= 1, "Invalid joint wall/bulk admission scale.");
        const auto fits_evaporation = [&](double amount)
        {
            auto nextCapacity = capacityMargin;
            append_scaled_product(nextCapacity, -amount, volumes.gasMolarVolumes[species], volume_shift);
            auto nextVapor = vaporStock;
            nextVapor += amount;
            auto represented = state;
            represented.set_amount(
                catalog, vapor.solvent, vapor.vaporPhase, narrow(nextVapor.value()), vapor.population);
            return nextCapacity.value() >= 0 &&
                   volume_margin(catalog, volumes, represented, capacity, volume_shift).value() >= 0;
        };
        for (auto& proposal : proposals)
        {
            proposal.admittedMoles = proposals.size() == 1 ? admitted(admittedTotal)
                                                           : admitted(product_terms({proposal.requestedMoles, scale}));
            if (!fits_evaporation(proposal.admittedMoles))
            {
                // As for gas requests, admit only an extent whose raw event and
                // rounded stored vapor both fit the unchanged physical capacity.
                double low = 0, high = proposal.admittedMoles;
                require(fits_evaporation(low), "Pre-evaporation gas inventory exceeds shared scalar capacity.");
                for (unsigned iteration = 0; iteration < 80; ++iteration)
                {
                    const auto middle = std::midpoint(low, high);
                    if (middle == low || middle == high)
                        break;
                    if (fits_evaporation(middle))
                        low = middle;
                    else
                        high = middle;
                }
                proposal.admittedMoles = low;
            }
            transfer(true, proposal.admittedMoles);
            evaporationMoles += proposal.admittedMoles;
        }
        result.vapor.requestedEvaporation = narrow(requestedMoles.value());
        result.vapor.evaporation = narrow(evaporationMoles.value());
        result.vapor.evaporationAdmissions = std::move(proposals);
        result.vapor.latentEnergy = latentEnergy.value();
        result.vapor.sensibleEnergy = sensibleEnergy.value();
        state.set_amount(catalog, vapor.solvent, SpeciesPhase::Liquid, narrow(liquidStock.value()));
        state.set_amount(catalog, vapor.solvent, vapor.vaporPhase, narrow(vaporStock.value()), vapor.population);
    }
    state.validate(catalog);
    (void) free_volume(catalog, volumes, state, capacity, volume_shift);
    const ReactionContext transported{catalog, initial, environment};
    if (sources.populationEvents)
        result.numberEvents = sources.populationEvents({transported, state, numbers, result.admissions, result.vapor});
    result.numbers = advance_numbers(catalog, initial, state, numbers, result.numberEvents);
    result.state = std::move(state);
    result.thermalEnergy = thermal.value();
    require(std::isfinite(result.thermalEnergy), "Bouss accepted thermal budget is nonfinite.");
    return result;
}
} // namespace SimpleFluid::Reacting
