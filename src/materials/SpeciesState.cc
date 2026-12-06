#include "materials/SpeciesState.hh"

#include "materials/details/SpeciesCompartment.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <algorithm>
#include <bit>
#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>

namespace SimpleFluid::Reacting
{
namespace
{
using SimpleFluid::detail::binary64::Sum;
using species_state_detail::valid_phase;

void require(bool condition, const char* message)
{
    if (!condition)
        throw std::invalid_argument(message);
}

bool nonnegative(double value)
{
    return std::isfinite(value) && value >= 0.0;
}

std::uint64_t fingerprint(const std::vector<SpeciesDefinition>& species, std::uint64_t revision)
{
    std::uint64_t hash = 14695981039346656037ULL;
    const auto number = [&hash](std::uint64_t value)
    {
        for (unsigned int byte = 0; byte < 8; ++byte)
        {
            hash ^= (value >> (8 * byte)) & 0xff;
            hash *= 1099511628211ULL;
        }
    };
    const auto string = [&hash, &number](std::string_view value)
    {
        number(value.size());
        for (const unsigned char byte : value)
        {
            hash ^= byte;
            hash *= 1099511628211ULL;
        }
    };
    number(revision);
    number(species.size());
    for (const auto& entry : species)
    {
        number(entry.id);
        string(entry.name);
        number(std::bit_cast<std::uint64_t>(entry.molarMass));
        number(entry.elements.size());
        for (const auto& [element, count] : entry.elements)
        {
            string(element);
            number(std::bit_cast<std::uint64_t>(count));
        }
        number(entry.allowedPhases.size());
        for (const auto phase : entry.allowedPhases)
            number(static_cast<std::uint64_t>(phase));
    }
    return hash;
}

double checked(double value)
{
    require(std::isfinite(value), "Reaction arithmetic is nonfinite or overflows storage.");
    return value;
}

} // namespace

std::size_t species_state_detail::compartment_index(const SpeciesCatalog& catalog,
    const CellSpeciesState& state, SpeciesId species, SpeciesPhase phase, std::string_view population)
{
    require(valid_phase(phase), "Invalid species phase.");
    require(state.schemaRevision == catalog.revision() && state.schemaFingerprint == catalog.fingerprint() &&
                state.amounts.size() == 4 * catalog.species().size(),
        "Species state has the wrong schema binding or size.");
    const auto speciesIndex = catalog.index(species);
    const auto count = catalog.species().size();
    if (population.empty())
        return static_cast<std::size_t>(phase) * count + speciesIndex;
    require(phase == SpeciesPhase::Dispersed, "Only dispersed species can select a named population.");
    for (std::size_t i = 0; i < state.dispersedPopulations.size(); ++i)
        if (state.dispersedPopulations[i].id == population)
            return state.amounts.size() + i * count + speciesIndex;
    throw std::invalid_argument("Unknown dispersed species population.");
}

SpeciesCatalog::SpeciesCatalog(std::vector<SpeciesDefinition> species, std::uint64_t schemaRevision)
    : d_species(std::move(species)), d_revision(schemaRevision), d_fingerprint(0)
{
    require(!d_species.empty() && d_revision != 0, "A species catalog needs species and a nonzero schema revision.");
    std::set<SpeciesId> ids;
    std::set<std::string> names;
    for (const auto& entry : d_species)
    {
        require(ids.insert(entry.id).second && !entry.name.empty() && names.insert(entry.name).second,
            "Species IDs and nonempty names must be unique.");
        require(std::isfinite(entry.molarMass) && entry.molarMass > 0.0,
            "Species molar masses must be finite and positive.");
        require(!entry.allowedPhases.empty(), "Every species needs an allowed phase.");
        std::set<SpeciesPhase> phases;
        for (const auto phase : entry.allowedPhases)
            require(valid_phase(phase) && phases.insert(phase).second, "Allowed phases must be valid and unique.");
        for (const auto& [element, count] : entry.elements)
            require(!element.empty() && std::isfinite(count) && count > 0.0,
                "Element names and positive finite atom counts must be declared.");
    }
    d_fingerprint = Reacting::fingerprint(d_species, d_revision);
}

const std::vector<SpeciesDefinition>& SpeciesCatalog::species() const noexcept
{
    return d_species;
}

std::uint64_t SpeciesCatalog::fingerprint() const noexcept
{
    return d_fingerprint;
}

std::size_t SpeciesCatalog::index(SpeciesId id) const
{
    const auto found = std::find_if(
        d_species.begin(), d_species.end(), [id](const SpeciesDefinition& species) { return species.id == id; });
    require(found != d_species.end(), "Unknown species ID.");
    return static_cast<std::size_t>(found - d_species.begin());
}

std::uint64_t SpeciesCatalog::revision() const noexcept
{
    return d_revision;
}

bool SpeciesCatalog::allows(SpeciesId id, SpeciesPhase phase) const
{
    const auto& allowed = d_species[index(id)].allowedPhases;
    return std::find(allowed.begin(), allowed.end(), phase) != allowed.end();
}

CellSpeciesState::CellSpeciesState(const SpeciesCatalog& catalog)
    : schemaRevision(catalog.revision()), schemaFingerprint(catalog.fingerprint()),
      amounts(4 * catalog.species().size(), 0.0)
{
}

double CellSpeciesState::amount(
    const SpeciesCatalog& catalog, SpeciesId species, SpeciesPhase phase, std::string_view population) const
{
    const auto index = species_state_detail::compartment_index(catalog, *this, species, phase, population);
    if (index < amounts.size())
        return amounts.at(index);
    const auto offset = index - amounts.size();
    return dispersedPopulations.at(offset / catalog.species().size()).amounts.at(offset % catalog.species().size());
}

double CellSpeciesState::phase_amount(const SpeciesCatalog& catalog, SpeciesId species, SpeciesPhase phase) const
{
    Sum sum;
    sum += amount(catalog, species, phase);
    if (phase == SpeciesPhase::Dispersed)
        for (const auto& population : dispersedPopulations)
            sum += population.amounts.at(catalog.index(species));
    return checked(sum.value());
}

void CellSpeciesState::set_amount(
    const SpeciesCatalog& catalog, SpeciesId species, SpeciesPhase phase, double value, std::string_view population)
{
    require(nonnegative(value) && (value == 0.0 || catalog.allows(species, phase)),
        "Species amounts must be finite, nonnegative and in an allowed phase.");
    const auto index = species_state_detail::compartment_index(catalog, *this, species, phase, population);
    if (index < amounts.size())
        amounts.at(index) = value;
    else
    {
        const auto offset = index - amounts.size();
        dispersedPopulations.at(offset / catalog.species().size()).amounts.at(offset % catalog.species().size()) =
            value;
    }
}

void CellSpeciesState::validate(const SpeciesCatalog& catalog) const
{
    const auto count = catalog.species().size();
    require(schemaRevision == catalog.revision() && schemaFingerprint == catalog.fingerprint() &&
                amounts.size() == 4 * count,
        "Species state has the wrong schema revision or size.");
    for (std::size_t p = 0; p < 4; ++p)
        for (std::size_t i = 0; i < count; ++i)
            require(nonnegative(amounts[p * count + i]) &&
                        (amounts[p * count + i] == 0.0 ||
                            catalog.allows(catalog.species()[i].id, static_cast<SpeciesPhase>(p))),
                "Species inventory is nonfinite, negative or in a forbidden phase.");
    std::set<std::string> ids;
    for (const auto& population : dispersedPopulations)
    {
        require(!population.id.empty() && ids.insert(population.id).second && population.amounts.size() == count,
            "Dispersed populations require unique nonempty IDs and matching species schema.");
        for (std::size_t i = 0; i < count; ++i)
            require(
                nonnegative(population.amounts[i]) &&
                    (population.amounts[i] == 0.0 || catalog.allows(catalog.species()[i].id, SpeciesPhase::Dispersed)),
                "Dispersed species inventory is invalid or forbidden.");
    }
}

} // namespace SimpleFluid::Reacting
