/** @file SpeciesState.hh
 * @brief Species catalog, local phase inventories and energy convention.
 */
#pragma once

#include "utils/export_helper.hh"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace SimpleFluid::Reacting
{
using SpeciesId = std::uint32_t;

enum class SpeciesPhase : std::size_t
{
    Liquid,
    Dissolved,
    Dispersed,
    Resolved,
    Count
};

struct SpeciesDefinition
{
    SpeciesId id = 0;
    std::string name;
    double molarMass = 0.0;                 ///< kg/mol.
    std::map<std::string, double> elements; ///< Element atom counts per molecule.
    std::vector<SpeciesPhase> allowedPhases;
};

/** Immutable after construction; IDs and names are unique, independent of vector ordering. */
class SIMPLEFLUID_EQUATIONS_EXPORT SpeciesCatalog
{
public:
    explicit SpeciesCatalog(std::vector<SpeciesDefinition> species, std::uint64_t schemaRevision = 1);
    [[nodiscard]] const std::vector<SpeciesDefinition>& species() const noexcept;
    [[nodiscard]] std::size_t index(SpeciesId id) const;
    [[nodiscard]] std::uint64_t revision() const noexcept;
    /** Deterministic ordered schema signature, including all species metadata and revision. */
    [[nodiscard]] std::uint64_t fingerprint() const noexcept;
    [[nodiscard]] bool allows(SpeciesId id, SpeciesPhase phase) const;

private:
    std::vector<SpeciesDefinition> d_species;
    std::uint64_t d_revision;
    std::uint64_t d_fingerprint;
};

/** One distinct dispersed bin/representation; not a duplicate of aggregate dispersed amounts. */
struct SpeciesPopulationState
{
    std::string id;
    std::vector<double> amounts; ///< mol per cell, catalog order.
};

/** Extensive mol per cell. Liquid and Dissolved share the same physical liquid volume.
 * amounts is phase-major, then catalog order. Its Dispersed entries are the unassigned
 * dispersed compartment; named populations are separate inventories. phase_amount()
 * derives an aggregate. Reaction donors always select an exact compartment.
 */
struct SIMPLEFLUID_EQUATIONS_EXPORT CellSpeciesState
{
    std::uint64_t schemaRevision = 0;
    std::uint64_t schemaFingerprint = 0;
    std::vector<double> amounts;
    std::vector<SpeciesPopulationState> dispersedPopulations;

    CellSpeciesState() = default;
    explicit CellSpeciesState(const SpeciesCatalog& catalog);
    [[nodiscard]] double amount(
        const SpeciesCatalog& catalog, SpeciesId species, SpeciesPhase phase, std::string_view population = {}) const;
    [[nodiscard]] double phase_amount(const SpeciesCatalog& catalog, SpeciesId species, SpeciesPhase phase) const;
    void set_amount(const SpeciesCatalog& catalog, SpeciesId species, SpeciesPhase phase, double value,
        std::string_view population = {});
    void validate(const SpeciesCatalog& catalog) const;
};

enum class EnergyConvention
{
    SensibleEnergy,         ///< heatPerExtent contains only chemical energy absent from species sensible storage.
    IncludesFormationEnergy ///< Species thermodynamics already contains chemical energy: heatPerExtent must be zero.
};
} // namespace SimpleFluid::Reacting
