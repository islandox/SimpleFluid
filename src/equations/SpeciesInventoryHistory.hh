/** @file SpeciesInventoryHistory.hh
 * @brief Catalog-keyed accepted source histories and distinct physical escape traces.
 */
#pragma once
#include "equations/BubblePopulationKinetics.hh"
#include "equations/ReactionMechanism.hh"
#include "utils/CompensatedSum.hh"
#include "utils/details/Binary64Arithmetic.hh"
#include "utils/export_helper.hh"
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting
{
/** One accepted typed-model interval. No accepted event exists after initialization.
 * Advance increments revision exactly once after all fields/history accept;
 * thermodynamic/pressure refresh never changes this receipt. Snapshot/restore
 * includes the receipt, so a replay resumes the same accepted event chain.
 */
struct SpeciesEventReceipt
{
    bool accepted = false;
    std::uint64_t revision = 0, initialization_generation = 0, schema_fingerprint = 0;
    double interval_end = 0, time_step = 0;
    std::uint64_t publication_nonce = 0; ///< Unique validation identity; allocator never rewinds on restore.
    bool operator==(const SpeciesEventReceipt&) const = default;
};

/** Exact accepted outward number transport, independent of every species/molar receipt.
 * Values are positive counts, integrated from actual number FV boundary fluxes.
 * The shared accepted event identity rolls back with this receipt; no cumulative difference is used.
 */
struct PopulationNumberEscapeEvent
{
    std::string population;
    double number = 0;
    bool operator==(const PopulationNumberEscapeEvent&) const = default;
};
struct PopulationNumberEscapeReceipt
{
    SpeciesEventReceipt event;
    std::vector<PopulationNumberEscapeEvent> events;
    bool operator==(const PopulationNumberEscapeReceipt&) const = default;
};

/** Identity of a captured pre-source liquid face-volume packet.
 * Geometry refresh does not reconstruct the packet; a consumer must require its
 * active geometry epoch and accepted event receipt before using it.
 */
struct LiquidTransportVolumeReceipt
{
    SpeciesEventReceipt event;
    std::uint64_t geometry_epoch = 0;
    bool complete_carrier = false;
    bool operator==(const LiquidTransportVolumeReceipt&) const = default;
};

/** Global molar inventory report. Chemical production/consumption use each reaction's
 * net coefficient for this species across compartments; phase relocation alone
 * cannot create or destroy species. Public doubles are rounded views of retained
 * compensated local cumulative counters.
 */
struct SpeciesInventoryHistory
{
    SpeciesId species = 0;
    double initial_moles = 0, current_moles = 0;
    double chemical_production = 0, chemical_consumption = 0;
    double external_supply = 0, external_withdrawal = 0;
    double physical_outflow = 0, inventory_error = 0;
    bool operator==(const SpeciesInventoryHistory&) const = default;
};

/** Global accepted-step gross molar events, never differences of cumulative totals.
 * Chemistry, declared external reservoirs, internal interphase transfer and actual
 * transport escape retain separate provenance. Keys include every configured
 * compartment; no species or dispersed-population identity is reserved.
 */
struct SpeciesCompartmentEvents
{
    SpeciesId species = 0;
    SpeciesPhase phase = SpeciesPhase::Liquid;
    std::string population;
    double chemical_production = 0, chemical_consumption = 0;
    double external_supply = 0, external_withdrawal = 0;
    double interphase_inflow = 0, interphase_outflow = 0;
    double physical_outflow = 0;
    double signed_source_change = 0; ///< Chemical/external/interphase net; excludes physical outflow.
    bool operator==(const SpeciesCompartmentEvents&) const = default;
};

/** Signed accepted source change in overlapping physical subsets [mol/species].
 * Gas subset: Dissolved + Resolved + all Dispersed; solution: Liquid + Dissolved.
 * Formed directly from net stoichiometric events and raw external/interphase
 * packets before narrowing gross or compartment reports. Physical outflow is separate.
 */
struct SpeciesSubsetSourceChange
{
    SpeciesId species = 0;
    double gas_source_moles = 0, solution_source_moles = 0;
    bool operator==(const SpeciesSubsetSourceChange&) const = default;
};

enum class PhysicalEscapeEnergyContract
{
    SuppliedPartialMolarEnthalpyTrace
};

/** Actual transport outflow, positive mol/mass outward; enthalpy and momentum
 * retain signed components in the declared caloric reference. Selective-species
 * energy requires the supplied partial-molar enthalpy closure. It is never
 * inferred by multiplying a bulk mixture enthalpy by one species molar mass.
 *
 * The Boussinesq field adapter does not own extensive phase energy. Its supplied
 * carried-enthalpy packet is therefore a trace, NOT a claim that this energy was
 * conservatively removed from an owned phase-U field. A controller requiring
 * that debit must own and apply it exactly once, or reject that coupling.
 * Carrier momentum uses the borrowed continuous velocity; it excludes bubble slip
 * and is not a debit of independently owned dispersed-phase momentum.
 * External reservoir withdrawal is not a physical escape event.
 */
struct SpeciesPhysicalEscapeEvent
{
    SpeciesId species = 0;
    SpeciesPhase phase = SpeciesPhase::Liquid;
    std::string population;
    double moles = 0, mass = 0, carried_enthalpy_trace = 0;
    std::array<double, 3> carrier_momentum_trace{};
    EnergyConvention energy_convention = EnergyConvention::SensibleEnergy;
    PhysicalEscapeEnergyContract energy_contract = PhysicalEscapeEnergyContract::SuppliedPartialMolarEnthalpyTrace;
    bool phase_energy_debited = false, phase_momentum_debited = false;
    bool operator==(const SpeciesPhysicalEscapeEvent&) const = default;
};

namespace history_detail
{
using Sum = ::SimpleFluid::detail::CompensatedSum<long double>;
enum EventMetric : std::size_t
{
    ChemicalProduction,
    ChemicalConsumption,
    ExternalSupply,
    ExternalWithdrawal,
    InterphaseInflow,
    InterphaseOutflow,
    PhysicalOutflow,
    EventMetricCount
};
enum CumulativeMetric : std::size_t
{
    Produced,
    Consumed,
    Supplied,
    Withdrawn,
    Escaped,
    CumulativeMetricCount
};
/** Fixed schema-sized stage scratch; no array is proportional to mesh cell count. */
struct CompartmentSums
{
    std::array<Sum, EventMetricCount> amount;
    Sum source_change, gas_subset_source, solution_subset_source;
    Sum escaped_mass, escaped_enthalpy;
    std::array<Sum, 3> escaped_momentum;
};
/** Owned by one model and copied in full by its transaction snapshot. The
 * compensated local counters, not rounded MPI diagnostics, seed later steps.
 */
struct State
{
    bool initialized = false;
    std::vector<Sum> initial_local, net_local; ///< Net events retain cancellation independently of gross reports.
    std::vector<std::array<Sum, CumulativeMetricCount>> cumulative_local;
    std::vector<SpeciesInventoryHistory> inventory;
    std::vector<SpeciesCompartmentEvents> step;
    std::vector<SpeciesSubsetSourceChange> subset_step;
    std::vector<SpeciesPhysicalEscapeEvent> escape;
};
} // namespace history_detail
} // namespace SimpleFluid::Reacting

namespace SimpleFluid::reacting_species_detail
{
template<class PhaseDensity, class PopulationDensity>
SIMPLEFLUID_EQUATIONS_LOCAL Reacting::CellSpeciesState read_species_state(const Reacting::SpeciesCatalog& catalog,
    const std::vector<std::string>& populations, double volume, PhaseDensity phase_density,
    PopulationDensity population_density)
{
    using detail::binary64::product;
    Reacting::CellSpeciesState result(catalog);
    for (const auto& id : populations)
        result.dispersedPopulations.push_back({id, std::vector<double>(catalog.species().size())});
    for (std::size_t s = 0; s < catalog.species().size(); ++s)
    {
        const auto id = catalog.species()[s].id;
        for (std::size_t p = 0; p < 4; ++p)
            result.set_amount(catalog, id, static_cast<Reacting::SpeciesPhase>(p),
                product({phase_density(s, p), volume}));
        for (std::size_t p = 0; p < populations.size(); ++p)
            result.set_amount(catalog, id, Reacting::SpeciesPhase::Dispersed,
                product({population_density(s, p), volume}), populations[p]);
    }
    result.validate(catalog);
    return result;
}

// Keep the views in the immutable sweep that acquired them. FieldStored cell
// fields use the mesh-local owned prefix as their row order, including when the
// input mesh has separate source geometry IDs or a noncontiguous global map.
template<class Model> class SIMPLEFLUID_EQUATIONS_LOCAL OwnedSpeciesReadView
{
    using Field = typename Model::field_type;
    using View = decltype(std::declval<const Field&>().owned_read_view());

public:
    OwnedSpeciesReadView(const Model& model, std::size_t owned_cells)
        : d_catalog(model.options().reaction_mechanism->catalog()), d_populations(model.options().population_ids),
          d_owned_cells(owned_cells)
    {
        if (owned_cells == 0)
            return;
        d_fields.reserve(d_catalog.species().size() * (4 + d_populations.size()));
        for (const auto& species : d_catalog.species())
        {
            for (std::size_t p = 0; p < 4; ++p)
                d_fields.push_back(model.species_field(species.id, static_cast<Reacting::SpeciesPhase>(p))
                                       .owned_read_view());
            for (const auto& population : d_populations)
                d_fields.push_back(model.species_field(species.id, Reacting::SpeciesPhase::Dispersed, population)
                                       .owned_read_view());
        }
    }

    Reacting::CellSpeciesState state(std::size_t row, double volume) const
    {
        if (row >= d_owned_cells || !std::isfinite(volume) || volume <= 0.0)
            throw std::invalid_argument("Species state conversion requires an owned cell and positive bulk volume.");
        const auto stride = 4 + d_populations.size();
        return read_species_state(d_catalog, d_populations, volume,
            [&](std::size_t s, std::size_t p) { return d_fields[s * stride + p](row, 0); },
            [&](std::size_t s, std::size_t p) { return d_fields[s * stride + 4 + p](row, 0); });
    }

private:
    const Reacting::SpeciesCatalog& d_catalog;
    const std::vector<std::string>& d_populations;
    std::size_t d_owned_cells;
    std::vector<View> d_fields;
};

template<class Model> class SIMPLEFLUID_EQUATIONS_LOCAL OwnedPopulationNumberReadView
{
    using Field = typename Model::field_type;
    using View = decltype(std::declval<const Field&>().owned_read_view());

public:
    OwnedPopulationNumberReadView(const Model& model, std::size_t owned_cells)
        : d_populations(model.options().population_ids)
    {
        if (owned_cells == 0)
            return;
        d_fields.reserve(d_populations.size());
        for (const auto& population : d_populations)
            d_fields.push_back(model.population_number_field(population).owned_read_view());
    }

    auto density(std::size_t row, std::size_t population) const { return d_fields[population](row, 0); }

    std::vector<BubbleGasPhysics::PopulationNumberState> numbers(std::size_t row, double volume) const
    {
        std::vector<BubbleGasPhysics::PopulationNumberState> result;
        result.reserve(d_populations.size());
        for (std::size_t p = 0; p < d_populations.size(); ++p)
            result.push_back({d_populations[p], detail::binary64::product({density(row, p), volume})});
        return result;
    }

private:
    const std::vector<std::string>& d_populations;
    std::vector<View> d_fields;
};
} // namespace SimpleFluid::reacting_species_detail
