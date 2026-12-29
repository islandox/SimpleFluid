/** @file LowMachEqmomNativeSources.hh
 * @brief Immutable constructive stocks and replay records shared by native EQMOM source and caloric stages.
 */
#pragma once

#include "MoM/EqmomThermalReplay.hh"
#include "equations/PressureConditionedThermal.hh"
#include "solvers/details/LowMachFilmResponse.hh"

namespace SimpleFluid::Reacting
{
struct MixtureEqmomProvider;

namespace eqmom_native_detail
{
struct SourceStock
{
    EqmomPopulationState population;
    std::vector<double> moles;
    EqmomExpandedMoments moments;
    EqmomQuadratureRule quadrature;
};

struct SourceReceipt
{
    SourceStock predecessor, successor;
    EqmomExpandedMoments beta_reduction_moment_change;
    std::vector<std::shared_ptr<const EqmomSubstepReplayRecord>> replay;
    std::vector<double> dissolved_predecessor_moles, bulk_gas_predecessor_moles;
    std::vector<double> external_moles;
    double births = 0, deaths = 0;
    double count_change = 0; ///< Signed physical count from allocations, before endpoint rounding.
    std::size_t refinements = 0;
    bool reused_substep_schedule = false;
    std::vector<vented_detail::SegmentTransfer> segment_transfers; ///< Preview-local predictor, never archived.
};

// Fixed reference in channel units, or a mass tolerance for an aggregate
// birth/death count whose reference depends on realized allocations.
struct GrossReference
{
    double scale = 0.;
    std::size_t count_channel = 0;
    double event_mass_tolerance_kg = 0.;
};

struct GrossEventMass
{
    double birth_kg = 0., death_kg = 0.; ///< Upper bounds on individual bubble masses in each direction.
    double births = 0., deaths = 0.;
    bool has_collision = false; ///< A coalescence or breakup changed the signed count.
};
struct SourceBatch
{
    ThermalBatchIdentity source;
    std::size_t dissolved_phase;
    std::shared_ptr<const PartialMolarEnthalpyLaw> dissolved_enthalpy;
    std::optional<std::size_t> bulk_gas_phase;
    std::shared_ptr<const PartialMolarEnthalpyLaw> bulk_gas_enthalpy;
    std::vector<std::shared_ptr<const PartialMolarEnthalpyLaw>> gas_enthalpy;
    std::shared_ptr<const MixtureEqmomProvider> provider;
    std::vector<EqmomThermalReservoirBinding> reservoirs;
    std::vector<std::vector<std::optional<SourceReceipt>>> cells;
    std::vector<std::vector<std::vector<double>>> pre_eqmom_moles, final_moles;
    std::vector<GrossReference> gross_references;   ///< Indexed like the complete gross row, shared by all cells.
    std::vector<GrossEventMass> gross_event_masses; ///< Cell-major rows of phase bounds.
    double event_mass_tolerance_kg = 0.;
};
} // namespace eqmom_native_detail
} // namespace SimpleFluid::Reacting
