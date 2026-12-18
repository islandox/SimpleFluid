/** @file ReactingSpeciesAdvanceState.hh
 * @brief Borrowed inputs and tentative state for reacting species advancement.
 */
#pragma once

#include "equations/ReactingGasModel.hh"

#include "equations/BubblePopulationKinetics.hh"
#include "equations/details/EqmomPreviewTask.hh"

#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace SimpleFluid::Reacting::eqmom_source_detail
{
class SIMPLEFLUID_EQUATIONS_LOCAL ReplayBatch;
}

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
struct ReactingGasModel<Pack, MeshType>::SpeciesAdvanceInput
{
    scalar_type time;
    scalar_type dt;
    const field_type& temperature;
    const field_type& gauge_pressure;
    const velocity_field_type& velocity;
    const face_flux_field_type& liquid_flux;
    const material_type& material;
    const FVM::ALEControlVolumeState* ale;
    Dimension axis;
    const std::vector<Reacting::BoussWallHeatBudget>* wall_heat;
};

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
struct ReactingGasModel<Pack, MeshType>::SpeciesAdvanceState
{
    struct SourceJob
    {
        std::size_t owned;
        Reacting::eqmom_source_detail::EqmomPreviewTask task;
        std::vector<BubbleGasPhysics::PopulationNumberState> numbers;
        Reacting::SpeciesSourceLedger ledger;
        std::vector<detail::CompensatedSum<double>> changes;
        Reacting::eqmom_source_detail::EqmomPreviewResult result;
        std::exception_ptr failure;
    };

    const SpeciesAdvanceInput& input;
    std::span<const real_t> oldVolumes{};
    std::vector<double> volumes{};
    std::vector<Reacting::CellSpeciesState> before{};
    std::vector<std::vector<BubbleGasPhysics::PopulationNumberState>> beforeNumbers{};

    std::vector<detail::CompensatedSum<double>> escapedEnergy{}, escapedMass{};
    LiquidMolarPackets liquid_molar_packets{};
    std::unique_ptr<face_flux_field_type> liquid_packet_scratch{};
    Reacting::PopulationNumberEscapeReceipt number_escape{};
    std::vector<double> local_number_escape{}, global_number_escape{};
    bool eqmom = false;
    bool explicit_populations = false;

    species_step_sums interphase_step{};
    std::vector<Reacting::CellSpeciesState> candidates{};
    std::vector<Reacting::ReactionLocalReceipt> chemical_receipts{};
    std::vector<std::vector<BubbleGasPhysics::PopulationNumberState>> candidateNumbers{};
    std::vector<double> transportedGas{}, transportedMaterial{};

    const Reacting::eqmom_source_detail::PreparedEqmomEvents* event_capability = nullptr;
    std::vector<SourceJob> jobs{};
    std::vector<std::uint64_t> weights{};
    std::size_t visiting = 0;
    std::optional<Reacting::eqmom_source_detail::PanelStatistics> serial_panel_stats;
    Reacting::eqmom_source_detail::ReplayBatch* replay_batch = nullptr;
};

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
struct ReactingGasModel<Pack, MeshType>::SpeciesCellAdvance
{
    Reacting::CellSpeciesState state;
    std::vector<BubbleGasPhysics::PopulationNumberState> numbers;
    Reacting::ReactionEnvironment environment;
    std::optional<Reacting::BoussSourceAdvance> bouss;
    Reacting::SpeciesSourceLedger populationLedger;
    Reacting::CellSpeciesState populationInitial;
    std::vector<BubbleGasPhysics::PopulationNumberState> initialNumbers;
    std::vector<detail::CompensatedSum<double>> countEndpoints, changes, materialEndpoints;
    std::size_t substeps = 0;
};

} // namespace SimpleFluid
