/** @file EqmomThermalReplay.hh
 * @brief Pressure-dependent thermal replay on immutable EQMOM source allocations.
 */
#pragma once

#include "equations/EqmomCapillaryThermodynamics.hh"
#include "equations/EqmomPopulationEvents.hh"

namespace SimpleFluid::Reacting
{
struct PartialMolarEnthalpyLaw;

/** Bind an E2 phase counterpart to one of the cell's ordinary equilibrium phases. */
struct EqmomThermalCounterpartBinding
{
    EqmomPhaseExchange counterpart;
    std::size_t phase_index;
    const PartialMolarEnthalpyLaw* enthalpy = nullptr; ///< Required if this phase supplies material.
};

/** An external donor has a fixed composition and optional fixed temperature.
 * A receiving-only reservoir needs just an identity. Reservoir pressure follows the carrier.
 */
struct EqmomThermalReservoirBinding
{
    std::string identity;
    const MixtureThermodynamics* donor_eos = nullptr;
    const PartialMolarEnthalpyLaw* donor_enthalpy = nullptr;
    std::vector<double> donor_mole_fractions;
    std::optional<double> donor_temperature_K;
};

struct EqmomThermalReplayConfig
{
    const EqmomPopulationSchema& schema;
    const MixtureThermodynamics& gas;
    const SurfaceTensionLaw& surface_tension;
    const PartialMolarEnthalpyLaw& gas_enthalpy;
    std::span<const EqmomThermalCounterpartBinding> counterparts{};
    std::span<const EqmomThermalReservoirBinding> reservoirs{};
    QbmmCapillaryBranchOptions branch{};
    EqmomCapillaryDomainPolicy domain{};
    QbmmCapillaryEnergyBasis basis = QbmmCapillaryEnergyBasis::MechanicalGasInternalEnergy;
    double euler_relative_tolerance = 2e-10;
    std::optional<std::pair<double, double>> temperature_bracket_K;
};

struct EqmomFrozenThermalStock
{
    double number;
    std::span<const double> species_moles;
    const EqmomExpandedMoments& moments;
    const EqmomQuadratureRule& rule;
};

struct EqmomCellThermalInput
{
    EqmomFrozenThermalStock predecessor, successor;
    std::span<const PhaseThermalState> other_phases; ///< Initial stocks, in counterpart binding order.
    std::span<const std::shared_ptr<const EqmomSubstepReplayRecord>> substeps;
    double advected_energy_J, work_volume_m3;
    std::function<EqmomEnergySource(double, double)> source; ///< Optional source at the current anchor.
};

struct EqmomThermalReplayAnchor
{
    std::uint64_t step_id, substep_id;
    double temperature_K, dtemperature_dp_l;
    double volume_m3, internal_energy_J;
};

/** Intrinsic EOS and enthalpy at a raw allocation point. */
struct EqmomGasReplayPoint
{
    QbmmCapillaryNodeState node;
    std::vector<double> molar_enthalpy, enthalpy_temperature, enthalpy_pressure, enthalpy_pressure_tangent;
    double internal_pressure_tangent = 0;
};

struct EqmomMaterialReplayReceipt
{
    std::size_t substep, allocation;
    EqmomAllocationKind kind;
    std::optional<EqmomTransferCounterpart> counterpart;
    std::vector<EqmomGasReplayPoint> donors, products;
    std::vector<double> family_mole_change;
    double family_energy_J = 0, family_energy_pressure_tangent = 0;
    double counterpart_energy_J = 0, counterpart_energy_pressure_tangent = 0;
};

struct EqmomDisappearanceRedistributionReceipt
{
    std::size_t substep, allocation;
    EqmomTransferCounterpart recipient;
    double mass_kg, count;
    double recipient_energy_J, recipient_energy_pressure_tangent; ///< Gamma and its total derivative.
};

struct EqmomInterfaceThermalReceipt
{
    std::size_t substep, right_segment;
    double forward_count, backward_count;
    EqmomGasReplayPoint common_state;
    double redistribution_J = 0, redistribution_pressure_tangent = 0;
};

struct EqmomThermalReplayEvaluation
{
    EqmomCapillaryEquilibriumState final;
    std::vector<EqmomThermalReplayAnchor> anchors;
    std::vector<EqmomMaterialReplayReceipt> materials;
    std::vector<EqmomDisappearanceRedistributionReceipt> disappearances;
    std::vector<EqmomInterfaceThermalReceipt> interfaces;
    double external_energy_J = 0, external_energy_pressure_tangent = 0; ///< Net energy into the cell.
};

/** Replay in chronological order at one carrier pressure. Only thermodynamic providers are evaluated.
 * Throws on inconsistent frozen provenance, material balance, intrinsic enthalpy or caloric admission.
 */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT EqmomThermalReplayEvaluation evaluate_eqmom_thermal_replay(
    const EqmomThermalReplayConfig& config, const EqmomCellThermalInput& input, double carrier_pressure_pa);
} // namespace SimpleFluid::Reacting
