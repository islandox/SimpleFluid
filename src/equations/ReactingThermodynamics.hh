/** @file ReactingThermodynamics.hh
 * @brief Conservative local interphase energy exchange and isobaric volume work.
 */
#pragma once

#include "materials/PhaseThermodynamics.hh"
#include "utils/export_helper.hh"

#include <cstddef>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace SimpleFluid::Reacting
{

/** Integrated closure packet. Positive moles/enthalpy/heat flow from phase first to phase second.
 * Carried enthalpy is supplied once per species (J/mol); heat is additional conductive exchange only.
 * With formation-energy caloric references, no extra latent/chemical heat may accompany this packet.
 */
struct IsobaricPhaseVolumeWork
{
    double first_volume_change = 0, second_volume_change = 0; ///< Supplied coupled EOS trial, m3.
};

struct InterphaseExchange
{
    std::vector<double> moles_first_to_second;
    std::vector<double> carried_molar_enthalpy;
    double heat_first_to_second = 0;
    std::optional<IsobaricPhaseVolumeWork> phase_volume_work = std::nullopt;
};
using InterphaseExchangeClosure = std::function<InterphaseExchange(const PhaseThermalState&,
    const MixtureThermodynamicPoint&, const PhaseThermalState&, const MixtureThermodynamicPoint&)>;

struct InterphaseExchangeResult
{
    PhaseThermalRecovery thermal;
    double mass_first_to_second = 0, enthalpy_first_to_second = 0, heat_first_to_second = 0;
    double pressure_work_on_first = 0, pressure_work_on_second = 0, external_mechanical_work = 0;
    double empty_phase_energy_roundoff = 0; ///< Numerical operand cancellation, never a physical heat source.
};
/** Pure atomic preview: joint donors and energy/range gates reject overdraw, never clip.
 * Two specified phases may be liquid/resolved gas or any explicitly owned gas population.
 * Optional isobaric phase-volume work is -p*deltaV; candidate EOS volumes must match the supplied trial.
 * Its net mechanical work is an external energy ledger, separate from paired interfacial enthalpy/heat.
 * Bubble collapse is not species destruction. A zeroed phase must carry exactly zero U.
 */
[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT InterphaseExchangeResult preview_interphase_exchange(
    std::span<const PhaseThermalState> phases, std::size_t first, std::size_t second,
    const InterphaseExchangeClosure& closure, PhaseThermalMode mode = PhaseThermalMode::Equilibrium);

} // namespace SimpleFluid::Reacting
