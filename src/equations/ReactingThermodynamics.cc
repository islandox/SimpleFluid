#include "equations/ReactingThermodynamics.hh"
#include "materials/details/PhaseComposition.hh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace SimpleFluid::Reacting
{
namespace
{
using phase_composition_detail::composition;
using phase_composition_detail::finite;
using phase_composition_detail::require;
using phase_composition_detail::validate_phase;
} // namespace

InterphaseExchangeResult preview_interphase_exchange(std::span<const PhaseThermalState> phases, std::size_t first,
    std::size_t second, const InterphaseExchangeClosure& closure, PhaseThermalMode mode)
{
    require(first < phases.size() && second < phases.size() && first != second && static_cast<bool>(closure),
        "Interphase exchange requires two distinct phases and a closure.");
    double total = 0;
    for (const auto& phase : phases)
    {
        validate_phase(phase);
        total += phase.internal_energy;
    }
    const auto initial = recover_phase_temperatures(phases, total, mode);
    const auto& a = initial.phases[first];
    const auto& b = initial.phases[second];
    require(&a.thermodynamics->catalog() == &b.thermodynamics->catalog(),
        "Interphase exchange requires one shared immutable species catalog.");
    require(a.thermodynamics->energy_convention() == b.thermodynamics->energy_convention(),
        "Interphase exchange phases use different chemical formation-energy conventions.");
    const auto ca = composition(a.thermodynamics->catalog(), a.moles);
    const auto cb = composition(b.thermodynamics->catalog(), b.moles);
    // Empty receiver can be initialized by a closure, but has no invented EOS state or temperature.
    const auto pa = ca.amount > 0 ? a.thermodynamics->evaluate(a.temperature, a.absolute_pressure, ca.fractions)
                                  : MixtureThermodynamicPoint{};
    const auto pb = cb.amount > 0 ? b.thermodynamics->evaluate(b.temperature, b.absolute_pressure, cb.fractions)
                                  : MixtureThermodynamicPoint{};
    const auto exchange = closure(a, pa, b, pb);
    require(exchange.moles_first_to_second.size() == a.moles.size() &&
                exchange.carried_molar_enthalpy.size() == a.moles.size() && finite(exchange.heat_first_to_second),
        "Interphase closure packet has invalid species shape or heat.");
    auto candidate = initial.phases;
    InterphaseExchangeResult result;
    for (std::size_t i = 0; i < a.moles.size(); ++i)
    {
        const double delta = exchange.moles_first_to_second[i], h = exchange.carried_molar_enthalpy[i];
        require(finite(delta) && finite(h), "Interphase closure packet has nonfinite transfer/enthalpy.");
        require(delta <= a.moles[i] && -delta <= b.moles[i], "Interphase exchange overdraws a species donor.");
        candidate[first].moles[i] -= delta;
        candidate[second].moles[i] += delta;
        result.mass_first_to_second += delta * a.thermodynamics->catalog().species()[i].molarMass;
        result.enthalpy_first_to_second += delta * h;
    }
    result.heat_first_to_second = exchange.heat_first_to_second;
    require(finite(result.mass_first_to_second) && finite(result.enthalpy_first_to_second),
        "Interphase exchange mass/enthalpy overflow.");
    const double energy = result.enthalpy_first_to_second + result.heat_first_to_second;
    candidate[first].internal_energy -= energy;
    candidate[second].internal_energy += energy;
    if (exchange.phase_volume_work)
    {
        const auto work = *exchange.phase_volume_work;
        require(finite(work.first_volume_change) && finite(work.second_volume_change),
            "Isobaric phase-volume work is nonfinite.");
        result.pressure_work_on_first = -a.absolute_pressure * work.first_volume_change;
        result.pressure_work_on_second = -b.absolute_pressure * work.second_volume_change;
        result.external_mechanical_work = result.pressure_work_on_first + result.pressure_work_on_second;
        candidate[first].internal_energy += result.pressure_work_on_first;
        candidate[second].internal_energy += result.pressure_work_on_second;
        total += result.external_mechanical_work;
    }
    for (size_t phase_index = 0; phase_index < candidate.size(); ++phase_index)
        if (auto& phase = candidate[phase_index]; composition(phase.thermodynamics->catalog(), phase.moles).amount == 0)
        {
            const double phase_work = phase_index == first
                                          ? result.pressure_work_on_first
                                          : (phase_index == second ? result.pressure_work_on_second : 0);
            const double transferred_energy = phase_index == first || phase_index == second ? energy : 0;
            const double operand_bound = 32 * std::numeric_limits<double>::epsilon() *
                                         (std::abs(initial.phases[phase_index].internal_energy) +
                                             std::abs(transferred_energy) + std::abs(phase_work));
            require(exchange.phase_volume_work ? std::abs(phase.internal_energy) <= operand_bound
                                               : phase.internal_energy == 0,
                "Interphase exchange leaves physical energy in a completely depleted phase.");
            result.empty_phase_energy_roundoff -= phase.internal_energy;
            total -= phase.internal_energy;
            phase.internal_energy = 0;
            phase.temperature = 0;
        }
    // Even equilibrium mode must satisfy individual finite-energy availability before common-T relaxation.
    (void) recover_phase_temperatures(candidate, total, PhaseThermalMode::SeparatePhaseTemperatures);
    result.thermal = recover_phase_temperatures(candidate, total, mode);
    if (exchange.phase_volume_work)
    {
        const auto check_volume = [&](size_t i, double change)
        {
            const double error = result.thermal.volumes[i] - initial.volumes[i] - change;
            const double scale = std::max({initial.volumes[i], result.thermal.volumes[i], std::abs(change)});
            require(std::abs(error) <= 2e-10 * scale,
                "Supplied isobaric work does not match recovered phase-volume changes.");
        };
        check_volume(first, exchange.phase_volume_work->first_volume_change);
        check_volume(second, exchange.phase_volume_work->second_volume_change);
    }
    return result;
}

} // namespace SimpleFluid::Reacting
