/** @file LowMachQbmmCapillaryRecovery.hh
 * @brief Local equilibrium-temperature recovery for the source-free mechanical QBMM closure.
 */
#pragma once

#include "solvers/details/LowMachQbmmLawInputs.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "utils/CompensatedSum.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting::qbmm_capillary_detail
{
using Solver = LowMachMixtureSolver;
using PressureSeeds = std::array<QbmmCapillaryBranchOptions, 2>;
using Sum = SimpleFluid::detail::CompensatedSum<double>;

struct SIMPLEFLUID_SOLVERS_LOCAL Recovery
{
    Solver::CellState cell;
    std::vector<double> volumes, viscosities, caloric_scales;
    double volume = 0, derivative = 0, work = 0, work_magnitude = 0, pressure_operands = 0;
};

class SIMPLEFLUID_SOLVERS_LOCAL RecoveryRangeError : public std::domain_error
{
public:
    using std::domain_error::domain_error;
};

struct SIMPLEFLUID_SOLVERS_LOCAL PhaseData
{
    bool capillary = false;
    double mass = 0;
    std::vector<double> fractions;
    PressureSeeds seeds;
};

struct SIMPLEFLUID_SOLVERS_LOCAL PhaseSample
{
    double volume = 0, energy = 0, enthalpy = 0, viscosity = 0;
    double volume_T = 0, volume_p = 0, energy_T = 0, energy_p = 0, enthalpy_T = 0, enthalpy_p = 0;
    PressureSeeds seeds;
    std::optional<QbmmCapillaryFamilyState> capillary;
};

struct SIMPLEFLUID_SOLVERS_LOCAL ThermalSample
{
    double temperature = 0, residual = 0, slope = 0, roundoff = 0;
    std::vector<PhaseSample> phases;
};

SIMPLEFLUID_SOLVERS_LOCAL inline PhaseData phase_data(const Solver::CellState& cell, const Solver::Options& options,
    std::size_t index, double pressure, PressureSeeds seeds)
{
    const auto& phase = cell.phases.at(index);
    if (!phase.thermodynamics || !std::isfinite(phase.internal_energy))
        throw std::invalid_argument("QBMM caloric recovery needs a phase EOS and finite internal energy.");
    const auto& species = phase.thermodynamics->catalog().species();
    if (phase.moles.size() != species.size())
        throw std::invalid_argument("QBMM caloric phase composition must match its EOS catalog.");

    // Match the native common-pressure property inputs used to form accepted volume packets.
    double mass = 0, amount = 0;
    for (std::size_t i = 0; i < phase.moles.size(); ++i)
    {
        const double moles = phase.moles[i];
        const double species_mass = moles * species[i].molarMass;
        if (!std::isfinite(moles) || moles < 0 || !std::isfinite(species_mass) || (moles > 0 && species_mass == 0))
            throw std::invalid_argument("QBMM caloric phase stocks are invalid or unrepresentable.");
        amount += moles;
        mass += species_mass;
    }
    PhaseData data{qbmm_detail::active_capillary_family(options, index), mass, {}, std::move(seeds)};
    if (!std::isfinite(data.mass) || !std::isfinite(amount))
        throw std::invalid_argument("QBMM caloric phase mass or molar amount is unrepresentable.");
    if (data.mass == 0)
    {
        if (phase.internal_energy != 0)
            throw std::invalid_argument("An absent QBMM caloric phase cannot store internal energy.");
        if (data.capillary)
            (void) qbmm_native_law_detail::capillary_family(options, cell, index, 0, pressure);
        return data;
    }
    if (!data.capillary)
    {
        const auto& bounds = phase.thermodynamics->bounds();
        if (pressure < bounds.minimum_pressure || pressure > bounds.maximum_pressure)
            throw RecoveryRangeError("QBMM carrier pressure is outside an occupied phase's EOS interval.");
        data.fractions = phase.moles;
        for (double& fraction : data.fractions)
            fraction /= amount;
    }
    return data;
}

SIMPLEFLUID_SOLVERS_LOCAL inline PhaseSample sample_phase(const Solver::CellState& cell, const Solver::Options& options,
    std::size_t index, double pressure, double temperature, PhaseData& data, bool retain_nodes = false)
{
    PhaseSample sample;
    if (data.mass == 0)
        return sample;
    if (data.capillary)
    {
        QbmmCapillaryFamilyState family;
        const auto solve = [&](const PressureSeeds& seeds)
        {
            try
            {
                return qbmm_native_law_detail::capillary_family(options, cell, index, temperature, pressure, seeds);
            }
            catch (const std::domain_error& error)
            {
                throw RecoveryRangeError(error.what());
            }
        };
        try
        {
            family = solve(data.seeds);
        }
        catch (const RecoveryRangeError&)
        {
            if (std::ranges::none_of(data.seeds, [](const auto& branch) { return bool(branch.pressure_seed_pa); }))
                throw;
            auto unseeded = data.seeds;
            for (auto& branch : unseeded)
                branch.pressure_seed_pa.reset();
            family = solve(unseeded);
        }
        sample.volume = family.total_volume_m3;
        sample.energy = family.total_internal_energy_J;
        sample.enthalpy = family.carrier_enthalpy_J;
        sample.volume_T = family.dtotal_volume_dT;
        sample.volume_p = family.dtotal_volume_dp_l;
        sample.energy_T = family.dtotal_internal_energy_dT;
        sample.energy_p = family.dtotal_internal_energy_dp_l;
        sample.enthalpy_T = family.dcarrier_enthalpy_dT;
        sample.enthalpy_p = family.dcarrier_enthalpy_dp_l;
        Sum viscosity;
        for (std::size_t i = 0; i < data.seeds.size(); ++i)
        {
            auto& seed = data.seeds[i].pressure_seed_pa;
            if (i < family.active_atoms)
            {
                const auto& node = family.nodes[i];
                const double volume_fraction = (node.count * node.volume_m3) / sample.volume;
                viscosity += volume_fraction * node.point.dynamic_viscosity;
                seed = node.absolute_pressure_pa;
            }
            else
                seed.reset();
        }
        sample.viscosity = viscosity.value();
        sample.seeds = data.seeds;
        if (retain_nodes)
            sample.capillary.emplace(std::move(family));
    }
    else
    {
        const auto point = cell.phases[index].thermodynamics->evaluate(temperature, pressure, data.fractions);
        sample.volume = data.mass / point.density;
        sample.energy = data.mass * point.internal_energy;
        sample.viscosity = point.dynamic_viscosity;
        sample.volume_T = -sample.volume * (point.density_temperature / point.density);
        sample.volume_p = -sample.volume * (point.density_pressure / point.density);
        sample.energy_T = data.mass * point.internal_energy_temperature;
        sample.energy_p = data.mass * point.internal_energy_pressure;
        sample.enthalpy = std::fma(pressure, sample.volume, sample.energy);
        sample.enthalpy_T = std::fma(pressure, sample.volume_T, sample.energy_T);
        sample.enthalpy_p = std::fma(pressure, sample.volume_p, sample.volume + sample.energy_p);
    }
    const std::array values{sample.volume, sample.energy, sample.enthalpy, sample.viscosity, sample.volume_T,
        sample.volume_p, sample.energy_T, sample.energy_p, sample.enthalpy_T, sample.enthalpy_p};
    if (sample.volume <= 0 || !std::ranges::all_of(values, [](double value) { return std::isfinite(value); }))
        throw RecoveryRangeError("QBMM caloric phase volume, energy or derivative is unrepresentable.");
    return sample;
}

template<class Evaluate>
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL ThermalSample invert_temperature(
    double lower, double upper, double seed, double relative_tolerance, Evaluate&& evaluate)
{
    if (!(lower <= upper && std::isfinite(upper)))
        throw RecoveryRangeError("Occupied QBMM phases have no common caloric interval.");
    const auto try_sample = [&](double temperature) -> std::optional<ThermalSample>
    {
        try
        {
            return evaluate(temperature);
        }
        catch (const RecoveryRangeError&)
        {
            return std::nullopt;
        }
    };
    // An accepted temperature is normally feasible, even when an EOS/Laplace root leaves the pressure range at Tmin
    // or Tmax. Probe the declared interval only if the accepted seed fails at the current carrier pressure.
    seed = seed > 0 && std::isfinite(seed) ? std::clamp(seed, lower, upper) : std::midpoint(lower, upper);
    auto anchor = try_sample(seed);
    for (int i = 0; !anchor && i <= 16 && lower < upper; ++i)
    {
        const double temperature = std::lerp(lower, upper, i / 16.0);
        if (temperature != seed)
            anchor = try_sample(temperature);
    }
    if (!anchor)
        throw RecoveryRangeError("No feasible QBMM caloric seed was found in the declared temperature interval.");
    if (anchor->residual == 0)
        return std::move(*anchor);

    std::optional<ThermalSample> low, high;
    const auto retain = [&](ThermalSample sample)
    {
        if (sample.residual < 0)
        {
            lower = sample.temperature;
            low = std::move(sample);
        }
        else
        {
            upper = sample.temperature;
            high = std::move(sample);
        }
    };
    retain(std::move(*anchor));
    bool tried_outer_bound = false;
    for (int iteration = 0; iteration < 360; ++iteration)
    {
        const auto& best = low && (!high || std::abs(low->residual) <= std::abs(high->residual)) ? *low : *high;
        double temperature = std::midpoint(lower, upper);
        if (iteration % 2 == 0)
        {
            const double newton = best.temperature - best.residual / best.slope;
            if (newton > lower && newton < upper)
                temperature = newton;
        }
        if ((!low || !high) && !tried_outer_bound && lower < upper &&
            (iteration > 0 || !(temperature > lower && temperature < upper)))
        {
            temperature = low ? upper : lower;
            tried_outer_bound = true;
        }
        else if (!(temperature > lower && temperature < upper))
        {
            if (low && high)
                return best;
            throw RecoveryRangeError("QBMM caloric energy is outside the feasible temperature interval.");
        }

        auto trial = try_sample(temperature);
        if (!trial)
        {
            if (low && high)
                throw RecoveryRangeError("QBMM caloric bracket crosses an infeasible temperature.");
            // The unvisited side could have a feasible root before this inadmissible trial. Keep subdividing toward
            // the last feasible point until a signed bracket or the boundary of its branch is resolved.
            if (low)
                upper = temperature;
            else
                lower = temperature;
            tried_outer_bound = true;
            continue;
        }
        if (trial->residual == 0 ||
            (temperature > lower && temperature < upper &&
                std::abs(trial->residual) <=
                    std::min(trial->roundoff, (relative_tolerance * temperature) * trial->slope)))
            return std::move(*trial);
        retain(std::move(*trial));
    }
    throw RecoveryRangeError("QBMM caloric temperature inversion did not converge.");
}

[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL inline ThermalSample recover_sample(const Solver::CellState& input,
    std::span<const double> advected_volumes, double carrier_pressure, const Solver::Options& options,
    std::size_t first, std::size_t last, std::span<const PressureSeeds> seeds, double temperature_seed = 0,
    bool retain_nodes = false)
{
    const bool with_work = !advected_volumes.empty();
    if (with_work && (advected_volumes.size() != input.phases.size() || first != 0 || last != input.phases.size()))
        throw std::invalid_argument("QBMM advected volumes must use physical phase order.");
    if (!seeds.empty() && seeds.size() != input.phases.size())
        throw std::invalid_argument("QBMM capillary pressure seeds must use physical phase order.");
    if (!std::isfinite(carrier_pressure) || carrier_pressure <= 0)
        throw RecoveryRangeError("QBMM caloric recovery needs a positive finite carrier absolute pressure.");

    std::vector<PhaseData> data;
    data.reserve(last - first);
    double lower = 0, upper = std::numeric_limits<double>::infinity(), seed = temperature_seed;
    bool occupied = false;
    for (std::size_t a = first; a < last; ++a)
    {
        auto& phase = data.emplace_back(
            phase_data(input, options, a, carrier_pressure, seeds.empty() ? PressureSeeds{} : seeds[a]));
        if (with_work && (!std::isfinite(advected_volumes[a]) || advected_volumes[a] < 0 ||
                             (phase.mass == 0 && advected_volumes[a] != 0)))
            throw std::invalid_argument("QBMM advected phase volume is invalid for its material stocks.");
        if (phase.mass == 0)
            continue;
        occupied = true;
        const auto& state = input.phases[a];
        if (!(seed > 0) && std::isfinite(state.temperature))
            seed = state.temperature;
        const auto& bounds = state.thermodynamics->bounds();
        lower = std::max(lower, bounds.minimum_temperature);
        upper = std::min(upper, bounds.maximum_temperature);
        if (phase.capillary)
        {
            const auto& law = *options.qbmm_surface_tension_laws[a];
            lower = std::max(lower, law.minimum_temperature_K);
            upper = std::min(upper, law.maximum_temperature_K);
        }
    }

    if (!occupied)
    {
        if (with_work)
            throw RecoveryRangeError("QBMM caloric pressure work requires an occupied phase.");
        ThermalSample empty;
        empty.phases.resize(last - first);
        return empty;
    }

    constexpr double resolution = .5 * std::numeric_limits<double>::epsilon();
    const double relative_tolerance = std::min(
        resolution, .0625 * std::min(options.conservation_relative_tolerance, options.thermal_relative_tolerance));
    const auto evaluate = [&](double temperature)
    {
        ThermalSample evaluated;
        evaluated.temperature = temperature;
        evaluated.phases.reserve(data.size());
        Sum energy_change, volume_change, slope, operands;
        bool unchanged = true;
        for (std::size_t a = first; a < last; ++a)
        {
            const auto& phase = input.phases[a];
            const auto& sample = evaluated.phases.emplace_back(
                sample_phase(input, options, a, carrier_pressure, temperature, data[a - first], retain_nodes));
            energy_change += sample.energy - phase.internal_energy;
            slope += with_work ? sample.enthalpy_T : sample.energy_T;
            operands += std::abs(phase.internal_energy) + std::abs(with_work ? sample.enthalpy : sample.energy);
            if (with_work)
            {
                volume_change += sample.volume - advected_volumes[a];
                operands += carrier_pressure * advected_volumes[a];
            }
            unchanged = unchanged && sample.energy == phase.internal_energy &&
                        (sample.volume == 0 || phase.temperature == temperature) &&
                        (!with_work || sample.volume == advected_volumes[a]);
        }
        // Sum the phase changes before adding work. This keeps the residual in the actual energy reference and
        // gives exact cancellation for an unchanged accepted state, even at a declared endpoint.
        evaluated.residual = unchanged ? 0 : std::fma(carrier_pressure, volume_change.value(), energy_change.value());
        evaluated.slope = slope.value();
        evaluated.roundoff = resolution * operands.value();
        if (!std::isfinite(evaluated.residual) || !std::isfinite(evaluated.roundoff) ||
            !std::isfinite(evaluated.slope) || evaluated.slope <= 0)
            throw RecoveryRangeError("QBMM caloric target or total temperature derivative is invalid.");
        return evaluated;
    };
    auto root = invert_temperature(lower, upper, seed, relative_tolerance, evaluate);
    if (!with_work)
    {
        Sum caloric_scale;
        for (const auto& sample : root.phases)
            caloric_scale += root.temperature * std::abs(sample.energy_T);
        if (!std::isfinite(caloric_scale.value()) ||
            std::abs(root.residual) > options.conservation_relative_tolerance * caloric_scale.value())
            throw RecoveryRangeError("QBMM internal energy cannot be preserved within the caloric tolerance.");
    }
    return root;
}

[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL inline Recovery recover_cell(const Solver::CellState& input,
    std::span<const double> advected_volumes, double carrier_pressure, const Solver::Options& options,
    std::span<PressureSeeds> seeds)
{
    const auto count = input.phases.size();
    const auto root = recover_sample(input, advected_volumes, carrier_pressure, options, 0, count, seeds);
    const bool with_work = !advected_volumes.empty();
    Recovery result{input, std::vector<double>(count), std::vector<double>(count), std::vector<double>(count)};
    Sum volume, volume_p, volume_T, residual_p, work, work_magnitude, pressure_operands;
    for (std::size_t a = 0; a < count; ++a)
    {
        auto& phase = result.cell.phases[a];
        const auto& sample = root.phases[a];
        phase.absolute_pressure = carrier_pressure;
        phase.internal_energy = sample.energy;
        phase.temperature = sample.volume > 0 ? root.temperature : 0;
        result.volumes[a] = sample.volume;
        result.viscosities[a] = sample.viscosity;
        result.caloric_scales[a] = root.temperature * std::abs(sample.energy_T);
        if (!std::isfinite(result.caloric_scales[a]))
            throw RecoveryRangeError("QBMM caloric energy scale is unrepresentable.");
        volume += sample.volume;
        volume_p += sample.volume_p;
        volume_T += sample.volume_T;
        // The work equation's fixed-T pressure derivative is H_p - sum(W). Subtract phase by phase to preserve
        // exact cancellation for an incompressible phase with unchanged volume.
        residual_p += with_work ? sample.enthalpy_p - advected_volumes[a] : sample.energy_p;
        if (with_work)
        {
            const double phase_work = -carrier_pressure * (sample.volume - advected_volumes[a]);
            work += phase_work;
            work_magnitude += std::abs(phase_work);
            pressure_operands += carrier_pressure * sample.volume + carrier_pressure * advected_volumes[a];
        }
    }
    result.volume = volume.value();
    if (root.slope > 0)
        result.derivative = std::fma(volume_T.value(), -residual_p.value() / root.slope, volume_p.value());
    result.work = work.value();
    result.work_magnitude = work_magnitude.value();
    result.pressure_operands = pressure_operands.value();
    const std::array totals{
        result.volume, result.derivative, result.work, result.work_magnitude, result.pressure_operands};
    if (!std::ranges::all_of(totals, [](double value) { return std::isfinite(value); }))
        throw RecoveryRangeError("QBMM caloric pressure susceptibility or work is unrepresentable.");
    if (!seeds.empty())
        for (std::size_t a = 0; a < count; ++a)
            if (qbmm_detail::active_capillary_family(options, a) && root.phases[a].volume > 0)
                seeds[a] = root.phases[a].seeds;
    return result;
}

/** Close U_new + p_l V_new = U_adv + p_l W at common T. */
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL inline Recovery recover_work(const Solver::CellState& cell,
    std::span<const double> advected_volumes, double carrier_pressure, const Solver::Options& options,
    std::span<PressureSeeds> seeds = {})
{
    if (advected_volumes.empty())
        throw std::invalid_argument("QBMM pressure work requires an advected-volume packet.");
    return recover_cell(cell, advected_volumes, carrier_pressure, options, seeds);
}

/** Close the supplied internal-energy inventory at common T before accepting an initial state. */
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL inline Recovery recover_initial(
    const Solver::CellState& cell, double carrier_pressure, const Solver::Options& options)
{
    auto result = recover_cell(cell, {}, carrier_pressure, options, {});
    for (size_t a = 0; a < cell.phases.size(); ++a)
        if (result.volumes[a] > 0)
        {
            const double roundoff =
                64 * std::numeric_limits<double>::epsilon() *
                (std::abs(result.cell.phases[a].internal_energy) + std::abs(cell.phases[a].internal_energy) +
                    carrier_pressure * result.volumes[a]);
            if (!(roundoff <= .25 * options.conservation_relative_tolerance * result.caloric_scales[a]))
                throw std::invalid_argument(
                    "Initial energy reference is too poorly conditioned for requested caloric accuracy.");
        }
    return result;
}

/** Recover the donor at fixed carrier pressure using its actual transported gas energy. */
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL inline ThermalSample recover_donor_sample(const Solver::CellState& cell,
    std::size_t phase, double temperature_seed, double carrier_pressure, const Solver::Options& options,
    bool retain_nodes = true)
{
    if (phase >= cell.phases.size())
        throw std::invalid_argument("QBMM donor phase is outside the physical phase layout.");
    return recover_sample(cell, {}, carrier_pressure, options, phase, phase + 1, {}, temperature_seed, retain_nodes);
}

[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL inline double recover_donor_volume(const Solver::CellState& cell,
    std::size_t phase, double temperature_seed, double carrier_pressure, const Solver::Options& options)
{
    return recover_donor_sample(cell, phase, temperature_seed, carrier_pressure, options, false).phases.front().volume;
}
} // namespace SimpleFluid::Reacting::qbmm_capillary_detail
