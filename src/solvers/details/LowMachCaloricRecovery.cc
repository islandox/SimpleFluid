/** @file LowMachCaloricRecovery.cc
 * @brief Local enthalpy inversion and pressure-conditioned thermal recovery.
 */
#include "solvers/details/LowMachCaloricRecovery.hh"
#include "MoM/details/EqmomCaloricRangeError.hh"
#include "equations/details/PressureConditionedThermalResolution.hh"
#include "solvers/details/LowMachEqmomNativeThermal.hh"
#include "solvers/details/LowMachMixtureSolverInternal.hh"
#include "utils/CompensatedSum.hh"
#include "utils/details/Binary64Arithmetic.hh"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

namespace SimpleFluid::Reacting::low_mach_detail
{
namespace
{
struct SectionalConditioning
{
    PressureConditionedThermalEvaluation evaluation;
    double total_energy;
};

SectionalConditioning evaluate_sectional_conditioning(const Solver::CellState& transported,
    const Solver::Options& options, const FrozenInterphasePlan& plan, std::span<const double> caloric_energy_target,
    std::span<const double> advected_volumes, double pressure, const eqmom_native_detail::SourceBatch* sources,
    std::size_t owned_cell)
{
    auto prior_phases = transported.phases;
    for (std::size_t a = 0; a < prior_phases.size(); ++a)
        prior_phases[a].moles = plan.final_moles[a];
    const auto frozen_phases =
        eqmom_native_detail::conditioned_phase_closures(transported, options, sources, owned_cell);
    auto evaluated = conditioned_thermal_detail::evaluate_with_resolution(plan, prior_phases, caloric_energy_target,
        advected_volumes, pressure, options.thermal_mode,
        {options.conservation_relative_tolerance, options.thermal_relative_tolerance}, {}, frozen_phases);
    NativeSum energy;
    for (std::size_t a = 0; a < prior_phases.size(); ++a)
    {
        energy += caloric_energy_target[a];
        for (const auto part : evaluated.raw_applied_phase_energy[a])
            for (const auto term : detail::binary64::split_storage(part))
                energy += term;
    }
    return {std::move(evaluated), energy.value()};
}

void reconcile_sectional_energy(PressureConditionedThermalEvaluation& conditioned,
    eqmom_native_detail::ThermalRecovery& recovered, std::span<const double> caloric_energy_target,
    std::span<const double> advected_volumes, double pressure)
{
    conditioned.phases = recovered.cell.phases;
    conditioned.volumes = recovered.volumes;
    conditioned.total_volume = recovered.volume;
    conditioned.volume_pressure_derivative = recovered.derivative;
    conditioned.pressure_work = recovered.work;
    conditioned.work_magnitude = recovered.work_magnitude;
    conditioned.pressure_operands = recovered.pressure_operands;
    conditioned.viscosities = recovered.viscosities;
    conditioned.caloric_scales = recovered.caloric_scales;
    conditioned.empty_phase_energy_roundoff = 0;
    for (std::size_t a = 0; a < caloric_energy_target.size(); ++a)
    {
        recovered.replay_external_energy[a] += conditioned.applied_phase_energy[a];
        auto& raw = conditioned.raw_applied_phase_energy[a];
        const auto& phase = recovered.cell.phases[a];
        detail::CompensatedSum<long double> energy;
        energy += phase.internal_energy;
        energy += -caloric_energy_target[a];
        energy += static_cast<long double>(pressure) * (recovered.volumes[a] - advected_volumes[a]);
        raw = {energy.value(), 0};
        conditioned.applied_phase_energy[a] = static_cast<double>(energy.value());
    }
}

CaloricCell recover_sectional(const Solver::CellState& transported, std::span<const double> advected_volumes,
    double pressure, const Solver::Options& options, const FrozenInterphasePlan* conditioned_plan,
    std::span<const double> caloric_energy_target, std::span<double> temperature_resolution,
    const eqmom_native_detail::SourceBatch* sources, std::size_t owned_cell, bool capture_inventory)
{
    try
    {
        std::optional<PressureConditionedThermalEvaluation> conditioned;
        std::optional<double> conditioned_total_energy;
        if (conditioned_plan)
        {
            auto evaluated = evaluate_sectional_conditioning(transported, options, *conditioned_plan,
                caloric_energy_target, advected_volumes, pressure, sources, owned_cell);
            conditioned = std::move(evaluated.evaluation);
            conditioned_total_energy = evaluated.total_energy;
        }
        auto recovered = eqmom_native_detail::recover_work(transported, options, sources, owned_cell, advected_volumes,
            pressure, conditioned_total_energy, temperature_resolution, capture_inventory);
        NativeSum reservoir;
        for (const double energy : recovered.replay_external_energy)
            reservoir += energy;
        if (conditioned)
            reconcile_sectional_energy(*conditioned, recovered, caloric_energy_target, advected_volumes, pressure);
        return {std::move(recovered.cell), std::move(recovered.volumes), recovered.volume, recovered.derivative,
            recovered.work, 0, recovered.work_magnitude, recovered.pressure_operands, std::move(conditioned),
            std::move(recovered.viscosities), std::move(recovered.caloric_scales),
            std::move(recovered.replay_external_energy), reservoir.value(), std::move(recovered.gas_inventory)};
    }
    catch (const EqmomCaloricRangeError& error)
    {
        throw CaloricRangeError(error.what());
    }
    catch (const ThermalCaloricRangeError& error)
    {
        throw CaloricRangeError(error.what());
    }
}

CaloricCell recover_capillary(const Solver::CellState& transported, std::span<const double> advected_volumes,
    double pressure, const Solver::Options& options, std::span<qbmm_capillary_detail::PressureSeeds> capillary_seeds)
{
    try
    {
        auto recovered =
            qbmm_capillary_detail::recover_work(transported, advected_volumes, pressure, options, capillary_seeds);
        return {std::move(recovered.cell), std::move(recovered.volumes), recovered.volume, recovered.derivative,
            recovered.work, 0, recovered.work_magnitude, recovered.pressure_operands, {},
            std::move(recovered.viscosities), std::move(recovered.caloric_scales)};
    }
    catch (const qbmm_capillary_detail::RecoveryRangeError& error)
    {
        throw CaloricRangeError(error.what());
    }
}

CaloricCell recover_conditioned(const Solver::CellState& transported, std::span<const double> advected_volumes,
    double pressure, const Solver::Options& options, const FrozenInterphasePlan& plan,
    std::span<const double> caloric_energy_target, std::span<double> temperature_resolution)
{
    CaloricCell result{transported, std::vector<double>(transported.phases.size()), 0, 0, 0};
    check(bool(plan.capillary) == qbmm_detail::active_capillarity(options),
        "Conditioned thermal plan must retain the active capillary binding.");
    PressureConditionedThermalEvaluation evaluated;
    try
    {
        evaluated = conditioned_thermal_detail::evaluate_with_resolution(plan, transported.phases,
            caloric_energy_target, advected_volumes, pressure, options.thermal_mode,
            {options.conservation_relative_tolerance, options.thermal_relative_tolerance}, temperature_resolution);
    }
    catch (const ThermalCaloricRangeError& error)
    {
        throw CaloricRangeError(error.what());
    }
    result.cell.phases = evaluated.phases;
    result.volumes = evaluated.volumes;
    result.volume = evaluated.total_volume;
    result.derivative = evaluated.volume_pressure_derivative;
    result.work = evaluated.pressure_work;
    result.roundoff = evaluated.empty_phase_energy_roundoff;
    result.work_magnitude = evaluated.work_magnitude;
    result.pressure_operands = evaluated.pressure_operands;
    if (plan.capillary)
    {
        result.viscosities = evaluated.viscosities;
        result.caloric_scales = evaluated.caloric_scales;
    }
    result.conditioned = std::move(evaluated);
    return result;
}

struct PhaseCaloricData
{
    std::vector<double> composition;
    double mass = 0, target = 0;
    // Slots rotate with the bracket. Retain the EOS point at either endpoint
    // so the final U, V and pressure tangent use the same evaluated state.
    std::array<MixtureThermodynamicPoint, 3> points;
};

struct CaloricRoot
{
    double temperature;
    std::size_t slot;
};

struct CaloricSample
{
    double enthalpy = 0;
    double derivative = 0, operand_scale = 0;
};

double heat_slope(const MixtureThermodynamicPoint& point, double pressure, double mass)
{
    return mass *
           (point.internal_energy_temperature - pressure * point.density_temperature / (point.density * point.density));
}

class OrdinaryCaloricRecovery
{
public:
    OrdinaryCaloricRecovery(const Solver::CellState& transported, std::span<const double> advected_volumes, double p0,
        const Solver::Options& options, bool check_exact_enthalpy_seed);

    CaloricCell recover();

private:
    void assemble_targets(double p0);
    CaloricSample evaluate(std::optional<std::size_t> selected, double temperature, std::size_t slot);
    bool matches_transport_seed(double seed, std::size_t slot) const;
    CaloricRoot invert(std::optional<std::size_t> selected, double target, double lo, double hi);

    const Solver::CellState& transported_;
    std::span<const double> advected_volumes_;
    const Solver::Options& options_;
    bool check_exact_enthalpy_seed_;
    CaloricCell result_;
    std::vector<PhaseCaloricData> data_;
    double lower_ = 0, upper_ = std::numeric_limits<double>::infinity();
    double total_target_ = 0, occupied_temperature_ = 0;
};

OrdinaryCaloricRecovery::OrdinaryCaloricRecovery(const Solver::CellState& transported,
    std::span<const double> advected_volumes, double p0, const Solver::Options& options, bool check_exact_enthalpy_seed)
    : transported_(transported), advected_volumes_(advected_volumes), options_(options),
      check_exact_enthalpy_seed_(check_exact_enthalpy_seed),
      result_{transported, std::vector<double>(transported.phases.size()), 0, 0, 0}, data_(transported.phases.size())
{
    assemble_targets(p0);
}

void OrdinaryCaloricRecovery::assemble_targets(double p0)
{
    for (std::size_t a = 0; a < data_.size(); ++a)
    {
        auto& phase = result_.cell.phases[a];
        auto& caloric = data_[a];
        phase.absolute_pressure = p0 + transported_.mechanical_pressure;
        caloric.mass = phase_mass(phase);
        caloric.target = phase.internal_energy + phase.absolute_pressure * advected_volumes_[a];
        result_.pressure_operands += std::abs(phase.absolute_pressure * advected_volumes_[a]);
        total_target_ += caloric.target;
        if (caloric.mass > 0)
        {
            caloric.composition = fractions(phase);
            occupied_temperature_ = phase.temperature;
            lower_ = std::max(lower_, phase.thermodynamics->bounds().minimum_temperature);
            upper_ = std::min(upper_, phase.thermodynamics->bounds().maximum_temperature);
        }
        else
        {
            const double bound =
                32 * std::numeric_limits<double>::epsilon() *
                (std::abs(phase.internal_energy) + std::abs(phase.absolute_pressure * advected_volumes_[a]));
            check(std::abs(caloric.target) <= bound, "Empty phase has unallocated physical energy/volume work.");
            result_.roundoff -= caloric.target;
            total_target_ -= caloric.target;
            result_.work += phase.absolute_pressure * advected_volumes_[a];
            result_.work_magnitude += std::abs(phase.absolute_pressure * advected_volumes_[a]);
        }
    }
}

CaloricSample OrdinaryCaloricRecovery::evaluate(
    std::optional<std::size_t> selected, double temperature, std::size_t slot)
{
    CaloricSample sample;
    detail::CompensatedSum<double> derivative, operand_scale;
    for (std::size_t a = 0; a < data_.size(); ++a)
        if (data_[a].mass > 0 && (!selected || *selected == a))
        {
            auto& caloric = data_[a];
            const auto& phase = result_.cell.phases[a];
            auto& point = caloric.points[slot];
            point = phase.thermodynamics->evaluate(temperature, phase.absolute_pressure, caloric.composition);
            sample.enthalpy += caloric.mass * point.enthalpy;
            operand_scale += std::abs(caloric.mass * point.enthalpy);
            derivative += heat_slope(point, phase.absolute_pressure, caloric.mass);
        }
    sample.derivative = derivative.value();
    sample.operand_scale = operand_scale.value();
    return sample;
}

bool OrdinaryCaloricRecovery::matches_transport_seed(double seed, std::size_t slot) const
{
    bool same = true;
    for (std::size_t a = 0; a < data_.size() && same; ++a)
    {
        const auto& phase = result_.cell.phases[a];
        const auto& caloric = data_[a];
        if (caloric.mass == 0.)
            same = phase.internal_energy == 0. && advected_volumes_[a] == 0.;
        else
        {
            const auto& point = caloric.points[slot];
            same = phase.temperature == seed && phase.internal_energy == caloric.mass * point.internal_energy &&
                   advected_volumes_[a] == caloric.mass / point.density;
        }
    }
    return same;
}

CaloricRoot OrdinaryCaloricRecovery::invert(std::optional<std::size_t> selected, double target, double lo, double hi)
{
    check(lo <= hi && std::isfinite(target), "Low-Mach enthalpy target or common caloric interval is invalid.");
    std::size_t lo_slot = 0, hi_slot = 1, trial_slot = 2;
    auto minimum = evaluate(selected, lo, lo_slot);
    auto maximum = lo == hi ? minimum : evaluate(selected, hi, hi_slot);
    check(
        std::isfinite(minimum.enthalpy) && std::isfinite(maximum.enthalpy), "Low-Mach enthalpy bounds are nonfinite.");
    const double seed = selected ? transported_.phases[*selected].temperature : occupied_temperature_;
    std::optional<CaloricSample> seed_sample;
    const auto seed_slot = seed == lo ? lo_slot : (seed == hi ? hi_slot : trial_slot);
    const auto sample_seed = [&]() -> const CaloricSample&
    {
        if (!seed_sample)
            seed_sample = seed == lo ? minimum : (seed == hi ? maximum : evaluate(selected, seed, seed_slot));
        return *seed_sample;
    };
    if (uses_qbmm_kinetic_transport(options_.qbmm_model) && !selected && seed >= lo && seed <= hi)
    {
        // At a valid EOS endpoint, m*h and m*e + p*(m/rho) can round to opposite sides of the
        // enthalpy bound. First test the defining U and V equalities in every physical phase.
        sample_seed();
        if (matches_transport_seed(seed, seed_slot))
            return {seed, seed_slot};
    }
    if (target < minimum.enthalpy || target > maximum.enthalpy)
        throw CaloricRangeError("Low-Mach phase enthalpy is outside supplied caloric validity bounds.");
    // Preserve an already represented enthalpy root during forced explicit transport.
    if (check_exact_enthalpy_seed_ && seed >= lo && seed <= hi && sample_seed().enthalpy == target)
        return {seed, seed_slot};
    if (target == minimum.enthalpy)
        return {lo, lo_slot};
    if (target == maximum.enthalpy)
        return {hi, hi_slot};
    const auto use_lower = [&]
    {
        const double left = target - minimum.enthalpy, right = maximum.enthalpy - target;
        if (std::isfinite(left) && std::isfinite(right))
            return left <= right;
        detail::CompensatedSum<double> midpoint;
        midpoint += std::scalbn(minimum.enthalpy, -1);
        midpoint += std::scalbn(maximum.enthalpy, -1);
        midpoint += -target;
        return midpoint.value() >= 0;
    };
    const double relative_tolerance = std::min(.5 * std::numeric_limits<double>::epsilon(),
        .0625 * std::min(options_.conservation_relative_tolerance, options_.thermal_relative_tolerance));
    double trial = seed > lo && seed < hi ? seed : std::midpoint(lo, hi);
    for (int iteration = 0; iteration < 360; ++iteration)
    {
        if (!(trial > lo && trial < hi))
            return use_lower() ? CaloricRoot{lo, lo_slot} : CaloricRoot{hi, hi_slot};

        const auto sample = seed_sample && trial == seed ? *seed_sample : evaluate(selected, trial, trial_slot);
        seed_sample.reset();
        check(std::isfinite(sample.enthalpy), "Low-Mach enthalpy inversion returned nonfinite enthalpy.");
        const double residual = static_cast<double>(sample.enthalpy) - target;
        const auto roundoff = .5 * std::numeric_limits<double>::epsilon() *
                              std::max(sample.operand_scale, std::abs(static_cast<double>(target)));
        if (residual == 0 ||
            (std::isfinite(sample.derivative) && sample.derivative > 0 &&
                std::abs(residual) <= std::min(roundoff, (relative_tolerance * trial) * sample.derivative)))
            return {trial, trial_slot};
        const bool below = residual < 0;
        if (below)
        {
            lo = trial;
            minimum = sample;
            std::swap(lo_slot, trial_slot);
        }
        else
        {
            hi = trial;
            maximum = sample;
            std::swap(hi_slot, trial_slot);
        }

        trial = std::midpoint(lo, hi);
        const bool from_lower = use_lower();
        const auto& base = from_lower ? minimum : maximum;
        const double base_temperature = from_lower ? lo : hi;
        const double base_residual = static_cast<double>(base.enthalpy) - target;
        if (iteration % 2 == 0 && std::isfinite(base.derivative) && base.derivative > 0)
        {
            const double next = static_cast<double>(base_temperature - base_residual / base.derivative);
            if (next > lo && next < hi)
                trial = next;
        }
    }
    throw std::runtime_error("Low-Mach phase enthalpy inversion did not converge.");
}

CaloricCell OrdinaryCaloricRecovery::recover()
{
    const bool equilibrium = options_.thermal_mode == PhaseThermalMode::Equilibrium;
    const auto common = equilibrium ? invert(std::nullopt, total_target_, lower_, upper_) : CaloricRoot{};
    double h_t = 0, h_p = 0, v_t = 0, v_p = 0, adv_volume = 0;
    for (std::size_t a = 0; a < data_.size(); ++a)
    {
        auto& phase = result_.cell.phases[a];
        const auto& caloric = data_[a];
        const auto mass = caloric.mass;
        if (mass == 0)
        {
            phase.temperature = 0;
            phase.internal_energy = 0;
            continue;
        }
        const auto& bounds = phase.thermodynamics->bounds();
        const auto root =
            equilibrium ? common : invert(a, caloric.target, bounds.minimum_temperature, bounds.maximum_temperature);
        phase.temperature = root.temperature;
        const auto& point = caloric.points[root.slot];
        const double rho2 = point.density * point.density;
        const double vt = -mass * point.density_temperature / rho2;
        const double vp = -mass * point.density_pressure / rho2;
        const double ht = heat_slope(point, phase.absolute_pressure, mass);
        const double hp = mass * (1 / point.density + phase.temperature * point.density_temperature / rho2);
        check(std::isfinite(ht) && ht > 0 && std::isfinite(hp) && std::isfinite(vt) && std::isfinite(vp),
            "Low-Mach phase caloric/pressure derivatives are invalid.");
        result_.volumes[a] = mass / point.density;
        result_.pressure_operands += std::abs(phase.absolute_pressure * result_.volumes[a]);
        phase.internal_energy = mass * point.internal_energy;
        result_.volume += result_.volumes[a];
        const double phase_work = -phase.absolute_pressure * (result_.volumes[a] - advected_volumes_[a]);
        result_.work += phase_work;
        result_.work_magnitude += std::abs(phase_work);
        h_t += ht;
        h_p += hp;
        v_t += vt;
        v_p += vp;
        adv_volume += advected_volumes_[a];
        if (options_.thermal_mode == PhaseThermalMode::SeparatePhaseTemperatures)
            result_.derivative += vp + vt * (advected_volumes_[a] - hp) / ht;
    }
    if (options_.thermal_mode == PhaseThermalMode::Equilibrium)
        result_.derivative = v_p + v_t * (adv_volume - h_p) / h_t;
    check(std::isfinite(result_.derivative), "Low-Mach mixture pressure susceptibility is nonfinite.");
    return std::move(result_);
}
} // namespace

CaloricCell recover_enthalpy(const Solver::CellState& transported, std::span<const double> advected_volumes, double p0,
    const Solver::Options& options, bool check_exact_enthalpy_seed, const FrozenInterphasePlan* conditioned_plan,
    std::span<const double> caloric_energy_target, std::span<double> temperature_resolution,
    std::span<qbmm_capillary_detail::PressureSeeds> capillary_seeds,
    const eqmom_native_detail::SourceBatch* eqmom_sources, std::size_t owned_cell, bool capture_inventory)
{
    if (!options.eqmom_families.empty())
        return recover_sectional(transported, advected_volumes, p0 + transported.mechanical_pressure, options,
            conditioned_plan, caloric_energy_target, temperature_resolution, eqmom_sources, owned_cell,
            capture_inventory);
    if (!conditioned_plan && qbmm_detail::active_capillarity(options))
        return recover_capillary(
            transported, advected_volumes, p0 + transported.mechanical_pressure, options, capillary_seeds);
    if (conditioned_plan)
        return recover_conditioned(transported, advected_volumes, p0 + transported.mechanical_pressure, options,
            *conditioned_plan, caloric_energy_target, temperature_resolution);
    return OrdinaryCaloricRecovery{transported, advected_volumes, p0, options, check_exact_enthalpy_seed}.recover();
}
} // namespace SimpleFluid::Reacting::low_mach_detail
