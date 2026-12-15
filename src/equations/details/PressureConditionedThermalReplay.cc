/** @file PressureConditionedThermalReplay.cc
 * @brief Ordered thermal replay, heat reservation and final energy and volume certification.
 */
#include "equations/details/PressureConditionedThermalReplay.hh"
#include "utils/Require.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

namespace SimpleFluid::Reacting::conditioned_thermal_detail
{
namespace
{
namespace binary64 = SimpleFluid::detail::binary64;
using ScalarSum = SimpleFluid::detail::CompensatedSum<double>;

const SpeciesCatalog& validate_inputs(const FrozenInterphasePlan& plan,
    std::span<const PhaseThermalState> final_templates, std::span<const double> advected_energy,
    std::span<const double> advected_volumes, double pressure, PhaseThermalMode mode,
    ThermalEvaluationControls controls, std::span<const double> temperature_resolution,
    std::span<const EqmomEquilibriumPhaseClosure> frozen_phases)
{
    const auto np = final_templates.size();
    require(plan.configuration != nullptr, "Missing frozen thermal plan.");
    validate_interphase_configuration(*plan.configuration, final_templates);
    require(temperature_resolution.empty() || temperature_resolution.size() == np,
        "Conditioned thermal resolution must follow the physical phase layout.");
    require(frozen_phases.empty() || frozen_phases.size() == np,
        "Conditioned frozen closures must follow the physical phase layout.");
    const auto& catalog = final_templates.front().thermodynamics->catalog();
    require(advected_energy.size() == np && advected_volumes.size() == np && plan.pre_moles.size() == np &&
                plan.final_moles.size() == np && plan.raw_static_energy.size() == np &&
                plan.amounts.size() == plan.configuration->stages.size(),
        "Conditioned thermal owned-cell phase layout differs.");
    validate_tail_layout(plan);
    validate_capillary_layout(plan, final_templates);
    require(mode == PhaseThermalMode::Equilibrium || mode == PhaseThermalMode::SeparatePhaseTemperatures,
        "Invalid thermal mode.");
    require(std::isfinite(pressure) && pressure > 0 && std::isfinite(controls.physical_relative_tolerance) &&
                controls.physical_relative_tolerance > 0 && std::isfinite(controls.caloric_relative_tolerance) &&
                controls.caloric_relative_tolerance > 0,
        "Invalid conditioned thermal pressure/accuracy controls.");
    return catalog;
}

PressureConditionedThermalEvaluation make_evaluation(
    std::span<const PhaseThermalState> final_templates, double pressure)
{
    const auto np = final_templates.size();
    PressureConditionedThermalEvaluation result;
    result.absolute_pressure = pressure;
    result.phases.assign(final_templates.begin(), final_templates.end());
    result.volumes.resize(np);
    result.applied_phase_energy.resize(np);
    result.raw_applied_phase_energy.resize(np);
    result.raw_material_enthalpy.resize(np);
    result.raw_conductive_heat.resize(np);
    result.raw_equilibrium_redistribution.resize(np);
    result.viscosities.resize(np);
    result.caloric_scales.resize(np);
    return result;
}
} // namespace

double narrow_bound(double value)
{
    require(std::isfinite(value) && value >= 0, "Invalid numerical thermal error bound.");
    const double upper = value == 0. ? 0. : std::nextafter(value, std::numeric_limits<double>::infinity());
    require(std::isfinite(upper), "Thermal error bound is not representable.");
    return upper;
}

ThermalReplay::ThermalReplay(const FrozenInterphasePlan& plan, std::span<const PhaseThermalState> final_templates,
    std::span<const double> advected_energy, std::span<const double> advected_volumes, double pressure,
    PhaseThermalMode mode, ThermalEvaluationControls controls, std::span<double> temperature_resolution,
    std::span<const EqmomEquilibriumPhaseClosure> frozen_phases)
    : plan(plan), final_templates(final_templates), advected_energy(advected_energy),
      advected_volumes(advected_volumes), pressure(pressure), mode(mode), controls(controls),
      temperature_resolution(temperature_resolution), frozen_phases(frozen_phases), np(final_templates.size()),
      catalog(validate_inputs(plan, final_templates, advected_energy, advected_volumes, pressure, mode, controls,
          temperature_resolution, frozen_phases)),
      result(make_evaluation(final_templates, pressure)), sources(np), targets(np), material(np), heat(np),
      equilibrium(np), empty_roundoff(np), target_derivative(np), last_caloric(np), temperature_derivative(np),
      stocks(catalog, plan), moles(stocks.project())
{
    capillary.reserve(np);
    for (size_t a = 0; a < np; ++a)
        capillary.emplace_back(capillary_family(plan, a));
    capillary_enabled = std::ranges::any_of(capillary, [](const auto& anchor) { return anchor.binding; }) ||
                        std::ranges::any_of(frozen_phases, [](const auto& phase) { return bool(phase.evaluate); });
    prepare_predecessor_energy();
    prepared.resize(np);
    points.resize(np);
    trial_points.resize(np);
    capillary_points.resize(capillary_enabled ? np : 0);
    trial_capillary.resize(capillary_enabled ? np : 0);
    occupied.resize(np);
    external_depletion.resize(np);
}

void ThermalReplay::prepare_predecessor_energy()
{
    for (size_t a = 0; a < np; ++a)
    {
        require(std::isfinite(advected_energy[a]) && std::isfinite(advected_volumes[a]) && advected_volumes[a] >= 0,
            "Invalid actual advected energy/work volume.");
        require(
            final_templates[a].moles.size() == plan.final_moles[a].size(), "Final thermal material layout differs.");
        for (size_t i = 0; i < plan.final_moles[a].size(); ++i)
            endpoint_matches(final_templates[a].moles[i], plan.final_moles[a][i]);
        if (frozen(a))
            require(!capillary[a].binding && plan.pre_moles[a] == plan.final_moles[a],
                "An ordered conditioned stage cannot replace a frozen sectional EQMOM population.");
        if (std::none_of(plan.pre_moles[a].begin(), plan.pre_moles[a].end(), [](double n) { return n > 0; }) &&
            advected_volumes[a] != 0)
            throw std::invalid_argument("Upstream depleted phase has unowned pressure-dependent volume work; a "
                                        "chemistry/face thermal trace is required.");
        targets[a].add(advected_energy[a]);
        targets[a].add_product(pressure, advected_volumes[a]);
        result.pressure_operands += binary64::product({pressure, advected_volumes[a]});
        for (auto value : plan.raw_static_energy[a])
            sources[a].add_storage(value);
        targets[a].append(sources[a]);
        target_derivative[a].add(advected_volumes[a]);
    }
}

PressureConditionedThermalEvaluation ThermalReplay::evaluate()
{
    recover();
    // A frozen sectional closure also uses the per-phase caloric and
    // redistribution ledger, including with zero surface tension.
    capillary_redistribution.resize(capillary_enabled ? np : 0);
    replay_stages();
    certify();
    return std::move(result);
}

void ThermalReplay::replay_stages()
{
    const auto& material_tail = plan.material_tail;
    const auto detached_capillary_step = [&](const FrozenCapillaryStep& step)
    { return step.stage == plan.amounts.size() && !step.substep; };
    const bool detached_tail =
        !material_tail.paired_stage &&
        (!material_tail.reservoirs.empty() ||
            (plan.capillary && std::ranges::any_of(plan.capillary->steps, detached_capillary_step)));
    for (size_t j = 0; j < plan.amounts.size(); ++j)
    {
        if (material_tail.paired_stage == j && !material_tail.substeps.empty())
            continue;
        const auto& stage = plan.configuration->stages[j];
        const auto& amounts = plan.amounts[j];
        if (stage.kind == InterphaseStageKind::Heat)
            apply_heat(stage, amounts);
        else
            apply_material(j, &stage, amounts,
                material_tail.paired_stage == j ? std::optional{material_packets(material_tail)} : std::nullopt,
                std::nullopt);
        if (j + 1 == plan.amounts.size() && !detached_tail && material_tail.substeps.empty())
            project_final_moles();
        recover();
        audit_products();
    }
    if (detached_tail)
    {
        apply_material(plan.amounts.size(), nullptr, {}, material_packets(material_tail), std::nullopt);
        project_final_moles();
        recover();
        audit_products();
    }
    for (size_t i = 0; i < material_tail.substeps.size(); ++i)
    {
        const auto& step = material_tail.substeps[i];
        apply_material(material_tail.paired_stage.value_or(plan.amounts.size()), paired_substep_stage(plan),
            step.amounts, material_packets(step), i);
        if (i + 1 == material_tail.substeps.size())
            project_final_moles();
        recover();
        audit_products();
    }
    require(!plan.capillary || next_capillary_step == plan.capillary->steps.size(),
        "Frozen capillary steps do not follow the material anchor chronology.");
}

void ThermalReplay::project_final_moles()
{
    // Use the exact applied source-packet projection after independently checking its raw endpoint.
    for (size_t a = 0; a < np; ++a)
        moles[a] = final_templates[a].moles;
}

Point ThermalReplay::heat_boundary(size_t a, double temperature, CapillarySample& scratch)
{
    if (!capillary_phase(a))
        return sample_phase(a, temperature, scratch);
    Point best = points[a];
    double feasible = result.phases[a].temperature, unknown = temperature;
    for (;;)
    {
        try
        {
            const auto trial = sample_phase(a, temperature, scratch);
            if (temperature == unknown)
                return trial;
            best = trial;
            feasible = temperature;
        }
        catch (const ThermalCaloricRangeError&)
        {
            unknown = temperature;
        }
        temperature = std::midpoint(feasible, unknown);
        if (temperature == feasible || temperature == unknown)
            return best;
    }
}

void ThermalReplay::apply_heat(const ConfiguredInterphaseStage& stage, std::span<const double> amounts)
{
    require(amounts.size() == stage.heat.size(), "Frozen heat slots changed.");
    // Gross outgoing sensible heat reserves actual bounded predecessor capacity; incoming heat
    // cannot finance it. This is invariant to additive caloric references, including negative U.
    std::vector<Acc> heat_margin(np), heat_headroom(np);
    std::vector<int> heat_active(np, 0);
    for (size_t i = 0; i < amounts.size(); ++i)
    {
        const double q = amounts[i];
        require(std::isfinite(q), "Nonfinite frozen interphase heat.");
        if (q == 0)
            continue;
        const auto& slot = stage.heat[i];
        const size_t donor = q > 0 ? slot.first : slot.second, receiver = q > 0 ? slot.second : slot.first;
        for (const size_t a : {donor, receiver})
            if (!heat_active[a])
            {
                require(occupied[a], "Heat reservation needs an actual occupied predecessor phase.");
                const auto [lo, hi] = temperature_bounds(a);
                CapillarySample scratch;
                const auto lower = heat_boundary(a, lo, scratch), upper = heat_boundary(a, hi, scratch);
                heat_margin[a].append(points[a].H);
                heat_margin[a].append(lower.H, -1.);
                heat_headroom[a].append(upper.H);
                heat_headroom[a].append(points[a].H, -1.);
                heat_active[a] = 1;
            }
        heat_margin[donor].add(-std::abs(q));
        heat_headroom[receiver].add(-std::abs(q));
    }
    for (size_t a = 0; a < np; ++a)
        if (heat_active[a] &&
            (heat_margin[a].value() < heat_margin[a].lost || heat_headroom[a].value() < heat_headroom[a].lost))
            throw ThermalCaloricRangeError(
                "Joint interphase heat lies outside bounded donor/receiver caloric capacity.");
    for (size_t i = 0; i < amounts.size(); ++i)
    {
        const auto& slot = stage.heat[i];
        const double q = amounts[i];
        require(std::isfinite(q), "Nonfinite frozen interphase heat.");
        if (q == 0)
            continue;
        require(occupied[slot.first] && occupied[slot.second],
            "Heat exchange needs both actual occupied predecessor phases; no absent phase temperature is "
            "invented.");
        targets[slot.first].add(-q);
        targets[slot.second].add(q);
        sources[slot.first].add(-q);
        sources[slot.second].add(q);
        heat[slot.first].add(-q);
        heat[slot.second].add(q);
    }
}

void ThermalReplay::certify()
{
    const auto& material_tail = plan.material_tail;
    Acc energy_error, total_roundoff, operand_bound, caloric, work, work_magnitude, pressure_operands;
    Acc applied_total, declared_total, material_pair, heat_pair, equilibrium_pair;
    Acc raw_roundoff, volume_derivative;
    Acc redistribution_pair;
    ScalarSum capillary_volumes;
    if (capillary_enabled)
        result.raw_capillary_redistribution.resize(np);
    for (auto e : plan.raw_declared_energy)
        declared_total.add_storage(e);
    for (const auto& exchange : material_tail.reservoirs)
        declared_total.add(exchange.energy);
    for (const auto& step : material_tail.substeps)
        for (const auto& exchange : step.reservoirs)
            declared_total.add(exchange.energy);
    for (size_t a = 0; a < np; ++a)
    {
        result.volumes[a] = narrow(points[a].V.value());
        result.total_volume += result.volumes[a];
        result.viscosities[a] = points[a].viscosity;
        result.caloric_scales[a] = narrow(points[a].caloric);
        if (capillary_enabled)
        {
            capillary_volumes += result.volumes[a];
            result.raw_capillary_redistribution[a] = narrow(capillary_redistribution[a].value());
            redistribution_pair.append(capillary_redistribution[a]);
        }
        volume_derivative.add(points[a].Vp);
        volume_derivative.add_product(points[a].Vt, temperature_derivative[a]);
        result.applied_phase_energy[a] = narrow(sources[a].value());
        result.raw_applied_phase_energy[a] = {sources[a].high, sources[a].low};
        raw_roundoff.add(sources[a].error_bound());
        applied_total.append(sources[a]);
        material_pair.append(material[a]);
        heat_pair.append(heat[a]);
        equilibrium_pair.append(equilibrium[a]);
        result.raw_material_enthalpy[a] = material[a].value();
        result.raw_conductive_heat[a] = heat[a].value();
        result.raw_equilibrium_redistribution[a] = equilibrium[a].value();
        Acc volume_change = points[a].V, phase_work;
        volume_change.add(-advected_volumes[a]);
        phase_work.add_scaled(volume_change, -pressure);
        work.append(phase_work);
        const double w = phase_work.value();
        work_magnitude.add(std::abs(w));
        pressure_operands.add_product(pressure, result.volumes[a]);
        caloric.add(points[a].caloric);
        energy_error.add(result.phases[a].internal_energy);
        energy_error.add(-advected_energy[a]);
        energy_error.append(sources[a], -1);
        energy_error.append(phase_work, -1.);
        energy_error.append(empty_roundoff[a], -1);
        total_roundoff.append(empty_roundoff[a]);
        operand_bound.add(
            sources[a].error_bound() + 32 * std::numeric_limits<double>::epsilon() *
                                           (std::abs(result.phases[a].internal_energy) + std::abs(advected_energy[a]) +
                                               std::abs(sources[a].value()) + std::abs(w)));
    }
    if (capillary_enabled)
        result.total_volume = capillary_volumes.value();
    const double physical_budget = controls.physical_relative_tolerance * (caloric.value() + work_magnitude.value());
    Acc declared_error;
    declared_error.append(applied_total);
    declared_error.append(declared_total, -1);
    require(std::abs(material_pair.value()) <= material_pair.error_bound() &&
                std::abs(heat_pair.value()) <= heat_pair.error_bound() &&
                std::abs(redistribution_pair.value()) <= redistribution_pair.error_bound(),
        "Interphase material enthalpy/heat/capillary ledger is not paired conservative.");
    require(std::abs(equilibrium_pair.value()) <= physical_budget + operand_bound.value() &&
                std::abs(declared_error.value()) <= physical_budget + operand_bound.value(),
        "Conditioned equilibrium allocation changed declared physical energy.");
    require(operand_bound.value() <= .25 * physical_budget,
        "Conditioned thermal reference cannot resolve requested physical energy accuracy.");
    require(
        std::abs(energy_error.value()) <=
            controls.physical_relative_tolerance * (caloric.value() + work_magnitude.value()) + operand_bound.value(),
        "Conditioned phase thermal/work budget failed.");
    result.volume_pressure_derivative = narrow(volume_derivative.value());
    require(std::isfinite(result.volume_pressure_derivative), "Invalid full conditioned volume-pressure tangent.");
    result.pressure_work = narrow(work.value());
    result.work_magnitude = narrow(work_magnitude.value());
    result.pressure_operands += narrow(pressure_operands.value());
    result.caloric_scale = narrow(caloric.value());
    result.empty_phase_energy_roundoff = narrow(total_roundoff.value());
    result.energy_operand_roundoff_bound = narrow_bound(operand_bound.value());
    result.raw_channel_roundoff_bound = narrow(raw_roundoff.value());
}

PressureConditionedThermalEvaluation evaluate_with_resolution(const FrozenInterphasePlan& plan,
    std::span<const PhaseThermalState> final_templates, std::span<const double> advected_energy,
    std::span<const double> advected_volumes, double pressure, PhaseThermalMode mode,
    ThermalEvaluationControls controls, std::span<double> temperature_resolution,
    std::span<const EqmomEquilibriumPhaseClosure> frozen_phases)
{
    ThermalReplay replay(plan, final_templates, advected_energy, advected_volumes, pressure, mode, controls,
        temperature_resolution, frozen_phases);
    return replay.evaluate();
}
} // namespace SimpleFluid::Reacting::conditioned_thermal_detail
