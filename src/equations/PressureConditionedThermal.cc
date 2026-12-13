/** @file PressureConditionedThermal.cc
 * @brief Frozen local interphase plans and constitutive pressure domains.
 */
#include "equations/details/PressureConditionedThermalReplay.hh"
#include "utils/Require.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string_view>
#include <utility>

namespace SimpleFluid::Reacting
{
namespace conditioned_thermal_detail
{
double narrow(double value)
{
    require(std::isfinite(value), "Thermal quantity is not representable.");
    return value;
}

const FrozenCapillaryFamily* capillary_family(const FrozenInterphasePlan& plan, size_t phase)
{
    if (!plan.capillary)
        return nullptr;
    const auto& entry = plan.capillary->families.at(phase);
    return entry && entry->law && !entry->law->identically_zero ? &*entry : nullptr;
}

void validate_capillary_layout(const FrozenInterphasePlan& plan, std::span<const PhaseThermalState> phases)
{
    if (!plan.capillary)
        return;
    require(plan.capillary->families.size() == phases.size(), "Frozen capillary family layout differs.");
    for (size_t a = 0; a < phases.size(); ++a)
        if (const auto& family = plan.capillary->families[a])
            require(family->schema && family->law && phases[a].thermodynamics->kind() == EOSKind::Gas &&
                        family->schema->catalog().fingerprint() == phases[a].thermodynamics->catalog().fingerprint(),
                "Frozen capillary binding requires a gas EOS and the same species catalog.");
}

void endpoint_matches(double applied, double raw)
{
    Acc residual;
    residual.add(applied);
    residual.add(-raw);
    const auto bound = 64 * std::numeric_limits<double>::epsilon() * (std::abs(applied) + std::abs(raw));
    require(applied >= 0 && raw >= 0 && (applied == 0) == (raw == 0) && std::abs(residual.value()) <= bound,
        "Applied thermal material endpoint differs from frozen finite events.");
}

MaterialPackets material_packets(const FrozenMaterialSourceTail& tail)
{
    return {tail.paired_amounts, tail.reservoirs};
}

MaterialPackets material_packets(const FrozenMaterialSourceTail::Substep& step)
{
    return {step.paired_amounts, step.reservoirs};
}

void ThermalMaterialStocks::add(Acc& stock, double value)
{
    require(std::isfinite(value), "Nonfinite raw thermal operand.");
    stock.add(value);
    require(std::isfinite(stock.value()), "Raw thermal accumulator overflow.");
}

ThermalMaterialStocks::ThermalMaterialStocks(const SpeciesCatalog& schema, const FrozenInterphasePlan& plan)
    : catalog(schema), amounts(plan.pre_moles.size())
{
    const auto& before = plan.pre_moles;
    const auto& raw = plan.raw_pre_moles;
    require(raw.empty() || raw.size() == before.size(), "Raw thermal predecessor phase layout differs.");
    for (size_t p = 0; p < before.size(); ++p)
    {
        require(before[p].size() == catalog.species().size(), "Material donor species layout differs.");
        require(raw.empty() || raw[p].size() == before[p].size(), "Raw thermal predecessor species layout differs.");
        amounts[p].resize(before[p].size());
        for (size_t s = 0; s < before[p].size(); ++s)
        {
            require(std::isfinite(before[p][s]) && before[p][s] >= 0, "Invalid material predecessor stock.");
            if (raw.empty())
                add(amounts[p][s], before[p][s]);
            else
            {
                amounts[p][s].add_storage(raw[p][s][0]);
                amounts[p][s].add_storage(raw[p][s][1]);
                const auto value = amounts[p][s].value();
                require(value >= 0 && narrow(value) == before[p][s],
                    "Raw thermal predecessor does not project to its actual represented phase.");
            }
        }
    }
}

std::vector<std::vector<double>> ThermalMaterialStocks::project() const
{
    std::vector<std::vector<double>> result(amounts.size());
    for (size_t p = 0; p < amounts.size(); ++p)
    {
        result[p].resize(amounts[p].size());
        for (size_t s = 0; s < amounts[p].size(); ++s)
        {
            result[p][s] = narrow(amounts[p][s].value());
            require(result[p][s] >= amounts[p][s].lost, "Negative or unresolved interphase material endpoint.");
        }
    }
    return result;
}

std::vector<std::vector<double>> ThermalMaterialStocks::apply(
    const ConfiguredInterphaseStage* stage, std::span<const double> events, std::optional<MaterialPackets> packets)
{
    require(stage ? stage->kind == InterphaseStageKind::Material && stage->material.size() == events.size()
                  : events.empty(),
        "Material stage layout differs.");
    auto margins = amounts;
    auto next = amounts;
    const auto apply_pair = [&](const MaterialTransferSlot& slot, double amount)
    {
        require(std::isfinite(amount) && amount >= 0, "Material event amount must be finite nonnegative mol.");
        const auto s = catalog.index(slot.species);
        add(margins.at(slot.donor).at(s), -amount);
        add(next.at(slot.donor).at(s), -amount);
        add(next.at(slot.recipient).at(s), amount);
    };
    for (size_t i = 0; i < events.size(); ++i)
    {
        const auto& slot = stage->material[i];
        if (!packets)
            apply_pair(slot, events[i]);
        else
        {
            Acc total;
            require(i < packets->paired_amounts.size(), "Raw paired material slot layout differs.");
            for (double amount : packets->paired_amounts[i])
            {
                apply_pair(slot, amount);
                total.add(amount);
            }
            require(narrow(total.value()) == events[i], "Raw final material does not project to its slot amount.");
        }
    }
    if (packets)
        for (const auto& exchange : packets->reservoirs)
        {
            require(exchange.phase < amounts.size() && exchange.signed_moles.size() == catalog.species().size() &&
                        std::isfinite(exchange.energy),
                "Invalid frozen final reservoir layout or energy.");
            for (size_t s = 0; s < exchange.signed_moles.size(); ++s)
            {
                const double amount = exchange.signed_moles[s];
                if (amount < 0)
                    add(margins[exchange.phase][s], amount);
                add(next[exchange.phase][s], amount);
            }
        }
    for (const auto& phase : margins)
        for (const auto& stock : phase)
            require(stock.value() >= stock.lost,
                "Interphase gross outgoing events overdraw their actual predecessor donor.");
    amounts = std::move(next);
    return project();
}

void validate_tail_layout(const FrozenInterphasePlan& plan)
{
    const auto& tail = plan.material_tail;
    const auto& substeps = tail.substeps;
    if (tail.paired_stage)
    {
        require(!plan.amounts.empty() && *tail.paired_stage == plan.amounts.size() - 1 &&
                    plan.configuration->stages.back().kind == InterphaseStageKind::Material &&
                    (substeps.empty() ? tail.paired_amounts.size() == plan.amounts.back().size()
                                      : tail.paired_amounts.empty()),
            "Raw paired material requires a matching configured final material stage.");
    }
    else
        require(tail.paired_amounts.empty(), "Raw paired material is missing a configured final material stage.");
    if (!substeps.empty())
    {
        require(tail.reservoirs.empty(), "Sequential and simultaneous final material packets cannot be mixed.");
        const auto slots = tail.paired_stage ? plan.amounts.back().size() : 0;
        for (const auto& step : substeps)
            require(step.paired_amounts.size() == slots, "Raw QBMM thermal substep slot layout differs.");
    }
}

const ConfiguredInterphaseStage* paired_substep_stage(const FrozenInterphasePlan& plan)
{
    return plan.material_tail.paired_stage ? &plan.configuration->stages.back() : nullptr;
}
} // namespace conditioned_thermal_detail

namespace
{
using conditioned_thermal_detail::Acc;
using conditioned_thermal_detail::endpoint_matches;
using conditioned_thermal_detail::material_packets;
using conditioned_thermal_detail::narrow;
using conditioned_thermal_detail::paired_substep_stage;
using conditioned_thermal_detail::ThermalMaterialStocks;
using conditioned_thermal_detail::validate_tail_layout;

void valid_bounds(const ThermodynamicBounds& b)
{
    require(std::isfinite(b.minimum_temperature) && std::isfinite(b.maximum_temperature) &&
                std::isfinite(b.minimum_pressure) && std::isfinite(b.maximum_pressure) && b.minimum_temperature > 0 &&
                b.minimum_temperature < b.maximum_temperature && b.minimum_pressure > 0 &&
                b.minimum_pressure < b.maximum_pressure,
        "Invalid supplied thermal law bounds.");
}

void prepare_substep_amounts(FrozenInterphasePlan& plan)
{
    auto& tail = plan.material_tail;
    if (tail.substeps.empty())
        return;
    const auto slots = tail.paired_stage ? plan.amounts.back().size() : 0;
    std::vector<Acc> totals(slots);
    for (auto& step : tail.substeps)
    {
        step.amounts.resize(slots);
        for (size_t i = 0; i < slots; ++i)
        {
            Acc sum;
            for (double amount : step.paired_amounts[i])
            {
                sum.add(amount);
                totals[i].add(amount);
            }
            step.amounts[i] = narrow(sum.value());
        }
    }
    for (size_t i = 0; i < slots; ++i)
        require(narrow(totals[i].value()) == plan.amounts.back()[i],
            "Raw sequential material does not project to its integrated slot amount.");
}

size_t first_duplicate_stage(std::span<const ConfiguredInterphaseStage> stages)
{
    if (stages.size() <= 16)
    {
        for (size_t i = 1; i < stages.size(); ++i)
            for (size_t j = 0; j < i; ++j)
                if (stages[i].identity == stages[j].identity)
                    return i;
        return stages.size();
    }
    std::vector<std::pair<std::string_view, size_t>> ids;
    ids.reserve(stages.size());
    for (size_t i = 0; i < stages.size(); ++i)
        ids.emplace_back(stages[i].identity, i);
    std::sort(ids.begin(), ids.end());
    size_t duplicate = stages.size();
    for (size_t i = 1; i < ids.size(); ++i)
        if (ids[i].first == ids[i - 1].first)
            duplicate = std::min(duplicate, ids[i].second);
    return duplicate;
}
} // namespace
void validate_interphase_configuration(const InterphaseConfiguration& config, std::span<const PhaseThermalState> phases)
{
    require(!phases.empty() && !config.metadata.identity.empty() && config.metadata.revision > 0 &&
                config.phase_enthalpy.size() == phases.size(),
        "Invalid immutable interphase configuration.");
    require(phases.front().thermodynamics != nullptr, "Interphase configuration lacks an EOS.");
    const auto& catalog = phases.front().thermodynamics->catalog();
    require(config.metadata.schema_fingerprint == catalog.fingerprint(), "Interphase configuration schema differs.");
    for (size_t p = 0; p < phases.size(); ++p)
    {
        require(phases[p].thermodynamics && &phases[p].thermodynamics->catalog() == &catalog &&
                    phases[p].thermodynamics->energy_convention() == phases.front().thermodynamics->energy_convention(),
            "Interphase phases require one catalog and formation convention.");
        if (config.phase_enthalpy[p])
        {
            const auto& law = *config.phase_enthalpy[p];
            valid_bounds(law.bounds);
            require(!law.metadata.identity.empty() && law.metadata.revision > 0 &&
                        law.metadata.schema_fingerprint == catalog.fingerprint() && law.evaluate,
                "Invalid immutable partial-h law.");
        }
    }
    if (config.caloric_domain)
    {
        const auto& law = *config.caloric_domain;
        require(!law.metadata.identity.empty() && law.metadata.revision > 0 &&
                    law.metadata.schema_fingerprint == catalog.fingerprint() && law.evaluate,
            "Invalid whole-plan caloric domain provider metadata.");
    }
    const auto duplicate = first_duplicate_stage(config.stages);
    for (size_t i = 0; i < config.stages.size(); ++i)
    {
        const auto& stage = config.stages[i];
        require(!stage.identity.empty() && i != duplicate, "Interphase stage identities must be explicit and unique.");
        require(stage.kind == InterphaseStageKind::Heat || stage.kind == InterphaseStageKind::Material,
            "Unknown interphase stage kind.");
        if (stage.kind == InterphaseStageKind::Heat)
        {
            require(stage.material.empty() && !stage.heat.empty(), "Heat stage cannot alter material bindings.");
            for (const auto& slot : stage.heat)
                require(slot.first < phases.size() && slot.second < phases.size() && slot.first != slot.second,
                    "Invalid configured heat endpoints.");
        }
        else
        {
            require(stage.heat.empty() && !stage.material.empty(), "Material stage cannot alter heat bindings.");
            for (const auto& slot : stage.material)
            {
                (void) catalog.index(slot.species);
                require(slot.donor < phases.size() && slot.recipient < phases.size() && slot.donor != slot.recipient &&
                            config.phase_enthalpy[slot.donor],
                    "Material donor requires valid endpoints and a supplied partial-h law.");
            }
        }
    }
}
FrozenInterphasePlan compile_interphase_plan(std::shared_ptr<const InterphaseConfiguration> configuration,
    std::span<const PhaseThermalState> pre_phases, std::vector<std::vector<double>> amounts,
    std::vector<std::vector<long double>> raw_static_energy, std::vector<long double> raw_declared_energy)
{
    std::vector<std::vector<std::array<long double, 2>>> represented;
    represented.reserve(pre_phases.size());
    for (const auto& phase : pre_phases)
    {
        auto& parts = represented.emplace_back();
        for (double value : phase.moles)
            parts.push_back({value, 0});
    }
    return compile_interphase_plan(std::move(configuration), pre_phases, std::move(amounts),
        std::move(raw_static_energy), std::move(raw_declared_energy), represented);
}

FrozenInterphasePlan compile_interphase_plan(std::shared_ptr<const InterphaseConfiguration> configuration,
    std::span<const PhaseThermalState> pre_phases, std::vector<std::vector<double>> amounts,
    std::vector<std::vector<long double>> raw_static_energy, std::vector<long double> raw_declared_energy,
    std::span<const std::vector<std::array<long double, 2>>> predecessor_parts)
{
    return compile_interphase_plan(std::move(configuration), pre_phases, std::move(amounts),
        std::move(raw_static_energy), std::move(raw_declared_energy), predecessor_parts, {});
}

FrozenInterphasePlan compile_interphase_plan(std::shared_ptr<const InterphaseConfiguration> configuration,
    std::span<const PhaseThermalState> pre_phases, std::vector<std::vector<double>> amounts,
    std::vector<std::vector<long double>> raw_static_energy, std::vector<long double> raw_declared_energy,
    std::span<const std::vector<std::array<long double, 2>>> predecessor_parts, FrozenMaterialSourceTail material_tail)
{
    require(configuration != nullptr, "Missing immutable interphase configuration.");
    require(predecessor_parts.size() == pre_phases.size(), "Raw thermal predecessor requires every actual phase.");
    validate_interphase_configuration(*configuration, pre_phases);
    require(amounts.size() == configuration->stages.size() && raw_static_energy.size() == pre_phases.size(),
        "Interphase stage/energy layout differs.");
    FrozenInterphasePlan result;
    result.configuration = std::move(configuration);
    result.amounts = std::move(amounts);
    result.raw_static_energy = std::move(raw_static_energy);
    result.raw_declared_energy = std::move(raw_declared_energy);
    result.raw_pre_moles.assign(predecessor_parts.begin(), predecessor_parts.end());
    result.material_tail = std::move(material_tail);
    validate_tail_layout(result);
    prepare_substep_amounts(result);
    Acc allocated, declared;
    for (size_t p = 0; p < pre_phases.size(); ++p)
    {
        result.pre_moles.push_back(pre_phases[p].moles);
        for (auto e : result.raw_static_energy[p])
            allocated.add_storage(e);
    }
    for (auto e : result.raw_declared_energy)
        declared.add_storage(e);
    Acc mismatch;
    mismatch.append(allocated);
    mismatch.append(declared, -1);
    require(std::abs(mismatch.value()) <=
                64 * std::numeric_limits<double>::epsilon() * (allocated.magnitude + declared.magnitude),
        "Raw allocated static energy differs from its declared physical channels.");
    ThermalMaterialStocks stocks(pre_phases.front().thermodynamics->catalog(), result);
    result.final_moles = stocks.project();
    const auto& tail = result.material_tail;
    for (size_t j = 0; j < result.amounts.size(); ++j)
    {
        const auto& stage = result.configuration->stages[j];
        if (stage.kind == InterphaseStageKind::Material)
        {
            if (tail.paired_stage == j && !tail.substeps.empty())
                continue;
            result.final_moles = stocks.apply(&stage, result.amounts[j],
                tail.paired_stage == j ? std::optional{material_packets(tail)} : std::nullopt);
        }
        else
        {
            require(result.amounts[j].size() == stage.heat.size(), "Configured heat amount layout differs.");
            for (double q : result.amounts[j])
                require(std::isfinite(q), "Nonfinite supplied integrated interphase heat.");
        }
    }
    if (!tail.paired_stage && !tail.reservoirs.empty())
        result.final_moles = stocks.apply(nullptr, {}, material_packets(tail));
    for (const auto& step : tail.substeps)
        result.final_moles = stocks.apply(paired_substep_stage(result), step.amounts, material_packets(step));
    return result;
}

PressureConditionedThermalEvaluation evaluate_pressure_conditioned_thermal(const FrozenInterphasePlan& plan,
    std::span<const PhaseThermalState> final_templates, std::span<const double> advected_energy,
    std::span<const double> advected_volumes, double pressure, PhaseThermalMode mode,
    ThermalEvaluationControls controls)
{
    return conditioned_thermal_detail::evaluate_with_resolution(
        plan, final_templates, advected_energy, advected_volumes, pressure, mode, controls, {});
}

CaloricPressureInterval conditioned_thermal_detail::pressure_bounds_with_frozen_phases(const FrozenInterphasePlan& plan,
    std::span<const PhaseThermalState> phases, std::span<const std::optional<ThermodynamicBounds>> frozen_bounds)
{
    require(plan.configuration != nullptr, "Missing frozen pressure-domain plan.");
    validate_interphase_configuration(*plan.configuration, phases);
    require(plan.amounts.size() == plan.configuration->stages.size(), "Conditioned pressure stage layout differs.");
    validate_tail_layout(plan);
    validate_capillary_layout(plan, phases);
    require(frozen_bounds.empty() || frozen_bounds.size() == phases.size(),
        "Conditioned frozen pressure bounds must follow the physical phase layout.");
    CaloricPressureInterval result{0, std::numeric_limits<double>::infinity()};
    const auto& catalog = phases.front().thermodynamics->catalog();
    ThermalMaterialStocks stocks(catalog, plan);
    auto moles = stocks.project();
    auto include_phases = [&]()
    {
        for (size_t a = 0; a < phases.size(); ++a)
            if (std::any_of(moles[a].begin(), moles[a].end(), [](double n) { return n > 0; }))
            {
                const bool frozen = !frozen_bounds.empty() && frozen_bounds[a].has_value();
                const auto& b = frozen ? *frozen_bounds[a] : phases[a].thermodynamics->bounds();
                if (!capillary_family(plan, a))
                    result.lower = std::max(result.lower, b.minimum_pressure);
                result.upper = std::min(result.upper, b.maximum_pressure);
            }
    };
    include_phases();
    const auto& tail = plan.material_tail;
    const auto include_donors = [&](const ConfiguredInterphaseStage& stage, std::span<const double> amounts)
    {
        require(amounts.size() == stage.material.size(), "Frozen pressure-domain material layout differs.");
        for (size_t i = 0; i < stage.material.size(); ++i)
            if (amounts[i] > 0)
            {
                const auto donor = stage.material[i].donor;
                const auto& b = plan.configuration->phase_enthalpy[donor]->bounds;
                if (!capillary_family(plan, donor))
                    result.lower = std::max(result.lower, b.minimum_pressure);
                result.upper = std::min(result.upper, b.maximum_pressure);
            }
    };
    for (size_t j = 0; j < plan.amounts.size(); ++j)
    {
        const auto& stage = plan.configuration->stages[j];
        if (stage.kind == InterphaseStageKind::Material)
        {
            if (tail.paired_stage == j && !tail.substeps.empty())
                continue;
            include_donors(stage, plan.amounts[j]);
            moles = stocks.apply(
                &stage, plan.amounts[j], tail.paired_stage == j ? std::optional{material_packets(tail)} : std::nullopt);
        }
        include_phases();
    }
    if (!tail.paired_stage && !tail.reservoirs.empty())
    {
        moles = stocks.apply(nullptr, {}, material_packets(tail));
        include_phases();
    }
    const auto* stage = paired_substep_stage(plan);
    for (const auto& step : tail.substeps)
    {
        if (stage)
            include_donors(*stage, step.amounts);
        moles = stocks.apply(stage, step.amounts, material_packets(step));
        include_phases();
    }
    require(std::isfinite(result.lower) && std::isfinite(result.upper) && result.lower <= result.upper,
        "Occupied thermal anchors/laws have no common pressure domain.");
    return result;
}

CaloricPressureInterval interphase_pressure_bounds(
    const FrozenInterphasePlan& plan, std::span<const PhaseThermalState> phases)
{
    return conditioned_thermal_detail::pressure_bounds_with_frozen_phases(plan, phases, {});
}
} // namespace SimpleFluid::Reacting
