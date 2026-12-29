/** @file LowMachEqmomNativeThermal.cc
 * @brief Pressure-conditioned equilibrium and thermal replay for native sectional stocks.
 */
#include "solvers/details/LowMachEqmomNativeThermal.hh"

#include "MoM/EqmomThermalReplay.hh"
#include "MoM/details/EqmomCaloricRangeError.hh"
#include "MoM/details/QbmmCapillaryGasSamples.hh"
#include "materials/PartialMolarEnthalpy.hh"
#include "solvers/details/LowMachEqmomNativeSources.hh"
#include "solvers/details/LowMachEqmomState.hh"
#include "solvers/details/LowMachMixtureSolverInternal.hh"
#include "solvers/details/LowMachQbmmCapillaryRecovery.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "utils/details/FloatingPointMode.hh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace SimpleFluid::Reacting::eqmom_native_detail
{
namespace
{
using Solver = LowMachMixtureSolver;
using low_mach_detail::check;
using low_mach_detail::NativeSum;

const EqmomPopulationSchema* family(const Solver::Options& options, std::size_t index)
{
    return options.eqmom_families.empty() ? nullptr : options.eqmom_families[index].get();
}

const SurfaceTensionLaw& tension(const Solver::Options& options, std::size_t index)
{
    if (!options.eqmom_surface_tension_laws.empty() && options.eqmom_surface_tension_laws[index])
        return *options.eqmom_surface_tension_laws[index];
    static const auto zero = make_constant_surface_tension_law(
        0., "native-eqmom-zero", 1, std::numeric_limits<double>::min(), std::numeric_limits<double>::max());
    return zero;
}

EqmomCapillaryDomainPolicy thermal_domain(const Solver::Options& options, const SurfaceTensionLaw& law)
{
    // A flat interface uses the same gas EOS pressure for the entire family, including its tail.
    return law.identically_zero ? EqmomCapillaryDomainPolicy{true, true} : options.eqmom_model.capillary_domain;
}

struct StockView
{
    const SourceStock* value = nullptr;
    int canonical_rule_rounding = -1;
};

struct OwnedStock
{
    SourceStock value;
    int canonical_rule_rounding;
    [[nodiscard]] StockView view() const { return {&value, canonical_rule_rounding}; }
};

OwnedStock make_stock(const EqmomPopulationSchema& schema, const Solver::CellState& cell, std::size_t index)
{
    check(cell.phase_numbers.at(index).has_value() && cell.eqmom_shape.at(index).has_value(),
        "Native EQMOM thermal recovery requires a count and compact shape for every bound phase.");
    const auto& phase = cell.phases[index];
    SourceStock stock{{*cell.phase_numbers[index], *cell.eqmom_shape[index]}, phase.moles, {}, {}};
    stock.moments = eqmom_unpack_moments(schema, stock.population.number, stock.moles, stock.population.shape);
    (void) eqmom_transport_detail::certify_eqmom_mass(schema, stock.moles, stock.moments.moments);
    const int rounding = detail::floating_point_mode();
    const auto inversion = invert_eqmom_moments(schema, stock.moments);
    stock.quadrature = build_eqmom_quadrature(schema, stock.moments, inversion);
    return {std::move(stock), rounding};
}

EqmomFrozenThermalStock frozen(const SourceStock& stock)
{
    return {stock.population.number, stock.moles, stock.moments, stock.quadrature};
}

EqmomCapillaryFamilyState sample_family(const Solver::CellState& cell, const Solver::Options& options,
    std::size_t index, StockView stock, double temperature, double pressure)
{
    const auto& law = tension(options, index);
    return eqmom_thermal_detail::sample_eqmom_capillary_family(*family(options, index), frozen(*stock.value),
        *cell.phases[index].thermodynamics, law, temperature, pressure,
        law.identically_zero ? QbmmCapillaryBranchOptions{} : options.eqmom_model.capillary_branch,
        thermal_domain(options, law), options.qbmm_capillary_energy_basis, stock.canonical_rule_rounding);
}

EqmomEquilibriumPhaseSample make_phase_sample(const EqmomCapillaryFamilyState& physical)
{
    NativeSum viscosity;
    for (const auto& point : physical.points)
    {
        const auto& node = point.node;
        viscosity += ((node.count * node.volume_m3) / physical.total_volume_m3) * node.point.dynamic_viscosity;
    }
    return {physical.total_volume_m3, physical.total_internal_energy_J, physical.dtotal_volume_dp_l,
        physical.dtotal_volume_dT, physical.dtotal_internal_energy_dp_l, physical.dtotal_internal_energy_dT,
        viscosity.value()};
}

PhaseCaloricState phase_caloric(const EqmomEquilibriumPhaseSample& physical, double temperature, double pressure)
{
    return {physical.volume_m3, physical.internal_energy_J, physical.dynamic_viscosity,
        std::abs(temperature * physical.dinternal_energy_dT),
        std::fma(pressure, physical.dvolume_dT, physical.dinternal_energy_dT)};
}

EqmomEquilibriumPhaseSample sample_discrete_family(const Solver::CellState& cell, const Solver::Options& options,
    std::size_t index, double temperature, double pressure)
{
    try
    {
        auto data = qbmm_capillary_detail::phase_data(cell, options, index, pressure, {});
        const auto sample = qbmm_capillary_detail::sample_phase(cell, options, index, pressure, temperature, data);
        return {sample.volume, sample.energy, sample.volume_p, sample.volume_T, sample.energy_p, sample.energy_T,
            sample.viscosity};
    }
    catch (const qbmm_capillary_detail::RecoveryRangeError& error)
    {
        throw EqmomCaloricRangeError(error.what());
    }
}

struct OtherPhases
{
    std::vector<std::size_t> indices;
    std::vector<PhaseThermalState> phases;
    std::vector<EqmomEquilibriumPhaseClosure> closures;

    OtherPhases(const Solver::CellState& cell, const Solver::Options& options, std::span<const StockView> stocks,
        std::size_t primary)
    {
        for (std::size_t a = 0; a < cell.phases.size(); ++a)
        {
            if (a == primary)
                continue;
            const auto& phase = cell.phases[a];
            indices.push_back(a);
            phases.push_back({phase.thermodynamics, phase.moles});
            auto& closure = closures.emplace_back();
            if (const auto stock = stocks[a]; stock.value)
            {
                closure.bounds = pressure_temperature_bounds(options, phase, a);
                closure.evaluate = [&cell, &options, a, stock](double temperature, double pressure)
                { return make_phase_sample(sample_family(cell, options, a, stock, temperature, pressure)); };
            }
            else if (qbmm_detail::active_capillary_family(options, a))
            {
                closure.bounds = pressure_temperature_bounds(options, phase, a);
                closure.evaluate = [&cell, &options, a](double temperature, double pressure)
                { return sample_discrete_family(cell, options, a, temperature, pressure); };
            }
        }
    }
};

std::optional<double> temperature_seed(const Solver::CellState& cell)
{
    for (const auto& phase : cell.phases)
        if (phase.temperature > 0 && std::isfinite(phase.temperature))
            return phase.temperature;
    return std::nullopt;
}

void apply_equilibrium(Solver::CellState& cell, std::vector<double>& volumes, const OtherPhases& others,
    std::size_t primary, EqmomCapillaryEquilibriumState& equilibrium, const SourceStock& stock)
{
    for (std::size_t i = 0; i < others.indices.size(); ++i)
    {
        cell.phases[others.indices[i]] = std::move(equilibrium.phases[i]);
        volumes[others.indices[i]] = equilibrium.phase_volumes_m3[i];
    }
    auto& phase = cell.phases[primary];
    phase.moles = stock.moles;
    phase.internal_energy = equilibrium.family.total_internal_energy_J;
    phase.temperature = stock.population.number > 0 ? equilibrium.temperature_K : 0;
    volumes[primary] = equilibrium.family.total_volume_m3;
}

bool matched_stock(std::span<const double> first, std::span<const double> second)
{
    return std::ranges::equal(first, second, [](double a, double b)
        { return std::abs(a - b) <= 4096 * std::numeric_limits<double>::epsilon() * std::max(a, b); });
}

bool exact_final_stock(
    const EqmomPopulationSchema& schema, const Solver::CellState& cell, std::size_t index, const SourceStock& stock)
{
    const auto& number = cell.phase_numbers.at(index);
    const auto& shape = cell.eqmom_shape.at(index);
    const auto& moles = cell.phases[index].moles;
    const auto same_bits = [](double a, double b)
    { return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b); };
    if (!number || !shape || !same_bits(*number, stock.population.number) ||
        shape->omitted_count_segment != stock.population.shape.omitted_count_segment ||
        shape->omitted_mass_moment_segment != stock.population.shape.omitted_mass_moment_segment ||
        !std::ranges::equal(shape->extra_scalars, stock.population.shape.extra_scalars, same_bits) ||
        !std::ranges::equal(moles, stock.moles, same_bits))
        return false;

    // The constructive endpoint can carry moments formed before the final species publication.
    const auto moments = eqmom_unpack_moments(schema, *number, moles, *shape);
    if (!std::ranges::equal(moments.moments, stock.moments.moments, same_bits))
        return false;
    (void) eqmom_transport_detail::certify_eqmom_mass(schema, moles, moments.moments);
    return true;
}
} // namespace

ThermodynamicBounds pressure_temperature_bounds(
    const Solver::Options& options, const PhaseThermalState& phase, std::size_t index)
{
    auto bounds = phase.thermodynamics->bounds();
    if (family(options, index))
    {
        const auto& law = tension(options, index);
        bounds.minimum_temperature = std::max(bounds.minimum_temperature, law.minimum_temperature_K);
        bounds.maximum_temperature = std::min(bounds.maximum_temperature, law.maximum_temperature_K);
        if (!law.identically_zero)
        {
            bounds.minimum_pressure = std::numeric_limits<double>::min();
            if (const auto& branch = options.eqmom_model.capillary_branch.internal_pressure_interval)
                bounds.maximum_pressure = std::min(bounds.maximum_pressure, branch->upper);
        }
    }
    else if (qbmm_detail::active_capillary_family(options, index))
    {
        const auto& law = *options.qbmm_surface_tension_laws[index];
        bounds.minimum_temperature = std::max(bounds.minimum_temperature, law.minimum_temperature_K);
        bounds.maximum_temperature = std::min(bounds.maximum_temperature, law.maximum_temperature_K);
        if (!law.identically_zero)
            bounds.minimum_pressure = std::numeric_limits<double>::min();
    }
    return bounds;
}

PhaseCaloricState sample_phase_caloric(const Solver::CellState& cell, const Solver::Options& options, std::size_t index,
    double temperature, double pressure)
{
    if (const auto* schema = family(options, index))
    {
        const auto stock = make_stock(*schema, cell, index);
        return phase_caloric(
            make_phase_sample(sample_family(cell, options, index, stock.view(), temperature, pressure)), temperature,
            pressure);
    }
    auto data = qbmm_capillary_detail::phase_data(cell, options, index, pressure, {});
    const auto physical = qbmm_capillary_detail::sample_phase(cell, options, index, pressure, temperature, data);
    return {physical.volume, physical.energy, physical.viscosity, std::abs(temperature * physical.energy_T),
        physical.enthalpy_T};
}

PhaseCaloricState sample_accepted_phase(
    const Solver::CellState& cell, const Solver::Options& options, std::size_t index)
{
    const auto& phase = cell.phases[index];
    return sample_phase_caloric(cell, options, index, phase.temperature, phase.absolute_pressure);
}

PhaseThermalRecovery recover_initial(
    const Solver::CellState& cell, const Solver::Options& options, double control_volume)
{
    PhaseThermalRecovery result{cell.phases, std::vector<double>(cell.phases.size())};
    const auto seed = temperature_seed(cell);
    bool consistent = seed.has_value();
    if (consistent)
    {
        try
        {
            for (std::size_t a = 0; a < cell.phases.size(); ++a)
            {
                const auto& phase = cell.phases[a];
                if (low_mach_detail::phase_mass(phase) == 0)
                    continue;
                if (!(phase.temperature > 0 && std::isfinite(phase.temperature)))
                {
                    consistent = false;
                    continue;
                }
                const auto physical = sample_accepted_phase(cell, options, a);
                result.volumes[a] = physical.volume;
                result.total_volume += physical.volume;
                result.total_internal_energy += phase.internal_energy;
                const double roundoff = 64 * std::numeric_limits<double>::epsilon() *
                                        (std::abs(physical.energy) + std::abs(phase.internal_energy) +
                                            phase.absolute_pressure * physical.volume);
                check(roundoff <= 0.25 * options.conservation_relative_tolerance * physical.caloric_scale,
                    "Initial sectional EQMOM energy reference is too poorly conditioned for requested accuracy.");
                consistent = consistent && std::abs(physical.energy - phase.internal_energy) <= roundoff &&
                             std::abs(*seed - phase.temperature) <= 32 * std::numeric_limits<double>::epsilon() * *seed;
            }
        }
        catch (const EqmomCaloricRangeError&)
        {
            consistent = false;
        }
    }
    if (consistent &&
        std::abs(result.total_volume - control_volume) <= options.volume_relative_tolerance * control_volume)
        return result;

    const auto primary = static_cast<std::size_t>(
        std::ranges::find_if(options.eqmom_families, [](const auto& schema) { return bool(schema); }) -
        options.eqmom_families.begin());
    std::vector<std::optional<OwnedStock>> owned_stocks(cell.phases.size());
    std::vector<StockView> stocks(cell.phases.size());
    NativeSum energy;
    for (std::size_t a = 0; a < cell.phases.size(); ++a)
    {
        energy += cell.phases[a].internal_energy;
        if (const auto* schema = family(options, a))
            stocks[a] = owned_stocks[a].emplace(make_stock(*schema, cell, a)).view();
    }
    const OtherPhases others(cell, options, stocks, primary);
    const auto& stock = *stocks[primary].value;
    const auto& gas = cell.phases[primary];
    const auto& law = tension(options, primary);
    EqmomCapillaryEquilibriumInput input{*family(options, primary), stock.population.number, stock.moles, stock.moments,
        stock.quadrature, *gas.thermodynamics, law, others.phases, energy.value(), 0};
    if (!law.identically_zero)
        input.branch = options.eqmom_model.capillary_branch;
    input.domain = thermal_domain(options, law);
    input.basis = options.qbmm_capillary_energy_basis;
    input.temperature_seed_K = seed;
    auto recovered = eqmom_thermal_detail::solve_eqmom_capillary_equilibrium(
        input, gas.absolute_pressure, {others.closures, false, stocks[primary].canonical_rule_rounding});
    auto endpoint = cell;
    apply_equilibrium(endpoint, result.volumes, others, primary, recovered, stock);
    result.phases = std::move(endpoint.phases);
    result.total_volume = recovered.total_volume_m3;
    result.total_internal_energy = recovered.total_internal_energy_J;
    result.volume_pressure_susceptibility = -recovered.compressibility_m3_per_Pa;
    return result;
}

std::vector<EqmomEquilibriumPhaseClosure> conditioned_phase_closures(
    const Solver::CellState& cell, const Solver::Options& options, const SourceBatch* sources, std::size_t owned_cell)
{
    std::vector<EqmomEquilibriumPhaseClosure> closures(cell.phases.size());
    for (std::size_t a = 0; a < cell.phases.size(); ++a)
        if (const auto* schema = family(options, a))
        {
            auto stock =
                sources ? OwnedStock{sources->cells[owned_cell][a]->predecessor, -1} : make_stock(*schema, cell, a);
            closures[a] = {pressure_temperature_bounds(options, cell.phases[a], a),
                [&cell, &options, a, stock = std::move(stock)](double temperature, double pressure)
                { return make_phase_sample(sample_family(cell, options, a, stock.view(), temperature, pressure)); }};
        }
    return closures;
}

ThermalRecovery recover_work(const Solver::CellState& cell, const Solver::Options& options, const SourceBatch* sources,
    std::size_t owned_cell, std::span<const double> advected_volumes, double pressure,
    std::optional<double> conditioned_total_energy, std::span<double> temperature_resolution, bool capture_inventory)
{
    if (!(pressure > 0 && std::isfinite(pressure)))
        throw EqmomCaloricRangeError("Native sectional EQMOM needs positive carrier pressure.");
    ThermalRecovery result;
    result.cell = cell;
    const auto count = cell.phases.size();
    result.volumes.resize(count);
    result.viscosities.resize(count);
    result.caloric_scales.resize(count);
    result.replay_external_energy.resize(count);
    if (capture_inventory)
        result.gas_inventory.resize(count);
    int rounding = detail::floating_point_mode();
    // Each pressure probe owns source-free stocks and borrows the immutable receipt chain otherwise.
    std::vector<std::optional<OwnedStock>> owned_stocks(sources ? 0 : count);
    std::vector<StockView> stocks(count);
    std::size_t last_primary = count;
    EqmomEquilibriumPhaseSample final_sample{};
    EqmomCapillaryFamilyState final_family;
    NativeSum energy, work_volume, external_energy, external_tangent;
    for (std::size_t a = 0; a < count; ++a)
    {
        auto& phase = result.cell.phases[a];
        phase.absolute_pressure = pressure;
        energy += phase.internal_energy;
        work_volume += advected_volumes[a];
        if (sources)
            phase.moles = sources->pre_eqmom_moles[owned_cell][a];
        if (const auto* schema = family(options, a))
        {
            last_primary = a;
            if (sources)
                stocks[a] = {&sources->cells[owned_cell][a]->predecessor};
            else
                stocks[a] = owned_stocks[a].emplace(make_stock(*schema, cell, a)).view();
        }
    }

    check(temperature_resolution.empty() || temperature_resolution.size() == count,
        "Sectional Fourier resolution must follow the physical phase layout.");
    double radius = 0.;
    auto seed = temperature_seed(cell);
    for (std::size_t a = 0; a < count; ++a)
    {
        if (!stocks[a].value)
            continue;
        const auto* receipt = sources ? &*sources->cells[owned_cell][a] : nullptr;
        if (receipt)
        {
            const auto apply_predecessor = [&](std::size_t phase, const std::vector<double>& moles)
            {
                auto& stock = result.cell.phases[phase].moles;
                check(matched_stock(moles, stock),
                    "Native EQMOM frozen source stages do not form a chronological counterpart stock chain.");
                stock = moles;
            };
            apply_predecessor(sources->dissolved_phase, receipt->dissolved_predecessor_moles);
            if (sources->bulk_gas_phase)
                apply_predecessor(*sources->bulk_gas_phase, receipt->bulk_gas_predecessor_moles);
        }
        const auto& before = *stocks[a].value;
        const auto& after = receipt ? receipt->successor : before;
        const auto& phase = result.cell.phases[a];
        const auto& gas = *phase.thermodynamics;
        const auto& law = tension(options, a);
        const auto* schema = family(options, a);
        const PartialMolarEnthalpyLaw inactive{{"native-eqmom-no-material-transfer", 1, schema->catalog_fingerprint()},
            gas.bounds(), [](double, double, std::span<const double>) -> PartialMolarEnthalpyPoint
            { throw std::invalid_argument("Native EQMOM material replay requires supplied intrinsic enthalpy."); }};
        const auto& gas_enthalpy = sources && sources->gas_enthalpy[a] ? *sources->gas_enthalpy[a] : inactive;
        const OtherPhases others(result.cell, options, stocks, a);
        std::array<EqmomThermalCounterpartBinding, 2> counterparts{};
        std::size_t counterpart_count = 0;
        if (sources)
        {
            const auto bind = [&](EqmomPhaseExchange kind, std::size_t phase, const PartialMolarEnthalpyLaw* enthalpy)
            {
                const auto match = std::ranges::find(others.indices, phase);
                check(match != others.indices.end(), "Native EQMOM has no ordinary equilibrium phase counterpart.");
                counterparts[counterpart_count++] = {
                    kind, static_cast<std::size_t>(match - others.indices.begin()), enthalpy};
            };
            bind(EqmomPhaseExchange::Dissolved, sources->dissolved_phase, sources->dissolved_enthalpy.get());
            if (sources->bulk_gas_phase)
                bind(EqmomPhaseExchange::BulkGas, *sources->bulk_gas_phase, sources->bulk_gas_enthalpy.get());
        }
        EqmomThermalReplayConfig config{*schema, gas, law, gas_enthalpy};
        config.counterparts = std::span(counterparts).first(counterpart_count);
        if (sources)
            config.reservoirs = sources->reservoirs;
        if (!law.identically_zero)
            config.branch = options.eqmom_model.capillary_branch;
        config.domain = thermal_domain(options, law);
        config.basis = options.qbmm_capillary_energy_basis;
        EqmomCellThermalInput input{frozen(before), frozen(after), others.phases,
            receipt ? std::span(receipt->replay) : std::span<const std::shared_ptr<const EqmomSubstepReplayRecord>>{},
            conditioned_total_energy.value_or(energy.value()), work_volume.value(),
            [&](double, double) { return EqmomEnergySource{external_energy.value(), external_tangent.value(), 0}; }};
        auto evaluated = eqmom_thermal_detail::evaluate_eqmom_thermal_replay(config, input, pressure,
            {others.closures, seed, false, stocks[a].canonical_rule_rounding}, a == last_primary ? &rounding : nullptr);
        seed = evaluated.final.temperature_K;
        if (!temperature_resolution.empty())
        {
            // Only the final common-temperature root supplies the next Fourier guess.
            // Convert its measured defect and one rounding of each side of the
            // extensive energy balance to kelvins. Cap both contributions on
            // the sensible scale, even for a large formation reference.
            const auto& root = evaluated.final;
            constexpr double eps = std::numeric_limits<double>::epsilon();
            constexpr double u = .5 * eps;
            const double operands = u * std::abs(root.total_internal_energy_J) + u * std::abs(input.advected_energy_J) +
                                    u * std::abs(external_energy.value() + evaluated.external_energy_J) +
                                    (u * pressure) * root.total_volume_m3 + (u * pressure) * input.work_volume_m3;
            const double limit = eps * root.temperature_K;
            radius = std::min(limit, std::abs(root.energy_residual_J) / root.dresidual_dT) +
                     std::min(limit, operands / root.dresidual_dT);
        }
        external_energy += evaluated.external_energy_J;
        external_tangent += evaluated.external_energy_pressure_tangent;
        result.replay_external_energy[a] = evaluated.external_energy_J;
        apply_equilibrium(result.cell, result.volumes, others, a, evaluated.final, after);
        stocks[a].value = &after;
        // Only the last primary has been sampled at the final common temperature. An earlier provider can
        // change rounding and a later provider can restore it, so retain only a sample with stable arithmetic.
        if (a == last_primary && rounding >= 0)
            final_sample = make_phase_sample(evaluated.final.family);
        result.volume = evaluated.final.total_volume_m3;
        result.derivative = -evaluated.final.compressibility_m3_per_Pa;
        if (capture_inventory && a == last_primary)
            final_family = std::move(evaluated.final.family);
    }
    NativeSum work;
    for (std::size_t a = 0; a < count; ++a)
    {
        auto& phase = result.cell.phases[a];
        check(matched_stock(phase.moles, cell.phases[a].moles),
            "Native EQMOM pressure replay differs from its applied species endpoint.");
        phase.moles = cell.phases[a].moles;
        if (!temperature_resolution.empty())
            temperature_resolution[a] = phase.temperature > 0 ? radius : 0.;
        qbmm_capillary_detail::observe_rounding(&rounding);
        const bool reuse = a == last_primary && rounding >= 0 &&
                           (!sources || exact_final_stock(*family(options, a), result.cell, a, *stocks[a].value));
        PhaseCaloricState physical;
        if (capture_inventory && stocks[a].value)
        {
            // Reuse exactly the quadrature supplying the final caloric sample.
            // Earlier families must be sampled at the final shared temperature.
            const auto& schema = *family(options, a);
            EqmomCapillaryFamilyState anchor;
            if (reuse)
                anchor = std::move(final_family);
            else
            {
                const auto stock = make_stock(schema, result.cell, a);
                anchor =
                    sample_family(result.cell, options, a, stock.view(), phase.temperature, phase.absolute_pressure);
            }
            physical = phase_caloric(
                reuse ? final_sample : make_phase_sample(anchor), phase.temperature, phase.absolute_pressure);
            const auto& law = tension(options, a);
            // The capillary solver deliberately skips both providers for
            // an empty family. Do not turn an absent sample into zero tension.
            if (!anchor.occupied && !law.identically_zero)
                anchor.surface_tension_N_per_m = std::numeric_limits<double>::quiet_NaN();
            result.gas_inventory[a] =
                vented_detail::GasInventory::capture(schema, anchor, *phase.thermodynamics, pressure, *seed,
                    law.identically_zero ? QbmmCapillaryBranchOptions{} : options.eqmom_model.capillary_branch,
                    thermal_domain(options, law));
        }
        else
            physical = reuse ? phase_caloric(final_sample, phase.temperature, phase.absolute_pressure)
                             : sample_accepted_phase(result.cell, options, a);
        result.viscosities[a] = physical.viscosity;
        result.caloric_scales[a] = physical.caloric_scale;
        const double phase_work = -pressure * (result.volumes[a] - advected_volumes[a]);
        work += phase_work;
        result.work_magnitude += std::abs(phase_work);
        result.pressure_operands += pressure * (result.volumes[a] + advected_volumes[a]);
    }
    result.work = work.value();
    return result;
}
} // namespace SimpleFluid::Reacting::eqmom_native_detail
