/** @file ReactingMixtureInterphase.cc
 * @brief Pressure-conditioned interphase transfers and sectional material sources.
 */
#include "solvers/details/LowMachEqmomNativeThermal.hh"
#include "solvers/details/LowMachQbmmConfiguration.hh"
#include "solvers/details/LowMachQbmmLawInputs.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "solvers/details/ReactingMixtureSourceEngine.hh"
#include "utils/Require.hh"
#include "utils/details/Binary64Arithmetic.hh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace SimpleFluid::Reacting::reacting_mixture_detail
{
using Sum = detail::CompensatedSum<double>;
using detail::binary64::append_product;

using qbmm_configuration_detail::compartment;
using qbmm_configuration_detail::passive_bulk_gas;

Solver::CellState SourceEngine::material_guess(const Solver::CellState& guess,
    const Solver::TransportCellInventory& transported, const CellSpeciesState& material) const
{
    auto result = guess;
    const auto& catalog = options.mechanism->catalog();
    result.phase_numbers.resize(options.phases.size());
    for (size_t p = 0; p < options.phases.size(); ++p)
    {
        result.phase_numbers[p] = transported.phases[p].population_number;
        if (qbmm_bound(p))
            result.qbmm_shape.at(p) = transported.phases[p].qbmm_shape;
        if (eqmom_bound(p))
            result.eqmom_shape.at(p) = transported.phases[p].eqmom_shape;
        auto& phase = result.phases.at(p);
        for (size_t i = 0; i < catalog.species().size(); ++i)
            phase.moles.at(i) = physical_material_amount(material, transported, p, i);
        if (std::ranges::none_of(phase.moles, [](double n) { return n > 0; }))
        {
            phase.temperature = 0;
            phase.internal_energy = 0;
        }
    }
    return result;
}

std::vector<double> SourceEngine::qbmm_phase_volumes(
    Solver::CellState& guess, std::vector<std::optional<QbmmCapillaryFamilyState>>& capillary_states) const
{
    const auto& catalog = options.mechanism->catalog();
    if (qbmm_detail::active_capillarity(flow->options()))
        capillary_states.resize(guess.phases.size());
    const auto available = std::ranges::find_if(guess.phases, [](const auto& phase) { return phase.temperature > 0; });
    std::vector<double> volumes(guess.phases.size());
    for (size_t p = 0; p < guess.phases.size(); ++p)
    {
        auto& phase = guess.phases[p];
        Sum moles, mass;
        for (size_t i = 0; i < phase.moles.size(); ++i)
        {
            moles += phase.moles[i];
            append_product(mass, phase.moles[i], catalog.species()[i].molarMass);
        }
        if (moles.value() == 0)
            continue;
        if (!(phase.temperature > 0))
        {
            require(available != guess.phases.end(), "Occupied QBMM rate-state phase needs a temperature guess.");
            phase.temperature = available->temperature;
        }
        if (eqmom_native_detail::active_capillary_family(flow->options(), p))
        {
            const auto sampled = eqmom_native_detail::sample_phase_caloric(
                guess, flow->options(), p, phase.temperature, phase.absolute_pressure);
            volumes[p] = sampled.volume;
            phase.internal_energy = sampled.energy;
            continue;
        }
        if (qbmm_detail::active_capillary_family(flow->options(), p))
        {
            auto& solved = capillary_states[p].emplace(qbmm_native_law_detail::capillary_family(
                flow->options(), guess, p, phase.temperature, phase.absolute_pressure));
            volumes[p] = solved.total_volume_m3;
            phase.internal_energy = solved.total_internal_energy_J;
            continue;
        }
        auto fractions = phase.moles;
        for (auto& amount : fractions)
            amount = static_cast<double>(amount / moles.value());
        const auto point = phase.thermodynamics->evaluate(phase.temperature, phase.absolute_pressure, fractions);
        volumes[p] = static_cast<double>(mass.value() / point.density);
        phase.internal_energy = static_cast<double>(mass.value() * point.internal_energy);
        require(std::isfinite(volumes[p]) && volumes[p] > 0 && std::isfinite(phase.internal_energy),
            "QBMM rate-state phase volume or energy is not representable.");
    }
    return volumes;
}

void SourceEngine::refresh_source_thermodynamics(
    const Solver::SourceStageContext& context, size_t c, Solver::CellState& guess) const
{
    const bool kinetic = uses_qbmm_kinetic_transport(flow->options().qbmm_model);
    if (kinetic || qbmm_detail::active_capillarity(flow->options()))
    {
        // Evaluate on the actual predecessor material at the current corrector temperature guess.
        std::optional<Solver::CellState> legacy_guess;
        if (!qbmm_detail::active_capillarity(flow->options()))
            legacy_guess = guess;
        auto& rate_state = legacy_guess ? *legacy_guess : guess;
        std::vector<std::optional<QbmmCapillaryFamilyState>> capillary_states;
        const auto volumes = qbmm_phase_volumes(rate_state, capillary_states);
        qbmm_native_law_detail::evaluate_kinetic_closure(flow->options(), *flow->mesh(), rate_state,
            context.transport.new_control_volumes.at(c), volumes, source_location(context, c), capillary_states);
        if (legacy_guess)
        {
            guess.qbmm_kinetic_closure = std::move(rate_state.qbmm_kinetic_closure);
            guess.qbmm_kinetic_eos_volumes = std::move(rate_state.qbmm_kinetic_eos_volumes);
        }
    }
    if (!flow->options().eqmom_families.empty())
        eqmom_native_detail::refresh_rate_volumes(flow->options(), guess);
}

void SourceEngine::add_material(size_t c, size_t p, size_t s, double amount, std::vector<Faces::MolarTerm>& terms,
    Faces::LocalSourceAccumulator& sums) const
{
    const auto& binding = options.phases[p];
    terms.push_back(
        {options.mechanism->catalog().species()[s].id, {compartment(binding, s), binding.population}, amount});
    sums.add_material(c, p, s, amount);
}

void SourceEngine::prepare_material_stages(const Solver::SourceStageContext& context,
    std::vector<CellSpeciesState>& donors, std::vector<Faces::RawAmounts>& raw_donors,
    Faces::LocalSourceAccumulator& sums, std::vector<std::vector<double>>& gross,
    std::span<const Solver::CellState> guesses, PressureConditionedThermalBatch* thermal, QbmmStage& qbmm,
    std::span<size_t> schedule, size_t& retries) const
{
    require(donors.size() == context.transport.cells.size() && guesses.size() == donors.size() &&
                raw_donors.size() == donors.size(),
        "Interphase actual predecessor rows differ.");
    const bool has_qbmm = !flow->options().qbmm_families.empty();
    for (size_t c = 0; c < donors.size(); ++c)
    {
        prepare_material_cell(context, c, donors[c], raw_donors[c], sums, gross[c], guesses[c], thermal, qbmm, schedule,
            retries, has_qbmm);
    }
}

void SourceEngine::prepare_material_cell(const Solver::SourceStageContext& context, size_t c, CellSpeciesState& donor,
    Faces::RawAmounts& raw_donor, Faces::LocalSourceAccumulator& sums, std::vector<double>& gross,
    const Solver::CellState& caloric_guess, PressureConditionedThermalBatch* thermal, QbmmStage& qbmm,
    std::span<size_t> schedule, size_t& retries, bool has_qbmm) const
{
    const auto& catalog = options.mechanism->catalog();
    const auto np = options.phases.size(), ns = catalog.species().size();
    validate_liquid_inventory(donor);
    Solver::CellState guess;
    std::vector<std::vector<std::array<long double, 2>>> phase_parts;
    std::vector<std::vector<long double>> raw_energy;
    std::vector<long double> raw_declared;
    if (thermal)
    {
        guess = material_guess(caloric_guess, context.transport.cells[c], donor);
        phase_parts.assign(np, std::vector<std::array<long double, 2>>(ns));
        for (size_t p = 0; p < np; ++p)
            for (size_t s = 0; s < ns; ++s)
                if (passive_bulk_gas(*flow, p))
                    phase_parts[p][s] = {guess.phases[p].moles[s], 0};
                else
                    phase_parts[p][s] = raw_donor.at(Faces::raw_amount_slot(catalog, donor, catalog.species()[s].id,
                        {compartment(options.phases[p], s), options.phases[p].population}));
        raw_energy = sums.raw_energy(c);
        raw_declared = sums.raw_declared(c);
    }
    FrozenInterphasePlan generic;
    if (options.interphase)
        generic = prepare_interphase_cell(
            context, c, donor, raw_donor, sums, gross, guess, phase_parts, raw_energy, raw_declared);
    if (!has_qbmm)
    {
        thermal->cells.push_back(std::move(generic));
        return;
    }
    size_t cell_retries = 0;
    std::optional<FrozenCapillaryReplay> replay;
    if (thermal && qbmm_detail::active_capillarity(flow->options()))
        replay = capillary_predecessor(context.transport.cells[c]);
    auto* capillary_events = replay && options.qbmm_population ? &*replay : nullptr;
    auto tail = schedule.empty() ? apply_qbmm(context, c, caloric_guess, donor, raw_donor, sums, qbmm, capillary_events)
                                 : apply_qbmm_subcycled(context, c, caloric_guess, donor, raw_donor, sums, qbmm,
                                       schedule[c], cell_retries, capillary_events);
    validate_liquid_inventory(donor);
    require(cell_retries <= std::numeric_limits<size_t>::max() - retries, "QBMM source substep retry count overflows.");
    retries += cell_retries;
    if (!thermal)
        return;
    if (tail.paired_stage)
    {
        auto& paired = generic.amounts.emplace_back();
        const auto slots =
            tail.substeps.empty() ? tail.paired_amounts.size() : tail.substeps.front().paired_amounts.size();
        for (size_t i = 0; i < slots; ++i)
        {
            qbmm_detail::SourceReceiptSum amount;
            if (tail.substeps.empty())
                for (double term : tail.paired_amounts[i])
                    amount += term;
            else
                for (const auto& step : tail.substeps)
                    for (double term : step.paired_amounts.at(i))
                        amount += term;
            paired.push_back(qbmm_detail::finite_source_number(amount.value()));
        }
    }
    auto plan = compile_interphase_plan(thermal->configuration, guess.phases, std::move(generic.amounts),
        std::move(raw_energy), std::move(raw_declared), phase_parts, std::move(tail));
    plan.capillary = std::move(replay);
    for (size_t p = 0; p < np; ++p)
        for (size_t s = 0; s < ns; ++s)
            Faces::validate_source_endpoint(
                0, physical_material_amount(donor, context.transport.cells[c], p, s), plan.final_moles[p][s]);
    thermal->cells.push_back(std::move(plan));
}

FrozenInterphasePlan SourceEngine::prepare_interphase_cell(const Solver::SourceStageContext& context, size_t c,
    CellSpeciesState& donor, Faces::RawAmounts& raw_donor, Faces::LocalSourceAccumulator& sums,
    std::vector<double>& gross, Solver::CellState& guess,
    const std::vector<std::vector<std::array<long double, 2>>>& phase_parts,
    const std::vector<std::vector<long double>>& raw_energy, const std::vector<long double>& raw_declared) const
{
    const auto& catalog = options.mechanism->catalog();
    const auto np = options.phases.size(), ns = catalog.species().size();
    refresh_source_thermodynamics(context, c, guess);
    const auto liquid = options.liquid_phase;
    const auto& stages = options.interphase->configuration->stages;
    const bool dry_liquid_heat =
        flow->options().qbmm_bulk_gas_pool &&
        std::ranges::none_of(guess.phases[liquid].moles, [](double moles) { return moles > 0; }) &&
        std::ranges::all_of(stages,
            [&](const auto& stage)
            {
                return stage.kind == InterphaseStageKind::Heat &&
                       std::ranges::all_of(
                           stage.heat, [&](const auto& slot) { return slot.first == liquid || slot.second == liquid; });
            });
    std::vector<std::vector<double>> amounts;
    if (dry_liquid_heat)
        for (const auto& stage : stages)
            amounts.emplace_back(stage.heat.size(), 0);
    else
        amounts =
            options.interphase->integrate({catalog, donor, context.transport.cells[c], guess, context.transport.stage,
                c, context.transport.time_step, context.transport.accepted_time, source_location(context, c)});
    auto generic = compile_interphase_plan(
        options.interphase->configuration, guess.phases, std::move(amounts), raw_energy, raw_declared, phase_parts);
    for (size_t j = 0; j < generic.amounts.size(); ++j)
    {
        const auto& stage = generic.configuration->stages[j];
        if (stage.kind == InterphaseStageKind::Material)
        {
            std::vector<Faces::MolarTerm> terms;
            for (size_t i = 0; i < generic.amounts[j].size(); ++i)
            {
                const double amount = generic.amounts[j][i];
                const auto& slot = stage.material[i];
                const auto species = catalog.index(slot.species);
                add_material(c, slot.donor, species, -amount, terms, sums);
                add_material(c, slot.recipient, species, amount, terms, sums);
                gross.push_back(amount);
            }
            donor = Faces::apply_raw_material(catalog, donor, raw_donor, terms);
            validate_liquid_inventory(donor);
        }
        else
            for (double amount : generic.amounts[j])
            {
                gross.push_back(std::max(amount, 0.));
                gross.push_back(std::max(-amount, 0.));
            }
    }
    for (size_t p = 0; p < np; ++p)
        for (size_t s = 0; s < ns; ++s)
            require(physical_material_amount(donor, context.transport.cells[c], p, s) == generic.final_moles[p][s],
                "Raw interphase replay differs from its frozen material plan.");
    return generic;
}

void SourceEngine::prepare_sectional_sources(const Solver::SourceStageContext& current,
    std::vector<CellSpeciesState>& donors, std::vector<Faces::RawAmounts>& raw_donors,
    Faces::LocalSourceAccumulator& sums, std::vector<std::vector<double>>& gross,
    std::span<const Solver::CellState> guesses, const QbmmStage& qbmm, eqmom_native_detail::SourceBatch& sectional,
    eqmom_native_detail::SourceSchedules& eqmom_schedules, eqmom_source_detail::EqmomNodePreview* node,
    std::size_t node_phase) const
{
    const auto make_guess = [&](size_t c)
    {
        auto guess = material_guess(guesses[c], current.transport.cells[c], donors[c]);
        if (!qbmm.cells.empty())
            for (size_t p = 0; p < qbmm.cells[c].size(); ++p)
                if (const auto& family = qbmm.cells[c][p])
                {
                    guess.qbmm_shape[p] = family->final_shape;
                    guess.phase_numbers[p] = family->final_count;
                }
        return guess;
    };
    if (node)
    {
        // The reference wrapper does not allocate before the wave captures local failures.
        eqmom_native_detail::apply_source_wave(flow->options(), options, current, node_phase, std::cref(make_guess),
            donors, raw_donors, sums, gross, sectional, eqmom_schedules, *node);
        return;
    }
    for (size_t c = 0; c < donors.size(); ++c)
        eqmom_native_detail::apply_sources(flow->options(), options, current, c, make_guess(c), donors[c],
            raw_donors[c], sums, gross[c], sectional, eqmom_schedules);
}
} // namespace SimpleFluid::Reacting::reacting_mixture_detail
