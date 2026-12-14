/** @file ReactingMixtureQbmmSubcycling.cc
 * @brief Adaptive QBMM substeps and chronological receipt replay.
 */
#include "MoM/QbmmPopulationLawAdapters.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "solvers/details/ReactingMixtureSourceEngine.hh"
#include "utils/Require.hh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace SimpleFluid::Reacting::reacting_mixture_detail
{
struct SourceEngine::QbmmSourceState
{
    CellSpeciesState material;
    Faces::RawAmounts raw_material;
    Solver::TransportCellInventory inventory;
    std::vector<std::optional<QbmmQuadrature>> quadratures;
};

FrozenMaterialSourceTail SourceEngine::apply_qbmm(const Solver::SourceStageContext& context, size_t c,
    const Solver::CellState& caloric_guess, CellSpeciesState& material, Faces::RawAmounts& raw_material,
    Faces::LocalSourceAccumulator& sums, QbmmStage& qbmm, FrozenCapillaryReplay* capillary) const
{
    const auto& transport = context.transport;
    QbmmSourceStep step{transport.accepted_time, transport.time_step};
    step.freeze_capillarity = capillary != nullptr;
    auto result = apply_qbmm_step(context, c, step, caloric_guess, transport.cells[c], qbmm.pre_material[c], material,
        raw_material, qbmm.number_changes[c]);
    book_qbmm_step(c, result, sums);
    if (capillary)
        capillary->steps.push_back(std::move(*result.capillary));
    qbmm.cells[c] = std::move(result.cells);
    return std::move(result.tail);
}

SourceEngine::QbmmSourceStepResult SourceEngine::advance_qbmm_source(const Solver::SourceStageContext& context,
    size_t c, const QbmmSourceStep& step, const Solver::CellState& caloric_guess, QbmmSourceState& state) const
{
    try
    {
        auto result = apply_qbmm_step(
            context, c, step, caloric_guess, state.inventory, state.quadratures, state.material, state.raw_material);
        const auto& families = flow->options().qbmm_families;
        for (size_t p = 0; p < families.size(); ++p)
            if (const auto& receipt = result.cells[p])
            {
                auto& endpoint = state.inventory.phases[p];
                endpoint.moles = receipt->final_moles;
                endpoint.population_number = receipt->final_count;
                endpoint.qbmm_shape = receipt->final_shape;
                try
                {
                    auto quadrature = invert_qbmm_moments(
                        qbmm_cell_moments(*families[p], qbmm_view(*families[p], state.material, endpoint)));
                    if (!quadrature.valid())
                        throw QbmmSourceRetry("QBMM source endpoint lost moment realizability.");
                    state.quadratures[p] = std::move(quadrature);
                }
                catch (const std::invalid_argument& error)
                {
                    throw QbmmSourceRetry(error.what());
                }
            }
        return result;
    }
    catch (const qbmm_law_detail::StepSizeError& error)
    {
        throw QbmmSourceRetry(error.what());
    }
    catch (const std::domain_error& error)
    {
        if (step.provisional)
            throw QbmmSourceRetry(error.what());
        throw;
    }
}

bool SourceEngine::qbmm_source_accurate(const QbmmSourceState& initial, const QbmmSourceState& coarse,
    const QbmmSourceState& fine, double step_fraction) const
{
    const double tolerance = options.qbmm_source_substep_relative_tolerance;
    const auto within = [](double difference, double weight, double relative_tolerance, double scale)
    {
        if (difference == 0 || weight == 0)
            return true;
        if (relative_tolerance == 0 || !std::isfinite(scale) || scale == 0)
            return false;
        const double left = difference * weight, right = relative_tolerance * scale;
        if (left != right && std::isnormal(left) && std::isnormal(right))
            return left < right;
        // Rescale ties as well as nonnormal products so the FMA residuals
        // can resolve the comparison without losing a subnormal difference.
        int de, we, te, se;
        const double d = std::frexp(difference, &de), w = std::frexp(weight, &we);
        const double t = std::frexp(relative_tolerance, &te), s = std::frexp(scale, &se);
        const int gap = de + we - te - se;
        if (gap < -1 || gap > 1)
            return gap < 0;
        const double weighted = std::scalbn(d, gap);
        const double a = weighted * w, b = t * s;
        return a == b ? std::fma(weighted, w, -a) <= std::fma(t, s, -b) : a < b;
    };
    const auto resolved = [&](double before, double full, double halves)
    {
        const double error = std::abs(full - halves);
        const double stock = std::max({before, full, halves});
        const double increment = std::max(std::abs(full - before), std::abs(halves - before));
        return within(error, 1, tolerance, stock) || within(error, step_fraction, tolerance, increment);
    };
    const auto& catalog = options.mechanism->catalog();
    for (size_t s = 0; s < catalog.species().size(); ++s)
    {
        const auto id = catalog.species()[s].id;
        if (!catalog.allows(id, SpeciesPhase::Dispersed))
            continue;
        const auto dissolved = [&](const auto& state)
        { return state.material.amount(catalog, id, SpeciesPhase::Dissolved); };
        const double before = dissolved(initial), full = dissolved(coarse), halves = dissolved(fine);
        qbmm_detail::SourceReceiptSum stock;
        stock += before;
        auto maximum_error = std::abs(full - halves);
        auto maximum_endpoint = std::max(full, halves);
        if (const auto& pool = flow->options().qbmm_bulk_gas_pool; pool && pool->permits(id))
        {
            const auto resolved_stock = [&](const auto& state)
            { return state.material.amount(catalog, id, SpeciesPhase::Resolved); };
            stock += resolved_stock(initial);
            const double a = resolved_stock(coarse);
            const double b = resolved_stock(fine);
            maximum_error = std::max(maximum_error, std::abs(a - b));
            maximum_endpoint = std::max({maximum_endpoint, a, b});
        }
        for (const auto& family : flow->options().qbmm_families)
        {
            if (!family)
                continue;
            const auto amount = [&](const auto& state)
            { return state.material.amount(catalog, id, SpeciesPhase::Dispersed, family->population()); };
            stock += amount(initial);
            const double a = amount(coarse);
            const double b = amount(fine);
            maximum_error = std::max(maximum_error, std::abs(a - b));
            maximum_endpoint = std::max({maximum_endpoint, a, b});
        }
        if (stock.value() > 0)
        {
            if (!within(maximum_error, 1, tolerance, stock.value()))
                return false;
        }
        else if (!std::isfinite(stock.value()) || !within(maximum_error, step_fraction, tolerance, maximum_endpoint))
            return false;
    }
    for (size_t p = 0; p < initial.quadratures.size(); ++p)
        if (initial.quadratures[p])
        {
            const auto& before = initial.inventory.phases[p];
            const auto& full = coarse.inventory.phases[p];
            const auto& halves = fine.inventory.phases[p];
            if (!resolved(*before.population_number, *full.population_number, *halves.population_number) ||
                !resolved(before.qbmm_shape->H2, full.qbmm_shape->H2, halves.qbmm_shape->H2) ||
                !resolved(before.qbmm_shape->H3, full.qbmm_shape->H3, halves.qbmm_shape->H3))
                return false;
        }
    return true;
}

FrozenMaterialSourceTail SourceEngine::apply_qbmm_subcycled(const Solver::SourceStageContext& context, size_t c,
    const Solver::CellState& caloric_guess, CellSpeciesState& material, Faces::RawAmounts& raw_material,
    Faces::LocalSourceAccumulator& sums, QbmmStage& qbmm, size_t& schedule, size_t& retries,
    FrozenCapillaryReplay* capillary) const
{
    const auto& transport = context.transport;
    const double dt = transport.time_step;
    const QbmmSourceState initial{material, raw_material, transport.cells[c], qbmm.pre_material[c]};
    require(schedule > 0 && schedule <= options.qbmm_source_maximum_substeps,
        "Invalid retained QBMM source substep schedule.");
    auto stages = schedule;
    const auto advancing_step = [&](double begin, double end, size_t index)
    {
        const double time = transport.accepted_time + begin;
        const double absolute_end = transport.accepted_time + end;
        const double duration = end - begin;
        require(std::isfinite(time) && std::isfinite(absolute_end) && std::isfinite(time + duration) &&
                    absolute_end > time && duration > 0 && time + duration > time,
            "QBMM source substep cannot advance representable time.");
        return QbmmSourceStep{time, duration, index, true, begin > 0};
    };
    std::vector<std::pair<double, QbmmSourceStepResult>> accepted;
    auto state = initial;
    // Check the original predecessor and all applicable gates before retrying dt-dependent proposals.
    auto first_step = advancing_step(0, dt * (1. / static_cast<double>(stages)), 0);
    first_step.validate_only = true;
    apply_qbmm_step(
        context, c, first_step, caloric_guess, state.inventory, state.quadratures, state.material, state.raw_material);
    retries = 0;
    for (;;)
    {
        try
        {
            double elapsed = 0;
            for (size_t n = 0; n < stages; ++n)
            {
                const double end = dt * (static_cast<double>(n + 1) / static_cast<double>(stages));
                auto full_step = advancing_step(elapsed, end, n);
                full_step.freeze_capillarity = capillary != nullptr;
                auto coarse = state;
                auto full = advance_qbmm_source(context, c, full_step, caloric_guess, coarse);
                auto fine = state;
                const double middle = elapsed + full_step.duration * .5;
                advance_qbmm_source(context, c, advancing_step(elapsed, middle, n), caloric_guess, fine);
                advance_qbmm_source(context, c, advancing_step(middle, end, n), caloric_guess, fine);
                if (!qbmm_source_accurate(state, coarse, fine, full_step.duration / dt))
                    throw QbmmSourceRetry("QBMM source substep exceeds its local error tolerance.");
                accepted.emplace_back(full_step.duration, std::move(full));
                state = std::move(coarse);
                elapsed = end;
            }
            break;
        }
        catch (const QbmmSourceRetry& error)
        {
            if (stages > options.qbmm_source_maximum_substeps / 2)
                throw std::runtime_error(
                    "QBMM source substep budget exhausted at " + std::to_string(stages) + " stages. " + error.what());
            ++retries;
            stages *= 2;
            accepted.clear();
            state = initial;
        }
    }

    FrozenMaterialSourceTail tail;
    tail.paired_stage = accepted.front().second.tail.paired_stage;
    const bool retain_thermal = capillary || tail.paired_stage ||
                                (thermal_configuration && std::ranges::any_of(accepted, [](const auto& item)
                                                              { return !item.second.tail.reservoirs.empty(); }));
    auto& cells = qbmm.cells[c];
    std::vector<qbmm_event_detail::StageMomentChanges> moment_changes(cells.size());
    for (size_t n = 0; n < accepted.size(); ++n)
    {
        auto& [duration, result] = accepted[n];
        book_qbmm_step(c, result, sums);
        if (capillary)
            capillary->steps.push_back(std::move(*result.capillary));
        if (retain_thermal)
            tail.substeps.push_back({std::move(result.tail.paired_amounts), std::move(result.tail.reservoirs), {}});
        for (size_t p = 0; p < cells.size(); ++p)
            if (auto& receipt = result.cells[p])
            {
                if (!cells[p])
                    cells[p].emplace(LowMachMixtureSolver::QbmmSourceReceipt{});
                auto& total = *cells[p];
                for (auto& event : receipt->events)
                    total.events.push_back(std::move(event));
                total.substeps.push_back({n, duration, total.events.size(), receipt->final_count, receipt->final_moles,
                    receipt->final_shape});
                total.final_count = receipt->final_count;
                total.final_moles = std::move(receipt->final_moles);
                total.final_shape = receipt->final_shape;
                total.family_fingerprint = receipt->family_fingerprint;
                total.pool_conversion_law_evaluated =
                    total.pool_conversion_law_evaluated || receipt->pool_conversion_law_evaluated;
                auto& changes = moment_changes[p];
                const auto& step_changes = result.moment_changes[p];
                changes.count.append(step_changes.count);
                for (size_t k = 0; k < changes.shape.size(); ++k)
                    changes.shape[k].append(step_changes.shape[k]);
            }
    }
    for (size_t p = 0; p < cells.size(); ++p)
        if (auto& receipt = cells[p])
        {
            const auto& changes = moment_changes[p];
            for (size_t k = 0; k < changes.shape.size(); ++k)
                receipt->event_shape_change[k] = qbmm_detail::finite_source_number(changes.shape[k].value());
            qbmm.number_changes[c][p] = qbmm_detail::finite_source_number(changes.count.value());
        }
    material = std::move(state.material);
    raw_material = std::move(state.raw_material);
    schedule = stages;
    return tail;
}

FrozenCapillaryReplay SourceEngine::capillary_predecessor(const Solver::TransportCellInventory& transported) const
{
    const auto& flow_options = flow->options();
    FrozenCapillaryReplay replay;
    replay.families.resize(flow_options.qbmm_families.size());
    for (size_t p = 0; p < replay.families.size(); ++p)
        if (qbmm_detail::active_capillary_family(flow_options, p))
        {
            const auto& phase = transported.phases[p];
            require(phase.population_number && phase.qbmm_shape,
                "A frozen capillary predecessor needs its transported count and shape.");
            replay.families[p].emplace(FrozenCapillaryFamily{flow_options.qbmm_families[p],
                flow_options.qbmm_surface_tension_laws[p], *phase.population_number, *phase.qbmm_shape});
        }
    return replay;
}
} // namespace SimpleFluid::Reacting::reacting_mixture_detail
