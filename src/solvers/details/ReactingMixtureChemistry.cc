/** @file ReactingMixtureChemistry.cc
 * @brief Chemistry on transported stock, with raw material and heat booking.
 */
#include "solvers/details/LowMachQbmmConfiguration.hh"
#include "solvers/details/LowMachQbmmLawInputs.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "solvers/details/ReactingMixtureSourceEngine.hh"
#include "utils/Require.hh"
#include "utils/details/Binary64Arithmetic.hh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <utility>

namespace SimpleFluid::Reacting::reacting_mixture_detail
{
using Sum = detail::CompensatedSum<double>;
using detail::binary64::append_product;

using qbmm_configuration_detail::compartment;
using qbmm_configuration_detail::passive_bulk_gas;

ReactionLocation source_location(const Solver::SourceStageContext& context, size_t owned_cell)
{
    const auto epoch = context.transport.new_geometry_epoch;
    require(epoch == context.mesh.geometry_epoch(), "Source location belongs to stale trial geometry.");
    const auto cell = static_cast<Solver::Pack::local_ordinal_type>(owned_cell);
    const auto geometry_id = context.mesh.cell_geometry_global_id(cell);
    require(std::in_range<std::uint64_t>(geometry_id), "Canonical source cell identity is not representable.");
    const auto center = context.mesh.cell_centroid(cell);
    return {static_cast<std::uint64_t>(geometry_id), epoch, {center.x, center.y, center.z}, owned_cell};
}

void SourceEngine::validate_liquid_inventory(const CellSpeciesState& state) const
{
    if (!flow->options().qbmm_bulk_gas_pool)
        return;
    const auto ns = options.mechanism->catalog().species().size();
    const auto liquid_end = state.amounts.begin() + ns;
    const auto occupied = [](double moles) { return moles > 0; };
    require(std::ranges::any_of(state.amounts.begin(), liquid_end, occupied) ||
                std::ranges::none_of(liquid_end, liquid_end + ns, occupied),
        "Dissolved stock needs an occupied liquid solvent in the QBMM pool conversion path.");
}

CellSpeciesState SourceEngine::species(const Solver::CellState& cell) const
{
    const auto& catalog = options.mechanism->catalog();
    CellSpeciesState result(catalog);
    for (size_t p = 0; p < options.phases.size(); ++p)
    {
        if (passive_bulk_gas(*flow, p))
            continue;
        const auto& binding = options.phases[p];
        if (binding.phase == SpeciesPhase::Dispersed && !binding.population.empty())
            result.dispersedPopulations.push_back({binding.population, std::vector<double>(catalog.species().size())});
        require(cell.phases[p].moles.size() == catalog.species().size(), "Phase composition has wrong species size.");
        for (size_t i = 0; i < catalog.species().size(); ++i)
            result.set_amount(
                catalog, catalog.species()[i].id, compartment(binding, i), cell.phases[p].moles[i], binding.population);
    }
    result.validate(catalog);
    validate_liquid_inventory(result);
    return result;
}

size_t SourceEngine::phase_for(SpeciesId species_id, SpeciesPhase phase, const std::string& population) const
{
    const auto i = options.mechanism->catalog().index(species_id);
    for (size_t p = 0; p < options.phases.size(); ++p)
        if (!passive_bulk_gas(*flow, p) && compartment(options.phases[p], i) == phase &&
            options.phases[p].population == population)
            return p;
    throw std::invalid_argument("External transfer references an unbound physical compartment.");
}

double SourceEngine::physical_material_amount(const CellSpeciesState& material,
    const Solver::TransportCellInventory& transported, size_t phase, size_t species) const
{
    if (passive_bulk_gas(*flow, phase))
        return transported.phases[phase].moles[species];
    const auto& catalog = options.mechanism->catalog();
    const auto& binding = options.phases[phase];
    return material.amount(catalog, catalog.species()[species].id, compartment(binding, species), binding.population);
}

bool SourceEngine::qbmm_bound(size_t phase) const
{
    const auto& families = flow->options().qbmm_families;
    return !families.empty() && bool(families.at(phase));
}

bool SourceEngine::eqmom_bound(size_t phase) const
{
    const auto& families = flow->options().eqmom_families;
    return !families.empty() && bool(families.at(phase));
}

QbmmCellView SourceEngine::qbmm_view(
    const QbmmPopulationSchema& family, const CellSpeciesState& state, const Solver::TransportPhaseInventory& before)
{
    const auto row = std::ranges::find(state.dispersedPopulations, family.population(), &SpeciesPopulationState::id);
    require(row != state.dispersedPopulations.end() && before.population_number && before.qbmm_shape,
        "Transported QBMM family is missing material, count or shape.");
    return {family.population(), state.schemaFingerprint, row->amounts, *before.population_number, *before.qbmm_shape,
        family.fingerprint()};
}

void SourceEngine::prepare_chemistry(
    const Solver::SourceStageContext& context, Faces::LocalChemistryStage& stage, QbmmStage& qbmm) const
{
    const auto& catalog = options.mechanism->catalog();
    const auto& transport = context.transport;
    const auto& trial = context.thermodynamic_trial;
    const auto ns = catalog.species().size(), np = options.phases.size();
    require(transport.cells.size() == trial.cells.size() && transport.cells.size() == flow->mesh()->num_owned_cells(),
        "Transport/source cell counts do not agree.");
    stage.sums.reset(transport.cells.size(), np, ns);
    stage.gross_events.resize(transport.cells.size());
    stage.ledgers.reserve(transport.cells.size());
    stage.post_chemistry.reserve(transport.cells.size());
    stage.post_chemistry_parts.reserve(transport.cells.size());
    stage.caloric_guesses.reserve(transport.cells.size());
    for (size_t c = 0; c < transport.cells.size(); ++c)
        prepare_chemistry_cell(context, c, stage, qbmm);
}

void SourceEngine::prepare_chemistry_cell(
    const Solver::SourceStageContext& context, size_t c, Faces::LocalChemistryStage& stage, QbmmStage& qbmm) const
{
    const auto& catalog = options.mechanism->catalog();
    const auto& transport = context.transport;
    const auto& trial = context.thermodynamic_trial;
    const double dt = transport.time_step;
    const auto np = options.phases.size();
    const auto& pool = flow->options().qbmm_bulk_gas_pool;
    const bool capillary = qbmm_detail::active_capillarity(flow->options());
    const bool sectional = !flow->options().eqmom_families.empty();
    auto cell = trial.cells.at(c);
    require(transport.cells[c].phases.size() == np && cell.phases.size() == np,
        "Transport/source physical phase counts do not agree.");
    cell.phase_numbers.resize(np);
    for (size_t p = 0; p < np; ++p)
        cell.phases[p].moles = transport.cells[c].phases[p].moles;
    const auto initial = species(cell);
    std::vector<double> physical_volumes;
    double liquid_volume = 0;
    prepare_chemistry_rate_state(context, c, cell, physical_volumes, liquid_volume);
    for (size_t p = 0; p < np; ++p)
        if (qbmm_bound(p))
        {
            const auto& family = *flow->options().qbmm_families[p];
            auto quadrature = invert_qbmm_moments(
                qbmm_cell_moments(family, qbmm_view(family, initial, transport.cells[c].phases[p])));
            require(quadrature.valid(), "Transported QBMM family has no admissible pre-material quadrature.");
            qbmm.pre_material[c][p] = std::move(quadrature);
        }
    const auto& liquid = cell.phases.at(options.liquid_phase);
    double temperature = liquid.temperature;
    if (!(temperature > 0))
        for (const auto& phase : cell.phases)
            if (phase.temperature > 0)
            {
                temperature = phase.temperature;
                break;
            }
    ReactionEnvironment environment{transport.accepted_time, temperature, liquid.absolute_pressure, liquid_volume,
        transport.new_control_volumes.at(c), ReactionVolumeClosure::ThermodynamicPredictor};
    environment.location = source_location(context, c);
    if (pool || capillary || sectional)
    {
        Sum gas_volume;
        for (size_t p = 0; p < np; ++p)
            if (cell.phases[p].thermodynamics->kind() == EOSKind::Gas)
                gas_volume += physical_volumes[p];
        environment.gasVolume = static_cast<double>(gas_volume.value());
    }

    ReactionContext reaction{catalog, initial, environment};
    const auto input =
        options.source ? options.source({reaction, cell, c, transport.cells[c]}, dt) : ReactionSourceInput{};
    if (!flow->options().qbmm_families.empty() || sectional)
        for (const auto& transfer : input.externalTransfers)
        {
            const auto phase = phase_for(transfer.species, transfer.phase, transfer.population);
            require(!qbmm_bound(phase) && !eqmom_bound(phase) && (!pool || phase != pool->phase_index()),
                "Chemistry reservoir transfers cannot touch a constructive population or designated gas pool.");
        }
    auto chemistry = advance_reactions(*options.mechanism, initial, environment, dt, input, options.integration);
    validate_liquid_inventory(chemistry.state);
    // Retain the actual chemistry kernel state for the first face stage.
    stage.post_chemistry.push_back(chemistry.state);
    auto caloric = cell;
    for (size_t p = 0; p < np; ++p)
    {
        // Preserve an available current guess for a newly created phase whose transported stock was empty.
        // Arriving transported phases already recovered their own T from transported U above.
        if (!(caloric.phases[p].temperature > 0))
        {
            const double guess = trial.cells[c].phases[p].temperature;
            if (guess > 0)
                caloric.phases[p].temperature = guess;
            else if (flow->options().thermal_mode == PhaseThermalMode::Equilibrium)
                caloric.phases[p].temperature = temperature;
        }
    }
    stage.caloric_guesses.push_back(std::move(caloric));
    const auto& raw = chemistry.localReceipt;
    require(raw.schemaFingerprint == catalog.fingerprint() &&
                raw.reactionHeatContributions.size() == options.mechanism->reactions().size(),
        "Local reaction receipt does not match the immutable mechanism/schema.");
    stage.post_chemistry_parts.push_back(raw.postSourceAmounts);
    for (const auto& change : raw.chemicalChanges)
    {
        // The receipt is sparse; an unbound zero compartment never reaches phase_for.
        if (change.moles != 0)
            stage.sums.add_material(c, phase_for(change.species, change.phase, change.population),
                catalog.index(change.species), change.moles);
    }
    book_chemistry_heat(c, chemistry, cell, liquid_volume, physical_volumes, stage.sums);
    for (const auto& transfer : chemistry.ledger.externalTransfers)
    {
        const auto p = phase_for(transfer.species, transfer.phase, transfer.population);
        stage.sums.add_material(c, p, catalog.index(transfer.species), transfer.moles);
        stage.sums.add_energy(c, p, transfer.energy);
        for (size_t axis = 0; axis < 3; ++axis)
            stage.sums.add_momentum(c, axis, transfer.momentum[axis]);
    }
    stage.gross_events[c] = gross_events(chemistry.ledger);
    stage.ledgers.push_back(std::move(chemistry.ledger));
}

void SourceEngine::prepare_chemistry_rate_state(const Solver::SourceStageContext& context, size_t c,
    Solver::CellState& cell, std::vector<double>& physical_volumes, double& liquid_volume) const
{
    const auto& catalog = options.mechanism->catalog();
    const auto& transport = context.transport;
    const auto& trial = context.thermodynamic_trial;
    const auto ns = catalog.species().size(), np = options.phases.size();
    const auto& pool = flow->options().qbmm_bulk_gas_pool;
    const bool capillary = qbmm_detail::active_capillarity(flow->options());
    const bool sectional = !flow->options().eqmom_families.empty();
    const bool kinetic = uses_qbmm_kinetic_transport(flow->options().qbmm_model);
    physical_volumes.resize(kinetic || pool || capillary || sectional ? np : 0);
    std::vector<std::optional<QbmmCapillaryFamilyState>> capillary_states(capillary ? np : 0);
    for (size_t p = 0; p < np; ++p)
    {
        cell.phase_numbers[p] = transport.cells[c].phases[p].population_number;
        if (qbmm_bound(p))
            cell.qbmm_shape.at(p) = transport.cells[c].phases[p].qbmm_shape;
        if (eqmom_bound(p))
            cell.eqmom_shape.at(p) = transport.cells[c].phases[p].eqmom_shape;
        auto& phase = cell.phases[p];
        Sum moles, phase_mass;
        for (size_t i = 0; i < ns; ++i)
        {
            moles += phase.moles.at(i);
            append_product(phase_mass, phase.moles[i], catalog.species()[i].molarMass);
        }
        if (moles.value() > 0)
        {
            // Rates see transported composition at the current thermal guess.
            // Recompute the EOS energy; transported U is exposed separately.
            if (!(phase.temperature > 0))
            {
                if (flow->options().thermal_mode == PhaseThermalMode::SeparatePhaseTemperatures)
                {
                    auto arriving = phase;
                    arriving.internal_energy = transport.cells[c].phases[p].internal_energy;
                    phase.temperature = recover_phase_temperatures(
                        std::vector{arriving}, arriving.internal_energy, PhaseThermalMode::SeparatePhaseTemperatures)
                                            .phases[0]
                                            .temperature;
                }
                else
                    for (const auto& other : trial.cells[c].phases)
                        if (other.temperature > 0)
                        {
                            phase.temperature = other.temperature;
                            break;
                        }
            }
            if (qbmm_detail::active_capillary_family(flow->options(), p))
            {
                auto& solved = capillary_states[p].emplace(qbmm_native_law_detail::capillary_family(
                    flow->options(), cell, p, phase.temperature, phase.absolute_pressure));
                phase.internal_energy = solved.total_internal_energy_J;
                physical_volumes[p] = solved.total_volume_m3;
                continue;
            }
            // Sectional rates use the transported count and shape at the bubble pressures.
            if (eqmom_bound(p))
                continue;
            std::vector<double> x(ns);
            for (size_t i = 0; i < ns; ++i)
                x[i] = double(phase.moles[i] / moles.value());
            const auto point = phase.thermodynamics->evaluate(phase.temperature, phase.absolute_pressure, x);
            phase.internal_energy = double(phase_mass.value() * point.internal_energy);
            if (!physical_volumes.empty())
                physical_volumes[p] = static_cast<double>(phase_mass.value() / point.density);
            if (p == options.liquid_phase)
                liquid_volume = static_cast<double>(phase_mass.value() / point.density);
            require(std::isfinite(phase.internal_energy), "Rate-state phase energy overflow.");
        }
        else
        {
            phase.temperature = 0;
            phase.internal_energy = 0;
        }
    }
    if (sectional)
    {
        physical_volumes = eqmom_native_detail::refresh_rate_volumes(flow->options(), cell);
        liquid_volume = physical_volumes.at(options.liquid_phase);
    }
    if (kinetic)
        qbmm_native_law_detail::evaluate_kinetic_closure(flow->options(), *flow->mesh(), cell,
            transport.new_control_volumes.at(c), physical_volumes, source_location(context, c), capillary_states);
}

void SourceEngine::book_chemistry_heat(size_t c, const ReactionAdvance& chemistry, const Solver::CellState& cell,
    double liquid_volume, std::span<const double> physical_volumes, Faces::LocalSourceAccumulator& sums) const
{
    const auto& raw = chemistry.localReceipt;
    const auto& pool = flow->options().qbmm_bulk_gas_pool;
    const auto np = options.phases.size();
    Sum declared_heat;
    declared_heat.append(detail::binary64::storage_sum(raw.externalHeat));
    for (const auto& heat : raw.reactionHeatContributions)
        declared_heat.append(detail::binary64::storage_sum(heat));

    if (options.partition_heat)
    {
        // Declare original channels before custom double allocation. Later cancellation must not hide loss.
        for (const auto part : raw.externalHeat)
            sums.declare_energy(c, part);
        for (const auto& heat : raw.reactionHeatContributions)
            for (const auto part : heat)
                sums.declare_energy(c, part);
        const double heat = static_cast<double>(declared_heat.value());
        require(std::isfinite(heat) && (declared_heat.value() == 0 || heat != 0),
            "Heat allocation input is not representable.");
        const auto parts = options.partition_heat(heat, chemistry.ledger, cell);
        require(parts.size() == np, "Heat allocation must match physical phases.");
        Sum allocated, scale;
        for (size_t p = 0; p < np; ++p)
        {
            require(std::isfinite(parts[p]), "Phase heat allocation is nonfinite.");
            sums.add_allocated_energy(c, p, parts[p]);
            allocated += parts[p];
            scale += std::abs(parts[p]);
        }
        for (const double term : declared_heat.components())
            allocated += -term;
        require(std::abs(allocated.value()) <=
                    64 * std::numeric_limits<double>::epsilon() * (scale.value() + std::abs(declared_heat.value())),
            "Phase heat allocation does not conserve its original budget.");
    }
    else
    {
        size_t heat_phase = options.heat_phase;
        if (pool && heat_phase == options.liquid_phase && liquid_volume == 0)
        {
            const auto& roles = flow->options().phase_roles;
            std::optional<size_t> occupied_gas;
            for (size_t p = 0; p < np; ++p)
                if (physical_volumes[p] > 0 && cell.phases[p].thermodynamics->kind() == EOSKind::Gas &&
                    (!occupied_gas || std::tie(roles[p].role, roles[p].identity) <
                                          std::tie(roles[*occupied_gas].role, roles[*occupied_gas].identity)))
                    occupied_gas = p;
            require(occupied_gas.has_value(), "A dry mixture needs an occupied gas phase for heating.");
            heat_phase = *occupied_gas;
        }
        for (const auto part : raw.externalHeat)
            sums.add_energy(c, heat_phase, part);
        for (const auto& heat : raw.reactionHeatContributions)
            for (const auto part : heat)
                sums.add_energy(c, heat_phase, part);
    }
}

std::vector<double> SourceEngine::gross_events(const SpeciesSourceLedger& ledger) const
{
    const auto& catalog = options.mechanism->catalog();
    const size_t nr = options.mechanism->reactions().size(), np = options.phases.size(), ns = catalog.species().size();
    const size_t material = 2 * nr, energy = material + 2 * np * ns, momentum = energy + 2 * np;
    const size_t heat = momentum + 6 * np;
    std::vector<Sum> events(heat + 4);
    for (size_t r = 0; r < nr; ++r)
    {
        events[r] += ledger.forwardReactionExtents.at(r);
        events[nr + r] += ledger.reverseReactionExtents.at(r);
    }
    auto add_signed = [&](size_t offset, double value) { events[offset + (value < 0 ? 1 : 0)] += std::abs(value); };
    for (const auto& transfer : ledger.externalTransfers)
    {
        const auto p = phase_for(transfer.species, transfer.phase, transfer.population);
        add_signed(material + 2 * (p * ns + catalog.index(transfer.species)), transfer.moles);
        add_signed(energy + 2 * p, transfer.energy);
        for (size_t axis = 0; axis < 3; ++axis)
            add_signed(momentum + 6 * p + 2 * axis, transfer.momentum[axis]);
    }
    add_signed(heat, ledger.externalHeat);
    add_signed(heat + 2, ledger.reactionHeat);
    std::vector<double> result(events.size());
    for (size_t i = 0; i < events.size(); ++i)
    {
        result[i] = double(events[i].value());
        require(std::isfinite(result[i]) && result[i] >= 0, "Source event convergence packet overflow.");
    }
    return result;
}
} // namespace SimpleFluid::Reacting::reacting_mixture_detail
