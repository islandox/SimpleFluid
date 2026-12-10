/** @file ReactingMixtureCoupler.cc
 * @brief Transport-first chemistry and immutable low-Mach source transactions.
 */
#include "solvers/ReactingMixtureCoupler.hh"
#include "MoM/QbmmLawInputs.hh"
#include "MoM/QbmmPopulationLawAdapters.hh"
#include "MoM/details/QbmmPopulationEvents.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/details/LowMachConditionedThermal.hh"
#include "solvers/details/LowMachFaceSourceComposition.hh"
#include "solvers/details/LowMachPopulationSource.hh"
#include "solvers/details/LowMachQbmmConfiguration.hh"
#include "solvers/details/LowMachQbmmControllerRestart.hh"
#include "solvers/details/LowMachQbmmLawInputs.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "solvers/details/LowMachVentedSurface.hh"
#include "solvers/details/ReactingCoupledRestart.hh"
#include "solvers/details/ReactingEqmomSources.hh"
#include "solvers/details/ReactingVentedSurface.hh"
#include "solvers/details/ReactingVesselThermal.hh"
#include "utils/details/Binary64Arithmetic.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <locale>
#include <new>
#include <set>
#include <sstream>
#include <tuple>
#include <utility>

namespace SimpleFluid::Reacting
{
namespace
{
using Sum = detail::CompensatedSum<double>;
using detail::binary64::append_product;
using detail::binary64::split_storage;
using Solver = LowMachMixtureSolver;
namespace Faces = low_mach_faces;
using qbmm_configuration_detail::capillary_transport_only;
using qbmm_configuration_detail::compartment;
using qbmm_configuration_detail::configure_qbmm_sources;
using qbmm_configuration_detail::passive_bulk_gas;
void require(bool valid, const char* message)
{
    if (!valid)
        throw std::invalid_argument(message);
}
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
void uniform_text(const Solver::Mesh& mesh, const std::string& text)
{
    collective_detail::collective_local_validation(mesh, "Reacting mixture schema length", [&]
        { require(text.size() <= size_t(std::numeric_limits<int>::max()), "Reacting configuration is too large."); });
    const int size = static_cast<int>(text.size());
    collective_detail::require_uniform_value(mesh, size, "Reacting mixture configuration length");
    std::vector<int> values, lower, upper;
    collective_detail::collective_local_validation(mesh, "Controller metadata buffers",
        [&]
        {
            values.assign(text.begin(), text.end());
            lower.resize(size);
            upper.resize(size);
        });
    if (size)
    {
        const auto comm = mesh.owned_cell_map()->getComm();
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, size, values.data(), lower.data());
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, size, values.data(), upper.data());
    }
    require(lower == upper, "Reacting mixture configuration must agree on every rank.");
}
bool identical_sources(std::span<const Solver::CellSources> a, std::span<const Solver::CellSources> b)
{
    if (a.size() != b.size())
        return false;
    for (size_t c = 0; c < a.size(); ++c)
    {
        if (a[c].species_moles != b[c].species_moles || a[c].internal_energy != b[c].internal_energy ||
            a[c].population_number_changes != b[c].population_number_changes ||
            a[c].qbmm_shape_changes != b[c].qbmm_shape_changes || a[c].impulse_parts != b[c].impulse_parts)
            return false;
        for (size_t axis = 0; axis < 3; ++axis)
            if (a[c].momentum.component(axis) != b[c].momentum.component(axis))
                return false;
    }
    return true;
}
// Preallocate both object storage and its shared control block inside a local fence.
// Moved constructor inputs then enter the adapter's own communicating constructor without a rank-local allocation.
struct FaceStageStorage
{
    using Adapter = Faces::LowMachFaceTransportAdapter;
    alignas(Adapter) std::byte memory[sizeof(Adapter)];
    Adapter* value = nullptr;
    ~FaceStageStorage()
    {
        if (value)
            value->~Adapter();
    }
};

struct SourceEngine
{
    std::shared_ptr<Solver> flow;
    ReactingMixtureOptions options;
    std::vector<std::shared_ptr<const Faces::LowMachFaceTransportAdapter>> face_stages;
    std::shared_ptr<const InterphaseConfiguration> thermal_configuration;
    struct QbmmStage
    {
        std::vector<std::vector<std::optional<QbmmQuadrature>>> pre_material;
        Solver::QbmmSourceCells cells;
        std::vector<std::vector<double>> number_changes;
    };
    struct Prepared
    {
        Solver::SourceStageResult result;
        std::vector<SpeciesSourceLedger> ledgers;
        std::vector<std::shared_ptr<const Faces::Receipt>> face_receipts;
        std::vector<CellSpeciesState> post_faces;
        std::vector<MixturePopulationEventReceipt> population_events;
        std::size_t maximum_qbmm_source_substeps = 0, qbmm_source_substep_retries = 0;
    };
    void validate_liquid_inventory(const CellSpeciesState& state) const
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

    CellSpeciesState species(const Solver::CellState& cell) const
    {
        const auto& catalog = options.mechanism->catalog();
        CellSpeciesState result(catalog);
        for (size_t p = 0; p < options.phases.size(); ++p)
        {
            if (passive_bulk_gas(*flow, p))
                continue;
            const auto& binding = options.phases[p];
            if (binding.phase == SpeciesPhase::Dispersed && !binding.population.empty())
                result.dispersedPopulations.push_back(
                    {binding.population, std::vector<double>(catalog.species().size())});
            require(
                cell.phases[p].moles.size() == catalog.species().size(), "Phase composition has wrong species size.");
            for (size_t i = 0; i < catalog.species().size(); ++i)
                result.set_amount(catalog, catalog.species()[i].id, compartment(binding, i), cell.phases[p].moles[i],
                    binding.population);
        }
        result.validate(catalog);
        validate_liquid_inventory(result);
        return result;
    }

    size_t phase_for(SpeciesId species_id, SpeciesPhase phase, const std::string& population) const
    {
        const auto i = options.mechanism->catalog().index(species_id);
        for (size_t p = 0; p < options.phases.size(); ++p)
            if (!passive_bulk_gas(*flow, p) && compartment(options.phases[p], i) == phase &&
                options.phases[p].population == population)
                return p;
        throw std::invalid_argument("External transfer references an unbound physical compartment.");
    }

    double physical_material_amount(const CellSpeciesState& material, const Solver::TransportCellInventory& transported,
        size_t phase, size_t species) const
    {
        if (passive_bulk_gas(*flow, phase))
            return transported.phases[phase].moles[species];
        const auto& catalog = options.mechanism->catalog();
        const auto& binding = options.phases[phase];
        return material.amount(
            catalog, catalog.species()[species].id, compartment(binding, species), binding.population);
    }

    bool qbmm_bound(size_t phase) const
    {
        const auto& families = flow->options().qbmm_families;
        return !families.empty() && bool(families.at(phase));
    }

    bool eqmom_bound(size_t phase) const
    {
        const auto& families = flow->options().eqmom_families;
        return !families.empty() && bool(families.at(phase));
    }

    static QbmmCellView qbmm_view(const QbmmPopulationSchema& family, const CellSpeciesState& state,
        const Solver::TransportPhaseInventory& before)
    {
        const auto row =
            std::ranges::find(state.dispersedPopulations, family.population(), &SpeciesPopulationState::id);
        require(row != state.dispersedPopulations.end() && before.population_number && before.qbmm_shape,
            "Transported QBMM family is missing material, count or shape.");
        return {family.population(), state.schemaFingerprint, row->amounts, *before.population_number,
            *before.qbmm_shape, family.fingerprint()};
    }

    void prepare_chemistry(
        const Solver::SourceStageContext& context, Faces::LocalChemistryStage& stage, QbmmStage& qbmm) const
    {
        const auto& catalog = options.mechanism->catalog();
        const auto& transport = context.transport;
        const auto& trial = context.thermodynamic_trial;
        const double dt = transport.time_step;
        const auto ns = catalog.species().size(), np = options.phases.size();
        require(
            transport.cells.size() == trial.cells.size() && transport.cells.size() == flow->mesh()->num_owned_cells(),
            "Transport/source cell counts do not agree.");
        const auto& pool = flow->options().qbmm_bulk_gas_pool;
        const bool capillary = qbmm_detail::active_capillarity(flow->options());
        const bool sectional = !flow->options().eqmom_families.empty();
        stage.sums.reset(transport.cells.size(), np, ns);
        stage.gross_events.resize(transport.cells.size());
        stage.ledgers.reserve(transport.cells.size());
        stage.post_chemistry.reserve(transport.cells.size());
        stage.post_chemistry_parts.reserve(transport.cells.size());
        stage.caloric_guesses.reserve(transport.cells.size());
        for (size_t c = 0; c < transport.cells.size(); ++c)
        {
            auto cell = trial.cells.at(c);
            require(transport.cells[c].phases.size() == np && cell.phases.size() == np,
                "Transport/source physical phase counts do not agree.");
            cell.phase_numbers.resize(np);
            for (size_t p = 0; p < np; ++p)
                cell.phases[p].moles = transport.cells[c].phases[p].moles;
            const auto initial = species(cell);
            const bool kinetic = uses_qbmm_kinetic_transport(flow->options().qbmm_model);
            std::vector<double> physical_volumes(kinetic || pool || capillary || sectional ? np : 0);
            std::vector<std::optional<QbmmCapillaryFamilyState>> capillary_states(capillary ? np : 0);
            double liquid_volume = 0;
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
                            phase.temperature = recover_phase_temperatures(std::vector{arriving},
                                arriving.internal_energy, PhaseThermalMode::SeparatePhaseTemperatures)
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
                    transport.new_control_volumes.at(c), physical_volumes, source_location(context, c),
                    capillary_states);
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
            ReactionEnvironment environment{transport.accepted_time, temperature, liquid.absolute_pressure,
                liquid_volume, transport.new_control_volumes.at(c), ReactionVolumeClosure::ThermodynamicPredictor};
            environment.location = source_location(context, c);
            if (pool || capillary)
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
            auto chemistry =
                advance_reactions(*options.mechanism, initial, environment, dt, input, options.integration);
            validate_liquid_inventory(chemistry.state);
            // Retain actual pure-kernel state for the first face stage, not an endpoint reconstruction.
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
            Sum declared_heat;
            declared_heat.append(detail::binary64::storage_sum(raw.externalHeat));
            for (const auto& heat : raw.reactionHeatContributions)
                declared_heat.append(detail::binary64::storage_sum(heat));

            if (options.partition_heat)
            {
                // Declare original channels before custom double allocation. Later cancellation must not hide loss.
                for (const auto part : raw.externalHeat)
                    stage.sums.declare_energy(c, part);
                for (const auto& heat : raw.reactionHeatContributions)
                    for (const auto part : heat)
                        stage.sums.declare_energy(c, part);
                const double heat = static_cast<double>(declared_heat.value());
                require(std::isfinite(heat) && (declared_heat.value() == 0 || heat != 0),
                    "Heat allocation input is not representable.");
                const auto parts = options.partition_heat(heat, chemistry.ledger, cell);
                require(parts.size() == np, "Heat allocation must match physical phases.");
                Sum allocated, scale;
                for (size_t p = 0; p < np; ++p)
                {
                    require(std::isfinite(parts[p]), "Phase heat allocation is nonfinite.");
                    stage.sums.add_allocated_energy(c, p, parts[p]);
                    allocated += parts[p];
                    scale += std::abs(parts[p]);
                }
                for (const double term : declared_heat.components())
                    allocated += -term;
                require(std::abs(allocated.value()) <= 64 * std::numeric_limits<double>::epsilon() *
                                                           (scale.value() + std::abs(declared_heat.value())),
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
                    stage.sums.add_energy(c, heat_phase, part);
                for (const auto& heat : raw.reactionHeatContributions)
                    for (const auto part : heat)
                        stage.sums.add_energy(c, heat_phase, part);
            }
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
    }

    Solver::CellState material_guess(const Solver::CellState& guess, const Solver::TransportCellInventory& transported,
        const CellSpeciesState& material) const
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

    std::vector<double> qbmm_phase_volumes(
        Solver::CellState& guess, std::vector<std::optional<QbmmCapillaryFamilyState>>& capillary_states) const
    {
        const auto& catalog = options.mechanism->catalog();
        if (qbmm_detail::active_capillarity(flow->options()))
            capillary_states.resize(guess.phases.size());
        const auto available =
            std::ranges::find_if(guess.phases, [](const auto& phase) { return phase.temperature > 0; });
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

    void refresh_source_thermodynamics(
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

    void add_material(size_t c, size_t p, size_t s, double amount, std::vector<Faces::MolarTerm>& terms,
        Faces::LocalSourceAccumulator& sums) const
    {
        const auto& binding = options.phases[p];
        terms.push_back(
            {options.mechanism->catalog().species()[s].id, {compartment(binding, s), binding.population}, amount});
        sums.add_material(c, p, s, amount);
    }

    QbmmCellView qbmm_predecessor(const QbmmPopulationSchema& family, const CellSpeciesState& material,
        const Solver::TransportPhaseInventory& before, const Faces::RawAmounts& raw_material) const
    {
        const auto& catalog = options.mechanism->catalog();
        const auto pre = qbmm_view(family, material, before);
        require(std::ranges::equal(pre.species_moles, before.moles),
            "An upstream material stage changed a QBMM family without a paired allocation.");
        for (size_t s = 0; s < before.moles.size(); ++s)
        {
            const auto slot = Faces::raw_amount_slot(
                catalog, material, catalog.species()[s].id, {SpeciesPhase::Dispersed, family.population()});
            const auto& parts = raw_material.at(slot);
            qbmm_detail::SourceReceiptSum change;
            for (const double part : split_qbmm_stock(parts))
                change += part;
            change += -before.moles[s];
            require(change.value() == 0, "An upstream raw material stage changed a QBMM family.");
        }
        return pre;
    }

    struct QbmmRateState
    {
        Solver::CellState guess;
        std::vector<double> phase_volumes;
        std::vector<std::optional<QbmmCapillaryFamilyState>> capillary;
        double bulk_volume, gas_fraction;
        ReactionLocation location;
        std::optional<std::vector<double>> carrier_liquid_dissolved_moles;
        std::optional<QbmmBulkGasPoolState> pool;
    };

    QbmmRateState qbmm_rate_state(const Solver::SourceStageContext& context, size_t c,
        const Solver::CellState& caloric_guess, const Solver::TransportCellInventory& predecessor,
        const CellSpeciesState& material) const
    {
        auto guess = material_guess(caloric_guess, predecessor, material);
        std::vector<std::optional<QbmmCapillaryFamilyState>> capillary;
        auto phase_volumes = qbmm_phase_volumes(guess, capillary);
        const double bulk_volume = context.transport.new_control_volumes.at(c);
        const auto location = source_location(context, c);
        if (uses_qbmm_kinetic_transport(flow->options().qbmm_model))
            qbmm_native_law_detail::evaluate_kinetic_closure(
                flow->options(), *flow->mesh(), guess, bulk_volume, phase_volumes, location, capillary);
        const bool joint = options.qbmm_population && options.qbmm_population->evaluate_joint;
        double gas_fraction;
        if (joint || flow->options().qbmm_bulk_gas_pool || !capillary.empty())
        {
            // The frozen gas fraction must not depend on physical phase slots.
            gas_fraction = qbmm_native_law_detail::kinetic_gas_fraction(guess, phase_volumes, bulk_volume);
        }
        else
        {
            double gas_volume = 0;
            for (size_t p = 0; p < phase_volumes.size(); ++p)
                if (guess.phases[p].thermodynamics->kind() == EOSKind::Gas)
                    gas_volume += phase_volumes[p];
            gas_fraction = gas_volume / bulk_volume;
        }
        std::optional<std::vector<double>> dissolved;
        if (phase_volumes[options.liquid_phase] > 0)
        {
            const auto& catalog = options.mechanism->catalog();
            dissolved.emplace(catalog.species().size());
            for (size_t s = 0; s < dissolved->size(); ++s)
            {
                const auto species = catalog.species()[s].id;
                if (catalog.allows(species, SpeciesPhase::Dissolved))
                    (*dissolved)[s] = material.amount(catalog, species, SpeciesPhase::Dissolved);
            }
        }
        std::optional<QbmmBulkGasPoolState> pool;
        if (const auto& binding = flow->options().qbmm_bulk_gas_pool)
        {
            const auto p = binding->phase_index();
            const double volume = phase_volumes[p];
            pool.emplace(make_qbmm_bulk_gas_pool_state(
                *binding, material, volume, volume > 0 ? std::optional{guess.phases[p].temperature} : std::nullopt));
        }
        return {std::move(guess), std::move(phase_volumes), std::move(capillary), bulk_volume, gas_fraction, location,
            std::move(dissolved), std::move(pool)};
    }

    QbmmLawInputs qbmm_source_inputs(const QbmmPopulationSchema& family, size_t p, const QbmmCellView& pre,
        const QbmmQuadrature& quadrature, const QbmmRateState& rate, double dt) const
    {
        std::optional<double> specific_volume, temperature, liquid_volume, liquid_temperature;
        const auto* capillary = !rate.capillary.empty() && rate.capillary[p] ? &*rate.capillary[p] : nullptr;
        if (quadrature.status != InversionStatus::Absent)
        {
            if (!capillary)
            {
                specific_volume = qbmm_detail::product({rate.phase_volumes[p]}, family.scaled_mass(pre.species_moles),
                    qbmm_reconstruction_tolerance, family.mass_scale_kg());
            }
            temperature = rate.guess.phases[p].temperature;
        }
        const auto& liquid = rate.guess.phases[options.liquid_phase];
        const double physical_liquid_volume = rate.phase_volumes[options.liquid_phase];
        if (physical_liquid_volume > 0)
        {
            liquid_volume = physical_liquid_volume;
            liquid_temperature = liquid.temperature;
        }
        else if (rate.pool)
            liquid_volume = 0;
        const auto drift = qbmm_native_law_detail::mean_drift_velocity(rate.guess, p);
        QbmmFrozenLawState frozen{quadrature,
            capillary ? QbmmGeometryView{} : qbmm_geometry(family, pre, rate.bulk_volume, specific_volume),
            pre.species_moles, rate.bulk_volume, rate.phase_volumes[p], rate.guess.phases[p].absolute_pressure,
            temperature, dt, rate.gas_fraction, qbmm_phase_concentrations(liquid.moles, physical_liquid_volume),
            liquid_temperature, {drift.component(0), drift.component(1), drift.component(2)}, rate.location,
            liquid_volume, rate.carrier_liquid_dissolved_moles};
        frozen.capillary = capillary;
        return rate.pool ? make_qbmm_law_inputs(family, std::move(frozen), *rate.pool)
                         : make_qbmm_law_inputs(family, std::move(frozen));
    }

    struct QbmmSourceRetry : std::runtime_error
    {
        using std::runtime_error::runtime_error;
    };

    struct QbmmSourceStep
    {
        double time, duration;
        size_t index = 0;
        bool adaptive = false, provisional = false, validate_only = false, freeze_capillarity = false;
    };

    QbmmLawInputs checked_qbmm_source_inputs(const QbmmPopulationSchema& family, size_t p, const QbmmCellView& pre,
        const QbmmQuadrature& quadrature, const QbmmRateState& rate, const QbmmSourceStep& step) const
    {
        try
        {
            return qbmm_source_inputs(family, p, pre, quadrature, rate, step.duration);
        }
        catch (const std::invalid_argument& error)
        {
            if (step.provisional)
                throw QbmmSourceRetry(error.what());
            throw;
        }
    }

    static void validate_qbmm_gate(
        const QbmmPopulationSchema& family, const QbmmApplicabilityEvaluation& evaluation, bool provisional)
    {
        if (evaluation.gate_passed)
            return;
        const auto message = "QBMM family '" + family.population() + "' law '" + evaluation.metadata.identity +
                             "' is outside its declared applicability or lacks a required input.";
        if (provisional)
            throw QbmmSourceRetry(message);
        throw std::invalid_argument(message);
    }

    struct JointEventRow
    {
        size_t phase;
        std::vector<QbmmEventOperation> operations;
        bool pool_law_evaluated;
    };

    std::vector<JointEventRow> evaluate_joint_qbmm(const Solver::SourceStageContext& context, size_t c,
        const QbmmSourceStep& step, const Solver::TransportCellInventory& predecessor, const QbmmRateState& rate,
        const CellSpeciesState& material, const Faces::RawAmounts& raw_material,
        std::span<const std::optional<QbmmQuadrature>> quadratures) const
    {
        const auto& transport = context.transport;
        const auto& families = flow->options().qbmm_families;
        std::vector<size_t> phases;
        phases.reserve(families.size());
        for (size_t p = 0; p < families.size(); ++p)
            if (families[p])
                phases.push_back(p);
        std::ranges::sort(phases, {}, [&](size_t p) -> const std::string& { return families[p]->population(); });
        std::vector<QbmmLawInputs> inputs;
        std::vector<std::vector<QbmmApplicabilityEvaluation>> applicability(families.size());
        std::vector<MixtureQbmmFamilyInput> rows;
        inputs.reserve(phases.size());
        rows.reserve(phases.size());
        std::vector<bool> active_pool_laws;
        bool any_dryout = false;
        for (const size_t p : phases)
        {
            const auto& family = *families[p];
            const auto& before = predecessor.phases[p];
            const auto pre = step.provisional ? qbmm_view(family, material, before)
                                              : qbmm_predecessor(family, material, before, raw_material);
            const auto& quadrature = *quadratures[p];
            const auto& input = inputs.emplace_back(checked_qbmm_source_inputs(family, p, pre, quadrature, rate, step));
            const bool occupied = quadrature.status != InversionStatus::Absent;
            bool scoped = false, active = false, pool_active = false;
            for (const auto& law : family.closure_versions().laws)
                if (!qbmm_is_transport_law(law))
                {
                    scoped = true;
                    const bool dryout = input.carrier_liquid_volume_m3 == 0.0 && qbmm_uses_carrier_liquid(law);
                    any_dryout = any_dryout || dryout;
                    const bool ready = !dryout && (occupied || !law.requires_population);
                    active = active || ready;
                    pool_active = pool_active || (ready && law.kind == QbmmLawKind::BulkGasConversion);
                    auto& observed = applicability[p].emplace_back(evaluate_qbmm_applicability(law, input));
                    validate_qbmm_gate(family, observed, step.provisional);
                }
            rows.push_back({family, p, input, applicability[p], !scoped || active});
            active_pool_laws.push_back(pool_active);
        }
        if (step.validate_only)
            return {};
        const bool invoke = !any_dryout || std::ranges::any_of(rows, &MixtureQbmmFamilyInput::events_allowed);
        auto operations = invoke ? options.qbmm_population->evaluate_joint(
                                       {rows, material, c, transport.stage, step.duration, step.time})
                                 : std::vector<std::vector<QbmmEventOperation>>(rows.size());
        require(operations.size() == rows.size(), "Joint QBMM evaluation must return one event row per bound family.");
        std::vector<JointEventRow> events;
        events.reserve(rows.size());
        for (size_t i = 0; i < rows.size(); ++i)
        {
            require(rows[i].events_allowed || operations[i].empty(),
                "Joint QBMM events require an active population law when the family or carrier is absent.");
            events.push_back({rows[i].phase, std::move(operations[i]), invoke && active_pool_laws[i]});
        }
        return events;
    }

    struct QbmmSourceStepResult
    {
        FrozenMaterialSourceTail tail;
        std::optional<FrozenCapillaryStep> capillary;
        std::vector<std::optional<Solver::QbmmSourceReceipt>> cells;
        std::vector<Faces::MolarTerm> terms;
        std::vector<size_t> term_phases;
        std::vector<std::array<double, 3>> reservoir_impulses;
        std::vector<qbmm_event_detail::StageMomentChanges> moment_changes;
    };

    // Split the solver's existing wide predecessor storage at the equation boundary.
    // Rounding a component alone could erase a donor deficit or a retained credit.
    static qbmm_event_detail::RawSpeciesRow split_qbmm_stock(const qbmm_event_detail::RawSpeciesStorage& stock)
    {
        qbmm_event_detail::RawSpeciesRow result;
        for (size_t i = 0; i < stock.size(); ++i)
        {
            const auto [high, low] = split_storage(stock[i]);
            result[2 * i] = high;
            result[2 * i + 1] = low;
        }
        return result;
    }

    QbmmSourceStepResult apply_qbmm_step(const Solver::SourceStageContext& context, size_t c,
        const QbmmSourceStep& step, const Solver::CellState& caloric_guess,
        const Solver::TransportCellInventory& predecessor, std::span<const std::optional<QbmmQuadrature>> quadratures,
        CellSpeciesState& material, Faces::RawAmounts& raw_material, std::span<double> number_changes = {}) const
    {
        const auto& transport = context.transport;
        const auto& catalog = options.mechanism->catalog();
        const auto& families = flow->options().qbmm_families;
        Faces::validate_raw_inventory(catalog, material, raw_material);
        QbmmSourceStepResult result;
        auto& tail = result.tail;
        result.cells.resize(families.size());
        if (step.adaptive && !step.validate_only)
            result.moment_changes.resize(families.size());
        const auto material_term = [&](size_t p, size_t s, double amount)
        {
            const auto& binding = options.phases[p];
            result.terms.push_back({catalog.species()[s].id, {compartment(binding, s), binding.population}, amount});
            result.term_phases.push_back(p);
        };
        const std::vector<MaterialTransferSlot>* slots = nullptr;
        if (options.qbmm_population && options.qbmm_population->transfers)
        {
            require(thermal_configuration && !thermal_configuration->stages.empty(),
                "QBMM paired material is missing its frozen thermal configuration.");
            tail.paired_stage = thermal_configuration->stages.size() - 1;
            slots = &thermal_configuration->stages.back().material;
            tail.paired_amounts.resize(slots->size());
        }
        if (step.freeze_capillarity)
        {
            result.capillary.emplace();
            result.capillary->stage = tail.paired_stage.value_or(thermal_configuration->stages.size());
            if (step.adaptive)
                result.capillary->substep = step.index;
        }
        const bool joint = options.qbmm_population && options.qbmm_population->evaluate_joint;
        const auto make_rate = [&]
        {
            try
            {
                return qbmm_rate_state(context, c, caloric_guess, predecessor, material);
            }
            catch (const std::invalid_argument& error)
            {
                if (step.provisional)
                    throw QbmmSourceRetry(error.what());
                throw;
            }
        };
        std::optional<QbmmRateState> rate;
        std::vector<JointEventRow> joint_events;
        if (joint)
        {
            const auto joint_rate = make_rate();
            joint_events =
                evaluate_joint_qbmm(context, c, step, predecessor, joint_rate, material, raw_material, quadratures);
            if (step.validate_only)
                return result;
        }
        const auto& pool = flow->options().qbmm_bulk_gas_pool;
        const size_t phase_count = joint ? joint_events.size() : families.size();
        struct FamilyBatch
        {
            size_t phase;
            QbmmCellView predecessor;
            QbmmEventBatch batch;
            bool pool_law_evaluated = false;
            std::vector<bool> pool_event_authority;
        };
        std::vector<FamilyBatch> batches;
        batches.reserve(phase_count);
        const auto liquid_end = material.amounts.begin() + 2 * catalog.species().size();
        const bool dryout =
            pool && std::ranges::none_of(material.amounts.begin(), liquid_end, [](double n) { return n > 0; });
        for (size_t i = 0; i < phase_count; ++i)
        {
            const size_t p = joint ? joint_events[i].phase : i;
            if (!families[p])
                continue;
            const auto& family = *families[p];
            const auto& before = predecessor.phases[p];
            const auto pre = joint || step.provisional ? qbmm_view(family, material, before)
                                                       : qbmm_predecessor(family, material, before, raw_material);
            auto& row = batches.emplace_back(
                FamilyBatch{p, pre, {family.fingerprint(), step.index, step.duration, {}}, false, {}});
            auto& pool_active = row.pool_law_evaluated;
            const auto add_events = [&](const auto& metadata, auto operations, bool authorizes_pool)
            {
                for (auto& operation : operations)
                {
                    row.batch.events.push_back({metadata.identity, metadata.revision, std::move(operation)});
                    if (pool)
                        row.pool_event_authority.push_back(authorizes_pool);
                }
            };
            if (joint)
            {
                const auto& metadata = options.qbmm_population->metadata;
                pool_active = joint_events[i].pool_law_evaluated;
                add_events(metadata, std::move(joint_events[i].operations), pool_active);
            }
            else if (options.qbmm_population)
            {
                const auto& provider = *options.qbmm_population;
                const auto& quadrature = *quadratures[p];
                const bool occupied = quadrature.status != InversionStatus::Absent;
                const auto in_scope = [&](const QbmmLawMetadata& law)
                {
                    return !qbmm_is_transport_law(law) && (occupied || !law.requires_population) &&
                           (!dryout || !qbmm_uses_carrier_liquid(law));
                };
                const auto& declared = family.closure_versions().laws;
                const bool scoped =
                    std::ranges::any_of(declared, [](const auto& law) { return !qbmm_is_transport_law(law); });
                const bool integrated = provider.evaluate && (!scoped || std::ranges::any_of(declared, in_scope));
                const auto selected = [&](const auto& law)
                { return in_scope(law->metadata) && family.declares_law(law->metadata); };
                if (integrated || std::ranges::any_of(provider.laws, selected))
                {
                    if (!rate)
                        rate.emplace(make_rate());
                    const auto inputs = checked_qbmm_source_inputs(family, p, pre, quadrature, *rate, step);
                    for (const auto& metadata : declared)
                        if (in_scope(metadata) && metadata.gate == QbmmApplicabilityGate::RejectOutside)
                            validate_qbmm_gate(family, evaluate_qbmm_applicability(metadata, inputs), step.provisional);
                    if (step.validate_only)
                        continue;
                    if (integrated)
                    {
                        pool_active = std::ranges::any_of(declared, [&](const auto& law)
                            { return in_scope(law) && law.kind == QbmmLawKind::BulkGasConversion; });
                        auto operations = provider.evaluate({family, p, c, quadrature, material, rate->phase_volumes,
                            rate->guess.phases, transport.stage, step.duration, step.time, &inputs});
                        add_events(provider.metadata, std::move(operations), pool_active);
                    }
                    for (const auto& law : provider.laws)
                    {
                        if (!selected(law))
                            continue;
                        const bool converts_pool = law->metadata.kind == QbmmLawKind::BulkGasConversion;
                        pool_active = pool_active || converts_pool;
                        add_events(law->metadata, law->evaluate(inputs), converts_pool);
                    }
                }
            }
        }
        if (step.validate_only)
            return result;

        const auto reject_advance = [&](std::string_view population, QbmmEventStatus status,
                                        std::optional<size_t> failed_event, const std::string& diagnostic)
        {
            const auto message = "QBMM population event rejected for " + std::string(population) + ". " + diagnostic;
            using Status = QbmmEventStatus;
            if (step.adaptive && (status == Status::SpeciesDonorOverdraw || status == Status::CountDonorOverdraw ||
                                     status == Status::UnrepresentableEndpoint ||
                                     (status == Status::InconsistentEndpoint && !failed_event)))
                throw QbmmSourceRetry(message);
            throw std::invalid_argument(message);
        };
        std::optional<QbmmJointPopulationEndpoint> joint_endpoint;
        const qbmm_event_detail::RawSpeciesView equation_stocks{raw_material, &split_qbmm_stock};
        qbmm_event_detail::RawSpeciesStocks joint_stocks;
        std::vector<QbmmEventMoments> joint_moments;
        if (pool)
        {
            std::vector<QbmmFamilyEventInput> inputs;
            inputs.reserve(batches.size());
            std::vector<qbmm_event_detail::StageMomentChanges> adaptive_moments(step.adaptive ? batches.size() : 0);
            joint_moments.resize(batches.size());
            for (const auto& row : batches)
                inputs.push_back({*families[row.phase], row.predecessor, row.batch});
            auto advance = qbmm_event_detail::advance_joint_with_raw_species(
                material, inputs, *pool, equation_stocks, joint_stocks, adaptive_moments, joint_moments);
            if (!advance.endpoint)
                reject_advance(
                    advance.failed_family ? inputs[*advance.failed_family].schema.population() : "joint stage",
                    advance.status, advance.failed_event, advance.diagnostic);
            joint_endpoint = std::move(advance.endpoint);
            for (size_t i = 0; i < adaptive_moments.size(); ++i)
                result.moment_changes[batches[i].phase] = std::move(adaptive_moments[i]);
        }
        for (size_t i = 0; i < batches.size(); ++i)
        {
            const auto& row = batches[i];
            const auto p = row.phase;
            const auto& family = *families[p];
            QbmmPopulationAdvance advance;
            if (!joint_endpoint)
            {
                advance = qbmm_event_detail::advance_with_raw_species(family, material, row.predecessor, row.batch,
                    equation_stocks, step.adaptive ? &result.moment_changes[p] : nullptr);
                if (!advance.endpoint)
                    reject_advance(family.population(), advance.status, advance.failed_event, advance.diagnostic);
            }
            auto& events = joint_endpoint ? joint_endpoint->families[i].receipts : advance.endpoint->receipts;
            const auto count = joint_endpoint ? joint_endpoint->families[i].count : advance.endpoint->count;
            const auto shape = joint_endpoint ? joint_endpoint->families[i].shape : advance.endpoint->shape;
            const auto& moments = joint_endpoint ? joint_moments[i] : advance.endpoint->moment_change;
            auto& endpoint_species = joint_endpoint ? joint_endpoint->species : advance.endpoint->species;
            auto* capillary = result.capillary && qbmm_detail::active_capillary_family(flow->options(), p)
                                  ? &*result.capillary
                                  : nullptr;
            for (size_t e = 0; e < events.size(); ++e)
                for (size_t t = 0; t < events[e].transfers.size(); ++t)
                {
                    const auto& receipt = events[e].transfers[t];
                    const auto& transfer = receipt.transfer;
                    const auto* counterpart = std::get_if<QbmmPhaseExchange>(&transfer.counterpart);
                    std::vector<double> external;
                    if (!counterpart)
                        external.resize(transfer.moles.size());
                    for (size_t s = 0; s < transfer.moles.size(); ++s)
                    {
                        const auto amount = transfer.moles[s];
                        if (amount == 0)
                            continue;
                        const double family_amount = receipt.into_family ? amount : -amount;
                        material_term(p, s, family_amount);
                        if (!counterpart)
                        {
                            external[s] = family_amount;
                            continue;
                        }
                        require(slots, "QBMM paired material requires configured partial enthalpy transfer slots.");
                        const auto id = catalog.species()[s].id;
                        const auto other = phase_for(id, counterpart->phase, {});
                        if (counterpart->resolved_pool)
                            require(pool && other == pool->phase_index() && row.pool_event_authority[e],
                                "QBMM gas conversion requires a declared active pool law and the designated slot.");
                        require(
                            !qbmm_bound(other), "QBMM material counterparts must be unnamed physical compartments.");
                        const MaterialTransferSlot key{
                            id, receipt.into_family ? other : p, receipt.into_family ? p : other};
                        const auto i = std::ranges::find(*slots, key);
                        require(i != slots->end(), "QBMM paired material does not match a configured transfer slot.");
                        const auto slot = static_cast<size_t>(i - slots->begin());
                        auto& packets = tail.paired_amounts[slot];
                        if (capillary)
                            capillary->allocations.push_back({slot, packets.size(), capillary->endpoints.size(), e, t});
                        packets.push_back(amount);
                        material_term(other, s, -family_amount);
                    }
                    if (!counterpart)
                    {
                        const auto& reservoir = std::get<QbmmReservoirExchange>(transfer.counterpart);
                        tail.reservoirs.push_back({p, std::move(external), reservoir.energy_j});
                        result.reservoir_impulses.push_back(reservoir.momentum);
                    }
                }
            if (capillary)
                capillary->endpoints.push_back({p, count, shape, events});
            if (!number_changes.empty())
                number_changes[p] = qbmm_detail::source_receipt_number(moments[0]);
            const auto final = std::ranges::find(
                endpoint_species.dispersedPopulations, family.population(), &SpeciesPopulationState::id);
            require(final != endpoint_species.dispersedPopulations.end(), "Missing constructive QBMM family endpoint.");
            result.cells[p] = Solver::QbmmSourceReceipt{std::move(events), count, final->amounts, shape,
                family.fingerprint(), {moments[2], moments[3]}, {}, row.pool_law_evaluated};
        }
        if (joint_endpoint)
        {
            // Keep the compensated joint stock in the same raw inventory used by every source step.
            require(joint_stocks.size() == raw_material.size(), "Joint QBMM raw stock layout differs.");
            for (size_t i = 0; i < raw_material.size(); ++i)
            {
                const auto [high, correction] = joint_stocks[i].components();
                raw_material[i] = {high, correction};
            }
            material = std::move(joint_endpoint->species);
            return result;
        }
        // Replay all legacy families together against one uncollapsed predecessor.
        try
        {
            material = Faces::apply_raw_material(catalog, material, raw_material, result.terms);
            for (size_t p = 0; p < families.size(); ++p)
                if (auto& receipt = result.cells[p])
                {
                    const auto pre = qbmm_view(*families[p], material, predecessor.phases[p]);
                    const auto& expected = receipt->final_moles;
                    for (size_t s = 0; s < expected.size(); ++s)
                        Faces::validate_source_endpoint(0, pre.species_moles[s], expected[s]);
                    if (step.adaptive)
                        receipt->final_moles.assign(pre.species_moles.begin(), pre.species_moles.end());
                }
        }
        catch (const std::runtime_error& error)
        {
            if (step.adaptive)
                throw QbmmSourceRetry(error.what());
            throw;
        }
        catch (const std::invalid_argument& error)
        {
            if (step.adaptive)
                throw QbmmSourceRetry(error.what());
            throw;
        }
        return result;
    }

    void book_qbmm_step(size_t c, const QbmmSourceStepResult& result, Faces::LocalSourceAccumulator& sums) const
    {
        const auto& catalog = options.mechanism->catalog();
        for (size_t i = 0; i < result.terms.size(); ++i)
        {
            const auto& term = result.terms[i];
            sums.add_material(c, result.term_phases[i], catalog.index(term.species), term.moles);
        }
        // Material and impulse use independent sums. Preserve the order in which reservoirs were collected,
        // including the population-name order of a joint provider.
        for (size_t i = 0; i < result.tail.reservoirs.size(); ++i)
        {
            const auto& exchange = result.tail.reservoirs[i];
            sums.add_energy(c, exchange.phase, exchange.energy);
            for (size_t axis = 0; axis < 3; ++axis)
                sums.add_momentum(c, axis, result.reservoir_impulses[i][axis]);
        }
    }

    FrozenMaterialSourceTail apply_qbmm(const Solver::SourceStageContext& context, size_t c,
        const Solver::CellState& caloric_guess, CellSpeciesState& material, Faces::RawAmounts& raw_material,
        Faces::LocalSourceAccumulator& sums, QbmmStage& qbmm, FrozenCapillaryReplay* capillary) const
    {
        const auto& transport = context.transport;
        QbmmSourceStep step{transport.accepted_time, transport.time_step};
        step.freeze_capillarity = capillary != nullptr;
        auto result = apply_qbmm_step(context, c, step, caloric_guess, transport.cells[c], qbmm.pre_material[c],
            material, raw_material, qbmm.number_changes[c]);
        book_qbmm_step(c, result, sums);
        if (capillary)
            capillary->steps.push_back(std::move(*result.capillary));
        qbmm.cells[c] = std::move(result.cells);
        return std::move(result.tail);
    }

    struct QbmmSourceState
    {
        CellSpeciesState material;
        Faces::RawAmounts raw_material;
        Solver::TransportCellInventory inventory;
        std::vector<std::optional<QbmmQuadrature>> quadratures;
    };

    QbmmSourceStepResult advance_qbmm_source(const Solver::SourceStageContext& context, size_t c,
        const QbmmSourceStep& step, const Solver::CellState& caloric_guess, QbmmSourceState& state) const
    {
        try
        {
            auto result = apply_qbmm_step(context, c, step, caloric_guess, state.inventory, state.quadratures,
                state.material, state.raw_material);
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

    bool qbmm_source_accurate(const QbmmSourceState& initial, const QbmmSourceState& coarse,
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
            else if (!std::isfinite(stock.value()) ||
                     !within(maximum_error, step_fraction, tolerance, maximum_endpoint))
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

    FrozenMaterialSourceTail apply_qbmm_subcycled(const Solver::SourceStageContext& context, size_t c,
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
        apply_qbmm_step(context, c, first_step, caloric_guess, state.inventory, state.quadratures, state.material,
            state.raw_material);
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
                    throw std::runtime_error("QBMM source substep budget exhausted at " + std::to_string(stages) +
                                             " stages. " + error.what());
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
                    total.substeps.push_back({n, duration, total.events.size(), receipt->final_count,
                        receipt->final_moles, receipt->final_shape});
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

    FrozenCapillaryReplay capillary_predecessor(const Solver::TransportCellInventory& transported) const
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

    void prepare_material_stages(const Solver::SourceStageContext& context, std::vector<CellSpeciesState>& donors,
        std::vector<Faces::RawAmounts>& raw_donors, Faces::LocalSourceAccumulator& sums,
        std::vector<std::vector<double>>& gross, std::span<const Solver::CellState> guesses,
        PressureConditionedThermalBatch* thermal, QbmmStage& qbmm, std::span<size_t> schedule, size_t& retries) const
    {
        const auto& catalog = options.mechanism->catalog();
        const auto np = options.phases.size(), ns = catalog.species().size();
        require(donors.size() == context.transport.cells.size() && guesses.size() == donors.size() &&
                    raw_donors.size() == donors.size(),
            "Interphase actual predecessor rows differ.");
        const bool has_qbmm = !flow->options().qbmm_families.empty();
        for (size_t c = 0; c < donors.size(); ++c)
        {
            validate_liquid_inventory(donors[c]);
            Solver::CellState guess;
            std::vector<std::vector<std::array<long double, 2>>> phase_parts;
            std::vector<std::vector<long double>> raw_energy;
            std::vector<long double> raw_declared;
            if (thermal)
            {
                guess = material_guess(guesses[c], context.transport.cells[c], donors[c]);
                phase_parts.assign(np, std::vector<std::array<long double, 2>>(ns));
                for (size_t p = 0; p < np; ++p)
                    for (size_t s = 0; s < ns; ++s)
                        if (passive_bulk_gas(*flow, p))
                            phase_parts[p][s] = {guess.phases[p].moles[s], 0};
                        else
                            phase_parts[p][s] =
                                raw_donors[c].at(Faces::raw_amount_slot(catalog, donors[c], catalog.species()[s].id,
                                    {compartment(options.phases[p], s), options.phases[p].population}));
                raw_energy = sums.raw_energy(c);
                raw_declared = sums.raw_declared(c);
            }
            FrozenInterphasePlan generic;
            if (options.interphase)
            {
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
                                   std::ranges::all_of(stage.heat,
                                       [&](const auto& slot) { return slot.first == liquid || slot.second == liquid; });
                        });
                std::vector<std::vector<double>> amounts;
                if (dry_liquid_heat)
                    for (const auto& stage : stages)
                        amounts.emplace_back(stage.heat.size(), 0);
                else
                    amounts = options.interphase->integrate(
                        {catalog, donors[c], context.transport.cells[c], guess, context.transport.stage, c,
                            context.transport.time_step, context.transport.accepted_time, source_location(context, c)});
                generic = compile_interphase_plan(options.interphase->configuration, guess.phases, std::move(amounts),
                    raw_energy, raw_declared, phase_parts);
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
                            gross[c].push_back(amount);
                        }
                        donors[c] = Faces::apply_raw_material(catalog, donors[c], raw_donors[c], terms);
                        validate_liquid_inventory(donors[c]);
                    }
                    else
                        for (double amount : generic.amounts[j])
                        {
                            gross[c].push_back(std::max(amount, 0.));
                            gross[c].push_back(std::max(-amount, 0.));
                        }
                }
                for (size_t p = 0; p < np; ++p)
                    for (size_t s = 0; s < ns; ++s)
                        require(physical_material_amount(donors[c], context.transport.cells[c], p, s) ==
                                    generic.final_moles[p][s],
                            "Raw interphase replay differs from its frozen material plan.");
            }
            if (!has_qbmm)
            {
                thermal->cells.push_back(std::move(generic));
                continue;
            }
            size_t cell_retries = 0;
            std::optional<FrozenCapillaryReplay> replay;
            if (thermal && qbmm_detail::active_capillarity(flow->options()))
                replay = capillary_predecessor(context.transport.cells[c]);
            auto* capillary_events = replay && options.qbmm_population ? &*replay : nullptr;
            auto tail = schedule.empty()
                            ? apply_qbmm(context, c, guesses[c], donors[c], raw_donors[c], sums, qbmm, capillary_events)
                            : apply_qbmm_subcycled(context, c, guesses[c], donors[c], raw_donors[c], sums, qbmm,
                                  schedule[c], cell_retries, capillary_events);
            validate_liquid_inventory(donors[c]);
            require(cell_retries <= std::numeric_limits<size_t>::max() - retries,
                "QBMM source substep retry count overflows.");
            retries += cell_retries;
            if (!thermal)
                continue;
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
                    Faces::validate_source_endpoint(0,
                        physical_material_amount(donors[c], context.transport.cells[c], p, s), plan.final_moles[p][s]);
            thermal->cells.push_back(std::move(plan));
        }
    }

    Prepared prepare_capillary(const Solver::SourceStageContext& context, std::span<size_t> schedule) const
    {
        Prepared prepared;
        collective_detail::collective_local_validation(context.mesh, "Capillary QBMM transport-only source receipt",
            [&]
            {
                const auto& catalog = options.mechanism->catalog();
                const auto& families = flow->options().qbmm_families;
                const auto& transport = context.transport;
                const auto nc = transport.cells.size(), np = families.size(), ns = catalog.species().size();
                require(schedule.empty() && nc == context.mesh.num_owned_cells() &&
                            nc == context.thermodynamic_trial.cells.size(),
                    "Capillary QBMM source receipts require the actual owned transport layout.");

                Faces::LocalSourceAccumulator sums;
                sums.reset(nc, np, ns);
                auto& result = prepared.result;
                result.gross_channel_metadata = gross_event_channels();
                const auto width = result.gross_channel_metadata.size();
                result.gross_events.resize(nc);
                result.qbmm_cells.resize(nc);
                prepared.ledgers.resize(nc);
                prepared.population_events.resize(nc);
                prepared.post_faces.reserve(nc);
                for (size_t c = 0; c < nc; ++c)
                {
                    auto cell = context.thermodynamic_trial.cells[c];
                    const auto& transported = transport.cells[c].phases;
                    require(transported.size() == np && cell.phases.size() == np,
                        "Capillary QBMM source receipt phase layout differs from transport.");
                    auto& receipts = result.qbmm_cells[c];
                    receipts.resize(np);
                    auto& numbers = prepared.population_events[c];
                    numbers.transported_numbers.resize(np);
                    numbers.births.resize(np);
                    numbers.deaths.resize(np);
                    numbers.changes.resize(np);
                    numbers.source_stage = transport.stage;
                    numbers.schema_fingerprint = catalog.fingerprint();
                    for (size_t p = 0; p < np; ++p)
                    {
                        const auto& phase = transported[p];
                        cell.phases[p].moles = phase.moles;
                        numbers.transported_numbers[p] = phase.population_number;
                        if (families[p])
                        {
                            require(phase.population_number && phase.qbmm_shape,
                                "Capillary QBMM transport must retain family count and shape.");
                            auto& receipt = receipts[p].emplace(Solver::QbmmSourceReceipt{});
                            receipt.final_moles = phase.moles;
                            receipt.final_count = *phase.population_number;
                            receipt.final_shape = *phase.qbmm_shape;
                            receipt.family_fingerprint = families[p]->fingerprint();
                        }
                    }
                    numbers.final_numbers = numbers.transported_numbers;
                    const auto& stock = prepared.post_faces.emplace_back(species(cell));
                    auto& ledger = prepared.ledgers[c];
                    ledger.chemicalChange = CellSpeciesState(catalog);
                    for (const auto& family : stock.dispersedPopulations)
                        ledger.chemicalChange.dispersedPopulations.push_back({family.id, std::vector<double>(ns)});
                    ledger.externalChange = ledger.chemicalChange;
                    result.gross_events[c] = gross_events(ledger);
                }
                if (options.body_acceleration)
                    add_body_impulse(transport, prepared.post_faces, sums, result.gross_events);
                result.sources = sums.finalize();
                for (size_t c = 0; c < nc; ++c)
                {
                    result.gross_events[c].resize(width);
                    auto& source = result.sources[c];
                    source.population_number_changes.resize(np);
                    source.qbmm_shape_changes.resize(np);
                    for (size_t p = 0; p < np; ++p)
                        if (families[p])
                            source.qbmm_shape_changes[p].emplace();
                }
            });
        return prepared;
    }

    Prepared prepare(const Solver::SourceStageContext& context, std::span<size_t> schedule,
        eqmom_native_detail::SourceSchedules& eqmom_schedules) const
    {
        if (!options.eqmom_population && capillary_transport_only(*flow, options))
            return prepare_capillary(context, schedule);
        std::vector<const Faces::LowMachFaceTransportAdapter*> ordered;
        std::function<void(const Solver::SourceStageContext&, Faces::LocalChemistryStage&)> local_prepare;
        Faces::PostFaceLocalStage interphase_stage;
        std::shared_ptr<PressureConditionedThermalBatch> thermal_batch;
        std::shared_ptr<eqmom_native_detail::SourceBatch> eqmom_batch;
        QbmmStage qbmm;
        size_t substep_retries = 0;
        collective_detail::collective_local_validation(context.mesh, "Ordered face-stage views",
            [&]
            {
                const auto np = flow->options().qbmm_families.size(), nc = context.transport.cells.size();
                require(schedule.size() == (options.qbmm_source_substep_relative_tolerance > 0 ? nc : 0),
                    "QBMM source schedule must match the owned-cell layout.");
                if (np)
                {
                    qbmm.pre_material.resize(nc, std::vector<std::optional<QbmmQuadrature>>(np));
                    qbmm.cells.resize(nc, std::vector<std::optional<Solver::QbmmSourceReceipt>>(np));
                    qbmm.number_changes.resize(nc, std::vector<double>(np));
                }
                local_prepare = [this, &qbmm](const Solver::SourceStageContext& current,
                                    Faces::LocalChemistryStage& local) { prepare_chemistry(current, local, qbmm); };
                if (thermal_configuration)
                {
                    thermal_batch = std::make_shared<PressureConditionedThermalBatch>();
                    thermal_batch->configuration = thermal_configuration;
                    thermal_batch->source = conditioned_thermal_detail::identity(context.transport);
                    thermal_batch->cells.reserve(nc);
                }
                if (options.eqmom_population)
                    eqmom_batch = eqmom_native_detail::make_source_batch(options, context);
                if (thermal_batch || np || eqmom_batch || options.body_acceleration)
                    interphase_stage =
                        [this, thermal = thermal_batch.get(), sectional = eqmom_batch.get(), np, &qbmm, schedule,
                            &substep_retries, &eqmom_schedules](const Solver::SourceStageContext& current,
                            std::vector<CellSpeciesState>& donors, std::vector<Faces::RawAmounts>& raw_donors,
                            Faces::LocalSourceAccumulator& sums, std::vector<std::vector<double>>& gross,
                            std::span<const Solver::CellState> guesses)
                    {
                        if (thermal || np)
                            prepare_material_stages(current, donors, raw_donors, sums, gross, guesses, thermal, qbmm,
                                schedule, substep_retries);
                        if (sectional)
                            for (size_t c = 0; c < donors.size(); ++c)
                            {
                                auto guess = material_guess(guesses[c], current.transport.cells[c], donors[c]);
                                if (!qbmm.cells.empty())
                                    for (size_t p = 0; p < qbmm.cells[c].size(); ++p)
                                        if (const auto& family = qbmm.cells[c][p])
                                        {
                                            guess.qbmm_shape[p] = family->final_shape;
                                            guess.phase_numbers[p] = family->final_count;
                                        }
                                eqmom_native_detail::apply_sources(flow->options(), options, current, c,
                                    std::move(guess), donors[c], raw_donors[c], sums, gross[c], *sectional,
                                    eqmom_schedules);
                            }
                        if (options.body_acceleration)
                            add_body_impulse(current.transport, donors, sums, gross);
                    };
                ordered.reserve(face_stages.size());
                for (const auto& stage : face_stages)
                {
                    require(bool(stage), "Null immutable face-stage adapter.");
                    ordered.push_back(stage.get());
                }
            });
        auto composed = Faces::compose_post_chemistry_faces(
            context, options.mechanism->catalog(), ordered, local_prepare, interphase_stage);
        Prepared result;
        collective_detail::collective_local_validation(context.mesh, "Immutable composed source receipt",
            [&]
            {
                result.result = std::move(composed.result);
                result.result.gross_channel_metadata = gross_event_channels();
                result.result.thermal_receipt = std::move(thermal_batch);
                result.result.eqmom_sources = std::move(eqmom_batch);
                result.result.qbmm_cells = std::move(qbmm.cells);
                result.ledgers = std::move(composed.chemistry_ledgers);
                result.face_receipts = std::move(composed.faces);
                for (const auto& face : result.face_receipts)
                    if (face->fourier_thermal)
                        result.result.fourier_thermal_stages.push_back(face);
                result.post_faces = std::move(composed.post_faces);
                result.population_events.reserve(result.post_faces.size());
                const auto& roles = flow->options().phase_roles;
                const auto validate_packet = flow->options().qbmm_bulk_gas_pool
                                                 ? source_stage_detail::validate_source_projection
                                                 : Faces::validate_source_endpoint;
                const auto& population_catalog = options.mechanism->catalog();
                const bool has_qbmm = !flow->options().qbmm_families.empty();
                result.maximum_qbmm_source_substeps = !schedule.empty()
                                                          ? *std::ranges::max_element(schedule)
                                                          : static_cast<size_t>(has_qbmm && !result.post_faces.empty());
                result.qbmm_source_substep_retries = substep_retries;
                for (size_t c = 0; c < result.post_faces.size(); ++c)
                {
                    const auto& transported = context.transport.cells[c];
                    auto guess =
                        material_guess(context.thermodynamic_trial.cells.at(c), transported, result.post_faces[c]);
                    std::vector<int> occupied(roles.size(), 0);
                    auto& source = result.result.sources.at(c);
                    if (has_qbmm)
                        source.qbmm_shape_changes.resize(roles.size());
                    for (size_t p = 0; p < roles.size(); ++p)
                    {
                        occupied[p] = std::ranges::any_of(guess.phases[p].moles, [](double n) { return n > 0; });
                        if (qbmm_bound(p))
                        {
                            const auto& receipt = *result.result.qbmm_cells[c][p];
                            const auto& before = *transported.phases[p].qbmm_shape;
                            // Canonical endpoint differences include the Q1 reconstruction residual. Raw event
                            // deltas stay with the original receipts for the native replay and convergence checks.
                            const QbmmShapeState delta{
                                receipt.final_shape.H2 - before.H2, receipt.final_shape.H3 - before.H3};
                            validate_packet(before.H2, delta.H2, receipt.final_shape.H2);
                            validate_packet(before.H3, delta.H3, receipt.final_shape.H3);
                            source.qbmm_shape_changes[p] = delta;
                            guess.phase_numbers[p] = receipt.final_count;
                            guess.qbmm_shape[p] = receipt.final_shape;
                        }
                        if (eqmom_bound(p) && result.result.eqmom_sources)
                        {
                            const auto& receipt = *result.result.eqmom_sources->cells[c][p];
                            guess.phase_numbers[p] = receipt.successor.population.number;
                            guess.eqmom_shape[p] = receipt.successor.population.shape;
                        }
                    }
                    // The legacy count law sees final material and the actual count inventory at this stage.
                    std::vector<BubbleGasPhysics::PopulationNumberEvent> events;
                    if (options.population_events)
                    {
                        refresh_source_thermodynamics(context, c, guess);
                        events = options.population_events->evaluate({population_catalog, result.post_faces[c],
                            transported, guess, context.transport.stage, c, context.transport.time_step});
                        const auto& declared = options.population_events->populations;
                        for (const auto& event : events)
                        {
                            require(declared.empty() || std::ranges::find(declared, event.population) != declared.end(),
                                "Count-only population event is outside its immutable declared scope.");
                            const auto phase =
                                std::ranges::find(roles, event.population, &Solver::PhaseRoleDescriptor::identity);
                            require(phase == roles.end() ||
                                        (!qbmm_bound(phase - roles.begin()) && !eqmom_bound(phase - roles.begin())),
                                "Count-only event cannot change a constructive population family.");
                        }
                    }
                    auto number =
                        population_source_detail::apply(roles, guess.phase_numbers, occupied, std::move(events));
                    number.source_stage = context.transport.stage;
                    number.schema_fingerprint = population_catalog.fingerprint();
                    if (options.population_events)
                    {
                        number.provider_identity = options.population_events->identity;
                        number.provider_revision = options.population_events->revision;
                    }
                    source.population_number_changes = number.changes;
                    for (size_t p = 0; p < roles.size(); ++p)
                    {
                        if (eqmom_bound(p) && result.result.eqmom_sources)
                        {
                            const auto& receipt = *result.result.eqmom_sources->cells[c][p];
                            const double before = *transported.phases[p].population_number;
                            const double after = receipt.successor.population.number;
                            source.population_number_changes[p] = receipt.count_change;
                            source_stage_detail::validate_source_projection(before, receipt.count_change, after);
                        }
                        result.result.gross_events.at(c).push_back(number.births[p]);
                        result.result.gross_events.at(c).push_back(number.deaths[p]);
                        if (!qbmm_bound(p))
                            continue;
                        const auto& receipt = *result.result.qbmm_cells[c][p];
                        source.population_number_changes[p] = qbmm.number_changes[c][p];
                        validate_packet(*transported.phases[p].population_number, source.population_number_changes[p],
                            receipt.final_count);
                    }
                    result.population_events.push_back(std::move(number));
                }
                // A frozen material plan retains the actual chemistry/face endpoint. Without an authoritative
                // plan, a single signed packet must reproduce it without erasing any later incoming credit.
                const auto& catalog = options.mechanism->catalog();
                const auto& flow_options = flow->options();
                const bool capillary_plan =
                    result.result.thermal_receipt && qbmm_detail::active_capillarity(flow_options);
                require(result.post_faces.size() == context.transport.cells.size() &&
                            result.result.sources.size() == result.post_faces.size(),
                    "Final source endpoint row mismatch.");
                for (size_t c = 0; c < result.post_faces.size(); ++c)
                    for (size_t p = 0; p < options.phases.size(); ++p)
                        for (size_t s = 0; s < catalog.species().size(); ++s)
                        {
                            const auto actual =
                                physical_material_amount(result.post_faces[c], context.transport.cells[c], p, s);
                            const auto validate_material = (result.result.eqmom_sources ||
                                                               (flow_options.qbmm_bulk_gas_pool &&
                                                                   (qbmm_bound(p) || result.result.thermal_receipt)) ||
                                                               (capillary_plan && !qbmm_bound(p)))
                                                               ? source_stage_detail::validate_source_projection
                                                               : Faces::validate_source_endpoint;
                            validate_material(context.transport.cells[c].phases[p].moles.at(s),
                                result.result.sources[c].species_moles.at(p).at(s), actual);
                        }
            });
        return result;
    }

    void add_body_impulse(const Solver::TransportSnapshot& transport, const std::vector<CellSpeciesState>& endpoints,
        Faces::LocalSourceAccumulator& sums, std::vector<std::vector<double>>& gross) const
    {
        const auto& catalog = options.mechanism->catalog();
        for (size_t cell = 0; cell < endpoints.size(); ++cell)
        {
            Sum mass;
            for (size_t p = 0; p < options.phases.size(); ++p)
            {
                const auto& phase = options.phases[p];
                const bool passive = passive_bulk_gas(*flow, p);
                for (size_t species = 0; species < catalog.species().size(); ++species)
                {
                    const auto& descriptor = catalog.species()[species];
                    const auto moles = passive ? transport.cells[cell].phases[p].moles[species]
                                               : endpoints[cell].amount(catalog, descriptor.id,
                                                     compartment(phase, species), phase.population);
                    append_product(mass, moles, descriptor.molarMass);
                }
            }
            for (size_t axis = 0; axis < 3; ++axis)
            {
                const auto impulse = detail::binary64::product(
                    {mass.value(), options.body_acceleration->component(axis), transport.time_step});
                sums.add_body_momentum(cell, axis, impulse);
                gross[cell].push_back(population_source_detail::narrow(std::abs(impulse)));
            }
        }
    }

    void validate_face_receipts(const Prepared& prepared, const Solver::SourceStageContext& context) const
    {
        collective_detail::collective_local_validation(context.mesh, "Ordered face receipt count",
            [&]
            {
                require(prepared.face_receipts.size() == face_stages.size(), "Face receipt stage count changed.");
                for (const auto& face : prepared.face_receipts)
                    require(bool(face), "Missing immutable face receipt.");
            });
        for (size_t stage = 0; stage < face_stages.size(); ++stage)
            face_stages[stage]->validate_receipt(*prepared.face_receipts[stage], context);
    }

    std::vector<double> gross_events(const SpeciesSourceLedger& ledger) const
    {
        const auto& catalog = options.mechanism->catalog();
        const size_t nr = options.mechanism->reactions().size(), np = options.phases.size(),
                     ns = catalog.species().size();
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

    std::vector<Solver::GrossChannelMetadata> gross_event_channels() const
    {
        using Stage = Solver::GrossResidualStage;
        const auto np = options.phases.size(), ns = options.mechanism->catalog().species().size();
        const auto nr = options.mechanism->reactions().size();
        std::vector<Solver::GrossChannelMetadata> channels;
        const auto add_pairs = [&](Stage stage, size_t index, size_t count)
        {
            for (size_t i = 0; i < count; ++i)
            {
                channels.push_back({stage, index, 1});
                channels.push_back({stage, index, -1});
            }
        };
        channels.insert(channels.end(), nr, {Stage::Chemistry, 0, 1});  // Forward extents.
        channels.insert(channels.end(), nr, {Stage::Chemistry, 0, -1}); // Reverse extents.
        add_pairs(Stage::Chemistry, 0, np * ns + 4 * np + 2);
        for (size_t i = 0; i < face_stages.size(); ++i)
            add_pairs(Stage::FaceTransport, i, ns + 3);
        if (options.interphase)
        {
            const auto& stages = options.interphase->configuration->stages;
            for (size_t i = 0; i < stages.size(); ++i)
            {
                const auto& stage = stages[i];
                if (stage.kind == InterphaseStageKind::Material)
                    channels.insert(channels.end(), stage.material.size(), {Stage::Interphase, i, 1});
                else
                    add_pairs(Stage::Interphase, i, stage.heat.size());
            }
        }
        if (options.eqmom_population)
            for (size_t p = 0; p < flow->options().eqmom_families.size(); ++p)
                if (const auto& family = flow->options().eqmom_families[p])
                    add_pairs(Stage::EqmomPopulation, p, eqmom_native_detail::source_gross_pairs(*family));
        if (options.body_acceleration)
            for (size_t axis = 0; axis < 3; ++axis)
            {
                const double value = options.body_acceleration->component(axis);
                channels.push_back({Stage::BodyImpulse, 0, (value > 0) - (value < 0)});
            }
        add_pairs(Stage::PopulationNumbers, 0, np);
        return channels;
    }
};
// Fence allocation before entering the communicating motion constructor.
struct PlanarMotionStorage
{
    alignas(Solver::PlanarMotion) std::byte memory[sizeof(Solver::PlanarMotion)];
    Solver::PlanarMotion* value = nullptr;
    ~PlanarMotionStorage()
    {
        if (value)
            std::destroy_at(value);
    }
};
struct SourceReceipt
{
    std::vector<size_t> qbmm_source_schedule;
    eqmom_native_detail::SourceSchedules eqmom_source_schedules;
    Solver::TransportSnapshot transport;
    SourceEngine::Prepared prepared;
};
} // namespace

struct ReactingMixtureCoupler::Trial::Data
{
    const ReactingMixtureCoupler* owner = nullptr;
    std::uint64_t revision = 0;
    Solver::Trial flow;
    Diagnostics diagnostics;
    std::vector<SpeciesSourceLedger> ledgers;
    std::vector<std::shared_ptr<const Faces::Receipt>> face_receipts;
    std::vector<MixturePopulationEventReceipt> population_events;
    std::optional<reacting_surface_detail::Candidate> vented_surface;
    std::shared_ptr<const vessel_thermal_detail::Candidate> vessel_thermal;
};

struct ReactingMixtureCoupler::Implementation
{
    std::shared_ptr<Solver> flow;
    ReactingMixtureOptions options;
    std::optional<Solver::ControllerLease> lease;
    std::shared_ptr<const SourceEngine> source_engine;
    std::shared_ptr<Solver::PlanarMotion> motion;
    std::optional<reacting_surface_detail::ReactingVentedSurface> vented_surface;
    std::optional<reacting_vessel_thermal_detail::ReactingVesselThermal> vessel_thermal;
    Diagnostics diagnostics;
    std::uint64_t generation = 0;
    std::string configuration_signature;

    Implementation(std::shared_ptr<Solver> solver, ReactingMixtureOptions controls)
        : flow(std::move(solver)), options(std::move(controls))
    {
        const auto& mesh = *flow->mesh();
        const bool moving = options.planar_motion || options.vented_surface;
        collective_detail::require_uniform_value(mesh, static_cast<unsigned long long>(options.face_transport.size()),
            "Ordered controller face-stage count");
        collective_detail::require_uniform_value(
            mesh, options.qbmm_source_substep_relative_tolerance, "QBMM source substep relative tolerance");
        collective_detail::require_uniform_value(
            mesh, options.qbmm_source_maximum_substeps, "QBMM source substep budget");
        collective_detail::require_uniform_value(
            mesh, int(bool(options.vessel_thermal)), "Vessel thermal participant attachment");
        collective_detail::collective_local_validation(mesh, "Reacting mixture controller setup",
            [&]
            {
                require(options.mechanism && !options.phases.empty() && options.maximum_correctors >= 2 &&
                            std::isfinite(options.source_relative_tolerance) && options.source_relative_tolerance > 0 &&
                            options.liquid_phase < options.phases.size() && options.heat_phase < options.phases.size(),
                    "Reacting mixture controller requires a mechanism, phases and valid iteration controls.");
                require((!options.source || !options.source_identity.empty()) && options.source_revision > 0,
                    "A reaction source needs an explicit identity and a positive immutable revision.");
                if (!options.vented_surface)
                    qbmm_detail::validate_capability(flow->options(), mesh, moving, options.body_acceleration);
                require(flow->initialized(), "Initialize low-Mach flow before constructing its reaction controller.");
                require(!(options.planar_motion && options.vented_surface),
                    "Configure either prescribed planar motion or a vented surface.");
                if (options.vented_surface)
                {
                    const auto& surface = *options.vented_surface;
                    require(surface.mesh && surface.mesh.get() == flow->mesh().get(),
                        "Vented surface requires the exact mutable mesh bound to the flow solver.");
                    options.vented_surface = std::make_shared<const MixtureVentedSurfaceOptions>(surface);
                }
                if (options.planar_motion)
                {
                    const auto& law = *options.planar_motion;
                    require(law.mesh && law.mesh.get() == flow->mesh().get() && !law.identity.empty() &&
                                law.revision > 0 && law.target_surface,
                        "Prescribed planar motion requires its exact mutable mesh and immutable target law metadata.");
                }
                if (options.interphase)
                {
                    const auto& event = *options.interphase;
                    require(event.configuration && event.integrate && !event.metadata.identity.empty() &&
                                event.metadata.revision > 0 &&
                                event.metadata.schema_fingerprint == options.mechanism->catalog().fingerprint(),
                        "Interphase kinetics needs explicit immutable slots, identity/revision/schema and a pure local "
                        "law.");
                    auto configuration = std::make_shared<const InterphaseConfiguration>(*event.configuration);
                    options.interphase = std::make_shared<const MixtureInterphaseEventProvider>(
                        MixtureInterphaseEventProvider{event.metadata, std::move(configuration), event.integrate});
                    if (!flow->state().cells.empty())
                        validate_interphase_configuration(
                            *options.interphase->configuration, flow->state().cells.front().phases);
                }
                // Callback copies/immutable engine allocation are local and may fail even on an empty owner.
                const auto thermal_configuration = configure_qbmm_sources(*flow, options);
                source_engine =
                    std::make_shared<const SourceEngine>(SourceEngine{flow, options, {}, thermal_configuration});
                const auto& catalog = options.mechanism->catalog();
                const auto ns = catalog.species().size();
                require(options.phases.size() == flow->options().phase_roles.size(),
                    "Controller physical bindings must match immutable flow roles, including empty owners.");
                for (size_t p = 0; p < options.phases.size(); ++p)
                    if (flow->options().phase_roles[p].role == Solver::PhaseRole::DispersedGas)
                        require(options.phases[p].phase == SpeciesPhase::Dispersed &&
                                    options.phases[p].population == flow->options().phase_roles[p].identity,
                            "Explicit dispersed role identity must match its named physical/chemical binding.");
                if (options.population_events)
                {
                    const auto& law = *options.population_events;
                    require(!law.identity.empty() && law.revision > 0 &&
                                law.schema_fingerprint == catalog.fingerprint() && law.evaluate,
                        "Population provider needs explicit immutable identity/revision/schema and a pure local law.");
                }
                std::set<std::tuple<SpeciesId, SpeciesPhase, std::string>> mapped;
                for (size_t p = 0; p < options.phases.size(); ++p)
                {
                    const auto& phase = options.phases[p];
                    require(static_cast<size_t>(phase.phase) < static_cast<size_t>(SpeciesPhase::Count) &&
                                (phase.species_phases.empty() || phase.species_phases.size() == ns) &&
                                (phase.population.empty() || phase.phase == SpeciesPhase::Dispersed),
                        "Invalid chemical-to-physical phase binding.");
                    for (size_t i = 0; i < ns; ++i)
                    {
                        const auto target = compartment(phase, i);
                        require(static_cast<size_t>(target) < static_cast<size_t>(SpeciesPhase::Count) &&
                                    ((phase.phase == SpeciesPhase::Liquid &&
                                         (target == SpeciesPhase::Liquid || target == SpeciesPhase::Dissolved)) ||
                                        target == phase.phase),
                            "Physical liquid may contain liquid and dissolved inventories only.");
                        if (!passive_bulk_gas(*flow, p))
                            require(mapped.emplace(catalog.species()[i].id, target, phase.population).second,
                                "A chemical compartment cannot belong to two physical phases.");
                    }
                }
                require(options.phases[options.liquid_phase].phase == SpeciesPhase::Liquid,
                    "The designated physical liquid must bind Liquid/Dissolved species together.");
                eqmom_native_detail::validate_configuration(*flow, options);
                for (size_t p = 0; p < options.phases.size(); ++p)
                    if (p != options.liquid_phase)
                        require(options.phases[p].phase == SpeciesPhase::Resolved ||
                                    options.phases[p].phase == SpeciesPhase::Dispersed,
                            "Only one physical liquid phase is supported; dissolved species share it.");
                if (options.interphase)
                {
                    const auto& config = *options.interphase->configuration;
                    require(config.phase_enthalpy.size() == options.phases.size() &&
                                config.metadata.schema_fingerprint == catalog.fingerprint(),
                        "Interphase immutable phase/schema layout differs.");
                    for (const auto& stage : config.stages)
                        for (const auto& slot : stage.material)
                        {
                            const auto i = catalog.index(slot.species);
                            require(slot.donor < options.phases.size() && slot.recipient < options.phases.size() &&
                                        catalog.allows(slot.species, compartment(options.phases[slot.donor], i)) &&
                                        catalog.allows(slot.species, compartment(options.phases[slot.recipient], i)),
                                "Interphase species must be explicitly allowed in both bound physical compartments.");
                        }
                }
                for (const auto& reaction : options.mechanism->reactions())
                    for (const auto& term : reaction.changes)
                        require(mapped.contains({term.species, term.phase, term.population}),
                            "A reaction references an unbound physical compartment.");
                if (flow->options().thermal_mode == PhaseThermalMode::SeparatePhaseTemperatures &&
                    !options.partition_heat)
                    for (const auto& reaction : options.mechanism->reactions())
                    {
                        std::set<size_t> physical_phases;
                        for (const auto& term : reaction.changes)
                            physical_phases.insert(source_engine->phase_for(term.species, term.phase, term.population));
                        require(physical_phases.size() <= 1,
                            "Separate-temperature cross-phase chemistry needs explicit phase-energy allocation.");
                    }
                for (const auto& face : options.face_transport)
                {
                    require(!face.identity.empty() && face.revision > 0 &&
                                face.schema_fingerprint == catalog.fingerprint() &&
                                face.physical_phase < options.phases.size() && (face.diffusion || face.fourier),
                        "Invalid immutable face-stage identity/schema/physical role.");
                    if (face.diffusion)
                    {
                        const auto& law = *face.diffusion;
                        const auto& b = law.binding;
                        require(!b.identity.empty() && b.revision > 0 && b.schemaFingerprint == catalog.fingerprint() &&
                                    b.counterSpecies.has_value() && law.molar_conductance &&
                                    law.partial_molar_enthalpy && !law.primary_species.empty() &&
                                    b.energyConvention == options.mechanism->energy_convention(),
                            "Diffusion requires explicit finite counter, laws and common energy/schema metadata.");
                        require(source_engine->phase_for(*b.counterSpecies, b.counter.phase, b.counter.population) ==
                                        face.physical_phase &&
                                    catalog.allows(*b.counterSpecies, b.counter.phase),
                            "Diffusion counter must belong to its declared physical carrier.");
                        std::set<SpeciesId> primary;
                        for (const auto id : law.primary_species)
                            require(primary.insert(id).second && catalog.allows(id, b.transported.phase) &&
                                        source_engine->phase_for(id, b.transported.phase, b.transported.population) ==
                                            face.physical_phase &&
                                        id != *b.counterSpecies,
                                "Diffusion primary/counter roles must be distinct and share one physical carrier.");
                    }
                    if (face.fourier)
                        require(!face.fourier->identity.empty() && face.fourier->revision > 0 &&
                                    face.fourier->schema_fingerprint == catalog.fingerprint() &&
                                    face.fourier->conductance,
                            "Fourier contact requires explicit immutable conductance metadata.");
                }
                for (const auto& cell : flow->state().cells)
                {
                    require(cell.phases.size() == options.phases.size(), "Physical phase schema does not match flow.");
                    for (size_t p = 0; p < cell.phases.size(); ++p)
                    {
                        const auto& phase = cell.phases[p];
                        require(phase.thermodynamics &&
                                    phase.thermodynamics->catalog().fingerprint() == catalog.fingerprint() &&
                                    phase.thermodynamics->energy_convention() == options.mechanism->energy_convention(),
                            "Reaction and thermodynamic schema/energy conventions must agree.");
                        require(phase.thermodynamics->kind() ==
                                    (p == options.liquid_phase ? EOSKind::Liquid : EOSKind::Gas),
                            "Physical phase binding and EOS kind must agree.");
                    }
                    require(cell.phases[options.liquid_phase].thermodynamics->kind() == EOSKind::Liquid,
                        "The reaction liquid-volume carrier must use a liquid EOS.");
                    (void) source_engine->species(cell);
                }
            });
        if (this->options.vessel_thermal)
        {
            collective_detail::collective_local_validation(mesh, "Snapshot immutable vessel thermal options",
                [&]
                {
                    this->options.vessel_thermal =
                        std::make_shared<const MixtureVesselThermalOptions>(*this->options.vessel_thermal);
                });
            vessel_thermal.emplace(*flow, this->options);
        }
        std::string schema_signature;
        collective_detail::collective_local_validation(mesh, "Controller immutable metadata encoding",
            [&]
            {
                std::ostringstream signature;
                signature.imbue(std::locale::classic());
                signature << std::hexfloat << options.mechanism->catalog().fingerprint() << ':' << bool(options.source)
                          << ':' << options.source_identity.size() << ':' << options.source_identity << ':'
                          << options.source_revision << ':' << options.maximum_correctors << ':'
                          << options.source_relative_tolerance << ':' << options.liquid_phase << ':'
                          << options.heat_phase << ':' << bool(options.partition_heat) << ':'
                          << options.integration.maximumSubstep << ':' << options.integration.maximumSubsteps << ':'
                          << options.integration.maximumRetries << ':' << int(options.mechanism->energy_convention());
                signature << ':' << options.phases.size() << ':' << options.mechanism->reactions().size();
                if (options.body_acceleration)
                {
                    signature << ":body-acceleration-si-v1";
                    for (size_t axis = 0; axis < 3; ++axis)
                        signature << ':' << options.body_acceleration->component(axis);
                }
                for (const auto& phase : options.phases)
                {
                    signature << ':' << int(phase.phase) << ':' << phase.population.size() << ':' << phase.population
                              << ':' << phase.species_phases.size();
                    for (const auto kind : phase.species_phases)
                        signature << ':' << int(kind);
                }
                for (const auto& reaction : options.mechanism->reactions())
                {
                    signature << ':' << reaction.id << ':' << reaction.heatPerExtent << ':' << reaction.changes.size();
                    for (const auto& term : reaction.changes)
                        signature << ':' << term.species << ':' << int(term.phase) << ':' << term.population.size()
                                  << ':' << term.population << ':' << term.coefficient;
                }
                signature << ':' << options.face_transport.size();
                for (const auto& face : options.face_transport)
                {
                    signature << ':' << face.identity.size() << ':' << face.identity << ':' << face.revision << ':'
                              << face.schema_fingerprint << ':' << face.physical_phase << ':' << bool(face.diffusion)
                              << ':' << bool(face.fourier);
                    if (face.diffusion)
                    {
                        const auto& law = *face.diffusion;
                        const auto& b = law.binding;
                        signature << ':' << b.identity.size() << ':' << b.identity << ':' << b.revision << ':'
                                  << b.schemaFingerprint << ':' << *b.counterSpecies << ':' << int(b.energyConvention)
                                  << ':' << int(b.transported.phase) << ':' << b.transported.population.size() << ':'
                                  << b.transported.population << ':' << int(b.counter.phase) << ':'
                                  << b.counter.population.size() << ':' << b.counter.population << ':'
                                  << law.primary_species.size();
                        for (const auto id : law.primary_species)
                            signature << ':' << id;
                    }
                    if (face.fourier)
                        signature << ':' << face.fourier->identity.size() << ':' << face.fourier->identity << ':'
                                  << face.fourier->revision << ':' << face.fourier->schema_fingerprint;
                }
                signature << ":population:" << bool(options.population_events);
                if (options.population_events)
                {
                    const auto& law = *options.population_events;
                    signature << ':' << law.identity.size() << ':' << law.identity << ':' << law.revision << ':'
                              << law.schema_fingerprint;
                }
                if (options.population_events)
                {
                    signature << ":scope:" << options.population_events->populations.size();
                    for (const auto& name : options.population_events->populations)
                        signature << ':' << name.size() << ':' << name;
                }
                if (uses_qbmm_kinetic_transport(flow->options().qbmm_model))
                {
                    const auto& model = flow->options().qbmm_model;
                    signature << ":kinetic-euler-v1:" << model.kinetic_cfl << ':' << model.maximum_kinetic_substeps;
                    if (moving)
                        signature << ":planar-kinetic:" << qbmm_planar_kinetic_transport_revision;
                    if (options.body_acceleration)
                        signature << ":balanced-kinetic-pressure:" << Solver::balanced_kinetic_pressure_revision;
                    for (const auto& binding : flow->options().qbmm_node_slip_laws)
                        if (binding)
                        {
                            const auto metadata = qbmm_node_slip_signature(*binding);
                            signature << ':' << metadata.size() << ':' << metadata;
                        }
                        else
                            signature << ":0:";
                }
                if (uses_qbmm_linear_transport(flow->options().qbmm_model))
                {
                    const auto& model = flow->options().qbmm_model;
                    signature << ":realizable-linear-ssprk2:" << qbmm_linear_transport_revision << ':'
                              << model.linear_cfl << ':' << model.maximum_linear_substeps;
                    if (model.linear_slope_limiter == QbmmModelOptions::LinearSlopeLimiter::TvdMc)
                        signature << ":tvd-mc:" << qbmm_linear_tvd_mc_revision;
                    if (moving)
                        signature << ":planar-linear:" << qbmm_planar_linear_transport_revision;
                    if (options.body_acceleration)
                        signature << ":balanced-linear-pressure:" << Solver::balanced_linear_pressure_revision
                                  << ":forced-linear-thermal:" << Solver::forced_linear_thermal_revision;
                }
                if (const auto& pool = flow->options().qbmm_bulk_gas_pool)
                    signature << ":qbmm-bulk-gas-conversion-v1:" << pool->fingerprint();
                if (flow->options().qbmm_model.capillarity)
                {
                    const auto& flow_options = flow->options();
                    signature << ":qbmm-capillary-v1:" << static_cast<int>(flow_options.qbmm_capillary_energy_basis)
                              << ':' << flow_options.qbmm_surface_tension_laws.size();
                    for (const auto& law : flow_options.qbmm_surface_tension_laws)
                    {
                        const auto encoded = law ? surface_tension_law_signature(*law) : std::string{};
                        signature << ':' << encoded.size() << ':' << encoded;
                    }
                }
                signature << ":qbmm:" << bool(options.qbmm_population);
                if (options.qbmm_population)
                {
                    const auto& law = *options.qbmm_population;
                    signature << ':' << law.metadata.identity.size() << ':' << law.metadata.identity << ':'
                              << law.metadata.revision << ':' << law.metadata.schema_fingerprint << ':'
                              << bool(law.transfers);
                    if (law.transfers)
                        signature << conditioned_thermal_detail::signature(*law.transfers);
                    if (!law.laws.empty())
                    {
                        signature << ":constitutive:" << bool(law.evaluate) << ':' << law.laws.size();
                        for (const auto& supplied : law.laws)
                        {
                            const auto metadata = qbmm_law_signature(supplied->metadata);
                            signature << ':' << metadata.size() << ':' << metadata;
                        }
                    }
                    if (law.evaluate_joint)
                        signature << ":joint-population-source-v1";
                }
                if (options.qbmm_source_substep_relative_tolerance > 0)
                    signature << ":qbmm-source-step-doubling-v1:" << options.qbmm_source_substep_relative_tolerance
                              << ':' << options.qbmm_source_maximum_substeps;
                eqmom_native_detail::append_configuration_signature(signature, options);
                signature << ":planar:" << bool(options.planar_motion);
                if (options.planar_motion)
                {
                    const auto& law = *options.planar_motion;
                    signature << ':' << law.identity.size() << ':' << law.identity << ':' << law.revision;
                }
                if (options.vented_surface)
                    signature << reacting_surface_detail::ReactingVentedSurface::signature(*options.vented_surface);
                if (vessel_thermal)
                    signature << ":vessel-thermal:" << vessel_thermal->recipient_phase() << ':'
                              << vessel_thermal->configuration_signature().size() << ':'
                              << vessel_thermal->configuration_signature();
                signature << ":interphase:" << bool(options.interphase);
                if (options.interphase)
                {
                    const auto& law = *options.interphase;
                    signature << ':' << law.metadata.identity.size() << ':' << law.metadata.identity << ':'
                              << law.metadata.revision << ':' << law.metadata.schema_fingerprint << ':'
                              << bool(law.integrate);
                    const auto configuration = conditioned_thermal_detail::signature(*law.configuration);
                    signature << ':' << configuration.size() << ':' << configuration;
                }
                schema_signature = signature.str();
            });
        uniform_text(mesh, schema_signature);
        configuration_signature = schema_signature;
        if (!options.face_transport.empty())
        {
            std::shared_ptr<SourceEngine> engine;
            std::shared_ptr<const SpeciesCatalog> catalog_alias;
            Faces::PhaseBindings bindings;
            collective_detail::collective_local_validation(mesh, "Immutable face-stage construction inputs",
                [&]
                {
                    engine = std::make_shared<SourceEngine>(*source_engine);
                    engine->face_stages.reserve(options.face_transport.size());
                    // Aliasing ownership retains the mechanism/catalog lifetime without copying its immutable schema.
                    catalog_alias =
                        std::shared_ptr<const SpeciesCatalog>(options.mechanism, &options.mechanism->catalog());
                    bindings.resize(options.phases.size());
                    for (size_t p = 0; p < options.phases.size(); ++p)
                        if (!passive_bulk_gas(*flow, p))
                            for (size_t s = 0; s < catalog_alias->species().size(); ++s)
                                bindings[p].push_back(
                                    {compartment(options.phases[p], s), options.phases[p].population});
                });
            // Collective constructors run only after all phase/source/ordered-stage metadata agrees.
            const auto* cylinder = std::get_if<Solver::Mesh::CylindricalPtr>(&mesh.variant());
            const bool fixed_kinetic_seam = cylinder && (*cylinder)->is_theta_periodic() && !moving &&
                                            qbmm_detail::uses_axial_kinetic_transport(flow->options(), mesh);
            for (const auto& face : options.face_transport)
            {
                std::shared_ptr<FaceStageStorage> storage;
                Faces::Options prepared_options;
                Faces::PhaseBindings prepared_bindings;
                collective_detail::collective_local_validation(mesh, "Allocate one ordered face stage",
                    [&]
                    {
                        storage = std::make_shared<FaceStageStorage>();
                        prepared_options = face;
                        prepared_bindings = bindings;
                    });
                storage->value = ::new (static_cast<void*>(storage->memory)) Faces::LowMachFaceTransportAdapter(
                    flow->mesh(), catalog_alias, std::move(prepared_options), std::move(prepared_bindings),
                    flow->options().thermal_mode,
                    fixed_kinetic_seam && face.fourier && !face.diffusion ? Faces::FaceTopology::ClosedAzimuthalFourier
                                                                          : Faces::FaceTopology::NonPeriodic,
                    flow->options().qbmm_bulk_gas_pool && face.physical_phase == options.liquid_phase,
                    &flow->options());
                // Aliasing does not allocate; the reserved vector preserves this exact immutable stage association.
                engine->face_stages.emplace_back(storage, storage->value);
            }
            source_engine = std::move(engine);
        }
        if (moving)
        {
            std::shared_ptr<PlanarMotionStorage> storage;
            collective_detail::collective_local_validation(mesh, "Allocate controller-owned planar motion",
                [&] { storage = std::make_shared<PlanarMotionStorage>(); });
            const auto& mutable_mesh =
                options.vented_surface ? options.vented_surface->mesh : options.planar_motion->mesh;
            const auto& motion_options =
                options.vented_surface ? options.vented_surface->motion : options.planar_motion->options;
            storage->value =
                ::new (static_cast<void*>(storage->memory)) Solver::PlanarMotion(mutable_mesh, motion_options);
            motion = std::shared_ptr<Solver::PlanarMotion>(storage, storage->value);
        }
        if (options.vented_surface)
        {
            vented_surface.emplace(*flow, options, *motion);
            collective_detail::collective_local_validation(mesh, "Vented surface initial diagnostics",
                [&] { diagnostics.vented_surface = vented_surface->initial_diagnostics(); });
        }
        const bool legacy_compatible =
            !flow->options().qbmm_bulk_gas_pool && !flow->options().qbmm_model.capillarity && !moving &&
            !options.body_acceleration && options.qbmm_source_substep_relative_tolerance == 0 &&
            (!options.qbmm_population ||
                (options.qbmm_population->laws.empty() && !options.qbmm_population->evaluate_joint)) &&
            flow->options().qbmm_model.velocity == QbmmModelOptions::Velocity::SharedCarrier &&
            std::ranges::all_of(flow->options().qbmm_families,
                [](const auto& family) { return !family || family->closure_versions().laws.empty(); });
        const Solver::ControllerRestartDiagnostics restart{
            options.mechanism->reactions().size(), nullptr, &diagnostics};
        lease.emplace(flow->acquire_controller_for(
            schema_signature, legacy_compatible, options.body_acceleration, motion.get(), &restart));
        diagnostics.flow.family_transport = flow->options().qbmm_model.family_transport;
    }

    Diagnostics totals(const std::vector<SpeciesSourceLedger>& ledgers, std::span<const Solver::CellSources> applied,
        std::span<const MixturePopulationEventReceipt> populations, const Solver::QbmmSourceCells& qbmm,
        const eqmom_native_detail::SourceBatch* sectional,
        std::span<const PressureConditionedThermalEvaluation> thermal, int correctors,
        const Solver::Diagnostics& flow_statistics) const
    {
        const auto nr = options.mechanism->reactions().size();
        std::vector<double> local, global;
        collective_detail::collective_local_validation(*flow->mesh(), "Reacting source reduction input",
            [&]
            {
                require(ledgers.size() == applied.size(), "Reaction diagnostics must match applied owned packets.");
                require(
                    nr <= (size_t(std::numeric_limits<int>::max()) - 5) / 3, "Too many reaction diagnostic entries.");
                std::vector<Sum> sums(3 * nr + 5);
                for (const auto& ledger : ledgers)
                {
                    for (size_t r = 0; r < nr; ++r)
                    {
                        sums[r] += ledger.reactionExtents.at(r);
                        sums[nr + r] += ledger.forwardReactionExtents.at(r);
                        sums[2 * nr + r] += ledger.reverseReactionExtents.at(r);
                    }
                    sums[3 * nr] += ledger.reactionHeat;
                    sums[3 * nr + 1] += ledger.externalHeat;
                    sums[3 * nr + 2] += ledger.transferEnergy;
                    sums[3 * nr + 3] += ledger.externalMass;
                }
                for (const auto& cell : qbmm)
                    for (const auto& family : cell)
                        if (family)
                            for (const auto& event : family->events)
                                for (const auto& raw : event.transfers)
                                    if (const auto* reservoir =
                                            std::get_if<QbmmReservoirExchange>(&raw.transfer.counterpart))
                                    {
                                        sums[3 * nr + 2] += reservoir->energy_j;
                                        const auto& species = options.mechanism->catalog().species();
                                        for (size_t i = 0; i < species.size(); ++i)
                                        {
                                            const double moles = raw.transfer.moles.at(i);
                                            sums[3 * nr + 3] +=
                                                (raw.into_family ? moles : -moles) * species[i].molarMass;
                                        }
                                    }
                if (sectional)
                    for (const auto& cell : sectional->cells)
                        for (const auto& family : cell)
                            if (family)
                                for (size_t s = 0; s < family->external_moles.size(); ++s)
                                    append_product(sums[3 * nr + 3], family->external_moles[s],
                                        options.mechanism->catalog().species()[s].molarMass);
                // These are the final applied physical packets, after every raw face/source cancellation.
                // Keep one rank-local sum across all cells and phases rather than first rounding cell totals.
                require(!source_engine->thermal_configuration || thermal.size() == applied.size(),
                    "Final thermal diagnostic receipt row mismatch.");
                for (size_t c = 0; c < applied.size(); ++c)
                {
                    const auto& energies = source_engine->thermal_configuration ? thermal[c].applied_phase_energy
                                                                                : applied[c].internal_energy;
                    for (const auto value : energies)
                        sums[3 * nr + 4] += value;
                }
                local.resize(sums.size());
                global.resize(sums.size());
                for (size_t i = 0; i < local.size(); ++i)
                {
                    const auto value = sums[i].value();
                    local[i] = static_cast<double>(value);
                    require(std::isfinite(value) && std::isfinite(local[i]) && (value == 0 || local[i] != 0),
                        "Reaction diagnostic overflow or underflow.");
                }
            });
        Teuchos::reduceAll(*flow->mesh()->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM,
            static_cast<int>(local.size()), local.data(), global.data());
        Diagnostics result;
        collective_detail::collective_local_validation(*flow->mesh(), "Reacting source reduction report",
            [&]
            {
                for (const auto value : global)
                    require(std::isfinite(value), "Global reaction diagnostic overflow.");
                result.correctors = correctors;
                result.reaction_extents.assign(global.begin(), global.begin() + nr);
                result.forward_reaction_extents.assign(global.begin() + nr, global.begin() + 2 * nr);
                result.reverse_reaction_extents.assign(global.begin() + 2 * nr, global.begin() + 3 * nr);
                result.chemical_heat = global[3 * nr];
                result.external_heat = global[3 * nr + 1];
                const double sectional_reservoir_energy = flow_statistics.eqmom_reservoir_energy;
                result.transfer_energy = global[3 * nr + 2] + sectional_reservoir_energy;
                result.external_mass = global[3 * nr + 3];
                result.net_thermal_energy =
                    global[3 * nr + 4] + (source_engine->thermal_configuration ? 0. : sectional_reservoir_energy);
                require(std::isfinite(result.transfer_energy) && std::isfinite(result.net_thermal_energy),
                    "Global reaction thermal energy overflow.");
                result.flow = flow_statistics;
            });
        // All ranks, including empty owners, reduce the same immutable physical-role layout.
        std::vector<double> local_numbers, global_numbers;
        const size_t np = options.phases.size();
        collective_detail::collective_local_validation(*flow->mesh(), "Population event diagnostics",
            [&]
            {
                require(populations.size() == applied.size() && np <= size_t(std::numeric_limits<int>::max()) / 3,
                    "Population diagnostics row/phase layout differs.");
                std::vector<Sum> totals(3 * np);
                for (size_t c = 0; c < populations.size(); ++c)
                {
                    const auto& receipt = populations[c];
                    require(receipt.births.size() == np && receipt.deaths.size() == np && receipt.changes.size() == np,
                        "Population receipt diagnostic shape differs.");
                    for (size_t p = 0; p < np; ++p)
                    {
                        totals[p] += receipt.births[p];
                        totals[np + p] += receipt.deaths[p];
                        totals[2 * np + p] += applied[c].population_number_changes.at(p);
                        if (sectional)
                            if (const auto& family = sectional->cells[c][p])
                            {
                                totals[p] += family->births;
                                totals[np + p] += family->deaths;
                            }
                        if (!qbmm.empty() && qbmm[c][p])
                            for (const auto& event : qbmm[c][p]->events)
                            {
                                if (event.kind == QbmmEventKind::Birth)
                                    totals[p] += qbmm_detail::source_receipt_number(event.gross_created[0]);
                                if (event.kind == QbmmEventKind::Disappearance)
                                    totals[np + p] += qbmm_detail::source_receipt_number(event.gross_consumed[0]);
                            }
                    }
                }
                local_numbers.resize(totals.size());
                global_numbers.resize(totals.size());
                for (size_t i = 0; i < totals.size(); ++i)
                    local_numbers[i] = population_source_detail::narrow(totals[i].value());
            });
        Teuchos::reduceAll(*flow->mesh()->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM,
            static_cast<int>(local_numbers.size()), local_numbers.data(), global_numbers.data());
        collective_detail::collective_local_validation(*flow->mesh(), "Population event global diagnostic report",
            [&]
            {
                for (double n : global_numbers)
                    require(std::isfinite(n), "Population global diagnostics overflow.");
                result.population_births.assign(global_numbers.begin(), global_numbers.begin() + np);
                result.population_deaths.assign(global_numbers.begin() + np, global_numbers.begin() + 2 * np);
                result.population_number_changes.assign(global_numbers.begin() + 2 * np, global_numbers.end());
            });
        return result;
    }
};

ReactingMixtureCoupler::ReactingMixtureCoupler(std::shared_ptr<Solver> solver, ReactingMixtureOptions options)
{
    require(bool(solver), "Reacting mixture controller requires shared solver ownership.");
    d = std::make_unique<Implementation>(std::move(solver), std::move(options));
}
ReactingMixtureCoupler::~ReactingMixtureCoupler() = default;
const std::shared_ptr<Solver>& ReactingMixtureCoupler::solver() const noexcept
{
    return d->flow;
}
const ReactingMixtureCoupler::Diagnostics& ReactingMixtureCoupler::diagnostics() const noexcept
{
    return d->diagnostics;
}

Solver::QbmmReport ReactingMixtureCoupler::qbmm_report() const
{
    return qbmm_report_impl(nullptr);
}

Solver::QbmmReport ReactingMixtureCoupler::qbmm_report(const Trial& trial) const
{
    return qbmm_report_impl(&trial);
}

Solver::QbmmReport ReactingMixtureCoupler::qbmm_report_impl(const Trial* trial) const
{
    collective_detail::collective_local_validation(*d->flow->mesh(), "Reacting QBMM report selection",
        [&]
        {
            require(!trial || (trial->d && trial->d->owner == this && trial->d->revision == d->generation),
                "Reacting QBMM report trial is empty, foreign or stale.");
        });
    return trial ? d->flow->qbmm_report(trial->d->flow) : d->flow->qbmm_report();
}

const Solver::State& ReactingMixtureCoupler::Trial::state() const
{
    require(bool(d), "Empty reacting mixture trial.");
    return d->flow.state();
}
const ReactingMixtureCoupler::Diagnostics& ReactingMixtureCoupler::Trial::diagnostics() const
{
    require(bool(d), "Empty reacting mixture trial.");
    return d->diagnostics;
}
const std::vector<SpeciesSourceLedger>& ReactingMixtureCoupler::Trial::local_sources() const
{
    require(bool(d), "Empty reacting mixture trial.");
    return d->ledgers;
}

const Solver::QbmmSourceCells& ReactingMixtureCoupler::Trial::local_qbmm_sources() const
{
    require(bool(d), "Empty reacting mixture trial.");
    return d->flow.qbmm_source_cells();
}
const std::vector<MixturePopulationEventReceipt>& ReactingMixtureCoupler::Trial::local_population_events() const
{
    require(bool(d), "Empty reacting mixture trial.");
    return d->population_events;
}

const std::shared_ptr<const eqmom_native_detail::SourceBatch>&
ReactingMixtureCoupler::Trial::eqmom_source_receipt() const
{
    require(bool(d), "Empty reacting mixture trial.");
    return d->flow.eqmom_source_receipt();
}

const std::shared_ptr<const PressureConditionedThermalBatch>& ReactingMixtureCoupler::Trial::interphase_receipt() const
{
    require(bool(d), "Empty reacting mixture trial.");
    return d->flow.conditioned_thermal_receipt();
}
std::span<const PressureConditionedThermalEvaluation> ReactingMixtureCoupler::Trial::final_thermal_evaluations() const
{
    require(bool(d), "Empty reacting mixture trial.");
    return d->flow.final_thermal_evaluations();
}

const Solver::TransportSnapshot& ReactingMixtureCoupler::Trial::transport_snapshot() const
{
    require(bool(d), "Empty reacting mixture trial.");
    return d->flow.transport_snapshot();
}

std::span<const Solver::PhaseFaceTransport> ReactingMixtureCoupler::Trial::owned_phase_transport() const
{
    require(bool(d), "Empty reacting mixture trial.");
    return d->flow.owned_phase_transport();
}

ReactingMixtureCoupler::Trial ReactingMixtureCoupler::preview(double dt)
{
    const auto& mesh = *d->flow->mesh();
    Solver::require_uniform_advancement(mesh, Solver::AdvancementOperation::ControllerPreview);
    collective_detail::collective_local_validation(mesh, "Reacting mixture timestep",
        [&] { require(std::isfinite(dt) && dt > 0, "Reacting mixture timestep must be positive and finite."); });
    collective_detail::require_uniform_value(mesh, dt, "Reacting mixture timestep");
    double target_surface = 0;
    if (d->options.planar_motion)
    {
        collective_detail::collective_local_validation(mesh, "Prescribed planar target law",
            [&]
            {
                target_surface = d->options.planar_motion->target_surface(d->flow->state().time, dt);
                require(std::isfinite(target_surface), "Prescribed planar target must be finite.");
            });
        collective_detail::require_uniform_value(mesh, target_surface, "Prescribed planar target");
    }
    std::shared_ptr<SourceReceipt> receipt;
    const auto make_provider = [&]
    {
        std::shared_ptr<const Solver::SourceStageProvider> provider;
        collective_detail::collective_local_validation(mesh, "Allocate immutable source provider",
            [&]
            {
                receipt = std::make_shared<SourceReceipt>();
                if (d->options.qbmm_source_substep_relative_tolerance > 0)
                    receipt->qbmm_source_schedule.assign(mesh.num_owned_cells(), 1);
                if (d->options.eqmom_substep_controls && d->options.eqmom_retain_substep_schedule)
                    receipt->eqmom_source_schedules.resize(mesh.num_owned_cells(),
                        std::vector<eqmom_source_detail::SubstepSchedule>(d->options.phases.size()));
                provider = std::make_shared<const Solver::SourceStageProvider>(Solver::SourceStageProvider{
                    "ReactingMixtureCoupler:" + d->options.source_identity +
                        (d->options.population_events
                                ? (":population:" + std::to_string(d->options.population_events->identity.size()) +
                                      ":" + d->options.population_events->identity + ":" +
                                      std::to_string(d->options.population_events->revision))
                                : std::string{}) +
                        (d->options.qbmm_population
                                ? (":qbmm:" + std::to_string(d->options.qbmm_population->metadata.identity.size()) +
                                      ":" + d->options.qbmm_population->metadata.identity + ":" +
                                      std::to_string(d->options.qbmm_population->metadata.revision))
                                : std::string{}) +
                        (d->options.eqmom_population
                                ? (":eqmom:" + std::to_string(d->options.eqmom_population->metadata.identity.size()) +
                                      ":" + d->options.eqmom_population->metadata.identity + ":" +
                                      std::to_string(d->options.eqmom_population->metadata.revision))
                                : std::string{}) +
                        (d->flow->options().qbmm_bulk_gas_pool
                                ? (":qbmm-pool:" + std::to_string(d->flow->options().qbmm_bulk_gas_pool->fingerprint()))
                                : std::string{}) +
                        (d->options.planar_motion
                                ? (":motion:" + std::to_string(d->options.planar_motion->identity.size()) + ":" +
                                      d->options.planar_motion->identity + ":" +
                                      std::to_string(d->options.planar_motion->revision))
                                : std::string{}) +
                        (d->options.interphase
                                ? (":interphase:" + std::to_string(d->options.interphase->metadata.identity.size()) +
                                      ":" + d->options.interphase->metadata.identity + ":" +
                                      std::to_string(d->options.interphase->metadata.revision))
                                : std::string{}),
                    d->options.source_revision, d->options.mechanism->catalog().fingerprint(),
                    [engine = d->source_engine, receipt](const Solver::SourceStageContext& context)
                    {
                        // This is a communicating stage. Its local chemistry and each face stage own their fences.
                        auto prepared =
                            engine->prepare(context, receipt->qbmm_source_schedule, receipt->eqmom_source_schedules);
                        engine->validate_face_receipts(prepared, context);
                        Solver::SourceStageResult result;
                        collective_detail::collective_local_validation(context.mesh, "Retain composed source receipt",
                            [&]
                            {
                                receipt->transport = context.transport;
                                receipt->prepared = std::move(prepared);
                                result = receipt->prepared.result;
                            });
                        return result;
                    },
                    d->options.source_relative_tolerance, d->options.maximum_correctors, d->options.body_acceleration});
            });
        return provider;
    };
    const bool has_qbmm = !d->flow->options().qbmm_families.empty();
    std::optional<reacting_vessel_thermal_detail::ReactingVesselThermal::PreviewSession> vessel_session;
    if (d->vessel_thermal)
        vessel_session.emplace(d->vessel_thermal->begin_preview(*d->flow, d->flow->state().time, dt));
    auto* vessel_tx = vessel_session ? &vessel_session->transaction() : nullptr;

    std::optional<reacting_surface_detail::Preview> vented_preview;
    std::shared_ptr<Trial::Data> data;
    try
    {
        auto flow_trial = [&]
        {
            if (d->vented_surface)
            {
                const auto& controls = *d->options.vented_surface;
                const vented_detail::Boundary boundary{
                    controls.ambient_pressure, d->vented_surface->cap_faces(), controls.escape_eqmom};
                std::function<Solver::Trial(double)> stage_flow;
                collective_detail::collective_local_validation(mesh, "Prepare vented flow preview callback",
                    [&]
                    {
                        stage_flow = [&](double elevation)
                        {
                            return d->flow->preview_vented(
                                dt, *d->motion, elevation, make_provider(), &*d->lease, boundary, vessel_tx);
                        };
                    });
                vented_preview.emplace(d->vented_surface->preview(*d->flow, d->options, *d->motion, dt, stage_flow));
                return std::move(vented_preview->flow);
            }
            auto provider = make_provider();
            if (d->motion)
            {
                if (vessel_tx)
                    return d->flow->preview_planar_impl(dt, *d->motion, target_surface, {}, std::move(provider),
                        &*d->lease, has_qbmm, nullptr, vessel_tx);
                return has_qbmm ? d->flow->preview_ale_with_qbmm_sources(
                                      dt, *d->motion, target_surface, std::move(provider), &*d->lease)
                                : d->flow->preview_ale_with_sources(
                                      dt, *d->motion, target_surface, std::move(provider), &*d->lease);
            }
            if (vessel_tx)
                return d->flow->preview_impl(
                    dt, {}, std::move(provider), &*d->lease, nullptr, has_qbmm, nullptr, {}, nullptr, vessel_tx);
            return has_qbmm ? d->flow->preview_with_qbmm_sources(dt, std::move(provider), &*d->lease)
                            : d->flow->preview_with_sources(dt, std::move(provider), &*d->lease);
        }();
        collective_detail::collective_local_validation(mesh, "Reacting mixture immutable source receipt",
            [&]
            {
                require(receipt->transport == flow_trial.transport_snapshot(),
                    "Reaction receipt does not match the accepted transport trial.");
                require(identical_sources(receipt->prepared.result.sources, flow_trial.integrated_sources()),
                    "Reaction receipt does not match the exact applied source packets.");
                require(
                    receipt->prepared.result.thermal_receipt.get() == flow_trial.conditioned_thermal_receipt().get(),
                    "Interphase receipt does not match the exact frozen flow thermal plan.");
                require(receipt->prepared.result.eqmom_sources.get() == flow_trial.eqmom_source_receipt().get(),
                    "EQMOM source receipt does not match the exact frozen flow source stage.");
                if (flow_trial.conditioned_thermal_receipt())
                {
                    const auto evaluations = flow_trial.final_thermal_evaluations();
                    require(
                        evaluations.size() == flow_trial.state().cells.size(), "Final thermal receipt layout differs.");
                    for (size_t c = 0; c < evaluations.size(); ++c)
                        for (size_t a = 0; a < evaluations[c].phases.size(); ++a)
                        {
                            const auto& x = evaluations[c].phases[a];
                            const auto& y = flow_trial.state().cells[c].phases[a];
                            require(x.thermodynamics.get() == y.thermodynamics.get() && x.moles == y.moles &&
                                        x.internal_energy == y.internal_energy && x.temperature == y.temperature &&
                                        x.absolute_pressure == y.absolute_pressure,
                                "Final thermal evaluation does not match the exact accepted phase state.");
                        }
                }
                const auto events = flow_trial.integrated_gross_events();
                const auto& supplied = receipt->prepared.result.gross_events;
                require(events.size() == supplied.size(), "Reaction receipt gross cell layout differs.");
                const auto enabled = std::ranges::count_if(
                    d->flow->options().qbmm_families, [](const auto& family) { return bool(family); });
                const auto pool_width =
                    d->flow->options().qbmm_bulk_gas_pool
                        ? Solver::qbmm_pool_gross_width(d->options.mechanism->catalog().species().size())
                        : 0;
                const auto native_width =
                    Solver::QbmmSourceReceipt::gross_channels * static_cast<size_t>(enabled) + pool_width;
                for (size_t c = 0; c < events.size(); ++c)
                    require(events[c].size() == supplied[c].size() + native_width &&
                                std::ranges::equal(std::span(events[c]).first(supplied[c].size()), supplied[c]),
                        "Reaction receipt does not match the exact provider-supplied gross channels.");
            });
        const Solver::SourceStageContext final_context{flow_trial.transport_snapshot(), flow_trial.state(), mesh};
        // ALE receipts were producer/phase/epoch validated inside the active source callback.
        // The exact immutable transport/source/gross equality above binds that proof to the retained trial.
        // Its live geometry is now rolled back, so only fixed-grid previews repeat live-epoch validation.
        if (!d->motion)
            d->source_engine->validate_face_receipts(receipt->prepared, final_context);
        if (!d->flow->options().qbmm_families.empty())
            d->flow->finalize_qbmm_balances(
                flow_trial, std::span<const SpeciesSourceLedger>(receipt->prepared.ledgers));
        auto statistics = d->totals(receipt->prepared.ledgers, flow_trial.integrated_sources(),
            receipt->prepared.population_events, flow_trial.qbmm_source_cells(),
            flow_trial.eqmom_source_receipt().get(), flow_trial.final_thermal_evaluations(),
            flow_trial.diagnostics().source_evaluations, flow_trial.diagnostics());
        if (has_qbmm)
        {
            const auto comm = mesh.owned_cell_map()->getComm();
            Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &receipt->prepared.maximum_qbmm_source_substeps,
                &statistics.maximum_qbmm_source_substeps);
            Teuchos::reduceAll(*comm, Teuchos::REDUCE_SUM, 1, &receipt->prepared.qbmm_source_substep_retries,
                &statistics.qbmm_source_substep_retries);
        }
        std::optional<MixtureVesselThermalDiagnostics> vessel_summary;
        if (d->vessel_thermal)
        {
            collective_detail::collective_local_validation(mesh, "Retained vessel thermal receipt presence",
                [&]
                {
                    require(flow_trial.diagnostics().vessel_thermal.has_value() &&
                                bool(flow_trial.vessel_thermal_candidate),
                        "Vessel thermal flow trial is missing its retained receipt or participant candidate.");
                });
            vessel_summary = d->vessel_thermal->summarize_diagnostics(mesh, *flow_trial.diagnostics().vessel_thermal);
        }
        collective_detail::collective_local_validation(mesh, "Retain immutable reacting trial",
            [&]
            {
                data = std::make_shared<Trial::Data>();
                data->owner = this;
                data->revision = d->generation;
                data->diagnostics = std::move(statistics);
                data->vessel_thermal = flow_trial.vessel_thermal_candidate;
                data->flow = std::move(flow_trial);
                data->ledgers = std::move(receipt->prepared.ledgers);
                data->face_receipts = std::move(receipt->prepared.face_receipts);
                data->population_events = std::move(receipt->prepared.population_events);
                if (vented_preview)
                {
                    data->vented_surface.emplace(std::move(vented_preview->surface));
                    data->diagnostics.vented_surface.emplace(std::move(vented_preview->diagnostics));
                }
                if (vessel_summary)
                    data->diagnostics.vessel_thermal = std::move(*vessel_summary);
            });
        // The flow trial retains the immutable provider lifetime. Release this
        // temporary duplicate only after exact receipt verification and publication.
        *receipt = {};
        if (vessel_session)
            vessel_session->restore_accepted(mesh);
    }
    catch (...)
    {
        if (vessel_session)
            vessel_session->restore_accepted(mesh);
        throw;
    }
    Trial result;
    result.d = std::move(data);
    return result;
}

void ReactingMixtureCoupler::commit(const Trial& trial)
{
    const auto& mesh = *d->flow->mesh();
    Solver::require_uniform_advancement(mesh, Solver::AdvancementOperation::ControllerCommit);
    Diagnostics candidate;
    std::optional<reacting_surface_detail::Checkpoint> surface;
    collective_detail::collective_local_validation(mesh, "Reacting mixture commit preflight",
        [&]
        {
            require(trial.d && trial.d->owner == this && trial.d->revision == d->generation,
                "Reacting mixture trial is foreign, stale or already committed.");
            require(d->generation != std::numeric_limits<std::uint64_t>::max(),
                "Reacting mixture controller generation exhausted.");
            candidate = trial.d->diagnostics;
            if (d->vented_surface)
            {
                require(
                    trial.d->vented_surface.has_value(), "Vented surface trial has no retained receiver candidate.");
                surface.emplace(d->vented_surface->prepare_commit(*trial.d->vented_surface));
            }
        });
    if (!d->motion)
        d->flow->require_fixed_trial_selection(trial.d->flow);
    const Solver::ControllerRestartDiagnostics diagnostics{d->options.mechanism->reactions().size(), &candidate};
    std::optional<reacting_vessel_thermal_detail::ReactingVesselThermal::CommitStaging> vessel_commit;
    if (d->vessel_thermal)
        vessel_commit.emplace(d->vessel_thermal->prepare_commit(mesh, trial.d->vessel_thermal));
    try
    {
        if (d->motion)
            d->flow->commit_planar_impl(trial.d->flow, *d->motion, &*d->lease, &diagnostics);
        else
            d->flow->commit_fixed(trial.d->flow, &*d->lease, &diagnostics);
    }
    catch (...)
    {
        if (vessel_commit)
            vessel_commit->rollback(mesh);
        throw;
    }
    if (surface)
        d->vented_surface->publish(std::move(*surface));
    if (vessel_commit)
        vessel_commit->publish();
    if (d->motion && candidate.flow.turbulence)
    {
        const auto& accepted = *d->flow->diagnostics().turbulence;
        candidate.flow.turbulence->geometry_epoch = accepted.geometry_epoch;
        candidate.flow.turbulence->wall_distance_epoch = accepted.wall_distance_epoch;
    }
    d->diagnostics = std::move(candidate);
    ++d->generation;
}
ReactingMixtureCoupler::Diagnostics ReactingMixtureCoupler::advance(double dt)
{
    const auto trial = preview(dt);
    commit(trial);
    return d->diagnostics;
}
ReactingMixtureCoupler::Checkpoint ReactingMixtureCoupler::checkpoint() const
{
    Checkpoint result;
    result.owner = this;
    result.flow = d->motion ? d->flow->checkpoint(*d->motion) : d->flow->checkpoint();
    collective_detail::collective_local_validation(*d->flow->mesh(), "Reacting mixture checkpoint capture",
        [&]
        {
            result.diagnostics = d->diagnostics;
            result.diagnostics.flow.body_acceleration_m_per_s2 = result.flow.diagnostics.body_acceleration_m_per_s2;
            if (d->vented_surface)
                result.vented_surface =
                    std::make_shared<const reacting_surface_detail::Checkpoint>(d->vented_surface->checkpoint());
        });
    if (d->vessel_thermal)
        result.vessel_thermal = d->vessel_thermal->checkpoint(*d->flow->mesh());
    return result;
}
void ReactingMixtureCoupler::restore(const Checkpoint& checkpoint)
{
    collective_detail::require_uniform_value(*d->flow->mesh(), d->generation, "Reacting mixture restore generation");
    Diagnostics restored;
    std::optional<reacting_surface_detail::Checkpoint> surface;
    collective_detail::collective_local_validation(*d->flow->mesh(), "Reacting mixture checkpoint owner",
        [&]
        {
            require(checkpoint.owner == this, "Reacting mixture checkpoint belongs to another controller.");
            require(d->generation != std::numeric_limits<std::uint64_t>::max(),
                "Reacting mixture controller generation exhausted.");
            restored = checkpoint.diagnostics;
            if (d->vented_surface)
            {
                require(bool(checkpoint.vented_surface), "Vented surface checkpoint has no receiver state.");
                surface.emplace(d->vented_surface->prepare_restore(*checkpoint.vented_surface));
            }
        });
    if (!d->motion)
        d->flow->require_fixed_checkpoint_selection(checkpoint.flow);
    std::optional<reacting_vessel_thermal_detail::ReactingVesselThermal::CommitStaging> vessel_restore;
    if (d->vessel_thermal)
        vessel_restore.emplace(d->vessel_thermal->prepare_restore(*d->flow->mesh(), checkpoint.vessel_thermal));
    try
    {
        if (d->motion)
            d->flow->restore(checkpoint.flow, *d->motion, &*d->lease);
        else
            d->flow->restore(checkpoint.flow, &*d->lease);
    }
    catch (...)
    {
        if (vessel_restore)
            vessel_restore->rollback(*d->flow->mesh());
        throw;
    }
    if (surface)
        d->vented_surface->publish(std::move(*surface));
    if (vessel_restore)
        vessel_restore->disarm();
    if (d->motion && restored.flow.turbulence)
    {
        const auto& accepted = *d->flow->diagnostics().turbulence;
        restored.flow.turbulence->geometry_epoch = accepted.geometry_epoch;
        restored.flow.turbulence->wall_distance_epoch = accepted.wall_distance_epoch;
    }
    d->diagnostics = std::move(restored);
    ++d->generation;
}

std::vector<std::byte> ReactingMixtureCoupler::serialize_qbmm_restart() const
{
    require(!d->vented_surface, "Vented surface state requires the coupled portable restart format.");
    require(
        !d->vessel_thermal, "Vessel thermal participant state requires the Phase 6 coupled portable restart format.");
    require(d->flow->options().turbulence.model == TurbulenceModelType::Laminar,
        "Turbulent Low-Mach mixture state requires the Phase 6 coupled portable restart format.");
    if (!d->motion && !d->flow->options().qbmm_model.bulk_gas_conversion &&
        !d->flow->options().qbmm_model.capillarity && !uses_qbmm_explicit_transport(d->flow->options().qbmm_model))
        return d->flow->serialize_qbmm_restart();
    const auto* target = d->options.planar_motion.get();
    const Solver::ControllerRestartDiagnostics diagnostics{d->options.mechanism->reactions().size(), &d->diagnostics};
    return d->flow->serialize_qbmm_restart_impl(
        d->motion.get(), target ? std::string_view(target->identity) : "", target ? target->revision : 0, &diagnostics);
}

void ReactingMixtureCoupler::restore_qbmm_restart(std::span<const std::byte> payload)
{
    require(!d->vented_surface, "Vented surface state requires the coupled portable restart format.");
    require(
        !d->vessel_thermal, "Vessel thermal participant state requires the Phase 6 coupled portable restart format.");
    require(d->flow->options().turbulence.model == TurbulenceModelType::Laminar,
        "Turbulent Low-Mach mixture state requires the Phase 6 coupled portable restart format.");
    const auto& mesh = *d->flow->mesh();
    collective_detail::require_uniform_value(mesh, d->generation, "Reacting mixture restart generation");
    require(d->generation != std::numeric_limits<std::uint64_t>::max(),
        "Reacting mixture controller generation exhausted.");
    Diagnostics restored;
    const auto* target = d->options.planar_motion.get();
    const Solver::ControllerRestartDiagnostics diagnostics{d->options.mechanism->reactions().size(), nullptr, &restored,
        d->source_engine.get(), [](const void* context, const Solver::State& candidate)
        {
            const auto& engine = *static_cast<const SourceEngine*>(context);
            for (const auto& cell : candidate.cells)
                (void) engine.species(cell);
        }};
    d->flow->restore_qbmm_restart_impl(payload, d->motion.get(), target ? std::string_view(target->identity) : "",
        target ? target->revision : 0, &*d->lease, &diagnostics);
    d->diagnostics = std::move(restored);
    ++d->generation;
}

std::vector<std::byte> ReactingMixtureCoupler::serialize_coupled_restart() const
{
    const reacting_coupled_restart_detail::CouplerView view{*d->flow, d->options, d->motion.get(), &*d->lease,
        d->vented_surface ? &*d->vented_surface : nullptr, d->vessel_thermal ? &*d->vessel_thermal : nullptr,
        d->diagnostics, d->generation, d->configuration_signature, {}};
    return reacting_coupled_restart_detail::Access::serialize(view);
}

void ReactingMixtureCoupler::restore_coupled_restart(std::span<const std::byte> payload)
{
    const reacting_coupled_restart_detail::CouplerView view{*d->flow, d->options, d->motion.get(), &*d->lease,
        d->vented_surface ? &*d->vented_surface : nullptr, d->vessel_thermal ? &*d->vessel_thermal : nullptr,
        d->diagnostics, d->generation, d->configuration_signature,
        [engine = d->source_engine.get()](const Solver::State& candidate)
        {
            for (const auto& cell : candidate.cells)
                (void) engine->species(cell);
        }};
    reacting_coupled_restart_detail::Access::restore(view, payload);
}

void ReactingMixtureCoupler::restore_qbmm_checkpoint(
    const Solver& previous, const Solver::Checkpoint& saved, const Solver::QbmmInitialization& initialization)
{
    const auto& mesh = *d->flow->mesh();
    collective_detail::require_uniform_value(mesh, d->generation, "Reacting mixture migration generation");
    Diagnostics restored;
    collective_detail::collective_local_validation(mesh, "Reacting mixture checkpoint migration",
        [&]
        {
            require(!d->motion && d->generation != std::numeric_limits<std::uint64_t>::max(),
                "Reacting mixture checkpoint migration requires fixed geometry and a live generation.");
            restored.flow = saved.diagnostics;
        });
    d->flow->restore_qbmm_checkpoint(previous, saved, initialization, &*d->lease);
    const auto& migrated = d->flow->diagnostics();
    restored.flow.family_transport = migrated.family_transport;
    restored.flow.body_acceleration_m_per_s2 = migrated.body_acceleration_m_per_s2;
    restored.flow.impulse_parts = migrated.impulse_parts;
    d->diagnostics = std::move(restored);
    ++d->generation;
}
} // namespace SimpleFluid::Reacting
