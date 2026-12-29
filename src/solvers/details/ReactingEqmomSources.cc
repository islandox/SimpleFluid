/** @file ReactingEqmomSources.cc
 * @brief Constructive source transactions on actual post-interphase donors, with optional detached cell work.
 */
#include "solvers/details/ReactingEqmomSources.hh"
#include "MoM/details/EqmomNodePreview.hh"
#include "MoM/details/EqmomThermalClosures.hh"
#include "solvers/details/LowMachConditionedThermal.hh"
#include "solvers/details/LowMachFilmResponse.hh"
#include "solvers/details/LowMachQbmmConfiguration.hh"
#include "solvers/details/LowMachQbmmLawInputs.hh"
#include "utils/Require.hh"
#include "utils/details/FloatingPointMode.hh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <ostream>
#include <set>
#include <stdexcept>

namespace SimpleFluid::Reacting::eqmom_native_detail
{
namespace
{
namespace Faces = low_mach_faces;
using Sum = detail::binary64::Sum;
using qbmm_configuration_detail::compartment;

void validate_enthalpy(const PartialMolarEnthalpyLaw& law, std::uint64_t schema)
{
    const auto& b = law.bounds;
    require(!law.metadata.identity.empty() && law.metadata.revision > 0 && law.metadata.schema_fingerprint == schema &&
                law.evaluate && std::isfinite(b.minimum_temperature) && std::isfinite(b.maximum_temperature) &&
                std::isfinite(b.minimum_pressure) && std::isfinite(b.maximum_pressure) && b.minimum_temperature > 0 &&
                b.maximum_temperature > b.minimum_temperature && b.minimum_pressure > 0 &&
                b.maximum_pressure > b.minimum_pressure,
        "EQMOM partial molar enthalpy requires a valid provider identity, EOS domain and catalog.");
}

void require_counterpart(const ReactingMixtureOptions& options, const EqmomPopulationSchema& family,
    const EqmomTransferCounterpart& counterpart)
{
    if (const auto* phase = std::get_if<EqmomPhaseExchange>(&counterpart))
    {
        const bool dissolved = *phase == EqmomPhaseExchange::Dissolved;
        const auto& bulk = options.eqmom_population->bulk_gas_phase;
        require(dissolved || (*phase == EqmomPhaseExchange::BulkGas && bulk),
            "EQMOM BulkGas exchange requires an explicit ordinary Resolved gas binding.");
        const auto& binding = options.phases[dissolved ? options.liquid_phase : *bulk];
        const auto kind = dissolved ? SpeciesPhase::Dissolved : SpeciesPhase::Resolved;
        const auto& catalog = family.catalog();
        const auto fractions = family.mass_fractions();
        for (std::size_t s = 0; s < fractions.size(); ++s)
            if (fractions[s] > 0)
                require(compartment(binding, s) == kind && catalog.allows(catalog.species()[s].id, kind),
                    "EQMOM exchange species must belong to its declared native counterpart compartment.");
        return;
    }
    const auto& reservoir = std::get<EqmomReservoirExchange>(counterpart);
    require(std::ranges::find(options.eqmom_population->reservoirs, reservoir.identity,
                &MixtureEqmomReservoir::identity) != options.eqmom_population->reservoirs.end(),
        "EQMOM source references an undeclared external reservoir.");
}

void validate_counterparts(
    const ReactingMixtureOptions& options, const EqmomPopulationSchema& family, const EqmomEventBatch& batch)
{
    const auto check = [&](const auto& counterpart) { require_counterpart(options, family, counterpart); };
    if (batch.growth)
        check(batch.growth->counterpart);
    for (const auto& event : batch.birth_atoms)
        check(event.counterpart);
    for (const auto& event : batch.birth_kernels)
        check(event.counterpart);
    if (batch.disappearance)
        check(batch.disappearance->counterpart);
    if (batch.film)
        check(EqmomPhaseExchange::Dissolved);
    if (batch.lower_outlet)
        check(*batch.lower_outlet);
    if (batch.upper_outlet)
        check(*batch.upper_outlet);
}

// Pure-component enthalpy is the molar EOS result; the built-in ideal mixture is additive by construction.
std::shared_ptr<const PartialMolarEnthalpyLaw> eos_enthalpy(std::shared_ptr<const MixtureThermodynamics> eos)
{
    const auto bounds = eos->bounds();
    const auto catalog = eos->catalog().fingerprint();
    return std::make_shared<const PartialMolarEnthalpyLaw>(PartialMolarEnthalpyLaw{{"native EQMOM gas EOS", 1, catalog},
        bounds, [eos = std::move(eos)](double temperature, double pressure, std::span<const double> fractions)
        {
            const auto count = fractions.size();
            PartialMolarEnthalpyPoint result{
                std::vector<double>(count), std::vector<double>(count), std::vector<double>(count)};
            if (const auto ideal = eos->builtin_ideal_gas_identity())
            {
                for (std::size_t s = 0; s < count; ++s)
                {
                    const auto& caloric = ideal->caloric[s];
                    result.value[s] =
                        std::fma(caloric.molar_heat_capacity_v, temperature - caloric.reference_temperature,
                            caloric.reference_internal_energy) +
                        ideal->gas_constant * temperature;
                    result.temperature[s] = caloric.molar_heat_capacity_v + ideal->gas_constant;
                }
                return result;
            }
            const auto property = eos->evaluate(temperature, pressure, fractions);
            const double volume = 1. / property.density, work = pressure * volume;
            for (std::size_t s = 0; s < count; ++s)
                if (fractions[s] > 0.)
                {
                    const double molar_mass = eos->catalog().species()[s].molarMass;
                    result.value[s] = molar_mass * property.enthalpy;
                    result.temperature[s] = molar_mass * (property.internal_energy_temperature -
                                                             work * (property.density_temperature / property.density));
                    result.pressure[s] = molar_mass * (property.internal_energy_pressure + volume -
                                                          work * (property.density_pressure / property.density));
                }
            return result;
        }});
}

std::vector<std::vector<double>> phase_moles(const Solver::CellState& cell)
{
    std::vector<std::vector<double>> result;
    result.reserve(cell.phases.size());
    for (const auto& phase : cell.phases)
        result.push_back(phase.moles);
    return result;
}

SourceStock source_stock(
    const EqmomPopulationSchema& family, EqmomPopulationState population, std::vector<double> moles)
{
    auto moments = eqmom_unpack_moments(family, population.number, moles, population.shape);
    auto rule = build_eqmom_quadrature(family, moments, invert_eqmom_moments(family, moments));
    return {std::move(population), std::move(moles), std::move(moments), std::move(rule)};
}

struct SourceSummary
{
    const EqmomPopulationSchema& family;
    GrossEventMass& event_mass;
    eqmom_thermal_detail::ReplayWindow window;
    std::vector<Sum> reduction, activity;
    Sum births, deaths, count_change;
    bool has_allocations = false;

    SourceSummary(const EqmomPopulationSchema& schema, GrossEventMass& mass)
        : family(schema), event_mass(mass), reduction(schema.total_moment_width()),
          activity(2 * (reduction.size() + schema.catalog().species().size()))
    {
    }

    void accept(std::shared_ptr<const EqmomSubstepReplayRecord>& step)
    {
        const auto nm = reduction.size();
        const auto book = [&](std::size_t slot, double value) { activity[2 * slot + (value < 0)] += std::abs(value); };
        has_allocations |= !step->allocations.empty();
        count_change += step->breakup_count;
        count_change += -step->coalescence_count;
        event_mass.has_collision |= step->breakup_count > 0. || step->coalescence_count > 0.;
        if (step->beta_reduction)
            for (std::size_t r = 0; r < family.segments().size(); ++r)
                if (family.segments()[r].cubic_beta1())
                    require(std::ranges::equal(step->successor_moments.segment(family, r),
                                step->beta_reduction->physical_successor.segment(family, r)),
                        "EQMOM source reduction changed a native cubic Beta1 invariant.");
        for (std::size_t k = 0; k < nm; ++k)
        {
            book(k, step->signed_moment_change.moments.at(k));
            if (step->beta_reduction)
            {
                reduction[k] += step->successor_moments.moments.at(k);
                reduction[k] += -step->beta_reduction->physical_successor.moments.at(k);
            }
        }
        bool has_outlet = false;
        for (const auto& allocation : step->allocations)
        {
            using enum EqmomAllocationKind;
            if (allocation.kind == Birth)
            {
                births += allocation.count;
                count_change += allocation.count;
                event_mass.birth_kg = std::max(event_mass.birth_kg, allocation.product_mass_kg);
            }
            if (allocation.kind == Disappearance || allocation.kind == LowerOutlet || allocation.kind == UpperOutlet)
            {
                deaths += allocation.count;
                count_change += -allocation.count;
                event_mass.death_kg = std::max(event_mass.death_kg, allocation.donor_mass_kg);
                has_outlet |= allocation.kind != Disappearance;
            }
            for (std::size_t s = 0; s < allocation.family_mole_change.size(); ++s)
                book(nm + s, allocation.family_mole_change[s]);
        }
        if (has_outlet)
            // Terminal receipts hold the exit mass, which can be zero. The other
            // allocations bound the path that led there, including a film donor
            // on an unbounded support and a coalescence or breakup product.
            for (const auto& allocation : step->allocations)
                event_mass.death_kg = std::max({event_mass.death_kg, allocation.donor_mass_kg,
                    allocation.second_donor_mass_kg, allocation.product_mass_kg, allocation.second_product_mass_kg});
        eqmom_thermal_detail::compact_native_replay(family, step, window);
    }

    void publish(SourceReceipt& receipt, std::vector<double>& gross) const
    {
        for (const auto& moment : reduction)
            receipt.beta_reduction_moment_change.moments.push_back(moment.value());
        for (const auto& channel : activity)
        {
            const double magnitude = channel.value();
            require(std::isfinite(magnitude) && magnitude >= 0, "EQMOM gross source channel overflow.");
            gross.push_back(magnitude);
        }
        receipt.births = births.value();
        receipt.deaths = deaths.value();
        receipt.count_change = count_change.value();
        require(std::isfinite(receipt.births) && std::isfinite(receipt.deaths) && std::isfinite(receipt.count_change),
            "EQMOM source count ledger overflow.");
        event_mass.births = receipt.births;
        event_mass.deaths = receipt.deaths;
        gross.push_back(receipt.births);
        gross.push_back(receipt.deaths);
    }
};

void book_material(const ReactingMixtureOptions& options, const eqmom_source_detail::NativeMaterialSteps& steps,
    std::size_t cell, std::size_t family_phase, CellSpeciesState& donor, Faces::RawAmounts& raw,
    Faces::LocalSourceAccumulator& sums, SourceReceipt& receipt)
{
    const auto& catalog = options.mechanism->catalog();
    const auto ns = catalog.species().size();
    std::vector<Sum> external(ns);
    Faces::validate_raw_inventory(catalog, donor, raw);
    const auto book_phase =
        [&](std::size_t p, const std::vector<eqmom_source_detail::NativeMaterialStep::Inventory>& inventory)
    {
        const auto& binding = options.phases[p];
        for (std::size_t s = 0; s < ns; ++s)
        {
            const auto kind = compartment(binding, s);
            const auto id = catalog.species()[s].id;
            auto& current = raw.at(Faces::raw_amount_slot(catalog, donor, id, {kind, binding.population}));
            auto margin = detail::binary64::storage_sum(current);
            for (double debit : inventory[s].original_debit)
                margin += -debit;
            require(std::isfinite(margin.value()) && margin.value() >= 0,
                "EQMOM source overdraws its actual raw material donor.");
            for (double amount : inventory[s].change)
            {
                Faces::add_raw_amount(current, amount);
                sums.add_material(cell, p, s, amount);
            }
        }
    };
    for (const auto& step : steps)
    {
        book_phase(family_phase, step.family);
        book_phase(options.liquid_phase, step.dissolved);
        if (const auto bulk = options.eqmom_population->bulk_gas_phase)
            book_phase(*bulk, step.bulk_gas);
        for (std::size_t s = 0; s < ns; ++s)
            for (double amount : step.external[s])
                external[s] += amount;
    }
    donor = Faces::project_raw_inventory(catalog, donor, raw);
    for (const auto& moles : external)
        receipt.external_moles.push_back(moles.value());
}
} // namespace

void validate_configuration(const Solver& flow, const ReactingMixtureOptions& options)
{
    const auto& families = flow.options().eqmom_families;
    require(!options.eqmom_population || !families.empty(), "EQMOM sources require native family bindings.");
    require(!options.eqmom_substep_controls || options.eqmom_population,
        "EQMOM substep controls require a constructive source provider.");
    if (families.empty())
        return;
    const auto bound = [&](std::size_t p) { return p < families.size() && bool(families[p]); };
    const auto bound_name = [&](const std::string& name)
    {
        return std::ranges::any_of(
            families, [&](const auto& family) { return family && family->population() == name; });
    };
    if (options.population_events)
    {
        const auto& names = options.population_events->populations;
        require(!names.empty() && std::ranges::none_of(names, bound_name),
            "A coexisting count-only law must declare only populations outside the sectional EQMOM bindings.");
    }
    for (const auto& reaction : options.mechanism->reactions())
        for (const auto& term : reaction.changes)
            require(term.phase != SpeciesPhase::Dispersed || !bound_name(term.population),
                "Unpaired chemistry cannot change sectional EQMOM material.");
    for (const auto& face : options.face_transport)
        require(
            !face.diffusion || !bound(face.physical_phase), "Unpaired face diffusion cannot change EQMOM material.");
    if (options.interphase)
        for (const auto& stage : options.interphase->configuration->stages)
            for (const auto& slot : stage.material)
                require(!bound(slot.donor) && !bound(slot.recipient),
                    "Unpaired interphase slots cannot change sectional EQMOM material.");
    if (!options.eqmom_population)
        return;
    const auto& provider = *options.eqmom_population;
    const auto fingerprint = options.mechanism->catalog().fingerprint();
    require(!provider.metadata.identity.empty() && provider.metadata.revision > 0 &&
                provider.metadata.schema_fingerprint == fingerprint && provider.evaluate,
        "EQMOM source provider requires immutable identity, revision, catalog and callback.");
    require(provider.event_execution == MixtureEqmomProvider::EventExecution::OwnerOnly ||
                provider.event_execution == MixtureEqmomProvider::EventExecution::DetachedThreadSafe,
        "Invalid native EQMOM event execution policy.");
    require(provider.gas_enthalpy.empty() || provider.gas_enthalpy.size() == families.size(),
        "EQMOM gas enthalpy must use the EOS-indexed phase layout.");
    for (std::size_t p = 0; p < provider.gas_enthalpy.size(); ++p)
        if (const auto& law = provider.gas_enthalpy[p])
        {
            require(bound(p), "EQMOM gas enthalpy references an unbound phase.");
            validate_enthalpy(*law, fingerprint);
        }
    if (provider.dissolved_enthalpy)
        validate_enthalpy(*provider.dissolved_enthalpy, fingerprint);
    if (const auto bulk = provider.bulk_gas_phase)
        require(*bulk < options.phases.size() && flow.options().phase_roles[*bulk].role == Solver::PhaseRole::BulkGas &&
                    options.phases[*bulk].phase == SpeciesPhase::Resolved && options.phases[*bulk].population.empty(),
            "EQMOM BulkGas must identify one ordinary native Resolved gas phase.");
    if (provider.bulk_gas_enthalpy)
    {
        require(bool(provider.bulk_gas_phase), "EQMOM BulkGas enthalpy requires an explicit physical counterpart.");
        validate_enthalpy(*provider.bulk_gas_enthalpy, fingerprint);
    }
    std::set<std::string> identities;
    for (const auto& reservoir : provider.reservoirs)
    {
        require(!reservoir.identity.empty() && identities.insert(reservoir.identity).second,
            "EQMOM external reservoir identities must be distinct and nonempty.");
        if (!reservoir.donor_eos && !reservoir.donor_enthalpy && reservoir.donor_mole_fractions.empty() &&
            !reservoir.donor_temperature_K)
            continue;
        require(reservoir.donor_eos && reservoir.donor_enthalpy &&
                    reservoir.donor_eos->catalog().fingerprint() == fingerprint &&
                    reservoir.donor_eos->energy_convention() == options.mechanism->energy_convention() &&
                    reservoir.donor_mole_fractions.size() == options.mechanism->catalog().species().size() &&
                    (!reservoir.donor_temperature_K ||
                        (std::isfinite(*reservoir.donor_temperature_K) && *reservoir.donor_temperature_K > 0)),
            "EQMOM external donors require composition and EOS/enthalpy in the controller's caloric convention.");
        validate_enthalpy(*reservoir.donor_enthalpy, fingerprint);
        Sum total;
        for (double value : reservoir.donor_mole_fractions)
        {
            require(std::isfinite(value) && value >= 0, "EQMOM reservoir fractions must be finite and nonnegative.");
            total += value;
        }
        require(std::abs(total.value() - 1) <= 64 * std::numeric_limits<double>::epsilon(),
            "EQMOM reservoir fractions must sum to one.");
    }
    if (const auto& controls = options.eqmom_substep_controls)
    {
        const auto allowed = [](double value) { return std::isfinite(value) && value >= 0; };
        require(controls->relative_tolerance > 0 && controls->relative_tolerance < 1 &&
                    allowed(controls->absolute_moment_tolerance) && allowed(controls->absolute_mass_tolerance_kg) &&
                    allowed(controls->source.minimum_overlap_transfer_mass_kg) && controls->max_halvings <= 20 &&
                    controls->source.integration_relative_tolerance >= 4096 * std::numeric_limits<double>::epsilon() &&
                    controls->source.integration_relative_tolerance < 1 && controls->source.max_panel_refinements <= 8,
            "Invalid native EQMOM substep controls.");
        if (const auto& reduction = controls->beta_reduction)
        {
            require(allowed(reduction->maximum_between_primary_fraction) && allowed(reduction->maximum_raw_defect) &&
                        allowed(reduction->maximum_central_defect),
                "Invalid native EQMOM source Beta reduction limits.");
        }
    }
}

void append_configuration_signature(std::ostream& out, const ReactingMixtureOptions& options)
{
    if (!options.eqmom_population)
        return;
    const auto metadata = [&](const ThermalLawIdentity& law)
    {
        out << ':' << law.identity.size() << ':' << law.identity << ':' << law.revision << ':'
            << law.schema_fingerprint;
    };
    const auto bounds = [&](const ThermodynamicBounds& domain)
    {
        out << ':' << domain.minimum_temperature << ':' << domain.maximum_temperature << ':' << domain.minimum_pressure
            << ':' << domain.maximum_pressure;
    };
    const auto enthalpy = [&](const std::shared_ptr<const PartialMolarEnthalpyLaw>& law)
    {
        out << ':' << bool(law);
        if (law)
        {
            metadata(law->metadata);
            bounds(law->bounds);
        }
    };
    const auto& provider = *options.eqmom_population;
    out << ":eqmom-source-v1";
    metadata(provider.metadata);
    enthalpy(provider.dissolved_enthalpy);
    out << ':' << bool(provider.bulk_gas_phase) << ':' << provider.bulk_gas_phase.value_or(0);
    enthalpy(provider.bulk_gas_enthalpy);
    out << ':' << provider.gas_enthalpy.size();
    for (const auto& law : provider.gas_enthalpy)
        enthalpy(law);
    out << ':' << provider.reservoirs.size();
    for (const auto& reservoir : provider.reservoirs)
    {
        out << ':' << reservoir.identity.size() << ':' << reservoir.identity << ':' << bool(reservoir.donor_eos);
        if (!reservoir.donor_eos)
            continue;
        bounds(reservoir.donor_eos->bounds());
        out << ':' << int(reservoir.donor_eos->kind()) << ':' << bool(reservoir.donor_temperature_K) << ':'
            << reservoir.donor_temperature_K.value_or(0.);
        enthalpy(reservoir.donor_enthalpy);
        for (double fraction : reservoir.donor_mole_fractions)
            out << ':' << fraction;
    }
    out << ':' << bool(options.eqmom_substep_controls) << ':' << options.eqmom_retain_substep_schedule;
    if (const auto& controls = options.eqmom_substep_controls)
    {
        out << ':' << controls->relative_tolerance << ':' << controls->absolute_moment_tolerance << ':'
            << controls->max_halvings << ':' << controls->source.integration_relative_tolerance << ':'
            << controls->source.max_panel_refinements << ':' << bool(controls->beta_reduction);
        if (controls->source.minimum_overlap_transfer_mass_kg > 0 || controls->absolute_mass_tolerance_kg > 0)
            out << ":mass-floors:" << controls->source.minimum_overlap_transfer_mass_kg << ':'
                << controls->absolute_mass_tolerance_kg;
        if (const auto& reduction = controls->beta_reduction)
            out << ':' << reduction->maximum_between_primary_fraction << ':' << reduction->maximum_raw_defect << ':'
                << reduction->maximum_central_defect;
    }
}

namespace
{
struct RateState
{
    std::vector<double> volumes;
    std::optional<EqmomCapillaryFamilyState> capillary;
};

struct RateFamily
{
    std::size_t phase;
    const SourceStock& predecessor;
    int canonical_rule_rounding;
};

RateState prepare_rate_state(
    const Solver::Options& flow, Solver::CellState& guess, std::optional<RateFamily> source = {})
{
    const auto anchor = std::ranges::find_if(guess.phases, [](const auto& phase) { return phase.temperature > 0; });
    const double temperature = anchor == guess.phases.end() ? 0. : anchor->temperature;
    RateState rates;
    auto& volumes = rates.volumes;
    volumes.resize(guess.phases.size());
    for (std::size_t p = 0; p < guess.phases.size(); ++p)
    {
        auto& phase = guess.phases[p];
        Sum molar_amount, mass;
        const auto& catalog = phase.thermodynamics->catalog();
        for (std::size_t s = 0; s < phase.moles.size(); ++s)
        {
            molar_amount += phase.moles[s];
            detail::binary64::append_product(mass, phase.moles[s], catalog.species()[s].molarMass);
        }
        if (molar_amount.value() == 0)
        {
            phase.temperature = 0;
            phase.internal_energy = 0;
            continue;
        }
        if (!(phase.temperature > 0))
            phase.temperature = temperature;
        if (!flow.eqmom_families.empty() && flow.eqmom_families[p] && !flow.eqmom_surface_tension_laws.empty() &&
            flow.eqmom_surface_tension_laws[p] && !flow.eqmom_surface_tension_laws[p]->identically_zero)
        {
            const auto& family = *flow.eqmom_families[p];
            const auto evaluate = [&](const SourceStock& frozen, int canonical_rule_rounding)
            {
                return eqmom_thermal_detail::sample_eqmom_capillary_family(family,
                    {frozen.population.number, frozen.moles, frozen.moments, frozen.quadrature}, *phase.thermodynamics,
                    *flow.eqmom_surface_tension_laws[p], phase.temperature, phase.absolute_pressure,
                    flow.eqmom_model.capillary_branch, flow.eqmom_model.capillary_domain,
                    flow.qbmm_capillary_energy_basis, canonical_rule_rounding);
            };
            // Reuse the provider's exact frozen quadrature for both the rate state and its point inputs.
            const bool selected = source && source->phase == p;
            const int rounding = detail::floating_point_mode();
            auto result = selected ? evaluate(source->predecessor, source->canonical_rule_rounding)
                                   : evaluate(source_stock(family,
                                                  {*guess.phase_numbers.at(p), *guess.eqmom_shape.at(p)}, phase.moles),
                                         rounding);
            volumes[p] = result.total_volume_m3;
            phase.internal_energy = result.total_internal_energy_J;
            if (selected)
                rates.capillary.emplace(std::move(result));
        }
        else if (!qbmm_detail::active_capillary_family(flow, p))
        {
            auto fractions = phase.moles;
            for (double& x : fractions)
                x /= molar_amount.value();
            const auto result = phase.thermodynamics->evaluate(phase.temperature, phase.absolute_pressure, fractions);
            volumes[p] = mass.value() / result.density;
            phase.internal_energy = mass.value() * result.internal_energy;
        }
        else
        {
            const auto result =
                qbmm_native_law_detail::capillary_family(flow, guess, p, phase.temperature, phase.absolute_pressure);
            volumes[p] = result.total_volume_m3;
            phase.internal_energy = result.total_internal_energy_J;
        }
    }
    return rates;
}
} // namespace

std::vector<double> refresh_rate_volumes(const Solver::Options& flow, Solver::CellState& guess)
{
    return prepare_rate_state(flow, guess).volumes;
}

std::shared_ptr<SourceBatch> make_source_batch(
    const ReactingMixtureOptions& options, const Solver::SourceStageContext& context)
{
    const auto nc = context.transport.cells.size(), np = options.phases.size();
    auto receipt = std::make_shared<SourceBatch>();
    receipt->source = conditioned_thermal_detail::identity(context.transport);
    receipt->dissolved_phase = options.liquid_phase;
    receipt->provider = options.eqmom_population;
    receipt->dissolved_enthalpy = receipt->provider->dissolved_enthalpy;
    receipt->bulk_gas_phase = receipt->provider->bulk_gas_phase;
    receipt->bulk_gas_enthalpy = receipt->provider->bulk_gas_enthalpy;
    receipt->gas_enthalpy = receipt->provider->gas_enthalpy;
    receipt->gas_enthalpy.resize(np);
    for (const auto& reservoir : receipt->provider->reservoirs)
        receipt->reservoirs.push_back({reservoir.identity, reservoir.donor_eos.get(), reservoir.donor_enthalpy.get(),
            reservoir.donor_mole_fractions, reservoir.donor_temperature_K});
    receipt->cells.resize(nc, std::vector<std::optional<SourceReceipt>>(np));
    if (options.eqmom_substep_controls && options.eqmom_substep_controls->absolute_mass_tolerance_kg > 0.)
    {
        receipt->gross_event_masses.resize(nc * np);
        receipt->event_mass_tolerance_kg = options.eqmom_substep_controls->absolute_mass_tolerance_kg;
    }
    receipt->pre_eqmom_moles.resize(nc);
    receipt->final_moles.resize(nc);
    return receipt;
}

// Match SourceSummary: native moments, species moles, then
// births/deaths. Convert the configured mass reference once per layout.
// Never multiply a subnormal mole packet by its molar mass.
void set_gross_references(
    const EqmomPopulationSchema& family, double kg, std::size_t first, std::span<GrossReference> references)
{
    const auto pair = [&](std::size_t slot, double unit_mass, std::size_t count)
    {
        const double scale = kg / unit_mass;
        if (!std::isfinite(scale))
            return; // No representable reference: retain the strict relative test.
        for (std::size_t sign = 0; sign < 2; ++sign)
            references[first + 2 * slot + sign] = {scale, first + 2 * count + sign};
    };
    for (std::size_t r = 0; r < family.segments().size(); ++r)
    {
        const double upper = family.segments()[r].upper_mass_kg;
        if (!std::isfinite(upper))
            continue;
        const auto offset = family.moment_offset(r);
        for (std::size_t k = 0; k < family.moment_width(r); ++k)
            pair(offset + k, upper, offset);
    }
    const auto& species = family.catalog().species();
    for (std::size_t s = 0; s < species.size(); ++s)
    {
        const auto slot = family.total_moment_width() + s;
        pair(slot, species[s].molarMass, slot);
    }
    const auto birth = first + 2 * (family.total_moment_width() + species.size());
    references[birth].event_mass_tolerance_kg = kg;
    references[birth + 1].event_mass_tolerance_kg = kg;
}

std::size_t source_gross_pairs(const EqmomPopulationSchema& family)
{
    return family.total_moment_width() + family.catalog().species().size() + 1;
}

namespace
{
using eqmom_source_detail::NativeMaterialSteps;
using eqmom_source_detail::SubstepSchedule;

struct AdvancedFamily
{
    EqmomPopulationAdvance advance;
    NativeMaterialSteps material;
    std::vector<double> gross;
    GrossEventMass mass;
    bool has_allocations = false;
};

EqmomEventBatch prepare_family(const Solver::Options& flow, const ReactingMixtureOptions& options,
    const Solver::TransportSnapshot& snapshot, std::size_t cell, std::size_t p, Solver::CellState& guess,
    const CellSpeciesState& donor, const Faces::RawAmounts& raw, const SubstepSchedule* schedule,
    SourceReceipt& receipt, RateState& rates)
{
    const auto& provider = *options.eqmom_population;
    const auto& catalog = options.mechanism->catalog();
    const auto liquid = options.liquid_phase;
    const auto& family = *flow.eqmom_families[p];
    const auto& before = snapshot.cells[cell].phases[p];
    require(before.population_number && before.eqmom_shape && before.moles == guess.phases[p].moles,
        "Transported EQMOM family needs count, compact shape and unchanged upstream material.");
    for (std::size_t s = 0; s < before.moles.size(); ++s)
    {
        const auto slot = Faces::raw_amount_slot(
            catalog, donor, catalog.species()[s].id, {SpeciesPhase::Dispersed, family.population()});
        auto raw_change = detail::binary64::storage_sum(raw.at(slot));
        raw_change += -before.moles[s];
        require(raw_change.value() == 0., "An upstream raw material stage changed a sectional EQMOM phase.");
    }
    const int rule_rounding = detail::floating_point_mode();
    receipt.predecessor = source_stock(family, {*before.population_number, *before.eqmom_shape}, before.moles);
    receipt.dissolved_predecessor_moles = guess.phases[liquid].moles;
    if (const auto bulk = provider.bulk_gas_phase)
        receipt.bulk_gas_predecessor_moles = guess.phases[*bulk].moles;
    rates = prepare_rate_state(flow, guess, RateFamily{p, receipt.predecessor, rule_rounding});
    auto events = provider.evaluate({family, p, cell, donor, receipt.predecessor.population,
        receipt.predecessor.quadrature, rates.volumes, guess.phases, snapshot.stage, snapshot.time_step,
        snapshot.accepted_time, rates.capillary ? &*rates.capillary : nullptr});
    events.family_fingerprint = family.fingerprint();
    events.step_id = snapshot.accepted_generation;
    events.substep_id = 0;
    events.start_time_s = snapshot.accepted_time;
    events.duration_s = snapshot.time_step;
    events.bulk_volume_m3 = snapshot.new_control_volumes.at(cell);
    if (events.film)
        events.film->liquid_volume_m3 = rates.volumes[liquid];
    validate_counterparts(options, family, events);
    receipt.reused_substep_schedule = schedule && !schedule->leaves.empty();
    return events;
}

const EqmomBetaReductionPolicy* reduction_policy(const Solver::Options& flow, const ReactingMixtureOptions& options)
{
    const auto& controls = options.eqmom_substep_controls;
    const auto& reduction =
        controls && controls->beta_reduction ? controls->beta_reduction : flow.eqmom_model.beta_reduction;
    return reduction ? &*reduction : nullptr;
}

AdvancedFamily advance_family(const EqmomPopulationSchema& family, std::size_t cell, const CellSpeciesState& donor,
    SourceReceipt& receipt, const EqmomEventBatch& events, const ReactingMixtureOptions& options,
    const EqmomBetaReductionPolicy* policy, SubstepSchedule* schedule)
{
    const auto& controls = options.eqmom_substep_controls;
    AdvancedFamily result;
    SourceSummary summary(family, result.mass);
    const bool coupled = options.vented_surface && options.vented_surface->height_coupling ==
                                                       MixtureVentedSurfaceOptions::HeightCoupling::CoupledPicard;
    vented_detail::FilmResponse response(family, events, coupled, &donor);
    const auto accept = [&](auto& stage)
    {
        // Thermal compaction can replace per-segment donor packets by
        // family totals. Observe the accepted physical allocations first.
        response.accept(*stage);
        summary.accept(stage);
    };
    const auto& population = receipt.predecessor.population;
    if (controls)
        result.advance = eqmom_source_detail::advance_window_substepped(family, donor, population, events, *controls,
            {}, schedule, policy, false, nullptr, &result.material,
            eqmom_source_detail::PositiveRulePolicy::KernelAdapted, nullptr, nullptr, accept);
    else
        result.advance = eqmom_source_detail::advance_once(
            family, donor, population, events, {}, policy, false, nullptr, &result.material);
    const auto& advanced = result.advance;
    if (!advanced.accepted() || !advanced.endpoint || advanced.replay.empty())
        throw std::runtime_error("Native EQMOM source failed for " + family.population() + " at owned cell " +
                                 std::to_string(cell) + " (status " +
                                 std::to_string(static_cast<int>(advanced.status)) + "): " + advanced.diagnostic);
    require(result.material.size() == advanced.replay.size(), "EQMOM material and thermal replay schedules differ.");
    if (!controls)
        for (auto& step : result.advance.replay)
            accept(step);
    receipt.segment_transfers = response.finish();
    receipt.refinements = advanced.refinements;
    receipt.replay = std::move(result.advance.replay);
    summary.publish(receipt, result.gross);
    result.has_allocations = summary.has_allocations;
    return result;
}

void publish_family(const ReactingMixtureOptions& options, const EqmomPopulationSchema& family, std::size_t cell,
    std::size_t p, Solver::CellState& guess, CellSpeciesState& donor, Faces::RawAmounts& raw,
    Faces::LocalSourceAccumulator& sums, std::vector<double>& gross, SourceBatch& batch, SourceReceipt& receipt,
    AdvancedFamily& result)
{
    const auto& provider = *options.eqmom_population;
    const auto& catalog = options.mechanism->catalog();
    auto& advanced = result.advance;
    auto& endpoint = *advanced.endpoint;
    gross.insert(gross.end(), result.gross.begin(), result.gross.end());
    if (!batch.gross_event_masses.empty())
        batch.gross_event_masses[cell * options.phases.size() + p] = result.mass;
    const auto& gas = guess.phases[p].thermodynamics;
    if (!provider.gas_enthalpy.empty() && provider.gas_enthalpy[p])
        batch.gas_enthalpy[p] = provider.gas_enthalpy[p];
    else
    {
        if (result.has_allocations)
            require(gas->builtin_ideal_gas_identity() ||
                        std::ranges::count_if(family.mass_fractions(), [](double x) { return x > 0; }) == 1,
                "A custom multicomponent EQMOM gas EOS needs intrinsic partial molar enthalpy for replay.");
        if (!batch.gas_enthalpy[p])
            batch.gas_enthalpy[p] = eos_enthalpy(gas);
    }
    book_material(options, result.material, cell, p, donor, raw, sums, receipt);
    const auto publish_moles = [&](std::size_t phase)
    {
        for (std::size_t s = 0; s < catalog.species().size(); ++s)
        {
            const auto& binding = options.phases[phase];
            const auto kind = compartment(binding, s);
            const auto id = catalog.species()[s].id;
            const double amount = donor.amount(catalog, id, kind, binding.population);
            Faces::validate_source_endpoint(0., amount, endpoint.species.amount(catalog, id, kind, binding.population));
            guess.phases[phase].moles[s] = amount;
        }
    };
    publish_moles(p);
    publish_moles(options.liquid_phase);
    if (const auto bulk = batch.bulk_gas_phase)
        publish_moles(*bulk);
    receipt.successor = {std::move(endpoint.population), guess.phases[p].moles, std::move(endpoint.moments),
        std::move(endpoint.quadrature)};
    guess.phase_numbers[p] = receipt.successor.population.number;
    guess.eqmom_shape[p] = receipt.successor.population.shape;
}

struct SourceJob
{
    SourceReceipt receipt;
    EqmomEventBatch events;
    CellSpeciesState donor;
    std::optional<SubstepSchedule> schedule;
    AdvancedFamily result;
    std::exception_ptr failure;
};
} // namespace

void apply_sources(const Solver::Options& flow, const ReactingMixtureOptions& options,
    const Solver::SourceStageContext& context, std::size_t cell, Solver::CellState guess, CellSpeciesState& donor,
    Faces::RawAmounts& raw, Faces::LocalSourceAccumulator& sums, std::vector<double>& gross, SourceBatch& batch,
    SourceSchedules& schedules)
{
    const auto* policy = reduction_policy(flow, options);
    batch.pre_eqmom_moles[cell] = phase_moles(guess);
    for (std::size_t p = 0; p < flow.eqmom_families.size(); ++p)
    {
        if (!flow.eqmom_families[p])
            continue;
        const auto& family = *flow.eqmom_families[p];
        auto* schedule = schedules.empty() ? nullptr : &schedules.at(cell).at(p);
        auto& receipt = batch.cells[cell][p].emplace();
        // Keep the owner context operands alive while owner-only event laws execute.
        RateState rates;
        const auto events =
            prepare_family(flow, options, context.transport, cell, p, guess, donor, raw, schedule, receipt, rates);
        auto result = advance_family(family, cell, donor, receipt, events, options, policy, schedule);
        publish_family(options, family, cell, p, guess, donor, raw, sums, gross, batch, receipt, result);
    }
    batch.final_moles[cell] = phase_moles(guess);
}

void apply_source_wave(const Solver::Options& flow, const ReactingMixtureOptions& options,
    const Solver::SourceStageContext& context, std::size_t phase,
    const std::function<Solver::CellState(std::size_t)>& make_guess, std::vector<CellSpeciesState>& donors,
    std::vector<Faces::RawAmounts>& raw, Faces::LocalSourceAccumulator& sums, std::vector<std::vector<double>>& gross,
    SourceBatch& batch, SourceSchedules& schedules, eqmom_source_detail::EqmomNodePreview& node)
{
    const auto& family = *flow.eqmom_families[phase];
    const auto* policy = reduction_policy(flow, options);
    const auto integrate = [&family, &options, policy](std::size_t c, const CellSpeciesState& donor, SourceJob& job)
    {
        job.result = advance_family(
            family, c, donor, job.receipt, job.events, options, policy, job.schedule ? &*job.schedule : nullptr);
    };
    std::vector<Solver::CellState> guesses;
    std::vector<SourceJob> jobs;
    std::vector<std::size_t> active_cells;
    std::vector<std::uint64_t> weights;
    std::exception_ptr failure;
    try
    {
        guesses.reserve(donors.size());
        jobs.reserve(donors.size());
        active_cells.reserve(donors.size());
        weights.reserve(donors.size());
        for (std::size_t c = 0; c < donors.size(); ++c)
        {
            auto guess = make_guess(c);
            const auto* schedule = schedules.empty() ? nullptr : &schedules.at(c).at(phase);
            SourceJob job;
            RateState rates;
            job.events = prepare_family(
                flow, options, context.transport, c, phase, guess, donors[c], raw[c], schedule, job.receipt, rates);
            if (schedule)
                job.schedule = *schedule;
            const bool active = job.receipt.predecessor.population.number > 0 || !job.events.birth_atoms.empty() ||
                                !job.events.birth_kernels.empty();
            if (active)
                job.donor = donors[c];
            else
                integrate(c, donors[c], job); // Vacant cells retain checks and chronological replay on the owner.
            guesses.push_back(std::move(guess));
            jobs.push_back(std::move(job));
            if (active)
            {
                active_cells.push_back(c);
                weights.push_back(schedule ? std::max<std::size_t>(1, schedule->leaves.size()) : 1);
            }
        }
    }
    catch (...)
    {
        failure = std::current_exception();
    }

    // Every rank enters with its prepared prefix, even if preparation failed or it owns no active cells.
    node.run(weights,
        [&jobs, &active_cells, &integrate](std::size_t i) noexcept
        {
            const auto c = active_cells[i];
            auto& job = jobs[c];
            try
            {
                integrate(c, job.donor, job);
            }
            catch (...)
            {
                job.failure = std::current_exception();
            }
        });

    // These sums, donors and receipts belong to the disposable source candidate. Fold the prefix in cell order
    // so an earlier integration or material validation failure takes precedence over a later preparation failure.
    try
    {
        for (std::size_t c = 0; c < jobs.size(); ++c)
        {
            auto& job = jobs[c];
            if (job.failure)
                std::rethrow_exception(job.failure);
            batch.pre_eqmom_moles[c] = phase_moles(guesses[c]);
            auto& receipt = batch.cells[c][phase].emplace(std::move(job.receipt));
            publish_family(
                options, family, c, phase, guesses[c], donors[c], raw[c], sums, gross[c], batch, receipt, job.result);
            batch.final_moles[c] = phase_moles(guesses[c]);
        }
    }
    catch (...)
    {
        failure = std::current_exception();
    }
    node.finish(failure);
    if (!schedules.empty())
        for (std::size_t c = 0; c < jobs.size(); ++c)
            schedules[c][phase] = std::move(*jobs[c].schedule);
}
} // namespace SimpleFluid::Reacting::eqmom_native_detail
