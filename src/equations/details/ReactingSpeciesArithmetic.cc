/** @file ReactingSpeciesArithmetic.cc
 * @brief Shared inventory arithmetic, EOS conversions and distributed species configuration signature.
 */
#include "equations/details/ReactingSpeciesArithmetic.hh"

#include "equations/BoussinesqEqmomOptions.hh"
#include "equations/BubblePopulationKinetics.hh"
#include "materials/GasLiquidProperties.hh"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace SimpleFluid
{
namespace reacting_species_detail
{
namespace B64 = detail::binary64;

// Inventory balance failures enter the existing per-rank error slot before
// the collective. An unrepresentable product cannot throw on one rank here.
bool add_transport_inventory(detail::binary64::Sum& sum, double field, double measure)
{
    const double amount = field * measure;
    if (std::isnormal(amount) || (std::isfinite(amount) && (field == 0 || measure == 0)))
    {
        detail::binary64::append_product(sum, field, measure);
        return true;
    }
    try
    {
        sum.append(detail::binary64::product_terms({field, measure}));
        return true;
    }
    catch (const std::invalid_argument&)
    {
        return false;
    }
}

double narrow(double value)
{
    if (!std::isfinite(value))
        throw std::invalid_argument("Species field conversion overflows its physical amount.");
    return value;
}

double shifted_pressure(double pressure, double offset, double prior)
{
    B64::Sum sum;
    sum += offset;
    sum += -prior;
    sum += pressure;
    return narrow(sum.value());
}
std::vector<double> composition(std::span<const double> amounts)
{
    detail::CompensatedSum<double> total;
    for (const auto amount : amounts)
        total += amount;
    std::vector<double> result(amounts.size());
    if (total.value() > 0.0)
        for (std::size_t i = 0; i < amounts.size(); ++i)
            result[i] = B64::product({amounts[i]}, total.value());
    return result;
}
double total(std::span<const double> amounts)
{
    detail::CompensatedSum<double> sum;
    for (const auto value : amounts)
        sum += value;
    return narrow(sum.value());
}
double mass(const Reacting::SpeciesCatalog& catalog, std::span<const double> amounts)
{
    detail::CompensatedSum<double> sum;
    for (std::size_t i = 0; i < amounts.size(); ++i)
        sum.append(B64::product_terms({amounts[i], catalog.species()[i].molarMass}));
    return narrow(sum.value());
}
double reference_gas_volume(const Reacting::BoussReferenceVolume& reference, std::span<const double> moles)
{
    detail::CompensatedSum<double> sum;
    for (std::size_t s = 0; s < moles.size(); ++s)
        sum.append(B64::product_terms({moles[s], reference.gasMolarVolumes.at(s)}));
    return narrow(sum.value());
}
double liquid_density(
    const ReactingGasOptions& options, double temperature, double pressure, std::span<const double> moles)
{
    return options.bouss_reference
               ? options.bouss_reference->liquidDensity
               : options.liquid_thermodynamics->evaluate(temperature, pressure, composition(moles)).density;
}
double gas_volume(const ReactingGasOptions& options, const Reacting::SpeciesCatalog& catalog, double temperature,
    double pressure, std::span<const double> moles)
{
    return options.bouss_reference
               ? reference_gas_volume(*options.bouss_reference, moles)
               : mass(catalog, moles) /
                     options.gas_thermodynamics->evaluate(temperature, pressure, composition(moles)).density;
}
std::uint64_t configuration_signature(const ReactingGasOptions& options)
{
    std::uint64_t signature = 14695981039346656037ULL;
    const auto integer = [&signature](std::uint64_t value)
    {
        for (unsigned int byte = 0; byte < 8; ++byte)
        {
            signature ^= (value >> (8 * byte)) & 0xff;
            signature *= 1099511628211ULL;
        }
    };
    const auto number = [&integer](double value) { integer(std::bit_cast<std::uint64_t>(value)); };
    const auto string = [&integer](std::string_view value)
    {
        integer(value.size());
        for (const unsigned char c : value)
            integer(c);
    };
    integer(static_cast<bool>(options.reaction_mechanism));
    if (options.reaction_mechanism)
    {
        integer(options.reaction_mechanism->catalog().fingerprint());
        integer(static_cast<std::uint64_t>(options.reaction_mechanism->energy_convention()));
        for (const auto& reaction : options.reaction_mechanism->reactions())
        {
            integer(reaction.id);
            string(reaction.name);
            number(reaction.heatPerExtent);
            integer(reaction.changes.size());
            for (const auto& term : reaction.changes)
            {
                integer(term.species);
                integer(static_cast<std::uint64_t>(term.phase));
                number(term.coefficient);
                string(term.population);
            }
        }
    }
    integer(static_cast<std::uint64_t>(options.mode));
    integer(static_cast<std::uint64_t>(options.source_schedule));
    integer(static_cast<std::uint64_t>(options.pressure_mode));
    integer(static_cast<std::uint64_t>(options.solution_transport));
    integer(static_cast<std::uint64_t>(options.bulk_diffusion));
    integer(static_cast<std::uint64_t>(options.bubble_transport));
    integer(static_cast<std::uint64_t>(options.rise_velocity_mode));
    integer(static_cast<std::uint64_t>(options.mass_transfer_mode));
    integer(static_cast<std::uint64_t>(options.surface_tension_mode));
    integer(static_cast<bool>(options.species_source));
    integer(static_cast<bool>(options.population_process));
    if (options.eqmom)
    {
        integer(options.eqmom->schema->fingerprint());
        if (options.eqmom->minimum_overlap_transfer_mass_kg > 0 || options.eqmom->absolute_mass_tolerance_kg > 0)
        {
            number(options.eqmom->minimum_overlap_transfer_mass_kg);
            number(options.eqmom->absolute_mass_tolerance_kg);
        }
    }
    number(options.population_substep_relative_tolerance);
    integer(static_cast<bool>(options.initial_species_state));
    integer(static_cast<bool>(options.initial_population_numbers));
    integer(static_cast<bool>(options.surface_tension_correlation));
    for (const double value :
        {options.reference_pressure, options.minimum_absolute_pressure, options.alpha_min, options.alpha_max,
            options.min_radius, options.max_radius, options.surface_tension, options.constant_slip_velocity,
            options.bubble_gravity, options.rise_velocity_tolerance, options.transport_solver_tolerance,
            options.micro_dissolution_frequency, options.large_dissolution_frequency,
            options.micro_conversion_frequency, options.reaction_advance.maximumSubstep})
        number(value);
    integer(options.max_subcycles);
    integer(options.max_rise_velocity_iterations);
    integer(options.reaction_advance.maximumSubsteps);
    integer(options.reaction_advance.maximumRetries);
    integer(options.population_ids.size());
    for (const auto& id : options.population_ids)
        string(id);
    integer(options.free_surface_patches.size());
    for (const auto& id : options.free_surface_patches)
        string(id);
    integer(options.pressure_history_times.size());
    for (const auto value : options.pressure_history_times)
        number(value);
    integer(options.pressure_history_values.size());
    for (const auto value : options.pressure_history_values)
        number(value);
    integer(options.species_properties.size());
    for (const auto& property : options.species_properties)
    {
        integer(property.species);
        number(property.diffusivity);
        number(property.henry_coefficient);
        integer(static_cast<bool>(property.diffusivity_provider));
        integer(static_cast<bool>(property.equilibrium_concentration));
        integer(static_cast<bool>(property.carried_molar_enthalpy));
    }
    integer(static_cast<bool>(options.bouss_reference));
    if (options.bouss_reference)
        integer(Reacting::bouss_configuration_signature(*options.bouss_reference, *options.bouss_sources));
    for (const auto& eos : {options.liquid_thermodynamics, options.gas_thermodynamics})
    {
        if (!eos)
            continue;
        integer(eos->catalog().fingerprint());
        integer(static_cast<std::uint64_t>(eos->kind()));
        integer(static_cast<std::uint64_t>(eos->energy_convention()));
        const auto& bounds = eos->bounds();
        number(bounds.minimum_temperature);
        number(bounds.maximum_temperature);
        number(bounds.minimum_pressure);
        number(bounds.maximum_pressure);
    }
    integer(options.batched_species_transport ? 1ULL : 0ULL);
    integer(static_cast<std::uint64_t>(options.population_advection_scheme));
    return signature;
}
Reacting::CellSpeciesState zero_like(const Reacting::CellSpeciesState& state)
{
    auto result = state;
    std::fill(result.amounts.begin(), result.amounts.end(), 0.0);
    for (auto& population : result.dispersedPopulations)
        std::fill(population.amounts.begin(), population.amounts.end(), 0.0);
    return result;
}

bool population_stage_accurate(const Reacting::SpeciesCatalog& catalog, const Reacting::CellSpeciesState& initial,
    std::span<const BubbleGasPhysics::PopulationNumberState> initialNumbers,
    const BubbleGasPhysics::MultispeciesPopulationResult& coarse,
    const BubbleGasPhysics::MultispeciesPopulationResult& fine, double tolerance, double stepFraction)
{
    using P = Reacting::SpeciesPhase;
    for (const auto& species : catalog.species())
    {
        if (!catalog.allows(species.id, P::Dispersed))
            continue;
        const auto dissolved = [&](const Reacting::CellSpeciesState& cell)
        { return cell.amount(catalog, species.id, P::Dissolved); };
        const auto index = catalog.index(species.id);
        detail::binary64::Sum inventory;
        inventory += dissolved(initial);
        double error = std::abs(dissolved(coarse.state) - dissolved(fine.state));
        for (std::size_t p = 0; p < initial.dispersedPopulations.size(); ++p)
        {
            inventory += initial.dispersedPopulations[p].amounts[index];
            error = std::max(error, std::abs(coarse.state.dispersedPopulations[p].amounts[index] -
                                             fine.state.dispersedPopulations[p].amounts[index]));
        }
        if (error != 0 && (inventory.value() <= 0 || error / inventory.value() > tolerance))
            return false;
    }
    // A birth event can turn on at the half-stage. Scale this comparison by
    // the available count or by the source increment extrapolated over the
    // physical step. This resolves a switch to a finite time bracket even
    // when the count at the start of the stage is zero.
    for (std::size_t p = 0; p < initialNumbers.size(); ++p)
    {
        const auto initialNumber = initialNumbers[p].number;
        const auto error = std::abs(coarse.numbers[p].number - fine.numbers[p].number);
        const auto scale = std::max({initialNumber, coarse.numbers[p].number, fine.numbers[p].number});
        const auto increment = std::max(
            std::abs(coarse.numbers[p].number - initialNumber), std::abs(fine.numbers[p].number - initialNumber));
        if (error > tolerance * scale && error * stepFraction > tolerance * increment)
            return false;
    }
    return true;
}
} // namespace reacting_species_detail
} // namespace SimpleFluid
