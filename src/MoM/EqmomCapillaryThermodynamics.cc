#include "MoM/EqmomCapillaryThermodynamics.hh"
#include "MoM/details/EqmomCaloricRangeError.hh"
#include "MoM/details/EqmomCapillaryFamily.hh"
#include "MoM/details/EqmomThermalClosures.hh"
#include "MoM/details/QbmmCapillaryGasSamples.hh"

#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"
#include "utils/CompensatedSum.hh"
#include "utils/details/FloatingPointMode.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace SimpleFluid::Reacting
{
namespace
{
using eqmom_coordinate_detail::EqmomSegmentCoordinate;
using qbmm_capillary_detail::observe_rounding;
using Sum = detail::CompensatedSum<double>;
constexpr double epsilon = std::numeric_limits<double>::epsilon();

bool positive(double value)
{
    return std::isfinite(value) && value > 0;
}

bool nonnegative(double value)
{
    return std::isfinite(value) && value >= 0;
}

using CapillaryRangeError = EqmomCaloricRangeError;

void validate_frozen_family(const EqmomPopulationSchema& schema, double number, std::span<const double> species_moles,
    const EqmomExpandedMoments& moments, const EqmomQuadratureRule& rule, const MixtureThermodynamics& gas,
    int canonical_rule_rounding)
{
    if (gas.kind() != EOSKind::Gas || schema.catalog_fingerprint() != gas.catalog().fingerprint())
        throw std::invalid_argument("EQMOM capillary recovery requires a gas EOS with the population catalog.");
    (void) eqmom_pack_moments(schema, number, species_moles, moments);
    if (canonical_rule_rounding >= 0 && detail::floating_point_mode() == canonical_rule_rounding)
        return;
    const auto expected = build_eqmom_quadrature(schema, moments, invert_eqmom_moments(schema, moments));
    // E2 records store the frozen points. Rebuild the certificate from the
    // associated moments so diagnostic metadata is never a replay input.
    if (rule.segment_offsets != expected.segment_offsets || rule.points.size() != expected.points.size())
        throw std::invalid_argument("EQMOM capillary quadrature does not match the certified E1 rule.");
    for (std::size_t i = 0; i < rule.points.size(); ++i)
    {
        const auto& sample = rule.points[i];
        const auto& reference = expected.points[i];
        if (sample.segment_index != reference.segment_index ||
            sample.primary_component_index != reference.primary_component_index ||
            sample.physical_mass_kg != reference.physical_mass_kg ||
            sample.local_coordinate != reference.local_coordinate || sample.weight != reference.weight ||
            sample.is_dirac != reference.is_dirac)
            throw std::invalid_argument("EQMOM capillary quadrature sample does not match the certified E1 rule.");
    }
}

std::vector<double> mole_fractions(const EqmomPopulationSchema& schema)
{
    const auto fractions = schema.mass_fractions();
    const auto& species = schema.catalog().species();
    std::vector<double> result(fractions.size());
    Sum sum;
    for (std::size_t i = 0; i < fractions.size(); ++i)
    {
        result[i] = (fractions[i] / species[i].molarMass) * schema.mixture_molar_mass_kg_per_mol();
        if (fractions[i] > 0 && !positive(result[i]))
            throw std::domain_error("EQMOM fixed molar composition is unrepresentable.");
        sum += result[i];
    }
    if (!positive(sum.value()))
        throw std::domain_error("EQMOM fixed molar composition is unrepresentable.");
    for (double& fraction : result)
        fraction /= sum.value();
    return result;
}

/** Compare mass to (4*pi/3)*rho*(2*sigma/gap)^3 without forming a subnormal or overflowing threshold. */
int compare_branch_mass(double mass, double rho, double sigma, double gap)
{
    if (mass == 0)
        return -1;
    if (std::isinf(mass))
        return 1;

    int em, er, es, eg, ep;
    const double mm = std::frexp(mass, &em);
    const double mr = std::frexp(rho, &er);
    const double ms = std::frexp(sigma, &es);
    const double mg = std::frexp(gap, &eg);
    const double ratio = 2 * ms / mg;
    const double threshold = std::frexp(((4.0 / 3.0) * std::numbers::pi * mr) * ratio * ratio * ratio, &ep);
    const int exponent = er + 3 * (es - eg) + ep;
    // Compare equivalent mantissas when the bound is within rounding distance of a power of two.
    if (em < exponent - 1)
        return -1;
    if (em > exponent + 1)
        return 1;
    const double difference = std::ldexp(mm, em - exponent) - threshold;
    if (std::abs(difference) <= 16 * epsilon * threshold)
        return 0;
    return difference < 0 ? -1 : 1;
}

CaloricPressureInterval pressure_bounds(
    const MixtureThermodynamics& gas, double pressure, const QbmmCapillaryBranchOptions& branch)
{
    const auto& bounds = gas.bounds();
    CaloricPressureInterval range{std::max(pressure, bounds.minimum_pressure), bounds.maximum_pressure};
    if (branch.internal_pressure_interval)
    {
        const auto specified = *branch.internal_pressure_interval;
        if (!positive(specified.lower) || !positive(specified.upper) || specified.lower > specified.upper)
            throw std::invalid_argument("EQMOM capillary branch bounds must be finite, positive and ordered.");
        range.lower = std::max(range.lower, specified.lower);
        range.upper = std::min(range.upper, specified.upper);
    }
    if (branch.pressure_seed_pa && !std::isfinite(*branch.pressure_seed_pa))
        throw std::invalid_argument("EQMOM capillary branch seed must be finite.");
    if (range.lower > range.upper)
        throw CapillaryRangeError("EQMOM capillary branch has no admissible internal pressure.");
    return range;
}

constexpr std::array node_quantities{&QbmmCapillaryNodeState::volume_m3, &QbmmCapillaryNodeState::area_m2,
    &QbmmCapillaryNodeState::internal_energy_J, &QbmmCapillaryNodeState::carrier_enthalpy_J,
    &QbmmCapillaryNodeState::dvolume_dp_l, &QbmmCapillaryNodeState::dvolume_dT, &QbmmCapillaryNodeState::darea_dp_l,
    &QbmmCapillaryNodeState::darea_dT, &QbmmCapillaryNodeState::dinternal_energy_dp_l,
    &QbmmCapillaryNodeState::dinternal_energy_dT, &QbmmCapillaryNodeState::dcarrier_enthalpy_dp_l,
    &QbmmCapillaryNodeState::dcarrier_enthalpy_dT};
constexpr std::array extensive_quantities{&EqmomCapillarySegmentState::total_volume_m3,
    &EqmomCapillarySegmentState::total_area_m2, &EqmomCapillarySegmentState::total_internal_energy_J,
    &EqmomCapillarySegmentState::carrier_enthalpy_J, &EqmomCapillarySegmentState::dtotal_volume_dp_l,
    &EqmomCapillarySegmentState::dtotal_volume_dT, &EqmomCapillarySegmentState::dtotal_area_dp_l,
    &EqmomCapillarySegmentState::dtotal_area_dT, &EqmomCapillarySegmentState::dtotal_internal_energy_dp_l,
    &EqmomCapillarySegmentState::dtotal_internal_energy_dT, &EqmomCapillarySegmentState::dcarrier_enthalpy_dp_l,
    &EqmomCapillarySegmentState::dcarrier_enthalpy_dT};

void accumulate_geometry(EqmomCapillarySegmentState& state, std::span<const EqmomCapillaryPointState> points)
{
    if (points.empty())
        return;
    state.minimum_sample_mass_kg = std::numeric_limits<double>::infinity();
    state.minimum_stability_margin = std::numeric_limits<double>::infinity();
    std::array<Sum, node_quantities.size()> sums;
    for (const auto& point : points)
    {
        const auto& node = point.node;
        state.minimum_sample_mass_kg = std::min(state.minimum_sample_mass_kg, node.mass_kg);
        state.maximum_sample_mass_kg = std::max(state.maximum_sample_mass_kg, node.mass_kg);
        state.minimum_stability_margin = std::min(state.minimum_stability_margin, node.stability_margin);
        for (std::size_t k = 0; k < sums.size(); ++k)
            sums[k] += node.count * (node.*node_quantities[k]);
    }
    for (std::size_t k = 0; k < sums.size(); ++k)
    {
        if (!std::isfinite(sums[k].value()))
            throw CapillaryRangeError("EQMOM capillary extensive quantity or derivative is unrepresentable.");
        state.*extensive_quantities[k] = sums[k].value();
    }
    if (!positive(state.total_volume_m3) || !positive(state.total_area_m2))
        throw CapillaryRangeError("EQMOM occupied capillary geometry is unrepresentable.");
}

EqmomCapillaryFamilyState evaluate_family(const EqmomPopulationSchema& schema, double number, double total_mass,
    const EqmomExpandedMoments& moments, const EqmomQuadratureRule& rule, const MixtureThermodynamics& gas,
    std::span<const double> fractions, const SurfaceTensionLaw& law, double temperature, double pressure,
    const QbmmCapillaryBranchOptions& branch, EqmomCapillaryDomainPolicy domain, QbmmCapillaryEnergyBasis basis,
    int* rounding = nullptr)
{
    EqmomCapillaryFamilyState result;
    result.energy_basis = basis;
    result.schema_fingerprint = schema.fingerprint();
    result.segments.resize(schema.segments().size());
    if (!(number > 0))
        return result;
    if (!positive(total_mass))
        throw std::invalid_argument("EQMOM native family mass is unrepresentable.");
    if (!positive(temperature) || !positive(pressure) || temperature < gas.bounds().minimum_temperature ||
        temperature > gas.bounds().maximum_temperature)
        throw std::invalid_argument("EQMOM capillary trial temperature or pressure is invalid.");

    const auto range = pressure_bounds(gas, pressure, branch);
    const auto tension = law.evaluate(temperature);
    observe_rounding(rounding);
    result.surface_tension_N_per_m = tension.sigma_N_per_m;
    result.d_surface_tension_dT_N_per_m_K = tension.d_sigma_dT_N_per_m_K;
    result.total_count = number;
    result.total_mass_kg = total_mass;
    result.sample_count = rule.points.size();
    result.occupied = true;
    result.support_lower_mass_kg = std::numeric_limits<double>::infinity();

    const double sigma = tension.sigma_N_per_m;
    if (sigma > 0 && !(range.upper > pressure))
        throw CapillaryRangeError("EQMOM positive curvature requires pressure above the carrier pressure.");
    std::optional<double> rho_at_upper, rho_at_lower;
    const auto below_branch = [&](double mass)
    {
        if (mass == 0)
            return true;
        if (!rho_at_upper)
        {
            rho_at_upper = gas.evaluate(temperature, range.upper, fractions).density;
            observe_rounding(rounding);
        }
        return compare_branch_mass(mass, *rho_at_upper, sigma, range.upper - pressure) < 0;
    };
    const auto above_branch = [&](double mass)
    {
        if (range.lower == pressure)
            return false;
        if (std::isinf(mass))
            return true;
        if (!rho_at_lower)
        {
            rho_at_lower = gas.evaluate(temperature, range.lower, fractions).density;
            observe_rounding(rounding);
        }
        return compare_branch_mass(mass, *rho_at_lower, sigma, range.lower - pressure) > 0;
    };
    for (std::size_t r = 0; r < result.segments.size(); ++r)
    {
        auto& segment = result.segments[r];
        const auto samples = rule.segment(r);
        segment.sample_offset = rule.segment_offsets[r];
        segment.sample_count = samples.size();
        if (samples.empty())
            continue;
        const auto& bounds = schema.segments()[r];
        segment.occupied = true;
        // The certified rule marks the secondary points of the first primary component.
        segment.continuous = !samples.front().is_dirac;
        if (segment.continuous)
        {
            segment.support_lower_mass_kg = bounds.lower_mass_kg;
            segment.support_upper_mass_kg = bounds.upper_mass_kg;
            if (std::isinf(bounds.upper_mass_kg) && !domain.unbounded_tail_certified)
                throw CapillaryRangeError("EQMOM occupied unbounded support requires a continuous tail certificate.");
            if (sigma > 0)
            {
                if (!domain.small_size_continuation_certified && below_branch(bounds.lower_mass_kg))
                    throw CapillaryRangeError("EQMOM continuous support extends below the capillary branch without a "
                                              "continuation certificate.");
                if (above_branch(bounds.upper_mass_kg))
                    throw CapillaryRangeError("EQMOM continuous support exceeds the capillary branch mass.");
            }
        }
        else
        {
            const auto [smallest, largest] =
                std::ranges::minmax_element(samples, {}, &EqmomSecondaryPoint::physical_mass_kg);
            segment.support_lower_mass_kg = smallest->physical_mass_kg;
            segment.support_upper_mass_kg = largest->physical_mass_kg;
        }
        const auto block = moments.segment(schema, r);
        segment.total_count = block[0];
        segment.total_mass_kg = EqmomSegmentCoordinate{schema, r}.native_segment_mass_kg(block);
        if (!positive(segment.total_mass_kg))
            throw std::invalid_argument("EQMOM segment mass is unrepresentable.");
        result.continuous = result.continuous || segment.continuous;
        result.support_lower_mass_kg = std::min(result.support_lower_mass_kg, segment.support_lower_mass_kg);
        result.support_upper_mass_kg = std::max(result.support_upper_mass_kg, segment.support_upper_mass_kg);
    }

    result.points.reserve(rule.points.size());
    qbmm_capillary_detail::CapillaryGasSamples gas_samples(gas, fractions, temperature, rule.points.size() > 1);
    for (const auto& sample : rule.points)
    {
        if (sigma > 0 && (below_branch(sample.physical_mass_kg) || above_branch(sample.physical_mass_kg)))
            throw CapillaryRangeError("EQMOM represented sample is outside the capillary branch mass interval.");
        try
        {
            result.points.push_back({sample,
                gas_samples.solve(law, sample.physical_mass_kg, sample.weight, pressure, branch, basis, rounding)});
        }
        catch (const std::domain_error& error)
        {
            throw CapillaryRangeError(error.what());
        }
    }
    for (std::size_t r = 0; r < result.segments.size(); ++r)
        accumulate_geometry(result.segments[r], result.segment_points(r));
    accumulate_geometry(result, result.points);
    return result;
}

EqmomCapillaryGeometry describe_geometry(
    const EqmomCapillarySegmentState& state, std::span<const EqmomCapillaryPointState> points, double cell_volume)
{
    EqmomCapillaryGeometry result;
    if (points.empty())
        return result;
    result.absent = false;
    result.number_density = state.total_count / cell_volume;
    result.mass_kg = state.total_mass_kg;
    result.area_density = state.total_area_m2 / cell_volume;
    result.d32 = 6 * (state.total_volume_m3 / state.total_area_m2);
    result.support_min_mass_kg = state.support_lower_mass_kg;
    result.support_max_mass_kg = state.support_upper_mass_kg;
    result.min_quadrature_diameter_m = std::numeric_limits<double>::infinity();
    result.laplace_pressure_min_pa = std::numeric_limits<double>::infinity();
    for (const auto& point : points)
    {
        result.min_quadrature_diameter_m = std::min(result.min_quadrature_diameter_m, point.node.diameter_m);
        result.max_quadrature_diameter_m = std::max(result.max_quadrature_diameter_m, point.node.diameter_m);
        result.laplace_pressure_min_pa = std::min(result.laplace_pressure_min_pa, point.node.laplace_pressure_pa);
        result.laplace_pressure_max_pa = std::max(result.laplace_pressure_max_pa, point.node.laplace_pressure_pa);
    }
    if (!positive(result.number_density) || !positive(result.area_density) || !positive(result.d32))
        throw std::domain_error("EQMOM geometry densities or Sauter diameter are unrepresentable.");
    return result;
}

struct PhaseComposition
{
    double mass = 0;
    std::vector<double> mole_fractions;
};

PhaseComposition validate_phase(const PhaseThermalState& phase, const MixtureThermodynamics& gas)
{
    if (!phase.thermodynamics || !std::isfinite(phase.internal_energy) ||
        phase.thermodynamics->catalog().fingerprint() != gas.catalog().fingerprint() ||
        phase.thermodynamics->energy_convention() != gas.energy_convention())
        throw std::invalid_argument("EQMOM equilibrium phase EOS, catalog, or caloric reference is incompatible.");
    const auto species = phase.thermodynamics->catalog().species();
    if (species.size() != phase.moles.size())
        throw std::invalid_argument("EQMOM equilibrium phase stocks do not match their catalog.");

    Sum amount, mass;
    for (std::size_t i = 0; i < phase.moles.size(); ++i)
    {
        if (!nonnegative(phase.moles[i]))
            throw std::invalid_argument("EQMOM equilibrium phase stocks must be finite and nonnegative.");
        amount += phase.moles[i];
        mass += phase.moles[i] * species[i].molarMass;
    }
    if (!nonnegative(amount.value()) || !nonnegative(mass.value()) || (amount.value() > 0) != (mass.value() > 0))
        throw std::invalid_argument("EQMOM equilibrium phase molar amount or mass is unrepresentable.");
    if (!(amount.value() > 0))
    {
        if (phase.internal_energy != 0 || phase.temperature != 0)
            throw std::invalid_argument("EQMOM absent equilibrium phase requires zero energy and temperature.");
        return {};
    }

    auto fractions = phase.moles;
    for (double& fraction : fractions)
    {
        const double moles = fraction;
        fraction /= amount.value();
        if (moles > 0 && !positive(fraction))
            throw std::invalid_argument("EQMOM equilibrium phase mole fraction is unrepresentable.");
    }
    return {mass.value(), std::move(fractions)};
}

struct EquilibriumTrial
{
    EqmomCapillaryEquilibriumState state;
    double energy_resolution = 0;
};

EquilibriumTrial sample_equilibrium(const EqmomPopulationSchema& schema, const EqmomCapillaryEquilibriumInput& input,
    double family_mass, std::span<const double> gas_fractions, std::span<const PhaseComposition> compositions,
    double pressure, double temperature, eqmom_thermal_detail::EquilibriumControls controls, int* rounding)
{
    EquilibriumTrial trial;
    auto& result = trial.state;
    result.temperature_K = temperature;
    observe_rounding(rounding);
    result.family = evaluate_family(schema, input.number, family_mass, input.moments, input.rule, input.gas,
        gas_fractions, input.surface_tension, temperature, pressure, input.branch, input.domain, input.basis, rounding);
    result.phases.assign(input.other_phases.begin(), input.other_phases.end());
    result.phase_volumes_m3.resize(compositions.size());

    Sum volume, energy, vp, vt, ep, et, magnitudes;
    for (const auto& point : result.family.points)
    {
        const auto& node = point.node;
        volume += node.count * node.volume_m3;
        const double bubble_energy = node.count * node.internal_energy_J;
        energy += bubble_energy;
        energy += std::fma(node.count, node.internal_energy_J, -bubble_energy);
        vp += node.count * node.dvolume_dp_l;
        vt += node.count * node.dvolume_dT;
        ep += node.count * node.dinternal_energy_dp_l;
        et += node.count * node.dinternal_energy_dT;
        magnitudes += epsilon * std::abs(node.count * node.internal_energy_J);
    }
    for (std::size_t i = 0; i < compositions.size(); ++i)
    {
        auto& phase = result.phases[i];
        phase.absolute_pressure = pressure;
        const auto& [mass, fractions] = compositions[i];
        if (fractions.empty())
            continue;

        phase.temperature = temperature;
        const bool frozen = !controls.other_phase_closures.empty() && controls.other_phase_closures[i].evaluate;
        double vi, energy_roundoff = 0;
        if (frozen)
        {
            const auto sample = controls.other_phase_closures[i].evaluate(temperature, pressure);
            observe_rounding(rounding);
            vi = sample.volume_m3;
            phase.internal_energy = sample.internal_energy_J;
            vp += sample.dvolume_dp_l;
            vt += sample.dvolume_dT;
            ep += sample.dinternal_energy_dp_l;
            et += sample.dinternal_energy_dT;
        }
        else
        {
            const auto point = phase.thermodynamics->evaluate(temperature, pressure, fractions);
            observe_rounding(rounding);
            vi = mass / point.density;
            phase.internal_energy = mass * point.internal_energy;
            energy_roundoff = std::fma(mass, point.internal_energy, -phase.internal_energy);
            vp += -vi * (point.density_pressure / point.density);
            vt += -vi * (point.density_temperature / point.density);
            ep += mass * point.internal_energy_pressure;
            et += mass * point.internal_energy_temperature;
        }
        if (!positive(vi) || !std::isfinite(phase.internal_energy))
            throw CapillaryRangeError("EQMOM occupied phase volume or energy is unrepresentable.");
        result.phase_volumes_m3[i] = vi;
        volume += vi;
        energy += phase.internal_energy;
        energy += energy_roundoff;
        magnitudes += epsilon * std::abs(phase.internal_energy);
    }
    result.total_volume_m3 = volume.value();
    result.total_internal_energy_J = energy.value();
    result.dtotal_volume_dp_l = vp.value();
    result.dtotal_volume_dT = vt.value();
    result.dtotal_internal_energy_dp_l = ep.value();
    result.dtotal_internal_energy_dT = et.value();

    const auto source = input.source ? input.source(temperature, pressure) : EqmomEnergySource{};
    observe_rounding(rounding);
    auto volume_change = volume;
    volume_change += -input.work_volume_m3;
    auto residual = energy;
    residual += -input.advected_energy_J;
    residual += -source.energy_J;
    if (controls.include_pressure_work)
    {
        for (const double dv : volume_change.components())
        {
            const double work = pressure * dv;
            residual += work;
            residual += std::fma(pressure, dv, -work);
        }
    }
    result.energy_residual_J = residual.value();
    Sum rp, rt;
    rp.append(ep);
    if (controls.include_pressure_work)
        rp.append(volume_change);
    rp += -source.denergy_dp_l;
    const double work_pressure = controls.include_pressure_work ? pressure : 0;
    result.dresidual_dp_l = std::fma(work_pressure, vp.value(), rp.value());
    rt.append(et);
    rt += -source.denergy_dT;
    result.dresidual_dT = std::fma(work_pressure, vt.value(), rt.value());

    magnitudes += epsilon * std::abs(input.advected_energy_J);
    magnitudes += epsilon * std::abs(source.energy_J);
    if (controls.include_pressure_work)
    {
        magnitudes += (epsilon * pressure) * result.total_volume_m3;
        magnitudes += (epsilon * pressure) * input.work_volume_m3;
    }
    const double slope_floor =
        16 * epsilon *
        std::max({std::abs(et.value()), std::abs(work_pressure * vt.value()), std::abs(source.denergy_dT)});
    const auto finite = [](double value) { return std::isfinite(value); };
    const std::array values{result.total_volume_m3, result.total_internal_energy_J, result.dtotal_volume_dp_l,
        result.dtotal_volume_dT, result.dtotal_internal_energy_dp_l, result.dtotal_internal_energy_dT,
        result.energy_residual_J, result.dresidual_dp_l, result.dresidual_dT, magnitudes.value()};
    if (!std::ranges::all_of(values, finite))
        throw std::domain_error("EQMOM equilibrium energy, volume or derivative is unrepresentable.");
    if (!(result.dresidual_dT > slope_floor))
        throw std::domain_error("EQMOM equilibrium requires a positive resolved caloric slope.");

    // Certify the energy balance at its operand resolution. Formation
    // references can make that roundoff larger than an ulp of temperature.
    // Reject when the available energy precision cannot resolve the root.
    trial.energy_resolution = 8 * magnitudes.value();
    if (trial.energy_resolution / result.dresidual_dT > 2e-9 * temperature)
        throw std::domain_error("EQMOM equilibrium energy operands cannot resolve the caloric root.");
    return trial;
}

bool is_root(const EquilibriumTrial& trial)
{
    return std::abs(trial.state.energy_residual_J) <= trial.energy_resolution;
}

template<class Evaluate>
EqmomCapillaryEquilibriumState solve_temperature(double lower, double upper, double seed, Evaluate&& evaluate)
{
    const auto try_sample = [&](double temperature) -> std::optional<EquilibriumTrial>
    {
        try
        {
            return evaluate(temperature);
        }
        catch (const CapillaryRangeError&)
        {
            return std::nullopt;
        }
    };

    auto initial = try_sample(seed);
    for (int i = 0; !initial && lower < upper && i <= 16; ++i)
    {
        const double temperature = std::lerp(lower, upper, i / 16.0);
        if (temperature != seed)
            initial = try_sample(temperature);
    }
    if (!initial)
        throw EqmomCaloricRangeError(
            "EQMOM equilibrium could not locate a feasible temperature in the declared interval.");
    if (is_root(*initial))
        return std::move(initial->state);

    std::optional<EquilibriumTrial> low, high;
    const auto retain = [&](EquilibriumTrial trial)
    {
        if (trial.state.energy_residual_J < 0)
        {
            lower = trial.state.temperature_K;
            low = std::move(trial);
        }
        else
        {
            upper = trial.state.temperature_K;
            high = std::move(trial);
        }
    };
    retain(std::move(*initial));

    bool sampled_outer_bound = false;
    for (int i = 0; i < 360; ++i)
    {
        const auto& best =
            low && (!high || std::abs(low->state.energy_residual_J) <= std::abs(high->state.energy_residual_J)) ? *low
                                                                                                                : *high;
        double temperature = std::midpoint(lower, upper);
        if ((!low || !high) && !sampled_outer_bound)
        {
            temperature = low ? upper : lower;
            sampled_outer_bound = true;
        }
        else if (i % 2 == 0)
        {
            const double newton = best.state.temperature_K - best.state.energy_residual_J / best.state.dresidual_dT;
            if (newton > lower && newton < upper)
                temperature = newton;
        }

        if (temperature == best.state.temperature_K)
            break;
        auto trial = try_sample(temperature);
        if (!trial)
        {
            if (low && high)
                throw std::domain_error(
                    "EQMOM equilibrium temperature bracket crosses an infeasible capillary branch.");
            if (low)
                upper = temperature;
            else
                lower = temperature;
            continue;
        }
        if (is_root(*trial))
            return std::move(trial->state);
        if (!(temperature > lower && temperature < upper) && !(low && high) &&
            ((trial->state.energy_residual_J < 0) == bool(low)))
            break;
        retain(std::move(*trial));
    }
    throw EqmomCaloricRangeError("EQMOM equilibrium energy has no resolved root on the sampled caloric branch.");
}
} // namespace

EqmomCapillaryGeometryView eqmom_capillary_geometry(
    const EqmomPopulationSchema& schema, const EqmomCapillaryFamilyState& family, double cell_volume_m3)
{
    if (!positive(cell_volume_m3) || family.schema_fingerprint != schema.fingerprint() ||
        family.segments.size() != schema.segments().size() || family.sample_count != family.points.size())
        throw std::invalid_argument("EQMOM geometry needs a positive cell volume and a compatible capillary family.");
    EqmomCapillaryGeometryView result;
    static_cast<EqmomCapillaryGeometry&>(result) = describe_geometry(family, family.points, cell_volume_m3);
    result.segments.reserve(family.segments.size());
    std::size_t offset = 0;
    for (std::size_t r = 0; r < family.segments.size(); ++r)
    {
        const auto& segment = family.segments[r];
        if (segment.sample_offset != offset || segment.sample_count > family.points.size() - offset)
            throw std::invalid_argument("EQMOM geometry capillary sample slice is invalid.");
        result.segments.push_back(describe_geometry(segment, family.segment_points(r), cell_volume_m3));
        offset += segment.sample_count;
    }
    if (offset != family.points.size())
        throw std::invalid_argument("EQMOM geometry capillary sample slices do not span the family.");
    return result;
}

EqmomCapillaryFamilyState solve_eqmom_capillary_family(const EqmomPopulationSchema& schema, double number,
    std::span<const double> species_moles, const EqmomExpandedMoments& moments, const EqmomQuadratureRule& rule,
    const MixtureThermodynamics& gas, const SurfaceTensionLaw& surface_tension, double temperature_K,
    double carrier_pressure_pa, QbmmCapillaryBranchOptions branch, EqmomCapillaryDomainPolicy domain,
    QbmmCapillaryEnergyBasis basis)
{
    return eqmom_thermal_detail::sample_eqmom_capillary_family(schema, {number, species_moles, moments, rule}, gas,
        surface_tension, temperature_K, carrier_pressure_pa, branch, domain, basis, -1);
}

EqmomCapillaryFamilyState eqmom_thermal_detail::sample_eqmom_capillary_family(const EqmomPopulationSchema& schema,
    const EqmomFrozenThermalStock& stock, const MixtureThermodynamics& gas, const SurfaceTensionLaw& surface_tension,
    double temperature_K, double carrier_pressure_pa, QbmmCapillaryBranchOptions branch,
    EqmomCapillaryDomainPolicy domain, QbmmCapillaryEnergyBasis basis, int canonical_rule_rounding)
{
    validate_qbmm_capillary_energy_basis(basis);
    validate_frozen_family(
        schema, stock.number, stock.species_moles, stock.moments, stock.rule, gas, canonical_rule_rounding);
    const double total_mass = schema.scaled_mass(stock.species_moles) * schema.mass_scale_kg();
    const auto fractions = stock.number > 0 ? mole_fractions(schema) : std::vector<double>{};
    return evaluate_family(schema, stock.number, total_mass, stock.moments, stock.rule, gas, fractions, surface_tension,
        temperature_K, carrier_pressure_pa, branch, domain, basis);
}

eqmom_thermal_detail::PreparedEqmomCapillaryFamily::PreparedEqmomCapillaryFamily(const EqmomPopulationSchema& schema,
    double number, std::span<const double> species_moles, const EqmomExpandedMoments& moments,
    const EqmomFamilyInversion& inversion, const MixtureThermodynamics& gas)
    : d_schema(schema), d_number(number), d_species_moles(species_moles), d_moments(moments),
      d_rule(build_eqmom_quadrature(schema, moments, inversion)), d_gas(gas),
      d_rounding_mode(detail::floating_point_mode()),
      d_total_mass(schema.scaled_mass(species_moles) * schema.mass_scale_kg()), d_fractions(mole_fractions(schema))
{
    (void) eqmom_pack_moments(schema, number, species_moles, moments);
}

EqmomCapillaryFamilyState eqmom_thermal_detail::PreparedEqmomCapillaryFamily::evaluate(const SurfaceTensionLaw& law,
    double temperature_K, double carrier_pressure_pa, QbmmCapillaryBranchOptions branch,
    EqmomCapillaryDomainPolicy domain) const
{
    // A trial can call supplied laws. Certify the inventory again if the rounding mode changed.
    if (d_rounding_mode < 0 || detail::floating_point_mode() != d_rounding_mode)
        return solve_eqmom_capillary_family(d_schema, d_number, d_species_moles, d_moments, d_rule, d_gas, law,
            temperature_K, carrier_pressure_pa, branch, domain);
    return evaluate_family(d_schema, d_number, d_total_mass, d_moments, d_rule, d_gas, d_fractions, law, temperature_K,
        carrier_pressure_pa, branch, domain, QbmmCapillaryEnergyBasis::MechanicalGasInternalEnergy);
}

EqmomCapillaryEquilibriumState eqmom_thermal_detail::solve_eqmom_capillary_equilibrium(
    const EqmomCapillaryEquilibriumInput& input, double carrier_pressure_pa, EquilibriumControls controls,
    int* rounding)
{
    const auto& schema = input.schema;
    validate_qbmm_capillary_energy_basis(input.basis);
    if (!positive(carrier_pressure_pa) || !std::isfinite(input.advected_energy_J) || !nonnegative(input.work_volume_m3))
        throw std::invalid_argument(
            "EQMOM equilibrium needs finite energy and work volume and positive carrier pressure.");

    validate_frozen_family(schema, input.number, input.species_moles, input.moments, input.rule, input.gas,
        controls.canonical_rule_rounding);
    const double family_mass = input.schema.scaled_mass(input.species_moles) * input.schema.mass_scale_kg();
    const auto gas_fractions = input.number > 0 ? mole_fractions(input.schema) : std::vector<double>{};

    double lower = 0, upper = std::numeric_limits<double>::infinity();
    const auto intersect = [&](double lo, double hi)
    {
        lower = std::max(lower, lo);
        upper = std::min(upper, hi);
    };
    if (input.number > 0)
    {
        const auto& b = input.gas.bounds();
        intersect(b.minimum_temperature, b.maximum_temperature);
        intersect(input.surface_tension.minimum_temperature_K, input.surface_tension.maximum_temperature_K);
    }
    bool occupied = input.number > 0;
    std::vector<PhaseComposition> compositions;
    compositions.reserve(input.other_phases.size());
    if (!controls.other_phase_closures.empty() && controls.other_phase_closures.size() != input.other_phases.size())
        throw std::invalid_argument("EQMOM equilibrium frozen closures must match the ordinary phase slots.");
    for (std::size_t i = 0; i < input.other_phases.size(); ++i)
    {
        const auto& phase = input.other_phases[i];
        auto composition = validate_phase(phase, input.gas);
        if (composition.mass > 0)
        {
            occupied = true;
            const bool frozen = !controls.other_phase_closures.empty() && controls.other_phase_closures[i].evaluate;
            const auto& b = frozen ? controls.other_phase_closures[i].bounds : phase.thermodynamics->bounds();
            if (carrier_pressure_pa < b.minimum_pressure || carrier_pressure_pa > b.maximum_pressure)
                throw EqmomCaloricRangeError("EQMOM occupied phase pressure is outside its caloric bounds.");
            intersect(b.minimum_temperature, b.maximum_temperature);
        }
        compositions.push_back(std::move(composition));
    }
    if (!occupied)
        throw std::domain_error("EQMOM equilibrium requires an occupied caloric phase.");

    if (input.temperature_bracket_K)
    {
        const auto [lo, hi] = *input.temperature_bracket_K;
        if (!positive(lo) || !positive(hi) || lo > hi)
            throw std::invalid_argument("EQMOM equilibrium temperature bracket must be ordered, positive and finite.");
        intersect(lo, hi);
    }
    if (lower > upper)
        throw EqmomCaloricRangeError("EQMOM occupied phases have no common temperature interval.");
    if (input.temperature_seed_K && !positive(*input.temperature_seed_K))
        throw std::invalid_argument("EQMOM equilibrium temperature seed must be positive and finite.");
    const double seed =
        input.temperature_seed_K && *input.temperature_seed_K >= lower && *input.temperature_seed_K <= upper
            ? *input.temperature_seed_K
            : std::midpoint(lower, upper);

    auto result = solve_temperature(lower, upper, seed,
        [&](double temperature)
        {
            return sample_equilibrium(schema, input, family_mass, gas_fractions, compositions, carrier_pressure_pa,
                temperature, controls, rounding);
        });
    result.dtemperature_dp_l = -result.dresidual_dp_l / result.dresidual_dT;
    result.compressibility_m3_per_Pa =
        -std::fma(result.dtotal_volume_dT, result.dtemperature_dp_l, result.dtotal_volume_dp_l);
    if (!std::isfinite(result.dtemperature_dp_l) || !std::isfinite(result.compressibility_m3_per_Pa) ||
        result.compressibility_m3_per_Pa < 0)
        throw std::domain_error("EQMOM equilibrium pressure response is nonphysical or unrepresentable.");
    return result;
}

EqmomCapillaryEquilibriumState solve_eqmom_capillary_equilibrium(
    const EqmomCapillaryEquilibriumInput& input, double carrier_pressure_pa)
{
    return eqmom_thermal_detail::solve_eqmom_capillary_equilibrium(input, carrier_pressure_pa, {});
}
} // namespace SimpleFluid::Reacting
