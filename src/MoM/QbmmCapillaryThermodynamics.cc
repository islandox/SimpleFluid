#include "MoM/QbmmCapillaryThermodynamics.hh"

#include "MoM/QbmmPopulationSchema.hh"
#include "MoM/details/QbmmCapillaryGasSamples.hh"
#include "utils/CompensatedSum.hh"
#include "utils/details/FloatingPointMode.hh"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace
{
using Sum = detail::CompensatedSum<double>;
using qbmm_capillary_detail::CapillaryPressurePoints;
using qbmm_capillary_detail::observe_rounding;

constexpr double epsilon = std::numeric_limits<double>::epsilon();
constexpr double minimum_stability_margin = 1e-12;
constexpr double sphere_volume_factor = (4.0 / 3.0) * std::numbers::pi;
constexpr double sphere_area_factor = 4.0 * std::numbers::pi;

bool positive(double value)
{
    return std::isfinite(value) && value > 0;
}

bool nonnegative(double value)
{
    return std::isfinite(value) && value >= 0;
}

void validate_trial(const MixtureThermodynamics& gas, double temperature, double carrier_pressure)
{
    if (gas.kind() != EOSKind::Gas || !positive(temperature) || !positive(carrier_pressure))
        throw std::invalid_argument("QBMM capillary trial needs a gas EOS and positive finite T and carrier pressure.");
    const auto& bounds = gas.bounds();
    if (temperature < bounds.minimum_temperature || temperature > bounds.maximum_temperature)
        throw std::invalid_argument("QBMM capillary temperature is outside the gas EOS interval.");
}

void validate_mole_fractions(const MixtureThermodynamics& gas, std::span<const double> fractions)
{
    if (fractions.size() != gas.catalog().species().size())
        throw std::invalid_argument("QBMM capillary mole fractions must match the gas EOS catalog.");
    Sum sum;
    for (const double fraction : fractions)
    {
        if (!nonnegative(fraction) || fraction > 1)
            throw std::invalid_argument("QBMM capillary mole fractions must be finite and in [0, 1].");
        sum += fraction;
    }
    if (std::abs(sum.value() - 1) > 2.e-12)
        throw std::invalid_argument("QBMM capillary mole fractions must sum to one.");
}

std::vector<double> schema_mole_fractions(const QbmmPopulationSchema& schema)
{
    const auto mass_fractions = schema.mass_fractions();
    const auto& species = schema.catalog().species();
    std::vector<double> fractions(mass_fractions.size());
    Sum sum;
    for (std::size_t i = 0; i < fractions.size(); ++i)
    {
        fractions[i] = mass_fractions[i] / species[i].molarMass;
        sum += fractions[i];
    }
    const double moles_per_kg = sum.value();
    if (!positive(moles_per_kg))
        throw std::domain_error("QBMM capillary family molar composition is unrepresentable.");
    for (std::size_t i = 0; i < fractions.size(); ++i)
    {
        fractions[i] /= moles_per_kg;
        if (mass_fractions[i] > 0 && !positive(fractions[i]))
            throw std::domain_error("QBMM capillary family mole fraction is unrepresentable.");
    }
    return fractions;
}

CaloricPressureInterval pressure_interval(
    const MixtureThermodynamics& gas, double carrier_pressure, const QbmmCapillaryBranchOptions& branch)
{
    const auto& bounds = gas.bounds();
    CaloricPressureInterval interval{std::max(carrier_pressure, bounds.minimum_pressure), bounds.maximum_pressure};
    if (branch.internal_pressure_interval)
    {
        const auto supplied = *branch.internal_pressure_interval;
        if (!positive(supplied.lower) || !positive(supplied.upper) || supplied.lower > supplied.upper)
            throw std::invalid_argument("QBMM capillary pressure bounds must be finite, positive and ordered.");
        interval.lower = std::max(interval.lower, supplied.lower);
        interval.upper = std::min(interval.upper, supplied.upper);
    }
    if (branch.pressure_seed_pa && !std::isfinite(*branch.pressure_seed_pa))
        throw std::invalid_argument("QBMM capillary pressure seed must be finite.");
    if (interval.lower > interval.upper)
        throw std::domain_error("QBMM capillary branch has no admissible internal pressure.");
    return interval;
}

struct PressureSample
{
    double pressure, volume, radius, laplace, density_pressure_ratio, margin, residual;
    MixtureThermodynamicPoint point;
    const CapillaryPressurePoints::Entry* cached;
};

PressureSample make_pressure_sample(MixtureThermodynamicPoint owned, double mass, double q, double carrier_pressure,
    double sigma, const CapillaryPressurePoints::Entry* cached = nullptr)
{
    const auto& point = cached ? cached->point : owned;
    const double volume = mass / point.density;
    const double radius = std::cbrt(volume) / std::cbrt(sphere_volume_factor);
    if (!positive(volume) || !positive(radius))
        throw std::domain_error("QBMM capillary bubble volume or radius is unrepresentable.");
    const double jump_per_tension = 2 / radius;
    const double laplace = sigma * jump_per_tension;
    const double alpha = point.density_pressure / point.density;
    const double margin = std::fma(-laplace / 3, alpha, 1.0);
    const double residual = std::fma(-sigma, jump_per_tension, q - carrier_pressure);
    if (!std::isfinite(laplace) || !std::isfinite(margin) || !std::isfinite(residual))
        throw std::domain_error("QBMM capillary EOS/Laplace pressure sample is unrepresentable.");
    return {q, volume, radius, laplace, alpha, margin, residual, std::move(owned), cached};
}

bool stable(const PressureSample& sample)
{
    return sample.margin > minimum_stability_margin;
}

void require_stable(const PressureSample& sample)
{
    if (!stable(sample))
        throw std::domain_error("QBMM capillary EOS/Laplace branch is unstable at a sampled pressure.");
}

void require_monotone(const PressureSample& lower, const PressureSample& upper)
{
    const double distance = (upper.pressure - lower.pressure) - (upper.laplace - lower.laplace);
    const double roundoff = 8 * epsilon * std::max(upper.laplace, lower.laplace);
    if (distance < -roundoff)
        throw std::domain_error("QBMM capillary EOS/Laplace branch is non-monotone at sampled pressures.");
}

bool resolved_root(const PressureSample& sample)
{
    return std::abs(sample.residual) <= 16 * epsilon * sample.pressure;
}

PressureSample sample_gas_pressure(const MixtureThermodynamics& gas, std::span<const double> fractions, double mass,
    double temperature, double q, double carrier_pressure, double sigma, CapillaryPressurePoints::Entry* entry,
    int* rounding)
{
    if (entry && (entry->pressure == 0 || entry->pressure == q))
    {
        // Fill once. The resolved node takes its own copy of the EOS point.
        if (entry->pressure == 0)
        {
            entry->point = gas.evaluate(temperature, q, fractions);
            entry->pressure = q;
        }
        return make_pressure_sample({}, mass, q, carrier_pressure, sigma, entry);
    }
    auto point = gas.evaluate(temperature, q, fractions);
    observe_rounding(rounding);
    return make_pressure_sample(std::move(point), mass, q, carrier_pressure, sigma);
}

PressureSample sample_prepared_gas_pressure(const MixtureThermodynamics& gas, std::span<const double> fractions,
    double mass, double temperature, double q, double carrier_pressure, double sigma,
    CapillaryPressurePoints& workspace)
{
    namespace mixture = mixture_thermodynamics_detail;
    mixture::validate_input(temperature, q, fractions, gas.bounds(), gas.catalog().species().size());
    if (!workspace.prepared)
        workspace.prepared.emplace(
            gas.catalog(), workspace.ideal.caloric, workspace.ideal.gas_constant, temperature, fractions);
    auto point = workspace.prepared->evaluate(q);
    mixture::validate_scalars(point, temperature, q, gas.kind(), gas.enthalpy_pressure_dependence());
    // Verify each trial even though only the resolved node needs the vector.
    for (const double fraction : fractions)
        mixture::validate_fugacity(fraction, fraction * q);
    return make_pressure_sample(std::move(point), mass, q, carrier_pressure, sigma);
}

PressureSample solve_pressure(const MixtureThermodynamics& gas, std::span<const double> fractions, double mass,
    double temperature, double carrier_pressure, double sigma, CaloricPressureInterval interval,
    std::optional<double> pressure_seed, CapillaryPressurePoints* cache = nullptr, int* rounding = nullptr)
{
    const auto evaluate = [&](double q, CapillaryPressurePoints::Entry* entry)
    {
        if (cache && (!entry || (entry->pressure != 0 && entry->pressure != q)))
            return sample_prepared_gas_pressure(gas, fractions, mass, temperature, q, carrier_pressure, sigma, *cache);
        return sample_gas_pressure(gas, fractions, mass, temperature, q, carrier_pressure, sigma, entry, rounding);
    };

    std::optional<PressureSample> seed;
    if (pressure_seed && *pressure_seed >= interval.lower && *pressure_seed <= interval.upper)
        seed = evaluate(*pressure_seed, cache ? &cache->seed : nullptr);
    const auto sample_at = [&](double q, CapillaryPressurePoints::Entry* entry)
    {
        if (!seed || seed->pressure != q)
            return evaluate(q, entry);
        auto sample = std::move(*seed);
        seed.reset();
        return sample;
    };

    // The residual tolerance measures root accuracy inside the admitted
    // interval. It must never move an excluded root across either endpoint.
    auto upper = sample_at(interval.upper, cache ? &cache->upper : nullptr);
    require_stable(upper);
    if (upper.residual < 0)
        throw std::domain_error("QBMM capillary root is above the admitted internal-pressure branch.");
    if (upper.residual == 0)
        return upper;
    if (interval.lower == interval.upper)
        throw std::domain_error("QBMM capillary root is outside the singleton internal-pressure interval.");
    if (seed && seed->pressure > interval.lower && stable(*seed) && resolved_root(*seed))
    {
        require_monotone(*seed, upper);
        return std::move(*seed);
    }

    auto lower = sample_at(interval.lower, cache ? &cache->lower : nullptr);
    // A small bubble can have a negative residual at the carrier pressure
    // even though the pressure derivative there is below the stability gate.
    // Advance through that part of the search range before solving on a stable bracket.
    while (!stable(lower))
    {
        if (lower.residual >= 0)
            throw std::domain_error("QBMM capillary root could not be bracketed by a stable lower pressure.");

        double pressure = std::midpoint(lower.pressure, upper.pressure);
        if (seed && seed->pressure > lower.pressure && seed->pressure < upper.pressure)
            pressure = seed->pressure;
        if (pressure == lower.pressure || pressure == upper.pressure)
            throw std::domain_error("QBMM capillary root could not be bracketed by a stable lower pressure.");
        auto sample = sample_at(pressure, cache ? &cache->midpoint : nullptr);
        if (stable(sample))
            require_monotone(sample, upper);
        else if (sample.residual >= 0)
            throw std::domain_error("QBMM capillary EOS/Laplace branch becomes unstable across the root.");

        if (sample.residual == 0)
            return sample;
        if (sample.residual < 0)
            lower = std::move(sample);
        else
            upper = std::move(sample);
    }
    require_monotone(lower, upper);

    if (lower.residual > 0)
        throw std::domain_error("QBMM capillary root is below the admitted internal-pressure branch.");
    if (resolved_root(lower))
        return lower;
    if (resolved_root(upper))
        return upper;

    double q = std::midpoint(lower.pressure, upper.pressure);
    if (seed && seed->pressure > lower.pressure && seed->pressure < upper.pressure)
        q = seed->pressure;
    for (int iteration = 0; iteration < 192; ++iteration)
    {
        if (upper.pressure - lower.pressure <= 4 * epsilon * q)
            break;

        auto sample = sample_at(q, cache && iteration == 0 ? &cache->midpoint : nullptr);
        require_stable(sample);
        require_monotone(lower, sample);
        require_monotone(sample, upper);
        if (resolved_root(sample))
            return sample;

        const double newton = q - sample.residual / sample.margin;
        if (sample.residual < 0)
            lower = std::move(sample);
        else
            upper = std::move(sample);
        q = std::midpoint(lower.pressure, upper.pressure);
        if (newton > lower.pressure && newton < upper.pressure)
            q = newton;
    }
    throw std::runtime_error("QBMM capillary pressure inversion did not converge.");
}

QbmmCapillaryNodeState node_state(
    PressureSample sample, double mass, double count, double carrier_pressure, SurfaceTensionPoint tension)
{
    require_stable(sample);
    QbmmCapillaryNodeState node;
    node.count = count;
    node.mass_kg = mass;
    node.radius_m = sample.radius;
    node.diameter_m = 2 * sample.radius;
    node.volume_m3 = sample.volume;
    node.area_m2 = sphere_area_factor * sample.radius * sample.radius;
    node.absolute_pressure_pa = sample.pressure;
    node.laplace_pressure_pa = sample.laplace;
    node.stability_margin = sample.margin;
    if (sample.cached)
        node.point = sample.cached->point;
    else
        node.point = std::move(sample.point);

    const double alpha = sample.density_pressure_ratio;
    const double theta = node.point.density_temperature / node.point.density;
    const double beta = (2 / node.radius_m) * tension.d_sigma_dT_N_per_m_K;
    node.dp_a_dp_l = 1 / node.stability_margin;
    node.dp_a_dT = std::fma(node.laplace_pressure_pa / 3, theta, beta) / node.stability_margin;
    // Combine the fixed-q density derivative and the pressure response before
    // dividing by D, keeping the cancellation implicit in the Laplace equation.
    const double density_p = alpha / node.stability_margin;
    const double density_T = std::fma(alpha, beta, theta) / node.stability_margin;
    node.dr_dp_l = -(node.radius_m / 3) * density_p;
    node.dr_dT = -(node.radius_m / 3) * density_T;
    node.dvolume_dp_l = -node.volume_m3 * density_p;
    node.dvolume_dT = -node.volume_m3 * density_T;
    node.darea_dp_l = -((2.0 / 3.0) * node.area_m2) * density_p;
    node.darea_dT = -((2.0 / 3.0) * node.area_m2) * density_T;

    node.internal_energy_J = mass * node.point.internal_energy;
    node.carrier_enthalpy_J = std::fma(carrier_pressure, node.volume_m3, node.internal_energy_J);
    node.dinternal_energy_dp_l = (mass * node.point.internal_energy_pressure) * node.dp_a_dp_l;
    node.dinternal_energy_dT =
        mass * std::fma(node.point.internal_energy_pressure, node.dp_a_dT, node.point.internal_energy_temperature);
    node.dcarrier_enthalpy_dp_l =
        std::fma(carrier_pressure, node.dvolume_dp_l, node.volume_m3 + node.dinternal_energy_dp_l);
    node.dcarrier_enthalpy_dT = std::fma(carrier_pressure, node.dvolume_dT, node.dinternal_energy_dT);

    const std::array signed_values{node.dr_dp_l, node.dr_dT, node.dp_a_dp_l, node.dp_a_dT, node.dvolume_dp_l,
        node.dvolume_dT, node.darea_dp_l, node.darea_dT, node.internal_energy_J, node.carrier_enthalpy_J,
        node.dinternal_energy_dp_l, node.dinternal_energy_dT, node.dcarrier_enthalpy_dp_l, node.dcarrier_enthalpy_dT};
    if (!positive(node.area_m2) || !std::ranges::all_of(signed_values, [](double x) { return std::isfinite(x); }))
        throw std::domain_error("QBMM capillary node geometry, energy or derivative is unrepresentable.");
    return node;
}

void validate_zero_tension_pressure(double pressure, CaloricPressureInterval interval)
{
    if (pressure < interval.lower || pressure > interval.upper)
        throw std::domain_error("QBMM zero-tension pressure is outside its admitted internal-pressure branch.");
}

QbmmCapillaryNodeState solve_node(const MixtureThermodynamics& gas, std::span<const double> mole_fractions,
    const SurfaceTensionLaw& surface_tension, double mass_kg, double count, double temperature_K,
    double carrier_pressure_pa, QbmmCapillaryBranchOptions branch, QbmmCapillaryEnergyBasis basis,
    CapillaryPressurePoints* cache, int* rounding = nullptr)
{
    validate_qbmm_capillary_energy_basis(basis);
    if (!positive(mass_kg) || !positive(count))
        throw std::invalid_argument("QBMM capillary atom needs positive finite mass and count.");
    validate_trial(gas, temperature_K, carrier_pressure_pa);
    validate_mole_fractions(gas, mole_fractions);
    const auto interval = pressure_interval(gas, carrier_pressure_pa, branch);
    const auto tension = surface_tension.evaluate(temperature_K);
    // The tension callback has already run. Reuse only values evaluated in
    // the default arithmetic mode, with no further supplied callbacks in this pressure solve.
    const int mode = cache || (rounding && *rounding >= 0) ? detail::floating_point_mode() : -1;
    if (rounding && *rounding >= 0 && mode != *rounding)
        *rounding = -1;
    if (cache && ((rounding && *rounding < 0) || mode != FE_TONEAREST))
        cache = nullptr;
    if (tension.sigma_N_per_m == 0)
    {
        validate_zero_tension_pressure(carrier_pressure_pa, interval);
        auto sample = sample_gas_pressure(gas, mole_fractions, mass_kg, temperature_K, carrier_pressure_pa,
            carrier_pressure_pa, 0., cache ? &cache->lower : nullptr, cache ? nullptr : rounding);
        return node_state(std::move(sample), mass_kg, count, carrier_pressure_pa, tension);
    }
    auto sample = solve_pressure(gas, mole_fractions, mass_kg, temperature_K, carrier_pressure_pa,
        tension.sigma_N_per_m, interval, branch.pressure_seed_pa, cache, cache ? nullptr : rounding);
    if (cache && !sample.cached)
        mixture_thermodynamics_detail::fill_ideal_fugacities(sample.point, sample.pressure, mole_fractions);
    return node_state(std::move(sample), mass_kg, count, carrier_pressure_pa, tension);
}
} // namespace

void validate_qbmm_capillary_energy_basis(QbmmCapillaryEnergyBasis basis)
{
    if (basis != QbmmCapillaryEnergyBasis::MechanicalGasInternalEnergy)
        throw std::invalid_argument("QBMM capillary thermodynamics supports the mechanical gas internal energy basis.");
}

QbmmCapillaryNodeState solve_qbmm_capillary_node(const MixtureThermodynamics& gas,
    std::span<const double> mole_fractions, const SurfaceTensionLaw& surface_tension, double mass_kg, double count,
    double temperature_K, double carrier_pressure_pa, QbmmCapillaryBranchOptions branch, QbmmCapillaryEnergyBasis basis)
{
    return solve_node(gas, mole_fractions, surface_tension, mass_kg, count, temperature_K, carrier_pressure_pa, branch,
        basis, nullptr);
}

qbmm_capillary_detail::CapillaryGasSamples::CapillaryGasSamples(
    const MixtureThermodynamics& gas, std::span<const double> fractions, double temperature, bool reuse_pressure_points)
    : d_gas(gas), d_fractions(fractions), d_temperature(temperature)
{
    if (reuse_pressure_points)
    {
        const auto builtin = gas.builtin_ideal_gas_identity();
        if (builtin && !builtin->has_supplied_transport)
            d_points.emplace(*builtin);
    }
}

QbmmCapillaryNodeState qbmm_capillary_detail::CapillaryGasSamples::solve(const SurfaceTensionLaw& surface_tension,
    double mass, double count, double carrier_pressure, const QbmmCapillaryBranchOptions& branch,
    QbmmCapillaryEnergyBasis basis, int* rounding)
{
    return solve_node(d_gas, d_fractions, surface_tension, mass, count, d_temperature, carrier_pressure, branch, basis,
        d_points ? &*d_points : nullptr, rounding);
}

QbmmCapillaryFamilyState solve_qbmm_capillary_family(const QbmmPopulationSchema& schema, QbmmCellView cell,
    const MixtureThermodynamics& gas, const SurfaceTensionLaw& surface_tension, double temperature_K,
    double carrier_pressure_pa, std::array<QbmmCapillaryBranchOptions, 2> branches, QbmmCapillaryEnergyBasis basis)
{
    validate_qbmm_capillary_energy_basis(basis);
    const auto moments = qbmm_cell_moments(schema, cell);
    const auto quadrature = invert_qbmm_moments(moments);
    if (!quadrature.valid())
        throw std::invalid_argument("QBMM capillary thermodynamics needs realizable population moments.");

    QbmmCapillaryFamilyState family;
    family.energy_basis = basis;
    if (gas.kind() != EOSKind::Gas || schema.catalog().fingerprint() != gas.catalog().fingerprint())
        throw std::invalid_argument("QBMM capillary family requires a gas EOS with the population schema catalog.");
    if (quadrature.status == InversionStatus::Absent)
        return family;

    validate_trial(gas, temperature_K, carrier_pressure_pa);
    const auto fractions = schema_mole_fractions(schema);
    const auto tension = surface_tension.evaluate(temperature_K);
    family.active_atoms = quadrature.active_atoms;
    family.total_count = cell.number;
    family.total_mass_kg = moments[1] * schema.mass_scale_kg();
    family.surface_tension_N_per_m = tension.sigma_N_per_m;
    family.d_surface_tension_dT_N_per_m_K = tension.d_sigma_dT_N_per_m_K;
    family.minimum_stability_margin = std::numeric_limits<double>::infinity();
    if (!positive(family.total_mass_kg))
        throw std::domain_error("QBMM capillary family mass is unrepresentable.");

    std::optional<MixtureThermodynamicPoint> common_point;
    for (unsigned i = 0; i < family.active_atoms; ++i)
    {
        const auto interval = pressure_interval(gas, carrier_pressure_pa, branches[i]);
        const auto atom = quadrature.atoms[i];
        const double mass = schema.mass_scale_kg() * atom.mass_over_scale;
        if (!positive(mass))
            throw std::domain_error("QBMM capillary atom mass is unrepresentable.");

        if (tension.sigma_N_per_m == 0)
        {
            validate_zero_tension_pressure(carrier_pressure_pa, interval);
            if (!common_point)
                common_point = gas.evaluate(temperature_K, carrier_pressure_pa, fractions);
            auto sample = make_pressure_sample(*common_point, mass, carrier_pressure_pa, carrier_pressure_pa, 0);
            family.nodes[i] = node_state(std::move(sample), mass, atom.count, carrier_pressure_pa, tension);
        }
        else
        {
            auto sample = solve_pressure(gas, fractions, mass, temperature_K, carrier_pressure_pa,
                tension.sigma_N_per_m, interval, branches[i].pressure_seed_pa);
            family.nodes[i] = node_state(std::move(sample), mass, atom.count, carrier_pressure_pa, tension);
        }
        family.minimum_stability_margin = std::min(family.minimum_stability_margin, family.nodes[i].stability_margin);
    }

    const auto total = [&](double QbmmCapillaryNodeState::* quantity)
    {
        Sum sum;
        for (const auto& node : std::span(family.nodes).first(family.active_atoms))
            sum += node.count * (node.*quantity);
        const double value = sum.value();
        if (!std::isfinite(value))
            throw std::domain_error("QBMM capillary family aggregate or derivative is unrepresentable.");
        return value;
    };
    family.total_volume_m3 = total(&QbmmCapillaryNodeState::volume_m3);
    family.total_area_m2 = total(&QbmmCapillaryNodeState::area_m2);
    family.total_internal_energy_J = total(&QbmmCapillaryNodeState::internal_energy_J);
    family.carrier_enthalpy_J = total(&QbmmCapillaryNodeState::carrier_enthalpy_J);
    family.dtotal_volume_dp_l = total(&QbmmCapillaryNodeState::dvolume_dp_l);
    family.dtotal_volume_dT = total(&QbmmCapillaryNodeState::dvolume_dT);
    family.dtotal_area_dp_l = total(&QbmmCapillaryNodeState::darea_dp_l);
    family.dtotal_area_dT = total(&QbmmCapillaryNodeState::darea_dT);
    family.dtotal_internal_energy_dp_l = total(&QbmmCapillaryNodeState::dinternal_energy_dp_l);
    family.dtotal_internal_energy_dT = total(&QbmmCapillaryNodeState::dinternal_energy_dT);
    family.dcarrier_enthalpy_dp_l = total(&QbmmCapillaryNodeState::dcarrier_enthalpy_dp_l);
    family.dcarrier_enthalpy_dT = total(&QbmmCapillaryNodeState::dcarrier_enthalpy_dT);
    if (!positive(family.total_volume_m3) || !positive(family.total_area_m2))
        throw std::domain_error("QBMM capillary family volume or area is unrepresentable.");
    return family;
}
} // namespace SimpleFluid::Reacting
