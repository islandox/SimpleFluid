/** @file PressureConditionedThermalCaloric.cc
 * @brief Caloric anchor preparation, temperature inversion and pressure tangents.
 */
#include "equations/details/PressureConditionedThermalReplay.hh"

#include "MoM/details/EqmomCaloricRangeError.hh"
#include "utils/Require.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

namespace SimpleFluid::Reacting::conditioned_thermal_detail
{
namespace
{
using ScalarSum = SimpleFluid::detail::CompensatedSum<double>;
namespace binary64 = SimpleFluid::detail::binary64;

void prepare_stock(PreparedStock& result, const SpeciesCatalog& catalog, std::span<const double> moles)
{
    require(moles.size() == catalog.species().size(), "Thermal species layout differs.");
    Acc amount, mass;
    for (size_t i = 0; i < moles.size(); ++i)
    {
        amount.add(moles[i]);
        mass.add_product(moles[i], catalog.species()[i].molarMass);
    }
    result.mass = mass;
    require(result.mass.value() > 0, "Occupied phase mass is not representable.");
    result.x.resize(moles.size());
    const auto total_amount = amount.value();
    for (size_t i = 0; i < moles.size(); ++i)
        result.x[i] = moles[i] / total_amount;
}

struct EnthalpySample
{
    double temperature;
    double slope, physical_scale, operand_scale, error, roundoff;
    size_t slot;
};
Point point(const MixtureThermodynamics& eos, const PreparedStock& stock, double t, double p)
{
    const auto properties = eos.evaluate(t, p, stock.x);
    const double rho = properties.density;
    const double mass = stock.mass.value();
    Point result;
    result.H.add_scaled(stock.mass, properties.enthalpy);
    Acc u;
    u.add_scaled(stock.mass, properties.internal_energy);
    result.U = u.value();
    const auto [volume, volume_correction] = binary64::product_terms({mass}, rho).components();
    result.V.add(volume);
    result.V.add(volume_correction);
    const auto volume_derivative = [&](double density_partial)
    { return binary64::product({-mass, density_partial}, rho, std::numeric_limits<double>::epsilon(), rho); };
    result.Vt = volume_derivative(properties.density_temperature);
    result.Vp = volume_derivative(properties.density_pressure);
    Acc Ht, Hp;
    Ht.add_scaled(stock.mass, properties.internal_energy_temperature);
    Ht.add_product(p, result.Vt);
    Hp.add_scaled(stock.mass, properties.internal_energy_pressure);
    Hp.append(result.V);
    Hp.add_product(p, result.Vp);
    result.Ht = Ht.value();
    result.Hp = Hp.value();
    result.caloric = std::abs(binary64::product({t, mass, properties.internal_energy_temperature}));
    result.viscosity = properties.dynamic_viscosity;
    require(std::isfinite(result.U) && std::isfinite(result.Ht) && result.Ht > 0 && std::isfinite(result.Hp) &&
                result.V.value() > 0 && std::isfinite(result.Vt) && std::isfinite(result.Vp),
        "Invalid thermal EOS enthalpy/volume derivatives.");
    return result;
}

Point capillary_point(CapillaryAnchor& anchor, const MixtureThermodynamics& eos, double temperature, double pressure,
    CapillarySample& sample)
{
    Acc H, V;
    ScalarSum Ht, Hp, Vt, Vp, U, caloric, viscosity;
    for (size_t i = 0; i < anchor.atoms.active_atoms; ++i)
    {
        auto& node = sample.nodes[i];
        node = capillary_node(anchor, eos, anchor.atoms.atoms[i], temperature, pressure, anchor.seeds[i]);
        anchor.seeds[i].pressure_seed_pa = node.absolute_pressure_pa;
        H.add_product(node.count, node.carrier_enthalpy_J);
        Ht += node.count * node.dcarrier_enthalpy_dT;
        Hp += node.count * node.dcarrier_enthalpy_dp_l;
        V.add_product(node.count, node.volume_m3);
        Vt += node.count * node.dvolume_dT;
        Vp += node.count * node.dvolume_dp_l;
        U += node.count * node.internal_energy_J;
        caloric += node.count * std::abs(temperature * node.dinternal_energy_dT);
    }
    for (const auto& node : std::span(sample.nodes).first(anchor.atoms.active_atoms))
        viscosity += ((node.count * node.volume_m3) / V.value()) * node.point.dynamic_viscosity;
    const Point result{
        H, V, Ht.value(), Hp.value(), Vt.value(), Vp.value(), U.value(), caloric.value(), viscosity.value()};
    if (!(result.V.value() > 0 && result.Ht > 0) ||
        !std::ranges::all_of(std::array{H.value(), Ht.value(), Hp.value(), V.value(), Vt.value(), Vp.value(), U.value(),
                                 caloric.value(), result.viscosity},
            [](double value) { return std::isfinite(value); }))
        throw ThermalCaloricRangeError("Capillary anchor has no positive caloric slope or representable properties.");
    return result;
}

Point frozen_family_point(const EqmomEquilibriumPhaseClosure& closure, double temperature, double pressure)
{
    try
    {
        const auto sample = closure.evaluate(temperature, pressure);
        Acc enthalpy, volume;
        enthalpy.add(sample.internal_energy_J);
        enthalpy.add_product(pressure, sample.volume_m3);
        volume.add(sample.volume_m3);
        const auto ht = std::fma(pressure, sample.dvolume_dT, sample.dinternal_energy_dT);
        const auto hp = std::fma(pressure, sample.dvolume_dp_l, sample.volume_m3 + sample.dinternal_energy_dp_l);
        const auto caloric = std::abs(temperature * sample.dinternal_energy_dT);
        if (!(sample.volume_m3 > 0 && ht > 0) ||
            !std::ranges::all_of(std::array{enthalpy.value(), sample.volume_m3, ht, hp, sample.dvolume_dT,
                                     sample.dvolume_dp_l, sample.internal_energy_J, caloric, sample.dynamic_viscosity},
                [](double value) { return std::isfinite(value); }))
            throw ThermalCaloricRangeError(
                "Frozen family anchor has no positive caloric slope or representable properties.");
        return {enthalpy, volume, ht, hp, sample.dvolume_dT, sample.dvolume_dp_l, sample.internal_energy_J, caloric,
            sample.dynamic_viscosity};
    }
    catch (const EqmomCaloricRangeError& error)
    {
        throw ThermalCaloricRangeError(error.what());
    }
}
} // namespace

CapillaryAnchor::CapillaryAnchor(const FrozenCapillaryFamily* family) : binding(family)
{
    if (!binding)
        return;
    count = family->initial_count;
    shape = family->initial_shape;
    const auto& schema = *family->schema;
    const auto species = schema.catalog().species();
    ScalarSum moles_per_kg;
    for (size_t s = 0; s < species.size(); ++s)
    {
        fractions.push_back(schema.mass_fractions()[s] / species[s].molarMass);
        moles_per_kg += fractions.back();
    }
    molar_mass = 1 / moles_per_kg.value();
    require(std::isfinite(molar_mass) && molar_mass > 0, "Unrepresentable capillary molar mass.");
    for (double& fraction : fractions)
        fraction /= moles_per_kg.value();
}

void CapillaryAnchor::prepare(std::span<const double> moles)
{
    const auto& schema = *binding->schema;
    const QbmmCellView view{
        schema.population(), schema.catalog().fingerprint(), moles, count, shape, schema.fingerprint()};
    atoms = invert_qbmm_moments(qbmm_cell_moments(schema, view));
    require(atoms.valid(), "Frozen capillary anchor has unrealizable population moments.");
}

QbmmCapillaryNodeState capillary_node(const CapillaryAnchor& anchor, const MixtureThermodynamics& eos,
    const QbmmAtom& atom, double temperature, double pressure, QbmmCapillaryBranchOptions seed)
{
    const auto evaluate = [&]()
    {
        try
        {
            return solve_qbmm_capillary_node(eos, anchor.fractions, *anchor.binding->law,
                atom.mass_over_scale * anchor.binding->schema->mass_scale_kg(), atom.count, temperature, pressure,
                seed);
        }
        catch (const std::domain_error& error)
        {
            throw ThermalCaloricRangeError(error.what());
        }
    };
    try
    {
        return evaluate();
    }
    catch (const ThermalCaloricRangeError&)
    {
        if (!seed.pressure_seed_pa)
            throw;
        seed.pressure_seed_pa.reset();
        return evaluate();
    }
}

bool ThermalReplay::frozen(size_t a) const
{
    return !frozen_phases.empty() && frozen_phases[a].evaluate;
}

bool ThermalReplay::capillary_phase(size_t a) const
{
    return capillary[a].binding || frozen(a);
}

std::pair<double, double> ThermalReplay::temperature_bounds(size_t phase) const
{
    if (frozen(phase))
    {
        const auto& bounds = frozen_phases[phase].bounds;
        return std::pair{bounds.minimum_temperature, bounds.maximum_temperature};
    }
    const auto& eos = final_templates[phase].thermodynamics->bounds();
    const auto* family = capillary[phase].binding;
    double lo = eos.minimum_temperature, hi = eos.maximum_temperature;
    if (family)
    {
        lo = std::max(lo, family->law->minimum_temperature_K);
        hi = std::min(hi, family->law->maximum_temperature_K);
    }
    return std::pair{lo, hi};
}

Point ThermalReplay::sample_phase(size_t a, double t, CapillarySample& sample)
{
    const auto& eos = *final_templates[a].thermodynamics;
    if (frozen(a))
        return frozen_family_point(frozen_phases[a], t, pressure);
    if (capillary[a].binding)
        return capillary_point(capillary[a], eos, t, pressure, sample);
    return point(eos, prepared[a], t, pressure);
}

void ThermalReplay::clear_empty_phase(size_t a)
{
    const double value = targets[a].value();
    const double bound = 32 * std::numeric_limits<double>::epsilon() * targets[a].magnitude + targets[a].error_bound();
    if (external_depletion[a] && std::abs(value) > bound)
        throw ThermalCaloricRangeError("Declared reservoir energy does not close the empty capillary "
                                       "donor at this carrier pressure.");
    require(std::abs(value) <= bound, "Empty staged phase has unallocated physical enthalpy/work.");
    if (value != 0)
    {
        require(last_caloric[a] > 0 && bound <= .25 * controls.physical_relative_tolerance * last_caloric[a],
            "Empty-phase cancellation is too ill-conditioned for requested caloric accuracy.");
        empty_roundoff[a].add(-value);
        targets[a].add(-value);
    }
    result.phases[a].moles = moles[a];
    result.phases[a].temperature = 0;
    result.phases[a].internal_energy = 0;
    result.phases[a].absolute_pressure = pressure;
    temperature_derivative[a] = 0;
    if (capillary[a].binding)
        target_derivative[a] = {}; // The empty family carries no caloric tangent into a later birth.
    points[a] = {};
}

std::pair<double, double> ThermalReplay::prepare_anchor()
{
    std::ranges::fill(temperature_resolution, 0.);
    double common_lower = 0, common_upper = std::numeric_limits<double>::infinity();
    size_t active = 0;
    for (size_t a = 0; a < np; ++a)
    {
        for (double n : moles[a])
            require(std::isfinite(n) && n >= 0, "Invalid staged thermal material stock.");
        occupied[a] = std::any_of(moles[a].begin(), moles[a].end(), [](double n) { return n > 0; });
        if (capillary[a].binding)
            capillary[a].prepare(moles[a]);
        if (frozen(a))
            require(
                moles[a] == plan.pre_moles[a], "An ordered conditioned stage changed a frozen sectional EQMOM stock.");
        if (occupied[a])
        {
            ++active;
            external_depletion[a] = false;
            const auto& b = final_templates[a].thermodynamics->bounds();
            if (frozen(a))
            {
                const auto& bounds = frozen_phases[a].bounds;
                if (pressure < bounds.minimum_pressure || pressure > bounds.maximum_pressure)
                    throw ThermalCaloricRangeError("Pressure is outside an occupied frozen phase's bounds.");
            }
            else
                require(capillary[a].binding || (pressure >= b.minimum_pressure && pressure <= b.maximum_pressure),
                    "Pressure is outside occupied anchor EOS bounds.");
            const auto [lo, hi] = temperature_bounds(a);
            common_lower = std::max(common_lower, lo);
            common_upper = std::min(common_upper, hi);
        }
        else
            clear_empty_phase(a);
    }
    require(active > 0, "A closed control volume has no occupied caloric phase.");
    return {common_lower, common_upper};
}

class ThermalReplay::CaloricInversion
{
public:
    CaloricInversion(ThermalReplay& replay, size_t selected);

    double solve(double lo, double hi);

private:
    bool includes(size_t phase) const;
    EnthalpySample evaluate(double temperature, size_t slot);
    void check_conditioning(const EnthalpySample& sample) const;
    double resolved_tolerance(const EnthalpySample& sample) const;
    double finish(const EnthalpySample& sample, double radius = 0.);
    double solve_capillary(double lo, double hi);
    double solve_regular(double lo, double hi);

    ThermalReplay& replay;
    const size_t selected;
    Acc target;
    bool includes_capillary = false;
    double seed = 0;
};

ThermalReplay::CaloricInversion::CaloricInversion(ThermalReplay& replay, size_t selected)
    : replay(replay), selected(selected)
{
    for (size_t a = 0; a < replay.np; ++a)
        if (includes(a))
        {
            target.append(replay.targets[a]);
            if (!replay.capillary_phase(a))
                prepare_stock(replay.prepared[a], replay.catalog, replay.moles[a]);
            else
                includes_capillary = true;
            if (seed <= 0)
                seed = replay.result.phases[a].temperature;
        }
}

bool ThermalReplay::CaloricInversion::includes(size_t a) const
{
    return replay.occupied[a] && (selected == replay.np || selected == a);
}

EnthalpySample ThermalReplay::CaloricInversion::evaluate(double t, size_t slot)
{
    Acc enthalpy;
    Acc slope, physical_scale;
    for (size_t a = 0; a < replay.np; ++a)
        if (includes(a))
        {
            auto& state = replay.trial_points[a][slot];
            state = replay.capillary_phase(a)
                        ? replay.sample_phase(a, t, replay.trial_capillary[a][slot])
                        : point(*replay.final_templates[a].thermodynamics, replay.prepared[a], t, replay.pressure);
            enthalpy.append(state.H);
            slope.add(state.Ht);
            physical_scale.add_product(t, std::abs(state.Ht));
        }
    Acc residual;
    residual.append(enthalpy);
    residual.append(target, -1);
    const auto roundoff = 32 * std::numeric_limits<double>::epsilon() * std::abs(enthalpy.value()) +
                          enthalpy.error_bound() + target.error_bound() + residual.error_bound();
    return EnthalpySample{t, slope.value(), physical_scale.value(), std::max(enthalpy.magnitude, target.magnitude),
        residual.value(), roundoff, slot};
}

void ThermalReplay::CaloricInversion::check_conditioning(const EnthalpySample& sample) const
{
    require(sample.roundoff <=
                .25 *
                    std::min(replay.controls.physical_relative_tolerance, replay.controls.caloric_relative_tolerance) *
                    sample.physical_scale,
        "Caloric reference/operands cannot resolve requested conditioned temperature accuracy.");
}

double ThermalReplay::CaloricInversion::resolved_tolerance(const EnthalpySample& sample) const
{
    const double scale = sample.physical_scale;
    return std::min(.5 * std::numeric_limits<double>::epsilon() * std::min(sample.operand_scale, scale),
        .0625 * std::min(replay.controls.physical_relative_tolerance, replay.controls.caloric_relative_tolerance) *
            scale);
}

double ThermalReplay::CaloricInversion::finish(const EnthalpySample& sample, double radius)
{
    check_conditioning(sample);
    const double resolved = replay.temperature_resolution.empty() ? 0. : narrow_bound(radius);
    for (size_t a = 0; a < replay.np; ++a)
        if (includes(a))
        {
            replay.points[a] = replay.trial_points[a][sample.slot];
            if (replay.capillary[a].binding)
                replay.capillary_points[a] = std::move(replay.trial_capillary[a][sample.slot]);
            if (!replay.temperature_resolution.empty())
                replay.temperature_resolution[a] = resolved;
        }
    return sample.temperature;
}

double ThermalReplay::CaloricInversion::solve_capillary(double lo, double hi)
{
    const auto solve = [&](double t, size_t slot) -> std::optional<EnthalpySample>
    {
        try
        {
            return evaluate(t, slot);
        }
        catch (const ThermalCaloricRangeError&)
        {
            return std::nullopt;
        }
    };
    seed = std::isfinite(seed) && seed > 0 ? std::clamp(seed, lo, hi) : std::midpoint(lo, hi);
    auto initial = solve(seed, 2);
    for (int i = 0; !initial && i <= 16 && lo < hi; ++i)
        if (const double t = std::lerp(lo, hi, i / 16.0); t != seed)
            initial = solve(t, 2);
    if (!initial)
        throw ThermalCaloricRangeError("No admissible QBMM caloric anchor in the declared T interval.");

    std::optional<EnthalpySample> low, high;
    const auto retain = [&](const EnthalpySample& sample)
    {
        auto& endpoint = sample.error < 0 ? low : high;
        if (sample.error < 0)
            lo = sample.temperature;
        else
            hi = sample.temperature;
        endpoint = sample;
    };
    const double initial_tolerance = resolved_tolerance(*initial);
    if (std::abs(initial->error) <= initial_tolerance)
        return finish(*initial, initial_tolerance / initial->slope);
    retain(*initial);
    bool tried_boundary = false;
    for (int iteration = 0; iteration < 360; ++iteration)
    {
        const auto& best = low && (!high || std::abs(low->error) <= std::abs(high->error)) ? *low : *high;
        double t = std::midpoint(lo, hi);
        if (iteration % 2 == 0)
        {
            const double next = best.temperature - (best.error / best.slope);
            if (next > lo && next < hi)
                t = next;
        }
        if ((!low || !high) && !tried_boundary && lo < hi && (iteration > 0 || !(t > lo && t < hi)))
        {
            t = low ? hi : lo;
            tried_boundary = true;
        }
        else if (!(t > lo && t < hi))
        {
            if (low && high)
                return finish(best, hi - lo);
            throw ThermalCaloricRangeError("QBMM enthalpy is outside the feasible temperature interval.");
        }
        size_t slot = 0;
        while ((low && low->slot == slot) || (high && high->slot == slot))
            ++slot;
        auto sample = solve(t, slot);
        if (!sample)
        {
            if (low && high)
                throw ThermalCaloricRangeError("QBMM caloric bracket crosses an infeasible temperature.");
            (low ? hi : lo) = t;
            tried_boundary = true;
            continue;
        }
        check_conditioning(*sample);
        const double tolerance = resolved_tolerance(*sample);
        if (std::abs(sample->error) <= tolerance)
            return finish(*sample, tolerance / sample->slope);
        retain(*sample);
    }
    throw ThermalCaloricRangeError("Bounded QBMM caloric temperature inversion did not converge.");
}

double ThermalReplay::CaloricInversion::solve_regular(double lo, double hi)
{
    auto lower = evaluate(lo, 0);
    auto upper = lo == hi ? lower : evaluate(hi, 1);
    if (lower.error > 0. || upper.error < 0.)
        throw ThermalCaloricRangeError("Conditioned phase enthalpy is outside supplied caloric validity bounds.");
    if (lower.error == 0)
        return finish(lower);
    if (upper.error == 0)
        return finish(upper);

    size_t trial_slot = 2;
    double trial = std::midpoint(lo, hi);
    for (int iteration = 0; iteration < 360; ++iteration)
    {
        if (!(trial > lo && trial < hi))
            return finish(trial == lo ? lower : upper, hi - lo); // Rounded midpoint of the final bracket.
        const auto sample = evaluate(trial, trial_slot);
        check_conditioning(sample);
        // Use the sensible caloric scale rather than the magnitude of a formation-energy reference.
        // A steep local tangent also needs an independent extensive energy residual bound.
        const auto tolerance = resolved_tolerance(sample);
        if (std::abs(sample.error) <= tolerance)
            return finish(sample, replay.temperature_resolution.empty() ? 0. : tolerance / sample.slope);
        if (sample.error < 0)
        {
            lo = trial;
            trial_slot = lower.slot;
            lower = sample;
        }
        else
        {
            hi = trial;
            trial_slot = upper.slot;
            upper = sample;
        }

        trial = std::midpoint(lo, hi);
        // Interleave Newton and bisection so even an unfavorable derivative cannot stall the bracket.
        const auto& base = std::abs(lower.error) <= std::abs(upper.error) ? lower : upper;
        if (iteration % 2 == 0 && std::isfinite(base.slope) && base.slope > 0)
        {
            double next = base.temperature - base.error / base.slope;
            // If Newton rounds back to its base, try the nearest interior point in that direction.
            if (next == base.temperature)
                next = std::nextafter(base.temperature, base.temperature == lo ? hi : lo);
            if (next > lo && next < hi)
                trial = next;
        }
    }
    throw std::runtime_error("Bounded conditioned enthalpy inversion did not converge.");
}

double ThermalReplay::CaloricInversion::solve(double lo, double hi)
{
    return includes_capillary ? solve_capillary(lo, hi) : solve_regular(lo, hi);
}

double ThermalReplay::invert(size_t selected, double lo, double hi)
{
    if (lo > hi)
        throw ThermalCaloricRangeError("Thermal anchors lack a common supplied temperature interval.");
    CaloricInversion inversion(*this, selected);
    return inversion.solve(lo, hi);
}

void ThermalReplay::recover_phase_energies(double common)
{
    Acc slope, thermal_rhs;
    for (size_t a = 0; a < np; ++a)
        if (occupied[a])
        {
            const auto [lo, hi] = temperature_bounds(a);
            const double t = mode == PhaseThermalMode::Equilibrium ? common : invert(a, lo, hi);
            last_caloric[a] = points[a].caloric;
            result.phases[a].moles = moles[a];
            result.phases[a].temperature = t;
            result.phases[a].absolute_pressure = pressure;
            result.phases[a].internal_energy = narrow(points[a].U);
            Acc phase_rhs = target_derivative[a];
            phase_rhs.add(-points[a].Hp);
            slope.add(points[a].Ht);
            thermal_rhs.append(phase_rhs);
            if (mode == PhaseThermalMode::SeparatePhaseTemperatures)
                temperature_derivative[a] = phase_rhs.value() / points[a].Ht;
        }
    if (mode == PhaseThermalMode::Equilibrium)
    {
        const auto common_derivative = thermal_rhs.value() / slope.value();
        for (size_t a = 0; a < np; ++a)
            if (occupied[a])
            {
                temperature_derivative[a] = common_derivative;
                Acc allocation;
                allocation.append(points[a].H);
                allocation.append(targets[a], -1);
                // Merge raw high/correction, not a prematurely collapsed allocation endpoint.
                sources[a].append(allocation);
                equilibrium[a].append(allocation);
                targets[a] = {};
                targets[a].append(points[a].H);
                target_derivative[a] = {};
                target_derivative[a].add_product(points[a].Ht, common_derivative);
                target_derivative[a].add(points[a].Hp);
            }
    }
}

void ThermalReplay::record_anchor()
{
    ThermalAnchorReceipt anchor;
    anchor.temperature.resize(np);
    anchor.enthalpy.resize(np);
    anchor.temperature_pressure_derivative.resize(np);
    for (size_t a = 0; a < np; ++a)
    {
        require(std::isfinite(temperature_derivative[a]), "Nonfinite full thermal pressure tangent.");
        anchor.temperature_pressure_derivative[a] = narrow(temperature_derivative[a]);
        anchor.temperature[a] = result.phases[a].temperature;
        anchor.enthalpy[a] = points[a].H.value();
    }
    result.anchors.push_back(std::move(anchor));
}

void ThermalReplay::recover()
{
    const auto [common_lower, common_upper] = prepare_anchor();
    const double common = mode == PhaseThermalMode::Equilibrium ? invert(np, common_lower, common_upper) : 0;
    recover_phase_energies(common);
    record_anchor();
}
} // namespace SimpleFluid::Reacting::conditioned_thermal_detail
