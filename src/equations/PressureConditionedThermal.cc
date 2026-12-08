/** Pressure-conditioned local interphase thermal recovery and conservative receipts. */
#include "MoM/QbmmCapillaryThermodynamics.hh"
#include "MoM/details/EqmomCaloricRangeError.hh"
#include "equations/details/PressureConditionedThermalResolution.hh"
#include "materials/details/ThermalArithmetic.hh"
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <numeric>
#include <string_view>

namespace SimpleFluid::Reacting
{
namespace
{
void require(bool valid, const char* message)
{
    if (!valid)
        throw std::invalid_argument(message);
}
using Acc = thermal_arithmetic::Sum;
namespace binary64 = SimpleFluid::detail::binary64;

double narrow(double value)
{
    require(std::isfinite(value), "Thermal quantity is not representable.");
    return value;
}

double narrow_bound(double value)
{
    require(std::isfinite(value) && value >= 0, "Invalid numerical thermal error bound.");
    const double upper = value == 0. ? 0. : std::nextafter(value, std::numeric_limits<double>::infinity());
    require(std::isfinite(upper), "Thermal error bound is not representable.");
    return upper;
}
void valid_bounds(const ThermodynamicBounds& b)
{
    require(std::isfinite(b.minimum_temperature) && std::isfinite(b.maximum_temperature) &&
                std::isfinite(b.minimum_pressure) && std::isfinite(b.maximum_pressure) && b.minimum_temperature > 0 &&
                b.minimum_temperature < b.maximum_temperature && b.minimum_pressure > 0 &&
                b.minimum_pressure < b.maximum_pressure,
        "Invalid supplied thermal law bounds.");
}
struct PreparedStock
{
    std::vector<double> x;
    Acc mass;
};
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
struct Point
{
    Acc H, V;
    double Ht = 0., Hp = 0., Vt = 0., Vp = 0., U = 0., caloric = 0., viscosity = 0.;
};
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
using ScalarSum = SimpleFluid::detail::CompensatedSum<double>;

const FrozenCapillaryFamily* capillary_family(const FrozenInterphasePlan& plan, size_t phase)
{
    if (!plan.capillary)
        return nullptr;
    const auto& entry = plan.capillary->families.at(phase);
    return entry && entry->law && !entry->law->identically_zero ? &*entry : nullptr;
}

void validate_capillary_layout(const FrozenInterphasePlan& plan, std::span<const PhaseThermalState> phases)
{
    if (!plan.capillary)
        return;
    require(plan.capillary->families.size() == phases.size(), "Frozen capillary family layout differs.");
    for (size_t a = 0; a < phases.size(); ++a)
        if (const auto& family = plan.capillary->families[a])
            require(family->schema && family->law && phases[a].thermodynamics->kind() == EOSKind::Gas &&
                        family->schema->catalog().fingerprint() == phases[a].thermodynamics->catalog().fingerprint(),
                "Frozen capillary binding requires a gas EOS and the same species catalog.");
}

struct CapillaryAnchor
{
    const FrozenCapillaryFamily* binding = nullptr;
    double count = 0, molar_mass = 0;
    QbmmShapeState shape;
    std::vector<double> fractions;
    QbmmQuadrature atoms;
    std::array<QbmmCapillaryBranchOptions, 2> seeds;

    explicit CapillaryAnchor(const FrozenCapillaryFamily* family) : binding(family)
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

    void prepare(std::span<const double> moles)
    {
        const auto& schema = *binding->schema;
        const QbmmCellView view{
            schema.population(), schema.catalog().fingerprint(), moles, count, shape, schema.fingerprint()};
        atoms = invert_qbmm_moments(qbmm_cell_moments(schema, view));
        require(atoms.valid(), "Frozen capillary anchor has unrealizable population moments.");
    }
};

struct CapillarySample
{
    std::array<QbmmCapillaryNodeState, 2> nodes;
};

QbmmCapillaryNodeState capillary_node(const CapillaryAnchor& anchor, const MixtureThermodynamics& eos,
    const QbmmAtom& atom, double temperature, double pressure, QbmmCapillaryBranchOptions seed = {})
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

const PartialMolarEnthalpyLaw& partial_enthalpy_law(
    const FrozenInterphasePlan& plan, size_t phase, double temperature, double pressure)
{
    const auto& law = plan.configuration->phase_enthalpy[phase];
    require(law != nullptr, "Active capillary material atom requires an intrinsic partial-h law.");
    if (temperature < law->bounds.minimum_temperature || temperature > law->bounds.maximum_temperature ||
        pressure < law->bounds.minimum_pressure || pressure > law->bounds.maximum_pressure)
        throw ThermalCaloricRangeError("Occupied material anchor lies outside supplied partial-h law domain.");
    return *law;
}

PartialMolarEnthalpyPoint capillary_partial_enthalpy(const FrozenInterphasePlan& plan, size_t phase,
    const CapillaryAnchor& anchor, const QbmmCapillaryNodeState& node, double temperature,
    ThermalEvaluationControls controls)
{
    const double pressure = node.absolute_pressure_pa;
    const auto h =
        partial_enthalpy_law(plan, phase, temperature, pressure).evaluate(temperature, pressure, anchor.fractions);
    require(h.value.size() == anchor.fractions.size() && h.temperature.size() == h.value.size() &&
                h.pressure.size() == h.value.size(),
        "Supplied capillary partial-h species/derivative layout differs.");
    ScalarSum euler, slope, partial;
    for (size_t s = 0; s < h.value.size(); ++s)
    {
        require(std::isfinite(h.value[s]) && std::isfinite(h.temperature[s]) && std::isfinite(h.pressure[s]),
            "Nonfinite supplied capillary partial enthalpy or derivative.");
        const double x = anchor.fractions[s];
        euler += x * h.value[s];
        slope += x * h.temperature[s];
        partial += x * h.pressure[s];
    }
    const auto& eos = node.point;
    const double M = anchor.molar_mass, v = M / eos.density;
    const double hT =
        std::fma(-pressure * v, eos.density_temperature / eos.density, M * eos.internal_energy_temperature);
    const double hp =
        std::fma(-pressure * v, eos.density_pressure / eos.density, std::fma(M, eos.internal_energy_pressure, v));
    const auto check = [&](double actual, double expected, double scale)
    {
        const double rounding =
            64 * std::numeric_limits<double>::epsilon() * std::max(std::abs(expected), std::abs(actual));
        require(std::isfinite(expected) && std::isfinite(actual) && std::isfinite(scale) &&
                    rounding <= .25 * controls.physical_relative_tolerance * scale,
            "Capillary partial-h Euler identity cannot resolve the requested accuracy.");
        require(std::abs(actual - expected) <= controls.physical_relative_tolerance * scale + rounding,
            "Supplied capillary partial-h violates the intrinsic enthalpy or derivative Euler identity.");
    };
    check(euler.value(), M * eos.enthalpy, std::abs((temperature * M) * eos.internal_energy_temperature));
    check(slope.value(), hT, std::abs(hT));
    check(partial.value(), hp, std::max(std::abs(hp), v));
    return h;
}

MaterialThermalReceipt::NodeEnthalpy node_receipt(size_t atom, size_t species, const QbmmCapillaryNodeState& node,
    const PartialMolarEnthalpyPoint& h, double temperature_tangent)
{
    const double tangent = std::fma(node.dp_a_dT, temperature_tangent, node.dp_a_dp_l);
    return {atom, node.absolute_pressure_pa, tangent, h.value[species], h.temperature[species], h.pressure[species],
        node.dp_a_dp_l, node.dp_a_dT,
        std::fma(h.temperature[species], temperature_tangent, h.pressure[species] * tangent)};
}
void endpoint_matches(double applied, double raw)
{
    Acc residual;
    residual.add(applied);
    residual.add(-raw);
    const auto bound = 64 * std::numeric_limits<double>::epsilon() * (std::abs(applied) + std::abs(raw));
    require(applied >= 0 && raw >= 0 && (applied == 0) == (raw == 0) && std::abs(residual.value()) <= bound,
        "Applied thermal material endpoint differs from frozen finite events.");
}
/** Persistent predecessor stock for every configured material stage. Rounded
 * phase/EOS views never seed a later donor reservation.
 */
struct MaterialPackets
{
    std::span<const std::vector<double>> paired_amounts;
    std::span<const FrozenMaterialSourceTail::ReservoirExchange> reservoirs;
};

struct CapillaryMaterialPacket
{
    size_t phase;
    const QbmmEventReceipt* event;
    size_t transfer;
};

using CapillaryPacketSlots = std::vector<std::vector<std::optional<CapillaryMaterialPacket>>>;

CapillaryPacketSlots prepare_capillary_packets(const FrozenCapillaryStep& step, const ConfiguredInterphaseStage* stage,
    MaterialPackets packets, const SpeciesCatalog& catalog, std::span<const CapillaryAnchor> anchors)
{
    CapillaryPacketSlots bindings;
    for (const auto& amounts : packets.paired_amounts)
        bindings.emplace_back(amounts.size());
    std::vector<bool> included(anchors.size()), reservoirs(packets.reservoirs.size());
    for (const auto& endpoint : step.endpoints)
    {
        require(endpoint.phase < anchors.size() && anchors[endpoint.phase].binding && !included[endpoint.phase],
            "Frozen capillary step needs unique bound family endpoints.");
        included[endpoint.phase] = true;
        const auto& anchor = anchors[endpoint.phase];
        const auto& schema = *anchor.binding->schema;
        std::array<ScalarSum, 2> reserved_count;
        for (const auto& event : endpoint.events)
        {
            require(event.population == schema.population() && event.family_fingerprint == schema.fingerprint() &&
                        event.catalog_fingerprint == catalog.fingerprint(),
                "Frozen capillary event does not belong to this family anchor.");
            for (const auto& donor : event.donors)
            {
                require(donor.index < anchor.atoms.active_atoms && donor.atom.count > 0 &&
                            donor.atom.mass_over_scale == anchor.atoms.atoms[donor.index].mass_over_scale,
                    "Frozen capillary donor does not address its exact predecessor atom.");
                reserved_count[donor.index] += donor.atom.count;
            }
            for (const auto& record : event.transfers)
            {
                const auto& transfer = record.transfer;
                require(transfer.moles.size() == catalog.species().size(), "Frozen capillary packet catalog differs.");
                if (const auto* external = std::get_if<QbmmReservoirExchange>(&transfer.counterpart))
                {
                    size_t r = 0;
                    for (; r < packets.reservoirs.size(); ++r)
                    {
                        const auto& stock = packets.reservoirs[r];
                        if (!reservoirs[r] && stock.phase == endpoint.phase && stock.energy == external->energy_j &&
                            std::ranges::equal(stock.signed_moles, transfer.moles,
                                [&](double a, double b) { return a == (record.into_family ? b : -b); }))
                            break;
                    }
                    require(
                        r < reservoirs.size(), "Frozen capillary reservoir has no matching material/energy packet.");
                    reservoirs[r] = true;
                }
            }
        }
        for (size_t i = 0; i < anchor.atoms.active_atoms; ++i)
            require(reserved_count[i].value() <= anchor.atoms.atoms[i].count,
                "Frozen capillary events exceed the original atom count.");
    }
    for (const auto& allocation : step.allocations)
    {
        require(stage && allocation.slot < bindings.size() && allocation.packet < bindings[allocation.slot].size() &&
                    allocation.endpoint < step.endpoints.size(),
            "Frozen capillary allocation has invalid packet or endpoint indices.");
        const auto& endpoint = step.endpoints[allocation.endpoint];
        require(allocation.event < endpoint.events.size(), "Frozen capillary allocation has an invalid event index.");
        const auto& event = endpoint.events[allocation.event];
        require(
            allocation.transfer < event.transfers.size(), "Frozen capillary allocation has an invalid transfer index.");
        const auto& transfer = event.transfers[allocation.transfer];
        const auto& slot = stage->material[allocation.slot];
        const auto species = catalog.index(slot.species);
        const auto amount = packets.paired_amounts[allocation.slot][allocation.packet];
        auto& binding = bindings[allocation.slot][allocation.packet];
        require(!binding && std::holds_alternative<QbmmPhaseExchange>(transfer.transfer.counterpart) && amount > 0 &&
                    amount == transfer.transfer.moles[species] &&
                    endpoint.phase == (transfer.into_family ? slot.recipient : slot.donor) &&
                    !anchors[transfer.into_family ? slot.donor : slot.recipient].binding,
            "Frozen capillary allocation does not bind the original paired packet to one family anchor.");
        binding.emplace(CapillaryMaterialPacket{endpoint.phase, &event, allocation.transfer});
    }
    for (const auto& endpoint : step.endpoints)
        for (const auto& event : endpoint.events)
            for (size_t t = 0; t < event.transfers.size(); ++t)
            {
                const auto& transfer = event.transfers[t];
                if (!std::holds_alternative<QbmmPhaseExchange>(transfer.transfer.counterpart))
                    continue;
                const auto n = std::ranges::count_if(transfer.transfer.moles, [](double moles) { return moles > 0; });
                std::vector<bool> species_seen(transfer.transfer.moles.size());
                for (size_t i = 0; i < bindings.size(); ++i)
                    for (const auto& packet : bindings[i])
                        if (packet && packet->event == &event && packet->transfer == t)
                        {
                            const auto s = catalog.index(stage->material[i].species);
                            require(
                                !species_seen[s], "Frozen capillary transfer has duplicate species packet bindings.");
                            species_seen[s] = true;
                        }
                require(std::ranges::count(species_seen, true) == n,
                    "Frozen capillary transfer lacks a paired packet for every positive species allocation.");
            }
    for (size_t r = 0; r < reservoirs.size(); ++r)
        require(!anchors[packets.reservoirs[r].phase].binding || reservoirs[r],
            "Capillary reservoir packet is missing its frozen event binding.");
    return bindings;
}

template<class Tail> MaterialPackets material_packets(const Tail& tail)
{
    return {tail.paired_amounts, tail.reservoirs};
}

class ThermalMaterialStocks
{
    using Sum = Acc;
    const SpeciesCatalog& catalog;
    std::vector<std::vector<Sum>> amounts;

    static void add(Sum& stock, double value)
    {
        require(std::isfinite(value), "Nonfinite raw thermal operand.");
        stock.add(value);
        require(std::isfinite(stock.value()), "Raw thermal accumulator overflow.");
    }

public:
    ThermalMaterialStocks(const SpeciesCatalog& schema, const FrozenInterphasePlan& plan)
        : catalog(schema), amounts(plan.pre_moles.size())
    {
        const auto& before = plan.pre_moles;
        const auto& raw = plan.raw_pre_moles;
        require(raw.empty() || raw.size() == before.size(), "Raw thermal predecessor phase layout differs.");
        for (size_t p = 0; p < before.size(); ++p)
        {
            require(before[p].size() == catalog.species().size(), "Material donor species layout differs.");
            require(
                raw.empty() || raw[p].size() == before[p].size(), "Raw thermal predecessor species layout differs.");
            amounts[p].resize(before[p].size());
            for (size_t s = 0; s < before[p].size(); ++s)
            {
                require(std::isfinite(before[p][s]) && before[p][s] >= 0, "Invalid material predecessor stock.");
                if (raw.empty())
                    add(amounts[p][s], before[p][s]);
                else
                {
                    amounts[p][s].add_storage(raw[p][s][0]);
                    amounts[p][s].add_storage(raw[p][s][1]);
                    const auto value = amounts[p][s].value();
                    require(value >= 0 && narrow(value) == before[p][s],
                        "Raw thermal predecessor does not project to its actual represented phase.");
                }
            }
        }
    }

    std::vector<std::vector<double>> project() const
    {
        std::vector<std::vector<double>> result(amounts.size());
        for (size_t p = 0; p < amounts.size(); ++p)
        {
            result[p].resize(amounts[p].size());
            for (size_t s = 0; s < amounts[p].size(); ++s)
            {
                result[p][s] = narrow(amounts[p][s].value());
                require(result[p][s] >= amounts[p][s].lost, "Negative or unresolved interphase material endpoint.");
            }
        }
        return result;
    }

    std::vector<std::vector<double>> apply(
        const ConfiguredInterphaseStage* stage, std::span<const double> events, std::optional<MaterialPackets> packets)
    {
        require(stage ? stage->kind == InterphaseStageKind::Material && stage->material.size() == events.size()
                      : events.empty(),
            "Material stage layout differs.");
        auto margins = amounts;
        auto next = amounts;
        const auto apply_pair = [&](const MaterialTransferSlot& slot, double amount)
        {
            require(std::isfinite(amount) && amount >= 0, "Material event amount must be finite nonnegative mol.");
            const auto s = catalog.index(slot.species);
            add(margins.at(slot.donor).at(s), -amount);
            add(next.at(slot.donor).at(s), -amount);
            add(next.at(slot.recipient).at(s), amount);
        };
        for (size_t i = 0; i < events.size(); ++i)
        {
            const auto& slot = stage->material[i];
            if (!packets)
                apply_pair(slot, events[i]);
            else
            {
                Acc total;
                require(i < packets->paired_amounts.size(), "Raw paired material slot layout differs.");
                for (double amount : packets->paired_amounts[i])
                {
                    apply_pair(slot, amount);
                    total.add(amount);
                }
                require(narrow(total.value()) == events[i], "Raw final material does not project to its slot amount.");
            }
        }
        if (packets)
            for (const auto& exchange : packets->reservoirs)
            {
                require(exchange.phase < amounts.size() && exchange.signed_moles.size() == catalog.species().size() &&
                            std::isfinite(exchange.energy),
                    "Invalid frozen final reservoir layout or energy.");
                for (size_t s = 0; s < exchange.signed_moles.size(); ++s)
                {
                    const double amount = exchange.signed_moles[s];
                    if (amount < 0)
                        add(margins[exchange.phase][s], amount);
                    add(next[exchange.phase][s], amount);
                }
            }
        for (const auto& phase : margins)
            for (const auto& stock : phase)
                require(stock.value() >= stock.lost,
                    "Interphase gross outgoing events overdraw their actual predecessor donor.");
        amounts = std::move(next);
        return project();
    }
};

void validate_tail_layout(const FrozenInterphasePlan& plan)
{
    const auto& tail = plan.material_tail;
    const auto& substeps = tail.substeps;
    if (tail.paired_stage)
    {
        require(!plan.amounts.empty() && *tail.paired_stage == plan.amounts.size() - 1 &&
                    plan.configuration->stages.back().kind == InterphaseStageKind::Material &&
                    (substeps.empty() ? tail.paired_amounts.size() == plan.amounts.back().size()
                                      : tail.paired_amounts.empty()),
            "Raw paired material requires a matching configured final material stage.");
    }
    else
        require(tail.paired_amounts.empty(), "Raw paired material is missing a configured final material stage.");
    if (!substeps.empty())
    {
        require(tail.reservoirs.empty(), "Sequential and simultaneous final material packets cannot be mixed.");
        const auto slots = tail.paired_stage ? plan.amounts.back().size() : 0;
        for (const auto& step : substeps)
            require(step.paired_amounts.size() == slots, "Raw QBMM thermal substep slot layout differs.");
    }
}

void prepare_substep_amounts(FrozenInterphasePlan& plan)
{
    auto& tail = plan.material_tail;
    if (tail.substeps.empty())
        return;
    const auto slots = tail.paired_stage ? plan.amounts.back().size() : 0;
    std::vector<Acc> totals(slots);
    for (auto& step : tail.substeps)
    {
        step.amounts.resize(slots);
        for (size_t i = 0; i < slots; ++i)
        {
            Acc sum;
            for (double amount : step.paired_amounts[i])
            {
                sum.add(amount);
                totals[i].add(amount);
            }
            step.amounts[i] = narrow(sum.value());
        }
    }
    for (size_t i = 0; i < slots; ++i)
        require(narrow(totals[i].value()) == plan.amounts.back()[i],
            "Raw sequential material does not project to its integrated slot amount.");
}

const ConfiguredInterphaseStage* paired_substep_stage(const FrozenInterphasePlan& plan)
{
    return plan.material_tail.paired_stage ? &plan.configuration->stages.back() : nullptr;
}

size_t first_duplicate_stage(std::span<const ConfiguredInterphaseStage> stages)
{
    if (stages.size() <= 16)
    {
        for (size_t i = 1; i < stages.size(); ++i)
            for (size_t j = 0; j < i; ++j)
                if (stages[i].identity == stages[j].identity)
                    return i;
        return stages.size();
    }
    std::vector<std::pair<std::string_view, size_t>> ids;
    ids.reserve(stages.size());
    for (size_t i = 0; i < stages.size(); ++i)
        ids.emplace_back(stages[i].identity, i);
    std::sort(ids.begin(), ids.end());
    size_t duplicate = stages.size();
    for (size_t i = 1; i < ids.size(); ++i)
        if (ids[i].first == ids[i - 1].first)
            duplicate = std::min(duplicate, ids[i].second);
    return duplicate;
}
} // namespace
void validate_interphase_configuration(const InterphaseConfiguration& config, std::span<const PhaseThermalState> phases)
{
    require(!phases.empty() && !config.metadata.identity.empty() && config.metadata.revision > 0 &&
                config.phase_enthalpy.size() == phases.size(),
        "Invalid immutable interphase configuration.");
    require(phases.front().thermodynamics != nullptr, "Interphase configuration lacks an EOS.");
    const auto& catalog = phases.front().thermodynamics->catalog();
    require(config.metadata.schema_fingerprint == catalog.fingerprint(), "Interphase configuration schema differs.");
    for (size_t p = 0; p < phases.size(); ++p)
    {
        require(phases[p].thermodynamics && &phases[p].thermodynamics->catalog() == &catalog &&
                    phases[p].thermodynamics->energy_convention() == phases.front().thermodynamics->energy_convention(),
            "Interphase phases require one catalog and formation convention.");
        if (config.phase_enthalpy[p])
        {
            const auto& law = *config.phase_enthalpy[p];
            valid_bounds(law.bounds);
            require(!law.metadata.identity.empty() && law.metadata.revision > 0 &&
                        law.metadata.schema_fingerprint == catalog.fingerprint() && law.evaluate,
                "Invalid immutable partial-h law.");
        }
    }
    if (config.caloric_domain)
    {
        const auto& law = *config.caloric_domain;
        require(!law.metadata.identity.empty() && law.metadata.revision > 0 &&
                    law.metadata.schema_fingerprint == catalog.fingerprint() && law.evaluate,
            "Invalid whole-plan caloric domain provider metadata.");
    }
    const auto duplicate = first_duplicate_stage(config.stages);
    for (size_t i = 0; i < config.stages.size(); ++i)
    {
        const auto& stage = config.stages[i];
        require(!stage.identity.empty() && i != duplicate, "Interphase stage identities must be explicit and unique.");
        require(stage.kind == InterphaseStageKind::Heat || stage.kind == InterphaseStageKind::Material,
            "Unknown interphase stage kind.");
        if (stage.kind == InterphaseStageKind::Heat)
        {
            require(stage.material.empty() && !stage.heat.empty(), "Heat stage cannot alter material bindings.");
            for (const auto& slot : stage.heat)
                require(slot.first < phases.size() && slot.second < phases.size() && slot.first != slot.second,
                    "Invalid configured heat endpoints.");
        }
        else
        {
            require(stage.heat.empty() && !stage.material.empty(), "Material stage cannot alter heat bindings.");
            for (const auto& slot : stage.material)
            {
                (void) catalog.index(slot.species);
                require(slot.donor < phases.size() && slot.recipient < phases.size() && slot.donor != slot.recipient &&
                            config.phase_enthalpy[slot.donor],
                    "Material donor requires valid endpoints and a supplied partial-h law.");
            }
        }
    }
}
FrozenInterphasePlan compile_interphase_plan(std::shared_ptr<const InterphaseConfiguration> configuration,
    std::span<const PhaseThermalState> pre_phases, std::vector<std::vector<double>> amounts,
    std::vector<std::vector<long double>> raw_static_energy, std::vector<long double> raw_declared_energy)
{
    std::vector<std::vector<std::array<long double, 2>>> represented;
    represented.reserve(pre_phases.size());
    for (const auto& phase : pre_phases)
    {
        auto& parts = represented.emplace_back();
        for (double value : phase.moles)
            parts.push_back({value, 0});
    }
    return compile_interphase_plan(std::move(configuration), pre_phases, std::move(amounts),
        std::move(raw_static_energy), std::move(raw_declared_energy), represented);
}

FrozenInterphasePlan compile_interphase_plan(std::shared_ptr<const InterphaseConfiguration> configuration,
    std::span<const PhaseThermalState> pre_phases, std::vector<std::vector<double>> amounts,
    std::vector<std::vector<long double>> raw_static_energy, std::vector<long double> raw_declared_energy,
    std::span<const std::vector<std::array<long double, 2>>> predecessor_parts)
{
    return compile_interphase_plan(std::move(configuration), pre_phases, std::move(amounts),
        std::move(raw_static_energy), std::move(raw_declared_energy), predecessor_parts, {});
}

FrozenInterphasePlan compile_interphase_plan(std::shared_ptr<const InterphaseConfiguration> configuration,
    std::span<const PhaseThermalState> pre_phases, std::vector<std::vector<double>> amounts,
    std::vector<std::vector<long double>> raw_static_energy, std::vector<long double> raw_declared_energy,
    std::span<const std::vector<std::array<long double, 2>>> predecessor_parts, FrozenMaterialSourceTail material_tail)
{
    require(configuration != nullptr, "Missing immutable interphase configuration.");
    require(predecessor_parts.size() == pre_phases.size(), "Raw thermal predecessor requires every actual phase.");
    validate_interphase_configuration(*configuration, pre_phases);
    require(amounts.size() == configuration->stages.size() && raw_static_energy.size() == pre_phases.size(),
        "Interphase stage/energy layout differs.");
    FrozenInterphasePlan result;
    result.configuration = std::move(configuration);
    result.amounts = std::move(amounts);
    result.raw_static_energy = std::move(raw_static_energy);
    result.raw_declared_energy = std::move(raw_declared_energy);
    result.raw_pre_moles.assign(predecessor_parts.begin(), predecessor_parts.end());
    result.material_tail = std::move(material_tail);
    validate_tail_layout(result);
    prepare_substep_amounts(result);
    Acc allocated, declared;
    for (size_t p = 0; p < pre_phases.size(); ++p)
    {
        result.pre_moles.push_back(pre_phases[p].moles);
        for (auto e : result.raw_static_energy[p])
            allocated.add_storage(e);
    }
    for (auto e : result.raw_declared_energy)
        declared.add_storage(e);
    Acc mismatch;
    mismatch.append(allocated);
    mismatch.append(declared, -1);
    require(std::abs(mismatch.value()) <=
                64 * std::numeric_limits<double>::epsilon() * (allocated.magnitude + declared.magnitude),
        "Raw allocated static energy differs from its declared physical channels.");
    ThermalMaterialStocks stocks(pre_phases.front().thermodynamics->catalog(), result);
    result.final_moles = stocks.project();
    const auto& tail = result.material_tail;
    for (size_t j = 0; j < result.amounts.size(); ++j)
    {
        const auto& stage = result.configuration->stages[j];
        if (stage.kind == InterphaseStageKind::Material)
        {
            if (tail.paired_stage == j && !tail.substeps.empty())
                continue;
            result.final_moles = stocks.apply(&stage, result.amounts[j],
                tail.paired_stage == j ? std::optional{material_packets(tail)} : std::nullopt);
        }
        else
        {
            require(result.amounts[j].size() == stage.heat.size(), "Configured heat amount layout differs.");
            for (double q : result.amounts[j])
                require(std::isfinite(q), "Nonfinite supplied integrated interphase heat.");
        }
    }
    if (!tail.paired_stage && !tail.reservoirs.empty())
        result.final_moles = stocks.apply(nullptr, {}, material_packets(tail));
    for (const auto& step : tail.substeps)
        result.final_moles = stocks.apply(paired_substep_stage(result), step.amounts, material_packets(step));
    return result;
}

PressureConditionedThermalEvaluation conditioned_thermal_detail::evaluate_with_resolution(
    const FrozenInterphasePlan& plan, std::span<const PhaseThermalState> final_templates,
    std::span<const double> advected_energy, std::span<const double> advected_volumes, double pressure,
    PhaseThermalMode mode, ThermalEvaluationControls controls, std::span<double> temperature_resolution,
    std::span<const EqmomEquilibriumPhaseClosure> frozen_phases)
{
    require(plan.configuration != nullptr, "Missing frozen thermal plan.");
    validate_interphase_configuration(*plan.configuration, final_templates);
    const auto np = final_templates.size();
    require(temperature_resolution.empty() || temperature_resolution.size() == np,
        "Conditioned thermal resolution must follow the physical phase layout.");
    require(frozen_phases.empty() || frozen_phases.size() == np,
        "Conditioned frozen closures must follow the physical phase layout.");
    const auto& catalog = final_templates.front().thermodynamics->catalog();
    require(advected_energy.size() == np && advected_volumes.size() == np && plan.pre_moles.size() == np &&
                plan.final_moles.size() == np && plan.raw_static_energy.size() == np &&
                plan.amounts.size() == plan.configuration->stages.size(),
        "Conditioned thermal owned-cell phase layout differs.");
    validate_tail_layout(plan);
    validate_capillary_layout(plan, final_templates);
    require(mode == PhaseThermalMode::Equilibrium || mode == PhaseThermalMode::SeparatePhaseTemperatures,
        "Invalid thermal mode.");
    require(std::isfinite(pressure) && pressure > 0 && std::isfinite(controls.physical_relative_tolerance) &&
                controls.physical_relative_tolerance > 0 && std::isfinite(controls.caloric_relative_tolerance) &&
                controls.caloric_relative_tolerance > 0,
        "Invalid conditioned thermal pressure/accuracy controls.");
    PressureConditionedThermalEvaluation result;
    result.absolute_pressure = pressure;
    result.phases.assign(final_templates.begin(), final_templates.end());
    result.volumes.resize(np);
    result.applied_phase_energy.resize(np);
    result.raw_applied_phase_energy.resize(np);
    result.raw_material_enthalpy.resize(np);
    result.raw_conductive_heat.resize(np);
    result.raw_equilibrium_redistribution.resize(np);
    result.viscosities.resize(np);
    result.caloric_scales.resize(np);
    std::vector<Acc> sources(np), targets(np), material(np), heat(np), equilibrium(np), empty_roundoff(np);
    std::vector<Acc> target_derivative(np);
    std::vector<double> last_caloric(np), temperature_derivative(np);
    ThermalMaterialStocks stocks(catalog, plan);
    auto moles = stocks.project();
    std::vector<CapillaryAnchor> capillary;
    capillary.reserve(np);
    for (size_t a = 0; a < np; ++a)
        capillary.emplace_back(capillary_family(plan, a));
    const auto frozen = [&](size_t a) { return !frozen_phases.empty() && frozen_phases[a].evaluate; };
    const auto capillary_phase = [&](size_t a) { return capillary[a].binding || frozen(a); };
    const bool capillary_enabled =
        std::ranges::any_of(capillary, [](const auto& anchor) { return anchor.binding; }) ||
        std::ranges::any_of(frozen_phases, [](const auto& phase) { return bool(phase.evaluate); });
    for (size_t a = 0; a < np; ++a)
    {
        require(std::isfinite(advected_energy[a]) && std::isfinite(advected_volumes[a]) && advected_volumes[a] >= 0,
            "Invalid actual advected energy/work volume.");
        require(
            final_templates[a].moles.size() == plan.final_moles[a].size(), "Final thermal material layout differs.");
        for (size_t i = 0; i < plan.final_moles[a].size(); ++i)
            endpoint_matches(final_templates[a].moles[i], plan.final_moles[a][i]);
        if (frozen(a))
            require(!capillary[a].binding && plan.pre_moles[a] == plan.final_moles[a],
                "An ordered conditioned stage cannot replace a frozen sectional EQMOM population.");
        if (std::none_of(plan.pre_moles[a].begin(), plan.pre_moles[a].end(), [](double n) { return n > 0; }) &&
            advected_volumes[a] != 0)
            throw std::invalid_argument("Upstream depleted phase has unowned pressure-dependent volume work; a "
                                        "chemistry/face thermal trace is required.");
        targets[a].add(advected_energy[a]);
        targets[a].add_product(pressure, advected_volumes[a]);
        result.pressure_operands += binary64::product({pressure, advected_volumes[a]});
        for (auto value : plan.raw_static_energy[a])
            sources[a].add_storage(value);
        targets[a].append(sources[a]);
        target_derivative[a].add(advected_volumes[a]);
    }
    std::vector<PreparedStock> prepared(np);
    std::vector<Point> points(np);
    std::vector<std::array<Point, 3>> trial_points(np);
    std::vector<CapillarySample> capillary_points(capillary_enabled ? np : 0);
    std::vector<std::array<CapillarySample, 3>> trial_capillary(capillary_enabled ? np : 0);
    std::vector<int> occupied(np);
    std::vector<bool> external_depletion(np);
    const auto temperature_bounds = [&](size_t phase)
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
    };
    const auto sample_phase = [&](size_t a, double t, CapillarySample& sample)
    {
        const auto& eos = *final_templates[a].thermodynamics;
        if (frozen(a))
            return frozen_family_point(frozen_phases[a], t, pressure);
        if (capillary[a].binding)
            return capillary_point(capillary[a], eos, t, pressure, sample);
        return point(eos, prepared[a], t, pressure);
    };
    auto recover = [&]()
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
                require(moles[a] == plan.pre_moles[a],
                    "An ordered conditioned stage changed a frozen sectional EQMOM stock.");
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
            {
                const double value = targets[a].value();
                const double bound =
                    32 * std::numeric_limits<double>::epsilon() * targets[a].magnitude + targets[a].error_bound();
                if (external_depletion[a] && std::abs(value) > bound)
                    throw ThermalCaloricRangeError("Declared reservoir energy does not close the empty capillary "
                                                   "donor at this carrier pressure.");
                require(std::abs(value) <= bound, "Empty staged phase has unallocated physical enthalpy/work.");
                if (value != 0)
                {
                    require(
                        last_caloric[a] > 0 && bound <= .25 * controls.physical_relative_tolerance * last_caloric[a],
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
        }
        require(active > 0, "A closed control volume has no occupied caloric phase.");
        const auto invert = [&](size_t selected, double lo, double hi)
        {
            if (lo > hi)
                throw ThermalCaloricRangeError("Thermal anchors lack a common supplied temperature interval.");
            const auto includes = [&](size_t a) { return occupied[a] && (selected == np || selected == a); };
            Acc target;
            bool includes_capillary = false;
            double seed = 0;
            for (size_t a = 0; a < np; ++a)
                if (includes(a))
                {
                    target.append(targets[a]);
                    if (!capillary_phase(a))
                        prepare_stock(prepared[a], catalog, moles[a]);
                    else
                        includes_capillary = true;
                    if (seed <= 0)
                        seed = result.phases[a].temperature;
                }
            const auto evaluate = [&](double t, size_t slot)
            {
                Acc enthalpy;
                Acc slope, physical_scale;
                for (size_t a = 0; a < np; ++a)
                    if (includes(a))
                    {
                        auto& state = trial_points[a][slot];
                        state = capillary_phase(a)
                                    ? sample_phase(a, t, trial_capillary[a][slot])
                                    : point(*final_templates[a].thermodynamics, prepared[a], t, pressure);
                        enthalpy.append(state.H);
                        slope.add(state.Ht);
                        physical_scale.add_product(t, std::abs(state.Ht));
                    }
                Acc residual;
                residual.append(enthalpy);
                residual.append(target, -1);
                const auto roundoff = 32 * std::numeric_limits<double>::epsilon() * std::abs(enthalpy.value()) +
                                      enthalpy.error_bound() + target.error_bound() + residual.error_bound();
                return EnthalpySample{t, slope.value(), physical_scale.value(),
                    std::max(enthalpy.magnitude, target.magnitude), residual.value(), roundoff, slot};
            };
            const auto check_conditioning = [&](const EnthalpySample& sample)
            {
                require(sample.roundoff <=
                            .25 * std::min(controls.physical_relative_tolerance, controls.caloric_relative_tolerance) *
                                sample.physical_scale,
                    "Caloric reference/operands cannot resolve requested conditioned temperature accuracy.");
            };
            const auto finish = [&](const EnthalpySample& sample, double radius = 0.)
            {
                check_conditioning(sample);
                const double resolved = temperature_resolution.empty() ? 0. : narrow_bound(radius);
                for (size_t a = 0; a < np; ++a)
                    if (includes(a))
                    {
                        points[a] = trial_points[a][sample.slot];
                        if (capillary[a].binding)
                            capillary_points[a] = std::move(trial_capillary[a][sample.slot]);
                        if (!temperature_resolution.empty())
                            temperature_resolution[a] = resolved;
                    }
                return sample.temperature;
            };
            if (includes_capillary)
            {
                const auto resolved_tolerance = [&](const EnthalpySample& sample)
                {
                    const double scale = sample.physical_scale;
                    return std::min(.5 * std::numeric_limits<double>::epsilon() * std::min(sample.operand_scale, scale),
                        .0625 * std::min(controls.physical_relative_tolerance, controls.caloric_relative_tolerance) *
                            scale);
                };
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
            auto lower = evaluate(lo, 0);
            auto upper = lo == hi ? lower : evaluate(hi, 1);
            if (lower.error > 0. || upper.error < 0.)
                throw ThermalCaloricRangeError(
                    "Conditioned phase enthalpy is outside supplied caloric validity bounds.");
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
                const auto tolerance = std::min(
                    .5 * std::numeric_limits<double>::epsilon() * std::min(sample.operand_scale, sample.physical_scale),
                    .0625 * std::min(controls.physical_relative_tolerance, controls.caloric_relative_tolerance) *
                        sample.physical_scale);
                if (std::abs(sample.error) <= tolerance)
                    return finish(sample, temperature_resolution.empty() ? 0. : tolerance / sample.slope);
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
        };
        const double common = mode == PhaseThermalMode::Equilibrium ? invert(np, common_lower, common_upper) : 0;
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
    };
    recover();
    const auto& material_tail = plan.material_tail;
    const auto detached_capillary_step = [&](const FrozenCapillaryStep& step)
    { return step.stage == plan.amounts.size() && !step.substep; };
    const bool detached_tail =
        !material_tail.paired_stage &&
        (!material_tail.reservoirs.empty() ||
            (plan.capillary && std::ranges::any_of(plan.capillary->steps, detached_capillary_step)));
    const auto add_reservoir_energy = [&](std::span<const FrozenMaterialSourceTail::ReservoirExchange> reservoirs)
    {
        for (const auto& exchange : reservoirs)
        {
            sources[exchange.phase].add(exchange.energy);
            targets[exchange.phase].add(exchange.energy);
        }
    };
    const auto project_final_moles = [&]
    {
        // Use the exact applied source-packet projection after independently checking its raw endpoint.
        for (size_t a = 0; a < np; ++a)
            moles[a] = final_templates[a].moles;
    };
    struct ProductAudit
    {
        size_t phase, atom, species;
        std::optional<size_t> receipt;
        const QbmmAtom* product;
    };
    std::vector<ProductAudit> products;
    const auto audit_products = [&]
    {
        std::ranges::sort(products, std::less<const QbmmAtom*>{}, &ProductAudit::product);
        const QbmmAtom* cached = nullptr;
        QbmmCapillaryNodeState node;
        std::optional<PartialMolarEnthalpyPoint> h;
        for (const auto& audit : products)
        {
            const auto a = audit.phase;
            const double t = result.phases[a].temperature;
            if (audit.product != cached)
            {
                // This atom was constructed before endpoint compression. Its pressure need not equal either
                // recovered endpoint node pressure.
                node = capillary_node(capillary[a], *final_templates[a].thermodynamics, *audit.product, t, pressure);
                h.reset();
                cached = audit.product;
            }
            if (audit.receipt)
            {
                if (!h)
                    h = capillary_partial_enthalpy(plan, a, capillary[a], node, t, controls);
                result.material_events[*audit.receipt].product_node =
                    node_receipt(audit.atom, audit.species, node, *h, narrow(temperature_derivative[a]));
            }
        }
        products.clear();
    };
    size_t next_capillary_step = 0;
    std::vector<Acc> capillary_redistribution(plan.capillary ? np : 0);
    const auto apply_material = [&](size_t j, const ConfiguredInterphaseStage* stage, std::span<const double> amounts,
                                    std::optional<MaterialPackets> packets, std::optional<size_t> substep)
    {
        const auto after = stocks.apply(stage, amounts, packets);
        const FrozenCapillaryStep* capillary_step = nullptr;
        CapillaryPacketSlots bindings;
        if (plan.capillary && next_capillary_step < plan.capillary->steps.size())
        {
            const auto& candidate = plan.capillary->steps[next_capillary_step];
            if (candidate.stage == j && candidate.substep == substep)
            {
                require(packets.has_value(), "Capillary material replay needs the original material packets.");
                capillary_step = &candidate;
                ++next_capillary_step;
                bindings = prepare_capillary_packets(candidate, stage, *packets, catalog, capillary);
            }
        }
        if (packets && !capillary_step)
            for (const auto& exchange : packets->reservoirs)
                require(!capillary[exchange.phase].binding, "Capillary reservoir exchange has no frozen family step.");
        std::vector<PartialMolarEnthalpyPoint> properties(np);
        std::vector<int> evaluated(np, 0);
        std::vector<std::array<std::optional<PartialMolarEnthalpyPoint>, 2>> intrinsic(capillary_step ? np : 0);
        const auto add_transfer = [&](size_t donor, size_t recipient, const Acc& energy)
        {
            targets[donor].append(energy, -1.);
            targets[recipient].append(energy);
            sources[donor].append(energy, -1.);
            sources[recipient].append(energy);
            material[donor].append(energy, -1.);
            material[recipient].append(energy);
        };
        for (size_t i = 0; i < amounts.size(); ++i)
        {
            if (amounts[i] == 0)
                continue;
            const auto& slot = stage->material[i];
            const auto a = slot.donor;
            const bool capillary_packet = capillary[a].binding || capillary[slot.recipient].binding;
            if (capillary_packet)
                require(capillary_step, "Capillary material transfer has no frozen node allocation.");
            if (!capillary[a].binding && !evaluated[a])
            {
                require(occupied[a], "Material donor has no actual anchor stock.");
                const auto& law = *plan.configuration->phase_enthalpy[a];
                const auto t = result.phases[a].temperature;
                if (t < law.bounds.minimum_temperature || t > law.bounds.maximum_temperature ||
                    pressure < law.bounds.minimum_pressure || pressure > law.bounds.maximum_pressure)
                    throw ThermalCaloricRangeError("Occupied donor anchor lies outside supplied partial-h law domain.");
                properties[a] = law.evaluate(t, pressure, prepared[a].x);
                const auto& h = properties[a];
                require(h.value.size() == catalog.species().size() && h.temperature.size() == h.value.size() &&
                            h.pressure.size() == h.value.size(),
                    "Supplied partial-h species/derivative layout differs.");
                Acc euler, temperature, pressure_partial;
                for (size_t k = 0; k < h.value.size(); ++k)
                {
                    require(
                        std::isfinite(h.value[k]) && std::isfinite(h.temperature[k]) && std::isfinite(h.pressure[k]),
                        "Nonfinite supplied partial enthalpy or derivative.");
                    euler.add_product(moles[a][k], h.value[k]);
                    temperature.add_product(moles[a][k], h.temperature[k]);
                    pressure_partial.add_product(moles[a][k], h.pressure[k]);
                }
                const auto compatible = [&](const Acc& sum, double expected, double physical)
                {
                    Acc residual;
                    residual.append(sum);
                    residual.add(-expected);
                    const auto roundoff = 64 * std::numeric_limits<double>::epsilon() *
                                              std::max(std::abs(expected), std::abs(sum.value())) +
                                          residual.error_bound();
                    require(roundoff <= .25 * controls.physical_relative_tolerance * physical,
                        "Partial-h consistency is too poorly conditioned for requested caloric accuracy.");
                    require(std::abs(residual.value()) <= controls.physical_relative_tolerance * physical + roundoff,
                        "Supplied partial-h violates full donor Euler or temperature/pressure derivative "
                        "identity.");
                };
                compatible(euler, points[a].H.value(), points[a].caloric);
                compatible(temperature, points[a].Ht, points[a].Ht);
                // A genuinely zero pressure derivative must be zero within its independent operand roundoff.
                compatible(
                    pressure_partial, points[a].Hp, std::max(std::abs(points[a].Hp), std::abs(points[a].V.value())));
                evaluated[a] = 1;
            }
            const auto species = catalog.index(slot.species);
            const auto& h = properties[a];
            if (capillary_packet)
            {
                for (size_t k = 0; k < bindings[i].size(); ++k)
                {
                    const double amount = packets->paired_amounts[i][k];
                    if (amount == 0)
                        continue;
                    const auto& binding = bindings[i][k];
                    require(
                        binding.has_value(), "A positive capillary material packet lacks a frozen node allocation.");
                    const auto& event = *binding->event;
                    const double t = result.phases[a].temperature, t_prime = narrow(temperature_derivative[a]);
                    MaterialThermalReceipt receipt;
                    receipt.stage = j;
                    receipt.slot = i;
                    receipt.substep = substep;
                    receipt.packet = k;
                    receipt.donor_temperature_pressure = t_prime;
                    double h_prime;
                    if (capillary[a].binding)
                    {
                        require(
                            (event.kind == QbmmEventKind::Shrinkage || event.kind == QbmmEventKind::Disappearance) &&
                                event.donors.size() == 1,
                            "An outgoing capillary material packet requires a single shrinkage/disappearance donor.");
                        const auto atom = event.donors.front().index;
                        const auto& node = capillary_points[a].nodes[atom];
                        auto& property = intrinsic[a][atom];
                        if (!property)
                            property = capillary_partial_enthalpy(plan, a, capillary[a], node, t, controls);
                        const auto donor = node_receipt(atom, species, node, *property, t_prime);
                        receipt.donor_node = donor;
                        receipt.molar_enthalpy = donor.molar_enthalpy;
                        receipt.enthalpy_temperature = donor.enthalpy_temperature;
                        receipt.enthalpy_pressure = donor.enthalpy_pressure;
                        h_prime = donor.molar_enthalpy_carrier_derivative;
                    }
                    else
                    {
                        require((event.kind == QbmmEventKind::Birth || event.kind == QbmmEventKind::Growth) &&
                                    binding->transfer < event.products.size(),
                            "An incoming capillary material packet requires its original birth/growth product.");
                        receipt.molar_enthalpy = h.value[species];
                        receipt.enthalpy_temperature = h.temperature[species];
                        receipt.enthalpy_pressure = h.pressure[species];
                        h_prime = std::fma(h.temperature[species], t_prime, h.pressure[species]);
                        products.push_back({binding->phase, binding->transfer, species, result.material_events.size(),
                            &event.products[binding->transfer]});
                    }
                    Acc energy, tangent;
                    energy.add_product(amount, receipt.molar_enthalpy);
                    tangent.add_product(amount, h_prime);
                    add_transfer(a, slot.recipient, energy);
                    target_derivative[a].append(tangent, -1.);
                    target_derivative[slot.recipient].append(tangent);
                    receipt.carried_energy = energy.value();
                    receipt.carried_energy_pressure_derivative = tangent.value();
                    result.material_events.push_back(std::move(receipt));
                }
                continue;
            }
            Acc slot_energy, slot_tangent;
            const auto transfer = [&](double amount)
            {
                Acc energy, tangent;
                energy.add_product(amount, h.value[species]);
                tangent.add_product(h.temperature[species], temperature_derivative[a]);
                tangent.add(h.pressure[species]);
                add_transfer(a, slot.recipient, energy);
                slot_energy.append(energy);
                slot_tangent.add_scaled(tangent, amount);
            };
            if (packets)
                for (double amount : packets->paired_amounts[i])
                    transfer(amount);
            else
                transfer(amounts[i]);
            target_derivative[a].append(slot_tangent, -1.);
            target_derivative[slot.recipient].append(slot_tangent);
            result.material_events.push_back({j, i, h.value[species], h.temperature[species], h.pressure[species],
                narrow(temperature_derivative[a]), slot_energy.value(), slot_tangent.value(), substep, {}, {}, {}});
        }
        if (capillary_step)
            for (const auto& endpoint : capillary_step->endpoints)
            {
                const auto a = endpoint.phase;
                auto& anchor = capillary[a];
                for (const auto& event : endpoint.events)
                    for (size_t atom = 0; atom < event.products.size(); ++atom)
                        products.push_back({a, atom, 0, std::nullopt, &event.products[atom]});
                if (occupied[a] && endpoint.count == 0)
                    for (const auto& event : endpoint.events)
                    {
                        require(event.kind == QbmmEventKind::Disappearance && event.donors.size() == 1 &&
                                    event.transfers.size() == 1 && !event.transfers.front().into_family,
                            "Complete capillary depletion requires explicit disappearance allocations.");
                        if (std::holds_alternative<QbmmReservoirExchange>(event.transfers.front().transfer.counterpart))
                        {
                            external_depletion[a] = true;
                            continue; // Its explicit energy must pass the same empty-stock guard during recovery.
                        }
                        std::optional<size_t> receiver;
                        for (size_t i = 0; i < bindings.size(); ++i)
                            for (const auto& binding : bindings[i])
                                if (binding && binding->event == &event)
                                {
                                    const size_t recipient = stage->material[i].recipient;
                                    require((!receiver || *receiver == recipient) &&
                                                final_templates[recipient].thermodynamics->kind() == EOSKind::Liquid,
                                        "Capillary depletion needs one internal liquid recipient per disappearance.");
                                    receiver = recipient;
                                }
                        require(receiver.has_value(), "Capillary depletion has no paired recipient for its energy.");
                        const auto& donor = event.donors.front();
                        const auto& node = capillary_points[a].nodes[donor.index];
                        const double t = result.phases[a].temperature, t_prime = narrow(temperature_derivative[a]);
                        const auto sigma = anchor.binding->law->evaluate(t);
                        const double factor = (-2. / 3.) * donor.atom.count;
                        const double area_prime = std::fma(node.darea_dT, t_prime, node.darea_dp_l);
                        const double gamma = factor * (sigma.sigma_N_per_m * node.area_m2);
                        const double tangent = factor * std::fma(sigma.sigma_N_per_m, area_prime,
                                                            (sigma.d_sigma_dT_N_per_m_K * t_prime) * node.area_m2);
                        require(std::isfinite(gamma) && std::isfinite(tangent),
                            "Capillary depletion energy or pressure derivative is unrepresentable.");
                        targets[a].add(-gamma);
                        targets[*receiver].add(gamma);
                        sources[a].add(-gamma);
                        sources[*receiver].add(gamma);
                        capillary_redistribution[a].add(-gamma);
                        capillary_redistribution[*receiver].add(gamma);
                        target_derivative[a].add(-tangent);
                        target_derivative[*receiver].add(tangent);
                        result.capillary_redistribution.push_back(
                            {j, a, *receiver, donor.index, substep, gamma, tangent});
                    }
                anchor.count = endpoint.count;
                anchor.shape = endpoint.shape;
            }
        moles = after;
        if (packets)
            add_reservoir_energy(packets->reservoirs);
    };
    for (size_t j = 0; j < plan.amounts.size(); ++j)
    {
        if (material_tail.paired_stage == j && !material_tail.substeps.empty())
            continue;
        const auto& stage = plan.configuration->stages[j];
        const auto& amounts = plan.amounts[j];
        if (stage.kind == InterphaseStageKind::Heat)
        {
            require(amounts.size() == stage.heat.size(), "Frozen heat slots changed.");
            // Gross outgoing sensible heat reserves actual bounded predecessor capacity; incoming heat
            // cannot finance it. This is invariant to additive caloric references, including negative U.
            std::vector<Acc> heat_margin(np), heat_headroom(np);
            std::vector<int> heat_active(np, 0);
            for (size_t i = 0; i < amounts.size(); ++i)
            {
                const double q = amounts[i];
                require(std::isfinite(q), "Nonfinite frozen interphase heat.");
                if (q == 0)
                    continue;
                const auto& slot = stage.heat[i];
                const size_t donor = q > 0 ? slot.first : slot.second, receiver = q > 0 ? slot.second : slot.first;
                for (const size_t a : {donor, receiver})
                    if (!heat_active[a])
                    {
                        require(occupied[a], "Heat reservation needs an actual occupied predecessor phase.");
                        const auto [lo, hi] = temperature_bounds(a);
                        CapillarySample scratch;
                        const auto boundary = [&](double temperature)
                        {
                            if (!capillary_phase(a))
                                return sample_phase(a, temperature, scratch);
                            Point best = points[a];
                            double feasible = result.phases[a].temperature, unknown = temperature;
                            for (;;)
                            {
                                try
                                {
                                    const auto trial = sample_phase(a, temperature, scratch);
                                    if (temperature == unknown)
                                        return trial;
                                    best = trial;
                                    feasible = temperature;
                                }
                                catch (const ThermalCaloricRangeError&)
                                {
                                    unknown = temperature;
                                }
                                temperature = std::midpoint(feasible, unknown);
                                if (temperature == feasible || temperature == unknown)
                                    return best;
                            }
                        };
                        const auto lower = boundary(lo), upper = boundary(hi);
                        heat_margin[a].append(points[a].H);
                        heat_margin[a].append(lower.H, -1.);
                        heat_headroom[a].append(upper.H);
                        heat_headroom[a].append(points[a].H, -1.);
                        heat_active[a] = 1;
                    }
                heat_margin[donor].add(-std::abs(q));
                heat_headroom[receiver].add(-std::abs(q));
            }
            for (size_t a = 0; a < np; ++a)
                if (heat_active[a] &&
                    (heat_margin[a].value() < heat_margin[a].lost || heat_headroom[a].value() < heat_headroom[a].lost))
                    throw ThermalCaloricRangeError(
                        "Joint interphase heat lies outside bounded donor/receiver caloric capacity.");
            for (size_t i = 0; i < amounts.size(); ++i)
            {
                const auto& slot = stage.heat[i];
                const double q = amounts[i];
                require(std::isfinite(q), "Nonfinite frozen interphase heat.");
                if (q == 0)
                    continue;
                require(occupied[slot.first] && occupied[slot.second],
                    "Heat exchange needs both actual occupied predecessor phases; no absent phase temperature is "
                    "invented.");
                targets[slot.first].add(-q);
                targets[slot.second].add(q);
                sources[slot.first].add(-q);
                sources[slot.second].add(q);
                heat[slot.first].add(-q);
                heat[slot.second].add(q);
            }
        }
        else
            apply_material(j, &stage, amounts,
                material_tail.paired_stage == j ? std::optional{material_packets(material_tail)} : std::nullopt,
                std::nullopt);
        if (j + 1 == plan.amounts.size() && !detached_tail && material_tail.substeps.empty())
            project_final_moles();
        recover();
        audit_products();
    }
    if (detached_tail)
    {
        apply_material(plan.amounts.size(), nullptr, {}, material_packets(material_tail), std::nullopt);
        project_final_moles();
        recover();
        audit_products();
    }
    for (size_t i = 0; i < material_tail.substeps.size(); ++i)
    {
        const auto& step = material_tail.substeps[i];
        apply_material(material_tail.paired_stage.value_or(plan.amounts.size()), paired_substep_stage(plan),
            step.amounts, material_packets(step), i);
        if (i + 1 == material_tail.substeps.size())
            project_final_moles();
        recover();
        audit_products();
    }
    require(!plan.capillary || next_capillary_step == plan.capillary->steps.size(),
        "Frozen capillary steps do not follow the material anchor chronology.");
    Acc energy_error, total_roundoff, operand_bound, caloric, work, work_magnitude, pressure_operands;
    Acc applied_total, declared_total, material_pair, heat_pair, equilibrium_pair;
    Acc raw_roundoff, volume_derivative;
    Acc redistribution_pair;
    ScalarSum capillary_volumes;
    if (capillary_enabled)
        result.raw_capillary_redistribution.resize(np);
    for (auto e : plan.raw_declared_energy)
        declared_total.add_storage(e);
    for (const auto& exchange : material_tail.reservoirs)
        declared_total.add(exchange.energy);
    for (const auto& step : material_tail.substeps)
        for (const auto& exchange : step.reservoirs)
            declared_total.add(exchange.energy);
    for (size_t a = 0; a < np; ++a)
    {
        result.volumes[a] = narrow(points[a].V.value());
        result.total_volume += result.volumes[a];
        result.viscosities[a] = points[a].viscosity;
        result.caloric_scales[a] = narrow(points[a].caloric);
        if (capillary_enabled)
        {
            capillary_volumes += result.volumes[a];
            result.raw_capillary_redistribution[a] = narrow(capillary_redistribution[a].value());
            redistribution_pair.append(capillary_redistribution[a]);
        }
        volume_derivative.add(points[a].Vp);
        volume_derivative.add_product(points[a].Vt, temperature_derivative[a]);
        result.applied_phase_energy[a] = narrow(sources[a].value());
        result.raw_applied_phase_energy[a] = {sources[a].high, sources[a].low};
        raw_roundoff.add(sources[a].error_bound());
        applied_total.append(sources[a]);
        material_pair.append(material[a]);
        heat_pair.append(heat[a]);
        equilibrium_pair.append(equilibrium[a]);
        result.raw_material_enthalpy[a] = material[a].value();
        result.raw_conductive_heat[a] = heat[a].value();
        result.raw_equilibrium_redistribution[a] = equilibrium[a].value();
        Acc volume_change = points[a].V, phase_work;
        volume_change.add(-advected_volumes[a]);
        phase_work.add_scaled(volume_change, -pressure);
        work.append(phase_work);
        const double w = phase_work.value();
        work_magnitude.add(std::abs(w));
        pressure_operands.add_product(pressure, result.volumes[a]);
        caloric.add(points[a].caloric);
        energy_error.add(result.phases[a].internal_energy);
        energy_error.add(-advected_energy[a]);
        energy_error.append(sources[a], -1);
        energy_error.append(phase_work, -1.);
        energy_error.append(empty_roundoff[a], -1);
        total_roundoff.append(empty_roundoff[a]);
        operand_bound.add(
            sources[a].error_bound() + 32 * std::numeric_limits<double>::epsilon() *
                                           (std::abs(result.phases[a].internal_energy) + std::abs(advected_energy[a]) +
                                               std::abs(sources[a].value()) + std::abs(w)));
    }
    if (capillary_enabled)
        result.total_volume = capillary_volumes.value();
    const double physical_budget = controls.physical_relative_tolerance * (caloric.value() + work_magnitude.value());
    Acc declared_error;
    declared_error.append(applied_total);
    declared_error.append(declared_total, -1);
    require(std::abs(material_pair.value()) <= material_pair.error_bound() &&
                std::abs(heat_pair.value()) <= heat_pair.error_bound() &&
                std::abs(redistribution_pair.value()) <= redistribution_pair.error_bound(),
        "Interphase material enthalpy/heat/capillary ledger is not paired conservative.");
    require(std::abs(equilibrium_pair.value()) <= physical_budget + operand_bound.value() &&
                std::abs(declared_error.value()) <= physical_budget + operand_bound.value(),
        "Conditioned equilibrium allocation changed declared physical energy.");
    require(operand_bound.value() <= .25 * physical_budget,
        "Conditioned thermal reference cannot resolve requested physical energy accuracy.");
    require(
        std::abs(energy_error.value()) <=
            controls.physical_relative_tolerance * (caloric.value() + work_magnitude.value()) + operand_bound.value(),
        "Conditioned phase thermal/work budget failed.");
    result.volume_pressure_derivative = narrow(volume_derivative.value());
    require(std::isfinite(result.volume_pressure_derivative), "Invalid full conditioned volume-pressure tangent.");
    result.pressure_work = narrow(work.value());
    result.work_magnitude = narrow(work_magnitude.value());
    result.pressure_operands += narrow(pressure_operands.value());
    result.caloric_scale = narrow(caloric.value());
    result.empty_phase_energy_roundoff = narrow(total_roundoff.value());
    result.energy_operand_roundoff_bound = narrow_bound(operand_bound.value());
    result.raw_channel_roundoff_bound = narrow(raw_roundoff.value());
    return result;
}

PressureConditionedThermalEvaluation evaluate_pressure_conditioned_thermal(const FrozenInterphasePlan& plan,
    std::span<const PhaseThermalState> final_templates, std::span<const double> advected_energy,
    std::span<const double> advected_volumes, double pressure, PhaseThermalMode mode,
    ThermalEvaluationControls controls)
{
    return conditioned_thermal_detail::evaluate_with_resolution(
        plan, final_templates, advected_energy, advected_volumes, pressure, mode, controls, {});
}

CaloricPressureInterval conditioned_thermal_detail::pressure_bounds_with_frozen_phases(const FrozenInterphasePlan& plan,
    std::span<const PhaseThermalState> phases, std::span<const std::optional<ThermodynamicBounds>> frozen_bounds)
{
    require(plan.configuration != nullptr, "Missing frozen pressure-domain plan.");
    validate_interphase_configuration(*plan.configuration, phases);
    require(plan.amounts.size() == plan.configuration->stages.size(), "Conditioned pressure stage layout differs.");
    validate_tail_layout(plan);
    validate_capillary_layout(plan, phases);
    require(frozen_bounds.empty() || frozen_bounds.size() == phases.size(),
        "Conditioned frozen pressure bounds must follow the physical phase layout.");
    CaloricPressureInterval result{0, std::numeric_limits<double>::infinity()};
    const auto& catalog = phases.front().thermodynamics->catalog();
    ThermalMaterialStocks stocks(catalog, plan);
    auto moles = stocks.project();
    auto include_phases = [&]()
    {
        for (size_t a = 0; a < phases.size(); ++a)
            if (std::any_of(moles[a].begin(), moles[a].end(), [](double n) { return n > 0; }))
            {
                const bool frozen = !frozen_bounds.empty() && frozen_bounds[a].has_value();
                const auto& b = frozen ? *frozen_bounds[a] : phases[a].thermodynamics->bounds();
                if (!capillary_family(plan, a))
                    result.lower = std::max(result.lower, b.minimum_pressure);
                result.upper = std::min(result.upper, b.maximum_pressure);
            }
    };
    include_phases();
    const auto& tail = plan.material_tail;
    const auto include_donors = [&](const ConfiguredInterphaseStage& stage, std::span<const double> amounts)
    {
        require(amounts.size() == stage.material.size(), "Frozen pressure-domain material layout differs.");
        for (size_t i = 0; i < stage.material.size(); ++i)
            if (amounts[i] > 0)
            {
                const auto donor = stage.material[i].donor;
                const auto& b = plan.configuration->phase_enthalpy[donor]->bounds;
                if (!capillary_family(plan, donor))
                    result.lower = std::max(result.lower, b.minimum_pressure);
                result.upper = std::min(result.upper, b.maximum_pressure);
            }
    };
    for (size_t j = 0; j < plan.amounts.size(); ++j)
    {
        const auto& stage = plan.configuration->stages[j];
        if (stage.kind == InterphaseStageKind::Material)
        {
            if (tail.paired_stage == j && !tail.substeps.empty())
                continue;
            include_donors(stage, plan.amounts[j]);
            moles = stocks.apply(
                &stage, plan.amounts[j], tail.paired_stage == j ? std::optional{material_packets(tail)} : std::nullopt);
        }
        include_phases();
    }
    if (!tail.paired_stage && !tail.reservoirs.empty())
    {
        moles = stocks.apply(nullptr, {}, material_packets(tail));
        include_phases();
    }
    const auto* stage = paired_substep_stage(plan);
    for (const auto& step : tail.substeps)
    {
        if (stage)
            include_donors(*stage, step.amounts);
        moles = stocks.apply(stage, step.amounts, material_packets(step));
        include_phases();
    }
    require(std::isfinite(result.lower) && std::isfinite(result.upper) && result.lower <= result.upper,
        "Occupied thermal anchors/laws have no common pressure domain.");
    return result;
}

CaloricPressureInterval interphase_pressure_bounds(
    const FrozenInterphasePlan& plan, std::span<const PhaseThermalState> phases)
{
    return conditioned_thermal_detail::pressure_bounds_with_frozen_phases(plan, phases, {});
}
} // namespace SimpleFluid::Reacting
