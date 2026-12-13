/** @file PressureConditionedThermalMaterial.cc
 * @brief Frozen material reservations, paired enthalpy and capillary audits.
 */
#include "equations/details/PressureConditionedThermalReplay.hh"
#include "utils/Require.hh"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <utility>

namespace SimpleFluid::Reacting::conditioned_thermal_detail
{
namespace
{
using ScalarSum = SimpleFluid::detail::CompensatedSum<double>;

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
} // namespace

class ThermalReplay::MaterialStage
{
public:
    MaterialStage(ThermalReplay& replay, size_t stage_index, const ConfiguredInterphaseStage* stage,
        std::optional<MaterialPackets> packets, std::optional<size_t> substep);

    void apply_transfers(std::span<const double> amounts);
    void apply_capillary_endpoints();

private:
    const FrozenCapillaryStep* bind_capillary_step();
    void evaluate_donor(size_t phase);
    void add_transfer(size_t donor, size_t recipient, const Acc& energy);
    void carry_capillary_packets(size_t slot_index, const MaterialTransferSlot& slot, size_t species);
    void carry_ordinary_slot(size_t slot_index, const MaterialTransferSlot& slot, size_t species, double amount);
    void apply_depletion(const FrozenCapillaryEndpoint& endpoint);

    ThermalReplay& replay;
    const size_t stage_index;
    const ConfiguredInterphaseStage* const stage;
    const std::optional<MaterialPackets> packets;
    const std::optional<size_t> substep;
    CapillaryPacketSlots bindings;
    const FrozenCapillaryStep* const capillary_step;
    std::vector<PartialMolarEnthalpyPoint> properties;
    std::vector<int> evaluated;
    std::vector<std::array<std::optional<PartialMolarEnthalpyPoint>, 2>> intrinsic;
};

ThermalReplay::MaterialStage::MaterialStage(ThermalReplay& replay, size_t stage_index,
    const ConfiguredInterphaseStage* stage, std::optional<MaterialPackets> packets, std::optional<size_t> substep)
    : replay(replay), stage_index(stage_index), stage(stage), packets(packets), substep(substep),
      capillary_step(bind_capillary_step()), properties(replay.np), evaluated(replay.np, 0),
      intrinsic(capillary_step ? replay.np : 0)
{
}

const FrozenCapillaryStep* ThermalReplay::MaterialStage::bind_capillary_step()
{
    const FrozenCapillaryStep* step = nullptr;
    if (replay.plan.capillary && replay.next_capillary_step < replay.plan.capillary->steps.size())
    {
        const auto& candidate = replay.plan.capillary->steps[replay.next_capillary_step];
        if (candidate.stage == stage_index && candidate.substep == substep)
        {
            require(packets.has_value(), "Capillary material replay needs the original material packets.");
            step = &candidate;
            ++replay.next_capillary_step;
            bindings = prepare_capillary_packets(candidate, stage, *packets, replay.catalog, replay.capillary);
        }
    }
    if (packets && !step)
        for (const auto& exchange : packets->reservoirs)
            require(
                !replay.capillary[exchange.phase].binding, "Capillary reservoir exchange has no frozen family step.");
    return step;
}

void ThermalReplay::MaterialStage::evaluate_donor(size_t a)
{
    require(replay.occupied[a], "Material donor has no actual anchor stock.");
    const auto& law = *replay.plan.configuration->phase_enthalpy[a];
    const auto t = replay.result.phases[a].temperature;
    if (t < law.bounds.minimum_temperature || t > law.bounds.maximum_temperature ||
        replay.pressure < law.bounds.minimum_pressure || replay.pressure > law.bounds.maximum_pressure)
        throw ThermalCaloricRangeError("Occupied donor anchor lies outside supplied partial-h law domain.");
    properties[a] = law.evaluate(t, replay.pressure, replay.prepared[a].x);
    const auto& h = properties[a];
    require(h.value.size() == replay.catalog.species().size() && h.temperature.size() == h.value.size() &&
                h.pressure.size() == h.value.size(),
        "Supplied partial-h species/derivative layout differs.");
    Acc euler, temperature, pressure_partial;
    for (size_t k = 0; k < h.value.size(); ++k)
    {
        require(std::isfinite(h.value[k]) && std::isfinite(h.temperature[k]) && std::isfinite(h.pressure[k]),
            "Nonfinite supplied partial enthalpy or derivative.");
        euler.add_product(replay.moles[a][k], h.value[k]);
        temperature.add_product(replay.moles[a][k], h.temperature[k]);
        pressure_partial.add_product(replay.moles[a][k], h.pressure[k]);
    }
    const auto compatible = [&](const Acc& sum, double expected, double physical)
    {
        Acc residual;
        residual.append(sum);
        residual.add(-expected);
        const auto roundoff =
            64 * std::numeric_limits<double>::epsilon() * std::max(std::abs(expected), std::abs(sum.value())) +
            residual.error_bound();
        require(roundoff <= .25 * replay.controls.physical_relative_tolerance * physical,
            "Partial-h consistency is too poorly conditioned for requested caloric accuracy.");
        require(std::abs(residual.value()) <= replay.controls.physical_relative_tolerance * physical + roundoff,
            "Supplied partial-h violates full donor Euler or temperature/pressure derivative "
            "identity.");
    };
    compatible(euler, replay.points[a].H.value(), replay.points[a].caloric);
    compatible(temperature, replay.points[a].Ht, replay.points[a].Ht);
    // A genuinely zero pressure derivative must be zero within its independent operand roundoff.
    compatible(pressure_partial, replay.points[a].Hp,
        std::max(std::abs(replay.points[a].Hp), std::abs(replay.points[a].V.value())));
    evaluated[a] = 1;
}

void ThermalReplay::MaterialStage::add_transfer(size_t donor, size_t recipient, const Acc& energy)
{
    replay.targets[donor].append(energy, -1.);
    replay.targets[recipient].append(energy);
    replay.sources[donor].append(energy, -1.);
    replay.sources[recipient].append(energy);
    replay.material[donor].append(energy, -1.);
    replay.material[recipient].append(energy);
}

void ThermalReplay::MaterialStage::carry_capillary_packets(size_t i, const MaterialTransferSlot& slot, size_t species)
{
    const auto a = slot.donor;
    const auto& h = properties[a];
    for (size_t k = 0; k < bindings[i].size(); ++k)
    {
        const double amount = packets->paired_amounts[i][k];
        if (amount == 0)
            continue;
        const auto& binding = bindings[i][k];
        require(binding.has_value(), "A positive capillary material packet lacks a frozen node allocation.");
        const auto& event = *binding->event;
        const double t = replay.result.phases[a].temperature, t_prime = narrow(replay.temperature_derivative[a]);
        MaterialThermalReceipt receipt;
        receipt.stage = stage_index;
        receipt.slot = i;
        receipt.substep = substep;
        receipt.packet = k;
        receipt.donor_temperature_pressure = t_prime;
        double h_prime;
        if (replay.capillary[a].binding)
        {
            require((event.kind == QbmmEventKind::Shrinkage || event.kind == QbmmEventKind::Disappearance) &&
                        event.donors.size() == 1,
                "An outgoing capillary material packet requires a single shrinkage/disappearance donor.");
            const auto atom = event.donors.front().index;
            const auto& node = replay.capillary_points[a].nodes[atom];
            auto& property = intrinsic[a][atom];
            if (!property)
                property = capillary_partial_enthalpy(replay.plan, a, replay.capillary[a], node, t, replay.controls);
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
            replay.products.push_back({binding->phase, binding->transfer, species, replay.result.material_events.size(),
                &event.products[binding->transfer]});
        }
        Acc energy, tangent;
        energy.add_product(amount, receipt.molar_enthalpy);
        tangent.add_product(amount, h_prime);
        add_transfer(a, slot.recipient, energy);
        replay.target_derivative[a].append(tangent, -1.);
        replay.target_derivative[slot.recipient].append(tangent);
        receipt.carried_energy = energy.value();
        receipt.carried_energy_pressure_derivative = tangent.value();
        replay.result.material_events.push_back(std::move(receipt));
    }
}

void ThermalReplay::MaterialStage::carry_ordinary_slot(
    size_t i, const MaterialTransferSlot& slot, size_t species, double total_amount)
{
    const auto a = slot.donor;
    const auto& h = properties[a];
    Acc slot_energy, slot_tangent;
    const auto transfer = [&](double amount)
    {
        Acc energy, tangent;
        energy.add_product(amount, h.value[species]);
        tangent.add_product(h.temperature[species], replay.temperature_derivative[a]);
        tangent.add(h.pressure[species]);
        add_transfer(a, slot.recipient, energy);
        slot_energy.append(energy);
        slot_tangent.add_scaled(tangent, amount);
    };
    if (packets)
        for (double amount : packets->paired_amounts[i])
            transfer(amount);
    else
        transfer(total_amount);
    replay.target_derivative[a].append(slot_tangent, -1.);
    replay.target_derivative[slot.recipient].append(slot_tangent);
    replay.result.material_events.push_back(
        {stage_index, i, h.value[species], h.temperature[species], h.pressure[species],
            narrow(replay.temperature_derivative[a]), slot_energy.value(), slot_tangent.value(), substep, {}, {}, {}});
}

void ThermalReplay::MaterialStage::apply_transfers(std::span<const double> amounts)
{
    for (size_t i = 0; i < amounts.size(); ++i)
    {
        if (amounts[i] == 0)
            continue;
        const auto& slot = stage->material[i];
        const auto a = slot.donor;
        const bool capillary_packet = replay.capillary[a].binding || replay.capillary[slot.recipient].binding;
        if (capillary_packet)
            require(capillary_step, "Capillary material transfer has no frozen node allocation.");
        if (!replay.capillary[a].binding && !evaluated[a])
            evaluate_donor(a);
        const auto species = replay.catalog.index(slot.species);
        if (capillary_packet)
            carry_capillary_packets(i, slot, species);
        else
            carry_ordinary_slot(i, slot, species, amounts[i]);
    }
}

void ThermalReplay::MaterialStage::apply_depletion(const FrozenCapillaryEndpoint& endpoint)
{
    const auto a = endpoint.phase;
    const auto& anchor = replay.capillary[a];
    for (const auto& event : endpoint.events)
    {
        require(event.kind == QbmmEventKind::Disappearance && event.donors.size() == 1 && event.transfers.size() == 1 &&
                    !event.transfers.front().into_family,
            "Complete capillary depletion requires explicit disappearance allocations.");
        if (std::holds_alternative<QbmmReservoirExchange>(event.transfers.front().transfer.counterpart))
        {
            replay.external_depletion[a] = true;
            continue; // Its explicit energy must pass the same empty-stock guard during recovery.
        }
        std::optional<size_t> receiver;
        for (size_t i = 0; i < bindings.size(); ++i)
            for (const auto& binding : bindings[i])
                if (binding && binding->event == &event)
                {
                    const size_t recipient = stage->material[i].recipient;
                    require((!receiver || *receiver == recipient) &&
                                replay.final_templates[recipient].thermodynamics->kind() == EOSKind::Liquid,
                        "Capillary depletion needs one internal liquid recipient per disappearance.");
                    receiver = recipient;
                }
        require(receiver.has_value(), "Capillary depletion has no paired recipient for its energy.");
        const auto& donor = event.donors.front();
        const auto& node = replay.capillary_points[a].nodes[donor.index];
        const double t = replay.result.phases[a].temperature, t_prime = narrow(replay.temperature_derivative[a]);
        const auto sigma = anchor.binding->law->evaluate(t);
        const double factor = (-2. / 3.) * donor.atom.count;
        const double area_prime = std::fma(node.darea_dT, t_prime, node.darea_dp_l);
        const double gamma = factor * (sigma.sigma_N_per_m * node.area_m2);
        const double tangent =
            factor * std::fma(sigma.sigma_N_per_m, area_prime, (sigma.d_sigma_dT_N_per_m_K * t_prime) * node.area_m2);
        require(std::isfinite(gamma) && std::isfinite(tangent),
            "Capillary depletion energy or pressure derivative is unrepresentable.");
        replay.targets[a].add(-gamma);
        replay.targets[*receiver].add(gamma);
        replay.sources[a].add(-gamma);
        replay.sources[*receiver].add(gamma);
        replay.capillary_redistribution[a].add(-gamma);
        replay.capillary_redistribution[*receiver].add(gamma);
        replay.target_derivative[a].add(-tangent);
        replay.target_derivative[*receiver].add(tangent);
        replay.result.capillary_redistribution.push_back(
            {stage_index, a, *receiver, donor.index, substep, gamma, tangent});
    }
}

void ThermalReplay::MaterialStage::apply_capillary_endpoints()
{
    if (!capillary_step)
        return;
    for (const auto& endpoint : capillary_step->endpoints)
    {
        const auto a = endpoint.phase;
        auto& anchor = replay.capillary[a];
        for (const auto& event : endpoint.events)
            for (size_t atom = 0; atom < event.products.size(); ++atom)
                replay.products.push_back({a, atom, 0, std::nullopt, &event.products[atom]});
        if (replay.occupied[a] && endpoint.count == 0)
            apply_depletion(endpoint);
        anchor.count = endpoint.count;
        anchor.shape = endpoint.shape;
    }
}

void ThermalReplay::add_reservoir_energy(std::span<const FrozenMaterialSourceTail::ReservoirExchange> reservoirs)
{
    for (const auto& exchange : reservoirs)
    {
        sources[exchange.phase].add(exchange.energy);
        targets[exchange.phase].add(exchange.energy);
    }
}

void ThermalReplay::audit_products()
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
}

void ThermalReplay::apply_material(size_t stage_index, const ConfiguredInterphaseStage* stage,
    std::span<const double> amounts, std::optional<MaterialPackets> packets, std::optional<size_t> substep)
{
    // Reserve the raw donor stock first. The caloric state still describes the predecessor.
    const auto after = stocks.apply(stage, amounts, packets);
    MaterialStage material_stage(*this, stage_index, stage, packets, substep);
    material_stage.apply_transfers(amounts);
    material_stage.apply_capillary_endpoints();
    moles = after;
    if (packets)
        add_reservoir_energy(packets->reservoirs);
}
} // namespace SimpleFluid::Reacting::conditioned_thermal_detail
