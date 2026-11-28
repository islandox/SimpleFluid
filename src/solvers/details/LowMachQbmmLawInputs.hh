/** @file LowMachQbmmLawInputs.hh
 * @brief MPI-free native law snapshots and endpoint gates; callers own collective fences.
 */
#pragma once

#include "equations/QbmmLawInputs.hh"
#include "solvers/details/LowMachQbmmExplicitTransport.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "utils/CompensatedSum.hh"

#include <numeric>

namespace SimpleFluid::Reacting::qbmm_native_law_detail
{
using Flow = LowMachMixtureSolver;
using KineticSum = SimpleFluid::detail::CompensatedSum<double>;

/** Applies also to count-only phases and native configurations with no QBMM schema. */
SIMPLEFLUID_SOLVERS_LOCAL inline void validate_drift(const Flow::CellState& cell)
{
    if (cell.drift_velocity.size() != cell.phases.size())
        throw std::invalid_argument("Native supplied phase drift layout differs from physical phases.");
    for (const auto& velocity : cell.drift_velocity)
        for (std::size_t axis = 0; axis < 3; ++axis)
            if (!std::isfinite(velocity.component(axis)))
                throw std::invalid_argument("Native supplied phase drift must be finite, including count-only phases.");
}

SIMPLEFLUID_SOLVERS_LOCAL inline bool is_transport_gate(const QbmmLawMetadata& law)
{
    return law.kind != QbmmLawKind::NodeSlip && law.gate == QbmmApplicabilityGate::RejectOutside &&
           qbmm_is_transport_law(law);
}

/** The native state supplies a carrier-liquid basis only when its liquid slot is unique. */
SIMPLEFLUID_SOLVERS_LOCAL inline std::optional<std::size_t> carrier_liquid_index(
    std::span<const PhaseThermalState> phases)
{
    std::optional<std::size_t> liquid;
    for (std::size_t p = 0; p < phases.size(); ++p)
        if (phases[p].thermodynamics->kind() == EOSKind::Liquid)
        {
            if (liquid)
                return std::nullopt;
            liquid = p;
        }
    return liquid;
}

SIMPLEFLUID_SOLVERS_LOCAL inline ReactionLocation kinetic_location(
    const Flow::Mesh& mesh, Flow::Pack::local_ordinal_type cell)
{
    const auto id = mesh.cell_geometry_global_id(cell);
    if (!std::in_range<std::uint64_t>(id) || !std::in_range<std::size_t>(cell))
        throw std::invalid_argument("Kinetic QBMM cell identity is not representable.");
    const auto center = mesh.cell_centroid(cell);
    return {static_cast<std::uint64_t>(id), mesh.geometry_epoch(), {center.x, center.y, center.z},
        static_cast<std::size_t>(cell)};
}

SIMPLEFLUID_SOLVERS_LOCAL inline double kinetic_ratio(double numerator, double denominator)
{
    if (!std::isfinite(denominator) || denominator <= 0)
        throw std::invalid_argument("Kinetic QBMM constitutive quantity needs a positive finite denominator.");
    const double value = numerator / denominator;
    if (!std::isfinite(value) || (value == 0 && numerator != 0))
        throw std::invalid_argument("Kinetic QBMM constitutive quantity is not representable.");
    return value;
}

SIMPLEFLUID_SOLVERS_LOCAL inline double kinetic_phase_mass(const PhaseThermalState& phase)
{
    KineticSum mass;
    const auto& species = phase.thermodynamics->catalog().species();
    for (std::size_t s = 0; s < phase.moles.size(); ++s)
        mass += phase.moles[s] * species[s].molarMass;
    return mass.value();
}

SIMPLEFLUID_SOLVERS_LOCAL inline QbmmCellView kinetic_cell_view(
    const QbmmPopulationSchema& family, const Flow::CellState& cell, std::size_t phase)
{
    return {family.population(), family.catalog().fingerprint(), cell.phases.at(phase).moles,
        cell.phase_numbers.at(phase).value(), cell.qbmm_shape.at(phase).value(), family.fingerprint()};
}

[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL inline QbmmCapillaryFamilyState capillary_family(const Flow::Options& options,
    const Flow::CellState& cell, std::size_t phase, double temperature, double pressure,
    std::array<QbmmCapillaryBranchOptions, 2> branches = {})
{
    const auto& family = *options.qbmm_families.at(phase);
    const auto& eos = *cell.phases.at(phase).thermodynamics;
    return solve_qbmm_capillary_family(family, kinetic_cell_view(family, cell, phase), eos,
        *options.qbmm_surface_tension_laws.at(phase), temperature, pressure, branches,
        options.qbmm_capillary_energy_basis);
}

/** One physical mean for source inputs, property gates and callback-free endpoint reports. */
SIMPLEFLUID_SOLVERS_LOCAL inline Flow::Vector mean_drift_velocity(const Flow::CellState& cell, size_t p)
{
    if (cell.qbmm_kinetic_closure.empty() || !cell.qbmm_kinetic_closure.at(p))
        return cell.drift_velocity.at(p);
    const auto& closure = *cell.qbmm_kinetic_closure.at(p);
    if (closure.active_atoms == 0)
        return {};
    const auto mass = kinetic_phase_mass(cell.phases.at(p));
    if (!std::isfinite(mass) || mass <= 0)
        throw std::invalid_argument("Kinetic QBMM mean drift needs positive finite phase mass.");
    Flow::Vector mean{};
    for (size_t axis = 0; axis < 3; ++axis)
        mean.component(axis) = kinetic_ratio(closure.drift_momentum.component(axis), mass);
    return mean;
}

SIMPLEFLUID_SOLVERS_LOCAL inline double kinetic_speed(const Flow::Vector& velocity)
{
    const double speed = std::hypot(velocity.x, velocity.y, velocity.z);
    if (!std::isfinite(velocity.x) || !std::isfinite(velocity.y) || !std::isfinite(velocity.z) || !std::isfinite(speed))
        throw std::invalid_argument("Kinetic QBMM slip needs finite SI components and speed.");
    return speed;
}

SIMPLEFLUID_SOLVERS_LOCAL inline void accumulate_kinetic_drift(const QbmmPopulationSchema& family,
    const QbmmQuadrature& quadrature, const Flow::QbmmKineticClosure& closure, std::array<KineticSum, 3>& sums)
{
    if (!quadrature.valid() || closure.active_atoms != quadrature.active_atoms)
        throw std::invalid_argument("Kinetic QBMM closure disagrees with the represented quadrature rank.");
    for (std::size_t i = 0; i < closure.node_velocities.size(); ++i)
    {
        const auto& velocity = closure.node_velocities[i];
        const double speed = kinetic_speed(velocity);
        if (i >= closure.active_atoms)
        {
            if (speed != 0)
                throw std::invalid_argument("An inactive kinetic QBMM atom cannot retain a slip velocity.");
            continue;
        }
        const auto& atom = quadrature.atoms[i];
        const double mass = atom.count * atom.mass_over_scale * family.mass_scale_kg();
        if (!std::isfinite(mass) || mass <= 0)
            throw std::invalid_argument("Kinetic QBMM atom mass is not representable.");
        for (std::size_t axis = 0; axis < sums.size(); ++axis)
        {
            const double slip = velocity.component(axis);
            const double momentum = mass * slip;
            if (!std::isfinite(momentum) || (momentum == 0 && slip != 0))
                throw std::invalid_argument("Kinetic QBMM atom momentum is not representable.");
            sums[axis] += momentum;
        }
    }
}

SIMPLEFLUID_SOLVERS_LOCAL inline Flow::Vector kinetic_drift_momentum(
    const QbmmPopulationSchema& family, const QbmmQuadrature& quadrature, const Flow::QbmmKineticClosure& closure)
{
    std::array<KineticSum, 3> sums;
    accumulate_kinetic_drift(family, quadrature, closure, sums);
    const Flow::Vector momentum{sums[0].value(), sums[1].value(), sums[2].value()};
    if (!std::isfinite(momentum.x) || !std::isfinite(momentum.y) || !std::isfinite(momentum.z))
        throw std::invalid_argument("Kinetic QBMM drift momentum is not representable.");
    return momentum;
}

SIMPLEFLUID_SOLVERS_LOCAL inline double kinetic_gas_fraction(
    const Flow::CellState& cell, std::span<const double> recovered_volumes, double bulk_volume_m3)
{
    KineticSum gas_volume;
    for (std::size_t a = 0; a < cell.phases.size(); ++a)
    {
        const double volume = recovered_volumes[a];
        if (!std::isfinite(volume) || volume < 0)
            throw std::invalid_argument("Kinetic QBMM closure needs finite nonnegative EOS volumes.");
        if (cell.phases[a].thermodynamics->kind() == EOSKind::Gas)
            gas_volume += volume;
    }
    return kinetic_ratio(gas_volume.value(), bulk_volume_m3);
}

SIMPLEFLUID_SOLVERS_LOCAL inline double kinetic_specific_volume(const PhaseThermalState& donor, double occupied_volume)
{
    const auto mass = kinetic_phase_mass(donor);
    if (!std::isfinite(occupied_volume) || occupied_volume <= 0)
        throw std::invalid_argument("An active kinetic QBMM atom needs positive finite donor EOS volume.");
    return kinetic_ratio(occupied_volume, mass);
}

using NodeSlipObservations = std::array<QbmmApplicabilityEvaluation, 2>;

SIMPLEFLUID_SOLVERS_LOCAL inline QbmmLawInputs make_kinetic_law_inputs(const QbmmPopulationSchema& family,
    const Flow::CellState& cell, std::size_t phase, double bulk_volume_m3, std::span<const double> recovered_volumes,
    const QbmmCellView& view, const QbmmQuadrature& quadrature, std::optional<ReactionLocation> location = {},
    const QbmmCapillaryFamilyState* capillary = nullptr)
{
    std::optional<std::vector<double>> liquid_concentrations;
    std::optional<double> liquid_temperature;
    if (const auto liquid = carrier_liquid_index(cell.phases); liquid && recovered_volumes[*liquid] > 0)
    {
        liquid_concentrations = qbmm_phase_concentrations(cell.phases[*liquid].moles, recovered_volumes[*liquid]);
        liquid_temperature = cell.phases[*liquid].temperature;
    }
    const auto& donor = cell.phases[phase];
    const double occupied_volume = recovered_volumes[phase];
    const QbmmGeometryView geometry =
        capillary ? qbmm_geometry(*capillary, bulk_volume_m3)
                  : qbmm_geometry(family, view, bulk_volume_m3, kinetic_specific_volume(donor, occupied_volume));
    return make_qbmm_law_inputs(
        family, {quadrature, geometry, donor.moles, bulk_volume_m3, occupied_volume, donor.absolute_pressure,
                    donor.temperature, std::nullopt, kinetic_gas_fraction(cell, recovered_volumes, bulk_volume_m3),
                    std::move(liquid_concentrations), liquid_temperature, {}, location});
}

/** The capillary node uses its own EOS density at internal pressure. The other slip inputs retain
 * the occupied family volume, bulk-cell basis and carrier absolute pressure.
 */
SIMPLEFLUID_SOLVERS_LOCAL inline std::vector<double> kinetic_node_concentrations(
    const QbmmPopulationSchema& family, const QbmmCapillaryNodeState& node)
{
    const auto fractions = family.mass_fractions();
    const auto& species = family.catalog().species();
    std::vector<double> concentrations(species.size());
    for (std::size_t s = 0; s < species.size(); ++s)
    {
        const double concentration = kinetic_ratio(node.point.density * fractions[s], species[s].molarMass);
        if (concentration == 0 && fractions[s] > 0)
            throw std::invalid_argument("Kinetic QBMM capillary node concentration is not representable.");
        concentrations[s] = concentration;
    }
    return concentrations;
}

SIMPLEFLUID_SOLVERS_LOCAL inline void validate_node_slip_gate(
    const QbmmPopulationSchema& family, const QbmmApplicabilityEvaluation& evaluation)
{
    if (!evaluation.gate_passed)
        throw std::invalid_argument("Kinetic QBMM family '" + family.population() + "' law '" +
                                    evaluation.metadata.identity + "' is outside its declared node applicability.");
}

/** Evaluate on owned thermodynamic donor traces. The callback sees instantaneous physical inputs only. */
SIMPLEFLUID_SOLVERS_LOCAL inline Flow::QbmmKineticClosure evaluate_node_slip(const Flow::Options& options,
    const Flow::Mesh& mesh, const Flow::CellState& cell, std::size_t phase, double bulk_volume_m3,
    std::span<const double> recovered_volumes, std::optional<ReactionLocation> location = {},
    NodeSlipObservations* observations = nullptr, const QbmmCapillaryFamilyState* capillary = nullptr)
{
    const auto& family = *options.qbmm_families.at(phase);
    const auto& law = *options.qbmm_node_slip_laws.at(phase);
    const auto view = kinetic_cell_view(family, cell, phase);
    const auto quadrature = invert_qbmm_moments(qbmm_cell_moments(family, view));
    if (!quadrature.valid() || recovered_volumes.size() != cell.phases.size() || !std::isfinite(bulk_volume_m3) ||
        bulk_volume_m3 <= 0)
        throw std::invalid_argument("Kinetic QBMM closure needs represented donor stocks and EOS volumes.");
    Flow::QbmmKineticClosure closure{quadrature.active_atoms};
    if (closure.active_atoms == 0)
    {
        if (recovered_volumes[phase] != 0)
            throw std::invalid_argument("An absent kinetic QBMM phase cannot have occupied EOS volume.");
        return closure;
    }

    std::optional<QbmmCapillaryFamilyState> endpoint;
    if (!capillary && qbmm_detail::active_capillary_family(options, phase))
    {
        const auto& donor = cell.phases[phase];
        endpoint = capillary_family(options, cell, phase, donor.temperature, donor.absolute_pressure);
        capillary = &*endpoint;
    }
    if (capillary && capillary->active_atoms != closure.active_atoms)
        throw std::invalid_argument("Kinetic QBMM capillary geometry disagrees with the represented quadrature rank.");
    const double occupied_volume = recovered_volumes[phase];
    const auto inputs = make_kinetic_law_inputs(
        family, cell, phase, bulk_volume_m3, recovered_volumes, view, quadrature, location, capillary);
    const bool axial = qbmm_detail::uses_axial_kinetic_transport(options, mesh);
    for (std::size_t i = 0; i < closure.active_atoms; ++i)
    {
        std::optional<std::vector<double>> node_concentrations;
        if (capillary)
            node_concentrations = kinetic_node_concentrations(family, capillary->nodes[i]);
        const auto& concentrations = node_concentrations ? node_concentrations : inputs.phase_concentration_mol_per_m3;
        validate_node_slip_gate(
            family, evaluate_qbmm_node_slip_applicability(law.metadata, inputs, i, std::nullopt, concentrations));
        auto node_input =
            make_qbmm_node_slip_input(inputs, i, occupied_volume, law.required_body_acceleration_m_per_s2);
        node_input.phase_concentration_mol_per_m3 = *concentrations;
        const auto velocity = law.evaluate(node_input);
        auto& retained = closure.node_velocities[i];
        retained = {velocity[0], velocity[1], velocity[2]};
        if (axial)
            qbmm_detail::require_axial(retained, "Cylindrical kinetic QBMM requires axial node slip.");
        auto applicability =
            evaluate_qbmm_node_slip_applicability(law.metadata, inputs, i, kinetic_speed(retained), concentrations);
        validate_node_slip_gate(family, applicability);
        if (observations)
            (*observations)[i] = std::move(applicability);
    }
    closure.drift_momentum = kinetic_drift_momentum(family, quadrature, closure);
    return closure;
}

/** Finish the applicability gate after the communicator has selected the actual substep. */
SIMPLEFLUID_SOLVERS_LOCAL inline void validate_node_slip_interval(const Flow::Options& options, std::size_t phase,
    const Flow::QbmmKineticClosure& closure, double substep_s, NodeSlipObservations* observations = nullptr)
{
    if (closure.active_atoms == 0)
        return;
    if (!std::isfinite(substep_s) || substep_s <= 0)
        throw std::invalid_argument("Kinetic QBMM requires a positive representable substep.");
    const auto& law = options.qbmm_node_slip_laws.at(phase)->metadata;
    for (std::size_t r = 0; r < law.ranges.size(); ++r)
    {
        const auto& range = law.ranges[r];
        if (range.variable != QbmmRangeVariable::TimeStepS)
            continue;
        const bool applicable = substep_s >= range.minimum && substep_s <= range.maximum;
        if (law.gate == QbmmApplicabilityGate::RejectOutside && !applicable)
            throw std::invalid_argument("Kinetic QBMM law '" + law.identity + "' rejects the actual substep size.");
        if (observations)
            for (std::size_t i = 0; i < closure.active_atoms; ++i)
            {
                auto& evaluation = observations->at(i);
                evaluation.applicable = evaluation.applicable && applicable;
                evaluation.ranges.at(r) = {range,
                    applicable ? QbmmRangeStatus::WithinRange : QbmmRangeStatus::OutsideRange, substep_s, substep_s};
            }
    }
}

SIMPLEFLUID_SOLVERS_LOCAL inline void evaluate_kinetic_closure(const Flow::Options& options, const Flow::Mesh& mesh,
    Flow::CellState& cell, double bulk_volume_m3, std::span<const double> recovered_volumes,
    std::optional<ReactionLocation> location = {})
{
    if (!uses_qbmm_kinetic_transport(options.qbmm_model))
        return;
    std::vector<std::optional<Flow::QbmmKineticClosure>> closures(options.qbmm_families.size());
    for (std::size_t a = 0; a < closures.size(); ++a)
        if (options.qbmm_families[a])
            closures[a] = evaluate_node_slip(options, mesh, cell, a, bulk_volume_m3, recovered_volumes, location);
    cell.qbmm_kinetic_eos_volumes.assign(recovered_volumes.begin(), recovered_volumes.end());
    cell.qbmm_kinetic_closure = std::move(closures);
}

/** Validate closure structure and reconstruct its support without invoking the law. */
template<class Cell, class Check>
SIMPLEFLUID_SOLVERS_LOCAL inline void check_kinetic_closures(
    const Flow::Options& options, const Flow::Mesh& mesh, Cell& cell, Check check)
{
    auto& closures = cell.qbmm_kinetic_closure;
    const auto& families = options.qbmm_families;
    if (closures.size() != (uses_qbmm_kinetic_transport(options.qbmm_model) ? families.size() : 0) ||
        cell.qbmm_kinetic_eos_volumes.size() != closures.size())
        throw std::invalid_argument("Kinetic QBMM endpoint closure layout differs from the configured integrator.");
    const bool axial = qbmm_detail::uses_axial_kinetic_transport(options, mesh);
    for (std::size_t a = 0; a < closures.size(); ++a)
    {
        const double volume = cell.qbmm_kinetic_eos_volumes[a];
        if (!std::isfinite(volume) || volume < 0 ||
            (volume > 0) != std::ranges::any_of(cell.phases[a].moles, [](double n) { return n > 0; }))
            throw std::invalid_argument("Retained kinetic EOS volume disagrees with phase occupancy.");
        if (bool(closures[a]) != bool(families[a]))
            throw std::invalid_argument("Kinetic QBMM endpoint closure must match the bound family slots.");
        if (!closures[a])
            continue;
        if (axial)
            for (const auto& node : closures[a]->node_velocities)
                qbmm_detail::require_axial(node, "Cylindrical kinetic QBMM requires axial retained node slip.");
        const auto& family = *families[a];
        const auto quadrature = invert_qbmm_moments(qbmm_cell_moments(family, kinetic_cell_view(family, cell, a)));
        check(family, quadrature, *closures[a]);
    }
}

/** Check a live endpoint using canonical moments and recorded velocities only. */
SIMPLEFLUID_SOLVERS_LOCAL inline void validate_kinetic_closure(
    const Flow::Options& options, const Flow::Mesh& mesh, const Flow::CellState& cell)
{
    check_kinetic_closures(options, mesh, cell,
        [](const auto& family, const auto& quadrature, const auto& closure)
        {
            if (kinetic_drift_momentum(family, quadrature, closure) != closure.drift_momentum)
                throw std::invalid_argument(
                    "Kinetic QBMM endpoint drift momentum disagrees with its retained node slip.");
        });
}

/** Recheck instantaneous hard gates using the archived physical traces and node velocities. */
SIMPLEFLUID_SOLVERS_LOCAL inline void validate_archived_node_slip_gates(
    const Flow::Options& options, const Flow::CellState& cell, double bulk_volume_m3)
{
    for (std::size_t a = 0; a < cell.qbmm_kinetic_closure.size(); ++a)
    {
        const auto& closure = cell.qbmm_kinetic_closure[a];
        if (!closure || closure->active_atoms == 0)
            continue;
        const auto& law = options.qbmm_node_slip_laws[a]->metadata;
        if (law.gate != QbmmApplicabilityGate::RejectOutside)
            continue;
        const auto& family = *options.qbmm_families[a];
        const auto view = kinetic_cell_view(family, cell, a);
        const auto quadrature = invert_qbmm_moments(qbmm_cell_moments(family, view));
        const auto inputs =
            make_kinetic_law_inputs(family, cell, a, bulk_volume_m3, cell.qbmm_kinetic_eos_volumes, view, quadrature);
        for (std::size_t i = 0; i < closure->active_atoms; ++i)
            validate_node_slip_gate(family,
                evaluate_qbmm_node_slip_applicability(law, inputs, i, kinetic_speed(closure->node_velocities[i])));
    }
}

/** Correctors supply recovered EOS volumes from the exact viscosity inputs. Endpoint
 * callers without a recovered snapshot sample the physical state for its EOS volumes.
 */
SIMPLEFLUID_SOLVERS_LOCAL inline void validate_transport_gates(const Flow::Options& options,
    const Flow::CellState& cell, double bulk_volume_m3, double time_step_s,
    std::span<const double> recovered_volumes = {})
{
    const auto& families = options.qbmm_families;
    const auto active_gate = [&](std::size_t p, const QbmmLawMetadata& law)
    { return is_transport_gate(law) && (!law.requires_population || cell.phase_numbers.at(p).value() > 0); };
    bool has_gate = false, needs_liquid = false;
    for (std::size_t p = 0; p < families.size(); ++p)
        if (families[p])
            for (const auto& law : families[p]->closure_versions().laws)
                if (active_gate(p, law))
                {
                    has_gate = true;
                    needs_liquid = needs_liquid || qbmm_uses_carrier_liquid(law);
                }
    if (!has_gate)
        return;

    const bool kinetic = uses_qbmm_kinetic_transport(options.qbmm_model);
    if (kinetic)
        recovered_volumes = cell.qbmm_kinetic_eos_volumes;
    const auto liquid = needs_liquid ? carrier_liquid_index(cell.phases) : std::nullopt;
    if (!recovered_volumes.empty() && recovered_volumes.size() != cell.phases.size())
        throw std::invalid_argument("Native transport law recovered volume layout differs from physical phases.");
    std::vector<double> volumes(cell.phases.size()), specific_volumes(cell.phases.size());
    std::vector<std::optional<QbmmCapillaryFamilyState>> capillary;
    if (qbmm_detail::active_capillarity(options))
        capillary.resize(cell.phases.size());
    double gas_volume = 0;
    KineticSum capillary_gas_volume;
    std::optional<std::vector<double>> liquid_concentrations;
    std::optional<double> liquid_temperature;
    for (std::size_t p = 0; p < cell.phases.size(); ++p)
    {
        const auto& phase = cell.phases[p];
        if (!phase.thermodynamics || phase.moles.size() != phase.thermodynamics->catalog().species().size())
            throw std::invalid_argument("Native law input material layout differs from its thermodynamic catalog.");
        const bool gas = phase.thermodynamics->kind() == EOSKind::Gas;
        if (!gas && liquid != p)
            continue;
        if (qbmm_detail::active_capillary_family(options, p))
        {
            auto& family = capillary[p];
            family = capillary_family(options, cell, p, phase.temperature, phase.absolute_pressure);
            volumes[p] = family->total_volume_m3;
            capillary_gas_volume += volumes[p];
            continue;
        }
        const double total_moles = std::accumulate(phase.moles.begin(), phase.moles.end(), 0.);
        if (total_moles == 0)
            continue;
        // Use the native report's mass and composition arithmetic at inclusive range boundaries.
        double mass = 0;
        for (std::size_t s = 0; s < phase.moles.size(); ++s)
            mass += phase.moles[s] * phase.thermodynamics->catalog().species()[s].molarMass;
        if (recovered_volumes.empty())
        {
            auto composition = phase.moles;
            for (auto& amount : composition)
                amount /= total_moles;
            const auto point = phase.thermodynamics->evaluate(phase.temperature, phase.absolute_pressure, composition);
            volumes[p] = mass / point.density;
            specific_volumes[p] = 1 / point.density;
        }
        else
        {
            volumes[p] = recovered_volumes[p];
            specific_volumes[p] = kinetic ? kinetic_specific_volume(phase, volumes[p]) : volumes[p] / mass;
        }
        if (!std::isfinite(volumes[p]) || volumes[p] <= 0)
            throw std::invalid_argument("Native law input physical phase volume is not representable.");
        if (gas)
        {
            if (capillary.empty())
                gas_volume += volumes[p];
            else
                capillary_gas_volume += volumes[p];
        }
        else
        {
            liquid_concentrations = qbmm_phase_concentrations(phase.moles, volumes[p]);
            liquid_temperature = phase.temperature;
        }
    }
    if (!capillary.empty())
        gas_volume = capillary_gas_volume.value();
    for (std::size_t p = 0; p < families.size(); ++p)
    {
        const auto active = [&](const auto& law) { return active_gate(p, law); };
        if (!families[p] || std::ranges::none_of(families[p]->closure_versions().laws, active))
            continue;
        const auto& family = *families[p];
        const auto& phase = cell.phases.at(p);
        const auto view = kinetic_cell_view(family, cell, p);
        const auto quadrature = invert_qbmm_moments(qbmm_cell_moments(family, view));
        const std::optional<double> specific_volume =
            volumes[p] > 0 ? std::optional<double>(specific_volumes[p]) : std::nullopt;
        const auto drift = mean_drift_velocity(cell, p);
        const QbmmGeometryView geometry = !capillary.empty() && capillary[p]
                                              ? qbmm_geometry(*capillary[p], bulk_volume_m3)
                                              : qbmm_geometry(family, view, bulk_volume_m3, specific_volume);
        const auto inputs = make_qbmm_law_inputs(family,
            {quadrature, geometry, phase.moles, bulk_volume_m3, volumes[p], phase.absolute_pressure, phase.temperature,
                time_step_s,
                (kinetic ? kinetic_gas_fraction(cell, recovered_volumes, bulk_volume_m3) : gas_volume / bulk_volume_m3),
                liquid_concentrations, liquid_temperature,
                {drift.component(0), drift.component(1), drift.component(2)}});
        for (const auto& law : family.closure_versions().laws)
            if (active(law) && !evaluate_qbmm_applicability(law, inputs).gate_passed)
                throw std::invalid_argument("Native QBMM family '" + family.population() + "' law '" + law.identity +
                                            "' is outside its declared applicability or lacks a required input.");
    }
}
} // namespace SimpleFluid::Reacting::qbmm_native_law_detail
