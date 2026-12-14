/** @file LowMachConservation.cc
 * @brief Collective physical conservation checks before low-Mach trial publication.
 */
#include "solvers/details/LowMachConservation.hh"

#include "FVM/ALEControlVolumeState.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/details/LowMachEqmomNative.hh"
#include "solvers/details/LowMachQbmmTransport.hh"
#include "solvers/details/LowMachSourceStage.hh"
#include "solvers/details/LowMachTurbulence.hh"
#include "solvers/details/LowMachVentedSurface.hh"
#include "solvers/details/LowMachViscousMomentum.hh"
#include "utils/details/Binary64Arithmetic.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <cmath>
#include <limits>

namespace SimpleFluid::Reacting::low_mach_detail
{
Solver::Vector stored_drift_momentum(const Solver::CellState& cell, size_t phase, double mass)
{
    if (!cell.eqmom_kinetic_drift_momentum.empty() && cell.eqmom_kinetic_drift_momentum[phase])
        return *cell.eqmom_kinetic_drift_momentum[phase];
    if (!cell.qbmm_kinetic_closure.empty() && cell.qbmm_kinetic_closure[phase])
        return cell.qbmm_kinetic_closure[phase]->drift_momentum;
    return cell.drift_velocity[phase] * mass;
}
} // namespace SimpleFluid::Reacting::low_mach_detail

namespace SimpleFluid::Reacting
{
using low_mach_detail::add_product;
using low_mach_detail::check;
using low_mach_detail::fractions;
using low_mach_detail::LO;
using low_mach_detail::NativeSum;
using low_mach_detail::phase_mass;
using low_mach_detail::stored_drift_momentum;

LowMachMixtureSolver::Implementation::ConservationLedger::ConservationLedger(Inputs ledger_inputs)
    : inputs(ledger_inputs), mesh(*inputs.flow.mesh), nc(inputs.accepted.cells.size()), np(inputs.flow.eos.size()),
      ns(inputs.flow.eos.front()->catalog().species().size())
{
}

void LowMachMixtureSolver::Implementation::ConservationLedger::validate()
{
    collective_detail::collective_local_validation(
        mesh, "Low-Mach physical caloric ledger", [this] { accumulate_owned(); });
    validate_mass_and_energy();
    validate_qbmm_shape();
    eqmom_native_detail::validate_moment_budget(mesh, inputs.flow.options, inputs.accepted, inputs.trial,
        inputs.eqmom_sources, inputs.result.eqmom_beta_projection, inputs.result.eqmom_escape);
    validate_population_numbers();
    validate_species();
    validate_momentum();
}

void LowMachMixtureSolver::Implementation::ConservationLedger::accumulate_owned()
{
    const auto& accepted = inputs.accepted;
    const auto& trial = inputs.trial;
    const auto sources = inputs.sources;
    auto& result = inputs.result;
    old_species.resize(ns);
    new_species.resize(ns);
    source_species.resize(ns);
    result.population_number_errors.assign(np, 0);
    result.species_errors.resize(ns);
    for (size_t c = 0; c < nc; ++c)
    {
        detail::CompensatedSum<double> cell_source_caloric;
        for (size_t a = 0; a < np; ++a)
        {
            const double ma = phase_mass(accepted.cells[c].phases[a]), mn = phase_mass(trial.cells[c].phases[a]);
            const auto old_drift = stored_drift_momentum(accepted.cells[c], a, ma);
            const auto new_drift = stored_drift_momentum(trial.cells[c], a, mn);
            for (size_t component = 0; component < 3; ++component)
                momentum_operand_scale.component(component) +=
                    ma * std::abs(accepted.cells[c].velocity.component(component)) +
                    mn * std::abs(trial.cells[c].velocity.component(component)) +
                    std::abs(old_drift.component(component)) + std::abs(new_drift.component(component));
            old_mass += ma;
            new_mass += mn;
            for (size_t axis = 0; axis < momentum_change.size(); ++axis)
            {
                add_product(momentum_change[axis], mn, trial.cells[c].velocity.component(axis));
                add_product(momentum_change[axis], -ma, accepted.cells[c].velocity.component(axis));
                momentum_change[axis] += new_drift.component(axis);
                momentum_change[axis] += -old_drift.component(axis);
            }
            const auto& old_phase = accepted.cells[c].phases[a];
            const auto& new_phase = trial.cells[c].phases[a];
            if (inputs.capillary || inputs.sectional_thermal)
            {
                caloric_storage_scale += inputs.old_caloric_scales[c][a];
                caloric_storage_scale += inputs.new_caloric_scales[c][a];
            }
            else if (ma > 0)
                caloric_storage_scale +=
                    ma * old_phase.temperature *
                    old_phase.thermodynamics
                        ->evaluate(old_phase.temperature, old_phase.absolute_pressure, fractions(old_phase))
                        .internal_energy_temperature;
            if (!inputs.capillary && !inputs.sectional_thermal && mn > 0)
                caloric_storage_scale +=
                    mn * new_phase.temperature *
                    new_phase.thermodynamics
                        ->evaluate(new_phase.temperature, new_phase.absolute_pressure, fractions(new_phase))
                        .internal_energy_temperature;
            const double source_energy =
                (inputs.sectional_thermal ? inputs.eqmom_source_energy[c][a] : 0.) +
                (inputs.thermal_batch
                        ? (inputs.sectional_thermal ? 0. : inputs.thermal_evaluations[c].applied_phase_energy[a])
                        : source_stage_detail::energy_packet(sources, c, a));
            detail::CompensatedSum<double> source_mass;
            if (!sources.empty() && !sources[c].species_moles.empty())
                for (size_t species = 0; species < ns; ++species)
                    detail::binary64::append_product(source_mass, sources[c].species_moles[a][species],
                        inputs.flow.eos[a]->catalog().species()[species].molarMass);
            const double reference =
                ma > 0 ? old_phase.internal_energy / ma : (mn > 0 ? new_phase.internal_energy / mn : 0);
            cell_source_caloric += source_energy;
            for (const double part : source_mass.components())
                detail::binary64::append_product(cell_source_caloric, -part, reference);
            energy_operand_scale += std::abs(old_phase.internal_energy) + std::abs(new_phase.internal_energy) +
                                    std::abs(source_energy) + std::abs(source_mass.value() * reference);
            old_energy += accepted.cells[c].phases[a].internal_energy;
            new_energy += trial.cells[c].phases[a].internal_energy;
            external_energy += source_energy;
            for (size_t s = 0; s < ns; ++s)
            {
                old_species[s] += accepted.cells[c].phases[a].moles[s];
                new_species[s] += trial.cells[c].phases[a].moles[s];
                if (!sources.empty() && !sources[c].species_moles.empty())
                {
                    source_species[s] += sources[c].species_moles[a][s];
                    external_mass +=
                        sources[c].species_moles[a][s] * inputs.flow.eos[a]->catalog().species()[s].molarMass;
                }
            }
        }
        const double cell_wall_heat = inputs.wall_energy.empty() ? 0.0 : inputs.wall_energy[c];
        if (cell_wall_heat != 0.0)
        {
            cell_source_caloric += cell_wall_heat;
            energy_operand_scale += std::abs(cell_wall_heat);
            wall_heat_added_local += cell_wall_heat;
        }
        const double cell_turb_heat = inputs.turb_energy.empty() ? 0.0 : inputs.turb_energy[c];
        if (cell_turb_heat != 0.0)
            energy_operand_scale += std::abs(cell_turb_heat);
        caloric_source_scale += std::abs(cell_source_caloric.value());
        if (!sources.empty())
            for (size_t axis = 0; axis < external_momentum.size(); ++axis)
            {
                if (!inputs.balanced_forcing)
                {
                    const double impulse = sources[c].momentum.component(axis);
                    external_momentum[axis] += impulse;
                    momentum_change[axis] += -impulse;
                }
                if (inputs.split_impulse)
                {
                    const auto& parts = sources[c].impulse_parts.value();
                    body_momentum[axis] += parts.body.component(axis);
                    other_momentum[axis] += parts.other.component(axis);
                    if (inputs.balanced_forcing)
                    {
                        momentum_change[axis] += -parts.body.component(axis);
                        momentum_change[axis] += -parts.other.component(axis);
                    }
                }
            }
    }
}

void LowMachMixtureSolver::Implementation::ConservationLedger::validate_mass_and_energy()
{
    auto& result = inputs.result;
    const auto& escaped = inputs.escaped;
    const double old_mass_global = inputs.flow.sum(old_mass), new_mass_global = inputs.flow.sum(new_mass);
    result.mass_error = new_mass_global - old_mass_global - inputs.flow.sum(external_mass) + escaped.mass;
    const double energy_global = inputs.flow.sum(static_cast<double>(old_energy.value()));
    const double new_energy_global = inputs.flow.sum(static_cast<double>(new_energy.value()));
    const double wall_heat_global = inputs.flow.sum(static_cast<double>(wall_heat_added_local.value()));
    result.internal_energy_error = new_energy_global - energy_global -
                                   inputs.flow.sum(static_cast<double>(external_energy.value())) - wall_heat_global -
                                   result.pressure_work - result.empty_phase_energy_roundoff + escaped.energy;
    check(std::abs(result.mass_error) <=
              inputs.flow.options.conservation_relative_tolerance * std::max(old_mass_global, new_mass_global),
        "Low-Mach physical mass budget failed.");
    result.caloric_energy_scale =
        inputs.flow.sum(static_cast<double>(caloric_storage_scale.value() + caloric_source_scale.value())) +
        inputs.caloric_transport_magnitude + inputs.phase_work_magnitude + inputs.turb_fourier_exchange_j;
    const double operands = inputs.flow.sum(static_cast<double>(energy_operand_scale.value())) +
                            inputs.energy_transport_operand_magnitude + inputs.phase_work_magnitude +
                            std::abs(result.empty_phase_energy_roundoff) + std::abs(escaped.energy) +
                            inputs.turb_fourier_exchange_j;
    const double ranks = mesh.owned_cell_map()->getComm()->getSize();
    result.internal_energy_roundoff_bound = (64 + 2 * ranks) * std::numeric_limits<double>::epsilon() * operands +
                                            result.conditioned_raw_energy_roundoff_bound;
    const double physical_budget = inputs.flow.options.conservation_relative_tolerance * result.caloric_energy_scale;
    check(std::isfinite(physical_budget) && physical_budget > 0 && std::isfinite(result.internal_energy_roundoff_bound),
        "Low-Mach caloric energy scales are invalid.");
    check(result.internal_energy_roundoff_bound <= 0.25 * physical_budget,
        "Low-Mach energy reference is too poorly conditioned for the requested caloric accuracy.");
    check(std::abs(result.internal_energy_error) <= physical_budget + result.internal_energy_roundoff_bound,
        "Low-Mach physical internal-energy/work budget failed.");
}

void LowMachMixtureSolver::Implementation::ConservationLedger::validate_qbmm_shape()
{
    const auto& qbmm_families = inputs.flow.options.qbmm_families;
    for (size_t a = 0; a < qbmm_families.size(); ++a)
        if (qbmm_families[a])
        {
            std::array<double, 4> local{}, global{};
            std::array<double, 2> local_units{}, global_units{};
            std::array<qbmm_detail::StockBudget, 2> shape_budget;
            collective_detail::collective_local_validation(mesh, "QBMM final physical shape-budget operands",
                [this, a, &shape_budget]
                {
                    for (size_t c = 0; c < nc; ++c)
                    {
                        const auto old_shape = *inputs.accepted.cells[c].qbmm_shape[a];
                        const auto new_shape = *inputs.trial.cells[c].qbmm_shape[a];
                        const auto source_shape = source_stage_detail::shape_packet(inputs.sources, c, a);
                        shape_budget[0].add({new_shape.H2, -old_shape.H2, -source_shape.H2});
                        shape_budget[1].add({new_shape.H3, -old_shape.H3, -source_shape.H3});
                    }
                });
            transport_consistency_detail::sum_qbmm_stock_budgets(
                *mesh.owned_cell_map()->getComm(), shape_budget, local_units, global_units, local, global);
            for (size_t k = 0; k < 2; ++k)
                check(qbmm_detail::budget_error(
                          global[2 * k], global[2 * k + 1], inputs.flow.options.conservation_relative_tolerance) <= 1,
                    "Low-Mach physical QBMM shape/source budget failed.");
        }
}

void LowMachMixtureSolver::Implementation::ConservationLedger::validate_population_numbers()
{
    auto& result = inputs.result;
    for (size_t a = 0; a < np; ++a)
        if (inputs.flow.options.phase_roles[a].role == PhaseRole::DispersedGas)
        {
            detail::CompensatedSum<double> old_count, new_count, count_source, signed_residual;
            collective_detail::collective_local_validation(mesh, "Population number budget operands",
                [this, a, &old_count, &new_count, &count_source, &signed_residual]
                {
                    for (size_t c = 0; c < nc; ++c)
                    {
                        const double old_number = *inputs.accepted.cells[c].phase_numbers[a];
                        const double new_number = *inputs.trial.cells[c].phase_numbers[a];
                        const double change = source_stage_detail::number_packet(inputs.sources, c, a);
                        old_count += old_number;
                        new_count += new_number;
                        count_source += change;
                        // Retain small-cell cancellations before any positive total is narrowed or reduced.
                        detail::CompensatedSum<double> cell_residual;
                        cell_residual += new_number;
                        cell_residual += -static_cast<double>(old_number);
                        cell_residual += -static_cast<double>(change);
                        signed_residual.append(cell_residual);
                    }
                    check(std::isfinite(old_count.value()) && std::isfinite(new_count.value()) &&
                              std::isfinite(count_source.value()) && std::isfinite(signed_residual.value()),
                        "Population number budget overflow.");
                });
            const double before = inputs.flow.sum(static_cast<double>(old_count.value())),
                         after = inputs.flow.sum(static_cast<double>(new_count.value())),
                         change = inputs.flow.sum(static_cast<double>(count_source.value()));
            const double escaped_count =
                !result.eqmom_escape.empty() && result.eqmom_escape[a] ? result.eqmom_escape[a]->count : 0.;
            NativeSum count_error;
            count_error += inputs.flow.sum(static_cast<double>(signed_residual.value()));
            count_error += escaped_count;
            const double error = count_error.value();
            check(std::isfinite(before) && std::isfinite(after) && std::isfinite(change) && std::isfinite(error),
                "Global population number budget overflow.");
            result.population_number_errors[a] = error;
            check(std::abs(error) <= inputs.flow.options.conservation_relative_tolerance *
                                         std::max({before, after, std::abs(change), escaped_count}),
                "Low-Mach physical population number budget failed.");
        }
}

void LowMachMixtureSolver::Implementation::ConservationLedger::validate_species()
{
    auto& result = inputs.result;
    const auto& escaped = inputs.escaped;
    for (size_t s = 0; s < ns; ++s)
    {
        const double old_n = inputs.flow.sum(old_species[s]), new_n = inputs.flow.sum(new_species[s]),
                     delta = inputs.flow.sum(source_species[s]);
        const double escaped_moles = escaped.moles.empty() ? 0. : escaped.moles[s];
        result.species_errors[s] = new_n - old_n - delta + escaped_moles;
        check(std::abs(result.species_errors[s]) <=
                  inputs.flow.options.conservation_relative_tolerance *
                      std::max({old_n, new_n, std::abs(delta), escaped_moles, std::numeric_limits<double>::min()}),
            "Low-Mach physical species budget failed.");
    }
}

void LowMachMixtureSolver::Implementation::ConservationLedger::validate_momentum()
{
    auto& result = inputs.result;
    const auto& escaped = inputs.escaped;
    // Narrow once at the interface to the collective momentum ledger.
    std::array<double, 25> local_budget{}, budget{};
    collective_detail::collective_local_validation(mesh, "Physical momentum balance operands",
        [this, &local_budget]
        {
            accumulate_reynolds_impulse();
            for (size_t axis = 0; axis < 3; ++axis)
            {
                if (inputs.balanced_forcing)
                {
                    external_momentum[axis].append(body_momentum[axis]);
                    external_momentum[axis].append(other_momentum[axis]);
                }
                momentum_change[axis].append(inputs.pressure_debit[axis]);
                for (const double part : inputs.wall_ledger.impulse[axis].components())
                    momentum_change[axis] += -part;
                for (const double part : inputs.local_reynolds_impulse[axis].components())
                    momentum_change[axis] += -part;
                local_budget[axis] = static_cast<double>(momentum_change[axis].value());
                local_budget[3 + axis] = static_cast<double>(external_momentum[axis].value());
                const auto debit = inputs.pressure_debit[axis].value();
                local_budget[6 + axis] = debit == 0 ? 0. : static_cast<double>(-debit);
                local_budget[9 + axis] = momentum_operand_scale.component(axis);
                local_budget[12 + axis] = static_cast<double>(body_momentum[axis].value());
                local_budget[15 + axis] = static_cast<double>(other_momentum[axis].value());
                local_budget[18 + axis] = inputs.wall_ledger.impulse[axis].value();
                local_budget[21 + axis] = inputs.wall_ledger.magnitude[axis].value();
            }
            local_budget[24] = inputs.wall_ledger.work.value();
            check(std::ranges::all_of(local_budget, [](double value) { return std::isfinite(value); }),
                "Physical momentum balance operands are not representable.");
        });
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, static_cast<int>(budget.size()),
        local_budget.data(), budget.data());
    check(std::ranges::all_of(budget, [](double value) { return std::isfinite(value); }),
        "Global physical momentum impulses or inventory are not representable.");
    result.moving_wall_viscous_work_J = budget[24];
    for (size_t axis = 0; axis < 3; ++axis)
    {
        if (inputs.split_impulse)
        {
            if (!result.impulse_parts)
                result.impulse_parts.emplace(ExternalImpulseParts{});
            result.impulse_parts->body.component(axis) = budget[12 + axis];
            result.impulse_parts->other.component(axis) = budget[15 + axis];
        }
        const double escape_impulse = escaped.momentum.component(axis);
        result.momentum_error.component(axis) = budget[axis] + escape_impulse;
        result.external_impulse.component(axis) = budget[3 + axis];
        result.pressure_impulse.component(axis) = budget[6 + axis];
        result.wall_viscous_impulse.component(axis) = budget[18 + axis];
        const double scale = std::max({std::abs(budget[3 + axis]), std::abs(budget[6 + axis]), budget[9 + axis],
            budget[21 + axis], std::abs(escape_impulse), std::numeric_limits<double>::min()});
        check(std::isfinite(scale) && std::abs(result.momentum_error.component(axis)) <=
                                          inputs.flow.options.conservation_relative_tolerance * scale,
            "Low-Mach physical momentum budget failed.");
    }
}

void LowMachMixtureSolver::Implementation::ConservationLedger::accumulate_reynolds_impulse()
{
    if (inputs.flow.turbulence)
    {
        for (size_t c = 0; c < nc; ++c)
        {
            const LO cell = static_cast<LO>(c);
            const double storage =
                (inputs.ale ? inputs.ale->new_cell_volumes()[cell] : mesh.cell_volume(cell)) * inputs.dt;
            const auto reynolds_force = inputs.flow.turbulence->reynolds_stress_force(cell);
            for (size_t axis = 0; axis < 3; ++axis)
            {
                add_product(inputs.local_reynolds_impulse[axis], reynolds_force.component(axis), storage);
                inputs.local_reynolds_scale += std::abs(reynolds_force.component(axis) * storage);
            }
        }
        momentum_operand_scale.x += inputs.local_reynolds_scale;
        momentum_operand_scale.y += inputs.local_reynolds_scale;
        momentum_operand_scale.z += inputs.local_reynolds_scale;
    }
}
} // namespace SimpleFluid::Reacting
