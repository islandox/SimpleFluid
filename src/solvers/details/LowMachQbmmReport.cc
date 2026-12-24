/** @file LowMachQbmmReport.cc
 * @brief Native endpoint diagnostics and retained QBMM provenance.
 */
#include "solvers/details/LowMachQbmmReport.hh"
#include "equations/CollectiveValidation.hh"
#include "MoM/quadratures/details/QbmmReportNumber.hh"
#include "geometry/GeometryEpoch.hh"
#include "geometry/GeometryExecutionGuard.hh"
#include "solvers/details/LowMachEqmomNativeThermal.hh"
#include "solvers/details/LowMachMixtureSolverInternal.hh"
#include "solvers/details/LowMachQbmmControllerRestart.hh"
#include "solvers/details/LowMachQbmmLawInputs.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "solvers/details/LowMachQbmmTransport.hh"
#include "utils/CompensatedSum.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <utility>
#include <variant>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace qbmm_report_detail
{
using low_mach_detail::Solver;

std::map<std::string, double> qbmm_declared_elements(const SpeciesCatalog& catalog)
{
    std::map<std::string, double> elements;
    for (const auto& species : catalog.species())
        for (const auto& entry : species.elements)
            elements.try_emplace(entry.first, 0);
    return elements;
}

Solver::QbmmBalances qbmm_balance_diagnostics(const Solver::Diagnostics& stats)
{
    Solver::QbmmBalances balances;
    balances.mass_defect_kg = stats.mass_error;
    balances.internal_energy_defect_j = stats.internal_energy_error;
    balances.pressure_work_j = stats.pressure_work;
    balances.energy_roundoff_bound_j = stats.internal_energy_roundoff_bound;
    balances.species_defects_mol = stats.species_errors;
    return balances;
}

std::optional<Solver::QbmmBalances> qbmm_archived_native_balances(const Solver::Diagnostics& stats)
{
    if (stats.correctors == 0)
        return std::nullopt;
    auto balances = qbmm_balance_diagnostics(stats);
    balances.material_basis = Solver::QbmmMaterialBalanceBasis::ArchivedNativeDefect;
    return balances;
}
} // namespace qbmm_report_detail

namespace
{
using low_mach_detail::acceleration_vector;
using low_mach_detail::add_product;
using low_mach_detail::check;
using low_mach_detail::fractions;
using low_mach_detail::LO;
using low_mach_detail::phase_mass;
using low_mach_detail::PlanarWallInterval;
using low_mach_detail::Solver;
using qbmm_report_detail::qbmm_balance_diagnostics;
using ReportSum = detail::CompensatedSum<double>;

enum MaterialOperand : std::size_t
{
    defect,
    old_inventory,
    new_inventory,
    gross_external,
    net_external,
    operand_count
};
using MaterialSums = std::array<ReportSum, operand_count>;

double qbmm_check_material_budget(
    const MaterialSums& sums, double relative_tolerance, double roundoff_tolerance, const char* message)
{
    const double before = sums[old_inventory].value(), after = sums[new_inventory].value(),
                 external = sums[gross_external].value(), residual = sums[defect].value();
    const auto physical_budget = relative_tolerance * std::max({before, after, external});
    const auto roundoff_budget = roundoff_tolerance * (before + after + external);
    check(std::isfinite(residual) && std::isfinite(physical_budget) && std::isfinite(roundoff_budget) &&
              std::abs(residual) <= physical_budget + roundoff_budget,
        message);
    return residual;
}

double qbmm_report_quotient(double numerator, double denominator, const char* message)
{
    check(std::isfinite(denominator) && denominator > 0, message);
    const double value = numerator / denominator;
    check(std::isfinite(value) && (value != 0 || numerator == 0), message);
    return value;
}

double qbmm_report_phase_mass(const PhaseThermalState& phase)
{
    const auto mass = phase_mass(phase);
    check(std::isfinite(mass) &&
              (mass > 0 || (mass == 0 && std::ranges::all_of(phase.moles, [](double value) { return value == 0; }))),
        "QBMM report phase mass is not representable.");
    return mass;
}

double qbmm_report_mass_moment_density(double fraction, int exponent)
{
    constexpr auto unavailable = std::numeric_limits<double>::quiet_NaN();
    const auto density = std::scalbn(fraction, exponent);
    if (!std::isfinite(density) || density <= 0)
        return unavailable;
    const double represented_fraction = std::scalbn(density, -exponent);
    return std::abs((represented_fraction - fraction) / fraction) <= qbmm_reconstruction_tolerance ? density
                                                                                                   : unavailable;
}

Solver::QbmmCellFamilyReport qbmm_cell_report(const Solver::Options& options, const QbmmPopulationSchema& family,
    const Solver::CellState& cell, std::size_t phase_index, double phase_mass, double bulk_volume,
    std::optional<QbmmCapillaryFamilyState>* capillary_sample)
{
    Solver::QbmmCellFamilyReport report;
    const auto& phase = cell.phases[phase_index];
    const auto& number = cell.phase_numbers[phase_index].value();
    const auto& shape = cell.qbmm_shape[phase_index].value();
    const QbmmCellView view{
        family.population(), family.catalog().fingerprint(), phase.moles, number, shape, family.fingerprint()};
    report.species_moles = phase.moles;
    report.moments = qbmm_cell_moments(family, view);
    report.quadrature = invert_qbmm_moments(report.moments);
    report.absolute_pressure_pa = phase.absolute_pressure;
    report.phase_internal_energy_j = phase.internal_energy;
    report.phase_mass_kg = phase_mass;
    report.bulk_mass_density_kg_per_m3 =
        qbmm_report_quotient(phase_mass, bulk_volume, "QBMM report bulk mass contribution is not representable.");
    report.bulk_concentration_mol_per_m3.reserve(phase.moles.size());
    for (double moles : phase.moles)
        report.bulk_concentration_mol_per_m3.push_back(
            qbmm_report_quotient(moles, bulk_volume, "QBMM report bulk molar concentration is not representable."));
    // Form the power and the quotient at bounded scale. The exponent can exceed binary64 range
    // even when the dimensionless moments and physical endpoint are valid.
    int scale_exponent, volume_exponent;
    const auto scale_fraction = std::frexp(family.mass_scale_kg(), &scale_exponent);
    const auto volume_fraction = std::frexp(bulk_volume, &volume_exponent);
    double scale_fraction_power = 1;
    for (std::size_t k = 0; k < report.moments.size(); ++k)
    {
        if (const auto moment = report.moments[k]; moment != 0)
        {
            int moment_exponent;
            const auto moment_fraction = std::frexp(moment, &moment_exponent);
            report.mass_moment_density_si[k] =
                qbmm_report_mass_moment_density(scale_fraction_power * moment_fraction / volume_fraction,
                    static_cast<int>(k) * scale_exponent + moment_exponent - volume_exponent);
        }
        scale_fraction_power *= scale_fraction;
    }
    std::optional<double> specific_volume;
    if (options.qbmm_model.capillarity && number > 0)
    {
        auto& diagnostics = report.capillary.emplace(LowMachMixtureSolver::QbmmCellCapillaryReport{});
        diagnostics.carrier_pressure_pa = phase.absolute_pressure;
        diagnostics.active_atoms = report.quadrature.active_atoms;
        diagnostics.conserved_energy_j = phase.internal_energy;
    }
    const bool capillary = qbmm_detail::active_capillary_family(options, phase_index);
    if (capillary)
    {
        auto solved = qbmm_native_law_detail::capillary_family(
            options, cell, phase_index, phase.temperature, phase.absolute_pressure);
        report.phase_volume_m3 = solved.total_volume_m3;
        report.geometry = qbmm_geometry(solved, bulk_volume);
        if (report.capillary)
        {
            auto& diagnostics = *report.capillary;
            diagnostics.surface_tension_N_per_m = solved.surface_tension_N_per_m;
            diagnostics.d_surface_tension_dT_N_per_m_K = solved.d_surface_tension_dT_N_per_m_K;
            diagnostics.gas_internal_energy_j = solved.total_internal_energy_J;
            diagnostics.minimum_stability_margin = solved.minimum_stability_margin;
            for (unsigned a = 0; a < solved.active_atoms; ++a)
            {
                const auto& node = solved.nodes[a];
                diagnostics.nodes[a] = {node.count, node.mass_kg, node.absolute_pressure_pa, node.laplace_pressure_pa,
                    node.radius_m, node.diameter_m, node.volume_m3, node.area_m2, node.point.density,
                    node.stability_margin};
            }
        }
        if (capillary_sample)
            capillary_sample->emplace(std::move(solved));
    }
    if (number > 0)
    {
        double density;
        if (capillary)
            density = qbmm_report_quotient(
                phase_mass, report.phase_volume_m3, "QBMM report capillary phase density is not representable.");
        else
        {
            const auto point =
                phase.thermodynamics->evaluate(phase.temperature, phase.absolute_pressure, fractions(phase));
            density = point.density;
            if (report.capillary)
                report.capillary->gas_internal_energy_j = phase_mass * point.internal_energy;
        }
        report.phase_density_kg_per_m3 = density;
        report.temperature_K = phase.temperature;
        const bool kinetic = !cell.qbmm_kinetic_eos_volumes.empty();
        if (!capillary)
            report.phase_volume_m3 =
                kinetic ? cell.qbmm_kinetic_eos_volumes.at(phase_index)
                        : qbmm_report_quotient(phase_mass, density, "QBMM report phase volume is not representable.");
        report.phase_fraction = qbmm_report_quotient(
            report.phase_volume_m3, bulk_volume, "QBMM report phase fraction is not representable.");
        if (!capillary)
            specific_volume =
                kinetic ? qbmm_native_law_detail::kinetic_specific_volume(phase, report.phase_volume_m3)
                        : qbmm_report_quotient(1, density, "QBMM report phase specific volume is not representable.");
        auto& concentrations = report.phase_concentration_mol_per_m3.emplace();
        concentrations.reserve(phase.moles.size());
        for (double moles : phase.moles)
            concentrations.push_back(qbmm_report_quotient(
                moles, report.phase_volume_m3, "QBMM report phase molar concentration is not representable."));
    }
    if (report.quadrature.valid())
    {
        if (!capillary)
        {
            report.geometry = qbmm_geometry(family, view, bulk_volume, specific_volume);
            if (report.capillary)
            {
                // An identically zero law uses the common-pressure geometry and caloric state.
                auto& diagnostics = *report.capillary;
                diagnostics.minimum_stability_margin = 1.;
                const auto& geometry = *report.geometry;
                const double density = *report.phase_density_kg_per_m3;
                for (unsigned a = 0; a < diagnostics.active_atoms; ++a)
                {
                    const double mass = geometry.mass_kg_per_bubble[a], diameter = geometry.diameter_m[a];
                    diagnostics.nodes[a] = {report.quadrature.atoms[a].count, mass, phase.absolute_pressure, 0.,
                        geometry.radius_m[a], diameter, mass / density, std::numbers::pi * diameter * diameter, density,
                        1.};
                }
            }
        }
        report.closure_evaluated = number > 0;
    }
    return report;
}

void qbmm_update_aggregate(Solver::QbmmFamilyReport& family, const Solver::QbmmCellFamilyReport& cell)
{
    const auto& quadrature = cell.quadrature;
    ++family.inversion_counts[static_cast<std::size_t>(quadrature.status)];
    if (quadrature.status == InversionStatus::Absent)
        return;
    const auto& conditioning = quadrature.conditioning;
    const auto add_margin = [](std::optional<double>& current, double margin)
    {
        if (!current || std::isnan(margin) || margin < *current)
            current = margin;
    };
    add_margin(family.minimum_hankel_margin, conditioning.hankel_margin);
    add_margin(family.minimum_shifted_hankel_margin, conditioning.shifted_hankel_margin);
    if (cell.capillary)
        add_margin(family.minimum_capillary_stability_margin, cell.capillary->minimum_stability_margin);
    const auto add_magnitude = [](double& current, double residual)
    {
        const auto magnitude = std::abs(residual);
        if (std::isnan(magnitude) || magnitude > current)
            current = magnitude;
    };
    for (std::size_t k = 0; k < quadrature.reconstruction.absolute.size(); ++k)
    {
        auto& maximum = family.maximum_reconstruction;
        add_magnitude(maximum.absolute[k], quadrature.reconstruction.absolute[k]);
        add_magnitude(maximum.relative[k], quadrature.reconstruction.relative[k]);
    }
}

void qbmm_reduce_aggregate(const Teuchos::Comm<int>& comm, Solver::QbmmFamilyReport& family)
{
    if (comm.getSize() == 1)
        return;
    auto counts = family.inversion_counts;
    Teuchos::reduceAll(
        comm, Teuchos::REDUCE_SUM, static_cast<int>(counts.size()), counts.data(), family.inversion_counts.data());
    for (std::size_t i = 0; i < family.applicability_counts.size(); ++i)
    {
        const auto local_counts = family.applicability_counts[i];
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, static_cast<int>(local_counts.size()), local_counts.data(),
            family.applicability_counts[i].data());
        const auto local_failures = family.applicability_gate_failures[i];
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &local_failures, &family.applicability_gate_failures[i]);
    }
    // Max over negated margins and residual magnitudes. Keep empty and unavailable distinct, and use
    // an ordered value for unavailable so the reduction does not depend on MPI's NaN behavior.
    constexpr auto infinity = std::numeric_limits<double>::infinity();
    const auto encode = [=](double value) { return std::isnan(value) ? infinity : value; };
    const auto decode = [=](double value)
    { return value == infinity ? std::numeric_limits<double>::quiet_NaN() : value; };
    std::array<double, 11> local{encode(-family.minimum_hankel_margin.value_or(infinity)),
        encode(-family.minimum_shifted_hankel_margin.value_or(infinity)),
        -family.minimum_capillary_stability_margin.value_or(infinity)};
    std::array<double, 11> global{};
    auto& maximum = family.maximum_reconstruction;
    for (std::size_t k = 0; k < maximum.absolute.size(); ++k)
    {
        local[3 + k] = encode(maximum.absolute[k]);
        local[7 + k] = encode(maximum.relative[k]);
    }
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, static_cast<int>(local.size()), local.data(), global.data());
    if (global[0] != -infinity)
        family.minimum_hankel_margin = -decode(global[0]);
    if (global[1] != -infinity)
        family.minimum_shifted_hankel_margin = -decode(global[1]);
    if (global[2] != -infinity)
        family.minimum_capillary_stability_margin = -global[2];
    for (std::size_t k = 0; k < maximum.absolute.size(); ++k)
    {
        maximum.absolute[k] = decode(global[3 + k]);
        maximum.relative[k] = decode(global[7 + k]);
    }
}

void qbmm_report_applicability(const QbmmPopulationSchema& schema, const Solver::CellState& state,
    std::size_t phase_index, double bulk_volume, double gas_fraction, std::optional<double> duration,
    Solver::QbmmCellFamilyReport& report, Solver::QbmmFamilyReport& aggregate, const QbmmBulkGasPoolState* pool,
    const QbmmCapillaryFamilyState* capillary)
{
    if (aggregate.law_metadata.empty())
        return;
    std::optional<std::vector<double>> liquid_concentrations;
    std::optional<double> liquid_temperature;
    const bool needs_liquid = std::ranges::any_of(aggregate.law_metadata, qbmm_uses_carrier_liquid);
    const auto liquid_index = needs_liquid ? qbmm_native_law_detail::carrier_liquid_index(state.phases) : std::nullopt;
    if (liquid_index)
    {
        const auto& liquid = state.phases[*liquid_index];
        const double mass = qbmm_report_phase_mass(liquid);
        if (mass > 0)
        {
            const auto point =
                liquid.thermodynamics->evaluate(liquid.temperature, liquid.absolute_pressure, fractions(liquid));
            const double volume = state.qbmm_kinetic_eos_volumes.empty()
                                      ? qbmm_report_quotient(mass, point.density,
                                            "QBMM applicability carrier-liquid volume is not representable.")
                                      : state.qbmm_kinetic_eos_volumes.at(*liquid_index);
            liquid_concentrations = qbmm_phase_concentrations(liquid.moles, volume);
            liquid_temperature = liquid.temperature;
        }
    }
    const auto drift = qbmm_native_law_detail::mean_drift_velocity(state, phase_index);
    const auto make_inputs = [&](std::optional<double> interval_duration)
    {
        QbmmFrozenLawState frozen{report.quadrature, report.geometry, report.species_moles, bulk_volume,
            report.phase_volume_m3, report.absolute_pressure_pa, report.temperature_K, interval_duration, gas_fraction,
            liquid_concentrations, liquid_temperature, {drift.component(0), drift.component(1), drift.component(2)}};
        frozen.capillary = capillary;
        if (pool && needs_liquid && !liquid_concentrations)
            frozen.carrier_liquid_volume_m3 = 0;
        return pool ? make_qbmm_law_inputs(schema, std::move(frozen), *pool)
                    : make_qbmm_law_inputs(schema, std::move(frozen));
    };
    const auto inputs = make_inputs(duration);
    for (std::size_t i = 0; i < aggregate.law_metadata.size(); ++i)
    {
        const auto& law = aggregate.law_metadata[i];
        auto evaluation = evaluate_qbmm_applicability(law, inputs);
        if (law.kind == QbmmLawKind::NodeSlip && report.kinetic_closure && report.kinetic_closure->active_atoms > 0)
        {
            const auto endpoint_inputs = make_inputs(std::nullopt);
            for (std::size_t atom = 0; atom < report.kinetic_closure->active_atoms; ++atom)
            {
                const double speed =
                    qbmm_native_law_detail::kinetic_speed(report.kinetic_closure->node_velocities[atom]);
                report.node_slip_applicability[atom] =
                    evaluate_qbmm_node_slip_applicability(law, endpoint_inputs, atom, speed);
            }
            evaluation = *report.node_slip_applicability[0];
            if (const auto& second = report.node_slip_applicability[1])
            {
                evaluation.applicable = evaluation.applicable && second->applicable;
                evaluation.gate_passed = evaluation.gate_passed && second->gate_passed;
                for (std::size_t r = 0; r < evaluation.ranges.size(); ++r)
                {
                    auto& first_range = evaluation.ranges[r];
                    const auto& second_range = second->ranges[r];
                    if (first_range.observed_minimum && second_range.observed_minimum)
                    {
                        first_range.observed_minimum =
                            std::min(*first_range.observed_minimum, *second_range.observed_minimum);
                        first_range.observed_maximum =
                            std::max(*first_range.observed_maximum, *second_range.observed_maximum);
                    }
                    if (first_range.status != QbmmRangeStatus::MissingInput &&
                        second_range.status != QbmmRangeStatus::WithinRange)
                        first_range.status = second_range.status;
                }
            }
        }
        const bool absent = report.quadrature.status == InversionStatus::Absent && law.requires_population;
        ++aggregate.applicability_counts[i][absent ? 2 : evaluation.applicable ? 0 : 1];
        if (!evaluation.gate_passed)
            ++aggregate.applicability_gate_failures[i];
        report.applicability.push_back(std::move(evaluation));
    }
}
template<size_t N> std::array<double, N> report_moments(const std::array<long double, N>& input)
{
    std::array<double, N> result;
    std::ranges::transform(input, result.begin(), [](auto value) { return qbmm_detail::diagnostic_double(value); });
    return result;
}

Solver::QbmmSourceReport qbmm_source_report(const Solver::QbmmSourceReceipt& receipt)
{
    Solver::QbmmSourceReport report{{}, receipt.final_count, receipt.final_moles, receipt.final_shape,
        receipt.family_fingerprint, report_moments(receipt.event_shape_change), receipt.substeps,
        receipt.pool_conversion_law_evaluated};
    report.events.reserve(receipt.events.size());
    for (const auto& event : receipt.events)
        report.events.push_back({event.population, event.provider, event.family_fingerprint, event.catalog_fingerprint,
            event.provider_revision, event.substep, event.duration, event.kind, event.donors, event.products,
            event.transfers, report_moments(event.gross_consumed), report_moments(event.gross_created),
            report_moments(event.moment_change),
            qbmm_detail::diagnostic_double(event.material_mass_change_over_scale)});
    return report;
}
} // namespace

std::shared_ptr<const LowMachMixtureSolver::QbmmIntervalReport> LowMachMixtureSolver::qbmm_interval(const Trial& trial)
{
    const auto& transport = trial.transport_snapshot();
    auto interval = std::make_shared<QbmmIntervalReport>();
    interval->preview_id = trial.preview_id;
    interval->transported_from_revision = transport.accepted_revision;
    interval->transported_from_generation = transport.accepted_generation;
    interval->transported_from_time = transport.accepted_time;
    interval->old_geometry_epoch = transport.old_geometry_epoch;
    interval->new_geometry_epoch = transport.new_geometry_epoch;
    interval->catalog_fingerprint = transport.schema_fingerprint;
    interval->time_step = transport.time_step;
    interval->source_stage = transport.stage;
    interval->local_receipts.reserve(trial.qbmm_cells.size());
    for (const auto& cell : trial.qbmm_cells)
    {
        auto& row = interval->local_receipts.emplace_back(cell.size());
        for (size_t phase = 0; phase < cell.size(); ++phase)
            if (cell[phase])
                row[phase] = qbmm_source_report(*cell[phase]);
    }
    interval->local_gross_events = trial.gross_events;
    interval->family_transport = trial.statistics.family_transport;
    interval->kinetic_substeps = trial.statistics.kinetic_substeps;
    interval->maximum_kinetic_cfl = trial.statistics.maximum_kinetic_cfl;
    interval->linear_substeps = trial.statistics.linear_substeps;
    interval->linear_stages = trial.statistics.linear_stages;
    interval->maximum_linear_cfl = trial.statistics.maximum_linear_cfl;
    interval->maximum_linear_stage_residual = trial.statistics.maximum_linear_stage_residual;
    interval->maximum_linear_step_residual = trial.statistics.maximum_linear_step_residual;
    interval->linear_upstream_returned_packets = trial.statistics.linear_upstream_returned_packets;
    if (interval->kinetic_substeps > 0 || interval->linear_substeps > 0)
        interval->local_face_transport = trial.phase_transport;
    if (interval->kinetic_substeps > 0)
        interval->local_kinetic_law_receipts = trial.kinetic_law_receipts;
    return interval;
}

std::shared_ptr<const LowMachMixtureSolver::QbmmPublication> LowMachMixtureSolver::prepare_qbmm_publication(
    const Trial& trial, const ControllerRestartDiagnostics* controller_diagnostics) const
{
    const bool bound_families = !d->options.qbmm_families.empty();
    const bool forced_planar =
        trial.ale_geometry && trial.statistics.body_acceleration_m_per_s2 && controller_diagnostics;
    if (!bound_families && !forced_planar)
        return {};
    check(!bound_families || trial.qbmm_balances.has_value(), "Native QBMM trial lacks physical report balances.");
    auto publication = std::make_shared<QbmmPublication>();
    publication->balances = trial.qbmm_balances;
    publication->history = QbmmReceiptHistory::Available;
    if (bound_families)
        publication->interval = qbmm_interval(trial);
    const bool capillary = d->options.qbmm_model.capillarity;
    if (capillary)
    {
        auto& volumes = publication->capillary_advected_material_volumes;
        volumes.reserve(trial.transport.cells.size());
        for (const auto& cell : trial.transport.cells)
        {
            auto& row = volumes.emplace_back();
            row.reserve(cell.phases.size());
            for (const auto& phase : cell.phases)
                row.push_back(phase.advected_material_volume);
        }
    }
    const bool forced =
        forced_planar ||
        ((uses_qbmm_explicit_transport(d->options.qbmm_model) || d->options.qbmm_bulk_gas_pool || capillary) &&
            trial.statistics.body_acceleration_m_per_s2.has_value());
    const bool axial_kinetic = qbmm_detail::uses_axial_kinetic_transport(d->options, *d->mesh);
    const bool planar_explicit = trial.ale_geometry && uses_qbmm_explicit_transport(d->options.qbmm_model);
    const bool tvd_mc = d->options.qbmm_model.linear_slope_limiter == QbmmModelOptions::LinearSlopeLimiter::TvdMc;
    const bool retains_controller = capillary || planar_explicit || d->options.qbmm_bulk_gas_pool ||
                                    ((axial_kinetic || tvd_mc) && controller_diagnostics);
    if (forced || (retains_controller && d->active_qbmm_controller))
    {
        check(controller_diagnostics && controller_diagnostics->saved && d->active_qbmm_controller,
            "QBMM publication requires diagnostics from the active reacting controller.");
        const auto& prepared = *controller_diagnostics->saved;
        check(prepared.correctors == trial.statistics.correctors &&
                  prepared.reaction_extents.size() == controller_diagnostics->reaction_count,
            "QBMM controller diagnostics differ from the accepted interval.");
        publication->controller_diagnostics = std::make_shared<const ReactingMixtureCoupler::Diagnostics>(prepared);
    }
    if (forced)
    {
        auto& interval = publication->forced_family_interval.emplace();
        interval.old_time = trial.transport.accepted_time;
        interval.time_step = trial.transport.time_step;
        std::array<ReportSum, 3> body, other;
        for (const auto& source : trial.sources)
        {
            const auto& parts = source.impulse_parts.value();
            for (size_t axis = 0; axis < 3; ++axis)
            {
                body[axis] += parts.body.component(axis);
                other[axis] += parts.other.component(axis);
            }
        }
        // Retain the three independent roundings entering the momentum reduction.
        for (size_t axis = 0; axis < 3; ++axis)
        {
            interval.local_body.component(axis) = body[axis].value();
            interval.local_other.component(axis) = other[axis].value();
            ReportSum external;
            external.append(body[axis]);
            external.append(other[axis]);
            interval.local_external.component(axis) = external.value();
        }
    }
    if (const auto& geometry = trial.ale_geometry)
        publication->planar_wall_interval =
            PlanarWallInterval{geometry->source.surface_elevation(), geometry->target_surface, geometry->time_step};
    return publication;
}

LowMachMixtureSolver::QbmmReport LowMachMixtureSolver::qbmm_report() const
{
    return qbmm_report_impl(nullptr);
}

LowMachMixtureSolver::QbmmReport LowMachMixtureSolver::qbmm_report(const Trial& trial) const
{
    return qbmm_report_impl(&trial);
}

LowMachMixtureSolver::QbmmReport LowMachMixtureSolver::qbmm_report_impl(const Trial* trial) const
{
    const auto& mesh = *d->mesh;
    QbmmReport report;
    report.family_transport = d->options.qbmm_model.family_transport;
    report.linear_slope_limiter = d->options.qbmm_model.linear_slope_limiter;
    if (d->options.qbmm_model.capillarity)
        report.capillary_energy_basis = d->options.qbmm_capillary_energy_basis;
    auto& provenance = report.provenance;
    const auto& catalog = d->eos.front()->catalog();
    const auto& families = d->options.qbmm_families;
    collective_detail::collective_local_validation(mesh, "Native QBMM report selection",
        [&]
        {
            check(d->initialized && !families.empty() && d->epoch == mesh_geometry_epoch(mesh),
                "QBMM reports require initialized state on the current accepted geometry.");
            if (trial)
            {
                check(trial->owner == this && trial->nonce == d->trial_nonce &&
                          trial->base_revision == d->accepted.revision &&
                          trial->logical_geometry == d->logical_geometry && trial->qbmm_balances.has_value(),
                    "QBMM report trial is foreign, stale or belongs to different geometry.");
                if (const auto& geometry = trial->ale_geometry)
                {
                    geometry->validate_maps(mesh);
                    const auto matches_owned = [&](const auto& saved, const auto& owned)
                    {
                        return owned.size() == mesh.num_owned_cells() && saved.size() == mesh.num_local_cells() &&
                               std::equal(owned.begin(), owned.end(), saved.begin());
                    };
                    check(geometry->owner == d->planar_owner && geometry->logical_geometry == d->logical_geometry &&
                              geometry->old_geometry_epoch == trial->transport.old_geometry_epoch &&
                              geometry->new_geometry_epoch == trial->geometry_epoch &&
                              geometry->new_geometry_epoch == trial->transport.new_geometry_epoch &&
                              matches_owned(geometry->old_volumes, trial->transport.old_control_volumes) &&
                              matches_owned(geometry->new_volumes, trial->transport.new_control_volumes),
                        "QBMM retained planar trial report lacks its certified geometry.");
                }
                provenance.kind = QbmmStateKind::Trial;
                provenance.origin = QbmmStateOrigin::Corrector;
                provenance.preview_id = trial->preview_id;
                if (trial->provider)
                    provenance.controller_configuration_signature = d->active_qbmm_controller;
                report.receipt_history = QbmmReceiptHistory::Available;
            }
            else
            {
                provenance.controller_configuration_signature = d->accepted_qbmm_controller;
                if (d->qbmm_publication)
                {
                    provenance.origin = d->qbmm_publication->origin;
                    provenance.archived_generation = d->qbmm_publication->archived_generation;
                    report.receipt_history = d->qbmm_publication->history;
                }
            }
        });
    const State& state = trial ? trial->candidate : d->accepted;
    provenance.revision = state.revision;
    provenance.generation = d->trial_nonce;
    provenance.geometry_epoch = trial ? trial->geometry_epoch : d->epoch;
    provenance.catalog_fingerprint = catalog.fingerprint();
    provenance.time = state.time;
    provenance.thermodynamic_pressure_pa = state.thermodynamic_pressure;
    collective_detail::require_uniform_value(mesh, static_cast<int>(provenance.kind), "QBMM report kind");
    collective_detail::require_uniform_value(mesh, static_cast<int>(provenance.origin), "QBMM report origin");
    collective_detail::require_uniform_value(mesh, static_cast<int>(report.receipt_history), "QBMM report history");
    collective_detail::require_uniform_value(mesh, provenance.generation, "QBMM report live generation");
    collective_detail::require_uniform_value(
        mesh, provenance.archived_generation.value_or(0), "QBMM report archive generation");
    collective_detail::require_uniform_value(mesh, int(provenance.controller_configuration_signature.has_value()),
        "QBMM report controller configuration presence");
    collective_detail::require_uniform_value(
        mesh, provenance.controller_configuration_signature.value_or(0), "QBMM report controller configuration");
    collective_detail::require_uniform_value(mesh, provenance.preview_id.value_or(0), "QBMM report trial selection");
    collective_detail::require_uniform_value(mesh, provenance.revision, "QBMM report revision");
    collective_detail::require_uniform_value(mesh, provenance.geometry_epoch, "QBMM report geometry epoch");
    collective_detail::require_uniform_value(mesh, provenance.time, "QBMM report time");
    collective_detail::require_uniform_value(mesh, provenance.thermodynamic_pressure_pa, "QBMM report pressure");
    collective_detail::collective_local_validation(mesh, "Native QBMM endpoint report",
        [&]
        {
            const auto execution = acquire_mesh_execution(mesh);
            check(d->epoch == mesh_geometry_epoch(mesh) && state.cells.size() == mesh.num_owned_cells() &&
                      (!trial || trial->transport.new_control_volumes.size() == state.cells.size()),
                "QBMM report requires the original owned cells and geometry.");
            qbmm_detail::validate_stamps(d->options, state);
            report.species_ids.reserve(catalog.species().size());
            for (const auto& species : catalog.species())
                report.species_ids.push_back(species.id);
            report.families.resize(families.size());
            for (std::size_t a = 0; a < families.size(); ++a)
                if (families[a])
                {
                    auto& aggregate = report.families[a].emplace();
                    aggregate.population = families[a]->population();
                    aggregate.stamp = state.qbmm_families[a].value();
                    aggregate.law_metadata = families[a]->closure_versions().laws;
                    aggregate.applicability_counts.resize(aggregate.law_metadata.size());
                    aggregate.applicability_gate_failures.resize(aggregate.law_metadata.size());
                }
            report.cells.resize(state.cells.size());
            const bool capillary = qbmm_detail::active_capillarity(d->options);
            const bool kinetic = uses_qbmm_kinetic_transport(d->options.qbmm_model);
            std::vector<std::optional<QbmmCapillaryFamilyState>> capillary_samples;
            if (capillary)
                capillary_samples.resize(families.size());
            const auto* interval = !trial && d->qbmm_publication ? d->qbmm_publication->interval.get() : nullptr;
            for (std::size_t c = 0; c < state.cells.size(); ++c)
            {
                auto& cell = report.cells[c];
                const auto local = static_cast<LO>(c);
                cell.geometry_cell_id = mesh.cell_geometry_global_id(local);
                cell.bulk_volume_m3 = trial ? trial->transport.new_control_volumes[c] : mesh.cell_volume(local);
                cell.mechanical_pressure_pa = state.cells[c].mechanical_pressure;
                cell.carrier_velocity = state.cells[c].velocity;
                check(std::isfinite(cell.bulk_volume_m3) && cell.bulk_volume_m3 > 0, "QBMM report needs bulk volume.");
                double gas_volume = 0, dispersed_volume = 0, passive_volume = 0, pool_volume = 0;
                ReportSum capillary_gas_volume, capillary_dispersed_volume, capillary_passive_volume;
                const auto& pool = d->options.qbmm_bulk_gas_pool;
                const auto& sectional_drift = state.cells[c].eqmom_kinetic_drift_momentum;
                ReportSum total_mass;
                std::array<ReportSum, 3> drift_momentum, absolute_momentum;
                cell.families.resize(families.size());
                if (kinetic)
                    qbmm_native_law_detail::validate_kinetic_closure(d->options, mesh, state.cells[c]);
                for (std::size_t a = 0; a < families.size(); ++a)
                {
                    const auto& phase = state.cells[c].phases[a];
                    const auto mass = qbmm_report_phase_mass(phase);
                    total_mass += mass;
                    for (std::size_t axis = 0; axis < 3; ++axis)
                    {
                        if (!sectional_drift.empty() && sectional_drift[a])
                            drift_momentum[axis] += sectional_drift[a]->component(axis);
                        else
                            add_product(drift_momentum[axis], mass, state.cells[c].drift_velocity[a].component(axis));
                        add_product(absolute_momentum[axis], mass, cell.carrier_velocity.component(axis));
                    }
                    if (mass > 0 && !cell.temperature_K)
                        cell.temperature_K = phase.temperature;
                    if (families[a])
                    {
                        cell.families[a] = qbmm_cell_report(d->options, *families[a], state.cells[c], a, mass,
                            cell.bulk_volume_m3, capillary_samples.empty() ? nullptr : &capillary_samples[a]);
                        auto& family_report = *cell.families[a];
                        if (pool && trial)
                            family_report.pool_conversion_law_evaluated =
                                trial->qbmm_cells.at(c).at(a)->pool_conversion_law_evaluated;
                        else if (pool && interval)
                            family_report.pool_conversion_law_evaluated =
                                interval->local_receipts.at(c).at(a)->pool_conversion_law_evaluated;
                        if (kinetic)
                        {
                            family_report.kinetic_closure = state.cells[c].qbmm_kinetic_closure[a];
                            if (family_report.kinetic_closure->active_atoms > 0)
                                family_report.mean_node_slip_m_per_s =
                                    qbmm_native_law_detail::mean_drift_velocity(state.cells[c], a);
                            qbmm_native_law_detail::accumulate_kinetic_drift(
                                *families[a], family_report.quadrature, *family_report.kinetic_closure, drift_momentum);
                        }
                        const double volume = family_report.phase_volume_m3;
                        if (family_report.capillary && (trial || interval))
                        {
                            const double advected =
                                trial ? trial->transport.cells.at(c).phases.at(a).advected_material_volume
                                      : d->qbmm_publication->capillary_advected_material_volumes.at(c).at(a);
                            family_report.capillary->work_volume_difference_m3 = volume - advected;
                        }
                        qbmm_update_aggregate(*report.families[a], family_report);
                        if (capillary)
                        {
                            capillary_gas_volume += volume;
                            capillary_dispersed_volume += volume;
                        }
                        else
                        {
                            gas_volume += volume;
                            dispersed_volume += volume;
                        }
                    }
                    else if (mass > 0 && phase.thermodynamics->kind() == EOSKind::Gas)
                    {
                        const bool sectional_capillary = eqmom_native_detail::active_capillary_family(d->options, a);
                        double volume;
                        if (sectional_capillary && kinetic)
                            volume = state.cells[c].qbmm_kinetic_eos_volumes[a];
                        else if (sectional_capillary)
                            volume = eqmom_native_detail::sample_accepted_phase(state.cells[c], d->options, a).volume;
                        else
                        {
                            const auto point = phase.thermodynamics->evaluate(
                                phase.temperature, phase.absolute_pressure, fractions(phase));
                            volume = qbmm_report_quotient(
                                mass, point.density, "QBMM report gas phase volume is not representable.");
                        }
                        if (capillary)
                        {
                            capillary_gas_volume += volume;
                            capillary_passive_volume += volume;
                        }
                        else
                        {
                            gas_volume += volume;
                            if (pool && pool->phase_index() == a)
                                pool_volume = volume;
                            else if (d->options.phase_roles[a].role == PhaseRole::DispersedGas)
                                dispersed_volume += volume;
                            else
                                passive_volume += volume;
                        }
                    }
                }
                if (capillary)
                {
                    gas_volume = capillary_gas_volume.value();
                    dispersed_volume = capillary_dispersed_volume.value();
                    passive_volume = capillary_passive_volume.value();
                }
                const double mass = total_mass.value();
                check(std::isfinite(mass) && mass > 0,
                    "QBMM report barycentric velocity requires positive finite mixture mass.");
                cell.mixture_density_kg_per_m3 = qbmm_report_quotient(
                    mass, cell.bulk_volume_m3, "QBMM report mixture density is not representable.");
                cell.gas_volume_fraction = uses_qbmm_kinetic_transport(d->options.qbmm_model)
                                               ? qbmm_native_law_detail::kinetic_gas_fraction(state.cells[c],
                                                     state.cells[c].qbmm_kinetic_eos_volumes, cell.bulk_volume_m3)
                                               : qbmm_report_quotient(gas_volume, cell.bulk_volume_m3,
                                                     "QBMM report gas volume fraction is not representable.");
                cell.dispersed_gas_volume_fraction = dispersed_volume / cell.bulk_volume_m3;
                cell.bulk_gas_pool_volume_fraction = pool_volume / cell.bulk_volume_m3;
                cell.passive_gas_volume_fraction = passive_volume / cell.bulk_volume_m3;
                std::optional<QbmmBulkGasPoolState> pool_trace;
                if (pool)
                {
                    const auto& phase = state.cells[c].phases[pool->phase_index()];
                    pool_trace.emplace(QbmmBulkGasPoolState{pool_volume, phase.moles,
                        qbmm_phase_concentrations(phase.moles, pool_volume),
                        pool_volume > 0 ? std::optional{phase.temperature} : std::nullopt, pool->fingerprint()});
                }
                const std::optional<double> duration = trial      ? std::optional<double>(trial->transport.time_step)
                                                       : interval ? std::optional<double>(interval->time_step)
                                                                  : std::nullopt;
                for (std::size_t a = 0; a < families.size(); ++a)
                    if (families[a] && !families[a]->closure_versions().laws.empty())
                        qbmm_report_applicability(*families[a], state.cells[c], a, cell.bulk_volume_m3,
                            cell.gas_volume_fraction, duration, *cell.families[a], *report.families[a],
                            pool_trace ? &*pool_trace : nullptr,
                            !capillary_samples.empty() && capillary_samples[a] ? &*capillary_samples[a] : nullptr);
                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    const double drift = drift_momentum[axis].value() / mass;
                    absolute_momentum[axis].append(drift_momentum[axis]);
                    const double barycentric = absolute_momentum[axis].value() / mass;
                    check(std::isfinite(drift) && std::isfinite(barycentric),
                        "QBMM report drift or barycentric velocity is not finite.");
                    cell.mass_weighted_drift.component(axis) = drift;
                    cell.barycentric_velocity.component(axis) = barycentric;
                }
            }
            if (trial)
            {
                report.interval = qbmm_interval(*trial);
                report.balances = trial->qbmm_balances;
            }
            else if (d->qbmm_publication)
            {
                report.interval = d->qbmm_publication->interval;
                report.balances = d->qbmm_publication->balances;
            }
            const auto& diagnostics = trial ? trial->statistics : d->diagnostics;
            report.body_acceleration_m_per_s2 = diagnostics.body_acceleration_m_per_s2;
            if (!trial && diagnostics.correctors == 0 && d->controller_active)
                report.body_acceleration_m_per_s2 = acceleration_vector(d->active_body_acceleration);
            if (uses_qbmm_kinetic_transport(d->options.qbmm_model))
            {
                report.kinetic_cfl_limit = d->options.qbmm_model.kinetic_cfl;
                report.kinetic_substep_limit = d->options.qbmm_model.maximum_kinetic_substeps;
                if (report.body_acceleration_m_per_s2)
                {
                    report.balanced_kinetic_pressure_policy = balanced_kinetic_pressure_revision;
                    report.forced_kinetic_thermal_policy = forced_kinetic_thermal_revision;
                }
            }
            if (uses_qbmm_linear_transport(d->options.qbmm_model))
            {
                report.linear_cfl_limit = d->options.qbmm_model.linear_cfl;
                report.linear_substep_limit = d->options.qbmm_model.maximum_linear_substeps;
                if (report.body_acceleration_m_per_s2)
                {
                    report.balanced_linear_pressure_policy = balanced_linear_pressure_revision;
                    report.forced_linear_thermal_policy = forced_linear_thermal_revision;
                }
            }
            if (diagnostics.correctors > 0)
            {
                report.pressure_impulse_kg_m_per_s = diagnostics.pressure_impulse;
                report.external_impulses_kg_m_per_s = diagnostics.impulse_parts;
                if (diagnostics.kinetic_substeps > 0 && !report.body_acceleration_m_per_s2)
                    report.external_impulses_kg_m_per_s = ExternalImpulseParts{{}, diagnostics.external_impulse};
            }
            report.kinetic_substeps = diagnostics.kinetic_substeps;
            report.maximum_kinetic_cfl = diagnostics.maximum_kinetic_cfl;
            report.linear_substeps = diagnostics.linear_substeps;
            report.linear_stages = diagnostics.linear_stages;
            report.maximum_linear_cfl = diagnostics.maximum_linear_cfl;
            report.maximum_linear_stage_residual = diagnostics.maximum_linear_stage_residual;
            report.maximum_linear_step_residual = diagnostics.maximum_linear_step_residual;
            report.linear_upstream_returned_packets = diagnostics.linear_upstream_returned_packets;
            report.pool_conversion = diagnostics.pool_conversion;
            if (diagnostics.correctors > 0)
            {
                auto& convergence = report.convergence.emplace(QbmmConvergenceReport{});
                convergence.correctors = diagnostics.correctors;
                convergence.source_evaluations = diagnostics.source_evaluations;
                convergence.maximum_event_residual = diagnostics.maximum_event_residual;
                convergence.maximum_fourier_residual = diagnostics.maximum_fourier_residual;
                convergence.maximum_fourier_gross_comparison_uncertainty_j =
                    diagnostics.maximum_fourier_gross_comparison_uncertainty_j;
                const auto version = trial || !d->qbmm_publication ? 3 : d->qbmm_publication->shape_diagnostics_version;
                if (version >= 2)
                    convergence.maximum_shape_source_residual = diagnostics.maximum_shape_source_residual;
                if (version >= 3)
                    convergence.maximum_shape_transport_residual = diagnostics.maximum_shape_transport_residual;
            }
        });
    const auto comm = mesh.owned_cell_map()->getComm();
    for (auto& aggregate : report.families)
        if (aggregate)
            qbmm_reduce_aggregate(*comm, *aggregate);
    return report;
}

void LowMachMixtureSolver::finalize_qbmm_balances(
    Trial& trial, std::optional<std::span<const SpeciesSourceLedger>> chemistry) const
{
    const auto& mesh = *d->mesh;
    const auto& catalog = d->eos.front()->catalog();
    const auto species = catalog.species().size();
    const auto cells = trial.candidate.cells.size();
    const auto comm = mesh.owned_cell_map()->getComm();
    std::vector<double> local, global;
    collective_detail::collective_local_validation(mesh, "QBMM physical report balance operands",
        [&]
        {
            check(trial.owner == this && cells == d->accepted.cells.size() &&
                      (!chemistry || (cells == chemistry->size() && trial.qbmm_cells.size() == cells)) &&
                      (trial.sources.empty() || trial.sources.size() == cells) &&
                      species < static_cast<std::size_t>(std::numeric_limits<int>::max()) / operand_count,
                "QBMM report balance layout differs from the trial and accepted state.");
            std::vector<MaterialSums> material_sums(species + 1);
            auto& mass = material_sums.back();
            const auto add_stock = [](MaterialSums& sums, double before, double after)
            {
                sums[old_inventory] += before;
                sums[new_inventory] += after;
                sums[defect] += after;
                sums[defect] += -before;
            };
            const auto add_external = [&](std::size_t s, double moles, double kilograms)
            {
                const auto add_operand = [](MaterialSums& sums, double amount)
                {
                    sums[defect] += -amount;
                    sums[net_external] += amount;
                    sums[gross_external] += std::abs(amount);
                };
                add_operand(material_sums[s], moles);
                add_operand(mass, kilograms);
            };
            const auto add_species_packet = [&](std::size_t s, double moles)
            {
                const auto molar_mass = catalog.species()[s].molarMass;
                add_external(s, moles, moles * molar_mass);
            };
            for (std::size_t c = 0; c < cells; ++c)
            {
                const auto& before = d->accepted.cells[c];
                const auto& after = trial.candidate.cells[c];
                for (std::size_t a = 0; a < after.phases.size(); ++a)
                    for (std::size_t s = 0; s < species; ++s)
                    {
                        const auto n_old = before.phases[a].moles[s], n_new = after.phases[a].moles[s];
                        const auto molar_mass = catalog.species()[s].molarMass;
                        add_stock(material_sums[s], n_old, n_new);
                        mass[old_inventory] += n_old * molar_mass;
                        mass[new_inventory] += n_new * molar_mass;
                        // Form the species change before conversion to kilograms.
                        // Two separately rounded mass products can hide a small change.
                        mass[defect] += (n_new - n_old) * molar_mass;
                        if (!chemistry && !trial.sources.empty() && !trial.sources[c].species_moles.empty())
                            add_species_packet(s, trial.sources[c].species_moles[a][s]);
                    }
                if (chemistry)
                {
                    for (const auto& transfer : (*chemistry)[c].externalTransfers)
                        add_external(catalog.index(transfer.species), transfer.moles, transfer.mass);
                    for (const auto& receipt : trial.qbmm_cells[c])
                        if (receipt)
                            for (const auto& event : receipt->events)
                                for (const auto& item : event.transfers)
                                    if (std::holds_alternative<QbmmReservoirExchange>(item.transfer.counterpart))
                                        for (std::size_t s = 0; s < species; ++s)
                                            add_species_packet(
                                                s, item.into_family ? item.transfer.moles[s] : -item.transfer.moles[s]);
                }
            }
            local.resize(operand_count * material_sums.size());
            global.resize(local.size());
            for (std::size_t s = 0; s < material_sums.size(); ++s)
                for (std::size_t k = 0; k < operand_count; ++k)
                {
                    auto& operand = local[s * operand_count + k];
                    operand = material_sums[s][k].value();
                    check(std::isfinite(operand), "QBMM local physical mass or element balance is unrepresentable.");
                }
        });
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_SUM, static_cast<int>(local.size()), local.data(), global.data());
    collective_detail::collective_local_validation(mesh, "QBMM global physical report balances",
        [&]
        {
            auto balances = qbmm_balance_diagnostics(trial.statistics);
            if (chemistry)
                balances.material_basis = QbmmMaterialBalanceBasis::DeclaredReservoirs;
            balances.external_species_moles.resize(species);
            std::map<std::string, MaterialSums> elements;
            MaterialSums mass;
            for (std::size_t k = 0; k < operand_count; ++k)
                mass[k] += global[species * operand_count + k];
            for (std::size_t s = 0; s < species; ++s)
            {
                const auto operands = std::span<const double>(global).subspan(s * operand_count, operand_count);
                const auto& definition = catalog.species()[s];
                for (const auto& [name, count] : definition.elements)
                {
                    auto& sums = elements[name];
                    for (std::size_t k = 0; k < operand_count; ++k)
                        sums[k] += operands[k] * count;
                }
                balances.external_species_moles[s] = operands[net_external];
                check(std::isfinite(balances.external_species_moles[s]),
                    "QBMM report global external species input is unrepresentable.");
            }
            const double tolerance = d->options.conservation_relative_tolerance;
            // Canonical stocks and the source packets are binary64. Reuse the native closed transport
            // allowance for those operands and the rank reduction, independently of the physical gate.
            const double roundoff = transport_consistency_detail::qbmm_closed_budget_tolerance(comm->getSize());
            balances.mass_defect_kg =
                qbmm_check_material_budget(mass, tolerance, roundoff, "QBMM physical total mass budget failed.");
            check(
                std::isfinite(balances.mass_defect_kg), "QBMM report global physical mass defect is unrepresentable.");
            for (const auto& [name, sums] : elements)
            {
                const auto residual =
                    qbmm_check_material_budget(sums, tolerance, roundoff, "QBMM physical element budget failed.");
                check(std::isfinite(residual), "QBMM report global physical element defect is unrepresentable.");
                balances.element_defects_mol.emplace(name, residual);
            }
            trial.qbmm_balances = std::move(balances);
        });
}
} // namespace SimpleFluid::Reacting
