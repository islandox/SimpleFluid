/** @file Diagnostics.ipp
 * @brief Shared reader and writer order for versioned interval records.
 */
#include "MoM/QbmmBulkGasPool.hh"
#include "solvers/details/LowMachQbmmReport.hh"
#include "solvers/details/LowMachQbmmState.hh"

#include <type_traits>

namespace SimpleFluid::Reacting::qbmm_restart_detail
{
template<class Archive, class Diagnostics>
void restart_diagnostics(
    Archive& io, Diagnostics& value, size_t phases, size_t species, std::uint64_t version, RestartPayload type)
{
    // Keep the existing portable summaries. The multi-RHS and family halo
    // instrumentation stays in live diagnostics.
    io(value.correctors, value.source_evaluations, value.maximum_source_residual, value.maximum_transport_residual,
        value.maximum_thermal_residual, value.maximum_event_residual, value.maximum_conditioned_thermal_residual,
        value.conditioned_raw_energy_roundoff_bound, value.maximum_occupancy_error, value.maximum_continuity_residual,
        value.mass_error, value.internal_energy_error, value.pressure_work, value.caloric_energy_scale,
        value.internal_energy_roundoff_bound, value.empty_phase_energy_roundoff, value.momentum_error,
        value.pressure_impulse, value.external_impulse);
    io.diagnostic_vector(value.species_errors, species);
    io.diagnostic_vector(value.population_number_errors, phases);
    io(value.maximum_population_transport_residual, value.maximum_initial_transport_residual,
        value.maximum_species_transport_residual, value.maximum_energy_transport_residual,
        value.transport_consistency_refinements, value.transport_linear.converged, value.transport_linear.solves,
        value.transport_linear.iterations, value.transport_linear.achieved_tolerance, value.momentum_linear.converged,
        value.momentum_linear.solves, value.momentum_linear.iterations, value.momentum_linear.achieved_tolerance,
        value.pressure_linear.converged, value.pressure_linear.iterations, value.pressure_linear.achieved_tolerance,
        value.pressure_linear.rhs_norm, value.pressure_linear_rhs_norm_floor);
    if (version >= 2)
        io(value.maximum_shape_source_residual);
    if (version >= 3)
        io(value.maximum_shape_transport_residual);
    if (is_kinetic_payload(type))
        io(value.kinetic_substeps, value.maximum_kinetic_cfl);
    if (is_linear_payload(type))
        io(value.linear_substeps, value.linear_stages, value.maximum_linear_cfl, value.maximum_linear_stage_residual,
            value.maximum_linear_step_residual);
    if (is_tvd_mc_payload(type) || is_planar_linear_payload(type))
        io(value.linear_upstream_returned_packets);
}

template<class Archive, class Diagnostics, class Interval>
void restart_forced_family_impulses(Archive& io, Diagnostics& stats, Interval& interval, bool has_force)
{
    bool present = stats.impulse_parts.has_value();
    io(present);
    check(!present || has_force, "QBMM restart body impulse requires supplied acceleration.");
    if (!present)
        return;
    if constexpr (std::is_same_v<Archive, RestartReader>)
    {
        stats.impulse_parts.emplace(LowMachMixtureSolver::ExternalImpulseParts{});
        interval.emplace();
    }
    check(interval.has_value(), "QBMM restart body impulse requires interval provenance.");
    auto& parts = *stats.impulse_parts;
    io(parts.body, parts.other, interval->old_time, interval->time_step, interval->local_body, interval->local_other,
        interval->local_external);
}

template<class Archive, class Diagnostics>
void restart_controller_diagnostics(
    Archive& io, Diagnostics& value, size_t phases, std::optional<size_t> reactions, int flow_correctors)
{
    io(value.correctors, value.chemical_heat, value.external_heat, value.transfer_energy, value.external_mass,
        value.net_thermal_energy);
    check(value.correctors > 0 && value.correctors == flow_correctors,
        "QBMM restart reacting and native corrector counts differ.");
    for (auto* extents : {&value.reaction_extents, &value.forward_reaction_extents, &value.reverse_reaction_extents})
    {
        io.diagnostic_vector(*extents, reactions);
        if (!reactions)
            reactions = extents->size();
        check(extents->size() == *reactions, "QBMM restart controller reaction diagnostic dimensions differ.");
    }
    for (auto* numbers : {&value.population_births, &value.population_deaths, &value.population_number_changes})
    {
        io.diagnostic_vector(*numbers, phases);
        check(numbers->size() == phases, "QBMM restart controller population diagnostic dimensions differ.");
    }
}

template<class Archive, class Diagnostics> void restart_capillary_source_substeps(Archive& io, Diagnostics& diagnostics)
{
    std::uint64_t steps = diagnostics.maximum_qbmm_source_substeps;
    std::uint64_t retries = diagnostics.qbmm_source_substep_retries;
    io(steps, retries);
    check(steps <= std::numeric_limits<size_t>::max() && retries <= std::numeric_limits<size_t>::max(),
        "QBMM restart capillary source substep diagnostics are out of range.");
    if constexpr (std::is_same_v<Archive, RestartReader>)
    {
        diagnostics.maximum_qbmm_source_substeps = static_cast<size_t>(steps);
        diagnostics.qbmm_source_substep_retries = static_cast<size_t>(retries);
    }
}

template<class Archive, class Diagnostics>
void restart_pool_diagnostics(Archive& io, Diagnostics& value, const QbmmBulkGasPoolBinding& pool)
{
    constexpr bool reading = std::is_same_v<Archive, RestartReader>;
    const auto species = pool.catalog().species();
    bool present = value.pool_conversion.has_value();
    io(present);
    check(present == (value.correctors > 0), "QBMM pool restart diagnostics disagree with accepted correctors.");
    if (!present)
        return;
    if constexpr (reading)
        value.pool_conversion.emplace(LowMachMixtureSolver::QbmmPoolDiagnostics{});
    auto& diagnostics = *value.pool_conversion;
    io(diagnostics.law_evaluations);
    for (size_t i = 0; i < diagnostics.directions.size(); ++i)
    {
        const auto direction =
            i == 0 ? QbmmPoolConversionDirection::DispersedToPool : QbmmPoolConversionDirection::PoolToDispersed;
        const bool allowed = pool.allows(direction);
        auto& totals = diagnostics.directions[i];
        io(totals.count, totals.mass_kg, totals.H2, totals.H3, totals.carried_enthalpy_j);
        io.diagnostic_vector(totals.species_moles, species.size());
        check(totals.species_moles.size() == species.size() && std::isfinite(totals.carried_enthalpy_j) &&
                  (allowed || totals.carried_enthalpy_j == 0.),
            "QBMM pool restart diagnostics have invalid species dimensions or carried enthalpy.");
        for (const double quantity : {totals.count, totals.mass_kg, totals.H2, totals.H3})
            check(std::isfinite(quantity) && quantity >= 0. && (allowed || quantity == 0.),
                "QBMM pool restart contains an invalid directional total.");
        detail::CompensatedSum<double> mass;
        for (size_t k = 0; k < species.size(); ++k)
        {
            const double moles = totals.species_moles[k];
            check(std::isfinite(moles) && moles >= 0. && ((allowed && pool.permits(species[k].id)) || moles == 0.),
                "QBMM pool restart contains an invalid directional species total.");
            mass += moles * species[k].molarMass;
        }
        const auto expected_mass = mass.value();
        const bool active = totals.count > 0;
        check(active == (expected_mass > 0) && active == (totals.mass_kg > 0) && active == (totals.H2 > 0) &&
                  active == (totals.H3 > 0) &&
                  (active ? diagnostics.law_evaluations > 0 : totals.carried_enthalpy_j == 0),
            "QBMM pool restart activity differs from its directional quantities or law provenance.");
        qbmm_detail::validate_raw_value(
            totals.mass_kg, expected_mass, "QBMM pool restart mass disagrees with its catalogued species.");
    }
}

template<class Archive>
void restart_qbmm_balances(Archive& io, std::optional<Solver::QbmmBalances>& balances,
    const Solver::Diagnostics& statistics, const SpeciesCatalog& catalog)
{
    constexpr bool reading = std::is_same_v<Archive, RestartReader>;
    using Basis = Solver::QbmmMaterialBalanceBasis;
    bool present = balances.has_value();
    io(present);
    check(present == (statistics.correctors > 0), "QBMM restart balance presence differs from solver diagnostics.");
    if (!present)
        return;
    if constexpr (reading)
        balances = qbmm_report_detail::qbmm_balance_diagnostics(statistics);
    auto& value = balances.value();
    auto basis = static_cast<std::uint64_t>(value.material_basis);
    io(basis, value.mass_defect_kg);
    check(basis <= static_cast<std::uint64_t>(Basis::ArchivedNativeDefect), "Invalid QBMM restart balance basis.");
    value.material_basis = static_cast<Basis>(basis);
    const auto species = catalog.species().size();
    io.diagnostic_vector(value.external_species_moles, species);
    const bool legacy = value.material_basis == Basis::ArchivedNativeDefect;
    check(
        value.external_species_moles.size() == (legacy ? 0 : species), "Invalid QBMM restart external balance layout.");
    if (legacy)
        return;
    if constexpr (reading)
        value.element_defects_mol = qbmm_report_detail::qbmm_declared_elements(catalog);
    for (auto& entry : value.element_defects_mol)
        io(entry.second);
}

} // namespace SimpleFluid::Reacting::qbmm_restart_detail
