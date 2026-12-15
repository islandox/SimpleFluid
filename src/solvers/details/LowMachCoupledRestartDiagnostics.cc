/** @file LowMachCoupledRestartDiagnostics.cc
 * @brief v14 wire codecs for motion, flow, and retained diagnostics.
 */
#include "solvers/details/LowMachCoupledRestartDiagnostics.hh"

#include "solvers/details/LowMachQbmmReport.hh"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace SimpleFluid::Reacting::coupled_restart_detail
{
namespace
{
using IoWriter = coupled_restart_io::Writer;
using IoReader = coupled_restart_io::Reader;
using coupled_restart_io::require;
using Solver = LowMachMixtureSolver;
using ControllerDiagnostics = ReactingMixtureCoupler::Diagnostics;

void write_eqmom_escape_receipt(IoWriter& w, const Solver::EqmomEscapeReceipt& rec)
{
    w.number(rec.count);
    w.double_vector(rec.moments.moments);
    w.double_vector(rec.species_moles);
    w.number(rec.mass_kg);
    w.number(rec.internal_energy_J);
    w.number(rec.material_volume_m3);
    w.vector(rec.physical_momentum);
    w.vector(rec.drift_momentum);
    w.number(rec.boundary_pressure_work_J);
    w.number(rec.exported_enthalpy_J);
}

Solver::EqmomEscapeReceipt read_eqmom_escape_receipt(IoReader& r)
{
    Solver::EqmomEscapeReceipt rec{};
    rec.count = r.number();
    rec.moments.moments = r.double_vector();
    rec.species_moles = r.double_vector();
    rec.mass_kg = r.number();
    rec.internal_energy_J = r.number();
    rec.material_volume_m3 = r.number();
    rec.physical_momentum = r.vector();
    rec.drift_momentum = r.vector();
    rec.boundary_pressure_work_J = r.number();
    rec.exported_enthalpy_J = r.number();
    return rec;
}

void write_turbulence_diagnostics(IoWriter& w, const Solver::TurbulenceDiagnostics& td, bool write_cells)
{
    w.word(static_cast<std::uint64_t>(td.model));
    w.word(static_cast<std::uint64_t>(td.wall_treatment));
    w.word(0);
    w.word(0);
    w.flag(td.sas_active);
    w.number(td.min_k);
    w.number(td.max_k);
    w.number(td.min_omega);
    w.number(td.max_omega);
    w.number(td.min_nu_t);
    w.number(td.max_nu_t);
    w.number(td.min_mu_t);
    w.number(td.max_mu_t);
    w.number(td.min_k_t);
    w.number(td.max_k_t);
    w.number(td.min_wall_distance);
    w.number(td.max_wall_distance);
    w.vector(td.reynolds_stress_impulse);
    w.number(td.reynolds_stress_impulse_magnitude);
    w.number(td.maximum_reynolds_stress_force_n_per_m3);
    w.number(td.integrated_turbulent_fourier_exchange_j);
    w.flag(td.sas.valid);
    w.number(td.sas.active_cell_fraction);
    w.number(td.sas.cap_active_cell_fraction);
    w.number(td.sas.min_source);
    w.number(td.sas.max_source);
    w.number(td.sas.volume_mean_source);
    w.number(td.sas.volume_integrated_source);
    w.number(td.sas.active_volume_fraction);
    w.number(td.sas.cap_active_volume_fraction);
    w.linear_solve_summary(td.k_linear);
    w.linear_solve_summary(td.omega_linear);
    w.word(td.clipping.count);
    w.number(td.clipping.max_correction);
    w.number(td.clipping.volume_integral);
    if (write_cells)
    {
        w.double_vector(td.cells.k);
        w.double_vector(td.cells.omega);
        w.double_vector(td.cells.nu_t);
        w.double_vector(td.cells.mu_t);
        w.double_vector(td.cells.k_t);
        w.double_vector(td.cells.wall_distance);
        w.double_vector(td.cells.sas_Q_applied);
    }
}

Solver::TurbulenceDiagnostics read_turbulence_diagnostics(IoReader& r, bool read_cells)
{
    Solver::TurbulenceDiagnostics td{};
    td.model = static_cast<TurbulenceModelType>(r.word());
    td.wall_treatment = static_cast<TurbulenceWallTreatmentType>(r.word());
    r.expect_word(0, "Coupled v14 turbulence diagnostics carry a process-local geometry epoch.");
    r.expect_word(0, "Coupled v14 turbulence diagnostics carry a process-local wall-distance epoch.");
    td.sas_active = r.flag();
    td.min_k = r.number();
    td.max_k = r.number();
    td.min_omega = r.number();
    td.max_omega = r.number();
    td.min_nu_t = r.number();
    td.max_nu_t = r.number();
    td.min_mu_t = r.number();
    td.max_mu_t = r.number();
    td.min_k_t = r.number();
    td.max_k_t = r.number();
    td.min_wall_distance = r.number();
    td.max_wall_distance = r.number();
    td.reynolds_stress_impulse = r.vector();
    td.reynolds_stress_impulse_magnitude = r.number();
    td.maximum_reynolds_stress_force_n_per_m3 = r.number();
    td.integrated_turbulent_fourier_exchange_j = r.number();
    td.sas.valid = r.flag();
    td.sas.active_cell_fraction = r.number();
    td.sas.cap_active_cell_fraction = r.number();
    td.sas.min_source = r.number();
    td.sas.max_source = r.number();
    td.sas.volume_mean_source = r.number();
    td.sas.volume_integrated_source = r.number();
    td.sas.active_volume_fraction = r.number();
    td.sas.cap_active_volume_fraction = r.number();
    td.k_linear = r.linear_solve_summary();
    td.omega_linear = r.linear_solve_summary();
    td.clipping.count = r.word();
    td.clipping.max_correction = r.number();
    td.clipping.volume_integral = r.number();
    if (read_cells)
    {
        td.cells.k = r.double_vector();
        td.cells.omega = r.double_vector();
        td.cells.nu_t = r.double_vector();
        td.cells.mu_t = r.double_vector();
        td.cells.k_t = r.double_vector();
        td.cells.wall_distance = r.double_vector();
        td.cells.sas_Q_applied = r.double_vector();
    }
    return td;
}
} // namespace

void write_qbmm_balances(IoWriter& w, const Solver::QbmmBalances& balances)
{
    w.word(static_cast<std::uint64_t>(balances.material_basis));
    w.number(balances.mass_defect_kg);
    w.double_vector(balances.external_species_moles);
    w.string_double_map(balances.element_defects_mol);
}

Solver::QbmmBalances read_qbmm_balances(
    IoReader& r, const Solver::Diagnostics& diagnostics, const SpeciesCatalog& catalog)
{
    using Basis = Solver::QbmmMaterialBalanceBasis;
    auto balances = qbmm_report_detail::qbmm_balance_diagnostics(diagnostics);
    const auto basis = r.word();
    require(basis <= static_cast<std::uint64_t>(Basis::ArchivedNativeDefect), "Invalid v14 QBMM balance basis.");
    balances.material_basis = static_cast<Basis>(basis);
    balances.mass_defect_kg = r.number();
    balances.external_species_moles = r.double_vector();
    const bool legacy = balances.material_basis == Basis::ArchivedNativeDefect;
    require(balances.species_defects_mol.size() == catalog.species().size() &&
                balances.external_species_moles.size() == (legacy ? 0 : catalog.species().size()),
        "Coupled v14 QBMM balance species layout differs.");
    if (!legacy)
        balances.element_defects_mol = qbmm_report_detail::qbmm_declared_elements(catalog);
    r.expect_word(balances.element_defects_mol.size(), "Coupled v14 QBMM balance element layout differs.");
    for (auto& [element, value] : balances.element_defects_mol)
    {
        require(r.text() == element, "Coupled v14 QBMM balance element layout differs.");
        value = r.number();
    }
    return balances;
}

// A retained controller interval can outlive the controller that produced it.
void write_qbmm_controller(IoWriter& w, const ControllerDiagnostics& d)
{
    w.signed_int(d.correctors);
    w.number(d.chemical_heat);
    w.number(d.external_heat);
    w.number(d.transfer_energy);
    w.number(d.external_mass);
    w.number(d.net_thermal_energy);
    for (const auto* v : {&d.reaction_extents, &d.forward_reaction_extents, &d.reverse_reaction_extents,
             &d.population_births, &d.population_deaths, &d.population_number_changes})
        w.double_vector(*v);
    w.word(d.maximum_qbmm_source_substeps);
    w.word(d.qbmm_source_substep_retries);
}

std::shared_ptr<const ControllerDiagnostics> read_qbmm_controller(
    IoReader& r, const Solver::Diagnostics& flow, std::size_t phases)
{
    auto d = std::make_shared<ControllerDiagnostics>();
    d->correctors = r.signed_int();
    require(d->correctors == flow.correctors && d->correctors > 0, "Coupled v14 QBMM controller interval differs.");
    d->chemical_heat = r.number();
    d->external_heat = r.number();
    d->transfer_energy = r.number();
    d->external_mass = r.number();
    d->net_thermal_energy = r.number();
    d->reaction_extents = r.double_vector();
    for (auto* v : {&d->forward_reaction_extents, &d->reverse_reaction_extents})
    {
        *v = r.double_vector();
        require(v->size() == d->reaction_extents.size(), "Coupled v14 QBMM controller reaction layout differs.");
    }
    for (auto* v : {&d->population_births, &d->population_deaths, &d->population_number_changes})
    {
        *v = r.double_vector();
        require(v->size() == phases, "Coupled v14 QBMM controller population layout differs.");
    }
    d->maximum_qbmm_source_substeps = r.word();
    d->qbmm_source_substep_retries = r.word();
    d->flow = flow;
    return d;
}

void write_motion_diagnostics(IoWriter& w, const MeshMotionDiagnostics& d)
{
    w.number(d.old_surface_elevation);
    w.number(d.new_surface_elevation);
    w.number(d.time_step);
    w.word(0); // Process-local epochs are rebound on publication.
    w.word(0);
    w.number(d.maximum_absolute_gcl_residual);
    w.number(d.maximum_normalized_gcl_residual);
    w.word(d.mesh_quality.global_cell_count);
    w.word(d.mesh_quality.global_face_count);
    w.number_allow_nan(d.mesh_quality.minimum_cell_volume);
    w.number_allow_nan(d.mesh_quality.minimum_face_area);
    w.number_allow_nan(d.mesh_quality.minimum_normal_distance);
    w.number_allow_nan(d.mesh_quality.maximum_growth_ratio);
    w.number_allow_nan(d.mesh_quality.maximum_non_orthogonality_degrees);
    w.number_allow_nan(d.mesh_quality.maximum_skewness);
    w.number_allow_nan(d.mesh_quality.maximum_aspect_ratio);
    w.flag(d.trial_active);
}

MeshMotionDiagnostics read_motion_diagnostics(IoReader& r)
{
    MeshMotionDiagnostics d{};
    d.old_surface_elevation = r.number();
    d.new_surface_elevation = r.number();
    d.time_step = r.number();
    r.expect_word(0, "Coupled v14 motion history carries an old process-local epoch.");
    r.expect_word(0, "Coupled v14 motion history carries a new process-local epoch.");
    d.maximum_absolute_gcl_residual = r.number();
    d.maximum_normalized_gcl_residual = r.number();
    d.mesh_quality.global_cell_count = r.word();
    d.mesh_quality.global_face_count = r.word();
    d.mesh_quality.minimum_cell_volume = r.number_allow_nan();
    d.mesh_quality.minimum_face_area = r.number_allow_nan();
    d.mesh_quality.minimum_normal_distance = r.number_allow_nan();
    d.mesh_quality.maximum_growth_ratio = r.number_allow_nan();
    d.mesh_quality.maximum_non_orthogonality_degrees = r.number_allow_nan();
    d.mesh_quality.maximum_skewness = r.number_allow_nan();
    d.mesh_quality.maximum_aspect_ratio = r.number_allow_nan();
    d.trial_active = r.flag();
    return d;
}

void write_turbulence_candidate(IoWriter& w, const turbulence_detail::Candidate& cand)
{
    w.word(0);
    w.word(0);
    w.double_vector(cand.k);
    w.double_vector(cand.omega);
    w.double_vector(cand.nu_t);
    w.double_vector(cand.mu_t);
    w.double_vector(cand.k_t);
    w.double_vector(cand.wall_distance);
    w.double_vector(cand.sas_Q_applied);
    w.flag(cand.sas_statistics.valid);
    w.number(cand.sas_statistics.active_cell_fraction);
    w.number(cand.sas_statistics.cap_active_cell_fraction);
    w.number(cand.sas_statistics.min_source);
    w.number(cand.sas_statistics.max_source);
    w.number(cand.sas_statistics.volume_mean_source);
    w.number(cand.sas_statistics.volume_integrated_source);
    w.number(cand.sas_statistics.active_volume_fraction);
    w.number(cand.sas_statistics.cap_active_volume_fraction);
    write_turbulence_diagnostics(w, cand.diagnostics, true);
}

std::shared_ptr<const turbulence_detail::Candidate> read_turbulence_candidate(IoReader& r, std::size_t nc)
{
    auto cand = std::make_shared<turbulence_detail::Candidate>();
    r.expect_word(0, "Coupled v14 turbulence snapshot carries a process-local geometry epoch.");
    r.expect_word(0, "Coupled v14 turbulence snapshot carries a process-local wall-distance epoch.");
    cand->k = r.double_vector();
    cand->omega = r.double_vector();
    cand->nu_t = r.double_vector();
    cand->mu_t = r.double_vector();
    cand->k_t = r.double_vector();
    cand->wall_distance = r.double_vector();
    cand->sas_Q_applied = r.double_vector();
    cand->sas_statistics.valid = r.flag();
    cand->sas_statistics.active_cell_fraction = r.number();
    cand->sas_statistics.cap_active_cell_fraction = r.number();
    cand->sas_statistics.min_source = r.number();
    cand->sas_statistics.max_source = r.number();
    cand->sas_statistics.volume_mean_source = r.number();
    cand->sas_statistics.volume_integrated_source = r.number();
    cand->sas_statistics.active_volume_fraction = r.number();
    cand->sas_statistics.cap_active_volume_fraction = r.number();
    cand->diagnostics = read_turbulence_diagnostics(r, true);
    require(cand->k.size() == nc && cand->omega.size() == nc && cand->nu_t.size() == nc && cand->mu_t.size() == nc &&
                cand->k_t.size() == nc && cand->wall_distance.size() == nc,
        "Coupled v14 turbulence candidate vector sizes differ from live mesh.");
    return cand;
}

void write_global_diagnostics(IoWriter& w, const Solver::Diagnostics& diag)
{
    w.signed_int(diag.correctors);
    w.signed_int(diag.source_evaluations);
    w.number(diag.maximum_source_residual);
    w.number(diag.maximum_transport_residual);
    w.number(diag.maximum_thermal_residual);
    w.number(diag.maximum_event_residual);
    w.number(diag.maximum_shape_source_residual);
    w.number(diag.maximum_conditioned_thermal_residual);
    w.number(diag.conditioned_raw_energy_roundoff_bound);
    w.number(diag.maximum_occupancy_error);
    w.number(diag.maximum_continuity_residual);
    w.number(diag.mass_error);
    w.number(diag.internal_energy_error);
    w.number(diag.pressure_work);
    w.number(diag.caloric_energy_scale);
    w.number(diag.internal_energy_roundoff_bound);
    w.number(diag.empty_phase_energy_roundoff);
    w.vector(diag.momentum_error);
    w.vector(diag.pressure_impulse);
    w.vector(diag.external_impulse);
    w.vector(diag.wall_viscous_impulse);
    w.number(diag.moving_wall_viscous_work_J);
    w.word(diag.eqmom_beta_projection.size());
    for (const auto& proj : diag.eqmom_beta_projection)
        w.double_vector(proj.moments);
    w.number(diag.eqmom_reservoir_energy);

    w.flag(diag.vented_surface.has_value());
    if (diag.vented_surface)
    {
        const auto& vs = *diag.vented_surface;
        w.number(vs.liquid_volume_m3);
        w.number(vs.gas_volume_m3);
        w.number(vs.mesh_volume_m3);
        w.number(vs.volume_residual_m3);
        w.number(vs.top_pressure_residual_pa);
        w.number(vs.compatible_continuity_residual);
        w.number(vs.physical_continuity_scale);
    }

    w.flag(diag.vessel_thermal.has_value());
    if (diag.vessel_thermal)
    {
        const auto& vt = *diag.vessel_thermal;
        w.text(vt.configuration_signature);
        w.word(vt.recipient_phase);
        w.number(vt.interval_start_s);
        w.number(vt.time_step_s);
        w.word(0);
        w.signed_int(vt.evaluations);
        w.number(vt.maximum_residual);
        w.number(vt.outward_energy_j);
        w.number(vt.fluid_heat_added_j);
    }

    w.flag(diag.turbulence.has_value());
    if (diag.turbulence)
        write_turbulence_diagnostics(w, *diag.turbulence, false);

    w.word(diag.eqmom_escape.size());
    for (const auto& esc : diag.eqmom_escape)
    {
        w.flag(esc.has_value());
        if (esc)
            write_eqmom_escape_receipt(w, *esc);
    }

    w.double_vector(diag.species_errors);
    w.double_vector(diag.population_number_errors);
    w.number(diag.maximum_shape_transport_residual);
    w.number(diag.maximum_population_transport_residual);
    w.number(diag.maximum_initial_transport_residual);
    w.number(diag.maximum_species_transport_residual);
    w.number(diag.maximum_energy_transport_residual);
    w.signed_int(diag.transport_consistency_refinements);
    w.linear_solve_summary(diag.transport_linear);
    w.linear_solve_summary(diag.momentum_linear);
    w.linear_solve_stats(diag.pressure_linear);
    w.number(diag.pressure_linear_rhs_norm_floor);
    w.optional_number(diag.maximum_fourier_gross_comparison_uncertainty_j);
    w.signed_int(diag.kinetic_substeps);
    w.number(diag.maximum_kinetic_cfl);
    w.word(static_cast<std::uint64_t>(diag.family_transport));
    w.signed_int(diag.linear_substeps);
    w.word(diag.linear_stages);
    w.number(diag.maximum_linear_cfl);
    w.number(diag.maximum_linear_stage_residual);
    w.number(diag.maximum_linear_step_residual);
    w.word(diag.linear_upstream_returned_packets);
    w.flag(diag.body_acceleration_m_per_s2.has_value());
    if (diag.body_acceleration_m_per_s2)
        w.vector(*diag.body_acceleration_m_per_s2);
    w.flag(diag.impulse_parts.has_value());
    if (diag.impulse_parts)
    {
        w.vector(diag.impulse_parts->body);
        w.vector(diag.impulse_parts->other);
    }
    w.flag(diag.pool_conversion.has_value());
    if (diag.pool_conversion)
    {
        w.word(diag.pool_conversion->law_evaluations);
        for (const auto& dir : diag.pool_conversion->directions)
        {
            w.number(dir.count);
            w.number(dir.mass_kg);
            w.number(dir.H2);
            w.number(dir.H3);
            w.number(dir.carried_enthalpy_j);
            w.double_vector(dir.species_moles);
        }
    }
}

Solver::Diagnostics read_global_diagnostics(IoReader& r, std::size_t phases, std::size_t species)
{
    Solver::Diagnostics diag{};
    diag.correctors = r.signed_int();
    diag.source_evaluations = r.signed_int();
    diag.maximum_source_residual = r.number();
    diag.maximum_transport_residual = r.number();
    diag.maximum_thermal_residual = r.number();
    diag.maximum_event_residual = r.number();
    diag.maximum_shape_source_residual = r.number();
    diag.maximum_conditioned_thermal_residual = r.number();
    diag.conditioned_raw_energy_roundoff_bound = r.number();
    diag.maximum_occupancy_error = r.number();
    diag.maximum_continuity_residual = r.number();
    diag.mass_error = r.number();
    diag.internal_energy_error = r.number();
    diag.pressure_work = r.number();
    diag.caloric_energy_scale = r.number();
    diag.internal_energy_roundoff_bound = r.number();
    diag.empty_phase_energy_roundoff = r.number();
    diag.momentum_error = r.vector();
    diag.pressure_impulse = r.vector();
    diag.external_impulse = r.vector();
    diag.wall_viscous_impulse = r.vector();
    diag.moving_wall_viscous_work_J = r.number();

    const std::size_t n_proj = r.bounded_count(coupled_restart_io::word_size);
    diag.eqmom_beta_projection.resize(n_proj);
    for (auto& proj : diag.eqmom_beta_projection)
        proj.moments = r.double_vector();
    diag.eqmom_reservoir_energy = r.number();

    if (r.flag())
    {
        auto& vs = diag.vented_surface.emplace(Solver::VentedSurfaceDiagnostics{});
        vs.liquid_volume_m3 = r.number();
        vs.gas_volume_m3 = r.number();
        vs.mesh_volume_m3 = r.number();
        vs.volume_residual_m3 = r.number();
        vs.top_pressure_residual_pa = r.number();
        vs.compatible_continuity_residual = r.number();
        vs.physical_continuity_scale = r.number();
    }
    if (r.flag())
    {
        auto& vt = diag.vessel_thermal.emplace(Solver::VesselThermalReceipt{});
        vt.configuration_signature = r.text();
        vt.recipient_phase = r.word();
        vt.interval_start_s = r.number();
        vt.time_step_s = r.number();
        r.expect_word(0, "Coupled v14 vessel receipt carries a process-local geometry epoch.");
        vt.evaluations = r.signed_int();
        vt.maximum_residual = r.number();
        vt.outward_energy_j = r.number();
        vt.fluid_heat_added_j = r.number();
    }
    if (r.flag())
        diag.turbulence = read_turbulence_diagnostics(r, false);

    const std::size_t n_esc = r.bounded_count(coupled_restart_io::word_size);
    diag.eqmom_escape.resize(n_esc);
    for (auto& esc : diag.eqmom_escape)
        if (r.flag())
            esc = read_eqmom_escape_receipt(r);

    diag.species_errors = r.double_vector();
    diag.population_number_errors = r.double_vector();
    require(diag.species_errors.empty() || diag.species_errors.size() == species,
        "Coupled restart species diagnostics dimension differs.");
    require(diag.population_number_errors.empty() || diag.population_number_errors.size() == phases,
        "Coupled restart population diagnostics dimension differs.");
    diag.maximum_shape_transport_residual = r.number();
    diag.maximum_population_transport_residual = r.number();
    diag.maximum_initial_transport_residual = r.number();
    diag.maximum_species_transport_residual = r.number();
    diag.maximum_energy_transport_residual = r.number();
    diag.transport_consistency_refinements = r.signed_int();
    diag.transport_linear = r.linear_solve_summary();
    diag.momentum_linear = r.linear_solve_summary();
    diag.pressure_linear = r.linear_solve_stats();
    diag.pressure_linear_rhs_norm_floor = r.number();
    diag.maximum_fourier_gross_comparison_uncertainty_j = r.optional_number();
    diag.kinetic_substeps = r.signed_int();
    diag.maximum_kinetic_cfl = r.number();
    diag.family_transport = static_cast<QbmmModelOptions::FamilyTransport>(r.word());
    diag.linear_substeps = r.signed_int();
    diag.linear_stages = r.word();
    diag.maximum_linear_cfl = r.number();
    diag.maximum_linear_stage_residual = r.number();
    diag.maximum_linear_step_residual = r.number();
    diag.linear_upstream_returned_packets = r.word();
    if (r.flag())
        diag.body_acceleration_m_per_s2 = r.vector();
    if (r.flag())
    {
        auto& parts = diag.impulse_parts.emplace(Solver::ExternalImpulseParts{});
        parts.body = r.vector();
        parts.other = r.vector();
    }
    if (r.flag())
    {
        auto& pool = diag.pool_conversion.emplace(Solver::QbmmPoolDiagnostics{});
        pool.law_evaluations = r.word();
        for (auto& dir : pool.directions)
        {
            dir.count = r.number();
            dir.mass_kg = r.number();
            dir.H2 = r.number();
            dir.H3 = r.number();
            dir.carried_enthalpy_j = r.number();
            dir.species_moles = r.double_vector();
        }
    }
    return diag;
}

void write_vessel_face_receipts(IoWriter& w, const Solver::Diagnostics& diagnostics)
{
    if (diagnostics.vessel_thermal)
    {
        const auto& recs = diagnostics.vessel_thermal->face_receipts;
        w.word(recs.size());
        for (const auto& fr : recs)
        {
            w.signed_int(fr.patch_id);
            w.word(fr.face_local_id);
            w.word(fr.face_global_id);
            w.word(fr.owned_cell_local_id);
            w.word(fr.owned_cell_global_id);
            w.number(fr.trial_face_area_m2);
            w.number(fr.outward_heat_flux_w_per_m2);
            w.number(fr.outward_energy_j);
        }
    }
}

void read_vessel_face_receipts(IoReader& r, Solver::Diagnostics& diagnostics, std::size_t nf)
{
    if (diagnostics.vessel_thermal)
    {
        const std::size_t n_rec = r.word();
        require(n_rec <= nf, "Coupled v14 vessel thermal face receipt count exceeds owned faces.");
        auto& recs = diagnostics.vessel_thermal->face_receipts;
        recs.resize(n_rec);
        for (auto& fr : recs)
        {
            fr.patch_id = r.signed_int();
            fr.face_local_id = r.word();
            fr.face_global_id = r.word();
            fr.owned_cell_local_id = r.word();
            fr.owned_cell_global_id = r.word();
            fr.trial_face_area_m2 = r.number();
            fr.outward_heat_flux_w_per_m2 = r.number();
            fr.outward_energy_j = r.number();
        }
    }
}
} // namespace SimpleFluid::Reacting::coupled_restart_detail
