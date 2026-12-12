/** @file LowMachCoupledRestart.cc
 * @brief Hidden solver-level v14 coupled portable restart implementation.
 */
#include "solvers/details/LowMachCoupledRestart.hh"

#include "MoM/QbmmBulkGasPool.hh"
#include "equations/CollectiveValidation.hh"
#include "geometry/GeometryEpoch.hh"
#include "solvers/details/LowMachCoupledRestartIo.hh"
#include "solvers/details/LowMachEqmomNative.hh"
#include "solvers/details/LowMachQbmmLawInputs.hh"
#include "solvers/details/LowMachQbmmReport.hh"
#include "solvers/details/LowMachQbmmRestart.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "solvers/details/LowMachViscousMomentum.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <utility>

namespace SimpleFluid::Reacting::coupled_restart_detail
{
namespace
{
using IoWriter = coupled_restart_io::Writer;
using IoReader = coupled_restart_io::Reader;
using coupled_restart_io::geometry_fingerprint;
using coupled_restart_io::partition_fingerprint;
using coupled_restart_io::require;
using coupled_restart_io::require_uniform_bytes;
using low_mach_detail::acceleration_components;
using low_mach_detail::acceleration_vector;
using low_mach_detail::ForcedFamilyInterval;
using low_mach_detail::phase_mass;
using low_mach_detail::PlanarWallInterval;
using Solver = LowMachMixtureSolver;
using Vector = Solver::Vector;
using LO = low_mach_detail::LO;
using Mesh = Solver::Mesh;
using ControllerDiagnostics = ReactingMixtureCoupler::Diagnostics;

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

void write_thermal_identity(IoWriter& w, const ThermalLawIdentity& id)
{
    w.text(id.identity);
    w.word(id.revision);
    w.word(id.schema_fingerprint);
}

void write_optional_thermal_identity(IoWriter& w, const std::optional<ThermalLawIdentity>& id)
{
    w.flag(id.has_value());
    if (id)
        write_thermal_identity(w, *id);
}

void write_motion_options(IoWriter& w, const PlanarALEMeshMotionOptions& opts)
{
    w.word(static_cast<std::uint64_t>(opts.axis));
    w.optional_number(opts.deformation_start_elevation);
    w.optional_number(opts.maximum_level_change);
    w.optional_number(opts.quality_limits.maximum_growth_ratio);
    w.optional_number(opts.quality_limits.maximum_non_orthogonality_degrees);
    w.optional_number(opts.quality_limits.maximum_skewness);
    w.optional_number(opts.quality_limits.maximum_aspect_ratio);
    w.number(opts.gcl_absolute_tolerance);
    w.number(opts.gcl_relative_tolerance);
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

void validate_motion_frame(const Mesh& mesh, const PlanarALEMeshMotionOptions& options, double elevation,
    const MeshMotionDiagnostics& diagnostics, std::span<const double> old_volumes, std::span<const double> new_volumes,
    std::span<const double> sweeps)
{
    const auto execution = acquire_mesh_execution(mesh);
    require(old_volumes.size() == mesh.num_local_cells() && new_volumes.size() == mesh.num_local_cells() &&
                sweeps.size() == mesh.num_faces(),
        "Coupled v14 planar frame widths differ from the receiving mesh.");
    const double dt = diagnostics.time_step;
    require(!diagnostics.trial_active && diagnostics.new_surface_elevation == elevation && dt >= 0 &&
                diagnostics.maximum_absolute_gcl_residual >= 0 && diagnostics.maximum_normalized_gcl_residual >= 0,
        "Coupled v14 planar diagnostics do not describe the accepted frame.");
    for (std::size_t c = 0; c < old_volumes.size(); ++c)
        require(old_volumes[c] > 0 && new_volumes[c] > 0, "Coupled v14 planar frame has nonpositive volumes.");
    if (dt == 0)
    {
        require(diagnostics.old_surface_elevation == elevation && std::ranges::equal(old_volumes, new_volumes) &&
                    std::ranges::all_of(sweeps, [](double rate) { return rate == 0; }),
            "Coupled v14 stationary planar frame has nonzero motion.");
        return;
    }
    for (std::size_t c = 0; c < mesh.num_owned_cells(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        double swept_rate = 0;
        for (const auto face : mesh.faces(cell))
            swept_rate += mesh.owner_cell(face) == cell ? sweeps[face] : -sweeps[face];
        const double volume_rate = (new_volumes[c] - old_volumes[c]) / dt;
        const double scale = std::max(std::abs(volume_rate), std::abs(swept_rate));
        require(std::isfinite(volume_rate) && std::isfinite(swept_rate) &&
                    std::abs(volume_rate - swept_rate) <=
                        options.gcl_absolute_tolerance + options.gcl_relative_tolerance * scale,
            "Coupled v14 planar frame violates the cellwise swept-volume identity.");
    }
}

void write_wall_momentum_options(IoWriter& w, const Solver::WallMomentumOptions& wm)
{
    w.word(static_cast<std::uint64_t>(wm.policy));
    w.word(static_cast<std::uint64_t>(wm.stress));
    w.word(wm.patches.size());
    for (const auto& [name, patch] : wm.patches)
    {
        w.text(name);
        w.word(static_cast<std::uint64_t>(patch.condition));
        w.vector(patch.tangential_velocity);
    }
}

void write_turbulence_options(IoWriter& w, const Solver::TurbulenceOptions& t, std::uint64_t catalog)
{
    w.word(static_cast<std::uint64_t>(t.model));
    w.number(t.initial_turbulent_kinetic_energy);
    w.number(t.initial_specific_dissipation_rate);
    w.number(t.min_turbulent_kinetic_energy);
    w.number(t.min_specific_dissipation_rate);
    w.number(t.turbulent_prandtl_number);
    w.optional_number(t.initial_wall_distance);
    w.text_vector(t.wall_distance_boundaries);
    w.word(static_cast<std::uint64_t>(t.wall_distance_equation.non_orthogonal_treatment));
    w.signed_int(t.wall_distance_equation.non_orthogonal_correctors);
    w.linear_solver_options(t.wall_distance_equation.linear_solver);
    w.word(static_cast<std::uint64_t>(t.wall_treatment));
    w.text_vector(t.wall_options.boundary_names);
    w.word(t.wall_options.roughness_models.size());
    for (const auto rm : t.wall_options.roughness_models)
        w.word(static_cast<std::uint64_t>(rm));
    w.double_vector(t.wall_options.roughness_heights);
    w.double_vector(t.wall_options.roughness_constants);
    w.number(t.wall_options.c_mu);
    w.number(t.wall_options.kappa);
    w.number(t.wall_options.log_layer_e);
    w.word(static_cast<std::uint64_t>(t.wall_options.thermal_wall_law));
    w.optional_number(t.wall_options.thermal_turbulent_prandtl_number);
    w.flag(t.wall_options.epsilon_low_re_correction);
    w.number(t.wall_options.sst_beta_1);
    w.number(t.wall_options.sst_omega_wall_coefficient);

    const auto& c = t.sst_coefficients;
    w.number(c.beta_star);
    w.number(c.kappa);
    w.number(c.a_one);
    w.number(c.sigma_k_1);
    w.number(c.sigma_omega_1);
    w.number(c.beta_1);
    w.number(c.sigma_k_2);
    w.number(c.sigma_omega_2);
    w.number(c.beta_2);
    w.number(c.production_limit_factor);
    w.number(c.cross_diffusion_floor);

    const auto& sas = t.sas;
    w.flag(sas.enabled);
    w.flag(sas.diagnostics);
    w.number(sas.zeta2);
    w.number(sas.sigma_phi);
    w.number(sas.c);
    w.number(sas.cs);
    w.number(sas.delta_multiplier);
    w.flag(sas.time_limiter);
    w.number(sas.cap_time_fraction);

    w.bc_map(t.k_boundary_conditions);
    w.bc_map(t.omega_boundary_conditions);
    const bool active_cp_callback = t.model != TurbulenceModelType::Laminar && t.mixture_specific_heat_capacity;
    w.flag(active_cp_callback);
    if (active_cp_callback)
    {
        const auto& identity = t.mixture_specific_heat_capacity_identity;
        require(identity && !identity->identity.empty() && identity->revision > 0 &&
                    identity->schema_fingerprint == catalog,
            "Coupled v14 restart requires a declared identity for its supplied turbulent heat-capacity law.");
        write_thermal_identity(w, *identity);
    }
    w.optional_number(t.declared_specific_heat_capacity);
    w.flag(t.include_isotropic_reynolds_stress);
    w.word(static_cast<std::uint64_t>(t.gradient_scheme));
    w.word(static_cast<std::uint64_t>(t.coefficient_interpolation));
}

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
        auto& vs = diag.vented_surface.emplace();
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
        auto& vt = diag.vessel_thermal.emplace();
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
        auto& parts = diag.impulse_parts.emplace();
        parts.body = r.vector();
        parts.other = r.vector();
    }
    if (r.flag())
    {
        auto& pool = diag.pool_conversion.emplace();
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
} // namespace

std::vector<std::byte> Access::encode_solver_config(
    const LowMachMixtureSolver& solver, const LowMachMixtureSolver::PlanarMotion* motion)
{
    const auto& d = *solver.d;
    const auto& opts = d.options;
    IoWriter w;
    w.word(static_cast<std::uint64_t>(opts.thermal_mode));
    w.number(opts.minimum_pressure);
    w.number(opts.maximum_pressure);
    w.number(opts.volume_relative_tolerance);
    w.number(opts.conservation_relative_tolerance);
    w.number(opts.continuity_tolerance);
    w.signed_int(opts.maximum_correctors);
    w.signed_int(opts.maximum_pressure_iterations);
    w.number(opts.source_relative_tolerance);
    w.number(opts.thermal_relative_tolerance);
    w.signed_int(opts.maximum_caloric_seed_evaluations);
    w.flag(bool(opts.caloric_domain_provider));
    if (opts.caloric_domain_provider)
    {
        w.text(opts.caloric_domain_provider->identity);
        w.word(opts.caloric_domain_provider->revision);
    }
    w.linear_solver_options(opts.linear);
    w.flag(opts.use_multi_rhs_transport);
    require(!opts.mixture_dynamic_viscosity || opts.qbmm_mixture_viscosity_identity,
        "Coupled v14 restart requires a declared identity for its supplied mixture viscosity law.");
    w.flag(bool(opts.mixture_dynamic_viscosity));
    write_optional_thermal_identity(w, opts.qbmm_mixture_viscosity_identity);

    w.word(opts.phase_roles.size());
    for (const auto& r : opts.phase_roles)
    {
        w.word(static_cast<std::uint64_t>(r.role));
        w.text(r.identity);
    }

    w.word(d.eos.size());
    for (std::size_t a = 0; a < d.eos.size(); ++a)
    {
        const auto& eos = *d.eos[a];
        const auto& b = eos.bounds();
        w.word(eos.catalog().fingerprint());
        w.word(static_cast<std::uint64_t>(eos.kind()));
        w.word(static_cast<std::uint64_t>(eos.energy_convention()));
        w.word(static_cast<std::uint64_t>(eos.enthalpy_pressure_dependence()));
        w.number(b.minimum_temperature);
        w.number(b.maximum_temperature);
        w.number(b.minimum_pressure);
        w.number(b.maximum_pressure);
        const auto ig = eos.builtin_ideal_gas_identity();
        w.flag(ig.has_value());
        if (ig)
        {
            w.number(ig->gas_constant);
            w.flag(ig->has_supplied_transport);
            w.word(ig->caloric.size());
            for (const auto& sp : ig->caloric)
            {
                w.number(sp.molar_heat_capacity_v);
                w.number(sp.reference_temperature);
                w.number(sp.reference_internal_energy);
            }
        }
        const std::optional<ThermalLawIdentity> no_identity;
        const auto& supplied = opts.qbmm_eos_law_identities.empty() ? no_identity : opts.qbmm_eos_law_identities[a];
        require((ig && !ig->has_supplied_transport) || supplied,
            "Coupled v14 restart requires a declared identity for each supplied EOS or EOS transport law.");
        write_optional_thermal_identity(w, supplied);
    }

    write_wall_momentum_options(w, opts.wall_momentum);

    w.word(opts.qbmm_families.size());
    for (const auto& f : opts.qbmm_families)
    {
        w.flag(bool(f));
        if (f)
        {
            const auto stamp = LowMachMixtureSolver::qbmm_family_stamp(*f);
            w.word(stamp.catalog_fingerprint);
            w.word(stamp.family_fingerprint);
            w.number(stamp.mass_scale_kg);
        }
    }
    w.word(static_cast<std::uint64_t>(opts.qbmm_model.family_transport));
    w.word(static_cast<std::uint64_t>(opts.qbmm_model.velocity));
    w.number(opts.qbmm_model.kinetic_cfl);
    w.signed_int(opts.qbmm_model.maximum_kinetic_substeps);
    w.number(opts.qbmm_model.linear_cfl);
    w.signed_int(opts.qbmm_model.maximum_linear_substeps);
    w.word(static_cast<std::uint64_t>(opts.qbmm_model.linear_slope_limiter));
    w.flag(opts.qbmm_model.bulk_gas_conversion);
    w.flag(opts.qbmm_model.capillarity);
    w.word(static_cast<std::uint64_t>(opts.qbmm_capillary_energy_basis));
    w.word(opts.qbmm_surface_tension_laws.size());
    for (const auto& law : opts.qbmm_surface_tension_laws)
    {
        w.flag(bool(law));
        if (law)
            w.text(surface_tension_law_signature(*law));
    }
    w.flag(bool(opts.qbmm_bulk_gas_pool));
    if (opts.qbmm_bulk_gas_pool)
        w.word(opts.qbmm_bulk_gas_pool->fingerprint());

    w.word(opts.eqmom_families.size());
    for (const auto& f : opts.eqmom_families)
    {
        w.flag(bool(f));
        if (f)
            w.blob(f->canonical_bytes());
    }
    w.word(static_cast<std::uint64_t>(opts.eqmom_model.scheme));
    w.flag(opts.eqmom_model.use_supplied_drift);
    w.number(opts.eqmom_model.kinetic_cfl);
    w.number(opts.eqmom_model.linear_cfl);
    w.word(opts.eqmom_model.maximum_substeps);
    w.flag(opts.eqmom_model.beta_reduction.has_value());
    if (opts.eqmom_model.beta_reduction)
    {
        w.number(opts.eqmom_model.beta_reduction->maximum_between_primary_fraction);
        w.number(opts.eqmom_model.beta_reduction->maximum_raw_defect);
        w.number(opts.eqmom_model.beta_reduction->maximum_central_defect);
    }
    w.flag(opts.eqmom_model.capillary_domain.small_size_continuation_certified);
    w.flag(opts.eqmom_model.capillary_domain.unbounded_tail_certified);
    w.flag(opts.eqmom_model.capillary_branch.internal_pressure_interval.has_value());
    if (const auto iv = opts.eqmom_model.capillary_branch.internal_pressure_interval)
    {
        w.number(iv->lower);
        w.number(iv->upper);
    }
    w.optional_number(opts.eqmom_model.capillary_branch.pressure_seed_pa);
    w.word(opts.eqmom_surface_tension_laws.size());
    for (const auto& law : opts.eqmom_surface_tension_laws)
    {
        w.flag(bool(law));
        if (law)
            w.text(surface_tension_law_signature(*law));
    }
    w.word(opts.eqmom_slip_laws.size());
    for (const auto& law : opts.eqmom_slip_laws)
    {
        w.flag(bool(law));
        if (law)
        {
            w.text(law->identity);
            w.word(law->revision);
            w.word(law->catalog_fingerprint);
        }
    }

    write_turbulence_options(w, opts.turbulence, d.eos.front()->catalog().fingerprint());

    w.flag(motion != nullptr);
    if (motion)
    {
        w.text(motion->mesh_family());
        write_motion_options(w, motion->options());
        const auto& edges = motion->reference_geometry_edges();
        for (const auto& ax : edges)
            w.double_vector(ax);
    }
    return std::move(w.bytes);
}

std::vector<std::byte> Access::serialize_solver_shard(
    const LowMachMixtureSolver& solver, const LowMachMixtureSolver::PlanarMotion* motion)
{
    const auto& d = *solver.d;
    const auto& mesh = *d.mesh;
    const auto& state = d.accepted;
    IoWriter qbmm_metadata;

    collective_detail::collective_local_validation(mesh, "Coupled v14 solver serialization state",
        [&]
        {
            require(d.initialized && d.epoch == mesh_geometry_epoch(mesh),
                "Coupled v14 restart requires an initialized solver on its current accepted geometry.");
            require(d.trial_nonce != 0 && d.trial_nonce != std::numeric_limits<std::uint64_t>::max(),
                "Coupled v14 restart generation is invalid or exhausted.");
            require(!motion || (motion->mesh_ptr().get() == d.mesh.get() && !motion->has_active_trial()),
                "Coupled v14 planar restart requires an idle motion authority on the live mesh.");
            qbmm_detail::validate_state(d.options, state);
            for (const auto& cell : state.cells)
                eqmom_native_detail::validate_accepted_stock(d.options, cell);
            if (d.turbulence)
                require(
                    bool(d.turbulence->accepted_candidate()), "Coupled v14 restart lacks accepted turbulence state.");
            if (d.qbmm_publication)
            {
                const auto& pub = *d.qbmm_publication;
                qbmm_metadata.flag(pub.balances.has_value());
                if (pub.balances)
                    write_qbmm_balances(qbmm_metadata, *pub.balances);
                qbmm_metadata.flag(bool(pub.controller_diagnostics));
                if (pub.controller_diagnostics)
                    write_qbmm_controller(qbmm_metadata, *pub.controller_diagnostics);
            }
        });
    require_uniform_bytes(mesh, qbmm_metadata.bytes, "Coupled v14 QBMM interval metadata disagree across ranks");

    IoWriter w;
    w.word(partition_fingerprint(mesh));
    w.word(geometry_fingerprint(mesh));
    w.number(state.time);
    w.word(state.revision);
    w.number(state.thermodynamic_pressure);
    w.word(d.trial_nonce);
    w.word(d.logical_geometry);

    w.word(state.qbmm_families.size());
    for (const auto& st : state.qbmm_families)
    {
        w.flag(st.has_value());
        if (st)
        {
            w.word(st->catalog_fingerprint);
            w.word(st->family_fingerprint);
            w.number(st->mass_scale_kg);
        }
    }

    w.flag(d.active_body_acceleration.has_value());
    if (d.active_body_acceleration)
        w.vector(Vector(*d.active_body_acceleration));
    w.flag(d.accepted_count_only_body_acceleration.has_value());
    if (d.accepted_count_only_body_acceleration)
        w.vector(Vector(*d.accepted_count_only_body_acceleration));
    w.flag(d.explicit_family_force_recorded);
    w.flag(d.count_only_force_provenance_recorded);
    w.flag(d.qbmm_legacy_default_only);
    w.flag(d.accepted_qbmm_controller.has_value());
    if (d.accepted_qbmm_controller)
        w.word(*d.accepted_qbmm_controller);

    w.flag(motion != nullptr);
    if (motion)
    {
        w.number(motion->snapshot().surface_elevation());
        const auto frame = solver.capture_planar_motion_frame(*motion, true);
        w.double_vector(frame.old_volumes);
        w.double_vector(frame.new_volumes);
        w.double_vector(frame.swept_rates);
        write_motion_diagnostics(w, frame.diagnostics);
    }

    w.flag(bool(d.qbmm_publication));
    if (d.qbmm_publication)
    {
        const auto& pub = *d.qbmm_publication;
        w.word(static_cast<std::uint64_t>(pub.origin));
        const auto history = pub.history == Solver::QbmmReceiptHistory::Available
                                 ? Solver::QbmmReceiptHistory::UnavailableAfterPortableRestart
                                 : pub.history;
        w.word(static_cast<std::uint64_t>(history));
        w.flag(pub.archived_generation.has_value());
        if (pub.archived_generation)
            w.word(*pub.archived_generation);
        w.word(pub.shape_diagnostics_version);
        w.flag(pub.planar_wall_interval.has_value());
        if (pub.planar_wall_interval)
        {
            w.number(pub.planar_wall_interval->old_surface);
            w.number(pub.planar_wall_interval->new_surface);
            w.number(pub.planar_wall_interval->time_step);
        }
        w.flag(pub.forced_family_interval.has_value());
        if (pub.forced_family_interval)
        {
            w.number(pub.forced_family_interval->old_time);
            w.number(pub.forced_family_interval->time_step);
            w.vector(pub.forced_family_interval->local_body);
            w.vector(pub.forced_family_interval->local_other);
            w.vector(pub.forced_family_interval->local_external);
        }
        w.blob(qbmm_metadata.bytes);
    }

    const std::size_t nc = mesh.num_owned_cells();
    const std::size_t nf = mesh.num_owned_faces();
    w.word(nc);
    w.word(nf);
    const std::size_t phases = d.eos.size();
    const std::size_t species = d.eos.front()->catalog().species().size();
    for (std::size_t c = 0; c < nc; ++c)
    {
        const auto& cell = state.cells[c];
        w.vector(cell.velocity);
        w.number(cell.mechanical_pressure);
        w.word(cell.drift_velocity.size());
        for (const auto& dv : cell.drift_velocity)
            w.vector(dv);
        w.word(phases);
        for (std::size_t a = 0; a < phases; ++a)
        {
            const auto& ph = cell.phases[a];
            w.number(ph.absolute_pressure);
            w.number(ph.internal_energy);
            w.number(ph.temperature);
            require(ph.moles.size() == species, "Invalid cell species width during v14 serialization.");
            for (const double mol : ph.moles)
                w.number(mol);
            const bool has_n = a < cell.phase_numbers.size() && cell.phase_numbers[a].has_value();
            w.flag(has_n);
            if (has_n)
                w.number(*cell.phase_numbers[a]);
            const bool has_q = a < cell.qbmm_shape.size() && cell.qbmm_shape[a].has_value();
            w.flag(has_q);
            if (has_q)
            {
                w.number(cell.qbmm_shape[a]->H2);
                w.number(cell.qbmm_shape[a]->H3);
            }
            const bool has_kc = a < cell.qbmm_kinetic_closure.size() && cell.qbmm_kinetic_closure[a].has_value();
            w.flag(has_kc);
            if (has_kc)
            {
                const auto& kc = *cell.qbmm_kinetic_closure[a];
                w.word(kc.active_atoms);
                w.vector(kc.node_velocities[0]);
                w.vector(kc.node_velocities[1]);
                w.vector(kc.drift_momentum);
            }
            const bool has_eq = a < cell.eqmom_shape.size() && cell.eqmom_shape[a].has_value();
            w.flag(has_eq);
            if (has_eq)
            {
                const auto& eq = *cell.eqmom_shape[a];
                w.double_vector(eq.extra_scalars);
                w.word(eq.omitted_count_segment);
                w.word(eq.omitted_mass_moment_segment);
            }
            const bool has_dm =
                a < cell.eqmom_kinetic_drift_momentum.size() && cell.eqmom_kinetic_drift_momentum[a].has_value();
            w.flag(has_dm);
            if (has_dm)
                w.vector(*cell.eqmom_kinetic_drift_momentum[a]);
        }
        w.word(cell.eqmom_kinetic_drift_momentum.size());
        w.double_vector(cell.qbmm_kinetic_eos_volumes);
        w.optional_number(cell.turbulent_kinetic_energy);
        w.optional_number(cell.specific_dissipation_rate);
    }

    for (std::size_t f = 0; f < nf; ++f)
        w.number(d.flux.owned_value(static_cast<LO>(f)));

    w.flag(bool(d.turbulence));
    if (d.turbulence)
    {
        const auto& cand = *d.turbulence->accepted_candidate();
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

    IoWriter global_diag;
    write_global_diagnostics(global_diag, d.diagnostics);
    w.blob(global_diag.bytes);

    if (d.diagnostics.vessel_thermal)
    {
        const auto& recs = d.diagnostics.vessel_thermal->face_receipts;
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

    return std::move(w.bytes);
}

Access::PreparedRestore Access::preflight_solver_shard(const LowMachMixtureSolver& solver,
    const LowMachMixtureSolver::PlanarMotion* motion, std::span<const std::byte> shard,
    const std::function<void(const LowMachMixtureSolver::State&)>& validate_cells)
{
    const auto& d = *solver.d;
    const auto& mesh = *d.mesh;
    const std::size_t phases = d.eos.size();
    const std::size_t species = d.eos.front()->catalog().species().size();

    PreparedRestore out{};
    std::span<const std::byte> global_diag_bytes, motion_diag_bytes, qbmm_metadata;
    std::shared_ptr<Solver::QbmmPublication> publication;
    std::uint64_t part_fp = 0;

    collective_detail::collective_local_validation(mesh, "Coupled v14 solver shard preflight",
        [&]
        {
            require(
                d.trial_nonce != std::numeric_limits<std::uint64_t>::max(), "Coupled v14 solver generation exhausted.");
            require(d.epoch == mesh_geometry_epoch(mesh),
                "Coupled v14 restore requires solver on current accepted geometry.");
            require(!motion || (motion->mesh_ptr().get() == d.mesh.get() && !motion->has_active_trial()),
                "Coupled v14 planar restore requires its idle motion authority.");

            IoReader r(shard);
            part_fp = r.word();
            require(part_fp == partition_fingerprint(mesh), "Coupled v14 partition or topology differs.");
            out.archived_geometry = r.word();
            out.state.time = r.number();
            out.state.revision = r.word();
            out.state.thermodynamic_pressure = r.number();
            out.saved_trial_nonce = r.word();
            (void) r.word(); // saved logical geometry
            require(out.state.time >= 0 && out.saved_trial_nonce > 0 &&
                        out.saved_trial_nonce != std::numeric_limits<std::uint64_t>::max(),
                "Invalid coupled v14 solver frame.");

            const std::size_t fam_count = r.word();
            require(fam_count == d.options.qbmm_families.size(), "Coupled v14 QBMM family layout count differs.");
            out.state.qbmm_families.resize(fam_count);
            for (std::size_t a = 0; a < fam_count; ++a)
            {
                const bool present = r.flag();
                require(present == bool(d.options.qbmm_families[a]), "Coupled v14 QBMM family binding differs.");
                if (present)
                {
                    auto& st = out.state.qbmm_families[a].emplace();
                    st.catalog_fingerprint = r.word();
                    st.family_fingerprint = r.word();
                    st.mass_scale_kg = r.number();
                    require(st == LowMachMixtureSolver::qbmm_family_stamp(*d.options.qbmm_families[a]),
                        "Coupled v14 QBMM family stamp differs.");
                }
            }

            if (r.flag())
            {
                const auto v = r.vector();
                require(!d.controller_active || d.active_body_acceleration == acceleration_components(v),
                    "Coupled v14 body acceleration differs from active controller.");
            }
            else
                require(!d.controller_active || !d.active_body_acceleration.has_value(),
                    "Coupled v14 archive lacks controller body acceleration.");
            if (r.flag())
                out.count_only_body_acceleration = acceleration_components(r.vector());
            out.explicit_family_force_recorded = r.flag();
            out.count_only_force_provenance_recorded = r.flag();
            out.qbmm_legacy_default_only = r.flag();
            if (r.flag())
                out.accepted_qbmm_controller = r.word();

            out.has_motion = r.flag();
            require(out.has_motion == (motion != nullptr), "Coupled v14 planar motion presence differs.");
            if (out.has_motion)
            {
                out.surface_elevation = r.number();
                out.motion_old_volumes = r.double_vector();
                out.motion_new_volumes = r.double_vector();
                out.motion_swept_rates = r.double_vector();
                const auto remaining = r.remaining;
                out.motion_diagnostics = read_motion_diagnostics(r);
                motion_diag_bytes = remaining.first(remaining.size() - r.remaining.size());
                validate_motion_frame(mesh, motion->options(), out.surface_elevation, out.motion_diagnostics,
                    out.motion_old_volumes, out.motion_new_volumes, out.motion_swept_rates);
            }

            if (r.flag())
            {
                auto pub = std::make_shared<Solver::QbmmPublication>();
                pub->origin = LowMachMixtureSolver::QbmmStateOrigin::PortableRestart;
                (void) r.word(); // origin
                using History = Solver::QbmmReceiptHistory;
                pub->history = static_cast<History>(r.word());
                require(pub->history == History::NoInterval ||
                            pub->history == History::UnavailableAfterPortableRestart ||
                            pub->history == History::UnavailableAfterCountOnlyMigration,
                    "Coupled v14 QBMM history claims unavailable raw receipts.");
                pub->archived_generation = r.flag() ? r.word() : out.saved_trial_nonce;
                pub->shape_diagnostics_version = r.word();
                if (r.flag())
                {
                    auto& wi = pub->planar_wall_interval.emplace();
                    wi.old_surface = r.number();
                    wi.new_surface = r.number();
                    wi.time_step = r.number();
                }
                if (r.flag())
                {
                    auto& fi = pub->forced_family_interval.emplace();
                    fi.old_time = r.number();
                    fi.time_step = r.number();
                    fi.local_body = r.vector();
                    fi.local_other = r.vector();
                    fi.local_external = r.vector();
                }
                qbmm_metadata = r.blob();
                publication = std::move(pub);
            }

            const std::size_t nc = r.word();
            const std::size_t nf = r.word();
            require(nc == mesh.num_owned_cells() && nf == mesh.num_owned_faces(),
                "Coupled v14 cell or face count differs from receiving partition.");
            out.state.cells.resize(nc);
            for (std::size_t c = 0; c < nc; ++c)
            {
                auto& cell = out.state.cells[c];
                cell.velocity = r.vector();
                cell.mechanical_pressure = r.number();
                const std::size_t nd = r.bounded_count(3 * coupled_restart_io::word_size);
                cell.drift_velocity.resize(nd);
                for (auto& dv : cell.drift_velocity)
                    dv = r.vector();
                const std::size_t np = r.word();
                require(np == phases, "Coupled v14 cell phase count differs.");
                cell.phases.resize(phases);
                cell.phase_numbers.resize(phases);
                cell.qbmm_shape.resize(d.options.qbmm_families.size());
                if (uses_qbmm_kinetic_transport(d.options.qbmm_model))
                    cell.qbmm_kinetic_closure.resize(phases);
                if (!d.options.eqmom_families.empty())
                    cell.eqmom_shape.resize(d.options.eqmom_families.size());
                std::vector<std::optional<Vector>> drift_mom(phases);
                for (std::size_t a = 0; a < phases; ++a)
                {
                    auto& ph = cell.phases[a];
                    ph.thermodynamics = d.eos[a];
                    ph.absolute_pressure = r.number();
                    ph.internal_energy = r.number();
                    ph.temperature = r.number();
                    ph.moles.resize(species);
                    for (double& mol : ph.moles)
                    {
                        mol = r.number();
                        require(mol >= 0.0, "Negative species moles in coupled v14 restart.");
                    }
                    if (r.flag())
                    {
                        const double n = r.number();
                        require(n >= 0.0, "Negative phase number in coupled v14 restart.");
                        cell.phase_numbers[a] = n;
                    }
                    if (r.flag())
                    {
                        require(a < d.options.qbmm_families.size() && d.options.qbmm_families[a],
                            "Unexpected QBMM shape in coupled v14 restart.");
                        auto& qs = cell.qbmm_shape[a].emplace();
                        qs.H2 = r.number();
                        qs.H3 = r.number();
                    }
                    if (r.flag())
                    {
                        require(
                            uses_qbmm_kinetic_transport(d.options.qbmm_model) && a < cell.qbmm_kinetic_closure.size(),
                            "Unexpected kinetic closure in coupled v14 restart.");
                        auto& kc = cell.qbmm_kinetic_closure[a].emplace();
                        kc.active_atoms = r.word();
                        require(kc.active_atoms <= kc.node_velocities.size(), "Invalid kinetic atom count.");
                        kc.node_velocities[0] = r.vector();
                        kc.node_velocities[1] = r.vector();
                        kc.drift_momentum = r.vector();
                    }
                    if (r.flag())
                    {
                        require(a < d.options.eqmom_families.size() && d.options.eqmom_families[a],
                            "Unexpected EQMOM shape in coupled v14 restart.");
                        auto& eq = cell.eqmom_shape[a].emplace();
                        eq.extra_scalars = r.double_vector();
                        const std::uint64_t oc = r.word();
                        const std::uint64_t om = r.word();
                        const auto& schema = *d.options.eqmom_families[a];
                        require(eq.extra_scalars.size() == schema.extra_scalar_count() &&
                                    oc < schema.segments().size() && om < schema.segments().size(),
                            "Invalid EQMOM compact shape dimensions or omission indices in v14 restart.");
                        eq.omitted_count_segment = static_cast<std::uint32_t>(oc);
                        eq.omitted_mass_moment_segment = static_cast<std::uint32_t>(om);
                    }
                    if (r.flag())
                    {
                        require(!d.options.eqmom_families.empty(),
                            "Unexpected EQMOM drift momentum in coupled v14 restart.");
                        drift_mom[a] = r.vector();
                    }
                }
                const std::size_t dm_size = r.word();
                if (!d.options.eqmom_families.empty())
                {
                    require(dm_size == phases, "Invalid EQMOM drift momentum vector width.");
                    cell.eqmom_kinetic_drift_momentum = std::move(drift_mom);
                }
                else
                    require(dm_size == 0, "Unexpected EQMOM drift momentum vector width.");
                cell.qbmm_kinetic_eos_volumes = r.double_vector();
                cell.turbulent_kinetic_energy = r.optional_number();
                cell.specific_dissipation_rate = r.optional_number();
                if (d.turbulence)
                    require(cell.turbulent_kinetic_energy.has_value() && cell.specific_dissipation_rate.has_value() &&
                                *cell.turbulent_kinetic_energy >= d.options.turbulence.min_turbulent_kinetic_energy &&
                                *cell.specific_dissipation_rate >= d.options.turbulence.min_specific_dissipation_rate,
                        "Coupled v14 restart turbulence cell state missing or below floor.");
                else
                    require(!cell.turbulent_kinetic_energy.has_value() && !cell.specific_dissipation_rate.has_value(),
                        "Coupled v14 laminar restart receiver rejected archived turbulence cell fields.");
            }

            out.face_flux.resize(nf);
            for (double& fval : out.face_flux)
                fval = r.number();

            const bool has_turb = r.flag();
            require(has_turb == bool(d.turbulence), "Coupled v14 turbulence attachment differs.");
            if (has_turb)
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
                require(cand->k.size() == nc && cand->omega.size() == nc && cand->nu_t.size() == nc &&
                            cand->mu_t.size() == nc && cand->k_t.size() == nc && cand->wall_distance.size() == nc,
                    "Coupled v14 turbulence candidate vector sizes differ from live mesh.");
                out.turbulence_candidate = std::move(cand);
            }

            global_diag_bytes = r.blob();
            IoReader diag_reader(global_diag_bytes);
            out.diagnostics = read_global_diagnostics(diag_reader, phases, species);
            require(diag_reader.remaining.empty(), "Trailing bytes in coupled v14 global diagnostics.");
            if (publication)
            {
                IoReader metadata(qbmm_metadata);
                if (metadata.flag())
                    publication->balances = read_qbmm_balances(metadata, out.diagnostics, d.eos.front()->catalog());
                if (metadata.flag())
                    publication->controller_diagnostics = read_qbmm_controller(metadata, out.diagnostics, phases);
                require(metadata.remaining.empty(), "Trailing bytes in coupled v14 QBMM interval metadata.");
                out.publication = std::move(publication);
            }
            require((out.publication && out.publication->balances.has_value()) ==
                        (!d.options.qbmm_families.empty() && out.diagnostics.correctors > 0),
                "Coupled v14 QBMM balance presence differs from the accepted interval.");
            if (out.diagnostics.turbulence && out.turbulence_candidate)
                out.diagnostics.turbulence->cells = out.turbulence_candidate->diagnostics.cells;

            if (out.diagnostics.vessel_thermal)
            {
                const std::size_t n_rec = r.word();
                require(n_rec <= nf, "Coupled v14 vessel thermal face receipt count exceeds owned faces.");
                auto& recs = out.diagnostics.vessel_thermal->face_receipts;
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
            require(r.remaining.empty(), "Trailing bytes in coupled v14 solver shard.");

            const auto execution = acquire_mesh_execution(mesh);
            qbmm_detail::validate_state(d.options, out.state);
            for (const auto& cell : out.state.cells)
            {
                eqmom_native_detail::validate_accepted_stock(d.options, cell);
                qbmm_native_law_detail::validate_kinetic_closure(d.options, mesh, cell);
            }
            qbmm_restart_detail::validate_restart_cells(
                mesh, d.options, out.state, out.has_motion, false, out.motion_new_volumes);
            // Escape is a separate population flux. The carrier still follows the wall.
            for (std::size_t f = 0; f < nf; ++f)
                if (mesh.is_geometry_exterior_face(static_cast<LO>(f)))
                    require(out.face_flux[f] == (out.has_motion ? out.motion_swept_rates[f] : 0.),
                        "Coupled v14 exterior carrier flux differs from the accepted wall motion.");
            if (validate_cells)
                validate_cells(out.state);
        });

    require_uniform_bytes(mesh, global_diag_bytes, "Coupled v14 flow diagnostics disagree across ranks");
    require_uniform_bytes(mesh, motion_diag_bytes, "Coupled v14 motion diagnostics disagree across ranks");
    require_uniform_bytes(mesh, qbmm_metadata, "Coupled v14 QBMM interval metadata disagree across ranks");
    if (out.publication)
    {
        collective_detail::require_uniform_value(
            mesh, static_cast<int>(out.publication->history), "Coupled v14 QBMM receipt history");
        collective_detail::require_uniform_value(
            mesh, *out.publication->archived_generation, "Coupled v14 QBMM archived provenance");
        collective_detail::require_uniform_value(
            mesh, out.publication->shape_diagnostics_version, "Coupled v14 QBMM shape diagnostics version");
    }
    collective_detail::require_uniform_value(mesh, out.state.time, "Coupled v14 accepted time");
    collective_detail::require_uniform_value(mesh, out.state.revision, "Coupled v14 accepted revision");
    collective_detail::require_uniform_value(
        mesh, out.state.thermodynamic_pressure, "Coupled v14 thermodynamic pressure");
    collective_detail::require_uniform_value(mesh, out.saved_trial_nonce, "Coupled v14 trial generation");
    if (out.has_motion)
        collective_detail::require_uniform_value(mesh, out.surface_elevation, "Coupled v14 surface elevation");
    return out;
}

void Access::apply_prepared_restore(LowMachMixtureSolver& solver, LowMachMixtureSolver::PlanarMotion* motion,
    const LowMachMixtureSolver::ControllerLease* controller, PreparedRestore&& prepared,
    const std::function<void()>& on_staged_before_publish)
{
    solver.require_controller(controller);
    auto& d = *solver.d;
    const auto& mesh = *d.mesh;
    const auto generation = std::max(d.trial_nonce, prepared.saved_trial_nonce) + 1;
    const auto stage_turbulence = [&]
    {
        if (d.turbulence)
            prepared.turbulence_candidate = d.turbulence->stage_candidate(
                d.options, *prepared.turbulence_candidate, prepared.diagnostics, &prepared.state);
    };
    const auto rebind_vessel_epoch = [&]
    {
        if (prepared.diagnostics.vessel_thermal)
            prepared.diagnostics.vessel_thermal->geometry_epoch = mesh_geometry_epoch(mesh);
    };

    if (motion)
    {
        auto accepted_frame = solver.capture_planar_motion_frame(*motion, true);
        const bool stage_geom = motion->snapshot().surface_elevation() != prepared.surface_elevation;
        try
        {
            if (stage_geom)
                LowMachMixtureSolver::stage_coupled_planar_restart(
                    *motion, prepared.surface_elevation, accepted_frame.preserve);
            collective_detail::collective_local_validation(mesh, "Coupled v14 planar restored geometry",
                [&]
                {
                    require(geometry_fingerprint(mesh) == prepared.archived_geometry,
                        "Coupled v14 restored planar geometry differs from archived frame.");
                    const auto execution = acquire_mesh_execution(mesh);
                    for (std::size_t c = 0; c < prepared.motion_new_volumes.size(); ++c)
                        require(prepared.motion_new_volumes[c] == mesh.cell_volume(static_cast<LO>(c)),
                            "Coupled v14 planar new volumes differ from the staged geometry.");
                });
            if (stage_geom)
                d.refresh_numeric_geometry();
            d.stage_publication_fields(prepared.state, prepared.face_flux);
            stage_turbulence();
            rebind_vessel_epoch();
            if (on_staged_before_publish)
                on_staged_before_publish();
            if (stage_geom)
                motion->accept_trial();
        }
        catch (...)
        {
            const auto failure = std::current_exception();
            solver.rollback_planar_geometry(*motion, accepted_frame);
            std::rethrow_exception(failure);
        }
        const auto live_epoch = mesh_geometry_epoch(mesh);
        LowMachMixtureSolver::PlanarMotionFrame frame{live_epoch, true, std::move(prepared.motion_old_volumes),
            std::move(prepared.motion_new_volumes), std::move(prepared.motion_swept_rates),
            prepared.motion_diagnostics};
        LowMachMixtureSolver::apply_coupled_planar_frame(*motion, frame, live_epoch);
        d.publish_staged_fields();
        if (d.turbulence)
            d.turbulence->publish_staged_candidate(std::move(prepared.turbulence_candidate));
        d.accepted = std::move(prepared.state);
        d.diagnostics = std::move(prepared.diagnostics);
        d.qbmm_publication = std::move(prepared.publication);
        d.accepted_qbmm_controller = prepared.accepted_qbmm_controller;
        d.accepted_count_only_body_acceleration = prepared.count_only_body_acceleration;
        d.count_only_force_provenance_recorded = prepared.count_only_force_provenance_recorded;
        d.explicit_family_force_recorded = prepared.explicit_family_force_recorded;
        d.qbmm_legacy_default_only = prepared.qbmm_legacy_default_only;
        d.needs_restart_controller = false;
        d.initialized = true;
        d.trial_nonce = generation;
        if (!d.options.qbmm_families.empty() || !d.options.eqmom_families.empty() || d.qbmm_publication)
            d.accepted_planar_motion = LowMachMixtureSolver::planar_motion_authority(*motion);
        ++d.logical_geometry;
    }
    else
    {
        collective_detail::collective_local_validation(mesh, "Coupled v14 fixed geometry verification",
            [&]
            {
                require(geometry_fingerprint(mesh) == prepared.archived_geometry,
                    "Coupled v14 fixed mesh geometry differs from archived frame.");
            });
        d.stage_publication_fields(prepared.state, prepared.face_flux);
        stage_turbulence();
        rebind_vessel_epoch();
        if (on_staged_before_publish)
            on_staged_before_publish();
        d.publish_staged_fields();
        if (d.turbulence)
            d.turbulence->publish_staged_candidate(std::move(prepared.turbulence_candidate));
        d.accepted = std::move(prepared.state);
        d.diagnostics = std::move(prepared.diagnostics);
        d.qbmm_publication = std::move(prepared.publication);
        d.accepted_qbmm_controller = prepared.accepted_qbmm_controller;
        d.accepted_count_only_body_acceleration = prepared.count_only_body_acceleration;
        d.count_only_force_provenance_recorded = prepared.count_only_force_provenance_recorded;
        d.explicit_family_force_recorded = prepared.explicit_family_force_recorded;
        d.qbmm_legacy_default_only = prepared.qbmm_legacy_default_only;
        d.needs_restart_controller = false;
        d.initialized = true;
        d.trial_nonce = generation;
    }
}
} // namespace SimpleFluid::Reacting::coupled_restart_detail

namespace SimpleFluid::Reacting
{
void LowMachMixtureSolver::stage_coupled_planar_restart(PlanarMotion& motion, double surface_elevation, bool preserve)
{
    motion.stage_restart_geometry(surface_elevation, preserve);
}

void LowMachMixtureSolver::apply_coupled_planar_frame(
    PlanarMotion& motion, PlanarMotionFrame& frame, std::uint64_t live_epoch)
{
    motion.d_old_cell_volumes = std::move(frame.old_volumes);
    motion.d_new_cell_volumes = std::move(frame.new_volumes);
    motion.d_face_mesh_fluxes = std::move(frame.swept_rates);
    motion.d_diagnostics = frame.diagnostics;
    if (motion.d_diagnostics.time_step == 0)
        motion.d_diagnostics.old_geometry_epoch = live_epoch;
    motion.d_diagnostics.new_geometry_epoch = live_epoch;
    motion.d_diagnostics.trial_active = false;
}

LowMachMixtureSolver::PlanarMotion::Authority LowMachMixtureSolver::planar_motion_authority(
    const PlanarMotion& motion) noexcept
{
    return motion.d_authority;
}
} // namespace SimpleFluid::Reacting
