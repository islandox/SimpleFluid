/** @file LowMachCoupledRestartConfig.cc
 * @brief Canonical binding of the live solver configuration to v14 archives.
 */
#include "solvers/details/LowMachCoupledRestart.hh"

#include "MoM/QbmmBulkGasPool.hh"
#include "solvers/details/LowMachCoupledRestartIo.hh"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>

namespace SimpleFluid::Reacting::coupled_restart_detail
{
namespace
{
using IoWriter = coupled_restart_io::Writer;
using coupled_restart_io::require;
using Solver = LowMachMixtureSolver;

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

void write_eos_binding(
    IoWriter& w, const Solver::Options& opts, std::span<const std::shared_ptr<const MixtureThermodynamics>> providers)
{
    w.word(providers.size());
    for (std::size_t a = 0; a < providers.size(); ++a)
    {
        const auto& eos = *providers[a];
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
}

void write_qbmm_binding(IoWriter& w, const Solver::Options& opts)
{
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
}

void write_eqmom_binding(IoWriter& w, const Solver::Options& opts)
{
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

    write_eos_binding(w, opts, d.eos);
    write_wall_momentum_options(w, opts.wall_momentum);
    write_qbmm_binding(w, opts);
    write_eqmom_binding(w, opts);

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
    // Preserve the original v14 byte stream for inherited or explicitly identical policies.
    // Encode both roles in a fixed order so swapping their policies changes the binding.
    if (opts.momentum_linear || opts.carrier_transport_linear)
    {
        const auto encode = [](LinearSolverOptions policy)
        {
            // Agreement treats signed zeros alike. Leave the original base bytes above untouched.
            if (policy.absolute_tolerance == 0.)
                policy.absolute_tolerance = 0.;
            IoWriter record;
            record.linear_solver_options(policy);
            return std::move(record.bytes);
        };
        const auto base = encode(opts.linear), momentum = encode(d.momentum_linear),
                   carrier = encode(d.carrier_transport_linear);
        if (momentum != base || carrier != base)
        {
            w.text("low-mach-linear-policies-v1");
            w.blob(momentum);
            w.blob(carrier);
        }
    }
    return std::move(w.bytes);
}
} // namespace SimpleFluid::Reacting::coupled_restart_detail
