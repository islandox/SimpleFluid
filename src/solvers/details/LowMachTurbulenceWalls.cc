/** @file LowMachTurbulenceWalls.cc
 * @brief Turbulence admission, solid-wall data, and geometry epoch management.
 */
#include "solvers/details/LowMachTurbulenceImpl.hh"

#include "FVM/details/OperatorDetails.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/turbulence/SSTKOmegaEquation.hh"
#include "equations/turbulence/SSTSASSource.hh"
#include "equations/turbulence/TurbulenceEquationCommon.hh"
#include "geometry/GeometryEpoch.hh"
#include "solvers/WallDistanceSolveDriver.hh"
#include "solvers/details/LowMachMixtureSolverInternal.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting::turbulence_detail
{
namespace
{
using low_mach_detail::check;
using WallCondition = Flow::WallVelocityCondition;
using WallPolicy = Flow::WallMomentumPolicy;

constexpr std::size_t max_cached_wall_epochs = 16;

bool is_solid_wall_condition(WallCondition condition) noexcept
{
    return condition == WallCondition::NoSlip || condition == WallCondition::PrescribedTangentialWall ||
           condition == WallCondition::MovingCapNoSlip;
}

bool is_free_cap_or_slip(WallCondition condition) noexcept
{
    return condition == WallCondition::MovingFreeSurfaceCap || condition == WallCondition::Slip;
}

void require_uniform_string(const Mesh& mesh, std::string_view value, const char* what)
{
    collective_detail::require_uniform_value(mesh, value.size(), what);
    for (const unsigned char byte : value)
        collective_detail::require_uniform_value(mesh, static_cast<int>(byte), what);
}

void require_patch_exists_globally(const Mesh& mesh, const std::string& name, const char* context)
{
    int local_found = 0, global_found = 0;
    for (const auto& [batch_id, batch] : mesh.boundary_batches())
    {
        if (mesh.boundary_batch_name(batch_id) == name)
        {
            for (const LO face : batch.face_lids)
                if (mesh.is_owned_face(face) && mesh.is_geometry_exterior_face(face))
                {
                    local_found = 1;
                    break;
                }
        }
    }
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_found, &global_found);
    check(global_found != 0, context);
}

void validate_scalar_bc_map(
    const Mesh& mesh, const BoundaryConditionMap& map, double floor_value, bool allow_zero_dirichlet, const char* what)
{
    collective_detail::require_uniform_value(mesh, map.size(), what);
    collective_detail::collective_local_validation(mesh, what,
        [&]
        {
            for (const auto& [name, bc] : map)
            {
                check(bc.type == BoundaryConditionType::Dirichlet || bc.type == BoundaryConditionType::Neumann,
                    "Low-Mach turbulence scalar boundary conditions support Dirichlet and Neumann only.");
                check(std::isfinite(bc.value), "Low-Mach turbulence scalar boundary value must be finite.");
                if (bc.type == BoundaryConditionType::Dirichlet)
                {
                    const double min_allowed = allow_zero_dirichlet ? 0.0 : floor_value;
                    check(bc.value >= min_allowed,
                        "Low-Mach turbulence scalar Dirichlet boundary value violates lower bound.");
                }
            }
        });
    for (const auto& [name, bc] : map)
    {
        require_uniform_string(mesh, name, what);
        collective_detail::require_uniform_value(mesh, static_cast<int>(bc.type), what);
        collective_detail::require_uniform_value(mesh, bc.value, what);
        require_patch_exists_globally(mesh, name, "Configured turbulence scalar boundary patch does not exist.");
    }
}
} // namespace

std::vector<std::string> State::Impl::resolve_solid_wall_names(const Mesh& mesh, const Flow::Options& options)
{
    const bool physical_walls = options.wall_momentum.policy == WallPolicy::PhysicalViscousWalls;
    std::vector<std::string> names;
    if (!options.turbulence.wall_distance_boundaries.empty())
    {
        names = options.turbulence.wall_distance_boundaries;
        for (const auto& name : options.turbulence.wall_distance_boundaries)
            require_uniform_string(mesh, name, "Turbulence wall-distance patch name");
        std::sort(names.begin(), names.end());
        names.erase(std::unique(names.begin(), names.end()), names.end());
        for (const auto& name : names)
        {
            require_patch_exists_globally(
                mesh, name, "Configured turbulence wall-distance patch has no exterior physical boundary faces.");
            if (physical_walls)
            {
                const auto it = options.wall_momentum.patches.find(name);
                check(it != options.wall_momentum.patches.end() && !is_free_cap_or_slip(it->second.condition),
                    "Turbulence solid-wall distance cannot anchor on MovingFreeSurfaceCap or Slip boundaries.");
            }
        }
        return names;
    }
    if (physical_walls)
    {
        for (const auto& [name, patch] : options.wall_momentum.patches)
            if (is_solid_wall_condition(patch.condition))
                names.push_back(name);
        std::sort(names.begin(), names.end());
        names.erase(std::unique(names.begin(), names.end()), names.end());
    }
    return names;
}

std::vector<std::string> State::Impl::resolve_sst_wall_treatment_names(
    const Mesh& mesh, const Flow::Options& options, const std::vector<std::string>& solid_walls)
{
    if (options.turbulence.wall_treatment != TurbulenceWallTreatmentType::ResolvedLowReSST)
        return {};
    std::vector<std::string> names = options.turbulence.wall_options.boundary_names;
    if (names.empty())
        names = solid_walls;
    else
    {
        for (const auto& name : names)
            require_uniform_string(mesh, name, "Resolved SST wall patch name");
        std::sort(names.begin(), names.end());
        names.erase(std::unique(names.begin(), names.end()), names.end());
        for (const auto& name : names)
        {
            require_patch_exists_globally(mesh, name, "Resolved SST wall patch does not exist.");
            if (options.wall_momentum.policy == WallPolicy::PhysicalViscousWalls)
            {
                const auto it = options.wall_momentum.patches.find(name);
                check(it != options.wall_momentum.patches.end() && !is_free_cap_or_slip(it->second.condition),
                    "Resolved SST wall treatment cannot bind to MovingFreeSurfaceCap or Slip boundaries.");
            }
        }
    }
    check(!names.empty(), "ResolvedLowReSST requires at least one solid wall patch.");
    return names;
}

void State::validate_options(const Mesh& mesh, const Flow::Options& options)
{
    collective_detail::require_uniform_value(
        mesh, static_cast<int>(options.turbulence.model), "Low-Mach turbulence model");
    if (!active(options))
        return;

    const auto& t = options.turbulence;
    collective_detail::require_uniform_value(mesh, static_cast<int>(t.wall_treatment), "Turbulence wall treatment");
    collective_detail::require_uniform_value(
        mesh, t.wall_distance_boundaries.size(), "Turbulence wall-distance patch count");
    collective_detail::require_uniform_value(
        mesh, t.wall_options.boundary_names.size(), "Resolved SST wall patch count");
    collective_detail::require_uniform_value(mesh, int(t.initial_wall_distance.has_value()), "Wall distance override");
    collective_detail::require_uniform_value(
        mesh, int(bool(t.mixture_specific_heat_capacity)), "Mixture cp callback presence");
    collective_detail::require_uniform_value(
        mesh, int(t.declared_specific_heat_capacity.has_value()), "Declared mixture cp presence");
    collective_detail::collective_local_validation(mesh, "Low-Mach turbulence options",
        [&]
        {
            check(t.model == TurbulenceModelType::SSTKOmega || t.model == TurbulenceModelType::SSTKOmegaSAS,
                "Low-Mach mixture turbulence supports SSTKOmega and SSTKOmegaSAS only.");
            check(t.wall_treatment == TurbulenceWallTreatmentType::None ||
                      t.wall_treatment == TurbulenceWallTreatmentType::ResolvedLowReSST,
                "Low-Mach mixture turbulence supports None and ResolvedLowReSST wall treatments only.");
            check(options.thermal_mode == PhaseThermalMode::Equilibrium,
                "Low-Mach mixture turbulence requires PhaseThermalMode::Equilibrium.");
            check(options.qbmm_model.velocity == QbmmModelOptions::Velocity::SharedCarrier,
                "Low-Mach mixture turbulence requires shared carrier velocity (drift/slip is rejected).");
            check(!options.eqmom_model.use_supplied_drift &&
                      std::none_of(options.eqmom_slip_laws.begin(), options.eqmom_slip_laws.end(),
                          [](const auto& law) { return bool(law); }),
                "Low-Mach mixture turbulence rejects EQMOM phase drift/slip.");
            if (t.declared_specific_heat_capacity)
                check(std::isfinite(*t.declared_specific_heat_capacity) && *t.declared_specific_heat_capacity > 0.0,
                    "Declared mixture specific heat capacity must be finite and positive.");
            check(std::isfinite(t.min_turbulent_kinetic_energy) && t.min_turbulent_kinetic_energy > 0.0 &&
                      std::isfinite(t.min_specific_dissipation_rate) && t.min_specific_dissipation_rate > 0.0,
                "Turbulence lower floors must be finite and positive.");
            check(std::isfinite(t.initial_turbulent_kinetic_energy) &&
                      t.initial_turbulent_kinetic_energy >= t.min_turbulent_kinetic_energy &&
                      std::isfinite(t.initial_specific_dissipation_rate) &&
                      t.initial_specific_dissipation_rate >= t.min_specific_dissipation_rate,
                "Turbulence initial k and omega must be finite and satisfy configured floors.");
            check(std::isfinite(t.turbulent_prandtl_number) && t.turbulent_prandtl_number > 0.0,
                "Turbulent Prandtl number must be finite and positive.");
            if (t.initial_wall_distance)
                check(std::isfinite(*t.initial_wall_distance) && *t.initial_wall_distance > 0.0,
                    "Turbulence initial wall distance override must be finite and positive.");
            (void) SSTKOmegaEquation(t.sst_coefficients);
            if (t.model == TurbulenceModelType::SSTKOmegaSAS && t.sas.enabled)
                (void) SSTSASSource(t.sas);
            validate_wall_distance_equation_options(t.wall_distance_equation);
        });

    collective_detail::require_uniform_value(mesh, t.initial_turbulent_kinetic_energy, "Initial k");
    collective_detail::require_uniform_value(mesh, t.initial_specific_dissipation_rate, "Initial omega");
    collective_detail::require_uniform_value(mesh, t.min_turbulent_kinetic_energy, "Minimum k floor");
    collective_detail::require_uniform_value(mesh, t.min_specific_dissipation_rate, "Minimum omega floor");
    collective_detail::require_uniform_value(mesh, t.turbulent_prandtl_number, "Turbulent Prandtl number");
    if (t.initial_wall_distance)
        collective_detail::require_uniform_value(mesh, *t.initial_wall_distance, "Initial wall distance override");
    collective_detail::require_uniform_value(mesh, int(t.sas.enabled), "SST-SAS enabled");
    collective_detail::require_uniform_value(mesh, int(t.include_isotropic_reynolds_stress), "Reynolds stress toggle");
    collective_detail::require_uniform_value(mesh, static_cast<int>(t.gradient_scheme), "Turbulence gradient scheme");
    collective_detail::require_uniform_value(
        mesh, static_cast<int>(t.coefficient_interpolation), "Turbulence coefficient interpolation");
    if (t.declared_specific_heat_capacity)
        collective_detail::require_uniform_value(mesh, *t.declared_specific_heat_capacity, "Declared mixture cp value");

    const auto solid = Impl::resolve_solid_wall_names(mesh, options);
    if (!t.initial_wall_distance)
        check(
            !solid.empty(), "Turbulence wall distance requires solid wall boundary patches or initial_wall_distance.");
    const auto resolved = Impl::resolve_sst_wall_treatment_names(mesh, options, solid);
    if (t.wall_treatment == TurbulenceWallTreatmentType::ResolvedLowReSST)
    {
        collective_detail::collective_local_validation(mesh, "Low-Mach resolved SST wall options",
            [&]
            {
                auto normalized_wall = t.wall_options;
                normalized_wall.boundary_names = resolved;
                validate_turbulence_wall_treatment_options(normalized_wall);
                for (const auto r : t.wall_options.roughness_models)
                    check(r == TurbulenceWallRoughnessModel::Smooth, "ResolvedLowReSST requires smooth walls.");
            });
        collective_detail::require_uniform_value(
            mesh, t.wall_options.sst_omega_wall_coefficient, "Resolved SST omega wall coefficient");
    }
    validate_scalar_bc_map(mesh, t.k_boundary_conditions, t.min_turbulent_kinetic_energy,
        t.wall_treatment == TurbulenceWallTreatmentType::ResolvedLowReSST, "Turbulence k boundary conditions");
    validate_scalar_bc_map(
        mesh, t.omega_boundary_conditions, t.min_specific_dissipation_rate, false, "Turbulence omega BCs");
}

void State::validate_no_drift(const Mesh& mesh, std::span<const Flow::CellState> cells)
{
    collective_detail::collective_local_validation(mesh, "Turbulence shared-velocity drift gate",
        [&]
        {
            for (const auto& cell : cells)
                for (const auto& v : cell.drift_velocity)
                    check(v == Vector{}, "Low-Mach mixture turbulence rejects finite phase drift velocity.");
        });
}

void State::Impl::ensure_geometry()
{
    const std::uint64_t epoch = mesh_geometry_epoch(*mesh);
    if (epoch != cached_geometry_epoch)
    {
        transport_geometry->refresh();
        ls_gradient_cache.refresh();
        cached_geometry_epoch = epoch;
    }
    if (epoch != matrix_geometry_epoch)
    {
        k_matrix = Teuchos::null;
        omega_matrix = Teuchos::null;
        k_solver.notify_operator_values_changed();
        omega_solver.notify_operator_values_changed();
        matrix_geometry_epoch = epoch;
    }
}

void State::Impl::cache_wall_distance_epoch(std::uint64_t epoch, std::vector<double> values)
{
    if (auto it = wall_distance_cache.find(epoch); it != wall_distance_cache.end())
    {
        it->second = std::move(values);
        return;
    }
    if (wall_cache_order.size() >= max_cached_wall_epochs)
    {
        const std::uint64_t oldest = wall_cache_order.front();
        wall_cache_order.erase(wall_cache_order.begin());
        wall_distance_cache.erase(oldest);
    }
    wall_cache_order.push_back(epoch);
    wall_distance_cache.emplace(epoch, std::move(values));
}

void State::Impl::ensure_wall_distance(
    const Flow::Options& options, const vented_detail::Boundary* vented, const Candidate* accepted)
{
    ensure_geometry();
    const std::uint64_t epoch = mesh_geometry_epoch(*mesh);
    if (vented)
    {
        collective_detail::collective_local_validation(*mesh, "Vented cap wall-distance exclusion",
            [&]
            {
                for (const auto& [batch_id, batch] : mesh->boundary_batches())
                {
                    const auto& name = mesh->boundary_batch_name(batch_id);
                    if (std::ranges::find(solid_wall_names, name) != solid_wall_names.end() ||
                        resolved_wall_name_set.contains(name))
                    {
                        for (const LO face : batch.face_lids)
                            check(!vented->cap(face), "Turbulence solid-wall sets must exclude MovingFreeSurfaceCap.");
                    }
                }
            });
    }
    if (accepted && accepted->wall_distance_epoch == epoch)
    {
        write_and_sync_scalar_values(accepted->wall_distance, wall_distance);
        wall_distance_epoch = epoch;
        return;
    }
    if (const auto it = wall_distance_cache.find(epoch); it != wall_distance_cache.end())
    {
        write_and_sync_scalar_values(it->second, wall_distance);
        wall_distance_epoch = epoch;
        return;
    }
    if (options.turbulence.initial_wall_distance)
    {
        const double d = *options.turbulence.initial_wall_distance;
        std::vector<double> uniform(mesh->num_owned_cells(), d);
        write_and_sync_scalar_values(uniform, wall_distance);
        cache_wall_distance_epoch(epoch, std::move(uniform));
        wall_distance_epoch = epoch;
        return;
    }
    check(!solid_wall_names.empty(),
        "Turbulence wall distance requires solid wall boundary patches or initial_wall_distance.");
    const PoissonWallDistanceEquation<Pack, Mesh> equation(mesh);
    WallDistanceSolveDriver<Pack, Mesh>{}.solve(
        equation, solid_wall_names, wall_distance, options.turbulence.wall_distance_equation);
    std::vector<double> solved;
    copy_scalar_values(wall_distance, solved);
    cache_wall_distance_epoch(epoch, std::move(solved));
    wall_distance_epoch = epoch;
}

BoundaryCondition State::Impl::resolve_scalar_bc(
    const Flow::Options& options, int batch_id, size_t in_batch_id, bool is_k, const ScalarField& rho_field) const
{
    const auto& name = mesh->boundary_batch_name(batch_id);
    if (options.turbulence.wall_treatment == TurbulenceWallTreatmentType::ResolvedLowReSST &&
        resolved_wall_name_set.contains(name))
    {
        if (is_k)
            return {BoundaryConditionType::Dirichlet, 0.0};
        const LO face = mesh->boundary_face_batch(batch_id).face_lids.at(in_batch_id);
        const LO owner = mesh->owner_cell(face);
        const double rho_val = rho_field.local_value(owner);
        const double mu_val = molecular_mu.local_value(owner);
        check(rho_val > 0.0 && mu_val > 0.0,
            "ResolvedLowReSST wall boundary requires positive density and positive molecular viscosity.");
        const double nu = mu_val / rho_val;
        const double dist = FVM::detail::boundary_normal_distance(*mesh, face, owner);
        check(std::isfinite(dist) && dist > 0.0, "ResolvedLowReSST requires positive wall normal distance.");
        const double omega_wall = options.turbulence.wall_options.sst_omega_wall_coefficient * nu /
                                  (options.turbulence.sst_coefficients.beta_1 * dist * dist);
        check(
            std::isfinite(omega_wall) && omega_wall > 0.0, "ResolvedLowReSST wall omega must be finite and positive.");
        return {BoundaryConditionType::Dirichlet, omega_wall};
    }
    const auto& bc_map = is_k ? options.turbulence.k_boundary_conditions : options.turbulence.omega_boundary_conditions;
    if (const auto it = bc_map.find(name); it != bc_map.end())
        return it->second;
    return {BoundaryConditionType::Neumann, 0.0};
}

void State::Impl::update_wall_scalar_diffusivity_cache(const Flow::Options& options)
{
    wall_scalar_diffusivity.value.clear();
    if (options.turbulence.wall_treatment != TurbulenceWallTreatmentType::ResolvedLowReSST)
        return;
    collective_detail::collective_local_validation(*mesh, "Resolved SST wall diffusivity",
        [&]
        {
            for (const auto& [batch_id, batch] : mesh->boundary_batches())
            {
                if (!resolved_wall_name_set.contains(mesh->boundary_batch_name(batch_id)))
                    continue;
                Arr<double> vals(batch.face_lids.size(), 0.0);
                for (size_t i = 0; i < batch.face_lids.size(); ++i)
                {
                    const LO owner = mesh->owner_cell(batch.face_lids[i]);
                    vals[i] = molecular_mu.local_value(owner);
                }
                wall_scalar_diffusivity.value.emplace(batch_id, std::move(vals));
            }
        });
}

const FVM::MeshBoundaryCache<Pack, Mesh>* State::resolved_wall_molecular_viscosity() const noexcept
{
    return m->resolved_wall_treatment_names.empty() ? nullptr : &m->wall_scalar_diffusivity;
}
} // namespace SimpleFluid::Reacting::turbulence_detail
