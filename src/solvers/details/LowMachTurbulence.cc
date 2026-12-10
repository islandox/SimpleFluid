/** @file LowMachTurbulence.cc
 * @brief Variable-density mixture SST and SST-SAS turbulence closure and weighted transport.
 */
#include "solvers/details/LowMachTurbulence.hh"

#include "FVM/MomentCorrectedGaussGradient.hh"
#include "FVM/TransportSystemFactory.hh"
#include "FVM/VectorLaplacian.hh"
#include "FVM/details/OperatorDetails.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/turbulence/TurbulenceEquationCommon.hh"
#include "geometry/GeometryEpoch.hh"
#include "materials/MixtureTransportProperties.hh"
#include "solvers/WallDistanceSolveDriver.hh"
#include "solvers/details/LowMachEqmomNativeThermal.hh"
#include "solvers/details/LowMachMixtureSolverInternal.hh"
#include "solvers/details/LowMachSourceStage.hh"
#include "solvers/details/LowMachViscousMomentum.hh"
#include "utils/CompensatedSum.hh"

#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace SimpleFluid::Reacting::turbulence_detail
{
namespace
{
using low_mach_detail::check;
using low_mach_detail::NativeSum;
using low_mach_detail::phase_mass;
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

std::vector<std::string> resolve_solid_wall_names(const Mesh& mesh, const Flow::Options& options)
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

std::vector<std::string> resolve_sst_wall_treatment_names(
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

void copy_scalar_values(const ScalarField& field, std::vector<double>& out)
{
    const size_t nc = field.mesh().num_owned_cells();
    out.resize(nc);
    const auto view = field.owned_read_view();
    for (size_t c = 0; c < nc; ++c)
        out[c] = static_cast<double>(view(static_cast<LO>(c), 0));
}

void write_scalar_values(std::span<const double> values, ScalarField& field)
{
    const size_t nc = field.mesh().num_owned_cells();
    check(values.size() == nc, "Turbulence scalar snapshot size does not match owned cell count.");
    {
        auto view = field.owned_write_view();
        for (size_t c = 0; c < nc; ++c)
            view(static_cast<LO>(c), 0) = values[c];
    }
}

void write_and_sync_scalar_values(std::span<const double> values, ScalarField& field)
{
    write_scalar_values(values, field);
    field.sync_ghosts();
}

void check_finite_nonnegative(std::span<const double> values, const char* context)
{
    for (const double v : values)
        if (!std::isfinite(v) || v < 0.0)
            throw std::invalid_argument(context);
}

double compute_cell_cp(
    const Flow::Options& options, const Flow::CellState& cell, std::span<const double> volumes, double cell_mass)
{
    if (cell_mass <= 0.0)
        return 0.0;
    if (options.turbulence.mixture_specific_heat_capacity)
    {
        const double cp = options.turbulence.mixture_specific_heat_capacity(cell.phases, volumes);
        check(std::isfinite(cp) && cp > 0.0, "Declared mixture_specific_heat_capacity must be finite and positive.");
        return cp;
    }
    if (options.turbulence.declared_specific_heat_capacity)
        return *options.turbulence.declared_specific_heat_capacity;

    NativeSum heat_capacity;
    for (size_t a = 0; a < cell.phases.size(); ++a)
    {
        const auto& phase = cell.phases[a];
        const double mass = phase_mass(phase);
        if (mass <= 0.0)
            continue;
        const auto caloric = eqmom_native_detail::sample_accepted_phase(cell, options, a);
        check(std::isfinite(caloric.enthalpy_temperature) && caloric.enthalpy_temperature > 0.0,
            "Derived phase isobaric heat capacity must be finite and positive.");
        heat_capacity += caloric.enthalpy_temperature;
    }
    const double cp_mix = heat_capacity.value() / cell_mass;
    check(std::isfinite(cp_mix) && cp_mix > 0.0, "Mixture specific heat capacity must be finite and positive.");
    return cp_mix;
}

double compute_cell_caloric_capacity_and_bounds(const Flow::Options& options, const Flow::CellState& cell,
    double guess_temp, double guess_pressure, double& out_tmin, double& out_tmax)
{
    out_tmin = 0.0;
    out_tmax = std::numeric_limits<double>::infinity();
    NativeSum capacity;
    for (size_t a = 0; a < cell.phases.size(); ++a)
    {
        const auto& phase = cell.phases[a];
        const double mass = phase_mass(phase);
        if (mass <= 0.0)
            continue;
        const auto bounds = eqmom_native_detail::pressure_temperature_bounds(options, phase, a);
        out_tmin = std::max(out_tmin, bounds.minimum_temperature);
        out_tmax = std::min(out_tmax, bounds.maximum_temperature);
        const double t_eval = phase.temperature > 0.0 ? phase.temperature : guess_temp;
        const double p_eval = phase.absolute_pressure > 0.0 ? phase.absolute_pressure : guess_pressure;
        if (!(std::isfinite(t_eval) && std::isfinite(p_eval) && t_eval >= bounds.minimum_temperature &&
                t_eval <= bounds.maximum_temperature && p_eval >= bounds.minimum_pressure &&
                p_eval <= bounds.maximum_pressure))
            continue;
        const auto caloric = eqmom_native_detail::sample_phase_caloric(cell, options, a, t_eval, p_eval);
        if (!(caloric.enthalpy_temperature > 0.0 && std::isfinite(caloric.enthalpy_temperature)))
            return 0.0;
        capacity += caloric.enthalpy_temperature;
    }
    return capacity.value();
}

} // namespace

struct State::Impl
{
    Impl(SP<const Mesh> grid, const Flow::Options& options)
        : mesh(std::move(grid)), k(mesh, options.turbulence.initial_turbulent_kinetic_energy, "turb_accepted_k"),
          omega(mesh, options.turbulence.initial_specific_dissipation_rate, "turb_accepted_omega"),
          nu_t(mesh, 0.0, "turb_accepted_nu_t"), mu_t(mesh, 0.0, "turb_accepted_mu_t"),
          k_t(mesh, 0.0, "turb_accepted_k_t"), wall_distance(mesh, 1.0, "turb_wall_distance"),
          trial_k(mesh, options.turbulence.initial_turbulent_kinetic_energy, "turb_trial_k"),
          trial_omega(mesh, options.turbulence.initial_specific_dissipation_rate, "turb_trial_omega"),
          trial_nu_t(mesh, 0.0, "turb_trial_nu_t"), trial_mu_t(mesh, 0.0, "turb_trial_mu_t"),
          trial_k_t(mesh, 0.0, "turb_trial_k_t"), staged_wall_distance(mesh, 1.0, "turb_staged_wall_distance"),
          molecular_mu(mesh, 0.0, "turb_molecular_mu"), cp_mix(mesh, 0.0, "turb_cp_mix"),
          k_diffusivity(mesh, 0.0, "turb_k_diffusivity"), omega_diffusivity(mesh, 0.0, "turb_omega_diffusivity"),
          k_source(mesh, 0.0, "turb_k_source"), k_sink(mesh, 0.0, "turb_k_sink"),
          omega_source(mesh, 0.0, "turb_omega_source"), omega_sink(mesh, 0.0, "turb_omega_sink"),
          two_thirds_rho_k(mesh, 0.0, "turb_two_thirds_rho_k"), unit(mesh, 1.0, "turb_unit_weight"),
          scalar_scratch(mesh, 0.0, "turb_scalar_scratch"), t_guess_field(mesh, 0.0, "turb_t_guess"),
          face_fourier_g(mesh, 0.0, "turb_face_fourier_g"), face_fourier_q(mesh, 0.0, "turb_face_fourier_q"),
          k_grad(mesh, "turb_k_grad"), omega_grad(mesh, "turb_omega_grad"), u_comp_grad(mesh, "turb_u_comp_grad"),
          reynolds_stress_force(mesh, "turb_reynolds_stress_force"), velocity_grad(mesh, "turb_velocity_grad"),
          ls_gradient_cache(mesh), solid_wall_names(resolve_solid_wall_names(*mesh, options)),
          resolved_wall_treatment_names(resolve_sst_wall_treatment_names(*mesh, options, solid_wall_names)),
          resolved_wall_name_set(resolved_wall_treatment_names.begin(), resolved_wall_treatment_names.end())
    {
        if (options.turbulence.model == TurbulenceModelType::SSTKOmegaSAS)
        {
            sas_laplacian.emplace(mesh, "turb_sas_velocity_laplacian");
            sas_delta.resize(mesh->num_owned_cells(), 0.0);
            sas_q_applied.resize(mesh->num_owned_cells(), 0.0);
        }
        transport_geometry = std::make_unique<FVM::TransportGeometryCache<Mesh>>(*mesh);
        cached_geometry_epoch = mesh_geometry_epoch(*mesh);
        wall_scalar_diffusivity.mesh = mesh;
    }

    SP<const Mesh> mesh;
    ScalarField k, omega, nu_t, mu_t, k_t, wall_distance;
    ScalarField trial_k, trial_omega, trial_nu_t, trial_mu_t, trial_k_t, staged_wall_distance;
    ScalarField molecular_mu, cp_mix;
    ScalarField k_diffusivity, omega_diffusivity, k_source, k_sink, omega_source, omega_sink;
    ScalarField two_thirds_rho_k, unit, scalar_scratch, t_guess_field;
    FaceField face_fourier_g, face_fourier_q;
    VectorField k_grad, omega_grad, u_comp_grad, reynolds_stress_force;
    TensorField velocity_grad;
    std::optional<VectorField> sas_laplacian;
    std::vector<double> sas_delta, sas_q_applied, staged_sas_q_applied;
    SSTSASStatistics sas_accepted_stats{}, sas_trial_stats{};

    std::unique_ptr<FVM::TransportGeometryCache<Mesh>> transport_geometry;
    FVM::CellGradientCache<Pack, Mesh> ls_gradient_cache;
    std::uint64_t cached_geometry_epoch = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t wall_distance_epoch = std::numeric_limits<std::uint64_t>::max();

    std::vector<std::string> solid_wall_names;
    std::vector<std::string> resolved_wall_treatment_names;
    std::unordered_set<std::string> resolved_wall_name_set;
    std::vector<std::uint64_t> wall_cache_order;
    std::unordered_map<std::uint64_t, std::vector<double>> wall_distance_cache;

    BelosLinearSolver<Pack> k_solver, omega_solver;
    Teuchos::RCP<Pack::matrix_type> k_matrix, omega_matrix;
    std::uint64_t matrix_geometry_epoch = std::numeric_limits<std::uint64_t>::max();
    std::vector<double> wall_normal_distance;
    FVM::MeshBoundaryCache<Pack, Mesh> wall_scalar_diffusivity;

    std::vector<InteriorFourierFace> last_fourier_faces;
    bool last_fourier_active = false;
    Flow::TurbulenceDiagnostics trial_diagnostics{};

    void ensure_geometry()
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

    void cache_wall_distance_epoch(std::uint64_t epoch, std::vector<double> values)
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

    void ensure_wall_distance(
        const Flow::Options& options, const vented_detail::Boundary* vented, const Candidate* accepted = nullptr)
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
                                check(!vented->cap(face),
                                    "Turbulence solid-wall sets must exclude MovingFreeSurfaceCap.");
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

    template<class BoundaryCondFn, class BoundaryValFn>
    void reconstruct_scalar_gradient(FVM::CellGradientScheme scheme, const ScalarField& field, BoundaryCondFn&& bc,
        BoundaryValFn&& bval, VectorField& out_grad)
    {
        if (scheme == FVM::CellGradientScheme::GaussLinear)
            FVM::moment_corrected_gauss_cell_gradient<1>(field, bc, bval, out_grad, *transport_geometry);
        else
            FVM::cell_gradient(field, bc, bval, out_grad, ls_gradient_cache);
    }

    void reconstruct_velocity_grad(
        const Flow::Options& options, const VectorField& vel, const viscous_momentum_detail::BoundaryVelocity& walls)
    {
        const auto vel_view = vel.local_read_view();
        for (size_t axis = 0; axis < 3; ++axis)
        {
            {
                auto comp_view = scalar_scratch.owned_write_view();
                for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
                {
                    const LO cell = static_cast<LO>(c);
                    comp_view(cell, 0) = vel_view(cell, axis);
                }
            }
            scalar_scratch.sync_ghosts();
            const auto bc = [&](int batch, size_t index) { return walls.component(batch, index, axis); };
            const auto bval = [&](int batch, size_t index) { return bc(batch, index).value; };
            collective_detail::collective_local_validation(*mesh, "Turbulence velocity gradient reconstruction",
                [&]
                {
                    reconstruct_scalar_gradient(
                        options.turbulence.gradient_scheme, scalar_scratch, bc, bval, u_comp_grad);
                    const auto ugrad = u_comp_grad.owned_read_view();
                    auto grad_view = velocity_grad.owned_write_view();
                    for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
                    {
                        const LO cell = static_cast<LO>(c);
                        for (size_t col = 0; col < 3; ++col)
                            grad_view(cell, axis * 3 + col) = ugrad(cell, col);
                    }
                });
        }
        velocity_grad.sync_ghosts();
    }

    BoundaryCondition resolve_scalar_bc(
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
            check(std::isfinite(omega_wall) && omega_wall > 0.0,
                "ResolvedLowReSST wall omega must be finite and positive.");
            return {BoundaryConditionType::Dirichlet, omega_wall};
        }
        const auto& bc_map =
            is_k ? options.turbulence.k_boundary_conditions : options.turbulence.omega_boundary_conditions;
        if (const auto it = bc_map.find(name); it != bc_map.end())
            return it->second;
        return {BoundaryConditionType::Neumann, 0.0};
    }

    void reconstruct_turbulence_scalar_gradients(const Flow::Options& options, const ScalarField& k_field,
        const ScalarField& omega_field, const ScalarField& rho_field)
    {
        const auto reconstruct = [&](const ScalarField& field, VectorField& grad, bool is_k)
        {
            const auto bc = [&](int batch_id, size_t in_batch_id)
            { return resolve_scalar_bc(options, batch_id, in_batch_id, is_k, rho_field); };
            const auto bval = [&](int batch_id, size_t in_batch_id) -> double
            { return bc(batch_id, in_batch_id).value; };
            reconstruct_scalar_gradient(options.turbulence.gradient_scheme, field, bc, bval, grad);
        };
        collective_detail::collective_local_validation(*mesh, "Turbulence scalar gradient reconstruction",
            [&]
            {
                reconstruct(k_field, k_grad, true);
                reconstruct(omega_field, omega_grad, false);
            });
        k_grad.sync_ghosts();
        omega_grad.sync_ghosts();
    }

    void update_wall_scalar_diffusivity_cache(const Flow::Options& options)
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

    void populate_molecular_and_cp(const Flow::Options& options, const Flow::State& state,
        std::span<const std::vector<double>> volumes, std::span<const double> recovered_molecular_mu)
    {
        const size_t nc = mesh->num_owned_cells();
        collective_detail::collective_local_validation(*mesh, "Turbulence molecular viscosity and cp",
            [&]
            {
                auto mu_view = molecular_mu.owned_write_view();
                auto cp_view = cp_mix.owned_write_view();
                for (size_t c = 0; c < nc; ++c)
                {
                    const LO cell = static_cast<LO>(c);
                    double mass = 0.0;
                    for (const auto& phase : state.cells[c].phases)
                        mass += phase_mass(phase);
                    const double mol_mu = recovered_molecular_mu.empty()
                                              ? mixture_transport_detail::dynamic_viscosity(state.cells[c].phases,
                                                    volumes[c], options.mixture_dynamic_viscosity, {})
                                              : recovered_molecular_mu[c];
                    check(std::isfinite(mol_mu) && mol_mu >= 0.0,
                        "Turbulence requires finite non-negative molecular viscosity.");
                    mu_view(cell, 0) = mol_mu;
                    cp_view(cell, 0) = compute_cell_cp(options, state.cells[c], volumes[c], mass);
                }
            });
        molecular_mu.sync_ghosts();
        cp_mix.sync_ghosts();
    }

    void evaluate_properties_from_state(const Flow::Options& options, const Flow::State& state,
        const ScalarField& k_field, const ScalarField& omega_field, const ScalarField& rho_field,
        const VectorField& vel, const viscous_momentum_detail::BoundaryVelocity& walls, ScalarField& out_nu_t,
        ScalarField& out_mu_t, ScalarField& out_k_t, ScalarField* out_mu_eff)
    {
        reconstruct_velocity_grad(options, vel, walls);
        reconstruct_turbulence_scalar_gradients(options, k_field, omega_field, rho_field);
        const SSTKOmegaEquation closure(options.turbulence.sst_coefficients);
        const double pr_t = options.turbulence.turbulent_prandtl_number;
        const size_t nc = mesh->num_owned_cells();
        collective_detail::collective_local_validation(*mesh, "Turbulence eddy property evaluation",
            [&]
            {
                const auto k_v = k_field.owned_read_view();
                const auto w_v = omega_field.owned_read_view();
                const auto r_v = rho_field.owned_read_view();
                const auto mu_v = molecular_mu.owned_read_view();
                const auto cp_v = cp_mix.owned_read_view();
                const auto d_v = wall_distance.owned_read_view();
                const auto kg_v = k_grad.owned_read_view();
                const auto wg_v = omega_grad.owned_read_view();
                const auto ug_v = velocity_grad.owned_read_view();
                auto nut_v = out_nu_t.owned_write_view();
                auto mut_v = out_mu_t.owned_write_view();
                auto kt_v = out_k_t.owned_write_view();
                std::optional<decltype(out_mu_eff->owned_write_view())> mueff_v;
                if (out_mu_eff)
                    mueff_v.emplace(out_mu_eff->owned_write_view());

                for (size_t c = 0; c < nc; ++c)
                {
                    const LO cell = static_cast<LO>(c);
                    const double rho_c = r_v(cell, 0);
                    const double mol_mu_c = mu_v(cell, 0);
                    const double cp_c = cp_v(cell, 0);
                    const double k_c = k_v(cell, 0);
                    const double w_c = w_v(cell, 0);
                    const double y_w = d_v(cell, 0);
                    double mass = 0.0;
                    for (const auto& phase : state.cells[c].phases)
                        mass += phase_mass(phase);
                    if (mass <= 0.0 || rho_c <= 0.0)
                    {
                        nut_v(cell, 0) = 0.0;
                        mut_v(cell, 0) = 0.0;
                        kt_v(cell, 0) = 0.0;
                        if (mueff_v)
                            (*mueff_v)(cell, 0) = mol_mu_c;
                        continue;
                    }
                    double rotation_squared = 0.0;
                    for (size_t row = 0; row < 3; ++row)
                        for (size_t col = 0; col < 3; ++col)
                        {
                            const double gij = ug_v(cell, row * 3 + col);
                            const double gji = ug_v(cell, col * 3 + row);
                            const double wij = 0.5 * (gij - gji);
                            rotation_squared += wij * wij;
                        }
                    const double vorticity = std::sqrt(2.0 * rotation_squared);
                    const Vector kg{kg_v(cell, 0), kg_v(cell, 1), kg_v(cell, 2)};
                    const Vector wg{wg_v(cell, 0), wg_v(cell, 1), wg_v(cell, 2)};
                    const MenterKOmegaInvariants inv{mol_mu_c / rho_c, y_w, kg.dot(wg), vorticity};
                    const double nu_t_val = closure.turbulent_kinematic_viscosity({k_c, w_c}, inv);
                    const double mu_t_val = rho_c * nu_t_val;
                    const double k_t_val = mu_t_val * cp_c / pr_t;
                    check(
                        std::isfinite(nu_t_val) && nu_t_val >= 0.0 && std::isfinite(mu_t_val) && std::isfinite(k_t_val),
                        "Turbulence eddy viscosity or conductivity is nonfinite.");
                    nut_v(cell, 0) = nu_t_val;
                    mut_v(cell, 0) = mu_t_val;
                    kt_v(cell, 0) = k_t_val;
                    if (mueff_v)
                        (*mueff_v)(cell, 0) = mol_mu_c + mu_t_val;
                }
            });
        out_nu_t.sync_ghosts();
        out_mu_t.sync_ghosts();
        out_k_t.sync_ghosts();
        if (out_mu_eff)
            out_mu_eff->sync_ghosts();
    }

    PositivityClippingStatistics solve_weighted_scalar(const Flow::Options& options, bool is_k,
        const ScalarField& accepted_phi, const ScalarField& diffusivity, const ScalarField& old_rho,
        const ScalarField& new_rho, const FaceField& mass_flux, const ScalarField& expl_source,
        const ScalarField& impl_sink, double floor_value, double dt, const FVM::ALEControlVolumeState* ale,
        ScalarField& candidate_phi, LinearSolveSummary& summary)
    {
        using Factory = FVM::TransportSystemFactory<Pack, Mesh>;
        const auto src_view = expl_source.owned_read_view();
        const auto snk_view = impl_sink.owned_read_view();
        auto& cached_matrix = is_k ? k_matrix : omega_matrix;
        auto& solver = is_k ? k_solver : omega_solver;
        const bool resolved_wall = options.turbulence.wall_treatment == TurbulenceWallTreatmentType::ResolvedLowReSST;
        auto system = [&]
        {
            try
            {
                return Factory::assemble(typename Factory::WeightedScalarTerms{.history = {accepted_phi, dt},
                                             .face_fluxes = mass_flux,
                                             .coefficients = {new_rho, unit, diffusivity, &old_rho},
                                             .sources = {.source = [&](LO cell) { return src_view(cell, 0); },
                                                 .implicit_sink = [&](LO cell) { return snk_view(cell, 0); }}},
                    typename Factory::WeightedScalarBoundary{
                        .condition = [&](int b, size_t f) { return resolve_scalar_bc(options, b, f, is_k, new_rho); },
                        .value = [&](int b, size_t f) { return resolve_scalar_bc(options, b, f, is_k, new_rho).value; },
                        .coefficients = resolved_wall ? &wall_scalar_diffusivity : nullptr},
                    typename Factory::WeightedScalarOptions{
                        .discretization = {.time = FVM::ScalarTimeScheme::BackwardEuler,
                            .convection = FVM::ScalarConvectionScheme::Upwind},
                        .correction = {FVM::NonOrthogonalTreatment::Explicit, &accepted_phi},
                        .coefficient_interpolation = options.turbulence.coefficient_interpolation},
                    typename Factory::WeightedScalarContext{
                        .cached_matrix = cached_matrix, .geometry_cache = transport_geometry.get(), .ale = ale});
            }
            catch (...)
            {
                cached_matrix = Teuchos::null;
                solver.notify_operator_values_changed();
                throw;
            }
        }();
        cached_matrix = system.matrix;
        candidate_phi.owned_data().update(1.0, accepted_phi.owned_data(), 0.0);
        solver.notify_operator_values_changed();
        Teuchos::RCP<const Pack::matrix_type> matrix = system.matrix;
        const auto stats =
            solver.solve_with_statistics(matrix, *system.rhs, candidate_phi.owned_data(), options.linear);
        summary.add(stats);

        PositivityClippingStatistics clipping;
        const auto& volumes = transport_geometry->assembly_geometry().volumes;
        collective_detail::collective_local_validation(*mesh, "Weighted turbulence scalar validation and floor",
            [&]
            {
                check(stats.converged, "Weighted turbulence scalar linear solve did not converge.");
                auto view = candidate_phi.owned_write_view();
                for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
                {
                    const LO cell = static_cast<LO>(c);
                    const double val = view(cell, 0);
                    check(std::isfinite(val), "Weighted turbulence scalar solve produced nonfinite value.");
                    if (val < floor_value)
                    {
                        const double corr = floor_value - val;
                        ++clipping.count;
                        clipping.max_correction = std::max(clipping.max_correction, corr);
                        clipping.volume_integral += corr * volumes[c];
                        view(cell, 0) = floor_value;
                    }
                }
            });
        mesh->sync_periodic_boundaries(candidate_phi);
        candidate_phi.sync_ghosts();
        return clipping;
    }

    void build_diagnostics(const Flow::Options& options, bool has_sas, const SSTSASStatistics& sas_stats,
        const ScalarField& k_src, const ScalarField& w_src, const ScalarField& nut_src, const ScalarField& mut_src,
        const ScalarField& kt_src, const ScalarField& dw_src, std::span<const double> sas_q,
        const LinearSolveSummary& k_lin, const LinearSolveSummary& w_lin,
        const PositivityClippingStatistics& local_clip, Vector local_reynolds_imp, double local_reynolds_scale,
        double total_fourier_exchange_j, Flow::TurbulenceDiagnostics& out) const
    {
        out = {};
        out.model = options.turbulence.model;
        out.wall_treatment = options.turbulence.wall_treatment;
        out.geometry_epoch = mesh_geometry_epoch(*mesh);
        out.wall_distance_epoch = wall_distance_epoch;
        out.sas_active = has_sas;
        out.sas = sas_stats;
        out.k_linear = k_lin;
        out.omega_linear = w_lin;
        out.integrated_turbulent_fourier_exchange_j = total_fourier_exchange_j;

        std::array<double, 7> local_min{}, global_min{};
        local_min.fill(std::numeric_limits<double>::infinity());
        std::array<double, 7> local_max{}, global_max{};
        local_max.fill(0.0);
        collective_detail::collective_local_validation(*mesh, "Stage Low-Mach turbulence diagnostics",
            [&]
            {
                copy_scalar_values(k_src, out.cells.k);
                copy_scalar_values(w_src, out.cells.omega);
                copy_scalar_values(nut_src, out.cells.nu_t);
                copy_scalar_values(mut_src, out.cells.mu_t);
                copy_scalar_values(kt_src, out.cells.k_t);
                copy_scalar_values(dw_src, out.cells.wall_distance);
                if (has_sas)
                    out.cells.sas_Q_applied.assign(sas_q.begin(), sas_q.end());

                const size_t nc = mesh->num_owned_cells();
                const auto force_view = reynolds_stress_force.owned_read_view();
                for (size_t c = 0; c < nc; ++c)
                {
                    const std::array<double, 6> vals{out.cells.k[c], out.cells.omega[c], out.cells.nu_t[c],
                        out.cells.mu_t[c], out.cells.k_t[c], out.cells.wall_distance[c]};
                    for (size_t i = 0; i < 6; ++i)
                    {
                        local_min[i] = std::min(local_min[i], vals[i]);
                        local_max[i] = std::max(local_max[i], vals[i]);
                    }
                    const LO cell = static_cast<LO>(c);
                    const double fmag = std::hypot(force_view(cell, 0), force_view(cell, 1), force_view(cell, 2));
                    local_min[6] = 0.0;
                    local_max[6] = std::max(local_max[6], fmag);
                }
            });
        const auto comm = mesh->owned_cell_map()->getComm();
        Teuchos::reduceAll(
            *comm, Teuchos::REDUCE_MIN, static_cast<int>(local_min.size()), local_min.data(), global_min.data());
        Teuchos::reduceAll(
            *comm, Teuchos::REDUCE_MAX, static_cast<int>(local_max.size()), local_max.data(), global_max.data());

        out.min_k = global_min[0];
        out.max_k = global_max[0];
        out.min_omega = global_min[1];
        out.max_omega = global_max[1];
        out.min_nu_t = global_min[2];
        out.max_nu_t = global_max[2];
        out.min_mu_t = global_min[3];
        out.max_mu_t = global_max[3];
        out.min_k_t = global_min[4];
        out.max_k_t = global_max[4];
        out.min_wall_distance = global_min[5];
        out.max_wall_distance = global_max[5];
        out.maximum_reynolds_stress_force_n_per_m3 = global_max[6];

        const std::array<double, 6> local_sum{local_reynolds_imp.x, local_reynolds_imp.y, local_reynolds_imp.z,
            local_reynolds_scale, static_cast<double>(local_clip.count), local_clip.volume_integral};
        std::array<double, 6> global_sum{};
        Teuchos::reduceAll(
            *comm, Teuchos::REDUCE_SUM, static_cast<int>(local_sum.size()), local_sum.data(), global_sum.data());
        double max_clip_corr = local_clip.max_correction;
        double global_clip_corr = 0.0;
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &max_clip_corr, &global_clip_corr);
        out.reynolds_stress_impulse = {global_sum[0], global_sum[1], global_sum[2]};
        out.reynolds_stress_impulse_magnitude = global_sum[3];
        out.clipping = {static_cast<std::size_t>(std::llround(global_sum[4])), global_clip_corr, global_sum[5]};
    }
};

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

    const auto solid = resolve_solid_wall_names(mesh, options);
    if (!t.initial_wall_distance)
        check(
            !solid.empty(), "Turbulence wall distance requires solid wall boundary patches or initial_wall_distance.");
    const auto resolved = resolve_sst_wall_treatment_names(mesh, options, solid);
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

State::State(SP<const Mesh> mesh, const Flow::Options& options) : m(std::make_unique<Impl>(std::move(mesh), options)) {}

State::~State() = default;

void State::initialize(const Flow::Options& options, Flow::State& accepted, const ScalarField& rho,
    std::span<const std::vector<double>> phase_volumes, std::span<const double> molecular_mu, const VectorField& u,
    const vented_detail::Boundary* vented, Flow::Diagnostics& initial_diagnostics)
{
    validate_no_drift(*m->mesh, accepted.cells);
    const size_t nc = m->mesh->num_owned_cells();
    collective_detail::collective_local_validation(*m->mesh, "Initialize Low-Mach turbulence state",
        [&]
        {
            auto kv = m->k.owned_write_view();
            auto wv = m->omega.owned_write_view();
            for (size_t c = 0; c < nc; ++c)
            {
                auto& cell = accepted.cells[c];
                const double k_val =
                    cell.turbulent_kinetic_energy.value_or(options.turbulence.initial_turbulent_kinetic_energy);
                const double w_val =
                    cell.specific_dissipation_rate.value_or(options.turbulence.initial_specific_dissipation_rate);
                check(std::isfinite(k_val) && k_val >= options.turbulence.min_turbulent_kinetic_energy &&
                          std::isfinite(w_val) && w_val >= options.turbulence.min_specific_dissipation_rate,
                    "Initial per-cell turbulence values violate finiteness or lower floors.");
                cell.turbulent_kinetic_energy = k_val;
                cell.specific_dissipation_rate = w_val;
                kv(static_cast<LO>(c), 0) = k_val;
                wv(static_cast<LO>(c), 0) = w_val;
            }
        });
    m->k.sync_ghosts();
    m->omega.sync_ghosts();

    m->ensure_wall_distance(options, vented);
    m->populate_molecular_and_cp(options, accepted, phase_volumes, molecular_mu);
    const viscous_momentum_detail::BoundaryVelocity walls(*m->mesh, options.wall_momentum, nullptr);
    m->evaluate_properties_from_state(
        options, accepted, m->k, m->omega, rho, u, walls, m->nu_t, m->mu_t, m->k_t, nullptr);

    m->sas_accepted_stats = {};
    m->sas_accepted_stats.valid = false;
    if (!m->sas_q_applied.empty())
        std::ranges::fill(m->sas_q_applied, 0.0);

    std::shared_ptr<Candidate> snap;
    collective_detail::collective_local_validation(*m->mesh, "Stage initialized Low-Mach turbulence",
        [&]
        {
            snap = std::make_shared<Candidate>();
            snap->geometry_epoch = mesh_geometry_epoch(*m->mesh);
            snap->wall_distance_epoch = m->wall_distance_epoch;
            copy_scalar_values(m->k, snap->k);
            copy_scalar_values(m->omega, snap->omega);
            copy_scalar_values(m->nu_t, snap->nu_t);
            copy_scalar_values(m->mu_t, snap->mu_t);
            copy_scalar_values(m->k_t, snap->k_t);
            copy_scalar_values(m->wall_distance, snap->wall_distance);
            check_finite_nonnegative(snap->nu_t, "Initial nu_t is invalid.");
            check_finite_nonnegative(snap->mu_t, "Initial mu_t is invalid.");
            check_finite_nonnegative(snap->k_t, "Initial k_t is invalid.");
            check_finite_nonnegative(snap->wall_distance, "Initial wall distance is invalid.");
            snap->sas_statistics = m->sas_accepted_stats;
            snap->sas_Q_applied = m->sas_q_applied;
        });

    const bool has_sas =
        options.turbulence.model == TurbulenceModelType::SSTKOmegaSAS && options.turbulence.sas.enabled;
    m->reynolds_stress_force.put_scalar(Vector{});
    m->build_diagnostics(options, has_sas, m->sas_accepted_stats, m->k, m->omega, m->nu_t, m->mu_t, m->k_t,
        m->wall_distance, m->sas_q_applied, {}, {}, {}, Vector{}, 0.0, 0.0, snap->diagnostics);
    collective_detail::collective_local_validation(*m->mesh, "Publish initialized Low-Mach turbulence diagnostics",
        [&] { initial_diagnostics.turbulence = snap->diagnostics; });
    d_accepted_snapshot = std::move(snap);
}

void State::begin_preview(const Flow::Options& options, const Flow::State& accepted,
    const FVM::ALEControlVolumeState* ale, const vented_detail::Boundary* vented)
{
    validate_no_drift(*m->mesh, accepted.cells);
    m->ensure_wall_distance(options, vented, d_accepted_snapshot.get());
    m->last_fourier_faces.clear();
    m->last_fourier_active = false;
    m->reynolds_stress_force.put_scalar(Vector{});
    // Start each trial's lagged conductivity from the accepted turbulence snapshot on trial wall distance.
    m->trial_nu_t.owned_data().update(1.0, m->nu_t.owned_data(), 0.0);
    m->trial_mu_t.owned_data().update(1.0, m->mu_t.owned_data(), 0.0);
    m->trial_k_t.owned_data().update(1.0, m->k_t.owned_data(), 0.0);
    m->trial_nu_t.sync_ghosts();
    m->trial_mu_t.sync_ghosts();
    m->trial_k_t.sync_ghosts();
    (void) ale;
}

void State::update_lagged_properties(const Flow::Options& options, const Flow::State& state,
    std::span<const std::vector<double>> phase_volumes, const ScalarField& rho,
    std::span<const double> recovered_molecular_mu, const VectorField& lagged_u, const FVM::ALEControlVolumeState* ale,
    ScalarField& out_mu_eff)
{
    m->populate_molecular_and_cp(options, state, phase_volumes, recovered_molecular_mu);
    const viscous_momentum_detail::BoundaryVelocity walls(*m->mesh, options.wall_momentum, ale);
    m->evaluate_properties_from_state(
        options, state, m->k, m->omega, rho, lagged_u, walls, m->trial_nu_t, m->trial_mu_t, m->trial_k_t, &out_mu_eff);
    m->update_wall_scalar_diffusivity_cache(options);
}

const FVM::MeshBoundaryCache<Pack, Mesh>* State::resolved_wall_molecular_viscosity() const noexcept
{
    return m->resolved_wall_treatment_names.empty() ? nullptr : &m->wall_scalar_diffusivity;
}

void State::prepare_turbulent_fourier(const Flow::Options& options, const Flow::State& thermodynamic_guess,
    const Flow::State& trial_post_source, double dt, std::vector<double>& out_cell_heat_j,
    std::vector<std::size_t>& out_recipient_phase, fourier_thermal_detail::TurbulentStage& out_stage,
    double& out_total_abs_exchange_j)
{
    const auto& mesh = *m->mesh;
    const size_t nc = mesh.num_owned_cells();
    out_cell_heat_j.assign(nc, 0.0);
    out_recipient_phase.assign(nc, 0);
    out_stage.active = false;
    out_stage.faces.clear();
    out_stage.cells.assign(nc, fourier_thermal_detail::TurbulentCellCaloric{});
    m->last_fourier_faces.clear();
    m->last_fourier_active = false;
    out_total_abs_exchange_j = 0.0;

    int local_positive_kt = 0, global_positive_kt = 0;
    const auto kt_view = m->trial_k_t.owned_read_view();
    for (size_t c = 0; c < nc; ++c)
        if (kt_view(static_cast<LO>(c), 0) > 0.0)
        {
            local_positive_kt = 1;
            break;
        }
    Teuchos::reduceAll(
        *mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_positive_kt, &global_positive_kt);
    if (global_positive_kt == 0)
        return;
    out_stage.active = true;
    m->last_fourier_active = true;

    // Synchronize trial equilibrium temperature guess so face owners evaluate canonical symmetric Q_f.
    std::vector<double> t_guess(nc, 0.0);
    collective_detail::collective_local_validation(mesh, "Turbulent Fourier guess temperature sync",
        [&]
        {
            auto tg_view = m->t_guess_field.owned_write_view();
            for (size_t c = 0; c < nc; ++c)
            {
                double t = 0.0;
                double max_mass = 0.0;
                size_t best_phase = 0;
                for (size_t a = 0; a < trial_post_source.cells[c].phases.size(); ++a)
                {
                    const double mass = phase_mass(trial_post_source.cells[c].phases[a]);
                    if (mass > max_mass)
                    {
                        max_mass = mass;
                        best_phase = a;
                    }
                    if (t == 0.0 && mass > 0.0)
                        t = thermodynamic_guess.cells[c].phases[a].temperature;
                }
                t_guess[c] = t;
                out_recipient_phase[c] = best_phase;
                tg_view(static_cast<LO>(c), 0) = t;
            }
        });
    m->t_guess_field.sync_ghosts();

    const auto coeff_interp = options.turbulence.coefficient_interpolation;
    collective_detail::collective_local_validation(mesh, "Turbulent Fourier owner face evaluation",
        [&]
        {
            auto fg_view = m->face_fourier_g.owned_write_view();
            auto fq_view = m->face_fourier_q.owned_write_view();
            const size_t nf = mesh.num_owned_faces();
            for (size_t f = 0; f < nf; ++f)
            {
                const LO face = static_cast<LO>(f);
                fg_view(face, 0) = 0.0;
                fq_view(face, 0) = 0.0;
                if (mesh.is_geometry_exterior_face(face))
                    continue;
                const LO owner = mesh.owner_cell(face);
                const LO neighbor = mesh.opposite_or_periodic_neighbor_cell(face, owner);
                check(owner != Mesh::invalid_local_id() && neighbor != Mesh::invalid_local_id(),
                    "Interior face lacks neighbor cell for turbulent thermal conduction.");
                const double kt_l = m->trial_k_t.local_value(owner);
                const double kt_r = m->trial_k_t.local_value(neighbor);
                const double kf =
                    FVM::detail::face_coefficient_value(mesh, face, owner, neighbor, kt_l, kt_r, coeff_interp);
                if (kf <= 0.0)
                    continue;
                const double g = FVM::detail::interior_diffusion_coefficient(mesh, face, owner, neighbor, kf);
                const double t_l = m->t_guess_field.local_value(owner);
                const double t_r = m->t_guess_field.local_value(neighbor);
                check(
                    g >= 0.0 && std::isfinite(g) && t_l > 0.0 && t_r > 0.0 && std::isfinite(t_l) && std::isfinite(t_r),
                    "Turbulent Fourier face conductance or temperature guess is invalid.");
                const double q = dt * g * (t_l - t_r);
                check(std::isfinite(q), "Turbulent Fourier heat flux overflow.");
                fg_view(face, 0) = g;
                fq_view(face, 0) = q;
            }
        });
    m->face_fourier_g.sync_ghosts();
    m->face_fourier_q.sync_ghosts();

    std::vector<NativeSum> cell_heat(nc);
    NativeSum local_abs_exchange;
    std::vector<unsigned char> active_cell(nc, 0);
    std::vector<unsigned char> visited_face(mesh.num_faces(), 0);
    collective_detail::collective_local_validation(mesh, "Turbulent Fourier cell accumulation",
        [&]
        {
            for (size_t c = 0; c < nc; ++c)
                for (const LO face : mesh.faces(static_cast<LO>(c)))
                {
                    if (visited_face[face])
                        continue;
                    visited_face[face] = 1;
                    if (mesh.is_geometry_exterior_face(face))
                        continue;
                    const double g = m->face_fourier_g.local_value(face);
                    if (g == 0.0)
                        continue;
                    const LO owner = mesh.owner_cell(face);
                    const LO neighbor = mesh.opposite_or_periodic_neighbor_cell(face, owner);
                    const bool own_l = mesh.is_owned_cell(owner);
                    const bool own_r = mesh.is_owned_cell(neighbor);
                    if (!own_l && !own_r)
                        continue;
                    const double q = m->face_fourier_q.local_value(face);
                    if (own_l)
                    {
                        cell_heat[owner] += -q;
                        active_cell[owner] = 1;
                    }
                    if (own_r)
                    {
                        cell_heat[neighbor] += q;
                        active_cell[neighbor] = 1;
                    }
                    if (mesh.is_owned_face(face))
                        local_abs_exchange += std::abs(q);
                    const auto opt_l = own_l ? std::optional<std::size_t>(owner) : std::nullopt;
                    const auto opt_r = own_r ? std::optional<std::size_t>(neighbor) : std::nullopt;
                    const GO gid_l = mesh.cell_global_id(owner);
                    const GO gid_r = mesh.cell_global_id(neighbor);
                    m->last_fourier_faces.push_back({face, owner, neighbor, opt_l, opt_r, gid_l, gid_r,
                        mesh.face_area(face), mesh.face_cell_center_distance(face), g,
                        m->t_guess_field.local_value(owner), m->t_guess_field.local_value(neighbor), q});
                    out_stage.faces.push_back({opt_l, opt_r, g, gid_l, gid_r});
                }
            for (size_t c = 0; c < nc; ++c)
            {
                out_cell_heat_j[c] = cell_heat[c].value();
                if (active_cell[c])
                {
                    double tmin = 0.0, tmax = 0.0;
                    const double cap = compute_cell_caloric_capacity_and_bounds(options, trial_post_source.cells[c],
                        t_guess[c], thermodynamic_guess.thermodynamic_pressure, tmin, tmax);
                    out_stage.cells[c] = {cap, t_guess[c], tmin, tmax};
                }
            }
        });
    const double local_abs = local_abs_exchange.value();
    Teuchos::reduceAll(
        *mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_abs, &out_total_abs_exchange_j);
}

double State::evaluate_turbulent_fourier_residual(const Flow::Options& options, const Flow::State& thermodynamic_guess,
    const Flow::State& recovered_trial, double dt) const
{
    if (!m->last_fourier_active)
        return 0.0;
    const auto& mesh = *m->mesh;
    const size_t nc = mesh.num_owned_cells();
    {
        auto rec_view = m->t_guess_field.owned_write_view();
        for (size_t c = 0; c < nc; ++c)
        {
            double t = 0.0;
            for (const auto& phase : recovered_trial.cells[c].phases)
                if (phase_mass(phase) > 0.0)
                {
                    t = phase.temperature;
                    break;
                }
            rec_view(static_cast<LO>(c), 0) = t;
        }
    }
    m->t_guess_field.sync_ghosts();

    double local_max = 0.0;
    const double tol = options.thermal_relative_tolerance;
    const auto coeff_interp = options.turbulence.coefficient_interpolation;
    collective_detail::collective_local_validation(mesh, "Turbulent Fourier convergence check",
        [&]
        {
            for (const auto& f : m->last_fourier_faces)
            {
                const double t_rec_l = m->t_guess_field.local_value(f.owner);
                const double t_rec_r = m->t_guess_field.local_value(f.neighbor);
                const double kf_new = FVM::detail::face_coefficient_value(mesh, f.face, f.owner, f.neighbor,
                    m->trial_k_t.local_value(f.owner), m->trial_k_t.local_value(f.neighbor), coeff_interp);
                const double g_new = kf_new > 0.0 ? FVM::detail::interior_diffusion_coefficient(
                                                        mesh, f.face, f.owner, f.neighbor, kf_new)
                                                  : 0.0;
                const double q_rec = dt * g_new * (t_rec_l - t_rec_r);
                const double dq = std::abs(q_rec - f.heat_owner_to_neighbor);
                const double q_scale = std::max({std::abs(q_rec), std::abs(f.heat_owner_to_neighbor),
                    dt * g_new * std::max({t_rec_l, t_rec_r, 1.0})});
                if (f.owned_owner)
                {
                    const double temp = [&]
                    {
                        for (const auto& p : thermodynamic_guess.cells[*f.owned_owner].phases)
                            if (phase_mass(p) > 0.0)
                                return p.temperature;
                        return t_rec_l;
                    }();
                    local_max = std::max(local_max, std::abs(t_rec_l - temp) / (tol * std::max(t_rec_l, 1.0)));
                }
                if (f.owned_neighbor)
                {
                    const double temp = [&]
                    {
                        for (const auto& p : thermodynamic_guess.cells[*f.owned_neighbor].phases)
                            if (phase_mass(p) > 0.0)
                                return p.temperature;
                        return t_rec_r;
                    }();
                    local_max = std::max(local_max, std::abs(t_rec_r - temp) / (tol * std::max(t_rec_r, 1.0)));
                }
                if (q_scale > 0.0)
                {
                    local_max = std::max(local_max, dq / (tol * q_scale));
                }
            }
        });
    double global_max = 0.0;
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_max, &global_max);
    return global_max;
}

void State::update_reynolds_stress(const Flow::Options& options, const ScalarField& rho,
    const vented_detail::Boundary* vented, const FVM::ALEControlVolumeState* ale, Vector& out_local_impulse,
    double& out_local_impulse_scale)
{
    out_local_impulse = {};
    out_local_impulse_scale = 0.0;
    if (!options.turbulence.include_isotropic_reynolds_stress)
    {
        m->reynolds_stress_force.put_scalar(Vector{});
        return;
    }
    const auto& mesh = *m->mesh;
    const size_t nc = mesh.num_owned_cells();
    const double dt = ale ? ale->time_step() : 0.0;
    (void) dt;
    collective_detail::collective_local_validation(mesh, "Isotropic Reynolds stress scalar preparation",
        [&]
        {
            const auto r_v = rho.owned_read_view();
            const auto k_v = m->k.owned_read_view();
            auto pk_v = m->two_thirds_rho_k.owned_write_view();
            for (size_t c = 0; c < nc; ++c)
            {
                const LO cell = static_cast<LO>(c);
                const double val = (2.0 / 3.0) * r_v(cell, 0) * k_v(cell, 0);
                check(std::isfinite(val) && val >= 0.0, "Isotropic Reynolds stress energy density overflow.");
                pk_v(cell, 0) = val;
            }
        });
    m->two_thirds_rho_k.sync_ghosts();

    const bool resolved_wall = options.turbulence.wall_treatment == TurbulenceWallTreatmentType::ResolvedLowReSST;
    const auto bc = [&](int batch_id, size_t in_batch_id) -> BoundaryCondition
    {
        const auto& name = mesh.boundary_batch_name(batch_id);
        if (resolved_wall && m->resolved_wall_name_set.contains(name))
            return {BoundaryConditionType::Dirichlet, 0.0};
        const auto it = options.turbulence.k_boundary_conditions.find(name);
        if (it == options.turbulence.k_boundary_conditions.end() || it->second.type != BoundaryConditionType::Dirichlet)
            return {BoundaryConditionType::Neumann, 0.0};
        const LO face = mesh.boundary_face_batch(batch_id).face_lids.at(in_batch_id);
        const LO owner = mesh.owner_cell(face);
        return {BoundaryConditionType::Dirichlet, (2.0 / 3.0) * rho.local_value(owner) * it->second.value};
    };
    const auto bval = [&](int batch_id, size_t in_batch_id) -> double { return bc(batch_id, in_batch_id).value; };
    collective_detail::collective_local_validation(mesh, "Isotropic Reynolds stress gradient",
        [&]
        {
            m->reconstruct_scalar_gradient(
                options.turbulence.gradient_scheme, m->two_thirds_rho_k, bc, bval, m->u_comp_grad);
            const auto g_view = m->u_comp_grad.owned_read_view();
            auto f_view = m->reynolds_stress_force.owned_write_view();
            for (size_t c = 0; c < nc; ++c)
            {
                const LO cell = static_cast<LO>(c);
                for (size_t axis = 0; axis < 3; ++axis)
                {
                    const double fval = -g_view(cell, axis);
                    check(std::isfinite(fval), "Isotropic Reynolds stress gradient force is nonfinite.");
                    f_view(cell, axis) = fval;
                }
            }
        });
    m->reynolds_stress_force.sync_ghosts();
    (void) vented;
}

Vector State::reynolds_stress_force(LO cell) const noexcept
{
    return m->reynolds_stress_force.owned_value(cell);
}

void State::advance_post_convergence(const Flow::Options& options, const Flow::State& accepted, Flow::State& trial,
    const ScalarField& old_rho, const ScalarField& new_rho, const FaceField& mass_flux, const VectorField& trial_u,
    std::span<const std::vector<double>> trial_volumes, std::span<const double> trial_molecular_mu, double dt,
    const FVM::ALEControlVolumeState* ale, const vented_detail::Boundary* vented, Vector local_reynolds_impulse,
    double local_reynolds_scale, double total_abs_fourier_exchange_j)
{
    const auto& mesh = *m->mesh;
    const size_t nc = mesh.num_owned_cells();
    m->ensure_wall_distance(options, vented, d_accepted_snapshot.get());
    m->populate_molecular_and_cp(options, trial, trial_volumes, trial_molecular_mu);
    m->update_wall_scalar_diffusivity_cache(options);

    const viscous_momentum_detail::BoundaryVelocity walls(mesh, options.wall_momentum, ale);
    m->reconstruct_velocity_grad(options, trial_u, walls);
    m->reconstruct_turbulence_scalar_gradients(options, m->k, m->omega, new_rho);

    const bool sas_active =
        options.turbulence.model == TurbulenceModelType::SSTKOmegaSAS && options.turbulence.sas.enabled;
    const auto& volumes = ale ? std::span<const double>(ale->new_cell_volumes())
                              : std::span<const double>(m->transport_geometry->assembly_geometry().volumes);
    if (sas_active)
    {
        const SSTSASSource sas_source(options.turbulence.sas);
        collective_detail::collective_local_validation(mesh, "Low-Mach SST-SAS filter and Laplacian",
            [&]
            {
                for (size_t c = 0; c < nc; ++c)
                    m->sas_delta[c] = sas_source.filter_width(volumes[c]);
                FVM::unit_vector_laplacian(
                    trial_u, m->velocity_grad, *m->sas_laplacian, *m->transport_geometry,
                    [&](int batch, size_t index) { return walls.value(batch, index); },
                    [&](int batch, size_t index) { return walls.type(batch, index); }, true);
            });
    }
    else if (!m->sas_q_applied.empty())
    {
        std::ranges::fill(m->sas_q_applied, 0.0);
    }

    const SSTKOmegaEquation closure(options.turbulence.sst_coefficients);
    const std::optional<SSTSASSource> sas_source =
        sas_active ? std::optional<SSTSASSource>(options.turbulence.sas) : std::nullopt;
    std::array<double, 7> sas_local_sums{};
    double sas_local_min = std::numeric_limits<double>::max();
    double sas_local_max = 0.0;

    collective_detail::collective_local_validation(mesh, "Low-Mach SST/SST-SAS density-weighted source assembly",
        [&]
        {
            const auto kv = m->k.owned_read_view();
            const auto wv = m->omega.owned_read_view();
            const auto rv = new_rho.owned_read_view();
            const auto muv = m->molecular_mu.owned_read_view();
            const auto dv = m->wall_distance.owned_read_view();
            const auto kgv = m->k_grad.owned_read_view();
            const auto wgv = m->omega_grad.owned_read_view();
            const auto ugv = m->velocity_grad.owned_read_view();

            auto kdiff = m->k_diffusivity.owned_write_view();
            auto wdiff = m->omega_diffusivity.owned_write_view();
            auto ksrc = m->k_source.owned_write_view();
            auto ksnk = m->k_sink.owned_write_view();
            auto wsrc = m->omega_source.owned_write_view();
            auto wsnk = m->omega_sink.owned_write_view();

            for (size_t c = 0; c < nc; ++c)
            {
                const LO cell = static_cast<LO>(c);
                const double rho_c = rv(cell, 0);
                const double mol_mu_c = muv(cell, 0);
                const double k_c = kv(cell, 0);
                const double w_c = wv(cell, 0);
                const double y_w = dv(cell, 0);
                const double nu_c = rho_c > 0.0 ? mol_mu_c / rho_c : 0.0;

                double strain_squared = 0.0, rotation_squared = 0.0;
                for (size_t row = 0; row < 3; ++row)
                    for (size_t col = 0; col < 3; ++col)
                    {
                        const double gij = ugv(cell, row * 3 + col);
                        const double gji = ugv(cell, col * 3 + row);
                        const double sij = 0.5 * (gij + gji);
                        const double wij = 0.5 * (gij - gji);
                        strain_squared += sij * sij;
                        rotation_squared += wij * wij;
                    }
                const double strain_mag = std::sqrt(2.0 * strain_squared);
                const double vorticity_mag = std::sqrt(2.0 * rotation_squared);
                const Vector kg{kgv(cell, 0), kgv(cell, 1), kgv(cell, 2)};
                const Vector wg{wgv(cell, 0), wgv(cell, 1), wgv(cell, 2)};
                const KOmegaState state_kw{k_c, w_c};
                const MenterKOmegaInvariants inv{nu_c, y_w, kg.dot(wg), vorticity_mag};

                const double nu_t = closure.turbulent_kinematic_viscosity(state_kw, inv);
                const double mu_t = rho_c * nu_t;
                const double f1 = closure.blending_function_1(state_kw, inv);
                const auto coeff = closure.blended_coefficients(f1);
                const double cd = closure.cross_diffusion_source(state_kw, inv, f1);
                const double prod_kin = nu_t * strain_mag * strain_mag;

                kdiff(cell, 0) = mol_mu_c + coeff.sigma_k * mu_t;
                wdiff(cell, 0) = mol_mu_c + coeff.sigma_omega * mu_t;
                ksrc(cell, 0) = rho_c * closure.limited_production(state_kw, prod_kin);
                ksnk(cell, 0) = rho_c * closure.coefficients().beta_star * w_c;

                double q_sas = 0.0;
                if (sas_active)
                {
                    const auto lap = m->sas_laplacian->value(cell);
                    const auto res = sas_source->evaluate({.state = state_kw,
                        .strain_squared = 2.0 * strain_squared,
                        .velocity_laplacian_magnitude = std::hypot(lap.x, lap.y, lap.z),
                        .grad_k_magnitude = std::hypot(kg.x, kg.y, kg.z),
                        .grad_omega_magnitude = std::hypot(wg.x, wg.y, wg.z),
                        .delta = m->sas_delta[c],
                        .time_step = dt,
                        .beta_star = closure.coefficients().beta_star,
                        .beta = coeff.beta,
                        .gamma = coeff.gamma,
                        .kappa = closure.coefficients().kappa});
                    q_sas = res.Q_applied;
                    m->sas_q_applied[c] = q_sas;
                    const double vol = volumes[c];
                    const bool is_active = q_sas > 0.0;
                    sas_local_sums[0] += 1.0;
                    sas_local_sums[1] += is_active ? 1.0 : 0.0;
                    sas_local_sums[2] += res.time_limiter_active ? 1.0 : 0.0;
                    sas_local_sums[3] += vol;
                    sas_local_sums[4] += vol * q_sas;
                    sas_local_sums[5] += is_active ? vol : 0.0;
                    sas_local_sums[6] += res.time_limiter_active ? vol : 0.0;
                    sas_local_min = std::min(sas_local_min, q_sas);
                    sas_local_max = std::max(sas_local_max, q_sas);
                }
                const double omega_prod_kin = coeff.gamma * strain_mag * strain_mag;
                wsrc(cell, 0) = rho_c * (omega_prod_kin + std::max(cd, 0.0) + q_sas);
                wsnk(cell, 0) = rho_c * (coeff.beta * w_c + std::max(-cd / w_c, 0.0));
            }
        });
    m->k_diffusivity.sync_ghosts();
    m->omega_diffusivity.sync_ghosts();

    m->sas_trial_stats = {};
    if (sas_active)
    {
        std::array<double, 7> sums{};
        const auto comm = mesh.owned_cell_map()->getComm();
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_SUM, 7, sas_local_sums.data(), sums.data());
        double min_src = 0.0, max_src = 0.0;
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, 1, &sas_local_min, &min_src);
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &sas_local_max, &max_src);
        check(sums[0] > 0.0 && sums[3] > 0.0 && std::ranges::all_of(sums, [](double v) { return std::isfinite(v); }),
            "Low-Mach SAS global statistics require finite positive total volume and cell count.");
        auto& stats = m->sas_trial_stats;
        stats.valid = true;
        stats.active_cell_fraction = sums[1] / sums[0];
        stats.cap_active_cell_fraction = sums[2] / sums[0];
        stats.min_source = min_src;
        stats.max_source = max_src;
        stats.volume_integrated_source = sums[4];
        stats.volume_mean_source = sums[4] / sums[3];
        stats.active_volume_fraction = sums[5] / sums[3];
        stats.cap_active_volume_fraction = sums[6] / sums[3];
    }

    LinearSolveSummary k_lin, w_lin;
    const auto clip_k = m->solve_weighted_scalar(options, true, m->k, m->k_diffusivity, old_rho, new_rho, mass_flux,
        m->k_source, m->k_sink, options.turbulence.min_turbulent_kinetic_energy, dt, ale, m->trial_k, k_lin);
    const auto clip_w = m->solve_weighted_scalar(options, false, m->omega, m->omega_diffusivity, old_rho, new_rho,
        mass_flux, m->omega_source, m->omega_sink, options.turbulence.min_specific_dissipation_rate, dt, ale,
        m->trial_omega, w_lin);
    PositivityClippingStatistics combined_clip{clip_k.count + clip_w.count,
        std::max(clip_k.max_correction, clip_w.max_correction), clip_k.volume_integral + clip_w.volume_integral};

    m->evaluate_properties_from_state(options, trial, m->trial_k, m->trial_omega, new_rho, trial_u, walls,
        m->trial_nu_t, m->trial_mu_t, m->trial_k_t, nullptr);

    {
        const auto kv = m->trial_k.owned_read_view();
        const auto wv = m->trial_omega.owned_read_view();
        for (size_t c = 0; c < nc; ++c)
        {
            const LO cell = static_cast<LO>(c);
            trial.cells[c].turbulent_kinetic_energy = kv(cell, 0);
            trial.cells[c].specific_dissipation_rate = wv(cell, 0);
        }
    }
    m->build_diagnostics(options, sas_active, m->sas_trial_stats, m->trial_k, m->trial_omega, m->trial_nu_t,
        m->trial_mu_t, m->trial_k_t, m->wall_distance, m->sas_q_applied, k_lin, w_lin, combined_clip,
        local_reynolds_impulse, local_reynolds_scale, total_abs_fourier_exchange_j, m->trial_diagnostics);
    (void) accepted;
}

std::shared_ptr<const Candidate> State::capture_candidate(const Flow::Options& options) const
{
    auto cand = std::make_shared<Candidate>();
    cand->geometry_epoch = mesh_geometry_epoch(*m->mesh);
    cand->wall_distance_epoch = m->wall_distance_epoch;
    copy_scalar_values(m->trial_k, cand->k);
    copy_scalar_values(m->trial_omega, cand->omega);
    copy_scalar_values(m->trial_nu_t, cand->nu_t);
    copy_scalar_values(m->trial_mu_t, cand->mu_t);
    copy_scalar_values(m->trial_k_t, cand->k_t);
    copy_scalar_values(m->wall_distance, cand->wall_distance);
    cand->sas_statistics = m->sas_trial_stats;
    cand->sas_Q_applied = m->sas_q_applied;
    cand->diagnostics = m->trial_diagnostics;
    (void) options;
    return cand;
}

void State::restore_accepted() noexcept
{
    if (!d_accepted_snapshot)
        return;
    try
    {
        const auto& snap = *d_accepted_snapshot;
        m->ensure_geometry();
        write_and_sync_scalar_values(snap.k, m->k);
        write_and_sync_scalar_values(snap.omega, m->omega);
        write_and_sync_scalar_values(snap.nu_t, m->nu_t);
        write_and_sync_scalar_values(snap.mu_t, m->mu_t);
        write_and_sync_scalar_values(snap.k_t, m->k_t);
        write_and_sync_scalar_values(snap.wall_distance, m->wall_distance);
        m->wall_distance_epoch = snap.wall_distance_epoch;
        m->sas_accepted_stats = snap.sas_statistics;
        m->sas_q_applied = snap.sas_Q_applied;
        m->last_fourier_faces.clear();
        m->last_fourier_active = false;
        m->reynolds_stress_force.put_scalar(Vector{});
    }
    catch (...)
    {
    }
}

std::shared_ptr<const Candidate> State::stage_candidate(const Flow::Options& options, const Candidate& candidate,
    Flow::Diagnostics& diagnostics, const Flow::State* archived_state)
{
    const size_t nc = m->mesh->num_owned_cells();
    const auto epoch = mesh_geometry_epoch(*m->mesh);
    std::shared_ptr<Candidate> staged;
    collective_detail::collective_local_validation(*m->mesh, "Stage turbulence candidate state",
        [&]
        {
            check(candidate.k.size() == nc && candidate.omega.size() == nc && candidate.nu_t.size() == nc &&
                      candidate.mu_t.size() == nc && candidate.k_t.size() == nc &&
                      candidate.wall_distance.size() == nc &&
                      (candidate.sas_Q_applied.empty() || candidate.sas_Q_applied.size() == nc),
                "Turbulence candidate snapshot size does not match live owned mesh.");
            check_finite_nonnegative(candidate.k, "Candidate k is invalid.");
            check_finite_nonnegative(candidate.omega, "Candidate omega is invalid.");
            check_finite_nonnegative(candidate.nu_t, "Candidate nu_t is invalid.");
            check_finite_nonnegative(candidate.mu_t, "Candidate mu_t is invalid.");
            check_finite_nonnegative(candidate.k_t, "Candidate k_t is invalid.");
            check_finite_nonnegative(candidate.wall_distance, "Candidate wall distance is invalid.");
            check_finite_nonnegative(candidate.sas_Q_applied, "Candidate SAS source is invalid.");
            for (size_t c = 0; c < nc; ++c)
            {
                check(candidate.k[c] >= options.turbulence.min_turbulent_kinetic_energy &&
                          candidate.omega[c] >= options.turbulence.min_specific_dissipation_rate,
                    "Turbulence candidate violates the k or omega floor.");
                if (archived_state)
                {
                    const auto& cell = archived_state->cells[c];
                    check(cell.turbulent_kinetic_energy == candidate.k[c] &&
                              cell.specific_dissipation_rate == candidate.omega[c],
                        "Archived turbulence fields disagree with the flow cell state.");
                    std::vector<double> phase_volumes;
                    if (options.turbulence.mixture_specific_heat_capacity)
                    {
                        phase_volumes.resize(cell.phases.size());
                        for (size_t a = 0; a < cell.phases.size(); ++a)
                            phase_volumes[a] = eqmom_native_detail::sample_accepted_phase(cell, options, a).volume;
                    }
                    double mass = 0.0;
                    for (const auto& phase : cell.phases)
                        mass += phase_mass(phase);
                    const double cp = compute_cell_cp(options, cell, phase_volumes, mass);
                    check(std::isfinite(candidate.mu_t[c] * cp / options.turbulence.turbulent_prandtl_number),
                        "Archived turbulence conductivity closure overflows.");
                }
            }
            if (!diagnostics.turbulence)
                diagnostics.turbulence = candidate.diagnostics;
            diagnostics.turbulence->geometry_epoch = epoch;
            diagnostics.turbulence->wall_distance_epoch = epoch;

            staged = std::make_shared<Candidate>(candidate);
            staged->geometry_epoch = epoch;
            staged->wall_distance_epoch = epoch;
            staged->diagnostics.geometry_epoch = epoch;
            staged->diagnostics.wall_distance_epoch = epoch;
            m->staged_sas_q_applied = candidate.sas_Q_applied;

            write_scalar_values(candidate.k, m->trial_k);
            write_scalar_values(candidate.omega, m->trial_omega);
            write_scalar_values(candidate.nu_t, m->trial_nu_t);
            write_scalar_values(candidate.mu_t, m->trial_mu_t);
            write_scalar_values(candidate.k_t, m->trial_k_t);
            write_scalar_values(candidate.wall_distance, m->staged_wall_distance);
        });
    m->ensure_geometry();
    m->trial_k.sync_ghosts();
    m->trial_omega.sync_ghosts();
    m->trial_nu_t.sync_ghosts();
    m->trial_mu_t.sync_ghosts();
    m->trial_k_t.sync_ghosts();
    m->staged_wall_distance.sync_ghosts();
    return staged;
}

void State::publish_staged_candidate(std::shared_ptr<const Candidate> candidate) noexcept
{
    const auto swap_storage = [](ScalarField& accepted, ScalarField& staged)
    {
        accepted.owned_data().swap(staged.owned_data());
        accepted.overlap_data().swap(staged.overlap_data());
    };
    swap_storage(m->k, m->trial_k);
    swap_storage(m->omega, m->trial_omega);
    swap_storage(m->nu_t, m->trial_nu_t);
    swap_storage(m->mu_t, m->trial_mu_t);
    swap_storage(m->k_t, m->trial_k_t);
    swap_storage(m->wall_distance, m->staged_wall_distance);
    m->wall_distance_epoch = candidate->wall_distance_epoch;
    m->sas_accepted_stats = candidate->sas_statistics;
    m->sas_q_applied.swap(m->staged_sas_q_applied);
    d_accepted_snapshot.swap(candidate);
}

} // namespace SimpleFluid::Reacting::turbulence_detail
