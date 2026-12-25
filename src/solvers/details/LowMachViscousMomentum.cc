#include "solvers/details/LowMachViscousMomentum.hh"

#include "FVM/details/FieldStoredTransportSystem.hh"
#include "FVM/details/OperatorDetails.hh"
#include "equations/CollectiveValidation.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace SimpleFluid::Reacting::viscous_momentum_detail
{
namespace
{
using Policy = Flow::WallMomentumPolicy;
using Condition = Flow::WallVelocityCondition;
using Stress = Flow::ViscousStressForm;
using collective_detail::collective_local_validation;
using collective_detail::require_uniform_value;

constexpr double roundoff = 64 * std::numeric_limits<double>::epsilon();

Vector read_vector(const auto& view, size_t row)
{
    return {view(row, 0), view(row, 1), view(row, 2)};
}

bool has_free_tangential_traction(Condition condition)
{
    return condition == Condition::Slip || condition == Condition::MovingFreeSurfaceCap;
}

bool follows_mesh(Condition condition)
{
    return condition == Condition::MovingCapNoSlip || condition == Condition::MovingFreeSurfaceCap;
}

const std::string& patch_name(const Mesh& mesh, LO face)
{
    return mesh.boundary_batch_name(mesh.boundary_id(face));
}

size_t normal_axis(const Vector& normal)
{
    for (size_t axis = 0; axis < 3; ++axis)
        if (std::abs(normal.component(axis)) == 1. && normal.component((axis + 1) % 3) == 0. &&
            normal.component((axis + 2) % 3) == 0.)
            return axis;
    throw std::invalid_argument("Physical viscous slip requires an axis-aligned wall.");
}

void validate_face_orientation(const Mesh& mesh, LO face)
{
    const LO owner = mesh.owner_cell(face);
    const auto displacement = mesh.is_geometry_exterior_face(face)
                                  ? mesh.face_centroid(face) - mesh.cell_centroid(owner)
                                  : mesh.cell_center_vector(face, owner);
    const auto area = mesh.face_area_vector_outward(face, owner);
    const double projection = area.dot(displacement);
    if (!(projection > 0) || !std::isfinite(projection))
        throw std::invalid_argument("Physical viscous stress requires finite, positively oriented face geometry.");
}
} // namespace

void validate_options(const Mesh& mesh, const Flow::Options& options)
{
    const auto& walls = options.wall_momentum;
    require_uniform_value(mesh, static_cast<int>(walls.policy), "Low-Mach wall momentum policy");
    require_uniform_value(mesh, static_cast<int>(walls.stress), "Low-Mach viscous stress form");
    collective_local_validation(mesh, "Low-Mach wall momentum configuration",
        [&]
        {
            if ((walls.policy != Policy::LegacyInviscidSlip && walls.policy != Policy::PhysicalViscousWalls) ||
                (walls.stress != Stress::FullNewtonianDeviatoric && walls.stress != Stress::LaplacianOnly))
                throw std::invalid_argument("Invalid Low-Mach wall momentum policy or stress form.");
            if (!enabled(options) && (!walls.patches.empty() || walls.stress != Stress::FullNewtonianDeviatoric))
                throw std::invalid_argument("Wall patches and stress selection require PhysicalViscousWalls.");
            for (const auto& [name, patch] : walls.patches)
            {
                const auto condition = patch.condition;
                const auto velocity = patch.tangential_velocity;
                if (name.empty() || condition < Condition::Slip || condition > Condition::MovingFreeSurfaceCap ||
                    !std::isfinite(velocity.x) || !std::isfinite(velocity.y) || !std::isfinite(velocity.z) ||
                    ((condition == Condition::NoSlip || has_free_tangential_traction(condition)) &&
                        velocity != Vector{}))
                    throw std::invalid_argument(
                        "Invalid Low-Mach wall condition or material velocity for patch " + name);
            }
        });
    if (!enabled(options))
        return;

    require_uniform_value(mesh, walls.patches.size(), "Low-Mach wall patch count");
    for (const auto& [name, patch] : walls.patches)
    {
        require_uniform_value(mesh, name.size(), "Low-Mach wall patch name size");
        for (const unsigned char byte : name)
            require_uniform_value(mesh, int(byte), "Low-Mach wall patch name");
        require_uniform_value(mesh, static_cast<int>(patch.condition), "Low-Mach wall patch condition");
        for (size_t axis = 0; axis < 3; ++axis)
            require_uniform_value(mesh, patch.tangential_velocity.component(axis), "Low-Mach wall patch velocity");

        int local_found = 0, found = 0;
        collective_local_validation(mesh, "Low-Mach physical wall patch",
            [&]
            {
                for (const auto& [id, batch] : mesh.boundary_batches())
                    if (mesh.boundary_batch_name(id) == name)
                        for (const LO face : batch.face_lids)
                            if (mesh.is_owned_face(face) && mesh.is_geometry_exterior_face(face))
                            {
                                local_found = 1;
                                const auto normal = mesh.face_normal_outward(face, mesh.owner_cell(face));
                                if (has_free_tangential_traction(patch.condition))
                                    (void) normal_axis(normal);
                                const auto v = patch.tangential_velocity;
                                const auto scale = std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)});
                                if (std::abs(v.dot(normal)) > roundoff * scale)
                                    throw std::invalid_argument("Low-Mach wall velocity must be tangential on " + name);
                            }
            });
        Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_found, &found);
        if (!found)
            throw std::invalid_argument("Unknown Low-Mach physical wall patch " + name);
    }
    collective_local_validation(mesh, "Low-Mach physical wall coverage and geometry",
        [&]
        {
            if (!std::holds_alternative<Mesh::MultiRegionPtr>(mesh.variant()) &&
                FVM::detail::stored_transport_has_non_orthogonal_faces(mesh))
                throw std::invalid_argument("Physical viscous walls require orthogonal transport geometry.");
            for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
            {
                const LO face = static_cast<LO>(f);
                validate_face_orientation(mesh, face);
                if (mesh.is_geometry_exterior_face(face) && !walls.patches.contains(patch_name(mesh, face)))
                    throw std::invalid_argument("Missing Low-Mach physical wall patch " + patch_name(mesh, face));
            }
        });
}

void validate_fixed(const Mesh& mesh, const Flow::Options& options)
{
    if (!enabled(options))
        return;
    collective_local_validation(mesh, "Fixed-grid Low-Mach wall momentum",
        [&]
        {
            for (const auto& [name, patch] : options.wall_momentum.patches)
                if (follows_mesh(patch.condition))
                    throw std::invalid_argument("Moving cap wall conditions require planar ALE on " + name);
        });
}

void validate_planar(
    const Mesh& mesh, const Flow::Options& options, size_t axis, double surface, bool moving_cap, bool vented)
{
    if (!enabled(options))
        return;
    collective_local_validation(mesh, "Prescribed planar Low-Mach viscous wall placement",
        [&]
        {
            for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
            {
                const LO face = static_cast<LO>(f);
                if (!mesh.is_geometry_exterior_face(face))
                    continue;
                const auto center = mesh.face_centroid(face).component(axis);
                const auto normal = mesh.face_normal_outward(face, mesh.owner_cell(face));
                const bool upper_cap =
                    normal.component(axis) == 1. &&
                    std::abs(center - surface) <= roundoff * std::max(std::abs(center), std::abs(surface));
                const auto condition = options.wall_momentum.patches.at(patch_name(mesh, face)).condition;
                if (vented && ((condition == Condition::MovingFreeSurfaceCap) != upper_cap ||
                                  condition == Condition::MovingCapNoSlip))
                    throw std::invalid_argument(
                        "MovingFreeSurfaceCap must cover the complete vented upper planar cap.");
                if (!vented && condition == Condition::MovingFreeSurfaceCap)
                    throw std::invalid_argument("MovingFreeSurfaceCap requires a vented planar surface.");
                const bool moving = condition == Condition::MovingCapNoSlip;
                if (!vented && ((moving && !upper_cap) || (moving_cap && upper_cap && !moving)))
                    throw std::invalid_argument("MovingCapNoSlip must cover the moving upper planar cap.");
            }
        });
}

WallMomentum::ExplicitStress::ExplicitStress(SP<const Mesh> mesh)
    : component(mesh, "viscous_velocity_component"),
      gradients{VectorField(mesh, "viscous_grad_u"), VectorField(mesh, "viscous_grad_v"),
          VectorField(mesh, "viscous_grad_w")},
      traction(mesh, "viscous_explicit_traction"), lagged_velocity(mesh->num_owned_cells())
{
}

BoundaryVelocity::BoundaryVelocity(const Mesh& mesh, const Flow::WallMomentumOptions& options,
    const FVM::ALEControlVolumeState* ale, bool validate_trial_geometry)
    : d_mesh(mesh)
{
    if (options.policy != Policy::PhysicalViscousWalls)
        return;

    collective_local_validation(d_mesh, "Low-Mach material wall velocities",
        [&]
        {
            if (ale && validate_trial_geometry)
            {
                if (std::holds_alternative<Mesh::MultiRegionPtr>(d_mesh.variant()))
                {
                    for (size_t f = 0; f < d_mesh.num_owned_faces(); ++f)
                        validate_face_orientation(d_mesh, static_cast<LO>(f));
                }
                else if (FVM::detail::stored_transport_has_non_orthogonal_faces(d_mesh))
                    throw std::invalid_argument("Physical viscous walls require orthogonal trial geometry.");
            }
            d_walls.resize(d_mesh.num_faces());
            for (const auto& [batch, faces] : d_mesh.boundary_batches())
            {
                for (size_t index = 0; index < faces.face_lids.size(); ++index)
                {
                    const LO face = faces.face_lids[index];
                    if (!d_mesh.is_geometry_exterior_face(face))
                        continue;
                    const auto& patch = options.patches.at(d_mesh.boundary_batch_name(batch));
                    const auto normal = d_mesh.face_normal_outward(face, d_mesh.owner_cell(face));
                    const double swept = ale ? ale->face_mesh_fluxes()[face] : 0.;
                    const bool moving = follows_mesh(patch.condition);
                    if (!moving && swept != 0.)
                        throw std::invalid_argument("Stationary Low-Mach wall has nonzero certified swept rate.");
                    auto& wall = d_walls[face];
                    wall.batch = batch;
                    wall.index = index;
                    wall.velocity = patch.tangential_velocity - normal * patch.tangential_velocity.dot(normal);
                    if (moving)
                        wall.velocity = wall.velocity + normal * (swept / d_mesh.face_area(face));
                    if (!std::isfinite(wall.velocity.x) || !std::isfinite(wall.velocity.y) ||
                        !std::isfinite(wall.velocity.z))
                        throw std::invalid_argument("Low-Mach material wall velocity is not finite.");
                    if (has_free_tangential_traction(patch.condition))
                    {
                        wall.type = BoundaryConditionType::Slip;
                        wall.dirichlet[normal_axis(normal)] = true;
                    }
                    else
                    {
                        wall.type = BoundaryConditionType::Dirichlet;
                        wall.dirichlet.fill(true);
                    }
                }
            }
        });
}

BoundaryConditionType BoundaryVelocity::type(int patch, size_t index) const
{
    return d_walls.empty() ? BoundaryConditionType::Neumann
                           : d_walls[d_mesh.boundary_face_batch(patch).face_lids.at(index)].type;
}

BoundaryCondition BoundaryVelocity::component(int patch, size_t index, size_t axis) const
{
    if (!d_walls.empty())
    {
        const auto& wall = d_walls[d_mesh.boundary_face_batch(patch).face_lids.at(index)];
        if (wall.dirichlet[axis])
            return {BoundaryConditionType::Dirichlet, wall.velocity.component(axis)};
    }
    return {BoundaryConditionType::Neumann, 0.};
}

Vector BoundaryVelocity::value(int patch, size_t index) const
{
    return d_walls.empty() ? Vector{} : d_walls[d_mesh.boundary_face_batch(patch).face_lids.at(index)].velocity;
}

WallMomentum::WallMomentum(SP<const Mesh> mesh, const Flow::WallMomentumOptions& options,
    const FVM::ALEControlVolumeState* ale, bool composite_skew)
    : d_mesh(std::move(mesh)), d_boundary(*d_mesh, options, ale, true),
      d_deviatoric(options.stress == Stress::FullNewtonianDeviatoric),
      d_deferred_diffusion(composite_skew)
{
    if (d_deviatoric || d_deferred_diffusion)
        d_explicit_stress.emplace(d_mesh);
    if (d_deferred_diffusion)
        d_candidate_traction.emplace(d_mesh, "viscous_candidate_traction");
}

Momentum::boundary_type WallMomentum::boundary() const
{
    return [this](int patch, size_t f, size_t axis) { return d_boundary.component(patch, f, axis); };
}

Momentum::boundary_value_type WallMomentum::boundary_value() const
{
    return [this](int patch, size_t f, size_t axis) { return d_boundary.value(patch, f).component(axis); };
}

double WallMomentum::face_viscosity(LO face, LO owner, const ScalarField& mu, const BoundaryViscosity* wall_mu) const
{
    const auto& wall = d_boundary.d_walls[face];
    return FVM::boundary_coefficient<Flow::Pack>(wall_mu, wall.batch, wall.index, mu.local_value(owner));
}

void WallMomentum::prepare_explicit_traction(
    const VectorField& lagged, const ScalarField& mu, const GradientCache& cache, const BoundaryViscosity* wall_mu)
{
    if (!d_explicit_stress)
        return;
    auto& stress = *d_explicit_stress;
    const auto& mesh = *d_mesh;
    int local_viscous = 0, viscous = 0;
    const auto viscosity = mu.owned_read_view();
    for (size_t c = 0; c < mesh.num_owned_cells(); ++c)
        local_viscous |= viscosity(c, 0) > 0.;
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_viscous, &viscous);
    stress.active = viscous != 0;
    if (!stress.active)
        return;

    const auto velocities = lagged.local_read_view();
    for (size_t c = 0; c < stress.lagged_velocity.size(); ++c)
        stress.lagged_velocity[c] = read_vector(velocities, c);
    assemble_explicit_traction(lagged, mu, cache, wall_mu, stress.traction);
}

void WallMomentum::assemble_explicit_traction(const VectorField& velocity, const ScalarField& mu,
    const GradientCache& cache, const BoundaryViscosity* wall_mu, TractionField& traction_field)
{
    auto& stress = *d_explicit_stress;
    const auto& mesh = *d_mesh;
    const auto condition = boundary();
    const auto value = boundary_value();
    const auto velocities = velocity.local_read_view();
    for (size_t axis = 0; axis < 3; ++axis)
    {
        {
            auto values = stress.component.owned_write_view();
            for (size_t c = 0; c < mesh.num_owned_cells(); ++c)
                values(c, 0) = velocities(c, axis);
        }
        stress.component.sync_ghosts();
        collective_local_validation(mesh, "Low-Mach boundary-aware viscous gradient",
            [&]
            {
                FVM::cell_gradient(
                    stress.component, [&](int p, size_t f) { return condition(p, f, axis); },
                    [&](int p, size_t f) { return value(p, f, axis); }, stress.gradients[axis], cache);
            });
        stress.gradients[axis].sync_ghosts();
    }

    collective_local_validation(mesh, "Low-Mach canonical explicit viscous traction",
        [&]
        {
            const std::array gradients{stress.gradients[0].local_read_view(), stress.gradients[1].local_read_view(),
                stress.gradients[2].local_read_view()};
            const auto viscosities = mu.local_read_view();
            auto tractions = traction_field.owned_write_view();
            for (const LO face : traction_field.owned_face_ids())
            {
                const LO owner = mesh.owner_cell(face);
                const auto normal = mesh.face_normal_outward(face, owner);
                const double area = mesh.face_area(face);
                std::array<Vector, 3> gradient;
                for (size_t axis = 0; axis < 3; ++axis)
                    gradient[axis] = read_vector(gradients[axis], owner);
                double viscosity = viscosities(owner, 0);
                const bool exterior = mesh.is_geometry_exterior_face(face);
                Vector displacement{};
                if (exterior)
                {
                    const auto& wall = d_boundary.d_walls[face];
                    viscosity = face_viscosity(face, owner, mu, wall_mu);
                    const auto delta = wall.velocity - read_vector(velocities, owner);
                    displacement = mesh.face_centroid(face) - mesh.cell_centroid(owner);
                    const double distance = displacement.dot(normal);
                    for (size_t axis = 0; axis < 3; ++axis)
                    {
                        auto& g = gradient[axis];
                        if (wall.dirichlet[axis] && d_deferred_diffusion)
                        {
                            // Retain the fitted tangential derivative while making the face gradient
                            // reproduce the material wall value along the cell-to-face displacement.
                            g = g + normal * ((delta.component(axis) - g.dot(displacement)) / distance);
                        }
                        else
                        {
                            const double derivative = wall.dirichlet[axis] ? delta.component(axis) / distance : 0.;
                            g = g + normal * (derivative - g.dot(normal));
                        }
                    }
                }
                else
                {
                    const LO neighbor = mesh.opposite_or_periodic_neighbor_cell(face, owner);
                    const double dl = mesh.cell_to_face_distance(face, owner);
                    const double dr = mesh.cell_to_face_distance(face, neighbor);
                    for (size_t axis = 0; axis < 3; ++axis)
                        gradient[axis] =
                            (gradient[axis] * dr + read_vector(gradients[axis], neighbor) * dl) / (dl + dr);
                    viscosity = FVM::detail::face_coefficient_value(mesh, face, owner, neighbor, viscosity,
                        viscosities(neighbor, 0), FVM::FaceCoefficientInterpolation::Harmonic);
                    if (d_deferred_diffusion)
                    {
                        displacement = mesh.cell_center_vector(face, owner);
                        const auto delta = read_vector(velocities, neighbor) - read_vector(velocities, owner);
                        const double distance_squared = displacement.dot(displacement);
                        for (size_t axis = 0; axis < 3; ++axis)
                        {
                            auto& g = gradient[axis];
                            g = g + displacement * ((delta.component(axis) - g.dot(displacement)) / distance_squared);
                        }
                    }
                }
                Vector traction{};
                if (d_deviatoric)
                {
                    const double divergence = gradient[0].x + gradient[1].y + gradient[2].z;
                    traction = (gradient[0] * normal.x + gradient[1] * normal.y + gradient[2] * normal.z -
                                   normal * ((2. / 3.) * divergence)) *
                               (viscosity * area);
                }
                if (d_deferred_diffusion)
                {
                    const auto tangential_area = FVM::detail::non_orthogonal_area_vector(normal * area, displacement);
                    for (size_t axis = 0; axis < 3; ++axis)
                        traction.component(axis) += viscosity * gradient[axis].dot(tangential_area);
                }
                for (size_t axis = 0; axis < 3; ++axis)
                {
                    if (exterior && !d_boundary.d_walls[face].dirichlet[axis])
                        traction.component(axis) = 0.; // Slip has zero total tangential traction.
                    if (!std::isfinite(traction.component(axis)))
                        throw std::runtime_error("Low-Mach explicit viscous traction is nonfinite.");
                }
                const auto row = traction_field.owned_row(face);
                for (size_t axis = 0; axis < 3; ++axis)
                    tractions(row, axis) = traction.component(axis);
            }
        });
    traction_field.sync_ghosts();
}

Vector WallMomentum::net_traction(LO cell, const TractionField& face_traction) const
{
    Vector force{};
    const auto tractions = face_traction.local_read_view();
    for (const LO face : d_mesh->faces(cell))
    {
        const auto traction = read_vector(tractions, face);
        force = d_mesh->owner_cell(face) == cell ? force + traction : force - traction;
    }
    return force;
}

Vector WallMomentum::explicit_force(LO cell) const
{
    return d_explicit_stress && d_explicit_stress->active ? net_traction(cell, d_explicit_stress->traction) : Vector{};
}

double WallMomentum::convergence_error(const VectorField& projected, const ScalarField& mu, const ScalarField& rho,
    const GradientCache& cache, double dt, double tolerance, const BoundaryViscosity* wall_mu)
{
    if (!d_explicit_stress || !d_explicit_stress->active)
        return 0.;
    const auto& stress = *d_explicit_stress;
    std::array<double, 2> local{}, global{};
    const auto velocities = projected.local_read_view();
    for (size_t c = 0; c < stress.lagged_velocity.size(); ++c)
    {
        const auto old = stress.lagged_velocity[c];
        const auto next = read_vector(velocities, c);
        for (size_t axis = 0; axis < 3; ++axis)
        {
            local[0] = std::max(local[0], std::abs(next.component(axis) - old.component(axis)));
            local[1] = std::max({local[1], std::abs(next.component(axis)), std::abs(old.component(axis))});
        }
    }
    for (const auto& wall : d_boundary.d_walls)
        local[1] =
            std::max({local[1], std::abs(wall.velocity.x), std::abs(wall.velocity.y), std::abs(wall.velocity.z)});
    Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 2, local.data(), global.data());
    const double velocity_scale = std::max(global[1], std::numeric_limits<double>::min());
    const double velocity_change = global[0] / velocity_scale;
    if (!d_candidate_traction || global[0] == 0. || velocity_change > tolerance)
        return velocity_change;

    // The component solve checked the residual with lagged traction on its RHS. This
    // evaluates the missing contribution of the full stress operator at the new iterate.
    assemble_explicit_traction(projected, mu, cache, wall_mu, *d_candidate_traction);
    double local_residual = 0., residual = 0.;
    const auto& mesh = *d_mesh;
    collective_local_validation(mesh, "Low-Mach corrected viscous momentum residual",
        [&]
        {
            const auto densities = rho.local_read_view();
            for (size_t c = 0; c < mesh.num_owned_cells(); ++c)
            {
                const LO cell = static_cast<LO>(c);
                const auto defect = net_traction(cell, *d_candidate_traction) - net_traction(cell, stress.traction);
                const double inverse_storage = dt / (densities(cell, 0) * mesh.cell_volume(cell));
                for (size_t axis = 0; axis < 3; ++axis)
                {
                    const double scaled_residual = std::abs(defect.component(axis)) * inverse_storage / velocity_scale;
                    if (!std::isfinite(scaled_residual))
                        throw std::runtime_error("Low-Mach corrected viscous momentum residual is nonfinite.");
                    local_residual = std::max(local_residual, scaled_residual);
                }
            }
        });
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_residual, &residual);
    return std::max(velocity_change, residual);
}

WallLedger WallMomentum::wall_ledger(
    const VectorField& predicted, const ScalarField& mu, double dt, const BoundaryViscosity* wall_mu) const
{
    WallLedger ledger;
    const auto& mesh = *d_mesh;
    collective_local_validation(mesh, "Low-Mach discrete viscous wall ledger",
        [&]
        {
            for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
            {
                const LO face = static_cast<LO>(f);
                if (!mesh.is_geometry_exterior_face(face))
                    continue;
                const LO owner = mesh.owner_cell(face);
                const auto& wall = d_boundary.d_walls[face];
                const auto delta = wall.velocity - predicted.local_value(owner);
                const double coefficient = FVM::detail::boundary_diffusion_coefficient(
                    mesh, face, owner, face_viscosity(face, owner, mu, wall_mu));
                const Vector deferred = d_explicit_stress && d_explicit_stress->active
                                            ? d_explicit_stress->traction.owned_value(face)
                                            : Vector{};
                for (size_t axis = 0; axis < 3; ++axis)
                {
                    const double implicit = wall.dirichlet[axis] ? coefficient * delta.component(axis) : 0.;
                    const double impulse = dt * (implicit + deferred.component(axis));
                    const double work = impulse * wall.velocity.component(axis);
                    if (!std::isfinite(impulse) || !std::isfinite(work))
                        throw std::runtime_error("Low-Mach viscous wall impulse or work overflows.");
                    ledger.impulse[axis] += impulse;
                    ledger.magnitude[axis] += dt * (std::abs(implicit) + std::abs(deferred.component(axis)));
                    ledger.work += work;
                }
            }
        });
    return ledger;
}
} // namespace SimpleFluid::Reacting::viscous_momentum_detail
