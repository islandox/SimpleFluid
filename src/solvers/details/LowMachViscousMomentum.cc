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

void validate_orthogonal_face(const Mesh& mesh, LO face)
{
    const LO owner = mesh.owner_cell(face);
    const auto displacement = mesh.is_geometry_exterior_face(face)
                                  ? mesh.face_centroid(face) - mesh.cell_centroid(owner)
                                  : mesh.cell_center_vector(face, owner);
    const auto area = mesh.face_area_vector_outward(face, owner);
    if (!(area.dot(displacement) > 0))
        throw std::invalid_argument("Physical viscous walls require orthogonal face geometry.");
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
    collective_local_validation(mesh, "Low-Mach physical wall coverage and orthogonality",
        [&]
        {
            if (FVM::detail::stored_transport_has_non_orthogonal_faces(mesh))
                throw std::invalid_argument("Physical viscous walls require orthogonal transport geometry.");
            for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
            {
                const LO face = static_cast<LO>(f);
                validate_orthogonal_face(mesh, face);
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

WallMomentum::CrossStress::CrossStress(SP<const Mesh> mesh)
    : component(mesh, "viscous_velocity_component"),
      gradients{VectorField(mesh, "viscous_grad_u"), VectorField(mesh, "viscous_grad_v"),
          VectorField(mesh, "viscous_grad_w")},
      traction(mesh, "viscous_cross_traction"), lagged_velocity(mesh->num_owned_cells())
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
            if (ale && validate_trial_geometry && FVM::detail::stored_transport_has_non_orthogonal_faces(d_mesh))
                throw std::invalid_argument("Physical viscous walls require orthogonal trial geometry.");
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

WallMomentum::WallMomentum(
    SP<const Mesh> mesh, const Flow::WallMomentumOptions& options, const FVM::ALEControlVolumeState* ale)
    : d_mesh(std::move(mesh)), d_boundary(*d_mesh, options, ale, true)
{
    if (options.stress == Stress::FullNewtonianDeviatoric)
        d_cross.emplace(d_mesh);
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

void WallMomentum::prepare_cross_stress(
    const VectorField& lagged, const ScalarField& mu, const GradientCache& cache, const BoundaryViscosity* wall_mu)
{
    if (!d_cross)
        return;
    auto& cross = *d_cross;
    const auto& mesh = *d_mesh;
    int local_viscous = 0, viscous = 0;
    for (size_t c = 0; c < mesh.num_owned_cells(); ++c)
        local_viscous |= mu.owned_value(static_cast<LO>(c)) > 0.;
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_viscous, &viscous);
    cross.active = viscous != 0;
    if (!cross.active)
        return;

    const auto condition = boundary();
    const auto value = boundary_value();
    for (size_t c = 0; c < cross.lagged_velocity.size(); ++c)
        cross.lagged_velocity[c] = lagged.local_value(static_cast<LO>(c));
    for (size_t axis = 0; axis < 3; ++axis)
    {
        for (size_t c = 0; c < cross.lagged_velocity.size(); ++c)
            cross.component.set_owned_value(static_cast<LO>(c), cross.lagged_velocity[c].component(axis));
        cross.component.sync_ghosts();
        collective_local_validation(mesh, "Low-Mach boundary-aware viscous gradient",
            [&]
            {
                FVM::cell_gradient(
                    cross.component, [&](int p, size_t f) { return condition(p, f, axis); },
                    [&](int p, size_t f) { return value(p, f, axis); }, cross.gradients[axis], cache);
            });
        cross.gradients[axis].sync_ghosts();
    }

    collective_local_validation(mesh, "Low-Mach canonical viscous cross-traction",
        [&]
        {
            for (const LO face : cross.traction.owned_face_ids())
            {
                const LO owner = mesh.owner_cell(face);
                const auto normal = mesh.face_normal_outward(face, owner);
                std::array<Vector, 3> gradient;
                for (size_t axis = 0; axis < 3; ++axis)
                    gradient[axis] = cross.gradients[axis].local_value(owner);
                double viscosity = mu.local_value(owner);
                const bool exterior = mesh.is_geometry_exterior_face(face);
                if (exterior)
                {
                    const auto& wall = d_boundary.d_walls[face];
                    viscosity = face_viscosity(face, owner, mu, wall_mu);
                    const auto delta = wall.velocity - lagged.local_value(owner);
                    const double distance = (mesh.face_centroid(face) - mesh.cell_centroid(owner)).dot(normal);
                    for (size_t axis = 0; axis < 3; ++axis)
                    {
                        const double derivative = wall.dirichlet[axis] ? delta.component(axis) / distance : 0.;
                        gradient[axis] = gradient[axis] + normal * (derivative - gradient[axis].dot(normal));
                    }
                }
                else
                {
                    const LO neighbor = mesh.opposite_or_periodic_neighbor_cell(face, owner);
                    const double dl = mesh.cell_to_face_distance(face, owner);
                    const double dr = mesh.cell_to_face_distance(face, neighbor);
                    for (size_t axis = 0; axis < 3; ++axis)
                        gradient[axis] =
                            (gradient[axis] * dr + cross.gradients[axis].local_value(neighbor) * dl) / (dl + dr);
                    viscosity = FVM::detail::face_coefficient_value(mesh, face, owner, neighbor, viscosity,
                        mu.local_value(neighbor), FVM::FaceCoefficientInterpolation::Harmonic);
                }
                const double divergence = gradient[0].x + gradient[1].y + gradient[2].z;
                auto traction = (gradient[0] * normal.x + gradient[1] * normal.y + gradient[2] * normal.z -
                                    normal * ((2. / 3.) * divergence)) *
                                (viscosity * mesh.face_area(face));
                for (size_t axis = 0; axis < 3; ++axis)
                {
                    if (exterior && !d_boundary.d_walls[face].dirichlet[axis])
                        traction.component(axis) = 0.; // Slip has zero total tangential traction.
                    if (!std::isfinite(traction.component(axis)))
                        throw std::runtime_error("Low-Mach viscous cross-traction is nonfinite.");
                }
                cross.traction.set_owned_value(face, traction);
            }
        });
    cross.traction.sync_ghosts();
}

Vector WallMomentum::cross_force(LO cell) const
{
    Vector force{};
    if (d_cross && d_cross->active)
        for (const LO face : d_mesh->faces(cell))
        {
            const auto traction = d_cross->traction.local_value(face);
            force = d_mesh->owner_cell(face) == cell ? force + traction : force - traction;
        }
    return force;
}

double WallMomentum::velocity_change(const VectorField& projected) const
{
    if (!d_cross || !d_cross->active)
        return 0.;
    const auto& cross = *d_cross;
    std::array<double, 2> local{}, global{};
    for (size_t c = 0; c < cross.lagged_velocity.size(); ++c)
    {
        const auto old = cross.lagged_velocity[c];
        const auto next = projected.local_value(static_cast<LO>(c));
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
    return global[0] / std::max(global[1], std::numeric_limits<double>::min());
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
                const Vector cross = d_cross && d_cross->active ? d_cross->traction.owned_value(face) : Vector{};
                for (size_t axis = 0; axis < 3; ++axis)
                {
                    const double implicit = wall.dirichlet[axis] ? coefficient * delta.component(axis) : 0.;
                    const double impulse = dt * (implicit + cross.component(axis));
                    const double work = impulse * wall.velocity.component(axis);
                    if (!std::isfinite(impulse) || !std::isfinite(work))
                        throw std::runtime_error("Low-Mach viscous wall impulse or work overflows.");
                    ledger.impulse[axis] += impulse;
                    ledger.magnitude[axis] += dt * (std::abs(implicit) + std::abs(cross.component(axis)));
                    ledger.work += work;
                }
            }
        });
    return ledger;
}
} // namespace SimpleFluid::Reacting::viscous_momentum_detail
