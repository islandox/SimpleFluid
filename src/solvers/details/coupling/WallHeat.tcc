/**
 * @file WallHeat.tcc
 * @brief Canonical wall heat snapshots and finite-vapor owner validation.
 */

#include "FVM/BoundaryCache.hh"
#include "equations/BoussFiniteVapor.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/MultiphysicsSolverCoupler.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>

namespace SimpleFluid
{

template<TpetraTypePack Pack> struct MultiphysicsSolverCoupler<Pack>::BoussWallTrial
{
    using Cache = typename temperature_equation_type::boundary_cache_type;
    struct Face
    {
        int batch = 0;
        std::size_t slot = 0;
        local_ordinal_type owner = 0;
        scalar_type conductivity = 0, owned_conductivity = 0;
    };
    SP<const Cache> original, flux;
    std::shared_ptr<const Reacting::ReactionMechanism> mechanism;
    const field_type* conductivity = nullptr;
    const Cache* boundary_conductivity = nullptr;
    std::vector<Face> faces;
    std::vector<Reacting::BoussWallHeatBudget> cells;
    std::uint64_t epoch = 0, signature = 0;
    scalar_type interval_end = 0, time_step = 0;
};

template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::prepare_bouss_wall_heat(scalar_type time_step)
{
    if (!d_reacting_gas_model || !d_reacting_gas_model->options().bouss_reference ||
        !d_reacting_gas_model->options().bouss_sources->vapor ||
        d_reacting_gas_model->options().bouss_sources->vapor->walls.empty())
        return;
    using Cache = typename temperature_equation_type::boundary_cache_type;
    const auto& options = d_reacting_gas_model->options();
    const auto& walls = options.bouss_sources->vapor->walls;
    const auto& mesh = *d_solver->d_mesh;
    std::shared_ptr<BoussWallTrial> trial;
    std::shared_ptr<Cache> flux;
    std::string wall_flux_name;
    std::vector<int> face_present, global_face_present;
    const auto* turbulence = d_solver->find_turbulence_model();
    collective_detail::collective_local_validation(mesh, "Finite vapor wall owner storage",
        [&]
        {
            if (d_bouss_wall_trial || d_active_ale || !std::isfinite(time_step) || time_step <= 0)
                throw std::logic_error("Wall heat preparation needs a new fixed-grid physical interval.");
            wall_flux_name = "certifiedBoussWallHeatFlux";
            trial = std::make_shared<BoussWallTrial>();
            trial->original = d_solver->temperature_equation().boundary_heat_flux();
            if (!trial->original || trial->original->mesh.get() != &mesh)
                throw std::invalid_argument("Wall heat owner is null or belongs to another mesh.");
            flux = std::make_shared<Cache>(*trial->original);
            trial->conductivity = turbulence ? &turbulence->effective_thermal_conductivity()
                                             : &d_solver->stored_material_properties().thermal_conductivity;
            trial->boundary_conductivity =
                turbulence ? turbulence->effective_thermal_conductivity_boundary_cache() : nullptr;
            trial->epoch = mesh_geometry_epoch(mesh);
            trial->signature =
                Reacting::bouss_configuration_signature(*options.bouss_reference, *options.bouss_sources);
            trial->mechanism = options.reaction_mechanism;
            trial->interval_end = d_solver->d_time + time_step;
            trial->time_step = time_step;
            trial->cells.resize(mesh.num_owned_cells());
            for (auto& cell : trial->cells)
            {
                cell.producer = flux.get();
                cell.geometryEpoch = trial->epoch;
                cell.configurationSignature = trial->signature;
                cell.intervalEnd = trial->interval_end;
                cell.duration = time_step;
            }
            face_present.assign(walls.size(), 0);
            global_face_present.resize(walls.size());
        });
    // Inline construction introduces no extra rank-local heap allocation before
    // FieldStored's communicating constructor. Canonical face import also gives
    // ghost-only/empty owners the exact producer values, not a recomputed flux.
    std::optional<face_flux_field_type> wall_flux;
    wall_flux.emplace(d_solver->d_mesh, scalar_type{}, std::move(wall_flux_name));
    collective_detail::collective_local_validation(mesh, "Finite vapor actual wall heat owner",
        [&]
        {
            const auto& boundaries = d_solver->d_problem.boundary_conditions();
            for (const auto& [batch_id, batch] : mesh.boundary_batches())
            {
                const auto name = mesh.boundary_batch_name(batch_id);
                for (std::size_t wall = 0; wall < walls.size(); ++wall)
                {
                    if (walls[wall].patch != name)
                        continue;
                    auto& values = flux->value[batch_id];
                    values.resize(batch.face_lids.size());
                    const auto prescribed = trial->original->value.find(batch_id);
                    const bool explicit_flux = prescribed != trial->original->value.end();
                    const auto condition = boundaries.temperature.find(name);
                    if (explicit_flux && prescribed->second.size() != batch.face_lids.size())
                        throw std::invalid_argument("Wall heat owner has a stale local boundary shape.");
                    for (std::size_t slot = 0; slot < batch.face_lids.size(); ++slot)
                    {
                        const auto face = batch.face_lids[slot];
                        const auto owner = mesh.owner_cell(face);
                        if (!mesh.is_owned_cell(owner))
                            continue;
                        if (!mesh.is_geometry_exterior_face(face) || !wall_flux->is_owned_face(face))
                            throw std::invalid_argument("Wall vapor needs a physical, canonical owned boundary face.");
                        if (!explicit_flux &&
                            (boundaries.convection.contains(name) || condition == boundaries.temperature.end() ||
                                condition->second.type != BoundaryConditionType::Neumann))
                            throw std::invalid_argument(
                                "Finite wall vapor requires actual prescribed flux or Neumann "
                                "heat; Dirichlet/Robin/convection heat is not known before this solve.");
                        const auto owned_k = trial->conductivity->value(owner);
                        if (!std::isfinite(owned_k) || owned_k < 0)
                            throw std::invalid_argument("Wall vapor requires valid owned thermal conductivity.");
                        const auto k = FVM::boundary_coefficient<Pack>(
                            trial->boundary_conductivity, batch_id, slot, owned_k);
                        const auto outward = explicit_flux ? prescribed->second[slot] : -k * condition->second.value;
                        if (!std::isfinite(k) || k < 0 || !std::isfinite(outward) || (outward != 0 && k == 0) ||
                            outward > 0)
                            throw std::invalid_argument(
                                "Wall vapor needs valid conductivity and nonnegative inward heat.");
                        const auto inward = -outward;
                        const auto scale = std::max(std::abs(inward), std::abs(walls[wall].inwardHeatFlux));
                        if (std::abs(inward - walls[wall].inwardHeatFlux) >
                            64 * std::numeric_limits<scalar_type>::epsilon() * scale)
                            throw std::invalid_argument(
                                "Wall vapor heat mismatches the actual temperature boundary owner.");
                        if (d_solver->projected_face_fluxes().value(face) != 0)
                            throw std::invalid_argument("Wall phase change requires a closed zero-carrier-flux wall.");
                        wall_flux->set_owned_value(face, outward);
                        trial->faces.push_back({batch_id, slot, owner, k, owned_k});
                        face_present[wall] = 1;
                        const double energy = detail::binary64::product(
                            {static_cast<double>(inward), static_cast<double>(mesh.face_area(face)),
                                static_cast<double>(time_step)},
                            1., std::numeric_limits<double>::infinity());
                        trial->cells[static_cast<std::size_t>(owner)].packets.push_back(
                            {wall, static_cast<std::int64_t>(mesh.face_geometry_global_id(face)), energy});
                    }
                }
            }
        });
    wall_flux->sync_ghosts();
    collective_detail::collective_local_validation(mesh, "Finite vapor canonical wall heat snapshot",
        [&]
        {
            for (const auto& [batch_id, batch] : mesh.boundary_batches())
                if (std::ranges::find(walls, mesh.boundary_batch_name(batch_id),
                        &Reacting::BoussWallHeatBinding::patch) != walls.end())
                    for (std::size_t slot = 0; slot < batch.face_lids.size(); ++slot)
                        flux->value.at(batch_id)[slot] = wall_flux->local_value(batch.face_lids[slot]);
            trial->flux = flux;
        });
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, static_cast<int>(face_present.size()),
        face_present.data(), global_face_present.data());
    collective_detail::collective_local_validation(mesh, "Finite vapor wall patch ownership",
        [&]
        {
            for (const auto present : global_face_present)
                if (!present)
                    throw std::invalid_argument("A configured wall vapor patch has no physical boundary faces.");
        });
    d_solver->temperature_equation().set_boundary_heat_flux_snapshot(trial->flux);
    d_bouss_wall_trial = std::move(trial);
    d_reacting_gas_model->d_active_bouss_wall_heat = &d_bouss_wall_trial->cells;
}

template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::validate_bouss_wall_heat() const
{
    if (!d_bouss_wall_trial)
        return;
    const auto& trial = *d_bouss_wall_trial;
    const auto* turbulence = d_solver->find_turbulence_model();
    const auto* conductivity = turbulence ? &turbulence->effective_thermal_conductivity()
                                          : &d_solver->stored_material_properties().thermal_conductivity;
    const auto* boundary_k = turbulence ? turbulence->effective_thermal_conductivity_boundary_cache() : nullptr;
    collective_detail::collective_local_validation(*d_solver->d_mesh, "Finite wall immutable heat-owner receipt",
        [&]
        {
            if (trial.epoch != mesh_geometry_epoch(*d_solver->d_mesh) ||
                trial.flux.get() != d_solver->temperature_equation().boundary_heat_flux().get() ||
                conductivity != trial.conductivity || boundary_k != trial.boundary_conductivity ||
                trial.mechanism.get() != d_reacting_gas_model->options().reaction_mechanism.get() ||
                trial.interval_end != d_solver->d_time + trial.time_step ||
                trial.signature !=
                    Reacting::bouss_configuration_signature(*d_reacting_gas_model->options().bouss_reference,
                        *d_reacting_gas_model->options().bouss_sources))
                throw std::logic_error(
                    "Wall source heat owner, geometry, interval or configuration changed during the trial.");
            for (const auto& face : trial.faces)
            {
                const auto owned_k = conductivity->value(face.owner);
                if (owned_k != face.owned_conductivity ||
                    FVM::boundary_coefficient<Pack>(boundary_k, face.batch, face.slot, owned_k) != face.conductivity)
                    throw std::logic_error(
                        "Wall thermal conductivity changed after the admitted physical heat snapshot.");
            }
        });
}
template<TpetraTypePack Pack> void MultiphysicsSolverCoupler<Pack>::restore_bouss_wall_heat()
{
    if (!d_bouss_wall_trial)
        return;
    if (d_reacting_gas_model)
        d_reacting_gas_model->d_active_bouss_wall_heat = nullptr;
    d_solver->temperature_equation().set_boundary_heat_flux_snapshot(d_bouss_wall_trial->original);
    d_bouss_wall_trial.reset();
}

} // namespace SimpleFluid
