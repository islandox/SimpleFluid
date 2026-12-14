/**
 * @file Output.tcc
 * @brief Accepted diagnostics, history, and serial and parallel solution output.
 */

#include "equations/SpeciesInventoryHistory.hh"
#include "solvers/MultiphysicsSolverCoupler.hh"

#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <cmath>
#include <exception>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <utility>

namespace SimpleFluid
{

namespace
{

/** @brief Return one diagnostic species inventory, treating absence as zero. */
[[nodiscard]] real_t free_surface_species_moles(const GasMolesBySpecies& values, std::string_view species)
{
    const auto iterator = values.find(std::string(species));
    return iterator == values.end() ? real_t{} : iterator->second;
}

} // namespace

/** @brief Return the accepted free-surface diagnostics. */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::free_surface_diagnostics() const -> free_surface_diagnostics_type
{
    if (!d_free_surface_model)
    {
        throw std::logic_error("BoussinesqSolver has no configured free-surface model.");
    }
    return d_free_surface_model->diagnostics();
}

/** @brief Return mutable liquid-mass state. */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::liquid_mass_inventory() -> liquid_mass_inventory_type&
{
    if (!d_liquid_mass_inventory)
    {
        throw std::logic_error("BoussinesqSolver has no configured liquid-mass inventory.");
    }
    return *d_liquid_mass_inventory;
}

/** @brief Return immutable liquid-mass state. */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::liquid_mass_inventory() const -> const liquid_mass_inventory_type&
{
    if (!d_liquid_mass_inventory)
    {
        throw std::logic_error("BoussinesqSolver has no configured liquid-mass inventory.");
    }
    return *d_liquid_mass_inventory;
}

/** @brief Find mutable liquid-mass state. */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::find_liquid_mass_inventory() noexcept -> liquid_mass_inventory_type*
{
    return d_liquid_mass_inventory.get();
}

/** @brief Find immutable liquid-mass state. */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::find_liquid_mass_inventory() const noexcept -> const liquid_mass_inventory_type*
{
    return d_liquid_mass_inventory.get();
}

/** @brief Return the pure-liquid density field. */
template<TpetraTypePack Pack> auto MultiphysicsSolverCoupler<Pack>::rho_liquid() const -> const field_type&
{
    return liquid_mass_inventory().rhoLiquid();
}

/** @brief Return the replicated clear-level field. */
template<TpetraTypePack Pack> auto MultiphysicsSolverCoupler<Pack>::clear_level() const -> const field_type&
{
    if (!d_clear_level)
    {
        throw std::logic_error("BoussinesqSolver has no configured clear-level field.");
    }
    return *d_clear_level;
}

/** @brief Return the replicated pool-level field. */
template<TpetraTypePack Pack> auto MultiphysicsSolverCoupler<Pack>::pool_level() const -> const field_type&
{
    if (!d_pool_level)
    {
        throw std::logic_error("BoussinesqSolver has no configured pool-level field.");
    }
    return *d_pool_level;
}

/** @brief Return the replicated absolute headspace-pressure field. */
template<TpetraTypePack Pack> auto MultiphysicsSolverCoupler<Pack>::headspace_pressure() const -> const field_type&
{
    if (!d_headspace_pressure)
    {
        throw std::logic_error("BoussinesqSolver has no configured headspace-pressure field.");
    }
    return *d_headspace_pressure;
}

/** @brief Return the approximate cell-centre pool indicator. */
template<TpetraTypePack Pack> auto MultiphysicsSolverCoupler<Pack>::pool_occupancy() const -> const field_type&
{
    if (!d_pool_occupancy)
    {
        throw std::logic_error("BoussinesqSolver has no configured pool-occupancy field.");
    }
    return *d_pool_occupancy;
}

/** @brief Return the signed cell-centre occupancy-volume error. */
template<TpetraTypePack Pack> auto MultiphysicsSolverCoupler<Pack>::pool_occupancy_volume_error() const -> scalar_type
{
    if (!d_pool_occupancy)
    {
        throw std::logic_error("BoussinesqSolver has no configured pool-occupancy field.");
    }
    return d_pool_occupancy_volume_error;
}

/** @brief Return the accepted carrier flux relative to the moving mesh. */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::mesh_relative_face_fluxes() const -> const face_flux_field_type&
{
    if (!d_mesh_relative_face_flux)
    {
        throw std::logic_error("BoussinesqSolver has no configured planar-ALE relative-flux field.");
    }
    return *d_mesh_relative_face_flux;
}

/** @brief Return immutable accepted free-surface history. */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::free_surface_history() const noexcept
    -> const std::vector<FreeSurfaceHistoryRecord>&
{
    return d_free_surface_history;
}

/** @brief Write accepted free-surface history on mesh rank zero. */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::write_free_surface_history_csv(const std::string& filename) const
{
    if (d_solver->d_mesh->owned_cell_map()->getComm()->getRank() != 0)
    {
        return;
    }
    std::ofstream output(filename, std::ios::out | std::ios::trunc);
    if (!output)
    {
        throw std::runtime_error("Could not create free-surface history CSV file '" + filename + "'.");
    }
    if (species_surface_enabled())
    {
        const auto quote = [](std::string value)
        {
            std::string result = "\"";
            for (const auto character : value)
            {
                if (character == '"')
                    result += '"';
                result += character;
            }
            return result + "\"";
        };
        output << "time_s,time_step_s,schema_fingerprint,event_revision,publication_nonce,species_id,species_name,"
                  "gas_subset_generated_mol,gas_subset_consumed_mol,gas_subset_net_source_mol,dissolved_mol,submerged_"
                  "mol,headspace_mol,vented_mol,"
                  "escaped_this_step_mol,other_sink_mol,closure_mol,liquid_mass_kg,liquid_volume_m3,pool_volume_m3,"
                  "headspace_pressure_pa,headspace_temperature_k,headspace_thermal_contract";
        for (const auto& population : d_reacting_gas_model->options().population_ids)
            output << ',' << quote("population_moles:" + population);
        output << '\n';
        output << std::setprecision(std::numeric_limits<real_t>::max_digits10);
        const auto& catalog = d_reacting_gas_model->options().reaction_mechanism->catalog();
        for (const auto& record : d_free_surface_history)
        {
            if (!record.catalogued_species || record.species_event.schema_fingerprint != catalog.fingerprint())
                throw std::logic_error("History record belongs to a foreign chemical schema.");
            const auto& surface = record.free_surface;
            for (const auto& species : catalog.species())
            {
                const auto value = [&](const GasMolesBySpecies& amounts)
                { return free_surface_species_moles(amounts, species.name); };
                if (!surface.net_source_gas_moles)
                    throw std::logic_error("Typed history lacks its authoritative signed source report.");
                output << surface.time << ',' << surface.time_step << ',' << record.species_event.schema_fingerprint
                       << ',' << record.species_event.revision << ',' << record.species_event.publication_nonce << ','
                       << species.id << ',' << quote(species.name) << ',' << value(surface.generated_gas_moles) << ','
                       << value(surface.consumed_gas_moles) << ',' << value(*surface.net_source_gas_moles) << ','
                       << value(surface.dissolved_gas_moles) << ',' << value(surface.submerged_gas_moles) << ','
                       << value(surface.headspace_gas_moles) << ',' << value(surface.vented_gas_moles) << ','
                       << value(surface.escaped_gas_moles_this_step) << ',' << value(surface.other_sink_gas_moles)
                       << ',' << value(surface.gas_closure_by_species) << ',' << record.liquid_mass.total_mass << ','
                       << surface.liquid_volume << ',' << surface.pool_volume << ',' << surface.headspace.pressure
                       << ',' << surface.headspace.temperature << ",prescribed_temperature_pressure_only";
                for (const auto& population : d_reacting_gas_model->options().population_ids)
                {
                    const auto found = surface.submerged_population_gas_moles.find(population);
                    output << ','
                           << (found == surface.submerged_population_gas_moles.end() ? real_t{} : value(found->second));
                }
                output << '\n';
            }
        }
        return;
    }
    const bool include_planar_ale = d_free_surface_options.mode == FreeSurfaceMode::PlanarALE;
    output << "time_s,time_step_s,liquid_mass_kg,cumulative_evaporated_mass_kg,"
              "cumulative_condensed_mass_kg,dryout_mass_deficit_kg,liquid_mass_residual_kg,"
              "liquid_mass_residual_normalized,liquid_step_mass_residual_kg,"
              "liquid_step_mass_residual_normalized,liquid_volume_m3,submerged_bubble_volume_m3,pool_volume_m3,"
              "clear_level_m,pool_level_m,clear_level_rate_m_per_s,pool_level_rate_m_per_s,"
              "surface_area_m2,headspace_volume_m3,headspace_pressure_pa,headspace_temperature_k,"
              "headspace_total_moles,overflow_volume_m3,dryout_volume_deficit_m3,"
              "configured_level_underflow_m,configured_level_overflow_m,occupancy_volume_error_m3,"
              "volume_closure_residual_m3,volume_closure_residual_normalized,nonlinear_iterations,"
              "nonlinear_residual_pa,"
              "gas_closure_mol,gas_closure_normalized,"
              "boiling_requested_mass_kg,"
              "boiling_accepted_mass_kg,boiling_rejected_mass_kg,boiling_condensed_mass_kg,"
              "boiling_submerged_steam_mass_kg,boiling_submerged_steam_volume_m3,"
              "boiling_condensation_latent_energy_release_j,boiling_mass_residual_kg,"
              "boiling_void_residual_m3,boiling_latent_energy_residual_j";
    if (include_planar_ale)
    {
        output << ",ale_old_geometry_epoch,ale_new_geometry_epoch,ale_old_mesh_volume_m3,"
                  "ale_new_mesh_volume_m3,ale_mesh_pool_mismatch_m3,ale_gcl_max_m3_per_s,"
                  "ale_gcl_max_normalized,ale_outer_correctors,ale_level_residual_m,"
                  "ale_pressure_residual_pa,ale_material_state_residual,"
                  "ale_gas_state_residual,ale_material_source_m3_per_s,"
                  "ale_carrier_transport_m3_per_s,ale_bubble_slip_divergence_m3_per_s,"
                  "ale_bubble_escape_m3_per_s,ale_source_pool_closure_m3_per_s,"
                  "ale_continuity_l2_m3_per_s,ale_continuity_max_m3_per_s,"
                  "ale_continuity_normalized,ale_liquid_mass_residual_kg,"
                  "ale_gas_inventory_residual_mol,ale_energy_residual_j,"
                  "ale_energy_residual_normalized,ale_rejected_transactions,ale_mesh_volume_correction_m3_per_s";
    }
    output << '\n';
    output << std::setprecision(std::numeric_limits<scalar_type>::max_digits10);
    for (const auto& record : d_free_surface_history)
    {
        const auto& surface = record.free_surface;
        const auto& liquid = record.liquid_mass;
        const auto boiling = record.boiling.value_or(boiling_diagnostics_type{});
        output << surface.time << ',' << surface.time_step << ',' << liquid.total_mass << ','
               << liquid.cumulative_evaporated_mass << ',' << liquid.cumulative_condensed_mass << ','
               << liquid.dryout_mass_deficit << ',' << liquid.mass_balance_residual << ','
               << liquid.normalized_mass_balance_residual << ',' << liquid.step_mass_balance_residual << ','
               << liquid.normalized_step_mass_balance_residual << ',' << surface.liquid_volume << ','
               << surface.submerged_bubble_volume << ',' << surface.pool_volume << ',' << surface.clear_level << ','
               << surface.pool_level << ',' << surface.clear_level_rate << ',' << surface.pool_level_rate << ','
               << surface.surface_area << ',' << surface.headspace.volume << ',' << surface.headspace.pressure << ','
               << surface.headspace.temperature << ',' << surface.headspace.total_moles << ','
               << surface.overflow_volume << ',' << surface.dryout_deficit << ',' << surface.configured_level_underflow
               << ',' << surface.configured_level_overflow << ',' << record.pool_occupancy_volume_error << ','
               << surface.volume_closure_residual << ',' << surface.normalized_volume_closure_residual << ','
               << surface.nonlinear_iterations << ',' << surface.nonlinear_residual << ','
               << surface.gas_closure_residual << ',' << surface.normalized_gas_closure_residual << ','
               << boiling.requested_evaporation_mass << ',' << boiling.accepted_evaporation_mass << ','
               << boiling.rejected_vapor_mass << ',' << boiling.condensed_liquid_mass << ','
               << boiling.submerged_steam_mass << ',' << boiling.submerged_steam_volume << ','
               << boiling.condensation_latent_energy_release << ',' << boiling.mass_balance_residual << ','
               << boiling.void_balance_residual << ',' << boiling.latent_energy_balance_residual;
        if (include_planar_ale)
        {
            const auto ale = record.planar_ale.value_or(PlanarALEStepDiagnostics{});
            output << ',' << ale.old_geometry_epoch << ',' << ale.new_geometry_epoch << ',' << ale.old_mesh_volume
                   << ',' << ale.new_mesh_volume << ',' << ale.mesh_vessel_mismatch << ',' << ale.maximum_gcl_residual
                   << ',' << ale.maximum_normalized_gcl_residual << ',' << ale.outer_correctors << ','
                   << ale.level_residual << ',' << ale.pressure_residual << ',' << ale.material_state_residual << ','
                   << ale.gas_state_residual << ',' << ale.volume_source.global_material_source << ','
                   << ale.volume_source.global_carrier_transport << ','
                   << ale.volume_source.global_bubble_slip_divergence << ','
                   << ale.volume_source.bubble_escape_volume_rate << ','
                   << ale.volume_source.source_pool_closure_residual << ',' << ale.continuity.l2 << ','
                   << ale.continuity.maximum << ',' << ale.continuity.normalized_l2 << ',' << ale.liquid_mass_residual
                   << ',' << ale.gas_inventory_residual << ',' << ale.energy_residual << ','
                   << ale.normalized_energy_residual << ',' << ale.rejected_transactions << ','
                   << ale.volume_source.global_mesh_volume_correction;
        }
        output << '\n';
    }
    if (!output)
    {
        throw std::runtime_error("Could not write free-surface history CSV file '" + filename + "'.");
    }
}

template<TpetraTypePack Pack>
ALEConvergenceStatistics MultiphysicsSolverCoupler<Pack>::ale_convergence_statistics() const noexcept
{
    return d_ale_convergence_statistics;
}

template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::set_ale_convergence_observer(ALEConvergenceObserver observer)
{
    d_ale_convergence_observer = std::move(observer);
}

/** @brief Compute the accepted transport Courant diagnostic without a reverse solver callback. */
template<TpetraTypePack Pack> auto MultiphysicsSolverCoupler<Pack>::maximum_courant_number() const -> scalar_type
{
    if (!planar_ale_enabled() || !d_mesh_relative_face_flux)
        return d_solver->maximum_courant_number();
    scalar_type local{};
    for (size_t owned = 0; owned < d_solver->d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<local_ordinal_type>(owned);
        scalar_type sum{};
        for (const auto face : d_solver->d_mesh->faces(cell))
            sum += std::abs(d_mesh_relative_face_flux->local_value(face));
        local = std::max(local, scalar_type{0.5} * d_solver->time_step() * sum /
                                    static_cast<scalar_type>(d_solver->d_mesh->cell_volume(cell)));
    }
    scalar_type global{};
    Teuchos::reduceAll(*d_solver->d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local, &global);
    return global;
}

/** @brief Append configured source, gas, void, and surface fields. */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::append_solution_fields(
    VTUWriter& writer, const SolutionOutputOptions& output_options) const
{
    if (output_options.include_sources)
    {
        for (const auto& [name, source] : d_solver->stored_temperature_sources().entries())
        {
            writer.add_scalar_cell_data(name, d_solver->collect_scalar_field(source->field()));
        }
        if (d_reacting_gas_model)
        {
            writer.add_scalar_cell_data(
                "S_alpha_reaction", d_solver->collect_scalar_field(d_reacting_gas_model->source_alpha_reaction()));
        }
        if (d_boiling_source_model)
        {
            for (const auto& [name, field] : d_boiling_source_model->output_fields())
            {
                writer.add_scalar_cell_data(name, d_solver->collect_scalar_field(*field));
            }
        }
        if (d_scalar_void_fraction_model)
        {
            writer.add_scalar_cell_data(
                "S_alpha_total", d_solver->collect_scalar_field(d_scalar_void_fraction_model->source_alpha_total()));
        }
    }
    if (output_options.include_reacting_gas_fields && d_scalar_void_fraction_model)
    {
        writer.add_scalar_cell_data("alpha_g", d_solver->collect_scalar_field(d_scalar_void_fraction_model->alpha_g()));
        writer.add_scalar_cell_data("alpha_l", d_solver->collect_scalar_field(d_scalar_void_fraction_model->alpha_l()));
        if (!output_options.include_sources)
        {
            writer.add_scalar_cell_data(
                "S_alpha_total", d_solver->collect_scalar_field(d_scalar_void_fraction_model->source_alpha_total()));
        }
    }
    if (output_options.include_reacting_gas_fields && d_reacting_gas_model)
    {
        for (const auto& [name, field] : d_reacting_gas_model->output_fields())
        {
            if (name == "S_alpha_reaction")
                continue;
            if (d_scalar_void_fraction_model && (name == "alpha_g" || name == "alpha_l"))
            {
                continue;
            }
            writer.add_scalar_cell_data(name, d_solver->collect_scalar_field(*field));
        }
    }
    if (output_options.include_free_surface_fields && d_free_surface_model && d_free_surface_model->initialized())
    {
        writer.add_scalar_cell_data("rhoLiquid", d_solver->collect_scalar_field(rho_liquid()));
        if (d_liquid_mass_inventory->mode() == LiquidVolumeMode::CellMassInventory)
        {
            writer.add_scalar_cell_data(
                "liquidMassInventory", d_solver->collect_scalar_field(d_liquid_mass_inventory->cellMassInventory()));
        }
        writer.add_scalar_cell_data("clearLevel", d_solver->collect_scalar_field(clear_level()));
        writer.add_scalar_cell_data("poolLevel", d_solver->collect_scalar_field(pool_level()));
        writer.add_scalar_cell_data("headspacePressure", d_solver->collect_scalar_field(headspace_pressure()));
        writer.add_scalar_cell_data("poolOccupancy", d_solver->collect_scalar_field(pool_occupancy()));
        if (d_free_surface_options.mode == FreeSurfaceMode::PlanarALE && d_volume_continuity_model &&
            d_mesh_volume_rate && d_continuity_residual)
        {
            writer.add_scalar_cell_data("meshVolumeRate", d_solver->collect_scalar_field(*d_mesh_volume_rate));
            writer.add_scalar_cell_data(
                "volumeSourceRate", d_solver->collect_scalar_field(d_volume_continuity_model->material_source_field()));
            writer.add_scalar_cell_data("bubbleSlipVolumeRate",
                d_solver->collect_scalar_field(d_volume_continuity_model->slip_contribution_field()));
            writer.add_scalar_cell_data("continuityTarget",
                d_solver->collect_scalar_field(d_volume_continuity_model->continuity_target_field()));
            writer.add_scalar_cell_data("continuityResidual", d_solver->collect_scalar_field(*d_continuity_residual));
        }
    }
}

/** @brief Compose model output around the referenced solver's primary/material fields. */
template<TpetraTypePack Pack>
auto MultiphysicsSolverCoupler<Pack>::solution_writer(const SolutionOutputOptions& options) const -> VTUWriter
{
    auto core_options = options;
    core_options.include_sources = false;
    auto writer = d_solver->solution_writer(
        core_options, d_material_feedback_model ? &d_material_feedback_model->output_fields() : nullptr);
    append_solution_fields(writer, options);
    return writer;
}

/**
 * @brief Write the current solution fields to a VTU file.
 *
 * Converts the internal mesh and cell fields (temperature, pressure, velocity)
 * into VTU format and writes to the specified path.
 *
 * @tparam Pack Tpetra type pack.
 * @param filename Output .vtu file path.
 */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::write_solution_vtu(const std::string& filename) const
{
    write_solution_vtu(filename, {});
}

/** @brief Write selected solution fields to one VTU piece. */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::write_solution_vtu(
    const std::string& filename, const SolutionOutputOptions& output_options) const
{
    solution_writer(output_options).write(filename, VTUWriter::Encoding::AppendedBinary);
}

/**
 * @brief Write collision-free rank pieces and a rank-zero PVTU index.
 *
 * Every rank writes only its owned cells. Collective status reductions ensure
 * rank zero publishes the index only after every piece is complete and make
 * piece or index failures rank coherent.
 */
template<TpetraTypePack Pack>
void MultiphysicsSolverCoupler<Pack>::write_parallel_solution_vtu(
    const std::string& filename, const SolutionOutputOptions& output_options) const
{
    const auto communicator = d_solver->d_mesh->owned_cell_map()->getComm();
    const auto rank = communicator->getRank();
    const auto rank_count = communicator->getSize();
    if (rank_count > 1)
    {
        const auto option_mask = static_cast<int>(output_options.include_sources) |
                                 (static_cast<int>(output_options.include_material_properties) << 1) |
                                 (static_cast<int>(output_options.include_reacting_gas_fields) << 2) |
                                 (static_cast<int>(output_options.include_turbulence_fields) << 4) |
                                 (static_cast<int>(output_options.include_free_surface_fields) << 5);
        std::array<long long, 2> root_arguments{rank == 0 ? static_cast<long long>(filename.size()) : 0LL,
            rank == 0 ? static_cast<long long>(option_mask) : 0LL};
        Teuchos::broadcast(*communicator, 0, static_cast<int>(root_arguments.size()), root_arguments.data());
        if (root_arguments[0] < 0 || root_arguments[0] > std::numeric_limits<int>::max())
        {
            throw std::invalid_argument("Parallel VTU filename is too long for MPI broadcast.");
        }

        std::string root_filename(static_cast<size_t>(root_arguments[0]), '\0');
        if (rank == 0)
        {
            root_filename = filename;
        }
        if (!root_filename.empty())
        {
            Teuchos::broadcast(*communicator, 0, static_cast<int>(root_filename.size()), root_filename.data());
        }

        const int local_arguments_mismatch =
            (filename != root_filename || option_mask != static_cast<int>(root_arguments[1])) ? 1 : 0;
        int any_arguments_mismatch = 0;
        Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_arguments_mismatch, &any_arguments_mismatch);
        if (any_arguments_mismatch != 0)
        {
            throw std::invalid_argument("Parallel VTU filename and output options must agree on "
                                        "every rank.");
        }
    }
    const auto piece_filename = VTUWriter::rank_piece_filename(filename, rank, rank_count);
    if (rank_count <= 1)
    {
        solution_writer(output_options).write(piece_filename, VTUWriter::Encoding::AppendedBinary);
        return;
    }

    std::optional<VTUWriter> writer;
    std::string local_schema_key;
    std::exception_ptr preparation_error;
    try
    {
        writer.emplace(solution_writer(output_options));
        local_schema_key = writer->cell_data_schema_key();
    }
    catch (...)
    {
        preparation_error = std::current_exception();
    }
    const int local_preparation_failed = preparation_error ? 1 : 0;
    int any_preparation_failed = 0;
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_preparation_failed, &any_preparation_failed);
    if (any_preparation_failed != 0)
    {
        if (preparation_error)
        {
            std::rethrow_exception(preparation_error);
        }
        throw std::runtime_error("VTU output preparation failed on another MPI rank.");
    }

    const int local_schema_size_is_valid =
        local_schema_key.size() <= static_cast<size_t>(std::numeric_limits<int>::max()) ? 1 : 0;
    int global_schema_size_is_valid = 0;
    Teuchos::reduceAll(
        *communicator, Teuchos::REDUCE_MIN, 1, &local_schema_size_is_valid, &global_schema_size_is_valid);
    if (global_schema_size_is_valid == 0)
    {
        throw std::invalid_argument("Parallel VTU CellData schema is too large for MPI "
                                    "broadcast.");
    }

    int root_schema_size = rank == 0 ? static_cast<int>(local_schema_key.size()) : 0;
    Teuchos::broadcast(*communicator, 0, 1, &root_schema_size);
    std::string root_schema_key(static_cast<size_t>(root_schema_size), '\0');
    if (rank == 0)
    {
        root_schema_key = local_schema_key;
    }
    if (!root_schema_key.empty())
    {
        Teuchos::broadcast(*communicator, 0, root_schema_size, root_schema_key.data());
    }
    const int local_schema_mismatch = local_schema_key == root_schema_key ? 0 : 1;
    int any_schema_mismatch = 0;
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_schema_mismatch, &any_schema_mismatch);
    if (any_schema_mismatch != 0)
    {
        throw std::invalid_argument("Parallel VTU CellData names, types, and component counts "
                                    "must agree on every rank.");
    }

    std::exception_ptr piece_error;
    try
    {
        writer->write(piece_filename, VTUWriter::Encoding::AppendedBinary);
    }
    catch (...)
    {
        piece_error = std::current_exception();
    }
    const int local_piece_failed = piece_error ? 1 : 0;
    int any_piece_failed = 0;
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_piece_failed, &any_piece_failed);
    if (any_piece_failed != 0)
    {
        if (piece_error)
        {
            std::rethrow_exception(piece_error);
        }
        throw std::runtime_error("A VTU piece failed to write on another MPI rank.");
    }

    std::exception_ptr index_error;
    if (rank == 0)
    {
        try
        {
            std::vector<std::string> piece_filenames;
            piece_filenames.reserve(static_cast<size_t>(rank_count));
            for (int piece_rank = 0; piece_rank < rank_count; ++piece_rank)
            {
                piece_filenames.push_back(VTUWriter::rank_piece_filename(filename, piece_rank, rank_count));
            }
            writer->write_parallel_index(VTUWriter::parallel_index_filename(filename), piece_filenames);
        }
        catch (...)
        {
            index_error = std::current_exception();
        }
    }
    int local_index_failed = index_error ? 1 : 0;
    int any_index_failed = 0;
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_index_failed, &any_index_failed);
    if (any_index_failed != 0)
    {
        if (index_error)
        {
            std::rethrow_exception(index_error);
        }
        throw std::runtime_error("The PVTU index failed to write on another MPI rank.");
    }
}

} // namespace SimpleFluid
