/** @file ReactingGasTransportScalar.tcc
 * @brief Single-column transport, inventory validation and residual repair.
 */

#include "solvers/ReactingGasTransportDriver.hh"

#include "FVM/TransportSystemFactory.hh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>

namespace SimpleFluid
{
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void ReactingGasTransportDriver<Pack, MeshType>::transport_scalar(const ScalarTransportRequest& request)
{
    const auto started = std::chrono::steady_clock::now();
    const auto elapsed = [](auto begin)
    { return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count(); };
    const auto& field = request.field;
    const auto time_step = request.time_step;
    const auto* ale = request.ale;
    const auto liquid_weighted = request.liquid_weighted;
    const bool diffuse = request.diffusivity != nullptr;
    using Role = typename model_type::ScalarTransportRole;
    const auto role = request.role;
    const bool share_population_matrix = role == Role::PopulationSpecies;
    const std::size_t operator_slot = role == Role::Liquid ? 0 : role == Role::Resolved ? 3 : 1;
    const std::size_t field_index = operator_slot == 1 ? 1 + std::size_t(share_population_matrix)
        : operator_slot + (operator_slot > 1 ? 1 : 0);
    auto& statistics = d_model.d_last_statistics;
    auto& work = statistics.transport_work.at(field_index);

    if (&request.escape_rate.mesh() != d_mesh.get())
        throw std::invalid_argument("Reacting escape rate is on the wrong mesh.");
    const auto slip_component = static_cast<int>(request.slip_axis);
    if (slip_component < static_cast<int>(Dimension::X) || slip_component > static_cast<int>(Dimension::Z))
        throw std::invalid_argument("Reacting bubble slip axis must be X, Y, or Z.");
    if (ale != nullptr)
    {
        ale->validate(*d_mesh, static_cast<real_t>(time_step));
    }

    auto& workspace = *d_transport_workspace;
    auto& transport_flux = workspace.flux;
    auto& old_values = workspace.old_values;
    auto& storage_weight = workspace.storage;
    auto& diffusion_weight = workspace.diffusion;
    auto& solution = workspace.solution;
    auto& system = workspace.systems.at(operator_slot);
    auto& symbolic_plan = workspace.symbolic_plans.at(operator_slot);
    auto& operator_ready = workspace.operator_ready.at(operator_slot);
    if (!share_population_matrix)
    {
        // The scalar reference deliberately assembles a fresh graph for each independent solve.
        system = {};
        symbolic_plan = {};
        operator_ready = false;
    }
    // A zero number column leaves no current operator for population species.
    const bool reuse_population_operator = share_population_matrix && operator_ready;
    const auto assembly_started = std::chrono::steady_clock::now();
    if (!reuse_population_operator)
    {
        d_model.prepare_scalar_transport(request, transport_flux, old_values, storage_weight, diffusion_weight);
        auto boundary_condition =
            [](int, size_t)
        {
            return BoundaryCondition{
                BoundaryConditionType::Neumann, 0.0};
        };
        auto boundary_value =
            [](int, size_t) -> scalar_type { return 0.0; };
        auto source =
            [](local_ordinal_type) -> scalar_type { return 0.0; };
        typename FVM::TransportSystemFactory<Pack, mesh_type>::WeightedScalarContext context{
            .cached_matrix = system.matrix, .geometry_cache = &d_model.d_transport_geometry_cache};
        {
            context.ale = ale;
            context.symbolic_plan = &symbolic_plan;
            context.cached_rhs = system.rhs;
        }
        try
        {
            system = FVM::TransportSystemFactory<Pack, mesh_type>::assemble(
                typename FVM::TransportSystemFactory<Pack, mesh_type>::WeightedScalarTerms{
                    .history = {old_values, time_step},
                    .face_fluxes = transport_flux,
                    // Storage and advection use the same frozen liquid fraction.
                    .coefficients = {storage_weight, storage_weight, diffusion_weight},
                    .sources = {.source = source}},
                typename FVM::TransportSystemFactory<Pack, mesh_type>::WeightedScalarBoundary{
                    .condition = boundary_condition, .value = boundary_value},
                typename FVM::TransportSystemFactory<Pack, mesh_type>::WeightedScalarOptions{
                    .correction = {FVM::NonOrthogonalTreatment::Hybrid, &old_values}},
                context);
        }
        catch (...)
        {
            system = {};
            symbolic_plan = {};
            operator_ready = false;
            d_transport_solver.notify_operator_values_changed();
            throw;
        }
        operator_ready = true;
        d_transport_solver.notify_operator_values_changed();
        ++work.assemblies;
    }
    else
    {
        // The immediately preceding number solve assembled this population's
        // frozen BE/upwind operator: unit storage/advection, zero diffusion,
        // homogeneous Neumann boundaries and no source. Only its RHS changes.
        // Preserve the assembly multiplication order and accepted-old ALE volume.
        if (liquid_weighted || diffuse || operator_slot == 0 || system.matrix.is_null())
            throw std::logic_error("Invalid reacting population operator reuse.");
        const auto values = field.owned_read_view();
        const auto rhs = system.rhs->getLocalViewHost(Tpetra::Access::OverwriteAll);
        for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
        {
            const auto volume = ale == nullptr
                ? static_cast<scalar_type>(d_mesh->cell_volume(static_cast<local_ordinal_type>(owned)))
                : static_cast<scalar_type>(ale->old_cell_volumes()[owned]);
            rhs(owned, 0) = volume / time_step * values(owned, 0);
        }
    }

    work.assembly_seconds += elapsed(assembly_started);
    const auto solve_started = std::chrono::steady_clock::now();
    // Keep the original zero initial guess. The shared matrix is numerically
    // refreshed each stage; only its adjacent number/moles solves share a factor.
    auto solve_options = d_transport_linear_options;
    solve_options.reuse_preconditioner = reuse_population_operator;
    const auto solve_statistics = d_transport_solver.solve_from_zero_with_statistics(
        system.matrix, *system.rhs, solution.owned_data(), solve_options);
    statistics.transport_linear.add(solve_statistics);
    ++work.solves;
    work.iterations += solve_statistics.iterations;
    work.solve_seconds += elapsed(solve_started);
    if (!solve_statistics.converged)
    {
        throw std::runtime_error(
            "Reacting weighted transport solve did not converge.");
    }

    // A configured RHS-relative linear tolerance can leave an inventory
    // defect larger than the transport ledger's existing 64-epsilon gate.
    // Check the physical balance before publishing fields or escape rates;
    // refine the same equation rather than rescaling its conserved inventory.
    const auto transport_balance = [&]
    {
        const auto evaluated = d_model.evaluate_transport_candidate(request, solution, transport_flux, storage_weight);
        if (evaluated.invalid)
        {
            const auto comm = d_mesh->owned_cell_map()->getComm();
            const auto first_invalid_row = evaluated.first_invalid_row;
            const int local_bad_rank =
                first_invalid_row < d_mesh->num_owned_cells() ? comm->getRank() : std::numeric_limits<int>::max();
            int first_bad_rank = std::numeric_limits<int>::max();
            Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, 1, &local_bad_rank, &first_bad_rank);
            // All ranks enter the same error fence, including empty owners.
            // Only the first bad owner formats its original row; peers reject.
            collective_detail::collective_local_validation(*d_mesh, "Reacting transport invalid candidate inventory",
                [&]
                {
                    if (comm->getRank() != first_bad_rank)
                        return;
                    const auto cell = static_cast<local_ordinal_type>(first_invalid_row);
                    const auto row_gid = system.matrix->getRowMap()->getGlobalElement(cell);
                    typename Pack::matrix_type::local_inds_host_view_type columns;
                    typename Pack::matrix_type::values_host_view_type coefficients;
                    system.matrix->getLocalRowView(cell, columns, coefficients);
                    scalar_type diagonal{}, off_min = std::numeric_limits<scalar_type>::infinity(),
                                            off_max = -std::numeric_limits<scalar_type>::infinity();
                    size_t off_count = 0, positive_off = 0, nonfinite_coefficients = 0;
                    for (size_t entry = 0; entry < columns.extent(0); ++entry)
                    {
                        const auto value = coefficients(entry);
                        nonfinite_coefficients += !std::isfinite(value);
                        if (system.matrix->getColMap()->getGlobalElement(columns(entry)) == row_gid)
                            diagonal += value;
                        else
                        {
                            ++off_count;
                            positive_off += value > 0;
                            off_min = std::min(off_min, value);
                            off_max = std::max(off_max, value);
                        }
                    }
                    if (off_count == 0)
                        off_min = off_max = 0;
                    std::string_view field_name = "unregistered";
                    for (const auto& [name, pointer] : d_model.output_fields())
                        if (pointer == &field)
                        {
                            field_name = name;
                            break;
                        }
                    auto geometry_gid = d_mesh->cell_global_id(cell);
                    if constexpr (requires { d_mesh->cell_geometry_global_id(cell); })
                        geometry_gid = d_mesh->cell_geometry_global_id(cell);
                    const auto raw = solution.owned_read_view()(first_invalid_row, 0);
                    const auto weight = storage_weight.owned_read_view()(first_invalid_row, 0);
                    std::ostringstream message;
                    message << std::setprecision(std::numeric_limits<scalar_type>::max_digits10)
                            << "Reacting transport produced an invalid candidate inventory: field=" << field_name
                            << " operator_slot=" << operator_slot << " work_lane=" << field_index
                            << " rank=" << first_bad_rank << " cell_lid=" << first_invalid_row
                            << " cell_gid=" << row_gid << " geometry_gid=" << geometry_gid
                            << " old=" << field.owned_read_view()(first_invalid_row, 0) << " raw_candidate=" << raw
                            << " published_candidate=" << (liquid_weighted ? raw * weight : raw)
                            << " storage=" << weight
                            << " rhs=" << system.rhs->getLocalViewHost(Tpetra::Access::ReadOnly)(first_invalid_row, 0)
                            << " diagonal=" << diagonal << " offdiag_min=" << off_min << " offdiag_max=" << off_max
                            << " positive_offdiagonals=" << positive_off
                            << " nonfinite_coefficients=" << nonfinite_coefficients
                            << " solver=" << to_string(solve_options.backend) << '/'
                            << to_string(solve_options.preconditioner) << " iterations=" << solve_statistics.iterations
                            << " rhs_norm=" << solve_statistics.rhs_norm
                            << " achieved_tolerance=" << solve_statistics.achieved_tolerance
                            << " requested_tolerance=" << solve_options.tolerance
                            << " converged=" << solve_statistics.converged;
                    throw std::runtime_error(message.str());
                });
            throw std::runtime_error("Reacting transport produced an invalid candidate inventory.");
        }
        return evaluated.balance;
    };
    auto balance = transport_balance();
    constexpr int maximum_inventory_refinements = 2;
    for (int refinement = 0;
         refinement < maximum_inventory_refinements && !balance.satisfied(); ++refinement)
    {
        const auto refinement_started = std::chrono::steady_clock::now();
        typename Pack::vector_type residual(system.rhs->getMap(), false);
        typename Pack::vector_type correction(solution.owned_data().getMap(), false);
        residual.update(scalar_type{1}, *system.rhs, scalar_type{});
        system.matrix->apply(solution.owned_data(), residual, Teuchos::NO_TRANS,
            scalar_type{-1}, scalar_type{1});
        auto refinement_options = solve_options;
        refinement_options.reuse_preconditioner = true;
        refinement_options.absolute_tolerance = scalar_type{};
        const auto refinement_statistics = d_transport_solver.solve_from_zero_with_statistics(
            system.matrix, residual, correction, refinement_options);
        statistics.transport_linear.add(refinement_statistics);
        ++work.solves;
        work.iterations += refinement_statistics.iterations;
        work.solve_seconds += elapsed(refinement_started);
        if (!refinement_statistics.converged)
            throw std::runtime_error("Reacting inventory residual correction did not converge.");
        solution.owned_data().update(scalar_type{1}, correction, scalar_type{1});
        balance = transport_balance();
    }
    if (!balance.satisfied())
    {
        std::ostringstream message;
        message << std::scientific << std::setprecision(std::numeric_limits<scalar_type>::max_digits10)
                << "Reacting transport inventory closure failed after residual correction: before="
                << balance.before << ", after=" << balance.after << ", outflow=" << balance.outflow
                << ", residual=" << balance.residual << ", roundoff=" << balance.tolerance << '.';
        throw std::runtime_error(message.str());
    }

    d_model.accept_transport_candidate(request, solution, transport_flux, storage_weight);
    work.total_seconds += elapsed(started);
}

} // namespace SimpleFluid
