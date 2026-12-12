/**
 * @file BlockAssembly.tcc
 * @brief Coupled momentum and continuity block assembly.
 */

#include "solvers/CoupledPressureVelocitySolver.hh"

#include "FVM/FaceFlux.hh"
#include "FVM/NumericAssemblyLease.hh"
#include "FVM/TransportSystem.hh"
#include "equations/TimeStepperOptions.hh"
#include "solvers/details/coupled/PressureGradientStencils.hh"
#include "solvers/details/coupled/SchurAssembly.hh"

#include <Teuchos_Array.hpp>
#include <Teuchos_CommHelpers.hpp>
#include <TpetraExt_MatrixMatrix.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace SimpleFluid
{

/** @brief Per-assembly handles and scratch. The solver owns the persistent caches. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
struct CoupledPressureVelocitySolver<Pack, MeshType>::BlockAssembly
{
    const CoupledPressureVelocitySolver& solver;
    const momentum_system_type& momentum;
    const TimeStepperOptions& time_options;
    const BoundaryConditionMap& pressure_boundaries;
    const std::vector<std::optional<scalar_type>>& fixed_boundary_fluxes;
    const scalar_type reference_density;
    const bool enforce_global_compatibility;
    const bool reuse_assembly_graph;

    const mesh_type& mesh = *solver.d_mesh;
    const bool assembled_backend = time_options.coupled_operator_backend == CoupledOperatorBackend::Assembled;
    bool reuse_static_geometry = false;
    bool reuse_geometry_blocks = false;
    detail::PreparedCoupledMatrix<Pack> prepared_coupled{};
    std::array<detail::PreparedCoupledMatrix<Pack>, 3> prepared_gradient{};
    std::array<detail::PreparedCoupledMatrix<Pack>, 3> prepared_divergence{};
    std::array<detail::PreparedCoupledMatrix<Pack>, 3> prepared_projected{};
    detail::PreparedCoupledMatrix<Pack> prepared_pressure_stabilization{};
    Teuchos::RCP<vector_type> coupled_rhs{};
    std::optional<global_ordinal_type> pressure_gauge_gid{};
    std::vector<scalar_type> continuity_rhs_values{};
    scalar_type local_prescribed_boundary_flux{};
    scalar_type local_continuity_target{};

    void agree_geometry_reuse()
    {
        const auto& geometry = solver.d_static_geometry;
        const bool local_reuse_static = solver.d_rebuild_policy == CoupledRebuildPolicy::OnOperatorGraphChange &&
                                        !geometry.empty() && geometry.reference_density == reference_density &&
                                        geometry.gradient_scheme == time_options.pressure_gradient_scheme &&
                                        same_pressure_boundaries(geometry.pressure_boundaries, pressure_boundaries);
        // These blocks contain only geometry, boundary categories, pressure-gradient
        // reconstruction and dt. Momentum and live velocity affect the RHS/Schur,
        // never G, D or C. Be conservative about pressure values and fixed fluxes.
        const bool local_reuse_blocks = reuse_assembly_graph && local_reuse_static &&
                                        solver.d_geometry_block_time_step == time_options.time_step &&
                                        solver.d_geometry_block_linear_weights == enforce_global_compatibility &&
                                        solver.d_geometry_block_fixed_fluxes == fixed_boundary_fluxes;
        // Both paths call fillComplete. A patch change visible on only one
        // rank must send every rank through the same rebuilds.
        const int local[] = {local_reuse_static, local_reuse_blocks};
        int global[2]{};
        Teuchos::reduceAll(*solver.d_coupled_map->getComm(), Teuchos::REDUCE_MIN, 2, local, global);
        reuse_static_geometry = global[0] != 0;
        reuse_geometry_blocks = global[1] != 0;
        if (reuse_geometry_blocks)
            ++solver.d_cache_statistics.geometry_block_reuses;
    }

    void prepare_blocks()
    {
        if (assembled_backend)
        {
            prepared_coupled = detail::prepare_coupled_matrix<Pack>(solver.d_coupled_map, Teuchos::null,
                reuse_assembly_graph ? solver.d_cached_system.matrix : Teuchos::null, 128);
            if (!prepared_coupled.reused)
                ++solver.d_cache_statistics.coupled_matrix_builds;
        }
        coupled_rhs = Teuchos::rcp(new vector_type(solver.d_coupled_map, true));
        coupled_rhs->putScalar(scalar_type{});

        for (size_t component = 0; component < 3; ++component)
        {
            if (reuse_geometry_blocks)
            {
                prepared_gradient[component] = {solver.d_cached_system.gradient[component], true};
                prepared_divergence[component] = {solver.d_cached_system.divergence[component], true};
            }
            else
            {
                prepared_gradient[component] =
                    detail::prepare_coupled_matrix<Pack>(mesh.owned_cell_map(), mesh.overlap_cell_map(),
                        reuse_assembly_graph ? solver.d_cached_system.gradient[component] : Teuchos::null, 16);
                prepared_divergence[component] =
                    detail::prepare_coupled_matrix<Pack>(mesh.owned_cell_map(), mesh.overlap_cell_map(),
                        reuse_assembly_graph ? solver.d_cached_system.divergence[component] : Teuchos::null, 16);
            }
            prepared_projected[component] =
                reuse_geometry_blocks
                    ? detail::PreparedCoupledMatrix<Pack>{solver.d_projected_gradient_interpolation[component], true}
                    : detail::prepare_coupled_matrix<Pack>(
                          mesh.owned_cell_map(), mesh.overlap_cell_map(), Teuchos::null, 16);
            solver.d_projected_gradient_interpolation[component] = prepared_projected[component].matrix;
        }
        prepared_pressure_stabilization =
            reuse_geometry_blocks
                ? detail::PreparedCoupledMatrix<Pack>{solver.d_cached_system.pressure_stabilization, true}
                : detail::prepare_coupled_matrix<Pack>(mesh.owned_cell_map(), Teuchos::null,
                      reuse_assembly_graph ? solver.d_cached_system.pressure_stabilization : Teuchos::null, 32);
    }

    void prepare_pressure_gradients()
    {
        if (reuse_static_geometry)
        {
            ++solver.d_cache_statistics.static_geometry_reuses;
            return;
        }
        ++solver.d_cache_statistics.static_geometry_builds;
        StaticGeometryCache rebuilt;
        rebuilt.pressure_boundaries = pressure_boundaries;
        rebuilt.reference_density = reference_density;
        rebuilt.gradient_scheme = time_options.pressure_gradient_scheme;
        rebuilt.stencils =
            time_options.pressure_gradient_scheme == FVM::CellGradientScheme::GaussLinear
                ? detail::gauss_pressure_gradient_stencils<Pack>(mesh, pressure_boundaries, reference_density)
                : detail::pressure_gradient_stencils<Pack>(mesh, pressure_boundaries, reference_density);
        for (size_t component = 0; component < 3; ++component)
        {
            rebuilt.gradient_operators[component] =
                Teuchos::rcp(new matrix_type(mesh.owned_cell_map(), mesh.overlap_cell_map(), 16));
            rebuilt.gradient_constants[component] = Teuchos::rcp(new vector_type(mesh.owned_cell_map(), true));
        }
        for (size_t owned = 0; owned < mesh.num_owned_cells(); ++owned)
        {
            const auto cell_lid = static_cast<local_ordinal_type>(owned);
            const auto& stencil = rebuilt.stencils[owned];
            for (size_t component = 0; component < 3; ++component)
            {
                Teuchos::Array<local_ordinal_type> columns;
                Teuchos::Array<scalar_type> values;
                columns.reserve(stencil.entries.size());
                values.reserve(stencil.entries.size());
                for (const auto& entry : stencil.entries)
                {
                    columns.push_back(entry.cell_lid);
                    values.push_back(entry.coefficient.component(component));
                }
                rebuilt.gradient_operators[component]->insertLocalValues(cell_lid, columns(), values());
                rebuilt.gradient_constants[component]->replaceLocalValue(
                    cell_lid, stencil.constant.component(component));
            }
        }
        for (auto& pressure_gradient_operator : rebuilt.gradient_operators)
        {
            pressure_gradient_operator->fillComplete();
        }
        solver.d_static_geometry = std::move(rebuilt);
    }

    void select_pressure_gauge()
    {
        // Only an adjustable pressure outlet fixes the pressure level.
        // A prescribed outlet flux leaves the global correction gauge in place.
        int local_has_dirichlet_pressure = 0;
        for (const auto& [batch_id, boundary_batch] : mesh.boundary_batches())
        {
            const auto& batch_name = mesh.boundary_batch_name(batch_id);
            if (std::binary_search(
                    solver.d_fixed_boundary_flux_names.begin(), solver.d_fixed_boundary_flux_names.end(), batch_name))
            {
                continue;
            }
            const auto condition_iter = pressure_boundaries.find(batch_name);
            if (condition_iter == pressure_boundaries.end() ||
                condition_iter->second.type != BoundaryConditionType::Dirichlet)
            {
                continue;
            }
            for (const auto face_lid : boundary_batch.face_lids)
            {
                if (mesh.is_owned_face(face_lid) && mesh.is_boundary_face(face_lid))
                {
                    local_has_dirichlet_pressure = 1;
                    break;
                }
            }
            if (local_has_dirichlet_pressure != 0)
            {
                break;
            }
        }
        int global_has_dirichlet_pressure = 0;
        Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_has_dirichlet_pressure,
            &global_has_dirichlet_pressure);
        pressure_gauge_gid = global_has_dirichlet_pressure != 0
                                 ? std::optional<global_ordinal_type>{}
                                 : std::optional<global_ordinal_type>{mesh.owned_cell_map()->getMinAllGlobalIndex()};
    }

    // Each neighbor has one slot per coefficient. A zero with a set bit
    // contributes to the graph even if several faces cancel exactly.
    struct Row
    {
        static constexpr size_t gradient = 0;
        static constexpr size_t divergence = gradient + 3;
        static constexpr size_t stabilization = divergence + 3;
        static constexpr size_t projected = stabilization + 1;
        static constexpr size_t width = projected + 3;

        const bool build_coefficients;
        std::span<const local_ordinal_type> columns{};
        std::vector<std::array<scalar_type, width>> coefficients{};
        std::vector<std::uint16_t> masks{};
        std::array<scalar_type, 3> momentum_rhs{};
        scalar_type continuity_rhs{};
        Teuchos::Array<local_ordinal_type> local_columns{};
        Teuchos::Array<global_ordinal_type> global_columns{};
        Teuchos::Array<scalar_type> values{};

        void reset(std::span<const local_ordinal_type> cell_columns)
        {
            columns = cell_columns;
            if (build_coefficients)
            {
                coefficients.assign(columns.size(), {});
                masks.assign(columns.size(), 0);
            }
            momentum_rhs = {};
            continuity_rhs = {};
        }

        void add(size_t slot, size_t component, scalar_type value)
        {
            if (build_coefficients)
            {
                coefficients[slot][component] += value;
                masks[slot] |= static_cast<std::uint16_t>(1U << component);
            }
        }

        bool has(size_t slot, size_t component) const { return masks[slot] & (1U << component); }
    };

    void add_interior_face(Row& row, local_ordinal_type cell_lid, local_ordinal_type face_lid, size_t other_slot,
        const typename mesh_type::Vec3& area) const
    {
        const auto other = row.columns[other_slot];
        const std::pair<scalar_type, scalar_type> weights =
            FVM::detail::stored_interior_face_linear_weights(mesh, face_lid, cell_lid, other);
        const auto [cell_weight, other_weight] = weights;
        // The legacy overload uses arithmetic G and D weights. The projected
        // gradient always uses the face distances, including in that overload.
        const auto cell_factor = enforce_global_compatibility ? cell_weight : scalar_type{0.5};
        const auto other_factor = enforce_global_compatibility ? other_weight : scalar_type{0.5};
        for (size_t component = 0; component < 3; ++component)
        {
            const auto cell_value = cell_factor * area.component(component);
            const auto other_value = other_factor * area.component(component);
            row.add(0, Row::gradient + component, cell_value);
            row.add(other_slot, Row::gradient + component, other_value);
            row.add(0, Row::divergence + component, cell_value);
            row.add(other_slot, Row::divergence + component, other_value);
        }

        const auto center_delta = mesh.cell_center_vector(face_lid, cell_lid);
        if (center_delta.dot(center_delta) > scalar_type{})
        {
            const auto direct_weight = FVM::detail::interior_pressure_coefficient(mesh, face_lid, cell_lid, other);
            const auto projected = center_delta * direct_weight;
            for (size_t component = 0; component < 3; ++component)
            {
                row.add(0, Row::projected + component, cell_weight * projected.component(component));
                row.add(other_slot, Row::projected + component, other_weight * projected.component(component));
            }
            row.add(0, Row::stabilization, time_options.time_step * direct_weight);
            row.add(other_slot, Row::stabilization, -time_options.time_step * direct_weight);
        }
    }

    void add_boundary_face(Row& row, local_ordinal_type cell_lid, local_ordinal_type face_lid,
        const typename mesh_type::Vec3& area, const velocity_field_type& velocity,
        const velocity_boundary_cache_type& velocity_boundary_cache)
    {
        const auto& boundary_locations = solver.d_boundary_locations;
        if (static_cast<size_t>(face_lid) >= boundary_locations.size() ||
            !boundary_locations[static_cast<size_t>(face_lid)].active)
            return;

        const auto location = boundary_locations[static_cast<size_t>(face_lid)];
        const auto batch_name = mesh.boundary_batch_name(location.batch_id);
        const auto pressure_iter = pressure_boundaries.find(batch_name);
        const auto pressure_condition =
            pressure_iter == pressure_boundaries.end() ? BoundaryCondition{} : pressure_iter->second;
        const auto normalized_pressure_value = pressure_condition.value / reference_density;

        if (pressure_condition.type == BoundaryConditionType::Dirichlet)
        {
            // Even a fixed-flux face contributes its physical pressure to momentum.
            for (size_t component = 0; component < 3; ++component)
                row.momentum_rhs[component] -= normalized_pressure_value * area.component(component);

            const auto fixed_flux = fixed_boundary_fluxes.at(static_cast<size_t>(face_lid));
            if (fixed_flux)
            {
                row.continuity_rhs -= *fixed_flux;
                local_prescribed_boundary_flux += *fixed_flux;
                return;
            }

            // Adjustable outlet flux is u_P.S + dt*alpha*(q_P + grad(q)_P.d - q_D).
            for (size_t component = 0; component < 3; ++component)
                row.add(0, Row::divergence + component, area.component(component));
            const auto boundary_coefficient = FVM::detail::boundary_pressure_coefficient(mesh, face_lid, cell_lid);
            const auto delta = mesh.face_centroid(face_lid) - mesh.cell_centroid(cell_lid);
            for (size_t component = 0; component < 3; ++component)
                row.add(0, Row::projected + component, delta.component(component) * boundary_coefficient);
            row.add(0, Row::stabilization, time_options.time_step * boundary_coefficient);
            row.continuity_rhs += time_options.time_step * boundary_coefficient * normalized_pressure_value;
            return;
        }

        for (size_t component = 0; component < 3; ++component)
        {
            row.add(0, Row::gradient + component, area.component(component));
            row.momentum_rhs[component] -= normalized_pressure_value *
                                           FVM::detail::boundary_normal_distance(mesh, face_lid, cell_lid) *
                                           area.component(component);
        }
        const auto prescribed = velocity_boundary_cache.type.at(location.batch_id) == BoundaryConditionType::Slip
                                    ? FVM::detail::stored_slip_face_velocity(velocity, face_lid)
                                    : velocity_boundary_cache.value.at(location.batch_id)[location.in_batch_id];
        const auto boundary_flux = prescribed.dot(area);
        row.continuity_rhs -= boundary_flux;
        local_prescribed_boundary_flux += boundary_flux;
    }

    void insert_geometry_row(Row& row, local_ordinal_type cell_lid, global_ordinal_type cell_gid) const
    {
        for (size_t component = 0; component < Row::width; ++component)
        {
            if (component == Row::stabilization)
                continue;
            row.local_columns.clear();
            row.values.clear();
            for (size_t slot = 0; slot < row.columns.size(); ++slot)
            {
                if (row.has(slot, component))
                {
                    row.local_columns.push_back(row.columns[slot]);
                    row.values.push_back(row.coefficients[slot][component]);
                }
            }
            const auto& prepared =
                component < Row::divergence
                    ? prepared_gradient[component]
                    : (component < Row::stabilization ? prepared_divergence[component - Row::divergence]
                                                      : prepared_projected[component - Row::projected]);
            detail::add_coupled_local_values<Pack>(prepared, cell_lid, row.local_columns(), row.values());
        }
        row.global_columns.clear();
        row.values.clear();
        for (size_t slot = 0; slot < row.columns.size(); ++slot)
        {
            if (row.has(slot, Row::stabilization))
            {
                row.global_columns.push_back(mesh.overlap_cell_map()->getGlobalElement(row.columns[slot]));
                row.values.push_back(row.coefficients[slot][Row::stabilization]);
            }
        }
        detail::add_coupled_global_values<Pack>(
            prepared_pressure_stabilization, cell_gid, row.global_columns(), row.values());
    }

    void insert_momentum_rows(const Row& row, local_ordinal_type cell_lid, global_ordinal_type cell_gid,
        const typename Pack::map_type& momentum_col_map) const
    {
        typename matrix_type::local_inds_host_view_type momentum_columns;
        typename matrix_type::values_host_view_type momentum_values;
        momentum.matrix->getLocalRowView(cell_lid, momentum_columns, momentum_values);
        for (size_t component = 0; component < 3; ++component)
        {
            Teuchos::Array<global_ordinal_type> columns;
            Teuchos::Array<scalar_type> values;
            columns.reserve(momentum_columns.extent(0) + row.columns.size());
            values.reserve(columns.capacity());
            for (size_t entry = 0; entry < momentum_columns.extent(0); ++entry)
            {
                const auto column_cell_gid = momentum_col_map.getGlobalElement(momentum_columns[entry]);
                columns.push_back(4 * column_cell_gid + static_cast<global_ordinal_type>(component));
                values.push_back(momentum_values[entry]);
            }
            if (reuse_geometry_blocks)
            {
                typename matrix_type::local_inds_host_view_type gradient_columns;
                typename matrix_type::values_host_view_type gradient_values;
                prepared_gradient[component].matrix->getLocalRowView(cell_lid, gradient_columns, gradient_values);
                for (size_t entry = 0; entry < gradient_columns.extent(0); ++entry)
                {
                    const auto gid =
                        prepared_gradient[component].matrix->getColMap()->getGlobalElement(gradient_columns[entry]);
                    columns.push_back(4 * gid + 3);
                    values.push_back(gradient_values[entry]);
                }
            }
            else
            {
                for (size_t slot = 0; slot < row.columns.size(); ++slot)
                {
                    if (row.has(slot, Row::gradient + component))
                    {
                        const auto gid = mesh.overlap_cell_map()->getGlobalElement(row.columns[slot]);
                        columns.push_back(4 * gid + 3);
                        values.push_back(row.coefficients[slot][Row::gradient + component]);
                    }
                }
            }

            const auto coupled_row = 4 * cell_gid + static_cast<global_ordinal_type>(component);
            detail::add_coupled_global_values<Pack>(prepared_coupled, coupled_row, columns(), values());
        }
    }

    void assemble_owned_rows(const velocity_field_type& velocity,
        const velocity_boundary_cache_type& velocity_boundary_cache, const continuity_target_type& continuity_target)
    {
        const auto momentum_rhs = momentum.rhs->getLocalViewHost(Tpetra::Access::ReadOnly);
        const auto momentum_col_map = momentum.matrix->getColMap();
        continuity_rhs_values.resize(mesh.num_owned_cells());
        Row row{!reuse_geometry_blocks};
        for (size_t owned = 0; owned < mesh.num_owned_cells(); ++owned)
        {
            const auto cell_lid = static_cast<local_ordinal_type>(owned);
            const auto cell_gid = mesh.owned_cell_map()->getGlobalElement(cell_lid);
            const auto integrated_rate = continuity_target.integrated_rate(cell_lid);
            local_continuity_target += integrated_rate;
            const auto begin = solver.d_coefficient_offsets[owned];
            row.reset(std::span{solver.d_coefficient_columns}.subspan(
                begin, solver.d_coefficient_offsets[owned + 1] - begin));
            for (size_t incidence = solver.d_cell_face_offsets[owned];
                incidence < solver.d_cell_face_offsets[owned + 1]; ++incidence)
            {
                const auto face_lid = solver.d_cell_faces[incidence];
                if (mesh.is_interior_face(face_lid))
                {
                    if (!reuse_geometry_blocks)
                        add_interior_face(row, cell_lid, face_lid, solver.d_face_neighbor_slots[incidence],
                            mesh.face_area_vector_outward(face_lid, cell_lid));
                }
                else
                {
                    add_boundary_face(row, cell_lid, face_lid, mesh.face_area_vector_outward(face_lid, cell_lid),
                        velocity, velocity_boundary_cache);
                }
            }
            continuity_rhs_values[owned] = row.continuity_rhs + integrated_rate;
            if (!reuse_geometry_blocks)
                insert_geometry_row(row, cell_lid, cell_gid);
            if (assembled_backend)
                insert_momentum_rows(row, cell_lid, cell_gid, *momentum_col_map);
            for (size_t component = 0; component < 3; ++component)
                coupled_rhs->replaceGlobalValue(4 * cell_gid + static_cast<global_ordinal_type>(component),
                    momentum_rhs(cell_lid, component) + row.momentum_rhs[component]);
        }
    }

    void validate_closed_target() const
    {
        if (!enforce_global_compatibility || !pressure_gauge_gid)
            return;
        const std::array<scalar_type, 3> local_values{local_prescribed_boundary_flux, local_continuity_target,
            std::abs(local_prescribed_boundary_flux) + std::abs(local_continuity_target)};
        std::array<scalar_type, 3> global_values{};
        Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM,
            static_cast<int>(local_values.size()), local_values.data(), global_values.data());
        const auto residual = global_values[0] - global_values[1];
        const auto tolerance = scalar_type{1.0e-12} + scalar_type{1.0e-10} * global_values[2];
        if (std::abs(residual) > tolerance)
        {
            throw std::invalid_argument("CoupledPressureVelocitySolver all-Neumann velocity fluxes "
                                        "are globally incompatible with the integrated continuity "
                                        "target.");
        }
    }

    void add_projected_product(size_t component)
    {
        const auto& pressure_gradient_operators = solver.d_static_geometry.gradient_operators;
        const bool streamed = time_options.coupled_workspace_policy == CoupledWorkspacePolicy::StreamedProducts;
        detail::ScopedCoupledProduct lifetime(streamed ? &solver.d_cache_statistics : nullptr);
        auto gradient_stabilization =
            streamed ? Teuchos::RCP<matrix_type>{} : solver.d_gradient_stabilization_products[component];
        if (gradient_stabilization.is_null())
        {
            gradient_stabilization =
                Teuchos::rcp(new matrix_type(solver.d_projected_gradient_interpolation[component]->getRowMap(), 32));
        }
        if (!streamed)
            solver.d_gradient_stabilization_products[component] = gradient_stabilization;
        Tpetra::MatrixMatrix::Multiply(*solver.d_projected_gradient_interpolation[component], false,
            *pressure_gradient_operators[component], false, *gradient_stabilization, true);
        const auto product_col_map = gradient_stabilization->getColMap();
        for (size_t row = 0; row < gradient_stabilization->getLocalNumRows(); ++row)
        {
            typename matrix_type::local_inds_host_view_type product_columns;
            typename matrix_type::values_host_view_type product_values;
            gradient_stabilization->getLocalRowView(
                static_cast<local_ordinal_type>(row), product_columns, product_values);
            Teuchos::Array<global_ordinal_type> columns(product_columns.extent(0));
            Teuchos::Array<scalar_type> values(product_values.extent(0));
            for (size_t entry = 0; entry < product_columns.extent(0); ++entry)
            {
                const auto column_gid = product_col_map->getGlobalElement(product_columns[entry]);
                columns[entry] = column_gid;
                values[entry] = time_options.time_step * product_values[entry];
            }
            const auto row_gid =
                gradient_stabilization->getRowMap()->getGlobalElement(static_cast<local_ordinal_type>(row));
            detail::add_coupled_global_values<Pack>(prepared_pressure_stabilization, row_gid, columns(), values());
        }
    }

    void complete_stabilization()
    {
        const auto& pressure_gradient_constants = solver.d_static_geometry.gradient_constants;
        if (!reuse_geometry_blocks)
        {
            for (size_t component = 0; component < 3; ++component)
            {
                prepared_gradient[component].matrix->fillComplete();
                prepared_divergence[component].matrix->fillComplete();
                solver.d_projected_gradient_interpolation[component]->fillComplete();
            }
        }

        // Projected displacement interpolation matches the pressure stabilization
        // in reconstructed face fluxes; velocity divergence retains full area vectors.
        for (size_t component = 0; component < 3; ++component)
        {
            vector_type constant_divergence(mesh.owned_cell_map(), true);
            solver.d_projected_gradient_interpolation[component]->apply(
                *pressure_gradient_constants[component], constant_divergence);
            const auto constant_divergence_data = constant_divergence.getData();
            for (size_t owned = 0; owned < mesh.num_owned_cells(); ++owned)
            {
                continuity_rhs_values[owned] -= time_options.time_step * constant_divergence_data[owned];
            }

            if (!reuse_geometry_blocks)
                add_projected_product(component);
        }
        if (!reuse_geometry_blocks)
            prepared_pressure_stabilization.matrix->fillComplete();
    }

    void assemble_pressure_rows()
    {
        const auto& pressure_stabilization = prepared_pressure_stabilization.matrix;
        const auto stabilization_col_map = pressure_stabilization->getColMap();
        for (size_t owned = 0; owned < mesh.num_owned_cells(); ++owned)
        {
            const auto cell_lid = static_cast<local_ordinal_type>(owned);
            const auto cell_gid = mesh.owned_cell_map()->getGlobalElement(cell_lid);
            const auto pressure_row = 4 * cell_gid + 3;
            if (pressure_gauge_gid && cell_gid == *pressure_gauge_gid)
            {
                Teuchos::Array<global_ordinal_type> columns{pressure_row};
                Teuchos::Array<scalar_type> values{scalar_type{1}};
                if (assembled_backend)
                    detail::add_coupled_global_values<Pack>(prepared_coupled, pressure_row, columns(), values());
                coupled_rhs->replaceGlobalValue(pressure_row, scalar_type{});
                continue;
            }

            if (assembled_backend)
            {
                Teuchos::Array<global_ordinal_type> columns;
                Teuchos::Array<scalar_type> values;
                for (size_t component = 0; component < 3; ++component)
                {
                    typename matrix_type::local_inds_host_view_type local_columns;
                    typename matrix_type::values_host_view_type local_values;
                    prepared_divergence[component].matrix->getLocalRowView(cell_lid, local_columns, local_values);
                    const auto divergence_col_map = prepared_divergence[component].matrix->getColMap();
                    for (size_t entry = 0; entry < local_columns.extent(0); ++entry)
                    {
                        const auto column_cell_gid = divergence_col_map->getGlobalElement(local_columns[entry]);
                        columns.push_back(4 * column_cell_gid + static_cast<global_ordinal_type>(component));
                        values.push_back(local_values[entry]);
                    }
                }

                typename matrix_type::local_inds_host_view_type local_columns;
                typename matrix_type::values_host_view_type local_values;
                pressure_stabilization->getLocalRowView(cell_lid, local_columns, local_values);
                for (size_t entry = 0; entry < local_columns.extent(0); ++entry)
                {
                    const auto column_cell_gid = stabilization_col_map->getGlobalElement(local_columns[entry]);
                    columns.push_back(4 * column_cell_gid + 3);
                    values.push_back(local_values[entry]);
                }
                detail::add_coupled_global_values<Pack>(prepared_coupled, pressure_row, columns(), values());
            }
            coupled_rhs->replaceGlobalValue(pressure_row, continuity_rhs_values[owned]);
        }
    }

    system_type complete_system(CoupledAssemblyPurpose purpose, const continuity_target_type& continuity_target)
    {
        const auto& coupled_matrix = prepared_coupled.matrix;
        Teuchos::RCP<const typename Pack::map_type> coupled_overlap_map;
        if (assembled_backend)
        {
            coupled_matrix->fillComplete(solver.d_coupled_map, solver.d_coupled_map);
            coupled_overlap_map = coupled_matrix->getColMap();
        }

        std::array<Teuchos::RCP<matrix_type>, 3> gradient, divergence;
        for (size_t component = 0; component < 3; ++component)
        {
            gradient[component] = prepared_gradient[component].matrix;
            divergence[component] = prepared_divergence[component].matrix;
        }
        auto& pressure_stabilization = prepared_pressure_stabilization.matrix;
        bool reused_schur_products = false;
        Teuchos::RCP<matrix_type> schur;
        if (purpose == CoupledAssemblyPurpose::LinearSolve)
        {
            schur = detail::build_schur_approximation<Pack>(*momentum.matrix, gradient, divergence,
                *pressure_stabilization, pressure_gauge_gid,
                reuse_assembly_graph ? solver.d_cached_system.schur : Teuchos::null, &solver.d_schur_workspace,
                &reused_schur_products, time_options.coupled_workspace_policy, &solver.d_cache_statistics);
            ++solver.d_cache_statistics.schur_builds;
        }
        if (reuse_assembly_graph)
        {
            ++solver.d_cache_statistics.matrix_graph_reuses;
        }
        if (reused_schur_products)
        {
            ++solver.d_cache_statistics.schur_product_reuses;
        }

        system_type assembled{solver.d_coupled_map, coupled_overlap_map, coupled_matrix, coupled_rhs, momentum.matrix,
            std::move(gradient), std::move(divergence), std::move(pressure_stabilization), std::move(schur),
            reference_density, pressure_gauge_gid, solver.d_geometry_epoch, continuity_target.generation(),
            solver.d_fixed_boundary_flux_revision};
        assembled.operator_backend = time_options.coupled_operator_backend;
        assembled.workspace_policy = time_options.coupled_workspace_policy;
        assembled.numeric_lease = std::make_shared<FVM::NumericAssemblyLease>();
        if (assembled_backend)
            assembled.linear_operator = assembled.matrix;
        else if (reuse_assembly_graph)
        {
            assembled.linear_operator = solver.d_cached_system.linear_operator;
            assembled.numeric_lease = solver.d_cached_system.numeric_lease;
            assembled.numeric_lease->protected_generation = true;
        }
        else
        {
            assembled.linear_operator = Teuchos::rcp(new CoupledBlockOperator<Pack>(solver.d_coupled_map,
                assembled.momentum, assembled.gradient, assembled.divergence, assembled.pressure_stabilization,
                pressure_gauge_gid, assembled.numeric_lease));
            ++solver.d_cache_statistics.composite_operator_builds;
        }

        return assembled;
    }
};

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
typename CoupledPressureVelocitySolver<Pack, MeshType>::system_type
CoupledPressureVelocitySolver<Pack, MeshType>::assemble_coupled_system(const momentum_system_type& momentum,
    const velocity_field_type& velocity, const field_type& pressure,
    const velocity_boundary_cache_type& velocity_boundary_cache, const BoundaryConditionSet& boundary_conditions,
    const TimeStepperOptions& time_options, scalar_type reference_density,
    const continuity_target_type& continuity_target, bool enforce_global_compatibility,
    CoupledAssemblyPurpose purpose) const
{
    refresh_geometry_if_needed();
    refresh_cell_face_adjacency();
    continuity_target.validate(*d_mesh, "CoupledPressureVelocitySolver continuity target");
    if (!std::isfinite(reference_density) || reference_density <= scalar_type{})
    {
        throw std::invalid_argument("CoupledPressureVelocitySolver requires a finite positive "
                                    "reference density.");
    }
    if (!std::isfinite(time_options.time_step) || time_options.time_step <= scalar_type{})
    {
        throw std::invalid_argument("CoupledPressureVelocitySolver requires a finite positive time step.");
    }
    const auto fixed_boundary_fluxes = evaluate_fixed_boundary_fluxes(&boundary_conditions.pressure);
    const auto pressure_velocity_boundary_cache = pressure_flux_boundary_cache(velocity_boundary_cache);
    FVM::detail::validate_pressure_velocity_boundary_compatibility(
        pressure_velocity_boundary_cache, boundary_conditions.pressure);

    const auto pressure_signature = pressure_graph_signature(boundary_conditions.pressure);
    const auto reuse_assembly_graph = can_reuse_assembly_graph(momentum, pressure_signature);
    if (!reuse_assembly_graph)
    {
        d_schur_workspace.clear();
        d_gradient_stabilization_products = {};
    }

    BlockAssembly blocks{*this, momentum, time_options, boundary_conditions.pressure, fixed_boundary_fluxes,
        reference_density, enforce_global_compatibility, reuse_assembly_graph};
    blocks.agree_geometry_reuse();
    blocks.prepare_blocks();
    blocks.prepare_pressure_gradients();
    blocks.select_pressure_gauge();
    blocks.assemble_owned_rows(velocity, velocity_boundary_cache, continuity_target);
    blocks.validate_closed_target();
    blocks.complete_stabilization();
    blocks.assemble_pressure_rows();
    auto assembled = blocks.complete_system(purpose, continuity_target);

    d_geometry_block_time_step = time_options.time_step;
    d_geometry_block_linear_weights = enforce_global_compatibility;
    d_geometry_block_fixed_fluxes = fixed_boundary_fluxes;
    d_cached_momentum_graph = momentum.matrix->getCrsGraph().getRawPtr();
    d_cached_pressure_graph_signature = pressure_signature;
    d_cached_system = assembled;
    observe_storage();
    return assembled;
}

} // namespace SimpleFluid
