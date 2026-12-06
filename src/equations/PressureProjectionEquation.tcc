/**
 * @file PressureProjectionEquation.tcc
 * @brief Physical pressure projection and recovery.
 */
#pragma once

#include "equations/CollectiveValidation.hh"
#include "equations/EquationValidation.hh"
#include "equations/PressureProjectionEquation.hh"
#include "utils/CompensatedSum.hh"

#include <Teuchos_CommHelpers.hpp>

#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
PressureProjectionEquation<Pack, MeshType>::PressureProjectionEquation(SP<const mesh_type> mesh,
    BoundaryConditionMap pressure_boundary_conditions, FVM::CellGradientScheme gradient_scheme)
    : d_mesh(EquationValidation::require_non_null_mesh(std::move(mesh), "PressureProjectionEquation")),
      d_pressure_boundary_conditions(std::move(pressure_boundary_conditions)),
      d_pressure_correction_boundary_conditions(d_pressure_boundary_conditions), d_gradient_scheme(gradient_scheme),
      d_face_flux_workspace(d_mesh), d_non_orthogonal_flux(d_mesh, "pressure_non_orthogonal_flux"),
      d_flux_balance_cache(d_non_orthogonal_flux)
{
    for (auto& [name, condition] : d_pressure_correction_boundary_conditions)
        condition.value = scalar_type{};
}

/** @brief Configure exact fluxes on selected physical-pressure boundaries. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void PressureProjectionEquation<Pack, MeshType>::set_fixed_boundary_flux_provider(
    std::vector<std::string> boundary_names, fixed_boundary_flux_provider_type provider, std::uint64_t generation)
{
    if (!provider || boundary_names.empty())
    {
        throw std::invalid_argument("PressureProjectionEquation fixed boundary fluxes require a "
                                    "provider and at least one boundary name.");
    }
    std::sort(boundary_names.begin(), boundary_names.end());
    if (std::adjacent_find(boundary_names.begin(), boundary_names.end()) != boundary_names.end())
    {
        throw std::invalid_argument("PressureProjectionEquation fixed boundary flux names must be unique.");
    }
    for (const auto& name : boundary_names)
    {
        const auto condition = d_pressure_boundary_conditions.find(name);
        if (condition == d_pressure_boundary_conditions.end() ||
            condition->second.type != BoundaryConditionType::Dirichlet)
        {
            throw std::invalid_argument("PressureProjectionEquation fixed-flux boundary '" + name +
                                        "' requires a physical Dirichlet pressure condition.");
        }
    }

    d_fixed_boundary_flux_names = std::move(boundary_names);
    d_fixed_boundary_flux_provider = std::move(provider);
    d_fixed_boundary_flux_generation = generation;
    d_pressure_correction_boundary_conditions = d_pressure_boundary_conditions;
    for (auto& [name, condition] : d_pressure_correction_boundary_conditions)
    {
        condition.value = scalar_type{};
        if (std::binary_search(d_fixed_boundary_flux_names.begin(), d_fixed_boundary_flux_names.end(), name))
        {
            condition.type = BoundaryConditionType::Neumann;
        }
    }
    ++d_fixed_boundary_flux_revision;
}

/** @brief Clear exact boundary fluxes and restore physical correction types. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void PressureProjectionEquation<Pack, MeshType>::clear_fixed_boundary_flux_provider()
{
    if (d_fixed_boundary_flux_names.empty() && !d_fixed_boundary_flux_provider)
        return;
    d_fixed_boundary_flux_names.clear();
    d_fixed_boundary_flux_provider = {};
    d_fixed_boundary_flux_generation = 0;
    d_pressure_correction_boundary_conditions = d_pressure_boundary_conditions;
    for (auto& [name, condition] : d_pressure_correction_boundary_conditions)
    {
        static_cast<void>(name);
        condition.value = scalar_type{};
    }
    ++d_fixed_boundary_flux_revision;
}

/** @brief Relax only the compatibility check for exact fixed-flux faces. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto PressureProjectionEquation<Pack, MeshType>::pressure_flux_boundary_cache(
    const velocity_boundary_cache_type& boundary_cache) const -> velocity_boundary_cache_type
{
    auto result = boundary_cache;
    for (const auto& name : d_fixed_boundary_flux_names)
    {
        result.type_by_name[name] = BoundaryConditionType::Neumann;
    }
    return result;
}

/** @brief Validate fixed-flux configuration collectively before evaluation. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void PressureProjectionEquation<Pack, MeshType>::validate_fixed_boundary_flux_provider() const
{
    const auto communicator = d_mesh->owned_cell_map()->getComm();
    const int local_count = static_cast<int>(d_fixed_boundary_flux_names.size());
    int minimum_count = 0;
    int maximum_count = 0;
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, 1, &local_count, &minimum_count);
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_count, &maximum_count);

    auto hash_names = [](const std::vector<std::string>& names)
    {
        std::uint64_t hash = 1469598103934665603ULL;
        for (const auto& name : names)
        {
            for (const unsigned char character : name)
            {
                hash ^= character;
                hash *= 1099511628211ULL;
            }
            hash ^= 0xffU;
            hash *= 1099511628211ULL;
        }
        return hash;
    };
    const auto local_hash = static_cast<unsigned long long>(hash_names(d_fixed_boundary_flux_names));
    const auto local_generation = static_cast<unsigned long long>(d_fixed_boundary_flux_generation);
    unsigned long long minimum_hash = 0;
    unsigned long long maximum_hash = 0;
    unsigned long long minimum_generation = 0;
    unsigned long long maximum_generation = 0;
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, 1, &local_hash, &minimum_hash);
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_hash, &maximum_hash);
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, 1, &local_generation, &minimum_generation);
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_generation, &maximum_generation);

    const int local_provider_state =
        static_cast<bool>(d_fixed_boundary_flux_provider) == !d_fixed_boundary_flux_names.empty() ? 0 : 1;
    int any_provider_error = 0;
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_provider_state, &any_provider_error);
    if (minimum_count != maximum_count || minimum_hash != maximum_hash || minimum_generation != maximum_generation ||
        any_provider_error != 0)
    {
        throw std::invalid_argument("PressureProjectionEquation fixed boundary flux names, provider "
                                    "state, and generation must match on every mesh rank.");
    }

    for (const auto& name : d_fixed_boundary_flux_names)
    {
        int local_faces = 0;
        int local_condition_error = 0;
        const auto pressure_condition = d_pressure_boundary_conditions.find(name);
        const auto correction_condition = d_pressure_correction_boundary_conditions.find(name);
        local_condition_error = pressure_condition == d_pressure_boundary_conditions.end() ||
                                pressure_condition->second.type != BoundaryConditionType::Dirichlet ||
                                correction_condition == d_pressure_correction_boundary_conditions.end() ||
                                correction_condition->second.type != BoundaryConditionType::Neumann;
        for (const auto& [batch_id, batch] : d_mesh->boundary_batches())
        {
            if (d_mesh->boundary_batch_name(batch_id) != name)
            {
                continue;
            }
            for (const auto face_lid : batch.face_lids)
            {
                local_faces += d_mesh->is_owned_face(face_lid) ? 1 : 0;
            }
        }
        int global_faces = 0;
        int any_condition_error = 0;
        Teuchos::reduceAll(*communicator, Teuchos::REDUCE_SUM, 1, &local_faces, &global_faces);
        Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_condition_error, &any_condition_error);
        if (global_faces == 0 || any_condition_error != 0)
        {
            throw std::invalid_argument("PressureProjectionEquation fixed-flux boundary '" + name +
                                        "' must exist globally with Dirichlet physical pressure "
                                        "and Neumann pressure correction.");
        }
    }
}

/** @brief Overwrite selected owned boundary faces after flux reconstruction. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void PressureProjectionEquation<Pack, MeshType>::apply_fixed_boundary_fluxes(face_flux_field_type& fluxes) const
{
    if (d_fixed_boundary_flux_names.empty())
    {
        return;
    }
    struct Value
    {
        local_ordinal_type face_lid;
        scalar_type flux;
    };
    std::vector<Value> values;
    std::exception_ptr local_error;
    try
    {
        for (const auto& [batch_id, batch] : d_mesh->boundary_batches())
        {
            const auto& name = d_mesh->boundary_batch_name(batch_id);
            if (!std::binary_search(d_fixed_boundary_flux_names.begin(), d_fixed_boundary_flux_names.end(), name))
            {
                continue;
            }
            for (size_t in_batch = 0; in_batch < batch.face_lids.size(); ++in_batch)
            {
                const auto face_lid = batch.face_lids[in_batch];
                if (!d_mesh->is_owned_face(face_lid))
                {
                    continue;
                }
                const auto value = d_fixed_boundary_flux_provider(batch_id, in_batch, face_lid);
                if (!std::isfinite(value))
                {
                    throw std::invalid_argument("Fixed boundary volume flux must be finite [m^3/s].");
                }
                values.push_back({face_lid, value});
            }
        }
    }
    catch (...)
    {
        local_error = std::current_exception();
    }
    const int local_failed = local_error ? 1 : 0;
    int any_failed = 0;
    Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_failed, &any_failed);
    if (any_failed != 0)
    {
        if (local_error)
        {
            std::rethrow_exception(local_error);
        }
        throw std::runtime_error("Fixed boundary volume-flux provider failed on another mesh rank.");
    }
    for (const auto& value : values)
    {
        fluxes.set_value(value.face_lid, value.flux);
    }
    if constexpr (requires { fluxes.sync_ghosts(); })
    {
        fluxes.sync_ghosts();
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void PressureProjectionEquation<Pack, MeshType>::refresh_geometry() const
{
    d_non_orthogonal_geometry_epoch.reset();
    d_face_flux_workspace.refresh_geometry();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto PressureProjectionEquation<Pack, MeshType>::pressure_gauge() const -> gauge_type
{
    const auto owned_map = d_mesh->owned_cell_map();
    int local_has_dirichlet = 0;
    for (const auto& [batch_id, boundary_batch] : d_mesh->boundary_batches())
    {
        const auto condition_iter =
            d_pressure_correction_boundary_conditions.find(d_mesh->boundary_batch_name(batch_id));
        if (condition_iter == d_pressure_correction_boundary_conditions.end() ||
            condition_iter->second.type != BoundaryConditionType::Dirichlet)
        {
            continue;
        }
        for (const auto face_lid : boundary_batch.face_lids)
        {
            if (d_mesh->is_owned_face(face_lid) && d_mesh->is_boundary_face(face_lid))
            {
                local_has_dirichlet = 1;
                break;
            }
        }
        if (local_has_dirichlet != 0)
        {
            break;
        }
    }
    int global_has_dirichlet = 0;
    Teuchos::reduceAll(*owned_map->getComm(), Teuchos::REDUCE_MAX, 1, &local_has_dirichlet, &global_has_dirichlet);
    return global_has_dirichlet != 0 ? gauge_type{} : gauge_type{owned_map->getMinAllGlobalIndex()};
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto PressureProjectionEquation<Pack, MeshType>::prepare_projection(scalar_type time_step,
    scalar_type reference_density, const velocity_boundary_cache_type& velocity_boundary_cache,
    const continuity_target_type& target, bool accumulates_pressure, bool enforce_global_compatibility,
    gauge_type gauge) const -> PreparedProjection
{
    target.validate(*d_mesh, "PressureProjectionEquation continuity target");
    validate_fixed_boundary_flux_provider();
    std::optional<PreparedProjection> step;
    collective_detail::collective_local_validation(*d_mesh, "Pressure projection physical preparation",
        [&]
        {
            const auto geometry_epoch = mesh_geometry_epoch(*d_mesh);
            if (d_non_orthogonal_geometry_epoch != geometry_epoch)
            {
                d_face_flux_workspace.refresh_geometry();
                const auto native_geometry = FVM::detail::acquire_pressure_native_geometry(*d_mesh);
                const auto execution = acquire_mesh_execution(*d_mesh);
                if (!d_non_orthogonal_topology)
                    d_non_orthogonal_topology = FVM::detail::make_pressure_face_topology<Pack>(
                        *d_mesh, d_face_flux_workspace.boundary_locations());
                d_non_orthogonal_metrics =
                    FVM::detail::pressure_face_metrics<Pack>(*d_mesh, *d_non_orthogonal_topology);
                d_non_orthogonal_geometry_epoch = geometry_epoch;
            }
            // The homogeneous physical-pressure increment drives the gradient when
            // accumulating pressure. The compact action uses the correction BCs.
            auto gradient_boundary =
                accumulates_pressure ? d_pressure_boundary_conditions : d_pressure_correction_boundary_conditions;
            for (auto& [name, condition] : gradient_boundary)
                condition.value = scalar_type{};
            step.emplace(PreparedProjection{target, time_step, reference_density, accumulates_pressure,
                enforce_global_compatibility, pressure_flux_boundary_cache(velocity_boundary_cache),
                std::move(gradient_boundary), gauge});
        });
    return std::move(*step);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto PressureProjectionEquation<Pack, MeshType>::prepare_rhs(const PreparedProjection& step,
    const field_type& normalized_correction, const velocity_field_type& velocity,
    const field_type* accumulated_pressure, const face_flux_field_type* reused_predictor,
    face_flux_field_type& predictor, vector_type& rhs) const -> scalar_type
{
    if (reused_predictor == nullptr)
    {
        if (accumulated_pressure != nullptr)
            FVM::pressure_weighted_face_fluxes(velocity, *accumulated_pressure, step.time_step / step.reference_density,
                step.flux_boundary, d_pressure_boundary_conditions, d_face_flux_workspace, predictor,
                d_gradient_scheme);
        else
            FVM::pressure_weighted_face_fluxes(velocity, normalized_correction, step.time_step, step.flux_boundary,
                d_pressure_correction_boundary_conditions, d_face_flux_workspace, predictor, d_gradient_scheme);
        apply_fixed_boundary_fluxes(predictor);
    }

    const auto owned_map = d_mesh->owned_cell_map();
    scalar_type cold_start_rhs_floor{};
    {
        const auto predictor_flux_values =
            FVM::face_flux_balance_read_view(reused_predictor ? *reused_predictor : predictor);
        const auto rhs_values = rhs.getLocalViewHost(Tpetra::Access::OverwriteAll);
        // Compensated local accumulation: the compatibility residual is a
        // near-zero difference of large fluxes, so its own reduction must not
        // contribute roundoff at the acceptance scale.
        SimpleFluid::detail::CompensatedSum<double> local_compatibility_residual;
        SimpleFluid::detail::CompensatedSum<double> local_compatibility_scale;
        SimpleFluid::detail::CompensatedSum<double> local_rhs_mean;
        for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
        {
            const auto cell_lid = static_cast<local_ordinal_type>(owned);
            const auto balance = d_flux_balance_cache.balance(predictor_flux_values, cell_lid);
            const auto target = step.target.integrated_rate(cell_lid);
            local_compatibility_residual += balance;
            local_compatibility_residual += -target;
            local_compatibility_scale += std::abs(balance);
            local_compatibility_scale += std::abs(target);
            const auto row_gid = owned_map->getGlobalElement(cell_lid);
            const auto is_pressure_gauge = step.gauge && row_gid == *step.gauge;
            // Keep the time step on the equation's left side: the integral
            // RHS stays in m^3/s and the operator carries dt, so a small
            // cold-start time step cannot amplify closure noise.
            rhs_values(owned, 0) = is_pressure_gauge ? scalar_type{} : -balance + target;
            if (!is_pressure_gauge)
            {
                local_rhs_mean += rhs_values(owned, 0);
            }
        }
        const std::array<scalar_type, 3> local_values{static_cast<scalar_type>(local_compatibility_residual.value()),
            static_cast<scalar_type>(local_compatibility_scale.value()),
            static_cast<scalar_type>(local_rhs_mean.value())};
        std::array<scalar_type, 3> global_values{};
        Teuchos::reduceAll(*owned_map->getComm(), Teuchos::REDUCE_SUM, static_cast<int>(local_values.size()),
            local_values.data(), global_values.data());
        const auto tolerance = scalar_type{1.0e-12} + scalar_type{1.0e-10} * global_values[1];
        if (step.enforce_global_compatibility && step.gauge && std::abs(global_values[0]) > tolerance)
        {
            std::ostringstream message;
            message << std::scientific << std::setprecision(std::numeric_limits<scalar_type>::max_digits10)
                    << "PressureProjectionEquation all-Neumann/fixed-flux boundaries are globally "
                       "incompatible with the integrated continuity target: residual="
                    << global_values[0] << " m^3/s, tolerance=" << tolerance << " m^3/s, scale=" << global_values[1]
                    << " m^3/s.";
            throw std::invalid_argument(message.str());
        }
        // Machine-noise floor of the integral RHS, derived from the global
        // flux/target magnitude. A RHS at or below it carries no physical
        // signal and the projection accepts a zero correction.
        cold_start_rhs_floor = scalar_type{64} * std::numeric_limits<scalar_type>::epsilon() * global_values[1];
        if (step.gauge)
        {
            // Pure-Neumann compatibility projection. Accumulated geometric
            // closure drift sits in the constant nullspace mode; removing the
            // compensated mean of the integral RHS over the Poisson rows
            // strips it before the Krylov solve. The guard compares the
            // compensated global sum against the noise floor of that sum
            // (both scale with the flux magnitude): comparing the mean
            // against the sum-scaled floor would inflate the threshold by
            // the Poisson-row count and could strip genuine subtle net
            // volume sources on large meshes. A sum above the floor is
            // physical signal (an integrated continuity target), never
            // drift, and is left to the gauge row, which always keeps its
            // prescribed zero value.
            const auto poisson_rows = owned_map->getGlobalNumElements() - 1;
            if (poisson_rows > 0)
            {
                const auto mean = global_values[2] / static_cast<scalar_type>(poisson_rows);
                if (std::abs(global_values[2]) <= cold_start_rhs_floor)
                {
                    for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
                    {
                        const auto cell_lid = static_cast<local_ordinal_type>(owned);
                        const auto row_gid = owned_map->getGlobalElement(cell_lid);
                        if (row_gid == *step.gauge)
                            continue;
                        rhs_values(owned, 0) -= mean;
                    }
                }
            }
        }
    }

    return cold_start_rhs_floor;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void PressureProjectionEquation<Pack, MeshType>::apply_non_orthogonal_correction(
    const PreparedProjection& step, field_type& unknown, vector_type& correction) const
{
    const auto owned_map = d_mesh->owned_cell_map();
    const auto& correction_topology = d_non_orthogonal_topology;
    const auto& correction_metrics = d_non_orthogonal_metrics;
    using interior_range = DirectBatchRange<FVM::detail::InteriorPressureFaceTopology<Pack>,
        FVM::detail::InteriorPressureFaceMetrics<Pack>>;
    using boundary_range = DirectBatchRange<FVM::detail::BoundaryPressureFaceTopology<Pack>,
        FVM::detail::BoundaryPressureFaceMetrics<Pack>>;
    using zero_range =
        DirectBatchRange<FVM::detail::ZeroPressureFaceTopology<Pack>, FVM::detail::ZeroPressureFaceMetrics<Pack>>;
    d_mesh->sync_periodic_boundaries(unknown);
    FVM::cell_gradient(unknown, step.gradient_boundary, d_face_flux_workspace.pressure_gradient(),
        d_face_flux_workspace.gradient_cache(), d_gradient_scheme);
    d_face_flux_workspace.pressure_gradient().sync_ghosts();
    {
        const auto execution = acquire_mesh_execution(*d_mesh);
        const auto gradients = d_face_flux_workspace.pressure_gradient().local_read_view();
        auto values = d_non_orthogonal_flux.owned_write_view();
        const auto gradient = [&](local_ordinal_type cell)
        { return vec3<scalar_type>{gradients(cell, 0), gradients(cell, 1), gradients(cell, 2)}; };
        interior_range::checked(correction_topology->interior, correction_metrics.interior)
            .apply(
                [&](const auto& face, const auto& metrics)
                {
                    values(face.face, 0) = scalar_type{};
                    if (!face.owned_owner || metrics.distance_squared <= scalar_type{})
                        return;
                    // Difference-form interpolation: a constant field (equal
                    // gradients on both sides) is reproduced bit-exactly.
                    const auto interpolated = gradient(face.owner) + (gradient(face.neighbor) - gradient(face.owner)) *
                                                                         metrics.neighbor_weight;
                    const auto alpha = metrics.center_projection / metrics.distance_squared;
                    values(face.face, 0) = interpolated.dot(metrics.area_vector - metrics.center_delta * alpha);
                });
        zero_range::checked(correction_topology->zero_flux_faces, correction_metrics.zero_flux_faces)
            .apply([&](const auto& face, const auto&) { values(face.face, 0) = scalar_type{}; });
        for (const auto& batch : correction_topology->boundary_groups)
        {
            const auto condition = d_pressure_correction_boundary_conditions.find(batch.name);
            const bool dirichlet = condition != d_pressure_correction_boundary_conditions.end() &&
                                   condition->second.type == BoundaryConditionType::Dirichlet;
            boundary_range::checked(correction_topology->boundary, correction_metrics.boundary)
                .subrange(batch.begin, batch.count)
                .apply(
                    [&](const auto& face, const auto& metrics)
                    {
                        values(face.face, 0) =
                            dirichlet && face.owned_owner
                                ? gradient(face.owner)
                                      .dot(metrics.area_vector - metrics.center_delta * metrics.boundary_diffusion)
                                : scalar_type{};
                    });
        }
    }
    if constexpr (requires { d_non_orthogonal_flux.sync_ghosts(); })
        d_non_orthogonal_flux.sync_ghosts();
    correction.putScalar(scalar_type{});
    {
        const auto flux_values = FVM::face_flux_balance_read_view(d_non_orthogonal_flux);
        const auto rhs_values = correction.getLocalViewHost(Tpetra::Access::ReadWrite);
        for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
        {
            const auto cell = static_cast<local_ordinal_type>(owned);
            if (step.gauge && owned_map->getGlobalElement(cell) == *step.gauge)
                continue;
            rhs_values(owned, 0) = d_flux_balance_cache.balance(flux_values, cell);
        }
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto PressureProjectionEquation<Pack, MeshType>::evaluate_full_defect(const PreparedProjection& step,
    const typename Pack::operator_type& compact, const vector_type& base_rhs, field_type& normalized_correction,
    vector_type& corrected_rhs, vector_type& residual) const -> scalar_type
{
    apply_non_orthogonal_correction(step, normalized_correction, residual);
    corrected_rhs.update(scalar_type{1}, base_rhs, step.time_step, residual, scalar_type{});
    compact.apply(normalized_correction.owned_data(), residual, Teuchos::NO_TRANS, step.time_step, scalar_type{});
    residual.update(-scalar_type{1}, corrected_rhs, scalar_type{1});
    return residual.norm2();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto PressureProjectionEquation<Pack, MeshType>::recover_candidate(const PreparedProjection& step,
    field_type& pressure_correction, velocity_field_type& velocity, field_type* accumulated_pressure,
    face_flux_field_type& absolute_flux) const -> CandidateResiduals
{
    const auto owned_map = d_mesh->owned_cell_map();
    scalar_type pressure_norm_squared = {};
    {
        const auto correction_values = pressure_correction.owned_read_view();
        for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
        {
            const auto cell_lid = static_cast<local_ordinal_type>(owned);
            const auto correction = correction_values(cell_lid, 0);
            pressure_norm_squared += correction * correction * static_cast<scalar_type>(d_mesh->cell_volume(cell_lid));
        }
    }

    velocity.owned_data().update(-step.time_step, d_face_flux_workspace.pressure_gradient().owned_data(), 1.0);

    d_mesh->sync_periodic_boundaries(velocity);

    if (accumulated_pressure != nullptr)
    {
        pressure_correction.owned_data().scale(step.reference_density);
        d_mesh->sync_periodic_boundaries(pressure_correction);
        accumulated_pressure->owned_data().update(scalar_type{1}, pressure_correction.owned_data(), scalar_type{1});
        d_mesh->sync_periodic_boundaries(*accumulated_pressure);

        FVM::pressure_weighted_face_fluxes(velocity, *accumulated_pressure, step.time_step / step.reference_density,
            step.flux_boundary, d_pressure_boundary_conditions, d_face_flux_workspace, absolute_flux,
            d_gradient_scheme);
        apply_fixed_boundary_fluxes(absolute_flux);
    }
    else
    {
        FVM::pressure_weighted_face_fluxes(velocity, pressure_correction, d_face_flux_workspace.pressure_gradient(),
            step.time_step, step.flux_boundary, d_pressure_correction_boundary_conditions, d_face_flux_workspace,
            absolute_flux);
        apply_fixed_boundary_fluxes(absolute_flux);
        pressure_correction.owned_data().scale(step.reference_density);
        d_mesh->sync_periodic_boundaries(pressure_correction);
    }

    scalar_type continuity_norm_squared = {};
    scalar_type continuity_normalization_squared = {};
    scalar_type continuity_maximum = {};
    {
        const auto corrected_flux_values = FVM::face_flux_balance_read_view(absolute_flux);
        for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
        {
            const auto cell_lid = static_cast<local_ordinal_type>(owned);
            const auto balance = d_flux_balance_cache.balance(corrected_flux_values, cell_lid);
            const auto target = step.target.integrated_rate(cell_lid);
            const auto residual = balance - target;
            continuity_norm_squared += residual * residual;
            continuity_normalization_squared += std::max(balance * balance, target * target);
            continuity_maximum = std::max(continuity_maximum, std::abs(residual));
        }
    }

    const std::array<scalar_type, 3> local_norms_squared{
        pressure_norm_squared, continuity_norm_squared, continuity_normalization_squared};
    std::array<scalar_type, 3> global_norms_squared{};
    Teuchos::reduceAll(*owned_map->getComm(), Teuchos::REDUCE_SUM, static_cast<int>(local_norms_squared.size()),
        local_norms_squared.data(), global_norms_squared.data());
    scalar_type global_continuity_maximum{};
    Teuchos::reduceAll(*owned_map->getComm(), Teuchos::REDUCE_MAX, 1, &continuity_maximum, &global_continuity_maximum);

    using std::sqrt;
    const auto pressure_l2 = step.reference_density * sqrt(global_norms_squared[0]);
    const auto continuity_l2 = sqrt(global_norms_squared[1]);
    const auto normalization = sqrt(global_norms_squared[2]);
    if (!std::isfinite(pressure_l2) || !std::isfinite(continuity_l2) || !std::isfinite(normalization))
        throw std::runtime_error("PressureProjectionEquation recovered a non-finite pressure or continuity norm.");
    return {
        pressure_l2, {continuity_l2, global_continuity_maximum,
                         normalization > scalar_type{} ? continuity_l2 / normalization : scalar_type{}, normalization}};
}

} // namespace SimpleFluid
