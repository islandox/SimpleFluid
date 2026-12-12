/**
 * @file FixedBoundaryFlux.tcc
 * @brief Prescribed coupled boundary flux registration and evaluation.
 */

#include "solvers/CoupledPressureVelocitySolver.hh"

#include "FVM/FaceFlux.hh"
#include "equations/EquationValidation.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace SimpleFluid
{

/** @brief Configure exact fluxes on selected pressure-Dirichlet faces. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void CoupledPressureVelocitySolver<Pack, MeshType>::set_fixed_boundary_flux_provider(
    std::vector<std::string> boundary_names, fixed_boundary_flux_provider_type provider, std::uint64_t generation)
{
    if (!provider || boundary_names.empty())
    {
        throw std::invalid_argument("CoupledPressureVelocitySolver fixed boundary fluxes require "
                                    "a provider and at least one boundary name.");
    }
    std::sort(boundary_names.begin(), boundary_names.end());
    if (std::adjacent_find(boundary_names.begin(), boundary_names.end()) != boundary_names.end())
    {
        throw std::invalid_argument("CoupledPressureVelocitySolver fixed boundary flux names must "
                                    "be unique.");
    }
    d_fixed_boundary_flux_names = std::move(boundary_names);
    d_fixed_boundary_flux_provider = std::move(provider);
    d_fixed_boundary_flux_generation = generation;
    ++d_fixed_boundary_flux_revision;
    clear_cache();
}

/** @brief Restore ordinary pressure-outlet flux treatment. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void CoupledPressureVelocitySolver<Pack, MeshType>::clear_fixed_boundary_flux_provider()
{
    if (d_fixed_boundary_flux_names.empty() && !d_fixed_boundary_flux_provider)
    {
        return;
    }
    d_fixed_boundary_flux_names.clear();
    d_fixed_boundary_flux_provider = {};
    d_fixed_boundary_flux_generation = 0;
    ++d_fixed_boundary_flux_revision;
    clear_cache();
}

/** @brief Collectively validate and evaluate configured boundary fluxes. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto CoupledPressureVelocitySolver<Pack, MeshType>::evaluate_fixed_boundary_fluxes(
    const BoundaryConditionMap* pressure_boundaries) const -> std::vector<std::optional<scalar_type>>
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
    const auto local_revision = static_cast<unsigned long long>(d_fixed_boundary_flux_revision);
    unsigned long long minimum_hash = 0;
    unsigned long long maximum_hash = 0;
    unsigned long long minimum_generation = 0;
    unsigned long long maximum_generation = 0;
    unsigned long long minimum_revision = 0;
    unsigned long long maximum_revision = 0;
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, 1, &local_hash, &minimum_hash);
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_hash, &maximum_hash);
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, 1, &local_generation, &minimum_generation);
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_generation, &maximum_generation);
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, 1, &local_revision, &minimum_revision);
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_revision, &maximum_revision);
    const int local_provider_error =
        static_cast<bool>(d_fixed_boundary_flux_provider) == !d_fixed_boundary_flux_names.empty() ? 0 : 1;
    int any_provider_error = 0;
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_provider_error, &any_provider_error);
    if (minimum_count != maximum_count || minimum_hash != maximum_hash || minimum_generation != maximum_generation ||
        minimum_revision != maximum_revision || any_provider_error != 0)
    {
        throw std::invalid_argument("CoupledPressureVelocitySolver fixed boundary flux names, "
                                    "provider state, generation, and revision must match on every "
                                    "mesh rank.");
    }

    for (const auto& name : d_fixed_boundary_flux_names)
    {
        int local_faces = 0;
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
        int local_condition_error = 0;
        if (pressure_boundaries != nullptr)
        {
            const auto condition = pressure_boundaries->find(name);
            local_condition_error =
                condition == pressure_boundaries->end() || condition->second.type != BoundaryConditionType::Dirichlet;
        }
        int global_faces = 0;
        int any_condition_error = 0;
        Teuchos::reduceAll(*communicator, Teuchos::REDUCE_SUM, 1, &local_faces, &global_faces);
        Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_condition_error, &any_condition_error);
        if (global_faces == 0 || any_condition_error != 0)
        {
            throw std::invalid_argument("CoupledPressureVelocitySolver fixed-flux boundary '" + name +
                                        "' must exist globally and use physical Dirichlet "
                                        "pressure.");
        }
    }

    std::vector<std::optional<scalar_type>> values(d_mesh->num_faces());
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
                values.at(static_cast<size_t>(face_lid)) = value;
            }
        }
    }
    catch (...)
    {
        local_error = std::current_exception();
    }
    const int local_failed = local_error ? 1 : 0;
    int any_failed = 0;
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_failed, &any_failed);
    if (any_failed != 0)
    {
        if (local_error)
        {
            std::rethrow_exception(local_error);
        }
        throw std::runtime_error("Fixed boundary volume-flux provider failed on another mesh rank.");
    }
    return values;
}

/** @brief Enforce exact configured values on a reconstructed face field. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void CoupledPressureVelocitySolver<Pack, MeshType>::apply_fixed_boundary_fluxes(face_flux_field_type& fluxes) const
{
    EquationValidation::require_mesh_match(*d_mesh, fluxes, "CoupledPressureVelocitySolver");
    if (d_fixed_boundary_flux_names.empty())
    {
        return;
    }
    const auto values = evaluate_fixed_boundary_fluxes(nullptr);
    for (size_t face = 0; face < values.size(); ++face)
    {
        if (values[face])
        {
            fluxes.set_value(static_cast<local_ordinal_type>(face), *values[face]);
        }
    }
    if constexpr (requires { fluxes.sync_ghosts(); })
    {
        fluxes.sync_ghosts();
    }
}

/** @brief Build a reconstruction cache with narrowly relaxed fixed faces. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto CoupledPressureVelocitySolver<Pack, MeshType>::pressure_flux_boundary_cache(
    const velocity_boundary_cache_type& boundary_cache) const -> velocity_boundary_cache_type
{
    auto result = boundary_cache;
    for (const auto& name : d_fixed_boundary_flux_names)
    {
        result.type_by_name[name] = BoundaryConditionType::Neumann;
    }
    return result;
}

} // namespace SimpleFluid
