/**
 * @file FixedBoundaryFlux.tcc
 * @brief Prescribed coupled boundary flux registration and evaluation.
 */

#include "solvers/CoupledPressureVelocitySolver.hh"

#include "FVM/FaceFlux.hh"
#include "equations/EquationValidation.hh"
#include "equations/details/FixedBoundaryFlux.hh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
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
    detail::validate_fixed_boundary_flux_configuration(*communicator, d_fixed_boundary_flux_names,
        static_cast<bool>(d_fixed_boundary_flux_provider), d_fixed_boundary_flux_generation,
        d_fixed_boundary_flux_revision,
        "CoupledPressureVelocitySolver fixed boundary flux names, "
        "provider state, generation, and revision must match on every mesh rank.");

    detail::validate_fixed_boundary_flux_faces(*communicator, *d_mesh, d_fixed_boundary_flux_names,
        [&](const std::string& name)
        {
            if (pressure_boundaries == nullptr)
            {
                return true;
            }
            const auto condition = pressure_boundaries->find(name);
            return condition != pressure_boundaries->end() &&
                   condition->second.type == BoundaryConditionType::Dirichlet;
        },
        "CoupledPressureVelocitySolver", "must exist globally and use physical Dirichlet pressure.");

    return detail::sample_fixed_boundary_fluxes(*communicator, *d_mesh, d_fixed_boundary_flux_names,
        d_fixed_boundary_flux_provider, [&] { return std::vector<std::optional<scalar_type>>(d_mesh->num_faces()); },
        [](auto& values, auto face_lid, scalar_type flux) { values.at(static_cast<std::size_t>(face_lid)) = flux; });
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
    return detail::fixed_boundary_flux_cache(boundary_cache, d_fixed_boundary_flux_names);
}

} // namespace SimpleFluid
