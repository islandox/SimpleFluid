/** @file FixedBoundaryFlux.hh
 * @brief Shared validation and sampling for prescribed boundary volume fluxes.
 */
#pragma once

#include "dataclass/BoundaryConditions.hh"
#include "parallel/CollectiveAgreement.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace SimpleFluid::detail
{

/** Collectively validate the sorted boundary names and provider configuration.
 *  The caller selects revision checking consistently on every rank.
 */
inline void validate_fixed_boundary_flux_configuration(const Teuchos::Comm<int>& comm,
    const std::vector<std::string>& names, bool has_provider, std::uint64_t generation,
    std::optional<std::uint64_t> revision, const char* mismatch_message);

/** Require each named patch to have an owned face globally and an admissible boundary condition. */
template<class Mesh, class Admissible>
void validate_fixed_boundary_flux_faces(const Teuchos::Comm<int>& comm, const Mesh& mesh,
    const std::vector<std::string>& names, Admissible&& admissible, const char* owner, const char* requirement);

/** Sample owned faces in boundary-batch order, returning storage after rank agreement. */
template<class Mesh, class Provider, class Create, class Store>
auto sample_fixed_boundary_fluxes(const Teuchos::Comm<int>& comm, const Mesh& mesh,
    const std::vector<std::string>& names, const Provider& provider, Create&& create, Store&& store);

/** Relax the pressure reconstruction compatibility check for selected fixed-flux patches. */
template<class Cache>
Cache fixed_boundary_flux_cache(const Cache& boundary_cache, const std::vector<std::string>& names);

} // namespace SimpleFluid::detail

#include "equations/details/FixedBoundaryFlux.ipp"
