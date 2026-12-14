/** @file MeshTransferCoverage.hh
 * @brief Private validation and distributed coverage of the reverse transfer map.
 */
#pragma once
#include "utils/export_helper.hh"

#include <Teuchos_Comm.hpp>
#include <cstddef>
#include <utility>
#include <vector>

namespace SimpleFluid::mesh_transfer_detail
{
SIMPLEFLUID_LOCAL void require_all(const Teuchos::Comm<int>& comm, bool valid, const char* message);

// Keep rank-local donor partial sums and the same SUM reduction as independent
// construction. Only the owning rank retains each result. A bounded dense
// workspace avoids growing all-donor replicas on large transfer maps. Keeping
// up to 1M donors in one block also retains the original MPI message count for
// these transfers; larger maps may see different MPI reduction rounding.
// Internal collective precondition: donor_count and block_limit agree on every
// rank (the captured global map and fixed default provide this in reversed()).
SIMPLEFLUID_LOCAL std::vector<double> reduce_reverse_coverage(const Teuchos::Comm<int>& comm, size_t donor_count,
    size_t owned_begin, size_t owned_count, const std::vector<std::pair<size_t, double>>& partials,
    size_t block_limit = 1024 * 1024);
} // namespace SimpleFluid::mesh_transfer_detail
