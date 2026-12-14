/** @file MeshTransferCoverage.cc
 * @brief Blockwise collective reduction for reverse transfer coverage.
 */
#include "fields/details/MeshTransferCoverage.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <exception>
#include <limits>
#include <stdexcept>

namespace SimpleFluid::mesh_transfer_detail
{
void require_all(const Teuchos::Comm<int>& comm, bool valid, const char* message)
{
    const int local = valid ? 1 : 0;
    int global = 0;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, 1, &local, &global);
    if (!global)
        throw std::invalid_argument(message);
}

std::vector<double> reduce_reverse_coverage(const Teuchos::Comm<int>& comm, size_t donor_count, size_t owned_begin,
    size_t owned_count, const std::vector<std::pair<size_t, double>>& partials, size_t block_limit)
{
    bool valid = block_limit > 0 && block_limit <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
                 owned_begin <= donor_count && owned_count <= donor_count - owned_begin;
    for (size_t i = 0; i < partials.size(); ++i)
        valid = valid && partials[i].first < donor_count && (i == 0 || partials[i - 1].first < partials[i].first);
    require_all(comm, valid, "Invalid reverse coverage ownership or donor order.");
    const size_t block_size = std::min(donor_count, block_limit);
    std::vector<double> local, global, owned;
    try
    {
        local.resize(block_size);
        global.resize(block_size);
        owned.resize(owned_count);
    }
    catch (const std::exception&)
    {
        valid = false;
    }
    require_all(comm, valid, "Could not allocate reverse coverage reduction.");
    size_t next = 0;
    for (size_t begin = 0; begin < donor_count; begin += block_size)
    {
        const size_t count = std::min(block_size, donor_count - begin);
        std::fill_n(local.begin(), count, 0.0);
        while (next < partials.size() && partials[next].first < begin + count)
        {
            local[partials[next].first - begin] = partials[next].second;
            ++next;
        }
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, static_cast<int>(count), local.data(), global.data());
        const size_t first_owned = std::max(begin, owned_begin);
        const size_t end_owned = std::min(begin + count, owned_begin + owned_count);
        for (size_t donor = first_owned; donor < end_owned; ++donor)
            owned[donor - owned_begin] = global[donor - begin];
    }
    return owned;
}

} // namespace SimpleFluid::mesh_transfer_detail
