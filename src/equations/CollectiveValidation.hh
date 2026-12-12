/**
 * @file CollectiveValidation.hh
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Rank-coherent validation helpers for distributed equation state.
 * @version 0.1
 * @date 2026-07-22
 *
 * @copyright Copyright (c) 2026
 *
 */

#pragma once

#include "parallel/CollectiveAgreement.hh"

#include <Teuchos_CommHelpers.hpp>

#include <concepts>
#include <exception>
#include <functional>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace SimpleFluid::collective_detail
{

/** @brief Reusable storage for allocation-free validation batches after warmup. */
struct CollectiveValidationBatchScratch
{
    std::vector<int> local_status;
    std::vector<int> global_status;
    std::vector<unsigned char> globally_active;
};

/** Context may be a string or a factory for diagnostics that require allocation. */
inline std::string context_text(std::string_view context)
{
    return std::string(context);
}

template<class Context>
    requires std::invocable<const Context&>
std::string context_text(const Context& context)
{
    return std::string(std::invoke(context));
}

/** Run noncommunicating work on every mesh rank. A failing rank rethrows
 *  its own exception. Only peers of a failing rank format the context.
 */
template<class MeshType, class Operation, class Context = std::string_view>
void collective_local_validation(const MeshType& mesh, const Context& context, Operation&& operation)
{
    const auto error = detail::capture_local_failure(std::forward<Operation>(operation));
    detail::collective_agree(*mesh.owned_cell_map()->getComm(), error,
        [&] { return std::runtime_error(context_text(context) + " failed on another rank."); });
}

/** @brief Require one scalar configuration value on every rank. */
template<class MeshType, class Value, class Context = std::string_view>
void require_uniform_value(const MeshType& mesh, Value local_value, const Context& context)
{
    Value minimum = {};
    Value maximum = {};
    const auto communicator = mesh.owned_cell_map()->getComm();
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, 1, &local_value, &minimum);
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_value, &maximum);
    if (minimum != maximum)
    {
        throw std::invalid_argument(context_text(context) + " must agree on every rank.");
    }
}

/**
 * @brief Run a batch of optional local operations with one failure reduction.
 *
 * The range size and order must agree on every rank. Active status is reduced
 * alongside callback failures, so a rank-local enablement mismatch fails on
 * every rank before the caller enters any field import. The returned entries
 * identify operations that were active on every rank.
 *
 * @param mesh Distributed mesh providing the communicator.
 * @param context Diagnostic context reported by peer ranks.
 * @param operations Rank-consistent ordered range of operation descriptors.
 * @param is_active Pure rank-local predicate selecting dynamic work.
 * @param operation Pure rank-local work; it must not communicate.
 * @param scratch Reusable communication and result storage.
 * @return One byte per operation, nonzero only when active on every rank.
 */
template<class MeshType, class Range, class ActivePredicate, class Operation>
const std::vector<unsigned char>& collective_local_validation_batch(const MeshType& mesh, std::string_view context,
    Range&& operations, ActivePredicate&& is_active, Operation&& operation, CollectiveValidationBatchScratch& scratch)
{
    using std::begin;
    using std::end;
    const auto operation_count = static_cast<size_t>(std::distance(begin(operations), end(operations)));
    scratch.local_status.assign(operation_count + 1, 0);
    scratch.global_status.assign(operation_count + 1, 0);
    scratch.globally_active.assign(operation_count, 0);
    auto& local_status = scratch.local_status;
    auto& global_status = scratch.global_status;
    std::exception_ptr local_error;

    size_t index = 0;
    for (auto&& descriptor : operations)
    {
        bool active = false;
        try
        {
            active = std::invoke(is_active, descriptor);
            local_status[index] = active ? 1 : 0;
            if (active)
            {
                std::invoke(operation, descriptor);
            }
        }
        catch (...)
        {
            if (!local_error)
            {
                local_error = std::current_exception();
            }
        }
        ++index;
    }
    local_status.back() = local_error ? 1 : 0;

    const auto communicator = mesh.owned_cell_map()->getComm();
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_SUM, static_cast<int>(local_status.size()), local_status.data(),
        global_status.data());

    if (global_status.back() != 0)
        detail::throw_collective_failure(local_error,
            [&] { return std::runtime_error(context_text(context) + " failed on another rank."); });

    const auto rank_count = communicator->getSize();
    for (size_t operation_index = 0; operation_index < operation_count; ++operation_index)
    {
        const auto active_count = global_status[operation_index];
        if (active_count != 0 && active_count != rank_count)
        {
            throw std::invalid_argument(std::string(context) + " activation must agree on every rank.");
        }
        scratch.globally_active[operation_index] = active_count == rank_count ? 1 : 0;
    }
    return scratch.globally_active;
}

} // namespace SimpleFluid::collective_detail
