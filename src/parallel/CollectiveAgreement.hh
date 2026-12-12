/** @file CollectiveAgreement.hh
 *  @brief Agree rank-local failures before continuing on a supplied communicator.
 */
#pragma once

#include <Teuchos_CommHelpers.hpp>

#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace SimpleFluid::detail
{
/** Capture without allocating diagnostic text before the failure reduction. */
template<class Function> std::exception_ptr capture_local_failure(Function&& operation) noexcept
{
    try
    {
        std::forward<Function>(operation)();
        return {};
    }
    catch (...)
    {
        return std::current_exception();
    }
}

template<class Comm> bool any_rank_failed(const Comm& comm, const std::exception_ptr& error)
{
    const int local_failed = error ? 1 : 0;
    int any_failed = 0;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &local_failed, &any_failed);
    return any_failed != 0;
}

/** Also used when the failure flag was part of a larger status reduction. */
template<class PeerFailure>
[[noreturn]] void throw_collective_failure(const std::exception_ptr& error, PeerFailure&& peer_failure)
{
    if (error)
        std::rethrow_exception(error);
    throw std::forward<PeerFailure>(peer_failure)();
}

template<class Comm, class PeerFailure>
void collective_agree(const Comm& comm, const std::exception_ptr& error, PeerFailure&& peer_failure)
{
    if (any_rank_failed(comm, error))
        throw_collective_failure(error, std::forward<PeerFailure>(peer_failure));
}

/** Retain the fragments by value and concatenate only on a failing peer.
 *  Character pointers and views must remain valid through the agreement.
 */
template<class... Parts> auto collective_peer_error(Parts... parts)
{
    return [... parts = std::move(parts)]
    {
        std::string message;
        (message.append(parts), ...);
        return std::runtime_error(message);
    };
}

/** Every rank runs the operation and participates in one failure reduction.
 *  Operations entering their own collectives must first agree any local
 *  preparation for those collectives. A successful value is moved out after
 *  agreement, so its move constructor must not throw.
 */
template<class Comm, class PeerFailure, class Function>
auto collective_stage(const Comm& comm, PeerFailure&& peer_failure, Function&& operation)
    -> std::invoke_result_t<Function&>
{
    using Result = std::invoke_result_t<Function&>;
    if constexpr (std::is_void_v<Result>)
    {
        collective_agree(comm, capture_local_failure(operation), std::forward<PeerFailure>(peer_failure));
    }
    else
    {
        std::optional<Result> result;
        const auto error = capture_local_failure([&] { result.emplace(operation()); });
        collective_agree(comm, error, std::forward<PeerFailure>(peer_failure));
        return std::move(*result);
    }
}
} // namespace SimpleFluid::detail
