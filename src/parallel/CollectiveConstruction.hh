/** @file CollectiveConstruction.hh
 * @brief Agree local allocation before constructors which enter collectives.
 */
#pragma once
#include <Teuchos_CommHelpers.hpp>
#include <exception>
#include <functional>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

namespace SimpleFluid::detail
{
/**
 * @brief Agree whether any rank captured an exception before the next collective.
 *
 * The failing rank rethrows its own exception; peer ranks throw the exception
 * produced by @p peer_failure. Replaces the hand-rolled catch/reduce/rethrow
 * blocks formerly duplicated at each collective construction site.
 */
template<class Comm, class PeerFailure>
void collective_agree(const Comm& comm, const std::exception_ptr& error, PeerFailure&& peer_failure)
{
    const int local_failed = error ? 1 : 0;
    int any_failed = 0;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &local_failed, &any_failed);
    if (any_failed)
    {
        if (error)
            std::rethrow_exception(error);
        throw peer_failure();
    }
}

/**
 * @brief Run @p operation locally, then agree its success across ranks.
 *
 * @p peer_failure produces the exception thrown on ranks where the operation
 * succeeded locally but failed elsewhere. collective_peer_error(message)
 * produces the common std::runtime_error variant.
 */
template<class Comm, class PeerFailure, class Function>
auto collective_stage(const Comm& comm, PeerFailure&& peer_failure, Function&& operation)
    -> std::invoke_result_t<Function&>
{
    using Result = std::invoke_result_t<Function&>;
    using Storage = std::conditional_t<std::is_void_v<Result>, std::monostate, Result>;
    std::exception_ptr error;
    std::optional<Storage> result;
    try
    {
        if constexpr (std::is_void_v<Result>)
            operation();
        else
            result.emplace(operation());
    }
    catch (...)
    {
        error = std::current_exception();
    }
    collective_agree(comm, error, std::forward<PeerFailure>(peer_failure));
    if constexpr (std::is_void_v<Result>)
    {
        return;
    }
    else
    {
        return std::move(*result);
    }
}

/** @brief Peer-failure factory producing std::runtime_error with an owned message copy. */
inline auto collective_peer_error(std::string message)
{
    return [message = std::move(message)] { return std::runtime_error(message); };
}

/**
 * @brief Allocate shared storage collectively, then construct and publish T.
 *
 * T remains responsible for agreeing its own local preparation between its
 * internal collectives. This helper closes the allocation-before-constructor
 * gap in make_shared; it cannot repair a rank-divergent third-party collective.
 */
template<class T, class... Args>
std::shared_ptr<T> collective_make_shared(const Teuchos::Comm<int>& comm, Args&&... args)
{
    struct Storage
    {
        alignas(T) unsigned char bytes[sizeof(T)];
        bool constructed = false;
        T* get() noexcept { return std::launder(reinterpret_cast<T*>(bytes)); }
        ~Storage()
        {
            if (constructed)
                std::destroy_at(get());
        }
    };
    auto storage = collective_stage(comm, collective_peer_error("Collective object storage allocation failed on another rank."),
        [] { return std::make_shared<Storage>(); });
    collective_stage(comm, collective_peer_error("Collective object construction failed on another rank."), [&]
    {
        std::construct_at(reinterpret_cast<T*>(storage->bytes), std::forward<Args>(args)...);
        storage->constructed = true;
    });
    return std::shared_ptr<T>(storage, storage->get());
}
} // namespace SimpleFluid::detail
