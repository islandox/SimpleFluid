/** @file CollectiveConstruction.hh
 * @brief Agree local allocation before constructors which enter collectives.
 */
#pragma once

#include "parallel/CollectiveAgreement.hh"

#include <memory>
#include <new>
#include <utility>

namespace SimpleFluid::detail
{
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
    auto storage = collective_stage(comm,
        collective_peer_error("Collective object storage allocation failed on another rank."),
        [] { return std::make_shared<Storage>(); });
    collective_stage(comm, collective_peer_error("Collective object construction failed on another rank."), [&]
    {
        std::construct_at(reinterpret_cast<T*>(storage->bytes), std::forward<Args>(args)...);
        storage->constructed = true;
    });
    return std::shared_ptr<T>(storage, storage->get());
}
} // namespace SimpleFluid::detail
