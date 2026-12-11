/** @file MapCompatibility.hh
 *  @brief Rank-local part of a distributed Tpetra map comparison.
 */
#pragma once

#include "parallel/CommunicatorCompatibility.hh"

#include <Teuchos_RCP.hpp>

namespace SimpleFluid::detail
{
/** Unlike Map::isSameAs, this never reduces. Callers must agree the result
 *  and any local failures on the owning communicator before using the maps.
 */
template<class Map>
bool locally_same_maps(const Teuchos::RCP<const Map>& first, const Teuchos::RCP<const Map>& second)
{
    if (first.is_null() || second.is_null())
        return false;
    if (first.get() == second.get())
        return true;
    if (!communicators_congruent(*first->getComm(), *second->getComm()) ||
        first->getGlobalNumElements() != second->getGlobalNumElements() ||
        first->getIndexBase() != second->getIndexBase())
        return false;
    if (first->haveGlobalConstants() && second->haveGlobalConstants() &&
        (first->getMinAllGlobalIndex() != second->getMinAllGlobalIndex() ||
            first->getMaxAllGlobalIndex() != second->getMaxAllGlobalIndex() ||
            first->isDistributed() != second->isDistributed()))
        return false;
    return first->locallySameAs(*second);
}
} // namespace SimpleFluid::detail
