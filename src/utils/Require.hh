/** @file Require.hh
 *  @brief Shared precondition check for production validation paths.
 *
 *  Single definition of the formerly copy-pasted file-local
 *  `require(bool, const char*)` helpers. Inline and header-only: it carries
 *  no ABI surface. Call sites under `SimpleFluid` find it by ordinary
 *  enclosing-namespace lookup; nested detail namespaces may re-export it
 *  with a using-declaration where the old local name was load-bearing.
 */
#pragma once

#include <stdexcept>

namespace SimpleFluid
{
inline void require(bool condition, const char* message)
{
    if (!condition)
        throw std::invalid_argument(message);
}
} // namespace SimpleFluid
