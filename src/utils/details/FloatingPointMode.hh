#pragma once

#include "utils/export_helper.hh"

#include <cfenv>

#if defined(__SSE__)
#include <xmmintrin.h>
#endif

namespace SimpleFluid::detail
{
/** Fingerprint the arithmetic mode without including sticky exception flags. */
[[nodiscard]] SIMPLEFLUID_LOCAL inline int floating_point_mode() noexcept
{
    const int rounding = std::fegetround();
    if (rounding < 0)
        return -1;
#if defined(__SSE__)
    // SSE rounding, flush-to-zero, and denormals-are-zero.
    return rounding | static_cast<int>((_mm_getcsr() & 0xe040u) << 12);
#else
    return rounding;
#endif
}
} // namespace SimpleFluid::detail
