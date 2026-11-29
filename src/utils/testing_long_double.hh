#pragma once

#include <cstdlib>
#include <limits>
#include <string_view>

#include <gtest/gtest.h>

namespace SimpleFluid::Testing
{

/**
 * @brief Reports whether tests relying on >64-bit extended long double precision/range should run.
 *
 * Apple Silicon (macOS arm64) defines `long double` as 64-bit IEEE-754 binary64 (53-bit significand),
 * matching `double`. Assertions that require 80-bit x87 extended range or precision are disabled by
 * default on Apple Silicon and can be overridden with `SIMPLEFLUID_ENABLE_EXTENDED_LONG_DOUBLE_TESTS`.
 */
[[nodiscard]] inline bool extended_long_double_assertions_enabled() noexcept
{
    if (const char* env = std::getenv("SIMPLEFLUID_ENABLE_EXTENDED_LONG_DOUBLE_TESTS"))
    {
        const std::string_view value(env);
        if (value == "1" || value == "ON" || value == "on" || value == "true" || value == "TRUE")
            return true;
        if (value == "0" || value == "OFF" || value == "off" || value == "false" || value == "FALSE")
            return false;
    }
#if defined(SIMPLEFLUID_ENABLE_EXTENDED_LONG_DOUBLE_TESTS)
    return SIMPLEFLUID_ENABLE_EXTENDED_LONG_DOUBLE_TESTS != 0;
#elif defined(__APPLE__) && (defined(__aarch64__) || defined(__arm64__))
    return false;
#else
    return std::numeric_limits<long double>::digits >= 64;
#endif
}

} // namespace SimpleFluid::Testing

#define SIMPLEFLUID_REQUIRE_EXTENDED_LONG_DOUBLE_TEST()                                                    \
    do                                                                                                     \
    {                                                                                                      \
        if (!::SimpleFluid::Testing::extended_long_double_assertions_enabled())                            \
        {                                                                                                  \
            GTEST_SKIP() << "80-bit extended long double test assertions are disabled by default on "      \
                            "Apple Silicon (long double has "                                              \
                         << std::numeric_limits<long double>::digits                                       \
                         << "-bit significand). Set SIMPLEFLUID_ENABLE_EXTENDED_LONG_DOUBLE_TESTS=1 to "   \
                            "force execution.";                                                            \
        }                                                                                                  \
    } while (false)
