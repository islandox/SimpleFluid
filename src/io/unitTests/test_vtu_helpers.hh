#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstring>
#include <string_view>

namespace SimpleFluid::test
{

/** @brief Decode one little-endian arithmetic value from a binary string. */
template<class Value>
Value read_little_endian(std::string_view content, std::size_t offset)
{
    std::array<unsigned char, sizeof(Value)> bytes{};
    std::memcpy(bytes.data(), content.data() + offset, bytes.size());
    if constexpr (std::endian::native == std::endian::big)
    {
        std::reverse(bytes.begin(), bytes.end());
    }
    Value value{};
    std::memcpy(&value, bytes.data(), bytes.size());
    return value;
}

} // namespace SimpleFluid::test
