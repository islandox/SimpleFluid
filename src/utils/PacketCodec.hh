/** @file PacketCodec.hh
 *  @brief Little-endian scalar packet primitives for internal MPI payloads.
 *
 *  Replaces four hand-rolled native-endian Writer/Reader pairs; see
 *  CompositePartition, NativeMeshDistribution, MultiRegionMeshPartition,
 *  and STKFaceAuthority. One caveat the old code had implicitly: all ranks
 *  in a job are still expected to exchange the same packet version, but the
 *  byte order is now explicit little-endian instead of host-native.
 *  Only arithmetic/enum scalars pass through value<T>; domain records are
 *  written field by field by their owning module.
 */
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace SimpleFluid::detail
{
template<class T>
inline constexpr bool packet_scalar_v =
    std::is_arithmetic_v<T> || std::is_enum_v<T>;

template<class T, class = void>
struct PacketUnsigned
{
    using type = std::make_unsigned_t<T>;
};
template<class T>
struct PacketUnsigned<T, std::enable_if_t<std::is_enum_v<T>>>
{
    using type = std::make_unsigned_t<std::underlying_type_t<T>>;
};
template<class T>
struct PacketUnsigned<T, std::enable_if_t<std::is_floating_point_v<T>>>
{
    using type = std::conditional_t<sizeof(T) == sizeof(float), std::uint32_t, std::uint64_t>;
};
template<>
struct PacketUnsigned<bool>
{
    using type = std::uint8_t;
};
template<class T>
using packet_unsigned_t = typename PacketUnsigned<T>::type;

/** @brief Append one little-endian scalar to an existing byte buffer. */
template<class T>
void packet_encode_scalar(std::vector<char>& bytes, T entry)
{
    static_assert(packet_scalar_v<T>, "packet_encode_scalar requires an arithmetic or enum scalar.");
    using Unsigned = packet_unsigned_t<T>;
    static_assert(sizeof(Unsigned) == sizeof(T));
    Unsigned bits;
    if constexpr (std::is_floating_point_v<T>)
        bits = std::bit_cast<Unsigned>(entry);
    else if constexpr (std::is_enum_v<T>)
        bits = static_cast<Unsigned>(static_cast<std::underlying_type_t<T>>(entry));
    else
        bits = static_cast<Unsigned>(entry);
    const auto position = bytes.size();
    bytes.resize(position + sizeof(T));
    for (size_t byte = 0; byte < sizeof(T); ++byte)
        bytes[position + byte] = static_cast<char>((bits >> (8 * byte)) & 0xffu);
}

class PacketWriter
{
public:
    std::vector<char> bytes;

    template<class T>
    void value(T entry)
    {
        packet_encode_scalar(bytes, entry);
    }

    template<class T>
    void vector(const std::vector<T>& values)
    {
        value<std::uint64_t>(values.size());
        for (const auto entry : values)
            value<T>(entry);
    }

    void raw(std::span<const char> payload)
    {
        bytes.insert(bytes.end(), payload.begin(), payload.end());
    }
};

/** @brief Append one little-endian scalar to an existing byte buffer. */
template<class T>
void packet_append_scalar(std::vector<char>& bytes, T value)
{
    packet_encode_scalar(bytes, value);
}

class PacketReader
{
public:
    PacketReader(std::span<const char> payload, const char* truncated_message)
        : d_bytes(payload), d_truncated_message(truncated_message)
    {
    }

    template<class T>
    T value()
    {
        static_assert(packet_scalar_v<T>, "PacketReader::value requires an arithmetic or enum scalar.");
        if (d_bytes.size() < sizeof(T))
            throw std::invalid_argument(d_truncated_message);
        using Unsigned = packet_unsigned_t<T>;
        Unsigned bits = 0;
        for (size_t byte = 0; byte < sizeof(T); ++byte)
            bits |= static_cast<Unsigned>(static_cast<unsigned char>(d_bytes[byte])) << (8 * byte);
        d_bytes = d_bytes.subspan(sizeof(T));
        if constexpr (std::is_floating_point_v<T>)
            return std::bit_cast<T>(bits);
        else if constexpr (std::is_enum_v<T>)
            return static_cast<T>(static_cast<std::underlying_type_t<T>>(bits));
        else
            return static_cast<T>(bits);
    }

    template<class T>
    std::vector<T> vector()
    {
        const auto count = value<std::uint64_t>();
        if (count > d_bytes.size() / sizeof(T))
            throw std::invalid_argument(d_truncated_message);
        std::vector<T> result(static_cast<size_t>(count));
        for (auto& entry : result)
            entry = value<T>();
        return result;
    }

    [[nodiscard]] std::span<const char> remaining() const noexcept { return d_bytes; }
    [[nodiscard]] size_t remaining_size() const noexcept { return d_bytes.size(); }

private:
    std::span<const char> d_bytes;
    const char* d_truncated_message;
};
} // namespace SimpleFluid::detail
