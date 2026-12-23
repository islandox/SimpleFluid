#pragma once

namespace SimpleFluid::Reacting
{
// The marker travels in a double-valued multivector alongside the face packet.
// Compare the encoded value directly so fractional or nonfinite markers fail validation.
enum class LinearPacketMarker
{
    Returned = -1,
    Empty = 0,
    Sent = 1
};

constexpr double packet_marker_value(LinearPacketMarker marker)
{
    return static_cast<double>(marker);
}
} // namespace SimpleFluid::Reacting
