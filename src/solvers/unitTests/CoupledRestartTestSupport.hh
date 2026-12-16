/** @file CoupledRestartTestSupport.hh
 * @brief Compare complete portable v14 images while rebinding only the three process-local generation words.
 */
#pragma once

#include "solvers/details/LowMachCoupledRestartIo.hh"
#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

namespace SimpleFluid::Reacting::coupled_restart_test
{
struct Envelope
{
    std::span<const std::byte> body, solver;
    const std::byte* controller_generation;
    std::span<const std::byte> vented;
};

inline Envelope decode_envelope(std::span<const std::byte> shard)
{
    namespace wire = coupled_restart_io;
    wire::require(shard.size() >= 2 * wire::word_size, "Truncated v14 qualification shard.");
    // The trailer is derived from the unnormalized body and must change with these three generation words.
    const auto body = shard.first(shard.size() - 2 * wire::word_size);
    wire::Reader trailer(shard.last(2 * wire::word_size));
    trailer.expect_word(wire::checksum(body), "Invalid v14 qualification shard checksum.");

    wire::Reader envelope(body);
    envelope.expect_word(wire::coupled_magic, "Wrong v14 qualification shard magic.");
    envelope.expect_word(wire::coupled_version, "Wrong v14 qualification shard version.");
    envelope.expect_word(wire::coupled_schema, "Wrong v14 qualification shard schema.");
    (void) envelope.word(); // Capability flags.
    (void) envelope.blob(); // Uniform configuration.
    const auto* controller_generation = envelope.remaining.data();
    (void) envelope.word();
    (void) envelope.blob(); // Controller diagnostics.
    std::span<const std::byte> vented;
    if (envelope.flag())
        vented = envelope.blob();
    if (envelope.flag())
        (void) envelope.blob(); // External participant.
    const auto solver_frame = envelope.blob();
    wire::require(envelope.remaining.empty(), "Trailing bytes in v14 qualification envelope.");
    return {body, solver_frame, controller_generation, vented};
}

inline std::vector<std::byte> canonical_v14_body(std::span<const std::byte> shard)
{
    namespace wire = coupled_restart_io;
    const auto frame = decode_envelope(shard);
    const auto body = frame.body;
    wire::Reader solver(frame.solver);
    (void) solver.word();   // Partition fingerprint.
    (void) solver.word();   // Geometry fingerprint.
    (void) solver.number(); // Time.
    (void) solver.word();   // Accepted revision.
    (void) solver.number(); // Thermodynamic pressure.
    const auto* trial_nonce_and_logical_geometry = solver.remaining.data();
    (void) solver.word();
    (void) solver.word();

    std::vector<std::byte> canonical(body.begin(), body.end());
    std::fill_n(canonical.begin() + (frame.controller_generation - body.data()), wire::word_size, std::byte{});
    std::fill_n(canonical.begin() + (trial_nonce_and_logical_geometry - body.data()), 2 * wire::word_size, std::byte{});
    return canonical;
}
} // namespace SimpleFluid::Reacting::coupled_restart_test
