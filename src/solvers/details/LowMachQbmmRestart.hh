/** @file LowMachQbmmRestart.hh
 * @brief Private hashing and provider binding shared with the low-Mach solver.
 */
#pragma once

#include "solvers/LowMachMixtureSolver.hh"
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

namespace SimpleFluid::Reacting::qbmm_restart_detail
{
struct SIMPLEFLUID_SOLVERS_LOCAL RestartHash
{
    std::uint64_t value = 14695981039346656037ULL;

    void byte(unsigned char input) { value = (value ^ input) * 1099511628211ULL; }
    void word(std::uint64_t input)
    {
        for (std::size_t i = 0; i < sizeof(std::uint64_t); ++i)
        {
            byte(static_cast<unsigned char>(input & 0xff));
            input >>= 8;
        }
    }
    void number(double input) { word(std::bit_cast<std::uint64_t>(input)); }
    void vector(const LowMachMixtureSolver::Vector& input)
    {
        number(input.x);
        number(input.y);
        number(input.z);
    }
    void string(std::string_view input)
    {
        word(input.size());
        for (const unsigned char item : input)
            byte(item);
    }
};

SIMPLEFLUID_SOLVERS_LOCAL std::uint64_t restart_forced_physical_fingerprint(
    const LowMachMixtureSolver::Options& options, std::span<const std::shared_ptr<const MixtureThermodynamics>> eos,
    QbmmModelOptions::FamilyTransport transport, bool axial_kinetic = false);
} // namespace SimpleFluid::Reacting::qbmm_restart_detail
