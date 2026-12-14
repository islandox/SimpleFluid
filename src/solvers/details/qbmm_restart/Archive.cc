/** @file Archive.cc
 * @brief Little-endian words, bounded diagnostics and portable payload selection.
 */
#include "solvers/details/qbmm_restart/Archive.hh"

#include "solvers/details/LowMachViscousMomentum.hh"

#include <algorithm>
#include <cmath>

namespace SimpleFluid::Reacting::qbmm_restart_detail
{
void RestartWriter::write(std::uint64_t value)
{
    for (size_t i = 0; i < restart_word_size; ++i)
    {
        bytes.push_back(static_cast<std::byte>(value & 0xff));
        value >>= 8;
    }
}

void RestartWriter::string(std::string_view value)
{
    write(static_cast<std::uint64_t>(value.size()));
    for (const unsigned char byte : value)
        bytes.push_back(static_cast<std::byte>(byte));
}

void RestartWriter::diagnostic_vector(const std::vector<double>& values, std::optional<size_t>)
{
    write(static_cast<std::uint64_t>(values.size()));
    for (const double value : values)
        write(value);
}

void RestartReader::expect_bytes(std::span<const std::byte> expected, const char* message)
{
    check(expected.size() <= remaining_size() && std::ranges::equal(d_remaining.first(expected.size()), expected),
        message);
    d_remaining = d_remaining.subspan(expected.size());
}

void RestartReader::diagnostic_vector(std::vector<double>& values, std::optional<size_t> dimension)
{
    std::uint64_t count = 0;
    read(count);
    check((!dimension || count == 0 || count == *dimension) && count <= remaining_size() / restart_word_size,
        "QBMM restart diagnostics dimensions are invalid.");
    values.resize(static_cast<size_t>(count));
    for (double& value : values)
        read(value);
}

void RestartReader::read(std::uint64_t& value)
{
    check(remaining_size() >= restart_word_size, "Truncated QBMM restart word.");
    value = 0;
    for (size_t i = 0; i < restart_word_size; ++i)
        value |= std::to_integer<std::uint64_t>(d_remaining[i]) << (8 * i);
    d_remaining = d_remaining.subspan(restart_word_size);
}

void RestartReader::read(int& value)
{
    std::uint64_t word = 0;
    read(word);
    check(word <= static_cast<std::uint64_t>(std::numeric_limits<int>::max()),
        "QBMM restart diagnostic counter is out of range.");
    value = static_cast<int>(word);
}

void RestartReader::read(bool& value)
{
    std::uint64_t word = 0;
    read(word);
    check(word <= 1, "Invalid QBMM restart presence flag.");
    value = word != 0;
}

void RestartReader::read(double& value)
{
    std::uint64_t word = 0;
    read(word);
    value = std::bit_cast<double>(word);
    check(std::isfinite(value), "Nonfinite QBMM restart value.");
}

ArchiveMode::ArchiveMode(const Solver::Options& options, const Solver::Mesh& mesh, bool planar, bool forced)
    : physical_walls(viscous_momentum_detail::enabled(options)),
      kinetic(uses_qbmm_kinetic_transport(options.qbmm_model)), linear(uses_qbmm_linear_transport(options.qbmm_model)),
      explicit_family(kinetic || linear), pool_conversion(options.qbmm_model.bulk_gas_conversion),
      capillary(options.qbmm_model.capillarity), planar_capillary(capillary && planar),
      count_only(options.qbmm_families.empty()), type(configured_restart_payload(options, mesh, planar, forced)),
      forced_pool(type == RestartPayload::ForcedImplicitBulkGasPool),
      axial_kinetic(type == RestartPayload::FixedAxialKinetic), planar_kinetic(is_planar_kinetic_payload(type)),
      planar_linear(is_planar_linear_payload(type)),
      planar_forced_implicit(type == RestartPayload::PlanarForcedImplicit),
      planar_forced(is_planar_forced_payload(type)), fixed_tvd_mc(type == RestartPayload::FixedLinearTvdMc),
      tvd_mc(options.qbmm_model.linear_slope_limiter == QbmmModelOptions::LinearSlopeLimiter::TvdMc),
      retains_linear_controller(fixed_tvd_mc || planar_linear)
{
}

} // namespace SimpleFluid::Reacting::qbmm_restart_detail
