/** @file Archive.hh
 * @brief Private portable QBMM word format, payload tags and validation boundaries.
 */
#pragma once
#include "solvers/details/LowMachMixtureSolverInternal.hh"
#include "solvers/details/LowMachQbmmRestart.hh"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace SimpleFluid::Reacting::qbmm_restart_detail
{
using low_mach_detail::check;
using low_mach_detail::ForcedFamilyInterval;
using low_mach_detail::PlanarWallInterval;
using low_mach_detail::Solver;

// The archive uses little-endian 64-bit words and IEEE binary64. Its dimensions
// come from the receiving mesh and schema. Only strings used in schema hashing
// have variable byte lengths. The species, phase and element layouts bound the diagnostic records.
// Versions 2 and 3 add shape residuals. Version 4 records controller provenance and physical balances.
// Version 5 adds the exact admitted transport/velocity model stamp and the
// retained legacy default-only restriction after the controller stamp. A known
// Fourier uncertainty occupies one optional trailing word before the checksums.
// Version 6 adds prescribed planar motion: original reference/options/target
// binding, accepted surface and geometry, the last physical motion interval and absolute wall flux,
// and accepted aggregate controller diagnostics when available.
// Version 7 is fixed Cartesian kinetic transport. It binds the substep policy
// and node laws, and retains endpoint node velocities, drift and interval diagnostics.
// Version 8 binds the realizable linear SSPRK2 policy and retains interval and
// controller diagnostics. Only the accepted step boundary is archived.
// Version 9 tags forced Cartesian kinetic, forced SSPRK2, axial kinetic, TVD-MC SSPRK2, and planar SSPRK2 payloads.
// The axial and TVD-MC tags distinguish absent acceleration from supplied zero acceleration.
// The planar SSPRK2 tag binds moving-stage and advancement controls before the planar geometry record.
// The forced planar tags bind prescribed motion, reacting and physical providers, and the split impulse.
// Version 10 adds fixed shared-carrier implicit BulkGas pool conversion and its accepted directional totals.
// Its new tags extend the implicit pool to planar motion, fixed forcing and fixed unforced supplied slip.
// Version 11 binds the configured capillary policy on fixed and prescribed planar meshes.
// Version 12 binds prescribed planar kinetic transport, including forced and capillary variants.
constexpr std::uint64_t qbmm_restart_magic = 0x5453524d4d425153ULL;
constexpr std::uint64_t qbmm_fixed_restart_version = 5;
constexpr std::uint64_t qbmm_planar_restart_version = 6;
constexpr std::uint64_t qbmm_kinetic_restart_version = 7;
constexpr std::uint64_t qbmm_linear_restart_version = 8;
constexpr std::uint64_t qbmm_tagged_restart_version = 9;
constexpr std::uint64_t qbmm_pool_restart_version = 10;
constexpr std::uint64_t qbmm_capillary_restart_version = 11;
constexpr std::uint64_t qbmm_planar_kinetic_restart_version = 12;
constexpr std::uint64_t qbmm_capillary_restart_policy_revision = 1;
constexpr std::uint64_t qbmm_pool_restart_policy_revision = 1;
constexpr std::uint64_t qbmm_planar_forced_implicit_restart_revision = 1;
constexpr std::uint64_t qbmm_planar_forced_linear_restart_revision = 1;

enum class RestartModel : std::uint64_t
{
    ImplicitSharedCarrier = 0,
    ImplicitPhaseSlip = 1,
    KineticNodeSlip = 2,
    LinearSharedCarrier = 3,
    LinearPhaseSlip = 4
};

enum class RestartPayload : std::uint64_t
{
    FixedImplicit = 1,
    PlanarImplicit = 2,
    FixedKinetic = 3,
    FixedLinear = 4,
    FixedAxialKinetic = 5,
    FixedLinearTvdMc = 6,
    PlanarLinear = 7,
    FixedImplicitBulkGasPool = 8,
    PlanarImplicitBulkGasPool = 9,
    ForcedImplicitBulkGasPool = 10,
    FixedSlipImplicitBulkGasPool = 11,
    PlanarForcedImplicit = 12,
    PlanarForcedLinear = 13,
    CapillaryImplicit = 14,
    CapillaryImplicitSlip = 15,
    CapillaryKinetic = 16,
    CapillaryAxialKinetic = 17,
    CapillaryLinear = 18,
    CapillaryLinearTvdMc = 19,
    PlanarCapillaryImplicit = 20,
    PlanarCapillaryImplicitSlip = 21,
    PlanarCapillaryLinear = 22,
    PlanarCapillaryLinearTvdMc = 23,
    PlanarKinetic = 24,
    PlanarForcedKinetic = 25,
    PlanarCapillaryKinetic = 26,
    PlanarForcedCapillaryKinetic = 27
};

constexpr size_t restart_word_size = sizeof(std::uint64_t);
constexpr std::uint64_t physical_walls_version_flag = std::uint64_t{1} << 63;
static_assert(sizeof(double) == restart_word_size && std::numeric_limits<double>::is_iec559);

class SIMPLEFLUID_SOLVERS_LOCAL RestartWriter
{
public:
    std::vector<std::byte> bytes;

    template<class... Values> void operator()(const Values&... values) { (write(values), ...); }

    void string(std::string_view value);

    void diagnostic_vector(const std::vector<double>& values, std::optional<size_t>);

private:
    void write(std::uint64_t value);
    void write(int value) { write(static_cast<std::uint64_t>(value)); }
    void write(bool value) { write(static_cast<std::uint64_t>(value)); }
    void write(double value) { write(std::bit_cast<std::uint64_t>(value)); }
    void write(const Solver::Vector& value) { (*this)(value.x, value.y, value.z); }
};

class SIMPLEFLUID_SOLVERS_LOCAL RestartReader
{
public:
    explicit RestartReader(std::span<const std::byte> bytes) : d_remaining(bytes) {}

    template<class... Values> void operator()(Values&... values) { (read(values), ...); }

    void expect(std::uint64_t expected, const char* message)
    {
        std::uint64_t value = 0;
        read(value);
        check(value == expected, message);
    }

    void expect_bytes(std::span<const std::byte> expected, const char* message);

    [[nodiscard]] size_t remaining_size() const noexcept { return d_remaining.size(); }

    void diagnostic_vector(std::vector<double>& values, std::optional<size_t> dimension);

private:
    std::span<const std::byte> d_remaining;

    void read(std::uint64_t& value);
    void read(int& value);
    void read(bool& value);
    void read(double& value);
    void read(Solver::Vector& value) { (*this)(value.x, value.y, value.z); }
};

/** Payload and policy selection shared by encoding and receiver compatibility checks. */
struct SIMPLEFLUID_SOLVERS_LOCAL ArchiveMode
{
    ArchiveMode(const Solver::Options&, const Solver::Mesh&, bool planar, bool forced);
    const bool physical_walls, kinetic, linear, explicit_family, pool_conversion, capillary, planar_capillary,
        count_only;
    const RestartPayload type;
    const bool forced_pool, axial_kinetic, planar_kinetic, planar_linear, planar_forced_implicit, planar_forced;
    const bool fixed_tvd_mc, tvd_mc, retains_linear_controller;
};

struct RestartPlanarWalls
{
    size_t axis;
    double old_cap, time_step;
    std::span<const double> composite_sweeps{};
};

SIMPLEFLUID_SOLVERS_LOCAL bool is_planar_capillary_kinetic_payload(RestartPayload payload);
SIMPLEFLUID_SOLVERS_LOCAL bool is_planar_kinetic_payload(RestartPayload payload);
SIMPLEFLUID_SOLVERS_LOCAL bool is_planar_forced_payload(RestartPayload payload);
SIMPLEFLUID_SOLVERS_LOCAL bool is_kinetic_payload(RestartPayload payload);
SIMPLEFLUID_SOLVERS_LOCAL bool is_tvd_mc_payload(RestartPayload payload);
SIMPLEFLUID_SOLVERS_LOCAL bool is_planar_linear_payload(RestartPayload payload);
SIMPLEFLUID_SOLVERS_LOCAL bool is_linear_payload(RestartPayload payload);
SIMPLEFLUID_SOLVERS_LOCAL RestartPayload decode_restart_payload(std::uint64_t version, RestartReader& reader);
SIMPLEFLUID_SOLVERS_LOCAL RestartPayload configured_restart_payload(
    const Solver::Options& options, const Solver::Mesh& mesh, bool motion, bool force);
SIMPLEFLUID_SOLVERS_LOCAL std::uint64_t restart_checksum(std::span<const std::byte> payload);
SIMPLEFLUID_SOLVERS_LOCAL std::uint64_t restart_partition_fingerprint(const Solver::Mesh& mesh);
SIMPLEFLUID_SOLVERS_LOCAL std::uint64_t restart_ordered_maps_fingerprint(const Solver::Mesh& mesh);
SIMPLEFLUID_SOLVERS_LOCAL std::uint64_t restart_planar_configuration_fingerprint(
    const Solver::PlanarMotion& motion, std::string_view target_identity, std::uint64_t target_revision);
SIMPLEFLUID_SOLVERS_LOCAL std::uint64_t restart_schema_fingerprint(
    const Solver::Options& options, std::span<const std::shared_ptr<const MixtureThermodynamics>> eos);
SIMPLEFLUID_SOLVERS_LOCAL RestartModel restart_model_code(const Solver::Options& options);
SIMPLEFLUID_SOLVERS_LOCAL std::uint64_t restart_kinetic_policy_fingerprint(const Solver::Options& options);
SIMPLEFLUID_SOLVERS_LOCAL std::uint64_t restart_advance_controls(const Solver::Options& options);
SIMPLEFLUID_SOLVERS_LOCAL RestartWriter restart_pool_configuration(const Solver::Options& options,
    std::span<const std::shared_ptr<const MixtureThermodynamics>> eos, RestartPayload type);
SIMPLEFLUID_SOLVERS_LOCAL RestartWriter restart_capillary_configuration(
    const Solver::Options& options, std::span<const std::shared_ptr<const MixtureThermodynamics>> eos, bool planar);
SIMPLEFLUID_SOLVERS_LOCAL RestartWriter restart_planar_kinetic_configuration(
    const Solver::Options& options, std::span<const std::shared_ptr<const MixtureThermodynamics>> eos);
SIMPLEFLUID_SOLVERS_LOCAL std::uint64_t restart_planar_forced_fingerprint(
    const Solver::Options& options, std::span<const std::shared_ptr<const MixtureThermodynamics>> eos, bool linear);
SIMPLEFLUID_SOLVERS_LOCAL std::uint64_t restart_force_binding(
    std::uint64_t signature, const Solver::Vector& acceleration, std::uint64_t physical_fingerprint);
SIMPLEFLUID_SOLVERS_LOCAL std::uint64_t restart_fixed_controller_binding(
    std::optional<std::uint64_t> signature, std::optional<Solver::Vector> force, std::uint64_t physical_fingerprint);
SIMPLEFLUID_SOLVERS_LOCAL void validate_legacy_restart_model(const Solver::Options& options);
SIMPLEFLUID_SOLVERS_LOCAL void require_uniform_restart_configuration(const Solver::Mesh& mesh,
    const Solver::Options& options, std::span<const std::shared_ptr<const MixtureThermodynamics>> eos,
    const Solver::State& state, std::optional<std::uint64_t> controller, RestartModel model,
    bool legacy_default_only = false);
SIMPLEFLUID_SOLVERS_LOCAL RestartWriter restart_wall_momentum_binding(
    const Solver::Options& options, std::span<const std::shared_ptr<const MixtureThermodynamics>> eos);

SIMPLEFLUID_SOLVERS_LOCAL void validate_restart_kinetic_diagnostics(
    const Solver::Options& options, const Solver::Diagnostics& statistics);
SIMPLEFLUID_SOLVERS_LOCAL void validate_forced_family_impulses(const Solver::Vector& acceleration,
    const Solver::Diagnostics& stats, const Solver::State& state, const std::optional<ForcedFamilyInterval>& interval);
SIMPLEFLUID_SOLVERS_LOCAL void require_uniform_forced_family_history(const Solver::Mesh& mesh,
    const Solver::Vector& force, const Solver::Diagnostics& stats, const std::optional<ForcedFamilyInterval>& interval);
SIMPLEFLUID_SOLVERS_LOCAL void require_uniform_restart_kinetic_diagnostics(
    const Solver::Mesh& mesh, const Solver::Diagnostics& statistics);
SIMPLEFLUID_SOLVERS_LOCAL void validate_restart_linear_diagnostics(
    const QbmmModelOptions& model, const Solver::Diagnostics& statistics);
SIMPLEFLUID_SOLVERS_LOCAL void require_uniform_restart_linear_diagnostics(
    const Solver::Mesh& mesh, const Solver::Diagnostics& statistics);
SIMPLEFLUID_SOLVERS_LOCAL void canonicalize_restart_kinetic_closure(
    const Solver::Options& options, const Solver::Mesh& mesh, Solver::CellState& cell);
SIMPLEFLUID_SOLVERS_LOCAL void validate_restart_fourier_uncertainty(const Solver::Diagnostics& statistics);
SIMPLEFLUID_SOLVERS_LOCAL void require_uniform_restart_fourier_uncertainty(
    const Solver::Mesh& mesh, const Solver::Diagnostics& statistics);
SIMPLEFLUID_SOLVERS_LOCAL void validate_restart_physics(const Solver::Mesh& mesh, const Solver::Options& options,
    Solver::State& state, std::span<const double> face_flux, std::optional<RestartPlanarWalls> planar = {},
    bool initialize_kinetic = false);
SIMPLEFLUID_SOLVERS_LOCAL void require_uniform_restart_wall_ledger(
    const Solver::Mesh& mesh, const Solver::Diagnostics& statistics);
SIMPLEFLUID_SOLVERS_LOCAL void require_uniform_restart_wall_interval(
    const Solver::Mesh& mesh, const std::optional<PlanarWallInterval>& interval);
SIMPLEFLUID_SOLVERS_LOCAL void validate_planar_restart_force_interval(const Solver::Vector& force,
    const Solver::Diagnostics& diagnostics, const Solver::State& state,
    const std::optional<ForcedFamilyInterval>& forced, const std::optional<PlanarWallInterval>& wall);
SIMPLEFLUID_SOLVERS_LOCAL void require_uniform_restart_state(
    const Solver::Mesh& mesh, const Solver::State& state, std::uint64_t generation);

} // namespace SimpleFluid::Reacting::qbmm_restart_detail

#include "solvers/details/qbmm_restart/Diagnostics.ipp"
