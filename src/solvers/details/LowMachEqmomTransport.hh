/** @file LowMachEqmomTransport.hh
 * @brief Private fixed-grid and prescribed planar transport operators for one EQMOM family.
 */
#pragma once

#include "MoM/quadratures/EqmomBetaReduction.hh"
#include "solvers/details/LowMachEqmomState.hh"

namespace SimpleFluid::Reacting::transport_consistency_detail
{
struct SIMPLEFLUID_SOLVERS_LOCAL BatchedWorkspace;
}

namespace SimpleFluid::Reacting::eqmom_transport_detail
{
struct SIMPLEFLUID_SOLVERS_LOCAL EqmomDirectionalPacket
{
    std::vector<double> channels; ///< Integrated in this direction over the requested time interval.
    double material_volume_m3 = 0, mass_kg = 0;
    std::array<double, 3> momentum{}, drift_momentum{};
    double carrier_material_volume_m3 = 0; ///< Signed along this packet's direction, when requested.
};

struct SIMPLEFLUID_SOLVERS_LOCAL EqmomFaceReceipt
{
    EqmomDirectionalPacket forward, backward; ///< Canonical mesh-owner orientation.
    double integrated_theta = 0, integrated_slip_volume_m3 = 0;
};

struct SIMPLEFLUID_SOLVERS_LOCAL EqmomTransportResult
{
    EqmomTransportFieldState state;
    std::vector<EqmomFaceReceipt> owned_faces;
    std::vector<double> substep_durations_s;
    std::vector<detail::CompensatedSum<double>> local_reduction_changes;
    double maximum_cfl = 0, maximum_balance_residual = 0, maximum_stored_matrix_residual = 0;
    std::size_t euler_stages = 0, sweeps = 0, limited_donors = 0, retained_limited_donors = 0, returned_packets = 0;
};

// Use the same binary64 ceiling for a stored option and an x87 comparison.
// This is the nearest double to 2e-13.
inline constexpr double eqmom_implicit_tolerance_ceiling = 0x1.c25c268497682p-43;

struct SIMPLEFLUID_SOLVERS_LOCAL EqmomImplicitOptions
{
    double tolerance = eqmom_implicit_tolerance_ceiling;
    std::size_t max_sweeps = 4096;
    bool use_supplied_drift = false; ///< Interpolate the prescribed family drift onto interior faces.
    const EqmomBetaReductionPolicy* beta_reduction = nullptr;
};

struct SIMPLEFLUID_SOLVERS_LOCAL EqmomImplicitWorkspace
{
    std::vector<std::byte> schema_bytes;
    std::shared_ptr<transport_consistency_detail::BatchedWorkspace> buffers;
};

/** Fixed channel layout for all Jacobi residual checks of one implicit solve.
 * Construct in collective local validation. Every rank participates in each reduction.
 */
class SIMPLEFLUID_SOLVERS_LOCAL EqmomImplicitSweepBudget
{
public:
    EqmomImplicitSweepBudget(const Teuchos::Comm<int>& comm, std::size_t channels);
    [[nodiscard]] std::span<detail::CompensatedSum<double>> reset();
    [[nodiscard]] std::array<double, 3> reduce(double balance, double matrix);

private:
    const Teuchos::Comm<int>& d_comm;
    std::vector<detail::CompensatedSum<double>> d_sums;
    std::vector<double> d_local, d_global;
    int d_agreed_count = 0;
};

struct SIMPLEFLUID_SOLVERS_LOCAL EqmomKineticOptions
{
    double cfl = .9;
    std::size_t max_substeps = 4096;
    std::function<Vector(const EqmomTransportSample&, const EqmomFamilyCellState&)> slip;
    /** Optional certified full-support bound on total outward volumetric rate along a donor-outward area vector.
     * Without this callback the CFL applies to the represented active secondary rule.
     */
    std::function<double(std::size_t owned_cell, const Vector& outward_area)> continuous_normal_speed_bound;
    std::optional<EqmomBetaReductionPolicy> beta_reduction{};
};

enum class SIMPLEFLUID_SOLVERS_LOCAL EqmomLinearLimiter
{
    RealizabilityOnly,
    TvdMc
};

struct SIMPLEFLUID_SOLVERS_LOCAL EqmomLinearOptions
{
    double cfl = .5;
    std::size_t max_substeps = 4096;
    EqmomLinearLimiter limiter = EqmomLinearLimiter::RealizabilityOnly;
    bool use_supplied_drift = false;
    const EqmomBetaReductionPolicy* beta_reduction = nullptr;
};

/** The carrier field supplies synchronized, canonical flux (relative to the mesh for a live planar trial).
 * These operators publish a candidate only after all ranks have certified the transport.
 */
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL EqmomTransportResult transport_eqmom_implicit(const Mesh& mesh,
    const Face& carrier, const EqmomTransportFieldState& fields, double duration_s,
    const EqmomImplicitOptions& options = {}, EqmomImplicitWorkspace* workspace = nullptr,
    const EqmomPlanarContext* planar = nullptr);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL EqmomTransportResult transport_eqmom_kinetic(const Mesh& mesh,
    const Face& carrier, const EqmomTransportFieldState& fields, double duration_s,
    const EqmomKineticOptions& options = {}, const EqmomPlanarContext* planar = nullptr);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL EqmomTransportResult transport_eqmom_linear(const Mesh& mesh,
    const Face& carrier, const EqmomTransportFieldState& fields, double duration_s,
    const EqmomLinearOptions& options = {}, const EqmomPlanarContext* planar = nullptr);
} // namespace SimpleFluid::Reacting::eqmom_transport_detail
