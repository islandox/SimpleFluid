/** @file LowMachEqmom.hh
 * @brief Native multi-segment EQMOM solver transport and checkpoints.
 */
#pragma once

#include "equations/EqmomCapillaryThermodynamics.hh"
#include "equations/QbmmPopulationSchema.hh"
#include "solvers/LowMachMixtureSolver.hh"

#include <string_view>

namespace SimpleFluid::Reacting
{
using EqmomMesh = LowMachMixtureSolver::Mesh;
using EqmomFaceField = LowMachMixtureSolver::Traits::scalar_face_type;
using EqmomVector = LowMachMixtureSolver::Vector;
using EqmomPlanarMotion = LowMachMixtureSolver::PlanarMotion;

enum class EqmomTransportScheme : std::uint32_t
{
    NativeImplicit,
    KineticEuler,
    RealizableLinearSSPRK2,
    TvdMc
};

struct EqmomSolverBinding
{
    std::shared_ptr<const EqmomPopulationSchema> schema;
    std::shared_ptr<const MixtureThermodynamics> gas;
    std::shared_ptr<const SurfaceTensionLaw> surface_tension;
    EqmomCapillaryDomainPolicy domain;
    QbmmCapillaryBranchOptions branch;
};

struct EqmomSolverCell
{
    std::vector<double> species_moles;
    double number = 0, internal_energy_J = 0;
    EqmomCompactShapeState shape;
    double advected_material_volume_m3 = 0;
    EqmomVector velocity{};
    std::optional<EqmomVector> drift_velocity;
    double temperature_seed_K = 0, carrier_pressure_pa = 0;
};

struct EqmomSolverState
{
    EqmomSolverBinding binding;
    std::vector<EqmomSolverCell> cells; ///< Native owned-cell order.
    double time_s = 0;
    std::uint64_t step = 0;
};

struct EqmomSlipSample
{
    EqmomSecondaryPoint point;
    double radius_m, volume_m3, internal_energy_J, absolute_pressure_pa;
    double temperature_K = 0;       ///< Recovered common gas temperature, supplied by kinetic advancement.
    double gas_volume_fraction = 0; ///< Recovered family EOS volume divided by stage bulk volume.
};

struct EqmomSolverOptions
{
    EqmomTransportScheme scheme = EqmomTransportScheme::NativeImplicit;
    bool use_supplied_drift = false; ///< Use the prescribed cell drift when no kinetic sample law is supplied.
    double kinetic_cfl = .9, linear_cfl = .5;
    std::size_t max_substeps = 4096;
    std::function<EqmomVector(const EqmomSlipSample&, const EqmomSolverCell&)> slip;
    /** Certified total outward rate along a donor-oriented stage area, including any interior relative carrier rate. */
    std::function<double(std::size_t, const EqmomVector&)> continuous_normal_speed_bound;
    /** Optional prescribed endpoint pressure, in owned-cell order. The cell's pressure is the accepted pressure. */
    std::span<const double> planar_carrier_pressures_pa{};
};

struct EqmomSolverPacket
{
    std::vector<double> species_moles;
    EqmomExpandedMoments moments;
    double internal_energy_J = 0, material_volume_m3 = 0, mass_kg = 0;
    std::array<double, 3> momentum{}, drift_momentum{};
};

struct EqmomSolverFace
{
    EqmomSolverPacket forward, backward; ///< Integrated in canonical owner orientation.
};

struct EqmomAdvancementResult
{
    EqmomSolverState state;
    std::vector<EqmomSolverFace> owned_faces;
    std::vector<double> mechanical_work_J; ///< Owned cell order for planar advancement.
    std::vector<double> substep_durations_s;
    double maximum_cfl = 0, maximum_balance_residual = 0, maximum_stored_matrix_residual = 0;
    std::size_t euler_stages = 0, sweeps = 0, limited_donors = 0, retained_limited_donors = 0, returned_packets = 0;
};

struct EqmomPlanarEscapeResult
{
    EqmomAdvancementResult advance;
    /** Owned rows of the designated cap, including zero packets. The forward packet is the integrated escape. */
    std::vector<std::size_t> top_face_rows;
};

/** Identity of the immutable caller providers and intended continuation scheme. */
struct EqmomRestartBinding
{
    EqmomTransportScheme scheme = EqmomTransportScheme::NativeImplicit;
    bool use_supplied_drift = false;
    double time_step_s = 0;
    std::string eos_identity;
    /** Include the outlet policy and cap name for planar escape continuation. */
    std::string transport_identity;
    std::string motion_identity;
    std::uint64_t eos_revision = 1, transport_revision = 1, motion_revision = 1;
};

struct EqmomLegacyCell
{
    std::vector<double> species_moles;
    double number = 0, internal_energy_J = 0;
    QbmmShapeState shape;
    double advected_material_volume_m3 = 0;
    EqmomVector velocity{};
    std::optional<EqmomVector> drift_velocity;
    double temperature_seed_K = 0, carrier_pressure_pa = 0;
    std::vector<QbmmAtom> pivots; ///< Optional certified atoms in the legacy mass scale.
};

struct EqmomSegmentCellReport
{
    EqmomInversionStatus status = EqmomInversionStatus::Empty;
    std::vector<double> moments;
    EqmomCapillaryGeometry geometry;
    double maximum_relative_residual = 0, minimum_stability_margin = 0;
    double eos_volume_m3 = 0, area_m2 = 0;
};

struct EqmomOwnedCellReport
{
    std::vector<EqmomSegmentCellReport> segments;
    double eos_volume_m3 = 0, advected_material_volume_m3 = 0, volume_defect_m3 = 0, temperature_K = 0;
};

struct EqmomSegmentGlobalReport
{
    /** In order Empty, Dirac, EndpointDirac, AtomicPair, OneKernel, TwoKernels, ThreeKernels. */
    std::array<unsigned long long, 7> status_counts{};
    std::vector<double> moments;
    double number = 0, mass_kg = 0, eos_volume_m3 = 0, area_m2 = 0;
    double maximum_relative_residual = 0, minimum_stability_margin = 0;
};

struct EqmomStateReport
{
    std::vector<EqmomOwnedCellReport> owned_cells;
    std::vector<EqmomSegmentGlobalReport> segments;
    std::vector<double> species_moles;
    double number = 0, mass_kg = 0, internal_energy_J = 0, eos_volume_m3 = 0, advected_material_volume_m3 = 0;
    double minimum_stability_margin = 0, maximum_relative_residual = 0;
    double moment_mass_kg = 0; ///< Sum of the reported segment kg contractions.
};

/** Collective advance on the carrier field's fixed mesh. The input state remains borrowed. */
[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT EqmomAdvancementResult advance_eqmom_fixed(const EqmomFaceField& carrier,
    const EqmomSolverState& state, double duration_s, const EqmomSolverOptions& options = {});

/** A prescribed planar step. Supply owner-oriented, time-averaged absolute carrier fluxes, including wall motion.
 * The geometry is accepted together with the returned state only after transport and pressure-work recovery succeed.
 */
[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT EqmomAdvancementResult advance_eqmom_planar_ale(
    const EqmomFaceField& absolute_carrier, const EqmomSolverState& state, EqmomPlanarMotion& motion,
    double target_surface, double duration_s, const EqmomSolverOptions& options = {});

/** Prescribed planar SSPRK2 or kinetic Euler step with an absorbing upper cap identified by its native boundary name.
 * The complete cap must face in the positive motion-axis direction. Supply a capillary-free family,
 * absolute carrier flux equal to the mesh sweep at every exterior face, and a drift model. SSPRK2 uses
 * supplied cell drift. Kinetic Euler accepts either a sample slip law or supplied cell drift.
 * The caller credits the accepted cap packets to its gas receiver and checkpoints the receiver inventory.
 */
[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT EqmomPlanarEscapeResult advance_eqmom_planar_ale_with_escape(
    const EqmomFaceField& absolute_carrier, const EqmomSolverState& state, EqmomPlanarMotion& motion,
    double target_surface, double duration_s, std::string_view top_boundary, const EqmomSolverOptions& options);

/** Collective portable, partition-checked archive. Each rank owns one shard, including empty ranks. */
[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT std::vector<std::byte> serialize_eqmom_restart(const EqmomMesh& mesh,
    const EqmomSolverState& state, const EqmomRestartBinding& binding, const EqmomPlanarMotion* motion = nullptr);
SIMPLEFLUID_SOLVERS_EXPORT void restore_eqmom_restart(const EqmomMesh& mesh, std::span<const std::byte> payload,
    EqmomSolverState& receiver, const EqmomRestartBinding& binding, EqmomPlanarMotion* motion = nullptr);

[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT EqmomSolverState migrate_qbmm_to_eqmom(const EqmomMesh& mesh,
    const QbmmPopulationSchema& legacy, std::span<const EqmomLegacyCell> cells, const EqmomSolverBinding& target);

[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT EqmomStateReport report_eqmom_state(
    const EqmomMesh& mesh, const EqmomSolverState& state);
} // namespace SimpleFluid::Reacting
