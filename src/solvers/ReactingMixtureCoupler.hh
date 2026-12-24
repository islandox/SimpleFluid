/** @file ReactingMixtureCoupler.hh
 * @brief External transactional reaction controller for conservative low-Mach mixture flow.
 */
#pragma once
#include "MoM/EqmomPopulationEvents.hh"
#include "MoM/QbmmPopulationEvents.hh"
#include "equations/BubblePopulationKinetics.hh"
#include "equations/PlanarFreeSurfaceClosure.hh"
#include "equations/ReactionMechanism.hh"
#include "solvers/LowMachHeightTiming.hh"
#include "solvers/LowMachMixtureSolver.hh"
#include "solvers/MixtureFaceTransport.hh"
#include "solvers/ThermalStepParticipant.hh"
#include "utils/export_helper.hh"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace reacting_surface_detail
{
struct Checkpoint;
}
namespace reacting_vessel_thermal_detail
{
class ReactingVesselThermal;
}
namespace reacting_coupled_restart_detail
{
struct SIMPLEFLUID_SOLVERS_LOCAL Access;
}
/** One physical energy/transport phase mapped to distinct chemical compartments.
 * Liquid and Dissolved species share one physical liquid phase. For liquid,
 * species_phases explicitly chooses the inventory for each catalog entry.
 * Gas phases use phase for every species and population for a dispersed bin.
 */
struct MixturePhaseBinding
{
    SpeciesPhase phase = SpeciesPhase::Liquid;
    std::string population;
    std::vector<SpeciesPhase> species_phases;
};

struct CoupledReactionContext
{
    ReactionContext reaction;
    const LowMachMixtureSolver::CellState& thermodynamic_trial; ///< Trial T/p, with actual transported composition.
    std::size_t owned_cell = 0;
    const LowMachMixtureSolver::TransportCellInventory& transported; ///< Pre-source moles/U/work-volume packet.
};

/** Pure local number-law input. post_material is the ACTUAL predecessor stage state.
 * Candidate T/p is only a guess; no absent phase temperature is invented for this law.
 * transported carries actual Nadv; thermodynamic_guess.phase_numbers is reconstructed from it.
 */
struct MixturePopulationEventContext
{
    const SpeciesCatalog& catalog;
    const CellSpeciesState& post_material;
    const LowMachMixtureSolver::TransportCellInventory& transported;
    const LowMachMixtureSolver::CellState& thermodynamic_guess;
    const LowMachMixtureSolver::SourceStageMetadata& stage;
    std::size_t owned_cell = 0;
    double time_step = 0;
};
/** Immutable metadata and MPI-free supplied event law. No material/energy transfer is inferred. */
struct MixturePopulationEventProvider
{
    const std::string identity;
    const std::uint64_t revision = 1, schema_fingerprint = 0;
    const std::function<std::vector<BubbleGasPhysics::PopulationNumberEvent>(const MixturePopulationEventContext&)>
        evaluate;
    /** Explicit scope when coexisting with QBMM. An empty list retains the count-only controller convention. */
    const std::vector<std::string> populations{};
};

struct MixtureQbmmContext
{
    const QbmmPopulationSchema& family;
    std::size_t phase, owned_cell;
    const QbmmQuadrature& quadrature;      ///< Predecessor family at the current source substep.
    const CellSpeciesState& material;      ///< Actual predecessor of this material stage.
    std::span<const double> phase_volumes; ///< EOS occupied m3/cell, summed over solved capillary nodes when active.
    std::span<const PhaseThermalState> phases;
    const LowMachMixtureSolver::SourceStageMetadata& stage;
    double time_step, accepted_time; ///< Duration and absolute start of this source substep.
    const QbmmLawInputs* law_inputs = nullptr; ///< Frozen SI values for this exact source evaluation.
};

/** Pure integrated local law. Captures must be immutable and evaluation must be deterministic and MPI-free. */
struct MixtureQbmmLaw
{
    const QbmmLawMetadata metadata;
    const std::function<std::vector<QbmmEventOperation>(const QbmmLawInputs&)> evaluate;
};

struct MixtureQbmmFamilyInput
{
    const QbmmPopulationSchema& family;
    std::size_t phase;
    const QbmmLawInputs& law_inputs;
    std::span<const QbmmApplicabilityEvaluation> applicability; ///< Declared population laws in schema order.
    bool events_allowed; ///< Families with only population-dependent source laws return an empty row at absence.
};

/** All bound families share this actual predecessor, including any absent family rows.
 * The inputs are in stable population-name order and remain valid for the callback.
 * Each row also identifies its native physical phase slot.
 */
struct MixtureQbmmJointContext
{
    std::span<const MixtureQbmmFamilyInput> families;
    const CellSpeciesState& material;
    std::size_t owned_cell;
    const LowMachMixtureSolver::SourceStageMetadata& stage;
    double time_step, accepted_time; ///< Duration and absolute start of this source substep.
};

/** Integrated local allocation law. Its optional material slots use pressure-conditioned donor enthalpy.
 * Capillary slots require a partial enthalpy law on the family for either direction, including product audits.
 * Accepted capillary steps retain their original atom allocations and endpoints for pressure replay.
 * A family without population-law declarations retains the existing integrated callback scope, including birth
 * from absence. With declarations, a callback at absence requires a contract that does not require a population.
 */
struct MixtureQbmmProvider
{
    const ThermalLawIdentity metadata;
    const std::shared_ptr<const InterphaseConfiguration> transfers;
    const std::function<std::vector<QbmmEventOperation>(const MixtureQbmmContext&)> evaluate;
    const std::vector<std::shared_ptr<const MixtureQbmmLaw>> laws{}; ///< Ordered, additionally supplied local laws.
    /** Deterministic, MPI-free alternative to the per-family evaluators.
     * Called once per local source or error-check substep.
     * Return one event row per input family. All gross debits reserve the shared predecessor inventory.
     */
    const std::function<std::vector<std::vector<QbmmEventOperation>>(const MixtureQbmmJointContext&)> evaluate_joint{};
};

/** The actual material predecessor of one sectional source stage at the current trial temperature and pressure. */
struct MixtureEqmomContext
{
    const EqmomPopulationSchema& family;
    std::size_t phase, owned_cell;
    const CellSpeciesState& material;
    const EqmomPopulationState& population;
    const EqmomQuadratureRule& quadrature;
    std::span<const double> phase_volumes;
    std::span<const PhaseThermalState> phases;
    const LowMachMixtureSolver::SourceStageMetadata& stage;
    double time_step, accepted_time;
    /** Occupied family at the current rate temperature and carrier pressure, in quadrature order.
     * Null for a vacant or common-pressure family. Valid only during evaluate. Copy any needed
     * values into the returned event laws, including when using detached execution.
     */
    const EqmomCapillaryFamilyState* capillary = nullptr;
};

/** An external receiving reservoir needs only its identity. Donors also supply an intrinsic caloric state. */
struct MixtureEqmomReservoir
{
    std::string identity;
    std::shared_ptr<const MixtureThermodynamics> donor_eos;
    std::shared_ptr<const PartialMolarEnthalpyLaw> donor_enthalpy;
    std::vector<double> donor_mole_fractions;
    std::optional<double> donor_temperature_K;
};

/** Deterministic, MPI-free kinetics evaluated once per family and source corrector.
 * The controller stamps the family, time interval and cell volume on the returned batch.
 * Captured rate laws and immutable thermodynamic providers must outlive their evaluations.
 */
struct MixtureEqmomProvider
{
    enum class EventExecution
    {
        OwnerOnly,
        DetachedThreadSafe
    };

    const ThermalLawIdentity metadata;
    const std::function<EqmomEventBatch(const MixtureEqmomContext&)> evaluate;
    const std::shared_ptr<const PartialMolarEnthalpyLaw> dissolved_enthalpy{};
    const std::vector<std::shared_ptr<const PartialMolarEnthalpyLaw>> gas_enthalpy{}; ///< EOS-indexed.
    const std::vector<MixtureEqmomReservoir> reservoirs{};
    const std::optional<std::size_t> bulk_gas_phase{}; ///< Explicit ordinary Resolved gas counterpart.
    const std::shared_ptr<const PartialMolarEnthalpyLaw> bulk_gas_enthalpy{};
    /** `evaluate` always runs on the owner. `DetachedThreadSafe` allows a source wave for a single
     * bound family. The owner can prepare multiple cells before executing their events. Returned event
     * callables must be deterministic and independent of the context and live solver state. Invocation,
     * copying and destruction of their captures must be reentrant and MPI-free.
     */
    const EventExecution event_execution = EventExecution::OwnerOnly;
};
/** Exact local supplied events and their raw endpoint replay proof; aligned with physical phases. */
struct MixturePopulationEventReceipt
{
    std::string provider_identity;
    std::uint64_t provider_revision = 0, schema_fingerprint = 0;
    std::vector<BubbleGasPhysics::PopulationNumberEvent> events;
    LowMachMixtureSolver::SourceStageMetadata source_stage;
    // Number-law predecessor and endpoint. Constructive population events are retained by their own receipts.
    std::vector<std::optional<double>> transported_numbers, final_numbers;
    std::vector<double> births, deaths, changes;
};

/** Immutable prescribed closed planar motion. The controller owns the motion lease;
 * target_surface evaluates once per preview on accepted time/dt, never during commit or restore.
 * The exact mutable mesh must be the same object bound to the flow solver.
 */
struct MixturePlanarMotionProvider
{
    const std::shared_ptr<LowMachMixtureSolver::Mesh> mesh;
    const PlanarALEMeshMotionOptions options;
    const std::string identity;
    const std::uint64_t revision = 1;
    const std::function<double(double accepted_time, double time_step)> target_surface;
};

/** Vented free-surface closure and accepted or candidate receiver inventory. */
struct MixtureVentedSurfaceDiagnostics
{
    FreeSurfaceDiagnostics surface;
    int height_iterations = 0;
    double geometry_elevation = 0;                                                 ///< Exact staged cap elevation [m].
    std::vector<std::optional<LowMachMixtureSolver::EqmomEscapeReceipt>> receiver; ///< Cumulative, EOS-indexed.
    std::vector<LowMachHeightTiming> height_timings{}; ///< Rank-local flow previews in height order, if requested.
};

/** Immutable vented surface configuration. The vessel top bounds the allowed surface elevation. */
struct MixtureVentedSurfaceOptions
{
    std::shared_ptr<LowMachMixtureSolver::Mesh> mesh; ///< The exact mutable mesh bound to the flow solver.
    PlanarALEMeshMotionOptions motion;
    std::string top_boundary;
    double ambient_pressure = 101325.; ///< [Pa absolute]
    FreeSurfaceVesselOptions vessel;
    FreeSurfaceCouplingOptions coupling;
    double level_absolute_tolerance = 1e-10; ///< [m]
    double level_relative_tolerance = 1e-10;
    int maximum_height_iterations = 20;
    bool escape_eqmom = false; ///< Enable outward escape for all bound sectional EQMOM families.
    /** Optional MPI-free validation of the converged surface and receiver candidate. May reject a preview. */
    std::function<void(const MixtureVentedSurfaceDiagnostics&)> validate_preview;
    /** Intact escape retains the gas energy, volume and impulse at the cap.
     * The carrier supplies the ambient pressure work. Requires escape_eqmom.
     */
    EqmomEscapePolicy eqmom_escape_policy = EqmomEscapePolicy::CapillaryFree;
    bool collect_height_timings = false; ///< Report local stage times and work without adding timing collectives.
    /** Nested only. CoupledPicard always transfers admissible guesses within the preview. */
    bool warm_start_height_iterations = false;
    enum class HeightCoupling
    {
        Nested,       ///< Converge each provisional height independently.
        CoupledPicard ///< Update the height inside the shared flow/source iteration budget.
    };
    HeightCoupling height_coupling = HeightCoupling::Nested;
};

/** Kinetics-only local input. Configured slots/laws are immutable; callback returns amounts only. */
struct MixtureInterphaseContext
{
    const SpeciesCatalog& catalog;
    const CellSpeciesState& post_faces;
    const LowMachMixtureSolver::TransportCellInventory& transported;
    const LowMachMixtureSolver::CellState& thermodynamic_guess;
    const LowMachMixtureSolver::SourceStageMetadata& source_stage;
    std::size_t owned_cell = 0;
    double time_step = 0, accepted_time = 0;
    std::optional<ReactionLocation>
        location; ///< Shared source-location prerequisite; actual trial geometry, never algebraic row identity.
};
struct MixtureInterphaseEventProvider
{
    const ThermalLawIdentity metadata;
    const std::shared_ptr<const InterphaseConfiguration> configuration;
    const std::function<std::vector<std::vector<double>>(const MixtureInterphaseContext&)> integrate;
};

struct VesselThermalPortableSerializer
{
    std::string identity;
    std::uint64_t revision = 1;
    std::function<std::vector<std::byte>()> serialize;
    std::function<void(std::span<const std::byte>)> restore;
};

struct MixtureVesselThermalOptions
{
    SP<ThermalStepParticipant<DefaultTpetraTypes>> participant;
    std::size_t recipient_phase = 0; ///< Physical phase receiving -Q_f; must be PhaseRole::BulkLiquid.
    double minimum_relaxation = 0.1; ///< Safeguarded lower bound in (0, 1] for stiff boundary damping.
    std::optional<VesselThermalPortableSerializer> portable_serializer;
};

struct MixtureVesselThermalDiagnostics
{
    std::string configuration_signature;
    std::size_t recipient_phase = 0;
    double interval_start_s = 0;
    double time_step_s = 0;
    std::uint64_t geometry_epoch = 0;
    int evaluations = 0;
    double maximum_residual = 0;
    double outward_energy_j = 0;   ///< MPI global signed outward joules from fluid to wall.
    double fluid_heat_added_j = 0; ///< MPI global signed joules applied to fluid recipient phase (-outward_energy_j).
    std::size_t local_active_faces = 0;
    std::size_t global_active_faces = 0;
    bool operator==(const MixtureVesselThermalDiagnostics&) const = default;
};

struct ReactingMixtureOptions
{
    std::shared_ptr<const ReactionMechanism> mechanism;
    std::vector<MixturePhaseBinding> phases;
    std::string source_identity;
    std::uint64_t source_revision = 1; ///< Immutable source law revision, identical on every rank.
    std::function<ReactionSourceInput(const CoupledReactionContext&, double)> source;
    /** Optional distribution of external plus chemical heat over physical phases [J].
     * The ledger permits explicit zero-sum allocation for cross-phase reactions.
     * Separate-temperature cross-phase reactions require this callback.
     * The returned sum must equal the supplied amount; material transfer energy
     * is assigned separately to its declared recipient compartment.
     */
    std::function<std::vector<double>(double, const SpeciesSourceLedger&, const LowMachMixtureSolver::CellState&)>
        partition_heat;
    std::size_t liquid_phase = 0;
    std::size_t heat_phase = 0;
    int maximum_correctors = 20; ///< Maximum evaluations in the shared transport/source fixed point.
    double source_relative_tolerance = 1e-8;
    ReactionAdvanceOptions integration;
    /** Explicit ordered same-carrier face stages after pure chemistry.
     * Every stage consumes its actual predecessor state; user laws are MPI-free.
     */
    std::vector<MixtureFaceTransportOptions> face_transport;
    std::shared_ptr<const MixturePopulationEventProvider>
        population_events;                                            ///< Optional explicit post-face number law.
    std::shared_ptr<const MixturePlanarMotionProvider> planar_motion; ///< Optional prescribed closed planar ALE.
    std::shared_ptr<const MixtureInterphaseEventProvider>
        interphase; ///< Frozen material amounts before explicit number law.
    std::shared_ptr<const MixtureQbmmProvider> qbmm_population;
    /** Uniform acceleration in m/s². Each acceleration-dependent node-slip law must bind this vector.
     * Forced explicit transport and the admitted forced planar implicit modes use balanced pressure
     * for any engaged vector, including zero.
     * Cylindrical kinetic transport requires exactly zero transverse components.
     */
    std::optional<LowMachMixtureSolver::Vector> body_acceleration;
    double qbmm_source_substep_relative_tolerance = 0.; ///< Zero retains the single source stage.
    std::size_t qbmm_source_maximum_substeps = 64;
    std::shared_ptr<const MixtureEqmomProvider> eqmom_population;
    std::optional<EqmomSubstepControls> eqmom_substep_controls; ///< Disengaged uses a single source step.
    bool eqmom_retain_substep_schedule = true; ///< Reuse the verified partition within the current preview.
    std::shared_ptr<const MixtureVentedSurfaceOptions> vented_surface; ///< Exclusive with prescribed planar motion.
    std::shared_ptr<const MixtureVesselThermalOptions> vessel_thermal;
};

class SIMPLEFLUID_SOLVERS_EXPORT ReactingMixtureCoupler
{
public:
    struct Diagnostics
    {
        int correctors = 0; ///< Whole step for CoupledPicard, retained height for Nested.
        std::vector<double> reaction_extents; ///< MPI signed totals, mol/reaction for this accepted interval.
        std::vector<double> forward_reaction_extents, reverse_reaction_extents; ///< Nonnegative gross accepted extents.
        double chemical_heat = 0, external_heat = 0, transfer_energy = 0, external_mass = 0;
        double net_thermal_energy = 0; ///< MPI sum of final applied phase packets with local compensation, J.
        std::vector<double> population_births, population_deaths,
            population_number_changes; ///< Global per-phase counts.
        LowMachMixtureSolver::Diagnostics flow;
        std::size_t maximum_qbmm_source_substeps = 0;
        std::size_t qbmm_source_substep_retries = 0;
        std::optional<MixtureVentedSurfaceDiagnostics> vented_surface;
        std::optional<MixtureVesselThermalDiagnostics> vessel_thermal;
    };
    class Trial
    {
    public:
        [[nodiscard]] const LowMachMixtureSolver::State& state() const;
        [[nodiscard]] const Diagnostics& diagnostics() const;
        /** Chemistry and declared reservoir ledgers; internal face packets remain distinct private receipts. */
        [[nodiscard]] const std::vector<SpeciesSourceLedger>& local_sources() const;
        [[nodiscard]] const LowMachMixtureSolver::QbmmSourceCells& local_qbmm_sources() const;
        [[nodiscard]] const std::shared_ptr<const eqmom_native_detail::SourceBatch>& eqmom_source_receipt() const;
        [[nodiscard]] const std::vector<MixturePopulationEventReceipt>& local_population_events() const;
        [[nodiscard]] const std::shared_ptr<const PressureConditionedThermalBatch>& interphase_receipt() const;
        [[nodiscard]] std::span<const PressureConditionedThermalEvaluation> final_thermal_evaluations() const;
        [[nodiscard]] const LowMachMixtureSolver::TransportSnapshot& transport_snapshot() const;
        /** Rates used by native phase transport before this trial's material and thermal sources. */
        [[nodiscard]] std::span<const LowMachMixtureSolver::PhaseFaceTransport> owned_phase_transport() const;

    private:
        friend class ReactingMixtureCoupler;
        struct SIMPLEFLUID_SOLVERS_LOCAL Data;
        std::shared_ptr<const Data> d;
    };
    class Checkpoint
    {
        friend class ReactingMixtureCoupler;
        const ReactingMixtureCoupler* owner = nullptr;
        LowMachMixtureSolver::Checkpoint flow;
        Diagnostics diagnostics;
        std::shared_ptr<const reacting_surface_detail::Checkpoint> vented_surface;
        SP<const ThermalStepParticipant<DefaultTpetraTypes>::State> vessel_thermal;
    };

    /** Retains shared ownership and exclusively leases advancement of an initialized solver.
     * Source callbacks are deterministic, MPI-free and have no external mutable history.
     * Each source evaluation consumes the current conservative transport snapshot.
     * Commit and restore never evaluate a source; ledgers belong to its exact final receipt.
     * All methods except const queries are collective on the solver mesh communicator.
     */
    ReactingMixtureCoupler(std::shared_ptr<LowMachMixtureSolver> solver, ReactingMixtureOptions options);
    ~ReactingMixtureCoupler();
    ReactingMixtureCoupler(const ReactingMixtureCoupler&) = delete;
    ReactingMixtureCoupler& operator=(const ReactingMixtureCoupler&) = delete;
    [[nodiscard]] Trial preview(double time_step);
    void commit(const Trial& trial);
    Diagnostics advance(double time_step);
    [[nodiscard]] Checkpoint checkpoint() const;
    void restore(const Checkpoint& checkpoint);
    /** Collectively encode a partition-local QBMM image using the configured controller and motion, if present. */
    [[nodiscard]] std::vector<std::byte> serialize_qbmm_restart() const;
    /** Collectively restore native QBMM state and archived diagnostics. For native-only images, the controller
     * corrector count is zero and the source vectors are empty, alongside the restored flow diagnostics.
     */
    void restore_qbmm_restart(std::span<const std::byte> payload);
    /** Collectively encode a v14 partition-local coupled multiphysics restart shard. */
    [[nodiscard]] std::vector<std::byte> serialize_coupled_restart() const;
    /** Collectively preflight and restore a v14 coupled multiphysics restart shard. */
    void restore_coupled_restart(std::span<const std::byte> payload);
    /** Migrate a native count-only checkpoint using this controller's force configuration and lease. */
    void restore_qbmm_checkpoint(const LowMachMixtureSolver& previous, const LowMachMixtureSolver::Checkpoint& saved,
        const LowMachMixtureSolver::QbmmInitialization& initialization);
    [[nodiscard]] const std::shared_ptr<LowMachMixtureSolver>& solver() const noexcept;
    [[nodiscard]] const Diagnostics& diagnostics() const noexcept;
    /** Collective QBMM reporting on the solver communicator for the accepted state or a live trial. */
    [[nodiscard]] LowMachMixtureSolver::QbmmReport qbmm_report() const;
    [[nodiscard]] LowMachMixtureSolver::QbmmReport qbmm_report(const Trial& trial) const;

private:
    friend struct reacting_coupled_restart_detail::Access;
    SIMPLEFLUID_SOLVERS_LOCAL LowMachMixtureSolver::QbmmReport qbmm_report_impl(const Trial* trial) const;
    struct SIMPLEFLUID_SOLVERS_LOCAL Implementation;
    std::unique_ptr<Implementation> d;
};
} // namespace SimpleFluid::Reacting
