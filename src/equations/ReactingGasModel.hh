/**
 * @file ReactingGasModel.hh
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Schema-owned finite reacting gas fields and named populations.
 * @version 0.1
 * @date 2026-07-21
 *
 * @copyright Copyright (c) 2026
 *
 */
#pragma once

#include "MoM/quadratures/EqmomMoments.hh"
#include "utils/export_helper.hh"

#include "geometry/MeshConcepts.hh"

#include "FVM/TransportSystem.hh"
#include "equations/BoussFiniteVapor.hh"
#include "equations/BoussinesqModel.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/ReactingGasProperties.hh"
#include "equations/SpeciesInventoryHistory.hh"
#include "fields/FaceField.hh"
#include "fields/MeshFieldTraits.hh"
#include "dataclass/LinearSolverOptions.hh"

#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace SimpleFluid
{
namespace Reacting
{
struct EqmomPopulationAdvance;
}
namespace Reacting::eqmom_source_detail
{
struct SubstepSchedule;
struct BoussinesqSourceReceipts;
class EqmomNodePreview;
}
namespace BubbleGasPhysics
{
struct PopulationNumberState;
struct PopulationCondition;
struct MultispeciesPopulationResult;
} // namespace BubbleGasPhysics
template<TpetraTypePack Pack> class SIMPLEFLUID_SOLVERS_EXPORT MultiphysicsSolverCoupler;
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
class SIMPLEFLUID_SOLVERS_EXPORT ReactingGasTransportDriver;
/** Local elapsed times; reduce across ranks when exporting diagnostics. */
struct ReactingTransportWork
{
    int skipped = 0;
    int solves = 0;
    int iterations = 0;
    int assemblies = 0;
    double assembly_seconds = 0;
    double solve_seconds = 0; ///< Includes preconditioner setup and residual checks.
    double total_seconds = 0;
};

/** @brief Aggregate multi-RHS transport metrics across CarrierTransportPlan OperatorGroups. */
struct ReactingTransportMultiRhsStatistics
{
    std::size_t operator_groups = 0;
    std::size_t transported_columns = 0;
    std::size_t active_columns = 0;
    std::size_t matrix_assemblies = 0;
    std::size_t preconditioner_builds = 0;
    std::size_t operator_apply_calls = 0;
    std::size_t operator_column_applies = 0;
    std::size_t max_batch_width = 0;
    std::size_t batched_krylov_solves = 0;
    std::size_t column_serial_solves = 0;
    std::size_t single_rhs_solves = 0;
    int batch_krylov_iterations = 0;
    int column_serial_iterations = 0;
    double matrix_assembly_seconds = 0.0;
    double preconditioner_setup_seconds = 0.0;
    double linear_solve_seconds = 0.0;
    double residual_check_seconds = 0.0;
    double pack_unpack_seconds = 0.0;
    double consistency_repair_seconds = 0.0;
    std::size_t explicit_substeps = 0;
    double max_cfl = 0.0;
    std::size_t upstream_returned_packets = 0;
};

/** @brief Envelope of coefficients evaluated for active large populations. */
struct BubbleMassTransferStepStatistics
{
    long long evaluations = 0;
    long long low_peclet_evaluations = 0;
    long long fit_evaluations = 0;
    // Each member is independently minimized or maximized. These are not
    // necessarily two physical states from the same cell.
    BubbleGasPhysics::BubbleMassTransferResult minimum;
    BubbleGasPhysics::BubbleMassTransferResult maximum;
};

/**
 * @brief Per-step global diagnostics from a reacting gas update.
 *
 * @tparam Scalar Floating-point scalar type used by the solver fields.
 */
template<class Scalar> struct ReactingGasStepStatistics
{
    Scalar void_volume = {};
    int maximum_subcycles = 0;
    int pressure_floor_cells = 0;
    LinearSolveSummary transport_linear;
    std::array<ReactingTransportWork, 5>
        transport_work; ///< Reused scalar/number operator slots, not species identities.
    ReactingTransportMultiRhsStatistics transport_multi_rhs;
    double gas_update_seconds = 0;
};

/**
 * @brief Schema-owned reacting gas model.
 *
 * @tparam Pack Tpetra type pack used for mesh, field, and communicator types.
 */
template<TpetraTypePack Pack = DefaultTpetraTypes,
         SimpleFluid::MeshType MeshType = MeshHandle<Pack>>
class SIMPLEFLUID_EQUATIONS_EXPORT ReactingGasModel
{
public:
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using mesh_type = MeshType;
    using field_traits = MeshFieldTraits<Pack, mesh_type>;
    using field_type = typename field_traits::scalar_cell_type;
    using velocity_field_type = typename field_traits::vector_cell_type;
    using face_flux_field_type = typename field_traits::scalar_face_type;
    using material_type = MaterialPropertyFields<Pack, mesh_type>;
    using statistics_type = ReactingGasStepStatistics<scalar_type>;

    /** Accepted fixed-reference source receipts in owned-cell order; restored with the model snapshot. */
    const std::vector<Reacting::BoussAcceptedReceipt>& bouss_receipts() const noexcept { return d_bouss_receipts; }
    /** True when the authoritative inventories use the declared general species schema. */
    bool species_enabled() const noexcept { return static_cast<bool>(d_options.reaction_mechanism); }
    /** Collective atomic initialization, one extensive state and optional population-count vector per owned cell.
     * Counts use options().population_ids order. All configured populations must be declared in each cell state.
     * Zero-owner ranks supply empty spans and participate in the same validations/imports.
     */
    void initialize_species(std::span<const Reacting::CellSpeciesState> states,
        std::span<const std::vector<double>> population_numbers = {});
    const field_type& species_field(
        Reacting::SpeciesId id, Reacting::SpeciesPhase phase, std::string_view population = {}) const;
    /** Stored fields are mol/m3 current bulk volume; this conversion restores extensive mol/cell exactly once. */
    Reacting::CellSpeciesState cell_species_state(local_ordinal_type cell, double bulk_volume) const;
    Reacting::CellSpeciesState cell_species_state(local_ordinal_type cell) const;
    const field_type& population_number_field(std::string_view population) const;
    scalar_type global_species_moles(Reacting::SpeciesId species) const;
    /** Nonadvancing EOS refresh: no source evaluation, number/species transport or ledger publication. */
    void refresh_species_thermodynamics(scalar_type time, const field_type& temperature,
        const field_type& gauge_pressure, const velocity_field_type& velocity, const material_type& material);
    const std::vector<Reacting::SpeciesSourceLedger>& source_ledgers() const noexcept
    {
        return d_species_source_ledgers;
    }
    const std::vector<Reacting::SpeciesSourceLedger>& population_ledgers() const noexcept
    {
        return d_species_population_ledgers;
    }
    const std::vector<Reacting::SpeciesSourceLedger>& escape_ledgers() const noexcept
    {
        return d_species_escape_ledgers;
    }
    const Reacting::SpeciesEventReceipt& species_event_receipt() const noexcept { return d_species_event_receipt; }
    /** Actual count escape from the same canonical population-number FV solve, not inferred from molar escape.
     * Published only with the common accepted step receipt; initialization and rollback carry their exact identity.
     */
    const Reacting::PopulationNumberEscapeReceipt& population_escape_receipt() const noexcept
    {
        return d_population_escape_receipt;
    }
    /** Globally reduced catalog-ordered accepted histories; no query advances a counter. */
    const std::vector<Reacting::SpeciesInventoryHistory>& species_histories() const noexcept
    {
        return d_species_history.inventory;
    }
    /** Exact accepted step events in fixed compartment-major/catalog order, not differences of cumulative doubles. */
    const std::vector<Reacting::SpeciesCompartmentEvents>& species_step_events() const noexcept
    {
        return d_species_history.step;
    }
    const std::vector<Reacting::SpeciesSubsetSourceChange>& species_subset_source_changes() const noexcept
    {
        return d_species_history.subset_step;
    }
    /** Actual transport escape only. Supplied enthalpy/momentum traces do not debit an owned phase-energy ledger. */
    const std::vector<Reacting::SpeciesPhysicalEscapeEvent>& physical_escape_events() const noexcept
    {
        return d_species_history.escape;
    }
    /** Pure collective current Liquid+Dissolved volume at retained T and candidate offset.
     * No source evaluation, field publication or accepted history/pressure changes.
     */
    scalar_type evaluate_liquid_volume(scalar_type candidate_absolute_pressure_offset) const;
    /** Accepted independent external/reaction/transfer thermal allocation in W/m3 bulk, consumed once by controller. */
    const field_type& thermal_source() const noexcept { return d_species_thermal_source; }
    const field_type& material_volume_source() const noexcept { return d_species_material_source; }
    /** Derived from all Liquid+Dissolved components, never an independently advanced mass inventory. */
    const field_type& liquid_mass_density() const noexcept { return d_species_liquid_mass; }
    const field_type& pure_liquid_density() const noexcept { return d_species_liquid_density; }
    scalar_type liquid_volume(local_ordinal_type cell) const { return d_alpha_l.value(cell) * d_mesh->cell_volume(cell); }
    /** Accepted compact shape in owned-cell order, empty for finite populations. */
    [[nodiscard]] std::span<const Reacting::EqmomCompactShapeState> eqmom_shapes() const noexcept;
    /** Opaque complete model snapshot for an ALE outer-step transaction. */
    class StateSnapshot
    {
    private:
        friend class ReactingGasModel;
        const ReactingGasModel* d_owner = nullptr;
        std::uint64_t d_species_generation = 0, d_species_fingerprint = 0, d_geometry_epoch = 0;
        std::uint64_t d_source_configuration_generation = 0;
        std::vector<Reacting::SpeciesSourceLedger> d_species_sources, d_species_populations, d_species_escapes;
        Reacting::history_detail::State d_species_history;
        std::vector<Reacting::BoussAcceptedReceipt> d_bouss_receipts;
        std::vector<Reacting::EqmomCompactShapeState> d_eqmom_shapes;
        Reacting::SpeciesEventReceipt d_species_event_receipt;
        Reacting::PopulationNumberEscapeReceipt d_population_escape_receipt;
        std::vector<std::vector<scalar_type>> d_fields;
        std::vector<local_ordinal_type> d_transport_slip_face_ids;
        std::vector<scalar_type> d_transport_slip_face_values;
        std::vector<scalar_type> d_transport_carrier_face_values;
        std::vector<scalar_type> d_transport_liquid_face_values;
        Reacting::LiquidTransportVolumeReceipt d_liquid_transport_volume_receipt;
        statistics_type d_statistics;
        bool d_history_initialized = false;
        bool d_initial_state_initialized = false;
        scalar_type d_absolute_pressure_offset = {};
    };

    /**
     * @brief Construct a reacting_gas model on a mesh.
     */
    explicit ReactingGasModel(
        SP<const mesh_type> mesh,
        ReactingGasOptions options = {});

    /**
     * @brief Replace model options and reinitialize dependent fields.
     *
     * A bound transport driver observes this configuration change and resets
     * to the default policy with the configured transport_solver_tolerance.
     */
    void configure(const ReactingGasOptions& options);
    /**
     * @brief Return the active reacting_gas options.
     */
    const ReactingGasOptions& options() const noexcept
    {
        return d_options;
    }
    /**
     * @brief Return the selected reacting_gas model family.
     */
    ReactingGasMode mode() const noexcept { return d_options.mode; }
    /**
     * @brief True when the model is configured to produce reacting_gas fields.
     */
    bool enabled() const noexcept
    {
        return mode() != ReactingGasMode::Disabled;
    }
    /**
     * @brief True when the model owns alpha_g/alpha_l state directly.
     */
    bool supplies_void_fraction() const noexcept { return enabled(); }

    /**
     * @brief Reconstruct and publish explicitly supplied finite species/count state.
     *
     * The caller supplies every catalog species amount and population number.
     * Derived phase volumes/radii use the actual supplied thermodynamic state.
     * Repeated calls retain state unless force requests explicit reinitialization.
     */
    void initialize_state(
        scalar_type time,
        const field_type& temperature,
        const field_type& gauge_pressure,
        const velocity_field_type& velocity,
        const material_type& material,
        bool force = false);

    /**
     * @brief True after the configured finite state was reconstructed.
     */
    bool initial_state_initialized() const noexcept
    {
        return d_initial_state_initialized;
    }

    /**
     * @brief Model-local gas void field reconstructed or mirrored on advance.
     */
    const field_type& alpha_g() const noexcept { return d_alpha_g; }
    /**
     * @brief Liquid fraction field.
     */
    const field_type& alpha_l() const noexcept { return d_alpha_l; }
    /**
     * @brief Accepted net reconstructed-void source rate.
     */
    const field_type& source_alpha_reaction() const noexcept
    {
        return d_source_alpha_reaction;
    }
    /**
     * @brief Absolute pressure field used by reacting_gas correlations.
     */
    const field_type& absolute_pressure() const noexcept { return d_absolute_pressure; }
    /**
     * @brief Microbubble number-density field.
     */
    const field_type& micro_number_density() const noexcept
    {
        return d_micro_number;
    }
    /**
     * @brief Microbubble gas inventory field.
     */
    const field_type& micro_moles() const noexcept
    {
        return d_micro_moles;
    }
    /**
     * @brief Large-bubble number-density field.
     */
    const field_type& large_number_density() const noexcept
    {
        return d_large_number;
    }
    /**
     * @brief Large-bubble gas inventory field.
     */
    const field_type& large_moles() const noexcept
    {
        return d_large_moles;
    }

    /** EOS-derived unbounded gas-volume fraction used by conservative closure. */
    const field_type& raw_bubble_volume_fraction() const noexcept { return d_alpha_g_raw; }
    /** EOS-derived microbubble contribution before representational bounds. */
    const field_type& raw_microbubble_volume_fraction() const noexcept { return d_alpha_g_micro; }
    /** EOS-derived large-bubble contribution before representational bounds. */
    const field_type& raw_large_bubble_volume_fraction() const noexcept { return d_alpha_g_large; }
    /** Raw bubble fraction after transport and before this step's local kinetics. */
    const field_type& transported_raw_bubble_volume_fraction() const noexcept
    {
        return d_transport_alpha_g_raw;
    }
    /** Slip-volume flux actually paired with the transported bubble state. */
    const face_flux_field_type& transported_bubble_slip_volume_flux() const noexcept
    {
        return d_transport_bubble_slip_volume_flux;
    }
    /** Canonical relative liquid material-volume flux [m3/s], captured from the
     * same post-transport/pre-source donor species packet and supplied EOS.
     * Use only with a matching complete-carrier receipt and geometry epoch.
     */
    const face_flux_field_type& transported_liquid_material_volume_flux() const noexcept
    {
        return d_transport_liquid_material_volume_flux;
    }
    const Reacting::LiquidTransportVolumeReceipt& liquid_transport_volume_receipt() const noexcept
    {
        return d_liquid_transport_volume_receipt;
    }
    /** Carrier part of the same implicit bubble transport face flux. */
    const face_flux_field_type& transported_bubble_carrier_volume_flux() const noexcept
    {
        return d_transport_bubble_carrier_volume_flux;
    }

    [[nodiscard]] StateSnapshot snapshot() const;
    void restore(const StateSnapshot& snapshot);
    /** Refresh reconstruction geometry and discard retained numeric transport state. */
    void refresh_geometry();
    /** Refresh using an optional validated geometry snapshot of this mesh. */
    void refresh_geometry(typename FVM::TransportGeometryCache<mesh_type>::shared_geometry_type geometry);

    /**
     * @brief Current EOS-derived submerged Resolved and Dispersed gas volume before alpha bounds.
     *
     * Species reconstruction validates the total EOS occupancy before publication;
     * this integrates `alpha_g`, including stationary Resolved gas. The population
     * transport diagnostic `alpha_g_raw` contains only Dispersed gas.
     */
    scalar_type global_submerged_bubble_volume() const;
    /** @brief Raw bubble volume hidden by the configured upper alpha bound. */
    scalar_type global_unrepresented_bubble_volume() const;
    /**
     * @brief Re-evaluate raw submerged Resolved and Dispersed gas volume at a pressure offset.
     *
     * The candidate replaces the uniform thermodynamic pressure offset while
     * retaining the accepted reconstructed gauge-pressure variation.  Current
     * temperatures, population number densities, gas moles, the configured
     * surface-tension correlation, and the existing Laplace/EOS radius solve
     * are reused for Dispersed populations. Stationary Resolved gas uses its
     * mixture EOS at the candidate pressure without a bubble Laplace correction.
     * The accepted model fields are not modified.
     */
    scalar_type evaluate_submerged_bubble_volume(scalar_type candidate_absolute_pressure_offset) const;

    /**
     * @brief Lowest offset that keeps every reconstructed pressure valid.
     *
     * The returned collective value accounts for both the configured absolute
     * pressure floor and the most negative accepted gauge-pressure variation.
     * Constant and reconstructed pressure modes are supported.  All ranks in
     * the model communicator must call this query together.
     */
    scalar_type minimum_valid_absolute_pressure_offset() const;

    /** @brief Uniform absolute-pressure offset used by gas thermodynamics. */
    scalar_type absolute_pressure_offset() const noexcept { return d_absolute_pressure_offset; }
    /**
     * @brief Shift the thermodynamic pressure offset and published pressure.
     *
     * Only constant and reconstructed pressure modes support an externally
     * coupled offset.  Reconstructed mode retains every accepted gauge-pressure
     * variation exactly. For initialized species state, every occupied liquid/gas EOS,
     * amount/count pair and gas capacity is validated before publication. Failure
     * preserves pressure, fields and histories. This
     * is a collective operation.
     */
    void set_absolute_pressure_offset(scalar_type pressure_offset);

    /**
     * @brief Diagnostics from the most recent advance call.
     */
    const statistics_type& last_statistics() const noexcept
    {
        return d_last_statistics;
    }

    /**
     * @brief Fields that can be published to solution output.
     */
    const std::map<std::string, const field_type*>& output_fields() const
        noexcept
    {
        return d_output_fields;
    }

private:
    template<TpetraTypePack> friend class MultiphysicsSolverCoupler;
    friend class ReactingGasTransportDriver<Pack, mesh_type>;
    // Only the coupler's internal Picard replay can leave metrics stale. Public
    // restore always refreshes, and outward failure paths restore eagerly.
    SIMPLEFLUID_EQUATIONS_LOCAL
    void restore_for_ale_replay(const StateSnapshot& snapshot);
    SIMPLEFLUID_EQUATIONS_LOCAL
    void restore_state(const StateSnapshot& snapshot, bool refresh_metrics, bool restore_initialization_authority = false);
    // Internal failed-step/initialization rollback only; public snapshots remain generation-bound.
    SIMPLEFLUID_EQUATIONS_LOCAL
    void restore_for_initialization_rollback(const StateSnapshot& snapshot);
    SIMPLEFLUID_EQUATIONS_LOCAL
    void allocate_species_generation(bool configuration_change);
    SIMPLEFLUID_EQUATIONS_LOCAL
    void invalidate_transport_values() noexcept;

    SIMPLEFLUID_EQUATIONS_LOCAL
    static SP<const mesh_type> require_mesh(SP<const mesh_type> mesh);
    SIMPLEFLUID_EQUATIONS_LOCAL
    static ReactingGasOptions require_options(const SP<const mesh_type>& mesh, ReactingGasOptions options);
    SIMPLEFLUID_EQUATIONS_LOCAL
    void initialize_fields();
    SIMPLEFLUID_EQUATIONS_LOCAL
    void register_output_fields();
    SIMPLEFLUID_EQUATIONS_LOCAL
    void reconstruct_absolute_pressure(
        scalar_type time,
        const field_type& gauge_pressure);
    SIMPLEFLUID_EQUATIONS_LOCAL
    scalar_type prescribed_pressure(scalar_type time) const;

    SIMPLEFLUID_EQUATIONS_LOCAL
    void prepare_transport_flux(face_flux_field_type& target, const face_flux_field_type& liquid_face_flux,
        const field_type* slip_velocity, Dimension slip_axis) const;

    struct BatchedColumnTarget
    {
        field_type* field = nullptr;
        field_type* escape_target = nullptr;
        std::size_t work_lane = 0;
        std::size_t species_index = 0;
        bool liquid_weighted = false;
        bool is_population_number = false;
        bool record_escape = false;
        Reacting::SpeciesPhase escape_phase = Reacting::SpeciesPhase::Liquid;
        std::string_view escape_population = {};
        bool accumulate_liquid_packet = false;
        bool allow_negative = false;
    };

    enum class ScalarTransportRole { Liquid, PopulationNumber, PopulationSpecies, Resolved };

    struct ScalarTransportRequest
    {
        field_type& field;
        scalar_type time_step;
        const face_flux_field_type& liquid_face_flux;
        const field_type* slip_velocity;
        bool liquid_weighted;
        field_type& escape_rate;
        const FVM::ALEControlVolumeState* ale;
        Dimension slip_axis;
        ScalarTransportRole role;
        const field_type* diffusivity;
        face_flux_field_type* canonical_molar_packet;
    };

    // Physical identity and flux versions are frozen for this synchronous stage.
    struct CarrierColumnRequest
    {
        BatchedColumnTarget target;
        std::string_view compartment;
        const face_flux_field_type& flux;
        std::uint64_t flux_version;
    };
    using LiquidMolarPackets = std::vector<std::vector<detail::CompensatedSum<double>>>;

    struct TransportInventoryBalance
    {
        scalar_type before = {}, after = {}, outflow = {}, residual = {}, tolerance = {};
        bool satisfied() const { return std::abs(residual) <= tolerance; }
    };
    struct ScalarTransportBalanceEvaluation
    {
        TransportInventoryBalance balance;
        std::size_t first_invalid_row;
        bool invalid;
    };
    struct BatchedTransportColumn
    {
        const BatchedColumnTarget& target;
        bool allow_negative;
    };
    struct BatchedTransportCandidate
    {
        std::span<const BatchedTransportColumn> columns;
        scalar_type time_step;
        const face_flux_field_type& group_flux;
        const field_type& storage_weight;
        const FVM::ALEControlVolumeState* ale;
        bool liquid_weighted;
        const typename Pack::multi_vector_type& values;
    };
    using BatchedTransportBalance = TransportInventoryBalance;
    struct BatchedTransportBalanceEvaluation
    {
        std::vector<BatchedTransportBalance> balances;
        std::size_t first_bad_col;
        std::size_t first_bad_row;
        bool invalid = false;
    };
    using EscapeRecorder = std::function<void(const BatchedColumnTarget&, const field_type&)>;

    SIMPLEFLUID_EQUATIONS_LOCAL bool transport_free_surface(local_ordinal_type face) const;
    SIMPLEFLUID_EQUATIONS_LOCAL void prepare_scalar_transport(const ScalarTransportRequest& request,
        face_flux_field_type& flux, field_type& old_values, field_type& storage, field_type& diffusion) const;
    SIMPLEFLUID_EQUATIONS_LOCAL ScalarTransportBalanceEvaluation evaluate_transport_candidate(
        const ScalarTransportRequest& request, const field_type& solution,
        const face_flux_field_type& flux, const field_type& storage_weight) const;
    SIMPLEFLUID_EQUATIONS_LOCAL void accept_transport_candidate(
        const ScalarTransportRequest& request, field_type& solution,
        const face_flux_field_type& flux, const field_type& storage_weight) const;
    SIMPLEFLUID_EQUATIONS_LOCAL BatchedTransportBalanceEvaluation evaluate_transport_candidate(
        const BatchedTransportCandidate& candidate, const std::vector<bool>& eval_mask) const;
    SIMPLEFLUID_EQUATIONS_LOCAL void accept_transport_candidate(
        const BatchedTransportCandidate& candidate, const std::vector<bool>& active_mask);
    SIMPLEFLUID_EQUATIONS_LOCAL void accumulate_transport_molar_packets(
        const BatchedTransportCandidate& candidate, const std::vector<bool>& active_mask,
        const typename Pack::multi_vector_type& overlap_solution, LiquidMolarPackets& liquid_molar_packets) const;
    SIMPLEFLUID_EQUATIONS_LOCAL void record_transport_escape(const BatchedTransportCandidate& candidate,
        const std::vector<bool>& active_mask, std::span<const std::unique_ptr<field_type>> escape_fields,
        const EscapeRecorder& escape_recorder) const;

    SIMPLEFLUID_EQUATIONS_LOCAL
    void sync_all_fields();
    /** @brief Compute a globally reduced volume integral. */

    SIMPLEFLUID_EQUATIONS_LOCAL
    scalar_type global_integral(const field_type& field,
        std::span<const real_t> cell_volumes = {}) const;
    /** @brief Sum a rank-local scalar and replicate it on every rank. */
    SIMPLEFLUID_EQUATIONS_LOCAL
    scalar_type global_sum(scalar_type local_value) const;
    /** @brief Compute and replicate the communicator-wide scalar minimum. */
    SIMPLEFLUID_EQUATIONS_LOCAL
    scalar_type global_min(scalar_type local_value) const;
    /** @brief Compute and replicate the communicator-wide integer maximum. */
    SIMPLEFLUID_EQUATIONS_LOCAL
    int global_max(int local_value) const;

    SIMPLEFLUID_EQUATIONS_LOCAL
    std::vector<field_type*> mutable_state_fields();
    SIMPLEFLUID_EQUATIONS_LOCAL
    std::vector<const field_type*> state_fields() const;

    struct SpeciesFieldBundle
    {
        Reacting::SpeciesId id;
        std::array<std::unique_ptr<field_type>, 4> phases;
        std::vector<std::unique_ptr<field_type>> populations;
        std::unique_ptr<field_type> escape;
    };
    struct SpeciesStepCompartment
    {
        using Sum = detail::CompensatedSum<double>;
        std::array<Sum, Reacting::history_detail::EventMetricCount> amount;
        Sum source_change, gas_subset_source, solution_subset_source;
        Sum escaped_mass, escaped_enthalpy;
        std::array<Sum, 3> escaped_momentum;
    };
    using species_step_sums = std::vector<SpeciesStepCompartment>;
    SIMPLEFLUID_EQUATIONS_LOCAL std::size_t species_compartment_index(
        Reacting::SpeciesId species, Reacting::SpeciesPhase phase, std::string_view population) const;
    SIMPLEFLUID_EQUATIONS_LOCAL void publish_species_history(std::span<const Reacting::CellSpeciesState> states,
        species_step_sums step, bool initialize,
        std::span<const Reacting::ReactionLocalReceipt> chemical_receipts = {});
    SIMPLEFLUID_EQUATIONS_LOCAL void validate_species_pressure_metadata(scalar_type pressure_offset) const;
    SIMPLEFLUID_EQUATIONS_LOCAL void validate_species_candidate_pressure(scalar_type pressure_offset) const;
    SIMPLEFLUID_EQUATIONS_LOCAL void set_species_absolute_pressure_offset(scalar_type pressure_offset);
    SIMPLEFLUID_EQUATIONS_LOCAL void configure_species_fields();
    SIMPLEFLUID_EQUATIONS_LOCAL scalar_type evaluate_species_bubble_volume(scalar_type candidate_absolute_pressure_offset) const;
    SIMPLEFLUID_EQUATIONS_LOCAL field_type& mutable_species_field(
        Reacting::SpeciesId id, Reacting::SpeciesPhase phase, std::string_view population = {});
    SIMPLEFLUID_EQUATIONS_LOCAL field_type& mutable_population_number(std::string_view population);
    SIMPLEFLUID_EQUATIONS_LOCAL void publish_species_states(
        std::span<const Reacting::CellSpeciesState> states, std::span<const double> volumes);
    SIMPLEFLUID_EQUATIONS_LOCAL void reconstruct_species_derived(
        const field_type& temperature, std::span<const real_t> volumes = {});
    template<class Transport>
    SIMPLEFLUID_EQUATIONS_LOCAL void advance_species_fields(Transport& transport, scalar_type time, scalar_type time_step,
        const field_type& temperature, const field_type& gauge_pressure, const velocity_field_type& velocity,
        const face_flux_field_type& liquid_face_flux, const material_type& material,
        const FVM::ALEControlVolumeState* ale, Dimension slip_axis,
        const std::vector<Reacting::BoussWallHeatBudget>* wall_heat);
    struct SIMPLEFLUID_EQUATIONS_LOCAL SpeciesAdvanceInput;
    struct SIMPLEFLUID_EQUATIONS_LOCAL SpeciesAdvanceState;
    struct SIMPLEFLUID_EQUATIONS_LOCAL SpeciesCellAdvance;
    template<class Transport>
    SIMPLEFLUID_EQUATIONS_LOCAL void advance_batched_species_transport(
        Transport& transport, SpeciesAdvanceState& step_data);
    template<class Transport>
    SIMPLEFLUID_EQUATIONS_LOCAL void advance_scalar_species_transport(
        Transport& transport, SpeciesAdvanceState& step_data);
    SIMPLEFLUID_EQUATIONS_LOCAL void validate_species_carrier(const SpeciesAdvanceInput& input);
    SIMPLEFLUID_EQUATIONS_LOCAL void prepare_species_predecessor(SpeciesAdvanceState& step_data);
    SIMPLEFLUID_EQUATIONS_LOCAL void prepare_species_escape(SpeciesAdvanceState& step_data);
    SIMPLEFLUID_EQUATIONS_LOCAL const ReactingSpeciesProperties* species_property(Reacting::SpeciesId id) const;
    SIMPLEFLUID_EQUATIONS_LOCAL void record_escape(SpeciesAdvanceState& step_data, Reacting::SpeciesId id,
        Reacting::SpeciesPhase phase, std::string_view population, const field_type& rates);
    SIMPLEFLUID_EQUATIONS_LOCAL void record_number_escape(
        SpeciesAdvanceState& step_data, std::size_t p, const field_type& escape_field);
    SIMPLEFLUID_EQUATIONS_LOCAL void prepare_species_diffusivity(
        const SpeciesAdvanceState& step_data, Reacting::SpeciesId id);
    SIMPLEFLUID_EQUATIONS_LOCAL void prepare_species_carriers(SpeciesAdvanceState& step_data);
    SIMPLEFLUID_EQUATIONS_LOCAL void advance_explicit_species_populations(SpeciesAdvanceState& step_data);
    SIMPLEFLUID_EQUATIONS_LOCAL void complete_species_escape(SpeciesAdvanceState& step_data);
    SIMPLEFLUID_EQUATIONS_LOCAL void certify_liquid_volume_flux(const SpeciesAdvanceState& step_data);
    SIMPLEFLUID_EQUATIONS_LOCAL void record_population_volume_flux(const SpeciesAdvanceState& step_data);
    SIMPLEFLUID_EQUATIONS_LOCAL void prepare_species_candidates(SpeciesAdvanceState& step_data);
    SIMPLEFLUID_EQUATIONS_LOCAL void record_interphase(
        SpeciesAdvanceState& step_data, const BubbleGasPhysics::MultispeciesPopulationPacket& packet);
    SIMPLEFLUID_EQUATIONS_LOCAL void finalize_species_cell(
        SpeciesAdvanceState& step_data, std::size_t owned, SpeciesCellAdvance& cell_data, bool detached);
    SIMPLEFLUID_EQUATIONS_LOCAL void visit_species_candidates(SpeciesAdvanceState& step_data, bool detached);
    SIMPLEFLUID_EQUATIONS_LOCAL Reacting::ReactionAdvance advance_species_chemistry(const SpeciesAdvanceInput& input,
        std::size_t owned, SpeciesCellAdvance& cell_data, const Reacting::ReactionSourceInput& source);
    SIMPLEFLUID_EQUATIONS_LOCAL void record_chemistry_receipt(SpeciesAdvanceState& step_data, std::size_t owned,
        const SpeciesCellAdvance& cell_data, const Reacting::ReactionAdvance& chemistry);
    SIMPLEFLUID_EQUATIONS_LOCAL void initialize_population_endpoints(SpeciesCellAdvance& cell_data,
        const std::vector<BubbleGasPhysics::PopulationNumberState>& transportedNumbers,
        const Reacting::ReactionLocalReceipt& raw);
    SIMPLEFLUID_EQUATIONS_LOCAL std::pair<Reacting::ReactionEnvironment, BubbleGasPhysics::MultispeciesPopulationPacket>
    propose_population_stage(const SpeciesAdvanceInput& input, local_ordinal_type cell,
        const Reacting::ReactionEnvironment& environment, const Reacting::CellSpeciesState& stageState,
        const std::vector<BubbleGasPhysics::PopulationNumberState>& stageNumbers, double elapsed, double step,
        bool provisional);
    SIMPLEFLUID_EQUATIONS_LOCAL BubbleGasPhysics::MultispeciesPopulationResult solve_population_stage(
        const Reacting::CellSpeciesState& stageState,
        const std::vector<BubbleGasPhysics::PopulationNumberState>& stageNumbers,
        const Reacting::ReactionEnvironment& stageEnvironment,
        const BubbleGasPhysics::MultispeciesPopulationPacket& packet);
    SIMPLEFLUID_EQUATIONS_LOCAL void reserve_population_counts(
        const SpeciesCellAdvance& cell_data, const BubbleGasPhysics::MultispeciesPopulationPacket& packet);
    SIMPLEFLUID_EQUATIONS_LOCAL void check_population_stage_accuracy(const SpeciesAdvanceInput& input,
        local_ordinal_type cell, const SpeciesCellAdvance& cell_data, double elapsed, double step, double accuracy,
        const BubbleGasPhysics::MultispeciesPopulationPacket& packet,
        const BubbleGasPhysics::MultispeciesPopulationResult& result);
    SIMPLEFLUID_EQUATIONS_LOCAL void replay_population_stage(SpeciesCellAdvance& cell_data, double volume,
        const BubbleGasPhysics::MultispeciesPopulationPacket& packet,
        const BubbleGasPhysics::MultispeciesPopulationResult& result);
    SIMPLEFLUID_EQUATIONS_LOCAL BubbleGasPhysics::MultispeciesPopulationPacket advance_population_stage(
        const SpeciesAdvanceState& step_data, std::size_t owned, SpeciesCellAdvance& cell_data, double elapsed,
        double step, double accuracy);
    SIMPLEFLUID_EQUATIONS_LOCAL void advance_ordinary_population(
        SpeciesAdvanceState& step_data, std::size_t owned, SpeciesCellAdvance& cell_data);
    SIMPLEFLUID_EQUATIONS_LOCAL void apply_eqmom_cell(SpeciesAdvanceState& step_data, std::size_t owned,
        SpeciesCellAdvance& cell_data, const Reacting::eqmom_source_detail::BoussinesqSourceReceipts& receipts,
        Reacting::EqmomPopulationAdvance& result);
    /// Returns true when the cell was queued and its publication must wait for the owner fold.
    SIMPLEFLUID_EQUATIONS_LOCAL bool advance_eqmom_cell(
        SpeciesAdvanceState& step_data, std::size_t owned, SpeciesCellAdvance& cell_data, bool detached);
    SIMPLEFLUID_EQUATIONS_LOCAL void report_species_source_failure(const SpeciesAdvanceState& step_data) noexcept;
    SIMPLEFLUID_EQUATIONS_LOCAL void preview_species_sources(SpeciesAdvanceState& step_data);
    SIMPLEFLUID_EQUATIONS_LOCAL void evaluate_eqmom_jobs(
        SpeciesAdvanceState& step_data, Reacting::eqmom_source_detail::EqmomNodePreview& node);
    SIMPLEFLUID_EQUATIONS_LOCAL void publish_species_candidates(const SpeciesAdvanceState& step_data);
    SIMPLEFLUID_EQUATIONS_LOCAL void check_species_closure(const SpeciesAdvanceState& step_data);
    SIMPLEFLUID_EQUATIONS_LOCAL void accept_species_advance(SpeciesAdvanceState& step_data);
    SIMPLEFLUID_EQUATIONS_LOCAL void commit_step(scalar_type time, scalar_type dt,
        std::span<const Reacting::CellSpeciesState> candidates, species_step_sums interphase_step,
        std::span<const Reacting::ReactionLocalReceipt> chemical_receipts,
        Reacting::PopulationNumberEscapeReceipt number_escape);
    SIMPLEFLUID_EQUATIONS_LOCAL std::vector<BubbleGasPhysics::PopulationNumberState> cell_population_numbers(
        local_ordinal_type cell, double volume) const;
    SIMPLEFLUID_EQUATIONS_LOCAL Reacting::ReactionEnvironment species_environment(
        local_ordinal_type cell, double time, double temperature, double bulk_volume) const;
    SIMPLEFLUID_EQUATIONS_LOCAL std::vector<BubbleGasPhysics::PopulationCondition> population_conditions(
        const Reacting::CellSpeciesState& state, const std::vector<BubbleGasPhysics::PopulationNumberState>& numbers,
        const Reacting::ReactionEnvironment& environment,
        std::span<const Reacting::EqmomCompactShapeState> eqmom_shapes = {}) const;
    SIMPLEFLUID_EQUATIONS_LOCAL double population_slip_speed(const BubbleGasPhysics::PopulationCondition& condition,
        const Reacting::ReactionEnvironment& environment, double liquid_density, double liquid_viscosity) const;
    SIMPLEFLUID_EQUATIONS_LOCAL BubbleGasPhysics::MultispeciesPopulationPacket population_packet(
        const Reacting::ReactionContext& chemistry,
        const std::vector<BubbleGasPhysics::PopulationCondition>& populations, double duration, double liquid_density,
        double liquid_viscosity) const;
    struct SIMPLEFLUID_EQUATIONS_LOCAL ExplicitPopulationStep;
    struct ExplicitPopulationTarget
    {
        field_type* field = nullptr;
        field_type* escape = nullptr;
        bool is_population_number = false;
    };
    SIMPLEFLUID_EQUATIONS_LOCAL void transport_population_explicit(std::size_t population_index,
        std::span<const ExplicitPopulationTarget> targets, scalar_type time_step,
        const face_flux_field_type& transport_flux, const FVM::ALEControlVolumeState* ale);
    SIMPLEFLUID_EQUATIONS_LOCAL void append_species_fields(std::vector<field_type*>& fields);
    SIMPLEFLUID_EQUATIONS_LOCAL void append_species_fields(std::vector<const field_type*>& fields) const;
    // Scratch storage is not accepted physical state. Numeric operators are
    // rebuilt for each transport stage, including after a rejected ALE trial.
    struct SIMPLEFLUID_EQUATIONS_LOCAL SpeciesTransportScratch
    {
        explicit SpeciesTransportScratch(const SP<const mesh_type>& mesh)
            : zero_flux(mesh, 0.0, "reacting_zero_flux"),
              liquid_clamped_flux(mesh, 0.0, "reacting_liquid_clamped_flux")
        {}
        struct ExplicitPopulationWorkspace
        {
            std::vector<std::unique_ptr<field_type>> stage_fields;
            std::vector<std::unique_ptr<velocity_field_type>> gradients;
        };
        face_flux_field_type zero_flux;
        face_flux_field_type liquid_clamped_flux;
        std::vector<std::unique_ptr<face_flux_field_type>> population_fluxes;
        std::unique_ptr<field_type> min_volume_field;
        std::vector<ExplicitPopulationWorkspace> explicit_populations;
        std::uint64_t coefficient_epoch = 0;
    };

    std::vector<SpeciesFieldBundle> d_species_fields;
    std::vector<Reacting::EqmomCompactShapeState> d_eqmom_shapes;
    // The flow owner supplies one borrowed geometry preview during an ALE trial.
    std::function<void(std::span<const Reacting::CellSpeciesState>, std::span<const double>,
        std::span<const real_t>, field_type&)> d_eqmom_transport;
    // Borrowed during the trial. Each owner's accuracy-tested source grid survives internal ALE replay.
    std::span<Reacting::eqmom_source_detail::SubstepSchedule> d_eqmom_source_schedule;
    std::vector<std::unique_ptr<field_type>> d_additional_population_numbers;
    std::vector<std::unique_ptr<field_type>> d_bouss_diagnostics;
    std::vector<std::unique_ptr<field_type>> d_population_volume_fractions, d_population_slip_fields;
    std::vector<Reacting::SpeciesSourceLedger> d_species_source_ledgers, d_species_population_ledgers,
        d_species_escape_ledgers;
    Reacting::history_detail::State d_species_history;
    std::vector<Reacting::BoussAcceptedReceipt> d_bouss_receipts;
    const std::vector<Reacting::BoussWallHeatBudget>* d_active_bouss_wall_heat =
        nullptr; ///< Transient controller-owned certificate, never accepted state.
    Reacting::SpeciesEventReceipt d_species_event_receipt;
    Reacting::PopulationNumberEscapeReceipt d_population_escape_receipt;
    std::uint64_t d_species_generation = 0;
    std::uint64_t d_species_generation_allocator = 0; ///< Monotonic validation allocator; never physical snapshot state.
    std::uint64_t d_source_configuration_generation =
        0; ///< Snapshot invalidation only; never accepted-event provenance.
    SP<const mesh_type> d_mesh;
    FVM::TransportGeometryCache<mesh_type> d_transport_geometry_cache;
    ReactingGasOptions d_options;
    std::uint64_t d_transport_invalidation = 0; ///< Monotonic numeric invalidation, outside snapshots.

    field_type d_species_thermal_source, d_species_material_source, d_species_diffusivity;
    field_type d_species_liquid_mass, d_species_liquid_density;

    field_type d_alpha_g;
    field_type d_alpha_l;
    field_type d_source_alpha_reaction;
    field_type d_absolute_pressure;
    field_type d_previous_temperature;
    field_type d_previous_alpha_g;

    field_type d_micro_number;
    field_type d_micro_moles;
    field_type d_large_number;
    field_type d_large_moles;
    field_type d_micro_radius;
    field_type d_large_radius;
    field_type d_alpha_g_micro;
    field_type d_alpha_g_large;
    field_type d_alpha_g_raw;
    field_type d_transport_alpha_g_raw;
    field_type d_alpha_g_excess;

    field_type d_escape_number_rate;
    face_flux_field_type d_transport_bubble_slip_volume_flux;
    face_flux_field_type d_transport_bubble_carrier_volume_flux;
    face_flux_field_type d_transport_liquid_material_volume_flux;
    Reacting::LiquidTransportVolumeReceipt d_liquid_transport_volume_receipt;
    std::uint64_t d_species_publication_nonce = 0; ///< Validation allocator, deliberately not physical snapshot state.

    bool d_history_initialized = false;
    bool d_initial_state_initialized = false;
    scalar_type d_absolute_pressure_offset = {};
    std::unique_ptr<SpeciesTransportScratch> d_species_transport_scratch;
    Teuchos::RCP<typename Pack::multi_vector_type> d_state_sync_owned;
    Teuchos::RCP<typename Pack::multi_vector_type> d_state_sync_overlap;
    Teuchos::RCP<typename Pack::import_type> d_state_sync_import;
    statistics_type d_last_statistics;
    // Borrowed only while PlanarALE advances a trial. The schedule belongs to the physical substep.
    std::span<std::size_t> d_population_substep_schedule;
    std::map<std::string, const field_type*> d_output_fields;
};

extern template class ReactingGasModel<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;

} // namespace SimpleFluid
