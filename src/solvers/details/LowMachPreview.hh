/** @file LowMachPreview.hh
 * @brief Private, synchronous state for one native mixture preview and its correctors.
 */
#pragma once

#include "solvers/details/LowMachEqmomNative.hh"
#include "solvers/details/LowMachEqmomNativeSources.hh"
#include "solvers/details/LowMachFourierThermal.hh"
#include "solvers/details/LowMachMixtureSolverInternal.hh"
#include "solvers/details/LowMachQbmmCapillaryRecovery.hh"
#include "solvers/details/LowMachQbmmKineticTransport.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "solvers/details/LowMachVentedSurface.hh"
#include "solvers/details/LowMachViscousMomentum.hh"

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting
{
/** Borrows solver workspaces for a single preview. Returned trials own their candidates and receipts. */
struct LowMachMixtureSolver::Implementation::LowMachPreview
{
    using LO = low_mach_detail::LO;
    using NativeSum = low_mach_detail::NativeSum;
    using ScalarField = low_mach_detail::ScalarField;
    using FaceField = low_mach_detail::FaceField;
    using VectorField = low_mach_detail::VectorField;
    using Pressure = LowMachPressureEquation;
    using CellPressureGradient = Pressure::CellPressureGradient;

    LowMachPreview(LowMachMixtureSolver& solver, double dt, const std::vector<CellSources>& fixed_sources,
        std::shared_ptr<const SourceStageProvider> provider, const ControllerLease* controller,
        const FVM::ALEControlVolumeState* ale, bool coherent_qbmm,
        const qbmm_linear_detail::PlanarTransportGeometry* explicit_geometry,
        std::span<const eqmom_transport_detail::EqmomPlanarFaceGeometry> eqmom_old_faces,
        const vented_detail::Boundary* vented, vessel_thermal_detail::Transaction* vessel_thermal);
    std::optional<Trial> run();

private:
    LowMachMixtureSolver& solver;
    Implementation* const d;
    const double dt;
    const std::vector<CellSources>& fixed_sources;
    std::shared_ptr<const SourceStageProvider> provider;
    const ControllerLease* const controller;
    const FVM::ALEControlVolumeState* const ale;
    const bool coherent_qbmm;
    const qbmm_linear_detail::PlanarTransportGeometry* const explicit_geometry;
    const std::span<const eqmom_transport_detail::EqmomPlanarFaceGeometry> eqmom_old_faces;
    const vented_detail::Boundary* const vented;
    vessel_thermal_detail::Transaction* const vessel_thermal;

    std::vector<CellSources> sources;
    const Mesh& mesh = *d->mesh;
    const bool has_qbmm = !d->options.qbmm_families.empty();
    const bool has_eqmom = !d->options.eqmom_families.empty();
    const bool capillary = qbmm_detail::active_capillarity(d->options);
    const bool kinetic = uses_qbmm_kinetic_transport(d->options.qbmm_model);
    const bool linear = uses_qbmm_linear_transport(d->options.qbmm_model);
    const bool explicit_family = kinetic || linear;
    const bool anchored_transport =
        vented || explicit_family ||
        (has_eqmom && d->options.eqmom_model.scheme != EqmomTransportScheme::NativeImplicit);
    const std::optional<Vector> force = provider ? provider->body_acceleration : std::nullopt;
    const bool forced_explicit_family = explicit_family && force.has_value();
    const bool pool_conversion = bool(d->options.qbmm_bulk_gas_pool);
    const bool forced_pool = pool_conversion && force.has_value();
    const bool forced_planar = ale && force.has_value();
    // A reacting controller supplies separate body and other impulses. Bare
    // count-only providers can use the full conservative momentum source.
    const bool balanced_planar = forced_planar && controller && controller->reacting_source_authority;
    const bool forced_fixed_capillary = !ale && capillary && force.has_value() && coherent_qbmm;
    const bool physical_walls = viscous_momentum_detail::enabled(d->options);
    const bool may_hold_material_guess = physical_walls && ((vented && d->composite_skew) || (!ale && d->turbulence));
    const bool balanced_fixed_walls =
        !ale && physical_walls && force && controller && controller->reacting_source_authority;
    const bool balanced_forcing =
        forced_explicit_family || forced_pool || balanced_planar || forced_fixed_capillary || balanced_fixed_walls;
    const bool directional_momentum =
        anchored_transport || ((pool_conversion || forced_planar) &&
                                  d->options.qbmm_model.velocity == QbmmModelOptions::Velocity::SuppliedPhaseSlip);

    std::uint64_t preview_id = 0;
    SourceStageMetadata stage;
    std::optional<Options> source_options;
    int maximum_source_evaluations = 0;
    vented_detail::AcceptedSnapshot local_snapshot;
    vented_detail::AcceptedSnapshot& snapshot = vented && vented->snapshot ? *vented->snapshot : local_snapshot;
    const State& accepted = snapshot.state;
    std::optional<size_t> column_axis;
    const decltype(Options::qbmm_families)& qbmm_families = d->options.qbmm_families;
    const bool use_multi_rhs_transport = d->options.use_multi_rhs_transport;
    size_t nc = 0, np = 0, ns = 0;

    /** Inputs to the next corrector. They never alias a trial returned to the caller. */
    struct CorrectorHistory
    {
        State thermodynamic_guess;
        fourier_thermal_detail::TemperatureResolution temperature_resolution;
        std::optional<TransportSnapshot> previous_transport;
        std::vector<CellSources> previous_sources;
        std::vector<std::vector<double>> previous_events, previous_pool_events;
        FourierGrossResolutions previous_fourier_resolution;
        std::vector<GrossChannelMetadata> previous_gross_metadata;
        std::vector<eqmom_native_detail::GrossEventMass> previous_gross_event_masses;
        std::shared_ptr<const PressureConditionedThermalBatch> previous_thermal_batch;
        std::vector<PressureConditionedThermalEvaluation> previous_thermal_evaluations;
        std::optional<std::string> conditioned_signature;
        std::optional<bool> event_channel, conditioned_channel, eqmom_source_channel;
        struct MaterialChecks
        {
            double source, transport, shape, events, conditioned_thermal;
            std::optional<double> fourier, fourier_uncertainty;
            bool passed_flow_gates;
        };
        std::optional<MaterialChecks> held_material_guess;
        bool rounded_hydrostatic_rest = false;
        bool relax_grouped_fourier_coupling = false;
        bool refine_fourier_transport = false;
        bool fixed_carrier = false; ///< Recheck rounding-scale carrier corrections on this height.
    } history;

    // Data retained across the transport, source and pressure phases of exactly one iteration.
    struct CorrectorState
    {
        CorrectorState(const LowMachPreview& preview, int iteration);
        const int iteration;
        std::vector<fourier_thermal_detail::Stage> fourier_thermal_stages;
        double local_caloric_transport = 0, local_energy_transport = 0;
        std::vector<std::vector<double>> adv_volumes;
        std::vector<std::unique_ptr<ScalarField>> transported_species;
        std::vector<std::vector<double>> donor_mass_density; // Only unbound phases, in overlap cell order.
        std::vector<Implementation::CarrierSpeciesSlot> species_slots;
        std::vector<std::unique_ptr<FaceField>> material_face_fraction;
        std::vector<std::vector<double>> small_fraction_volume_flux;
        std::vector<std::unique_ptr<VectorField>> drift;
        std::vector<std::unique_ptr<FaceField>> phase_flux;
        std::vector<std::vector<QbmmFaceFlux>> qbmm_face_flux;
        std::vector<qbmm_kinetic_detail::FaceIntegrals> explicit_faces;
        std::vector<double> before, after;
        eqmom_native_detail::PhaseFaces eqmom_faces;
        bool moving_sample = false; ///< Local evidence for the stationary pressure guess.
    };

    // Construct the momentum fields only after the uniform pressure root has succeeded.
    struct MomentumState
    {
        explicit MomentumState(const LowMachPreview& preview);
        std::vector<double> target, volume_susceptibility;
        FaceField material_pressure_rate, carrier_fraction;
        std::optional<FaceField> bidirectional;
        std::optional<Traits::vector_face_type> drift_momentum;
        bool has_counterflow = false, has_drift = false;
        double occupancy = 0., compatible_occupancy = 0.;
        double carrier_volume_change = 0.; ///< Largest projected storage or face-volume change relative to cell size.
    };
    struct FaceBalance;
    struct MomentumPacketViews;
    using DriftView = decltype(std::declval<const VectorField&>().local_read_view());
    struct MomentumForceViews;

    // Results owned by this preview through convergence and final budget checks.
    State trial;
    Diagnostics result;
    TransportSnapshot last_transport;
    std::vector<PhaseFaceTransport> last_phase_transport;
    std::vector<QbmmKineticLawReceipt> last_kinetic_law_receipts;
    std::vector<std::vector<double>> gross_events;
    std::vector<GrossResidualEvaluation> gross_residual_evaluations;
    std::vector<FourierResidualEvaluation> fourier_residual_evaluations;
    QbmmSourceCells qbmm_cells;
    std::shared_ptr<const eqmom_native_detail::SourceBatch> eqmom_sources;
    std::shared_ptr<const PressureConditionedThermalBatch> thermal_batch;
    std::vector<PressureConditionedThermalEvaluation> last_thermal_evaluations;
    std::vector<std::vector<double>> caloric_energy_target;
    std::optional<viscous_momentum_detail::WallMomentum> wall_momentum;
    std::vector<std::vector<double>> new_caloric_scales;
    const bool sectional_thermal = has_eqmom;
    std::vector<std::vector<double>> last_eqmom_source_energy;
    std::vector<std::vector<qbmm_capillary_detail::PressureSeeds>> capillary_seeds;
    std::array<NativeSum, 3> pressure_debit;
    viscous_momentum_detail::WallLedger wall_ledger;
    double caloric_transport_magnitude = 0., energy_transport_operand_magnitude = 0., phase_work_magnitude = 0.;
    std::vector<double> wall_energy;
    std::optional<std::size_t> wall_recipient;
    std::vector<double> turb_energy;
    std::vector<std::size_t> turb_recipient;
    fourier_thermal_detail::TurbulentStage turb_fourier_stage;
    double turb_fourier_exchange_j = 0.0;
    std::vector<std::vector<double>> last_trial_volumes;
    std::vector<double> last_trial_molecular_mu;
    std::array<NativeSum, 3> local_reynolds_impulse{};
    double local_reynolds_scale = 0.0;

    void validate_inputs();
    void prepare_source_stage();
    void capture_height_seed(std::vector<CellState> cells);
    void prepare_accepted_state();
    void prepare_accepted_caloric_state(bool warm);
    double trial_volume(LO cell) const;
    enum class Outcome
    {
        Iterate,
        Restage,
        Converged
    };
    Outcome correct(int iteration);
    void verify_conservation();
    Trial finish_preview();
    void rollback();

    void transport_material(CorrectorState& current);
    void transport_explicit_families(CorrectorState& current);
    void prepare_phase_fluxes(CorrectorState& current);
    void transport_population_number(CorrectorState& current, size_t a);
    void check_population_balance(const CorrectorState& current, size_t a, const FaceField& number_flux);
    void transport_species_energy(
        CorrectorState& current, size_t a, std::optional<ScalarField>& transported_energy_density);
    void accumulate_transport_scales(
        CorrectorState& current, size_t a, bool qbmm_bound, std::optional<ScalarField>& transported_energy_density);
    void recover_material_volume(CorrectorState& current, size_t a, bool qbmm_bound);
    void assemble_material_flux(CorrectorState& current, size_t a, bool qbmm_bound, bool capillary_family,
        const ScalarField& phase_trace, const std::optional<ScalarField>& phase_pressure,
        FaceField& material_volume_flux);
    void capture_transport(CorrectorState& current);
    void capture_face_receipts(CorrectorState& current);

    void evaluate_sources(CorrectorState& current);
    void validate_source_packets(SourceStageResult& evaluated, const std::exception_ptr& callback_error);
    void bind_thermal_receipt(SourceStageResult& evaluated);
    bool validate_event_channels(SourceStageResult& evaluated);
    void compare_sources(const CorrectorState& current, SourceStageResult& evaluated, bool global_events);
    void apply_sources(const CorrectorState& current);
    void apply_participant_heat(const CorrectorState& current);

    void assemble_momentum_packets(const CorrectorState& current, MomentumState& momentum);
    void add_phase_momentum(const CorrectorState& current, const DriftView& drift, FaceBalance& totals, size_t a,
        size_t f, LO owner, LO neighbor, double relative_carrier, double duration);
    void finish_face_momentum(
        const MomentumPacketViews& output, FaceBalance& totals, size_t f, double relative_carrier, double duration);
    void prepare_directional_fields(MomentumState& momentum, bool counterflow, bool drift) const;
    bool unforced_stationary_contact(const CorrectorState& current, const MomentumState& momentum) const;
    void recover_properties(const CorrectorState& current, PressureClosure& closure, MomentumState& momentum);
    void update_viscosity(const PressureClosure& closure);
    void prepare_pressure_gradient(const MomentumState& momentum, bool body_forced);
    Vector momentum_force(const MomentumForceViews& fields, LO cell) const;
    CellPressureGradient solve_momentum(MomentumState& momentum);
    void capture_directional_momentum();

    void prepare_predictor(FaceField& predictor, std::vector<double>& previous_flux);
    void capture_predictor(std::vector<Vector>& predicted_velocity);
    Pressure::Mode projection_mode(const MomentumState& momentum) const;
    LowMachPressureDriver::Result project_pressure(
        const MomentumState& momentum, CellPressureGradient cell_gradient, const FaceField& predictor);
    double update_projected_state(MomentumState& momentum, const std::vector<Vector>& predicted_velocity,
        const std::vector<double>& previous_flux);
    Outcome finish_corrector(const CorrectorState& current, const MomentumState& momentum,
        const LowMachPressureDriver::Result& projected, const std::vector<double>& previous_flux, double flux_change);
    void compare_conditioned_receipts();
    void compare_pool_events(int iteration);
    void check_corrector_budget(int iteration, const LowMachPressureDriver::Result& projected, double flux_change,
        double viscous_error, double vessel_thermal_residual, double turbulent_thermal_residual);
    void update_corrector_guess(
        const CorrectorState& current, bool physical_convergence, const std::vector<double>& previous_flux);
};
} // namespace SimpleFluid::Reacting
