/** @file ReactingMixtureSourceEngine.hh
 * @brief Private layouts for conservative reacting source preparation.
 */
#pragma once
#include "MoM/QbmmLawInputs.hh"
#include "MoM/details/QbmmPopulationEvents.hh"
#include "solvers/details/LowMachConditionedThermal.hh"
#include "solvers/details/ReactingEqmomSources.hh"
#include <stdexcept>
#include <string_view>

namespace SimpleFluid::Reacting::reacting_mixture_detail
{
using Solver = LowMachMixtureSolver;
namespace Faces = low_mach_faces;

SIMPLEFLUID_SOLVERS_LOCAL ReactionLocation source_location(
    const Solver::SourceStageContext& context, size_t owned_cell);

struct SIMPLEFLUID_SOLVERS_LOCAL SourceEngine
{
    std::shared_ptr<Solver> flow;
    ReactingMixtureOptions options;
    std::vector<std::shared_ptr<const Faces::LowMachFaceTransportAdapter>> face_stages;
    std::shared_ptr<const InterphaseConfiguration> thermal_configuration;

    struct Prepared
    {
        Solver::SourceStageResult result;
        std::vector<SpeciesSourceLedger> ledgers;
        std::vector<std::shared_ptr<const Faces::Receipt>> face_receipts;
        std::vector<CellSpeciesState> post_faces;
        std::vector<MixturePopulationEventReceipt> population_events;
        std::size_t maximum_qbmm_source_substeps = 0, qbmm_source_substep_retries = 0;
    };

    CellSpeciesState species(const Solver::CellState& cell) const;
    size_t phase_for(SpeciesId species_id, SpeciesPhase phase, const std::string& population) const;
    Prepared prepare(const Solver::SourceStageContext& context, std::span<size_t> schedule,
        eqmom_native_detail::SourceSchedules& eqmom_schedules) const;
    void validate_face_receipts(const Prepared& prepared, const Solver::SourceStageContext& context) const;

private:
    struct QbmmStage
    {
        std::vector<std::vector<std::optional<QbmmQuadrature>>> pre_material;
        Solver::QbmmSourceCells cells;
        std::vector<std::vector<double>> number_changes;
    };

    struct QbmmRateState
    {
        Solver::CellState guess;
        std::vector<double> phase_volumes;
        std::vector<std::optional<QbmmCapillaryFamilyState>> capillary;
        double bulk_volume, gas_fraction;
        ReactionLocation location;
        std::optional<std::vector<double>> carrier_liquid_dissolved_moles;
        std::optional<QbmmBulkGasPoolState> pool;
    };

    struct QbmmSourceRetry : std::runtime_error
    {
        using std::runtime_error::runtime_error;
    };

    struct QbmmSourceStep
    {
        double time, duration;
        size_t index = 0;
        bool adaptive = false, provisional = false, validate_only = false, freeze_capillarity = false;
    };

    struct JointEventRow;

    struct QbmmSourceStepResult
    {
        FrozenMaterialSourceTail tail;
        std::optional<FrozenCapillaryStep> capillary;
        std::vector<std::optional<Solver::QbmmSourceReceipt>> cells;
        std::vector<Faces::MolarTerm> terms;
        std::vector<size_t> term_phases;
        std::vector<std::array<double, 3>> reservoir_impulses;
        std::vector<qbmm_event_detail::StageMomentChanges> moment_changes;
    };

    struct QbmmSourceState;

    struct FamilyBatch;

    void validate_liquid_inventory(const CellSpeciesState& state) const;
    double physical_material_amount(const CellSpeciesState& material, const Solver::TransportCellInventory& transported,
        size_t phase, size_t species) const;
    bool qbmm_bound(size_t phase) const;
    bool eqmom_bound(size_t phase) const;
    static QbmmCellView qbmm_view(const QbmmPopulationSchema& family, const CellSpeciesState& state,
        const Solver::TransportPhaseInventory& before);
    void prepare_chemistry(
        const Solver::SourceStageContext& context, Faces::LocalChemistryStage& stage, QbmmStage& qbmm) const;
    void prepare_chemistry_cell(
        const Solver::SourceStageContext& context, size_t c, Faces::LocalChemistryStage& stage, QbmmStage& qbmm) const;
    void prepare_chemistry_rate_state(const Solver::SourceStageContext& context, size_t c, Solver::CellState& cell,
        std::vector<double>& physical_volumes, double& liquid_volume) const;
    void book_chemistry_heat(size_t c, const ReactionAdvance& chemistry, const Solver::CellState& cell,
        double liquid_volume, std::span<const double> physical_volumes, Faces::LocalSourceAccumulator& sums) const;
    std::vector<double> gross_events(const SpeciesSourceLedger& ledger) const;
    QbmmCellView qbmm_predecessor(const QbmmPopulationSchema& family, const CellSpeciesState& material,
        const Solver::TransportPhaseInventory& before, const Faces::RawAmounts& raw_material) const;
    QbmmRateState qbmm_rate_state(const Solver::SourceStageContext& context, size_t c,
        const Solver::CellState& caloric_guess, const Solver::TransportCellInventory& predecessor,
        const CellSpeciesState& material) const;
    QbmmLawInputs qbmm_source_inputs(const QbmmPopulationSchema& family, size_t p, const QbmmCellView& pre,
        const QbmmQuadrature& quadrature, const QbmmRateState& rate, double dt) const;
    QbmmLawInputs checked_qbmm_source_inputs(const QbmmPopulationSchema& family, size_t p, const QbmmCellView& pre,
        const QbmmQuadrature& quadrature, const QbmmRateState& rate, const QbmmSourceStep& step) const;
    static void validate_qbmm_gate(
        const QbmmPopulationSchema& family, const QbmmApplicabilityEvaluation& evaluation, bool provisional);
    std::vector<JointEventRow> evaluate_joint_qbmm(const Solver::SourceStageContext& context, size_t c,
        const QbmmSourceStep& step, const Solver::TransportCellInventory& predecessor, const QbmmRateState& rate,
        const CellSpeciesState& material, const Faces::RawAmounts& raw_material,
        std::span<const std::optional<QbmmQuadrature>> quadratures) const;
    static qbmm_event_detail::RawSpeciesRow split_qbmm_stock(const qbmm_event_detail::RawSpeciesStorage& stock);
    QbmmSourceStepResult apply_qbmm_step(const Solver::SourceStageContext& context, size_t c,
        const QbmmSourceStep& step, const Solver::CellState& caloric_guess,
        const Solver::TransportCellInventory& predecessor, std::span<const std::optional<QbmmQuadrature>> quadratures,
        CellSpeciesState& material, Faces::RawAmounts& raw_material, std::span<double> number_changes = {}) const;
    const std::vector<MaterialTransferSlot>* prepare_qbmm_transfer_slots(
        const QbmmSourceStep& step, QbmmSourceStepResult& result) const;
    std::vector<FamilyBatch> evaluate_qbmm_batches(const Solver::SourceStageContext& context, size_t c,
        const QbmmSourceStep& step, const Solver::CellState& caloric_guess,
        const Solver::TransportCellInventory& predecessor, std::span<const std::optional<QbmmQuadrature>> quadratures,
        const CellSpeciesState& material, const Faces::RawAmounts& raw_material,
        std::optional<QbmmRateState>& rate) const;
    QbmmRateState checked_qbmm_rate_state(const Solver::SourceStageContext& context, size_t c,
        const QbmmSourceStep& step, const Solver::CellState& caloric_guess,
        const Solver::TransportCellInventory& predecessor, const CellSpeciesState& material) const;
    void advance_qbmm_batches(const QbmmSourceStep& step, const Solver::TransportCellInventory& predecessor,
        const std::vector<FamilyBatch>& batches, const std::vector<MaterialTransferSlot>* slots,
        CellSpeciesState& material, Faces::RawAmounts& raw_material, std::span<double> number_changes,
        QbmmSourceStepResult& result) const;
    void book_qbmm_transfers(const FamilyBatch& row, const std::vector<MaterialTransferSlot>* slots,
        FrozenCapillaryStep* capillary, const std::vector<QbmmEventReceipt>& events,
        QbmmSourceStepResult& result) const;
    [[noreturn]] static void reject_qbmm_advance(const QbmmSourceStep& step, std::string_view population,
        QbmmEventStatus status, std::optional<size_t> failed_event, const std::string& diagnostic);
    void replay_qbmm_material(const QbmmSourceStep& step, const Solver::TransportCellInventory& predecessor,
        CellSpeciesState& material, Faces::RawAmounts& raw_material, QbmmSourceStepResult& result) const;
    void book_qbmm_step(size_t c, const QbmmSourceStepResult& result, Faces::LocalSourceAccumulator& sums) const;
    FrozenMaterialSourceTail apply_qbmm(const Solver::SourceStageContext& context, size_t c,
        const Solver::CellState& caloric_guess, CellSpeciesState& material, Faces::RawAmounts& raw_material,
        Faces::LocalSourceAccumulator& sums, QbmmStage& qbmm, FrozenCapillaryReplay* capillary) const;
    QbmmSourceStepResult advance_qbmm_source(const Solver::SourceStageContext& context, size_t c,
        const QbmmSourceStep& step, const Solver::CellState& caloric_guess, QbmmSourceState& state) const;
    bool qbmm_source_accurate(const QbmmSourceState& initial, const QbmmSourceState& coarse,
        const QbmmSourceState& fine, double step_fraction) const;
    FrozenMaterialSourceTail apply_qbmm_subcycled(const Solver::SourceStageContext& context, size_t c,
        const Solver::CellState& caloric_guess, CellSpeciesState& material, Faces::RawAmounts& raw_material,
        Faces::LocalSourceAccumulator& sums, QbmmStage& qbmm, size_t& schedule, size_t& retries,
        FrozenCapillaryReplay* capillary) const;
    FrozenCapillaryReplay capillary_predecessor(const Solver::TransportCellInventory& transported) const;
    Solver::CellState material_guess(const Solver::CellState& guess, const Solver::TransportCellInventory& transported,
        const CellSpeciesState& material) const;
    std::vector<double> qbmm_phase_volumes(
        Solver::CellState& guess, std::vector<std::optional<QbmmCapillaryFamilyState>>& capillary_states) const;
    void refresh_source_thermodynamics(
        const Solver::SourceStageContext& context, size_t c, Solver::CellState& guess) const;
    void add_material(size_t c, size_t p, size_t s, double amount, std::vector<Faces::MolarTerm>& terms,
        Faces::LocalSourceAccumulator& sums) const;
    void prepare_material_stages(const Solver::SourceStageContext& context, std::vector<CellSpeciesState>& donors,
        std::vector<Faces::RawAmounts>& raw_donors, Faces::LocalSourceAccumulator& sums,
        std::vector<std::vector<double>>& gross, std::span<const Solver::CellState> guesses,
        PressureConditionedThermalBatch* thermal, QbmmStage& qbmm, std::span<size_t> schedule, size_t& retries) const;
    void prepare_material_cell(const Solver::SourceStageContext& context, size_t c, CellSpeciesState& donor,
        Faces::RawAmounts& raw_donor, Faces::LocalSourceAccumulator& sums, std::vector<double>& gross,
        const Solver::CellState& caloric_guess, PressureConditionedThermalBatch* thermal, QbmmStage& qbmm,
        std::span<size_t> schedule, size_t& retries, bool has_qbmm) const;
    FrozenInterphasePlan prepare_interphase_cell(const Solver::SourceStageContext& context, size_t c,
        CellSpeciesState& donor, Faces::RawAmounts& raw_donor, Faces::LocalSourceAccumulator& sums,
        std::vector<double>& gross, Solver::CellState& guess,
        const std::vector<std::vector<std::array<long double, 2>>>& phase_parts,
        const std::vector<std::vector<long double>>& raw_energy, const std::vector<long double>& raw_declared) const;
    void prepare_sectional_sources(const Solver::SourceStageContext& current, std::vector<CellSpeciesState>& donors,
        std::vector<Faces::RawAmounts>& raw_donors, Faces::LocalSourceAccumulator& sums,
        std::vector<std::vector<double>>& gross, std::span<const Solver::CellState> guesses, const QbmmStage& qbmm,
        eqmom_native_detail::SourceBatch& sectional, eqmom_native_detail::SourceSchedules& eqmom_schedules,
        eqmom_source_detail::EqmomNodePreview* node, std::size_t node_phase) const;
    Prepared prepare_capillary(const Solver::SourceStageContext& context, std::span<size_t> schedule) const;
    void prepare_capillary_receipt(
        const Solver::SourceStageContext& context, std::span<size_t> schedule, Prepared& prepared) const;
    void finalize_source_receipt(const Solver::SourceStageContext& context, Faces::ComposedSourceStage& composed,
        std::shared_ptr<PressureConditionedThermalBatch>& thermal_batch,
        std::shared_ptr<eqmom_native_detail::SourceBatch>& eqmom_batch, QbmmStage& qbmm,
        std::span<const size_t> schedule, size_t substep_retries, Prepared& result) const;
    void finalize_population_sources(const Solver::SourceStageContext& context, size_t c, bool has_qbmm,
        const QbmmStage& qbmm, Prepared& result) const;
    void validate_material_endpoints(const Solver::SourceStageContext& context, const Prepared& result) const;
    void add_body_impulse(const Solver::TransportSnapshot& transport, const std::vector<CellSpeciesState>& endpoints,
        Faces::LocalSourceAccumulator& sums, std::vector<std::vector<double>>& gross) const;
    std::vector<Solver::GrossChannelMetadata> gross_event_channels(
        eqmom_native_detail::SourceBatch* sectional = nullptr) const;
};
} // namespace SimpleFluid::Reacting::reacting_mixture_detail
