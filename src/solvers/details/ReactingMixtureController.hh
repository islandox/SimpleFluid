/** @file ReactingMixtureController.hh
 * @brief Private layouts for the controller and its retained trials.
 */
#pragma once
#include "solvers/ReactingMixtureCoupler.hh"
#include "solvers/details/ReactingVentedSurface.hh"
#include "solvers/details/ReactingVesselThermal.hh"
#include <iosfwd>

namespace SimpleFluid::Reacting
{
namespace reacting_mixture_detail
{
using Solver = LowMachMixtureSolver;
struct SIMPLEFLUID_SOLVERS_LOCAL SourceEngine;
struct SIMPLEFLUID_SOLVERS_LOCAL SourceReceipt;
} // namespace reacting_mixture_detail

struct SIMPLEFLUID_SOLVERS_LOCAL ReactingMixtureCoupler::Trial::Data
{
    using Solver = reacting_mixture_detail::Solver;

    const ReactingMixtureCoupler* owner = nullptr;
    std::uint64_t revision = 0;
    Solver::Trial flow;
    Diagnostics diagnostics;
    std::vector<SpeciesSourceLedger> ledgers;
    std::vector<std::shared_ptr<const low_mach_faces::Receipt>> face_receipts;
    std::vector<MixturePopulationEventReceipt> population_events;
    std::optional<reacting_surface_detail::Candidate> vented_surface;
    std::shared_ptr<const vessel_thermal_detail::Candidate> vessel_thermal;
};

struct SIMPLEFLUID_SOLVERS_LOCAL ReactingMixtureCoupler::Implementation
{
    using Solver = reacting_mixture_detail::Solver;
    using SourceReceipt = reacting_mixture_detail::SourceReceipt;

    std::shared_ptr<Solver> flow;
    ReactingMixtureOptions options;
    std::optional<Solver::ControllerLease> lease;
    std::shared_ptr<const reacting_mixture_detail::SourceEngine> source_engine;
    std::shared_ptr<Solver::PlanarMotion> motion;
    std::optional<reacting_surface_detail::ReactingVentedSurface> vented_surface;
    std::optional<reacting_vessel_thermal_detail::ReactingVesselThermal> vessel_thermal;
    Diagnostics diagnostics;
    std::uint64_t generation = 0;
    std::string configuration_signature;

    Implementation(std::shared_ptr<Solver> solver, ReactingMixtureOptions controls);
    void validate_controller_options(const Solver::Mesh& mesh, bool moving);
    void validate_phase_bindings() const;
    void validate_face_options() const;
    void validate_flow_cells() const;
    std::string encode_configuration(const Solver::Mesh& mesh, bool moving) const;
    void append_chemistry_signature(std::ostream& signature) const;
    void append_population_signature(std::ostream& signature, bool moving) const;
    void append_participant_signature(std::ostream& signature) const;
    void construct_face_stages(const Solver::Mesh& mesh, bool moving);
    void construct_motion(const Solver::Mesh& mesh, bool moving);
    void acquire_lease(const std::string& schema_signature, bool moving);
    double prescribed_target(double dt) const;
    std::shared_ptr<const Solver::SourceStageProvider> make_source_provider(
        std::shared_ptr<SourceReceipt>& receipt) const;
    std::string source_provider_identity() const;
    Solver::Trial run_flow_preview(double dt, double target_surface, bool has_qbmm,
        std::shared_ptr<SourceReceipt>& receipt, std::optional<reacting_surface_detail::Preview>& vented_preview,
        vessel_thermal_detail::Transaction* vessel_tx) const;
    void validate_preview_receipt(const SourceReceipt& receipt, const Solver::Trial& flow_trial) const;
    void retain_preview(const ReactingMixtureCoupler* owner, Solver::Trial& flow_trial, SourceReceipt& receipt,
        std::optional<reacting_surface_detail::Preview>& vented_preview, bool has_qbmm,
        std::shared_ptr<Trial::Data>& data) const;
    Diagnostics totals(const std::vector<SpeciesSourceLedger>& ledgers, std::span<const Solver::CellSources> applied,
        std::span<const MixturePopulationEventReceipt> populations, const Solver::QbmmSourceCells& qbmm,
        const eqmom_native_detail::SourceBatch* sectional,
        std::span<const PressureConditionedThermalEvaluation> thermal, int correctors,
        const Solver::Diagnostics& flow_statistics) const;
};
} // namespace SimpleFluid::Reacting
