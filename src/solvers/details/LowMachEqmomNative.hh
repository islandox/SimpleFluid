/** @file LowMachEqmomNative.hh
 * @brief Sectional family adapters for the native Low-Mach transaction.
 */
#pragma once

#include "solvers/details/LowMachEqmomState.hh"

namespace SimpleFluid::Reacting::eqmom_native_detail
{
using Flow = LowMachMixtureSolver;
using Mesh = Flow::Mesh;
using LO = Flow::Pack::local_ordinal_type;
using Face = Flow::Traits::scalar_face_type;
using Vector = Flow::Vector;
using PhaseFaces = std::vector<std::vector<Flow::EqmomPhaseFaceFlux>>;

[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL inline bool bound(const Flow::Options& options, size_t phase)
{
    return !options.eqmom_families.empty() && bool(options.eqmom_families[phase]);
}

SIMPLEFLUID_SOLVERS_LOCAL void validate_configuration(
    const Mesh& mesh, const Flow::Options& options, std::span<const std::shared_ptr<const MixtureThermodynamics>> eos);
SIMPLEFLUID_SOLVERS_LOCAL void validate_geometry(const Mesh& mesh, bool moving);
SIMPLEFLUID_SOLVERS_LOCAL void certify_initial(const Flow::Options& options, Flow::CellState& cell,
    std::vector<std::vector<detail::CompensatedSum<double>>>& projection);
SIMPLEFLUID_SOLVERS_LOCAL void validate_accepted_stock(const Flow::Options& options, const Flow::CellState& cell);

/** Recover the endpoint drift momentum and report any nonzero sample slip. */
SIMPLEFLUID_SOLVERS_LOCAL bool recover_drift(const Flow::Options& options, Flow::CellState& cell, double bulk_volume);

[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL PhaseFaces transport(const Flow::Options& options,
    std::span<const std::shared_ptr<const MixtureThermodynamics>> eos, const Flow::State& accepted, Flow::State& trial,
    const Face& absolute_carrier, double dt, const FVM::ALEControlVolumeState* ale,
    std::span<const eqmom_transport_detail::EqmomPlanarFaceGeometry> old_faces,
    const std::vector<std::vector<double>>& old_volumes, std::vector<std::vector<double>>& advected_volumes,
    Flow::Diagnostics& diagnostics, double& local_energy_transport, bool& moving_sample,
    const vented_detail::Boundary* vented = nullptr);

SIMPLEFLUID_SOLVERS_LOCAL void reduce_projections(const Mesh& mesh,
    const std::vector<std::vector<detail::CompensatedSum<double>>>& local, std::vector<EqmomExpandedMoments>& global);
SIMPLEFLUID_SOLVERS_LOCAL void validate_sources(const Flow::Options& options, const Flow::TransportSnapshot& transport,
    std::span<const Flow::CellSources> sources, const SourceBatch& batch);
SIMPLEFLUID_SOLVERS_LOCAL void validate_moment_budget(const Mesh& mesh, const Flow::Options& options,
    const Flow::State& before, const Flow::State& after, const SourceBatch* sources,
    std::vector<EqmomExpandedMoments>& projection,
    std::span<const std::optional<Flow::EqmomEscapeReceipt>> escape = {});
} // namespace SimpleFluid::Reacting::eqmom_native_detail
