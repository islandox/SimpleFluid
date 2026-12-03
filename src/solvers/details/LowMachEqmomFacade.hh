/** @file LowMachEqmomFacade.hh
 * @brief Private adapters shared by the EQMOM public solver entry points.
 */
#pragma once

#include "solvers/LowMachEqmom.hh"
#include "solvers/details/LowMachEqmomTransport.hh"

namespace SimpleFluid::Reacting::eqmom_solver_detail
{
struct SIMPLEFLUID_SOLVERS_LOCAL EqmomPlanarTransportGeometry
{
    const EqmomMesh* mesh = nullptr;
    std::uint64_t epoch = 0;
    std::size_t axis = 0;
    std::vector<eqmom_transport_detail::EqmomPlanarFaceGeometry> faces;
    std::optional<std::vector<unsigned char>> escape_faces;
    std::vector<std::size_t> top_face_rows;
};

struct SIMPLEFLUID_SOLVERS_LOCAL EqmomPlanarTransportPreview
{
    eqmom_transport_detail::EqmomTransportResult transport;
    std::vector<std::size_t> top_face_rows; ///< The forward packets on these rows are the integrated escape.
};

/** Capture the accepted face geometry and optional upper cap before opening a motion trial. */
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL EqmomPlanarTransportGeometry capture_planar_transport_geometry(
    const EqmomFaceField& face_layout, std::size_t axis, double accepted_surface,
    std::optional<std::string_view> top_boundary = {});

/** Preview transport from accepted stocks against the caller's live ALE trial, before endpoint pressure work. */
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL EqmomPlanarTransportPreview preview_planar_transport(
    const EqmomFaceField& absolute_carrier, const EqmomSolverState& accepted, const FVM::ALEControlVolumeState& ale,
    const EqmomPlanarTransportGeometry& old_geometry, double duration_s, const EqmomSolverOptions& options,
    bool split_carrier_material_volume = false, std::span<const double> prescribed_surface_tension = {},
    const EqmomBetaReductionPolicy* beta_reduction = nullptr);

[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL eqmom_transport_detail::EqmomFamilyCellState private_cell(
    const EqmomSolverCell& cell);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL eqmom_transport_detail::EqmomTransportFieldState private_state(
    const EqmomSolverState& state);
SIMPLEFLUID_SOLVERS_LOCAL void require_bindings(const EqmomMesh& mesh, const EqmomSolverState& state);

[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL EqmomAdvancementResult advance_fixed(
    const EqmomFaceField& carrier, const EqmomSolverState& state, double duration_s, const EqmomSolverOptions& options);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL EqmomPlanarEscapeResult advance_planar(const EqmomFaceField& carrier,
    const EqmomSolverState& state, EqmomPlanarMotion& motion, double target_surface, double duration_s,
    const EqmomSolverOptions& options, std::optional<std::string_view> top_boundary = {});
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL EqmomSolverState migrate(const EqmomMesh& mesh,
    const QbmmPopulationSchema& legacy, std::span<const EqmomLegacyCell> cells, const EqmomSolverBinding& target);
} // namespace SimpleFluid::Reacting::eqmom_solver_detail
