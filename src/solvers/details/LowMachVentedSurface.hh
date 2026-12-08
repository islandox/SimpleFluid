/** @file LowMachVentedSurface.hh
 * @brief Frozen vent boundary and conservative cap accounting for native low-Mach flow.
 */
#pragma once

#include "solvers/LowMachMixtureSolver.hh"
#include "utils/CompensatedSum.hh"

namespace SimpleFluid::Reacting::vented_detail
{
using Flow = LowMachMixtureSolver;
using Mesh = Flow::Mesh;
using LO = Flow::Pack::local_ordinal_type;
using ScalarField = Flow::Traits::scalar_cell_type;

struct SIMPLEFLUID_SOLVERS_LOCAL Boundary
{
    double ambient_pressure;
    std::span<const unsigned char> cap_faces; ///< Native local-face order, including overlap.
    bool escape_eqmom = false;

    [[nodiscard]] bool cap(LO face) const { return cap_faces[static_cast<size_t>(face)] != 0; }
};

SIMPLEFLUID_SOLVERS_LOCAL void validate_boundary(const Mesh& mesh, const Flow::Options& options,
    const Boundary& boundary, size_t axis, std::optional<Flow::Vector> acceleration);

/** Uniform mechanical gauge relative to ambient, extrapolated hydrostatically to the cap. */
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL double top_pressure_offset(const Mesh& mesh, const Boundary& boundary,
    const ScalarField& density, const ScalarField& mechanical, Flow::Vector acceleration);
SIMPLEFLUID_SOLVERS_LOCAL void anchor_pressure(const Mesh& mesh, const Boundary& boundary, const ScalarField& density,
    ScalarField& mechanical, Flow::Vector acceleration);

struct SIMPLEFLUID_SOLVERS_LOCAL EscapeTotals
{
    double mass = 0., energy = 0.;
    std::vector<double> moles;
    Flow::Vector momentum{};
};

[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL EscapeTotals accumulate_escape(const Mesh& mesh, const Flow::Options& options,
    const Boundary& boundary, std::span<const Flow::PhaseFaceTransport> faces,
    std::vector<std::optional<Flow::EqmomEscapeReceipt>>& published);
SIMPLEFLUID_SOLVERS_LOCAL void add_escape_impulse(
    const Flow::PhaseFaceTransport& face, std::array<detail::CompensatedSum<double>, 3>& impulse);
} // namespace SimpleFluid::Reacting::vented_detail
