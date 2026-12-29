/** @file LowMachVentedSurface.hh
 * @brief Frozen vent boundary and conservative cap accounting for native low-Mach flow.
 */
#pragma once

#include "solvers/LowMachMixtureSolver.hh"
#include "solvers/details/LowMachGasResponse.hh"
#include "utils/CompensatedSum.hh"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <functional>
#include <optional>
#include <vector>

namespace SimpleFluid::Reacting::vented_detail
{
using Flow = LowMachMixtureSolver;
using Mesh = Flow::Mesh;
using LO = Flow::Pack::local_ordinal_type;
using ScalarField = Flow::Traits::scalar_cell_type;

/** An unsuccessful projected iterate, signalled on all ranks before donor reuse. */
struct SIMPLEFLUID_SOLVERS_LOCAL ProjectedPressureOutsideDomain final : std::exception
{
    double volume_residual;
    int correctors, source_evaluations;

    explicit ProjectedPressureOutsideDomain(const Flow::Diagnostics& diagnostics) noexcept
        : volume_residual(diagnostics.vented_surface->volume_residual_m3), correctors(diagnostics.correctors),
          source_evaluations(diagnostics.source_evaluations)
    {
    }

    const char* what() const noexcept override
    {
        return "Vented height projects an occupied phase outside its pressure domain.";
    }
};

/** A nonlinear initial guess, never a transport baseline. All faces are owner-oriented. */
struct SIMPLEFLUID_SOLVERS_LOCAL HeightSeed
{
    struct Face
    {
        Flow::Vector area{}, velocity{};
        double flux = 0., sweep = 0.;

        [[nodiscard]] double projected_flux(Flow::Vector next_area, double next_sweep) const
        {
            detail::CompensatedSum<double> rate;
            rate += flux;
            rate += -sweep;
            rate += next_sweep;
            rate += velocity.dot(next_area - area);
            return rate.value();
        }
    };
    double pressure = 0.;
    std::vector<Flow::CellState> cells;
    std::vector<std::vector<double>> resolution;
    std::vector<double> lagged_conductivity; ///< Eddy conductivity guess on owned cells, W/(m K).
    std::vector<Face> faces;

    void capture_faces(const Mesh& mesh, const Flow::Traits::vector_cell_type& velocity,
        const Flow::Traits::scalar_face_type& flux, std::span<const double> sweep);
    [[nodiscard]] bool admissible(const Flow::Options& options, size_t cell, Flow::Vector velocity, double gauge) const;
    [[nodiscard]] bool prepare(
        const Mesh& mesh, const Flow::Options& options, const Flow::State& accepted, std::span<const double> sweep);
};

/** On stable nucleating support, extend a screened height step only when
 * two successive volume defects approach zero from the same side.
 */
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL inline double extend_screened_step(
    double screened, double area_step, double residual, double previous_residual, double height_change)
{
    if (std::signbit(residual) != std::signbit(previous_residual) || std::abs(residual) >= std::abs(previous_residual))
        return screened;
    const double secant = height_change * (residual / (previous_residual - residual));
    if (!std::isfinite(secant) || std::signbit(secant) != std::signbit(screened))
        return screened;
    const double cap = std::min(std::abs(area_step), 2. * std::abs(screened));
    return std::copysign(std::max(std::abs(screened), std::min(std::abs(secant), cap)), screened);
}

/** Preserve the face contribution before adding any storage. A packed
 * diagonal may have lost the entire face term to rounding.
 */
struct SIMPLEFLUID_SOLVERS_LOCAL FrozenPressureDiagonal
{
    size_t slot;
    double face;
    [[nodiscard]] double with_storage(double storage) const { return face + storage; }
};

/** Shared by all geometry frames of one coupled preview. The controller owns the
 * height search and the flow corrector supplies a new proposal after projection.
 */
struct SIMPLEFLUID_SOLVERS_LOCAL CoupledStep
{
    // Frozen pressure response to replacing the distributed volume
    // defect with a cap sweep. Valid only for the next height proposal.
    struct CapResponse
    {
        double fraction = 0.;
        std::vector<double> pressure_per_rate;
    } cap;
    // Valid only between projection and the height decision on this frame.
    std::function<void(CoupledStep&, double)> refresh_cap;
    int evaluations = 0;
    double volume_absolute = 0., volume_relative = 0.;
    double level_absolute_volume = 0., level_relative = 0.;
    double area = 0., lower = 0., upper = 0.;
    double residual = 0.;
    using GasResponse = vented_detail::GasResponse;
    bool predict = false;
    bool stationary_contact = false; ///< Local eligibility for an exactly zero pressure increment.
    double pressure_tolerance = 0.;
    std::vector<PressureInterval> intervals;
    std::vector<double> fixed_compliance;
    std::vector<double> active_compliance; ///< Final tangent for the uniform-column fallback, if a branch changed.
    std::vector<GasResponse> response;
    // The column depth divided by the distance travelled in dt by
    // a pressure disturbance. Remains active across phase switches.
    std::optional<double> screening;
    bool support_changed = false; ///< Local latch until the next height proposal.
    bool stable_response = false; ///< Agreed across all ranks for the current proposal.
    int deferred_sweeps = 0;
    double previous_projection = 0.; ///< Last provisional volume move request.

    void invalidate_sensitivity()
    {
        active_compliance.clear();
        cap = {};
        refresh_cap = {};
    }

    // Test the prerequisites that do not depend on the endpoint tangent.
    [[nodiscard]] bool may_defer_sweep(int iteration, double projected) const
    {
        return screening && std::abs(projected) < std::abs(previous_projection) &&
               (iteration == 0 ? stable_response : deferred_sweeps < 2);
    }

    // Only the next iterate is affected. A measured or rate-driven move
    // always takes priority over an unresolved provisional correction.
    [[nodiscard]] bool defer_sweep(int iteration, double projected, double threshold, bool eligible)
    {
        if (iteration == 0)
            deferred_sweeps = 0;
        // An ordinary hold can have a vanishing projection while the
        // pressure modes settle. Compare only actual requests to move.
        if (!eligible)
            return false;
        const bool possible = may_defer_sweep(iteration, projected);
        previous_projection = projected;
        if (!possible || refresh_cap || !(cap.fraction > 0. && std::abs(projected) * cap.fraction <= threshold))
            return false;
        ++deferred_sweeps;
        stable_response = false;
        return true;
    }

    void damp_restage_pressure(Flow::State& guess, const eqmom_native_detail::SourceBatch& sources) const;
    void update_screening(
        const Mesh& mesh, const Flow::State& accepted, std::span<const double> susceptibility, double dt);

    // A cold frame cannot continue the last pressure fit. Keep the shared
    // outer budget and geometric bounds across all restaging attempts.
    void reset_pressure_response()
    {
        predict = false;
        stationary_contact = false;
        intervals.clear();
        response.clear();
        fixed_compliance.clear();
        invalidate_sensitivity();
        previous_projection = 0.;
        deferred_sweeps = 0;
        screening.reset();
        stable_response = false;
        support_changed = true;
    }

    // A zero result requests an ordinary tangent refresh. Only certify
    // the unbounded screened proposal if it survives height rounding.
    [[nodiscard]] double represented_cap_rate(double elevation, double predicted, double dt) const
    {
        if (!(screening.value_or(0.) > 0. && cap.fraction > 0.))
            return 0.;
        // The controller adds the screened displacement to the current
        // elevation. Require the fused and separately rounded proposals
        // to agree even under contraction across statements.
        const double displacement = predicted / area;
        const volatile double increment = displacement * cap.fraction;
        const double next = elevation + increment;
        if (next != std::fma(displacement, cap.fraction, elevation) || !(next >= lower && next <= upper) ||
            next == elevation)
            return 0.;
        return ((next - elevation) / dt) * area;
    }

    [[nodiscard]] bool can_move(double elevation, double correction) const
    {
        return std::clamp(elevation + correction / area, lower, upper) != elevation;
    }
};

/** Inventory shared by the synchronous height trials of one controller preview. */
struct SIMPLEFLUID_SOLVERS_LOCAL AcceptedSnapshot
{
    Flow::State state;
    std::optional<std::uint64_t> generation; ///< An empty owner also has an initialized snapshot.
    std::vector<std::vector<double>> volumes, caloric_scales;
    std::vector<std::optional<ScalarField>> carrier_densities;
    std::vector<double> carrier_control_volumes;
    std::uint64_t carrier_layout = 0;
    std::vector<std::vector<std::array<QbmmCapillaryBranchOptions, 2>>> capillary_seeds;
    bool reusable_sample = false;
};

struct SIMPLEFLUID_SOLVERS_LOCAL HeightHistory;
struct SIMPLEFLUID_SOLVERS_LOCAL Boundary
{
    double ambient_pressure;
    std::span<const unsigned char> cap_faces; ///< Native local-face order, including overlap.
    bool escape_eqmom = false;
    EqmomEscapePolicy escape_policy = EqmomEscapePolicy::CapillaryFree;
    HeightHistory* heights = nullptr; ///< Borrowed from this controller preview only.
    CoupledStep* coupled = nullptr;
    AcceptedSnapshot* snapshot = nullptr; ///< Borrowed for the duration of this height search.

    [[nodiscard]] bool cap(LO face) const { return cap_faces[static_cast<size_t>(face)] != 0; }
};

/** Retain only kinematics for the earlier of two converged samples. */
struct SIMPLEFLUID_SOLVERS_LOCAL HeightHistory
{
    struct Point
    {
        Flow::Vector velocity;
        double mechanical_pressure;
    };
    struct Sample
    {
        double elevation = 0.;
        std::vector<Point> cells;
        std::vector<HeightSeed::Face> faces;
    };
    std::optional<HeightSeed> latest;
    std::optional<Sample> earlier;
    double previous = 0., target = 0., bottom = 0.;
    size_t axis = 0;
    bool full_height = false;

    [[nodiscard]] bool prepare(const Mesh& mesh, const Flow::Options& options, const Flow::State& accepted,
        const Boundary& boundary, const FVM::ALEControlVolumeState& ale, double dt, Flow::Vector acceleration);
};

SIMPLEFLUID_SOLVERS_LOCAL void validate_boundary(const Mesh& mesh, const Flow::Options& options,
    const Boundary& boundary, size_t axis, std::optional<Flow::Vector> acceleration);

/** The compatible inner projection alone cannot authorize a vented height. */
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL inline bool satisfies_flow_gates(
    const Flow::Options& controls, const Flow::Diagnostics& diagnostics)
{
    const auto& surface = diagnostics.vented_surface.value();
    return std::abs(surface.volume_residual_m3) <= controls.volume_relative_tolerance * surface.mesh_volume_m3 &&
           diagnostics.maximum_occupancy_error <= controls.volume_relative_tolerance &&
           diagnostics.maximum_continuity_residual <=
               controls.continuity_tolerance * std::max(1., surface.physical_continuity_scale);
}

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
