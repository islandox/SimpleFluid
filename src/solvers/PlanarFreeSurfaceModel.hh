/**
 * @file PlanarFreeSurfaceModel.hh
 * @brief Transactional planar free-surface model and pressure iteration.
 */
#pragma once

#include "dataclass/TpetraTypes.hh"
#include "equations/PlanarFreeSurfaceClosure.hh"

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace SimpleFluid
{
namespace Reacting::reacting_surface_detail
{
class SIMPLEFLUID_SOLVERS_LOCAL ReactingVentedSurface;
}

/** Stable setup diagnostic for a solver that lacks mutable ALE ownership. */
inline constexpr std::string_view planar_ale_unavailable_diagnostic =
    "free_surface_model 'planarALE' requires the mutable native solver constructor and the supported conservative "
    "ALE model matrix.";

/** Compatibility alias retained for callers of the earlier diagnostic name. */
inline constexpr std::string_view planar_ale_immutable_mesh_diagnostic = planar_ale_unavailable_diagnostic;

/**
 * Fixed-grid planar inventory closure.
 *
 * This is deliberately a weak geometry-feedback approximation: it reports a
 * planar level but does not mask cells, move the mesh, or modify transport.
 */
class SIMPLEFLUID_SOLVERS_EXPORT PlanarFreeSurfaceModel
{
public:
    /** Opaque accepted-state snapshot used by an outer solver transaction. */
    class StateSnapshot
    {
    public:
        StateSnapshot(StateSnapshot&&) noexcept = default;
        StateSnapshot& operator=(StateSnapshot&&) noexcept = default;
        StateSnapshot(const StateSnapshot&) = delete;
        StateSnapshot& operator=(const StateSnapshot&) = delete;
        ~StateSnapshot() = default;

    private:
        friend class PlanarFreeSurfaceModel;
        friend class Reacting::reacting_surface_detail::ReactingVentedSurface;
        StateSnapshot() = default;

        const PlanarFreeSurfaceModel* d_owner = nullptr;
        std::unique_ptr<HeadspaceModel> d_headspace;
        bool d_initialized = false;
        real_t d_initial_pool_level = 0.0;
        GasMolesBySpecies d_initial_gas_moles;
        GasMolesBySpecies d_committed_escaped_moles;
        GasMoleSums d_committed_escape_sums;
        FreeSurfaceDiagnostics d_diagnostics;
        std::size_t d_update_generation = 0;
    };

    /** Opaque non-mutating closure result committed by generation. */
    class UpdatePreview
    {
    public:
        [[nodiscard]] const FreeSurfaceDiagnostics& diagnostics() const noexcept { return d_diagnostics; }
        [[nodiscard]] real_t headspacePressure() const noexcept { return d_headspace.pressure; }

    private:
        friend class PlanarFreeSurfaceModel;
        UpdatePreview(const PlanarFreeSurfaceModel* owner, std::size_t generation, HeadspaceState headspace,
            GasMolesBySpecies escaped_moles, FreeSurfaceDiagnostics diagnostics) noexcept
            : d_owner(owner), d_generation(generation), d_headspace(std::move(headspace)),
              d_escaped_moles(std::move(escaped_moles)), d_diagnostics(std::move(diagnostics))
        {
        }

        const PlanarFreeSurfaceModel* d_owner = nullptr;
        std::size_t d_generation = 0;
        HeadspaceState d_headspace;
        GasMolesBySpecies d_escaped_moles;
        FreeSurfaceDiagnostics d_diagnostics;
    };

    PlanarFreeSurfaceModel(std::shared_ptr<const VesselVolumeMap> volume_map, std::unique_ptr<HeadspaceModel> headspace,
        FreeSurfaceCouplingOptions coupling = {}, real_t validity_warning_relative_level_change = 0.05,
        real_t configured_level_underflow = 0.0, real_t configured_level_overflow = 0.0);

    void initialize(const FreeSurfaceUpdate& update);
    [[nodiscard]] UpdatePreview previewUpdate(const FreeSurfaceUpdate& update) const;
    void commitUpdate(const UpdatePreview& preview);
    void update(const FreeSurfaceUpdate& update);

    /** Capture every mutable accepted ledger and headspace state.
     * With distributed controller guards installed, capture/restore are collective.
     */
    [[nodiscard]] StateSnapshot snapshot() const;
    /** Restore accepted state and monotonically invalidate all outstanding previews. */
    void restore(const StateSnapshot& snapshot);

    [[nodiscard]] bool initialized() const noexcept;
    [[nodiscard]] FreeSurfaceDiagnostics diagnostics() const;
    [[nodiscard]] real_t headspacePressure() const noexcept;
    [[nodiscard]] const VesselVolumeMap& volumeMap() const noexcept;
    [[nodiscard]] const HeadspaceModel& headspace() const noexcept;
    /** Cumulative exact gas transfer committed through this model [mol/species]. */
    [[nodiscard]] const GasMolesBySpecies& committedEscapedMoles() const noexcept;
    [[nodiscard]] static constexpr std::string_view approximationLabel() noexcept
    {
        return "fixed-grid planar volume budget (weak geometry-feedback approximation)";
    }

private:
    template<TpetraTypePack> friend class MultiphysicsSolverCoupler;
    friend class Reacting::reacting_surface_detail::ReactingVentedSurface;
    /** MPI-free preparation for a jointly published vented flow and geometry transaction. */
    [[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL StateSnapshot prepare_vented_update(const UpdatePreview& preview) const;
    [[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL StateSnapshot prepare_restore(const StateSnapshot& snapshot) const;
    SIMPLEFLUID_SOLVERS_LOCAL void publish_state(StateSnapshot&& candidate) noexcept;
    using local_failure_fence_type = std::function<void(std::string_view, const std::function<void()>&)>;
    using replicated_check_type = std::function<void(std::string_view, const std::string&)>;
    SIMPLEFLUID_SOLVERS_LOCAL void install_collective_guards(
        local_failure_fence_type fence, replicated_check_type replicated);
    SIMPLEFLUID_SOLVERS_LOCAL void local_stage(std::string_view label, const std::function<void()>& operation) const;
    SIMPLEFLUID_SOLVERS_LOCAL void replicated_update(const FreeSurfaceUpdate& update) const;
    SIMPLEFLUID_SOLVERS_LOCAL void replicated_headspace(const HeadspaceState& state) const;
    SIMPLEFLUID_SOLVERS_LOCAL real_t checked_callback_volume(
        const std::function<real_t(real_t)>& callback, real_t pressure, const char* label, bool allow_negative) const;
    local_failure_fence_type d_local_failure_fence;
    replicated_check_type d_replicated_check;

    using ClosureResult = detail::planar_free_surface::Trial;

    [[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL ClosureResult solveClosure(const FreeSurfaceUpdate& update) const;
    [[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL ClosureResult solveClosed(const FreeSurfaceUpdate& update) const;
    [[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL ClosureResult evaluateTrial(
        const FreeSurfaceUpdate& update, std::optional<real_t> closed_pressure) const;
    [[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL FreeSurfaceDiagnostics makeDiagnostics(
        const ClosureResult& closure, const FreeSurfaceUpdate& update, bool initializing) const;
    SIMPLEFLUID_SOLVERS_LOCAL void validateUpdate(const FreeSurfaceUpdate& update, bool initializing) const;

    std::shared_ptr<const VesselVolumeMap> d_volume_map;
    std::unique_ptr<HeadspaceModel> d_headspace;
    FreeSurfaceCouplingOptions d_coupling;
    real_t d_validity_warning_relative_level_change;
    real_t d_configured_level_underflow;
    real_t d_configured_level_overflow;
    bool d_initialized = false;
    real_t d_initial_pool_level = 0.0;
    GasMolesBySpecies d_initial_gas_moles;
    GasMolesBySpecies d_committed_escaped_moles;
    GasMoleSums d_committed_escape_sums;
    FreeSurfaceDiagnostics d_diagnostics;
    std::size_t d_update_generation = 0;
};

/** Construct the enabled planar-volume-budget model; disabled returns null. */
SIMPLEFLUID_SOLVERS_EXPORT std::unique_ptr<PlanarFreeSurfaceModel> make_planar_free_surface_model(
    const FreeSurfaceOptions& options);

} // namespace SimpleFluid
