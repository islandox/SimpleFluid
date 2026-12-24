/** @file ReactingVentedSurface.hh
 * @brief Private surface closure and receiver transaction for native reacting flow.
 */
#pragma once

#include "solvers/PlanarFreeSurfaceModel.hh"
#include "solvers/ReactingMixtureCoupler.hh"

namespace SimpleFluid::Reacting::vented_detail
{
struct CoupledStep;
}

namespace SimpleFluid::Reacting::reacting_surface_detail
{
struct SIMPLEFLUID_SOLVERS_LOCAL Receiver;
struct SIMPLEFLUID_SOLVERS_LOCAL Checkpoint
{
    PlanarFreeSurfaceModel::StateSnapshot model;
    std::shared_ptr<const Receiver> receiver;
};

struct SIMPLEFLUID_SOLVERS_LOCAL Candidate
{
    PlanarFreeSurfaceModel::UpdatePreview model;
    std::shared_ptr<const Receiver> receiver;
};

struct SIMPLEFLUID_SOLVERS_LOCAL Preview
{
    LowMachMixtureSolver::Trial flow;
    Candidate surface;
    MixtureVentedSurfaceDiagnostics diagnostics;
};

class SIMPLEFLUID_SOLVERS_LOCAL ReactingVentedSurface
{
public:
    using StageFlow = std::function<std::optional<LowMachMixtureSolver::Trial>(double, vented_detail::CoupledStep*)>;

    ReactingVentedSurface(const LowMachMixtureSolver& flow, const ReactingMixtureOptions& options,
        const LowMachMixtureSolver::PlanarMotion& motion);

    [[nodiscard]] static std::string signature(const MixtureVentedSurfaceOptions& options);
    [[nodiscard]] std::span<const unsigned char> cap_faces() const noexcept { return d_cap_faces; }
    [[nodiscard]] Preview preview(const LowMachMixtureSolver& flow, const ReactingMixtureOptions& options,
        const LowMachMixtureSolver::PlanarMotion& motion, double dt, const StageFlow& stage_flow) const;
    [[nodiscard]] MixtureVentedSurfaceDiagnostics initial_diagnostics() const;
    [[nodiscard]] static MixtureVentedSurfaceDiagnostics checkpoint_diagnostics(
        const Checkpoint& checkpoint, int height_iterations, double geometry_elevation);

    [[nodiscard]] Checkpoint checkpoint() const;
    [[nodiscard]] Checkpoint prepare_commit(const Candidate& preview) const;
    [[nodiscard]] Checkpoint prepare_restore(const Checkpoint& saved) const;
    [[nodiscard]] std::vector<std::byte> serialize_state() const;
    [[nodiscard]] Checkpoint prepare_restore_state(
        std::span<const std::byte> payload, const SpeciesCatalog& catalog) const;
    void publish(Checkpoint&& candidate) noexcept;

private:
    std::vector<unsigned char> d_cap_faces;
    std::unique_ptr<PlanarFreeSurfaceModel> d_model;
    std::shared_ptr<const Receiver> d_receiver;
    double d_initial_elevation = 0;
};
} // namespace SimpleFluid::Reacting::reacting_surface_detail
