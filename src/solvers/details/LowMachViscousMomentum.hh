/** @file LowMachViscousMomentum.hh
 * @brief Physical wall conditions and conservative viscous momentum for the native low-Mach solver.
 */
#pragma once

#include "FVM/CellOperators.hh"
#include "equations/VariableDensityMomentumEquation.hh"
#include "solvers/LowMachMixtureSolver.hh"
#include "utils/CompensatedSum.hh"
#include <array>
#include <optional>
#include <vector>

namespace SimpleFluid::Reacting::viscous_momentum_detail
{
using Flow = LowMachMixtureSolver;
using Mesh = Flow::Mesh;
using LO = Flow::Pack::local_ordinal_type;
using Vector = Flow::Vector;
using VectorField = Flow::Traits::vector_cell_type;
using TractionField = Flow::Traits::vector_face_type;
using ScalarField = Flow::Traits::scalar_cell_type;
using GradientCache = FVM::CellGradientCache<Flow::Pack, Mesh>;
using Momentum = VariableDensityMomentumEquation<Flow::Pack, Mesh>;
using BoundaryViscosity = FVM::MeshBoundaryCache<Flow::Pack, Mesh>;

SIMPLEFLUID_SOLVERS_LOCAL inline bool enabled(const Flow::Options& options) noexcept
{
    return options.wall_momentum.policy == Flow::WallMomentumPolicy::PhysicalViscousWalls;
}

SIMPLEFLUID_SOLVERS_LOCAL void validate_options(const Mesh& mesh, const Flow::Options& options);
SIMPLEFLUID_SOLVERS_LOCAL void validate_fixed(const Mesh& mesh, const Flow::Options& options);
SIMPLEFLUID_SOLVERS_LOCAL void validate_planar(
    const Mesh& mesh, const Flow::Options& options, size_t axis, double surface, bool moving_cap, bool vented = false);

struct SIMPLEFLUID_SOLVERS_LOCAL WallLedger
{
    std::array<detail::CompensatedSum<double>, 3> impulse, magnitude;
    detail::CompensatedSum<double> work;
};

/** Material-wall velocity and component conditions shared by momentum and turbulence. */
class SIMPLEFLUID_SOLVERS_LOCAL BoundaryVelocity
{
public:
    BoundaryVelocity(const Mesh& mesh, const Flow::WallMomentumOptions& options, const FVM::ALEControlVolumeState* ale,
        bool validate_trial_geometry = false);

    [[nodiscard]] BoundaryConditionType type(int patch, size_t index) const;
    [[nodiscard]] BoundaryCondition component(int patch, size_t index, size_t axis) const;
    [[nodiscard]] Vector value(int patch, size_t index) const;

private:
    friend class WallMomentum;
    struct Face
    {
        Vector velocity{};
        std::array<bool, 3> dirichlet{};
        BoundaryConditionType type = BoundaryConditionType::Neumann;
        int batch = 0;
        size_t index = 0;
    };

    const Mesh& d_mesh;
    std::vector<Face> d_walls;
};

class SIMPLEFLUID_SOLVERS_LOCAL WallMomentum
{
public:
    WallMomentum(SP<const Mesh> mesh, const Flow::WallMomentumOptions& options, const FVM::ALEControlVolumeState* ale,
        bool composite_skew);

    Momentum::boundary_type boundary() const;
    Momentum::boundary_value_type boundary_value() const;
    [[nodiscard]] bool has_deferred_diffusion() const noexcept { return d_deferred_diffusion; }
    void prepare_explicit_traction(const VectorField& lagged, const ScalarField& mu, const GradientCache& cache,
        const BoundaryViscosity* wall_mu = nullptr);
    [[nodiscard]] Vector explicit_force(LO cell) const;
    [[nodiscard]] double convergence_error(const VectorField& projected, const ScalarField& mu, const ScalarField& rho,
        const GradientCache& cache, double dt, double tolerance, const BoundaryViscosity* wall_mu = nullptr);
    [[nodiscard]] WallLedger wall_ledger(const VectorField& predicted, const ScalarField& mu, double dt,
        const BoundaryViscosity* wall_mu = nullptr) const;

private:
    [[nodiscard]] double face_viscosity(
        LO face, LO owner, const ScalarField& mu, const BoundaryViscosity* wall_mu) const;
    [[nodiscard]] Vector net_traction(LO cell, const TractionField& traction) const;
    void assemble_explicit_traction(const VectorField& velocity, const ScalarField& mu, const GradientCache& cache,
        const BoundaryViscosity* wall_mu, TractionField& traction);

    struct ExplicitStress
    {
        explicit ExplicitStress(SP<const Mesh> mesh);

        ScalarField component;
        std::array<VectorField, 3> gradients;
        TractionField traction;
        std::vector<Vector> lagged_velocity;
        bool active = false;
    };

    SP<const Mesh> d_mesh;
    BoundaryVelocity d_boundary;
    const bool d_deviatoric;
    const bool d_deferred_diffusion;
    std::optional<ExplicitStress> d_explicit_stress;
    std::optional<TractionField> d_candidate_traction;
};
} // namespace SimpleFluid::Reacting::viscous_momentum_detail
