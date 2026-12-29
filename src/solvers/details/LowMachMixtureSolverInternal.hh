/** @file LowMachMixtureSolverInternal.hh
 * @brief Private native low-Mach state shared by the solver implementation units.
 */
#pragma once

#include "FVM/CellOperators.hh"
#include "FVM/TransportSystem.hh"
#include "equations/VariableDensityMomentumEquation.hh"
#include "materials/MixtureTransportProperties.hh"
#include "solvers/BelosLinearSolver.hh"
#include "solvers/LowMachMixtureSolver.hh"
#include "solvers/LowMachPressureDriver.hh"
#include "solvers/ReactingMixtureCoupler.hh"
#include "solvers/VariableDensityMomentumDriver.hh"
#include "utils/CompensatedSum.hh"
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace SimpleFluid::FVM
{
template<TpetraTypePack Pack> class CarrierMultiVectorBuffer;
}

namespace SimpleFluid::Reacting::transport_consistency_detail
{
struct SIMPLEFLUID_SOLVERS_LOCAL BatchedWorkspace;
enum class Quantity;
} // namespace SimpleFluid::Reacting::transport_consistency_detail

namespace SimpleFluid::Reacting::low_mach_detail
{
using Solver = LowMachMixtureSolver;
using LO = Solver::Pack::local_ordinal_type;
using GO = Solver::Pack::global_ordinal_type;
using ScalarField = Solver::Traits::scalar_cell_type;
using VectorField = Solver::Traits::vector_cell_type;
using FaceField = Solver::Traits::scalar_face_type;
using NativeSum = detail::CompensatedSum<double>;

SIMPLEFLUID_SOLVERS_LOCAL inline void check(bool valid, const char* message)
{
    if (!valid)
        throw std::invalid_argument(message);
}

SIMPLEFLUID_SOLVERS_LOCAL inline std::optional<std::array<double, 3>> acceleration_components(
    const std::optional<Solver::Vector>& acceleration)
{
    if (!acceleration)
        return std::nullopt;
    return std::array<double, 3>{acceleration->x, acceleration->y, acceleration->z};
}

SIMPLEFLUID_SOLVERS_LOCAL inline std::optional<Solver::Vector> acceleration_vector(
    const std::optional<std::array<double, 3>>& acceleration)
{
    if (!acceleration)
        return std::nullopt;
    return Solver::Vector(*acceleration);
}

SIMPLEFLUID_SOLVERS_LOCAL inline double fused(double a, double b, double c)
{
#if defined(__GNUC__) && defined(__FMA__)
    return __builtin_fma(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

SIMPLEFLUID_SOLVERS_LOCAL inline void add_product(NativeSum& sum, double a, double b)
{
    const double product = a * b;
    sum += product;
    if (std::isfinite(product))
        sum += fused(a, b, -product);
}

SIMPLEFLUID_SOLVERS_LOCAL inline double phase_mass(const PhaseThermalState& phase)
{
    double mass = 0;
    for (size_t s = 0; s < phase.moles.size(); ++s)
        mass += phase.moles[s] * phase.thermodynamics->catalog().species()[s].molarMass;
    return mass;
}

using mixture_transport_detail::fractions;

SIMPLEFLUID_SOLVERS_LOCAL double effective_mixture_viscosity(const Solver::Options& options,
    std::span<const PhaseThermalState> phases, std::span<const double> volumes, bool inviscid_required,
    std::span<const double> recovered_viscosities = {});

struct SIMPLEFLUID_SOLVERS_LOCAL PlanarWallInterval
{
    double old_surface = 0, new_surface = 0, time_step = 0;
};

struct SIMPLEFLUID_SOLVERS_LOCAL ForcedFamilyInterval
{
    double old_time = 0, time_step = 0;
    Solver::Vector local_body{}, local_other{}, local_external{};
};

} // namespace SimpleFluid::Reacting::low_mach_detail

namespace SimpleFluid::Reacting
{
struct SIMPLEFLUID_SOLVERS_LOCAL LowMachMixtureSolver::ALEGeometryCertificate
{
    struct SIMPLEFLUID_SOLVERS_LOCAL OwnerIdentity
    {
    };
    std::shared_ptr<const OwnerIdentity> owner;
    PlanarMotion::Authority motion_identity;
    const void* geometry_identity = nullptr;
    PlanarMotion::StateSnapshot source;
    std::uint64_t logical_geometry = 0;
    std::uint64_t old_geometry_epoch = 0, new_geometry_epoch = 0;
    double target_surface = 0, time_step = 0;
    std::optional<MeshMotionDiagnostics> checkpoint_diagnostics;
    std::vector<double> old_volumes, new_volumes, swept_flux;
    std::vector<Pack::global_ordinal_type> cell_ids, face_ids, cell_geometry_ids, face_geometry_ids;

    void validate_maps(const Mesh& mesh) const;
};

struct SIMPLEFLUID_SOLVERS_LOCAL LowMachMixtureSolver::QbmmPublication
{
    QbmmStateOrigin origin = QbmmStateOrigin::Corrector;
    QbmmReceiptHistory history = QbmmReceiptHistory::NoInterval;
    std::optional<std::uint64_t> archived_generation;
    std::uint64_t shape_diagnostics_version = 3; ///< v2 records shape sources, v3 adds shape transport.
    std::shared_ptr<const QbmmIntervalReport> interval;
    std::optional<QbmmBalances> balances;
    std::optional<low_mach_detail::PlanarWallInterval> planar_wall_interval;
    std::optional<low_mach_detail::ForcedFamilyInterval> forced_family_interval;
    std::shared_ptr<const ReactingMixtureCoupler::Diagnostics> controller_diagnostics;
    std::vector<std::vector<double>> capillary_advected_material_volumes; ///< Owned cells in physical phase order.
};

struct SIMPLEFLUID_SOLVERS_LOCAL LowMachMixtureSolver::PlanarMotionFrame
{
    bool preserve = false;
    std::vector<double> old_volumes, new_volumes, swept_rates;
    MeshMotionDiagnostics diagnostics;
    FVM::TransportGeometryCache<Mesh>::shared_geometry_type transport_geometry;
    std::uint64_t layout = 0;
    bool composite_skew = false;
};

struct SIMPLEFLUID_SOLVERS_LOCAL LowMachMixtureSolver::Implementation
{
    SP<const Mesh> mesh;
    std::shared_ptr<const ALEGeometryCertificate::OwnerIdentity> planar_owner;
    std::vector<std::shared_ptr<const MixtureThermodynamics>> eos;
    Options options;
    const LinearSolverOptions momentum_linear = options.momentum_linear.value_or(options.linear);
    const LinearSolverOptions carrier_transport_linear = options.carrier_transport_linear.value_or(options.linear);
    bool composite_skew = false; ///< Collectively agreed for this numeric geometry, including wall faces.
    State accepted;
    Diagnostics diagnostics;
    std::shared_ptr<const QbmmPublication> qbmm_publication;
    std::optional<std::uint64_t> active_qbmm_controller, accepted_qbmm_controller;
    PlanarMotion::Authority active_controller_motion; ///< Exact motion authority of the active reacting controller.
    std::optional<std::array<double, 3>> active_body_acceleration, accepted_count_only_body_acceleration;
    bool count_only_force_provenance_recorded = false;
    bool explicit_family_force_recorded = false;
    mutable bool forced_linear_geometry_validated = false;
    bool needs_restart_controller = false;
    bool qbmm_legacy_default_only = false, active_legacy_compatible = true;
    bool active_coupled_restart_required = false;
    bool initialized = false, controller_active = false;
    bool requires_coupled_restart() const noexcept
    {
        return active_coupled_restart_required || options.turbulence.model != TurbulenceModelType::Laminar;
    }
    bool has_forced_family_provenance() const noexcept
    {
        return explicit_family_force_recorded && diagnostics.body_acceleration_m_per_s2.has_value();
    }
    bool preserves_planar_trial() const noexcept
    {
        return uses_qbmm_explicit_transport(options.qbmm_model) || options.qbmm_bulk_gas_pool ||
               options.qbmm_model.capillarity || active_body_acceleration || diagnostics.body_acceleration_m_per_s2;
    }
    bool has_tvd_mc_controller_history() const noexcept
    {
        return options.qbmm_model.linear_slope_limiter == QbmmModelOptions::LinearSlopeLimiter::TvdMc &&
               qbmm_publication && qbmm_publication->controller_diagnostics;
    }
    bool requires_matching_qbmm_controller() const noexcept;
    std::optional<std::uint64_t> checkpoint_controller() const noexcept
    {
        return active_qbmm_controller && !has_forced_family_provenance() && !has_tvd_mc_controller_history()
                   ? active_qbmm_controller
                   : accepted_qbmm_controller;
    }
    void validate_forced_linear_geometry() const;
    void validate_planar_controller_authority(const PlanarMotion& motion) const;
    void validate_planar_checkpoint_provenance(const PlanarMotion& motion) const;
    void clear_initialization_provenance() noexcept;
    std::uint64_t trial_nonce = 0, controller_id = 0, source_invocation = 0;
    std::uint64_t preview_sequence = 0;
    std::uint64_t epoch = 0, logical_geometry = 0;
    PlanarMotion::Authority accepted_planar_motion; // QBMM only; compared with explicit live authority.
    low_mach_detail::ScalarField rho, old_rho, mu, mechanical_pressure, old_scalar, scalar, unit, zero, published_rho;
    low_mach_detail::VectorField u, old_u, pressure_gradient, published_u;
    low_mach_detail::FaceField flux, trial_flux, mass_flux;
    BelosLinearSolver<Pack> transport_solver;
    std::vector<transport_consistency_detail::BatchedWorkspace> transport_workspaces;
    std::vector<transport_consistency_detail::BatchedWorkspace> qbmm_block_workspaces;
    std::vector<FVM::CarrierMultiVectorBuffer<Pack>> carrier_buffers;
    struct CarrierAssembly
    {
        Teuchos::RCP<Pack::matrix_type> matrix;
        Teuchos::RCP<Pack::multi_vector_type> rhs;
        FVM::detail::StoredTransportSymbolicPlan<Pack> plan;
        std::uint64_t layout = 0;
    };
    std::vector<CarrierAssembly> carrier_assemblies;
    VariableDensityMomentumEquation<Pack, Mesh> momentum;
    VariableDensityMomentumDriver<Pack, Mesh> momentum_driver;
    VariableDensityMomentumDriver<Pack, Mesh>::TwoPointGraph momentum_graph;
    std::optional<LowMachPressureEquation> pressure, trial_pressure;
    const LowMachPressureEquation& frame_pressure() const noexcept
    {
        return trial_pressure ? *trial_pressure : *pressure;
    }
    LowMachPressureDriver pressure_driver;
    LowMachPressureDriver::Result project_pressure(const LowMachPressureEquation::Input& input,
        const LowMachPressureEquation::Mode& mode, const vented_detail::Boundary* vented);
    std::unique_ptr<turbulence_detail::State> turbulence;
    static Options validate_mesh_options(const Mesh& mesh, Options options);
    bool validate_composite_frame() const;
    Implementation(
        SP<const Mesh> grid, std::vector<std::shared_ptr<const MixtureThermodynamics>> providers, Options controls);
    ~Implementation();
    void validate_local_configuration();
    void agree_transport_controls() const;
    void agree_population_bindings() const;
    void agree_thermodynamic_providers() const;
    double sum(double local) const;
    double maximum(double local) const;
    void refresh_numeric_geometry(bool temporary = false);
    void balanced_pressure_gradient(const Vector& acceleration, bool reconstruct_residual);
    void publish_fields(const State& state, bool publish = false, std::span<const double> control_volumes = {});
    void publish_fixed(State&& state, Diagnostics&& statistics, std::span<const double> face_flux,
        std::uint64_t generation, std::shared_ptr<const QbmmPublication> publication = {});
    void stage_publication_fields(const State& state, std::span<const double> face_flux);
    void publish_staged_fields() noexcept;
    FVM::TransportSystem<Pack> assemble_phase_transport(
        const low_mach_detail::FaceField& phase_flux, double dt, const FVM::ALEControlVolumeState* ale = nullptr);
    std::vector<QbmmFaceFlux> transport_qbmm(const State& previous, State& candidate, size_t phase,
        const low_mach_detail::FaceField& phase_flux, double dt, Diagnostics& statistics,
        const FVM::ALEControlVolumeState* ale);
    void transport(std::span<const double> old_amount, const low_mach_detail::FaceField& phase_flux, double dt,
        std::vector<double>& new_amount, Diagnostics& statistics, transport_consistency_detail::Quantity quantity,
        const FVM::ALEControlVolumeState* ale = nullptr);
    struct SIMPLEFLUID_SOLVERS_LOCAL CarrierSpeciesSlot
    {
        std::size_t group_index = 0;
        std::size_t column_index = 0;
    };
    bool is_qbmm_bound(std::size_t phase) const
    {
        return !options.qbmm_families.empty() && options.qbmm_families[phase];
    }
    struct SIMPLEFLUID_SOLVERS_LOCAL QbmmEncoder;
    struct SIMPLEFLUID_SOLVERS_LOCAL QbmmDecoder;
    struct SIMPLEFLUID_SOLVERS_LOCAL LowMachPreview;
    struct SIMPLEFLUID_SOLVERS_LOCAL PressureClosure;
    struct SIMPLEFLUID_SOLVERS_LOCAL ConservationLedger;
    struct SIMPLEFLUID_SOLVERS_LOCAL UnboundCarrierTransport;
    void transport_unbound_carriers(const State& accepted_state, State& trial_state,
        const std::vector<std::unique_ptr<low_mach_detail::FaceField>>& phase_fluxes, double dt,
        int corrector_iteration, Diagnostics& statistics, std::vector<CarrierSpeciesSlot>& species_slots,
        double& local_caloric_transport, double& local_energy_transport, const FVM::ALEControlVolumeState* ale,
        bool refine_fourier_transport, std::span<std::optional<low_mach_detail::ScalarField>> carrier_densities);
};
} // namespace SimpleFluid::Reacting
