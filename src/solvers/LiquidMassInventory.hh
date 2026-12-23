/**
 * @file LiquidMassInventory.hh
 * @brief Transactional liquid inventory and conservative transport driver.
 */
#pragma once

#include "FVM/ALEControlVolumeState.hh"
#include "dataclass/TpetraTypes.hh"
#include "dataclass/typedefs.hh"
#include "equations/LiquidMassBalance.hh"
#include "equations/PlanarFreeSurfaceClosure.hh"
#include "fields/MeshFieldTraits.hh"
#include "geometry/MeshConcepts.hh"
#include "geometry/MeshHandle.hh"
#include "solvers/BelosLinearSolver.hh"
#include "utils/CompensatedSum.hh"
#include "utils/export_helper.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace SimpleFluid
{

/**
 * MPI-consistent global or cellwise liquid-mass inventory.
 *
 * Fixed reference mass fractions are initialized from pure-liquid density
 * times cell volume. The global fallback therefore evaluates
 * `V_l=M_l sum(w_c/rho_l,c)` without claiming local conservative transport.
 * On a fixed mesh, cellwise mode stores `m_l_star` [kg/m^3 reference volume].
 * With an active ALE descriptor the same compatibility field is explicitly a
 * current-control-volume mass density whose conserved product is `V*m_l_star`;
 * accepted-old and trial-new volumes are never applied twice. Mixture density
 * and void fraction are intentionally absent from both paths.
 */
template<TpetraTypePack Pack = DefaultTpetraTypes, SimpleFluid::MeshType MeshType = MeshHandle<Pack>>
class SIMPLEFLUID_SOLVERS_EXPORT LiquidMassInventory
{
public:
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using mesh_type = MeshType;
    using field_type = typename MeshFieldTraits<Pack, mesh_type>::scalar_cell_type;
    using face_flux_field_type = typename MeshFieldTraits<Pack, mesh_type>::scalar_face_type;
    using diagnostics_type = LiquidMassInventoryDiagnostics<scalar_type>;

    /** Opaque accepted-state snapshot used by the ALE step transaction. */
    class StateSnapshot
    {
    private:
        friend class LiquidMassInventory;
        const LiquidMassInventory* d_owner = nullptr;
        std::vector<scalar_type> d_pure_density;
        std::vector<scalar_type> d_cell_mass;
        std::vector<scalar_type> d_trial_cell_mass;
        diagnostics_type d_diagnostics;
        size_t d_phase_change_generation = 0;
        size_t d_cellwise_trial_nonce = 0;
        bool d_initialized = false;
        bool d_species_bound = false;
        detail::CompensatedSum<long double> d_species_change_sum, d_species_outflow_sum;
    };

    /** Opaque, single-generation phase-change transaction prepared collectively. */
    class PhaseChangePreview
    {
    public:
        [[nodiscard]] const diagnostics_type& diagnostics() const noexcept { return d_diagnostics; }
        [[nodiscard]] const std::optional<LinearSolveStatistics>& transportStatistics() const noexcept
        {
            return d_transport_statistics;
        }

    private:
        friend class LiquidMassInventory;
        PhaseChangePreview(const LiquidMassInventory* owner, size_t generation, diagnostics_type diagnostics,
            bool cellwise, size_t trial_nonce,
            std::optional<LinearSolveStatistics> transport_statistics = std::nullopt) noexcept
            : d_owner(owner), d_generation(generation), d_diagnostics(std::move(diagnostics)), d_cellwise(cellwise),
              d_trial_nonce(trial_nonce), d_transport_statistics(std::move(transport_statistics))
        {
        }

        const LiquidMassInventory* d_owner;
        size_t d_generation;
        diagnostics_type d_diagnostics;
        bool d_cellwise;
        size_t d_trial_nonce;
        std::optional<LinearSolveStatistics> d_transport_statistics;
        std::uint64_t d_geometry_epoch = 0;
        std::optional<FVM::ALEControlVolumeState> d_ale;
        bool d_from_species = false;
        std::vector<scalar_type> d_species_density;
        detail::CompensatedSum<long double> d_species_change_sum, d_species_outflow_sum;
    };

    LiquidMassInventory(SP<const mesh_type> mesh, LiquidMassInventoryOptions options = {})
        : d_mesh(checkedMesh(std::move(mesh))), d_options(std::move(options)),
          d_pure_liquid_density(d_mesh, "rhoLiquid", true), d_cell_mass_inventory(d_mesh, "liquidMassInventory", true),
          d_trial_cell_mass_inventory(d_mesh, "liquidMassInventoryTrial", true),
          d_unit_transport_weight(d_mesh, scalar_type{1}, "liquidMassUnitWeight"),
          d_zero_diffusivity(d_mesh, scalar_type{}, "liquidMassZeroDiffusivity")
    {
    }

    /**
     * Initialize mass fractions and mass from pure density [kg/m^3].
     *
     * If no mass is configured, `initial_liquid_volume` [m^3] is multiplied
     * by the volume-weighted pure-liquid density over owned cells.
     */
    template<class DensityEvaluator>
    void initialize(scalar_type initial_liquid_volume, DensityEvaluator&& pure_liquid_density)
    {
        initialize_impl(initial_liquid_volume, [&](local_ordinal_type cell) { return pure_liquid_density(cell); });
    }

    /** Bind cellwise reporting to authoritative species mass and EOS density.
     * This path performs no independent mass transport. Every subsequent preview
     * must supply the already transported species field and physical source/outflow budgets.
     */
    void initializeFromSpecies(const field_type& liquid_mass_density, const field_type& pure_liquid_density);
    [[nodiscard]] PhaseChangePreview previewSpeciesMass(const field_type& liquid_mass_density,
        const field_type& pure_liquid_density, scalar_type global_mass_change, scalar_type global_boundary_outflow = {},
        const FVM::ALEControlVolumeState* ale = nullptr);
    [[nodiscard]] bool speciesBound() const noexcept { return d_species_bound; }

    /** Refresh pure density and the mass-weighted liquid material volume. */
    template<class DensityEvaluator> void updatePureLiquidDensity(DensityEvaluator&& pure_liquid_density)
    {
        update_pure_liquid_density_impl([&](local_ordinal_type cell) { return pure_liquid_density(cell); });
    }

    /**
     * Apply globally integrated, already accepted phase-change masses [kg].
     * Evaporation is removed exactly once; condensate is an explicit return.
     */
    [[nodiscard]] PhaseChangePreview previewPhaseChange(
        scalar_type evaporated_mass, scalar_type condensed_mass = scalar_type{}) const;

    /**
     * Conservatively preview one cellwise liquid-mass transport/source step.
     *
     * `m_l_star` and both optional phase-change rates use kg/m^3 of fixed
     * reference control volume and kg/(m^3 s), respectively. Physical
     * boundary flux is deliberately unsupported until an inlet composition
     * contract exists; all boundary face fluxes must therefore be zero.
     * All ranks, including empty owners, must supply valid and identical
     * linear solver options. Rejection of these controls leaves an earlier
     * live preview usable.
     * Accepted state is unchanged until commitPhaseChange() receives the
     * returned nonce-bearing token.
     */
    [[nodiscard]] PhaseChangePreview previewCellwiseAdvance(scalar_type time_step,
        const face_flux_field_type& liquid_face_flux, const field_type* evaporation_mass_rate = nullptr,
        const field_type* condensation_mass_rate = nullptr, const LinearSolverOptions& linear_options = {},
        const FVM::ALEControlVolumeState* ale = nullptr);

    /** Refresh pure density and a live cellwise preview's derived volume,
     * retaining its already validated transported mass and phase ledger.
     * No transport inputs can change through this operation. The original
     * token is invalidated; the new token reports no additional linear solve.
     * Geometry and any originating ALE trial must remain unchanged and live.
     */
    template<class DensityEvaluator>
    [[nodiscard]] PhaseChangePreview refreshCellwiseDensity(
        const PhaseChangePreview& preview, DensityEvaluator&& pure_liquid_density)
    {
        return refresh_cellwise_density_impl(
            preview, [&](local_ordinal_type cell) { return pure_liquid_density(cell); });
    }

    /** Commit a diagnostics value returned by previewPhaseChange(). */
    void commitPhaseChange(const PhaseChangePreview& preview);

    void updatePhaseChange(scalar_type evaporated_mass, scalar_type condensed_mass = scalar_type{})
    {
        const auto preview = previewPhaseChange(evaporated_mass, condensed_mass);
        commitPhaseChange(preview);
    }

    [[nodiscard]] bool initialized() const noexcept { return d_initialized; }

    [[nodiscard]] LiquidVolumeMode mode() const noexcept { return d_options.mode; }

    [[nodiscard]] diagnostics_type diagnostics() const
    {
        requireInitialized();
        return d_diagnostics;
    }

    [[nodiscard]] scalar_type totalMass() const { return diagnostics().total_mass; }

    [[nodiscard]] scalar_type liquidVolume() const { return diagnostics().liquid_volume; }

    [[nodiscard]] const field_type& pureLiquidDensity() const noexcept { return d_pure_liquid_density; }

    /** Canonical pure-liquid material-density output field [kg/m^3]. */
    [[nodiscard]] const field_type& rhoLiquid() const noexcept { return d_pure_liquid_density; }

    /** Fixed-reference or ALE current-control-volume mass density [kg/m^3]. */
    [[nodiscard]] const field_type& cellMassInventory() const noexcept { return d_cell_mass_inventory; }

    /** Discard numeric transport state after a geometry-epoch transition. */
    void refresh_geometry() { invalidateGeometry(); }

    /**
     * Trial current-control-volume mass density owned by a live cellwise preview.
     *
     * The returned field remains valid only until another cellwise preview,
     * commit, restore, density update, or reinitialization invalidates the token.
     */
    [[nodiscard]] const field_type& trialCellMassInventory(const PhaseChangePreview& preview) const;

    /** Capture all mutable accepted/trial inventory state without communication. */
    [[nodiscard]] StateSnapshot snapshot() const;

    /** Restore a snapshot and invalidate numeric transport state. */
    void restore(const StateSnapshot& snapshot);

    /** Invalidate geometry-dependent matrix and retained solver setup. */
    void invalidateGeometry()
    {
        d_transport_matrix = Teuchos::null;
        d_transport_solver = {};
    }

private:
    void initialize_impl(
        scalar_type initial_liquid_volume, const std::function<scalar_type(local_ordinal_type)>& pure_liquid_density);
    void update_pure_liquid_density_impl(const std::function<scalar_type(local_ordinal_type)>& pure_liquid_density);
    PhaseChangePreview refresh_cellwise_density_impl(
        const PhaseChangePreview& preview, const std::function<scalar_type(local_ordinal_type)>& pure_liquid_density);

    [[nodiscard]] static size_t invalidatedCounter(size_t current, size_t saved, std::string_view name)
    {
        const auto newest = std::max(current, saved);
        if (newest == std::numeric_limits<size_t>::max())
        {
            throw std::overflow_error("LiquidMassInventory " + std::string(name) + " exhausted.");
        }
        return newest + 1;
    }

    [[nodiscard]] static SP<const mesh_type> checkedMesh(SP<const mesh_type> mesh)
    {
        if (!mesh)
        {
            throw std::invalid_argument("LiquidMassInventory requires a non-null mesh.");
        }
        return mesh;
    }

    [[nodiscard]] scalar_type globalSum(scalar_type local_value) const;

    void requireCollectivelyValidDensity(int local_invalid) const;

    void requireReplicated(scalar_type value, std::string_view quantity) const;

    SIMPLEFLUID_SOLVERS_LOCAL
    void updateVolumeFromStoredDensity();

    [[nodiscard]] static scalar_type massClosureTolerance(scalar_type scale)
    {
        return liquid_mass_detail::mass_closure_tolerance(scale);
    }

    SIMPLEFLUID_SOLVERS_LOCAL
    static void updateMassBalance(diagnostics_type& diagnostics);

    void updateMassBalance() { updateMassBalance(d_diagnostics); }

    void requireInitialized() const
    {
        if (!d_initialized)
        {
            throw std::logic_error("LiquidMassInventory must be initialized before use.");
        }
    }

    void updateGlobalCellMassField()
    {
        for (size_t owned = 0; owned < d_reference_mass_fraction.size(); ++owned)
        {
            const auto cell = static_cast<local_ordinal_type>(owned);
            const auto volume = static_cast<scalar_type>(d_mesh->cell_volume(cell));
            d_cell_mass_inventory.set_owned_value(
                cell, d_diagnostics.total_mass * d_reference_mass_fraction[owned] / volume);
        }
        d_cell_mass_inventory.sync_ghosts();
    }

    SP<const mesh_type> d_mesh;
    LiquidMassInventoryOptions d_options;
    field_type d_pure_liquid_density;
    field_type d_cell_mass_inventory;
    field_type d_trial_cell_mass_inventory;
    field_type d_unit_transport_weight;
    field_type d_zero_diffusivity;
    std::vector<scalar_type> d_reference_mass_fraction;
    std::vector<scalar_type> d_density_scratch;
    diagnostics_type d_diagnostics;
    BelosLinearSolver<Pack> d_transport_solver;
    Teuchos::RCP<typename Pack::matrix_type> d_transport_matrix = Teuchos::null;
    size_t d_phase_change_generation = 0;
    size_t d_cellwise_trial_nonce = 0;
    bool d_initialized = false;
    bool d_species_bound = false;
    detail::CompensatedSum<long double> d_species_change_sum, d_species_outflow_sum;
};
extern template class LiquidMassInventory<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;

} // namespace SimpleFluid
