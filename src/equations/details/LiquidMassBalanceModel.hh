/** @file LiquidMassBalanceModel.hh
 * @brief Physical liquid balances and temporary species inventory layouts.
 */
#pragma once

#include "FVM/ALEControlVolumeState.hh"
#include "equations/LiquidMassBalance.hh"
#include "equations/PlanarFreeSurfaceClosure.hh"
#include "fields/MeshFieldTraits.hh"
#include "geometry/MeshConcepts.hh"
#include "utils/export_helper.hh"

#include <array>
#include <functional>
#include <string_view>
#include <utility>
#include <vector>

namespace SimpleFluid::liquid_mass_detail
{
// Physical evaluations and collective checks use supplied mesh, fields, and
// budgets. The inventory driver retains the solver, token ownership and
// publication of accepted state.
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType> struct SIMPLEFLUID_EQUATIONS_LOCAL LiquidMassBalance
{
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using mesh_type = MeshType;
    using field_type = typename MeshFieldTraits<Pack, mesh_type>::scalar_cell_type;
    using face_flux_field_type = typename MeshFieldTraits<Pack, mesh_type>::scalar_face_type;
    using diagnostics_type = LiquidMassInventoryDiagnostics<scalar_type>;

    struct SpeciesInitialInventory
    {
        std::vector<scalar_type> masses;
        std::vector<scalar_type> densities;
        std::vector<scalar_type> fractions;
        scalar_type mass;
        scalar_type volume;
    };

    static SpeciesInitialInventory measure_initial_species(const mesh_type& mesh,
        const LiquidMassInventoryOptions& options, bool initialized, const field_type& mass_density,
        const field_type& pure_density);

    struct SpeciesTrialInventory
    {
        std::vector<scalar_type> masses;
        std::vector<scalar_type> densities;
        diagnostics_type diagnostics;
        detail::CompensatedSum<long double> changes, outflow;
    };

    static SpeciesTrialInventory measure_trial_species(const mesh_type& mesh, const LiquidMassInventoryOptions& options,
        bool initialized, bool species_bound, const field_type& accepted_mass_density,
        const diagnostics_type& accepted_diagnostics, detail::CompensatedSum<long double> accepted_changes,
        detail::CompensatedSum<long double> accepted_outflow, const field_type& mass_density,
        const field_type& pure_density, scalar_type global_mass_change, scalar_type global_boundary_outflow,
        const FVM::ALEControlVolumeState* ale);

    static diagnostics_type preview_phase_change(const mesh_type& mesh, const LiquidMassInventoryOptions& options,
        const diagnostics_type& diagnostics, std::size_t generation, scalar_type evaporated_mass,
        scalar_type condensed_mass);

    static void validate_cellwise_inputs(const mesh_type& mesh, scalar_type time_step,
        const face_flux_field_type& liquid_face_flux, const field_type& accepted_mass_density,
        const field_type* evaporation_mass_rate, const field_type* condensation_mass_rate,
        const FVM::ALEControlVolumeState* ale);

    static std::array<scalar_type, 5> measure_cellwise_trial(const mesh_type& mesh, scalar_type time_step,
        const field_type& accepted_mass_density, const field_type& trial_mass_density,
        const field_type& pure_liquid_density, const field_type* evaporation_mass_rate,
        const field_type* condensation_mass_rate, const FVM::ALEControlVolumeState* ale);

    static scalar_type mass_defect(const std::array<scalar_type, 5>& totals);

    static scalar_type roundoff_tolerance(const std::array<scalar_type, 5>& totals);

    static void require_refined_mass_closure(const std::array<scalar_type, 5>& totals, real_t achieved_tolerance);

    static diagnostics_type preview_cellwise_balance(const diagnostics_type& diagnostics,
        const std::array<scalar_type, 5>& global_totals, real_t achieved_tolerance);

    static std::pair<std::vector<scalar_type>, scalar_type> recover_species_trial_volume(const mesh_type& mesh,
        const field_type& trial_mass_density, const std::function<scalar_type(local_ordinal_type)>& density,
        const FVM::ALEControlVolumeState* ale);

    static scalar_type recover_cellwise_trial_volume(const mesh_type& mesh, const field_type& trial_mass_density,
        const field_type& pure_liquid_density, const FVM::ALEControlVolumeState* ale);

    static void update_volume_from_density(const mesh_type& mesh, const LiquidMassInventoryOptions& options,
        const field_type& accepted_mass_density, const field_type& pure_liquid_density,
        const std::vector<scalar_type>& reference_mass_fraction, diagnostics_type& diagnostics);

    static void update_mass_balance(diagnostics_type& diagnostics);

    static void initialize_reference_inventory(const mesh_type& mesh, const LiquidMassInventoryOptions& options,
        scalar_type initial_liquid_volume, const std::function<scalar_type(local_ordinal_type)>& pure_liquid_density,
        field_type& accepted_mass_density, field_type& trial_mass_density, field_type& pure_density,
        std::vector<scalar_type>& density_scratch, std::vector<scalar_type>& reference_mass_fraction,
        diagnostics_type& diagnostics);

    static bool refresh_density(const mesh_type& mesh,
        const std::function<scalar_type(local_ordinal_type)>& pure_liquid_density, field_type& pure_density,
        std::vector<scalar_type>& density_scratch);

    static void validate_preview(const mesh_type& mesh, const FVM::ALEControlVolumeState* ale, int local_invalid,
        const char* ale_error, const char* preview_error);

    static scalar_type global_sum(const mesh_type& mesh, scalar_type local_value);

    static void require_valid_density(const mesh_type& mesh, int local_invalid);

    static void require_replicated(const mesh_type& mesh, scalar_type value, std::string_view quantity);
};

} // namespace SimpleFluid::liquid_mass_detail
