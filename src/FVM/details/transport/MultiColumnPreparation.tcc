/** @file MultiColumnPreparation.tcc
 * @brief Agree on distributed column inputs and validate shared transport coefficients.
 */
#include "FVM/details/transport/MultiColumnAssembly.hh"

#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace SimpleFluid::FVM::detail
{

// Private multi-column input checks. Keep count agreement ahead of all column-sized reductions.

template<SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL void validate_multi_column_count(const MeshType& mesh, size_t num_columns)
{
    const int empty_flag = num_columns == 0 ? 1 : 0;
    const int col_count_i = static_cast<int>(num_columns);
    const auto count_state =
        reduce_transport_validation_state(mesh, std::array<int, 3>{empty_flag, col_count_i, -col_count_i});
    if (count_state[0] != 0)
    {
        throw std::invalid_argument("multi_column_weighted_transport requires at least one column.");
    }
    if (count_state[1] != -count_state[2])
    {
        throw std::invalid_argument(
            "multi_column_weighted_transport requires every rank to supply the same column count.");
    }
}

enum class ColumnOldState : int
{
    ExtensiveInventory = 0,
    Field = 1,
    Missing = 2
};

struct SIMPLEFLUID_LOCAL MultiColumnFieldLayout
{
    int incompatible_fields;
    int missing_old_state;
    int unsupported_extensive_mode;
    TransportFieldSelection older_field_state;
    std::vector<int> presence;
};

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL MultiColumnFieldLayout inspect_multi_column_fields(
    const MultiColumnWeightedScalarTerms<Pack, MeshType>& terms,
    const WeightedScalarAssemblyOptions<Pack, MeshType>& options)
{
    const auto& face_fluxes = terms.face_fluxes;
    const auto& mesh = face_fluxes.mesh();
    const auto& storage_weight = terms.coefficients.storage_weight;
    const auto& advection_weight = terms.coefficients.advection_weight;
    const auto& diffusivity = terms.coefficients.diffusivity;
    const auto* old_storage_weight = terms.coefficients.old_storage_weight;
    const auto num_columns = terms.columns.size();
    const auto& discretization = options.discretization;
    int incompatible_fields =
        storage_weight.mesh_ptr().get() != face_fluxes.mesh_ptr().get() ||
                advection_weight.mesh_ptr().get() != face_fluxes.mesh_ptr().get() ||
                diffusivity.mesh_ptr().get() != face_fluxes.mesh_ptr().get() ||
                (old_storage_weight != nullptr && old_storage_weight->mesh_ptr().get() != face_fluxes.mesh_ptr().get())
            ? 1
            : 0;
    int missing_old_state = 0;
    int unsupported_extensive_mode = 0;
    int older_present_count = 0;
    std::vector<int> local_column_presence(2 * num_columns, 0);
    for (size_t col_idx = 0; col_idx < num_columns; ++col_idx)
    {
        const auto& col = terms.columns[col_idx];
        auto old_mode = ColumnOldState::Missing;
        if (col.old_values != nullptr)
        {
            old_mode = ColumnOldState::Field;
            if (col.old_values->mesh_ptr().get() != face_fluxes.mesh_ptr().get())
            {
                incompatible_fields = 1;
            }
        }
        else if (col.extensive_old_inventories.size() == mesh.num_owned_cells())
        {
            old_mode = ColumnOldState::ExtensiveInventory;
            if (discretization.time != ScalarTimeScheme::BackwardEuler ||
                discretization.convection != ScalarConvectionScheme::Upwind)
            {
                unsupported_extensive_mode = 1;
            }
        }
        else
        {
            missing_old_state = 1;
        }
        local_column_presence[2 * col_idx + 0] = std::to_underlying(old_mode);
        local_column_presence[2 * col_idx + 1] = col.lagged_correction_field != nullptr ? 1 : 0;
        if (col.older_values != nullptr)
        {
            ++older_present_count;
            if (col.older_values->mesh_ptr().get() != face_fluxes.mesh_ptr().get())
            {
                incompatible_fields = 1;
            }
        }
        if (col.lagged_correction_field != nullptr &&
            col.lagged_correction_field->mesh_ptr().get() != face_fluxes.mesh_ptr().get())
        {
            incompatible_fields = 1;
        }
    }
    const auto older_field_state = older_present_count == 0 ? TransportFieldSelection::Absent
                                   : older_present_count == static_cast<int>(num_columns)
                                       ? TransportFieldSelection::Present
                                       : TransportFieldSelection::Invalid;
    return {incompatible_fields, missing_old_state, unsupported_extensive_mode, older_field_state,
        std::move(local_column_presence)};
}

template<SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL void agree_multi_column_fields(
    const MeshType& mesh, const std::vector<int>& local_column_presence, const std::string& prefix)
{
    const size_t num_columns = local_column_presence.size() / 2;
    const auto comm = mesh.owned_cell_map()->getComm();
    if (comm->getSize() > 1)
    {
        std::vector<int> min_presence = local_column_presence;
        std::vector<int> max_presence = local_column_presence;
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, static_cast<int>(local_column_presence.size()),
            local_column_presence.data(), min_presence.data());
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, static_cast<int>(local_column_presence.size()),
            local_column_presence.data(), max_presence.data());
        for (size_t col_idx = 0; col_idx < num_columns; ++col_idx)
        {
            if (min_presence[2 * col_idx + 0] != max_presence[2 * col_idx + 0])
            {
                throw std::invalid_argument(
                    prefix + " requires every rank to select the same old-state category for every column.");
            }
            if (min_presence[2 * col_idx + 1] != max_presence[2 * col_idx + 1])
            {
                throw std::invalid_argument(
                    prefix + " requires every rank to supply lagged_correction_field uniformly for every column.");
            }
        }
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL MultiColumnPolicy<typename Pack::scalar_type> validate_multi_column_policy(
    const MultiColumnWeightedScalarTerms<Pack, MeshType>& terms,
    const WeightedScalarAssemblyOptions<Pack, MeshType>& options,
    const MultiColumnWeightedScalarContext<Pack, MeshType>& resources, bool rhs_only, const std::string& prefix)
{
    using scalar_type = typename Pack::scalar_type;
    const auto& mesh = terms.face_fluxes.mesh();
    const auto& cached_rhs = resources.cached_rhs;
    const auto& cached_matrix = resources.cached_matrix;
    const auto* ale = resources.ale;
    const auto& discretization = options.discretization;
    const auto treatment = options.correction.treatment;
    const auto* correction_field = options.correction.lagged_field;
    const auto time_step = terms.time_step;
    const auto num_columns = terms.columns.size();
    const auto context_name = std::string_view(prefix);
    const auto layout = inspect_multi_column_fields(terms, options);
    const bool has_distinct_old_storage = terms.coefficients.old_storage_weight != nullptr;
    validate_assembly_mode(mesh, discretization.mode);
    const auto policy_state = scalar_transport_discretization_state(discretization, layout.older_field_state);
    const std::array<int, 7> local_optional_state{has_distinct_old_storage ? 1 : 0, has_distinct_old_storage ? -1 : 0,
        ale == nullptr ? 0 : 1, ale == nullptr ? 0 : -1,
        !cached_rhs.is_null() && (cached_rhs->getMap().get() != mesh.owned_cell_map().get() ||
                                     cached_rhs->getNumVectors() != num_columns)
            ? 1
            : 0,
        layout.missing_old_state, layout.unsupported_extensive_mode};
    const auto correction_state = transport_field_selection(mesh, correction_field);
    const auto treatment_state = non_orthogonal_selection_state(treatment, correction_state);
    std::array<int, 17> local_preflight{};
    std::copy(policy_state.begin(), policy_state.end(), local_preflight.begin());
    std::copy(local_optional_state.begin(), local_optional_state.end(), local_preflight.begin() + 6);
    std::copy(treatment_state.begin(), treatment_state.end(), local_preflight.begin() + 13);
    const auto global_preflight = reduce_transport_validation_state(mesh, local_preflight);
    agree_multi_column_fields(mesh, layout.presence, prefix);
    report_scalar_transport_discretization_state({global_preflight[0], global_preflight[1], global_preflight[2],
                                                     global_preflight[3], global_preflight[4], global_preflight[5]},
        context_name);
    if (global_preflight[10] != 0)
    {
        throw std::invalid_argument(prefix + " cached RHS must use the exact owned map and column count.");
    }
    if (global_preflight[11] != 0)
    {
        throw std::invalid_argument(prefix + " requires old_values field or matching extensive_old_inventories.");
    }
    if (global_preflight[12] != 0)
    {
        throw std::invalid_argument(prefix + " supports extensive_old_inventories only with BackwardEuler and Upwind.");
    }
    if (global_preflight[6] != -global_preflight[7])
    {
        throw std::invalid_argument(prefix + " requires every rank to select the same accepted-old storage category.");
    }
    if (global_preflight[8] != -global_preflight[9])
    {
        throw std::invalid_argument(prefix + " requires every rank to select the same ALE state category.");
    }
    if (ale != nullptr)
    {
        ale->validate(mesh, static_cast<real_t>(time_step));
        if (discretization.time != ScalarTimeScheme::BackwardEuler)
        {
            throw std::invalid_argument(prefix + " supports ALE only with Backward Euler time discretization.");
        }
    }
    if (has_distinct_old_storage && discretization.time != ScalarTimeScheme::BackwardEuler)
    {
        throw std::invalid_argument(prefix + " supports distinct accepted-old storage only with Backward Euler.");
    }
    const auto transient_coefficients = scalar_transient_coefficients<scalar_type>(discretization.time);
    report_non_orthogonal_selection_state(
        {global_preflight[13], global_preflight[14], global_preflight[15], global_preflight[16]}, context_name);
    const auto weights = non_orthogonal_weights<scalar_type>(treatment);

    if (rhs_only)
    {
        const int missing_matrix = cached_matrix.is_null() ? 1 : 0;
        if (reduce_transport_validation_state(mesh, std::array<int, 1>{missing_matrix})[0] != 0)
        {
            throw std::invalid_argument(prefix + " requires an assembled cached_matrix.");
        }
        if (!compatible_present_transport_matrix_maps<Pack>(mesh, *cached_matrix, mesh.num_owned_cells()))
        {
            throw std::invalid_argument(prefix + " cached_matrix is incompatible with the mesh.");
        }
    }
    return {layout.incompatible_fields, transient_coefficients, weights};
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL auto prepare_multi_column_coefficients(const MultiColumnWeightedScalarTerms<Pack, MeshType>& terms,
    const MultiColumnWeightedScalarBoundary<Pack, MeshType>& boundary,
    const WeightedScalarAssemblyOptions<Pack, MeshType>& options,
    const MultiColumnWeightedScalarContext<Pack, MeshType>& resources, int incompatible_fields,
    const std::string& prefix) -> MultiColumnCoefficients<MultiColumnScalarView<Pack, MeshType>>
{
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    const auto& mesh = terms.face_fluxes.mesh();
    const auto* geometry_cache = resources.geometry_cache;
    const auto* boundary_diffusivity = boundary.coefficients;
    const auto coefficient_interpolation = options.coefficient_interpolation;
    const auto time_step = terms.time_step;
    const auto& storage_weight = terms.coefficients.storage_weight;
    const auto& advection_weight = terms.coefficients.advection_weight;
    const auto& diffusivity = terms.coefficients.diffusivity;
    const auto* old_storage_weight = terms.coefficients.old_storage_weight;
    int invalid_boundary_cache = 0;
    try
    {
        validate_boundary_coefficient_cache<Pack>(mesh, boundary_diffusivity, prefix);
    }
    catch (const std::invalid_argument&)
    {
        invalid_boundary_cache = 1;
    }
    int invalid_geometry_cache = 0;
    if (geometry_cache != nullptr)
    {
        try
        {
            geometry_cache->require_mesh(mesh);
        }
        catch (const std::exception&)
        {
            invalid_geometry_cache = 1;
        }
    }

    const auto storage_data = storage_weight.local_read_view();
    const auto old_storage_data = old_storage_weight == nullptr ? storage_data : old_storage_weight->local_read_view();
    const auto advection_data = advection_weight.local_read_view();
    const auto diffusion_data = diffusivity.local_read_view();
    int invalid_coefficients = 0;
    int has_nonzero_diffusivity = 0;
    if (incompatible_fields == 0)
    {
        for (size_t local = 0; local < mesh.num_local_cells(); ++local)
        {
            const auto cell_lid = static_cast<local_ordinal_type>(local);
            const auto s = storage_data(cell_lid, 0);
            const auto os = old_storage_data(cell_lid, 0);
            const auto a = advection_data(cell_lid, 0);
            const auto d = diffusion_data(cell_lid, 0);
            has_nonzero_diffusivity = has_nonzero_diffusivity || d != scalar_type{};
            invalid_coefficients = invalid_coefficients || !std::isfinite(s) || !std::isfinite(a) ||
                                   !std::isfinite(d) || !std::isfinite(os) || s <= scalar_type{} ||
                                   os <= scalar_type{} || a < scalar_type{} || d < scalar_type{};
        }
    }
    if (boundary_diffusivity != nullptr && invalid_boundary_cache == 0)
    {
        for (const auto& [batch_id, coeffs] : boundary_diffusivity->value)
        {
            for (const auto coefficient : coeffs)
            {
                has_nonzero_diffusivity = has_nonzero_diffusivity || coefficient != scalar_type{};
            }
        }
    }
    const auto interpolation_state = std::to_underlying(face_coefficient_interpolation_vote(coefficient_interpolation));
    const auto validation_state = reduce_transport_validation_state(
        mesh, std::array<int, 8>{incompatible_fields, !std::isfinite(time_step) || time_step <= scalar_type{} ? 1 : 0,
                  invalid_boundary_cache, invalid_geometry_cache, invalid_coefficients, interpolation_state,
                  -interpolation_state, has_nonzero_diffusivity});
    if (validation_state[0] != 0)
    {
        throw std::invalid_argument(prefix + " requires all fields on the transported-field mesh.");
    }
    if (validation_state[1] != 0)
    {
        throw std::invalid_argument(prefix + " requires a finite positive time step.");
    }
    if (!scalar_transport_value_agrees(mesh, time_step))
    {
        throw std::invalid_argument(prefix + " requires every rank to use the same time step.");
    }
    if (validation_state[2] != 0)
    {
        throw std::invalid_argument(prefix + " received an invalid boundary-coefficient cache.");
    }
    if (validation_state[3] != 0)
    {
        throw std::invalid_argument(prefix + " received a geometry cache on the wrong mesh.");
    }
    if (validation_state[4] != 0)
    {
        throw std::invalid_argument(
            prefix + " requires finite positive storage and finite non-negative advection and diffusion coefficients.");
    }
    if (static_cast<FaceCoefficientInterpolationVote>(validation_state[5]) ==
            FaceCoefficientInterpolationVote::Invalid ||
        -validation_state[6] != validation_state[5])
    {
        throw std::invalid_argument(
            prefix + " requires every rank to use the same valid face-coefficient interpolation.");
    }
    return MultiColumnCoefficients{
        storage_data, old_storage_data, advection_data, diffusion_data, validation_state[7] != 0};
}

} // namespace SimpleFluid::FVM::detail
