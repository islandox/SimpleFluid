/** @file ScalarAssembly.tcc
 * @brief Validate and assemble scalar rows with variable coefficients and storage history.
 */
#include "FVM/FieldViewAccess.hh"
#include "FVM/TransportSystem.hh"
#include "FVM/details/FieldStoredTransportSystem.hh"
#include "FVM/details/TransportAssemblyGeometry.hh"

#include <Teuchos_RCP.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace SimpleFluid::FVM::detail
{

template<class Scalar> struct SIMPLEFLUID_LOCAL StoredScalarTimeAndCorrection
{
    ScalarTransientCoefficients<Scalar> transient;
    NonOrthogonalWeights<Scalar> weights;
};

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL StoredScalarTimeAndCorrection<typename Pack::scalar_type> validate_stored_scalar_time_and_correction(
    const StoredScalarAssemblyTerms<Pack, MeshType>& terms,
    const WeightedScalarAssemblyOptions<Pack, MeshType>& options,
    const WeightedScalarAssemblyContext<Pack, MeshType>& resources,
    const Teuchos::RCP<typename Pack::vector_type>& cached_rhs, const StoredScalarAssemblyMetadata& metadata)
{
    using scalar_type = typename Pack::scalar_type;
    const auto& mesh = terms.history.old_values.mesh();
    const auto* older_values = terms.history.older_values;
    const auto time_step = terms.history.time_step;
    const auto discretization = options.discretization;
    const auto treatment = options.correction.treatment;
    const auto* correction_field = options.correction.lagged_field;
    const auto* ale = resources.ale;
    const auto context = metadata.diagnostic;
    const auto has_distinct_old_storage = metadata.has_distinct_old_storage;
    const auto rhs_only = metadata.rhs_only;
    const auto older_field_state = older_values == nullptr ? 0 : older_values->mesh_ptr().get() == &mesh ? 1 : 2;
    validate_assembly_mode(mesh, discretization.mode);
    const auto policy_state = scalar_transport_discretization_state(discretization, older_field_state);
    const std::array<int, 5> local_optional_state{has_distinct_old_storage ? 1 : 0, has_distinct_old_storage ? -1 : 0,
        ale == nullptr ? 0 : 1, ale == nullptr ? 0 : -1,
        !cached_rhs.is_null() && cached_rhs->getMap().get() != mesh.owned_cell_map().get() ? 1 : 0};
    const int correction_state = correction_field == nullptr ? 0 : correction_field->mesh_ptr().get() == &mesh ? 1 : 2;
    const auto treatment_state = non_orthogonal_selection_state(treatment, correction_state);
    std::array<int, 15> local_preflight{};
    std::copy(policy_state.begin(), policy_state.end(), local_preflight.begin());
    std::copy(local_optional_state.begin(), local_optional_state.end(), local_preflight.begin() + 6);
    std::copy(treatment_state.begin(), treatment_state.end(), local_preflight.begin() + 11);
    const auto global_preflight = reduce_transport_validation_state(mesh, local_preflight);
    report_scalar_transport_discretization_state({global_preflight[0], global_preflight[1], global_preflight[2],
                                                     global_preflight[3], global_preflight[4], global_preflight[5]},
        context);
    if (rhs_only && (discretization.time != ScalarTimeScheme::BackwardEuler ||
                        discretization.convection != ScalarConvectionScheme::Upwind))
    {
        throw std::invalid_argument(
            "Temperature RHS refresh requires Backward Euler and first-order upwind discretization.");
    }
    const std::array<int, 5> optional_state{
        global_preflight[6], global_preflight[7], global_preflight[8], global_preflight[9], global_preflight[10]};
    if (optional_state[4] != 0)
        throw std::invalid_argument("Cached transport RHS must use the exact owned map.");
    if (optional_state[0] != -optional_state[1])
    {
        throw std::invalid_argument(
            std::string(context) + " requires every rank to select the same accepted-old storage category.");
    }
    if (optional_state[2] != -optional_state[3])
    {
        throw std::invalid_argument(
            std::string(context) + " requires every rank to select the same ALE state category.");
    }
    if (ale != nullptr)
    {
        ale->validate(mesh, static_cast<real_t>(time_step));
        if (discretization.time != ScalarTimeScheme::BackwardEuler)
        {
            throw std::invalid_argument(
                std::string(context) + " supports ALE only with Backward Euler time discretization.");
        }
    }
    if (has_distinct_old_storage && discretization.time != ScalarTimeScheme::BackwardEuler)
    {
        throw std::invalid_argument(
            std::string(context) + " supports distinct accepted-old storage only with Backward Euler.");
    }
    const auto transient_coefficients = scalar_transient_coefficients<scalar_type>(discretization.time);
    report_non_orthogonal_selection_state(
        {global_preflight[11], global_preflight[12], global_preflight[13], global_preflight[14]}, context);
    const auto weights = non_orthogonal_weights<scalar_type>(treatment);
    return {transient_coefficients, weights};
}

struct SIMPLEFLUID_LOCAL StoredScalarCoefficientValidation
{
    std::string prefix;
    bool has_nonzero_diffusivity;
};

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL StoredScalarCoefficientValidation validate_stored_scalar_coefficients(const MeshType& mesh,
    typename Pack::scalar_type time_step, const ScalarTransportCoefficientAccess<Pack>& coefficients,
    const MeshBoundaryCache<Pack, MeshType>* boundary_diffusivity,
    const TransportGeometryCache<MeshType>* geometry_cache, FaceCoefficientInterpolation coefficient_interpolation,
    const ScalarCellValueProvider<Pack>& source, const StoredScalarAssemblyMetadata& metadata)
{
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    const auto& diffusivity_value = coefficients.diffusion;
    const auto incompatible_fields = metadata.incompatible_fields;
    const auto context = metadata.diagnostic;
    int invalid_boundary_cache = 0;
    try
    {
        validate_boundary_coefficient_cache<Pack>(mesh, boundary_diffusivity, std::string(context));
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

    int invalid_coefficients = 0;
    int has_nonzero_diffusivity = 0;
    if (incompatible_fields == 0)
    {
        const auto validate_coefficients = [&](const auto& weight_policy)
        {
            const auto& storage_value = weight_policy.storage;
            const auto& old_storage_value = weight_policy.old_storage;
            for (size_t local = 0; local < mesh.num_local_cells(); ++local)
            {
                const auto cell_lid = static_cast<local_ordinal_type>(local);
                const auto storage = storage_value(cell_lid);
                const auto old_storage = old_storage_value(cell_lid);
                const auto advection = weight_policy.cell_advection(cell_lid, storage);
                const auto diffusivity = diffusivity_value(cell_lid);
                has_nonzero_diffusivity = has_nonzero_diffusivity || diffusivity != scalar_type{};
                invalid_coefficients = invalid_coefficients || !std::isfinite(storage) || !std::isfinite(advection) ||
                                       !std::isfinite(diffusivity) || !std::isfinite(old_storage) ||
                                       storage <= scalar_type{} || old_storage <= scalar_type{} ||
                                       advection < scalar_type{} || diffusivity < scalar_type{};
            }
        };
        std::visit(validate_coefficients, coefficients.weights);
    }
    if (boundary_diffusivity != nullptr && invalid_boundary_cache == 0)
    {
        for (const auto& [batch_id, coefficients] : boundary_diffusivity->value)
        {
            for (const auto coefficient : coefficients)
            {
                has_nonzero_diffusivity = has_nonzero_diffusivity || coefficient != scalar_type{};
            }
        }
    }
    int interpolation_state = 2;
    switch (coefficient_interpolation)
    {
        case FaceCoefficientInterpolation::Harmonic:
            interpolation_state = 0;
            break;
        case FaceCoefficientInterpolation::Linear:
            interpolation_state = 1;
            break;
    }
    const auto validation_state = reduce_transport_validation_state(
        mesh, std::array<int, 9>{incompatible_fields, !std::isfinite(time_step) || time_step <= scalar_type{} ? 1 : 0,
                  invalid_boundary_cache, invalid_geometry_cache, invalid_coefficients, interpolation_state,
                  -interpolation_state, source ? 0 : 1, has_nonzero_diffusivity});
    auto prefix = std::string(context);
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
        throw std::invalid_argument(prefix + " requires finite positive storage and finite "
                                             "non-negative advection and diffusion coefficients.");
    }
    if (validation_state[5] == 2 || -validation_state[6] != validation_state[5])
    {
        throw std::invalid_argument(prefix + " requires every rank to use the same valid "
                                             "face-coefficient interpolation.");
    }
    if (validation_state[7] != 0)
    {
        throw std::invalid_argument(prefix + " requires a source provider.");
    }
    return {std::move(prefix), validation_state[8] != 0};
}

template<class Scalar> struct SIMPLEFLUID_LOCAL StoredScalarCellSamples
{
    std::vector<Scalar> sinks;
    std::vector<std::optional<Scalar>> fixed;
    std::vector<Scalar> sources;
};

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL StoredScalarCellSamples<typename Pack::scalar_type> sample_stored_scalar_cells(const MeshType& mesh,
    const ScalarCellValueProvider<Pack>& source, const ScalarCellValueProvider<Pack>& implicit_sink,
    const std::function<std::optional<typename Pack::scalar_type>(typename Pack::local_ordinal_type)>& fixed_cell_value,
    const std::string& prefix)
{
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    StoredScalarCellSamples<scalar_type> samples{std::vector<scalar_type>(mesh.num_owned_cells(), scalar_type{}),
        std::vector<std::optional<scalar_type>>(mesh.num_owned_cells()),
        std::vector<scalar_type>(mesh.num_owned_cells(), scalar_type{})};
    auto& [sink_values, fixed_values, source_values] = samples;
    int invalid_sink = 0;
    int invalid_fixed_value = 0;
    int invalid_source = 0;
    std::exception_ptr local_callback_error;
    try
    {
        for (size_t owned = 0; owned < mesh.num_owned_cells(); ++owned)
        {
            const auto cell_lid = static_cast<local_ordinal_type>(owned);
            const auto fixed = fixed_cell_value ? fixed_cell_value(cell_lid) : std::optional<scalar_type>{};
            invalid_fixed_value = invalid_fixed_value || (fixed.has_value() && !std::isfinite(*fixed));
            fixed_values[owned] = fixed;
        }
        for (size_t owned = 0; owned < mesh.num_owned_cells(); ++owned)
        {
            const auto cell_lid = static_cast<local_ordinal_type>(owned);
            const auto sink = implicit_sink ? implicit_sink(cell_lid) : scalar_type{};
            const auto source_value = source(cell_lid);
            invalid_sink = invalid_sink || !std::isfinite(sink) || sink < scalar_type{};
            invalid_source = invalid_source || !std::isfinite(source_value);
            sink_values[owned] = sink;
            source_values[owned] = source_value;
        }
    }
    catch (...)
    {
        local_callback_error = std::current_exception();
    }
    const auto callback_validation = reduce_transport_validation_state(
        mesh, std::array<int, 4>{local_callback_error ? 1 : 0, invalid_sink, invalid_fixed_value, invalid_source});
    if (callback_validation[0] != 0)
    {
        if (local_callback_error)
        {
            std::rethrow_exception(local_callback_error);
        }
        throw std::runtime_error(prefix + " callback failed on another rank.");
    }
    if (callback_validation[1] != 0)
    {
        throw std::invalid_argument(prefix + " requires a finite non-negative implicit sink.");
    }
    if (callback_validation[2] != 0)
    {
        throw std::invalid_argument(prefix + " requires finite fixed-cell values.");
    }
    if (callback_validation[3] != 0)
    {
        throw std::invalid_argument(prefix + " requires finite source values.");
    }
    return samples;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL bool sample_stored_scalar_boundaries(const MeshType& mesh,
    const std::vector<BoundaryFaceLocation<MeshType>>& locations, const std::vector<bool>& physical_boundary_faces,
    const ScalarBoundaryConditionProvider<Pack>& boundary_condition,
    const ScalarBoundaryValueProvider<Pack>& boundary_value, bool allow_robin, const std::string& prefix,
    std::vector<SimpleFluid::BoundaryCondition>& boundary_conditions,
    std::vector<typename Pack::scalar_type>& boundary_values)
{
    int unsupported_boundary_condition = 0;
    int invalid_boundary_condition_value = 0;
    int invalid_boundary_value = 0;
    int has_dirichlet_boundary = 0;
    std::exception_ptr local_boundary_callback_error;
    try
    {
        for (size_t face = 0; face < locations.size(); ++face)
        {
            const auto& location = locations[face];
            if (!location.active || !physical_boundary_faces[face])
            {
                continue;
            }
            const auto condition = boundary_condition(location.batch_id, location.in_batch_id);
            const auto value = boundary_value(location.batch_id, location.in_batch_id);
            has_dirichlet_boundary = has_dirichlet_boundary || condition.type == BoundaryConditionType::Dirichlet ||
                                     (allow_robin && condition.type == BoundaryConditionType::Robin);
            unsupported_boundary_condition =
                unsupported_boundary_condition || (condition.type != BoundaryConditionType::Dirichlet &&
                                                      condition.type != BoundaryConditionType::Neumann &&
                                                      !(allow_robin && condition.type == BoundaryConditionType::Robin));
            invalid_boundary_condition_value =
                invalid_boundary_condition_value || !std::isfinite(condition.value) ||
                (condition.type == BoundaryConditionType::Robin &&
                    (!std::isfinite(condition.robin_coefficient) || condition.robin_coefficient < 0));
            invalid_boundary_value = invalid_boundary_value || !std::isfinite(value);
            boundary_conditions[face] = condition;
            boundary_values[face] = value;
        }
    }
    catch (...)
    {
        local_boundary_callback_error = std::current_exception();
    }
    const auto boundary_callback_validation = reduce_transport_validation_state(
        mesh, std::array<int, 5>{local_boundary_callback_error ? 1 : 0, unsupported_boundary_condition,
                  invalid_boundary_condition_value, invalid_boundary_value, has_dirichlet_boundary});
    if (boundary_callback_validation[0] != 0)
    {
        if (local_boundary_callback_error)
        {
            std::rethrow_exception(local_boundary_callback_error);
        }
        throw std::runtime_error(prefix + " boundary callback failed on another rank.");
    }
    if (boundary_callback_validation[1] != 0)
    {
        throw std::invalid_argument(prefix + " supports only Dirichlet and Neumann boundaries.");
    }
    if (boundary_callback_validation[2] != 0)
    {
        throw std::invalid_argument(prefix + " requires finite boundary-condition values.");
    }
    if (boundary_callback_validation[3] != 0)
    {
        throw std::invalid_argument(prefix + " requires finite boundary values.");
    }
    return boundary_callback_validation[4] != 0;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType> struct SIMPLEFLUID_LOCAL StoredScalarReconstruction
{
    bool needs_non_orthogonal_correction;
    std::vector<AffineLeastSquaresGradientStencil<MeshType>> stencils;
    std::unique_ptr<VectorCellFieldStored<Pack, MeshType>> partition_gradients;
    std::unique_ptr<VectorCellFieldStored<Pack, MeshType>> convection_gradients;
};

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class BoundaryCondition, class BoundaryValue>
SIMPLEFLUID_LOCAL StoredScalarReconstruction<Pack, MeshType> prepare_stored_scalar_reconstruction(
    const ScalarCellFieldStored<Pack, MeshType>& old_values,
    const WeightedScalarAssemblyOptions<Pack, MeshType>& options,
    const TransportGeometryCache<MeshType>* geometry_cache,
    const NonOrthogonalWeights<typename Pack::scalar_type>& weights, bool has_nonzero_diffusivity,
    bool has_dirichlet_boundary, const BoundaryCondition& cached_boundary_condition,
    const BoundaryValue& cached_boundary_value, std::vector<BoundaryFaceLocation<MeshType>>& local_locations,
    const std::vector<BoundaryFaceLocation<MeshType>>*& locations)
{
    using scalar_type = typename Pack::scalar_type;
    const auto& mesh = old_values.mesh();
    const auto discretization = options.discretization;
    const auto* correction_field = options.correction.lagged_field;

    // A local shortcut must not strand another rank in a gradient import.
    // Boundary overrides participate in the global diffusion test above;
    // cache and callback validation remain unconditional even when it is zero.
    bool needs_non_orthogonal_correction = has_nonzero_diffusivity;
    if (needs_non_orthogonal_correction)
    {
        const auto local_non_orthogonal = geometry_cache == nullptr ? stored_transport_has_non_orthogonal_faces(mesh)
                                                                    : geometry_cache->has_non_orthogonal_faces();
        needs_non_orthogonal_correction =
            reduce_transport_validation_state(mesh, std::array<int, 1>{local_non_orthogonal ? 1 : 0})[0] != 0;
    }

    std::vector<AffineLeastSquaresGradientStencil<MeshType>> gradient_stencils;
    // With zero diffusion and upwind advection, Neumann boundaries never use
    // affine stencils. Retain reconstruction for Dirichlet boundaries because
    // their implicit stencil entries also define reusable zero-valued slots.
    // Both flags are already collective, and all callbacks remain validated.
    if (has_nonzero_diffusivity || discretization.convection != ScalarConvectionScheme::Upwind ||
        has_dirichlet_boundary)
    {
        select_stored_scalar_affine_geometry(mesh, cached_boundary_condition, cached_boundary_value, geometry_cache,
            gradient_stencils, local_locations, locations);
    }

    std::unique_ptr<VectorCellFieldStored<Pack, MeshType>> partition_gradients;
    if (needs_non_orthogonal_correction && weights.implicit > scalar_type{})
    {
        partition_gradients = std::make_unique<VectorCellFieldStored<Pack, MeshType>>(
            old_values.mesh_ptr(), "stored_partition_weighted_scalar_gradient");
        const auto& lagged = correction_field == nullptr ? old_values : *correction_field;
        evaluate_stored_scalar_gradients(lagged, gradient_stencils, *partition_gradients);
    }

    std::unique_ptr<VectorCellFieldStored<Pack, MeshType>> convection_gradients;
    if (discretization.convection == ScalarConvectionScheme::BoundedLinearUpwind)
    {
        convection_gradients = std::make_unique<VectorCellFieldStored<Pack, MeshType>>(
            old_values.mesh_ptr(), "stored_bounded_linear_upwind_gradient");
        evaluate_stored_scalar_gradients(old_values, gradient_stencils, *convection_gradients);
    }
    return {needs_non_orthogonal_correction, std::move(gradient_stencils), std::move(partition_gradients),
        std::move(convection_gradients)};
}

template<class ValueView, class FluxView, class GradientView> struct SIMPLEFLUID_LOCAL StoredScalarRowViews
{
    const ValueView& old_value_data;
    const ValueView& older_value_data;
    const FluxView& face_flux_data;
    const GradientView& partition_gradient_data;
    const GradientView& convection_gradient_data;
};

template<SimpleFluid::MeshType MeshType, class Condition, class Value, class Diffusivity>
struct SIMPLEFLUID_LOCAL StoredScalarRowBoundary
{
    const std::vector<BoundaryFaceLocation<MeshType>>* locations;
    const Condition& condition;
    const Value& value;
    const Diffusivity& diffusivity;
};

template<TpetraTypePack Pack> struct SIMPLEFLUID_LOCAL StoredScalarRows
{
    FlatMatrixRow<typename Pack::local_ordinal_type, typename Pack::scalar_type> row_values;
    std::vector<StoredTransportMatrixRow<Pack>> rows;
};

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType> struct SIMPLEFLUID_LOCAL StoredScalarDiffusionRow
{
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;

    const MeshType& mesh;
    local_ordinal_type cell_lid;
    FlatMatrixRow<local_ordinal_type, scalar_type>& row_values;
    scalar_type& rhs_value;
    const TransportCoefficientView<Pack>& diffusivity_value;
    FaceCoefficientInterpolation coefficient_interpolation;
    scalar_type implicit_weight;
    const StoredScalarReconstruction<Pack, MeshType>& reconstruction;

    template<class Metrics, class GradientView>
    SIMPLEFLUID_LOCAL void add_interior_face(const Metrics& metrics, local_ordinal_type face_lid,
        local_ordinal_type other, const GradientView& partition_gradient_data) const
    {
        const auto& gradient_stencils = reconstruction.stencils;
        const auto face_diffusivity = face_coefficient_value(metrics, face_lid, cell_lid, other,
            diffusivity_value(cell_lid), diffusivity_value(other), coefficient_interpolation);
        if (face_diffusivity <= scalar_type{})
        {
            return;
        }
        const auto coefficient = interior_diffusion_coefficient(metrics, face_lid, cell_lid, other, face_diffusivity);
        add_matrix_entry(row_values, cell_lid, coefficient);
        add_matrix_entry(row_values, other, -coefficient);

        const auto tangential_area = non_orthogonal_area_vector(
            metrics.face_area_vector_outward(face_lid, cell_lid), metrics.cell_center_vector(face_lid, cell_lid));
        if (mesh.is_owned_cell(other) && static_cast<size_t>(other) < gradient_stencils.size())
        {
            add_non_orthogonal_stencil(cell_lid, scalar_type{0.5}, face_diffusivity, tangential_area);
            add_non_orthogonal_stencil(other, scalar_type{0.5}, face_diffusivity, tangential_area);
        }
        else if (reconstruction.needs_non_orthogonal_correction && implicit_weight > scalar_type{})
        {
            add_non_orthogonal_stencil(cell_lid, scalar_type{0.5}, face_diffusivity, tangential_area);
            if (reconstruction.partition_gradients == nullptr)
            {
                throw std::logic_error("Partition-face implicit weighted scalar "
                                       "reconstruction requires synchronized gradients.");
            }
            rhs_value += implicit_weight * face_diffusivity * scalar_type{0.5} *
                         vector_view_value<Pack>(partition_gradient_data, other).dot(tangential_area);
        }
    }

    template<class Metrics, class Boundary>
    SIMPLEFLUID_LOCAL void add_boundary_face(
        const Metrics& metrics, local_ordinal_type face_lid, const Boundary& boundary) const
    {
        const auto& [locations, cached_boundary_condition, cached_boundary_value, boundary_face_diffusivity] = boundary;
        const auto index = packed_face_local_id(mesh, face_lid);
        if (index >= locations->size() || !(*locations)[index].active)
        {
            return;
        }
        const auto location = (*locations)[index];
        const auto condition = cached_boundary_condition(location.batch_id, location.in_batch_id);
        const auto face_diffusivity =
            boundary_face_diffusivity(location.batch_id, location.in_batch_id, diffusivity_value(cell_lid));
        if (condition.type == BoundaryConditionType::Dirichlet || condition.type == BoundaryConditionType::Robin)
        {
            const auto weight = condition.type == BoundaryConditionType::Robin
                                    ? robin_boundary_weight(metrics, face_lid, cell_lid, condition.robin_coefficient)
                                    : scalar_type{1};
            const auto effective_diffusivity = face_diffusivity * weight;
            const auto coefficient = boundary_diffusion_coefficient(metrics, face_lid, cell_lid, effective_diffusivity);
            if (coefficient > scalar_type{})
            {
                add_matrix_entry(row_values, cell_lid, coefficient);
                rhs_value += coefficient * (condition.type == BoundaryConditionType::Robin
                                                   ? condition.value
                                                   : cached_boundary_value(location.batch_id, location.in_batch_id));
            }
            const auto tangential_area =
                non_orthogonal_area_vector(metrics.face_area_vector_outward(face_lid, cell_lid),
                    metrics.face_centroid(face_lid) - metrics.cell_centroid(cell_lid));
            add_non_orthogonal_stencil(cell_lid, scalar_type{1}, effective_diffusivity, tangential_area);
        }
        else if (condition.type == BoundaryConditionType::Neumann)
        {
            rhs_value += face_diffusivity * condition.value * static_cast<scalar_type>(metrics.face_area(face_lid));
        }
    }

private:
    SIMPLEFLUID_LOCAL void add_non_orthogonal_stencil(local_ordinal_type gradient_cell_lid, scalar_type gradient_weight,
        scalar_type face_diffusivity, const typename MeshType::Vec3& tangential_area) const
    {
        const auto& gradient_stencils = reconstruction.stencils;
        if (implicit_weight == scalar_type{} || gradient_weight == scalar_type{} ||
            !mesh.is_owned_cell(gradient_cell_lid) ||
            static_cast<size_t>(gradient_cell_lid) >= gradient_stencils.size())
        {
            return;
        }
        const auto scale = -implicit_weight * face_diffusivity * gradient_weight;
        const auto& stencil = gradient_stencils[static_cast<size_t>(gradient_cell_lid)];
        rhs_value -= scale * stencil.constant.dot(tangential_area);
        for (const auto& entry : stencil.entries)
        {
            add_matrix_entry(row_values, entry.cell_lid, scale * entry.coefficient.dot(tangential_area));
        }
        // Unfolded Dirichlet-like boundary terms act on
        // differences relative to the owning cell's value.
        for (const auto& term : stencil.boundary_terms)
        {
            add_matrix_entry(row_values, gradient_cell_lid, -(scale * term.basis.dot(tangential_area)));
            rhs_value -= scale * term.basis.dot(tangential_area) * term.value;
        }
    }
};

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class Boundary, class Views>
SIMPLEFLUID_LOCAL void assemble_stored_scalar_rows(const StoredScalarAssemblyTerms<Pack, MeshType>& terms,
    const WeightedScalarAssemblyOptions<Pack, MeshType>& options, const ALEControlVolumeState* ale,
    bool has_distinct_old_storage, const StoredScalarTimeAndCorrection<typename Pack::scalar_type>& time_and_correction,
    const StoredScalarCellSamples<typename Pack::scalar_type>& samples,
    const StoredScalarReconstruction<Pack, MeshType>& reconstruction,
    const TransportAssemblyGeometry<MeshType>& assembly_geometry, const Boundary& boundary, const Views& views,
    typename Pack::vector_type& rhs, StoredScalarRows<Pack>& workspace)
{
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    const auto& mesh = terms.history.old_values.mesh();
    const auto* older_values = terms.history.older_values;
    const auto time_step = terms.history.time_step;
    const auto& coefficients = terms.coefficients;
    const auto& diffusivity_value = coefficients.diffusion;
    const auto discretization = options.discretization;
    const auto coefficient_interpolation = options.coefficient_interpolation;
    const auto& [transient_coefficients, weights] = time_and_correction;
    const auto& [sink_values, fixed_values, source_values] = samples;
    const auto* locations = boundary.locations;
    const auto& cached_boundary_value = boundary.value;
    const auto& [old_value_data, older_value_data, face_flux_data, partition_gradient_data, convection_gradient_data] =
        views;
    auto& [row_values, rows] = workspace;

    const auto assemble_rows = [&](const auto& weight_policy)
    {
        const auto& storage_value = weight_policy.storage;
        const auto& old_storage_value = weight_policy.old_storage;
        visit_transport_assembly_rows(mesh, assembly_geometry,
            [&](local_ordinal_type cell_lid, auto cell_volume, const auto& visit_faces)
            {
                const auto owned = static_cast<size_t>(cell_lid);
                const auto volume = static_cast<scalar_type>(cell_volume);
                const auto cell_storage = storage_value(cell_lid);
                const auto cell_advection = weight_policy.cell_advection(cell_lid, cell_storage);
                const auto new_volume =
                    ale == nullptr ? volume : static_cast<scalar_type>(ale->new_cell_volumes()[owned]);
                const auto old_volume =
                    ale == nullptr ? volume : static_cast<scalar_type>(ale->old_cell_volumes()[owned]);
                const auto transient =
                    discretization.mode == AssemblyMode::Steady ? scalar_type{} : cell_storage * new_volume / time_step;
                const auto sink = sink_values[owned];

                row_values.clear();
                add_matrix_entry(row_values, cell_lid, transient_coefficients.diagonal * transient + new_volume * sink);
                auto rhs_value = [&]
                {
                    if (discretization.mode == AssemblyMode::Steady)
                        return new_volume * source_values[owned];
                    if (!has_distinct_old_storage && ale == nullptr)
                    {
                        return transient *
                                   (transient_coefficients.previous * old_value_data(cell_lid, 0) +
                                       transient_coefficients.older *
                                           (older_values == nullptr ? scalar_type{} : older_value_data(cell_lid, 0))) +
                               volume * source_values[owned];
                    }
                    const auto accepted_storage = old_storage_value(cell_lid);
                    return accepted_storage * old_volume / time_step * old_value_data(cell_lid, 0) +
                           new_volume * source_values[owned];
                }();

                const StoredScalarDiffusionRow<Pack, MeshType> diffusion{mesh, cell_lid, row_values, rhs_value,
                    diffusivity_value, coefficient_interpolation, weights.implicit, reconstruction};

                visit_faces(
                    [&](const auto& face, const auto& metrics)
                    {
                        const auto face_lid = face.face_lid;
                        using face_type = std::remove_cvref_t<decltype(face)>;
                        constexpr auto is_interior = face_type::interior;
                        const auto other = face.other;
                        if constexpr (is_interior)
                        {
                            row_values.ensure(other);
                        }

                        const auto owner_flux = face_flux_data(face_lid, 0);
                        const auto outward_flux = face_type::owned_orientation ? owner_flux : -owner_flux;
                        if (outward_flux >= scalar_type{})
                        {
                            add_matrix_entry(row_values, cell_lid, outward_flux * cell_advection);
                        }
                        else if constexpr (is_interior)
                        {
                            add_matrix_entry(row_values, other, outward_flux * weight_policy.advection(other));
                        }
                        else if constexpr (face_type::boundary)
                        {
                            const auto index = packed_face_local_id(mesh, face_lid);
                            if (index < locations->size() && (*locations)[index].active)
                            {
                                const auto location = (*locations)[index];
                                rhs_value -= outward_flux * cell_advection *
                                             cached_boundary_value(location.batch_id, location.in_batch_id);
                            }
                        }

                        if constexpr (is_interior)
                        {
                            if (reconstruction.convection_gradients != nullptr)
                            {
                                const auto upwind = outward_flux >= scalar_type{} ? cell_lid : other;
                                const auto downwind = outward_flux >= scalar_type{} ? other : cell_lid;
                                const auto upwind_value = old_value_data(upwind, 0);
                                const auto face_value =
                                    bounded_linear_upwind_face_value(upwind_value, old_value_data(downwind, 0),
                                        vector_view_value<Pack>(convection_gradient_data, upwind),
                                        cell_to_face_displacement(metrics, face_lid, upwind));
                                rhs_value += deferred_convection_rhs_correction(
                                    outward_flux, weight_policy.advection(upwind), upwind_value, face_value);
                            }
                        }

                        if constexpr (is_interior)
                        {
                            diffusion.add_interior_face(metrics, face_lid, other, partition_gradient_data);
                            return;
                        }

                        if constexpr (!face_type::boundary)
                        {
                            return;
                        }
                        diffusion.add_boundary_face(metrics, face_lid, boundary);
                    });

                if (fixed_values[owned])
                {
                    row_values.fill(scalar_type{});
                    row_values.set(cell_lid, scalar_type{1});
                    rhs_value = *fixed_values[owned];
                }
                rows.push_back(capture_transport_row<Pack>(row_values));
                rhs.replaceLocalValue(cell_lid, rhs_value);
            });
    };
    std::visit(assemble_rows, coefficients.weights);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL TransportSystem<Pack> assemble_stored_scalar_coefficients(
    StoredScalarAssemblyTerms<Pack, MeshType> terms, CoefficientTransportBoundary<Pack, MeshType> boundary,
    WeightedScalarAssemblyOptions<Pack, MeshType> options, WeightedScalarAssemblyContext<Pack, MeshType> resources,
    StoredScalarAssemblyMetadata metadata)
{
    const auto& old_values = terms.history.old_values;
    const auto& face_fluxes = terms.face_fluxes;
    auto cached_matrix = std::move(resources.cached_matrix);
    const auto* geometry_cache = resources.geometry_cache;
    auto boundary_value = std::move(boundary.value);
    auto boundary_condition = std::move(boundary.condition);
    const auto* correction_field = (options.correction).lagged_field;
    const auto coefficient_interpolation = options.coefficient_interpolation;
    const auto* ale = resources.ale;
    const auto* older_values = terms.history.older_values;
    auto source = std::move(terms.sources.source);
    auto implicit_sink = std::move(terms.sources.implicit_sink);
    auto fixed_cell_value = std::move(terms.constraints.fixed_cell_value);
    const auto* boundary_diffusivity = boundary.coefficients;
    auto* symbolic_plan = resources.symbolic_plan;
    auto cached_rhs = std::move(resources.cached_rhs);
    const auto& coefficients = terms.coefficients;
    const auto rhs_only = metadata.rhs_only;

    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;

    const auto& diffusivity_value = coefficients.diffusion;

    const auto& mesh = old_values.mesh();
    const auto execution = acquire_mesh_execution(mesh);
    const auto time_and_correction =
        validate_stored_scalar_time_and_correction(terms, options, resources, cached_rhs, metadata);
    const auto& weights = time_and_correction.weights;
    const auto [prefix, has_nonzero_diffusivity] =
        validate_stored_scalar_coefficients<Pack>(mesh, terms.history.time_step, coefficients, boundary_diffusivity,
            geometry_cache, coefficient_interpolation, source, metadata);

    auto boundary_face_diffusivity = [&](int batch_id, size_t in_batch_id, scalar_type owner_value)
    { return boundary_coefficient<Pack>(boundary_diffusivity, batch_id, in_batch_id, owner_value); };

    const auto cell_samples = sample_stored_scalar_cells<Pack>(mesh, source, implicit_sink, fixed_cell_value, prefix);

    std::vector<BoundaryFaceLocation<MeshType>> local_locations;
    const std::vector<BoundaryFaceLocation<MeshType>>* locations{};
    if (geometry_cache != nullptr)
    {
        locations = &geometry_cache->boundary_locations();
    }
    else
    {
        local_locations = boundary_face_locations(mesh);
        locations = &local_locations;
    }

    std::vector<SimpleFluid::BoundaryCondition> boundary_conditions(locations->size());
    std::vector<scalar_type> boundary_values(locations->size(), scalar_type{});
    TransportAssemblyGeometry<MeshType> local_assembly_geometry;
    const auto& assembly_geometry = select_transport_assembly_geometry(mesh, local_assembly_geometry, geometry_cache);
    const auto& boundary_indices = assembly_geometry.boundary_indices;
    const auto has_dirichlet_boundary =
        sample_stored_scalar_boundaries<Pack>(mesh, *locations, assembly_geometry.physical_boundary_faces,
            boundary_condition, boundary_value, metadata.allow_robin, prefix, boundary_conditions, boundary_values);

    const auto boundary_index = [&](int batch_id, size_t in_batch_id)
    {
        const auto iter = boundary_indices.find(std::pair{batch_id, in_batch_id});
        if (iter == boundary_indices.end())
        {
            throw std::logic_error(prefix + " requested an unknown boundary face.");
        }
        return iter->second;
    };
    const auto cached_boundary_condition = [&](int batch_id, size_t in_batch_id)
    { return boundary_conditions[boundary_index(batch_id, in_batch_id)]; };
    const auto cached_boundary_value = [&](int batch_id, size_t in_batch_id)
    { return boundary_values[boundary_index(batch_id, in_batch_id)]; };

    const auto reconstruction = prepare_stored_scalar_reconstruction<Pack>(old_values, options, geometry_cache, weights,
        has_nonzero_diffusivity, has_dirichlet_boundary, cached_boundary_condition, cached_boundary_value,
        local_locations, locations);
    const auto& [needs_non_orthogonal_correction, gradient_stencils, partition_gradients, convection_gradients] =
        reconstruction;

    auto rhs = cached_rhs.is_null() ? Teuchos::rcp(new typename Pack::vector_type(mesh.owned_cell_map(), true))
                                    : std::move(cached_rhs);
    rhs->putScalar(scalar_type{});
    StoredScalarRows<Pack> workspace{FlatMatrixRow<local_ordinal_type, scalar_type>(mesh.num_local_cells(), 64), {}};
    workspace.rows.reserve(mesh.num_owned_cells());
    const auto old_value_data = old_values.local_read_view();
    const auto older_value_data =
        older_values == nullptr ? decltype(old_value_data){} : older_values->local_read_view();
    const auto face_flux_data = face_fluxes.local_read_view();
    using gradient_view_type = decltype(partition_gradients->local_read_view());
    const auto partition_gradient_data =
        partition_gradients == nullptr ? gradient_view_type{} : partition_gradients->local_read_view();
    const auto convection_gradient_data =
        convection_gradients == nullptr ? gradient_view_type{} : convection_gradients->local_read_view();

    const StoredScalarRowBoundary row_boundary{
        locations, cached_boundary_condition, cached_boundary_value, boundary_face_diffusivity};
    const StoredScalarRowViews row_views{
        old_value_data, older_value_data, face_flux_data, partition_gradient_data, convection_gradient_data};
    assemble_stored_scalar_rows(terms, options, ale, metadata.has_distinct_old_storage, time_and_correction,
        cell_samples, reconstruction, assembly_geometry, row_boundary, row_views, *rhs, workspace);

    if (needs_non_orthogonal_correction && correction_field != nullptr && weights.explicit_ > scalar_type{})
    {
        add_stored_variable_scalar_explicit_non_orthogonal_correction<Pack>(*correction_field,
            cached_boundary_condition, diffusivity_value, boundary_face_diffusivity, *rhs, weights.explicit_,
            gradient_stencils, *locations, coefficient_interpolation, assembly_geometry);
    }
    const auto& fixed_values = cell_samples.fixed;
    for (size_t owned = 0; owned < fixed_values.size(); ++owned)
    {
        if (fixed_values[owned])
        {
            rhs->replaceLocalValue(static_cast<local_ordinal_type>(owned), *fixed_values[owned]);
        }
    }

    if (rhs_only && cached_matrix.is_null())
        throw std::invalid_argument("Prepared physical RHS requires an assembled operator.");
    const auto matrix = rhs_only ? cached_matrix
                                 : finish_stored_transport_matrix<Pack>(
                                       mesh, std::move(cached_matrix), 32, workspace.rows, symbolic_plan);
    return {matrix, rhs};
}

} // namespace SimpleFluid::FVM::detail
