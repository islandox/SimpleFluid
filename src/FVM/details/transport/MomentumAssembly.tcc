/** @file MomentumAssembly.tcc
 * @brief Validate stored momentum inputs and assemble the three component rows.
 */
#include "FVM/FieldViewAccess.hh"
#include "FVM/TransportSystem.hh"
#include "FVM/details/DiagnosticCapture.hh"
#include "FVM/details/FieldStoredTransportSystem.hh"
#include "FVM/details/TransportAssemblyGeometry.hh"

#include <Teuchos_RCP.hpp>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <fstream>
#include <iomanip>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace SimpleFluid::FVM::detail
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL StoredNonOrthogonalWeights<typename Pack::scalar_type> validate_stored_momentum_inputs(
    const MomentumTerms<Pack, MeshType>& terms, const MomentumAssemblyOptions<Pack, MeshType>& options,
    const MomentumAssemblyContext<Pack, MeshType>& resources,
    const MeshBoundaryCache<Pack, MeshType>* boundary_dynamic_viscosity)
{
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    const auto& old_velocity = terms.history.old_values;
    const auto& mesh = old_velocity.mesh();
    const auto& face_fluxes = terms.face_fluxes;
    const auto& dynamic_viscosity = terms.material.dynamic_viscosity;
    const auto reference_density = terms.material.reference_density;
    const auto time_step = terms.history.time_step;
    const auto* ale = resources.ale;
    const auto* geometry_cache = resources.geometry_cache;
    const auto* gradient_workspace = resources.gradient_workspace;
    const auto treatment = options.correction.treatment;
    const auto* correction_field = options.correction.lagged_field;
    const auto coefficient_interpolation = options.coefficient_interpolation;
    const std::array<int, 2> local_ale_state{ale == nullptr ? 0 : 1, ale == nullptr ? 0 : -1};
    const auto ale_state = reduce_transport_validation_state(mesh, local_ale_state);
    if (ale_state[0] != -ale_state[1])
    {
        throw std::invalid_argument(
            "physical_momentum_transport_system requires every rank to select the same ALE state category.");
    }
    if (ale != nullptr)
    {
        ale->validate(mesh, static_cast<real_t>(time_step));
    }
    const auto weights = validate_stored_non_orthogonal_selection<Pack>(
        mesh, treatment, correction_field, "physical_momentum_transport_system");

    const int incompatible_fields =
        old_velocity.mesh_ptr().get() != face_fluxes.mesh_ptr().get() ||
                old_velocity.mesh_ptr().get() != dynamic_viscosity.mesh_ptr().get() ||
                (gradient_workspace != nullptr && gradient_workspace->mesh_ptr().get() != &mesh)
            ? 1
            : 0;
    int invalid_boundary_cache = 0;
    try
    {
        validate_boundary_coefficient_cache<Pack>(
            mesh, boundary_dynamic_viscosity, "physical_momentum_transport_system");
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
    int invalid_viscosity = 0;
    if (incompatible_fields == 0)
    {
        const auto viscosity_values = dynamic_viscosity.local_read_view();
        const auto local_cells = mesh.num_local_cells();
        for (size_t local = 0; local < local_cells; ++local)
        {
            const auto cell_lid = static_cast<local_ordinal_type>(local);
            const auto viscosity = viscosity_values(cell_lid, 0);
            invalid_viscosity = invalid_viscosity || !std::isfinite(viscosity) || viscosity < scalar_type{};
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
        mesh, std::array<int, 7>{incompatible_fields,
                  !std::isfinite(time_step) || time_step <= scalar_type{} || !std::isfinite(reference_density) ||
                          reference_density <= scalar_type{}
                      ? 1
                      : 0,
                  invalid_boundary_cache, invalid_geometry_cache, invalid_viscosity, interpolation_state,
                  -interpolation_state});
    if (validation_state[0] != 0)
    {
        throw std::invalid_argument("physical_momentum_transport_system requires fields on the "
                                    "same mesh.");
    }
    if (validation_state[1] != 0)
    {
        throw std::invalid_argument("physical_momentum_transport_system requires a finite positive "
                                    "time step and reference density.");
    }
    if (validation_state[2] != 0)
    {
        throw std::invalid_argument(
            "physical_momentum_transport_system received an invalid boundary-coefficient cache.");
    }
    if (validation_state[3] != 0)
    {
        throw std::invalid_argument("physical_momentum_transport_system received a geometry cache on the wrong mesh.");
    }
    if (validation_state[4] != 0)
    {
        throw std::invalid_argument("physical_momentum_transport_system requires finite "
                                    "non-negative dynamic viscosity.");
    }
    if (validation_state[5] == 2 || -validation_state[6] != validation_state[5])
    {
        throw std::invalid_argument("physical_momentum_transport_system requires every rank to use the same valid "
                                    "face-coefficient interpolation.");
    }
    return weights;
}

template<SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL std::unique_ptr<std::ofstream> open_stored_momentum_source_dump(
    const MeshType& mesh, bool capture_stress, const std::string& stress_prefix)
{
    std::unique_ptr<std::ofstream> source_dump;
    if (capture_stress)
    {
        const int dump_rank = mesh.owned_cell_map()->getComm()->getRank();
        const int dump_size = mesh.owned_cell_map()->getComm()->getSize();
        source_dump = std::make_unique<std::ofstream>(
            stress_prefix + "_source_np" + std::to_string(dump_size) + "_rank" + std::to_string(dump_rank) + ".csv",
            std::ios::trunc);
        if (source_dump->good())
            *source_dump << std::setprecision(17) << "cell_geometry_gid,source_x,source_y,source_z\n";
    }
    return source_dump;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL std::unique_ptr<TensorCellFieldStored<Pack, MeshType>> prepare_stored_momentum_partition_gradients(
    const VectorCellFieldStored<Pack, MeshType>& old_velocity,
    const VectorCellFieldStored<Pack, MeshType>* correction_field,
    const std::vector<VectorAffineLeastSquaresGradientStencil<MeshType>>& gradient_stencils,
    const StoredNonOrthogonalWeights<typename Pack::scalar_type>& weights)
{
    using scalar_type = typename Pack::scalar_type;
    std::unique_ptr<TensorCellFieldStored<Pack, MeshType>> partition_gradients;
    if (weights.implicit > scalar_type{})
    {
        partition_gradients = std::make_unique<TensorCellFieldStored<Pack, MeshType>>(
            old_velocity.mesh_ptr(), "stored_partition_momentum_non_orthogonal_gradient");
        const auto& lagged_field = correction_field == nullptr ? old_velocity : *correction_field;
        evaluate_stored_vector_gradients(lagged_field, gradient_stencils, *partition_gradients);
    }
    return partition_gradients;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class Viscosity>
struct SIMPLEFLUID_LOCAL StoredMomentumRowBoundary
{
    const std::vector<BoundaryFaceLocation<MeshType>>* locations;
    const VectorBoundaryValueProvider<Pack>& value;
    const BoundaryFaceSelector& diffusion;
    const Viscosity& viscosity;
};

template<TpetraTypePack Pack> struct SIMPLEFLUID_LOCAL StoredMomentumRows
{
    FlatMatrixRow<typename Pack::local_ordinal_type, typename Pack::scalar_type> row_values;
    std::vector<StoredTransportMatrixRow<Pack>> rows;
};

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class ViscosityView, class GradientView>
struct SIMPLEFLUID_LOCAL StoredMomentumDiffusionRow
{
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    static constexpr size_t components = 3;

    const MeshType& mesh;
    local_ordinal_type cell_lid;
    FlatMatrixRow<local_ordinal_type, scalar_type>& row_values;
    typename Pack::multi_vector_type& rhs;
    const ViscosityView& viscosity_values;
    scalar_type reference_density;
    FaceCoefficientInterpolation coefficient_interpolation;
    scalar_type implicit_weight;
    const std::vector<VectorAffineLeastSquaresGradientStencil<MeshType>>& gradient_stencils;
    const TensorCellFieldStored<Pack, MeshType>* partition_gradients;
    const std::optional<GradientView>& partition_values;

    template<class Metrics>
    SIMPLEFLUID_LOCAL void add_interior_face(
        const Metrics& metrics, local_ordinal_type face_lid, local_ordinal_type other) const
    {
        const auto face_kinematic_viscosity =
            face_coefficient_value(metrics, face_lid, cell_lid, other, viscosity_values(cell_lid, 0),
                viscosity_values(other, 0), coefficient_interpolation) /
            reference_density;
        if (face_kinematic_viscosity <= scalar_type{})
        {
            return;
        }
        const auto coefficient =
            interior_diffusion_coefficient(metrics, face_lid, cell_lid, other, face_kinematic_viscosity);
        add_matrix_entry(row_values, cell_lid, coefficient);
        add_matrix_entry(row_values, other, -coefficient);
        const auto tangential_area = non_orthogonal_area_vector(
            metrics.face_area_vector_outward(face_lid, cell_lid), metrics.cell_center_vector(face_lid, cell_lid));
        if (mesh.is_owned_cell(other) && static_cast<size_t>(other) < gradient_stencils.size())
        {
            add_non_orthogonal_stencil(cell_lid, scalar_type{0.5}, face_kinematic_viscosity, tangential_area);
            add_non_orthogonal_stencil(other, scalar_type{0.5}, face_kinematic_viscosity, tangential_area);
        }
        else if (implicit_weight > scalar_type{})
        {
            add_non_orthogonal_stencil(cell_lid, scalar_type{0.5}, face_kinematic_viscosity, tangential_area);
            if (partition_gradients == nullptr)
            {
                throw std::logic_error("Partition-face implicit momentum reconstruction "
                                       "requires synchronized remote gradients.");
            }
            const auto remote_gradient = tensor_view_value<Pack>(*partition_values, other);
            for (size_t component = 0; component < components; ++component)
            {
                rhs.sumIntoLocalValue(cell_lid, component,
                    implicit_weight * face_kinematic_viscosity * scalar_type{0.5} *
                        remote_gradient[component].dot(tangential_area));
            }
        }
    }

    template<class Metrics, class Boundary>
    SIMPLEFLUID_LOCAL void add_boundary_face(
        const Metrics& metrics, local_ordinal_type face_lid, const Boundary& boundary) const
    {
        const auto& [locations, boundary_value, boundary_diffusion, boundary_viscosity] = boundary;
        const auto index = packed_face_local_id(mesh, face_lid);
        if (index >= locations->size() || !(*locations)[index].active)
        {
            return;
        }
        const auto location = (*locations)[index];
        if (!boundary_diffusion(location.batch_id, location.in_batch_id))
        {
            return;
        }
        const auto face_kinematic_viscosity =
            boundary_viscosity(location.batch_id, location.in_batch_id, viscosity_values(cell_lid, 0)) /
            reference_density;
        const auto coefficient = boundary_diffusion_coefficient(metrics, face_lid, cell_lid, face_kinematic_viscosity);
        if (coefficient > scalar_type{})
        {
            add_matrix_entry(row_values, cell_lid, coefficient);
            const auto value = boundary_value(location.batch_id, location.in_batch_id);
            for (size_t component = 0; component < components; ++component)
            {
                rhs.sumIntoLocalValue(cell_lid, component, coefficient * value.component(component));
            }
        }
        const auto tangential_area = non_orthogonal_area_vector(metrics.face_area_vector_outward(face_lid, cell_lid),
            metrics.face_centroid(face_lid) - metrics.cell_centroid(cell_lid));
        add_non_orthogonal_stencil(cell_lid, scalar_type{1}, face_kinematic_viscosity, tangential_area);
    }

private:
    SIMPLEFLUID_LOCAL void add_non_orthogonal_stencil(local_ordinal_type gradient_cell_lid, scalar_type gradient_weight,
        scalar_type face_kinematic_viscosity, const typename MeshType::Vec3& tangential_area) const
    {
        if (implicit_weight == scalar_type{} || gradient_weight == scalar_type{} ||
            !mesh.is_owned_cell(gradient_cell_lid) ||
            static_cast<size_t>(gradient_cell_lid) >= gradient_stencils.size())
        {
            return;
        }
        const auto scale = -implicit_weight * face_kinematic_viscosity * gradient_weight;
        const auto& stencil = gradient_stencils[static_cast<size_t>(gradient_cell_lid)];
        for (size_t component = 0; component < components; ++component)
        {
            rhs.sumIntoLocalValue(cell_lid, component, -scale * stencil.constants[component].dot(tangential_area));
        }
        for (const auto& entry : stencil.entries)
        {
            add_matrix_entry(row_values, entry.cell_lid, scale * entry.coefficient.dot(tangential_area));
        }
        // Unfolded Dirichlet-like boundary terms act on
        // differences relative to the owning cell's components:
        // one shared basis column for the owning cell and
        // per-component prescribed values on the right-hand side.
        for (const auto& term : stencil.boundary_terms)
        {
            const auto basis_area = scale * term.basis.dot(tangential_area);
            add_matrix_entry(row_values, gradient_cell_lid, -basis_area);
            for (size_t component = 0; component < components; ++component)
            {
                rhs.sumIntoLocalValue(cell_lid, component, -basis_area * term.value[component]);
            }
        }
    }
};

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class Viscosity>
SIMPLEFLUID_LOCAL void assemble_stored_momentum_rows(const MomentumTerms<Pack, MeshType>& terms,
    const MomentumAssemblyOptions<Pack, MeshType>& options, const ALEControlVolumeState* ale,
    const VectorCellValueProvider<Pack>& source, std::ofstream* source_dump,
    const StoredNonOrthogonalWeights<typename Pack::scalar_type>& weights,
    const TransportAssemblyGeometry<MeshType>& assembly_geometry,
    const std::vector<VectorAffineLeastSquaresGradientStencil<MeshType>>& gradient_stencils,
    const TensorCellFieldStored<Pack, MeshType>* partition_gradients,
    const StoredMomentumRowBoundary<Pack, MeshType, Viscosity>& boundary, typename Pack::multi_vector_type& rhs,
    StoredMomentumRows<Pack>& workspace)
{
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    constexpr size_t components = 3;

    const auto& old_velocity = terms.history.old_values;
    const auto& mesh = old_velocity.mesh();
    const auto& face_fluxes = terms.face_fluxes;
    const auto& dynamic_viscosity = terms.material.dynamic_viscosity;
    const auto reference_density = terms.material.reference_density;
    const auto time_step = terms.history.time_step;
    const auto mode = options.mode;
    const auto coefficient_interpolation = options.coefficient_interpolation;
    const auto* locations = boundary.locations;
    const auto& boundary_value = boundary.value;
    auto& [row_values, rows] = workspace;
    // All input views are acquired after gradient synchronization. End this
    // scope before deferred/stress kernels synchronize their own workspaces.
    const auto velocity_values = old_velocity.local_read_view();
    const auto flux_values = face_fluxes.local_read_view();
    const auto viscosity_values = dynamic_viscosity.local_read_view();
    using gradient_view_type = decltype(std::as_const(*partition_gradients).local_read_view());
    std::optional<gradient_view_type> partition_values;
    if (partition_gradients)
        partition_values.emplace(std::as_const(*partition_gradients).local_read_view());
    visit_transport_assembly_rows(mesh, assembly_geometry,
        [&](local_ordinal_type cell_lid, auto cell_volume, const auto& visit_faces)
        {
            const auto owned = static_cast<size_t>(cell_lid);
            const auto volume = static_cast<scalar_type>(cell_volume);
            const auto new_volume = ale == nullptr ? volume : static_cast<scalar_type>(ale->new_cell_volumes()[owned]);
            const auto old_volume = ale == nullptr ? volume : static_cast<scalar_type>(ale->old_cell_volumes()[owned]);
            const auto transient = mode == AssemblyMode::Steady ? scalar_type{} : new_volume / time_step;
            const auto old_transient = mode == AssemblyMode::Steady ? scalar_type{} : old_volume / time_step;
            const auto old_value = vector_view_value<Pack>(velocity_values, cell_lid);
            const auto source_value = source(cell_lid);
            row_values.clear();
            add_matrix_entry(row_values, cell_lid, transient);
            for (size_t component = 0; component < components; ++component)
            {
                rhs.replaceLocalValue(cell_lid, component,
                    (ale == nullptr ? transient : old_transient) * old_value.component(component) +
                        new_volume * source_value.component(component));
            }
            if (source_dump)
            {
                if constexpr (requires { mesh.cell_geometry_global_id(cell_lid); })
                    *source_dump << mesh.cell_geometry_global_id(cell_lid);
                else
                    *source_dump << mesh.owned_cell_map()->getGlobalElement(cell_lid);
                for (size_t component = 0; component < components; ++component)
                    *source_dump << ',' << new_volume * source_value.component(component);
                *source_dump << '\n';
            }

            const StoredMomentumDiffusionRow<Pack, MeshType, decltype(viscosity_values), gradient_view_type> diffusion{
                mesh, cell_lid, row_values, rhs, viscosity_values, reference_density, coefficient_interpolation,
                weights.implicit, gradient_stencils, partition_gradients, partition_values};

            visit_faces(
                [&](const auto& face, const auto& metrics)
                {
                    const auto face_lid = face.face_lid;
                    using face_type = std::remove_cvref_t<decltype(face)>;
                    constexpr auto is_interior = face_type::interior;
                    local_ordinal_type other{};
                    if constexpr (is_interior)
                    {
                        other = face.other;
                        row_values.ensure(other);
                    }

                    const auto owner_flux = flux_values(face_lid, 0);
                    const auto outward_flux = face_type::owned_orientation ? owner_flux : -owner_flux;
                    if (outward_flux >= scalar_type{})
                    {
                        add_matrix_entry(row_values, cell_lid, outward_flux);
                    }
                    else if constexpr (is_interior)
                    {
                        add_matrix_entry(row_values, other, outward_flux);
                    }
                    else if constexpr (face_type::boundary)
                    {
                        const auto index = packed_face_local_id(mesh, face_lid);
                        if (index < locations->size() && (*locations)[index].active)
                        {
                            const auto location = (*locations)[index];
                            const auto value = boundary_value(location.batch_id, location.in_batch_id);
                            for (size_t component = 0; component < components; ++component)
                            {
                                rhs.sumIntoLocalValue(cell_lid, component, -outward_flux * value.component(component));
                            }
                        }
                    }

                    if constexpr (is_interior)
                    {
                        diffusion.add_interior_face(metrics, face_lid, other);
                        return;
                    }

                    if constexpr (!face_type::boundary)
                    {
                        return;
                    }
                    diffusion.add_boundary_face(metrics, face_lid, boundary);
                });

            rows.push_back(capture_transport_row<Pack>(row_values));
        });
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL VectorTransportSystem<Pack> assemble_stored_momentum(MomentumTerms<Pack, MeshType> terms,
    MomentumTransportBoundary<Pack, MeshType> boundary, MomentumAssemblyOptions<Pack, MeshType> options,
    MomentumAssemblyContext<Pack, MeshType> resources)
{
    const auto& old_velocity = terms.history.old_values;
    auto cached_matrix = std::move(resources.cached_matrix);
    const auto* geometry_cache = resources.geometry_cache;
    auto boundary_value = std::move(boundary.value);
    const auto* correction_field = (options.correction).lagged_field;
    const auto coefficient_interpolation = options.coefficient_interpolation;
    const auto* ale = resources.ale;
    auto boundary_diffusion = std::move(boundary.diffusion);
    const auto& dynamic_viscosity = terms.material.dynamic_viscosity;
    const auto reference_density = terms.material.reference_density;
    auto source = std::move(terms.acceleration_source);
    const auto* boundary_dynamic_viscosity = boundary.coefficients;
    auto* gradient_workspace = resources.gradient_workspace;
    auto zero_gradient_stress = std::move(boundary.zero_gradient_stress);
    const auto mode = options.mode;

    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    constexpr size_t components = 3;

    const auto& mesh = old_velocity.mesh();
    validate_assembly_mode(mesh, mode);
    const auto execution = acquire_mesh_execution(mesh);
    // Opt-in isolation capture for the pre-stress RHS decomposition. Off by default.
    const bool capture_stress =
        mode == AssemblyMode::Steady && SimpleFluid::diagnostics::transpose_stress_capture_enabled();
    const std::string& stress_prefix = SimpleFluid::diagnostics::capture_configuration().transpose_stress_prefix;
    const auto source_dump = open_stored_momentum_source_dump(mesh, capture_stress, stress_prefix);
    const auto weights = validate_stored_momentum_inputs(terms, options, resources, boundary_dynamic_viscosity);

    auto boundary_viscosity = [&](int batch_id, size_t in_batch_id, scalar_type owner_value)
    { return boundary_coefficient<Pack>(boundary_dynamic_viscosity, batch_id, in_batch_id, owner_value); };

    std::vector<VectorAffineLeastSquaresGradientStencil<MeshType>> gradient_stencils;
    std::vector<BoundaryFaceLocation<MeshType>> local_locations;
    const std::vector<BoundaryFaceLocation<MeshType>>* locations{};
    select_stored_affine_geometry(mesh, boundary_value, geometry_cache, gradient_stencils, local_locations, locations);

    const auto partition_gradients =
        prepare_stored_momentum_partition_gradients<Pack>(old_velocity, correction_field, gradient_stencils, weights);

    auto rhs = Teuchos::rcp(new typename Pack::multi_vector_type(mesh.owned_cell_map(), components, true));
    StoredMomentumRows<Pack> workspace{FlatMatrixRow<local_ordinal_type, scalar_type>(mesh.num_local_cells(), 64), {}};
    workspace.rows.reserve(mesh.num_owned_cells());

    TransportAssemblyGeometry<MeshType> local_assembly_geometry;
    const auto& assembly_geometry = select_transport_assembly_geometry(mesh, local_assembly_geometry, geometry_cache);
    const StoredMomentumRowBoundary<Pack, MeshType, decltype(boundary_viscosity)> row_boundary{
        locations, boundary_value, boundary_diffusion, boundary_viscosity};
    assemble_stored_momentum_rows(terms, options, ale, source, source_dump.get(), weights, assembly_geometry,
        gradient_stencils, partition_gradients.get(), row_boundary, *rhs, workspace);

    if (correction_field != nullptr && weights.explicit_ > scalar_type{})
    {
        add_stored_variable_explicit_non_orthogonal_correction<Pack>(*correction_field, dynamic_viscosity, *rhs,
            weights.explicit_ / reference_density, boundary_diffusion, boundary_viscosity, gradient_stencils,
            *locations, coefficient_interpolation, assembly_geometry);
    }

    add_stored_deviatoric_transpose_gradient_stress<Pack>(old_velocity, dynamic_viscosity, reference_density, *rhs,
        boundary_diffusion, boundary_viscosity, gradient_stencils, *locations, coefficient_interpolation,
        assembly_geometry, gradient_workspace, std::move(zero_gradient_stress),
        capture_stress ? stress_prefix.c_str() : nullptr);

    const auto& rows = workspace.rows;
    const auto prepared = prepare_stored_transport_matrix<Pack>(mesh, std::move(cached_matrix), 32, rows);
    const auto& matrix = prepared.matrix;
    for (size_t row = 0; row < rows.size(); ++row)
    {
        add_stored_transport_values<Pack>(prepared, static_cast<local_ordinal_type>(row), rows[row]);
    }
    complete_stored_transport_matrix(prepared);
    return {matrix, rhs};
}

} // namespace SimpleFluid::FVM::detail
