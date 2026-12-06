#include "equations/IncompressibleMomentumEquation.hh"

#include "FVM/details/FieldStoredFaceFlux.hh"
#include "equations/EquationValidation.hh"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
IncompressibleMomentumEquation<Pack, MeshType>::IncompressibleMomentumEquation(SP<const mesh_type> mesh)
    : d_mesh(EquationValidation::require_non_null_mesh(std::move(mesh), "IncompressibleMomentumEquation")),
      d_transport_geometry_cache(*d_mesh)
{
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void IncompressibleMomentumEquation<Pack, MeshType>::refresh_geometry()
{
    refresh_geometry({});
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void IncompressibleMomentumEquation<Pack, MeshType>::refresh_geometry(
    typename geometry_cache_type::shared_geometry_type geometry)
{
    d_transport_geometry_cache.refresh(std::move(geometry));
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void IncompressibleMomentumEquation<Pack, MeshType>::validate_transport_inputs(const NormalizedInputs& inputs) const
{
    EquationValidation::require_mesh_match(*d_mesh, inputs.old_velocity, "IncompressibleMomentumEquation");
    EquationValidation::require_mesh_match(*d_mesh, inputs.face_fluxes, "IncompressibleMomentumEquation");
    EquationValidation::require_non_negative(inputs.options.time_step, "time step", "IncompressibleMomentumEquation");
    EquationValidation::require_non_negative(
        inputs.options.kinematic_viscosity, "viscosity", "IncompressibleMomentumEquation");
    EquationValidation::require_non_negative(
        inputs.options.n_non_orthogonal_correctors, "non-orthogonal correctors", "IncompressibleMomentumEquation");
    if (inputs.boundary.value.size() != d_mesh->boundary_batches().size() ||
        inputs.boundary.type.size() != d_mesh->boundary_batches().size() || inputs.boundary.mesh != d_mesh)
    {
        throw std::invalid_argument("IncompressibleMomentumEquation received the wrong boundary-cache size.");
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto IncompressibleMomentumEquation<Pack, MeshType>::close_boundary(const NormalizedInputs& inputs) const
    -> FVM::VelocityTransportBoundary<Pack>
{
    const auto& old_velocity = inputs.old_velocity;
    const auto& boundary = inputs.boundary;
    auto boundary_value = [mesh = d_mesh.get(), &old_velocity, &boundary, values = old_velocity.local_read_view()](
                              int boundary_id, local_ordinal_type boundary_face_id)
    {
        const auto face = static_cast<size_t>(boundary_face_id);
        const auto type = boundary.type.at(boundary_id);
        if (type == BoundaryConditionType::Slip)
        {
            const auto face_lid = mesh->boundary_face_batch(boundary_id).face_lids[face];
            return FVM::detail::stored_slip_face_velocity(old_velocity, face_lid);
        }
        if (type == BoundaryConditionType::Neumann)
        {
            const auto face_lid = mesh->boundary_face_batch(boundary_id).face_lids[face];
            const auto owner = mesh->owner_cell(face_lid);
            return typename velocity_field_type::vec_type{values(owner, 0), values(owner, 1), values(owner, 2)};
        }
        return boundary.value.at(boundary_id)[face];
    };
    auto boundary_diffusion = [&boundary](int boundary_id, size_t)
    {
        const auto type = boundary.type.at(boundary_id);
        return type != BoundaryConditionType::Slip && type != BoundaryConditionType::Neumann;
    };
    return {std::move(boundary_value), std::move(boundary_diffusion)};
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto IncompressibleMomentumEquation<Pack, MeshType>::close_normalized(const NormalizedInputs& inputs) const
    -> ClosedNormalizedStep
{
    validate_transport_inputs(inputs);
    return {{{inputs.old_velocity, inputs.options.time_step}, inputs.face_fluxes, {inputs.options.kinematic_viscosity},
                inputs.acceleration},
        close_boundary(inputs), {{inputs.options.non_orthogonal_treatment, nullptr}}, d_transport_geometry_cache,
        inputs.ale, inputs.options.n_non_orthogonal_correctors};
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto IncompressibleMomentumEquation<Pack, MeshType>::close_physical(const PhysicalInputs& inputs) const
    -> ClosedPhysicalStep
{
    const auto& transport = inputs.transport;
    validate_transport_inputs(transport);
    EquationValidation::require_mesh_match(*d_mesh, inputs.dynamic_viscosity, "IncompressibleMomentumEquation");
    if (inputs.reference_density <= scalar_type{})
    {
        throw std::invalid_argument("IncompressibleMomentumEquation requires positive reference density.");
    }

    auto boundary = close_boundary(transport);
    FVM::BoundaryFaceSelector zero_gradient_stress;
    if (transport.options.velocity_neumann_zero_gradient_stress)
    {
        zero_gradient_stress = [&cache = transport.boundary](int boundary_id, size_t)
        { return cache.type.at(boundary_id) == BoundaryConditionType::Neumann; };
    }
    return {{{transport.old_velocity, transport.options.time_step}, transport.face_fluxes,
                {inputs.dynamic_viscosity, inputs.reference_density}, transport.acceleration},
        {std::move(boundary.value), std::move(boundary.diffusion), inputs.boundary_dynamic_viscosity,
            std::move(zero_gradient_stress)},
        {{transport.options.non_orthogonal_treatment, nullptr}, transport.options.coefficient_interpolation,
            inputs.mode},
        d_transport_geometry_cache, transport.ale, transport.options.n_non_orthogonal_correctors};
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void IncompressibleMomentumEquation<Pack, MeshType>::validate_candidate(const velocity_field_type& candidate) const
{
    const auto values = candidate.owned_read_view();
    int local_invalid = 0;
    for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
    {
        for (size_t component = 0; component < velocity_field_type::num_components; ++component)
        {
            local_invalid |= !std::isfinite(values(static_cast<local_ordinal_type>(owned), component));
        }
    }
    int invalid = 0;
    Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_invalid, &invalid);
    if (invalid)
    {
        throw std::runtime_error(
            "IncompressibleMomentumEquation velocity transport solve produced a non-finite value.");
    }
}

} // namespace SimpleFluid
