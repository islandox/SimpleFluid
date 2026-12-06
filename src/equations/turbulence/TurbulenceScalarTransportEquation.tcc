/**
 * @file TurbulenceScalarTransportEquation.tcc
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Template implementation of positive turbulence scalar transport.
 * @version 0.1
 * @date 2026-07-21
 *
 * @copyright Copyright (c) 2026
 *
 */

#include "TurbulenceScalarTransportEquation.hh"

#include "FVM/details/OperatorDetails.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/EquationValidation.hh"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace SimpleFluid
{

/**
 * @brief Construct a positive scalar transport equation on a mesh.
 * @tparam Pack Tpetra type pack used by the equation.
 * @param mesh Computational mesh.
 * @param boundary_conditions Configured scalar boundary conditions.
 * @throws std::invalid_argument if @p mesh is null.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
TurbulenceScalarTransportEquation<Pack, MeshType>::TurbulenceScalarTransportEquation(
    SP<const mesh_type> mesh, BoundaryConditionMap boundary_conditions)
    : d_mesh(EquationValidation::require_non_null_mesh(std::move(mesh),
                                                       "TurbulenceScalarTransportEquation")),
      d_boundary_conditions(std::move(boundary_conditions)),
      d_unit_weight(d_mesh, scalar_type{1}, "turbulence_scalar_unit_weight")
{
}

template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceScalarTransportEquation<Pack, MeshType>::close(
    const TransportInput& input, const field_type* destination) const -> ClosedStep
{
    const auto& old_state = input.old_state;
    const auto& face_fluxes = input.face_fluxes;
    const auto& explicit_source = input.explicit_source;
    const auto& implicit_sink = input.implicit_sink;
    const auto positive_floor = input.positive_floor;
    const auto* boundary_overrides = input.boundary_overrides;
    constexpr const char* class_name = "TurbulenceScalarTransportEquation";
    /** @brief Validated boundary condition prepared for transport assembly. */
    struct PreparedBoundaryData
    {
        BoundaryCondition condition{};
        scalar_type value{};
        bool active = false;
    };

    struct PreparedData
    {
        std::vector<scalar_type> source_values;
        std::vector<scalar_type> sink_values;
        std::vector<std::optional<scalar_type>> fixed_cell_values;
        std::vector<PreparedBoundaryData> boundaries;
    };

    std::shared_ptr<PreparedData> data;
    const auto old_state_values = old_state.local_read_view();
    const auto diffusivity_values = input.effective_diffusivity.local_read_view();
    const auto face_flux_values = face_fluxes.owned_read_view();
    collective_detail::collective_local_validation(
        *d_mesh, "Turbulence scalar transport input validation",
        [&]
        {
            EquationValidation::require_mesh_match(*d_mesh, old_state, class_name);
            EquationValidation::require_mesh_match(*d_mesh, face_fluxes, class_name);
            EquationValidation::require_mesh_match(*d_mesh, input.effective_diffusivity, class_name);
            if (destination != nullptr)
            {
                EquationValidation::require_mesh_match(*d_mesh, *destination, class_name);
            }

            if (!std::isfinite(input.time_step) || input.time_step <= scalar_type{})
            {
                throw std::invalid_argument("TurbulenceScalarTransportEquation requires a positive "
                                            "finite time step.");
            }
            if (!std::isfinite(positive_floor) || positive_floor <= scalar_type{})
            {
                throw std::invalid_argument("TurbulenceScalarTransportEquation requires a positive "
                                            "finite scalar floor.");
            }
            if (!explicit_source || !implicit_sink)
            {
                throw std::invalid_argument(
                    "TurbulenceScalarTransportEquation requires explicit-source "
                    "and implicit-sink providers.");
            }

            for (const auto& [name, condition] : d_boundary_conditions)
            {
                if (!std::isfinite(condition.value) || !std::isfinite(condition.robin_coefficient))
                {
                    throw std::invalid_argument("Turbulence scalar boundary '" + name +
                                                "' contains non-finite data.");
                }
                if (condition.type != BoundaryConditionType::Dirichlet &&
                    condition.type != BoundaryConditionType::Neumann)
                {
                    throw std::invalid_argument("Turbulence scalar boundary '" + name +
                                                "' must be Dirichlet or Neumann.");
                }
            }

            for (const auto face_lid : face_fluxes.owned_face_ids())
            {
                if (!std::isfinite(
                        face_flux_values(
                            face_fluxes.owned_row(face_lid), 0)))
                {
                    throw std::invalid_argument("TurbulenceScalarTransportEquation requires finite "
                                                "face fluxes.");
                }
            }

            for (size_t local = 0; local < d_mesh->num_local_cells(); ++local)
            {
                const auto cell_lid = static_cast<local_ordinal_type>(local);
                const auto old_value = old_state_values(cell_lid, 0);
                if (!std::isfinite(old_value) || old_value < positive_floor)
                {
                    throw std::invalid_argument(
                        "TurbulenceScalarTransportEquation requires accepted "
                        "state values at or above the positive floor.");
                }
                const auto diffusivity =
                    diffusivity_values(cell_lid, 0);
                if (!std::isfinite(diffusivity) || diffusivity < scalar_type{})
                {
                    throw std::invalid_argument("TurbulenceScalarTransportEquation requires finite "
                                                "non-negative diffusivity.");
                }
            }

            data = std::make_shared<PreparedData>();
            const auto owned_cells = d_mesh->num_owned_cells();
            data->source_values.resize(owned_cells);
            data->sink_values.resize(owned_cells);
            data->fixed_cell_values.resize(owned_cells);
            data->boundaries.resize(d_mesh->num_faces());

            for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
            {
                const auto cell_lid = static_cast<local_ordinal_type>(owned);
                const auto source = explicit_source(cell_lid);
                const auto sink = implicit_sink(cell_lid);
                if (!std::isfinite(source) || source < scalar_type{})
                {
                    throw std::invalid_argument(
                        "TurbulenceScalarTransportEquation requires a finite "
                        "non-negative explicit source.");
                }
                if (!std::isfinite(sink) || sink < scalar_type{})
                {
                    throw std::invalid_argument(
                        "TurbulenceScalarTransportEquation requires a finite "
                        "non-negative implicit sink.");
                }
                data->source_values[owned] = source;
                data->sink_values[owned] = sink;

                if (boundary_overrides != nullptr &&
                    boundary_overrides->fixed_cell_value)
                {
                    auto fixed_value =
                        boundary_overrides->fixed_cell_value(cell_lid);
                    if (fixed_value.has_value() &&
                        (!std::isfinite(*fixed_value) ||
                         *fixed_value < positive_floor))
                    {
                        throw std::invalid_argument(
                            "TurbulenceScalarTransportEquation fixed-cell "
                            "values must be finite and at or above the "
                            "positive floor.");
                    }
                    data->fixed_cell_values[owned] = fixed_value;
                }
            }

            for (const auto& [batch_id, batch] :
                 d_mesh->boundary_batches())
            {
                const auto& name =
                    d_mesh->boundary_batch_name(batch_id);
                const auto configured = d_boundary_conditions.find(name);
                const auto configured_condition =
                    configured == d_boundary_conditions.end()
                        ? BoundaryCondition{}
                        : configured->second;

                for (size_t in_batch_id = 0;
                     in_batch_id < batch.face_lids.size();
                     ++in_batch_id)
                {
                    const auto face_lid = batch.face_lids[in_batch_id];
                    if (!d_mesh->is_boundary_face(face_lid))
                    {
                        continue;
                    }

                    auto condition = configured_condition;
                    bool condition_overridden = false;
                    if (boundary_overrides != nullptr &&
                        boundary_overrides->boundary_condition)
                    {
                        auto override_condition =
                            boundary_overrides->boundary_condition(
                                batch_id, in_batch_id);
                        if (override_condition.has_value())
                        {
                            condition = *override_condition;
                            condition_overridden = true;
                        }
                    }
                    if (!std::isfinite(condition.value) ||
                        !std::isfinite(condition.robin_coefficient))
                    {
                        throw std::invalid_argument(
                            "Turbulence scalar boundary '" + name +
                            "' contains non-finite dynamic data.");
                    }
                    if (condition.type !=
                            BoundaryConditionType::Dirichlet &&
                        condition.type != BoundaryConditionType::Neumann)
                    {
                        throw std::invalid_argument(
                            "Turbulence scalar boundary '" + name +
                            "' must be Dirichlet or Neumann.");
                    }

                    std::optional<scalar_type> override_value;
                    if (boundary_overrides != nullptr &&
                        boundary_overrides->boundary_value)
                    {
                        override_value =
                            boundary_overrides->boundary_value(
                                batch_id, in_batch_id);
                    }

                    scalar_type value{};
                    if (override_value.has_value())
                    {
                        value = *override_value;
                    }
                    else if (condition.type ==
                             BoundaryConditionType::Dirichlet)
                    {
                        value = condition.value;
                    }
                    else
                    {
                        const auto owner =
                            d_mesh->owner_cell(face_lid);
                        value = old_state_values(owner, 0) +
                                condition.value * static_cast<scalar_type>(
                                    FVM::detail::boundary_normal_distance(
                                        *d_mesh, face_lid, owner));
                    }
                    if (!std::isfinite(value))
                    {
                        throw std::invalid_argument(
                            "Turbulence scalar boundary '" + name +
                            "' produced a non-finite face value.");
                    }
                    if (condition.type ==
                            BoundaryConditionType::Dirichlet &&
                        value < positive_floor)
                    {
                        const bool zero_override_allowed =
                            value == scalar_type{} &&
                            boundary_overrides != nullptr &&
                            boundary_overrides->allow_zero_dirichlet &&
                            (condition_overridden ||
                             override_value.has_value());
                        if (!zero_override_allowed)
                        {
                            throw std::invalid_argument(
                                "Turbulence scalar Dirichlet boundary '" +
                                name +
                                "' lies below the positive floor.");
                        }
                    }

                    auto& prepared = data->boundaries.at(
                        static_cast<size_t>(face_lid));
                    prepared.condition = condition;
                    prepared.value = value;
                    prepared.active = true;
                }
            }
        });

    int local_all_diffusivities_positive = 1;
    for (size_t local = 0; local < d_mesh->num_local_cells(); ++local)
    {
        const auto cell_lid = static_cast<local_ordinal_type>(local);
        local_all_diffusivities_positive = local_all_diffusivities_positive &&
                                     diffusivity_values(cell_lid, 0) >
                                         scalar_type{};
    }

    int all_diffusivities_positive = 0;
    Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MIN,
        1, &local_all_diffusivities_positive, &all_diffusivities_positive);
    const auto boundary_face = [mesh = d_mesh](int batch_id, size_t in_batch_id)
    {
        return static_cast<size_t>(mesh->boundary_batches().at(batch_id).face_lids.at(in_batch_id));
    };
    const auto* correction_field = input.treatment == FVM::NonOrthogonalTreatment::Implicit ? nullptr : &old_state;
    return {
        .terms = {
            .history = {old_state, input.time_step},
            .face_fluxes = face_fluxes,
            .coefficients = {d_unit_weight, d_unit_weight, input.effective_diffusivity},
            .sources = {
                .source = [data](local_ordinal_type cell_lid)
                {
                    return data->source_values[static_cast<size_t>(cell_lid)];
                },
                .implicit_sink = [data](local_ordinal_type cell_lid)
                {
                    return data->sink_values[static_cast<size_t>(cell_lid)];
                }},
            .constraints = {
                .fixed_cell_value = [data](local_ordinal_type cell_lid)
                {
                    return data->fixed_cell_values.at(static_cast<size_t>(cell_lid));
                }}},
        .boundary = {
            .condition = [data, boundary_face](int batch_id, size_t in_batch_id)
            {
                const auto& prepared = data->boundaries.at(boundary_face(batch_id, in_batch_id));
                return prepared.active ? prepared.condition : BoundaryCondition{};
            },
            .value = [data, boundary_face](int batch_id, size_t in_batch_id)
            {
                return data->boundaries.at(boundary_face(batch_id, in_batch_id)).value;
            },
            .coefficients = boundary_overrides != nullptr ? boundary_overrides->boundary_diffusivity : nullptr},
        .options = {
            .discretization = {.mode = input.mode},
            .correction = {input.treatment, correction_field},
            .coefficient_interpolation = input.coefficient_interpolation},
        .all_diffusivities_positive = all_diffusivities_positive != 0};
}

template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
PositivityClippingStatistics TurbulenceScalarTransportEquation<Pack, MeshType>::validate_and_floor(
    field_type& candidate, bool converged, scalar_type positive_floor,
    std::span<const typename mesh_type::scalar_type> volumes) const
{
    PositivityClippingStatistics clipping;
    auto candidate_values = candidate.owned_write_view();
    collective_detail::collective_local_validation(
        *d_mesh, "Turbulence scalar transport candidate validation",
        [&]
        {
            if (!converged)
            {
                throw std::runtime_error("Turbulence scalar transport solve did not converge.");
            }
            for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
            {
                const auto cell_lid = static_cast<local_ordinal_type>(owned);
                const auto value = candidate_values(cell_lid, 0);
                if (!std::isfinite(value))
                {
                    throw std::runtime_error("Turbulence scalar transport produced a non-finite value.");
                }
                if (value < positive_floor)
                {
                    const auto correction = positive_floor - value;
                    ++clipping.count;
                    clipping.max_correction = std::max(clipping.max_correction, static_cast<real_t>(correction));
                    clipping.volume_integral += correction * volumes[owned];
                    candidate_values(cell_lid, 0) = positive_floor;
                }
            }
        });
    return clipping;
}

template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
PositivityClippingStatistics TurbulenceScalarTransportEquation<Pack, MeshType>::clipping_statistics() const
{
    real_t local[] = {static_cast<real_t>(d_clipping.count), d_clipping.volume_integral};
    real_t global[2]{};
    const auto comm = d_mesh->owned_cell_map()->getComm();
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_SUM, 2, local, global);
    real_t maximum{};
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &d_clipping.max_correction, &maximum);
    return {static_cast<std::size_t>(global[0]), maximum, global[1]};
}

} // namespace SimpleFluid
