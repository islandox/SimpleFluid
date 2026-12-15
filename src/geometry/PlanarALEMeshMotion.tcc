/**
 * @file PlanarALEMeshMotion.tcc
 * @brief Template implementation of planar fixed-topology mesh motion.
 */

#pragma once

#include "geometry/GeometryExecutionGuard.hh"
#include "geometry/MeshUtils.hh"
#include "geometry/PlanarALEMeshMotion.hh"
#include "parallel/CollectiveAgreement.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <limits>
#include <new>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

namespace SimpleFluid
{
template<class Mesh>
void Meshes::PlanarALEGeometryAccess::swap_axis_update(Mesh& mesh, size_t axis, AxisUpdate& update) noexcept
{
    if constexpr (std::same_as<Mesh, OrthogonalCartesian3D>)
    {
        mesh.d_cell_edges[axis].swap(update.edges);
        mesh.d_cell_centroids[axis].swap(update.midpoints);
        mesh.d_cell_widths[axis].swap(update.widths);
        mesh.d_geometry_state.advance_epoch();
    }
    else if constexpr (std::same_as<Mesh, OrthogonalCylindrial3D>)
    {
        mesh.d_cell_edges[Mesh::AXIAL].swap(update.edges);
        mesh.d_cell_midpoints[Mesh::AXIAL].swap(update.midpoints);
        mesh.d_cell_widths[Mesh::AXIAL].swap(update.widths);
        mesh.d_face_area_magnitudes[Mesh::R_FACE][Mesh::AXIAL].swap(update.cylindrical_side_widths[0]);
        mesh.d_face_area_magnitudes[Mesh::THETA_FACE][Mesh::AXIAL].swap(update.cylindrical_side_widths[1]);
        mesh.d_geometry_state.advance_epoch();
    }
    else if constexpr (std::same_as<Mesh, SemiStructuredXY_Z>)
    {
        mesh.d_z_edges.swap(update.edges);
        mesh.d_z_midpoints.swap(update.midpoints);
        mesh.d_z_widths.swap(update.widths);
        mesh.d_geometry_state.advance_epoch();
    }
    else if constexpr (std::same_as<Mesh, MultiRegionMesh>)
    {
        mesh.d_axial_edges.swap(update.edges);
        mesh.d_geometry_state.advance_epoch();
    }
}

namespace planar_ale_detail
{

template<class Comm, class Value> bool collectively_equal(const Comm& communicator, const Value& value)
{
    Value minimum{};
    Value maximum{};
    Teuchos::reduceAll(communicator, Teuchos::REDUCE_MIN, 1, &value, &minimum);
    Teuchos::reduceAll(communicator, Teuchos::REDUCE_MAX, 1, &value, &maximum);
    return minimum == maximum;
}

template<class Comm> bool collectively_equal_values(const Comm& communicator, const std::vector<real_t>& values)
{
    if (values.empty())
    {
        return true;
    }
    std::vector<real_t> minimum(values.size());
    std::vector<real_t> maximum(values.size());
    Teuchos::reduceAll(
        communicator, Teuchos::REDUCE_MIN, static_cast<int>(values.size()), values.data(), minimum.data());
    Teuchos::reduceAll(
        communicator, Teuchos::REDUCE_MAX, static_cast<int>(values.size()), values.data(), maximum.data());
    return minimum == maximum;
}

inline bool finite_non_negative(real_t value) noexcept
{
    return std::isfinite(value) && value >= 0.0;
}

template<class Comm, class Work> void validate_local_restart(const Comm& comm, const char* context, Work&& work)
{
    detail::collective_stage(comm, detail::collective_peer_error(context), [&] { std::forward<Work>(work)(); });
}

} // namespace planar_ale_detail

template<TpetraTypePack Pack>
PlanarALEMeshMotion<Pack>::PlanarALEMeshMotion(SP<mesh_type> mesh, PlanarALEMeshMotionOptions options)
    : d_mesh(std::move(mesh)), d_options(std::move(options))
{
    if (!d_mesh)
    {
        throw std::invalid_argument("PlanarALEMeshMotion requires a non-null mutable MeshHandle.");
    }

    d_family = detect_family();
    d_reference_geometry_edges = geometry_edge_coordinates();
    const auto axis = static_cast<int>(d_options.axis);
    const auto axis_is_valid = axis >= static_cast<int>(Dimension::X) && axis <= static_cast<int>(Dimension::Z);
    const auto family_axis_is_valid =
        d_family == Family::Cartesian || ((d_family == Family::Cylindrical || d_family == Family::SemiStructured ||
                                              d_family == Family::CompositeAffine) &&
                                             d_options.axis == Dimension::Z);
    if (d_family != Family::Unsupported && axis_is_valid && family_axis_is_valid)
    {
        d_reference_axis_edges = current_axis_edges();
    }
    validate_collective_construction();

    switch (d_family)
    {
        case Family::Cartesian:
            d_family_name = "OrthogonalCartesian3D";
            break;
        case Family::Cylindrical:
            d_family_name = "OrthogonalCylindrial3D";
            break;
        case Family::SemiStructured:
            d_family_name = "SemiStructuredXY_Z";
            break;
        case Family::CompositeAffine:
            d_family_name = "MultiRegionMesh";
            break;
        case Family::Unsupported:
            throw std::logic_error("Planar ALE construction reached an unsupported mesh family.");
    }

    d_reference_surface_elevation = d_reference_axis_edges.back();
    d_accepted_surface_elevation = d_reference_surface_elevation;
    const auto deformation_start = d_options.deformation_start_elevation.value_or(d_reference_axis_edges.front());
    d_deformation_weights.reserve(d_reference_axis_edges.size());
    for (const auto coordinate : d_reference_axis_edges)
    {
        const auto weight = coordinate <= deformation_start ? real_t{}
                                                            : (coordinate - deformation_start) /
                                                                  (d_reference_surface_elevation - deformation_start);
        d_deformation_weights.push_back(std::clamp(weight, 0.0, 1.0));
    }

    d_expected_geometry_epoch = d_mesh->geometry_epoch();
    d_accepted_quality = evaluate_mesh_quality(*d_mesh);
    const MeshQualityGate gate(d_options.quality_limits);
    const auto assessment = gate.assess(d_accepted_quality);
    if (!assessment.accepted())
    {
        throw std::invalid_argument("PlanarALEMeshMotion initial " + assessment.report(d_accepted_quality));
    }
    reset_stationary_state();
    claim_geometry_motion();
    d_geometry_motion_claimed = true;
}

template<TpetraTypePack Pack> PlanarALEMeshMotion<Pack>::~PlanarALEMeshMotion()
{
    try
    {
        if (d_trial_active && geometry_motion_owned() && d_mesh->geometry_epoch() == d_expected_geometry_epoch &&
            geometry_edges_match(d_trial_geometry_edges))
        {
            rollback_impl();
        }
    }
    catch (...)
    {
    }
    release_geometry_motion();
}

template<TpetraTypePack Pack> auto PlanarALEMeshMotion<Pack>::detect_family() const noexcept -> Family
{
    return d_mesh->visit(
        []<class Mesh>(const Mesh&) noexcept
        {
            using mesh_type = std::remove_cvref_t<Mesh>;
            if constexpr (std::same_as<mesh_type, typename PlanarALEMeshMotion::mesh_type::Cartesian>)
            {
                return Family::Cartesian;
            }
            else if constexpr (std::same_as<mesh_type, typename PlanarALEMeshMotion::mesh_type::Cylindrical>)
            {
                return Family::Cylindrical;
            }
            else if constexpr (std::same_as<mesh_type, typename PlanarALEMeshMotion::mesh_type::SemiStructured>)
            {
                return Family::SemiStructured;
            }
            else if constexpr (std::same_as<mesh_type, typename PlanarALEMeshMotion::mesh_type::MultiRegion>)
                return Family::CompositeAffine;
            else
            {
                return Family::Unsupported;
            }
        });
}

template<TpetraTypePack Pack> ArrReal PlanarALEMeshMotion<Pack>::current_axis_edges() const
{
    return d_mesh->visit(
        [this]<class Mesh>(const Mesh& mesh) -> ArrReal
        {
            using concrete_type = std::remove_cvref_t<Mesh>;
            if constexpr (std::same_as<concrete_type, typename mesh_type::Cartesian>)
            {
                const auto axis = static_cast<int>(d_options.axis);
                if (axis < static_cast<int>(Dimension::X) || axis > static_cast<int>(Dimension::Z))
                {
                    throw std::invalid_argument("PlanarALEMeshMotion Cartesian axis is invalid.");
                }
                return mesh.cell_edges()[static_cast<size_t>(axis)];
            }
            else if constexpr (std::same_as<concrete_type, typename mesh_type::Cylindrical>)
            {
                return mesh.cell_edges()[concrete_type::AXIAL];
            }
            else if constexpr (std::same_as<concrete_type, typename mesh_type::SemiStructured>)
            {
                return mesh.z_edges();
            }
            else if constexpr (std::same_as<concrete_type, typename mesh_type::MultiRegion>)
                return mesh.axial_edges();
            else
            {
                throw std::invalid_argument("PlanarALEMeshMotion does not support this mesh family.");
            }
        });
}

template<TpetraTypePack Pack> std::array<ArrReal, 3> PlanarALEMeshMotion<Pack>::geometry_edge_coordinates() const
{
    return d_mesh->visit(
        []<class Mesh>(const Mesh& mesh) -> std::array<ArrReal, 3>
        {
            using concrete_type = std::remove_cvref_t<Mesh>;
            if constexpr (std::same_as<concrete_type, typename mesh_type::Cartesian> ||
                          std::same_as<concrete_type, typename mesh_type::Cylindrical>)
            {
                return mesh.cell_edges();
            }
            else if constexpr (std::same_as<concrete_type, typename mesh_type::SemiStructured>)
            {
                std::array<ArrReal, 3> result;
                result[static_cast<size_t>(Dimension::Z)] = mesh.z_edges();
                return result;
            }
            else if constexpr (std::same_as<concrete_type, typename mesh_type::MultiRegion>)
            {
                std::array<ArrReal, 3> result;
                result[2] = mesh.axial_edges();
                return result;
            }
            else
            {
                return {};
            }
        });
}

template<TpetraTypePack Pack> bool PlanarALEMeshMotion<Pack>::geometry_motion_available() const noexcept
{
    return d_mesh->visit(
        []<class Mesh>(const Mesh& mesh) noexcept
        {
            using concrete_type = std::remove_cvref_t<Mesh>;
            if constexpr (std::same_as<concrete_type, typename mesh_type::Cartesian> ||
                          std::same_as<concrete_type, typename mesh_type::Cylindrical> ||
                          std::same_as<concrete_type, typename mesh_type::SemiStructured> ||
                          std::same_as<concrete_type, typename mesh_type::MultiRegion>)
            {
                return Meshes::PlanarALEGeometryAccess::motion_available(mesh);
            }
            else
            {
                return false;
            }
        });
}

template<TpetraTypePack Pack>
bool PlanarALEMeshMotion<Pack>::geometry_edges_match(const std::array<ArrReal, 3>& expected) const noexcept
{
    return d_mesh->visit(
        [&]<class Mesh>(const Mesh& mesh)
        {
            if constexpr (std::same_as<Mesh, typename mesh_type::Cartesian> ||
                          std::same_as<Mesh, typename mesh_type::Cylindrical>)
                return mesh.cell_edges() == expected;
            else if constexpr (std::same_as<Mesh, typename mesh_type::SemiStructured>)
                return mesh.z_edges() == expected[2];
            else if constexpr (std::same_as<Mesh, typename mesh_type::MultiRegion>)
                return mesh.axial_edges() == expected[2];
            else
                return false;
        });
}

template<TpetraTypePack Pack> bool PlanarALEMeshMotion<Pack>::geometry_motion_owned() const noexcept
{
    return d_mesh->visit(
        [this]<class Mesh>(const Mesh& mesh) noexcept
        {
            using concrete_type = std::remove_cvref_t<Mesh>;
            if constexpr (std::same_as<concrete_type, typename mesh_type::Cartesian> ||
                          std::same_as<concrete_type, typename mesh_type::Cylindrical> ||
                          std::same_as<concrete_type, typename mesh_type::SemiStructured> ||
                          std::same_as<concrete_type, typename mesh_type::MultiRegion>)
            {
                return Meshes::PlanarALEGeometryAccess::motion_owned_by(mesh, this);
            }
            else
            {
                return false;
            }
        });
}

template<TpetraTypePack Pack> void PlanarALEMeshMotion<Pack>::claim_geometry_motion()
{
    d_mesh->visit_mutable(
        [this]<class Mesh>(Mesh& mesh)
        {
            using concrete_type = std::remove_cvref_t<Mesh>;
            if constexpr (std::same_as<concrete_type, typename mesh_type::Cartesian> ||
                          std::same_as<concrete_type, typename mesh_type::Cylindrical> ||
                          std::same_as<concrete_type, typename mesh_type::SemiStructured> ||
                          std::same_as<concrete_type, typename mesh_type::MultiRegion>)
            {
                Meshes::PlanarALEGeometryAccess::claim_motion(mesh, this);
            }
            else
            {
                throw std::logic_error("Planar ALE cannot claim unsupported geometry.");
            }
        });
}

template<TpetraTypePack Pack> void PlanarALEMeshMotion<Pack>::release_geometry_motion() noexcept
{
    if (!d_geometry_motion_claimed)
    {
        return;
    }
    try
    {
        d_mesh->visit_mutable(
            [this]<class Mesh>(Mesh& mesh)
            {
                using concrete_type = std::remove_cvref_t<Mesh>;
                if constexpr (std::same_as<concrete_type, typename mesh_type::Cartesian> ||
                              std::same_as<concrete_type, typename mesh_type::Cylindrical> ||
                              std::same_as<concrete_type, typename mesh_type::SemiStructured> ||
                              std::same_as<concrete_type, typename mesh_type::MultiRegion>)
                {
                    Meshes::PlanarALEGeometryAccess::release_motion(mesh, this);
                }
            });
    }
    catch (...)
    {
    }
    d_geometry_motion_claimed = false;
}

template<TpetraTypePack Pack> void PlanarALEMeshMotion<Pack>::replace_axis_edges(ArrReal edges)
{
    d_mesh->visit_mutable(
        [this, &edges]<class Mesh>(Mesh& mesh)
        {
            using concrete_type = std::remove_cvref_t<Mesh>;
            if constexpr (std::same_as<concrete_type, typename mesh_type::Cartesian>)
            {
                Meshes::PlanarALEGeometryAccess::require_motion_owner(mesh, this);
                Meshes::PlanarALEGeometryAccess::replace_axis_edges(
                    mesh, static_cast<size_t>(d_options.axis), std::move(edges));
            }
            else if constexpr (std::same_as<concrete_type, typename mesh_type::Cylindrical> ||
                               std::same_as<concrete_type, typename mesh_type::SemiStructured> ||
                               std::same_as<concrete_type, typename mesh_type::MultiRegion>)
            {
                Meshes::PlanarALEGeometryAccess::require_motion_owner(mesh, this);
                Meshes::PlanarALEGeometryAccess::replace_axial_edges(mesh, std::move(edges));
            }
            else
            {
                throw std::invalid_argument("PlanarALEMeshMotion supports only Cartesian, cylindrical, "
                                            "semi-structured extrusions, and composite axial affine geometry.");
            }
        });
}

template<TpetraTypePack Pack> ArrReal PlanarALEMeshMotion<Pack>::candidate_axis_edges(real_t surface_elevation) const
{
    ArrReal result(d_reference_axis_edges.size());
    const auto displacement = surface_elevation - d_reference_surface_elevation;
    for (size_t edge = 0; edge < result.size(); ++edge)
    {
        result[edge] = d_reference_axis_edges[edge] + d_deformation_weights[edge] * displacement;
    }
    return result;
}

template<TpetraTypePack Pack>
std::array<ArrReal, 3> PlanarALEMeshMotion<Pack>::candidate_geometry_edges(real_t surface_elevation) const
{
    auto result = d_reference_geometry_edges;
    const auto moved_axis =
        d_family == Family::Cartesian ? static_cast<size_t>(d_options.axis) : static_cast<size_t>(Dimension::Z);
    result[moved_axis] = candidate_axis_edges(surface_elevation);
    return result;
}

template<TpetraTypePack Pack> std::vector<real_t> PlanarALEMeshMotion<Pack>::capture_cell_volumes() const
{
    const auto execution = acquire_mesh_execution(*d_mesh);
    std::vector<real_t> result(d_mesh->num_local_cells());
    for (size_t local = 0; local < result.size(); ++local)
    {
        result[local] = d_mesh->cell_volume(static_cast<local_ordinal_type>(local));
    }
    return result;
}

template<TpetraTypePack Pack>
std::vector<typename PlanarALEMeshMotion<Pack>::mesh_type::Vec3>
PlanarALEMeshMotion<Pack>::capture_face_centroids() const
{
    const auto execution = acquire_mesh_execution(*d_mesh);
    std::vector<typename mesh_type::Vec3> result(d_mesh->num_faces());
    for (size_t local = 0; local < result.size(); ++local)
    {
        result[local] = d_mesh->face_centroid(static_cast<local_ordinal_type>(local));
    }
    return result;
}

template<TpetraTypePack Pack> void PlanarALEMeshMotion<Pack>::validate_collective_construction()
{
    const auto communicator = d_mesh->owned_cell_map()->getComm();
    int local_valid = 1;
    const auto axis = static_cast<int>(d_options.axis);
    local_valid = local_valid && d_mesh->has_mutable_geometry() && geometry_motion_available() &&
                  d_family != Family::Unsupported && axis >= static_cast<int>(Dimension::X) &&
                  axis <= static_cast<int>(Dimension::Z) &&
                  (d_family == Family::Cartesian || d_options.axis == Dimension::Z) &&
                  d_reference_axis_edges.size() >= 2 &&
                  d_reference_axis_edges.size() <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
                  planar_ale_detail::finite_non_negative(d_options.gcl_absolute_tolerance) &&
                  planar_ale_detail::finite_non_negative(d_options.gcl_relative_tolerance);

    std::array<int, 3> geometry_edge_counts{};
    for (size_t axis_index = 0; axis_index < d_reference_geometry_edges.size(); ++axis_index)
    {
        const auto count = d_reference_geometry_edges[axis_index].size();
        if (count > static_cast<size_t>(std::numeric_limits<int>::max()))
        {
            local_valid = 0;
            geometry_edge_counts[axis_index] = -1;
        }
        else
        {
            geometry_edge_counts[axis_index] = static_cast<int>(count);
        }
    }

    for (size_t edge = 0; edge < d_reference_axis_edges.size(); ++edge)
    {
        local_valid = local_valid && std::isfinite(d_reference_axis_edges[edge]) &&
                      (edge == 0 || d_reference_axis_edges[edge] > d_reference_axis_edges[edge - 1]);
    }

    const auto reference_bottom = d_reference_axis_edges.empty() ? real_t{} : d_reference_axis_edges.front();
    const auto reference_top = d_reference_axis_edges.empty() ? real_t{} : d_reference_axis_edges.back();
    if (d_family == Family::CompositeAffine && d_options.deformation_start_elevation &&
        *d_options.deformation_start_elevation != reference_bottom)
        local_valid = 0;
    const auto deformation_start = d_options.deformation_start_elevation.value_or(reference_bottom);
    local_valid = local_valid && std::isfinite(deformation_start) && deformation_start >= reference_bottom &&
                  deformation_start < reference_top;
    if (d_options.maximum_level_change)
    {
        local_valid =
            local_valid && std::isfinite(*d_options.maximum_level_change) && *d_options.maximum_level_change > 0.0;
    }

    try
    {
        static_cast<void>(MeshQualityGate(d_options.quality_limits));
        d_authority = std::make_shared<const AuthorityIdentity>();
    }
    catch (const std::invalid_argument&)
    {
        local_valid = 0;
    }
    catch (const std::bad_alloc&)
    {
        local_valid = 0;
    }

    int any_invalid = 0;
    const int local_invalid = local_valid == 0 ? 1 : 0;
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &local_invalid, &any_invalid);

    const std::array<int, 8> integer_state{{static_cast<int>(d_family), axis, d_mesh->has_mutable_geometry() ? 1 : 0,
        d_options.deformation_start_elevation ? 1 : 0, d_options.maximum_level_change ? 1 : 0,
        d_options.quality_limits.maximum_growth_ratio ? 1 : 0,
        d_options.quality_limits.maximum_non_orthogonality_degrees ? 1 : 0,
        d_options.quality_limits.maximum_skewness ? 1 : 0}};
    std::array<int, integer_state.size()> minimum_integer_state{};
    std::array<int, integer_state.size()> maximum_integer_state{};
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, static_cast<int>(integer_state.size()), integer_state.data(),
        minimum_integer_state.data());
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, static_cast<int>(integer_state.size()), integer_state.data(),
        maximum_integer_state.data());

    const std::array<int, 1> extra_presence{{d_options.quality_limits.maximum_aspect_ratio ? 1 : 0}};
    std::array<int, 1> minimum_extra_presence{};
    std::array<int, 1> maximum_extra_presence{};
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, 1, extra_presence.data(), minimum_extra_presence.data());
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, extra_presence.data(), maximum_extra_presence.data());

    const std::vector<real_t> option_values{deformation_start, d_options.maximum_level_change.value_or(0.0),
        d_options.gcl_absolute_tolerance, d_options.gcl_relative_tolerance,
        d_options.quality_limits.maximum_growth_ratio.value_or(0.0),
        d_options.quality_limits.maximum_non_orthogonality_degrees.value_or(0.0),
        d_options.quality_limits.maximum_skewness.value_or(0.0),
        d_options.quality_limits.maximum_aspect_ratio.value_or(0.0)};
    const auto option_values_match = planar_ale_detail::collectively_equal_values(*communicator, option_values);

    std::array<int, 3> minimum_geometry_edge_counts{};
    std::array<int, 3> maximum_geometry_edge_counts{};
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, static_cast<int>(geometry_edge_counts.size()),
        geometry_edge_counts.data(), minimum_geometry_edge_counts.data());
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, static_cast<int>(geometry_edge_counts.size()),
        geometry_edge_counts.data(), maximum_geometry_edge_counts.data());
    const auto geometry_edge_counts_match = minimum_geometry_edge_counts == maximum_geometry_edge_counts;
    bool geometry_edge_values_match = true;
    if (geometry_edge_counts_match)
    {
        for (size_t axis_index = 0; axis_index < d_reference_geometry_edges.size(); ++axis_index)
        {
            if (geometry_edge_counts[axis_index] > 0)
            {
                geometry_edge_values_match =
                    geometry_edge_values_match &&
                    planar_ale_detail::collectively_equal_values(*communicator, d_reference_geometry_edges[axis_index]);
            }
        }
    }

    unsigned long long epoch = 0;
    planar_ale_detail::validate_local_restart(*communicator, "Invalid planar reference geometry on another rank.",
        [&] { epoch = d_mesh->geometry_epoch(); });
    const auto epoch_matches = planar_ale_detail::collectively_equal(*communicator, epoch);

    if (any_invalid != 0)
    {
        throw std::invalid_argument(
            "PlanarALEMeshMotion requires valid options and a mutable "
            "Cartesian mesh, axial cylindrical mesh, or axial "
            "SemiStructuredXY_Z mesh, or a composite axial affine mesh on every rank. "
            "Composite motion requires full-height Z deformation and a fixed axial periodic length.");
    }
    if (minimum_integer_state != maximum_integer_state || minimum_extra_presence != maximum_extra_presence ||
        !option_values_match || !geometry_edge_counts_match || !geometry_edge_values_match || !epoch_matches)
    {
        throw std::invalid_argument("PlanarALEMeshMotion mesh family, reference geometry, options, "
                                    "and geometry epoch must match on every rank.");
    }
}

template<TpetraTypePack Pack>
void PlanarALEMeshMotion<Pack>::validate_collective_trial(
    real_t surface_elevation, real_t time_step, bool enforce_displacement_limit) const
{
    const auto communicator = d_mesh->owned_cell_map()->getComm();
    int execution_held = 0;
    d_mesh->visit(
        [&](const auto& mesh)
        {
            if constexpr (requires { mesh.require_geometry_writable(); })
                try
                {
                    mesh.require_geometry_writable();
                }
                catch (...)
                {
                    execution_held = 1;
                }
        });
    // A stale composite child may invalidate only one rank. Keep all peers on the preflight reductions.
    std::uint64_t current_epoch = 0;
    const auto latest_epoch =
        d_mesh->visit([](const auto& mesh) { return Meshes::PlanarALEGeometryAccess::latest_epoch(mesh); });
    int local_invalid = execution_held || d_trial_active || !geometry_motion_owned() ||
                        !std::isfinite(surface_elevation) ||
                        !std::isfinite(time_step) || time_step <= 0.0 ||
                        latest_epoch > std::numeric_limits<std::uint64_t>::max() - 2;
    if (enforce_displacement_limit && d_options.maximum_level_change &&
        std::abs(surface_elevation - d_accepted_surface_elevation) > *d_options.maximum_level_change)
    {
        local_invalid = 1;
    }
    try
    {
        current_epoch = d_mesh->geometry_epoch();
        local_invalid = local_invalid || current_epoch != d_expected_geometry_epoch;
        const auto proposed_edges = candidate_axis_edges(surface_elevation);
        local_invalid = local_invalid || !geometry_edges_match(candidate_geometry_edges(d_accepted_surface_elevation));
        for (size_t edge = 0; edge < proposed_edges.size(); ++edge)
            if (!std::isfinite(proposed_edges[edge]) || (edge > 0 && proposed_edges[edge] <= proposed_edges[edge - 1]))
                local_invalid = 1;
    }
    catch (...)
    {
        local_invalid = 1;
    }

    const std::array<real_t, 2> local_scalars{surface_elevation, time_step};
    std::array<real_t, 2> minimum_scalars{}, maximum_scalars{};
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, static_cast<int>(local_scalars.size()),
        local_scalars.data(), minimum_scalars.data());
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, static_cast<int>(local_scalars.size()),
        local_scalars.data(), maximum_scalars.data());
    const std::array<unsigned long long, 5> local_ull{static_cast<unsigned long long>(current_epoch),
        static_cast<unsigned long long>(d_trial_active), static_cast<unsigned long long>(local_invalid),
        static_cast<unsigned long long>(enforce_displacement_limit), static_cast<unsigned long long>(latest_epoch)};
    std::array<unsigned long long, 5> minimum_ull{}, maximum_ull{};
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, static_cast<int>(local_ull.size()), local_ull.data(),
        minimum_ull.data());
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, static_cast<int>(local_ull.size()), local_ull.data(),
        maximum_ull.data());
    const bool any_invalid = maximum_ull[2] != 0;
    const bool surface_matches = minimum_scalars[0] == maximum_scalars[0];
    const bool time_step_matches = minimum_scalars[1] == maximum_scalars[1];
    const bool epoch_matches = minimum_ull[0] == maximum_ull[0] && minimum_ull[4] == maximum_ull[4];
    const bool active_matches = minimum_ull[1] == maximum_ull[1];
    const bool mode_matches = minimum_ull[3] == maximum_ull[3];

    if (any_invalid)
    {
        throw std::invalid_argument("PlanarALEMeshMotion trial requires an idle, unchanged geometry, "
                                    "a finite positive time step, a finite non-inverting target, and "
                                    "a displacement within the configured limit on every rank.");
    }
    if (!surface_matches || !time_step_matches || !mode_matches || !epoch_matches || !active_matches)
    {
        throw std::invalid_argument("PlanarALEMeshMotion target, time step, geometry epoch, and "
                                    "transaction state must match on every rank.");
    }
}

template<TpetraTypePack Pack>
void PlanarALEMeshMotion<Pack>::validate_collective_transaction(TransactionAction action) const
{
    const auto communicator = d_mesh->owned_cell_map()->getComm();
    int execution_held = 0;
    d_mesh->visit(
        [&](const auto& mesh)
        {
            if constexpr (requires { mesh.require_geometry_writable(); })
                try
                {
                    mesh.require_geometry_writable();
                }
                catch (...)
                {
                    execution_held = 1;
                }
        });
    std::uint64_t current_epoch = 0;
    int local_invalid = execution_held || !d_trial_active || !geometry_motion_owned();
    try
    {
        current_epoch = d_mesh->geometry_epoch();
        local_invalid = local_invalid || current_epoch != d_expected_geometry_epoch ||
                        !geometry_edges_match(d_trial_geometry_edges);
    }
    catch (...)
    {
        local_invalid = 1;
    }
    const std::array<unsigned long long, 4> local_ull{static_cast<unsigned long long>(d_trial_active ? 1 : 0),
        static_cast<unsigned long long>(current_epoch),
        static_cast<unsigned long long>(static_cast<int>(action)),
        static_cast<unsigned long long>(local_invalid)};
    std::array<unsigned long long, 4> minimum_ull{}, maximum_ull{};
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MIN, static_cast<int>(local_ull.size()), local_ull.data(),
        minimum_ull.data());
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, static_cast<int>(local_ull.size()), local_ull.data(),
        maximum_ull.data());
    const bool active_matches = minimum_ull[0] == maximum_ull[0];
    const bool epoch_matches = minimum_ull[1] == maximum_ull[1];
    const bool action_matches = minimum_ull[2] == maximum_ull[2];
    const bool any_invalid = maximum_ull[3] != 0;
    if (!active_matches || !epoch_matches || !action_matches || any_invalid)
    {
        throw std::logic_error("PlanarALEMeshMotion action, transaction state, geometry, and "
                               "geometry epoch must match an active trial on every rank.");
    }
}

template<TpetraTypePack Pack>
void PlanarALEMeshMotion<Pack>::compute_trial_state(
    const std::vector<typename mesh_type::Vec3>& old_face_centroids, real_t time_step)
{
    int local_invalid = 0;
    real_t local_maximum_absolute_residual = {};
    real_t local_maximum_normalized_residual = {};
    int local_tolerance_failure = 0;
    const auto compute_local_sweep = [&]
    {
        // Validate once for the trial geometry, then release before reductions
        // or any rollback. Nested volume capture reuses this execution view.
        const auto execution = acquire_mesh_execution(*d_mesh);
        d_new_cell_volumes = capture_cell_volumes();
        d_face_mesh_fluxes.assign(d_mesh->num_faces(), 0.0);
        local_invalid = old_face_centroids.size() != d_face_mesh_fluxes.size() ||
                                d_old_cell_volumes.size() != d_new_cell_volumes.size()
                            ? 1
                            : 0;
        for (size_t face = 0; face < d_face_mesh_fluxes.size(); ++face)
        {
            const auto face_lid = static_cast<local_ordinal_type>(face);
            const auto displacement = d_mesh->face_centroid(face_lid) - old_face_centroids[face];
            const auto swept_volume = displacement.dot(d_mesh->face_area_vector(face_lid));
            const auto flux = swept_volume / time_step;
            d_face_mesh_fluxes[face] = flux;
            local_invalid = local_invalid || !std::isfinite(flux);
        }

        for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
        {
            const auto cell_lid = static_cast<local_ordinal_type>(owned);
            real_t mesh_flux_balance = {};
            for (const auto face_lid : d_mesh->faces(cell_lid))
            {
                const auto flux = d_face_mesh_fluxes.at(static_cast<size_t>(face_lid));
                mesh_flux_balance += d_mesh->owner_cell(face_lid) == cell_lid ? flux : -flux;
            }
            const auto volume_rate = (d_new_cell_volumes[owned] - d_old_cell_volumes[owned]) / time_step;
            const auto residual = volume_rate - mesh_flux_balance;
            const auto scale = std::max(std::abs(volume_rate), std::abs(mesh_flux_balance));
            const auto tolerance = d_options.gcl_absolute_tolerance + d_options.gcl_relative_tolerance * scale;
            const auto normalized = scale > 0.0 ? std::abs(residual) / scale : std::abs(residual);
            local_invalid = local_invalid || !std::isfinite(volume_rate) || !std::isfinite(mesh_flux_balance) ||
                            !std::isfinite(residual);
            local_tolerance_failure = local_tolerance_failure || std::abs(residual) > tolerance;
            local_maximum_absolute_residual = std::max(local_maximum_absolute_residual, std::abs(residual));
            local_maximum_normalized_residual = std::max(local_maximum_normalized_residual, normalized);
        }
    };

    const auto communicator = d_mesh->owned_cell_map()->getComm();
    if (d_prepared_update)
        planar_ale_detail::validate_local_restart(*communicator, "Planar trial swept-volume evaluation failed.",
            compute_local_sweep);
    else
        compute_local_sweep();
    const std::array<int, 2> local_flags{local_invalid, local_tolerance_failure};
    std::array<int, 2> global_flags{};
    const std::array<real_t, 2> local_residuals{
        local_maximum_absolute_residual, local_maximum_normalized_residual};
    std::array<real_t, 2> global_residuals{};
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, static_cast<int>(local_flags.size()),
        local_flags.data(), global_flags.data());
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, static_cast<int>(local_residuals.size()),
        local_residuals.data(), global_residuals.data());
    const int any_invalid = global_flags[0];
    const int any_tolerance_failure = global_flags[1];
    const real_t global_maximum_absolute_residual = global_residuals[0];
    const real_t global_maximum_normalized_residual = global_residuals[1];
    if (any_invalid != 0)
    {
        throw std::runtime_error("PlanarALEMeshMotion produced non-finite swept-volume or GCL data.");
    }
    if (any_tolerance_failure != 0)
    {
        std::ostringstream message;
        message << "PlanarALEMeshMotion GCL residual " << global_maximum_absolute_residual
                << " m^3/s exceeds its configured tolerance.";
        throw std::runtime_error(message.str());
    }

    const auto quality = evaluate_mesh_quality(*d_mesh);
    const MeshQualityGate gate(d_options.quality_limits);
    const auto assessment = gate.assess(quality);
    if (!assessment.accepted())
    {
        throw std::runtime_error("PlanarALEMeshMotion trial " + assessment.report(quality));
    }

    d_diagnostics.maximum_absolute_gcl_residual = global_maximum_absolute_residual;
    d_diagnostics.maximum_normalized_gcl_residual = global_maximum_normalized_residual;
    d_diagnostics.mesh_quality = quality;
}

template<TpetraTypePack Pack> void PlanarALEMeshMotion<Pack>::begin_trial(real_t surface_elevation, real_t time_step)
{
    begin_trial_impl(surface_elevation, time_step);
}

template<TpetraTypePack Pack>
void PlanarALEMeshMotion<Pack>::stage_restart_geometry(
    real_t surface_elevation, bool preserve_accepted_epoch, std::optional<CompositeInterval> interval)
{
    validate_collective_trial(surface_elevation, interval ? interval->time_step : real_t{1}, false);
    const auto comm = d_mesh->owned_cell_map()->getComm();
    if (!planar_ale_detail::collectively_equal(*comm, int(interval.has_value())))
        throw std::invalid_argument("Planar restart interval presence differs across ranks.");
    if (interval && !planar_ale_detail::collectively_equal(*comm, interval->old_surface))
        throw std::invalid_argument("Planar restart previous elevations differ across ranks.");
    PreparedUpdate update;
    std::array<ArrReal, 3> trial_edges;
    std::vector<real_t> old_volumes, new_volumes, zero_sweeps;
    decltype(capture_face_centroids()) old_face_centroids;
    planar_ale_detail::validate_local_restart(*comm, "Planar restart storage preparation failed on another rank.",
        [&]
        {
            trial_edges = candidate_geometry_edges(surface_elevation);
            update.axis = prepare_axis_update(trial_edges[static_cast<size_t>(d_options.axis)]);
            update.previous_cell_volumes = capture_cell_volumes();
            old_volumes.resize(d_mesh->num_local_cells());
            new_volumes.resize(d_mesh->num_local_cells());
            zero_sweeps.resize(d_mesh->num_faces());
            if (interval)
            {
                const auto displacement = surface_elevation - interval->old_surface;
                if (d_family != Family::CompositeAffine || !std::isfinite(displacement) ||
                    (d_options.maximum_level_change && std::abs(displacement) > *d_options.maximum_level_change))
                    throw std::invalid_argument("Invalid archived composite displacement.");
                // Affine scaling can round the physical cap away from its target
                // elevation. Recover each represented centroid from the frozen
                // providers, including the two incidences of partition faces.
                const auto& source = std::get<typename mesh_type::MultiRegionPtr>(d_mesh->variant());
                const auto previous = Meshes::PlanarALEGeometryAccess::clone_unleased(
                    *source, candidate_axis_edges(interval->old_surface));
                const auto execution = previous->acquire_execution_view();
                for (size_t c = 0; c < old_volumes.size(); ++c)
                {
                    const auto id = d_mesh->cell_geometry_global_id(static_cast<local_ordinal_type>(c));
                    old_volumes[c] = previous->cell_volume(id);
                    if (!std::isfinite(old_volumes[c]) || old_volumes[c] <= 0.)
                        throw std::invalid_argument("Invalid archived composite cell volume.");
                }
                old_face_centroids.resize(d_mesh->num_faces());
                for (size_t f = 0; f < old_face_centroids.size(); ++f)
                {
                    const auto id = d_mesh->face_geometry_global_id(static_cast<local_ordinal_type>(f));
                    old_face_centroids[f] = previous->face_centroid(id);
                }
            }
        });

    // After this point the coordinate update and its inverse use the same prepared storage.
    d_prepared_update.emplace(std::move(update));
    d_trial_geometry_edges = std::move(trial_edges);
    d_old_cell_volumes = std::move(old_volumes);
    d_new_cell_volumes = std::move(new_volumes);
    d_face_mesh_fluxes = std::move(zero_sweeps);
    swap_prepared_axis_update();
    d_trial_active = true;
    try
    {
        d_diagnostics = {};
        d_diagnostics.new_surface_elevation = surface_elevation;
        d_diagnostics.new_geometry_epoch = d_expected_geometry_epoch;
        d_diagnostics.trial_active = true;
        if (interval)
        {
            // The predecessor has no live epoch on this receiver. Reuse the
            // advancement path for every signed sweep, GCL and quality gate.
            d_diagnostics.old_surface_elevation = interval->old_surface;
            d_diagnostics.time_step = interval->time_step;
            compute_trial_state(old_face_centroids, interval->time_step);
            return;
        }
        planar_ale_detail::validate_local_restart(*comm, "Planar restart volume evaluation failed on another rank.",
            [&]
            {
                const auto execution = acquire_mesh_execution(*d_mesh);
                for (size_t c = 0; c < d_new_cell_volumes.size(); ++c)
                    d_new_cell_volumes[c] = d_mesh->cell_volume(static_cast<local_ordinal_type>(c));
                std::ranges::copy(d_new_cell_volumes, d_old_cell_volumes.begin());
            });
        const auto quality = evaluate_mesh_quality(*d_mesh);
        planar_ale_detail::validate_local_restart(*comm, "Planar restart mesh quality failed on another rank.",
            [&] { MeshQualityGate(d_options.quality_limits).require(quality); });
        d_diagnostics.old_surface_elevation = surface_elevation;
        d_diagnostics.old_geometry_epoch = d_expected_geometry_epoch;
        d_diagnostics.mesh_quality = quality;
    }
    catch (...)
    {
        rollback_impl(preserve_accepted_epoch);
        throw;
    }
}

template<TpetraTypePack Pack>
auto PlanarALEMeshMotion<Pack>::prepare_axis_update(ArrReal edges) const -> Meshes::PlanarALEGeometryAccess::AxisUpdate
{
    Meshes::PlanarALEGeometryAccess::AxisUpdate update;
    update.accepted_epoch = d_expected_geometry_epoch;
    update.edges = std::move(edges);
    update.midpoints = MeshUtils::consec_mid(update.edges);
    update.widths = MeshUtils::consec_diff(update.edges);
    if (d_family == Family::Cylindrical)
        update.cylindrical_side_widths = {update.widths, update.widths};
    return update;
}

template<TpetraTypePack Pack> void PlanarALEMeshMotion<Pack>::swap_prepared_axis_update() noexcept
{
    d_mesh->visit_mutable(
        [this]<class Mesh>(Mesh& mesh)
        {
            Meshes::PlanarALEGeometryAccess::swap_axis_update(
                mesh, static_cast<size_t>(d_options.axis), d_prepared_update->axis);
        });
    d_expected_geometry_epoch = d_mesh->geometry_epoch();
}

template<TpetraTypePack Pack>
void PlanarALEMeshMotion<Pack>::begin_trial_impl(
    real_t surface_elevation, real_t time_step, bool preserve_accepted_epoch)
{
    validate_collective_trial(surface_elevation, time_step);
    ArrReal candidate_edges;
    decltype(capture_face_centroids()) old_face_centroids;
    if (preserve_accepted_epoch)
    {
        PreparedUpdate update;
        std::array<ArrReal, 3> trial_edges;
        std::vector<real_t> old_volumes;
        planar_ale_detail::validate_local_restart(*d_mesh->owned_cell_map()->getComm(),
            "Planar trial storage preparation failed on another rank.",
            [&]
            {
                trial_edges = candidate_geometry_edges(surface_elevation);
                update.axis = prepare_axis_update(trial_edges[static_cast<size_t>(d_options.axis)]);
                update.previous_cell_volumes = capture_cell_volumes();
                old_volumes = update.previous_cell_volumes;
                old_face_centroids = capture_face_centroids();
            });
        d_trial_geometry_edges = std::move(trial_edges);
        d_old_cell_volumes = std::move(old_volumes);
        d_prepared_update.emplace(std::move(update));
    }
    else
    {
        candidate_edges = candidate_axis_edges(surface_elevation);
        d_trial_geometry_edges = candidate_geometry_edges(surface_elevation);
        d_pre_trial_axis_edges = current_axis_edges();
        d_old_cell_volumes = capture_cell_volumes();
        old_face_centroids = capture_face_centroids();
    }
    const auto old_epoch = d_mesh->geometry_epoch();

    bool geometry_replaced = false;
    try
    {
        if (d_prepared_update)
            swap_prepared_axis_update();
        else
            replace_axis_edges(std::move(candidate_edges));
        geometry_replaced = true;
        d_expected_geometry_epoch = d_mesh->geometry_epoch();
        d_trial_active = true;

        d_diagnostics = {};
        d_diagnostics.old_surface_elevation = d_accepted_surface_elevation;
        d_diagnostics.new_surface_elevation = surface_elevation;
        d_diagnostics.time_step = time_step;
        d_diagnostics.old_geometry_epoch = old_epoch;
        d_diagnostics.new_geometry_epoch = d_expected_geometry_epoch;
        d_diagnostics.trial_active = true;
        compute_trial_state(old_face_centroids, time_step);
    }
    catch (...)
    {
        const auto failure = std::current_exception();
        if (geometry_replaced)
        {
            rollback_impl(preserve_accepted_epoch);
        }
        std::rethrow_exception(failure);
    }
}

template<TpetraTypePack Pack> auto PlanarALEMeshMotion<Pack>::snapshot() const -> StateSnapshot
{
    // Existing trial preflight validates ownership, geometry parity and epoch
    // without changing geometry. Reusing the accepted level requests no motion.
    validate_collective_trial(d_accepted_surface_elevation, real_t{1});
    StateSnapshot result;
    result.authority = d_authority;
    planar_ale_detail::validate_local_restart(*d_mesh->owned_cell_map()->getComm(),
        "Planar snapshot capture failed on another rank.", [&] { result.axis_edges = current_axis_edges(); });
    result.accepted_surface = d_accepted_surface_elevation;
    result.accepted_quality = d_accepted_quality;
    return result;
}

template<TpetraTypePack Pack> void PlanarALEMeshMotion<Pack>::restore(const StateSnapshot& saved)
{
    validate_collective_trial(d_accepted_surface_elevation, real_t{1});
    const auto communicator = d_mesh->owned_cell_map()->getComm();
    const int invalid = saved.authority != d_authority || saved.axis_edges.size() != d_reference_axis_edges.size() ||
                        saved.axis_edges != candidate_axis_edges(saved.accepted_surface);
    int any_invalid = 0;
    Teuchos::reduceAll(*communicator, Teuchos::REDUCE_MAX, 1, &invalid, &any_invalid);
    if (any_invalid)
        throw std::invalid_argument("Planar ALE checkpoint is foreign or incompatible.");
    const bool same_surface = planar_ale_detail::collectively_equal(*communicator, saved.accepted_surface);
    if (!same_surface)
        throw std::invalid_argument("Planar ALE checkpoint elevations differ across ranks.");
    // Never restore the old epoch: retained views must remain detectably stale.
    replace_axis_edges(saved.axis_edges);
    d_expected_geometry_epoch = d_mesh->geometry_epoch();
    d_accepted_surface_elevation = saved.accepted_surface;
    d_accepted_quality = saved.accepted_quality;
    d_pre_trial_axis_edges.clear();
    d_trial_geometry_edges = {};
    d_trial_active = false;
    reset_stationary_state();
}

template<TpetraTypePack Pack> void PlanarALEMeshMotion<Pack>::accept_trial()
{
    validate_collective_transaction(TransactionAction::Accept);
    d_accepted_surface_elevation = d_diagnostics.new_surface_elevation;
    d_accepted_quality = d_diagnostics.mesh_quality;
    if (d_diagnostics.time_step == 0.)
    {
        std::ranges::copy(d_new_cell_volumes, d_old_cell_volumes.begin());
        reset_stationary_diagnostics();
    }
    d_prepared_update.reset();
    d_pre_trial_axis_edges.clear();
    d_trial_geometry_edges = {};
    d_trial_active = false;
    d_diagnostics.trial_active = false;
}

template<TpetraTypePack Pack> void PlanarALEMeshMotion<Pack>::rollback_trial()
{
    validate_collective_transaction(TransactionAction::Rollback);
    rollback_impl();
}

template<TpetraTypePack Pack>
void PlanarALEMeshMotion<Pack>::rollback_trial_preserving_epoch()
{
    validate_collective_transaction(TransactionAction::Rollback);
    rollback_impl(true);
}

template<TpetraTypePack Pack>
void PlanarALEMeshMotion<Pack>::restore_geometry_epoch(std::optional<std::uint64_t> accepted_epoch) noexcept
{
    if (accepted_epoch)
        d_mesh->visit_mutable([&](auto& mesh) { Meshes::PlanarALEGeometryAccess::restore_epoch(mesh, *accepted_epoch); });
    d_expected_geometry_epoch = d_mesh->geometry_epoch();
}

template<TpetraTypePack Pack> void PlanarALEMeshMotion<Pack>::rollback_impl(bool preserve_accepted_epoch)
{
    if (!d_trial_active && d_pre_trial_axis_edges.empty())
    {
        return;
    }
    if (d_prepared_update)
    {
        const auto accepted_epoch = d_prepared_update->axis.accepted_epoch;
        swap_prepared_axis_update();
        std::ranges::copy(d_prepared_update->previous_cell_volumes, d_old_cell_volumes.begin());
        std::ranges::copy(d_old_cell_volumes, d_new_cell_volumes.begin());
        std::ranges::fill(d_face_mesh_fluxes, 0.);
        d_prepared_update.reset();
        d_pre_trial_axis_edges.clear();
        d_trial_active = false;
        d_trial_geometry_edges = {};
        restore_geometry_epoch(preserve_accepted_epoch ? std::optional{accepted_epoch} : std::nullopt);
        reset_stationary_diagnostics();
        return;
    }
    replace_axis_edges(std::move(d_pre_trial_axis_edges));
    restore_geometry_epoch(std::nullopt);
    d_trial_active = false;
    d_trial_geometry_edges = {};
    reset_stationary_state();
}

template<TpetraTypePack Pack> void PlanarALEMeshMotion<Pack>::reset_stationary_state()
{
    d_old_cell_volumes = capture_cell_volumes();
    d_new_cell_volumes = d_old_cell_volumes;
    d_face_mesh_fluxes.assign(d_mesh->num_faces(), 0.0);
    reset_stationary_diagnostics();
}

template<TpetraTypePack Pack> void PlanarALEMeshMotion<Pack>::reset_stationary_diagnostics() noexcept
{
    d_diagnostics = {};
    d_diagnostics.old_surface_elevation = d_accepted_surface_elevation;
    d_diagnostics.new_surface_elevation = d_accepted_surface_elevation;
    d_diagnostics.old_geometry_epoch = d_mesh->geometry_epoch();
    d_diagnostics.new_geometry_epoch = d_mesh->geometry_epoch();
    d_diagnostics.mesh_quality = d_accepted_quality;
}

} // namespace SimpleFluid
