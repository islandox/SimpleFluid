/** @file MeshHandleVtu.tcc
 *  @brief Native mesh-family topology and rank-local VTU output for MeshHandle.
 */
#pragma once

#include "geometry/MeshHandle.hh"

#include <algorithm>
#include <array>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace SimpleFluid
{

/**
 * @brief Export owned mesh cells to VTU.
 *
 * Native mesh families are converted to VTU connectivity by this handle.
 *
 * @param filename Requested output filename.
 */
template<TpetraTypePack Pack> void MeshHandle<Pack>::export_vtu(const std::string& filename) const
{
    visit(
        [&](const auto& mesh)
        {
            using mesh_type = std::decay_t<decltype(mesh)>;

            if constexpr (std::is_same_v<mesh_type, SemiStructured>)
            {
                write_vtu(filename, semi_structured_vtu_topology(mesh));
            }
            else if constexpr (std::is_same_v<mesh_type, Unstructured>)
            {
                write_vtu(filename, unstructured_vtu_topology(mesh));
            }
            else if constexpr (std::is_same_v<mesh_type, MultiRegion>)
            {
                write_vtu(filename, composite_vtu_topology(mesh));
            }
            else
            {
                write_vtu(filename, orthogonal_vtu_topology(mesh));
            }
        });
}

/**
 * @brief Build reusable VTU topology for the owned cells.
 *
 * @return Immutable topology in the same owned-cell order used by fields.
 */
template<TpetraTypePack Pack>
VTUWriter::TopologyHandle MeshHandle<Pack>::composite_vtu_topology(const MultiRegion& mesh) const
{
    return mesh.vtu_topology({this, 0, num_owned_cells(), [](const void* source, size_t, size_t cell) -> uint64_t
        { return static_cast<const MeshHandle*>(source)->geometry_cell_lid(checked_local(cell)); }});
}

template<TpetraTypePack Pack> VTUWriter::TopologyHandle MeshHandle<Pack>::vtu_topology() const
{
    return visit(
        [&](const auto& mesh) -> VTUWriter::TopologyHandle
        {
            using mesh_type = std::decay_t<decltype(mesh)>;

            if constexpr (std::is_same_v<mesh_type, SemiStructured>)
            {
                return semi_structured_vtu_topology(mesh);
            }
            else if constexpr (std::is_same_v<mesh_type, Unstructured>)
            {
                return unstructured_vtu_topology(mesh);
            }
            else if constexpr (std::is_same_v<mesh_type, MultiRegion>)
            {
                return composite_vtu_topology(mesh);
            }
            else
            {
                return orthogonal_vtu_topology(mesh);
            }
        });
}

/**
 * @brief Add the MPI rank suffix required for per-rank VTU output.
 *
 * @param filename Requested output filename.
 * @return The unchanged serial filename or a rank-specific parallel filename.
 */
template<TpetraTypePack Pack> std::string MeshHandle<Pack>::local_output_filename(const std::string& filename) const
{
    const auto comm = owned_cell_map()->getComm();
    if (comm->getSize() <= 1)
    {
        return filename;
    }

    const auto suffix = "_rank" + std::to_string(comm->getRank());
    const auto dot = filename.rfind('.');
    return dot == std::string::npos ? filename + suffix : filename.substr(0, dot) + suffix + filename.substr(dot);
}

/**
 * @brief Add global IDs, volumes, and centroids for owned VTU cells.
 *
 * @param writer Writer receiving the geometry cell-data arrays.
 */
template<TpetraTypePack Pack> void MeshHandle<Pack>::add_geometry_cell_data(VTUWriter& writer) const
{
    const auto execution = acquire_execution_view();
    const bool unstructured = std::holds_alternative<UnstructuredPtr>(d_mesh);
    VTUWriter::Int64Data cell_ids;
    VTUWriter::Int64Data algebraic_ids;
    VTUWriter::ScalarData cell_volumes;
    VTUWriter::VectorData cell_centroids;
    cell_ids.reserve(num_owned_cells());
    if (unstructured)
        algebraic_ids.reserve(num_owned_cells());
    cell_volumes.reserve(num_owned_cells());
    cell_centroids.reserve(num_owned_cells());
    for (size_t lid = 0; lid < num_owned_cells(); ++lid)
    {
        const auto local_id = checked_local(lid);
        cell_ids.push_back(
            static_cast<global_index_t>((unstructured || d_semi_structured_topology || d_orthogonal_decomposition)
                                            ? cell_geometry_global_id(local_id)
                                            : cell_global_id(local_id)));
        if (unstructured)
            algebraic_ids.push_back(static_cast<global_index_t>(cell_global_id(local_id)));
        cell_volumes.push_back(cell_volume(local_id));
        cell_centroids.push_back(cell_centroid(local_id));
    }

    if (const auto* composite = std::get_if<MultiRegionPtr>(&d_mesh))
    {
        VTUWriter::Int64Data regions;
        regions.reserve(num_owned_cells());
        for (size_t c = 0; c < num_owned_cells(); ++c)
            regions.push_back((*composite)->native_cell(geometry_cell_lid(checked_local(c))).first);
        writer.add_int64_cell_data("topology_region", std::move(regions));
    }
    writer.add_int64_cell_data("cell_gid", std::move(cell_ids));
    if (unstructured)
        writer.add_int64_cell_data("algebraic_cell_gid", std::move(algebraic_ids));
    writer.add_scalar_cell_data("cell_volume", std::move(cell_volumes));
    writer.add_vector_cell_data("cell_centroid", std::move(cell_centroids));
}

/**
 * @brief Collect all mesh node coordinates as VTU points.
 *
 * @tparam MeshType Concrete mesh type.
 * @param mesh Mesh providing node coordinates.
 * @return Point coordinates in mesh-local node order.
 */
template<TpetraTypePack Pack>
template<MeshClass MeshType>
VTUWriter::VectorData MeshHandle<Pack>::collect_vtu_points(const MeshType& mesh) const
{
    VTUWriter::VectorData points;
    points.reserve(mesh.num_nodes());
    for (size_t lid = 0; lid < mesh.num_nodes(); ++lid)
    {
        points.push_back(mesh.node_coordinates(mesh.node_id(lid)));
    }
    return points;
}

/**
 * @brief Write assembled geometry and owned-cell data to a VTU file.
 *
 * @param filename Requested output filename.
 * @param points VTU point coordinates.
 * @param connectivity Flattened cell-to-point connectivity.
 * @param offsets End offsets for each cell in the connectivity array.
 * @param cell_types VTK cell type identifiers.
 */
template<TpetraTypePack Pack>
void MeshHandle<Pack>::write_vtu(const std::string& filename, VTUWriter::TopologyHandle topology) const
{
    VTUWriter writer(std::move(topology));
    add_geometry_cell_data(writer);
    writer.write(local_output_filename(filename));
}

/**
 * @brief Export owned orthogonal cells as VTK hexahedra.
 *
 * @tparam MeshType Cartesian or cylindrical orthogonal mesh type.
 * @param mesh Mesh providing node and cell indexing.
 * @param filename Requested output filename.
 */
template<TpetraTypePack Pack>
template<MeshClass MeshType>
VTUWriter::TopologyHandle MeshHandle<Pack>::orthogonal_vtu_topology(const MeshType& mesh) const
{
    VTUWriter::Int64Data connectivity;
    VTUWriter::Int64Data offsets;
    VTUWriter::UInt8Data cell_types;
    connectivity.reserve(num_owned_cells() * 8);
    offsets.reserve(num_owned_cells());
    cell_types.reserve(num_owned_cells());

    constexpr std::array<std::array<unsigned, 3>, 8> corners{
        {{{0, 0, 0}}, {{1, 0, 0}}, {{1, 1, 0}}, {{0, 1, 0}}, {{0, 0, 1}}, {{1, 0, 1}}, {{1, 1, 1}}, {{0, 1, 1}}}};
    if constexpr (std::is_same_v<MeshType, Cartesian>)
    {
        const auto& indexer = mesh.indexer();
        if (std::any_of(
                indexer.periodic_dimensions.begin(), indexer.periodic_dimensions.end(), [](bool p) { return p; }))
        {
            // Periodic topological vertices have distinct physical endpoint images.
            const auto& edges = mesh.cell_edges();
            VTUWriter::VectorData points;
            for (auto z : edges[2])
                for (auto y : edges[1])
                    for (auto x : edges[0])
                        points.push_back({x, y, z});
            for (size_t lid = 0; lid < num_owned_cells(); ++lid)
            {
                const auto cell = mesh.cell_id(static_cast<size_t>(geometry_cell_lid(checked_local(lid))));
                for (const auto& corner : corners)
                    connectivity.push_back(
                        (cell.i + corner[0]) +
                        edges[0].size() * ((cell.j + corner[1]) + edges[1].size() * (cell.k + corner[2])));
                offsets.push_back(connectivity.size());
                cell_types.push_back(static_cast<std::uint8_t>(MeshUtils::VtkCellType::Hexahedron));
            }
            return VTUWriter::make_topology(
                std::move(points), std::move(connectivity), std::move(offsets), std::move(cell_types));
        }
    }
    const auto& indexer = mesh.indexer();
    for (size_t lid = 0; lid < num_owned_cells(); ++lid)
    {
        const auto cell = mesh.cell_id(static_cast<size_t>(geometry_cell_lid(checked_local(lid))));
        for (const auto& corner : corners)
        {
            const typename MeshType::NodeID node{
                static_cast<unsigned>((cell.i + corner[0]) % indexer.num_nodes_per_dim[0]),
                static_cast<unsigned>((cell.j + corner[1]) % indexer.num_nodes_per_dim[1]),
                static_cast<unsigned>((cell.k + corner[2]) % indexer.num_nodes_per_dim[2])};
            connectivity.push_back(static_cast<global_index_t>(mesh.node_local_id(node)));
        }
        offsets.push_back(static_cast<global_index_t>(connectivity.size()));
        cell_types.push_back(static_cast<std::uint8_t>(MeshUtils::VtkCellType::Hexahedron));
    }

    return VTUWriter::make_topology(
        collect_vtu_points(mesh), std::move(connectivity), std::move(offsets), std::move(cell_types));
}

/**
 * @brief Export owned semi-structured cells using their extruded topology.
 *
 * Triangular base cells become wedges, quadrilateral base cells become
 * hexahedra, and other polygons retain their face loops as VTK polyhedra.
 *
 * @param mesh Semi-structured mesh providing layered node connectivity.
 * @param filename Requested output filename.
 */
template<TpetraTypePack Pack>
VTUWriter::TopologyHandle MeshHandle<Pack>::semi_structured_vtu_topology(const SemiStructured& mesh) const
{
    const auto execution = acquire_execution_view();
    VTUWriter::VectorData points;
    std::unordered_map<size_t, global_index_t> point_lids;
    if (d_serial_identity)
        points = collect_vtu_points(mesh);
    const auto local_node = [&](SemiStructured::NodeID node) -> global_index_t
    {
        const auto global = mesh.node_local_id(node);
        if (d_serial_identity)
            return static_cast<global_index_t>(global);
        const auto [position, inserted] = point_lids.emplace(global, static_cast<global_index_t>(points.size()));
        if (inserted)
            points.push_back(mesh.node_coordinates(node));
        return position->second;
    };
    VTUWriter::Int64Data connectivity;
    VTUWriter::Int64Data offsets;
    VTUWriter::Int64Data faces;
    VTUWriter::Int64Data face_offsets;
    VTUWriter::UInt8Data cell_types;
    offsets.reserve(num_owned_cells());
    cell_types.reserve(num_owned_cells());
    const auto& indexer = mesh.indexer();
    for (size_t lid = 0; lid < num_owned_cells(); ++lid)
    {
        const auto cell = mesh.cell_id(static_cast<size_t>(geometry_cell_lid(checked_local(lid))));
        const auto& xy_nodes = mesh.xy_cell_nodes()[cell.ij];
        const auto top_layer = (cell.k + 1) % indexer.num_node_layers;
        for (const auto xy_node : xy_nodes)
        {
            connectivity.push_back(local_node(SemiStructured::NodeID{xy_node, cell.k}));
        }
        for (const auto xy_node : xy_nodes)
        {
            connectivity.push_back(local_node(SemiStructured::NodeID{xy_node, top_layer}));
        }

        offsets.push_back(static_cast<global_index_t>(connectivity.size()));
        if (xy_nodes.size() == 3)
        {
            cell_types.push_back(static_cast<std::uint8_t>(MeshUtils::VtkCellType::Wedge));
            face_offsets.push_back(-1);
        }
        else if (xy_nodes.size() == 4)
        {
            cell_types.push_back(static_cast<std::uint8_t>(MeshUtils::VtkCellType::Hexahedron));
            face_offsets.push_back(-1);
        }
        else
        {
            cell_types.push_back(static_cast<std::uint8_t>(MeshUtils::VtkCellType::Polyhedron));
            const auto node = [&](size_t i, auto layer)
            { return local_node(SemiStructured::NodeID{xy_nodes[i], layer}); };
            faces.push_back(static_cast<global_index_t>(xy_nodes.size() + 2));
            // Base loops are counter-clockwise; the lower cap points down.
            faces.push_back(static_cast<global_index_t>(xy_nodes.size()));
            for (size_t i = xy_nodes.size(); i > 0; --i)
                faces.push_back(node(i - 1, cell.k));
            faces.push_back(static_cast<global_index_t>(xy_nodes.size()));
            for (size_t i = 0; i < xy_nodes.size(); ++i)
                faces.push_back(node(i, top_layer));
            for (size_t i = 0; i < xy_nodes.size(); ++i)
            {
                const auto next = (i + 1) % xy_nodes.size();
                faces.insert(
                    faces.end(), {4, node(i, cell.k), node(next, cell.k), node(next, top_layer), node(i, top_layer)});
            }
            face_offsets.push_back(static_cast<global_index_t>(faces.size()));
        }
    }
    if (faces.empty())
        face_offsets.clear();

    return VTUWriter::make_topology(std::move(points), std::move(connectivity), std::move(offsets),
        std::move(cell_types), std::move(faces), std::move(face_offsets));
}

/**
 * @brief Export owned unstructured cells using their explicit node lists.
 *
 * @param mesh Unstructured mesh providing node connectivity.
 * @param filename Requested output filename.
 */
template<TpetraTypePack Pack>
VTUWriter::TopologyHandle MeshHandle<Pack>::unstructured_vtu_topology(const Unstructured& mesh) const
{
    VTUWriter::Int64Data connectivity;
    VTUWriter::Int64Data offsets;
    VTUWriter::Int64Data faces;
    VTUWriter::Int64Data face_offsets;
    VTUWriter::UInt8Data cell_types;
    offsets.reserve(num_owned_cells());
    cell_types.reserve(num_owned_cells());

    for (size_t lid = 0; lid < num_owned_cells(); ++lid)
    {
        const auto cell = mesh.cell_id(static_cast<size_t>(geometry_cell_lid(checked_local(lid))));
        for (const auto node : mesh.cell_nodes(cell))
        {
            connectivity.push_back(static_cast<global_index_t>(mesh.node_local_id(node)));
        }
        offsets.push_back(static_cast<global_index_t>(connectivity.size()));
        const auto type = mesh.cell_type(cell);
        cell_types.push_back(static_cast<std::uint8_t>(MeshUtils::vtu_cell_type_code(type)));
        if (type == MeshUtils::CellType::POLYHEDRON)
        {
            const auto& cell_faces = mesh.faces(cell);
            faces.push_back(static_cast<global_index_t>(cell_faces.size()));
            for (const auto face : cell_faces)
            {
                const auto& nodes = mesh.face_nodes(face);
                faces.push_back(static_cast<global_index_t>(nodes.size()));
                for (size_t i = 0; i < nodes.size(); ++i)
                {
                    const auto index = mesh.owner_cell(face) == cell ? i : nodes.size() - 1 - i;
                    faces.push_back(static_cast<global_index_t>(mesh.node_local_id(nodes[index])));
                }
            }
            face_offsets.push_back(static_cast<global_index_t>(faces.size()));
        }
        else
            face_offsets.push_back(-1);
    }
    if (faces.empty())
        face_offsets.clear();

    return VTUWriter::make_topology(collect_vtu_points(mesh), std::move(connectivity), std::move(offsets),
        std::move(cell_types), std::move(faces), std::move(face_offsets));
}

} // namespace SimpleFluid
