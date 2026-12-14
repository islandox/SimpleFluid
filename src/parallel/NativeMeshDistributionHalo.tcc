/** @file NativeMeshDistributionHalo.tcc
 *  @brief Native mesh ownership, halo exchange, and compact partition publication.
 */
#pragma once

#include "parallel/NativeMeshDistributionDetail.hh"

#include <algorithm>
#include <memory>

#include <Teuchos_CommHelpers.hpp>

namespace SimpleFluid::native_partition_detail
{
template<class Comm> void accept_cell_packets(const SparseExchange<Comm>& exchange, LocalCells& local)
{
    for (const auto& bytes : exchange.incoming)
    {
        Reader reader{bytes};
        while (!reader.done())
        {
            const int owner = reader.template scalar<std::int32_t>();
            auto data = unpack(reader.blob());
            const auto id = data.cells[0].id;
            if (local.packets.emplace(id, std::move(data)).second)
                local.frontier.insert(id);
            local.owners[id] = owner;
        }
    }
}

template<class GO, class Comm>
void redistribute_cells(SparseExchange<Comm>& exchange, const PacketDirectory& directory_packets,
    const GraphDirectory<GO>& directory_graph, const std::unordered_map<GO, int>& assignments,
    OwnerRanks& directory_owners, OwnerRanks& directory_node_owners, LocalCells& local)
{
    const auto ranks = exchange.ranks;
    const auto& source_by_graph_id = directory_graph.source_ids;
    exchange.phase("assignment routing",
        [&]
        {
            exchange.outgoing.assign(ranks, {});
            for (const auto& [id, owner] : assignments)
            {
                if (owner < 0 || owner >= ranks)
                    throw std::runtime_error("Invalid native cell destination.");
                const auto source_id = source_by_graph_id.at(id);
                auto& writer = exchange.outgoing[exchange.directory_rank(source_id)];
                writer.scalar(source_id);
                writer.template scalar<std::int32_t>(owner);
            }
        });
    exchange.transfer();
    exchange.phase("assignment validation",
        [&]
        {
            for (const auto& bytes : exchange.incoming)
            {
                Reader reader{bytes};
                while (!reader.done())
                {
                    const auto id = reader.template scalar<ID>();
                    const auto owner = reader.template scalar<std::int32_t>();
                    if (!directory_packets.contains(id) || !directory_owners.emplace(id, owner).second)
                        throw std::runtime_error("Unknown or duplicate cell assignment.");
                }
            }
            if (directory_owners.size() != directory_packets.size())
                throw std::runtime_error("Incomplete cell assignments.");
            exchange.outgoing.assign(ranks, {});
            for (const auto& [id, bytes] : directory_packets)
            {
                const auto data = unpack(bytes);
                for (const auto& node : data.nodes)
                {
                    auto& writer = exchange.outgoing[exchange.directory_rank(node.id)];
                    writer.scalar(node.id);
                    writer.template scalar<std::int32_t>(directory_owners.at(id));
                }
            }
        });
    exchange.transfer();
    exchange.phase("node ownership agreement",
        [&]
        {
            directory_node_owners.clear();
            for (const auto& bytes : exchange.incoming)
            {
                Reader reader{bytes};
                while (!reader.done())
                {
                    const auto id = reader.template scalar<ID>();
                    const auto owner = reader.template scalar<std::int32_t>();
                    const auto [where, first] = directory_node_owners.emplace(id, owner);
                    if (!first)
                        where->second = std::min(where->second, owner);
                }
            }
            exchange.outgoing.assign(ranks, {});
            for (const auto& [id, bytes] : directory_packets)
            {
                auto& writer = exchange.outgoing[directory_owners.at(id)];
                writer.template scalar<std::int32_t>(directory_owners.at(id));
                writer.blob(bytes);
            }
        });
    exchange.transfer();
    exchange.phase("owned cell reception", [&] { accept_cell_packets(exchange, local); });
}

template<class Comm>
void assign_contiguous_cell_ids(SparseExchange<Comm>& exchange, PacketDirectory& directory_packets,
    std::vector<std::uint64_t>& directory_counts, LocalCells& local)
{
    const auto ranks = exchange.ranks;
    std::uint64_t local_count = local.packets.size();
    Teuchos::gatherAll(exchange.comm, 1, &local_count, ranks, directory_counts.data());
    exchange.phase("contiguous cell numbering",
        [&]
        {
            ID first = 0;
            for (int owner = 0; owner < exchange.rank; ++owner)
                first += directory_counts[owner];
            exchange.outgoing.assign(ranks, {});
            for (auto& [id, data] : local.packets)
            {
                data.cells[0].algebraic_id = first++;
                auto& writer = exchange.outgoing[exchange.directory_rank(id)];
                writer.scalar(id);
                writer.scalar(data.cells[0].algebraic_id);
            }
        });
    exchange.transfer();
    exchange.phase("contiguous directory update",
        [&]
        {
            for (const auto& bytes : exchange.incoming)
            {
                Reader reader{bytes};
                while (!reader.done())
                {
                    const auto id = reader.template scalar<ID>();
                    const auto ordinal = reader.template scalar<ID>();
                    auto data = unpack(directory_packets.at(id));
                    data.cells[0].algebraic_id = ordinal;
                    directory_packets.at(id) = packet(data);
                }
            }
        });
}

template<class Comm>
void extend_halo(SparseExchange<Comm>& exchange, const PacketDirectory& directory_packets,
    const OwnerRanks& directory_owners, unsigned halo_depth, LocalCells& local)
{
    const auto ranks = exchange.ranks;
    // Ranks with an empty frontier still serve the directory for the other ranks.
    for (unsigned layer = 0; layer < halo_depth; ++layer)
    {
        exchange.phase("halo requests",
            [&]
            {
                std::set<ID> requests;
                for (auto id : local.frontier)
                    for (const auto& face : local.packets.at(id).faces)
                    {
                        const auto other = face.owner == id ? face.neighbor : face.owner;
                        if (other != Data::invalid_id && !local.packets.contains(other))
                            requests.insert(other);
                    }
                local.frontier.clear();
                exchange.outgoing.assign(ranks, {});
                for (auto id : requests)
                    exchange.outgoing[exchange.directory_rank(id)].scalar(id);
            });
        exchange.transfer();
        exchange.phase("halo replies",
            [&]
            {
                exchange.outgoing.assign(ranks, {});
                for (int requester = 0; requester < ranks; ++requester)
                {
                    Reader reader{exchange.incoming[requester]};
                    auto& writer = exchange.outgoing[requester];
                    while (!reader.done())
                    {
                        const auto id = reader.template scalar<ID>();
                        writer.template scalar<std::int32_t>(directory_owners.at(id));
                        writer.blob(directory_packets.at(id));
                    }
                }
            });
        exchange.transfer();
        exchange.phase("halo reception", [&] { accept_cell_packets(exchange, local); });
    }
}

template<TpetraTypePack Pack>
void assemble_local_partition(const std::vector<Bytes>& incoming, int rank, const LocalCells& cells,
    BoundaryCatalog& catalog, typename MeshPartitioner<Pack>::NativeUnstructuredPartition& result)
{
    using GO = typename Pack::global_ordinal_type;
    using indexer_type = typename MeshPartitioner<Pack>::indexer_type;
    const auto& local_packets = cells.packets;
    const auto& local_owners = cells.owners;
    OwnerRanks node_owners;
    for (const auto& bytes : incoming)
    {
        Reader reader{bytes};
        while (!reader.done())
        {
            const auto id = reader.template scalar<ID>();
            node_owners.emplace(id, reader.template scalar<std::int32_t>());
        }
    }
    Data local;
    local.boundary_names = std::move(catalog);
    std::map<ID, Data::Face> faces;
    std::map<ID, Data::Node> nodes;
    std::set<ID> owned_faces;
    // Give records from owned cells precedence when inserting shared entities.
    for (int owned_pass = 1; owned_pass >= 0; --owned_pass)
        for (const auto& [id, packet] : local_packets)
        {
            if ((local_owners.at(id) == rank) != static_cast<bool>(owned_pass))
                continue;
            local.cells.push_back(packet.cells[0]);
            result.cell_owner_ranks.push_back(local_owners.at(id));
            for (const auto& face : packet.faces)
            {
                faces.emplace(face.id, face);
                if (owned_pass)
                    owned_faces.insert(face.id);
            }
            for (const auto& node : packet.nodes)
                nodes.emplace(node.id, node);
        }
    local.num_owned_cells = std::count(result.cell_owner_ranks.begin(), result.cell_owner_ranks.end(), rank);
    for (int owned_pass = 1; owned_pass >= 0; --owned_pass)
        for (const auto& [id, record] : faces)
        {
            if (owned_faces.contains(id) != static_cast<bool>(owned_pass))
                continue;
            auto face = record;
            if (!local_packets.contains(face.owner))
            {
                if (!local_packets.contains(face.neighbor))
                    throw std::runtime_error("Face has no local incident cell.");
                std::swap(face.owner, face.neighbor);
                for (int axis = 0; axis < 3; ++axis)
                    face.normal_from_owner.component(axis) = -face.normal_from_owner.component(axis);
            }
            local.faces.push_back(std::move(face));
        }
    local.num_owned_faces = owned_faces.size();
    for (int owned_pass = 1; owned_pass >= 0; --owned_pass)
        for (const auto& [id, node] : nodes)
            if ((node_owners.at(id) == rank) == static_cast<bool>(owned_pass))
                local.nodes.push_back(node);
    local.num_owned_nodes = std::count_if(
        local.nodes.begin(), local.nodes.end(), [&](const auto& node) { return node_owners.at(node.id) == rank; });
    auto geometry = std::make_shared<Meshes::UnstructuredMesh>(Meshes::UnstructuredMesh::from_data(local));
    std::vector<typename indexer_type::CellMapping> owned_cells, ghost_cells;
    std::vector<typename indexer_type::FaceMapping> owned_face_maps, overlap_faces;
    std::vector<typename indexer_type::NodeMapping> owned_nodes, overlap_nodes;
    for (size_t i = 0; i < local.cells.size(); ++i)
    {
        const auto& cell = local.cells[i];
        (i < local.num_owned_cells ? owned_cells : ghost_cells)
            .push_back({geometry->cell_id(i), cell.id, checked_gid<GO>(algebraic(cell.id, cell.algebraic_id))});
    }
    for (size_t i = 0; i < local.faces.size(); ++i)
    {
        const auto& face = local.faces[i];
        (i < local.num_owned_faces ? owned_face_maps : overlap_faces)
            .push_back({geometry->face_id(i), face.id, checked_gid<GO>(algebraic(face.id, face.algebraic_id))});
    }
    for (size_t i = 0; i < local.nodes.size(); ++i)
    {
        const auto& node = local.nodes[i];
        (i < local.num_owned_nodes ? owned_nodes : overlap_nodes)
            .push_back({geometry->node_id(i), node.id, checked_gid<GO>(algebraic(node.id, node.algebraic_id))});
    }
    result.geometry = std::move(geometry);
    result.indexer = indexer_type(std::move(owned_cells), std::move(ghost_cells), std::move(owned_face_maps),
        std::move(overlap_faces), std::move(owned_nodes), std::move(overlap_nodes));
}

template<TpetraTypePack Pack>
auto publish_partition(SparseExchange<typename Pack::comm_type>& exchange, const LocalCells& local,
    const OwnerRanks& directory_node_owners, BoundaryCatalog& catalog) ->
    typename MeshPartitioner<Pack>::NativeUnstructuredPartition
{
    const auto ranks = exchange.ranks;
    std::set<ID> needed_nodes;
    exchange.phase("node ownership queries",
        [&]
        {
            for (const auto& [id, data] : local.packets)
                for (const auto& node : data.nodes)
                    needed_nodes.insert(node.id);
            exchange.outgoing.assign(ranks, {});
            for (auto id : needed_nodes)
                exchange.outgoing[exchange.directory_rank(id)].scalar(id);
        });
    exchange.transfer();
    exchange.phase("node ownership replies",
        [&]
        {
            exchange.outgoing.assign(ranks, {});
            for (int requester = 0; requester < ranks; ++requester)
            {
                Reader reader{exchange.incoming[requester]};
                while (!reader.done())
                {
                    auto id = reader.template scalar<ID>();
                    exchange.outgoing[requester].scalar(id);
                    exchange.outgoing[requester].template scalar<std::int32_t>(directory_node_owners.at(id));
                }
            }
        });
    exchange.transfer();
    typename MeshPartitioner<Pack>::NativeUnstructuredPartition result;
    exchange.phase("native publication",
        [&] { assemble_local_partition<Pack>(exchange.incoming, exchange.rank, local, catalog, result); });
    return result;
}
} // namespace SimpleFluid::native_partition_detail
