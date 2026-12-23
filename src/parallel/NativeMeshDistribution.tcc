/** @file NativeMeshDistribution.tcc
 *  @brief Sparse native mesh directories, partition planning, and collective orchestration.
 */
#pragma once

#include "parallel/CollectiveAgreement.hh"
#include "parallel/NativeMeshDirectory.hh"
#include "parallel/NativeMeshDistributionDetail.hh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <exception>
#include <functional>
#include <limits>
#include <string>
#include <unordered_set>

namespace SimpleFluid::native_partition_detail
{
/** Reduce rank-local failures before entering the next collective phase. */
template<class Comm, class Function> void agree_local_phase(const Comm& comm, const char* name, Function&& function)
{
    const auto failure = detail::capture_local_failure(function);
    if (detail::any_rank_failed(comm, failure))
    {
        // Allocate diagnostics only after every rank agrees to leave the
        // collective sequence. The failure handler itself remains nonallocating.
        if (failure)
        {
            try
            {
                std::rethrow_exception(failure);
            }
            catch (const std::exception& error)
            {
                throw std::runtime_error(std::string("Native mesh distribution ") + name + ": " + error.what());
            }
            catch (...)
            {
                throw std::runtime_error(std::string("Native mesh distribution ") + name + ": unknown local failure");
            }
        }
        throw std::runtime_error(std::string("Native mesh distribution ") + name + ": failure on another rank");
    }
}

/** Bounded sparse exchange; only per-rank counts are replicated. */
template<class Comm> std::vector<Bytes> exchange(const std::vector<Writer>& outgoing, const Comm& comm, MPI_Comm mpi)
{
    const int ranks = comm.getSize();
    std::vector<int> sends, receives, send_offsets, receive_offsets;
    Bytes send, receive;
    agree_local_phase(comm, "exchange preparation",
        [&]
        {
            sends.resize(ranks);
            receives.resize(ranks);
            send_offsets.resize(ranks);
            receive_offsets.resize(ranks);
            size_t total = 0;
            for (int rank = 0; rank < ranks; ++rank)
            {
                const auto count = outgoing.at(rank).bytes.size();
                if (count > INT_MAX || total > INT_MAX - count)
                    throw std::overflow_error("Native MPI byte count overflow.");
                send_offsets[rank] = static_cast<int>(total);
                sends[rank] = static_cast<int>(count);
                total += count;
            }
            send.reserve(total);
            for (const auto& writer : outgoing)
                send.insert(send.end(), writer.bytes.begin(), writer.bytes.end());
        });
    if (ranks == 1)
        return {std::move(send)};
    MPI_Alltoall(sends.data(), 1, MPI_INT, receives.data(), 1, MPI_INT, mpi);
    agree_local_phase(comm, "exchange allocation",
        [&]
        {
            size_t total = 0;
            for (int rank = 0; rank < ranks; ++rank)
            {
                if (receives[rank] < 0 || total > static_cast<size_t>(INT_MAX - receives[rank]))
                    throw std::overflow_error("Native MPI receive count overflow.");
                receive_offsets[rank] = static_cast<int>(total);
                total += receives[rank];
            }
            receive.resize(total);
        });
    MPI_Alltoallv(send.data(), sends.data(), send_offsets.data(), MPI_BYTE, receive.data(), receives.data(),
        receive_offsets.data(), MPI_BYTE, mpi);
    std::vector<Bytes> incoming;
    agree_local_phase(comm, "exchange decoding",
        [&]
        {
            incoming.resize(ranks);
            for (int rank = 0; rank < ranks; ++rank)
                incoming[rank] = Bytes(
                    receive.begin() + receive_offsets[rank], receive.begin() + receive_offsets[rank] + receives[rank]);
        });
    return incoming;
}

template<class Comm> int SparseExchange<Comm>::directory_rank(ID id) const noexcept
{
    return native_partition_detail::directory_rank(id, ranks);
}

template<class Comm>
template<class Function>
void SparseExchange<Comm>::phase(const char* name, Function&& function) const
{
    agree_local_phase(comm, name, std::forward<Function>(function));
}

template<class Comm> void SparseExchange<Comm>::transfer()
{
    incoming = native_partition_detail::exchange(outgoing, comm, mpi);
}

inline size_t face_hash(std::vector<ID> nodes)
{
    std::sort(nodes.begin(), nodes.end());
    size_t hash = 0;
    for (auto node : nodes)
        hash ^= std::hash<ID>{}(node) + 0x9e3779b9U + (hash << 6) + (hash >> 2);
    return hash;
}

template<class GO, class Comm> void route_owned_source_cells(const Data& source, SparseExchange<Comm>& exchange)
{
    const auto owned = source.num_owned_cells == Data::all_owned ? source.cells.size() : source.num_owned_cells;
    if (owned > source.cells.size())
        throw std::invalid_argument("Invalid owned source cell count.");
    if ((source.num_owned_faces != Data::all_owned && source.num_owned_faces > source.faces.size()) ||
        (source.num_owned_nodes != Data::all_owned && source.num_owned_nodes > source.nodes.size()))
        throw std::invalid_argument("Invalid owned source entity count.");
    const auto finite_vector = [](const auto& vector)
    { return std::isfinite(vector.x) && std::isfinite(vector.y) && std::isfinite(vector.z); };
    std::unordered_map<ID, const Data::Node*> nodes;
    std::unordered_map<ID, const Data::Face*> faces;
    for (const auto& node : source.nodes)
    {
        if (node.id == Data::invalid_id || !nodes.emplace(node.id, &node).second)
            throw std::invalid_argument("Duplicate or invalid source node ID.");
    }
    for (const auto& face : source.faces)
    {
        if (face.id == Data::invalid_id || !faces.emplace(face.id, &face).second)
            throw std::invalid_argument("Duplicate or invalid source face ID.");
    }
    std::unordered_set<ID> cells;
    exchange.outgoing.resize(exchange.ranks);
    for (size_t local = 0; local < owned; ++local)
    {
        const auto& cell = source.cells[local];
        if (!finite_vector(cell.center) || !std::isfinite(cell.volume) || cell.volume <= 0)
            throw std::invalid_argument("Invalid source cell metrics.");
        checked_gid<GO>(cell.id);
        checked_gid<GO>(algebraic(cell.id, cell.algebraic_id));
        if (!cells.insert(cell.id).second)
            throw std::invalid_argument("Duplicate source cell ID.");
        if (cell.face_ids.empty() || cell.node_ids.empty())
            throw std::invalid_argument("Empty source cell topology.");
        Data slice;
        slice.cells.push_back(cell);
        std::set<ID> needed_nodes(cell.node_ids.begin(), cell.node_ids.end());
        std::unordered_set<ID> seen_faces;
        for (auto face_id : cell.face_ids)
        {
            if (!seen_faces.insert(face_id).second)
                throw std::invalid_argument("Repeated source cell face.");
            const auto& face = *faces.at(face_id);
            checked_gid<GO>(face.id);
            checked_gid<GO>(algebraic(face.id, face.algebraic_id));
            if (!finite_vector(face.center) || !finite_vector(face.normal_from_owner) || !std::isfinite(face.area) ||
                face.area <= 0)
                throw std::invalid_argument("Invalid source face metrics.");
            if (face.owner != cell.id && face.neighbor != cell.id)
                throw std::invalid_argument("Source cell/face incidence disagrees.");
            if (face.owner == Data::invalid_id || face.owner == face.neighbor || face.node_ids.size() < 2)
                throw std::invalid_argument("Invalid source face topology.");

            if (face.boundary_id >= 0 && !source.boundary_names.contains(face.boundary_id))
                throw std::invalid_argument("Source face boundary is absent from catalog.");
            slice.faces.push_back(face);
            needed_nodes.insert(face.node_ids.begin(), face.node_ids.end());
        }
        for (auto id : needed_nodes)
        {
            const auto& node = *nodes.at(id);
            checked_gid<GO>(node.id);
            checked_gid<GO>(algebraic(node.id, node.algebraic_id));
            if (!finite_vector(node.coordinates))
                throw std::invalid_argument("Nonfinite source node coordinates.");
            slice.nodes.push_back(node);
        }
        exchange.outgoing[exchange.directory_rank(cell.id)].blob(packet(slice));
    }
}

// Finish by preparing source-neighbor lookups for the graph directory.
template<class GO, class Comm>
void build_source_directory(Data& source, unsigned halo_depth, bool contiguous_algebraic_ids,
    SparseExchange<Comm>& exchange, PacketDirectory& directory_packets, BoundaryCatalog& catalog,
    GraphDirectory<GO>& directory_graph)
{
    const auto& comm = exchange.comm;
    const auto ranks = exchange.ranks;
    unsigned min_depth = 0, max_depth = 0;
    int contiguous_policy = contiguous_algebraic_ids ? 1 : 0, min_policy = 0, max_policy = 0;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, 1, &contiguous_policy, &min_policy);
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &contiguous_policy, &max_policy);
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, 1, &halo_depth, &min_depth);
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &halo_depth, &max_depth);

    exchange.phase("source validation",
        [&]
        {
            if (min_policy != max_policy)
                throw std::invalid_argument("Cell numbering policy must agree on every rank.");
            if (!halo_depth || min_depth != max_depth)
                throw std::invalid_argument("Halo depth must agree and be positive.");
            if (ranks > 1 && exchange.mpi == MPI_COMM_NULL)
                throw std::invalid_argument("Expected an MPI communicator.");
            route_owned_source_cells<GO>(source, exchange);
        });
    exchange.transfer();
    exchange.phase("unique cell directory",
        [&]
        {
            for (const auto& bytes : exchange.incoming)
            {
                Reader reader{bytes};
                while (!reader.done())
                {
                    auto packet = reader.blob();
                    const auto data = unpack(packet);
                    if (!directory_packets.emplace(data.cells[0].id, std::move(packet)).second)
                        throw std::invalid_argument("Duplicate native source cell across ranks.");
                }
            }
            // Catalog is metadata, not geometry; every rank must retain it, even
            // ranks that own no cells. Conflicting names are rejected below.
            exchange.outgoing.assign(ranks, {});
            for (auto& writer : exchange.outgoing)
                for (const auto& [id, name] : source.boundary_names)
                {
                    if (id < 0)
                        throw std::invalid_argument("Invalid source boundary ID.");
                    writer.template scalar<std::int32_t>(id);
                    writer.blob(Bytes(name.begin(), name.end()));
                }
            source = {};
        });
    exchange.transfer();

    auto& directory_counts = directory_graph.rank_counts;
    std::uint64_t local_count = directory_packets.size();
    exchange.phase("directory count allocation", [&] { directory_counts.resize(ranks); });
    Teuchos::gatherAll(comm, 1, &local_count, ranks, directory_counts.data());

    std::uint64_t directory_first = 0;
    auto& total_cells = directory_graph.total_cells;
    auto& directory_graph_ids = directory_graph.graph_ids;
    exchange.phase("catalog and graph IDs",
        [&]
        {
            for (int r = 0; r < ranks; ++r)
            {
                if (r < exchange.rank)
                    directory_first += directory_counts[r];
                if (directory_counts[r] > std::numeric_limits<std::uint64_t>::max() - total_cells)
                    throw std::overflow_error("Native global cell count overflow.");
                total_cells += directory_counts[r];
            }
            if (total_cells)
                checked_gid<GO>(total_cells - 1);
            for (const auto& bytes : exchange.incoming)
            {
                Reader reader{bytes};
                while (!reader.done())
                {
                    const int id = reader.template scalar<std::int32_t>();
                    const auto text = reader.blob();
                    const std::string name(text.begin(), text.end());
                    auto [it, inserted] = catalog.emplace(id, name);
                    if (!inserted && it->second != name)
                        throw std::invalid_argument("Conflicting boundary catalog names.");
                }
            }
            std::vector<ID> ids;
            for (const auto& [id, bytes] : directory_packets)
                ids.push_back(id);
            std::sort(ids.begin(), ids.end());
            for (size_t i = 0; i < ids.size(); ++i)
                directory_graph_ids.emplace(ids[i], checked_gid<GO>(directory_first + i));
            // Query only referenced source IDs. Graph IDs are dense independent
            // ordinals, so sparse 64-bit source IDs never narrow to Tpetra GO.
            std::set<ID> references;
            for (auto id : ids)
            {
                const auto data = unpack(directory_packets.at(id));
                for (const auto& face : data.faces)
                {
                    const auto other = face.owner == id ? face.neighbor : face.owner;
                    if (other != Data::invalid_id)
                        references.insert(other);
                }
            }
            exchange.outgoing.assign(ranks, {});
            for (auto id : references)
                exchange.outgoing[exchange.directory_rank(id)].scalar(id);
        });
}

template<class GO, class Comm>
void route_graph_rows(
    SparseExchange<Comm>& exchange, const PacketDirectory& directory_packets, const GraphDirectory<GO>& directory_graph)
{
    const auto ranks = exchange.ranks;
    const auto total_cells = directory_graph.total_cells;
    const auto& directory_graph_ids = directory_graph.graph_ids;
    const auto graph_rank = [&](ID graph_id)
    {
        // Count-balanced row distribution, including nonempty row sets on
        // every graph participant whenever global cell count permits it.
        const auto base = total_cells / ranks, remainder = total_cells % ranks;
        const auto large_end = (base + 1) * remainder;
        return graph_id < large_end ? static_cast<int>(graph_id / (base + 1))
                                    : static_cast<int>(remainder + (graph_id - large_end) / base);
    };
    auto references = directory_graph_ids;
    for (const auto& bytes : exchange.incoming)
    {
        Reader reader{bytes};
        while (!reader.done())
        {
            const auto id = reader.template scalar<ID>();
            references.emplace(id, checked_gid<GO>(reader.template scalar<ID>()));
        }
    }
    exchange.outgoing.assign(ranks, {});
    for (const auto& [id, bytes] : directory_packets)
    {
        const auto data = unpack(bytes);
        const auto gid = directory_graph_ids.at(id);
        std::set<ID> neighbors;
        for (const auto& face : data.faces)
        {
            const auto other = face.owner == id ? face.neighbor : face.owner;
            if (other != Data::invalid_id)
                neighbors.insert(static_cast<ID>(references.at(other)));
        }
        auto& writer = exchange.outgoing[graph_rank(static_cast<ID>(gid))];
        writer.template scalar<ID>(gid);
        writer.scalar(id);
        writer.ids(std::vector<ID>(neighbors.begin(), neighbors.end()));
    }
}

template<class Graph, class GO, class Comm>
void assemble_native_graph(SparseExchange<Comm>& exchange, const PacketDirectory& directory_packets,
    GraphDirectory<GO>& directory_graph, Graph& graph)
{
    const auto ranks = exchange.ranks;
    const auto& directory_graph_ids = directory_graph.graph_ids;
    exchange.transfer();
    exchange.phase("adjacency directory",
        [&]
        {
            exchange.outgoing.assign(ranks, {});
            for (int requester = 0; requester < ranks; ++requester)
            {
                Reader reader{exchange.incoming[requester]};
                while (!reader.done())
                {
                    const auto id = reader.template scalar<ID>();
                    const auto found = directory_graph_ids.find(id);
                    if (found == directory_graph_ids.end())
                        throw std::invalid_argument("Missing source neighbor cell.");
                    exchange.outgoing[requester].scalar(id);
                    exchange.outgoing[requester].template scalar<ID>(found->second);
                }
            }
        });
    exchange.transfer();
    exchange.phase("graph row routing", [&] { route_graph_rows(exchange, directory_packets, directory_graph); });
    exchange.transfer();

    auto& source_by_graph_id = directory_graph.source_ids;
    exchange.phase("graph row assembly",
        [&]
        {
            std::set<GO> columns;
            for (const auto& bytes : exchange.incoming)
            {
                Reader reader{bytes};
                while (!reader.done())
                {
                    const auto gid = checked_gid<GO>(reader.template scalar<ID>());
                    const auto source_id = reader.template scalar<ID>();
                    auto neighbors = reader.ids();
                    graph.row_gids.push_back(gid);
                    columns.insert(gid);
                    source_by_graph_id.emplace(gid, source_id);
                    auto& adjacency = graph.row_adjacency.emplace_back();
                    for (auto neighbor : neighbors)
                    {
                        adjacency.push_back(checked_gid<GO>(neighbor));
                        columns.insert(checked_gid<GO>(neighbor));
                    }
                }
            }
            graph.column_gids.assign(columns.begin(), columns.end());
        });
}

// Validate shared authority before entering ParMETIS: inconsistent
// incidence must not reach a backend with mismatched graph assumptions.
template<class Comm>
void validate_shared_entities(
    SparseExchange<Comm>& exchange, const PacketDirectory& directory_packets, OwnerRanks& directory_node_owners)
{
    const auto ranks = exchange.ranks;
    exchange.phase("shared entity routing",
        [&]
        {
            exchange.outgoing.assign(ranks, {});
            for (const auto& [id, bytes] : directory_packets)
            {
                const auto data = unpack(bytes);
                const int owner = exchange.rank;
                const auto cell_ordinal = algebraic(id, data.cells[0].algebraic_id);
                auto& cell_writer = exchange.outgoing[exchange.directory_rank(cell_ordinal)];
                cell_writer.scalar(SharedEntityRecord::CellOrdinal);
                cell_writer.scalar(cell_ordinal);
                cell_writer.scalar(id);
                // Shared face agreement is keyed by node set, so two different IDs
                // for one physical face are also diagnosed. Ordered node loops
                // and source metrics are part of the compared record.
                for (const auto& face : data.faces)
                {
                    auto& writer = exchange.outgoing[face_hash(face.node_ids) % ranks];
                    writer.scalar(SharedEntityRecord::FaceIncidence);
                    writer.face(face);
                    writer.scalar(id);
                    const auto ordinal = algebraic(face.id, face.algebraic_id);
                    auto& ordinal_writer = exchange.outgoing[exchange.directory_rank(ordinal)];
                    ordinal_writer.scalar(SharedEntityRecord::FaceOrdinal);
                    ordinal_writer.scalar(ordinal);
                    ordinal_writer.scalar(face.id);
                    auto& identity_writer = exchange.outgoing[exchange.directory_rank(face.id)];
                    identity_writer.scalar(SharedEntityRecord::FaceIdentity);
                    identity_writer.face(face);
                }
                for (const auto& node : data.nodes)
                {
                    auto& writer = exchange.outgoing[exchange.directory_rank(node.id)];
                    writer.scalar(SharedEntityRecord::Node);
                    writer.node(node);
                    writer.template scalar<std::int32_t>(owner);
                    const auto ordinal = algebraic(node.id, node.algebraic_id);
                    auto& ordinal_writer = exchange.outgoing[exchange.directory_rank(ordinal)];
                    ordinal_writer.scalar(SharedEntityRecord::NodeOrdinal);
                    ordinal_writer.scalar(ordinal);
                    ordinal_writer.scalar(node.id);
                }
            }
        });
    exchange.transfer();
    exchange.phase("shared entity agreement", [&] { agree_shared_entities(exchange.incoming, directory_node_owners); });
}
} // namespace SimpleFluid::native_partition_detail

namespace SimpleFluid
{
template<TpetraTypePack Pack>
auto MeshPartitioner<Pack>::partition_native(Meshes::UnstructuredMeshData source,
    const Teuchos::RCP<const comm_type>& comm, unsigned halo_depth, bool contiguous_algebraic_ids)
    -> NativeUnstructuredPartition
{
    namespace detail = native_partition_detail;
    if (comm.is_null())
        throw std::invalid_argument("Native mesh distribution requires a communicator.");

    const int rank = comm->getRank(), ranks = comm->getSize();
    const auto mpi = get_mpi_comm(*comm);
    detail::SparseExchange<comm_type> exchange{*comm, rank, ranks, mpi, {}, {}};
    detail::PacketDirectory directory_packets;
    detail::BoundaryCatalog catalog;
    detail::GraphDirectory<GO> directory_graph;
    PartitionGraph graph;
    detail::build_source_directory(
        source, halo_depth, contiguous_algebraic_ids, exchange, directory_packets, catalog, directory_graph);
    detail::assemble_native_graph(exchange, directory_packets, directory_graph, graph);

    detail::OwnerRanks directory_node_owners;
    detail::validate_shared_entities(exchange, directory_packets, directory_node_owners);

    // ParMETIS requires nonempty graph participants. As in the composite
    // distributor, meshes smaller than the communicator use their balanced
    // graph-row placement directly, retaining valid empty destinations.
    std::unordered_map<GO, int> assignments;
    if (ranks > 1 && directory_graph.total_cells >= static_cast<detail::ID>(ranks))
        assignments = solve_partition_graph(graph, comm, -2);
    else
        exchange.phase("small graph assignments",
            [&]
            {
                for (auto gid : graph.row_gids)
                    assignments.emplace(gid, rank);
            });

    detail::OwnerRanks directory_owners;
    detail::LocalCells local;
    detail::redistribute_cells(
        exchange, directory_packets, directory_graph, assignments, directory_owners, directory_node_owners, local);
    if (contiguous_algebraic_ids)
        detail::assign_contiguous_cell_ids(exchange, directory_packets, directory_graph.rank_counts, local);
    detail::extend_halo(exchange, directory_packets, directory_owners, halo_depth, local);

    exchange.phase("completed directory release",
        [&]
        {
            // All halo replies have been received and decoded. Keep only the
            // node-owner directory needed by the remaining sparse queries.
            detail::PacketDirectory{}.swap(directory_packets);
            detail::OwnerRanks{}.swap(directory_owners);
            decltype(directory_graph.graph_ids){}.swap(directory_graph.graph_ids);
            decltype(directory_graph.source_ids){}.swap(directory_graph.source_ids);
            decltype(assignments){}.swap(assignments);
            graph = {};
            exchange.incoming.clear();
            exchange.outgoing.clear();
        });

    return detail::publish_partition<Pack>(exchange, local, directory_node_owners, catalog);
}
} // namespace SimpleFluid
