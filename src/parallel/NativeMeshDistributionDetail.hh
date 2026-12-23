/** @file NativeMeshDistributionDetail.hh
 *  @brief Private records and phase declarations for native mesh distribution.
 */
#pragma once

#include "geometry/mesh/UnstructuredMeshData.hh"
#include "parallel/MeshPartitioner.hh"
#include "utils/PacketCodec.hh"
#include "utils/export_helper.hh"

#include <mpi.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace SimpleFluid::native_partition_detail
{
enum class SharedEntityRecord : std::uint8_t
{
    FaceIncidence = 0,
    Node = 1,
    FaceIdentity = 2,
    CellOrdinal = 3,
    FaceOrdinal = 4,
    NodeOrdinal = 5
};

using Data = Meshes::UnstructuredMeshData;
using ID = Data::ID;
using Bytes = std::vector<char>;
using PacketDirectory = std::unordered_map<ID, Bytes>;
using OwnerRanks = std::unordered_map<ID, int>;
using BoundaryCatalog = decltype(Data::boundary_names);

// The wire contains only fixed-width scalar values and explicit vector lengths;
// native struct padding and container representations never cross the wire.
struct SIMPLEFLUID_LOCAL Writer
{
    Bytes bytes;
    template<class T> void scalar(T value) { detail::packet_append_scalar(bytes, value); }
    void ids(const std::vector<ID>& values);
    void vector(const Data::Vec3& value);
    void node(const Data::Node& value);
    void face(const Data::Face& value);
    void cell(const Data::Cell& value);
    void blob(const Bytes& value);
};

struct SIMPLEFLUID_LOCAL Reader
{
    const Bytes& bytes;
    std::size_t offset = 0;
    template<class T> T scalar()
    {
        detail::PacketReader reader{std::span<const char>{bytes}.subspan(offset), "Truncated native mesh record."};
        const auto value = reader.template value<T>();
        offset += sizeof(T);
        return value;
    }
    std::vector<ID> ids();
    Data::Vec3 vector();
    Data::Node node();
    Data::Face face();
    Data::Cell cell();
    Bytes blob();
    bool done() const { return offset == bytes.size(); }
};

SIMPLEFLUID_LOCAL Bytes packet(const Data& data);
SIMPLEFLUID_LOCAL Data unpack(const Bytes& bytes);
SIMPLEFLUID_LOCAL void agree_shared_entities(const std::vector<Bytes>& incoming, OwnerRanks& directory_node_owners);

template<class GO> GO checked_gid(ID id)
{
    if (id == Data::invalid_id || !std::in_range<GO>(id))
        throw std::overflow_error("Native mesh mapped entity ID exceeds global ordinal range.");
    return static_cast<GO>(id);
}

inline ID algebraic(ID source, ID explicit_id)
{
    return explicit_id == Data::invalid_id ? source : explicit_id;
}

// Reuse the same per-rank buffers across directory, ownership and halo exchanges.
template<class Comm> struct SparseExchange
{
    const Comm& comm;
    int rank;
    int ranks;
    MPI_Comm mpi;
    std::vector<Writer> outgoing;
    std::vector<Bytes> incoming;

    int directory_rank(ID id) const noexcept;
    template<class Function> void phase(const char* name, Function&& function) const;
    void transfer();
};

template<class GO> struct GraphDirectory
{
    std::vector<std::uint64_t> rank_counts;
    std::uint64_t total_cells = 0;
    std::unordered_map<ID, GO> graph_ids;
    std::unordered_map<GO, ID> source_ids;
};

struct LocalCells
{
    std::map<ID, Data> packets;
    OwnerRanks owners;
    std::set<ID> frontier;
};

template<class GO, class Comm>
void redistribute_cells(SparseExchange<Comm>& exchange, const PacketDirectory& directory_packets,
    const GraphDirectory<GO>& directory_graph, const std::unordered_map<GO, int>& assignments,
    OwnerRanks& directory_owners, OwnerRanks& directory_node_owners, LocalCells& local);

template<class Comm>
void assign_contiguous_cell_ids(SparseExchange<Comm>& exchange, PacketDirectory& directory_packets,
    std::vector<std::uint64_t>& directory_counts, LocalCells& local);

template<class Comm>
void extend_halo(SparseExchange<Comm>& exchange, const PacketDirectory& directory_packets,
    const OwnerRanks& directory_owners, unsigned halo_depth, LocalCells& local);

template<TpetraTypePack Pack>
auto publish_partition(SparseExchange<typename Pack::comm_type>& exchange, const LocalCells& local,
    const OwnerRanks& directory_node_owners, BoundaryCatalog& catalog) ->
    typename MeshPartitioner<Pack>::NativeUnstructuredPartition;
} // namespace SimpleFluid::native_partition_detail
