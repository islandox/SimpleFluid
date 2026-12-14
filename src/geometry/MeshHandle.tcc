/**
 * @file MeshHandle.tcc
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Template implementations for MeshHandle construction and local layout.
 * @version 0.1
 * @date 2026-06-21
 *
 * @copyright Copyright (c) 2026
 *
 */

#pragma once

#include "geometry/MeshHandle.hh"
#include "parallel/CollectiveConstruction.hh"

#include <Teuchos_CommHelpers.hpp>
#include <Teuchos_RCPStdSharedPtrConversions.hpp>

#include <algorithm>
#include <exception>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace SimpleFluid
{
namespace mesh_handle_detail
{
inline std::runtime_error indexed_mesh_failure()
{
    return std::runtime_error("Indexed native mesh construction failed on another rank.");
}
} // namespace mesh_handle_detail


/**
 * @brief Construct and distribute a Cartesian mesh handle.
 *
 * @param mesh Cartesian mesh to wrap.
 * @param options Partition override and ghost-layer configuration.
 */
template<TpetraTypePack Pack>
MeshHandle<Pack>::MeshHandle(MultiRegionPtr mesh) : MeshHandle(std::move(mesh), DistributionOptions{}) {}

template<TpetraTypePack Pack>
MeshHandle<Pack>::MeshHandle(MutableMultiRegionPtr mesh) : MeshHandle(std::move(mesh),DistributionOptions{}) {}

template<TpetraTypePack Pack>
MeshHandle<Pack>::MeshHandle(MutableMultiRegionPtr mesh, DistributionOptions options)
    : MeshHandle(MultiRegionPtr(mesh),options)
{
    d_mutable_mesh.emplace(std::move(mesh));
}

template<TpetraTypePack Pack>
MeshHandle<Pack>::MeshHandle(MultiRegionPtr mesh, DistributionOptions options) : d_mesh(std::move(mesh))
{
    initialize_composite(std::get<MultiRegionPtr>(d_mesh), options);
}

/** @brief Partition compact global descriptors using arithmetic cell ownership and local Tpetra maps. */
template<TpetraTypePack Pack>
void MeshHandle<Pack>::initialize_composite(MultiRegionPtr mesh, DistributionOptions options)
{
    const auto comm = mesh ? mesh->communicator() : Tpetra::getDefaultComm();
    int invalid = !mesh || mesh->partition_resident() || options.partition.has_value() || options.partitions.has_value() || options.ghost_layers == 0;
    int any_invalid = 0;
    std::exception_ptr geometry_error;
    try { if (mesh) mesh->validate_static(); }
    catch (...) { invalid=1; geometry_error=std::current_exception(); }
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &invalid, &any_invalid);
    if (any_invalid)
    {
        if (geometry_error) std::rethrow_exception(geometry_error);
        throw std::invalid_argument("Composite handles require live unchanged geometry, positive halos and communicator-defined ownership on every rank.");
    }
    const auto execution = mesh->acquire_execution_view();
    if (comm->getSize() == 1) { initialize_serial(*mesh); return; }
    const size_t rank = static_cast<size_t>(comm->getRank()), ranks = static_cast<size_t>(comm->getSize());
    const size_t cells = mesh->num_cells();
    if (cells > static_cast<size_t>(std::numeric_limits<global_ordinal_type>::max())
        || mesh->num_faces() > static_cast<size_t>(std::numeric_limits<global_ordinal_type>::max())
        || mesh->num_nodes() > static_cast<size_t>(std::numeric_limits<global_ordinal_type>::max()))
        throw std::overflow_error("Composite global entity IDs exceed the Tpetra ordinal type.");
    const auto begin = (cells / ranks) * rank + std::min(cells % ranks, rank);
    const auto count = cells / ranks + (rank < cells % ranks ? 1 : 0);
    const auto end = begin + count;
    std::vector<size_t> owned(count); std::iota(owned.begin(), owned.end(), begin);
    std::vector<size_t> ghosts, frontier = owned;
    std::unordered_set<size_t> seen(owned.begin(), owned.end());
    for (size_t layer = 0; layer < options.ghost_layers && !frontier.empty(); ++layer)
    {
        std::vector<size_t> next;
        for (const auto c : frontier) for (const auto f : mesh->cell_faces(c))
        {
            const auto other = mesh->opposite_cell(f, c);
            if (other != MultiRegion::invalid_cell_id() && seen.insert(other).second)
            { ghosts.push_back(other); next.push_back(other); }
        }
        frontier = std::move(next);
    }
    std::sort(ghosts.begin(), ghosts.end());
    initialize_cells(std::move(owned), std::move(ghosts));
    std::unordered_set<size_t> faces, nodes;
    for (const auto c : d_indexer.cell_global_ids())
    {
        for (const auto f : mesh->cell_faces(c)) faces.insert(f);
        for (const auto n : mesh->cell_nodes(c)) nodes.insert(n);
    }
    std::vector<size_t> owned_faces, overlap_faces;
    for (const auto f : faces)
    {
        const auto owner = mesh->owner_cell(f);
        (owner >= begin && owner < end ? owned_faces : overlap_faces).push_back(f);
    }
    std::sort(owned_faces.begin(), owned_faces.end()); std::sort(overlap_faces.begin(), overlap_faces.end());
    initialize_faces(std::move(owned_faces), std::move(overlap_faces));
    std::vector<size_t> local_nodes(nodes.begin(), nodes.end()); std::sort(local_nodes.begin(), local_nodes.end());
    d_indexer.set_nodes(checked_global_ids(std::move(local_nodes)));
    initialize_boundary_batches(*mesh);
    create_maps(comm);
    publish_binding();
}

template<TpetraTypePack Pack>
MeshHandle<Pack>::MeshHandle(const CompositePartition<Pack>& partition)
    : d_mesh(MultiRegionPtr(partition.geometry()))
{
    d_mutable_mesh.emplace(partition.geometry());
    const auto& plan = partition.plan();
    const auto& comm = plan.communicator();
    std::exception_ptr error;
    try
    {
        if (!partition.geometry() || comm.is_null())
            throw std::invalid_argument("Composite partition requires live geometry and communicator.");
        partition.geometry()->validate_static();
        const auto copy = [](auto values) { return std::vector<size_t>(values.begin(), values.end()); };
        initialize_cells(copy(plan.owned_cells()), copy(plan.ghost_cells()));
        initialize_faces(copy(plan.owned_faces()), copy(plan.overlap_faces()));
        d_indexer.set_nodes(checked_global_ids(copy(plan.node_ids())));
        initialize_boundary_batches(*partition.geometry());
    }
    catch (...) { error = std::current_exception(); }
    if (comm.is_null()) std::rethrow_exception(error);
    detail::collective_agree(*comm, error,
        [] { return std::invalid_argument("Composite partition handle failed on another rank."); });
    create_maps(comm);
    publish_binding();
}

template<TpetraTypePack Pack>
MeshHandle<Pack>::MeshHandle(
    CartesianPtr mesh,
    DistributionOptions options)
    : d_mesh(std::move(mesh))
{
    initialize_orthogonal(std::get<CartesianPtr>(d_mesh), options);
}

/**
 * @brief Construct and distribute a mutable Cartesian mesh handle.
 *
 * @param mesh Mutable Cartesian mesh to retain.
 * @param options Partition override and ghost-layer configuration.
 */
template<TpetraTypePack Pack>
MeshHandle<Pack>::MeshHandle(
    MutableCartesianPtr mesh,
    DistributionOptions options)
    : MeshHandle(CartesianPtr(mesh), options)
{
    d_mutable_mesh.emplace(std::move(mesh));
}

/**
 * @brief Construct and distribute a cylindrical mesh handle.
 *
 * @param mesh Cylindrical mesh to wrap.
 * @param options Partition override and ghost-layer configuration.
 */
template<TpetraTypePack Pack>
MeshHandle<Pack>::MeshHandle(
    CylindricalPtr mesh,
    DistributionOptions options)
    : d_mesh(std::move(mesh))
{
    initialize_orthogonal(std::get<CylindricalPtr>(d_mesh), options);
}

/**
 * @brief Construct and distribute a mutable cylindrical mesh handle.
 *
 * @param mesh Mutable cylindrical mesh to retain.
 * @param options Partition override and ghost-layer configuration.
 */
template<TpetraTypePack Pack>
MeshHandle<Pack>::MeshHandle(
    MutableCylindricalPtr mesh,
    DistributionOptions options)
    : MeshHandle(CylindricalPtr(mesh), options)
{
    d_mutable_mesh.emplace(std::move(mesh));
}

/**
 * @brief Construct a compact semi-structured mesh handle with default distribution.
 *
 * @param mesh Semi-structured mesh to wrap.
 */
template<TpetraTypePack Pack>
MeshHandle<Pack>::MeshHandle(SemiStructuredPtr mesh) : MeshHandle(std::move(mesh), DistributionOptions{})
{
}

/** @brief Preserve the one-argument mutable constructor and geometry identity. */
template<TpetraTypePack Pack>
MeshHandle<Pack>::MeshHandle(MutableSemiStructuredPtr mesh) : MeshHandle(std::move(mesh), DistributionOptions{})
{
}

/** @brief Observe compact XY/Z geometry and construct communicator-owned maps. */
template<TpetraTypePack Pack>
MeshHandle<Pack>::MeshHandle(SemiStructuredPtr mesh, DistributionOptions options) : d_mesh(std::move(mesh))
{
    initialize_semi_structured(std::get<SemiStructuredPtr>(d_mesh), options);
}

/** @brief Retain the original mutable geometry after collective initialization. */
template<TpetraTypePack Pack>
MeshHandle<Pack>::MeshHandle(MutableSemiStructuredPtr mesh, DistributionOptions options)
    : MeshHandle(SemiStructuredPtr(mesh), options)
{
    d_mutable_mesh.emplace(std::move(mesh));
}

/**
 * @brief Construct a serial unstructured mesh handle.
 *
 * @param mesh Unstructured mesh to wrap.
 */
template<TpetraTypePack Pack>
MeshHandle<Pack>::MeshHandle(UnstructuredPtr mesh)
    : d_mesh(require_mesh(std::move(mesh)))
{
    initialize_unstructured(std::get<UnstructuredPtr>(d_mesh));
}

/** @brief Construct a mutable serial unstructured mesh handle. */
template<TpetraTypePack Pack>
MeshHandle<Pack>::MeshHandle(MutableUnstructuredPtr mesh)
    : MeshHandle(UnstructuredPtr(mesh))
{
    d_mutable_mesh.emplace(std::move(mesh));
}

/**
 * @brief Construct a handle from an already partitioned unstructured mesh.
 *
 * @param mesh Rank-local unstructured mesh geometry.
 * @param indexer Mapping from compact local IDs to original global IDs.
 */
template<TpetraTypePack Pack>
MeshHandle<Pack>::MeshHandle(
    UnstructuredPtr mesh,
    const unstructured_indexer_type& indexer)
    : MeshHandle(std::move(mesh), indexer, Tpetra::getDefaultComm())
{
}

/** @brief Bind indexed geometry to its explicit construction communicator. */
template<TpetraTypePack Pack>
MeshHandle<Pack>::MeshHandle(
    UnstructuredPtr mesh,
    const unstructured_indexer_type& indexer,
    Teuchos::RCP<const typename Pack::comm_type> comm)
    : d_mesh(std::move(mesh))
{
    initialize_unstructured(std::get<UnstructuredPtr>(d_mesh), indexer, std::move(comm));
}

/** @brief Construct a mutable handle from an indexed unstructured mesh. */
template<TpetraTypePack Pack>
MeshHandle<Pack>::MeshHandle(
    MutableUnstructuredPtr mesh,
    const unstructured_indexer_type& indexer)
    : MeshHandle(UnstructuredPtr(mesh), indexer)
{
    d_mutable_mesh.emplace(std::move(mesh));
}

/** @brief Retain mutable indexed geometry with an explicit communicator. */
template<TpetraTypePack Pack>
MeshHandle<Pack>::MeshHandle(
    MutableUnstructuredPtr mesh,
    const unstructured_indexer_type& indexer,
    Teuchos::RCP<const typename Pack::comm_type> comm)
    : MeshHandle(UnstructuredPtr(mesh), indexer, std::move(comm))
{
    d_mutable_mesh.emplace(std::move(mesh));
}

/**
 * @brief Initialize a serial unstructured mesh handle.
 *
 * @param mesh Unstructured mesh to initialize from.
 */
template<TpetraTypePack Pack>
void MeshHandle<Pack>::initialize_unstructured(
    UnstructuredPtr mesh)
{
    const auto comm = Tpetra::getDefaultComm();
    if (comm->getSize() != 1)
    {
        throw std::invalid_argument(
            "Distributed UnstructuredMesh must be partitioned before "
            "constructing MeshHandle.");
    }
    initialize_serial(*mesh);
}

/**
 * @brief Initialize from rank-local geometry and its global indexer.
 *
 * @param mesh Previously partitioned unstructured mesh.
 * @param indexer Mapping from mesh-local IDs to original global IDs.
 * @param comm Communicator that owns the partition.
 */
template<TpetraTypePack Pack>
void MeshHandle<Pack>::initialize_unstructured(
    UnstructuredPtr mesh,
    const unstructured_indexer_type& indexer,
    Teuchos::RCP<const typename Pack::comm_type> comm)
{
    if (!comm) comm = Tpetra::getDefaultComm();
    detail::collective_stage(*comm, mesh_handle_detail::indexed_mesh_failure, [&]
    {
        if (!mesh || mesh->num_cells() != indexer.num_local_cells()
            || mesh->num_owned_cells() != indexer.num_owned_cells()
            || mesh->num_faces() != indexer.num_local_faces()
            || mesh->num_owned_faces() != indexer.num_owned_faces()
            || mesh->num_nodes() != indexer.num_local_nodes())
        {
            throw std::invalid_argument(
                "Partitioned UnstructuredMesh does not match its indexer.");
        }

        auto mappings = [&]<class Mapping>(size_t count, auto get_id, auto get_ordinal, auto get_local_id)
        {
            using LocalID = decltype(std::declval<Mapping>().local_id);
            std::vector<Mapping> output;
            output.reserve(count);
            for (size_t i = 0; i < count; ++i)
            {
                const auto local = checked_local(i);
                const auto id = get_id(local);
                const auto source_local = get_local_id(id);
                if (!std::in_range<global_ordinal_type>(id)
                    || !std::in_range<LocalID>(source_local))
                    throw std::overflow_error("MeshHandle unstructured entity ID overflow.");
                output.push_back({static_cast<LocalID>(source_local),
                                  static_cast<global_ordinal_type>(id), get_ordinal(local)});
            }
            return output;
        };
        auto cells = mappings.template operator()<typename indexer_type::CellMapping>(
            indexer.num_local_cells(), [&](auto i) { return indexer.cell_global_id(i); },
            [&](auto i) { return indexer.local_to_global_cell_ordinal(i); },
            [&](auto id) { return indexer.global_to_local_cell_id(id); });
        auto faces = mappings.template operator()<typename indexer_type::FaceMapping>(
            indexer.num_local_faces(), [&](auto i) { return indexer.face_global_id(i); },
            [&](auto i) { return indexer.local_to_global_face_ordinal(i); },
            [&](auto id) { return indexer.global_to_local_face_id(id); });
        auto nodes = mappings.template operator()<typename indexer_type::NodeMapping>(
            indexer.num_local_nodes(), [&](auto i) { return indexer.node_global_id(i); },
            [&](auto i) { return indexer.local_to_global_node_ordinal(i); },
            [&](auto id) { return indexer.global_to_local_node_id(id); });
        auto suffix = [](auto& records, size_t owned)
        {
            using Records = std::remove_cvref_t<decltype(records)>;
            Records overlap(records.begin() + owned, records.end());
            records.resize(owned);
            return overlap;
        };
        auto ghost_cells = suffix(cells, indexer.num_owned_cells());
        auto overlap_faces = suffix(faces, indexer.num_owned_faces());
        auto overlap_nodes = suffix(nodes, indexer.num_owned_nodes());
        initialize_indexer(indexer_type(std::move(cells), std::move(ghost_cells),
            std::move(faces), std::move(overlap_faces), std::move(nodes), std::move(overlap_nodes)));
        initialize_boundary_batches(*mesh);
    });
    create_unstructured_maps(comm);
    detail::collective_stage(*comm, mesh_handle_detail::indexed_mesh_failure, [&] { publish_binding(); });
}

/** @brief Build native indexed maps after agreeing all local ordinal storage. */
template<TpetraTypePack Pack>
void MeshHandle<Pack>::create_unstructured_maps(
    const Teuchos::RCP<const typename Pack::comm_type>& comm)
{
    std::vector<global_ordinal_type> cells, faces, boundary;
    local_ordinal_type owned_cells = 0, local_cells = 0, owned_faces = 0, local_faces = 0, boundary_faces = 0;
    detail::collective_stage(*comm, mesh_handle_detail::indexed_mesh_failure, [&]
    {
        owned_cells = checked_local(d_indexer.num_owned_cells());
        local_cells = checked_local(d_indexer.num_local_cells());
        owned_faces = checked_local(d_indexer.num_owned_faces());
        local_faces = checked_local(d_indexer.num_local_faces());
        cells.reserve(d_indexer.num_local_cells());
        faces.reserve(d_indexer.num_local_faces());
        for (size_t i = 0; i < d_indexer.num_local_cells(); ++i)
            cells.push_back(d_indexer.local_to_global_cell_ordinal(checked_local(i)));
        for (size_t i = 0; i < d_indexer.num_local_faces(); ++i)
            faces.push_back(d_indexer.local_to_global_face_ordinal(checked_local(i)));
        for (const auto& [id, batch] : d_boundary_batches)
            for (const auto face : batch.face_lids)
                if (is_owned_face(face))
                    boundary.push_back(d_indexer.local_to_global_face_ordinal(face));
        boundary_faces = checked_local(boundary.size());
        d_node_global_ids = d_indexer.node_global_ids();
    });
    const auto invalid_size = Teuchos::OrdinalTraits<Tpetra::global_size_t>::invalid();
    auto make_prepared_map = [&](const auto& gids, local_ordinal_type count, Teuchos::RCP<const map_type>& result)
    {
        // Shared object storage is agreed before the opaque Map constructor;
        // RCP node allocation/publication is agreed before the next Map.
        auto map = detail::collective_make_shared<map_type>(
            *comm, invalid_size, gids.data(), count, global_ordinal_type{}, comm);
        detail::collective_stage(
            *comm, mesh_handle_detail::indexed_mesh_failure, [&] { result = Teuchos::rcp(map); });
    };
    make_prepared_map(cells, owned_cells, d_owned_cell_map);
    make_prepared_map(cells, local_cells, d_overlap_cell_map);
    make_prepared_map(faces, owned_faces, d_owned_face_map);
    make_prepared_map(faces, local_faces, d_overlap_face_map);
    make_prepared_map(boundary, boundary_faces, d_boundary_face_map);
    d_map_indexing = true;
}

/**
 * @brief Initialize all cells and faces as locally owned on one rank.
 *
 * @tparam MeshType Concrete mesh type.
 * @param mesh Mesh whose complete geometry is locally available.
 */
template<TpetraTypePack Pack>
template<MeshClass MeshType>
void MeshHandle<Pack>::initialize_serial(const MeshType& mesh)
{
    checked_local(mesh.num_cells());
    checked_local(mesh.num_faces());
    checked_local(mesh.num_nodes());
    d_serial_identity = true;
    d_serial_counts = {mesh.num_cells(), mesh.num_faces(), mesh.num_nodes()};
    initialize_boundary_batches(mesh);
    if constexpr (std::same_as<MeshType, MultiRegion>) create_maps(mesh.communicator());
    else create_maps(Tpetra::getDefaultComm());
    publish_binding();
}

/**
 * @brief Store owned and ghost cell global IDs in the local/global indexer.
 *
 * Owned cells are placed before ghost cells and reverse lookup is populated.
 *
 * @param owned Geometry-local IDs of owned cells.
 * @param ghost Geometry-local IDs of ghost cells.
 */
template<TpetraTypePack Pack>
void MeshHandle<Pack>::initialize_cells(
    std::vector<size_t> owned,
    std::vector<size_t> ghost)
{
    d_indexer.set_cells(
        checked_global_ids(std::move(owned)),
        checked_global_ids(std::move(ghost)));
}

/**
 * @brief Store owned and overlap face global IDs in the local/global indexer.
 *
 * Owned faces are placed before overlap faces and reverse lookup is populated.
 *
 * @param owned Geometry-local IDs of owned faces.
 * @param overlap Geometry-local IDs of non-owned locally visible faces.
 */
template<TpetraTypePack Pack>
void MeshHandle<Pack>::initialize_faces(
    std::vector<size_t> owned,
    std::vector<size_t> overlap)
{
    d_indexer.set_faces(
        checked_global_ids(std::move(owned)),
        checked_global_ids(std::move(overlap)));
}

/**
 * @brief Replace the handle's local/global indexer with a prepared layout.
 * @tparam Pack Tpetra type pack.
 * @param indexer Complete owned-first indexer to store.
 */
template<TpetraTypePack Pack>
void MeshHandle<Pack>::initialize_indexer(indexer_type indexer)
{
    d_indexer = std::move(indexer);
}

/**
 * @brief Materialize cell-to-face connectivity in MeshHandle local IDs.
 *
 * Faces not present in the local overlap are omitted.
 */
template<TpetraTypePack Pack>
void MeshHandle<Pack>::initialize_cell_faces()
{
    const auto execution = acquire_execution_view();
    d_cell_face_offsets.clear();
    d_cell_face_lids.clear();
    d_cell_face_offsets.reserve(num_local_cells() + 1);
    d_cell_face_offsets.push_back(0);

    visit(
        [&](const auto& mesh)
        {
            for (size_t local_lid = 0;
                 local_lid < num_local_cells();
                 ++local_lid)
            {
                const auto geometry_lid = geometry_cell_lid(
                    checked_local(local_lid));
                const auto& geometry_faces =
                    mesh.faces(mesh.cell_id(
                        static_cast<size_t>(geometry_lid)));
                // Retain vector's amortized growth. Reserving only the next
                // cell's entries here repeatedly copies the complete prefix;
                // logical coarse/fine faces also rule out assuming six faces
                // per cell for the allocation.
                for (const auto geometry_face : geometry_faces)
                {
                    const auto face_geometry_lid =
                        static_cast<size_t>(
                            mesh.face_local_id(geometry_face));
                    const auto local_face =
                        geometry_to_local_face(face_geometry_lid);
                    if (local_face != invalid_local_id())
                    {
                        d_cell_face_lids.push_back(local_face);
                    }
                }
                d_cell_face_offsets.push_back(d_cell_face_lids.size());
            }
        });
}

/**
 * @brief Materialize locally visible boundary batches.
 *
 * @tparam MeshType Native concrete mesh type.
 * @param mesh Mesh providing boundary batch metadata and face IDs.
 */
template<TpetraTypePack Pack>
template<class MeshType>
void MeshHandle<Pack>::initialize_boundary_batches(
    const MeshType& mesh)
{
    if constexpr (std::same_as<MeshType, SemiStructured> || std::same_as<MeshType, Cartesian> ||
                  std::same_as<MeshType, Cylindrical> || std::same_as<MeshType, Unstructured>)
    {
        // Boundary configuration is global even when this rank has no
        // incident boundary faces (or owns no cells at all).
        for (const auto id : mesh.boundary_batch_ids())
        {
            d_boundary_names.emplace(id, mesh.boundary_batch_name(id));
            d_boundary_batches[id].id = id;
        }
    }
    for (size_t f = 0; f < num_faces(); ++f)
    {
        const auto local = checked_local(f);
        const auto geometry = static_cast<size_t>(geometry_face_lid(local));
        const int id = mesh.boundary_id(mesh.face_id(geometry));
        if (id == invalid_boundary_id) continue;
        d_boundary_names.emplace(id, mesh.boundary_batch_name(id));
        auto& batch = d_boundary_batches[id]; batch.id = id; batch.face_lids.push_back(local);
    }
}

} // namespace SimpleFluid
