/** @file MeshHandleStructured.tcc
 *  @brief Structured partition preparation and contiguous native maps for MeshHandle.
 */
#pragma once

#include "geometry/MeshHandle.hh"
#include "geometry/MeshReorderingFactory.hh"
#include "geometry/details/SemiStructuredPartition.hh"
#include "parallel/CollectiveAgreement.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace SimpleFluid
{
namespace mesh_handle_detail
{
namespace
{
struct DistributionFingerprint
{
    unsigned long long value = 14695981039346656037ull;

    void append_bytes(const void* source, size_t count)
    {
        const auto* data = static_cast<const unsigned char*>(source);
        for (size_t i = 0; i < count; ++i)
        {
            value ^= data[i];
            value *= 1099511628211ull;
        }
    }

    void append_ordinal(size_t value)
    {
        const auto encoded = static_cast<unsigned long long>(value);
        append_bytes(&encoded, sizeof(encoded));
    }

    void append_text(const std::string& value)
    {
        append_ordinal(value.size());
        append_bytes(value.data(), value.size());
    }
};

template<TpetraTypePack Pack, MeshClass MeshType>
unsigned long long orthogonal_fingerprint(const MeshType& mesh,
    const typename MeshHandle<Pack>::DistributionOptions& options, size_t ranks,
    Meshes::OrthogonalMeshDecomposition::Edges& physical_edges)
{
    DistributionFingerprint fingerprint;
    fingerprint.append_ordinal(ranks);
    fingerprint.append_ordinal(options.partition.has_value());
    fingerprint.append_ordinal(options.allow_empty_partitions);
    fingerprint.append_ordinal(options.ghost_layers);
    fingerprint.append_ordinal(options.orthogonal_partitions.has_value());
    if (options.orthogonal_partitions)
        for (const auto factor : *options.orthogonal_partitions)
            fingerprint.append_ordinal(factor);
    const auto& source_edges = mesh.cell_edges();
    double angular_scale = 1;
    if constexpr (std::is_same_v<MeshType, typename MeshHandle<Pack>::Cylindrical>)
        angular_scale = std::midpoint(source_edges[0].front(), source_edges[0].back());
    for (size_t axis = 0; axis < 3; ++axis)
    {
        fingerprint.append_ordinal(mesh.indexer().num_cells_per_dim[axis]);
        fingerprint.append_ordinal(mesh.indexer().periodic_dimensions[axis]);
        fingerprint.append_ordinal(source_edges[axis].size());
        for (const auto value : source_edges[axis])
        {
            fingerprint.append_bytes(&value, sizeof(value));
            physical_edges[axis].push_back(static_cast<double>(value) * (axis == 1 ? angular_scale : 1));
        }
    }
    fingerprint.append_ordinal(mesh.geometry_epoch());
    auto batches = mesh.boundary_batch_ids();
    std::sort(batches.begin(), batches.end());
    fingerprint.append_ordinal(batches.size());
    for (const auto id : batches)
    {
        fingerprint.append_bytes(&id, sizeof(id));
        const auto name = mesh.boundary_batch_name(id);
        fingerprint.append_ordinal(name.size());
        fingerprint.append_bytes(name.data(), name.size());
    }
    return fingerprint.value;
}

template<TpetraTypePack Pack>
unsigned long long semi_structured_fingerprint(
    const Meshes::SemiStructuredXY_Z& mesh, const typename MeshHandle<Pack>::DistributionOptions& options, size_t ranks)
{
    // Hash compact descriptors. Option presence must agree even though each rank supplies its own partition.
    DistributionFingerprint fingerprint;
    fingerprint.append_ordinal(options.ghost_layers);
    fingerprint.append_ordinal(options.allow_empty_partitions);
    fingerprint.append_ordinal(options.partition.has_value());
    fingerprint.append_ordinal(options.xy_partitions.has_value());
    if (options.xy_partitions)
        fingerprint.append_ordinal(*options.xy_partitions);
    fingerprint.append_ordinal(options.z_partitions.has_value());
    if (options.z_partitions)
        fingerprint.append_ordinal(*options.z_partitions);
    fingerprint.append_ordinal(ranks);
    fingerprint.append_ordinal(mesh.geometry_epoch());
    const auto& indexer = mesh.indexer();
    fingerprint.append_ordinal(indexer.num_cells_per_layer);
    fingerprint.append_ordinal(indexer.num_side_faces_per_layer);
    fingerprint.append_ordinal(indexer.num_nodes_per_layer);
    fingerprint.append_ordinal(indexer.num_layers);
    fingerprint.append_ordinal(indexer.num_node_layers);
    fingerprint.append_ordinal(indexer.axial_periodic);
    fingerprint.append_ordinal(mesh.xy_nodes().size());
    for (const auto& node : mesh.xy_nodes())
        for (size_t axis = 0; axis < 3; ++axis)
        {
            const auto value = node.component(axis);
            if (!std::isfinite(value))
                throw std::invalid_argument("SemiStructuredXY_Z coordinates are nonfinite.");
            fingerprint.append_bytes(&value, sizeof(value));
        }
    fingerprint.append_ordinal(mesh.xy_cell_nodes().size());
    for (const auto& row : mesh.xy_cell_nodes())
    {
        fingerprint.append_ordinal(row.size());
        for (const auto node : row)
            fingerprint.append_ordinal(node);
    }
    fingerprint.append_ordinal(mesh.z_edges().size());
    for (const auto value : mesh.z_edges())
    {
        if (!std::isfinite(value))
            throw std::invalid_argument("SemiStructuredXY_Z axial edges are nonfinite.");
        fingerprint.append_bytes(&value, sizeof(value));
    }
    for (const auto& face : mesh.topology().side_faces())
    {
        fingerprint.append_ordinal(face.nodes[0]);
        fingerprint.append_ordinal(face.nodes[1]);
        fingerprint.append_ordinal(face.owner);
        fingerprint.append_ordinal(face.neighbor);
        fingerprint.append_bytes(&face.boundary_id, sizeof(face.boundary_id));
    }
    auto batches = mesh.boundary_batch_ids();
    std::sort(batches.begin(), batches.end());
    fingerprint.append_ordinal(batches.size());
    for (const auto id : batches)
    {
        fingerprint.append_bytes(&id, sizeof(id));
        fingerprint.append_text(mesh.boundary_batch_name(id));
    }
    return fingerprint.value;
}

template<TpetraTypePack Pack>
auto choose_semi_structured_factors(const typename MeshHandle<Pack>::DistributionOptions& options, size_t ranks,
    size_t xy_cells, size_t layers) -> typename MeshHandle<Pack>::SemiStructuredDecomposition
{
    size_t xy_parts = 1, z_parts = ranks;
    if (options.xy_partitions || options.z_partitions)
    {
        xy_parts = options.xy_partitions.value_or(ranks / options.z_partitions.value_or(ranks));
        z_parts = ranks / xy_parts;
    }
    else
    {
        // Score divisors without constructing any extruded graph. Prefer using
        // all possible owners, then genuine XY/Z coupling when both are useful.
        size_t best_active = 0, best_load = std::numeric_limits<size_t>::max();
        bool best_hybrid = false;
        double best_interface = std::numeric_limits<double>::infinity();
        for (size_t px = 1; px <= ranks; ++px)
        {
            if (ranks % px != 0)
                continue;
            const size_t pz = ranks / px;
            if (!options.allow_empty_partitions && (px > xy_cells || pz > layers))
                continue;
            const size_t active_xy = std::min(px, xy_cells), active_z = std::min(pz, layers);
            const size_t active = active_xy * active_z;
            const bool hybrid = active == ranks && px > 1 && pz > 1;
            const size_t load =
                (xy_cells / active_xy + (xy_cells % active_xy != 0)) * (layers / active_z + (layers % active_z != 0));
            const double interface = static_cast<double>(layers) * std::sqrt(static_cast<double>(xy_cells)) *
                                         (std::sqrt(static_cast<double>(active_xy)) - 1.0) +
                                     static_cast<double>(xy_cells) * static_cast<double>(active_z - 1);
            if (active > best_active || (active == best_active && hybrid > best_hybrid) ||
                (active == best_active && hybrid == best_hybrid && load < best_load) ||
                (active == best_active && hybrid == best_hybrid && load == best_load && interface < best_interface))
            {
                best_active = active;
                best_hybrid = hybrid;
                best_load = load;
                best_interface = interface;
                xy_parts = px;
                z_parts = pz;
            }
        }
        if (best_active == 0)
            throw std::invalid_argument("SemiStructuredXY_Z has no nonempty XY/Z factorization for this communicator.");
    }
    if (!options.allow_empty_partitions && (xy_parts > xy_cells || z_parts > layers))
        throw std::invalid_argument("SemiStructuredXY_Z XY/Z factorization creates disabled empty owners.");
    return {xy_parts, z_parts};
}

template<class Comm> void agree_contiguous_map(const Comm& comm, const std::exception_ptr& error)
{
    detail::collective_agree(comm, error,
        [] { return std::invalid_argument("Contiguous native algebraic map setup failed on another rank."); });
}
} // namespace
} // namespace mesh_handle_detail

/**
 * @brief Initialize ownership, overlap, connectivity, and maps for an
 * orthogonal mesh.
 *
 * Tensor factors balance cell counts first; physical widths select rank grids
 * and equally count-balanced cuts. Serial virtual partitions retain source-ID maps.
 *
 * @tparam MeshType Cartesian or cylindrical orthogonal mesh type.
 * @param mesh Orthogonal mesh to initialize from.
 * @param options Partition override and ghost-layer configuration.
 * @throws std::invalid_argument if partition options are inconsistent or the
 * requested partitioning cannot be represented by the mesh.
 */
template<TpetraTypePack Pack>
template<MeshClass MeshType>
void MeshHandle<Pack>::initialize_orthogonal(SP<const MeshType> mesh, DistributionOptions options)
{
    const auto comm = Tpetra::getDefaultComm();
    const size_t communicator_rank = static_cast<size_t>(comm->getRank());
    const size_t communicator_size = static_cast<size_t>(comm->getSize());
    const size_t rank = options.partition.value_or(communicator_rank);
    const size_t ranks = options.partitions.value_or(communicator_size);
    const auto collective_error = [&](const std::exception_ptr& error, const char* message)
    { detail::collective_agree(*comm, error, [&message] { return std::invalid_argument(message); }); };
    std::exception_ptr error;
    Meshes::OrthogonalMeshDecomposition::Edges physical_edges;
    std::optional<GeometryExecutionGuard::ReadLease> execution;
    unsigned long long fingerprint = 0;
    try
    {
        if (!mesh || options.partition.has_value() != options.partitions.has_value() || ranks == 0 || rank >= ranks ||
            (communicator_size > 1 && (rank != communicator_rank || ranks != communicator_size)))
            throw std::invalid_argument("Orthogonal distribution requires matching communicator ranks in MPI.");
        execution.emplace(mesh->acquire_geometry_read());
        if (mesh->num_cells() > static_cast<size_t>(std::numeric_limits<global_ordinal_type>::max()) ||
            mesh->num_faces() > static_cast<size_t>(std::numeric_limits<global_ordinal_type>::max()) ||
            mesh->num_nodes() > static_cast<size_t>(std::numeric_limits<global_ordinal_type>::max()))
            throw std::overflow_error("Orthogonal geometry IDs exceed the Tpetra ordinal range.");
        fingerprint = mesh_handle_detail::orthogonal_fingerprint<Pack>(*mesh, options, ranks, physical_edges);
        d_orthogonal_decomposition = std::make_shared<Meshes::OrthogonalMeshDecomposition>(
            mesh->indexer(), physical_edges, ranks, options.allow_empty_partitions, options.orthogonal_partitions);
    }
    catch (...)
    {
        error = std::current_exception();
    }
    collective_error(error, "Orthogonal geometry or distribution failed on another rank.");
    unsigned long long minimum = 0, maximum = 0;
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, 1, &fingerprint, &minimum);
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &fingerprint, &maximum);
    if (minimum != maximum)
        throw std::invalid_argument("Orthogonal geometry or distribution differs across ranks.");
    if (ranks == 1)
    {
        initialize_serial(*mesh);
        return;
    }
    error = {};
    try
    {
        auto source = std::shared_ptr<const Meshes::OrthoMeshTopo>(mesh, &mesh->topology());
        d_orthogonal_topology = std::make_shared<Meshes::DecomposedOrthogonalTopology>(std::move(source),
            d_orthogonal_decomposition->owned_begin(rank), d_orthogonal_decomposition->owned_end(rank),
            options.ghost_layers);
        checked_local(d_orthogonal_topology->num_local_cells());
        checked_local(d_orthogonal_topology->num_local_faces());
        checked_local(d_orthogonal_topology->num_local_nodes());
        initialize_boundary_batches(*mesh);
    }
    catch (...)
    {
        error = std::current_exception();
    }
    collective_error(error, "Orthogonal local layout failed on another rank.");
    // Serial virtual partitions are compatibility views, not communicating
    // partitions: retain canonical source IDs in their maps.
    if (communicator_size == 1)
    {
        // Only compatibility virtual views materialize transient source IDs.
        // The retained topology supplies all subsequent geometry/node lookups.
        error = {};
        try
        {
            std::vector<size_t> owned, ghost, faces, overlap;
            for (size_t cell = 0; cell < num_local_cells(); ++cell)
                (cell < num_owned_cells() ? owned : ghost)
                    .push_back(static_cast<size_t>(geometry_cell_lid(checked_local(cell))));
            for (size_t face = 0; face < num_faces(); ++face)
                (face < num_owned_faces() ? faces : overlap)
                    .push_back(static_cast<size_t>(geometry_face_lid(checked_local(face))));
            initialize_cells(std::move(owned), std::move(ghost));
            initialize_faces(std::move(faces), std::move(overlap));
        }
        catch (...)
        {
            error = std::current_exception();
        }
        collective_error(error, "Orthogonal virtual source-map setup failed.");
        create_maps(comm);
    }
    else
        initialize_contiguous_native_maps(comm);
    publish_binding();
}

/**
 * @brief Build local ownership/halos from compact XY/Z topology without expanded incidence.
 * @param mesh Shared immutable geometry, identical on every rank.
 * @param options Communicator-defined ownership, positive halo depth and empty-owner policy.
 * Geometry/configuration errors are fenced before local layout allocation and
 * before Tpetra map collectives, including when a rank owns no entities.
 */
template<TpetraTypePack Pack>
void MeshHandle<Pack>::initialize_semi_structured(SemiStructuredPtr mesh, DistributionOptions options)
{
    const auto comm = Tpetra::getDefaultComm();
    const size_t rank = static_cast<size_t>(comm->getRank()), ranks = static_cast<size_t>(comm->getSize());
    const auto collective_error = [&](const std::exception_ptr& error, const char* message)
    { detail::collective_agree(*comm, error, [&message] { return std::invalid_argument(message); }); };
    std::exception_ptr error;
    try
    {
        if (!mesh || options.ghost_layers == 0 || options.partition.has_value() != options.partitions.has_value() ||
            (options.partition && (*options.partition != rank || *options.partitions != ranks)))
            throw std::invalid_argument(
                "SemiStructuredXY_Z requires live geometry, positive halos and communicator-matching partitions.");
        if (mesh->num_cells() > static_cast<size_t>(std::numeric_limits<global_ordinal_type>::max()) ||
            mesh->num_faces() > static_cast<size_t>(std::numeric_limits<global_ordinal_type>::max()) ||
            mesh->num_nodes() > static_cast<size_t>(std::numeric_limits<global_ordinal_type>::max()))
            throw std::overflow_error("SemiStructuredXY_Z global IDs exceed the Tpetra ordinal type.");
        if ((options.xy_partitions && (*options.xy_partitions == 0 || ranks % *options.xy_partitions != 0)) ||
            (options.z_partitions && (*options.z_partitions == 0 || ranks % *options.z_partitions != 0)) ||
            (options.xy_partitions && options.z_partitions && *options.xy_partitions != ranks / *options.z_partitions))
            throw std::invalid_argument(
                "SemiStructuredXY_Z XY/Z factors must be positive and multiply to communicator size.");
        if (mesh->num_cells() < ranks && !options.allow_empty_partitions)
            throw std::invalid_argument(
                "SemiStructuredXY_Z has fewer cells than ranks; empty partitions are disabled.");
    }
    catch (...)
    {
        error = std::current_exception();
    }
    collective_error(error, "SemiStructuredXY_Z configuration failed on another rank.");
    const auto execution = mesh->acquire_geometry_read();

    unsigned long long fingerprint = 0;
    error = {};
    try
    {
        fingerprint = mesh_handle_detail::semi_structured_fingerprint<Pack>(*mesh, options, ranks);
    }
    catch (...)
    {
        error = std::current_exception();
    }
    collective_error(error, "SemiStructuredXY_Z descriptor validation failed on another rank.");
    unsigned long long minimum = 0, maximum = 0;
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, 1, &fingerprint, &minimum);
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &fingerprint, &maximum);
    if (minimum != maximum)
        throw std::invalid_argument("SemiStructuredXY_Z geometry, topology or distribution differs across ranks.");
    const size_t xy_cells = mesh->indexer().num_cells_per_layer, layers = mesh->indexer().num_layers;
    const auto [xy_parts, z_parts] =
        mesh_handle_detail::choose_semi_structured_factors<Pack>(options, ranks, xy_cells, layers);
    const std::array<unsigned long long, 2> local_factors{xy_parts, z_parts};
    std::array<unsigned long long, 2> minimum_factors{}, maximum_factors{};
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, 2, local_factors.data(), minimum_factors.data());
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 2, local_factors.data(), maximum_factors.data());
    if (minimum_factors != maximum_factors)
        throw std::invalid_argument("SemiStructuredXY_Z selected XY/Z factors differ across ranks.");
    d_semi_structured_decomposition = {xy_parts, z_parts};
    if (ranks == 1)
    {
        initialize_serial(*mesh);
        return;
    }
    const auto xy_owners =
        detail::partition_semi_structured_xy(mesh->topology(), xy_parts, options.allow_empty_partitions, comm);
    std::vector<size_t> xy_order, xy_position;
    error = {};
    try
    {
        xy_order = MeshReorderingFactory<Pack>::partitioned_xy_order(mesh->topology(), xy_owners);
        if (xy_order.size() != xy_cells)
            throw std::logic_error("SemiStructuredXY_Z graph reordering has the wrong size.");
        xy_position.assign(xy_cells, xy_cells);
        for (size_t position = 0; position < xy_cells; ++position)
        {
            const auto original = xy_order[position];
            if (original >= xy_cells || xy_position[original] != xy_cells)
                throw std::logic_error("SemiStructuredXY_Z graph reordering is not a permutation.");
            xy_position[original] = position;
        }
    }
    catch (...)
    {
        error = std::current_exception();
    }
    collective_error(error, "SemiStructuredXY_Z graph reordering failed on another rank.");
    error = {};
    try
    {
        auto source = std::shared_ptr<const Meshes::SemiStructMeshTopo>(mesh, &mesh->topology());
        d_semi_structured_topology = std::make_shared<Meshes::DecomposedSemiStructuredTopology>(
            std::move(source), xy_owners, xy_order, rank, xy_parts, z_parts, options.ghost_layers);
        checked_local(d_semi_structured_topology->num_local_cells());
        checked_local(d_semi_structured_topology->num_local_faces());
        checked_local(d_semi_structured_topology->num_local_nodes());
        for (const auto& band : d_semi_structured_topology->cell_bands())
        {
            const auto cells = d_semi_structured_topology->view_source_ids(band.view);
            d_cells_reordered = d_cells_reordered || !std::is_sorted(cells.begin(), cells.end());
        }
        initialize_boundary_batches(*mesh);
    }
    catch (...)
    {
        error = std::current_exception();
    }
    collective_error(error, "SemiStructuredXY_Z local compact topology failed on another rank.");
    initialize_contiguous_native_maps(comm);
    publish_binding();
}

template<TpetraTypePack Pack>
template<class GeometryId>
auto MeshHandle<Pack>::make_contiguous_native_entity_maps(
    const Teuchos::RCP<const typename Pack::comm_type>& comm, size_t owned, size_t local, GeometryId geometry_id) const
    -> std::pair<Teuchos::RCP<const map_type>, Teuchos::RCP<const map_type>>
{
    const auto invalid_size = Teuchos::OrdinalTraits<Tpetra::global_size_t>::invalid();
    std::vector<global_ordinal_type> owned_geometry, ghost_geometry, overlap_algebraic, rank_counts, rank_offsets;
    std::vector<int> owner_ranks;
    std::vector<local_ordinal_type> owner_rows;
    std::exception_ptr error;
    try
    {
        checked_local(owned);
        checked_local(local);
        owned_geometry.resize(owned);
        ghost_geometry.resize(local - owned);
        overlap_algebraic.resize(local);
        owner_ranks.resize(local - owned);
        owner_rows.resize(local - owned);
        rank_counts.resize(static_cast<size_t>(comm->getSize()));
        rank_offsets.resize(rank_counts.size());
        for (size_t row = 0; row < owned; ++row)
            owned_geometry[row] = geometry_id(row);
        for (size_t row = owned; row < local; ++row)
            ghost_geometry[row - owned] = geometry_id(row);
    }
    catch (...)
    {
        error = std::current_exception();
    }
    mesh_handle_detail::agree_contiguous_map(*comm, error);
    const global_ordinal_type owned_count = static_cast<global_ordinal_type>(owned);
    Teuchos::gatherAll(*comm, 1, &owned_count, comm->getSize(), rank_counts.data());
    global_ordinal_type total = 0;
    for (size_t rank = 0; rank < rank_counts.size(); ++rank)
    {
        if (rank_counts[rank] < 0 || rank_counts[rank] > std::numeric_limits<global_ordinal_type>::max() - total)
            throw std::overflow_error("Native algebraic global IDs exceed the ordinal range.");
        rank_offsets[rank] = total;
        total += rank_counts[rank];
    }
    const auto canonical_owned = Teuchos::rcp(
        new map_type(invalid_size, owned_geometry.data(), checked_local(owned), global_ordinal_type{}, comm));
    Teuchos::RCP<const map_type> algebraic_owned =
        Teuchos::rcp(new map_type(invalid_size, owned, global_ordinal_type{}, comm));
    const auto status = canonical_owned->getRemoteIndexList(
        Teuchos::ArrayView<const global_ordinal_type>(ghost_geometry.data(), checked_local(ghost_geometry.size())),
        Teuchos::ArrayView<int>(owner_ranks.data(), checked_local(owner_ranks.size())),
        Teuchos::ArrayView<local_ordinal_type>(owner_rows.data(), checked_local(owner_rows.size())));
    error = {};
    try
    {
        if (status == Tpetra::IDNotPresent)
            throw std::invalid_argument("A canonical native halo entity has no owner.");
        for (size_t row = 0; row < owned; ++row)
            overlap_algebraic[row] = algebraic_owned->getGlobalElement(checked_local(row));
        for (size_t row = 0; row < ghost_geometry.size(); ++row)
        {
            const auto rank = owner_ranks[row];
            const auto owner_row = owner_rows[row];
            if (rank < 0 || rank >= comm->getSize() || owner_row < 0 ||
                static_cast<global_ordinal_type>(owner_row) >= rank_counts[static_cast<size_t>(rank)])
                throw std::invalid_argument("Invalid canonical native owner/local-row lookup.");
            overlap_algebraic[owned + row] =
                rank_offsets[static_cast<size_t>(rank)] + static_cast<global_ordinal_type>(owner_row);
        }
    }
    catch (...)
    {
        error = std::current_exception();
    }
    mesh_handle_detail::agree_contiguous_map(*comm, error);
    Teuchos::RCP<const map_type> algebraic_overlap = Teuchos::rcp(
        new map_type(invalid_size, overlap_algebraic.data(), checked_local(local), global_ordinal_type{}, comm));
    return std::pair{std::move(algebraic_owned), std::move(algebraic_overlap)};
}

/** Assign algebraic IDs after a native owned-first geometry layout is fixed.
 * Canonical owned maps exist transiently for integer owner/local-row queries;
 * no canonical 3D map or expanded owner table is retained by the handle.
 */
template<TpetraTypePack Pack>
void MeshHandle<Pack>::initialize_contiguous_native_maps(const Teuchos::RCP<const typename Pack::comm_type>& comm)
{
    const auto cells = make_contiguous_native_entity_maps(
        comm, num_owned_cells(), num_local_cells(), [&](size_t row) { return geometry_cell_lid(checked_local(row)); });
    const auto faces = make_contiguous_native_entity_maps(
        comm, num_owned_faces(), num_faces(), [&](size_t row) { return geometry_face_lid(checked_local(row)); });
    d_owned_cell_map = cells.first;
    d_overlap_cell_map = cells.second;
    d_owned_face_map = faces.first;
    d_overlap_face_map = faces.second;
    d_map_indexing = true;
    std::vector<global_ordinal_type> boundary;
    std::exception_ptr error;
    try
    {
        for (const auto& [id, batch] : d_boundary_batches)
        {
            static_cast<void>(id);
            for (const auto face : batch.face_lids)
                if (is_owned_face(face))
                    boundary.push_back(face_global_id(face));
        }
    }
    catch (...)
    {
        error = std::current_exception();
    }
    mesh_handle_detail::agree_contiguous_map(*comm, error);
    d_boundary_face_map = make_map(comm, boundary);
    d_indexer = indexer_type{};
}

} // namespace SimpleFluid
