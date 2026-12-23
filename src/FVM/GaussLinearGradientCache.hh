/**
 * @file GaussLinearGradientCache.hh
 * @brief  Reusable face-ordered Gauss geometry.
 */
#pragma once

#include "geometry/MeshConcepts.hh"
#include "utils/export_helper.hh"

#include "FVM/details/OperatorDetails.hh"
#include "geometry/GeometryEpoch.hh"
#include "geometry/MeshHandle.hh"
#include "geometry/MeshTraverse.hh"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <vector>

namespace SimpleFluid::FVM
{

/**
 * @brief Immutable-between-refreshes geometry for Gauss-linear reconstruction.
 *
 * Only mesh data are retained: boundary types and values are evaluated on each
 * application. Face order and interpolation arithmetic match the uncached
 * operator. Motion invalidates the cache until refresh(); topology changes
 * require a new cache. The ordered traversal plan is retained across geometry
 * refreshes and cache copies. Independent field evaluations may share a const
 * cache.
 */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType = MeshHandle<Pack>>
class SIMPLEFLUID_FVM_EXPORT GaussLinearGradientCache
{
public:
    using mesh_type = MeshType;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using boundary_location_type = detail::BoundaryFaceLocation<mesh_type>;
    using traverse_plan_type = MeshTraversePlan<mesh_type>;

    struct FaceGeometry
    {
        local_ordinal_type face_lid{};
        local_ordinal_type other_lid{};
        typename mesh_type::Vec3 area{};
        real_t cell_distance{};
        real_t other_distance{};
        real_t normal_distance{};
        boundary_location_type boundary{};
        bool interior = false;
    };

    struct Geometry
    {
        std::vector<size_t> offsets;
        std::vector<real_t> volumes;
        std::vector<FaceGeometry> faces;
    };

    /** Six native-ordered interior faces, without per-face boundary metadata. */
    struct StructuredInteriorRow
    {
        std::array<typename mesh_type::Vec3, 6> areas;
        std::array<real_t, 6> cell_distances;
        std::array<real_t, 6> other_distances;
        std::array<local_ordinal_type, 6> other_lids;
    };

    struct StructuredGeometry
    {
        std::optional<SimpleFluid::detail::StructuredTraverseLayout> layout;
        std::vector<real_t> volumes;
        // Low bit selects boundary rows; the remaining bits are the row index.
        std::vector<size_t> rows;
        std::vector<StructuredInteriorRow> interior;
        std::vector<std::array<FaceGeometry, 6>> boundary;
    };

    /** Cache-owned immutable topology shared by geometry snapshots and copies. */
    struct LayeredTopology
    {
        struct BoundaryFace
        {
            local_ordinal_type face_lid{}, other_lid{};
            boundary_location_type boundary{};
            bool interior = false;
        };
        std::shared_ptr<const traverse_plan_type> plan;
        std::vector<size_t> rows, interior_offsets, boundary_offsets;
        std::vector<local_ordinal_type> other_lids;
        std::vector<BoundaryFace> boundary;
        size_t storage_bytes() const noexcept
        {
            return sizeof(*this) + (rows.capacity() + interior_offsets.capacity()
                + boundary_offsets.capacity()) * sizeof(size_t)
                + other_lids.capacity() * sizeof(local_ordinal_type)
                + boundary.capacity() * sizeof(BoundaryFace);
        }
    };

    /** Variable-degree metric payload; topology is retained across refresh. */
    struct LayeredGeometry
    {
        struct BoundaryMetric
        {
            typename mesh_type::Vec3 area{};
            real_t cell_distance{}, other_distance{}, normal_distance{};
        };
        std::shared_ptr<const LayeredTopology> topology;
        std::vector<real_t> volumes;
        std::vector<typename mesh_type::Vec3> areas;
        std::vector<real_t> cell_distances, other_distances;
        std::vector<BoundaryMetric> boundary;
    };

    explicit GaussLinearGradientCache(SP<const mesh_type> mesh);

    const SP<const mesh_type>& mesh_ptr() const noexcept { return d_mesh; }
    std::uint64_t geometry_epoch() const noexcept { return d_geometry_epoch; }
    /** @brief Immutable topology schedule shared by refreshes and cache copies. */
    const traverse_plan_type& traverse_plan() const noexcept { return *d_traverse_plan; }

    void require_mesh(const mesh_type& mesh) const;

    /** Ordered compatibility view, materialized only when explicitly requested. */
    const Geometry& geometry() const;

    bool uses_layered_storage() const noexcept { return bool(d_snapshot->layered); }
    const LayeredGeometry* layered_geometry() const noexcept { return d_snapshot->layered.get(); }

    bool uses_structured_storage() const noexcept { return bool(d_snapshot->structured); }
    bool legacy_geometry_materialized() const noexcept
    { return d_snapshot->legacy_materialized.load(std::memory_order_acquire); }
    /** Native numerical allocation estimate, excluding a requested compatibility view. */
    size_t numerical_storage_bytes() const noexcept;
    /** Caller must validate the mesh before evaluating this immutable snapshot. */
    const StructuredGeometry* structured_geometry() const noexcept
    { return d_snapshot->structured.get(); }

    /** @brief Replace all cached geometry after a successful rebuild. */
    void refresh();

private:
    void build_layered_geometry(
        LayeredGeometry& geometry, const MeshTraverseExecution<mesh_type>& traversal) const;
    void fill_layered_geometry(LayeredGeometry& geometry) const;

    struct Snapshot
    {
        std::unique_ptr<StructuredGeometry> structured;
        std::unique_ptr<LayeredGeometry> layered;
        mutable Geometry geometry;
        mutable std::once_flag legacy_once;
        mutable std::atomic<bool> legacy_materialized{false};
    };

    SP<const mesh_type> d_mesh;
    std::shared_ptr<const traverse_plan_type> d_traverse_plan;
    std::vector<boundary_location_type> d_boundary_locations;
    std::shared_ptr<Snapshot> d_snapshot;
    std::uint64_t d_geometry_epoch = 0;
};

extern template class GaussLinearGradientCache<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;

} // namespace SimpleFluid::FVM

#include "FVM/GaussLinearGradientCache.ipp"
