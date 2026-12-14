/** @file TestIndexTypes.hh
 *  @brief Test ID types shared with the explicit indexer provider.
 */
#pragma once

#include "geometry/mesh/LocalGlobalIndexer.hh"
#include "geometry/mesh/OrthogonalIndexer.hh"
#include "geometry/mesh/OrthogonalLocalGlobalIndexer.hh"

#include <compare>

namespace SimpleFluid::test::local_global_indexer
{

using IndexTypes = SimpleFluid::MeshIndexTypes<long long, long long, long long, int, long long>;
using Indexer = SimpleFluid::Meshes::LocalGlobalIndexer<IndexTypes>;
using OrthogonalIndexer = SimpleFluid::Meshes::OrthogonalIndexer;
using TypedIndexTypes = SimpleFluid::MeshIndexTypes<OrthogonalIndexer::CellID, OrthogonalIndexer::FaceID,
    OrthogonalIndexer::NodeID, int, long long>;
using TypedIndexer = SimpleFluid::Meshes::LocalGlobalIndexer<TypedIndexTypes>;
using OrthogonalBlockIndexTypes = SimpleFluid::Meshes::OrthogonalMeshIndexTypePack<int, long long>;
using OrthogonalBlockIndexer = SimpleFluid::Meshes::LocalGlobalIndexer<OrthogonalBlockIndexTypes>;

/**
 * @brief Strongly typed integer ID used to test distinct ID domains.
 * @tparam Tag Empty type distinguishing an entity-ID domain.
 */
template<class Tag> struct StrongID
{
    int value = 0;

    constexpr auto operator<=>(const StrongID&) const = default;
};

/** @brief Type tag for local cell identifiers. */
struct LocalCellTag;
/** @brief Type tag for local face identifiers. */
struct LocalFaceTag;
/** @brief Type tag for local node identifiers. */
struct LocalNodeTag;
/** @brief Type tag for global cell identifiers. */
struct GlobalCellTag;
/** @brief Type tag for global face identifiers. */
struct GlobalFaceTag;
/** @brief Type tag for global node identifiers. */
struct GlobalNodeTag;

using LocalCellID = StrongID<LocalCellTag>;
using LocalFaceID = StrongID<LocalFaceTag>;
using LocalNodeID = StrongID<LocalNodeTag>;
using GlobalCellID = StrongID<GlobalCellTag>;
using GlobalFaceID = StrongID<GlobalFaceTag>;
using GlobalNodeID = StrongID<GlobalNodeTag>;
using DistinctIndexTypes = SimpleFluid::MeshIndexTypes<GlobalCellID, GlobalFaceID, GlobalNodeID, int, long long,
    LocalCellID, LocalFaceID, LocalNodeID>;
using DistinctIndexer = SimpleFluid::Meshes::LocalGlobalIndexer<DistinctIndexTypes>;

} // namespace SimpleFluid::test::local_global_indexer
