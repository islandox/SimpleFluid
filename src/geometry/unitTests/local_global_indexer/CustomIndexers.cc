/** @file CustomIndexers.cc
 *  @brief Explicit providers for the test-specific typed index packs.
 */
#include "TestIndexTypes.hh"
#include "geometry/mesh/LocalGlobalIndexer.tcc"

namespace SimpleFluid::Meshes
{
using namespace test::local_global_indexer;

// Non-integral IDs use only the explicit mapping constructors.
template LocalGlobalIndexer<TypedIndexTypes>::LocalGlobalIndexer(std::vector<TypedIndexer::CellMapping>,
    std::vector<TypedIndexer::CellMapping>, std::vector<TypedIndexer::FaceMapping>,
    std::vector<TypedIndexer::FaceMapping>, std::vector<TypedIndexer::NodeMapping>,
    std::vector<TypedIndexer::NodeMapping>);

template LocalGlobalIndexer<DistinctIndexTypes>::LocalGlobalIndexer(std::vector<DistinctIndexer::CellMapping>,
    std::vector<DistinctIndexer::CellMapping>, std::vector<DistinctIndexer::FaceMapping>,
    std::vector<DistinctIndexer::FaceMapping>, std::vector<DistinctIndexer::NodeMapping>);

template LocalGlobalIndexer<DistinctIndexTypes>::LocalGlobalIndexer(std::vector<DistinctIndexer::CellMapping>,
    std::vector<DistinctIndexer::CellMapping>, std::vector<DistinctIndexer::FaceMapping>,
    std::vector<DistinctIndexer::FaceMapping>, std::vector<DistinctIndexer::NodeMapping>,
    std::vector<DistinctIndexer::NodeMapping>);
} // namespace SimpleFluid::Meshes
