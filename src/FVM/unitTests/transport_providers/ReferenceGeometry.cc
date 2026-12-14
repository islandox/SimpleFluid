/** @file ReferenceGeometry.cc
 * @brief Geometry and ALE implementation provider for the generic reference mesh.
 */
#include "FVM/ALEControlVolumeState.tcc"
#include "TestMeshes.hh"
#include "geometry/MeshTraverse.tcc"
#include "geometry/details/MeshTraverseAccess.tcc"

namespace SimpleFluid
{
template class MeshTraversePlan<test::transport_providers::ReferenceHandle>;

namespace detail
{
using Reference = test::transport_providers::ReferenceHandle;
template std::optional<StructuredTraverseLayout> TraverseAccess<Reference, Reference>::structured_layout() const;
template std::shared_ptr<const LayeredTraverseLayout> TraverseAccess<Reference, Reference>::layered_layout() const;
} // namespace detail
} // namespace SimpleFluid
namespace SimpleFluid::FVM
{
template class TransportGeometryCache<test::transport_providers::ReferenceHandle>;
template void ALEControlVolumeState::validate(const test::transport_providers::ReferenceHandle&) const;
} // namespace SimpleFluid::FVM
