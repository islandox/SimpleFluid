/** @file ReferenceFields.cc
 * @brief Stored-field provider for the generic transport reference mesh.
 */
#include "TestMeshes.hh"
#include "fields/FieldStored.tcc"

namespace SimpleFluid
{
namespace
{
using Pack = DefaultTpetraTypes;
using Mesh = test::transport_providers::ReferenceHandle;
using ScalarCell = ScalarCellFieldStored<Pack, Mesh>;
using VectorCell = VectorCellFieldStored<Pack, Mesh>;
using TensorCell = TensorCellFieldStored<Pack, Mesh>;
using ScalarFace = ScalarFaceFieldStored<Pack, Mesh>;
} // namespace

template ScalarCell::FieldStored(ScalarCell::descriptor_type, SP<const Mesh>, bool);
template VectorCell::FieldStored(VectorCell::descriptor_type, SP<const Mesh>, bool);
// Momentum stress owns a tensor gradient when the caller supplies no workspace.
template TensorCell::FieldStored(TensorCell::descriptor_type, SP<const Mesh>, bool);
template ScalarFace::FieldStored(ScalarFace::descriptor_type, SP<const Mesh>, bool);
} // namespace SimpleFluid
