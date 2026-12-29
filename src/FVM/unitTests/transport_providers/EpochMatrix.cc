/** @file EpochMatrix.cc
 * @brief Implementation provider for the symbolic-plan fixture's custom mesh.
 */
#include "FVM/details/transport/AssemblyPreparation.tcc"
#include "TestMeshes.hh"

namespace SimpleFluid::FVM::detail
{
using Pack = DefaultTpetraTypes;
using EpochMesh = test::transport_providers::EpochMesh;
using Row = StoredTransportMatrixRow<Pack>;

template bool StoredTransportSymbolicPlan<Pack>::matches<EpochMesh>(
    const EpochMesh&, const Teuchos::RCP<Pack::matrix_type>&, const std::vector<Row>&) const;
template StoredPreparedTransportMatrix<Pack> prepare_stored_transport_matrix<Pack, EpochMesh>(const EpochMesh&,
    Teuchos::RCP<Pack::matrix_type>, size_t, const std::vector<Row>&, StoredTransportSymbolicPlan<Pack>*);
template Teuchos::RCP<Pack::matrix_type> finish_stored_transport_matrix<Pack, EpochMesh>(const EpochMesh&,
    Teuchos::RCP<Pack::matrix_type>, size_t, const std::vector<Row>&, StoredTransportSymbolicPlan<Pack>*);

using FailingPack = test::transport_providers::FailingPlanPack;
using FailingRow = StoredTransportMatrixRow<FailingPack>;
template Teuchos::RCP<FailingPack::matrix_type> finish_stored_transport_matrix<FailingPack, EpochMesh>(const EpochMesh&,
    Teuchos::RCP<FailingPack::matrix_type>, size_t, const std::vector<FailingRow>&,
    StoredTransportSymbolicPlan<FailingPack>*);
} // namespace SimpleFluid::FVM::detail
