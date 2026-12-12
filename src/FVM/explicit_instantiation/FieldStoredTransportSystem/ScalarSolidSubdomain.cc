/** @file ScalarSolidSubdomain.cc
 * @brief Individual compiled transport factory overloads.
 */
#include "FVM/TransportSystemFactory.tcc"
#include "FVM/details/TransportSystemFactory.tcc"
#include "FVM/details/transport/AssemblyPreparation.tcc"
#include "FVM/details/transport/NonOrthogonalAssembly.tcc"
#include "FVM/details/transport/BasicScalarAssembly.tcc"
#include "geometry/SolidSubdomain.hh"

namespace SimpleFluid::FVM
{
namespace
{
using Pack = DefaultTpetraTypes;
using Mesh = SolidSubdomain<Pack>;
using Factory = TransportSystemFactory<Pack, Mesh>;
} // namespace

template TransportSystem<Pack> Factory::assemble(
    Factory::ScalarTerms, Factory::ScalarBoundary, Factory::ScalarOptions, Factory::ScalarContext);

namespace detail
{
template TransportSystem<Pack> assemble_stored_scalar<Pack, Mesh>(
    Factory::ScalarTerms, Factory::ScalarBoundary, Factory::ScalarOptions, Factory::ScalarContext);

template TransportSystem<Pack> assemble_stored_corrected_scalar<Pack, Mesh>(
    Factory::ScalarTerms, Factory::ScalarBoundary, Factory::ScalarOptions, Factory::ScalarContext);
} // namespace detail
} // namespace SimpleFluid::FVM
