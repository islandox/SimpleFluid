#include "parallel/MPI_interface.hh"

namespace SimpleFluid::MPIInterfaceTestSupport
{

const my_mpi::Comm* communicator_address()
{
    return &my_mpi::comm;
}

void set_communicator(my_mpi::Comm communicator)
{
    my_mpi::set_comm(communicator);
}

} // namespace SimpleFluid::MPIInterfaceTestSupport
