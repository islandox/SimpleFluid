/**
 * @file BelosLinearSolver.cc
 * @brief Explicit template instantiation for the Belos linear solver wrapper.
 */
#include "solvers/BelosLinearSolver.hh"
#include "solvers/BelosLinearSolver.tcc"
#include "solvers/details/belos/BatchedKrylov.tcc"
#include "solvers/details/belos/BatchedPCG.tcc"
#include "solvers/details/belos/BatchedBiCGStab.tcc"
#include "solvers/details/belos/ColumnAcceptance.tcc"
#include "solvers/details/belos/DefectCorrection.tcc"
#include "solvers/details/belos/BatchPreparation.tcc"
#include "solvers/details/belos/BelosBatchSolve.tcc"
#include "solvers/details/belos/NativeBatchSolve.tcc"
#include "solvers/details/belos/PreconditionerSetup.tcc"
#include "solvers/details/belos/ResidualEvaluation.tcc"

namespace SimpleFluid
{
template class BelosLinearSolver<DefaultTpetraTypes>;
}
