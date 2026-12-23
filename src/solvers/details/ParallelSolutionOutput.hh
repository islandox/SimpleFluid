/** @file ParallelSolutionOutput.hh
 * @brief Publish one VTU piece per rank and a common PVTU index.
 */
#pragma once

#include "equations/BoussinesqModel.hh"
#include "io/VTUWriter.hh"
#include "parallel/CollectiveAgreement.hh"

#include <array>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace SimpleFluid::detail
{

template<class MakeWriter>
void write_parallel_solution(const Teuchos::Comm<int>& comm, const std::string& filename,
    const SolutionOutputOptions& options, MakeWriter make_writer);

} // namespace SimpleFluid::detail

#include "solvers/details/ParallelSolutionOutput.ipp"
