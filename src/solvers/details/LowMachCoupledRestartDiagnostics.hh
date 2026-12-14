/** @file LowMachCoupledRestartDiagnostics.hh
 * @brief Private wire codecs for the diagnostics carried by v14 solver shards.
 */
#pragma once

#include "geometry/MeshMotionModel.hh"
#include "solvers/ReactingMixtureCoupler.hh"
#include "solvers/details/LowMachCoupledRestartIo.hh"
#include "solvers/details/LowMachTurbulence.hh"

#include <cstddef>
#include <memory>

namespace SimpleFluid::Reacting::coupled_restart_detail
{
SIMPLEFLUID_SOLVERS_LOCAL void write_qbmm_balances(
    coupled_restart_io::Writer& w, const LowMachMixtureSolver::QbmmBalances& balances);
SIMPLEFLUID_SOLVERS_LOCAL LowMachMixtureSolver::QbmmBalances read_qbmm_balances(
    coupled_restart_io::Reader& r, const LowMachMixtureSolver::Diagnostics& diagnostics, const SpeciesCatalog& catalog);
SIMPLEFLUID_SOLVERS_LOCAL void write_qbmm_controller(
    coupled_restart_io::Writer& w, const ReactingMixtureCoupler::Diagnostics& diagnostics);
SIMPLEFLUID_SOLVERS_LOCAL std::shared_ptr<const ReactingMixtureCoupler::Diagnostics> read_qbmm_controller(
    coupled_restart_io::Reader& r, const LowMachMixtureSolver::Diagnostics& flow, std::size_t phases);

SIMPLEFLUID_SOLVERS_LOCAL void write_motion_diagnostics(
    coupled_restart_io::Writer& w, const MeshMotionDiagnostics& diagnostics);
SIMPLEFLUID_SOLVERS_LOCAL MeshMotionDiagnostics read_motion_diagnostics(coupled_restart_io::Reader& r);

SIMPLEFLUID_SOLVERS_LOCAL void write_turbulence_candidate(
    coupled_restart_io::Writer& w, const turbulence_detail::Candidate& candidate);
SIMPLEFLUID_SOLVERS_LOCAL std::shared_ptr<const turbulence_detail::Candidate> read_turbulence_candidate(
    coupled_restart_io::Reader& r, std::size_t owned_cells);

SIMPLEFLUID_SOLVERS_LOCAL void write_global_diagnostics(
    coupled_restart_io::Writer& w, const LowMachMixtureSolver::Diagnostics& diagnostics);
SIMPLEFLUID_SOLVERS_LOCAL LowMachMixtureSolver::Diagnostics read_global_diagnostics(
    coupled_restart_io::Reader& r, std::size_t phases, std::size_t species);

SIMPLEFLUID_SOLVERS_LOCAL void write_vessel_face_receipts(
    coupled_restart_io::Writer& w, const LowMachMixtureSolver::Diagnostics& diagnostics);
SIMPLEFLUID_SOLVERS_LOCAL void read_vessel_face_receipts(
    coupled_restart_io::Reader& r, LowMachMixtureSolver::Diagnostics& diagnostics, std::size_t owned_faces);
} // namespace SimpleFluid::Reacting::coupled_restart_detail
