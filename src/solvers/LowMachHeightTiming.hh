/** @file LowMachHeightTiming.hh
 * @brief Optional rank-local work accumulated over one vented flow preview.
 */
#pragma once

#include "solvers/LinearSolveWork.hh"

namespace SimpleFluid::Reacting
{
/** Inclusive wall seconds on the calling rank. Substage times and solver work
 * are already included in their parent intervals. No timing reduction is performed.
 */
struct LowMachHeightTiming
{
    double elevation = 0.; ///< Trial cap elevation [m].
    int correctors = 0, source_evaluations = 0, refinements = 0;
    bool warm_started = false;
    double total_seconds = 0., geometry_seconds = 0., corrector_seconds = 0.;
    double transport_seconds = 0., source_seconds = 0., thermo_seconds = 0.;
    double momentum_seconds = 0., projection_seconds = 0.;
    double carrier_assembly_seconds = 0., carrier_repair_seconds = 0., eqmom_transport_seconds = 0.;
    double eqmom_source_seconds = 0., fourier_seconds = 0.; ///< Sectional sources and Fourier face stages.
    double fourier_correction_seconds = 0.;                 ///< Implicit guess correction outside the source interval.
    double momentum_assembly_seconds = 0.;
    LinearSolveWork carrier{}, momentum{}, pressure{};
};
} // namespace SimpleFluid::Reacting
