/** @file LowMachEqmomTypes.hh
 * @brief Sectional EQMOM selection and conservative face packets shared by both solver entry points.
 */
#pragma once

#include "MoM/quadratures/EqmomMoments.hh"

#include <array>
#include <cstdint>
#include <vector>

namespace SimpleFluid::Reacting
{
enum class EqmomTransportScheme : std::uint32_t
{
    NativeImplicit,
    KineticEuler,
    RealizableLinearSSPRK2,
    TvdMc
};

/** Physical convention at a named, outward-only upper cap. */
enum class EqmomEscapePolicy : std::uint32_t
{
    CapillaryFree, ///< Require a common gas and carrier pressure.
    IntactBubbles  ///< Export the actual gas state, including any internal Laplace pressure.
};

struct EqmomSolverPacket
{
    std::vector<double> species_moles;
    EqmomExpandedMoments moments;
    double internal_energy_J = 0, material_volume_m3 = 0, mass_kg = 0;
    std::array<double, 3> momentum{}, drift_momentum{};
    bool operator==(const EqmomSolverPacket&) const = default;
};

struct EqmomSolverFace
{
    EqmomSolverPacket forward, backward; ///< Integrated in canonical owner orientation.
    bool operator==(const EqmomSolverFace&) const = default;
};
} // namespace SimpleFluid::Reacting
