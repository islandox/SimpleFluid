/**
 * @file PressureVelocityCoupling.hh
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Runtime switches for pressure-velocity coupling.
 * @version 0.1
 * @date 2026-06-21
 *
 * @copyright Copyright (c) 2026
 *
 */
#pragma once

#include <stdexcept>
#include <string_view>

namespace SimpleFluid
{

/**
 * @brief Available pressure-velocity coupling drivers.
 */
enum class PressureVelocityCoupling
{
    SIMPLE,        ///< Steady segregated SIMPLE iterations.
    PISO,          ///< Transient PISO pressure corrections.
    PIMPLE,        ///< Outer PIMPLE iterations with pressure corrections.
    CoupledKrylov, ///< Monolithic coupled Krylov solve.
    CoupledNonlinear ///< Nonlinear coupled solve with an optional backend.
};

/**
 * @brief Parse the pressure-velocity coupling switch used by input files.
 */
inline PressureVelocityCoupling
pressure_velocity_coupling_from_string(std::string_view value)
{
    if (value == "SIMPLE" || value == "simple")
    {
        return PressureVelocityCoupling::SIMPLE;
    }
    if (value == "PISO" || value == "piso")
    {
        return PressureVelocityCoupling::PISO;
    }
    if (value == "PIMPLE" || value == "pimple")
    {
        return PressureVelocityCoupling::PIMPLE;
    }
    if (value == "coupledKrylov" || value == "CoupledKrylov"
        || value == "coupledkrylov")
    {
        return PressureVelocityCoupling::CoupledKrylov;
    }
    if (value == "coupledNonlinear" || value == "CoupledNonlinear" || value == "couplednonlinear")
    {
        return PressureVelocityCoupling::CoupledNonlinear;
    }

    throw std::invalid_argument(
        "Unknown pressure-velocity coupling; expected SIMPLE, PISO, PIMPLE, "
        "coupledKrylov, or coupledNonlinear.");
}

/**
 * @brief Return the input-file spelling for a pressure-velocity coupling mode.
 */
inline std::string_view
to_string(PressureVelocityCoupling coupling)
{
    switch (coupling)
    {
        case PressureVelocityCoupling::SIMPLE: return "SIMPLE";
        case PressureVelocityCoupling::PISO:   return "PISO";
        case PressureVelocityCoupling::PIMPLE: return "PIMPLE";
        case PressureVelocityCoupling::CoupledKrylov:
            return "coupledKrylov";
        case PressureVelocityCoupling::CoupledNonlinear:
            return "coupledNonlinear";
    }

    throw std::invalid_argument("Unknown PressureVelocityCoupling value.");
}

} // namespace SimpleFluid
