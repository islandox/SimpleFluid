/**
 * @file BoundaryConditions.hh
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Boundary-condition types shared by assembly and physical equations.
 * @version 0.1
 * @date 2026-05-28
 *
 * @copyright Copyright (c) 2026
 *
 */
#pragma once

#include "dataclass/typedefs.hh"
#include "dataclass/vec3.hh"

#include <cstdint>
#include <string>
#include <unordered_map>

namespace SimpleFluid
{

/**
 * @brief Enumeration of supported boundary condition types.
 */
enum class BoundaryConditionType : std::uint8_t
{
    Dirichlet = 0, ///< Prescribed field value.
    Neumann   = 1, ///< Prescribed outward-normal gradient.
    NoSlip    = 2, ///< Zero velocity at a solid wall.
    Robin     = 3, ///< Mixed value/gradient condition.
    Periodic  = 4, ///< Periodically paired boundary.
    Slip      = 5  ///< Zero normal velocity with free tangential motion.
};

/**
 * @brief Stores a single boundary condition with type and value.
 */
struct BoundaryCondition
{
    BoundaryConditionType type = BoundaryConditionType::Neumann;
    real_t value = 0.0;
    real_t robin_coefficient = 0.0; ///< Scalar Robin: dT/dn = r (value - T_face), r in 1/m.
};

/**
 * @brief Stores a vector boundary condition for velocity fields.
 */
struct VectorBoundaryCondition
{
    BoundaryConditionType type = BoundaryConditionType::Neumann;
    vec3<real_t> value{};
    real_t robin_coefficient = 0.0; // Used only for Robin conditions
};

using BoundaryConditionMap = std::unordered_map<std::string, BoundaryCondition>;
using VectorBoundaryConditionMap = std::unordered_map<std::string, VectorBoundaryCondition>;

/**
 * @brief Scalar boundary conditions used by two-equation turbulence models.
 *
 * Missing entries use the transport-equation default of homogeneous Neumann.
 * Turbulence scalar equations accept Dirichlet and Neumann conditions only.
 */
struct TurbulenceBoundaryConditionSet
{
    BoundaryConditionMap turbulent_kinetic_energy;
    BoundaryConditionMap dissipation_rate;
    BoundaryConditionMap specific_dissipation_rate;
};

enum class ConvectionCorrelation
{
    Constant,
    ChurchillChuVerticalPlate,
    ChurchillBernsteinCylinder
};

/**
 * @brief Exterior heat loss q_out = h (T_surface - T_ambient).
 *
 * Ambient properties are caller-supplied film-temperature values, distinct
 * from the material inside the modeled domain. Correlations return a mean
 * coefficient, used facewise with the specified full height or diameter.
 * No material-property law, geometry inference, or mixed-convection blend
 * is implied. See docs/modeling/exterior_convection.md for applicability.
 */
struct ConvectionBoundary
{
    ConvectionCorrelation correlation = ConvectionCorrelation::Constant;
    real_t ambient_temperature = 300.0;      ///< K
    real_t heat_transfer_coefficient = 0.0;  ///< Constant h, W/(m^2 K)
    real_t characteristic_length = 1.0;      ///< Plate height or cylinder diameter, m
    real_t fluid_thermal_conductivity = 0.0; ///< Exterior fluid k, W/(m K)
    real_t kinematic_viscosity = 0.0;        ///< Exterior fluid nu, m^2/s
    real_t thermal_diffusivity = 0.0;        ///< Exterior fluid alpha, m^2/s
    real_t thermal_expansion = 0.0;          ///< Exterior fluid beta, 1/K
    real_t gravity = 9.80665;                ///< Magnitude, m/s^2
    real_t free_stream_speed = 0.0;          ///< Crossflow speed, m/s

    bool operator==(const ConvectionBoundary&) const = default;
};

using ConvectionBoundaryMap = std::unordered_map<std::string, ConvectionBoundary>;

/**
 * @brief Collection of boundary conditions for all fluid unknowns.
 */
struct BoundaryConditionSet
{
    BoundaryConditionMap temperature; ///< Dirichlet K; Neumann K/m.
    VectorBoundaryConditionMap velocity;
    BoundaryConditionMap pressure; ///< Dirichlet Pa; Neumann Pa/m.
    TurbulenceBoundaryConditionSet turbulence;
    ConvectionBoundaryMap convection; ///< Physical temperature only; exclusive with temperature on a patch.
};

} // namespace SimpleFluid
