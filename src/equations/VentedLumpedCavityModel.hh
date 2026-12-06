#pragma once

#include "equations/LumpedInnerCavityModel.hh"

#include <span>

namespace SimpleFluid
{
class VentedLumpedCavityDriver;

struct VentedLumpedCavityOptions
{
    real_t ambient_pressure = 101325.0;
    real_t ambient_temperature = 300.0;
    real_t dry_air_cp = 1005.0;
    real_t dry_air_gas_constant = 287.05;
    real_t minimum_temperature = 200.0;
    real_t maximum_temperature = 1000.0;
};

struct VentedLumpedCavityState
{
    real_t temperature = 300.0;
    real_t volume = 1.0;
};

struct VentedLumpedCavityStep
{
    VentedLumpedCavityState state;
    LumpedInnerCavityExchange exchange;
    real_t vent_mass_transfer = 0.0;     ///< kg, positive enters the cavity.
    real_t vent_enthalpy_transfer = 0.0; ///< J, positive enters; h = cp T.
    real_t volume_work = 0.0;           ///< J, p (V_new - V_old), positive done by gas.
    real_t mass_balance_residual = 0.0;
    real_t energy_balance_residual = 0.0; ///< U_new - U_old - Q - H_vent + work, J.
};

/** Ambient-pressure, perfectly mixed ideal dry air with a prescribed moving volume.
 * Backward Euler uses h frozen at the saved air temperature and implicit surface
 * temperature differences. Net vent inflow has ambient enthalpy; net outflow has
 * final cavity enthalpy. Thus H_new-H_old = dt Q + dm cp T_upwind, with
 * H = m cp T and U = H-pV. Surface heat rates are positive leaving the surface.
 * Water exchange and radiation are disabled. The caller owns all other gas and
 * liquid inventories. Scalar inputs require caller-owned MPI reductions.
 */
class VentedLumpedCavityModel
{
public:
    SIMPLEFLUID_EQUATIONS_EXPORT VentedLumpedCavityModel(
        VentedLumpedCavityOptions options, VentedLumpedCavityState state);
    const VentedLumpedCavityOptions& options() const noexcept { return d_options; }
    const VentedLumpedCavityState& state() const noexcept { return d_state; }
    SIMPLEFLUID_EQUATIONS_EXPORT void set_state(VentedLumpedCavityState state);
    real_t pressure() const noexcept { return d_options.ambient_pressure; }
    SIMPLEFLUID_EQUATIONS_EXPORT real_t dry_air_mass() const;
    SIMPLEFLUID_EQUATIONS_EXPORT real_t enthalpy() const;
    SIMPLEFLUID_EQUATIONS_EXPORT real_t internal_energy() const;

private:
    friend class VentedLumpedCavityDriver;

    struct PreparedStep
    {
        VentedLumpedCavityStep result;
        real_t time_step;
        real_t volume;
        real_t conductance = 0.0;
        real_t source = 0.0;
        real_t pv_r;
        real_t old_mass;
        real_t cp;
        real_t delta_h;
    };

    SIMPLEFLUID_EQUATIONS_LOCAL PreparedStep prepare_step(
        real_t time_step, real_t new_volume, std::span<const InnerCavitySurface> surfaces) const;
    SIMPLEFLUID_EQUATIONS_LOCAL real_t energy_residual(const PreparedStep& step, real_t temperature) const;
    SIMPLEFLUID_EQUATIONS_LOCAL VentedLumpedCavityStep evaluate_step(PreparedStep&& step, real_t temperature,
        std::span<const InnerCavitySurface> surfaces) const;
    void commit_step(VentedLumpedCavityState state) noexcept { d_state = state; }

    VentedLumpedCavityOptions d_options;
    VentedLumpedCavityState d_state;
};
} // namespace SimpleFluid
