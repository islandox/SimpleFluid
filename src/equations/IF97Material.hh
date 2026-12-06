/** @file IF97Material.hh
 * @brief Adapters from optional IF97 water to existing material fields.
 */
#pragma once

#include "equations/MaterialFieldUpdater.hh"
#include "materials/IF97LiquidProvider.hh"

#include <cmath>
#include <stdexcept>

namespace SimpleFluid
{

/** Uniform physical coefficients at a liquid-water reference state in SI. */
inline BoussinesqModelOptions if97_liquid_model_options(double temperature, double absolute_pressure)
{
    return material_model_options(IF97LiquidProvider{}, temperature, absolute_pressure);
}

/**
 * Make a pure-liquid material updater at a prescribed absolute pressure [Pa].
 * Temperature comes from the context in Kelvin. Gauge pressure is deliberately
 * unused: this is an isobaric material closure for the Boussinesq solver.
 * Install before free-surface initialization and do not combine with a
 * MaterialFeedbackModel that would overwrite density/viscosity. If buoyancy
 * uses these densities, set model_options.density_feedback_enabled = true.
 * The callback performs no communication; MaterialPropertyFields::update()
 * owns collective validation and ghost synchronization. All local states
 * are evaluated before publishing any values on this rank.
 * The current planarALE solver rejects user callbacks, including this one.
 */
template<TpetraTypePack Pack = DefaultTpetraTypes, SimpleFluid::MeshType MeshType = MeshHandle<Pack>>
auto make_if97_liquid_material_updater(double absolute_pressure) ->
    typename MaterialPropertyFields<Pack, MeshType>::updater_type
{
    // Validate the pressure independently of any mesh/temperature state.
    if (!std::isfinite(absolute_pressure) || absolute_pressure <= 0.0)
        throw std::invalid_argument("IF97 material absolute pressure must be finite and positive [Pa].");
    if (absolute_pressure < 611.213 || absolute_pressure > 1.0e8)
        throw std::out_of_range("IF97 material absolute pressure must be in 611.213..1e8 Pa.");
    return material_updater_detail::make_context_material_field_updater<Pack, MeshType>(
        IF97LiquidProvider{}, IsobaricMaterialState{absolute_pressure, {}});
}

} // namespace SimpleFluid
