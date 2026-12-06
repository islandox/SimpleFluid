/** @file IF97LiquidProvider.hh
 * @brief Native batch evaluation of liquid IF97 properties.
 */
#pragma once

#include "materials/IF97Water.hh"
#include "materials/MaterialCAPI.h"

#include <cstddef>
#include <span>
#include <stdexcept>

namespace SimpleFluid
{

/** Evaluate each liquid state using the native IF97 phase and range checks. */
class IF97LiquidProvider
{
public:
    using properties_type = IF97Water::Properties;

    [[nodiscard]] constexpr std::size_t composition_count() const noexcept { return 0; }

    void evaluate_staged(std::span<const sf_material_input> inputs, std::span<properties_type> scratch) const
    {
        if (inputs.size() != scratch.size())
            throw std::invalid_argument("IF97 input and output counts differ.");
        for (std::size_t row = 0; row < inputs.size(); ++row)
        {
            const auto& input = inputs[row];
            if (input.composition_count != 0)
                throw std::invalid_argument("IF97 liquid water requires zero composition entries.");
            scratch[row] = IF97Water::liquid(input.temperature_kelvin, input.absolute_pressure_pascal);
        }
    }
};

} // namespace SimpleFluid
