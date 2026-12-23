/** @file GaussLinearRow.hh
 * @brief Face interpolation and ordered accumulation for one Gauss-linear cell.
 */
#pragma once

#include "dataclass/BoundaryConditions.hh"
#include "dataclass/vec3.hh"

#include <array>
#include <cstddef>
#include <stdexcept>

namespace SimpleFluid::FVM::detail
{

// Read the center once from the published overlap. Neighbors are sampled as
// their faces are visited, and the owned result is written before the next row.
template<class Scalar> struct GaussLinearRow
{
    Scalar center;
    vec3<Scalar> sum{};

    GaussLinearRow(const auto& values, auto cell) : center(values(cell, 0)) {}

    Scalar interior(const auto& values, auto other, auto cell_distance, auto other_distance) const
    {
        const auto total_distance = cell_distance + other_distance;
        return total_distance > Scalar{} ? (other_distance * center + cell_distance * values(other, 0)) / total_distance
                                         : Scalar{0.5} * (center + values(other, 0));
    }

    Scalar boundary(const auto& location, auto normal_distance, auto& condition, auto& value) const
    {
        if (!location.active)
            return center;
        const auto bc = condition(location.batch_id, location.in_batch_id);
        if (bc.type == BoundaryConditionType::Dirichlet)
            return value(location.batch_id, location.in_batch_id);
        if (bc.type == BoundaryConditionType::Neumann)
            return center + static_cast<Scalar>(bc.value) * static_cast<Scalar>(normal_distance());
        throw std::invalid_argument("Gauss-linear scalar gradients support only Dirichlet and Neumann boundaries.");
    }

    void add(const auto& area, Scalar value) { sum = sum + area * value; }

    void write(auto& output, auto cell, Scalar volume) const
    {
        const auto gradient = sum / volume;
        output(cell, 0) = gradient.x;
        output(cell, 1) = gradient.y;
        output(cell, 2) = gradient.z;
    }
};

// Keep vector interpolation and reciprocal-volume scaling in their original
// operation order. Each tensor row is the gradient of one field component.
template<class Scalar> struct GaussLinearRow<vec3<Scalar>>
{
    using Vec = vec3<Scalar>;
    Vec center;
    std::array<Vec, 3> sum{};

    GaussLinearRow(const auto& values, auto cell) : center{values(cell, 0), values(cell, 1), values(cell, 2)} {}

    Vec interior(const auto& values, auto other, auto cell_distance, auto other_distance) const
    {
        const Vec neighbor{values(other, 0), values(other, 1), values(other, 2)};
        const auto total_distance = cell_distance + other_distance;
        return total_distance > Scalar{} ? (center * other_distance + neighbor * cell_distance) / total_distance
                                         : (center + neighbor) / Scalar{2};
    }

    Vec boundary(const auto& location, auto, auto& value) const
    {
        if (!location.active)
            return center;
        return value(location.batch_id, location.in_batch_id);
    }

    void add(const auto& area, const Vec& value)
    {
        for (size_t component = 0; component < 3; ++component)
            sum[component] = sum[component] + area * value.component(component);
    }

    void write(auto& output, auto cell, Scalar volume) const
    {
        const auto inverse_volume = Scalar{1} / volume;
        for (size_t component = 0; component < 3; ++component)
        {
            const auto gradient = sum[component] * inverse_volume;
            output(cell, component * 3) = gradient.x;
            output(cell, component * 3 + 1) = gradient.y;
            output(cell, component * 3 + 2) = gradient.z;
        }
    }
};

} // namespace SimpleFluid::FVM::detail
