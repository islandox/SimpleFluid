/**
 * @file PlanarVesselVolumeMap.cc
 * @brief Bounded analytic and tabulated planar vessel geometry.
 */
#include "equations/PlanarFreeSurfaceClosure.hh"
#include "equations/details/PlanarFreeSurfaceInternal.hh"
#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace SimpleFluid
{
namespace
{
using detail::planar_free_surface::finite_positive;

[[nodiscard]] std::string range_error(std::string_view quantity, real_t requested, real_t lower, real_t upper)
{
    std::ostringstream message;
    message << "Vessel " << quantity << " " << requested << " is outside the supported range [" << lower << ", "
            << upper << "].";
    return message.str();
}
} // namespace

VesselVolumeMap::VesselVolumeMap(FreeSurfaceRangePolicy range_policy) noexcept : d_range_policy(range_policy) {}

VesselRangeEvaluation VesselVolumeMap::boundAndEvaluate(real_t requested, real_t lower, real_t upper,
    std::string_view quantity, const std::function<real_t(real_t)>& evaluator) const
{
    if (!std::isfinite(requested))
    {
        throw std::invalid_argument("Vessel " + std::string(quantity) + " must be finite.");
    }
    VesselRangeEvaluation result;
    result.requested = requested;
    result.accepted = requested;
    if (requested < lower)
    {
        if (d_range_policy == FreeSurfaceRangePolicy::Error)
        {
            throw std::out_of_range(range_error(quantity, requested, lower, upper));
        }
        result.accepted = lower;
        result.underflow = lower - requested;
    }
    else if (requested > upper)
    {
        if (d_range_policy == FreeSurfaceRangePolicy::Error)
        {
            throw std::out_of_range(range_error(quantity, requested, lower, upper));
        }
        result.accepted = upper;
        result.overflow = requested - upper;
    }
    result.value = evaluator(result.accepted);
    if (!std::isfinite(result.value))
    {
        throw std::runtime_error("Vessel map produced a non-finite " + std::string(quantity) + " result.");
    }
    d_last_range_evaluation = result;
    return result;
}

VesselRangeEvaluation VesselVolumeMap::evaluateVolumeBelow(real_t height) const
{
    return boundAndEvaluate(height, bottomElevation(), topElevation(), "height",
        [this](real_t bounded_height) { return volumeBelowInRange(bounded_height); });
}

VesselRangeEvaluation VesselVolumeMap::evaluateLevelForVolume(real_t volume) const
{
    return boundAndEvaluate(volume, 0.0, totalUsableVolume(), "volume",
        [this](real_t bounded_volume) { return levelForVolumeInRange(bounded_volume); });
}

real_t VesselVolumeMap::volumeBelow(real_t height) const
{
    return evaluateVolumeBelow(height).value;
}

real_t VesselVolumeMap::areaAt(real_t height) const
{
    return boundAndEvaluate(height, bottomElevation(), topElevation(), "height for area",
        [this](real_t bounded_height) { return areaAtInRange(bounded_height); })
        .value;
}

real_t VesselVolumeMap::levelForVolume(real_t volume) const
{
    return evaluateLevelForVolume(volume).value;
}

FreeSurfaceRangePolicy VesselVolumeMap::rangePolicy() const noexcept
{
    return d_range_policy;
}

const VesselRangeEvaluation& VesselVolumeMap::lastRangeEvaluation() const noexcept
{
    return d_last_range_evaluation;
}

ConstantAreaVesselVolumeMap::ConstantAreaVesselVolumeMap(
    real_t bottom_elevation, real_t top_elevation, real_t cross_section_area, FreeSurfaceRangePolicy range_policy)
    : VesselVolumeMap(range_policy), d_bottom_elevation(bottom_elevation), d_top_elevation(top_elevation),
      d_cross_section_area(cross_section_area)
{
    if (!std::isfinite(d_bottom_elevation) || !std::isfinite(d_top_elevation) ||
        !(d_top_elevation > d_bottom_elevation))
    {
        throw std::invalid_argument("Constant-area vessel elevations must be finite and strictly increasing.");
    }
    if (!finite_positive(d_cross_section_area))
    {
        throw std::invalid_argument("Constant-area vessel cross-section area must be finite and positive.");
    }
    if (!std::isfinite(totalUsableVolume()))
    {
        throw std::overflow_error("Constant-area vessel usable volume is not finite.");
    }
}

real_t ConstantAreaVesselVolumeMap::bottomElevation() const noexcept
{
    return d_bottom_elevation;
}

real_t ConstantAreaVesselVolumeMap::topElevation() const noexcept
{
    return d_top_elevation;
}

real_t ConstantAreaVesselVolumeMap::totalUsableVolume() const noexcept
{
    return d_cross_section_area * (d_top_elevation - d_bottom_elevation);
}

real_t ConstantAreaVesselVolumeMap::volumeBelowInRange(real_t height) const
{
    return d_cross_section_area * (height - d_bottom_elevation);
}

real_t ConstantAreaVesselVolumeMap::areaAtInRange(real_t) const
{
    return d_cross_section_area;
}

real_t ConstantAreaVesselVolumeMap::levelForVolumeInRange(real_t volume) const
{
    return d_bottom_elevation + volume / d_cross_section_area;
}

TabulatedVesselVolumeMap::TabulatedVesselVolumeMap(
    ArrReal heights, ArrReal volumes, FreeSurfaceRangePolicy range_policy)
    : VesselVolumeMap(range_policy), d_heights(std::move(heights)), d_volumes(std::move(volumes))
{
    if (d_heights.size() < 2 || d_heights.size() != d_volumes.size())
    {
        throw std::invalid_argument(
            "Tabulated vessel height and volume tables must have the same size of at least two.");
    }
    for (size_t index = 0; index < d_heights.size(); ++index)
    {
        if (!std::isfinite(d_heights[index]) || !std::isfinite(d_volumes[index]))
        {
            throw std::invalid_argument("Tabulated vessel height and volume values must be finite.");
        }
        if (index > 0 && !(d_heights[index] > d_heights[index - 1]))
        {
            throw std::invalid_argument("Tabulated vessel heights must be strictly increasing.");
        }
        if (index > 0 && d_volumes[index] < d_volumes[index - 1])
        {
            throw std::invalid_argument("Tabulated vessel volumes must be nondecreasing.");
        }
    }
    if (d_volumes.front() != 0.0)
    {
        throw std::invalid_argument("Tabulated vessel volume at the bottom elevation must be zero.");
    }
    if (!(d_volumes.back() > 0.0))
    {
        throw std::invalid_argument("Tabulated vessel usable volume must be positive.");
    }
}

real_t TabulatedVesselVolumeMap::bottomElevation() const noexcept
{
    return d_heights.front();
}

real_t TabulatedVesselVolumeMap::topElevation() const noexcept
{
    return d_heights.back();
}

real_t TabulatedVesselVolumeMap::totalUsableVolume() const noexcept
{
    return d_volumes.back();
}

size_t TabulatedVesselVolumeMap::heightSegment(real_t height) const
{
    if (height >= d_heights.back())
    {
        return d_heights.size() - 2;
    }
    const auto upper = std::upper_bound(d_heights.begin(), d_heights.end(), height);
    return static_cast<size_t>(std::distance(d_heights.begin(), upper) - 1);
}

size_t TabulatedVesselVolumeMap::volumeSegment(real_t volume) const
{
    if (volume >= d_volumes.back())
    {
        return d_volumes.size() - 2;
    }
    const auto upper = std::upper_bound(d_volumes.begin(), d_volumes.end(), volume);
    return static_cast<size_t>(std::distance(d_volumes.begin(), upper) - 1);
}

real_t TabulatedVesselVolumeMap::volumeBelowInRange(real_t height) const
{
    if (height == d_heights.front())
    {
        return d_volumes.front();
    }
    if (height == d_heights.back())
    {
        return d_volumes.back();
    }
    const auto lower = heightSegment(height);
    const auto fraction = (height - d_heights[lower]) / (d_heights[lower + 1] - d_heights[lower]);
    return d_volumes[lower] + fraction * (d_volumes[lower + 1] - d_volumes[lower]);
}

real_t TabulatedVesselVolumeMap::areaAtInRange(real_t height) const
{
    const auto lower = heightSegment(height);
    const auto area = (d_volumes[lower + 1] - d_volumes[lower]) / (d_heights[lower + 1] - d_heights[lower]);
    if (!(area > 0.0) || !std::isfinite(area))
    {
        throw std::domain_error(
            "Tabulated vessel has zero usable cross-section area at height " + std::to_string(height) + ".");
    }
    return area;
}

real_t TabulatedVesselVolumeMap::levelForVolumeInRange(real_t volume) const
{
    const auto equal = std::equal_range(d_volumes.begin(), d_volumes.end(), volume);
    if (equal.first != equal.second)
    {
        if (std::distance(equal.first, equal.second) > 1)
        {
            throw std::domain_error("Tabulated vessel inverse is non-unique at a zero-area volume plateau.");
        }
        return d_heights[static_cast<size_t>(std::distance(d_volumes.begin(), equal.first))];
    }

    const auto lower = volumeSegment(volume);
    const auto delta_volume = d_volumes[lower + 1] - d_volumes[lower];
    if (!(delta_volume > 0.0))
    {
        throw std::domain_error("Tabulated vessel inverse encountered a zero-area volume plateau.");
    }
    const auto fraction = (volume - d_volumes[lower]) / delta_volume;
    return d_heights[lower] + fraction * (d_heights[lower + 1] - d_heights[lower]);
}

std::shared_ptr<const VesselVolumeMap> make_vessel_volume_map(const FreeSurfaceOptions& options)
{
    if (options.vessel.mode == VesselVolumeMapMode::ConstantArea)
    {
        return std::make_shared<ConstantAreaVesselVolumeMap>(options.vessel.bottom_elevation,
            options.vessel.top_elevation, options.vessel.cross_section_area, options.range_policy);
    }
    return std::make_shared<TabulatedVesselVolumeMap>(
        options.vessel.height_table, options.vessel.volume_table, options.range_policy);
}

std::optional<real_t> configured_initial_liquid_volume(const FreeSurfaceOptions& options)
{
    if (options.initial_liquid_volume)
    {
        return options.initial_liquid_volume;
    }
    if (options.initial_clear_level)
    {
        return make_vessel_volume_map(options)->volumeBelow(*options.initial_clear_level);
    }
    return std::nullopt;
}
} // namespace SimpleFluid
