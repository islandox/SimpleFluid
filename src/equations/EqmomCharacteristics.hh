/** @file EqmomCharacteristics.hh
 * @brief Internal characteristic tracing and donor partition for EQMOM growth.
 */
#pragma once

#include "equations/EqmomPopulationEvents.hh"

namespace SimpleFluid::Reacting::eqmom_kernel_detail
{
class KernelSchema;
}

namespace SimpleFluid::Reacting::EqmomCharacteristicDetail
{
struct Rejection
{
    EqmomEventStatus status;
    const char* message;
};

enum class Terminal
{
    None,
    Lower,
    Upper
};

struct Crossing
{
    std::size_t boundary_index; ///< Index of the segment on the right.
    bool forward;
};

struct Characteristic
{
    double mass;
    std::optional<std::size_t> segment;
    Terminal terminal = Terminal::None;
    std::vector<Crossing> crossings;
    std::optional<double> affine_slope;
    std::vector<double> turning_masses; ///< Interior time-group endpoints for gross material replay.
    bool pure_dilation = false;         ///< The traced affine map has zero intercept in kg.
};

[[nodiscard]] Characteristic trace(const EqmomPopulationSchema& schema, const EqmomGrowthLaw& law,
    std::size_t source_segment, double mass, double start, double duration, double relative_tolerance);

/** Return interior donor cuts in the source segment's local coordinate. */
[[nodiscard]] std::vector<double> preimage_cuts(const eqmom_kernel_detail::KernelSchema& kernel,
    const EqmomGrowthLaw& law, std::size_t source_segment, double start, double duration, double relative_tolerance);
} // namespace SimpleFluid::Reacting::EqmomCharacteristicDetail
