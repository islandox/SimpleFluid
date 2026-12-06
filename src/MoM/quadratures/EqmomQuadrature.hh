/** @file EqmomQuadrature.hh
 * @brief Positive secondary quadrature in physical mass and segment coordinates.
 */
#pragma once

#include "MoM/quadratures/EqmomMoments.hh"
#include "utils/export_helper.hh"

#include <cstddef>
#include <span>
#include <vector>

namespace SimpleFluid::Reacting
{
struct EqmomSecondaryPoint
{
    std::size_t segment_index{};
    std::size_t primary_component_index{};
    double physical_mass_kg{};
    double local_coordinate{};
    double weight{};
    bool is_dirac{};
};

struct EqmomQuadratureRule
{
    std::vector<EqmomSecondaryPoint> points;
    std::vector<std::size_t> segment_offsets;                  ///< Includes a terminal offset equal to points.size().
    std::vector<std::array<double, 5>> relative_moment_errors; ///< By segment and stored order.
    double max_relative_moment_error{};
    std::size_t max_moment_error_segment{};
    std::size_t max_moment_error_order{};
    std::vector<double> relative_mass_errors; ///< Segment kg contractions against the frozen rule.

    /** Active points from the given segment, in primary component and increasing local coordinate order. */
    [[nodiscard]] std::span<const EqmomSecondaryPoint> segment(std::size_t index) const
    {
        const auto begin = segment_offsets.at(index);
        const auto end = segment_offsets.at(index + 1);
        return std::span<const EqmomSecondaryPoint>(points).subspan(begin, end - begin);
    }
};

/** Build and verify the secondary quadrature of a valid expanded-moment inversion.
 * Each positive input moment is reconstructed within 4096 binary64 epsilons
 * relative to that moment. Zero moments must reconstruct exactly.
 * @throws std::invalid_argument For incompatible input or a quadrature that cannot be represented accurately.
 */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT EqmomQuadratureRule build_eqmom_quadrature(
    const EqmomPopulationSchema& schema, const EqmomExpandedMoments& moments, const EqmomFamilyInversion& inversion);

} // namespace SimpleFluid::Reacting
