/** @file EqmomKernelPanelFixtures.hh
 * @brief Captured interior restrictions shared by the cost and independent integral tests.
 */
#pragma once

#include "MoM/quadratures/EqmomMoments.hh"

#include <array>

namespace SimpleFluid::Reacting::eqmom_test
{
struct KernelPanelCase
{
    const char* name;
    EqmomKernelKind kind;
    EqmomPrimaryComponent component;
    double lo, hi;
    std::size_t segment;
};

// The original 16-node receiver arrays belong only to the legacy rules.
// Use the captured donor, bounds and physical layout without resampling them.
inline constexpr std::array captured{
    KernelPanelCase{"Run26", EqmomKernelKind::Beta, {1., .00031797846115050261, 0., .00015645314887212966},
        .067245035662147207, .067245111727087276, 1},
    KernelPanelCase{"Run28", EqmomKernelKind::Beta,
        {6571842257.178131, .04374563081553334, 2.2334449032372427e-21, .00274658852401427}, .74999228522417072,
        .74999263589579934, 0},
    KernelPanelCase{"Run32", EqmomKernelKind::Beta,
        {.0004123984711773988, .019628177110607114, 2.7292490727914024e-18, .002015218447374339}, .74999973713613777,
        .74999978970891013, 1}};

} // namespace SimpleFluid::Reacting::eqmom_test
