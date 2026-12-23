/** @file EqmomKernelPanel.hh
 * @brief Private single-panel dispatch and positive EQMOM rule construction.
 */
#pragma once

#include "MoM/quadratures/details/EqmomSmallGaussianRule.hh"

#include <cstdint>
#include <limits>
#include <optional>

namespace SimpleFluid::Reacting::eqmom_source_detail
{
enum class CandidateStatus : std::uint8_t
{
    Built,
    Subdivide,
    UseReference,
    Unrepresentable
};

struct PanelRequest
{
    EqmomKernelKind kernel;
    const EqmomPrimaryComponent& component;
    double lo;
    double hi;
    unsigned refinement;
    bool mapped_lower;
    bool mapped_upper;
    bool peak = false; ///< An interior child of a localized peak window.
};

struct PanelChoice
{
    PanelMethod method = PanelMethod::Reference;
    unsigned order = 0;
    double split = std::numeric_limits<double>::quiet_NaN();
};

struct PanelPeak
{
    double mode, width, lo, hi;
};

/** Finite interior Beta density times panel length, in raised binary units. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL double lifted_beta_weight(
    double a, double b, double x, double length, int shift);

// nullopt denotes an ineligible target. An empty vector denotes failed certification.
// This query never consults a Legacy cache or falls through to reference integration.
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL std::optional<std::vector<MeasureNode>> try_retention_rule(
    const PanelRequest&, const eqmom_coordinate_detail::EqmomSegmentCoordinate&, PanelStatistics* stats = nullptr,
    EndpointTailCache* tails = nullptr);

/** Construct an uncommitted Gaussian from an analytic finite Beta restriction. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL bool build_peak_wheeler(const PanelRequest&, unsigned order,
    const std::array<double, 5>& target, SmallRule&, PanelStatistics* stats = nullptr);

/** Film children use the tighter native predecessor certificate. Retention defaults to Legacy. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL std::vector<MeasureNode> routed_positive_rule(const PanelRequest& request,
    const eqmom_coordinate_detail::EqmomSegmentCoordinate& coordinate, PanelStatistics* stats = nullptr,
    EndpointTailCache* tails = nullptr, WheelerTrial* trial = nullptr);

/** Find a localized peak window inside the restriction, including a nearby shoulder. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL std::optional<PanelPeak> kernel_panel_peak(const PanelRequest& request);

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL PanelChoice choose_kernel_panel(const PanelRequest& request);

/** Static alternative for a finite monotone Beta panel rejected by the smooth selector. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL PanelChoice static_beta_panel(const PanelRequest&);

/** One bounded retry for a routed miss. A finite cut requires both pieces. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL PanelChoice routed_rescue(const PanelRequest&);

/** Build an uncertified candidate with extensive weights; clear output on failure. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL CandidateStatus build_kernel_panel(const PanelRequest& request,
    const PanelChoice& choice, GaussianScratch& scratch, SmallRule& output, PanelStatistics* stats = nullptr);
} // namespace SimpleFluid::Reacting::eqmom_source_detail
