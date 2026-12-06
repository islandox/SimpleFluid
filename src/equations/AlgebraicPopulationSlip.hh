/** @file AlgebraicPopulationSlip.hh
 * @brief Algebraic population slip laws and Richardson–Zaki hindrance for native QMOM atoms.
 */
#pragma once

#include "equations/BubbleAlgebraicSlip.hh"
#include "equations/Celata2007Slip.hh"

namespace SimpleFluid::Reacting
{
enum class RichardsonZakiMode
{
    RelativeVelocity,
    DirectExponent
};

struct RichardsonZakiOptions
{
    bool enabled = false;
    RichardsonZakiMode mode = RichardsonZakiMode::RelativeVelocity;
    std::optional<double> constant_exponent;
    std::optional<double> maximum_void_fraction;
};

struct AlgebraicSlipOptions
{
    AlgebraicBubbleSlipModel model = AlgebraicBubbleSlipModel::Celata2007;
    vec3<double> gravity_m_per_s2{};
    QbmmApplicabilityGate gate = QbmmApplicabilityGate::ReportOnly;
    RichardsonZakiOptions richardson_zaki;
    int max_iterations = 100;
    double relative_tolerance = 1e-10;
};

using AlgebraicFamilyRadiusMode = Celata2007FamilyRadiusMode;
using AlgebraicLiquidProperties = Celata2007LiquidProperties;

struct AlgebraicQbmmLiquidProperties
{
    std::variant<double, std::function<double(const QbmmNodeSlipInput&)>> mu_l;          ///< Pa s.
    std::optional<std::variant<double, std::shared_ptr<const SurfaceTensionLaw>>> sigma; ///< N/m at gas temperature.
};

struct AlgebraicSlipEvaluation
{
    vec3<double> velocity{};
    double speed = 0, terminal_speed = 0, hindrance_factor = 1, richardson_zaki_exponent = 0;
    double gas_volume_fraction = 0, radius = 0, diameter = 0;
    double rho_l = 0, rho_g = 0, mu_l = 0, sigma = 0;
    double reynolds = 0, eotvos = 0, morton = 0, drag_coefficient = 0;
    bool within_experimental_range = false, occupied = false;
};

/** Evaluate an occupied sphere in SI units. Reynolds, Eotvos and Morton refer to the uncorrected terminal solve. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT AlgebraicSlipEvaluation evaluate_algebraic_bubble_slip(double radius,
    double rho_l, double rho_g, double mu_l, std::optional<double> sigma, double gas_volume_fraction,
    const AlgebraicSlipOptions& options);

[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT AlgebraicSlipEvaluation evaluate_algebraic_qbmm_node_slip(
    const QbmmNodeSlipInput& input, const SpeciesCatalog& catalog, const AlgebraicQbmmLiquidProperties& liquid,
    const AlgebraicSlipOptions& options);

/** The identity and revision describe the immutable drag and property configuration. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT std::shared_ptr<const QbmmNodeSlipLaw> make_algebraic_qbmm_node_slip_law(
    std::shared_ptr<const SpeciesCatalog> catalog, AlgebraicQbmmLiquidProperties liquid, AlgebraicSlipOptions options,
    std::string identity = "AlgebraicBubbleSlip", std::uint64_t revision = 1, bool bind_body_acceleration = false);
} // namespace SimpleFluid::Reacting
