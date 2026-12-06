/** @file Celata2007Slip.hh
 * @brief Celata terminal slip law for physical SI inputs and native QMOM atoms.
 */
#pragma once

#include "MoM/QbmmConstitutiveLaws.hh"
#include "utils/export_helper.hh"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <variant>

namespace SimpleFluid::Reacting
{
class SurfaceTensionLaw;

struct Celata2007SlipOptions
{
    vec3<double> gravity_m_per_s2{};
    QbmmApplicabilityGate gate = QbmmApplicabilityGate::ReportOnly;
    int max_iterations = 100;
    double relative_tolerance = 1e-10;
};

enum class Celata2007FamilyRadiusMode
{
    VolumeMean,
    SauterMean
};

/** Liquid density comes from the carrier's physical concentration and catalog. */
struct Celata2007QbmmLiquidProperties
{
    std::variant<double, std::function<double(const QbmmNodeSlipInput&)>> mu_l; ///< Pa s.
    std::variant<double, std::shared_ptr<const SurfaceTensionLaw>> sigma;       ///< N/m or a law at gas temperature.
};

struct Celata2007LiquidProperties
{
    double rho_l = 0, mu_l = 0;  ///< kg/m³, Pa s.
    std::optional<double> sigma; ///< N/m.
};

struct Celata2007SlipEvaluation
{
    vec3<double> velocity{};
    double speed = 0, radius = 0, diameter = 0;
    double rho_l = 0, rho_g = 0, mu_l = 0, sigma = 0;
    double reynolds = 0, eotvos = 0, drag_coefficient = 0;
    bool within_experimental_range = false, occupied = false;
};

/** Evaluate an occupied sphere. All dimensional inputs and outputs use SI units. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT Celata2007SlipEvaluation evaluate_celata2007_slip(
    double radius, double rho_l, double rho_g, double mu_l, double sigma, const Celata2007SlipOptions& options);

[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT Celata2007SlipEvaluation evaluate_celata2007_qbmm_node_slip(
    const QbmmNodeSlipInput& input, const SpeciesCatalog& catalog, const Celata2007QbmmLiquidProperties& liquid,
    const Celata2007SlipOptions& options);

/** The identity and revision describe all properties of the immutable supplied law. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT std::shared_ptr<const QbmmNodeSlipLaw> make_celata2007_qbmm_node_slip_law(
    std::shared_ptr<const SpeciesCatalog> catalog, Celata2007QbmmLiquidProperties liquid, Celata2007SlipOptions options,
    std::string identity = "Celata2007", std::uint64_t revision = 1, bool bind_body_acceleration = false);
} // namespace SimpleFluid::Reacting
