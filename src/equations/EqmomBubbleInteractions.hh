/** @file EqmomBubbleInteractions.hh
 * @brief Local SI collision and binary breakup strategies for sectional EQMOM.
 */
#pragma once

#include "MoM/EqmomPopulationEvents.hh"

#include <functional>
#include <optional>
#include <span>

namespace SimpleFluid::Reacting
{
enum class EqmomCoalescenceModel
{
    None,
    MultiMechanismRigidDrainage
};

enum class EqmomBreakupModel
{
    None,
    CapillaryWeber
};

enum class EqmomBreakupDaughterMode
{
    Symmetric,
    SmoothBeta
};

/** Frozen physical properties and hydrodynamics. Callbacks must be pure, reentrant and own their captures.
 * The host certifies a nondecreasing diameter map and a global upper bound on nonnegative rise speed.
 * Continuous coalescence on an occupied infinite support also requires a certified global diameter bound.
 */
struct EqmomBubbleProperties
{
    double rho_l = 0., mu_l = 0., sigma = 0.; ///< kg/m3, Pa s, N/m
    double gravity_m_per_s2 = 0., shear_per_s = 0., dissipation_m2_per_s3 = 0.;
    std::function<double(double)> diameter_m;         ///< kg per bubble -> m
    std::function<double(double)> rise_speed_m_per_s; ///< m -> m/s, including the specified gravity
    double maximum_rise_speed_m_per_s = 0.;
    std::optional<double> maximum_diameter_m; ///< Certified for all masses, never a clipping threshold.
    /// Optional certified upper speed over all positive diameters up to the argument, in m/s.
    std::function<double(double)> rise_speed_ceiling_m_per_s{};
};

struct EqmomCoalescenceOptions
{
    EqmomCoalescenceModel model = EqmomCoalescenceModel::MultiMechanismRigidDrainage;
    double hamaker_J = 4.e-20;
    EqmomCollisionMeasure measure = EqmomCollisionMeasure::Continuous;
};

struct EqmomBreakupOptions
{
    EqmomBreakupModel model = EqmomBreakupModel::None;
    double critical_ca = .5, critical_we = 12.;
    EqmomBreakupDaughterMode daughters = EqmomBreakupDaughterMode::Symmetric;
    double beta_shape = 2.;
};

struct EqmomCollisionMechanism
{
    double frequency_m3_per_s = 0., force_N = 0., contact_s = 0., drainage_s = 0., efficiency = 0.;
};

struct EqmomCoalescenceEvaluation
{
    double equivalent_radius_m = 0., initial_thickness_m = 0., rupture_thickness_m = 0.;
    EqmomCollisionMechanism buoyancy, shear, turbulence;
    bool viscous_turbulence = false;
    double kernel_m3_per_s = 0.;
};

[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT EqmomCoalescenceEvaluation evaluate_eqmom_coalescence(
    const EqmomBubbleProperties& properties, double first_mass_kg, double second_mass_kg,
    EqmomCoalescenceOptions options = {});

/// Counts are in schema order. An uncapped occupied tail requires the secondary collision measure.
[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT EqmomCoalescenceLaw make_eqmom_coalescence_law(
    const EqmomPopulationSchema& schema, std::span<const double> segment_counts, EqmomBubbleProperties properties,
    EqmomCoalescenceOptions options = {});

[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT std::optional<EqmomBreakupLaw> make_eqmom_breakup_law(
    const EqmomPopulationSchema& schema, EqmomBubbleProperties properties, EqmomBreakupOptions options = {});
} // namespace SimpleFluid::Reacting
