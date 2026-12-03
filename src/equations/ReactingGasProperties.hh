/**
 * @file ReactingGasProperties.hh
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Configuration and pure property functions for reacting gas models.
 * @version 0.1
 * @date 2026-07-21
 *
 * @copyright Copyright (c) 2026
 *
 */
#pragma once

#include "utils/export_helper.hh"
#include "dataclass/Database.hh"
#include "dataclass/typedefs.hh"
#include "equations/ReactingThermodynamics.hh"

#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace SimpleFluid
{

/**
 * @brief Top-level reacting_gas model selection.
 */
enum class ReactingGasMode
{
    Disabled,
    Species ///< Schema-owned finite species and explicitly named population inventories.
};

/**
 * @brief Strategy used to provide absolute pressure to reacting_gas physics.
 */
enum class ReactingPressureMode
{
    Constant,          ///< Use a constant reference pressure.
    PrescribedHistory, ///< Interpolate pressure from a supplied time history.
    Reconstructed      ///< Add solver gauge pressure to the reference pressure.
};

/**
 * @brief Dissolved advection selection; finite Liquid always follows the liquid flux.
 */
enum class ReactingTransportMode
{
    NoAdvection, ///< Keep Dissolved inventory cell-local.
    Advective    ///< Transport Dissolved inventory with liquid flux.
};

/**
 * @brief Bubble-population transport selection.
 */
enum class BubbleTransportMode
{
    General, ///< Transport bubbles with vector rise velocity.
    Axial    ///< Restrict bubble rise to the configured axial direction.
};

/**
 * @brief Time integration and limiter scheme for dispersed bubble populations.
 */
enum class PopulationAdvectionScheme
{
    ImplicitUpwind,  ///< First-order Backward Euler upwind FV linear solves.
    ExplicitSspRk2Mc ///< Explicit substepped SSP-RK2 with population-shared MC limiter and upstream return gate.
};

/**
 * @brief Switch used by thresholded conversion and source terms.
 */
enum class ReactingHeavisideMode
{
    Exact,   ///< Use a discontinuous threshold switch.
    Smoothed ///< Use a hyperbolic-tangent transition.
};

/**
 * @brief Bubble slip/rise-velocity correlation selection.
 */
enum class BubbleRiseVelocityMode
{
    ZeroSlip,     ///< Advect bubbles with liquid velocity.
    ConstantSlip, ///< Apply a prescribed slip speed.
    Celata2007    ///< Solve the Celata drag relation.
};

/**
 * @brief Surface-tension correlation selection.
 */
enum class SurfaceTensionMode
{
    Constant,
    External ///< Evaluate a caller-supplied surface-tension correlation.
};

/** @brief Liquid-side transfer law for the representative bubbles. */
enum class BubbleMassTransferMode
{
    Hughmark,             ///< Historical model, requiring Sc < 250.
    SphericalDiffusion,   ///< Steady diffusion-only reference: Sh = 2.
    FengMichaelidesClean, ///< Feng 2000 inviscid, mobile-interface endpoint.
    FengMichaelidesRigid  ///< Rigid Feng 2000 endpoint with a C1-blended Clift–Grace–Weber intermediate-Pe bridge.
};

namespace BubbleGasPhysics
{
struct MultispeciesPopulationContext;
struct MultispeciesPopulationPacket;
} // namespace BubbleGasPhysics

namespace Reacting
{
struct BoussReferenceVolume;
struct BoussCoordinatedSources;
struct BoussinesqEqmomOptions;
} // namespace Reacting
/** Explicit species film-transfer data; zero diffusivity disables that process. */
enum class ReactingBulkDiffusionMode
{
    Disabled,
    ConservativeMixture ///< Requires paired finite counterflux and canonical face enthalpy; currently rejected.
};

struct ReactingSpeciesProperties
{
    Reacting::SpeciesId species = 0;
    double diffusivity = 0.0;       ///< Film diffusivity [m2/s]; does not implicitly enable bulk diffusion.
    double henry_coefficient = 0.0; ///< mol/(m3 liquid Pa), multiplied by this species fugacity.
    std::function<double(const Reacting::ReactionContext&)> diffusivity_provider;
    std::function<double(const Reacting::ReactionContext&, const Reacting::MixtureThermodynamicPoint&)>
        equilibrium_concentration;
    std::function<double(const Reacting::ReactionContext&, Reacting::SpeciesPhase, std::string_view)>
        carried_molar_enthalpy; ///< Required when this species crosses an open boundary, J/mol.
};
/** Source ordering for an explicitly prescribed carrier reference.
 * Normal finite chemistry supplies thermal input before temperature transport.
 * The post-temperature path owns gas amounts/counts only and must apply exactly
 * zero chemical, external and transfer heat; it has no finite liquid/film owner.
 */
enum class ReactingSourceSchedule
{
    BeforeTemperature,
    PrescribedCarrierAfterTemperature
};

/**
 * @brief Runtime configuration for schema-owned reacting gas.
 */
struct ReactingGasOptions
{
    /** Typed general chemistry. Its catalog defines every authoritative chemical field.
     * Schema, property order/values, process selections and callback presence are uniform across ranks,
     * including empty owners. Callbacks are pure and reentrant, with immutable physically identical
     * captured laws; spatial variation comes from the supplied local context.
     */
    std::shared_ptr<const Reacting::ReactionMechanism> reaction_mechanism;
    /** Explicit fixed-density scalar-volume/cp*T approximation, mutually exclusive with supplied phase EOS.
     * Both objects are immutable shared laws; every material species/count remains authoritative.
     */
    std::shared_ptr<const Reacting::BoussReferenceVolume> bouss_reference;
    std::shared_ptr<const Reacting::BoussCoordinatedSources> bouss_sources;
    ReactingSourceSchedule source_schedule = ReactingSourceSchedule::BeforeTemperature;
    std::shared_ptr<const Reacting::MixtureThermodynamics> gas_thermodynamics;
    std::shared_ptr<const Reacting::MixtureThermodynamics> liquid_thermodynamics;
    std::function<Reacting::ReactionSourceInput(const Reacting::ReactionContext&, double)> species_source;
    std::vector<ReactingSpeciesProperties> species_properties;
    ReactingBulkDiffusionMode bulk_diffusion = ReactingBulkDiffusionMode::Disabled;
    std::function<Reacting::CellSpeciesState(const Reacting::ReactionEnvironment&, std::int64_t)> initial_species_state;
    std::function<std::vector<double>(const Reacting::ReactionContext&)> initial_population_numbers;
    std::vector<std::string> population_ids{"micro", "large"};
    std::function<BubbleGasPhysics::MultispeciesPopulationPacket(
        const BubbleGasPhysics::MultispeciesPopulationContext&, double)>
        population_process;
    std::shared_ptr<const Reacting::BoussinesqEqmomOptions> eqmom;
    /// Full-stage versus two-half-stage error relative to cell inventories. Zero keeps the legacy schedule.
    double population_substep_relative_tolerance = 0.0;
    Reacting::ReactionAdvanceOptions reaction_advance;
    double micro_dissolution_frequency = 0.0; ///< 1/s, optional supplied first-order population dissolution.
    double large_dissolution_frequency = 0.0; ///< 1/s.
    double micro_conversion_frequency = 0.0;  ///< 1/s, micro->large transfer, preserving each species.
    ReactingGasMode mode = ReactingGasMode::Disabled;
    ReactingPressureMode pressure_mode = ReactingPressureMode::Constant;
    /// Selects Dissolved advection; finite Liquid always follows the liquid flux.
    ReactingTransportMode solution_transport = ReactingTransportMode::NoAdvection;
    BubbleTransportMode bubble_transport = BubbleTransportMode::General;
    BubbleRiseVelocityMode rise_velocity_mode = BubbleRiseVelocityMode::ZeroSlip;
    SurfaceTensionMode surface_tension_mode = SurfaceTensionMode::Constant;
    BubbleMassTransferMode mass_transfer_mode = BubbleMassTransferMode::Hughmark;

    real_t reference_pressure = 101325.0; ///< Reference absolute pressure.
    real_t alpha_min = 0.0;               ///< Lower gas void-fraction bound.
    real_t alpha_max = 0.95;              ///< Upper gas void-fraction bound.

    real_t surface_tension = 0.0; ///< Supplied constant gas-liquid surface tension [N/m].
    // Captures own immutable material parameters; the callback is reentrant and
    // physically identical across ranks. Input K, output N/m.
    std::function<real_t(real_t)> surface_tension_correlation;

    real_t constant_slip_velocity = 0.0;
    real_t bubble_gravity = 9.80665;          ///< Gravity magnitude in rise correlations.
    real_t rise_velocity_tolerance = 1.0e-10; ///< Relative terminal-speed solver tolerance.
    int max_rise_velocity_iterations = 100;

    real_t min_radius = 1.0e-10;
    real_t max_radius = 1.0e-2;
    int max_subcycles = 10000;

    real_t minimum_absolute_pressure = 1.0;

    std::vector<real_t> pressure_history_times;
    std::vector<real_t>
        pressure_history_values; ///< Absolute pressures corresponding to history times.
    std::vector<std::string> free_surface_patches; ///< Patches through which bubbles may escape.
    real_t transport_solver_tolerance = 1.0e-10; ///< Relative FV solve tolerance; default preserves existing behavior.
    bool batched_species_transport = true; ///< Use CarrierTransportPlan multi-RHS FV transport; false selects scalar reference path.
    PopulationAdvectionScheme population_advection_scheme = PopulationAdvectionScheme::ExplicitSspRk2Mc;
};

/**
 * @brief Pure validation helpers and gas-property correlations.
 */
namespace BubbleGasPhysics
{

/** @brief Require a finite strictly positive value. */
SIMPLEFLUID_EQUATIONS_EXPORT real_t
require_positive(real_t value, std::string_view label);

/** @brief Require a finite non-negative value. */
SIMPLEFLUID_EQUATIONS_EXPORT real_t
require_non_negative(real_t value, std::string_view label);

/** @brief Henry-law equilibrium concentration including Laplace pressure. */
SIMPLEFLUID_EQUATIONS_EXPORT real_t henry_equilibrium_concentration(
    real_t henry_coefficient, real_t liquid_pressure, real_t surface_tension, real_t bubble_radius);

/** @brief Evaluate supplied surface tension (N/m) at temperature (K). */
SIMPLEFLUID_EQUATIONS_EXPORT real_t surface_tension(const ReactingGasOptions& options, real_t temperature_kelvin);

/** @brief Hughmark Sherwood-number correlation. */
SIMPLEFLUID_EQUATIONS_EXPORT real_t
hughmark_sherwood(real_t reynolds, real_t schmidt);

/** @brief Liquid-side mass-transfer coefficient from Hughmark. */
SIMPLEFLUID_EQUATIONS_EXPORT real_t
hughmark_mass_transfer_coefficient(
    real_t diffusivity, real_t radius, real_t liquid_density,
    real_t dynamic_viscosity, real_t relative_speed);

/** @brief How to interpret the selected transfer result. */
enum class BubbleMassTransferApplicability
{
    HughmarkSchmidtDomain,  ///< Existing Sc guard passed; no new Re qualification.
    DiffusionOnlyReference, ///< Steady radial diffusion with Pe = 0.
    SourceLowPeAsymptotic, ///< Feng Eq. (4), clean Pe_d < 1 or rigid Pe_d <= 0.3.
    SourceFitOperationalWindow, ///< Feng high-Pe fit and, for the rigid endpoint, the bridge and its blends.
    MixedSourceRegimes ///< Aggregate only: both the low-Pe and operational-window categories occurred.
};

/** @brief Diameter-based dimensionless groups and liquid-side coefficient. */
struct BubbleMassTransferResult
{
    BubbleMassTransferMode model = BubbleMassTransferMode::Hughmark;
    BubbleMassTransferApplicability applicability = BubbleMassTransferApplicability::HughmarkSchmidtDomain;
    real_t radius = 0.0;
    real_t diameter = 0.0;
    real_t relative_speed = 0.0;
    real_t liquid_density = 0.0;
    real_t dynamic_viscosity = 0.0;
    real_t diffusivity = 0.0;
    real_t reynolds = 0.0;
    real_t schmidt = 0.0;
    real_t peclet = 0.0;
    real_t sherwood = 0.0;
    real_t coefficient = 0.0;
};

/** @brief Pure, SI-input transfer evaluator selected once for a field operation. */
using BubbleMassTransferEvaluator = BubbleMassTransferResult (*)(
    real_t diffusivity, real_t radius, real_t liquid_density,
    real_t dynamic_viscosity, real_t relative_speed);

/**
 * @brief Resolve the immutable model selector before traversing cells.
 *
 * The returned evaluator still validates each cell's physical state and
 * correlation domain. Unknown model values throw invalid_argument here.
 */
SIMPLEFLUID_EQUATIONS_EXPORT BubbleMassTransferEvaluator
select_bubble_mass_transfer_evaluator(BubbleMassTransferMode model);

/**
 * @brief Evaluate the selected liquid-side law using SI inputs and bubble-liquid slip.
 *
 * Re, Sc, Pe and Sh use bubble diameter. Invalid inputs throw invalid_argument;
 * a finite state outside a correlation domain throws domain_error.
 */
SIMPLEFLUID_EQUATIONS_EXPORT BubbleMassTransferResult
bubble_mass_transfer(BubbleMassTransferMode model, real_t diffusivity,
                     real_t radius, real_t liquid_density,
                     real_t dynamic_viscosity, real_t relative_speed);

/** @brief Celata 2007 drag coefficient from Reynolds and Eotvos numbers. */
SIMPLEFLUID_EQUATIONS_EXPORT real_t
celata2007_drag_coefficient(real_t reynolds, real_t eotvos);

/**
 * @brief Result and diagnostics from the bubble rise-velocity solve.
 */
struct BubbleRiseVelocityResult
{
    real_t velocity = 0.0;
    real_t reynolds = 0.0;
    real_t eotvos = 0.0;
    real_t drag_coefficient = 0.0;
    real_t residual = 0.0;
    int iterations = 0;
    bool converged = true;
    bool within_experimental_range = false;
};

/**
 * @brief Solve terminal bubble rise speed with the Celata drag relation.
 *
 * Winter et al. (2022) Eq. (15), using the Celata et al. (2007) drag
 * relation. The bracketed solve avoids the zero-velocity root introduced by
 * rearranging the terminal-velocity equation.
 */
SIMPLEFLUID_EQUATIONS_EXPORT BubbleRiseVelocityResult
celata2007_bubble_rise_velocity(real_t radius, real_t liquid_density, real_t gas_density,
                                real_t dynamic_viscosity, real_t surface_tension,
                                real_t gravity = 9.80665, int max_iterations = 100,
                                real_t relative_tolerance = 1.0e-10);

/**
 * @brief Result and diagnostics from the bubble-radius solve.
 */
struct BubbleRadiusResult
{
    real_t radius = 0.0;
    real_t residual = 0.0;
    int iterations = 0;
    bool converged = true;
};

/** @brief Solve bubble radius from moles and capillary pressure. */
SIMPLEFLUID_EQUATIONS_EXPORT BubbleRadiusResult
solve_bubble_radius(real_t moles_per_bubble, real_t liquid_pressure,
                    real_t surface_tension, real_t gas_constant,
                    real_t temperature, real_t min_radius,
                    real_t max_radius, int max_iterations = 100,
                    real_t relative_tolerance = 1.0e-12);

/** @brief Compute void fraction from bubble number density and radius. */
SIMPLEFLUID_EQUATIONS_EXPORT real_t
bubble_void_fraction(real_t number_density, real_t radius);

/** @brief Compute the area-weighted characteristic radius of two populations. */
SIMPLEFLUID_EQUATIONS_EXPORT real_t
characteristic_radius(real_t micro_number, real_t micro_radius,
                      real_t large_number, real_t large_radius);

/** @brief Evaluate either exact or smoothed Heaviside activation. */
SIMPLEFLUID_EQUATIONS_EXPORT real_t
smoothed_heaviside(real_t value, ReactingHeavisideMode mode, real_t width);

} // namespace BubbleGasPhysics

/**
 * @brief Parse reacting gas options from a flat database.
 */
SIMPLEFLUID_EQUATIONS_EXPORT ReactingGasOptions
reacting_gas_options_from_database(const Database& database);

/**
 * @brief Validate reacting gas options and throw on inconsistent settings.
 */
SIMPLEFLUID_EQUATIONS_EXPORT void
validate_reacting_gas_options(const ReactingGasOptions& options);

} // namespace SimpleFluid
