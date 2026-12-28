/** @file EqmomPopulationEvents.hh
 * @brief Constructive local sources for one fixed-composition EQMOM population.
 */
#pragma once

#include "MoM/quadratures/EqmomBetaReduction.hh"

#include "MoM/quadratures/EqmomQuadrature.hh"

#include <functional>
#include <optional>
#include <variant>

namespace SimpleFluid::Reacting
{
enum class EqmomEventStatus
{
    Accepted,
    InvalidState,
    InvalidInput,
    BoundaryTrapping,
    NonuniqueTransmission,
    SupportViolation,
    MissingBoundaryOutlet,
    CountDonorOverdraw,
    SpeciesDonorOverdraw,
    IntegrationFailure,
    InconsistentEndpoint,
    UnrepresentableEndpoint,
    StepSizeExhausted
};

enum class EqmomPhaseExchange
{
    Dissolved,
    BulkGas
}; ///< BulkGas is the unassigned Resolved compartment.
struct EqmomReservoirExchange
{
    std::string identity;
};

using EqmomTransferCounterpart = std::variant<EqmomPhaseExchange, EqmomReservoirExchange>;

struct EqmomAffineGrowth
{
    std::uint32_t law_regime_tag;
    double reference_mass_kg, speed_kg_per_s, slope_per_s;
};

struct EqmomGrowthLaw
{
    /// Physical mass rate dm/dt in kg/s at mass in kg, regime tag, and absolute time.
    std::function<double(double, std::uint32_t, double)> rate;
    std::vector<EqmomAffineGrowth> affine;
    std::vector<double> time_breaks_s;     ///< Jump or reversal times of the general law.
    std::vector<double> turning_masses_kg; ///< Declared stationary boundaries of smooth monotone branches.
    EqmomTransferCounterpart counterpart = EqmomPhaseExchange::Dissolved;
    /// Reserve this fraction of each original donor for growth. When disengaged, grow the retained measure.
    std::optional<double> reserved_fraction;
};

struct EqmomBirthAtom
{
    double number_per_s, mass_kg;
    EqmomTransferCounterpart counterpart;
};

struct EqmomBirthKernel
{
    std::size_t segment;
    EqmomPrimaryComponent rate; ///< weight is count/s. Supply a local mean and width.
    EqmomTransferCounterpart counterpart;
    std::optional<double> target_mean_mass_kg = std::nullopt; ///< Material authority for a targeted birth.
};

enum class EqmomBetaBirthWidthBasis
{
    AbsoluteLocal,
    FractionOfNearestEndpointDistance
};

struct EqmomBetaBirthWidth
{
    EqmomBetaBirthWidthBasis basis;
    double value;
};

/** Build a continuous Beta birth with the supplied expected kg per bubble.
 * The target must lie strictly inside a finite Beta segment. Zero rate is an empty event.
 * @throws std::invalid_argument For invalid inputs or an unresolved positive-rate mass solve.
 */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT EqmomBirthKernel make_eqmom_beta_birth_for_mean_mass(
    const EqmomPopulationSchema& schema, double number_per_s, double target_mean_mass_kg, EqmomBetaBirthWidth width,
    EqmomTransferCounterpart counterpart);

struct EqmomCoalescenceLaw
{
    /// Default kernel K(x,y)=constant + additive*(x+y). Units m³/s and m³/(kg s).
    double constant = 0, additive = 0;
    std::function<double(double, double)> kernel;
    /// For a supplied kernel, certify 0 <= K(x,y) <= this value on the occupied donor supports.
    double support_bound = 0;
    /// Optional replacement bound for a changing population, keyed by its highest occupied segment.
    /// The scalar remains the initial bound. Secondary pair certification can replace a missing prefix.
    std::function<std::optional<double>(const EqmomPopulationSchema&, std::size_t)> occupied_bound{};
    /// Certificate on each occupied segment pair, in schema order. It must be finite, nonnegative and symmetric.
    /// When present, intersect with occupied_bound at max(i,j) if supplied. Otherwise use the legacy bounds.
    std::function<std::optional<double>(const EqmomPopulationSchema&, std::size_t, std::size_t)> segment_pair_bound{};
    /// Certified nonnegative symmetric upper bound on kernel(x, y) for all
    /// 0 < x <= max_first_mass_kg and 0 < y <= max_second_mass_kg, used by
    /// EqmomCollisionMeasure::Secondary when a segment has unbounded support.
    std::function<double(double, double)> mass_pair_bound{};
};

struct EqmomDaughterFraction
{
    double fraction, probability;
};

struct EqmomBreakupLaw
{
    std::function<double(double, std::uint32_t)> frequency;
    /// Certified upper frequency on each occupied support, in schema order.
    std::vector<double> support_bounds;
    /// Label one daughter. Each outcome creates eta*x and the complementary mass.
    std::function<double(double, double, std::uint32_t)> daughter_density; ///< (eta, parent mass, regime tag)
    std::vector<EqmomDaughterFraction> daughters; ///< Discrete alternative to daughter_density.
};

struct EqmomDisappearanceLaw
{
    std::function<double(double, std::uint32_t)> frequency;
    std::vector<double> support_bounds; ///< Certified upper frequencies on occupied supports, in schema order.
    EqmomTransferCounterpart counterpart = EqmomPhaseExchange::Dissolved;
};

struct EqmomFilmValues
{
    double coefficient_m_per_s, transfer_area_m2, equilibrium_mol_per_m3;
};

/** A single transferred species in a pure-component family. All its segments share one dissolved solve. */
struct EqmomImplicitFilm
{
    SpeciesId species;
    double liquid_volume_m3;
    std::function<EqmomFilmValues(const EqmomSecondaryPoint&, std::uint32_t)> values;
};

/// Select the donor measure for binary events. Secondary uses the certified physical nodes as atoms.
enum class EqmomCollisionMeasure
{
    Continuous,
    Secondary
};

struct EqmomEventBatch
{
    std::uint64_t family_fingerprint = 0, step_id = 0, substep_id = 0;
    double start_time_s = 0, duration_s = 0, bulk_volume_m3 = 1;
    std::optional<EqmomGrowthLaw> growth;
    std::vector<EqmomBirthAtom> birth_atoms;
    std::vector<EqmomBirthKernel> birth_kernels;
    EqmomCoalescenceLaw coalescence;
    std::optional<EqmomBreakupLaw> breakup;
    std::optional<EqmomDisappearanceLaw> disappearance;
    std::optional<EqmomImplicitFilm> film;
    std::optional<EqmomTransferCounterpart> lower_outlet, upper_outlet;
    /// Shared dissolved-equilibrium threshold for conditional births.
    /// Disengaged preserves the existing unconditional birth semantics.
    std::optional<double> birth_equilibrium_mol_per_m3 = std::nullopt;
    EqmomCollisionMeasure collision_measure = EqmomCollisionMeasure::Continuous;
};

struct EqmomPopulationState
{
    double number = 0;
    EqmomCompactShapeState shape;
};

struct EqmomInterfaceReceipt
{
    std::size_t right_segment = 0;
    double boundary_mass_kg = 0, forward_count = 0, backward_count = 0, net_count = 0;
    // Hard cuts store net count times (m_cut / m_ref)^k with native incidences at x=1 and x=0.
    // Overlap chains use boundary_mass_kg=0 and store net count and net kg/m_ref in the first two orders.
    std::array<double, 5> scaled_moments{};
    // On an overlap chain these vectors each hold one directional kg total, forward and backward respectively.
    std::vector<double> left_incidence, right_incidence;
};

enum class EqmomAllocationKind
{
    Birth,
    Growth,
    Film,
    Coalescence,
    Breakup,
    Disappearance,
    LowerOutlet,
    UpperOutlet,
    FilmDestination,   ///< Routed branch of Film, with no additional material exchange.
    ProductDestination ///< Routed birth, coalescence product, or breakup daughter.
};

struct EqmomFrozenAllocationReceipt
{
    EqmomAllocationKind kind;
    double count = 0;
    std::optional<std::size_t> donor_segment, second_donor_segment;
    // Destination receipts use second_donor_segment for the final segment. A FilmDestination without a
    // final segment traverses the remaining joins before leaving through the upper outlet.
    double donor_mass_kg = 0, second_donor_mass_kg = 0, product_mass_kg = 0, second_product_mass_kg = 0;
    std::optional<EqmomTransferCounterpart> counterpart;
    /// Signed catalog-ordered exchange. For grouped film and lower-outlet nodes this is a diagnostic rounding.
    std::vector<double> family_mole_change;
};

struct EqmomFilmMaterialGroup
{
    double family_moles = 0;
    std::array<double, 2> signed_kg_mantissa{};
    int kg_exponent = 0;

    bool operator==(const EqmomFilmMaterialGroup&) const = default;
};

struct EqmomDissolvedFilmReceipt
{
    SpeciesId species;
    bool exhausted_original_stock = false;
    bool includes_lower_outlet = false; ///< The continuous solve includes the lower terminal in its dissolved balance.
    /// Uptake, surviving shrinkage, then complete lower exits. The dissolved entries have the opposite sign.
    /// The kg expansion retains the paired transfer including any part below the native mole lattice.
    std::optional<std::array<EqmomFilmMaterialGroup, 3>> grouped_material;
    /// Frozen smooth-join decisions by donor segment. Includes binary64 retention even at zero physical floor.
    struct Retention
    {
        bool forward = false, backward = false;
    };
    std::vector<Retention> retention{};
};

struct EqmomBetaReductionReplay
{
    EqmomBetaReductionPolicy policy;
    EqmomExpandedMoments physical_successor;
    std::vector<double> species_moles;
};

/// Operator exposures within one physical substep share its step and substep IDs.
enum class EqmomReplayStage
{
    Unsplit,
    FirstCollision,
    FilmAndBirths,
    LastCollision
};

struct EqmomSubstepReplayRecord
{
    std::uint64_t family_fingerprint = 0, step_id = 0, substep_id = 0;
    double start_time_s = 0, duration_s = 0, coalescence_count = 0, breakup_count = 0;
    std::size_t donor_panels = 0, donor_evaluations = 0; ///< Includes trial donor-rule nodes during refinement.
    std::vector<EqmomSecondaryPoint> predecessor_samples;
    std::vector<EqmomFrozenAllocationReceipt> allocations;
    EqmomExpandedMoments predecessor_moments, successor_moments, signed_moment_change;
    std::vector<EqmomInterfaceReceipt> crossings;
    std::optional<EqmomDissolvedFilmReceipt> dissolved_film;
    std::optional<EqmomBetaReductionReplay> beta_reduction;
    EqmomReplayStage stage = EqmomReplayStage::Unsplit;
};

struct EqmomDonorShortfall
{
    std::optional<std::size_t> segment, sample;
    std::optional<SpeciesId> species;
    std::optional<SpeciesPhase> phase;
    double requested = 0, available = 0; ///< Counts for named samples, fractions for support bounds, mol for species.
};

struct EqmomPopulationEndpoint
{
    CellSpeciesState species;
    EqmomPopulationState population;
    EqmomExpandedMoments moments;
    EqmomQuadratureRule quadrature;
};

struct EqmomPopulationAdvance
{
    EqmomEventStatus status = EqmomEventStatus::InvalidState;
    std::string diagnostic;
    std::optional<EqmomDonorShortfall> shortfall;
    std::optional<EqmomPopulationEndpoint> endpoint;
    std::vector<std::shared_ptr<const EqmomSubstepReplayRecord>> replay;
    std::vector<EqmomInterfaceReceipt> crossings;
    std::size_t attempted_steps = 0, refinements = 0, crossing_refinements = 0;
    [[nodiscard]] bool accepted() const noexcept { return status == EqmomEventStatus::Accepted; }
};

struct EqmomSourceControls
{
    double integration_relative_tolerance = 2e-9;
    unsigned max_panel_refinements = 6;
    /// Physical mass floor below which an overlap transfer strictly inside donor support stays in the donor (0
    /// disables).
    double minimum_overlap_transfer_mass_kg = 0.;
};

struct EqmomSubstepControls
{
    EqmomSourceControls source;
    double relative_tolerance = 1e-3, absolute_moment_tolerance = 1e-12;
    unsigned max_halvings = 12;
    std::optional<EqmomBetaReductionPolicy> beta_reduction{};
    /// Physical mass floor below which sub-atomic segment/crossing totals do not trigger step-doubling refinement (0
    /// disables).
    double absolute_mass_tolerance_kg = 0.;
};

/** Advance one physical interval. Film with coalescence or breakup uses two collision half-steps
 * around a full film and birth step. Film excludes growth and disappearance. Publish only complete paths.
 */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT EqmomPopulationAdvance advance_eqmom_population(
    const EqmomPopulationSchema& schema, const CellSpeciesState& species, const EqmomPopulationState& population,
    const EqmomEventBatch& batch, const EqmomSourceControls& controls = {});

/** Chronological step doubling. The committed path consists of the accepted half-steps. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT EqmomPopulationAdvance advance_eqmom_population_substepped(
    const EqmomPopulationSchema& schema, const CellSpeciesState& species, const EqmomPopulationState& population,
    const EqmomEventBatch& batch, const EqmomSubstepControls& controls = {});
} // namespace SimpleFluid::Reacting
