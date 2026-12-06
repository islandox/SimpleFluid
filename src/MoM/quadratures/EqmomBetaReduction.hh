/** @file EqmomBetaReduction.hh
 * @brief An explicit, mass-preserving proposal for a finite cubic Beta segment.
 */
#pragma once

#include "MoM/quadratures/EqmomMoments.hh"

#include <optional>

namespace SimpleFluid::Reacting
{
struct EqmomBetaReductionPolicy
{
    // Supply all three limits or explicitly select the qualification band.
    double maximum_between_primary_fraction = -1;
    double maximum_raw_defect = -1;
    double maximum_central_defect = -1;

    [[nodiscard]] static constexpr EqmomBetaReductionPolicy qualification() { return {1e-2, 1e-6, 1e-3}; }
};

enum class EqmomBetaReductionReason
{
    Accepted,
    InvalidInput,
    UnsupportedCoordinate,
    UnsupportedKernel,
    Empty,
    AlreadyOneKernel,
    LowerJensenBoundary,
    DiracFirstMomentChanged,
    UpperBernoulliLimit,
    AtomicPair,
    InvalidPredecessor,
    InfeasibleMass,
    UnresolvedMass,
    NativeMassMismatch,
    NonUnimodal,
    BetweenPrimaryFraction,
    RawDefect,
    CentralDefect,
    MassConservation,
    PackingFailure,
    InvariantChanged,
    InversionFailure,
    QuadratureFailure
};

struct EqmomBetaReductionReceipt
{
    EqmomBetaReductionReason reason = EqmomBetaReductionReason::InvalidInput;
    std::size_t segment = 0;
    EqmomInversionStatus predecessor_status = EqmomInversionStatus::InvalidInput;
    std::array<double, 5> old_moments{}, new_moments{};
    std::array<double, 3> moment_changes{}; ///< Signed changes in extensive orders 2, 3 and 4.
    // Conservative upper bounds used for the policy comparisons.
    double between_primary_fraction = 0, raw_defect = 0, central_defect = 0;
    double width = 0, lambda = 0, nu = 0;
    double relative_count_error = 0, relative_first_moment_error = 0, relative_mass_error = 0;
    double signed_mass_identity_error = 0; ///< Signed kg residual relative to the order-2 plus order-3 stock in kg.
};

struct EqmomBetaReductionCandidate
{
    EqmomExpandedMoments expanded; ///< Canonically recovered from compact using the input native stocks.
    EqmomCompactShapeState compact;
};

struct EqmomBetaReductionProposal
{
    EqmomBetaReductionReceipt receipt;
    std::optional<EqmomBetaReductionCandidate> candidate;
};

/** Propose a one-kernel replacement from a cubic Beta predecessor.
 * With an unresolved or ambiguous width, the raw stock needs positive moment and support matrices
 * and a conservative bound on the between-primary variance of every compatible width.
 * A populated candidate certifies the supplied native count and species against both the original
 * and proposed stock. The selected segment retains its exact stored M0 and M1 and all siblings
 * retain their exact raw blocks. A decline carries its reason and any diagnostics computed so far.
 */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT EqmomBetaReductionProposal propose_eqmom_mass_preserving_beta1(
    const EqmomPopulationSchema& schema, double number, std::span<const double> species_moles,
    const EqmomExpandedMoments& expanded, std::size_t segment, const EqmomBetaReductionPolicy& policy);
} // namespace SimpleFluid::Reacting
