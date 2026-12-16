/** @file EqmomMoments.hh
 * @brief Local moment layout, canonical stock reconciliation, and primary inversion.
 */
#pragma once

#include "MoM/EqmomPopulationSchema.hh"

#include <algorithm>
#include <array>

namespace SimpleFluid::Reacting
{
struct QbmmAtom;

/** Local invariants except count and the native mass slot, retained counts,
 * then retained mass slots. Each group is stored in segment order.
 */
struct EqmomCompactShapeState
{
    std::vector<double> extra_scalars;
    std::uint32_t omitted_count_segment = 0;
    std::uint32_t omitted_mass_moment_segment = 0;
    bool operator==(const EqmomCompactShapeState&) const = default;
};

/** Schema-defined extensive invariants. A cubic one-primary Beta stores
 * (N, M1, Z), Z = (c2 M2 + c3 M3)/(c2 + c3). Other blocks store raw powers.
 */
struct EqmomExpandedMoments
{
    std::vector<double> moments;
    bool operator==(const EqmomExpandedMoments&) const = default;

    [[nodiscard]] std::span<const double> segment(const EqmomPopulationSchema& schema, std::size_t r) const
    {
        return std::span{moments}.subspan(schema.moment_offset(r), schema.moment_width(r));
    }
    [[nodiscard]] std::span<double> segment(const EqmomPopulationSchema& schema, std::size_t r)
    {
        return std::span{moments}.subspan(schema.moment_offset(r), schema.moment_width(r));
    }
};

/** All accepted representations include a forward certificate for every stored invariant. */
enum class EqmomInversionStatus
{
    Empty,
    Dirac,
    EndpointDirac,
    AtomicPair,
    OneKernel,
    TwoKernels,
    InvalidInput,
    SupportViolation,
    InconsistentRank,
    IllConditioned,
    NoAdmissibleWidth,
    AmbiguousWidth,
    ReconstructionFailure,
    ThreeKernels,
    BlendedKernels ///< Two ordered components followed by three, with one width per group.
};

struct EqmomPrimaryComponent
{
    double weight = 0, local_mean = 0, physical_mean_kg = 0, width = 0;
};

struct EqmomSegmentInversion
{
    EqmomInversionStatus status = EqmomInversionStatus::InvalidInput;
    std::array<EqmomPrimaryComponent, 5> components{};
    std::size_t active_components = 0;
    std::array<double, 5> relative_moment_errors{};
    double relative_mass_error = 0;

    [[nodiscard]] bool valid() const noexcept
    {
        using enum EqmomInversionStatus;
        return status == Empty || status == Dirac || status == EndpointDirac || status == AtomicPair ||
               status == OneKernel || status == TwoKernels || status == ThreeKernels || status == BlendedKernels;
    }
};

struct EqmomFamilyInversion
{
    std::vector<EqmomSegmentInversion> segments;

    [[nodiscard]] bool valid() const noexcept
    {
        return std::ranges::all_of(segments, [](const auto& segment) { return segment.valid(); });
    }
};

/** Pack and certify that all stored orders survive reconstruction from native stocks.
 * Packing checks encoding and inventory representability. Use inversion to certify the closure.
 * @throws std::invalid_argument For inconsistent or unrepresentable input.
 */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT EqmomCompactShapeState eqmom_pack_moments(
    const EqmomPopulationSchema& schema, double number, std::span<const double> species_moles,
    const EqmomExpandedMoments& expanded);

[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT EqmomExpandedMoments eqmom_unpack_moments(
    const EqmomPopulationSchema& schema, double number, std::span<const double> species_moles,
    const EqmomCompactShapeState& shape);

/** Initialize one Dirac from the authoritative native mass and number. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT EqmomCompactShapeState eqmom_initialize_monodisperse(
    const EqmomPopulationSchema& schema, double number, std::span<const double> moles);

/** Convert active positive pivots exactly as zero-width moments in the receiving segments. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT EqmomCompactShapeState eqmom_migrate_mass_pivots(
    const EqmomPopulationSchema& schema, double number, std::span<const double> moles,
    std::span<const QbmmAtom> pivots);

[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT EqmomSegmentInversion invert_eqmom_segment(
    const EqmomPopulationSchema& schema, std::size_t r, std::span<const double> moments);

[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT EqmomFamilyInversion invert_eqmom_moments(
    const EqmomPopulationSchema& schema, const EqmomExpandedMoments& expanded);
} // namespace SimpleFluid::Reacting
