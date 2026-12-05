/** @file EqmomPopulationSchema.hh
 * @brief Fixed-composition family and immutable piecewise mass coordinates.
 */
#pragma once

#include "equations/ReactionMechanism.hh"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting
{
enum class EqmomKernelKind : std::uint32_t
{
    Beta,
    ShiftedGamma
};
enum class EqmomCoordinateKind : std::uint32_t
{
    PhysicalMass = 0,
    CubeRootPhysicalMass = 1
};
enum class EqmomLowerBoundaryPolicy : std::uint32_t
{
    OpenZero,
    ClosedPhysicalMinimum
};
enum class EqmomUpperBoundaryPolicy : std::uint32_t
{
    Unbounded,
    FiniteOutletRequired
};

struct EqmomMassFraction
{
    SpeciesId species;
    double mass_fraction;
};

struct EqmomSegmentSpec
{
    double lower_mass_kg;
    double upper_mass_kg; ///< Positive infinity identifies the unbounded tail.
    EqmomKernelKind kernel;
    std::uint32_t primary_nodes;
    std::uint32_t quadrature_order; ///< Gaussian points per continuous component.
    std::uint32_t law_regime_tag = 0;
    EqmomCoordinateKind coordinate = EqmomCoordinateKind::PhysicalMass;
};

/** Set the Gamma lower cut to a fraction of the Beta upper cut in cube-root mass.
 * The schema validates the resulting native segment layouts. A fraction of one gives the exact hard cut.
 */
[[nodiscard]] inline std::vector<EqmomSegmentSpec> make_eqmom_overlapping_segments(
    EqmomSegmentSpec beta, EqmomSegmentSpec gamma, double lower_root_fraction = 0.75)
{
    if (!(lower_root_fraction > 0 && lower_root_fraction <= 1 && std::isfinite(beta.upper_mass_kg) &&
            beta.upper_mass_kg > beta.lower_mass_kg && beta.lower_mass_kg >= 0))
        throw std::invalid_argument("Invalid EQMOM overlap fraction or Beta cuts.");
    gamma.lower_mass_kg = beta.upper_mass_kg;
    if (lower_root_fraction < 1)
    {
        int mass_exponent, fraction_exponent;
        const double mass = std::frexp(beta.upper_mass_kg, &mass_exponent);
        const double fraction = std::frexp(lower_root_fraction, &fraction_exponent);
        gamma.lower_mass_kg = std::scalbn(mass * fraction * fraction * fraction, mass_exponent + 3 * fraction_exponent);
        if (!(gamma.lower_mass_kg > beta.lower_mass_kg && gamma.lower_mass_kg < beta.upper_mass_kg))
            throw std::invalid_argument("EQMOM overlap fraction does not resolve an interior Gamma cut.");
    }
    return {beta, gamma};
}

// The enumerator values are the canonical schema's wire tags.
enum class EqmomInversionVersion : std::uint32_t
{
    LegacyContinuation = 2,
    StrictCentered = 3
};

enum class EqmomQuadratureVersion : std::uint32_t
{
    Gaussian = 2 ///< Jacobi for Beta kernels and Laguerre for ShiftedGamma kernels.
};

enum class EqmomPackingVersion : std::uint32_t
{
    CompactShape = 2 ///< Reconstructs omitted moments from native count and species mass.
};

struct EqmomClosureVersions
{
    EqmomInversionVersion inversion = EqmomInversionVersion::LegacyContinuation;
    EqmomQuadratureVersion quadrature = EqmomQuadratureVersion::Gaussian;
    EqmomPackingVersion packing = EqmomPackingVersion::CompactShape;
};

namespace eqmom_coordinate_detail
{
class EqmomSegmentCoordinate;
}

class EqmomPopulationSchema
{
public:
    static constexpr std::uint32_t encoding_revision = 2;
    static constexpr std::uint32_t max_quadrature_order = 64;

    /** Bind to a host phase descriptor with matching identity and role DispersedGas. */
    template<class PhaseRoleDescriptor>
    EqmomPopulationSchema(std::shared_ptr<const SpeciesCatalog> catalog, std::uint64_t catalog_fingerprint,
        std::string population, const PhaseRoleDescriptor& phase, double mass_scale_kg,
        std::vector<EqmomMassFraction> fractions, std::vector<EqmomSegmentSpec> segments,
        EqmomLowerBoundaryPolicy lower = EqmomLowerBoundaryPolicy::OpenZero,
        EqmomUpperBoundaryPolicy upper = EqmomUpperBoundaryPolicy::Unbounded, EqmomClosureVersions versions = {})
        : EqmomPopulationSchema(std::move(catalog), catalog_fingerprint, std::move(population), phase.identity,
              phase.role == decltype(phase.role)::DispersedGas, mass_scale_kg, std::move(fractions),
              std::move(segments), lower, upper, versions)
    {
    }

    EqmomPopulationSchema(const EqmomPopulationSchema&) = default;
    EqmomPopulationSchema& operator=(const EqmomPopulationSchema&) = delete;

    [[nodiscard]] const SpeciesCatalog& catalog() const noexcept { return *d_catalog; }
    [[nodiscard]] std::uint64_t catalog_fingerprint() const noexcept { return d_catalog->fingerprint(); }
    [[nodiscard]] const std::string& population() const noexcept { return d_population; }
    [[nodiscard]] double mass_scale_kg() const noexcept { return d_mass_scale; }
    [[nodiscard]] double mixture_molar_mass_kg_per_mol() const noexcept { return d_mixture_molar_mass; }
    [[nodiscard]] std::span<const double> mass_fractions() const noexcept { return d_fractions; }
    [[nodiscard]] std::span<const EqmomSegmentSpec> segments() const noexcept { return d_segments; }
    [[nodiscard]] EqmomLowerBoundaryPolicy lower_boundary_policy() const noexcept { return d_lower; }
    [[nodiscard]] EqmomUpperBoundaryPolicy upper_boundary_policy() const noexcept { return d_upper; }
    [[nodiscard]] const EqmomClosureVersions& closure_versions() const noexcept { return d_versions; }
    [[nodiscard]] std::span<const std::byte> canonical_bytes() const noexcept { return d_bytes; }
    [[nodiscard]] std::uint64_t fingerprint() const noexcept { return d_fingerprint; }

    [[nodiscard]] std::size_t moment_width(std::size_t r) const { return 2 * d_segments.at(r).primary_nodes + 1; }
    [[nodiscard]] std::size_t moment_offset(std::size_t r) const { return d_layout.at(r).moment_offset; }
    [[nodiscard]] std::size_t total_moment_width() const noexcept { return d_moment_width; }
    [[nodiscard]] std::size_t extra_scalar_count() const noexcept { return d_moment_width - 2; }
    [[nodiscard]] std::size_t sample_offset(std::size_t r) const { return d_layout.at(r).sample_offset; }
    [[nodiscard]] std::size_t max_quadrature_points() const noexcept { return d_sample_capacity; }
    [[nodiscard]] EqmomCoordinateKind segment_coordinate(std::size_t r) const { return d_segments.at(r).coordinate; }
    [[nodiscard]] std::size_t segment_mass_moment_order(std::size_t r) const
    {
        return segment_coordinate(r) == EqmomCoordinateKind::PhysicalMass ? 1 : 3;
    }

    /** Physical support width for Beta, reference mass for a tail. Always in kg. */
    [[nodiscard]] double segment_physical_scale_kg(std::size_t r) const { return d_layout.at(r).physical_scale_kg; }
    /** Affine origin and width in the selected basis, kg or kg^(1/3). */
    [[nodiscard]] double segment_coordinate_origin(std::size_t r) const { return d_layout.at(r).coordinate_origin; }
    [[nodiscard]] double segment_coordinate_width(std::size_t r) const { return d_layout.at(r).coordinate_width; }
    [[nodiscard]] bool segment_owns_lower(std::size_t r) const noexcept
    {
        return r > 0 || d_lower == EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum;
    }

    [[nodiscard]] bool has_overlap() const noexcept
    {
        return d_segments.size() == 2 && d_segments[1].lower_mass_kg < d_segments[0].upper_mass_kg;
    }

    /** Native support of a sample with a known segment, including admitted lower endpoints. */
    [[nodiscard]] bool segment_supports_mass(std::size_t r, double mass_kg) const noexcept
    {
        if (r >= d_segments.size())
            return false;
        const auto& spec = d_segments[r];
        return mass_kg > 0 && mass_kg < spec.upper_mass_kg &&
               (mass_kg > spec.lower_mass_kg || (mass_kg == spec.lower_mass_kg && segment_owns_lower(r)));
    }

    /** Assign an unlabeled mass. Within an overlap, the Beta upper cut still belongs to Gamma. */
    [[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT std::optional<std::size_t> owning_segment(double mass_kg) const noexcept;

    /** Nonnegative catalog-order stock and signed fixed-composition packet conversions.
     * @throws std::invalid_argument For inconsistent composition or unrepresentable values.
     */
    [[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT double scaled_mass(std::span<const double> moles) const;
    [[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT double scaled_mass_change(std::span<const double> signed_moles) const;
    [[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT std::vector<double> species_moles(double scaled_mass) const;

private:
    SIMPLEFLUID_EQUATIONS_EXPORT EqmomPopulationSchema(std::shared_ptr<const SpeciesCatalog> catalog,
        std::uint64_t catalog_fingerprint, std::string population, std::string_view phase_identity,
        bool dispersed_phase, double mass_scale_kg, std::vector<EqmomMassFraction> fractions,
        std::vector<EqmomSegmentSpec> segments, EqmomLowerBoundaryPolicy lower, EqmomUpperBoundaryPolicy upper,
        EqmomClosureVersions versions);

    friend class eqmom_coordinate_detail::EqmomSegmentCoordinate;
    struct SegmentLayout
    {
        std::size_t moment_offset, sample_offset;
        double physical_scale_kg, coordinate_origin, coordinate_width, upper_root = 0;
        struct Coefficient
        {
            std::array<double, 2> mantissa;
            int exponent;
        };
        std::array<Coefficient, 3> cubic_coefficients{};
    };

    std::shared_ptr<const SpeciesCatalog> d_catalog;
    std::string d_population;
    double d_mass_scale, d_mixture_molar_mass = 0;
    std::vector<double> d_fractions;
    std::vector<EqmomSegmentSpec> d_segments;
    EqmomLowerBoundaryPolicy d_lower;
    EqmomUpperBoundaryPolicy d_upper;
    EqmomClosureVersions d_versions;
    std::vector<SegmentLayout> d_layout;
    std::size_t d_moment_width = 0, d_sample_capacity = 0;
    std::vector<std::byte> d_bytes;
    std::uint64_t d_fingerprint = 0;
};
} // namespace SimpleFluid::Reacting
