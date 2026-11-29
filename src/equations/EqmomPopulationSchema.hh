/** @file EqmomPopulationSchema.hh
 * @brief Fixed-composition family and immutable piecewise mass coordinates.
 */
#pragma once

#include "equations/ReactionMechanism.hh"

#include <cstddef>
#include <limits>
#include <optional>
#include <span>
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
};

struct EqmomClosureVersions
{
    std::uint32_t inversion = 1, quadrature = 1, packing = 1;
};

class EqmomPopulationSchema
{
public:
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
    [[nodiscard]] double segment_width_kg(std::size_t r) const { return d_layout.at(r).width_kg; }
    [[nodiscard]] double segment_scale(std::size_t r) const { return d_layout.at(r).scale; }
    [[nodiscard]] double segment_offset(std::size_t r) const { return d_layout.at(r).offset; }
    [[nodiscard]] bool segment_owns_lower(std::size_t r) const noexcept
    {
        return r > 0 || d_lower == EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum;
    }

    /** The owner of a represented physical mass on the half-open partition, or no owner. */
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

    struct SegmentLayout
    {
        std::size_t moment_offset, sample_offset;
        double width_kg, scale, offset;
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
