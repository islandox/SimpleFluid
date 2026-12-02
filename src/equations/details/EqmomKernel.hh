#pragma once

#include "equations/EqmomQuadrature.hh"
#include "equations/details/EqmomSegmentCoordinate.hh"

namespace SimpleFluid::Reacting::eqmom_kernel_detail
{
using eqmom_coordinate_detail::EqmomCoordinateKind;
using eqmom_coordinate_detail::EqmomSegmentCoordinate;

// Borrows the v1 metadata for numerical work. Explicit coordinate kinds
// select the raw compact layout without changing public schema or archive identity.
class KernelSchema
{
public:
    explicit KernelSchema(const EqmomPopulationSchema& population) : d_population(population) {}

    KernelSchema(const EqmomPopulationSchema& population, std::span<const EqmomCoordinateKind> kinds)
        : d_population(population)
    {
        if (kinds.size() != population.segments().size())
            throw std::invalid_argument("EQMOM coordinate kinds do not match the segment layout.");
        d_coordinates.reserve(kinds.size());
        for (std::size_t r = 0; r < kinds.size(); ++r)
        {
            if (kinds[r] != EqmomCoordinateKind::PhysicalMass && kinds[r] != EqmomCoordinateKind::CubeRootPhysicalMass)
                throw std::invalid_argument("Unknown internal EQMOM coordinate kind.");
            d_coordinates.emplace_back(population, r, kinds[r]);
        }
    }

    [[nodiscard]] const EqmomPopulationSchema& population() const { return d_population; }
    [[nodiscard]] bool legacy_encoding() const { return d_coordinates.empty(); }

    // Bind private source/replay artifacts to both the physical metadata
    // and the transported basis. The public schema wire identity stays v1.
    [[nodiscard]] std::uint64_t fingerprint() const
    {
        auto hash = d_population.fingerprint();
        if (!legacy_encoding())
        {
            hash = (hash ^ 2) * 1099511628211ULL;
            for (const auto& mapping : d_coordinates)
                hash = (hash ^ static_cast<unsigned>(mapping.cubic())) * 1099511628211ULL;
        }
        return hash;
    }
    [[nodiscard]] EqmomSegmentCoordinate coordinate(std::size_t r) const
    {
        return legacy_encoding() ? EqmomSegmentCoordinate{d_population, r} : d_coordinates[r];
    }

private:
    const EqmomPopulationSchema& d_population;
    std::vector<EqmomSegmentCoordinate> d_coordinates;
};

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomCompactShapeState pack_moments(
    const KernelSchema& kernel, double number, std::span<const double> moles, const EqmomExpandedMoments& expanded);
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomExpandedMoments unpack_moments(
    const KernelSchema& kernel, double number, std::span<const double> moles, const EqmomCompactShapeState& shape);
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomCompactShapeState initialize_monodisperse(
    const KernelSchema& kernel, double number, std::span<const double> moles);
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomCompactShapeState migrate_mass_pivots(
    const KernelSchema& kernel, double number, std::span<const double> moles, std::span<const QbmmAtom> pivots);
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomSegmentInversion invert_segment(
    const KernelSchema& kernel, std::size_t r, std::span<const double> moments);
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomFamilyInversion invert_moments(
    const KernelSchema& kernel, const EqmomExpandedMoments& expanded);
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomQuadratureRule build_quadrature(
    const KernelSchema& kernel, const EqmomExpandedMoments& expanded, const EqmomFamilyInversion& inversion);
} // namespace SimpleFluid::Reacting::eqmom_kernel_detail
