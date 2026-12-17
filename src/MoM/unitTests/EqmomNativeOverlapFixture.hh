#pragma once

#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"
#include "MoM/unitTests/EqmomCoordinateFixtures.hh"

#include "utils/CompensatedSum.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <string_view>
#include <vector>

namespace SimpleFluid::Reacting::eqmom_test
{
struct NativeOverlapGas
{
    enum class Role
    {
        DispersedGas
    } role = Role::DispersedGas;
    std::string_view identity = "bubbles";
};

inline EqmomPopulationSchema native_overlap_schema()
{
    const auto base = annular_source_schema();
    const auto catalog = std::make_shared<const SpeciesCatalog>(base.catalog());
    const double minimum = base.segments()[0].lower_mass_kg, split = base.segments()[0].upper_mass_kg;
    // The three cuts have diameters 2, 10 and 50 micrometres. The constructor takes
    // absolute root fractions, while each overlap begins at .75 in the donor's local coordinate.
    std::vector<EqmomSegmentSpec> specs;
    std::array<double, 3> fractions;
    double lower = minimum, origin = std::cbrt(lower);
    for (const double upper : {split / 15625, split / 125, split})
    {
        const double root = std::cbrt(upper);
        origin += .75 * (root - origin);
        fractions[specs.size()] = origin / root;
        specs.push_back({lower, upper, EqmomKernelKind::Beta, 1, 4, 0, EqmomCoordinateKind::CubeRootPhysicalMass});
        lower = upper;
    }
    specs.push_back(base.segments()[1]);
    return {catalog, catalog->fingerprint(), base.population(), NativeOverlapGas{}, base.mass_scale_kg(), {{7, 1.}},
        make_eqmom_overlapping_segments(specs, fractions), base.lower_boundary_policy(), base.upper_boundary_policy(),
        {.inversion = EqmomInversionVersion::StrictCentered, .packing = EqmomPackingVersion::NativeCubicBeta1}};
}

inline EqmomPopulationSchema run22_schema()
{
    const auto base = native_overlap_schema();
    std::vector<EqmomSegmentSpec> specs(base.segments().begin(), base.segments().end());
    // Reconstruct the first cut at twice the captured panel's lower
    // coordinate. Preserve the exact 10 micrometre donor and use the
    // fixture's 50 micrometre cut for the unoccupied upper segments.
    specs[0].lower_mass_kg = 1.871111878787162e-22;
    specs[0].upper_mass_kg = 4.780343519251241e-18;
    specs[1].lower_mass_kg = 2.0859589031446275e-18;
    specs[1].upper_mass_kg = 3.9345219113900975e-16;
    for (std::size_t r : {2u, 3u})
    {
        const auto& left = specs[r - 1];
        const double root = std::lerp(std::cbrt(left.lower_mass_kg), std::cbrt(left.upper_mass_kg), .75);
        specs[r].lower_mass_kg = root * root * root;
    }
    return {std::make_shared<const SpeciesCatalog>(base.catalog()), base.catalog_fingerprint(), base.population(),
        NativeOverlapGas{}, base.mass_scale_kg(), {{7, 1.}}, std::move(specs), base.lower_boundary_policy(),
        base.upper_boundary_policy(), base.closure_versions()};
}

constexpr double hydrogen_kg_per_mol = .002;

inline double overlap_mass(const EqmomPopulationSchema& schema, std::size_t join, double z)
{
    const double lower = std::cbrt(schema.segments()[join + 1].lower_mass_kg);
    const double upper = std::cbrt(schema.segments()[join].upper_mass_kg);
    const double root = std::lerp(lower, upper, z);
    return root * root * root;
}

struct NativeOverlapInput
{
    const EqmomPopulationSchema& schema;
    EqmomExpandedMoments moments;
    CellSpeciesState species;
    EqmomPopulationState population;

    explicit NativeOverlapInput(const EqmomPopulationSchema& family)
        : schema(family), moments{std::vector<double>(family.total_moment_width())}, species(family.catalog())
    {
    }

    void atom(std::size_t r, double mass, double count = 1.)
    {
        const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, r};
        const auto packet = coordinate.native_packet(coordinate.physical_mass_kg_to_local(mass), count);
        auto block = moments.segment(schema, r);
        std::copy_n(packet.begin(), block.size(), block.begin());
    }

    void beta22(std::size_t r, double count = 1.)
    {
        const double b = std::cbrt(schema.segments()[r].lower_mass_kg);
        const double a = std::cbrt(schema.segments()[r].upper_mass_kg) - b;
        auto block = moments.segment(schema, r);
        block[0] = count;
        block[1] = count / 2;
        block[2] = count * (3 * b * .3 + a * .2) / (3 * b + a);
    }

    void pack(double dissolved)
    {
        detail::CompensatedSum<double> number, kg;
        for (std::size_t r = 0; r < schema.segments().size(); ++r)
        {
            const auto block = moments.segment(schema, r);
            number += block[0];
            kg += eqmom_coordinate_detail::EqmomSegmentCoordinate{schema, r}.native_segment_mass_kg(block);
        }
        species.dispersedPopulations = {{schema.population(), {kg.value() / hydrogen_kg_per_mol}}};
        species.set_amount(schema.catalog(), 7, SpeciesPhase::Dissolved, dissolved);
        population.number = number.value();
        population.shape =
            eqmom_pack_moments(schema, population.number, species.dispersedPopulations.front().amounts, moments);
    }

    // For unit duration and volume prescribe the mass increment at a final dissolved
    // concentration of 1 mol/m³. The common film balance still determines that endpoint.
    EqmomPopulationAdvance move_atoms(const std::array<double, 4>& change)
    {
        double uptake = 0.;
        for (std::size_t r = 0; r < change.size(); ++r)
            uptake += moments.segment(schema, r)[0] * change[r] / hydrogen_kg_per_mol;
        pack(1. + uptake);
        EqmomEventBatch events;
        events.family_fingerprint = schema.fingerprint();
        events.duration_s = 1.;
        events.film = EqmomImplicitFilm{7, 1., [change](const EqmomSecondaryPoint& point, std::uint32_t)
            {
                const double kg = change.at(point.segment_index);
                return EqmomFilmValues{std::abs(kg) / hydrogen_kg_per_mol, 1., kg < 0 ? 2. : 0.};
            }};
        return advance_eqmom_population(schema, species, population, events);
    }
};
} // namespace SimpleFluid::Reacting::eqmom_test
